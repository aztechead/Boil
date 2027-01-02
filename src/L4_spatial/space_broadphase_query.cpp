// Boil Physics Engine — Layer 4 Two-Level Interstellar Space Broadphase Queries
// SPDX-License-Identifier: MIT

#include "L4_spatial/space_broadphase.hpp"
#include "L4_spatial/space_broadphase_merge.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <utility>

namespace boil::spatial {

namespace {

using bp_detail::ItemEntry;
using bp_detail::ItemMeta;
using bp_detail::Sector;
using bp_detail::TlasNode;
using bp_detail::bounds_overlap_conservative;
using bp_detail::is_valid_finite_bounds;
using bp_detail::kBvhLocalMinPad;
using bp_detail::kBvhLocalRelPad;
using bp_detail::kMaxLocalQueryRange;
using bp_detail::kParallelGrainSize;
using bp_detail::kTlasMaxStack;
using bp_detail::layer_bit;
using bp_detail::max_abs3;
using bp_detail::pad_local_box;
using bp_detail::to_padded_local_bounds;

[[nodiscard]] inline bool sphere_overlaps_bounds_f64(
	const matter::SpacePos &center, double radius, const SpaceBounds &b, double pad = 0.0) noexcept {
	if (!b.is_valid() || radius < 0.0) return false;
	const math::SimdDVec3 ex = math::SimdDVec3::max((center - b.center).abs() - b.half_extents, math::SimdDVec3::zero());
	const double r = radius + pad;
	return ex.length_sq() <= r * r;
}

[[nodiscard]] BOIL_FORCE_INLINE uint64_t pair_sort_key(const BroadPhasePair &p) noexcept {
	return (static_cast<uint64_t>(p.slot_a) << 32u) | static_cast<uint64_t>(p.slot_b);
}

[[nodiscard]] BOIL_FORCE_INLINE bool overlaps_valid_fast(const SpaceBounds &a, const SpaceBounds &b) noexcept {
	if (!b.is_valid()) return false;
	const bool same_cell = (a.center.cx == b.center.cx) && (a.center.cy == b.center.cy) && (a.center.cz == b.center.cz);
	const double dx = same_cell
		? std::abs(a.center.lx - b.center.lx)
		: std::abs(matter::SpacePos::diff_cells_to_double(a.center.cx, b.center.cx) * matter::kSpaceCellSize + (a.center.lx - b.center.lx));
	if (dx > a.half_extents.x() + b.half_extents.x()) return false;
	const double dy = same_cell
		? std::abs(a.center.ly - b.center.ly)
		: std::abs(matter::SpacePos::diff_cells_to_double(a.center.cy, b.center.cy) * matter::kSpaceCellSize + (a.center.ly - b.center.ly));
	if (dy > a.half_extents.y() + b.half_extents.y()) return false;
	const double dz = same_cell
		? std::abs(a.center.lz - b.center.lz)
		: std::abs(matter::SpacePos::diff_cells_to_double(a.center.cz, b.center.cz) * matter::kSpaceCellSize + (a.center.lz - b.center.lz));
	return dz <= a.half_extents.z() + b.half_extents.z();
}

[[nodiscard]] inline bool intersect_slab_f64(
	const matter::SpacePos &origin, const math::SimdDVec3 &extra_he, const math::SimdDVec3 &dir,
	double max_t, const SpaceBounds &b, double &out_t0, double &out_t1, bool pad) noexcept {
	if (!b.is_valid() || max_t < 0.0) return false;
	const bool same_cell = (b.center.cx == origin.cx) && (b.center.cy == origin.cy) && (b.center.cz == origin.cz);
	if (!pad) {
		double tmin = 0.0, tmax = max_t;
		auto test_axis = [&](double rel_c, double he, double d) noexcept -> bool {
			const double rmin = rel_c - he;
			const double rmax = rel_c + he;
			if (d == 0.0) return 0.0 >= rmin && 0.0 <= rmax;
			if (rmin > 0.0 && d <= 0.0) return false;
			if (rmax < 0.0 && d >= 0.0) return false;
			double t0 = rmin / d, t1 = rmax / d;
			if (t0 > t1) std::swap(t0, t1);
			tmin = std::max(tmin, t0);
			tmax = std::min(tmax, t1);
			return tmin <= tmax;
		};
		const double rx = same_cell ? (b.center.lx - origin.lx)
			: (matter::SpacePos::diff_cells_to_double(b.center.cx, origin.cx) * matter::kSpaceCellSize + (b.center.lx - origin.lx));
		if (!test_axis(rx, b.half_extents.x() + extra_he.x(), dir.x())) return false;
		const double ry = same_cell ? (b.center.ly - origin.ly)
			: (matter::SpacePos::diff_cells_to_double(b.center.cy, origin.cy) * matter::kSpaceCellSize + (b.center.ly - origin.ly));
		if (!test_axis(ry, b.half_extents.y() + extra_he.y(), dir.y())) return false;
		const double rz = same_cell ? (b.center.lz - origin.lz)
			: (matter::SpacePos::diff_cells_to_double(b.center.cz, origin.cz) * matter::kSpaceCellSize + (b.center.lz - origin.lz));
		if (!test_axis(rz, b.half_extents.z() + extra_he.z(), dir.z())) return false;
		out_t0 = tmin;
		out_t1 = tmax;
		return true;
	}
	const math::SimdDVec3 rel_c = same_cell
		? math::SimdDVec3(b.center.lx - origin.lx, b.center.ly - origin.ly, b.center.lz - origin.lz)
		: (b.center - origin);
	math::SimdDVec3 he = b.half_extents + extra_he;
	he = he + math::SimdDVec3::splat(std::max(1.0e-9, std::max(max_abs3(rel_c), max_abs3(he)) * 1.0e-12));
	const math::SimdDVec3 rmin = rel_c - he;
	const math::SimdDVec3 rmax = rel_c + he;
	double tmin = 0.0, tmax = max_t;
	for (uint32_t a = 0u; a < 3u; ++a) {
		const double d = dir[a];
		if (d == 0.0) {
			if (0.0 < rmin[a] || 0.0 > rmax[a]) return false;
		} else {
			double t0 = rmin[a] / d, t1 = rmax[a] / d;
			if (t0 > t1) std::swap(t0, t1);
			tmin = std::max(tmin, t0);
			tmax = std::min(tmax, t1);
			if (tmin > tmax) return false;
		}
	}
	out_t0 = tmin;
	out_t1 = tmax;
	return true;
}

[[nodiscard]] inline bool intersect_ray_bounds_f64(
	const SpaceRay &ray, const SpaceBounds &b, double &out_t0, double &out_t1, bool pad) noexcept {
	return intersect_slab_f64(ray.origin, math::SimdDVec3::zero(), ray.direction, ray.max_t, b, out_t0, out_t1, pad);
}

[[nodiscard]] inline bool intersect_swept_bounds_f64(
	const SpaceBounds &start, const math::SimdDVec3 &disp, double max_t,
	const SpaceBounds &target, double &out_t0, double &out_t1, bool pad) noexcept {
	return intersect_slab_f64(start.center, start.half_extents, disp, max_t, target, out_t0, out_t1, pad);
}

[[nodiscard]] inline bool item_matches_filter(
	CollisionLayer layer, uint8_t is_kinematic, const ItemEntry &entry,
	const QueryFilter &f, bool is_static_layer) noexcept {
	if ((f.layer_mask & layer_bit(layer)) == 0ull) return false;
	if (!is_static_layer && !(is_kinematic != 0u ? f.include_kinematic : f.include_dynamic)) return false;
	return !(f.ignore_body.is_valid() && entry.handle_index == f.ignore_body.index &&
	         (f.ignore_body.generation == 0u || entry.handle_generation == f.ignore_body.generation));
}

[[nodiscard]] inline bool meta_matches_filter(
	const ItemMeta &m, const ItemEntry &e, const QueryFilter &f, bool is_static) noexcept {
	return item_matches_filter(m.layer, m.is_kinematic, e, f, is_static);
}

[[nodiscard]] inline bool entry_matches_filter(
	const ItemEntry &e, const QueryFilter &f, bool is_static) noexcept {
	return item_matches_filter(e.layer, e.is_kinematic, e, f, is_static);
}

template <typename BoundsPred, typename LeafFn>
void visit_sectors(
	std::span<const Sector> sectors,
	std::span<const TlasNode> tlas_nodes,
	bool tlas_valid,
	CollisionMask mask,
	BoundsPred &&pred,
	LeafFn &&on_leaf) noexcept {
	if (sectors.empty()) return;
	if (sectors.size() == 1u) {
		const Sector &sec = sectors[0u];
		if ((sec.layer_bits_or & mask) == 0ull) return;
		double t0 = 0.0, t1 = 0.0;
		if (sec.bounds_dirty || pred(sec.bounds, t0, t1)) {
			on_leaf(sec, t0, t1);
		}
		return;
	}
	if (tlas_valid && !tlas_nodes.empty()) {
		uint32_t stack[kTlasMaxStack];
		uint32_t sp = 0u;
		stack[sp++] = 0u;
		while (sp > 0u) {
			const TlasNode &n = tlas_nodes[stack[--sp]];
			double t0 = 0.0, t1 = 0.0;
			if ((n.layer_bits_or & mask) == 0ull || !pred(n.bounds, t0, t1)) continue;
			if (n.is_leaf != 0u) {
				on_leaf(sectors[n.left_or_sector], t0, t1);
			} else if (sp + 2u <= kTlasMaxStack) {
				stack[sp++] = n.right;
				stack[sp++] = n.left_or_sector;
			}
		}
		return;
	}
	for (const Sector &sec : sectors) {
		if ((sec.layer_bits_or & mask) == 0ull) continue;
		double t0 = 0.0, t1 = 0.0;
		if (sec.bounds_dirty || pred(sec.bounds, t0, t1)) {
			on_leaf(sec, t0, t1);
		}
	}
}

template <typename MetaPred, typename EntryPred, typename HitFn>
void query_sector_aabb(
	const Sector &sec, const SpaceBounds &box,
	MetaPred &&meta_pred, EntryPred &&entry_pred, HitFn &&on_hit) noexcept {
	if (!box.is_valid()) return;
	const bool use_bvh = !sec.bvh.empty() && !sec.needs_rebuild && !sec.needs_refit &&
	                     max_abs3(box.center - sec.origin) <= kMaxLocalQueryRange &&
	                     max_abs3(box.half_extents) <= kMaxLocalQueryRange;
	if (use_bvh) {
		const geom::LocalBounds local_q = to_padded_local_bounds(box, sec.origin);
		const ItemMeta *metas = sec.metas.data();
		const geom::LocalBounds *lbounds = sec.local_bounds.data();
		const ItemEntry *entries = sec.entries.data();
		sec.bvh.query_aabb(local_q, [&](uint32_t idx) noexcept {
			const ItemMeta &m = metas[idx];
			if (!meta_pred(m)) return;
			if (!local_q.overlaps(lbounds[idx])) return;
			const ItemEntry &e = entries[idx];
			if (entry_pred(e) && overlaps_valid_fast(box, e.bounds)) on_hit(m.slot);
		});
		return;
	}
	const ItemMeta *metas = sec.metas.data();
	const ItemEntry *entries = sec.entries.data();
	for (uint32_t idx = 0u, n = static_cast<uint32_t>(sec.metas.size()); idx < n; ++idx) {
		const ItemMeta &m = metas[idx];
		if (!meta_pred(m)) continue;
		const ItemEntry &e = entries[idx];
		if (entry_pred(e) && overlaps_valid_fast(box, e.bounds)) on_hit(m.slot);
	}
}

} // namespace

void SpaceBroadphase::TreeLayer::query_aabb_cb(
	const SpaceBounds &box, const QueryFilter &f, void (*on_slot)(void *, uint32_t), void *user) const noexcept {
	if (!box.is_valid()) return;
	if (!overflow.empty() &&
	    (overflow_dirty || ((overflow_layer_bits_or & f.layer_mask) != 0ull &&
	                        (overflow_has_unbounded || bounds_overlap_conservative(overflow_bounds, box))))) {
		for (const ItemEntry &e : overflow) {
			if (entry_matches_filter(e, f, is_static) && (e.is_unbounded != 0u || overlaps_valid_fast(box, e.bounds))) {
				on_slot(user, e.slot);
			}
		}
	}
	if (sectors.empty()) return;
	const bool tlas_valid = !tlas_needs_rebuild && !tlas_needs_refit;
	const bool has_ignore = f.ignore_body.is_valid();
	visit_sectors(sectors.span(), tlas_nodes.span(), tlas_valid, f.layer_mask,
		[&](const SpaceBounds &b, double &, double &) noexcept { return bounds_overlap_conservative(b, box); },
		[&](const Sector &sec, double, double) noexcept {
			query_sector_aabb(sec, box,
				[&](const ItemMeta &m) noexcept {
					if ((f.layer_mask & layer_bit(m.layer)) == 0ull) return false;
					return is_static || (m.is_kinematic != 0u ? f.include_kinematic : f.include_dynamic);
				},
				[&](const ItemEntry &e) noexcept {
					return !has_ignore || !(e.handle_index == f.ignore_body.index &&
					                        (f.ignore_body.generation == 0u || e.handle_generation == f.ignore_body.generation));
				},
				[&](uint32_t slot) noexcept { on_slot(user, slot); });
		});
}

void SpaceBroadphase::TreeLayer::query_sphere_cb(
	const matter::SpacePos &c, double r, const QueryFilter &f, void (*on_slot)(void *, uint32_t), void *user) const noexcept {
	const double pad = std::max(1.0e-9, r * 1.0e-12);
	if (!overflow.empty() &&
	    (overflow_dirty || ((overflow_layer_bits_or & f.layer_mask) != 0ull &&
	                        (overflow_has_unbounded || sphere_overlaps_bounds_f64(c, r, overflow_bounds, pad))))) {
		for (const ItemEntry &e : overflow) {
			if (entry_matches_filter(e, f, is_static) && (e.is_unbounded != 0u || sphere_overlaps_bounds_f64(c, r, e.bounds))) {
				on_slot(user, e.slot);
			}
		}
	}
	if (sectors.empty()) return;
	const bool tlas_valid = !tlas_needs_rebuild && !tlas_needs_refit;
	visit_sectors(sectors.span(), tlas_nodes.span(), tlas_valid, f.layer_mask,
		[&](const SpaceBounds &b, double &, double &) noexcept { return sphere_overlaps_bounds_f64(c, r, b, pad); },
		[&](const Sector &sec, double, double) noexcept {
			auto check = [&](uint32_t idx) noexcept {
				const ItemMeta &m = sec.metas[idx];
				if (meta_matches_filter(m, sec.entries[idx], f, is_static) &&
				    sphere_overlaps_bounds_f64(c, r, sec.entries[idx].bounds)) {
					on_slot(user, m.slot);
				}
			};
			const math::SimdDVec3 rel_c = c - sec.origin;
			const double mc = std::max(max_abs3(rel_c), r);
			if (!sec.bvh.empty() && !sec.needs_rebuild && !sec.needs_refit && mc <= kMaxLocalQueryRange) {
				const float lr = static_cast<float>(r) + static_cast<float>(mc) * kBvhLocalRelPad + kBvhLocalMinPad;
				sec.bvh.query_sphere(rel_c.to_vec3f(), lr, check);
				return;
			}
			for (uint32_t i = 0u, n = static_cast<uint32_t>(sec.metas.size()); i < n; ++i) check(i);
		});
}

void SpaceBroadphase::TreeLayer::query_ray_cb(
	const SpaceRay &orig_ray, const SpaceRay &unit_ray, const QueryFilter &f,
	void (*on_slot)(void *, uint32_t), void *user) const noexcept {
	double t0 = 0.0, t1 = 0.0;
	if (!overflow.empty() &&
	    (overflow_dirty || ((overflow_layer_bits_or & f.layer_mask) != 0ull &&
	                        (overflow_has_unbounded || intersect_ray_bounds_f64(unit_ray, overflow_bounds, t0, t1, true))))) {
		for (const ItemEntry &e : overflow) {
			double ht0 = 0.0, ht1 = 0.0;
			if (entry_matches_filter(e, f, is_static) &&
			    (e.is_unbounded != 0u || intersect_ray_bounds_f64(orig_ray, e.bounds, ht0, ht1, false))) {
				on_slot(user, e.slot);
			}
		}
	}
	if (sectors.empty()) return;
	const bool tlas_valid = !tlas_needs_rebuild && !tlas_needs_refit;
	visit_sectors(sectors.span(), tlas_nodes.span(), tlas_valid, f.layer_mask,
		[&](const SpaceBounds &b, double &a, double &z) noexcept { return intersect_ray_bounds_f64(unit_ray, b, a, z, true); },
		[&](const Sector &sec, double t_enter, double t_exit) noexcept {
			auto check = [&](uint32_t idx) noexcept {
				const ItemMeta &m = sec.metas[idx];
				double ht0 = 0.0, ht1 = 0.0;
				if (meta_matches_filter(m, sec.entries[idx], f, is_static) &&
				    intersect_ray_bounds_f64(orig_ray, sec.entries[idx].bounds, ht0, ht1, false)) {
					on_slot(user, m.slot);
				}
			};
			const double span = t_exit - t_enter;
			if (!sec.bvh.empty() && !sec.needs_rebuild && !sec.needs_refit && span <= kMaxLocalQueryRange && t_enter < 1.0e18) {
				matter::SpacePos shifted = unit_ray.origin;
				if (t_enter > 0.0) {
					const math::SimdDVec3 step = unit_ray.direction * t_enter;
					if (max_abs3(step) < 1.0e18) {
						const double cx_d = std::floor(step.x() * matter::kSpaceInvCellSize + 0.5);
						const double cy_d = std::floor(step.y() * matter::kSpaceInvCellSize + 0.5);
						const double cz_d = std::floor(step.z() * matter::kSpaceInvCellSize + 0.5);
						int64_t shifted_cx = 0, shifted_cy = 0, shifted_cz = 0;
						if (matter::checked_add_i64(unit_ray.origin.cx, static_cast<int64_t>(cx_d), shifted_cx) &&
						    matter::checked_add_i64(unit_ray.origin.cy, static_cast<int64_t>(cy_d), shifted_cy) &&
						    matter::checked_add_i64(unit_ray.origin.cz, static_cast<int64_t>(cz_d), shifted_cz)) {
							shifted = matter::SpacePos::from_cell_and_local(
								shifted_cx, shifted_cy, shifted_cz,
								unit_ray.origin.lx + (step.x() - cx_d * matter::kSpaceCellSize),
								unit_ray.origin.ly + (step.y() - cy_d * matter::kSpaceCellSize),
								unit_ray.origin.lz + (step.z() - cz_d * matter::kSpaceCellSize));
						} else {
							shifted = unit_ray.origin.translated(step);
						}
					} else {
						shifted = unit_ray.origin.translated(step);
					}
				}
				const math::SimdDVec3 local_o = shifted - sec.origin;
				const double err_pad = (t_enter > 0.0) ? (1.0e-14 * t_enter) : 0.0;
				if (max_abs3(local_o) <= kMaxLocalQueryRange && err_pad <= kMaxLocalQueryRange) {
					if (err_pad <= static_cast<double>(kBvhLocalMinPad) * 0.5) {
						const float lmax = static_cast<float>(span * (1.0 + 1.0e-5) + kBvhLocalMinPad);
						sec.bvh.query_ray(geom::Ray3f{local_o.to_vec3f(), unit_ray.direction.to_vec3f(), lmax},
							[&](uint32_t idx, float &) noexcept { check(idx); });
					} else {
						const math::SimdVec3 o3 = local_o.to_vec3f();
						const math::SimdVec3 e3 = math::SimdVec3::splat(static_cast<float>(err_pad) + kBvhLocalMinPad);
						float lmax = static_cast<float>((span + 2.0 * err_pad) * (1.0 + 1.0e-5) + kBvhLocalMinPad);
						sec.bvh.query_swept_aabb(o3 - e3, o3 + e3, unit_ray.direction.to_vec3f(), lmax,
							[&](uint32_t idx, float &) noexcept { check(idx); });
					}
					return;
				}
			}
			for (uint32_t i = 0u, n = static_cast<uint32_t>(sec.metas.size()); i < n; ++i) check(i);
		});
}

void SpaceBroadphase::TreeLayer::query_swept_aabb_cb(
	const SpaceBounds &start, const math::SimdDVec3 &disp, const QueryFilter &f,
	double &io_max_t, void (*on_slot)(void *, uint32_t, double &), void *user) const noexcept {
	double t0 = 0.0, t1 = 0.0;
	if (!overflow.empty() &&
	    (overflow_dirty || ((overflow_layer_bits_or & f.layer_mask) != 0ull &&
	                        (overflow_has_unbounded || intersect_swept_bounds_f64(start, disp, io_max_t, overflow_bounds, t0, t1, true))))) {
		for (const ItemEntry &e : overflow) {
			double ht0 = 0.0, ht1 = 0.0;
			if (entry_matches_filter(e, f, is_static) &&
			    (e.is_unbounded != 0u || intersect_swept_bounds_f64(start, disp, io_max_t, e.bounds, ht0, ht1, false))) {
				on_slot(user, e.slot, io_max_t);
			}
		}
	}
	if (sectors.empty()) return;
	// Flat static-obstacle fast path: bypass BVH4 traversal for small arenas (e.g. 6 walls, 22 walls+pillars).
	if (is_static && overflow.empty() && sectors.size() <= 8u) {
		uint32_t total_static = 0u;
		for (const Sector &sec : sectors) total_static += static_cast<uint32_t>(sec.entries.size());
		if (total_static <= 32u) {
			const bool has_ignore = f.ignore_body.is_valid();
			for (const Sector &sec : sectors) {
				if ((sec.layer_bits_or & f.layer_mask) == 0ull) continue;
				const ItemMeta *metas = sec.metas.data();
				const ItemEntry *entries = sec.entries.data();
				for (uint32_t i = 0u, n = static_cast<uint32_t>(sec.metas.size()); i < n; ++i) {
					const ItemMeta &m = metas[i];
					if ((f.layer_mask & layer_bit(m.layer)) == 0ull) continue;
					const ItemEntry &e = entries[i];
					if (has_ignore && e.handle_index == f.ignore_body.index &&
					    (f.ignore_body.generation == 0u || e.handle_generation == f.ignore_body.generation)) continue;
					double ht0 = 0.0, ht1 = 0.0;
					if (intersect_swept_bounds_f64(start, disp, io_max_t, e.bounds, ht0, ht1, false)) {
						on_slot(user, m.slot, io_max_t);
					}
				}
			}
			return;
		}
	}
	const double disp_max = max_abs3(disp);
	const bool he_ok = max_abs3(start.half_extents) <= kMaxLocalQueryRange;
	const bool tlas_valid = !tlas_needs_rebuild && !tlas_needs_refit;
	const bool has_ignore = f.ignore_body.is_valid();
	visit_sectors(sectors.span(), tlas_nodes.span(), tlas_valid, f.layer_mask,
		[&](const SpaceBounds &b, double &a, double &z) noexcept {
			return intersect_swept_bounds_f64(start, disp, io_max_t, b, a, z, true);
		},
		[&](const Sector &sec, double t_enter, double t_exit) noexcept {
			if (t_enter > io_max_t) return;
			const ItemMeta *metas = sec.metas.data();
			const ItemEntry *entries = sec.entries.data();
			auto check = [&](uint32_t idx) noexcept {
				const ItemMeta &m = metas[idx];
				if ((f.layer_mask & layer_bit(m.layer)) == 0ull) return;
				if (!is_static && !(m.is_kinematic != 0u ? f.include_kinematic : f.include_dynamic)) return;
				const ItemEntry &e = entries[idx];
				if (has_ignore && e.handle_index == f.ignore_body.index &&
				    (f.ignore_body.generation == 0u || e.handle_generation == f.ignore_body.generation)) return;
				double ht0 = 0.0, ht1 = 0.0;
				if (intersect_swept_bounds_f64(start, disp, io_max_t, e.bounds, ht0, ht1, false)) {
					on_slot(user, m.slot, io_max_t);
				}
			};
			const double span = std::min(io_max_t, t_exit) - t_enter;
			if (span >= 0.0 && !sec.bvh.empty() && !sec.needs_rebuild && !sec.needs_refit &&
			    he_ok && disp_max * span <= kMaxLocalQueryRange && std::isfinite(static_cast<float>(span))) {
				const matter::SpacePos shifted = (t_enter > 0.0) ? start.center.translated(disp * t_enter) : start.center;
				const math::SimdDVec3 local_c = shifted - sec.origin;
				if (max_abs3(local_c) <= kMaxLocalQueryRange) {
					const geom::LocalBounds local_box = pad_local_box(
						(local_c - start.half_extents).to_vec3f(),
						(local_c + start.half_extents).to_vec3f());
					float local_max_t = (disp_max == 0.0)
						? static_cast<float>(span)
						: static_cast<float>(span * (1.0 + 1.0e-5) + 1.0e-5);
					const math::SimdVec3 disp_f = disp.to_vec3f();
					const math::SimdVec3 d_end = disp_f * local_max_t;
					const geom::LocalBounds swept_local = pad_local_box(
						math::SimdVec3::min(local_box.min, local_box.min + d_end),
						math::SimdVec3::max(local_box.max, local_box.max + d_end));
					const geom::LocalBounds *lbounds = sec.local_bounds.data();
					sec.bvh.query_swept_aabb(local_box.min, local_box.max, disp_f, local_max_t,
						[&](uint32_t idx, float &io_local_t) noexcept {
							if (!swept_local.overlaps(lbounds[idx])) return;
							const double prev_max_t = io_max_t;
							check(idx);
							if (io_max_t < prev_max_t) {
								const double new_local = (io_max_t - t_enter) * (1.0 + 1.0e-5) + 1.0e-5;
								io_local_t = (new_local < 0.0) ? -1.0f : std::min(io_local_t, static_cast<float>(new_local));
							}
						});
					return;
				}
			}
			for (uint32_t i = 0u, n = static_cast<uint32_t>(sec.metas.size()); i < n; ++i) check(i);
		});
}

void SpaceBroadphase::collect_pairs_for_slot(
	uint32_t slot_a, const matter::BodyStore &bodies, core::AlignedBuffer<BroadPhasePair> &out_pairs) const noexcept {
	if (slot_a >= m_records.size()) return;
	const BodyRecord &rec_a = m_records[slot_a];
	if (rec_a.in_use == 0u || rec_a.is_static != 0u) return;
	const bool unb_a = (rec_a.is_unbounded != 0u);
	const SpaceBounds &ba = rec_a.bounds;
	if (!unb_a && !ba.is_valid()) return;
	const auto active_flags = bodies.active_flags();
	const uint32_t active_flag_count = static_cast<uint32_t>(active_flags.size());
	const uint8_t *active_ptr = active_flags.data();
	const CollisionMask mask_a = rec_a.mask;
	const CollisionMask bit_a = layer_bit(rec_a.layer);
	const uint32_t grp_a = rec_a.collision_group;
	const bool has_group = (grp_a != 0u);
	const matter::CollisionGroupFilter *gf = m_group_filter;
	const std::span<const uint32_t> subgroups = bodies.collision_subgroups();
	const uint32_t sub_a = (slot_a < subgroups.size()) ? subgroups[slot_a] : 0u;
	const bool allow_group_lookup = has_group && gf != nullptr && !gf->empty() && slot_a < subgroups.size();

	auto scan_layer = [&](const TreeLayer *tl, bool dynamic_target) noexcept {
		if (tl == nullptr || (tl->sectors.empty() && tl->overflow.empty())) return;
		auto emit_slot = [&](uint32_t slot_b) noexcept {
			(void)out_pairs.try_push_back(BroadPhasePair{std::min(slot_a, slot_b), std::max(slot_a, slot_b)});
		};
		auto run_typed = [&](auto dyn_tag) noexcept {
			constexpr bool kDyn = decltype(dyn_tag)::value;
			if (!tl->overflow.empty() &&
			    (tl->overflow_dirty ||
			     ((tl->overflow_layer_bits_or & mask_a) != 0ull &&
			      (unb_a || tl->overflow_has_unbounded || bounds_overlap_conservative(tl->overflow_bounds, ba))))) {
				for (const ItemEntry &b : tl->overflow) {
					if constexpr (kDyn) {
						if (b.slot == slot_a) continue;
					}
					if ((mask_a & layer_bit(b.layer)) == 0ull || (b.mask & bit_a) == 0ull) continue;
					if (has_group && grp_a == b.collision_group) {
						if (!allow_group_lookup || b.slot >= subgroups.size() ||
						    !gf->can_collide_same_group(grp_a, sub_a, subgroups[b.slot])) {
							continue;
						}
					}
					if constexpr (kDyn) {
						if (slot_a > b.slot && b.slot < active_flag_count && active_ptr[b.slot] != 0u) continue;
					}
					if (unb_a || b.is_unbounded != 0u || overlaps_valid_fast(ba, b.bounds)) emit_slot(b.slot);
				}
			}
			if (tl->sectors.empty()) return;
			auto meta_ok = [&](const ItemMeta &m) noexcept -> bool {
				if constexpr (kDyn) {
					if (m.slot == slot_a) return false;
				}
				if ((mask_a & layer_bit(m.layer)) == 0ull || (m.mask & bit_a) == 0ull) return false;
				if constexpr (kDyn) {
					if (slot_a > m.slot && m.slot < active_flag_count && active_ptr[m.slot] != 0u) return false;
				}
				return true;
			};
			auto entry_ok = [&](const ItemEntry &e) noexcept -> bool {
				if (!has_group || grp_a != e.collision_group) return true;
				return allow_group_lookup && e.slot < subgroups.size() &&
				       gf->can_collide_same_group(grp_a, sub_a, subgroups[e.slot]);
			};
			if (unb_a) {
				for (const Sector &sec : tl->sectors) {
					if ((sec.layer_bits_or & mask_a) == 0ull) continue;
					for (uint32_t idx = 0u, n = static_cast<uint32_t>(sec.metas.size()); idx < n; ++idx) {
						if (meta_ok(sec.metas[idx]) && entry_ok(sec.entries[idx])) emit_slot(sec.metas[idx].slot);
					}
				}
				return;
			}
			const bool tlas_valid = !tl->tlas_needs_rebuild && !tl->tlas_needs_refit;
			visit_sectors(tl->sectors.span(), tl->tlas_nodes.span(), tlas_valid, mask_a,
				[&](const SpaceBounds &b, double &, double &) noexcept { return bounds_overlap_conservative(b, ba); },
				[&](const Sector &sec, double, double) noexcept {
					query_sector_aabb(sec, ba, meta_ok, entry_ok, emit_slot);
				});
		};
		if (dynamic_target) run_typed(std::true_type{});
		else run_typed(std::false_type{});
	};
	scan_layer(m_dynamic, true);
	scan_layer(m_static, false);
}

void SpaceBroadphase::find_overlapping_pairs(
	const matter::BodyStore &bodies, core::AlignedBuffer<BroadPhasePair> &out_pairs,
	substrate::JobScheduler *scheduler, substrate::JobTier tier) noexcept {
	out_pairs.clear();
	flush_dirty(scheduler, tier);
	const auto active_slots = bodies.active_slots();
	if (active_slots.empty()) return;
	const uint32_t active_count = static_cast<uint32_t>(active_slots.size());
	const uint32_t chunk_count = (active_count + kParallelGrainSize - 1u) / kParallelGrainSize;
	auto pair_cmp = [](const BroadPhasePair &a, const BroadPhasePair &b) noexcept {
		return pair_sort_key(a) < pair_sort_key(b);
	};
	if (scheduler != nullptr && active_count >= kParallelActiveThreshold &&
	    (m_pair_chunks.size() >= chunk_count || m_pair_chunks.try_resize(chunk_count) == ErrorCode::Ok)) {
		// Single-sector dense high-velocity uniform-grid fast path (never triggers on coherent stacks or multi-sector TLAS).
		if (active_count >= 512u && m_dynamic != nullptr && m_dynamic->sectors.size() == 1u &&
		    m_dynamic->overflow.empty() && m_dynamic->last_high_breakout) {
			if (find_pairs_single_sector_grid(bodies, out_pairs, scheduler, tier)) {
				return;
			}
		}
		const uint32_t body_slot_count = static_cast<uint32_t>(bodies.size());
		const uint32_t max_slot = (body_slot_count > 0u) ? (body_slot_count - 1u) : 0u;
		// Fused dynamic-width 8-bit LSB radix (32 KB write tails in 64 KB L1D) skips per-chunk sorts up to 1M slots.
		const bool use_radix = (static_cast<uint32_t>(std::bit_width(max_slot)) <= 20u);
		for (uint32_t c = 0u; c < chunk_count; ++c) m_pair_chunks[c].clear();
		scheduler->parallel_for(chunk_count, 1u, [&](uint32_t begin, uint32_t end) {
			for (uint32_t c = begin; c < end; ++c) {
				auto &chunk = m_pair_chunks[c];
				const uint32_t lo = c * kParallelGrainSize, hi = std::min(lo + kParallelGrainSize, active_count);
				for (uint32_t i = lo; i < hi; ++i) collect_pairs_for_slot(active_slots[i], bodies, chunk);
				if (!use_radix && chunk.size() > 1u) std::sort(chunk.begin(), chunk.end(), pair_cmp);
			}
		}, tier);
		std::size_t total = 0u;
		uint32_t non_empty = 0u;
		uint32_t single_chunk = 0u;
		for (uint32_t c = 0u; c < chunk_count; ++c) {
			const std::size_t sz = m_pair_chunks[c].size();
			if (sz > 0u) {
				total += sz;
				single_chunk = c;
				++non_empty;
			}
		}
		if (total == 0u) return;
		if (out_pairs.try_resize(total) != ErrorCode::Ok) return;
		BroadPhasePair *dst = out_pairs.data();
		if (non_empty == 1u) {
			std::copy_n(m_pair_chunks[single_chunk].data(), total, dst);
			if (use_radix && total > 1u) std::sort(dst, dst + total, pair_cmp);
			return;
		}
		if (use_radix && total > 512u) {
			if (bp_detail::radix_sort_pairs_from_chunks(
			        m_pair_chunks.span().subspan(0u, chunk_count), total, max_slot,
			        m_radix_scratch_a, m_radix_scratch_b, dst)) {
				return;
			}
		}
		constexpr uint32_t kMaxLoserMerge = 256u;
		if (!use_radix && total > 512u && non_empty <= kMaxLoserMerge) {
			bp_detail::loser_tree_merge_pairs(m_pair_chunks.span().subspan(0u, chunk_count), non_empty, dst);
			return;
		}
		std::size_t offset = 0u;
		for (uint32_t c = 0u; c < chunk_count; ++c) {
			const auto &chunk = m_pair_chunks[c];
			if (!chunk.empty()) {
				std::copy_n(chunk.data(), chunk.size(), dst + offset);
				offset += chunk.size();
			}
		}
		std::sort(out_pairs.begin(), out_pairs.end(), pair_cmp);
		return;
	}
	for (uint32_t slot_a : active_slots) collect_pairs_for_slot(slot_a, bodies, out_pairs);
	if (out_pairs.size() > 1u) std::sort(out_pairs.begin(), out_pairs.end(), pair_cmp);
}

void SpaceBroadphase::query_aabb(
	const SpaceBounds &box, const QueryFilter &filter, void (*on_slot)(void *, uint32_t), void *user) const noexcept {
	if (on_slot == nullptr || !is_valid_finite_bounds(box) || filter.layer_mask == 0ull) return;
	if (filter.include_static && m_static != nullptr) m_static->query_aabb_cb(box, filter, on_slot, user);
	if ((filter.include_dynamic || filter.include_kinematic) && m_dynamic != nullptr) {
		m_dynamic->query_aabb_cb(box, filter, on_slot, user);
	}
}

void SpaceBroadphase::query_ray(
	const SpaceRay &ray, const QueryFilter &filter, void (*on_slot)(void *, uint32_t), void *user) const noexcept {
	if (on_slot == nullptr || filter.layer_mask == 0ull || ray.max_t < 0.0 || !ray.origin.is_finite()) return;
	const double dir_len_sq = ray.direction.length_sq();
	if (dir_len_sq <= 0.0 || !std::isfinite(dir_len_sq)) return;
	const double dir_len = std::sqrt(dir_len_sq);
	const SpaceRay unit_ray{ray.origin, ray.direction / dir_len, ray.max_t * dir_len};
	if (filter.include_static && m_static != nullptr) m_static->query_ray_cb(ray, unit_ray, filter, on_slot, user);
	if ((filter.include_dynamic || filter.include_kinematic) && m_dynamic != nullptr) {
		m_dynamic->query_ray_cb(ray, unit_ray, filter, on_slot, user);
	}
}

void SpaceBroadphase::query_sphere(
	const matter::SpacePos &center, double radius, const QueryFilter &filter,
	void (*on_slot)(void *, uint32_t), void *user) const noexcept {
	if (on_slot == nullptr || filter.layer_mask == 0ull || radius < 0.0 || !std::isfinite(radius) || !center.is_finite()) {
		return;
	}
	if (filter.include_static && m_static != nullptr) m_static->query_sphere_cb(center, radius, filter, on_slot, user);
	if ((filter.include_dynamic || filter.include_kinematic) && m_dynamic != nullptr) {
		m_dynamic->query_sphere_cb(center, radius, filter, on_slot, user);
	}
}

void SpaceBroadphase::query_swept_aabb(
	const SpaceBounds &start_bounds, math::SimdDVec3 disp, const QueryFilter &filter,
	double &io_max_t, void (*on_slot)(void *, uint32_t, double &), void *user) const noexcept {
	if (on_slot == nullptr || filter.layer_mask == 0ull || !is_valid_finite_bounds(start_bounds) ||
	    !disp.is_finite() || io_max_t < 0.0 || !std::isfinite(io_max_t)) {
		return;
	}
	if (filter.include_static && m_static != nullptr) {
		m_static->query_swept_aabb_cb(start_bounds, disp, filter, io_max_t, on_slot, user);
	}
	if ((filter.include_dynamic || filter.include_kinematic) && m_dynamic != nullptr) {
		m_dynamic->query_swept_aabb_cb(start_bounds, disp, filter, io_max_t, on_slot, user);
	}
}

} // namespace boil::spatial

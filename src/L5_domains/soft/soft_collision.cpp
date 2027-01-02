// Boil Physics Engine — Layer 5 Soft-Body-vs-Soft-Body Spatial-Hash Collision
// SPDX-License-Identifier: MIT

#include "L5_domains/soft/soft_collision.hpp"
#include "L5_domains/soft/soft_triangle_mesh.hpp"

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/spherical_terrain.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace boil::soft {
namespace {

inline constexpr float kMinCellSize = 0.05f;
inline constexpr float kMinNormalLen = 1e-6f;
inline constexpr float kMaxCellCoordF = 2147483520.0f; // largest float strictly below 2^31

[[nodiscard]] inline uint32_t cell_coord(float v, float inv_cell) noexcept {
	const float floored = std::floor(v * inv_cell);
	const int32_t clamped = static_cast<int32_t>(std::clamp(floored, -kMaxCellCoordF, kMaxCellCoordF));
	return static_cast<uint32_t>(clamped);
}

[[nodiscard]] inline uint32_t hash_cell(uint32_t cx, uint32_t cy, uint32_t cz) noexcept {
	return (cx * 73856093u) ^ (cy * 19349663u) ^ (cz * 83492791u);
}

[[nodiscard]] inline float estimate_mesh_spacing(const SoftBodySim &s) noexcept {
	const uint32_t n = s.vertex_count();
	if (n < 2u) return 0.0f;
	const auto px = s.pos_x(), py = s.pos_y(), pz = s.pos_z();
	float min_d = 1.0e30f;
	const uint32_t stride = std::max(1u, (n - 1u) / 16u);
	for (uint32_t i = 0u; i + 1u < n; i += stride) {
		const float dx = px[i + 1u] - px[i], dy = py[i + 1u] - py[i], dz = pz[i + 1u] - pz[i];
		const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
		if (d > 1.0e-3f && d < min_d) min_d = d;
	}
	return (min_d < 1.0e20f) ? min_d : 0.0f;
}

} // namespace

SoftCollisionStats resolve_soft_body_pair_collisions(
	SoftBodySim &a,
	SoftBodySim &b,
	const SoftCollisionConfig &cfg,
	float dt) noexcept {
	(void)dt;
	SoftCollisionStats stats{};
	if (&a == &b) {
		return stats;
	}

	const uint32_t na = a.vertex_count();
	const uint32_t nb = b.vertex_count();
	if (na == 0u || nb == 0u) {
		return stats;
	}
	if (!std::isfinite(cfg.contact_thickness) || cfg.contact_thickness <= 0.0f || cfg.max_iterations == 0u) {
		return stats;
	}

	const float stiffness = std::isfinite(cfg.stiffness) ? std::clamp(cfg.stiffness, 0.0f, 1.0f) : 0.0f;
	if (stiffness <= 0.0f) {
		return stats;
	}
	const float friction = std::isfinite(cfg.friction) ? std::clamp(cfg.friction, 0.0f, 1.0f) : 0.0f;
	const float mesh_dx = std::max(estimate_mesh_spacing(a), estimate_mesh_spacing(b));
	const float thickness = std::clamp(std::max(cfg.contact_thickness, 0.72f * mesh_dx), kMinCellSize, 1.5f);
	const float h_sq = thickness * thickness;

	spatial::SpaceBounds bounds_a = a.aggregate_bounds();
	const spatial::SpaceBounds bounds_b = b.aggregate_bounds();
	bounds_a.pad(static_cast<double>(thickness));
	if (!bounds_a.overlaps(bounds_b)) {
		return stats;
	}

	const math::SimdVec3 origin_b_rel_a = (b.origin() - a.origin()).to_vec3f();
	if (!origin_b_rel_a.is_finite()) {
		return stats;
	}
	const math::SimdVec3 fallback_n =
		(a.origin() - b.origin()).to_vec3f().normalized_or(math::SimdVec3::unit_x());

	const float cell_size = std::max(thickness, kMinCellSize);
	const float inv_cell = 1.0f / cell_size;

	const std::size_t min_buckets = std::max<std::size_t>(16u, static_cast<std::size_t>(nb) * 2u);
	const std::size_t table_size = std::bit_ceil(min_buckets);
	const uint32_t table_mask = static_cast<uint32_t>(table_size - 1u);

	constexpr std::size_t kStackBuckets = 1024u, kStackVerts = 512u;
	alignas(64) uint32_t stack_head[kStackBuckets];
	alignas(64) uint32_t stack_next[kStackVerts];
	core::AlignedBuffer<uint32_t, 64> heap_head, heap_next;
	uint32_t *cell_head = nullptr, *cell_next = nullptr;
	if (table_size <= kStackBuckets && nb <= kStackVerts) {
		cell_head = stack_head;
		cell_next = stack_next;
		std::fill_n(cell_head, table_size, kInvalidIndex);
	} else {
		if (heap_head.try_resize(table_size, kInvalidIndex) != ErrorCode::Ok ||
		    heap_next.try_resize(nb, kInvalidIndex) != ErrorCode::Ok) {
			return stats;
		}
		cell_head = heap_head.data();
		cell_next = heap_next.data();
	}

	auto ax = a.pos_x_mut();
	auto ay = a.pos_y_mut();
	auto az = a.pos_z_mut();
	auto avx = a.vel_x_mut();
	auto avy = a.vel_y_mut();
	auto avz = a.vel_z_mut();
	const auto aw = a.inv_masses();

	auto bx = b.pos_x_mut();
	auto by = b.pos_y_mut();
	auto bz = b.pos_z_mut();
	auto bvx = b.vel_x_mut();
	auto bvy = b.vel_y_mut();
	auto bvz = b.vel_z_mut();
	const auto bw = b.inv_masses();

	bool modified_a = false;
	bool modified_b = false;

	for (uint32_t iter = 0u; iter < cfg.max_iterations; ++iter) {
		if (iter > 0u) {
			std::fill_n(cell_head, table_size, kInvalidIndex);
		}

		// Insert in reverse index order so bucket chains traverse ascending vertex index deterministically.
		for (uint32_t r = nb; r > 0u; --r) {
			const uint32_t j = r - 1u;
			const math::SimdVec3 pb_rel(
				bx[j] + origin_b_rel_a.x(),
				by[j] + origin_b_rel_a.y(),
				bz[j] + origin_b_rel_a.z());
			if (!pb_rel.is_finite()) {
				cell_next[j] = kInvalidIndex;
				continue;
			}
			const uint32_t cx = cell_coord(pb_rel.x(), inv_cell);
			const uint32_t cy = cell_coord(pb_rel.y(), inv_cell);
			const uint32_t cz = cell_coord(pb_rel.z(), inv_cell);
			const uint32_t bucket = hash_cell(cx, cy, cz) & table_mask;
			cell_next[j] = cell_head[bucket];
			cell_head[bucket] = j;
		}

		uint32_t iter_contacts = 0u;
		for (uint32_t i = 0u; i < na; ++i) {
			math::SimdVec3 pa(ax[i], ay[i], az[i]);
			if (!pa.is_finite()) {
				continue;
			}
			math::SimdVec3 va(avx[i], avy[i], avz[i]);
			const float wa = aw[i];
			const uint32_t base_cx = cell_coord(pa.x(), inv_cell);
			const uint32_t base_cy = cell_coord(pa.y(), inv_cell);
			const uint32_t base_cz = cell_coord(pa.z(), inv_cell);
			bool hit_i = false;

			for (int32_t dz = -1; dz <= 1; ++dz) {
				const uint32_t ncz = base_cz + static_cast<uint32_t>(dz);
				for (int32_t dy = -1; dy <= 1; ++dy) {
					const uint32_t ncy = base_cy + static_cast<uint32_t>(dy);
					for (int32_t dx = -1; dx <= 1; ++dx) {
						const uint32_t ncx = base_cx + static_cast<uint32_t>(dx);
						const uint32_t bucket = hash_cell(ncx, ncy, ncz) & table_mask;
						for (uint32_t j = cell_head[bucket]; j != kInvalidIndex; j = cell_next[j]) {
							const float wb = bw[j];
							const float w_sum = wa + wb;
							if (w_sum <= 0.0f) {
								continue;
							}
							const math::SimdVec3 pb_local(bx[j], by[j], bz[j]);
							if (!pb_local.is_finite()) {
								continue;
							}
							const math::SimdVec3 d_vec = pa - (pb_local + origin_b_rel_a);
							const float d_sq = d_vec.length_sq();
							if (d_sq >= h_sq) {
								continue;
							}

							const float d = std::sqrt(d_sq);
							const float pen = thickness - d;
							const math::SimdVec3 n = (d > kMinNormalLen) ? (d_vec / d) : fallback_n;
							const float inv_w_sum = 1.0f / w_sum;
							const float corr = stiffness * pen;

							math::SimdVec3 pb_new = pb_local;
							if (wa > 0.0f) {
								pa += n * (corr * (wa * inv_w_sum));
								hit_i = true;
								modified_a = true;
							}
							if (wb > 0.0f) {
								pb_new -= n * (corr * (wb * inv_w_sum));
								modified_b = true;
							}

							const math::SimdVec3 vb(bvx[j], bvy[j], bvz[j]);
							const math::SimdVec3 v_rel = va - vb;
							const float vn = math::SimdVec3::dot(v_rel, n);
							if (vn < 0.0f) {
								const math::SimdVec3 v_t = v_rel - n * vn;
								const math::SimdVec3 impulse = n * (-vn * inv_w_sum) - v_t * (friction * inv_w_sum);
								if (wa > 0.0f) {
									va += impulse * wa;
									hit_i = true;
									modified_a = true;
								}
								if (wb > 0.0f) {
									const math::SimdVec3 vb_new = vb - impulse * wb;
									bvx[j] = vb_new.x();
									bvy[j] = vb_new.y();
									bvz[j] = vb_new.z();
									modified_b = true;
								}
							}

							if (wb > 0.0f) {
								bx[j] = pb_new.x();
								by[j] = pb_new.y();
								bz[j] = pb_new.z();
							}

							++stats.contact_pairs;
							++iter_contacts;
							stats.max_penetration = std::max(stats.max_penetration, pen);
						}
					}
				}
			}

			if (hit_i) {
				ax[i] = pa.x();
				ay[i] = pa.y();
				az[i] = pa.z();
				avx[i] = va.x();
				avy[i] = va.y();
				avz[i] = va.z();
			}
		}

		if (iter_contacts == 0u) {
			break;
		}
	}

	if (modified_a) {
		a.mark_dirty_for_gpu();
	}
	if (modified_b) {
		b.mark_dirty_for_gpu();
	}
	return stats;
}

namespace {

inline constexpr uint32_t kMaxShapeDepth = 16u;

[[nodiscard]] inline math::SimdVec3 mask_lin_dof_f32(math::SimdVec3 v, uint8_t m) noexcept {
	return math::SimdVec3(
		(m & matter::kDofTx) ? v.x() : 0.0f,
		(m & matter::kDofTy) ? v.y() : 0.0f,
		(m & matter::kDofTz) ? v.z() : 0.0f);
}

[[nodiscard]] inline math::SimdVec3 apply_world_inv_inertia_f32(
	const math::SimdQuat &q, math::SimdVec3 inv_i, math::SimdVec3 wv, uint8_t m) noexcept
{
	const math::SimdVec3 masked(
		(m & matter::kDofRx) ? wv.x() : 0.0f,
		(m & matter::kDofRy) ? wv.y() : 0.0f,
		(m & matter::kDofRz) ? wv.z() : 0.0f);
	if (masked.length_sq() <= 0.0f) return math::SimdVec3::zero();
	const math::SimdVec3 loc = q.inv_rotate(masked);
	const math::SimdVec3 w = q.rotate(math::SimdVec3(loc.x() * inv_i.x(), loc.y() * inv_i.y(), loc.z() * inv_i.z()));
	return math::SimdVec3(
		(m & matter::kDofRx) ? w.x() : 0.0f,
		(m & matter::kDofRy) ? w.y() : 0.0f,
		(m & matter::kDofRz) ? w.z() : 0.0f);
}

// Exact closest point on triangle (a, b, c) for exterior ConvexHull queries (Ericson, Real-Time Collision Detection).
[[nodiscard]] inline math::SimdVec3 closest_point_on_triangle(
	math::SimdVec3 p, math::SimdVec3 a, math::SimdVec3 b, math::SimdVec3 c) noexcept
{
	const math::SimdVec3 ab = b - a, ac = c - a, ap = p - a;
	const float d1 = math::SimdVec3::dot(ab, ap), d2 = math::SimdVec3::dot(ac, ap);
	if (d1 <= 0.0f && d2 <= 0.0f) return a;
	const math::SimdVec3 bp = p - b;
	const float d3 = math::SimdVec3::dot(ab, bp), d4 = math::SimdVec3::dot(ac, bp);
	if (d3 >= 0.0f && d4 <= d3) return b;
	const float vc = d1 * d4 - d3 * d2;
	if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + ab * (d1 / (d1 - d3));
	const math::SimdVec3 cp = p - c;
	const float d5 = math::SimdVec3::dot(ab, cp), d6 = math::SimdVec3::dot(ac, cp);
	if (d6 >= 0.0f && d5 <= d6) return c;
	const float vb = d5 * d2 - d1 * d6;
	if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + ac * (d2 / (d2 - d6));
	const float va = d3 * d6 - d5 * d4;
	if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
		return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
	const float denom = 1.0f / (va + vb + vc);
	return a + ab * (vb * denom) + ac * (vc * denom);
}

[[nodiscard]] bool closest_point_convex_hull(const geom::ConvexHull &hull, math::SimdVec3 p, geom::ClosestPointResult &out) noexcept {
	if (!hull.valid()) return false;
	const float cr = hull.convex_radius();
	float max_d = -1.0e30f;
	math::SimdVec3 best_fn = math::SimdVec3::unit_y();
	for (const auto &f : hull.faces()) {
		const float d = math::SimdVec3::dot(f.normal, p) + f.d;
		if (d > max_d) { max_d = d; best_fn = f.normal; }
	}
	if (max_d <= 0.0f) {
		out.normal = best_fn;
		out.signed_distance = max_d - cr;
		out.point = p - best_fn * out.signed_distance;
		return true;
	}
	const auto verts = hull.vertices();
	const auto fverts = hull.face_vertices();
	float best_d2 = 1.0e30f;
	math::SimdVec3 best_q = p;
	for (const auto &f : hull.faces()) {
		if (f.vertex_count < 3u) continue;
		const math::SimdVec3 v0 = verts[fverts[f.first_index]];
		for (uint32_t k = 1u; k + 1u < f.vertex_count; ++k) {
			const math::SimdVec3 q = closest_point_on_triangle(p, v0, verts[fverts[f.first_index + k]], verts[fverts[f.first_index + k + 1u]]);
			const float d2 = (p - q).length_sq();
			if (d2 < best_d2) { best_d2 = d2; best_q = q; }
		}
	}
	const float dist = std::sqrt(best_d2);
	const math::SimdVec3 n = (dist > kMinNormalLen) ? ((p - best_q) / dist) : best_fn;
	out.normal = n;
	out.signed_distance = dist - cr;
	out.point = best_q + n * cr;
	return true;
}

struct Affine3 {
	math::SimdVec3 c0 = math::SimdVec3::unit_x();
	math::SimdVec3 c1 = math::SimdVec3::unit_y();
	math::SimdVec3 c2 = math::SimdVec3::unit_z();
	math::SimdVec3 t = math::SimdVec3::zero();

	[[nodiscard]] math::SimdVec3 apply_point(math::SimdVec3 v) const noexcept {
		return c0 * v.x() + c1 * v.y() + c2 * v.z() + t;
	}
	[[nodiscard]] math::SimdVec3 apply_dir(math::SimdVec3 v) const noexcept {
		return c0 * v.x() + c1 * v.y() + c2 * v.z();
	}
	[[nodiscard]] Affine3 compose(const Affine3 &child) const noexcept {
		return Affine3{apply_dir(child.c0), apply_dir(child.c1), apply_dir(child.c2), apply_point(child.t)};
	}
	[[nodiscard]] bool invert(Affine3 &out_inv, float &out_min_scale) const noexcept {
		const math::SimdVec3 r0 = math::SimdVec3::cross(c1, c2);
		const math::SimdVec3 r1 = math::SimdVec3::cross(c2, c0);
		const math::SimdVec3 r2 = math::SimdVec3::cross(c0, c1);
		const float det = math::SimdVec3::dot(c0, r0);
		if (!std::isfinite(det) || std::abs(det) < 1e-12f) return false;
		const float inv_det = 1.0f / det;
		const math::SimdVec3 i0 = r0 * inv_det, i1 = r1 * inv_det, i2 = r2 * inv_det;
		out_inv.c0 = math::SimdVec3(i0.x(), i1.x(), i2.x());
		out_inv.c1 = math::SimdVec3(i0.y(), i1.y(), i2.y());
		out_inv.c2 = math::SimdVec3(i0.z(), i1.z(), i2.z());
		out_inv.t = -(out_inv.c0 * t.x() + out_inv.c1 * t.y() + out_inv.c2 * t.z());
		const float inv_norm = std::max({out_inv.c0.length(), out_inv.c1.length(), out_inv.c2.length()});
		out_min_scale = (inv_norm > 1e-8f) ? (1.0f / inv_norm) : 1.0f;
		return true;
	}
	[[nodiscard]] math::SimdVec3 transform_normal_from_inv(const Affine3 &inv, math::SimdVec3 n_loc) const noexcept {
		// Inverse-transpose M^-T * n_loc = rows of M^-1 dotted with n_loc.
		const float det = math::SimdVec3::dot(c0, math::SimdVec3::cross(c1, c2));
		const float sign = (det < 0.0f) ? -1.0f : 1.0f;
		const math::SimdVec3 nw(
			math::SimdVec3::dot(inv.c0, n_loc) * sign,
			math::SimdVec3::dot(inv.c1, n_loc) * sign,
			math::SimdVec3::dot(inv.c2, n_loc) * sign);
		return nw.normalized_or(math::SimdVec3::unit_y());
	}
};

[[nodiscard]] inline Affine3 affine_from_trs(math::SimdVec3 pos, math::SimdQuat rot, math::SimdVec3 scale) noexcept {
	const math::SimdMat44 r = math::SimdMat44::from_quat(rot);
	return Affine3{math::SimdVec3(r.c[0]) * scale.x(), math::SimdVec3(r.c[1]) * scale.y(), math::SimdVec3(r.c[2]) * scale.z(), pos};
}

[[nodiscard]] bool eval_shape_sdf_world(
	const geom::ShapeStore &shapes, ShapeHandle h, math::SimdVec3 p_world, const Affine3 &to_world,
	float query_pad, uint32_t depth, float &out_sd, math::SimdVec3 &out_n) noexcept
{
	if (depth >= kMaxShapeDepth) return false;
	const geom::ShapeRecord *rec = shapes.find(h);
	if (rec == nullptr) return false;

	switch (rec->kind) {
	case geom::ShapeKind::Sphere:
	case geom::ShapeKind::Box:
	case geom::ShapeKind::Capsule:
	case geom::ShapeKind::TaperedCapsule:
	case geom::ShapeKind::Cylinder:
	case geom::ShapeKind::TaperedCylinder:
	case geom::ShapeKind::ConvexHull: {
		Affine3 inv{};
		float min_s = 1.0f;
		if (!to_world.invert(inv, min_s)) return false;
		const math::SimdVec3 p_loc = inv.apply_point(p_world);
		geom::ClosestPointResult cp{};
		if (rec->kind == geom::ShapeKind::ConvexHull) {
			const geom::ConvexHull *hull = shapes.hull(rec->payload_index);
			if (hull == nullptr || !closest_point_convex_hull(*hull, p_loc, cp)) return false;
		} else {
			cp = geom::closest_point(rec->primitive, p_loc);
		}
		const math::SimdVec3 q_w = to_world.apply_point(cp.point);
		const math::SimdVec3 diff = p_world - q_w;
		const float dist_w = diff.length();
		if (cp.signed_distance > 0.0f) {
			out_sd = dist_w;
			out_n = (dist_w > kMinNormalLen) ? (diff / dist_w) : to_world.transform_normal_from_inv(inv, cp.normal);
		} else {
			out_sd = -dist_w;
			out_n = to_world.transform_normal_from_inv(inv, cp.normal);
		}
		return true;
	}
	case geom::ShapeKind::Compound: {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr || comp->active_child_count() == 0u) return false;
		Affine3 inv{};
		float min_s = 1.0f;
		if (!to_world.invert(inv, min_s)) return false;
		const math::SimdVec3 p_loc = inv.apply_point(p_world);
		const float loc_pad = query_pad / std::max(min_s, 1e-4f);
		const geom::LocalBounds qbox{p_loc - math::SimdVec3::splat(loc_pad), p_loc + math::SimdVec3::splat(loc_pad)};
		constexpr uint32_t kStackChildren = 32u;
		uint32_t stack_children[kStackChildren];
		core::AlignedBuffer<uint32_t, 64> heap_children;
		uint32_t *ch_ptr = stack_children, ch_count = 0u;
		bool ch_heap = false;
		comp->query_aabb(qbox, [&](uint32_t cidx) noexcept {
			if (!ch_heap && ch_count < kStackChildren) { stack_children[ch_count++] = cidx; return; }
			if (!ch_heap) {
				if (heap_children.try_reserve(kStackChildren * 2u) != ErrorCode::Ok) return;
				for (uint32_t k = 0u; k < ch_count; ++k) (void)heap_children.try_push_back(stack_children[k]);
				ch_heap = true;
			}
			if (heap_children.try_push_back(cidx) == ErrorCode::Ok) { ch_ptr = heap_children.data(); ch_count = static_cast<uint32_t>(heap_children.size()); }
		});
		if (ch_count == 0u) return false;
		std::span<uint32_t> hit_children(ch_ptr, ch_count);
		std::sort(hit_children.begin(), hit_children.end());
		bool any = false;
		float best_sd = 1.0e30f;
		math::SimdVec3 best_n = math::SimdVec3::unit_y();
		const auto children = comp->children();
		for (const uint32_t cidx : hit_children) {
			const auto &ch = children[cidx];
			const Affine3 child_to_w = to_world.compose(affine_from_trs(ch.pos, ch.rot, ch.scale));
			float sd = 0.0f;
			math::SimdVec3 cn = math::SimdVec3::unit_y();
			if (eval_shape_sdf_world(shapes, ch.shape, p_world, child_to_w, query_pad, depth + 1u, sd, cn) && sd < best_sd) {
				best_sd = sd; best_n = cn; any = true;
			}
		}
		if (any) { out_sd = best_sd; out_n = best_n; }
		return any;
	}
	case geom::ShapeKind::Plane: {
		Affine3 inv{}; float min_s = 1.0f;
		if (!to_world.invert(inv, min_s)) return false;
		const math::SimdVec3 p_loc = inv.apply_point(p_world);
		const math::SimdVec3 n_loc = rec->primitive.data.plane.normal.normalized_or(math::SimdVec3::unit_y());
		const float sd_loc = math::SimdVec3::dot(n_loc, p_loc) + rec->primitive.data.plane.constant;
		out_n = to_world.transform_normal_from_inv(inv, n_loc);
		out_sd = math::SimdVec3::dot(p_world - to_world.apply_point(p_loc - n_loc * sd_loc), out_n);
		return std::isfinite(out_sd);
	}
	case geom::ShapeKind::HeightField: {
		const geom::HeightFieldGrid *hf = shapes.heightfield(rec->payload_index);
		if (hf == nullptr || !hf->is_initialized()) return false;
		Affine3 inv{}; float min_s = 1.0f;
		if (!to_world.invert(inv, min_s)) return false;
		const math::SimdVec3 p_loc = inv.apply_point(p_world);
		const geom::HeightSample hs = hf->sample_height(p_loc.x(), p_loc.z());
		if (!hs.valid) return false;
		out_n = to_world.transform_normal_from_inv(inv, hs.normal);
		out_sd = math::SimdVec3::dot(p_world - to_world.apply_point(math::SimdVec3(p_loc.x(), hs.height, p_loc.z())), out_n);
		return std::isfinite(out_sd);
	}
	case geom::ShapeKind::SdfVolume: {
		const geom::SdfVolume *sdf = shapes.sdf(rec->payload_index);
		if (sdf == nullptr || !sdf->is_initialized()) return false;
		Affine3 inv{}; float min_s = 1.0f;
		if (!to_world.invert(inv, min_s)) return false;
		const math::SimdVec3 p_loc = inv.apply_point(p_world);
		const geom::SdfSample ss = sdf->sample_sdf(p_loc);
		if (!ss.valid || !std::isfinite(ss.distance)) return false;
		out_n = to_world.transform_normal_from_inv(inv, ss.normal);
		out_sd = math::SimdVec3::dot(p_world - to_world.apply_point(p_loc - ss.normal * ss.distance), out_n);
		return std::isfinite(out_sd);
	}
	case geom::ShapeKind::Scaled:
		return eval_shape_sdf_world(shapes, rec->decorator.child, p_world,
			to_world.compose(affine_from_trs(math::SimdVec3::zero(), math::SimdQuat::identity(), rec->decorator.scale)),
			query_pad, depth + 1u, out_sd, out_n);
	case geom::ShapeKind::Transformed:
		return eval_shape_sdf_world(shapes, rec->decorator.child, p_world,
			to_world.compose(affine_from_trs(rec->decorator.translation, rec->decorator.rotation, math::SimdVec3::splat(1.0f))),
			query_pad, depth + 1u, out_sd, out_n);
	case geom::ShapeKind::OffsetCom:
		return eval_shape_sdf_world(shapes, rec->decorator.child, p_world,
			to_world.compose(affine_from_trs(-rec->decorator.com_offset, math::SimdQuat::identity(), math::SimdVec3::splat(1.0f))),
			query_pad, depth + 1u, out_sd, out_n);
	default:
		return false;
	}
}

[[nodiscard]] bool is_welded_to_body(std::span<const PinConstraint> pins, uint32_t v, uint32_t slot) noexcept {
	for (const PinConstraint &pin : pins)
		if (pin.vertex == v && pin.body_slot == slot && pin.rest_length <= 0.0f) return true;
	return false;
}

void resolve_soft_vs_spherical_terrain(
	const SoftBodySim &soft,
	const geom::SphericalHeightField &st,
	const matter::SpacePos &body_pos,
	const math::DQuat &body_rot,
	const math::SimdDVec3 &body_vel,
	const math::SimdDVec3 &body_omega,
	std::span<float> px, std::span<float> py, std::span<float> pz,
	std::span<float> vx, std::span<float> vy, std::span<float> vz,
	std::span<const float> inv_m_v,
	float thickness, float stiffness, float friction,
	bool &io_modified_soft,
	SoftCollisionStats &io_stats) noexcept
{
	if (!st.is_initialized()) return;
	const uint32_t nv = static_cast<uint32_t>(inv_m_v.size());
	const double radius_d = static_cast<double>(thickness);
	const double max_r = st.max_radius_m() + radius_d;
	const double max_r_sq = max_r * max_r;
	const matter::SpacePos origin = soft.origin();

	for (uint32_t i = 0u; i < nv; ++i) {
		if (inv_m_v[i] <= 0.0f) continue;
		math::SimdVec3 p_v(px[i], py[i], pz[i]);
		const matter::SpacePos v_world = origin.translated(math::SimdDVec3::from_vec3f(p_v));
		const math::SimdDVec3 r_arm_d = v_world - body_pos;
		const math::SimdDVec3 p_rel = body_rot.inv_rotate(r_arm_d);
		if (p_rel.length_sq() > max_r_sq) continue;

		const geom::SphericalContact hit = st.collide_sphere(p_rel, radius_d);
		if (!hit.hit || hit.penetration <= 0.0) continue;

		const math::SimdVec3 n_w = body_rot.rotate(hit.normal).to_vec3f().normalized_or(math::SimdVec3::unit_y());
		const float pen = static_cast<float>(hit.penetration);
		p_v += n_w * (stiffness * pen);
		px[i] = p_v.x(); py[i] = p_v.y(); pz[i] = p_v.z();
		io_modified_soft = true;

		const math::SimdVec3 v_pt = (body_vel + math::SimdDVec3::cross(body_omega, r_arm_d)).to_vec3f();
		math::SimdVec3 vv(vx[i], vy[i], vz[i]);
		const math::SimdVec3 v_rel = vv - v_pt;
		const float vn = math::SimdVec3::dot(v_rel, n_w);
		if (vn < 0.0f) {
			const float j_n = -vn;
			math::SimdVec3 dv = n_w * j_n;
			const math::SimdVec3 v_t = v_rel - n_w * vn;
			const float vt_len = v_t.length();
			if (friction > 0.0f && vt_len > kMinNormalLen) {
				dv -= (v_t / vt_len) * std::min(vt_len, friction * j_n);
			}
			vv += dv;
			vx[i] = vv.x(); vy[i] = vv.y(); vz[i] = vv.z();
		}

		++io_stats.contact_pairs;
		io_stats.max_penetration = std::max(io_stats.max_penetration, pen);
	}
}

} // namespace

SoftCollisionStats resolve_soft_body_rigid_collisions(
	SoftBodySim &soft,
	matter::BodyStore &bodies,
	const geom::ShapeStore &shapes,
	const spatial::SpaceBroadphase &broadphase,
	const SoftRigidCollisionConfig &cfg,
	float dt) noexcept
{
	(void)dt;
	SoftCollisionStats stats{};
	const uint32_t nv = soft.vertex_count();
	if (nv == 0u || bodies.size() == 0u) return stats;
	const float thickness = std::isfinite(cfg.contact_thickness) ? std::max(cfg.contact_thickness, 0.0f) : 0.05f;
	const float stiffness = std::isfinite(cfg.stiffness) ? std::clamp(cfg.stiffness, 0.0f, 1.0f) : 0.90f;
	const float friction = std::isfinite(cfg.friction) ? std::clamp(cfg.friction, 0.0f, 1.0f) : 0.45f;
	if (stiffness <= 0.0f) return stats;

	spatial::SpaceBounds sb_bounds = soft.aggregate_bounds();
	if (!sb_bounds.is_valid()) return stats;
	sb_bounds.pad(static_cast<double>(thickness) + 0.15);

	constexpr uint32_t kStackCands = 64u;
	uint32_t stack_cands[kStackCands], stack_valid[kStackCands];
	core::AlignedBuffer<uint32_t, 64> heap_cands, heap_valid;
	uint32_t *cand_ptr = stack_cands, cand_count = 0u;
	bool cand_heap = false;
	spatial::QueryFilter filter{};
	broadphase.query_aabb(sb_bounds, filter, [&](uint32_t slot) noexcept {
		if (!cand_heap && cand_count < kStackCands) { stack_cands[cand_count++] = slot; return; }
		if (!cand_heap) {
			if (heap_cands.try_reserve(kStackCands * 2u) != ErrorCode::Ok) return;
			for (uint32_t k = 0u; k < cand_count; ++k) (void)heap_cands.try_push_back(stack_cands[k]);
			cand_heap = true;
		}
		if (heap_cands.try_push_back(slot) == ErrorCode::Ok) { cand_ptr = heap_cands.data(); cand_count = static_cast<uint32_t>(heap_cands.size()); }
	});
	if (cand_count == 0u) return stats;
	std::span<uint32_t> candidates(cand_ptr, cand_count);
	std::sort(candidates.begin(), candidates.end());

	// Filter to eligible shapes before touching soft vertex buffers (avoids unnecessary GPU readback!).
	uint32_t *valid_ptr = stack_valid, valid_count = 0u;
	if (cand_count > kStackCands) {
		if (heap_valid.try_reserve(cand_count) != ErrorCode::Ok) return stats;
		valid_ptr = heap_valid.data();
	}
	const auto sh_col = bodies.shapes();
	const auto sensor_col = bodies.is_sensor_flags();
	for (const uint32_t slot : candidates) {
		if (slot >= bodies.size()) continue;
		if (slot < sensor_col.size() && sensor_col[slot] != 0u) continue;
		const geom::ShapeRecord *rec = shapes.find(sh_col[slot]);
		if (rec == nullptr || rec->kind == geom::ShapeKind::Empty) continue;
		if (rec->kind != geom::ShapeKind::Plane && rec->kind != geom::ShapeKind::SdfVolume && !rec->local_bounds.is_valid()) continue;
		valid_ptr[valid_count++] = slot;
	}
	if (valid_count == 0u) return stats;
	std::span<const uint32_t> valid_slots(valid_ptr, valid_count);

	auto px = soft.pos_x_mut(), py = soft.pos_y_mut(), pz = soft.pos_z_mut();
	auto vx = soft.vel_x_mut(), vy = soft.vel_y_mut(), vz = soft.vel_z_mut();
	const auto inv_m_v = soft.inv_masses();
	const auto pins = soft.pins();
	const auto pos_col = bodies.positions();
	const auto rot_col = bodies.rotations();
	const auto invm_col = bodies.inv_masses();
	const auto invi_col = bodies.inv_inertia_diags();
	const auto irot_col = bodies.inertia_rots();
	const auto dof_col = bodies.dof_masks();
	const auto mt_col = bodies.motion_types();
	const uint8_t kDyn = static_cast<uint8_t>(matter::MotionType::Dynamic);
	bool modified_soft = false;

	for (const uint32_t slot : valid_slots) {
		const geom::ShapeRecord *rec = shapes.find(sh_col[slot]);
		const BodyHandle bh = bodies.handle_at_slot(slot);
		if (soft.is_ignored_body(bh)) continue;
		if (shape_contains_triangle_mesh(shapes, sh_col[slot])) {
			SoftTriangleMeshConfig tm_cfg{};
			tm_cfg.contact_thickness = thickness;
			tm_cfg.stiffness = stiffness;
			tm_cfg.friction = friction;
			const SoftTriangleMeshStats tm_stats = resolve_soft_vs_triangle_mesh_shape(
				soft, bodies, shapes, slot, sh_col[slot], MeshChildAffine::identity(), tm_cfg, dt);
			stats.contact_pairs += tm_stats.contact_pairs;
			stats.max_penetration = std::max(stats.max_penetration, tm_stats.max_penetration);
			if (rec->kind == geom::ShapeKind::TriangleMesh) continue;
		}
		if (rec->kind == geom::ShapeKind::SphericalTerrain) {
			const geom::SphericalHeightField *st = shapes.spherical_terrain(rec->payload_index);
			if (st != nullptr) {
				resolve_soft_vs_spherical_terrain(
					soft, *st, pos_col[slot], rot_col[slot],
					bodies.linear_velocities()[slot], bodies.angular_velocities()[slot],
					px, py, pz, vx, vy, vz, inv_m_v,
					thickness, stiffness, friction, modified_soft, stats);
			}
			continue;
		}
		const math::SimdDVec3 rel_d = pos_col[slot] - soft.origin();
		if (!rel_d.is_finite()) continue;
		const math::SimdVec3 rel_b = rel_d.to_vec3f();
		const math::SimdQuat q_b = rot_col[slot].to_quat_f32();
		const math::SimdQuat irot_b = irot_col[slot];
		const math::SimdQuat eff_q_b = (irot_b.x() == 0.0f && irot_b.y() == 0.0f && irot_b.z() == 0.0f)
			? q_b
			: (q_b * irot_b.normalized_or_identity()).normalized_or_identity();
		const Affine3 body_to_soft = affine_from_trs(rel_b, q_b, math::SimdVec3::splat(1.0f));
		const bool is_dyn = (mt_col[slot] == kDyn) && (invm_col[slot] > 0.0);
		const float wb_lin = is_dyn ? static_cast<float>(invm_col[slot]) : 0.0f;
		const math::SimdVec3 inv_i = is_dyn ? invi_col[slot] : math::SimdVec3::zero();
		const uint8_t dof = dof_col[slot];

		const bool use_sphere_cull = (rec->kind != geom::ShapeKind::Plane && rec->kind != geom::ShapeKind::SdfVolume && rec->local_bounds.is_valid());
		const float bound_r = use_sphere_cull ? (rec->local_bounds.half_extents().length() + rec->local_bounds.center().length() + thickness + 0.05f) : 0.0f;
		const float r_sq_max = bound_r * bound_r;
		math::SimdVec3 vb = bodies.linear_velocities()[slot].to_vec3f();
		math::SimdVec3 wb_ang = bodies.angular_velocities()[slot].to_vec3f();

		for (uint32_t i = 0u; i < nv; ++i) {
			const float wv = inv_m_v[i];
			if (wv <= 0.0f) continue;
			math::SimdVec3 p_v(px[i], py[i], pz[i]);
			const math::SimdVec3 d_rel = p_v - rel_b;
			if (use_sphere_cull && d_rel.length_sq() > r_sq_max) continue;
			if (is_welded_to_body(pins, i, slot)) continue;

			float sd = 0.0f;
			math::SimdVec3 n_w = math::SimdVec3::unit_y();
			if (!eval_shape_sdf_world(shapes, sh_col[slot], p_v, body_to_soft, thickness + 0.05f, 0u, sd, n_w) || sd >= thickness) continue;

			const float pen = thickness - sd;
			const math::SimdVec3 r_arm = p_v - rel_b;
			const math::SimdVec3 rxn = math::SimdVec3::cross(r_arm, n_w);
			const float wb_eff_n = is_dyn
				? (wb_lin * mask_lin_dof_f32(n_w, dof).length_sq() + math::SimdVec3::dot(rxn, apply_world_inv_inertia_f32(eff_q_b, inv_i, rxn, dof)))
				: 0.0f;
			const float k_n = wv + wb_eff_n;
			if (k_n <= 1e-12f) continue;

			p_v += n_w * (stiffness * pen * (wv / k_n));
			px[i] = p_v.x(); py[i] = p_v.y(); pz[i] = p_v.z();
			modified_soft = true;

			const math::SimdVec3 r_arm_c = p_v - rel_b;
			const math::SimdVec3 v_pt = vb + math::SimdVec3::cross(wb_ang, r_arm_c);
			math::SimdVec3 vv(vx[i], vy[i], vz[i]);
			const math::SimdVec3 v_rel = vv - v_pt;
			const float vn = math::SimdVec3::dot(v_rel, n_w);
			if (vn < 0.0f) {
				const float j_n = -vn / k_n;
				math::SimdVec3 imp = n_w * j_n;
				const math::SimdVec3 v_t = v_rel - n_w * vn;
				const float vt_len = v_t.length();
				if (friction > 0.0f && vt_len > kMinNormalLen) {
					const math::SimdVec3 t_hat = v_t / vt_len;
					const math::SimdVec3 rxt = math::SimdVec3::cross(r_arm_c, t_hat);
					const float wb_eff_t = is_dyn
						? (wb_lin * mask_lin_dof_f32(t_hat, dof).length_sq() + math::SimdVec3::dot(rxt, apply_world_inv_inertia_f32(eff_q_b, inv_i, rxt, dof)))
						: 0.0f;
					const float k_t = wv + wb_eff_t;
					if (k_t > 1e-12f) {
						const float j_t = std::min(vt_len / k_t, friction * j_n);
						imp -= t_hat * j_t;
					}
				}
				vv += imp * wv;
				vx[i] = vv.x(); vy[i] = vv.y(); vz[i] = vv.z();
				if (is_dyn) {
					(void)bodies.apply_impulse_at_offset(bh, -math::SimdDVec3::from_vec3f(imp), math::SimdDVec3::from_vec3f(r_arm_c), true);
					vb = bodies.linear_velocities()[slot].to_vec3f();
					wb_ang = bodies.angular_velocities()[slot].to_vec3f();
				}
			}

			++stats.contact_pairs;
			stats.max_penetration = std::max(stats.max_penetration, pen);
		}
	}

	if (modified_soft) soft.mark_dirty_for_gpu();
	return stats;
}

} // namespace boil::soft

// Boil Physics Engine — Layer 4 Narrowphase Batching, Fast Hashing & Inline Compound Unwrap
// SPDX-License-Identifier: MIT

#include "L4_spatial/narrowphase_batch.hpp"

#include "L2_geometry/box_box_sat_neon.hpp"
#include "L2_geometry/primitives.hpp"
#include "L4_spatial/manifold_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <utility>

namespace boil::spatial::np_batch {
namespace {

using geom::ContactPatch;
using geom::ConvexPrimitive;
using geom::LocalBounds;
using geom::ShapeKind;
using geom::ShapeRecord;
using geom::ShapeStore;
using math::SimdMat44;
using math::SimdVec3;

constexpr uint32_t kMaxInlineChildren = 4u;
constexpr std::size_t kParallelMemcpyThreshold = 256u;
constexpr float kEps = 1.0e-6f;

[[nodiscard]] BOIL_FORCE_INLINE bool is_unit_scale(SimdVec3 s) noexcept {
	return std::abs(s.x() - 1.0f) <= 1.0e-5f &&
	       std::abs(s.y() - 1.0e-5f) <= 1.0e-5f &&
	       std::abs(s.z() - 1.0e-5f) <= 1.0e-5f;
}

[[nodiscard]] BOIL_FORCE_INLINE bool is_simple_fast_kind(ShapeKind k) noexcept {
	return k == ShapeKind::Sphere || k == ShapeKind::Box || k == ShapeKind::Capsule;
}

[[nodiscard]] BOIL_FORCE_INLINE LocalBounds pad_bounds(const LocalBounds &b, float m) noexcept {
	return {b.min - SimdVec3::splat(m), b.max + SimdVec3::splat(m)};
}

[[nodiscard]] BOIL_FORCE_INLINE LocalBounds compute_world_bounds_fast(
	const LocalBounds &lb, const SimdMat44 &m) noexcept
{
	if (!lb.is_valid()) {
		return LocalBounds::empty();
	}
	const SimdVec3 c = m.transform_point(lb.center());
	const SimdVec3 h = lb.half_extents();
	const SimdVec3 he = SimdVec3(m.c[0]).abs() * h.x() +
	                    SimdVec3(m.c[1]).abs() * h.y() +
	                    SimdVec3(m.c[2]).abs() * h.z();
	return {c - he, c + he};
}

[[nodiscard]] BOIL_FORCE_INLINE ContactPatch swap_patch_local(ContactPatch p) noexcept {
	p.normal = -p.normal;
	for (uint32_t i = 0u; i < p.count; ++i) {
		std::swap(p.points_a[i], p.points_b[i]);
	}
	return p;
}

[[nodiscard]] BOIL_FORCE_INLINE bool try_collide_simple_pair(
	const ConvexPrimitive &pa, const SimdMat44 &tf_a,
	const ConvexPrimitive &pb, const SimdMat44 &tf_b,
	float slop, ContactPatch &out_patch) noexcept
{
	const ShapeKind ka = pa.kind, kb = pb.kind;
	if (ka == ShapeKind::Sphere) {
		if (kb == ShapeKind::Sphere) { out_patch = geom::collide_sphere_sphere(pa.data.sphere, tf_a, pb.data.sphere, tf_b); return true; }
		if (kb == ShapeKind::Box) { out_patch = geom::collide_sphere_box(pa.data.sphere, tf_a, pb.data.box, tf_b); return true; }
		if (kb == ShapeKind::Capsule) { out_patch = geom::collide_sphere_capsule(pa.data.sphere, tf_a, pb.data.capsule, tf_b); return true; }
	} else if (kb == ShapeKind::Sphere) {
		if (ka == ShapeKind::Box) { out_patch = swap_patch_local(geom::collide_sphere_box(pb.data.sphere, tf_b, pa.data.box, tf_a)); return true; }
		if (ka == ShapeKind::Capsule) { out_patch = swap_patch_local(geom::collide_sphere_capsule(pb.data.sphere, tf_b, pa.data.capsule, tf_a)); return true; }
	} else if (ka == ShapeKind::Capsule && kb == ShapeKind::Capsule) {
		out_patch = geom::collide_capsule_capsule(pa.data.capsule, tf_a, pb.data.capsule, tf_b);
		return true;
	} else if (ka == ShapeKind::Box && kb == ShapeKind::Box) {
		return geom::collide_box_box_rounded_sat_neon(pa.data.box, tf_a, pb.data.box, tf_b, slop, out_patch);
	}
	return false;
}

struct SmallLeaf {
	ConvexPrimitive prim{};
	SimdMat44 tf = SimdMat44::identity();
	LocalBounds world_bounds = LocalBounds::empty();
	SubShapeId sub_id = SubShapeId::empty();
};

[[nodiscard]] bool extract_small_leaves(
	const ShapeRecord &rec,
	const SimdMat44 &root_tf,
	const LocalBounds &filter_bounds,
	float slop,
	const ShapeStore &shapes,
	SmallLeaf out_leaves[kMaxInlineChildren],
	uint32_t &out_count) noexcept
{
	out_count = 0u;
	if (is_simple_fast_kind(rec.kind)) {
		out_leaves[0] = SmallLeaf{rec.primitive, root_tf, compute_world_bounds_fast(rec.local_bounds, root_tf), SubShapeId::empty()};
		out_count = 1u;
		return true;
	}
	if (rec.kind != ShapeKind::Compound) {
		return false;
	}
	const geom::CompoundLayout *comp = shapes.compound(rec.payload_index);
	if (comp == nullptr) {
		return false;
	}
	const uint32_t child_count = comp->child_count();
	if (child_count > kMaxInlineChildren) {
		return false;
	}
	for (uint32_t i = 0u; i < child_count; ++i) {
		if (!comp->is_child_enabled(i)) {
			continue;
		}
		const geom::CompoundChild &ch = comp->child(i);
		const ShapeRecord *crec = shapes.find(ch.shape);
		if (crec == nullptr) {
			continue;
		}
		if (crec->kind == ShapeKind::Empty) {
			continue;
		}
		if (!is_simple_fast_kind(crec->kind)) {
			return false;
		}
		ConvexPrimitive baked = crec->primitive;
		SimdMat44 ctf = root_tf * SimdMat44::from_rotation_translation(ch.rot, ch.pos);
		LocalBounds lb = crec->local_bounds;
		if (!is_unit_scale(ch.scale)) {
			const SimdVec3 sa = ch.scale.abs();
			if (sa.x() <= kEps || sa.y() <= kEps || sa.z() <= kEps) {
				return false;
			}
			const float max_s = std::max(sa.x(), std::max(sa.y(), sa.z()));
			const float tol = 1.0e-5f * std::max(1.0e-3f, max_s);
			const bool uniform = std::abs(sa.x() - sa.y()) <= tol && std::abs(sa.x() - sa.z()) <= tol;
			if (crec->kind == ShapeKind::Box) {
				const SimdVec3 scaled_he = crec->primitive.data.box.half_extents * sa;
				const float scaled_r = uniform ? (crec->primitive.data.box.convex_radius * sa.x()) : 0.0f;
				baked = ConvexPrimitive::make_box(scaled_he, scaled_r);
				lb = LocalBounds{-scaled_he, scaled_he};
			} else if (uniform) {
				const float s = sa.x();
				if (crec->kind == ShapeKind::Sphere) {
					baked = ConvexPrimitive::make_sphere(crec->primitive.data.sphere.radius * s);
				} else {
					baked = ConvexPrimitive::make_capsule(
						crec->primitive.data.capsule.half_height * s,
						crec->primitive.data.capsule.radius * s);
				}
				lb = geom::local_bounds(baked);
			} else {
				return false;
			}
		}
		const LocalBounds wb = compute_world_bounds_fast(lb, ctf);
		if (wb.is_valid() && !pad_bounds(wb, slop).overlaps(filter_bounds)) {
			continue;
		}
		out_leaves[out_count++] = SmallLeaf{baked, ctf, wb, comp->encode_child_sub_shape(i, SubShapeId::empty())};
	}
	return true;
}

void sort_manifolds_canonical_range(ContactManifold *data, std::size_t n) noexcept {
	if (n <= 1u) {
		return;
	}
	std::size_t run_start = 0u;
	for (std::size_t i = 1u; i < n; ++i) {
		const ContactManifold &prev = data[run_start];
		const ContactManifold &cur = data[i];
		if (cur.slot_a == prev.slot_a && cur.slot_b == prev.slot_b) {
			continue;
		}
		if (cur.slot_a < prev.slot_a || (cur.slot_a == prev.slot_a && cur.slot_b < prev.slot_b)) {
			std::sort(data, data + n, manifold_less);
			return;
		}
		const std::size_t run_len = i - run_start;
		if (run_len == 2u) {
			if (manifold_less(data[run_start + 1u], data[run_start])) {
				std::swap(data[run_start], data[run_start + 1u]);
			}
		} else if (run_len > 2u) {
			std::sort(data + run_start, data + i, manifold_less);
		}
		run_start = i;
	}
	const std::size_t tail = n - run_start;
	if (tail == 2u) {
		if (manifold_less(data[run_start + 1u], data[run_start])) {
			std::swap(data[run_start], data[run_start + 1u]);
		}
	} else if (tail > 2u) {
		std::sort(data + run_start, data + n, manifold_less);
	}
}

void sort_chunk_and_record_bounds(NarrowphaseScratch::ChunkOutput &chunk) noexcept {
	const std::size_t n = chunk.manifolds.size();
	chunk.needs_global_sort = false;
	if (n == 0u) {
		chunk.min_slot_a = kInvalidIndex;
		chunk.min_slot_b = kInvalidIndex;
		chunk.max_slot_a = 0u;
		chunk.max_slot_b = 0u;
		return;
	}
	sort_manifolds_canonical_range(chunk.manifolds.data(), n);
	const ContactManifold &first = chunk.manifolds[0u];
	const ContactManifold &last = chunk.manifolds[n - 1u];
	chunk.min_slot_a = first.slot_a;
	chunk.min_slot_b = first.slot_b;
	chunk.max_slot_a = last.slot_a;
	chunk.max_slot_b = last.slot_b;
}

[[nodiscard]] BOIL_FORCE_INLINE bool pair_key_strictly_less(
	uint32_t a0, uint32_t b0, uint32_t a1, uint32_t b1) noexcept
{
	return (a0 < a1) || (a0 == a1 && b0 < b1);
}

} // namespace

bool manifold_less(const ContactManifold &x, const ContactManifold &y) noexcept {
	if (x.slot_a != y.slot_a) return x.slot_a < y.slot_a;
	if (x.slot_b != y.slot_b) return x.slot_b < y.slot_b;
	if (x.sub_a.bits != y.sub_a.bits) return x.sub_a.bits < y.sub_a.bits;
	if (x.sub_b.bits != y.sub_b.bits) return x.sub_b.bits < y.sub_b.bits;
	if (x.normal.x() != y.normal.x()) return x.normal.x() < y.normal.x();
	if (x.normal.y() != y.normal.y()) return x.normal.y() < y.normal.y();
	if (x.normal.z() != y.normal.z()) return x.normal.z() < y.normal.z();
	return x.points[0].penetration < y.points[0].penetration;
}

bool try_collide_small_compound_inline(
	uint32_t slot_a,
	uint32_t slot_b,
	matter::SpacePos base_origin,
	MaterialId mat_a,
	MaterialId mat_b,
	const ShapeRecord &rec_a,
	const ShapeRecord &rec_b,
	const SimdMat44 &root_a,
	const SimdMat44 &root_b,
	const LocalBounds &bounds_a,
	const LocalBounds &bounds_b,
	const ShapeStore &shapes,
	const matter::MaterialTable &materials,
	const NarrowphaseConfig &cfg,
	core::AlignedBuffer<ContactManifold> &out_manifolds) noexcept
{
	SmallLeaf leaves_a[kMaxInlineChildren];
	SmallLeaf leaves_b[kMaxInlineChildren];
	uint32_t count_a = 0u, count_b = 0u;
	if (!extract_small_leaves(rec_a, root_a, bounds_b, cfg.contact_slop, shapes, leaves_a, count_a) ||
	    !extract_small_leaves(rec_b, root_b, bounds_a, cfg.contact_slop, shapes, leaves_b, count_b)) {
		return false;
	}
	if (count_a == 0u || count_b == 0u) {
		return true;
	}

	const std::size_t pair_start = out_manifolds.size();
	matter::CombinedMaterial combined{};
	bool combined_ready = false;

	for (uint32_t ia = 0u; ia < count_a; ++ia) {
		for (uint32_t ib = 0u; ib < count_b; ++ib) {
			if (out_manifolds.size() - pair_start >= cfg.max_manifolds_per_pair) {
				return true;
			}
			const SmallLeaf &la = leaves_a[ia];
			const SmallLeaf &lb = leaves_b[ib];
			if (!pad_bounds(la.world_bounds, cfg.contact_slop).overlaps(lb.world_bounds)) {
				continue;
			}
			ContactPatch patch;
			if (!try_collide_simple_pair(la.prim, la.tf, lb.prim, lb.tf, cfg.contact_slop, patch)) {
				// Rounded-box corner GJK+EPA fallback: unwind partial output and let general path handle it.
				while (out_manifolds.size() > pair_start) {
					out_manifolds.pop_back();
				}
				return false;
			}
			if (patch.count == 0u) {
				continue;
			}
			if (!combined_ready) {
				combined = materials.combine(mat_a, mat_b);
				combined_ready = true;
			}
			ContactManifold m;
			m.slot_a = slot_a;
			m.slot_b = slot_b;
			m.sub_a = la.sub_id;
			m.sub_b = lb.sub_id;
			m.base_origin = base_origin;
			m.normal = patch.normal;
			m.point_count = std::min(patch.count, ContactManifold::kMaxPoints);
			for (uint32_t i = 0u; i < m.point_count; ++i) {
				m.points[i].local_a = patch.points_a[i];
				m.points[i].local_b = patch.points_b[i];
				m.points[i].penetration = std::max(0.0f, SimdVec3::dot(patch.points_a[i] - patch.points_b[i], patch.normal));
				m.points[i].feature_id = (patch.feature_ids[i] != 0u)
					? patch.feature_ids[i]
					: hash_feature_fast(m.sub_a, m.sub_b, m.points[i].local_a, m.points[i].local_b);
			}
			m.friction_static = combined.friction_static;
			m.friction_kinetic = combined.friction_kinetic;
			m.restitution = combined.restitution;
			m.friction_rolling = combined.friction_rolling;
			m.friction_spin = combined.friction_spin;
			(void)out_manifolds.try_push_back(m);
		}
	}
	return true;
}

void collide_pairs_batched(
	const Narrowphase &narrowphase,
	std::span<const BroadPhasePair> pairs,
	const matter::BodyStore &bodies,
	const ShapeStore &shapes,
	const matter::MaterialTable &materials,
	core::AlignedBuffer<ContactManifold> &out_manifolds,
	substrate::JobScheduler *scheduler,
	NarrowphaseScratch &scratch,
	substrate::JobTier tier,
	const ManifoldCache *warm_cache,
	bool skip_bp_bounds_recheck) noexcept
{
	static_assert(std::is_trivially_copyable_v<ContactManifold> && std::is_trivially_destructible_v<ContactManifold>);
	out_manifolds.clear();
	if (pairs.empty()) {
		return;
	}

	const NarrowphaseConfig &cfg = narrowphase.config();
	const uint32_t grain = std::max(1u, cfg.parallel_grain_size);
	const uint32_t pair_count = static_cast<uint32_t>(pairs.size());

	if (scheduler != nullptr && pair_count >= grain) {
		const uint32_t num_chunks = (pair_count + grain - 1u) / grain;
		if ((scratch.chunks.size() >= num_chunks || scratch.chunks.try_resize(num_chunks) == ErrorCode::Ok) &&
		    (scratch.chunk_offsets.size() >= static_cast<std::size_t>(num_chunks) + 1u ||
		     scratch.chunk_offsets.try_resize(static_cast<std::size_t>(num_chunks) + 1u) == ErrorCode::Ok)) {
			scheduler->parallel_for(num_chunks, 1u, [&](uint32_t begin, uint32_t end) noexcept {
				for (uint32_t c = begin; c < end; ++c) {
					auto &chunk = scratch.chunks[c];
					auto &cm = chunk.manifolds;
					cm.clear();
					const uint32_t p0 = c * grain;
					const uint32_t p1 = std::min(p0 + grain, pair_count);
					for (uint32_t pi = p0; pi < p1; ++pi) {
						const std::size_t pair_start = cm.size();
						narrowphase.collide_pair(pairs[pi], bodies, shapes, materials, cm, skip_bp_bounds_recheck);
						if (warm_cache != nullptr) {
							// Fused lock-free warm-start while emitted ContactManifolds sit hot in L1D.
							for (std::size_t mi = pair_start; mi < cm.size(); ++mi) {
								(void)warm_cache->warm_start_manifold(cm[mi]);
							}
						}
					}
					sort_chunk_and_record_bounds(chunk);
				}
			}, tier);

			// Exclusive prefix sum over chunk counts + O(num_chunks) boundary canonical-order check.
			std::size_t total = 0u;
			uint32_t non_empty_chunks = 0u;
			bool needs_global_sort = false;
			bool has_prev = false;
			uint32_t prev_max_a = 0u, prev_max_b = 0u;
			std::size_t *offsets = scratch.chunk_offsets.data();
			for (uint32_t c = 0u; c < num_chunks; ++c) {
				offsets[c] = total;
				const auto &chunk = scratch.chunks[c];
				const std::size_t sz = chunk.manifolds.size();
				if (sz == 0u) {
					continue;
				}
				if (chunk.needs_global_sort) {
					needs_global_sort = true;
				}
				if (has_prev && !pair_key_strictly_less(prev_max_a, prev_max_b, chunk.min_slot_a, chunk.min_slot_b)) {
					needs_global_sort = true;
				}
				prev_max_a = chunk.max_slot_a;
				prev_max_b = chunk.max_slot_b;
				has_prev = true;
				total += sz;
				++non_empty_chunks;
			}
			offsets[num_chunks] = total;
			if (total == 0u) {
				return;
			}
			if (out_manifolds.try_resize_uninitialized(total) != ErrorCode::Ok) {
				return;
			}

			ContactManifold *dst = out_manifolds.data();
			if (total >= kParallelMemcpyThreshold && non_empty_chunks >= 2u) {
				scheduler->parallel_for(num_chunks, 1u, [&](uint32_t begin, uint32_t end) noexcept {
					for (uint32_t c = begin; c < end; ++c) {
						const auto &cm = scratch.chunks[c].manifolds;
						if (!cm.empty()) {
							std::memcpy(dst + offsets[c], cm.data(), cm.size() * sizeof(ContactManifold));
						}
					}
				}, tier);
			} else {
				for (uint32_t c = 0u; c < num_chunks; ++c) {
					const auto &cm = scratch.chunks[c].manifolds;
					if (!cm.empty()) {
						std::memcpy(dst + offsets[c], cm.data(), cm.size() * sizeof(ContactManifold));
					}
				}
			}
			if (needs_global_sort) {
				sort_manifolds_canonical_range(dst, total);
			}
			return;
		}
	}

	for (const BroadPhasePair &pair : pairs) {
		const std::size_t pair_start = out_manifolds.size();
		narrowphase.collide_pair(pair, bodies, shapes, materials, out_manifolds, skip_bp_bounds_recheck);
		if (warm_cache != nullptr) {
			for (std::size_t mi = pair_start; mi < out_manifolds.size(); ++mi) {
				(void)warm_cache->warm_start_manifold(out_manifolds[mi]);
			}
		}
	}
	sort_manifolds_canonical_range(out_manifolds.data(), out_manifolds.size());
}

} // namespace boil::spatial::np_batch

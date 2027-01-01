// Boil Physics Engine — Layer 4 Narrowphase Batching, Fast Hashing & Inline Compound Unwrap
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/material_table.hpp"
#include "L4_spatial/narrowphase.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <arm_neon.h>

#include <cstdint>
#include <span>

namespace boil::spatial::np_batch {

/// Fast NEON quantized feature hash replacing 6x FP64 `std::llround` for non-box shapes.
/// Matches the 1 cm quantization range [-1e9, +1e9] using ARM64 `vcvtnq_s32_f32` (never returns 0).
[[nodiscard]] BOIL_FORCE_INLINE uint32_t hash_feature_fast(
	SubShapeId sub_a,
	SubShapeId sub_b,
	math::SimdVec3 la,
	math::SimdVec3 lb) noexcept
{
	const float32x4_t scale = vdupq_n_f32(100.0f);
	const float32x4_t lo = vdupq_n_f32(-1.0e9f);
	const float32x4_t hi = vdupq_n_f32(1.0e9f);
	const int32x4_t qa = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(la.v, scale), lo), hi));
	const int32x4_t qb = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(lb.v, scale), lo), hi));
	const uint64_t qax = static_cast<uint64_t>(static_cast<int64_t>(vgetq_lane_s32(qa, 0)));
	const uint64_t qay = static_cast<uint64_t>(static_cast<int64_t>(vgetq_lane_s32(qa, 1)));
	const uint64_t qaz = static_cast<uint64_t>(static_cast<int64_t>(vgetq_lane_s32(qa, 2)));
	const uint64_t qbx = static_cast<uint64_t>(static_cast<int64_t>(vgetq_lane_s32(qb, 0)));
	const uint64_t qby = static_cast<uint64_t>(static_cast<int64_t>(vgetq_lane_s32(qb, 1)));
	const uint64_t qbz = static_cast<uint64_t>(static_cast<int64_t>(vgetq_lane_s32(qb, 2)));
	uint64_t h = sub_a.bits ^ (sub_b.bits * 0x9E3779B97F4A7C15ull);
	h ^= (qax * 0xBF58476D1CE4E5B9ull) ^ (qay * 0x94D049BB133111EBull) ^ (qaz * 0xD6E8FEB86659FD93ull);
	h ^= (qbx * 0xA0761D6478BD642Full) ^ (qby * 0xE7037ED1A0B428DBull) ^ (qbz * 0x8EBC6AF09C88C6E3ull);
	h = (h ^ (h >> 30u)) * 0xBF58476D1CE4E5B9ull;
	h = (h ^ (h >> 27u)) * 0x94D049BB133111EBull;
	const uint32_t res = static_cast<uint32_t>(h ^ (h >> 31u));
	return res ? res : 1u;
}

/// Canonical deterministic manifold ordering key `(slot_a, slot_b, sub_a, sub_b, normal, pen)`.
[[nodiscard]] bool manifold_less(const ContactManifold &x, const ContactManifold &y) noexcept;

/// Inline fast unwrap for <= 4-child non-nested compounds composed solely of simple fast
/// primitives (Sphere, Box, Capsule), avoiding the 71 KB `LeafShape[64]` stack frame.
/// Returns false if the pair must fall back to the general composite path (e.g. >4 children,
/// nested compounds/decorators, non-simple shapes, or rounded-box corner GJK+EPA fallback).
[[nodiscard]] bool try_collide_small_compound_inline(
	uint32_t slot_a,
	uint32_t slot_b,
	matter::SpacePos base_origin,
	MaterialId mat_a,
	MaterialId mat_b,
	const geom::ShapeRecord &rec_a,
	const geom::ShapeRecord &rec_b,
	const math::SimdMat44 &root_a,
	const math::SimdMat44 &root_b,
	const geom::LocalBounds &bounds_a,
	const geom::LocalBounds &bounds_b,
	const geom::ShapeStore &shapes,
	const matter::MaterialTable &materials,
	const NarrowphaseConfig &cfg,
	core::AlignedBuffer<ContactManifold> &out_manifolds) noexcept;

/// Parallel narrowphase batch driver with fused L1D `warm_start_manifold`, per-chunk canonical
/// sorting, exclusive prefix-sum offsets, uninitialized output resize, and parallel `memcpy`
/// compaction (falling back to global sort only when chunk boundaries overlap or invert).
void collide_pairs_batched(
	const Narrowphase &narrowphase,
	std::span<const BroadPhasePair> pairs,
	const matter::BodyStore &bodies,
	const geom::ShapeStore &shapes,
	const matter::MaterialTable &materials,
	core::AlignedBuffer<ContactManifold> &out_manifolds,
	substrate::JobScheduler *scheduler,
	NarrowphaseScratch &scratch,
	substrate::JobTier tier,
	const ManifoldCache *warm_cache,
	bool skip_bp_bounds_recheck) noexcept;

} // namespace boil::spatial::np_batch

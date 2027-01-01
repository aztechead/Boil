// Boil Physics Engine — Layer 4 Flat-Arena ARM64 NEON SwissTable & Tangent-Basis Helpers
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>

#include "L0_core/arena.hpp"
#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <arm_neon.h>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::spatial {

struct ManifoldKey;
struct CachedManifold;
struct SerializedManifoldEntry;

namespace swiss {

inline constexpr uint8_t kCtrlEmpty = 0x80u;
inline constexpr uint8_t kCtrlDeleted = 0xFEu;
inline constexpr uint32_t kGroupWidth = 16u;
inline constexpr uint32_t kMinTableCapacity = 64u;
inline constexpr uint32_t kMaxTableCapacity = 1u << 24u;
inline constexpr float kNormalMatchCos = 1.0f - 1.0e-5f;
inline constexpr float kPersistNormalMatchCos = 1.0f - 1.0e-7f;
inline constexpr float kOrthoTol = 1.0e-3f;
inline constexpr float kPersistOrthoTol = 1.0e-5f;
inline constexpr float kUnitLenTol = 1.0e-4f;
inline constexpr uint64_t kNibbleLsbMask = 0x1111'1111'1111'1111ull;

/// Flat single-allocation SwissTable arena (128B cache-line aligned sections).
/// `ctrl` is 1 B/slot (+ 16 B wrap mirror) so 8,192 slots occupy 8 KB inside 64 KB L1D.
/// `values` uses 256 B/slot (2 x 128 B Apple Silicon cache lines) for zero parallel false sharing.
struct SwissFlatArena {
	void *allocation = nullptr;
	std::size_t allocation_bytes = 0u;
	uint8_t *ctrl = nullptr;
	ManifoldKey *keys = nullptr;
	CachedManifold *values = nullptr;
	uint32_t capacity = 0u;
	uint32_t mask = 0u;
	uint32_t count = 0u;
	uint32_t tombstones = 0u;
};

[[nodiscard]] BOIL_FORCE_INLINE uint8_t h2_from_hash(uint64_t hash) noexcept {
	return static_cast<uint8_t>((hash >> 57u) & 0x7Fu);
}

[[nodiscard]] BOIL_FORCE_INLINE bool is_ctrl_occupied(uint8_t c) noexcept {
	return (c & 0x80u) == 0u;
}

/// ARM64 NEON 16-way nibble bitmask: bit `4*i` is 1 iff `group[i] == needle[i]`.
[[nodiscard]] BOIL_FORCE_INLINE uint64_t match_ctrl_byte_mask(
	uint8x16_t group, uint8x16_t needle) noexcept {
	const uint8x16_t eq = vceqq_u8(group, needle);
	const uint8x8_t nibbles = vshrn_n_u16(vreinterpretq_u16_u8(eq), 4);
	return vget_lane_u64(vreinterpret_u64_u8(nibbles), 0) & kNibbleLsbMask;
}

/// ARM64 NEON 16-way nibble bitmask for occupied slots (high bit == 0).
[[nodiscard]] BOIL_FORCE_INLINE uint64_t match_occupied_ctrl_mask(uint8x16_t group) noexcept {
	const uint8x16_t occ = vcgezq_s8(vreinterpretq_s8_u8(group));
	const uint8x8_t nibbles = vshrn_n_u16(vreinterpretq_u16_u8(occ), 4);
	return vget_lane_u64(vreinterpret_u64_u8(nibbles), 0) & kNibbleLsbMask;
}

/// ARM64 NEON 16-way nibble bitmask for empty or deleted slots (high bit == 1).
[[nodiscard]] BOIL_FORCE_INLINE uint64_t match_free_ctrl_mask(uint8x16_t group) noexcept {
	const uint8x16_t free_lanes = vcltzq_s8(vreinterpretq_s8_u8(group));
	const uint8x8_t nibbles = vshrn_n_u16(vreinterpretq_u16_u8(free_lanes), 4);
	return vget_lane_u64(vreinterpret_u64_u8(nibbles), 0) & kNibbleLsbMask;
}

[[nodiscard]] BOIL_FORCE_INLINE bool has_empty_ctrl(uint8x16_t group) noexcept {
	return vmaxvq_u8(vceqq_u8(group, vdupq_n_u8(kCtrlEmpty))) != 0u;
}

BOIL_FORCE_INLINE void set_ctrl_mirrored(
	uint8_t *ctrl, uint32_t mask, uint32_t idx, uint8_t val) noexcept {
	ctrl[idx] = val;
	if (idx < kGroupWidth) {
		ctrl[mask + 1u + idx] = val;
	}
}

/// Computes power-of-two capacity maintaining <= 75% load factor for fast short probes.
[[nodiscard]] uint32_t compute_flat_arena_capacity(uint32_t total_capacity) noexcept;

/// Tom Duff et al. (Pixar, JCGT 2017) Listing 3 branchless orthonormal basis (0 sqrt, 1 div).
/// Note: rotated relative to `SimdVec3::perpendicular()`; interop with `contact_solver.cpp` uses
/// `build_tangent_basis_solver()` until the solver adopts `branchless_onb()` together.
BOIL_FORCE_INLINE void branchless_onb(
	const math::SimdVec3 &n, math::SimdVec3 &out_t1, math::SimdVec3 &out_t2) noexcept {
	const float nx = n.x();
	const float ny = n.y();
	const float nz = n.z();
	const float sign = std::copysign(1.0f, nz);
	const float a = -1.0f / (sign + nz);
	const float b = nx * ny * a;
	out_t1 = math::SimdVec3(1.0f + sign * nx * nx * a, sign * b, -sign * nx);
	out_t2 = math::SimdVec3(b, sign + ny * ny * a, -ny);
}

/// Matches rigid/contact_solver.cpp `build_tangent_basis` exactly (used only on cold/tilted fallback).
BOIL_FORCE_INLINE void build_tangent_basis_solver(
	const math::SimdVec3 &n, math::SimdVec3 &out_t1, math::SimdVec3 &out_t2) noexcept {
	out_t1 = n.perpendicular();
	out_t2 = math::SimdVec3::cross(n, out_t1).normalized_or(math::SimdVec3::unit_z());
}

/// Zero-sqrt test confirming normals match closely without crossing `perpendicular()`'s |x|==|y| flip.
[[nodiscard]] BOIL_FORCE_INLINE bool same_solver_basis_fast(
	const math::SimdVec3 &old_n, const math::SimdVec3 &new_n) noexcept {
	const bool old_ref_x = std::abs(old_n.x()) < std::abs(old_n.y());
	const bool new_ref_x = std::abs(new_n.x()) < std::abs(new_n.y());
	return (old_ref_x == new_ref_x) && (math::SimdVec3::dot(old_n, new_n) > kNormalMatchCos);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 ensure_unit_normal(const math::SimdVec3 &n) noexcept {
	const float len_sq = n.length_sq();
	return (std::abs(len_sq - 1.0f) < kUnitLenTol) ? n : n.normalized_or(math::SimdVec3::unit_y());
}

[[nodiscard]] ErrorCode allocate(SwissFlatArena &arena, uint32_t capacity) noexcept;
void release(SwissFlatArena &arena) noexcept;
void clear_fast(SwissFlatArena &arena) noexcept;
void mirror_layout(const SwissFlatArena &src, SwissFlatArena &dst) noexcept;

[[nodiscard]] uint32_t find_slot(
	const SwissFlatArena &arena, const ManifoldKey &key, uint64_t hash) noexcept;

[[nodiscard]] uint32_t find_or_insert_slot(
	const SwissFlatArena &arena, const ManifoldKey &key, uint64_t hash, bool &out_exists) noexcept;

void insert_unique_unchecked(
	SwissFlatArena &arena, const ManifoldKey &key, uint64_t hash, const CachedManifold &value) noexcept;

[[nodiscard]] ErrorCode rehash_into(
	const SwissFlatArena &src,
	SwissFlatArena &dst,
	uint32_t filter_gen,
	bool use_gen_filter) noexcept;

[[nodiscard]] CachedManifold build_cached_manifold_fast(
	const ContactManifold &manifold,
	const math::SimdVec3 &origin_shift,
	uint32_t count,
	bool swapped,
	uint8_t persisted,
	uint32_t write_gen,
	const CachedManifold *prev) noexcept;

void warm_start_tangent_fast(
	const CachedManifold &cached,
	ContactManifold &io_manifold,
	uint32_t count,
	uint32_t cached_count,
	bool swapped,
	uint8_t matched_mask,
	uint32_t matched_count,
	const uint8_t matched_old[ContactManifold::kMaxPoints]) noexcept;

[[nodiscard]] bool key_less(const ManifoldKey &a, const ManifoldKey &b) noexcept;

[[nodiscard]] uint32_t count_live(
	const SwissFlatArena &arena, uint32_t filter_gen, bool use_gen_filter) noexcept;

[[nodiscard]] uint32_t count_shard(
	const SwissFlatArena &arena,
	uint32_t shard_idx,
	uint32_t shard_shift,
	uint32_t shard_mask,
	uint32_t filter_gen,
	bool use_gen_filter) noexcept;

void invalidate_slot(SwissFlatArena &arena, uint32_t body_slot, bool clear_gen) noexcept;

uint32_t invalidate_slot_in_bounds(
	SwissFlatArena &arena,
	uint32_t body_slot,
	const SpaceBounds &region,
	std::span<const matter::SpacePos> body_positions,
	bool clear_gen) noexcept;

[[nodiscard]] ErrorCode remap_arena(
	SwissFlatArena &arena,
	uint32_t old_slot,
	uint32_t new_slot,
	uint32_t filter_gen,
	bool use_gen_filter) noexcept;

[[nodiscard]] ErrorCode upsert_entry(
	SwissFlatArena &arena,
	const ManifoldKey &key,
	uint64_t hash,
	const CachedManifold &value,
	uint32_t *out_slot,
	bool *out_inserted) noexcept;

void export_entries(
	const SwissFlatArena &arena,
	core::AlignedBuffer<SerializedManifoldEntry> &out) noexcept;

} // namespace swiss

} // namespace boil::spatial

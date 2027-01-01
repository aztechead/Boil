// Boil Physics Engine — Layer 4 Broadphase Pair Merge & Dynamic Radix Sort Helpers
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <cstdint>
#include <span>

namespace boil::spatial::bp_detail {

/// Branchless Tournament Tree of Losers merging <= 256 canonically sorted pair chunks.
void loser_tree_merge_pairs(
	std::span<const core::AlignedBuffer<BroadPhasePair>> chunks,
	uint32_t non_empty,
	BroadPhasePair *dst) noexcept;

/// O(N) counting sort by `slot_a` followed by L1-resident insertion sort on `slot_b` per bucket.
/// Produces exact canonical `(slot_a, slot_b)` order with zero comparisons across distinct `slot_a`.
[[nodiscard]] bool counting_sort_pairs_by_slot_a(
	std::span<const core::AlignedBuffer<BroadPhasePair>> chunks,
	uint32_t body_slot_count,
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> &counts_buf,
	BroadPhasePair *dst) noexcept;

/// Fused chunk-gather + dynamic-width 8-bit LSB radix sort over packed `(slot_a << w) | slot_b` keys
/// where `w = bit_width(max_slot)`. Uses 32 KB active write tails (fits inside 64 KB L1D).
/// Falls back to `false` when `w > 20` (use loser-tree merge) or on allocation failure.
[[nodiscard]] bool radix_sort_pairs_from_chunks(
	std::span<const core::AlignedBuffer<BroadPhasePair>> chunks,
	std::size_t total,
	uint32_t max_slot,
	core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> &scratch_a,
	core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> &scratch_b,
	BroadPhasePair *dst) noexcept;

/// Dynamic-width 8-bit LSB radix sort over packed `(slot_a << w) | slot_b` keys
/// where `w = bit_width(max_slot)`. Uses 32 KB active write tails (fits inside 64 KB L1D).
/// Falls back to `std::sort` when `total <= 256` or returns `false` when `key_bits > 64`.
[[nodiscard]] bool radix_sort_pairs_dynamic(
	BroadPhasePair *io_pairs,
	std::size_t total,
	uint32_t max_slot,
	core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> &scratch_a,
	core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> &scratch_b) noexcept;

} // namespace boil::spatial::bp_detail

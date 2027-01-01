// Boil Physics Engine — Layer 2 Parallel BVH4 Packed Morton Build & Subtree Refit
// SPDX-License-Identifier: MIT

#pragma once

#include "L2_geometry/bvh4.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <span>

namespace boil::geom::bvh4_detail {

inline constexpr float kPosInf = std::numeric_limits<float>::infinity();
inline constexpr float kNegInf = -std::numeric_limits<float>::infinity();
inline constexpr uint32_t kMsdShift = 24u;
inline constexpr uint32_t kMsdBuckets = 64u;
inline constexpr uint32_t kRadixSmallThreshold = 256u;

[[nodiscard]] inline LocalBounds safe_bounds(const LocalBounds &b) noexcept {
	if (!b.is_valid()) {
		return LocalBounds{
			math::SimdVec3::splat(kPosInf),
			math::SimdVec3::splat(kNegInf),
		};
	}
	return b;
}

[[nodiscard]] inline float safe_surface_area(const LocalBounds &b) noexcept {
	if (!b.is_valid()) {
		return 0.0f;
	}
	const math::SimdVec3 e = b.max - b.min;
	const float sa = 2.0f * (e.x() * e.y() + e.y() * e.z() + e.z() * e.x());
	return sa > 0.0f ? sa : 0.0f;
}

[[nodiscard]] inline bool is_finite_bounds(const LocalBounds &b) noexcept {
	return b.min.is_finite() && b.max.is_finite();
}

inline void reset_node_empty(Bvh4Node &node) noexcept {
	for (uint32_t l = 0u; l < 4u; ++l) {
		node.min_x[l] = kPosInf;
		node.min_y[l] = kPosInf;
		node.min_z[l] = kPosInf;
		node.max_x[l] = kNegInf;
		node.max_y[l] = kNegInf;
		node.max_z[l] = kNegInf;
		node.children[l] = kInvalidIndex;
		node.counts[l] = 0u;
	}
}

inline void set_node_lane(Bvh4Node &node, uint32_t lane, const LocalBounds &b, uint32_t child, uint32_t count) noexcept {
	const LocalBounds sb = safe_bounds(b);
	node.min_x[lane] = sb.min.x();
	node.min_y[lane] = sb.min.y();
	node.min_z[lane] = sb.min.z();
	node.max_x[lane] = sb.max.x();
	node.max_y[lane] = sb.max.y();
	node.max_z[lane] = sb.max.z();
	node.children[lane] = child;
	node.counts[lane] = count;
}

[[nodiscard]] inline LocalBounds compute_node_bounds(const Bvh4Node &node) noexcept {
	const float min_x = math::SimdVec4::load4(node.min_x).reduce_min();
	const float min_y = math::SimdVec4::load4(node.min_y).reduce_min();
	const float min_z = math::SimdVec4::load4(node.min_z).reduce_min();
	const float max_x = math::SimdVec4::load4(node.max_x).reduce_max();
	const float max_y = math::SimdVec4::load4(node.max_y).reduce_max();
	const float max_z = math::SimdVec4::load4(node.max_z).reduce_max();
	if (min_x > max_x || min_y > max_y || min_z > max_z) {
		return LocalBounds::empty();
	}
	return LocalBounds{
		math::SimdVec3(min_x, min_y, min_z),
		math::SimdVec3(max_x, max_y, max_z),
	};
}

[[nodiscard]] inline uint32_t expand_bits_10(uint32_t v) noexcept {
	v &= 0x000003FFu;
	v = (v | (v << 16u)) & 0x030000FFu;
	v = (v | (v << 8u)) & 0x0300F00Fu;
	v = (v | (v << 4u)) & 0x030C30C3u;
	v = (v | (v << 2u)) & 0x09249249u;
	return v;
}

[[nodiscard]] inline uint32_t compute_morton_30(
	const LocalBounds &b,
	float c_min_x, float c_min_y, float c_min_z,
	float scale_x, float scale_y, float scale_z) noexcept {
	const math::SimdVec3 c2 = b.min + b.max;
	const float fx = std::clamp((c2.x() - c_min_x) * scale_x, 0.0f, 1023.0f);
	const float fy = std::clamp((c2.y() - c_min_y) * scale_y, 0.0f, 1023.0f);
	const float fz = std::clamp((c2.z() - c_min_z) * scale_z, 0.0f, 1023.0f);
	return (expand_bits_10(static_cast<uint32_t>(fx)) << 2u) |
	       (expand_bits_10(static_cast<uint32_t>(fy)) << 1u) |
	       expand_bits_10(static_cast<uint32_t>(fz));
}

[[nodiscard]] inline uint64_t pack_morton_item(uint32_t code, uint32_t item_idx) noexcept {
	return (static_cast<uint64_t>(code) << 32u) | static_cast<uint64_t>(item_idx);
}

[[nodiscard]] inline uint32_t unpack_morton_code(uint64_t packed) noexcept {
	return static_cast<uint32_t>(packed >> 32u);
}

[[nodiscard]] inline uint32_t unpack_item_index(uint64_t packed) noexcept {
	return static_cast<uint32_t>(packed);
}

[[nodiscard]] inline float refit_node_and_sah(
	Bvh4Node *nodes,
	uint32_t node_idx,
	const uint32_t *item_indices,
	const LocalBounds *item_bounds) noexcept {
	Bvh4Node &node = nodes[node_idx];
	float sah = 0.0f;
	for (uint32_t lane = 0u; lane < 4u; ++lane) {
		const uint32_t child = node.children[lane];
		const uint32_t count = node.counts[lane];
		if (count > 0u) {
			LocalBounds leaf_b = LocalBounds::empty();
			for (uint32_t j = 0u; j < count; ++j) {
				const LocalBounds &ib = item_bounds[item_indices[child + j]];
				if (ib.is_valid()) {
					leaf_b.expand(ib);
				}
			}
			set_node_lane(node, lane, leaf_b, child, count);
			sah += safe_surface_area(leaf_b);
		} else if (child != kInvalidIndex) {
			const LocalBounds child_b = compute_node_bounds(nodes[child]);
			set_node_lane(node, lane, child_b, child, 0u);
			sah += safe_surface_area(child_b);
		} else {
			set_node_lane(node, lane, LocalBounds::empty(), kInvalidIndex, 0u);
		}
	}
	return sah;
}

[[nodiscard]] inline float refit_nodes_and_sah(
	std::span<Bvh4Node> nodes,
	std::span<const uint32_t> item_indices,
	std::span<const LocalBounds> item_bounds) noexcept {
	float total_sah = 0.0f;
	Bvh4Node *node_ptr = nodes.data();
	const uint32_t *idx_ptr = item_indices.data();
	const LocalBounds *bnd_ptr = item_bounds.data();
	for (uint32_t n = static_cast<uint32_t>(nodes.size()); n > 0u; --n) {
		total_sah += refit_node_and_sah(node_ptr, n - 1u, idx_ptr, bnd_ptr);
	}
	return total_sah;
}

[[nodiscard]] inline uint32_t split_morton_range_u64(
	const uint64_t *packed,
	uint32_t begin,
	uint32_t end) noexcept {
	const uint32_t first = unpack_morton_code(packed[begin]);
	const uint32_t last = unpack_morton_code(packed[end - 1u]);
	if (first == last) {
		return begin + ((end - begin) >> 1u);
	}
	const uint32_t split_bit = static_cast<uint32_t>(std::bit_width(first ^ last)) - 1u;
	const uint32_t split_mask = 1u << split_bit;
	uint32_t lo = begin;
	uint32_t hi = end - 1u;
	while (lo + 1u < hi) {
		const uint32_t mid = lo + ((hi - lo) >> 1u);
		if ((unpack_morton_code(packed[mid]) & split_mask) == 0u) {
			lo = mid;
		} else {
			hi = mid;
		}
	}
	return hi;
}

/// Sorts packed `(uint64_t(morton_code) << 32) | item_idx` keys ascending.
/// Uses `std::sort` for small ranges (<= 256) and 8-bit 4-pass LSB radix (32 KB write tails,
/// fitting inside 64 KB L1D on iOS and Apple M5 Performance cores) for larger ranges.
/// On return, the sorted keys reside in `io_src[0..count)` (copied back if an odd pass count ran).
void sort_packed_morton_u64(uint64_t *io_src, uint64_t *tmp, uint32_t count) noexcept;

/// Builds a BVH4 subtree over `packed[range_begin..range_end)` with global item indices stored at
/// `item_indices[range_begin..range_end)`. Emits parent-before-child local node indices starting at 0.
[[nodiscard]] bool build_morton_subtree(
	const uint64_t *packed,
	uint32_t range_begin,
	uint32_t range_end,
	uint32_t max_leaf_items,
	core::AlignedBuffer<Bvh4Node, BOIL_CACHE_LINE_SIZE> &out_nodes,
	core::AlignedBuffer<Bvh4BuildScratch::StackItem, BOIL_SIMD_ALIGN> &stack,
	uint32_t &out_max_depth) noexcept;

/// Refits a non-contiguous subtree rooted at `root_idx` using a bounded BFS order buffer.
[[nodiscard]] float refit_general_subtree(
	Bvh4Node *nodes,
	uint32_t root_idx,
	const uint32_t *item_indices,
	const LocalBounds *item_bounds,
	core::AlignedBuffer<uint32_t, 16> &fallback_order) noexcept;

/// Builds a fast dynamic BVH4 using packed u64 Morton codes, either serially or via
/// top-6-bit MSD parallel subtree build across `scheduler`.
[[nodiscard]] Result<void> build_fast_dynamic_impl(
	std::span<const LocalBounds> item_bounds,
	Bvh4BuildScratch &scratch,
	uint32_t max_leaf_items,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier,
	core::AlignedBuffer<Bvh4Node, BOIL_CACHE_LINE_SIZE> &out_nodes,
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> &out_item_indices,
	core::AlignedBuffer<Bvh4Tree::RefitSubtree, 16> &out_refit_subtrees,
	core::AlignedBuffer<uint32_t, 16> &out_refit_top_nodes,
	LocalBounds &out_root_bounds,
	float &out_build_sah,
	uint32_t &out_max_depth) noexcept;

/// Bottom-up refit using cached depth-2/3 disjoint subtrees with zero atomics and
/// deterministic per-subtree SAH summation. Falls back to serial reverse scan when small
/// or when `scheduler == nullptr`.
[[nodiscard]] Result<void> refit_impl(
	std::span<Bvh4Node> nodes,
	std::span<const uint32_t> item_indices,
	std::span<const LocalBounds> item_bounds,
	core::AlignedBuffer<Bvh4Tree::RefitSubtree, 16> &io_refit_subtrees,
	core::AlignedBuffer<uint32_t, 16> &io_refit_top_nodes,
	core::AlignedBuffer<float, 16> &io_refit_sah_scratch,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier,
	float &out_sah_cost,
	LocalBounds &out_root_bounds) noexcept;

} // namespace boil::geom::bvh4_detail

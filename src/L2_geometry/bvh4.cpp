// Boil Physics Engine — Layer 2 Pure 4-Wide ARM64 NEON SoA BVH4 Implementation
// SPDX-License-Identifier: MIT

#include "L2_geometry/bvh4.hpp"
#include "L2_geometry/bvh4_parallel.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace boil::geom {

namespace {

using bvh4_detail::is_finite_bounds;
using bvh4_detail::reset_node_empty;
using bvh4_detail::safe_surface_area;
using bvh4_detail::set_node_lane;

inline constexpr uint32_t kSahBins = 16u;
inline constexpr uint32_t kSahMaxDepth = 32u;
inline constexpr uint32_t kHardMaxBinaryDepth = 60u;
inline constexpr float kTraversalCost = 1.0f;

struct TempBinNode {
	LocalBounds bounds = LocalBounds::empty();
	uint32_t start = 0u;
	uint32_t count = 0u; // > 0 means leaf; == 0 means internal
	uint32_t left = kInvalidIndex;
	uint32_t right = kInvalidIndex;
};

struct SahBin {
	LocalBounds bounds = LocalBounds::empty();
	uint32_t count = 0u;
};

[[nodiscard]] inline float bound_axis(const math::SimdVec3 &v, uint32_t axis) noexcept {
	return (axis == 0u) ? v.x() : ((axis == 1u) ? v.y() : v.z());
}

[[nodiscard]] inline float compute_tree_sah_cost(std::span<const Bvh4Node> nodes) noexcept {
	float total = 0.0f;
	for (const Bvh4Node &node : nodes) {
		for (uint32_t lane = 0u; lane < 4u; ++lane) {
			if (node.counts[lane] > 0u || node.children[lane] != kInvalidIndex) {
				const float ex = node.max_x[lane] - node.min_x[lane];
				const float ey = node.max_y[lane] - node.min_y[lane];
				const float ez = node.max_z[lane] - node.min_z[lane];
				if (ex >= 0.0f && ey >= 0.0f && ez >= 0.0f) {
					const float sa = 2.0f * (ex * ey + ey * ez + ez * ex);
					if (sa > 0.0f) {
						total += sa;
					}
				}
			}
		}
	}
	return total;
}

} // namespace

void Bvh4Tree::clear() noexcept {
	m_nodes.clear();
	m_item_indices.clear();
	m_refit_subtrees.clear();
	m_refit_top_nodes.clear();
	clear_incremental_index();
	m_root_bounds = LocalBounds::empty();
	m_build_sah_cost = 0.0f;
	m_cur_sah_cost = 0.0f;
	m_item_count = 0u;
	m_max_depth = 0u;
}

Result<void> Bvh4Tree::build(
	std::span<const LocalBounds> item_bounds,
	uint32_t max_leaf_items) noexcept {
	clear();

	if (max_leaf_items == 0u) {
		return ErrorCode::InvalidArgument;
	}
	if (item_bounds.size() > static_cast<std::size_t>(kInvalidIndex - 1u)) {
		return ErrorCode::OutOfCapacity;
	}
	if (item_bounds.empty()) {
		return Result<void>::success();
	}

	const uint32_t item_count = static_cast<uint32_t>(item_bounds.size());
	if (m_item_indices.try_resize(item_count) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}

	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> centroids;
	if (centroids.try_resize(item_count) != ErrorCode::Ok) {
		clear();
		return ErrorCode::OutOfMemory;
	}

	LocalBounds root_bounds = LocalBounds::empty();
	for (uint32_t i = 0u; i < item_count; ++i) {
		const LocalBounds &b = item_bounds[i];
		if (b.is_valid() && !is_finite_bounds(b)) {
			clear();
			return ErrorCode::InvalidArgument;
		}
		m_item_indices[i] = i;
		if (b.is_valid()) {
			centroids[i] = b.center();
			root_bounds.expand(b);
		} else {
			centroids[i] = math::SimdVec3::zero();
		}
	}

	// Trivial single-leaf root.
	if (item_count <= max_leaf_items) {
		if (m_nodes.try_resize(1u) != ErrorCode::Ok) {
			clear();
			return ErrorCode::OutOfMemory;
		}
		reset_node_empty(m_nodes[0u]);
		set_node_lane(m_nodes[0u], 0u, root_bounds, 0u, item_count);
		m_root_bounds = root_bounds;
		m_build_sah_cost = safe_surface_area(root_bounds);
		m_cur_sah_cost = m_build_sah_cost;
		m_item_count = item_count;
		m_max_depth = 1u;
		return Result<void>::success();
	}

	// Step 1: Build temporary binned SAH binary BVH iteratively.
	core::AlignedBuffer<TempBinNode, BOIL_SIMD_ALIGN> bin_nodes;
	if (bin_nodes.try_reserve(static_cast<std::size_t>(item_count) * 2u) != ErrorCode::Ok) {
		clear();
		return ErrorCode::OutOfMemory;
	}

	struct BinWorkItem {
		uint32_t node_idx;
		uint32_t start;
		uint32_t count;
		uint32_t depth;
	};

	core::AlignedBuffer<BinWorkItem, BOIL_SIMD_ALIGN> build_stack;
	if (build_stack.try_reserve(128u) != ErrorCode::Ok) {
		clear();
		return ErrorCode::OutOfMemory;
	}

	TempBinNode root_bin;
	root_bin.bounds = root_bounds;
	root_bin.start = 0u;
	root_bin.count = item_count;
	if (bin_nodes.try_push_back(root_bin) != ErrorCode::Ok) {
		clear();
		return ErrorCode::OutOfMemory;
	}
	if (build_stack.try_push_back(BinWorkItem{0u, 0u, item_count, 0u}) != ErrorCode::Ok) {
		clear();
		return ErrorCode::OutOfMemory;
	}

	uint32_t *idx_data = m_item_indices.data();

	while (!build_stack.empty()) {
		const BinWorkItem work = build_stack.back();
		build_stack.pop_back();

		LocalBounds node_bounds = LocalBounds::empty();
		LocalBounds centroid_bounds = LocalBounds::empty();
		for (uint32_t i = 0u; i < work.count; ++i) {
			const uint32_t item = idx_data[work.start + i];
			if (item_bounds[item].is_valid()) {
				node_bounds.expand(item_bounds[item]);
				centroid_bounds.expand(centroids[item]);
			}
		}

		bin_nodes[work.node_idx].bounds = node_bounds;
		if (work.count <= max_leaf_items || work.depth >= kHardMaxBinaryDepth) {
			bin_nodes[work.node_idx].start = work.start;
			bin_nodes[work.node_idx].count = work.count;
			bin_nodes[work.node_idx].left = kInvalidIndex;
			bin_nodes[work.node_idx].right = kInvalidIndex;
			continue;
		}

		uint32_t mid = work.start + (work.count / 2u);
		bool partitioned = false;

		if (work.depth < kSahMaxDepth && centroid_bounds.is_valid()) {
			const float parent_area = safe_surface_area(node_bounds);
			float best_cost = std::numeric_limits<float>::max();
			uint32_t best_axis = 0u;
			uint32_t best_split = 0u;

			const math::SimdVec3 c_extent = centroid_bounds.max - centroid_bounds.min;

			for (uint32_t axis = 0u; axis < 3u; ++axis) {
				const float extent = bound_axis(c_extent, axis);
				if (extent <= 1.0e-7f) {
					continue;
				}
				const float c_min = bound_axis(centroid_bounds.min, axis);
				const float inv_extent = static_cast<float>(kSahBins) / extent;

				SahBin bins[kSahBins];
				for (uint32_t i = 0u; i < work.count; ++i) {
					const uint32_t item = idx_data[work.start + i];
					const float c = bound_axis(centroids[item], axis);
					int bin_idx = static_cast<int>((c - c_min) * inv_extent);
					if (bin_idx < 0) bin_idx = 0;
					if (bin_idx >= static_cast<int>(kSahBins)) bin_idx = static_cast<int>(kSahBins - 1u);
					SahBin &bin = bins[bin_idx];
					if (item_bounds[item].is_valid()) {
						bin.bounds.expand(item_bounds[item]);
					}
					++bin.count;
				}

				float left_area[kSahBins - 1u];
				uint32_t left_count[kSahBins - 1u];
				LocalBounds cur_left = LocalBounds::empty();
				uint32_t acc_left = 0u;
				for (uint32_t s = 0u; s < kSahBins - 1u; ++s) {
					if (bins[s].count > 0u) {
						cur_left.expand(bins[s].bounds);
						acc_left += bins[s].count;
					}
					left_area[s] = safe_surface_area(cur_left);
					left_count[s] = acc_left;
				}

				LocalBounds cur_right = LocalBounds::empty();
				uint32_t acc_right = 0u;
				for (uint32_t s = kSahBins - 1u; s > 0u; --s) {
					if (bins[s].count > 0u) {
						cur_right.expand(bins[s].bounds);
						acc_right += bins[s].count;
					}
					const uint32_t split = s - 1u;
					const uint32_t nl = left_count[split];
					if (nl == 0u || acc_right == 0u) {
						continue;
					}
					const float right_area = safe_surface_area(cur_right);
					const float cost = (parent_area > 0.0f)
						? (kTraversalCost + (left_area[split] * static_cast<float>(nl) + right_area * static_cast<float>(acc_right)) / parent_area)
						: (static_cast<float>(nl) + static_cast<float>(acc_right));
					if (cost < best_cost) {
						best_cost = cost;
						best_axis = axis;
						best_split = split + 1u;
					}
				}
			}

			const float leaf_cost = static_cast<float>(work.count);
			if (best_split > 0u && best_cost < leaf_cost) {
				const float c_min = bound_axis(centroid_bounds.min, best_axis);
				const float inv_extent = static_cast<float>(kSahBins) / bound_axis(c_extent, best_axis);
				uint32_t *begin = idx_data + work.start;
				uint32_t *end = begin + work.count;
				uint32_t *part = std::partition(begin, end, [&](uint32_t item) noexcept {
					int bin_idx = static_cast<int>((bound_axis(centroids[item], best_axis) - c_min) * inv_extent);
					if (bin_idx < 0) bin_idx = 0;
					if (bin_idx >= static_cast<int>(kSahBins)) bin_idx = static_cast<int>(kSahBins - 1u);
					return static_cast<uint32_t>(bin_idx) < best_split;
				});
				const uint32_t left_n = static_cast<uint32_t>(part - begin);
				if (left_n > 0u && left_n < work.count) {
					mid = work.start + left_n;
					partitioned = true;
				}
			}
		}

		// Median fallback when SAH cannot split or depth exceeds kSahMaxDepth.
		if (!partitioned) {
			const math::SimdVec3 ext = centroid_bounds.is_valid()
				? (centroid_bounds.max - centroid_bounds.min)
				: math::SimdVec3::zero();
			uint32_t axis = 0u;
			if (ext.y() > ext.x() && ext.y() >= ext.z()) {
				axis = 1u;
			} else if (ext.z() > ext.x() && ext.z() > ext.y()) {
				axis = 2u;
			}
			uint32_t *begin = idx_data + work.start;
			uint32_t *mid_ptr = begin + (work.count / 2u);
			uint32_t *end = begin + work.count;
			std::nth_element(begin, mid_ptr, end, [&](uint32_t a, uint32_t b) noexcept {
				const float ca = bound_axis(centroids[a], axis);
				const float cb = bound_axis(centroids[b], axis);
				return (ca != cb) ? (ca < cb) : (a < b);
			});
			mid = work.start + (work.count / 2u);
		}

		const uint32_t left_idx = static_cast<uint32_t>(bin_nodes.size());
		const uint32_t right_idx = left_idx + 1u;
		if (bin_nodes.try_push_back(TempBinNode{}) != ErrorCode::Ok ||
		    bin_nodes.try_push_back(TempBinNode{}) != ErrorCode::Ok) {
			clear();
			return ErrorCode::OutOfMemory;
		}

		TempBinNode &parent = bin_nodes[work.node_idx];
		parent.count = 0u;
		parent.left = left_idx;
		parent.right = right_idx;

		const uint32_t left_count = mid - work.start;
		const uint32_t right_count = work.count - left_count;
		if (build_stack.try_push_back(BinWorkItem{right_idx, mid, right_count, work.depth + 1u}) != ErrorCode::Ok ||
		    build_stack.try_push_back(BinWorkItem{left_idx, work.start, left_count, work.depth + 1u}) != ErrorCode::Ok) {
			clear();
			return ErrorCode::OutOfMemory;
		}
	}

	// Step 2: Collapse binary SAH tree top-down into 4-wide Bvh4Nodes.
	// Parent indices are strictly smaller than child indices, so reverse iteration is a valid bottom-up refit.
	struct CollapseItem {
		uint32_t bvh4_idx;
		uint32_t bin_idx;
		uint32_t depth;
	};

	core::AlignedBuffer<CollapseItem, BOIL_SIMD_ALIGN> collapse_stack;
	if (collapse_stack.try_reserve(128u) != ErrorCode::Ok ||
	    m_nodes.try_reserve((bin_nodes.size() / 2u) + 4u) != ErrorCode::Ok) {
		clear();
		return ErrorCode::OutOfMemory;
	}

	Bvh4Node root_node;
	reset_node_empty(root_node);
	if (m_nodes.try_push_back(root_node) != ErrorCode::Ok ||
	    collapse_stack.try_push_back(CollapseItem{0u, 0u, 1u}) != ErrorCode::Ok) {
		clear();
		return ErrorCode::OutOfMemory;
	}

	uint32_t max_depth = 1u;

	while (!collapse_stack.empty()) {
		const CollapseItem item = collapse_stack.back();
		collapse_stack.pop_back();
		if (item.depth > max_depth) {
			max_depth = item.depth;
		}

		const TempBinNode &broot = bin_nodes[item.bin_idx];
		uint32_t frontier[4];
		uint32_t frontier_count = 0u;

		if (broot.count > 0u) {
			frontier[frontier_count++] = item.bin_idx;
		} else {
			frontier[frontier_count++] = broot.left;
			frontier[frontier_count++] = broot.right;
		}

		while (frontier_count < 4u) {
			uint32_t best_slot = kInvalidIndex;
			float best_area = -1.0f;
			for (uint32_t s = 0u; s < frontier_count; ++s) {
				const TempBinNode &cand = bin_nodes[frontier[s]];
				if (cand.count == 0u) {
					const float area = safe_surface_area(cand.bounds);
					if (area > best_area) {
						best_area = area;
						best_slot = s;
					}
				}
			}
			if (best_slot == kInvalidIndex) {
				break;
			}
			const TempBinNode &expand_node = bin_nodes[frontier[best_slot]];
			frontier[best_slot] = expand_node.left;
			frontier[frontier_count++] = expand_node.right;
		}

		Bvh4Node &out_node = m_nodes[item.bvh4_idx];
		reset_node_empty(out_node);

		for (uint32_t s = 0u; s < frontier_count; ++s) {
			const uint32_t bin_child_idx = frontier[s];
			const TempBinNode &child_bin = bin_nodes[bin_child_idx];
			if (child_bin.count > 0u) {
				set_node_lane(out_node, s, child_bin.bounds, child_bin.start, child_bin.count);
			} else {
				const uint32_t new_bvh4_idx = static_cast<uint32_t>(m_nodes.size());
				Bvh4Node placeholder;
				reset_node_empty(placeholder);
				if (m_nodes.try_push_back(placeholder) != ErrorCode::Ok) {
					clear();
					return ErrorCode::OutOfMemory;
				}
				// Re-fetch out_node after potential buffer growth.
				set_node_lane(m_nodes[item.bvh4_idx], s, child_bin.bounds, new_bvh4_idx, 0u);
				if (collapse_stack.try_push_back(CollapseItem{new_bvh4_idx, bin_child_idx, item.depth + 1u}) != ErrorCode::Ok) {
					clear();
					return ErrorCode::OutOfMemory;
				}
			}
		}
	}

	m_root_bounds = root_bounds;
	m_build_sah_cost = compute_tree_sah_cost(m_nodes.span());
	m_cur_sah_cost = m_build_sah_cost;
	m_item_count = item_count;
	m_max_depth = max_depth;
	return Result<void>::success();
}

Result<void> Bvh4Tree::build_fast_dynamic(
	std::span<const LocalBounds> item_bounds,
	Bvh4BuildScratch &scratch,
	uint32_t max_leaf_items,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier) noexcept {
	clear();

	if (max_leaf_items == 0u) {
		return ErrorCode::InvalidArgument;
	}
	if (item_bounds.size() > static_cast<std::size_t>(kInvalidIndex - 1u)) {
		return ErrorCode::OutOfCapacity;
	}
	if (item_bounds.empty()) {
		return Result<void>::success();
	}

	float build_sah = 0.0f;
	uint32_t max_depth = 0u;
	LocalBounds root_bounds = LocalBounds::empty();
	const Result<void> res = bvh4_detail::build_fast_dynamic_impl(
		item_bounds, scratch, max_leaf_items, scheduler, tier,
		m_nodes, m_item_indices, m_refit_subtrees, m_refit_top_nodes,
		root_bounds, build_sah, max_depth);
	if (!res.ok()) {
		clear();
		return res.error();
	}
	m_root_bounds = root_bounds;
	m_build_sah_cost = build_sah;
	m_cur_sah_cost = build_sah;
	m_item_count = static_cast<uint32_t>(item_bounds.size());
	m_max_depth = max_depth;
	return Result<void>::success();
}

Result<void> Bvh4Tree::refit(
	std::span<const LocalBounds> item_bounds,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier) noexcept {
	if (item_bounds.size() != static_cast<std::size_t>(m_item_count)) {
		return ErrorCode::InvalidArgument;
	}
	if (m_nodes.empty()) {
		return Result<void>::success();
	}

	// Child indices are strictly greater than parent indices in both builders,
	// so scanning backwards (or disjoint subtrees then top nodes) visits every child before its parent.
	return bvh4_detail::refit_impl(
		m_nodes.span(), m_item_indices.span(), item_bounds,
		m_refit_subtrees, m_refit_top_nodes, m_refit_sah_scratch,
		scheduler, tier, m_cur_sah_cost, m_root_bounds);
}

namespace bvh4_detail {

namespace {
struct SubRange { uint32_t begin, end; };
inline constexpr uint32_t kSubtreeStackCap = 256u;
} // namespace

void sort_packed_morton_u64(uint64_t *io_src, uint64_t *tmp, uint32_t count) noexcept {
	if (count <= 1u) return;
	// Skip 4 KB histogram + radix setup overhead for small ranges.
	if (count <= kRadixSmallThreshold) {
		std::sort(io_src, io_src + count);
		return;
	}
	// 8-bit 4-pass LSB radix on the 30-bit Morton code in the upper 32 bits.
	// Active scatter write heads = 256 * 128 B = 32 KB (fits inside 64 KB L1D).
	uint32_t hist[4][256] = {};
	for (uint32_t i = 0u; i < count; ++i) {
		const uint32_t code = unpack_morton_code(io_src[i]);
		++hist[0][code & 0xFFu];
		++hist[1][(code >> 8u) & 0xFFu];
		++hist[2][(code >> 16u) & 0xFFu];
		++hist[3][(code >> 24u) & 0x3Fu];
	}
	uint64_t *src = io_src;
	uint64_t *dst = tmp;
	for (uint32_t p = 0u; p < 4u; ++p) {
		const uint32_t num_bins = (p == 3u) ? 64u : 256u;
		uint32_t *h = hist[p];
		uint32_t sum = 0u;
		bool skip = false;
		for (uint32_t b = 0u; b < num_bins; ++b) {
			const uint32_t c = h[b];
			if (c == count) { skip = true; break; }
			h[b] = sum;
			sum += c;
		}
		if (skip) continue;
		const uint32_t shift = 32u + p * 8u;
		const uint32_t mask = (p == 3u) ? 0x3Fu : 0xFFu;
		for (uint32_t i = 0u; i < count; ++i) {
			const uint64_t key = src[i];
			dst[h[static_cast<uint32_t>(key >> shift) & mask]++] = key;
		}
		std::swap(src, dst);
	}
	if (src != io_src) {
		std::memcpy(io_src, src, static_cast<std::size_t>(count) * sizeof(uint64_t));
	}
}

bool build_morton_subtree(
	const uint64_t *packed,
	uint32_t range_begin,
	uint32_t range_end,
	uint32_t max_leaf_items,
	core::AlignedBuffer<Bvh4Node, BOIL_CACHE_LINE_SIZE> &out_nodes,
	core::AlignedBuffer<Bvh4BuildScratch::StackItem, BOIL_SIMD_ALIGN> &stack,
	uint32_t &out_max_depth) noexcept {
	out_nodes.clear();
	stack.clear();
	const uint32_t count = range_end - range_begin;
	if (count == 0u) { out_max_depth = 0u; return true; }
	if (out_nodes.try_reserve(std::max<std::size_t>(1u, (count + max_leaf_items - 1u) / max_leaf_items * 2u)) != ErrorCode::Ok ||
	    stack.try_reserve(64u) != ErrorCode::Ok) {
		return false;
	}
	Bvh4Node root_node;
	reset_node_empty(root_node);
	if (out_nodes.try_push_back(root_node) != ErrorCode::Ok ||
	    stack.try_push_back(Bvh4BuildScratch::StackItem{0u, range_begin, count, 1u}) != ErrorCode::Ok) {
		return false;
	}
	uint32_t max_depth = 1u;
	while (!stack.empty()) {
		const Bvh4BuildScratch::StackItem work = stack.back();
		stack.pop_back();
		if (work.depth > max_depth) max_depth = work.depth;
		SubRange ranges[4] = {};
		const uint32_t w_end = work.start + work.count;
		const uint32_t m0 = split_morton_range_u64(packed, work.start, w_end);
		uint32_t range_count = 0u;
		if (m0 - work.start > max_leaf_items) {
			const uint32_t ml = split_morton_range_u64(packed, work.start, m0);
			ranges[range_count++] = SubRange{work.start, ml};
			ranges[range_count++] = SubRange{ml, m0};
		} else {
			ranges[range_count++] = SubRange{work.start, m0};
		}
		if (w_end - m0 > max_leaf_items) {
			const uint32_t mr = split_morton_range_u64(packed, m0, w_end);
			ranges[range_count++] = SubRange{m0, mr};
			ranges[range_count++] = SubRange{mr, w_end};
		} else {
			ranges[range_count++] = SubRange{m0, w_end};
		}
		reset_node_empty(out_nodes[work.node_idx]);
		for (uint32_t s = 0u; s < range_count; ++s) {
			const uint32_t cnt = ranges[s].end - ranges[s].begin;
			if (cnt <= max_leaf_items) {
				out_nodes[work.node_idx].children[s] = ranges[s].begin;
				out_nodes[work.node_idx].counts[s] = cnt;
			} else {
				const uint32_t child_node_idx = static_cast<uint32_t>(out_nodes.size());
				Bvh4Node placeholder;
				reset_node_empty(placeholder);
				if (out_nodes.try_push_back(placeholder) != ErrorCode::Ok ||
				    stack.try_push_back(Bvh4BuildScratch::StackItem{
				        child_node_idx, ranges[s].begin, cnt, work.depth + 1u}) != ErrorCode::Ok) {
					return false;
				}
				out_nodes[work.node_idx].children[s] = child_node_idx;
				out_nodes[work.node_idx].counts[s] = 0u;
			}
		}
	}
	out_max_depth = max_depth;
	return true;
}

float refit_general_subtree(
	Bvh4Node *nodes,
	uint32_t root_idx,
	const uint32_t *item_indices,
	const LocalBounds *item_bounds,
	core::AlignedBuffer<uint32_t, 16> &fallback_order) noexcept {
	uint32_t stack_order[kSubtreeStackCap];
	uint32_t count = 0u;
	stack_order[count++] = root_idx;
	bool overflow = false;
	for (uint32_t head = 0u; head < count; ++head) {
		const Bvh4Node &node = nodes[stack_order[head]];
		for (uint32_t l = 0u; l < 4u; ++l) {
			if (node.counts[l] == 0u && node.children[l] != kInvalidIndex) {
				if (count >= kSubtreeStackCap) { overflow = true; break; }
				stack_order[count++] = node.children[l];
			}
		}
		if (overflow) break;
	}
	if (!overflow) {
		float sah = 0.0f;
		for (uint32_t i = count; i > 0u; --i) {
			sah += refit_node_and_sah(nodes, stack_order[i - 1u], item_indices, item_bounds);
		}
		return sah;
	}
	fallback_order.clear();
	if (fallback_order.try_push_back(root_idx) != ErrorCode::Ok) return 0.0f;
	for (std::size_t head = 0u; head < fallback_order.size(); ++head) {
		const Bvh4Node &node = nodes[fallback_order[head]];
		for (uint32_t l = 0u; l < 4u; ++l) {
			if (node.counts[l] == 0u && node.children[l] != kInvalidIndex &&
			    fallback_order.try_push_back(node.children[l]) != ErrorCode::Ok) {
				return 0.0f;
			}
		}
	}
	float sah = 0.0f;
	for (std::size_t i = fallback_order.size(); i > 0u; --i) {
		sah += refit_node_and_sah(nodes, fallback_order[i - 1u], item_indices, item_bounds);
	}
	return sah;
}

} // namespace bvh4_detail

} // namespace boil::geom

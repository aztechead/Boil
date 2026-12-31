// Boil Physics Engine — Layer 2 Pure 4-Wide ARM64 NEON SoA BVH4 Implementation
// SPDX-License-Identifier: MIT

#include "L2_geometry/bvh4.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <utility>

namespace boil::geom {

namespace {

inline constexpr uint32_t kSahBins = 16u;
inline constexpr uint32_t kSahMaxDepth = 32u;
inline constexpr uint32_t kHardMaxBinaryDepth = 60u;
inline constexpr float kTraversalCost = 1.0f;
inline constexpr float kPosInf = std::numeric_limits<float>::infinity();
inline constexpr float kNegInf = -std::numeric_limits<float>::infinity();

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

[[nodiscard]] inline float refit_nodes_and_sah(
	std::span<Bvh4Node> nodes,
	std::span<const uint32_t> item_indices,
	std::span<const LocalBounds> item_bounds) noexcept {
	float total_sah = 0.0f;
	for (uint32_t n = static_cast<uint32_t>(nodes.size()); n > 0u; --n) {
		Bvh4Node &node = nodes[n - 1u];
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
				total_sah += safe_surface_area(leaf_b);
			} else if (child != kInvalidIndex) {
				const LocalBounds child_b = compute_node_bounds(nodes[child]);
				set_node_lane(node, lane, child_b, child, 0u);
				total_sah += safe_surface_area(child_b);
			} else {
				set_node_lane(node, lane, LocalBounds::empty(), kInvalidIndex, 0u);
			}
		}
	}
	return total_sah;
}

[[nodiscard]] inline uint32_t split_morton_range(
	const uint32_t *codes,
	uint32_t begin,
	uint32_t end) noexcept {
	const uint32_t first = codes[begin];
	const uint32_t last = codes[end - 1u];
	if (first == last) {
		return begin + ((end - begin) >> 1u);
	}
	const uint32_t split_bit = static_cast<uint32_t>(std::bit_width(first ^ last)) - 1u;
	const uint32_t split_mask = 1u << split_bit;
	uint32_t lo = begin;
	uint32_t hi = end - 1u;
	while (lo + 1u < hi) {
		const uint32_t mid = lo + ((hi - lo) >> 1u);
		if ((codes[mid] & split_mask) == 0u) {
			lo = mid;
		} else {
			hi = mid;
		}
	}
	return hi;
}

} // namespace

void Bvh4Tree::clear() noexcept {
	m_nodes.clear();
	m_item_indices.clear();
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

	LocalBounds root_bounds = LocalBounds::empty();
	LocalBounds c2_bounds = LocalBounds::empty();
	for (uint32_t i = 0u; i < item_count; ++i) {
		const LocalBounds &b = item_bounds[i];
		if (b.is_valid()) {
			if (!is_finite_bounds(b)) {
				clear();
				return ErrorCode::InvalidArgument;
			}
			root_bounds.expand(b);
			c2_bounds.expand(b.min + b.max);
		}
	}

	if (item_count <= max_leaf_items) {
		for (uint32_t i = 0u; i < item_count; ++i) {
			m_item_indices[i] = i;
		}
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

	if (scratch.morton_codes.try_resize(item_count) != ErrorCode::Ok ||
	    scratch.morton_codes_tmp.try_resize(item_count) != ErrorCode::Ok ||
	    scratch.indices_tmp.try_resize(item_count) != ErrorCode::Ok ||
	    scratch.build_stack.try_reserve(128u) != ErrorCode::Ok ||
	    m_nodes.try_reserve(item_count) != ErrorCode::Ok) {
		clear();
		return ErrorCode::OutOfMemory;
	}
	scratch.build_stack.clear();

	float c_min_x = 0.0f, c_min_y = 0.0f, c_min_z = 0.0f;
	float scale_x = 0.0f, scale_y = 0.0f, scale_z = 0.0f;
	if (c2_bounds.is_valid()) {
		c_min_x = c2_bounds.min.x();
		c_min_y = c2_bounds.min.y();
		c_min_z = c2_bounds.min.z();
		const math::SimdVec3 ext = c2_bounds.max - c2_bounds.min;
		scale_x = (ext.x() > 1.0e-7f) ? (1023.0f / ext.x()) : 0.0f;
		scale_y = (ext.y() > 1.0e-7f) ? (1023.0f / ext.y()) : 0.0f;
		scale_z = (ext.z() > 1.0e-7f) ? (1023.0f / ext.z()) : 0.0f;
	}

	uint32_t hist[3][1024] = {};
	uint32_t *src_codes = scratch.morton_codes.data();
	uint32_t *src_idx = m_item_indices.data();
	for (uint32_t i = 0u; i < item_count; ++i) {
		const LocalBounds &b = item_bounds[i];
		const uint32_t code = b.is_valid()
			? compute_morton_30(b, c_min_x, c_min_y, c_min_z, scale_x, scale_y, scale_z)
			: 0u;
		src_codes[i] = code;
		src_idx[i] = i;
		++hist[0][code & 0x3FFu];
		++hist[1][(code >> 10u) & 0x3FFu];
		++hist[2][(code >> 20u) & 0x3FFu];
	}

	uint32_t *dst_codes = scratch.morton_codes_tmp.data();
	uint32_t *dst_idx = scratch.indices_tmp.data();
	for (uint32_t p = 0u; p < 3u; ++p) {
		uint32_t *h = hist[p];
		uint32_t sum = 0u;
		bool skip = false;
		for (uint32_t b = 0u; b < 1024u; ++b) {
			const uint32_t c = h[b];
			if (c == item_count) {
				skip = true;
				break;
			}
			h[b] = sum;
			sum += c;
		}
		if (skip) {
			continue;
		}
		const uint32_t shift = p * 10u;
		for (uint32_t i = 0u; i < item_count; ++i) {
			const uint32_t code = src_codes[i];
			const uint32_t dst = h[(code >> shift) & 0x3FFu]++;
			dst_codes[dst] = code;
			dst_idx[dst] = src_idx[i];
		}
		std::swap(src_codes, dst_codes);
		std::swap(src_idx, dst_idx);
	}

	if (src_idx != m_item_indices.data()) {
		std::swap(m_item_indices, scratch.indices_tmp);
		std::swap(scratch.morton_codes, scratch.morton_codes_tmp);
	}

	const uint32_t *codes = scratch.morton_codes.data();
	Bvh4Node root_node;
	reset_node_empty(root_node);
	if (m_nodes.try_push_back(root_node) != ErrorCode::Ok ||
	    scratch.build_stack.try_push_back(Bvh4BuildScratch::StackItem{0u, 0u, item_count, 1u}) != ErrorCode::Ok) {
		clear();
		return ErrorCode::OutOfMemory;
	}

	struct Range {
		uint32_t begin;
		uint32_t end;
	};

	uint32_t max_depth = 1u;
	while (!scratch.build_stack.empty()) {
		const Bvh4BuildScratch::StackItem work = scratch.build_stack.back();
		scratch.build_stack.pop_back();
		if (work.depth > max_depth) {
			max_depth = work.depth;
		}

		Range ranges[4] = {};
		ranges[0] = Range{work.start, work.start + work.count};
		uint32_t range_count = 1u;

		while (range_count < 4u) {
			uint32_t best_slot = kInvalidIndex;
			uint64_t best_score = 0u;
			for (uint32_t s = 0u; s < range_count; ++s) {
				const uint32_t cnt = ranges[s].end - ranges[s].begin;
				if (cnt <= max_leaf_items) {
					continue;
				}
				const uint32_t first = codes[ranges[s].begin];
				const uint32_t last = codes[ranges[s].end - 1u];
				const uint32_t diff_bits = (first != last)
					? static_cast<uint32_t>(std::bit_width(first ^ last))
					: 0u;
				const uint64_t score = (static_cast<uint64_t>(diff_bits) << 32u) | static_cast<uint64_t>(cnt);
				if (score > best_score) {
					best_score = score;
					best_slot = s;
				}
			}
			if (best_slot == kInvalidIndex) {
				break;
			}
			const Range chosen = ranges[best_slot];
			const uint32_t mid = split_morton_range(codes, chosen.begin, chosen.end);
			ranges[best_slot] = Range{chosen.begin, mid};
			ranges[range_count++] = Range{mid, chosen.end};
		}

		reset_node_empty(m_nodes[work.node_idx]);
		for (uint32_t s = 0u; s < range_count; ++s) {
			const uint32_t cnt = ranges[s].end - ranges[s].begin;
			if (cnt <= max_leaf_items) {
				m_nodes[work.node_idx].children[s] = ranges[s].begin;
				m_nodes[work.node_idx].counts[s] = cnt;
			} else {
				const uint32_t child_node_idx = static_cast<uint32_t>(m_nodes.size());
				Bvh4Node placeholder;
				reset_node_empty(placeholder);
				if (m_nodes.try_push_back(placeholder) != ErrorCode::Ok ||
				    scratch.build_stack.try_push_back(Bvh4BuildScratch::StackItem{
				        child_node_idx, ranges[s].begin, cnt, work.depth + 1u}) != ErrorCode::Ok) {
					clear();
					return ErrorCode::OutOfMemory;
				}
				m_nodes[work.node_idx].children[s] = child_node_idx;
				m_nodes[work.node_idx].counts[s] = 0u;
			}
		}
	}

	const float total_sah = refit_nodes_and_sah(m_nodes.span(), m_item_indices.span(), item_bounds);
	m_root_bounds = compute_node_bounds(m_nodes[0u]);
	m_build_sah_cost = total_sah;
	m_cur_sah_cost = total_sah;
	m_item_count = item_count;
	m_max_depth = max_depth;
	return Result<void>::success();
}

Result<void> Bvh4Tree::refit(std::span<const LocalBounds> item_bounds) noexcept {
	if (item_bounds.size() != static_cast<std::size_t>(m_item_count)) {
		return ErrorCode::InvalidArgument;
	}
	if (m_nodes.empty()) {
		return Result<void>::success();
	}

	// Child indices are strictly greater than parent indices in both builders,
	// so scanning backwards visits every child before its parent.
	m_cur_sah_cost = refit_nodes_and_sah(m_nodes.span(), m_item_indices.span(), item_bounds);
	m_root_bounds = compute_node_bounds(m_nodes[0u]);
	return Result<void>::success();
}

} // namespace boil::geom

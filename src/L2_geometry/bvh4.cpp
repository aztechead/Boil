// Boil Physics Engine — Layer 2 Pure 4-Wide ARM64 NEON SoA BVH4 Implementation
// SPDX-License-Identifier: MIT

#include "L2_geometry/bvh4.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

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

} // namespace

void Bvh4Tree::clear() noexcept {
	m_nodes.clear();
	m_item_indices.clear();
	m_root_bounds = LocalBounds::empty();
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

	// Because collapse allocates child indices strictly greater than parent indices,
	// scanning backwards visits every child before its parent.
	for (uint32_t n = static_cast<uint32_t>(m_nodes.size()); n > 0u; --n) {
		Bvh4Node &node = m_nodes[n - 1u];
		for (uint32_t lane = 0u; lane < 4u; ++lane) {
			const uint32_t child = node.children[lane];
			const uint32_t count = node.counts[lane];
			if (count > 0u) {
				LocalBounds leaf_b = LocalBounds::empty();
				for (uint32_t j = 0u; j < count; ++j) {
					const LocalBounds &ib = item_bounds[m_item_indices[child + j]];
					if (ib.is_valid()) {
						leaf_b.expand(ib);
					}
				}
				set_node_lane(node, lane, leaf_b, child, count);
			} else if (child != kInvalidIndex) {
				const LocalBounds child_b = compute_node_bounds(m_nodes[child]);
				set_node_lane(node, lane, child_b, child, 0u);
			} else {
				set_node_lane(node, lane, LocalBounds::empty(), kInvalidIndex, 0u);
			}
		}
	}

	m_root_bounds = compute_node_bounds(m_nodes[0u]);
	return Result<void>::success();
}

} // namespace boil::geom

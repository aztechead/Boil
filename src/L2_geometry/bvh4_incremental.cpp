// Boil Physics Engine — Layer 2 BVH4 Incremental O(log N) Ancestor-Only Refit
// SPDX-License-Identifier: MIT

#include "L2_geometry/bvh4.hpp"

#include <algorithm>
#include <limits>

namespace boil::geom {

namespace {

inline constexpr uint8_t kInvalidLane = 0xFFu;

[[nodiscard]] inline float safe_surface_area_inc(const LocalBounds &b) noexcept {
	if (!b.is_valid()) {
		return 0.0f;
	}
	const math::SimdVec3 e = b.max - b.min;
	const float sa = 2.0f * (e.x() * e.y() + e.y() * e.z() + e.z() * e.x());
	return sa > 0.0f ? sa : 0.0f;
}

[[nodiscard]] inline LocalBounds load_lane_bounds(const Bvh4Node &node, uint32_t lane) noexcept {
	return LocalBounds{
		math::SimdVec3(node.min_x[lane], node.min_y[lane], node.min_z[lane]),
		math::SimdVec3(node.max_x[lane], node.max_y[lane], node.max_z[lane]),
	};
}

/// Computes the union AABB across the 4 active, non-empty lanes of `node` using NEON.
[[nodiscard]] inline LocalBounds compute_node_bounds_safe(const Bvh4Node &node) noexcept {
	const math::SimdVec4 bmin_x = math::SimdVec4::load4(node.min_x);
	const math::SimdVec4 bmin_y = math::SimdVec4::load4(node.min_y);
	const math::SimdVec4 bmin_z = math::SimdVec4::load4(node.min_z);
	const math::SimdVec4 bmax_x = math::SimdVec4::load4(node.max_x);
	const math::SimdVec4 bmax_y = math::SimdVec4::load4(node.max_y);
	const math::SimdVec4 bmax_z = math::SimdVec4::load4(node.max_z);
	const math::SimdUVec4 ch_vec = math::SimdUVec4::load4(node.children);
	const math::SimdUVec4 cnt_vec = math::SimdUVec4::load4(node.counts);

	const math::SimdUVec4 active =
		(~ch_vec.cmp_eq(math::SimdUVec4::splat(kInvalidIndex)) | cnt_vec.cmp_gt(math::SimdUVec4::zero())) &
		bmin_x.cmp_le(bmax_x) & bmin_y.cmp_le(bmax_y) & bmin_z.cmp_le(bmax_z);
	if (!active.any_true()) {
		return LocalBounds::empty();
	}

	const math::SimdVec4 pos_inf = math::SimdVec4::splat(std::numeric_limits<float>::infinity());
	const math::SimdVec4 neg_inf = math::SimdVec4::splat(-std::numeric_limits<float>::infinity());
	return LocalBounds{
		math::SimdVec3(
			math::SimdVec4::select(active, bmin_x, pos_inf).reduce_min(),
			math::SimdVec4::select(active, bmin_y, pos_inf).reduce_min(),
			math::SimdVec4::select(active, bmin_z, pos_inf).reduce_min()),
		math::SimdVec3(
			math::SimdVec4::select(active, bmax_x, neg_inf).reduce_max(),
			math::SimdVec4::select(active, bmax_y, neg_inf).reduce_max(),
			math::SimdVec4::select(active, bmax_z, neg_inf).reduce_max()),
	};
}

/// Writes `new_b` (or inverted empty `{+1e30, -1e30}` when empty) into `(node, lane)`.
/// Returns `true` if the lane bounds changed in a way that must propagate upward.
[[nodiscard]] inline bool update_lane_bounds(
	Bvh4Node &node,
	uint32_t lane,
	const LocalBounds &new_b,
	float &io_cur_sah_cost) noexcept {
	const LocalBounds old_b = load_lane_bounds(node, lane);
	const bool old_valid = old_b.is_valid();
	const bool new_valid = new_b.is_valid();
	if (!old_valid && !new_valid) {
		return false;
	}
	if (old_valid && new_valid &&
	    old_b.min.x() == new_b.min.x() && old_b.min.y() == new_b.min.y() && old_b.min.z() == new_b.min.z() &&
	    old_b.max.x() == new_b.max.x() && old_b.max.y() == new_b.max.y() && old_b.max.z() == new_b.max.z()) {
		return false;
	}

	constexpr float kPosInf = std::numeric_limits<float>::infinity();
	constexpr float kNegInf = -std::numeric_limits<float>::infinity();
	const LocalBounds store_b = new_valid
		? new_b
		: LocalBounds{math::SimdVec3::splat(kPosInf), math::SimdVec3::splat(kNegInf)};
	node.min_x[lane] = store_b.min.x();
	node.min_y[lane] = store_b.min.y();
	node.min_z[lane] = store_b.min.z();
	node.max_x[lane] = store_b.max.x();
	node.max_y[lane] = store_b.max.y();
	node.max_z[lane] = store_b.max.z();

	const float old_sa = safe_surface_area_inc(old_b);
	const float new_sa = safe_surface_area_inc(store_b);
	io_cur_sah_cost = std::max(0.0f, io_cur_sah_cost + (new_sa - old_sa));
	return true;
}

} // namespace

void Bvh4Tree::clear_incremental_index() noexcept {
	m_parent_node.clear();
	m_parent_lane.clear();
	m_item_to_node.clear();
	m_item_to_lane.clear();
}

Result<void> Bvh4Tree::ensure_incremental_index() noexcept {
	if (m_nodes.empty() || m_item_count == 0u) {
		clear_incremental_index();
		return Result<void>::success();
	}

	const std::size_t node_count = m_nodes.size();
	const std::size_t item_count = static_cast<std::size_t>(m_item_count);
	if (m_parent_node.size() == node_count &&
	    m_parent_lane.size() == node_count &&
	    m_item_to_node.size() == item_count &&
	    m_item_to_lane.size() == item_count) {
		return Result<void>::success();
	}

	if (m_item_indices.size() < item_count) {
		clear_incremental_index();
		return ErrorCode::InvalidState;
	}

	if (m_parent_node.try_resize(node_count) != ErrorCode::Ok ||
	    m_parent_lane.try_resize(node_count) != ErrorCode::Ok ||
	    m_item_to_node.try_resize(item_count) != ErrorCode::Ok ||
	    m_item_to_lane.try_resize(item_count) != ErrorCode::Ok) {
		clear_incremental_index();
		return ErrorCode::OutOfMemory;
	}

	std::fill_n(m_parent_node.data(), node_count, kInvalidIndex);
	std::fill_n(m_parent_lane.data(), node_count, kInvalidLane);
	std::fill_n(m_item_to_node.data(), item_count, kInvalidIndex);
	std::fill_n(m_item_to_lane.data(), item_count, kInvalidLane);

	const std::size_t index_count = m_item_indices.size();
	for (uint32_t ni = 0u; ni < static_cast<uint32_t>(node_count); ++ni) {
		const Bvh4Node &node = m_nodes[ni];
		for (uint32_t lane = 0u; lane < 4u; ++lane) {
			const uint32_t child = node.children[lane];
			const uint32_t count = node.counts[lane];
			if (count > 0u) {
				if (child > index_count || count > index_count - child) {
					clear_incremental_index();
					return ErrorCode::InvalidState;
				}
				for (uint32_t j = 0u; j < count; ++j) {
					const uint32_t item = m_item_indices[child + j];
					if (item < m_item_count) {
						m_item_to_node[item] = ni;
						m_item_to_lane[item] = static_cast<uint8_t>(lane);
					}
				}
			} else if (child != kInvalidIndex) {
				if (child >= static_cast<uint32_t>(node_count)) {
					clear_incremental_index();
					return ErrorCode::InvalidState;
				}
				m_parent_node[child] = ni;
				m_parent_lane[child] = static_cast<uint8_t>(lane);
			}
		}
	}

	return Result<void>::success();
}

bool Bvh4Tree::refit_item(uint32_t item_index, std::span<const LocalBounds> all_item_bounds) noexcept {
	if (m_nodes.empty() || item_index >= m_item_count || all_item_bounds.size() != static_cast<std::size_t>(m_item_count)) {
		return false;
	}
	if (!ensure_incremental_index().ok()) {
		return false;
	}

	const uint32_t node_count = static_cast<uint32_t>(m_nodes.size());
	uint32_t node_idx = m_item_to_node[item_index];
	const uint8_t leaf_lane = m_item_to_lane[item_index];
	if (node_idx >= node_count || leaf_lane >= 4u) {
		return false;
	}

	Bvh4Node &leaf_node = m_nodes[node_idx];
	const uint32_t first = leaf_node.children[leaf_lane];
	const uint32_t count = leaf_node.counts[leaf_lane];
	const std::size_t index_count = m_item_indices.size();
	if (count == 0u || first > index_count || count > index_count - first) {
		return false;
	}

	LocalBounds leaf_bounds = LocalBounds::empty();
	for (uint32_t j = 0u; j < count; ++j) {
		const uint32_t item = m_item_indices[first + j];
		if (item < m_item_count) {
			const LocalBounds &ib = all_item_bounds[item];
			if (ib.is_valid()) {
				if (!leaf_bounds.is_valid()) {
					leaf_bounds = ib;
				} else {
					leaf_bounds.expand(ib);
				}
			}
		}
	}

	if (!update_lane_bounds(leaf_node, leaf_lane, leaf_bounds, m_cur_sah_cost)) {
		return true;
	}

	for (uint32_t hops = 0u; hops < node_count; ++hops) {
		const uint32_t parent_idx = m_parent_node[node_idx];
		const uint8_t parent_lane = m_parent_lane[node_idx];
		const LocalBounds node_bounds = compute_node_bounds_safe(m_nodes[node_idx]);
		if (parent_idx == kInvalidIndex || parent_lane >= 4u || parent_idx >= node_count || parent_idx == node_idx) {
			m_root_bounds = node_bounds;
			if (!m_root_bounds.is_valid()) {
				m_cur_sah_cost = 0.0f;
			}
			break;
		}
		if (!update_lane_bounds(m_nodes[parent_idx], parent_lane, node_bounds, m_cur_sah_cost)) {
			break;
		}
		node_idx = parent_idx;
	}

	return true;
}

void Bvh4Tree::refit_items(
	std::span<const uint32_t> dirty_items,
	std::span<const LocalBounds> all_item_bounds) noexcept {
	if (dirty_items.empty() || m_nodes.empty() || all_item_bounds.size() != static_cast<std::size_t>(m_item_count)) {
		return;
	}
	if (!ensure_incremental_index().ok()) {
		return;
	}
	for (uint32_t item : dirty_items) {
		(void)refit_item(item, all_item_bounds);
	}
}

} // namespace boil::geom

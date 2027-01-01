// Boil Physics Engine — Layer 6 Active-Only Persistent Island Builder
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L3_matter/reference_frame.hpp"
#include "L4_spatial/space_broadphase.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>

#include <cstdint>
#include <span>

namespace boil::world {

struct IslandBuildConfig {
	float sleep_linear_threshold = 0.03f;  // m/s relative to island origin_vel (and non-dynamic contacts)
	float sleep_angular_threshold = 0.03f; // rad/s
	float time_before_sleep = 0.5f;        // seconds below threshold before island sleeps
	bool allow_sleep = true;
	bool allow_free_body_sleep = false;    // keep free-coasting bodies with no contacts/constraints awake
	bool wake_sleeping_neighbors = true;   // automatically wake sleeping dynamic bodies joined by contact/constraint
};

struct IslandContactKey {
	uint32_t slot_a = kInvalidIndex;
	uint32_t slot_b = kInvalidIndex;
};

/// Active-only, deterministic connected-component island builder using path-halving DSU.
/// Runs in O(N_awake + M_contacts + K_constraints) via generation-stamped lookup tables with
/// zero per-step heap allocations once warmed up. Static and kinematic bodies NEVER bridge
/// separate dynamic islands.
class IslandBuilder {
public:
	IslandBuilder() noexcept = default;

	/// Clears generated slices and metadata while retaining allocated buffer capacity.
	void clear() noexcept;

	/// Builds LPT-sorted active islands (largest first) with exact FP64 origin_pos & origin_vel.
	/// Wakes sleeping dynamic bodies connected to active bodies when `config.wake_sleeping_neighbors` is true.
	[[nodiscard]] ErrorCode build(
		matter::BodyStore &bodies,
		std::span<const spatial::ContactManifold> contacts,
		std::span<const matter::ConstraintEdge> constraints,
		const IslandBuildConfig &config = {}) noexcept;

	/// Fast overload reading a compact 8B/contact `IslandContactKey` array (all entries assumed
	/// to have `point_count > 0`) instead of striding across 400B `ContactManifold` records.
	[[nodiscard]] ErrorCode build_from_keys(
		matter::BodyStore &bodies,
		std::span<const IslandContactKey> contact_keys,
		std::span<const matter::ConstraintEdge> constraints,
		const IslandBuildConfig &config = {}) noexcept;

	/// Evaluates relative linear + angular speeds for every awake island and deactivates islands
	/// that remain below sleep thresholds for `config.time_before_sleep`. Returns islands slept.
	/// When `frames` is non-null, bodies attached to a moving reference frame are evaluated relative
	/// to that frame's world velocity and angular velocity.
	[[nodiscard]] uint32_t update_island_sleep(
		matter::BodyStore &bodies,
		float dt,
		const IslandBuildConfig &config = {},
		const matter::ReferenceFrameTree *frames = nullptr) noexcept;

	[[nodiscard]] std::span<const matter::IslandSlice> islands() const noexcept { return m_islands.span(); }
	[[nodiscard]] std::span<const uint32_t> body_slots() const noexcept { return m_body_slots.span(); }
	[[nodiscard]] std::span<const uint32_t> free_slots() const noexcept { return m_free_slots.span(); }
	[[nodiscard]] std::span<const uint32_t> contact_indices() const noexcept { return m_contact_indices.span(); }
	[[nodiscard]] std::span<const uint32_t> constraint_indices() const noexcept { return m_constraint_indices.span(); }
	[[nodiscard]] std::span<const uint32_t> woken_slots() const noexcept { return m_woken_slots.span(); }

	[[nodiscard]] uint32_t active_island_count() const noexcept;
	[[nodiscard]] uint32_t dynamic_body_count(uint32_t island_index) const noexcept;

private:
	struct PendingEdge {
		uint32_t node = kInvalidIndex;
		uint32_t edge_index = 0u;
		uint32_t non_dyn_slot = kInvalidIndex;
	};

	struct RawIsland {
		uint32_t dynamic_count = 0u;
		uint32_t contact_count = 0u;
		uint32_t constraint_count = 0u;
		uint32_t min_dynamic_slot = kInvalidIndex;
		uint32_t dyn_offset = 0u;
		uint32_t contact_offset = 0u;
		uint32_t constraint_offset = 0u;
	};

	struct IslandMeta {
		uint32_t dynamic_count = 0u;
	};

	[[nodiscard]] ErrorCode ensure_body_lookup(std::size_t body_count) noexcept;
	[[nodiscard]] ErrorCode ensure_non_dyn_stamp(std::size_t body_count) noexcept;
	void advance_build_stamp() noexcept;
	void advance_non_dyn_stamp() noexcept;

	[[nodiscard]] uint32_t find_root(uint32_t node) const noexcept;
	[[nodiscard]] uint32_t unite_nodes(uint32_t a, uint32_t b, bool wake = false) noexcept;
	[[nodiscard]] Result<uint32_t> get_or_create_node(uint32_t slot, bool awake) noexcept;

	template <bool UseKeys, typename ContactSpan>
	[[nodiscard]] ErrorCode build_impl(
		matter::BodyStore &bodies,
		ContactSpan contacts,
		std::span<const matter::ConstraintEdge> constraints,
		const IslandBuildConfig &config) noexcept;

	// Generation-stamped O(1) body_slot -> DSU node table (avoids O(N_total) clear per step)
	core::AlignedBuffer<uint32_t, 64u> m_slot_stamp;
	core::AlignedBuffer<uint32_t, 64u> m_slot_node;
	core::AlignedBuffer<uint32_t, 64u> m_non_dyn_stamp;
	uint32_t m_stamp = 0u;
	uint32_t m_non_dyn_cur_stamp = 0u;

	// Disjoint-set union arrays (sized to contact/constraint-touched dynamic nodes only)
	mutable core::AlignedBuffer<uint32_t, 64u> m_dsu_parent;
	core::AlignedBuffer<uint32_t, 64u> m_dsu_slot;
	core::AlignedBuffer<uint8_t, 16u> m_dsu_awake;
	core::AlignedBuffer<uint32_t, 64u> m_root_to_raw;

	// Per-step CSR scratch buffers
	core::AlignedBuffer<PendingEdge, 16u> m_pending_contacts;
	core::AlignedBuffer<PendingEdge, 16u> m_pending_constraints;
	core::AlignedBuffer<uint32_t, 16u> m_pending_contact_raw;
	core::AlignedBuffer<uint32_t, 16u> m_pending_constraint_raw;
	core::AlignedBuffer<RawIsland, 16u> m_raw_islands;
	core::AlignedBuffer<uint32_t, 16u> m_raw_to_out;
	core::AlignedBuffer<uint32_t, 16u> m_raw_dyn_slots;
	core::AlignedBuffer<uint32_t, 16u> m_raw_constraint_edges;
	core::AlignedBuffer<uint32_t, 16u> m_raw_cursors;
	core::AlignedBuffer<uint32_t, 16u> m_island_order;
	core::AlignedBuffer<uint32_t, 16u> m_island_non_dyn_scratch;

	// Output buffers (dynamic slots are placed first inside each IslandSlice; untouched free bodies go flat into m_free_slots)
	core::AlignedBuffer<matter::IslandSlice, 16u> m_islands;
	core::AlignedBuffer<IslandMeta, 16u> m_island_meta;
	core::AlignedBuffer<uint32_t, 64u> m_body_slots;
	core::AlignedBuffer<uint32_t, 64u> m_free_slots;
	core::AlignedBuffer<uint32_t, 64u> m_contact_indices;
	core::AlignedBuffer<uint32_t, 64u> m_constraint_indices;
	core::AlignedBuffer<uint32_t, 64u> m_woken_slots;
};

/// Flood-fills wakefulness across touching sleeping dynamic bodies via padded broadphase AABB
/// overlaps starting from awake dynamic slots in `seed_slots`. Static and kinematic bodies never
/// bridge wakefulness across stacks.
uint32_t propagate_wake_flood_fill(
	matter::BodyStore &bodies,
	const geom::ShapeStore &shapes,
	const spatial::SpaceBroadphase &broadphase,
	core::AlignedBuffer<uint32_t> &wake_queue,
	std::span<const uint32_t> seed_slots,
	double pad = 0.05) noexcept;

} // namespace boil::world

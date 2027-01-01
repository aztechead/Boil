// Boil Physics Engine — Layer 6 Lazy Contact Event Materialization
// SPDX-License-Identifier: MIT

#pragma once

#include "L6_world/world_impl.hpp"

#include <cstddef>
#include <cstdint>

namespace boil::world {

inline constexpr std::size_t kMaxContactEventsPerStep = 16384u;

/// Clears any pending deferred contact-event state without materializing events.
void clear_deferred_contact_events(WorldCore &core) noexcept;

/// Materializes contact events from solved island scratch (in exact island/manifold/point order)
/// for the specified island count. Used by both eager paths (multi-substep / thermal / ablation)
/// and on-demand flushing.
void materialize_islands_contact_events(
	WorldCore &core,
	uint32_t island_count,
	bool do_thermal,
	bool do_ablation,
	double dt_sub) noexcept;

/// Flushes deferred contact events into core.contact_events if any are pending.
/// Must be called before draining contact events or before destroying/remapping body slots.
void flush_deferred_contact_events(WorldCore &core) noexcept;

/// Records frictional dissipation and thermal contact conduction for a solved or relativistic pair.
void record_thermal_contact_pair(
	WorldCore &core,
	uint32_t slot_a,
	uint32_t slot_b,
	BodyHandle body_a,
	BodyHandle body_b,
	double dissipated_j,
	double dt_sub) noexcept;

} // namespace boil::world

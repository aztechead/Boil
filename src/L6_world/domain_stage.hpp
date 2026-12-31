// Boil Physics Engine — Layer 6 Terrain Impact Routing & Multi-Domain Step Stage
// SPDX-License-Identifier: MIT

#pragma once

#include "L6_world/world_impl.hpp"

#include <span>

namespace boil::world {

/// Routes deduplicated CCD/solver impact events to deformable heightfield terrains,
/// preserving per-cell materials, invalidating stale terrain manifolds, and waking
/// dynamic bodies losing support inside each crater bounds (GRD-14).
void route_terrain_impacts(
	WorldCore &core,
	std::span<const matter::ImpactEvent> impacts) noexcept;

/// Steps soft bodies, strand hair simulations, parallel characters, water volumes,
/// and stratified atmosphere using the active thermal budget and gravity/frame context.
void step_domains_and_actors(
	WorldCore &core,
	double dt_sub,
	const substrate::AdaptiveBudget &budget) noexcept;

} // namespace boil::world

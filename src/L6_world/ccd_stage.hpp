// Boil Physics Engine — Layer 6 Post-Solve Swept CCD & Position Commit Stage
// SPDX-License-Identifier: MIT

#pragma once

#include "L6_world/world_impl.hpp"

namespace boil::world {

/// Runs post-solve opt-in swept CCD against start-of-step body positions and broadphase
/// bounds using post-solve velocities, resolves TOI hits, emits ImpactEvents into
/// `core.scratch_ccd_impacts`, and commits staged position deltas for all other active
/// dynamic bodies.
void apply_ccd_and_positions(WorldCore &core, double dt_sub) noexcept;

} // namespace boil::world

// Boil Physics Engine — Layer 6 Unified Multi-Physics Step Pipeline
// SPDX-License-Identifier: MIT

#pragma once

#include "L6_world/world_impl.hpp"

#include <boil/result.hpp>

#include <cstdint>

namespace boil::world {

/// Advances the complete Boil simulation universe by `dt` seconds across `substeps` equal substeps.
/// Orchestrates thermal budgeting, reference frames, gravity & fluid wrenches, swept CCD,
/// two-level broadphase, parallel narrowphase, active-only island solving, deformable terrain
/// feedback (One Spatial Truth), soft bodies, parallel characters, water, and atmosphere.
[[nodiscard]] Result<void> run_step(WorldCore &core, double dt, uint32_t substeps = 1u) noexcept;

} // namespace boil::world

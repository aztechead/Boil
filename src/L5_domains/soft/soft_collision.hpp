// Boil Physics Engine — Layer 5 Soft-Body-vs-Soft-Body Spatial-Hash Collision
// SPDX-License-Identifier: MIT

#pragma once

#include "L5_domains/soft/soft_body.hpp"

#include <boil/platform.hpp>

#include <cstdint>

namespace boil::soft {

struct SoftCollisionConfig {
	float contact_thickness = 0.24f; // minimum separation distance between colliding vertices (m)
	float stiffness = 0.75f;         // positional projection relaxation in (0, 1]
	float friction = 0.25f;          // tangential velocity damping on contact in [0, 1]
	uint32_t max_iterations = 2u;
};

struct SoftCollisionStats {
	uint32_t contact_pairs = 0u;
	float max_penetration = 0.0f;
};

/// Resolves vertex-proximity contacts between two XPBD soft bodies using a deterministic
/// 3D spatial hash grid, inverse-mass-weighted positional projection, and momentum-conserving
/// inelastic normal + tangential friction impulses.
[[nodiscard]] BOIL_EXPORT SoftCollisionStats resolve_soft_body_pair_collisions(
	SoftBodySim &a,
	SoftBodySim &b,
	const SoftCollisionConfig &cfg = {},
	float dt = 1.0f / 60.0f) noexcept;

} // namespace boil::soft

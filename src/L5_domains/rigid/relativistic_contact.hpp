// Boil Physics Engine — Layer 5A Special-Relativistic 4-Momentum Collision Solver
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>

#include "L1_substrate/math_simd.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/relativity.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <cstdint>
#include <span>

namespace boil::rigid {

/// Outcome of a special-relativistic 2-body collision resolved in the center-of-momentum
/// (dynamic-dynamic) or rest frame of the static/kinematic body.
struct RelativisticCollisionResult {
	bool resolved = false;
	math::SimdDVec3 new_vel_a = math::SimdDVec3::zero();
	math::SimdDVec3 new_vel_b = math::SimdDVec3::zero();
	math::SimdDVec3 impulse_on_b = math::SimdDVec3::zero(); ///< Proper 3-momentum transfer dp_b = -dp_a (N*s).
	double energy_before_j = 0.0; ///< Total relativistic energy E = sum(m*c^2 + K) before collision (J).
	double energy_after_j = 0.0;  ///< Total relativistic energy E = sum(m*c^2 + K) after collision (J).
};

/// Resolves an approaching 2-body collision along `normal_ab` (unit normal pointing A -> B)
/// using exact special-relativistic 4-momentum Lorentz boosts.
///
/// - Approaching test follows Boil convention: `dot(vel_b - vel_a, normal_ab) < 0`.
/// - Dynamic-Dynamic: boosts both 4-momenta into the COM frame (p_a* + p_b* = 0), reflects
///   the normal component by `-(1 + restitution) * (p_a* . n) * n`, recomputes exact on-shell
///   energies, and inverse-boosts back to the lab frame. For `restitution == 1`, total lab
///   4-momentum (E_a + E_b, p_a + p_b) is conserved to machine precision.
/// - Dynamic-Static/Kinematic: boosts the dynamic body's 4-momentum into the non-dynamic
///   body's rest frame, reflects its normal momentum component, and boosts back.
/// - Uses cancellation-free kinetic energy helpers from `relativity.hpp` so low-speed
///   collisions (v << c) retain full FP64 precision.
[[nodiscard]] RelativisticCollisionResult resolve_relativistic_pair_collision(
	const math::SimdDVec3 &vel_a,
	double mass_a,
	bool dynamic_a,
	const math::SimdDVec3 &vel_b,
	double mass_b,
	bool dynamic_b,
	const math::SimdDVec3 &normal_ab,
	double restitution,
	double speed_of_light = matter::relativity::kSpeedOfLight) noexcept;

/// Resolves all approaching non-sensor contact manifolds directly on `bodies` using
/// special-relativistic 4-momentum collisions. Returns the number of manifolds resolved.
uint32_t solve_relativistic_manifolds(
	std::span<const spatial::ContactManifold> manifolds,
	matter::BodyStore &bodies,
	double speed_of_light = matter::relativity::kSpeedOfLight) noexcept;

} // namespace boil::rigid

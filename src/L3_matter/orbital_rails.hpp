// Boil Physics Engine — Layer 3 Analytic FP64 Universal-Variable Kepler & Orbital Rails
// SPDX-License-Identifier: MIT

#pragma once

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L3_matter/space_coord.hpp"

#include <boil/platform.hpp>
#include <boil/result.hpp>

namespace boil::matter {

struct OrbitalElements {
	double semi_major_axis = 0.0;      ///< m (+ elliptic, - hyperbolic, inf parabolic)
	double eccentricity = 0.0;         ///< dimensionless >= 0
	double inclination_rad = 0.0;      ///< rad in [0, pi]
	double periapsis = 0.0;            ///< m
	double apoapsis = 0.0;             ///< m (inf for parabolic/hyperbolic)
	double period_s = 0.0;             ///< s (inf for parabolic/hyperbolic)
	double specific_energy = 0.0;      ///< J/kg = 0.5*v^2 - mu/r
	math::SimdDVec3 angular_momentum = math::SimdDVec3::zero(); ///< h = r x v (m^2/s)
	double specific_ang_mom_mag = 0.0; ///< |h| (m^2/s)
};

struct SoiCrossingResult {
	bool found = false;
	bool exiting = false;
	double time_s = 0.0;
	math::SimdDVec3 r = math::SimdDVec3::zero();
	math::SimdDVec3 v = math::SimdDVec3::zero();
};

struct ClosestApproachResult {
	bool valid = false;
	double time_s = 0.0;
	double distance_m = 0.0;
	math::SimdDVec3 r = math::SimdDVec3::zero();
	math::SimdDVec3 v = math::SimdDVec3::zero();
};

/// Inertial primary-relative state captured when freezing a live body onto analytic rails.
struct FrozenCoastState {
	math::SimdDVec3 rel_pos = math::SimdDVec3::zero();
	math::SimdDVec3 rel_vel = math::SimdDVec3::zero();
	math::DQuat rotation = math::DQuat::identity();
	math::SimdDVec3 omega = math::SimdDVec3::zero();
};

[[nodiscard]] double stumpff_c(double z) noexcept;
[[nodiscard]] double stumpff_s(double z) noexcept;

/// Analytic FP64 universal-variable Kepler propagator (elliptic, parabolic, and hyperbolic).
[[nodiscard]] Result<void> propagate_kepler_universal(
	math::SimdDVec3 r0, math::SimdDVec3 v0, double mu, double dt,
	math::SimdDVec3 &out_r, math::SimdDVec3 &out_v) noexcept;

[[nodiscard]] Result<OrbitalElements> compute_orbital_elements(
	math::SimdDVec3 r, math::SimdDVec3 v, double mu) noexcept;

[[nodiscard]] SoiCrossingResult detect_soi_crossing(
	math::SimdDVec3 r0, math::SimdDVec3 v0, double mu, double soi_radius, double dt_max) noexcept;

[[nodiscard]] ClosestApproachResult closest_approach_kepler(
	math::SimdDVec3 r0, math::SimdDVec3 v0, double mu, double dt_max) noexcept;

[[nodiscard]] ClosestApproachResult closest_approach_kepler(
	math::SimdDVec3 r0_a, math::SimdDVec3 v0_a, math::SimdDVec3 r0_b, math::SimdDVec3 v0_b,
	double mu, double dt_max) noexcept;

[[nodiscard]] FrozenCoastState freeze_body_to_rails(
	SpacePos body_pos, math::SimdDVec3 body_vel, math::DQuat body_rot, math::SimdDVec3 body_omega,
	SpacePos primary_pos, math::SimdDVec3 primary_vel) noexcept;

[[nodiscard]] Result<void> thaw_rails_to_body(
	const FrozenCoastState &st, double dt, double mu,
	SpacePos primary_pos_end, math::SimdDVec3 primary_vel_end,
	SpacePos &out_body_pos, math::SimdDVec3 &out_body_vel,
	math::DQuat &out_body_rot, math::SimdDVec3 &out_body_omega) noexcept;

} // namespace boil::matter

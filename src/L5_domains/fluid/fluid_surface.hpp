// Boil Physics Engine — Layer 5D Unified Lifting/Control Surface Primitive (Air & Water)
// SPDX-License-Identifier: MIT

#pragma once

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"

#include <boil/platform.hpp>

namespace boil::fluid {

/// Unified lifting/control surface descriptor for aircraft wings/stabilizers/control surfaces
/// in variable-density atmospheres and submarine dive planes/rudders/hydrofoils in water.
struct FluidSurfaceSpec {
	math::SimdVec3 local_cp = math::SimdVec3::zero();
	math::SimdVec3 local_normal = math::SimdVec3(0.0f, 1.0f, 0.0f);
	math::SimdVec3 local_chord = math::SimdVec3(1.0f, 0.0f, 0.0f);
	float area = 1.0f;
	float cl_slope = 6.283185f;            // 2*pi thin airfoil theory
	float stall_angle_rad = 0.2618f;       // 15 deg
	float cd0 = 0.02f;
	float aspect_ratio = 6.0f;
	float oswald_efficiency = 0.85f;
	float control_deflection_rad = 0.0f;   // aileron/elevator/rudder/dive-plane deflection
	float control_effectiveness = 0.6f;    // effective zero-lift AoA shift d_alpha0 = eff * deflection
	float cm0 = 0.0f;                      // camber pitching moment coefficient
	float chord_len = 1.0f;                // reference chord for M_pitch = q * S * c * cm
};

/// Result of evaluating a FluidSurfaceSpec in world coordinates.
struct FluidSurfaceEval {
	math::SimdDVec3 force_world = math::SimdDVec3::zero();
	math::SimdDVec3 torque_world = math::SimdDVec3::zero();
	float cl = 0.0f;
	float cd = 0.0f;
	float mach = 0.0f;
	float aoa_rad = 0.0f;
};

/// Evaluates thin-airfoil lift with smooth 360-degree post-stall rollover,
/// induced drag C_Di = C_L^2 / (pi * e * AR), and flat-plate perpendicular drag.
BOIL_EXPORT void evaluate_polar_coefficients(
	float cl_slope,
	float stall_angle_rad,
	float cd0,
	float aspect_ratio,
	float oswald_efficiency,
	float cd_flat_plate,
	float alpha_rad,
	float &out_cl,
	float &out_cd) noexcept;

/// Exact 6-DOF passive kinetic energy guard ensuring KE_rel_after <= KE_rel_before.
BOIL_EXPORT void clamp_passive_wrench_6dof(
	const math::SimdDVec3 &v0,
	const math::DQuat &rot,
	const math::SimdDVec3 &w_world,
	double inv_m,
	const math::SimdVec3 &inv_i,
	double dt,
	math::SimdDVec3 &io_f,
	math::SimdDVec3 &io_tau) noexcept;

/// Evaluates aerodynamic or hydrodynamic force and torque for a lifting/control surface,
/// including Mach compressibility (Prandtl-Glauert subsonic, smooth transonic wave-drag bump
/// near M = 1.05, Ackeret supersonic), camber/control pitching moment, and 6-DOF passive KE guard.
[[nodiscard]] BOIL_EXPORT FluidSurfaceEval evaluate_fluid_surface(
	const FluidSurfaceSpec &spec,
	const math::DQuat &body_rot,
	const math::SimdDVec3 &body_vel,
	const math::SimdDVec3 &body_omega,
	const math::SimdDVec3 &fluid_vel,
	double rho,
	double speed_of_sound,
	double inv_mass,
	const math::SimdVec3 &inv_inertia_diag,
	double dt) noexcept;

} // namespace boil::fluid

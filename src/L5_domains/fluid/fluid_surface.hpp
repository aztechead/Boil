// Boil Physics Engine — Layer 5D Unified Lifting/Control Surface Primitive (Air & Water)
// SPDX-License-Identifier: MIT

#pragma once

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"

#include <boil/platform.hpp>

#include <cstdint>
#include <span>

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
	float cd_flat_plate = 1.28f;           // peak perpendicular flat-plate drag coefficient
	float alpha0_rad = 0.0f;               // zero-lift AoA for cambered airfoils
	float cmq = 0.0f;                      // nondimensional chordwise pitch-rate damping (<= 0 for damping)
	bool cl_slope_is_section_2d = false;   // when true, apply Prandtl/Helmbold finite-AR slope reduction
	float ground_clearance_m = -1.0f;      // < 0 disabled; >= 0 applies Wieselsberger ground effect
	float downwash_rad = 0.0f;             // optional wing-to-tail downwash subtracted from aoa_rad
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

/// Unclamped surface aerodynamic/hydrodynamic evaluation for coupled multi-surface solving.
struct FluidSurfaceRawEval {
	math::SimdDVec3 r_cp_world = math::SimdDVec3::zero();
	math::SimdDVec3 flow_dir_cn = math::SimdDVec3::zero();
	math::SimdDVec3 lift_dir = math::SimdDVec3::zero();
	math::SimdDVec3 span_dir = math::SimdDVec3::zero();
	math::SimdDVec3 force_drag_cn = math::SimdDVec3::zero();
	math::SimdDVec3 force_drag_span = math::SimdDVec3::zero();
	math::SimdDVec3 force_lift = math::SimdDVec3::zero();
	math::SimdDVec3 torque_cm_static = math::SimdDVec3::zero();
	double cmq_damp_coeff = 0.0; // >= 0: tau_cmq = -cmq_damp_coeff * dot(omega, span_dir) * span_dir
	double d_cn_coeff = 0.0;     // >= 0: |force_drag_cn| = d_cn_coeff * v_cn_speed
	double d_span_coeff = 0.0;   // >= 0: |force_drag_span| = d_span_coeff * |v_span|
	double lift_coeff = 0.0;     // signed: force_lift = lift_coeff * v_cn_speed * lift_dir
	float cl = 0.0f;
	float cd = 0.0f;
	float mach = 0.0f;
	float aoa_rad = 0.0f;
	float q_dyn = 0.0f;
};

/// Per-surface input descriptor for the coupled body-level 6x6 aerodynamic solver.
struct CoupledAeroSurfaceInput {
	FluidSurfaceSpec spec{};
	math::SimdDVec3 fluid_vel = math::SimdDVec3::zero();
	double rho = 0.0;
	double speed_of_sound = 340.29;
	float exposure = 1.0f;
};

/// Per-surface coupled reaction output for diagnostics and two-way wake deposition.
struct CoupledAeroSurfaceReaction {
	math::SimdDVec3 local_cp = math::SimdDVec3::zero();
	math::SimdDVec3 force_world = math::SimdDVec3::zero();
	float cl = 0.0f;
	float cd = 0.0f;
	float aoa_rad = 0.0f;
	float q_dyn = 0.0f;
};

/// Equivalent body wrench returned by solve_coupled_aero_body_6dof.
struct CoupledAeroBodyResult {
	math::SimdDVec3 equiv_force_world = math::SimdDVec3::zero();
	math::SimdDVec3 equiv_torque_world = math::SimdDVec3::zero();
	float max_q_dyn = 0.0f;
};

/// Evaluates thin-airfoil lift with smooth 360-degree post-stall rollover,
/// induced drag C_Di = C_L^2 / (pi * e * AR) blended out in stall, and flat-plate drag.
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

/// Extended polar evaluation adding camber zero-lift offset, downwash, optional finite-AR
/// Prandtl/Helmbold lift-slope reduction, Wieselsberger ground effect, and stall blend output.
BOIL_EXPORT void evaluate_polar_coefficients_ex(
	float cl_slope,
	float stall_angle_rad,
	float cd0,
	float aspect_ratio,
	float oswald_efficiency,
	float cd_flat_plate,
	float alpha_rad,
	float alpha0_rad,
	float downwash_rad,
	bool cl_slope_is_section_2d,
	float area,
	float ground_clearance_m,
	float &out_cl,
	float &out_cd,
	float &out_stall_blend) noexcept;

/// Exact 6-DOF passive kinetic energy guard ensuring KE_rel_after <= KE_rel_before.
BOIL_EXPORT void clamp_passive_wrench_6dof(
	const math::SimdDVec3 &v0,
	const math::DQuat &rot,
	const math::SimdDVec3 &w_world,
	double inv_m,
	const math::SimdVec3 &inv_i,
	double dt,
	math::SimdDVec3 &io_f,
	math::SimdDVec3 &io_tau,
	const math::SimdQuat &inertia_rot = math::SimdQuat::identity()) noexcept;

/// Evaluates raw (unclamped) aerodynamic/hydrodynamic forces, moments, and linearized
/// drag/lift/pitch-damping coefficients with spanwise-flow decomposition and Mach scaling.
[[nodiscard]] BOIL_EXPORT FluidSurfaceRawEval evaluate_fluid_surface_raw(
	const FluidSurfaceSpec &spec,
	const math::DQuat &body_rot,
	const math::SimdDVec3 &body_vel,
	const math::SimdDVec3 &body_omega,
	const math::SimdDVec3 &fluid_vel,
	double rho,
	double speed_of_sound) noexcept;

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
	double dt,
	const math::SimdQuat &inertia_rot = math::SimdQuat::identity()) noexcept;

/// Coupled body-level 6x6 implicit aerodynamic/hydrodynamic solver assembling exact skew-symmetric
/// gyroscopic lift, PSD drag, and pitch-rate damping across all surfaces simultaneously.
/// Zero heap allocation, surface-order invariant, supports locked DOFs and rotation-only bodies.
[[nodiscard]] BOIL_EXPORT CoupledAeroBodyResult solve_coupled_aero_body_6dof(
	std::span<const CoupledAeroSurfaceInput> surfaces,
	const math::DQuat &body_rot,
	const math::SimdQuat &inertia_rot,
	const math::SimdDVec3 &body_vel,
	const math::SimdDVec3 &body_omega,
	double inv_mass,
	const math::SimdVec3 &inv_inertia_diag,
	uint8_t dof_mask,
	double dt,
	std::span<CoupledAeroSurfaceReaction> out_reactions = {}) noexcept;

} // namespace boil::fluid

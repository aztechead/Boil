// Boil Physics Engine — Layer 6 Frame Sync, Wrench Snapshot & Verlet Integration Stage
// SPDX-License-Identifier: MIT

#pragma once

#include "L6_world/world_impl.hpp"

#include <cstdint>

namespace boil::world {

/// Snapshots caller-applied BodyStore forces and torques once before the substep loop
/// so external wrenches persist at full magnitude across every substep.
void snapshot_user_wrenches(WorldCore &core) noexcept;

/// Clears BodyStore external forces and torques once after all substeps complete.
void clear_user_wrenches(WorldCore &core) noexcept;

/// Synchronizes Static/Kinematic bodies attached to live reference frames to their
/// composed world poses and effective rotating-frame surface velocities (ORB-17).
void sync_frame_attached_bodies(WorldCore &core) noexcept;

/// Restores user wrenches, updates vehicles on the current substep, couples fluid/aero
/// wrenches (masking air drag on submerged bodies and waking non-submerged wind-pushed bodies),
/// wakes sleeping dynamics overlapping moving kinematics/frames, adds gravity-gradient torques,
/// and kicks dynamic velocities with damping and forces in true inertial world space.
void pre_integrate_and_kick_verlet(WorldCore &core, double dt_sub) noexcept;

/// Advances unattached kinematic poses and rotations once after solve and CCD complete.
/// Skips position advancement for slots already handled by swept CCD (`ccd_handled[slot] != 0`).
void advance_unattached_kinematics_post_ccd(
	WorldCore &core,
	double dt_sub,
	std::span<const uint8_t> ccd_handled) noexcept;

/// Integrates orientation and angular velocity over `dt_sub` using an FP64 midpoint step
/// that conserves world-space angular momentum L = R I R^T w when all 3 rotational DOFs are free.
void integrate_rotation_conserving_angular_momentum(
	math::DQuat &io_rot,
	math::SimdDVec3 &io_omega,
	const math::SimdVec3 &inv_inertia_diag,
	uint8_t dof_mask,
	double dt_sub) noexcept;

/// Full-FP64 fast path for contact-free, constraint-free islands: preserves DQuat/omega
/// precision, conserves angular momentum (Dzhanibekov), and switches gravity to exact
/// Kick-Drift-Kick Velocity-Verlet when point-mass gravity sources are present.
void integrate_free_island_f64(WorldCore &core, uint32_t island_idx, double dt_sub) noexcept;

/// Applies the second half-step gravity kick 0.5 * g(x_1) * dt_sub to free-flying dynamic
/// bodies after position commit / CCD when point-mass gravity sources are active.
void finish_free_body_verlet_kicks(WorldCore &core, double dt_sub) noexcept;

} // namespace boil::world

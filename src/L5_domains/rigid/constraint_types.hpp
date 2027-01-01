// Boil Physics Engine — Layer 5 Rigid Body Constraint Descriptors (All 12 Joint Types)
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/units.hpp>

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"

#include <cstdint>

namespace boil::rigid {

/// Non-virtual tagged discriminant covering all 12 Jolt-equivalent joint types.
enum class ConstraintKind : uint8_t {
	Fixed = 0,
	Point = 1,
	Distance = 2,
	Hinge = 3,
	Slider = 4,
	Cone = 5,
	SwingTwist = 6,
	SixDof = 7,
	Gear = 8,
	RackAndPinion = 9,
	Pulley = 10,
	Path = 11,
};

/// Joint motor operating mode (velocity drive or implicit PD position servo).
enum class MotorMode : uint8_t {
	Off = 0,
	Velocity = 1,
	Position = 2,
};

/// Catto soft-constraint spring parameters. `frequency_hz <= 0` denotes a hard rigid constraint.
struct SpringSettings {
	float frequency_hz = 0.0f;
	float damping_ratio = 0.0f;

	[[nodiscard]] constexpr bool is_soft() const noexcept { return frequency_hz > 0.0f; }
};

/// Joint actuator settings for velocity or PD position servo control with force/torque cap.
struct MotorSettings {
	MotorMode mode = MotorMode::Off;
	float target_velocity = 0.0f;   // m/s (linear) or rad/s (angular)
	float target_position = 0.0f;   // m (linear) or rad (angular)
	float kp = 0.0f;                // proportional stiffness (N/m or N*m/rad)
	float kd = 0.0f;                // derivative damping (N*s/m or N*m*s/rad)
	float max_force_torque = 1.0e20f; // N (linear) or N*m (angular)

	[[nodiscard]] constexpr bool is_active() const noexcept { return mode != MotorMode::Off; }
};

/// Descriptor for a single rigid-body joint.
/// Setting `body_a` or `body_b` to `kInvalidIndex` anchors that side to the static world ground (JNT-03).
///
/// Type-specific parameter mapping:
///  - Fixed:         anchors (`local_pos_a/b`) and `ref_rel_rot`.
///  - Point:         anchors (`local_pos_a/b`).
///  - Distance:      `min_limit`/`max_limit` (equal -> rigid rod; min < max -> range), optional `spring`.
///  - Hinge:         `local_axis_a/b`, `local_normal_a/b`, `min_limit`/`max_limit` (rad), `motor`, `spring`.
///  - Slider:        `local_axis_a/b`, `ref_rel_rot`, `min_limit`/`max_limit` (m), `motor`, `spring`.
///  - Cone:          anchors + `local_axis_a/b`, `max_limit` = cone half-angle (rad).
///  - SwingTwist:    `min_limit` = swing Y half-angle (rad), `max_limit` = swing Z half-angle (rad),
///                   `twist_min`/`twist_max` (rad), `motor` (twist), `secondary_motor` (swing).
///  - SixDof:        `dof_locked_mask` (bits 0..2 trans X,Y,Z; bits 3..5 rot X,Y,Z in A's frame),
///                   `dof_limited_mask` + `dof_min[6]`/`dof_max[6]`, per-axis `dof_motors[6]`
///                   (enabled via `dof_motor_mask` bits 0..5), or legacy fallback `motor` / `secondary_motor`.
///  - Gear:          `omega_b . axis_b = -ratio * (omega_a . axis_a)` (`ratio = teeth_a / teeth_b`).
///  - RackAndPinion: `v_a . axis_a = ratio * (omega_b . axis_b)` (A = rack, B = pinion, `ratio` in m/rad).
///  - Pulley:        `fixed_point_a/b`, `local_pos_a/b`, `len_a + ratio * len_b = max_limit`
///                   (if `max_limit <= 0`, rest length is captured on first setup).
///  - Path:          line (`!path_is_arc`: `path_p0` -> `path_p1`) or arc (`path_is_arc`: center `path_p0`,
///                   start point `path_p1`, normal `local_axis_a`) in A's frame (or world if A is ground).
struct ConstraintDesc {
	ConstraintKind kind = ConstraintKind::Fixed;
	uint32_t body_a = kInvalidIndex;
	uint32_t body_b = kInvalidIndex;
	uint8_t dof_locked_mask = 0x3Fu;
	uint8_t dof_limited_mask = 0u;
	bool enable_limits = false;
	bool path_is_arc = false;

	math::SimdVec3 local_pos_a = math::SimdVec3::zero();
	math::SimdVec3 local_pos_b = math::SimdVec3::zero();
	math::SimdVec3 local_axis_a = math::SimdVec3::unit_x();
	math::SimdVec3 local_axis_b = math::SimdVec3::unit_x();
	math::SimdVec3 local_normal_a = math::SimdVec3::unit_y();
	math::SimdVec3 local_normal_b = math::SimdVec3::unit_y();
	math::SimdQuat ref_rel_rot = math::SimdQuat::identity();

	math::SimdVec3 fixed_point_a = math::SimdVec3::zero();
	math::SimdVec3 fixed_point_b = math::SimdVec3::zero();
	math::SimdVec3 path_p0 = math::SimdVec3::zero();
	math::SimdVec3 path_p1 = math::SimdVec3::unit_x();
	math::SimdVec3 ground_pos = math::SimdVec3::zero();
	math::SimdQuat ground_rot = math::SimdQuat::identity();

	float min_limit = 0.0f;
	float max_limit = 0.0f;
	float twist_min = 0.0f;
	float twist_max = 0.0f;
	float ratio = 1.0f;
	float dof_min[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
	float dof_max[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

	MotorSettings motor{};
	MotorSettings secondary_motor{};
	MotorSettings dof_motors[6]{};
	uint8_t dof_motor_mask = 0u;
	SpringSettings spring{};

	float break_force = 1.0e30f;   // Newtons (JNT-23)
	float break_torque = 1.0e30f;  // N*m (JNT-23)
	float fatigue_threshold_n = 0.0f; // >0 enables cumulative overload integration [0..1]
	float fatigue_decay_rate = 0.25f; // Overload recovery rate (1/s) when below threshold
	float yield_force_n = 0.0f;       // >0 caps linear constraint impulse to yield_force_n * dt
	bool collide_connected = false;
	bool enabled = true;
};

/// Last-step solved impulse magnitude, motor mechanical work, fatigue, yield, and breakage status for a constraint.
struct ConstraintReaction {
	math::SimdVec3 linear_impulse_vec = math::SimdVec3::zero();  // N*s (world frame)
	math::SimdVec3 angular_impulse_vec = math::SimdVec3::zero(); // N*m*s (world frame)
	float linear_impulse = 0.0f;              // N*s
	float angular_impulse = 0.0f;             // N*m*s
	float motor_work_joules = 0.0f;           // Net motor mechanical work accumulated over step (J)
	float positive_motor_work_joules = 0.0f;  // Positive motor input work accumulated over step (J)
	float peak_substep_impulse = 0.0f;        // Peak linear impulse magnitude across substeps (N*s)
	float overload_fraction = 0.0f;           // Cumulative fatigue overload [0..1]; breaks at >= 1.0f
	float yield_work_joules = 0.0f;           // Accumulated plastic/dry-friction yield dissipation (J)
	bool solved = false;                      // True if constraint was active and solved this step
	bool broken = false;
};

/// Six-DOF bit indices for `ConstraintDesc::dof_locked_mask` and `dof_limited_mask`.
inline constexpr uint8_t kDofTransX = 1u << 0u;
inline constexpr uint8_t kDofTransY = 1u << 1u;
inline constexpr uint8_t kDofTransZ = 1u << 2u;
inline constexpr uint8_t kDofRotX = 1u << 3u;
inline constexpr uint8_t kDofRotY = 1u << 4u;
inline constexpr uint8_t kDofRotZ = 1u << 5u;
inline constexpr uint8_t kDofAllLocked = 0x3Fu;

} // namespace boil::rigid

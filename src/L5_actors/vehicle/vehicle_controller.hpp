// Boil Physics Engine — Layer 5 Unified Wheeled / Tracked / Motorcycle Vehicle Controller
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>
#include <boil/units.hpp>

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/space_coord.hpp"
#include "L4_spatial/space_broadphase.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <cstdint>
#include <span>

namespace boil::actors {

enum class VehicleKind : uint8_t {
	Wheeled = 0,
	Tracked = 1,
	Motorcycle = 2,
};

/// Right-handed chassis frame convention:
///   local_right = +X, local_up = +Y, local_forward = +Z.
///   Positive yaw (omega around +Y) turns +Z toward +X (right).
///   Positive steer input (> 0) steers right (+Z toward +X).
struct WheelConfig {
	math::SimdVec3 local_attach = math::SimdVec3::zero();
	math::SimdVec3 suspension_dir = math::SimdVec3(0.0f, -1.0f, 0.0f);
	float min_len = 0.15f;             // Bump-stop engage length (m)
	float max_len = 0.50f;             // Fully extended free suspension length (m)
	float spring_k = 25000.0f;         // Suspension spring stiffness (N/m, GRD-06)
	float damper_c = 3500.0f;          // Linear damper coefficient (N*s/m)
	float bump_stop_k = 120000.0f;     // Compression-only bump stop stiffness (N/m, GRD-07)
	float wheel_radius = 0.40f;        // Rolling radius (m, GRD-01)
	float contact_width = 0.0f;        // Lateral tire patch width (m); <= 1e-4 uses single center ray
	float wheel_inertia = 1.5f;        // Rotational inertia about axle (kg*m^2)
	float max_steer_rad = units::deg_to_rad(30.0f);
	float caster_trail = 0.03f;        // Self-aligning caster trail (m, GRD-16)
	float max_brake_torque = 2500.0f;  // Passive brake capacity (N*m, GRD-08)
	float grip_long = 1.0f;            // Peak longitudinal friction coefficient (GRD-04)
	float grip_lat = 1.1f;             // Peak lateral friction coefficient (GRD-04)
	float long_stiffness = 12.0f;      // Longitudinal slip-ratio stiffness multiplier (GRD-02)
	float lat_stiffness = 8.0f;        // Lateral slip-angle stiffness multiplier (GRD-03)
	int8_t track_side = 0;             // Tracked: -1=left, +1=right, 0=infer from local_attach.x
	bool is_driven = true;
	bool is_steerable = false;
	bool is_handbraked = true;          // Allows rear-only handbrake when front wheels set false
	float steer_scale = 1.0f;          // Allows 4WS/6WS counter-steering (negative) or proportional steer
	bool use_sphere_cast = false;
};

struct WheelState {
	bool grounded = false;
	BodyHandle ground_body = BodyHandle::invalid();
	uint32_t ground_slot = kInvalidIndex;
	matter::SpacePos contact_point = matter::SpacePos::origin();
	math::SimdVec3 contact_normal = math::SimdVec3::unit_y();
	float suspension_len = 0.50f;
	float prev_suspension_len = 0.50f;
	float suspension_force = 0.0f;     // Non-negative normal load F_n (N)
	float steer_angle_rad = 0.0f;
	float omega = 0.0f;                // Axle angular velocity (rad/s)
	float spin_angle_rad = 0.0f;       // Accumulated visual spin angle (rad)
	float long_slip = 0.0f;            // Longitudinal slip ratio (GRD-02)
	float lat_slip_rad = 0.0f;         // Lateral slip angle (rad, GRD-03)
	float force_long = 0.0f;           // Applied longitudinal force (N)
	float force_lat = 0.0f;            // Applied lateral force (N)
	float aligning_torque = 0.0f;      // Self-aligning caster torque (N*m, GRD-16)
};

struct VehicleConfig {
	VehicleKind kind = VehicleKind::Wheeled;
	BodyHandle chassis = BodyHandle::invalid();
	math::SimdVec3 local_right = math::SimdVec3::unit_x();
	math::SimdVec3 local_up = math::SimdVec3::unit_y();
	math::SimdVec3 local_forward = math::SimdVec3::unit_z();
	float max_drive_torque = 2400.0f;  // Total drive torque (N*m) split across driven wheels
	float min_slip_speed = 0.5f;       // Low-speed slip regularization (m/s)
	float lean_max_rad = units::deg_to_rad(35.0f);
	float lean_kp = 6000.0f;           // Motorcycle lean-assist proportional gain (N*m/rad)
	float lean_kd = 900.0f;            // Motorcycle lean-assist derivative gain (N*m*s/rad)
	bool enable_ackermann = true;      // Exact Ackermann steering geometry & r_i/R differential drive ratio
	float fixed_axle_z_ref = 0.0f;     // Explicit non-steering axle z coordinate (m) when auto_fixed_axle is false
	bool auto_fixed_axle = true;       // Infer fixed axle z from average z of non-steerable wheels
	bool enable_abs = false;           // ABS slip-release service brake modulation
	float abs_slip_threshold = 0.22f;  // Target peak braking slip ratio for ABS modulation
	float bekker_compaction_resistance = 0.0f; // Dimensionless Bekker soil compaction rolling resistance coeff
	spatial::QueryFilter query_filter{kAllLayersMask, BodyHandle::invalid(), true, true, true, false};
};

struct VehicleInput {
	float throttle = 0.0f;             // [-1, 1]
	float brake = 0.0f;                // [0, 1]
	float steer = 0.0f;                // [-1, 1], positive steers right (+Z -> +X)
	float handbrake = 0.0f;            // [0, 1]
	float left_track_throttle = 0.0f;  // Used if use_independent_tracks == true
	float right_track_throttle = 0.0f; // Used if use_independent_tracks == true
	bool use_independent_tracks = false;
};

/// Unified wheeled, tracked (differential skid-steer), and motorcycle (lean-assist) vehicle controller.
/// Applies suspension, bump-stop, friction-ellipse tire traction, and self-aligning caster torques
/// directly onto its chassis body in BodyStore.
class BOIL_EXPORT VehicleController {
public:
	VehicleController() noexcept = default;

	[[nodiscard]] ErrorCode configure(
		const VehicleConfig &config,
		std::span<const WheelConfig> wheels) noexcept;

	void set_input(const VehicleInput &input) noexcept { m_input = input; }
	[[nodiscard]] const VehicleInput &input() const noexcept { return m_input; }
	[[nodiscard]] const VehicleConfig &config() const noexcept { return m_config; }
	[[nodiscard]] BodyHandle chassis() const noexcept { return m_config.chassis; }
	[[nodiscard]] VehicleKind kind() const noexcept { return m_config.kind; }
	[[nodiscard]] std::span<const WheelConfig> wheel_configs() const noexcept { return m_wheel_configs.span(); }
	[[nodiscard]] std::span<const WheelState> wheel_states() const noexcept { return m_wheel_states.span(); }
	[[nodiscard]] std::span<WheelState> wheel_states_mut() noexcept { return m_wheel_states.span(); }
	[[nodiscard]] uint32_t wheel_count() const noexcept { return static_cast<uint32_t>(m_wheel_configs.size()); }
	[[nodiscard]] float current_lean_angle_rad() const noexcept { return m_lean_angle_rad; }
	void set_lean_angle_rad(float rad) noexcept { m_lean_angle_rad = rad; }

	/// Advances ground queries, suspension, tire friction-ellipse forces, wheel spin, and lean assist.
	void update(
		double dt,
		matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		const spatial::SpaceBroadphase &broadphase) noexcept;

	// Pure physics laws exposed for exact unit verification (GRD-01, GRD-04, GRD-06, GRD-07, GRD-08)
	[[nodiscard]] static constexpr double rolling_linear_speed(double omega_rad_s, double wheel_radius_m) noexcept {
		return omega_rad_s * wheel_radius_m;
	}

	[[nodiscard]] static constexpr double static_suspension_sag(double load_n, double spring_k_n_per_m) noexcept {
		return (spring_k_n_per_m > 0.0) ? (load_n / spring_k_n_per_m) : 0.0;
	}

	/// Computes non-negative normal load from spring + damper + compression-only bump stop (GRD-06, GRD-07).
	/// `compression_rate = -d(len)/dt` (positive while compressing).
	[[nodiscard]] static double compute_suspension_force(
		double current_len,
		double compression_rate,
		const WheelConfig &cfg) noexcept;

	/// Clamps `(io_fx, io_fy)` to the friction ellipse `(fx/max_fx)^2 + (fy/max_fy)^2 <= 1` (GRD-04).
	static void clamp_friction_ellipse(
		double &io_fx,
		double &io_fy,
		double max_fx,
		double max_fy) noexcept;

	/// Applies passive brake torque without ever reversing wheel angular velocity sign (GRD-08).
	[[nodiscard]] static double apply_passive_brake(
		double omega_rad_s,
		double wheel_inertia,
		double brake_torque,
		double dt) noexcept;

private:
	VehicleConfig m_config{};
	VehicleInput m_input{};
	core::AlignedBuffer<WheelConfig> m_wheel_configs;
	core::AlignedBuffer<WheelState> m_wheel_states;
	float m_lean_angle_rad = 0.0f;
};

} // namespace boil::actors

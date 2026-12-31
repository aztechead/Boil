// Boil Physics Engine — Layer 5 Unified Wheeled / Tracked / Motorcycle Vehicle Controller
// SPDX-License-Identifier: MIT

#include "L5_actors/vehicle/vehicle_controller.hpp"

#include "L2_geometry/primitives.hpp"
#include "L4_spatial/query_engine.hpp"

#include <algorithm>
#include <cmath>

namespace boil::actors {
namespace {

using geom::ConvexPrimitive;
using math::DQuat;
using math::SimdDVec3;
using math::SimdVec3;
using matter::BodyStore;
using matter::MotionType;
using matter::SpacePos;
using spatial::CcdHit;
using spatial::QueryEngine;
using spatial::SpaceBounds;
using spatial::SpaceBroadphase;
using spatial::SpaceRay;
using spatial::SpaceRayHit;

constexpr uint32_t kInlineCandidateCap = 128u;
constexpr double kEps = 1.0e-9;

struct CandidateScratch {
	uint32_t inline_slots[kInlineCandidateCap]{};
	uint32_t inline_count = 0u;
	bool overflowed = false;
	core::AlignedBuffer<uint32_t> heap_slots;

	void gather(
		const SpaceBounds &bounds,
		const spatial::QueryFilter &filter,
		const SpaceBroadphase &broadphase) noexcept {
		inline_count = 0u;
		overflowed = false;
		heap_slots.clear();
		broadphase.query_aabb(bounds, filter, [&](uint32_t slot) noexcept {
			if (!overflowed && inline_count < kInlineCandidateCap) {
				inline_slots[inline_count++] = slot;
				return;
			}
			if (!overflowed) {
				overflowed = true;
				(void)heap_slots.try_reserve(kInlineCandidateCap * 2u);
				for (uint32_t i = 0u; i < inline_count; ++i) {
					(void)heap_slots.try_push_back(inline_slots[i]);
				}
			}
			(void)heap_slots.try_push_back(slot);
		});
		if (overflowed) {
			std::sort(heap_slots.begin(), heap_slots.end());
		} else {
			std::sort(inline_slots, inline_slots + inline_count);
		}
	}

	[[nodiscard]] std::span<const uint32_t> span() const noexcept {
		return overflowed
			? std::span<const uint32_t>(heap_slots.data(), heap_slots.size())
			: std::span<const uint32_t>(inline_slots, inline_count);
	}
};

struct WheelGroundHit {
	bool hit = false;
	BodyHandle body = BodyHandle::invalid();
	uint32_t slot = kInvalidIndex;
	SpacePos point = SpacePos::origin();
	SimdDVec3 normal = SimdDVec3::unit_y();
	double susp_len = 0.0;
};

[[nodiscard]] WheelGroundHit query_wheel_ground(
	const WheelConfig &wc,
	const SpacePos &attach_world,
	const SimdDVec3 &susp_dir_world,
	const spatial::QueryFilter &filter,
	const BodyStore &bodies,
	const geom::ShapeStore &shapes,
	const SpaceBroadphase &broadphase,
	CandidateScratch &scratch) noexcept {
	WheelGroundHit out{};
	const double max_len = static_cast<double>(wc.max_len);
	const double radius = static_cast<double>(wc.wheel_radius);

	if (wc.use_sphere_cast) {
		const SimdDVec3 disp = susp_dir_world * max_len;
		SpaceBounds bounds = SpaceBounds::from_center_extents(attach_world, SimdDVec3::splat(radius));
		bounds.expand_to_include(SpaceBounds::from_center_extents(attach_world.translated(disp), SimdDVec3::splat(radius)));
		bounds.pad(0.05);
		scratch.gather(bounds, filter, broadphase);
		const std::span<const uint32_t> cands = scratch.span();
		if (cands.empty()) {
			return out;
		}
		const ConvexPrimitive sphere = ConvexPrimitive::make_sphere(wc.wheel_radius);
		const CcdHit hit = QueryEngine::shape_cast_closest(
			sphere, attach_world, DQuat::identity(), disp, filter, bodies, shapes, cands);
		if (!hit.hit) {
			return out;
		}
		out.hit = true;
		out.slot = hit.slot_b;
		out.body = (hit.slot_b < bodies.size()) ? bodies.handle_at_slot(hit.slot_b) : BodyHandle::invalid();
		out.point = hit.contact_point;
		out.normal = (-SimdDVec3::from_vec3f(hit.normal)).normalized_or(SimdDVec3::unit_y());
		out.susp_len = std::clamp(static_cast<double>(hit.toi) * max_len, 0.0, max_len);
		return out;
	}

	const double ray_len = max_len + radius;
	const SimdDVec3 end_pt = susp_dir_world * ray_len;
	SpaceBounds bounds = SpaceBounds::from_center_extents(attach_world, SimdDVec3::splat(0.05));
	bounds.expand_to_include(SpaceBounds::from_center_extents(attach_world.translated(end_pt), SimdDVec3::splat(0.05)));
	bounds.pad(0.05);
	scratch.gather(bounds, filter, broadphase);
	const std::span<const uint32_t> cands = scratch.span();
	if (cands.empty()) {
		return out;
	}
	const SpaceRay ray{attach_world, susp_dir_world, ray_len};
	const SpaceRayHit hit = QueryEngine::ray_cast_closest(ray, filter, bodies, shapes, cands);
	if (!hit.hit) {
		return out;
	}
	out.hit = true;
	out.slot = hit.body_slot;
	out.body = hit.body;
	out.point = hit.point;
	out.normal = SimdDVec3::from_vec3f(hit.normal).normalized_or(SimdDVec3::unit_y());
	out.susp_len = std::clamp(hit.t - radius, 0.0, max_len);
	return out;
}

[[nodiscard]] int8_t resolve_track_side(const WheelConfig &wc) noexcept {
	if (wc.track_side != 0) {
		return (wc.track_side < 0) ? int8_t{-1} : int8_t{1};
	}
	return (wc.local_attach.x() < 0.0f) ? int8_t{-1} : int8_t{1};
}

} // namespace

ErrorCode VehicleController::configure(
	const VehicleConfig &config,
	std::span<const WheelConfig> wheels) noexcept {
	if (wheels.empty()) {
		return ErrorCode::InvalidArgument;
	}
	for (const WheelConfig &wc : wheels) {
		if (wc.wheel_radius <= 0.0f || wc.wheel_inertia <= 0.0f || wc.max_len <= 0.0f ||
		    wc.min_len < 0.0f || wc.min_len > wc.max_len) {
			return ErrorCode::InvalidArgument;
		}
	}

	m_wheel_configs.clear();
	m_wheel_states.clear();
	if (const ErrorCode e = m_wheel_configs.try_reserve(wheels.size()); e != ErrorCode::Ok) return e;
	if (const ErrorCode e = m_wheel_states.try_reserve(wheels.size()); e != ErrorCode::Ok) return e;

	m_config = config;
	m_config.local_up = config.local_up.normalized_or(SimdVec3::unit_y());
	m_config.local_forward = config.local_forward.normalized_or(SimdVec3::unit_z());
	m_config.local_right = config.local_right.normalized_or(SimdVec3::unit_x());
	m_lean_angle_rad = 0.0f;

	for (const WheelConfig &wc : wheels) {
		WheelConfig copy = wc;
		copy.suspension_dir = wc.suspension_dir.normalized_or(-m_config.local_up);
		(void)m_wheel_configs.try_push_back(copy);

		WheelState st{};
		st.suspension_len = copy.max_len;
		st.prev_suspension_len = copy.max_len;
		st.contact_normal = m_config.local_up;
		(void)m_wheel_states.try_push_back(st);
	}
	return ErrorCode::Ok;
}

double VehicleController::compute_suspension_force(
	double current_len,
	double compression_rate,
	const WheelConfig &cfg) noexcept {
	const double max_len = static_cast<double>(cfg.max_len);
	const double min_len = static_cast<double>(cfg.min_len);
	const double compression = std::max(0.0, max_len - current_len);
	if (current_len >= max_len && compression_rate <= 0.0) {
		return 0.0;
	}
	const double f_spring = static_cast<double>(cfg.spring_k) * compression;
	const double f_damper = static_cast<double>(cfg.damper_c) * compression_rate;
	// Bump stop is strictly compression-only: zero force when current_len >= min_len (GRD-07).
	const double bump_comp = std::max(0.0, min_len - current_len);
	const double f_bump = static_cast<double>(cfg.bump_stop_k) * bump_comp;
	// Suspension never pulls chassis down on extension (GRD-07).
	return std::max(0.0, f_spring + f_damper + f_bump);
}

void VehicleController::clamp_friction_ellipse(
	double &io_fx,
	double &io_fy,
	double max_fx,
	double max_fy) noexcept {
	if (max_fx <= kEps) {
		io_fx = 0.0;
	}
	if (max_fy <= kEps) {
		io_fy = 0.0;
	}
	if (max_fx <= kEps && max_fy <= kEps) {
		return;
	}
	const double nx = (max_fx > kEps) ? (io_fx / max_fx) : 0.0;
	const double ny = (max_fy > kEps) ? (io_fy / max_fy) : 0.0;
	const double norm_sq = nx * nx + ny * ny;
	if (norm_sq > 1.0) {
		const double inv_norm = 1.0 / std::sqrt(norm_sq);
		io_fx *= inv_norm;
		io_fy *= inv_norm;
	}
}

double VehicleController::apply_passive_brake(
	double omega_rad_s,
	double wheel_inertia,
	double brake_torque,
	double dt) noexcept {
	if (brake_torque <= 0.0 || wheel_inertia <= 0.0 || dt <= 0.0) {
		return omega_rad_s;
	}
	const double max_delta_omega = (brake_torque / wheel_inertia) * dt;
	if (std::abs(omega_rad_s) <= max_delta_omega) {
		return 0.0;
	}
	return omega_rad_s - std::copysign(max_delta_omega, omega_rad_s);
}

void VehicleController::update(
	double dt,
	BodyStore &bodies,
	const geom::ShapeStore &shapes,
	const SpaceBroadphase &broadphase) noexcept {
	if (dt <= 0.0 || !bodies.is_alive(m_config.chassis) || m_wheel_configs.empty()) {
		return;
	}
	const uint32_t cslot = bodies.slot_of(m_config.chassis);
	if (bodies.motion_types()[cslot] != static_cast<uint8_t>(MotionType::Dynamic)) {
		return;
	}

	const SpacePos chassis_pos = bodies.positions()[cslot];
	const DQuat chassis_rot = bodies.rotations()[cslot];
	const SimdDVec3 chassis_vel = bodies.linear_velocities()[cslot];
	const SimdDVec3 chassis_omega = bodies.angular_velocities()[cslot];

	const SimdDVec3 up_local = SimdDVec3::from_vec3f(m_config.local_up);
	const SimdDVec3 fwd_local = SimdDVec3::from_vec3f(m_config.local_forward);
	const SimdDVec3 right_local = SimdDVec3::from_vec3f(m_config.local_right);
	const SimdDVec3 chassis_up_w = chassis_rot.rotate(up_local);
	const SimdDVec3 chassis_fwd_w = chassis_rot.rotate(fwd_local);

	spatial::QueryFilter filter = m_config.query_filter;
	filter.ignore_body = m_config.chassis;

	const double throttle = std::clamp(static_cast<double>(m_input.throttle), -1.0, 1.0);
	const double brake_in = std::clamp(static_cast<double>(m_input.brake), 0.0, 1.0);
	const double handbrake_in = std::clamp(static_cast<double>(m_input.handbrake), 0.0, 1.0);
	const double steer_in = std::clamp(static_cast<double>(m_input.steer), -1.0, 1.0);
	const double brake_cmd = std::clamp(std::max(brake_in, handbrake_in), 0.0, 1.0);

	// Count driven wheels for torque distribution.
	uint32_t driven_total = 0u;
	uint32_t driven_left = 0u;
	uint32_t driven_right = 0u;
	for (const WheelConfig &wc : m_wheel_configs) {
		if (!wc.is_driven) {
			continue;
		}
		++driven_total;
		if (resolve_track_side(wc) < 0) {
			++driven_left;
		} else {
			++driven_right;
		}
	}

	const double left_cmd = m_input.use_independent_tracks
		? std::clamp(static_cast<double>(m_input.left_track_throttle), -1.0, 1.0)
		: std::clamp(throttle + steer_in, -1.0, 1.0);
	const double right_cmd = m_input.use_independent_tracks
		? std::clamp(static_cast<double>(m_input.right_track_throttle), -1.0, 1.0)
		: std::clamp(throttle - steer_in, -1.0, 1.0);

	CandidateScratch scratch{};
	uint32_t grounded_count = 0u;
	const double min_slip_v = std::max(0.05, static_cast<double>(m_config.min_slip_speed));

	for (uint32_t i = 0u; i < m_wheel_configs.size(); ++i) {
		const WheelConfig &wc = m_wheel_configs[i];
		WheelState &ws = m_wheel_states[i];

		const bool was_grounded = ws.grounded;
		const double prev_len = static_cast<double>(ws.suspension_len);
		const double steer_rad = (m_config.kind != VehicleKind::Tracked && wc.is_steerable)
			? (steer_in * static_cast<double>(wc.max_steer_rad))
			: 0.0;
		ws.steer_angle_rad = static_cast<float>(steer_rad);

		// Compute per-wheel drive & brake torques.
		double drive_torque = 0.0;
		if (wc.is_driven) {
			if (m_config.kind == VehicleKind::Tracked) {
				const int8_t side = resolve_track_side(wc);
				const uint32_t side_count = (side < 0) ? std::max(1u, driven_left) : std::max(1u, driven_right);
				const double side_cmd = (side < 0) ? left_cmd : right_cmd;
				drive_torque = side_cmd * (static_cast<double>(m_config.max_drive_torque) * 0.5) / static_cast<double>(side_count);
			} else if (driven_total > 0u) {
				drive_torque = throttle * static_cast<double>(m_config.max_drive_torque) / static_cast<double>(driven_total);
			}
		}
		const double brake_torque = brake_cmd * static_cast<double>(wc.max_brake_torque);

		const SpacePos attach_world = chassis_pos.translated(chassis_rot.rotate(SimdDVec3::from_vec3f(wc.local_attach)));
		const SimdDVec3 susp_dir_w = chassis_rot.rotate(SimdDVec3::from_vec3f(wc.suspension_dir)).normalized_or(-chassis_up_w);
		const WheelGroundHit hit = query_wheel_ground(
			wc, attach_world, susp_dir_w, filter, bodies, shapes, broadphase, scratch);

		const double wheel_r = static_cast<double>(wc.wheel_radius);
		const double wheel_I = static_cast<double>(wc.wheel_inertia);

		if (!hit.hit) {
			ws.grounded = false;
			ws.ground_body = BodyHandle::invalid();
			ws.ground_slot = kInvalidIndex;
			ws.prev_suspension_len = ws.suspension_len;
			ws.suspension_len = wc.max_len;
			ws.suspension_force = 0.0f;
			ws.long_slip = 0.0f;
			ws.lat_slip_rad = 0.0f;
			ws.force_long = 0.0f;
			ws.force_lat = 0.0f;
			ws.aligning_torque = 0.0f;

			double next_omega = static_cast<double>(ws.omega) + (drive_torque / wheel_I) * dt;
			next_omega = apply_passive_brake(next_omega, wheel_I, brake_torque, dt);
			ws.omega = static_cast<float>(next_omega);
			ws.spin_angle_rad = static_cast<float>(std::fmod(static_cast<double>(ws.spin_angle_rad) + next_omega * dt, units::kTwoPi));
			continue;
		}

		++grounded_count;
		ws.grounded = true;
		ws.ground_body = hit.body;
		ws.ground_slot = hit.slot;
		ws.contact_point = hit.point;
		ws.contact_normal = hit.normal.to_vec3f();
		ws.prev_suspension_len = static_cast<float>(prev_len);
		ws.suspension_len = static_cast<float>(hit.susp_len);

		// Avoid artificial damper impulse on the first frame touching down from air.
		const double comp_rate = was_grounded ? ((prev_len - hit.susp_len) / dt) : 0.0;
		const double f_normal = compute_suspension_force(hit.susp_len, comp_rate, wc);
		ws.suspension_force = static_cast<float>(f_normal);

		// Contact tangent frame (right-handed: normal x tire_fwd = tire_right).
		const DQuat steer_q = DQuat::from_axis_angle(up_local, steer_rad);
		const SimdDVec3 wheel_fwd_w = chassis_rot.rotate(steer_q.rotate(fwd_local));
		const SimdDVec3 tire_fwd = (wheel_fwd_w - hit.normal * SimdDVec3::dot(wheel_fwd_w, hit.normal)).normalized_or(chassis_fwd_w);
		const SimdDVec3 tire_right = SimdDVec3::cross(hit.normal, tire_fwd).normalized_or(chassis_rot.rotate(steer_q.rotate(right_local)));

		const SimdDVec3 r_chassis = hit.point - chassis_pos;
		SimdDVec3 v_ground = SimdDVec3::zero();
		if (hit.slot < bodies.size() && bodies.motion_types()[hit.slot] != static_cast<uint8_t>(MotionType::Static)) {
			const SimdDVec3 rg = hit.point - bodies.positions()[hit.slot];
			v_ground = bodies.linear_velocities()[hit.slot] + SimdDVec3::cross(bodies.angular_velocities()[hit.slot], rg);
		}
		const SimdDVec3 v_rel = (chassis_vel + SimdDVec3::cross(chassis_omega, r_chassis)) - v_ground;
		const double v_long = SimdDVec3::dot(v_rel, tire_fwd);
		const double v_lat = SimdDVec3::dot(v_rel, tire_right);

		const double omega_0 = static_cast<double>(ws.omega);
		const double v_ref = std::max({std::abs(v_long), std::abs(rolling_linear_speed(omega_0, wheel_r)), min_slip_v});

		// Semi-implicit longitudinal wheel/tire coupling prevents oscillation at high tire stiffness.
		const double k_long = static_cast<double>(wc.long_stiffness) * f_normal / v_ref;
		const double dt_over_I = dt / wheel_I;
		const double omega_eq = (omega_0 + dt_over_I * (drive_torque + wheel_r * k_long * v_long)) /
		                        (1.0 + dt_over_I * wheel_r * wheel_r * k_long);
		double f_long = k_long * (rolling_linear_speed(omega_eq, wheel_r) - v_long);

		// Lateral slip angle force opposing lateral patch velocity (GRD-03).
		const double slip_angle = std::atan2(v_lat, std::max(std::abs(v_long), min_slip_v));
		double f_lat = -static_cast<double>(wc.lat_stiffness) * f_normal * slip_angle;

		// Combined friction ellipse clamp (GRD-04).
		const double max_fx = static_cast<double>(wc.grip_long) * f_normal;
		const double max_fy = static_cast<double>(wc.grip_lat) * f_normal;
		clamp_friction_ellipse(f_long, f_lat, max_fx, max_fy);

		ws.long_slip = static_cast<float>(std::clamp((rolling_linear_speed(omega_eq, wheel_r) - v_long) / v_ref, -2.0, 2.0));
		ws.lat_slip_rad = static_cast<float>(slip_angle);
		ws.force_long = static_cast<float>(f_long);
		ws.force_lat = static_cast<float>(f_lat);
		// Caster trail self-aligning torque (GRD-16).
		ws.aligning_torque = static_cast<float>(-f_lat * static_cast<double>(wc.caster_trail));

		// Apply ground reaction force and torque onto chassis body.
		const SimdDVec3 total_force = hit.normal * f_normal + tire_fwd * f_long + tire_right * f_lat;
		(void)bodies.apply_force(m_config.chassis, total_force, true);
		(void)bodies.apply_torque(m_config.chassis, SimdDVec3::cross(r_chassis, total_force), true);

		// Advance wheel spin using clamped ground reaction torque and passive braking (GRD-08).
		double omega_next = omega_0 + dt_over_I * (drive_torque - wheel_r * f_long);
		omega_next = apply_passive_brake(omega_next, wheel_I, brake_torque, dt);
		ws.omega = static_cast<float>(omega_next);
		ws.spin_angle_rad = static_cast<float>(std::fmod(static_cast<double>(ws.spin_angle_rad) + omega_next * dt, units::kTwoPi));
	}

	// Motorcycle lean-stability assist torque around chassis forward axis.
	if (m_config.kind == VehicleKind::Motorcycle) {
		const double v_fwd = SimdDVec3::dot(chassis_vel, chassis_fwd_w);
		const double yaw_rate = SimdDVec3::dot(chassis_omega, chassis_up_w);
		const double lean_ref = (grounded_count > 0u)
			? std::clamp(std::atan2(v_fwd * yaw_rate, units::kGravityEarth),
			             -static_cast<double>(m_config.lean_max_rad),
			             static_cast<double>(m_config.lean_max_rad))
			: 0.0;
		const SimdDVec3 desired_up = DQuat::from_axis_angle(chassis_fwd_w, lean_ref).rotate(up_local);
		const double roll_err = SimdDVec3::dot(SimdDVec3::cross(chassis_up_w, desired_up), chassis_fwd_w);
		const double roll_rate = SimdDVec3::dot(chassis_omega, chassis_fwd_w);
		const double lean_torque = roll_err * static_cast<double>(m_config.lean_kp) -
		                           roll_rate * static_cast<double>(m_config.lean_kd);
		(void)bodies.apply_torque(m_config.chassis, chassis_fwd_w * lean_torque, true);
		m_lean_angle_rad = static_cast<float>(lean_ref);
	}
}

} // namespace boil::actors

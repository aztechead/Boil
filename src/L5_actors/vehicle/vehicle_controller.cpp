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
constexpr uint32_t kInlineWheelHitCap = 16u;
constexpr double kEps = 1.0e-9;
constexpr double kMaxSuspCompRate = 10.0; // Caps finite-diff damper spikes across discrete curbs/steps

[[nodiscard]] double sanitize_clamped(float val, double lo, double hi) noexcept {
	return std::isfinite(val) ? std::clamp(static_cast<double>(val), lo, hi) : 0.0;
}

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
	const SimdDVec3 &wheel_right_world,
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
	const bool multi_patch = (wc.contact_width > 1.0e-4f);
	const double half_w = 0.5 * static_cast<double>(wc.contact_width);
	const SimdDVec3 right_dir = wheel_right_world.normalized_or(SimdDVec3::unit_x());

	SpaceBounds bounds = SpaceBounds::from_center_extents(attach_world, SimdDVec3::splat(0.05));
	bounds.expand_to_include(SpaceBounds::from_center_extents(attach_world.translated(end_pt), SimdDVec3::splat(0.05)));
	if (multi_patch) {
		const SimdDVec3 left_off = -right_dir * half_w;
		const SimdDVec3 right_off = right_dir * half_w;
		bounds.expand_to_include(SpaceBounds::from_center_extents(attach_world.translated(left_off), SimdDVec3::splat(0.05)));
		bounds.expand_to_include(SpaceBounds::from_center_extents(attach_world.translated(right_off), SimdDVec3::splat(0.05)));
		bounds.expand_to_include(SpaceBounds::from_center_extents(attach_world.translated(end_pt + left_off), SimdDVec3::splat(0.05)));
		bounds.expand_to_include(SpaceBounds::from_center_extents(attach_world.translated(end_pt + right_off), SimdDVec3::splat(0.05)));
	}
	bounds.pad(0.05);
	scratch.gather(bounds, filter, broadphase);
	const std::span<const uint32_t> cands = scratch.span();
	if (cands.empty()) {
		return out;
	}

	if (!multi_patch) {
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

	// Cast 3 lateral patch rays across tire width; order center first so flat-ground ties stay centered.
	constexpr double kPatchNormalBlendHeight = 0.05;
	const double offsets[3] = {0.0, -half_w, half_w};
	SpaceRayHit hits[3]{};
	int best_idx = -1;
	for (int p = 0; p < 3; ++p) {
		const SpaceRay ray{attach_world.translated(right_dir * offsets[p]), susp_dir_world, ray_len};
		hits[p] = QueryEngine::ray_cast_closest(ray, filter, bodies, shapes, cands);
		if (hits[p].hit && (best_idx < 0 || hits[p].t < hits[best_idx].t)) {
			best_idx = p;
		}
	}
	if (best_idx < 0) {
		return out;
	}

	// Blend normals across all valid patch hits within 0.05 m of the shallowest hit.
	const double best_t = hits[best_idx].t;
	const SimdDVec3 best_normal = SimdDVec3::from_vec3f(hits[best_idx].normal).normalized_or(SimdDVec3::unit_y());
	SimdDVec3 blended_normal = SimdDVec3::zero();
	for (int p = 0; p < 3; ++p) {
		if (hits[p].hit && (hits[p].t - best_t) <= kPatchNormalBlendHeight) {
			blended_normal += SimdDVec3::from_vec3f(hits[p].normal).normalized_or(SimdDVec3::unit_y());
		}
	}
	out.hit = true;
	out.slot = hits[best_idx].body_slot;
	out.body = hits[best_idx].body;
	out.point = hits[best_idx].point;
	out.normal = blended_normal.normalized_or(best_normal);
	out.susp_len = std::clamp(best_t - radius, 0.0, max_len);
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
	if (wheels.empty() ||
	    !config.local_right.is_finite() || !config.local_up.is_finite() || !config.local_forward.is_finite() ||
	    !std::isfinite(config.max_drive_torque) || config.max_drive_torque < 0.0f ||
	    !std::isfinite(config.min_slip_speed) || config.min_slip_speed <= 0.0f ||
	    !std::isfinite(config.lean_max_rad) || config.lean_max_rad < 0.0f ||
	    !std::isfinite(config.lean_kp) || config.lean_kp < 0.0f ||
	    !std::isfinite(config.lean_kd) || config.lean_kd < 0.0f ||
	    !std::isfinite(config.fixed_axle_z_ref) ||
	    !std::isfinite(config.abs_slip_threshold) || config.abs_slip_threshold < 0.0f ||
	    !std::isfinite(config.bekker_compaction_resistance) || config.bekker_compaction_resistance < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	for (const WheelConfig &wc : wheels) {
		if (!wc.local_attach.is_finite() || !wc.suspension_dir.is_finite() ||
		    !std::isfinite(wc.min_len) || wc.min_len < 0.0f ||
		    !std::isfinite(wc.max_len) || wc.max_len <= 0.0f || wc.min_len > wc.max_len ||
		    !std::isfinite(wc.spring_k) || wc.spring_k < 0.0f ||
		    !std::isfinite(wc.damper_c) || wc.damper_c < 0.0f ||
		    !std::isfinite(wc.bump_stop_k) || wc.bump_stop_k < 0.0f ||
		    !std::isfinite(wc.wheel_radius) || wc.wheel_radius <= 0.0f ||
		    !std::isfinite(wc.contact_width) || wc.contact_width < 0.0f ||
		    !std::isfinite(wc.wheel_inertia) || wc.wheel_inertia <= 0.0f ||
		    !std::isfinite(wc.max_steer_rad) || wc.max_steer_rad < 0.0f ||
		    !std::isfinite(wc.caster_trail) ||
		    !std::isfinite(wc.max_brake_torque) || wc.max_brake_torque < 0.0f ||
		    !std::isfinite(wc.grip_long) || wc.grip_long < 0.0f ||
		    !std::isfinite(wc.grip_lat) || wc.grip_lat < 0.0f ||
		    !std::isfinite(wc.long_stiffness) || wc.long_stiffness < 0.0f ||
		    !std::isfinite(wc.lat_stiffness) || wc.lat_stiffness < 0.0f ||
		    !std::isfinite(wc.steer_scale)) {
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
	const double clamped_rate = std::clamp(compression_rate, -kMaxSuspCompRate, kMaxSuspCompRate);
	const double f_spring = static_cast<double>(cfg.spring_k) * compression;
	const double f_damper = static_cast<double>(cfg.damper_c) * clamped_rate;
	// Bump stop is strictly compression-only with extra compression damping on bottom-out (GRD-07).
	const double bump_comp = std::max(0.0, min_len - current_len);
	const double f_bump_damp = (bump_comp > 0.0 && clamped_rate > 0.0)
		? (2.0 * static_cast<double>(cfg.damper_c) * clamped_rate)
		: 0.0;
	const double f_bump = static_cast<double>(cfg.bump_stop_k) * bump_comp + f_bump_damp;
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
	const double inv_mass = static_cast<double>(bodies.inv_masses()[cslot]);
	if (bodies.motion_types()[cslot] != static_cast<uint8_t>(MotionType::Dynamic) || inv_mass <= 0.0) {
		return;
	}

	const SpacePos chassis_pos = bodies.positions()[cslot];
	const DQuat chassis_rot = bodies.rotations()[cslot];
	const SimdDVec3 chassis_vel = bodies.linear_velocities()[cslot];
	const SimdDVec3 chassis_omega = bodies.angular_velocities()[cslot];
	const SimdDVec3 inv_inertia = SimdDVec3::from_vec3f(bodies.inv_inertia_diags()[cslot]);

	const SimdDVec3 up_local = SimdDVec3::from_vec3f(m_config.local_up);
	const SimdDVec3 fwd_local = SimdDVec3::from_vec3f(m_config.local_forward);
	const SimdDVec3 right_local = SimdDVec3::from_vec3f(m_config.local_right);
	const SimdDVec3 chassis_up_w = chassis_rot.rotate(up_local);
	const SimdDVec3 chassis_fwd_w = chassis_rot.rotate(fwd_local);
	const SimdDVec3 chassis_right_w = chassis_rot.rotate(right_local);
	const SimdDVec3 world_up = SimdDVec3::unit_y();

	spatial::QueryFilter filter = m_config.query_filter;
	filter.ignore_body = m_config.chassis;

	const double throttle = sanitize_clamped(m_input.throttle, -1.0, 1.0);
	const double brake_in = sanitize_clamped(m_input.brake, 0.0, 1.0);
	const double handbrake_in = sanitize_clamped(m_input.handbrake, 0.0, 1.0);
	const double steer_in = sanitize_clamped(m_input.steer, -1.0, 1.0);
	const double abs_thresh = std::clamp(static_cast<double>(m_config.abs_slip_threshold), 0.05, 0.95);
	const double bekker_crr = static_cast<double>(m_config.bekker_compaction_resistance);

	// Count driven wheels for torque distribution.
	uint32_t driven_total = 0u;
	uint32_t driven_left = 0u;
	uint32_t driven_right = 0u;
	uint32_t prev_grounded = 0u;
	for (uint32_t i = 0u; i < m_wheel_configs.size(); ++i) {
		const WheelConfig &wc = m_wheel_configs[i];
		if (m_wheel_states[i].grounded) ++prev_grounded;
		if (!wc.is_driven) continue;
		++driven_total;
		if (resolve_track_side(wc) < 0) ++driven_left;
		else ++driven_right;
	}

	const double left_cmd = m_input.use_independent_tracks
		? sanitize_clamped(m_input.left_track_throttle, -1.0, 1.0)
		: std::clamp(throttle + steer_in, -1.0, 1.0);
	const double right_cmd = m_input.use_independent_tracks
		? sanitize_clamped(m_input.right_track_throttle, -1.0, 1.0)
		: std::clamp(throttle - steer_in, -1.0, 1.0);

	auto compute_inv_eff_mass = [&](const SimdDVec3 &r_w, const SimdDVec3 &dir_w) noexcept -> double {
		const SimdDVec3 rxn_local = chassis_rot.inv_rotate(SimdDVec3::cross(r_w, dir_w));
		return inv_mass +
			rxn_local.x() * rxn_local.x() * inv_inertia.x() +
			rxn_local.y() * rxn_local.y() * inv_inertia.y() +
			rxn_local.z() * rxn_local.z() * inv_inertia.z();
	};

	const uint32_t num_wheels = static_cast<uint32_t>(m_wheel_configs.size());
	WheelGroundHit inline_hits[kInlineWheelHitCap]{};
	const bool use_hit_cache = (num_wheels <= kInlineWheelHitCap);
	CandidateScratch scratch{};

	// Exact Ackermann steering geometry about ICR (x_icr = |L|/tan(delta_center), z_icr = fixed axle z)
	// guaranteeing cot(delta_outer) - cot(delta_inner) == track_width / wheelbase and r_i / R drive ratio.
	bool ackermann_active = false;
	double z_icr = static_cast<double>(m_config.fixed_axle_z_ref);
	double x_icr = 0.0;
	double drive_ratio_norm = 1.0;
	if (m_config.kind != VehicleKind::Tracked && m_config.enable_ackermann && std::abs(steer_in) > 1.0e-6) {
		if (m_config.auto_fixed_axle) {
			double fixed_z_sum = 0.0;
			uint32_t fixed_count = 0u;
			for (uint32_t i = 0u; i < num_wheels; ++i) {
				const WheelConfig &wc = m_wheel_configs[i];
				if (!wc.is_steerable || std::abs(wc.steer_scale) <= 1.0e-6f) {
					fixed_z_sum += SimdDVec3::dot(SimdDVec3::from_vec3f(wc.local_attach), fwd_local);
					++fixed_count;
				}
			}
			if (fixed_count > 0u) {
				z_icr = fixed_z_sum / static_cast<double>(fixed_count);
			}
		}

		double best_abs_l = 0.0;
		bool found_pos_scale = false;
		double ref_max_steer = 0.0;
		for (uint32_t i = 0u; i < num_wheels; ++i) {
			const WheelConfig &wc = m_wheel_configs[i];
			if (!wc.is_steerable || wc.max_steer_rad <= 1.0e-6f || std::abs(wc.steer_scale) <= 1.0e-6f) continue;
			const double dz = SimdDVec3::dot(SimdDVec3::from_vec3f(wc.local_attach), fwd_local) - z_icr;
			const bool pos_scale = (wc.steer_scale > 0.0f);
			if ((pos_scale && !found_pos_scale) || (pos_scale == found_pos_scale && std::abs(dz) > best_abs_l)) {
				found_pos_scale = pos_scale;
				best_abs_l = std::abs(dz);
				ref_max_steer = static_cast<double>(wc.max_steer_rad);
			}
		}

		if (best_abs_l > 1.0e-4 && ref_max_steer > 1.0e-6) {
			const double max_delta = units::kPi * 0.47;
			const double delta_center = std::clamp(steer_in * ref_max_steer, -max_delta, max_delta);
			const double tan_dc = std::tan(delta_center);
			if (std::abs(tan_dc) > 1.0e-6) {
				x_icr = best_abs_l / tan_dc;
				// Clamp |x_icr| outward to satisfy inner wheel max_steer_rad while preserving exact Ackermann relation.
				for (uint32_t i = 0u; i < num_wheels; ++i) {
					const WheelConfig &wc = m_wheel_configs[i];
					if (!wc.is_steerable || wc.max_steer_rad <= 1.0e-6f || std::abs(wc.steer_scale) <= 1.0e-6f) continue;
					const SimdDVec3 la = SimdDVec3::from_vec3f(wc.local_attach);
					const double x_i = SimdDVec3::dot(la, right_local);
					const double dz = SimdDVec3::dot(la, fwd_local) - z_icr;
					if (std::abs(dz) <= 1.0e-6) continue;
					const double eff_max = std::clamp(static_cast<double>(wc.max_steer_rad), 1.0e-5, max_delta);
					const double req_dx = std::abs(dz) * std::abs(static_cast<double>(wc.steer_scale)) / std::tan(eff_max);
					if (x_icr > 0.0) x_icr = std::max(x_icr, x_i + req_dx);
					else x_icr = std::min(x_icr, x_i - req_dx);
				}
				const double R = std::abs(x_icr);
				if (R > kEps) {
					double ratio_sum = 0.0;
					for (uint32_t i = 0u; i < num_wheels; ++i) {
						const WheelConfig &wc = m_wheel_configs[i];
						if (!wc.is_driven) continue;
						const SimdDVec3 la = SimdDVec3::from_vec3f(wc.local_attach);
						const double x_i = SimdDVec3::dot(la, right_local);
						const double z_i = SimdDVec3::dot(la, fwd_local);
						ratio_sum += std::hypot(x_i - x_icr, z_i - z_icr) / R;
					}
					drive_ratio_norm = (driven_total > 0u && ratio_sum > kEps) ? (static_cast<double>(driven_total) / ratio_sum) : 1.0;
					ackermann_active = true;
				}
			}
		}
	}

	auto compute_steer_rad = [&](const WheelConfig &wc) noexcept -> double {
		if (m_config.kind == VehicleKind::Tracked || !wc.is_steerable) {
			return 0.0;
		}
		const double scale = static_cast<double>(wc.steer_scale);
		const double max_s = static_cast<double>(wc.max_steer_rad);
		if (!ackermann_active) {
			return std::clamp(steer_in * scale * max_s, -max_s, max_s);
		}
		const SimdDVec3 la = SimdDVec3::from_vec3f(wc.local_attach);
		const double x_i = SimdDVec3::dot(la, right_local);
		const double dz = SimdDVec3::dot(la, fwd_local) - z_icr;
		const double dx = x_icr - x_i;
		double raw_angle = (x_icr >= 0.0) ? std::atan2(dz, dx) : -std::atan2(dz, -dx);
		if (dz < 0.0) {
			raw_angle = (scale < 0.0) ? (raw_angle * (-scale)) : (-raw_angle * scale);
		} else {
			raw_angle *= scale;
		}
		return std::clamp(raw_angle, -max_s, max_s);
	};
	auto compute_drive_ratio = [&](const WheelConfig &wc) noexcept -> double {
		if (!ackermann_active) {
			return 1.0;
		}
		const SimdDVec3 la = SimdDVec3::from_vec3f(wc.local_attach);
		const double x_i = SimdDVec3::dot(la, right_local);
		const double z_i = SimdDVec3::dot(la, fwd_local);
		return (std::hypot(x_i - x_icr, z_i - z_icr) / std::abs(x_icr)) * drive_ratio_norm;
	};
	auto probe_wheel = [&](const WheelConfig &wc, double steer_rad) noexcept -> WheelGroundHit {
		const SpacePos attach_world = chassis_pos.translated(chassis_rot.rotate(SimdDVec3::from_vec3f(wc.local_attach)));
		const SimdDVec3 susp_dir_w = chassis_rot.rotate(SimdDVec3::from_vec3f(wc.suspension_dir)).normalized_or(-chassis_up_w);
		const DQuat steer_q = DQuat::from_axis_angle(up_local, steer_rad);
		const SimdDVec3 wheel_right_w = chassis_rot.rotate(steer_q.rotate(right_local)).normalized_or(chassis_right_w);
		return query_wheel_ground(wc, attach_world, susp_dir_w, wheel_right_w, filter, bodies, shapes, broadphase, scratch);
	};
	uint32_t grounded_count = 0u;
	if (use_hit_cache) {
		for (uint32_t i = 0u; i < num_wheels; ++i) {
			const WheelConfig &wc = m_wheel_configs[i];
			inline_hits[i] = probe_wheel(wc, compute_steer_rad(wc));
			if (inline_hits[i].hit) ++grounded_count;
		}
	}
	const double eff_grounded = static_cast<double>(std::max(1u, use_hit_cache ? grounded_count : prev_grounded));
	const double min_slip_v = std::max(0.05, static_cast<double>(m_config.min_slip_speed));

	for (uint32_t i = 0u; i < num_wheels; ++i) {
		const WheelConfig &wc = m_wheel_configs[i];
		WheelState &ws = m_wheel_states[i];

		const bool was_grounded = ws.grounded;
		const double prev_len = static_cast<double>(ws.suspension_len);
		const double steer_rad = compute_steer_rad(wc);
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
				drive_torque = throttle * static_cast<double>(m_config.max_drive_torque) * compute_drive_ratio(wc) / static_cast<double>(driven_total);
			}
		}
		const double wheel_handbrake = wc.is_handbraked ? handbrake_in : 0.0;
		const double brake_cmd = std::clamp(std::max(brake_in, wheel_handbrake), 0.0, 1.0);
		double brake_torque = brake_cmd * static_cast<double>(wc.max_brake_torque);

		WheelGroundHit hit{};
		if (use_hit_cache) {
			hit = inline_hits[i];
		} else {
			hit = probe_wheel(wc, steer_rad);
			if (hit.hit) ++grounded_count;
		}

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

		ws.grounded = true;
		ws.ground_body = hit.body;
		ws.ground_slot = hit.slot;
		ws.contact_point = hit.point;
		ws.contact_normal = hit.normal.to_vec3f();
		ws.prev_suspension_len = static_cast<float>(prev_len);
		ws.suspension_len = static_cast<float>(hit.susp_len);

		// Avoid artificial damper impulse on touchdown and clamp finite-diff spikes over discrete steps.
		const double comp_rate = was_grounded
			? std::clamp((prev_len - hit.susp_len) / dt, -kMaxSuspCompRate, kMaxSuspCompRate)
			: 0.0;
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

		if (f_normal <= 0.0) {
			ws.long_slip = 0.0f;
			ws.lat_slip_rad = 0.0f;
			ws.force_long = 0.0f;
			ws.force_lat = 0.0f;
			ws.aligning_torque = 0.0f;
			// Wheel is unloaded in suspension rebound; track surface rolling speed without
			// accumulating unbounded free spin that would spike traction on touchdown.
			const double next_omega = apply_passive_brake(
				(wheel_r > kEps) ? (v_long / wheel_r) : 0.0, wheel_I, brake_torque, dt);
			ws.omega = static_cast<float>(next_omega);
			ws.spin_angle_rad = static_cast<float>(std::fmod(static_cast<double>(ws.spin_angle_rad) + next_omega * dt, units::kTwoPi));
			continue;
		}

		const double omega_0 = static_cast<double>(ws.omega);
		const double v_ref = std::max({std::abs(v_long), std::abs(rolling_linear_speed(omega_0, wheel_r)), min_slip_v});

		// ABS slip-release service brake modulation prevents wheel lockup while preserving steerability.
		const bool abs_active = m_config.enable_abs && (brake_in > 0.0) && (wheel_handbrake <= 0.0) && (brake_torque > 0.0) && (std::abs(v_long) > min_slip_v);
		if (abs_active) {
			const double curr_slip = std::abs(rolling_linear_speed(omega_0, wheel_r) - v_long) / std::max(std::abs(v_long), min_slip_v);
			if (curr_slip > abs_thresh) {
				const double release_factor = std::clamp((1.5 * abs_thresh - curr_slip) / (0.5 * abs_thresh), 0.0, 1.0);
				brake_torque *= release_factor;
			}
		}

		// Semi-implicit longitudinal wheel/tire + Coulomb brake/handbrake coupling (GRD-02, GRD-08).
		const double k_long = static_cast<double>(wc.long_stiffness) * f_normal / v_ref;
		const double dt_over_I = dt / wheel_I;
		const double denom = 1.0 + dt_over_I * wheel_r * wheel_r * k_long;
		const double numer_free = omega_0 + dt_over_I * (drive_torque + wheel_r * k_long * v_long);
		const double omega_free = numer_free / denom;
		double omega_eq = omega_free;
		bool wheel_locked = false;
		if (brake_torque > 0.0) {
			const double max_tire_torque = wheel_r * static_cast<double>(wc.grip_long) * f_normal;
			const double t_tire_at_lock = std::clamp(wheel_r * k_long * v_long, -max_tire_torque, max_tire_torque);
			const double t_lock_req = -(omega_0 / dt_over_I + drive_torque + t_tire_at_lock);
			if (std::abs(t_lock_req) <= brake_torque) {
				omega_eq = 0.0;
				wheel_locked = true;
			} else {
				const double t_brake_signed = (omega_free > 0.0) ? -brake_torque : brake_torque;
				omega_eq = (numer_free + dt_over_I * t_brake_signed) / denom;
				if (omega_free * omega_eq <= 0.0) {
					omega_eq = 0.0;
					wheel_locked = true;
				}
			}
			// Post-check ABS slip ceiling so single-step high brake pressure never locks the wheel.
			if (abs_active) {
				const double pred_slip = std::abs(rolling_linear_speed(omega_eq, wheel_r) - v_long) / std::max(std::abs(v_long), min_slip_v);
				if (wheel_locked || pred_slip > abs_thresh) {
					const double target_speed = v_long * (1.0 - abs_thresh);
					const double omega_target = (wheel_r > kEps) ? (target_speed / wheel_r) : 0.0;
					const double t_req = (numer_free - omega_target * denom) / dt_over_I;
					const bool opposes_spin = (omega_free > 0.0 && t_req > 0.0) || (omega_free < 0.0 && t_req < 0.0);
					brake_torque = opposes_spin ? std::clamp(std::abs(t_req), 0.0, brake_torque) : 0.0;
					omega_eq = (numer_free + dt_over_I * ((omega_free > 0.0) ? -brake_torque : brake_torque)) / denom;
					wheel_locked = false;
				}
			}
		}

		double f_long = k_long * (rolling_linear_speed(omega_eq, wheel_r) - v_long);
		const double k_eff_long = compute_inv_eff_mass(r_chassis, tire_fwd);
		if (wheel_locked && std::abs(v_long) < min_slip_v) {
			const double f_damp = (k_eff_long > kEps) ? (-v_long / (k_eff_long * dt * eff_grounded)) : f_long;
			const double n_dot_up = SimdDVec3::dot(hit.normal, world_up);
			const double f_slope = (n_dot_up > 0.1)
				? (f_normal * SimdDVec3::dot(tire_fwd, world_up) / n_dot_up)
				: 0.0;
			const double max_brake_force = (wheel_r > kEps) ? (brake_torque / wheel_r) : 0.0;
			f_long = std::clamp(f_damp + f_slope, -max_brake_force, max_brake_force);
		}

		// Semi-implicit effective-mass-clamped lateral tire force prevents 30 Hz Nyquist oscillation (GRD-03).
		const double slip_angle = std::atan2(v_lat, std::max(std::abs(v_long), min_slip_v));
		double f_lat = -static_cast<double>(wc.lat_stiffness) * f_normal * slip_angle;
		const double k_eff_lat = compute_inv_eff_mass(r_chassis, tire_right);
		if (k_eff_lat > kEps) {
			const double f_lat_max_damp = std::abs(v_lat) / (k_eff_lat * dt * eff_grounded);
			if (std::abs(f_lat) > f_lat_max_damp) {
				f_lat = std::copysign(f_lat_max_damp, f_lat);
			}
		}

		// Combined friction ellipse clamp (GRD-04).
		const double max_fx = static_cast<double>(wc.grip_long) * f_normal;
		const double max_fy = static_cast<double>(wc.grip_lat) * f_normal;
		clamp_friction_ellipse(f_long, f_lat, max_fx, max_fy);

		// Bekker soil compaction rolling resistance force & axle torque (passive, never reverses motion).
		double f_bekker = 0.0;
		if (bekker_crr > 0.0 && std::abs(v_long) > 1.0e-4) {
			const double f_cap = (k_eff_long > kEps)
				? (std::abs(v_long) / (k_eff_long * dt * eff_grounded))
				: (bekker_crr * f_normal);
			f_bekker = std::copysign(std::min(bekker_crr * f_normal, f_cap), v_long);
		}
		const double t_bekker = (f_bekker != 0.0) ? (bekker_crr * f_normal * wheel_r) : 0.0;

		ws.long_slip = static_cast<float>(std::clamp((rolling_linear_speed(omega_eq, wheel_r) - v_long) / v_ref, -2.0, 2.0));
		ws.lat_slip_rad = static_cast<float>(slip_angle);
		ws.force_long = static_cast<float>(f_long - f_bekker);
		ws.force_lat = static_cast<float>(f_lat);
		// Caster trail self-aligning torque (GRD-16).
		ws.aligning_torque = static_cast<float>(-f_lat * static_cast<double>(wc.caster_trail));

		// Apply ground reaction force and torque onto chassis body.
		const SimdDVec3 total_force = hit.normal * f_normal + tire_fwd * (f_long - f_bekker) + tire_right * f_lat;
		(void)bodies.apply_force(m_config.chassis, total_force, true);
		(void)bodies.apply_torque(m_config.chassis, SimdDVec3::cross(r_chassis, total_force), true);

		// Advance wheel spin using clamped ground reaction torque, passive braking (GRD-08), and Bekker resistance.
		double omega_next = omega_0 + dt_over_I * (drive_torque - wheel_r * f_long);
		omega_next = apply_passive_brake(omega_next, wheel_I, brake_torque + t_bekker, dt);
		if (wheel_locked && std::abs(drive_torque - wheel_r * f_long) <= brake_torque + t_bekker) {
			omega_next = 0.0;
		}
		ws.omega = static_cast<float>(omega_next);
		ws.spin_angle_rad = static_cast<float>(std::fmod(static_cast<double>(ws.spin_angle_rad) + omega_next * dt, units::kTwoPi));
	}

	// Motorcycle lean-stability assist torque in world space (negative angle around +Z leans right/inward).
	if (m_config.kind == VehicleKind::Motorcycle) {
		const double v_fwd = SimdDVec3::dot(chassis_vel, chassis_fwd_w);
		const double yaw_rate = SimdDVec3::dot(chassis_omega, chassis_up_w);
		const double lean_ref = (grounded_count > 0u)
			? std::clamp(std::atan2(v_fwd * yaw_rate, units::kGravityEarth),
			             -static_cast<double>(m_config.lean_max_rad),
			             static_cast<double>(m_config.lean_max_rad))
			: 0.0;
		const SimdDVec3 ref_up = (world_up - chassis_fwd_w * SimdDVec3::dot(world_up, chassis_fwd_w)).normalized_or(chassis_up_w);
		const SimdDVec3 desired_up = DQuat::from_axis_angle(chassis_fwd_w, -lean_ref).rotate(ref_up);
		const double roll_err = std::atan2(
			SimdDVec3::dot(SimdDVec3::cross(chassis_up_w, desired_up), chassis_fwd_w),
			SimdDVec3::dot(chassis_up_w, desired_up));
		const double roll_rate = SimdDVec3::dot(chassis_omega, chassis_fwd_w);
		const double lean_torque = roll_err * static_cast<double>(m_config.lean_kp) -
		                           roll_rate * static_cast<double>(m_config.lean_kd);
		(void)bodies.apply_torque(m_config.chassis, chassis_fwd_w * lean_torque, true);
		m_lean_angle_rad = static_cast<float>(lean_ref);
	}
}

} // namespace boil::actors

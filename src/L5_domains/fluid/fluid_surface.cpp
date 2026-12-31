// Boil Physics Engine — Layer 5D Unified Lifting/Control Surface Primitive (Air & Water)
// SPDX-License-Identifier: MIT

#include "L5_domains/fluid/fluid_surface.hpp"

#include <boil/units.hpp>

#include <algorithm>
#include <cmath>

namespace boil::fluid {

namespace {

constexpr double kMinFlowSpeed = 1.0e-4;
constexpr float kDefaultCdFlatPlate = 1.28f;
constexpr float kRolloverSpanRad = units::deg_to_rad(15.0f);

[[nodiscard]] inline double smoothstep(double edge0, double edge1, double x) noexcept {
	const double t = std::clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
	return t * t * (3.0 - 2.0 * t);
}

[[nodiscard]] inline double prandtl_glauert(double mach) noexcept {
	return 1.0 / std::sqrt(std::max(0.25, 1.0 - mach * mach));
}

[[nodiscard]] inline double ackeret_lift_scale(double mach) noexcept {
	return (4.0 / units::kTwoPi) / std::sqrt(std::max(0.25, mach * mach - 1.0));
}

[[nodiscard]] inline double eff_inv_mass_at(
	const math::DQuat &rot,
	const math::SimdDVec3 &r_cp,
	const math::SimdDVec3 &dir,
	double inv_mass,
	const math::SimdDVec3 &ii) noexcept {
	const math::SimdDVec3 rxd_l = rot.inv_rotate(math::SimdDVec3::cross(r_cp, dir));
	return inv_mass + rxd_l.x() * rxd_l.x() * ii.x() + rxd_l.y() * rxd_l.y() * ii.y() + rxd_l.z() * rxd_l.z() * ii.z();
}

} // namespace

void evaluate_polar_coefficients(
	float cl_slope,
	float stall_angle_rad,
	float cd0,
	float aspect_ratio,
	float oswald_efficiency,
	float cd_flat_plate,
	float alpha_rad,
	float &out_cl,
	float &out_cd) noexcept {
	if (!std::isfinite(alpha_rad)) {
		out_cl = 0.0f;
		out_cd = std::max(cd0, 0.0f);
		return;
	}
	const float sin_a = std::sin(alpha_rad);
	const float cos_a = std::cos(alpha_rad);
	const float abs_sin_a = std::abs(sin_a);
	const float alpha_abs = std::atan2(abs_sin_a, std::abs(cos_a));
	const float sign = (sin_a >= 0.0f) ? 1.0f : -1.0f;

	const float stall = std::clamp(stall_angle_rad, units::deg_to_rad(2.0f), units::deg_to_rad(45.0f));
	const float slope = std::max(cl_slope, 0.0f);
	const float cl_peak = slope * std::sin(stall);

	float cl_abs = 0.0f;
	float stall_blend = 0.0f;
	const float alpha_mag = std::abs(std::remainder(alpha_rad, units::kTwoPiF));
	if (alpha_mag <= stall) {
		cl_abs = slope * abs_sin_a;
	} else {
		const float sep_angle = (cos_a >= 0.0f) ? (alpha_mag - stall) : kRolloverSpanRad;
		const float t = std::clamp(sep_angle / kRolloverSpanRad, 0.0f, 1.0f);
		stall_blend = t * t * (3.0f - 2.0f * t);
		const float cl_sep = std::min(std::sin(2.0f * alpha_abs), cl_peak);
		cl_abs = (1.0f - stall_blend) * cl_peak + stall_blend * std::max(cl_sep, 0.0f);
	}

	out_cl = sign * cl_abs;
	const float ar = std::max(aspect_ratio, 0.1f);
	const float oswald = std::clamp(oswald_efficiency, 0.05f, 1.0f);
	const float cd_induced = (out_cl * out_cl) / (units::kPiF * ar * oswald);
	const float cd_plate = std::max(cd_flat_plate, 0.0f) * (abs_sin_a * abs_sin_a) * stall_blend;
	out_cd = std::max(cd0, 0.0f) + cd_induced + cd_plate;
}

void clamp_passive_wrench_6dof(
	const math::SimdDVec3 &v0,
	const math::DQuat &rot,
	const math::SimdDVec3 &w_world,
	double inv_m,
	const math::SimdVec3 &inv_i,
	double dt,
	math::SimdDVec3 &io_f,
	math::SimdDVec3 &io_tau) noexcept {
	const math::SimdDVec3 w0 = rot.inv_rotate(w_world);
	const math::SimdDVec3 tl = rot.inv_rotate(io_tau);
	const math::SimdDVec3 ii(inv_i);
	const double a = dt * dt * (inv_m * io_f.length_sq() + ii.x() * tl.x() * tl.x() + ii.y() * tl.y() * tl.y() + ii.z() * tl.z() * tl.z());
	if (!std::isfinite(a) || a <= 0.0) {
		if (!std::isfinite(a)) {
			io_f = math::SimdDVec3::zero();
			io_tau = math::SimdDVec3::zero();
		}
		return;
	}
	const double b = dt * (math::SimdDVec3::dot(v0, io_f) + math::SimdDVec3::dot(w0, tl));
	if (!std::isfinite(b) || b >= 0.0) {
		io_f = math::SimdDVec3::zero();
		io_tau = math::SimdDVec3::zero();
		return;
	}
	if (2.0 * b + a > 0.0) {
		const double alpha = std::clamp(-b / a, 0.0, 1.0);
		io_f *= alpha;
		io_tau *= alpha;
	}
}

FluidSurfaceEval evaluate_fluid_surface(
	const FluidSurfaceSpec &spec,
	const math::DQuat &body_rot,
	const math::SimdDVec3 &body_vel,
	const math::SimdDVec3 &body_omega,
	const math::SimdDVec3 &fluid_vel,
	double rho,
	double speed_of_sound,
	double inv_mass,
	const math::SimdVec3 &inv_inertia_diag,
	double dt) noexcept {
	FluidSurfaceEval out{};
	if (!std::isfinite(rho) || rho <= 0.0 || !std::isfinite(spec.area) || spec.area <= 0.0f ||
	    !spec.local_cp.is_finite() || !spec.local_normal.is_finite() || !spec.local_chord.is_finite() ||
	    !body_rot.is_finite() || !body_vel.is_finite() || !body_omega.is_finite() || !fluid_vel.is_finite()) {
		return out;
	}

	const math::SimdDVec3 r_cp_d = body_rot.rotate(math::SimdDVec3(spec.local_cp));
	const math::SimdDVec3 v_cp = body_vel + math::SimdDVec3::cross(body_omega, r_cp_d);
	const math::SimdDVec3 v_rel_d = fluid_vel - v_cp;
	const double speed_sq_d = v_rel_d.length_sq();
	if (!std::isfinite(speed_sq_d) || speed_sq_d <= kMinFlowSpeed * kMinFlowSpeed) {
		return out;
	}
	const double speed_d = std::sqrt(speed_sq_d);
	const math::SimdDVec3 flow_dir_d = v_rel_d / speed_d;
	const math::SimdVec3 flow_dir = flow_dir_d.to_vec3f();

	const math::SimdVec3 normal_w = body_rot.rotate(math::SimdDVec3(spec.local_normal)).to_vec3f().normalized_or(math::SimdVec3::unit_y());
	const math::SimdVec3 chord_raw = body_rot.rotate(math::SimdDVec3(spec.local_chord)).to_vec3f();
	const math::SimdVec3 chord_w = (chord_raw - normal_w * math::SimdVec3::dot(chord_raw, normal_w)).normalized_or(normal_w.perpendicular());

	const float sin_a = math::SimdVec3::dot(flow_dir, normal_w);
	const float aoa_rad = std::atan2(sin_a, -math::SimdVec3::dot(flow_dir, chord_w));
	const float deflection = std::isfinite(spec.control_deflection_rad) ? spec.control_deflection_rad : 0.0f;
	const float eff = std::isfinite(spec.control_effectiveness) ? spec.control_effectiveness : 0.0f;
	const float d_alpha0 = eff * deflection;
	const float alpha_eff = aoa_rad + d_alpha0;

	float cl_raw = 0.0f, cd_raw = 0.0f;
	evaluate_polar_coefficients(
		spec.cl_slope, spec.stall_angle_rad, spec.cd0,
		spec.aspect_ratio, spec.oswald_efficiency, kDefaultCdFlatPlate,
		alpha_eff, cl_raw, cd_raw);

	float d_cl_control = 0.0f;
	if (d_alpha0 != 0.0f) {
		float cl_neutral = 0.0f, cd_neutral = 0.0f;
		evaluate_polar_coefficients(
			spec.cl_slope, spec.stall_angle_rad, spec.cd0,
			spec.aspect_ratio, spec.oswald_efficiency, kDefaultCdFlatPlate,
			aoa_rad, cl_neutral, cd_neutral);
		d_cl_control = cl_raw - cl_neutral;
	}

	// Mach compressibility: Prandtl-Glauert subsonic, smooth transonic wave-drag bump peaking near M=1.05, Ackeret supersonic.
	double mach = 0.0;
	double mach_lift_scale = 1.0;
	double cd_wave = 0.0;
	if (std::isfinite(speed_of_sound) && speed_of_sound > 1.0) {
		mach = speed_d / speed_of_sound;
		if (mach < 0.85) {
			mach_lift_scale = prandtl_glauert(mach);
		} else if (mach <= 1.2) {
			const double t = smoothstep(0.85, 1.2, mach);
			mach_lift_scale = (1.0 - t) * prandtl_glauert(0.85) + t * ackeret_lift_scale(1.2);
		} else {
			mach_lift_scale = ackeret_lift_scale(mach);
		}
		if (mach > 0.75) {
			const double d_m = (mach - 1.05) / 0.16;
			const double bump = smoothstep(0.75, 0.85, mach) * 0.08 * std::exp(-d_m * d_m);
			const double tail = 0.02 * smoothstep(1.2, 1.4, mach) / std::sqrt(std::max(0.25, mach * mach - 1.0));
			cd_wave = bump + tail;
		}
	}

	const double cl_d = static_cast<double>(cl_raw) * mach_lift_scale;
	const double cd_d = static_cast<double>(cd_raw) + cd_wave;
	out.cl = static_cast<float>(cl_d);
	out.cd = static_cast<float>(cd_d);
	out.mach = static_cast<float>(mach);
	out.aoa_rad = aoa_rad;

	const double q_dyn_d = 0.5 * rho * speed_sq_d;
	const double area_d = static_cast<double>(spec.area);
	const math::SimdDVec3 lift_dir_d((normal_w - flow_dir * sin_a).normalized_or(math::SimdVec3::zero()));

	double f_drag_mag = q_dyn_d * cd_d * area_d;
	double f_lift_mag = q_dyn_d * cl_d * area_d;

	const double safe_dt = (std::isfinite(dt) && dt > 0.0) ? std::max(dt, 1.0e-5) : 0.0;
	const bool apply_passive_guard = std::isfinite(inv_mass) && inv_mass > 0.0 && safe_dt > 0.0;
	if (apply_passive_guard) {
		const math::SimdDVec3 ii_d(inv_inertia_diag);
		const double k_drag = eff_inv_mass_at(body_rot, r_cp_d, flow_dir_d, inv_mass, ii_d);
		const double k_lift = eff_inv_mass_at(body_rot, r_cp_d, lift_dir_d, inv_mass, ii_d);
		const double max_drag_d = (k_drag > 1.0e-12) ? (0.85 * speed_d / (k_drag * safe_dt)) : 0.0;
		const double max_lift_d = (k_lift > 1.0e-12) ? (0.85 * speed_d / (k_lift * safe_dt)) : 0.0;
		if (!std::isfinite(f_drag_mag) || f_drag_mag > max_drag_d) f_drag_mag = max_drag_d;
		f_lift_mag = std::isfinite(f_lift_mag) ? std::clamp(f_lift_mag, -max_lift_d, max_lift_d) : 0.0;
	}

	math::SimdDVec3 f_d = flow_dir_d * f_drag_mag + lift_dir_d * f_lift_mag;
	const double chord_len_d = (std::isfinite(spec.chord_len) && spec.chord_len > 0.0f) ? static_cast<double>(spec.chord_len) : 0.0;
	const double cm_d = (std::isfinite(spec.cm0) ? static_cast<double>(spec.cm0) : 0.0) -
	                    0.25 * static_cast<double>(d_cl_control) * mach_lift_scale;
	const math::SimdDVec3 span_w_d(math::SimdVec3::cross(chord_w, normal_w).normalized_or(math::SimdVec3::zero()));
	math::SimdDVec3 tau_d = math::SimdDVec3::cross(r_cp_d, f_d) + span_w_d * (q_dyn_d * area_d * chord_len_d * cm_d);

	if (apply_passive_guard) {
		clamp_passive_wrench_6dof(body_vel - fluid_vel, body_rot, body_omega, inv_mass, inv_inertia_diag, safe_dt, f_d, tau_d);
	}
	out.force_world = f_d;
	out.torque_world = tau_d;
	return out;
}

} // namespace boil::fluid

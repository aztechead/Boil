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
constexpr uint32_t kSurfaceCacheCap = 16u;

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

[[nodiscard]] inline math::SimdDVec3 perpendicular_d(const math::SimdDVec3 &v) noexcept {
	const math::SimdDVec3 ref = (std::abs(v.x()) < std::abs(v.y())) ? math::SimdDVec3::unit_x() : math::SimdDVec3::unit_y();
	return math::SimdDVec3::cross(v, ref).normalized_or(math::SimdDVec3::unit_z());
}

[[nodiscard]] inline math::DQuat compose_eff_inertia_rot(
	const math::DQuat &rot, const math::SimdQuat &inertia_rot) noexcept {
	const bool has_irot = (inertia_rot.x() != 0.0f || inertia_rot.y() != 0.0f || inertia_rot.z() != 0.0f);
	return has_irot
		? (rot * math::DQuat::from_quat_f32(inertia_rot).normalized_or_identity()).normalized_or_identity()
		: rot;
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

struct PolarCore {
	double cl_att = 0.0, cl_sep = 0.0, cd0 = 0.0, cd_plate = 0.0;
	double stall_blend = 0.0, ar = 6.0, oswald = 0.85, ground_phi = 1.0;
};

[[nodiscard]] PolarCore evaluate_polar_core(
	float cl_slope, float stall_angle_rad, float cd0, float aspect_ratio, float oswald_efficiency,
	float cd_flat_plate, float alpha_rad, float alpha0_rad, float downwash_rad,
	bool cl_slope_is_section_2d, float area, float ground_clearance_m) noexcept {
	PolarCore p{};
	p.cd0 = std::isfinite(cd0) ? std::max(static_cast<double>(cd0), 0.0) : 0.0;
	p.ar = std::isfinite(aspect_ratio) ? std::max(static_cast<double>(aspect_ratio), 0.1) : 6.0;
	p.oswald = std::isfinite(oswald_efficiency) ? std::clamp(static_cast<double>(oswald_efficiency), 0.05, 1.0) : 0.85;

	const float alpha0 = std::isfinite(alpha0_rad) ? alpha0_rad : 0.0f;
	const float downwash = std::isfinite(downwash_rad) ? downwash_rad : 0.0f;
	const float alpha_aero = alpha_rad - alpha0 - downwash;
	if (!std::isfinite(alpha_rad) || !std::isfinite(alpha_aero)) {
		return p;
	}

	const float cd_fp = std::isfinite(cd_flat_plate) ? std::max(cd_flat_plate, 0.0f) : kDefaultCdFlatPlate;
	float slope = std::isfinite(cl_slope) ? std::max(cl_slope, 0.0f) : 0.0f;
	if (cl_slope_is_section_2d && slope > 0.0f) {
		const float ar_f = static_cast<float>(p.ar);
		const float oswald_f = static_cast<float>(p.oswald);
		const float ratio = slope / (units::kPiF * ar_f);
		slope = slope / (std::sqrt(1.0f + ratio * ratio) + ratio / oswald_f);
	}

	const float sin_a = std::sin(alpha_aero);
	const float cos_a = std::cos(alpha_aero);
	const float abs_sin_a = std::abs(sin_a);
	const float alpha_abs = std::atan2(abs_sin_a, std::abs(cos_a));
	const float sign = (sin_a >= 0.0f) ? 1.0f : -1.0f;

	const float stall_raw = std::isfinite(stall_angle_rad) ? stall_angle_rad : units::deg_to_rad(15.0f);
	const float stall = std::clamp(stall_raw, units::deg_to_rad(2.0f), units::deg_to_rad(45.0f));
	const float cl_peak = slope * std::sin(stall);

	float cl_att_abs = 0.0f;
	float cl_sep_abs = 0.0f;
	float stall_blend = 0.0f;
	const float alpha_mag = std::abs(std::remainder(alpha_aero, units::kTwoPiF));
	if (alpha_mag <= stall) {
		cl_att_abs = slope * abs_sin_a;
	} else {
		const float sep_angle = (cos_a >= 0.0f) ? (alpha_mag - stall) : kRolloverSpanRad;
		const float t = std::clamp(sep_angle / kRolloverSpanRad, 0.0f, 1.0f);
		stall_blend = t * t * (3.0f - 2.0f * t);
		const float cl_sep_raw = std::min(0.5f * cd_fp * std::sin(2.0f * alpha_abs), cl_peak);
		cl_att_abs = (1.0f - stall_blend) * cl_peak;
		cl_sep_abs = stall_blend * std::max(cl_sep_raw, 0.0f);
	}

	if (std::isfinite(ground_clearance_m) && ground_clearance_m >= 0.0f && std::isfinite(area) && area > 0.0f) {
		const double span = std::sqrt(static_cast<double>(area) * p.ar);
		if (span > 1.0e-5) {
			const double h_over_b = (16.0 * static_cast<double>(ground_clearance_m)) / span;
			const double r2 = h_over_b * h_over_b;
			p.ground_phi = r2 / (1.0 + r2);
		}
	}

	p.cl_att = static_cast<double>(sign * cl_att_abs);
	p.cl_sep = static_cast<double>(sign * cl_sep_abs);
	p.stall_blend = static_cast<double>(stall_blend);
	p.cd_plate = static_cast<double>(cd_fp * (abs_sin_a * abs_sin_a) * stall_blend);
	return p;
}

[[nodiscard]] inline double compute_induced_drag(const PolarCore &p, double cl_d) noexcept {
	return ((cl_d * cl_d) / (units::kPi * p.ar * p.oswald)) * (1.0 - p.stall_blend) * p.ground_phi;
}

[[nodiscard]] inline double mach_lift_factor(double mach, double &out_cd_wave) noexcept {
	out_cd_wave = 0.0;
	double lift_scale = 1.0;
	if (mach < 0.85) {
		lift_scale = prandtl_glauert(mach);
	} else if (mach <= 1.2) {
		const double t = smoothstep(0.85, 1.2, mach);
		lift_scale = (1.0 - t) * prandtl_glauert(0.85) + t * ackeret_lift_scale(1.2);
	} else {
		lift_scale = ackeret_lift_scale(mach);
	}
	if (mach > 0.75) {
		const double d_m = (mach - 1.05) / 0.16;
		const double bump = smoothstep(0.75, 0.85, mach) * 0.08 * std::exp(-d_m * d_m);
		const double tail = 0.02 * smoothstep(1.2, 1.4, mach) / std::sqrt(std::max(0.25, mach * mach - 1.0));
		out_cd_wave = bump + tail;
	}
	return lift_scale;
}

struct SurfaceOperator3x3 {
	double a[3][3] = {}, d[3][3] = {}, cmq_damp_coeff = 0.0;
	math::SimdDVec3 r_cp = math::SimdDVec3::zero(), span_dir = math::SimdDVec3::zero();
	math::SimdDVec3 torque_cm_static = math::SimdDVec3::zero(), fluid_vel = math::SimdDVec3::zero(), local_cp = math::SimdDVec3::zero();
	float cl = 0.0f, cd = 0.0f, aoa_rad = 0.0f, q_dyn = 0.0f;
};

[[nodiscard]] inline math::SimdDVec3 mul_3x3(const double m[3][3], const math::SimdDVec3 &v) noexcept {
	const double vx = v.x(), vy = v.y(), vz = v.z();
	return math::SimdDVec3(
		m[0][0] * vx + m[0][1] * vy + m[0][2] * vz,
		m[1][0] * vx + m[1][1] * vy + m[1][2] * vz,
		m[2][0] * vx + m[2][1] * vy + m[2][2] * vz);
}

inline void fill_surface_operator(
	const CoupledAeroSurfaceInput &in, const FluidSurfaceRawEval &raw, SurfaceOperator3x3 &out) noexcept {
	const double ed[3] = {-raw.flow_dir_cn.x(), -raw.flow_dir_cn.y(), -raw.flow_dir_cn.z()};
	const double el[3] = {raw.lift_dir.x(), raw.lift_dir.y(), raw.lift_dir.z()};
	const double es[3] = {raw.span_dir.x(), raw.span_dir.y(), raw.span_dir.z()};
	for (int r = 0; r < 3; ++r)
		for (int c = 0; c < 3; ++c) {
			const double d_rc = raw.d_cn_coeff * ed[r] * ed[c] + raw.d_span_coeff * es[r] * es[c];
			out.d[r][c] = d_rc;
			out.a[r][c] = raw.lift_coeff * (el[r] * ed[c] - ed[r] * el[c]) - d_rc;
		}
	out.cmq_damp_coeff = raw.cmq_damp_coeff;
	out.r_cp = raw.r_cp_world; out.span_dir = raw.span_dir;
	out.torque_cm_static = raw.torque_cm_static; out.fluid_vel = in.fluid_vel;
	out.local_cp = math::SimdDVec3(in.spec.local_cp);
	out.cl = raw.cl; out.cd = raw.cd; out.aoa_rad = raw.aoa_rad; out.q_dyn = raw.q_dyn;
}

inline void assemble_bt_m_b(const double m[3][3], const math::SimdDVec3 &r_cp, double out_g[6][6]) noexcept {
	const double rx = r_cp.x(), ry = r_cp.y(), rz = r_cp.z();
	// B = [ I_3 | -[r]_x ]
	const double b[3][6] = {{1.0, 0.0, 0.0, 0.0, rz, -ry}, {0.0, 1.0, 0.0, -rz, 0.0, rx}, {0.0, 0.0, 1.0, ry, -rx, 0.0}};
	double mb[3][6] = {};
	for (int i = 0; i < 3; ++i)
		for (int c = 0; c < 6; ++c)
			mb[i][c] = m[i][0] * b[0][c] + m[i][1] * b[1][c] + m[i][2] * b[2][c];
	for (int r = 0; r < 6; ++r)
		for (int c = 0; c < 6; ++c)
			out_g[r][c] += b[0][r] * mb[0][c] + b[1][r] * mb[1][c] + b[2][r] * mb[2][c];
}

[[nodiscard]] bool solve_linear_6x6(double a[6][6], double b[6], double x[6]) noexcept {
	for (int col = 0; col < 6; ++col) {
		int pivot_row = col;
		double pivot_abs = std::abs(a[col][col]);
		for (int row = col + 1; row < 6; ++row) {
			if (const double v = std::abs(a[row][col]); v > pivot_abs) { pivot_abs = v; pivot_row = row; }
		}
		if (!std::isfinite(pivot_abs) || pivot_abs < 1.0e-30) return false;
		if (pivot_row != col) {
			for (int c = col; c < 6; ++c) std::swap(a[col][c], a[pivot_row][c]);
			std::swap(b[col], b[pivot_row]);
		}
		const double inv_piv = 1.0 / a[col][col];
		for (int row = col + 1; row < 6; ++row) {
			const double factor = a[row][col] * inv_piv;
			a[row][col] = 0.0;
			for (int c = col + 1; c < 6; ++c) a[row][c] -= factor * a[col][c];
			b[row] -= factor * b[col];
		}
	}
	for (int row = 5; row >= 0; --row) {
		double sum = b[row];
		for (int c = row + 1; c < 6; ++c) sum -= a[row][c] * x[c];
		const double val = sum / a[row][row];
		if (!std::isfinite(val)) return false;
		x[row] = val;
	}
	return true;
}

inline void build_mobility_6x6(
	double inv_mass, const math::SimdVec3 &inv_inertia_diag,
	const math::DQuat &body_rot, const math::SimdQuat &inertia_rot,
	uint8_t dof_mask, double out_k[6][6]) noexcept {
	for (int r = 0; r < 6; ++r)
		for (int c = 0; c < 6; ++c)
			out_k[r][c] = 0.0;
	if (std::isfinite(inv_mass) && inv_mass > 0.0) {
		for (int i = 0; i < 3; ++i)
			if ((dof_mask & (1u << i)) != 0u) out_k[i][i] = inv_mass;
	}
	const math::DQuat eff_rot = compose_eff_inertia_rot(body_rot, inertia_rot);
	const math::SimdDVec3 axes[3] = {
		eff_rot.rotate(math::SimdDVec3::unit_x()),
		eff_rot.rotate(math::SimdDVec3::unit_y()),
		eff_rot.rotate(math::SimdDVec3::unit_z()),
	};
	const double ii[3] = {
		(std::isfinite(inv_inertia_diag.x()) && inv_inertia_diag.x() > 0.0f) ? static_cast<double>(inv_inertia_diag.x()) : 0.0,
		(std::isfinite(inv_inertia_diag.y()) && inv_inertia_diag.y() > 0.0f) ? static_cast<double>(inv_inertia_diag.y()) : 0.0,
		(std::isfinite(inv_inertia_diag.z()) && inv_inertia_diag.z() > 0.0f) ? static_cast<double>(inv_inertia_diag.z()) : 0.0,
	};
	for (int r = 0; r < 3; ++r) {
		if ((dof_mask & (1u << (3 + r))) == 0u) continue;
		for (int c = 0; c < 3; ++c) {
			if ((dof_mask & (1u << (3 + c))) == 0u) continue;
			const uint32_t ru = static_cast<uint32_t>(r), cu = static_cast<uint32_t>(c);
			out_k[3 + r][3 + c] = ii[0] * axes[0][ru] * axes[0][cu] + ii[1] * axes[1][ru] * axes[1][cu] + ii[2] * axes[2][ru] * axes[2][cu];
		}
	}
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
	float stall_blend = 0.0f;
	evaluate_polar_coefficients_ex(
		cl_slope, stall_angle_rad, cd0, aspect_ratio, oswald_efficiency,
		cd_flat_plate, alpha_rad, 0.0f, 0.0f, false, 0.0f, -1.0f,
		out_cl, out_cd, stall_blend);
}

void evaluate_polar_coefficients_ex(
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
	float &out_stall_blend) noexcept {
	const PolarCore p = evaluate_polar_core(
		cl_slope, stall_angle_rad, cd0, aspect_ratio, oswald_efficiency,
		cd_flat_plate, alpha_rad, alpha0_rad, downwash_rad,
		cl_slope_is_section_2d, area, ground_clearance_m);
	const double cl_d = p.cl_att + p.cl_sep;
	const double cd_induced = compute_induced_drag(p, cl_d);
	out_cl = static_cast<float>(cl_d);
	out_cd = static_cast<float>(p.cd0 + cd_induced + p.cd_plate);
	out_stall_blend = static_cast<float>(p.stall_blend);
}

void clamp_passive_wrench_6dof(
	const math::SimdDVec3 &v0,
	const math::DQuat &rot,
	const math::SimdDVec3 &w_world,
	double inv_m,
	const math::SimdVec3 &inv_i,
	double dt,
	math::SimdDVec3 &io_f,
	math::SimdDVec3 &io_tau,
	const math::SimdQuat &inertia_rot) noexcept {
	const math::DQuat eff_rot = compose_eff_inertia_rot(rot, inertia_rot);
	const math::SimdDVec3 w0 = eff_rot.inv_rotate(w_world);
	const math::SimdDVec3 tl = eff_rot.inv_rotate(io_tau);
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
		const double alpha = std::clamp((-2.0 * b / a) * (1.0 - 1.0e-12), 0.0, 1.0);
		io_f *= alpha;
		io_tau *= alpha;
	}
}

FluidSurfaceRawEval evaluate_fluid_surface_raw(
	const FluidSurfaceSpec &spec,
	const math::DQuat &body_rot,
	const math::SimdDVec3 &body_vel,
	const math::SimdDVec3 &body_omega,
	const math::SimdDVec3 &fluid_vel,
	double rho,
	double speed_of_sound) noexcept {
	FluidSurfaceRawEval out{};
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
	const double area_d = static_cast<double>(spec.area);
	const double cd0_pos = std::isfinite(spec.cd0) ? std::max(static_cast<double>(spec.cd0), 0.0) : 0.0;

	const math::SimdDVec3 normal_w_d = body_rot.rotate(math::SimdDVec3(spec.local_normal)).normalized_or(math::SimdDVec3::unit_y());
	const math::SimdDVec3 chord_raw_d = body_rot.rotate(math::SimdDVec3(spec.local_chord));
	const math::SimdDVec3 chord_w_d = (chord_raw_d - normal_w_d * math::SimdDVec3::dot(chord_raw_d, normal_w_d)).normalized_or(perpendicular_d(normal_w_d));
	const math::SimdDVec3 span_w_d = math::SimdDVec3::cross(chord_w_d, normal_w_d).normalized_or(math::SimdDVec3::zero());

	out.r_cp_world = r_cp_d;
	out.span_dir = span_w_d;
	if (std::isfinite(speed_of_sound) && speed_of_sound > 1.0) {
		out.mach = static_cast<float>(speed_d / speed_of_sound);
	}

	// Decompose relative flow into chord-normal plane (sectional lift/drag) and spanwise friction drag.
	const double v_span_scalar = math::SimdDVec3::dot(v_rel_d, span_w_d);
	const math::SimdDVec3 v_cn_d = v_rel_d - span_w_d * v_span_scalar;
	const double v_cn_sq = v_cn_d.length_sq();
	if (std::abs(v_span_scalar) > kMinFlowSpeed && cd0_pos > 0.0) {
		out.d_span_coeff = 0.5 * rho * std::abs(v_span_scalar) * cd0_pos * area_d;
		out.force_drag_span = span_w_d * (out.d_span_coeff * v_span_scalar);
	}
	if (!std::isfinite(v_cn_sq) || v_cn_sq <= kMinFlowSpeed * kMinFlowSpeed) {
		out.q_dyn = static_cast<float>(std::min(0.5 * rho * speed_sq_d, 1.0e30));
		return out;
	}

	const double v_cn_speed = std::sqrt(v_cn_sq);
	const math::SimdDVec3 flow_cn_dir_d = v_cn_d / v_cn_speed;
	const double sin_a_d = math::SimdDVec3::dot(flow_cn_dir_d, normal_w_d);
	const float aoa_rad = static_cast<float>(std::atan2(sin_a_d, -math::SimdDVec3::dot(flow_cn_dir_d, chord_w_d)));
	const float deflection = std::isfinite(spec.control_deflection_rad) ? spec.control_deflection_rad : 0.0f;
	const float eff = std::isfinite(spec.control_effectiveness) ? spec.control_effectiveness : 0.0f;
	const float d_alpha0 = eff * deflection;
	const float alpha_eff = aoa_rad + d_alpha0;

	// Sectional Mach compressibility acts on chord-normal speed (sweep independence principle).
	double mach_lift_scale = 1.0;
	double cd_wave = 0.0;
	if (std::isfinite(speed_of_sound) && speed_of_sound > 1.0) {
		mach_lift_scale = mach_lift_factor(v_cn_speed / speed_of_sound, cd_wave);
	}

	const PolarCore p_eff = evaluate_polar_core(
		spec.cl_slope, spec.stall_angle_rad, spec.cd0,
		spec.aspect_ratio, spec.oswald_efficiency, spec.cd_flat_plate,
		alpha_eff, spec.alpha0_rad, spec.downwash_rad,
		spec.cl_slope_is_section_2d, spec.area, spec.ground_clearance_m);
	const double cl_d = p_eff.cl_att * mach_lift_scale + p_eff.cl_sep;
	const double cd_induced = compute_induced_drag(p_eff, cl_d);
	const double cd_d = p_eff.cd0 + cd_induced + p_eff.cd_plate + cd_wave;

	double d_cl_control = 0.0;
	if (d_alpha0 != 0.0f) {
		const PolarCore p_neu = evaluate_polar_core(
			spec.cl_slope, spec.stall_angle_rad, spec.cd0,
			spec.aspect_ratio, spec.oswald_efficiency, spec.cd_flat_plate,
			aoa_rad, spec.alpha0_rad, spec.downwash_rad,
			spec.cl_slope_is_section_2d, spec.area, spec.ground_clearance_m);
		d_cl_control = cl_d - (p_neu.cl_att * mach_lift_scale + p_neu.cl_sep);
	}

	const double q_2d = 0.5 * rho * v_cn_sq;
	const math::SimdDVec3 lift_dir_d = (normal_w_d - flow_cn_dir_d * sin_a_d).normalized_or(math::SimdDVec3::zero());
	out.flow_dir_cn = flow_cn_dir_d;
	out.lift_dir = lift_dir_d;
	out.d_cn_coeff = 0.5 * rho * v_cn_speed * cd_d * area_d;
	out.lift_coeff = 0.5 * rho * v_cn_speed * cl_d * area_d;
	out.force_drag_cn = flow_cn_dir_d * (out.d_cn_coeff * v_cn_speed);
	out.force_lift = lift_dir_d * (out.lift_coeff * v_cn_speed);

	const double chord_len_d = (std::isfinite(spec.chord_len) && spec.chord_len > 0.0f) ? static_cast<double>(spec.chord_len) : 0.0;
	const double cm_static = (std::isfinite(spec.cm0) ? static_cast<double>(spec.cm0) : 0.0) - 0.25 * d_cl_control;
	out.torque_cm_static = span_w_d * (q_2d * area_d * chord_len_d * cm_static);
	const double cmq_neg = (std::isfinite(spec.cmq) && spec.cmq < 0.0f) ? -static_cast<double>(spec.cmq) : 0.0;
	out.cmq_damp_coeff = 0.25 * rho * v_cn_speed * area_d * chord_len_d * chord_len_d * cmq_neg;

	out.cl = static_cast<float>(cl_d);
	out.cd = static_cast<float>(cd_d);
	out.aoa_rad = aoa_rad;
	out.q_dyn = static_cast<float>(std::min(q_2d, 1.0e30));
	return out;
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
	double dt,
	const math::SimdQuat &inertia_rot) noexcept {
	FluidSurfaceEval out{};
	const FluidSurfaceRawEval raw = evaluate_fluid_surface_raw(
		spec, body_rot, body_vel, body_omega, fluid_vel, rho, speed_of_sound);
	out.cl = raw.cl;
	out.cd = raw.cd;
	out.mach = raw.mach;
	out.aoa_rad = raw.aoa_rad;

	math::SimdDVec3 f_drag_cn = raw.force_drag_cn;
	math::SimdDVec3 f_drag_span = raw.force_drag_span;
	math::SimdDVec3 f_lift = raw.force_lift;

	const double safe_dt = (std::isfinite(dt) && dt > 0.0) ? std::max(dt, 1.0e-5) : 0.0;
	const bool has_lin_mob = std::isfinite(inv_mass) && inv_mass > 0.0;
	const bool has_rot_mob = inv_inertia_diag.is_finite() && (inv_inertia_diag.x() > 0.0f || inv_inertia_diag.y() > 0.0f || inv_inertia_diag.z() > 0.0f);
	const double eff_inv_m = has_lin_mob ? inv_mass : 0.0;
	const bool apply_passive_guard = (has_lin_mob || has_rot_mob) && safe_dt > 0.0;
	if (apply_passive_guard) {
		const math::DQuat eff_rot = compose_eff_inertia_rot(body_rot, inertia_rot);
		const math::SimdDVec3 v_rel_d = fluid_vel - (body_vel + math::SimdDVec3::cross(body_omega, raw.r_cp_world));
		const double speed_d = v_rel_d.length();
		const math::SimdDVec3 ii_d(inv_inertia_diag);
		auto clamp_dir = [&](math::SimdDVec3 &f_vec, const math::SimdDVec3 &dir, bool non_negative) noexcept {
			const double mag = math::SimdDVec3::dot(f_vec, dir);
			const double k_eff = eff_inv_mass_at(eff_rot, raw.r_cp_world, dir, eff_inv_m, ii_d);
			const double lim = (k_eff > 1.0e-12) ? (0.85 * speed_d / (k_eff * safe_dt)) : 0.0;
			const double clamped = !std::isfinite(mag)
				? (non_negative ? lim : 0.0)
				: (non_negative ? std::clamp(mag, 0.0, lim) : std::clamp(mag, -lim, lim));
			f_vec = dir * clamped;
		};
		if (f_drag_cn.length_sq() > 0.0) clamp_dir(f_drag_cn, raw.flow_dir_cn, true);
		if (f_lift.length_sq() > 0.0) clamp_dir(f_lift, raw.lift_dir, false);
		if (f_drag_span.length_sq() > 0.0) {
			const double v_sp = math::SimdDVec3::dot(v_rel_d, raw.span_dir);
			const math::SimdDVec3 sp_dir = (v_sp >= 0.0) ? raw.span_dir : -raw.span_dir;
			clamp_dir(f_drag_span, sp_dir, true);
		}
	}

	math::SimdDVec3 f_d = f_drag_cn + f_drag_span + f_lift;
	const math::SimdDVec3 tau_cmq = raw.span_dir * (-raw.cmq_damp_coeff * math::SimdDVec3::dot(body_omega, raw.span_dir));
	math::SimdDVec3 tau_d = math::SimdDVec3::cross(raw.r_cp_world, f_d) + raw.torque_cm_static + tau_cmq;

	if (apply_passive_guard) {
		clamp_passive_wrench_6dof(body_vel - fluid_vel, body_rot, body_omega, eff_inv_m, inv_inertia_diag, safe_dt, f_d, tau_d, inertia_rot);
	}
	out.force_world = f_d;
	out.torque_world = tau_d;
	return out;
}

CoupledAeroBodyResult solve_coupled_aero_body_6dof(
	std::span<const CoupledAeroSurfaceInput> surfaces,
	const math::DQuat &body_rot,
	const math::SimdQuat &inertia_rot,
	const math::SimdDVec3 &body_vel,
	const math::SimdDVec3 &body_omega,
	double inv_mass,
	const math::SimdVec3 &inv_inertia_diag,
	uint8_t dof_mask,
	double dt,
	std::span<CoupledAeroSurfaceReaction> out_reactions) noexcept {
	CoupledAeroBodyResult result{};
	for (CoupledAeroSurfaceReaction &r : out_reactions) {
		r = CoupledAeroSurfaceReaction{};
	}
	if (surfaces.empty() || !std::isfinite(dt) || dt <= 0.0 ||
	    !body_rot.is_finite() || !inertia_rot.is_finite() || !body_vel.is_finite() || !body_omega.is_finite()) {
		return result;
	}

	double k_mob[6][6] = {};
	build_mobility_6x6(inv_mass, inv_inertia_diag, body_rot, inertia_rot, dof_mask, k_mob);

	const double q0[6] = {
		body_vel.x(), body_vel.y(), body_vel.z(),
		body_omega.x(), body_omega.y(), body_omega.z(),
	};
	double g_tot[6][6] = {};
	double g_sym[6][6] = {};
	double rhs_wrench[6] = {};

	SurfaceOperator3x3 cache[kSurfaceCacheCap]{};
	uint32_t active_count = 0u;
	bool has_active_control = false, has_shear = false, has_passive_cm0 = false, first_active = true;
	math::SimdDVec3 ref_fluid_vel = math::SimdDVec3::zero(), tau_cm_static_sum = math::SimdDVec3::zero();
	for (size_t i = 0u; i < surfaces.size(); ++i) {
		const CoupledAeroSurfaceInput &in = surfaces[i];
		if (!std::isfinite(in.exposure) || in.exposure <= 0.0f || !std::isfinite(in.rho) || in.rho <= 0.0) {
			continue;
		}
		const double rho_eff = in.rho * static_cast<double>(in.exposure);
		const FluidSurfaceRawEval raw = evaluate_fluid_surface_raw(
			in.spec, body_rot, body_vel, body_omega, in.fluid_vel, rho_eff, in.speed_of_sound);
		result.max_q_dyn = std::max(result.max_q_dyn, raw.q_dyn);
		SurfaceOperator3x3 op_local{};
		SurfaceOperator3x3 &op = (i < kSurfaceCacheCap) ? cache[i] : op_local;
		fill_surface_operator(in, raw, op);
		++active_count;
		if (std::isfinite(in.spec.control_deflection_rad) && in.spec.control_deflection_rad != 0.0f) {
			has_active_control = true;
		} else if (op.torque_cm_static.length_sq() > 0.0) {
			has_passive_cm0 = true;
		}
		if (first_active) {
			ref_fluid_vel = in.fluid_vel;
			first_active = false;
		} else if ((in.fluid_vel - ref_fluid_vel).length_sq() > 1.0e-8) {
			has_shear = true;
		}
		tau_cm_static_sum += op.torque_cm_static;

		assemble_bt_m_b(op.a, op.r_cp, g_tot);
		assemble_bt_m_b(op.d, op.r_cp, g_sym);
		if (op.cmq_damp_coeff > 0.0) {
			const double es[3] = {op.span_dir.x(), op.span_dir.y(), op.span_dir.z()};
			for (int r = 0; r < 3; ++r)
				for (int c = 0; c < 3; ++c) {
					const double d_w = op.cmq_damp_coeff * es[r] * es[c];
					g_tot[3 + r][3 + c] -= d_w;
					g_sym[3 + r][3 + c] += d_w;
				}
		}

		const math::SimdDVec3 u0 = (body_vel + math::SimdDVec3::cross(body_omega, op.r_cp)) - op.fluid_vel;
		const math::SimdDVec3 f0 = mul_3x3(op.a, u0);
		const math::SimdDVec3 tau_cmq0 = op.span_dir * (-op.cmq_damp_coeff * math::SimdDVec3::dot(body_omega, op.span_dir));
		const math::SimdDVec3 tau0 = math::SimdDVec3::cross(op.r_cp, f0) + op.torque_cm_static + tau_cmq0;
		rhs_wrench[0] += f0.x(); rhs_wrench[1] += f0.y(); rhs_wrench[2] += f0.z();
		rhs_wrench[3] += tau0.x(); rhs_wrench[4] += tau0.y(); rhs_wrench[5] += tau0.z();
	}
	if (active_count == 0u) return result;

	// Generalized theta in [0.5, 1.0]: exact midpoint Cayley rotation (0.5) when non-stiff,
	// smoothly rising toward backward Euler when drag is stiff so drag never flips sign while
	// keeping E(q1) - E(q0) = -h * q_theta^T G_sym q_theta - (theta - 0.5) * dq^T M dq <= 0.
	double tr_k_gsym = 0.0;
	for (int r = 0; r < 6; ++r)
		for (int c = 0; c < 6; ++c) tr_k_gsym += k_mob[r][c] * g_sym[c][r];
	const double lambda_bound = (std::isfinite(tr_k_gsym) && tr_k_gsym > 0.0) ? (dt * tr_k_gsym) : 0.0;
	const double theta = (lambda_bound > 1.0) ? std::clamp(1.0 - 0.5 / lambda_bound, 0.5, 1.0) : 0.5;

	double m_lhs[6][6] = {}, m_lhs_saved[6][6] = {}, rhs[6] = {}, rhs_saved[6] = {};
	for (int r = 0; r < 6; ++r) {
		double rw_sum = 0.0;
		for (int c = 0; c < 6; ++c) {
			double kg = 0.0;
			for (int k = 0; k < 6; ++k) kg += k_mob[r][k] * g_tot[k][c];
			m_lhs[r][c] = m_lhs_saved[r][c] = ((r == c) ? 1.0 : 0.0) - (theta * dt) * kg;
			rw_sum += k_mob[r][c] * rhs_wrench[c];
		}
		rhs[r] = rhs_saved[r] = dt * rw_sum;
	}

	double dq[6] = {};
	if (!solve_linear_6x6(m_lhs, rhs, dq)) return result;

	auto eval_equiv = [&](bool omit_cm0, bool write_reactions, math::SimdDVec3 &out_f, math::SimdDVec3 &out_tau) noexcept {
		const math::SimdDVec3 v_theta(q0[0] + theta * dq[0], q0[1] + theta * dq[1], q0[2] + theta * dq[2]);
		const math::SimdDVec3 w_theta(q0[3] + theta * dq[3], q0[4] + theta * dq[4], q0[5] + theta * dq[5]);
		out_f = math::SimdDVec3::zero();
		out_tau = math::SimdDVec3::zero();
		for (size_t i = 0u; i < surfaces.size(); ++i) {
			const CoupledAeroSurfaceInput &in = surfaces[i];
			if (!std::isfinite(in.exposure) || in.exposure <= 0.0f || !std::isfinite(in.rho) || in.rho <= 0.0) {
				continue;
			}
			SurfaceOperator3x3 op_local{};
			const SurfaceOperator3x3 *op = nullptr;
			if (i < kSurfaceCacheCap) {
				op = &cache[i];
			} else {
				const double rho_eff = in.rho * static_cast<double>(in.exposure);
				const FluidSurfaceRawEval raw = evaluate_fluid_surface_raw(
					in.spec, body_rot, body_vel, body_omega, in.fluid_vel, rho_eff, in.speed_of_sound);
				fill_surface_operator(in, raw, op_local);
				op = &op_local;
			}
			const math::SimdDVec3 u_theta = (v_theta + math::SimdDVec3::cross(w_theta, op->r_cp)) - op->fluid_vel;
			const math::SimdDVec3 f_i = mul_3x3(op->a, u_theta);
			const math::SimdDVec3 tau_cmq_i = op->span_dir * (-op->cmq_damp_coeff * math::SimdDVec3::dot(w_theta, op->span_dir));
			out_f += f_i;
			out_tau += math::SimdDVec3::cross(op->r_cp, f_i) + (omit_cm0 ? math::SimdDVec3::zero() : op->torque_cm_static) + tau_cmq_i;
			if (write_reactions && i < out_reactions.size()) {
				out_reactions[i] = CoupledAeroSurfaceReaction{
					op->local_cp, f_i, op->cl, op->cd, op->aoa_rad, op->q_dyn,
				};
			}
		}
	};

	math::SimdDVec3 f_equiv = math::SimdDVec3::zero(), tau_equiv = math::SimdDVec3::zero();
	const bool check_passive_cm0 = !has_active_control && !has_shear && has_passive_cm0;
	eval_equiv(false, !check_passive_cm0, f_equiv, tau_equiv);
	if (check_passive_cm0) {
		const math::SimdDVec3 u0_rel = body_vel - ref_fluid_vel;
		const double q_rel0[6] = {u0_rel.x(), u0_rel.y(), u0_rel.z(), body_omega.x(), body_omega.y(), body_omega.z()};
		const double wrench_eq[6] = {f_equiv.x(), f_equiv.y(), f_equiv.z(), tau_equiv.x(), tau_equiv.y(), tau_equiv.z()};
		double dE = 0.0;
		for (int r = 0; r < 6; ++r) dE += dt * (q_rel0[r] + 0.5 * dq[r]) * wrench_eq[r];
		if (!std::isfinite(dE) || dE > 0.0) {
			const double cm_vec[3] = {tau_cm_static_sum.x(), tau_cm_static_sum.y(), tau_cm_static_sum.z()};
			double rhs_no_cm0[6] = {}, dq2[6] = {};
			for (int r = 0; r < 6; ++r) {
				double cm_k = 0.0;
				for (int c = 0; c < 3; ++c) cm_k += k_mob[r][3 + c] * cm_vec[c];
				rhs_no_cm0[r] = rhs_saved[r] - dt * cm_k;
			}
			if (!solve_linear_6x6(m_lhs_saved, rhs_no_cm0, dq2)) return result;
			for (int r = 0; r < 6; ++r) dq[r] = dq2[r];
			eval_equiv(true, true, f_equiv, tau_equiv);
		} else {
			eval_equiv(false, true, f_equiv, tau_equiv);
		}
	}
	if (f_equiv.is_finite() && tau_equiv.is_finite()) {
		result.equiv_force_world = f_equiv;
		result.equiv_torque_world = tau_equiv;
	}
	return result;
}

} // namespace boil::fluid

// Boil Physics Engine — Layer 5 Extended Joints (SwingTwist, SixDof, Gear, RackAndPinion, Pulley, Path)
// SPDX-License-Identifier: MIT

#include "L5_domains/rigid/constraint_solver.hpp"

#include <algorithm>
#include <cmath>

namespace boil::rigid {

namespace {

constexpr float kMassEps = 1.0e-12f;
constexpr float kLenEps = 1.0e-6f;
constexpr float kInfLambda = 1.0e30f;

using math::SimdQuat;
using math::SimdVec3;
using matter::LocalSolverBody;

/// Decomposes unit quaternion `q = q_swing * q_twist` around unit `twist_axis` (in reference frame).
void swing_twist_decompose(const SimdQuat &q_in, const SimdVec3 &twist_axis, SimdQuat &out_swing, SimdQuat &out_twist) noexcept {
	const SimdQuat q = (q_in.w() < 0.0f) ? SimdQuat(-q_in.x(), -q_in.y(), -q_in.z(), -q_in.w()) : q_in;
	const SimdVec3 p = twist_axis * SimdVec3::dot(q.imaginary(), twist_axis);
	const SimdQuat twist_raw(p.x(), p.y(), p.z(), q.w());
	out_twist = (twist_raw.length_sq() > 1.0e-12f) ? twist_raw.normalized() : SimdQuat::identity();
	if (out_twist.w() < 0.0f) out_twist = SimdQuat(-out_twist.x(), -out_twist.y(), -out_twist.z(), -out_twist.w());
	out_swing = (q * out_twist.conjugate()).normalized_or_identity();
	if (out_swing.w() < 0.0f) out_swing = SimdQuat(-out_swing.x(), -out_swing.y(), -out_swing.z(), -out_swing.w());
}

/// Computes elliptical swing-cone violation in `(swing_y, swing_z)` angle space; returns world axis and error (> 0).
bool evaluate_swing_cone(
	const SimdQuat &q_swing, const SimdQuat &q_ref_world, const SimdVec3 &ref_y, const SimdVec3 &ref_z,
	float half_y, float half_z, SimdVec3 &out_world_axis, float &out_error) noexcept {
	SimdVec3 s_axis;
	float s_angle = 0.0f;
	q_swing.to_axis_angle(s_axis, s_angle);
	const SimdVec3 s_vec = s_axis * s_angle;
	const float sy = SimdVec3::dot(s_vec, ref_y), sz = SimdVec3::dot(s_vec, ref_z);
	const float hy = std::max(0.0f, half_y), hz = std::max(0.0f, half_z);
	if (hy <= kLenEps && hz <= kLenEps) {
		if (s_angle <= kLenEps) return false;
		out_world_axis = q_ref_world.rotate(s_axis); out_error = s_angle; return true;
	}
	if (hy <= kLenEps) {
		if (std::abs(sy) > kLenEps) {
			out_world_axis = q_ref_world.rotate(ref_y * ((sy >= 0.0f) ? 1.0f : -1.0f));
			out_error = std::abs(sy);
			return true;
		}
		if (std::abs(sz) > hz) {
			out_world_axis = q_ref_world.rotate(ref_z * ((sz >= 0.0f) ? 1.0f : -1.0f));
			out_error = std::abs(sz) - hz;
			return true;
		}
		return false;
	}
	if (hz <= kLenEps) {
		if (std::abs(sz) > kLenEps) {
			out_world_axis = q_ref_world.rotate(ref_z * ((sz >= 0.0f) ? 1.0f : -1.0f));
			out_error = std::abs(sz);
			return true;
		}
		if (std::abs(sy) > hy) {
			out_world_axis = q_ref_world.rotate(ref_y * ((sy >= 0.0f) ? 1.0f : -1.0f));
			out_error = std::abs(sy) - hy;
			return true;
		}
		return false;
	}
	const float e_sq = (sy / hy) * (sy / hy) + (sz / hz) * (sz / hz);
	if (e_sq < 1.0f) return false;
	const float gx = sy / (hy * hy), gz = sz / (hz * hz), g_len = std::sqrt(gx * gx + gz * gz);
	if (g_len <= kLenEps) return false;
	const float un_y = gx / g_len, un_z = gz / g_len;
	out_world_axis = q_ref_world.rotate((ref_y * un_y + ref_z * un_z).normalized_or(ref_y));
	out_error = (1.0f - 1.0f / std::sqrt(e_sq)) * (sy * un_y + sz * un_z);
	return out_error >= 0.0f;
}

void compute_sixdof_angles(const LocalSolverBody &a, const LocalSolverBody &b, const SimdQuat &ref_rel_rot, const SimdVec3 basis[3], float out[3]) noexcept {
	SimdQuat q_err = b.rot * (a.rot * ref_rel_rot).conjugate();
	if (q_err.w() < 0.0f) q_err = SimdQuat(-q_err.x(), -q_err.y(), -q_err.z(), -q_err.w());
	SimdVec3 axis;
	float angle = 0.0f;
	q_err.to_axis_angle(axis, angle);
	const SimdVec3 rv = axis * angle;
	for (uint32_t i = 0u; i < 3u; ++i) out[i] = SimdVec3::dot(rv, basis[i]);
}

void setup_swing_twist(const LocalSolverBody &a, const LocalSolverBody &b, ConstraintEntry &e, float dt) noexcept {
	e.point.calculate_constraint_properties(a, a.rot.rotate(e.desc.local_pos_a), b, b.rot.rotate(e.desc.local_pos_b));
	// q_ref = a.rot * ref_rel_rot is B's rest orientation, so q_ref^-1 * b.rot lives in B's rest frame
	// where the twist axis is local_axis_b (which maps to local_axis_a via ref_rel_rot).
	SimdVec3 ref_x, ref_y, ref_z;
	detail::build_basis(e.desc.local_axis_b, e.desc.local_normal_b, ref_x, ref_y, ref_z);
	const SimdQuat q_ref = (a.rot * e.desc.ref_rel_rot).normalized();
	SimdQuat q_swing, q_twist;
	swing_twist_decompose(q_ref.conjugate() * b.rot, ref_x, q_swing, q_twist);
	const float twist_angle = 2.0f * std::atan2(SimdVec3::dot(q_twist.imaginary(), ref_x), q_twist.w());
	const SimdVec3 w_twist = b.rot.rotate(e.desc.local_axis_b).normalized_or(q_ref.rotate(ref_x));
	if (e.desc.enable_limits) {
		const float hy = std::max(0.0f, e.desc.min_limit), hz = std::max(0.0f, e.desc.max_limit);
		SimdVec3 s_axis;
		float s_angle = 0.0f;
		q_swing.to_axis_angle(s_axis, s_angle);
		const SimdVec3 s_vec = s_axis * s_angle;
		const float sy = SimdVec3::dot(s_vec, ref_y), sz = SimdVec3::dot(s_vec, ref_z);
		if (hy <= kLenEps && hz <= kLenEps) {
			e.angular[0].calculate_constraint_properties(a, b, q_ref.rotate(ref_y)); e.angular[0].min_lambda = -kInfLambda; e.angular[0].max_lambda = kInfLambda;
			e.angular[1].calculate_constraint_properties(a, b, q_ref.rotate(ref_z)); e.angular[1].min_lambda = -kInfLambda; e.angular[1].max_lambda = kInfLambda;
		} else if (hy <= kLenEps) {
			e.angular[0].calculate_constraint_properties(a, b, q_ref.rotate(ref_y)); e.angular[0].min_lambda = -kInfLambda; e.angular[0].max_lambda = kInfLambda;
			detail::setup_limit_angle(e.angular[1], a, b, q_ref.rotate(ref_z), sz, -hz, hz);
		} else if (hz <= kLenEps) {
			e.angular[0].calculate_constraint_properties(a, b, q_ref.rotate(ref_z)); e.angular[0].min_lambda = -kInfLambda; e.angular[0].max_lambda = kInfLambda;
			detail::setup_limit_angle(e.angular[1], a, b, q_ref.rotate(ref_y), sy, -hy, hy);
		} else {
			e.angular[1].deactivate();
			SimdVec3 swing_axis;
			float swing_err = 0.0f;
			if (evaluate_swing_cone(q_swing, q_ref, ref_y, ref_z, hy, hz, swing_axis, swing_err)) {
				e.angular[0].calculate_constraint_properties(a, b, swing_axis);
				e.angular[0].min_lambda = -kInfLambda; e.angular[0].max_lambda = 0.0f;
			} else {
				e.angular[0].deactivate();
			}
		}
		detail::setup_limit_angle(e.angular[2], a, b, w_twist, twist_angle, e.desc.twist_min, e.desc.twist_max);
	} else { e.angular[0].deactivate(); e.angular[1].deactivate(); e.angular[2].deactivate(); }
	if (e.desc.motor.is_active()) e.motor_angular.calculate_motor_properties(a, b, w_twist, dt, detail::wrap_angle(twist_angle - e.desc.motor.target_position), e.desc.motor);
	else e.motor_angular.deactivate();
	if (e.desc.secondary_motor.is_active()) {
		SimdVec3 s_axis;
		float s_angle = 0.0f;
		q_swing.to_axis_angle(s_axis, s_angle);
		const SimdVec3 s_vec = s_axis * s_angle;
		const float sy = SimdVec3::dot(s_vec, ref_y), sz = SimdVec3::dot(s_vec, ref_z);
		const SimdVec3 wy = q_ref.rotate(ref_y), wz = q_ref.rotate(ref_z);
		MotorSettings m_z = e.desc.secondary_motor;
		m_z.target_velocity = 0.0f;
		if (e.desc.secondary_motor.mode == MotorMode::Velocity) {
			e.secondary_motor_angular.calculate_motor_properties(a, b, wy, dt, 0.0f, e.desc.secondary_motor);
			e.secondary_motor_angular_z.calculate_motor_properties(a, b, wz, dt, 0.0f, m_z);
		} else {
			e.secondary_motor_angular.calculate_motor_properties(a, b, wy, dt, sy - e.desc.secondary_motor.target_position, e.desc.secondary_motor);
			e.secondary_motor_angular_z.calculate_motor_properties(a, b, wz, dt, sz, m_z);
		}
	} else {
		e.secondary_motor_angular.deactivate();
		e.secondary_motor_angular_z.deactivate();
	}
}

void setup_sixdof(const LocalSolverBody &a, const LocalSolverBody &b, ConstraintEntry &e, float dt) noexcept {
	const SimdVec3 r1 = a.rot.rotate(e.desc.local_pos_a), r2 = b.rot.rotate(e.desc.local_pos_b);
	const SimdVec3 u = (b.pos + r2) - (a.pos + r1), r1u = r1 + u;
	SimdVec3 basis[3];
	detail::build_basis(a.rot.rotate(e.desc.local_axis_a), a.rot.rotate(e.desc.local_normal_a), basis[0], basis[1], basis[2]);
	e.motor_linear.deactivate(); e.motor_angular.deactivate();
	bool lin_motor = false, ang_motor = false;
	for (uint32_t i = 0u; i < 3u; ++i) {
		const uint8_t bit = static_cast<uint8_t>(1u << i);
		const bool locked = (e.desc.dof_locked_mask & bit) != 0u;
		const bool limited = (e.desc.dof_limited_mask & bit) != 0u;
		const float pos = SimdVec3::dot(u, basis[i]);
		if (locked) { e.linear[i].calculate_constraint_properties(a, r1u, b, r2, basis[i]); e.linear[i].min_lambda = -kInfLambda; e.linear[i].max_lambda = kInfLambda; }
		else if (limited) detail::setup_limit_axis(e.linear[i], a, r1u, b, r2, basis[i], pos, e.desc.dof_min[i], e.desc.dof_max[i]);
		else e.linear[i].deactivate();
		if (!locked && !lin_motor && e.desc.motor.is_active()) {
			e.motor_linear.calculate_motor_properties(a, r1u, b, r2, basis[i], dt, pos - e.desc.motor.target_position, e.desc.motor);
			lin_motor = true;
		}
	}
	float angles[3] = {0.0f, 0.0f, 0.0f};
	compute_sixdof_angles(a, b, e.desc.ref_rel_rot, basis, angles);
	for (uint32_t i = 0u; i < 3u; ++i) {
		const uint8_t bit = static_cast<uint8_t>(1u << (i + 3u));
		const bool locked = (e.desc.dof_locked_mask & bit) != 0u;
		const bool limited = (e.desc.dof_limited_mask & bit) != 0u;
		if (locked) { e.angular[i].calculate_constraint_properties(a, b, basis[i]); e.angular[i].min_lambda = -kInfLambda; e.angular[i].max_lambda = kInfLambda; }
		else if (limited) detail::setup_limit_angle(e.angular[i], a, b, basis[i], angles[i], e.desc.dof_min[i + 3u], e.desc.dof_max[i + 3u]);
		else e.angular[i].deactivate();
		if (!locked && !ang_motor) {
			if (e.desc.secondary_motor.is_active()) {
				e.motor_angular.calculate_motor_properties(a, b, basis[i], dt, detail::wrap_angle(angles[i] - e.desc.secondary_motor.target_position), e.desc.secondary_motor);
				ang_motor = true;
			} else if (!lin_motor && e.desc.motor.is_active()) {
				e.motor_angular.calculate_motor_properties(a, b, basis[i], dt, detail::wrap_angle(angles[i] - e.desc.motor.target_position), e.desc.motor);
				ang_motor = true;
			}
		}
	}
}

void setup_pulley(const LocalSolverBody &a, const LocalSolverBody &b, ConstraintEntry &e) noexcept {
	const SimdVec3 r1 = a.rot.rotate(e.desc.local_pos_a), r2 = b.rot.rotate(e.desc.local_pos_b);
	const SimdVec3 va = (a.pos + r1) - e.desc.fixed_point_a, vb = (b.pos + r2) - e.desc.fixed_point_b;
	const float la = va.length(), lb = vb.length();
	const SimdVec3 da = (la > kLenEps) ? (va / la) : SimdVec3::unit_y();
	const SimdVec3 db = (lb > kLenEps) ? (vb / lb) : SimdVec3::unit_y();
	const float total = la + e.desc.ratio * lb;
	if (!e.initialized) { e.cached_length = (e.desc.max_limit > 0.0f) ? e.desc.max_limit : total; e.initialized = true; }
	const float target_max = (e.desc.max_limit > 0.0f) ? e.desc.max_limit : e.cached_length;
	float min_l = -kInfLambda, max_l = kInfLambda;
	if (e.desc.enable_limits && e.desc.min_limit < target_max) {
		if (total >= target_max) max_l = 0.0f;
		else if (e.desc.min_limit > 0.0f && total <= e.desc.min_limit) min_l = 0.0f;
		else { e.dual.deactivate(); return; }
	}
	e.dual.calculate_constraint_properties(a, da, SimdVec3::cross(r1, da), b, db * e.desc.ratio, SimdVec3::cross(r2, db) * e.desc.ratio);
	e.dual.min_lambda = min_l; e.dual.max_lambda = max_l;
}

void setup_path(const LocalSolverBody &a, const LocalSolverBody &b, ConstraintEntry &e, float dt) noexcept {
	const SimdVec3 wp0 = a.pos + a.rot.rotate(e.desc.path_p0), wp1 = a.pos + a.rot.rotate(e.desc.path_p1);
	const SimdVec3 r2 = b.rot.rotate(e.desc.local_pos_b), pb = b.pos + r2, r1u = pb - a.pos;
	if (!e.desc.path_is_arc) {
		const SimdVec3 seg = wp1 - wp0;
		const float seg_len = seg.length();
		SimdVec3 tangent, n1, n2;
		detail::build_basis((seg_len > kLenEps) ? seg : a.rot.rotate(e.desc.local_axis_a), a.rot.rotate(e.desc.local_normal_a), tangent, n1, n2);
		e.linear[0].calculate_constraint_properties(a, r1u, b, r2, n1);
		e.linear[0].min_lambda = -kInfLambda; e.linear[0].max_lambda = kInfLambda;
		e.linear[1].calculate_constraint_properties(a, r1u, b, r2, n2);
		e.linear[1].min_lambda = -kInfLambda; e.linear[1].max_lambda = kInfLambda;
		const float s = SimdVec3::dot(pb - wp0, tangent);
		if (e.desc.enable_limits) {
			const bool custom = e.desc.min_limit < e.desc.max_limit;
			detail::setup_limit_axis(e.linear[2], a, r1u, b, r2, tangent, s, custom ? e.desc.min_limit : 0.0f, custom ? e.desc.max_limit : seg_len);
		} else e.linear[2].deactivate();
		if (e.desc.motor.is_active()) e.motor_linear.calculate_motor_properties(a, r1u, b, r2, tangent, dt, s - e.desc.motor.target_position, e.desc.motor);
		else if (e.desc.spring.is_soft()) e.motor_linear.calculate_spring_properties(a, r1u, b, r2, tangent, dt, s - 0.5f * (e.desc.min_limit + e.desc.max_limit), e.desc.spring);
		else e.motor_linear.deactivate();
		return;
	}
	const SimdVec3 plane_n = a.rot.rotate(e.desc.local_axis_a).normalized_or(SimdVec3::unit_y());
	const SimdVec3 s_vec = wp1 - wp0, s_plane = s_vec - plane_n * SimdVec3::dot(s_vec, plane_n);
	const float radius = s_plane.length();
	const SimdVec3 ref_dir = (radius > kLenEps) ? (s_plane / radius) : plane_n.perpendicular();
	const SimdVec3 delta = pb - wp0, radial = delta - plane_n * SimdVec3::dot(delta, plane_n);
	const float cur_r = radial.length();
	const SimdVec3 r_dir = (cur_r > kLenEps) ? (radial / cur_r) : ref_dir;
	const SimdVec3 tangent = SimdVec3::cross(plane_n, r_dir).normalized_or(ref_dir);
	e.linear[0].calculate_constraint_properties(a, r1u, b, r2, plane_n);
	e.linear[0].min_lambda = -kInfLambda; e.linear[0].max_lambda = kInfLambda;
	e.linear[1].calculate_constraint_properties(a, r1u, b, r2, r_dir);
	e.linear[1].min_lambda = -kInfLambda; e.linear[1].max_lambda = kInfLambda;
	const float raw_theta = detail::signed_angle(ref_dir, r_dir, plane_n);
	const float theta = detail::unwrap_angle(e, raw_theta, e.desc.enable_limits, e.desc.min_limit, e.desc.max_limit);
	if (e.desc.enable_limits) detail::setup_limit_axis(e.linear[2], a, r1u, b, r2, tangent, theta, e.desc.min_limit, e.desc.max_limit);
	else e.linear[2].deactivate();
	if (e.desc.motor.is_active()) {
		const bool bounded = e.desc.enable_limits && e.desc.min_limit < e.desc.max_limit;
		const float err = bounded ? (theta - e.desc.motor.target_position) : detail::wrap_angle(theta - e.desc.motor.target_position);
		e.motor_linear.calculate_motor_properties(a, r1u, b, r2, tangent, dt, err * radius, e.desc.motor);
	} else e.motor_linear.deactivate();
}

void solve_pulley_position(LocalSolverBody &a, LocalSolverBody &b, ConstraintEntry &e, float baumgarte) noexcept {
	const SimdVec3 r1 = a.rot.rotate(e.desc.local_pos_a), r2 = b.rot.rotate(e.desc.local_pos_b);
	const SimdVec3 va = (a.pos + r1) - e.desc.fixed_point_a, vb = (b.pos + r2) - e.desc.fixed_point_b;
	const float la = va.length(), lb = vb.length();
	const SimdVec3 da = (la > kLenEps) ? (va / la) : SimdVec3::unit_y();
	const SimdVec3 db = (lb > kLenEps) ? (vb / lb) : SimdVec3::unit_y();
	const float total = la + e.desc.ratio * lb;
	const float target_max = (e.desc.max_limit > 0.0f) ? e.desc.max_limit : e.cached_length;
	float c_err = total - target_max;
	if (e.desc.enable_limits && e.desc.min_limit < target_max) {
		if (total > target_max) c_err = total - target_max;
		else if (e.desc.min_limit > 0.0f && total < e.desc.min_limit) c_err = total - e.desc.min_limit;
		else return;
	}
	if (std::abs(c_err) <= 1.0e-7f) return;
	DualAxisConstraintPart tmp{};
	tmp.calculate_constraint_properties(a, da, SimdVec3::cross(r1, da), b, db * e.desc.ratio, SimdVec3::cross(r2, db) * e.desc.ratio);
	if (!tmp.is_active()) return;
	const float lambda = -baumgarte * c_err * tmp.inv_effective_mass;
	detail::apply_body_pos_delta(a, detail::mask_lin_dof(a, tmp.j_lin_a) * (a.inv_mass * lambda), tmp.inv_i1_j * lambda);
	detail::apply_body_pos_delta(b, detail::mask_lin_dof(b, tmp.j_lin_b) * (b.inv_mass * lambda), tmp.inv_i2_j * lambda);
}

} // namespace

void DualAxisConstraintPart::calculate_constraint_properties(
	const LocalSolverBody &a, const SimdVec3 &la, const SimdVec3 &aa,
	const LocalSolverBody &b, const SimdVec3 &lb, const SimdVec3 &ab) noexcept {
	j_lin_a = la; j_ang_a = aa; j_lin_b = lb; j_ang_b = ab;
	float k = 0.0f;
	inv_i1_j = a.is_dynamic() ? detail::effective_inv_inertia(a).transform_dir(aa) : SimdVec3::zero();
	inv_i2_j = b.is_dynamic() ? detail::effective_inv_inertia(b).transform_dir(ab) : SimdVec3::zero();
	if (a.is_dynamic()) k += detail::effective_inv_mass_axis(a, la) + SimdVec3::dot(aa, inv_i1_j);
	if (b.is_dynamic()) k += detail::effective_inv_mass_axis(b, lb) + SimdVec3::dot(ab, inv_i2_j);
	inv_effective_mass = (k > kMassEps) ? (1.0f / k) : 0.0f;
}

void DualAxisConstraintPart::warm_start(LocalSolverBody &a, LocalSolverBody &b, float scale) noexcept {
	total_lambda = std::clamp(total_lambda * scale, min_lambda, max_lambda);
	if (total_lambda == 0.0f) return;
	if (a.is_dynamic()) { a.vel += detail::mask_lin_dof(a, j_lin_a) * (a.inv_mass * total_lambda); a.omega += inv_i1_j * total_lambda; }
	if (b.is_dynamic()) { b.vel += detail::mask_lin_dof(b, j_lin_b) * (b.inv_mass * total_lambda); b.omega += inv_i2_j * total_lambda; }
}

bool DualAxisConstraintPart::solve_velocity(LocalSolverBody &a, LocalSolverBody &b) noexcept {
	const float jv = SimdVec3::dot(j_lin_a, a.vel) + SimdVec3::dot(j_ang_a, a.omega) + SimdVec3::dot(j_lin_b, b.vel) + SimdVec3::dot(j_ang_b, b.omega);
	const float old_l = total_lambda;
	total_lambda = std::clamp(old_l - inv_effective_mass * jv, min_lambda, max_lambda);
	const float applied = total_lambda - old_l;
	if (applied == 0.0f) return false;
	if (a.is_dynamic()) { a.vel += detail::mask_lin_dof(a, j_lin_a) * (a.inv_mass * applied); a.omega += inv_i1_j * applied; }
	if (b.is_dynamic()) { b.vel += detail::mask_lin_dof(b, j_lin_b) * (b.inv_mass * applied); b.omega += inv_i2_j * applied; }
	return true;
}

namespace detail {

void setup_ext_constraint(const LocalSolverBody &a, const LocalSolverBody &b, ConstraintEntry &e, float dt) noexcept {
	switch (e.desc.kind) {
		case ConstraintKind::SwingTwist: setup_swing_twist(a, b, e, dt); break;
		case ConstraintKind::SixDof: setup_sixdof(a, b, e, dt); break;
		case ConstraintKind::Gear:
			// Enforces ratio * (omega_a . axis_a) + (omega_b . axis_b) = 0  =>  omega_b = -ratio * omega_a.
			e.dual.calculate_constraint_properties(a, SimdVec3::zero(), a.rot.rotate(e.desc.local_axis_a).normalized_or(SimdVec3::unit_z()) * e.desc.ratio, b, SimdVec3::zero(), b.rot.rotate(e.desc.local_axis_b).normalized_or(SimdVec3::unit_z()));
			e.dual.min_lambda = -kInfLambda; e.dual.max_lambda = kInfLambda;
			break;
		case ConstraintKind::RackAndPinion:
			// Enforces (v_a . axis_a) - ratio * (omega_b . axis_b) = 0  =>  v_rack = ratio * omega_pinion.
			e.dual.calculate_constraint_properties(a, a.rot.rotate(e.desc.local_axis_a).normalized_or(SimdVec3::unit_x()), SimdVec3::zero(), b, SimdVec3::zero(), b.rot.rotate(e.desc.local_axis_b).normalized_or(SimdVec3::unit_z()) * (-e.desc.ratio));
			e.dual.min_lambda = -kInfLambda; e.dual.max_lambda = kInfLambda;
			break;
		case ConstraintKind::Pulley: setup_pulley(a, b, e); break;
		case ConstraintKind::Path: setup_path(a, b, e, dt); break;
		default: break;
	}
}

void solve_ext_position(LocalSolverBody &a, LocalSolverBody &b, ConstraintEntry &e, float baumgarte) noexcept {
	switch (e.desc.kind) {
		case ConstraintKind::SwingTwist: {
			PointConstraintPart::solve_position(a, a.rot.rotate(e.desc.local_pos_a), b, b.rot.rotate(e.desc.local_pos_b), baumgarte);
			if (!e.desc.enable_limits) break;
			constexpr float kAngleSlop = 0.004f;
			SimdVec3 ref_x, ref_y, ref_z, swing_axis;
			build_basis(e.desc.local_axis_b, e.desc.local_normal_b, ref_x, ref_y, ref_z);
			SimdQuat q_ref = (a.rot * e.desc.ref_rel_rot).normalized(), q_swing, q_twist;
			swing_twist_decompose(q_ref.conjugate() * b.rot, ref_x, q_swing, q_twist);
			const float hy = std::max(0.0f, e.desc.min_limit), hz = std::max(0.0f, e.desc.max_limit);
			if (hy <= kLenEps || hz <= kLenEps) {
				SimdVec3 s_axis;
				float s_angle = 0.0f;
				q_swing.to_axis_angle(s_axis, s_angle);
				const SimdVec3 s_vec = s_axis * s_angle;
				const float sy = SimdVec3::dot(s_vec, ref_y), sz = SimdVec3::dot(s_vec, ref_z);
				const float eff_hy = (hy <= kLenEps) ? 0.0f : (hy + kAngleSlop);
				const float eff_hz = (hz <= kLenEps) ? 0.0f : (hz + kAngleSlop);
				solve_limit_angle_pos(a, b, q_ref.rotate(ref_y), sy, -eff_hy, eff_hy, baumgarte, false);
				solve_limit_angle_pos(a, b, q_ref.rotate(ref_z), sz, -eff_hz, eff_hz, baumgarte, false);
			} else {
				float swing_err = 0.0f;
				if (evaluate_swing_cone(q_swing, q_ref, ref_y, ref_z, hy, hz, swing_axis, swing_err) && swing_err > kAngleSlop)
					AngleConstraintPart::solve_position(a, b, swing_axis, swing_err - kAngleSlop, baumgarte);
			}
			q_ref = (a.rot * e.desc.ref_rel_rot).normalized();
			swing_twist_decompose(q_ref.conjugate() * b.rot, ref_x, q_swing, q_twist);
			const float twist_ang = 2.0f * std::atan2(SimdVec3::dot(q_twist.imaginary(), ref_x), q_twist.w());
			solve_limit_angle_pos(a, b, b.rot.rotate(e.desc.local_axis_b).normalized_or(q_ref.rotate(ref_x)), twist_ang, e.desc.twist_min - kAngleSlop, e.desc.twist_max + kAngleSlop, baumgarte, true);
			break;
		}
		case ConstraintKind::SixDof: {
			SimdVec3 basis[3];
			for (uint32_t i = 0u; i < 3u; ++i) {
				const uint8_t bit = static_cast<uint8_t>(1u << i);
				const bool locked = (e.desc.dof_locked_mask & bit) != 0u, limited = (e.desc.dof_limited_mask & bit) != 0u;
				if (!locked && !limited) continue;
				build_basis(a.rot.rotate(e.desc.local_axis_a), a.rot.rotate(e.desc.local_normal_a), basis[0], basis[1], basis[2]);
				const SimdVec3 r1 = a.rot.rotate(e.desc.local_pos_a), r2 = b.rot.rotate(e.desc.local_pos_b), u = (b.pos + r2) - (a.pos + r1);
				const float pos = SimdVec3::dot(u, basis[i]);
				if (locked) AxisConstraintPart::solve_position(a, r1 + u, b, r2, basis[i], pos, baumgarte);
				else solve_limit_axis_pos(a, r1 + u, b, r2, basis[i], pos, e.desc.dof_min[i], e.desc.dof_max[i], baumgarte);
			}
			for (uint32_t i = 0u; i < 3u; ++i) {
				const uint8_t bit = static_cast<uint8_t>(1u << (i + 3u));
				const bool locked = (e.desc.dof_locked_mask & bit) != 0u, limited = (e.desc.dof_limited_mask & bit) != 0u;
				if (!locked && !limited) continue;
				build_basis(a.rot.rotate(e.desc.local_axis_a), a.rot.rotate(e.desc.local_normal_a), basis[0], basis[1], basis[2]);
				float angles[3] = {0.0f, 0.0f, 0.0f};
				compute_sixdof_angles(a, b, e.desc.ref_rel_rot, basis, angles);
				if (locked) AngleConstraintPart::solve_position(a, b, basis[i], angles[i], baumgarte);
				else solve_limit_angle_pos(a, b, basis[i], angles[i], e.desc.dof_min[i + 3u], e.desc.dof_max[i + 3u], baumgarte, true);
			}
			break;
		}
		case ConstraintKind::Pulley: solve_pulley_position(a, b, e, baumgarte); break;
		case ConstraintKind::Path: {
			const SimdVec3 wp0 = a.pos + a.rot.rotate(e.desc.path_p0), wp1 = a.pos + a.rot.rotate(e.desc.path_p1);
			SimdVec3 r2 = b.rot.rotate(e.desc.local_pos_b), pb = b.pos + r2;
			if (!e.desc.path_is_arc) {
				const SimdVec3 seg = wp1 - wp0;
				const float seg_len = seg.length();
				SimdVec3 tangent, n1, n2;
				build_basis((seg_len > kLenEps) ? seg : a.rot.rotate(e.desc.local_axis_a), a.rot.rotate(e.desc.local_normal_a), tangent, n1, n2);
				AxisConstraintPart::solve_position(a, pb - a.pos, b, r2, n1, SimdVec3::dot(pb - wp0, n1), baumgarte);
				AxisConstraintPart::solve_position(a, pb - a.pos, b, r2, n2, SimdVec3::dot(pb - wp0, n2), baumgarte);
				if (e.desc.enable_limits) {
					r2 = b.rot.rotate(e.desc.local_pos_b); pb = b.pos + r2;
					const bool custom = e.desc.min_limit < e.desc.max_limit;
					solve_limit_axis_pos(a, pb - a.pos, b, r2, tangent, SimdVec3::dot(pb - wp0, tangent), custom ? e.desc.min_limit : 0.0f, custom ? e.desc.max_limit : seg_len, baumgarte);
				}
			} else {
				const SimdVec3 plane_n = a.rot.rotate(e.desc.local_axis_a).normalized_or(SimdVec3::unit_y());
				const SimdVec3 s_vec = wp1 - wp0, s_plane = s_vec - plane_n * SimdVec3::dot(s_vec, plane_n);
				const float radius = s_plane.length();
				const SimdVec3 ref_dir = (radius > kLenEps) ? (s_plane / radius) : plane_n.perpendicular();
				AxisConstraintPart::solve_position(a, pb - a.pos, b, r2, plane_n, SimdVec3::dot(pb - wp0, plane_n), baumgarte);
				r2 = b.rot.rotate(e.desc.local_pos_b); pb = b.pos + r2;
				const SimdVec3 rad = (pb - wp0) - plane_n * SimdVec3::dot(pb - wp0, plane_n);
				const float cur_r = rad.length();
				const SimdVec3 r_dir = (cur_r > kLenEps) ? (rad / cur_r) : ref_dir;
				AxisConstraintPart::solve_position(a, pb - a.pos, b, r2, r_dir, cur_r - radius, baumgarte);
				if (e.desc.enable_limits) {
					const SimdVec3 tangent = SimdVec3::cross(plane_n, r_dir).normalized_or(ref_dir);
					const float raw_theta = signed_angle(ref_dir, r_dir, plane_n);
					const float theta = unwrap_angle(e, raw_theta, true, e.desc.min_limit, e.desc.max_limit);
					if (e.desc.min_limit == e.desc.max_limit) AxisConstraintPart::solve_position(a, pb - a.pos, b, r2, tangent, wrap_angle(theta - e.desc.min_limit) * radius, baumgarte);
					else if (theta < e.desc.min_limit) AxisConstraintPart::solve_position(a, pb - a.pos, b, r2, tangent, (theta - e.desc.min_limit) * radius, baumgarte);
					else if (theta > e.desc.max_limit) AxisConstraintPart::solve_position(a, pb - a.pos, b, r2, tangent, (theta - e.desc.max_limit) * radius, baumgarte);
				}
			}
			break;
		}
		default: break;
	}
}

} // namespace detail

} // namespace boil::rigid

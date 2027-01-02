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

void build_sixdof_rot_frame(const LocalSolverBody &a, const LocalSolverBody &b, const ConstraintDesc &desc, const SimdVec3 basis[3], SimdVec3 out_axes[3], float out[3]) noexcept {
	for (uint32_t i = 0u; i < 3u; ++i) out_axes[i] = basis[i];
	SimdQuat q_err = b.rot * (a.rot * desc.ref_rel_rot).normalized().conjugate();
	if (q_err.w() < 0.0f) q_err = SimdQuat(-q_err.x(), -q_err.y(), -q_err.z(), -q_err.w());
	const uint8_t rot_locked = static_cast<uint8_t>((desc.dof_locked_mask >> 3u) & 0x7u);
	const uint8_t rot_lim = (desc.enable_limits || desc.dof_limited_mask != 0u) ? static_cast<uint8_t>(((desc.dof_limited_mask >> 3u) & 0x7u) & ~rot_locked) : 0u;
	uint32_t free_n = 0u, lock_n = 0u, lim_n = 0u, free_i = 0u, lock_i = 0u, lim_i = 0u, con_i = 0u;
	for (uint32_t i = 0u; i < 3u; ++i) {
		const uint8_t bit = static_cast<uint8_t>(1u << i);
		if ((rot_locked & bit) != 0u) { ++lock_n; lock_i = i; con_i = i; }
		else if ((rot_lim & bit) != 0u) { ++lim_n; lim_i = i; con_i = i; }
		else { ++free_n; free_i = i; }
	}
	if (free_n == 1u && lock_n == 1u && lim_n == 1u) {
		// Steered + spinning wheel frame: a_u tracks B's spin axle, a_s is A's kingpin steer axis, a_c ⟂ both.
		const uint32_t u = free_i, s = lim_i, c = lock_i;
		const SimdVec3 a_u = q_err.rotate(basis[u]).normalized_or(basis[u]), a_s = basis[s];
		const float sign = (((u + 1u) % 3u) == s) ? 1.0f : -1.0f;
		const SimdVec3 raw_c = SimdVec3::cross(a_u, a_s) * sign;
		out_axes[u] = a_u; out_axes[s] = a_s; out_axes[c] = (raw_c.length_sq() > 1.0e-6f) ? raw_c.normalized() : basis[c];
		out[c] = sign * std::asin(std::clamp(SimdVec3::dot(a_u, a_s), -1.0f, 1.0f));
		const SimdVec3 proj = a_u - a_s * SimdVec3::dot(a_u, a_s);
		out[s] = (proj.length_sq() > 1.0e-6f) ? std::atan2(SimdVec3::dot(proj, SimdVec3::cross(a_s, basis[u])), SimdVec3::dot(proj, basis[u])) : 0.0f;
		SimdQuat q_spin = SimdQuat::from_axis_angle(a_s, -out[s]) * q_err;
		if (q_spin.w() < 0.0f) q_spin = SimdQuat(-q_spin.x(), -q_spin.y(), -q_spin.z(), -q_spin.w());
		out[u] = 2.0f * std::atan2(SimdVec3::dot(q_spin.imaginary(), basis[u]), q_spin.w());
		return;
	}
	if (free_n == 1u || free_n == 2u) {
		const uint32_t t_idx = (free_n == 1u) ? free_i : con_i;
		SimdQuat q_swing, q_twist; swing_twist_decompose(q_err, basis[t_idx], q_swing, q_twist);
		SimdVec3 s_axis; float s_angle = 0.0f; q_swing.to_axis_angle(s_axis, s_angle);
		const SimdVec3 s_vec = s_axis * s_angle;
		for (uint32_t i = 0u; i < 3u; ++i)
			out[i] = (i == t_idx) ? (2.0f * std::atan2(SimdVec3::dot(q_twist.imaginary(), basis[t_idx]), q_twist.w())) : SimdVec3::dot(s_vec, basis[i]);
		return;
	}
	SimdVec3 axis; float angle = 0.0f; q_err.to_axis_angle(axis, angle);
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
	const bool has_explicit_lin = (e.desc.dof_motor_mask & 0x07u) != 0u;
	const bool has_explicit_ang = (e.desc.dof_motor_mask & 0x38u) != 0u;
	bool lin_motor = false, ang_motor = false;
	for (uint32_t i = 0u; i < 3u; ++i) {
		const uint8_t bit = static_cast<uint8_t>(1u << i);
		const bool locked = (e.desc.dof_locked_mask & bit) != 0u;
		const bool limited = (e.desc.dof_limited_mask & bit) != 0u;
		const float pos = SimdVec3::dot(u, basis[i]);
		if (locked) { e.linear[i].calculate_constraint_properties(a, r1u, b, r2, basis[i]); e.linear[i].min_lambda = -kInfLambda; e.linear[i].max_lambda = kInfLambda; }
		else if (limited) detail::setup_limit_axis(e.linear[i], a, r1u, b, r2, basis[i], pos, e.desc.dof_min[i], e.desc.dof_max[i]);
		else e.linear[i].deactivate();
		AxisConstraintPart &mp = (i == 0u) ? e.motor_linear : e.motor_linear_extra[i - 1u];
		bool mp_active = false;
		if (!locked) {
			if ((e.desc.dof_motor_mask & bit) != 0u) {
				if (e.desc.dof_motors[i].is_active()) {
					mp.calculate_motor_properties(a, r1u, b, r2, basis[i], dt, pos - e.desc.dof_motors[i].target_position, e.desc.dof_motors[i]);
					lin_motor = mp_active = true;
				}
			} else if (!has_explicit_lin && !lin_motor && e.desc.motor.is_active()) {
				mp.calculate_motor_properties(a, r1u, b, r2, basis[i], dt, pos - e.desc.motor.target_position, e.desc.motor);
				lin_motor = mp_active = true;
			}
		}
		if (!mp_active) mp.deactivate();
	}
	SimdVec3 axes[3]; float angles[3] = {0.0f, 0.0f, 0.0f};
	build_sixdof_rot_frame(a, b, e.desc, basis, axes, angles);
	for (uint32_t i = 0u; i < 3u; ++i) {
		const uint8_t bit = static_cast<uint8_t>(1u << (i + 3u));
		const bool locked = (e.desc.dof_locked_mask & bit) != 0u;
		const bool limited = (e.desc.dof_limited_mask & bit) != 0u;
		if (locked) { e.angular[i].calculate_constraint_properties(a, b, axes[i]); e.angular[i].min_lambda = -kInfLambda; e.angular[i].max_lambda = kInfLambda; }
		else if (limited) detail::setup_limit_angle(e.angular[i], a, b, axes[i], angles[i], e.desc.dof_min[i + 3u], e.desc.dof_max[i + 3u]);
		else e.angular[i].deactivate();
		AngleConstraintPart &ap = (i == 0u) ? e.motor_angular : ((i == 1u) ? e.secondary_motor_angular : e.secondary_motor_angular_z);
		bool ap_active = false;
		if (!locked) {
			if ((e.desc.dof_motor_mask & bit) != 0u) {
				if (e.desc.dof_motors[i + 3u].is_active()) {
					ap.calculate_motor_properties(a, b, axes[i], dt, detail::wrap_angle(angles[i] - e.desc.dof_motors[i + 3u].target_position), e.desc.dof_motors[i + 3u]);
					ang_motor = ap_active = true;
				}
			} else if (!has_explicit_ang && !ang_motor) {
				if (e.desc.secondary_motor.is_active()) {
					ap.calculate_motor_properties(a, b, axes[i], dt, detail::wrap_angle(angles[i] - e.desc.secondary_motor.target_position), e.desc.secondary_motor);
					ang_motor = ap_active = true;
				} else if (!lin_motor && !has_explicit_lin && e.desc.motor.is_active()) {
					ap.calculate_motor_properties(a, b, axes[i], dt, detail::wrap_angle(angles[i] - e.desc.motor.target_position), e.desc.motor);
					ang_motor = ap_active = true;
				}
			}
		}
		if (!ap_active) ap.deactivate();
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
				SimdVec3 axes[3]; float angles[3] = {0.0f, 0.0f, 0.0f};
				build_sixdof_rot_frame(a, b, e.desc, basis, axes, angles);
				if (locked) AngleConstraintPart::solve_position(a, b, axes[i], angles[i], baumgarte);
				else solve_limit_angle_pos(a, b, axes[i], angles[i], e.desc.dof_min[i + 3u], e.desc.dof_max[i + 3u], baumgarte, true);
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

void update_reaction(ConstraintEntry &e) noexcept {
	SimdVec3 lin = e.point.is_active() ? e.point.total_lambda : SimdVec3::zero();
	SimdVec3 ang = e.rotation.is_active() ? e.rotation.total_lambda : SimdVec3::zero();
	for (uint32_t i = 0u; i < 3u; ++i) {
		if (e.linear[i].is_active()) lin += e.linear[i].axis * e.linear[i].total_lambda;
		if (e.angular[i].is_active()) ang += e.angular[i].axis * e.angular[i].total_lambda;
	}
	if (e.motor_linear.is_active()) lin += e.motor_linear.axis * e.motor_linear.total_lambda;
	for (uint32_t i = 0u; i < 2u; ++i) {
		if (e.motor_linear_extra[i].is_active()) lin += e.motor_linear_extra[i].axis * e.motor_linear_extra[i].total_lambda;
	}
	if (e.motor_angular.is_active()) ang += e.motor_angular.axis * e.motor_angular.total_lambda;
	if (e.secondary_motor_angular.is_active()) ang += e.secondary_motor_angular.axis * e.secondary_motor_angular.total_lambda;
	if (e.secondary_motor_angular_z.is_active()) ang += e.secondary_motor_angular_z.axis * e.secondary_motor_angular_z.total_lambda;
	float lin_mag = lin.length();
	float ang_mag = ang.length();
	if (e.dual.is_active()) {
		const float l = e.dual.total_lambda;
		const float dl = std::abs(l);
		lin += (e.dual.j_lin_b.length_sq() >= e.dual.j_lin_a.length_sq()) ? (e.dual.j_lin_b * l) : (e.dual.j_lin_a * l);
		ang += (e.dual.j_ang_b.length_sq() >= e.dual.j_ang_a.length_sq()) ? (e.dual.j_ang_b * l) : (e.dual.j_ang_a * l);
		lin_mag += dl * std::max(e.dual.j_lin_a.length(), e.dual.j_lin_b.length());
		ang_mag += dl * std::max(e.dual.j_ang_a.length(), e.dual.j_ang_b.length());
	}
	e.reaction.linear_impulse_vec = e.lin_imp_base + lin; e.reaction.angular_impulse_vec = e.ang_imp_base + ang;
	e.reaction.linear_impulse = e.lin_mag_base + lin_mag; e.reaction.angular_impulse = e.ang_mag_base + ang_mag;
	e.reaction.motor_work_joules = e.motor_work_base + e.substep_motor_work;
	e.reaction.positive_motor_work_joules = e.pos_motor_work_base + std::max(0.0f, e.substep_motor_work);
	e.reaction.peak_substep_impulse = std::max(e.reaction.peak_substep_impulse, lin_mag);
	if (e.last_dt > 0.0f && std::isfinite(e.last_dt)) {
		const float inv_dt = 1.0f / e.last_dt;
		e.peak_force_n = std::max(e.peak_force_n, lin_mag * inv_dt);
		e.peak_torque_nm = std::max(e.peak_torque_nm, ang_mag * inv_dt);
	}
	e.reaction.solved = true; e.substep_solved = true; write_back_dof_motor_telemetry(e);
}

void apply_yield_setup(ConstraintEntry &e, float dt) noexcept {
	if (e.desc.yield_force_n <= 0.0f || dt <= 0.0f) return;
	const float max_imp = e.desc.yield_force_n * dt;
	for (uint32_t i = 0u; i < 3u; ++i) {
		if (!e.linear[i].is_active()) continue;
		e.linear[i].min_lambda = std::max(e.linear[i].min_lambda, -max_imp);
		e.linear[i].max_lambda = std::min(e.linear[i].max_lambda, max_imp);
	}
}

bool solve_point_yield(PointConstraintPart &p, LocalSolverBody &a, LocalSolverBody &b, float max_imp, bool &out_yielded) noexcept {
	const SimdVec3 v_rel = (b.vel + SimdVec3::cross(b.omega, p.r2)) - (a.vel + SimdVec3::cross(a.omega, p.r1));
	const SimdVec3 old_l = p.total_lambda;
	SimdVec3 new_l = old_l + p.solver.solve(-v_rel);
	const float len_sq = new_l.length_sq();
	if (len_sq > max_imp * max_imp) {
		const float len = std::sqrt(len_sq);
		new_l = (len > 1.0e-12f) ? (new_l * (max_imp / len)) : SimdVec3::zero();
		out_yielded = true;
	}
	const SimdVec3 dl = new_l - old_l;
	if (dl.is_near_zero(1.0e-20f)) return false;
	p.total_lambda = new_l;
	apply_body_impulse(a, -dl, -SimdVec3::cross(p.r1, dl));
	apply_body_impulse(b, dl, SimdVec3::cross(p.r2, dl));
	return true;
}

void update_yield_work(const LocalSolverBody &a, const LocalSolverBody &b, ConstraintEntry &e) noexcept {
	if (e.desc.yield_force_n <= 0.0f || e.last_dt <= 0.0f) return;
	const float max_imp = e.desc.yield_force_n * e.last_dt;
	const float cap_thresh = max_imp * 0.999f;
	float substep_work = 0.0f;
	if (e.point.is_active() && (e.yielded || e.point.total_lambda.length_sq() >= cap_thresh * cap_thresh)) {
		const SimdVec3 v_rel = (b.vel + SimdVec3::cross(b.omega, e.point.r2)) - (a.vel + SimdVec3::cross(a.omega, e.point.r1));
		substep_work += std::max(0.0f, -SimdVec3::dot(e.point.total_lambda, v_rel));
		e.yielded = true;
	}
	for (uint32_t i = 0u; i < 3u; ++i) {
		const AxisConstraintPart &p = e.linear[i];
		if (!p.is_active() || std::abs(p.total_lambda) < cap_thresh) continue;
		const float jv = SimdVec3::dot(p.axis, b.vel - a.vel) + SimdVec3::dot(p.r2_x_axis, b.omega) - SimdVec3::dot(p.r1_x_axis, a.omega);
		substep_work += std::max(0.0f, -p.total_lambda * jv);
		e.yielded = true;
	}
	e.reaction.yield_work_joules = e.yield_work_base + substep_work;
}

bool update_fatigue_and_break(ConstraintEntry &e, float dt) noexcept {
	if (!e.desc.enabled || e.reaction.broken || !e.reaction.solved || dt <= 0.0f) return false;
	const float imp_dt = (e.last_dt > 0.0f && std::isfinite(e.last_dt)) ? e.last_dt : dt;
	const float inv_imp_dt = 1.0f / imp_dt;
	const float peak_force = e.reaction_accumulating ? (e.substep_solved ? e.peak_force_n : 0.0f) : ((e.peak_force_n > 0.0f) ? e.peak_force_n : (std::max(e.reaction.linear_impulse, e.reaction.peak_substep_impulse) * inv_imp_dt));
	const float inst_torque = e.reaction_accumulating ? (e.substep_solved ? e.peak_torque_nm : 0.0f) : ((e.peak_torque_nm > 0.0f) ? e.peak_torque_nm : (e.reaction.angular_impulse * inv_imp_dt));
	e.peak_force_n = 0.0f; e.peak_torque_nm = 0.0f; e.substep_solved = false;
	if (e.desc.fatigue_threshold_n > 0.0f) {
		const float excess = (peak_force - e.desc.fatigue_threshold_n) / e.desc.fatigue_threshold_n;
		if (excess > 0.0f) e.reaction.overload_fraction = std::min(1.0f, e.reaction.overload_fraction + excess * dt);
		else e.reaction.overload_fraction = std::max(0.0f, e.reaction.overload_fraction - std::max(0.0f, e.desc.fatigue_decay_rate) * dt);
	}
	const bool instant_break = (peak_force > e.desc.break_force) || (inst_torque > e.desc.break_torque);
	const bool fatigue_break = (e.desc.fatigue_threshold_n > 0.0f) && (e.reaction.overload_fraction >= 1.0f);
	if (!instant_break && !fatigue_break) return false;
	const ConstraintReaction saved = e.reaction; const DofMotorTelemetry saved_dof = e.dof_telemetry;
	e.desc.enabled = false;
	e.reset_impulses();
	e.reaction = saved; e.dof_telemetry = saved_dof;
	e.reaction.broken = true;
	return true;
}

} // namespace detail

void ConstraintSolver::begin_step_reactions(std::span<ConstraintEntry> entries) noexcept {
	for (ConstraintEntry &e : entries) {
		if (e.reaction.broken) continue;
		e.reaction_accumulating = true; e.substep_solved = false; e.yielded = false;
		e.motor_work_base = 0.0f; e.pos_motor_work_base = 0.0f; e.substep_motor_work = 0.0f; e.yield_work_base = 0.0f;
		e.lin_imp_base = SimdVec3::zero(); e.ang_imp_base = SimdVec3::zero();
		e.lin_mag_base = 0.0f; e.ang_mag_base = 0.0f; e.peak_force_n = 0.0f; e.peak_torque_nm = 0.0f;
		e.reaction.linear_impulse_vec = SimdVec3::zero(); e.reaction.angular_impulse_vec = SimdVec3::zero();
		e.reaction.linear_impulse = 0.0f; e.reaction.angular_impulse = 0.0f;
		e.reaction.motor_work_joules = 0.0f; e.reaction.positive_motor_work_joules = 0.0f;
		e.reaction.peak_substep_impulse = 0.0f; e.reaction.yield_work_joules = 0.0f; e.reaction.solved = false; detail::begin_step_dof_telemetry(e);
	}
}

void ConstraintBank::begin_step_reactions() noexcept {
	ConstraintSolver::begin_step_reactions(m_entries.dense_span());
}

bool ConstraintBank::set_enabled(ConstraintHandle h, bool enabled) noexcept {
	ConstraintEntry *e = m_entries.find(h);
	if (e == nullptr) return false;
	if (enabled && e->reaction.broken) return false;
	e->desc.enabled = enabled;
	if (!enabled) e->reset_impulses();
	return true;
}

bool ConstraintBank::is_enabled(ConstraintHandle h) const noexcept {
	const ConstraintEntry *e = m_entries.find(h);
	return e != nullptr && e->desc.enabled && !e->reaction.broken;
}

bool ConstraintBank::set_motor(ConstraintHandle h, MotorMode mode, float target, float max_effort) noexcept {
	if (static_cast<uint8_t>(mode) > static_cast<uint8_t>(MotorMode::Position)) return false;
	if (!std::isfinite(target) || !std::isfinite(max_effort)) return false;
	ConstraintEntry *e = m_entries.find(h);
	if (e == nullptr || e->reaction.broken) return false;
	const MotorMode prev_mode = e->desc.motor.mode;
	const float prev_target = (prev_mode == MotorMode::Position) ? e->desc.motor.target_position : e->desc.motor.target_velocity;
	e->desc.motor.mode = mode;
	e->desc.motor.target_velocity = (mode == MotorMode::Velocity) ? target : 0.0f;
	e->desc.motor.target_position = (mode == MotorMode::Position) ? target : 0.0f;
	e->desc.motor.max_force_torque = std::max(0.0f, max_effort);
	if (mode == MotorMode::Off) {
		e->motor_linear.deactivate();
		e->motor_angular.deactivate();
		if (e->desc.kind == ConstraintKind::SixDof) {
			if ((e->desc.dof_motor_mask & 0x07u) == 0u) { e->motor_linear_extra[0].deactivate(); e->motor_linear_extra[1].deactivate(); }
			if ((e->desc.dof_motor_mask & 0x38u) == 0u && !e->desc.secondary_motor.is_active()) { e->secondary_motor_angular.deactivate(); e->secondary_motor_angular_z.deactivate(); }
		}
	} else if (prev_mode != mode || (target * prev_target) < 0.0f || (target == 0.0f && prev_target != 0.0f)) {
		e->motor_linear.total_lambda = 0.0f;
		e->motor_angular.total_lambda = 0.0f;
		if (e->desc.kind == ConstraintKind::SixDof && (e->desc.dof_motor_mask & 0x07u) == 0u) {
			e->motor_linear_extra[0].total_lambda = 0.0f; e->motor_linear_extra[1].total_lambda = 0.0f;
		}
	}
	return true;
}

bool ConstraintBank::set_dof_motor(
	ConstraintHandle h, uint32_t dof_index, MotorMode mode, float target, float max_effort, float kp, float kd) noexcept {
	if (dof_index >= 6u || static_cast<uint8_t>(mode) > static_cast<uint8_t>(MotorMode::Position)) return false;
	if (!std::isfinite(target) || !std::isfinite(max_effort) || !std::isfinite(kp) || !std::isfinite(kd) ||
	    max_effort < 0.0f || kp < 0.0f || kd < 0.0f) return false;
	ConstraintEntry *e = m_entries.find(h);
	if (e == nullptr || e->reaction.broken || e->desc.kind != ConstraintKind::SixDof) return false;
	MotorSettings &ms = e->desc.dof_motors[dof_index];
	const MotorMode prev_mode = ms.mode;
	const float prev_target = (prev_mode == MotorMode::Position) ? ms.target_position : ms.target_velocity;
	ms.mode = mode;
	ms.target_velocity = (mode == MotorMode::Velocity) ? target : 0.0f;
	ms.target_position = (mode == MotorMode::Position) ? target : 0.0f;
	ms.kp = kp;
	ms.kd = kd;
	ms.max_force_torque = max_effort;
	const uint8_t bit = static_cast<uint8_t>(1u << dof_index);
	if (mode == MotorMode::Off) e->desc.dof_motor_mask &= static_cast<uint8_t>(~bit);
	else e->desc.dof_motor_mask |= bit;
	const bool reset_l = (mode == MotorMode::Off) || (prev_mode != mode) || (target * prev_target < 0.0f) || (target == 0.0f && prev_target != 0.0f);
	if (dof_index < 3u) {
		AxisConstraintPart &mp = (dof_index == 0u) ? e->motor_linear : e->motor_linear_extra[dof_index - 1u];
		if (mode == MotorMode::Off) mp.deactivate();
		else if (reset_l) mp.total_lambda = 0.0f;
	} else {
		AngleConstraintPart &ap = (dof_index == 3u) ? e->motor_angular : ((dof_index == 4u) ? e->secondary_motor_angular : e->secondary_motor_angular_z);
		if (mode == MotorMode::Off) ap.deactivate();
		else if (reset_l) ap.total_lambda = 0.0f;
	}
	return true;
}

bool ConstraintBank::set_limits(ConstraintHandle h, bool has_limits, float min_limit, float max_limit) noexcept {
	if (!std::isfinite(min_limit) || !std::isfinite(max_limit)) return false;
	if (has_limits && min_limit > max_limit) return false;
	ConstraintEntry *e = m_entries.find(h);
	if (e == nullptr || e->reaction.broken) return false;
	e->desc.enable_limits = has_limits;
	e->desc.min_limit = min_limit;
	e->desc.max_limit = max_limit;
	if (e->desc.kind == ConstraintKind::SixDof) {
		if (has_limits) {
			if (e->desc.dof_limited_mask == 0u) {
				e->desc.dof_limited_mask = static_cast<uint8_t>((~e->desc.dof_locked_mask) & 0x3Fu);
			}
			for (int i = 0; i < 6; ++i) {
				if ((e->desc.dof_limited_mask & static_cast<uint8_t>(1u << i)) != 0u) {
					e->desc.dof_min[i] = min_limit;
					e->desc.dof_max[i] = max_limit;
				}
			}
		} else {
			e->desc.dof_limited_mask = 0u;
		}
		for (int i = 0; i < 3; ++i) {
			if ((e->desc.dof_locked_mask & static_cast<uint8_t>(1u << i)) == 0u) e->linear[i].total_lambda = 0.0f;
			if ((e->desc.dof_locked_mask & static_cast<uint8_t>(1u << (i + 3))) == 0u) e->angular[i].total_lambda = 0.0f;
		}
	}
	return true;
}

bool ConstraintBank::rebind(
	ConstraintHandle h, uint32_t new_a, SimdVec3 new_local_pos_a,
	uint32_t new_b, SimdVec3 new_local_pos_b, bool preserve_warm_start) noexcept {
	if (new_a == kInvalidIndex && new_b == kInvalidIndex) return false;
	if (new_a != kInvalidIndex && new_a == new_b) return false;
	ConstraintEntry *e = m_entries.find(h);
	if (e == nullptr) return false;
	e->desc.body_a = new_a;
	e->desc.body_b = new_b;
	e->desc.local_pos_a = new_local_pos_a;
	e->desc.local_pos_b = new_local_pos_b;
	if (!preserve_warm_start) {
		e->reset_impulses();
		e->reaction.overload_fraction = 0.0f;
		e->reaction.yield_work_joules = 0.0f;
		e->reaction.broken = false;
		e->initialized = false;
		e->has_unwrapped_angle = false;
		e->unwrapped_angle = 0.0f;
		e->cached_length = 0.0f;
		e->yield_work_base = 0.0f;
		e->motor_work_base = 0.0f;
		e->pos_motor_work_base = 0.0f;
		e->substep_motor_work = 0.0f;
		e->last_dt = 0.0f;
		e->yielded = false;
	}
	return true;
}

bool ConstraintBank::rebind_ex(
	ConstraintHandle h,
	uint32_t new_body_a, SimdVec3 new_local_pos_a,
	SimdVec3 new_local_axis_a, SimdVec3 new_local_normal_a,
	uint32_t new_body_b, SimdVec3 new_local_pos_b,
	SimdVec3 new_local_axis_b, SimdVec3 new_local_normal_b,
	SimdQuat new_ref_rel_rot, bool preserve_warm_start) noexcept {
	if (new_body_a == kInvalidIndex && new_body_b == kInvalidIndex) return false;
	if (new_body_a != kInvalidIndex && new_body_a == new_body_b) return false;
	if (!new_local_pos_a.is_finite() || !new_local_axis_a.is_finite() || !new_local_normal_a.is_finite() ||
	    !new_local_pos_b.is_finite() || !new_local_axis_b.is_finite() || !new_local_normal_b.is_finite() ||
	    !new_ref_rel_rot.is_finite()) return false;
	if (new_local_axis_a.length_sq() <= kMassEps || new_local_axis_b.length_sq() <= kMassEps ||
	    new_ref_rel_rot.length_sq() <= kMassEps) return false;
	ConstraintEntry *e = m_entries.find(h);
	if (e == nullptr) return false;
	const SimdVec3 axis_a = new_local_axis_a.normalized(), axis_b = new_local_axis_b.normalized();
	const SimdVec3 raw_na = new_local_normal_a - axis_a * SimdVec3::dot(new_local_normal_a, axis_a);
	const SimdVec3 raw_nb = new_local_normal_b - axis_b * SimdVec3::dot(new_local_normal_b, axis_b);
	const SimdVec3 norm_a = (raw_na.length_sq() > kMassEps) ? raw_na.normalized() : axis_a.perpendicular();
	const SimdVec3 norm_b = (raw_nb.length_sq() > kMassEps) ? raw_nb.normalized() : axis_b.perpendicular();
	e->desc.body_a = new_body_a; e->desc.body_b = new_body_b;
	e->desc.local_pos_a = new_local_pos_a; e->desc.local_pos_b = new_local_pos_b;
	e->desc.local_axis_a = axis_a; e->desc.local_axis_b = axis_b;
	e->desc.local_normal_a = norm_a; e->desc.local_normal_b = norm_b;
	e->desc.ref_rel_rot = new_ref_rel_rot.normalized();
	if (!preserve_warm_start) {
		e->reset_impulses();
		e->reaction.overload_fraction = 0.0f; e->reaction.yield_work_joules = 0.0f; e->reaction.broken = false;
		e->initialized = false; e->has_unwrapped_angle = false; e->unwrapped_angle = 0.0f; e->cached_length = 0.0f;
		e->yield_work_base = 0.0f; e->motor_work_base = 0.0f; e->pos_motor_work_base = 0.0f; e->substep_motor_work = 0.0f;
		e->last_dt = 0.0f; e->yielded = false;
	}
	return true;
}

bool ConstraintBank::has_non_colliding_joint(uint32_t slot_a, uint32_t slot_b) const noexcept {
	if (slot_a == kInvalidIndex || slot_b == kInvalidIndex || slot_a == slot_b) return false;
	for (const ConstraintEntry &e : m_entries.dense_span()) {
		if (!e.desc.enabled || e.reaction.broken || e.desc.collide_connected) continue;
		if ((e.desc.body_a == slot_a && e.desc.body_b == slot_b) ||
		    (e.desc.body_a == slot_b && e.desc.body_b == slot_a)) {
			return true;
		}
	}
	return false;
}

} // namespace boil::rigid

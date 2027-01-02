// Boil Physics Engine — Layer 5 Rigid Body Constraint Parts & Core 6 Joints
// SPDX-License-Identifier: MIT

#include "L5_domains/rigid/constraint_solver.hpp"
#include "L3_matter/body_store.hpp"

#include <algorithm>
#include <cmath>

namespace boil::rigid {

namespace {

constexpr float kMassEps = 1.0e-12f;
constexpr float kLenEps = 1.0e-6f;
constexpr float kInfLambda = 1.0e30f;

using math::SimdMat44;
using math::SimdQuat;
using math::SimdVec3;
using matter::LocalSolverBody;

[[nodiscard]] SimdVec3 ortho_against(const SimdVec3 &v, const SimdVec3 &axis) noexcept {
	return (v - axis * SimdVec3::dot(v, axis)).normalized_or(axis.perpendicular());
}

[[nodiscard]] float effective_mass_linear(
	const LocalSolverBody &a, const SimdVec3 &r1x, const LocalSolverBody &b, const SimdVec3 &r2x,
	const SimdVec3 &axis, SimdVec3 &out_i1, SimdVec3 &out_i2) noexcept {
	float k = 0.0f;
	out_i1 = a.is_dynamic() ? detail::effective_inv_inertia(a).transform_dir(r1x) : SimdVec3::zero();
	out_i2 = b.is_dynamic() ? detail::effective_inv_inertia(b).transform_dir(r2x) : SimdVec3::zero();
	if (a.is_dynamic()) k += detail::effective_inv_mass_axis(a, axis) + SimdVec3::dot(r1x, out_i1);
	if (b.is_dynamic()) k += detail::effective_inv_mass_axis(b, axis) + SimdVec3::dot(r2x, out_i2);
	return k;
}

[[nodiscard]] float effective_mass_angular(
	const LocalSolverBody &a, const LocalSolverBody &b, const SimdVec3 &axis,
	SimdVec3 &out_i1, SimdVec3 &out_i2) noexcept {
	float k = 0.0f;
	out_i1 = a.is_dynamic() ? detail::effective_inv_inertia(a).transform_dir(axis) : SimdVec3::zero();
	out_i2 = b.is_dynamic() ? detail::effective_inv_inertia(b).transform_dir(axis) : SimdVec3::zero();
	if (a.is_dynamic()) k += SimdVec3::dot(axis, out_i1);
	if (b.is_dynamic()) k += SimdVec3::dot(axis, out_i2);
	return k;
}

void compute_spring_params(
	float k0, float dt, float pos_err, const SpringSettings &spring,
	float &out_inv_m, float &out_bias, float &out_soft) noexcept {
	out_inv_m = 0.0f; out_bias = 0.0f; out_soft = 0.0f;
	if (k0 <= kMassEps || dt <= 1.0e-12f || !spring.is_soft()) return;
	const float m_eff = 1.0f / k0;
	const float omega = units::kTwoPiF * spring.frequency_hz;
	const float k_s = m_eff * omega * omega;
	const float c_d = 2.0f * m_eff * std::max(0.0f, spring.damping_ratio) * omega;
	const float denom = c_d + dt * k_s;
	if (denom <= kMassEps) return;
	out_soft = 1.0f / (dt * denom);
	out_bias = (k_s / denom) * pos_err;
	out_inv_m = 1.0f / (k0 + out_soft);
}

void compute_motor_params(
	float k0, float dt, float pos_err, const MotorSettings &motor,
	float &out_inv_m, float &out_bias, float &out_soft, float &out_min_l, float &out_max_l) noexcept {
	out_inv_m = 0.0f; out_bias = 0.0f; out_soft = 0.0f;
	if (k0 <= kMassEps || dt <= 1.0e-12f || !motor.is_active()) return;
	const float max_imp = std::max(0.0f, motor.max_force_torque) * dt;
	out_min_l = -max_imp;
	out_max_l = max_imp;
	if (motor.mode == MotorMode::Velocity) {
		out_bias = -motor.target_velocity;
		out_inv_m = 1.0f / k0;
		return;
	}
	const float kp = std::max(0.0f, motor.kp);
	const float kd = std::max(0.0f, motor.kd);
	const float denom = kd + dt * kp;
	if (denom <= kMassEps) return;
	out_soft = 1.0f / (dt * denom);
	out_bias = (kp / denom) * pos_err - motor.target_velocity;
	out_inv_m = 1.0f / (k0 + out_soft);
}

void accumulate_sym_mat3(
	const SimdVec3 &r, const SimdMat44 &inv_i,
	float &a00, float &a01, float &a02, float &a11, float &a12, float &a22) noexcept {
	// Accumulates -[r]_x * inv_i * [r]_x = [r]_x * inv_i * [r]_x^T (symmetric PSD).
	const SimdVec3 c0 = SimdVec3::cross(inv_i.transform_dir(SimdVec3::cross(r, SimdVec3::unit_x())), r);
	const SimdVec3 c1 = SimdVec3::cross(inv_i.transform_dir(SimdVec3::cross(r, SimdVec3::unit_y())), r);
	const SimdVec3 c2 = SimdVec3::cross(inv_i.transform_dir(SimdVec3::cross(r, SimdVec3::unit_z())), r);
	a00 += c0.x(); a01 += 0.5f * (c0.y() + c1.x()); a02 += 0.5f * (c0.z() + c2.x());
	a11 += c1.y(); a12 += 0.5f * (c1.z() + c2.y()); a22 += c2.z();
}

[[nodiscard]] bool is_valid_pair(uint32_t ia, uint32_t ib, std::size_t n) noexcept {
	const bool ga = (ia == kInvalidIndex), gb = (ib == kInvalidIndex);
	if (ga && gb) return false;
	if ((!ga && ia >= n) || (!gb && ib >= n)) return false;
	return ga || gb || ia != ib;
}

void setup_distance(const LocalSolverBody &a, const LocalSolverBody &b, ConstraintEntry &e, float dt) noexcept {
	const SimdVec3 r1 = a.rot.rotate(e.desc.local_pos_a);
	const SimdVec3 r2 = b.rot.rotate(e.desc.local_pos_b);
	const SimdVec3 delta = (b.pos + r2) - (a.pos + r1);
	const float dist = delta.length();
	const SimdVec3 dir = (dist > kLenEps) ? (delta / dist) : a.rot.rotate(e.desc.local_axis_a).normalized_or(SimdVec3::unit_x());
	const bool bilat = !e.desc.enable_limits || e.desc.min_limit == e.desc.max_limit;
	float pos_err = 0.0f, min_l = -kInfLambda, max_l = kInfLambda;
	if (bilat) pos_err = dist - e.desc.max_limit;
	else if (e.desc.min_limit > 0.0f && dist <= e.desc.min_limit) { pos_err = dist - e.desc.min_limit; min_l = 0.0f; }
	else if (dist >= e.desc.max_limit) { pos_err = dist - e.desc.max_limit; max_l = 0.0f; }
	else { e.linear[0].deactivate(); return; }
	if (e.desc.spring.is_soft()) e.linear[0].calculate_spring_properties(a, r1, b, r2, dir, dt, pos_err, e.desc.spring);
	else e.linear[0].calculate_constraint_properties(a, r1, b, r2, dir);
	e.linear[0].min_lambda = min_l;
	e.linear[0].max_lambda = max_l;
}

void setup_hinge(const LocalSolverBody &a, const LocalSolverBody &b, ConstraintEntry &e, float dt) noexcept {
	const SimdVec3 r1 = a.rot.rotate(e.desc.local_pos_a), r2 = b.rot.rotate(e.desc.local_pos_b);
	e.point.calculate_constraint_properties(a, r1, b, r2);
	SimdVec3 axis_a, n1, n2;
	detail::build_basis(a.rot.rotate(e.desc.local_axis_a), a.rot.rotate(e.desc.local_normal_a), axis_a, n1, n2);
	e.angular[0].calculate_constraint_properties(a, b, n1);
	e.angular[0].min_lambda = -kInfLambda; e.angular[0].max_lambda = kInfLambda;
	e.angular[1].calculate_constraint_properties(a, b, n2);
	e.angular[1].min_lambda = -kInfLambda; e.angular[1].max_lambda = kInfLambda;
	const SimdVec3 ref_n = ortho_against((a.rot * e.desc.ref_rel_rot).rotate(e.desc.local_normal_b), axis_a);
	const SimdVec3 cur_n = ortho_against(b.rot.rotate(e.desc.local_normal_b), axis_a);
	const float raw_angle = detail::signed_angle(ref_n, cur_n, axis_a);
	const float angle = detail::unwrap_angle(e, raw_angle, e.desc.enable_limits, e.desc.min_limit, e.desc.max_limit);
	if (e.desc.enable_limits) detail::setup_limit_angle(e.angular[2], a, b, axis_a, angle, e.desc.min_limit, e.desc.max_limit);
	else e.angular[2].deactivate();
	const bool bounded = e.desc.enable_limits && e.desc.min_limit < e.desc.max_limit;
	if (e.desc.motor.is_active()) {
		const float motor_err = bounded ? (angle - e.desc.motor.target_position) : detail::wrap_angle(angle - e.desc.motor.target_position);
		e.motor_angular.calculate_motor_properties(a, b, axis_a, dt, motor_err, e.desc.motor);
	} else if (e.desc.spring.is_soft()) {
		const float target = 0.5f * (e.desc.min_limit + e.desc.max_limit);
		const float spring_err = bounded ? (angle - target) : detail::wrap_angle(angle - target);
		e.motor_angular.calculate_spring_properties(a, b, axis_a, dt, spring_err, e.desc.spring);
	} else e.motor_angular.deactivate();
}

void setup_slider(const LocalSolverBody &a, const LocalSolverBody &b, ConstraintEntry &e, float dt) noexcept {
	const SimdVec3 r1 = a.rot.rotate(e.desc.local_pos_a), r2 = b.rot.rotate(e.desc.local_pos_b);
	const SimdVec3 u = (b.pos + r2) - (a.pos + r1), r1u = r1 + u;
	SimdVec3 axis_a, n1, n2;
	detail::build_basis(a.rot.rotate(e.desc.local_axis_a), a.rot.rotate(e.desc.local_normal_a), axis_a, n1, n2);
	e.linear[1].calculate_constraint_properties(a, r1u, b, r2, n1);
	e.linear[1].min_lambda = -kInfLambda; e.linear[1].max_lambda = kInfLambda;
	e.linear[2].calculate_constraint_properties(a, r1u, b, r2, n2);
	e.linear[2].min_lambda = -kInfLambda; e.linear[2].max_lambda = kInfLambda;
	e.rotation.calculate_constraint_properties(a, b);
	const float dist = SimdVec3::dot(u, axis_a);
	if (e.desc.enable_limits) detail::setup_limit_axis(e.linear[0], a, r1u, b, r2, axis_a, dist, e.desc.min_limit, e.desc.max_limit);
	else e.linear[0].deactivate();
	if (e.desc.motor.is_active()) e.motor_linear.calculate_motor_properties(a, r1u, b, r2, axis_a, dt, dist - e.desc.motor.target_position, e.desc.motor);
	else if (e.desc.spring.is_soft()) e.motor_linear.calculate_spring_properties(a, r1u, b, r2, axis_a, dt, dist - 0.5f * (e.desc.min_limit + e.desc.max_limit), e.desc.spring);
	else e.motor_linear.deactivate();
}

void setup_cone(const LocalSolverBody &a, const LocalSolverBody &b, ConstraintEntry &e) noexcept {
	e.point.calculate_constraint_properties(a, a.rot.rotate(e.desc.local_pos_a), b, b.rot.rotate(e.desc.local_pos_b));
	if (!e.desc.enable_limits) {
		e.angular[0].deactivate();
		return;
	}
	const SimdVec3 axis_a = a.rot.rotate(e.desc.local_axis_a).normalized_or(SimdVec3::unit_x());
	const SimdVec3 axis_b = b.rot.rotate(e.desc.local_axis_b).normalized_or(SimdVec3::unit_x());
	const float theta = std::acos(std::clamp(SimdVec3::dot(axis_a, axis_b), -1.0f, 1.0f));
	if (theta >= std::max(0.0f, e.desc.max_limit)) {
		e.angular[0].calculate_constraint_properties(a, b, SimdVec3::cross(axis_a, axis_b).normalized_or(axis_a.perpendicular()));
		e.angular[0].min_lambda = -kInfLambda; e.angular[0].max_lambda = 0.0f;
	} else e.angular[0].deactivate();
}

void solve_core_position(LocalSolverBody &a, LocalSolverBody &b, ConstraintEntry &e, float baumgarte) noexcept {
	switch (e.desc.kind) {
		case ConstraintKind::Fixed:
			PointConstraintPart::solve_position(a, a.rot.rotate(e.desc.local_pos_a), b, b.rot.rotate(e.desc.local_pos_b), baumgarte);
			RotationConstraintPart::solve_position(a, b, e.desc.ref_rel_rot, baumgarte);
			break;
		case ConstraintKind::Point:
			PointConstraintPart::solve_position(a, a.rot.rotate(e.desc.local_pos_a), b, b.rot.rotate(e.desc.local_pos_b), baumgarte);
			break;
		case ConstraintKind::Distance: {
			if (e.desc.spring.is_soft()) break;
			const SimdVec3 r1 = a.rot.rotate(e.desc.local_pos_a), r2 = b.rot.rotate(e.desc.local_pos_b);
			const SimdVec3 delta = (b.pos + r2) - (a.pos + r1);
			const float dist = delta.length();
			const SimdVec3 dir = (dist > kLenEps) ? (delta / dist) : a.rot.rotate(e.desc.local_axis_a).normalized_or(SimdVec3::unit_x());
			if (!e.desc.enable_limits || e.desc.min_limit == e.desc.max_limit)
				AxisConstraintPart::solve_position(a, r1, b, r2, dir, dist - e.desc.max_limit, baumgarte);
			else if (e.desc.min_limit > 0.0f && dist < e.desc.min_limit)
				AxisConstraintPart::solve_position(a, r1, b, r2, dir, dist - e.desc.min_limit, baumgarte);
			else if (dist > e.desc.max_limit)
				AxisConstraintPart::solve_position(a, r1, b, r2, dir, dist - e.desc.max_limit, baumgarte);
			break;
		}
		case ConstraintKind::Hinge: {
			PointConstraintPart::solve_position(a, a.rot.rotate(e.desc.local_pos_a), b, b.rot.rotate(e.desc.local_pos_b), baumgarte);
			SimdVec3 axis_a, n1, n2, align_axis;
			float align_angle = 0.0f;
			detail::build_basis(a.rot.rotate(e.desc.local_axis_a), a.rot.rotate(e.desc.local_normal_a), axis_a, n1, n2);
			SimdQuat::from_to(axis_a, b.rot.rotate(e.desc.local_axis_b).normalized_or(axis_a)).to_axis_angle(align_axis, align_angle);
			const SimdVec3 align_err = align_axis * align_angle;
			AngleConstraintPart::solve_position(a, b, n1, SimdVec3::dot(align_err, n1), baumgarte);
			AngleConstraintPart::solve_position(a, b, n2, SimdVec3::dot(align_err, n2), baumgarte);
			if (e.desc.enable_limits) {
				const SimdVec3 ref_n = ortho_against((a.rot * e.desc.ref_rel_rot).rotate(e.desc.local_normal_b), axis_a);
				const float raw_angle = detail::signed_angle(ref_n, ortho_against(b.rot.rotate(e.desc.local_normal_b), axis_a), axis_a);
				const float angle = detail::unwrap_angle(e, raw_angle, true, e.desc.min_limit, e.desc.max_limit);
				detail::solve_limit_angle_pos(a, b, axis_a, angle, e.desc.min_limit, e.desc.max_limit, baumgarte, e.desc.min_limit == e.desc.max_limit);
			}
			break;
		}
		case ConstraintKind::Slider: {
			const SimdVec3 r1 = a.rot.rotate(e.desc.local_pos_a), r2 = b.rot.rotate(e.desc.local_pos_b);
			const SimdVec3 u = (b.pos + r2) - (a.pos + r1), r1u = r1 + u;
			SimdVec3 axis_a, n1, n2;
			detail::build_basis(a.rot.rotate(e.desc.local_axis_a), a.rot.rotate(e.desc.local_normal_a), axis_a, n1, n2);
			AxisConstraintPart::solve_position(a, r1u, b, r2, n1, SimdVec3::dot(u, n1), baumgarte);
			AxisConstraintPart::solve_position(a, r1u, b, r2, n2, SimdVec3::dot(u, n2), baumgarte);
			RotationConstraintPart::solve_position(a, b, e.desc.ref_rel_rot, baumgarte);
			if (e.desc.enable_limits) {
				const SimdVec3 nr1 = a.rot.rotate(e.desc.local_pos_a), nr2 = b.rot.rotate(e.desc.local_pos_b);
				const SimdVec3 nu = (b.pos + nr2) - (a.pos + nr1);
				detail::solve_limit_axis_pos(a, nr1 + nu, b, nr2, axis_a, SimdVec3::dot(nu, axis_a), e.desc.min_limit, e.desc.max_limit, baumgarte);
			}
			break;
		}
		case ConstraintKind::Cone: {
			PointConstraintPart::solve_position(a, a.rot.rotate(e.desc.local_pos_a), b, b.rot.rotate(e.desc.local_pos_b), baumgarte);
			if (!e.desc.enable_limits) break;
			const SimdVec3 axis_a = a.rot.rotate(e.desc.local_axis_a).normalized_or(SimdVec3::unit_x());
			const SimdVec3 axis_b = b.rot.rotate(e.desc.local_axis_b).normalized_or(SimdVec3::unit_x());
			const float theta = std::acos(std::clamp(SimdVec3::dot(axis_a, axis_b), -1.0f, 1.0f));
			const float half_cone = std::max(0.0f, e.desc.max_limit);
			if (theta > half_cone)
				AngleConstraintPart::solve_position(a, b, SimdVec3::cross(axis_a, axis_b).normalized_or(axis_a.perpendicular()), theta - half_cone, baumgarte);
			break;
		}
		default: detail::solve_ext_position(a, b, e, baumgarte); break;
	}
}

void warm_start_motor_axis(AxisConstraintPart &p, LocalSolverBody &a, LocalSolverBody &b, float &io_substep_work, float &io_dof_work) noexcept {
	if (p.total_lambda == 0.0f) return;
	const float j0 = SimdVec3::dot(p.axis, b.vel - a.vel) + SimdVec3::dot(p.r2_x_axis, b.omega) - SimdVec3::dot(p.r1_x_axis, a.omega);
	p.warm_start(a, b);
	const float j1 = SimdVec3::dot(p.axis, b.vel - a.vel) + SimdVec3::dot(p.r2_x_axis, b.omega) - SimdVec3::dot(p.r1_x_axis, a.omega);
	const float dw = p.total_lambda * (0.5f * (j0 + j1));
	io_substep_work += dw; io_dof_work += dw;
}

void warm_start_motor_angle(AngleConstraintPart &p, LocalSolverBody &a, LocalSolverBody &b, float &io_substep_work, float &io_dof_work) noexcept {
	if (p.total_lambda == 0.0f) return;
	const float j0 = SimdVec3::dot(p.axis, b.omega - a.omega);
	p.warm_start(a, b);
	const float j1 = SimdVec3::dot(p.axis, b.omega - a.omega);
	const float dw = p.total_lambda * (0.5f * (j0 + j1));
	io_substep_work += dw; io_dof_work += dw;
}

void warm_start_entry(LocalSolverBody &a, LocalSolverBody &b, ConstraintEntry &e) noexcept {
	if (e.point.is_active()) {
		if (e.desc.yield_force_n > 0.0f && e.last_dt > 0.0f) {
			const float max_imp = e.desc.yield_force_n * e.last_dt, lsq = e.point.total_lambda.length_sq();
			if (lsq > max_imp * max_imp) e.point.total_lambda *= (max_imp / std::sqrt(lsq));
		}
		e.point.warm_start(a, b);
	}
	if (e.rotation.is_active()) e.rotation.warm_start(a, b);
	const bool sixdof = (e.desc.kind == ConstraintKind::SixDof);
	const bool pm = e.desc.motor.is_active() || (sixdof && (e.desc.dof_motor_mask & 0x07u) != 0u);
	const bool am = e.desc.motor.is_active() || (sixdof && (e.desc.secondary_motor.is_active() || (e.desc.dof_motor_mask & 0x38u) != 0u));
	const bool sm = e.desc.secondary_motor.is_active() || (sixdof && (e.desc.dof_motor_mask & 0x38u) != 0u);
	if (e.motor_linear.is_active()) { if (pm) warm_start_motor_axis(e.motor_linear, a, b, e.substep_motor_work, e.dof_motor_work_substep[0]); else e.motor_linear.warm_start(a, b); }
	for (uint32_t i = 0u; i < 2u; ++i) {
		if (e.motor_linear_extra[i].is_active()) { if (pm) warm_start_motor_axis(e.motor_linear_extra[i], a, b, e.substep_motor_work, e.dof_motor_work_substep[1u + i]); else e.motor_linear_extra[i].warm_start(a, b); }
	}
	if (e.motor_angular.is_active()) { if (am) warm_start_motor_angle(e.motor_angular, a, b, e.substep_motor_work, e.dof_motor_work_substep[3]); else e.motor_angular.warm_start(a, b); }
	if (e.secondary_motor_angular.is_active()) { if (sm) warm_start_motor_angle(e.secondary_motor_angular, a, b, e.substep_motor_work, e.dof_motor_work_substep[4]); else e.secondary_motor_angular.warm_start(a, b); }
	if (e.secondary_motor_angular_z.is_active()) { if (sm) warm_start_motor_angle(e.secondary_motor_angular_z, a, b, e.substep_motor_work, e.dof_motor_work_substep[5]); else e.secondary_motor_angular_z.warm_start(a, b); }
	for (uint32_t i = 0u; i < 3u; ++i) {
		if (e.linear[i].is_active()) e.linear[i].warm_start(a, b);
		if (e.angular[i].is_active()) e.angular[i].warm_start(a, b);
	}
	if (e.dual.is_active()) e.dual.warm_start(a, b);
}

void solve_motor_axis(AxisConstraintPart &part, LocalSolverBody &a, LocalSolverBody &b, float &io_substep_work, float &io_dof_work) noexcept {
	const float old_l = part.total_lambda;
	const float jv_before = SimdVec3::dot(part.axis, b.vel - a.vel) + SimdVec3::dot(part.r2_x_axis, b.omega) - SimdVec3::dot(part.r1_x_axis, a.omega);
	if (!part.solve_velocity(a, b)) return;
	const float d_lambda = part.total_lambda - old_l;
	const float jv_after = SimdVec3::dot(part.axis, b.vel - a.vel) + SimdVec3::dot(part.r2_x_axis, b.omega) - SimdVec3::dot(part.r1_x_axis, a.omega);
	const float dw = d_lambda * (0.5f * (jv_before + jv_after));
	io_substep_work += dw; io_dof_work += dw;
}

void solve_motor_angle(AngleConstraintPart &part, LocalSolverBody &a, LocalSolverBody &b, float &io_substep_work, float &io_dof_work) noexcept {
	const float old_l = part.total_lambda;
	const float jv_before = SimdVec3::dot(part.axis, b.omega - a.omega);
	if (!part.solve_velocity(a, b)) return;
	const float d_lambda = part.total_lambda - old_l;
	const float jv_after = SimdVec3::dot(part.axis, b.omega - a.omega);
	const float dw = d_lambda * (0.5f * (jv_before + jv_after));
	io_substep_work += dw; io_dof_work += dw;
}

void solve_velocity_entry(LocalSolverBody &a, LocalSolverBody &b, ConstraintEntry &e) noexcept {
	if (e.point.is_active()) {
		if (e.desc.yield_force_n > 0.0f && e.last_dt > 0.0f) (void)detail::solve_point_yield(e.point, a, b, e.desc.yield_force_n * e.last_dt, e.yielded);
		else e.point.solve_velocity(a, b);
	}
	if (e.rotation.is_active()) e.rotation.solve_velocity(a, b);
	// Solve motors BEFORE hard limits so limits always have final authority and cannot be overshot.
	const bool sixdof = (e.desc.kind == ConstraintKind::SixDof);
	const bool primary_motor = e.desc.motor.is_active() || (sixdof && (e.desc.dof_motor_mask & 0x07u) != 0u);
	const bool angular_motor = e.desc.motor.is_active() || (sixdof && (e.desc.secondary_motor.is_active() || (e.desc.dof_motor_mask & 0x38u) != 0u));
	if (e.motor_linear.is_active()) {
		if (primary_motor) solve_motor_axis(e.motor_linear, a, b, e.substep_motor_work, e.dof_motor_work_substep[0]);
		else e.motor_linear.solve_velocity(a, b);
	}
	for (uint32_t i = 0u; i < 2u; ++i) {
		if (e.motor_linear_extra[i].is_active()) {
			if (primary_motor) solve_motor_axis(e.motor_linear_extra[i], a, b, e.substep_motor_work, e.dof_motor_work_substep[1u + i]);
			else e.motor_linear_extra[i].solve_velocity(a, b);
		}
	}
	if (e.motor_angular.is_active()) {
		if (angular_motor) solve_motor_angle(e.motor_angular, a, b, e.substep_motor_work, e.dof_motor_work_substep[3]);
		else e.motor_angular.solve_velocity(a, b);
	}
	if (e.secondary_motor_angular.is_active()) solve_motor_angle(e.secondary_motor_angular, a, b, e.substep_motor_work, e.dof_motor_work_substep[4]);
	if (e.secondary_motor_angular_z.is_active()) solve_motor_angle(e.secondary_motor_angular_z, a, b, e.substep_motor_work, e.dof_motor_work_substep[5]);
	for (uint32_t i = 0u; i < 3u; ++i) {
		if (e.linear[i].is_active()) e.linear[i].solve_velocity(a, b);
		if (e.angular[i].is_active()) e.angular[i].solve_velocity(a, b);
	}
	if (e.dual.is_active()) e.dual.solve_velocity(a, b);
}

} // namespace

namespace detail {

LocalSolverBody make_ground_body(const SimdVec3 &pos, const SimdQuat &rot) noexcept {
	LocalSolverBody g{};
	g.pos = pos;
	g.rot = rot.normalized_or_identity();
	return g;
}

void build_basis(const SimdVec3 &axis, const SimdVec3 &normal_hint, SimdVec3 &out_a, SimdVec3 &out_n1, SimdVec3 &out_n2) noexcept {
	out_a = axis.normalized_or(SimdVec3::unit_x());
	out_n1 = ortho_against(normal_hint, out_a);
	out_n2 = SimdVec3::cross(out_a, out_n1).normalized_or(out_a.perpendicular());
}

float wrap_angle(float angle) noexcept { return std::remainder(angle, units::kTwoPiF); }

float signed_angle(const SimdVec3 &n_ref, const SimdVec3 &n_cur, const SimdVec3 &axis) noexcept {
	return std::atan2(SimdVec3::dot(SimdVec3::cross(n_ref, n_cur), axis), SimdVec3::dot(n_ref, n_cur));
}

SimdVec3 mask_lin_dof(const LocalSolverBody &b, const SimdVec3 &v) noexcept {
	if ((b.dof_mask & matter::kDofTranslationMask) == matter::kDofTranslationMask) return v;
	return SimdVec3(
		(b.dof_mask & matter::kDofTx) != 0u ? v.x() : 0.0f,
		(b.dof_mask & matter::kDofTy) != 0u ? v.y() : 0.0f,
		(b.dof_mask & matter::kDofTz) != 0u ? v.z() : 0.0f);
}

SimdVec3 mask_ang_dof(const LocalSolverBody &b, const SimdVec3 &v) noexcept {
	if ((b.dof_mask & matter::kDofRotationMask) == matter::kDofRotationMask) return v;
	return SimdVec3(
		(b.dof_mask & matter::kDofRx) != 0u ? v.x() : 0.0f,
		(b.dof_mask & matter::kDofRy) != 0u ? v.y() : 0.0f,
		(b.dof_mask & matter::kDofRz) != 0u ? v.z() : 0.0f);
}

float effective_inv_mass_axis(const LocalSolverBody &b, const SimdVec3 &axis) noexcept {
	if (!b.is_dynamic()) return 0.0f;
	if ((b.dof_mask & matter::kDofTranslationMask) == matter::kDofTranslationMask) return b.inv_mass * axis.length_sq();
	return b.inv_mass * SimdVec3::dot(axis, mask_lin_dof(b, axis));
}

SimdVec3 effective_inv_mass_diag(const LocalSolverBody &b) noexcept {
	if (!b.is_dynamic()) return SimdVec3::zero();
	return mask_lin_dof(b, SimdVec3(b.inv_mass, b.inv_mass, b.inv_mass));
}

SimdMat44 effective_inv_inertia(const LocalSolverBody &b) noexcept {
	if (!b.is_dynamic()) return SimdMat44::zero();
	if ((b.dof_mask & matter::kDofRotationMask) == matter::kDofRotationMask) return b.world_inv_inertia;
	const float rx = (b.dof_mask & matter::kDofRx) != 0u ? 1.0f : 0.0f;
	const float ry = (b.dof_mask & matter::kDofRy) != 0u ? 1.0f : 0.0f;
	const float rz = (b.dof_mask & matter::kDofRz) != 0u ? 1.0f : 0.0f;
	auto mask_col = [&](const math::SimdVec4 &col, float pj) noexcept {
		return math::SimdVec4(col.x() * rx * pj, col.y() * ry * pj, col.z() * rz * pj, 0.0f);
	};
	return SimdMat44(
		mask_col(b.world_inv_inertia.c[0], rx),
		mask_col(b.world_inv_inertia.c[1], ry),
		mask_col(b.world_inv_inertia.c[2], rz),
		math::SimdVec4(0.0f, 0.0f, 0.0f, 1.0f));
}

float unwrap_angle(ConstraintEntry &e, float raw_angle, bool enable_limits, float lo, float hi) noexcept {
	if (!e.has_unwrapped_angle) {
		float best = raw_angle;
		if (enable_limits && lo <= hi) {
			const float mid = 0.5f * (lo + hi);
			best = mid + wrap_angle(raw_angle - mid);
		}
		e.unwrapped_angle = best;
		e.has_unwrapped_angle = true;
		return best;
	}
	e.unwrapped_angle += wrap_angle(raw_angle - e.unwrapped_angle);
	return e.unwrapped_angle;
}

void apply_body_impulse(LocalSolverBody &b, const SimdVec3 &lin, const SimdVec3 &ang) noexcept {
	if (!b.is_dynamic()) return;
	b.vel += mask_lin_dof(b, lin) * b.inv_mass;
	b.omega += effective_inv_inertia(b).transform_dir(ang);
}

void apply_body_pos_delta(LocalSolverBody &b, const SimdVec3 &dpos, const SimdVec3 &drot_vec) noexcept {
	if (!b.is_dynamic()) return;
	b.pos += mask_lin_dof(b, dpos);
	const SimdVec3 masked_rot = mask_ang_dof(b, drot_vec);
	if (masked_rot.length_sq() > 1.0e-16f) {
		b.rot = (SimdQuat::from_rotation_vector(masked_rot) * b.rot).normalized();
		const SimdQuat q_eff = (b.inertia_rot.x() == 0.0f && b.inertia_rot.y() == 0.0f && b.inertia_rot.z() == 0.0f)
			? b.rot
			: (b.rot * b.inertia_rot).normalized();
		const SimdMat44 r = SimdMat44::from_quat(q_eff);
		const SimdMat44 scaled(r.c[0] * b.inv_inertia_diag.x(), r.c[1] * b.inv_inertia_diag.y(), r.c[2] * b.inv_inertia_diag.z(), math::SimdVec4::zero());
		b.world_inv_inertia = scaled * r.transposed_3x3();
	}
}

void setup_limit_axis(AxisConstraintPart &part, const LocalSolverBody &a, const SimdVec3 &r1u, const LocalSolverBody &b, const SimdVec3 &r2, const SimdVec3 &axis, float val, float lo, float hi) noexcept {
	if (lo == hi) { part.calculate_constraint_properties(a, r1u, b, r2, axis); part.min_lambda = -kInfLambda; part.max_lambda = kInfLambda; }
	else if (val <= lo) { part.calculate_constraint_properties(a, r1u, b, r2, axis); part.min_lambda = 0.0f; part.max_lambda = kInfLambda; }
	else if (val >= hi) { part.calculate_constraint_properties(a, r1u, b, r2, axis); part.min_lambda = -kInfLambda; part.max_lambda = 0.0f; }
	else part.deactivate();
}

void setup_limit_angle(AngleConstraintPart &part, const LocalSolverBody &a, const LocalSolverBody &b, const SimdVec3 &axis, float val, float lo, float hi) noexcept {
	if (lo == hi) { part.calculate_constraint_properties(a, b, axis); part.min_lambda = -kInfLambda; part.max_lambda = kInfLambda; }
	else if (val <= lo) { part.calculate_constraint_properties(a, b, axis); part.min_lambda = 0.0f; part.max_lambda = kInfLambda; }
	else if (val >= hi) { part.calculate_constraint_properties(a, b, axis); part.min_lambda = -kInfLambda; part.max_lambda = 0.0f; }
	else part.deactivate();
}

void solve_limit_axis_pos(LocalSolverBody &a, const SimdVec3 &r1u, LocalSolverBody &b, const SimdVec3 &r2, const SimdVec3 &axis, float val, float lo, float hi, float baumgarte) noexcept {
	if (lo == hi) AxisConstraintPart::solve_position(a, r1u, b, r2, axis, val - lo, baumgarte);
	else if (val < lo) AxisConstraintPart::solve_position(a, r1u, b, r2, axis, val - lo, baumgarte);
	else if (val > hi) AxisConstraintPart::solve_position(a, r1u, b, r2, axis, val - hi, baumgarte);
}

void solve_limit_angle_pos(LocalSolverBody &a, LocalSolverBody &b, const SimdVec3 &axis, float val, float lo, float hi, float baumgarte, bool wrap_eq) noexcept {
	if (lo == hi) AngleConstraintPart::solve_position(a, b, axis, wrap_eq ? wrap_angle(val - lo) : (val - lo), baumgarte);
	else if (val < lo) AngleConstraintPart::solve_position(a, b, axis, val - lo, baumgarte);
	else if (val > hi) AngleConstraintPart::solve_position(a, b, axis, val - hi, baumgarte);
}

} // namespace detail

void Ldlt3::factor(float a00, float a01, float a02, float a11, float a12, float a22) noexcept {
	inv_d0 = (a00 > kMassEps) ? (1.0f / a00) : 0.0f;
	l10 = a01 * inv_d0; l20 = a02 * inv_d0;
	const float d1 = a11 - l10 * l10 * a00;
	inv_d1 = (d1 > kMassEps) ? (1.0f / d1) : 0.0f;
	l21 = (a12 - l20 * l10 * a00) * inv_d1;
	const float d2 = a22 - l20 * l20 * a00 - l21 * l21 * d1;
	inv_d2 = (d2 > kMassEps) ? (1.0f / d2) : 0.0f;
	valid = (inv_d0 > 0.0f || inv_d1 > 0.0f || inv_d2 > 0.0f);
}

SimdVec3 Ldlt3::solve(const SimdVec3 &rhs) const noexcept {
	const float y0 = rhs.x(), y1 = rhs.y() - l10 * y0, y2 = rhs.z() - l20 * y0 - l21 * y1;
	const float z2 = y2 * inv_d2, z1 = y1 * inv_d1 - l21 * z2;
	return SimdVec3(y0 * inv_d0 - l10 * z1 - l20 * z2, z1, z2);
}

void AxisConstraintPart::calculate_constraint_properties(const LocalSolverBody &a, const SimdVec3 &r1_plus_u, const LocalSolverBody &b, const SimdVec3 &r2, const SimdVec3 &world_axis, float in_bias, float in_softness) noexcept {
	axis = world_axis;
	r1_x_axis = SimdVec3::cross(r1_plus_u, world_axis);
	r2_x_axis = SimdVec3::cross(r2, world_axis);
	const float k = effective_mass_linear(a, r1_x_axis, b, r2_x_axis, world_axis, inv_i1_r1_x_axis, inv_i2_r2_x_axis) + in_softness;
	inv_effective_mass = (k > kMassEps) ? (1.0f / k) : 0.0f;
	softness = in_softness; bias = in_bias;
}

void AxisConstraintPart::calculate_spring_properties(const LocalSolverBody &a, const SimdVec3 &r1_plus_u, const LocalSolverBody &b, const SimdVec3 &r2, const SimdVec3 &world_axis, float dt, float pos_err, const SpringSettings &spring) noexcept {
	axis = world_axis;
	r1_x_axis = SimdVec3::cross(r1_plus_u, world_axis);
	r2_x_axis = SimdVec3::cross(r2, world_axis);
	compute_spring_params(effective_mass_linear(a, r1_x_axis, b, r2_x_axis, world_axis, inv_i1_r1_x_axis, inv_i2_r2_x_axis), dt, pos_err, spring, inv_effective_mass, bias, softness);
	min_lambda = -kInfLambda; max_lambda = kInfLambda;
}

void AxisConstraintPart::calculate_motor_properties(const LocalSolverBody &a, const SimdVec3 &r1_plus_u, const LocalSolverBody &b, const SimdVec3 &r2, const SimdVec3 &world_axis, float dt, float pos_err, const MotorSettings &motor) noexcept {
	axis = world_axis;
	r1_x_axis = SimdVec3::cross(r1_plus_u, world_axis);
	r2_x_axis = SimdVec3::cross(r2, world_axis);
	compute_motor_params(effective_mass_linear(a, r1_x_axis, b, r2_x_axis, world_axis, inv_i1_r1_x_axis, inv_i2_r2_x_axis), dt, pos_err, motor, inv_effective_mass, bias, softness, min_lambda, max_lambda);
}

void AxisConstraintPart::warm_start(LocalSolverBody &a, LocalSolverBody &b, float scale) noexcept {
	total_lambda = std::clamp(total_lambda * scale, min_lambda, max_lambda);
	if (total_lambda == 0.0f) return;
	const SimdVec3 lin = axis * total_lambda;
	if (a.is_dynamic()) { a.vel -= detail::mask_lin_dof(a, lin) * a.inv_mass; a.omega -= inv_i1_r1_x_axis * total_lambda; }
	if (b.is_dynamic()) { b.vel += detail::mask_lin_dof(b, lin) * b.inv_mass; b.omega += inv_i2_r2_x_axis * total_lambda; }
}

bool AxisConstraintPart::solve_velocity(LocalSolverBody &a, LocalSolverBody &b) noexcept {
	const float jv = SimdVec3::dot(axis, b.vel - a.vel) + SimdVec3::dot(r2_x_axis, b.omega) - SimdVec3::dot(r1_x_axis, a.omega);
	const float old_l = total_lambda;
	total_lambda = std::clamp(old_l - inv_effective_mass * (jv + bias + softness * old_l), min_lambda, max_lambda);
	const float applied = total_lambda - old_l;
	if (applied == 0.0f) return false;
	const SimdVec3 lin = axis * applied;
	if (a.is_dynamic()) { a.vel -= detail::mask_lin_dof(a, lin) * a.inv_mass; a.omega -= inv_i1_r1_x_axis * applied; }
	if (b.is_dynamic()) { b.vel += detail::mask_lin_dof(b, lin) * b.inv_mass; b.omega += inv_i2_r2_x_axis * applied; }
	return true;
}

bool AxisConstraintPart::solve_position(LocalSolverBody &a, const SimdVec3 &r1_plus_u, LocalSolverBody &b, const SimdVec3 &r2, const SimdVec3 &world_axis, float c_err, float baumgarte) noexcept {
	if (std::abs(c_err) <= 1.0e-7f) return false;
	SimdVec3 i1, i2;
	const float k = effective_mass_linear(a, SimdVec3::cross(r1_plus_u, world_axis), b, SimdVec3::cross(r2, world_axis), world_axis, i1, i2);
	if (k <= kMassEps) return false;
	const float lambda = -baumgarte * c_err / k;
	const SimdVec3 lin = world_axis * lambda;
	detail::apply_body_pos_delta(a, -detail::mask_lin_dof(a, lin) * a.inv_mass, -i1 * lambda);
	detail::apply_body_pos_delta(b, detail::mask_lin_dof(b, lin) * b.inv_mass, i2 * lambda);
	return true;
}

void AngleConstraintPart::calculate_constraint_properties(const LocalSolverBody &a, const LocalSolverBody &b, const SimdVec3 &world_axis, float in_bias, float in_softness) noexcept {
	axis = world_axis;
	const float k = effective_mass_angular(a, b, world_axis, inv_i1_axis, inv_i2_axis) + in_softness;
	inv_effective_mass = (k > kMassEps) ? (1.0f / k) : 0.0f;
	softness = in_softness; bias = in_bias;
}

void AngleConstraintPart::calculate_spring_properties(const LocalSolverBody &a, const LocalSolverBody &b, const SimdVec3 &world_axis, float dt, float angle_err, const SpringSettings &spring) noexcept {
	axis = world_axis;
	compute_spring_params(effective_mass_angular(a, b, world_axis, inv_i1_axis, inv_i2_axis), dt, angle_err, spring, inv_effective_mass, bias, softness);
	min_lambda = -kInfLambda; max_lambda = kInfLambda;
}

void AngleConstraintPart::calculate_motor_properties(const LocalSolverBody &a, const LocalSolverBody &b, const SimdVec3 &world_axis, float dt, float angle_err, const MotorSettings &motor) noexcept {
	axis = world_axis;
	compute_motor_params(effective_mass_angular(a, b, world_axis, inv_i1_axis, inv_i2_axis), dt, angle_err, motor, inv_effective_mass, bias, softness, min_lambda, max_lambda);
}

void AngleConstraintPart::warm_start(LocalSolverBody &a, LocalSolverBody &b, float scale) noexcept {
	total_lambda = std::clamp(total_lambda * scale, min_lambda, max_lambda);
	if (total_lambda == 0.0f) return;
	if (a.is_dynamic()) a.omega -= inv_i1_axis * total_lambda;
	if (b.is_dynamic()) b.omega += inv_i2_axis * total_lambda;
}

bool AngleConstraintPart::solve_velocity(LocalSolverBody &a, LocalSolverBody &b) noexcept {
	const float old_l = total_lambda;
	total_lambda = std::clamp(old_l - inv_effective_mass * (SimdVec3::dot(axis, b.omega - a.omega) + bias + softness * old_l), min_lambda, max_lambda);
	const float applied = total_lambda - old_l;
	if (applied == 0.0f) return false;
	if (a.is_dynamic()) a.omega -= inv_i1_axis * applied;
	if (b.is_dynamic()) b.omega += inv_i2_axis * applied;
	return true;
}

bool AngleConstraintPart::solve_position(LocalSolverBody &a, LocalSolverBody &b, const SimdVec3 &world_axis, float angle_err, float baumgarte) noexcept {
	if (std::abs(angle_err) <= 1.0e-7f) return false;
	SimdVec3 i1, i2;
	const float k = effective_mass_angular(a, b, world_axis, i1, i2);
	if (k <= kMassEps) return false;
	const float lambda = -baumgarte * angle_err / k;
	detail::apply_body_pos_delta(a, SimdVec3::zero(), -i1 * lambda);
	detail::apply_body_pos_delta(b, SimdVec3::zero(), i2 * lambda);
	return true;
}

void PointConstraintPart::calculate_constraint_properties(const LocalSolverBody &a, const SimdVec3 &in_r1, const LocalSolverBody &b, const SimdVec3 &in_r2) noexcept {
	r1 = in_r1; r2 = in_r2;
	const SimdVec3 ma = detail::effective_inv_mass_diag(a);
	const SimdVec3 mb = detail::effective_inv_mass_diag(b);
	float a00 = ma.x() + mb.x(), a01 = 0.0f, a02 = 0.0f, a11 = ma.y() + mb.y(), a12 = 0.0f, a22 = ma.z() + mb.z();
	if (a.is_dynamic()) accumulate_sym_mat3(r1, detail::effective_inv_inertia(a), a00, a01, a02, a11, a12, a22);
	if (b.is_dynamic()) accumulate_sym_mat3(r2, detail::effective_inv_inertia(b), a00, a01, a02, a11, a12, a22);
	solver.factor(a00, a01, a02, a11, a12, a22);
}

void PointConstraintPart::warm_start(LocalSolverBody &a, LocalSolverBody &b, float scale) noexcept {
	total_lambda *= scale;
	if (total_lambda.is_near_zero(1.0e-20f)) return;
	detail::apply_body_impulse(a, -total_lambda, -SimdVec3::cross(r1, total_lambda));
	detail::apply_body_impulse(b, total_lambda, SimdVec3::cross(r2, total_lambda));
}

bool PointConstraintPart::solve_velocity(LocalSolverBody &a, LocalSolverBody &b) noexcept {
	const SimdVec3 v_rel = (b.vel + SimdVec3::cross(b.omega, r2)) - (a.vel + SimdVec3::cross(a.omega, r1));
	const SimdVec3 dl = solver.solve(-v_rel);
	if (dl.is_near_zero(1.0e-20f)) return false;
	total_lambda += dl;
	detail::apply_body_impulse(a, -dl, -SimdVec3::cross(r1, dl));
	detail::apply_body_impulse(b, dl, SimdVec3::cross(r2, dl));
	return true;
}

bool PointConstraintPart::solve_position(LocalSolverBody &a, const SimdVec3 &in_r1, LocalSolverBody &b, const SimdVec3 &in_r2, float baumgarte) noexcept {
	const SimdVec3 c_err = (b.pos + in_r2) - (a.pos + in_r1);
	if (c_err.length_sq() <= 1.0e-14f) return false;
	PointConstraintPart tmp{};
	tmp.calculate_constraint_properties(a, in_r1, b, in_r2);
	if (!tmp.solver.valid) return false;
	const SimdVec3 dl = tmp.solver.solve(c_err * (-baumgarte));
	detail::apply_body_pos_delta(a, -detail::mask_lin_dof(a, dl) * a.inv_mass, -detail::effective_inv_inertia(a).transform_dir(SimdVec3::cross(in_r1, dl)));
	detail::apply_body_pos_delta(b, detail::mask_lin_dof(b, dl) * b.inv_mass, detail::effective_inv_inertia(b).transform_dir(SimdVec3::cross(in_r2, dl)));
	return true;
}

void RotationConstraintPart::calculate_constraint_properties(const LocalSolverBody &a, const LocalSolverBody &b) noexcept {
	float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a11 = 0.0f, a12 = 0.0f, a22 = 0.0f;
	auto add_m = [&](const SimdMat44 &m) noexcept {
		a00 += m.c[0].x(); a01 += 0.5f * (m.c[0].y() + m.c[1].x()); a02 += 0.5f * (m.c[0].z() + m.c[2].x());
		a11 += m.c[1].y(); a12 += 0.5f * (m.c[1].z() + m.c[2].y()); a22 += m.c[2].z();
	};
	if (a.is_dynamic()) add_m(detail::effective_inv_inertia(a));
	if (b.is_dynamic()) add_m(detail::effective_inv_inertia(b));
	solver.factor(a00, a01, a02, a11, a12, a22);
}

void RotationConstraintPart::warm_start(LocalSolverBody &a, LocalSolverBody &b, float scale) noexcept {
	total_lambda *= scale;
	if (total_lambda.is_near_zero(1.0e-20f)) return;
	detail::apply_body_impulse(a, SimdVec3::zero(), -total_lambda);
	detail::apply_body_impulse(b, SimdVec3::zero(), total_lambda);
}

bool RotationConstraintPart::solve_velocity(LocalSolverBody &a, LocalSolverBody &b) noexcept {
	const SimdVec3 dl = solver.solve(a.omega - b.omega);
	if (dl.is_near_zero(1.0e-20f)) return false;
	total_lambda += dl;
	detail::apply_body_impulse(a, SimdVec3::zero(), -dl);
	detail::apply_body_impulse(b, SimdVec3::zero(), dl);
	return true;
}

bool RotationConstraintPart::solve_position(LocalSolverBody &a, LocalSolverBody &b, const SimdQuat &ref_rel_rot, float baumgarte) noexcept {
	SimdQuat q_err = b.rot * (a.rot * ref_rel_rot).normalized().conjugate();
	if (q_err.w() < 0.0f) q_err = SimdQuat(-q_err.x(), -q_err.y(), -q_err.z(), -q_err.w());
	SimdVec3 err_axis;
	float err_angle = 0.0f;
	q_err.to_axis_angle(err_axis, err_angle);
	if (std::abs(err_angle) <= 1.0e-7f) return false;
	RotationConstraintPart tmp{};
	tmp.calculate_constraint_properties(a, b);
	if (!tmp.solver.valid) return false;
	const SimdVec3 dl = tmp.solver.solve(err_axis * (-baumgarte * err_angle));
	detail::apply_body_pos_delta(a, SimdVec3::zero(), -detail::effective_inv_inertia(a).transform_dir(dl));
	detail::apply_body_pos_delta(b, SimdVec3::zero(), detail::effective_inv_inertia(b).transform_dir(dl));
	return true;
}

void ConstraintEntry::reset_impulses() noexcept {
	point.deactivate(); rotation.deactivate();
	for (uint32_t i = 0u; i < 3u; ++i) { linear[i].deactivate(); angular[i].deactivate(); }
	motor_linear.deactivate(); motor_linear_extra[0].deactivate(); motor_linear_extra[1].deactivate();
	motor_angular.deactivate();
	secondary_motor_angular.deactivate(); secondary_motor_angular_z.deactivate();
	dual.deactivate();
	reaction.linear_impulse_vec = SimdVec3::zero(); reaction.angular_impulse_vec = SimdVec3::zero();
	reaction.linear_impulse = 0.0f; reaction.angular_impulse = 0.0f;
	reaction.motor_work_joules = 0.0f; reaction.positive_motor_work_joules = 0.0f;
	reaction.peak_substep_impulse = 0.0f; reaction.solved = false; substep_solved = false;
	lin_imp_base = SimdVec3::zero(); ang_imp_base = SimdVec3::zero();
	lin_mag_base = 0.0f; ang_mag_base = 0.0f; peak_force_n = 0.0f; peak_torque_nm = 0.0f;
	substep_motor_work = 0.0f; yielded = false; detail::reset_dof_motor_telemetry(*this);
	if (!initialized) { unwrapped_angle = 0.0f; has_unwrapped_angle = false; }
}

Result<ConstraintHandle> ConstraintBank::create(const ConstraintDesc &desc) noexcept {
	ConstraintEntry entry{};
	entry.desc = desc;
	auto res = m_entries.insert(entry);
	if (!res.ok()) return res.error();
	if (ConstraintEntry *stored = m_entries.find(res.value())) stored->handle = res.value();
	return res.value();
}

void ConstraintSolver::setup_velocity_constraints(std::span<const LocalSolverBody> bodies, std::span<ConstraintEntry> entries, float dt) noexcept {
	for (ConstraintEntry &e : entries) {
		if (!e.desc.enabled || e.reaction.broken || dt <= 0.0f || !is_valid_pair(e.desc.body_a, e.desc.body_b, bodies.size())) { e.reset_impulses(); continue; }
		const LocalSolverBody ground = detail::make_ground_body(e.desc.ground_pos, e.desc.ground_rot);
		const LocalSolverBody &a = (e.desc.body_a == kInvalidIndex) ? ground : bodies[e.desc.body_a];
		const LocalSolverBody &b = (e.desc.body_b == kInvalidIndex) ? ground : bodies[e.desc.body_b];
		if (!a.is_dynamic() && !b.is_dynamic()) { e.reset_impulses(); continue; }
		e.last_dt = dt; e.yielded = false; e.substep_motor_work = 0.0f; detail::prepare_dof_motor_substep(e);
		if (e.reaction_accumulating) {
			e.motor_work_base = e.reaction.motor_work_joules; e.pos_motor_work_base = e.reaction.positive_motor_work_joules; e.yield_work_base = e.reaction.yield_work_joules;
			e.lin_imp_base = e.reaction.linear_impulse_vec; e.ang_imp_base = e.reaction.angular_impulse_vec;
			e.lin_mag_base = e.reaction.linear_impulse; e.ang_mag_base = e.reaction.angular_impulse;
		} else {
			e.motor_work_base = 0.0f; e.pos_motor_work_base = 0.0f; e.yield_work_base = 0.0f;
			e.lin_imp_base = SimdVec3::zero(); e.ang_imp_base = SimdVec3::zero();
			e.lin_mag_base = 0.0f; e.ang_mag_base = 0.0f; e.peak_force_n = 0.0f; e.peak_torque_nm = 0.0f;
			e.reaction.motor_work_joules = 0.0f; e.reaction.positive_motor_work_joules = 0.0f; e.reaction.peak_substep_impulse = 0.0f; e.reaction.yield_work_joules = 0.0f;
		}
		switch (e.desc.kind) {
			case ConstraintKind::Fixed:
				e.point.calculate_constraint_properties(a, a.rot.rotate(e.desc.local_pos_a), b, b.rot.rotate(e.desc.local_pos_b));
				e.rotation.calculate_constraint_properties(a, b);
				break;
			case ConstraintKind::Point:
				e.point.calculate_constraint_properties(a, a.rot.rotate(e.desc.local_pos_a), b, b.rot.rotate(e.desc.local_pos_b));
				break;
			case ConstraintKind::Distance: setup_distance(a, b, e, dt); break;
			case ConstraintKind::Hinge: setup_hinge(a, b, e, dt); break;
			case ConstraintKind::Slider: setup_slider(a, b, e, dt); break;
			case ConstraintKind::Cone: setup_cone(a, b, e); break;
			default: detail::setup_ext_constraint(a, b, e, dt); break;
		}
		detail::apply_yield_setup(e, dt);
	}
}

void ConstraintSolver::warm_start(std::span<LocalSolverBody> bodies, std::span<ConstraintEntry> entries) noexcept {
	for (ConstraintEntry &e : entries) {
		if (!e.desc.enabled || e.reaction.broken || !is_valid_pair(e.desc.body_a, e.desc.body_b, bodies.size())) continue;
		LocalSolverBody ground = detail::make_ground_body(e.desc.ground_pos, e.desc.ground_rot);
		warm_start_entry((e.desc.body_a == kInvalidIndex) ? ground : bodies[e.desc.body_a], (e.desc.body_b == kInvalidIndex) ? ground : bodies[e.desc.body_b], e);
	}
}

void ConstraintSolver::solve_velocity(std::span<LocalSolverBody> bodies, std::span<ConstraintEntry> entries, uint32_t iterations, bool finalize_reactions_flag) noexcept {
	for (uint32_t iter = 0u; iter < iterations; ++iter) {
		for (ConstraintEntry &e : entries) {
			if (!e.desc.enabled || e.reaction.broken || !is_valid_pair(e.desc.body_a, e.desc.body_b, bodies.size())) continue;
			LocalSolverBody ground = detail::make_ground_body(e.desc.ground_pos, e.desc.ground_rot);
			solve_velocity_entry((e.desc.body_a == kInvalidIndex) ? ground : bodies[e.desc.body_a], (e.desc.body_b == kInvalidIndex) ? ground : bodies[e.desc.body_b], e);
		}
	}
	if (finalize_reactions_flag) finalize_reactions(bodies, entries);
}

void ConstraintSolver::finalize_reactions(std::span<const LocalSolverBody> bodies, std::span<ConstraintEntry> entries) noexcept {
	for (ConstraintEntry &e : entries) {
		if (!e.desc.enabled || e.reaction.broken || !is_valid_pair(e.desc.body_a, e.desc.body_b, bodies.size())) continue;
		const LocalSolverBody ground = detail::make_ground_body(e.desc.ground_pos, e.desc.ground_rot);
		const LocalSolverBody &a = (e.desc.body_a == kInvalidIndex) ? ground : bodies[e.desc.body_a];
		const LocalSolverBody &b = (e.desc.body_b == kInvalidIndex) ? ground : bodies[e.desc.body_b];
		detail::update_yield_work(a, b, e);
		detail::update_reaction(e);
	}
}

void ConstraintSolver::solve_position(std::span<LocalSolverBody> bodies, std::span<ConstraintEntry> entries, uint32_t iterations, float baumgarte) noexcept {
	for (uint32_t iter = 0u; iter < iterations; ++iter) {
		for (ConstraintEntry &e : entries) {
			if (!e.desc.enabled || e.reaction.broken || e.yielded || !is_valid_pair(e.desc.body_a, e.desc.body_b, bodies.size())) continue;
			LocalSolverBody ground = detail::make_ground_body(e.desc.ground_pos, e.desc.ground_rot);
			LocalSolverBody &a = (e.desc.body_a == kInvalidIndex) ? ground : bodies[e.desc.body_a];
			LocalSolverBody &b = (e.desc.body_b == kInvalidIndex) ? ground : bodies[e.desc.body_b];
			if (a.is_dynamic() || b.is_dynamic()) solve_core_position(a, b, e, baumgarte);
		}
	}
}

uint32_t ConstraintSolver::check_breakage(std::span<ConstraintEntry> entries, float dt, core::AlignedBuffer<ConstraintHandle> &out_broken_handles) noexcept {
	if (dt <= 0.0f) return 0u;
	uint32_t broken_count = 0u;
	for (ConstraintEntry &e : entries) {
		if (detail::update_fatigue_and_break(e, dt)) {
			(void)out_broken_handles.try_push_back(e.handle);
			++broken_count;
		}
	}
	return broken_count;
}

} // namespace boil::rigid

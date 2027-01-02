// Boil Physics Engine — Layer 5 Per-DOF Constraint Motor Telemetry
// SPDX-License-Identifier: MIT

#include "L5_domains/rigid/constraint_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace boil::rigid::detail {

void reset_dof_motor_telemetry(ConstraintEntry &e) noexcept {
	e.dof_telemetry = DofMotorTelemetry{};
	for (uint32_t k = 0u; k < 6u; ++k) {
		e.dof_motor_work_substep[k] = 0.0f;
		e.dof_motor_work_base[k] = 0.0f;
		e.dof_pos_motor_work_base[k] = 0.0f;
		e.dof_imp_base[k] = 0.0f;
		e.dof_imp_sq_dt_base[k] = 0.0f;
	}
}

void begin_step_dof_telemetry(ConstraintEntry &e) noexcept {
	reset_dof_motor_telemetry(e);
}

void prepare_dof_motor_substep(ConstraintEntry &e) noexcept {
	const bool accumulate = e.reaction_accumulating && e.dof_telemetry.solved;
	for (uint32_t k = 0u; k < 6u; ++k) {
		e.dof_motor_work_substep[k] = 0.0f;
		if (accumulate) {
			e.dof_imp_base[k] = e.dof_telemetry.impulse[k];
			e.dof_motor_work_base[k] = e.dof_telemetry.work_joules[k];
			e.dof_pos_motor_work_base[k] = e.dof_telemetry.positive_work_joules[k];
			e.dof_imp_sq_dt_base[k] = e.dof_telemetry.impulse_sq_over_dt[k];
		} else {
			e.dof_imp_base[k] = 0.0f;
			e.dof_motor_work_base[k] = 0.0f;
			e.dof_pos_motor_work_base[k] = 0.0f;
			e.dof_imp_sq_dt_base[k] = 0.0f;
			e.dof_telemetry.impulse[k] = 0.0f;
			e.dof_telemetry.work_joules[k] = 0.0f;
			e.dof_telemetry.positive_work_joules[k] = 0.0f;
			e.dof_telemetry.impulse_sq_over_dt[k] = 0.0f;
		}
	}
	if (!accumulate) {
		e.dof_telemetry.solved = false;
	}
}

void write_back_dof_motor_telemetry(ConstraintEntry &e) noexcept {
	const bool sixdof = (e.desc.kind == ConstraintKind::SixDof);
	const bool primary_motor = e.desc.motor.is_active() || (sixdof && (e.desc.dof_motor_mask & 0x07u) != 0u);
	const bool angular_motor = e.desc.motor.is_active() || (sixdof && (e.desc.secondary_motor.is_active() || (e.desc.dof_motor_mask & 0x38u) != 0u));
	const float lam[6] = {
		(primary_motor && e.motor_linear.is_active()) ? e.motor_linear.total_lambda : 0.0f,
		(primary_motor && e.motor_linear_extra[0].is_active()) ? e.motor_linear_extra[0].total_lambda : 0.0f,
		(primary_motor && e.motor_linear_extra[1].is_active()) ? e.motor_linear_extra[1].total_lambda : 0.0f,
		(angular_motor && e.motor_angular.is_active()) ? e.motor_angular.total_lambda : 0.0f,
		e.secondary_motor_angular.is_active() ? e.secondary_motor_angular.total_lambda : 0.0f,
		e.secondary_motor_angular_z.is_active() ? e.secondary_motor_angular_z.total_lambda : 0.0f,
	};
	const bool valid_dt = (e.last_dt > 0.0f && std::isfinite(e.last_dt));
	for (uint32_t k = 0u; k < 6u; ++k) {
		const float l = lam[k];
		const float w = e.dof_motor_work_substep[k];
		e.dof_telemetry.impulse[k] = e.dof_imp_base[k] + l;
		e.dof_telemetry.work_joules[k] = e.dof_motor_work_base[k] + w;
		e.dof_telemetry.positive_work_joules[k] = e.dof_pos_motor_work_base[k] + std::max(0.0f, w);
		e.dof_telemetry.impulse_sq_over_dt[k] = e.dof_imp_sq_dt_base[k] + (valid_dt ? (l * l / e.last_dt) : 0.0f);
	}
	e.dof_telemetry.solved = true;
}

} // namespace boil::rigid::detail

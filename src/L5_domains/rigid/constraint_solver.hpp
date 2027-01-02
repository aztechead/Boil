// Boil Physics Engine — Layer 5 Rigid Body Constraint Parts & Solver API
// SPDX-License-Identifier: MIT
#pragma once

#include "L0_core/slot_map.hpp"
#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L5_domains/rigid/constraint_types.hpp"

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::rigid {

/// Symmetric positive semi-definite 3x3 LDL^T factorization for block constraint solves.
struct Ldlt3 {
	float l10 = 0.0f, l20 = 0.0f, l21 = 0.0f;
	float inv_d0 = 0.0f, inv_d1 = 0.0f, inv_d2 = 0.0f;
	bool valid = false;
	void factor(float a00, float a01, float a02, float a11, float a12, float a22) noexcept;
	[[nodiscard]] math::SimdVec3 solve(const math::SimdVec3 &rhs) const noexcept;
};

/// 1D linear constraint part with Catto soft spring, unilateral limits, motor, and warm-start state.
struct AxisConstraintPart {
	math::SimdVec3 axis = math::SimdVec3::zero();
	math::SimdVec3 r1_x_axis = math::SimdVec3::zero(), r2_x_axis = math::SimdVec3::zero();
	math::SimdVec3 inv_i1_r1_x_axis = math::SimdVec3::zero(), inv_i2_r2_x_axis = math::SimdVec3::zero();
	float inv_effective_mass = 0.0f, softness = 0.0f, bias = 0.0f, total_lambda = 0.0f;
	float min_lambda = -1.0e30f, max_lambda = 1.0e30f;

	void deactivate() noexcept { inv_effective_mass = 0.0f; softness = 0.0f; bias = 0.0f; total_lambda = 0.0f; }
	[[nodiscard]] bool is_active() const noexcept { return inv_effective_mass > 0.0f; }
	void calculate_constraint_properties(const matter::LocalSolverBody &a, const math::SimdVec3 &r1_plus_u, const matter::LocalSolverBody &b, const math::SimdVec3 &r2, const math::SimdVec3 &world_axis, float in_bias = 0.0f, float in_softness = 0.0f) noexcept;
	void calculate_spring_properties(const matter::LocalSolverBody &a, const math::SimdVec3 &r1_plus_u, const matter::LocalSolverBody &b, const math::SimdVec3 &r2, const math::SimdVec3 &world_axis, float dt, float pos_err, const SpringSettings &spring) noexcept;
	void calculate_motor_properties(const matter::LocalSolverBody &a, const math::SimdVec3 &r1_plus_u, const matter::LocalSolverBody &b, const math::SimdVec3 &r2, const math::SimdVec3 &world_axis, float dt, float pos_err, const MotorSettings &motor) noexcept;
	void warm_start(matter::LocalSolverBody &a, matter::LocalSolverBody &b, float scale = 1.0f) noexcept;
	bool solve_velocity(matter::LocalSolverBody &a, matter::LocalSolverBody &b) noexcept;
	static bool solve_position(matter::LocalSolverBody &a, const math::SimdVec3 &r1_plus_u, matter::LocalSolverBody &b, const math::SimdVec3 &r2, const math::SimdVec3 &world_axis, float c_err, float baumgarte) noexcept;
};

/// 1D angular constraint part with Catto soft spring, unilateral limits, motor, and warm-start state.
struct AngleConstraintPart {
	math::SimdVec3 axis = math::SimdVec3::zero();
	math::SimdVec3 inv_i1_axis = math::SimdVec3::zero(), inv_i2_axis = math::SimdVec3::zero();
	float inv_effective_mass = 0.0f, softness = 0.0f, bias = 0.0f, total_lambda = 0.0f;
	float min_lambda = -1.0e30f, max_lambda = 1.0e30f;

	void deactivate() noexcept { inv_effective_mass = 0.0f; softness = 0.0f; bias = 0.0f; total_lambda = 0.0f; }
	[[nodiscard]] bool is_active() const noexcept { return inv_effective_mass > 0.0f; }
	void calculate_constraint_properties(const matter::LocalSolverBody &a, const matter::LocalSolverBody &b, const math::SimdVec3 &world_axis, float in_bias = 0.0f, float in_softness = 0.0f) noexcept;
	void calculate_spring_properties(const matter::LocalSolverBody &a, const matter::LocalSolverBody &b, const math::SimdVec3 &world_axis, float dt, float angle_err, const SpringSettings &spring) noexcept;
	void calculate_motor_properties(const matter::LocalSolverBody &a, const matter::LocalSolverBody &b, const math::SimdVec3 &world_axis, float dt, float angle_err, const MotorSettings &motor) noexcept;
	void warm_start(matter::LocalSolverBody &a, matter::LocalSolverBody &b, float scale = 1.0f) noexcept;
	bool solve_velocity(matter::LocalSolverBody &a, matter::LocalSolverBody &b) noexcept;
	static bool solve_position(matter::LocalSolverBody &a, matter::LocalSolverBody &b, const math::SimdVec3 &world_axis, float angle_err, float baumgarte) noexcept;
};

/// 3x3 block LDL^T point-to-point ball constraint (JNT-05).
struct PointConstraintPart {
	math::SimdVec3 r1 = math::SimdVec3::zero(), r2 = math::SimdVec3::zero(), total_lambda = math::SimdVec3::zero();
	Ldlt3 solver{};

	void deactivate() noexcept { solver.valid = false; total_lambda = math::SimdVec3::zero(); }
	[[nodiscard]] bool is_active() const noexcept { return solver.valid; }
	void calculate_constraint_properties(const matter::LocalSolverBody &a, const math::SimdVec3 &in_r1, const matter::LocalSolverBody &b, const math::SimdVec3 &in_r2) noexcept;
	void warm_start(matter::LocalSolverBody &a, matter::LocalSolverBody &b, float scale = 1.0f) noexcept;
	bool solve_velocity(matter::LocalSolverBody &a, matter::LocalSolverBody &b) noexcept;
	static bool solve_position(matter::LocalSolverBody &a, const math::SimdVec3 &in_r1, matter::LocalSolverBody &b, const math::SimdVec3 &in_r2, float baumgarte) noexcept;
};

/// 3x3 block LDL^T angular weld constraint (JNT-04).
struct RotationConstraintPart {
	math::SimdVec3 total_lambda = math::SimdVec3::zero();
	Ldlt3 solver{};

	void deactivate() noexcept { solver.valid = false; total_lambda = math::SimdVec3::zero(); }
	[[nodiscard]] bool is_active() const noexcept { return solver.valid; }
	void calculate_constraint_properties(const matter::LocalSolverBody &a, const matter::LocalSolverBody &b) noexcept;
	void warm_start(matter::LocalSolverBody &a, matter::LocalSolverBody &b, float scale = 1.0f) noexcept;
	bool solve_velocity(matter::LocalSolverBody &a, matter::LocalSolverBody &b) noexcept;
	static bool solve_position(matter::LocalSolverBody &a, matter::LocalSolverBody &b, const math::SimdQuat &ref_rel_rot, float baumgarte) noexcept;
};

/// General dual-body scalar Jacobian constraint (`j_lin_a, j_ang_a, j_lin_b, j_ang_b`) for Gear/Rack/Pulley.
struct DualAxisConstraintPart {
	math::SimdVec3 j_lin_a = math::SimdVec3::zero(), j_ang_a = math::SimdVec3::zero();
	math::SimdVec3 j_lin_b = math::SimdVec3::zero(), j_ang_b = math::SimdVec3::zero();
	math::SimdVec3 inv_i1_j = math::SimdVec3::zero(), inv_i2_j = math::SimdVec3::zero();
	float inv_effective_mass = 0.0f, total_lambda = 0.0f, min_lambda = -1.0e30f, max_lambda = 1.0e30f;

	void deactivate() noexcept { inv_effective_mass = 0.0f; total_lambda = 0.0f; }
	[[nodiscard]] bool is_active() const noexcept { return inv_effective_mass > 0.0f; }
	void calculate_constraint_properties(const matter::LocalSolverBody &a, const math::SimdVec3 &la, const math::SimdVec3 &aa, const matter::LocalSolverBody &b, const math::SimdVec3 &lb, const math::SimdVec3 &ab) noexcept;
	void warm_start(matter::LocalSolverBody &a, matter::LocalSolverBody &b, float scale = 1.0f) noexcept;
	bool solve_velocity(matter::LocalSolverBody &a, matter::LocalSolverBody &b) noexcept;
};

/// Per-DOF motor telemetry across the 6 joint axes (0..2 linear X/Y/Z, 3..5 angular X/Y/Z).
struct DofMotorTelemetry {
	float impulse[6]{};
	float work_joules[6]{};
	float positive_work_joules[6]{};
	float impulse_sq_over_dt[6]{};
	bool solved = false;
};

/// Runtime constraint record preserving warm-start impulses across simulation steps.
struct ConstraintEntry {
	ConstraintHandle handle = ConstraintHandle::invalid();
	ConstraintDesc desc{};
	ConstraintReaction reaction{};
	DofMotorTelemetry dof_telemetry{};
	PointConstraintPart point{};
	RotationConstraintPart rotation{};
	AxisConstraintPart linear[3]{};
	AngleConstraintPart angular[3]{};
	AxisConstraintPart motor_linear{};
	AxisConstraintPart motor_linear_extra[2]{};
	AngleConstraintPart motor_angular{}, secondary_motor_angular{}, secondary_motor_angular_z{};
	DualAxisConstraintPart dual{};
	float cached_length = 0.0f;
	float unwrapped_angle = 0.0f;
	float last_dt = 0.0f;
	float motor_work_base = 0.0f;
	float pos_motor_work_base = 0.0f;
	float substep_motor_work = 0.0f;
	float yield_work_base = 0.0f;
	math::SimdVec3 lin_imp_base = math::SimdVec3::zero();
	math::SimdVec3 ang_imp_base = math::SimdVec3::zero();
	float lin_mag_base = 0.0f;
	float ang_mag_base = 0.0f;
	float peak_force_n = 0.0f;
	float peak_torque_nm = 0.0f;
	float dof_motor_work_substep[6]{};
	float dof_motor_work_base[6]{};
	float dof_pos_motor_work_base[6]{};
	float dof_imp_base[6]{};
	float dof_imp_sq_dt_base[6]{};
	bool initialized = false;
	bool has_unwrapped_angle = false;
	bool reaction_accumulating = false;
	bool substep_solved = false;
	bool yielded = false;
	void reset_impulses() noexcept;
};

/// Generational storage bank preserving constraint warm-start state across frames.
class BOIL_EXPORT ConstraintBank {
public:
	[[nodiscard]] ErrorCode try_reserve(std::size_t capacity) noexcept { return m_entries.try_reserve(capacity); }
	[[nodiscard]] Result<ConstraintHandle> create(const ConstraintDesc &desc) noexcept;
	bool destroy(ConstraintHandle handle) noexcept { return m_entries.erase(handle); }
	[[nodiscard]] bool is_alive(ConstraintHandle handle) const noexcept { return m_entries.is_alive(handle); }
	[[nodiscard]] bool is_broken(ConstraintHandle h) const noexcept {
		const ConstraintEntry *e = m_entries.find(h);
		return e != nullptr && e->reaction.broken;
	}
	[[nodiscard]] const ConstraintReaction *reaction(ConstraintHandle h) const noexcept {
		const ConstraintEntry *e = m_entries.find(h);
		return (e != nullptr) ? &e->reaction : nullptr;
	}
	[[nodiscard]] const DofMotorTelemetry *dof_motor_telemetry(ConstraintHandle h) const noexcept {
		const ConstraintEntry *e = m_entries.find(h);
		return (e != nullptr) ? &e->dof_telemetry : nullptr;
	}
	void begin_step_reactions() noexcept;
	bool set_enabled(ConstraintHandle h, bool enabled) noexcept;
	[[nodiscard]] bool is_enabled(ConstraintHandle h) const noexcept;
	bool set_motor(ConstraintHandle h, MotorMode mode, float target, float max_effort) noexcept;
	bool set_dof_motor(ConstraintHandle h, uint32_t dof_index, MotorMode mode, float target, float max_effort, float kp = 200.0f, float kd = 25.0f) noexcept;
	bool set_limits(ConstraintHandle h, bool has_limits, float min_limit, float max_limit) noexcept;
	bool rebind(ConstraintHandle h, uint32_t new_a, math::SimdVec3 new_local_pos_a, uint32_t new_b, math::SimdVec3 new_local_pos_b, bool preserve_warm_start) noexcept;
	bool rebind_ex(
		ConstraintHandle h,
		uint32_t new_body_a, math::SimdVec3 new_local_pos_a,
		math::SimdVec3 new_local_axis_a, math::SimdVec3 new_local_normal_a,
		uint32_t new_body_b, math::SimdVec3 new_local_pos_b,
		math::SimdVec3 new_local_axis_b, math::SimdVec3 new_local_normal_b,
		math::SimdQuat new_ref_rel_rot, bool preserve_warm_start = true) noexcept;
	[[nodiscard]] bool has_non_colliding_joint(uint32_t slot_a, uint32_t slot_b) const noexcept;
	[[nodiscard]] ConstraintEntry *find(ConstraintHandle handle) noexcept { return m_entries.find(handle); }
	[[nodiscard]] const ConstraintEntry *find(ConstraintHandle handle) const noexcept { return m_entries.find(handle); }
	[[nodiscard]] std::span<ConstraintEntry> dense_span() noexcept { return m_entries.dense_span(); }
	[[nodiscard]] std::span<const ConstraintEntry> dense_span() const noexcept { return m_entries.dense_span(); }
	[[nodiscard]] std::size_t size() const noexcept { return m_entries.size(); }
	[[nodiscard]] bool empty() const noexcept { return m_entries.empty(); }
	void clear() noexcept { m_entries.clear(); }

private:
	core::SlotMap<ConstraintHandle, ConstraintEntry> m_entries;
};

/// Stateless constraint solver executing all 12 joint types on island-local `LocalSolverBody` spans.
class BOIL_EXPORT ConstraintSolver {
public:
	static void begin_step_reactions(std::span<ConstraintEntry> entries) noexcept;
	static void setup_velocity_constraints(std::span<const matter::LocalSolverBody> bodies, std::span<ConstraintEntry> entries, float dt) noexcept;
	static void warm_start(std::span<matter::LocalSolverBody> bodies, std::span<ConstraintEntry> entries) noexcept;
	static void solve_velocity(std::span<matter::LocalSolverBody> bodies, std::span<ConstraintEntry> entries, uint32_t iterations, bool finalize_reactions = true) noexcept;
	static void finalize_reactions(std::span<const matter::LocalSolverBody> bodies, std::span<ConstraintEntry> entries) noexcept;
	static void solve_position(std::span<matter::LocalSolverBody> bodies, std::span<ConstraintEntry> entries, uint32_t iterations, float baumgarte = 0.2f) noexcept;
	static uint32_t check_breakage(std::span<ConstraintEntry> entries, float dt, core::AlignedBuffer<ConstraintHandle> &out_broken_handles) noexcept;
};

namespace detail {
[[nodiscard]] matter::LocalSolverBody make_ground_body(
	const math::SimdVec3 &pos = math::SimdVec3::zero(),
	const math::SimdQuat &rot = math::SimdQuat::identity()) noexcept;
void build_basis(const math::SimdVec3 &axis, const math::SimdVec3 &normal_hint, math::SimdVec3 &out_a, math::SimdVec3 &out_n1, math::SimdVec3 &out_n2) noexcept;
[[nodiscard]] float wrap_angle(float angle) noexcept;
[[nodiscard]] float signed_angle(const math::SimdVec3 &n_ref, const math::SimdVec3 &n_cur, const math::SimdVec3 &axis) noexcept;
[[nodiscard]] math::SimdVec3 mask_lin_dof(const matter::LocalSolverBody &b, const math::SimdVec3 &v) noexcept;
[[nodiscard]] math::SimdVec3 mask_ang_dof(const matter::LocalSolverBody &b, const math::SimdVec3 &v) noexcept;
[[nodiscard]] float effective_inv_mass_axis(const matter::LocalSolverBody &b, const math::SimdVec3 &axis) noexcept;
[[nodiscard]] math::SimdVec3 effective_inv_mass_diag(const matter::LocalSolverBody &b) noexcept;
[[nodiscard]] math::SimdMat44 effective_inv_inertia(const matter::LocalSolverBody &b) noexcept;
[[nodiscard]] float unwrap_angle(ConstraintEntry &e, float raw_angle, bool enable_limits, float lo, float hi) noexcept;
void apply_body_impulse(matter::LocalSolverBody &b, const math::SimdVec3 &lin, const math::SimdVec3 &ang) noexcept;
void apply_body_pos_delta(matter::LocalSolverBody &b, const math::SimdVec3 &dpos, const math::SimdVec3 &drot_vec) noexcept;
void setup_limit_axis(AxisConstraintPart &part, const matter::LocalSolverBody &a, const math::SimdVec3 &r1u, const matter::LocalSolverBody &b, const math::SimdVec3 &r2, const math::SimdVec3 &axis, float val, float lo, float hi) noexcept;
void setup_limit_angle(AngleConstraintPart &part, const matter::LocalSolverBody &a, const matter::LocalSolverBody &b, const math::SimdVec3 &axis, float val, float lo, float hi) noexcept;
void solve_limit_axis_pos(matter::LocalSolverBody &a, const math::SimdVec3 &r1u, matter::LocalSolverBody &b, const math::SimdVec3 &r2, const math::SimdVec3 &axis, float val, float lo, float hi, float baumgarte) noexcept;
void solve_limit_angle_pos(matter::LocalSolverBody &a, matter::LocalSolverBody &b, const math::SimdVec3 &axis, float val, float lo, float hi, float baumgarte, bool wrap_eq = false) noexcept;
void setup_ext_constraint(const matter::LocalSolverBody &a, const matter::LocalSolverBody &b, ConstraintEntry &e, float dt) noexcept;
void solve_ext_position(matter::LocalSolverBody &a, matter::LocalSolverBody &b, ConstraintEntry &e, float baumgarte) noexcept;
void update_reaction(ConstraintEntry &e) noexcept;
void begin_step_dof_telemetry(ConstraintEntry &e) noexcept;
void prepare_dof_motor_substep(ConstraintEntry &e) noexcept;
void write_back_dof_motor_telemetry(ConstraintEntry &e) noexcept;
void reset_dof_motor_telemetry(ConstraintEntry &e) noexcept;
void apply_yield_setup(ConstraintEntry &e, float dt) noexcept;
bool solve_point_yield(PointConstraintPart &p, matter::LocalSolverBody &a, matter::LocalSolverBody &b, float max_imp, bool &out_yielded) noexcept;
void update_yield_work(const matter::LocalSolverBody &a, const matter::LocalSolverBody &b, ConstraintEntry &e) noexcept;
bool update_fatigue_and_break(ConstraintEntry &e, float dt) noexcept;
} // namespace detail

} // namespace boil::rigid

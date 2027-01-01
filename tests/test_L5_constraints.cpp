// Boil Physics Engine — Layer 5 Rigid Body Constraint Solver Tests (All 12 Joint Types)
// SPDX-License-Identifier: MIT

#include "doctest.h"
#include "L5_domains/rigid/constraint_solver.hpp"
#include <boil/units.hpp>
#include <cmath>
#include <span>

using boil::ConstraintHandle;
using boil::kInvalidIndex;
using boil::math::SimdMat44;
using boil::math::SimdQuat;
using boil::math::SimdVec3;
using boil::matter::LocalSolverBody;
using boil::rigid::ConstraintBank;
using boil::rigid::ConstraintDesc;
using boil::rigid::ConstraintEntry;
using boil::rigid::ConstraintKind;
using boil::rigid::ConstraintSolver;
using boil::rigid::MotorMode;

namespace {

void update_world_inv_inertia(LocalSolverBody &b) noexcept {
	if (!b.is_dynamic()) { b.world_inv_inertia = SimdMat44::zero(); return; }
	const SimdMat44 r = SimdMat44::from_quat(b.rot);
	const SimdMat44 scaled(r.c[0] * b.inv_inertia_diag.x(), r.c[1] * b.inv_inertia_diag.y(), r.c[2] * b.inv_inertia_diag.z(), boil::math::SimdVec4::zero());
	b.world_inv_inertia = scaled * r.transposed_3x3();
}

LocalSolverBody make_dynamic_body(const SimdVec3 &pos, float mass, const SimdVec3 &inertia, const SimdQuat &rot = SimdQuat::identity()) noexcept {
	LocalSolverBody b{};
	b.pos = pos; b.rot = rot.normalized(); b.inv_mass = 1.0f / mass;
	b.inv_inertia_diag = SimdVec3(1.0f / inertia.x(), 1.0f / inertia.y(), 1.0f / inertia.z());
	b.motion_type = 2u;
	update_world_inv_inertia(b);
	return b;
}

LocalSolverBody make_kinematic_body(const SimdVec3 &pos) noexcept {
	LocalSolverBody b{}; b.pos = pos; b.motion_type = 1u; return b;
}

void step_constraints(
	std::span<LocalSolverBody> bodies, std::span<ConstraintEntry> entries,
	float dt, uint32_t vel_iters = 20u, uint32_t pos_iters = 8u, const SimdVec3 &gravity = SimdVec3::zero()) noexcept {
	for (LocalSolverBody &b : bodies) { if (b.is_dynamic()) b.vel += gravity * dt; }
	ConstraintSolver::setup_velocity_constraints(bodies, entries, dt);
	ConstraintSolver::warm_start(bodies, entries);
	ConstraintSolver::solve_velocity(bodies, entries, vel_iters);
	for (LocalSolverBody &b : bodies) {
		if (b.motion_type == 0u) continue;
		b.pos += b.vel * dt;
		if (!b.omega.is_near_zero(1.0e-16f)) { b.rot = b.rot.integrate_angular_velocity(b.omega, dt); update_world_inv_inertia(b); }
	}
	ConstraintSolver::solve_position(bodies, entries, pos_iters, 0.35f);
}

float momentum_err(const LocalSolverBody &a, const LocalSolverBody &b, const SimdVec3 &expected) noexcept {
	const float ma = a.is_dynamic() ? (1.0f / a.inv_mass) : 0.0f;
	const float mb = b.is_dynamic() ? (1.0f / b.inv_mass) : 0.0f;
	return ((a.vel * ma + b.vel * mb) - expected).length();
}

} // namespace

TEST_SUITE("L5_Constraints") {

	TEST_CASE("JNT04_FixedJoint_MatchesWeldedSolid") {
		const float i_cube = 2.0f / 3.0f;
		LocalSolverBody bodies[2] = {
			make_dynamic_body(SimdVec3(-1.0f, 0.0f, 0.0f), 1.0f, SimdVec3(i_cube, i_cube, i_cube)),
			make_dynamic_body(SimdVec3(1.0f, 0.0f, 0.0f), 1.0f, SimdVec3(i_cube, i_cube, i_cube)),
		};
		ConstraintDesc desc{};
		desc.kind = ConstraintKind::Fixed; desc.body_a = 0u; desc.body_b = 1u;
		desc.local_pos_a = SimdVec3(1.0f, 0.0f, 0.0f); desc.local_pos_b = SimdVec3(-1.0f, 0.0f, 0.0f);
		ConstraintBank bank; REQUIRE(bank.create(desc).ok());

		// Off-center impulse J = (0, 2, 0) on body B (r = +1 -> tau_z = +2 N*m*s).
		const SimdVec3 impulse(0.0f, 2.0f, 0.0f);
		bodies[1].vel += impulse * bodies[1].inv_mass;
		for (int step = 0; step < 30; ++step) step_constraints(bodies, bank.dense_span(), 1.0f / 60.0f, 32u, 10u);

		const float expected_wz = impulse.y() / (2.0f * (i_cube + 1.0f)); // 0.6 rad/s
		CHECK(((bodies[0].vel + bodies[1].vel) * 0.5f).y() == doctest::Approx(1.0f).epsilon(1.0e-3f));
		CHECK(bodies[0].omega.z() == doctest::Approx(expected_wz).epsilon(5.0e-3f));
		CHECK(bodies[1].omega.z() == doctest::Approx(expected_wz).epsilon(5.0e-3f));
		const SimdVec3 pa = bodies[0].pos + bodies[0].rot.rotate(desc.local_pos_a);
		const SimdVec3 pb = bodies[1].pos + bodies[1].rot.rotate(desc.local_pos_b);
		CHECK((pb - pa).length() < 1.0e-3f);
		CHECK(momentum_err(bodies[0], bodies[1], impulse) < 1.0e-4f);
	}

	TEST_CASE("JNT05_PointJoint_ZeroGapAndFree3AxisSpin") {
		LocalSolverBody bodies[1] = {make_dynamic_body(SimdVec3(0.0f, -1.0f, 0.0f), 1.0f, SimdVec3(0.5f, 0.5f, 0.5f))};
		bodies[0].omega = SimdVec3(1.5f, 2.0f, -1.0f);
		ConstraintDesc desc{};
		desc.kind = ConstraintKind::Point; desc.body_a = kInvalidIndex; desc.body_b = 0u;
		desc.local_pos_b = SimdVec3(0.0f, 1.0f, 0.0f);
		ConstraintBank bank; REQUIRE(bank.create(desc).ok());
		for (int step = 0; step < 60; ++step) step_constraints(bodies, bank.dense_span(), 1.0f / 120.0f, 20u, 8u, SimdVec3(0.0f, -9.81f, 0.0f));
		CHECK((bodies[0].pos + bodies[0].rot.rotate(desc.local_pos_b)).length() < 1.0e-3f);
		CHECK(std::abs(bodies[0].omega.y()) > 1.5f);
	}

	TEST_CASE("JNT06_12_18_19_HingeJoint_LimitsAndMotors") {
		auto make_hinge = []() {
			ConstraintDesc d{};
			d.kind = ConstraintKind::Hinge; d.body_a = kInvalidIndex; d.body_b = 0u;
			d.local_axis_a = SimdVec3::unit_z(); d.local_axis_b = SimdVec3::unit_z();
			d.local_normal_a = SimdVec3::unit_x(); d.local_normal_b = SimdVec3::unit_x();
			return d;
		};
		SUBCASE("AxialSpinFreeAndLimitsHold") {
			LocalSolverBody bodies[1] = {make_dynamic_body(SimdVec3::zero(), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f))};
			bodies[0].omega = SimdVec3(3.0f, 5.0f, -4.0f);
			ConstraintDesc desc = make_hinge();
			desc.enable_limits = true; desc.min_limit = -0.5f; desc.max_limit = 0.5f;
			ConstraintBank bank; REQUIRE(bank.create(desc).ok());
			for (int step = 0; step < 60; ++step) step_constraints(bodies, bank.dense_span(), 1.0f / 120.0f, 24u, 10u);
			CHECK(std::abs(bodies[0].omega.x()) < 1.0e-3f);
			CHECK(std::abs(bodies[0].omega.y()) < 1.0e-3f);
			const SimdVec3 cx = bodies[0].rot.rotate(SimdVec3::unit_x());
			const float ang = std::atan2(cx.y(), cx.x());
			CHECK(ang >= -0.505f); CHECK(ang <= 0.505f);
		}
		SUBCASE("JNT18_TorqueCappedVelocityMotor") {
			LocalSolverBody bodies[1] = {make_dynamic_body(SimdVec3::zero(), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f))};
			ConstraintDesc desc = make_hinge();
			desc.motor.mode = MotorMode::Velocity; desc.motor.target_velocity = 10.0f; desc.motor.max_force_torque = 2.0f;
			ConstraintBank bank; REQUIRE(bank.create(desc).ok());
			for (int step = 0; step < 10; ++step) step_constraints(bodies, bank.dense_span(), 0.01f, 16u, 6u);
			CHECK(bodies[0].omega.z() == doctest::Approx(0.2f).epsilon(1.0e-3f));
		}
		SUBCASE("JNT19_PositionServoMotor") {
			LocalSolverBody bodies[1] = {make_dynamic_body(SimdVec3::zero(), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f))};
			ConstraintDesc desc = make_hinge();
			desc.motor.mode = MotorMode::Position; desc.motor.target_position = 1.0f;
			desc.motor.kp = 80.0f; desc.motor.kd = 18.0f; desc.motor.max_force_torque = 100.0f;
			ConstraintBank bank; REQUIRE(bank.create(desc).ok());
			for (int step = 0; step < 180; ++step) step_constraints(bodies, bank.dense_span(), 1.0f / 120.0f, 16u, 6u);
			const SimdVec3 cx = bodies[0].rot.rotate(SimdVec3::unit_x());
			CHECK(std::atan2(cx.y(), cx.x()) == doctest::Approx(1.0f).epsilon(1.0e-2f));
			CHECK(std::abs(bodies[0].omega.z()) < 0.05f);
		}
	}

	TEST_CASE("JNT07_15_16_SliderJoint_SpringDamperAndStops") {
		const float mass = 1.0f, k_spring = 200.0f;
		const float freq_hz = std::sqrt(k_spring / mass) / boil::units::kTwoPiF;
		ConstraintDesc desc{};
		desc.kind = ConstraintKind::Slider; desc.body_a = kInvalidIndex; desc.body_b = 0u;
		desc.local_axis_a = SimdVec3::unit_x(); desc.local_axis_b = SimdVec3::unit_x();
		desc.local_normal_a = SimdVec3::unit_y(); desc.local_normal_b = SimdVec3::unit_y();
		desc.spring.frequency_hz = freq_hz; desc.spring.damping_ratio = 0.6f;

		LocalSolverBody probe[1] = {make_dynamic_body(SimdVec3(0.5f, 0.0f, 0.0f), mass, SimdVec3(1.0f, 1.0f, 1.0f))};
		ConstraintBank probe_bank; REQUIRE(probe_bank.create(desc).ok());
		step_constraints(probe, probe_bank.dense_span(), 1.0e-4f, 16u, 0u);
		CHECK((probe[0].vel.x() / 1.0e-4f) == doctest::Approx(-100.0f).epsilon(2.0e-2f));

		LocalSolverBody bodies[1] = {make_dynamic_body(SimdVec3(0.5f, 0.2f, -0.1f), mass, SimdVec3(1.0f, 1.0f, 1.0f))};
		bodies[0].vel = SimdVec3(0.0f, 2.0f, -1.0f); bodies[0].omega = SimdVec3(1.0f, 1.0f, 1.0f);
		ConstraintBank bank; REQUIRE(bank.create(desc).ok());
		for (int step = 0; step < 240; ++step) step_constraints(bodies, bank.dense_span(), 1.0f / 120.0f, 16u, 6u);
		CHECK(std::abs(bodies[0].pos.x()) < 0.01f);
		CHECK(std::abs(bodies[0].pos.y()) < 1.0e-3f);
		CHECK(std::abs(bodies[0].pos.z()) < 1.0e-3f);
		CHECK(bodies[0].omega.length() < 1.0e-3f);
	}

	TEST_CASE("JNT11_DistanceRod_TensionAndCompression") {
		LocalSolverBody bodies[2] = {
			make_dynamic_body(SimdVec3(-1.0f, 0.0f, 0.0f), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f)),
			make_dynamic_body(SimdVec3(1.0f, 0.0f, 0.0f), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f)),
		};
		ConstraintDesc desc{};
		desc.kind = ConstraintKind::Distance; desc.body_a = 0u; desc.body_b = 1u;
		desc.min_limit = 2.0f; desc.max_limit = 2.0f;
		ConstraintBank bank; REQUIRE(bank.create(desc).ok());

		bodies[0].vel = SimdVec3(-5.0f, 0.0f, 0.0f); bodies[1].vel = SimdVec3(5.0f, 0.0f, 0.0f);
		for (int step = 0; step < 30; ++step) step_constraints(bodies, bank.dense_span(), 1.0f / 120.0f, 20u, 8u);
		CHECK((bodies[1].pos - bodies[0].pos).length() == doctest::Approx(2.0f).epsilon(1.0e-3f));

		bodies[0].vel = SimdVec3(5.0f, 0.0f, 0.0f); bodies[1].vel = SimdVec3(-5.0f, 0.0f, 0.0f);
		for (int step = 0; step < 30; ++step) step_constraints(bodies, bank.dense_span(), 1.0f / 120.0f, 20u, 8u);
		CHECK((bodies[1].pos - bodies[0].pos).length() == doctest::Approx(2.0f).epsilon(1.0e-3f));
	}

	TEST_CASE("ConeAndSwingTwist_RagdollLimits") {
		SUBCASE("ConeLimit") {
			LocalSolverBody bodies[1] = {make_dynamic_body(SimdVec3(0.0f, 1.0f, 0.0f), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f))};
			bodies[0].omega = SimdVec3(0.0f, 0.0f, 6.0f);
			ConstraintDesc desc{};
			desc.kind = ConstraintKind::Cone; desc.body_a = kInvalidIndex; desc.body_b = 0u;
			desc.local_pos_b = SimdVec3(0.0f, -1.0f, 0.0f);
			desc.local_axis_a = SimdVec3::unit_y(); desc.local_axis_b = SimdVec3::unit_y();
			desc.enable_limits = true; desc.max_limit = 0.4f;
			ConstraintBank bank; REQUIRE(bank.create(desc).ok());
			for (int step = 0; step < 60; ++step) step_constraints(bodies, bank.dense_span(), 1.0f / 120.0f, 20u, 8u);
			CHECK(std::acos(std::clamp(SimdVec3::dot(SimdVec3::unit_y(), bodies[0].rot.rotate(SimdVec3::unit_y())), -1.0f, 1.0f)) <= 0.415f);
		}
		SUBCASE("SwingTwistShoulderConeAndTwistClamp") {
			LocalSolverBody bodies[1] = {make_dynamic_body(SimdVec3::zero(), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f))};
			bodies[0].omega = SimdVec3(8.0f, 5.0f, 0.0f);
			ConstraintDesc desc{};
			desc.kind = ConstraintKind::SwingTwist; desc.body_a = kInvalidIndex; desc.body_b = 0u;
			desc.local_axis_a = SimdVec3::unit_x(); desc.local_axis_b = SimdVec3::unit_x();
			desc.local_normal_a = SimdVec3::unit_y(); desc.local_normal_b = SimdVec3::unit_y();
			desc.enable_limits = true; desc.min_limit = 0.5f; desc.max_limit = 0.5f; desc.twist_min = -0.3f; desc.twist_max = 0.3f;
			ConstraintBank bank; REQUIRE(bank.create(desc).ok());
			for (int step = 0; step < 60; ++step) step_constraints(bodies, bank.dense_span(), 1.0f / 120.0f, 24u, 10u);
			CHECK(std::acos(std::clamp(SimdVec3::dot(SimdVec3::unit_x(), bodies[0].rot.rotate(SimdVec3::unit_x())), -1.0f, 1.0f)) <= 0.52f);
			CHECK(std::abs(2.0f * std::atan2(bodies[0].rot.x(), bodies[0].rot.w())) <= 0.36f);
		}
	}

	TEST_CASE("JNT10_SixDof_SelectiveAxisLocking") {
		LocalSolverBody bodies[1] = {make_dynamic_body(SimdVec3::zero(), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f))};
		bodies[0].vel = SimdVec3(2.0f, 3.0f, 4.0f); bodies[0].omega = SimdVec3(1.0f, 2.0f, 3.0f);
		ConstraintDesc desc{};
		desc.kind = ConstraintKind::SixDof; desc.body_a = kInvalidIndex; desc.body_b = 0u;
		desc.dof_locked_mask = boil::rigid::kDofTransY | boil::rigid::kDofTransZ | boil::rigid::kDofRotX | boil::rigid::kDofRotZ;
		desc.dof_limited_mask = boil::rigid::kDofTransX; desc.dof_min[0] = -0.2f; desc.dof_max[0] = 0.2f;
		ConstraintBank bank; REQUIRE(bank.create(desc).ok());
		for (int step = 0; step < 60; ++step) step_constraints(bodies, bank.dense_span(), 1.0f / 120.0f, 24u, 10u);
		CHECK(std::abs(bodies[0].pos.y()) < 1.0e-3f); CHECK(std::abs(bodies[0].pos.z()) < 1.0e-3f);
		CHECK(bodies[0].pos.x() <= 0.205f); CHECK(bodies[0].pos.x() >= -0.205f);
		CHECK(std::abs(bodies[0].omega.x()) < 1.0e-3f); CHECK(std::abs(bodies[0].omega.z()) < 1.0e-3f);
		CHECK(bodies[0].omega.y() == doctest::Approx(2.0f).epsilon(1.0e-2f));
	}

	TEST_CASE("JNT14_Gear_RackAndPinion_Pulley_Path") {
		SUBCASE("Gear_10_30_External") {
			LocalSolverBody bodies[2] = {make_kinematic_body(SimdVec3::zero()), make_dynamic_body(SimdVec3(2.0f, 0.0f, 0.0f), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f))};
			bodies[0].omega = SimdVec3(0.0f, 0.0f, 6.0f);
			ConstraintDesc desc{};
			desc.kind = ConstraintKind::Gear; desc.body_a = 0u; desc.body_b = 1u;
			desc.local_axis_a = SimdVec3::unit_z(); desc.local_axis_b = SimdVec3::unit_z(); desc.ratio = 10.0f / 30.0f;
			ConstraintBank bank; REQUIRE(bank.create(desc).ok());
			step_constraints(bodies, bank.dense_span(), 1.0f / 60.0f, 16u, 0u);
			CHECK(bodies[1].omega.z() == doctest::Approx(-2.0f).epsilon(1.0e-4f));
		}
		SUBCASE("RackAndPinion") {
			LocalSolverBody bodies[2] = {make_dynamic_body(SimdVec3::zero(), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f)), make_kinematic_body(SimdVec3(0.0f, 1.0f, 0.0f))};
			bodies[1].omega = SimdVec3(0.0f, 0.0f, 4.0f);
			ConstraintDesc desc{};
			desc.kind = ConstraintKind::RackAndPinion; desc.body_a = 0u; desc.body_b = 1u;
			desc.local_axis_a = SimdVec3::unit_x(); desc.local_axis_b = SimdVec3::unit_z(); desc.ratio = 0.5f;
			ConstraintBank bank; REQUIRE(bank.create(desc).ok());
			step_constraints(bodies, bank.dense_span(), 1.0f / 60.0f, 16u, 0u);
			CHECK(bodies[0].vel.x() == doctest::Approx(2.0f).epsilon(1.0e-4f));
		}
		SUBCASE("Pulley_ConstantCordLength") {
			LocalSolverBody bodies[2] = {
				make_dynamic_body(SimdVec3(-1.0f, 2.0f, 0.0f), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f)),
				make_dynamic_body(SimdVec3(1.0f, 2.0f, 0.0f), 2.0f, SimdVec3(1.0f, 1.0f, 1.0f)),
			};
			ConstraintDesc desc{};
			desc.kind = ConstraintKind::Pulley; desc.body_a = 0u; desc.body_b = 1u;
			desc.fixed_point_a = SimdVec3(-1.0f, 5.0f, 0.0f); desc.fixed_point_b = SimdVec3(1.0f, 5.0f, 0.0f);
			desc.ratio = 1.0f; desc.max_limit = 6.0f;
			ConstraintBank bank; REQUIRE(bank.create(desc).ok());
			for (int step = 0; step < 60; ++step) step_constraints(bodies, bank.dense_span(), 1.0f / 120.0f, 20u, 8u, SimdVec3(0.0f, -9.81f, 0.0f));
			const float la = (bodies[0].pos - desc.fixed_point_a).length(), lb = (bodies[1].pos - desc.fixed_point_b).length();
			CHECK((la + lb) == doctest::Approx(6.0f).epsilon(2.0e-3f));
			CHECK(bodies[1].pos.y() < bodies[0].pos.y());
		}
		SUBCASE("Path_LinearAndCircularArc") {
			LocalSolverBody lin[1] = {make_dynamic_body(SimdVec3(0.0f, 0.5f, -0.3f), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f))};
			lin[0].vel = SimdVec3(1.5f, 2.0f, -2.0f);
			ConstraintDesc ld{};
			ld.kind = ConstraintKind::Path; ld.body_a = kInvalidIndex; ld.body_b = 0u;
			ld.path_p0 = SimdVec3::zero(); ld.path_p1 = SimdVec3(4.0f, 0.0f, 0.0f);
			ld.enable_limits = true; ld.min_limit = 0.0f; ld.max_limit = 4.0f;
			ConstraintBank lbank; REQUIRE(lbank.create(ld).ok());
			for (int step = 0; step < 60; ++step) step_constraints(lin, lbank.dense_span(), 1.0f / 120.0f, 20u, 8u);
			CHECK(std::abs(lin[0].pos.y()) < 1.0e-3f); CHECK(std::abs(lin[0].pos.z()) < 1.0e-3f);
			CHECK(lin[0].pos.x() >= 0.0f); CHECK(lin[0].pos.x() <= 4.01f);

			LocalSolverBody arc[1] = {make_dynamic_body(SimdVec3(2.0f, 0.0f, 0.0f), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f))};
			arc[0].vel = SimdVec3(0.0f, 1.0f, -3.0f);
			ConstraintDesc ad{};
			ad.kind = ConstraintKind::Path; ad.body_a = kInvalidIndex; ad.body_b = 0u;
			ad.path_is_arc = true; ad.path_p0 = SimdVec3::zero(); ad.path_p1 = SimdVec3(2.0f, 0.0f, 0.0f); ad.local_axis_a = SimdVec3::unit_y();
			ConstraintBank abank; REQUIRE(abank.create(ad).ok());
			for (int step = 0; step < 60; ++step) step_constraints(arc, abank.dense_span(), 1.0f / 120.0f, 24u, 10u);
			CHECK(std::abs(arc[0].pos.y()) < 1.0e-3f);
			CHECK(arc[0].pos.length() == doctest::Approx(2.0f).epsilon(2.0e-3f));
		}
	}

	TEST_CASE("JNT23_BreakableFixedJoint_ZeroMomentumCreation") {
		LocalSolverBody bodies[2] = {
			make_dynamic_body(SimdVec3(-1.0f, 0.0f, 0.0f), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f)),
			make_dynamic_body(SimdVec3(1.0f, 0.0f, 0.0f), 1.0f, SimdVec3(1.0f, 1.0f, 1.0f)),
		};
		ConstraintDesc desc{};
		desc.kind = ConstraintKind::Fixed; desc.body_a = 0u; desc.body_b = 1u;
		desc.local_pos_a = SimdVec3(1.0f, 0.0f, 0.0f); desc.local_pos_b = SimdVec3(-1.0f, 0.0f, 0.0f); desc.break_force = 100.0f;
		ConstraintBank bank;
		auto h_res = bank.create(desc); REQUIRE(h_res.ok());
		const ConstraintHandle handle = h_res.value();
		const float dt = 1.0f / 100.0f;
		boil::core::AlignedBuffer<ConstraintHandle> broken;

		const SimdVec3 small_imp(0.5f, 0.0f, 0.0f);
		bodies[1].vel += small_imp;
		step_constraints(bodies, bank.dense_span(), dt, 24u, 8u);
		CHECK(ConstraintSolver::check_breakage(bank.dense_span(), dt, broken) == 0u);
		CHECK(!bank.find(handle)->reaction.broken);
		CHECK(momentum_err(bodies[0], bodies[1], small_imp) < 1.0e-4f);

		const SimdVec3 big_imp(5.0f, 0.0f, 0.0f), expected_p = small_imp + big_imp;
		bodies[1].vel += big_imp;
		step_constraints(bodies, bank.dense_span(), dt, 24u, 8u);
		CHECK(ConstraintSolver::check_breakage(bank.dense_span(), dt, broken) == 1u);
		REQUIRE(broken.size() == 1u); CHECK(broken[0] == handle);
		CHECK(bank.find(handle)->reaction.broken);
		CHECK(momentum_err(bodies[0], bodies[1], expected_p) < 1.0e-4f);

		const SimdVec3 v0 = bodies[0].vel, v1 = bodies[1].vel;
		step_constraints(bodies, bank.dense_span(), dt, 16u, 8u);
		CHECK((bodies[0].vel - v0).length() < 1.0e-6f); CHECK((bodies[1].vel - v1).length() < 1.0e-6f);
		CHECK(momentum_err(bodies[0], bodies[1], expected_p) < 1.0e-4f);
	}

	TEST_CASE("ConstraintBank_GenerationalHandles") {
		ConstraintBank bank;
		REQUIRE(bank.try_reserve(8u) == boil::ErrorCode::Ok);
		ConstraintDesc desc{}; desc.kind = ConstraintKind::Point;
		auto h1 = bank.create(desc); REQUIRE(h1.ok()); CHECK(bank.is_alive(h1.value()));
		CHECK(bank.destroy(h1.value())); CHECK(!bank.is_alive(h1.value()));
		auto h2 = bank.create(desc); REQUIRE(h2.ok());
		CHECK(h2.value().index == h1.value().index); CHECK(h2.value().generation != h1.value().generation);
		CHECK(!bank.is_alive(h1.value())); CHECK(bank.is_alive(h2.value()));
	}
}

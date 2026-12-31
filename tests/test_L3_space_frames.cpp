// Boil Physics Engine — Layer 3 Space Coordinates, Reference Frames & Orbital Gravity Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L3_matter/gravity_field.hpp"
#include "L3_matter/reference_frame.hpp"
#include "L3_matter/space_coord.hpp"

#include <boil/units.hpp>

#include <cmath>
#include <cstdint>

namespace {

using boil::matter::GravityField;
using boil::matter::GravitySource;
using boil::matter::OrbitalState;
using boil::matter::RebasedState;
using boil::matter::ReferenceFrameTree;
using boil::matter::SpacePos;
using boil::math::DQuat;
using boil::math::SimdDVec3;

void check_vec_close(const SimdDVec3 &actual, const SimdDVec3 &expected, double eps = 1e-10) {
	CHECK(std::abs(actual.x() - expected.x()) <= eps);
	CHECK(std::abs(actual.y() - expected.y()) <= eps);
	CHECK(std::abs(actual.z() - expected.z()) <= eps);
}

void check_quat_same_rotation(const DQuat &a, const DQuat &b, double eps = 1e-11) {
	const double d = std::abs(DQuat::dot(a.normalized(), b.normalized()));
	CHECK(std::abs(1.0 - d) <= eps);
}

} // namespace

TEST_SUITE("L3_SpaceAndFrames") {
	TEST_CASE("NUM10_NegativeCellBoundaryCanonicalization") {
		const SpacePos p_pos_edge = SpacePos::from_cell_and_local(0, 0, 0, 2048.0, 0.0, 0.0);
		CHECK(p_pos_edge.cx == 1);
		CHECK(p_pos_edge.lx == doctest::Approx(-2048.0));

		const SpacePos p_neg_exact = SpacePos::from_cell_and_local(0, 0, 0, -2048.0, 0.0, 0.0);
		CHECK(p_neg_exact.cx == 0);
		CHECK(p_neg_exact.lx == doctest::Approx(-2048.0));

		const SpacePos p_neg_over = SpacePos::from_cell_and_local(0, 0, 0, -2048.001, -6144.0, -2047.999);
		CHECK(p_neg_over.cx == -1);
		CHECK(p_neg_over.lx == doctest::Approx(2047.999));
		CHECK(p_neg_over.cy == -1);
		CHECK(p_neg_over.ly == doctest::Approx(-2048.0));
		CHECK(p_neg_over.cz == 0);
		CHECK(p_neg_over.lz == doctest::Approx(-2047.999));

		SpacePos walker = p_neg_exact;
		walker.advance(SimdDVec3(-0.25, 0.0, 0.0));
		CHECK(walker.cx == -1);
		CHECK(walker.lx == doctest::Approx(2047.75));
		walker.advance(SimdDVec3(0.25, 0.0, 0.0));
		CHECK(walker == p_neg_exact);
	}

	TEST_CASE("NUM11_SubMillimeterSeparationAtInterstellarDistance") {
		// 10^15 m ~ 6684 AU; cell size is 4096 m -> cell index ~ 2.44140625e11.
		constexpr int64_t kCell = 244'140'625'000LL;
		const SpacePos a = SpacePos::from_cell_and_local(kCell, -kCell, kCell / 2, 2047.9995, -2048.0, 12.345);
		const SpacePos b = a.translated(SimdDVec3(0.001, -0.001, 0.001));
		CHECK(b.cx == kCell + 1);
		CHECK(b.cy == -kCell - 1);

		const SimdDVec3 sep = b - a;
		CHECK(std::abs(sep.x() - 0.001) <= 1e-12);
		CHECK(std::abs(sep.y() + 0.001) <= 1e-12);
		CHECK(std::abs(sep.z() - 0.001) <= 1e-12);

		// Verify raw double subtraction at 10^15 m would be far coarser than 1e-12.
		const double raw_dx = b.to_dvec3().x() - a.to_dvec3().x();
		CHECK(std::abs(sep.x() - 0.001) < std::abs(raw_dx - 0.001) + 1e-15);
	}

	TEST_CASE("FRM01_05_PointDirectionAndNested3FrameHierarchy") {
		ReferenceFrameTree tree;
		boil::matter::FrameDesc root_desc{};
		root_desc.local_origin = SpacePos::from_cell_and_local(1'000'000LL, 0, 0, 10.0, -5.0, 3.0);
		root_desc.local_velocity = SimdDVec3(100.0, 20.0, -5.0);
		root_desc.local_accel = SimdDVec3(1.0, -2.0, 0.5);
		root_desc.local_orientation = DQuat::from_axis_angle(SimdDVec3::unit_z(), boil::units::deg_to_rad(30.0));
		root_desc.local_angular_vel = SimdDVec3(0.1, -0.2, 0.4);
		root_desc.local_angular_accel = SimdDVec3(0.05, 0.02, -0.03);
		const auto f1 = tree.create_frame(root_desc);
		REQUIRE(f1.ok());

		boil::matter::FrameDesc child_desc{};
		child_desc.parent = f1.value();
		child_desc.local_origin = SpacePos::from_dvec3(SimdDVec3(4.0, -2.0, 7.0));
		child_desc.local_velocity = SimdDVec3(-1.5, 3.0, 2.0);
		child_desc.local_accel = SimdDVec3(0.25, 0.75, -0.5);
		child_desc.local_orientation = DQuat::from_axis_angle(SimdDVec3(1.0, 2.0, -1.0), 0.7);
		child_desc.local_angular_vel = SimdDVec3(-0.3, 0.5, 0.2);
		child_desc.local_angular_accel = SimdDVec3(0.1, -0.1, 0.04);
		const auto f2 = tree.create_frame(child_desc);
		REQUIRE(f2.ok());

		boil::matter::FrameDesc grand_desc{};
		grand_desc.parent = f2.value();
		grand_desc.local_origin = SpacePos::from_dvec3(SimdDVec3(-1.0, 2.5, 0.5));
		grand_desc.local_velocity = SimdDVec3(0.5, -0.4, 1.2);
		grand_desc.local_accel = SimdDVec3(-0.2, 0.3, 0.1);
		grand_desc.local_orientation = DQuat::from_axis_angle(SimdDVec3(-2.0, 1.0, 3.0), -1.1);
		grand_desc.local_angular_vel = SimdDVec3(0.6, -0.1, 0.25);
		grand_desc.local_angular_accel = SimdDVec3(-0.02, 0.08, -0.01);
		const auto f3 = tree.create_frame(grand_desc);
		REQUIRE(f3.ok());

		// FRM-01: Direction transform ignores frame origin translation.
		const SimdDVec3 dir_local(1.0, 2.0, -3.0);
		const SimdDVec3 dir_world = tree.to_world_direction(f1.value(), dir_local);
		check_vec_close(dir_world, root_desc.local_orientation.rotate(dir_local), 1e-12);

		// Stepwise composition through F1 -> F2 -> F3 must match world_state(F3) (FRM-02..05).
		const SimdDVec3 r3(2.0, -1.0, 3.0);
		const SimdDVec3 u3(-0.5, 1.5, 0.25);
		const SpacePos p_world_direct = tree.to_world_point(f3.value(), r3);
		const SimdDVec3 v_world_direct = tree.to_world_velocity(f3.value(), r3, u3);

		const SimdDVec3 r2 = grand_desc.local_origin.to_dvec3() + grand_desc.local_orientation.rotate(r3);
		const SimdDVec3 u2 = grand_desc.local_velocity + grand_desc.local_orientation.rotate(
			u3 + SimdDVec3::cross(grand_desc.local_angular_vel, r3));
		const SimdDVec3 r1 = child_desc.local_origin.to_dvec3() + child_desc.local_orientation.rotate(r2);
		const SimdDVec3 u1 = child_desc.local_velocity + child_desc.local_orientation.rotate(
			u2 + SimdDVec3::cross(child_desc.local_angular_vel, r2));

		const SpacePos p_world_step = tree.to_world_point(f1.value(), r1);
		const SimdDVec3 v_world_step = tree.to_world_velocity(f1.value(), r1, u1);
		check_vec_close(p_world_direct - p_world_step, SimdDVec3::zero(), 1e-9);
		check_vec_close(v_world_direct, v_world_step, 1e-11);

		// Also verify acceleration equivalence via fictitious_acceleration across F3 and F1.
		const SimdDVec3 a3_rel = SimdDVec3(0.4, -0.7, 0.9);
		const SimdDVec3 a2_rel = grand_desc.local_accel + grand_desc.local_orientation.rotate(
			a3_rel + SimdDVec3::cross(grand_desc.local_angular_vel, u3) * 2.0 +
			SimdDVec3::cross(grand_desc.local_angular_accel, r3) +
			SimdDVec3::cross(grand_desc.local_angular_vel, SimdDVec3::cross(grand_desc.local_angular_vel, r3)));
		const SimdDVec3 a1_rel = child_desc.local_accel + child_desc.local_orientation.rotate(
			a2_rel + SimdDVec3::cross(child_desc.local_angular_vel, u2) * 2.0 +
			SimdDVec3::cross(child_desc.local_angular_accel, r2) +
			SimdDVec3::cross(child_desc.local_angular_vel, SimdDVec3::cross(child_desc.local_angular_vel, r2)));

		const auto ws3 = tree.world_state(f3.value()).value();
		const auto ws1 = tree.world_state(f1.value()).value();
		const SimdDVec3 a_ext_w_from_f3 = ws3.orientation.rotate(a3_rel - tree.fictitious_acceleration(f3.value(), r3, u3));
		const SimdDVec3 a_ext_w_from_f1 = ws1.orientation.rotate(a1_rel - tree.fictitious_acceleration(f1.value(), r1, u1));
		check_vec_close(a_ext_w_from_f3, a_ext_w_from_f1, 1e-11);
	}

	TEST_CASE("FRM06_AdvanceFramesExactQuadraticAndRotation") {
		ReferenceFrameTree tree;
		boil::matter::FrameDesc d{};
		d.local_origin = SpacePos::from_dvec3(SimdDVec3(1.0, 2.0, 3.0));
		d.local_velocity = SimdDVec3(4.0, -2.0, 0.5);
		d.local_accel = SimdDVec3(-1.0, 3.0, 2.0);
		d.local_orientation = DQuat::identity();
		d.local_angular_vel = SimdDVec3(0.0, 0.0, 1.0);
		d.local_angular_accel = SimdDVec3(0.0, 0.0, 0.5);
		const auto f = tree.create_frame(d);
		REQUIRE(f.ok());

		constexpr double kDt = 0.25;
		REQUIRE(tree.advance_frames(kDt).ok());
		const auto out = tree.get_desc(f.value()).value();
		const SimdDVec3 expected_pos = d.local_origin.to_dvec3() + d.local_velocity * kDt + d.local_accel * (0.5 * kDt * kDt);
		const SimdDVec3 expected_vel = d.local_velocity + d.local_accel * kDt;
		const double expected_angle = 1.0 * kDt + 0.5 * 0.5 * kDt * kDt;
		const DQuat expected_q = DQuat::from_axis_angle(SimdDVec3::unit_z(), expected_angle);

		check_vec_close(out.local_origin.to_dvec3(), expected_pos, 1e-12);
		check_vec_close(out.local_velocity, expected_vel, 1e-12);
		check_vec_close(out.local_angular_vel, SimdDVec3(0.0, 0.0, 1.125), 1e-12);
		check_quat_same_rotation(out.local_orientation, expected_q, 1e-13);
	}

	TEST_CASE("FRM07_08_CycleRejectionAndDestroyValidation") {
		ReferenceFrameTree tree;
		boil::matter::FrameDesc d{};
		const auto a = tree.create_frame(d);
		REQUIRE(a.ok());
		d.parent = a.value();
		const auto b = tree.create_frame(d);
		REQUIRE(b.ok());
		d.parent = b.value();
		const auto c = tree.create_frame(d);
		REQUIRE(c.ok());

		// Self-parent and ancestor cycles rejected atomically.
		CHECK(!tree.reparent_frame(a.value(), a.value()).ok());
		CHECK(!tree.reparent_frame(a.value(), b.value()).ok());
		CHECK(!tree.reparent_frame(a.value(), c.value()).ok());
		CHECK(tree.parent_of(a.value()).value() == boil::FrameHandle::invalid());
		CHECK(tree.parent_of(b.value()).value() == a.value());
		CHECK(tree.parent_of(c.value()).value() == b.value());

		// Invalid parent and non-finite inputs rejected in create_frame.
		boil::matter::FrameDesc bad{};
		bad.parent = boil::FrameHandle::make(99u, 1u);
		CHECK(!tree.create_frame(bad).ok());
		bad.parent = boil::FrameHandle::invalid();
		bad.local_velocity = SimdDVec3(NAN, 0.0, 0.0);
		CHECK(!tree.create_frame(bad).ok());

		// Destroy refuses while children exist, then detaches cleanly when requested.
		CHECK(!tree.destroy_frame(a.value(), false).ok());
		CHECK(tree.is_alive(a.value()));
		CHECK(tree.destroy_frame(a.value(), true).ok());
		CHECK(!tree.is_alive(a.value()));
		CHECK(tree.parent_of(b.value()).value() == boil::FrameHandle::invalid());
		CHECK(!tree.world_state(a.value()).ok());
	}

	TEST_CASE("FRM09_GalileanBoostInvariance") {
		ReferenceFrameTree t1;
		ReferenceFrameTree t2;
		const SimdDVec3 boost(1234.5, -678.25, 91.0);

		boil::matter::FrameDesc d{};
		d.local_origin = SpacePos::from_dvec3(SimdDVec3(10.0, 20.0, 30.0));
		d.local_velocity = SimdDVec3(5.0, -3.0, 2.0);
		d.local_accel = SimdDVec3(0.5, -9.8, 0.0);
		d.local_orientation = DQuat::from_axis_angle(SimdDVec3::unit_y(), 0.4);
		d.local_angular_vel = SimdDVec3(0.2, 0.3, -0.1);
		const auto f1 = t1.create_frame(d).value();
		d.local_velocity += boost;
		const auto f2 = t2.create_frame(d).value();

		const SimdDVec3 r(1.0, -2.0, 3.0);
		const SimdDVec3 u(4.0, 0.5, -1.5);
		check_vec_close(t2.to_world_velocity(f2, r, u) - t1.to_world_velocity(f1, r, u), boost, 1e-11);
		check_vec_close(t2.fictitious_acceleration(f2, r, u), t1.fictitious_acceleration(f1, r, u), 1e-12);
	}

	TEST_CASE("FRM10_13_ExactFictitiousAccelerations") {
		// FRM-10: Free-falling elevator cancels uniform gravity.
		{
			ReferenceFrameTree tree;
			boil::matter::FrameDesc d{};
			d.local_accel = SimdDVec3(0.0, -boil::units::kGravityEarth, 0.0);
			const auto elev = tree.create_frame(d).value();
			const SimdDVec3 f_acc = tree.fictitious_acceleration(elev, SimdDVec3::zero(), SimdDVec3::zero());
			check_vec_close(f_acc, SimdDVec3(0.0, boil::units::kGravityEarth, 0.0), 1e-12);
			check_vec_close(f_acc + SimdDVec3(0.0, -boil::units::kGravityEarth, 0.0), SimdDVec3::zero(), 1e-12);
		}

		// FRM-11: Exact Coriolis (0, -12, 0) for Omega=(0,0,2), u=(3,0,0).
		{
			ReferenceFrameTree tree;
			boil::matter::FrameDesc d{};
			d.local_angular_vel = SimdDVec3(0.0, 0.0, 2.0);
			const auto f = tree.create_frame(d).value();
			check_vec_close(
				tree.fictitious_acceleration(f, SimdDVec3::zero(), SimdDVec3(3.0, 0.0, 0.0)),
				SimdDVec3(0.0, -12.0, 0.0),
				1e-12);
		}

		// FRM-12: Exact centrifugal (12, 0, 0) for Omega=(0,0,2), r=(3,0,0).
		{
			ReferenceFrameTree tree;
			boil::matter::FrameDesc d{};
			d.local_angular_vel = SimdDVec3(0.0, 0.0, 2.0);
			const auto f = tree.create_frame(d).value();
			check_vec_close(
				tree.fictitious_acceleration(f, SimdDVec3(3.0, 0.0, 0.0), SimdDVec3::zero()),
				SimdDVec3(12.0, 0.0, 0.0),
				1e-12);
		}

		// FRM-13: Exact Euler (0, -6, 0) for Omega_dot=(0,0,2), r=(3,0,0).
		{
			ReferenceFrameTree tree;
			boil::matter::FrameDesc d{};
			d.local_angular_accel = SimdDVec3(0.0, 0.0, 2.0);
			const auto f = tree.create_frame(d).value();
			check_vec_close(
				tree.fictitious_acceleration(f, SimdDVec3(3.0, 0.0, 0.0), SimdDVec3::zero()),
				SimdDVec3(0.0, -6.0, 0.0),
				1e-12);
		}
	}

	TEST_CASE("FRM15_InertialConservingFrameRebaseViaNCA") {
		ReferenceFrameTree tree;
		// Shared deep-space ancestor at ~10^15 m from global origin.
		boil::matter::FrameDesc ancestor_desc{};
		ancestor_desc.local_origin = SpacePos::from_cell_and_local(244'140'625'000LL, -100'000'000'000LL, 0, 0.0, 0.0, 0.0);
		ancestor_desc.local_velocity = SimdDVec3(50000.0, -12000.0, 300.0);
		ancestor_desc.local_orientation = DQuat::from_axis_angle(SimdDVec3(1.0, 1.0, 0.0), 0.35);
		ancestor_desc.local_angular_vel = SimdDVec3(0.02, -0.01, 0.04);
		const auto nca = tree.create_frame(ancestor_desc).value();

		boil::matter::FrameDesc ship_desc{};
		ship_desc.parent = nca;
		ship_desc.local_origin = SpacePos::from_dvec3(SimdDVec3(120.0, -45.0, 12.0));
		ship_desc.local_velocity = SimdDVec3(15.0, 3.0, -2.0);
		ship_desc.local_orientation = DQuat::from_axis_angle(SimdDVec3::unit_y(), 0.8);
		ship_desc.local_angular_vel = SimdDVec3(-0.3, 0.2, 0.5);
		const auto ship = tree.create_frame(ship_desc).value();

		boil::matter::FrameDesc dock_desc{};
		dock_desc.parent = nca;
		dock_desc.local_origin = SpacePos::from_dvec3(SimdDVec3(120.001, -45.0, 12.0));
		dock_desc.local_velocity = SimdDVec3(-4.0, 9.0, 1.0);
		dock_desc.local_orientation = DQuat::from_axis_angle(SimdDVec3(0.0, 1.0, 2.0), -0.6);
		dock_desc.local_angular_vel = SimdDVec3(0.1, -0.4, 0.2);
		const auto dock = tree.create_frame(dock_desc).value();

		const RebasedState s_ship{
			SimdDVec3(1.5, -2.0, 0.75),
			SimdDVec3(3.0, -1.0, 2.5),
			DQuat::from_axis_angle(SimdDVec3(2.0, -1.0, 1.0), 0.9),
			SimdDVec3(0.4, -0.2, 0.7),
		};

		const auto s_dock_res = tree.rebase_state(ship, dock, s_ship);
		REQUIRE(s_dock_res.ok());
		const RebasedState &s_dock = s_dock_res.value();

		// Inertial velocity, orientation, angular velocity must match identically in NCA and world frames.
		const auto s_nca_a = tree.rebase_state(ship, nca, s_ship).value();
		const auto s_nca_b = tree.rebase_state(dock, nca, s_dock).value();
		check_vec_close(s_nca_a.local_pos, s_nca_b.local_pos, 1e-12);
		check_vec_close(s_nca_a.local_vel, s_nca_b.local_vel, 1e-12);
		check_quat_same_rotation(s_nca_a.local_rot, s_nca_b.local_rot, 1e-13);
		check_vec_close(s_nca_a.local_omega, s_nca_b.local_omega, 1e-12);

		// Sub-millimeter separation between ship and dock preserved despite ancestor at 10^15 m!
		const auto origin_in_dock = tree.rebase_state(ship, dock, RebasedState{}).value();
		CHECK(std::abs(origin_in_dock.local_pos.length() - 0.001) <= 1e-12);

		// Round-trip back to ship matches exactly.
		const auto s_back = tree.rebase_state(dock, ship, s_dock).value();
		check_vec_close(s_back.local_pos, s_ship.local_pos, 1e-12);
		check_vec_close(s_back.local_vel, s_ship.local_vel, 1e-12);
		check_quat_same_rotation(s_back.local_rot, s_ship.local_rot, 1e-13);
		check_vec_close(s_back.local_omega, s_ship.local_omega, 1e-12);

		// Rebase to root inertial frame matches to_world_velocity.
		const auto s_root = tree.rebase_state(ship, boil::FrameHandle::invalid(), s_ship).value();
		check_vec_close(s_root.local_vel, tree.to_world_velocity(ship, s_ship.local_pos, s_ship.local_vel), 1e-10);
	}

	TEST_CASE("ORB01_06_GravityExteriorInteriorCenterAndSuperposition") {
		GravityField field;
		GravitySource s{};
		s.center = SpacePos::origin();
		s.mu_gm = 100.0;
		s.surface_radius = 10.0;
		REQUIRE(field.add_source(s).ok());

		// ORB-01: Exterior inverse-square.
		check_vec_close(field.acceleration_at(SpacePos::from_dvec3(SimdDVec3(20.0, 0.0, 0.0))), SimdDVec3(-0.25, 0.0, 0.0), 1e-13);

		// ORB-03: Interior uniform sphere linear law + continuity at R = 10.
		check_vec_close(field.acceleration_at(SpacePos::from_dvec3(SimdDVec3(5.0, 0.0, 0.0))), SimdDVec3(-0.5, 0.0, 0.0), 1e-13);
		check_vec_close(field.acceleration_at(SpacePos::from_dvec3(SimdDVec3(10.0, 0.0, 0.0))), SimdDVec3(-1.0, 0.0, 0.0), 1e-13);
		check_vec_close(field.acceleration_at(SpacePos::from_dvec3(SimdDVec3(9.999999, 0.0, 0.0))), SimdDVec3(-1.0, 0.0, 0.0), 1e-6);

		// ORB-04: Exact center safe zero (uniform sphere and unsoftened point mass).
		check_vec_close(field.acceleration_at(SpacePos::origin()), SimdDVec3::zero(), 0.0);
		GravityField point_field;
		REQUIRE(point_field.add_source(GravitySource{SpacePos::origin(), 100.0, 0.0, 0.0, true}).ok());
		const SimdDVec3 a_center = point_field.acceleration_at(SpacePos::origin());
		CHECK(a_center.is_finite());
		check_vec_close(a_center, SimdDVec3::zero(), 0.0);

		// ORB-02: Potential continuity and finite-difference gradient check (-dphi/dx == a_x).
		CHECK(field.potential_at(SpacePos::from_dvec3(SimdDVec3(10.0, 0.0, 0.0))) == doctest::Approx(-10.0));
		CHECK(field.potential_at(SpacePos::origin()) == doctest::Approx(-15.0));
		constexpr double kH = 1e-5;
		for (double rx : {4.0, 15.0}) {
			const double phi_p = field.potential_at(SpacePos::from_dvec3(SimdDVec3(rx + kH, 0.0, 0.0)));
			const double phi_m = field.potential_at(SpacePos::from_dvec3(SimdDVec3(rx - kH, 0.0, 0.0)));
			const double ax_num = -(phi_p - phi_m) / (2.0 * kH);
			const double ax_ana = field.acceleration_at(SpacePos::from_dvec3(SimdDVec3(rx, 0.0, 0.0))).x();
			CHECK(std::abs(ax_num - ax_ana) <= 1e-8);
		}

		// ORB-05: Multi-source superposition and exact midpoint cancellation.
		GravityField dual;
		REQUIRE(dual.add_source(GravitySource{SpacePos::from_dvec3(SimdDVec3(-10.0, 0.0, 0.0)), 100.0, 0.0, 0.0, true}).ok());
		REQUIRE(dual.add_source(GravitySource{SpacePos::from_dvec3(SimdDVec3(10.0, 0.0, 0.0)), 100.0, 0.0, 0.0, true}).ok());
		check_vec_close(dual.acceleration_at(SpacePos::origin()), SimdDVec3::zero(), 1e-15);

		// ORB-06: Softened Plummer source stays finite and matches analytic value.
		GravityField soft;
		REQUIRE(soft.add_source(GravitySource{SpacePos::origin(), 100.0, 0.0, 3.0, true}).ok());
		check_vec_close(soft.acceleration_at(SpacePos::from_dvec3(SimdDVec3(4.0, 0.0, 0.0))), SimdDVec3(-3.2, 0.0, 0.0), 1e-13);
	}

	TEST_CASE("ORB07_11_CircularAndEllipticOrbitsWithVerlet") {
		constexpr double kMu = 100.0;
		GravityField field;
		REQUIRE(field.add_source(GravitySource{SpacePos::origin(), kMu, 0.0, 0.0, true}).ok());

		// ORB-07..09: Circular orbit mu=100, r=4 -> v=5, T=8*pi/5.
		constexpr double kR0 = 4.0;
		const double v_circ = GravityField::circular_orbital_speed(kR0, kMu);
		const double v_esc = GravityField::escape_speed(kR0, kMu);
		CHECK(v_circ == doctest::Approx(5.0));
		CHECK(v_esc == doctest::Approx(5.0 * std::sqrt(2.0)));
		CHECK(GravityField::specific_orbital_energy(kR0, v_circ, kMu) == doctest::Approx(-12.5));
		CHECK(std::abs(GravityField::specific_orbital_energy(kR0, v_esc, kMu)) <= 1e-12);

		OrbitalState circ{SpacePos::from_dvec3(SimdDVec3(kR0, 0.0, 0.0)), SimdDVec3(0.0, v_circ, 0.0)};
		const double period_c = 8.0 * boil::units::kPi / 5.0;
		const uint32_t steps_c = 10000u;
		const double e0_c = GravityField::specific_orbital_energy(circ.position.to_dvec3().length(), circ.velocity.length(), kMu);
		const double h0_c = SimdDVec3::cross(circ.position.to_dvec3(), circ.velocity).z();
		field.step_orbital_verlet(circ, period_c, steps_c);
		check_vec_close(circ.position.to_dvec3(), SimdDVec3(kR0, 0.0, 0.0), 1e-5);
		check_vec_close(circ.velocity, SimdDVec3(0.0, v_circ, 0.0), 1e-5);
		CHECK(std::abs(GravityField::specific_orbital_energy(circ.position.to_dvec3().length(), circ.velocity.length(), kMu) - e0_c) <= 1e-8);
		CHECK(std::abs(SimdDVec3::cross(circ.position.to_dvec3(), circ.velocity).z() - h0_c) <= 1e-11);

		// Elliptic orbit with apsides (6, 14): a = 10, T = 2*pi*sqrt(10^3 / 100).
		constexpr double kRp = 6.0;
		constexpr double kRa = 14.0;
		constexpr double kA = 0.5 * (kRp + kRa);
		const double v_peri = std::sqrt(kMu * (2.0 / kRp - 1.0 / kA));
		const double period_e = boil::units::kTwoPi * std::sqrt((kA * kA * kA) / kMu);
		OrbitalState ell{SpacePos::from_dvec3(SimdDVec3(kRp, 0.0, 0.0)), SimdDVec3(0.0, v_peri, 0.0)};
		const double e0_e = GravityField::specific_orbital_energy(kRp, v_peri, kMu);
		const double h0_e = SimdDVec3::cross(ell.position.to_dvec3(), ell.velocity).z();

		// Half period -> apoapsis at (-14, 0, 0).
		field.step_orbital_verlet(ell, 0.5 * period_e, 5000u);
		CHECK(std::abs(ell.position.to_dvec3().length() - kRa) <= 1e-4);
		CHECK(std::abs(ell.position.to_dvec3().y()) <= 1e-3);

		// Full period -> back to periapsis at (6, 0, 0).
		field.step_orbital_verlet(ell, 0.5 * period_e, 5000u);
		check_vec_close(ell.position.to_dvec3(), SimdDVec3(kRp, 0.0, 0.0), 1e-3);
		CHECK(std::abs(GravityField::specific_orbital_energy(ell.position.to_dvec3().length(), ell.velocity.length(), kMu) - e0_e) <= 1e-6);
		CHECK(std::abs(SimdDVec3::cross(ell.position.to_dvec3(), ell.velocity).z() - h0_e) <= 1e-10);
	}

	TEST_CASE("ORB12_TidalDifferencePrecisionAtEarthRadius") {
		constexpr double kMuEarth = boil::units::kGravitationalConstant * boil::units::kEarthMassKg;
		constexpr double kREarth = boil::units::kEarthRadiusMeters;
		constexpr double kD = 1.0;

		GravityField earth;
		REQUIRE(earth.add_source(GravitySource{SpacePos::origin(), kMuEarth, kREarth, 0.0, true}).ok());

		// Radial stretching: exact leading value +2 * mu * d / r^3.
		const SpacePos p1 = SpacePos::from_dvec3(SimdDVec3(kREarth, 0.0, 0.0));
		const SpacePos p2 = p1.translated(SimdDVec3(kD, 0.0, 0.0));
		const SimdDVec3 da_radial = earth.tidal_acceleration_diff(p1, p2);
		const double exact_radial_lead = 2.0 * kMuEarth * kD / (kREarth * kREarth * kREarth);
		// Exact finite difference at d=1 m differs from 1st-order Taylor by -3 * mu * d^2 / r^4.
		const double exact_radial_2nd = exact_radial_lead - 3.0 * kMuEarth * kD * kD / (kREarth * kREarth * kREarth * kREarth);
		CHECK(std::abs(da_radial.x() - exact_radial_2nd) <= 1e-13);
		CHECK(std::abs(da_radial.y()) <= 1e-20);

		// Transverse compression: -mu * d / r^3.
		const SpacePos p3 = p1.translated(SimdDVec3(0.0, kD, 0.0));
		const SimdDVec3 da_trans = earth.tidal_acceleration_diff(p1, p3);
		const double exact_trans = -kMuEarth * kD / (kREarth * kREarth * kREarth);
		CHECK(std::abs(da_trans.y() - exact_trans) <= 1e-13);

		// Interior uniform sphere: exact -mu * d / R^3.
		const SpacePos p_in_a = SpacePos::from_dvec3(SimdDVec3(1000.0, 0.0, 0.0));
		const SpacePos p_in_b = p_in_a.translated(SimdDVec3(0.0, 2.0, -3.0));
		const SimdDVec3 da_in = earth.tidal_acceleration_diff(p_in_a, p_in_b);
		const double k_in = -kMuEarth / (kREarth * kREarth * kREarth);
		check_vec_close(da_in, SimdDVec3(0.0, 2.0 * k_in, -3.0 * k_in), 1e-15);
	}

	TEST_CASE("ORB13_GravityGradientTorque") {
		constexpr double kMu = 1000.0;
		constexpr double kR = 10.0;
		const SimdDVec3 inertia(1.0, 5.0, 5.0); // Rod aligned along local X.
		const SimdDVec3 r_vec(kR, 0.0, 0.0);

		// Aligned along radial axis -> zero torque.
		check_vec_close(
			GravityField::compute_gravity_gradient_torque(r_vec, kMu, DQuat::identity(), inertia),
			SimdDVec3::zero(),
			1e-13);

		// 45 deg pitch in XY plane -> |tau_z| = 3 * mu / r^3 * (Iyy - Ixx) * sin(45)*cos(45) = 1.5 * (3 * 1000 / 1000) * 4 / 3?
		// Explicitly: 3 * (1000 / 1000) * (5 - 1) * 0.5 = 6.0, sign restores body +X toward +r_hat (-Z torque).
		const DQuat q45 = DQuat::from_axis_angle(SimdDVec3::unit_z(), boil::units::deg_to_rad(45.0));
		const SimdDVec3 tau = GravityField::compute_gravity_gradient_torque(r_vec, kMu, q45, inertia);
		check_vec_close(tau, SimdDVec3(0.0, 0.0, -6.0), 1e-12);

		// GravityField member matches static helper outside R, and yields zero inside uniform sphere.
		GravityField field;
		REQUIRE(field.add_source(GravitySource{SpacePos::origin(), kMu, 5.0, 0.0, true}).ok());
		check_vec_close(field.gravity_gradient_torque(SpacePos::from_dvec3(r_vec), q45, inertia), tau, 1e-12);
		check_vec_close(
			field.gravity_gradient_torque(SpacePos::from_dvec3(SimdDVec3(3.0, 0.0, 0.0)), q45, inertia),
			SimdDVec3::zero(),
			1e-15);
	}

	TEST_CASE("ORB17_RotatingEarthSurfaceZeroGroundRelativeSlip") {
		constexpr double kREarth = boil::units::kEarthRadiusMeters;
		constexpr double kSiderealDay = 86'164.0905;
		constexpr double kOmegaEarth = boil::units::kTwoPi / kSiderealDay;

		ReferenceFrameTree tree;
		boil::matter::FrameDesc earth_desc{};
		earth_desc.local_origin = SpacePos::origin();
		earth_desc.local_orientation = DQuat::identity();
		earth_desc.local_angular_vel = SimdDVec3(0.0, 0.0, kOmegaEarth);
		const auto earth = tree.create_frame(earth_desc).value();

		const SimdDVec3 surface_r(kREarth, 0.0, 0.0);
		const SimdDVec3 v_world = tree.to_world_velocity(earth, surface_r, SimdDVec3::zero());
		const double expected_v = kOmegaEarth * kREarth;
		check_vec_close(v_world, SimdDVec3(0.0, expected_v, 0.0), 1e-9);

		// Rebasing an object matching surface tangential velocity from inertial root into Earth yields zero slip.
		const RebasedState inertial_obj{surface_r, v_world, DQuat::identity(), SimdDVec3(0.0, 0.0, kOmegaEarth)};
		const auto ground_obj = tree.rebase_state(boil::FrameHandle::invalid(), earth, inertial_obj).value();
		check_vec_close(ground_obj.local_pos, surface_r, 1e-9);
		check_vec_close(ground_obj.local_vel, SimdDVec3::zero(), 1e-12);
		check_vec_close(ground_obj.local_omega, SimdDVec3::zero(), 1e-15);

		// Verify centrifugal acceleration at equator points radially outward with magnitude omega^2 * R.
		const SimdDVec3 a_fict = tree.fictitious_acceleration(earth, surface_r, SimdDVec3::zero());
		check_vec_close(a_fict, SimdDVec3(kOmegaEarth * kOmegaEarth * kREarth, 0.0, 0.0), 1e-12);

		// Advance Earth over 10 seconds and verify a point locked to the equator stays at local_pos == surface_r.
		const SpacePos p_before = tree.to_world_point(earth, surface_r);
		REQUIRE(tree.advance_frames(10.0).ok());
		const SpacePos p_after = tree.to_world_point(earth, surface_r);
		const RebasedState p_after_in_earth = tree.rebase_state(
			boil::FrameHandle::invalid(), earth, RebasedState{p_after.to_dvec3(), SimdDVec3::zero(), DQuat::identity(), SimdDVec3::zero()}).value();
		check_vec_close(p_after_in_earth.local_pos, surface_r, 1e-8);
		CHECK((p_after - p_before).length() > 4600.0);
	}
}

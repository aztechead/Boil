// Boil Physics Engine — Layer 5 Actors Tests (Character, Vehicle, Ragdoll)
// SPDX-License-Identifier: MIT

#include "third_party/doctest.h"

#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/space_coord.hpp"
#include "L4_spatial/space_broadphase.hpp"
#include "L4_spatial/spatial_types.hpp"
#include "L5_actors/character/character_controller.hpp"
#include "L5_actors/ragdoll/ragdoll_rig.hpp"
#include "L5_actors/vehicle/vehicle_controller.hpp"

#include <boil/units.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using boil::BodyHandle;
using boil::CharacterHandle;
using boil::ShapeHandle;
using boil::actors::BoneSpec;
using boil::actors::CharacterConfig;
using boil::actors::CharacterSystem;
using boil::actors::CharacterVirtual;
using boil::actors::GroundState;
using boil::actors::RagdollDriveMode;
using boil::actors::RagdollJointSpec;
using boil::actors::RagdollRig;
using boil::actors::VehicleConfig;
using boil::actors::VehicleController;
using boil::actors::VehicleInput;
using boil::actors::VehicleKind;
using boil::actors::WheelConfig;
using boil::core::AlignedBuffer;
using boil::geom::ConvexPrimitive;
using boil::geom::ShapeStore;
using boil::math::DQuat;
using boil::math::SimdDVec3;
using boil::math::SimdQuat;
using boil::math::SimdVec3;
using boil::matter::BodyCreateDesc;
using boil::matter::BodyStore;
using boil::matter::MotionType;
using boil::matter::SpacePos;
using boil::spatial::SpaceBounds;
using boil::spatial::SpaceBroadphase;
using boil::substrate::JobScheduler;

void sync_broadphase(const BodyStore &bodies, const ShapeStore &shapes, SpaceBroadphase &bp) {
	std::vector<SpaceBounds> bounds(bodies.size(), SpaceBounds::empty());
	for (uint32_t slot = 0u; slot < bodies.size(); ++slot) {
		if (const auto *rec = shapes.find(bodies.shapes()[slot]); rec != nullptr) {
			bounds[slot] = SpaceBounds::from_local_bounds(bodies.positions()[slot], bodies.rotations()[slot], rec->local_bounds);
		}
	}
	bp.sync_from_body_store(bodies, bounds);
	bp.optimize();
}

BodyHandle add_box_body(
	BodyStore &bodies, ShapeStore &shapes, SimdVec3 he, const SpacePos &pos,
	MotionType motion = MotionType::Static, const DQuat &rot = DQuat::identity(), float mass = 1.0f) {
	const auto sh = shapes.add_primitive(ConvexPrimitive::make_box(he));
	REQUIRE(sh.ok());
	BodyCreateDesc d{};
	d.position = pos; d.rotation = rot; d.shape = sh.value(); d.motion_type = motion; d.mass = mass;
	if (motion == MotionType::Dynamic) {
		const float sx = he.x() * 2.0f, sy = he.y() * 2.0f, sz = he.z() * 2.0f;
		d.inertia_diag = SimdVec3(mass * (sy * sy + sz * sz) / 12.0f, mass * (sx * sx + sz * sz) / 12.0f, mass * (sx * sx + sy * sy) / 12.0f);
	}
	d.start_active = (motion != MotionType::Static);
	const auto bh = bodies.create(d);
	REQUIRE(bh.ok());
	return bh.value();
}

WheelConfig make_std_wheel(SimdVec3 attach, bool steerable, bool driven, float radius = 0.40f) {
	WheelConfig w{};
	w.local_attach = attach; w.suspension_dir = SimdVec3(0.0f, -1.0f, 0.0f);
	w.min_len = 0.15f; w.max_len = 0.55f; w.spring_k = 28000.0f; w.damper_c = 4200.0f; w.bump_stop_k = 140000.0f;
	w.wheel_radius = radius; w.wheel_inertia = 1.6f; w.max_steer_rad = boil::units::deg_to_rad(30.0f);
	w.caster_trail = 0.04f; w.max_brake_torque = 3000.0f; w.grip_long = 1.1f; w.grip_lat = 1.2f;
	w.is_driven = driven; w.is_steerable = steerable;
	return w;
}

} // namespace

TEST_SUITE("L5_Actors") {

	TEST_CASE("CharacterSystem100ParallelWalkStairsAndRamp") {
		BodyStore bodies;
		ShapeStore shapes;
		SpaceBroadphase bp;
		JobScheduler scheduler;

		// Ground slab: top surface at y = 0.0
		add_box_body(bodies, shapes, SimdVec3(80.0f, 0.5f, 80.0f), SpacePos::from_dvec3(SimdDVec3(0.0, -0.5, 0.0)));
		// 0.25 m stair step spanning z in [-35, -5], front face at x = 1.5
		add_box_body(bodies, shapes, SimdVec3(4.0f, 0.125f, 15.0f), SpacePos::from_dvec3(SimdDVec3(5.5, 0.125, -20.0)));
		// Steep 70-degree ramp spanning z in [5, 35], base near x = 2.0
		const DQuat ramp_rot = DQuat::from_axis_angle(SimdDVec3::unit_z(), boil::units::deg_to_rad(70.0));
		add_box_body(bodies, shapes, SimdVec3(4.0f, 0.2f, 15.0f), SpacePos::from_dvec3(SimdDVec3(3.4, 3.6, 20.0)), MotionType::Static, ramp_rot);
		sync_broadphase(bodies, shapes, bp);

		CharacterConfig cfg{};
		cfg.half_height = 0.55f; cfg.radius = 0.30f; cfg.max_slope_angle_rad = boil::units::deg_to_rad(45.0f);
		cfg.max_step_height = 0.35f; cfg.stick_to_floor_dist = 0.35f; cfg.skin_width = 0.01f;
		const double base_y = static_cast<double>(cfg.half_height + cfg.radius + cfg.skin_width);
		CharacterSystem sys;
		REQUIRE(sys.reserve(100u) == boil::ErrorCode::Ok);

		std::vector<CharacterHandle> flat_chars, stair_chars, ramp_chars;
		for (uint32_t i = 0u; i < 40u; ++i) {
			auto h = sys.create(cfg, SpacePos::from_dvec3(SimdDVec3(-6.0 - (i % 4u), base_y, -4.0 + i * 0.2)));
			REQUIRE(h.ok());
			sys.get(h.value())->velocity = SimdDVec3(2.5, 0.0, 0.0);
			flat_chars.push_back(h.value());
		}
		for (uint32_t i = 0u; i < 30u; ++i) {
			auto h = sys.create(cfg, SpacePos::from_dvec3(SimdDVec3(0.4, base_y, -34.0 + i * 0.95)));
			REQUIRE(h.ok());
			sys.get(h.value())->velocity = SimdDVec3(2.5, 0.0, 0.0);
			stair_chars.push_back(h.value());
		}
		for (uint32_t i = 0u; i < 30u; ++i) {
			auto h = sys.create(cfg, SpacePos::from_dvec3(SimdDVec3(0.5, base_y, 6.0 + i * 0.95)));
			REQUIRE(h.ok());
			sys.get(h.value())->velocity = SimdDVec3(3.0, 0.0, 0.0);
			ramp_chars.push_back(h.value());
		}
		REQUIRE(sys.count() == 100u);

		constexpr double kDt = 1.0 / 60.0;
		bool any_walked_stairs = false;
		for (int step = 0; step < 90; ++step) {
			sys.update_batch(kDt, bodies, shapes, bp, &scheduler);
			for (CharacterHandle h : stair_chars) {
				if (sys.get(h)->walked_stairs_last_step) {
					any_walked_stairs = true;
				}
			}
		}

		// Verify flat-ground group walked ~3.75 m cleanly and stayed grounded.
		for (CharacterHandle h : flat_chars) {
			const CharacterVirtual *c = sys.get(h);
			REQUIRE(c != nullptr);
			CHECK(c->ground_state == GroundState::OnGround);
			CHECK(c->position.to_dvec3().y() == doctest::Approx(base_y).epsilon(0.03));
		}
		CHECK(sys.get(flat_chars[0])->position.to_dvec3().x() == doctest::Approx(-6.0 + 2.5 * 1.5).epsilon(0.08));
		CHECK(any_walked_stairs);
		for (CharacterHandle h : stair_chars) {
			const CharacterVirtual *c = sys.get(h);
			CHECK(c->ground_state == GroundState::OnGround);
			CHECK(c->position.to_dvec3().x() > 2.0);
			CHECK(c->position.to_dvec3().y() == doctest::Approx(base_y + 0.25).epsilon(0.03));
		}
		for (CharacterHandle h : ramp_chars) {
			const CharacterVirtual *c = sys.get(h);
			CHECK(c->position.to_dvec3().x() < 2.2);
			CHECK(c->position.to_dvec3().y() < base_y + 0.15);
		}
	}

	TEST_CASE("CharacterMovingPlatformVelocityTracking") {
		BodyStore bodies;
		ShapeStore shapes;
		SpaceBroadphase bp;

		const BodyHandle plat = add_box_body(
			bodies, shapes, SimdVec3(4.0f, 0.25f, 4.0f),
			SpacePos::from_dvec3(SimdDVec3(0.0, -0.25, 0.0)), MotionType::Kinematic);
		const uint32_t pslot = bodies.slot_of(plat);
		const SimdDVec3 plat_vel(4.0, 0.0, 0.0);
		bodies.linear_velocities()[pslot] = plat_vel;
		sync_broadphase(bodies, shapes, bp);

		CharacterConfig cfg{};
		cfg.half_height = 0.5f; cfg.radius = 0.3f; cfg.skin_width = 0.01f;
		const double base_y = static_cast<double>(cfg.half_height + cfg.radius + cfg.skin_width);
		CharacterSystem sys;
		auto ch_res = sys.create(cfg, SpacePos::from_dvec3(SimdDVec3(0.0, base_y, 0.0)));
		REQUIRE(ch_res.ok());
		const CharacterHandle ch = ch_res.value();

		constexpr double kDt = 1.0 / 60.0;
		for (int step = 0; step < 30; ++step) {
			bodies.positions()[pslot].advance(plat_vel * kDt);
			sync_broadphase(bodies, shapes, bp);
			sys.update_batch(kDt, bodies, shapes, bp, nullptr);
		}

		// GRD-10: character rides platform and tracks exact support velocity.
		const CharacterVirtual *c = sys.get(ch);
		CHECK(c->ground_state == GroundState::OnGround);
		CHECK(c->support_body == plat);
		CHECK(c->ground_velocity.x() == doctest::Approx(4.0).epsilon(0.01));
		CHECK(c->position.to_dvec3().x() == doctest::Approx(4.0 * 0.5).epsilon(0.05));

		// GRD-11: jumping off moving platform inherits horizontal platform velocity.
		sys.get(ch)->velocity = SimdDVec3(0.0, 5.0, 0.0);
		sys.update_batch(kDt, bodies, shapes, bp, nullptr);
		CHECK(sys.get(ch)->ground_state == GroundState::InAir);
		CHECK(sys.get(ch)->velocity.x() == doctest::Approx(4.0).epsilon(0.01));
		CHECK(sys.get(ch)->velocity.y() == doctest::Approx(5.0).epsilon(0.01));
	}

	TEST_CASE("CharacterDynamicBodyPush") {
		BodyStore bodies;
		ShapeStore shapes;
		SpaceBroadphase bp;

		add_box_body(bodies, shapes, SimdVec3(20.0f, 0.5f, 20.0f), SpacePos::from_dvec3(SimdDVec3(0.0, -0.5, 0.0)));
		const BodyHandle crate = add_box_body(
			bodies, shapes, SimdVec3(0.5f, 0.5f, 0.5f),
			SpacePos::from_dvec3(SimdDVec3(1.2, 0.5, 0.0)), MotionType::Dynamic, DQuat::identity(), 10.0f);
		sync_broadphase(bodies, shapes, bp);

		CharacterConfig cfg{};
		cfg.half_height = 0.5f; cfg.radius = 0.3f; cfg.push_strength = 300.0f; cfg.max_step_height = 0.0f;
		CharacterSystem sys;
		auto h = sys.create(cfg, SpacePos::from_dvec3(SimdDVec3(0.0, 0.81, 0.0)));
		REQUIRE(h.ok());
		sys.get(h.value())->velocity = SimdDVec3(3.0, 0.0, 0.0);

		bool any_pushed = false;
		for (int step = 0; step < 30; ++step) {
			sys.update_batch(1.0 / 60.0, bodies, shapes, bp, nullptr);
			if (!sys.last_step_pushes().empty()) {
				any_pushed = true;
			}
		}
		CHECK(bodies.linear_velocities()[bodies.slot_of(crate)].x() > 0.5);
		CHECK(any_pushed);
	}

	TEST_CASE("VehiclePhysicsLawsGRD") {
		// GRD-01: exact rolling kinematics v = omega * r
		CHECK(VehicleController::rolling_linear_speed(5.0, 0.4) == doctest::Approx(2.0).epsilon(1.0e-12));

		// GRD-04: combined friction ellipse clamp
		double fx = 1000.0, fy = 1000.0;
		VehicleController::clamp_friction_ellipse(fx, fy, 600.0, 800.0);
		const double util = (fx / 600.0) * (fx / 600.0) + (fy / 800.0) * (fy / 800.0);
		CHECK(util == doctest::Approx(1.0).epsilon(1.0e-12));
		double ix = 200.0, iy = 300.0;
		VehicleController::clamp_friction_ellipse(ix, iy, 600.0, 800.0);
		CHECK(ix == doctest::Approx(200.0));
		CHECK(iy == doctest::Approx(300.0));

		// GRD-06: static suspension sag 1000 N / 20 kN/m = 0.05 m
		CHECK(VehicleController::static_suspension_sag(1000.0, 20000.0) == doctest::Approx(0.05).epsilon(1.0e-12));
		WheelConfig wc{};
		wc.min_len = 0.15f; wc.max_len = 0.50f; wc.spring_k = 20000.0f; wc.damper_c = 1000.0f; wc.bump_stop_k = 100000.0f;
		CHECK(VehicleController::compute_suspension_force(0.45, 0.0, wc) == doctest::Approx(1000.0).epsilon(1.0e-6));

		// GRD-07: bump stop is compression-only and suspension never pulls on extension
		CHECK(VehicleController::compute_suspension_force(0.15, 0.0, wc) == doctest::Approx(7000.0).epsilon(1.0e-6));
		CHECK(VehicleController::compute_suspension_force(0.10, 0.0, wc) == doctest::Approx(8000.0 + 5000.0).epsilon(1.0e-6));
		CHECK(VehicleController::compute_suspension_force(0.60, -5.0, wc) == doctest::Approx(0.0));
		CHECK(VehicleController::compute_suspension_force(0.45, -10.0, wc) == doctest::Approx(0.0));

		// GRD-08: passive braking never reverses wheel spin
		double omega_pos = 10.0, omega_neg = -10.0;
		for (int i = 0; i < 40; ++i) {
			omega_pos = VehicleController::apply_passive_brake(omega_pos, 1.5, 500.0, 1.0 / 60.0);
			omega_neg = VehicleController::apply_passive_brake(omega_neg, 1.5, 500.0, 1.0 / 60.0);
			CHECK(omega_pos >= 0.0);
			CHECK(omega_neg <= 0.0);
		}
		CHECK(omega_pos == doctest::Approx(0.0));
		CHECK(omega_neg == doctest::Approx(0.0));
	}

	TEST_CASE("VehicleFourWheelDriveAndBrake") {
		BodyStore bodies;
		ShapeStore shapes;
		SpaceBroadphase bp;

		add_box_body(bodies, shapes, SimdVec3(200.0f, 0.5f, 200.0f), SpacePos::from_dvec3(SimdDVec3(0.0, -0.5, 0.0)));
		const BodyHandle chassis = add_box_body(
			bodies, shapes, SimdVec3(0.9f, 0.35f, 2.0f),
			SpacePos::from_dvec3(SimdDVec3(0.0, 0.72, 0.0)), MotionType::Dynamic, DQuat::identity(), 1200.0f);
		sync_broadphase(bodies, shapes, bp);

		VehicleConfig vcfg{};
		vcfg.kind = VehicleKind::Wheeled;
		vcfg.chassis = chassis;
		vcfg.max_drive_torque = 3200.0f;

		const std::array<WheelConfig, 4> wheels = {
			make_std_wheel(SimdVec3(-0.85f, -0.10f,  1.35f), true,  true),
			make_std_wheel(SimdVec3( 0.85f, -0.10f,  1.35f), true,  true),
			make_std_wheel(SimdVec3(-0.85f, -0.10f, -1.35f), false, true),
			make_std_wheel(SimdVec3( 0.85f, -0.10f, -1.35f), false, true),
		};
		VehicleController veh;
		REQUIRE(veh.configure(vcfg, wheels) == boil::ErrorCode::Ok);
		constexpr double kDt = 1.0 / 60.0;
		const SimdDVec3 gravity(0.0, -boil::units::kGravityEarth, 0.0);
		VehicleInput in{};
		in.throttle = 1.0f;
		veh.set_input(in);
		for (int step = 0; step < 90; ++step) {
			veh.update(kDt, bodies, shapes, bp);
			bodies.integrate_active_free_motion(kDt, gravity);
		}
		const uint32_t cslot = bodies.slot_of(chassis);
		for (const auto &ws : veh.wheel_states()) {
			CHECK(ws.grounded);
			CHECK(ws.suspension_force > 0.0f);
			CHECK(ws.omega > 0.0f);
		}
		const double peak_vz = bodies.linear_velocities()[cslot].z();
		CHECK(peak_vz > 5.0);
		CHECK(bodies.positions()[cslot].to_dvec3().z() > 3.0);

		// Brake hard for 1.5 seconds and confirm stop without wheel spin reversal (GRD-08).
		in.throttle = 0.0f;
		in.brake = 1.0f;
		veh.set_input(in);
		for (int step = 0; step < 90; ++step) {
			veh.update(kDt, bodies, shapes, bp);
			bodies.integrate_active_free_motion(kDt, gravity);
			for (const auto &ws : veh.wheel_states()) {
				CHECK(ws.omega >= -1.0e-5f);
			}
		}
		CHECK(bodies.linear_velocities()[cslot].z() < peak_vz * 0.2);
	}

	TEST_CASE("VehicleTrackedSkidSteerAndMotorcycleLean") {
		// Tracked vehicle skid-steer turn in place.
		{
			BodyStore bodies;
			ShapeStore shapes;
			SpaceBroadphase bp;
			add_box_body(bodies, shapes, SimdVec3(100.0f, 0.5f, 100.0f), SpacePos::from_dvec3(SimdDVec3(0.0, -0.5, 0.0)));
			const BodyHandle tank = add_box_body(
				bodies, shapes, SimdVec3(1.1f, 0.45f, 2.2f),
				SpacePos::from_dvec3(SimdDVec3(0.0, 0.72, 0.0)), MotionType::Dynamic, DQuat::identity(), 2500.0f);
			sync_broadphase(bodies, shapes, bp);

			VehicleConfig vcfg{};
			vcfg.kind = VehicleKind::Tracked;
			vcfg.chassis = tank;
			vcfg.max_drive_torque = 12000.0f;
			auto make_track_wheel = [](float x, float z) {
				WheelConfig w = make_std_wheel(SimdVec3(x, -0.10f, z), false, true, 0.35f);
				w.grip_lat = 0.55f;
				return w;
			};
			const std::array<WheelConfig, 6> track_wheels = {
				make_track_wheel(-1.1f, 1.2f), make_track_wheel(-1.1f, 0.0f), make_track_wheel(-1.1f, -1.2f),
				make_track_wheel( 1.1f, 1.2f), make_track_wheel( 1.1f, 0.0f), make_track_wheel( 1.1f, -1.2f),
			};
			VehicleController veh;
			REQUIRE(veh.configure(vcfg, track_wheels) == boil::ErrorCode::Ok);
			VehicleInput in{};
			in.throttle = 0.0f;
			in.steer = 1.0f; // Left forward (+Z), right backward (-Z) -> +Y yaw (turn right)
			veh.set_input(in);

			constexpr double kDt = 1.0 / 60.0;
			const SimdDVec3 gravity(0.0, -boil::units::kGravityEarth, 0.0);
			const uint32_t tslot = bodies.slot_of(tank);
			double max_fwd_x = 0.0;
			double min_up_y = 1.0;
			for (int step = 0; step < 90; ++step) {
				veh.update(kDt, bodies, shapes, bp);
				bodies.integrate_active_free_motion(kDt, gravity);
				const SimdDVec3 fwd = bodies.rotations()[tslot].rotate(SimdDVec3::unit_z());
				const SimdDVec3 up = bodies.rotations()[tslot].rotate(SimdDVec3::unit_y());
				if (fwd.x() > max_fwd_x) max_fwd_x = fwd.x();
				if (up.y() < min_up_y) min_up_y = up.y();
			}
			CHECK(bodies.angular_velocities()[tslot].y() > 0.3);
			CHECK(max_fwd_x > 0.5);
			CHECK(min_up_y > 0.95);
		}

		// Motorcycle lean-stability assist.
		{
			BodyStore bodies;
			ShapeStore shapes;
			SpaceBroadphase bp;
			add_box_body(bodies, shapes, SimdVec3(100.0f, 0.5f, 100.0f), SpacePos::from_dvec3(SimdDVec3(0.0, -0.5, 0.0)));
			const BodyHandle bike = add_box_body(
				bodies, shapes, SimdVec3(0.25f, 0.35f, 0.9f),
				SpacePos::from_dvec3(SimdDVec3(0.0, 0.65, 0.0)), MotionType::Dynamic, DQuat::identity(), 220.0f);
			sync_broadphase(bodies, shapes, bp);

			VehicleConfig vcfg{};
			vcfg.kind = VehicleKind::Motorcycle;
			vcfg.chassis = bike;
			vcfg.max_drive_torque = 600.0f;
			const std::array<WheelConfig, 2> wheels = {
				make_std_wheel(SimdVec3(0.0f, -0.10f,  0.70f), true,  false, 0.32f),
				make_std_wheel(SimdVec3(0.0f, -0.10f, -0.70f), false, true,  0.32f),
			};
			VehicleController veh;
			REQUIRE(veh.configure(vcfg, wheels) == boil::ErrorCode::Ok);
			VehicleInput in{};
			in.throttle = 0.6f;
			in.steer = 0.5f;
			veh.set_input(in);

			constexpr double kDt = 1.0 / 60.0;
			const SimdDVec3 gravity(0.0, -boil::units::kGravityEarth, 0.0);
			for (int step = 0; step < 60; ++step) {
				veh.update(kDt, bodies, shapes, bp);
				bodies.integrate_active_free_motion(kDt, gravity);
			}
			const uint32_t bslot = bodies.slot_of(bike);
			CHECK(bodies.rotations()[bslot].is_finite());
			CHECK(bodies.linear_velocities()[bslot].length() > 1.0);
			const SimdDVec3 up = bodies.rotations()[bslot].rotate(SimdDVec3::unit_y());
			CHECK(up.y() > 0.5);
		}
	}

	TEST_CASE("RagdollHumanoid16CreationAndValidation") {
		BodyStore bodies;
		ShapeStore shapes;

		// Reject invalid specs cleanly.
		CHECK(!RagdollRig::validate_specs({}).ok());
		BoneSpec bad_root{};
		bad_root.parent_index = 0;
		CHECK(!RagdollRig::validate_specs(std::span<const BoneSpec>(&bad_root, 1u)).ok());
		BoneSpec bad_cycle[2]{};
		bad_cycle[0].parent_index = -1;
		bad_cycle[1].parent_index = 1;
		CHECK(!RagdollRig::validate_specs(bad_cycle).ok());
		CHECK(bodies.empty());

		auto rig_res = RagdollRig::create_humanoid_16(
			SpacePos::from_dvec3(SimdDVec3(0.0, 1.0, 0.0)), DQuat::identity(), bodies, shapes);
		REQUIRE(rig_res.ok());
		RagdollRig rig = std::move(rig_res.value());

		CHECK(rig.bone_count() == 16u);
		CHECK(rig.joint_count() == 15u);
		CHECK(bodies.size() == 16u);
		CHECK(shapes.count() == 16u);
		CHECK(RagdollRig::validate_specs(rig.specs()).ok());

		// Verify emitted joint anchors coincide in world space at rest pose.
		for (const RagdollJointSpec &js : rig.joint_specs()) {
			REQUIRE(bodies.is_alive(js.parent_body));
			REQUIRE(bodies.is_alive(js.child_body));
			const uint32_t ps = bodies.slot_of(js.parent_body);
			const uint32_t cs = bodies.slot_of(js.child_body);
			const SpacePos ap = bodies.positions()[ps].translated(
				bodies.rotations()[ps].rotate(SimdDVec3::from_vec3f(js.parent_local_anchor)));
			const SpacePos ac = bodies.positions()[cs].translated(
				bodies.rotations()[cs].rotate(SimdDVec3::from_vec3f(js.child_local_anchor)));
			CHECK((ap - ac).length() < 1.0e-5);
		}

		rig.destroy_ragdoll(bodies, shapes);
		CHECK(rig.empty());
		CHECK(bodies.empty());
		CHECK(shapes.count() == 0u);
	}

	TEST_CASE("RagdollSoftPDAndHardPoseDrive") {
		BodyStore bodies;
		ShapeStore shapes;

		auto rig_res = RagdollRig::create_humanoid_16(
			SpacePos::from_dvec3(SimdDVec3(0.0, 1.0, 0.0)), DQuat::identity(), bodies, shapes);
		REQUIRE(rig_res.ok());
		RagdollRig rig = std::move(rig_res.value());

		std::vector<SpacePos> target_pos(rig.bone_count());
		std::vector<DQuat> target_rot(rig.bone_count());
		const DQuat delta_rot = DQuat::from_axis_angle(SimdDVec3::unit_y(), boil::units::deg_to_rad(60.0));
		const SimdDVec3 delta_pos(0.8, 0.4, -0.5);
		for (uint32_t i = 0u; i < rig.bone_count(); ++i) {
			const uint32_t s = bodies.slot_of(rig.bone_body(i));
			target_pos[i] = bodies.positions()[s].translated(delta_pos);
			target_rot[i] = (delta_rot * bodies.rotations()[s]).normalized();
		}

		// Soft-keyed implicit velocity PD drive converges smoothly.
		constexpr double kDt = 1.0 / 60.0;
		for (int step = 0; step < 60; ++step) {
			rig.drive_to_pose(target_rot, target_pos, kDt, 20.0f, bodies, 1.0f, RagdollDriveMode::SoftPD);
			bodies.integrate_active_free_motion(kDt, SimdDVec3::zero());
		}

		for (uint32_t i = 0u; i < rig.bone_count(); ++i) {
			const uint32_t s = bodies.slot_of(rig.bone_body(i));
			const double pos_err = (target_pos[i] - bodies.positions()[s]).length();
			const double rot_dot = std::abs(DQuat::dot(target_rot[i], bodies.rotations()[s]));
			CHECK(pos_err < 0.02);
			CHECK(rot_dot > 0.999);
		}

		// Hard-keyed pose drive matches exact target pose immediately.
		for (uint32_t i = 0u; i < rig.bone_count(); ++i) {
			target_pos[i] = target_pos[i].translated(SimdDVec3(0.5, 0.0, 0.0));
		}
		rig.drive_to_pose(target_rot, target_pos, kDt, 0.0f, bodies, 1.0f, RagdollDriveMode::HardKinematic);
		for (uint32_t i = 0u; i < rig.bone_count(); ++i) {
			const uint32_t s = bodies.slot_of(rig.bone_body(i));
			CHECK((target_pos[i] - bodies.positions()[s]).length() < 1.0e-12);
			CHECK(bodies.linear_velocities()[s].x() == doctest::Approx(0.5 / kDt).epsilon(1.0e-4));
		}

		rig.destroy_ragdoll(bodies, shapes);
	}

} // TEST_SUITE("L5_Actors")

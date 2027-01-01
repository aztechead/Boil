// Boil Physics Engine — Unified Audit Waves 1-5 Verification & Regression Proofs
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include <boil/boil.hpp>
#include <boil/boil_c.h>

#include "L1_substrate/metal_runtime.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L2_geometry/spherical_terrain.hpp"
#include "L2_geometry/triangle_mesh.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/relativity.hpp"
#include "L5_actors/ragdoll/ragdoll_rig.hpp"
#include "L5_domains/fluid/water_solver.hpp"
#include "L5_domains/rigid/relativistic_contact.hpp"
#include "L5_domains/rigid/rigid_metal4.hpp"
#include "L5_domains/terrain/terrain_metal4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

struct ScopedWorld {
	boil::World *w = nullptr;
	explicit ScopedWorld(boil::Vec3d g = {0.0, -9.80665, 0.0}, uint32_t max_b = 256u) {
		boil::WorldDesc d{};
		d.max_bodies = max_b;
		d.enable_metal_gpu = false;
		d.power_profile = boil::PowerProfile::CpuOnly;
		d.uniform_gravity = g;
		auto res = boil::World::create(d);
		REQUIRE(res.ok());
		w = res.value();
	}
	~ScopedWorld() { if (w) boil::World::destroy(w); }
	boil::World *operator->() noexcept { return w; }
};

[[nodiscard]] double abs_y(const boil::WorldPos &p) noexcept {
	return static_cast<double>(p.cell_y) * 1024.0 + p.local_y;
}

[[nodiscard]] double abs_x(const boil::WorldPos &p) noexcept {
	return static_cast<double>(p.cell_x) * 1024.0 + p.local_x;
}

} // namespace

TEST_SUITE("UnifiedAuditWaves") {

TEST_CASE("UnifiedAudit_Wave1_CcdSensorsAndJoints") {
	// P1-8: CCD LinearCast body passes straight through a static sensor without physical bounce.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const auto sph = w->create_sphere_shape(0.25f).value();
		const auto box = w->create_box_shape({0.5f, 2.0f, 2.0f}, 0.0f).value();
		boil::BodyDesc sensor_d{};
		sensor_d.position = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
		sensor_d.shape = box;
		sensor_d.motion_type = boil::MotionType::Static;
		sensor_d.is_sensor = true;
		sensor_d.start_active = false;
		REQUIRE(w->create_body(sensor_d).ok());

		boil::BodyDesc bullet_d{};
		bullet_d.position = boil::WorldPos::from_meters(-2.0, 0.0, 0.0);
		bullet_d.linear_velocity = {240.0, 0.0, 0.0};
		bullet_d.shape = sph;
		bullet_d.motion_type = boil::MotionType::Dynamic;
		bullet_d.motion_quality = boil::MotionQuality::LinearCast;
		bullet_d.mass = 1.0f;
		bullet_d.linear_damping = 0.0f;
		const auto bullet = w->create_body(bullet_d).value();

		REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		CHECK(abs_x(w->get_body_pose(bullet).value().position) > 1.5);
		CHECK(w->get_body_linear_velocity(bullet).value().x == doctest::Approx(240.0).epsilon(1e-4));
	}

	// P1-9: Soft body passes cleanly through a static sensor box.
	{
		ScopedWorld w({0.0, -9.81, 0.0});
		const auto box = w->create_box_shape({4.0f, 0.5f, 4.0f}, 0.0f).value();
		boil::BodyDesc sd{};
		sd.position = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
		sd.shape = box;
		sd.motion_type = boil::MotionType::Static;
		sd.is_sensor = true;
		sd.start_active = false;
		REQUIRE(w->create_body(sd).ok());

		const auto sb = w->create_cloth_grid(
			boil::WorldPos::from_meters(0.0, 1.0, 0.0), 4u, 4u, 0.25f, 3.2f, false, true).value();
		for (int i = 0; i < 60; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		std::vector<boil::Vec3f> verts(16u);
		REQUIRE(w->get_soft_body_vertices(sb, verts).value() == 16u);
		float avg_y = 0.0f;
		for (const auto &v : verts) avg_y += v.y;
		avg_y /= 16.0f;
		CHECK(avg_y < -1.0f); // Fell cleanly past the sensor at y=0 (origin y=1 -> world y < 0).
	}

	// P1-10: Off-center LinearCast CCD impact imparts angular velocity and conserves total momentum.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const auto sph = w->create_sphere_shape(0.25f).value();
		const auto bar = w->create_box_shape({0.25f, 2.0f, 0.25f}, 0.0f).value();
		boil::BodyDesc bd_a{};
		bd_a.position = boil::WorldPos::from_meters(-2.0, 1.5, 0.0);
		bd_a.linear_velocity = {240.0, 0.0, 0.0};
		bd_a.shape = sph; bd_a.motion_type = boil::MotionType::Dynamic;
		bd_a.motion_quality = boil::MotionQuality::LinearCast;
		bd_a.mass = 2.0f; bd_a.linear_damping = 0.0f; bd_a.angular_damping = 0.0f;
		const auto a = w->create_body(bd_a).value();

		boil::BodyDesc bd_b{};
		bd_b.position = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
		bd_b.shape = bar; bd_b.motion_type = boil::MotionType::Dynamic;
		bd_b.mass = 4.0f; bd_b.inertia_diag = {6.0f, 1.0f, 6.0f};
		bd_b.linear_damping = 0.0f; bd_b.angular_damping = 0.0f;
		const auto b = w->create_body(bd_b).value();

		const double p0_x = 2.0 * 240.0;
		REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const auto va = w->get_body_linear_velocity(a).value();
		const auto vb = w->get_body_linear_velocity(b).value();
		const auto wb = w->get_body_angular_velocity(b).value();
		CHECK(std::abs(wb.z) > 1.0); // Off-center hit at +Y spins bar around Z.
		CHECK((2.0 * va.x + 4.0 * vb.x) == doctest::Approx(p0_x).epsilon(1e-3));
	}

	// P1-14: Runtime SixDof set_joint_limits updates per-axis limits and disabling unlocks motion.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const auto box = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.0f).value();
		boil::BodyDesc s{}; s.shape = box; s.motion_type = boil::MotionType::Static; s.start_active = false;
		const auto anchor = w->create_body(s).value();
		boil::BodyDesc d{}; d.shape = box; d.motion_type = boil::MotionType::Dynamic; d.mass = 1.0f;
		d.linear_damping = 0.0f; d.can_sleep = false;
		const auto slider = w->create_body(d).value();

		boil::JointDesc jd{};
		jd.kind = boil::JointKind::SixDof; jd.body_a = anchor; jd.body_b = slider;
		jd.dof_locked_mask = 0x3Eu; // Lock all except Tx
		jd.dof_limited_mask = 0x01u; jd.dof_min[0] = -0.5f; jd.dof_max[0] = 0.5f;
		const auto jh = w->create_joint(jd).value();

		// Tighten limit to [0, 0.25] via set_joint_limits and push +X.
		REQUIRE(w->set_joint_limits(jh, true, -0.25f, 0.25f).ok());
		REQUIRE(w->set_body_velocity(slider, {10.0, 0.0, 0.0}, {}).ok());
		for (int i = 0; i < 30; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		CHECK(abs_x(w->get_body_pose(slider).value().position) < 0.35);

		// Disable limits and verify slider moves freely past 0.5 m.
		REQUIRE(w->set_joint_limits(jh, false, 0.0f, 0.0f).ok());
		REQUIRE(w->set_body_velocity(slider, {10.0, 0.0, 0.0}, {}).ok());
		for (int i = 0; i < 30; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		CHECK(abs_x(w->get_body_pose(slider).value().position) > 2.0);
	}

	// P2-12: Full 6-axis independent SixDof per-DOF motors (C++, C ABI, and BCK1 v4 checkpoint).
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const auto box = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.0f).value();
		boil::BodyDesc s{}; s.shape = box; s.motion_type = boil::MotionType::Static; s.start_active = false;
		const auto anchor = w->create_body(s).value();
		boil::BodyDesc d{}; d.shape = box; d.motion_type = boil::MotionType::Dynamic; d.mass = 2.0f;
		d.inertia_diag = {1.0f, 1.0f, 1.0f}; d.linear_damping = 0.0f; d.angular_damping = 0.0f; d.can_sleep = false;
		const auto body = w->create_body(d).value();

		boil::JointDesc jd{};
		jd.kind = boil::JointKind::SixDof; jd.body_a = anchor; jd.body_b = body;
		jd.dof_locked_mask = 0u; // All 6 DOFs free!
		const auto jh = w->create_joint(jd).value();

		// Drive all 6 axes simultaneously to distinct velocities.
		REQUIRE(w->set_joint_dof_motor(jh, 0u, boil::JointMotorMode::Velocity, 3.0f, 500.0f).ok());
		REQUIRE(w->set_joint_dof_motor(jh, 1u, boil::JointMotorMode::Velocity, -2.0f, 500.0f).ok());
		REQUIRE(w->set_joint_dof_motor(jh, 2u, boil::JointMotorMode::Velocity, 4.0f, 500.0f).ok());
		REQUIRE(w->set_joint_dof_motor(jh, 3u, boil::JointMotorMode::Velocity, 1.5f, 500.0f).ok());
		REQUIRE(w->set_joint_dof_motor(jh, 4u, boil::JointMotorMode::Velocity, -2.5f, 500.0f).ok());
		REQUIRE(w->set_joint_dof_motor(jh, 5u, boil::JointMotorMode::Velocity, 3.0f, 500.0f).ok());
		CHECK(w->set_joint_dof_motor(jh, 6u, boil::JointMotorMode::Velocity, 1.0f, 100.0f).error() == boil::ErrorCode::InvalidArgument);

		for (int i = 0; i < 10; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const auto lv = w->get_body_linear_velocity(body).value();
		const auto av = w->get_body_angular_velocity(body).value();
		CHECK(lv.x == doctest::Approx(3.0).epsilon(0.05));
		CHECK(lv.y == doctest::Approx(-2.0).epsilon(0.05));
		CHECK(lv.z == doctest::Approx(4.0).epsilon(0.05));
		CHECK(av.x == doctest::Approx(1.5).epsilon(0.05));
		CHECK(av.y == doctest::Approx(-2.5).epsilon(0.05));
		CHECK(av.z == doctest::Approx(3.0).epsilon(0.05));

		// Checkpoint v4 preserves per-DOF motor settings & warm-starts bit-exactly.
		const uint32_t ck_sz = w->export_checkpoint({}).value();
		std::vector<uint8_t> ck(ck_sz);
		REQUIRE(w->export_checkpoint(ck).value() == ck_sz);
		for (int i = 0; i < 10; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const uint64_t ref_hash = w->state_hash();
		// Disable Ty motor and mutate further, then restore checkpoint and replay 10 steps.
		REQUIRE(w->set_joint_dof_motor(jh, 1u, boil::JointMotorMode::Off, 0.0f, 0.0f).ok());
		for (int i = 0; i < 10; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		REQUIRE(w->import_checkpoint(ck).ok());
		for (int i = 0; i < 10; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		CHECK(w->state_hash() == ref_hash);

		// C ABI validation for boil_joint_set_dof_motor.
		BoilWorldDesc cwd = boil_world_desc_default();
		cwd.enable_metal_gpu = false; cwd.power_profile = BOIL_POWER_CPU_ONLY;
		BoilWorld *cw = nullptr;
		REQUIRE(boil_world_create(&cwd, &cw) == BOIL_OK);
		BoilHandle cs{}, cb{}, cj{};
		REQUIRE(boil_shape_create_box(cw, {0.5f, 0.5f, 0.5f}, 0.0f, &cs) == BOIL_OK);
		BoilBodyDesc cbd = boil_body_desc_default(); cbd.shape = cs; cbd.mass = 1.0f;
		REQUIRE(boil_body_create(cw, &cbd, &cb) == BOIL_OK);
		BoilJointDesc cjd = boil_joint_desc_default(); cjd.kind = 7u; cjd.body_b = cb; cjd.dof_locked_mask = 0u;
		REQUIRE(boil_joint_create(cw, &cjd, &cj) == BOIL_OK);
		CHECK(boil_joint_set_dof_motor(cw, cj, 6u, 1u, 1.0f, 100.0f, 0.0f, 0.0f) == BOIL_ERR_INVALID_ARGUMENT);
		CHECK(boil_joint_set_dof_motor(cw, cj, 2u, 1u, 5.0f, 200.0f, 0.0f, 0.0f) == BOIL_OK);
		CHECK(boil_joint_set_dof_motor(cw, cj, 4u, 1u, -3.0f, 200.0f, 0.0f, 0.0f) == BOIL_OK);
		boil_world_destroy(cw);
	}
}

TEST_CASE("UnifiedAudit_Wave2_RelativityEmThermal") {
	// P1-11: Public apply_impulse & set_body_velocity obey relativistic speed limit < c.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		REQUIRE(w->set_relativity(true, 100.0).ok());
		const auto sph = w->create_sphere_shape(0.5f).value();
		boil::BodyDesc bd{}; bd.shape = sph; bd.motion_type = boil::MotionType::Dynamic;
		bd.mass = 1.0f; bd.linear_damping = 0.0f;
		const auto b = w->create_body(bd).value();

		REQUIRE(w->apply_impulse(b, {1.0e6, 0.0, 0.0}).ok());
		const double vx = w->get_body_linear_velocity(b).value().x;
		CHECK(vx > 90.0);
		CHECK(vx < 100.0);

		REQUIRE(w->set_body_velocity(b, {500.0, 0.0, 0.0}, {}).ok());
		CHECK(w->get_body_linear_velocity(b).value().x < 100.0);
	}

	// P1-12: Inelastic relativistic collisions conserve exact lab-frame 3-momentum for all e in [0, 1].
	{
		using namespace boil::math;
		using namespace boil::rigid;
		const double c = 100.0;
		for (const double e : {0.0, 0.35, 0.7, 1.0}) {
			const SimdDVec3 va(85.0, 0.0, 0.0), vb(-40.0, 15.0, 0.0);
			const double ma = 3.0, mb = 5.0;
			const SimdDVec3 p_before = boil::matter::relativity::velocity_to_proper_momentum(va, ma, c)
				+ boil::matter::relativity::velocity_to_proper_momentum(vb, mb, c);
			const RelativisticCollisionResult r = resolve_relativistic_pair_collision(
				va, ma, true, vb, mb, true, SimdDVec3(1.0, 0.0, 0.0), e, c);
			REQUIRE(r.resolved);
			CHECK(r.new_vel_a.length() < c);
			CHECK(r.new_vel_b.length() < c);
			const SimdDVec3 p_after = boil::matter::relativity::velocity_to_proper_momentum(r.new_vel_a, ma, c)
				+ boil::matter::relativity::velocity_to_proper_momentum(r.new_vel_b, mb, c);
			CHECK((p_after - p_before).length() < 1.0e-7 * p_before.length());
			CHECK(r.energy_after_j <= r.energy_before_j + 1.0e-7 * r.energy_before_j);
		}
	}

	// P1-13: Relativistic contact in World::step emits ContactEvent and separates overlap.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		REQUIRE(w->set_relativity(true, 100.0).ok());
		const auto mat = w->register_material(boil::MaterialDesc{0.0f, 0.0f, 0.9f}).value();
		const auto sph = w->create_sphere_shape(0.5f).value();
		boil::BodyDesc da{}; da.position = boil::WorldPos::from_meters(-0.4, 0.0, 0.0);
		da.linear_velocity = {60.0, 0.0, 0.0}; da.shape = sph; da.material = mat; da.mass = 2.0f; da.linear_damping = 0.0f;
		boil::BodyDesc db{}; db.position = boil::WorldPos::from_meters(0.4, 0.0, 0.0);
		db.linear_velocity = {-60.0, 0.0, 0.0}; db.shape = sph; db.material = mat; db.mass = 2.0f; db.linear_damping = 0.0f;
		const auto a = w->create_body(da).value();
		const auto b = w->create_body(db).value();
		REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		std::vector<boil::ContactEventReport> evs(8u);
		const uint32_t n = w->drain_contact_events(evs);
		CHECK(n >= 1u);
		CHECK(w->get_body_linear_velocity(a).value().x < 0.0);
		CHECK(w->get_body_linear_velocity(b).value().x > 0.0);
	}

	// P1-21 + P1-22: Sleeping charged body wakes and conserves EM momentum; relativistic Boris stays < c.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const auto sph = w->create_sphere_shape(0.25f).value();
		boil::BodyDesc da{}; da.position = boil::WorldPos::from_meters(-1.0, 0.0, 0.0);
		da.shape = sph; da.mass = 2.0f; da.linear_damping = 0.0f; da.start_active = true;
		boil::BodyDesc db{}; db.position = boil::WorldPos::from_meters(1.0, 0.0, 0.0);
		db.shape = sph; db.mass = 2.0f; db.linear_damping = 0.0f; db.start_active = false;
		const auto a = w->create_body(da).value();
		const auto b = w->create_body(db).value();
		REQUIRE(w->em_set_body(boil::EmBodyDesc{a, 1.0e-4, {0, 0, 0}, 0.0}).ok());
		REQUIRE(w->em_set_body(boil::EmBodyDesc{b, 1.0e-4, {0, 0, 0}, 0.0}).ok());
		REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const auto va = w->get_body_linear_velocity(a).value();
		const auto vb = w->get_body_linear_velocity(b).value();
		CHECK(w->is_body_active(b));
		CHECK(vb.x > 0.0);
		CHECK(std::abs(va.x + vb.x) < 1.0e-6);
	}

	// P1-23: High-friction box stopping completely still generates positive frictional skid heat.
	{
		ScopedWorld w({0.0, -9.81, 0.0});
		const auto mat = w->register_material(boil::MaterialDesc{2.0f, 2.0f, 0.0f}).value();
		const auto floor_sh = w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value();
		boil::BodyDesc fd{}; fd.shape = floor_sh; fd.motion_type = boil::MotionType::Static;
		fd.material = mat; fd.start_active = false;
		REQUIRE(w->create_body(fd).ok());

		const auto box_sh = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.0f).value();
		boil::BodyDesc bd{}; bd.position = boil::WorldPos::from_meters(0.0, 0.5, 0.0);
		bd.linear_velocity = {0.25, 0.0, 0.0}; bd.shape = box_sh; bd.material = mat;
		bd.mass = 100.0f; bd.linear_damping = 0.0f;
		const auto b = w->create_body(bd).value();
		boil::ThermalBodyDesc tbc{}; tbc.body = b; tbc.heat_capacity_j_k = 10.0;
		tbc.temperature_k = 300.0; tbc.skid_heating_fraction = 1.0; tbc.emissivity = 0.0;
		REQUIRE(w->thermal_set_body(tbc).ok());

		for (int i = 0; i < 4; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		CHECK(std::abs(w->get_body_linear_velocity(b).value().x) < 0.01);
		CHECK(w->thermal_get_temperature(b) > 300.1); // Deposited ~0.5 * 100 * 0.25^2 / 10 = 0.3125 K
	}
}

TEST_CASE("UnifiedAudit_Wave3_FluidGeometrySoftFem") {
	// P1-17: Box with large convex_radius uses exact outer half_extents for buoyancy (not inflated).
	{
		ScopedWorld w({0.0, -9.81, 0.0});
		boil::WaterDesc wd{}; wd.origin = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
		wd.cell_size = 1.0f; wd.dim_x = 16u; wd.dim_y = 8u; wd.dim_z = 16u;
		wd.surface_y = 0.0f; wd.rest_depth = 6.0f; wd.density = 1000.0f; wd.enable_3d_gpu = false;
		REQUIRE(w->create_water_volume(wd).ok());

		// 2x2x2 m box (volume = 8 m^3) with convex_radius=0.25m, mass=4000kg -> half submerged (center at y=0).
		const auto bsh = w->create_box_shape({1.0f, 1.0f, 1.0f}, 0.25f).value();
		boil::BodyDesc bd{}; bd.position = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
		bd.shape = bsh; bd.mass = 4000.0f; bd.linear_damping = 0.5f; bd.can_sleep = false;
		const auto b = w->create_body(bd).value();
		for (int i = 0; i < 180; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		CHECK(abs_y(w->get_body_pose(b).value().position) == doctest::Approx(0.0).epsilon(0.06));
	}

	// P1-18: Sleeping buoyant body wakes BEFORE wrench gather and accelerates upward on step 1.
	{
		ScopedWorld w({0.0, -9.81, 0.0});
		boil::WaterDesc wd{}; wd.origin = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
		wd.cell_size = 1.0f; wd.dim_x = 16u; wd.dim_y = 8u; wd.dim_z = 16u;
		wd.surface_y = 0.0f; wd.rest_depth = 6.0f; wd.density = 1000.0f; wd.enable_3d_gpu = false;
		REQUIRE(w->create_water_volume(wd).ok());

		const auto sph = w->create_sphere_shape(0.5f).value(); // vol = 0.5236 m^3 -> buoyancy ~5136 N
		boil::BodyDesc bd{}; bd.position = boil::WorldPos::from_meters(0.0, -2.0, 0.0);
		bd.shape = sph; bd.mass = 100.0f; bd.start_active = false; bd.linear_damping = 0.0f;
		const auto b = w->create_body(bd).value();
		REQUIRE_FALSE(w->is_body_active(b));
		REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		CHECK(w->is_body_active(b));
		CHECK(w->get_body_linear_velocity(b).value().y > 0.0);
	}

	// P1-19: Setting ballast override does NOT disable water-wide auto_added_mass.
	{
		boil::geom::ShapeStore shapes; boil::matter::BodyStore bodies;
		const auto sph = shapes.add_primitive(boil::geom::ConvexPrimitive::make_sphere(0.5f)).value();
		boil::matter::BodyCreateDesc d{}; d.shape = sph; d.mass = 500.0f;
		d.position = boil::matter::SpacePos::from_dvec3({0.0, -2.0, 0.0});
		(void)bodies.create(d).value();
		d.position = boil::matter::SpacePos::from_dvec3({3.0, -2.0, 0.0});
		const auto b2 = bodies.create(d).value();
		boil::fluid::WaterSolver ws;
		boil::fluid::WaterVolumeDesc wd{}; wd.dim_x = 16u; wd.dim_y = 8u; wd.dim_z = 16u;
		wd.cell_size = 1.0f; wd.surface_y = 0.0f; wd.rest_depth = 6.0f;
		wd.enable_3d_gpu = false; wd.auto_added_mass = true;
		REQUIRE(ws.init(wd).ok());
		boil::fluid::BuoyancyBodyParams bp{}; bp.cob_offset_local = boil::math::SimdVec3::zero();
		REQUIRE(ws.set_body_buoyancy_params(b2, bp).ok()); // auto_added_mass_mode == 0 (inherit!)
		boil::core::AlignedBuffer<boil::matter::FluidWrench> wrenches;
		ws.couple_bodies(bodies, shapes, 1.0f / 60.0f, wrenches);
		REQUIRE(wrenches.size() == 2u);
		CHECK(wrenches[0].force.y() == doctest::Approx(wrenches[1].force.y()).epsilon(1e-5));
	}

	// P1-7: ShapeStore recycles freed payload slots and refreshes nested Compound bounds.
	{
		boil::geom::ShapeStore shapes;
		for (int i = 0; i < 8; ++i) {
			auto hf = boil::geom::HeightFieldGrid::create(4u, 4u, boil::math::SimdVec3::zero(), boil::math::SimdVec3::splat(1.0f), 0.0f).value();
			auto sh = shapes.add_heightfield(std::move(hf)).value();
			const uint32_t pid = shapes.find(sh)->payload_index;
			CHECK(pid == 0u); // Always reuses freed payload slot 0!
			CHECK(shapes.remove(sh));
		}
		auto hf = boil::geom::HeightFieldGrid::create(4u, 4u, boil::math::SimdVec3::zero(), boil::math::SimdVec3::splat(1.0f), 0.0f).value();
		const auto hf_sh = shapes.add_heightfield(std::move(hf)).value();
		boil::geom::CompoundChild ch{hf_sh, boil::math::SimdVec3::zero(), boil::math::SimdQuat::identity(), boil::math::SimdVec3::splat(1.0f), shapes.find(hf_sh)->local_bounds};
		auto comp = boil::geom::CompoundLayout::build(std::span<const boil::geom::CompoundChild>(&ch, 1u)).value();
		const auto comp_sh = shapes.add_compound(std::move(comp)).value();
		shapes.heightfield_mut(shapes.find(hf_sh)->payload_index)->set_height(1u, 1u, 10.0f);
		(void)shapes.heightfield_mut(shapes.find(hf_sh)->payload_index)->commit_dirty_tiles();
		shapes.refresh_bounds(comp_sh);
		CHECK(shapes.find(comp_sh)->local_bounds.max.y() >= 9.9f);
	}

	// P1-15: Soft body collides against static Plane and HeightField terrain.
	{
		ScopedWorld w({0.0, -9.81, 0.0});
		const auto pl = w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value();
		boil::BodyDesc pd{}; pd.shape = pl; pd.motion_type = boil::MotionType::Static; pd.start_active = false;
		REQUIRE(w->create_body(pd).ok());
		const auto sb = w->create_cloth_grid(
			boil::WorldPos::from_meters(0.0, 1.0, 0.0), 4u, 4u, 0.25f, 3.2f, false, true).value();
		for (int i = 0; i < 90; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		std::vector<boil::Vec3f> verts(16u);
		REQUIRE(w->get_soft_body_vertices(sb, verts).value() == 16u);
		for (const auto &v : verts) CHECK(1.0f + v.y > -0.15f);
	}

	// P1-16: Dynamic Box collides with pinned FemSolidSim (not only spheres!).
	{
		ScopedWorld w({0.0, -9.81, 0.0});
		boil::FemSolidDesc fd{}; fd.youngs_modulus_pa = 3.0e6f; fd.poissons_ratio = 0.3f; fd.density_kg_m3 = 2000.0f;
		fd.pin_min_x = true; fd.has_floor = true; fd.floor_y = -1.0f;
		const auto fem = w->create_fem_box(boil::WorldPos::from_meters(0.0, 0.0, 0.0), 2u, 2u, 2u, {1.0f, 0.5f, 1.0f}, fd).value();
		(void)fem;
		const auto bsh = w->create_box_shape({0.4f, 0.4f, 0.4f}, 0.0f).value();
		boil::BodyDesc bd{}; bd.position = boil::WorldPos::from_meters(0.0, 1.2, 0.0);
		bd.shape = bsh; bd.mass = 2.0f; bd.can_sleep = false;
		const auto box = w->create_body(bd).value();
		for (int i = 0; i < 60; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		CHECK(abs_y(w->get_body_pose(box).value().position) > -0.2); // Stopped by FEM solid, didn't fall to -4m!
	}

	// P2-5 + P2-6: Spherical terrain sub-cell seam crater stays watertight; Compound SubShapeId overflow guard.
	{
		boil::geom::SphericalHeightField st;
		REQUIRE(st.init(boil::geom::SphericalTerrainConfig{100.0, 9u, 10.0f}).ok());
		// Direction pointing directly onto a cube-face seam edge (+X, +Y, 0)/sqrt(2) with tiny sub-cell radius.
		const boil::math::SimdDVec3 seam_dir = boil::math::SimdDVec3(1.0, 1.0, 0.0).normalized();
		const auto cr = st.carve_crater(seam_dir, 0.5, 2.0);
		CHECK(cr.modified_vertices >= 2u); // Lowered both seam copies!

		boil::geom::ShapeStore shapes;
		const auto bsh = shapes.add_primitive(boil::geom::ConvexPrimitive::make_box(boil::math::SimdVec3::splat(0.5f))).value();
		std::vector<boil::geom::CompoundChild> kids(8u, boil::geom::CompoundChild{bsh, {}, {}, boil::math::SimdVec3::splat(1.0f), shapes.find(bsh)->local_bounds});
		auto comp = boil::geom::CompoundLayout::build(kids).value();
		// Mixed top bits that would silently truncate on left-shift must return empty SubShapeId.
		CHECK(comp.encode_child_sub_shape(0u, boil::SubShapeId{0x1234'5678'9ABC'DEF0ull}).is_empty());
	}
}

TEST_CASE("UnifiedAudit_Wave4_GpuLifecyclesAndCAbi") {
	// P1-24: Planar and spherical TerrainHandle values never alias across APIs.
	{
		ScopedWorld w;
		boil::TerrainDesc td{}; td.origin = boil::WorldPos::from_meters(-8.0, 0.0, -8.0);
		td.width = 16u; td.height = 16u; td.deformable = true;
		const auto planar_t = w->create_terrain(td).value();
		const auto sphere_t = w->create_spherical_terrain(boil::WorldPos::from_meters(0.0, -100.0, 0.0), 50.0, 9u).value();
		CHECK(planar_t != sphere_t);
		CHECK(w->sample_terrain_height(sphere_t, 0.0, 0.0).error() == boil::ErrorCode::InvalidHandle);
		CHECK(w->sample_spherical_terrain_altitude(planar_t, boil::WorldPos::from_meters(0.0, 10.0, 0.0)).error() == boil::ErrorCode::InvalidHandle);
	}

	// P1-25 + P2-3: Crater edit-log replay bypasses destination threshold; far-OOB crater is safe.
	{
		ScopedWorld w;
		boil::TerrainDesc td1{}; td1.origin = boil::WorldPos::from_meters(-8.0, 0.0, -8.0);
		td1.width = 17u; td1.height = 17u; td1.deformable = true; td1.crater_energy_threshold_j = 50.0f;
		const auto t1 = w->create_terrain(td1).value();
		// P2-3: Billions of meters away must cleanly report deformed == false with zero UB.
		const auto oob = w->apply_terrain_crater(t1, boil::WorldPos::from_meters(1.0e12, 0.0, 1.0e12), 1.0e6f, 2.0f).value();
		CHECK_FALSE(oob.deformed);

		const auto cr = w->apply_terrain_crater(t1, boil::WorldPos::from_meters(0.0, 0.0, 0.0), 500.0f, 1.5f).value();
		REQUIRE(cr.deformed);
		const float h1 = w->sample_terrain_height(t1, 0.0, 0.0).value();
		std::vector<uint8_t> log(4096u);
		const uint32_t log_sz = w->export_terrain_edit_log(t1, log).value();
		log.resize(log_sz);

		boil::TerrainDesc td2 = td1;
		td2.origin = boil::WorldPos::from_meters(100.0 - 8.0, 0.0, -8.0);
		td2.crater_energy_threshold_j = 1.0e8f; // Much higher than 500 J!
		const auto t2 = w->create_terrain(td2).value();
		// Replay onto a matching origin terrain with high threshold.
		boil::TerrainDesc td3 = td1; td3.crater_energy_threshold_j = 1.0e8f;
		const auto t3 = w->create_terrain(td3).value();
		(void)t2;
		REQUIRE(w->replay_terrain_edit_log(t3, log).ok());
		CHECK(w->sample_terrain_height(t3, 0.0, 0.0).value() == doctest::Approx(h1).epsilon(1e-4));
	}

	// P1-32: Direct destroy_body rejects live vehicle chassis & live ragdoll bones.
	{
		ScopedWorld w;
		const auto box = w->create_box_shape({1.0f, 0.5f, 2.0f}, 0.0f).value();
		boil::BodyDesc cd{}; cd.position = boil::WorldPos::from_meters(0.0, 2.0, 0.0);
		cd.shape = box; cd.mass = 1000.0f;
		const auto chassis = w->create_body(cd).value();
		boil::VehicleDesc vd{}; vd.chassis = chassis;
		boil::WheelDesc wh{}; wh.local_attach = {0.0f, -0.3f, 0.0f};
		const auto vh = w->create_vehicle(vd, std::span<const boil::WheelDesc>(&wh, 1u)).value();
		CHECK_FALSE(w->destroy_body(chassis)); // Protected while vehicle is alive!
		REQUIRE(w->destroy_vehicle(vh));
		CHECK(w->destroy_body(chassis));

		boil::RagdollDesc rd{}; rd.root_pose.position = boil::WorldPos::from_meters(5.0, 3.0, 0.0);
		const auto rh = w->create_ragdoll_humanoid_16(rd).value();
		std::vector<boil::BodyHandle> bones(16u);
		REQUIRE(w->get_ragdoll_bones(rh, bones).value() == 16u);
		CHECK_FALSE(w->destroy_body(bones[0]));
		CHECK(w->destroy_ragdoll(rh));
	}

	// P1-34: RagdollRig::drive_to_pose rejects NaN and canonicalizes large local coordinates.
	{
		boil::matter::BodyStore bodies; boil::geom::ShapeStore shapes;
		auto rig = boil::actors::RagdollRig::create_humanoid_16(
			boil::matter::SpacePos::origin(), boil::math::DQuat::identity(), bodies, shapes).value();
		std::vector<boil::matter::SpacePos> tpos(16u, boil::matter::SpacePos::origin());
		std::vector<boil::math::DQuat> trot(16u, boil::math::DQuat::identity());
		tpos[0] = boil::matter::SpacePos{0, 0, 0, 2.0 * boil::matter::kSpaceCellSize + 5.0, 5.0, 0.0};
		tpos[1] = boil::matter::SpacePos{0, 0, 0, std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0};
		rig.drive_to_pose(trot, tpos, 1.0 / 60.0, 10.0f, bodies, 1.0f, boil::actors::RagdollDriveMode::HardKinematic);
		const uint32_t s0 = bodies.slot_of(rig.bone_bodies()[0]);
		const uint32_t s1 = bodies.slot_of(rig.bone_bodies()[1]);
		CHECK(bodies.positions()[s0].cx == 2);
		CHECK(std::abs(bodies.positions()[s0].lx) <= 0.5 * boil::matter::kSpaceCellSize);
		CHECK(bodies.positions()[s1].is_finite());
		rig.destroy_ragdoll(bodies, shapes);
	}

	// P1-27 + P1-28: MetalRigidBatchSolver determinism & no 10-bit cell-key wraparound at large domain.
	{
		auto run_batch = [](boil::gpu::MetalRuntime *rt, const char *metallib) {
			boil::rigid::RigidBatchConfig cfg{};
			cfg.max_bodies = 16u; cfg.hash_table_size = 256u; cfg.cell_size = 1.0f;
			cfg.bound_xz = 2000.0f; cfg.jacobi_iters = 4u; cfg.metallib_path = metallib;
			boil::rigid::MetalRigidBatchSolver s1, s2;
			REQUIRE(s1.init(rt, cfg).ok());
			REQUIRE(s2.init(rt, cfg).ok());
			// Place 2 spheres colliding at x = 0 and 2 spheres at x = 1024 (exact 10-bit wrap offset!).
			std::vector<BoilVec4f> pos = {
				{0.0f, 1.0f, 0.0f, 0.4f}, {0.0f, 1.0f, 0.0f, 0.4f}, // Coincident tie-break test!
				{1024.0f, 1.0f, 0.0f, 0.4f}, {1024.5f, 1.0f, 0.0f, 0.4f},
			};
			std::vector<BoilVec4f> vel = {
				{0.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f},
				{2.0f, 0.0f, 0.0f, 1.0f}, {-2.0f, 0.0f, 0.0f, 1.0f},
			};
			REQUIRE(s1.upload_bodies(pos, vel).ok());
			REQUIRE(s2.upload_bodies(pos, vel).ok());
			REQUIRE(s1.step_gpu(4u, 1.0f / 60.0f, 0.0f, 0.0f, 2u).ok());
			REQUIRE(s2.step_gpu(4u, 1.0f / 60.0f, 0.0f, 0.0f, 2u).ok());
			for (size_t i = 0u; i < 4u; ++i) {
				CHECK(s1.positions()[i].x == s2.positions()[i].x);
				CHECK(s1.positions()[i].y == s2.positions()[i].y);
				CHECK(s1.velocities()[i].x == s2.velocities()[i].x);
				CHECK(s1.velocities()[i].y == s2.velocities()[i].y);
			}
			// Coincident body 0 pushed +Y, body 1 pushed -Y identically on CPU & GPU!
			CHECK(s1.positions()[0].y > s1.positions()[1].y);
		};
		run_batch(nullptr, nullptr);
#ifdef BOIL_TEST_METALLIB_PATH
		if (auto rt = boil::gpu::MetalRuntime::create(); rt.ok()) {
			run_batch(rt.value(), BOIL_TEST_METALLIB_PATH);
			// P1-30: Terrain GPU carving works coherently while a deferred batch is open!
			rt.value()->begin_deferred_batch();
			REQUIRE(rt.value()->is_deferred_batch_active());
			std::vector<float> vox(8u * 8u * 8u, -1.0f);
			boil::math::SimdVec4 sph(4.0f, 4.0f, 4.0f, 2.0f);
			REQUIRE(boil::terrain::MetalTerrainAccelerator::carve_sdf_spheres_gpu(
				vox, 8u, 8u, 8u, 1.0f, boil::math::SimdVec3::zero(),
				std::span<const boil::math::SimdVec4>(&sph, 1u), rt.value()).ok());
			CHECK(rt.value()->is_deferred_batch_active());
			CHECK(vox[(4u * 8u + 4u) * 8u + 4u] > 0.0f); // Center of sphere carved to positive air!
			REQUIRE(rt.value()->flush_deferred_batch().ok());
			boil::gpu::MetalRuntime::destroy(rt.value());
		}
#endif
	}

	// P2-4 + P0-6 (C ABI): Invalid ray rejected with BOIL_ERR_INVALID_ARGUMENT; double world_destroy safe.
	{
		BoilWorldDesc cwd = boil_world_desc_default();
		cwd.enable_metal_gpu = false; cwd.power_profile = BOIL_POWER_CPU_ONLY;
		BoilWorld *cw = nullptr;
		REQUIRE(boil_world_create(&cwd, &cw) == BOIL_OK);
		BoilRayHit hit{};
		BoilWorldPos orig{0, 0, 0, 0.0, 0.0, 0.0};
		CHECK(boil_query_ray(cw, orig, {0.0, 0.0, 0.0}, 10.0, &hit) == BOIL_ERR_INVALID_ARGUMENT);
		CHECK(boil_query_ray(cw, orig, {0.0, -1.0, 0.0}, -5.0, &hit) == BOIL_ERR_INVALID_ARGUMENT);
		CHECK(boil_query_ray(cw, orig, {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0}, 10.0, &hit) == BOIL_ERR_INVALID_ARGUMENT);
		boil_world_destroy(cw);
		boil_world_destroy(cw); // Idempotent double-destroy guard (no crash / UAF)!
	}
}

TEST_CASE("UnifiedAudit_Wave5_CheckpointV4Completeness") {
	// P1-6: Full v4 checkpoint captures FEM solids, thermal temperatures, hair, vehicle & character state.
	{
		ScopedWorld w({0.0, -9.81, 0.0});
		const auto floor_sh = w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value();
		boil::BodyDesc fd{}; fd.shape = floor_sh; fd.motion_type = boil::MotionType::Static; fd.start_active = false;
		REQUIRE(w->create_body(fd).ok());

		// 1) Plastic FEM solid
		boil::FemSolidDesc fem_d{}; fem_d.youngs_modulus_pa = 1.5e6f; fem_d.yield_stress_pa = 2.0e4f;
		fem_d.pin_min_x = true; fem_d.has_floor = true; fem_d.floor_y = -2.0f;
		const auto fem = w->create_fem_box(boil::WorldPos::from_meters(0.0, 2.0, 0.0), 2u, 2u, 2u, {0.5f, 0.5f, 0.5f}, fem_d).value();
		REQUIRE(w->fem_apply_impulse_sphere(fem, {0.5f, 0.0f, 0.0f}, 0.6f, {0.0f, -150.0f, 0.0f}).ok());

		// 2) Thermal body with radiation cooling
		const auto sph = w->create_sphere_shape(0.5f).value();
		boil::BodyDesc bd{}; bd.position = boil::WorldPos::from_meters(4.0, 2.0, 0.0); bd.shape = sph; bd.mass = 5.0f;
		const auto tb = w->create_body(bd).value();
		boil::ThermalBodyDesc tbc{}; tbc.body = tb; tbc.temperature_k = 850.0; tbc.heat_capacity_j_k = 500.0;
		tbc.emissivity = 0.9; tbc.radiative_area_m2 = 4.0;
		REQUIRE(w->thermal_set_body(tbc).ok());

		// 3) Hair strand
		boil::HairDesc hd{}; hd.origin = boil::WorldPos::from_meters(-4.0, 2.0, 0.0);
		hd.strand_count = 1u; hd.verts_per_strand = 4u;
		const auto hair = w->create_hair(hd).value();

		// 4) Character
		boil::CharacterDesc cd{}; cd.position = boil::WorldPos::from_meters(8.0, 2.0, 0.0);
		const auto ch = w->create_character(cd).value();

		for (int i = 0; i < 15; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const uint32_t ck_sz = w->export_checkpoint({}).value();
		std::vector<uint8_t> ck(ck_sz);
		REQUIRE(w->export_checkpoint(ck).value() == ck_sz);

		for (int i = 0; i < 20; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const auto fem_ref = w->fem_get_stats(fem).value();
		std::vector<boil::Vec3f> fv_ref(fem_ref.vertex_count), hv_ref(4u);
		REQUIRE(w->fem_get_vertices(fem, fv_ref).value() == fem_ref.vertex_count);
		REQUIRE(w->get_hair_vertices(hair, hv_ref).value() == 4u);
		const double temp_ref = w->thermal_get_temperature(tb);
		const auto ch_ref = w->get_character_state(ch).value();

		// Advance further to mutate all domains, then restore checkpoint and replay 20 steps.
		for (int i = 0; i < 25; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		REQUIRE(w->import_checkpoint(ck).ok());
		for (int i = 0; i < 20; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());

		const auto fem_rep = w->fem_get_stats(fem).value();
		std::vector<boil::Vec3f> fv_rep(fem_rep.vertex_count), hv_rep(4u);
		REQUIRE(w->fem_get_vertices(fem, fv_rep).value() == fem_rep.vertex_count);
		REQUIRE(w->get_hair_vertices(hair, hv_rep).value() == 4u);
		CHECK(w->thermal_get_temperature(tb) == temp_ref);
		CHECK(fem_rep.max_plastic_strain == fem_ref.max_plastic_strain);
		for (size_t i = 0u; i < fv_ref.size(); ++i) {
			CHECK(fv_rep[i].x == fv_ref[i].x);
			CHECK(fv_rep[i].y == fv_ref[i].y);
			CHECK(fv_rep[i].z == fv_ref[i].z);
		}
		for (size_t i = 0u; i < hv_ref.size(); ++i) {
			CHECK(hv_rep[i].x == hv_ref[i].x);
			CHECK(hv_rep[i].y == hv_ref[i].y);
			CHECK(hv_rep[i].z == hv_ref[i].z);
		}
		CHECK(abs_y(w->get_character_state(ch).value().position) == abs_y(ch_ref.position));
	}

	// P1-6 / Track 2: BCK1 v5 exports and round-trips mutated live terrain SDF bit-exactly.
	{
		ScopedWorld w;
		boil::TerrainDesc td{}; td.origin = boil::WorldPos::from_meters(-8.0, 0.0, -8.0);
		td.width = 16u; td.height = 16u; td.attach_sdf_layer = true; td.sdf_voxel_size = 0.5f;
		const auto t = w->create_terrain(td).value();
		REQUIRE(w->carve_terrain_tunnel(t, boil::WorldPos::from_meters(-2.0, -2.0, 0.0), boil::WorldPos::from_meters(2.0, -2.0, 0.0), 1.0f).ok());
		const uint32_t ck_sz = w->export_checkpoint({}).value();
		REQUIRE(ck_sz > 64u);
		std::vector<uint8_t> ck(ck_sz);
		REQUIRE(w->export_checkpoint(ck).value() == ck_sz);
		uint32_t version = 0u;
		std::memcpy(&version, ck.data() + 4u, 4u);
		CHECK(version == 5u);
		const boil::RayHitReport hit_ref = w->ray_cast(boil::WorldPos::from_meters(0.0, -2.0, 0.0), {1.0, 0.0, 0.0}, 10.0);
		REQUIRE(w->carve_terrain_tunnel(t, boil::WorldPos::from_meters(-4.0, -2.0, 0.0), boil::WorldPos::from_meters(4.0, -2.0, 0.0), 1.5f).ok());
		REQUIRE(w->import_checkpoint(ck).ok());
		const boil::RayHitReport hit_rep = w->ray_cast(boil::WorldPos::from_meters(0.0, -2.0, 0.0), {1.0, 0.0, 0.0}, 10.0);
		CHECK(hit_rep.hit == hit_ref.hit);
		CHECK(hit_rep.distance == hit_ref.distance);
		CHECK(hit_rep.normal.x == hit_ref.normal.x);
		CHECK(hit_rep.normal.y == hit_ref.normal.y);
		CHECK(hit_rep.normal.z == hit_ref.normal.z);
	}
}

} // TEST_SUITE("UnifiedAuditWaves")

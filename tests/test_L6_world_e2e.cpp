// Boil Physics Engine — Layer 6/7 End-to-End Public API Proof Suite
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include <boil/boil.hpp>

#include <cmath>
#include <vector>

namespace {

[[nodiscard]] double world_distance(const boil::WorldPos &a, const boil::WorldPos &b) noexcept {
	constexpr double kCell = 4096.0;
	const double dx = static_cast<double>(a.cell_x - b.cell_x) * kCell + (a.local_x - b.local_x);
	const double dy = static_cast<double>(a.cell_y - b.cell_y) * kCell + (a.local_y - b.local_y);
	const double dz = static_cast<double>(a.cell_z - b.cell_z) * kCell + (a.local_z - b.local_z);
	return std::sqrt(dx * dx + dy * dy + dz * dz);
}

[[nodiscard]] boil::WorldDesc make_default_desc() noexcept {
	boil::WorldDesc desc{};
	desc.enable_metal_gpu = false;
	desc.power_profile = boil::PowerProfile::CpuOnly;
	desc.worker_threads = 4u;
	return desc;
}

} // namespace

TEST_SUITE("L6_WorldE2E") {

	TEST_CASE("BoxStackSettlesAndSleeps") {
		auto world_res = boil::World::create(make_default_desc());
		REQUIRE(world_res.ok());
		boil::World *w = world_res.value();

		auto floor_shape = w->create_box_shape(boil::Vec3f{20.0f, 0.5f, 20.0f}, 0.0f);
		auto box_shape = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.01f);
		REQUIRE(floor_shape.ok());
		REQUIRE(box_shape.ok());

		boil::BodyDesc floor_desc{};
		floor_desc.shape = floor_shape.value();
		floor_desc.motion_type = boil::MotionType::Static;
		floor_desc.position = boil::WorldPos::from_meters(0.0, -0.5, 0.0);
		floor_desc.start_active = false;
		REQUIRE(w->create_body(floor_desc).ok());

		boil::BodyHandle boxes[3]{};
		for (int i = 0; i < 3; ++i) {
			boil::BodyDesc bd{};
			bd.shape = box_shape.value();
			bd.motion_type = boil::MotionType::Dynamic;
			bd.position = boil::WorldPos::from_meters(0.0, 0.55 + static_cast<double>(i) * 1.15, 0.0);
			bd.linear_damping = 0.05f;
			bd.angular_damping = 0.05f;
			auto b = w->create_body(bd);
			REQUIRE(b.ok());
			boxes[i] = b.value();
		}

		for (int i = 0; i < 180; ++i) {
			REQUIRE(w->step(1.0 / 60.0).ok());
		}

		const auto p0 = w->get_body_pose(boxes[0]).value().position;
		const auto p1 = w->get_body_pose(boxes[1]).value().position;
		const auto p2 = w->get_body_pose(boxes[2]).value().position;

		CHECK(p0.local_y > 0.35);
		CHECK(p0.local_y < 0.70);
		CHECK(p1.local_y > 1.30);
		CHECK(p1.local_y < 1.75);
		CHECK(p2.local_y > 2.25);
		CHECK(p2.local_y < 2.80);
		CHECK(std::abs(p2.local_x) < 0.25);
		CHECK(std::abs(p2.local_z) < 0.25);
		CHECK(w->step_count() == 180u);

		// Allow full 0.5 s quiet sleep window after final micro-settle (~step 196).
		for (int i = 0; i < 60; ++i) {
			REQUIRE(w->step(1.0 / 60.0).ok());
		}
		CHECK(w->active_body_count() == 0u);
		CHECK(w->step_count() == 240u);

		boil::World::destroy(w);
	}

	TEST_CASE("InterstellarShipJointStabilityAt1e15m") {
		boil::WorldDesc desc = make_default_desc();
		desc.uniform_gravity = boil::Vec3d::zero();
		auto world_res = boil::World::create(desc);
		REQUIRE(world_res.ok());
		boil::World *w = world_res.value();

		auto sphere = w->create_sphere_shape(0.5f);
		REQUIRE(sphere.ok());

		constexpr int64_t kCellX = 244140625000LL; // 1.0e15 m
		boil::BodyDesc a_desc{};
		a_desc.shape = sphere.value();
		a_desc.mass = 100.0f;
		a_desc.linear_damping = 0.0f;
		a_desc.angular_damping = 0.0f;
		a_desc.position = boil::WorldPos::from_cell_local(kCellX, 0, 0, -1.0, 0.0, 0.0);
		a_desc.linear_velocity = boil::Vec3d{30000.0, 0.0, 0.0};

		boil::BodyDesc b_desc = a_desc;
		b_desc.position = boil::WorldPos::from_cell_local(kCellX, 0, 0, 1.0, 0.0, 0.0);

		auto ba = w->create_body(a_desc);
		auto bb = w->create_body(b_desc);
		REQUIRE(ba.ok());
		REQUIRE(bb.ok());

		boil::JointDesc jd{};
		jd.kind = boil::JointKind::Distance;
		jd.body_a = ba.value();
		jd.body_b = bb.value();
		jd.min_limit = 2.0f;
		jd.max_limit = 2.0f;
		REQUIRE(w->create_joint(jd).ok());

		const boil::WorldPos start_mid = boil::WorldPos::from_cell_local(kCellX, 0, 0, 0.0, 0.0, 0.0);
		for (int i = 0; i < 60; ++i) {
			REQUIRE(w->step(1.0 / 60.0).ok());
		}

		const auto pa = w->get_body_pose(ba.value()).value().position;
		const auto pb = w->get_body_pose(bb.value()).value().position;
		const double sep = world_distance(pa, pb);
		const double dist_a = world_distance(pa, start_mid);
		const double dist_b = world_distance(pb, start_mid);

		CHECK(sep == doctest::Approx(2.0).epsilon(1.0e-3));
		CHECK(0.5 * (dist_a + dist_b) == doctest::Approx(30000.0).epsilon(1.0e-3));

		// Also verify invalid handle error reporting.
		CHECK(!w->get_body_pose(boil::BodyHandle::invalid()).ok());
		boil::World::destroy(w);
	}

	TEST_CASE("HighSpeedAsteroidCraterAndOneSpatialTruth") {
		auto world_res = boil::World::create(make_default_desc());
		REQUIRE(world_res.ok());
		boil::World *w = world_res.value();

		boil::TerrainDesc td{};
		td.origin = boil::WorldPos::from_meters(-32.0, 0.0, -32.0);
		td.width = 65u;
		td.height = 65u;
		td.cell_scale = boil::Vec3f{1.0f, 1.0f, 1.0f};
		td.deformable = true;
		td.crater_energy_threshold_j = 50.0f;
		auto th_res = w->create_terrain(td);
		REQUIRE(th_res.ok());
		const boil::TerrainHandle terrain = th_res.value();

		const uint64_t rev_before = w->terrain_revision(terrain);
		const auto pre_ray = w->ray_cast(
			boil::WorldPos::from_meters(0.0, 20.0, 0.0),
			boil::Vec3d{0.0, -1.0, 0.0},
			40.0);
		REQUIRE(pre_ray.hit);
		CHECK(pre_ray.point.local_y == doctest::Approx(0.0).epsilon(0.05));

		auto asteroid_shape = w->create_sphere_shape(1.0f);
		REQUIRE(asteroid_shape.ok());
		boil::BodyDesc ast{};
		ast.shape = asteroid_shape.value();
		ast.motion_type = boil::MotionType::Dynamic;
		ast.motion_quality = boil::MotionQuality::LinearCast;
		ast.mass = 2000.0f;
		ast.position = boil::WorldPos::from_meters(0.0, 3.0, 0.0);
		ast.linear_velocity = boil::Vec3d{0.0, -250.0, 0.0};
		auto ast_res = w->create_body(ast);
		REQUIRE(ast_res.ok());

		for (int i = 0; i < 3; ++i) {
			REQUIRE(w->step(1.0 / 60.0).ok());
		}

		CHECK(w->terrain_revision(terrain) > rev_before);

		boil::QueryFilterDesc qf{};
		qf.ignore_body = ast_res.value();
		qf.include_dynamic = false;
		const auto post_ray = w->ray_cast(
			boil::WorldPos::from_meters(0.0, 20.0, 0.0),
			boil::Vec3d{0.0, -1.0, 0.0},
			40.0,
			qf);
		REQUIRE(post_ray.hit);
		CHECK(post_ray.point.local_y < -0.1);

		boil::World::destroy(w);
	}

	TEST_CASE("UnifiedOceanAtmosphereOrbitClothAndCharacters") {
		boil::WorldDesc desc = make_default_desc();
		desc.uniform_gravity = boil::Vec3d::zero();
		auto world_res = boil::World::create(desc);
		REQUIRE(world_res.ok());
		boil::World *w = world_res.value();

		// Planetary gravity source centered at (0, -R_earth, 0) so y=0 is Earth's surface.
		constexpr double kR = boil::units::kEarthRadiusMeters;
		constexpr double kMu = boil::units::kGravitationalConstant * boil::units::kEarthMassKg;
		boil::GravitySourceDesc earth{};
		earth.center = boil::WorldPos::from_meters(0.0, -kR, 0.0);
		earth.mu_gm = kMu;
		earth.surface_radius = kR;
		REQUIRE(w->add_gravity_source(earth).ok());

		// Spherical atmosphere: 1.225 kg/m^3 at sea level, exact 0.0 density at 200 km orbit.
		boil::AtmosphereDesc atmo{};
		atmo.spherical = true;
		atmo.planet_center = earth.center;
		atmo.planet_radius = kR;
		atmo.vacuum_cutoff_altitude = 120000.0;
		REQUIRE(w->set_atmosphere(atmo).ok());

		const auto air_ground = w->sample_air(boil::WorldPos::from_meters(0.0, 0.0, 0.0));
		const auto air_orbit = w->sample_air(boil::WorldPos::from_meters(0.0, 200000.0, 0.0));
		CHECK(air_ground.density == doctest::Approx(boil::units::kSeaLevelAirDensity).epsilon(0.02));
		CHECK(air_orbit.density == 0.0f);

		// Water volume centered at origin with surface at y = 0.0 and density 1000 kg/m^3.
		boil::WaterDesc wd{};
		wd.origin = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
		wd.dim_x = 32u;
		wd.dim_y = 8u;
		wd.dim_z = 32u;
		wd.cell_size = 1.0f;
		wd.surface_y = 0.0f;
		wd.rest_depth = 8.0f;
		wd.density = 1000.0f;
		wd.enable_3d_gpu = false;
		auto water_res = w->create_water_volume(wd);
		REQUIRE(water_res.ok());

		// Half-dense 1 m cube should float at equilibrium near y = 0.0 (half submerged).
		auto cube = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.0f);
		REQUIRE(cube.ok());
		boil::BodyDesc boat_desc{};
		boat_desc.shape = cube.value();
		boat_desc.mass = 500.0f; // volume 1 m^3 -> 50% submerged at y = 0.0
		boat_desc.position = boil::WorldPos::from_meters(0.0, -0.35, 0.0);
		boat_desc.linear_damping = 0.2f;
		auto boat = w->create_body(boat_desc);
		REQUIRE(boat.ok());

		// Satellite at 200 km orbit with circular orbital velocity.
		const double r_orbit = kR + 200000.0;
		const double v_orbit = std::sqrt(kMu / r_orbit);
		auto sat_shape = w->create_sphere_shape(1.0f);
		REQUIRE(sat_shape.ok());
		boil::BodyDesc sat_desc{};
		sat_desc.shape = sat_shape.value();
		sat_desc.mass = 100.0f;
		sat_desc.linear_damping = 0.0f;
		sat_desc.angular_damping = 0.0f;
		sat_desc.position = boil::WorldPos::from_meters(0.0, 200000.0, 0.0);
		sat_desc.linear_velocity = boil::Vec3d{v_orbit, 0.0, 0.0};
		auto sat = w->create_body(sat_desc);
		REQUIRE(sat.ok());

		// Ground slab offset away from water for 16 parallel characters.
		auto ground_shape = w->create_box_shape(boil::Vec3f{40.0f, 0.5f, 40.0f}, 0.0f);
		REQUIRE(ground_shape.ok());
		boil::BodyDesc ground_desc{};
		ground_desc.shape = ground_shape.value();
		ground_desc.motion_type = boil::MotionType::Static;
		ground_desc.position = boil::WorldPos::from_meters(100.0, -0.5, 0.0);
		ground_desc.start_active = false;
		REQUIRE(w->create_body(ground_desc).ok());

		std::vector<boil::CharacterHandle> chars;
		chars.reserve(16u);
		for (int i = 0; i < 16; ++i) {
			boil::CharacterDesc cd{};
			cd.position = boil::WorldPos::from_meters(85.0 + static_cast<double>(i) * 2.0, 1.0, 0.0);
			auto ch = w->create_character(cd);
			REQUIRE(ch.ok());
			REQUIRE(w->set_character_desired_velocity(ch.value(), boil::Vec3d{0.0, 0.0, 2.0}).ok());
			chars.push_back(ch.value());
		}

		// Cloth grid hanging in gravity (pin top corners).
		auto cloth = w->create_cloth_grid(boil::WorldPos::from_meters(40.0, 5.0, 0.0), 8u, 8u, 0.25f, 4.0f, true);
		REQUIRE(cloth.ok());
		CHECK(w->soft_body_vertex_count(cloth.value()).value() == 64u);

		for (int i = 0; i < 180; ++i) {
			REQUIRE(w->step(1.0 / 60.0).ok());
		}

		// Buoyancy equilibrium: cube rises toward waterline y ~ 0.0.
		const auto boat_pos = w->get_body_pose(boat.value()).value().position;
		CHECK(boat_pos.local_y > -0.25);
		CHECK(boat_pos.local_y < 0.25);

		// Satellite stays at 200 km circular orbit without atmospheric drag decay.
		const auto sat_pos = w->get_body_pose(sat.value()).value().position;
		const double sat_r = world_distance(sat_pos, earth.center);
		CHECK(sat_r == doctest::Approx(r_orbit).epsilon(1.0e-3));
		const auto sat_vel = w->get_body_linear_velocity(sat.value()).value();
		const double sat_spd = std::sqrt(sat_vel.x * sat_vel.x + sat_vel.y * sat_vel.y + sat_vel.z * sat_vel.z);
		CHECK(sat_spd == doctest::Approx(v_orbit).epsilon(1.0e-3));

		// All 16 characters advanced ~6.0 m along +Z cleanly across the slab.
		for (const auto ch : chars) {
			const auto cp = w->get_character_position(ch).value();
			CHECK(cp.local_z > 5.0);
			CHECK(cp.local_z < 7.0);
		}

		const auto tel = w->telemetry();
		CHECK(tel.step_time_us >= 0.0);

		boil::World::destroy(w);
	}

} // TEST_SUITE("L6_WorldE2E")

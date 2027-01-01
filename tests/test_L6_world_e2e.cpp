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

	TEST_CASE("SoftBodyRigidBodyDrapeNoPenetration") {
		boil::WorldDesc wd{};
		wd.uniform_gravity = boil::Vec3d{0.0, -9.80665, 0.0};
		wd.enable_metal_gpu = false;
		auto wr = boil::World::create(wd);
		REQUIRE(wr.ok());
		boil::World *w = wr.value();

		// Static 2x2x2 m rigid box centered at (0, 2, 0) -> top at y = 3.0 m.
		auto box_sh = w->create_box_shape(boil::Vec3f{1.0f, 1.0f, 1.0f}, 0.02f);
		REQUIRE(box_sh.ok());
		boil::BodyDesc bd{};
		bd.shape = box_sh.value();
		bd.position = boil::WorldPos::from_meters(0.0, 2.0, 0.0);
		bd.motion_type = boil::MotionType::Static;
		REQUIRE(w->create_body(bd).ok());

		// Flexible 9x9 cloth (4 m x 4 m) dropped centered right above the rigid box.
		auto sb = w->create_cloth_grid(boil::WorldPos::from_meters(-2.0, 3.6, -2.0), 9u, 9u, 0.5f, 4.0f, false, true);
		REQUIRE(sb.ok());
		REQUIRE(w->set_soft_body_floor(sb.value(), true, -3.6f).ok());
		REQUIRE(w->set_soft_body_params(sb.value(), 0.25f, 0.0f, 0.5f, 0.25f, 4u, 6u).ok());

		for (int f = 0; f < 180; ++f) REQUIRE(w->step(1.0 / 60.0).ok());

		std::vector<boil::Vec3f> verts(81u);
		const uint32_t nv = w->get_soft_body_vertices(sb.value(), verts).value();
		REQUIRE(nv == 81u);
		const float center_wy = 3.6f + verts[4u * 9u + 4u].y;
		float min_corner_wy = 999.0f;
		uint32_t penetrated = 0u;
		for (uint32_t i = 0u; i < nv; ++i) {
			const float wx = -2.0f + verts[i].x, wy = 3.6f + verts[i].y, wz = -2.0f + verts[i].z;
			REQUIRE(std::isfinite(wx)); REQUIRE(std::isfinite(wy)); REQUIRE(std::isfinite(wz));
			if (i == 0u || i == 8u || i == 72u || i == 80u) min_corner_wy = std::min(min_corner_wy, wy);
			if (std::abs(wx) < 0.92f && std::abs(wz) < 0.92f && wy > 1.08f && wy < 2.94f) ++penetrated;
		}
		std::printf("[Boil L6_SoftRigid] BoxDrape | center_y=%.3f m (top=3.00) | corner_y=%.3f m | penetrated=%u\n",
			center_wy, min_corner_wy, penetrated);
		CHECK(center_wy >= 2.98f);
		CHECK(min_corner_wy < 2.4f);
		CHECK(penetrated == 0u);
		boil::World::destroy(w);
	}

	TEST_CASE("ParachuteCluster5000kgUnilateralTethersBillowBrakeAndDrape") {
		boil::WorldDesc wd{};
		wd.uniform_gravity = boil::Vec3d{0.0, -9.80665, 0.0};
		wd.enable_metal_gpu = false;
		auto wr = boil::World::create(wd);
		REQUIRE(wr.ok());
		boil::World *w = wr.value();

		auto plane_sh = w->create_plane_shape(boil::Vec3f{0.0f, 1.0f, 0.0f}, 0.0f);
		REQUIRE(plane_sh.ok());
		boil::BodyDesc gbd{};
		gbd.shape = plane_sh.value();
		gbd.motion_type = boil::MotionType::Static;
		REQUIRE(w->create_body(gbd).ok());

		boil::AtmosphereDesc atmo{};
		atmo.sea_level_density = 1.225;
		atmo.ambient_wind = boil::Vec3f{2.5f, 0.0f, 0.4f};
		REQUIRE(w->set_atmosphere(atmo).ok());

		// 5,000 kg lander hull at y = 42.0 m with initial deployment descent speed vy = -6.0 m/s.
		auto hull_sh = w->create_box_shape(boil::Vec3f{1.5f, 1.8f, 1.5f}, 0.04f);
		REQUIRE(hull_sh.ok());
		boil::BodyDesc cbd{};
		cbd.shape = hull_sh.value();
		cbd.position = boil::WorldPos::from_meters(0.0, 42.0, 0.0);
		cbd.linear_velocity = boil::Vec3d{0.0, -6.0, 0.0};
		cbd.mass = 5000.0f;
		cbd.inertia_diag = boil::Vec3f{8000.0f, 8000.0f, 8000.0f};
		cbd.linear_damping = 0.02f;
		cbd.angular_damping = 0.2f;
		const boil::BodyHandle craft = w->create_body(cbd).value();

		// 3 massive 11x11 (14.0 m x 14.0 m) flexible parachutes in a non-overlapping Apollo triangle,
		// positioned so ALL 36 symmetric unilateral shroud lines start with ZERO initial overstretch (strain == 0)!
		constexpr uint32_t kN = 11u;
		constexpr float kSp = 1.40f;
		constexpr float kHalf = 0.5f * static_cast<float>(kN - 1u) * kSp;
		constexpr float kConeH = 18.2f;
		const boil::Vec3f centers[3] = {{-8.0f, 50.5f, 2.8f}, {0.0f, 50.8f, -11.3f}, {8.0f, 50.5f, 2.8f}};
		const boil::Vec3f anchors[3] = {{-1.5f, 1.8f, 0.5f}, {0.0f, 1.8f, -1.2f}, {1.5f, 1.8f, 0.5f}};
		const uint32_t skirt_verts[12] = {0u, 3u, 7u, 10u, 33u, 43u, 77u, 87u, 110u, 113u, 117u, 120u};

		boil::SoftBodyHandle sbs[3]{};
		float max_init_strain = 0.0f;
		for (int c = 0; c < 3; ++c) {
			const boil::Vec3f orig{centers[c].x - kHalf, centers[c].y, centers[c].z - kHalf};
			sbs[c] = w->create_cloth_grid(boil::WorldPos::from_meters(orig.x, orig.y, orig.z), kN, kN, kSp, 48.0f, false, true).value();
			REQUIRE(w->set_soft_body_floor(sbs[c], true, -orig.y).ok());
			REQUIRE(w->set_soft_body_params(sbs[c], 0.25f, 0.0f, 2.2f, 0.12f, 6u, 10u).ok());
			REQUIRE(w->set_soft_body_velocity(sbs[c], boil::Vec3f{0.0f, -6.0f, 0.0f}).ok());
			for (const uint32_t vi : skirt_verts) {
				const float rx = (static_cast<float>(vi % kN) * kSp) - kHalf;
				const float rz = (static_cast<float>(vi / kN) * kSp) - kHalf;
				const float rest_l = std::sqrt(rx * rx + kConeH * kConeH + rz * rz);
				const float vx = orig.x + static_cast<float>(vi % kN) * kSp;
				const float vz = orig.z + static_cast<float>(vi / kN) * kSp;
				const float dx = vx - anchors[c].x, dy = orig.y - (42.0f + anchors[c].y), dz = vz - anchors[c].z;
				const float init_d = std::sqrt(dx * dx + dy * dy + dz * dz);
				max_init_strain = std::max(max_init_strain, init_d - rest_l);
				REQUIRE(w->tether_soft_body_vertex(sbs[c], vi, craft, anchors[c], rest_l, 1.0e-6f, true).ok());
			}
		}
		REQUIRE(max_init_strain <= 1.0e-4f);

		double vy_at_2s = 0.0, dome_rise_at_2s = 0.0, max_desc_spd = 0.0, span_x_at_2s = 0.0, outer_sep_at_2s = 0.0;
		std::vector<boil::Vec3f> vb(kN * kN);
		for (int f = 1; f <= 540; ++f) {
			REQUIRE(w->step(1.0 / 60.0).ok());
			const auto vel = w->get_body_linear_velocity(craft).value();
			if (-vel.y > max_desc_spd) max_desc_spd = -vel.y;
			if (f == 120) {
				vy_at_2s = vel.y;
				float min_x = 1e9f, max_x = -1e9f, cx_mean[3]{};
				double rise_sum = 0.0;
				for (int c = 0; c < 3; ++c) {
					const float ox = centers[c].x - kHalf, oy = centers[c].y;
					REQUIRE(w->get_soft_body_vertices(sbs[c], vb).ok());
					const float cy = oy + vb[5u * kN + 5u].y;
					const float sy = oy + 0.25f * (vb[0].y + vb[10].y + vb[110].y + vb[120].y);
					rise_sum += static_cast<double>(cy - sy);
					double sx_sum = 0.0;
					for (const auto &v : vb) {
						const float wx = ox + v.x;
						min_x = std::min(min_x, wx); max_x = std::max(max_x, wx); sx_sum += static_cast<double>(wx);
					}
					cx_mean[c] = static_cast<float>(sx_sum / static_cast<double>(vb.size()));
				}
				dome_rise_at_2s = rise_sum / 3.0;
				span_x_at_2s = static_cast<double>(max_x - min_x);
				outer_sep_at_2s = static_cast<double>(cx_mean[2] - cx_mean[0]);
			}
		}

		const auto end_p = w->get_body_pose(craft).value().position;
		const auto end_v = w->get_body_linear_velocity(craft).value();
		double mean_canopy_y = 0.0;
		float min_canopy_y = 1e9f;
		uint32_t hull_pen = 0u;
		for (int c = 0; c < 3; ++c) {
			const float ox = centers[c].x - kHalf, oy = centers[c].y, oz = centers[c].z - kHalf;
			REQUIRE(w->get_soft_body_vertices(sbs[c], vb).ok());
			for (const auto &v : vb) {
				const float wx = ox + v.x, wy = oy + v.y, wz = oz + v.z;
				mean_canopy_y += static_cast<double>(wy);
				min_canopy_y = std::min(min_canopy_y, wy);
				if (std::abs(wx - end_p.local_x) < 1.35 && std::abs(wz - end_p.local_z) < 1.35 &&
				    wy > end_p.local_y - 1.65 && wy < end_p.local_y + 1.65) ++hull_pen;
			}
		}
		mean_canopy_y /= static_cast<double>(3u * kN * kN);
		std::printf("[Boil L6_Parachute] 5000kg Cluster | vy@2s=%.2f m/s (max_spd=%.2f, freefall=-25.6) | dome_rise=%.2f m | span=%.2f m (outer_sep=%.2f m) | end_y=%.2f m (vy=%.2f) | canopy_mean_y=%.2f m min_y=%.3f | hull_pen=%u\n",
			vy_at_2s, max_desc_spd, dome_rise_at_2s, span_x_at_2s, outer_sep_at_2s, end_p.local_y, end_v.y, mean_canopy_y, min_canopy_y, hull_pen);

		CHECK(vy_at_2s > -15.5);       // Strong aerodynamic braking vs -25.6 m/s free-fall!
		CHECK(max_desc_spd < 17.5);
		CHECK(-vy_at_2s < max_desc_spd); // Actively decelerating mid-air once domes inflate!
		CHECK(dome_rise_at_2s > 1.5);  // Real 3D billowing dome inflation!
		CHECK(span_x_at_2s > 18.0);    // 3 inflated colliding domes stay wide in a true Apollo cluster!
		CHECK(outer_sep_at_2s > 5.0);  // Outer canopies stay separated by soft-vs-soft collision!
		CHECK(end_p.local_y > 1.4);
		CHECK(end_p.local_y < 3.0);
		CHECK(min_canopy_y >= -1.0e-4f);
		CHECK(mean_canopy_y < 14.0);   // Unilateral slack risers let canopies collapse & drape softly!
		CHECK(hull_pen == 0u);         // Zero canopy penetration inside the 5,000 kg craft hull!
		boil::World::destroy(w);
	}

	TEST_CASE("SoftRigidContactPassivityTorqueWakeAndDisabledCompound") {
		boil::WorldDesc wd{};
		wd.uniform_gravity = boil::Vec3d::zero();
		wd.enable_metal_gpu = false;
		auto wr = boil::World::create(wd);
		REQUIRE(wr.ok());
		boil::World *w = wr.value();

		// 1) Multi-vertex impact on sleeping equal-mass dynamic box: strict KE passivity, wakes body, and induces torque off-center!
		auto box_sh = w->create_box_shape(boil::Vec3f{1.0f, 0.5f, 1.0f}, 0.15f);
		REQUIRE(box_sh.ok());
		boil::BodyDesc bd{};
		bd.shape = box_sh.value();
		bd.position = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
		bd.mass = 4.0f;
		bd.inertia_diag = boil::Vec3f{2.0f, 2.0f, 2.0f};
		bd.linear_damping = 0.0f;
		bd.angular_damping = 0.0f;
		bd.start_active = false;
		const boil::BodyHandle box = w->create_body(bd).value();

		// 2x2 cloth (4 vertices x 1 kg = 4 kg total) striking off-center (+X edge of box) at vy = -2.0 m/s.
		auto sb = w->create_cloth_grid(boil::WorldPos::from_meters(0.4, 0.56, -0.2), 2u, 2u, 0.4f, 4.0f, false, true).value();
		REQUIRE(w->set_soft_body_params(sb, 1.0f, 0.0f, 0.0f, 0.0f, 1u, 1u).ok());
		REQUIRE(w->set_soft_body_velocity(sb, boil::Vec3f{0.0f, -2.0f, 0.0f}).ok());
		const double ke_before = 0.5 * 4.0 * 4.0; // 8.0 J

		for (int i = 0; i < 6; ++i) REQUIRE(w->step(1.0 / 60.0).ok());

		const auto bv = w->get_body_linear_velocity(box).value();
		const auto bw = w->get_body_angular_velocity(box).value();
		const double ke_body = 0.5 * 4.0 * (bv.x * bv.x + bv.y * bv.y + bv.z * bv.z) +
			0.5 * 2.0 * (bw.x * bw.x + bw.y * bw.y + bw.z * bw.z);
		CHECK(bv.y < -0.2);              // Sleeping dynamic body woke and gained downward momentum!
		CHECK(std::abs(bw.z) > 0.05);    // Off-center impact transferred real angular torque!
		CHECK(ke_body <= ke_before);     // Rigid body never gains more KE than initial cloth KE!

		// 2) Exact L2 rounded box outer boundary (half_extent = 0.5, NOT 0.5 + 0.15) + disabled compound child skipped!
		auto sub_a = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.2f).value();
		boil::CompoundChildDesc children[2] = {
			{sub_a, boil::Vec3f{-2.0f, 0.0f, 0.0f}, boil::Quatf::identity(), boil::Vec3f{1.0f, 1.0f, 1.0f}},
			{sub_a, boil::Vec3f{2.0f, 0.0f, 0.0f}, boil::Quatf::identity(), boil::Vec3f{1.0f, 1.0f, 1.0f}},
		};
		auto comp_sh = w->create_compound_shape(children).value();
		REQUIRE(w->set_compound_child_enabled(comp_sh, 0u, false).ok()); // Disable left child!
		boil::BodyDesc cbd{};
		cbd.shape = comp_sh;
		cbd.position = boil::WorldPos::from_meters(20.0, 0.0, 0.0);
		cbd.motion_type = boil::MotionType::Static;
		REQUIRE(w->create_body(cbd).ok());

		// Cloth over disabled left child (x = 18.0) passes straight through; cloth over enabled right child (x = 22.0) stops at y ~ 0.55!
		auto sb_dis = w->create_cloth_grid(boil::WorldPos::from_meters(17.8, 0.8, -0.2), 2u, 2u, 0.4f, 1.0f, false, true).value();
		auto sb_en = w->create_cloth_grid(boil::WorldPos::from_meters(21.8, 0.8, -0.2), 2u, 2u, 0.4f, 1.0f, false, true).value();
		REQUIRE(w->set_soft_body_velocity(sb_dis, boil::Vec3f{0.0f, -2.0f, 0.0f}).ok());
		REQUIRE(w->set_soft_body_velocity(sb_en, boil::Vec3f{0.0f, -2.0f, 0.0f}).ok());
		for (int i = 0; i < 30; ++i) REQUIRE(w->step(1.0 / 60.0).ok());

		std::vector<boil::Vec3f> vd(4u), ve(4u);
		REQUIRE(w->get_soft_body_vertices(sb_dis, vd).ok());
		REQUIRE(w->get_soft_body_vertices(sb_en, ve).ok());
		const float y_dis = 0.8f + vd[0].y, y_en = 0.8f + ve[0].y;
		CHECK(y_dis < 0.0f);                 // Passed cleanly through disabled compound child!
		CHECK(y_en >= 0.50f);                // Stopped cleanly on enabled rounded box surface (0.50 + 0.05)!
		CHECK(y_en < 0.65f);                 // Did NOT double-add convex_radius (+0.20 -> 0.75)!

		// 3) Soft-body live origin query matches creation origin.
		const auto orig_q = w->get_soft_body_origin(sb_en);
		REQUIRE(orig_q.ok());
		CHECK(orig_q.value().local_x == doctest::Approx(21.8));
		boil::World::destroy(w);
	}

} // TEST_SUITE("L6_WorldE2E")

// Boil Physics Engine — Layer 7 C11 ABI Tests
// SPDX-License-Identifier: MIT

#include <boil/boil_c.h>
#include "doctest.h"

TEST_SUITE("L7_C_API") {

TEST_CASE("NullPointerSafety") {
	CHECK(boil_c_abi_version() == BOIL_C_ABI_VERSION);

	const BoilHandle zero_h{0u, 0u};
	const BoilWorldPos zero_pos{0, 0, 0, 0.0, 0.0, 0.0};
	const BoilVec3f unit_y{0.0f, 1.0f, 0.0f};
	const BoilVec3d zero_vd{0.0, 0.0, 0.0};
	const BoilVec3f verts[3] = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
	const uint32_t indices[3] = {0u, 1u, 2u};

	BoilWorld *world = nullptr;
	BoilHandle handle = zero_h;
	BoilWorldPose pose{};
	BoilVec3d lin{}, ang{};
	BoilTelemetry telem{};
	BoilCraterReport crater{};
	BoilWaterSample water{};
	BoilAirSample air{};
	BoilRayHit hit{};
	BoilBodyDesc bdesc = boil_body_desc_default();

	CHECK(boil_world_create(nullptr, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	boil_world_destroy(nullptr);
	CHECK(boil_world_step(nullptr, 1.0 / 60.0, 1u) == BOIL_ERR_INVALID_ARGUMENT);
	boil_world_set_power_profile(nullptr, BOIL_POWER_CPU_ONLY);
	boil_world_set_gpu_render_active(nullptr, true);
	CHECK(boil_world_telemetry(nullptr, &telem) == BOIL_ERR_INVALID_ARGUMENT);

	CHECK(boil_shape_create_sphere(nullptr, 1.0f, &handle) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_shape_create_box(nullptr, unit_y, 0.02f, &handle) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_shape_create_capsule(nullptr, 0.5f, 0.25f, &handle) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_shape_create_plane(nullptr, unit_y, 0.0f, &handle) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_shape_create_mesh(nullptr, verts, 3u, indices, 3u, 0u, &handle) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK_FALSE(boil_shape_destroy(nullptr, zero_h));

	CHECK(boil_body_create(nullptr, &bdesc, &handle) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK_FALSE(boil_body_destroy(nullptr, zero_h));
	CHECK(boil_body_get_pose(nullptr, zero_h, &pose) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_body_get_velocity(nullptr, zero_h, &lin, &ang) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_body_set_velocity(nullptr, zero_h, zero_vd, zero_vd, true) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_body_apply_impulse(nullptr, zero_h, zero_vd) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_world_body_count(nullptr) == 0u);
	CHECK(boil_world_active_body_count(nullptr) == 0u);

	CHECK(boil_terrain_create(nullptr, zero_pos, 16u, 16u, BoilVec3f{1.0f, 1.0f, 1.0f}, nullptr, true, &handle) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_terrain_apply_crater(nullptr, zero_h, zero_pos, 1000.0f, 1.0f, &crater) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_water_create(nullptr, zero_pos, 0.5f, 8u, 8u, 8u, 0.0f, 1000.0f, false, &handle) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_water_sample(nullptr, zero_h, zero_pos, &water) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_atmosphere_set_planetary(nullptr, zero_pos, 6371000.0, 1.225, 8500.0, 120000.0) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_air_sample(nullptr, zero_pos, &air) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_query_ray(nullptr, zero_pos, BoilVec3d{1.0, 0.0, 0.0}, 10.0, &hit) == BOIL_ERR_INVALID_ARGUMENT);

	BoilWorldDesc wdesc = boil_world_desc_default();
	wdesc.enable_metal_gpu = false;
	REQUIRE(boil_world_create(&wdesc, &world) == BOIL_OK);
	REQUIRE(world != nullptr);

	CHECK(boil_world_telemetry(world, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_shape_create_sphere(world, 1.0f, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_shape_create_box(world, unit_y, 0.02f, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_shape_create_capsule(world, 0.5f, 0.25f, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_shape_create_plane(world, unit_y, 0.0f, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_shape_create_mesh(world, nullptr, 3u, indices, 3u, 0u, &handle) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_shape_create_mesh(world, verts, 3u, nullptr, 3u, 0u, &handle) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_shape_create_mesh(world, verts, 3u, indices, 3u, 0u, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_body_create(world, nullptr, &handle) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_body_create(world, &bdesc, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_body_get_pose(world, zero_h, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_body_get_velocity(world, zero_h, nullptr, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_terrain_create(world, zero_pos, 16u, 16u, BoilVec3f{1.0f, 1.0f, 1.0f}, nullptr, true, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_terrain_apply_crater(world, zero_h, zero_pos, 1000.0f, 1.0f, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_water_create(world, zero_pos, 0.5f, 8u, 8u, 8u, 0.0f, 1000.0f, false, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_water_sample(world, zero_h, zero_pos, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_air_sample(world, zero_pos, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_query_ray(world, zero_pos, BoilVec3d{1.0, 0.0, 0.0}, 10.0, nullptr) == BOIL_ERR_INVALID_ARGUMENT);

	boil_world_destroy(world);
}

TEST_CASE("LifecycleShapesBodiesAndTelemetry") {
	BoilWorldDesc wdesc = boil_world_desc_default();
	wdesc.enable_metal_gpu = false;
	wdesc.power_profile = BOIL_POWER_CPU_ONLY;

	BoilWorld *world = nullptr;
	REQUIRE(boil_world_create(&wdesc, &world) == BOIL_OK);
	REQUIRE(world != nullptr);

	boil_world_set_power_profile(world, BOIL_POWER_BALANCED);
	boil_world_set_gpu_render_active(world, false);

	BoilHandle sphere{}, box{}, capsule{}, plane{}, mesh{};
	REQUIRE(boil_shape_create_sphere(world, 0.5f, &sphere) == BOIL_OK);
	REQUIRE(boil_shape_create_box(world, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.02f, &box) == BOIL_OK);
	REQUIRE(boil_shape_create_capsule(world, 0.5f, 0.25f, &capsule) == BOIL_OK);
	REQUIRE(boil_shape_create_plane(world, BoilVec3f{0.0f, 1.0f, 0.0f}, 0.0f, &plane) == BOIL_OK);

	const BoilVec3f mesh_verts[4] = {
		{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f},
		{0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f},
	};
	const uint32_t mesh_indices[12] = {
		0u, 1u, 2u, 0u, 3u, 1u, 0u, 2u, 3u, 1u, 3u, 2u,
	};
	REQUIRE(boil_shape_create_mesh(world, mesh_verts, 4u, mesh_indices, 12u, 0u, &mesh) == BOIL_OK);

	BoilBodyDesc floor_desc = boil_body_desc_default();
	floor_desc.shape = plane;
	floor_desc.motion_type = BOIL_MOTION_STATIC;
	BoilHandle floor_body{};
	REQUIRE(boil_body_create(world, &floor_desc, &floor_body) == BOIL_OK);

	BoilBodyDesc body_desc = boil_body_desc_default();
	body_desc.shape = sphere;
	body_desc.position.local_y = 5.0;
	body_desc.motion_type = BOIL_MOTION_DYNAMIC;
	body_desc.mass = 2.0f;
	BoilHandle body{};
	REQUIRE(boil_body_create(world, &body_desc, &body) == BOIL_OK);
	CHECK(boil_world_body_count(world) == 2u);
	CHECK(boil_world_active_body_count(world) >= 1u);

	REQUIRE(boil_body_apply_impulse(world, body, BoilVec3d{4.0, 0.0, 0.0}) == BOIL_OK);
	BoilVec3d lin{}, ang{};
	REQUIRE(boil_body_get_velocity(world, body, &lin, &ang) == BOIL_OK);
	CHECK(lin.x == doctest::Approx(2.0).epsilon(0.05));

	REQUIRE(boil_body_set_velocity(world, body, BoilVec3d{0.0, 0.0, 0.0}, BoilVec3d{0.0, 0.0, 0.0}, true) == BOIL_OK);
	for (int i = 0; i < 30; ++i) {
		REQUIRE(boil_world_step(world, 1.0 / 60.0, 1u) == BOIL_OK);
	}

	BoilWorldPose pose{};
	REQUIRE(boil_body_get_pose(world, body, &pose) == BOIL_OK);
	CHECK(pose.position.local_y < 5.0);

	BoilTelemetry telem{};
	REQUIRE(boil_world_telemetry(world, &telem) == BOIL_OK);
	CHECK(telem.step_time_us >= 0.0);
	CHECK(telem.active_bodies <= boil_world_body_count(world));
	CHECK(telem.thermal_state <= 3u);

	CHECK(boil_body_destroy(world, body));
	CHECK_FALSE(boil_body_destroy(world, body));
	CHECK(boil_body_destroy(world, floor_body));
	CHECK(boil_world_body_count(world) == 0u);

	CHECK(boil_shape_destroy(world, mesh));
	CHECK(boil_shape_destroy(world, capsule));
	CHECK(boil_shape_destroy(world, box));
	CHECK(boil_shape_destroy(world, sphere));
	CHECK(boil_shape_destroy(world, plane));

	boil_world_destroy(world);
}

TEST_CASE("TerrainCraterWaterAndAtmosphere") {
	BoilWorldDesc wdesc = boil_world_desc_default();
	wdesc.enable_metal_gpu = false;
	BoilWorld *world = nullptr;
	REQUIRE(boil_world_create(&wdesc, &world) == BOIL_OK);

	BoilHandle terrain{};
	const BoilWorldPos origin{0, 0, 0, 0.0, 0.0, 0.0};
	REQUIRE(boil_terrain_create(world, origin, 32u, 32u, BoilVec3f{1.0f, 1.0f, 1.0f}, nullptr, true, &terrain) == BOIL_OK);

	BoilCraterReport crater{};
	const BoilWorldPos impact{0, 0, 0, 16.0, 0.0, 16.0};
	REQUIRE(boil_terrain_apply_crater(world, terrain, impact, 50000.0f, 2.5f, &crater) == BOIL_OK);
	CHECK(crater.deformed);
	CHECK(crater.radius > 0.0f);
	CHECK(crater.depth > 0.0f);
	CHECK(crater.excavated_volume > 0.0);
	CHECK(crater.new_revision > 0u);

	BoilHandle water{};
	const BoilWorldPos water_origin{0, 0, 0, 0.0, 0.0, 0.0};
	REQUIRE(boil_water_create(world, water_origin, 1.0f, 16u, 16u, 16u, 2.0f, 998.2f, false, &water) == BOIL_OK);

	BoilWaterSample sub{}, dry{};
	REQUIRE(boil_water_sample(world, water, BoilWorldPos{0, 0, 0, 0.0, 0.0, 0.0}, &sub) == BOIL_OK);
	CHECK(sub.submerged);
	CHECK(sub.depth == doctest::Approx(2.0).epsilon(0.05));
	CHECK(sub.pressure > 0.0f);

	REQUIRE(boil_water_sample(world, water, BoilWorldPos{0, 0, 0, 0.0, 5.0, 0.0}, &dry) == BOIL_OK);
	CHECK_FALSE(dry.submerged);
	CHECK(dry.depth == doctest::Approx(0.0).epsilon(0.01));

	const double earth_r = 6371000.0;
	const BoilWorldPos planet_center{0, 0, 0, 0.0, -earth_r, 0.0};
	REQUIRE(boil_atmosphere_set_planetary(world, planet_center, earth_r, 1.225, 8500.0, 120000.0) == BOIL_OK);

	BoilAirSample sea{}, orbit{};
	REQUIRE(boil_air_sample(world, BoilWorldPos{0, 0, 0, 0.0, 0.0, 0.0}, &sea) == BOIL_OK);
	CHECK(sea.density == doctest::Approx(1.225).epsilon(0.02));
	CHECK(sea.pressure > 0.0f);

	REQUIRE(boil_air_sample(world, BoilWorldPos{0, 0, 0, 0.0, 200000.0, 0.0}, &orbit) == BOIL_OK);
	CHECK(orbit.density == doctest::Approx(0.0).epsilon(1e-6));
	CHECK(orbit.pressure == doctest::Approx(0.0).epsilon(1e-6));

	boil_world_destroy(world);
}

TEST_CASE("InterstellarRaycast") {
	BoilWorldDesc wdesc = boil_world_desc_default();
	wdesc.enable_metal_gpu = false;
	BoilWorld *world = nullptr;
	REQUIRE(boil_world_create(&wdesc, &world) == BOIL_OK);

	/* 10^15 m = 244,140,625,000 * 4096 m exactly */
	constexpr int64_t kCell1e15 = 244140625000LL;
	BoilHandle sphere{};
	REQUIRE(boil_shape_create_sphere(world, 5.0f, &sphere) == BOIL_OK);

	BoilBodyDesc bdesc = boil_body_desc_default();
	bdesc.shape = sphere;
	bdesc.motion_type = BOIL_MOTION_STATIC;
	bdesc.position = BoilWorldPos{kCell1e15, 0, 0, 0.0, 0.0, 0.0};
	BoilHandle target{};
	REQUIRE(boil_body_create(world, &bdesc, &target) == BOIL_OK);

	BoilRayHit hit{};
	const BoilWorldPos origin{0, 0, 0, 0.0, 0.0, 0.0};
	REQUIRE(boil_query_ray(world, origin, BoilVec3d{1.0, 0.0, 0.0}, 1.0e15 + 100.0, &hit) == BOIL_OK);
	REQUIRE(hit.hit);
	CHECK(hit.body.index == target.index);
	CHECK(hit.body.generation == target.generation);
	CHECK(hit.distance >= 1.0e15 - 6.0);
	CHECK(hit.distance <= 1.0e15 - 4.0);
	CHECK(hit.point.cell_x == kCell1e15);
	CHECK(hit.point.local_x == doctest::Approx(-5.0).epsilon(0.05));
	CHECK(hit.normal.x == doctest::Approx(-1.0).epsilon(0.01));

	boil_world_destroy(world);
}

}

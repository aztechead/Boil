// Boil Physics Engine — Layer 7 C11 ABI Tests
// SPDX-License-Identifier: MIT

#include <boil/boil_c.h>
#include "doctest.h"

#include <cmath>
#include <vector>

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

TEST_CASE("GpuInteropDeviceInfoAndRenderSnapshot") {
	CHECK(sizeof(BoilBodyRenderInstance) == 80u);

	/* CPU-only world */
	BoilWorldDesc cpu_desc = boil_world_desc_default();
	cpu_desc.enable_metal_gpu = false;
	BoilWorld *world = nullptr;
	REQUIRE(boil_world_create(&cpu_desc, &world) == BOIL_OK);

	BoilGpuDeviceInfo gpu_info{};
	CHECK(boil_world_get_gpu_info(nullptr, &gpu_info) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_world_get_gpu_info(world, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	REQUIRE(boil_world_get_gpu_info(world, &gpu_info) == BOIL_OK);
	CHECK(gpu_info.device_name[0] == '\0');
	CHECK_FALSE(gpu_info.supports_metal4);
	CHECK_FALSE(gpu_info.using_metal4_path);
	CHECK_FALSE(gpu_info.library_loaded);

	/* 10^15 m = 244,140,625,000 * 4096 m exactly */
	constexpr int64_t kCell1e15 = 244140625000LL;
	const BoilWorldPos cam{kCell1e15, 0, 0, 1.0, 2.0, 3.0};

	BoilHandle sphere{}, box{}, capsule{}, off_sphere{};
	REQUIRE(boil_shape_create_sphere(world, 0.75f, &sphere) == BOIL_OK);
	REQUIRE(boil_shape_create_box(world, BoilVec3f{1.0f, 2.0f, 3.0f}, 0.04f, &box) == BOIL_OK);
	REQUIRE(boil_shape_create_capsule(world, 1.25f, 0.5f, &capsule) == BOIL_OK);
	REQUIRE(boil_shape_create_offset_com(world, sphere, BoilVec3f{0.5f, 0.0f, 0.0f}, &off_sphere) == BOIL_OK);

	BoilMaterialDesc mdesc{};
	mdesc.friction_static = 0.5f;
	mdesc.friction_kinetic = 0.4f;
	mdesc.density = 1000.0f;
	uint32_t custom_mat = 0u;
	REQUIRE(boil_material_register(world, &mdesc, &custom_mat) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = sphere;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 2.0f;
	bd.start_active = true;
	bd.position = BoilWorldPos{kCell1e15, 0, 0, 1.25, 2.5, 3.125};
	bd.material_id = custom_mat;
	bd.user_data = 0xCAFEBABE12345678ULL;
	BoilHandle b_sphere{};
	REQUIRE(boil_body_create(world, &bd, &b_sphere) == BOIL_OK);

	bd = boil_body_desc_default();
	bd.shape = box;
	bd.motion_type = BOIL_MOTION_STATIC;
	bd.start_active = false;
	bd.position = BoilWorldPos{kCell1e15, 0, 0, 5.0, 2.0, 3.0};
	bd.user_data = 22u;
	BoilHandle b_box{};
	REQUIRE(boil_body_create(world, &bd, &b_box) == BOIL_OK);

	bd = boil_body_desc_default();
	bd.shape = capsule;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 3.0f;
	bd.start_active = false;
	bd.position = BoilWorldPos{kCell1e15, 0, 0, -2.0, 2.0, 3.0};
	BoilHandle b_capsule{};
	REQUIRE(boil_body_create(world, &bd, &b_capsule) == BOIL_OK);

	bd = boil_body_desc_default();
	bd.shape = off_sphere;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 2.0f;
	bd.start_active = true;
	bd.position = BoilWorldPos{kCell1e15, 0, 0, 11.0, 2.0, 3.0};
	const double s45 = std::sin(3.14159265358979323846 * 0.25);
	const double c45 = std::cos(3.14159265358979323846 * 0.25);
	bd.rotation = BoilQuatd{0.0, s45, 0.0, c45}; // +90 deg around Y: local -X -> world +Z
	bd.user_data = 99u;
	BoilHandle b_off{};
	REQUIRE(boil_body_create(world, &bd, &b_off) == BOIL_OK);

	/* Validation & count-only queries */
	uint32_t count = 99u;
	CHECK(boil_world_snapshot_render_instances(nullptr, cam, false, nullptr, 0u, &count) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_world_snapshot_render_instances(world, cam, false, nullptr, 0u, nullptr) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_world_snapshot_render_instances(world, cam, false, nullptr, 4u, &count) == BOIL_ERR_INVALID_ARGUMENT);

	REQUIRE(boil_world_snapshot_render_instances(world, cam, false, nullptr, 0u, &count) == BOIL_OK);
	CHECK(count == 4u);
	REQUIRE(boil_world_snapshot_render_instances(world, cam, true, nullptr, 0u, &count) == BOIL_OK);
	CHECK(count == 2u);

	BoilBodyRenderInstance all[4]{};
	REQUIRE(boil_world_snapshot_render_instances(world, cam, false, all, 0u, &count) == BOIL_OK);
	CHECK(count == 0u);
	REQUIRE(boil_world_snapshot_render_instances(world, cam, false, all, 2u, &count) == BOIL_OK);
	CHECK(count == 2u);
	REQUIRE(boil_world_snapshot_render_instances(world, cam, false, all, 4u, &count) == BOIL_OK);
	CHECK(count == 4u);

	bool saw_sphere = false, saw_box = false, saw_capsule = false, saw_off = false;
	for (uint32_t i = 0u; i < count; ++i) {
		const BoilBodyRenderInstance &inst = all[i];
		if (inst.body.index == b_sphere.index && inst.body.generation == b_sphere.generation) {
			saw_sphere = true;
			CHECK(inst.shape_kind == 1u);
			CHECK(inst.param0 == doctest::Approx(0.75f).epsilon(1e-5f));
			CHECK(inst.half_extents.x == doctest::Approx(0.75f).epsilon(1e-5f));
			CHECK(inst.half_extents.y == doctest::Approx(0.75f).epsilon(1e-5f));
			CHECK(inst.half_extents.z == doctest::Approx(0.75f).epsilon(1e-5f));
			CHECK(inst.position_rel.x == doctest::Approx(0.25f).epsilon(1e-4f));
			CHECK(inst.position_rel.y == doctest::Approx(0.5f).epsilon(1e-4f));
			CHECK(inst.position_rel.z == doctest::Approx(0.125f).epsilon(1e-4f));
			CHECK(inst.material_id == custom_mat);
			CHECK(inst.user_data == 0xCAFEBABE12345678ULL);
			CHECK(inst.motion_type == BOIL_MOTION_DYNAMIC);
			CHECK(inst.active == 1u);
		} else if (inst.body.index == b_box.index && inst.body.generation == b_box.generation) {
			saw_box = true;
			CHECK(inst.shape_kind == 2u);
			CHECK(inst.half_extents.x == doctest::Approx(1.0f).epsilon(1e-5f));
			CHECK(inst.half_extents.y == doctest::Approx(2.0f).epsilon(1e-5f));
			CHECK(inst.half_extents.z == doctest::Approx(3.0f).epsilon(1e-5f));
			CHECK(inst.param0 == doctest::Approx(0.04f).epsilon(1e-5f));
			CHECK(inst.position_rel.x == doctest::Approx(4.0f).epsilon(1e-4f));
			CHECK(inst.motion_type == BOIL_MOTION_STATIC);
			CHECK(inst.active == 0u);
		} else if (inst.body.index == b_capsule.index && inst.body.generation == b_capsule.generation) {
			saw_capsule = true;
			CHECK(inst.shape_kind == 3u);
			CHECK(inst.param0 == doctest::Approx(0.5f).epsilon(1e-5f));
			CHECK(inst.param1 == doctest::Approx(1.25f).epsilon(1e-5f));
			CHECK(inst.half_extents.x == doctest::Approx(0.5f).epsilon(1e-5f));
			CHECK(inst.half_extents.y == doctest::Approx(1.75f).epsilon(1e-5f));
			CHECK(inst.position_rel.x == doctest::Approx(-3.0f).epsilon(1e-4f));
			CHECK(inst.active == 0u);
		} else if (inst.body.index == b_off.index && inst.body.generation == b_off.generation) {
			saw_off = true;
			CHECK(inst.shape_kind == 1u); // unwrapped to Sphere
			CHECK(inst.param0 == doctest::Approx(0.75f).epsilon(1e-5f));
			// com_offset (+0.5,0,0) -> sphere center at local (-0.5,0,0) -> rotated +90Y = world (0,0,+0.5)
			CHECK(inst.position_rel.x == doctest::Approx(10.0f).epsilon(1e-4f));
			CHECK(inst.position_rel.y == doctest::Approx(0.0f).epsilon(1e-4f));
			CHECK(inst.position_rel.z == doctest::Approx(0.5f).epsilon(1e-4f));
			CHECK(inst.active == 1u);
		}
	}
	CHECK(saw_sphere);
	CHECK(saw_box);
	CHECK(saw_capsule);
	CHECK(saw_off);

	BoilBodyRenderInstance active_buf[4]{};
	REQUIRE(boil_world_snapshot_render_instances(world, cam, true, active_buf, 4u, &count) == BOIL_OK);
	CHECK(count == 2u);
	for (uint32_t i = 0u; i < count; ++i) {
		CHECK(active_buf[i].active == 1u);
	}
	boil_world_destroy(world);

	/* Metal-enabled world */
	BoilWorldDesc mtl_desc = boil_world_desc_default();
	mtl_desc.enable_metal_gpu = true;
	BoilWorld *mtl_world = nullptr;
	if (boil_world_create(&mtl_desc, &mtl_world) == BOIL_OK && mtl_world != nullptr) {
		BoilGpuDeviceInfo mtl_info{};
		REQUIRE(boil_world_get_gpu_info(mtl_world, &mtl_info) == BOIL_OK);
		CHECK(mtl_info.device_name[0] != '\0');
		CHECK(mtl_info.max_threads_per_threadgroup > 0u);
		CHECK(mtl_info.recommended_max_working_set_bytes > 0u);
		CHECK(mtl_info.unified_memory);
		boil_world_destroy(mtl_world);
	}
}

TEST_CASE("GpuInteropTerrainWaterSoftFemHair") {
	constexpr int64_t kCell1e15 = 244140625000LL;
	BoilWorldDesc wdesc = boil_world_desc_default();
	wdesc.enable_metal_gpu = false;
	BoilWorld *world = nullptr;
	REQUIRE(boil_world_create(&wdesc, &world) == BOIL_OK);

	/* Terrain grid info & heights copy (+ crater diff & spherical rejection) */
	BoilHandle terrain{};
	const BoilWorldPos t_origin{0, 0, 0, -10.0, 1.0, -5.0};
	REQUIRE(boil_terrain_create(world, t_origin, 32u, 24u, BoilVec3f{1.5f, 1.0f, 2.0f}, nullptr, true, &terrain) == BOIL_OK);

	BoilTerrainGridInfo tinfo{};
	REQUIRE(boil_terrain_get_grid_info(world, terrain, &tinfo) == BOIL_OK);
	CHECK(tinfo.origin.local_x == doctest::Approx(-10.0).epsilon(1e-6));
	CHECK(tinfo.cell_scale.x == doctest::Approx(1.5f).epsilon(1e-6f));
	CHECK(tinfo.cell_scale.z == doctest::Approx(2.0f).epsilon(1e-6f));
	CHECK(tinfo.width == 32u);
	CHECK(tinfo.height == 24u);
	CHECK_FALSE(tinfo.has_sdf_layer);

	uint32_t sample_count = 0u;
	uint32_t bad_count = 99u;
	REQUIRE(boil_terrain_copy_heights(world, terrain, nullptr, 0u, &sample_count) == BOIL_OK);
	CHECK(sample_count == 32u * 24u);
	CHECK(boil_terrain_copy_heights(world, terrain, nullptr, 4u, &bad_count) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(bad_count == 0u);

	std::vector<float> h_before(sample_count, 1.0f), h_after(sample_count, 1.0f);
	REQUIRE(boil_terrain_copy_heights(world, terrain, h_before.data(), sample_count, &sample_count) == BOIL_OK);
	CHECK(sample_count == 32u * 24u);

	BoilCraterReport crater{};
	REQUIRE(boil_terrain_apply_crater(world, terrain, BoilWorldPos{0, 0, 0, 14.0, 1.0, 19.0}, 100000.0f, 3.0f, &crater) == BOIL_OK);
	REQUIRE(crater.deformed);

	BoilTerrainGridInfo tinfo2{};
	REQUIRE(boil_terrain_get_grid_info(world, terrain, &tinfo2) == BOIL_OK);
	CHECK(tinfo2.revision > tinfo.revision);
	REQUIRE(boil_terrain_copy_heights(world, terrain, h_after.data(), sample_count, &sample_count) == BOIL_OK);
	float min_diff = 0.0f;
	for (uint32_t i = 0u; i < sample_count; ++i) min_diff = std::min(min_diff, h_after[i] - h_before[i]);
	CHECK(min_diff < -0.1f);

	BoilHandle sph_terrain{};
	REQUIRE(boil_spherical_terrain_create(world, BoilWorldPos{0, 0, 0, 0.0, 0.0, 0.0}, 1000.0, 8u, 0u, &sph_terrain) == BOIL_OK);
	CHECK(boil_terrain_get_grid_info(world, sph_terrain, &tinfo) == BOIL_ERR_UNSUPPORTED);
	CHECK(boil_terrain_copy_heights(world, sph_terrain, h_after.data(), sample_count, &sample_count) == BOIL_ERR_UNSUPPORTED);
	const BoilHandle bad_h{9999u, 99u};
	CHECK(boil_terrain_get_grid_info(world, bad_h, &tinfo) == BOIL_ERR_INVALID_HANDLE);

	/* Water grid info & surface copy */
	BoilHandle water{};
	const BoilWorldPos w_origin{0, 0, 0, 3.0, 0.0, -4.0};
	REQUIRE(boil_water_create(world, w_origin, 0.5f, 16u, 8u, 12u, 2.5f, 998.2f, false, &water) == BOIL_OK);
	BoilWaterGridInfo winfo{};
	REQUIRE(boil_water_get_grid_info(world, water, &winfo) == BOIL_OK);
	CHECK(winfo.origin.local_x == doctest::Approx(3.0).epsilon(1e-6));
	CHECK(winfo.origin.local_z == doctest::Approx(-4.0).epsilon(1e-6));
	CHECK(winfo.surface_y == doctest::Approx(2.5f).epsilon(1e-6f));
	CHECK(winfo.cell_size == doctest::Approx(0.5f).epsilon(1e-6f));
	CHECK(winfo.dim_x == 16u);
	CHECK(winfo.dim_z == 12u);
	CHECK(std::isfinite(winfo.shallow_origin_x));
	CHECK(std::isfinite(winfo.shallow_origin_z));
	CHECK_FALSE(winfo.gpu_3d_ready);

	uint32_t wcount = 0u;
	REQUIRE(boil_water_copy_surface(world, water, nullptr, 0u, &wcount) == BOIL_OK);
	CHECK(wcount == 16u * 12u);
	std::vector<float> eta(wcount, 99.0f);
	REQUIRE(boil_water_copy_surface(world, water, eta.data(), wcount, &wcount) == BOIL_OK);
	CHECK(wcount == 16u * 12u);
	for (float v : eta) CHECK(v == doctest::Approx(0.0f).epsilon(1e-6f));

	/* Soft body triangles & live (non-torn) edges */
	BoilHandle cloth{};
	REQUIRE(boil_soft_create_cloth(world, BoilWorldPos{0, 0, 0, 0.0, 5.0, 0.0}, 4u, 4u, 0.5f, 4.0f, true, false, &cloth) == BOIL_OK);
	uint32_t tri_idx_n = 0u, edge_idx_n = 0u;
	REQUIRE(boil_soft_get_triangles(world, cloth, nullptr, 0u, &tri_idx_n) == BOIL_OK);
	CHECK(tri_idx_n == 2u * 3u * 3u * 3u);
	std::vector<uint32_t> tri_idx(tri_idx_n, 0u);
	REQUIRE(boil_soft_get_triangles(world, cloth, tri_idx.data(), tri_idx_n, &tri_idx_n) == BOIL_OK);
	for (uint32_t v : tri_idx) CHECK(v < 16u);
	uint32_t trunc_n = 0u;
	REQUIRE(boil_soft_get_triangles(world, cloth, tri_idx.data(), 5u, &trunc_n) == BOIL_OK);
	CHECK(trunc_n == 3u);

	REQUIRE(boil_soft_get_edges(world, cloth, nullptr, 0u, &edge_idx_n) == BOIL_OK);
	REQUIRE(edge_idx_n > 0u);
	CHECK((edge_idx_n % 2u) == 0u);
	const uint32_t live_before = edge_idx_n;
	std::vector<uint32_t> edge_idx(edge_idx_n, 0u);
	REQUIRE(boil_soft_get_edges(world, cloth, edge_idx.data(), edge_idx_n, &edge_idx_n) == BOIL_OK);
	for (uint32_t v : edge_idx) CHECK(v < 16u);

	REQUIRE(boil_soft_set_tear_strain(world, cloth, 0.05f) == BOIL_OK);
	REQUIRE(boil_soft_apply_impulse(world, cloth, 14u, BoilVec3f{0.0f, -50.0f, 0.0f}) == BOIL_OK);
	REQUIRE(boil_soft_apply_impulse(world, cloth, 13u, BoilVec3f{0.0f, -50.0f, 0.0f}) == BOIL_OK);
	for (int s = 0; s < 15; ++s) REQUIRE(boil_world_step(world, 1.0 / 60.0, 1u) == BOIL_OK);
	const uint32_t torn = boil_soft_get_torn_edge_count(world, cloth);
	CHECK(torn > 0u);
	uint32_t live_after = 0u;
	REQUIRE(boil_soft_get_edges(world, cloth, nullptr, 0u, &live_after) == BOIL_OK);
	CHECK(live_after == live_before - torn * 2u);

	/* FEM origin & eagerly built surface triangles */
	BoilFemSolidDesc fdesc = boil_fem_solid_desc_default();
	const BoilWorldPos fem_origin{kCell1e15, 0, 0, 1.5, -2.5, 3.5};
	BoilHandle fem{};
	REQUIRE(boil_fem_create_box(world, fem_origin, 2u, 2u, 2u, BoilVec3f{0.5f, 0.5f, 0.5f}, &fdesc, &fem) == BOIL_OK);
	BoilWorldPos got_fem_origin{};
	REQUIRE(boil_fem_get_origin(world, fem, &got_fem_origin) == BOIL_OK);
	CHECK(got_fem_origin.cell_x == kCell1e15);
	CHECK(got_fem_origin.local_x == doctest::Approx(1.5).epsilon(1e-9));
	CHECK(got_fem_origin.local_y == doctest::Approx(-2.5).epsilon(1e-9));
	CHECK(got_fem_origin.local_z == doctest::Approx(3.5).epsilon(1e-9));
	uint32_t fem_tri_n = 0u;
	REQUIRE(boil_fem_get_surface_triangles(world, fem, nullptr, 0u, &fem_tri_n) == BOIL_OK);
	CHECK(fem_tri_n == 144u); // 6 faces * 2x2 quads * 2 tris * 3 indices
	std::vector<uint32_t> fem_tris(fem_tri_n, 0u);
	REQUIRE(boil_fem_get_surface_triangles(world, fem, fem_tris.data(), fem_tri_n, &fem_tri_n) == BOIL_OK);
	BoilFemSolidStats fstats{};
	REQUIRE(boil_fem_get_stats(world, fem, &fstats) == BOIL_OK);
	for (uint32_t v : fem_tris) CHECK(v < fstats.vertex_count);

	/* Hair origin & strand offsets */
	const BoilWorldPos hair_origin{kCell1e15, 0, 0, -4.0, 2.0, 7.0};
	BoilHandle hair{};
	REQUIRE(boil_hair_create_grid(world, hair_origin, 4u, 6u, 0.05f, 0.01f, &hair) == BOIL_OK);
	BoilWorldPos got_hair_origin{};
	REQUIRE(boil_hair_get_origin(world, hair, &got_hair_origin) == BOIL_OK);
	CHECK(got_hair_origin.cell_x == kCell1e15);
	CHECK(got_hair_origin.local_x == doctest::Approx(-4.0).epsilon(1e-9));
	CHECK(got_hair_origin.local_y == doctest::Approx(2.0).epsilon(1e-9));
	CHECK(got_hair_origin.local_z == doctest::Approx(7.0).epsilon(1e-9));
	uint32_t off_n = 0u;
	REQUIRE(boil_hair_get_strand_offsets(world, hair, nullptr, 0u, &off_n) == BOIL_OK);
	CHECK(off_n == 5u);
	uint32_t offsets[5]{};
	REQUIRE(boil_hair_get_strand_offsets(world, hair, offsets, 5u, &off_n) == BOIL_OK);
	CHECK(off_n == 5u);
	CHECK(offsets[0] == 0u);
	CHECK(offsets[1] == 6u);
	CHECK(offsets[2] == 12u);
	CHECK(offsets[3] == 18u);
	CHECK(offsets[4] == 24u);

	boil_world_destroy(world);
}

}

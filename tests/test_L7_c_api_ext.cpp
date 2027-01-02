// Boil Physics Engine — Layer 7 C11 ABI v2 Wave 2A Parity & Metal 4 GPU Interop Tests
// SPDX-License-Identifier: MIT

#include <boil/boil.hpp>
#include <boil/boil_c.h>
#include "L1_substrate/metal_runtime.hpp"
#include "L5_domains/fluid/air_wake_grid.hpp"
#include "doctest.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

#ifndef BOIL_TEST_METALLIB_PATH
#define BOIL_TEST_METALLIB_PATH "boil.metallib"
#endif

namespace {

BoilWorldPos make_pos(double x, double y, double z) {
	return BoilWorldPos{0, 0, 0, x, y, z};
}

BoilWorld *make_cpu_world() {
	BoilWorldDesc desc = boil_world_desc_default();
	desc.enable_metal_gpu = false;
	desc.power_profile = BOIL_POWER_CPU_ONLY;
	desc.worker_threads = 1u;
	BoilWorld *w = nullptr;
	REQUIRE(boil_world_create(&desc, &w) == BOIL_OK);
	REQUIRE(w != nullptr);
	return w;
}

BoilWorld *make_gpu_world(bool async_step) {
	BoilWorldDesc desc = boil_world_desc_default();
	desc.enable_metal_gpu = true;
	desc.gpu_render_active = true;
	desc.power_profile = BOIL_POWER_PERFORMANCE;
	desc.metallib_path = BOIL_TEST_METALLIB_PATH;
	desc.worker_threads = 1u;
	BoilWorld *w = nullptr;
	REQUIRE(boil_world_create(&desc, &w) == BOIL_OK);
	REQUIRE(w != nullptr);
	REQUIRE(boil_world_set_async_gpu_step(w, async_step) == BOIL_OK);
	return w;
}

} // namespace

TEST_SUITE("L7_C_API_EXT") {

TEST_CASE("ScaledEllipsoidAndTransformedShapeSnapshot") {
	BoilWorld *w = make_cpu_world();
	BoilHandle unit_sph{}, scaled{}, transformed{};
	REQUIRE(boil_shape_create_sphere(w, 1.0f, &unit_sph) == BOIL_OK);
	REQUIRE(boil_shape_create_scaled(w, unit_sph, BoilVec3f{2.0f, 1.0f, 0.5f}, &scaled) == BOIL_OK);
	REQUIRE(boil_shape_create_transformed(
		w, unit_sph, BoilVec3f{0.0f, 2.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, &transformed) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.motion_type = BOIL_MOTION_STATIC;
	bd.shape = scaled;
	bd.position = make_pos(0.0, 0.0, 0.0);
	BoilHandle b_ellip{};
	REQUIRE(boil_body_create(w, &bd, &b_ellip) == BOIL_OK);

	bd.shape = transformed;
	bd.position = make_pos(5.0, 0.0, 0.0);
	BoilHandle b_trans{};
	REQUIRE(boil_body_create(w, &bd, &b_trans) == BOIL_OK);

	uint32_t count = 0u;
	REQUIRE(boil_world_snapshot_render_instances(w, make_pos(0.0, 0.0, 0.0), false, nullptr, 0u, &count) == BOIL_OK);
	REQUIRE(count == 2u);

	std::vector<BoilBodyRenderInstance> insts(count);
	REQUIRE(boil_world_snapshot_render_instances(w, make_pos(0.0, 0.0, 0.0), false, insts.data(), count, &count) == BOIL_OK);
	REQUIRE(count == 2u);

	bool found_ellip = false, found_trans = false;
	for (const auto &inst : insts) {
		if (inst.body.index == b_ellip.index && inst.body.generation == b_ellip.generation) {
			CHECK(inst.half_extents.x == doctest::Approx(2.0f));
			CHECK(inst.half_extents.y == doctest::Approx(1.0f));
			CHECK(inst.half_extents.z == doctest::Approx(0.5f));
			CHECK(inst.param0 == doctest::Approx(2.0f));
			found_ellip = true;
		} else if (inst.body.index == b_trans.index && inst.body.generation == b_trans.generation) {
			CHECK(inst.position_rel.x == doctest::Approx(5.0f));
			CHECK(inst.position_rel.y == doctest::Approx(2.0f));
			found_trans = true;
		}
	}
	CHECK(found_ellip);
	CHECK(found_trans);
	boil_world_destroy(w);
}

TEST_CASE("BodyAliveCaptureBatchDestroySensorAndCollisionGroup") {
	BoilWorld *w = make_cpu_world();
	BoilHandle sph{}, box{};
	REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
	REQUIRE(boil_shape_create_box(w, BoilVec3f{2.0f, 0.5f, 2.0f}, 0.02f, &box) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = box;
	bd.motion_type = BOIL_MOTION_STATIC;
	bd.position = make_pos(0.0, 0.0, 0.0);
	BoilHandle sensor_box{};
	REQUIRE(boil_body_create(w, &bd, &sensor_box) == BOIL_OK);
	CHECK(boil_body_is_alive(w, sensor_box));
	REQUIRE(boil_body_set_is_sensor(w, sensor_box, true) == BOIL_OK);

	bd.shape = sph;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 2.0f;
	bd.linear_damping = 0.0f;
	bd.position = make_pos(0.0, 0.8, 0.0);
	bd.linear_velocity = BoilVec3d{0.0, -5.0, 0.0};
	BoilHandle dyn{};
	REQUIRE(boil_body_create(w, &bd, &dyn) == BOIL_OK);

	// Capture mass conservation (2 kg at -5 m/s + 2 kg at +5 m/s -> 0 m/s vertical)
	REQUIRE(boil_body_capture_mass(w, dyn, 2.0, BoilVec3d{0.0, 0.0, 0.0}, BoilVec3d{0.0, 5.0, 0.0}) == BOIL_OK);
	BoilVec3d lv{}, av{};
	REQUIRE(boil_body_get_velocity(w, dyn, &lv, &av) == BOIL_OK);
	CHECK(lv.y == doctest::Approx(0.0).epsilon(1e-6));

	// Sensor box imparts zero collision impulse
	REQUIRE(boil_body_set_velocity(w, dyn, BoilVec3d{0.0, -4.0, 0.0}, BoilVec3d{0.0, 0.0, 0.0}, true) == BOIL_OK);
	for (int i = 0; i < 20; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	BoilWorldPose pose{};
	REQUIRE(boil_body_get_pose(w, dyn, &pose) == BOIL_OK);
	CHECK(pose.position.local_y < -0.5);
	CHECK(boil_world_step_count(w) == 20u);

	// Same non-zero collision group filters collision (passes right through solid box)
	REQUIRE(boil_body_set_is_sensor(w, sensor_box, false) == BOIL_OK);
	REQUIRE(boil_body_set_collision_group(w, sensor_box, 7u, 1u) == BOIL_OK);
	REQUIRE(boil_body_set_collision_group(w, dyn, 7u, 2u) == BOIL_OK);
	BoilWorldPose reset_pose{make_pos(0.0, 0.8, 0.0), BoilQuatd{0.0, 0.0, 0.0, 1.0}};
	REQUIRE(boil_body_set_pose(w, dyn, reset_pose, true) == BOIL_OK);
	REQUIRE(boil_body_set_velocity(w, dyn, BoilVec3d{0.0, -4.0, 0.0}, BoilVec3d{0.0, 0.0, 0.0}, true) == BOIL_OK);
	for (int i = 0; i < 20; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	REQUIRE(boil_body_get_pose(w, dyn, &pose) == BOIL_OK);
	CHECK(pose.position.local_y < -0.5);

	// Batch destroy including zero-count no-op
	uint32_t destroyed = 99u;
	REQUIRE(boil_body_destroy_batch(w, nullptr, 0u, false, &destroyed) == BOIL_OK);
	CHECK(destroyed == 0u);
	const BoilHandle handles[2] = {sensor_box, dyn};
	REQUIRE(boil_body_destroy_batch(w, handles, 2u, true, &destroyed) == BOIL_OK);
	CHECK(destroyed == 2u);
	CHECK_FALSE(boil_body_is_alive(w, sensor_box));
	CHECK_FALSE(boil_body_is_alive(w, dyn));
	boil_world_destroy(w);
}

TEST_CASE("FramesGravityJointControlsAndTerrainEditLog") {
	BoilWorld *w = make_cpu_world();
	const BoilHandle invalid_h{0xFFFFFFFFu, 0u};
	const BoilQuatd id_q{0.0, 0.0, 0.0, 1.0};
	const BoilVec3d zero_d{0.0, 0.0, 0.0};

	BoilHandle f_parent{}, f_child{};
	REQUIRE(boil_frame_create(w, invalid_h, make_pos(10.0, 0.0, 0.0), zero_d, zero_d, id_q, zero_d, zero_d, &f_parent) == BOIL_OK);
	REQUIRE(boil_frame_create(w, invalid_h, make_pos(2.0, 3.0, 0.0), zero_d, zero_d, id_q, zero_d, zero_d, &f_child) == BOIL_OK);
	REQUIRE(boil_frame_reparent(w, f_child, f_parent) == BOIL_OK);
	REQUIRE(boil_frame_set_kinematics(w, f_child, BoilVec3d{1.0, 0.0, 0.0}, zero_d, zero_d, zero_d) == BOIL_OK);

	BoilFrameWorldState fst{};
	REQUIRE(boil_frame_get_world_state(w, f_child, &fst) == BOIL_OK);
	CHECK(fst.origin.local_x == doctest::Approx(12.0));
	CHECK(fst.origin.local_y == doctest::Approx(3.0));
	CHECK(fst.linear_velocity.x == doctest::Approx(1.0));

	uint32_t gid = 0u;
	boil_world_set_uniform_gravity(w, zero_d);
	REQUIRE(boil_gravity_add_source(w, make_pos(0.0, 0.0, 0.0), 1.0e5, 1.0, 0.0, &gid) == BOIL_OK);
	REQUIRE(boil_gravity_set_source_center(w, gid, make_pos(10.0, 0.0, 0.0)) == BOIL_OK);
	const BoilVec3d g_on = boil_gravity_sample(w, make_pos(0.0, 0.0, 0.0));
	CHECK(g_on.x > 0.0);
	REQUIRE(boil_gravity_set_source_active(w, gid, false) == BOIL_OK);
	const BoilVec3d g_off = boil_gravity_sample(w, make_pos(0.0, 0.0, 0.0));
	CHECK(g_off.x == doctest::Approx(0.0));

	// SixDof joint parity mutators
	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.02f, &box) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = box;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 1.0f;
	BoilHandle ba{}, bb{};
	bd.position = make_pos(0.0, 0.0, 0.0);
	REQUIRE(boil_body_create(w, &bd, &ba) == BOIL_OK);
	bd.position = make_pos(1.0, 0.0, 0.0);
	REQUIRE(boil_body_create(w, &bd, &bb) == BOIL_OK);

	BoilJointDesc jd = boil_joint_desc_default();
	jd.kind = 7u; /* SixDof */
	jd.body_a = ba;
	jd.body_b = bb;
	jd.dof_locked_mask = 0u;
	BoilHandle joint{};
	REQUIRE(boil_joint_create(w, &jd, &joint) == BOIL_OK);
	REQUIRE(boil_joint_set_fatigue_yield(w, joint, 100.0f, 0.5f, 250.0f) == BOIL_OK);
	REQUIRE(boil_joint_set_collide_connected(w, joint, true) == BOIL_OK);
	const float dmin[6] = {-0.5f, -0.5f, -0.5f, -0.2f, -0.2f, -0.2f};
	const float dmax[6] = {0.5f, 0.5f, 0.5f, 0.2f, 0.2f, 0.2f};
	REQUIRE(boil_joint_set_six_dof_limits(w, joint, 0x3Fu, dmin, dmax) == BOIL_OK);
	REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);

	// Terrain edit log two-pass export + replay
	BoilHandle t_src{}, t_dst{};
	REQUIRE(boil_terrain_create(w, make_pos(0.0, 0.0, 0.0), 32u, 32u, BoilVec3f{1.0f, 1.0f, 1.0f}, nullptr, true, &t_src) == BOIL_OK);
	BoilCraterReport cr{};
	REQUIRE(boil_terrain_apply_crater(w, t_src, make_pos(16.0, 0.0, 16.0), 5.0e6f, 3.0f, &cr) == BOIL_OK);
	CHECK(cr.deformed);

	uint32_t log_bytes = 0u;
	REQUIRE(boil_terrain_export_edit_log(w, t_src, nullptr, 0u, &log_bytes) == BOIL_OK);
	REQUIRE(log_bytes > 0u);
	std::vector<uint8_t> log_buf(log_bytes);
	REQUIRE(boil_terrain_export_edit_log(w, t_src, log_buf.data(), log_bytes, &log_bytes) == BOIL_OK);

	REQUIRE(boil_terrain_create(w, make_pos(0.0, 0.0, 0.0), 32u, 32u, BoilVec3f{1.0f, 1.0f, 1.0f}, nullptr, true, &t_dst) == BOIL_OK);
	REQUIRE(boil_terrain_replay_edit_log(w, t_dst, log_buf.data(), log_bytes) == BOIL_OK);
	double h_src = 0.0, h_dst = 0.0;
	REQUIRE(boil_terrain_sample_height(w, t_src, make_pos(16.0, 0.0, 16.0), &h_src) == BOIL_OK);
	REQUIRE(boil_terrain_sample_height(w, t_dst, make_pos(16.0, 0.0, 16.0), &h_dst) == BOIL_OK);
	CHECK(h_src == doctest::Approx(h_dst).epsilon(1e-4));
	CHECK(h_src < 0.0);

	boil_world_destroy(w);
}

TEST_CASE("WaterHydroSoftCharacterFemAndFilteredQueries") {
	BoilWorld *w = make_cpu_world();
	BoilHandle sph{}, box{};
	REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.02f, &box) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = box;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 100.0f;
	bd.position = make_pos(0.0, 0.0, 0.0);
	BoilHandle sub_body{};
	REQUIRE(boil_body_create(w, &bd, &sub_body) == BOIL_OK);

	BoilHandle water{};
	REQUIRE(boil_water_create(w, make_pos(0.0, 0.0, 0.0), 1.0f, 16u, 8u, 16u, 2.0f, 1025.0f, false, &water) == BOIL_OK);
	BoilAeroSurfaceExDesc hydro = boil_aero_surface_ex_desc_default();
	hydro.body = sub_body;
	hydro.area = 2.0f;
	uint32_t hydro_idx = 0u;
	REQUIRE(boil_water_add_hydro_surface(w, water, &hydro, &hydro_idx) == BOIL_OK);
	REQUIRE(boil_water_set_hydro_surface_deflection(w, water, hydro_idx, 0.15f) == BOIL_OK);
	REQUIRE(boil_water_set_body_buoyancy_params(
		w, water, sub_body, 0.15f, 20.0f, BoilVec3f{0.0f, 0.2f, 0.0f}, BoilVec3f{5.0f, 5.0f, 5.0f}) == BOIL_OK);

	// Soft body parity + zero-alloc vertices
	BoilHandle sb{};
	REQUIRE(boil_soft_create_cloth(w, make_pos(0.0, 3.0, 0.0), 4u, 4u, 0.5f, 2.0f, true, false, &sb) == BOIL_OK);
	uint32_t sb_v = 0u;
	REQUIRE(boil_soft_vertex_count(w, sb, &sb_v) == BOIL_OK);
	CHECK(sb_v == 16u);
	REQUIRE(boil_soft_set_sleeping(w, sb, true) == BOIL_OK);
	CHECK(boil_soft_is_sleeping(w, sb));
	REQUIRE(boil_soft_set_sleeping(w, sb, false) == BOIL_OK);
	CHECK_FALSE(boil_soft_is_sleeping(w, sb));
	REQUIRE(boil_soft_add_ignored_body(w, sb, sub_body) == BOIL_OK);

	uint32_t vcnt = 0u;
	REQUIRE(boil_soft_get_vertices(w, sb, nullptr, 0u, &vcnt) == BOIL_OK);
	CHECK(vcnt == 16u);
	std::vector<BoilVec3f> sverts(vcnt);
	REQUIRE(boil_soft_get_vertices(w, sb, sverts.data(), vcnt, &vcnt) == BOIL_OK);
	CHECK(vcnt == 16u);

	// FEM zero-alloc vertex readback
	BoilFemSolidDesc fd = boil_fem_solid_desc_default();
	BoilHandle fem{};
	REQUIRE(boil_fem_create_box(w, make_pos(10.0, 0.0, 0.0), 2u, 2u, 2u, BoilVec3f{0.5f, 0.5f, 0.5f}, &fd, &fem) == BOIL_OK);
	uint32_t fem_v = 0u;
	REQUIRE(boil_fem_get_vertices(w, fem, nullptr, 0u, &fem_v) == BOIL_OK);
	CHECK(fem_v == 27u);
	std::vector<BoilVec3f> fverts(fem_v);
	REQUIRE(boil_fem_get_vertices(w, fem, fverts.data(), fem_v, &fem_v) == BOIL_OK);
	CHECK(fem_v == 27u);

	// Character force, mass, ignored bodies
	BoilCharacterDesc cd = boil_character_desc_default();
	cd.position = make_pos(-10.0, 2.0, 0.0);
	cd.apply_gravity = false;
	BoilHandle ch{};
	REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);
	REQUIRE(boil_character_set_mass(w, ch, 80.0f) == BOIL_OK);
	REQUIRE(boil_character_apply_force(w, ch, BoilVec3d{160.0, 0.0, 0.0}) == BOIL_OK);
	REQUIRE(boil_character_set_ignored_bodies(w, ch, &sub_body, 1u) == BOIL_OK);
	REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	BoilCharacterState cst{};
	REQUIRE(boil_character_get_state(w, ch, &cst) == BOIL_OK);
	CHECK(cst.velocity.x > 0.0);
	REQUIRE(boil_character_set_ignored_bodies(w, ch, nullptr, 0u) == BOIL_OK);

	// Filtered ray & two-pass multi-hit / overlap queries
	bd = boil_body_desc_default();
	bd.shape = sph;
	bd.motion_type = BOIL_MOTION_STATIC;
	bd.position = make_pos(20.0, 0.0, 0.0);
	BoilHandle q_sensor{}, q_solid{};
	REQUIRE(boil_body_create(w, &bd, &q_sensor) == BOIL_OK);
	REQUIRE(boil_body_set_is_sensor(w, q_sensor, true) == BOIL_OK);
	bd.position = make_pos(23.0, 0.0, 0.0);
	REQUIRE(boil_body_create(w, &bd, &q_solid) == BOIL_OK);

	BoilQueryFilter qf = boil_query_filter_default();
	BoilRayHit hit{};
	REQUIRE(boil_query_ray_filtered(w, make_pos(18.0, 0.0, 0.0), BoilVec3d{1.0, 0.0, 0.0}, 10.0, &qf, &hit) == BOIL_OK);
	REQUIRE(hit.hit);
	CHECK(hit.body.index == q_sensor.index);

	qf.include_sensors = false;
	REQUIRE(boil_query_ray_filtered(w, make_pos(18.0, 0.0, 0.0), BoilVec3d{1.0, 0.0, 0.0}, 10.0, &qf, &hit) == BOIL_OK);
	REQUIRE(hit.hit);
	CHECK(hit.body.index == q_solid.index);

	qf.include_sensors = true;
	uint32_t rcount = 0u;
	REQUIRE(boil_query_ray_all(w, make_pos(18.0, 0.0, 0.0), BoilVec3d{1.0, 0.0, 0.0}, 10.0, &qf, nullptr, 0u, &rcount) == BOIL_OK);
	REQUIRE(rcount == 2u);
	std::vector<BoilRayHit> rhits(rcount);
	REQUIRE(boil_query_ray_all(w, make_pos(18.0, 0.0, 0.0), BoilVec3d{1.0, 0.0, 0.0}, 10.0, &qf, rhits.data(), rcount, &rcount) == BOIL_OK);
	REQUIRE(rcount == 2u);
	CHECK(rhits[0].distance < rhits[1].distance);

	uint32_t ocount = 0u;
	REQUIRE(boil_query_overlap_sphere_detailed(w, make_pos(21.5, 0.0, 0.0), 2.5, &qf, nullptr, 0u, &ocount) == BOIL_OK);
	REQUIRE(ocount == 2u);
	std::vector<BoilOverlapHit> ohits(ocount);
	REQUIRE(boil_query_overlap_sphere_detailed(w, make_pos(21.5, 0.0, 0.0), 2.5, &qf, ohits.data(), ocount, &ocount) == BOIL_OK);
	CHECK(ocount == 2u);

	uint32_t ccount = 0u;
	REQUIRE(boil_query_overlap_capsule(w, make_pos(19.5, 0.0, 0.0), make_pos(23.5, 0.0, 0.0), 0.25, &qf, nullptr, 0u, &ccount) == BOIL_OK);
	REQUIRE(ccount == 2u);
	std::vector<BoilOverlapHit> chits(ccount);
	REQUIRE(boil_query_overlap_capsule(w, make_pos(19.5, 0.0, 0.0), make_pos(23.5, 0.0, 0.0), 0.25, &qf, chits.data(), ccount, &ccount) == BOIL_OK);
	CHECK(ccount == 2u);

	boil_world_destroy(w);
}

TEST_CASE("Metal4GpuInteropAndSyncVsAsyncDeterminism") {
	// CPU-only error code checks
	BoilWorld *cpu_w = make_cpu_world();
	CHECK(boil_world_get_metal_device(cpu_w) == nullptr);
	BoilDomainGpuBufferInfo info{};
	CHECK(boil_world_get_domain_gpu_buffer(cpu_w, 99u, BoilHandle{0u, 0u}, 0u, &info) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_world_get_domain_gpu_buffer(cpu_w, BOIL_GPU_DOMAIN_WATER_3D_VEL, BoilHandle{0u, 0u}, 1u, &info) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_world_get_domain_gpu_buffer(cpu_w, BOIL_GPU_DOMAIN_WATER_3D_VEL, BoilHandle{0u, 1u}, 0u, &info) == BOIL_ERR_INVALID_HANDLE);
	CHECK(boil_world_get_domain_gpu_buffer(cpu_w, BOIL_GPU_DOMAIN_AIR_3D_WAKE_VEL, BoilHandle{0u, 0u}, 0u, &info) == BOIL_ERR_UNSUPPORTED);
	boil_world_destroy(cpu_w);

	auto setup_scene = [](BoilWorld *w, BoilHandle &out_water, BoilHandle &out_hair, BoilHandle &out_box) {
		BoilHandle sph{};
		REQUIRE(boil_shape_create_sphere(w, 0.4f, &sph) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = sph;
		bd.motion_type = BOIL_MOTION_DYNAMIC;
		bd.mass = 10.0f;
		bd.position = make_pos(0.0, 2.5, 0.0);
		REQUIRE(boil_body_create(w, &bd, &out_box) == BOIL_OK);

		REQUIRE(boil_water_create(w, make_pos(0.0, 0.0, 0.0), 0.5f, 16u, 16u, 16u, 2.0f, 1000.0f, true, &out_water) == BOIL_OK);

		BoilAtmosphereDesc ad{};
		ad.sea_level_density = 1.225;
		ad.scale_height = 8500.0;
		ad.vacuum_cutoff_altitude = 120000.0;
		ad.ambient_wind = BoilVec3f{2.0f, 0.0f, 0.0f};
		ad.enable_3d_wake_grid = true;
		ad.wake_origin = make_pos(-8.0, -4.0, -8.0);
		ad.wake_cell_size = 1.0f;
		ad.wake_dim = 16u;
		REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);

		REQUIRE(boil_hair_create_grid(w, make_pos(0.0, 4.0, 0.0), 256u, 16u, 0.05f, 0.005f, &out_hair) == BOIL_OK);
	};

	BoilWorld *w_sync = make_gpu_world(false);
	BoilWorld *w_async = make_gpu_world(true);
	CHECK_FALSE(boil_world_get_async_gpu_step(w_sync));
	CHECK(boil_world_get_async_gpu_step(w_async));

	if (boil_world_get_metal_device(w_async) == nullptr) {
		boil_world_destroy(w_sync);
		boil_world_destroy(w_async);
		return;
	}

	BoilHandle water_s{}, hair_s{}, body_s{};
	BoilHandle water_a{}, hair_a{}, body_a{};
	setup_scene(w_sync, water_s, hair_s, body_s);
	setup_scene(w_async, water_a, hair_a, body_a);

	for (int i = 0; i < 20; ++i) {
		REQUIRE(boil_world_step(w_sync, 1.0 / 60.0, 1u) == BOIL_OK);
		REQUIRE(boil_world_step(w_async, 1.0 / 60.0, 1u) == BOIL_OK);
	}

	void *sync_ev = nullptr;
	uint64_t sync_val = 0u;
	REQUIRE(boil_world_get_gpu_sync_event(w_async, &sync_ev, &sync_val) == BOIL_OK);
	REQUIRE(sync_ev != nullptr);
	CHECK(sync_val > 0u);
	REQUIRE(boil_world_set_gpu_read_fence(w_async, sync_ev, sync_val) == BOIL_OK);
	REQUIRE(boil_world_wait_gpu_idle(w_async) == BOIL_OK);

	// Check GPU buffer interop across water (vel + pressure), air wake, and hair SoA channels 0..2
	BoilWaterGridInfo winfo{};
	REQUIRE(boil_water_get_grid_info(w_async, water_a, &winfo) == BOIL_OK);
	REQUIRE(winfo.gpu_3d_ready);
	BoilDomainGpuBufferInfo wvel{}, wpres{};
	REQUIRE(boil_world_get_domain_gpu_buffer(w_async, BOIL_GPU_DOMAIN_WATER_3D_VEL, water_a, 0u, &wvel) == BOIL_OK);
	CHECK(wvel.gpu_ready);
	CHECK(wvel.mtl_buffer_retained != nullptr);
	CHECK(wvel.gpu_address != 0u);
	CHECK(wvel.byte_length > 0u);
	CHECK(wvel.element_format == BOIL_GPU_FMT_F16X4);
	boil_gpu_release_native_object(wvel.mtl_buffer_retained);

	REQUIRE(boil_world_get_domain_gpu_buffer(w_async, BOIL_GPU_DOMAIN_WATER_3D_PRESSURE, water_a, 0u, &wpres) == BOIL_OK);
	CHECK(wpres.gpu_ready);
	CHECK(wpres.mtl_buffer_retained != nullptr);
	CHECK(wpres.element_format == BOIL_GPU_FMT_F16);
	boil_gpu_release_native_object(wpres.mtl_buffer_retained);

	BoilDomainGpuBufferInfo air_buf{};
	REQUIRE(boil_world_get_domain_gpu_buffer(w_async, BOIL_GPU_DOMAIN_AIR_3D_WAKE_VEL, BoilHandle{0u, 0u}, 0u, &air_buf) == BOIL_OK);
	CHECK(air_buf.gpu_ready);
	CHECK(air_buf.mtl_buffer_retained != nullptr);
	CHECK(air_buf.element_format == BOIL_GPU_FMT_F16X4);
	boil_gpu_release_native_object(air_buf.mtl_buffer_retained);

	for (uint32_t ch = 0u; ch < 3u; ++ch) {
		BoilDomainGpuBufferInfo hb{};
		REQUIRE(boil_world_get_domain_gpu_buffer(w_async, BOIL_GPU_DOMAIN_HAIR_POS_SOA, hair_a, ch, &hb) == BOIL_OK);
		CHECK(hb.gpu_ready);
		CHECK(hb.mtl_buffer_retained != nullptr);
		CHECK(hb.element_format == BOIL_GPU_FMT_F32);
		CHECK(hb.alloc_dim_x == 4096u);
		CHECK(hb.channel == ch);
		boil_gpu_release_native_object(hb.mtl_buffer_retained);
	}

	// Zero-alloc hair vertex count probe + readback
	uint32_t hvc = 0u;
	REQUIRE(boil_hair_get_vertices(w_async, hair_a, nullptr, 0u, &hvc) == BOIL_OK);
	REQUIRE(hvc == 4096u);
	std::vector<BoilVec3f> hverts(hvc);
	REQUIRE(boil_hair_get_vertices(w_async, hair_a, hverts.data(), hvc, &hvc) == BOIL_OK);
	CHECK(hvc == 4096u);

	// Sync vs Async GPU determinism proof
	CHECK(boil_world_state_hash(w_sync) == boil_world_state_hash(w_async));
	BoilWaterSample ws_s{}, ws_a{};
	REQUIRE(boil_water_sample(w_sync, water_s, make_pos(0.0, 1.0, 0.0), &ws_s) == BOIL_OK);
	REQUIRE(boil_water_sample(w_async, water_a, make_pos(0.0, 1.0, 0.0), &ws_a) == BOIL_OK);
	CHECK(ws_s.surface_y == doctest::Approx(ws_a.surface_y).epsilon(1e-6));
	CHECK(ws_s.velocity.x == doctest::Approx(ws_a.velocity.x).epsilon(1e-6));
	CHECK(ws_s.velocity.y == doctest::Approx(ws_a.velocity.y).epsilon(1e-6));
	CHECK(ws_s.velocity.z == doctest::Approx(ws_a.velocity.z).epsilon(1e-6));

	boil_world_destroy(w_sync);
	boil_world_destroy(w_async);
}

TEST_CASE("MarsAtmosphereGustsWaterExAndKeplerElements") {
	BoilWorld *w = make_cpu_world();

	// Set up Mars CO2 atmosphere (P0 = 610 Pa, R = 188.9 J/kg*K, T0 = 210 K, gamma = 1.29)
	BoilHandle sph{};
	REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = sph;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 10.0f;
	bd.position = make_pos(0.0, 2.0, 0.0);
	BoilHandle craft{};
	REQUIRE(boil_body_create(w, &bd, &craft) == BOIL_OK);

	BoilAtmosphereDesc ad{};
	ad.sea_level_density = 0.020;
	ad.scale_height = 11100.0;
	ad.vacuum_cutoff_altitude = 120000.0;
	ad.ambient_wind = BoilVec3f{0.0f, 0.0f, 0.0f};
	REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);

	BoilAeroSurfaceExDesc surf = boil_aero_surface_ex_desc_default();
	surf.body = craft;
	surf.area = 2.0f;
	uint32_t surf_idx = 0u;
	REQUIRE(boil_aero_add_surface_ex(w, &surf, &surf_idx) == BOIL_OK);

	// Invalid gas constant rejected
	CHECK(boil_atmosphere_set_gas_and_gusts(w, 610.0, -10.0, 210.0, 1.29, 3.0f, 0.25f, 8u, 0.25f) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_atmosphere_set_gas_and_gusts(w, 610.0, 188.9, 210.0, 1.29, 3.0f, 0.25f, 0u, 0.25f) == BOIL_ERR_INVALID_ARGUMENT);

	REQUIRE(boil_atmosphere_set_gas_and_gusts(w, 610.0, 188.9, 210.0, 1.29, 3.5f, 0.25f, 8u, 0.25f) == BOIL_OK);
	REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);

	// Existing aero surface survived gas/gust update
	BoilAeroSurfaceDiag diag{};
	REQUIRE(boil_aero_get_surface_diag(w, surf_idx, &diag) == BOIL_OK);
	CHECK(diag.valid);

	BoilAirSampleEx air{};
	REQUIRE(boil_air_sample_ex(w, make_pos(0.0, 0.0, 0.0), &air) == BOIL_OK);
	CHECK(air.temperature_k == doctest::Approx(210.0f).epsilon(1e-3));
	CHECK(air.pressure == doctest::Approx(610.0f).epsilon(1e-3));
	const float expected_a = std::sqrt(1.29f * 188.9f * 210.0f);
	CHECK(air.speed_of_sound == doctest::Approx(expected_a).epsilon(1e-3));
	const float gust_mag = std::sqrt(
		air.wind_velocity.x * air.wind_velocity.x +
		air.wind_velocity.y * air.wind_velocity.y +
		air.wind_velocity.z * air.wind_velocity.z);
	CHECK(gust_mag > 0.0f);

	// Extended water creation + absolute pressure_pa sample
	BoilWaterDescEx wd = boil_water_desc_ex_default();
	wd.cell_size = 1.0f;
	wd.dim_x = 16u;
	wd.dim_y = 8u;
	wd.dim_z = 16u;
	wd.surface_y = 2.0f;
	wd.rest_depth = 5.0f;
	wd.viscosity = 0.1f;
	wd.enable_3d_gpu = false;
	wd.auto_added_mass = true;
	BoilHandle water{};
	REQUIRE(boil_water_create_ex(w, &wd, &water) == BOIL_OK);

	BoilWaterSampleEx ws{};
	REQUIRE(boil_water_sample_ex(w, water, make_pos(0.0, 0.0, 0.0), &ws) == BOIL_OK);
	CHECK(ws.submerged);
	CHECK(ws.depth == doctest::Approx(2.0f).epsilon(1e-3));
	CHECK(ws.pressure_pa > 101325.0f);
	CHECK(ws.pressure_pa == doctest::Approx(101325.0f + wd.density * 9.80665f * 2.0f).epsilon(1e-2));

	// Circular orbit Kepler elements
	constexpr double kMu = 3.986004418e14;
	constexpr double kR = 7.0e6;
	const double v_circ = std::sqrt(kMu / kR);
	bd = boil_body_desc_default();
	bd.shape = sph;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 100.0f;
	bd.position = make_pos(kR, 0.0, 0.0);
	bd.linear_velocity = BoilVec3d{0.0, v_circ, 0.0};
	BoilHandle sat{};
	REQUIRE(boil_body_create(w, &bd, &sat) == BOIL_OK);

	BoilKeplerElements el{};
	REQUIRE(boil_orbital_compute_elements(w, sat, make_pos(0.0, 0.0, 0.0), BoilVec3d{0.0, 0.0, 0.0}, kMu, &el) == BOIL_OK);
	CHECK(el.semi_major_axis == doctest::Approx(kR).epsilon(1e-6));
	CHECK(el.eccentricity < 1.0e-6);
	CHECK(el.periapsis_r == doctest::Approx(kR).epsilon(1e-6));
	CHECK(el.apoapsis_r == doctest::Approx(kR).epsilon(1e-6));
	const double expected_t = 2.0 * 3.14159265358979323846 * std::sqrt((kR * kR * kR) / kMu);
	CHECK(el.period_s == doctest::Approx(expected_t).epsilon(1e-6));
	CHECK(el.specific_energy == doctest::Approx(-kMu / (2.0 * kR)).epsilon(1e-6));

	boil_world_destroy(w);
}

TEST_CASE("IncludeSensorsHonoredAcrossAllCppAndC11Queries") {
	boil::WorldDesc wd{};
	wd.enable_metal_gpu = false;
	wd.power_profile = boil::PowerProfile::CpuOnly;
	wd.worker_threads = 1u;
	auto w_res = boil::World::create(wd);
	REQUIRE(w_res.ok());
	boil::World *cw = w_res.value();

	auto sph_res = cw->create_sphere_shape(0.5f);
	REQUIRE(sph_res.ok());
	boil::BodyDesc bd{};
	bd.shape = sph_res.value();
	bd.motion_type = boil::MotionType::Static;
	bd.position = boil::WorldPos::from_meters(2.0, 0.0, 0.0);
	bd.is_sensor = true;
	auto sen_res = cw->create_body(bd);
	REQUIRE(sen_res.ok());

	bd.position = boil::WorldPos::from_meters(5.0, 0.0, 0.0);
	bd.is_sensor = false;
	auto sol_res = cw->create_body(bd);
	REQUIRE(sol_res.ok());

	boil::QueryFilterDesc qf_all{};
	qf_all.include_sensors = true;
	boil::QueryFilterDesc qf_no_sen{};
	qf_no_sen.include_sensors = false;

	// C++ ray_cast
	const auto r_all = cw->ray_cast(boil::WorldPos::from_meters(0.0, 0.0, 0.0), boil::Vec3d{1.0, 0.0, 0.0}, 10.0, qf_all);
	const auto r_no = cw->ray_cast(boil::WorldPos::from_meters(0.0, 0.0, 0.0), boil::Vec3d{1.0, 0.0, 0.0}, 10.0, qf_no_sen);
	REQUIRE(r_all.hit);
	CHECK(r_all.body == sen_res.value());
	REQUIRE(r_no.hit);
	CHECK(r_no.body == sol_res.value());

	// C++ overlap_sphere
	boil::BodyHandle ov[4]{};
	CHECK(cw->overlap_sphere(boil::WorldPos::from_meters(3.5, 0.0, 0.0), 2.5, qf_all, ov) == 2u);
	const uint32_t ov_no = cw->overlap_sphere(boil::WorldPos::from_meters(3.5, 0.0, 0.0), 2.5, qf_no_sen, ov);
	REQUIRE(ov_no == 1u);
	CHECK(ov[0] == sol_res.value());

	// C++ shape_cast_capsule
	const auto sc_all = cw->shape_cast_capsule(
		boil::WorldPos::from_meters(0.0, 0.0, 0.0), boil::Quatd::identity(), 0.25f, 0.25f, boil::Vec3d{10.0, 0.0, 0.0}, qf_all);
	const auto sc_no = cw->shape_cast_capsule(
		boil::WorldPos::from_meters(0.0, 0.0, 0.0), boil::Quatd::identity(), 0.25f, 0.25f, boil::Vec3d{10.0, 0.0, 0.0}, qf_no_sen);
	REQUIRE(sc_all.hit);
	CHECK(sc_all.body == sen_res.value());
	REQUIRE(sc_no.hit);
	CHECK(sc_no.body == sol_res.value());

	// C++ closest_point (probe right next to sensor at x=2.0, farther from solid at x=5.0)
	const auto cp_all = cw->closest_point(boil::WorldPos::from_meters(2.1, 0.0, 0.0), 5.0, qf_all);
	const auto cp_no = cw->closest_point(boil::WorldPos::from_meters(2.1, 0.0, 0.0), 5.0, qf_no_sen);
	REQUIRE(cp_all.hit);
	CHECK(cp_all.body == sen_res.value());
	REQUIRE(cp_no.hit);
	CHECK(cp_no.body == sol_res.value());

	boil::World::destroy(cw);

	// C11 filtered capsule sweep & closest point
	BoilWorld *w = make_cpu_world();
	BoilHandle sph{};
	REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
	BoilBodyDesc cbd = boil_body_desc_default();
	cbd.shape = sph;
	cbd.motion_type = BOIL_MOTION_STATIC;
	cbd.position = make_pos(2.0, 0.0, 0.0);
	BoilHandle c_sen{}, c_sol{};
	REQUIRE(boil_body_create(w, &cbd, &c_sen) == BOIL_OK);
	REQUIRE(boil_body_set_is_sensor(w, c_sen, true) == BOIL_OK);
	cbd.position = make_pos(5.0, 0.0, 0.0);
	REQUIRE(boil_body_create(w, &cbd, &c_sol) == BOIL_OK);

	BoilQueryFilter cf = boil_query_filter_default();
	BoilRayHit csc{};
	REQUIRE(boil_query_shape_cast_capsule_filtered(
		w, make_pos(0.0, 0.0, 0.0), BoilQuatd{0.0, 0.0, 0.0, 1.0}, 0.25f, 0.25f, BoilVec3d{10.0, 0.0, 0.0}, &cf, &csc) == BOIL_OK);
	REQUIRE(csc.hit);
	CHECK(csc.body.index == c_sen.index);

	BoilOverlapHit ccp{};
	bool found = false;
	REQUIRE(boil_query_closest_point_filtered(w, make_pos(2.1, 0.0, 0.0), 5.0, &cf, &ccp, &found) == BOIL_OK);
	REQUIRE(found);
	CHECK(ccp.body.index == c_sen.index);

	cf.include_sensors = false;
	REQUIRE(boil_query_shape_cast_capsule_filtered(
		w, make_pos(0.0, 0.0, 0.0), BoilQuatd{0.0, 0.0, 0.0, 1.0}, 0.25f, 0.25f, BoilVec3d{10.0, 0.0, 0.0}, &cf, &csc) == BOIL_OK);
	REQUIRE(csc.hit);
	CHECK(csc.body.index == c_sol.index);

	REQUIRE(boil_query_closest_point_filtered(w, make_pos(2.1, 0.0, 0.0), 5.0, &cf, &ccp, &found) == BOIL_OK);
	REQUIRE(found);
	CHECK(ccp.body.index == c_sol.index);

	boil_world_destroy(w);
}

TEST_CASE("ExternalReadFenceNonBlockingGpuWaitAndAirWakeGuard") {
	auto rt_res = boil::gpu::MetalRuntime::create();
	auto ext_res = boil::gpu::MetalRuntime::create();
	if (!rt_res.ok() || !ext_res.ok()) {
		if (rt_res.ok()) boil::gpu::MetalRuntime::destroy(rt_res.value());
		if (ext_res.ok()) boil::gpu::MetalRuntime::destroy(ext_res.value());
		return;
	}
	boil::gpu::MetalRuntime *rt = rt_res.value();
	boil::gpu::MetalRuntime *ext_rt = ext_res.value();
	if (!rt->using_metal4_path() || !ext_rt->using_metal4_path()) {
		boil::gpu::MetalRuntime::destroy(rt);
		boil::gpu::MetalRuntime::destroy(ext_rt);
		return;
	}

	constexpr const char *kIncMsl = R"(
		#include <metal_stdlib>
		using namespace metal;
		kernel void boil_test_inc(device uint *buf [[buffer(0)]], uint id [[thread_position_in_grid]]) {
			if (id == 0) { buf[0] += 1; }
		}
	)";
	REQUIRE(rt->load_library_from_source(kIncMsl).ok());
	REQUIRE(ext_rt->load_library_from_source(kIncMsl).ok());
	auto pso = rt->create_pipeline("boil_test_inc");
	auto ext_pso = ext_rt->create_pipeline("boil_test_inc");
	REQUIRE(pso.ok());
	REQUIRE(ext_pso.ok());

	auto buf_priv = rt->create_shared_buffer(sizeof(uint32_t));
	auto buf_exp = rt->create_shared_buffer(sizeof(uint32_t));
	auto buf_ext = ext_rt->create_shared_buffer(sizeof(uint32_t));
	REQUIRE(buf_priv.ok());
	REQUIRE(buf_exp.ok());
	REQUIRE(buf_ext.ok());
	*static_cast<uint32_t *>(rt->buffer_contents(buf_priv.value())) = 0u;
	*static_cast<uint32_t *>(rt->buffer_contents(buf_exp.value())) = 0u;
	*static_cast<uint32_t *>(ext_rt->buffer_contents(buf_ext.value())) = 0u;

	uint64_t addr = 0u, len = 0u, aid = 0u;
	void *retained = rt->retain_native_buffer(buf_exp.value(), &addr, &len, &aid);
	REQUIRE(retained != nullptr);

	auto signal_ext_async = [&](uint64_t delay_ms) {
		return std::thread([=]() {
			std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
			boil::gpu::BufferBinding b{0u, buf_ext.value(), 0u};
			boil::gpu::DispatchDesc d{};
			d.pipeline = ext_pso.value();
			d.buffers = &b;
			d.buffer_count = 1u;
			(void)ext_rt->dispatch_batch_sync(&d, 1u);
		});
	};

	void *ext_ev = ext_rt->native_sync_event_unretained();
	REQUIRE(ext_ev != nullptr);
	rt->set_external_read_fence(ext_ev, 1u);

	// 1. wait_pending_async_only, unexported mutable buffer_contents, and const buffer_contents MUST NOT stall on ext_ev.
	const auto t0 = std::chrono::steady_clock::now();
	REQUIRE(rt->wait_pending_async_only().ok());
	REQUIRE(rt->buffer_contents(buf_priv.value()) != nullptr);
	REQUIRE(static_cast<const boil::gpu::MetalRuntime *>(rt)->buffer_contents(buf_exp.value()) != nullptr);
	const auto non_stall_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
	CHECK(non_stall_ms < 50);

	// 2. Async GPU dispatch issues [mtl4_queue waitForEvent:ext_ev value:1] on GPU without CPU blocking!
	rt->begin_deferred_batch();
	boil::gpu::BufferBinding b_priv{0u, buf_priv.value(), 0u};
	boil::gpu::DispatchDesc d_priv{};
	d_priv.pipeline = pso.value();
	d_priv.buffers = &b_priv;
	d_priv.buffer_count = 1u;
	REQUIRE(rt->dispatch_batch_sync(&d_priv, 1u).ok());
	const auto t_sub = std::chrono::steady_clock::now();
	auto sig_res = rt->flush_deferred_batch_async();
	const auto sub_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_sub).count();
	REQUIRE(sig_res.ok());
	CHECK(sub_ms < 50);
	CHECK(rt->external_read_gpu_wait_count() == 1u);
	CHECK(rt->external_read_gpu_waited_value() == 1u);
	CHECK(rt->has_pending_async());
	CHECK(ext_rt->last_signaled_sync_value() == 0u);

	// Signal ext_ev = 1 from another thread and verify Boil's queued dispatch unblocks and runs.
	std::thread sig1 = signal_ext_async(50);
	REQUIRE(rt->wait_pending_async().ok());
	sig1.join();
	CHECK(*static_cast<uint32_t *>(rt->buffer_contents(buf_priv.value())) == 1u);
	boil::gpu::MetalRuntime::release_native_object(retained);

	// 3. AirWakeGrid::clear() and set_origin() safely wait on external_read_fence for exported wake buffers.
	boil::fluid::AirWakeGrid wake;
	boil::fluid::AirWakeGridDesc wdesc{};
	wdesc.nx = 8u;
	wdesc.ny = 8u;
	wdesc.nz = 8u;
	wdesc.cell_size = 1.0f;
	REQUIRE(wake.init(wdesc, rt, BOIL_TEST_METALLIB_PATH).ok());
	REQUIRE(wake.has_gpu_pipeline());

	void *wake_ret1 = rt->retain_native_buffer(wake.gpu_active_vel_buffer(), &addr, &len, &aid);
	REQUIRE(wake_ret1 != nullptr);
	rt->set_external_read_fence(ext_ev, 2u);
	std::thread sig2 = signal_ext_async(50);
	const auto tc0 = std::chrono::steady_clock::now();
	wake.clear();
	const auto clear_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - tc0).count();
	sig2.join();
	CHECK(clear_ms >= 35);
	CHECK(ext_rt->last_signaled_sync_value() == 2u);
	boil::gpu::MetalRuntime::release_native_object(wake_ret1);

	void *wake_ret2 = rt->retain_native_buffer(wake.gpu_active_vel_buffer(), &addr, &len, &aid);
	REQUIRE(wake_ret2 != nullptr);
	rt->set_external_read_fence(ext_ev, 3u);
	std::thread sig3 = signal_ext_async(50);
	const auto ts0 = std::chrono::steady_clock::now();
	wake.set_origin(boil::matter::SpacePos::from_cell_and_local(0, 0, 0, 2.0, 0.0, 0.0));
	const auto scroll_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - ts0).count();
	sig3.join();
	CHECK(scroll_ms >= 35);
	CHECK(ext_rt->last_signaled_sync_value() == 3u);
	boil::gpu::MetalRuntime::release_native_object(wake_ret2);

	wake.shutdown();
	rt->destroy_buffer(buf_priv.value());
	rt->destroy_buffer(buf_exp.value());
	ext_rt->destroy_buffer(buf_ext.value());
	boil::gpu::MetalRuntime::destroy(rt);
	boil::gpu::MetalRuntime::destroy(ext_rt);
}

} // TEST_SUITE("L7_C_API_EXT")

// Boil Physics Engine — Layer 7 C11 ABI v2 Wave 2A Parity & Metal 4 GPU Interop Tests
// SPDX-License-Identifier: MIT

#include <boil/boil.hpp>
#include <boil/boil_c.h>
#include "L0_core/xxh3.hpp"
#include "L1_substrate/metal_runtime.hpp"
#include "L4_spatial/narrowphase_batch.hpp"
#include "L5_domains/fluid/air_wake_grid.hpp"
#include "L6_world/step_pipeline.hpp"
#include "L6_world/world_impl.hpp"
#include "doctest.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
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

TEST_CASE("TrackA_CachedBufferMultiFenceAndAirWakeCpuFallback") {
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
		kernel void boil_test_noop(device uint *buf [[buffer(0)]], uint id [[thread_position_in_grid]]) {
			if (id == 0) { buf[0] += 1; }
		}
	)";
	REQUIRE(ext_rt->load_library_from_source(kIncMsl).ok());
	auto ext_pso = ext_rt->create_pipeline("boil_test_noop");
	REQUIRE(ext_pso.ok());
	auto buf_ext = ext_rt->create_shared_buffer(sizeof(uint32_t));
	REQUIRE(buf_ext.ok());
	*static_cast<uint32_t *>(ext_rt->buffer_contents(buf_ext.value())) = 0u;
	void *ext_ev = ext_rt->native_sync_event_unretained();
	REQUIRE(ext_ev != nullptr);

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

	// 1. Cached MTLBuffer retained ONCE across 2 consecutive set_external_read_fence updates.
	auto cached = rt->create_shared_buffer(sizeof(uint32_t));
	REQUIRE(cached.ok());
	uint64_t addr = 0u, len = 0u, aid = 0u;
	void *ret_cached = rt->retain_native_buffer(cached.value(), &addr, &len, &aid);
	REQUIRE(ret_cached != nullptr);

	rt->set_external_read_fence(ext_ev, 1u);
	std::thread s1 = signal_ext_async(50);
	const auto t1 = std::chrono::steady_clock::now();
	rt->wait_if_buffer_externally_read(cached.value());
	const auto w1_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t1).count();
	s1.join();
	CHECK(w1_ms >= 35);
	CHECK(ext_rt->last_signaled_sync_value() == 1u);

	// Frame 2: do NOT call retain_native_buffer again — externally_exported MUST still be true!
	rt->set_external_read_fence(ext_ev, 2u);
	std::thread s2 = signal_ext_async(50);
	const auto t2 = std::chrono::steady_clock::now();
	rt->wait_if_buffer_externally_read(cached.value());
	const auto w2_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t2).count();
	s2.join();
	CHECK(w2_ms >= 35);
	CHECK(ext_rt->last_signaled_sync_value() == 2u);

	// O(1) immediate return when no new external fence is pending.
	const auto t3 = std::chrono::steady_clock::now();
	rt->wait_if_buffer_externally_read(cached.value());
	const auto w3_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t3).count();
	CHECK(w3_ms < 20);
	boil::gpu::MetalRuntime::release_native_object(ret_cached);
	rt->destroy_buffer(cached.value());

	// 2. AirWakeGrid CPU fallback waits on external_read_fence before mutating m_gpu_vel_ptr[0..1],
	//    and sample()/measure_divergence() complete cleanly after async GPU work.
	boil::fluid::AirWakeGrid wake;
	boil::fluid::AirWakeGridDesc wdesc{};
	wdesc.nx = 8u;
	wdesc.ny = 8u;
	wdesc.nz = 8u;
	wdesc.cell_size = 1.0f;
	wdesc.wake_viscosity = 0.05f;
	REQUIRE(wake.init(wdesc, rt, BOIL_TEST_METALLIB_PATH).ok());
	REQUIRE(wake.has_gpu_pipeline());
	wake.inject_velocity_impulse(
		boil::matter::SpacePos::from_cell_and_local(0, 0, 0, 4.0, 4.0, 4.0),
		boil::math::SimdVec3(3.0f, 0.0f, 0.0f), 2.0f);

	void *wake_ret = rt->retain_native_buffer(wake.gpu_active_vel_buffer(), &addr, &len, &aid);
	REQUIRE(wake_ret != nullptr);
	rt->set_external_read_fence(ext_ev, 3u);
	std::thread s3 = signal_ext_async(50);
	boil::substrate::AdaptiveBudget cpu_budget{};
	cpu_budget.allow_gpu_offload = false;
	cpu_budget.fluid_grid_max_dim = 8u;
	const auto tw0 = std::chrono::steady_clock::now();
	REQUIRE(wake.step(1.0 / 60.0, boil::math::SimdVec3(1.0f, 0.0f, 0.0f), cpu_budget).ok());
	const auto cpu_fb_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - tw0).count();
	s3.join();
	CHECK(cpu_fb_ms >= 35);
	CHECK(ext_rt->last_signaled_sync_value() == 3u);
	CHECK_FALSE(wake.using_gpu_path());
	const boil::math::SimdVec3 v_smp = wake.sample(boil::matter::SpacePos::from_cell_and_local(0, 0, 0, 4.0, 4.0, 4.0));
	CHECK(std::isfinite(v_smp.x()));
	float pre_div = 0.0f, post_div = 0.0f;
	wake.measure_divergence(pre_div, post_div);
	CHECK(std::isfinite(post_div));
	boil::gpu::MetalRuntime::release_native_object(wake_ret);

	wake.shutdown();
	ext_rt->destroy_buffer(buf_ext.value());
	boil::gpu::MetalRuntime::destroy(rt);
	boil::gpu::MetalRuntime::destroy(ext_rt);
}

TEST_CASE("TrackA_OffCenterCompoundSnapshotAndDampingPreservation") {
	// 1. Off-center Compound shifts snapshot_render_instances position_rel by local_bounds.center() (rotated by body_rot).
	BoilWorld *w = make_cpu_world();
	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box) == BOIL_OK);
	BoilCompoundChildDesc child{};
	child.shape = box;
	child.local_pos = BoilVec3f{3.0f, 1.0f, 0.0f};
	child.local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f};
	child.local_scale = BoilVec3f{1.0f, 1.0f, 1.0f};
	BoilHandle comp{};
	REQUIRE(boil_shape_create_compound(w, &child, 1u, &comp) == BOIL_OK);

	constexpr double kInvSqrt2 = 0.70710678118654752440;
	BoilBodyDesc bd = boil_body_desc_default();
	bd.motion_type = BOIL_MOTION_STATIC;
	bd.shape = comp;
	bd.position = make_pos(2.0, 0.0, 0.0);
	bd.rotation = BoilQuatd{0.0, kInvSqrt2, 0.0, kInvSqrt2}; // +90 deg around +Y: (3, 1, 0) -> (0, 1, -3)
	BoilHandle b_comp{};
	REQUIRE(boil_body_create(w, &bd, &b_comp) == BOIL_OK);

	uint32_t cnt = 0u;
	BoilBodyRenderInstance inst{};
	REQUIRE(boil_world_snapshot_render_instances(w, make_pos(0.0, 0.0, 0.0), false, &inst, 1u, &cnt) == BOIL_OK);
	REQUIRE(cnt == 1u);
	CHECK(inst.position_rel.x == doctest::Approx(2.0f).epsilon(1e-4));
	CHECK(inst.position_rel.y == doctest::Approx(1.0f).epsilon(1e-4));
	CHECK(inst.position_rel.z == doctest::Approx(-3.0f).epsilon(1e-4));
	CHECK(inst.half_extents.x == doctest::Approx(0.5f).epsilon(1e-4));
	CHECK(inst.half_extents.y == doctest::Approx(0.5f).epsilon(1e-4));
	CHECK(inst.half_extents.z == doctest::Approx(0.5f).epsilon(1e-4));
	boil_world_destroy(w);

	// 2. Dynamic -> Kinematic -> Dynamic preserves linear & angular damping.
	boil::WorldDesc wd{};
	wd.enable_metal_gpu = false;
	wd.power_profile = boil::PowerProfile::CpuOnly;
	wd.worker_threads = 1u;
	wd.uniform_gravity = {0.0, 0.0, 0.0};
	auto core_res = boil::world::create_world_core(wd);
	REQUIRE(core_res.ok());
	boil::world::WorldCore *core = core_res.value();
	const auto sph = core->shapes.add_primitive(boil::geom::ConvexPrimitive::make_sphere(0.5f)).value();
	boil::matter::BodyCreateDesc mbd{};
	mbd.shape = sph;
	mbd.motion_type = boil::matter::MotionType::Dynamic;
	mbd.mass = 2.0f;
	mbd.inertia_diag = {1.0f, 1.0f, 1.0f};
	mbd.linear_damping = 0.75f;
	mbd.angular_damping = 0.45f;
	mbd.linear_velocity = {10.0, 0.0, 0.0};
	mbd.angular_velocity = {0.0, 4.0, 0.0};
	const auto bh = core->bodies.create(mbd).value();
	const uint32_t slot = core->bodies.slot_of(bh);
	CHECK(core->bodies.linear_dampings()[slot] == doctest::Approx(0.75f));
	CHECK(core->bodies.angular_dampings()[slot] == doctest::Approx(0.45f));

	REQUIRE(core->bodies.set_motion_type(bh, boil::matter::MotionType::Kinematic).ok());
	CHECK(core->bodies.linear_dampings()[slot] == doctest::Approx(0.75f));
	CHECK(core->bodies.angular_dampings()[slot] == doctest::Approx(0.45f));

	REQUIRE(core->bodies.set_motion_type(bh, boil::matter::MotionType::Dynamic, 2.0f, {1.0f, 1.0f, 1.0f}).ok());
	CHECK(core->bodies.linear_dampings()[slot] == doctest::Approx(0.75f));
	CHECK(core->bodies.angular_dampings()[slot] == doctest::Approx(0.45f));

	// Verify restored damping actually decays velocity during stepping.
	REQUIRE(boil::world::run_step(*core, 0.5, 1u).ok());
	CHECK(core->bodies.linear_velocities()[slot].x() == doctest::Approx(10.0 * std::exp(-0.75 * 0.5)).epsilon(1e-4));
	CHECK(core->bodies.angular_velocities()[slot].y() == doctest::Approx(4.0 * std::exp(-0.45 * 0.5)).epsilon(1e-4));
	boil::world::destroy_world_core(core);
}

TEST_CASE("TrackA_CheckpointV5Met1RewindTornClothGravityWindDeflectionsAndBodyOverrides") {
	boil::WorldDesc wd{};
	wd.enable_metal_gpu = false;
	wd.power_profile = boil::PowerProfile::CpuOnly;
	wd.worker_threads = 1u;
	wd.uniform_gravity = {0.0, 0.0, 0.0};
	auto core_res = boil::world::create_world_core(wd);
	REQUIRE(core_res.ok());
	boil::world::WorldCore *core = core_res.value();

	// Shapes & body with runtime overrides (will flip shape, motion_type, group/subgroup, sensor, solver overrides).
	const auto box_a = core->shapes.add_primitive(boil::geom::ConvexPrimitive::make_box({0.5f, 0.5f, 0.5f}, 0.01f)).value();
	const auto sph_b = core->shapes.add_primitive(boil::geom::ConvexPrimitive::make_sphere(0.75f)).value();
	boil::BodyDesc bd{};
	bd.shape = box_a;
	bd.motion_type = boil::MotionType::Dynamic;
	bd.mass = 2.0f;
	bd.inertia_diag = {1.0f, 1.0f, 1.0f};
	bd.position = boil::WorldPos::from_meters(0.0, 1.0, 0.0);
	bd.collision_group = 11u;
	bd.collision_subgroup = 22u;
	bd.is_sensor = true;
	bd.min_velocity_iters = 12u;
	bd.min_position_iters = 6u;
	bd.min_substeps = 3u;
	const auto bh = boil::world::core_create_body(*core, bd).value();

	// Gravity source
	boil::matter::GravitySource gs{};
	gs.center = boil::matter::SpacePos::from_cell_and_local(0, 0, 0, 5.0, 0.0, 0.0);
	gs.mu_gm = 1.0e4;
	gs.active = true;
	const uint32_t gid = core->gravity.add_source(gs).value();

	// Atmosphere + ambient wind + aero surface deflection
	boil::AtmosphereDesc ad{};
	ad.sea_level_density = 1.225;
	ad.ambient_wind = {4.0f, -1.0f, 2.0f};
	REQUIRE(boil::world::core_set_atmosphere(*core, ad).ok());
	boil::AeroSurfaceDesc aero{};
	aero.body = bh;
	aero.area = 1.5f;
	aero.control_deflection_rad = 0.25f;
	const uint32_t aero_idx = boil::world::core_add_aero_surface_ex(*core, aero).value();

	// Water + hydro surface deflection
	boil::WaterDesc water_d{};
	water_d.dim_x = 16u;
	water_d.dim_y = 8u;
	water_d.dim_z = 16u;
	water_d.surface_y = 0.0f;
	water_d.enable_3d_gpu = false;
	const auto wh = boil::world::core_create_water_volume(*core, water_d).value();
	boil::fluid::HydroSurface hs{};
	hs.body = bh;
	hs.spec.area = 1.0f;
	hs.spec.control_deflection_rad = -0.3f;
	const uint32_t hydro_idx = core->waters.find(wh)->add_hydro_surface(hs).value();

	// Tearable cloth (starts with 0 torn edges at checkpoint time)
	const auto sb = boil::world::core_create_cloth_grid(
		*core, boil::WorldPos::from_meters(0.0, 4.0, 0.0), 4u, 4u, 0.5f, 1.0f, true, false).value();
	REQUIRE(boil::world::core_set_soft_body_tear_strain(*core, sb, 0.05f).ok());
	REQUIRE(boil::world::core_soft_body_torn_edge_count(*core, sb) == 0u);

	// Export BCK1 v5 + MET1 checkpoint before mutating everything & tearing cloth.
	const uint32_t ck_sz = boil::world::core_export_checkpoint(*core, {}).value();
	std::vector<uint8_t> ck(ck_sz);
	REQUIRE(boil::world::core_export_checkpoint(*core, ck).value() == ck_sz);

	// Mutate runtime state across every MET1 section + tear the cloth!
	REQUIRE(core->gravity.set_source_center(gid, boil::matter::SpacePos::from_cell_and_local(0, 0, 0, -50.0, 10.0, 0.0)).ok());
	REQUIRE(core->gravity.set_source_active(gid, false).ok());
	core->air.set_ambient_wind({-9.0f, 3.0f, -7.0f});
	REQUIRE(core->air.set_aero_surface_deflection(aero_idx, -0.9f));
	REQUIRE(core->waters.find(wh)->set_hydro_surface_deflection(hydro_idx, 0.8f));
	REQUIRE(core->bodies.set_motion_type(bh, boil::matter::MotionType::Static).ok());
	REQUIRE(core->bodies.set_shape(bh, sph_b));
	REQUIRE(core->bodies.set_collision_group_subgroup(bh, 99u, 88u));
	REQUIRE(core->bodies.set_is_sensor(bh, false));
	REQUIRE(core->bodies.set_solver_overrides(bh, 1u, 1u, 1u));
	REQUIRE(boil::world::core_apply_soft_body_impulse(*core, sb, 13u, {0.0f, -40.0f, 0.0f}).ok());
	REQUIRE(boil::world::core_apply_soft_body_impulse(*core, sb, 14u, {0.0f, -40.0f, 0.0f}).ok());
	for (int i = 0; i < 6; ++i) REQUIRE(boil::world::run_step(*core, 1.0 / 60.0, 1u).ok());
	REQUIRE(boil::world::core_soft_body_torn_edge_count(*core, sb) > 0u);

	// Rewind from checkpoint: verify every single MET1 field is restored cleanly!
	REQUIRE(boil::world::core_import_checkpoint(*core, ck).ok());
	CHECK(boil::world::core_soft_body_torn_edge_count(*core, sb) == 0u);
	for (const auto &e : core->soft_bodies.find(sb)->edges()) CHECK_FALSE(e.torn);

	const auto gs_rest = core->gravity.source(gid).value();
	CHECK(gs_rest.center.lx == doctest::Approx(5.0));
	CHECK(gs_rest.active);

	const auto wind_rest = core->air.atmosphere().ambient_wind;
	CHECK(wind_rest.x() == doctest::Approx(4.0f));
	CHECK(wind_rest.y() == doctest::Approx(-1.0f));
	CHECK(wind_rest.z() == doctest::Approx(2.0f));
	CHECK(core->air.aero_surfaces()[aero_idx].control_deflection_rad == doctest::Approx(0.25f));
	CHECK(core->waters.find(wh)->hydro_surface_deflection(hydro_idx) == doctest::Approx(-0.3f));

	const uint32_t slot = core->bodies.slot_of(bh);
	CHECK(core->bodies.motion_types()[slot] == static_cast<uint8_t>(boil::matter::MotionType::Dynamic));
	CHECK(core->bodies.active_flags()[slot] == 1u);
	CHECK(core->bodies.shapes()[slot] == box_a);
	CHECK(core->bodies.collision_groups()[slot] == 11u);
	CHECK(core->bodies.collision_subgroups()[slot] == 22u);
	CHECK(core->bodies.is_sensor_flags()[slot] == 1u);
	CHECK(core->bodies.solver_overrides()[slot] == boil::matter::BodyStore::pack_solver_overrides(12u, 6u, 3u));

	// Verify backward-compat: strip optional MET1 trailer from v5 checkpoint and confirm it still imports cleanly!
	constexpr uint32_t kExtMetaMagic = 0x4D455431u;
	std::size_t meta_off = 0u;
	for (std::size_t i = 64u; i + 4u <= ck.size(); ++i) {
		uint32_t m = 0u;
		std::memcpy(&m, ck.data() + i, 4u);
		if (m == kExtMetaMagic) { meta_off = i; break; }
	}
	REQUIRE(meta_off >= 64u);
	std::vector<uint8_t> ck_nometa(ck.begin(), ck.begin() + static_cast<std::ptrdiff_t>(meta_off));
	const uint64_t new_pay = ck_nometa.size() - 64u;
	const uint32_t pay_lo = static_cast<uint32_t>(new_pay & 0xFFFFFFFFull);
	const uint32_t rsv = static_cast<uint32_t>((new_pay >> 32u) & 0xFFFFu);
	const uint64_t cs = boil::core::xxh3_64(std::span<const uint8_t>(ck_nometa.data() + 64u, static_cast<std::size_t>(new_pay)));
	std::memcpy(ck_nometa.data() + 8u, &pay_lo, 4u);
	std::memcpy(ck_nometa.data() + 12u, &cs, 8u);
	std::memcpy(ck_nometa.data() + 60u, &rsv, 4u);
	REQUIRE(boil::world::core_import_checkpoint(*core, ck_nometa).ok());

	boil::world::destroy_world_core(core);
}

TEST_CASE("FirstPrinciples_OpenDuctAirBreathingAndWakeMomentum") {
	auto setup_airframe = [](BoilWorld *w, BoilHandle &out_body) {
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		BoilAtmosphereDesc ad{};
		ad.sea_level_density = 1.225;
		ad.scale_height = 8500.0;
		ad.vacuum_cutoff_altitude = 120000.0;
		ad.ambient_wind = BoilVec3f{0.0f, 0.0f, 0.0f};
		ad.enable_3d_wake_grid = true;
		ad.wake_origin = make_pos(-16.0, -8.0, -16.0);
		ad.wake_cell_size = 2.0f;
		ad.wake_dim = 16u;
		REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);

		BoilHandle box{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{1.0f, 0.5f, 2.0f}, 0.02f, &box) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = box;
		bd.motion_type = BOIL_MOTION_DYNAMIC;
		bd.mass = 1000.0f;
		bd.inertia_diag = BoilVec3f{500.0f, 800.0f, 500.0f};
		bd.linear_damping = 0.0f;
		bd.angular_damping = 0.0f;
		bd.position = make_pos(0.0, 0.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &out_body) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, out_body, false) == BOIL_OK);
	};

	auto make_balanced_cpu_world = []() {
		BoilWorldDesc desc = boil_world_desc_default();
		desc.enable_metal_gpu = false;
		desc.power_profile = BOIL_POWER_BALANCED;
		desc.worker_threads = 1u;
		BoilWorld *w = nullptr;
		REQUIRE(boil_world_create(&desc, &w) == BOIL_OK);
		REQUIRE(w != nullptr);
		return w;
	};
	BoilWorld *w1 = make_balanced_cpu_world();
	BoilWorld *w4 = make_balanced_cpu_world();
	BoilHandle b1{}, b4{}, static_b{};
	setup_airframe(w1, b1);
	setup_airframe(w4, b4);

	BoilHandle sph{};
	REQUIRE(boil_shape_create_sphere(w1, 0.5f, &sph) == BOIL_OK);
	BoilBodyDesc sbd = boil_body_desc_default();
	sbd.shape = sph;
	sbd.motion_type = BOIL_MOTION_STATIC;
	sbd.position = make_pos(50.0, 0.0, 0.0);
	REQUIRE(boil_body_create(w1, &sbd, &static_b) == BOIL_OK);

	// Error handling checks
	const BoilHandle bad_h{0xFFFFu, 99u};
	const BoilVec3d thrust{10000.0, 0.0, 0.0};
	const BoilVec3d nacelle_off{0.0, -1.5, 0.0}; // underwing nacelle: r x F = (0,-1.5,0) x (10000,0,0) = (0,0,+15000) N*m
	CHECK(boil_body_apply_force_at_offset(w1, bad_h, thrust, nacelle_off) == BOIL_ERR_INVALID_HANDLE);
	CHECK(boil_body_apply_force_at_offset(w1, static_b, thrust, nacelle_off) == BOIL_ERR_INVALID_STATE);
	CHECK(boil_body_apply_force_at_offset(w1, b1, BoilVec3d{NAN, 0.0, 0.0}, nacelle_off) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_body_apply_force_at_offset(w1, b1, thrust, BoilVec3d{0.0, INFINITY, 0.0}) == BOIL_ERR_INVALID_ARGUMENT);

	// Exact linear + angular acceleration and multi-substep invariance
	constexpr double dt = 0.05;
	REQUIRE(boil_body_apply_force_at_offset(w1, b1, thrust, nacelle_off) == BOIL_OK);
	REQUIRE(boil_body_apply_force_at_offset(w4, b4, thrust, nacelle_off) == BOIL_OK);
	REQUIRE(boil_world_step(w1, dt, 1u) == BOIL_OK);
	REQUIRE(boil_world_step(w4, dt, 4u) == BOIL_OK);

	BoilVec3d lv1{}, av1{}, lv4{}, av4{};
	REQUIRE(boil_body_get_velocity(w1, b1, &lv1, &av1) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w4, b4, &lv4, &av4) == BOIL_OK);
	// a_x = 10000 / 1000 = 10 m/s^2 -> dv_x = 0.5 m/s; alpha_z = 15000 / 500 = 30 rad/s^2 -> dw_z = 1.5 rad/s (minus tiny aero drag)
	CHECK(lv1.x == doctest::Approx(0.5).epsilon(5e-3));
	CHECK(av1.z == doctest::Approx(1.5).epsilon(5e-3));
	CHECK(lv4.x == doctest::Approx(lv1.x).epsilon(1e-2));
	CHECK(av4.z == doctest::Approx(av1.z).epsilon(1e-2));

	// Wake grid validation, momentum + impulse injection, and integer-cell origin scrolling preservation
	CHECK(boil_air_inject_wake_momentum(w1, make_pos(0.0, 0.0, 0.0), BoilVec3f{-200.0f, 0.0f, 0.0f}, 0.0f, 4.0f) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_air_inject_wake_impulse(w1, make_pos(0.0, 0.0, 0.0), BoilVec3f{-5.0f, 0.0f, 0.0f}, -1.0f) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_air_set_wake_origin(w1, make_pos(NAN, 0.0, 0.0)) == BOIL_ERR_INVALID_ARGUMENT);

	const BoilWorldPos exhaust_pt = make_pos(0.0, 0.0, 0.0);
	REQUIRE(boil_air_inject_wake_momentum(w1, exhaust_pt, BoilVec3f{-2000.0f, 0.0f, 0.0f}, 1.225f, 4.0f) == BOIL_OK);
	REQUIRE(boil_air_inject_wake_impulse(w1, exhaust_pt, BoilVec3f{-6.0f, 0.0f, 0.0f}, 4.0f) == BOIL_OK);

	BoilAirSampleEx smp_before{};
	REQUIRE(boil_air_sample_ex(w1, exhaust_pt, &smp_before) == BOIL_OK);
	CHECK(smp_before.wind_velocity.x < -5.0f);

	REQUIRE(boil_air_set_wake_origin(w1, make_pos(-12.0, -8.0, -16.0)) == BOIL_OK); // +4.0 m (+2 cells) in X
	BoilAirSampleEx smp_after{};
	REQUIRE(boil_air_sample_ex(w1, exhaust_pt, &smp_after) == BOIL_OK);
	CHECK(smp_after.wind_velocity.x == doctest::Approx(smp_before.wind_velocity.x).epsilon(1e-2));

	// Missing atmosphere returns BOIL_ERR_INVALID_STATE
	BoilWorld *w_vac = make_cpu_world();
	CHECK(boil_air_set_wake_origin(w_vac, make_pos(0.0, 0.0, 0.0)) == BOIL_ERR_INVALID_STATE);
	CHECK(boil_air_inject_wake_impulse(w_vac, exhaust_pt, BoilVec3f{1.0f, 0.0f, 0.0f}, 2.0f) == BOIL_ERR_INVALID_STATE);
	CHECK(boil_air_inject_wake_momentum(w_vac, exhaust_pt, BoilVec3f{1.0f, 0.0f, 0.0f}, 1.2f, 2.0f) == BOIL_ERR_INVALID_STATE);
	BoilAeroSurfaceExDesc dummy = boil_aero_surface_ex_desc_default();
	CHECK(boil_aero_set_surface(w_vac, 0u, &dummy) == BOIL_ERR_INVALID_STATE);
	CHECK(boil_aero_deactivate_surface(w_vac, 0u) == BOIL_ERR_INVALID_STATE);
	boil_world_destroy(w_vac);

	boil_world_destroy(w1);
	boil_world_destroy(w4);
}

TEST_CASE("FirstPrinciples_AeroSurfaceMutationAndDeactivation") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
	BoilAtmosphereDesc ad{};
	ad.sea_level_density = 1.225;
	ad.scale_height = 8500.0;
	ad.vacuum_cutoff_altitude = 120000.0;
	ad.ambient_wind = BoilVec3f{0.0f, 0.0f, 0.0f};
	REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);

	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{1.0f, 0.1f, 2.0f}, 0.01f, &box) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = box;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 200.0f;
	bd.inertia_diag = BoilVec3f{100.0f, 200.0f, 100.0f};
	bd.linear_damping = 0.0f;
	bd.angular_damping = 0.0f;
	bd.position = make_pos(0.0, 10.0, 0.0);
	bd.linear_velocity = BoilVec3d{40.0, 0.0, 0.0};
	// Positive pitch (+8 deg around +Z rotates +X nose up toward +Y)
	const double half_aoa = 0.5 * (8.0 * 3.14159265358979323846 / 180.0);
	bd.rotation = BoilQuatd{0.0, 0.0, std::sin(half_aoa), std::cos(half_aoa)};
	BoilHandle wing{};
	REQUIRE(boil_body_create(w, &bd, &wing) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, wing, false) == BOIL_OK);

	BoilAeroSurfaceExDesc surf = boil_aero_surface_ex_desc_default();
	surf.body = wing;
	surf.area = 2.0f;
	uint32_t surf_idx = 0u;
	REQUIRE(boil_aero_add_surface_ex(w, &surf, &surf_idx) == BOIL_OK);

	// Out-of-range and invalid-argument checks
	CHECK(boil_aero_set_surface(w, surf_idx + 1u, &surf) == BOIL_ERR_OUT_OF_CAPACITY);
	CHECK(boil_aero_deactivate_surface(w, surf_idx + 1u) == BOIL_ERR_OUT_OF_CAPACITY);

	REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	BoilAeroSurfaceDiag diag1{};
	REQUIRE(boil_aero_get_surface_diag(w, surf_idx, &diag1) == BOIL_OK);
	REQUIRE(diag1.valid);
	CHECK(diag1.lift_world.y > 0.0);

	// Double surface area and verify lift increases > 1.5x
	surf.area = 4.0f;
	REQUIRE(boil_aero_set_surface(w, surf_idx, &surf) == BOIL_OK);
	REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	BoilAeroSurfaceDiag diag2{};
	REQUIRE(boil_aero_get_surface_diag(w, surf_idx, &diag2) == BOIL_OK);
	REQUIRE(diag2.valid);
	CHECK(diag2.lift_world.y > 1.5 * diag1.lift_world.y);

	// Deactivate surface and step 3 times: must remain deactivated (aero_meta updated) and impart zero lift
	REQUIRE(boil_aero_deactivate_surface(w, surf_idx) == BOIL_OK);
	REQUIRE(boil_body_set_velocity(w, wing, BoilVec3d{40.0, 0.0, 0.0}, BoilVec3d{0.0, 0.0, 0.0}, true) == BOIL_OK);
	for (int i = 0; i < 3; ++i) {
		REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilAeroSurfaceDiag d{};
		REQUIRE(boil_aero_get_surface_diag(w, surf_idx, &d) == BOIL_OK);
		CHECK_FALSE(d.valid);
	}
	BoilVec3d lv_end{}, av_end{};
	REQUIRE(boil_body_get_velocity(w, wing, &lv_end, &av_end) == BOIL_OK);
	CHECK(lv_end.y == doctest::Approx(0.0).epsilon(1e-6));

	boil_world_destroy(w);
}

TEST_CASE("PR9_GalileanMassPropsExAnd3x3Inertia") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
	BoilHandle sph{};
	REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = sph;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 1000.0f;
	bd.inertia_diag = BoilVec3f{200.0f, 300.0f, 400.0f};
	bd.linear_velocity = BoilVec3d{300.0, 0.0, 0.0};
	bd.angular_velocity = BoilVec3d{0.2, -0.5, 0.3};
	BoilHandle rocket{};
	REQUIRE(boil_body_create(w, &bd, &rocket) == BOIL_OK);

	// Invalid mode rejected
	CHECK(boil_body_set_mass_props_ex(
		w, rocket, 900.0f, BoilVec3d{0.0, 0.0, 0.0},
		180.0f, 270.0f, 360.0f, 0.0f, 0.0f, 0.0f, 3u) == BOIL_ERR_INVALID_ARGUMENT);

	// Galilean fuel burn with zero COM shift: velocity stays EXACTLY (300, 0, 0)
	REQUIRE(boil_body_set_mass_props_ex(
		w, rocket, 900.0f, BoilVec3d{0.0, 0.0, 0.0},
		180.0f, 270.0f, 360.0f, 0.0f, 0.0f, 0.0f, BOIL_MASS_UPDATE_GALILEAN_FUEL_BURN) == BOIL_OK);
	BoilVec3d lv{}, av{};
	REQUIRE(boil_body_get_velocity(w, rocket, &lv, &av) == BOIL_OK);
	CHECK(lv.x == doctest::Approx(300.0).epsilon(1e-12));
	CHECK(lv.y == doctest::Approx(0.0).epsilon(1e-12));
	CHECK(lv.z == doctest::Approx(0.0).epsilon(1e-12));

	// Tiny COM shift is continuous (no discontinuity jump)
	REQUIRE(boil_body_set_mass_props_ex(
		w, rocket, 900.0f, BoilVec3d{1.0e-9, 0.0, 0.0},
		180.0f, 270.0f, 360.0f, 0.0f, 0.0f, 0.0f, BOIL_MASS_UPDATE_GALILEAN_FUEL_BURN) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, rocket, &lv, &av) == BOIL_OK);
	CHECK(lv.x == doctest::Approx(300.0).epsilon(1e-8));
	CHECK(std::abs(lv.y) < 1e-6);
	CHECK(std::abs(lv.z) < 1e-6);

	// Asymmetric 3x3 inertia tensor (ixy != 0) under GALILEAN_CONSERVE_ANGULAR conserves L_world = R * I_local * R^T * w
	const double th = 0.7;
	const BoilWorldPose pose{make_pos(0.0, 0.0, 0.0), BoilQuatd{0.0, 0.0, std::sin(0.5 * th), std::cos(0.5 * th)}};
	REQUIRE(boil_body_set_pose(w, rocket, pose, true) == BOIL_OK);
	const BoilVec3d w0{1.2, -0.7, 0.5};
	REQUIRE(boil_body_set_velocity(w, rocket, BoilVec3d{100.0, 0.0, 0.0}, w0, true) == BOIL_OK);
	const double ixx0 = 180.0, iyy0 = 270.0, izz0 = 360.0, ixy0 = 0.0, ixz0 = 0.0, iyz0 = 0.0;
	REQUIRE(boil_body_set_mass_props_ex(
		w, rocket, 900.0f, BoilVec3d{0.0, 0.0, 0.0},
		static_cast<float>(ixx0), static_cast<float>(iyy0), static_cast<float>(izz0),
		static_cast<float>(ixy0), static_cast<float>(ixz0), static_cast<float>(iyz0),
		BOIL_MASS_UPDATE_GALILEAN_CONSERVE_ANGULAR) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, rocket, &lv, &av) == BOIL_OK);
	auto rot_vec = [](BoilQuatd q, BoilVec3d v) {
		const BoilVec3d t{2.0 * (q.y * v.z - q.z * v.y), 2.0 * (q.z * v.x - q.x * v.z), 2.0 * (q.x * v.y - q.y * v.x)};
		return BoilVec3d{
			v.x + q.w * t.x + (q.y * t.z - q.z * t.y),
			v.y + q.w * t.y + (q.z * t.x - q.x * t.z),
			v.z + q.w * t.z + (q.x * t.y - q.y * t.x)};
	};
	auto inv_rot_vec = [&](BoilQuatd q, BoilVec3d v) {
		return rot_vec(BoilQuatd{-q.x, -q.y, -q.z, q.w}, v);
	};
	auto compute_L = [&](BoilQuatd q, BoilVec3d w_w, double xx, double yy, double zz, double xy, double xz, double yz) {
		const BoilVec3d wl = inv_rot_vec(q, w_w);
		const BoilVec3d ll{xx * wl.x + xy * wl.y + xz * wl.z, xy * wl.x + yy * wl.y + yz * wl.z, xz * wl.x + yz * wl.y + zz * wl.z};
		return rot_vec(q, ll);
	};
	const BoilVec3d L_before = compute_L(pose.rotation, av, ixx0, iyy0, izz0, ixy0, ixz0, iyz0);
	const double ixx1 = 220.0, iyy1 = 310.0, izz1 = 420.0, ixy1 = 35.0, ixz1 = -12.0, iyz1 = 18.0;
	REQUIRE(boil_body_set_mass_props_ex(
		w, rocket, 900.0f, BoilVec3d{0.0, 0.0, 0.0},
		static_cast<float>(ixx1), static_cast<float>(iyy1), static_cast<float>(izz1),
		static_cast<float>(ixy1), static_cast<float>(ixz1), static_cast<float>(iyz1),
		BOIL_MASS_UPDATE_GALILEAN_CONSERVE_ANGULAR) == BOIL_OK);
	BoilVec3d lv1{}, av1{};
	REQUIRE(boil_body_get_velocity(w, rocket, &lv1, &av1) == BOIL_OK);
	const BoilVec3d L_after = compute_L(pose.rotation, av1, ixx1, iyy1, izz1, ixy1, ixz1, iyz1);
	CHECK(lv1.x == doctest::Approx(100.0).epsilon(1e-12));
	CHECK(L_after.x == doctest::Approx(L_before.x).epsilon(1e-4));
	CHECK(L_after.y == doctest::Approx(L_before.y).epsilon(1e-4));
	CHECK(L_after.z == doctest::Approx(L_before.z).epsilon(1e-4));

	// ConserveLinearAndAngular mode doubles linear velocity when mass halves
	REQUIRE(boil_body_set_mass_props_ex(
		w, rocket, 450.0f, BoilVec3d{0.0, 0.0, 0.0},
		static_cast<float>(ixx1), static_cast<float>(iyy1), static_cast<float>(izz1),
		static_cast<float>(ixy1), static_cast<float>(ixz1), static_cast<float>(iyz1),
		BOIL_MASS_UPDATE_CONSERVE_LINEAR_AND_ANGULAR) == BOIL_OK);
	BoilVec3d lv2{}, av2{};
	REQUIRE(boil_body_get_velocity(w, rocket, &lv2, &av2) == BOIL_OK);
	CHECK(lv2.x == doctest::Approx(200.0).epsilon(1e-6));

	boil_world_destroy(w);
}

TEST_CASE("PR9_LocalSubstepsGyrostatAndJointBreakInvariance") {
	// 1. Gyrostat precession matches across min_substeps=1 vs min_substeps=4
	auto run_gyro = [](uint8_t min_sub, BoilWorldPose &out_pose, BoilVec3d &out_av) {
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		BoilHandle sph{};
		REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = sph;
		bd.motion_type = BOIL_MOTION_DYNAMIC;
		bd.mass = 10.0f;
		bd.inertia_diag = BoilVec3f{2.0f, 3.0f, 4.0f};
		bd.angular_velocity = BoilVec3d{0.0, 2.0, 0.5};
		BoilHandle b{};
		REQUIRE(boil_body_create(w, &bd, &b) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, b, false) == BOIL_OK);
		REQUIRE(boil_body_set_internal_angular_momentum(w, b, BoilVec3d{20.0, 0.0, 0.0}) == BOIL_OK);
		REQUIRE(boil_body_set_solver_overrides(w, b, 0u, 0u, min_sub) == BOIL_OK);
		for (int i = 0; i < 10; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilVec3d lv{};
		REQUIRE(boil_body_get_pose(w, b, &out_pose) == BOIL_OK);
		REQUIRE(boil_body_get_velocity(w, b, &lv, &out_av) == BOIL_OK);
		boil_world_destroy(w);
	};
	BoilWorldPose gp1{}, gp4{};
	BoilVec3d gav1{}, gav4{};
	run_gyro(1u, gp1, gav1);
	run_gyro(4u, gp4, gav4);
	// Check non-trivial precession occurred and agrees closely across min_substeps=1 and 4
	CHECK(std::abs(gav1.z - 0.5) > 0.1);
	const double qdot = std::abs(
		gp1.rotation.x * gp4.rotation.x + gp1.rotation.y * gp4.rotation.y +
		gp1.rotation.z * gp4.rotation.z + gp1.rotation.w * gp4.rotation.w);
	CHECK(qdot > 0.999);
	CHECK(gav4.x == doctest::Approx(gav1.x).epsilon(0.05).scale(1.0));
	CHECK(gav4.y == doctest::Approx(gav1.y).epsilon(0.05).scale(1.0));
	CHECK(gav4.z == doctest::Approx(gav1.z).epsilon(0.05).scale(1.0));

	// 2. Hanging weight m=10 kg, g=-10 m/s^2 (F=100 N) on Fixed joint: break invariance across min_substeps=1 vs 4
	auto run_hanging = [](uint8_t min_sub, float break_force, bool &out_broken, float &out_peak_force) {
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});
		BoilHandle box{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = box;
		bd.motion_type = BOIL_MOTION_DYNAMIC;
		bd.mass = 10.0f;
		bd.inertia_diag = BoilVec3f{2.0f, 2.0f, 2.0f};
		bd.position = make_pos(0.0, 0.0, 0.0);
		BoilHandle weight{};
		REQUIRE(boil_body_create(w, &bd, &weight) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, weight, false) == BOIL_OK);
		REQUIRE(boil_body_set_solver_overrides(w, weight, 0u, 0u, min_sub) == BOIL_OK);

		BoilJointDesc jd = boil_joint_desc_default();
		jd.kind = 0u; /* Fixed */
		jd.body_a = BoilHandle{0xFFFFFFFFu, 0u};
		jd.body_b = weight;
		jd.has_world_anchor = true;
		jd.world_anchor = make_pos(0.0, 0.0, 0.0);
		jd.break_force = break_force;
		jd.break_torque = 1.0e9f;
		BoilHandle joint{};
		REQUIRE(boil_joint_create(w, &jd, &joint) == BOIL_OK);
		const double dt = 1.0 / 60.0;
		for (int i = 0; i < 6; ++i) REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
		out_broken = boil_joint_is_broken(w, joint);
		BoilJointReactionEx rx{};
		REQUIRE(boil_joint_get_reaction_ex(w, joint, &rx) == BOIL_OK);
		out_peak_force = static_cast<float>(rx.linear_impulse / dt);
		boil_world_destroy(w);
	};
	bool brk1_hi = true, brk4_hi = true, brk1_lo = false, brk4_lo = false;
	float pf1_hi = 0.0f, pf4_hi = 0.0f, pf1_lo = 0.0f, pf4_lo = 0.0f;
	run_hanging(1u, 150.0f, brk1_hi, pf1_hi);
	run_hanging(4u, 150.0f, brk4_hi, pf4_hi);
	run_hanging(1u, 80.0f, brk1_lo, pf1_lo);
	run_hanging(4u, 80.0f, brk4_lo, pf4_lo);
	CHECK_FALSE(brk1_hi);
	CHECK_FALSE(brk4_hi);
	CHECK(pf1_hi == doctest::Approx(100.0f).epsilon(0.05));
	CHECK(pf4_hi == doctest::Approx(100.0f).epsilon(0.05));
	CHECK(brk1_lo);
	CHECK(brk4_lo);
}

TEST_CASE("PR9_SubmergedBluffDragNoDoubleAttenuation") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
	BoilAtmosphereDesc ad{};
	ad.sea_level_density = 1.225;
	ad.scale_height = 8500.0;
	ad.vacuum_cutoff_altitude = 120000.0;
	ad.ambient_wind = BoilVec3f{30.0f, 0.0f, 0.0f};
	REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);

	BoilWaterDescEx wd = boil_water_desc_ex_default();
	wd.origin = make_pos(0.0, -10.0, 0.0);
	wd.cell_size = 1.0f;
	wd.dim_x = 40u; wd.dim_y = 12u; wd.dim_z = 40u;
	wd.surface_y = 10.0f; // local to origin.y=-10 -> world y=0
	wd.rest_depth = 10.0f;
	wd.density = 1000.0f;
	wd.enable_3d_gpu = false;
	BoilHandle water{};
	REQUIRE(boil_water_create_ex(w, &wd, &water) == BOIL_OK);

	BoilHandle sph{};
	REQUIRE(boil_shape_create_sphere(w, 1.0f, &sph) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = sph;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 100.0f;
	bd.inertia_diag = BoilVec3f{40.0f, 40.0f, 40.0f};
	bd.linear_damping = 0.0f;
	bd.angular_damping = 0.0f;

	BoilHandle air_sph{}, half_sph{};
	bd.position = make_pos(-5.0, 5.0, 0.0); // 0% submerged
	REQUIRE(boil_body_create(w, &bd, &air_sph) == BOIL_OK);
	bd.position = make_pos(5.0, 0.0, 0.0);  // 50% submerged at y=0
	REQUIRE(boil_body_create(w, &bd, &half_sph) == BOIL_OK);

	REQUIRE(boil_world_step(w, 1.0 / 120.0, 1u) == BOIL_OK);
	BoilVec3d lv_air{}, lv_half{}, av_tmp{};
	REQUIRE(boil_body_get_velocity(w, air_sph, &lv_air, &av_tmp) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, half_sph, &lv_half, &av_tmp) == BOIL_OK);
	REQUIRE(lv_air.x > 0.0);
	const double ratio = lv_half.x / lv_air.x;
	CHECK(ratio >= 0.42);
	CHECK(ratio <= 0.58);
	boil_world_destroy(w);
}

TEST_CASE("PR9_CollisionSubgroupPairAndIgnoreFiltering") {
	auto check_pair_collides = [](bool configure, uint32_t grp, uint32_t sub_a, uint32_t sub_b,
	                              bool disable_pair, bool ignore_b, BoilMotionQuality mq,
	                              bool &out_collided) {
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		if (configure) {
			REQUIRE(boil_collision_group_configure(w, grp, true) == BOIL_OK);
			if (disable_pair) REQUIRE(boil_collision_group_set_pair(w, grp, sub_a, sub_b, false) == BOIL_OK);
			if (ignore_b) REQUIRE(boil_collision_group_ignore_subgroup(w, grp, sub_b, true) == BOIL_OK);
		}
		BoilHandle sph{};
		REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = sph;
		bd.motion_type = BOIL_MOTION_DYNAMIC;
		bd.motion_quality = mq;
		bd.mass = 1.0f;
		bd.linear_damping = 0.0f;
		const double speed = (mq == BOIL_QUALITY_LINEAR_CAST) ? 200.0 : 4.0;
		const double dt = (mq == BOIL_QUALITY_LINEAR_CAST) ? (1.0 / 60.0) : (1.0 / 60.0);
		const int steps = (mq == BOIL_QUALITY_LINEAR_CAST) ? 2 : 30;
		BoilHandle a{}, b{};
		bd.position = make_pos(-1.0, 0.0, 0.0);
		bd.linear_velocity = BoilVec3d{speed, 0.0, 0.0};
		REQUIRE(boil_body_create(w, &bd, &a) == BOIL_OK);
		bd.position = make_pos(1.0, 0.0, 0.0);
		bd.linear_velocity = BoilVec3d{-speed, 0.0, 0.0};
		REQUIRE(boil_body_create(w, &bd, &b) == BOIL_OK);
		REQUIRE(boil_body_set_collision_group(w, a, grp, sub_a) == BOIL_OK);
		REQUIRE(boil_body_set_collision_group(w, b, grp, sub_b) == BOIL_OK);
		for (int i = 0; i < steps; ++i) REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
		BoilWorldPose pa{}, pb{};
		REQUIRE(boil_body_get_pose(w, a, &pa) == BOIL_OK);
		REQUIRE(boil_body_get_pose(w, b, &pb) == BOIL_OK);
		out_collided = (pa.position.local_x < pb.position.local_x);
		boil_world_destroy(w);
	};

	// Validation: group 0 rejected
	BoilWorld *wv = make_cpu_world();
	CHECK(boil_collision_group_configure(wv, 0u, true) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_collision_group_set_pair(wv, 0u, 1u, 2u, false) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_collision_group_ignore_subgroup(wv, 0u, 1u, true) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_collision_group_release(wv, 0u) == BOIL_ERR_INVALID_ARGUMENT);
	boil_world_destroy(wv);

	for (BoilMotionQuality mq : {BOIL_QUALITY_DISCRETE, BOIL_QUALITY_LINEAR_CAST}) {
		bool col = false;
		check_pair_collides(false, 7u, 1u, 2u, false, false, mq, col);
		CHECK_FALSE(col); // Unconfigured group 7 passes through (backward-compat)
		check_pair_collides(true, 8u, 1u, 1u, false, false, mq, col);
		CHECK_FALSE(col); // Same subgroup passes through
		check_pair_collides(true, 8u, 1u, 2u, false, false, mq, col);
		CHECK(col);       // Configured group 8, distinct subgroups collide
		check_pair_collides(true, 8u, 1u, 2u, true, false, mq, col);
		CHECK_FALSE(col); // Disabled pair (1,2) passes through
		check_pair_collides(true, 8u, 1u, 2u, false, true, mq, col);
		CHECK_FALSE(col); // Ignored subgroup 2 passes through
	}
	// Release resets configured group 8 back to pass-through
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		REQUIRE(boil_collision_group_configure(w, 8u, true) == BOIL_OK);
		REQUIRE(boil_collision_group_release(w, 8u) == BOIL_OK);
		BoilHandle sph{}, a{}, b{};
		REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = sph; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 1.0f;
		bd.position = make_pos(-1.0, 0.0, 0.0); bd.linear_velocity = BoilVec3d{4.0, 0.0, 0.0};
		REQUIRE(boil_body_create(w, &bd, &a) == BOIL_OK);
		bd.position = make_pos(1.0, 0.0, 0.0); bd.linear_velocity = BoilVec3d{-4.0, 0.0, 0.0};
		REQUIRE(boil_body_create(w, &bd, &b) == BOIL_OK);
		REQUIRE(boil_body_set_collision_group(w, a, 8u, 1u) == BOIL_OK);
		REQUIRE(boil_body_set_collision_group(w, b, 8u, 2u) == BOIL_OK);
		for (int i = 0; i < 30; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilWorldPose pa{}, pb{};
		REQUIRE(boil_body_get_pose(w, a, &pa) == BOIL_OK);
		REQUIRE(boil_body_get_pose(w, b, &pb) == BOIL_OK);
		CHECK(pa.position.local_x > pb.position.local_x);
		boil_world_destroy(w);
	}
}

TEST_CASE("PR9_AerothermalVacuumCmbNoDoubleCoolingAndMarsGas") {
	// 1. Cold body in vacuum cools below 100 K toward 2.725 K CMB (never warms toward 288.15 K)
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		BoilAtmosphereDesc ad{};
		ad.sea_level_density = 1.225; ad.scale_height = 8500.0; ad.vacuum_cutoff_altitude = 1000.0;
		REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);
		BoilHandle sph{}, b{};
		REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = sph; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 1.0f;
		bd.position = make_pos(0.0, 50000.0, 0.0); // Deep vacuum
		REQUIRE(boil_body_create(w, &bd, &b) == BOIL_OK);
		REQUIRE(boil_body_set_thermal_ablation(w, b, true, 0.5f, 10.0f, 3000.0f, 0.0f, 10.0f, 1.0f, 0.5f) == BOIL_OK);
		BoilBodyThermalState ts{};
		for (int i = 0; i < 60 && (ts.surface_temp_k == 0.0f || ts.surface_temp_k > 100.0f); ++i) {
			REQUIRE(boil_world_step(w, 20.0, 1u) == BOIL_OK);
			REQUIRE(boil_body_get_thermal_state(w, b, &ts) == BOIL_OK);
		}
		REQUIRE(ts.surface_temp_k < 100.0f);
		const float t_cold = ts.surface_temp_k;
		for (int i = 0; i < 20; ++i) REQUIRE(boil_world_step(w, 20.0, 1u) == BOIL_OK);
		BoilBodyThermalState ts_after{};
		REQUIRE(boil_body_get_thermal_state(w, b, &ts_after) == BOIL_OK);
		CHECK(ts_after.surface_temp_k < t_cold);
		CHECK(ts_after.surface_temp_k >= 2.724f);
		boil_world_destroy(w);
	}
	// 2. No double Stefan-Boltzmann cooling when both ablation and thermal_rad are attached
	auto run_rad_cool = [](bool attach_ablation) {
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		BoilAtmosphereDesc ad{};
		ad.sea_level_density = 1.225; ad.scale_height = 8500.0; ad.vacuum_cutoff_altitude = 1000.0;
		REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);
		BoilHandle sph{}, b{};
		REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = sph; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 10.0f;
		bd.position = make_pos(0.0, 50000.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &b) == BOIL_OK);
		if (attach_ablation) {
			REQUIRE(boil_body_set_thermal_ablation(w, b, true, 0.5f, 2.0f, 3000.0f, 0.0f, 900.0f, 0.9f, 1.0f) == BOIL_OK);
		}
		BoilThermalBodyDesc td = boil_thermal_body_desc_default();
		td.body = b;
		td.heat_capacity_j_k = 9000.0;
		td.emissivity = 0.9;
		td.radiative_area_m2 = 2.0;
		td.temperature_k = 293.15;
		REQUIRE(boil_thermal_set_body(w, &td) == BOIL_OK);
		for (int i = 0; i < 20; ++i) REQUIRE(boil_world_step(w, 1.0, 1u) == BOIL_OK);
		const double temp_k = boil_thermal_get_temperature(w, b);
		boil_world_destroy(w);
		return temp_k;
	};
	const double t_rad_only = run_rad_cool(false);
	const double t_rad_both = run_rad_cool(true);
	CHECK(t_rad_only < 292.0);
	CHECK(t_rad_both == doctest::Approx(t_rad_only).epsilon(1e-4));

	// 3. Mars CO2 atmosphere hypersonic heating produces valid non-Earth Sutton-Graves heat dose
	auto run_hypersonic = [](double r_gas, double gamma, double rho0) {
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		BoilAtmosphereDesc ad{};
		ad.sea_level_density = rho0; ad.scale_height = 11100.0; ad.vacuum_cutoff_altitude = 120000.0;
		REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);
		REQUIRE(boil_atmosphere_set_gas_and_gusts(w, 610.0, r_gas, 210.0, gamma, 0.0f, 0.0f, 8u, 0.0f) == BOIL_OK);
		BoilHandle sph{}, b{};
		REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = sph; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 100.0f;
		bd.position = make_pos(0.0, 20000.0, 0.0);
		bd.linear_velocity = BoilVec3d{4000.0, 0.0, 0.0};
		REQUIRE(boil_body_create(w, &bd, &b) == BOIL_OK);
		REQUIRE(boil_body_set_thermal_ablation(w, b, true, 0.5f, 1.0f, 2500.0f, 1.0e6f, 900.0f, 0.85f, 10.0f) == BOIL_OK);
		REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilBodyThermalState ts{};
		REQUIRE(boil_body_get_thermal_state(w, b, &ts) == BOIL_OK);
		boil_world_destroy(w);
		return ts.heat_dose_j_m2;
	};
	const float dose_mars = run_hypersonic(188.92, 1.29, 0.02);
	const float dose_earth = run_hypersonic(287.05, 1.40, 0.02);
	CHECK(std::isfinite(dose_mars));
	CHECK(dose_mars > 1000.0f);
	CHECK(dose_mars != doctest::Approx(dose_earth).epsilon(1e-3));
}

TEST_CASE("PR9_ReadOnlyQueriesDoNotStallOnExternalReadFence") {
	BoilWorld *w = make_gpu_world(true);
	if (boil_world_get_metal_device(w) == nullptr) { boil_world_destroy(w); return; }
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -9.81, 0.0});
	BoilAtmosphereDesc ad{};
	ad.sea_level_density = 1.225; ad.scale_height = 8500.0; ad.vacuum_cutoff_altitude = 120000.0;
	ad.enable_3d_wake_grid = true; ad.wake_origin = make_pos(-8.0, -4.0, -8.0); ad.wake_cell_size = 1.0f; ad.wake_dim = 16u;
	REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);
	REQUIRE(boil_air_configure_physics(w, 0u, 0.0065, 11000.0, 9.81, true, false, false, false) == BOIL_OK);

	BoilHandle water{}, sb{}, hair{};
	REQUIRE(boil_water_create(w, make_pos(-8.0, -4.0, -8.0), 1.0f, 16u, 8u, 16u, 0.0f, 1000.0f, true, &water) == BOIL_OK);
	REQUIRE(boil_soft_create_cloth(w, make_pos(0.0, 4.0, 0.0), 4u, 4u, 0.5f, 1.0f, true, true, &sb) == BOIL_OK);
	REQUIRE(boil_hair_create_grid(w, make_pos(0.0, 6.0, 0.0), 8u, 8u, 0.1f, 0.01f, &hair) == BOIL_OK);
	REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);

	void *sync_ev = nullptr;
	uint64_t sync_val = 0u;
	REQUIRE(boil_world_get_gpu_sync_event(w, &sync_ev, &sync_val) == BOIL_OK);
	REQUIRE(sync_ev != nullptr);
	// Install an unsignaled future external read fence
	REQUIRE(boil_world_set_gpu_read_fence(w, sync_ev, sync_val + 999999u) == BOIL_OK);

	const auto t0 = std::chrono::steady_clock::now();
	BoilAirSampleEx as{}; BoilWaterSampleEx ws{};
	BoilVec3f sverts[32]{}, hverts[128]{};
	uint32_t sc = 0u, hc = 0u;
	float pre_div = 0.0f, post_div = 0.0f;
	CHECK(boil_air_sample_ex(w, make_pos(0.0, 1.0, 0.0), &as) == BOIL_OK);
	CHECK(boil_water_sample_ex(w, water, make_pos(0.0, -1.0, 0.0), &ws) == BOIL_OK);
	CHECK(boil_soft_get_vertices(w, sb, sverts, 32u, &sc) == BOIL_OK);
	CHECK(boil_hair_get_vertices(w, hair, hverts, 128u, &hc) == BOIL_OK);
	CHECK(boil_air_measure_wake_divergence(w, &pre_div, &post_div) == BOIL_OK);
	const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
	CHECK(elapsed_ms < 50.0);
	CHECK(sc == 16u);
	CHECK(hc == 64u);

	REQUIRE(boil_world_set_gpu_read_fence(w, nullptr, 0u) == BOIL_OK);
	boil_world_destroy(w);
}

TEST_CASE("PR9_CheckpointAer2Wak1Flt1AndHydroSurfaceParity") {
	// 1. Checkpoint round-trip restores AER2, WAK1, FLT1, and clears FLT1 on rewind to pre-filter checkpoint
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		BoilAtmosphereDesc ad{};
		ad.sea_level_density = 1.225; ad.scale_height = 8500.0; ad.vacuum_cutoff_altitude = 120000.0;
		ad.enable_3d_wake_grid = true; ad.wake_origin = make_pos(-8.0, -4.0, -8.0); ad.wake_cell_size = 2.0f; ad.wake_dim = 8u;
		REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);

		BoilHandle sph{}, wing{}, a{}, b{};
		REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = sph; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 10.0f; bd.linear_damping = 0.0f;
		bd.position = make_pos(0.0, 20.0, 0.0); bd.linear_velocity = BoilVec3d{30.0, 0.0, 0.0};
		const double half_a = 0.5 * (8.0 * 3.14159265358979323846 / 180.0);
		bd.rotation = BoilQuatd{0.0, 0.0, std::sin(half_a), std::cos(half_a)};
		REQUIRE(boil_body_create(w, &bd, &wing) == BOIL_OK);
		bd.rotation = BoilQuatd{0.0, 0.0, 0.0, 1.0};
		bd.position = make_pos(-1.0, 0.0, 0.0); bd.linear_velocity = BoilVec3d{4.0, 0.0, 0.0};
		REQUIRE(boil_body_create(w, &bd, &a) == BOIL_OK);
		bd.position = make_pos(1.0, 0.0, 0.0); bd.linear_velocity = BoilVec3d{-4.0, 0.0, 0.0};
		REQUIRE(boil_body_create(w, &bd, &b) == BOIL_OK);
		REQUIRE(boil_body_set_collision_group(w, a, 9u, 1u) == BOIL_OK);
		REQUIRE(boil_body_set_collision_group(w, b, 9u, 4u) == BOIL_OK);

		BoilAeroSurfaceExDesc surf = boil_aero_surface_ex_desc_default();
		surf.body = wing; surf.area = 2.0f;
		uint32_t sidx = 0u;
		REQUIRE(boil_aero_add_surface_ex(w, &surf, &sidx) == BOIL_OK);
		REQUIRE(boil_air_inject_wake_impulse(w, make_pos(0.0, 0.0, 0.0), BoilVec3f{9.0f, 0.0f, 0.0f}, 3.0f) == BOIL_OK);

		uint32_t sz_empty = 0u;
		REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &sz_empty) == BOIL_OK);
		std::vector<uint8_t> cp_empty(sz_empty);
		REQUIRE(boil_world_export_checkpoint(w, cp_empty.data(), sz_empty, &sz_empty) == BOIL_OK);

		// Configure group 9 filter (disable (1,2), ignore 3 and 100), keeping (1,4) collidable
		REQUIRE(boil_collision_group_configure(w, 9u, true) == BOIL_OK);
		REQUIRE(boil_collision_group_set_pair(w, 9u, 1u, 2u, false) == BOIL_OK);
		REQUIRE(boil_collision_group_ignore_subgroup(w, 9u, 3u, true) == BOIL_OK);
		REQUIRE(boil_collision_group_ignore_subgroup(w, 9u, 100u, true) == BOIL_OK);
		uint32_t sz_flt = 0u;
		REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &sz_flt) == BOIL_OK);
		std::vector<uint8_t> cp_flt(sz_flt);
		REQUIRE(boil_world_export_checkpoint(w, cp_flt.data(), sz_flt, &sz_flt) == BOIL_OK);
		CHECK(sz_flt > sz_empty);

		// Mutate wake origin + velocity, deactivate aero surface, release filter
		REQUIRE(boil_air_set_wake_origin(w, make_pos(4.0, -4.0, -8.0)) == BOIL_OK);
		REQUIRE(boil_aero_deactivate_surface(w, sidx) == BOIL_OK);
		REQUIRE(boil_collision_group_release(w, 9u) == BOIL_OK);

		// Rewind to cp_flt: restores AER2, WAK1, and FLT1 ((1,4) collides, (1,2) & 100 filtered)
		REQUIRE(boil_world_import_checkpoint(w, cp_flt.data(), sz_flt) == BOIL_OK);
		BoilAirSampleEx ws{};
		REQUIRE(boil_air_sample_ex(w, make_pos(0.0, 0.0, 0.0), &ws) == BOIL_OK);
		CHECK(ws.wind_velocity.x > 4.0f);
		REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilAeroSurfaceDiag diag{};
		REQUIRE(boil_aero_get_surface_diag(w, sidx, &diag) == BOIL_OK);
		CHECK(diag.valid);
		CHECK(diag.lift_world.y > 0.0);
		for (int i = 0; i < 29; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilWorldPose pa{}, pb{};
		REQUIRE(boil_body_get_pose(w, a, &pa) == BOIL_OK);
		REQUIRE(boil_body_get_pose(w, b, &pb) == BOIL_OK);
		CHECK(pa.position.local_x < pb.position.local_x); // (1,4) collided under restored FLT1!

		// Rewind to cp_empty: FLT1 is absent so filter clears -> (1,4) now passes through!
		REQUIRE(boil_world_import_checkpoint(w, cp_empty.data(), sz_empty) == BOIL_OK);
		for (int i = 0; i < 30; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		REQUIRE(boil_body_get_pose(w, a, &pa) == BOIL_OK);
		REQUIRE(boil_body_get_pose(w, b, &pb) == BOIL_OK);
		CHECK(pa.position.local_x > pb.position.local_x);
		boil_world_destroy(w);
	}

	// 2. boil_water_add_hydro_surface honors alpha0_rad (cambered foil at zero geometric AoA produces hydro lift)
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		BoilWaterDescEx wd = boil_water_desc_ex_default();
		wd.origin = make_pos(0.0, -10.0, 0.0);
		wd.cell_size = 1.0f; wd.dim_x = 40u; wd.dim_y = 12u; wd.dim_z = 40u;
		wd.surface_y = 15.0f; wd.rest_depth = 15.0f; wd.density = 1000.0f; wd.enable_3d_gpu = false;
		BoilHandle water{}, box{}, foil{};
		REQUIRE(boil_water_create_ex(w, &wd, &water) == BOIL_OK);
		REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.05f, 1.0f}, 0.01f, &box) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = box; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 200.0f;
		bd.position = make_pos(0.0, 0.0, 0.0);
		bd.linear_velocity = BoilVec3d{5.0, 0.0, 0.0};
		REQUIRE(boil_body_create(w, &bd, &foil) == BOIL_OK);
		BoilAeroSurfaceExDesc hs = boil_aero_surface_ex_desc_default();
		hs.body = foil; hs.area = 1.0f; hs.alpha0_rad = -0.08f; // Cambered foil -> positive lift at AoA = 0
		uint32_t hidx = 0u;
		REQUIRE(boil_water_add_hydro_surface(w, water, &hs, &hidx) == BOIL_OK);
		REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilVec3d lv{}, av{};
		REQUIRE(boil_body_get_velocity(w, foil, &lv, &av) == BOIL_OK);
		CHECK(lv.y > 0.01);
		boil_world_destroy(w);
	}
}

TEST_CASE("PR10_SleepingJointStaysUnsolvedAndNeverFatigues") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});
	BoilHandle box{}, body{}, joint{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = box; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 10.0f;
	bd.position = make_pos(0.0, -1.0, 0.0);
	REQUIRE(boil_body_create(w, &bd, &body) == BOIL_OK);

	BoilJointDesc jd = boil_joint_desc_default();
	jd.kind = 0u; /* Fixed */
	jd.body_a = BoilHandle{0xFFFFFFFFu, 0u};
	jd.body_b = body;
	jd.has_world_anchor = true;
	jd.world_anchor = make_pos(0.0, 0.0, 0.0);
	jd.break_force = 500.0f;
	jd.break_torque = 1.0e9f;
	REQUIRE(boil_joint_create(w, &jd, &joint) == BOIL_OK);
	REQUIRE(boil_joint_set_fatigue_yield(w, joint, 50.0f, 0.0f, 0.0f) == BOIL_OK);

	const double dt = 1.0 / 60.0;
	REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
	BoilJointReactionEx rx0{};
	REQUIRE(boil_joint_get_reaction_ex(w, joint, &rx0) == BOIL_OK);
	CHECK(rx0.solved);
	CHECK(rx0.overload_fraction > 0.0f);
	CHECK(!boil_joint_is_broken(w, joint));

	REQUIRE(boil_body_set_active(w, body, false) == BOIL_OK);
	for (int i = 0; i < 120; ++i) REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);

	BoilJointReactionEx rx1{};
	REQUIRE(boil_joint_get_reaction_ex(w, joint, &rx1) == BOIL_OK);
	CHECK(!rx1.solved);
	CHECK(rx1.linear_impulse == 0.0f);
	CHECK(rx1.angular_impulse == 0.0f);
	CHECK(rx1.overload_fraction == doctest::Approx(rx0.overload_fraction));
	CHECK(!boil_joint_is_broken(w, joint));
	boil_world_destroy(w);
}

TEST_CASE("PR10_LocalSubstepsContactImpulseAndImpactParity") {
	const double dt = 1.0 / 60.0;
	// 1. Resting box total normal impulse parity: min_substeps=1 vs min_substeps=4
	auto resting_impulse = [&](uint8_t min_sub) -> float {
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});
		BoilHandle fshape{}, bshape{}, floor{}, box{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{5.0f, 0.5f, 5.0f}, 0.01f, &fshape) == BOIL_OK);
		REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &bshape) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = fshape; bd.motion_type = BOIL_MOTION_STATIC; bd.position = make_pos(0.0, -0.5, 0.0);
		REQUIRE(boil_body_create(w, &bd, &floor) == BOIL_OK);
		bd = boil_body_desc_default();
		bd.shape = bshape; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 10.0f;
		bd.position = make_pos(0.0, 0.505, 0.0); bd.linear_damping = 0.0f; bd.angular_damping = 0.0f;
		REQUIRE(boil_body_create(w, &bd, &box) == BOIL_OK);
		REQUIRE(boil_body_set_solver_overrides(w, box, 12u, 4u, min_sub) == BOIL_OK);
		BoilContactEvent evs[32]{}; uint32_t cnt = 0u;
		for (int i = 0; i < 30; ++i) {
			REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
			REQUIRE(boil_world_drain_contacts(w, evs, 32u, &cnt) == BOIL_OK);
		}
		float sum_jn = 0.0f;
		for (uint32_t i = 0u; i < cnt; ++i) sum_jn += evs[i].normal_impulse;
		boil_world_destroy(w);
		return sum_jn;
	};
	const float j1 = resting_impulse(1u);
	const float j4 = resting_impulse(4u);
	const float expected_j = static_cast<float>(10.0 * 10.0 * dt);
	CHECK(j1 == doctest::Approx(expected_j).epsilon(0.10));
	CHECK(j4 == doctest::Approx(expected_j).epsilon(0.10));
	CHECK(std::abs(j4 - j1) / std::max(j1, 1.0e-5f) < 0.10f);

	// 2. High-speed deformable terrain impact parity: min_substeps=1 vs min_substeps=4
	auto crater_depth = [&](uint8_t min_sub) -> double {
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});
		std::vector<float> heights(17u * 17u, 0.0f);
		BoilTerrainDesc td{};
		td.origin = make_pos(-8.0, 0.0, -8.0);
		td.width = 16u; td.height = 16u;
		td.cell_scale = BoilVec3f{1.0f, 1.0f, 1.0f};
		td.initial_heights = heights.data();
		td.deformable = true;
		td.crater_energy_threshold_j = 10.0f;
		BoilHandle terr{}, sph{}, body{};
		REQUIRE(boil_terrain_create_ex(w, &td, &terr) == BOIL_OK);
		REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = sph; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 10.0f;
		bd.position = make_pos(0.0, 0.55, 0.0);
		bd.linear_velocity = BoilVec3d{0.0, -20.0, 0.0};
		bd.linear_damping = 0.0f;
		REQUIRE(boil_body_create(w, &bd, &body) == BOIL_OK);
		REQUIRE(boil_body_set_solver_overrides(w, body, 12u, 4u, min_sub) == BOIL_OK);
		for (int i = 0; i < 6; ++i) REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
		double h = 0.0;
		REQUIRE(boil_terrain_sample_height(w, terr, make_pos(0.0, 0.0, 0.0), &h) == BOIL_OK);
		boil_world_destroy(w);
		return -h;
	};
	const double d1 = crater_depth(1u);
	const double d4 = crater_depth(4u);
	CHECK(d1 > 0.01);
	CHECK(d4 > 0.01);
	CHECK(std::abs(d4 - d1) / std::max(d1, 1.0e-5) < 0.15);
}

TEST_CASE("PR10_FramedCharacterWalkJumpResizeAndTether") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
	BoilHandle deck_shape{}, ship{}, ch{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{20.0f, 0.5f, 20.0f}, 0.01f, &deck_shape) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = deck_shape; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 10000.0f;
	bd.linear_damping = 0.0f; bd.angular_damping = 0.0f;
	bd.position = make_pos(0.0, -0.5, 0.0);
	bd.linear_velocity = BoilVec3d{20.0, 0.0, 0.0};
	REQUIRE(boil_body_create(w, &bd, &ship) == BOIL_OK);

	BoilCharacterDesc cd = boil_character_desc_default();
	cd.position = make_pos(0.0, 0.905, 0.0);
	cd.half_height = 0.6f; cd.radius = 0.3f; cd.mass = 80.0f;
	cd.apply_gravity = false;
	REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);
	const double dt = 1.0 / 60.0;
	REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
	REQUIRE(boil_character_set_frame(w, ch, ship, false, true) == BOIL_OK);

	auto rel_pos = [&](BoilVec3d &out_rel) {
		BoilWorldPose sp{}; BoilCharacterStateEx cs{};
		REQUIRE(boil_body_get_pose(w, ship, &sp) == BOIL_OK);
		REQUIRE(boil_character_get_state_ex(w, ch, &cs) == BOIL_OK);
		out_rel = BoilVec3d{
			static_cast<double>(cs.position.cell_x - sp.position.cell_x) * 1024.0 + (cs.position.local_x - sp.position.local_x),
			static_cast<double>(cs.position.cell_y - sp.position.cell_y) * 1024.0 + (cs.position.local_y - sp.position.local_y),
			static_cast<double>(cs.position.cell_z - sp.position.cell_z) * 1024.0 + (cs.position.local_z - sp.position.local_z)
		};
	};

	// 1. Horizontal walk relative to moving ship
	BoilVec3d r0{}; rel_pos(r0);
	REQUIRE(boil_character_set_velocity(w, ch, BoilVec3d{3.0, 0.0, 0.0}, true) == BOIL_OK);
	for (int i = 0; i < 10; ++i) REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
	BoilVec3d r1{}; rel_pos(r1);
	CHECK(r1.x - r0.x > 0.35);

	// 2. Jump relative to moving ship (re-ground probe runs in step)
	REQUIRE(boil_character_jump(w, ch, 4.0) == BOIL_OK);
	for (int i = 0; i < 5; ++i) REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
	BoilVec3d r2{}; rel_pos(r2);
	CHECK(r2.y - r1.y > 0.25);

	// 3. Crouch resize persists across sync_framed_characters
	bool resized = false;
	REQUIRE(boil_character_set_shape(w, ch, 0.3f, 0.3f, &resized) == BOIL_OK);
	REQUIRE(resized);
	BoilVec3d r3{}; rel_pos(r3);
	CHECK(r3.y == doctest::Approx(r2.y - 0.3).epsilon(0.05));
	REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
	BoilVec3d r4{}; rel_pos(r4);
	CHECK(r4.y < r2.y - 0.15);

	// 4. Tether clamp persists across sync_framed_characters
	REQUIRE(boil_character_set_velocity(w, ch, BoilVec3d{0.0, 0.0, 0.0}, false) == BOIL_OK);
	REQUIRE(boil_character_solve_tether(w, ch, ship, BoilVec3f{0.0f, 0.0f, 0.0f}, 0.5f, 0.0f, dt) == BOIL_OK);
	BoilVec3d r5{}; rel_pos(r5);
	const double dist_tether = std::sqrt(r5.x * r5.x + r5.y * r5.y + r5.z * r5.z);
	CHECK(dist_tether <= 0.55);
	REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
	BoilVec3d r6{}; rel_pos(r6);
	const double dist_after = std::sqrt(r6.x * r6.x + r6.y * r6.y + r6.z * r6.z);
	CHECK(dist_after <= 0.65);

	boil_world_destroy(w);
}

TEST_CASE("PR10_WaterSolverSkipsDisabledCompoundChildren") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});
	BoilWaterDescEx wd = boil_water_desc_ex_default();
	wd.origin = make_pos(0.0, 0.0, 0.0);
	wd.cell_size = 1.0f; wd.dim_x = 20u; wd.dim_y = 20u; wd.dim_z = 20u;
	wd.surface_y = 0.0f; wd.rest_depth = 10.0f; wd.density = 1000.0f; wd.enable_3d_gpu = false;
	BoilHandle water{}, box{}, comp{}, body{};
	REQUIRE(boil_water_create_ex(w, &wd, &water) == BOIL_OK);
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box) == BOIL_OK);
	BoilCompoundChildDesc children[2]{};
	children[0].shape = box; children[0].local_pos = BoilVec3f{0.0f, 2.0f, 0.0f};
	children[0].local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}; children[0].local_scale = BoilVec3f{1.0f, 1.0f, 1.0f};
	children[1].shape = box; children[1].local_pos = BoilVec3f{1.0f, -2.0f, 0.0f};
	children[1].local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}; children[1].local_scale = BoilVec3f{1.0f, 1.0f, 1.0f};
	REQUIRE(boil_shape_create_compound(w, children, 2u, &comp) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = comp; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 100.0f;
	bd.position = make_pos(0.0, 0.0, 0.0);
	bd.linear_damping = 0.0f; bd.angular_damping = 0.0f;
	REQUIRE(boil_body_create(w, &bd, &body) == BOIL_OK);

	const double dt = 1.0 / 60.0;
	BoilSubmergedVolumeReport rep{};
	REQUIRE(boil_body_submerged_volume(w, body, make_pos(0.0, 0.0, 0.0), BoilVec3d{0.0, 1.0, 0.0}, &rep) == BOIL_OK);
	CHECK(rep.submerged_volume_m3 > 0.9);
	REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
	BoilVec3d lv{}, av{};
	REQUIRE(boil_body_get_velocity(w, body, &lv, &av) == BOIL_OK);
	CHECK(lv.y > 0.0);
	CHECK(av.z > 0.0);

	REQUIRE(boil_shape_set_compound_child_enabled(w, comp, 1u, false) == BOIL_OK);
	BoilWorldPose reset_pose{make_pos(0.0, 0.0, 0.0), BoilQuatd{0.0, 0.0, 0.0, 1.0}};
	REQUIRE(boil_body_set_pose(w, body, reset_pose, true) == BOIL_OK);
	REQUIRE(boil_body_set_velocity(w, body, BoilVec3d{0.0, 0.0, 0.0}, BoilVec3d{0.0, 0.0, 0.0}, true) == BOIL_OK);
	REQUIRE(boil_body_submerged_volume(w, body, make_pos(0.0, 0.0, 0.0), BoilVec3d{0.0, 1.0, 0.0}, &rep) == BOIL_OK);
	CHECK(rep.submerged_volume_m3 == 0.0);
	REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, body, &lv, &av) == BOIL_OK);
	CHECK(lv.y == doctest::Approx(-10.0 * dt).epsilon(1.0e-4));
	CHECK(av.x == 0.0);
	CHECK(av.y == 0.0);
	CHECK(av.z == 0.0);
	boil_world_destroy(w);
}

TEST_CASE("PR11_CharacterAuthoredSeatFramePoseAndCheckpoint") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
	BoilHandle deck_shape{}, ship{}, ch{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{10.0f, 0.5f, 10.0f}, 0.01f, &deck_shape) == BOIL_OK);
	const double s45 = std::sqrt(0.5);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = deck_shape; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 10000.0f;
	bd.linear_damping = 0.0f; bd.angular_damping = 0.0f;
	bd.position = make_pos(10.0, 2.0, -5.0);
	bd.rotation = BoilQuatd{0.0, s45, 0.0, s45}; // +90 deg yaw: local (x,y,z) -> world (z,y,-x)
	bd.linear_velocity = BoilVec3d{5.0, 0.0, -2.0};
	REQUIRE(boil_body_create(w, &bd, &ship) == BOIL_OK);

	BoilCharacterDesc cd = boil_character_desc_default();
	cd.position = make_pos(0.0, 10.0, 0.0);
	cd.half_height = 0.6f; cd.radius = 0.3f; cd.mass = 80.0f;
	cd.apply_gravity = false;
	REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);

	BoilCharacterFrameDesc fd{};
	fd.ref_body = ship;
	fd.local_pos = BoilVec3f{1.2f, 0.5f, -0.8f};
	fd.local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f};
	fd.local_vel = BoilVec3f{0.5f, 0.0f, 0.0f};
	fd.attached = true; fd.seated = true; fd.zero_g = true;
	REQUIRE(boil_character_set_frame_ex(w, ch, &fd, false) == BOIL_OK);

	BoilCharacterFrameDesc got{};
	REQUIRE(boil_character_get_frame(w, ch, &got) == BOIL_OK);
	CHECK(got.attached); CHECK(got.seated); CHECK(got.zero_g);
	CHECK(got.ref_body.index == ship.index);
	CHECK(got.ref_body.generation == ship.generation);
	CHECK(got.local_pos.x == doctest::Approx(1.2f).epsilon(1.0e-5f));
	CHECK(got.local_pos.y == doctest::Approx(0.5f).epsilon(1.0e-5f));
	CHECK(got.local_pos.z == doctest::Approx(-0.8f).epsilon(1.0e-5f));
	CHECK(got.local_vel.x == doctest::Approx(0.0f).epsilon(1.0e-5f));

	BoilCharacterStateEx cs{};
	REQUIRE(boil_character_get_state_ex(w, ch, &cs) == BOIL_OK);
	CHECK(cs.position.local_x == doctest::Approx(10.0 + (-0.8)).epsilon(1.0e-4));
	CHECK(cs.position.local_y == doctest::Approx(2.0 + 0.5).epsilon(1.0e-4));
	CHECK(cs.position.local_z == doctest::Approx(-5.0 - 1.2).epsilon(1.0e-4));
	CHECK(cs.zero_g);
	CHECK(cs.seated);

	const double dt = 1.0 / 60.0;
	for (int i = 0; i < 5; ++i) REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
	BoilWorldPose sp{};
	REQUIRE(boil_body_get_pose(w, ship, &sp) == BOIL_OK);
	REQUIRE(boil_character_get_state_ex(w, ch, &cs) == BOIL_OK);
	CHECK(cs.position.local_x == doctest::Approx(sp.position.local_x - 0.8).epsilon(1.0e-3));
	CHECK(cs.position.local_y == doctest::Approx(sp.position.local_y + 0.5).epsilon(1.0e-3));
	CHECK(cs.position.local_z == doctest::Approx(sp.position.local_z - 1.2).epsilon(1.0e-3));

	// Reposition via boil_character_set_pose while attached and verify local frame updates.
	const BoilWorldPos new_pos = make_pos(sp.position.local_x + 2.0, sp.position.local_y + 1.0, sp.position.local_z - 3.0);
	REQUIRE(boil_character_set_pose(w, ch, new_pos, BoilVec3d{5.0, 0.0, -2.0}) == BOIL_OK);
	REQUIRE(boil_character_get_frame(w, ch, &got) == BOIL_OK);
	CHECK(got.local_pos.x == doctest::Approx(3.0f).epsilon(1.0e-4f));
	CHECK(got.local_pos.y == doctest::Approx(1.0f).epsilon(1.0e-4f));
	CHECK(got.local_pos.z == doctest::Approx(2.0f).epsilon(1.0e-4f));

	REQUIRE(boil_character_set_ignored_bodies(w, ch, &ship, 1u) == BOIL_OK);
	uint32_t ck_size = 0u;
	REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_size) == BOIL_OK);
	std::vector<uint8_t> ck_before(ck_size);
	REQUIRE(boil_world_export_checkpoint(w, ck_before.data(), ck_size, &ck_size) == BOIL_OK);

	// Mutate frame, zero_g, shape, and ignored bodies, then restore from CHR1 checkpoint.
	BoilCharacterFrameDesc detached{};
	detached.attached = false; detached.seated = false; detached.zero_g = false;
	REQUIRE(boil_character_set_frame_ex(w, ch, &detached, false) == BOIL_OK);
	bool resized = false;
	REQUIRE(boil_character_set_shape(w, ch, 0.3f, 0.25f, &resized) == BOIL_OK);
	REQUIRE(boil_character_set_ignored_bodies(w, ch, nullptr, 0u) == BOIL_OK);
	REQUIRE(boil_character_get_frame(w, ch, &got) == BOIL_OK);
	CHECK(!got.attached); CHECK(!got.zero_g);

	REQUIRE(boil_world_import_checkpoint(w, ck_before.data(), ck_size) == BOIL_OK);
	REQUIRE(boil_character_get_frame(w, ch, &got) == BOIL_OK);
	CHECK(got.attached); CHECK(got.seated); CHECK(got.zero_g);
	CHECK(got.ref_body.index == ship.index);
	CHECK(got.ref_body.generation == ship.generation);
	CHECK(got.local_pos.x == doctest::Approx(3.0f).epsilon(1.0e-5f));
	CHECK(got.local_pos.y == doctest::Approx(1.0f).epsilon(1.0e-5f));
	CHECK(got.local_pos.z == doctest::Approx(2.0f).epsilon(1.0e-5f));

	uint32_t ck_after_size = 0u;
	REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_after_size) == BOIL_OK);
	REQUIRE(ck_after_size == ck_size);
	std::vector<uint8_t> ck_after(ck_after_size);
	REQUIRE(boil_world_export_checkpoint(w, ck_after.data(), ck_after_size, &ck_after_size) == BOIL_OK);
	CHECK(ck_after == ck_before);
	boil_world_destroy(w);
}

TEST_CASE("PR11_CompoundPerChildMaterialsPartTagsDecodeAndMeshMaterials") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});
	auto make_mat = [&](float f) {
		BoilMaterialDesc md{f, f, 0.0f, 1000.0f, 1.0e5f, 0.2f, 0.55f, 0.47f};
		uint32_t id = 0u;
		REQUIRE(boil_material_register(w, &md, &id) == BOIL_OK);
		return id;
	};
	const uint32_t mat_ice = make_mat(0.01f);
	const uint32_t mat_rubber = make_mat(1.5f);
	const uint32_t mat_body = make_mat(0.5f);

	// Two-triangle floor: tri 0 (x < 0) = mat_ice, tri 1 (x > 0) = mat_rubber.
	const BoilVec3f verts[4] = {
		{-20.0f, 0.0f, -20.0f}, {0.0f, 0.0f, -20.0f},
		{20.0f, 0.0f, 20.0f}, {-20.0f, 0.0f, 20.0f}};
	const uint32_t idx[6] = {0u, 3u, 1u, 1u, 3u, 2u};
	const uint32_t tri_mats[2] = {mat_ice, mat_rubber};
	BoilHandle mesh_shape{}, floor_body{};
	REQUIRE(boil_shape_create_mesh_ex(w, verts, 4u, idx, 6u, tri_mats, &mesh_shape) == BOIL_OK);
	BoilBodyDesc fd = boil_body_desc_default();
	fd.shape = mesh_shape; fd.motion_type = BOIL_MOTION_STATIC; fd.material_id = mat_body;
	fd.position = make_pos(0.0, 0.0, 0.0);
	REQUIRE(boil_body_create(w, &fd, &floor_body) == BOIL_OK);

	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box) == BOIL_OK);
	BoilCompoundChildExDesc c_ice_down[2]{};
	c_ice_down[0] = {box, {0.0f, -0.5f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, mat_ice, 101u};
	c_ice_down[1] = {box, {0.0f, 0.5f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, mat_rubber, 202u};
	BoilCompoundChildExDesc c_rub_down[2] = {c_ice_down[0], c_ice_down[1]};
	c_rub_down[0].local_pos = {0.0f, 0.5f, 0.0f};
	c_rub_down[1].local_pos = {0.0f, -0.5f, 0.0f};
	BoilHandle comp_ice{}, comp_rub{}, comp_ice_off{};
	REQUIRE(boil_shape_create_compound_ex(w, c_ice_down, 2u, &comp_ice) == BOIL_OK);
	REQUIRE(boil_shape_create_compound_ex(w, c_rub_down, 2u, &comp_rub) == BOIL_OK);
	REQUIRE(boil_shape_create_offset_com(w, comp_ice, BoilVec3f{0.0f, 0.1f, 0.0f}, &comp_ice_off) == BOIL_OK);

	// Invalid inputs to boil_shape_decode_sub_shape.
	uint32_t d_idx = 0u, d_tag = 0u, d_mat = 0u;
	CHECK(boil_shape_decode_sub_shape(w, box, 0u, &d_idx, &d_tag, &d_mat) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_shape_decode_sub_shape(w, comp_ice, 999u, &d_idx, &d_tag, &d_mat) == BOIL_ERR_NOT_FOUND);

	// Slide ice-bottom compound over tri 0 (x=-10) and rubber-bottom compound over tri 1 (x=+10).
	BoilHandle body_ice{}, body_rub{};
	BoilBodyDesc bd = boil_body_desc_default();
	bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 10.0f; bd.material_id = mat_body;
	bd.dof_mask = 0x07u; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f;
	bd.shape = comp_ice; bd.position = make_pos(-12.0, 1.0, -5.0); bd.linear_velocity = BoilVec3d{0.0, 0.0, 8.0};
	REQUIRE(boil_body_create(w, &bd, &body_ice) == BOIL_OK);
	bd.shape = comp_rub; bd.position = make_pos(12.0, 1.0, 5.0); bd.linear_velocity = BoilVec3d{0.0, 0.0, -8.0};
	REQUIRE(boil_body_create(w, &bd, &body_rub) == BOIL_OK);

	const double dt = 1.0 / 60.0;
	bool saw_ice = false, saw_rub = false;
	for (int step = 0; step < 30; ++step) {
		REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
		uint32_t ev_n = 0u;
		BoilContactEvent evs[32]{};
		REQUIRE(boil_world_drain_contacts(w, evs, 32u, &ev_n) == BOIL_OK);
		for (uint32_t i = 0u; i < ev_n; ++i) {
			const BoilContactEvent &ev = evs[i];
			const bool a_ice = (ev.body_a.index == body_ice.index && ev.body_a.generation == body_ice.generation);
			const bool b_ice = (ev.body_b.index == body_ice.index && ev.body_b.generation == body_ice.generation);
			const bool a_rub = (ev.body_a.index == body_rub.index && ev.body_a.generation == body_rub.generation);
			const bool b_rub = (ev.body_b.index == body_rub.index && ev.body_b.generation == body_rub.generation);
			if (a_ice || b_ice) {
				const uint32_t cm = a_ice ? ev.material_a : ev.material_b;
				const uint32_t tm = a_ice ? ev.material_b : ev.material_a;
				const uint64_t ss = a_ice ? ev.sub_shape_a : ev.sub_shape_b;
				CHECK(cm == mat_ice);
				CHECK(tm == mat_ice);
				REQUIRE(boil_shape_decode_sub_shape(w, comp_ice, ss, &d_idx, &d_tag, &d_mat) == BOIL_OK);
				CHECK(d_idx == 0u); CHECK(d_tag == 101u); CHECK(d_mat == mat_ice);
				REQUIRE(boil_shape_decode_sub_shape(w, comp_ice_off, ss, &d_idx, &d_tag, &d_mat) == BOIL_OK);
				CHECK(d_idx == 0u); CHECK(d_tag == 101u); CHECK(d_mat == mat_ice);
				saw_ice = true;
			}
			if (a_rub || b_rub) {
				const uint32_t cm = a_rub ? ev.material_a : ev.material_b;
				const uint32_t tm = a_rub ? ev.material_b : ev.material_a;
				const uint64_t ss = a_rub ? ev.sub_shape_a : ev.sub_shape_b;
				CHECK(cm == mat_rubber);
				CHECK(tm == mat_rubber);
				REQUIRE(boil_shape_decode_sub_shape(w, comp_rub, ss, &d_idx, &d_tag, &d_mat) == BOIL_OK);
				CHECK(d_idx == 1u); CHECK(d_tag == 202u); CHECK(d_mat == mat_rubber);
				saw_rub = true;
			}
		}
	}
	CHECK(saw_ice);
	CHECK(saw_rub);
	BoilVec3d lv_ice{}, av_ice{}, lv_rub{}, av_rub{};
	REQUIRE(boil_body_get_velocity(w, body_ice, &lv_ice, &av_ice) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, body_rub, &lv_rub, &av_rub) == BOIL_OK);
	CHECK(std::abs(lv_ice.z) > std::abs(lv_rub.z) + 2.0);
	boil_world_destroy(w);
}

TEST_CASE("PR11_GalileanEjectFallbackAndRotatedPrincipalInertia") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box) == BOIL_OK);

	// 1. Orbital !shifted fallback of boil_body_eject_mass at exhaust_vel == v0 produces ZERO phantom spin.
	BoilHandle orb{};
	BoilBodyDesc ob = boil_body_desc_default();
	ob.shape = box; ob.motion_type = BOIL_MOTION_DYNAMIC; ob.mass = 10.0f;
	ob.inertia_diag = BoilVec3f{0.5f, 0.5f, 0.5f};
	ob.linear_velocity = BoilVec3d{7800.0, 0.0, 0.0};
	ob.linear_damping = 0.0f; ob.angular_damping = 0.0f;
	REQUIRE(boil_body_create(w, &ob, &orb) == BOIL_OK);
	REQUIRE(boil_body_eject_mass(w, orb, 5.0, BoilVec3d{0.0, 2.0, 0.0}, BoilVec3d{7800.0, 0.0, 0.0}) == BOIL_OK);
	BoilVec3d ol{}, oa{};
	REQUIRE(boil_body_get_velocity(w, orb, &ol, &oa) == BOIL_OK);
	CHECK(oa.x == 0.0); CHECK(oa.y == 0.0); CHECK(oa.z == 0.0);

	// 2. Rotated off-diagonal 3x3 inertia in WaterSolver + SoftBodySim pin stays finite with cross-axis coupling.
	BoilWaterDescEx wd = boil_water_desc_ex_default();
	wd.origin = make_pos(0.0, 0.0, 0.0); wd.cell_size = 1.0f;
	wd.dim_x = 16u; wd.dim_y = 16u; wd.dim_z = 16u;
	wd.surface_y = 5.0f; wd.rest_depth = 10.0f; wd.density = 1000.0f; wd.enable_3d_gpu = false;
	BoilHandle water{}, hull{}, sb{};
	REQUIRE(boil_water_create_ex(w, &wd, &water) == BOIL_OK);
	BoilBodyDesc hb = boil_body_desc_default();
	hb.shape = box; hb.motion_type = BOIL_MOTION_DYNAMIC; hb.mass = 10.0f;
	hb.position = make_pos(0.0, 0.0, 0.0); hb.linear_velocity = BoilVec3d{3.0, 0.0, 0.0};
	hb.linear_damping = 0.0f; hb.angular_damping = 0.0f;
	REQUIRE(boil_body_create(w, &hb, &hull) == BOIL_OK);
	// Symmetric PD tensor [[5, 1, 0], [1, 5, 0], [0, 0, 6]] (eigenvalues 6, 4, 6; 45 deg rotated).
	REQUIRE(boil_body_set_mass_props_ex(
		w, hull, 10.0f, BoilVec3d{0.0, 0.0, 0.0},
		5.0f, 5.0f, 6.0f, 1.0f, 0.0f, 0.0f, BOIL_MASS_UPDATE_GALILEAN_CONSERVE_ANGULAR) == BOIL_OK);
	// Verify direct off-diagonal torque coupling before stepping water/soft body.
	REQUIRE(boil_body_apply_torque(w, hull, BoilVec3d{60.0, 0.0, 0.0}) == BOIL_OK);
	BoilAeroSurfaceExDesc hs{};
	hs.body = hull; hs.local_cp = {0.0f, -0.3f, 0.0f};
	hs.local_normal = {0.0f, 1.0f, 0.0f}; hs.local_chord = {1.0f, 0.0f, 0.0f};
	hs.area = 1.0f; hs.cl_slope = 5.0f; hs.stall_angle_rad = 0.3f; hs.cd0 = 0.1f;
	hs.aspect_ratio = 4.0f; hs.oswald_efficiency = 0.85f; hs.cd_flat_plate = 1.28f;
	uint32_t hs_idx = 0u;
	REQUIRE(boil_water_add_hydro_surface(w, water, &hs, &hs_idx) == BOIL_OK);
	REQUIRE(boil_soft_create_cable(
		w, make_pos(0.5, 0.0, 0.0), 4u, {0.0f, 0.0f, 0.0f}, {0.0f, -1.5f, 0.0f},
		2.0f, 0.0f, 0.05f, true, &sb) == BOIL_OK);
	REQUIRE(boil_soft_pin_vertex(w, sb, 0u, hull, BoilVec3f{0.5f, 0.0f, 0.0f}, 0.0f) == BOIL_OK);

	const double dt = 1.0 / 60.0;
	REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
	BoilVec3d hl{}, ha{};
	REQUIRE(boil_body_get_velocity(w, hull, &hl, &ha) == BOIL_OK);
	CHECK(std::isfinite(hl.x)); CHECK(std::isfinite(hl.y)); CHECK(std::isfinite(hl.z));
	CHECK(std::isfinite(ha.x)); CHECK(std::isfinite(ha.y)); CHECK(std::isfinite(ha.z));
	// Off-diagonal Ixy = 1 couples X-axis torque strongly into Y-axis angular velocity (~ -0.04 rad/s).
	CHECK(std::abs(ha.y) > 0.01);
	for (int i = 0; i < 15; ++i) REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, hull, &hl, &ha) == BOIL_OK);
	CHECK(std::isfinite(hl.x)); CHECK(std::isfinite(ha.x)); CHECK(std::isfinite(ha.y)); CHECK(std::isfinite(ha.z));
	boil_world_destroy(w);
}

TEST_CASE("PR11_SixDofContinuousSpinThroughPiAndRebindExCheckpoint") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
	BoilHandle box{}, hub{}, wheel{}, j_wheel{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = box; bd.motion_type = BOIL_MOTION_STATIC; bd.position = make_pos(0.0, 2.0, 0.0);
	REQUIRE(boil_body_create(w, &bd, &hub) == BOIL_OK);
	bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 5.0f; bd.position = make_pos(0.0, 2.0, 0.0);
	bd.linear_damping = 0.0f; bd.angular_damping = 0.0f;
	bd.angular_velocity = BoilVec3d{18.0, 0.0, 0.4};
	REQUIRE(boil_body_create(w, &bd, &wheel) == BOIL_OK);

	BoilJointDesc jd = boil_joint_desc_default();
	jd.kind = 7u; // SixDof: lock TX,TY,TZ,RZ (0x27), limit RY [-0.4, 0.4], leave RX free for continuous spin.
	jd.body_a = hub; jd.body_b = wheel;
	jd.dof_locked_mask = 0x27u;
	jd.local_axis_a = {1.0f, 0.0f, 0.0f}; jd.local_axis_b = {1.0f, 0.0f, 0.0f};
	jd.local_normal_a = {0.0f, 1.0f, 0.0f}; jd.local_normal_b = {0.0f, 1.0f, 0.0f};
	jd.ref_rel_rot = {0.0f, 0.0f, 0.0f, 1.0f};
	REQUIRE(boil_joint_create(w, &jd, &j_wheel) == BOIL_OK);
	const float dmin[6] = {0.0f, 0.0f, 0.0f, 0.0f, -0.4f, 0.0f};
	const float dmax[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.4f, 0.0f};
	REQUIRE(boil_joint_set_six_dof_limits(w, j_wheel, 0x10u, dmin, dmax) == BOIL_OK);

	const double dt = 1.0 / 60.0;
	for (int i = 0; i < 60; ++i) {
		REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
		BoilWorldPose wp{};
		REQUIRE(boil_body_get_pose(w, wheel, &wp) == BOIL_OK);
		// Wheel X-axis in world frame = q * (1, 0, 0). Steer = projection on Z, camber = projection on Y.
		const double qx = wp.rotation.x, qy = wp.rotation.y, qz = wp.rotation.z, qw = wp.rotation.w;
		const double ex_y = 2.0 * (qx * qy + qw * qz);
		const double ex_z = 2.0 * (qx * qz - qw * qy);
		CHECK(std::abs(ex_y) < 0.08);
		CHECK(std::abs(ex_z) < 0.15);
	}
	BoilVec3d wl{}, wa{};
	REQUIRE(boil_body_get_velocity(w, wheel, &wl, &wa) == BOIL_OK);
	CHECK(wa.x > 10.0);

	// Rebind hinge from Y axis to Z axis via boil_joint_rebind_ex + verify JNT1 checkpoint round-trip.
	BoilHandle base_b{}, arm_b{}, j_hinge{};
	bd.motion_type = BOIL_MOTION_STATIC; bd.position = make_pos(10.0, 2.0, 0.0); bd.angular_velocity = {};
	REQUIRE(boil_body_create(w, &bd, &base_b) == BOIL_OK);
	bd.motion_type = BOIL_MOTION_DYNAMIC; bd.position = make_pos(10.0, 2.0, 2.0);
	REQUIRE(boil_body_create(w, &bd, &arm_b) == BOIL_OK);
	BoilJointDesc hd = boil_joint_desc_default();
	hd.kind = 3u; // Hinge
	hd.body_a = base_b; hd.body_b = arm_b;
	hd.local_pos_a = {0.0f, 0.0f, 1.0f}; hd.local_pos_b = {0.0f, 0.0f, -1.0f};
	hd.local_axis_a = {0.0f, 1.0f, 0.0f}; hd.local_axis_b = {0.0f, 1.0f, 0.0f};
	hd.local_normal_a = {1.0f, 0.0f, 0.0f}; hd.local_normal_b = {1.0f, 0.0f, 0.0f};
	hd.ref_rel_rot = {0.0f, 0.0f, 0.0f, 1.0f};
	REQUIRE(boil_joint_create(w, &hd, &j_hinge) == BOIL_OK);
	REQUIRE(boil_joint_rebind_ex(
		w, j_hinge,
		base_b, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f},
		arm_b, {0.0f, 0.0f, -1.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f},
		{0.0f, 0.0f, 0.0f, 1.0f}, false) == BOIL_OK);
	REQUIRE(boil_joint_set_fatigue_yield(w, j_hinge, 250.0f, 0.4f, 500.0f) == BOIL_OK);
	REQUIRE(boil_joint_set_collide_connected(w, j_hinge, true) == BOIL_OK);

	uint32_t ck_size = 0u;
	REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_size) == BOIL_OK);
	std::vector<uint8_t> ck_before(ck_size);
	REQUIRE(boil_world_export_checkpoint(w, ck_before.data(), ck_size, &ck_size) == BOIL_OK);

	// Mutate back to Y axis + different fatigue/yield/collide, then import checkpoint to restore Z axis.
	REQUIRE(boil_joint_rebind_ex(
		w, j_hinge,
		base_b, {0.0f, 0.0f, 1.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f},
		arm_b, {0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f},
		{0.0f, 0.0f, 0.0f, 1.0f}, false) == BOIL_OK);
	REQUIRE(boil_joint_set_fatigue_yield(w, j_hinge, 10.0f, 0.1f, 20.0f) == BOIL_OK);
	REQUIRE(boil_joint_set_collide_connected(w, j_hinge, false) == BOIL_OK);
	REQUIRE(boil_world_import_checkpoint(w, ck_before.data(), ck_size) == BOIL_OK);

	std::vector<uint8_t> ck_after(ck_size);
	uint32_t ck_after_size = 0u;
	REQUIRE(boil_world_export_checkpoint(w, ck_after.data(), ck_size, &ck_after_size) == BOIL_OK);
	REQUIRE(ck_after_size == ck_size);
	CHECK(ck_after == ck_before);

	// Verify restored hinge spins freely about Z while rigidly locking Y.
	REQUIRE(boil_body_apply_torque(w, arm_b, BoilVec3d{0.0, 20.0, 20.0}) == BOIL_OK);
	REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
	BoilVec3d al{}, aa{};
	REQUIRE(boil_body_get_velocity(w, arm_b, &al, &aa) == BOIL_OK);
	CHECK(std::abs(aa.z) > 0.1);
	CHECK(std::abs(aa.y) < 0.02);
	boil_world_destroy(w);
}

TEST_CASE("PR11_CustomSoftMeshClearIgnoredInvMassVelocitiesAndCheckpoint") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});
	BoilHandle box{}, anchor{}, sb{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.25f, 0.25f, 0.25f}, 0.01f, &box) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = box; bd.motion_type = BOIL_MOTION_STATIC; bd.position = make_pos(0.0, 2.0, 0.0);
	REQUIRE(boil_body_create(w, &bd, &anchor) == BOIL_OK);

	// 5-vertex pyramid canopy: apex pinned (inv_mass = 0), 4 corners dynamic (inv_mass = 1).
	const BoilVec3f verts[5] = {
		{0.0f, 2.0f, 0.0f}, {-1.0f, 1.0f, -1.0f}, {1.0f, 1.0f, -1.0f},
		{1.0f, 1.0f, 1.0f}, {-1.0f, 1.0f, 1.0f}};
	const float inv_m[5] = {0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
	const uint32_t edges[16] = {0, 1, 0, 2, 0, 3, 0, 4, 1, 2, 2, 3, 3, 4, 4, 1};
	const float comps[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.02f, 0.02f, 0.02f, 0.02f};
	const uint32_t tris[12] = {0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1};
	REQUIRE(boil_soft_create_mesh(
		w, make_pos(0.0, 0.0, 0.0), verts, inv_m, 5u, edges, comps, 8u, tris, 4u, &sb) == BOIL_OK);
	uint32_t vc = 0u;
	REQUIRE(boil_soft_vertex_count(w, sb, &vc) == BOIL_OK);
	REQUIRE(vc == 5u);

	REQUIRE(boil_soft_pin_vertex(w, sb, 0u, anchor, BoilVec3f{0.0f, 0.0f, 0.0f}, 0.0f) == BOIL_OK);
	REQUIRE(boil_soft_add_ignored_body(w, sb, anchor) == BOIL_OK);

	// (NULL, 0) sizing probe + set/get velocities round-trip.
	uint32_t vel_count = 0u;
	REQUIRE(boil_soft_get_velocities(w, sb, nullptr, 0u, &vel_count) == BOIL_OK);
	REQUIRE(vel_count == 5u);
	const BoilVec3f set_v[5] = {
		{0.0f, 0.0f, 0.0f}, {1.0f, -0.5f, 0.25f}, {-1.0f, 0.5f, 0.0f},
		{0.0f, -0.25f, 1.0f}, {0.5f, 0.0f, -1.0f}};
	REQUIRE(boil_soft_set_velocities(w, sb, set_v, 5u) == BOIL_OK);
	BoilVec3f got_v[5]{};
	REQUIRE(boil_soft_get_velocities(w, sb, got_v, 5u, &vel_count) == BOIL_OK);
	REQUIRE(vel_count == 5u);
	for (uint32_t i = 0u; i < 5u; ++i) {
		CHECK(got_v[i].x == doctest::Approx(set_v[i].x).epsilon(1.0e-6f));
		CHECK(got_v[i].y == doctest::Approx(set_v[i].y).epsilon(1.0e-6f));
		CHECK(got_v[i].z == doctest::Approx(set_v[i].z).epsilon(1.0e-6f));
	}

	uint32_t ck_size = 0u;
	REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_size) == BOIL_OK);
	std::vector<uint8_t> ck_before(ck_size);
	REQUIRE(boil_world_export_checkpoint(w, ck_before.data(), ck_size, &ck_size) == BOIL_OK);

	// Mutate: clear ignored bodies, detach pin, release apex inverse mass -> apex falls under gravity.
	REQUIRE(boil_soft_clear_ignored_bodies(w, sb) == BOIL_OK);
	uint32_t removed = 0u;
	REQUIRE(boil_soft_detach_pins(w, sb, anchor, &removed) == BOIL_OK);
	CHECK(removed == 1u);
	REQUIRE(boil_soft_set_vertex_inv_mass(w, sb, 0u, 1.0f) == BOIL_OK);
	const double dt = 1.0 / 60.0;
	for (int i = 0; i < 20; ++i) REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
	BoilVec3f pos_mut[5]{};
	uint32_t pc = 0u;
	REQUIRE(boil_soft_get_vertices(w, sb, pos_mut, 5u, &pc) == BOIL_OK);
	CHECK(pos_mut[0].y < 1.75f);

	// Restore SFT1 checkpoint: byte-exact match + apex stays pinned (inv_mass=0 + pin restored).
	REQUIRE(boil_world_import_checkpoint(w, ck_before.data(), ck_size) == BOIL_OK);
	std::vector<uint8_t> ck_after(ck_size);
	uint32_t ck_after_size = 0u;
	REQUIRE(boil_world_export_checkpoint(w, ck_after.data(), ck_size, &ck_after_size) == BOIL_OK);
	REQUIRE(ck_after_size == ck_size);
	CHECK(ck_after == ck_before);
	for (int i = 0; i < 12; ++i) REQUIRE(boil_world_step(w, dt, 1u) == BOIL_OK);
	BoilVec3f pos_rest[5]{};
	REQUIRE(boil_soft_get_vertices(w, sb, pos_rest, 5u, &pc) == BOIL_OK);
	CHECK(pos_rest[0].y == doctest::Approx(2.0f).epsilon(1.0e-4f));
	boil_world_destroy(w);
}

TEST_CASE("PR12_IsUnitScaleFastPathAndDegenerateScale") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});
	BoilHandle floor_box{}, child_box{}, floor_b{}, comp_unit{}, body_unit{}, comp_degen{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{10.0f, 0.5f, 10.0f}, 0.01f, &floor_box) == BOIL_OK);
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &child_box) == BOIL_OK);

	BoilBodyDesc fb = boil_body_desc_default();
	fb.shape = floor_box; fb.motion_type = BOIL_MOTION_STATIC; fb.position = make_pos(0.0, -0.5, 0.0);
	REQUIRE(boil_body_create(w, &fb, &floor_b) == BOIL_OK);

	BoilCompoundChildExDesc c_unit{child_box, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, 0xFFFFFFFFu, 1u};
	REQUIRE(boil_shape_create_compound_ex(w, &c_unit, 1u, &comp_unit) == BOIL_OK);

	BoilCompoundChildExDesc c_degen{child_box, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, 0xFFFFFFFFu, 2u};
	CHECK(boil_shape_create_compound_ex(w, &c_degen, 1u, &comp_degen) == BOIL_ERR_INVALID_ARGUMENT);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = comp_unit; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 5.0f; bd.position = make_pos(0.0, 1.5, 0.0);
	REQUIRE(boil_body_create(w, &bd, &body_unit) == BOIL_OK);
	for (int i = 0; i < 90; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	BoilWorldPose wp{};
	REQUIRE(boil_body_get_pose(w, body_unit, &wp) == BOIL_OK);
	CHECK(wp.position.local_y > 0.35);
	CHECK(wp.position.local_y < 0.65);
	boil_world_destroy(w);

	// Direct narrowphase_batch inline fast-path check: (1,1,1) collides; (1,0,0) is rejected cleanly.
	boil::geom::ShapeStore store;
	const auto fl_s = store.add_primitive(boil::geom::ConvexPrimitive::make_box(boil::math::SimdVec3(5.0f, 0.5f, 5.0f), 0.01f));
	const auto bx_s = store.add_primitive(boil::geom::ConvexPrimitive::make_box(boil::math::SimdVec3(0.5f, 0.5f, 0.5f), 0.01f));
	REQUIRE(fl_s.ok());
	REQUIRE(bx_s.ok());
	const boil::geom::ShapeRecord *bx_rec = store.find(bx_s.value());
	const boil::geom::ShapeRecord *fl_rec = store.find(fl_s.value());
	REQUIRE(bx_rec != nullptr);
	REQUIRE(fl_rec != nullptr);
	auto make_comp = [&](boil::math::SimdVec3 sc) {
		const boil::geom::CompoundChild ch{bx_s.value(), boil::math::SimdVec3::zero(), boil::math::SimdQuat::identity(), sc, bx_rec->local_bounds};
		auto lay = boil::geom::CompoundLayout::build(std::span<const boil::geom::CompoundChild>(&ch, 1u));
		REQUIRE(lay.ok());
		auto sh = store.add_compound(std::move(lay.value()));
		REQUIRE(sh.ok());
		return sh.value();
	};
	const auto sh_unit = make_comp(boil::math::SimdVec3(1.0f, 1.0f, 1.0f));
	const auto sh_degen = make_comp(boil::math::SimdVec3(1.0f, 0.0f, 0.0f));
	boil::matter::MaterialTable mats;
	boil::spatial::NarrowphaseConfig cfg{};
	boil::core::AlignedBuffer<boil::spatial::ContactManifold> out;
	const auto tf_fl = boil::math::SimdMat44::from_rotation_translation(boil::math::SimdQuat::identity(), boil::math::SimdVec3(0.0f, -0.5f, 0.0f));
	const auto tf_ch = boil::math::SimdMat44::from_rotation_translation(boil::math::SimdQuat::identity(), boil::math::SimdVec3(0.0f, 0.45f, 0.0f));
	const boil::geom::LocalBounds b_fl{boil::math::SimdVec3(-5.0f, -1.0f, -5.0f), boil::math::SimdVec3(5.0f, 0.0f, 5.0f)};
	const boil::geom::LocalBounds b_ch{boil::math::SimdVec3(-0.5f, -0.05f, -0.5f), boil::math::SimdVec3(0.5f, 0.95f, 0.5f)};
	CHECK(boil::spatial::np_batch::try_collide_small_compound_inline(
		0u, 1u, boil::matter::SpacePos::origin(), 0u, 0u, *fl_rec, *store.find(sh_unit),
		tf_fl, tf_ch, b_fl, b_ch, store, mats, cfg, out));
	CHECK(out.size() > 0u);
	out.clear();
	CHECK_FALSE(boil::spatial::np_batch::try_collide_small_compound_inline(
		0u, 1u, boil::matter::SpacePos::origin(), 0u, 0u, *fl_rec, *store.find(sh_degen),
		tf_fl, tf_ch, b_fl, b_ch, store, mats, cfg, out));
	CHECK(out.empty());
}

TEST_CASE("PR12_ExplicitMaterialZeroOverrideAcrossContactsAndAllQueries") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});
	BoilMaterialDesc md{1.2f, 1.2f, 0.0f, 1000.0f, 1.0e5f, 0.2f, 0.55f, 0.47f};
	uint32_t mat_body = 0u;
	REQUIRE(boil_material_register(w, &md, &mat_body) == BOIL_OK);
	REQUIRE(mat_body != 0u);

	BoilHandle box{}, sph{}, comp_zero{}, mesh_zero{}, b_comp{}, b_mesh{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box) == BOIL_OK);
	REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);

	BoilCompoundChildExDesc c_zero{box, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, 0u, 77u};
	REQUIRE(boil_shape_create_compound_ex(w, &c_zero, 1u, &comp_zero) == BOIL_OK);

	const BoilVec3f mverts[4] = {
		{10.0f, 0.0f, -5.0f}, {20.0f, 0.0f, -5.0f}, {20.0f, 0.0f, 5.0f}, {10.0f, 0.0f, 5.0f}};
	const uint32_t midx[6] = {0u, 3u, 1u, 1u, 3u, 2u};
	const uint32_t mmats[2] = {0u, 0u};
	REQUIRE(boil_shape_create_mesh_ex(w, mverts, 4u, midx, 6u, mmats, &mesh_zero) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.motion_type = BOIL_MOTION_STATIC; bd.material_id = mat_body;
	bd.shape = comp_zero; bd.position = make_pos(0.0, 0.5, 0.0);
	REQUIRE(boil_body_create(w, &bd, &b_comp) == BOIL_OK);
	bd.shape = mesh_zero; bd.position = make_pos(0.0, 0.0, 0.0);
	REQUIRE(boil_body_create(w, &bd, &b_mesh) == BOIL_OK);

	const BoilQueryFilter qf = boil_query_filter_default();
	const BoilQuatd id_q{0.0, 0.0, 0.0, 1.0};
	auto check_all_queries = [&](double x, double probe_y, BoilHandle expect_body) {
		BoilRayHit rh{};
		REQUIRE(boil_query_ray_filtered(w, make_pos(x, 3.0, 0.0), BoilVec3d{0.0, -1.0, 0.0}, 10.0, &qf, &rh) == BOIL_OK);
		REQUIRE(rh.hit); CHECK(rh.body.index == expect_body.index); CHECK(rh.material_id == 0u);

		BoilOverlapHit oh[4]{}; uint32_t cnt = 0u;
		REQUIRE(boil_query_overlap_sphere_detailed(w, make_pos(x, probe_y, 0.0), 0.75, &qf, oh, 4u, &cnt) == BOIL_OK);
		REQUIRE(cnt >= 1u); CHECK(oh[0].body.index == expect_body.index); CHECK(oh[0].material_id == 0u);

		cnt = 0u;
		REQUIRE(boil_query_overlap_capsule(w, make_pos(x, probe_y + 0.5, 0.0), make_pos(x, probe_y - 0.5, 0.0), 0.4, &qf, oh, 4u, &cnt) == BOIL_OK);
		REQUIRE(cnt >= 1u); CHECK(oh[0].body.index == expect_body.index); CHECK(oh[0].material_id == 0u);

		BoilOverlapHit cp{}; bool found = false;
		REQUIRE(boil_query_closest_point_filtered(w, make_pos(x, probe_y + 0.6, 0.0), 2.0, &qf, &cp, &found) == BOIL_OK);
		REQUIRE(found); CHECK(cp.body.index == expect_body.index); CHECK(cp.material_id == 0u);

		BoilRayHit sc{};
		REQUIRE(boil_query_shape_cast_capsule_filtered(w, make_pos(x, 3.0, 0.0), id_q, 0.2f, 0.2f, BoilVec3d{0.0, -6.0, 0.0}, &qf, &sc) == BOIL_OK);
		REQUIRE(sc.hit); CHECK(sc.body.index == expect_body.index); CHECK(sc.material_id == 0u);
	};
	check_all_queries(0.0, 0.95, b_comp);
	check_all_queries(15.0, 0.2, b_mesh);

	// Drop dynamic probes onto both bodies and verify drain_contacts reports material_id == 0 (not mat_body).
	BoilHandle p_comp{}, p_mesh{};
	bd = boil_body_desc_default();
	bd.shape = sph; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 2.0f; bd.material_id = mat_body;
	bd.position = make_pos(0.0, 1.8, 0.0);
	REQUIRE(boil_body_create(w, &bd, &p_comp) == BOIL_OK);
	bd.position = make_pos(15.0, 0.8, 0.0);
	REQUIRE(boil_body_create(w, &bd, &p_mesh) == BOIL_OK);
	bool saw_comp = false, saw_mesh = false;
	for (int s = 0; s < 30; ++s) {
		REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilContactEvent evs[16]{}; uint32_t ev_n = 0u;
		REQUIRE(boil_world_drain_contacts(w, evs, 16u, &ev_n) == BOIL_OK);
		for (uint32_t i = 0u; i < ev_n; ++i) {
			const BoilContactEvent &ev = evs[i];
			if (ev.body_a.index == b_comp.index) { CHECK(ev.material_a == 0u); CHECK(ev.material_b == mat_body); saw_comp = true; }
			else if (ev.body_b.index == b_comp.index) { CHECK(ev.material_b == 0u); CHECK(ev.material_a == mat_body); saw_comp = true; }
			if (ev.body_a.index == b_mesh.index) { CHECK(ev.material_a == 0u); CHECK(ev.material_b == mat_body); saw_mesh = true; }
			else if (ev.body_b.index == b_mesh.index) { CHECK(ev.material_b == 0u); CHECK(ev.material_a == mat_body); saw_mesh = true; }
		}
	}
	CHECK(saw_comp);
	CHECK(saw_mesh);
	boil_world_destroy(w);
}

TEST_CASE("PR12_SixDofSteeredSpinningWheelAndCppLimitsMask") {
	constexpr double kPi = 3.14159265358979323846;
	// 1. C11 SixDof steered + spinning wheel at 35 deg and 85 deg steer angles.
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		BoilHandle box{}, chassis{}, wheel{}, joint{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = box; bd.motion_type = BOIL_MOTION_STATIC; bd.position = make_pos(0.0, 2.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &chassis) == BOIL_OK);
		bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 5.0f; bd.inertia_diag = BoilVec3f{1.0f, 1.0f, 1.0f};
		bd.linear_damping = 0.0f; bd.angular_damping = 0.0f;
		REQUIRE(boil_body_create(w, &bd, &wheel) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, wheel, false) == BOIL_OK);

		BoilJointDesc jd = boil_joint_desc_default();
		jd.kind = 7u; /* SixDof */
		jd.body_a = chassis; jd.body_b = wheel;
		jd.dof_locked_mask = 0x25u; /* Lock Tx, Tz, Rz (camber); Ty limited, Rx free spin, Ry limited steer. */
		jd.local_axis_a = {1.0f, 0.0f, 0.0f}; jd.local_axis_b = {1.0f, 0.0f, 0.0f};
		jd.local_normal_a = {0.0f, 1.0f, 0.0f}; jd.local_normal_b = {0.0f, 1.0f, 0.0f};
		jd.ref_rel_rot = {0.0f, 0.0f, 0.0f, 1.0f};
		REQUIRE(boil_joint_create(w, &jd, &joint) == BOIL_OK);
		const float dmin[6] = {0.0f, -0.2f, 0.0f, 0.0f, -1.55f, 0.0f};
		const float dmax[6] = {0.0f, 0.2f, 0.0f, 0.0f, 1.55f, 0.0f};
		REQUIRE(boil_joint_set_six_dof_limits(w, joint, 0x12u, dmin, dmax) == BOIL_OK);
		REQUIRE(boil_joint_set_dof_motor(w, joint, 3u, 1u, 10.0f, 100.0f, 0.0f, 0.0f) == BOIL_OK);

		for (const double deg : {35.0, 85.0}) {
			const float target_steer = static_cast<float>(deg * kPi / 180.0);
			REQUIRE(boil_joint_set_dof_motor(w, joint, 4u, 2u, target_steer, 100.0f, 200.0f, 25.0f) == BOIL_OK);
			for (int s = 0; s < 120; ++s) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
			BoilWorldPose wp{}; BoilVec3d lv{}, av{};
			REQUIRE(boil_body_get_pose(w, wheel, &wp) == BOIL_OK);
			REQUIRE(boil_body_get_velocity(w, wheel, &lv, &av) == BOIL_OK);
			const double qx = wp.rotation.x, qy = wp.rotation.y, qz = wp.rotation.z, qw = wp.rotation.w;
			const double ax = 1.0 - 2.0 * (qy * qy + qz * qz);
			const double ay = 2.0 * (qx * qy + qw * qz);
			const double az = 2.0 * (qx * qz - qw * qy);
			const double steer = std::atan2(-az, ax);
			const double spin = av.x * ax + av.y * ay + av.z * az;
			CHECK(steer == doctest::Approx(target_steer).epsilon(0.05));
			CHECK(std::abs(ay) < 0.03);
			CHECK(spin == doctest::Approx(10.0).epsilon(0.5));
		}
		boil_world_destroy(w);
	}

	// 2. C++ JointDesc with dof_limited_mask != 0 and has_limits = false syncs enable_limits properly.
	{
		boil::WorldDesc wd{};
		wd.enable_metal_gpu = false; wd.power_profile = boil::PowerProfile::CpuOnly; wd.worker_threads = 1u;
		auto wr = boil::World::create(wd);
		REQUIRE(wr.ok());
		boil::World *cw = wr.value();
		cw->set_uniform_gravity(boil::Vec3d{0.0, 0.0, 0.0});
		auto sr = cw->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.01f);
		REQUIRE(sr.ok());
		boil::BodyDesc bd{};
		bd.shape = sr.value(); bd.motion_type = boil::MotionType::Static; bd.position = boil::WorldPos::from_meters(0.0, 2.0, 0.0);
		const auto chassis = cw->create_body(bd); REQUIRE(chassis.ok());
		bd.motion_type = boil::MotionType::Dynamic; bd.mass = 5.0f; bd.inertia_diag = boil::Vec3f{1.0f, 1.0f, 1.0f};
		bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		bd.angular_velocity = boil::Vec3d{15.0, 4.0, 0.0};
		const auto wheel = cw->create_body(bd); REQUIRE(wheel.ok());

		boil::JointDesc jd{};
		jd.kind = boil::JointKind::SixDof; jd.body_a = chassis.value(); jd.body_b = wheel.value();
		jd.has_limits = false; jd.dof_locked_mask = 0x27u; jd.dof_limited_mask = 0x10u;
		jd.dof_min[4] = -0.3f; jd.dof_max[4] = 0.3f;
		const auto jh = cw->create_joint(jd); REQUIRE(jh.ok());
		for (int s = 0; s < 60; ++s) {
			REQUIRE(cw->step(1.0 / 60.0, 1u).ok());
			const auto wp = cw->get_body_pose(wheel.value()).value();
			const double qx = wp.rotation.x, qy = wp.rotation.y, qz = wp.rotation.z, qw = wp.rotation.w;
			const double ax = 1.0 - 2.0 * (qy * qy + qz * qz);
			const double ay = 2.0 * (qx * qy + qw * qz);
			const double az = 2.0 * (qx * qz - qw * qy);
			CHECK(std::abs(std::atan2(-az, ax)) < 0.38);
			CHECK(std::abs(ay) < 0.05);
		}
		const auto w_ang = cw->get_body_angular_velocity(wheel.value()).value();
		const auto wp = cw->get_body_pose(wheel.value()).value();
		const double qx = wp.rotation.x, qy = wp.rotation.y, qz = wp.rotation.z, qw = wp.rotation.w;
		const double ax = 1.0 - 2.0 * (qy * qy + qz * qz);
		const double ay = 2.0 * (qx * qy + qw * qz);
		const double az = 2.0 * (qx * qz - qw * qy);
		CHECK((w_ang.x * ax + w_ang.y * ay + w_ang.z * az) > 10.0);
		boil::World::destroy(cw);
	}
}

TEST_CASE("PR12_JointReactionImpulseInvarianceAcrossSubstepsAndLocalSubsteps") {
	auto run_cfg = [](uint32_t substeps, uint8_t min_sub, float break_force, bool &out_broken, float &out_force_mag, float &out_force_y) {
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});
		BoilHandle box{}, weight{}, joint{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = box; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 10.0f;
		bd.inertia_diag = BoilVec3f{2.0f, 2.0f, 2.0f}; bd.position = make_pos(0.0, 0.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &weight) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, weight, false) == BOIL_OK);
		REQUIRE(boil_body_set_solver_overrides(w, weight, 0u, 0u, min_sub) == BOIL_OK);

		BoilJointDesc jd = boil_joint_desc_default();
		jd.kind = 0u; /* Fixed */
		jd.body_a = BoilHandle{0xFFFFFFFFu, 0u}; jd.body_b = weight;
		jd.has_world_anchor = true; jd.world_anchor = make_pos(0.0, 0.0, 0.0);
		jd.break_force = break_force; jd.break_torque = 1.0e9f;
		REQUIRE(boil_joint_create(w, &jd, &joint) == BOIL_OK);
		const double dt = 1.0 / 60.0;
		for (int i = 0; i < 6; ++i) REQUIRE(boil_world_step(w, dt, substeps) == BOIL_OK);
		out_broken = boil_joint_is_broken(w, joint);
		BoilJointReactionEx rx{};
		REQUIRE(boil_joint_get_reaction_ex(w, joint, &rx) == BOIL_OK);
		out_force_mag = static_cast<float>(rx.linear_impulse / dt);
		out_force_y = static_cast<float>(rx.linear_impulse_vec.y / dt);
		boil_world_destroy(w);
	};
	const struct Cfg { uint32_t substeps; uint8_t min_sub; } cfgs[3] = {{1u, 1u}, {1u, 4u}, {3u, 2u}};
	for (const Cfg &c : cfgs) {
		bool brk_hi = true, brk_lo = false;
		float fm_hi = 0.0f, fy_hi = 0.0f, fm_lo = 0.0f, fy_lo = 0.0f;
		run_cfg(c.substeps, c.min_sub, 150.0f, brk_hi, fm_hi, fy_hi);
		run_cfg(c.substeps, c.min_sub, 80.0f, brk_lo, fm_lo, fy_lo);
		CHECK_FALSE(brk_hi);
		CHECK(fm_hi == doctest::Approx(100.0f).epsilon(0.05));
		CHECK(fy_hi == doctest::Approx(100.0f).epsilon(0.05));
		CHECK(brk_lo);
	}
}

TEST_CASE("PR13_CharacterDesiredVelocityOnFramedNonSeated") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
	BoilHandle ship_sh{}, ship{}, ch{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{10.0f, 0.5f, 10.0f}, 0.01f, &ship_sh) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = ship_sh; bd.motion_type = BOIL_MOTION_KINEMATIC;
	bd.position = make_pos(0.0, 0.0, 0.0);
	bd.linear_velocity = BoilVec3d{20.0, 0.0, 0.0};
	REQUIRE(boil_body_create(w, &bd, &ship) == BOIL_OK);

	BoilCharacterDesc cd = boil_character_desc_default();
	cd.position = make_pos(0.0, 3.0, 0.0);
	cd.half_height = 0.6f; cd.radius = 0.3f; cd.mass = 80.0f;
	cd.apply_gravity = false;
	REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);

	BoilCharacterFrameDesc fd{};
	fd.ref_body = ship;
	fd.local_pos = BoilVec3f{0.0f, 3.0f, 0.0f};
	fd.local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f};
	fd.local_vel = BoilVec3f{0.0f, 0.0f, 0.0f};
	fd.attached = true; fd.seated = false; fd.zero_g = true;
	REQUIRE(boil_character_set_frame_ex(w, ch, &fd, false) == BOIL_OK);
	REQUIRE(boil_character_set_velocity(w, ch, BoilVec3d{3.0, 1.0, -2.0}, false) == BOIL_OK);

	constexpr double kDt = 1.0 / 60.0;
	for (int i = 0; i < 10; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
	const double total_t = 10.0 * kDt;

	BoilWorldPose sp{};
	BoilCharacterStateEx cs{};
	REQUIRE(boil_body_get_pose(w, ship, &sp) == BOIL_OK);
	REQUIRE(boil_character_get_state_ex(w, ch, &cs) == BOIL_OK);
	CHECK(sp.position.local_x == doctest::Approx(20.0 * total_t).epsilon(1.0e-3));
	CHECK((cs.position.local_x - sp.position.local_x) == doctest::Approx(3.0 * total_t).epsilon(0.05));
	CHECK((cs.position.local_y - sp.position.local_y - 3.0) == doctest::Approx(1.0 * total_t).epsilon(0.05));
	CHECK((cs.position.local_z - sp.position.local_z) == doctest::Approx(-2.0 * total_t).epsilon(0.05));
	boil_world_destroy(w);
}

TEST_CASE("PR13_CharacterSetPoseOnMovingShipNoVelocityDoubleCount") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
	BoilHandle ship_sh{}, ship{}, ch{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{10.0f, 0.5f, 10.0f}, 0.01f, &ship_sh) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = ship_sh; bd.motion_type = BOIL_MOTION_KINEMATIC;
	bd.position = make_pos(0.0, 0.0, 0.0);
	bd.linear_velocity = BoilVec3d{100.0, 0.0, 0.0};
	REQUIRE(boil_body_create(w, &bd, &ship) == BOIL_OK);

	BoilCharacterDesc cd = boil_character_desc_default();
	cd.position = make_pos(0.0, 1.5, 0.0);
	cd.half_height = 0.5f; cd.radius = 0.3f; cd.mass = 80.0f;
	cd.apply_gravity = false;
	REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);

	BoilCharacterFrameDesc fd{};
	fd.ref_body = ship;
	fd.local_pos = BoilVec3f{0.0f, 1.5f, 0.0f};
	fd.local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f};
	fd.local_vel = BoilVec3f{0.0f, 0.0f, 0.0f};
	fd.attached = true; fd.seated = false; fd.zero_g = true;
	REQUIRE(boil_character_set_frame_ex(w, ch, &fd, false) == BOIL_OK);

	BoilWorldPose sp0{};
	REQUIRE(boil_body_get_pose(w, ship, &sp0) == BOIL_OK);
	const BoilWorldPos target_pos = make_pos(sp0.position.local_x + 1.0, sp0.position.local_y + 1.5, sp0.position.local_z);
	REQUIRE(boil_character_set_pose(w, ch, target_pos, BoilVec3d{100.0, 0.0, 0.0}) == BOIL_OK);

	BoilCharacterFrameDesc got{};
	REQUIRE(boil_character_get_frame(w, ch, &got) == BOIL_OK);
	CHECK(std::abs(got.local_vel.x) < 1.0e-3f);
	CHECK(std::abs(got.local_vel.y) < 1.0e-3f);
	CHECK(std::abs(got.local_vel.z) < 1.0e-3f);

	for (int i = 0; i < 10; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	BoilWorldPose sp{};
	BoilCharacterStateEx cs{};
	REQUIRE(boil_body_get_pose(w, ship, &sp) == BOIL_OK);
	REQUIRE(boil_character_get_state_ex(w, ch, &cs) == BOIL_OK);
	REQUIRE(boil_character_get_frame(w, ch, &got) == BOIL_OK);
	CHECK(std::abs((cs.position.local_x - sp.position.local_x) - 1.0) < 1.0e-2);
	CHECK(std::abs((cs.position.local_y - sp.position.local_y) - 1.5) < 1.0e-2);
	CHECK(std::abs(cs.position.local_z - sp.position.local_z) < 1.0e-2);
	CHECK(std::abs(got.local_vel.x) < 1.0e-2f);
	CHECK(std::abs(got.local_vel.y) < 1.0e-2f);
	CHECK(std::abs(got.local_vel.z) < 1.0e-2f);
	boil_world_destroy(w);
}

TEST_CASE("PR13_CharacterAndVehicleIgnoreSensorBodies") {
	// 1. Character walks straight through a layer-0 static sensor wall.
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -9.81, 0.0});
		BoilHandle floor_sh{}, wall_sh{}, floor_b{}, wall_b{}, ch{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{20.0f, 0.5f, 20.0f}, 0.01f, &floor_sh) == BOIL_OK);
		REQUIRE(boil_shape_create_box(w, BoilVec3f{0.25f, 2.0f, 5.0f}, 0.01f, &wall_sh) == BOIL_OK);

		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = floor_sh; bd.motion_type = BOIL_MOTION_STATIC; bd.position = make_pos(0.0, -0.5, 0.0);
		REQUIRE(boil_body_create(w, &bd, &floor_b) == BOIL_OK);
		bd.shape = wall_sh; bd.position = make_pos(2.0, 1.5, 0.0); bd.layer = 0u;
		REQUIRE(boil_body_create(w, &bd, &wall_b) == BOIL_OK);
		REQUIRE(boil_body_set_is_sensor(w, wall_b, true) == BOIL_OK);

		BoilCharacterDesc cd = boil_character_desc_default();
		cd.position = make_pos(0.0, 1.0, 0.0);
		cd.half_height = 0.5f; cd.radius = 0.3f; cd.mass = 80.0f;
		cd.collision_mask = UINT64_MAX; cd.apply_gravity = true;
		REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);
		for (int i = 0; i < 60; ++i) {
			REQUIRE(boil_character_set_velocity(w, ch, BoilVec3d{5.0, 0.0, 0.0}, true) == BOIL_OK);
			REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		}
		BoilCharacterState cs{};
		REQUIRE(boil_character_get_state(w, ch, &cs) == BOIL_OK);
		CHECK(cs.position.local_x > 4.0);
		boil_world_destroy(w);
	}

	// 2. Vehicle wheels fall through a static sensor platform above the real ground.
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -9.81, 0.0});
		BoilHandle floor_sh{}, plat_sh{}, chassis_sh{}, floor_b{}, plat_b{}, chassis{}, veh{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{20.0f, 0.5f, 20.0f}, 0.01f, &floor_sh) == BOIL_OK);
		REQUIRE(boil_shape_create_box(w, BoilVec3f{10.0f, 0.2f, 10.0f}, 0.01f, &plat_sh) == BOIL_OK);
		REQUIRE(boil_shape_create_box(w, BoilVec3f{1.0f, 0.4f, 2.0f}, 0.01f, &chassis_sh) == BOIL_OK);

		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = floor_sh; bd.motion_type = BOIL_MOTION_STATIC; bd.position = make_pos(0.0, -0.5, 0.0);
		REQUIRE(boil_body_create(w, &bd, &floor_b) == BOIL_OK);
		bd.shape = plat_sh; bd.position = make_pos(0.0, 3.0, 0.0); bd.layer = 0u;
		REQUIRE(boil_body_create(w, &bd, &plat_b) == BOIL_OK);
		REQUIRE(boil_body_set_is_sensor(w, plat_b, true) == BOIL_OK);

		bd = boil_body_desc_default();
		bd.shape = chassis_sh; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 1000.0f;
		bd.position = make_pos(0.0, 4.2, 0.0);
		REQUIRE(boil_body_create(w, &bd, &chassis) == BOIL_OK);

		BoilWheelDesc wheels[4]{};
		const BoilVec3f offsets[4] = {
			{-0.8f, -0.3f, 1.2f}, {0.8f, -0.3f, 1.2f}, {-0.8f, -0.3f, -1.2f}, {0.8f, -0.3f, -1.2f}};
		for (int i = 0; i < 4; ++i) {
			wheels[i] = boil_wheel_desc_default();
			wheels[i].local_attach = offsets[i];
			wheels[i].min_len = 0.1f; wheels[i].max_len = 0.6f; wheels[i].wheel_radius = 0.35f;
			wheels[i].spring_k = 30000.0f; wheels[i].damper_c = 4000.0f;
		}
		REQUIRE(boil_vehicle_create(w, 0u, chassis, wheels, 4u, 1500.0f, &veh) == BOIL_OK);
		for (int i = 0; i < 90; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilWorldPose vp{};
		REQUIRE(boil_body_get_pose(w, chassis, &vp) == BOIL_OK);
		CHECK(vp.position.local_y < 2.0);
		CHECK(vp.position.local_y > 0.3);
		boil_world_destroy(w);
	}
}

TEST_CASE("PR13_CheckpointJnt1PreservesDisplacedGroundAnchor") {
	for (const uint8_t kind : {uint8_t{2u} /* Distance */, uint8_t{4u} /* Slider */}) {
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});
		BoilHandle box_sh{}, box{}, joint{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box_sh) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = box_sh; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 2.0f;
		bd.inertia_diag = BoilVec3f{1.0f, 1.0f, 1.0f}; bd.position = make_pos(0.0, 5.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &box) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, box, false) == BOIL_OK);

		BoilJointDesc jd = boil_joint_desc_default();
		jd.kind = kind;
		jd.body_a = BoilHandle{0xFFFFFFFFu, 0u}; jd.body_b = box;
		jd.has_world_anchor = true; jd.world_anchor = make_pos(0.0, 5.0, 0.0);
		jd.local_pos_b = BoilVec3f{0.0f, 0.0f, 0.0f};
		jd.local_axis_a = BoilVec3f{0.0f, 1.0f, 0.0f}; jd.local_axis_b = BoilVec3f{0.0f, 1.0f, 0.0f};
		jd.has_limits = true;
		if (kind == 2u) { jd.min_limit = 0.0f; jd.max_limit = 2.0f; }
		else { jd.min_limit = -2.0f; jd.max_limit = 0.0f; }
		REQUIRE(boil_joint_create(w, &jd, &joint) == BOIL_OK);

		// Let box displace downward to y ~= 3.0 under gravity while anchor remains at (0, 5, 0).
		for (int i = 0; i < 60; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilWorldPose wp_mid{};
		REQUIRE(boil_body_get_pose(w, box, &wp_mid) == BOIL_OK);
		CHECK(wp_mid.position.local_y < 3.5);
		CHECK(wp_mid.position.local_y > 2.5);

		uint32_t ck_size = 0u;
		REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_size) == BOIL_OK);
		std::vector<uint8_t> ck(ck_size);
		REQUIRE(boil_world_export_checkpoint(w, ck.data(), ck_size, &ck_size) == BOIL_OK);

		for (int i = 0; i < 30; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		const uint64_t expected_hash = boil_world_state_hash(w);
		BoilWorldPose wp_exp{};
		REQUIRE(boil_body_get_pose(w, box, &wp_exp) == BOIL_OK);
		CHECK(wp_exp.position.local_y > 2.5);

		// Advance further to perturb state, then import checkpoint and replay 30 steps.
		for (int i = 0; i < 15; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		REQUIRE(boil_world_import_checkpoint(w, ck.data(), ck_size) == BOIL_OK);
		for (int i = 0; i < 30; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		const uint64_t replayed_hash = boil_world_state_hash(w);
		BoilWorldPose wp_rep{};
		REQUIRE(boil_body_get_pose(w, box, &wp_rep) == BOIL_OK);
		CHECK(replayed_hash == expected_hash);
		CHECK(wp_rep.position.local_y == doctest::Approx(wp_exp.position.local_y).epsilon(1.0e-5));
		CHECK(wp_rep.position.local_y > 2.5);
		boil_world_destroy(w);
	}
}

TEST_CASE("PR13_CoplanarMaterialSeamSensorLeafMatAndAutoCompoundInertia") {
	// 1. P2-1: Two coplanar triangles with distinct materials under a seam-straddling box emit both matA & matB.
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});
		BoilMaterialDesc mda{0.8f, 0.7f, 0.0f, 1000.0f, 1.0e5f, 0.2f, 0.55f, 0.47f};
		BoilMaterialDesc mdb{0.2f, 0.15f, 0.0f, 1000.0f, 1.0e5f, 0.2f, 0.55f, 0.47f};
		uint32_t mat_a = 0u, mat_b = 0u;
		REQUIRE(boil_material_register(w, &mda, &mat_a) == BOIL_OK);
		REQUIRE(boil_material_register(w, &mdb, &mat_b) == BOIL_OK);
		REQUIRE(mat_a != mat_b);

		const BoilVec3f verts[4] = {
			{-5.0f, 0.0f, -5.0f}, {-5.0f, 0.0f, 5.0f}, {5.0f, 0.0f, 5.0f}, {5.0f, 0.0f, -5.0f}};
		const uint32_t idx[6] = {0u, 1u, 2u, 0u, 2u, 3u};
		const uint32_t tmats[2] = {mat_a, mat_b};
		BoilHandle mesh_sh{}, box_sh{}, floor_b{}, dyn_b{};
		REQUIRE(boil_shape_create_mesh_ex(w, verts, 4u, idx, 6u, tmats, &mesh_sh) == BOIL_OK);
		REQUIRE(boil_shape_create_box(w, BoilVec3f{2.0f, 0.5f, 2.0f}, 0.01f, &box_sh) == BOIL_OK);

		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = mesh_sh; bd.motion_type = BOIL_MOTION_STATIC; bd.material_id = 0u;
		bd.position = make_pos(0.0, 0.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &floor_b) == BOIL_OK);
		bd.shape = box_sh; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 5.0f; bd.material_id = 0u;
		bd.position = make_pos(0.0, 0.55, 0.0);
		REQUIRE(boil_body_create(w, &bd, &dyn_b) == BOIL_OK);

		bool saw_a = false, saw_b = false;
		for (int s = 0; s < 20; ++s) {
			REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
			BoilContactEvent evs[32]{}; uint32_t ev_n = 0u;
			REQUIRE(boil_world_drain_contacts(w, evs, 32u, &ev_n) == BOIL_OK);
			for (uint32_t i = 0u; i < ev_n; ++i) {
				const uint32_t m_fl = (evs[i].body_a.index == floor_b.index) ? evs[i].material_a
					: ((evs[i].body_b.index == floor_b.index) ? evs[i].material_b : UINT32_MAX);
				if (m_fl == mat_a) saw_a = true;
				if (m_fl == mat_b) saw_b = true;
			}
		}
		CHECK(saw_a);
		CHECK(saw_b);

		// 2. P2-2: Sensor body with compound child material mat_b (body mat_a) emits sensor ContactEvent with mat_b.
		BoilHandle cbox_sh{}, comp_sh{}, sph_sh{}, sen_b{}, probe_b{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{1.0f, 1.0f, 1.0f}, 0.01f, &cbox_sh) == BOIL_OK);
		BoilCompoundChildExDesc child{cbox_sh, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}, mat_b, 42u};
		REQUIRE(boil_shape_create_compound_ex(w, &child, 1u, &comp_sh) == BOIL_OK);
		REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph_sh) == BOIL_OK);

		bd = boil_body_desc_default();
		bd.shape = comp_sh; bd.motion_type = BOIL_MOTION_STATIC; bd.material_id = mat_a;
		bd.position = make_pos(20.0, 2.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &sen_b) == BOIL_OK);
		REQUIRE(boil_body_set_is_sensor(w, sen_b, true) == BOIL_OK);

		bd.shape = sph_sh; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 1.0f; bd.material_id = mat_a;
		bd.position = make_pos(20.0, 2.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &probe_b) == BOIL_OK);

		REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilContactEvent evs[32]{}; uint32_t ev_n = 0u;
		REQUIRE(boil_world_drain_contacts(w, evs, 32u, &ev_n) == BOIL_OK);
		bool saw_sensor_mat_b = false;
		for (uint32_t i = 0u; i < ev_n; ++i) {
			if (!evs[i].is_sensor) continue;
			if (evs[i].body_a.index == sen_b.index && evs[i].body_b.index == probe_b.index) {
				CHECK(evs[i].material_a == mat_b); CHECK(evs[i].material_b == mat_a); saw_sensor_mat_b = true;
			} else if (evs[i].body_b.index == sen_b.index && evs[i].body_a.index == probe_b.index) {
				CHECK(evs[i].material_b == mat_b); CHECK(evs[i].material_a == mat_a); saw_sensor_mat_b = true;
			}
		}
		CHECK(saw_sensor_mat_b);
		boil_world_destroy(w);
	}

	// 3. P2-3: Auto-derived full 3x3 inertia on an L-shaped asymmetric compound sets non-identity inertia_rot.
	{
		boil::WorldDesc wd{};
		wd.enable_metal_gpu = false; wd.power_profile = boil::PowerProfile::CpuOnly; wd.worker_threads = 1u;
		auto core_res = boil::world::create_world_core(wd);
		REQUIRE(core_res.ok());
		boil::world::WorldCore *core = core_res.value();
		auto b0 = core->shapes.add_primitive(boil::geom::ConvexPrimitive::make_box(boil::math::SimdVec3(1.0f, 0.25f, 0.25f), 0.01f));
		auto b1 = core->shapes.add_primitive(boil::geom::ConvexPrimitive::make_box(boil::math::SimdVec3(0.25f, 1.0f, 0.25f), 0.01f));
		REQUIRE(b0.ok()); REQUIRE(b1.ok());
		const boil::geom::CompoundChild children[2] = {
			{b0.value(), boil::math::SimdVec3(0.0f, 0.0f, 0.0f), boil::math::SimdQuat::identity(), boil::math::SimdVec3(1.0f, 1.0f, 1.0f),
				{boil::math::SimdVec3(-1.0f, -0.25f, -0.25f), boil::math::SimdVec3(1.0f, 0.25f, 0.25f)}, boil::kInvalidIndex, 0u},
			{b1.value(), boil::math::SimdVec3(1.0f, 1.0f, 0.0f), boil::math::SimdQuat::identity(), boil::math::SimdVec3(1.0f, 1.0f, 1.0f),
				{boil::math::SimdVec3(0.75f, 0.0f, -0.25f), boil::math::SimdVec3(1.25f, 2.0f, 0.25f)}, boil::kInvalidIndex, 0u}};
		auto layout_res = boil::geom::CompoundLayout::build(std::span<const boil::geom::CompoundChild>(children, 2u));
		REQUIRE(layout_res.ok());
		auto comp_res = core->shapes.add_compound(std::move(layout_res.value()));
		REQUIRE(comp_res.ok());

		boil::BodyDesc bd{};
		bd.shape = comp_res.value(); bd.motion_type = boil::MotionType::Dynamic;
		bd.mass = 0.0f; bd.inertia_diag = boil::Vec3f{0.0f, 0.0f, 0.0f};
		bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		auto bh = boil::world::core_create_body(*core, bd);
		REQUIRE(bh.ok());
		const uint32_t slot = core->bodies.slot_of(bh.value());
		const boil::math::SimdQuat iq = core->bodies.inertia_rots()[slot];
		CHECK((iq.x() * iq.x() + iq.y() * iq.y() + iq.z() * iq.z()) > 1.0e-4f);
		boil::world::destroy_world_core(core);
	}
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		BoilHandle b0{}, b1{}, comp{}, body{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{1.0f, 0.25f, 0.25f}, 0.01f, &b0) == BOIL_OK);
		REQUIRE(boil_shape_create_box(w, BoilVec3f{0.25f, 1.0f, 0.25f}, 0.01f, &b1) == BOIL_OK);
		const BoilCompoundChildDesc children[2] = {
			{b0, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
			{b1, {1.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}}};
		REQUIRE(boil_shape_create_compound(w, children, 2u, &comp) == BOIL_OK);

		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = comp; bd.motion_type = BOIL_MOTION_DYNAMIC;
		bd.mass = 0.0f; bd.inertia_diag = BoilVec3f{0.0f, 0.0f, 0.0f};
		bd.linear_damping = 0.0f; bd.angular_damping = 0.0f;
		REQUIRE(boil_body_create(w, &bd, &body) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, body, false) == BOIL_OK);
		for (int i = 0; i < 10; ++i) {
			REQUIRE(boil_body_apply_torque(w, body, BoilVec3d{0.0, 2000.0, 0.0}) == BOIL_OK);
			REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		}
		BoilVec3d lv{}, av{};
		REQUIRE(boil_body_get_velocity(w, body, &lv, &av) == BOIL_OK);
		CHECK(std::abs(av.x) > 1.0e-2);
		boil_world_destroy(w);
	}
}

TEST_CASE("PR14_SoftMeshExTensionOnlyAndDihedralBends") {
	// 1. Tension-only cable collapses under compression; bilateral strut resists compression.
	auto run_compression = [](bool tension_only) -> float {
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		const BoilVec3f verts[2] = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}};
		const float im[2] = {1.0f, 1.0f};
		const uint32_t edges[2] = {0u, 1u};
		const float comp[1] = {0.0f};
		const uint8_t tflag[1] = {tension_only ? uint8_t{1u} : uint8_t{0u}};
		BoilSoftMeshDesc desc{-1.0f, 0.0f, 0.0f, 4u, 8u, false};
		BoilHandle sb{};
		REQUIRE(boil_soft_create_mesh_ex(
			w, make_pos(0.0, 0.0, 0.0), verts, im, 2u, edges, comp, tflag, 1u, nullptr, 0u, &desc, &sb) == BOIL_OK);
		const BoilVec3f vels[2] = {{1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}};
		REQUIRE(boil_soft_set_velocities(w, sb, vels, 2u) == BOIL_OK);
		for (int i = 0; i < 12; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilVec3f out_v[2]{};
		uint32_t vc = 0u;
		REQUIRE(boil_soft_get_vertices(w, sb, out_v, 2u, &vc) == BOIL_OK);
		boil_world_destroy(w);
		return out_v[1].x - out_v[0].x;
	};
	const float dist_tension = run_compression(true);
	const float dist_bilateral = run_compression(false);
	CHECK(dist_tension < 0.70f);
	CHECK(dist_bilateral == doctest::Approx(1.0f).epsilon(0.05f));

	// 2. Auto-generated dihedral bends resist folding across shared interior edge vs disabled (< 0).
	auto run_fold = [](float bend_comp) -> float {
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});
		const BoilVec3f verts[4] = {
			{0.0f, 0.0f, -0.5f}, {-1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.5f}, {1.0f, 0.0f, 0.0f}};
		const float im[4] = {0.0f, 0.0f, 0.0f, 1.0f};
		const uint32_t edges[10] = {0u, 1u, 1u, 2u, 2u, 0u, 0u, 3u, 3u, 2u};
		const float ecomp[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
		const uint32_t tris[6] = {0u, 1u, 2u, 0u, 2u, 3u};
		BoilSoftMeshDesc desc{bend_comp, 0.0f, 0.0f, 4u, 8u, false};
		BoilHandle sb{};
		REQUIRE(boil_soft_create_mesh_ex(
			w, make_pos(0.0, 5.0, 0.0), verts, im, 4u, edges, ecomp, nullptr, 5u, tris, 2u, &desc, &sb) == BOIL_OK);
		for (int i = 0; i < 30; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilVec3f out_v[4]{};
		uint32_t vc = 0u;
		REQUIRE(boil_soft_get_vertices(w, sb, out_v, 4u, &vc) == BOIL_OK);
		boil_world_destroy(w);
		return out_v[3].y;
	};
	const float flap_stiff = run_fold(1.0e-5f);
	const float flap_free = run_fold(-1.0f);
	CHECK(flap_stiff > flap_free + 0.10f);

	// 3. boil_soft_set_params preserves heterogeneous compliances when passed negative compliances.
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
	const BoilVec3f verts[3] = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {2.0f, 0.0f, 0.0f}};
	const float im[3] = {0.0f, 1.0f, 1.0f};
	const uint32_t edges[4] = {0u, 1u, 1u, 2u};
	const float ecomp[2] = {0.0f, 0.25f};
	BoilHandle sb{};
	REQUIRE(boil_soft_create_mesh_ex(
		w, make_pos(0.0, 0.0, 0.0), verts, im, 3u, edges, ecomp, nullptr, 2u, nullptr, 0u, nullptr, &sb) == BOIL_OK);
	REQUIRE(boil_soft_set_params(w, sb, -1.0f, -1.0f, 1.5f, 0.02f, 4u, 6u) == BOIL_OK);
	CHECK(boil_soft_set_params(w, sb, std::numeric_limits<float>::quiet_NaN(), -1.0f, 1.0f, 0.0f, 2u, 4u) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_soft_set_params(w, sb, -1.0f, -std::numeric_limits<float>::infinity(), 1.0f, 0.0f, 2u, 4u) == BOIL_ERR_INVALID_ARGUMENT);
	REQUIRE(boil_soft_apply_impulse(w, sb, 2u, BoilVec3f{20.0f, 0.0f, 0.0f}) == BOIL_OK);
	for (int i = 0; i < 6; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	BoilVec3f out_v[3]{};
	uint32_t vc = 0u;
	REQUIRE(boil_soft_get_vertices(w, sb, out_v, 3u, &vc) == BOIL_OK);
	const float stretch_stiff = (out_v[1].x - out_v[0].x) - 1.0f;
	const float stretch_soft = (out_v[2].x - out_v[1].x) - 1.0f;
	CHECK(stretch_soft > stretch_stiff * 2.0f + 0.05f);
	boil_world_destroy(w);
}

TEST_CASE("PR14_SoftEdgeRestLengthsAndPinReaction") {
	// 1. In-place edge rest lengths (full NULL indices + selective indexed update) and wake-on-change.
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		const BoilVec3f verts[3] = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {2.0f, 0.0f, 0.0f}};
		const float im[3] = {0.0f, 1.0f, 1.0f};
		const uint32_t edges[4] = {0u, 1u, 1u, 2u};
		const float comp[2] = {0.0f, 0.0f};
		BoilSoftMeshDesc desc{-1.0f, 0.0f, 0.5f, 4u, 8u, false};
		BoilHandle sb{};
		REQUIRE(boil_soft_create_mesh_ex(
			w, make_pos(0.0, 0.0, 0.0), verts, im, 3u, edges, comp, nullptr, 2u, nullptr, 0u, &desc, &sb) == BOIL_OK);

		CHECK(boil_soft_set_edge_rest_lengths(w, sb, nullptr, nullptr, 2u) == BOIL_ERR_INVALID_ARGUMENT);
		const float bad_len = -0.1f;
		CHECK(boil_soft_set_edge_rest_lengths(w, sb, nullptr, &bad_len, 1u) == BOIL_ERR_INVALID_ARGUMENT);
		const uint32_t bad_idx = 5u;
		const float good_len = 0.5f;
		CHECK(boil_soft_set_edge_rest_lengths(w, sb, &bad_idx, &good_len, 1u) == BOIL_ERR_INVALID_ARGUMENT);

		REQUIRE(boil_soft_set_sleeping(w, sb, true) == BOIL_OK);
		const float full_lens[2] = {0.4f, 0.6f};
		REQUIRE(boil_soft_set_edge_rest_lengths(w, sb, nullptr, full_lens, 2u) == BOIL_OK);
		CHECK_FALSE(boil_soft_is_sleeping(w, sb));
		for (int i = 0; i < 60; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilVec3f out_v[3]{};
		uint32_t vc = 0u;
		REQUIRE(boil_soft_get_vertices(w, sb, out_v, 3u, &vc) == BOIL_OK);
		CHECK(std::abs(out_v[1].x - out_v[0].x) == doctest::Approx(0.4f).epsilon(0.03f));
		CHECK(std::abs(out_v[2].x - out_v[1].x) == doctest::Approx(0.6f).epsilon(0.03f));

		// Selective indexed update expands only edge 1 -> 1.5 m, leaving edge 0 at 0.4 m.
		const uint32_t idx1 = 1u;
		const float len1 = 1.5f;
		REQUIRE(boil_soft_set_edge_rest_lengths(w, sb, &idx1, &len1, 1u) == BOIL_OK);
		for (int i = 0; i < 60; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		REQUIRE(boil_soft_get_vertices(w, sb, out_v, 3u, &vc) == BOIL_OK);
		CHECK(std::abs(out_v[1].x - out_v[0].x) == doctest::Approx(0.4f).epsilon(0.03f));
		CHECK(std::abs(out_v[2].x - out_v[1].x) == doctest::Approx(1.5f).epsilon(0.03f));
		boil_world_destroy(w);
	}

	// 2. Pin reaction readout: Dynamic & Static anchors, lever-arm torque, body_filter, substeps > 1.
	for (const uint32_t outer_substeps : {1u, 4u}) {
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});
		BoilHandle box_sh{}, dyn_anchor{}, stat_anchor{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box_sh) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = box_sh; bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 1.0e5f;
		bd.inertia_diag = BoilVec3f{1.0e6f, 1.0e6f, 1.0e6f};
		bd.position = make_pos(0.0, 5.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &dyn_anchor) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, dyn_anchor, false) == BOIL_OK);

		bd.motion_type = BOIL_MOTION_STATIC;
		bd.position = make_pos(10.0, 5.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &stat_anchor) == BOIL_OK);

		const BoilVec3f verts[2] = {{1.5f, 5.0f, 0.0f}, {10.0f, 5.0f, 0.0f}};
		const float im[2] = {0.5f, 0.5f}; // 2.0 kg each -> weight = -20.0 N
		BoilSoftMeshDesc desc{-1.0f, 0.0f, 0.0f, 4u, 8u, false};
		BoilHandle sb{};
		REQUIRE(boil_soft_create_mesh_ex(
			w, make_pos(0.0, 0.0, 0.0), verts, im, 2u, nullptr, nullptr, nullptr, 0u, nullptr, 0u, &desc, &sb) == BOIL_OK);
		REQUIRE(boil_soft_pin_vertex(w, sb, 0u, dyn_anchor, BoilVec3f{1.5f, 0.0f, 0.0f}, 0.0f) == BOIL_OK);
		REQUIRE(boil_soft_pin_vertex(w, sb, 1u, stat_anchor, BoilVec3f{0.0f, 0.0f, 0.0f}, 0.0f) == BOIL_OK);

		const double dt = 1.0 / 60.0;
		for (int i = 0; i < 4; ++i) {
			// Hold dynamic anchor in hover equilibrium against g = -10 so pin carries full hanging weight.
			REQUIRE(boil_body_apply_force(w, dyn_anchor, BoilVec3d{0.0, 1.0e5 * 10.0, 0.0}) == BOIL_OK);
			REQUIRE(boil_world_step(w, dt, outer_substeps) == BOIL_OK);
		}

		const BoilHandle inv_h{0xFFFFFFFFu, 0u};
		BoilSoftPinReaction rx_dyn{}, rx_stat{}, rx_all{};
		REQUIRE(boil_soft_get_pin_reaction(w, sb, dyn_anchor, &rx_dyn) == BOIL_OK);
		REQUIRE(boil_soft_get_pin_reaction(w, sb, stat_anchor, &rx_stat) == BOIL_OK);
		REQUIRE(boil_soft_get_pin_reaction(w, sb, inv_h, &rx_all) == BOIL_OK);

		CHECK(rx_dyn.active_pin_count == 1u);
		CHECK(rx_dyn.taut_pin_count == 1u);
		CHECK(rx_dyn.force_n.y == doctest::Approx(-20.0).epsilon(0.05));
		CHECK(rx_dyn.torque_nm.z == doctest::Approx(-30.0).epsilon(0.05));
		CHECK(rx_dyn.impulse_ns.y == doctest::Approx(rx_dyn.force_n.y * dt).epsilon(1.0e-5));
		CHECK(rx_dyn.max_pin_force_n >= 18.0f);

		CHECK(rx_stat.active_pin_count == 1u);
		CHECK(rx_stat.taut_pin_count == 1u);
		CHECK(rx_stat.force_n.y == doctest::Approx(-20.0).epsilon(0.05));

		CHECK(rx_all.active_pin_count == 2u);
		CHECK(rx_all.taut_pin_count == 2u);
		CHECK(rx_all.force_n.y == doctest::Approx(rx_dyn.force_n.y + rx_stat.force_n.y).epsilon(1.0e-5));
		CHECK(rx_all.impulse_ns.y == doctest::Approx(rx_all.force_n.y * dt).epsilon(1.0e-5));

		// Dead handle rejected as body_filter.
		REQUIRE(boil_body_destroy(w, stat_anchor));
		BoilSoftPinReaction rx_dead{};
		CHECK(boil_soft_get_pin_reaction(w, sb, stat_anchor, &rx_dead) == BOIL_ERR_INVALID_HANDLE);
		boil_world_destroy(w);
	}
}

TEST_CASE("PR14_CheckpointAux1AndSft1EdgesRoundTrip") {
	boil::WorldDesc wd{};
	wd.enable_metal_gpu = false;
	wd.power_profile = boil::PowerProfile::CpuOnly;
	wd.worker_threads = 1u;
	auto core_res = boil::world::create_world_core(wd);
	REQUIRE(core_res.ok());
	boil::world::WorldCore *core = core_res.value();

	// 1. Atmosphere + AirBodyParams
	boil::AtmosphereDesc ad{};
	ad.sea_level_density = 1.225;
	ad.scale_height = 8500.0;
	REQUIRE(boil::world::core_set_atmosphere(*core, ad).ok());

	// 2. Water volume + BuoyancyBodyParams
	boil::WaterDesc wdesc{};
	wdesc.cell_size = 1.0f; wdesc.dim_x = 16u; wdesc.dim_y = 8u; wdesc.dim_z = 16u;
	wdesc.surface_y = 2.0f; wdesc.enable_3d_gpu = false;
	auto water_res = boil::world::core_create_water_volume(*core, wdesc);
	REQUIRE(water_res.ok());

	// 3. Reference frame
	boil::FrameDesc fd{};
	fd.local_origin = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
	auto frame_res = boil::world::core_create_frame(*core, fd);
	REQUIRE(frame_res.ok());

	// 4. Compound shape (2 children, child 1 disabled) + body
	auto box_res = core->shapes.add_primitive(
		boil::geom::ConvexPrimitive::make_box(boil::math::SimdVec3(0.5f, 0.5f, 0.5f), 0.01f));
	REQUIRE(box_res.ok());
	const boil::CompoundChildDesc kids[2] = {
		{box_res.value(), {0.0f, 0.0f, 0.0f}, boil::Quatf::identity(), {1.0f, 1.0f, 1.0f}},
		{box_res.value(), {2.0f, 0.0f, 0.0f}, boil::Quatf::identity(), {1.0f, 1.0f, 1.0f}}};
	auto comp_res = boil::world::core_create_compound(*core, kids);
	REQUIRE(comp_res.ok());
	REQUIRE(boil::world::core_set_compound_child_enabled(*core, comp_res.value(), 1u, false).ok());

	boil::BodyDesc bd{};
	bd.shape = comp_res.value(); bd.motion_type = boil::MotionType::Dynamic;
	bd.mass = 10.0f; bd.position = boil::WorldPos::from_meters(0.0, 1.0, 0.0);
	auto body_res = boil::world::core_create_body(*core, bd);
	REQUIRE(body_res.ok());

	boil::BodyDesc kbd{};
	kbd.shape = box_res.value(); kbd.motion_type = boil::MotionType::Kinematic;
	kbd.position = boil::WorldPos::from_meters(2.0, 0.0, 0.0);
	kbd.frame = frame_res.value();
	REQUIRE(boil::world::core_create_body(*core, kbd).ok());

	boil::AirBodyParamsDesc airp{1.25f, 0.35f, 0.5f, true};
	REQUIRE(boil::world::core_set_body_air_params(*core, body_res.value(), airp).ok());
	REQUIRE(boil::world::core_set_body_buoyancy_params(
		*core, water_res.value(), body_res.value(), 0.8f, 2.5f,
		boil::Vec3f{0.1f, -0.2f, 0.0f}, boil::Vec3f{3.0f, 4.0f, 5.0f}).ok());
	REQUIRE(boil::world::core_set_body_added_inertia(
		*core, water_res.value(), body_res.value(), boil::Vec3f{1.5f, 2.5f, 3.5f}, false).ok());

	// 5. Soft mesh with heterogeneous compliances, tension-only mix, and modified rest lengths.
	const boil::Vec3f sverts[3] = {{0.0f, 4.0f, 0.0f}, {1.0f, 4.0f, 0.0f}, {2.0f, 4.0f, 0.0f}};
	const float sim[3] = {0.0f, 1.0f, 1.0f};
	const uint32_t sedges[4] = {0u, 1u, 1u, 2u};
	const float scomp[2] = {0.01f, 0.15f};
	const uint8_t stension[2] = {1u, 0u};
	boil::SoftMeshDesc smd{-1.0f, 0.5f, 0.05f, 2u, 4u, false};
	auto sb_res = boil::world::core_create_soft_mesh_ex(
		*core, boil::WorldPos::from_meters(0.0, 0.0, 0.0), sverts, sim, sedges, scomp, stension, {}, smd);
	REQUIRE(sb_res.ok());
	const float mod_lens[2] = {0.45f, 1.35f};
	REQUIRE(boil::world::core_set_soft_body_edge_rest_lengths(*core, sb_res.value(), {}, mod_lens).ok());

	for (int i = 0; i < 4; ++i) REQUIRE(boil::world::run_step(*core, 1.0 / 60.0, 1u).ok());
	const std::size_t saved_att_n = core->frame_attachments.size();
	REQUIRE(saved_att_n == 1u);

	auto sz_res = boil::world::core_export_checkpoint(*core, {});
	REQUIRE(sz_res.ok());
	std::vector<uint8_t> ck(sz_res.value());
	auto ex_res = boil::world::core_export_checkpoint(*core, ck);
	REQUIRE(ex_res.ok());

	for (int i = 0; i < 16; ++i) REQUIRE(boil::world::run_step(*core, 1.0 / 60.0, 1u).ok());
	const uint64_t expected_hash = boil::world::core_world_state_hash(*core);

	// Mutate EVERY persisted secondary state!
	const float alt_lens[2] = {2.0f, 2.5f};
	REQUIRE(boil::world::core_set_soft_body_edge_rest_lengths(*core, sb_res.value(), {}, alt_lens).ok());
	REQUIRE(boil::world::core_set_compound_child_enabled(*core, comp_res.value(), 1u, true).ok());
	core->frame_attachments.clear();
	core->air.clear_body_air_params();
	core->waters.find(water_res.value())->clear_buoyancy_params();
	REQUIRE(boil::world::run_step(*core, 1.0 / 60.0, 1u).ok());

	// Import checkpoint and verify full restoration + bit-exact replay determinism.
	REQUIRE(boil::world::core_import_checkpoint(*core, ck).ok());
	const auto *sb = core->soft_bodies.find(sb_res.value());
	REQUIRE(sb != nullptr);
	CHECK(sb->edges_raw()[0].rest_len == doctest::Approx(0.45f));
	CHECK(sb->edges_raw()[1].rest_len == doctest::Approx(1.35f));
	CHECK(sb->edges_raw()[0].compliance == doctest::Approx(0.01f));
	CHECK(sb->edges_raw()[1].compliance == doctest::Approx(0.15f));
	CHECK(sb->edges_raw()[0].tension_only);
	CHECK_FALSE(sb->edges_raw()[1].tension_only);

	const auto *crec = core->shapes.find(comp_res.value());
	const auto *comp = core->shapes.compound(crec->payload_index);
	CHECK(comp->is_child_enabled(0u));
	CHECK_FALSE(comp->is_child_enabled(1u));
	CHECK(core->frame_attachments.size() == saved_att_n);

	const auto *rest_air = core->air.body_air_params(body_res.value());
	REQUIRE(rest_air != nullptr);
	CHECK(rest_air->fuselage_bluff_drag_scale == doctest::Approx(1.25f));
	CHECK(rest_air->magnus_coeff == doctest::Approx(0.35f));
	CHECK(rest_air->buoyancy_volume_m3 == doctest::Approx(0.5f));
	CHECK(rest_air->use_compressible_drag);

	const auto *rest_buoy = core->waters.find(water_res.value())->body_buoyancy_params(body_res.value());
	REQUIRE(rest_buoy != nullptr);
	CHECK(rest_buoy->displaced_volume_m3 == doctest::Approx(0.8f));
	CHECK(rest_buoy->ballast_mass_kg == doctest::Approx(2.5f));
	CHECK(rest_buoy->cob_offset_local.x() == doctest::Approx(0.1f));
	CHECK(rest_buoy->added_mass_diag.z() == doctest::Approx(5.0f));
	CHECK(rest_buoy->added_inertia_diag.y() == doctest::Approx(2.5f));
	CHECK(rest_buoy->auto_added_mass_mode == 1u);

	for (int i = 0; i < 16; ++i) REQUIRE(boil::world::run_step(*core, 1.0 / 60.0, 1u).ok());
	CHECK(boil::world::core_world_state_hash(*core) == expected_hash);

	// Also verify importing a checkpoint exported with empty AUX1 sections clears post-export state.
	core->frame_attachments.clear();
	core->air.clear_body_air_params();
	core->waters.find(water_res.value())->clear_buoyancy_params();
	auto empty_sz = boil::world::core_export_checkpoint(*core, {});
	REQUIRE(empty_sz.ok());
	std::vector<uint8_t> ck_empty(empty_sz.value());
	REQUIRE(boil::world::core_export_checkpoint(*core, ck_empty).ok());
	REQUIRE(boil::world::core_set_body_air_params(*core, body_res.value(), airp).ok());
	REQUIRE(boil::world::core_set_body_buoyancy_params(
		*core, water_res.value(), body_res.value(), 1.0f, 0.0f, boil::Vec3f{}, boil::Vec3f{}).ok());
	REQUIRE(boil::world::core_import_checkpoint(*core, ck_empty).ok());
	CHECK(core->frame_attachments.empty());
	CHECK(core->air.body_air_params(body_res.value()) == nullptr);
	CHECK(core->waters.find(water_res.value())->body_buoyancy_params(body_res.value()) == nullptr);

	boil::world::destroy_world_core(core);
}

TEST_CASE("PR14_BroadphaseGenerationSync") {
	BoilWorld *w = make_cpu_world();
	BoilHandle sph{};
	REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = sph; bd.motion_type = BOIL_MOTION_STATIC;
	bd.position = make_pos(5.0, 0.0, 0.0);
	BoilHandle body_a{};
	REQUIRE(boil_body_create(w, &bd, &body_a) == BOIL_OK);

	BoilQueryFilter qf = boil_query_filter_default();
	qf.ignore_body = body_a;
	BoilRayHit hit{};
	REQUIRE(boil_query_ray_filtered(w, make_pos(0.0, 0.0, 0.0), BoilVec3d{1.0, 0.0, 0.0}, 10.0, &qf, &hit) == BOIL_OK);
	CHECK_FALSE(hit.hit);

	// Destroy A and allocate B reusing the exact slot index with a bumped generation.
	REQUIRE(boil_body_destroy(w, body_a));
	BoilHandle body_b{};
	REQUIRE(boil_body_create(w, &bd, &body_b) == BOIL_OK);
	REQUIRE(body_b.index == body_a.index);
	REQUIRE(body_b.generation != body_a.generation);

	// Stale ignore_body (A) MUST hit B; live ignore_body (B) MUST skip B.
	qf.ignore_body = body_a;
	REQUIRE(boil_query_ray_filtered(w, make_pos(0.0, 0.0, 0.0), BoilVec3d{1.0, 0.0, 0.0}, 10.0, &qf, &hit) == BOIL_OK);
	CHECK(hit.hit);
	CHECK(hit.body.index == body_b.index);
	CHECK(hit.body.generation == body_b.generation);

	qf.ignore_body = body_b;
	REQUIRE(boil_query_ray_filtered(w, make_pos(0.0, 0.0, 0.0), BoilVec3d{1.0, 0.0, 0.0}, 10.0, &qf, &hit) == BOIL_OK);
	CHECK_FALSE(hit.hit);

	// Move B (triggering sync_single_body_bounds) and re-verify generation filtering.
	BoilWorldPose moved{make_pos(7.0, 0.0, 0.0), BoilQuatd{0.0, 0.0, 0.0, 1.0}};
	REQUIRE(boil_body_set_pose(w, body_b, moved, false) == BOIL_OK);
	qf.ignore_body = body_a;
	REQUIRE(boil_query_ray_filtered(w, make_pos(0.0, 0.0, 0.0), BoilVec3d{1.0, 0.0, 0.0}, 12.0, &qf, &hit) == BOIL_OK);
	CHECK(hit.hit);
	CHECK(hit.body.generation == body_b.generation);
	qf.ignore_body = body_b;
	REQUIRE(boil_query_ray_filtered(w, make_pos(0.0, 0.0, 0.0), BoilVec3d{1.0, 0.0, 0.0}, 12.0, &qf, &hit) == BOIL_OK);
	CHECK_FALSE(hit.hit);

	boil_world_destroy(w);
}

TEST_CASE("PR15_SixDofMotorWarmStartAndCheckpoint") {
	BoilWorld *w = make_cpu_world();
	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.02f, &box) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = box;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 2.0f;
	bd.inertia_diag = BoilVec3f{1.0f, 1.0f, 1.0f};
	bd.linear_damping = 0.0f;
	bd.angular_damping = 0.0f;
	BoilHandle ba{}, bb{};
	bd.position = make_pos(0.0, 5.0, 0.0);
	REQUIRE(boil_body_create(w, &bd, &ba) == BOIL_OK);
	bd.position = make_pos(2.0, 5.0, 0.0);
	REQUIRE(boil_body_create(w, &bd, &bb) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, ba, false) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, bb, false) == BOIL_OK);

	BoilJointDesc jd = boil_joint_desc_default();
	jd.kind = 7u; /* SixDof */
	jd.body_a = ba;
	jd.body_b = bb;
	jd.local_pos_a = BoilVec3f{1.0f, 0.0f, 0.0f};
	jd.local_pos_b = BoilVec3f{-1.0f, 0.0f, 0.0f};
	jd.dof_locked_mask = static_cast<uint8_t>(1u << 2u); /* lock Z translation */
	BoilHandle joint{};
	REQUIRE(boil_joint_create(w, &jd, &joint) == BOIL_OK);
	REQUIRE(boil_joint_set_dof_motor(w, joint, 0u, 2u /* Position */, 0.4f, 150.0f, 80.0f, 12.0f) == BOIL_OK);
	REQUIRE(boil_joint_set_dof_motor(w, joint, 1u, 1u /* Velocity */, 1.5f, 120.0f, 0.0f, 0.0f) == BOIL_OK);
	REQUIRE(boil_joint_set_dof_motor(w, joint, 3u, 1u /* Velocity */, 2.0f, 100.0f, 0.0f, 0.0f) == BOIL_OK);

	constexpr double kDt = 1.0 / 60.0;
	for (int i = 0; i < 10; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
	BoilJointReactionEx rx_pre{};
	REQUIRE(boil_joint_get_reaction_ex(w, joint, &rx_pre) == BOIL_OK);
	CHECK(rx_pre.solved);
	CHECK(rx_pre.linear_impulse > 0.0f);
	CHECK(rx_pre.angular_impulse > 0.0f);

	uint32_t ck_sz = 0u;
	REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_sz) == BOIL_OK);
	REQUIRE(ck_sz > 0u);
	std::vector<uint8_t> ck(ck_sz);
	REQUIRE(boil_world_export_checkpoint(w, ck.data(), ck_sz, &ck_sz) == BOIL_OK);

	for (int i = 0; i < 20; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
	const uint64_t expected_hash = boil_world_state_hash(w);
	BoilWorldPose pa_exp{}, pb_exp{};
	BoilVec3d lva_exp{}, ava_exp{}, lvb_exp{}, avb_exp{};
	BoilJointReactionEx rx_exp{};
	REQUIRE(boil_body_get_pose(w, ba, &pa_exp) == BOIL_OK);
	REQUIRE(boil_body_get_pose(w, bb, &pb_exp) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, ba, &lva_exp, &ava_exp) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, bb, &lvb_exp, &avb_exp) == BOIL_OK);
	REQUIRE(boil_joint_get_reaction_ex(w, joint, &rx_exp) == BOIL_OK);

	REQUIRE(boil_world_import_checkpoint(w, ck.data(), ck_sz) == BOIL_OK);
	for (int i = 0; i < 20; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);

	CHECK(boil_world_state_hash(w) == expected_hash);
	BoilWorldPose pa_got{}, pb_got{};
	BoilVec3d lva_got{}, ava_got{}, lvb_got{}, avb_got{};
	BoilJointReactionEx rx_got{};
	REQUIRE(boil_body_get_pose(w, ba, &pa_got) == BOIL_OK);
	REQUIRE(boil_body_get_pose(w, bb, &pb_got) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, ba, &lva_got, &ava_got) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, bb, &lvb_got, &avb_got) == BOIL_OK);
	REQUIRE(boil_joint_get_reaction_ex(w, joint, &rx_got) == BOIL_OK);

	CHECK(pa_got.position.local_x == pa_exp.position.local_x);
	CHECK(pa_got.position.local_y == pa_exp.position.local_y);
	CHECK(pa_got.position.local_z == pa_exp.position.local_z);
	CHECK(pb_got.position.local_x == pb_exp.position.local_x);
	CHECK(pb_got.position.local_y == pb_exp.position.local_y);
	CHECK(pb_got.position.local_z == pb_exp.position.local_z);
	CHECK(lva_got.x == lva_exp.x);
	CHECK(lva_got.y == lva_exp.y);
	CHECK(lva_got.z == lva_exp.z);
	CHECK(ava_got.x == ava_exp.x);
	CHECK(ava_got.y == ava_exp.y);
	CHECK(ava_got.z == ava_exp.z);
	CHECK(lvb_got.x == lvb_exp.x);
	CHECK(lvb_got.y == lvb_exp.y);
	CHECK(lvb_got.z == lvb_exp.z);
	CHECK(avb_got.x == avb_exp.x);
	CHECK(avb_got.y == avb_exp.y);
	CHECK(avb_got.z == avb_exp.z);
	CHECK(rx_got.linear_impulse == rx_exp.linear_impulse);
	CHECK(rx_got.angular_impulse == rx_exp.angular_impulse);
	CHECK(rx_got.linear_impulse_vec.x == rx_exp.linear_impulse_vec.x);
	CHECK(rx_got.linear_impulse_vec.y == rx_exp.linear_impulse_vec.y);
	CHECK(rx_got.linear_impulse_vec.z == rx_exp.linear_impulse_vec.z);
	CHECK(rx_got.angular_impulse_vec.x == rx_exp.angular_impulse_vec.x);
	CHECK(rx_got.angular_impulse_vec.y == rx_exp.angular_impulse_vec.y);
	CHECK(rx_got.angular_impulse_vec.z == rx_exp.angular_impulse_vec.z);
	CHECK(rx_got.motor_work_joules == rx_exp.motor_work_joules);
	CHECK(rx_got.positive_motor_work_joules == rx_exp.positive_motor_work_joules);

	boil_world_destroy(w);
}

TEST_CASE("PR15_CharacterGroundMaterialCompoundAndMesh") {
	BoilWorld *w = make_cpu_world();
	BoilMaterialDesc md{0.6f, 0.5f, 0.1f, 1000.0f, 1.0f, 0.0f, 0.6f, 1.0f};
	uint32_t mat_body = 0u, mat_a = 0u, mat_b = 0u, tri_mat = 0u;
	REQUIRE(boil_material_register(w, &md, &mat_body) == BOIL_OK);
	md.friction_static = 0.8f;
	REQUIRE(boil_material_register(w, &md, &mat_a) == BOIL_OK);
	md.friction_static = 0.4f;
	REQUIRE(boil_material_register(w, &md, &mat_b) == BOIL_OK);
	md.friction_static = 0.9f;
	REQUIRE(boil_material_register(w, &md, &tri_mat) == BOIL_OK);
	REQUIRE(mat_a != mat_body);
	REQUIRE(mat_b != mat_body);
	REQUIRE(mat_a != mat_b);
	REQUIRE(tri_mat != mat_body);

	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{2.0f, 0.5f, 2.0f}, 0.02f, &box) == BOIL_OK);
	BoilCompoundChildExDesc kids[2]{};
	kids[0] = BoilCompoundChildExDesc{
		box, BoilVec3f{-5.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}, mat_a, 101u};
	kids[1] = BoilCompoundChildExDesc{
		box, BoilVec3f{5.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}, mat_b, 102u};
	BoilHandle comp{};
	REQUIRE(boil_shape_create_compound_ex(w, kids, 2u, &comp) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = comp;
	bd.motion_type = BOIL_MOTION_STATIC;
	bd.material_id = mat_body;
	bd.position = make_pos(0.0, -0.5, 0.0);
	BoilHandle comp_body{};
	REQUIRE(boil_body_create(w, &bd, &comp_body) == BOIL_OK);

	const BoilVec3f mverts[4] = {
		{15.0f, 0.0f, -5.0f},
		{15.0f, 0.0f, 5.0f},
		{25.0f, 0.0f, 5.0f},
		{25.0f, 0.0f, -5.0f},
	};
	const uint32_t midx[6] = {0u, 1u, 2u, 0u, 2u, 3u};
	const uint32_t mmats[2] = {tri_mat, tri_mat};
	BoilHandle mesh_sh{};
	REQUIRE(boil_shape_create_mesh_ex(w, mverts, 4u, midx, 6u, mmats, &mesh_sh) == BOIL_OK);
	bd.shape = mesh_sh;
	bd.material_id = mat_body;
	bd.position = make_pos(0.0, 0.0, 0.0);
	BoilHandle mesh_body{};
	REQUIRE(boil_body_create(w, &bd, &mesh_body) == BOIL_OK);

	BoilCharacterDesc cd = boil_character_desc_default();
	cd.apply_gravity = true;
	const double start_y = static_cast<double>(cd.half_height + cd.radius) + 0.05;
	cd.position = make_pos(-5.0, start_y, 0.0);
	BoilHandle ch{};
	REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);

	auto check_ground_mat = [&](double x, uint32_t expected_mat) {
		REQUIRE(boil_character_set_pose(w, ch, make_pos(x, start_y, 0.0), BoilVec3d{0.0, 0.0, 0.0}) == BOIL_OK);
		for (int i = 0; i < 30; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilCharacterStateEx st{};
		REQUIRE(boil_character_get_state_ex(w, ch, &st) == BOIL_OK);
		CHECK(st.ground_state == 0u /* OnGround */);
		CHECK(st.ground_material == expected_mat);
	};
	check_ground_mat(-5.0, mat_a);
	check_ground_mat(5.0, mat_b);
	check_ground_mat(20.0, tri_mat);

	boil_world_destroy(w);
}

TEST_CASE("PR15_SoftBodyCheckpointAcrossOriginRecenterAndConfig") {
	BoilWorld *w = make_cpu_world();
	const BoilVec3f verts[4] = {
		{0.0f, 0.0f, 0.0f},
		{1.0f, 0.0f, 0.0f},
		{0.0f, 0.0f, 1.0f},
		{1.0f, 0.0f, 1.0f},
	};
	const float im[4] = {1.0f, 1.0f, 1.0f, 1.0f};
	const uint32_t edges[10] = {0u, 1u, 1u, 3u, 3u, 2u, 2u, 0u, 1u, 2u};
	const float ecomp[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
	const uint32_t tris[6] = {0u, 2u, 1u, 1u, 2u, 3u};
	BoilSoftMeshDesc desc{1.0e-4f, 2.5f, 0.0f, 3u, 6u, false};
	BoilHandle sb{};
	REQUIRE(boil_soft_create_mesh_ex(
		w, make_pos(0.0, 0.0, 0.0), verts, im, 4u, edges, ecomp, nullptr, 5u, tris, 2u, &desc, &sb) == BOIL_OK);
	REQUIRE(boil_soft_set_floor(w, sb, true, -400.0f) == BOIL_OK);
	REQUIRE(boil_soft_set_velocity(w, sb, BoilVec3f{0.0f, -600.0f, 0.0f}) == BOIL_OK);

	uint32_t ck_sz = 0u;
	REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_sz) == BOIL_OK);
	REQUIRE(ck_sz > 0u);
	std::vector<uint8_t> ck(ck_sz);
	REQUIRE(boil_world_export_checkpoint(w, ck.data(), ck_sz, &ck_sz) == BOIL_OK);

	auto world_y_of = [](const BoilWorldPos &o, float ly) {
		return static_cast<double>(o.cell_y) * 4096.0 + o.local_y + static_cast<double>(ly);
	};

	constexpr double kDt = 1.0 / 60.0;
	for (int i = 0; i < 45; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);

	BoilWorldPos exp_origin{};
	REQUIRE(boil_soft_get_origin(w, sb, &exp_origin) == BOIL_OK);
	CHECK(world_y_of(exp_origin, 0.0f) < -256.0);
	uint32_t vc = 0u;
	BoilVec3f exp_verts[4]{};
	REQUIRE(boil_soft_get_vertices(w, sb, exp_verts, 4u, &vc) == BOIL_OK);
	REQUIRE(vc == 4u);
	for (uint32_t i = 0u; i < 4u; ++i) {
		const double wy = world_y_of(exp_origin, exp_verts[i].y);
		CHECK(wy >= -400.0 - 1.0e-3);
		CHECK(wy <= -399.0);
	}
	const uint64_t expected_hash = boil_world_state_hash(w);

	// Mutate floor and soft-body solver params after recentering.
	REQUIRE(boil_soft_set_floor(w, sb, false, 123.0f) == BOIL_OK);
	REQUIRE(boil_soft_set_params(w, sb, 0.5f, 0.5f, 0.1f, 0.9f, 1u, 1u) == BOIL_OK);

	// Full SFC1 checkpoint restore must reset origin to (0,0,0), floor to -400 m, and replay bit-for-bit.
	REQUIRE(boil_world_import_checkpoint(w, ck.data(), ck_sz) == BOIL_OK);
	BoilWorldPos rest_origin{};
	REQUIRE(boil_soft_get_origin(w, sb, &rest_origin) == BOIL_OK);
	CHECK(rest_origin.cell_x == 0);
	CHECK(rest_origin.cell_y == 0);
	CHECK(rest_origin.cell_z == 0);
	CHECK(rest_origin.local_x == 0.0);
	CHECK(rest_origin.local_y == 0.0);
	CHECK(rest_origin.local_z == 0.0);

	for (int i = 0; i < 45; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
	CHECK(boil_world_state_hash(w) == expected_hash);
	BoilWorldPos got_origin{};
	REQUIRE(boil_soft_get_origin(w, sb, &got_origin) == BOIL_OK);
	CHECK(got_origin.cell_y == exp_origin.cell_y);
	CHECK(got_origin.local_y == exp_origin.local_y);
	BoilVec3f got_verts[4]{};
	REQUIRE(boil_soft_get_vertices(w, sb, got_verts, 4u, &vc) == BOIL_OK);
	for (uint32_t i = 0u; i < 4u; ++i) {
		CHECK(got_verts[i].x == exp_verts[i].x);
		CHECK(got_verts[i].y == exp_verts[i].y);
		CHECK(got_verts[i].z == exp_verts[i].z);
	}

	// Legacy fallback: strip SFC1 (and trailing AUX2/AUX3) and confirm origin compensation still keeps floor at world Y = -400 m.
	constexpr uint32_t kSfc1Magic = 0x53464331u;
	constexpr uint32_t kAux2Magic = 0x41555832u;
	constexpr uint32_t kAux3Magic = 0x41555833u;
	constexpr std::size_t kExpectedSfc1Bytes = 8u + 91u + 4u; // header + 1 soft body (0 spheres) + 1 bend compliance
	constexpr std::size_t kExpectedAux2Bytes = 4u + 4u + 4u + 4u + (4u + 5u + 5u * 4u) + 1u + 4u + (4u + 8u);
	constexpr std::size_t kExpectedAux3Bytes = 11u * 4u + 8u; // empty AUX3 fixed header (52 bytes)
	REQUIRE(ck.size() > 64u + kExpectedSfc1Bytes + kExpectedAux2Bytes + kExpectedAux3Bytes);
	const std::size_t aux3_off = ck.size() - kExpectedAux3Bytes;
	uint32_t aux3_tag = 0u;
	std::memcpy(&aux3_tag, ck.data() + aux3_off, 4u);
	REQUIRE(aux3_tag == kAux3Magic);
	const std::size_t aux2_off = aux3_off - kExpectedAux2Bytes;
	uint32_t aux2_tag = 0u;
	std::memcpy(&aux2_tag, ck.data() + aux2_off, 4u);
	REQUIRE(aux2_tag == kAux2Magic);
	const std::size_t sfc_off = aux2_off - kExpectedSfc1Bytes;
	uint32_t tag = 0u;
	std::memcpy(&tag, ck.data() + sfc_off, 4u);
	REQUIRE(tag == kSfc1Magic);

	std::vector<uint8_t> ck_nosfc(ck.begin(), ck.begin() + static_cast<std::ptrdiff_t>(sfc_off));
	const uint64_t new_pay = ck_nosfc.size() - 64u;
	const uint32_t pay_lo = static_cast<uint32_t>(new_pay & 0xFFFFFFFFull);
	const uint32_t rsv = static_cast<uint32_t>((new_pay >> 32u) & 0xFFFFu);
	const uint64_t cs = boil::core::xxh3_64(std::span<const uint8_t>(ck_nosfc.data() + 64u, static_cast<std::size_t>(new_pay)));
	std::memcpy(ck_nosfc.data() + 8u, &pay_lo, 4u);
	std::memcpy(ck_nosfc.data() + 12u, &cs, 8u);
	std::memcpy(ck_nosfc.data() + 60u, &rsv, 4u);

	REQUIRE(boil_world_import_checkpoint(w, ck_nosfc.data(), static_cast<uint32_t>(ck_nosfc.size())) == BOIL_OK);
	REQUIRE(boil_soft_get_origin(w, sb, &rest_origin) == BOIL_OK);
	CHECK(rest_origin.local_y == 0.0);
	for (int i = 0; i < 45; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
	REQUIRE(boil_soft_get_origin(w, sb, &got_origin) == BOIL_OK);
	REQUIRE(boil_soft_get_vertices(w, sb, got_verts, 4u, &vc) == BOIL_OK);
	for (uint32_t i = 0u; i < 4u; ++i) {
		const double wy = world_y_of(got_origin, got_verts[i].y);
		CHECK(wy >= -400.0 - 1.0e-3);
		CHECK(wy <= -399.0);
	}

	boil_world_destroy(w);
}

TEST_CASE("PR15_AirWakeOriginScrollZerosBorderCells") {
	BoilWorld *w = make_cpu_world();
	BoilAtmosphereDesc ad{};
	ad.sea_level_density = 1.225;
	ad.scale_height = 8500.0;
	ad.vacuum_cutoff_altitude = 120000.0;
	ad.ambient_wind = BoilVec3f{0.0f, 0.0f, 0.0f};
	ad.enable_3d_wake_grid = true;
	ad.wake_origin = make_pos(0.0, 0.0, 0.0);
	ad.wake_cell_size = 1.0f;
	ad.wake_dim = 8u;
	REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);

	REQUIRE(boil_air_inject_wake_impulse(w, make_pos(2.0, 4.0, 4.0), BoilVec3f{20.0f, 5.0f, -3.0f}, 1.5f) == BOIL_OK);
	BoilAirSampleEx before{};
	REQUIRE(boil_air_sample_ex(w, make_pos(2.0, 4.0, 4.0), &before) == BOIL_OK);
	CHECK(before.wind_velocity.x > 5.0f);

	auto check_borders_zero = [&](double ox) {
		for (int y = 0; y < 8; ++y) {
			for (int z = 0; z < 8; ++z) {
				BoilAirSampleEx lo{}, hi{};
				REQUIRE(boil_air_sample_ex(w, make_pos(ox, static_cast<double>(y), static_cast<double>(z)), &lo) == BOIL_OK);
				REQUIRE(boil_air_sample_ex(w, make_pos(ox + 7.0, static_cast<double>(y), static_cast<double>(z)), &hi) == BOIL_OK);
				CHECK(std::isfinite(lo.wind_velocity.x));
				CHECK(std::isfinite(lo.wind_velocity.y));
				CHECK(std::isfinite(lo.wind_velocity.z));
				CHECK(std::isfinite(hi.wind_velocity.x));
				CHECK(std::isfinite(hi.wind_velocity.y));
				CHECK(std::isfinite(hi.wind_velocity.z));
				CHECK(lo.wind_velocity.x == 0.0f);
				CHECK(lo.wind_velocity.y == 0.0f);
				CHECK(lo.wind_velocity.z == 0.0f);
				CHECK(hi.wind_velocity.x == 0.0f);
				CHECK(hi.wind_velocity.y == 0.0f);
				CHECK(hi.wind_velocity.z == 0.0f);
			}
		}
	};

	// Scroll +1 cell: previously interior x=1 becomes border face x=0, while x=2 stays interior at grid x=1.
	REQUIRE(boil_air_set_wake_origin(w, make_pos(1.0, 0.0, 0.0)) == BOIL_OK);
	check_borders_zero(1.0);
	BoilAirSampleEx shifted{};
	REQUIRE(boil_air_sample_ex(w, make_pos(2.0, 4.0, 4.0), &shifted) == BOIL_OK);
	CHECK(std::isfinite(shifted.wind_velocity.x));
	CHECK(shifted.wind_velocity.x == doctest::Approx(before.wind_velocity.x).epsilon(1.0e-2));

	// Scroll +2 more cells (origin.x = 3.0): peak shifts past border face; borders stay strictly zero.
	REQUIRE(boil_air_set_wake_origin(w, make_pos(3.0, 0.0, 0.0)) == BOIL_OK);
	check_borders_zero(3.0);

	boil_world_destroy(w);
}

TEST_CASE("PR16_FramedCharacterFreefallAndHalfGDescentEquivalence") {
	constexpr double kDt = 1.0 / 60.0;
	constexpr double kG = 9.81;
	constexpr double kShipMass = 1000.0;
	constexpr double kCharMass = 80.0;

	// Subtest A: Freefall — character stays calmly on deck, ship falls at exact -g (zero phantom 1g weight transfer).
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -kG, 0.0});
		BoilHandle deck_sh{}, ship{}, ch{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{10.0f, 0.5f, 10.0f}, 0.01f, &deck_sh) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = deck_sh;
		bd.motion_type = BOIL_MOTION_KINEMATIC;
		bd.position = make_pos(0.0, 0.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &ship) == BOIL_OK);

		BoilCharacterDesc cd = boil_character_desc_default();
		cd.position = make_pos(0.0, 1.41, 0.0);
		cd.half_height = 0.6f;
		cd.radius = 0.3f;
		cd.mass = static_cast<float>(kCharMass);
		cd.apply_gravity = true;
		REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);

		// Step 1 frame on stationary deck to establish OnGround, then attach frame and release ship into freefall.
		REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
		BoilCharacterStateEx cs{};
		REQUIRE(boil_character_get_state_ex(w, ch, &cs) == BOIL_OK);
		REQUIRE(cs.ground_state == 0u /* OnGround */);

		REQUIRE(boil_body_set_motion_type(w, ship, BOIL_MOTION_DYNAMIC, static_cast<float>(kShipMass), BoilVec3f{1.0e4f, 1.0e4f, 1.0e4f}) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, ship, false) == BOIL_OK);
		REQUIRE(boil_body_set_velocity(w, ship, BoilVec3d{0.0, 0.0, 0.0}, BoilVec3d{0.0, 0.0, 0.0}, true) == BOIL_OK);
		REQUIRE(boil_character_set_frame(w, ch, ship, false, true) == BOIL_OK);

		BoilCharacterFrameDesc fr0{};
		REQUIRE(boil_character_get_frame(w, ch, &fr0) == BOIL_OK);
		const float initial_local_y = fr0.local_pos.y;

		for (int i = 0; i < 30; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);

		BoilCharacterFrameDesc fr{};
		BoilVec3d ship_lv{}, ship_av{};
		REQUIRE(boil_character_get_frame(w, ch, &fr) == BOIL_OK);
		REQUIRE(boil_body_get_velocity(w, ship, &ship_lv, &ship_av) == BOIL_OK);
		CHECK(std::abs(fr.local_pos.y - initial_local_y) < 0.05f);
		CHECK(std::abs(fr.local_vel.y) < 0.1f);
		CHECK(ship_lv.y == doctest::Approx(-kG * 30.0 * kDt).epsilon(1.0e-3));
		boil_world_destroy(w);
	}

	// Subtest B: 0.5g powered descent — character stays OnGround and transfers ~0.5g apparent weight to ship.
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -kG, 0.0});
		BoilHandle deck_sh{}, ship{}, ch{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{10.0f, 0.5f, 10.0f}, 0.01f, &deck_sh) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = deck_sh;
		bd.motion_type = BOIL_MOTION_KINEMATIC;
		bd.position = make_pos(0.0, 0.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &ship) == BOIL_OK);

		BoilCharacterDesc cd = boil_character_desc_default();
		cd.position = make_pos(0.0, 1.41, 0.0);
		cd.half_height = 0.6f;
		cd.radius = 0.3f;
		cd.mass = static_cast<float>(kCharMass);
		cd.apply_gravity = true;
		REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);

		REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
		BoilCharacterStateEx cs{};
		REQUIRE(boil_character_get_state_ex(w, ch, &cs) == BOIL_OK);
		REQUIRE(cs.ground_state == 0u /* OnGround */);

		REQUIRE(boil_body_set_motion_type(w, ship, BOIL_MOTION_DYNAMIC, static_cast<float>(kShipMass), BoilVec3f{1.0e4f, 1.0e4f, 1.0e4f}) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, ship, false) == BOIL_OK);
		REQUIRE(boil_body_set_velocity(w, ship, BoilVec3d{0.0, 0.0, 0.0}, BoilVec3d{0.0, 0.0, 0.0}, true) == BOIL_OK);
		REQUIRE(boil_character_set_frame(w, ch, ship, false, true) == BOIL_OK);

		BoilCharacterFrameDesc fr0{};
		REQUIRE(boil_character_get_frame(w, ch, &fr0) == BOIL_OK);
		const float initial_local_y = fr0.local_pos.y;
		const double thrust_y = 0.5 * kShipMass * kG;

		for (int i = 0; i < 30; ++i) {
			REQUIRE(boil_body_apply_force(w, ship, BoilVec3d{0.0, thrust_y, 0.0}) == BOIL_OK);
			REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
		}

		BoilCharacterFrameDesc fr{};
		BoilVec3d ship_lv{}, ship_av{};
		REQUIRE(boil_character_get_state_ex(w, ch, &cs) == BOIL_OK);
		REQUIRE(boil_character_get_frame(w, ch, &fr) == BOIL_OK);
		REQUIRE(boil_body_get_velocity(w, ship, &ship_lv, &ship_av) == BOIL_OK);
		CHECK(cs.ground_state == 0u /* OnGround */);
		CHECK(std::abs(fr.local_pos.y - initial_local_y) < 0.05f);
		CHECK(std::abs(fr.local_vel.y) < 0.05f);
		// Exact coupled 0.5g apparent weight: ~-2.634 m/s (vs -2.453 m/s for 0g transfer, -2.845 m/s for bogus 1g transfer).
		CHECK(ship_lv.y < -2.55);
		CHECK(ship_lv.y > -2.75);
		boil_world_destroy(w);
	}
}

TEST_CASE("PR16_FramedCharacterBankedTurnAndPlanetUp") {
	constexpr double kPi = 3.14159265358979323846;
	constexpr double kDt = 1.0 / 60.0;
	constexpr double kG = 9.81;

	// Subtest A: 45 deg coordinated banked turn — g_eff = (0,-g,0) - (-g,0,0) = (+g,-g,0) is pure normal to rolled deck.
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -kG, 0.0});
		BoilHandle deck_sh{}, ship{}, ch{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{10.0f, 0.5f, 10.0f}, 0.01f, &deck_sh) == BOIL_OK);
		const double half_roll = 0.5 * (45.0 * kPi / 180.0);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = deck_sh;
		bd.motion_type = BOIL_MOTION_KINEMATIC;
		bd.position = make_pos(0.0, 0.0, 0.0);
		bd.rotation = BoilQuatd{0.0, 0.0, std::sin(half_roll), std::cos(half_roll)}; // up = (-1/sqrt2, +1/sqrt2, 0)
		REQUIRE(boil_body_create(w, &bd, &ship) == BOIL_OK);

		BoilCharacterDesc cd = boil_character_desc_default();
		cd.position = make_pos(0.0, 2.0, 0.0);
		cd.half_height = 0.6f;
		cd.radius = 0.3f;
		cd.mass = 80.0f;
		cd.apply_gravity = true;
		REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);

		BoilCharacterFrameDesc fd{};
		fd.ref_body = ship;
		fd.local_pos = BoilVec3f{0.0f, 1.40f, 0.0f};
		fd.local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f};
		fd.local_vel = BoilVec3f{0.0f, 0.0f, 0.0f};
		fd.attached = true;
		fd.seated = false;
		fd.zero_g = false;
		REQUIRE(boil_character_set_frame_ex(w, ch, &fd, false) == BOIL_OK);

		for (int i = 0; i < 30; ++i) {
			const double vx = -static_cast<double>(i + 1) * kG * kDt;
			REQUIRE(boil_body_set_velocity(w, ship, BoilVec3d{vx, 0.0, 0.0}, BoilVec3d{0.0, 0.0, 0.0}, true) == BOIL_OK);
			REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
		}

		BoilCharacterStateEx cs{};
		BoilCharacterFrameDesc got{};
		REQUIRE(boil_character_get_state_ex(w, ch, &cs) == BOIL_OK);
		REQUIRE(boil_character_get_frame(w, ch, &got) == BOIL_OK);
		CHECK(cs.ground_state == 0u /* OnGround */);
		CHECK(std::abs(got.local_pos.x) < 0.05f);
		CHECK(std::abs(got.local_vel.x) < 0.05f);
		boil_world_destroy(w);
	}

	// Subtest B: Planetary point gravity source must not clobber ship-local up on an unseated framed character.
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		uint32_t gid = 0u;
		REQUIRE(boil_gravity_add_source(w, make_pos(0.0, -6.371e6, 0.0), 3.986e14, 6.371e6, 0.0, &gid) == BOIL_OK);

		const double pitch_rad = 60.0 * kPi / 180.0;
		const double half_pitch = 0.5 * pitch_rad;
		const BoilVec3d ship_up{-std::sin(pitch_rad), std::cos(pitch_rad), 0.0};

		BoilHandle deck_sh{}, ship{}, ch{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{10.0f, 0.5f, 10.0f}, 0.01f, &deck_sh) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = deck_sh;
		bd.motion_type = BOIL_MOTION_KINEMATIC;
		bd.position = make_pos(0.0, 0.0, 0.0);
		bd.rotation = BoilQuatd{0.0, 0.0, std::sin(half_pitch), std::cos(half_pitch)};
		REQUIRE(boil_body_create(w, &bd, &ship) == BOIL_OK);

		BoilCharacterDesc cd = boil_character_desc_default();
		cd.position = make_pos(0.0, 2.0, 0.0);
		cd.half_height = 0.6f;
		cd.radius = 0.3f;
		cd.mass = 80.0f;
		cd.apply_gravity = true;
		REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);

		BoilCharacterFrameDesc fd{};
		fd.ref_body = ship;
		fd.local_pos = BoilVec3f{0.0f, 1.40f, 0.0f};
		fd.local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f};
		fd.local_vel = BoilVec3f{0.0f, 0.0f, 0.0f};
		fd.attached = true;
		fd.seated = false;
		fd.zero_g = false;
		REQUIRE(boil_character_set_frame_ex(w, ch, &fd, false) == BOIL_OK);

		for (int i = 0; i < 10; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);

		// Jump delta-velocity aligns strictly along character up (ship_up if unclobbered, planet (0,1,0) if clobbered).
		BoilCharacterStateEx before{}, after{};
		REQUIRE(boil_character_get_state_ex(w, ch, &before) == BOIL_OK);
		REQUIRE(before.ground_state == 0u /* OnGround */);
		REQUIRE(boil_character_jump(w, ch, 5.0) == BOIL_OK);
		REQUIRE(boil_character_get_state_ex(w, ch, &after) == BOIL_OK);
		const double dvx = after.velocity.x - before.velocity.x;
		const double dvy = after.velocity.y - before.velocity.y;
		const double dvz = after.velocity.z - before.velocity.z;
		const double dv_len = std::sqrt(dvx * dvx + dvy * dvy + dvz * dvz);
		REQUIRE(dv_len > 1.0);
		const double dot_ship_up = (dvx * ship_up.x + dvy * ship_up.y + dvz * ship_up.z) / dv_len;
		CHECK(dot_ship_up > 0.99);
		boil_world_destroy(w);
	}
}

TEST_CASE("PR16_FramedCharacterDynamicBulkheadAndCentrifuge") {
	constexpr double kDt = 1.0 / 60.0;

	// Subtest A: Dynamic ship with rear bulkhead accelerating at +10 m/s^2 keeps character bounded against bulkhead.
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		BoilHandle floor_sh{}, wall_sh{}, ship_comp{}, ship{}, ch{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{2.0f, 0.5f, 2.0f}, 0.01f, &floor_sh) == BOIL_OK);
		REQUIRE(boil_shape_create_box(w, BoilVec3f{0.25f, 2.0f, 2.0f}, 0.01f, &wall_sh) == BOIL_OK);
		const BoilCompoundChildDesc kids[2] = {
			{floor_sh, BoilVec3f{0.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
			{wall_sh, BoilVec3f{-1.75f, 2.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
		};
		REQUIRE(boil_shape_create_compound(w, kids, 2u, &ship_comp) == BOIL_OK);

		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = ship_comp;
		bd.motion_type = BOIL_MOTION_DYNAMIC;
		bd.mass = 1000.0f;
		bd.inertia_diag = BoilVec3f{2000.0f, 2000.0f, 2000.0f};
		bd.dof_mask = 0x07u; /* translation only */
		bd.linear_damping = 0.0f;
		bd.angular_damping = 0.0f;
		bd.position = make_pos(0.0, 0.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &ship) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, ship, false) == BOIL_OK);

		BoilCharacterDesc cd = boil_character_desc_default();
		cd.position = make_pos(-0.8, 1.40, 0.0);
		cd.half_height = 0.6f;
		cd.radius = 0.3f;
		cd.mass = 80.0f;
		cd.apply_gravity = false;
		REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);

		BoilCharacterFrameDesc fd{};
		fd.ref_body = ship;
		fd.local_pos = BoilVec3f{-0.8f, 1.40f, 0.0f};
		fd.local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f};
		fd.local_vel = BoilVec3f{0.0f, 0.0f, 0.0f};
		fd.attached = true;
		fd.seated = false;
		fd.zero_g = true;
		REQUIRE(boil_character_set_frame_ex(w, ch, &fd, false) == BOIL_OK);

		for (int i = 0; i < 60; ++i) {
			REQUIRE(boil_body_apply_force(w, ship, BoilVec3d{10000.0, 0.0, 0.0}) == BOIL_OK);
			REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
		}

		BoilCharacterFrameDesc got{};
		REQUIRE(boil_character_get_frame(w, ch, &got) == BOIL_OK);
		CHECK(std::isfinite(got.local_pos.x));
		CHECK(std::isfinite(got.local_vel.x));
		CHECK(got.local_pos.x > -1.6f);
		CHECK(std::abs(got.local_vel.x) < 0.5f);
		boil_world_destroy(w);
	}

	// Subtest B: Zero-G spinning dynamic centrifuge keeps character grounded on inner rim without divergence.
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		BoilHandle rim_sh{}, ship_comp{}, ship{}, ch{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{6.0f, 0.5f, 4.0f}, 0.01f, &rim_sh) == BOIL_OK);
		const BoilCompoundChildDesc kids[2] = {
			{rim_sh, BoilVec3f{0.0f, -10.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
			{rim_sh, BoilVec3f{0.0f, 10.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
		};
		REQUIRE(boil_shape_create_compound(w, kids, 2u, &ship_comp) == BOIL_OK);

		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = ship_comp;
		bd.motion_type = BOIL_MOTION_DYNAMIC;
		bd.mass = 2000.0f;
		bd.inertia_diag = BoilVec3f{1.0e5f, 1.0e5f, 1.0e5f};
		bd.dof_mask = 0x20u; /* Rz only */
		bd.linear_damping = 0.0f;
		bd.angular_damping = 0.0f;
		bd.position = make_pos(0.0, 0.0, 0.0);
		bd.angular_velocity = BoilVec3d{0.0, 0.0, 1.0};
		REQUIRE(boil_body_create(w, &bd, &ship) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, ship, false) == BOIL_OK);

		BoilCharacterDesc cd = boil_character_desc_default();
		cd.position = make_pos(0.0, -8.55, 0.0);
		cd.half_height = 0.6f;
		cd.radius = 0.3f;
		cd.mass = 80.0f;
		cd.apply_gravity = false;
		REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);

		BoilCharacterFrameDesc fd{};
		fd.ref_body = ship;
		fd.local_pos = BoilVec3f{0.0f, -8.55f, 0.0f};
		fd.local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f};
		fd.local_vel = BoilVec3f{0.0f, 0.0f, 0.0f};
		fd.attached = true;
		fd.seated = false;
		fd.zero_g = true;
		REQUIRE(boil_character_set_frame_ex(w, ch, &fd, false) == BOIL_OK);

		for (int i = 0; i < 60; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);

		BoilCharacterStateEx cs{};
		BoilCharacterFrameDesc got{};
		REQUIRE(boil_character_get_state_ex(w, ch, &cs) == BOIL_OK);
		REQUIRE(boil_character_get_frame(w, ch, &got) == BOIL_OK);
		CHECK(cs.ground_state == 0u /* OnGround */);
		CHECK(std::isfinite(got.local_pos.y));
		CHECK(std::abs(got.local_vel.y) < 0.2f);
		CHECK(got.local_pos.y > -9.0f);
		CHECK(got.local_pos.y < -8.0f);
		boil_world_destroy(w);
	}
}

TEST_CASE("PR16_FramedCharacterCheckpointBatchInertiaAndFrozenSoftPin") {
	constexpr double kDt = 1.0 / 60.0;

	// Subtest A: BCK1 v5 checkpoint of unseated framed character on accelerating ship matches uninterrupted replay bit-for-bit.
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -9.81, 0.0});
		BoilHandle deck_sh{}, ship{}, ch{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{10.0f, 0.5f, 10.0f}, 0.01f, &deck_sh) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = deck_sh;
		bd.motion_type = BOIL_MOTION_DYNAMIC;
		bd.mass = 1000.0f;
		bd.inertia_diag = BoilVec3f{1.0e4f, 1.0e4f, 1.0e4f};
		bd.linear_damping = 0.0f;
		bd.angular_damping = 0.0f;
		bd.position = make_pos(0.0, 0.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &ship) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, ship, false) == BOIL_OK);

		BoilCharacterDesc cd = boil_character_desc_default();
		cd.position = make_pos(0.0, 1.40, 0.0);
		cd.half_height = 0.6f;
		cd.radius = 0.3f;
		cd.mass = 80.0f;
		cd.apply_gravity = true;
		REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);
		BoilCharacterFrameDesc fd{};
		fd.ref_body = ship;
		fd.local_pos = BoilVec3f{0.0f, 1.40f, 0.0f};
		fd.local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f};
		fd.local_vel = BoilVec3f{0.0f, 0.0f, 0.0f};
		fd.attached = true;
		fd.seated = false;
		fd.zero_g = false;
		REQUIRE(boil_character_set_frame_ex(w, ch, &fd, false) == BOIL_OK);

		for (int i = 0; i < 10; ++i) {
			REQUIRE(boil_body_apply_force(w, ship, BoilVec3d{10000.0, 0.0, 0.0}) == BOIL_OK);
			REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
		}
		uint32_t ck_sz = 0u;
		REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_sz) == BOIL_OK);
		REQUIRE(ck_sz > 0u);
		std::vector<uint8_t> ck(ck_sz);
		REQUIRE(boil_world_export_checkpoint(w, ck.data(), ck_sz, &ck_sz) == BOIL_OK);

		for (int i = 0; i < 20; ++i) {
			REQUIRE(boil_body_apply_force(w, ship, BoilVec3d{10000.0, 0.0, 0.0}) == BOIL_OK);
			REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
		}
		const uint64_t expected_hash = boil_world_state_hash(w);
		BoilCharacterFrameDesc exp_fr{};
		REQUIRE(boil_character_get_frame(w, ch, &exp_fr) == BOIL_OK);

		REQUIRE(boil_world_import_checkpoint(w, ck.data(), ck_sz) == BOIL_OK);
		for (int i = 0; i < 20; ++i) {
			REQUIRE(boil_body_apply_force(w, ship, BoilVec3d{10000.0, 0.0, 0.0}) == BOIL_OK);
			REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
		}
		CHECK(boil_world_state_hash(w) == expected_hash);
		BoilCharacterFrameDesc got_fr{};
		REQUIRE(boil_character_get_frame(w, ch, &got_fr) == BOIL_OK);
		CHECK(got_fr.local_pos.x == exp_fr.local_pos.x);
		CHECK(got_fr.local_pos.y == exp_fr.local_pos.y);
		CHECK(got_fr.local_pos.z == exp_fr.local_pos.z);
		CHECK(got_fr.local_vel.x == exp_fr.local_vel.x);
		CHECK(got_fr.local_vel.y == exp_fr.local_vel.y);
		CHECK(got_fr.local_vel.z == exp_fr.local_vel.z);
		boil_world_destroy(w);
	}

	// Subtest B: boil_body_create_batch applies full 3x3 auto-derived off-diagonal inertia matching boil_body_create.
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		BoilHandle box{}, comp{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box) == BOIL_OK);
		const BoilCompoundChildDesc kids[2] = {
			{box, BoilVec3f{0.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
			{box, BoilVec3f{2.0f, 1.5f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
		};
		REQUIRE(boil_shape_create_compound(w, kids, 2u, &comp) == BOIL_OK);

		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = comp;
		bd.motion_type = BOIL_MOTION_DYNAMIC;
		bd.mass = 0.0f; /* auto-derive mass */
		bd.inertia_diag = BoilVec3f{0.0f, 0.0f, 0.0f}; /* auto-derive full 3x3 inertia */
		bd.linear_damping = 0.0f;
		bd.angular_damping = 0.0f;
		bd.position = make_pos(0.0, 0.0, 0.0);
		BoilHandle single_b{}, batch_b{};
		REQUIRE(boil_body_create(w, &bd, &single_b) == BOIL_OK);
		bd.position = make_pos(100.0, 0.0, 0.0);
		REQUIRE(boil_body_create_batch(w, &bd, 1u, &batch_b) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, single_b, false) == BOIL_OK);
		REQUIRE(boil_body_set_can_sleep(w, batch_b, false) == BOIL_OK);

		for (int i = 0; i < 10; ++i) {
			REQUIRE(boil_body_apply_torque(w, single_b, BoilVec3d{100.0, 0.0, 0.0}) == BOIL_OK);
			REQUIRE(boil_body_apply_torque(w, batch_b, BoilVec3d{100.0, 0.0, 0.0}) == BOIL_OK);
			REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
		}
		BoilVec3d lv_s{}, av_s{}, lv_b{}, av_b{};
		REQUIRE(boil_body_get_velocity(w, single_b, &lv_s, &av_s) == BOIL_OK);
		REQUIRE(boil_body_get_velocity(w, batch_b, &lv_b, &av_b) == BOIL_OK);
		CHECK(std::abs(av_s.y) > 1.0e-3); /* confirms off-diagonal I_xy coupling */
		CHECK(av_b.x == doctest::Approx(av_s.x).epsilon(1.0e-6));
		CHECK(av_b.y == doctest::Approx(av_s.y).epsilon(1.0e-6));
		CHECK(av_b.z == doctest::Approx(av_s.z).epsilon(1.0e-6));
		boil_world_destroy(w);
	}

	// Subtest C: Frozen (inv_mass == 0) soft-body vertex pinned to static anchor accumulates zero bogus pin reaction.
	{
		BoilWorld *w = make_cpu_world();
		BoilHandle anchor_sh{}, anchor{}, sb{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &anchor_sh) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = anchor_sh;
		bd.motion_type = BOIL_MOTION_STATIC;
		bd.position = make_pos(0.0, 0.0, 0.0);
		REQUIRE(boil_body_create(w, &bd, &anchor) == BOIL_OK);

		const BoilVec3f verts[2] = {{0.0f, 1.0f, 0.0f}, {1.0f, 1.0f, 0.0f}};
		const float im[2] = {0.0f, 1.0f};
		const uint32_t edges[2] = {0u, 1u};
		const float ecomp[1] = {0.0f};
		REQUIRE(boil_soft_create_mesh(w, make_pos(0.0, 0.0, 0.0), verts, im, 2u, edges, ecomp, 1u, nullptr, 0u, &sb) == BOIL_OK);
		REQUIRE(boil_soft_pin_vertex(w, sb, 0u, anchor, BoilVec3f{0.0f, 0.0f, 0.0f}, 1.0e-4f) == BOIL_OK);

		for (int i = 0; i < 5; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);

		BoilSoftPinReaction rxn{};
		REQUIRE(boil_soft_get_pin_reaction(w, sb, anchor, &rxn) == BOIL_OK);
		CHECK(rxn.taut_pin_count == 0u);
		CHECK(rxn.force_n.x == 0.0);
		CHECK(rxn.force_n.y == 0.0);
		CHECK(rxn.force_n.z == 0.0);
		CHECK(rxn.torque_nm.x == 0.0);
		CHECK(rxn.torque_nm.y == 0.0);
		CHECK(rxn.torque_nm.z == 0.0);
		CHECK(rxn.impulse_ns.x == 0.0);
		CHECK(rxn.impulse_ns.y == 0.0);
		CHECK(rxn.impulse_ns.z == 0.0);
		CHECK(rxn.max_pin_force_n == 0.0f);
		boil_world_destroy(w);
	}
}

TEST_CASE("PR17_PairwiseShapesAndBodiesDistanceAndShapeRay") {
	BoilWorld *w = make_cpu_world();

	uint32_t mat_a = 0u, mat_b = 0u, mat_c = 0u;
	BoilMaterialDesc md{0.5f, 0.45f, 0.1f, 1000.0f, 1.0e5f, 0.2f, 0.5f, 0.4f};
	REQUIRE(boil_material_register(w, &md, &mat_a) == BOIL_OK);
	REQUIRE(boil_material_register(w, &md, &mat_b) == BOIL_OK);
	REQUIRE(boil_material_register(w, &md, &mat_c) == BOIL_OK);

	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.0f, &box) == BOIL_OK);
	BoilWorldPose pose_a{make_pos(0.0, 0.0, 0.0), BoilQuatd{0.0, 0.0, 0.0, 1.0}};
	BoilWorldPose pose_b{make_pos(2.0, 0.0, 0.0), BoilQuatd{0.0, 0.0, 0.0, 1.0}};

	// 1. Convex-vs-convex separation
	BoilShapeDistanceHit hit{};
	REQUIRE(boil_query_shapes_distance(w, box, pose_a, box, pose_b, 5.0, &hit) == BOIL_OK);
	REQUIRE(hit.valid);
	CHECK_FALSE(hit.overlapping);
	CHECK(hit.signed_distance == doctest::Approx(1.0).epsilon(1e-4));
	CHECK(hit.point_a.local_x == doctest::Approx(0.5).epsilon(1e-4));
	CHECK(hit.point_b.local_x == doctest::Approx(1.5).epsilon(1e-4));
	CHECK(hit.normal.x == doctest::Approx(1.0f).epsilon(1e-4));

	// Max distance pruning returns valid == false
	REQUIRE(boil_query_shapes_distance(w, box, pose_a, box, pose_b, 0.5, &hit) == BOIL_OK);
	CHECK_FALSE(hit.valid);

	// 2. Convex-vs-convex EPA penetration depth & witness points
	pose_b.position = make_pos(0.8, 0.0, 0.0);
	REQUIRE(boil_query_shapes_distance(w, box, pose_a, box, pose_b, 5.0, &hit) == BOIL_OK);
	REQUIRE(hit.valid);
	CHECK(hit.overlapping);
	CHECK(hit.signed_distance == doctest::Approx(-0.2).epsilon(1e-3));
	CHECK(hit.normal.x == doctest::Approx(1.0f).epsilon(1e-3));

	// 3. Compound-vs-compound with per-child material/sub-shape & disabled child skipped
	BoilHandle sph{};
	REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
	BoilCompoundChildExDesc kids_a[2]{};
	kids_a[0] = {sph, BoilVec3f{0.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}, mat_a, 11u};
	kids_a[1] = {sph, BoilVec3f{1.2f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}, mat_c, 99u};
	BoilCompoundChildExDesc kids_b[1]{};
	kids_b[0] = {sph, BoilVec3f{0.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}, mat_b, 22u};
	BoilHandle comp_a{}, comp_b{};
	REQUIRE(boil_shape_create_compound_ex(w, kids_a, 2u, &comp_a) == BOIL_OK);
	REQUIRE(boil_shape_create_compound_ex(w, kids_b, 1u, &comp_b) == BOIL_OK);
	REQUIRE(boil_shape_set_compound_child_enabled(w, comp_a, 1u, false) == BOIL_OK);

	pose_b.position = make_pos(2.0, 0.0, 0.0);
	REQUIRE(boil_query_shapes_distance(w, comp_a, pose_a, comp_b, pose_b, 5.0, &hit) == BOIL_OK);
	REQUIRE(hit.valid);
	CHECK_FALSE(hit.overlapping);
	CHECK(hit.signed_distance == doctest::Approx(1.0).epsilon(1e-4));
	CHECK(hit.material_a == mat_a);
	CHECK(hit.material_b == mat_b);
	uint32_t ci = 0u, tag = 0u, mat_dec = 0u;
	REQUIRE(boil_shape_decode_sub_shape(w, comp_a, hit.sub_shape_a, &ci, &tag, &mat_dec) == BOIL_OK);
	CHECK(ci == 0u);
	CHECK(tag == 11u);
	CHECK(mat_dec == mat_a);
	REQUIRE(boil_shape_decode_sub_shape(w, comp_b, hit.sub_shape_b, &ci, &tag, &mat_dec) == BOIL_OK);
	CHECK(ci == 0u);
	CHECK(tag == 22u);
	CHECK(mat_dec == mat_b);

	// 4. Convex-vs-triangle-mesh & convex-vs-plane
	const BoilVec3f verts[3] = {{-2.0f, 0.0f, -2.0f}, {2.0f, 0.0f, 2.0f}, {2.0f, 0.0f, -2.0f}};
	const uint32_t idx[3] = {0u, 1u, 2u}; // CCW normal = +Y
	const uint32_t tri_mats[1] = {mat_b};
	BoilHandle mesh{}, plane{};
	REQUIRE(boil_shape_create_mesh_ex(w, verts, 3u, idx, 3u, tri_mats, &mesh) == BOIL_OK);
	REQUIRE(boil_shape_create_plane(w, BoilVec3f{0.0f, 1.0f, 0.0f}, 0.0f, &plane) == BOIL_OK);

	pose_a.position = make_pos(0.5, 1.25, -0.25);
	pose_b.position = make_pos(0.0, 0.0, 0.0);
	REQUIRE(boil_query_shapes_distance(w, sph, pose_a, mesh, pose_b, 5.0, &hit) == BOIL_OK);
	REQUIRE(hit.valid);
	CHECK(hit.signed_distance == doctest::Approx(0.75).epsilon(1e-3));
	CHECK(hit.material_b == mat_b);
	REQUIRE(boil_query_shapes_distance(w, sph, pose_a, plane, pose_b, 5.0, &hit) == BOIL_OK);
	REQUIRE(hit.valid);
	CHECK(hit.signed_distance == doctest::Approx(0.75).epsilon(1e-3));

	// 5. Interstellar 10^12 m precision
	const int64_t cell = 244140625LL; // ~1.0e12 m / 4096 m
	BoilWorldPose far_a{{cell, 0, 0, 0.0, 0.0, 0.0}, BoilQuatd{0.0, 0.0, 0.0, 1.0}};
	BoilWorldPose far_b{{cell, 0, 0, 1.5, 0.0, 0.0}, BoilQuatd{0.0, 0.0, 0.0, 1.0}};
	REQUIRE(boil_query_shapes_distance(w, sph, far_a, sph, far_b, 5.0, &hit) == BOIL_OK);
	REQUIRE(hit.valid);
	CHECK(hit.signed_distance == doctest::Approx(0.5).epsilon(1e-6));

	// 6. boil_query_bodies_distance falls back to body materials
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = sph;
	bd.motion_type = BOIL_MOTION_STATIC;
	bd.material_id = mat_a;
	bd.position = far_a.position;
	BoilHandle ba{}, bb{};
	REQUIRE(boil_body_create(w, &bd, &ba) == BOIL_OK);
	bd.material_id = mat_b;
	bd.position = far_b.position;
	REQUIRE(boil_body_create(w, &bd, &bb) == BOIL_OK);
	REQUIRE(boil_query_bodies_distance(w, ba, bb, 5.0, &hit) == BOIL_OK);
	REQUIRE(hit.valid);
	CHECK(hit.signed_distance == doctest::Approx(0.5).epsilon(1e-6));
	CHECK(hit.material_a == mat_a);
	CHECK(hit.material_b == mat_b);

	// 7. boil_query_shape_ray front vs back face culling
	BoilRayHit rhit{};
	pose_a.position = make_pos(0.0, 0.0, 0.0);
	// Ray from below (+Y) hits back face of CCW +Y triangle
	REQUIRE(boil_query_shape_ray(w, mesh, pose_a, make_pos(0.5, -1.0, -0.25), BoilVec3d{0.0, 1.0, 0.0}, 5.0, false, &rhit) == BOIL_OK);
	CHECK(rhit.hit);
	CHECK(rhit.distance == doctest::Approx(1.0).epsilon(1e-4));
	CHECK(rhit.material_id == mat_b);
	REQUIRE(boil_query_shape_ray(w, mesh, pose_a, make_pos(0.5, -1.0, -0.25), BoilVec3d{0.0, 1.0, 0.0}, 5.0, true, &rhit) == BOIL_OK);
	CHECK_FALSE(rhit.hit);
	// Ray from above (-Y) hits front face even with cull_backfaces = true
	REQUIRE(boil_query_shape_ray(w, mesh, pose_a, make_pos(0.5, 1.0, -0.25), BoilVec3d{0.0, -1.0, 0.0}, 5.0, true, &rhit) == BOIL_OK);
	CHECK(rhit.hit);
	CHECK(rhit.distance == doctest::Approx(1.0).epsilon(1e-4));

	boil_world_destroy(w);
}

TEST_CASE("PR17_RayCastBackfaceCulling") {
	BoilWorld *w = make_cpu_world();

	// Two parallel quads along Z:
	// near plane at z=2 with normal pointing +Z (back-facing to a ray going +Z from z=0),
	// far plane at z=5 with normal pointing -Z (front-facing to a ray going +Z from z=0).
	const BoilVec3f verts[8] = {
		{-2.0f, -2.0f, 2.0f}, {2.0f, -2.0f, 2.0f}, {2.0f, 2.0f, 2.0f}, {-2.0f, 2.0f, 2.0f},
		{-2.0f, -2.0f, 5.0f}, {2.0f, -2.0f, 5.0f}, {2.0f, 2.0f, 5.0f}, {-2.0f, 2.0f, 5.0f},
	};
	const uint32_t indices[12] = {
		0u, 1u, 2u, 0u, 2u, 3u, // near quad at z=2, normal +Z (backface from z=0)
		4u, 6u, 5u, 4u, 7u, 6u, // far quad at z=5, normal -Z (frontface from z=0)
	};
	BoilHandle mesh{};
	REQUIRE(boil_shape_create_mesh(w, verts, 8u, indices, 12u, 0u, &mesh) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = mesh;
	bd.motion_type = BOIL_MOTION_STATIC;
	BoilHandle wall{};
	REQUIRE(boil_body_create(w, &bd, &wall) == BOIL_OK);

	// Also place a second front-facing box at z=8 to exercise multi-hit ray_all_ex.
	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{1.0f, 1.0f, 0.5f}, 0.0f, &box) == BOIL_OK);
	bd.shape = box;
	bd.position = make_pos(0.0, 0.0, 8.0);
	BoilHandle back_box{};
	REQUIRE(boil_body_create(w, &bd, &back_box) == BOIL_OK);

	BoilRayHit hit{};
	REQUIRE(boil_query_ray_ex(w, make_pos(0.0, 0.0, 0.0), BoilVec3d{0.0, 0.0, 1.0}, 20.0, nullptr, false, &hit) == BOIL_OK);
	REQUIRE(hit.hit);
	CHECK(hit.body.index == wall.index);
	CHECK(hit.distance == doctest::Approx(2.0).epsilon(1e-4));

	REQUIRE(boil_query_ray_ex(w, make_pos(0.0, 0.0, 0.0), BoilVec3d{0.0, 0.0, 1.0}, 20.0, nullptr, true, &hit) == BOIL_OK);
	REQUIRE(hit.hit);
	CHECK(hit.body.index == wall.index);
	CHECK(hit.distance == doctest::Approx(5.0).epsilon(1e-4));
	CHECK(hit.normal.z == doctest::Approx(-1.0f).epsilon(1e-4));

	// Sizing probe + full readback for boil_query_ray_all_ex
	uint32_t cnt = 0u;
	REQUIRE(boil_query_ray_all_ex(w, make_pos(0.0, 0.0, 0.0), BoilVec3d{0.0, 0.0, 1.0}, 20.0, nullptr, true, nullptr, 0u, &cnt) == BOIL_OK);
	REQUIRE(cnt == 2u);
	BoilRayHit hits[4]{};
	REQUIRE(boil_query_ray_all_ex(w, make_pos(0.0, 0.0, 0.0), BoilVec3d{0.0, 0.0, 1.0}, 20.0, nullptr, true, hits, 4u, &cnt) == BOIL_OK);
	REQUIRE(cnt == 2u);
	CHECK(hits[0].body.index == wall.index);
	CHECK(hits[0].distance == doctest::Approx(5.0).epsilon(1e-4));
	CHECK(hits[1].body.index == back_box.index);
	CHECK(hits[1].distance == doctest::Approx(7.5).epsilon(1e-4));

	REQUIRE(boil_query_ray_all_ex(w, make_pos(0.0, 0.0, 0.0), BoilVec3d{0.0, 0.0, 1.0}, 20.0, nullptr, false, hits, 4u, &cnt) == BOIL_OK);
	REQUIRE(cnt == 2u);
	CHECK(hits[0].distance == doctest::Approx(2.0).epsilon(1e-4));

	boil_world_destroy(w);
}

TEST_CASE("PR17_Chr1CheckpointPreservesPreImpulseRefVelocity") {
	constexpr double kDt = 1.0 / 60.0;
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});

	BoilHandle deck_sh{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{20.0f, 0.5f, 20.0f}, 0.01f, &deck_sh) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = deck_sh;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 1000.0f;
	bd.inertia_diag = BoilVec3f{10000.0f, 10000.0f, 10000.0f};
	bd.linear_damping = 0.0f;
	bd.angular_damping = 0.0f;
	bd.position = make_pos(0.0, 0.0, 0.0);
	BoilHandle ship{};
	REQUIRE(boil_body_create(w, &bd, &ship) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, ship, false) == BOIL_OK);

	BoilCharacterDesc cd = boil_character_desc_default();
	cd.position = make_pos(0.0, 1.4, 0.0);
	cd.half_height = 0.6f;
	cd.radius = 0.3f;
	cd.mass = 80.0f;
	cd.apply_gravity = false;
	BoilHandle ch{};
	REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);

	BoilCharacterFrameDesc fd{};
	fd.ref_body = ship;
	fd.local_pos = BoilVec3f{0.0f, 1.4f, 0.0f};
	fd.local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f};
	fd.local_vel = BoilVec3f{0.0f, 0.0f, 0.0f};
	fd.attached = true;
	REQUIRE(boil_character_set_frame_ex(w, ch, &fd, false) == BOIL_OK);

	for (int i = 0; i < 3; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);

	// Apply instantaneous shock impulse to ship BETWEEN step() and export_checkpoint()
	REQUIRE(boil_body_apply_impulse(w, ship, BoilVec3d{6000.0, 0.0, 0.0}) == BOIL_OK);

	uint32_t ck_sz = 0u;
	REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_sz) == BOIL_OK);
	REQUIRE(ck_sz > 0u);
	std::vector<uint8_t> ck(ck_sz);
	REQUIRE(boil_world_export_checkpoint(w, ck.data(), ck_sz, &ck_sz) == BOIL_OK);

	for (int i = 0; i < 5; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
	const uint64_t expected_hash = boil_world_state_hash(w);
	BoilCharacterFrameDesc exp_fr{};
	REQUIRE(boil_character_get_frame(w, ch, &exp_fr) == BOIL_OK);
	CHECK(exp_fr.local_vel.x < -1.0f); // non-inertial backward shock experienced by crew

	REQUIRE(boil_world_import_checkpoint(w, ck.data(), ck_sz) == BOIL_OK);
	for (int i = 0; i < 5; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
	CHECK(boil_world_state_hash(w) == expected_hash);
	BoilCharacterFrameDesc got_fr{};
	REQUIRE(boil_character_get_frame(w, ch, &got_fr) == BOIL_OK);
	CHECK(got_fr.local_vel.x == exp_fr.local_vel.x);
	CHECK(got_fr.local_vel.y == exp_fr.local_vel.y);
	CHECK(got_fr.local_vel.z == exp_fr.local_vel.z);

	boil_world_destroy(w);
}

TEST_CASE("PR17_BodyMassPropsBoundsAndShapeMassProps") {
	BoilWorld *w = make_cpu_world();

	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{1.0f, 0.5f, 0.25f}, 0.0f, &box) == BOIL_OK);
	BoilShapeMassPropsReport smp{};
	REQUIRE(boil_shape_compute_mass_props(w, box, 500.0f, &smp) == BOIL_OK);
	// Volume = 2 * 1 * 0.5 = 1 m^3 => m = 500 kg
	CHECK(smp.mass == doctest::Approx(500.0f).epsilon(1e-4));
	CHECK(smp.center_of_mass.x == doctest::Approx(0.0f).epsilon(1e-5));
	// Ixx = m/12 * (1^2 + 0.5^2) = 500 * 1.25 / 12
	CHECK(smp.inertia_sym6[0] == doctest::Approx(500.0f * 1.25f / 12.0f).epsilon(1e-3));
	CHECK(smp.inertia_sym6[1] == doctest::Approx(500.0f * 4.25f / 12.0f).epsilon(1e-3));
	CHECK(smp.inertia_sym6[2] == doctest::Approx(500.0f * 5.00f / 12.0f).epsilon(1e-3));
	CHECK(smp.inertia_sym6[3] == doctest::Approx(0.0f).epsilon(1e-4));

	// Asymmetric compound has shifted CoM and non-zero off-diagonal I_xy
	BoilHandle unit_box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.0f, &unit_box) == BOIL_OK);
	const BoilCompoundChildDesc kids[2] = {
		{unit_box, BoilVec3f{0.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
		{unit_box, BoilVec3f{2.0f, 2.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
	};
	BoilHandle comp{};
	REQUIRE(boil_shape_create_compound(w, kids, 2u, &comp) == BOIL_OK);
	REQUIRE(boil_shape_compute_mass_props(w, comp, 100.0f, &smp) == BOIL_OK);
	CHECK(smp.mass == doctest::Approx(200.0f).epsilon(1e-4));
	CHECK(smp.center_of_mass.x == doctest::Approx(1.0f).epsilon(1e-4));
	CHECK(smp.center_of_mass.y == doctest::Approx(1.0f).epsilon(1e-4));
	CHECK(smp.inertia_sym6[3] == doctest::Approx(-200.0f).epsilon(1e-2)); // -sum(m * dx * dy)

	// Body mass props with 90 deg rotation around Z swaps world Ixx and Iyy
	constexpr double kInvSqrt2 = 0.70710678118654752440;
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = box;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 12.0f;
	bd.inertia_diag = BoilVec3f{2.0f, 5.0f, 7.0f};
	bd.position = make_pos(10.0, 2.0, -3.0);
	bd.rotation = BoilQuatd{0.0, 0.0, kInvSqrt2, kInvSqrt2};
	BoilHandle dyn{};
	REQUIRE(boil_body_create(w, &bd, &dyn) == BOIL_OK);

	BoilBodyMassPropsReport bmp{};
	REQUIRE(boil_body_get_mass_props(w, dyn, &bmp) == BOIL_OK);
	CHECK(bmp.mass == doctest::Approx(12.0).epsilon(1e-9));
	CHECK(bmp.inv_mass == doctest::Approx(1.0 / 12.0).epsilon(1e-9));
	CHECK(bmp.inertia_diag.x == doctest::Approx(2.0f).epsilon(1e-5));
	CHECK(bmp.inertia_diag.y == doctest::Approx(5.0f).epsilon(1e-5));
	CHECK(bmp.inertia_diag.z == doctest::Approx(7.0f).epsilon(1e-5));
	CHECK(bmp.world_inertia_sym6[0] == doctest::Approx(5.0f).epsilon(1e-4));
	CHECK(bmp.world_inertia_sym6[1] == doctest::Approx(2.0f).epsilon(1e-4));
	CHECK(bmp.world_inertia_sym6[2] == doctest::Approx(7.0f).epsilon(1e-4));
	CHECK(bmp.world_inertia_sym6[3] == doctest::Approx(0.0f).epsilon(1e-4));

	// Rotated bounds swap X and Y half-extents (1.0, 0.5, 0.25) -> (0.5, 1.0, 0.25)
	BoilWorldBounds wb{};
	REQUIRE(boil_body_get_bounds(w, dyn, &wb) == BOIL_OK);
	REQUIRE(wb.valid);
	CHECK(wb.min.local_x == doctest::Approx(9.5).epsilon(1e-4));
	CHECK(wb.max.local_x == doctest::Approx(10.5).epsilon(1e-4));
	CHECK(wb.min.local_y == doctest::Approx(1.0).epsilon(1e-4));
	CHECK(wb.max.local_y == doctest::Approx(3.0).epsilon(1e-4));
	CHECK(wb.min.local_z == doctest::Approx(-3.25).epsilon(1e-4));
	CHECK(wb.max.local_z == doctest::Approx(-2.75).epsilon(1e-4));

	// Static body reports zero mass/inv_mass/inertia
	bd.motion_type = BOIL_MOTION_STATIC;
	BoilHandle stat{};
	REQUIRE(boil_body_create(w, &bd, &stat) == BOIL_OK);
	REQUIRE(boil_body_get_mass_props(w, stat, &bmp) == BOIL_OK);
	CHECK(bmp.mass == 0.0);
	CHECK(bmp.inv_mass == 0.0);
	CHECK(bmp.world_inertia_sym6[0] == 0.0f);

	boil_world_destroy(w);
}

TEST_CASE("PR17_ContactEventExSignedImpulseVecAndPostClosingSpeed") {
	BoilWorld *w = make_cpu_world();
	uint32_t mat{};
	BoilMaterialDesc md{0.6f, 0.5f, 0.0f, 1000.0f, 1.0e5f, 0.2f, 0.5f, 0.4f};
	REQUIRE(boil_material_register(w, &md, &mat) == BOIL_OK);

	BoilHandle floor_sh{}, box_sh{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{20.0f, 0.5f, 20.0f}, 0.0f, &floor_sh) == BOIL_OK);
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.0f, &box_sh) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = floor_sh;
	bd.material_id = mat;
	bd.motion_type = BOIL_MOTION_STATIC;
	bd.position = make_pos(0.0, -0.5, 0.0);
	BoilHandle floor_b{};
	REQUIRE(boil_body_create(w, &bd, &floor_b) == BOIL_OK);

	bd.shape = box_sh;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 2.0f;
	bd.linear_damping = 0.0f;
	bd.angular_damping = 0.0f;
	bd.position = make_pos(0.0, 0.49, 0.0);
	bd.linear_velocity = BoilVec3d{6.0, -4.0, 0.0};
	BoilHandle dyn{};
	REQUIRE(boil_body_create(w, &bd, &dyn) == BOIL_OK);

	REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);

	// Sizing probe MUST NOT clear events
	uint32_t probe_count = 0u;
	REQUIRE(boil_world_drain_contacts_ex(w, nullptr, 0u, &probe_count) == BOIL_OK);
	REQUIRE(probe_count > 0u);

	std::vector<BoilContactEventEx> evs(probe_count);
	uint32_t got = 0u;
	REQUIRE(boil_world_drain_contacts_ex(w, evs.data(), probe_count, &got) == BOIL_OK);
	REQUIRE(got == probe_count);

	float j_n_sum = 0.0f, j_t_sum = 0.0f, j_x_b = 0.0f;
	bool saw_box = false;
	for (const BoilContactEventEx &ex : evs) {
		const BoilContactEvent &e = ex.base;
		const float n_dot_j =
			ex.impulse_vec.x * e.world_normal.x +
			ex.impulse_vec.y * e.world_normal.y +
			ex.impulse_vec.z * e.world_normal.z;
		CHECK(n_dot_j == doctest::Approx(e.normal_impulse).epsilon(1e-3));
		const float tx = ex.impulse_vec.x - n_dot_j * e.world_normal.x;
		const float ty = ex.impulse_vec.y - n_dot_j * e.world_normal.y;
		const float tz = ex.impulse_vec.z - n_dot_j * e.world_normal.z;
		const float t_mag = std::sqrt(tx * tx + ty * ty + tz * tz);
		CHECK(t_mag == doctest::Approx(e.tangent_impulse).epsilon(1e-3));
		CHECK(ex.post_closing_speed >= -1.0e-3f);
		const float sign_on_dyn = (e.body_b.index == dyn.index) ? 1.0f : -1.0f;
		j_n_sum += e.normal_impulse;
		j_t_sum += e.tangent_impulse;
		j_x_b += sign_on_dyn * ex.impulse_vec.x;
		saw_box = true;
	}
	REQUIRE(saw_box);
	CHECK(j_n_sum > 0.0f);
	CHECK(j_t_sum > 0.0f);
	CHECK(j_x_b < -0.5f); // friction opposes +X sliding velocity of dynamic box

	boil_world_destroy(w);
}

TEST_CASE("PR17_Fp64InvMassMicroFlowEjectAndSlowAblation") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});

	BoilHandle sph{};
	REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = sph;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 1000.0f;
	bd.linear_damping = 0.0f;
	bd.angular_damping = 0.0f;
	BoilHandle craft{};
	REQUIRE(boil_body_create(w, &bd, &craft) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, craft, false) == BOIL_OK);

	constexpr double kDm = 4.45e-8;
	constexpr int kTicks = 1000;
	for (int i = 0; i < kTicks; ++i) {
		REQUIRE(boil_body_eject_mass(w, craft, kDm, BoilVec3d{0.0, 0.0, 0.0}, BoilVec3d{-100.0, 0.0, 0.0}) == BOIL_OK);
	}
	const double expected_mass = 1000.0 - kDm * static_cast<double>(kTicks);
	BoilBodyMassPropsReport bmp{};
	REQUIRE(boil_body_get_mass_props(w, craft, &bmp) == BOIL_OK);
	CHECK(std::abs(bmp.mass - expected_mass) < 1.0e-9);

	// Survives BCK1 v5 checkpoint export/import without FP32 rounding
	uint32_t ck_sz = 0u;
	REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_sz) == BOIL_OK);
	std::vector<uint8_t> ck(ck_sz);
	REQUIRE(boil_world_export_checkpoint(w, ck.data(), ck_sz, &ck_sz) == BOIL_OK);
	REQUIRE(boil_world_import_checkpoint(w, ck.data(), ck_sz) == BOIL_OK);
	REQUIRE(boil_body_get_mass_props(w, craft, &bmp) == BOIL_OK);
	CHECK(std::abs(bmp.mass - expected_mass) < 1.0e-9);

	// Slow thermal ablation also accumulates accurately in FP64
	BoilAtmosphereDesc ad{};
	ad.sea_level_density = 1.225;
	ad.scale_height = 8500.0;
	ad.vacuum_cutoff_altitude = 120000.0;
	REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);

	bd.position = make_pos(50.0, 0.0, 0.0);
	bd.linear_velocity = BoilVec3d{4000.0, 0.0, 0.0};
	BoilHandle abl_body{};
	REQUIRE(boil_body_create(w, &bd, &abl_body) == BOIL_OK);
	REQUIRE(boil_body_set_thermal_ablation(
		w, abl_body, true, 0.5f, 1.0f, 300.0f, 1.0e7f, 900.0f, 0.85f, 10.0f) == BOIL_OK);
	for (int i = 0; i < 10; ++i) {
		REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	}
	REQUIRE(boil_body_get_mass_props(w, abl_body, &bmp) == BOIL_OK);
	BoilBodyMassPropsReport before_ck = bmp;
	CHECK(bmp.mass < 1000.0);
	BoilBodyThermalState ts{};
	REQUIRE(boil_body_get_thermal_state(w, abl_body, &ts) == BOIL_OK);
	CHECK(ts.total_ablated_kg > 0.0f);
	CHECK(1000.0 - bmp.mass == doctest::Approx(static_cast<double>(ts.total_ablated_kg)).epsilon(1e-3));
	CHECK(before_ck.inv_mass > 1.0 / 1000.0);

	boil_world_destroy(w);
}

TEST_CASE("PR17_SixDofPerDofMotorTelemetryIsolation") {
	BoilWorld *w = make_cpu_world();
	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.4f, 0.4f, 0.4f}, 0.01f, &box) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = box;
	bd.motion_type = BOIL_MOTION_STATIC;
	bd.position = make_pos(0.0, 5.0, 0.0);
	BoilHandle chassis{};
	REQUIRE(boil_body_create(w, &bd, &chassis) == BOIL_OK);

	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 15.0f;
	bd.inertia_diag = BoilVec3f{2.0f, 2.0f, 2.0f};
	bd.linear_damping = 0.05f;
	bd.angular_damping = 0.05f;
	bd.position = make_pos(0.0, 4.9, 0.0);
	BoilHandle hub{};
	REQUIRE(boil_body_create(w, &bd, &hub) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, hub, false) == BOIL_OK);

	BoilJointDesc jd = boil_joint_desc_default();
	jd.kind = 7u; // SixDof
	jd.body_a = chassis;
	jd.body_b = hub;
	jd.local_axis_a = BoilVec3f{1.0f, 0.0f, 0.0f};
	jd.local_axis_b = BoilVec3f{1.0f, 0.0f, 0.0f};
	jd.local_normal_a = BoilVec3f{0.0f, 1.0f, 0.0f};
	jd.local_normal_b = BoilVec3f{0.0f, 1.0f, 0.0f};
	jd.dof_locked_mask = 0x25u; // lock Tx(0), Tz(2), Rz(5); free Ty(1), Rx(3), Ry(4)
	BoilHandle j{};
	REQUIRE(boil_joint_create(w, &jd, &j) == BOIL_OK);
	REQUIRE(boil_joint_set_dof_motor(w, j, 1u, 2u, 0.0f, 500.0f, 200.0f, 20.0f) == BOIL_OK);   // Y suspension
	REQUIRE(boil_joint_set_dof_motor(w, j, 3u, 1u, 12.0f, 200.0f, 0.0f, 0.0f) == BOIL_OK);    // Rx drive
	REQUIRE(boil_joint_set_dof_motor(w, j, 4u, 2u, 0.35f, 150.0f, 120.0f, 15.0f) == BOIL_OK); // Ry steer

	// Single-substep exact check: impulse_sq_over_dt[k] == lambda_k^2 / dt
	constexpr double kDt = 1.0 / 60.0;
	REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
	BoilJointDofMotorTelemetry t1{};
	REQUIRE(boil_joint_get_dof_motor_telemetry(w, j, &t1) == BOIL_OK);
	REQUIRE(t1.solved);
	CHECK(t1.impulse_sq_over_dt[3] > 0.0f);
	CHECK(t1.impulse_sq_over_dt[3] == doctest::Approx(t1.impulse[3] * t1.impulse[3] / static_cast<float>(kDt)).epsilon(1e-3));
	for (uint32_t inactive : {0u, 2u, 5u}) {
		CHECK(t1.impulse[inactive] == 0.0f);
		CHECK(t1.work_joules[inactive] == 0.0f);
		CHECK(t1.positive_work_joules[inactive] == 0.0f);
		CHECK(t1.impulse_sq_over_dt[inactive] == 0.0f);
	}

	// Multi-substep (substeps = 4): all active DOFs remain isolated and Cauchy-Schwarz holds
	REQUIRE(boil_world_step(w, kDt, 4u) == BOIL_OK);
	BoilJointDofMotorTelemetry t4{};
	REQUIRE(boil_joint_get_dof_motor_telemetry(w, j, &t4) == BOIL_OK);
	REQUIRE(t4.solved);
	CHECK(std::abs(t4.work_joules[1]) > 0.0f);
	CHECK(t4.work_joules[3] > 0.0f);
	CHECK(std::abs(t4.work_joules[4]) > 0.0f);
	CHECK(t4.impulse_sq_over_dt[3] > 0.0f);
	CHECK(t4.impulse_sq_over_dt[3] >= (t4.impulse[3] * t4.impulse[3] / static_cast<float>(kDt)) * 0.999f);
	for (uint32_t inactive : {0u, 2u, 5u}) {
		CHECK(t4.impulse[inactive] == 0.0f);
		CHECK(t4.work_joules[inactive] == 0.0f);
		CHECK(t4.positive_work_joules[inactive] == 0.0f);
		CHECK(t4.impulse_sq_over_dt[inactive] == 0.0f);
	}

	boil_world_destroy(w);
}

TEST_CASE("PR18_CheckpointAux2AllFiveGroupsRewind") {
	BoilWorld *w = make_cpu_world();
	const BoilQuatd id_q{0.0, 0.0, 0.0, 1.0};
	const BoilVec3d zero_d{0.0, 0.0, 0.0};

	// Group 5: custom material with rolling/spin friction
	uint32_t mat{};
	BoilMaterialDesc md{0.6f, 0.5f, 0.0f, 1000.0f, 1.0e5f, 0.2f, 0.5f, 0.4f};
	REQUIRE(boil_material_register(w, &md, &mat) == BOIL_OK);
	REQUIRE(boil_material_set_rolling_spin(w, mat, 0.12f, 0.08f) == BOIL_OK);

	// Shapes & floor
	BoilHandle floor_sh{}, box_sh{}, sph_sh{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{50.0f, 0.5f, 50.0f}, 0.0f, &floor_sh) == BOIL_OK);
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.8f, 0.4f, 1.5f}, 0.02f, &box_sh) == BOIL_OK);
	REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph_sh) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = floor_sh;
	bd.material_id = mat;
	bd.motion_type = BOIL_MOTION_STATIC;
	bd.position = make_pos(0.0, -0.5, 0.0);
	BoilHandle floor_b{};
	REQUIRE(boil_body_create(w, &bd, &floor_b) == BOIL_OK);

	// Group 1: vehicle with active drive input
	bd = boil_body_desc_default();
	bd.shape = box_sh;
	bd.material_id = mat;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 800.0f;
	bd.position = make_pos(0.0, 0.9, 0.0);
	BoilHandle chassis{};
	REQUIRE(boil_body_create(w, &bd, &chassis) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, chassis, false) == BOIL_OK);

	BoilWheelDesc wheels[4]{};
	const BoilVec3f attach[4] = {
		{-0.8f, -0.1f, 1.1f}, {0.8f, -0.1f, 1.1f},
		{-0.8f, -0.1f, -1.1f}, {0.8f, -0.1f, -1.1f}};
	for (int i = 0; i < 4; ++i) {
		wheels[i] = boil_wheel_desc_default();
		wheels[i].local_attach = attach[i];
		wheels[i].max_steer_rad = (i < 2) ? 0.5f : 0.0f;
	}
	BoilHandle veh{};
	REQUIRE(boil_vehicle_create(w, 0u, chassis, wheels, 4u, 2000.0f, &veh) == BOIL_OK);
	REQUIRE(boil_vehicle_set_input(w, veh, BoilVehicleInput{0.75f, 0.0f, 0.2f, 0.0f}) == BOIL_OK);

	// Group 2: motorized SixDof joint
	bd = boil_body_desc_default();
	bd.shape = sph_sh;
	bd.motion_type = BOIL_MOTION_STATIC;
	bd.position = make_pos(10.0, 5.0, 0.0);
	BoilHandle j_anchor{};
	REQUIRE(boil_body_create(w, &bd, &j_anchor) == BOIL_OK);
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 12.0f;
	bd.inertia_diag = BoilVec3f{2.0f, 2.0f, 2.0f};
	bd.position = make_pos(10.0, 4.9, 0.0);
	BoilHandle j_hub{};
	REQUIRE(boil_body_create(w, &bd, &j_hub) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, j_hub, false) == BOIL_OK);

	BoilJointDesc jd = boil_joint_desc_default();
	jd.kind = 7u;
	jd.body_a = j_anchor;
	jd.body_b = j_hub;
	jd.dof_locked_mask = 0x25u;
	BoilHandle joint{};
	REQUIRE(boil_joint_create(w, &jd, &joint) == BOIL_OK);
	REQUIRE(boil_joint_set_dof_motor(w, joint, 1u, 2u, 0.0f, 400.0f, 180.0f, 20.0f) == BOIL_OK);
	REQUIRE(boil_joint_set_dof_motor(w, joint, 3u, 1u, 10.0f, 200.0f, 0.0f, 0.0f) == BOIL_OK);

	// Group 3: body with thermal ablation enabled
	bd = boil_body_desc_default();
	bd.shape = sph_sh;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 100.0f;
	bd.linear_damping = 0.0f;
	bd.position = make_pos(-15.0, 100.0, 0.0);
	bd.linear_velocity = BoilVec3d{3500.0, 0.0, 0.0};
	BoilHandle abl_b{};
	REQUIRE(boil_body_create(w, &bd, &abl_b) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, abl_b, false) == BOIL_OK);
	REQUIRE(boil_body_set_thermal_ablation(
		w, abl_b, true, 0.5f, 1.2f, 320.0f, 1.0e7f, 900.0f, 0.85f, 10.0f) == BOIL_OK);

	// Group 4: breakable cloth
	BoilHandle cloth{};
	REQUIRE(boil_soft_create_cloth(w, make_pos(-6.0, 4.0, 0.0), 4u, 4u, 0.5f, 2.0f, true, false, &cloth) == BOIL_OK);
	REQUIRE(boil_soft_set_tear_strain(w, cloth, 0.35f) == BOIL_OK);
	uint32_t edge_idx_len = 0u;
	REQUIRE(boil_soft_get_edges(w, cloth, nullptr, 0u, &edge_idx_len) == BOIL_OK);
	const uint32_t cloth_edge_count = edge_idx_len / 2u;

	// Group 5: planetary atmosphere + water volume
	constexpr double kR = 6.371e6;
	BoilAtmosphereDesc ad{};
	ad.spherical = true;
	ad.planet_center = make_pos(0.0, -kR, 0.0);
	ad.planet_radius = kR;
	ad.sea_level_density = 1.225;
	ad.scale_height = 8500.0;
	ad.vacuum_cutoff_altitude = 120000.0;
	ad.ambient_wind = BoilVec3f{3.0f, 0.0f, -1.0f};
	REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);
	REQUIRE(boil_atmosphere_set_gas_and_gusts(w, 101325.0, 287.05, 288.15, 1.4, 2.5f, 0.3f, 8u, 0.2f) == BOIL_OK);
	REQUIRE(boil_atmosphere_update_planetary(
		w, make_pos(0.0, -kR, 0.0), kR, 1.225, 8500.0, 120000.0,
		BoilVec3d{120.0, 0.0, -30.0}, BoilVec3d{0.0, 7.2921e-5, 0.0}) == BOIL_OK);

	BoilHandle water{};
	REQUIRE(boil_water_create(w, make_pos(25.0, 0.0, 0.0), 1.0f, 8u, 4u, 8u, 1.0f, 1025.0f, false, &water) == BOIL_OK);
	REQUIRE(boil_water_set_auto_added_mass(w, water, true) == BOIL_OK);

	// Step to populate dof_telemetry and export BCK1 v5 checkpoint
	constexpr double kDt = 1.0 / 60.0;
	for (int i = 0; i < 4; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);

	BoilJointDofMotorTelemetry dof_ck{};
	REQUIRE(boil_joint_get_dof_motor_telemetry(w, joint, &dof_ck) == BOIL_OK);
	REQUIRE(dof_ck.solved);
	CHECK(dof_ck.impulse_sq_over_dt[3] > 0.0f);

	const BoilWorldPos air_probe = make_pos(0.0, 50.0, 0.0);
	BoilAirSampleEx air_ck{};
	REQUIRE(boil_air_sample_ex(w, air_probe, &air_ck) == BOIL_OK);

	uint32_t ck_size = 0u;
	REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_size) == BOIL_OK);
	std::vector<uint8_t> ck(ck_size);
	REQUIRE(boil_world_export_checkpoint(w, ck.data(), ck_size, &ck_size) == BOIL_OK);

	// Record post-checkpoint 10-step reference trajectory & hash
	for (int i = 0; i < 10; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
	const uint64_t hash_ref = boil_world_state_hash(w);
	BoilWorldPose chassis_ref{}, abl_ref{};
	REQUIRE(boil_body_get_pose(w, chassis, &chassis_ref) == BOIL_OK);
	REQUIRE(boil_body_get_pose(w, abl_b, &abl_ref) == BOIL_OK);
	uint32_t cv_cnt = 0u;
	REQUIRE(boil_soft_get_vertices(w, cloth, nullptr, 0u, &cv_cnt) == BOIL_OK);
	std::vector<BoilVec3f> cloth_ref(cv_cnt);
	REQUIRE(boil_soft_get_vertices(w, cloth, cloth_ref.data(), cv_cnt, &cv_cnt) == BOIL_OK);

	// Mutate ALL 5 groups
	REQUIRE(boil_vehicle_set_input(w, veh, BoilVehicleInput{-0.8f, 1.0f, -0.9f, 1.0f}) == BOIL_OK);
	for (int i = 0; i < 5; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
	REQUIRE(boil_body_set_thermal_ablation(
		w, abl_b, false, 0.1f, 0.1f, 5000.0f, 1.0e8f, 1200.0f, 0.2f, 50.0f) == BOIL_OK);
	REQUIRE(boil_soft_set_tear_strain(w, cloth, 0.0f) == BOIL_OK);
	REQUIRE(boil_atmosphere_set_gas_and_gusts(w, 610.0, 188.9, 210.0, 1.29, 9.0f, 1.2f, 4u, 0.8f) == BOIL_OK);
	REQUIRE(boil_atmosphere_update_planetary(
		w, make_pos(0.0, -kR, 0.0), kR, 0.02, 11100.0, 90000.0,
		BoilVec3d{-400.0, 10.0, 50.0}, BoilVec3d{0.0, -2.0e-4, 0.0}) == BOIL_OK);
	REQUIRE(boil_water_set_auto_added_mass(w, water, false) == BOIL_OK);
	REQUIRE(boil_material_set_rolling_spin(w, mat, 0.9f, 0.7f) == BOIL_OK);

	BoilAirSampleEx air_mut{};
	REQUIRE(boil_air_sample_ex(w, air_probe, &air_mut) == BOIL_OK);
	CHECK(air_mut.density != air_ck.density);
	CHECK(air_mut.wind_velocity.x != air_ck.wind_velocity.x);

	// Import checkpoint -> immediate exact restoration of dof_telemetry & air sample
	REQUIRE(boil_world_import_checkpoint(w, ck.data(), ck_size) == BOIL_OK);
	BoilJointDofMotorTelemetry dof_restored{};
	REQUIRE(boil_joint_get_dof_motor_telemetry(w, joint, &dof_restored) == BOIL_OK);
	CHECK(dof_restored.solved == dof_ck.solved);
	for (uint32_t k = 0u; k < 6u; ++k) {
		CHECK(dof_restored.impulse[k] == dof_ck.impulse[k]);
		CHECK(dof_restored.work_joules[k] == dof_ck.work_joules[k]);
		CHECK(dof_restored.positive_work_joules[k] == dof_ck.positive_work_joules[k]);
		CHECK(dof_restored.impulse_sq_over_dt[k] == dof_ck.impulse_sq_over_dt[k]);
	}
	BoilAirSampleEx air_restored{};
	REQUIRE(boil_air_sample_ex(w, air_probe, &air_restored) == BOIL_OK);
	CHECK(air_restored.density == air_ck.density);
	CHECK(air_restored.pressure == air_ck.pressure);
	CHECK(air_restored.temperature_k == air_ck.temperature_k);
	CHECK(air_restored.speed_of_sound == air_ck.speed_of_sound);
	CHECK(air_restored.wind_velocity.x == air_ck.wind_velocity.x);
	CHECK(air_restored.wind_velocity.y == air_ck.wind_velocity.y);
	CHECK(air_restored.wind_velocity.z == air_ck.wind_velocity.z);

	// Stepping 10 steps reproduces bit-exact hash & trajectories across all domains
	for (int i = 0; i < 10; ++i) REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
	CHECK(boil_world_state_hash(w) == hash_ref);
	BoilWorldPose chassis_got{}, abl_got{};
	REQUIRE(boil_body_get_pose(w, chassis, &chassis_got) == BOIL_OK);
	REQUIRE(boil_body_get_pose(w, abl_b, &abl_got) == BOIL_OK);
	CHECK(chassis_got.position.local_x == chassis_ref.position.local_x);
	CHECK(chassis_got.position.local_y == chassis_ref.position.local_y);
	CHECK(chassis_got.position.local_z == chassis_ref.position.local_z);
	CHECK(abl_got.position.local_x == abl_ref.position.local_x);
	std::vector<BoilVec3f> cloth_got(cv_cnt);
	REQUIRE(boil_soft_get_vertices(w, cloth, cloth_got.data(), cv_cnt, &cv_cnt) == BOIL_OK);
	for (uint32_t v = 0u; v < cv_cnt; ++v) {
		CHECK(cloth_got[v].x == cloth_ref[v].x);
		CHECK(cloth_got[v].y == cloth_ref[v].y);
		CHECK(cloth_got[v].z == cloth_ref[v].z);
	}

	// Strip trailing AUX2 block (legacy v5 checkpoint without AUX2): must succeed and zero stale dof_telemetry
	uint32_t body_count = 0u, con_count = 0u, soft_count = 0u, water_count = 0u;
	std::memcpy(&body_count, ck.data() + 28u, sizeof(uint32_t));
	std::memcpy(&con_count, ck.data() + 32u, sizeof(uint32_t));
	std::memcpy(&soft_count, ck.data() + 36u, sizeof(uint32_t));
	std::memcpy(&water_count, ck.data() + 52u, sizeof(uint32_t));
	REQUIRE(con_count == 1u);
	REQUIRE(soft_count == 1u);
	REQUIRE(water_count == 1u);
	const uint32_t mat_count = mat + 1u;
	const size_t aux2_bytes =
		4u + (4u + 25u) + (4u + 257u) + (4u + static_cast<size_t>(body_count) * 29u) +
		(4u + 5u + static_cast<size_t>(cloth_edge_count) * 4u) +
		(1u + 234u) + (4u + static_cast<size_t>(water_count)) +
		(4u + static_cast<size_t>(mat_count) * 8u);
	const size_t aux3_bytes = 11u * 4u + 8u; // empty AUX3 fixed header (52 bytes)
	REQUIRE(ck.size() > 64u + aux2_bytes + aux3_bytes);
	uint32_t aux3_magic = 0u;
	std::memcpy(&aux3_magic, ck.data() + (ck.size() - aux3_bytes), sizeof(uint32_t));
	REQUIRE(aux3_magic == 0x41555833u); // "AUX3"
	uint32_t magic = 0u;
	std::memcpy(&magic, ck.data() + (ck.size() - aux3_bytes - aux2_bytes), sizeof(uint32_t));
	REQUIRE(magic == 0x41555832u); // "AUX2"

	std::vector<uint8_t> legacy_ck(ck.begin(), ck.end() - static_cast<std::ptrdiff_t>(aux2_bytes + aux3_bytes));
	const uint64_t new_payload_bytes = legacy_ck.size() - 64u;
	const uint32_t payload_lo = static_cast<uint32_t>(new_payload_bytes & 0xFFFFFFFFull);
	const uint32_t payload_hi = static_cast<uint32_t>((new_payload_bytes >> 32u) & 0xFFFFu);
	std::memcpy(legacy_ck.data() + 8u, &payload_lo, sizeof(uint32_t));
	std::memcpy(legacy_ck.data() + 60u, &payload_hi, sizeof(uint32_t));
	const uint64_t new_csum = boil::core::xxh3_64(std::span<const uint8_t>(legacy_ck.data() + 64u, new_payload_bytes));
	std::memcpy(legacy_ck.data() + 12u, &new_csum, sizeof(uint64_t));

	BoilJointDofMotorTelemetry dof_post{};
	REQUIRE(boil_joint_get_dof_motor_telemetry(w, joint, &dof_post) == BOIL_OK);
	REQUIRE(dof_post.solved);
	CHECK(dof_post.impulse_sq_over_dt[3] > 0.0f);

	REQUIRE(boil_world_import_checkpoint(w, legacy_ck.data(), static_cast<uint32_t>(legacy_ck.size())) == BOIL_OK);
	BoilJointDofMotorTelemetry dof_legacy{};
	REQUIRE(boil_joint_get_dof_motor_telemetry(w, joint, &dof_legacy) == BOIL_OK);
	CHECK_FALSE(dof_legacy.solved);
	for (uint32_t k = 0u; k < 6u; ++k) {
		CHECK(dof_legacy.impulse[k] == 0.0f);
		CHECK(dof_legacy.work_joules[k] == 0.0f);
		CHECK(dof_legacy.positive_work_joules[k] == 0.0f);
		CHECK(dof_legacy.impulse_sq_over_dt[k] == 0.0f);
	}
	(void)id_q;
	(void)zero_d;
	boil_world_destroy(w);
}

TEST_CASE("PR18_CoRotatingPlanetaryAtmosphereAndNonDestructiveUpdate") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
	const BoilHandle invalid_h{0xFFFFFFFFu, 0u};
	const BoilQuatd id_q{0.0, 0.0, 0.0, 1.0};
	const BoilVec3d zero_d{0.0, 0.0, 0.0};

	// Before atmosphere exists, update/bind return invalid state
	CHECK(boil_atmosphere_update_planetary(
		w, make_pos(0.0, 0.0, 0.0), 6.371e6, 1.225, 8500.0, 120000.0, zero_d, zero_d) != BOIL_OK);
	CHECK(boil_atmosphere_bind_frame(w, invalid_h) != BOIL_OK);

	constexpr double kR = 6.371e6;
	constexpr double kOmegaY = 7.2921e-5;
	constexpr double kEqX = kR + 1000.0;
	const BoilWorldPos eq_wake = make_pos(kEqX, 0.0, 0.0);
	const BoilWorldPos eq_cruise = make_pos(kEqX, 100.0, 0.0);

	BoilAtmosphereDesc ad{};
	ad.spherical = true;
	ad.planet_center = make_pos(0.0, 0.0, 0.0);
	ad.planet_radius = kR;
	ad.sea_level_density = 1.225;
	ad.scale_height = 8500.0;
	ad.vacuum_cutoff_altitude = 120000.0;
	ad.enable_3d_wake_grid = true;
	ad.wake_origin = make_pos(kEqX - 8.0, -8.0, -8.0);
	ad.wake_cell_size = 1.0f;
	ad.wake_dim = 16u;
	REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);

	BoilHandle sph{};
	REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = sph;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 500.0f;
	bd.linear_damping = 0.0f;
	bd.angular_damping = 0.0f;
	bd.position = eq_cruise;
	const double v_corot_z = -kOmegaY * kEqX; // (~ -464.6526 m/s)
	const BoilVec3d v_corot{1000.0, 0.0, v_corot_z};
	bd.linear_velocity = v_corot;
	BoilHandle cruiser{};
	REQUIRE(boil_body_create(w, &bd, &cruiser) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, cruiser, false) == BOIL_OK);

	// Winged aircraft with aero surface and airspeed relative to co-rotating air
	bd.position = make_pos(kEqX, 200.0, 0.0);
	bd.linear_velocity = BoilVec3d{1080.0, 0.0, v_corot_z};
	BoilHandle glider{};
	REQUIRE(boil_body_create(w, &bd, &glider) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, glider, false) == BOIL_OK);
	BoilAeroSurfaceExDesc surf = boil_aero_surface_ex_desc_default();
	surf.body = glider;
	surf.area = 10.0f;
	surf.alpha0_rad = -0.08f; // nonzero lift at zero geometric AoA
	surf.local_normal = BoilVec3f{0.0f, 1.0f, 0.0f};
	surf.local_chord = BoilVec3f{1.0f, 0.0f, 0.0f};
	uint32_t surf_idx = 0u;
	REQUIRE(boil_aero_add_surface_ex(w, &surf, &surf_idx) == BOIL_OK);

	// Inject wake impulse at equator
	REQUIRE(boil_air_inject_wake_impulse(w, eq_wake, BoilVec3f{0.0f, 15.0f, 0.0f}, 4.0f) == BOIL_OK);
	BoilAirSampleEx pre_wake{};
	REQUIRE(boil_air_sample_ex(w, eq_wake, &pre_wake) == BOIL_OK);
	REQUIRE(pre_wake.wind_velocity.y > 1.0f);

	// Non-destructive update adding planet translation + Earth sidereal spin
	REQUIRE(boil_atmosphere_update_planetary(
		w, make_pos(0.0, 0.0, 0.0), kR, 1.225, 8500.0, 120000.0,
		BoilVec3d{1000.0, 0.0, 0.0}, BoilVec3d{0.0, kOmegaY, 0.0}) == BOIL_OK);

	BoilAirSampleEx post_update{};
	REQUIRE(boil_air_sample_ex(w, eq_wake, &post_update) == BOIL_OK);
	CHECK(post_update.wind_velocity.x == doctest::Approx(1000.0f).epsilon(1e-3));
	CHECK(post_update.wind_velocity.z == doctest::Approx(static_cast<float>(v_corot_z)).epsilon(1e-3));
	CHECK(post_update.wind_velocity.y > 1.0f); // 3D wake grid impulse preserved!

	// Step: cruiser matching exact co-rotating wind sees zero phantom headwind; glider aero surface preserved!
	REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	BoilVec3d c_lv{}, c_av{};
	REQUIRE(boil_body_get_velocity(w, cruiser, &c_lv, &c_av) == BOIL_OK);
	const double dv = std::sqrt(
		(c_lv.x - v_corot.x) * (c_lv.x - v_corot.x) +
		(c_lv.y - v_corot.y) * (c_lv.y - v_corot.y) +
		(c_lv.z - v_corot.z) * (c_lv.z - v_corot.z));
	CHECK(dv < 0.05);

	BoilAeroSurfaceDiag diag{};
	REQUIRE(boil_aero_get_surface_diag(w, surf_idx, &diag) == BOIL_OK);
	CHECK(diag.valid);
	const double lift_mag = std::sqrt(
		diag.lift_world.x * diag.lift_world.x +
		diag.lift_world.y * diag.lift_world.y +
		diag.lift_world.z * diag.lift_world.z);
	CHECK(lift_mag > 100.0);

	// Bind moving + rotating ReferenceFrame; verify immediate tracking + post-step tracking + checkpoint persistence
	BoilHandle pframe{};
	const BoilVec3d f_vel{250.0, -50.0, 100.0};
	const BoilVec3d f_omega{0.0, 0.01, 0.0};
	REQUIRE(boil_frame_create(w, invalid_h, make_pos(0.0, 0.0, 0.0), f_vel, zero_d, id_q, f_omega, zero_d, &pframe) == BOIL_OK);
	REQUIRE(boil_atmosphere_bind_frame(w, pframe) == BOIL_OK);

	const BoilWorldPos f_probe = make_pos(kEqX, 100.0, 0.0);
	BoilAirSampleEx af_imm{};
	REQUIRE(boil_air_sample_ex(w, f_probe, &af_imm) == BOIL_OK);
	CHECK(af_imm.wind_velocity.x == doctest::Approx(250.0f).epsilon(1e-2));
	CHECK(af_imm.wind_velocity.y == doctest::Approx(-50.0f).epsilon(1e-2));
	CHECK(af_imm.wind_velocity.z == doctest::Approx(static_cast<float>(100.0 - 0.01 * kEqX)).epsilon(1e-2));

	REQUIRE(boil_world_step(w, 1.0, 1u) == BOIL_OK);
	BoilFrameWorldState fws{};
	REQUIRE(boil_frame_get_world_state(w, pframe, &fws) == BOIL_OK);
	const BoilWorldPos f_probe_step = make_pos(fws.origin.local_x + kEqX, fws.origin.local_y + 100.0, fws.origin.local_z);
	BoilAirSampleEx af_step{};
	REQUIRE(boil_air_sample_ex(w, f_probe_step, &af_step) == BOIL_OK);
	CHECK(af_step.wind_velocity.x == doctest::Approx(static_cast<float>(f_vel.x)).epsilon(1e-2));
	CHECK(af_step.wind_velocity.y == doctest::Approx(static_cast<float>(f_vel.y)).epsilon(1e-2));
	CHECK(af_step.wind_velocity.z == doctest::Approx(static_cast<float>(f_vel.z - 0.01 * kEqX)).epsilon(1e-2));

	// Checkpoint round-trip preserves bound frame
	uint32_t ck_sz = 0u;
	REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_sz) == BOIL_OK);
	std::vector<uint8_t> ck(ck_sz);
	REQUIRE(boil_world_export_checkpoint(w, ck.data(), ck_sz, &ck_sz) == BOIL_OK);
	REQUIRE(boil_atmosphere_bind_frame(w, invalid_h) == BOIL_OK);
	REQUIRE(boil_atmosphere_update_planetary(
		w, make_pos(0.0, 0.0, 0.0), kR, 1.225, 8500.0, 120000.0, zero_d, zero_d) == BOIL_OK);
	REQUIRE(boil_world_import_checkpoint(w, ck.data(), ck_sz) == BOIL_OK);
	REQUIRE(boil_world_step(w, 1.0, 1u) == BOIL_OK);
	REQUIRE(boil_frame_get_world_state(w, pframe, &fws) == BOIL_OK);
	const BoilWorldPos f_probe_ck = make_pos(fws.origin.local_x + kEqX, fws.origin.local_y + 100.0, fws.origin.local_z);
	BoilAirSampleEx af_ck{};
	REQUIRE(boil_air_sample_ex(w, f_probe_ck, &af_ck) == BOIL_OK);
	CHECK(af_ck.wind_velocity.x == doctest::Approx(static_cast<float>(f_vel.x)).epsilon(1e-2));
	CHECK(af_ck.wind_velocity.y == doctest::Approx(static_cast<float>(f_vel.y)).epsilon(1e-2));
	CHECK(af_ck.wind_velocity.z == doctest::Approx(static_cast<float>(f_vel.z - 0.01 * kEqX)).epsilon(1e-2));

	boil_world_destroy(w);
}

TEST_CASE("PR18_SoftBodyRigidTransformAndSetVertices") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});

	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box) == BOIL_OK);
	const BoilWorldPos old_pivot = make_pos(10.0, 20.0, 30.0);
	const BoilVec3d old_vel{5.0, -2.0, 3.0};
	const BoilQuatd id_q{0.0, 0.0, 0.0, 1.0};

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = box;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 500.0f;
	bd.linear_damping = 0.0f;
	bd.angular_damping = 0.0f;
	bd.position = old_pivot;
	bd.rotation = id_q;
	bd.linear_velocity = old_vel;
	BoilHandle craft{};
	REQUIRE(boil_body_create(w, &bd, &craft) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, craft, false) == BOIL_OK);

	// Custom 4-vertex soft mesh pinned to spacecraft; tear edge (2, 3)
	const BoilVec3f verts[4] = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {2.0f, 0.0f, 0.0f}, {3.0f, 0.0f, 0.0f}};
	const float inv_m[4] = {1.0f, 1.0f, 1.0f, 1.0f};
	const uint32_t edges[6] = {0u, 1u, 1u, 2u, 2u, 3u};
	const float comp[3] = {0.0f, 0.0f, 0.0f};
	const uint32_t tris[3] = {0u, 1u, 2u};
	BoilHandle sb{};
	REQUIRE(boil_soft_create_mesh(w, old_pivot, verts, inv_m, 4u, edges, comp, 3u, tris, 1u, &sb) == BOIL_OK);
	REQUIRE(boil_soft_set_params(w, sb, 1.0e-4f, 0.0f, 0.0f, 0.0f, 0u, 0u) == BOIL_OK);
	REQUIRE(boil_soft_pin_vertex(w, sb, 0u, craft, BoilVec3f{0.0f, 0.0f, 0.0f}, 0.0f) == BOIL_OK);
	REQUIRE(boil_soft_set_tear_strain(w, sb, 0.2f) == BOIL_OK);

	const BoilVec3f tear_vels[4] = {
		{static_cast<float>(old_vel.x), static_cast<float>(old_vel.y), static_cast<float>(old_vel.z)},
		{static_cast<float>(old_vel.x), static_cast<float>(old_vel.y), static_cast<float>(old_vel.z)},
		{static_cast<float>(old_vel.x), static_cast<float>(old_vel.y), static_cast<float>(old_vel.z)},
		{static_cast<float>(old_vel.x) + 120.0f, static_cast<float>(old_vel.y), static_cast<float>(old_vel.z)}};
	REQUIRE(boil_soft_set_velocities(w, sb, tear_vels, 4u) == BOIL_OK);
	for (int i = 0; i < 4; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	const uint32_t torn_before = boil_soft_get_torn_edge_count(w, sb);
	REQUIRE(torn_before >= 1u);

	// Capture exact pre-transform pose & velocities (sync craft velocity to pivot)
	BoilWorldPose cur_craft_pose{};
	BoilVec3d cur_lv{}, cur_av{};
	REQUIRE(boil_body_get_pose(w, craft, &cur_craft_pose) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, craft, &cur_lv, &cur_av) == BOIL_OK);
	const BoilWorldPos pivot0 = cur_craft_pose.position;
	const BoilVec3d vel0 = cur_lv;

	// Verify exact rigid transform math with non-zero turn_quat (90 deg yaw) + velocity delta + non-zero spin_delta
	const double s45 = std::sqrt(0.5);
	const BoilQuatd yaw90{0.0, s45, 0.0, s45};
	const BoilWorldPos new_pivot = make_pos(
		pivot0.local_x + 1.0e8, pivot0.local_y, pivot0.local_z);
	const BoilVec3d new_vel{vel0.x + 500.0, vel0.y + 200.0, vel0.z - 100.0};
	const BoilVec3d spin_delta{0.0, 2.0, 0.0};

	BoilWorldPos orig_pre{};
	REQUIRE(boil_soft_get_origin(w, sb, &orig_pre) == BOIL_OK);
	BoilVec3f v_pre[4]{}, vel_pre[4]{};
	uint32_t cnt = 0u;
	REQUIRE(boil_soft_get_vertices(w, sb, v_pre, 4u, &cnt) == BOIL_OK);
	REQUIRE(cnt == 4u);
	REQUIRE(boil_soft_get_velocities(w, sb, vel_pre, 4u, &cnt) == BOIL_OK);
	REQUIRE(cnt == 4u);

	REQUIRE(boil_soft_transform(w, sb, pivot0, new_pivot, yaw90, vel0, new_vel, spin_delta) == BOIL_OK);
	CHECK(boil_soft_get_torn_edge_count(w, sb) == torn_before);

	BoilWorldPos orig_post{};
	REQUIRE(boil_soft_get_origin(w, sb, &orig_post) == BOIL_OK);
	BoilVec3f v_post[4]{}, vel_post[4]{};
	REQUIRE(boil_soft_get_vertices(w, sb, v_post, 4u, &cnt) == BOIL_OK);
	REQUIRE(boil_soft_get_velocities(w, sb, vel_post, 4u, &cnt) == BOIL_OK);

	auto world_pos_d = [](BoilWorldPos p) -> BoilVec3d {
		return BoilVec3d{
			static_cast<double>(p.cell_x) * 4096.0 + p.local_x,
			static_cast<double>(p.cell_y) * 4096.0 + p.local_y,
			static_cast<double>(p.cell_z) * 4096.0 + p.local_z};
	};
	auto rot_y90 = [](BoilVec3d v) -> BoilVec3d { return BoilVec3d{v.z, v.y, -v.x}; };
	const BoilVec3d p0_d = world_pos_d(pivot0);
	const BoilVec3d p1_d = world_pos_d(new_pivot);
	const BoilVec3d o0_d = world_pos_d(orig_pre);
	const BoilVec3d o1_d = world_pos_d(orig_post);

	for (uint32_t i = 0u; i < 4u; ++i) {
		const BoilVec3d old_wp{o0_d.x + v_pre[i].x, o0_d.y + v_pre[i].y, o0_d.z + v_pre[i].z};
		const BoilVec3d rel_r = rot_y90(BoilVec3d{old_wp.x - p0_d.x, old_wp.y - p0_d.y, old_wp.z - p0_d.z});
		const BoilVec3d exp_wp{p1_d.x + rel_r.x, p1_d.y + rel_r.y, p1_d.z + rel_r.z};
		const BoilVec3d got_wp{o1_d.x + v_post[i].x, o1_d.y + v_post[i].y, o1_d.z + v_post[i].z};
		CHECK(std::abs(got_wp.x - exp_wp.x) < 1.0e-3);
		CHECK(std::abs(got_wp.y - exp_wp.y) < 1.0e-3);
		CHECK(std::abs(got_wp.z - exp_wp.z) < 1.0e-3);

		const BoilVec3d dv_rot = rot_y90(BoilVec3d{vel_pre[i].x - vel0.x, vel_pre[i].y - vel0.y, vel_pre[i].z - vel0.z});
		const BoilVec3d wxr{
			spin_delta.y * rel_r.z - spin_delta.z * rel_r.y,
			spin_delta.z * rel_r.x - spin_delta.x * rel_r.z,
			spin_delta.x * rel_r.y - spin_delta.y * rel_r.x};
		const BoilVec3d exp_v{new_vel.x + dv_rot.x + wxr.x, new_vel.y + dv_rot.y + wxr.y, new_vel.z + dv_rot.z + wxr.z};
		CHECK(std::abs(vel_post[i].x - exp_v.x) < 1.0e-3);
		CHECK(std::abs(vel_post[i].y - exp_v.y) < 1.0e-3);
		CHECK(std::abs(vel_post[i].z - exp_v.z) < 1.0e-3);
	}

	// Teleport craft to match transformed state (unstretched + uniform velocity) -> zero pin-reaction force spike
	const BoilVec3f calm_v[4] = {
		{static_cast<float>(new_vel.x), static_cast<float>(new_vel.y), static_cast<float>(new_vel.z)},
		{static_cast<float>(new_vel.x), static_cast<float>(new_vel.y), static_cast<float>(new_vel.z)},
		{static_cast<float>(new_vel.x), static_cast<float>(new_vel.y), static_cast<float>(new_vel.z)},
		{static_cast<float>(new_vel.x), static_cast<float>(new_vel.y), static_cast<float>(new_vel.z)}};
	REQUIRE(boil_soft_set_vertices(w, sb, new_pivot, verts, 4u) == BOIL_OK);
	REQUIRE(boil_soft_set_velocities(w, sb, calm_v, 4u) == BOIL_OK);
	const BoilWorldPos warp_pos = make_pos(new_pivot.local_x + 1.0e8, new_pivot.local_y, new_pivot.local_z);
	const BoilVec3d warp_vel{new_vel.x + 500.0, new_vel.y + 200.0, new_vel.z - 100.0};
	REQUIRE(boil_body_set_pose(w, craft, BoilWorldPose{warp_pos, id_q}, true) == BOIL_OK);
	REQUIRE(boil_body_set_velocity(w, craft, warp_vel, BoilVec3d{0.0, 0.0, 0.0}, true) == BOIL_OK);
	REQUIRE(boil_soft_transform(
		w, sb, new_pivot, warp_pos, yaw90, new_vel, warp_vel, BoilVec3d{0.0, 0.0, 0.0}) == BOIL_OK);
	REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);

	BoilSoftPinReaction rx{};
	REQUIRE(boil_soft_get_pin_reaction(w, sb, craft, &rx) == BOIL_OK);
	const double f_mag = std::sqrt(rx.force_n.x * rx.force_n.x + rx.force_n.y * rx.force_n.y + rx.force_n.z * rx.force_n.z);
	CHECK(rx.active_pin_count == 1u);
	CHECK(f_mag < 5.0);

	// Test boil_soft_set_vertices preserving handle, torn edges, and pins
	const BoilWorldPos reloc = make_pos(5.0e7, -1.0e4, 2.0e5);
	const BoilVec3f new_local[4] = {{0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 2.0f, 0.0f}, {0.0f, 3.0f, 0.0f}};
	CHECK(boil_soft_set_vertices(w, sb, reloc, nullptr, 4u) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_soft_set_vertices(w, sb, reloc, new_local, 0u) == BOIL_ERR_INVALID_ARGUMENT);
	CHECK(boil_soft_set_vertices(w, sb, reloc, new_local, 3u) == BOIL_ERR_INVALID_ARGUMENT);
	REQUIRE(boil_soft_set_vertices(w, sb, reloc, new_local, 4u) == BOIL_OK);
	CHECK(boil_soft_get_torn_edge_count(w, sb) == torn_before);

	BoilWorldPos reloc_got{};
	REQUIRE(boil_soft_get_origin(w, sb, &reloc_got) == BOIL_OK);
	const BoilVec3d reloc_exp_d = world_pos_d(reloc);
	const BoilVec3d reloc_got_d = world_pos_d(reloc_got);
	CHECK(std::abs(reloc_got_d.x - reloc_exp_d.x) < 1.0e-6);
	CHECK(std::abs(reloc_got_d.y - reloc_exp_d.y) < 1.0e-6);
	CHECK(std::abs(reloc_got_d.z - reloc_exp_d.z) < 1.0e-6);

	REQUIRE(boil_soft_get_vertices(w, sb, v_post, 4u, &cnt) == BOIL_OK);
	REQUIRE(cnt == 4u);
	for (uint32_t i = 0u; i < 4u; ++i) {
		CHECK(v_post[i].x == new_local[i].x);
		CHECK(v_post[i].y == new_local[i].y);
		CHECK(v_post[i].z == new_local[i].z);
	}
	REQUIRE(boil_soft_get_pin_reaction(w, sb, craft, &rx) == BOIL_OK);
	CHECK(rx.active_pin_count == 1u);

	boil_world_destroy(w);
}

TEST_CASE("PR19_MultiSubstepBreakableJointNoFalseSnapOnUnloadedSubstep") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -10.0, 0.0});

	BoilHandle sph{}, plat_sh{}, anchor{}, ball{}, lifter{};
	REQUIRE(boil_shape_create_sphere(w, 0.25f, &sph) == BOIL_OK);
	REQUIRE(boil_shape_create_box(w, BoilVec3f{2.0f, 0.2f, 2.0f}, 0.01f, &plat_sh) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = sph;
	bd.motion_type = BOIL_MOTION_STATIC;
	bd.position = make_pos(0.0, 2.0, 0.0);
	REQUIRE(boil_body_create(w, &bd, &anchor) == BOIL_OK);

	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 10.0f; // weight = 100 N < break_force (150 N)
	bd.linear_damping = 0.0f;
	bd.angular_damping = 0.0f;
	bd.position = make_pos(0.0, 1.0, 0.0); // exactly at 1.0 m rope max_limit
	REQUIRE(boil_body_create(w, &bd, &ball) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, ball, false) == BOIL_OK);

	// Rising kinematic platform strikes the hanging ball mid-step, unloading the unilateral rope on later substeps.
	bd.shape = plat_sh;
	bd.motion_type = BOIL_MOTION_KINEMATIC;
	bd.mass = 0.0f;
	bd.position = make_pos(0.0, 0.45, 0.0); // top at 0.65; ball bottom at 0.75 -> gap 0.10 m
	bd.linear_velocity = BoilVec3d{0.0, 2.0, 0.0};
	REQUIRE(boil_body_create(w, &bd, &lifter) == BOIL_OK);

	BoilJointDesc jd = boil_joint_desc_default();
	jd.kind = static_cast<uint8_t>(boil::JointKind::Distance);
	jd.body_a = anchor;
	jd.body_b = ball;
	jd.has_limits = true;
	jd.min_limit = 0.0f;
	jd.max_limit = 1.0f;
	jd.break_force = 150.0f; // 1.5x static weight; 2 substeps summed = 200*dt_sub > 150*dt_sub!
	BoilHandle rope{};
	REQUIRE(boil_joint_create(w, &jd, &rope) == BOIL_OK);
	REQUIRE(boil_joint_set_fatigue_yield(w, rope, 120.0f, 1.0f, 0.0f) == BOIL_OK);

	// Step across the contact transition with 4 substeps: rope loads on early substeps (~100 N) then goes slack (0 N).
	for (int i = 0; i < 10; ++i) {
		REQUIRE(boil_world_step(w, 1.0 / 60.0, 4u) == BOIL_OK);
		BoilJointReactionEx rx{};
		REQUIRE(boil_joint_get_reaction_ex(w, rope, &rx) == BOIL_OK);
		CHECK_FALSE(rx.broken);
		CHECK(rx.overload_fraction == doctest::Approx(0.0f).epsilon(1.0e-5f));
	}

	boil_world_destroy(w);
}

TEST_CASE("PR19_DestroyFrameAndBodyImmediateCheckpointRoundTrip") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});

	const BoilHandle invalid_h{UINT32_MAX, 0u};
	const BoilVec3d zero_d{0.0, 0.0, 0.0};
	const BoilQuatd id_q{0.0, 0.0, 0.0, 1.0};
	BoilHandle frame{};
	REQUIRE(boil_frame_create(w, invalid_h, make_pos(0.0, 0.0, 0.0), zero_d, zero_d, id_q, zero_d, zero_d, &frame) == BOIL_OK);
	REQUIRE(boil_atmosphere_set_planetary(w, make_pos(0.0, 0.0, 0.0), 6.371e6, 1.225, 8500.0, 120000.0) == BOIL_OK);
	REQUIRE(boil_atmosphere_bind_frame(w, frame) == BOIL_OK);

	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{2.0f, 0.5f, 2.0f}, 0.01f, &box) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = box;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 100.0f;
	bd.position = make_pos(0.0, 0.0, 0.0);
	BoilHandle b_pin{}, b_char{};
	REQUIRE(boil_body_create(w, &bd, &b_pin) == BOIL_OK);
	bd.position = make_pos(10.0, 0.0, 0.0);
	REQUIRE(boil_body_create(w, &bd, &b_char) == BOIL_OK);

	// Soft body pinned to b_pin
	const BoilVec3f verts[2] = {{0.0f, 0.0f, 0.0f}, {0.0f, -1.0f, 0.0f}};
	const float inv_m[2] = {1.0f, 1.0f};
	const uint32_t edges[2] = {0u, 1u};
	BoilHandle sb{};
	REQUIRE(boil_soft_create_mesh(w, make_pos(0.0, 0.0, 0.0), verts, inv_m, 2u, edges, nullptr, 1u, nullptr, 0u, &sb) == BOIL_OK);
	REQUIRE(boil_soft_pin_vertex(w, sb, 0u, b_pin, BoilVec3f{0.0f, 0.0f, 0.0f}, 0.0f) == BOIL_OK);

	// Character attached to b_char
	BoilCharacterDesc cd = boil_character_desc_default();
	cd.position = make_pos(10.0, 1.5, 0.0);
	BoilHandle ch{};
	REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);
	REQUIRE(boil_character_set_frame(w, ch, b_char, false, true) == BOIL_OK);

	// Destroy frame, pinned body, and character ref body WITHOUT stepping, then immediately checkpoint round-trip.
	REQUIRE(boil_frame_destroy(w, frame) == BOIL_OK);
	REQUIRE(boil_body_destroy(w, b_pin));
	REQUIRE(boil_body_destroy(w, b_char));

	BoilCharacterFrameDesc cf{};
	REQUIRE(boil_character_get_frame(w, ch, &cf) == BOIL_OK);
	CHECK_FALSE(cf.attached);
	BoilSoftPinReaction prx{};
	REQUIRE(boil_soft_get_pin_reaction(w, sb, invalid_h, &prx) == BOIL_OK);
	CHECK(prx.active_pin_count == 0u);

	uint32_t ck_sz = 0u;
	REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_sz) == BOIL_OK);
	REQUIRE(ck_sz > 0u);
	std::vector<uint8_t> ck(ck_sz);
	REQUIRE(boil_world_export_checkpoint(w, ck.data(), ck_sz, &ck_sz) == BOIL_OK);
	REQUIRE(boil_world_import_checkpoint(w, ck.data(), ck_sz) == BOIL_OK);
	REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);

	boil_world_destroy(w);
}

TEST_CASE("PR19_EjectAndCaptureBodyMassSyncBroadphase") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});

	BoilHandle sph{}, body{};
	REQUIRE(boil_shape_create_sphere(w, 0.5f, &sph) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = sph;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 100.0f;
	bd.inertia_diag = BoilVec3f{20000.0f, 20000.0f, 20000.0f}; // physically admissible for 50 kg at r=10 m (m*r^2 = 5000 < I)
	bd.position = make_pos(0.0, 0.0, 0.0);
	REQUIRE(boil_body_create(w, &bd, &body) == BOIL_OK);

	// Eject 50 kg at local_offset (+10, 0, 0) -> remaining 50 kg CoM shifts to (-10, 0, 0).
	REQUIRE(boil_body_eject_mass(w, body, 50.0, BoilVec3d{10.0, 0.0, 0.0}, BoilVec3d{0.0, 0.0, 0.0}) == BOIL_OK);

	// Pre-step raycast & overlap at (-10, 0, 0) must immediately find body in SpaceBroadphase!
	BoilRayHit rh{};
	REQUIRE(boil_query_ray(w, make_pos(-10.0, 5.0, 0.0), BoilVec3d{0.0, -1.0, 0.0}, 10.0, &rh) == BOIL_OK);
	CHECK(rh.hit);
	CHECK(rh.body.index == body.index);
	BoilHandle ov[4]{};
	CHECK(boil_query_overlap_sphere(w, make_pos(-10.0, 0.0, 0.0), 0.75, ov, 4u) == 1u);
	REQUIRE(boil_query_ray(w, make_pos(0.0, 5.0, 0.0), BoilVec3d{0.0, -1.0, 0.0}, 10.0, &rh) == BOIL_OK);
	CHECK_FALSE(rh.hit);

	// Capture 50 kg at local_offset (+20, 0, 0) relative to (-10, 0, 0) -> new 100 kg CoM shifts back to (0, 0, 0).
	REQUIRE(boil_body_capture_mass(w, body, 50.0, BoilVec3d{20.0, 0.0, 0.0}, BoilVec3d{0.0, 0.0, 0.0}) == BOIL_OK);

	REQUIRE(boil_query_ray(w, make_pos(0.0, 5.0, 0.0), BoilVec3d{0.0, -1.0, 0.0}, 10.0, &rh) == BOIL_OK);
	CHECK(rh.hit);
	CHECK(rh.body.index == body.index);
	REQUIRE(boil_query_ray(w, make_pos(-10.0, 5.0, 0.0), BoilVec3d{0.0, -1.0, 0.0}, 10.0, &rh) == BOIL_OK);
	CHECK_FALSE(rh.hit);

	boil_world_destroy(w);
}

TEST_CASE("PR20_WorldAnchoredJointRebindPreservesWorldAnchor") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -9.81, 0.0});

	BoilHandle sph{}, body_a{}, body_b{};
	REQUIRE(boil_shape_create_sphere(w, 0.3f, &sph) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = sph;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 5.0f;
	bd.linear_damping = 0.2f;
	bd.position = make_pos(0.0, 2.0, 0.0);
	REQUIRE(boil_body_create(w, &bd, &body_a) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, body_a, false) == BOIL_OK);
	bd.position = make_pos(1.5, 2.0, 0.0); // deflected 1.5 m away from anchor at (0, 2, 0)
	REQUIRE(boil_body_create(w, &bd, &body_b) == BOIL_OK);
	REQUIRE(boil_body_set_can_sleep(w, body_b, false) == BOIL_OK);

	const BoilHandle invalid_h{UINT32_MAX, 0u};
	BoilJointDesc jd = boil_joint_desc_default();
	jd.kind = static_cast<uint8_t>(boil::JointKind::SixDof);
	jd.body_a = invalid_h;
	jd.body_b = body_a;
	jd.has_world_anchor = true;
	jd.world_anchor = make_pos(0.0, 2.0, 0.0);
	jd.dof_locked_mask = 0x38u; // lock rotations; drive translations via spring motor to world_anchor (0, 2, 0)
	BoilHandle joint{};
	REQUIRE(boil_joint_create(w, &jd, &joint) == BOIL_OK);
	for (uint32_t d = 0u; d < 3u; ++d) {
		REQUIRE(boil_joint_set_dof_motor(w, joint, d, 2u, 0.0f, 400.0f, 800.0f, 40.0f) == BOIL_OK);
	}

	// Rebind world-anchored joint to deflected body_b via both rebind and rebind_ex: must preserve world_anchor (0, 2, 0)!
	const BoilVec3f z3{0.0f, 0.0f, 0.0f}, ax{1.0f, 0.0f, 0.0f}, ny{0.0f, 1.0f, 0.0f};
	const BoilQuatf rot90{0.0f, 0.70710678f, 0.0f, 0.70710678f};
	REQUIRE(boil_joint_rebind_ex(w, joint, invalid_h, z3, ax, ny, body_b, z3, ax, ny, rot90, true) == BOIL_OK);
	for (int i = 0; i < 60; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 2u) == BOIL_OK);
	BoilWorldPose pb{};
	REQUIRE(boil_body_get_pose(w, body_b, &pb) == BOIL_OK);
	// If world_anchor was preserved at (0, 2, 0), body_b is pulled back near x == 0 (not stuck at x == 1.5)!
	CHECK(std::abs(pb.position.local_x) < 0.25);

	// Also verify boil_joint_rebind preserves world_anchor (0, 2, 0) when rebinding back to a displaced body_a.
	REQUIRE(boil_body_set_pose(w, body_a, BoilWorldPose{make_pos(-1.5, 2.0, 0.0), BoilQuatd{0.0, 0.0, 0.0, 1.0}}, true) == BOIL_OK);
	REQUIRE(boil_joint_rebind(w, joint, invalid_h, z3, body_a, z3, true) == BOIL_OK);
	for (int i = 0; i < 60; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 2u) == BOIL_OK);
	BoilWorldPose pa{};
	REQUIRE(boil_body_get_pose(w, body_a, &pa) == BOIL_OK);
	CHECK(std::abs(pa.position.local_x) < 0.25);

	boil_world_destroy(w);
}

TEST_CASE("PR20_ShapeMassPropsSkipsDisabledChildAndOffsetComNoDoubleSteiner") {
	BoilWorld *w = make_cpu_world();
	BoilHandle box{}, comp{}, off{}, trans{}, outer_off{}, outer_trans{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.01f, &box) == BOIL_OK); // 1 m^3, I_com = m/6

	// 1. Disabled compound child must be excluded from boil_shape_compute_mass_props.
	const BoilCompoundChildDesc kids[2] = {
		{box, BoilVec3f{0.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
		{box, BoilVec3f{4.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
	};
	REQUIRE(boil_shape_create_compound(w, kids, 2u, &comp) == BOIL_OK);
	BoilShapeMassPropsReport mp_both{}, mp_one{};
	REQUIRE(boil_shape_compute_mass_props(w, comp, 10.0f, &mp_both) == BOIL_OK);
	CHECK(mp_both.mass == doctest::Approx(20.0f).epsilon(1e-4));
	CHECK(mp_both.center_of_mass.x == doctest::Approx(2.0f).epsilon(1e-4));

	REQUIRE(boil_shape_set_compound_child_enabled(w, comp, 1u, false) == BOIL_OK);
	REQUIRE(boil_shape_compute_mass_props(w, comp, 10.0f, &mp_one) == BOIL_OK);
	CHECK(mp_one.mass == doctest::Approx(10.0f).epsilon(1e-4));
	CHECK(mp_one.center_of_mass.x == doctest::Approx(0.0f).epsilon(1e-4));
	CHECK(mp_one.inertia_sym6[1] == doctest::Approx(10.0f / 6.0f).epsilon(1e-3));

	// 2. OffsetCom(box, +3x) must match Transformed(box, -3x) both standalone and nested inside a Compound (no double Steiner!).
	REQUIRE(boil_shape_create_offset_com(w, box, BoilVec3f{3.0f, 0.0f, 0.0f}, &off) == BOIL_OK);
	REQUIRE(boil_shape_create_transformed(w, box, BoilVec3f{-3.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, &trans) == BOIL_OK);
	BoilShapeMassPropsReport mp_off{}, mp_trans{};
	REQUIRE(boil_shape_compute_mass_props(w, off, 10.0f, &mp_off) == BOIL_OK);
	REQUIRE(boil_shape_compute_mass_props(w, trans, 10.0f, &mp_trans) == BOIL_OK);
	CHECK(mp_off.center_of_mass.x == doctest::Approx(-3.0f).epsilon(1e-4));
	CHECK(mp_off.center_of_mass.x == doctest::Approx(mp_trans.center_of_mass.x).epsilon(1e-4));
	for (int k = 0; k < 6; ++k) {
		CHECK(mp_off.inertia_sym6[k] == doctest::Approx(mp_trans.inertia_sym6[k]).epsilon(1e-3));
	}
	CHECK(mp_off.inertia_sym6[1] == doctest::Approx(10.0f / 6.0f).epsilon(1e-3)); // inertia about CoM, NOT origin!

	const BoilCompoundChildDesc n_off[2] = {
		{off, BoilVec3f{0.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
		{box, BoilVec3f{3.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
	};
	const BoilCompoundChildDesc n_tr[2] = {
		{trans, BoilVec3f{0.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
		{box, BoilVec3f{3.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
	};
	REQUIRE(boil_shape_create_compound(w, n_off, 2u, &outer_off) == BOIL_OK);
	REQUIRE(boil_shape_create_compound(w, n_tr, 2u, &outer_trans) == BOIL_OK);
	BoilShapeMassPropsReport mp_oo{}, mp_ot{};
	REQUIRE(boil_shape_compute_mass_props(w, outer_off, 10.0f, &mp_oo) == BOIL_OK);
	REQUIRE(boil_shape_compute_mass_props(w, outer_trans, 10.0f, &mp_ot) == BOIL_OK);
	// Exact analytic I_yy for two 10 kg unit cubes at x = -3 and x = +3: 2 * (10/6 + 10*9) = 183.3333 kg*m^2
	CHECK(mp_oo.inertia_sym6[1] == doctest::Approx(2.0f * (10.0f / 6.0f + 90.0f)).epsilon(1e-2));
	CHECK(mp_oo.inertia_sym6[1] == doctest::Approx(mp_ot.inertia_sym6[1]).epsilon(1e-3));

	// 3. Wrapping an off-center Compound(CoM=+3x) in OffsetCom(+3x) aligns body origin to CoM -> zero spurious Steiner on body!
	const BoilCompoundChildDesc off_pair[2] = {
		{box, BoilVec3f{2.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
		{box, BoilVec3f{4.0f, 0.0f, 0.0f}, BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f}, BoilVec3f{1.0f, 1.0f, 1.0f}},
	};
	BoilHandle off_comp{}, aligned_off{}, aligned_body{};
	REQUIRE(boil_shape_create_compound(w, off_pair, 2u, &off_comp) == BOIL_OK);
	REQUIRE(boil_shape_create_offset_com(w, off_comp, BoilVec3f{3.0f, 0.0f, 0.0f}, &aligned_off) == BOIL_OK);
	BoilMaterialDesc mat{};
	mat.friction_static = 0.5f;
	mat.friction_kinetic = 0.4f;
	mat.restitution = 0.1f;
	mat.density = 10.0f;
	uint32_t mid = 0u;
	REQUIRE(boil_material_register(w, &mat, &mid) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = aligned_off;
	bd.material_id = mid;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 0.0f;
	REQUIRE(boil_body_create(w, &bd, &aligned_body) == BOIL_OK);
	BoilBodyMassPropsReport bmp{};
	REQUIRE(boil_body_get_mass_props(w, aligned_body, &bmp) == BOIL_OK);
	// Two 10 kg unit cubes at -1 and +1 about aligned CoM: I_yy = 2 * (10/6 + 10*1) = 23.3333 kg*m^2 (NOT +20*9 = 203.33!)
	CHECK(bmp.mass == doctest::Approx(20.0).epsilon(1e-4));
	CHECK(bmp.world_inertia_sym6[1] == doctest::Approx(2.0 * (10.0 / 6.0 + 10.0)).epsilon(1e-2));

	boil_world_destroy(w);
}

TEST_CASE("PR20_Aux2CheckpointSyncsAirWakeGridProjectionAndJacobi") {
	BoilWorld *w = make_cpu_world();
	BoilAtmosphereDesc ad{};
	ad.spherical = false;
	ad.sea_level_y = 0.0;
	ad.sea_level_density = 1.225;
	ad.scale_height = 8500.0;
	ad.vacuum_cutoff_altitude = 120000.0;
	ad.enable_3d_wake_grid = true;
	ad.wake_origin = make_pos(-4.0, -4.0, -4.0);
	ad.wake_cell_size = 1.0f;
	ad.wake_dim = 8u;
	REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);
	REQUIRE(boil_air_configure_physics(w, 0u, 0.0065, 11000.0, 9.81, true, false, false, false) == BOIL_OK);

	// Inject a divergent point impulse and export checkpoint BEFORE stepping.
	REQUIRE(boil_air_inject_wake_impulse(w, make_pos(0.0, 0.0, 0.0), BoilVec3f{20.0f, 0.0f, 0.0f}, 2.0f) == BOIL_OK);
	uint32_t ck_sz = 0u;
	REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_sz) == BOIL_OK);
	std::vector<uint8_t> ck(ck_sz);
	REQUIRE(boil_world_export_checkpoint(w, ck.data(), ck_sz, &ck_sz) == BOIL_OK);

	// Reference run with projection ON: step 3 frames and sample wake at offset point.
	for (int i = 0; i < 3; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	BoilAirSampleEx exp_s{};
	REQUIRE(boil_air_sample_ex(w, make_pos(1.0, 0.5, 0.0), &exp_s) == BOIL_OK);

	// Disable wake pressure projection after export!
	REQUIRE(boil_air_configure_physics(w, 0u, 0.0065, 11000.0, 9.81, false, false, false, false) == BOIL_OK);
	REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);

	// Import checkpoint: AUX2 must synchronize AirWakeGrid::m_desc (projection ON) without wiping WAK1!
	REQUIRE(boil_world_import_checkpoint(w, ck.data(), ck_sz) == BOIL_OK);
	for (int i = 0; i < 3; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	BoilAirSampleEx got_s{};
	REQUIRE(boil_air_sample_ex(w, make_pos(1.0, 0.5, 0.0), &got_s) == BOIL_OK);
	CHECK(got_s.wind_velocity.x == doctest::Approx(exp_s.wind_velocity.x).epsilon(1e-5));
	CHECK(got_s.wind_velocity.y == doctest::Approx(exp_s.wind_velocity.y).epsilon(1e-5));
	CHECK(got_s.wind_velocity.z == doctest::Approx(exp_s.wind_velocity.z).epsilon(1e-5));

	boil_world_destroy(w);
}

TEST_CASE("PR21_RotatingPlanetWindWakeUsesRelativeAirspeed") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});

	// Spherical rotating/orbiting planet: center=(0,-6371000,0), R=6371000, v_planet=(500,0,0), omega=(0,0,0.0001).
	// At surface point (0, 10, 0), r=(0, 6371010, 0), omega x r = (-637.101, 0, 0) -> v_corot = (-137.101, 0, 0).
	BoilAtmosphereDesc ad{};
	ad.spherical = true;
	ad.planet_center = make_pos(0.0, -6371000.0, 0.0);
	ad.planet_radius = 6371000.0;
	ad.sea_level_density = 1.225;
	ad.scale_height = 8500.0;
	ad.vacuum_cutoff_altitude = 120000.0;
	ad.ambient_wind = BoilVec3f{0.0f, 0.0f, 0.0f};
	ad.enable_3d_wake_grid = false;
	REQUIRE(boil_atmosphere_set_ex(w, &ad) == BOIL_OK);
	REQUIRE(boil_atmosphere_update_planetary(
		w, ad.planet_center, ad.planet_radius, ad.sea_level_density, ad.scale_height, ad.vacuum_cutoff_altitude,
		BoilVec3d{500.0, 0.0, 0.0}, BoilVec3d{0.0, 0.0, 0.0001}) == BOIL_OK);

	BoilAirSampleEx s0{};
	REQUIRE(boil_air_sample_ex(w, make_pos(0.0, 10.0, 0.0), &s0) == BOIL_OK);
	REQUIRE(s0.density > 1.0f);
	const BoilVec3d v_corot{s0.wind_velocity.x, s0.wind_velocity.y, s0.wind_velocity.z};
	REQUIRE(std::abs(v_corot.x) > 100.0);

	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{1.0f, 1.0f, 1.0f}, 0.02f, &box) == BOIL_OK);

	// Body A: sleeping body co-moving with planet atmosphere (v_rel = 0), with aero surface attached -> MUST STAY ASLEEP!
	BoilBodyDesc bda = boil_body_desc_default();
	bda.shape = box;
	bda.motion_type = BOIL_MOTION_DYNAMIC;
	bda.mass = 50.0f;
	bda.position = make_pos(0.0, 10.0, 0.0);
	bda.linear_velocity = v_corot;
	bda.start_active = false;
	BoilHandle body_comoving{};
	REQUIRE(boil_body_create(w, &bda, &body_comoving) == BOIL_OK);
	REQUIRE(boil_aero_add_surface(w, body_comoving, BoilVec3f{0.0f, 0.0f, 0.0f}, BoilVec3f{0.0f, 1.0f, 0.0f}, BoilVec3f{1.0f, 0.0f, 0.0f}, 4.0f, 5.5f, 0.28f, 0.02f, 6.0f) == BOIL_OK);

	// Body B: sleeping body stationary in world space (v = 0 -> |v_rel| > 100 m/s), zero ambient wind & zero wake grid -> MUST WAKE!
	BoilBodyDesc bdb = boil_body_desc_default();
	bdb.shape = box;
	bdb.motion_type = BOIL_MOTION_DYNAMIC;
	bdb.mass = 50.0f;
	bdb.position = make_pos(0.0, 10.0, 20.0);
	bdb.linear_velocity = BoilVec3d{0.0, 0.0, 0.0};
	bdb.start_active = false;
	BoilHandle body_stationary{};
	REQUIRE(boil_body_create(w, &bdb, &body_stationary) == BOIL_OK);

	REQUIRE(!boil_body_is_active(w, body_comoving));
	REQUIRE(!boil_body_is_active(w, body_stationary));

	REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	CHECK(!boil_body_is_active(w, body_comoving));
	CHECK(boil_body_is_active(w, body_stationary));

	boil_world_destroy(w);
}

TEST_CASE("PR21_CharacterFrameTransferAndMovingGroundPreserveWorldVelocity") {
	// Subtest A: Transfer unseated character from ship A to docked ship B (both at vx=1000 m/s) without manual detach.
	{
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		BoilHandle deck_box{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{20.0f, 0.5f, 20.0f}, 0.02f, &deck_box) == BOIL_OK);

		BoilBodyDesc sda = boil_body_desc_default();
		sda.shape = deck_box;
		sda.motion_type = BOIL_MOTION_KINEMATIC;
		sda.position = make_pos(0.0, 0.0, 0.0);
		sda.linear_velocity = BoilVec3d{1000.0, 0.0, 0.0};
		BoilHandle ship_a{}, ship_b{};
		REQUIRE(boil_body_create(w, &sda, &ship_a) == BOIL_OK);
		sda.position = make_pos(40.0, 0.0, 0.0);
		REQUIRE(boil_body_create(w, &sda, &ship_b) == BOIL_OK);

		BoilCharacterDesc cd = boil_character_desc_default();
		cd.position = make_pos(0.0, 2.0, 0.0);
		cd.radius = 0.35f;
		cd.half_height = 0.5f;
		cd.up = BoilVec3f{0.0f, 1.0f, 0.0f};
		cd.apply_gravity = false;
		BoilHandle ch{};
		REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);
		BoilCharacterFrameDesc fdesc{};
		fdesc.ref_body = ship_a;
		fdesc.local_pos = BoilVec3f{0.0f, 2.0f, 0.0f};
		fdesc.local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f};
		fdesc.local_vel = BoilVec3f{2.0f, 0.0f, 0.0f};
		fdesc.attached = true;
		fdesc.seated = false;
		fdesc.zero_g = true;
		REQUIRE(boil_character_set_frame_ex(w, ch, &fdesc, false) == BOIL_OK);

		// Direct transfer to ship B with preserve_world_pose = true: world_vel=1002 -> local_vel on ship B must stay +2, NOT -998!
		REQUIRE(boil_character_set_frame(w, ch, ship_b, false, true) == BOIL_OK);
		BoilCharacterStateEx st_a{};
		REQUIRE(boil_character_get_state_ex(w, ch, &st_a) == BOIL_OK);
		CHECK(st_a.velocity.x == doctest::Approx(2.0).epsilon(1e-3));
		CHECK(std::abs(st_a.velocity.y) < 1e-3);
		boil_world_destroy(w);
	}

	// Subtest B: Unattached character standing OnGround on a moving platform (vx=50 m/s, ground-relative vel=0).
	{
		BoilWorld *w = make_cpu_world(); // default gravity (0, -9.81, 0)
		BoilHandle deck_box{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{20.0f, 0.5f, 20.0f}, 0.02f, &deck_box) == BOIL_OK);
		BoilBodyDesc pdesc = boil_body_desc_default();
		pdesc.shape = deck_box;
		pdesc.motion_type = BOIL_MOTION_KINEMATIC;
		pdesc.position = make_pos(0.0, -10.0, 0.0);
		pdesc.linear_velocity = BoilVec3d{50.0, 0.0, 0.0};
		BoilHandle plat{};
		REQUIRE(boil_body_create(w, &pdesc, &plat) == BOIL_OK);

		BoilCharacterDesc cd2 = boil_character_desc_default();
		cd2.position = make_pos(0.0, -8.5, 0.0);
		cd2.radius = 0.35f;
		cd2.half_height = 0.5f;
		cd2.up = BoilVec3f{0.0f, 1.0f, 0.0f};
		cd2.apply_gravity = true;
		BoilHandle ch2{};
		REQUIRE(boil_character_create(w, &cd2, &ch2) == BOIL_OK);
		for (int i = 0; i < 15; ++i) {
			REQUIRE(boil_character_set_velocity(w, ch2, BoilVec3d{0.0, -1.0, 0.0}, false) == BOIL_OK);
			REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		}
		BoilCharacterStateEx st_pre{};
		REQUIRE(boil_character_get_state_ex(w, ch2, &st_pre) == BOIL_OK);
		REQUIRE(st_pre.ground_state == 0u); // GroundState::OnGround
		REQUIRE(st_pre.ground_velocity.x == doctest::Approx(50.0).epsilon(0.5));

		// Attach to moving platform with preserve_world_pose = true: relative velocity must be ~0, NOT -50!
		REQUIRE(boil_character_set_frame(w, ch2, plat, false, true) == BOIL_OK);
		BoilCharacterStateEx st_post{};
		REQUIRE(boil_character_get_state_ex(w, ch2, &st_post) == BOIL_OK);
		CHECK(std::abs(st_post.velocity.x) < 1.0);
		CHECK(std::abs(st_post.ground_velocity.x) < 1e-6);
		boil_world_destroy(w);
	}
}

TEST_CASE("PR21_FreeFloatingConstrainedCraftNeverSleepsUnderWeakGravityOrMicroThrust") {
	// Weak Phobos-like gravity (-0.005 m/s^2): v after 0.5 s is 0.0025 m/s << sleep_linear_threshold (0.03 m/s).
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -0.005, 0.0});
	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.02f, &box) == BOIL_OK);

	// Two-body dynamic spacecraft linked by a hinge joint in free space (zero contacts, non_dyn_count = 0).
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = box;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 500.0f;
	bd.linear_damping = 0.0f;
	bd.angular_damping = 0.0f;
	bd.position = make_pos(0.0, 100.0, 0.0);
	BoilHandle hull{}, panel{};
	REQUIRE(boil_body_create(w, &bd, &hull) == BOIL_OK);
	bd.position = make_pos(2.0, 100.0, 0.0);
	REQUIRE(boil_body_create(w, &bd, &panel) == BOIL_OK);

	BoilJointDesc jd = boil_joint_desc_default();
	jd.kind = 3u; // JointKind::Hinge
	jd.body_a = hull;
	jd.body_b = panel;
	jd.local_pos_a = BoilVec3f{1.0f, 0.0f, 0.0f};
	jd.local_pos_b = BoilVec3f{-1.0f, 0.0f, 0.0f};
	jd.local_axis_a = BoilVec3f{0.0f, 0.0f, 1.0f};
	jd.local_axis_b = BoilVec3f{0.0f, 0.0f, 1.0f};
	BoilHandle hinge{};
	REQUIRE(boil_joint_create(w, &jd, &hinge) == BOIL_OK);

	// Step 120 steps (2.0 s = 4x time_before_sleep) with 0.08 N micro-thrust along +X on hull (total mass = 1000 kg).
	constexpr double kDt = 1.0 / 60.0;
	for (int i = 0; i < 120; ++i) {
		REQUIRE(boil_body_apply_force(w, hull, BoilVec3d{0.08, 0.0, 0.0}) == BOIL_OK);
		REQUIRE(boil_world_step(w, kDt, 1u) == BOIL_OK);
	}
	CHECK(boil_body_is_active(w, hull));
	CHECK(boil_body_is_active(w, panel));
	BoilVec3d vh{}, vp{};
	REQUIRE(boil_body_get_velocity(w, hull, &vh, nullptr) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, panel, &vp, nullptr) == BOIL_OK);
	const double avg_vy = 0.5 * (vh.y + vp.y);
	const double avg_vx = 0.5 * (vh.x + vp.x);
	CHECK(avg_vy == doctest::Approx(-0.005 * 2.0).epsilon(1e-2));
	CHECK(avg_vx == doctest::Approx((0.08 / 1000.0) * 2.0).epsilon(1e-2));

	boil_world_destroy(w);
}

TEST_CASE("PR21_PassiveSpringJointDoesNotLeakIntoDofMotorTelemetry") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.02f, &box) == BOIL_OK);

	BoilBodyDesc sb = boil_body_desc_default();
	sb.shape = box;
	sb.motion_type = BOIL_MOTION_STATIC;
	sb.position = make_pos(0.0, 0.0, 0.0);
	BoilHandle base{};
	REQUIRE(boil_body_create(w, &sb, &base) == BOIL_OK);

	// 1. Slider with passive spring (motor OFF), initially displaced +1 m so spring pulls it back.
	BoilBodyDesc db = boil_body_desc_default();
	db.shape = box;
	db.motion_type = BOIL_MOTION_DYNAMIC;
	db.mass = 10.0f;
	db.position = make_pos(1.0, 0.0, 0.0);
	BoilHandle slider_body{};
	REQUIRE(boil_body_create(w, &db, &slider_body) == BOIL_OK);

	BoilJointDesc sjd = boil_joint_desc_default();
	sjd.kind = 4u; // JointKind::Slider
	sjd.body_a = base;
	sjd.body_b = slider_body;
	sjd.local_axis_a = BoilVec3f{1.0f, 0.0f, 0.0f};
	sjd.local_axis_b = BoilVec3f{1.0f, 0.0f, 0.0f};
	sjd.has_limits = true;
	sjd.min_limit = -2.0f;
	sjd.max_limit = 2.0f;
	sjd.motor_mode = 0u; // Off
	sjd.frequency_hz = 3.0f;
	sjd.damping_ratio = 0.2f;
	BoilHandle slider_j{};
	REQUIRE(boil_joint_create(w, &sjd, &slider_j) == BOIL_OK);

	// 2. Hinge with passive spring (motor OFF), given initial angular velocity so spring actively resists.
	db.position = make_pos(0.0, 5.0, 0.0);
	db.angular_velocity = BoilVec3d{0.0, 0.0, 4.0};
	BoilHandle hinge_body{};
	REQUIRE(boil_body_create(w, &db, &hinge_body) == BOIL_OK);

	BoilJointDesc hjd = boil_joint_desc_default();
	hjd.kind = 3u; // JointKind::Hinge
	hjd.body_a = base;
	hjd.body_b = hinge_body;
	hjd.local_pos_a = BoilVec3f{0.0f, 5.0f, 0.0f};
	hjd.local_pos_b = BoilVec3f{0.0f, 0.0f, 0.0f};
	hjd.local_axis_a = BoilVec3f{0.0f, 0.0f, 1.0f};
	hjd.local_axis_b = BoilVec3f{0.0f, 0.0f, 1.0f};
	hjd.has_limits = true;
	hjd.min_limit = -1.5f;
	hjd.max_limit = 1.5f;
	hjd.motor_mode = 0u; // Off
	hjd.frequency_hz = 3.0f;
	hjd.damping_ratio = 0.2f;
	BoilHandle hinge_j{};
	REQUIRE(boil_joint_create(w, &hjd, &hinge_j) == BOIL_OK);

	for (int i = 0; i < 10; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);

	// Confirm both springs actually acted on the bodies.
	BoilWorldPose sp{};
	REQUIRE(boil_body_get_pose(w, slider_body, &sp) == BOIL_OK);
	CHECK(sp.position.local_x < 0.8);
	BoilVec3d hw{};
	REQUIRE(boil_body_get_velocity(w, hinge_body, nullptr, &hw) == BOIL_OK);
	CHECK(hw.z < 3.5);

	// Confirm passive springs NEVER leak into DOF motor telemetry!
	BoilJointDofMotorTelemetry st{}, ht{};
	REQUIRE(boil_joint_get_dof_motor_telemetry(w, slider_j, &st) == BOIL_OK);
	REQUIRE(boil_joint_get_dof_motor_telemetry(w, hinge_j, &ht) == BOIL_OK);
	CHECK(st.solved);
	CHECK(ht.solved);
	for (int k = 0; k < 6; ++k) {
		CHECK(st.impulse[k] == 0.0f);
		CHECK(st.work_joules[k] == 0.0f);
		CHECK(st.positive_work_joules[k] == 0.0f);
		CHECK(st.impulse_sq_over_dt[k] == 0.0f);
		CHECK(ht.impulse[k] == 0.0f);
		CHECK(ht.work_joules[k] == 0.0f);
		CHECK(ht.positive_work_joules[k] == 0.0f);
		CHECK(ht.impulse_sq_over_dt[k] == 0.0f);
	}

	boil_world_destroy(w);
}

TEST_CASE("PR21_InterstellarEjectMassPacketGalileanCancellationFree") {
	BoilWorld *w = make_cpu_world();
	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{2.0f, 2.0f, 2.0f}, 0.02f, &box) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = box;
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 1000.0f;
	bd.inertia_diag = BoilVec3f{4000.0f, 4000.0f, 4000.0f};
	bd.position = make_pos(0.0, 0.0, 0.0);
	bd.linear_velocity = BoilVec3d{0.0, 0.0, 0.0};
	BoilHandle b_rest{}, b_fast{};
	REQUIRE(boil_body_create(w, &bd, &b_rest) == BOIL_OK);

	const BoilVec3d v_fast{1.0e7, -5.0e6, 2.5e6};
	bd.position = make_pos(0.0, 100.0, 0.0);
	bd.linear_velocity = v_fast;
	REQUIRE(boil_body_create(w, &bd, &b_fast) == BOIL_OK);

	const double dm = 1.0e-5; // 10 mg micro-pulse
	const BoilVec3d offset{0.0, 1.0, 0.0};
	const BoilVec3d u_rel{-3000.0, 0.0, 0.0};
	REQUIRE(boil_body_eject_mass(w, b_rest, dm, offset, u_rel) == BOIL_OK);
	REQUIRE(boil_body_eject_mass(w, b_fast, dm, offset, BoilVec3d{v_fast.x + u_rel.x, v_fast.y + u_rel.y, v_fast.z + u_rel.z}) == BOIL_OK);

	BoilVec3d vr{}, vf{}, wr{}, wf{};
	REQUIRE(boil_body_get_velocity(w, b_rest, &vr, &wr) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, b_fast, &vf, &wf) == BOIL_OK);

	const double dv_rest = vr.x;
	const double dv_fast = vf.x - v_fast.x;
	CHECK(dv_rest == doctest::Approx(3000.0 * dm / (1000.0 - dm)).epsilon(1e-12));
	CHECK(std::abs(dv_fast - dv_rest) < 1e-9);
	CHECK(std::abs(wr.z) > 1e-9);
	CHECK(std::abs(wf.z - wr.z) < 1e-12);
	CHECK(std::abs(wf.x - wr.x) < 1e-12);
	CHECK(std::abs(wf.y - wr.y) < 1e-12);

	boil_world_destroy(w);
}

TEST_CASE("PR22_RagdollReservedCollisionGroupNoUserOverlapAndCrossWorldDeterminism") {
	auto run_scene = []() -> std::pair<uint64_t, double> {
		BoilWorld *w = make_cpu_world();
		BoilHandle deck_box{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{20.0f, 0.5f, 20.0f}, 0.02f, &deck_box) == BOIL_OK);

		// Craft deck assigned user collision_group = 1u, subgroup = 0u (must NEVER collide with ragdoll's group space!).
		BoilBodyDesc deck_desc = boil_body_desc_default();
		deck_desc.shape = deck_box;
		deck_desc.motion_type = BOIL_MOTION_STATIC;
		deck_desc.position = make_pos(0.0, -0.5, 0.0);
		BoilHandle deck{};
		REQUIRE(boil_body_create(w, &deck_desc, &deck) == BOIL_OK);
		REQUIRE(boil_body_set_collision_group(w, deck, 1u, 0u) == BOIL_OK);

		// Spawn humanoid ragdoll right above deck (self_collide = false -> reserved group >= 0x8000'0000u).
		BoilWorldPose rp{};
		rp.position = make_pos(0.0, 1.2, 0.0);
		rp.rotation = BoilQuatd{0.0, 0.0, 0.0, 1.0};
		BoilHandle rag{};
		REQUIRE(boil_ragdoll_create_humanoid_16(w, rp, 0u, ~0ull, false, &rag) == BOIL_OK);

		for (int i = 0; i < 60; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);

		BoilHandle bones[16]{};
		uint32_t bone_cnt = 0u;
		REQUIRE(boil_ragdoll_get_bones(w, rag, bones, 16u, &bone_cnt) == BOIL_OK);
		REQUIRE(bone_cnt == 16u);
		BoilWorldPose pelvis{};
		REQUIRE(boil_body_get_pose(w, bones[0], &pelvis) == BOIL_OK);
		const uint64_t h = boil_world_state_hash(w);
		boil_world_destroy(w);
		return {h, pelvis.position.local_y};
	};

	const auto [hash_a, y_a] = run_scene();
	const auto [hash_b, y_b] = run_scene();
	// Ragdoll must collide with and rest ON the group-1 deck (not ghost through to y < -2 m!).
	CHECK(y_a > -0.2);
	CHECK(y_a < 1.5);
	// Cross-world determinism: second BoilWorld in the same process produces bit-exact hash & pose.
	CHECK(hash_a == hash_b);
	CHECK(y_a == y_b);
}

TEST_CASE("PR22_Aux3CheckpointRewindsEmHairColliderTerrainAblationAndThermalConfig") {
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, -9.81, 0.0});
	BoilHandle box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.02f, &box) == BOIL_OK);

	// 1. Charged EM body in uniform E-field.
	BoilBodyDesc bde = boil_body_desc_default();
	bde.shape = box;
	bde.motion_type = BOIL_MOTION_DYNAMIC;
	bde.mass = 2.0f;
	bde.position = make_pos(0.0, 20.0, 0.0);
	BoilHandle em_body{};
	REQUIRE(boil_body_create(w, &bde, &em_body) == BOIL_OK);
	BoilEmBodyDesc emd{};
	emd.body = em_body;
	emd.charge_c = 5.0;
	emd.magnetic_dipole_local = BoilVec3f{0.0f, 1.0f, 0.0f};
	emd.eddy_conductivity = 0.25;
	REQUIRE(boil_em_set_body(w, &emd) == BOIL_OK);
	uint32_t reg_id = 0u;
	REQUIRE(boil_em_add_field_region(
		w, make_pos(0.0, 0.0, 0.0), 0.0, BoilVec3d{10.0, 0.0, 0.0}, BoilVec3d{0.0, 0.5, 0.0}, true, &reg_id) == BOIL_OK);

	// 2. Hair grid with head sphere collider right beneath root strands.
	BoilHandle hair{};
	REQUIRE(boil_hair_create_grid(w, make_pos(10.0, 20.0, 0.0), 4u, 6u, 0.12f, 0.01f, &hair) == BOIL_OK);
	REQUIRE(boil_hair_set_head_collider(w, hair, BoilVec3f{0.0f, -0.35f, 0.0f}, 0.30f) == BOIL_OK);

	// 3. Deformable terrain with low crater threshold (100 J) and auto-ablation ON.
	BoilHandle terr{};
	REQUIRE(boil_terrain_create(w, make_pos(-8.0, 0.0, -8.0), 17u, 17u, BoilVec3f{1.0f, 1.0f, 1.0f}, nullptr, true, &terr) == BOIL_OK);
	REQUIRE(boil_terrain_set_crater_threshold(w, terr, 100.0f) == BOIL_OK);
	REQUIRE(boil_terrain_set_auto_ablation(w, terr, true, 500.0f, 0.2f) == BOIL_OK);

	// 4. Thermal body with solar sail + directional star.
	BoilBodyDesc bdt = boil_body_desc_default();
	bdt.shape = box;
	bdt.motion_type = BOIL_MOTION_DYNAMIC;
	bdt.mass = 10.0f;
	bdt.position = make_pos(-10.0, 20.0, 0.0);
	BoilHandle th_body{};
	REQUIRE(boil_body_create(w, &bdt, &th_body) == BOIL_OK);
	BoilThermalBodyDesc thd = boil_thermal_body_desc_default();
	thd.body = th_body;
	thd.heat_capacity_j_k = 100.0;
	thd.emissivity = 0.9;
	thd.absorptivity = 0.5;
	thd.reflectivity = 0.5;
	thd.radiative_area_m2 = 20.0;
	thd.sail_area_m2 = 5000.0;
	thd.sail_normal_local = BoilVec3f{1.0f, 0.0f, 0.0f};
	thd.temperature_k = 300.0;
	REQUIRE(boil_thermal_set_body(w, &thd) == BOIL_OK);
	uint32_t star_id = 0u;
	REQUIRE(boil_thermal_add_star(
		w, make_pos(-1000.0, 20.0, 0.0), 0.0, true, BoilVec3d{1.0, 0.0, 0.0}, 1.0e6, &star_id) == BOIL_OK);

	// Export checkpoint BEFORE stepping.
	uint32_t ck_sz = 0u;
	REQUIRE(boil_world_export_checkpoint(w, nullptr, 0u, &ck_sz) == BOIL_OK);
	std::vector<uint8_t> ck(ck_sz);
	REQUIRE(boil_world_export_checkpoint(w, ck.data(), ck_sz, &ck_sz) == BOIL_OK);

	// Reference run: 10 steps + crater test at 500 J (above 100 J threshold).
	for (int i = 0; i < 10; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	const uint64_t exp_hash = boil_world_state_hash(w);
	BoilVec3d exp_em_v{}, exp_th_v{};
	REQUIRE(boil_body_get_velocity(w, em_body, &exp_em_v, nullptr) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, th_body, &exp_th_v, nullptr) == BOIL_OK);
	REQUIRE(exp_em_v.x > 1.0);
	const double exp_temp = boil_thermal_get_temperature(w, th_body);
	REQUIRE(exp_temp > 301.0);
	BoilVec3f exp_hair[24]{};
	uint32_t exp_hcnt = 0u;
	REQUIRE(boil_hair_get_vertices(w, hair, exp_hair, 24u, &exp_hcnt) == BOIL_OK);
	REQUIRE(exp_hcnt == 24u);

	// Mutate ALL FOUR runtime subsystems to wildly different values before importing checkpoint!
	emd.charge_c = 0.0;
	emd.eddy_conductivity = 0.0;
	REQUIRE(boil_em_set_body(w, &emd) == BOIL_OK);
	REQUIRE(boil_hair_set_head_collider(w, hair, BoilVec3f{50.0f, 50.0f, 50.0f}, 0.01f) == BOIL_OK);
	REQUIRE(boil_terrain_set_crater_threshold(w, terr, 1.0e9f) == BOIL_OK);
	REQUIRE(boil_terrain_set_auto_ablation(w, terr, false, 1.0e9f, 0.0f) == BOIL_OK);
	thd.emissivity = 0.01;
	thd.absorptivity = 0.01;
	thd.reflectivity = 0.0;
	thd.sail_area_m2 = 0.0;
	REQUIRE(boil_thermal_set_body(w, &thd) == BOIL_OK);
	REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);

	// Restore checkpoint: AUX3 must rewind EM, hair head collider, terrain threshold/ablation, and thermal body/star!
	REQUIRE(boil_world_import_checkpoint(w, ck.data(), ck_sz) == BOIL_OK);
	for (int i = 0; i < 10; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);

	CHECK(boil_world_state_hash(w) == exp_hash);
	BoilVec3d got_em_v{}, got_th_v{};
	REQUIRE(boil_body_get_velocity(w, em_body, &got_em_v, nullptr) == BOIL_OK);
	REQUIRE(boil_body_get_velocity(w, th_body, &got_th_v, nullptr) == BOIL_OK);
	CHECK(got_em_v.x == doctest::Approx(exp_em_v.x).epsilon(1e-12));
	CHECK(got_th_v.x == doctest::Approx(exp_th_v.x).epsilon(1e-12));
	CHECK(boil_thermal_get_temperature(w, th_body) == doctest::Approx(exp_temp).epsilon(1e-12));

	BoilVec3f got_hair[24]{};
	uint32_t got_hcnt = 0u;
	REQUIRE(boil_hair_get_vertices(w, hair, got_hair, 24u, &got_hcnt) == BOIL_OK);
	REQUIRE(got_hcnt == 24u);
	for (uint32_t v = 0u; v < 24u; ++v) {
		CHECK(got_hair[v].x == doctest::Approx(exp_hair[v].x).epsilon(1e-6));
		CHECK(got_hair[v].y == doctest::Approx(exp_hair[v].y).epsilon(1e-6));
		CHECK(got_hair[v].z == doctest::Approx(exp_hair[v].z).epsilon(1e-6));
	}

	// Verify terrain crater threshold was rewound from 1e9 J back to 100 J!
	BoilCraterReport cr{};
	REQUIRE(boil_terrain_apply_crater(w, terr, make_pos(0.0, 0.0, 0.0), 500.0f, 1.5f, &cr) == BOIL_OK);
	CHECK(cr.deformed);

	boil_world_destroy(w);
}

TEST_CASE("PR22_FemSurfaceCachePerWorldLifecycleNoStaleReuse") {
	// Repeatedly create/step/destroy worlds with same-topology, different-aspect-ratio FEM solids.
	const BoilVec3f extents[2] = {BoilVec3f{1.0f, 1.0f, 1.0f}, BoilVec3f{4.0f, 0.25f, 1.0f}};
	for (int iter = 0; iter < 4; ++iter) {
		BoilWorld *w = make_cpu_world();
		BoilFemSolidDesc fd = boil_fem_solid_desc_default();
		fd.youngs_modulus_pa = 2.0e5f;
		fd.has_floor = true;
		fd.floor_y = -2.0f;
		BoilHandle fem{};
		const BoilVec3f he = extents[iter & 1];
		REQUIRE(boil_fem_create_box(w, make_pos(0.0, 0.0, 0.0), 2u, 2u, 2u, he, &fd, &fem) == BOIL_OK);

		BoilHandle box{};
		REQUIRE(boil_shape_create_box(w, BoilVec3f{0.4f, 0.4f, 0.4f}, 0.02f, &box) == BOIL_OK);
		BoilBodyDesc bd = boil_body_desc_default();
		bd.shape = box;
		bd.motion_type = BOIL_MOTION_DYNAMIC;
		bd.mass = 5.0f;
		bd.position = make_pos(0.0, static_cast<double>(he.y) + 0.5, 0.0);
		BoilHandle striker{};
		REQUIRE(boil_body_create(w, &bd, &striker) == BOIL_OK);

		for (int s = 0; s < 10; ++s) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
		BoilWorldPose sp{};
		REQUIRE(boil_body_get_pose(w, striker, &sp) == BOIL_OK);
		CHECK(std::isfinite(sp.position.local_y));
		CHECK(sp.position.local_y > -2.5);
		boil_world_destroy(w);
	}
}

TEST_CASE("PR23_FramedZeroGCharacterEquivalencePrincipleUnderWorldGravity") {
	BoilWorld *w = make_cpu_world(); // default Earth gravity (0, -9.81, 0)
	BoilHandle hull_box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{5.0f, 0.5f, 5.0f}, 0.02f, &hull_box) == BOIL_OK);

	// Free-falling spacecraft under -9.81 m/s^2 gravity.
	BoilBodyDesc sd = boil_body_desc_default();
	sd.shape = hull_box;
	sd.motion_type = BOIL_MOTION_DYNAMIC;
	sd.mass = 2000.0f;
	sd.linear_damping = 0.0f;
	sd.angular_damping = 0.0f;
	sd.position = make_pos(0.0, 1000.0, 0.0);
	BoilHandle ship{};
	REQUIRE(boil_body_create(w, &sd, &ship) == BOIL_OK);

	// Floating astronaut (zero_g = true) attached unseated inside the free-falling cabin at local y = +3.0 m.
	BoilCharacterDesc cd = boil_character_desc_default();
	cd.position = make_pos(0.0, 1003.0, 0.0);
	cd.radius = 0.35f;
	cd.half_height = 0.5f;
	cd.up = BoilVec3f{0.0f, 1.0f, 0.0f};
	cd.apply_gravity = true;
	BoilHandle ch{};
	REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);

	BoilCharacterFrameDesc fd{};
	fd.ref_body = ship;
	fd.local_pos = BoilVec3f{0.0f, 3.0f, 0.0f};
	fd.local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f};
	fd.local_vel = BoilVec3f{0.0f, 0.0f, 0.0f};
	fd.attached = true;
	fd.seated = false;
	fd.zero_g = true;
	REQUIRE(boil_character_set_frame_ex(w, ch, &fd, false) == BOIL_OK);

	// Step 60 frames (1.0 s): ship falls ~4.905 m, while astronaut must remain weightless at local y = +3.0 m (NO phantom +9.81 m/s^2 upward slam!).
	for (int i = 0; i < 60; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);

	BoilWorldPose sp{};
	REQUIRE(boil_body_get_pose(w, ship, &sp) == BOIL_OK);
	CHECK(sp.position.local_y < 996.0); // ship genuinely fell under gravity

	BoilCharacterStateEx cst{};
	REQUIRE(boil_character_get_state_ex(w, ch, &cst) == BOIL_OK);
	CHECK(cst.zero_g);
	const double rel_y = cst.position.local_y - sp.position.local_y;
	CHECK(rel_y == doctest::Approx(3.0).epsilon(1e-2));
	CHECK(std::abs(cst.velocity.y) < 0.05);

	// Also verify zero_g disables stick_to_floor: floating astronaut touching deck then gently drifting up leaves cleanly.
	fd.local_pos = BoilVec3f{0.0f, 1.36f, 0.0f};
	fd.local_vel = BoilVec3f{0.0f, 0.5f, 0.0f};
	REQUIRE(boil_character_set_frame_ex(w, ch, &fd, false) == BOIL_OK);
	for (int i = 0; i < 20; ++i) REQUIRE(boil_world_step(w, 1.0 / 60.0, 1u) == BOIL_OK);
	REQUIRE(boil_body_get_pose(w, ship, &sp) == BOIL_OK);
	REQUIRE(boil_character_get_state_ex(w, ch, &cst) == BOIL_OK);
	CHECK((cst.position.local_y - sp.position.local_y) > 1.48);

	boil_world_destroy(w);
}

TEST_CASE("PR23_CharacterApplyForceAndImpactTelemetryMultiSubstepInvariant") {
	// 1. apply_character_force must yield identical dv = (F/m) * dt for substeps = 1 vs substeps = 4.
	auto run_force = [](uint32_t substeps) -> double {
		BoilWorld *w = make_cpu_world();
		boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
		BoilCharacterDesc cd = boil_character_desc_default();
		cd.position = make_pos(0.0, 5.0, 0.0);
		cd.mass = 80.0f;
		cd.apply_gravity = false;
		BoilHandle ch{};
		REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);
		REQUIRE(boil_character_apply_force(w, ch, BoilVec3d{160.0, 0.0, 0.0}) == BOIL_OK); // a = 2 m/s^2
		REQUIRE(boil_world_step(w, 0.2, substeps) == BOIL_OK); // expected dv = 0.4 m/s
		BoilCharacterStateEx st{};
		REQUIRE(boil_character_get_state_ex(w, ch, &st) == BOIL_OK);
		const double vx = st.velocity.x;
		boil_world_destroy(w);
		return vx;
	};
	const double vx1 = run_force(1u);
	const double vx4 = run_force(4u);
	CHECK(vx1 == doctest::Approx(0.4).epsilon(1e-6));
	CHECK(vx4 == doctest::Approx(0.4).epsilon(1e-6));
	CHECK(vx4 == doctest::Approx(vx1).epsilon(1e-6));

	// 2. Impact occurring on substep 0 of a 4-substep tick must preserve hardest_impact_speed and reaction_impulse!
	BoilWorld *w = make_cpu_world();
	boil_world_set_uniform_gravity(w, BoilVec3d{0.0, 0.0, 0.0});
	BoilHandle wall_box{};
	REQUIRE(boil_shape_create_box(w, BoilVec3f{0.5f, 5.0f, 5.0f}, 0.02f, &wall_box) == BOIL_OK);
	BoilBodyDesc wd = boil_body_desc_default();
	wd.shape = wall_box;
	wd.motion_type = BOIL_MOTION_DYNAMIC;
	wd.mass = 200.0f;
	wd.position = make_pos(1.0, 0.0, 0.0);
	BoilHandle wall{};
	REQUIRE(boil_body_create(w, &wd, &wall) == BOIL_OK);

	BoilCharacterDesc cd = boil_character_desc_default();
	cd.position = make_pos(0.05, 0.0, 0.0); // capsule radius 0.35 -> 0.1 m from wall face at x = 0.5
	cd.radius = 0.35f;
	cd.half_height = 0.5f;
	cd.mass = 80.0f;
	cd.apply_gravity = false;
	BoilHandle ch{};
	REQUIRE(boil_character_create(w, &cd, &ch) == BOIL_OK);
	REQUIRE(boil_character_set_velocity(w, ch, BoilVec3d{10.0, 0.0, 0.0}, false) == BOIL_OK);
	// Step 1 frame with substeps = 4 (dt = 0.1 s -> substep 0 moves 0.25 m, slamming wall on substep 0!).
	REQUIRE(boil_world_step(w, 0.1, 4u) == BOIL_OK);
	BoilCharacterStateEx st{};
	REQUIRE(boil_character_get_state_ex(w, ch, &st) == BOIL_OK);
	CHECK(st.hardest_impact_speed > 5.0f);
	CHECK(st.reaction_impulse.x < -1.0f);

	boil_world_destroy(w);
}

} // TEST_SUITE("L7_C_API_EXT")

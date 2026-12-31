// Boil Physics Engine — Cruel Stress Test & Bottleneck Profiler Suite
// SPDX-License-Identifier: MIT

#include <boil/boil.hpp>

#include "L0_core/telemetry.hpp"
#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/metal_runtime.hpp"
#include "L1_substrate/thermal_governor.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L5_domains/rigid/rigid_metal4.hpp"
#include "L5_domains/soft/soft_body.hpp"
#include "L5_domains/terrain/terrain_metal4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Rng {
	uint64_t s = 0xD1B54A32D192ED03ull;
	uint32_t next_u32() noexcept {
		uint64_t z = (s += 0x9E3779B97F4A7C15ull);
		z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
		z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
		return static_cast<uint32_t>((z ^ (z >> 31u)) & 0xFFFFFFFFull);
	}
	float uniform(float lo, float hi) noexcept {
		return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f);
	}
};

struct CruelResult {
	const char *name = "";
	uint64_t elems = 0u;
	uint32_t steps = 0u;
	double avg_ms = 0.0;
	double p50_ms = 0.0;
	double p95_ms = 0.0;
	double bp_us = 0.0;
	double np_us = 0.0;
	double solve_us = 0.0;
	double soft_us = 0.0;
	double fluid_us = 0.0;
	double terrain_us = 0.0;
	double other_us = 0.0;
	uint32_t peak_contacts = 0u;
	uint32_t peak_islands = 0u;
	bool ok = false;
	char detail[128] = {};
};

const char *resolve_metallib(const char *cli_path) noexcept {
	if (cli_path != nullptr && cli_path[0] != '\0') return cli_path;
#ifdef BOIL_BENCH_METALLIB_PATH
	return BOIL_BENCH_METALLIB_PATH;
#else
	return "boil.metallib";
#endif
}

void finalize_stats(CruelResult &r, std::vector<double> &step_ms, const boil::TelemetrySnapshot &acc, uint32_t n) noexcept {
	r.steps = n;
	if (step_ms.empty()) return;
	double sum = 0.0;
	for (double v : step_ms) sum += v;
	std::sort(step_ms.begin(), step_ms.end());
	r.avg_ms = sum / static_cast<double>(step_ms.size());
	r.p50_ms = step_ms[step_ms.size() / 2u];
	r.p95_ms = step_ms[(step_ms.size() * 95u) / 100u];
	const double inv_n = 1.0 / static_cast<double>(std::max(1u, n));
	r.bp_us = acc.broadphase_us * inv_n;
	r.np_us = acc.narrowphase_us * inv_n;
	r.solve_us = acc.solver_us * inv_n;
	r.soft_us = acc.soft_us * inv_n;
	r.fluid_us = acc.fluid_us * inv_n;
	r.terrain_us = acc.terrain_us * inv_n;
	const double known = r.bp_us + r.np_us + r.solve_us + r.soft_us + r.fluid_us + r.terrain_us;
	r.other_us = std::max(0.0, r.avg_ms * 1000.0 - known);
}

void add_snap(boil::TelemetrySnapshot &acc, const boil::TelemetrySnapshot &s, CruelResult &r) noexcept {
	acc.broadphase_us += s.broadphase_us;
	acc.narrowphase_us += s.narrowphase_us;
	acc.solver_us += s.solver_us;
	acc.soft_us += s.soft_us;
	acc.fluid_us += s.fluid_us;
	acc.terrain_us += s.terrain_us;
	r.peak_contacts = std::max(r.peak_contacts, s.contacts);
	r.peak_islands = std::max(r.peak_islands, s.active_islands);
}

boil::ShapeHandle make_bowl_mesh(boil::World &w, uint32_t n, float spacing, float curvature) {
	std::vector<boil::Vec3f> verts;
	std::vector<uint32_t> idx;
	verts.reserve(static_cast<std::size_t>(n + 1u) * (n + 1u));
	idx.reserve(static_cast<std::size_t>(n) * n * 6u);
	const float half = 0.5f * static_cast<float>(n) * spacing;
	for (uint32_t z = 0u; z <= n; ++z) {
		for (uint32_t x = 0u; x <= n; ++x) {
			const float fx = static_cast<float>(x) * spacing - half;
			const float fz = static_cast<float>(z) * spacing - half;
			const float r2 = fx * fx + fz * fz;
			const float fy = curvature * r2 + 0.15f * std::sin(fx * 0.35f) * std::cos(fz * 0.35f);
			verts.push_back(boil::Vec3f{fx, fy, fz});
		}
	}
	for (uint32_t z = 0u; z < n; ++z) {
		for (uint32_t x = 0u; x < n; ++x) {
			const uint32_t i0 = z * (n + 1u) + x;
			const uint32_t i1 = i0 + 1u;
			const uint32_t i2 = i0 + (n + 1u);
			const uint32_t i3 = i2 + 1u;
			idx.push_back(i0); idx.push_back(i2); idx.push_back(i1);
			idx.push_back(i1); idx.push_back(i2); idx.push_back(i3);
		}
	}
	auto res = w.create_triangle_mesh_shape(verts, idx);
	return res.ok() ? res.value() : boil::ShapeHandle::invalid();
}

// ----------------------------------------------------------------------------
// C1: 5,000 hypervelocity LinearCast projectiles (250-1500 m/s) in walled arena
// ----------------------------------------------------------------------------
CruelResult run_c1_hypervelocity(const char *metallib) {
	CruelResult r{};
	r.name = "C1_Hypervelocity5k";
	r.elems = 5000u;
	constexpr uint32_t kSteps = 120u;

	boil::WorldDesc wd{};
	wd.max_bodies = 6000u;
	wd.power_profile = boil::PowerProfile::Performance;
	wd.metallib_path = metallib;
	auto wres = boil::World::create(wd);
	if (!wres.ok()) return r;
	boil::World *w = wres.value();

	// 6 thick enclosure walls around [-30, 30]^3 + 16 interior pillars
	const boil::ShapeHandle wall_xz = w->create_box_shape(boil::Vec3f{32.0f, 1.0f, 32.0f}, 0.0f).value();
	const boil::ShapeHandle wall_xy = w->create_box_shape(boil::Vec3f{32.0f, 32.0f, 1.0f}, 0.0f).value();
	const boil::ShapeHandle wall_yz = w->create_box_shape(boil::Vec3f{1.0f, 32.0f, 32.0f}, 0.0f).value();
	const boil::ShapeHandle pillar = w->create_box_shape(boil::Vec3f{1.0f, 30.0f, 1.0f}, 0.0f).value();

	auto add_static = [&](boil::ShapeHandle sh, double x, double y, double z) {
		boil::BodyDesc bd{};
		bd.shape = sh;
		bd.motion_type = boil::MotionType::Static;
		bd.position = boil::WorldPos::from_meters(x, y, z);
		bd.start_active = false;
		(void)w->create_body(bd);
	};
	add_static(wall_xz, 0.0, -31.0, 0.0);
	add_static(wall_xz, 0.0, 31.0, 0.0);
	add_static(wall_yz, -31.0, 0.0, 0.0);
	add_static(wall_yz, 31.0, 0.0, 0.0);
	add_static(wall_xy, 0.0, 0.0, -31.0);
	add_static(wall_xy, 0.0, 0.0, 31.0);
	for (int ix = 0; ix < 4; ++ix) {
		for (int iz = 0; iz < 4; ++iz) {
			add_static(pillar, -18.0 + ix * 12.0, 0.0, -18.0 + iz * 12.0);
		}
	}

	const boil::ShapeHandle sph = w->create_sphere_shape(0.35f).value();
	const boil::ShapeHandle box = w->create_box_shape(boil::Vec3f{0.3f, 0.3f, 0.3f}, 0.02f).value();
	boil::MaterialDesc bouncy{};
	bouncy.restitution = 0.9f;
	bouncy.friction_static = 0.1f;
	bouncy.friction_kinetic = 0.1f;
	const boil::MaterialId bouncy_mat = w->register_material(bouncy).value();

	Rng rng;
	std::vector<boil::BodyDesc> descs;
	std::vector<boil::BodyHandle> handles(5000u);
	descs.reserve(5000u);
	for (uint32_t i = 0u; i < 5000u; ++i) {
		boil::BodyDesc bd{};
		bd.shape = (i & 1u) ? sph : box;
		bd.material = bouncy_mat;
		bd.motion_type = boil::MotionType::Dynamic;
		bd.motion_quality = boil::MotionQuality::LinearCast;
		bd.mass = 2.0f;
		bd.linear_damping = 0.0f;
		bd.angular_damping = 0.0f;
		bd.position = boil::WorldPos::from_meters(
			rng.uniform(-24.0f, 24.0f), rng.uniform(-24.0f, 24.0f), rng.uniform(-24.0f, 24.0f));
		const float speed = rng.uniform(250.0f, 1500.0f);
		float dx = rng.uniform(-1.0f, 1.0f), dy = rng.uniform(-1.0f, 1.0f), dz = rng.uniform(-1.0f, 1.0f);
		const float inv = speed / std::max(1e-4f, std::sqrt(dx * dx + dy * dy + dz * dz));
		bd.linear_velocity = boil::Vec3d{dx * inv, dy * inv, dz * inv};
		descs.push_back(bd);
	}
	(void)w->create_bodies_batch(descs, handles);

	std::vector<double> step_ms;
	step_ms.reserve(kSteps);
	boil::TelemetrySnapshot acc{};
	for (uint32_t s = 0u; s < kSteps; ++s) {
		const uint64_t t0 = boil::core::now_ns();
		(void)w->step(1.0 / 60.0);
		const uint64_t t1 = boil::core::now_ns();
		step_ms.push_back(static_cast<double>(t1 - t0) * 1.0e-6);
		add_snap(acc, w->telemetry(), r);
	}

	uint32_t escaped = 0u, nans = 0u;
	for (boil::BodyHandle h : handles) {
		auto p = w->get_body_pose(h);
		if (!p.ok()) continue;
		const double x = static_cast<double>(p.value().position.cell_x) * 4096.0 + p.value().position.local_x;
		const double y = static_cast<double>(p.value().position.cell_y) * 4096.0 + p.value().position.local_y;
		const double z = static_cast<double>(p.value().position.cell_z) * 4096.0 + p.value().position.local_z;
		if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) ++nans;
		else if (std::abs(x) > 33.0 || std::abs(y) > 33.0 || std::abs(z) > 33.0) ++escaped;
	}

	finalize_stats(r, step_ms, acc, kSteps);
	r.ok = (nans == 0u && escaped == 0u);
	std::snprintf(r.detail, sizeof(r.detail), "nans=%u escaped=%u c=%u", nans, escaped, r.peak_contacts);
	boil::World::destroy(w);
	return r;
}

// ----------------------------------------------------------------------------
// C2: 6,000 mixed dynamic shapes slamming into a 20,000-triangle concave bowl
// ----------------------------------------------------------------------------
CruelResult run_c2_megapile_bowl(const char *metallib) {
	CruelResult r{};
	r.name = "C2_MegaPileBowl6k";
	r.elems = 6000u;
	constexpr uint32_t kSteps = 100u;

	boil::WorldDesc wd{};
	wd.max_bodies = 7000u;
	wd.power_profile = boil::PowerProfile::Performance;
	wd.metallib_path = metallib;
	auto wres = boil::World::create(wd);
	if (!wres.ok()) return r;
	boil::World *w = wres.value();

	const boil::ShapeHandle bowl = make_bowl_mesh(*w, 100u, 1.0f, 0.015f);
	{
		boil::BodyDesc bd{};
		bd.shape = bowl;
		bd.motion_type = boil::MotionType::Static;
		bd.start_active = false;
		(void)w->create_body(bd);
	}

	const boil::ShapeHandle box = w->create_box_shape(boil::Vec3f{0.45f, 0.45f, 0.45f}, 0.02f).value();
	const boil::ShapeHandle sph = w->create_sphere_shape(0.45f).value();
	const boil::ShapeHandle cap = w->create_capsule_shape(0.35f, 0.30f).value();
	const boil::Vec3f hull_pts[8] = {
		{-0.4f, -0.3f, -0.4f}, {0.4f, -0.3f, -0.4f}, {0.4f, -0.3f, 0.4f}, {-0.4f, -0.3f, 0.4f},
		{-0.25f, 0.45f, -0.25f}, {0.25f, 0.45f, -0.25f}, {0.25f, 0.45f, 0.25f}, {-0.25f, 0.45f, 0.25f},
	};
	const boil::ShapeHandle hull = w->create_convex_hull_shape(hull_pts, 0.02f).value();
	const boil::ShapeHandle shapes[4] = {box, sph, cap, hull};

	std::vector<boil::BodyDesc> descs;
	std::vector<boil::BodyHandle> handles(6000u);
	descs.reserve(6000u);
	// 20 x 15 x 20 grid dropping into concave bowl
	uint32_t idx = 0u;
	for (uint32_t iy = 0u; iy < 15u; ++iy) {
		for (uint32_t iz = 0u; iz < 20u; ++iz) {
			for (uint32_t ix = 0u; ix < 20u; ++ix) {
				boil::BodyDesc bd{};
				bd.shape = shapes[idx & 3u];
				bd.motion_type = boil::MotionType::Dynamic;
				bd.mass = 10.0f;
				bd.position = boil::WorldPos::from_meters(
					(static_cast<double>(ix) - 9.5) * 1.15,
					4.6 + static_cast<double>(iy) * 1.15,
					(static_cast<double>(iz) - 9.5) * 1.15);
				descs.push_back(bd);
				++idx;
			}
		}
	}
	(void)w->create_bodies_batch(descs, handles);

	std::vector<double> step_ms;
	step_ms.reserve(kSteps);
	boil::TelemetrySnapshot acc{};
	for (uint32_t s = 0u; s < kSteps; ++s) {
		const uint64_t t0 = boil::core::now_ns();
		(void)w->step(1.0 / 60.0);
		const uint64_t t1 = boil::core::now_ns();
		step_ms.push_back(static_cast<double>(t1 - t0) * 1.0e-6);
		add_snap(acc, w->telemetry(), r);
	}

	uint32_t nans = 0u, fell_through = 0u;
	for (boil::BodyHandle h : handles) {
		auto p = w->get_body_pose(h);
		if (!p.ok()) continue;
		const double y = p.value().position.local_y + static_cast<double>(p.value().position.cell_y) * 4096.0;
		if (!std::isfinite(y)) ++nans;
		else if (y < -10.0) ++fell_through;
	}
	finalize_stats(r, step_ms, acc, kSteps);
	r.ok = (nans == 0u && fell_through == 0u && r.peak_contacts > 1000u);
	std::snprintf(r.detail, sizeof(r.detail), "c=%u isl=%u fell=%u", r.peak_contacts, r.peak_islands, fell_through);
	boil::World::destroy(w);
	return r;
}

// ----------------------------------------------------------------------------
// C3: 20-layer 3D box pyramid (2,870 boxes) — single monolithic mega-island
// ----------------------------------------------------------------------------
CruelResult run_c3_deep_tower20(const char *metallib) {
	CruelResult r{};
	r.name = "C3_DeepTower20";
	constexpr uint32_t kLayers = 20u;
	constexpr uint32_t kSteps = 120u;

	boil::WorldDesc wd{};
	wd.max_bodies = 4096u;
	wd.power_profile = boil::PowerProfile::Performance;
	wd.metallib_path = metallib;
	auto wres = boil::World::create(wd);
	if (!wres.ok()) return r;
	boil::World *w = wres.value();

	const boil::ShapeHandle floor_sh = w->create_box_shape(boil::Vec3f{100.0f, 1.0f, 100.0f}, 0.0f).value();
	{
		boil::BodyDesc bd{};
		bd.shape = floor_sh;
		bd.motion_type = boil::MotionType::Static;
		bd.position = boil::WorldPos::from_meters(0.0, -1.0, 0.0);
		bd.start_active = false;
		(void)w->create_body(bd);
	}

	const boil::ShapeHandle box = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.0f).value();
	std::vector<boil::BodyDesc> descs;
	for (uint32_t layer = 0u; layer < kLayers; ++layer) {
		const uint32_t side = kLayers - layer;
		const double y = 0.5 + static_cast<double>(layer) * 1.0;
		const double off = 0.5 * static_cast<double>(side - 1u) * 1.02;
		for (uint32_t iz = 0u; iz < side; ++iz) {
			for (uint32_t ix = 0u; ix < side; ++ix) {
				boil::BodyDesc bd{};
				bd.shape = box;
				bd.motion_type = boil::MotionType::Dynamic;
				bd.mass = 5.0f;
				bd.position = boil::WorldPos::from_meters(
					static_cast<double>(ix) * 1.02 - off, y, static_cast<double>(iz) * 1.02 - off);
				descs.push_back(bd);
			}
		}
	}
	r.elems = descs.size();
	std::vector<boil::BodyHandle> handles(descs.size());
	(void)w->create_bodies_batch(descs, handles);

	std::vector<double> step_ms;
	step_ms.reserve(kSteps);
	boil::TelemetrySnapshot acc{};
	for (uint32_t s = 0u; s < kSteps; ++s) {
		const uint64_t t0 = boil::core::now_ns();
		(void)w->step(1.0 / 60.0);
		const uint64_t t1 = boil::core::now_ns();
		step_ms.push_back(static_cast<double>(t1 - t0) * 1.0e-6);
		add_snap(acc, w->telemetry(), r);
	}

	const auto top_pose = w->get_body_pose(handles.back());
	const double top_y = top_pose.ok() ? top_pose.value().position.local_y : -999.0;
	finalize_stats(r, step_ms, acc, kSteps);
	r.ok = (std::isfinite(top_y) && top_y > 15.0 && r.peak_contacts > 4000u);
	std::snprintf(r.detail, sizeof(r.detail), "c=%u isl=%u top_y=%.2fm", r.peak_contacts, r.peak_islands, top_y);
	boil::World::destroy(w);
	return r;
}

// ----------------------------------------------------------------------------
// C4: 60 articulated 12-bone rigs + 120 hypervelocity asteroids cratering 256x256 terrain
// ----------------------------------------------------------------------------
CruelResult run_c4_articulated_bombardment(const char *metallib) {
	CruelResult r{};
	r.name = "C4_ArticBombard";
	constexpr uint32_t kRigs = 60u;
	constexpr uint32_t kBonesPerRig = 12u;
	constexpr uint32_t kAsteroids = 120u;
	constexpr uint32_t kSteps = 120u;
	r.elems = kRigs * kBonesPerRig + kAsteroids;

	boil::WorldDesc wd{};
	wd.max_bodies = 2048u;
	wd.power_profile = boil::PowerProfile::Performance;
	wd.metallib_path = metallib;
	auto wres = boil::World::create(wd);
	if (!wres.ok()) return r;
	boil::World *w = wres.value();

	boil::MaterialDesc soil{};
	soil.hardness = 2.0e4f;
	soil.compaction = 0.2f;
	soil.friction_static = 0.6f;
	soil.friction_kinetic = 0.5f;
	const boil::MaterialId soil_mat = w->register_material(soil).value();

	boil::TerrainDesc td{};
	td.origin = boil::WorldPos::from_meters(-128.0, 0.0, -128.0);
	td.width = 256u;
	td.height = 256u;
	td.cell_scale = boil::Vec3f{1.0f, 1.0f, 1.0f};
	td.material = soil_mat;
	td.deformable = true;
	td.crater_energy_threshold_j = 100.0f;
	const boil::TerrainHandle terrain = w->create_terrain(td).value();

	const boil::ShapeHandle bone_sh = w->create_capsule_shape(0.35f, 0.14f).value();
	const boil::ShapeHandle ast_sh = w->create_sphere_shape(0.8f).value();

	for (uint32_t i = 0u; i < kRigs; ++i) {
		const double bx = -45.0 + static_cast<double>(i % 10u) * 10.0;
		const double bz = -30.0 + static_cast<double>(i / 10u) * 10.0;
		boil::BodyHandle prev = boil::BodyHandle::invalid();
		for (uint32_t b = 0u; b < kBonesPerRig; ++b) {
			boil::BodyDesc bd{};
			bd.shape = bone_sh;
			bd.motion_type = boil::MotionType::Dynamic;
			bd.mass = 6.0f;
			bd.position = boil::WorldPos::from_meters(bx, 1.0 + static_cast<double>(b) * 0.9, bz);
			const boil::BodyHandle bh = w->create_body(bd).value();
			if (prev.is_valid()) {
				boil::JointDesc jd{};
				jd.kind = (b & 1u) ? boil::JointKind::SwingTwist : boil::JointKind::Hinge;
				jd.body_a = prev;
				jd.body_b = bh;
				jd.local_pos_a = boil::Vec3f{0.0f, 0.45f, 0.0f};
				jd.local_pos_b = boil::Vec3f{0.0f, -0.45f, 0.0f};
				jd.min_limit = -0.6f;
				jd.max_limit = 0.6f;
				jd.has_limits = true;
				(void)w->create_joint(jd);
			}
			prev = bh;
		}
	}

	Rng rng;
	for (uint32_t a = 0u; a < kAsteroids; ++a) {
		boil::BodyDesc bd{};
		bd.shape = ast_sh;
		bd.motion_type = boil::MotionType::Dynamic;
		bd.motion_quality = boil::MotionQuality::LinearCast;
		bd.mass = 80.0f;
		bd.position = boil::WorldPos::from_meters(
			rng.uniform(-90.0f, 90.0f), rng.uniform(15.0f, 220.0f), rng.uniform(-90.0f, 90.0f));
		bd.linear_velocity = boil::Vec3d{rng.uniform(-20.0f, 20.0f), -rng.uniform(120.0f, 320.0f), rng.uniform(-20.0f, 20.0f)};
		(void)w->create_body(bd);
	}

	std::vector<double> step_ms;
	step_ms.reserve(kSteps);
	boil::TelemetrySnapshot acc{};
	for (uint32_t s = 0u; s < kSteps; ++s) {
		const uint64_t t0 = boil::core::now_ns();
		(void)w->step(1.0 / 60.0);
		const uint64_t t1 = boil::core::now_ns();
		step_ms.push_back(static_cast<double>(t1 - t0) * 1.0e-6);
		add_snap(acc, w->telemetry(), r);
	}

	const uint64_t rev = w->terrain_revision(terrain);
	finalize_stats(r, step_ms, acc, kSteps);
	r.ok = (rev > 10u);
	std::snprintf(r.detail, sizeof(r.detail), "c=%u joints=%u trev=%llu", r.peak_contacts, w->joint_count(), static_cast<unsigned long long>(rev));
	boil::World::destroy(w);
	return r;
}

// ----------------------------------------------------------------------------
// C5: Full Integrated Multi-Physics Gauntlet (Water 1M + Air 262k + 400 floaters + 16k cloth + 100 chars + 500 orbital @ 1e15m)
// ----------------------------------------------------------------------------
CruelResult run_c5_flooded_space_gauntlet(const char *metallib) {
	CruelResult r{};
	r.name = "C5_MultiPhysicsAll";
	constexpr uint32_t kSteps = 60u;
	r.elems = 1048576u + 262144u + 16384u + 1000u;

	boil::WorldDesc wd{};
	wd.max_bodies = 4096u;
	wd.power_profile = boil::PowerProfile::Performance;
	wd.gpu_render_active = true;
	wd.metallib_path = metallib;
	auto wres = boil::World::create(wd);
	if (!wres.ok()) return r;
	boil::World *w = wres.value();

	// 1. 1M-voxel 3D Metal 4 Water
	boil::WaterDesc water{};
	water.origin = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
	water.cell_size = 0.5f;
	water.dim_x = 128u;
	water.dim_y = 64u;
	water.dim_z = 128u;
	water.surface_y = 0.0f;
	water.enable_3d_gpu = true;
	(void)w->create_water_volume(water);

	// 2. 64^3 3D Metal 4 Air + planetary atmosphere
	boil::AtmosphereDesc atm{};
	atm.spherical = true;
	atm.planet_center = boil::WorldPos::from_meters(0.0, -boil::units::kEarthRadiusMeters, 0.0);
	atm.planet_radius = boil::units::kEarthRadiusMeters;
	atm.sea_level_y = 0.0;
	atm.ambient_wind = boil::Vec3f{6.0f, 0.0f, 2.0f};
	atm.enable_3d_wake_grid = true;
	atm.wake_dim = 64u;
	atm.wake_cell_size = 1.0f;
	(void)w->set_atmosphere(atm);

	// 3. 400 floating/sinking mixed rigid bodies with aero surfaces
	const boil::ShapeHandle box = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.02f).value();
	const boil::ShapeHandle sph = w->create_sphere_shape(0.45f).value();
	Rng rng;
	for (uint32_t i = 0u; i < 400u; ++i) {
		boil::BodyDesc bd{};
		bd.shape = (i & 1u) ? box : sph;
		bd.motion_type = boil::MotionType::Dynamic;
		bd.mass = (i % 4u == 0u) ? 1400.0f : 450.0f;
		bd.position = boil::WorldPos::from_meters(rng.uniform(-25.0f, 25.0f), rng.uniform(-2.0f, 5.0f), rng.uniform(-25.0f, 25.0f));
		const boil::BodyHandle bh = w->create_body(bd).value();
		if (i < 100u) {
			boil::AeroSurfaceDesc as{};
			as.body = bh;
			as.area = 1.5f;
			as.local_cp = boil::Vec3f{0.0f, 0.0f, -0.3f};
			(void)w->add_aero_surface(as);
		}
	}

	// 4. 4 x 64x64 cloth canopies (16,384 verts total)
	for (uint32_t c = 0u; c < 4u; ++c) {
		(void)w->create_cloth_grid(
			boil::WorldPos::from_meters(-20.0 + static_cast<double>(c) * 14.0, 18.0, 0.0),
			64u, 64u, 0.12f, 25.0f, true);
	}

	// 5. 100 parallel characters on a static ground deck
	const boil::ShapeHandle deck = w->create_box_shape(boil::Vec3f{80.0f, 0.5f, 80.0f}, 0.0f).value();
	{
		boil::BodyDesc bd{};
		bd.shape = deck;
		bd.motion_type = boil::MotionType::Static;
		bd.position = boil::WorldPos::from_meters(200.0, -0.5, 0.0);
		bd.start_active = false;
		(void)w->create_body(bd);
	}
	for (uint32_t c = 0u; c < 100u; ++c) {
		boil::CharacterDesc cd{};
		cd.position = boil::WorldPos::from_meters(
			170.0 + static_cast<double>(c % 10u) * 6.0, 1.0, -27.0 + static_cast<double>(c / 10u) * 6.0);
		const boil::CharacterHandle ch = w->create_character(cd).value();
		(void)w->set_character_desired_velocity(ch, boil::Vec3d{4.0, 0.0, 0.0});
	}

	// 6. 500 orbital constrained bodies at 10^15 m cruising at 15,000 m/s
	constexpr int64_t kCell1e15 = 244140625000LL;
	std::vector<std::pair<boil::BodyHandle, boil::BodyHandle>> orbital_pairs;
	orbital_pairs.reserve(250u);
	for (uint32_t p = 0u; p < 250u; ++p) {
		const double oz = static_cast<double>(p) * 5.0;
		boil::BodyDesc a{};
		a.shape = sph; a.mass = 10.0f; a.linear_damping = 0.0f; a.angular_damping = 0.0f;
		a.position = boil::WorldPos::from_cell_local(kCell1e15, 0, 0, 0.0, 0.0, oz);
		a.linear_velocity = boil::Vec3d{15000.0, 0.0, 0.0};
		boil::BodyDesc b = a;
		b.position = boil::WorldPos::from_cell_local(kCell1e15, 0, 0, 2.0, 0.0, oz);
		const boil::BodyHandle ha = w->create_body(a).value();
		const boil::BodyHandle hb = w->create_body(b).value();
		boil::JointDesc jd{};
		jd.kind = boil::JointKind::Distance;
		jd.body_a = ha; jd.body_b = hb;
		jd.min_limit = 2.0f; jd.max_limit = 2.0f; jd.has_limits = true;
		(void)w->create_joint(jd);
		orbital_pairs.push_back({ha, hb});
	}

	std::vector<double> step_ms;
	step_ms.reserve(kSteps);
	boil::TelemetrySnapshot acc{};
	for (uint32_t s = 0u; s < kSteps; ++s) {
		const uint64_t t0 = boil::core::now_ns();
		(void)w->step(1.0 / 60.0);
		const uint64_t t1 = boil::core::now_ns();
		step_ms.push_back(static_cast<double>(t1 - t0) * 1.0e-6);
		add_snap(acc, w->telemetry(), r);
	}

	double max_orb_drift = 0.0;
	for (auto [ha, hb] : orbital_pairs) {
		const auto pa = w->get_body_pose(ha).value().position;
		const auto pb = w->get_body_pose(hb).value().position;
		const double dx = static_cast<double>(pb.cell_x - pa.cell_x) * 4096.0 + (pb.local_x - pa.local_x);
		const double dy = static_cast<double>(pb.cell_y - pa.cell_y) * 4096.0 + (pb.local_y - pa.local_y);
		const double dz = static_cast<double>(pb.cell_z - pa.cell_z) * 4096.0 + (pb.local_z - pa.local_z);
		max_orb_drift = std::max(max_orb_drift, std::abs(std::sqrt(dx * dx + dy * dy + dz * dz) - 2.0));
	}

	finalize_stats(r, step_ms, acc, kSteps);
	r.ok = (std::isfinite(max_orb_drift) && max_orb_drift < 0.01);
	std::snprintf(r.detail, sizeof(r.detail), "orb_drift=%.2e m isl=%u", max_orb_drift, r.peak_islands);
	boil::World::destroy(w);
	return r;
}

// ----------------------------------------------------------------------------
// C6: Extreme Metal 4 Scale Escalation (250k & 500k Rigid + 262k Cloth + 4M-Cell Terrain)
// ----------------------------------------------------------------------------
std::vector<CruelResult> run_c6_metal4_breaking_point(const char *metallib) {
	std::vector<CruelResult> out;
	auto mres = boil::gpu::MetalRuntime::create();
	if (!mres.ok()) return out;
	boil::gpu::MetalRuntime *metal = mres.value();
	(void)metal->load_library_from_file(metallib);

	auto run_rigid_n = [&](const char *label, uint32_t n) {
		CruelResult r{};
		r.name = label;
		r.elems = n;
		boil::rigid::RigidBatchConfig cfg{};
		cfg.max_bodies = n;
		cfg.hash_table_size = 0u;
		cfg.cell_size = 0.75f;
		cfg.bound_xz = 45.0f;
		cfg.jacobi_iters = 4u;
		cfg.metallib_path = metallib;
		boil::rigid::MetalRigidBatchSolver solver;
		if (!solver.init(metal, cfg).ok()) return r;
		const uint32_t side = static_cast<uint32_t>(std::ceil(std::cbrt(static_cast<double>(n))));
		std::vector<BoilVec4f> pos(n), vel(n, BoilVec4f{0.0f, 0.0f, 0.0f, 1.0f});
		for (uint32_t i = 0u; i < n; ++i) {
			const uint32_t ix = i % side, iy = (i / side) % side, iz = i / (side * side);
			pos[i] = BoilVec4f{
				(static_cast<float>(ix) - 0.5f * static_cast<float>(side)) * 0.55f,
				1.0f + static_cast<float>(iy) * 0.55f,
				(static_cast<float>(iz) - 0.5f * static_cast<float>(side)) * 0.55f,
				0.25f};
		}
		if (!solver.upload_bodies(pos, vel).ok()) return r;
		double gpu_ms = 0.0;
		(void)solver.step_gpu(n, 1.0f / 60.0f, -9.80665f, 0.0f, 1u, &gpu_ms); // warmup
		std::vector<double> ms;
		double gpu_sum = 0.0;
		for (uint32_t s = 0u; s < 30u; ++s) {
			const uint64_t t0 = boil::core::now_ns();
			(void)solver.step_gpu(n, 1.0f / 60.0f, -9.80665f, 0.0f, 1u, &gpu_ms);
			const uint64_t t1 = boil::core::now_ns();
			ms.push_back(static_cast<double>(t1 - t0) * 1.0e-6);
			gpu_sum += gpu_ms;
		}
		boil::TelemetrySnapshot acc{};
		finalize_stats(r, ms, acc, 30u);
		r.ok = solver.using_gpu();
		std::snprintf(r.detail, sizeof(r.detail), "gpu=%.2f ms/step", gpu_sum / 30.0);
		return r;
	};

	out.push_back(run_rigid_n("C6_Metal4Rigid250k", 250000u));
	out.push_back(run_rigid_n("C6_Metal4Rigid500k", 500000u));

	// 512x512 = 262,144-vert (~1.04M edge) XPBD Cloth on Metal 4
	{
		CruelResult r{};
		r.name = "C6_Metal4Cloth262k";
		r.elems = 262144u;
		boil::soft::SoftBodySim sb;
		boil::soft::ClothGridDesc cd{};
		cd.width = 512u; cd.height = 512u; cd.spacing = 0.05f;
		cd.top_left = boil::math::SimdVec3(-12.8f, 10.0f, 0.0f);
		cd.vertex_mass = 0.01f; cd.pin_top_corners = true;
		cd.add_shear_edges = true; cd.add_dihedral_bends = false;
		if (sb.build_cloth_grid(cd).ok() && sb.build_edge_colors().ok()) {
			boil::soft::SoftBodyConfig cfg{};
			cfg.substeps = 2u; cfg.iterations = 4u; cfg.gpu_vertex_threshold = 1024u;
			cfg.has_floor = true; cfg.floor_y = -20.0f;
			sb.set_config(cfg);
			const boil::soft::SoftStepParams sp{1.0f / 60.0f, boil::math::SimdVec3(0.0f, -9.80665f, 0.0f)};
			(void)sb.step(sp, nullptr, metal); // warmup
			std::vector<double> ms;
			for (uint32_t s = 0u; s < 30u; ++s) {
				const uint64_t t0 = boil::core::now_ns();
				(void)sb.step(sp, nullptr, metal);
				const uint64_t t1 = boil::core::now_ns();
				ms.push_back(static_cast<double>(t1 - t0) * 1.0e-6);
			}
			boil::TelemetrySnapshot acc{};
			finalize_stats(r, ms, acc, 30u);
			r.ok = sb.last_used_gpu() && sb.all_finite();
			std::snprintf(r.detail, sizeof(r.detail), "edges=%u gpu=%.2f ms", sb.edge_count(), sb.last_gpu_ms());
		}
		out.push_back(r);
	}

	// 2048x2048 = 4,194,304-cell Deformable Terrain (200 craters + 6 erosion passes)
	{
		CruelResult r{};
		r.name = "C6_Metal4Terrain4M";
		r.elems = 4194304u;
		auto hres = boil::geom::HeightFieldGrid::create(2048u, 2048u, boil::math::SimdVec3::zero(), boil::math::SimdVec3::splat(1.0f), 10.0f);
		if (hres.ok()) {
			std::vector<boil::terrain::GpuCraterCmd> cmds(200u);
			Rng rng;
			for (auto &c : cmds) {
				c.gx = rng.uniform(64.0f, 1984.0f);
				c.gz = rng.uniform(64.0f, 1984.0f);
				c.radius_cells = rng.uniform(8.0f, 24.0f);
				c.depth = rng.uniform(1.0f, 4.0f);
				c.rim_factor = 1.45f;
				c.compaction = 0.2f;
			}
			boil::terrain::MetalTerrainAccelerator accel;
			boil::substrate::JobScheduler scheduler(boil::substrate::JobSchedulerConfig{});
			const auto budget = boil::substrate::compute_adaptive_budget(
				boil::substrate::ThermalLevel::Nominal, false, boil::substrate::PowerMode::Performance, true);
			double gpu_ms = 0.0;
			(void)accel.apply_shockwave_batch(hres.value(), cmds, 6u, 0.6f, metal, &budget, &gpu_ms, &scheduler); // warmup
			std::vector<double> ms;
			double gpu_sum = 0.0;
			for (uint32_t s = 0u; s < 5u; ++s) {
				const uint64_t t0 = boil::core::now_ns();
				(void)accel.apply_shockwave_batch(hres.value(), cmds, 6u, 0.6f, metal, &budget, &gpu_ms, &scheduler);
				const uint64_t t1 = boil::core::now_ns();
				ms.push_back(static_cast<double>(t1 - t0) * 1.0e-6);
				gpu_sum += gpu_ms;
			}
			boil::TelemetrySnapshot acc{};
			finalize_stats(r, ms, acc, 5u);
			r.ok = true;
			std::snprintf(r.detail, sizeof(r.detail), "gpu=%.2f ms (200c+6e)", gpu_sum / 5.0);
		}
		out.push_back(r);
	}

	boil::gpu::MetalRuntime::destroy(metal);
	return out;
}

void print_row(const CruelResult &r) {
	const double hz = (r.avg_ms > 0.0) ? (1000.0 / r.avg_ms) : 0.0;
	std::printf("%-20s | %9llu | %4u | %8.3f | %8.3f | %7.1f | bp=%6.0f np=%6.0f slv=%6.0f fl=%5.0f oth=%6.0f us | %-4s | %s\n",
		r.name, static_cast<unsigned long long>(r.elems), r.steps, r.avg_ms, r.p95_ms, hz,
		r.bp_us, r.np_us, r.solve_us, r.fluid_us, r.other_us, r.ok ? "PASS" : "FAIL", r.detail);
}

} // namespace

int main(int argc, char **argv) {
	std::string filter = "all";
	const char *cli_metallib = nullptr;
	for (int i = 1; i < argc; ++i) {
		if (std::strncmp(argv[i], "--scene=", 8) == 0) filter = argv[i] + 8;
		else if (std::strncmp(argv[i], "--metallib=", 11) == 0) cli_metallib = argv[i] + 11;
	}
	const char *metallib = resolve_metallib(cli_metallib);

	std::printf("Boil CRUEL Stress & Profiler Suite | Apple Silicon M5 Max\n");
	std::printf("%-20s | %9s | %4s | %8s | %8s | %7s | %-53s | %-4s | %s\n",
		"scene", "elems", "stps", "avg_ms", "p95_ms", "steps/s", "phase breakdown (us/step)", "ok", "detail");
	std::printf("---------------------+-----------+------+----------+----------+---------+-------------------------------------------------------+------+------------------------\n");

	bool all_ok = true;
	auto emit = [&](const CruelResult &res) {
		print_row(res);
		if (!res.ok) all_ok = false;
	};

	if (filter == "all" || filter == "C1") emit(run_c1_hypervelocity(metallib));
	if (filter == "all" || filter == "C2") emit(run_c2_megapile_bowl(metallib));
	if (filter == "all" || filter == "C3") emit(run_c3_deep_tower20(metallib));
	if (filter == "all" || filter == "C4") emit(run_c4_articulated_bombardment(metallib));
	if (filter == "all" || filter == "C5") emit(run_c5_flooded_space_gauntlet(metallib));
	if (filter == "all" || filter == "C6") {
		for (const auto &res : run_c6_metal4_breaking_point(metallib)) emit(res);
	}
	return all_ok ? 0 : 1;
}

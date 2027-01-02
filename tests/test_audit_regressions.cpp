// Boil Physics Engine — Permanent 12-Auditor Swarm Regression Proof Suite
// SPDX-License-Identifier: MIT

#if !defined(__cpp_exceptions) && !defined(__EXCEPTIONS)
#define DOCTEST_CONFIG_NO_EXCEPTIONS_BUT_WITH_ALL_ASSERTS
#endif
#include "doctest.h"

#include <boil/boil.hpp>
#include <boil/boil_c.h>
#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/metal_runtime.hpp"
#include "L2_geometry/box_box_sat_neon.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/sdf_volume.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L2_geometry/spherical_terrain.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/material_table.hpp"
#include "L3_matter/reference_frame.hpp"
#include "L4_spatial/manifold_cache.hpp"
#include "L4_spatial/narrowphase.hpp"
#include "L4_spatial/space_broadphase.hpp"
#include "L4_spatial/swept_ccd.hpp"
#include "L5_actors/vehicle/vehicle_controller.hpp"
#include "L5_domains/rigid/contact_solver.hpp"
#include "L5_domains/rigid/contact_solver_simd.hpp"
#include "L5_domains/rigid/rigid_metal4.hpp"
#include "L5_domains/soft/hair_sim.hpp"
#include "L5_domains/soft/soft_body.hpp"
#include "L5_domains/terrain/deformable_terrain.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <thread>
#include <vector>

namespace {

constexpr double kDt = 1.0 / 60.0;
constexpr double kPi = boil::units::kPi;

struct ScopedWorld {
	boil::World *w = nullptr;
	explicit ScopedWorld(boil::Vec3d g = {0.0, -boil::units::kGravityEarth, 0.0}) noexcept {
		boil::WorldDesc d{}; d.enable_metal_gpu = false; d.power_profile = boil::PowerProfile::CpuOnly;
		d.worker_threads = 2u; d.uniform_gravity = g;
		auto r = boil::World::create(d); REQUIRE(r.ok()); w = r.value();
	}
	~ScopedWorld() noexcept { boil::World::destroy(w); }
	ScopedWorld(const ScopedWorld &) = delete;
	ScopedWorld &operator=(const ScopedWorld &) = delete;
	boil::World *operator->() const noexcept { return w; }
	boil::World &operator*() const noexcept { return *w; }
};

template <typename E> [[nodiscard]] E raw_enum(uint32_t v) noexcept {
	E o{}; std::memcpy(&o, &v, std::min(sizeof(o), sizeof(v))); return o;
}
[[nodiscard]] double vec_len(boil::Vec3d v) noexcept { return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }
[[nodiscard]] boil::Vec3d wdiff(const boil::WorldPos &a, const boil::WorldPos &b) noexcept {
	return {boil::matter::SpacePos::diff_cells_to_double(a.cell_x, b.cell_x) * 4096.0 + (a.local_x - b.local_x),
		boil::matter::SpacePos::diff_cells_to_double(a.cell_y, b.cell_y) * 4096.0 + (a.local_y - b.local_y),
		boil::matter::SpacePos::diff_cells_to_double(a.cell_z, b.cell_z) * 4096.0 + (a.local_z - b.local_z)};
}
[[nodiscard]] boil::Vec3d rot_v(boil::Quatd q, boil::Vec3d v) noexcept {
	const boil::Vec3d u{q.x, q.y, q.z}, cx{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
	const double uv = u.x * v.x + u.y * v.y + u.z * v.z, s = 2.0 * q.w, uu = u.x * u.x + u.y * u.y + u.z * u.z;
	return {v.x * (q.w * q.w - uu) + u.x * (2.0 * uv) + cx.x * s,
		v.y * (q.w * q.w - uu) + u.y * (2.0 * uv) + cx.y * s,
		v.z * (q.w * q.w - uu) + u.z * (2.0 * uv) + cx.z * s};
}
[[nodiscard]] boil::Quatd q_axis(boil::Vec3d a, double r) noexcept {
	const double s = std::sin(0.5 * r) / vec_len(a);
	return {a.x * s, a.y * s, a.z * s, std::cos(0.5 * r)};
}
[[nodiscard]] boil::Quatf qf_axis(boil::Vec3f a, float r) noexcept {
	const float s = std::sin(0.5f * r) / std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
	return {a.x * s, a.y * s, a.z * s, std::cos(0.5f * r)};
}
[[nodiscard]] double signed_ang(boil::Vec3d a, boil::Vec3d b, boil::Vec3d ax) noexcept {
	const boil::Vec3d c{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
	return std::atan2(c.x * ax.x + c.y * ax.y + c.z * ax.z, a.x * b.x + a.y * b.y + a.z * b.z);
}
[[nodiscard]] boil::MaterialId make_mat(boil::World &w, float ms, float mk, float e, float hard = 1.0e5f) noexcept {
	boil::MaterialDesc m{}; m.friction_static = ms; m.friction_kinetic = mk; m.restitution = e; m.hardness = hard;
	auto r = w.register_material(m); REQUIRE(r.ok()); return r.value();
}
[[nodiscard]] boil::BodyHandle add_body(
	boil::World &w, boil::ShapeHandle sh, boil::Vec3d pos, boil::MotionType mt = boil::MotionType::Dynamic,
	boil::Quatd rot = boil::Quatd::identity(), boil::MaterialId mat = boil::kDefaultMaterialId,
	float mass = 1.0f, boil::MotionQuality mq = boil::MotionQuality::Discrete, float ldamp = 0.05f) noexcept {
	boil::BodyDesc bd{}; bd.shape = sh; bd.position = boil::WorldPos::from_vec3d(pos); bd.rotation = rot;
	bd.material = mat; bd.motion_type = mt; bd.motion_quality = mq; bd.mass = mass; bd.linear_damping = ldamp;
	bd.start_active = (mt != boil::MotionType::Static);
	auto r = w.create_body(bd); REQUIRE(r.ok()); return r.value();
}
[[nodiscard]] boil::BodyHandle add_sbox(
	boil::World &w, boil::Vec3f he, boil::Vec3d pos, boil::Quatd rot = boil::Quatd::identity(),
	boil::MaterialId mat = boil::kDefaultMaterialId) noexcept {
	return add_body(w, w.create_box_shape(he, 0.0f).value(), pos, boil::MotionType::Static, rot, mat);
}
[[nodiscard]] boil::BodyHandle add_floor(boil::World &w, double y = 0.0, float xz = 60.0f, boil::MaterialId m = boil::kDefaultMaterialId) noexcept {
	return add_sbox(w, {xz, 0.5f, xz}, {0.0, y - 0.5, 0.0}, boil::Quatd::identity(), m);
}
[[nodiscard]] double body_ke(boil::World &w, boil::BodyHandle h, double m, boil::Vec3d I) noexcept {
	const auto q = w.get_body_pose(h).value().rotation;
	const auto v = w.get_body_linear_velocity(h).value();
	const auto wl = rot_v({-q.x, -q.y, -q.z, q.w}, w.get_body_angular_velocity(h).value());
	return 0.5 * m * (v.x * v.x + v.y * v.y + v.z * v.z) + 0.5 * (I.x * wl.x * wl.x + I.y * wl.y * wl.y + I.z * wl.z * wl.z);
}
void step_n(boil::World &w, int n, uint32_t sub = 1u) noexcept { for (int i = 0; i < n; ++i) REQUIRE(w.step(kDt, sub).ok()); }
void sleep_all(boil::World &w) noexcept {
	for (int i = 0; i < 300; ++i) { REQUIRE(w.step(kDt).ok()); if (w.active_body_count() == 0u) return; }
	CHECK(w.active_body_count() == 0u);
}
[[nodiscard]] boil::WheelDesc make_wheel(boil::Vec3f a, bool st, bool dr) noexcept {
	boil::WheelDesc w{}; w.local_attach = a; w.min_len = 0.15f; w.max_len = 0.55f; w.spring_k = 28000.0f;
	w.damper_c = 4200.0f; w.bump_stop_k = 120000.0f; w.wheel_radius = 0.35f; w.wheel_inertia = 1.4f;
	w.max_steer_rad = 0.55f; w.max_brake_torque = 3500.0f; w.grip_long = 1.2f; w.grip_lat = 1.2f;
	w.is_driven = dr; w.is_steerable = st; return w;
}
[[nodiscard]] std::pair<boil::BodyHandle, boil::VehicleHandle> make_4wd(boil::World &w, boil::Quatd r, boil::Vec3d p) noexcept {
	boil::BodyDesc bd{}; bd.shape = w.create_box_shape({0.9f, 0.35f, 1.8f}, 0.02f).value();
	bd.mass = 1200.0f; bd.inertia_diag = {1600.0f, 2000.0f, 600.0f}; bd.position = boil::WorldPos::from_vec3d(p); bd.rotation = r;
	const auto ch = w.create_body(bd).value();
	boil::VehicleDesc vd{}; vd.chassis = ch;
	const std::array<boil::WheelDesc, 4> wh = {{make_wheel({-0.8f, -0.1f, 1.2f}, true, true), make_wheel({0.8f, -0.1f, 1.2f}, true, true),
		make_wheel({-0.8f, -0.1f, -1.2f}, false, true), make_wheel({0.8f, -0.1f, -1.2f}, false, true)}};
	return {ch, w.create_vehicle(vd, wh).value()};
}
void check_rigid_batch(boil::gpu::MetalRuntime *rt, const char *metallib) noexcept {
	constexpr uint32_t kN = 3u;
	const std::array<BoilVec4f, kN> p0 = {{{-0.85f, 0, 0, 0.5f}, {0, 0, 0, 0.5f}, {0.85f, 0, 0, 0.5f}}};
	const std::array<BoilVec4f, kN> v0 = {{{4.0f, 0.5f, 0, 0.5f}, {-0.5f, -0.5f, 0.5f, 1.0f}, {-3.0f, 0, -0.5f, 2.0f}}};
	auto mom = [](std::span<const BoilVec4f> v) noexcept {
		boil::Vec3d p{}; for (uint32_t i = 0; i < kN; ++i) { const double m = 1.0 / v[i].w; p.x += m * v[i].x; p.y += m * v[i].y; p.z += m * v[i].z; } return p;
	};
	auto kin = [](std::span<const BoilVec4f> v) noexcept {
		double k = 0.0; for (uint32_t i = 0; i < kN; ++i) k += 0.5 / v[i].w * (double(v[i].x) * v[i].x + double(v[i].y) * v[i].y + double(v[i].z) * v[i].z); return k;
	};
	const boil::Vec3d pb = mom(v0); const double keb = kin(v0);
	for (uint32_t it : {1u, 2u, 4u}) {
		boil::rigid::MetalRigidBatchSolver s;
		boil::rigid::RigidBatchConfig c{}; c.max_bodies = 16u; c.hash_table_size = 256u; c.cell_size = 1.2f;
		c.bound_xz = 100.0f; c.restitution = 1.0f; c.friction = 0.0f; c.damping = 0.0f; c.jacobi_iters = it; c.metallib_path = metallib;
		const bool ok = s.init(rt, c).ok();
		if (rt == nullptr) REQUIRE(ok);
		else if (!ok) return;
		REQUIRE(s.upload_bodies(p0, v0).ok());
		for (int k = 0; k < 4; ++k) REQUIRE(s.step_gpu(kN, float(kDt), 0.0f, -100.0f, 1u).ok());
		const boil::Vec3d pa = mom(s.velocities());
		CHECK(vec_len({pa.x - pb.x, pa.y - pb.y, pa.z - pb.z}) < 1.0e-3);
		CHECK(kin(s.velocities()) <= keb + 1.0e-2);
		s.release();
	}
}

} // namespace

TEST_SUITE("AuditRegressions") {

TEST_CASE("BroadphaseIgnoreBodyAfterDestroyAndBatch") {
	ScopedWorld w(boil::Vec3d::zero());
	const auto sph = w->create_sphere_shape(0.25f).value(), wall_sh = w->create_box_shape({0.5f, 5.0f, 5.0f}, 0.0f).value();
	REQUIRE(w->destroy_body(add_body(*w, sph, {10.0, 1.0, 0.0})));
	const auto a = add_body(*w, sph, {0.0, 1.0, 0.0}, boil::MotionType::Dynamic, boil::Quatd::identity(),
		boil::kDefaultMaterialId, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
	REQUIRE(w->set_body_velocity(a, {240.0, 0.0, 0.0}, boil::Vec3d::zero()).ok());
	boil::BodyDesc b1[2]{}; b1[0].shape = sph; b1[0].position = boil::WorldPos::from_meters(20.0, 1.0, 0.0);
	b1[1].shape = wall_sh; b1[1].motion_type = boil::MotionType::Static; b1[1].start_active = false;
	b1[1].position = boil::WorldPos::from_meters(2.5, 1.0, 0.0);
	boil::BodyHandle h1[2]{}, sp[1]{};
	REQUIRE(w->create_bodies_batch(b1, h1).ok());
	REQUIRE(w->destroy_body(h1[0]));
	boil::BodyDesc spare{}; spare.shape = sph; spare.position = boil::WorldPos::from_meters(30.0, 1.0, 0.0);
	REQUIRE(w->create_bodies_batch(std::span(&spare, 1u), sp).ok());
	boil::QueryFilterDesc qf{}; qf.ignore_body = a;
	const auto hit = w->ray_cast(boil::WorldPos::from_meters(0.0, 1.0, 0.0), {1.0, 0.0, 0.0}, 10.0, qf);
	CHECK(hit.hit); CHECK(hit.body == h1[1]);
	step_n(*w, 3);
	CHECK(w->get_body_pose(a).value().position.local_x < 2.0);
	constexpr int64_t kHi = std::numeric_limits<int64_t>::max(), kLo = std::numeric_limits<int64_t>::min();
	CHECK_FALSE(w->ray_cast(boil::WorldPos::from_cell_local(kHi, 0, kHi, 0, 0, 0), {1, 0, 0}, 50.0).hit);
	CHECK_FALSE(w->ray_cast(boil::WorldPos::from_cell_local(kLo, 0, kLo, 0, 0, 0), {-1, 0, 0}, 50.0).hit);
}

TEST_CASE("CcdCapsThinShapesAndFlatFloorSlide") {
	{ // 1) n = 132 crossing LinearCast sphere pairs (> old 128 cap)
		ScopedWorld w(boil::Vec3d::zero());
		const auto sph = w->create_sphere_shape(0.25f).value();
		constexpr int kP = 132;
		std::vector<boil::BodyHandle> L(kP), R(kP);
		for (int i = 0; i < kP; ++i) {
			L[size_t(i)] = add_body(*w, sph, {-1.5, 0.0, i * 2.0}, boil::MotionType::Dynamic, boil::Quatd::identity(), boil::kDefaultMaterialId, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
			R[size_t(i)] = add_body(*w, sph, {1.5, 0.0, i * 2.0}, boil::MotionType::Dynamic, boil::Quatd::identity(), boil::kDefaultMaterialId, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
			REQUIRE(w->set_body_velocity(L[size_t(i)], {180, 0, 0}, boil::Vec3d::zero()).ok());
			REQUIRE(w->set_body_velocity(R[size_t(i)], {-180, 0, 0}, boil::Vec3d::zero()).ok());
		}
		REQUIRE(w->step(kDt).ok());
		int passed = 0;
		for (int i = 0; i < kP; ++i)
			if (w->get_body_pose(L[size_t(i)]).value().position.local_x >= w->get_body_pose(R[size_t(i)]).value().position.local_x) ++passed;
		CHECK(passed == 0);
	}
	{ // 2) Tiny r = 0.002 m sphere at 6 * r * 60 m/s hits target sphere
		ScopedWorld w(boil::Vec3d::zero());
		const auto tiny = w->create_sphere_shape(0.002f).value();
		(void)add_body(*w, tiny, {0, 0, 0}, boil::MotionType::Static);
		const auto b = add_body(*w, tiny, {-0.006, 0, 0}, boil::MotionType::Dynamic, boil::Quatd::identity(), boil::kDefaultMaterialId, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
		REQUIRE(w->set_body_velocity(b, {6.0 * 0.002 * 60.0, 0, 0}, boil::Vec3d::zero()).ok());
		step_n(*w, 2);
		CHECK(w->get_body_pose(b).value().position.local_x < 0.0);
	}
	{ // 3) 100 m/s LinearCast box & sphere sliding flush on flat Box floor (gap = 0)
		ScopedWorld w;
		const auto m = make_mat(*w, 0.0f, 0.0f, 0.0f);
		(void)add_floor(*w, 0.0, 500.0f, m);
		const auto bx = add_body(*w, w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.02f).value(), {0, 0.5, 0}, boil::MotionType::Dynamic, boil::Quatd::identity(), m, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
		const auto sp = add_body(*w, w->create_sphere_shape(0.5f).value(), {0, 0.5, 4}, boil::MotionType::Dynamic, boil::Quatd::identity(), m, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
		REQUIRE(w->set_body_velocity(bx, {100, 0, 0}, boil::Vec3d::zero()).ok());
		REQUIRE(w->set_body_velocity(sp, {100, 0, 0}, boil::Vec3d::zero()).ok());
		step_n(*w, 3);
		CHECK(w->get_body_pose(bx).value().position.local_x > 4.0);
		CHECK(w->get_body_linear_velocity(bx).value().x > 90.0);
		CHECK(w->get_body_pose(sp).value().position.local_x > 4.0);
		CHECK(w->get_body_linear_velocity(sp).value().x > 90.0);
	}
	{ // 4) Multi-bounce CCD hits on DeformableTerrain emit real craters
		ScopedWorld w({0.0, -40.0, 0.0});
		const auto m = make_mat(*w, 0.0f, 0.0f, 0.85f, 1.0e4f);
		boil::TerrainDesc td{}; td.origin = boil::WorldPos::from_meters(-20, 0, -20);
		td.width = 41u; td.height = 41u; td.material = m; td.deformable = true; td.crater_energy_threshold_j = 50.0f;
		const auto th = w->create_terrain(td).value();
		uint64_t prev = w->terrain_revision(th);
		const auto bul = add_body(*w, w->create_sphere_shape(0.4f).value(), {-6, 1, 0}, boil::MotionType::Dynamic, boil::Quatd::identity(), m, 15.0f, boil::MotionQuality::LinearCast, 0.0f);
		REQUIRE(w->set_body_velocity(bul, {12, -18, 0}, boil::Vec3d::zero()).ok());
		int bumps = 0;
		for (int i = 0; i < 80; ++i) { REQUIRE(w->step(kDt).ok()); if (uint64_t r = w->terrain_revision(th); r > prev) { ++bumps; prev = r; } }
		CHECK(bumps >= 2);
	}
}

TEST_CASE("RigidContactKinematicRestitutionStackingAndFriction") {
	{ // 1) Rotating kinematic turntable carries resting dynamic box in circular orbit
		ScopedWorld w;
		const auto m = make_mat(*w, 1.0f, 1.0f, 0.0f);
		const auto d = add_body(*w, w->create_box_shape({5, 0.5f, 5}, 0.0f).value(), {0, -0.5, 0}, boil::MotionType::Kinematic, boil::Quatd::identity(), m);
		REQUIRE(w->set_body_velocity(d, boil::Vec3d::zero(), {0, 1, 0}).ok());
		const auto b = add_body(*w, w->create_box_shape({0.3f, 0.3f, 0.3f}, 0.01f).value(), {2, 0.3, 0}, boil::MotionType::Dynamic, boil::Quatd::identity(), m);
		double max_dr = 0.0;
		for (int i = 0; i < 120; ++i) { REQUIRE(w->step(kDt).ok()); const auto p = w->get_body_pose(b).value().position; max_dr = std::max(max_dr, std::abs(std::hypot(p.local_x, p.local_z) - 2.0)); }
		const auto ep = w->get_body_pose(b).value().position;
		CHECK(std::hypot(ep.local_x - 2.0, ep.local_z) > 1.0); CHECK(max_dr < 0.15);
	}
	{ // 2) Rising kinematic seesaw lifts resting box vertically
		ScopedWorld w;
		const auto pl = add_body(*w, w->create_box_shape({4, 0.25f, 1}, 0.0f).value(), {0, 0, 0}, boil::MotionType::Kinematic);
		REQUIRE(w->set_body_velocity(pl, boil::Vec3d::zero(), {0, 0, 1}).ok());
		const auto b = add_body(*w, w->create_box_shape({0.3f, 0.3f, 0.3f}, 0.01f).value(), {2, 0.55, 0});
		double mvy = 0.0;
		for (int i = 0; i < 12; ++i) { REQUIRE(w->step(kDt).ok()); mvy = std::max(mvy, w->get_body_linear_velocity(b).value().y); }
		CHECK(mvy > 0.5);
	}
	{ // 3) Gravity-driven bounce e = 0.90 from h0 = 0.05 m never pumps above h0
		ScopedWorld w;
		const auto m = make_mat(*w, 0.0f, 0.0f, 0.90f);
		(void)add_floor(*w, 0.0, 20.0f, m);
		const auto b = add_body(*w, w->create_sphere_shape(0.2f).value(), {0, 0.25, 0}, boil::MotionType::Dynamic, boil::Quatd::identity(), m, 1.0f, boil::MotionQuality::Discrete, 0.0f);
		double mgap = 0.0;
		for (int i = 0; i < 120; ++i) { REQUIRE(w->step(kDt).ok()); mgap = std::max(mgap, w->get_body_pose(b).value().position.local_y - 0.2); }
		CHECK(mgap <= 0.052);
	}
	for (int mode = 0; mode < 2; ++mode) { // 4) 100:1 (4 light) & 1000:1 (1 light) stay above floor
		ScopedWorld w; (void)add_floor(*w, 0.0, 20.0f);
		const auto bsh = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.02f).value();
		const int nl = (mode == 0) ? 4 : 1;
		const auto bot = add_body(*w, bsh, {0, 0.5, 0});
		for (int i = 1; i < nl; ++i) (void)add_body(*w, bsh, {0, 0.5 + i, 0});
		const auto hvy = add_body(*w, bsh, {0, 0.5 + nl, 0}, boil::MotionType::Dynamic, boil::Quatd::identity(), boil::kDefaultMaterialId, (mode == 0) ? 100.0f : 1000.0f);
		step_n(*w, 90);
		CHECK(w->get_body_pose(bot).value().position.local_y > 0.25);
		CHECK(w->get_body_pose(hvy).value().position.local_y > nl * 0.6);
	}
	{ // 5) 15-box stack at 60 Hz (sub=1) stands tall (top_y > 13.5 m)
		ScopedWorld w; (void)add_floor(*w, 0.0, 20.0f);
		const auto bsh = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.02f).value();
		boil::BodyHandle top{}; for (int i = 0; i < 15; ++i) top = add_body(*w, bsh, {0, 0.5 + i, 0});
		step_n(*w, 120, 1u);
		CHECK(w->get_body_pose(top).value().position.local_y > 13.5);
	}
	{ // 6) Flush box on slope atan(mu_s) - 2 deg holds stationary (mu_s=0.6, mu_k=0.4)
		ScopedWorld w; const auto m = make_mat(*w, 0.6f, 0.4f, 0.0f);
		const boil::Quatd q = q_axis({0, 0, 1}, std::atan(0.6) - 2.0 * kPi / 180.0);
		const boil::Vec3d n = rot_v(q, {0, 1, 0});
		(void)add_sbox(*w, {20, 0.5f, 10}, {-0.5 * n.x, -0.5 * n.y, 0}, q, m);
		const auto b = add_body(*w, w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.02f).value(), {0.5 * n.x, 0.5 * n.y, 0}, boil::MotionType::Dynamic, q, m);
		const auto p0 = w->get_body_pose(b).value().position;
		step_n(*w, 120);
		CHECK(vec_len(wdiff(w->get_body_pose(b).value().position, p0)) < 0.1);
	}
	{ // 7) Sleeping box on kinematic platform wakes immediately when platform vel = (0, -1, 0)
		ScopedWorld w;
		const auto pl = add_body(*w, w->create_box_shape({4, 0.25f, 4}, 0.0f).value(), {0, -0.25, 0}, boil::MotionType::Kinematic);
		const auto b = add_body(*w, w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.02f).value(), {0, 0.5, 0});
		for (int i = 0; i < 300; ++i) { REQUIRE(w->step(kDt).ok()); if (w->active_body_count() <= 1u) break; }
		CHECK(w->active_body_count() <= 1u); // Kinematic platform stays active; dynamic box b is asleep
		const double y0 = w->get_body_pose(b).value().position.local_y;
		REQUIRE(w->set_body_velocity(pl, {0, -1, 0}, boil::Vec3d::zero()).ok());
		REQUIRE(w->step(kDt).ok()); CHECK(w->active_body_count() >= 2u);
		step_n(*w, 29); CHECK(w->get_body_pose(b).value().position.local_y < y0 - 0.1);
	}
	{ // 8) 10-box sleeping stack wakes all 10 bodies in 1 step on top impulse
		ScopedWorld w; (void)add_floor(*w, 0.0, 20.0f);
		const auto bsh = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.02f).value();
		boil::BodyHandle top{}; for (int i = 0; i < 10; ++i) top = add_body(*w, bsh, {0, 0.5 + i, 0});
		sleep_all(*w); REQUIRE(w->apply_impulse(top, {0.5, 0, 0}).ok());
		REQUIRE(w->step(kDt).ok()); CHECK(w->active_body_count() == 10u);
	}
}

TEST_CASE("ConstraintsRackGroundSwingTwistHingeDofAndRagdollCollision") {
	for (int dyn = 0; dyn < 2; ++dyn) { // 1) RackAndPinion dynamic & kinematic pinion
		ScopedWorld w(boil::Vec3d::zero());
		const auto bsh = w->create_box_shape({0.4f, 0.4f, 0.4f}, 0.0f).value();
		boil::BodyDesc rd{}; rd.shape = bsh; rd.mass = 1.0f; rd.dof_mask = boil::kDofTx; rd.linear_damping = 0.0f; rd.angular_damping = 0.0f;
		boil::BodyDesc pd = rd; pd.position = boil::WorldPos::from_meters(0, 1, 0);
		pd.motion_type = (dyn == 0) ? boil::MotionType::Kinematic : boil::MotionType::Dynamic;
		pd.mass = 2.0f; pd.inertia_diag = {1, 1, 1}; pd.dof_mask = boil::kDofRz; pd.angular_velocity = {0, 0, 2};
		const auto rk = w->create_body(rd).value(), pn = w->create_body(pd).value();
		boil::JointDesc jd{}; jd.kind = boil::JointKind::RackAndPinion; jd.body_a = rk; jd.body_b = pn;
		jd.local_axis_a = {1, 0, 0}; jd.local_axis_b = {0, 0, 1}; jd.ratio = 0.5f;
		REQUIRE(w->create_joint(jd).ok()); step_n(*w, 10);
		const double vr = w->get_body_linear_velocity(rk).value().x, wp = w->get_body_angular_velocity(pn).value().z;
		CHECK(vr == doctest::Approx(0.5 * wp).epsilon(1.0e-2)); CHECK(std::abs(vr) < 5.0);
	}
	{ // 2) Ground-anchored 12-link chain & ground-anchored motor stalling against wall
		ScopedWorld w; const auto lsh = w->create_box_shape({0.15f, 0.25f, 0.15f}, 0.0f).value();
		boil::BodyHandle prev = boil::BodyHandle::invalid();
		for (int i = 0; i < 12; ++i) {
			const auto cur = add_body(*w, lsh, {0, 12.0 - 0.5 * i - 0.25, 0});
			boil::JointDesc jd{}; jd.kind = boil::JointKind::Point; jd.body_a = cur; jd.body_b = prev;
			jd.local_pos_a = {0, 0.25f, 0}; jd.local_pos_b = {0, -0.25f, 0};
			if (!prev.is_valid()) { jd.has_world_anchor = true; jd.world_anchor = boil::WorldPos::from_meters(0, 12, 0); }
			REQUIRE(w->create_joint(jd).ok()); prev = cur;
		}
		step_n(*w, 90);
		CHECK(std::abs(6.0 - (w->get_body_pose(prev).value().position.local_y - 0.25)) < 0.5);
		(void)add_sbox(*w, {0.5f, 3, 3}, {1, 1, 20});
		const auto mb = add_body(*w, w->create_box_shape({0.25f, 0.25f, 0.25f}, 0.0f).value(), {0, 1, 20});
		boil::JointDesc sj{}; sj.kind = boil::JointKind::Slider; sj.body_b = mb; sj.has_world_anchor = true;
		sj.world_anchor = boil::WorldPos::from_meters(0, 1, 20); sj.local_axis_a = {1, 0, 0};
		sj.motor_mode = boil::JointMotorMode::Velocity; sj.motor_target = 5.0f; sj.motor_max_effort = 200.0f;
		REQUIRE(w->create_joint(sj).ok()); step_n(*w, 60);
		CHECK(w->get_body_pose(mb).value().position.local_x > 0.15);
		CHECK(w->get_body_pose(mb).value().position.local_x < 0.4);
		CHECK(std::abs(w->get_body_linear_velocity(mb).value().x) < 0.2);
	}
	for (int ax = 0; ax < 2; ++ax) { // 3) SwingTwist local_axis_b = X or Y symmetric swing damping
		ScopedWorld w(boil::Vec3d::zero());
		boil::BodyDesc bd{}; bd.shape = w->create_box_shape({0.3f, 0.3f, 0.3f}, 0.0f).value();
		bd.mass = 1.0f; bd.inertia_diag = {1, 1, 1}; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.angular_velocity = {1, 1, 1};
		const auto bh = w->create_body(bd).value();
		boil::JointDesc jd{}; jd.kind = boil::JointKind::SwingTwist; jd.body_b = bh; jd.has_world_anchor = true;
		jd.local_axis_a = jd.local_axis_b = (ax == 0) ? boil::Vec3f{1, 0, 0} : boil::Vec3f{0, 1, 0};
		jd.local_normal_a = jd.local_normal_b = (ax == 0) ? boil::Vec3f{0, 1, 0} : boil::Vec3f{1, 0, 0};
		jd.secondary_motor_mode = boil::JointMotorMode::Velocity; jd.secondary_motor_max_effort = 2.0f;
		REQUIRE(w->create_joint(jd).ok()); step_n(*w, 10);
		const auto om = w->get_body_angular_velocity(bh).value();
		CHECK(((ax == 0) ? om.x : om.y) == doctest::Approx(1.0).epsilon(1.0e-2));
		CHECK(((ax == 0) ? om.y : om.x) < 0.8);
		CHECK(((ax == 0) ? om.y : om.x) == doctest::Approx(om.z).epsilon(1.0e-2));
	}
	{ // 4) Hinge local_axis_a=X, local_axis_b=Y, ref_rel_rot=-90 deg Z: 0 rest error & [0, 4] limits
		ScopedWorld w(boil::Vec3d::zero());
		const auto anch = add_sbox(*w, {0.2f, 0.2f, 0.2f}, boil::Vec3d::zero());
		boil::BodyDesc bd{}; bd.shape = w->create_box_shape({0.25f, 0.5f, 0.25f}, 0.0f).value();
		bd.mass = 1.0f; bd.inertia_diag = {1, 1, 1}; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f;
		bd.collision_mask = 0ull;
		bd.rotation = q_axis({0, 0, 1}, -0.5 * kPi);
		const auto arm = w->create_body(bd).value();
		boil::JointDesc jd{}; jd.kind = boil::JointKind::Hinge; jd.body_a = anch; jd.body_b = arm;
		jd.local_axis_a = {1, 0, 0}; jd.local_axis_b = {0, 1, 0}; jd.local_normal_a = {0, 1, 0}; jd.local_normal_b = {0, 0, 1};
		jd.ref_rel_rot = qf_axis({0, 0, 1}, -0.5f * boil::units::kPiF); jd.has_limits = true; jd.min_limit = 0.0f; jd.max_limit = 4.0f;
		const auto jh = w->create_joint(jd).value(); step_n(*w, 10);
		CHECK(vec_len(w->get_body_angular_velocity(arm).value()) < 1.0e-3);
		REQUIRE(w->destroy_joint(jh));
		jd.motor_mode = boil::JointMotorMode::Velocity; jd.motor_target = 6.0f; jd.motor_max_effort = 200.0f;
		REQUIRE(w->create_joint(jd).ok());
		boil::Vec3d pn = rot_v(w->get_body_pose(arm).value().rotation, {0, 0, 1}); double acc = 0.0;
		for (int i = 0; i < 60; ++i) {
			REQUIRE(w->step(kDt).ok());
			const boil::Vec3d cn = rot_v(w->get_body_pose(arm).value().rotation, {0, 0, 1});
			acc += signed_ang(pn, cn, {1, 0, 0}); pn = cn;
		}
		CHECK(acc > 3.2); CHECK(acc <= 4.15);
	}
	for (boil::JointKind jk : {boil::JointKind::Point, boil::JointKind::Fixed}) { // 5) dof_mask = kDofTy | kDofTz
		ScopedWorld w(boil::Vec3d::zero()); const auto bsh = w->create_box_shape({0.3f, 0.3f, 0.3f}, 0.0f).value();
		boil::BodyDesc da{}; da.shape = bsh; da.mass = 1.0f; da.dof_mask = boil::kDofTy | boil::kDofTz;
		boil::BodyDesc db = da; db.dof_mask = boil::kDofAll;
		const auto a = w->create_body(da).value(), b = w->create_body(db).value();
		boil::JointDesc jd{}; jd.kind = jk; jd.body_a = a; jd.body_b = b;
		REQUIRE(w->create_joint(jd).ok()); REQUIRE(w->apply_impulse(b, {40, 10, 0}).ok()); step_n(*w, 15);
		CHECK(w->get_body_pose(a).value().position.local_x == doctest::Approx(0.0).epsilon(1.0e-5));
		CHECK(w->get_body_pose(a).value().position.local_y > 0.1);
	}
	{ // 6) Two default-layer ragdolls collide (do not ghost onto identical floor position)
		ScopedWorld w; (void)add_floor(*w, 0.0, 20.0f);
		boil::RagdollDesc r1{}, r2{}; r1.root_pose.position = boil::WorldPos::from_meters(0, 1.3, 0);
		r2.root_pose.position = boil::WorldPos::from_meters(0, 3.2, 0);
		boil::BodyHandle b1[16]{}, b2[16]{};
		REQUIRE(w->get_ragdoll_bones(w->create_ragdoll_humanoid_16(r1).value(), b1).value() == 16u);
		REQUIRE(w->get_ragdoll_bones(w->create_ragdoll_humanoid_16(r2).value(), b2).value() == 16u);
		step_n(*w, 150);
		const auto p1 = w->get_body_pose(b1[0]).value().position;
		const auto p2 = w->get_body_pose(b2[0]).value().position;
		const double horiz_sep = std::hypot(p2.local_x - p1.local_x, p2.local_z - p1.local_z);
		CHECK((p2.local_y > p1.local_y + 0.05 || horiz_sep > 0.20));
	}
}

TEST_CASE("CharacterAntiTunnelingElevatorsAndStairs") {
	{ // 1) Corner of steep ramp + vertical wall at x = 1.0
		ScopedWorld w; (void)add_floor(*w, 0.0, 20.0f);
		(void)add_sbox(*w, {0.5f, 5, 5}, {1.5, 5, 0});
		(void)add_sbox(*w, {1.5f, 0.1f, 3}, {0.6, 1.0, 0}, q_axis({0, 0, 1}, 65.0 * kPi / 180.0));
		boil::CharacterDesc cd{}; cd.position = boil::WorldPos::from_meters(-0.8, 0.96, 0);
		const auto ch = w->create_character(cd).value();
		for (int i = 0; i < 120; ++i) { REQUIRE(w->set_character_horizontal_velocity(ch, {10, 0, 0}).ok()); REQUIRE(w->step(kDt).ok()); }
		CHECK(w->get_character_position(ch).value().local_x < 0.9);
	}
	{ // 2) Idle character hit by fast kinematic wall gets pushed cleanly
		ScopedWorld w; (void)add_floor(*w, 0.0, 30.0f);
		const auto wall = add_body(*w, w->create_box_shape({0.25f, 2, 4}, 0.0f).value(), {-1.5, 2, 0}, boil::MotionType::Kinematic);
		REQUIRE(w->set_body_velocity(wall, {12, 0, 0}, boil::Vec3d::zero()).ok());
		boil::CharacterDesc cd{}; cd.position = boil::WorldPos::from_meters(0, 0.96, 0);
		const auto ch = w->create_character(cd).value(); step_n(*w, 30);
		CHECK(w->get_character_position(ch).value().local_x > 4.0);
	}
	{ // 3) Ascending elevator jump doesn't double-inherit & turntable radial drift < 0.05 m
		ScopedWorld w; const auto psh = w->create_box_shape({4, 0.25f, 4}, 0.0f).value();
		const auto el = add_body(*w, psh, {0, -0.25, 0}, boil::MotionType::Kinematic);
		REQUIRE(w->set_body_velocity(el, {0, 3, 0}, boil::Vec3d::zero()).ok());
		boil::CharacterDesc cd{}; cd.position = boil::WorldPos::from_meters(0, 0.96, 0);
		const auto ch = w->create_character(cd).value(); step_n(*w, 20); REQUIRE(w->jump_character(ch, 5.0).ok());
		double mrel = 0.0;
		for (int i = 0; i < 60; ++i) { REQUIRE(w->step(kDt).ok()); mrel = std::max(mrel, w->get_character_position(ch).value().local_y - (w->get_body_pose(el).value().position.local_y + 0.25) - 0.96); }
		CHECK(mrel > 0.6); CHECK(mrel < 1.6);
		const auto tu = add_body(*w, psh, {30, -0.25, 0}, boil::MotionType::Kinematic);
		REQUIRE(w->set_body_velocity(tu, boil::Vec3d::zero(), {0, 1, 0}).ok());
		cd.position = boil::WorldPos::from_meters(32, 0.96, 0);
		const auto ct = w->create_character(cd).value(); double mdr = 0.0;
		for (int i = 0; i < 120; ++i) { REQUIRE(w->step(kDt).ok()); const auto p = w->get_character_position(ct).value(); mdr = std::max(mdr, std::abs(std::hypot(p.local_x - 30.0, p.local_z) - 2.0)); }
		const auto tp = w->get_character_position(ct).value();
		CHECK(std::hypot(tp.local_x - 32.0, tp.local_z) > 1.0); CHECK(mdr < 0.05);
	}
	{ // 4) Stairs refuse 0.42 m step (max_step_height=0.35) & respect overhanging ceiling
		ScopedWorld w; (void)add_floor(*w, 0.0, 40.0f);
		(void)add_sbox(*w, {2, 0.21f, 2}, {3, 0.21, 0});
		(void)add_sbox(*w, {2, 0.125f, 2}, {3, 0.125, 10});
		(void)add_sbox(*w, {2, 0.25f, 2}, {3, 2.30, 10});
		boil::CharacterDesc c1{}; c1.max_step_height = 0.35f; c1.position = boil::WorldPos::from_meters(0, 0.96, 0);
		boil::CharacterDesc c2 = c1; c2.position = boil::WorldPos::from_meters(0, 0.96, 10);
		const auto h1 = w->create_character(c1).value(), h2 = w->create_character(c2).value();
		for (int i = 0; i < 60; ++i) {
			REQUIRE(w->set_character_horizontal_velocity(h1, {3, 0, 0}).ok());
			REQUIRE(w->set_character_horizontal_velocity(h2, {3, 0, 0}).ok());
			REQUIRE(w->step(kDt).ok());
		}
		CHECK(w->get_character_position(h1).value().local_x < 1.0); CHECK(w->get_character_position(h1).value().local_y < 1.1);
		CHECK(w->get_character_position(h2).value().local_x < 1.0); CHECK(w->get_character_position(h2).value().local_y < 1.1);
	}
}

TEST_CASE("VehicleMotorcycleLeanHandbrakeAndValidation") {
	{ // 1) Motorcycle turning leans inward (up.y > 0.7 throughout, no backflip)
		ScopedWorld w; (void)add_floor(*w, 0.0, 120.0f);
		boil::BodyDesc bd{}; bd.shape = w->create_box_shape({0.25f, 0.35f, 0.9f}, 0.02f).value();
		bd.mass = 180.0f; bd.inertia_diag = {40, 50, 20}; bd.position = boil::WorldPos::from_meters(0, 0.95, 0);
		const auto ch = w->create_body(bd).value();
		auto make_moto_wheel = [](boil::Vec3f a, bool st, bool dr) noexcept {
			boil::WheelDesc mw = make_wheel(a, st, dr);
			mw.spring_k = 6000.0f; mw.damper_c = 1200.0f; mw.bump_stop_k = 30000.0f;
			mw.wheel_inertia = 1.0f; mw.max_brake_torque = 1500.0f; return mw;
		};
		boil::VehicleDesc vd{}; vd.kind = boil::VehicleKind::Motorcycle; vd.chassis = ch; vd.max_drive_torque = 300.0f;
		const std::array<boil::WheelDesc, 2> wh = {{make_moto_wheel({0, -0.2f, 0.75f}, true, false), make_moto_wheel({0, -0.2f, -0.75f}, false, true)}};
		const auto vh = w->create_vehicle(vd, wh).value();
		double min_up_y = 1.0;
		auto step_track = [&](int n) {
			for (int i = 0; i < n; ++i) {
				REQUIRE(w->step(kDt).ok());
				min_up_y = std::min(min_up_y, rot_v(w->get_body_pose(ch).value().rotation, {0, 1, 0}).y);
			}
		};
		REQUIRE(w->set_vehicle_input(vh, {0.8f, 0, 0, 0}).ok()); step_track(40);
		REQUIRE(w->set_vehicle_input(vh, {0.3f, 0, 0.6f, 0}).ok()); step_track(60);
		const auto q = w->get_body_pose(ch).value().rotation;
		const auto up = rot_v(q, {0, 1, 0}), fwd = rot_v(q, {0, 0, 1});
		// Right-handed +Y yaw with +Z forward turns toward +X (turn center on +X side of fwd -> cross(world_up, fwd) = (+fwd.z, 0, -fwd.x))
		const double inward_lean = up.x * fwd.z - up.z * fwd.x;
		CHECK(min_up_y > 0.7); CHECK(up.y > 0.7); CHECK(inward_lean > 0.02); CHECK(fwd.x > 0.05);
	}
	{ // 2) 4WD on 20-deg slope with handbrake=1.0 holds position (drift < 0.15 m)
		ScopedWorld w; const boil::Quatd q = q_axis({1, 0, 0}, -20.0 * kPi / 180.0);
		const auto n = rot_v(q, {0, 1, 0});
		(void)add_sbox(*w, {20, 0.5f, 40}, {0, -0.5 * n.y, -0.5 * n.z}, q);
		const auto [ch, vh] = make_4wd(*w, q, {0, 0.85 * n.y, 0.85 * n.z});
		REQUIRE(w->set_vehicle_input(vh, {0, 0, 0, 1.0f}).ok()); step_n(*w, 20);
		const auto p0 = w->get_body_pose(ch).value().position; step_n(*w, 120);
		CHECK(vec_len(wdiff(w->get_body_pose(ch).value().position, p0)) < 0.15);
	}
	{ // 3) throttle=1.0 + brake=1.0 does not accelerate forward
		ScopedWorld w; (void)add_floor(*w, 0.0, 60.0f);
		const auto [ch, vh] = make_4wd(*w, boil::Quatd::identity(), {0, 0.85, 0}); step_n(*w, 20);
		REQUIRE(w->set_vehicle_input(vh, {1.0f, 1.0f, 0, 0}).ok()); step_n(*w, 90);
		CHECK(w->get_body_linear_velocity(ch).value().z < 0.2); CHECK(w->get_body_pose(ch).value().position.local_z < 0.3);
	}
	{ // 4) VehicleController::configure rejects NaN and negative damper_c
		boil::actors::VehicleController ctrl; boil::actors::VehicleConfig vc{}; boil::actors::WheelConfig wc{};
		wc.damper_c = std::numeric_limits<float>::quiet_NaN();
		CHECK(ctrl.configure(vc, std::span(&wc, 1u)) != boil::ErrorCode::Ok);
		wc.damper_c = -100.0f;
		CHECK(ctrl.configure(vc, std::span(&wc, 1u)) != boil::ErrorCode::Ok);
	}
}

TEST_CASE("TerrainSdfSkyAirCraterHeightFieldAndRelaxation") {
	{ // 1) attach_sdf_layer=true: sky raycast misses & sphere at y=10 falls smoothly
		ScopedWorld w; boil::TerrainDesc td{}; td.origin = boil::WorldPos::from_meters(-16, 0, -16);
		td.width = 33u; td.height = 33u; td.attach_sdf_layer = true; td.sdf_voxel_size = 0.5f;
		REQUIRE(w->create_terrain(td).ok());
		CHECK_FALSE(w->ray_cast(boil::WorldPos::from_meters(0, 50, 0), {1, 0, 0}, 20.0).hit);
		const auto b = add_body(*w, w->create_sphere_shape(0.5f).value(), {0, 10, 0}); double my = 0.0;
		for (int i = 0; i < 60; ++i) { REQUIRE(w->step(kDt).ok()); my = std::max(my, w->get_body_pose(b).value().position.local_y); }
		CHECK(my <= 10.1);
		CHECK(w->get_body_pose(b).value().position.local_y < 6.0);
		CHECK(w->get_body_pose(b).value().position.local_y > 0.0);
	}
	{ // 2) Sub-surface sphere center (y = -0.05) on HeightField is pushed up
		ScopedWorld w; boil::TerrainDesc td{}; td.origin = boil::WorldPos::from_meters(-16, 0, -16); td.width = 33u; td.height = 33u;
		REQUIRE(w->create_terrain(td).ok());
		const auto b = add_body(*w, w->create_sphere_shape(0.5f).value(), {0, -0.05, 0}); step_n(*w, 60);
		CHECK(w->get_body_pose(b).value().position.local_y > 0.4);
	}
	{ // 3) DeformableTerrain pit relaxation stays bounded (never overshoots 0 -> 37 m)
		auto hr = boil::geom::HeightFieldGrid::create(33u, 33u, boil::math::SimdVec3::zero(), {1, 1, 1}, 10.0f);
		REQUIRE(hr.ok()); boil::geom::HeightFieldGrid hf = std::move(hr.value());
		hf.set_height(16u, 16u, 0.0f); (void)hf.commit_dirty_tiles();
		boil::matter::MaterialTable mats; boil::terrain::DeformableTerrain dt(hf, mats);
		(void)dt.relax_talus_patch(10, 22, 10, 22, 0.5f, 10u);
		for (uint32_t y = 0; y < 33u; ++y) for (uint32_t x = 0; x < 33u; ++x) {
			CHECK(hf.height_at(x, y) >= 0.0f); CHECK(hf.height_at(x, y) <= 10.001f);
		}
		CHECK(hf.height_at(16u, 16u) > 0.0f);
	}
}

TEST_CASE("FluidsSoftHairMetalRigidAndLifetimes") {
	{ // 1) Slender rod (Ix/Iy = 1000) entering water at 100 m/s: KE_after <= KE_before
		ScopedWorld w(boil::Vec3d::zero());
		boil::WaterDesc wd{}; wd.cell_size = 1.0f; wd.dim_x = 32u; wd.dim_y = 16u; wd.dim_z = 32u; wd.rest_depth = 8.0f; wd.enable_3d_gpu = false;
		REQUIRE(w->create_water_volume(wd).ok());
		boil::BodyDesc bd{}; bd.shape = w->create_capsule_shape(1.0f, 0.1f).value(); bd.mass = 1.0f;
		bd.inertia_diag = {100, 0.1f, 100}; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f;
		bd.position = boil::WorldPos::from_meters(0, -0.5, 0); bd.rotation = q_axis({0, 0, 1}, 0.4); bd.linear_velocity = {100, -10, 0};
		const auto bh = w->create_body(bd).value(); const double ke0 = body_ke(*w, bh, 1.0, {100, 0.1, 100});
		step_n(*w, 10); const double ke1 = body_ke(*w, bh, 1.0, {100, 0.1, 100});
		CHECK(std::isfinite(ke1)); CHECK(ke1 <= ke0 * 1.001);
	}
	{ // 2) Off-center AeroSurfaceDesc (arm = 0.5 m) in still air: KE_after <= KE_before
		ScopedWorld w(boil::Vec3d::zero()); boil::AtmosphereDesc ad{}; ad.sea_level_density = 1.225; REQUIRE(w->set_atmosphere(ad).ok());
		boil::BodyDesc bd{}; bd.shape = w->create_box_shape({0.5f, 0.1f, 0.5f}, 0.0f).value(); bd.mass = 1.0f;
		bd.inertia_diag = {0.1f, 0.1f, 0.1f}; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.linear_velocity = {40, 0, 0};
		const auto bh = w->create_body(bd).value();
		boil::AeroSurfaceDesc sf{}; sf.body = bh; sf.local_cp = {0, 0.5f, 0}; sf.area = 2.0f; REQUIRE(w->add_aero_surface(sf).ok());
		const double ke0 = body_ke(*w, bh, 1.0, {0.1, 0.1, 0.1}); step_n(*w, 10); const double ke1 = body_ke(*w, bh, 1.0, {0.1, 0.1, 0.1});
		CHECK(std::isfinite(ke1)); CHECK(ke1 <= ke0 * 1.001);
	}
	{ // 3) Underwater body at y = -5 m under 20 m/s wind undisturbed & INT64_MAX air is vacuum
		ScopedWorld w(boil::Vec3d::zero());
		boil::AtmosphereDesc ad{}; ad.ambient_wind = {20, 0, 0}; REQUIRE(w->set_atmosphere(ad).ok());
		boil::WaterDesc wd{}; wd.cell_size = 1.0f; wd.dim_x = 32u; wd.dim_y = 16u; wd.dim_z = 32u; wd.rest_depth = 10.0f; wd.enable_3d_gpu = false;
		REQUIRE(w->create_water_volume(wd).ok());
		const auto bh = add_body(*w, w->create_sphere_shape(0.5f).value(), {0, -5, 0}, boil::MotionType::Dynamic, boil::Quatd::identity(), boil::kDefaultMaterialId, 500.0f);
		step_n(*w, 30); CHECK(std::abs(w->get_body_linear_velocity(bh).value().x) < 0.05);
		CHECK(w->sample_air(boil::WorldPos::from_cell_local(0, std::numeric_limits<int64_t>::max(), 0, 0, 0, 0)).density == 0.0f);
	}
	{ // 4) SoftBodySim: multi-pin to 1 dynamic body, recenter preserves floor, 50 m/s wind finite
		boil::matter::BodyStore bodies; boil::matter::BodyCreateDesc bcd{};
		bcd.motion_type = boil::matter::MotionType::Dynamic; bcd.mass = 2.0f; bcd.inertia_diag = {1, 1, 1};
		const auto bh = bodies.create(bcd).value(); const uint32_t slot = bodies.slot_of(bh);
		boil::soft::SoftBodySim sb; boil::soft::SoftBodyConfig cfg{}; cfg.substeps = 4u; cfg.iterations = 4u; sb.set_config(cfg);
		for (int i = 0; i < 4; ++i) {
			const boil::math::SimdVec3 p((i & 1) ? 0.5f : -0.5f, 0.5f, (i & 2) ? 0.5f : -0.5f);
			REQUIRE(sb.add_pin({sb.add_vertex(p, 0.25f).value(), slot, p, 0.0f, bh}).ok());
		}
		REQUIRE(sb.add_edge_auto_len(0u, 1u).ok()); REQUIRE(sb.add_edge_auto_len(2u, 3u).ok());
		for (int s = 0; s < 30; ++s) REQUIRE(sb.step({float(kDt), {0, -9.81f, 0}}, nullptr, nullptr, &bodies).ok());
		CHECK(sb.all_finite()); CHECK(bodies.linear_velocities()[slot].is_finite());

		boil::soft::SoftBodySim rf; rf.set_floor(true, 0.0f);
		REQUIRE(rf.add_vertex({0, 400.0f, 0}, 1.0f).ok()); rf.recenter_origin_if_far(256.0f);
		CHECK(rf.origin().to_dvec3().y() + double(rf.config().floor_y) == doctest::Approx(0.0).epsilon(1.0e-4));

		boil::soft::SoftBodySim ws; boil::soft::SoftBodyConfig wc{}; wc.air_density = 1.225f;
		wc.wind_vel = {0, 50, 0}; wc.drag_coeff = 1.2f; wc.substeps = 2u; wc.iterations = 2u; ws.set_config(wc);
		for (boil::math::SimdVec3 p : {boil::math::SimdVec3(0,0,0), boil::math::SimdVec3(0,0,1), boil::math::SimdVec3(1,0,1), boil::math::SimdVec3(1,0,0)})
			REQUIRE(ws.add_vertex(p, 0.01f).ok());
		REQUIRE(ws.add_triangle(0, 1, 2).ok()); REQUIRE(ws.add_triangle(0, 2, 3).ok());
		for (int s = 0; s < 30; ++s) REQUIRE(ws.step({float(kDt), boil::math::SimdVec3::zero()}).ok());
		CHECK(ws.all_finite());
	}
#ifdef BOIL_TEST_METALLIB_PATH
	if (auto rt_res = boil::gpu::MetalRuntime::create(); rt_res.ok()) { // 5) HairSim GPU->CPU parity
		boil::gpu::MetalRuntime *rt = rt_res.value();
		if (rt->load_library_from_file(BOIL_TEST_METALLIB_PATH).ok()) {
			auto mk = []() {
				boil::soft::HairSim h; boil::soft::HairConfig hc{}; hc.gpu_vertex_threshold = 4u; hc.substeps = 2u; hc.iterations = 4u; h.set_config(hc);
				std::array<boil::math::SimdVec3, 8> pts{};
				for (uint32_t s = 0; s < 8u; ++s) {
					for (uint32_t v = 0; v < 8u; ++v) pts[v] = {float(s) * 0.05f, -float(v) * 0.05f, 0.02f * float(v)};
					REQUIRE(h.add_strand(pts, 0.01f, true).ok());
				}
				return h;
			};
			boil::soft::HairSim hr = mk(), hs = mk();
			const boil::soft::HairStepParams hp{float(kDt), {0, -9.81f, 0}};
			REQUIRE(hr.step(hp, nullptr, rt).ok()); REQUIRE(hs.step(hp, nullptr, rt).ok());
			CHECK(hr.last_used_gpu()); CHECK(hs.last_used_gpu());
			(void)hr.vertex_pos(0u);
			REQUIRE(hr.step(hp, nullptr, nullptr).ok()); REQUIRE(hs.step(hp, nullptr, nullptr).ok());
			for (uint32_t v = 0; v < hr.vertex_count(); ++v) CHECK((hr.vertex_pos(v) - hs.vertex_pos(v)).length() < 1.0e-5f);
			hr.detach_metal(); hs.detach_metal();
		}
		boil::gpu::MetalRuntime::destroy(rt);
	}
#endif
	check_rigid_batch(nullptr, nullptr); // 6) MetalRigidBatchSolver CPU & GPU conservation
#ifdef BOIL_TEST_METALLIB_PATH
	if (auto rt_res = boil::gpu::MetalRuntime::create(); rt_res.ok()) {
		check_rigid_batch(rt_res.value(), BOIL_TEST_METALLIB_PATH);
		boil::gpu::MetalRuntime::destroy(rt_res.value());
	}
#endif
	{ // 7) Lifetimes, ReferenceFrameTree extremes, and C11 ABI enum bounds
		ScopedWorld w;
		const auto child = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.0f).value();
		const auto scaled = w->create_scaled_shape(child, {2, 2, 2}).value();
		CHECK_FALSE(w->destroy_shape(child)); CHECK(w->destroy_shape(scaled)); CHECK(w->destroy_shape(child));
		boil::TerrainDesc td{}; td.origin = boil::WorldPos::from_meters(-8, 0, -8); td.width = 17u; td.height = 17u;
		REQUIRE(w->create_terrain(td).ok());
		const auto th = w->ray_cast(boil::WorldPos::from_meters(0, 5, 0), {0, -1, 0}, 10.0);
		REQUIRE(th.hit); CHECK_FALSE(w->destroy_body(th.body));

		boil::matter::ReferenceFrameTree tree;
		boil::matter::FrameDesc pd{}; pd.local_origin = boil::matter::SpacePos::from_cell_and_local(24'414'062'500'000'000LL, 0, 0, 0, 0, 0);
		pd.local_orientation = boil::math::DQuat::from_axis_angle(boil::math::SimdDVec3::unit_z(), 0.5 * kPi);
		boil::matter::FrameDesc cd{}; cd.parent = tree.create_frame(pd).value();
		cd.local_origin = boil::matter::SpacePos::from_dvec3({100, 0, 0});
		const auto cws = tree.world_state(tree.create_frame(cd).value());
		REQUIRE(cws.ok()); CHECK(cws.value().origin.is_finite());
		CHECK(cws.value().origin.cx == 24'414'062'500'000'000LL);
		CHECK(cws.value().origin.lx == doctest::Approx(0.0).epsilon(1.0e-5));
		CHECK(cws.value().origin.ly == doctest::Approx(100.0).epsilon(1.0e-5));
		boil::matter::FrameDesc md{}; md.local_origin = boil::matter::SpacePos::from_cell_and_local(std::numeric_limits<int64_t>::max(), 0, 0, 0, 0, 0);
		boil::matter::FrameDesc mc{}; mc.parent = tree.create_frame(md).value(); mc.local_origin = boil::matter::SpacePos::from_dvec3({50, 0, 0});
		if (auto mcf = tree.create_frame(mc); mcf.ok()) { const auto mws = tree.world_state(mcf.value()); CHECK((!mws.ok() || mws.value().origin.is_finite())); }

		BoilWorldDesc cwd = boil_world_desc_default(); cwd.enable_metal_gpu = false; cwd.power_profile = raw_enum<BoilPowerProfile>(99u);
		BoilWorld *cw = nullptr; CHECK(boil_world_create(&cwd, &cw) == BOIL_ERR_INVALID_ARGUMENT);
		cwd.power_profile = BOIL_POWER_CPU_ONLY; REQUIRE(boil_world_create(&cwd, &cw) == BOIL_OK);
		BoilHandle cs{}, cb{}, cj{}, cv{}; REQUIRE(boil_shape_create_sphere(cw, 0.5f, &cs) == BOIL_OK);
		BoilBodyDesc cbd = boil_body_desc_default(); cbd.shape = cs; cbd.motion_type = raw_enum<BoilMotionType>(99u);
		CHECK(boil_body_create(cw, &cbd, &cb) == BOIL_ERR_INVALID_ARGUMENT);
		cbd.motion_type = BOIL_MOTION_DYNAMIC; cbd.motion_quality = raw_enum<BoilMotionQuality>(99u);
		CHECK(boil_body_create(cw, &cbd, &cb) == BOIL_ERR_INVALID_ARGUMENT);
		cbd.motion_quality = BOIL_QUALITY_DISCRETE; REQUIRE(boil_body_create(cw, &cbd, &cb) == BOIL_OK);
		BoilJointDesc cjd = boil_joint_desc_default(); cjd.body_a = cb; cjd.kind = 99u;
		CHECK(boil_joint_create(cw, &cjd, &cj) == BOIL_ERR_INVALID_ARGUMENT);
		cjd.kind = 0u; cjd.motor_mode = 99u; CHECK(boil_joint_create(cw, &cjd, &cj) == BOIL_ERR_INVALID_ARGUMENT);
		BoilWheelDesc cwh = boil_wheel_desc_default();
		CHECK(boil_vehicle_create(cw, 99u, cb, &cwh, 1u, 1000.0f, &cv) == BOIL_ERR_INVALID_ARGUMENT);
		boil_world_destroy(cw);
	}
}

TEST_CASE("JoltOptimizationAuditRegressions") {
	{ // 1) High-speed 1.9e6 m/step grid crossing with 128+ active bodies (f32 disp quantization)
		ScopedWorld w(boil::Vec3d::zero());
		const auto sph = w->create_sphere_shape(0.01f).value();
		const double v_base = 1.9e6 * 60.0, dv = 0.06 * 60.0;
		const auto a = add_body(*w, sph, {0.0, 0.0, 0.0}, boil::MotionType::Dynamic, boil::Quatd::identity(),
			boil::kDefaultMaterialId, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
		const auto b = add_body(*w, sph, {0.095, 0.0, 0.0}, boil::MotionType::Dynamic, boil::Quatd::identity(),
			boil::kDefaultMaterialId, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
		REQUIRE(w->set_body_velocity(a, {v_base + dv, 0.0, 0.0}, boil::Vec3d::zero()).ok());
		REQUIRE(w->set_body_velocity(b, {v_base - dv, 0.0, 0.0}, boil::Vec3d::zero()).ok());
		for (int i = 0; i < 130; ++i) {
			const auto bg = add_body(*w, sph, {0.0, 5.0 + 0.5 * i, 0.0}, boil::MotionType::Dynamic, boil::Quatd::identity(),
				boil::kDefaultMaterialId, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
			REQUIRE(w->set_body_velocity(bg, {v_base, 0.0, 0.0}, boil::Vec3d::zero()).ok());
		}
		REQUIRE(w->step(kDt).ok());
		const double sep_x = wdiff(w->get_body_pose(b).value().position, w->get_body_pose(a).value().position).x;
		const double vax = w->get_body_linear_velocity(a).value().x;
		const double vbx = w->get_body_linear_velocity(b).value().x;
		CHECK(sep_x > 0.0);
		CHECK(vax <= vbx + 1.0e-3);
		CHECK(vax < v_base + 0.5 * dv);
	}
	{ // 2) Micro-capsule (0.4 mm half-height, 0.1 mm radius) perpendicular crossing
		boil::geom::ShapeStore shapes; boil::matter::BodyStore bodies;
		const auto cap = shapes.add_primitive(boil::geom::ConvexPrimitive::make_capsule(0.0004f, 0.0001f)).value();
		boil::matter::BodyCreateDesc da{}; da.shape = cap; da.quality = boil::matter::MotionQuality::LinearCast;
		da.position = boil::matter::SpacePos::from_dvec3({-0.005, 0.0, 0.0}); da.linear_velocity = {0.01 * 60.0, 0.0, 0.0};
		boil::matter::BodyCreateDesc db{}; db.shape = cap; db.quality = boil::matter::MotionQuality::LinearCast;
		db.position = boil::matter::SpacePos::from_dvec3({0.0, 0.0, -0.005}); db.linear_velocity = {0.0, 0.0, 0.01 * 60.0};
		db.rotation = boil::math::DQuat::from_axis_angle(boil::math::SimdDVec3::unit_x(), 0.5 * kPi);
		const uint32_t sa = bodies.slot_of(bodies.create(da).value()), sb = bodies.slot_of(bodies.create(db).value());
		const boil::spatial::CcdHit hit = boil::spatial::SweptCcd::sweep_body_pair(sa, sb, bodies, shapes, kDt);
		CHECK(hit.hit);
		CHECK(hit.toi < 0.5f);
	}
	{ // 3) Nonuniformly scaled capsule (r=1000, scale=(1e-4,1e-4,1.9e-4)) vs crossing sphere at z=0.15
		boil::geom::ShapeStore shapes; boil::matter::BodyStore bodies;
		const auto base_cap = shapes.add_primitive(boil::geom::ConvexPrimitive::make_capsule(1000.0f, 1000.0f)).value();
		boil::geom::DecoratorDesc sd{}; sd.child = base_cap; sd.scale = {1.0e-4f, 1.0e-4f, 1.9e-4f};
		const auto scaled_cap = shapes.add_decorator(boil::geom::ShapeKind::Scaled, sd).value();
		const auto sph = shapes.add_primitive(boil::geom::ConvexPrimitive::make_sphere(0.01f)).value();
		boil::matter::BodyCreateDesc dc{}; dc.shape = scaled_cap; dc.motion_type = boil::matter::MotionType::Static; dc.start_active = false;
		boil::matter::BodyCreateDesc ds{}; ds.shape = sph; ds.quality = boil::matter::MotionQuality::LinearCast;
		ds.position = boil::matter::SpacePos::from_dvec3({-1.0, 0.0, 0.15}); ds.linear_velocity = {2.0 * 60.0, 0.0, 0.0};
		const uint32_t ss = bodies.slot_of(bodies.create(ds).value()), sc = bodies.slot_of(bodies.create(dc).value());
		const boil::spatial::CcdHit hit = boil::spatial::SweptCcd::sweep_body_pair(ss, sc, bodies, shapes, kDt);
		CHECK(hit.hit);
	}
	{ // 4) 45 deg tilted rounded box (rb=0.5) vs box: Astra disp=0.65 non-hit AND Helium disp=-3.0 exact TOI
		boil::geom::ShapeStore shapes; boil::matter::BodyStore bodies;
		const auto rbox = shapes.add_primitive(boil::geom::ConvexPrimitive::make_box({1.0f, 1.0f, 1.0f}, 0.5f)).value();
		const auto box = shapes.add_primitive(boil::geom::ConvexPrimitive::make_box({1.0f, 1.0f, 1.0f}, 0.0f)).value();
		const double gap = (2.9 - 1.0) - (0.5 * std::sqrt(2.0) + 0.5); // ~0.692893 m
		boil::matter::BodyCreateDesc da{}; da.shape = rbox; da.quality = boil::matter::MotionQuality::LinearCast;
		da.rotation = boil::math::DQuat::from_axis_angle(boil::math::SimdDVec3::unit_z(), 0.25 * kPi);
		boil::matter::BodyCreateDesc db{}; db.shape = box; db.quality = boil::matter::MotionQuality::LinearCast;
		db.position = boil::matter::SpacePos::from_dvec3({2.9, 0.0, 0.0});
		const auto ha = bodies.create(da).value(), hb = bodies.create(db).value();
		const uint32_t sa = bodies.slot_of(ha), sb = bodies.slot_of(hb);
		bodies.linear_velocities()[sa] = {0.65 * 60.0, 0.0, 0.0};
		bodies.linear_velocities()[sb] = {0.0, 0.0, 0.0};
		CHECK_FALSE(boil::spatial::SweptCcd::sweep_body_pair(sa, sb, bodies, shapes, kDt).hit);
		bodies.linear_velocities()[sa] = {0.0, 0.0, 0.0};
		bodies.linear_velocities()[sb] = {-3.0 * 60.0, 0.0, 0.0};
		const boil::spatial::CcdHit hit = boil::spatial::SweptCcd::sweep_body_pair(sb, sa, bodies, shapes, kDt);
		REQUIRE(hit.hit);
		CHECK(hit.toi == doctest::Approx(static_cast<float>(gap / 3.0)).epsilon(0.01f));
	}
	{ // 5) Vertical capsule at (411, 0, 411) piercing large 1000 m triangle emits contact
		boil::geom::ShapeStore shapes; boil::matter::BodyStore bodies; boil::matter::MaterialTable mats;
		const auto tri = shapes.add_primitive(boil::geom::ConvexPrimitive::make_triangle({0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1000.0f}, {1000.0f, 0.0f, 0.0f})).value();
		const auto cap = shapes.add_primitive(boil::geom::ConvexPrimitive::make_capsule(0.5f, 0.25f)).value();
		boil::matter::BodyCreateDesc dt{}; dt.shape = tri; dt.motion_type = boil::matter::MotionType::Static; dt.start_active = false;
		boil::matter::BodyCreateDesc dc{}; dc.shape = cap; dc.position = boil::matter::SpacePos::from_dvec3({411.0, 0.2, 411.0});
		const uint32_t st = bodies.slot_of(bodies.create(dt).value()), sc = bodies.slot_of(bodies.create(dc).value());
		boil::core::AlignedBuffer<boil::spatial::ContactManifold> manifolds;
		boil::spatial::Narrowphase np;
		np.collide_pair({std::min(st, sc), std::max(st, sc)}, bodies, shapes, mats, manifolds);
		REQUIRE_FALSE(manifolds.empty());
		CHECK(manifolds[0u].point_count > 0u);
	}
	{ // 6) Broadphase update_active_bounds_batch duplicate slots & query before optimize()
		boil::matter::BodyStore bodies; boil::spatial::SpaceBroadphase bp;
		constexpr uint32_t kN = 260u;
		std::vector<boil::BodyHandle> hs(kN);
		std::vector<boil::spatial::SpaceBounds> bnds(kN);
		std::vector<uint32_t> slots; slots.reserve(kN + 2u);
		for (uint32_t i = 0u; i < kN; ++i) {
			boil::matter::BodyCreateDesc bd{}; bd.position = boil::matter::SpacePos::from_dvec3({double(i) * 4.0, 0.0, 0.0});
			hs[i] = bodies.create(bd).value();
			const uint32_t s = bodies.slot_of(hs[i]);
			bnds[s] = boil::spatial::SpaceBounds::from_center_extents(bd.position, {0.5, 0.5, 0.5});
			slots.push_back(s);
		}
		bp.sync_from_body_store(bodies, bnds); bp.optimize();
		const uint32_t s_dup = bodies.slot_of(hs[0u]);
		const boil::matter::SpacePos moved_p = boil::matter::SpacePos::from_dvec3({500.0, 20.0, -30.0});
		bodies.positions()[s_dup] = moved_p;
		bnds[s_dup] = boil::spatial::SpaceBounds::from_center_extents(moved_p, {0.5, 0.5, 0.5});
		slots.push_back(s_dup); slots.push_back(s_dup);
		bp.update_active_bounds_batch(bodies, slots, bnds);
		bool found = false;
		bp.query_aabb(boil::spatial::SpaceBounds::from_center_extents(moved_p, {1.0, 1.0, 1.0}), boil::spatial::QueryFilter{},
			[&](uint32_t slot) noexcept { if (slot == s_dup) found = true; });
		CHECK(found);
	}
	{ // 7) Empty-shape active body + sleeping collidable body wake propagation
		ScopedWorld w(boil::Vec3d::zero());
		const auto sph = w->create_sphere_shape(0.25f).value();
		boil::BodyDesc ed{}; ed.shape = boil::ShapeHandle::invalid(); ed.motion_type = boil::MotionType::Dynamic; ed.mass = 1.0f; ed.inertia_diag = {1.0f, 1.0f, 1.0f}; ed.start_active = true;
		(void)w->create_body(ed).value();
		const auto toucher = add_body(*w, sph, {0.0, 0.0, 0.0}, boil::MotionType::Dynamic, boil::Quatd::identity(), boil::kDefaultMaterialId, 1.0f);
		boil::BodyDesc sd{}; sd.shape = sph; sd.position = boil::WorldPos::from_meters(0.52, 0.0, 0.0); sd.mass = 1.0f; sd.start_active = false;
		const auto sleepy = w->create_body(sd).value();
		REQUIRE(w->is_body_active(toucher)); REQUIRE_FALSE(w->is_body_active(sleepy));
		REQUIRE(w->step(kDt).ok());
		CHECK(w->is_body_active(sleepy));
	}
	{ // 8) CCD waking a rotated sleeping dynamic body preserves original non-identity rotation
		ScopedWorld w(boil::Vec3d::zero());
		const boil::Quatd orig_rot = q_axis({0.0, 1.0, 0.0}, 0.7);
		boil::BodyDesc td{}; td.shape = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.02f).value();
		td.position = boil::WorldPos::from_meters(0.0, 0.0, 0.0); td.rotation = orig_rot; td.mass = 2.0f; td.start_active = false;
		const auto target = w->create_body(td).value();
		const auto bullet = add_body(*w, w->create_sphere_shape(0.2f).value(), {-4.0, 0.0, 0.0}, boil::MotionType::Dynamic,
			boil::Quatd::identity(), boil::kDefaultMaterialId, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
		REQUIRE(w->set_body_velocity(bullet, {600.0, 0.0, 0.0}, boil::Vec3d::zero()).ok());
		REQUIRE(w->step(kDt).ok());
		const boil::Quatd r = w->get_body_pose(target).value().rotation;
		const double dot = std::abs(r.x * orig_rot.x + r.y * orig_rot.y + r.z * orig_rot.z + r.w * orig_rot.w);
		CHECK(dot > 0.999999);
	}
	{ // 9) Nearly-isotropic body I=(1.000009, 1, 1) precesses (no isotropic shortcut) & preserves L < 1e-10
		ScopedWorld w(boil::Vec3d::zero());
		boil::BodyDesc bd{}; bd.shape = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.0f).value();
		bd.mass = 1.0f; bd.inertia_diag = {1.000009f, 1.0f, 1.0f}; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f;
		bd.angular_velocity = {1.0, 2.0, 3.0};
		const auto bh = w->create_body(bd).value();
		const double ix_rep = 1.0 / static_cast<double>(1.0f / 1.000009f);
		auto world_L = [&]() noexcept -> boil::Vec3d {
			const auto q = w->get_body_pose(bh).value().rotation;
			const auto wl = rot_v({-q.x, -q.y, -q.z, q.w}, w->get_body_angular_velocity(bh).value());
			return rot_v(q, {ix_rep * wl.x, 1.0 * wl.y, 1.0 * wl.z});
		};
		const boil::Vec3d w0 = w->get_body_angular_velocity(bh).value();
		const boil::Vec3d l0 = world_L();
		step_n(*w, 60);
		const boil::Vec3d w1 = w->get_body_angular_velocity(bh).value();
		const boil::Vec3d l1 = world_L();
		CHECK(vec_len({l1.x - l0.x, l1.y - l0.y, l1.z - l0.z}) < 1.0e-10);
		CHECK(vec_len({w1.x - w0.x, w1.y - w0.y, w1.z - w0.z}) > 1.0e-6);
	}
	{ // 10) Secondary CCD rebound into a previously redirected/stopped sphere (128+ fast bodies)
		ScopedWorld w(boil::Vec3d::zero());
		const auto mat_ball = make_mat(*w, 0.0f, 0.0f, 0.0f);
		const auto mat_mirror = make_mat(*w, 0.0f, 0.0f, 1.0f);
		const auto sph = w->create_sphere_shape(0.25f).value();
		const auto mirror_sh = w->create_box_shape({1.5f, 0.1f, 1.5f}, 0.0f).value();
		const auto ceil_sh = w->create_box_shape({0.3f, 0.1f, 0.5f}, 0.0f).value();
		const boil::Quatd q45 = q_axis({0.0, 0.0, 1.0}, 0.25 * kPi);
		const boil::Vec3d n45 = rot_v(q45, {0.0, 1.0, 0.0});
		(void)add_body(*w, mirror_sh, {1.0 - 0.35 * n45.x, -0.35 * n45.y, 0.0}, boil::MotionType::Static, q45, mat_mirror);
		(void)add_body(*w, ceil_sh, {1.0, 3.35, 0.0}, boil::MotionType::Static, boil::Quatd::identity(), mat_ball);
		(void)add_body(*w, mirror_sh, {4.0 - 0.35 * n45.x, 3.0 - 0.35 * n45.y, 0.0}, boil::MotionType::Static, q45, mat_mirror);
		const auto b1 = add_body(*w, sph, {0.0, 0.0, 0.0}, boil::MotionType::Dynamic, boil::Quatd::identity(),
			mat_ball, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
		const auto b2 = add_body(*w, sph, {4.0, 5.5, 0.0}, boil::MotionType::Dynamic, boil::Quatd::identity(),
			mat_ball, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
		REQUIRE(w->set_body_velocity(b1, {600.0, 0.0, 0.0}, boil::Vec3d::zero()).ok());
		REQUIRE(w->set_body_velocity(b2, {0.0, -600.0, 0.0}, boil::Vec3d::zero()).ok());
		for (int i = 0; i < 130; ++i) {
			const auto bg = add_body(*w, sph, {0.0, 0.0, 20.0 + 2.0 * i}, boil::MotionType::Dynamic, boil::Quatd::identity(),
				mat_ball, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
			REQUIRE(w->set_body_velocity(bg, {600.0, 0.0, 0.0}, boil::Vec3d::zero()).ok());
		}
		REQUIRE(w->step(kDt).ok());
		CHECK(w->get_body_linear_velocity(b1).value().x < -100.0);
		CHECK(w->get_body_linear_velocity(b2).value().x > -500.0);
	}
	{ // 11) H1: HighSpeed thin-wall (0.2m half-thick, e=1.0) zero-escape containment & C1 floor t=0 overlap
		ScopedWorld w(boil::Vec3d{0.0, -9.81, 0.0});
		constexpr float kHalf = 50.0f, kThick = 0.2f, kS = 0.5f, kSpeed = 250.0f;
		const auto wm = make_mat(*w, 1.0f, 1.0f, 1.0f);
		const auto wsh = w->create_box_shape({kHalf, kThick, kHalf}).value();
		const auto sph = w->create_sphere_shape(kS).value();
		const auto box = w->create_box_shape({0.5f * kS, kS, kS}).value();
		const auto cc = w->create_capsule_shape(kS, 0.25f * kS).value();
		const auto cb = w->create_box_shape({kS, 0.25f * kS, 0.25f * kS}).value();
		const boil::CompoundChildDesc kids[2] = {
			{cc, {0.0f, kS, 0.0f}, boil::Quatf::identity(), {1.0f, 1.0f, 1.0f}},
			{cb, {kS, 0.0f, 0.0f}, boil::Quatf::identity(), {1.0f, 1.0f, 1.0f}},
		};
		const auto cmp = w->create_compound_shape(kids).value();
		const double q = std::sqrt(0.5);
		const boil::Quatd rx{q, 0.0, 0.0, q}, rz{0.0, 0.0, q, q};
		(void)add_body(*w, wsh, {0.0, -kHalf, 0.0}, boil::MotionType::Static, boil::Quatd::identity(), wm);
		(void)add_body(*w, wsh, {0.0, kHalf, 0.0}, boil::MotionType::Static, boil::Quatd::identity(), wm);
		(void)add_body(*w, wsh, {0.0, 0.0, -kHalf}, boil::MotionType::Static, rx, wm);
		(void)add_body(*w, wsh, {0.0, 0.0, kHalf}, boil::MotionType::Static, rx, wm);
		(void)add_body(*w, wsh, {-kHalf, 0.0, 0.0}, boil::MotionType::Static, rz, wm);
		(void)add_body(*w, wsh, {kHalf, 0.0, 0.0}, boil::MotionType::Static, rz, wm);

		// 11a) Compound with COM inside -Z thin wall (z=-49.65) and arm poking past -50.0 midplane must NOT flip outward.
		const auto cmp_wall = add_body(*w, cmp, {-41.8, -10.9, -49.65}, boil::MotionType::Dynamic,
			boil::Quatd{-0.076, 0.725, -0.424, 0.538}, wm, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
		REQUIRE(w->set_body_velocity(cmp_wall, {-21.3, -71.3, 35.4}, {-37.29, 66.41, -119.71}).ok());

		// 11b) Dense 300-body mixed LinearCast swarm at 250 m/s inside +-50 m thin-wall arena with e=1.0.
		std::vector<boil::BodyHandle> swarm; swarm.reserve(301u);
		swarm.push_back(cmp_wall);
		const boil::ShapeHandle sh[3] = {sph, box, cmp};
		uint32_t rng_s = 0x12345678u;
		auto next_f = [&]() noexcept {
			rng_s ^= rng_s << 13u; rng_s ^= rng_s >> 17u; rng_s ^= rng_s << 5u;
			return static_cast<float>(rng_s & 0xFFFFFFu) / 16777216.0f;
		};
		for (uint32_t i = 0u; i < 300u; ++i) {
			const float px = -45.0f + 90.0f * next_f(), py = -45.0f + 90.0f * next_f(), pz = -45.0f + 90.0f * next_f();
			float dx = 2.0f * next_f() - 1.0f, dy = 2.0f * next_f() - 1.0f, dz = 2.0f * next_f() - 1.0f;
			const float inv = kSpeed / std::max(1.0e-4f, std::sqrt(dx * dx + dy * dy + dz * dz));
			const auto bh = add_body(*w, sh[i % 3u], {px, py, pz}, boil::MotionType::Dynamic,
				boil::Quatd::identity(), wm, 1.0f, boil::MotionQuality::LinearCast, 0.0f);
			REQUIRE(w->set_body_velocity(bh, {dx * inv, dy * inv, dz * inv}, boil::Vec3d::zero()).ok());
			swarm.push_back(bh);
		}
		step_n(*w, 60);
		uint32_t out50 = 0u;
		for (boil::BodyHandle bh : swarm) {
			const auto p = w->get_body_pose(bh).value().position;
			const double mp = std::max({std::abs(p.cell_x * 4096.0 + p.local_x), std::abs(p.cell_y * 4096.0 + p.local_y), std::abs(p.cell_z * 4096.0 + p.local_z)});
			if (mp > 50.0) ++out50;
		}
		CHECK(out50 == 0u);
	}
	{ // 12) H1: Large 64m floor rounded-box t=0 overlap must not tunnel at 574 m/s (C1_Hypervelocity5k regression)
		ScopedWorld w(boil::Vec3d::zero());
		const auto bm = make_mat(*w, 0.1f, 0.1f, 0.9f);
		(void)add_body(*w, w->create_box_shape({32.0f, 1.0f, 32.0f}, 0.0f).value(), {0.0, -31.0, 0.0}, boil::MotionType::Static, boil::Quatd::identity(), bm);
		const auto bx = add_body(*w, w->create_box_shape({0.3f, 0.3f, 0.3f}, 0.02f).value(), {10.73, -29.7019, 4.03},
			boil::MotionType::Dynamic, boil::Quatd::identity(), bm, 2.0f, boil::MotionQuality::LinearCast, 0.0f);
		REQUIRE(w->set_body_velocity(bx, {265.0, -574.1, -74.7}, boil::Vec3d::zero()).ok());
		REQUIRE(w->step(kDt).ok());
		CHECK(w->get_body_pose(bx).value().position.local_y > -29.8);
		CHECK(w->get_body_linear_velocity(bx).value().y > 0.0);
	}
}

TEST_CASE("LazyContactEventMaterializationParityAndAutoFlush") {
	auto bits_f = [](float v) noexcept { uint32_t u = 0u; std::memcpy(&u, &v, sizeof(u)); return u; };
	auto bits_d = [](double v) noexcept { uint64_t u = 0u; std::memcpy(&u, &v, sizeof(u)); return u; };
	auto check_events_bit_exact = [&](const std::vector<boil::ContactEventReport> &a, const std::vector<boil::ContactEventReport> &b) {
		REQUIRE(a.size() == b.size());
		for (std::size_t i = 0u; i < a.size(); ++i) {
			const auto &x = a[i]; const auto &y = b[i];
			CHECK(x.body_a == y.body_a); CHECK(x.body_b == y.body_b);
			CHECK(x.sub_shape_a.bits == y.sub_shape_a.bits); CHECK(x.sub_shape_b.bits == y.sub_shape_b.bits);
			CHECK(x.material_a == y.material_a); CHECK(x.material_b == y.material_b);
			CHECK(x.world_point.cell_x == y.world_point.cell_x);
			CHECK(x.world_point.cell_y == y.world_point.cell_y);
			CHECK(x.world_point.cell_z == y.world_point.cell_z);
			CHECK(bits_d(x.world_point.local_x) == bits_d(y.world_point.local_x));
			CHECK(bits_d(x.world_point.local_y) == bits_d(y.world_point.local_y));
			CHECK(bits_d(x.world_point.local_z) == bits_d(y.world_point.local_z));
			CHECK(bits_f(x.world_normal.x) == bits_f(y.world_normal.x));
			CHECK(bits_f(x.world_normal.y) == bits_f(y.world_normal.y));
			CHECK(bits_f(x.world_normal.z) == bits_f(y.world_normal.z));
			CHECK(bits_f(x.normal_impulse) == bits_f(y.normal_impulse));
			CHECK(bits_f(x.tangent_impulse) == bits_f(y.tangent_impulse));
			CHECK(bits_f(x.dissipated_energy_j) == bits_f(y.dissipated_energy_j));
			CHECK(bits_f(x.penetration_depth) == bits_f(y.penetration_depth));
			CHECK(bits_f(x.closing_speed) == bits_f(y.closing_speed));
			CHECK(x.is_sensor == y.is_sensor); CHECK(x.is_new == y.is_new);
		}
	};
	auto drain_all = [](boil::World &w, std::size_t chunk = 16384u) {
		std::vector<boil::ContactEventReport> all, buf(chunk);
		while (true) {
			const uint32_t n = w.drain_contact_events(buf);
			if (n == 0u) break;
			all.insert(all.end(), buf.begin(), buf.begin() + n);
		}
		return all;
	};
	struct SceneBodies {
		boil::BodyHandle box_hit{};
		boil::BodyHandle box_last{};
		boil::BodyHandle sensor{};
		boil::BodyHandle override_box{};
	};
	auto populate = [](boil::World &w, bool force_eager, bool with_local_substeps) -> SceneBodies {
		SceneBodies out{};
		const auto mat_a = make_mat(w, 0.55f, 0.45f, 0.0f);
		const auto mat_b = make_mat(w, 0.25f, 0.20f, 0.8f);
		const auto floor_sh = w.create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value();
		const auto box_sh = w.create_box_shape({0.5f, 0.5f, 0.5f}, 0.01f).value();
		const auto sph_sh = w.create_sphere_shape(0.35f).value();
		(void)add_body(w, floor_sh, {0.0, 0.0, 0.0}, boil::MotionType::Static, boil::Quatd::identity(), mat_a);
		// Overlapping sensor + sphere so sensor events precede solid contact events.
		boil::BodyDesc sd{}; sd.shape = box_sh; sd.motion_type = boil::MotionType::Static; sd.is_sensor = true;
		sd.position = boil::WorldPos::from_meters(-20.0, 2.0, 0.0); sd.material = mat_b;
		out.sensor = w.create_body(sd).value();
		(void)add_body(w, sph_sh, {-20.0, 2.0, 0.0}, boil::MotionType::Dynamic, boil::Quatd::identity(), mat_a, 1.0f);
		// Single connected island with >128 manifolds to exercise parallel writeback and parallel materialization.
		for (int i = 0; i < 160; ++i) {
			const int col = i % 16; const int row = i / 16;
			const boil::Vec3d p{static_cast<double>(col) * 0.995, 0.49 + static_cast<double>(row) * 0.99, 0.0};
			const auto mat = (i % 2 == 0) ? mat_a : mat_b;
			const auto bh = add_body(w, box_sh, p, boil::MotionType::Dynamic, boil::Quatd::identity(), mat, 1.0f);
			if (i == 0) out.box_hit = bh;
			if (i == 159) out.box_last = bh;
			if (i == 3) out.override_box = bh;
			if (row == 0) (void)w.set_body_velocity(bh, {1.5, -4.0, 0.0}, {0.3, 0.2, -0.1});
		}
		if (with_local_substeps) REQUIRE(w.set_body_solver_overrides(out.override_box, 0u, 0u, 2u).ok());
		if (force_eager) {
			// Far-away thermal body switches on do_thermal without affecting any scene contacts.
			const auto far_b = add_body(w, sph_sh, {5000.0, 5000.0, 5000.0}, boil::MotionType::Static, boil::Quatd::identity(), mat_a);
			boil::ThermalBodyDesc td{}; td.body = far_b; td.temperature_k = 0.0;
			REQUIRE(w.thermal_set_body(td).ok());
		}
		return out;
	};

	// 1) 1-substep lazy (parallel writeback + parallel materialize) vs eager serial reference + partial drain.
	ScopedWorld w_lazy, w_eager;
	(void)populate(*w_lazy, false, false);
	(void)populate(*w_eager, true, false);
	REQUIRE(w_lazy->step(kDt, 1u).ok());
	REQUIRE(w_eager->step(kDt, 1u).ok());
	const auto ev_eager = drain_all(*w_eager);
	const auto ev_lazy = drain_all(*w_lazy, 17u);
	REQUIRE(ev_eager.size() > 128u);
	CHECK(ev_eager.front().is_sensor);
	CHECK_FALSE(ev_eager.back().is_sensor);
	bool any_nonzero_energy = false;
	for (const auto &e : ev_eager) if (e.dissipated_energy_j > 0.0f) { any_nonzero_energy = true; break; }
	CHECK(any_nonzero_energy);
	check_events_bit_exact(ev_lazy, ev_eager);

	// 2) Body destruction & swap-remove between step() and drain_contact_events() auto-flushes exact handles/materials.
	ScopedWorld w_del, w_del_ref;
	const SceneBodies bd_del = populate(*w_del, false, false);
	(void)populate(*w_del_ref, true, false);
	REQUIRE(w_del->step(kDt, 1u).ok());
	REQUIRE(w_del_ref->step(kDt, 1u).ok());
	REQUIRE(w_del->destroy_body(bd_del.box_hit));
	REQUIRE(w_del->destroy_body(bd_del.sensor));
	const auto ev_del = drain_all(*w_del);
	const auto ev_del_ref = drain_all(*w_del_ref);
	check_events_bit_exact(ev_del, ev_del_ref);

	// 3) Pose & velocity mutation between step() and drain_contact_events() preserves post-solve snapshot.
	ScopedWorld w_mut, w_mut_ref;
	const SceneBodies bd_mut = populate(*w_mut, false, false);
	(void)populate(*w_mut_ref, true, false);
	REQUIRE(w_mut->step(kDt, 1u).ok());
	REQUIRE(w_mut_ref->step(kDt, 1u).ok());
	boil::WorldPose moved_pose{}; moved_pose.position = boil::WorldPos::from_meters(999.0, 999.0, 999.0);
	REQUIRE(w_mut->set_body_pose(bd_mut.box_hit, moved_pose, true).ok());
	REQUIRE(w_mut->set_body_velocity(bd_mut.box_last, {100.0, 200.0, 300.0}, {10.0, 20.0, 30.0}, true).ok());
	check_events_bit_exact(drain_all(*w_mut), drain_all(*w_mut_ref));

	// 4) Multi-substep (substeps=2) parallel materialize vs eager serial reference.
	ScopedWorld w_sub, w_sub_ref;
	(void)populate(*w_sub, false, false);
	(void)populate(*w_sub_ref, true, false);
	REQUIRE(w_sub->step(kDt, 2u).ok());
	REQUIRE(w_sub_ref->step(kDt, 2u).ok());
	const auto ev_sub = drain_all(*w_sub);
	REQUIRE(ev_sub.size() > 128u);
	check_events_bit_exact(ev_sub, drain_all(*w_sub_ref));

	// 5) Un-drained events from step 1 are discarded cleanly when step 2 runs.
	ScopedWorld w_skip, w_skip_ref;
	(void)populate(*w_skip, false, false);
	(void)populate(*w_skip_ref, true, false);
	REQUIRE(w_skip->step(kDt, 1u).ok());
	REQUIRE(w_skip_ref->step(kDt, 1u).ok());
	REQUIRE(w_skip->step(kDt, 1u).ok());
	REQUIRE(w_skip_ref->step(kDt, 1u).ok());
	check_events_bit_exact(drain_all(*w_skip), drain_all(*w_skip_ref));

	// 6) Island with local_substeps > 1 (eager override) preserves exact events and ordering.
	ScopedWorld w_ovr, w_ovr_ref;
	(void)populate(*w_ovr, false, true);
	(void)populate(*w_ovr_ref, true, true);
	REQUIRE(w_ovr->step(kDt, 1u).ok());
	REQUIRE(w_ovr_ref->step(kDt, 1u).ok());
	const auto ev_ovr = drain_all(*w_ovr);
	REQUIRE(ev_ovr.size() > 128u);
	check_events_bit_exact(ev_ovr, drain_all(*w_ovr_ref));
}

TEST_CASE("DoubleAuditThinWall4541CompoundEscapeBothConvexRadii") {
	using namespace boil;
	auto make_wall_mat = [](World &w) {
		MaterialDesc wm{}; wm.friction_static = 1.0f; wm.friction_kinetic = 1.0f; wm.restitution = 1.0f;
		return w.register_material(wm).value();
	};
	auto norm_q = [](double x, double y, double z, double w) noexcept {
		const double inv = 1.0 / std::sqrt(x * x + y * y + z * z + w * w);
		return Quatd{x * inv, y * inv, z * inv, w * inv};
	};
	for (const float cr : {0.0f, 0.02f}) {
		CAPTURE(cr);
		// Exact #4541 step-178 pose (Subcase 0: inward v before discrete contact; Subcase 1: outward v testing CCD promote;
		// Subcase 2: early static thin-wall stop with 73.5 rad/s rotation).
		for (int sub = 0; sub < 3; ++sub) {
			CAPTURE(sub);
			ScopedWorld w({0.0, 0.0, 0.0});
			const auto wmat = make_wall_mat(*w);
			const auto wall_sh = w->create_box_shape({50.0f, 0.2f, 50.0f}, cr).value();
			const auto cc = w->create_capsule_shape(0.5f, 0.125f).value();
			const auto cb = w->create_box_shape({0.5f, 0.125f, 0.125f}, cr).value();
			const CompoundChildDesc kids[2] = {
				{cc, {0.0f, 0.5f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}},
				{cb, {0.5f, 0.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}},
			};
			const auto cmp = w->create_compound_shape(kids).value();
			BodyDesc wd{}; wd.shape = wall_sh; wd.material = wmat;
			wd.position = WorldPos::from_meters(0.0, 50.0, 0.0); wd.motion_type = MotionType::Static;
			REQUIRE(w->create_body(wd).ok());

			BodyDesc bd{}; bd.shape = cmp; bd.material = wmat;
			bd.motion_type = MotionType::Dynamic; bd.motion_quality = MotionQuality::LinearCast;
			bd.start_active = true; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f;
			if (sub == 0 || sub == 1) {
				bd.position = WorldPos::from_meters(30.611064, 49.673500, 11.940783);
				bd.rotation = norm_q(-0.297979, -0.696551, 0.239241, 0.607280);
				bd.linear_velocity = (sub == 0) ? Vec3d{-212.439, -195.788, -264.428} : Vec3d{-212.439, 198.787, -264.428};
				bd.angular_velocity = Vec3d{53.176, -46.596, -18.684};
			} else {
				// Start clear of the thin wall (wall spans [49.8, 50.2]; capsule top is +1.125 local)
				// so both cr=0 and cr=0.02 actually exercise early CCD thin-wall stop and rot_scale < 1.
				bd.position = WorldPos::from_meters(0.0, 48.6, 0.0);
				bd.rotation = Quatd::identity();
				bd.linear_velocity = Vec3d{0.0, 250.0, 0.0};
				bd.angular_velocity = Vec3d{73.5, 0.0, 0.0};
			}
			const BodyHandle bh = w->create_body(bd).value();
			const Quatd q0 = bd.rotation;
			for (int step = 0; step < 5; ++step) {
				REQUIRE(w->step(kDt, 1u).ok());
				const WorldPose p = w->get_body_pose(bh).value();
				const Vec3d v = w->get_body_linear_velocity(bh).value();
				const double py = static_cast<double>(p.position.cell_y) * 4096.0 + p.position.local_y;
				CHECK(std::isfinite(py));
				CHECK(std::isfinite(v.y));
				CHECK(py < 50.0);
				if (sub == 2 && step == 0) {
					// Early thin-wall stop must scale rotation down from full-step (~70 deg) arc.
					const double dot_q = std::abs(q0.x * p.rotation.x + q0.y * p.rotation.y + q0.z * p.rotation.z + q0.w * p.rotation.w);
					const double angle = 2.0 * std::acos(std::clamp(dot_q, 0.0, 1.0));
					CHECK(angle < 0.35);
				}
			}
		}
	}
}

TEST_CASE("DoubleAuditUniqueNonConvexManifoldKeysAndParallelCacheWriteback") {
	using namespace boil;
	using namespace boil::geom;
	using namespace boil::matter;
	using namespace boil::spatial;

	auto check_unique_keys = [](std::span<const ContactManifold> ms) {
		std::vector<ManifoldKey> keys;
		keys.reserve(ms.size());
		for (const auto &m : ms) keys.push_back(ManifoldKey::make_canonical(m.slot_a, m.slot_b, m.sub_a, m.sub_b));
		std::sort(keys.begin(), keys.end(), [](const ManifoldKey &a, const ManifoldKey &b) {
			if (a.slot_a != b.slot_a) return a.slot_a < b.slot_a;
			if (a.slot_b != b.slot_b) return a.slot_b < b.slot_b;
			if (a.sub_a.bits != b.sub_a.bits) return a.sub_a.bits < b.sub_a.bits;
			return a.sub_b.bits < b.sub_b.bits;
		});
		for (std::size_t i = 1u; i < keys.size(); ++i) CHECK_FALSE(keys[i] == keys[i - 1u]);
	};

	ShapeStore shapes;
	BodyStore bodies;
	MaterialTable materials;
	Narrowphase np;
	core::AlignedBuffer<ContactManifold> sdf_ms, sph_ms;

	// 1) Concave corner inside a single SdfVolume brick (0, 0, 0) emits >= 2 distinct normal clusters with unique keys.
	SdfVolume sdf = SdfVolume::create(0.5f, 1.0f, math::SimdVec3(-2.0f, -2.0f, -2.0f)).value();
	(void)sdf.csg_union_box(math::SimdVec3(0.0f, -0.5f, 0.0f), math::SimdVec3(1.5f, 0.4f, 1.5f));
	(void)sdf.csg_union_box(math::SimdVec3(-0.5f, 0.5f, 0.0f), math::SimdVec3(0.4f, 1.2f, 1.5f));
	const ShapeHandle sdf_sh = shapes.add_sdf_volume(std::move(sdf)).value();
	const ShapeHandle box_sh = shapes.add_primitive(ConvexPrimitive::make_box(math::SimdVec3(0.6f, 0.6f, 0.6f), 0.0f)).value();

	BodyCreateDesc b_box{}; b_box.shape = box_sh; b_box.motion_type = matter::MotionType::Dynamic;
	b_box.position = SpacePos::from_cell_and_local(0, 0, 0, 0.25, 0.25, 0.0); b_box.mass = 1.0f;
	const uint32_t s_box = bodies.slot_of(bodies.create(b_box).value());
	BodyCreateDesc b_sdf{}; b_sdf.shape = sdf_sh; b_sdf.motion_type = matter::MotionType::Static;
	b_sdf.position = SpacePos::from_cell_and_local(0, 0, 0, 0.0, 0.0, 0.0);
	const uint32_t s_sdf = bodies.slot_of(bodies.create(b_sdf).value());
	np.collide_pair({s_box, s_sdf}, bodies, shapes, materials, sdf_ms);
	REQUIRE(sdf_ms.size() >= 2u);
	check_unique_keys(sdf_ms.span());

	// 2) SphericalTerrain steep ridge emits >= 2 distinct normal clusters with unique sub_b keys.
	SphericalHeightField shf;
	SphericalTerrainConfig stc{}; stc.base_radius_m = 20.0; stc.face_resolution = 64u;
	REQUIRE(shf.init(stc).ok());
	shf.set_elevation_fn([](math::SimdDVec3 d, void *) noexcept -> float {
		return -4.0f * static_cast<float>(std::abs(d.x()));
	}, nullptr);
	const ShapeHandle sph_sh = shapes.add_spherical_terrain(std::move(shf)).value();
	const ShapeHandle big_box_sh = shapes.add_primitive(ConvexPrimitive::make_box(math::SimdVec3(4.0f, 1.5f, 4.0f), 0.0f)).value();
	BodyCreateDesc b_big{}; b_big.shape = big_box_sh; b_big.motion_type = matter::MotionType::Dynamic;
	b_big.position = SpacePos::from_cell_and_local(0, 0, 0, 0.0, 19.2, 0.0); b_big.mass = 10.0f;
	const uint32_t s_big = bodies.slot_of(bodies.create(b_big).value());
	BodyCreateDesc b_plan{}; b_plan.shape = sph_sh; b_plan.motion_type = matter::MotionType::Static;
	b_plan.position = SpacePos::from_cell_and_local(0, 0, 0, 0.0, 0.0, 0.0);
	const uint32_t s_plan = bodies.slot_of(bodies.create(b_plan).value());
	np.collide_pair({s_big, s_plan}, bodies, shapes, materials, sph_ms);
	REQUIRE(sph_ms.size() >= 2u);
	check_unique_keys(sph_ms.span());

	// 3) Parallel direct-slot store_impulses_fast stress test across combined unique keys.
	std::vector<ContactManifold> all_ms;
	for (auto m : sdf_ms.span()) all_ms.push_back(m);
	for (auto m : sph_ms.span()) all_ms.push_back(m);
	for (uint32_t i = 0u; i < 128u; ++i) {
		ContactManifold m{};
		m.slot_a = 10u + i; m.slot_b = 500u + i; m.sub_a = SubShapeId{1u}; m.sub_b = SubShapeId{i};
		m.normal = math::SimdVec3::unit_y(); m.point_count = 1u;
		m.points[0].local_a = math::SimdVec3(0.0f, 0.0f, 0.0f);
		m.points[0].local_b = math::SimdVec3(0.0f, -0.01f, 0.0f);
		m.points[0].penetration = 0.01f; m.points[0].feature_id = 1u + i;
		all_ms.push_back(m);
	}
	ManifoldCache cache(256u);
	for (auto &m : all_ms) { m.points[0].normal_impulse = 1.0f; CHECK(cache.store_impulses_fast(m)); }
	cache.finalize_and_swap();
	substrate::JobSchedulerConfig sc{}; sc.perf_workers = 3u; sc.eff_workers = 2u;
	substrate::JobScheduler sched(sc);
	sched.set_all_core_burst(true);
	for (uint32_t round = 0u; round < 16u; ++round) {
		const float target = 10.0f + static_cast<float>(round);
		for (auto &m : all_ms) {
			(void)cache.warm_start_manifold(m);
			m.points[0].normal_impulse = target + static_cast<float>(m.sub_b.bits & 0xFu);
		}
		sched.parallel_for(static_cast<uint32_t>(all_ms.size()), 1u, [&](uint32_t b, uint32_t e) noexcept {
			for (uint32_t i = b; i < e; ++i) CHECK(cache.store_impulses_fast(all_ms[i]));
		}, substrate::JobTier::All);
		cache.finalize_and_swap();
		for (const auto &m : all_ms) {
			const auto *cm = cache.find_read(ManifoldKey::make_canonical(m.slot_a, m.slot_b, m.sub_a, m.sub_b));
			REQUIRE(cm != nullptr);
			CHECK(cm->normal_impulse[0] == doctest::Approx(target + static_cast<float>(m.sub_b.bits & 0xFu)));
		}
	}
}

TEST_CASE("DoubleAuditSimdSolverNanSafeInfLanes") {
	using namespace boil;
	using namespace boil::matter;
	using namespace boil::rigid;
	constexpr float kInf = std::numeric_limits<float>::infinity();

	std::vector<LocalSolverBody> bodies(4u);
	for (uint32_t i = 0u; i < 4u; ++i) {
		bodies[i] = LocalSolverBody{};
		bodies[i].rot = math::SimdQuat::identity();
		bodies[i].dof_mask = 63u;
		bodies[i].motion_type = static_cast<uint8_t>(matter::MotionType::Dynamic);
		bodies[i].inv_mass = (i == 0u) ? 0.0f : 1.0f;
		bodies[i].inv_inertia_diag = (i == 0u) ? math::SimdVec3::zero() : math::SimdVec3::splat(1.0f);
		bodies[i].world_inv_inertia = (i == 0u) ? math::SimdMat44::zero() : math::SimdMat44::identity();
	}
	bodies[0].motion_type = static_cast<uint8_t>(matter::MotionType::Static);
	bodies[1].vel = math::SimdVec3(0.0f, -kInf, 0.0f);
	bodies[1].omega = math::SimdVec3(0.0f, kInf, 0.0f);
	bodies[2].vel = math::SimdVec3(0.0f, -2.0f, 0.0f);

	auto make_cc = [](uint32_t a, uint32_t b, bool a_dyn, bool b_dyn, float inv_kn, float inv_ktw) {
		CompiledContactConstraint c{};
		c.local_a = a; c.local_b = b; c.a_dynamic = a_dyn ? 1u : 0u; c.b_dynamic = b_dyn ? 1u : 0u;
		c.point_count = 1u;
		c.normal[1] = 1.0f; c.tangent1[0] = 1.0f; c.tangent2[2] = 1.0f;
		c.inv_k_n[0] = inv_kn; c.normal_impulse[0] = 1.0f;
		c.friction_static = 0.5f; c.friction_kinetic = 0.5f;
		c.inv_k_twist = inv_ktw; c.twist_radius = 0.5f;
		c.u_an[1] = a_dyn ? 1.0f : 0.0f; c.u_bn[1] = b_dyn ? 1.0f : 0.0f;
		return c;
	};
	std::vector<CompiledContactConstraint> cc = {
		make_cc(0u, 1u, false, true, 0.0f, 1.0f),
		make_cc(0u, 2u, false, true, 1.0f, 1.0f),
		make_cc(1u, 3u, true, true, 0.0f, 1.0f),
		make_cc(2u, 3u, true, true, 0.5f, 1.0f),
	};
	std::vector<LargeIslandSplitter::BatchRange> batches = {{0u, 4u}};
	LargeIslandSplitter::BatchRange serial{0u, 0u};
	SimdVelPlan plan;
	solve_velocity_simd(bodies, cc, 4u, batches, serial, nullptr, substrate::JobTier::Performance, false, plan);

	CHECK(std::isfinite(cc[0].normal_impulse[0]));
	CHECK(cc[0].normal_impulse[0] == doctest::Approx(0.0f));
	CHECK(std::isfinite(cc[0].twist_impulse));
	CHECK(std::isfinite(cc[2].normal_impulse[0]));
	CHECK(cc[2].normal_impulse[0] == doctest::Approx(0.0f));
	CHECK(std::isfinite(cc[2].twist_impulse));
	CHECK(std::isfinite(cc[1].normal_impulse[0]));
	CHECK(cc[1].normal_impulse[0] > 0.0f);
	CHECK(std::isfinite(bodies[2].vel.y()));
}

TEST_CASE("DoubleAuditBoxBoxSatNeonFlushBoundaryDedup") {
	using namespace boil::geom;
	using namespace boil::math;
	const BoxDesc wall{SimdVec3(1.0f, 1.0f, 1.0f), 0.0f};
	for (const float cr : {0.0f, 0.02f}) {
		CAPTURE(cr);
		const BoxDesc a{SimdVec3(1.0f, 1.0f, 1.0f), cr};
		const BoxDesc b{SimdVec3(1.0f, 1.0f, 1.0f), cr};
		const SimdVec3 offsets[4] = {
			SimdVec3(0.0f, 1.95f, 0.0f),
			SimdVec3(1.0f, 1.95f, 0.0f),
			SimdVec3(1.0f, 1.95f, 1.0f),
			SimdVec3(0.5f, 1.95f, -1.0f),
		};
		for (const SimdVec3 off : offsets) {
			ContactPatch p{};
			const bool ok = collide_box_box_rounded_sat_neon(a, SimdMat44::identity(), b, SimdMat44::translation(off), 0.01f, p);
			REQUIRE(ok);
			REQUIRE(p.count >= 1u);
			for (uint32_t i = 0u; i < p.count; ++i) {
				for (uint32_t j = i + 1u; j < p.count; ++j) {
					CHECK((p.points_a[i] - p.points_a[j]).length_sq() > 1.0e-8f);
				}
			}
		}
		ContactPatch sharp = collide_box_box_sat_neon(wall, SimdMat44::identity(), wall, SimdMat44::translation(SimdVec3(1.0f, 1.95f, 1.0f)), 0.01f);
		REQUIRE(sharp.count >= 1u);
		for (uint32_t i = 0u; i < sharp.count; ++i) {
			for (uint32_t j = i + 1u; j < sharp.count; ++j) {
				CHECK((sharp.points_a[i] - sharp.points_a[j]).length_sq() > 1.0e-8f);
			}
		}
	}
}

TEST_CASE("DoubleAuditJobSchedulerPCoreMasterGuarantee") {
	using namespace boil::substrate;
	JobSchedulerConfig cfg{};
	cfg.perf_workers = 3u;
	cfg.eff_workers = 4u;
	JobScheduler sched(cfg);
	sched.set_all_core_burst(true);
	const std::thread::id caller_tid = std::this_thread::get_id();

	for (const uint32_t team : {4u, 8u}) {
		CAPTURE(team);
		for (uint32_t iter = 0u; iter < 200u; ++iter) {
			std::atomic<uint32_t> slot_mask{0u};
			std::atomic<uint32_t> master_ok{0u};
			std::atomic<uint32_t> worker_zero{0u};
			std::atomic<uint32_t> eff_master{0u};
			sched.parallel_for_team(team, [&](uint32_t sb, uint32_t se) noexcept {
				if (se - sb > 1u) {
					if (std::this_thread::get_id() == caller_tid) master_ok.store(1u, std::memory_order_relaxed);
					slot_mask.store((1u << team) - 1u, std::memory_order_relaxed);
					return;
				}
				slot_mask.fetch_or(1u << sb, std::memory_order_relaxed);
				if (sb == 0u) {
					if (std::this_thread::get_id() == caller_tid) master_ok.store(1u, std::memory_order_relaxed);
					if (JobScheduler::is_current_thread_eff()) eff_master.store(1u, std::memory_order_relaxed);
				} else if (std::this_thread::get_id() == caller_tid) {
					worker_zero.store(1u, std::memory_order_relaxed);
				}
			}, JobTier::All);
			CHECK(master_ok.load() == 1u);
			CHECK(worker_zero.load() == 0u);
			CHECK(eff_master.load() == 0u);
			CHECK((slot_mask.load() & 1u) == 1u);
		}
	}
	HeteroSchedulingModel hm;
	hm.record_paired_samples(std::numeric_limits<double>::infinity(), 100u, 10000.0, 100u);
	hm.record_paired_samples(10000.0, 100u, std::numeric_limits<double>::infinity(), 100u);
	CHECK(std::isfinite(hm.current_rho()));
	CHECK(std::isfinite(hm.p_ns_per_item.load(std::memory_order_relaxed)));
}

} // TEST_SUITE("AuditRegressions")

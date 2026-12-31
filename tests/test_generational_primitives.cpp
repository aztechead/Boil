// Boil Physics Engine — Generational Primitives & Extreme-Scale Proof Suite
// SPDX-License-Identifier: MIT

#if !defined(__cpp_exceptions) && !defined(__EXCEPTIONS)
#define DOCTEST_CONFIG_NO_EXCEPTIONS_BUT_WITH_ALL_ASSERTS
#endif
#include "doctest.h"

#include <boil/boil.hpp>
#include "L2_geometry/spherical_terrain.hpp"
#include "L2_geometry/triangle_mesh.hpp"
#include "L3_matter/relativity.hpp"
#include "L5_domains/fluid/fluid_surface.hpp"
#include "L5_domains/fluid/thermal_heating.hpp"
#include "L5_domains/terrain/terrain_ablation.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace {

constexpr double kDt = 1.0 / 60.0;
constexpr double kPi = boil::units::kPi;
constexpr double kC = boil::units::kSpeedOfLight;
constexpr double kG = boil::units::kGravityEarth;
constexpr double kCell = 4096.0;
constexpr double kHalfCell = 2048.0;

struct ScopedWorld {
	boil::World *w = nullptr;
	explicit ScopedWorld(boil::Vec3d g = {0.0, -kG, 0.0}, bool rel = false, double c = kC) noexcept {
		boil::WorldDesc d{};
		d.enable_metal_gpu = false; d.power_profile = boil::PowerProfile::CpuOnly;
		d.worker_threads = 2u; d.uniform_gravity = g;
		d.enable_relativity = rel; d.speed_of_light = c;
		auto r = boil::World::create(d); REQUIRE(r.ok()); w = r.value();
	}
	~ScopedWorld() noexcept { boil::World::destroy(w); }
	ScopedWorld(const ScopedWorld &) = delete;
	ScopedWorld &operator=(const ScopedWorld &) = delete;
	boil::World *operator->() const noexcept { return w; }
	boil::World &operator*() const noexcept { return *w; }
};

[[nodiscard]] double dot_d(boil::Vec3d a, boil::Vec3d b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] double vec_len(boil::Vec3d v) noexcept { return std::sqrt(dot_d(v, v)); }
[[nodiscard]] boil::Vec3d vsub(boil::Vec3d a, boil::Vec3d b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
[[nodiscard]] bool finite_v(boil::Vec3d v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
[[nodiscard]] bool finite_p(const boil::WorldPos &p) noexcept { return std::isfinite(p.local_x) && std::isfinite(p.local_y) && std::isfinite(p.local_z); }
[[nodiscard]] boil::Vec3d rot_v(boil::Quatd q, boil::Vec3d v) noexcept {
	const boil::Vec3d u{q.x, q.y, q.z}, cx{u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x};
	const double uv = dot_d(u, v), s = 2.0 * q.w, uu = dot_d(u, u);
	return {v.x * (q.w * q.w - uu) + u.x * (2.0 * uv) + cx.x * s,
		v.y * (q.w * q.w - uu) + u.y * (2.0 * uv) + cx.y * s,
		v.z * (q.w * q.w - uu) + u.z * (2.0 * uv) + cx.z * s};
}
[[nodiscard]] boil::Vec3d rot_inv(boil::Quatd q, boil::Vec3d v) noexcept { return rot_v({-q.x, -q.y, -q.z, q.w}, v); }
[[nodiscard]] boil::Quatd q_axis(boil::Vec3d a, double rad) noexcept {
	const double s = std::sin(0.5 * rad) / vec_len(a);
	return {a.x * s, a.y * s, a.z * s, std::cos(0.5 * rad)};
}
[[nodiscard]] boil::Vec3d wdiff(const boil::WorldPos &a, const boil::WorldPos &b) noexcept {
	return {boil::matter::SpacePos::diff_cells_to_double(a.cell_x, b.cell_x) * kCell + (a.local_x - b.local_x),
		boil::matter::SpacePos::diff_cells_to_double(a.cell_y, b.cell_y) * kCell + (a.local_y - b.local_y),
		boil::matter::SpacePos::diff_cells_to_double(a.cell_z, b.cell_z) * kCell + (a.local_z - b.local_z)};
}
[[nodiscard]] boil::WorldPos woffset(const boil::WorldPos &base, boil::Vec3d d) noexcept {
	boil::WorldPos p = base;
	auto norm = [](int64_t &c, double &l, double delta) noexcept {
		l += delta;
		if (l >= kHalfCell || l < -kHalfCell) {
			const auto dc = static_cast<int64_t>(std::floor((l + kHalfCell) / kCell));
			c += dc; l -= static_cast<double>(dc) * kCell;
		}
	};
	norm(p.cell_x, p.local_x, d.x); norm(p.cell_y, p.local_y, d.y); norm(p.cell_z, p.local_z, d.z);
	return p;
}
void step_n(boil::World &w, int n, uint32_t sub = 1u) noexcept { for (int i = 0; i < n; ++i) REQUIRE(w.step(kDt, sub).ok()); }
[[nodiscard]] boil::BodyHandle add_body(
	boil::World &w, boil::ShapeHandle sh, const boil::WorldPos &pos, boil::MotionType mt = boil::MotionType::Dynamic,
	float mass = 1.0f, boil::Vec3f inertia = boil::Vec3f::zero(), boil::Quatd rot = boil::Quatd::identity(),
	boil::MotionQuality mq = boil::MotionQuality::Discrete, float damp = 0.0f) noexcept {
	boil::BodyDesc bd{}; bd.shape = sh; bd.position = pos; bd.rotation = rot;
	bd.motion_type = mt; bd.motion_quality = mq; bd.mass = mass; bd.inertia_diag = inertia;
	bd.linear_damping = damp; bd.angular_damping = damp; bd.start_active = (mt != boil::MotionType::Static);
	auto r = w.create_body(bd); REQUIRE(r.ok()); return r.value();
}
[[nodiscard]] boil::BodyHandle add_sbox(boil::World &w, boil::Vec3f he, boil::Vec3d pos) noexcept {
	return add_body(w, w.create_box_shape(he, 0.0f).value(), boil::WorldPos::from_vec3d(pos), boil::MotionType::Static, 0.0f);
}
[[nodiscard]] double body_ke(boil::World &w, boil::BodyHandle h, double m, boil::Vec3d diag_i) noexcept {
	const auto q = w.get_body_pose(h).value().rotation;
	const auto v = w.get_body_linear_velocity(h).value();
	const auto wl = rot_inv(q, w.get_body_angular_velocity(h).value());
	return 0.5 * m * dot_d(v, v) + 0.5 * (diag_i.x * wl.x * wl.x + diag_i.y * wl.y * wl.y + diag_i.z * wl.z * wl.z);
}
[[nodiscard]] bool ray_hits_aabb(const boil::geom::Ray3f &ray, const boil::geom::LocalBounds &b, float &out_t) noexcept {
	float tmin = 0.0f, tmax = ray.max_t;
	for (uint32_t a = 0u; a < 3u; ++a) {
		const float o = ray.origin[a], d = ray.direction[a];
		if (std::abs(d) <= 1.0e-12f) { if (o < b.min[a] || o > b.max[a]) return false; }
		else {
			const float inv = 1.0f / d;
			float t0 = (b.min[a] - o) * inv, t1 = (b.max[a] - o) * inv;
			if (t0 > t1) std::swap(t0, t1);
			tmin = std::max(tmin, t0); tmax = std::min(tmax, t1);
			if (tmin > tmax) return false;
		}
	}
	out_t = tmin; return true;
}
/// 28-part modular spacecraft hull compact along X (|x| <= 3.1 m) for clean 30 m flybys along Y.
[[nodiscard]] boil::ShapeHandle make_orbital_hull(boil::World &w) noexcept {
	const auto spine = w.create_box_shape({1.5f, 1.5f, 4.0f}, 0.02f).value();
	const auto nose = w.create_box_shape({1.0f, 1.0f, 1.5f}, 0.02f).value();
	const auto tip = w.create_sphere_shape(0.8f).value();
	const auto bell = w.create_cylinder_shape(1.2f, 0.55f, 0.02f).value();
	const auto bay = w.create_box_shape({1.4f, 1.7f, 2.5f}, 0.02f).value();
	const auto panel = w.create_box_shape({0.25f, 1.4f, 2.2f}, 0.02f).value();
	const auto pod = w.create_box_shape({0.7f, 0.7f, 1.4f}, 0.02f).value();
	const auto boom = w.create_box_shape({0.3f, 0.6f, 0.6f}, 0.02f).value();
	std::vector<boil::CompoundChildDesc> ch; ch.reserve(28u);
	for (float z : {-12.0f, -4.0f, 4.0f, 12.0f}) ch.push_back({spine, {0, 0, z}, boil::Quatf::identity(), {1, 1, 1}});
	ch.push_back({nose, {0, 0, 17.5f}, boil::Quatf::identity(), {1, 1, 1}});
	ch.push_back({tip, {0, 0, 19.6f}, boil::Quatf::identity(), {1, 1, 1}});
	for (float x : {-1.1f, 1.1f}) for (float y : {-1.1f, 1.1f}) ch.push_back({bell, {x, y, -17.2f}, boil::Quatf::identity(), {1, 1, 1}});
	for (float y : {-3.2f, 3.2f}) for (float z : {-3.5f, 3.5f}) ch.push_back({bay, {0, y, z}, boil::Quatf::identity(), {1, 1, 1}});
	for (float s : {-1.0f, 1.0f}) for (float y : {6.8f, 9.8f, 12.8f}) ch.push_back({panel, {0, s * y, 0}, boil::Quatf::identity(), {1, 1, 1}});
	for (float x : {-2.4f, 2.4f}) for (float z : {-5.0f, 5.0f}) ch.push_back({pod, {x, 0, z}, boil::Quatf::identity(), {1, 1, 1}});
	for (float y : {-14.8f, 14.8f}) for (float z : {-1.0f, 1.0f}) ch.push_back({boom, {0, y, z}, boil::Quatf::identity(), {1, 1, 1}});
	REQUIRE(ch.size() == 28u);
	auto r = w.create_compound_shape(ch); REQUIRE(r.ok()); return r.value();
}
[[nodiscard]] double sphere_solid_angle(uint32_t ix, uint32_t iy, uint32_t res) noexcept {
	const double inv_n = 1.0 / static_cast<double>(res - 1u), qpi = 0.25 * kPi, hpi = 0.5 * kPi;
	const double sx = std::tan((2.0 * static_cast<double>(ix) * inv_n - 1.0) * qpi);
	const double ty = std::tan((2.0 * static_cast<double>(iy) * inv_n - 1.0) * qpi);
	const double d = 1.0 + sx * sx + ty * ty;
	const double wu = (ix == 0u || ix + 1u == res) ? 0.5 : 1.0, wv = (iy == 0u || iy + 1u == res) ? 0.5 : 1.0;
	return ((hpi * hpi) * (1.0 + sx * sx) * (1.0 + ty * ty) / (d * std::sqrt(d))) * inv_n * inv_n * wu * wv;
}
[[nodiscard]] boil::WheelDesc make_wheel(boil::Vec3f a, bool steer, float width) noexcept {
	boil::WheelDesc wd{}; wd.local_attach = a; wd.min_len = 0.15f; wd.max_len = 0.55f;
	wd.spring_k = 28000.0f; wd.damper_c = 4200.0f; wd.bump_stop_k = 120000.0f;
	wd.wheel_radius = 0.35f; wd.contact_width = width; wd.wheel_inertia = 1.4f;
	wd.max_steer_rad = 0.55f; wd.max_brake_torque = 3500.0f; wd.grip_long = 1.2f; wd.grip_lat = 1.2f;
	wd.is_driven = true; wd.is_steerable = steer; return wd;
}

} // namespace

TEST_SUITE("GenerationalPrimitives") {

TEST_CASE("ScaleFreeOneMillionPartModularHullProof") {
	using Clock = std::chrono::steady_clock;
	constexpr uint32_t kDim = 100u, kTotal = kDim * kDim * kDim;
	constexpr float kHalf = 0.45f; // 0.1 m gaps make neighbor hit/miss checks unambiguous

	std::vector<boil::geom::CompoundChild> parts(kTotal);
	for (uint32_t z = 0u; z < kDim; ++z)
		for (uint32_t y = 0u; y < kDim; ++y)
			for (uint32_t x = 0u; x < kDim; ++x) {
				const uint32_t idx = (z * kDim + y) * kDim + x;
				const boil::math::SimdVec3 c(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
				const boil::math::SimdVec3 he(kHalf, kHalf, kHalf);
				parts[idx] = {boil::ShapeHandle::invalid(), c, boil::math::SimdQuat::identity(), {1, 1, 1}, {c - he, c + he}};
			}

	const auto t0 = Clock::now();
	auto built = boil::geom::CompoundLayout::build(parts);
	const auto t1 = Clock::now();
	REQUIRE(built.ok());
	boil::geom::CompoundLayout layout = std::move(built.value());
	REQUIRE(layout.child_count() == kTotal);
	REQUIRE(layout.active_child_count() == kTotal);
	parts.clear(); parts.shrink_to_fit();

	const auto box_at = [&](uint32_t idx, float he) noexcept {
		const auto c = layout.child(idx).child_bounds.center();
		return boil::geom::LocalBounds{c - boil::math::SimdVec3::splat(he), c + boil::math::SimdVec3::splat(he)};
	};
	const auto aabb_has = [&](uint32_t idx) noexcept {
		bool found = false;
		layout.query_aabb(box_at(idx, 0.1f), [&](uint32_t hit) noexcept { if (hit == idx) { found = true; return false; } return true; });
		return found;
	};
	const auto ray_hit_local = [&](const boil::geom::Ray3f &ray) noexcept {
		uint32_t best = boil::kInvalidIndex;
		layout.query_ray(ray, [&](uint32_t idx, float &io_best_t) noexcept {
			float t = 0.0f;
			if (ray_hits_aabb(ray, layout.child(idx).child_bounds, t) && t < io_best_t) { io_best_t = t; best = idx; }
		});
		return best;
	};

	const auto ta0 = Clock::now();
	uint32_t aabb_hits = 0u;
	for (uint32_t i = 0u; i < 64u; ++i)
		layout.query_aabb(box_at((i * 15485u) % kTotal, 0.1f), [&](uint32_t) noexcept { ++aabb_hits; });
	const auto ta1 = Clock::now();
	CHECK(aabb_hits >= 64u);

	const boil::geom::Ray3f cross_ray{{-5.0f, 50.0f, 50.0f}, {1.0f, 0.0f, 0.0f}, 200.0f};
	const auto tr0 = Clock::now();
	const uint32_t cross_hit = ray_hit_local(cross_ray);
	const auto tr1 = Clock::now();
	CHECK(cross_hit == (50u * kDim + 50u) * kDim);

	const std::array<uint32_t, 10> toggled = {0u, 1234u, 50505u, 123456u, 333333u, 500000u, 654321u, 777777u, 888888u, 999999u};
	const auto tt0 = Clock::now();
	for (uint32_t idx : toggled) REQUIRE(layout.set_child_enabled(idx, false).ok());
	const auto tt1 = Clock::now();
	CHECK(layout.active_child_count() == kTotal - 10u);

	for (uint32_t idx : toggled) {
		CHECK_FALSE(aabb_has(idx));
		const auto c = layout.child(idx).child_bounds.center();
		CHECK(ray_hit_local({c + boil::math::SimdVec3(0, 0.52f, 0), {0, -1, 0}, 0.5f}) == boil::kInvalidIndex);
	}
	CHECK(aabb_has(500001u));
	const auto adj = layout.child(500001u).child_bounds.center();
	CHECK(ray_hit_local({adj + boil::math::SimdVec3(0, 0.52f, 0), {0, -1, 0}, 0.5f}) == 500001u);

	for (uint32_t idx : toggled) REQUIRE(layout.set_child_enabled(idx, true).ok());
	CHECK(layout.active_child_count() == kTotal);
	for (uint32_t idx : toggled) {
		CHECK(aabb_has(idx));
		const auto c = layout.child(idx).child_bounds.center();
		CHECK(ray_hit_local({c + boil::math::SimdVec3(0, 0.52f, 0), {0, -1, 0}, 0.5f}) == idx);
	}
	std::printf("[Boil 1M-Hull] build=%.2f ms | aabb_query=%.2f us | ray_query=%.2f us | toggle_refit=%.2f us\n",
		std::chrono::duration<double, std::milli>(t1 - t0).count(),
		std::chrono::duration<double, std::micro>(ta1 - ta0).count() / 64.0,
		std::chrono::duration<double, std::micro>(tr1 - tr0).count(),
		std::chrono::duration<double, std::micro>(tt1 - tt0).count() / static_cast<double>(toggled.size()));

	// IncrementalMassAccumulator add/remove parity vs brute-force FP64 parallel-axis (M, COM, I).
	struct MassPart { double m; boil::math::SimdDVec3 p, d; boil::math::DQuat q; };
	std::array<MassPart, 12> mp{};
	boil::geom::IncrementalMassAccumulator acc;
	auto to_mat = [](const boil::math::SimdDVec3 &d) noexcept {
		return boil::math::SimdMat44({static_cast<float>(d.x()), 0, 0, 0}, {0, static_cast<float>(d.y()), 0, 0},
			{0, 0, static_cast<float>(d.z()), 0}, {0, 0, 0, 1});
	};
	for (uint32_t i = 0u; i < 12u; ++i) {
		const double fi = static_cast<double>(i);
		mp[i] = {15.0 + 7.5 * fi, {fi * 0.7 - 3.5, std::sin(fi) * 2.5, std::cos(fi) * 1.9},
			{2.0 + fi, 3.0 + 0.5 * fi, 4.0 + 0.25 * fi},
			boil::math::DQuat::from_axis_angle({1.0, 2.0, -1.0}, 0.31 * fi)};
		acc.add_part(mp[i].m, mp[i].p, to_mat(mp[i].d), mp[i].q);
	}
	for (uint32_t idx : {2u, 6u, 10u}) acc.remove_part(mp[idx].m, mp[idx].p, to_mat(mp[idx].d), mp[idx].q);
	const auto got = acc.finalize();
	double bm = 0.0, bi[3][3] = {};
	boil::math::SimdDVec3 bcom = boil::math::SimdDVec3::zero();
	for (uint32_t i = 0u; i < 12u; ++i) if (i != 2u && i != 6u && i != 10u) { bm += mp[i].m; bcom += mp[i].p * mp[i].m; }
	bcom /= bm;
	for (uint32_t i = 0u; i < 12u; ++i) {
		if (i == 2u || i == 6u || i == 10u) continue;
		const auto rm = boil::math::SimdDMat44::from_rotation_translation(mp[i].q, boil::math::SimdDVec3::zero());
		const double r[3][3] = {{rm.c[0].x(), rm.c[1].x(), rm.c[2].x()}, {rm.c[0].y(), rm.c[1].y(), rm.c[2].y()}, {rm.c[0].z(), rm.c[1].z(), rm.c[2].z()}};
		const double dd[3] = {mp[i].d.x(), mp[i].d.y(), mp[i].d.z()};
		const auto dv = mp[i].p - bcom; const double d[3] = {dv.x(), dv.y(), dv.z()}, d2 = dv.length_sq();
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) {
				double s = 0.0;
				for (int k = 0; k < 3; ++k) s += r[a][k] * dd[k] * r[b][k];
				bi[a][b] += s + mp[i].m * ((a == b ? d2 : 0.0) - d[a] * d[b]);
			}
	}
	CHECK(std::abs(static_cast<double>(got.mass) - bm) / bm < 1.0e-6);
	CHECK(std::abs(static_cast<double>(got.center_of_mass.x()) - bcom.x()) < 1.0e-6);
	CHECK(std::abs(static_cast<double>(got.center_of_mass.y()) - bcom.y()) < 1.0e-6);
	CHECK(std::abs(static_cast<double>(got.center_of_mass.z()) - bcom.z()) < 1.0e-6);
	for (int a = 0; a < 3; ++a)
		for (int b = 0; b < 3; ++b)
			CHECK(std::abs(static_cast<double>(got.inertia.c[b][static_cast<uint32_t>(a)]) - bi[a][b]) / std::max(1.0, std::abs(bi[a][b])) < 1.0e-6);
}

TEST_CASE("OrbitalComplexHullVsLightSpeedComplexHullProof") {
	constexpr double kMu = 3.986004418e14, kRPlanet = 6.371e6, kROrbit = 7.0e6, kShipMass = 10000.0;
	const double v_orb = std::sqrt(kMu / kROrbit), v_rel = 0.99 * kC, half_sweep = 0.5 * v_rel * kDt;
	const boil::WorldPos planet_c = boil::WorldPos::from_cell_local(1'000'000, 0, 0, 0.0, 0.0, 0.0);

	auto run_orbital = [&](double flyby_x) {
		ScopedWorld w(boil::Vec3d::zero());
		boil::GravitySourceDesc gs{}; gs.center = planet_c; gs.mu_gm = kMu; gs.surface_radius = kRPlanet;
		REQUIRE(w->add_gravity_source(gs).ok());
		const auto hull = make_orbital_hull(*w);
		REQUIRE(w->set_compound_child_enabled(hull, 0u, false).ok());
		REQUIRE(w->set_compound_child_enabled(hull, 0u, true).ok());
		const boil::WorldPos a0 = woffset(planet_c, {kROrbit, 0.0, 0.0});
		const boil::WorldPos mid_a = woffset(planet_c, {kROrbit, 0.0, 0.5 * v_orb * kDt});
		const boil::WorldPos b0 = woffset(mid_a, {flyby_x, -half_sweep, 0.0});
		const auto ship_a = add_body(*w, hull, a0, boil::MotionType::Dynamic, static_cast<float>(kShipMass), {}, boil::Quatd::identity(), boil::MotionQuality::LinearCast);
		const auto ship_b = add_body(*w, hull, b0, boil::MotionType::Dynamic, static_cast<float>(kShipMass), {}, boil::Quatd::identity(), boil::MotionQuality::LinearCast);
		REQUIRE(w->set_body_velocity(ship_a, {0.0, 0.0, v_orb}, boil::Vec3d::zero()).ok());
		REQUIRE(w->set_body_velocity(ship_b, {0.0, v_rel, 0.0}, boil::Vec3d::zero()).ok());
		REQUIRE(w->step(kDt, 1u).ok());
		struct Res { boil::WorldPos pa, pb, ma; boil::Vec3d va, vb; };
		return Res{w->get_body_pose(ship_a).value().position, w->get_body_pose(ship_b).value().position,
			mid_a, w->get_body_linear_velocity(ship_a).value(), w->get_body_linear_velocity(ship_b).value()};
	};

	// Subtest A: 30 m clear 0.99c flyby leaves Ship A undisturbed on its circular orbit.
	{
		const auto r = run_orbital(30.0);
		REQUIRE(finite_p(r.pa)); REQUIRE(finite_p(r.pb)); REQUIRE(finite_v(r.va)); REQUIRE(finite_v(r.vb));
		const boil::Vec3d rel_b = wdiff(r.pb, r.ma);
		CHECK(rel_b.y > 0.99 * half_sweep); CHECK(rel_b.y < 1.01 * half_sweep);
		CHECK(vec_len(r.vb) == doctest::Approx(v_rel).epsilon(1.0e-3));
		CHECK(std::abs(vec_len(wdiff(r.pa, planet_c)) - kROrbit) < 10.0);
		CHECK(std::abs(vec_len(r.va) - v_orb) < 1.0);
	}
	// Subtest B: Direct 0.99c intercept of two complex BVH4 compound hulls in orbit.
	{
		const auto r = run_orbital(0.0);
		REQUIRE(finite_p(r.pa)); REQUIRE(finite_p(r.pb)); REQUIRE(finite_v(r.va)); REQUIRE(finite_v(r.vb));
		CHECK(vec_len(vsub(r.va, {0.0, 0.0, v_orb})) > 1.0e6);
		CHECK(vec_len(r.vb) < 0.9 * v_rel);
		const boil::Vec3d p0{0.0, kShipMass * v_rel, kShipMass * v_orb};
		const boil::Vec3d p1{kShipMass * (r.va.x + r.vb.x), kShipMass * (r.va.y + r.vb.y), kShipMass * (r.va.z + r.vb.z)};
		CHECK(vec_len(vsub(p1, p0)) / vec_len(p0) < 1.0e-3);
	}
	// Subtest C: Special relativity speed-of-light cap, Lorentz gamma, and proper time dilation.
	{
		ScopedWorld w(boil::Vec3d::zero(), true, kC);
		const auto h = add_body(*w, w->create_sphere_shape(0.5f).value(), boil::WorldPos::from_meters(0, 0, 0));
		constexpr double kAccel = 1.0e8; constexpr int kSteps = 600;
		for (int i = 0; i < kSteps; ++i) { REQUIRE(w->apply_force(h, {kAccel, 0.0, 0.0}).ok()); REQUIRE(w->step(kDt, 1u).ok()); }
		const auto v = w->get_body_linear_velocity(h).value();
		const double spd = vec_len(v);
		CHECK(spd > 0.95 * kC); CHECK(spd < kC);
		CHECK(boil::matter::relativity::lorentz_gamma({v.x, v.y, v.z}, kC) == doctest::Approx(1.0 / std::sqrt(1.0 - (spd / kC) * (spd / kC))).epsilon(1.0e-6));
		const double t_coord = static_cast<double>(kSteps) * kDt;
		const auto tau = w->get_body_proper_time(h);
		REQUIRE(tau.ok());
		CHECK(tau.value() < t_coord);
		CHECK(tau.value() == doctest::Approx((kC / kAccel) * std::asinh(kAccel * t_coord / kC)).epsilon(0.02));
	}
}

TEST_CASE("AsteroidSphericalPlanetImpactAndAblationProof") {
	constexpr double kR = 6'371'000.0, kAstR = 5'000.0, kAstV = 20'000.0, kRho = 2'700.0;
	constexpr uint32_t kRes = 32u;
	boil::geom::SphericalHeightField planet;
	boil::geom::SphericalTerrainConfig tc{}; tc.base_radius_m = kR; tc.face_resolution = kRes; tc.max_relief_m = 100'000.0f;
	REQUIRE(planet.init(tc).ok());

	const boil::math::SimdDVec3 corner = boil::math::SimdDVec3(1.0, 1.0, 1.0).normalized();
	for (const auto dir : {boil::math::SimdDVec3::unit_y(), boil::math::SimdDVec3::unit_x(), corner}) {
		const auto hit = planet.ray_cast(dir * (kR + 100'000.0), -dir, 200'000.0);
		REQUIRE(hit.hit);
		CHECK(std::abs(hit.distance - 100'000.0) < 1.0e-3);
		CHECK(std::abs(hit.point.length() - kR) < 1.0e-3);
	}

	const double m_ast = (4.0 / 3.0) * kPi * kAstR * kAstR * kAstR * kRho, ke_impact = 0.5 * m_ast * kAstV * kAstV;
	boil::terrain::AblationConfig cfg{};
	boil::terrain::AblationInput in{};
	in.impact_world_pos = boil::matter::SpacePos::from_dvec3(corner * kR);
	in.surface_normal = corner; in.impactor_velocity = corner * (-kAstV);
	in.impactor_mass_kg = m_ast; in.impactor_radius_m = kAstR; in.deterministic_seed = 42u;
	std::array<boil::matter::EjectaSpawn, 24> ejecta{};
	const auto res = boil::terrain::KineticAblationModel::evaluate_impact(cfg, in, ejecta);
	CHECK(res.crater_radius_m > 0.0); CHECK(res.crater_depth_m > 0.0);
	CHECK(res.ejecta_count >= 16u); CHECK(res.ejecta_total_ke_j <= 0.15 * ke_impact + 1.0);
	boil::math::SimdDVec3 p_sum = boil::math::SimdDVec3::zero();
	for (uint32_t k = 0u; k < res.ejecta_count; ++k) p_sum += ejecta[k].velocity * static_cast<double>(ejecta[k].mass);
	CHECK((res.recoil_impulse_ns + p_sum).length() <= 1.0e-10 * p_sum.length() + 1.0e-6);

	const auto cr = planet.carve_crater(corner, res.crater_radius_m, res.crater_depth_m, 0.25, 0.0);
	CHECK(cr.modified_vertices > 0u); CHECK(cr.excavated_volume_m3 > 0.0); CHECK(planet.sample_elevation(corner) < 0.0);
	const float e0 = planet.face_vertex_elevation(0u, 0u, kRes - 1u);
	CHECK(e0 == doctest::Approx(planet.face_vertex_elevation(2u, kRes - 1u, 0u)).epsilon(1.0e-6));
	CHECK(e0 == doctest::Approx(planet.face_vertex_elevation(4u, kRes - 1u, kRes - 1u)).epsilon(1.0e-6));

	double net_vol = 0.0;
	for (uint32_t face = 0u; face < 6u; ++face)
		for (uint32_t iy = 0u; iy < kRes; ++iy)
			for (uint32_t ix = 0u; ix < kRes; ++ix) {
				const double h = static_cast<double>(planet.face_vertex_elevation(face, ix, iy));
				if (h != 0.0) net_vol += sphere_solid_angle(ix, iy, kRes) * h * (kR * kR + kR * h + (h * h) / 3.0);
			}
	CHECK(std::abs(net_vol) / cr.excavated_volume_m3 < 1.0e-5);
}

TEST_CASE("SchematicPerfectAircraftAcrossDensityAtmospheresProof") {
	auto make_craft = [&](boil::World &w, boil::Quatd rot, boil::Vec3d vel) {
		const auto h = add_body(w, w.create_box_shape({2.0f, 0.4f, 0.8f}, 0.02f).value(),
			boil::WorldPos::from_meters(0, 100, 0), boil::MotionType::Dynamic, 1000.0f, {1200.0f, 2800.0f, 2000.0f}, rot);
		REQUIRE(w.set_body_velocity(h, vel, boil::Vec3d::zero()).ok());
		auto reg = [&](boil::Vec3f cp, boil::Vec3f n, float area, float ar, float e, float eff, float chord) {
			boil::AeroSurfaceDesc s{}; s.body = h; s.local_cp = cp; s.local_normal = n; s.local_chord = {1, 0, 0};
			s.area = area; s.aspect_ratio = ar; s.oswald_efficiency = e; s.control_effectiveness = eff; s.chord_len = chord;
			REQUIRE(w.add_aero_surface(s).ok());
		};
		reg({0, 0, 0}, {0, 1, 0}, 16.0f, 8.0f, 0.85f, 0.0f, 1.4f);        // 0: main wing
		reg({-4.0f, 0.2f, 0}, {0, 1, 0}, 3.2f, 5.0f, 0.82f, 0.7f, 0.8f);  // 1: elevator
		reg({-4.2f, 1.0f, 0}, {0, 0, 1}, 2.0f, 3.0f, 0.80f, 0.6f, 0.8f);  // 2: rudder
		reg({3.5f, 0, 0}, {0, 1, 0}, 1.0f, 4.0f, 0.80f, 0.0f, 0.5f);      // 3: canard
		return h;
	};

	const std::array<double, 3> rhos = {0.02, 1.225, 65.0};
	std::array<double, 3> vy_lift{};
	const boil::Quatd pitch_up = q_axis({0.0, 0.0, 1.0}, boil::units::deg_to_rad(5.0));
	for (size_t i = 0u; i < 3u; ++i) {
		ScopedWorld w(boil::Vec3d::zero());
		boil::AtmosphereDesc ad{}; ad.sea_level_density = rhos[i]; ad.scale_height = 8500.0;
		REQUIRE(w->set_atmosphere(ad).ok());
		const auto air = w->sample_air(boil::WorldPos::from_meters(0, 0, 0));
		CHECK(air.density == doctest::Approx(static_cast<float>(rhos[i])).epsilon(1.0e-3));
		CHECK(air.temperature_k > 200.0f); CHECK(air.speed_of_sound > 200.0f);
		const auto h = make_craft(*w, pitch_up, {15.0 * std::sqrt(1.225 / rhos[i]), 0.0, 0.0});
		REQUIRE(w->step(kDt, 1u).ok());
		vy_lift[i] = w->get_body_linear_velocity(h).value().y;
		CHECK(vy_lift[i] > 0.02);
	}
	CHECK(vy_lift[0] == doctest::Approx(vy_lift[1]).epsilon(0.10));
	CHECK(vy_lift[2] == doctest::Approx(vy_lift[1]).epsilon(0.10));

	auto test_elev = [&](float defl) {
		ScopedWorld w(boil::Vec3d::zero());
		boil::AtmosphereDesc ad{}; ad.sea_level_density = 1.225; REQUIRE(w->set_atmosphere(ad).ok());
		const auto h = make_craft(*w, boil::Quatd::identity(), {60.0, 0.0, 0.0});
		REQUIRE(w->set_aero_surface_deflection(1u, defl).ok());
		REQUIRE(w->step(kDt, 1u).ok());
		return w->get_body_angular_velocity(h).value().z;
	};
	const double wz_pos = test_elev(0.2f), wz_neg = test_elev(-0.2f);
	CHECK(wz_pos * wz_neg < 0.0); CHECK(std::abs(wz_pos) > 0.01); CHECK(std::abs(wz_neg) > 0.01);

	boil::fluid::FluidSurfaceSpec spec{};
	spec.area = 16.0f; spec.aspect_ratio = 8.0f; spec.oswald_efficiency = 0.85f; spec.chord_len = 1.4f;
	const boil::math::SimdVec3 inv_i(1.0f / 1200.0f, 1.0f / 2800.0f, 1.0f / 2000.0f);
	const auto ev_sub = boil::fluid::evaluate_fluid_surface(spec, boil::math::DQuat::identity(), {0.3 * 340.3, 0, 0}, {}, {}, 1.225, 340.3, 1.0e-3, inv_i, kDt);
	const auto ev_tr = boil::fluid::evaluate_fluid_surface(spec, boil::math::DQuat::identity(), {1.05 * 340.3, 0, 0}, {}, {}, 1.225, 340.3, 1.0e-3, inv_i, kDt);
	CHECK(ev_tr.cd > ev_sub.cd + 0.05f);
	for (double rho : rhos)
		for (double spd : {50.0, 200.0, 1000.0}) {
			const boil::math::SimdDVec3 v0(spd, -0.1 * spd, 0.05 * spd), w0(0.5, -0.3, 0.8);
			const auto ev = boil::fluid::evaluate_fluid_surface(spec, boil::math::DQuat::identity(), v0, w0, {}, rho, 340.3, 1.0e-3, inv_i, kDt);
			const auto v1 = v0 + ev.force_world * (kDt * 1.0e-3);
			const auto w1 = w0 + boil::math::SimdDVec3(ev.torque_world.x() * inv_i.x(), ev.torque_world.y() * inv_i.y(), ev.torque_world.z() * inv_i.z()) * kDt;
			const double ke0 = 500.0 * v0.length_sq() + 0.5 * (1200.0 * w0.x() * w0.x() + 2800.0 * w0.y() * w0.y() + 2000.0 * w0.z() * w0.z());
			const double ke1 = 500.0 * v1.length_sq() + 0.5 * (1200.0 * w1.x() * w1.x() + 2800.0 * w1.y() * w1.y() + 2000.0 * w1.z() * w1.z());
			CHECK(ke1 <= ke0 * (1.0 + 1.0e-12));
		}
}

TEST_CASE("SubmarineBallastDivePlanesAddedMassAndPressureProof") {
	constexpr double kRhoSea = boil::units::kSeaWaterDensity;
	ScopedWorld w({0.0, -kG, 0.0});
	boil::WaterDesc wd{}; wd.origin = boil::WorldPos::from_meters(0, 0, 0); wd.cell_size = 4.0f;
	wd.dim_x = 64u; wd.dim_y = 64u; wd.dim_z = 64u; wd.surface_y = 0.0f; wd.rest_depth = 200.0f;
	wd.density = static_cast<float>(kRhoSea); wd.viscosity = 0.01f; wd.enable_3d_gpu = false;
	const auto water = w->create_water_volume(wd).value();

	CHECK(w->sample_water(water, boil::WorldPos::from_meters(0, 0, 0)).value().pressure_pa == doctest::Approx(101325.0).epsilon(1.0e-3));
	CHECK(w->sample_water(water, boil::WorldPos::from_meters(0, -100, 0)).value().pressure_pa == doctest::Approx(101325.0 + kRhoSea * kG * 100.0).epsilon(0.01));

	const auto sub_sh = w->create_box_shape({4.0f, 1.0f, 1.25f}, 0.02f).value();
	const auto sub_neu = add_body(*w, sub_sh, boil::WorldPos::from_meters(0, -40, 0), boil::MotionType::Dynamic, 9500.0f, {15000.0f, 45000.0f, 45000.0f});
	REQUIRE(w->set_body_buoyancy_params(water, sub_neu, 10.0f, 750.0f).ok());
	step_n(*w, 60);
	CHECK(std::abs(w->get_body_pose(sub_neu).value().position.local_y + 40.0) < 0.05);

	auto mk_sub = [&](double z) {
		const auto sub = add_body(*w, sub_sh, boil::WorldPos::from_meters(0, -40, z), boil::MotionType::Dynamic, 9500.0f, {15000.0f, 45000.0f, 45000.0f});
		REQUIRE(w->set_body_buoyancy_params(water, sub, 10.0f, 750.0f).ok());
		REQUIRE(w->set_body_velocity(sub, {5.0, 0.0, 0.0}, boil::Vec3d::zero()).ok());
		boil::AeroSurfaceDesc hs{}; hs.body = sub; hs.local_cp = {2.0f, 0.0f, 0.0f};
		hs.local_normal = {0.0f, 1.0f, 0.0f}; hs.local_chord = {1.0f, 0.0f, 0.0f};
		hs.area = 0.6f; hs.control_effectiveness = 0.8f; hs.chord_len = 0.5f;
		REQUIRE(w->add_hydro_surface(water, hs).ok());
		return sub;
	};
	const auto sub_dive = mk_sub(-20.0), sub_rise = mk_sub(20.0);
	REQUIRE(w->set_hydro_surface_deflection(water, 0u, -0.20f).ok());
	REQUIRE(w->set_hydro_surface_deflection(water, 1u, 0.20f).ok());
	step_n(*w, 20);
	CHECK(w->get_body_pose(sub_dive).value().position.local_y < -40.01);
	CHECK(w->get_body_linear_velocity(sub_dive).value().y < 0.0);
	CHECK(w->get_body_pose(sub_rise).value().position.local_y > -39.99);
	CHECK(w->get_body_linear_velocity(sub_rise).value().y > 0.0);
	CHECK(w->get_body_angular_velocity(sub_rise).value().z > 0.0);
	CHECK(w->get_body_angular_velocity(sub_dive).value().z < 0.0);

	const float r_unit = static_cast<float>(std::cbrt(3.0 / (4.0 * kPi)));
	const float m_add = static_cast<float>(0.5 * kRhoSea);
	const auto sph = add_body(*w, w->create_sphere_shape(r_unit).value(), boil::WorldPos::from_meters(30, -20, 0),
		boil::MotionType::Dynamic, static_cast<float>(2.0 * kRhoSea));
	REQUIRE(w->set_body_buoyancy_params(water, sph, 1.0f, 0.0f, {}, {m_add, m_add, m_add}).ok());
	REQUIRE(w->step(kDt, 1u).ok());
	CHECK((w->get_body_linear_velocity(sph).value().y / kDt) == doctest::Approx(-0.4 * kG).epsilon(0.02));
}

TEST_CASE("AtmosphericSuttonGravesHeatingAndAblationProof") {
	boil::fluid::ThermalHeatingConfig cfg{};
	cfg.ablation_temp_k = 1800.0f; cfg.nose_radius_m = 1.0f; cfg.exposed_area_m2 = 2.0f; cfg.enable_ablation = true;
	const auto q_base = boil::fluid::evaluate_atmospheric_heating(cfg, 1.0e-4, 2500.0, 320.0, 220.0f, 0.05, 0u);
	const auto q_2v = boil::fluid::evaluate_atmospheric_heating(cfg, 1.0e-4, 5000.0, 320.0, 220.0f, 0.05, 0u);
	const auto q_4rho = boil::fluid::evaluate_atmospheric_heating(cfg, 4.0e-4, 2500.0, 320.0, 220.0f, 0.05, 0u);
	boil::fluid::ThermalHeatingConfig cfg_4r = cfg; cfg_4r.nose_radius_m = 4.0f;
	const auto q_4rn = boil::fluid::evaluate_atmospheric_heating(cfg_4r, 1.0e-4, 2500.0, 320.0, 220.0f, 0.05, 0u);
	CHECK(q_2v.heat_flux_w_m2 == doctest::Approx(8.0f * q_base.heat_flux_w_m2).epsilon(1.0e-5));
	CHECK(q_4rho.heat_flux_w_m2 == doctest::Approx(2.0f * q_base.heat_flux_w_m2).epsilon(1.0e-5));
	CHECK(q_4rn.heat_flux_w_m2 == doctest::Approx(0.5f * q_base.heat_flux_w_m2).epsilon(1.0e-5));

	float temp_k = 293.15f; double total_ablated = 0.0;
	for (int i = 0; i < 500; ++i) {
		const auto tl = boil::fluid::evaluate_atmospheric_heating(cfg, 1.0e-3, 7800.0, 320.0, temp_k, 0.05, 0u);
		CHECK(tl.surface_temp_k >= temp_k - 1.0e-3f);
		CHECK(tl.surface_temp_k <= cfg.ablation_temp_k + 0.1f);
		temp_k = tl.surface_temp_k; total_ablated += static_cast<double>(tl.ablated_mass_kg);
	}
	CHECK(temp_k == doctest::Approx(cfg.ablation_temp_k).epsilon(1.0e-3));
	CHECK(total_ablated > 0.0);

	ScopedWorld w(boil::Vec3d::zero());
	constexpr double kM0 = 100.0;
	boil::BodyDesc bd{}; bd.shape = w->create_box_shape({1, 1, 1}, 0.02f).value();
	bd.position = boil::WorldPos::from_meters(0, 0, 0); bd.mass = static_cast<float>(kM0);
	bd.inertia_diag = {10, 10, 10}; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f;
	bd.initial_surface_temp_k = 300.0f;
	const auto h = w->create_body(bd).value();
	CHECK(w->get_body_surface_temp_k(h).value() == doctest::Approx(300.0f).epsilon(1.0e-4));
	REQUIRE(w->set_body_velocity(h, {7800.0, 0.0, 0.0}, {0.0, 2.0, 0.0}).ok());
	const double m1 = kM0 - std::min(total_ablated, 20.0); const float s = static_cast<float>(m1 / kM0);
	REQUIRE(w->set_body_mass_properties_conserving_momentum(h, static_cast<float>(m1), {10.0f * s, 10.0f * s, 10.0f * s}).ok());
	const auto v1 = w->get_body_linear_velocity(h).value();
	CHECK(m1 * v1.x == doctest::Approx(kM0 * 7800.0).epsilon(1.0e-5));
	CHECK(std::abs(m1 * v1.y) < 1.0e-4); CHECK(std::abs(m1 * v1.z) < 1.0e-4);
}

TEST_CASE("SolverOverridesGyroRotorMotorWorkTetherTireWidthAndStateHashProof") {
	{ // 1) Per-body solver overrides stabilize a tall 10:1 heavy-on-light stack.
		ScopedWorld w;
		(void)add_sbox(*w, {10.0f, 0.5f, 10.0f}, {0.0, -0.5, 0.0});
		const auto bx = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.01f).value();
		boil::BodyHandle top{};
		for (int i = 0; i < 5; ++i) {
			top = add_body(*w, bx, boil::WorldPos::from_meters(0, 0.5 + i * 1.0, 0),
				boil::MotionType::Dynamic, (i == 4) ? 100.0f : 10.0f, {}, boil::Quatd::identity(), boil::MotionQuality::Discrete, 0.05f);
			REQUIRE(w->set_body_solver_overrides(top, 16u, 4u, 2u).ok());
		}
		step_n(*w, 120);
		CHECK(w->get_body_pose(top).value().position.local_y > 4.2);
		CHECK(std::abs(w->get_body_linear_velocity(top).value().y) < 0.25);
	}
	{ // 2) Internal gyroscopic rotor conserves total L and cross-couples transverse spin.
		ScopedWorld w(boil::Vec3d::zero());
		const auto h = add_body(*w, w->create_box_shape({1, 1, 1}, 0.02f).value(),
			boil::WorldPos::from_meters(0, 0, 0), boil::MotionType::Dynamic, 10.0f, {10, 10, 10});
		const boil::Vec3d h_rot{0.0, 50.0, 0.0};
		REQUIRE(w->set_body_internal_angular_momentum(h, h_rot).ok());
		step_n(*w, 5);
		CHECK(vec_len(w->get_body_angular_velocity(h).value()) < 1.0e-6);
		REQUIRE(w->set_body_velocity(h, boil::Vec3d::zero(), {1.0, 0.0, 0.0}).ok());
		const double l0_mag = vec_len({10.0, 50.0, 0.0});
		step_n(*w, 10);
		const auto wl = rot_inv(w->get_body_pose(h).value().rotation, w->get_body_angular_velocity(h).value());
		CHECK(w->get_body_angular_velocity(h).value().z < -0.1);
		CHECK(vec_len({10.0 * wl.x + h_rot.x, 10.0 * wl.y + h_rot.y, 10.0 * wl.z + h_rot.z}) == doctest::Approx(l0_mag).epsilon(0.01));
	}
	{ // 3) Accelerating hinge motor positive_motor_work_joules matches delta_KE.
		ScopedWorld w(boil::Vec3d::zero());
		const auto h = add_body(*w, w->create_box_shape({1, 1, 1}, 0.02f).value(),
			boil::WorldPos::from_meters(0, 0, 0), boil::MotionType::Dynamic, 5.0f, {10, 10, 10});
		boil::JointDesc jd{}; jd.kind = boil::JointKind::Hinge; jd.body_a = h;
		jd.local_axis_a = {0, 1, 0}; jd.local_axis_b = {0, 1, 0}; jd.has_world_anchor = true;
		jd.motor_mode = boil::JointMotorMode::Velocity; jd.motor_target = 6.0f; jd.motor_kp = 50.0f; jd.motor_max_effort = 200.0f;
		const auto jh = w->create_joint(jd).value();
		double total_pos_work = 0.0;
		for (int i = 0; i < 30; ++i) {
			REQUIRE(w->step(kDt, 1u).ok());
			total_pos_work += static_cast<double>(w->get_joint_reaction(jh).value().positive_motor_work_joules);
		}
		CHECK(total_pos_work > 1.0);
		CHECK(total_pos_work == doctest::Approx(body_ke(*w, h, 5.0, {10, 10, 10})).epsilon(0.05));
	}
	{ // 4) Unilateral distance tether: slack exerts zero force, catches cleanly at max_limit = 2.0.
		ScopedWorld w(boil::Vec3d::zero());
		const auto h = add_body(*w, w->create_sphere_shape(0.25f).value(), boil::WorldPos::from_meters(1, 0, 0));
		REQUIRE(w->set_body_velocity(h, {3.0, 0.0, 0.0}, boil::Vec3d::zero()).ok());
		boil::JointDesc jd{}; jd.kind = boil::JointKind::Distance; jd.body_a = h;
		jd.has_world_anchor = true; jd.has_limits = true; jd.min_limit = 0.0f; jd.max_limit = 2.0f;
		REQUIRE(w->create_joint(jd).ok());
		step_n(*w, 10);
		CHECK(w->get_body_linear_velocity(h).value().x == doctest::Approx(3.0).epsilon(1.0e-4));
		CHECK(w->get_body_pose(h).value().position.local_x == doctest::Approx(1.5).epsilon(1.0e-3));
		step_n(*w, 40);
		CHECK(w->get_body_pose(h).value().position.local_x <= 2.05);
	}
	{ // 5) 4WD with contact_width = 0.40 m bridges 0.15 m longitudinal cracks without falling in.
		ScopedWorld w;
		(void)add_sbox(*w, {9.5625f, 0.5f, 30.0f}, {-10.4375, -0.5, 10.0});
		(void)add_sbox(*w, {0.725f, 0.5f, 30.0f}, {0.0, -0.5, 10.0});
		(void)add_sbox(*w, {9.5625f, 0.5f, 30.0f}, {10.4375, -0.5, 10.0});
		const auto ch = add_body(*w, w->create_box_shape({0.9f, 0.35f, 1.8f}, 0.02f).value(),
			boil::WorldPos::from_meters(0, 0.72, 0), boil::MotionType::Dynamic, 1200.0f, {1600, 2000, 600}, boil::Quatd::identity(), boil::MotionQuality::Discrete, 0.05f);
		boil::VehicleDesc vd{}; vd.chassis = ch;
		const std::array<boil::WheelDesc, 4> wh = {{
			make_wheel({-0.8f, -0.1f, 1.2f}, true, 0.40f), make_wheel({0.8f, -0.1f, 1.2f}, true, 0.40f),
			make_wheel({-0.8f, -0.1f, -1.2f}, false, 0.40f), make_wheel({0.8f, -0.1f, -1.2f}, false, 0.40f)}};
		const auto veh = w->create_vehicle(vd, wh).value();
		boil::VehicleInputDesc inp{}; inp.throttle = 0.8f; REQUIRE(w->set_vehicle_input(veh, inp).ok());
		double min_y = 10.0;
		for (int i = 0; i < 180; ++i) { REQUIRE(w->step(kDt, 1u).ok()); min_y = std::min(min_y, w->get_body_pose(ch).value().position.local_y); }
		CHECK(min_y > 0.25); CHECK(w->get_body_pose(ch).value().position.local_z > 5.0);
	}
	// 6) Deterministic 64-bit World::state_hash() parity across independent simulations.
	auto run_hash = [](double ox) {
		ScopedWorld w;
		(void)add_sbox(*w, {20.0f, 0.5f, 20.0f}, {0.0, -0.5, 0.0});
		const auto b = add_body(*w, w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.01f).value(),
			boil::WorldPos::from_meters(ox, 2.0, 0.0), boil::MotionType::Dynamic, 2.0f);
		REQUIRE(w->apply_impulse(b, {3.0, 0.0, -1.5}).ok());
		step_n(*w, 30); return w->state_hash();
	};
	const uint64_t h1 = run_hash(0.0), h2 = run_hash(0.0), h3 = run_hash(0.01);
	CHECK(h1 != 0u); CHECK(h1 == h2); CHECK(h1 != h3);
}

} // TEST_SUITE("GenerationalPrimitives")

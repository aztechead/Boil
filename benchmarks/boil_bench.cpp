// Boil Physics Engine — Standalone Apple Silicon Benchmark & Scale-Up Stress Suite
// SPDX-License-Identifier: MIT

#include <boil/boil.hpp>

#include "L0_core/telemetry.hpp"
#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/metal_runtime.hpp"
#include "L1_substrate/thermal_governor.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L5_domains/fluid/air_solver.hpp"
#include "L5_domains/fluid/water_solver.hpp"
#include "L5_domains/rigid/rigid_metal4.hpp"
#include "L5_domains/soft/hair_sim.hpp"
#include "L5_domains/soft/soft_body.hpp"
#include "L5_domains/terrain/terrain_metal4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace boil;
using boil::math::SimdVec3;
using namespace boil::substrate;

constexpr double kDt60 = 1.0 / 60.0, kGravity = units::kGravityEarth, kSpaceCellSize = 4096.0;
constexpr float kDt60F = 1.0f / 60.0f;

struct BenchResult {
	std::string name, category, backend, detail;
	uint64_t elements = 0u;
	uint32_t steps = 0u;
	double avg_ms = 0.0, p50_ms = 0.0, p95_ms = 0.0, gpu_avg_ms = 0.0, steps_per_sec = 0.0;
	bool has_gpu_ms = false, sanity_ok = false;
};

struct MetalContext {
	gpu::MetalRuntime *runtime = nullptr;
	std::string metallib_path, gpu_name = "unavailable";
	bool has_metallib = false;
};

[[nodiscard]] bool file_readable(const std::string &path) noexcept {
	if (path.empty()) return false;
	if (std::FILE *f = std::fopen(path.c_str(), "rb")) { std::fclose(f); return true; }
	return false;
}

[[nodiscard]] std::string resolve_metallib_path(const char *argv0, const std::string &cli) {
	if (!cli.empty() && file_readable(cli)) return cli;
#ifdef BOIL_BENCH_METALLIB_PATH
	if (std::string d(BOIL_BENCH_METALLIB_PATH); file_readable(d)) return d;
#endif
	if (argv0 != nullptr) {
		const std::string exe(argv0);
		if (const auto s = exe.find_last_of('/'); s != std::string::npos) {
			if (std::string near = exe.substr(0u, s) + "/boil.metallib"; file_readable(near)) return near;
		}
	}
	for (const char *c : {"boil.metallib", "build/boil.metallib", "../boil.metallib", "../../boil.metallib"}) {
		if (std::string p(c); file_readable(p)) return p;
	}
	return {};
}

[[nodiscard]] MetalContext init_metal_context(const char *argv0, const std::string &cli) {
	MetalContext ctx{}; ctx.metallib_path = resolve_metallib_path(argv0, cli);
	auto rt = gpu::MetalRuntime::create();
	if (!rt.ok()) return ctx;
	ctx.runtime = rt.value(); ctx.gpu_name = ctx.runtime->device_info().name;
	if (!ctx.metallib_path.empty() && ctx.runtime->load_library_from_file(ctx.metallib_path.c_str()).ok()) ctx.has_metallib = true;
	return ctx;
}

[[nodiscard]] double percentile_ms(const std::vector<double> &s, double q) noexcept {
	if (s.empty()) return 0.0;
	const double pos = q * static_cast<double>(s.size() - 1u);
	const auto lo = static_cast<std::size_t>(std::floor(pos)), hi = std::min(lo + 1u, s.size() - 1u);
	const double t = pos - static_cast<double>(lo);
	return s[lo] * (1.0 - t) + s[hi] * t;
}

void finalize_timing(BenchResult &r, const std::vector<double> &step_ms, const std::vector<double> &gpu_ms = {}) {
	if (step_ms.empty()) return;
	double sum = 0.0, gsum = 0.0;
	for (double v : step_ms) sum += v;
	r.avg_ms = sum / static_cast<double>(step_ms.size());
	std::vector<double> sorted = step_ms;
	std::sort(sorted.begin(), sorted.end());
	r.p50_ms = percentile_ms(sorted, 0.50); r.p95_ms = percentile_ms(sorted, 0.95);
	r.steps_per_sec = (r.avg_ms > 0.0) ? (1000.0 / r.avg_ms) : 0.0;
	if (!gpu_ms.empty()) {
		for (double v : gpu_ms) gsum += v;
		r.gpu_avg_ms = gsum / static_cast<double>(gpu_ms.size()); r.has_gpu_ms = true;
	}
}

[[nodiscard]] inline bool finite_v3(const Vec3d &v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
[[nodiscard]] inline bool finite_pos(const WorldPos &p) noexcept { return std::isfinite(p.local_x) && std::isfinite(p.local_y) && std::isfinite(p.local_z); }
[[nodiscard]] inline bool bounded(const Vec3d &v, double lim) noexcept { return std::fabs(v.x) <= lim && std::fabs(v.y) <= lim && std::fabs(v.z) <= lim; }
[[nodiscard]] inline double world_coord(int64_t cell, double local) noexcept { return static_cast<double>(cell) * kSpaceCellSize + local; }

[[nodiscard]] bool check_bodies_sane(const World &w, std::span<const BodyHandle> bodies, double plim, double vlim) noexcept {
	for (BodyHandle bh : bodies) {
		const auto p = w.get_body_pose(bh);
		const auto v = w.get_body_linear_velocity(bh);
		if (!p.ok() || !v.ok() || !finite_pos(p.value().position) || !finite_v3(v.value())) return false;
		const WorldPos &wp = p.value().position;
		const Vec3d abs_p{world_coord(wp.cell_x, wp.local_x), world_coord(wp.cell_y, wp.local_y), world_coord(wp.cell_z, wp.local_z)};
		if (!bounded(abs_p, plim) || !bounded(v.value(), vlim)) return false;
	}
	return true;
}

[[nodiscard]] bool add_static(World &w, ShapeHandle sh, const WorldPos &pos, Quatd rot = Quatd::identity(), MaterialId mat = kDefaultMaterialId) noexcept {
	BodyDesc bd{}; bd.shape = sh; bd.position = pos; bd.rotation = rot; bd.material = mat;
	bd.motion_type = MotionType::Static; bd.start_active = false;
	return w.create_body(bd).ok();
}

[[nodiscard]] World *make_world(uint32_t max_b, uint32_t max_c, const MetalContext &mctx, Vec3d g = Vec3d{0.0, -kGravity, 0.0}) noexcept {
	WorldDesc wd{}; wd.max_bodies = max_b; wd.max_contacts = max_c; wd.power_profile = PowerProfile::Performance;
	wd.enable_metal_gpu = false; wd.gpu_render_active = false; wd.uniform_gravity = g;
	wd.metallib_path = mctx.has_metallib ? mctx.metallib_path.c_str() : nullptr;
	auto r = World::create(wd);
	return r.ok() ? r.value() : nullptr;
}

[[nodiscard]] bool run_world_steps(World &w, uint32_t steps, std::vector<double> &out_ms) {
	out_ms.clear(); out_ms.reserve(steps);
	for (uint32_t s = 0u; s < steps; ++s) {
		const uint64_t t0 = core::now_ns();
		if (!w.step(kDt60, 1u).ok()) return false;
		out_ms.push_back(static_cast<double>(core::now_ns() - t0) * 1e-6);
	}
	return true;
}

void build_grid_mesh(int n, float cell, float max_h, float freq, std::vector<Vec3f> &verts, std::vector<uint32_t> &idx) {
	const auto st = static_cast<uint32_t>(n + 1);
	verts.resize(static_cast<std::size_t>(st) * st);
	for (int x = 0; x <= n; ++x)
		for (int z = 0; z <= n; ++z) {
			const float h = std::sin(static_cast<float>(x) * freq / n) * std::cos(static_cast<float>(z) * freq / n);
			verts[static_cast<std::size_t>(z) * st + static_cast<std::size_t>(x)] = Vec3f{cell * x, max_h * h, cell * z};
		}
	idx.reserve(static_cast<std::size_t>(n * n * 6));
	for (int x = 0; x < n; ++x)
		for (int z = 0; z < n; ++z) {
			const uint32_t s = static_cast<uint32_t>(z) * st + static_cast<uint32_t>(x);
			idx.insert(idx.end(), {s, s + st, s + 1u, s + 1u, s + st, s + st + 1u});
		}
}

[[nodiscard]] float rand_range(std::mt19937 &rng, float lo, float hi) noexcept {
	return lo + static_cast<float>((static_cast<double>(rng() - rng.min()) / static_cast<double>(rng.max() - rng.min())) * (hi - lo));
}
[[nodiscard]] Vec3f rand_unit_vec3(std::mt19937 &rng) noexcept {
	const float z = rand_range(rng, -1.0f, 1.0f), th = rand_range(rng, 0.0f, units::kTwoPiF), r = std::sqrt(std::max(0.0f, 1.0f - z * z));
	return Vec3f{r * std::cos(th), z, r * std::sin(th)};
}
[[nodiscard]] Quatd rand_unit_quat(std::mt19937 &rng) noexcept {
	const float u1 = rand_range(rng, 0.0f, 1.0f), u2 = rand_range(rng, 0.0f, units::kTwoPiF), u3 = rand_range(rng, 0.0f, units::kTwoPiF);
	const float s1 = std::sqrt(std::max(0.0f, 1.0f - u1)), s2 = std::sqrt(std::max(0.0f, u1));
	return Quatd{s1 * std::sin(u2), s1 * std::cos(u2), s2 * std::sin(u3), s2 * std::cos(u3)};
}
[[nodiscard]] uint64_t splitmix64(uint64_t x) noexcept {
	x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
	return x ^ (x >> 31u);
}

// ---- Category A: Jolt-Matched Benchmarks via Public boil::World API ----

[[nodiscard]] BenchResult bench_pyramid(const MetalContext &mctx) {
	constexpr uint32_t kSteps = 200u;
	constexpr int kH = 15;
	constexpr float kSize = 2.0f, kSep = 0.5f, kHalf = 1.0f;
	BenchResult r{"Pyramid", "A", "CPU-World", {}, 0u, kSteps};
	World *w = make_world(2048u, 32768u, mctx);
	if (!w) { r.detail = "world create failed"; return r; }
	const auto fsh = w->create_box_shape(Vec3f{50.0f, 1.0f, 50.0f}, 0.0f);
	const auto bsh = w->create_box_shape(Vec3f{kHalf, kHalf, kHalf}, 0.0f);
	bool ok = fsh.ok() && bsh.ok() && add_static(*w, fsh.value(), WorldPos::from_meters(0.0, -1.0, 0.0));
	std::vector<BodyHandle> dyn; dyn.reserve(1240u);
	for (int i = 0; ok && i < kH; ++i)
		for (int j = i / 2; ok && j < kH - (i + 1) / 2; ++j)
			for (int k = i / 2; ok && k < kH - (i + 1) / 2; ++k) {
				const double off = (i & 1) ? static_cast<double>(kHalf) : 0.0;
				BodyDesc bd{}; bd.shape = bsh.value(); bd.motion_type = MotionType::Dynamic; bd.start_active = true;
				bd.position = WorldPos::from_meters(-kH + kSize * j + off, 1.0 + (kSize + kSep) * i, -kH + kSize * k + off);
				auto bh = w->create_body(bd); if (!bh.ok()) { ok = false; break; }
				dyn.push_back(bh.value());
			}
	r.elements = dyn.size();
	std::vector<double> ms;
	ok = ok && run_world_steps(*w, kSteps, ms);
	finalize_timing(r, ms);
	r.sanity_ok = ok && dyn.size() == 1240u && check_bodies_sane(*w, dyn, 1e4, 1e4);
	r.detail = r.sanity_ok ? "1240 boxes" : "step/sanity failed";
	World::destroy(w);
	return r;
}

[[nodiscard]] BenchResult bench_convex_vs_mesh(const MetalContext &mctx) {
	constexpr uint32_t kSteps = 200u;
	constexpr int kN = 100;
	constexpr float kCell = 3.0f, kMaxH = 5.0f;
	BenchResult r{"ConvexVsMesh", "A", "CPU-World", {}, 0u, kSteps};
	World *w = make_world(2048u, 32768u, mctx);
	if (!w) { r.detail = "world create failed"; return r; }
	MaterialDesc mat{}; mat.friction_static = 0.5f; mat.friction_kinetic = 0.5f; mat.restitution = 0.6f;
	const auto mres = w->register_material(mat); std::vector<Vec3f> verts; std::vector<uint32_t> idx;
	build_grid_mesh(kN, kCell, kMaxH, 50.0f, verts, idx);
	const Vec3f hull[5] = {{0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, -1.0f}};
	const auto msh = w->create_triangle_mesh_shape(verts, idx, mres.ok() ? mres.value() : kDefaultMaterialId);
	const auto s0 = w->create_box_shape(Vec3f{0.5f, 0.75f, 1.0f}), s1 = w->create_sphere_shape(0.5f);
	const auto s2 = w->create_capsule_shape(0.75f, 0.5f), s3 = w->create_convex_hull_shape(hull);
	bool ok = mres.ok() && msh.ok() && s0.ok() && s1.ok() && s2.ok() && s3.ok() &&
	          add_static(*w, msh.value(), WorldPos::from_meters(-0.5 * kN * kCell, kMaxH, -0.5 * kN * kCell), Quatd::identity(), mres.value());
	const ShapeHandle sh[4] = {ok ? s0.value() : ShapeHandle::invalid(), ok ? s1.value() : ShapeHandle::invalid(),
	                           ok ? s2.value() : ShapeHandle::invalid(), ok ? s3.value() : ShapeHandle::invalid()};
	std::vector<BodyHandle> dyn; dyn.reserve(1764u);
	for (int x = -10; ok && x <= 10; ++x)
		for (int y = 0; ok && y < 4; ++y)
			for (int z = -10; ok && z <= 10; ++z) {
				BodyDesc bd{}; bd.shape = sh[y]; bd.material = mres.value();
				bd.position = WorldPos::from_meters(7.5 * x, 15.0 + 2.0 * y, 7.5 * z);
				bd.motion_type = MotionType::Dynamic; bd.start_active = true;
				auto bh = w->create_body(bd); if (!bh.ok()) { ok = false; break; }
				dyn.push_back(bh.value());
			}
	r.elements = dyn.size();
	std::vector<double> ms;
	ok = ok && run_world_steps(*w, kSteps, ms);
	finalize_timing(r, ms);
	r.sanity_ok = ok && dyn.size() == 1764u && check_bodies_sane(*w, dyn, 1e4, 1e4);
	r.detail = r.sanity_ok ? "20k tris" : "step/sanity failed";
	World::destroy(w);
	return r;
}

[[nodiscard]] BenchResult bench_high_speed(const MetalContext &mctx) {
	constexpr uint32_t kSteps = 200u, kBodies = 5000u;
	constexpr float kSpeed = 250.0f, kHalf = 50.0f, kThick = 0.2f, kS = 0.5f;
	BenchResult r{"HighSpeed", "A", "CPU-World", {}, 0u, kSteps};
	World *w = make_world(8192u, 65536u, mctx);
	if (!w) { r.detail = "world create failed"; return r; }
	MaterialDesc wm{}; wm.friction_static = 1.0f; wm.friction_kinetic = 1.0f; wm.restitution = 1.0f;
	const auto wmat = w->register_material(wm); const auto wsh = w->create_box_shape(Vec3f{kHalf, kThick, kHalf});
	const auto sph = w->create_sphere_shape(kS); const auto box = w->create_box_shape(Vec3f{0.5f * kS, kS, kS});
	const auto cc = w->create_capsule_shape(kS, 0.25f * kS); const auto cb = w->create_box_shape(Vec3f{kS, 0.25f * kS, 0.25f * kS});
	bool ok = wmat.ok() && wsh.ok() && sph.ok() && box.ok() && cc.ok() && cb.ok();
	ShapeHandle cmp = ShapeHandle::invalid();
	if (ok) { const CompoundChildDesc kids[2] = {{cc.value(), Vec3f{0.0f, kS, 0.0f}, Quatf::identity(), Vec3f{1.0f, 1.0f, 1.0f}},
		{cb.value(), Vec3f{kS, 0.0f, 0.0f}, Quatf::identity(), Vec3f{1.0f, 1.0f, 1.0f}}};
		if (auto cr = w->create_compound_shape(kids); cr.ok()) cmp = cr.value(); else ok = false; }
	if (ok) {
		const double q = std::sqrt(0.5);
		const Quatd rx{q, 0.0, 0.0, q}, rz{0.0, 0.0, q, q};
		const struct { WorldPos p; Quatd r; } walls[6] = {
			{WorldPos::from_meters(0.0, -kHalf, 0.0), Quatd::identity()}, {WorldPos::from_meters(0.0, kHalf, 0.0), Quatd::identity()},
			{WorldPos::from_meters(0.0, 0.0, -kHalf), rx}, {WorldPos::from_meters(0.0, 0.0, kHalf), rx},
			{WorldPos::from_meters(-kHalf, 0.0, 0.0), rz}, {WorldPos::from_meters(kHalf, 0.0, 0.0), rz},
		};
		for (const auto &ws : walls) if (!add_static(*w, wsh.value(), ws.p, ws.r, wmat.value())) { ok = false; break; }
	}
	std::mt19937 rng(1337u);
	std::vector<BodyHandle> dyn; dyn.reserve(kBodies);
	const ShapeHandle sh[3] = {ok ? sph.value() : ShapeHandle::invalid(), ok ? box.value() : ShapeHandle::invalid(), cmp};
	const float lim = 0.9f * kHalf;
	for (uint32_t i = 0u; ok && i < kBodies; ++i) {
		const float px = rand_range(rng, -lim, lim), py = rand_range(rng, -lim, lim), pz = rand_range(rng, -lim, lim);
		const Vec3f d = rand_unit_vec3(rng);
		BodyDesc bd{}; bd.shape = sh[i % 3u]; bd.material = wmat.value();
		bd.position = WorldPos::from_meters(px, py, pz); bd.rotation = rand_unit_quat(rng);
		bd.linear_velocity = Vec3d{d.x * kSpeed, d.y * kSpeed, d.z * kSpeed};
		bd.motion_type = MotionType::Dynamic; bd.motion_quality = MotionQuality::LinearCast; bd.start_active = true;
		auto bh = w->create_body(bd);
		if (!bh.ok()) { ok = false; break; }
		dyn.push_back(bh.value());
	}
	r.elements = dyn.size();
	std::vector<double> ms;
	ok = ok && run_world_steps(*w, kSteps, ms);
	finalize_timing(r, ms);
	r.sanity_ok = ok && dyn.size() == kBodies && check_bodies_sane(*w, dyn, 1e4, 1e4);
	r.detail = r.sanity_ok ? "LinearCast 250m/s" : "step/sanity failed";
	World::destroy(w);
	return r;
}

[[nodiscard]] BenchResult bench_character_virtual(const MetalContext &mctx) {
	constexpr uint32_t kSteps = 200u, kCX = 10u, kCY = 10u;
	constexpr int kN = 100;
	constexpr float kCell = 0.5f, kMaxH = 2.0f, kStepH = 0.3f;
	BenchResult r{"CharacterVirtual", "A", "CPU-World", {}, 0u, kSteps};
	World *w = make_world(1024u, 16384u, mctx);
	if (!w) { r.detail = "world create failed"; return r; }
	std::vector<Vec3f> verts; std::vector<uint32_t> idx;
	build_grid_mesh(kN, kCell, kMaxH, 20.0f, verts, idx);
	const auto msh = w->create_triangle_mesh_shape(verts, idx);
	const auto psh = w->create_box_shape(Vec3f{0.1f, 2.5f, 0.1f}, 0.0f), bsh = w->create_box_shape(Vec3f{0.25f, 0.25f, 0.25f});
	bool ok = msh.ok() && psh.ok() && bsh.ok() && add_static(*w, msh.value(), WorldPos::from_meters(-0.5 * kN * kCell, 0.0, -0.5 * kN * kCell));
	for (int i = 0; ok && i < 10; ++i) {
		const float wd = 4.0f - 0.4f * static_cast<float>(i);
		const auto ssh = w->create_box_shape(Vec3f{wd, 0.5f * kStepH, wd});
		ok = ssh.ok() && add_static(*w, ssh.value(), WorldPos::from_meters(-4.0, -1.0 + i * kStepH, 0.0));
	}
	for (int z = 0; ok && z < 10; ++z) ok = add_static(*w, psh.value(), WorldPos::from_meters(2.0, 1.0, 2.0 + 0.2 * z));
	std::vector<BodyHandle> boxes; boxes.reserve(100u);
	for (int x = 0; ok && x < 10; ++x)
		for (int z = 0; ok && z < 10; ++z) {
			BodyDesc bd{}; bd.shape = bsh.value(); bd.position = WorldPos::from_meters(4.0 * x - 20.0, 5.0, 4.0 * z - 20.0);
			bd.motion_type = MotionType::Dynamic; bd.mass = 1.0f; bd.start_active = true;
			auto bh = w->create_body(bd); if (!bh.ok()) { ok = false; break; }
			boxes.push_back(bh.value());
		}
	std::vector<CharacterHandle> chars; chars.reserve(kCX * kCY);
	for (uint32_t y = 0u; ok && y < kCY; ++y)
		for (uint32_t x = 0u; ok && x < kCX; ++x) {
			CharacterDesc cd{}; cd.half_height = 0.675f; cd.radius = 0.30f; cd.mass = 75.0f;
			cd.position = WorldPos::from_meters(4.0 * x - 20.0, 2.0, 4.0 * y - 20.0);
			auto ch = w->create_character(cd); if (!ch.ok()) { ok = false; break; }
			chars.push_back(ch.value());
		}
	r.elements = chars.size();
	std::vector<double> ms; ms.reserve(kSteps);
	double sim_t = 0.0;
	for (uint32_t s = 0u; ok && s < kSteps; ++s) {
		sim_t += kDt60;
		uint64_t seed = static_cast<uint64_t>(sim_t / 2.0) * (kCX * kCY);
		for (CharacterHandle ch : chars) {
			const auto cur = w->get_character_position(ch);
			if (!cur.ok() || !finite_pos(cur.value())) { ok = false; break; }
			const uint64_t h = splitmix64(seed++);
			const double tx = 4.0 * static_cast<double>(h % 10u) - 20.0;
			const double tz = 4.0 * static_cast<double>((h / 10u) % 10u) - 20.0;
			const double spd = 5.0 + 0.5 * static_cast<double>((h / 100u) % 10u);
			const double dx = tx - world_coord(cur.value().cell_x, cur.value().local_x);
			const double dz = tz - world_coord(cur.value().cell_z, cur.value().local_z);
			const double len = std::sqrt(dx * dx + dz * dz);
			const Vec3d v = (len > 1e-4) ? Vec3d{spd * dx / len, 0.0, spd * dz / len} : Vec3d::zero();
			if (!w->set_character_desired_velocity(ch, v).ok()) { ok = false; break; }
		}
		if (!ok) break;
		const uint64_t t0 = core::now_ns();
		ok = w->step(kDt60, 1u).ok();
		ms.push_back(static_cast<double>(core::now_ns() - t0) * 1e-6);
	}
	bool chars_ok = true;
	for (CharacterHandle ch : chars) {
		if (const auto p = w->get_character_position(ch); !p.ok() || !finite_pos(p.value())) { chars_ok = false; break; }
	}
	finalize_timing(r, ms);
	r.sanity_ok = ok && chars_ok && check_bodies_sane(*w, boxes, 1e4, 1e4);
	r.detail = r.sanity_ok ? "100 chars + 100 boxes" : "step/sanity failed";
	World::destroy(w);
	return r;
}

[[nodiscard]] BenchResult bench_space_orbital_1000(const MetalContext &mctx) {
	constexpr uint32_t kSteps = 200u, kPairs = 500u;
	constexpr int64_t kBaseCellX = 244'140'625'000LL; // * 4096 m == exact 1.0e15 m
	constexpr double kCruiseX = 10'000.0, kRestLen = 2.0;
	BenchResult r{"SpaceOrbital1000", "A", "CPU-World", {}, 0u, kSteps};
	World *w = make_world(2048u, 16384u, mctx, Vec3d::zero());
	if (!w) { r.detail = "world create failed"; return r; }
	const auto sph = w->create_sphere_shape(0.5f);
	bool ok = sph.ok();
	std::vector<BodyHandle> dyn; dyn.reserve(kPairs * 2u);
	for (uint32_t i = 0u; ok && i < kPairs; ++i) {
		const double px = static_cast<double>(i % 25u) * 10.0 - 120.0;
		const double pz = static_cast<double>(i / 25u) * 10.0 - 95.0;
		BodyDesc a{}; a.shape = sph.value(); a.mass = 10.0f; a.linear_damping = 0.0f; a.angular_damping = 0.0f;
		a.position = WorldPos::from_cell_local(kBaseCellX, 0, 0, px, 0.0, pz);
		a.linear_velocity = Vec3d{kCruiseX, 0.5, 0.0};
		BodyDesc b = a;
		b.position = WorldPos::from_cell_local(kBaseCellX, 0, 0, px, kRestLen, pz);
		b.linear_velocity = Vec3d{kCruiseX, -0.5, 0.0};
		const auto ha = w->create_body(a), hb = w->create_body(b);
		if (!ha.ok() || !hb.ok()) { ok = false; break; }
		JointDesc jd{}; jd.kind = JointKind::Distance; jd.body_a = ha.value(); jd.body_b = hb.value();
		jd.min_limit = static_cast<float>(kRestLen); jd.max_limit = static_cast<float>(kRestLen); jd.has_limits = true;
		if (!w->create_joint(jd).ok()) { ok = false; break; }
		dyn.push_back(ha.value()); dyn.push_back(hb.value());
	}
	r.elements = dyn.size();
	std::vector<double> ms;
	ok = ok && run_world_steps(*w, kSteps, ms);
	double max_drift = 0.0;
	bool sane = ok && dyn.size() == kPairs * 2u;
	const auto p_of = [](const auto &pr) { return pr.value().position; };
	for (uint32_t i = 0u; sane && i < kPairs; ++i) {
		const auto pa = w->get_body_pose(dyn[2u * i]), pb = w->get_body_pose(dyn[2u * i + 1u]);
		const auto va = w->get_body_linear_velocity(dyn[2u * i]), vb = w->get_body_linear_velocity(dyn[2u * i + 1u]);
		if (!pa.ok() || !pb.ok() || !va.ok() || !vb.ok() || !finite_pos(p_of(pa)) || !finite_pos(p_of(pb)) || !finite_v3(va.value()) || !finite_v3(vb.value())) { sane = false; break; }
		const WorldPos &a = pa.value().position, &b = pb.value().position;
		const double dx = static_cast<double>(b.cell_x - a.cell_x) * kSpaceCellSize + (b.local_x - a.local_x);
		const double dy = static_cast<double>(b.cell_y - a.cell_y) * kSpaceCellSize + (b.local_y - a.local_y);
		const double dz = static_cast<double>(b.cell_z - a.cell_z) * kSpaceCellSize + (b.local_z - a.local_z);
		max_drift = std::max(max_drift, std::fabs(std::sqrt(dx * dx + dy * dy + dz * dz) - kRestLen));
	}
	char buf[64]; std::snprintf(buf, sizeof(buf), "1e15m drift=%.3em", max_drift);
	finalize_timing(r, ms); r.sanity_ok = sane && std::isfinite(max_drift); r.detail = buf; World::destroy(w); return r;
}

// ---- Category B: Scaled-Up Apple Silicon Metal 4 Stress Suite ----

[[nodiscard]] BenchResult bench_metal_rigid(
	const char *name, uint32_t count, uint32_t ny, float rad, float spacing, float bound_xz, const MetalContext &mctx) {
	constexpr uint32_t kSteps = 50u;
	BenchResult r{name, "B", {}, {}, count, kSteps};
	rigid::RigidBatchConfig cfg{};
	cfg.max_bodies = count; cfg.hash_table_size = 65'536u; cfg.cell_size = std::max(rad * 3.0f, 0.65f);
	cfg.bound_xz = bound_xz; cfg.jacobi_iters = 4u;
	cfg.metallib_path = mctx.has_metallib ? mctx.metallib_path.c_str() : nullptr;
	rigid::MetalRigidBatchSolver solver;
	if (!solver.init(mctx.runtime, cfg).ok()) { r.backend = "Error"; r.detail = solver.last_error(); return r; }
	r.backend = solver.using_gpu() ? "Metal4" : "CPU-Fallback";
	std::vector<BoilVec4f> pos(count), vel(count, BoilVec4f{0.0f, 0.0f, 0.0f, 1.0f});
	constexpr uint32_t kNX = 50u, kNZ = 50u;
	for (uint32_t i = 0u; i < count; ++i) {
		const uint32_t x = i % kNX, y = (i / kNX) % ny, z = (i / (kNX * ny)) % kNZ;
		const float jx = (static_cast<float>(splitmix64(i) & 0xFFu) / 255.0f - 0.5f) * 0.04f;
		const float jz = (static_cast<float>(splitmix64(i + 7u) & 0xFFu) / 255.0f - 0.5f) * 0.04f;
		pos[i] = BoilVec4f{(static_cast<float>(x) - 24.5f) * spacing + jx, rad + 0.5f + y * spacing,
		                   (static_cast<float>(z) - 24.5f) * spacing + jz, rad};
	}
	bool ok = solver.upload_bodies(pos, vel).ok();
	double warm_ms = 0.0;
	if (ok) ok = solver.step_gpu(count, kDt60F, -static_cast<float>(kGravity), 0.0f, 1u, &warm_ms).ok();
	std::vector<double> ms, gms; ms.reserve(kSteps); gms.reserve(kSteps);
	for (uint32_t s = 0u; ok && s < kSteps; ++s) {
		double g = 0.0;
		const uint64_t t0 = core::now_ns();
		ok = solver.step_gpu(count, kDt60F, -static_cast<float>(kGravity), 0.0f, 1u, &g).ok();
		ms.push_back(static_cast<double>(core::now_ns() - t0) * 1e-6);
		if (solver.using_gpu()) gms.push_back(g);
	}
	bool sane = ok; const auto fp = solver.positions(), fv = solver.velocities();
	for (uint32_t i = 0u; sane && i < count; ++i)
		if (!std::isfinite(fp[i].x) || !std::isfinite(fp[i].y) || !std::isfinite(fp[i].z) ||
		    !std::isfinite(fv[i].x) || !std::isfinite(fv[i].y) || !std::isfinite(fv[i].z) ||
		    std::fabs(fp[i].x) > bound_xz + 2.0f || std::fabs(fp[i].z) > bound_xz + 2.0f || std::fabs(fp[i].y) > 1e4f) sane = false;
	finalize_timing(r, ms, gms); r.sanity_ok = sane; r.detail = sane ? "jacobi=4 sub=1" : "step/sanity failed";
	return r;
}

[[nodiscard]] BenchResult bench_metal_cloth_65k(JobScheduler &sched, const MetalContext &mctx) {
	constexpr uint32_t kDim = 256u, kSteps = 50u;
	BenchResult r{"Metal4Cloth65k", "B", {}, {}, 0u, kSteps};
	soft::SoftBodySim sim;
	soft::ClothGridDesc cd{}; cd.width = kDim; cd.height = kDim; cd.spacing = 0.05f;
	cd.top_left = SimdVec3(-6.4f, 6.0f, 0.0f); cd.vertex_mass = 0.02f;
	cd.pin_top_corners = true; cd.add_shear_edges = true; cd.add_dihedral_bends = false;
	if (!sim.build_cloth_grid(cd).ok()) { r.backend = "Error"; r.detail = "cloth build failed"; return r; }
	soft::SoftBodyConfig cfg{}; cfg.gpu_vertex_threshold = 1024u; cfg.substeps = 2u; cfg.iterations = 4u;
	cfg.has_floor = true; cfg.floor_y = -20.0f; sim.set_config(cfg);
	r.elements = sim.vertex_count();
	gpu::MetalRuntime *rt = mctx.has_metallib ? mctx.runtime : nullptr;
	const soft::SoftStepParams sp{kDt60F, SimdVec3(0.0f, -static_cast<float>(kGravity), 0.0f)};
	bool ok = sim.step(sp, &sched, rt).ok();
	std::vector<double> ms, gms; ms.reserve(kSteps); gms.reserve(kSteps);
	for (uint32_t s = 0u; ok && s < kSteps; ++s) {
		const uint64_t t0 = core::now_ns(); ok = sim.step(sp, &sched, rt).ok();
		ms.push_back(static_cast<double>(core::now_ns() - t0) * 1e-6); if (sim.last_used_gpu()) gms.push_back(sim.last_gpu_ms());
	}
	r.backend = sim.last_used_gpu() ? "Metal4" : "CPU-NEON"; finalize_timing(r, ms, gms);
	r.sanity_ok = ok && sim.all_finite();
	char buf[64]; std::snprintf(buf, sizeof(buf), "%u edges", sim.edge_count()); r.detail = r.sanity_ok ? buf : "step/sanity failed";
	return r;
}

[[nodiscard]] BenchResult bench_metal_hair_65k(JobScheduler &sched, const MetalContext &mctx) {
	constexpr uint32_t kStrands = 4096u, kV = 16u, kSteps = 50u;
	BenchResult r{"Metal4Hair65k", "B", {}, {}, 0u, kSteps};
	soft::HairSim sim;
	soft::HairConfig cfg{}; cfg.gpu_vertex_threshold = 1024u; cfg.substeps = 2u; cfg.iterations = 4u; cfg.hair_radius = 0.002f;
	sim.set_config(cfg);
	bool ok = sim.reserve(kStrands, static_cast<std::size_t>(kStrands) * kV).ok() &&
	          sim.add_sphere_collider(SimdVec3::zero(), 0.12f).ok();
	SimdVec3 pts[kV];
	for (uint32_t s = 0u; ok && s < kStrands; ++s) {
		const float y = 0.15f + 0.85f * (static_cast<float>(s) + 0.5f) / static_cast<float>(kStrands);
		const float rad = std::sqrt(std::max(0.0f, 1.0f - y * y)), phi = 2.399963229728653f * static_cast<float>(s);
		const SimdVec3 dir(rad * std::cos(phi), y, rad * std::sin(phi)), root = dir * 0.122f;
		for (uint32_t k = 0u; k < kV; ++k) pts[k] = root + dir * (0.01f * k) - SimdVec3(0.0f, 0.015f * k, 0.0f);
		ok = sim.add_strand(pts, 0.001f, true).ok();
	}
	r.elements = sim.vertex_count();
	gpu::MetalRuntime *rt = mctx.has_metallib ? mctx.runtime : nullptr;
	const soft::HairStepParams sp{kDt60F, SimdVec3(0.0f, -static_cast<float>(kGravity), 0.0f)};
	if (ok) ok = sim.step(sp, &sched, rt).ok();
	std::vector<double> ms, gms; ms.reserve(kSteps); gms.reserve(kSteps);
	for (uint32_t s = 0u; ok && s < kSteps; ++s) {
		const uint64_t t0 = core::now_ns(); ok = sim.step(sp, &sched, rt).ok();
		ms.push_back(static_cast<double>(core::now_ns() - t0) * 1e-6); if (sim.last_used_gpu()) gms.push_back(sim.last_gpu_ms());
	}
	r.backend = sim.last_used_gpu() ? "Metal4" : "CPU-NEON"; finalize_timing(r, ms, gms);
	r.sanity_ok = ok && sim.all_finite(); r.detail = r.sanity_ok ? "4096x16 strands" : "step/sanity failed";
	return r;
}

[[nodiscard]] BenchResult bench_metal_terrain_1m(const MetalContext &mctx) {
	constexpr uint32_t kDim = 1024u, kCraters = 100u, kErode = 6u, kRuns = 10u;
	BenchResult r{"Metal4Terrain1M", "B", {}, {}, static_cast<uint64_t>(kDim) * kDim, kRuns};
	geom::HeightFieldGrid grid;
	if (!grid.init(kDim, kDim, SimdVec3::zero(), SimdVec3(1.0f, 1.0f, 1.0f), 0.0f).ok()) {
		r.backend = "Error"; r.detail = "grid init failed"; return r;
	}
	std::mt19937 rng(2026u);
	std::vector<terrain::GpuCraterCmd> craters(kCraters);
	for (auto &c : craters) {
		c = {rand_range(rng, 64.0f, kDim - 64.0f), rand_range(rng, 64.0f, kDim - 64.0f),
		     rand_range(rng, 6.0f, 24.0f), rand_range(rng, 0.5f, 3.0f), 0.25f, 0.15f, 0.0f, 0.0f};
	}
	const AdaptiveBudget bud = compute_adaptive_budget(ThermalLevel::Nominal, false, PowerMode::Performance, true);
	double warm_ms = 0.0;
	bool ok = terrain::MetalTerrainAccelerator::apply_shockwave_batch(grid, craters, kErode, 0.6f, mctx.runtime, &bud, &warm_ms).ok() &&
	          grid.init(kDim, kDim, SimdVec3::zero(), SimdVec3(1.0f, 1.0f, 1.0f), 0.0f).ok();
	r.backend = (mctx.runtime != nullptr && bud.allow_gpu_offload) ? "Metal4" : "CPU-Fallback";
	std::vector<double> ms, gms; ms.reserve(kRuns); gms.reserve(kRuns);
	uint32_t last_tiles = 0u;
	for (uint32_t i = 0u; ok && i < kRuns; ++i) {
		double g = 0.0;
		const uint64_t t0 = core::now_ns();
		const auto tr = terrain::MetalTerrainAccelerator::apply_shockwave_batch(grid, craters, kErode, 0.6f, mctx.runtime, &bud, &g);
		ms.push_back(static_cast<double>(core::now_ns() - t0) * 1e-6);
		if (!tr.ok()) { ok = false; break; }
		last_tiles = tr.value();
		if (mctx.runtime != nullptr) gms.push_back(g);
	}
	bool finite = ok;
	for (uint32_t gz = 0u; finite && gz < kDim; ++gz)
		for (uint32_t gx = 0u; gx < kDim; ++gx)
			if (!std::isfinite(grid.height_at(gx, gz))) { finite = false; break; }
	char buf[64]; std::snprintf(buf, sizeof(buf), "100c+6erode tiles=%u", last_tiles);
	finalize_timing(r, ms, gms); r.sanity_ok = finite; r.detail = finite ? buf : "run/sanity failed";
	return r;
}

[[nodiscard]] BenchResult bench_metal_water_1m(const MetalContext &mctx) {
	constexpr uint32_t kX = 128u, kY = 64u, kZ = 128u, kSteps = 30u;
	BenchResult r{"Metal4Water1M", "B", {}, {}, static_cast<uint64_t>(kX) * kY * kZ, kSteps};
	fluid::WaterVolumeDesc wd{}; wd.cell_size = 0.5f; wd.dim_x = kX; wd.dim_y = kY; wd.dim_z = kZ;
	wd.jacobi_iterations = 8u; wd.enable_3d_gpu = true; // 1+1+8+1 = 11 batched passes/step
	fluid::WaterSolver water;
	if (!water.init(wd, mctx.runtime, mctx.has_metallib ? nullptr : "shaders/boil_water_metal4.metal").ok()) {
		r.backend = "Error"; r.detail = "water init failed"; return r;
	}
	const AdaptiveBudget bud = compute_adaptive_budget(ThermalLevel::Nominal, false, PowerMode::Performance, true);
	bool ok = water.inject_3d_velocity_impulse(kX / 2u, kY / 2u, kZ / 2u, 6.0f, SimdVec3(4.0f, 1.5f, -2.0f), 1.0f).ok() &&
	          water.step_3d_gpu(kDt60F, bud).ok();
	std::vector<double> ms, gms; ms.reserve(kSteps); gms.reserve(kSteps);
	fluid::WaterStepStats st{};
	for (uint32_t s = 0u; ok && s < kSteps; ++s) {
		const uint64_t t0 = core::now_ns(); ok = water.step_3d_gpu(kDt60F, bud).ok();
		ms.push_back(static_cast<double>(core::now_ns() - t0) * 1e-6);
		st = water.last_stats(); if (st.used_3d_gpu) gms.push_back(st.gpu_ms);
	}
	float pre = 0.0f, post = 0.0f, mx = 0.0f; uint32_t nf = 0u;
	const bool div_ok = ok && water.measure_3d_divergence(pre, post, mx, nf).ok();
	r.backend = st.used_3d_gpu ? "Metal4" : "Disabled"; finalize_timing(r, ms, gms);
	r.sanity_ok = div_ok && nf == 0u && std::isfinite(post) && std::isfinite(mx) &&
	              st.active_3d_dim_x == kX && st.active_3d_dim_y == kY && st.active_3d_dim_z == kZ && st.gpu_dispatches == 11u;
	char buf[64]; std::snprintf(buf, sizeof(buf), "passes=%u div=%.2e", st.gpu_dispatches, static_cast<double>(post));
	r.detail = r.sanity_ok ? buf : "step/sanity failed"; return r;
}

[[nodiscard]] BenchResult bench_metal_air_262k(const MetalContext &mctx) {
	constexpr uint32_t kDim = 64u, kSteps = 50u;
	BenchResult r{"Metal4Air262k", "B", {}, {}, static_cast<uint64_t>(kDim) * kDim * kDim, kSteps};
	fluid::AtmosphereDesc ad{}; ad.grid_nx = kDim; ad.grid_ny = kDim; ad.grid_nz = kDim;
	ad.cell_size = 1.0f; ad.vorticity_confinement = 1.5f; ad.ambient_wind = SimdVec3(4.0f, 0.0f, -2.0f);
	fluid::AirSolver air;
	if (!air.init(ad, mctx.runtime, mctx.has_metallib ? mctx.metallib_path.c_str() : nullptr).ok()) {
		r.backend = "Error"; r.detail = "air init failed"; return r;
	}
	air.inject_wake_impulse(matter::SpacePos::from_dvec3(math::SimdDVec3(32.0, 32.0, 32.0)), SimdVec3(0.0f, 18.0f, 6.0f), 6.0f);
	const AdaptiveBudget bud = compute_adaptive_budget(ThermalLevel::Nominal, false, PowerMode::Performance, true);
	double warm_ms = 0.0;
	bool ok = air.step(kDt60, bud, &warm_ms).ok();
	std::vector<double> ms, gms; ms.reserve(kSteps); gms.reserve(kSteps);
	for (uint32_t s = 0u; ok && s < kSteps; ++s) {
		double g = 0.0; const uint64_t t0 = core::now_ns(); ok = air.step(kDt60, bud, &g).ok();
		ms.push_back(static_cast<double>(core::now_ns() - t0) * 1e-6); if (air.using_gpu_path()) gms.push_back(g);
	}
	const fluid::WakeGridStats ws = air.wake_grid_stats();
	r.backend = air.using_gpu_path() ? "Metal4" : "CPU-Fallback"; finalize_timing(r, ms, gms);
	r.sanity_ok = ok && ws.nonfinite_count == 0u && std::isfinite(ws.max_speed) && std::isfinite(ws.max_vorticity);
	char buf[64]; std::snprintf(buf, sizeof(buf), "vmax=%.1f wmax=%.1f", static_cast<double>(ws.max_speed), static_cast<double>(ws.max_vorticity));
	r.detail = r.sanity_ok ? buf : "step/sanity failed"; return r;
}

// ---- Formatting & CLI ----

void print_table(const std::vector<BenchResult> &res, const HardwareTopology &topo, const std::string &gpu) {
	std::printf("Boil Benchmark Suite | %uP+%uE cores | %.1f GiB | GPU: %s\n",
		topo.perf_cores, topo.eff_cores, static_cast<double>(topo.ram_bytes) / (1024.0 * 1024.0 * 1024.0), gpu.c_str());
	std::printf("%-18s | %10s | %5s | %8s | %8s | %8s | %8s | %9s | %-12s | %-4s | %s\n",
		"scene", "elems", "steps", "avg_ms", "p50_ms", "p95_ms", "gpu_ms", "steps/s", "backend", "ok", "detail");
	std::printf("-------------------+------------+-------+----------+----------+----------+----------+-----------+--------------+------+------------------------\n");
	for (const auto &r : res) {
		char gbuf[16];
		if (r.has_gpu_ms) std::snprintf(gbuf, sizeof(gbuf), "%8.3f", r.gpu_avg_ms);
		else std::snprintf(gbuf, sizeof(gbuf), "%8s", "-");
		std::printf("%-18s | %10llu | %5u | %8.3f | %8.3f | %8.3f | %s | %9.1f | %-12s | %-4s | %s\n",
			r.name.c_str(), static_cast<unsigned long long>(r.elements), r.steps, r.avg_ms, r.p50_ms, r.p95_ms,
			gbuf, r.steps_per_sec, r.backend.c_str(), r.sanity_ok ? "PASS" : "FAIL", r.detail.c_str());
	}
}

void print_json(const std::vector<BenchResult> &res, const HardwareTopology &topo, const std::string &gpu) {
	std::printf("{\n  \"host\": {\"perf_cores\": %u, \"eff_cores\": %u, \"ram_bytes\": %llu, \"gpu\": \"%s\"},\n  \"results\": [\n",
		topo.perf_cores, topo.eff_cores, static_cast<unsigned long long>(topo.ram_bytes), gpu.c_str());
	for (std::size_t i = 0u; i < res.size(); ++i) {
		const auto &r = res[i];
		std::printf("    {\"scene\": \"%s\", \"category\": \"%s\", \"elements\": %llu, \"steps\": %u, "
			"\"avg_ms\": %.4f, \"p50_ms\": %.4f, \"p95_ms\": %.4f, \"gpu_ms\": ",
			r.name.c_str(), r.category.c_str(), static_cast<unsigned long long>(r.elements), r.steps, r.avg_ms, r.p50_ms, r.p95_ms);
		if (r.has_gpu_ms) std::printf("%.4f", r.gpu_avg_ms); else std::printf("null");
		std::printf(", \"steps_per_sec\": %.2f, \"backend\": \"%s\", \"sanity_ok\": %s, \"detail\": \"%s\"}%s\n",
			r.steps_per_sec, r.backend.c_str(), r.sanity_ok ? "true" : "false", r.detail.c_str(), (i + 1u < res.size()) ? "," : "");
	}
	std::printf("  ]\n}\n");
}

void print_usage(const char *argv0) {
	std::fprintf(stderr, "Usage: %s [--scene=NAME|all] [--json] [--metallib=PATH]\nScenes: Pyramid, ConvexVsMesh, HighSpeed, "
		"CharacterVirtual, SpaceOrbital1000, Metal4Rigid50k, Metal4Rigid100k, Metal4Cloth65k, Metal4Hair65k, Metal4Terrain1M, "
		"Metal4Water1M, Metal4Air262k\n", argv0);
}

} // namespace

int main(int argc, char **argv) {
	std::string scene = "all", cli_metallib;
	bool json_out = false;
	for (int i = 1; i < argc; ++i) {
		const std::string_view arg(argv[i]);
		if (arg == "--json") json_out = true;
		else if (arg.starts_with("--scene=")) scene = std::string(arg.substr(8u));
		else if (arg.starts_with("--metallib=")) cli_metallib = std::string(arg.substr(11u));
		else if (arg == "--help" || arg == "-h") { print_usage(argv[0]); return 0; }
		else { std::fprintf(stderr, "Unknown argument: %s\n", argv[i]); print_usage(argv[0]); return 2; }
	}
	const HardwareTopology topo = HardwareTopology::probe();
	JobScheduler sched;
	MetalContext mctx = init_metal_context(argv[0], cli_metallib);
	auto match = [&](std::string_view name) { return scene == "all" || scene == name; };
	std::vector<BenchResult> results;
	results.reserve(12u);

	if (match("Pyramid")) results.push_back(bench_pyramid(mctx)); if (match("ConvexVsMesh")) results.push_back(bench_convex_vs_mesh(mctx));
	if (match("HighSpeed")) results.push_back(bench_high_speed(mctx)); if (match("CharacterVirtual")) results.push_back(bench_character_virtual(mctx));
	if (match("SpaceOrbital1000")) results.push_back(bench_space_orbital_1000(mctx));
	if (match("Metal4Rigid50k")) results.push_back(bench_metal_rigid("Metal4Rigid50k", 50'000u, 20u, 0.25f, 0.60f, 28.0f, mctx));
	if (match("Metal4Rigid100k")) results.push_back(bench_metal_rigid("Metal4Rigid100k", 100'000u, 40u, 0.22f, 0.52f, 34.0f, mctx));
	if (match("Metal4Cloth65k")) results.push_back(bench_metal_cloth_65k(sched, mctx)); if (match("Metal4Hair65k")) results.push_back(bench_metal_hair_65k(sched, mctx));
	if (match("Metal4Terrain1M")) results.push_back(bench_metal_terrain_1m(mctx)); if (match("Metal4Water1M")) results.push_back(bench_metal_water_1m(mctx));
	if (match("Metal4Air262k")) results.push_back(bench_metal_air_262k(mctx));

	if (mctx.runtime != nullptr) { gpu::MetalRuntime::destroy(mctx.runtime); mctx.runtime = nullptr; }
	if (results.empty()) { std::fprintf(stderr, "Unknown scene: %s\n", scene.c_str()); print_usage(argv[0]); return 2; }
	if (json_out) print_json(results, topo, mctx.gpu_name);
	else print_table(results, topo, mctx.gpu_name);
	bool all_ok = true;
	for (const auto &r : results) all_ok = all_ok && r.sanity_ok;
	return all_ok ? 0 : 1;
}

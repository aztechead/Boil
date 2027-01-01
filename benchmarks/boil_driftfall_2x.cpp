// Boil Physics Engine — 2x Representative Driftfall World & Hybrid Craft Confirmation Benchmark
// SPDX-License-Identifier: MIT

#include <boil/boil.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using boil::AeroSurfaceDesc;
using boil::AtmosphereDesc;
using boil::BodyDesc;
using boil::BodyHandle;
using boil::CharacterDesc;
using boil::CompoundChildDesc;
using boil::ConstraintHandle;
using boil::FluidHandle;
using boil::FrameDesc;
using boil::FrameHandle;
using boil::GravitySourceDesc;
using boil::JointDesc;
using boil::JointKind;
using boil::MaterialDesc;
using boil::MaterialId;
using boil::MotionQuality;
using boil::MotionType;
using boil::PowerProfile;
using boil::Quatd;
using boil::Quatf;
using boil::ShapeHandle;
using boil::SoftBodyHandle;
using boil::TelemetrySnapshot;
using boil::TerrainDesc;
using boil::TerrainHandle;
using boil::Vec3d;
using boil::Vec3f;
using boil::VehicleDesc;
using boil::VehicleInputDesc;
using boil::WaterDesc;
using boil::WheelDesc;
using boil::WheelStateReport;
using boil::World;
using boil::WorldDesc;
using boil::WorldPos;

constexpr double kCellSize = 4096.0;
constexpr double kDt120 = 1.0 / 120.0;
constexpr double kPlanetR = 1'695'000.0;
constexpr double kG0 = 9.50;
constexpr double kPlanetMu = kG0 * kPlanetR * kPlanetR;
constexpr double kPlanetOmega = 0.015;
constexpr double kBudgetP95Ms = 4.0;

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

struct PillarReport {
	const char *name = "";
	uint32_t ticks = 0u;
	double avg_ms = 0.0;
	double p50_ms = 0.0;
	double p95_ms = 0.0;
	double max_ms = 0.0;
	double bp_us = 0.0;
	double np_us = 0.0;
	double slv_us = 0.0;
	double soft_us = 0.0;
	double fl_us = 0.0;
	double terr_us = 0.0;
	uint32_t active_bodies = 0u;
	uint32_t total_bodies = 0u;
	uint32_t nans = 0u;
	uint32_t tunnels = 0u;
	bool ok = false;
	char detail[192] = {};
};

const char *resolve_metallib(const char *cli_path) noexcept {
	if (cli_path != nullptr && cli_path[0] != '\0') return cli_path;
#ifdef BOIL_BENCH_METALLIB_PATH
	return BOIL_BENCH_METALLIB_PATH;
#else
	return "boil.metallib";
#endif
}

[[nodiscard]] double now_ms() noexcept {
	using Clock = std::chrono::steady_clock;
	return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}
[[nodiscard]] Vec3d to_abs(const WorldPos &p) noexcept {
	return {
		static_cast<double>(p.cell_x) * kCellSize + p.local_x,
		static_cast<double>(p.cell_y) * kCellSize + p.local_y,
		static_cast<double>(p.cell_z) * kCellSize + p.local_z};
}
[[nodiscard]] Vec3d add_d(Vec3d a, Vec3d b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
[[nodiscard]] Vec3d sub_d(Vec3d a, Vec3d b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
[[nodiscard]] Vec3d mul_d(Vec3d a, double s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
[[nodiscard]] double dot_d(Vec3d a, Vec3d b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] Vec3d cross_d(Vec3d a, Vec3d b) noexcept {
	return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] double len_d(Vec3d a) noexcept { return std::sqrt(dot_d(a, a)); }
[[nodiscard]] Vec3d rot_vec(Quatd q, Vec3d v) noexcept {
	const Vec3d u{q.x, q.y, q.z};
	const Vec3d t = mul_d(cross_d(u, v), 2.0);
	return add_d(add_d(v, mul_d(t, q.w)), cross_d(u, t));
}
[[nodiscard]] Quatd quat_axis_angle(Vec3d axis, double rad) noexcept {
	const double l = len_d(axis);
	if (l <= 0.0) return Quatd::identity();
	const double s = std::sin(0.5 * rad) / l;
	return Quatd{axis.x * s, axis.y * s, axis.z * s, std::cos(0.5 * rad)};
}
[[nodiscard]] Quatf quatf_axis_angle(Vec3f axis, float rad) noexcept {
	const float l = std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
	if (l <= 0.0f) return Quatf::identity();
	const float s = std::sin(0.5f * rad) / l;
	return Quatf{axis.x * s, axis.y * s, axis.z * s, std::cos(0.5f * rad)};
}
[[nodiscard]] double pitch_z_rad(const Quatd &q) noexcept {
	return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}
[[nodiscard]] bool is_finite3(Vec3d v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
[[nodiscard]] bool is_finite3f(Vec3f v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

void acc_snap(TelemetrySnapshot &acc, const TelemetrySnapshot &s) noexcept {
	acc.broadphase_us += s.broadphase_us;
	acc.narrowphase_us += s.narrowphase_us;
	acc.solver_us += s.solver_us;
	acc.soft_us += s.soft_us;
	acc.fluid_us += s.fluid_us;
	acc.terrain_us += s.terrain_us;
}

void finalize_report(PillarReport &r, std::vector<double> &ms, const TelemetrySnapshot &acc, const World &w) noexcept {
	r.ticks = static_cast<uint32_t>(ms.size());
	r.active_bodies = w.active_body_count();
	r.total_bodies = w.body_count();
	if (ms.empty()) return;
	double sum = 0.0;
	for (const double v : ms) sum += v;
	std::sort(ms.begin(), ms.end());
	r.avg_ms = sum / static_cast<double>(ms.size());
	r.p50_ms = ms[ms.size() / 2u];
	r.p95_ms = ms[std::min(ms.size() - 1u, (ms.size() * 95u) / 100u)];
	r.max_ms = ms.back();
	const double inv = 1.0 / static_cast<double>(std::max<uint32_t>(1u, r.ticks));
	r.bp_us = acc.broadphase_us * inv;
	r.np_us = acc.narrowphase_us * inv;
	r.slv_us = acc.solver_us * inv;
	r.soft_us = acc.soft_us * inv;
	r.fl_us = acc.fluid_us * inv;
	r.terr_us = acc.terrain_us * inv;
}

[[nodiscard]] AtmosphereDesc make_hydrostatic_atmo(bool spherical) noexcept {
	AtmosphereDesc atmo{};
	atmo.spherical = spherical;
	atmo.planet_center = WorldPos::from_meters(0.0, -kPlanetR, 0.0);
	atmo.planet_radius = kPlanetR;
	atmo.sea_level_y = 0.0;
	atmo.sea_level_density = 1.225;
	atmo.sea_level_pressure = 101325.0;
	atmo.gas_constant_r = 287.058;
	atmo.temperature_k = 288.15;
	atmo.adiabatic_index = 1.4;
	atmo.model = 2u;
	atmo.lapse_rate_k_per_m = 0.0065;
	atmo.tropopause_altitude_m = 11000.0;
	atmo.surface_gravity_m_s2 = kG0;
	atmo.vacuum_cutoff_altitude = 120000.0;
	atmo.ambient_wind = {4.0f, 0.0f, -2.0f};
	atmo.gust_strength = 1.5f;
	atmo.gust_frequency_hz = 0.25f;
	return atmo;
}

void build_coastal_heights(uint32_t w, uint32_t h, float cell_scale, std::vector<float> &out) {
	out.resize(static_cast<std::size_t>(w) * h, 0.0f);
	const float half_x = 0.5f * static_cast<float>(w - 1u) * cell_scale;
	const float half_z = 0.5f * static_cast<float>(h - 1u) * cell_scale;
	for (uint32_t gz = 0u; gz < h; ++gz) {
		for (uint32_t gx = 0u; gx < w; ++gx) {
			const float wx = static_cast<float>(gx) * cell_scale - half_x;
			const float wz = static_cast<float>(gz) * cell_scale - half_z;
			const float coast_t = std::clamp((wx - 22.0f) / 36.0f, 0.0f, 1.0f);
			const float base_y = 2.0f * (1.0f - coast_t) + (-4.0f) * coast_t;
			out[static_cast<std::size_t>(gz) * w + gx] = base_y + 0.25f * std::sin(wx * 0.06f) * std::cos(wz * 0.05f);
		}
	}
}

[[nodiscard]] World *make_world(uint32_t max_bodies, Vec3d grav, const char *metallib, bool gpu) noexcept {
	WorldDesc wd{};
	wd.max_bodies = max_bodies;
	wd.max_contacts = 131072u;
	wd.power_profile = gpu ? PowerProfile::Performance : PowerProfile::CpuOnly;
	wd.enable_metal_gpu = gpu;
	wd.metallib_path = metallib;
	wd.uniform_gravity = grav;
	auto res = World::create(wd);
	return res.ok() ? res.value() : nullptr;
}

[[nodiscard]] ShapeHandle build_stage1_compound_38(World &w) {
	const ShapeHandle core_cyl = w.create_cylinder_shape(8.0f, 2.0f, 0.05f).value();
	const ShapeHandle lox_cyl = w.create_cylinder_shape(6.0f, 2.0f, 0.05f).value();
	const ShapeHandle ring = w.create_cylinder_shape(0.6f, 2.05f, 0.04f).value();
	const ShapeHandle fin = w.create_box_shape({1.1f, 2.4f, 0.14f}, 0.02f).value();
	const ShapeHandle bell = w.create_tapered_cylinder_shape(0.85f, 0.35f, 0.65f, 0.02f).value();
	const ShapeHandle strut = w.create_box_shape({0.18f, 3.0f, 0.18f}, 0.02f).value();
	const ShapeHandle av_box = w.create_box_shape({0.35f, 0.45f, 0.25f}, 0.02f).value();
	const ShapeHandle copv = w.create_capsule_shape(0.55f, 0.22f).value();
	std::vector<CompoundChildDesc> ch;
	ch.reserve(38u);
	ch.push_back({core_cyl, {0.0f, -2.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({lox_cyl, {0.0f, 10.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({ring, {0.0f, -10.3f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({ring, {0.0f, 16.3f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	for (uint32_t i = 0u; i < 4u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kPiF * 0.5f);
		ch.push_back({fin, {std::cos(ang) * 2.9f, -7.8f, std::sin(ang) * 2.9f}, quatf_axis_angle({0.0f, 1.0f, 0.0f}, -ang), {1.0f, 1.0f, 1.0f}});
	}
	ch.push_back({bell, {0.0f, -11.5f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	for (uint32_t i = 0u; i < 8u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 8.0f);
		ch.push_back({bell, {std::cos(ang) * 1.25f, -11.5f, std::sin(ang) * 1.25f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	for (uint32_t i = 0u; i < 8u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 8.0f);
		ch.push_back({strut, {std::cos(ang) * 2.02f, 3.0f, std::sin(ang) * 2.02f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	for (uint32_t i = 0u; i < 8u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 8.0f);
		ch.push_back({copv, {std::cos(ang) * 1.75f, 13.5f, std::sin(ang) * 1.75f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	for (uint32_t i = 0u; i < 5u; ++i) {
		ch.push_back({av_box, {2.1f, -5.0f + static_cast<float>(i) * 4.5f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	return w.create_compound_shape(ch).value();
}

[[nodiscard]] ShapeHandle build_stage2_compound_38(World &w) {
	const ShapeHandle pod = w.create_tapered_cylinder_shape(1.6f, 1.1f, 2.0f, 0.04f).value();
	const ShapeHandle cargo = w.create_cylinder_shape(2.2f, 1.95f, 0.04f).value();
	const ShapeHandle shield = w.create_cylinder_shape(0.28f, 2.1f, 0.04f).value();
	const ShapeHandle rcs = w.create_box_shape({0.25f, 0.25f, 0.35f}, 0.02f).value();
	const ShapeHandle dock = w.create_cylinder_shape(0.35f, 0.7f, 0.02f).value();
	const ShapeHandle rib = w.create_box_shape({0.14f, 1.2f, 0.14f}, 0.02f).value();
	const ShapeHandle tank = w.create_sphere_shape(0.45f).value();
	const ShapeHandle panel = w.create_box_shape({0.55f, 0.08f, 0.35f}, 0.01f).value();
	std::vector<CompoundChildDesc> ch;
	ch.reserve(38u);
	ch.push_back({pod, {0.0f, 3.8f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({cargo, {0.0f, 0.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({shield, {0.0f, -2.4f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({dock, {0.0f, 5.7f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	for (uint32_t i = 0u; i < 4u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kPiF * 0.5f);
		ch.push_back({rcs, {std::cos(ang) * 2.05f, 1.8f, std::sin(ang) * 2.05f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	for (uint32_t i = 0u; i < 12u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 12.0f);
		ch.push_back({rib, {std::cos(ang) * 1.95f, 0.0f, std::sin(ang) * 1.95f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	for (uint32_t i = 0u; i < 8u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 8.0f);
		ch.push_back({tank, {std::cos(ang) * 1.45f, -1.3f, std::sin(ang) * 1.45f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	for (uint32_t i = 0u; i < 10u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 10.0f);
		ch.push_back({panel, {std::cos(ang) * 1.8f, 3.0f, std::sin(ang) * 1.8f}, quatf_axis_angle({0.0f, 1.0f, 0.0f}, -ang), {1.0f, 1.0f, 1.0f}});
	}
	return w.create_compound_shape(ch).value();
}

[[nodiscard]] ShapeHandle build_rover_compound_54(World &w) {
	const ShapeHandle deck = w.create_box_shape({1.35f, 0.25f, 3.2f}, 0.03f).value();
	const ShapeHandle cabin = w.create_box_shape({1.15f, 0.72f, 1.55f}, 0.04f).value();
	const ShapeHandle rail = w.create_box_shape({0.10f, 0.14f, 3.0f}, 0.01f).value();
	const ShapeHandle pack = w.create_box_shape({0.38f, 0.30f, 0.45f}, 0.02f).value();
	const ShapeHandle rtg = w.create_cylinder_shape(0.55f, 0.22f, 0.02f).value();
	const ShapeHandle arm = w.create_box_shape({0.12f, 0.12f, 0.85f}, 0.01f).value();
	const ShapeHandle dish = w.create_cylinder_shape(0.08f, 0.45f, 0.01f).value();
	const ShapeHandle bumper = w.create_box_shape({1.3f, 0.18f, 0.15f}, 0.02f).value();
	std::vector<CompoundChildDesc> ch;
	ch.reserve(54u);
	ch.push_back({deck, {0.0f, 0.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({cabin, {0.0f, 0.90f, 1.15f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({rail, {-1.25f, 0.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({rail, {1.25f, 0.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({bumper, {0.0f, 0.05f, 3.30f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({bumper, {0.0f, 0.05f, -3.30f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	for (uint32_t i = 0u; i < 12u; ++i) {
		ch.push_back({pack, {(i % 2u == 0u) ? -0.7f : 0.7f, 0.40f, -2.4f + static_cast<float>(i / 2u) * 0.95f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	for (uint32_t i = 0u; i < 4u; ++i) {
		ch.push_back({rtg, {(i % 2u == 0u) ? -0.8f : 0.8f, 0.85f, -2.2f - static_cast<float>(i / 2u) * 0.65f}, quatf_axis_angle({0.0f, 0.0f, 1.0f}, boil::units::kPiF * 0.5f), {1.0f, 1.0f, 1.0f}});
	}
	for (uint32_t i = 0u; i < 12u; ++i) {
		ch.push_back({arm, {(i % 2u == 0u) ? -1.4f : 1.4f, -0.18f, -2.5f + static_cast<float>(i / 2u) * 1.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	ch.push_back({dish, {-0.55f, 1.72f, 0.6f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({dish, {0.55f, 1.72f, 0.6f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	for (uint32_t i = 0u; i < 18u; ++i) {
		ch.push_back({pack, {-1.0f + static_cast<float>(i % 3u) * 1.0f, 0.30f, -2.2f + static_cast<float>(i / 3u) * 0.88f}, Quatf::identity(), {0.6f, 0.45f, 0.6f}});
	}
	return w.create_compound_shape(ch).value();
}

[[nodiscard]] ShapeHandle build_skylark_compound_44(World &w) {
	const ShapeHandle fuse = w.create_capsule_shape(4.2f, 0.95f).value();
	const ShapeHandle nose = w.create_tapered_cylinder_shape(1.6f, 0.25f, 0.95f, 0.03f).value();
	const ShapeHandle wing_box = w.create_box_shape({0.9f, 0.12f, 3.8f}, 0.02f).value();
	const ShapeHandle strake = w.create_box_shape({0.55f, 0.10f, 0.9f}, 0.02f).value();
	const ShapeHandle fin = w.create_box_shape({0.9f, 1.15f, 0.10f}, 0.02f).value();
	const ShapeHandle rib = w.create_box_shape({0.25f, 0.18f, 0.25f}, 0.01f).value();
	std::vector<CompoundChildDesc> ch;
	ch.reserve(44u);
	const Quatf along_x = quatf_axis_angle({0.0f, 0.0f, 1.0f}, -boil::units::kPiF * 0.5f);
	ch.push_back({fuse, {0.0f, 0.0f, 0.0f}, along_x, {1.0f, 1.0f, 1.0f}});
	ch.push_back({nose, {5.6f, 0.0f, 0.0f}, along_x, {1.0f, 1.0f, 1.0f}});
	ch.push_back({wing_box, {-0.6f, -0.25f, -4.4f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({wing_box, {-0.6f, -0.25f, 4.4f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({fin, {-4.4f, 1.35f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({strake, {-4.6f, 0.25f, -1.6f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({strake, {-4.6f, 0.25f, 1.6f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	for (uint32_t i = 0u; i < 37u; ++i) {
		ch.push_back({rib, {-4.0f + static_cast<float>(i % 19u) * 0.44f, -0.45f, (i < 19u) ? -0.95f : 0.95f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	return w.create_compound_shape(ch).value();
}

PillarReport run_pillar1(const char *metallib) {
	PillarReport r{};
	r.name = "P1_PlanetCoastal2x";
	World *w = make_world(4096u, {0.0, 0.0, 0.0}, metallib, false);
	if (!w) return r;
	const WorldPos center = WorldPos::from_meters(0.0, -kPlanetR, 0.0);
	(void)w->add_gravity_source(GravitySourceDesc{center, kPlanetMu, kPlanetR, 0.0, true});
	FrameDesc fd{};
	fd.local_angular_velocity = {0.0, kPlanetOmega, 0.0};
	const FrameHandle frame = w->create_frame(fd).value();
	(void)w->set_atmosphere(make_hydrostatic_atmo(true));
	const TerrainHandle planet = w->create_spherical_terrain(center, kPlanetR, 17u).value();
	const auto cr = w->apply_spherical_terrain_crater(planet, WorldPos::from_meters(0.0, 0.0, 0.0), 5.0e10f, 80.0f).value();
	const double sph_alt = w->sample_spherical_terrain_altitude(planet, WorldPos::from_meters(0.0, 0.0, 0.0)).value();

	MaterialDesc soil{};
	soil.hardness = 1.8e4f;
	soil.compaction = 0.25f;
	const MaterialId soil_mat = w->register_material(soil).value();
	std::vector<float> heights;
	build_coastal_heights(128u, 128u, 1.0f, heights);
	TerrainDesc td{};
	td.origin = WorldPos::from_meters(-63.5, 0.0, -63.5);
	td.width = 128u;
	td.height = 128u;
	td.cell_scale = {1.0f, 1.0f, 1.0f};
	td.initial_heights = heights.data();
	td.material = soil_mat;
	td.deformable = true;
	const TerrainHandle coast = w->create_terrain(td).value();
	(void)w->apply_terrain_level_pad(coast, WorldPos::from_meters(0.0, 0.0, 0.0), 10.0f, 3.0f, 2.0f, true);
	const auto pad_s = w->evaluate_plume_scour(coast, WorldPos::from_meters(0.0, 5.0, 0.0), {0.0f, -1.0f, 0.0f}, 2.0e5f, 0.6f, 0.1f, true).value();
	const auto soil_s = w->evaluate_plume_scour(coast, WorldPos::from_meters(-28.0, 5.0, 0.0), {0.0f, -1.0f, 0.0f}, 2.0e5f, 0.6f, 0.1f, true).value();

	WaterDesc wd{};
	wd.origin = WorldPos::from_meters(40.0, 0.0, 0.0);
	wd.cell_size = 1.0f;
	wd.dim_x = 40u;
	wd.dim_y = 12u;
	wd.dim_z = 40u;
	wd.surface_y = 0.0f;
	wd.rest_depth = 5.0f;
	wd.density = 1025.0f;
	wd.enable_3d_gpu = false;
	wd.auto_added_mass = true;
	(void)w->create_water_volume(wd);

	const ShapeHandle b_s = w->create_sphere_shape(0.8f).value();
	Rng rng;
	for (uint32_t i = 0u; i < 64u; ++i) {
		const double bx = rng.uniform(-55.0f, -18.0f), bz = rng.uniform(-50.0f, 50.0f);
		BodyDesc bd{};
		bd.shape = b_s;
		bd.motion_type = MotionType::Static;
		bd.position = WorldPos::from_meters(bx, w->sample_terrain_height(coast, bx, bz).value(), bz);
		bd.start_active = false;
		(void)w->create_body(bd);
	}
	BodyDesc mk{};
	mk.shape = w->create_box_shape({0.5f, 0.5f, 0.5f}).value();
	mk.frame = frame;
	mk.position = WorldPos::from_meters(-20.0, 6.0, 0.0);
	mk.mass = 50.0f;
	const BodyHandle mh = w->create_body(mk).value();

	AtmosphereDesc steady_atmo = make_hydrostatic_atmo(true);
	steady_atmo.gust_strength = 0.0f;
	(void)w->set_atmosphere(steady_atmo);

	std::vector<double> ms;
	ms.reserve(120u);
	TelemetrySnapshot acc{};
	bool ck_ok = false;
	bool replay_30_ok = false;
	for (uint32_t s = 0u; s < 120u; ++s) {
		const double t0 = now_ms();
		(void)w->step(kDt120);
		ms.push_back(now_ms() - t0);
		acc_snap(acc, w->telemetry());
		if (s == 29u) {
			const uint32_t ck_sz = w->export_checkpoint({}).value();
			std::vector<uint8_t> ck(ck_sz);
			(void)w->export_checkpoint(ck);
			const uint64_t h0 = w->state_hash();
			for (int i = 0; i < 20; ++i) (void)w->step(kDt120);
			const uint64_t h1 = w->state_hash();
			ck_ok = w->import_checkpoint(ck).ok() && (w->state_hash() == h0);
			for (int i = 0; i < 20; ++i) (void)w->step(kDt120);
			replay_30_ok = (w->state_hash() == h1);
			// Rewind back to tick 30 so the timing run continues cleanly across 120 unique ticks.
			(void)w->import_checkpoint(ck);
		}
	}
	// Also measure post-contact resting replay delta at tick 120 (BCK1 v2 clears manifold_cache on import).
	const uint32_t ck120_sz = w->export_checkpoint({}).value();
	std::vector<uint8_t> ck120(ck120_sz);
	(void)w->export_checkpoint(ck120);
	const uint64_t h120_0 = w->state_hash();
	for (int i = 0; i < 20; ++i) (void)w->step(kDt120);
	const Vec3d m1 = to_abs(w->get_body_pose(mh).value().position);
	const bool ck120_h0_ok = w->import_checkpoint(ck120).ok() && (w->state_hash() == h120_0);
	for (int i = 0; i < 20; ++i) (void)w->step(kDt120);
	const Vec3d m2 = to_abs(w->get_body_pose(mh).value().position);
	const double d_rest = len_d(sub_d(m2, m1));

	finalize_report(r, ms, acc, *w);
	r.ok = cr.deformed && (sph_alt > 1.0) && (pad_s.eroded_volume_m3 == 0.0f) && (soil_s.eroded_volume_m3 > 0.0f) && ck_ok && replay_30_ok && ck120_h0_ok;
	std::snprintf(r.detail, sizeof(r.detail), "cr=%.2fm pad=%.1f soil=%.4fm3 ck=%s rest_d=%.1e",
		sph_alt, pad_s.eroded_volume_m3, soil_s.eroded_volume_m3, (ck_ok && replay_30_ok) ? "OK" : "FAIL", d_rest);
	World::destroy(w);
	return r;
}

PillarReport run_pillar2(const char *metallib) {
	PillarReport r{};
	r.name = "P2_Hybrid76Chute1536";
	World *w = make_world(1024u, {0.0, -kG0, 0.0}, metallib, false);
	if (!w) return r;
	(void)w->set_atmosphere(make_hydrostatic_atmo(false));

	const ShapeHandle s1_sh = build_stage1_compound_38(*w);
	const ShapeHandle s2_sh = build_stage2_compound_38(*w);
	const ShapeHandle leg_sh = w->create_box_shape({0.20f, 1.6f, 0.20f}, 0.02f).value();
	const ShapeHandle anc_sh = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.02f).value();
	const BodyHandle floor = w->create_body(BodyDesc{.shape = w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value(), .motion_type = MotionType::Static, .start_active = false}).value();
	(void)floor;

	constexpr double kS1Dry = 38000.0, kS1Prop = 100000.0;
	const BodyHandle s1 = w->create_body(BodyDesc{
		.position = WorldPos::from_meters(0.0, 12.6, 0.0), .shape = s1_sh,
		.mass = static_cast<float>(kS1Dry + kS1Prop), .inertia_diag = {6.0e6f, 4.0e5f, 6.0e6f},
		.linear_damping = 0.0f, .angular_damping = 0.0f, .can_sleep = false}).value();
	const BodyHandle s2 = w->create_body(BodyDesc{
		.position = WorldPos::from_meters(0.0, 31.8, 0.0), .shape = s2_sh,
		.mass = 22400.0f, .inertia_diag = {1.5e5f, 5.0e4f, 1.5e5f},
		.linear_damping = 0.0f, .angular_damping = 0.0f, .can_sleep = false}).value();
	std::array<ConstraintHandle, 4u> clamps{};
	for (uint32_t i = 0u; i < 4u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kPiF * 0.5f);
		const float cx = std::cos(ang) * 3.0f, cz = std::sin(ang) * 3.0f;
		const BodyHandle ah = w->create_body(BodyDesc{.position = WorldPos::from_meters(cx, 0.5, cz), .shape = anc_sh, .motion_type = MotionType::Static, .start_active = false}).value();
		JointDesc cj{}; cj.kind = JointKind::Fixed; cj.body_a = ah; cj.body_b = s1;
		cj.local_pos_a = {0.0f, 1.0f, 0.0f}; cj.local_pos_b = {cx, -11.1f, cz}; cj.collide_connected = false;
		clamps[i] = w->create_joint(cj).value();
	}
	JointDesc dec{}; dec.kind = JointKind::Fixed; dec.body_a = s1; dec.body_b = s2;
	dec.local_pos_a = {0.0f, 16.9f, 0.0f}; dec.local_pos_b = {0.0f, -2.3f, 0.0f}; dec.collide_connected = false;
	const ConstraintHandle decoupler = w->create_joint(dec).value();
	for (uint32_t i = 0u; i < 6u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 6.0f);
		const float lx = std::cos(ang) * 2.25f, lz = std::sin(ang) * 2.25f;
		const BodyHandle leg = w->create_body(BodyDesc{.position = WorldPos::from_meters(lx, 29.8, lz), .shape = leg_sh, .mass = 120.0f, .inertia_diag = {120.0f, 15.0f, 120.0f}, .can_sleep = false}).value();
		JointDesc hj{}; hj.kind = JointKind::Hinge; hj.body_a = s2; hj.body_b = leg;
		hj.local_pos_a = {lx, -1.2f, lz}; hj.local_pos_b = {0.0f, 0.8f, 0.0f};
		hj.local_axis_a = {-std::sin(ang), 0.0f, std::cos(ang)}; hj.local_axis_b = hj.local_axis_a;
		hj.has_limits = true; hj.min_limit = -0.05f; hj.max_limit = 1.6f; hj.collide_connected = false;
		(void)w->create_joint(hj);
	}

	// 4-shard fairing split (conserving P & L), reentry Avcoat ablation, and ocean splashdown.
	const ShapeHandle shard_sh = w->create_box_shape({0.8f, 2.0f, 0.8f}, 0.02f).value();
	const Vec3d f_p0{0.0, 100.0, 0.0};
	const Vec3d f_w0{0.1, 0.2, -0.15};
	const BodyHandle fairing = w->create_body(BodyDesc{
		.position = WorldPos::from_vec3d(f_p0), .linear_velocity = {0.0, 120.0, 0.0}, .angular_velocity = f_w0,
		.shape = shard_sh, .mass = 2000.0f, .inertia_diag = {12000.0f, 12000.0f, 12000.0f},
		.linear_damping = 0.0f, .angular_damping = 0.0f}).value();
	const Vec3d P0{0.0, 2000.0 * 120.0, 0.0};
	const Vec3d L_spin0 = mul_d(f_w0, 12000.0);
	const auto sp1 = w->split_body_conserving_momentum(fairing, 0.5, {0.6, 0.0, 0.0}, {4000.0, 0.0, 0.0}, shard_sh, shard_sh).value();
	const double i_half_x = 6000.0, i_half_yz = 0.5 * (12000.0 - 2.0 * 1000.0 * 0.6 * 0.6);
	const Vec3d pa = to_abs(w->get_body_pose(sp1.child_a).value().position);
	const Vec3d pb = to_abs(w->get_body_pose(sp1.child_b).value().position);
	const Vec3d va = w->get_body_linear_velocity(sp1.child_a).value();
	const Vec3d vb = w->get_body_linear_velocity(sp1.child_b).value();
	const Vec3d wa = w->get_body_angular_velocity(sp1.child_a).value();
	const Vec3d wb = w->get_body_angular_velocity(sp1.child_b).value();
	const Vec3d L1 = add_d(
		add_d(cross_d(sub_d(pa, f_p0), mul_d(va, 1000.0)), Vec3d{i_half_x * wa.x, i_half_yz * wa.y, i_half_yz * wa.z}),
		add_d(cross_d(sub_d(pb, f_p0), mul_d(vb, 1000.0)), Vec3d{i_half_x * wb.x, i_half_yz * wb.y, i_half_yz * wb.z}));
	const double dl_abs = len_d(sub_d(L1, L_spin0));
	const auto sp2a = w->split_body_conserving_momentum(sp1.child_a, 0.5, {0.0, 0.0, 0.6}, {0.0, 0.0, 2000.0}, shard_sh, shard_sh).value();
	const auto sp2b = w->split_body_conserving_momentum(sp1.child_b, 0.5, {0.0, 0.0, 0.6}, {0.0, 0.0, -2000.0}, shard_sh, shard_sh).value();
	const double i_q_x = 0.5 * (i_half_x - 2.0 * 500.0 * 0.6 * 0.6);
	const double i_q_y = 0.5 * (i_half_yz - 2.0 * 500.0 * 0.6 * 0.6);
	const double i_q_z = 0.5 * i_half_yz;
	Vec3d P2{}, L2{};
	for (const BodyHandle sh : {sp2a.child_a, sp2a.child_b, sp2b.child_a, sp2b.child_b}) {
		const Vec3d pq = to_abs(w->get_body_pose(sh).value().position);
		const Vec3d vq = w->get_body_linear_velocity(sh).value();
		const Vec3d wq = w->get_body_angular_velocity(sh).value();
		P2 = add_d(P2, mul_d(vq, 500.0));
		L2 = add_d(L2, add_d(cross_d(sub_d(pq, f_p0), mul_d(vq, 500.0)), Vec3d{i_q_x * wq.x, i_q_y * wq.y, i_q_z * wq.z}));
	}
	const double dp_rel = len_d(sub_d(P2, P0)) / len_d(P0);
	const double dl_all = std::max(dl_abs, len_d(sub_d(L2, L_spin0)));

	const BodyHandle reentry_pod = w->create_body(BodyDesc{
		.position = WorldPos::from_meters(0.0, 32000.0, 0.0), .linear_velocity = {7500.0, 0.0, 0.0},
		.shape = w->create_sphere_shape(2.0f).value(), .mass = 22400.0f, .inertia_diag = {1.5e5f, 1.5e5f, 1.5e5f},
		.linear_damping = 0.0f, .angular_damping = 0.0f, .can_sleep = false}).value();
	(void)w->set_body_thermal_ablation(reentry_pod, true, 1.0f, 12.0f, 1800.0f, 1.8e7f, 1600.0f, 0.85f, 9728.0f);

	// 6x 16x16 = 1,536 soft-body parachute vertices (2 x 798!) with real cloth-local floor at world Y = 0.
	constexpr double kLanderY = 60.0, kDeployY = 70.0;
	const BodyHandle lander = w->create_body(BodyDesc{
		.position = WorldPos::from_meters(60.0, kLanderY, 0.0), .linear_velocity = {0.0, -18.0, 0.0},
		.shape = w->create_box_shape({1.6f, 1.2f, 1.6f}, 0.03f).value(),
		.mass = 900.0f, .inertia_diag = {1200.0f, 1400.0f, 1200.0f}, .linear_damping = 0.0f, .can_sleep = false}).value();
	const BodyHandle freefall = w->create_body(BodyDesc{
		.position = WorldPos::from_meters(120.0, kLanderY, 0.0), .linear_velocity = {0.0, -18.0, 0.0},
		.shape = w->create_box_shape({1.6f, 1.2f, 1.6f}, 0.03f).value(),
		.mass = 900.0f, .inertia_diag = {1200.0f, 1400.0f, 1200.0f}, .linear_damping = 0.0f, .can_sleep = false}).value();
	std::array<SoftBodyHandle, 6u> chutes{};
	uint32_t chute_verts = 0u;
	for (uint32_t i = 0u; i < 6u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 6.0f);
		const SoftBodyHandle sb = w->create_cloth_grid(
			WorldPos::from_meters(60.0 + std::cos(ang) * 8.0, kDeployY, std::sin(ang) * 8.0), 16u, 16u, 0.45f, 12.0f, false, true).value();
		(void)w->set_soft_body_params(sb, 0.01f, 1.0e-4f, 2.2f, 0.05f, 2u, 4u);
		(void)w->set_soft_body_floor(sb, true, -static_cast<float>(kDeployY));
		(void)w->set_soft_body_velocity(sb, {0.0f, -18.0f, 0.0f});
		const uint32_t corners[4] = {0u, 15u, 240u, 255u};
		for (const uint32_t v : corners) {
			(void)w->tether_soft_body_vertex(sb, v, lander, {static_cast<float>(std::cos(ang) * 1.1f), 1.2f, static_cast<float>(std::sin(ang) * 1.1f)}, 12.0f, 0.0f, true);
		}
		chutes[i] = sb;
		chute_verts += w->soft_body_vertex_count(sb).value();
	}

	// Separate ocean splashdown volume (tilted +20 deg capsule/barge) inside same world at X = 220 m.
	WaterDesc swd{};
	swd.origin = WorldPos::from_meters(220.0, 0.0, 0.0);
	swd.cell_size = 1.0f; swd.dim_x = 24u; swd.dim_y = 12u; swd.dim_z = 24u;
	swd.surface_y = 0.0f; swd.rest_depth = 6.0f; swd.density = 1025.0f; swd.viscosity = 0.1f;
	swd.enable_3d_gpu = false; swd.auto_added_mass = true;
	(void)w->create_water_volume(swd);
	const BodyHandle splash_cap = w->create_body(BodyDesc{
		.position = WorldPos::from_meters(220.0, 1.5, 0.0),
		.rotation = quat_axis_angle({0.0, 0.0, 1.0}, boil::units::deg_to_rad(20.0)),
		.linear_velocity = {0.0, -6.0, 0.0},
		.shape = w->create_box_shape({2.0f, 0.8f, 2.0f}, 0.05f).value(),
		.mass = 9000.0f, .inertia_diag = {18000.0f, 28000.0f, 18000.0f},
		.linear_damping = 0.0f, .angular_damping = 0.0f, .can_sleep = false}).value();

	std::vector<double> ms;
	ms.reserve(240u);
	TelemetrySnapshot acc{};
	float peak_clamp = 0.0f;
	double cur_mass = kS1Dry + kS1Prop;
	double pre_sep_gap = 0.0, post_sep_gap = 0.0;
	double pre_td_lander_v = 0.0, pre_td_freefall_v = 0.0;
	bool checked_pre_td = false;
	for (uint32_t t = 0u; t < 240u; ++t) {
		if (t == 24u) {
			for (const ConstraintHandle c : clamps) (void)w->set_joint_enabled(c, false);
		}
		if (t >= 24u && t < 210u) {
			cur_mass -= 150.0;
			const float mr = static_cast<float>(cur_mass / (kS1Dry + kS1Prop));
			(void)w->set_body_mass_properties_conserving_momentum(s1, static_cast<float>(cur_mass), {6.0e6f * mr, 4.0e5f * mr, 6.0e6f * mr}, {0.0, 0.002, 0.0});
		}
		if (t == 210u) {
			pre_sep_gap = to_abs(w->get_body_pose(s2).value().position).y - to_abs(w->get_body_pose(s1).value().position).y;
			(void)w->set_joint_enabled(decoupler, false);
			(void)w->apply_impulse(s2, {0.0, 2.0e5, 0.0});
			(void)w->apply_impulse(s1, {0.0, -2.0e5, 0.0});
		}
		(void)w->apply_force(s1, {0.0, 3.2e6, 0.0});
		const double t0 = now_ms();
		(void)w->step(kDt120);
		ms.push_back(now_ms() - t0);
		acc_snap(acc, w->telemetry());
		if (t < 24u) for (const ConstraintHandle c : clamps) peak_clamp = std::max(peak_clamp, w->get_joint_reaction(c).value().linear_impulse);
		if (t == 140u) {
			const double ly = to_abs(w->get_body_pose(lander).value().position).y;
			const double fy = to_abs(w->get_body_pose(freefall).value().position).y;
			if (ly > 5.0 && fy > 5.0) {
				pre_td_lander_v = std::abs(w->get_body_linear_velocity(lander).value().y);
				pre_td_freefall_v = std::abs(w->get_body_linear_velocity(freefall).value().y);
				checked_pre_td = true;
			}
		}
	}
	post_sep_gap = to_abs(w->get_body_pose(s2).value().position).y - to_abs(w->get_body_pose(s1).value().position).y;

	uint32_t nans = 0u;
	double canopy_y_sum = 0.0;
	uint32_t canopy_vn = 0u;
	std::vector<Vec3f> verts(256u);
	for (const SoftBodyHandle sb : chutes) {
		const Vec3d orig = to_abs(w->get_soft_body_origin(sb).value());
		const uint32_t n = w->get_soft_body_vertices(sb, verts).value();
		for (uint32_t i = 0u; i < n; ++i) {
			if (!is_finite3f(verts[i])) ++nans;
			else { canopy_y_sum += orig.y + static_cast<double>(verts[i].y); ++canopy_vn; }
		}
	}
	const double mean_canopy_y = (canopy_vn > 0u) ? (canopy_y_sum / static_cast<double>(canopy_vn)) : kDeployY;
	const auto sp_pose = w->get_body_pose(splash_cap).value();
	const double sp_y = to_abs(sp_pose.position).y;
	const double sp_roll_deg = std::abs(boil::units::rad_to_deg(pitch_z_rad(sp_pose.rotation)));
	const auto th = w->get_body_thermal_state(reentry_pod).value();
	const double s1_y = to_abs(w->get_body_pose(s1).value().position).y;
	finalize_report(r, ms, acc, *w);
	r.nans = nans;
	const bool sep_ok = (post_sep_gap > pre_sep_gap + 1.0);
	const bool chute_ok = checked_pre_td && (mean_canopy_y < kDeployY - 4.0) && (pre_td_lander_v < pre_td_freefall_v * 0.85);
	const bool splash_ok = (sp_y > -0.6 && sp_y < 1.2 && sp_roll_deg < 10.0);
	r.ok = (nans == 0u && chute_verts == 1536u && peak_clamp > 0.0f && s1_y > 30.0 && sep_ok && chute_ok && splash_ok &&
	        dp_rel < 1.0e-5 && dl_all < 1.0e-4 && th.surface_temp_k > 1050.0f && th.total_ablated_kg > 0.0f);
	std::snprintf(r.detail, sizeof(r.detail), "ch=%u v=%.1f/%.1f cy=%.1f dP=%.0e dL=%.0e sp=%.1fdeg",
		chute_verts, pre_td_lander_v, pre_td_freefall_v, mean_canopy_y, dp_rel, dl_all, sp_roll_deg);
	World::destroy(w);
	return r;
}

PillarReport run_pillar3(const char *metallib) {
	PillarReport r{};
	r.name = "P3_Rover54w12_Eva2x";
	World *w = make_world(512u, {0.0, -kG0, 0.0}, metallib, false);
	if (!w) return r;
	std::vector<float> heights(96u * 96u, 0.0f);
	TerrainDesc td{}; td.origin = WorldPos::from_meters(-47.5, 0.0, -47.5); td.width = 96u; td.height = 96u; td.cell_scale = {1.0f, 1.0f, 1.0f}; td.initial_heights = heights.data(); td.deformable = true;
	const TerrainHandle terrain = w->create_terrain(td).value();
	(void)w->apply_terrain_level_pad(terrain, WorldPos::from_meters(0.0, 0.0, 18.0), 8.0f, 3.0f, 0.6f, true);
	const uint64_t rev0 = w->terrain_revision(terrain);

	const BodyHandle chassis = w->create_body(BodyDesc{
		.position = WorldPos::from_meters(0.0, 1.25, -4.0), .shape = build_rover_compound_54(*w),
		.mass = 6368.0f, .inertia_diag = {28000.0f, 32000.0f, 12000.0f}, .linear_damping = 0.05f, .angular_damping = 0.08f, .can_sleep = false}).value();
	WheelDesc wheels[12]{};
	const float zs[6] = {2.5f, 1.5f, 0.5f, -0.5f, -1.5f, -2.5f};
	for (uint32_t i = 0u; i < 12u; ++i) {
		const uint32_t axle = i / 2u;
		wheels[i].local_attach = {(i % 2u == 0u) ? -1.45f : 1.45f, -0.25f, zs[axle]};
		wheels[i].min_len = 0.15f; wheels[i].max_len = 0.70f; wheels[i].spring_k = 42000.0f; wheels[i].damper_c = 6500.0f;
		wheels[i].wheel_radius = 0.50f; wheels[i].contact_width = 0.35f; wheels[i].is_driven = true;
		wheels[i].is_steerable = (axle <= 1u); wheels[i].is_handbraked = (axle >= 4u); wheels[i].max_steer_rad = 0.50f;
	}
	VehicleDesc vd{}; vd.chassis = chassis; vd.max_drive_torque = 18000.0f; vd.enable_ackermann = true; vd.bekker_compaction_resistance = 0.08f;
	const auto rover = w->create_vehicle(vd, wheels).value();
	(void)w->set_vehicle_input(rover, VehicleInputDesc{0.85f, 0.0f, 0.30f, 0.0f});

	CharacterDesc cd{}; cd.position = WorldPos::from_meters(-12.0, 1.0, 0.0); cd.radius = 0.30f; cd.half_height = 0.62f; cd.mass = 164.0f;
	const auto eva1 = w->create_character(cd).value();
	const BodyHandle cabin = w->create_body(BodyDesc{.position = WorldPos::from_meters(25.0, 10.0, 0.0), .angular_velocity = {0.0, 1.2, 0.0}, .shape = w->create_box_shape({4.0f, 0.4f, 4.0f}, 0.02f).value(), .motion_type = MotionType::Kinematic}).value();
	cd.position = WorldPos::from_meters(27.0, 11.4, 0.0); cd.apply_gravity = false;
	const auto eva2 = w->create_character(cd).value();
	(void)w->set_character_frame(eva2, cabin, true, true);
	const bool crouch_ok = w->set_character_shape(eva2, 0.35f, 0.30f).value();
	const Vec3d e2_p0 = to_abs(w->get_character_position(eva2).value());
	const BodyHandle post1 = w->create_body(BodyDesc{.position = WorldPos::from_meters(-15.0, 2.0, 0.0), .shape = w->create_sphere_shape(0.3f).value(), .mass = 150.0f}).value();
	const BodyHandle post2 = w->create_body(BodyDesc{.position = WorldPos::from_meters(25.0, 12.0, 0.0), .shape = w->create_sphere_shape(0.3f).value(), .mass = 150.0f}).value();
	const SoftBodyHandle t1 = w->create_cable_soft_body(WorldPos::from_meters(-15.0, 2.0, 0.0), 20u, {0.0f, 0.0f, 0.0f}, {3.0f, -0.5f, 0.0f}, 2.0f).value();
	const SoftBodyHandle t2 = w->create_cable_soft_body(WorldPos::from_meters(25.0, 12.0, 0.0), 20u, {0.0f, 0.0f, 0.0f}, {2.0f, -0.5f, 0.0f}, 2.0f).value();
	(void)w->pin_soft_body_vertex(t1, 0u, chassis, {-1.0f, 0.8f, 0.0f}, 0.0f);
	(void)w->tether_soft_body_vertex(t1, 19u, post1, {0.0f, 0.0f, 0.0f}, 1.0f, 0.0f, true);
	(void)w->pin_soft_body_vertex(t2, 0u, cabin, {0.0f, 0.5f, 0.0f}, 0.0f);
	(void)w->tether_soft_body_vertex(t2, 19u, post2, {0.0f, 0.0f, 0.0f}, 1.0f, 0.0f, true);

	WheelStateReport ws[12]{};
	std::vector<double> ms;
	ms.reserve(240u);
	TelemetrySnapshot acc{};
	bool ackermann_ok = false;
	double max_eva1_y = 0.0;
	for (uint32_t t = 0u; t < 240u; ++t) {
		if (t == 30u) (void)w->set_vehicle_input(rover, VehicleInputDesc{0.9f, 0.0f, 0.0f, 0.0f});
		(void)w->set_character_horizontal_velocity(eva1, {2.5, 0.0, 0.0});
		if (t == 25u) (void)w->jump_character(eva1, 5.5);
		const double t0 = now_ms();
		(void)w->step(kDt120);
		ms.push_back(now_ms() - t0);
		acc_snap(acc, w->telemetry());
		max_eva1_y = std::max(max_eva1_y, to_abs(w->get_character_position(eva1).value()).y);
		if (t == 15u) {
			(void)w->get_vehicle_wheels(rover, ws);
			ackermann_ok = (ws[1].steer_angle_rad > ws[0].steer_angle_rad);
		}
		if (t % 12u == 0u) {
			(void)w->get_vehicle_wheels(rover, ws);
			const auto pose = w->get_body_pose(chassis).value();
			const Vec3d rp = to_abs(pose.position);
			for (uint32_t wi = 0u; wi < 12u; ++wi) {
				if (ws[wi].grounded) {
					const Vec3d wp_off = rot_vec(pose.rotation, {wheels[wi].local_attach.x, wheels[wi].local_attach.y, wheels[wi].local_attach.z});
					(void)w->carve_terrain_rut(terrain, WorldPos::from_meters(rp.x + wp_off.x, 0.0, rp.z + wp_off.z), 0.35f, 0.06f);
				}
			}
		}
	}
	uint32_t nans = 0u;
	std::vector<Vec3f> tverts(20u);
	for (const SoftBodyHandle th : {t1, t2}) {
		const uint32_t n = w->get_soft_body_vertices(th, tverts).value();
		if (n != 20u) ++nans;
		for (uint32_t k = 0u; k < n; ++k) if (!is_finite3f(tverts[k])) ++nans;
	}
	const Vec3d e1_end = to_abs(w->get_character_position(eva1).value());
	const Vec3d e2_end = to_abs(w->get_character_position(eva2).value());
	const Vec3d e2_rel = sub_d(e2_end, to_abs(w->get_body_pose(cabin).value().position));
	const bool eva1_ok = is_finite3(e1_end) && max_eva1_y > 1.8 && e1_end.x > -10.0;
	const bool eva2_ok = is_finite3(e2_end) && crouch_ok && len_d(sub_d(e2_end, e2_p0)) > 1.0 && std::abs(std::hypot(e2_rel.x, e2_rel.z) - 2.0) < 0.05;
	const double rz = to_abs(w->get_body_pose(chassis).value().position).z;
	finalize_report(r, ms, acc, *w);
	r.nans = nans;
	r.ok = (nans == 0u && ackermann_ok && rz > 2.0 && w->terrain_revision(terrain) > rev0 && eva1_ok && eva2_ok);
	std::snprintf(r.detail, sizeof(r.detail), "z=%.2fm ack=%d e1=%.1f e2d=%.1f trev+%llu",
		rz, ackermann_ok ? 1 : 0, e1_end.x, len_d(sub_d(e2_end, e2_p0)), static_cast<unsigned long long>(w->terrain_revision(terrain) - rev0));
	World::destroy(w);
	return r;
}

PillarReport run_pillar4(const char *metallib) {
	PillarReport r{};
	r.name = "P4_Skylark44Aero";
	World *w = make_world(128u, {0.0, -kG0, 0.0}, metallib, false);
	if (!w) return r;
	(void)w->set_atmosphere(make_hydrostatic_atmo(false));
	const BodyHandle plane = w->create_body(BodyDesc{
		.position = WorldPos::from_meters(0.0, 2000.0, 0.0),
		.rotation = quat_axis_angle({0.0, 0.0, 1.0}, boil::units::deg_to_rad(5.0)),
		.linear_velocity = {125.0, 0.0, 0.0}, .shape = build_skylark_compound_44(*w),
		.mass = 11222.0f, .inertia_diag = {65000.0f, 120000.0f, 95000.0f},
		.linear_damping = 0.0f, .angular_damping = 0.0f, .can_sleep = false}).value();

	AeroSurfaceDesc wl{}; wl.body = plane; wl.local_cp = {0.15f, 0.0f, -3.5f}; wl.area = 18.0f; wl.cl_slope = 5.4f; wl.aspect_ratio = 8.0f; wl.oswald_efficiency = 0.85f; wl.cd0 = 0.015f; wl.chord_len = 2.1f;
	const uint32_t wl_i = w->add_aero_surface_ex(wl).value();
	AeroSurfaceDesc wr = wl; wr.local_cp = {0.15f, 0.0f, 3.5f};
	const uint32_t wr_i = w->add_aero_surface_ex(wr).value();
	const float inc = boil::units::deg_to_rad(-3.8f);
	AeroSurfaceDesc tail{}; tail.body = plane; tail.local_cp = {-4.8f, 0.1f, 0.0f};
	tail.local_normal = {-std::sin(inc), std::cos(inc), 0.0f}; tail.local_chord = {std::cos(inc), std::sin(inc), 0.0f};
	tail.area = 7.2f; tail.cl_slope = 4.2f; tail.aspect_ratio = 4.5f; tail.cd0 = 0.014f; tail.chord_len = 1.4f;
	tail.downwash_source_surface = wl_i; tail.downwash_factor = 0.40f;
	const uint32_t t_i = w->add_aero_surface_ex(tail).value();
	AeroSurfaceDesc el{}; el.body = plane; el.local_cp = {-4.2f, 0.0f, -2.5f}; el.area = 2.2f; el.cl_slope = 3.8f; el.aspect_ratio = 3.5f; el.cd0 = 0.012f;
	el.control_deflection_rad = boil::units::deg_to_rad(-1.5f); el.control_effectiveness = 0.65f;
	const uint32_t el_i = w->add_aero_surface_ex(el).value();
	AeroSurfaceDesc er = el; er.local_cp = {-4.2f, 0.0f, 2.5f};
	const uint32_t er_i = w->add_aero_surface_ex(er).value();

	std::vector<double> ms;
	ms.reserve(480u);
	TelemetrySnapshot acc{};
	double ld_sum = 0.0, min_p = 1e9, max_p = -1e9;
	uint32_t ld_samples = 0u;
	for (uint32_t t = 0u; t < 480u; ++t) {
		const double t0 = now_ms();
		(void)w->step(kDt120);
		ms.push_back(now_ms() - t0);
		acc_snap(acc, w->telemetry());
		const auto pose = w->get_body_pose(plane).value();
		const double p = boil::units::rad_to_deg(pitch_z_rad(pose.rotation));
		min_p = std::min(min_p, p); max_p = std::max(max_p, p);
		if (t >= 120u && (t % 20u == 0u)) {
			const auto dl = w->get_aero_surface_diag(wl_i), dr = w->get_aero_surface_diag(wr_i), dt = w->get_aero_surface_diag(t_i);
			const auto del = w->get_aero_surface_diag(el_i), der = w->get_aero_surface_diag(er_i);
			const Vec3d v_body = w->get_body_linear_velocity(plane).value();
			const Vec3f wind = w->sample_air(pose.position).wind_velocity;
			const Vec3d v_rel = sub_d(v_body, {wind.x, wind.y, wind.z});
			const double v_len = len_d(v_rel);
			if (v_len > 1.0) {
				const Vec3d v_hat = mul_d(v_rel, 1.0 / v_len);
				const Vec3d lift_tot = add_d(add_d(add_d(dl.lift_world, dr.lift_world), dt.lift_world), add_d(del.lift_world, der.lift_world));
				const Vec3d drag_tot = add_d(add_d(add_d(dl.drag_world, dr.drag_world), dt.drag_world), add_d(del.drag_world, der.drag_world));
				const Vec3d lift_perp = sub_d(lift_tot, mul_d(v_hat, dot_d(lift_tot, v_hat)));
				const double drag_along = -dot_d(drag_tot, v_hat);
				if (drag_along > 1e-6) { ld_sum += lift_perp.y / drag_along; ++ld_samples; }
			}
		}
	}
	const double mean_ld = (ld_samples > 0u) ? (ld_sum / static_cast<double>(ld_samples)) : 0.0;
	finalize_report(r, ms, acc, *w);
	r.ok = (ld_samples > 0u && mean_ld > 6.0 && min_p > -15.0 && max_p < 15.0);
	std::snprintf(r.detail, sizeof(r.detail), "L/D=%.2f (%u avg) p=[%.1f,%.1f]", mean_ld, ld_samples, min_p, max_p);
	World::destroy(w);
	return r;
}

PillarReport run_pillar5(const char *metallib) {
	PillarReport r{};
	r.name = "P5_Fleet32_Soak600";
	// CPU physics budget comparison runs with real Performance profile (Metal GPU ready for compute).
	World *w = make_world(16384u, {0.0, 0.0, 0.0}, metallib, true);
	if (!w) return r;
	bool gpu_ready = false, lib_loaded = false;
	w->get_gpu_status(gpu_ready, lib_loaded);

	const WorldPos center = WorldPos::from_meters(0.0, -kPlanetR, 0.0);
	(void)w->add_gravity_source(GravitySourceDesc{center, kPlanetMu, kPlanetR, 0.0, true});
	FrameDesc fd{}; fd.local_angular_velocity = {0.0, kPlanetOmega, 0.0};
	const FrameHandle frame = w->create_frame(fd).value();

	MaterialDesc soil{}; soil.hardness = 1.5e4f; soil.compaction = 0.2f; soil.friction_static = 0.65f; soil.friction_kinetic = 0.55f;
	const MaterialId soil_mat = w->register_material(soil).value();
	std::vector<float> heights;
	build_coastal_heights(192u, 192u, 2.0f, heights);
	TerrainDesc td{}; td.origin = WorldPos::from_meters(-191.0, 0.0, -191.0); td.width = 192u; td.height = 192u; td.cell_scale = {2.0f, 1.0f, 2.0f};
	td.initial_heights = heights.data(); td.material = soil_mat; td.deformable = true;
	const TerrainHandle coast = w->create_terrain(td).value();
	(void)w->set_terrain_auto_ablation(coast, true, 1.0e4f, 0.15f);
	const uint64_t rev0 = w->terrain_revision(coast);

	WaterDesc wd{};
	wd.origin = WorldPos::from_meters(64.0, 0.0, 0.0);
	wd.cell_size = 2.0f; wd.dim_x = 48u; wd.dim_y = 8u; wd.dim_z = 64u;
	wd.surface_y = 0.0f; wd.rest_depth = 6.0f; wd.density = 1025.0f;
	wd.enable_3d_gpu = false; wd.auto_added_mass = true;
	const FluidHandle ocean = w->create_water_volume(wd).value();

	// 512 static boulders (clear central diver aim lane so boulders don't deflect divers off-tile).
	const ShapeHandle b_sh0 = w->create_sphere_shape(0.6f).value();
	const ShapeHandle b_sh1 = w->create_box_shape({1.1f, 0.8f, 1.0f}, 0.04f).value();
	Rng rng;
	for (uint32_t i = 0u; i < 512u; ++i) {
		double bx = rng.uniform(-115.0f, 10.0f), bz = rng.uniform(-115.0f, 115.0f);
		if (bx > -82.0 && bx < -8.0 && bz > -68.0 && bz < 68.0) {
			bz = (bz < 0.0) ? (bz - 68.0) : (bz + 68.0);
			bz = std::clamp(bz, -118.0, 118.0);
		}
		BodyDesc bd{}; bd.shape = (i & 1u) ? b_sh0 : b_sh1; bd.motion_type = MotionType::Static;
		bd.position = WorldPos::from_meters(bx, w->sample_terrain_height(coast, bx, bz).value(), bz); bd.start_active = false;
		(void)w->create_body(bd);
	}

	// 16 articulated multi-body craft (1 compound core + 20 attached pods = 336 dynamic bodies).
	const ShapeHandle sub_box = w->create_box_shape({0.7f, 0.5f, 0.7f}, 0.02f).value();
	const ShapeHandle sub_cyl = w->create_cylinder_shape(0.8f, 0.5f, 0.02f).value();
	CompoundChildDesc core_parts[6] = {
		{sub_cyl, {0.0f, 0.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}},
		{sub_box, {0.0f, 1.1f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}},
		{sub_box, {1.0f, 0.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}},
		{sub_box, {-1.0f, 0.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}},
		{sub_box, {0.0f, 0.0f, 1.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}},
		{sub_box, {0.0f, 0.0f, -1.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}},
	};
	const ShapeHandle core_sh = w->create_compound_shape(core_parts).value();
	const ShapeHandle pod_sh = w->create_sphere_shape(0.32f).value();
	std::vector<BodyHandle> tracked, divers;
	tracked.reserve(352u); divers.reserve(16u);
	for (uint32_t c = 0u; c < 16u; ++c) {
		const double cx = -95.0 + static_cast<double>(c % 4u) * 24.0;
		// Keep craft rows outside central diver aim lane z in (-68, 68) on headland flanks.
		const double cz = (c < 8u) ? (-104.0 + static_cast<double>(c / 4u) * 24.0) : (80.0 + static_cast<double>((c - 8u) / 4u) * 24.0);
		const float cy = w->sample_terrain_height(coast, cx, cz).value() + 4.0f;
		const BodyHandle core_b = w->create_body(BodyDesc{
			.position = WorldPos::from_meters(cx, cy, cz), .shape = core_sh, .frame = frame,
			.mass = 4000.0f, .inertia_diag = {6000.0f, 6000.0f, 6000.0f}}).value();
		tracked.push_back(core_b);
		for (uint32_t p = 0u; p < 20u; ++p) {
			const float ang = static_cast<float>(p) * (boil::units::kTwoPiF / 20.0f);
			const float rx = std::cos(ang) * 2.1f, rz = std::sin(ang) * 2.1f;
			const BodyHandle pb = w->create_body(BodyDesc{
				.position = WorldPos::from_meters(cx + rx, cy, cz + rz), .shape = pod_sh, .frame = frame,
				.mass = 80.0f, .inertia_diag = {12.0f, 12.0f, 12.0f}}).value();
			tracked.push_back(pb);
			JointDesc jd{}; jd.kind = (p & 1u) ? JointKind::Hinge : JointKind::Fixed;
			jd.body_a = core_b; jd.body_b = pb; jd.local_pos_a = {rx, 0.0f, rz};
			jd.has_limits = true; jd.min_limit = -0.4f; jd.max_limit = 0.4f; jd.collide_connected = false;
			(void)w->create_joint(jd);
		}
	}

	// 16 LinearCast hypervelocity divers (180-400 m/s from 150-260 m alt) cleanly aimed onto tile headland & ocean.
	const ShapeHandle diver_sh = w->create_sphere_shape(0.95f).value();
	std::vector<uint8_t> diver_ocean(16u, 0u), impacted(16u, 0u), tunneled(16u, 0u), off_tile_f(16u, 0u);
	std::vector<double> prev_vy(16u, 0.0);
	std::vector<Vec3d> ocean_targets;
	for (uint32_t d = 0u; d < 16u; ++d) {
		const bool to_ocean = (d >= 10u);
		const double tx = to_ocean ? rng.uniform(62.0f, 95.0f) : rng.uniform(-75.0f, -15.0f);
		const double tz = rng.uniform(-60.0f, 60.0f);
		if (to_ocean) ocean_targets.push_back({tx, 0.0, tz});
		const double alt = rng.uniform(150.0f, 260.0f);
		const double spd = rng.uniform(180.0f, 400.0f);
		const BodyHandle db = w->create_body(BodyDesc{
			.position = WorldPos::from_meters(tx, alt, tz), .linear_velocity = {0.0, -spd, 0.0},
			.shape = diver_sh, .motion_quality = MotionQuality::LinearCast,
			.mass = 350.0f, .inertia_diag = {120.0f, 120.0f, 120.0f}, .linear_damping = 0.0f, .can_sleep = false}).value();
		divers.push_back(db);
		tracked.push_back(db);
		diver_ocean[d] = to_ocean ? 1u : 0u;
		prev_vy[d] = -spd;
	}

	constexpr uint32_t kTicks = 600u;
	std::vector<double> ms;
	ms.reserve(kTicks);
	TelemetrySnapshot acc{};
	double max_wave_eta = 0.0;
	for (uint32_t s = 0u; s < kTicks; ++s) {
		const double t0 = now_ms();
		(void)w->step(kDt120);
		ms.push_back(now_ms() - t0);
		acc_snap(acc, w->telemetry());
		for (uint32_t d = 0u; d < 16u; ++d) {
			const Vec3d p = to_abs(w->get_body_pose(divers[d]).value().position);
			const double vy = w->get_body_linear_velocity(divers[d]).value().y;
			if (!is_finite3(p)) continue;
			const auto th_r = w->sample_terrain_height(coast, p.x, p.z);
			if (!th_r.ok()) {
				off_tile_f[d] = 1u;
			} else {
				const double th = static_cast<double>(th_r.value());
				if (p.y < th - 1.5) tunneled[d] = 1u;
				if (p.y <= th + 2.5 || vy > prev_vy[d] + 5.0 || (diver_ocean[d] != 0u && p.y <= 1.0)) {
					impacted[d] = 1u;
				}
			}
			prev_vy[d] = vy;
		}
		if (s % 5u == 0u) {
			for (const Vec3d &ot : ocean_targets) {
				const auto ws = w->sample_water(ocean, WorldPos::from_meters(ot.x, -1.0, ot.z)).value();
				max_wave_eta = std::max(max_wave_eta, std::abs(static_cast<double>(ws.surface_y)));
			}
		}
	}

	uint32_t nans = 0u, tunnels = 0u, off_tile = 0u, impacts = 0u;
	for (const BodyHandle bh : tracked) {
		if (!is_finite3(to_abs(w->get_body_pose(bh).value().position))) ++nans;
	}
	for (uint32_t d = 0u; d < 16u; ++d) {
		tunnels += tunneled[d];
		off_tile += off_tile_f[d];
		impacts += impacted[d];
	}

	const uint64_t craters = w->terrain_revision(coast) - rev0;
	const uint32_t ejecta = w->terrain_auto_ejecta_count();
	finalize_report(r, ms, acc, *w);
	r.nans = nans;
	r.tunnels = tunnels;
	const bool budget_ok = (r.p95_ms <= kBudgetP95Ms);
	r.ok = (nans == 0u && tunnels == 0u && off_tile == 0u && impacts == 16u &&
	        max_wave_eta > 0.005 && craters > 0u && ejecta > 0u && budget_ok);
	const uint32_t dyn_total = (r.total_bodies >= 513u) ? (r.total_bodies - 513u) : 0u;
	const uint32_t dyn_sleep = (dyn_total >= r.active_bodies) ? (dyn_total - r.active_bodies) : 0u;
	std::snprintf(r.detail, sizeof(r.detail),
		"gpu=%d/%d imp=%u/16 trev+%llu ej=%u wave=%.3fm off=%u dyn=%u/%u(slp=%u)",
		gpu_ready ? 1 : 0, lib_loaded ? 1 : 0, impacts,
		static_cast<unsigned long long>(craters), ejecta, max_wave_eta, off_tile,
		r.active_bodies, dyn_total, dyn_sleep);
	World::destroy(w);
	return r;
}

void print_row(const PillarReport &r) {
	std::printf(
		"%-22s | %4u | %6.3f | %6.3f | %6.3f | %6.3f | bp=%5.0f np=%5.0f slv=%5.0f sft=%5.0f fl=%4.0f tr=%4.0f us | nan=%u tun=%u | %-4s | %s\n",
		r.name, r.ticks, r.avg_ms, r.p50_ms, r.p95_ms, r.max_ms,
		r.bp_us, r.np_us, r.slv_us, r.soft_us, r.fl_us, r.terr_us,
		r.nans, r.tunnels, r.ok ? "PASS" : "FAIL", r.detail);
}

} // namespace

int main(int argc, char **argv) {
	const char *cli_metallib = nullptr;
	for (int i = 1; i < argc; ++i) {
		if (std::strncmp(argv[i], "--metallib=", 11) == 0) cli_metallib = argv[i] + 11;
	}
	const char *metallib = resolve_metallib(cli_metallib);

	std::printf("Boil 2x Representative Driftfall World & Hybrid Craft Suite (120 Hz | p95 budget <= 4.0 ms)\n");
	std::printf("%-22s | %4s | %6s | %6s | %6s | %6s | %-57s | %-11s | %-4s | %s\n",
		"pillar", "tcks", "avg_ms", "p50_ms", "p95_ms", "max_ms", "phase breakdown (us/step)", "nan/tun", "ok", "detail");
	std::printf("-----------------------+------+--------+--------+--------+--------+-----------------------------------------------------------+-------------+------+------------------------------\n");

	bool all_ok = true;
	const std::array<PillarReport, 5u> results = {
		run_pillar1(metallib),
		run_pillar2(metallib),
		run_pillar3(metallib),
		run_pillar4(metallib),
		run_pillar5(metallib),
	};
	for (const PillarReport &rep : results) {
		print_row(rep);
		if (!rep.ok) all_ok = false;
	}
	const PillarReport &soak = results[4];
	const uint32_t dyn_total = (soak.total_bodies >= 513u) ? (soak.total_bodies - 513u) : 0u;
	const uint32_t dyn_sleeping = (dyn_total >= soak.active_bodies) ? (dyn_total - soak.active_bodies) : 0u;
	std::printf("\nFleet32 Budget Check: p95=%.3f ms vs Driftfall 4.000 ms target -> %s (dyn_active=%u, dyn_sleeping=%u, static=513, total=%u)\n",
		soak.p95_ms, (soak.p95_ms <= kBudgetP95Ms) ? "PASS" : "FAIL",
		soak.active_bodies, dyn_sleeping, soak.total_bodies);
	return all_ok ? 0 : 1;
}

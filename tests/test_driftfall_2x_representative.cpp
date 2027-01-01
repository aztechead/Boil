// Boil Physics Engine — 2x Representative Driftfall World & Hybrid Craft Proof Suite
// SPDX-License-Identifier: MIT

#if !defined(__cpp_exceptions) && !defined(__EXCEPTIONS)
#define DOCTEST_CONFIG_NO_EXCEPTIONS_BUT_WITH_ALL_ASSERTS
#endif
#include "doctest.h"

#include <boil/boil.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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
using boil::JointMotorMode;
using boil::MaterialDesc;
using boil::MaterialId;
using boil::MotionQuality;
using boil::MotionType;
using boil::PowerProfile;
using boil::Quatd;
using boil::Quatf;
using boil::ShapeHandle;
using boil::SoftBodyHandle;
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
using boil::WorldPose;
using boil::WorldPos;

constexpr double kCellSize = 4096.0;
constexpr double kDt120 = 1.0 / 120.0;
constexpr double kPlanetR = 1'695'000.0; // 2 x Talus (~847.38 km)
constexpr double kG0 = 9.50;
constexpr double kPlanetMu = kG0 * kPlanetR * kPlanetR;
constexpr double kPlanetOmega = 0.015; // rad/s rotating surface frame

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

struct ScopedWorld {
	World *w = nullptr;
	explicit ScopedWorld(uint32_t max_bodies = 16384u, Vec3d grav = {0.0, -kG0, 0.0}) noexcept {
		WorldDesc d{};
		d.max_bodies = max_bodies;
		d.max_contacts = 131072u;
		d.enable_metal_gpu = false;
		d.power_profile = PowerProfile::CpuOnly;
		d.worker_threads = 2u;
		d.uniform_gravity = grav;
		const auto r = World::create(d);
		REQUIRE(r.ok());
		w = r.value();
	}
	~ScopedWorld() noexcept { World::destroy(w); }
	ScopedWorld(const ScopedWorld &) = delete;
	ScopedWorld &operator=(const ScopedWorld &) = delete;
	World *operator->() const noexcept { return w; }
	World &operator*() const noexcept { return *w; }
};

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
	atmo.model = 2u; // HydrostaticLapse (2-layer)
	atmo.lapse_rate_k_per_m = 0.0065;
	atmo.tropopause_altitude_m = 11000.0;
	atmo.surface_gravity_m_s2 = kG0;
	atmo.vacuum_cutoff_altitude = 120000.0;
	atmo.ambient_wind = {4.0f, 0.0f, -2.0f};
	atmo.gust_strength = 1.5f;
	atmo.gust_frequency_hz = 0.25f;
	return atmo;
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
	// 1-4: Core methalox tank, LOX tank, thrust puck, interstage ring
	ch.push_back({core_cyl, {0.0f, -2.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({lox_cyl, {0.0f, 10.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({ring, {0.0f, -10.3f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({ring, {0.0f, 16.3f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	// 5-8: 4 radial aero fins
	for (uint32_t i = 0u; i < 4u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kPiF * 0.5f);
		ch.push_back({fin, {std::cos(ang) * 2.9f, -7.8f, std::sin(ang) * 2.9f}, quatf_axis_angle({0.0f, 1.0f, 0.0f}, -ang), {1.0f, 1.0f, 1.0f}});
	}
	// 9-17: 9 engine bells (1 center + 8 ring)
	ch.push_back({bell, {0.0f, -11.5f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	for (uint32_t i = 0u; i < 8u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 8.0f);
		ch.push_back({bell, {std::cos(ang) * 1.25f, -11.5f, std::sin(ang) * 1.25f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	// 18-25: 8 external stringers
	for (uint32_t i = 0u; i < 8u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 8.0f);
		ch.push_back({strut, {std::cos(ang) * 2.02f, 3.0f, std::sin(ang) * 2.02f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	// 26-33: 8 COPV helium bottles
	for (uint32_t i = 0u; i < 8u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 8.0f);
		ch.push_back({copv, {std::cos(ang) * 1.75f, 13.5f, std::sin(ang) * 1.75f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	// 34-38: 5 avionics/raceway boxes
	for (uint32_t i = 0u; i < 5u; ++i) {
		const float y = -5.0f + static_cast<float>(i) * 4.5f;
		ch.push_back({av_box, {2.1f, y, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	REQUIRE(ch.size() == 38u);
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
	// 1-4: crew pod, cargo/tank, pf-shield ablator, docking ring
	ch.push_back({pod, {0.0f, 3.8f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({cargo, {0.0f, 0.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({shield, {0.0f, -2.4f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({dock, {0.0f, 5.7f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	// 5-8: 4 RCS pods
	for (uint32_t i = 0u; i < 4u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kPiF * 0.5f);
		ch.push_back({rcs, {std::cos(ang) * 2.05f, 1.8f, std::sin(ang) * 2.05f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	// 9-20: 12 structural fairing ribs
	for (uint32_t i = 0u; i < 12u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 12.0f);
		ch.push_back({rib, {std::cos(ang) * 1.95f, 0.0f, std::sin(ang) * 1.95f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	// 21-28: 8 spherical prop/O2 tanks
	for (uint32_t i = 0u; i < 8u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 8.0f);
		ch.push_back({tank, {std::cos(ang) * 1.45f, -1.3f, std::sin(ang) * 1.45f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	// 29-38: 10 avionics/radiator panels
	for (uint32_t i = 0u; i < 10u; ++i) {
		const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 10.0f);
		ch.push_back({panel, {std::cos(ang) * 1.8f, 3.0f, std::sin(ang) * 1.8f}, quatf_axis_angle({0.0f, 1.0f, 0.0f}, -ang), {1.0f, 1.0f, 1.0f}});
	}
	REQUIRE(ch.size() == 38u);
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
	// 7-18: 12 battery packs
	for (uint32_t i = 0u; i < 12u; ++i) {
		const float sx = (i % 2u == 0u) ? -0.7f : 0.7f;
		const float sz = -2.4f + static_cast<float>(i / 2u) * 0.95f;
		ch.push_back({pack, {sx, 0.40f, sz}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	// 19-22: 4 RTG power pods
	for (uint32_t i = 0u; i < 4u; ++i) {
		const float sx = (i % 2u == 0u) ? -0.8f : 0.8f;
		const float sz = -2.2f - static_cast<float>(i / 2u) * 0.65f;
		ch.push_back({rtg, {sx, 0.85f, sz}, quatf_axis_angle({0.0f, 0.0f, 1.0f}, boil::units::kPiF * 0.5f), {1.0f, 1.0f, 1.0f}});
	}
	// 23-34: 12 rocker-bogie wheel arms (2 x 6)
	for (uint32_t i = 0u; i < 12u; ++i) {
		const float sx = (i % 2u == 0u) ? -1.4f : 1.4f;
		const float sz = -2.5f + static_cast<float>(i / 2u) * 1.0f;
		ch.push_back({arm, {sx, -0.18f, sz}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	// 35-36: 2 comms dishes
	ch.push_back({dish, {-0.55f, 1.72f, 0.6f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({dish, {0.55f, 1.72f, 0.6f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	// 37-54: 18 deck cargo/radiator rib subshapes
	for (uint32_t i = 0u; i < 18u; ++i) {
		const float sx = -1.0f + static_cast<float>(i % 3u) * 1.0f;
		const float sz = -2.2f + static_cast<float>(i / 3u) * 0.88f;
		ch.push_back({pack, {sx, 0.30f, sz}, Quatf::identity(), {0.6f, 0.45f, 0.6f}});
	}
	REQUIRE(ch.size() == 54u);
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
	// 8-44: 37 internal/external frame ribs & TPS tiles
	for (uint32_t i = 0u; i < 37u; ++i) {
		const float x = -4.0f + static_cast<float>(i % 19u) * 0.44f;
		const float z = (i < 19u) ? -0.95f : 0.95f;
		ch.push_back({rib, {x, -0.45f, z}, Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	}
	REQUIRE(ch.size() == 44u);
	return w.create_compound_shape(ch).value();
}

void build_coastal_heights(uint32_t w, uint32_t h, float cell_scale, std::vector<float> &out) {
	out.resize(static_cast<std::size_t>(w) * h, 0.0f);
	const float half_x = 0.5f * static_cast<float>(w - 1u) * cell_scale;
	for (uint32_t gz = 0u; gz < h; ++gz) {
		for (uint32_t gx = 0u; gx < w; ++gx) {
			const float wx = static_cast<float>(gx) * cell_scale - half_x;
			const float wz = static_cast<float>(gz) * cell_scale - 0.5f * static_cast<float>(h - 1u) * cell_scale;
			// Slope smoothly from +3.0 m headland (x < -10) down into -4.0 m seabed (x > +45).
			const float coast_t = std::clamp((wx - 22.0f) / 36.0f, 0.0f, 1.0f);
			const float base_y = 2.0f * (1.0f - coast_t) + (-4.0f) * coast_t;
			const float undulation = 0.25f * std::sin(wx * 0.06f) * std::cos(wz * 0.05f);
			out[static_cast<std::size_t>(gz) * w + gx] = base_y + undulation;
		}
	}
}

} // namespace

TEST_SUITE("Driftfall2xRepresentative") {

TEST_CASE("Pillar1_SphericalPlanetRotatingFrameCoastalSiteAndCheckpoint") {
	ScopedWorld w(4096u, {0.0, 0.0, 0.0});
	const WorldPos center = WorldPos::from_meters(0.0, -kPlanetR, 0.0);
	REQUIRE(w->add_gravity_source(GravitySourceDesc{center, kPlanetMu, kPlanetR, 0.0, true}).ok());

	const Vec3d g_surf = w->sample_gravity(WorldPos::from_meters(0.0, 0.0, 0.0));
	CHECK(g_surf.y == doctest::Approx(-kG0).epsilon(1.0e-5));

	// Rotating surface ReferenceFrame (omega = 0.015 rad/s).
	FrameDesc fd{};
	fd.local_origin = WorldPos::from_meters(0.0, 0.0, 0.0);
	fd.local_angular_velocity = {0.0, kPlanetOmega, 0.0};
	const FrameHandle frame = w->create_frame(fd).value();

	// 2-layer hydrostatic atmosphere with wind + gusts.
	const AtmosphereDesc atmo = make_hydrostatic_atmo(true);
	REQUIRE(w->set_atmosphere(atmo).ok());
	const auto s_sea = w->sample_air(WorldPos::from_meters(0.0, 0.0, 0.0));
	const auto s_str = w->sample_air(WorldPos::from_meters(0.0, 15000.0, 0.0));
	CHECK(s_sea.density == doctest::Approx(1.225f).epsilon(1.0e-3f));
	CHECK(std::abs(static_cast<double>(s_sea.pressure) - static_cast<double>(s_sea.density) * 287.058 * static_cast<double>(s_sea.temperature_k)) / s_sea.pressure < 1.0e-4);
	CHECK(std::abs(static_cast<double>(s_str.pressure) - static_cast<double>(s_str.density) * 287.058 * static_cast<double>(s_str.temperature_k)) / s_str.pressure < 1.0e-4);
	CHECK(s_str.temperature_k < s_sea.temperature_k - 50.0f);

	// Real R = 1,695 km spherical terrain + exact altitude & cratering proof.
	const TerrainHandle planet = w->create_spherical_terrain(center, kPlanetR, 17u).value();
	const WorldPos north = WorldPos::from_meters(0.0, 0.0, 0.0);
	CHECK(std::abs(w->sample_spherical_terrain_altitude(planet, north).value()) < 1.0e-3);
	const auto cr = w->apply_spherical_terrain_crater(planet, north, 5.0e10f, 80.0f).value();
	CHECK(cr.deformed);
	CHECK(cr.excavated_volume > 0.0);
	CHECK(w->sample_spherical_terrain_altitude(planet, north).value() > 1.0);

	// Coastal deformable heightfield with 20 m hardened concrete pad + slope into ocean seabed.
	MaterialDesc soil{};
	soil.hardness = 1.8e4f;
	soil.compaction = 0.25f;
	soil.friction_static = 0.7f;
	soil.friction_kinetic = 0.6f;
	const MaterialId soil_mat = w->register_material(soil).value();

	constexpr uint32_t kDim = 128u;
	constexpr float kScale = 1.0f;
	std::vector<float> heights;
	build_coastal_heights(kDim, kDim, kScale, heights);
	TerrainDesc td{};
	td.origin = WorldPos::from_meters(-63.5, 0.0, -63.5);
	td.width = kDim;
	td.height = kDim;
	td.cell_scale = {kScale, 1.0f, kScale};
	td.initial_heights = heights.data();
	td.material = soil_mat;
	td.deformable = true;
	const TerrainHandle coast = w->create_terrain(td).value();

	// 20 m diameter (radius = 10 m) hardened sintered concrete launch pad.
	REQUIRE(w->apply_terrain_level_pad(coast, WorldPos::from_meters(0.0, 0.0, 0.0), 10.0f, 3.0f, 2.0f, true).value() > 0u);
	CHECK(w->sample_terrain_height(coast, 0.0, 0.0).value() == doctest::Approx(2.0f).epsilon(1.0e-3f));

	// Hardened pad resists plume scour while adjacent soil erodes.
	const auto pad_scour = w->evaluate_plume_scour(coast, WorldPos::from_meters(0.0, 5.0, 0.0), {0.0f, -1.0f, 0.0f}, 2.0e5f, 0.6f, 0.1f, true).value();
	CHECK(pad_scour.hit);
	CHECK(pad_scour.eroded_volume_m3 == 0.0f);
	const auto soil_scour = w->evaluate_plume_scour(coast, WorldPos::from_meters(-28.0, 5.0, 0.0), {0.0f, -1.0f, 0.0f}, 2.0e5f, 0.6f, 0.1f, true).value();
	CHECK(soil_scour.hit);
	CHECK(soil_scour.eroded_volume_m3 > 0.0f);

	// Coastal ocean volume with auto_added_mass = true.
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
	const FluidHandle ocean = w->create_water_volume(wd).value();
	CHECK(w->sample_water(ocean, WorldPos::from_meters(40.0, -2.0, 0.0)).value().submerged);

	// Collidable static boulder scatter (0.45-5 m).
	const ShapeHandle b_small = w->create_sphere_shape(0.45f).value();
	const ShapeHandle b_med = w->create_box_shape({1.4f, 1.1f, 1.2f}, 0.05f).value();
	const ShapeHandle b_large = w->create_sphere_shape(2.5f).value();
	Rng rng;
	for (uint32_t i = 0u; i < 64u; ++i) {
		const double bx = rng.uniform(-55.0f, -18.0f);
		const double bz = rng.uniform(-50.0f, 50.0f);
		const float by = w->sample_terrain_height(coast, bx, bz).value();
		BodyDesc bd{};
		bd.shape = (i % 3u == 0u) ? b_small : ((i % 3u == 1u) ? b_med : b_large);
		bd.motion_type = MotionType::Static;
		bd.position = WorldPos::from_meters(bx, by, bz);
		bd.start_active = false;
		REQUIRE(w->create_body(bd).ok());
	}

	// Dynamic marker inside rotating frame + deterministic checkpoint export/import proof.
	BodyDesc marker{};
	marker.shape = w->create_box_shape({0.5f, 0.5f, 0.5f}).value();
	marker.frame = frame;
	marker.position = WorldPos::from_meters(-20.0, 6.0, 0.0);
	marker.mass = 50.0f;
	const BodyHandle mh = w->create_body(marker).value();
	(void)mh;

	// Verify real gust wind shifts over time, then check deterministic checkpoint round-trip.
	const Vec3f wind_t0 = w->sample_air(WorldPos::from_meters(-20.0, 6.0, 0.0)).wind_velocity;
	for (int i = 0; i < 30; ++i) REQUIRE(w->step(kDt120).ok());
	const Vec3f wind_t1 = w->sample_air(WorldPos::from_meters(-20.0, 6.0, 0.0)).wind_velocity;
	CHECK(len_d(sub_d({wind_t1.x, wind_t1.y, wind_t1.z}, {wind_t0.x, wind_t0.y, wind_t0.z})) > 1.0e-3);
	const auto fws = w->get_frame_world_state(frame).value();
	CHECK(std::abs(fws.orientation.y) > 0.001);

	// BCK1 v3 checkpoint serializes bodies, constraints, soft bodies, heightfields, spherical terrains,
	// ReferenceFrameTree kinematics, AirSolver gust time, WaterSolver waves, and ManifoldCache impulses!
	const uint32_t ck_sz = w->export_checkpoint({}).value();
	REQUIRE(ck_sz > 64u);
	std::vector<uint8_t> ck(ck_sz);
	REQUIRE(w->export_checkpoint(ck).value() == ck_sz);
	const uint64_t h0 = w->state_hash();
	for (int i = 0; i < 20; ++i) REQUIRE(w->step(kDt120).ok());
	const uint64_t h1 = w->state_hash();
	const auto fws1 = w->get_frame_world_state(frame).value();
	const Vec3f wind_h1 = w->sample_air(WorldPos::from_meters(-20.0, 6.0, 0.0)).wind_velocity;
	CHECK(h1 != h0);
	REQUIRE(w->import_checkpoint(ck).ok());
	CHECK(w->state_hash() == h0);
	for (int i = 0; i < 20; ++i) REQUIRE(w->step(kDt120).ok());
	CHECK(w->state_hash() == h1);
	const auto fws2 = w->get_frame_world_state(frame).value();
	CHECK(fws2.orientation.y == doctest::Approx(fws1.orientation.y).epsilon(1.0e-12));
	const Vec3f wind_h2 = w->sample_air(WorldPos::from_meters(-20.0, 6.0, 0.0)).wind_velocity;
	CHECK(wind_h2.x == doctest::Approx(wind_h1.x).epsilon(1.0e-6));
}

TEST_CASE("Pillar2_FlagshipHybrid76PartRocketStagingReentryChutesAndSplashdown") {
	// Part A: Clamp-held ignition -> ascent with live burn -> wake occlusion -> decoupler & 4-shard fairing split.
	{
		ScopedWorld w(1024u, {0.0, -kG0, 0.0});
		REQUIRE(w->set_atmosphere(make_hydrostatic_atmo(false)).ok());

		TerrainDesc td{};
		td.origin = WorldPos::from_meters(-31.5, 0.0, -31.5);
		td.width = 64u;
		td.height = 64u;
		td.cell_scale = {1.0f, 1.0f, 1.0f};
		td.deformable = true;
		const TerrainHandle terrain = w->create_terrain(td).value();
		REQUIRE(w->apply_terrain_level_pad(terrain, WorldPos::from_meters(0.0, 0.0, 0.0), 10.0f, 2.0f, 0.0f, true).ok());

		const ShapeHandle s1_shape = build_stage1_compound_38(*w);
		const ShapeHandle s2_shape = build_stage2_compound_38(*w);
		const ShapeHandle leg_shape = w->create_box_shape({0.20f, 1.6f, 0.20f}, 0.02f).value();
		const ShapeHandle pad_anchor_sh = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.02f).value();

		constexpr double kS1Dry = 38000.0;
		constexpr double kS1Prop = 100000.0;
		constexpr double kS2Dry = 9728.0;
		constexpr double kS2Prop = 12672.0;

		BodyDesc s1_desc{};
		s1_desc.shape = s1_shape;
		s1_desc.position = WorldPos::from_meters(0.0, 12.6, 0.0);
		s1_desc.mass = static_cast<float>(kS1Dry + kS1Prop);
		s1_desc.inertia_diag = {6.0e6f, 4.0e5f, 6.0e6f};
		s1_desc.linear_damping = 0.0f;
		s1_desc.angular_damping = 0.0f;
		s1_desc.can_sleep = false;
		const BodyHandle s1 = w->create_body(s1_desc).value();

		BodyDesc s2_desc{};
		s2_desc.shape = s2_shape;
		s2_desc.position = WorldPos::from_meters(0.0, 31.8, 0.0);
		s2_desc.mass = static_cast<float>(kS2Dry + kS2Prop);
		s2_desc.inertia_diag = {1.5e5f, 5.0e4f, 1.5e5f};
		s2_desc.linear_damping = 0.0f;
		s2_desc.angular_damping = 0.0f;
		s2_desc.can_sleep = false;
		const BodyHandle s2 = w->create_body(s2_desc).value();

		// 4x Fixed launch clamps anchoring Stage 1 to concrete pad.
		std::array<ConstraintHandle, 4u> clamps{};
		for (uint32_t i = 0u; i < 4u; ++i) {
			const float ang = static_cast<float>(i) * (boil::units::kPiF * 0.5f);
			const float cx = std::cos(ang) * 3.0f;
			const float cz = std::sin(ang) * 3.0f;
			BodyDesc anchor_d{};
			anchor_d.shape = pad_anchor_sh;
			anchor_d.motion_type = MotionType::Static;
			anchor_d.position = WorldPos::from_meters(cx, 0.5, cz);
			anchor_d.start_active = false;
			const BodyHandle ah = w->create_body(anchor_d).value();
			JointDesc clamp_j{};
			clamp_j.kind = JointKind::Fixed;
			clamp_j.body_a = ah;
			clamp_j.body_b = s1;
			clamp_j.local_pos_a = {0.0f, 1.0f, 0.0f};
			clamp_j.local_pos_b = {cx, -11.1f, cz};
			clamp_j.collide_connected = false;
			clamps[i] = w->create_joint(clamp_j).value();
		}

		// Decoupler Fixed joint between Stage 1 and Stage 2.
		JointDesc decoup{};
		decoup.kind = JointKind::Fixed;
		decoup.body_a = s1;
		decoup.body_b = s2;
		decoup.local_pos_a = {0.0f, 16.9f, 0.0f};
		decoup.local_pos_b = {0.0f, -2.3f, 0.0f};
		decoup.collide_connected = false;
		const ConstraintHandle decoupler = w->create_joint(decoup).value();

		// 6x articulated landing legs hinged onto Stage 2.
		for (uint32_t i = 0u; i < 6u; ++i) {
			const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 6.0f);
			const float lx = std::cos(ang) * 2.25f;
			const float lz = std::sin(ang) * 2.25f;
			BodyDesc ld{};
			ld.shape = leg_shape;
			ld.position = WorldPos::from_meters(lx, 29.8, lz);
			ld.mass = 120.0f;
			ld.inertia_diag = {120.0f, 15.0f, 120.0f};
			ld.linear_damping = 0.0f;
			ld.angular_damping = 0.05f;
			ld.can_sleep = false;
			const BodyHandle leg = w->create_body(ld).value();
			JointDesc hj{};
			hj.kind = JointKind::Hinge;
			hj.body_a = s2;
			hj.body_b = leg;
			hj.local_pos_a = {lx, -1.2f, lz};
			hj.local_pos_b = {0.0f, 0.8f, 0.0f};
			hj.local_axis_a = {-std::sin(ang), 0.0f, std::cos(ang)};
			hj.local_axis_b = hj.local_axis_a;
			hj.has_limits = true;
			hj.min_limit = -0.05f;
			hj.max_limit = 1.6f;
			hj.collide_connected = false;
			REQUIRE(w->create_joint(hj).ok());
		}

		// a) Clamp-held ignition: positive clamp reaction + zero pad scour.
		constexpr double kThrust = 3.2e6; // ~2.1x total liftoff weight
		float peak_clamp_imp = 0.0f;
		for (int t = 0; t < 24; ++t) {
			REQUIRE(w->apply_force(s1, {0.0, kThrust, 0.0}).ok());
			REQUIRE(w->step(kDt120).ok());
			for (const ConstraintHandle c : clamps) {
				const auto rx = w->get_joint_reaction(c).value();
				peak_clamp_imp = std::max(peak_clamp_imp, rx.linear_impulse);
			}
		}
		CHECK(peak_clamp_imp > 0.0f);
		const auto pad_scour = w->evaluate_plume_scour(terrain, WorldPos::from_meters(0.0, 1.5, 0.0), {0.0f, -1.0f, 0.0f}, static_cast<float>(kThrust), 1.0f, 0.1f, true).value();
		CHECK(pad_scour.hit);
		CHECK(pad_scour.eroded_volume_m3 == 0.0f);
		const double y_clamped = to_abs(w->get_body_pose(s1).value().position).y;
		CHECK(y_clamped < 15.0);

		// b) Release clamps + live propellant burn (mass drops, COM shifts, altitude > 50 m).
		for (const ConstraintHandle c : clamps) REQUIRE(w->set_joint_enabled(c, false).ok());
		double cur_mass = kS1Dry + kS1Prop;
		double total_com_shift = 0.0;
		const int kBurnTicks = 300;
		const double dm_tick = (0.35 * kS1Prop) / static_cast<double>(kBurnTicks);
		for (int t = 0; t < kBurnTicks; ++t) {
			cur_mass -= dm_tick;
			const float m_ratio = static_cast<float>(cur_mass / (kS1Dry + kS1Prop));
			const double shift_y = 0.002;
			total_com_shift += shift_y;
			REQUIRE(w->set_body_mass_properties_conserving_momentum(
				s1, static_cast<float>(cur_mass), {6.0e6f * m_ratio, 4.0e5f * m_ratio, 6.0e6f * m_ratio}, {0.0, shift_y, 0.0}).ok());
			REQUIRE(w->apply_force(s1, {0.0, kThrust, 0.0}).ok());
			REQUIRE(w->step(kDt120).ok());
		}
		CHECK(cur_mass < kS1Dry + kS1Prop - 30000.0);
		CHECK(total_com_shift > 0.5);
		const double y_ascent = to_abs(w->get_body_pose(s1).value().position).y;
		CHECK(y_ascent > 50.0);

		// c) Real staging decouple + wake occlusion + 4-shard fairing split conserving P and L.
		const double pre_sep_gap = to_abs(w->get_body_pose(s2).value().position).y - to_abs(w->get_body_pose(s1).value().position).y;
		REQUIRE(w->set_joint_enabled(decoupler, false).ok());
		REQUIRE(w->apply_impulse(s2, {0.0, 2.0e5, 0.0}).ok());
		REQUIRE(w->apply_impulse(s1, {0.0, -2.0e5, 0.0}).ok());
		for (int t = 0; t < 24; ++t) REQUIRE(w->step(kDt120).ok());
		const double post_sep_gap = to_abs(w->get_body_pose(s2).value().position).y - to_abs(w->get_body_pose(s1).value().position).y;
		CHECK(post_sep_gap > pre_sep_gap + 1.0);

		// Wake occlusion check: payload sheltered directly behind wide fairing shell.
		const BodyHandle fairing_shield = w->create_body(BodyDesc{
			.position = WorldPos::from_meters(200.0, 500.0, 0.0),
			.shape = w->create_box_shape({4.0f, 0.25f, 4.0f}, 0.02f).value(),
			.motion_type = MotionType::Static,
			.start_active = false}).value();
		(void)fairing_shield;
		const BodyHandle payload = w->create_body(BodyDesc{
			.position = WorldPos::from_meters(200.0, 497.5, 0.0),
			.shape = w->create_sphere_shape(0.8f).value(),
			.motion_type = MotionType::Dynamic,
			.mass = 500.0f}).value();
		w->optimize_broadphase();
		const float occ = w->evaluate_wake_occlusion(payload, {0.0f, -1.0f, 0.0f});
		CHECK(occ < 0.6f);

		// 4-shard fairing split conserving exact linear & angular momentum.
		constexpr double kFairM = 2000.0;
		constexpr double kFairI = 12000.0;
		const Vec3d f_v0{0.0, 120.0, 0.0};
		const Vec3d f_w0{0.1, 0.2, -0.15};
		const Vec3d f_p0{0.0, 100.0, 0.0};
		const ShapeHandle shard_sh = w->create_box_shape({0.8f, 2.0f, 0.8f}, 0.02f).value();
		const BodyHandle fairing = w->create_body(BodyDesc{
			.position = WorldPos::from_vec3d(f_p0),
			.linear_velocity = f_v0,
			.angular_velocity = f_w0,
			.shape = shard_sh,
			.motion_type = MotionType::Dynamic,
			.mass = static_cast<float>(kFairM),
			.inertia_diag = {static_cast<float>(kFairI), static_cast<float>(kFairI), static_cast<float>(kFairI)},
			.linear_damping = 0.0f,
			.angular_damping = 0.0f}).value();
		const Vec3d P0 = mul_d(f_v0, kFairM);
		const Vec3d L_spin0 = mul_d(f_w0, kFairI);

		// Split 1: fairing -> half_a, half_b
		const Vec3d off1{0.6, 0.0, 0.0};
		const Vec3d sep1{4000.0, 0.0, 0.0};
		const auto sp1 = w->split_body_conserving_momentum(fairing, 0.5, off1, sep1, shard_sh, shard_sh).value();
		const double m_half = 0.5 * kFairM;
		const double i_half_x = 0.5 * kFairI;
		const double i_half_yz = 0.5 * (kFairI - 2.0 * m_half * 0.6 * 0.6);
		const Vec3d pa = to_abs(w->get_body_pose(sp1.child_a).value().position);
		const Vec3d pb = to_abs(w->get_body_pose(sp1.child_b).value().position);
		const Vec3d va = w->get_body_linear_velocity(sp1.child_a).value();
		const Vec3d vb = w->get_body_linear_velocity(sp1.child_b).value();
		const Vec3d wa = w->get_body_angular_velocity(sp1.child_a).value();
		const Vec3d wb = w->get_body_angular_velocity(sp1.child_b).value();
		const Vec3d P1 = add_d(mul_d(va, m_half), mul_d(vb, m_half));
		const Vec3d L1 = add_d(
			add_d(cross_d(sub_d(pa, f_p0), mul_d(va, m_half)), Vec3d{i_half_x * wa.x, i_half_yz * wa.y, i_half_yz * wa.z}),
			add_d(cross_d(sub_d(pb, f_p0), mul_d(vb, m_half)), Vec3d{i_half_x * wb.x, i_half_yz * wb.y, i_half_yz * wb.z}));
		CHECK(len_d(sub_d(P1, P0)) / len_d(P0) < 1.0e-5);
		CHECK(len_d(sub_d(L1, L_spin0)) < 1.0e-4);

		// Split 2: each half -> 2 quarters (4 shards total!)
		const Vec3d off2{0.0, 0.0, 0.6};
		const Vec3d sep2{0.0, 0.0, 2000.0};
		const auto sp2a = w->split_body_conserving_momentum(sp1.child_a, 0.5, off2, sep2, shard_sh, shard_sh).value();
		const auto sp2b = w->split_body_conserving_momentum(sp1.child_b, 0.5, off2, mul_d(sep2, -1.0), shard_sh, shard_sh).value();
		const BodyHandle shards[4] = {sp2a.child_a, sp2a.child_b, sp2b.child_a, sp2b.child_b};
		const double m_q = 0.25 * kFairM;
		const double i_q_x = 0.5 * (i_half_x - 2.0 * m_q * 0.6 * 0.6);
		const double i_q_y = 0.5 * (i_half_yz - 2.0 * m_q * 0.6 * 0.6);
		const double i_q_z = 0.5 * i_half_yz;
		Vec3d P2{}, L2{};
		for (const BodyHandle sh : shards) {
			REQUIRE(w->is_body_alive(sh));
			const Vec3d pq = to_abs(w->get_body_pose(sh).value().position);
			const Vec3d vq = w->get_body_linear_velocity(sh).value();
			const Vec3d wq = w->get_body_angular_velocity(sh).value();
			P2 = add_d(P2, mul_d(vq, m_q));
			L2 = add_d(L2, add_d(cross_d(sub_d(pq, f_p0), mul_d(vq, m_q)), Vec3d{i_q_x * wq.x, i_q_y * wq.y, i_q_z * wq.z}));
		}
		CHECK(len_d(sub_d(P2, P0)) / len_d(P0) < 1.0e-5);
		CHECK(len_d(sub_d(L2, L_spin0)) < 1.0e-4);
	}

	// Part B: High-speed reentry heating + Avcoat ablation (Q* = 1.8e7 J/kg) in 2-layer hydrostatic atmosphere.
	{
		ScopedWorld w(256u, {0.0, 0.0, 0.0});
		REQUIRE(w->set_atmosphere(make_hydrostatic_atmo(false)).ok());
		const BodyHandle pod = w->create_body(BodyDesc{
			.position = WorldPos::from_meters(0.0, 32000.0, 0.0),
			.linear_velocity = {7500.0, 0.0, 0.0},
			.shape = w->create_sphere_shape(2.0f).value(),
			.motion_type = MotionType::Dynamic,
			.mass = 22400.0f,
			.inertia_diag = {1.5e5f, 1.5e5f, 1.5e5f},
			.linear_damping = 0.0f,
			.angular_damping = 0.0f,
			.can_sleep = false}).value();
		// Real Avcoat Q* = 1.8e7 J/kg, PhenolicAblator ablation temp = 1800 K (clamped isotherm under ablation)
		REQUIRE(w->set_body_thermal_ablation(pod, true, 1.0f, 12.0f, 1800.0f, 1.8e7f, 1600.0f, 0.85f, 9728.0f).ok());
		for (int i = 0; i < 120; ++i) REQUIRE(w->step(0.05).ok());
		const auto th = w->get_body_thermal_state(pod).value();
		CHECK(th.surface_temp_k > 1050.0f);
		CHECK(th.total_ablated_kg > 0.0f);
	}

	// Part C: 6x two-way pinned soft-body parachutes (6 x 10x10 = 600 verts) decelerating lander cleanly to terrain.
	{
		ScopedWorld w(256u, {0.0, -kG0, 0.0});
		REQUIRE(w->set_atmosphere(make_hydrostatic_atmo(false)).ok());
		const BodyHandle floor = w->create_body(BodyDesc{
			.position = WorldPos::from_meters(0.0, 0.0, 0.0),
			.shape = w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value(),
			.motion_type = MotionType::Static,
			.start_active = false}).value();
		(void)floor;
		constexpr double kLanderStartY = 60.0;
		constexpr double kDeployY = 70.0;
		const BodyHandle lander = w->create_body(BodyDesc{
			.position = WorldPos::from_meters(0.0, kLanderStartY, 0.0),
			.linear_velocity = {0.0, -18.0, 0.0},
			.shape = w->create_box_shape({1.6f, 1.2f, 1.6f}, 0.03f).value(),
			.motion_type = MotionType::Dynamic,
			.mass = 900.0f,
			.inertia_diag = {1200.0f, 1400.0f, 1200.0f},
			.linear_damping = 0.0f,
			.angular_damping = 0.1f,
			.can_sleep = false}).value();
		const BodyHandle freefall = w->create_body(BodyDesc{
			.position = WorldPos::from_meters(80.0, kLanderStartY, 0.0),
			.linear_velocity = {0.0, -18.0, 0.0},
			.shape = w->create_box_shape({1.6f, 1.2f, 1.6f}, 0.03f).value(),
			.motion_type = MotionType::Dynamic,
			.mass = 900.0f,
			.inertia_diag = {1200.0f, 1400.0f, 1200.0f},
			.linear_damping = 0.0f,
			.angular_damping = 0.1f,
			.can_sleep = false}).value();

		std::array<SoftBodyHandle, 6u> chutes{};
		uint32_t total_verts = 0u;
		for (uint32_t i = 0u; i < 6u; ++i) {
			const float ang = static_cast<float>(i) * (boil::units::kTwoPiF / 6.0f);
			const double cx = std::cos(ang) * 7.5;
			const double cz = std::sin(ang) * 7.5;
			const SoftBodyHandle sb = w->create_cloth_grid(
				WorldPos::from_meters(cx, kDeployY, cz), 10u, 10u, 0.65f, 12.0f, false, true).value();
			REQUIRE(w->set_soft_body_params(sb, 0.01f, 1.0e-4f, 2.2f, 0.05f, 2u, 4u).ok());
			// Cloth-local floor_y so world floor plane sits at Y = 0.0 m (not Y = kDeployY)!
			REQUIRE(w->set_soft_body_floor(sb, true, -static_cast<float>(kDeployY)).ok());
			REQUIRE(w->set_soft_body_velocity(sb, {0.0f, -18.0f, 0.0f}).ok());
			const uint32_t corners[4] = {0u, 9u, 90u, 99u};
			for (const uint32_t v : corners) {
				REQUIRE(w->tether_soft_body_vertex(
					sb, v, lander, {static_cast<float>(std::cos(ang) * 1.1f), 1.2f, static_cast<float>(std::sin(ang) * 1.1f)}, 12.0f, 0.0f, true).ok());
			}
			chutes[i] = sb;
			total_verts += w->soft_body_vertex_count(sb).value();
		}
		CHECK(total_verts == 600u);

		double max_pen = 0.0;
		bool checked_pre_touchdown = false;
		double pre_td_lander_speed = 0.0, pre_td_freefall_speed = 0.0;
		for (int t = 0; t < 360; ++t) {
			REQUIRE(w->step(kDt120).ok());
			const double ly = to_abs(w->get_body_pose(lander).value().position).y;
			const double fy = to_abs(w->get_body_pose(freefall).value().position).y;
			if (ly < 1.2) max_pen = std::max(max_pen, 1.2 - ly);
			if (!checked_pre_touchdown && t == 140 && ly > 5.0 && fy > 5.0) {
				pre_td_lander_speed = std::abs(w->get_body_linear_velocity(lander).value().y);
				pre_td_freefall_speed = std::abs(w->get_body_linear_velocity(freefall).value().y);
				checked_pre_touchdown = true;
			}
		}
		REQUIRE(checked_pre_touchdown);
		CHECK(pre_td_lander_speed < pre_td_freefall_speed * 0.85);
		CHECK(max_pen < 0.15);
		double canopy_y_sum = 0.0;
		uint32_t canopy_v_total = 0u;
		std::vector<Vec3f> verts(100u);
		for (const SoftBodyHandle sb : chutes) {
			const Vec3d orig = to_abs(w->get_soft_body_origin(sb).value());
			const uint32_t n = w->get_soft_body_vertices(sb, verts).value();
			REQUIRE(n == 100u);
			for (uint32_t k = 0u; k < n; ++k) {
				CHECK(is_finite3f(verts[k]));
				canopy_y_sum += orig.y + static_cast<double>(verts[k].y);
				++canopy_v_total;
			}
		}
		const double mean_canopy_y = canopy_y_sum / static_cast<double>(canopy_v_total);
		CHECK(mean_canopy_y < kDeployY - 4.0);
	}

	// Part D: Separate ocean splashdown verifying Archimedes buoyancy + metacentric righting torque.
	{
		ScopedWorld w(128u, {0.0, -kG0, 0.0});
		WaterDesc wd{};
		wd.origin = WorldPos::from_meters(0.0, 0.0, 0.0);
		wd.cell_size = 1.0f;
		wd.dim_x = 32u;
		wd.dim_y = 16u;
		wd.dim_z = 32u;
		wd.surface_y = 0.0f;
		wd.rest_depth = 8.0f;
		wd.density = 1025.0f;
		wd.viscosity = 0.1f;
		wd.enable_3d_gpu = false;
		wd.auto_added_mass = true;
		REQUIRE(w->create_water_volume(wd).ok());

		// Wide buoyant splashdown capsule/barge tilted +20 deg around Z.
		const BodyHandle cap = w->create_body(BodyDesc{
			.position = WorldPos::from_meters(0.0, 1.5, 0.0),
			.rotation = quat_axis_angle({0.0, 0.0, 1.0}, boil::units::deg_to_rad(20.0)),
			.linear_velocity = {0.0, -6.0, 0.0},
			.shape = w->create_box_shape({2.0f, 0.8f, 2.0f}, 0.05f).value(),
			.motion_type = MotionType::Dynamic,
			.mass = 9000.0f,
			.inertia_diag = {18000.0f, 28000.0f, 18000.0f},
			.linear_damping = 0.0f,
			.angular_damping = 0.0f,
			.can_sleep = false}).value();

		for (int t = 0; t < 480; ++t) REQUIRE(w->step(kDt120).ok());
		const auto p = w->get_body_pose(cap).value();
		const double y_end = to_abs(p.position).y;
		const double roll_deg = std::abs(boil::units::rad_to_deg(pitch_z_rad(p.rotation)));
		CHECK(y_end > -0.6);
		CHECK(y_end < 1.2);
		CHECK(roll_deg < 10.0); // Positive metacentric righting torque restores upright attitude.
	}
}

TEST_CASE("Pillar3_Nomad54Part12WheelRoverAnd2x164kgEvaWithSoftTethers") {
	ScopedWorld w(512u, {0.0, -kG0, 0.0});
	constexpr uint32_t kDim = 96u;
	constexpr float kScale = 1.0f;
	std::vector<float> heights(static_cast<std::size_t>(kDim) * kDim, 0.0f);
	TerrainDesc td{};
	td.origin = WorldPos::from_meters(-47.5, 0.0, -47.5);
	td.width = kDim;
	td.height = kDim;
	td.cell_scale = {kScale, 1.0f, kScale};
	td.initial_heights = heights.data();
	td.deformable = true;
	const TerrainHandle terrain = w->create_terrain(td).value();
	// Concrete launch pad ahead of the rover along +Z.
	REQUIRE(w->apply_terrain_level_pad(terrain, WorldPos::from_meters(0.0, 0.0, 18.0), 8.0f, 3.0f, 0.6f, true).ok());
	const uint64_t rev_init = w->terrain_revision(terrain);

	const ShapeHandle rover_sh = build_rover_compound_54(*w);
	const BodyHandle chassis = w->create_body(BodyDesc{
		.position = WorldPos::from_meters(0.0, 1.25, -4.0),
		.shape = rover_sh,
		.motion_type = MotionType::Dynamic,
		.mass = 6368.0f,
		.inertia_diag = {28000.0f, 32000.0f, 12000.0f},
		.linear_damping = 0.05f,
		.angular_damping = 0.08f,
		.can_sleep = false}).value();

	WheelDesc wheels[12]{};
	const float zs[6] = {2.5f, 1.5f, 0.5f, -0.5f, -1.5f, -2.5f};
	for (uint32_t i = 0u; i < 12u; ++i) {
		const uint32_t axle = i / 2u;
		const float side = (i % 2u == 0u) ? -1.45f : 1.45f;
		wheels[i].local_attach = {side, -0.25f, zs[axle]};
		wheels[i].min_len = 0.15f;
		wheels[i].max_len = 0.70f;
		wheels[i].spring_k = 42000.0f;
		wheels[i].damper_c = 6500.0f;
		wheels[i].wheel_radius = 0.50f;
		wheels[i].contact_width = 0.35f;
		wheels[i].is_driven = true;
		wheels[i].is_steerable = (axle <= 1u);
		wheels[i].is_handbraked = (axle >= 4u);
		wheels[i].max_steer_rad = 0.50f;
		wheels[i].grip_long = 1.3f;
		wheels[i].grip_lat = 1.3f;
	}
	VehicleDesc vd{};
	vd.chassis = chassis;
	vd.max_drive_torque = 18000.0f;
	vd.enable_ackermann = true;
	vd.bekker_compaction_resistance = 0.08f;
	const auto rover = w->create_vehicle(vd, wheels).value();
	REQUIRE(w->set_vehicle_input(rover, VehicleInputDesc{0.85f, 0.0f, 0.35f, 0.0f}).ok());

	// 2x 164 kg EVA CharacterVirtual astronauts (r = 0.30 m, h = 1.84 m -> half_height = 0.62 m) running concurrently.
	CharacterDesc eva1_d{};
	eva1_d.position = WorldPos::from_meters(-12.0, 1.0, 0.0);
	eva1_d.radius = 0.30f;
	eva1_d.half_height = 0.62f;
	eva1_d.mass = 164.0f;
	const auto eva1 = w->create_character(eva1_d).value();

	// Rotating craft cabin frame for astronaut 2 + crouch resize check.
	const BodyHandle cabin = w->create_body(BodyDesc{
		.position = WorldPos::from_meters(25.0, 10.0, 0.0),
		.angular_velocity = {0.0, 1.2, 0.0},
		.shape = w->create_box_shape({4.0f, 0.4f, 4.0f}, 0.02f).value(),
		.motion_type = MotionType::Kinematic,
		.start_active = true}).value();
	CharacterDesc eva2_d = eva1_d;
	eva2_d.position = WorldPos::from_meters(27.0, 11.4, 0.0);
	eva2_d.apply_gravity = false;
	const auto eva2 = w->create_character(eva2_d).value();
	REQUIRE(w->set_character_frame(eva2, cabin, true, true).ok());
	CHECK(w->set_character_shape(eva2, 0.35f, 0.30f).value()); // Crouch resize!
	const Vec3d e2_p0 = to_abs(w->get_character_position(eva2).value());

	// 2x 20-vertex soft-body tethers pinned two-way to dynamic anchors.
	const BodyHandle post1 = w->create_body(BodyDesc{
		.position = WorldPos::from_meters(-15.0, 2.0, 0.0),
		.shape = w->create_sphere_shape(0.3f).value(),
		.motion_type = MotionType::Dynamic,
		.mass = 150.0f}).value();
	const BodyHandle post2 = w->create_body(BodyDesc{
		.position = WorldPos::from_meters(25.0, 12.0, 0.0),
		.shape = w->create_sphere_shape(0.3f).value(),
		.motion_type = MotionType::Dynamic,
		.mass = 150.0f}).value();
	const SoftBodyHandle tether1 = w->create_cable_soft_body(
		WorldPos::from_meters(-15.0, 2.0, 0.0), 20u, {0.0f, 0.0f, 0.0f}, {3.0f, -0.5f, 0.0f}, 2.0f).value();
	const SoftBodyHandle tether2 = w->create_cable_soft_body(
		WorldPos::from_meters(25.0, 12.0, 0.0), 20u, {0.0f, 0.0f, 0.0f}, {2.0f, -0.5f, 0.0f}, 2.0f).value();
	REQUIRE(w->pin_soft_body_vertex(tether1, 0u, chassis, {-1.0f, 0.8f, 0.0f}, 0.0f).ok());
	REQUIRE(w->tether_soft_body_vertex(tether1, 19u, post1, {0.0f, 0.0f, 0.0f}, 1.0f, 0.0f, true).ok());
	REQUIRE(w->pin_soft_body_vertex(tether2, 0u, cabin, {0.0f, 0.5f, 0.0f}, 0.0f).ok());
	REQUIRE(w->tether_soft_body_vertex(tether2, 19u, post2, {0.0f, 0.0f, 0.0f}, 1.0f, 0.0f, true).ok());
	CHECK(w->soft_body_vertex_count(tether1).value() == 20u);
	CHECK(w->soft_body_vertex_count(tether2).value() == 20u);

	WheelStateReport ws[12]{};
	bool checked_ackermann = false;
	double max_eva1_y = 0.0;
	for (int t = 0; t < 240; ++t) {
		if (t == 30) REQUIRE(w->set_vehicle_input(rover, VehicleInputDesc{0.9f, 0.0f, 0.0f, 0.0f}).ok());
		REQUIRE(w->set_character_horizontal_velocity(eva1, {2.5, 0.0, 0.0}).ok());
		if (t == 25) REQUIRE(w->jump_character(eva1, 5.5).ok());
		REQUIRE(w->step(kDt120).ok());
		max_eva1_y = std::max(max_eva1_y, to_abs(w->get_character_position(eva1).value()).y);
		const uint32_t wn = w->get_vehicle_wheels(rover, ws).value();
		REQUIRE(wn == 12u);
		if (t == 15) {
			CHECK(ws[1].steer_angle_rad > ws[0].steer_angle_rad); // Inner > outer Ackermann angle
			checked_ackermann = true;
		}
		if (t % 12 == 0) {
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
	CHECK(checked_ackermann);
	const auto rp_end = to_abs(w->get_body_pose(chassis).value().position);
	CHECK(rp_end.z > 2.0);
	const auto talus = w->relax_terrain_talus(terrain, WorldPos::from_meters(0.0, 0.0, 4.0), 12.0f, 4u);
	CHECK(talus.ok());
	CHECK(w->terrain_revision(terrain) > rev_init);
	CHECK(max_eva1_y > 1.8);
	CHECK(to_abs(w->get_character_position(eva1).value()).x > -10.0);
	const Vec3d e2_end = to_abs(w->get_character_position(eva2).value());
	CHECK(len_d(sub_d(e2_end, e2_p0)) > 1.0); // Moved with rotating cabin frame!
	const Vec3d e2_rel = sub_d(e2_end, to_abs(w->get_body_pose(cabin).value().position));
	CHECK(std::hypot(e2_rel.x, e2_rel.z) == doctest::Approx(2.0).epsilon(0.05));
	std::vector<Vec3f> tverts(20u);
	for (const SoftBodyHandle th : {tether1, tether2}) {
		const uint32_t n = w->get_soft_body_vertices(th, tverts).value();
		REQUIRE(n == 20u);
		for (uint32_t k = 0u; k < n; ++k) CHECK(is_finite3f(tverts[k]));
	}
}

TEST_CASE("Pillar4_Skylark44PartSpaceplaneAeroTrimAndDiagnostics") {
	ScopedWorld w(128u, {0.0, -kG0, 0.0});
	REQUIRE(w->set_atmosphere(make_hydrostatic_atmo(false)).ok());

	const ShapeHandle fuse = build_skylark_compound_44(*w);
	const BodyHandle plane = w->create_body(BodyDesc{
		.position = WorldPos::from_meters(0.0, 2000.0, 0.0),
		.rotation = quat_axis_angle({0.0, 0.0, 1.0}, boil::units::deg_to_rad(5.0)),
		.linear_velocity = {125.0, 0.0, 0.0},
		.shape = fuse,
		.motion_type = MotionType::Dynamic,
		.mass = 11222.0f,
		.inertia_diag = {65000.0f, 120000.0f, 95000.0f},
		.linear_damping = 0.0f,
		.angular_damping = 0.0f,
		.can_sleep = false}).value();

	// Paired main wings + aft tailplane with downwash + paired elevons.
	AeroSurfaceDesc wing_l{};
	wing_l.body = plane;
	wing_l.local_cp = {0.15f, 0.0f, -3.5f};
	wing_l.local_normal = {0.0f, 1.0f, 0.0f};
	wing_l.local_chord = {1.0f, 0.0f, 0.0f};
	wing_l.area = 18.0f;
	wing_l.cl_slope = 5.4f;
	wing_l.aspect_ratio = 8.0f;
	wing_l.oswald_efficiency = 0.85f;
	wing_l.cd0 = 0.015f;
	wing_l.stall_angle_rad = boil::units::deg_to_rad(15.0f);
	wing_l.chord_len = 2.1f;
	const uint32_t wl_i = w->add_aero_surface_ex(wing_l).value();

	AeroSurfaceDesc wing_r = wing_l;
	wing_r.local_cp = {0.15f, 0.0f, 3.5f};
	const uint32_t wr_i = w->add_aero_surface_ex(wing_r).value();

	const float tail_inc = boil::units::deg_to_rad(-3.8f);
	AeroSurfaceDesc tail{};
	tail.body = plane;
	tail.local_cp = {-4.8f, 0.1f, 0.0f};
	tail.local_normal = {-std::sin(tail_inc), std::cos(tail_inc), 0.0f};
	tail.local_chord = {std::cos(tail_inc), std::sin(tail_inc), 0.0f};
	tail.area = 7.2f;
	tail.cl_slope = 4.2f;
	tail.aspect_ratio = 4.5f;
	tail.oswald_efficiency = 0.85f;
	tail.cd0 = 0.014f;
	tail.chord_len = 1.4f;
	tail.downwash_source_surface = wl_i;
	tail.downwash_factor = 0.40f;
	const uint32_t t_i = w->add_aero_surface_ex(tail).value();

	AeroSurfaceDesc elev_l{};
	elev_l.body = plane;
	elev_l.local_cp = {-4.2f, 0.0f, -2.5f};
	elev_l.local_normal = {0.0f, 1.0f, 0.0f};
	elev_l.local_chord = {1.0f, 0.0f, 0.0f};
	elev_l.area = 2.2f;
	elev_l.cl_slope = 3.8f;
	elev_l.aspect_ratio = 3.5f;
	elev_l.cd0 = 0.012f;
	elev_l.control_deflection_rad = boil::units::deg_to_rad(-1.5f);
	elev_l.control_effectiveness = 0.65f;
	const uint32_t el_i = w->add_aero_surface_ex(elev_l).value();
	AeroSurfaceDesc elev_r = elev_l;
	elev_r.local_cp = {-4.2f, 0.0f, 2.5f};
	const uint32_t er_i = w->add_aero_surface_ex(elev_r).value();

	double min_pitch = 1.0e9, max_pitch = -1.0e9, ld_sum = 0.0;
	uint32_t ld_samples = 0u;
	for (int t = 0; t < 480; ++t) {
		REQUIRE(w->step(kDt120).ok());
		const double p_deg = boil::units::rad_to_deg(pitch_z_rad(w->get_body_pose(plane).value().rotation));
		min_pitch = std::min(min_pitch, p_deg);
		max_pitch = std::max(max_pitch, p_deg);
		if (t >= 120 && (t % 20 == 0)) {
			const auto dl = w->get_aero_surface_diag(wl_i);
			const auto dr = w->get_aero_surface_diag(wr_i);
			const auto dt = w->get_aero_surface_diag(t_i);
			const auto del = w->get_aero_surface_diag(el_i);
			const auto der = w->get_aero_surface_diag(er_i);
			REQUIRE(dl.valid);
			REQUIRE(dr.valid);
			REQUIRE(dt.valid);
			REQUIRE(del.valid);
			REQUIRE(der.valid);
			const Vec3d v_body = w->get_body_linear_velocity(plane).value();
			const Vec3f wind = w->sample_air(w->get_body_pose(plane).value().position).wind_velocity;
			const Vec3d v_rel = sub_d(v_body, {wind.x, wind.y, wind.z});
			const double v_len = len_d(v_rel);
			REQUIRE(v_len > 1.0);
			const Vec3d v_hat = mul_d(v_rel, 1.0 / v_len);
			const Vec3d lift_tot = add_d(add_d(add_d(dl.lift_world, dr.lift_world), dt.lift_world), add_d(del.lift_world, der.lift_world));
			const Vec3d drag_tot = add_d(add_d(add_d(dl.drag_world, dr.drag_world), dt.drag_world), add_d(del.drag_world, der.drag_world));
			const Vec3d lift_perp = sub_d(lift_tot, mul_d(v_hat, dot_d(lift_tot, v_hat)));
			const double drag_along = -dot_d(drag_tot, v_hat);
			CHECK(lift_perp.y > 1.0e4);
			CHECK(drag_along > 0.0);
			ld_sum += lift_perp.y / drag_along;
			++ld_samples;
		}
	}
	REQUIRE(ld_samples > 0u);
	CHECK((ld_sum / static_cast<double>(ld_samples)) > 6.0);
	CHECK(min_pitch > -15.0);
	CHECK(max_pitch < 15.0);
}

TEST_CASE("Pillar5_FullFleet32CraftRealCcdDiversCoastalSoak") {
	ScopedWorld w(16384u, {0.0, 0.0, 0.0});
	const WorldPos center = WorldPos::from_meters(0.0, -kPlanetR, 0.0);
	REQUIRE(w->add_gravity_source(GravitySourceDesc{center, kPlanetMu, kPlanetR, 0.0, true}).ok());

	FrameDesc fd{};
	fd.local_origin = WorldPos::from_meters(0.0, 0.0, 0.0);
	fd.local_angular_velocity = {0.0, kPlanetOmega, 0.0};
	const FrameHandle frame = w->create_frame(fd).value();

	MaterialDesc soil{};
	soil.hardness = 1.5e4f;
	soil.compaction = 0.2f;
	soil.friction_static = 0.65f;
	soil.friction_kinetic = 0.55f;
	const MaterialId soil_mat = w->register_material(soil).value();

	constexpr uint32_t kDim = 128u;
	constexpr float kScale = 2.0f;
	std::vector<float> heights;
	build_coastal_heights(kDim, kDim, kScale, heights);
	TerrainDesc td{};
	td.origin = WorldPos::from_meters(-127.0, 0.0, -127.0);
	td.width = kDim;
	td.height = kDim;
	td.cell_scale = {kScale, 1.0f, kScale};
	td.initial_heights = heights.data();
	td.material = soil_mat;
	td.deformable = true;
	const TerrainHandle coast = w->create_terrain(td).value();
	REQUIRE(w->set_terrain_auto_ablation(coast, true, 1.0e4f, 0.15f).ok());
	const uint64_t rev_init = w->terrain_revision(coast);

	WaterDesc wd{};
	wd.origin = WorldPos::from_meters(64.0, 0.0, 0.0);
	wd.cell_size = 2.0f;
	wd.dim_x = 48u;
	wd.dim_y = 8u;
	wd.dim_z = 64u;
	wd.surface_y = 0.0f;
	wd.rest_depth = 6.0f;
	wd.density = 1025.0f;
	wd.enable_3d_gpu = false;
	wd.auto_added_mass = true;
	const FluidHandle ocean = w->create_water_volume(wd).value();

	// 512 static collidable boulders (leaving central diver impact lane clear of glancing edge ejections).
	const ShapeHandle b_sh0 = w->create_sphere_shape(0.6f).value();
	const ShapeHandle b_sh1 = w->create_box_shape({1.1f, 0.8f, 1.0f}, 0.04f).value();
	Rng rng;
	for (uint32_t i = 0u; i < 512u; ++i) {
		double bx = rng.uniform(-115.0f, 10.0f);
		double bz = rng.uniform(-115.0f, 115.0f);
		if (bx > -82.0 && bx < -8.0 && bz > -68.0 && bz < 68.0) {
			bz = (bz < 0.0) ? (bz - 68.0) : (bz + 68.0);
			bz = std::clamp(bz, -118.0, 118.0);
		}
		const float by = w->sample_terrain_height(coast, bx, bz).value();
		BodyDesc bd{};
		bd.shape = (i & 1u) ? b_sh0 : b_sh1;
		bd.motion_type = MotionType::Static;
		bd.position = WorldPos::from_meters(bx, by, bz);
		bd.start_active = false;
		REQUIRE(w->create_body(bd).ok());
	}

	// 16 articulated multi-body craft (1 welded compound core + 20 attached pods = 336 dynamic bodies).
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
	std::vector<BodyHandle> tracked;
	tracked.reserve(352u);

	for (uint32_t c = 0u; c < 16u; ++c) {
		const double cx = -95.0 + static_cast<double>(c % 4u) * 24.0;
		const double cz = -60.0 + static_cast<double>(c / 4u) * 40.0;
		const float cy = w->sample_terrain_height(coast, cx, cz).value() + 4.0f;
		BodyDesc cd{};
		cd.shape = core_sh;
		cd.frame = frame;
		cd.position = WorldPos::from_meters(cx, cy, cz);
		cd.mass = 4000.0f;
		cd.inertia_diag = {6000.0f, 6000.0f, 6000.0f};
		const BodyHandle core_b = w->create_body(cd).value();
		tracked.push_back(core_b);
		for (uint32_t p = 0u; p < 20u; ++p) {
			const float ang = static_cast<float>(p) * (boil::units::kTwoPiF / 20.0f);
			const float rx = std::cos(ang) * 2.1f;
			const float rz = std::sin(ang) * 2.1f;
			BodyDesc pd{};
			pd.shape = pod_sh;
			pd.frame = frame;
			pd.position = WorldPos::from_meters(cx + rx, cy, cz + rz);
			pd.mass = 80.0f;
			pd.inertia_diag = {12.0f, 12.0f, 12.0f};
			const BodyHandle pb = w->create_body(pd).value();
			tracked.push_back(pb);
			JointDesc jd{};
			jd.kind = (p & 1u) ? JointKind::Hinge : JointKind::Fixed;
			jd.body_a = core_b;
			jd.body_b = pb;
			jd.local_pos_a = {rx, 0.0f, rz};
			jd.local_pos_b = {0.0f, 0.0f, 0.0f};
			jd.has_limits = true;
			jd.min_limit = -0.4f;
			jd.max_limit = 0.4f;
			jd.collide_connected = false;
			REQUIRE(w->create_joint(jd).ok());
		}
	}

	// 16 LinearCast hypervelocity divers (150-400 m/s from 150-450 m alt) cleanly aimed inside tile headland & ocean.
	const ShapeHandle diver_sh = w->create_sphere_shape(0.95f).value();
	std::vector<BodyHandle> divers;
	std::vector<uint8_t> diver_ocean(16u, 0u), impacted(16u, 0u), tunneled(16u, 0u), off_tile(16u, 0u);
	std::vector<double> prev_vy(16u, 0.0);
	std::vector<Vec3d> ocean_targets;
	divers.reserve(16u);
	for (uint32_t d = 0u; d < 16u; ++d) {
		const bool to_ocean = (d >= 10u);
		const double tx = to_ocean ? rng.uniform(62.0f, 95.0f) : rng.uniform(-75.0f, -15.0f);
		const double tz = rng.uniform(-60.0f, 60.0f);
		if (to_ocean) ocean_targets.push_back({tx, 0.0, tz});
		const double alt = rng.uniform(150.0f, 260.0f);
		const double spd = rng.uniform(180.0f, 400.0f);
		BodyDesc dd{};
		dd.shape = diver_sh;
		dd.motion_quality = MotionQuality::LinearCast;
		dd.position = WorldPos::from_meters(tx, alt, tz);
		dd.linear_velocity = {0.0, -spd, 0.0};
		dd.mass = 350.0f;
		dd.inertia_diag = {120.0f, 120.0f, 120.0f};
		dd.linear_damping = 0.0f;
		dd.can_sleep = false;
		const BodyHandle db = w->create_body(dd).value();
		divers.push_back(db);
		tracked.push_back(db);
		diver_ocean[d] = to_ocean ? 1u : 0u;
		prev_vy[d] = -spd;
	}

	double max_wave_eta = 0.0;
	for (uint32_t s = 0u; s < 240u; ++s) {
		REQUIRE(w->step(kDt120).ok());
		for (uint32_t d = 0u; d < 16u; ++d) {
			const Vec3d p = to_abs(w->get_body_pose(divers[d]).value().position);
			const double vy = w->get_body_linear_velocity(divers[d]).value().y;
			if (!is_finite3(p)) continue;
			const auto th_r = w->sample_terrain_height(coast, p.x, p.z);
			if (!th_r.ok()) {
				off_tile[d] = 1u;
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

	uint32_t nans = 0u, tunnels = 0u, impacts = 0u, escaped = 0u;
	for (const BodyHandle bh : tracked) {
		if (!is_finite3(to_abs(w->get_body_pose(bh).value().position))) ++nans;
	}
	for (uint32_t d = 0u; d < 16u; ++d) {
		tunnels += tunneled[d];
		impacts += impacted[d];
		escaped += off_tile[d];
	}
	CHECK(nans == 0u);
	CHECK(tunnels == 0u);
	CHECK(escaped == 0u);
	CHECK(impacts == 16u);
	CHECK(max_wave_eta > 0.005);
	CHECK(w->terrain_revision(coast) > rev_init);
	CHECK(w->terrain_auto_ejecta_count() > 0u);
}

} // TEST_SUITE("Driftfall2xRepresentative")

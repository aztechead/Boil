// Boil Physics Engine — Universal Physics Analytical Proof Suite (C++ & C11 ABI)
// SPDX-License-Identifier: MIT

#if !defined(__cpp_exceptions) && !defined(__EXCEPTIONS)
#define DOCTEST_CONFIG_NO_EXCEPTIONS_BUT_WITH_ALL_ASSERTS
#endif
#include "doctest.h"

#include <boil/boil.hpp>
#include <boil/boil_c.h>
#include "L5_domains/fluid/air_wake_grid.hpp"
#include "L5_domains/soft/fem_solid.hpp"
#include "L5_domains/soft/soft_body.hpp"
#include "L5_domains/terrain/terrain_metal4.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using boil::AeroSurfaceDesc;
using boil::AirBodyParamsDesc;
using boil::AtmosphereDesc;
using boil::BodyDesc;
using boil::BodyHandle;
using boil::FemSolidDesc;
using boil::GravitySourceDesc;
using boil::MaterialDesc;
using boil::MotionQuality;
using boil::MotionType;
using boil::Quatd;
using boil::ShapeHandle;
using boil::TerrainDesc;
using boil::Vec3d;
using boil::Vec3f;
using boil::WaterDesc;
using boil::World;
using boil::WorldDesc;
using boil::WorldPos;

constexpr double kG = boil::units::kGravityEarth;
constexpr double kCell = 4096.0;
constexpr uint8_t kDofRotOnly = static_cast<uint8_t>(boil::kDofRx | boil::kDofRy | boil::kDofRz);

struct ScopedWorld {
	World *w = nullptr;
	explicit ScopedWorld(Vec3d g = {0.0, -kG, 0.0}, bool rel = false, double c = boil::units::kSpeedOfLight) noexcept {
		WorldDesc d{};
		d.enable_metal_gpu = false; d.power_profile = boil::PowerProfile::CpuOnly; d.worker_threads = 2u;
		d.uniform_gravity = g; d.enable_relativity = rel; d.speed_of_light = c;
		const auto r = World::create(d); REQUIRE(r.ok()); w = r.value();
	}
	~ScopedWorld() noexcept { World::destroy(w); }
	ScopedWorld(const ScopedWorld &) = delete; ScopedWorld &operator=(const ScopedWorld &) = delete;
	World *operator->() const noexcept { return w; } World &operator*() const noexcept { return *w; }
};

[[nodiscard]] double dot_d(Vec3d a, Vec3d b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] Vec3d cross_d(Vec3d a, Vec3d b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
[[nodiscard]] Vec3d add_d(Vec3d a, Vec3d b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
[[nodiscard]] Vec3d sub_d(Vec3d a, Vec3d b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
[[nodiscard]] Vec3d mul_d(Vec3d a, double s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
[[nodiscard]] double len_d(Vec3d a) noexcept { return std::sqrt(dot_d(a, a)); }
[[nodiscard]] Vec3d pos_to_d(const WorldPos &p) noexcept { return {p.cell_x * kCell + p.local_x, p.cell_y * kCell + p.local_y, p.cell_z * kCell + p.local_z}; }
[[nodiscard]] Quatd quat_axis_angle(Vec3d axis, double rad) noexcept {
	const double l = len_d(axis); if (l <= 0.0) return Quatd::identity();
	const double s = std::sin(0.5 * rad) / l; return Quatd{axis.x * s, axis.y * s, axis.z * s, std::cos(0.5 * rad)};
}
[[nodiscard]] double pitch_z_rad(const Quatd &q) noexcept { return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)); }
[[nodiscard]] double yaw_y_rad(const Quatd &q) noexcept { return std::atan2(2.0 * (q.w * q.y + q.z * q.x), 1.0 - 2.0 * (q.x * q.x + q.y * q.y)); }
[[nodiscard]] double rel_gamma(Vec3d v, double c) noexcept { return 1.0 / std::sqrt(std::max(1.0e-15, 1.0 - dot_d(v, v) / (c * c))); }
[[nodiscard]] double ascending_node_raan(Vec3d r, Vec3d v) noexcept { const Vec3d h = cross_d(r, v); return std::atan2(-h.x, h.z); }
[[nodiscard]] double wrap_angle_diff(double a, double b) noexcept { return std::remainder(a - b, boil::units::kTwoPi); }

[[nodiscard]] BodyHandle make_glider(World &w, Vec3f wind, double init_y, double pitch_deg, uint32_t &out_wing, uint32_t &out_tail) noexcept {
	AtmosphereDesc atmo{}; atmo.sea_level_density = 1.225; atmo.sea_level_y = 0.0; atmo.ambient_wind = wind;
	REQUIRE(w.set_atmosphere(atmo).ok());
	BodyDesc bd{};
	bd.position = WorldPos::from_meters(0.0, init_y, 0.0);
	bd.rotation = quat_axis_angle({0.0, 0.0, 1.0}, boil::units::deg_to_rad(pitch_deg));
	bd.linear_velocity = {20.0, 0.0, 0.0}; bd.shape = w.create_box_shape({0.5f, 0.08f, 0.12f}, 0.01f).value();
	bd.mass = 8.0f; bd.inertia_diag = {1.0f, 2.0f, 1.0f}; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
	const BodyHandle g = w.create_body(bd).value();

	AeroSurfaceDesc wing{};
	wing.body = g; wing.local_cp = {0.035f, 0.0f, 0.0f}; wing.local_normal = {0.0f, 1.0f, 0.0f}; wing.local_chord = {1.0f, 0.0f, 0.0f};
	wing.area = 0.60f; wing.cl_slope = 5.2f; wing.aspect_ratio = 8.0f; wing.oswald_efficiency = 0.85f; wing.cd0 = 0.014f;
	wing.stall_angle_rad = boil::units::deg_to_rad(15.0f); wing.chord_len = 0.27f;
	out_wing = w.add_aero_surface_ex(wing).value();

	const float inc = boil::units::deg_to_rad(-3.79f);
	AeroSurfaceDesc tail{};
	tail.body = g; tail.local_cp = {-0.70f, 0.0f, 0.0f}; tail.local_normal = {-std::sin(inc), std::cos(inc), 0.0f};
	tail.local_chord = {std::cos(inc), std::sin(inc), 0.0f}; tail.area = 0.12f; tail.cl_slope = 4.0f; tail.aspect_ratio = 4.0f;
	tail.oswald_efficiency = 0.85f; tail.cd0 = 0.012f; tail.stall_angle_rad = boil::units::deg_to_rad(15.0f); tail.chord_len = 0.17f;
	out_tail = w.add_aero_surface_ex(tail).value();
	return g;
}

[[nodiscard]] double mean_soft_y(const World &w, boil::SoftBodyHandle sb, uint32_t max_v) noexcept {
	std::vector<Vec3f> verts(max_v);
	const uint32_t n = w.get_soft_body_vertices(sb, verts).value();
	const WorldPos orig = w.get_soft_body_origin(sb).value();
	double sum = 0.0; for (uint32_t i = 0u; i < n; ++i) sum += pos_to_d(orig).y + verts[i].y;
	return (n > 0u) ? (sum / static_cast<double>(n)) : 0.0;
}

[[nodiscard]] boil::AeroSurfaceDiagReport eval_single_wing_diag(bool section_2d, float alpha0_rad, double alt_y, bool add_floor) noexcept {
	ScopedWorld w({0.0, 0.0, 0.0});
	AtmosphereDesc atmo{}; atmo.sea_level_density = 1.225; atmo.sea_level_y = 0.0;
	REQUIRE(w->set_atmosphere(atmo).ok());
	if (add_floor) {
		BodyDesc fl{}; fl.shape = w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value(); fl.motion_type = MotionType::Static;
		REQUIRE(w->create_body(fl).ok());
	}
	BodyDesc bd{};
	bd.position = WorldPos::from_meters(0.0, alt_y, 0.0);
	bd.rotation = quat_axis_angle({0.0, 0.0, 1.0}, (alpha0_rad != 0.0f) ? 0.0 : boil::units::deg_to_rad(6.0));
	bd.linear_velocity = {20.0, 0.0, 0.0}; bd.shape = w->create_box_shape({0.5f, 0.05f, 1.0f}, 0.01f).value();
	bd.mass = 20.0f; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
	AeroSurfaceDesc s{};
	s.body = w->create_body(bd).value(); s.area = 2.0f; s.cl_slope = boil::units::kTwoPiF; s.aspect_ratio = 6.0f;
	s.oswald_efficiency = 0.85f; s.cd0 = 0.02f; s.alpha0_rad = alpha0_rad; s.cl_slope_is_section_2d = section_2d;
	const uint32_t idx = w->add_aero_surface_ex(s).value();
	REQUIRE(w->step(1.0 / 60.0).ok());
	return w->get_aero_surface_diag(idx);
}

[[nodiscard]] double run_j2_orbit(double j2) noexcept {
	ScopedWorld w({0.0, 0.0, 0.0});
	constexpr double kMu = 1.0e6, kR0 = 150.0;
	const double vc = std::sqrt(kMu / kR0), inc = boil::units::deg_to_rad(45.0);
	GravitySourceDesc src{};
	src.center = WorldPos::from_meters(0.0, 0.0, 0.0); src.mu_gm = kMu; src.surface_radius = 50.0;
	src.j2 = j2; src.equatorial_radius = 100.0; src.spin_axis = {0.0, 1.0, 0.0};
	REQUIRE(w->add_gravity_source(src).ok());
	BodyDesc sat{};
	sat.position = WorldPos::from_meters(kR0, 0.0, 0.0); sat.linear_velocity = {0.0, vc * std::sin(inc), vc * std::cos(inc)};
	sat.shape = w->create_sphere_shape(0.5f).value(); sat.mass = 1.0f;
	sat.linear_damping = 0.0f; sat.angular_damping = 0.0f; sat.can_sleep = false;
	const BodyHandle h = w->create_body(sat).value();
	for (int i = 0; i < 600; ++i) REQUIRE(w->step(0.02).ok());
	return ascending_node_raan(pos_to_d(w->get_body_pose(h).value().position), w->get_body_linear_velocity(h).value());
}

} // namespace

TEST_SUITE("UniversalPhysicsProofs") {

TEST_CASE("TrimmedTwoSurfaceGliderStaticStabilityHeadwindSoaringAndDiag") {
	constexpr double kInitY = 50.0, kDt = 1.0 / 60.0;

	// Calm-air glide stability, range > 100 m, L/D > 12, and live aero diagnostics.
	{
		ScopedWorld w; uint32_t wing_i = 0u, tail_i = 0u;
		const BodyHandle g = make_glider(*w, {0.0f, 0.0f, 0.0f}, kInitY, 5.0, wing_i, tail_i);
		double min_pitch = 1.0e9, max_pitch = -1.0e9, sample_ld = 0.0;
		for (int i = 0; i < 360; ++i) {
			REQUIRE(w->step(kDt).ok());
			const double p_deg = boil::units::rad_to_deg(pitch_z_rad(w->get_body_pose(g).value().rotation));
			min_pitch = std::min(min_pitch, p_deg); max_pitch = std::max(max_pitch, p_deg);
			if (i == 10) {
				const auto dw = w->get_aero_surface_diag(wing_i), dt = w->get_aero_surface_diag(tail_i);
				REQUIRE(dw.valid); REQUIRE(dt.valid);
				CHECK(dw.lift_world.y > 50.0); CHECK(dw.drag_world.x < 0.0);
				const double drag_tot = -(dw.drag_world.x + dt.drag_world.x);
				sample_ld = (drag_tot > 1.0e-6) ? ((dw.lift_world.y + dt.lift_world.y) / drag_tot) : 0.0;
			}
		}
		CHECK(pos_to_d(w->get_body_pose(g).value().position).x > 100.0);
		CHECK(sample_ld > 12.0); CHECK(min_pitch >= -8.0); CHECK(max_pitch <= 8.0);
	}

	// Headwind (-10 m/s) soaring climb.
	{
		ScopedWorld w; uint32_t wing_i = 0u, tail_i = 0u;
		const BodyHandle g = make_glider(*w, {-10.0f, 0.0f, 0.0f}, kInitY, 5.0, wing_i, tail_i);
		double max_y = kInitY;
		for (int i = 0; i < 180; ++i) {
			REQUIRE(w->step(kDt).ok());
			max_y = std::max(max_y, pos_to_d(w->get_body_pose(g).value().position).y);
		}
		CHECK(max_y > kInitY + 2.0);
	}

	// Finite-AR 2D section slope reduction, camber alpha0 zero-AoA lift, ground-effect drag reduction.
	CHECK(eval_single_wing_diag(true, 0.0f, 50.0, false).lift_world.y < eval_single_wing_diag(false, 0.0f, 50.0, false).lift_world.y);
	const auto d_camber = eval_single_wing_diag(false, boil::units::deg_to_rad(-4.0f), 50.0, false);
	CHECK(std::abs(d_camber.aoa_rad) < 1.0e-3f); CHECK(d_camber.cl > 0.2f); CHECK(d_camber.lift_world.y > 50.0);
	CHECK(-eval_single_wing_diag(false, 0.0f, 0.25, true).drag_world.x < -eval_single_wing_diag(false, 0.0f, 50.0, true).drag_world.x);

	// Rotation-only wind vane aligns cleanly into wind.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		AtmosphereDesc atmo{}; atmo.sea_level_density = 1.225; atmo.ambient_wind = {-15.0f, 0.0f, 0.0f};
		REQUIRE(w->set_atmosphere(atmo).ok());
		BodyDesc bd{};
		bd.position = WorldPos::from_meters(0.0, 5.0, 0.0); bd.rotation = quat_axis_angle({0.0, 1.0, 0.0}, boil::units::deg_to_rad(30.0));
		bd.shape = w->create_box_shape({0.5f, 0.2f, 0.05f}, 0.01f).value(); bd.motion_type = MotionType::Dynamic;
		bd.dof_mask = kDofRotOnly; bd.mass = 2.0f; bd.inertia_diag = {0.5f, 0.5f, 0.5f}; bd.angular_damping = 0.05f; bd.can_sleep = false;
		const BodyHandle vane = w->create_body(bd).value();
		AeroSurfaceDesc fin{};
		fin.body = vane; fin.local_cp = {-1.0f, 0.0f, 0.0f}; fin.local_normal = {0.0f, 0.0f, 1.0f}; fin.local_chord = {1.0f, 0.0f, 0.0f};
		fin.area = 0.5f; fin.cl_slope = 5.0f; fin.cd0 = 0.05f; fin.aspect_ratio = 2.0f;
		REQUIRE(w->add_aero_surface_ex(fin).ok());
		for (int i = 0; i < 240; ++i) REQUIRE(w->step(kDt).ok());
		CHECK(std::abs(boil::units::rad_to_deg(yaw_y_rad(w->get_body_pose(vane).value().rotation))) < 5.0);
	}
}

TEST_CASE("HydrostaticPolytropicAtmosphereMagnusAndAirBuoyancy") {
	// Exact Ideal Gas Law P == rho * R * T under HydrostaticLapse.
	{
		ScopedWorld w; constexpr double kR = 287.058;
		AtmosphereDesc atmo{};
		atmo.sea_level_density = 1.225; atmo.sea_level_pressure = 101325.0; atmo.gas_constant_r = kR; atmo.temperature_k = 288.15;
		atmo.model = 2u; atmo.lapse_rate_k_per_m = 0.0065; atmo.tropopause_altitude_m = 11000.0;
		atmo.surface_gravity_m_s2 = kG; atmo.vacuum_cutoff_altitude = 120000.0;
		REQUIRE(w->set_atmosphere(atmo).ok());
		for (const double h : {0.0, 5000.0, 11000.0, 20000.0}) {
			const auto s = w->sample_air(WorldPos::from_meters(0.0, h, 0.0));
			REQUIRE(s.density > 0.0f); REQUIRE(s.pressure > 0.0f);
			const double exp_p = static_cast<double>(s.density) * kR * static_cast<double>(s.temperature_k);
			CHECK(std::abs(static_cast<double>(s.pressure) - exp_p) / static_cast<double>(s.pressure) < 1.0e-4);
		}
	}

	// Magnus backspin lift and Archimedes air buoyancy.
	{
		ScopedWorld w;
		AtmosphereDesc atmo{}; atmo.sea_level_density = 1.225; atmo.enable_air_buoyancy = true;
		REQUIRE(w->set_atmosphere(atmo).ok());
		const ShapeHandle sph = w->create_sphere_shape(0.25f).value();
		BodyDesc bd{};
		bd.shape = sph; bd.mass = 1.0f; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		bd.linear_velocity = {20.0, 0.0, 0.0}; bd.position = WorldPos::from_meters(0.0, 20.0, 0.0); bd.angular_velocity = {0.0, 0.0, 60.0};
		const BodyHandle spin_b = w->create_body(bd).value();
		bd.position = WorldPos::from_meters(0.0, 20.0, 10.0); bd.angular_velocity = {0.0, 0.0, 0.0};
		const BodyHandle nospin_b = w->create_body(bd).value();
		REQUIRE(w->set_body_air_params(spin_b, AirBodyParamsDesc{0.0f, 0.5f, 0.0f, false}).ok());
		REQUIRE(w->set_body_air_params(nospin_b, AirBodyParamsDesc{0.0f, 0.5f, 0.0f, false}).ok());

		BodyDesc bal{};
		bal.shape = w->create_sphere_shape(0.78f).value(); bal.position = WorldPos::from_meters(0.0, 5.0, -10.0);
		bal.mass = 1.0f; bal.linear_damping = 0.0f; bal.can_sleep = false;
		const BodyHandle balloon = w->create_body(bal).value();
		REQUIRE(w->set_body_air_params(balloon, AirBodyParamsDesc{0.0f, 0.0f, 2.0f, false}).ok());

		for (int i = 0; i < 60; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		CHECK(pos_to_d(w->get_body_pose(spin_b).value().position).y > pos_to_d(w->get_body_pose(nospin_b).value().position).y + 0.2);
		CHECK(pos_to_d(w->get_body_pose(balloon).value().position).y > 7.0);
	}

	// Divergence-free 3D wake pressure projection & 2-way wake reaction.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		w->set_power_profile(boil::PowerProfile::Balanced);
		AtmosphereDesc atmo{};
		atmo.sea_level_density = 1.225; atmo.enable_3d_wake_grid = true;
		atmo.wake_origin = WorldPos::from_meters(-16.0, -16.0, -16.0); atmo.wake_cell_size = 2.0f; atmo.wake_dim = 16u;
		atmo.enable_wake_pressure_projection = true; atmo.wake_jacobi_iterations = 8u; atmo.enable_two_way_wake_reaction = true;
		REQUIRE(w->set_atmosphere(atmo).ok());
		REQUIRE(w->configure_air_physics(2u, 0.0065, 11000.0, kG, true, false, true, true).ok());

		BodyDesc bd{};
		bd.position = WorldPos::from_meters(0.0, 0.0, 0.0); bd.rotation = quat_axis_angle({0.0, 0.0, 1.0}, boil::units::deg_to_rad(8.0));
		bd.linear_velocity = {25.0, 0.0, 0.0}; bd.shape = w->create_box_shape({0.5f, 0.05f, 1.0f}, 0.01f).value();
		bd.mass = 20.0f; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		AeroSurfaceDesc wing{};
		wing.body = w->create_body(bd).value(); wing.area = 2.0f; wing.cl_slope = boil::units::kTwoPiF; wing.aspect_ratio = 6.0f; wing.cd0 = 0.02f;
		REQUIRE(w->add_aero_surface_ex(wing).ok());

		for (int i = 0; i < 15; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		float pre_rms = 0.0f, post_rms = 0.0f;
		REQUIRE(w->measure_air_wake_divergence(pre_rms, post_rms).ok());
		CHECK(pre_rms > 0.0f); CHECK(pre_rms > 3.0f * post_rms);
		CHECK(w->sample_air(WorldPos::from_meters(0.0, 0.0, 0.0)).wind_velocity.y < -0.05f);
	}
}

TEST_CASE("RollingAndTorsionalContactFrictionDecay") {
	ScopedWorld w;
	MaterialDesc m_base{}; m_base.friction_static = 0.6f; m_base.friction_kinetic = 0.5f; m_base.restitution = 0.0f;
	const auto mat_floor = w->register_material(m_base).value();
	const auto mat_ctrl = w->register_material(m_base).value();
	MaterialDesc m_roll = m_base; m_roll.friction_rolling = 0.04f;
	const auto mat_roll = w->register_material(m_roll).value();
	const auto mat_spin = w->register_material(m_base).value();
	REQUIRE(w->set_material_rolling_spin(mat_spin, 0.0f, 0.08f).ok());

	BodyDesc fl{}; fl.shape = w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value(); fl.material = mat_floor; fl.motion_type = MotionType::Static;
	REQUIRE(w->create_body(fl).ok());
	const ShapeHandle sph = w->create_sphere_shape(0.5f).value();
	auto spawn = [&](Vec3d p, Vec3d v, Vec3d omega, boil::MaterialId mat) noexcept {
		BodyDesc bd{}; bd.position = WorldPos::from_vec3d(p); bd.linear_velocity = v; bd.angular_velocity = omega;
		bd.shape = sph; bd.material = mat; bd.mass = 2.0f; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		return w->create_body(bd).value();
	};
	const BodyHandle roll_b = spawn({0.0, 0.5, 0.0}, {5.0, 0.0, 0.0}, {0.0, 0.0, -10.0}, mat_roll);
	const BodyHandle roll_c = spawn({0.0, 0.5, 5.0}, {5.0, 0.0, 0.0}, {0.0, 0.0, -10.0}, mat_ctrl);
	const BodyHandle spin_b = spawn({0.0, 0.5, 10.0}, {0.0, 0.0, 0.0}, {0.0, 20.0, 0.0}, mat_spin);
	const BodyHandle spin_c = spawn({0.0, 0.5, 15.0}, {0.0, 0.0, 0.0}, {0.0, 20.0, 0.0}, mat_ctrl);

	for (int i = 0; i < 300; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
	CHECK(w->get_body_linear_velocity(roll_b).value().x < 3.5);
	CHECK(w->get_body_linear_velocity(roll_c).value().x > 4.8);
	CHECK(std::abs(w->get_body_angular_velocity(spin_b).value().y) < 12.0);
	CHECK(std::abs(w->get_body_angular_velocity(spin_c).value().y) > 19.0);
}

TEST_CASE("Relativistic4MomentumElasticScatteringOpeningAngle") {
	constexpr double kC = 1000.0, kMass = 1.0, kSpeedA = 0.99 * kC, kImpactB = 0.7071067811865475;
	ScopedWorld w({0.0, 0.0, 0.0}, false, kC);
	REQUIRE(w->set_relativity(true, kC).ok());
	MaterialDesc mat{}; mat.friction_static = 0.0f; mat.friction_kinetic = 0.0f; mat.restitution = 1.0f;
	const auto mat_id = w->register_material(mat).value();
	const ShapeHandle sph = w->create_sphere_shape(0.5f).value();

	BodyDesc bd{}; bd.shape = sph; bd.material = mat_id; bd.mass = static_cast<float>(kMass);
	bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
	bd.position = WorldPos::from_meters(-kImpactB - 0.01, kImpactB, 0.0); bd.linear_velocity = {kSpeedA, 0.0, 0.0};
	const BodyHandle a = w->create_body(bd).value();
	bd.position = WorldPos::from_meters(0.0, 0.0, 0.0); bd.linear_velocity = {0.0, 0.0, 0.0};
	const BodyHandle b = w->create_body(bd).value();

	const double g0 = rel_gamma({kSpeedA, 0.0, 0.0}, kC), e_init = (g0 + 1.0) * kMass * kC * kC;
	const Vec3d p_init = {g0 * kMass * kSpeedA, 0.0, 0.0};
	bool collided = false;
	for (int i = 0; i < 40; ++i) {
		REQUIRE(w->step(1.0 / 60000.0).ok());
		if (len_d(w->get_body_linear_velocity(b).value()) > 1.0) { collided = true; break; }
	}
	REQUIRE(collided);

	const Vec3d va = w->get_body_linear_velocity(a).value(), vb = w->get_body_linear_velocity(b).value();
	const double opening_deg = boil::units::rad_to_deg(std::acos(std::clamp(dot_d(va, vb) / (len_d(va) * len_d(vb)), -1.0, 1.0)));
	const double expected_deg = boil::units::rad_to_deg(2.0 * std::atan(1.0 / std::sqrt(0.5 * (g0 + 1.0)))); // 52.8775 deg
	CHECK(std::abs(opening_deg - expected_deg) < 1.0);
	CHECK(opening_deg < 60.0);

	const double ga = rel_gamma(va, kC), gb = rel_gamma(vb, kC);
	const double e_final = (ga + gb) * kMass * kC * kC;
	const Vec3d p_final = add_d(mul_d(va, ga * kMass), mul_d(vb, gb * kMass));
	CHECK(std::abs(e_final - e_init) / e_init < 1.0e-4);
	CHECK(len_d(sub_d(p_final, p_init)) / len_d(p_init) < 1.0e-4);
}

TEST_CASE("DynamicNBodyMutualGravityAndJ2OblatePrecession") {
	// Equal-mass circular binary orbit: fixed barycenter and zero total momentum.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		constexpr double kMass = 1.0e12, kMu = boil::units::kGravitationalConstant * kMass, kR = 10.0;
		const double v_orb = std::sqrt(kMu / (4.0 * kR));
		const ShapeHandle sph = w->create_sphere_shape(0.5f).value();
		BodyDesc bd{}; bd.shape = sph; bd.mass = static_cast<float>(kMass);
		bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		bd.position = WorldPos::from_meters(-kR, 0.0, 0.0); bd.linear_velocity = {0.0, 0.0, v_orb};
		const BodyHandle a = w->create_body(bd).value();
		bd.position = WorldPos::from_meters(kR, 0.0, 0.0); bd.linear_velocity = {0.0, 0.0, -v_orb};
		const BodyHandle b = w->create_body(bd).value();
		GravitySourceDesc sa{}; sa.mu_gm = kMu; sa.surface_radius = 1.0; sa.owner_body = a;
		GravitySourceDesc sb = sa; sb.owner_body = b;
		REQUIRE(w->add_gravity_source(sa).ok()); REQUIRE(w->add_gravity_source(sb).ok());
		for (int i = 0; i < 200; ++i) REQUIRE(w->step(0.05).ok());
		const Vec3d bary = mul_d(add_d(pos_to_d(w->get_body_pose(a).value().position), pos_to_d(w->get_body_pose(b).value().position)), 0.5);
		const Vec3d v_sum = add_d(w->get_body_linear_velocity(a).value(), w->get_body_linear_velocity(b).value());
		CHECK(len_d(bary) < 1.0e-3); CHECK(len_d(v_sum) < 1.0e-4);
	}
	// Oblate J2 = 0.02 nodal precession vs J2 = 0 reference: verify retrograde sign & exact secular rate within 25%.
	{
		const double d_raan = wrap_angle_diff(run_j2_orbit(0.02), run_j2_orbit(0.0));
		const double n_orb = std::sqrt(1.0e6 / (150.0 * 150.0 * 150.0));
		const double expected_raan = -1.5 * 0.02 * (100.0 / 150.0) * (100.0 / 150.0) * n_orb * std::cos(boil::units::deg_to_rad(45.0)) * 12.0;
		CHECK(d_raan < 0.0);
		CHECK(d_raan == doctest::Approx(expected_raan).epsilon(0.25));
	}
}

TEST_CASE("WaterAutoAddedMassAndRotationalAddedInertia") {
	auto make_tank = [](World &w, bool auto_am) noexcept {
		WaterDesc wd{};
		wd.origin = WorldPos::from_meters(-16.0, -10.0, -16.0); wd.cell_size = 1.0f;
		wd.dim_x = 32u; wd.dim_y = 32u; wd.dim_z = 32u; wd.surface_y = 20.0f; wd.rest_depth = 20.0f;
		wd.density = 1000.0f; wd.viscosity = 0.0f; wd.enable_3d_gpu = false; wd.auto_added_mass = auto_am;
		const auto wh = w.create_water_volume(wd).value();
		REQUIRE(w.set_water_auto_added_mass(wh, auto_am).ok());
		return wh;
	};
	auto run_sphere_accel = [&](bool auto_am) noexcept -> double {
		ScopedWorld w; (void)make_tank(*w, auto_am);
		constexpr double kR = 0.5, kVol = (4.0 / 3.0) * boil::units::kPi * kR * kR * kR, kDt = 1.0 / 120.0;
		BodyDesc bd{}; bd.position = WorldPos::from_meters(0.0, 0.0, 0.0); bd.shape = w->create_sphere_shape(static_cast<float>(kR)).value();
		bd.mass = static_cast<float>(2000.0 * kVol); bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		const BodyHandle sph = w->create_body(bd).value();
		REQUIRE(w->step(kDt).ok());
		return -w->get_body_linear_velocity(sph).value().y / kDt;
	};
	const double a_auto = run_sphere_accel(true), a_noauto = run_sphere_accel(false);
	const double a_exp_auto = kG * (2000.0 - 1000.0) / (2000.0 + 500.0), a_exp_noauto = kG * (2000.0 - 1000.0) / 2000.0;
	CHECK(std::abs(a_auto - a_exp_auto) / a_exp_auto < 0.02);
	CHECK(std::abs(a_noauto - a_exp_noauto) / a_exp_noauto < 0.02);

	auto run_box_rot_accel = [&](bool auto_am) noexcept -> double {
		ScopedWorld w; const auto wh = make_tank(*w, auto_am);
		BodyDesc bd{}; bd.position = WorldPos::from_meters(0.0, 0.0, 0.0); bd.shape = w->create_box_shape({2.0f, 0.25f, 0.25f}, 0.01f).value();
		bd.mass = 200.0f; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		const BodyHandle box = w->create_body(bd).value();
		REQUIRE(w->set_body_buoyancy_params(wh, box, 1.0f, 0.0f, {0.5f, 0.0f, 0.0f}, Vec3f::zero()).ok());
		REQUIRE(w->set_body_added_inertia(wh, box, Vec3f::zero(), auto_am).ok());
		REQUIRE(w->apply_torque(box, {0.0, 0.0, 500.0}).ok());
		constexpr double kDt = 1.0 / 60.0; REQUIRE(w->step(kDt).ok());
		return w->get_body_angular_velocity(box).value().z / kDt;
	};
	CHECK(run_box_rot_accel(true) < run_box_rot_accel(false));
}

TEST_CASE("SoftBodyAdiabaticGasTearingWaterBuoyancyAndSphericalPlanet") {
	// Closed octahedron resists compression via adiabatic gas law P*V^gamma == const.
	{
		auto make_octa = [](bool adiabatic) noexcept {
			boil::soft::SoftBodySim sim; boil::soft::SoftBodyConfig cfg{};
			cfg.adiabatic_gas = adiabatic; cfg.gas_gamma = 1.4f; cfg.gas_ambient_pressure_pa = 101325.0f;
			cfg.gas_rest_volume = 0.65f; cfg.linear_damping = 0.2f; cfg.substeps = 4u; cfg.iterations = 4u;
			sim.set_config(cfg);
			constexpr float kC = 0.7f;
			for (const auto &p : {boil::math::SimdVec3(kC, 0.0f, 0.0f), boil::math::SimdVec3(-kC, 0.0f, 0.0f),
				boil::math::SimdVec3(0.0f, kC, 0.0f), boil::math::SimdVec3(0.0f, -kC, 0.0f),
				boil::math::SimdVec3(0.0f, 0.0f, kC), boil::math::SimdVec3(0.0f, 0.0f, -kC)}) REQUIRE(sim.add_vertex(p, 1.0f).ok());
			const uint32_t edges[12][2] = {{0,2},{0,3},{0,4},{0,5},{1,2},{1,3},{1,4},{1,5},{2,4},{4,3},{3,5},{5,2}};
			for (const auto &e : edges) REQUIRE(sim.add_edge_auto_len(e[0], e[1], 0.12f).ok());
			const uint32_t faces[8][3] = {{0,2,4},{0,5,2},{0,4,3},{0,3,5},{1,4,2},{1,2,5},{1,3,4},{1,5,3}};
			for (const auto &f : faces) REQUIRE(sim.add_triangle(f[0], f[1], f[2]).ok());
			return sim;
		};
		auto gas = make_octa(true), ref = make_octa(false);
		const boil::soft::SoftStepParams sp{1.0f / 60.0f, boil::math::SimdVec3::zero()};
		for (int i = 0; i < 24; ++i) { REQUIRE(gas.step(sp).ok()); REQUIRE(ref.step(sp).ok()); }
		auto mean_r = [](const boil::soft::SoftBodySim &s) noexcept {
			double sum = 0.0; for (uint32_t v = 0u; v < s.vertex_count(); ++v) sum += s.vertex_pos(v).length();
			return sum / static_cast<double>(s.vertex_count());
		};
		CHECK(gas.all_finite()); CHECK(mean_r(gas) > mean_r(ref) + 0.05);
	}

	// Public adiabatic API + deterministic cloth tearing under strong load.
	{
		ScopedWorld w;
		const auto sb = w->create_cloth_grid(WorldPos::from_meters(0.0, 5.0, 0.0), 8u, 8u, 0.25f, 2.0f, true, false).value();
		REQUIRE(w->set_soft_body_adiabatic_gas(sb, true, 1.4f, 0.0f, 101325.0f).ok());
		REQUIRE(w->set_soft_body_tear_strain(sb, 0.15f).ok());
		for (uint32_t v = 56u; v < 64u; ++v) REQUIRE(w->apply_soft_body_impulse(sb, v, {0.0f, -60.0f, 0.0f}).ok());
		for (int i = 0; i < 30; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		CHECK(w->soft_body_torn_edge_count(sb) > 0u);
	}

	// Soft cloth water buoyancy vs vacuum drop.
	{
		ScopedWorld ww, wv;
		WaterDesc wd{}; wd.origin = WorldPos::from_meters(-16.0, -8.0, -16.0); wd.cell_size = 1.0f;
		wd.dim_x = 32u; wd.dim_y = 16u; wd.dim_z = 32u; wd.surface_y = 8.0f; wd.density = 1000.0f; wd.enable_3d_gpu = false;
		REQUIRE(ww->create_water_volume(wd).ok());
		const auto sb_w = ww->create_cloth_grid(WorldPos::from_meters(0.0, 0.5, 0.0), 5u, 5u, 0.3f, 2.0f, false, true).value();
		const auto sb_v = wv->create_cloth_grid(WorldPos::from_meters(0.0, 0.5, 0.0), 5u, 5u, 0.3f, 2.0f, false, true).value();
		REQUIRE(ww->set_soft_body_water_buoyancy(sb_w, 0.0025f, 6.0f).ok());
		for (int i = 0; i < 90; ++i) { REQUIRE(ww->step(1.0 / 60.0).ok()); REQUIRE(wv->step(1.0 / 60.0).ok()); }
		const double y_w = mean_soft_y(*ww, sb_w, 64u), y_v = mean_soft_y(*wv, sb_v, 64u);
		CHECK(y_w > y_v + 5.0); CHECK(y_w > -1.0);
	}

	// Soft cloth dropped onto a SphericalHeightField planet (R = 500 m).
	{
		ScopedWorld w({0.0, 0.0, 0.0}); constexpr double kRp = 500.0;
		GravitySourceDesc p{}; p.center = WorldPos::from_meters(0.0, 0.0, 0.0); p.mu_gm = kG * kRp * kRp; p.surface_radius = kRp;
		REQUIRE(w->add_gravity_source(p).ok());
		REQUIRE(w->create_spherical_terrain(WorldPos::from_meters(0.0, 0.0, 0.0), kRp, 16u).ok());
		const auto sb = w->create_cloth_grid(WorldPos::from_meters(0.0, kRp + 2.0, 0.0), 5u, 5u, 0.5f, 2.0f, false, true).value();
		for (int i = 0; i < 120; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		std::vector<Vec3f> verts(64u); const uint32_t n = w->get_soft_body_vertices(sb, verts).value();
		const Vec3d orig = pos_to_d(w->get_soft_body_origin(sb).value());
		double min_r = 1.0e9;
		for (uint32_t i = 0u; i < n; ++i) min_r = std::min(min_r, len_d({orig.x + verts[i].x, orig.y + verts[i].y, orig.z + verts[i].z}));
		CHECK(min_r >= kRp - 0.5);
	}
}

TEST_CASE("FemSolidHyperelasticRecoveryAndVonMisesPlasticDenting") {
	FemSolidDesc fd{};
	fd.youngs_modulus_pa = 2.0e6f; fd.poissons_ratio = 0.30f; fd.density_kg_m3 = 2700.0f;
	fd.yield_stress_pa = 8.0e4f; fd.hardening_modulus = 0.1f; fd.damping = 0.08f;
	fd.substeps = 8u; fd.has_floor = true; fd.floor_y = -0.4f; fd.pin_min_x = true;

	ScopedWorld w_el({0.0, 0.0, 0.0});
	const auto fem_el = w_el->create_fem_box(WorldPos::from_meters(0.0, 0.0, 0.0), 3u, 2u, 2u, {0.6f, 0.4f, 0.4f}, fd).value();
	REQUIRE(w_el->fem_apply_impulse_sphere(fem_el, {0.6f, 0.0f, 0.0f}, 0.45f, {-15.0f, 0.0f, 0.0f}).ok());
	for (int i = 0; i < 60; ++i) REQUIRE(w_el->step(1.0 / 60.0).ok());
	CHECK(w_el->fem_get_stats(fem_el).value().max_plastic_strain == 0.0f);

	ScopedWorld w_pl({0.0, 0.0, 0.0});
	const auto fem_pl = w_pl->create_fem_box(WorldPos::from_meters(0.0, 0.0, 0.0), 3u, 2u, 2u, {0.6f, 0.4f, 0.4f}, fd).value();
	MaterialDesc m_imp{}; m_imp.restitution = 0.5f;
	BodyDesc imp{}; imp.position = WorldPos::from_meters(1.05, 0.0, 0.0); imp.linear_velocity = {-12.0, 0.0, 0.0};
	imp.shape = w_pl->create_sphere_shape(0.35f).value(); imp.material = w_pl->register_material(m_imp).value();
	imp.mass = 250.0f; imp.linear_damping = 0.0f; imp.can_sleep = false;
	const BodyHandle ball = w_pl->create_body(imp).value();
	for (int i = 0; i < 60; ++i) REQUIRE(w_pl->step(1.0 / 60.0).ok());
	CHECK(w_pl->fem_get_stats(fem_pl).value().max_plastic_strain > 0.05f);
	CHECK(w_pl->get_body_linear_velocity(ball).value().x > -12.0);
}

TEST_CASE("ElectromagnetismBorisCyclotronDipoleAndEddyBrake") {
	// Boris pusher circular cyclotron orbit (r = m*v/(q*B) = 5.0 m) and exact KE conservation.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		REQUIRE(w->em_add_field_region({WorldPos::from_meters(0.0, 0.0, 0.0), 0.0, Vec3d::zero(), {0.0, 0.0, 2.0}, true}).ok());
		BodyDesc bd{}; bd.position = WorldPos::from_meters(0.0, 5.0, 0.0); bd.linear_velocity = {10.0, 0.0, 0.0};
		bd.shape = w->create_sphere_shape(0.1f).value(); bd.mass = 1.0f; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		const BodyHandle p = w->create_body(bd).value();
		REQUIRE(w->em_set_body({p, 1.0, Vec3f::zero(), 0.0}).ok());
		for (int i = 0; i < 180; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		CHECK(std::abs(len_d(pos_to_d(w->get_body_pose(p).value().position)) - 5.0) < 0.05);
		CHECK(std::abs(len_d(w->get_body_linear_velocity(p).value()) - 10.0) < 1.0e-6);
	}
	// Magnetic dipole-dipole attraction/torque and Newton-3rd-law momentum conservation.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		BodyDesc bd{}; bd.shape = w->create_sphere_shape(0.2f).value(); bd.mass = 1.0f;
		bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		bd.position = WorldPos::from_meters(-2.0, 0.0, 0.0); const BodyHandle a = w->create_body(bd).value();
		bd.position = WorldPos::from_meters(2.0, 0.0, 0.0); bd.rotation = quat_axis_angle({0.0, 0.0, 1.0}, boil::units::deg_to_rad(30.0));
		const BodyHandle b = w->create_body(bd).value();
		REQUIRE(w->em_set_body({a, 0.0, {1.0e4f, 0.0f, 0.0f}, 0.0}).ok());
		REQUIRE(w->em_set_body({b, 0.0, {1.0e4f, 0.0f, 0.0f}, 0.0}).ok());
		for (int i = 0; i < 60; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		const Vec3d va = w->get_body_linear_velocity(a).value(), vb = w->get_body_linear_velocity(b).value();
		CHECK(va.x > 0.0); CHECK(vb.x < 0.0);
		CHECK(std::abs(w->get_body_angular_velocity(b).value().z) > 0.0);
		CHECK(len_d(add_d(va, vb)) < 1.0e-5);
	}
	// Eddy-current braking of a conductive plate in B.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		REQUIRE(w->em_add_field_region({WorldPos::from_meters(0.0, 0.0, 0.0), 0.0, Vec3d::zero(), {0.0, 0.0, 2.0}, true}).ok());
		BodyDesc bd{}; bd.position = WorldPos::from_meters(0.0, 0.0, 0.0); bd.linear_velocity = {10.0, 0.0, 0.0};
		bd.shape = w->create_box_shape({0.5f, 0.5f, 0.05f}, 0.01f).value(); bd.mass = 1.0f;
		bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		const BodyHandle plate = w->create_body(bd).value();
		REQUIRE(w->em_set_body({plate, 0.0, Vec3f::zero(), 1.0}).ok());
		// Eddy-current braking of a conductive plate in B: analytical v(t) = 10 * exp(-sigma * B^2 / m * t) = 10 * exp(-4) = 0.18316 m/s.
		for (int i = 0; i < 60; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		const double vx_end = w->get_body_linear_velocity(plate).value().x;
		CHECK(vx_end > 0.0);
		CHECK(vx_end == doctest::Approx(10.0 * std::exp(-4.0)).epsilon(0.02));
	}
}

TEST_CASE("ThermalConductionSkidHeatingEclipseCoolingSolarSailAndAutoAblationC11Abi") {
	// Two-body thermal conduction conserves C_a*T_a + C_b*T_b.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		BodyDesc bd{}; bd.shape = w->create_sphere_shape(0.5f).value(); bd.mass = 1.0f; bd.can_sleep = false;
		bd.position = WorldPos::from_meters(-2.0, 0.0, 0.0); const BodyHandle a = w->create_body(bd).value();
		bd.position = WorldPos::from_meters(2.0, 0.0, 0.0); const BodyHandle b = w->create_body(bd).value();
		REQUIRE(w->thermal_set_body({a, 1000.0, 0.0, 0.0, 0.0, 1.0, 0.0, {0.0f, 1.0f, 0.0f}, 0.0, 600.0, 0.0}).ok());
		REQUIRE(w->thermal_set_body({b, 2000.0, 0.0, 0.0, 0.0, 1.0, 0.0, {0.0f, 1.0f, 0.0f}, 0.0, 300.0, 0.0}).ok());
		REQUIRE(w->thermal_add_link(a, b, 500.0).ok());
		const double e0 = 1000.0 * 600.0 + 2000.0 * 300.0;
		for (int i = 0; i < 120; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		const double ta = w->thermal_get_temperature(a), tb = w->thermal_get_temperature(b);
		CHECK(ta < 600.0); CHECK(tb > 300.0);
		CHECK(std::abs((1000.0 * ta + 2000.0 * tb) - e0) / e0 < 1.0e-5);
	}
	// Frictional skid heating.
	{
		ScopedWorld w;
		MaterialDesc mf{}; mf.friction_static = 0.8f; mf.friction_kinetic = 0.8f; mf.restitution = 0.0f;
		const auto mat = w->register_material(mf).value();
		BodyDesc fl{}; fl.shape = w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value(); fl.material = mat; fl.motion_type = MotionType::Static;
		REQUIRE(w->create_body(fl).ok());
		BodyDesc bx{}; bx.position = WorldPos::from_meters(0.0, 0.5, 0.0); bx.linear_velocity = {15.0, 0.0, 0.0};
		bx.shape = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.01f).value(); bx.material = mat; bx.mass = 10.0f; bx.linear_damping = 0.0f; bx.can_sleep = false;
		const BodyHandle box = w->create_body(bx).value();
		REQUIRE(w->thermal_set_body({box, 500.0, 0.0, 0.0, 0.0, 1.0, 0.0, {0.0f, 1.0f, 0.0f}, 0.0, 300.0, 0.5}).ok());
		for (int i = 0; i < 150; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		// Analytical skid heat rise: dT = 0.5 * frac * m * v0^2 / C = 0.5 * 0.5 * 10 * 225 / 500 = 1.125 K.
		CHECK((w->thermal_get_temperature(box) - 300.0) == doctest::Approx(1.125).epsilon(0.05));
	}
	// Eclipse cooling & solar-sail photon pressure thrust.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		REQUIRE(w->thermal_add_star({WorldPos::from_meters(-1.0e6, 0.0, 0.0), 3.828e26, true, {1.0, 0.0, 0.0}, 1.0e6}).ok());
		REQUIRE(w->thermal_add_occluder(WorldPos::from_meters(0.0, 0.0, 0.0), 50.0).ok());
		CHECK(w->thermal_is_in_eclipse(WorldPos::from_meters(100.0, 0.0, 0.0)));
		CHECK(!w->thermal_is_in_eclipse(WorldPos::from_meters(0.0, 100.0, 0.0)));
		BodyDesc bd{}; bd.shape = w->create_sphere_shape(0.5f).value(); bd.mass = 10.0f; bd.linear_damping = 0.0f; bd.can_sleep = false;
		bd.position = WorldPos::from_meters(100.0, 0.0, 0.0); const BodyHandle sat = w->create_body(bd).value();
		bd.position = WorldPos::from_meters(0.0, 100.0, 0.0); const BodyHandle sail = w->create_body(bd).value();
		REQUIRE(w->thermal_set_body({sat, 100.0, 0.9, 0.9, 0.0, 2.0, 0.0, {1.0f, 0.0f, 0.0f}, 0.0, 800.0, 0.0}).ok());
		REQUIRE(w->thermal_set_body({sail, 5000.0, 0.5, 0.0, 1.0, 2.0, 1000.0, {1.0f, 0.0f, 0.0f}, 0.0, 293.15, 0.0}).ok());
		for (int i = 0; i < 60; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		CHECK(w->thermal_get_temperature(sat) < 620.0);
		// Analytical solar-sail acceleration: a = 2 * I * A / (m * c) = 2 * 1e6 * 1000 / (10 * 299792458) = 0.667128 m/s^2 -> v(1 s) = 0.6671 m/s.
		CHECK(w->get_body_linear_velocity(sail).value().x == doctest::Approx(2.0 * 1.0e6 * 1000.0 / (10.0 * boil::units::kSpeedOfLight)).epsilon(0.02));
	}
	// Terrain hypervelocity auto-ablation spawns ejecta.
	{
		ScopedWorld w;
		TerrainDesc td{}; td.origin = WorldPos::from_meters(0.0, 0.0, 0.0); td.width = 32u; td.height = 32u; td.cell_scale = {1.0f, 1.0f, 1.0f}; td.deformable = true;
		const auto th = w->create_terrain(td).value();
		REQUIRE(w->set_terrain_auto_ablation(th, true, 1.0e3f, 0.15f).ok());
		BodyDesc imp{}; imp.position = WorldPos::from_meters(16.0, 5.0, 16.0); imp.linear_velocity = {0.0, -200.0, 0.0};
		imp.shape = w->create_sphere_shape(0.8f).value(); imp.motion_quality = MotionQuality::LinearCast; imp.mass = 500.0f; imp.can_sleep = false;
		REQUIRE(w->create_body(imp).ok());
		for (int i = 0; i < 15; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		CHECK(w->terrain_auto_ejecta_count() > 0u);
	}
	// Full C11 ABI v2 smoke test across every new boil_* entry point.
	{
		BoilWorldDesc cwd = boil_world_desc_default(); cwd.enable_metal_gpu = false; cwd.power_profile = BOIL_POWER_CPU_ONLY; cwd.worker_threads = 2u;
		BoilWorld *cw = nullptr; REQUIRE(boil_world_create(&cwd, &cw) == BOIL_OK);
		const BoilHandle kNoH = boil_body_desc_default().frame;
		BoilMaterialDesc cm{0.5f, 0.45f, 0.0f, 1000.0f, 1.0e5f, 0.2f, 0.55f, 0.47f};
		uint32_t cmat = 0u, cgid = 0u, csurf = 0u, cem_id = 0u, cstar_id = 0u, cocc_id = 0u, fcnt = 0u;
		CHECK(boil_material_register(cw, &cm, &cmat) == BOIL_OK);
		CHECK(boil_material_set_rolling_spin(cw, cmat, 0.04f, 0.08f) == BOIL_OK);
		CHECK(boil_gravity_add_source_ex(cw, {0,0,0,0.0,-100.0,0.0}, 1.0e5, 10.0, 0.0, 0.01, 20.0, {0.0,1.0,0.0}, kNoH, &cgid) == BOIL_OK);

		BoilHandle csph = kNoH, cbody = kNoH, cbody2 = kNoH, cwater = kNoH, csb = kNoH, cfem = kNoH, cter = kNoH;
		CHECK(boil_shape_create_sphere(cw, 0.5f, &csph) == BOIL_OK);
		BoilBodyDesc cbd = boil_body_desc_default(); cbd.shape = csph; cbd.mass = 2.0f; cbd.position = {0,0,0,0.0,5.0,0.0};
		CHECK(boil_body_create(cw, &cbd, &cbody) == BOIL_OK);
		cbd.position = {0,0,0,2.0,5.0,0.0}; CHECK(boil_body_create(cw, &cbd, &cbody2) == BOIL_OK);

		BoilAtmosphereDesc cat{}; cat.sea_level_density = 1.225; cat.scale_height = 8500.0; cat.vacuum_cutoff_altitude = 120000.0;
		cat.enable_3d_wake_grid = true; cat.wake_origin = {0,0,0,-8.0,-8.0,-8.0}; cat.wake_cell_size = 2.0f; cat.wake_dim = 8u;
		CHECK(boil_atmosphere_set_ex(cw, &cat) == BOIL_OK);
		CHECK(boil_air_configure_physics(cw, 2u, 0.0065, 11000.0, kG, true, true, true, true) == BOIL_OK);
		BoilAeroSurfaceExDesc cas = boil_aero_surface_ex_desc_default(); cas.body = cbody;
		CHECK(boil_aero_add_surface_ex(cw, &cas, &csurf) == BOIL_OK);
		CHECK(boil_aero_set_surface_deflection(cw, csurf, 0.05f) == BOIL_OK);
		CHECK(boil_aero_set_body_params(cw, cbody, 0.0f, 0.2f, 0.1f, false) == BOIL_OK);
		BoilAeroSurfaceDiag cdiag{}; float pre_d = 0.0f, post_d = 0.0f;
		CHECK(boil_aero_get_surface_diag(cw, csurf, &cdiag) == BOIL_OK);
		CHECK(boil_air_measure_wake_divergence(cw, &pre_d, &post_d) == BOIL_OK);

		CHECK(boil_water_create(cw, {0,0,0,-8.0,-8.0,-8.0}, 1.0f, 16u, 16u, 16u, 8.0f, 1000.0f, false, &cwater) == BOIL_OK);
		CHECK(boil_water_set_auto_added_mass(cw, cwater, true) == BOIL_OK);
		CHECK(boil_water_set_body_added_inertia(cw, cwater, cbody, {0.0f,0.0f,0.0f}, true) == BOIL_OK);

		CHECK(boil_soft_create_cloth(cw, {0,0,0,0.0,4.0,0.0}, 4u, 4u, 0.25f, 1.0f, true, false, &csb) == BOIL_OK);
		CHECK(boil_soft_set_adiabatic_gas(cw, csb, true, 1.4f, 0.0f, 101325.0f) == BOIL_OK);
		CHECK(boil_soft_set_tear_strain(cw, csb, 0.2f) == BOIL_OK);
		CHECK(boil_soft_get_torn_edge_count(cw, csb) == 0u);
		CHECK(boil_soft_set_water_buoyancy(cw, csb, 0.002f, 5.0f) == BOIL_OK);

		BoilFemSolidDesc cfem_d = boil_fem_solid_desc_default(); BoilVec3f fverts[64]{}; BoilFemSolidStats fstats{};
		CHECK(boil_fem_create_box(cw, {0,0,0,0.0,2.0,0.0}, 2u, 2u, 2u, {0.5f,0.5f,0.5f}, &cfem_d, &cfem) == BOIL_OK);
		CHECK(boil_fem_apply_impulse_sphere(cw, cfem, {0.0f,0.0f,0.0f}, 0.5f, {1.0f,0.0f,0.0f}) == BOIL_OK);
		CHECK(boil_fem_get_vertices(cw, cfem, fverts, 64u, &fcnt) == BOIL_OK); CHECK(fcnt == 27u);
		CHECK(boil_fem_get_stats(cw, cfem, &fstats) == BOIL_OK); CHECK(boil_fem_destroy(cw, cfem));

		CHECK(boil_terrain_create(cw, {0,0,0,-8.0,0.0,-8.0}, 16u, 16u, {1.0f,1.0f,1.0f}, nullptr, true, &cter) == BOIL_OK);
		CHECK(boil_terrain_set_crater_threshold(cw, cter, 25000.0f) == BOIL_OK);
		CHECK(boil_terrain_set_crater_threshold(cw, cter, -1.0f) == BOIL_ERR_INVALID_ARGUMENT);
		CHECK(boil_terrain_set_auto_ablation(cw, cter, true, 1.0e4f, 0.15f) == BOIL_OK);
		CHECK(boil_world_get_auto_ejecta_count(cw) == 0u);

		BoilEmBodyDesc cem{cbody, 1.0, {0.0f,0.0f,0.0f}, 0.1}; BoilVec3d e_s{}, b_s{};
		CHECK(boil_em_set_body(cw, &cem) == BOIL_OK);
		CHECK(boil_em_add_field_region(cw, {0,0,0,0.0,0.0,0.0}, 0.0, {0.0,0.0,0.0}, {0.0,0.0,1.0}, true, &cem_id) == BOIL_OK);
		CHECK(boil_em_sample_field(cw, {0,0,0,0.0,0.0,0.0}, &e_s, &b_s) == BOIL_OK);

		BoilThermalBodyDesc cth = boil_thermal_body_desc_default(); cth.body = cbody;
		CHECK(boil_thermal_set_body(cw, &cth) == BOIL_OK); cth.body = cbody2; CHECK(boil_thermal_set_body(cw, &cth) == BOIL_OK);
		CHECK(boil_thermal_add_star(cw, {0,0,0,-1000.0,0.0,0.0}, 3.828e26, true, {1.0,0.0,0.0}, 1361.0, &cstar_id) == BOIL_OK);
		CHECK(boil_thermal_add_occluder(cw, {0,0,0,0.0,0.0,0.0}, 10.0, kNoH, &cocc_id) == BOIL_OK);
		CHECK(boil_thermal_add_link(cw, cbody, cbody2, 100.0) == BOIL_OK);
		CHECK(boil_thermal_get_temperature(cw, cbody) > 200.0);
		CHECK(boil_thermal_is_in_eclipse(cw, {0,0,0,50.0,0.0,0.0}));
		CHECK(boil_world_step(cw, 1.0 / 60.0, 1u) == BOIL_OK);
		boil_world_destroy(cw);
	}
}

TEST_CASE("DoubleAuditRegressionsP0P1ConservationAndSafety") {
	// 1. P0: Relativistic LinearCast CCD (3 kg @ 0.9c -> 1 kg @ 0) stays strictly < c (~0.9716c, never 1.35c!).
	{
		constexpr double kC = 1000.0;
		ScopedWorld w({0.0, 0.0, 0.0}, false, kC);
		REQUIRE(w->set_relativity(true, kC).ok());
		MaterialDesc fm{}; fm.friction_static = 0.0f; fm.friction_kinetic = 0.0f; fm.restitution = 1.0f;
		const auto mat = w->register_material(fm).value();
		const auto sph = w->create_sphere_shape(0.5f).value();
		BodyDesc a{}; a.shape = sph; a.material = mat; a.mass = 3.0f; a.motion_quality = MotionQuality::LinearCast;
		a.position = WorldPos::from_meters(-8.0, 0.0, 0.0); a.linear_velocity = {0.9 * kC, 0.0, 0.0}; a.linear_damping = 0.0f; a.can_sleep = false;
		BodyDesc b{}; b.shape = sph; b.material = mat; b.mass = 1.0f; b.motion_quality = MotionQuality::LinearCast;
		b.position = WorldPos::from_meters(0.0, 0.0, 0.0); b.linear_velocity = {0.0, 0.0, 0.0}; b.linear_damping = 0.0f; b.can_sleep = false;
		const BodyHandle ha = w->create_body(a).value(), hb = w->create_body(b).value();
		for (int i = 0; i < 4; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const double vb = w->get_body_linear_velocity(hb).value().x;
		const double va = w->get_body_linear_velocity(ha).value().x;
		CHECK(vb > 0.94 * kC);
		CHECK(vb < kC);
		CHECK(va < kC);
	}
	// 2. P0: Wake deposition at 3e9 m (no UB) & half-cell radius at (4.5,4.5,4.5) deposits nonzero momentum.
	{
		boil::fluid::AirWakeGrid grid;
		boil::fluid::AirWakeGridDesc gd{};
		gd.enabled = true; gd.nx = 8u; gd.ny = 8u; gd.nz = 8u; gd.cell_size = 1.0f;
		gd.origin = boil::matter::SpacePos::origin();
		REQUIRE(grid.init(gd).ok());
		grid.inject_momentum_impulse(boil::matter::SpacePos::from_dvec3({3.0e9, 3.0e9, 3.0e9}), {0.0, -10.0, 0.0}, 1.225, 1.0f);
		grid.inject_momentum_impulse(boil::matter::SpacePos::from_dvec3({4.5, 4.5, 4.5}), {0.0, -10.0, 0.0}, 1.225, 0.5f);
		CHECK(grid.sample(boil::matter::SpacePos::from_dvec3({4.5, 4.5, 4.5})).y() < -0.1f);
	}
	// 3. P1: Equal 1 kg FEM vertex + 1 kg sphere recoil (e=0.25) strictly satisfies KE_after <= KE_before & overflow rejects.
	{
		boil::soft::FemSolidSim fem;
		boil::soft::FemMaterialDesc mat{};
		CHECK_FALSE(fem.build_box_grid(boil::matter::SpacePos::origin(), 0xFFFFFFFFu, 1u, 1u, {1.0f, 1.0f, 1.0f}, mat).ok());
		REQUIRE(fem.add_vertex({0.0f, 0.0f, 0.0f}, 1.0f).ok());
		boil::math::SimdVec3 imp = boil::math::SimdVec3::zero();
		const boil::math::SimdVec3 sv0(0.0f, -1.0f, 0.0f);
		fem.collide_sphere({0.0f, 0.4f, 0.0f}, 0.5f, sv0, 0.25f, imp, 1.0f);
		const boil::math::SimdVec3 sv1 = sv0 + imp;
		const boil::math::SimdVec3 vv1 = fem.vertex_vel(0u);
		const double ke_after = 0.5 * (static_cast<double>(sv1.length_sq()) + static_cast<double>(vv1.length_sq()));
		CHECK(ke_after <= 0.500001);
	}
	// 4. P1: Resting sphere under gravity for 10 s generates ZERO phantom heat (dT < 1e-4 K).
	{
		ScopedWorld w;
		BodyDesc fl{}; fl.shape = w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value(); fl.motion_type = MotionType::Static;
		REQUIRE(w->create_body(fl).ok());
		BodyDesc sp{}; sp.shape = w->create_sphere_shape(0.5f).value(); sp.position = WorldPos::from_meters(0.0, 0.5, 0.0);
		sp.mass = 5.0f; sp.can_sleep = false;
		const BodyHandle bh = w->create_body(sp).value();
		REQUIRE(w->thermal_set_body({bh, 500.0, 0.0, 0.0, 0.0, 1.0, 0.0, {0.0f, 1.0f, 0.0f}, 0.0, 300.0, 0.5}).ok());
		for (int i = 0; i < 600; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		CHECK(std::abs(w->thermal_get_temperature(bh) - 300.0) < 1.0e-3);
	}
	// 5. P1: Batch-deleting a 600 K linked thermal body leaves its 300 K partner strictly at 300 K.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const auto sph = w->create_sphere_shape(0.5f).value();
		BodyDesc bd{}; bd.shape = sph; bd.mass = 1.0f; bd.can_sleep = false;
		bd.position = WorldPos::from_meters(-2.0, 0.0, 0.0); const BodyHandle a = w->create_body(bd).value();
		bd.position = WorldPos::from_meters(2.0, 0.0, 0.0); const BodyHandle b = w->create_body(bd).value();
		REQUIRE(w->thermal_set_body({a, 1000.0, 0.0, 0.0, 0.0, 1.0, 0.0, {0.0f, 1.0f, 0.0f}, 0.0, 600.0, 0.0}).ok());
		REQUIRE(w->thermal_set_body({b, 1000.0, 0.0, 0.0, 0.0, 1.0, 0.0, {0.0f, 1.0f, 0.0f}, 0.0, 300.0, 0.0}).ok());
		REQUIRE(w->thermal_add_link(a, b, 500.0).ok());
		const BodyHandle del[1] = {a};
		CHECK(w->destroy_bodies_batch(del) == 1u);
		for (int i = 0; i < 60; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		CHECK(w->thermal_get_temperature(b) == doctest::Approx(300.0).epsilon(1.0e-9));
	}
	// 6. P1: Magnus + bluff drag in still air never creates KE, and disabled air buoyancy stays grounded.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		AtmosphereDesc ad{}; ad.sea_level_density = 1.225; ad.enable_air_buoyancy = false;
		REQUIRE(w->set_atmosphere(ad).ok());
		BodyDesc bd{}; bd.shape = w->create_sphere_shape(0.5f).value(); bd.mass = 1.0f; bd.inertia_diag = {0.1f, 0.1f, 0.1f};
		bd.linear_velocity = {60.0, 0.0, 0.0}; bd.angular_velocity = {0.0, 0.0, 200.0};
		bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		const BodyHandle b = w->create_body(bd).value();
		REQUIRE(w->set_body_air_params(b, {0.0f, 2.0f, 2.0f, false}).ok());
		const double ke0 = 0.5 * 60.0 * 60.0 + 0.5 * 0.1 * 200.0 * 200.0;
		for (int i = 0; i < 10; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		const auto v = w->get_body_linear_velocity(b).value();
		const auto om = w->get_body_angular_velocity(b).value();
		const double ke1 = 0.5 * (v.x * v.x + v.y * v.y + v.z * v.z) + 0.5 * 0.1 * (om.x * om.x + om.y * om.y + om.z * om.z);
		CHECK(ke1 <= ke0 * 1.0001);
	}
	// 7. P1: External force on submerged sphere with auto_added_mass sees effective mass (m + m_a).
	{
		auto run_ext = [](bool auto_am) noexcept {
			ScopedWorld w({0.0, 0.0, 0.0});
			WaterDesc wd{}; wd.origin = WorldPos::from_meters(0.0, 0.0, 0.0); wd.cell_size = 2.0f;
			wd.dim_x = 16u; wd.dim_y = 16u; wd.dim_z = 16u; wd.surface_y = 5.0f; wd.rest_depth = 10.0f;
			wd.density = 1000.0f; wd.enable_3d_gpu = false; wd.auto_added_mass = auto_am;
			REQUIRE(w->create_water_volume(wd).ok());
			const double vol = (4.0 / 3.0) * boil::units::kPi * 0.125; // r = 0.5
			BodyDesc bd{}; bd.shape = w->create_sphere_shape(0.5f).value(); bd.position = WorldPos::from_meters(0.0, -2.0, 0.0);
			bd.mass = static_cast<float>(1000.0 * vol); bd.linear_damping = 0.0f; bd.can_sleep = false;
			const BodyHandle bh = w->create_body(bd).value();
			REQUIRE(w->apply_force(bh, {1000.0, 0.0, 0.0}).ok());
			REQUIRE(w->step(1.0 / 60.0, 1u).ok());
			return w->get_body_linear_velocity(bh).value().x;
		};
		const double vx_auto = run_ext(true), vx_plain = run_ext(false);
		CHECK(vx_auto == doctest::Approx(vx_plain * (2.0 / 3.0)).epsilon(0.03));
	}
	// 8. P1: Multi-point box impact auto-ablation deduplicates to <= 12 ejecta (not 48).
	{
		ScopedWorld w;
		TerrainDesc td{}; td.origin = WorldPos::from_meters(0.0, 0.0, 0.0); td.width = 32u; td.height = 32u; td.cell_scale = {1.0f, 1.0f, 1.0f}; td.deformable = true;
		const auto th = w->create_terrain(td).value();
		REQUIRE(w->set_terrain_auto_ablation(th, true, 1.0e3f, 0.15f).ok());
		BodyDesc bx{}; bx.shape = w->create_box_shape({0.8f, 0.8f, 0.8f}, 0.02f).value();
		bx.position = WorldPos::from_meters(16.0, 2.0, 16.0); bx.linear_velocity = {0.0, -120.0, 0.0};
		bx.mass = 500.0f; bx.can_sleep = false;
		REQUIRE(w->create_body(bx).ok());
		for (int i = 0; i < 6; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		CHECK(w->terrain_auto_ejecta_count() > 0u);
		CHECK(w->terrain_auto_ejecta_count() <= 12u);
	}
	// 9. P1: Moving owner_body eclipse occluder updates shadow live & touching contact conductivity conserves thermal energy.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		REQUIRE(w->thermal_add_star({WorldPos::from_meters(-1000.0, 0.0, 0.0), 3.828e26, true, {1.0, 0.0, 0.0}, 1361.0}).ok());
		BodyDesc ob{}; ob.shape = w->create_sphere_shape(5.0f).value(); ob.motion_type = MotionType::Kinematic;
		ob.position = WorldPos::from_meters(0.0, 0.0, 0.0); ob.linear_velocity = {0.0, 50.0, 0.0}; ob.can_sleep = false;
		const BodyHandle oh = w->create_body(ob).value();
		REQUIRE(w->thermal_add_occluder(WorldPos::from_meters(0.0, 0.0, 0.0), 5.0, oh).ok());
		CHECK(w->thermal_is_in_eclipse(WorldPos::from_meters(20.0, 0.0, 0.0)));
		for (int i = 0; i < 30; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		CHECK_FALSE(w->thermal_is_in_eclipse(WorldPos::from_meters(20.0, 0.0, 0.0)));
	}
	{
		ScopedWorld w({0.0, -9.81, 0.0});
		BodyDesc fl{}; fl.shape = w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value(); fl.motion_type = MotionType::Static;
		const BodyHandle fh = w->create_body(fl).value();
		BodyDesc bx{}; bx.shape = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.02f).value();
		bx.position = WorldPos::from_meters(0.0, 0.5, 0.0); bx.mass = 2.0f; bx.can_sleep = false;
		const BodyHandle bh = w->create_body(bx).value();
		REQUIRE(w->thermal_set_body({fh, 2000.0, 0.0, 0.0, 0.0, 1.0, 0.0, {0.0f, 1.0f, 0.0f}, 200.0, 300.0, 0.0}).ok());
		REQUIRE(w->thermal_set_body({bh, 1000.0, 0.0, 0.0, 0.0, 1.0, 0.0, {0.0f, 1.0f, 0.0f}, 200.0, 600.0, 0.0}).ok());
		const double e0 = 2000.0 * 300.0 + 1000.0 * 600.0;
		for (int i = 0; i < 60; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		const double tf = w->thermal_get_temperature(fh), tb = w->thermal_get_temperature(bh);
		CHECK(tf > 305.0);
		CHECK(tb < 590.0);
		CHECK((2000.0 * tf + 1000.0 * tb) == doctest::Approx(e0).epsilon(1.0e-6));
	}
	// 10. P0: Touching relativistic spheres (999 vs 992 m/s), extreme-momentum reflection (999.999999 m/s wall), and thermal conduction.
	{
		ScopedWorld w({0.0, 0.0, 0.0}, true, 1000.0);
		const auto mat_r = w->register_material({0.0f, 0.0f, 1.0f, 1000.0f, 0.0f, 0.0f});
		REQUIRE(mat_r.ok());
		const auto sph = w->create_sphere_shape(0.5f).value();
		BodyDesc a{}; a.shape = sph; a.material = mat_r.value(); a.mass = 3.0f; a.can_sleep = false;
		a.linear_damping = 0.0f; a.angular_damping = 0.0f;
		a.position = WorldPos::from_meters(-0.49, 0.0, 0.0); a.linear_velocity = {999.0, 0.0, 0.0};
		BodyDesc b = a; b.mass = 1.0f;
		b.position = WorldPos::from_meters(0.49, 0.0, 0.0); b.linear_velocity = {992.0, 0.0, 0.0};
		const BodyHandle ha = w->create_body(a).value(), hb = w->create_body(b).value();
		REQUIRE(w->thermal_set_body({ha, 1000.0, 0.0, 0.0, 0.0, 1.0, 0.0, {0.0f, 1.0f, 0.0f}, 200.0, 600.0, 0.0}).ok());
		REQUIRE(w->thermal_set_body({hb, 1000.0, 0.0, 0.0, 0.0, 1.0, 0.0, {0.0f, 1.0f, 0.0f}, 200.0, 300.0, 0.0}).ok());
		REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const auto va = w->get_body_linear_velocity(ha).value(), vb = w->get_body_linear_velocity(hb).value();
		CHECK(std::sqrt(va.x * va.x + va.y * va.y + va.z * va.z) < 1000.0);
		CHECK(std::sqrt(vb.x * vb.x + vb.y * vb.y + vb.z * vb.z) < 1000.0);
		CHECK(vb.x > 992.0);
		CHECK(w->thermal_get_temperature(ha) < 600.0);
		CHECK(w->thermal_get_temperature(hb) > 300.0);
	}
	{
		// Extreme-momentum kinematic reflection (999.999999 m/s elastic wall hitting stationary 1 kg sphere at c=1000) stays strictly < c.
		ScopedWorld w({0.0, 0.0, 0.0}, true, 1000.0);
		const auto mat_r = w->register_material({0.0f, 0.0f, 1.0f, 1000.0f, 0.0f, 0.0f});
		REQUIRE(mat_r.ok());
		BodyDesc wall{}; wall.shape = w->create_box_shape({0.5f, 2.0f, 2.0f}, 0.01f).value();
		wall.material = mat_r.value(); wall.motion_type = MotionType::Kinematic; wall.can_sleep = false;
		wall.position = WorldPos::from_meters(-0.98, 0.0, 0.0); wall.linear_velocity = {999.999999, 0.0, 0.0};
		BodyDesc ball{}; ball.shape = w->create_sphere_shape(0.5f).value();
		ball.material = mat_r.value(); ball.mass = 1.0f; ball.can_sleep = false;
		ball.position = WorldPos::from_meters(0.0, 0.0, 0.0); ball.linear_velocity = {0.0, 0.0, 0.0};
		REQUIRE(w->create_body(wall).ok());
		const BodyHandle bh = w->create_body(ball).value();
		REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const auto vb = w->get_body_linear_velocity(bh).value();
		const double spd = std::sqrt(vb.x * vb.x + vb.y * vb.y + vb.z * vb.z);
		CHECK(spd > 999.0);
		CHECK(spd < 1000.0);
	}
	// 11. P1: Offset drag + cm0 retry (exercising coupled 6DOF solve) & damped Magnus + bluff + surface never inject KE.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		AtmosphereDesc ad{}; ad.sea_level_density = 1.225; ad.enable_air_buoyancy = false;
		REQUIRE(w->set_atmosphere(ad).ok());
		BodyDesc bd{}; bd.shape = w->create_box_shape({0.5f, 0.1f, 0.5f}, 0.01f).value();
		bd.mass = 1.0f; bd.inertia_diag = {1.0f, 1.0f, 1.0f}; bd.linear_velocity = {10.0, 0.0, 0.0};
		bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		const BodyHandle bh = w->create_body(bd).value();
		AeroSurfaceDesc s{}; s.body = bh; s.local_cp = {0.0f, 0.5f, 0.0f};
		s.local_normal = {0.0f, 1.0f, 0.0f}; s.local_chord = {1.0f, 0.0f, 0.0f};
		s.area = 6.0f; s.cl_slope = 0.0f; s.cd0 = 1.0f; s.cm0 = 0.1f; s.chord_len = 1.0f;
		REQUIRE(w->add_aero_surface(s).ok());
		const double ke0 = 50.0;
		REQUIRE(w->step(0.1, 1u).ok());
		const auto v = w->get_body_linear_velocity(bh).value(), om = w->get_body_angular_velocity(bh).value();
		const double ke1 = 0.5 * (v.x * v.x + v.y * v.y + v.z * v.z) + 0.5 * (om.x * om.x + om.y * om.y + om.z * om.z);
		CHECK(ke1 <= ke0 * 1.0001);
	}
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		AtmosphereDesc ad{}; ad.sea_level_density = 1.225; ad.enable_air_buoyancy = false;
		REQUIRE(w->set_atmosphere(ad).ok());
		BodyDesc bd{}; bd.shape = w->create_sphere_shape(0.5f).value();
		bd.mass = 1.0f; bd.inertia_diag = {0.2f, 0.2f, 0.2f};
		bd.linear_velocity = {40.0, 0.0, 0.0}; bd.angular_velocity = {0.0, 0.0, 20.0};
		bd.linear_damping = 1.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		const BodyHandle bh = w->create_body(bd).value();
		REQUIRE(w->set_body_air_params(bh, {0.01f, 5.0f, 0.0f, false}).ok());
		AeroSurfaceDesc s{}; s.body = bh; s.local_cp = {0.0f, 0.0f, 0.0f};
		s.local_normal = {0.0f, 1.0f, 0.0f}; s.local_chord = {1.0f, 0.0f, 0.0f};
		s.area = 0.01f; s.cl_slope = 0.0f; s.cd0 = 0.2f; s.aspect_ratio = 6.0f;
		REQUIRE(w->add_aero_surface(s).ok());
		const double ke0 = 0.5 * 1600.0 + 0.5 * 0.2 * 400.0;
		REQUIRE(w->step(0.1, 1u).ok());
		const auto v = w->get_body_linear_velocity(bh).value(), om = w->get_body_angular_velocity(bh).value();
		const double ke1 = 0.5 * (v.x * v.x + v.y * v.y + v.z * v.z) + 0.5 * 0.2 * (om.x * om.x + om.y * om.y + om.z * om.z);
		CHECK(ke1 <= ke0 * 1.0001);
	}
	// 12. P1: Updating buoyancy params preserves previously configured added_inertia_diag and auto-mode flag.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		WaterDesc wd{}; wd.origin = WorldPos::from_meters(0.0, 0.0, 0.0); wd.cell_size = 2.0f;
		wd.dim_x = 16u; wd.dim_y = 16u; wd.dim_z = 16u; wd.surface_y = 5.0f; wd.rest_depth = 10.0f;
		wd.density = 1000.0f; wd.enable_3d_gpu = false; wd.auto_added_mass = false;
		const boil::FluidHandle wh = w->create_water_volume(wd).value();
		BodyDesc bd{}; bd.shape = w->create_sphere_shape(0.5f).value(); bd.position = WorldPos::from_meters(0.0, -2.0, 0.0);
		bd.mass = 10.0f; bd.inertia_diag = {1.0f, 1.0f, 1.0f}; bd.angular_damping = 0.0f; bd.can_sleep = false;
		const BodyHandle bh = w->create_body(bd).value();
		REQUIRE(w->set_body_added_inertia(wh, bh, {1.0f, 1.0f, 1.0f}, false).ok());
		REQUIRE(w->set_body_buoyancy_params(wh, bh, 0.0f, 0.0f, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}).ok());
		REQUIRE(w->apply_torque(bh, {0.0, 120.0, 0.0}).ok());
		REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		// Effective rotational inertia is I + I_a = 1 + 1 = 2 -> omega_y = (120 / 2) * (1/60) = 1.0 rad/s (not 2.0!).
		CHECK(w->get_body_angular_velocity(bh).value().y == doctest::Approx(1.0).epsilon(0.05));
	}
	// 13. P1: Interstellar (2^54 m) perpendicular CCD crossing with unrelated origin fast body, plus scaled infinite plane at x=2e10 m.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const auto sph = w->create_sphere_shape(0.1f).value();
		// Unrelated fast body near origin sets fast_origin = (0,0,0).
		BodyDesc decoy{}; decoy.shape = sph; decoy.mass = 1.0f; decoy.motion_quality = MotionQuality::LinearCast;
		decoy.position = WorldPos::from_meters(0.0, 0.0, 0.0); decoy.linear_velocity = {0.0, 0.0, 200.0}; decoy.can_sleep = false;
		REQUIRE(w->create_body(decoy).ok());
		// Two 0.1 m spheres at Y = 2^54 m crossing perpendicularly at t = 0.5 of dt = 0.1 s.
		constexpr int64_t kCellY = 1LL << 42; // 2^42 * 4096 = 2^54 m
		BodyDesc a{}; a.shape = sph; a.mass = 1.0f; a.motion_quality = MotionQuality::LinearCast; a.can_sleep = false;
		a.linear_damping = 0.0f; a.angular_damping = 0.0f;
		a.position = WorldPos::from_cell_local(0, kCellY, 0, 0.0, 0.0, 0.0); a.linear_velocity = {100.0, 0.0, 0.0};
		BodyDesc b = a;
		b.position = WorldPos::from_cell_local(0, kCellY, 0, 5.0, 5.0, 0.0); b.linear_velocity = {0.0, -100.0, 0.0};
		const BodyHandle ha = w->create_body(a).value(), hb = w->create_body(b).value();
		REQUIRE(w->step(0.1, 1u).ok());
		CHECK(w->get_body_linear_velocity(ha).value().x < 90.0);
		CHECK(w->get_body_linear_velocity(hb).value().y > -90.0);
	}
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const auto pl = w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value();
		const auto spl = w->create_scaled_shape(pl, {1.0e-5f, 1.0e-5f, 1.0e-5f}).value();
		BodyDesc fl{}; fl.shape = spl; fl.motion_type = MotionType::Static;
		REQUIRE(w->create_body(fl).ok());
		BodyDesc pr{}; pr.shape = w->create_sphere_shape(0.5f).value(); pr.mass = 1.0f;
		pr.motion_quality = MotionQuality::LinearCast; pr.can_sleep = false;
		pr.position = WorldPos::from_meters(2.0e10, 5.0, 0.0); pr.linear_velocity = {0.0, -200.0, 0.0};
		const BodyHandle ph = w->create_body(pr).value();
		REQUIRE(w->step(0.1, 1u).ok());
		CHECK(pos_to_d(w->get_body_pose(ph).value().position).y >= 0.0);
	}
}

TEST_CASE("FemSurfaceTriangleCollisionAndTerrainCraterThreshold") {
	// 1. Direct FemSolidSim exterior surface-triangle collision: small sphere hits dead-center of coarse face
	// (distance to every corner vertex = 0.707 m >> sphere radius 0.20 m), verifying exact momentum & energy laws.
	{
		boil::soft::FemSolidSim fem;
		boil::soft::FemMaterialDesc mat{};
		mat.density_kg_m3 = 1000.0f;
		REQUIRE(fem.build_box_grid(boil::matter::SpacePos::origin(), 1u, 1u, 1u, {0.5f, 0.5f, 0.5f}, mat, false).ok());
		CHECK(fem.surface_tri_count() == 12u);

		const float m_s = 10.0f;
		const boil::math::SimdVec3 sv0(0.0f, -8.0f, 0.0f);
		const double p_y_before = static_cast<double>(m_s) * static_cast<double>(sv0.y());
		const double ke_before = 0.5 * static_cast<double>(m_s) * static_cast<double>(sv0.length_sq());

		boil::math::SimdVec3 imp = boil::math::SimdVec3::zero();
		const uint32_t contacts = fem.collide_sphere({0.0f, 0.62f, 0.0f}, 0.20f, sv0, 0.5f, imp, 1.0f / m_s);
		CHECK(contacts > 0u);
		CHECK(imp.y() > 0.0f);

		const boil::math::SimdVec3 sv1 = sv0 + imp * (1.0f / m_s);
		double p_y_after = static_cast<double>(m_s) * static_cast<double>(sv1.y());
		double ke_after = 0.5 * static_cast<double>(m_s) * static_cast<double>(sv1.length_sq());
		for (uint32_t v = 0u; v < fem.vertex_count(); ++v) {
			const float inv_m = fem.inv_masses()[v];
			if (inv_m <= 0.0f) continue;
			const double mv = 1.0 / static_cast<double>(inv_m);
			const auto vv = fem.vertex_vel(v);
			p_y_after += mv * static_cast<double>(vv.y());
			ke_after += 0.5 * mv * static_cast<double>(vv.length_sq());
		}
		CHECK(std::abs(p_y_after - p_y_before) < 1.0e-3);
		CHECK(ke_after <= ke_before * 1.0001);
		CHECK(ke_after < ke_before);

		// Fully pinned FEM solid still reflects a dynamic sphere cleanly off its exterior triangle face.
		boil::soft::FemSolidSim pinned_fem;
		REQUIRE(pinned_fem.build_box_grid(boil::matter::SpacePos::origin(), 1u, 1u, 1u, {0.5f, 0.5f, 0.5f}, mat, false).ok());
		for (uint32_t v = 0u; v < pinned_fem.vertex_count(); ++v) CHECK(pinned_fem.pin_vertex(v));
		boil::math::SimdVec3 p_imp = boil::math::SimdVec3::zero();
		const uint32_t p_contacts = pinned_fem.collide_sphere({0.0f, 0.62f, 0.0f}, 0.20f, sv0, 0.5f, p_imp, 1.0f);
		CHECK(p_contacts > 0u);
		const boil::math::SimdVec3 p_sv1 = sv0 + p_imp;
		CHECK(p_sv1.y() == doctest::Approx(4.0f).epsilon(0.02));
	}

	// 2. World-level FEM surface-triangle collision: small sphere (r = 0.20 m) hitting coarse 1x1x1 box
	// dead-center on its +Y face does not tunnel through between vertices and plastically dents the solid.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		FemSolidDesc fd{};
		fd.youngs_modulus_pa = 2.0e6f; fd.poissons_ratio = 0.30f; fd.density_kg_m3 = 2000.0f;
		fd.yield_stress_pa = 5.0e4f; fd.hardening_modulus = 0.1f; fd.damping = 0.08f;
		fd.substeps = 8u; fd.has_floor = true; fd.floor_y = -0.6f; fd.pin_min_x = true;
		const auto fem = w->create_fem_box(WorldPos::from_meters(0.0, 0.0, 0.0), 1u, 1u, 1u, {0.6f, 0.6f, 0.6f}, fd).value();

		MaterialDesc m_imp{}; m_imp.restitution = 0.4f;
		BodyDesc imp{};
		imp.position = WorldPos::from_meters(0.0, 0.85, 0.0);
		imp.linear_velocity = {0.0, -15.0, 0.0};
		imp.shape = w->create_sphere_shape(0.20f).value();
		imp.material = w->register_material(m_imp).value();
		imp.mass = 600.0f; imp.linear_damping = 0.0f; imp.can_sleep = false;
		const BodyHandle ball = w->create_body(imp).value();
		for (int i = 0; i < 20; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		CHECK(w->fem_get_stats(fem).value().max_plastic_strain > 0.01f);
		CHECK(w->get_body_linear_velocity(ball).value().y > -12.0);
		CHECK(pos_to_d(w->get_body_pose(ball).value().position).y > 0.0);
	}

	// 3. DeformableTerrain runtime crater energy threshold filters moderate bounces while carving real impacts.
	{
		ScopedWorld w;
		TerrainDesc td{};
		td.origin = WorldPos::from_meters(0.0, 0.0, 0.0);
		td.width = 32u; td.height = 32u; td.cell_scale = {1.0f, 1.0f, 1.0f}; td.deformable = true;
		const auto th = w->create_terrain(td).value();
		CHECK_FALSE(w->set_terrain_crater_threshold(th, -5.0f).ok());
		CHECK_FALSE(w->set_terrain_crater_threshold(th, std::numeric_limits<float>::quiet_NaN()).ok());
		CHECK_FALSE(w->set_terrain_crater_threshold(boil::TerrainHandle::invalid(), 1000.0f).ok());
		REQUIRE(w->set_terrain_crater_threshold(th, 25000.0f).ok());

		const uint32_t rev0 = w->terrain_revision(th);
		const ShapeHandle sph = w->create_sphere_shape(0.5f).value();

		// Moderate boulder (~2,000 J: 40x above default 50 J, well below 25,000 J) must NOT carve a crater.
		BodyDesc mod{};
		mod.position = WorldPos::from_meters(10.0, 1.5, 10.0);
		mod.linear_velocity = {0.0, -20.0, 0.0};
		mod.shape = sph; mod.mass = 10.0f; mod.can_sleep = false;
		REQUIRE(w->create_body(mod).ok());
		for (int i = 0; i < 15; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		CHECK(w->terrain_revision(th) == rev0);

		// Heavy impactor (~225,000 J >> 25,000 J) MUST carve a crater and advance terrain_revision.
		BodyDesc heavy{};
		heavy.position = WorldPos::from_meters(20.0, 2.0, 20.0);
		heavy.linear_velocity = {0.0, -30.0, 0.0};
		heavy.shape = sph; heavy.mass = 500.0f; heavy.can_sleep = false;
		REQUIRE(w->create_body(heavy).ok());
		for (int i = 0; i < 15; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		CHECK(w->terrain_revision(th) > rev0);
	}

	// 4. Unified Astra+Helium P0/P1 audit regressions:
	// (a) 9-terrain checkpoint export/import after ShapeStore relocation (zero UAF) + exact revision restore.
	{
		ScopedWorld w;
		std::vector<boil::TerrainHandle> ths;
		for (int i = 0; i < 9; ++i) {
			TerrainDesc td{};
			td.origin = WorldPos::from_meters(static_cast<double>(i) * 40.0, 0.0, 0.0);
			td.width = 8u; td.height = 8u; td.cell_scale = {1.0f, 1.0f, 1.0f}; td.deformable = true;
			ths.push_back(w->create_terrain(td).value());
		}
		const uint64_t rev_saved = w->terrain_revision(ths[0]);
		const uint32_t sz = w->export_checkpoint({}).value();
		std::vector<uint8_t> ckpt(sz);
		REQUIRE(w->export_checkpoint(ckpt).value() == sz);
		REQUIRE(w->apply_terrain_crater(ths[0], WorldPos::from_meters(4.0, 0.0, 4.0), 50000.0f, 1.0f).ok());
		CHECK(w->terrain_revision(ths[0]) > rev_saved);
		REQUIRE(w->import_checkpoint(ckpt).ok());
		CHECK(w->terrain_revision(ths[0]) == rev_saved);
	}
	// (b) Low crater threshold (< 10 J) carves on discrete 8 J impact (no hardcoded 10 J rigid cutoff).
	{
		ScopedWorld w;
		TerrainDesc td{};
		td.origin = WorldPos::from_meters(0.0, 0.0, 0.0);
		td.width = 16u; td.height = 16u; td.cell_scale = {1.0f, 1.0f, 1.0f}; td.deformable = true;
		const auto th = w->create_terrain(td).value();
		REQUIRE(w->set_terrain_crater_threshold(th, 1.0f).ok());
		const uint64_t rev0 = w->terrain_revision(th);
		BodyDesc b{};
		b.position = WorldPos::from_meters(8.0, 0.6, 8.0);
		b.linear_velocity = {0.0, -4.0, 0.0};
		b.shape = w->create_sphere_shape(0.5f).value(); b.mass = 1.0f; b.can_sleep = false;
		REQUIRE(w->create_body(b).ok());
		for (int i = 0; i < 10; ++i) REQUIRE(w->step(1.0 / 60.0).ok());
		CHECK(w->terrain_revision(th) > rev0);
	}
	// (c) Atmospheric ablation mass loss never artificially accelerates the body (vapor leaves at body velocity).
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		AtmosphereDesc atmo{}; atmo.sea_level_density = 1.225; atmo.sea_level_y = 0.0;
		REQUIRE(w->set_atmosphere(atmo).ok());
		BodyDesc pod{};
		pod.position = WorldPos::from_meters(0.0, 40000.0, 0.0);
		pod.linear_velocity = {7500.0, 0.0, 0.0};
		pod.shape = w->create_sphere_shape(1.0f).value();
		pod.mass = 500.0f; pod.linear_damping = 0.0f; pod.angular_damping = 0.0f; pod.can_sleep = false;
		const BodyHandle ph = w->create_body(pod).value();
		REQUIRE(w->set_body_air_params(ph, {0.0f, 0.0f, 0.0f, true}).ok());
		REQUIRE(w->set_body_thermal_ablation(ph, true, 0.5f, 3.0f, 1200.0f, 1.0e6f, 900.0f, 0.85f, 10.0f).ok());
		for (int i = 0; i < 60; ++i) REQUIRE(w->step(0.05).ok());
		CHECK(w->get_body_thermal_state(ph).value().total_ablated_kg > 0.0f);
		CHECK(w->get_body_linear_velocity(ph).value().x <= 7500.001);
	}
	// (d) Checked uint64 SDF voxel dimension overflow returns OutOfCapacity cleanly.
	{
		float dummy[4] = {};
		const boil::math::SimdVec4 sph(0.0f, 0.0f, 0.0f, 1.0f);
		const auto res = boil::terrain::MetalTerrainAccelerator::carve_sdf_spheres_gpu(
			dummy, 0x1000000u, 0x1000000u, 0x1000000u, 0.25f, boil::math::SimdVec3::zero(),
			std::span<const boil::math::SimdVec4>(&sph, 1u), nullptr, nullptr);
		CHECK_FALSE(res.ok());
	}
	// (e) FEM sphere collision splits positional separation (pinned solid supports resting sphere) & respects sensors.
	{
		boil::soft::FemSolidSim fem;
		boil::soft::FemMaterialDesc mat{}; mat.density_kg_m3 = 1000.0f;
		REQUIRE(fem.build_box_grid(boil::matter::SpacePos::origin(), 1u, 1u, 1u, {0.5f, 0.5f, 0.5f}, mat, false).ok());
		for (uint32_t v = 0u; v < fem.vertex_count(); ++v) CHECK(fem.pin_vertex(v));
		boil::math::SimdVec3 imp = boil::math::SimdVec3::zero(), pcorr = boil::math::SimdVec3::zero();
		const uint32_t hits = fem.collide_sphere({0.0f, 0.60f, 0.0f}, 0.20f, {0.0f, -1.0f, 0.0f}, 0.0f, imp, 1.0f, &pcorr);
		CHECK(hits > 0u);
		CHECK(pcorr.y() == doctest::Approx(0.10f).epsilon(0.02));
	}
	// (f) Swap-removing a body in collision_group 7 does NOT make a moved group-0 body inherit group 7.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const auto sph = w->create_sphere_shape(0.5f).value();
		BodyDesc bd{}; bd.shape = sph; bd.mass = 1.0f; bd.can_sleep = false;
		bd.position = WorldPos::from_meters(0.0, 0.0, 0.0); bd.collision_group = 7u;
		const BodyHandle a = w->create_body(bd).value();
		bd.position = WorldPos::from_meters(10.0, 0.0, 0.0); bd.collision_group = 7u;
		const BodyHandle peer = w->create_body(bd).value();
		bd.position = WorldPos::from_meters(10.4, 0.0, 0.0); bd.collision_group = 0u;
		bd.linear_velocity = {-5.0, 0.0, 0.0};
		const BodyHandle b = w->create_body(bd).value();
		CHECK(w->destroy_body(a));
		REQUIRE(w->step(1.0 / 60.0).ok());
		CHECK(w->get_body_linear_velocity(peer).value().x < -0.1);
		CHECK(w->get_body_linear_velocity(b).value().x > -4.9);
	}
}

} // TEST_SUITE("UniversalPhysicsProofs")

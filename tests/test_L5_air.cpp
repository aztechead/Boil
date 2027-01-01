// Boil Physics Engine — Layer 5D Stratified Atmosphere, Wake Vorticity & Aerodynamics Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/metal_runtime.hpp"
#include "L1_substrate/thermal_governor.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L5_domains/fluid/air_solver.hpp"

#include <boil/units.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>

namespace {

using boil::core::AlignedBuffer;
using boil::fluid::AeroSurface;
using boil::fluid::AirSample;
using boil::fluid::AirSolver;
using boil::fluid::AtmosphereDesc;
using boil::fluid::WakeGridStats;
using boil::geom::ConvexPrimitive;
using boil::geom::ShapeStore;
using boil::gpu::MetalRuntime;
using boil::math::DQuat;
using boil::math::SimdDVec3;
using boil::math::SimdVec3;
using boil::matter::BodyCreateDesc;
using boil::matter::BodyStore;
using boil::matter::FluidWrench;
using boil::matter::MotionType;
using boil::matter::SpacePos;
using boil::substrate::AdaptiveBudget;
using boil::substrate::PowerMode;
using boil::substrate::ThermalLevel;
using boil::substrate::compute_adaptive_budget;

std::string resolve_repo_path(const char *rel_path) {
	const std::string rel(rel_path);
	if (std::ifstream(rel).is_open()) return rel;
	if (std::ifstream("../" + rel).is_open()) return "../" + rel;
#ifdef BOIL_SOURCE_DIR
	const std::string d = std::string(BOIL_SOURCE_DIR) + "/" + rel;
	if (std::ifstream(d).is_open()) return d;
#endif
	const std::string tf = __FILE__;
	const std::size_t slash = tf.find_last_of('/');
	return (slash != std::string::npos) ? (tf.substr(0, slash) + "/../" + rel) : rel;
}

struct ScopedAirMetallib {
	std::string air_path;
	std::string lib_path;
	bool valid = false;

	ScopedAirMetallib() {
		const std::string pid = std::to_string(static_cast<long>(::getpid()));
		air_path = "/tmp/boil_air_m4_test_" + pid + ".air";
		lib_path = "/tmp/boil_air_m4_test_" + pid + ".metallib";
		const std::string src = resolve_repo_path("shaders/boil_air_metal4.metal");
		const std::size_t slash = src.find_last_of('/');
		const std::string dir = (slash != std::string::npos) ? src.substr(0, slash) : "shaders";
		const std::string c1 =
			"xcrun -sdk macosx metal -std=metal3.2 -O2 -Wall -Wextra -Werror -Iinclude -I \"" +
			dir + "\" -c \"" + src + "\" -o \"" + air_path + "\"";
		const std::string c2 = "xcrun -sdk macosx metallib \"" + air_path + "\" -o \"" + lib_path + "\"";
		valid = (std::system(c1.c_str()) == 0) && (std::system(c2.c_str()) == 0);
	}

	~ScopedAirMetallib() {
		std::remove(air_path.c_str());
		std::remove(lib_path.c_str());
	}
};

} // namespace

TEST_SUITE("L5_AirAerodynamics") {
	TEST_CASE("StratifiedSpaceToAtmosphereProof") {
		AtmosphereDesc desc{};
		desc.spherical = true;
		desc.planet_center = SpacePos::from_dvec3(SimdDVec3(1.0e12, -2.5e11, 5.0e11));
		desc.planet_radius = boil::units::kEarthRadiusMeters;
		desc.sea_level_density = 1.225;
		desc.scale_height = 8'500.0;
		desc.vacuum_cutoff_altitude = 120'000.0;
		desc.ambient_wind = SimdVec3(12.0f, 0.0f, -4.0f);

		AirSolver solver;
		REQUIRE(solver.init(desc).ok());

		// Sea level sample (exact 1.225 kg/m^3 even at 10^12 m cosmic coordinates via SpacePos).
		const SpacePos sea_pos = desc.planet_center.translated(SimdDVec3(0.0, desc.planet_radius, 0.0));
		const AirSample sea = solver.sample_air(sea_pos);
		CHECK(sea.altitude == doctest::Approx(0.0).epsilon(1e-3));
		CHECK(sea.density == doctest::Approx(1.225f).epsilon(1e-4f));
		CHECK(sea.pressure == doctest::Approx(101'325.0f).epsilon(1e-2f));
		const float expected_sos = static_cast<float>(std::sqrt(1.4 * 287.05 * 288.15));
		CHECK(sea.speed_of_sound == doctest::Approx(expected_sos).epsilon(1e-2f));
		CHECK(sea.wind_velocity.is_close(desc.ambient_wind, 1e-6f));

		// One scale height (8,500 m): density == 1.225 / e.
		const SpacePos h_pos = desc.planet_center.translated(SimdDVec3(0.0, desc.planet_radius + 8'500.0, 0.0));
		const AirSample at_scale = solver.sample_air(h_pos);
		CHECK(at_scale.altitude == doctest::Approx(8'500.0).epsilon(1e-3));
		CHECK(at_scale.density == doctest::Approx(static_cast<float>(1.225 / std::exp(1.0))).epsilon(1e-4f));

		// Smooth taper inside [108 km, 120 km]: strictly positive and lower than raw exponential.
		const SpacePos taper_pos = desc.planet_center.translated(SimdDVec3(0.0, desc.planet_radius + 115'000.0, 0.0));
		const AirSample tapered = solver.sample_air(taper_pos);
		const double raw_exp = 1.225 * std::exp(-115'000.0 / 8'500.0);
		CHECK(tapered.density > 0.0f);
		CHECK(static_cast<double>(tapered.density) < raw_exp);

		// Orbital altitude (200 km): exact zero density, pressure, speed of sound, wind, and zero wrenches.
		const SpacePos orbit_pos = desc.planet_center.translated(SimdDVec3(desc.planet_radius + 200'000.0, 0.0, 0.0));
		const AirSample orbit = solver.sample_air(orbit_pos);
		CHECK(orbit.altitude == doctest::Approx(200'000.0).epsilon(1e-3));
		CHECK(orbit.density == 0.0f);
		CHECK(orbit.pressure == 0.0f);
		CHECK(orbit.speed_of_sound == 0.0f);
		CHECK(orbit.wind_velocity.length_sq() == 0.0f);

		ShapeStore shapes;
		const auto sphere_h = shapes.add_primitive(ConvexPrimitive::make_sphere(2.0f));
		REQUIRE(sphere_h.ok());
		BodyStore bodies;
		BodyCreateDesc bd{};
		bd.position = orbit_pos;
		bd.linear_velocity = SimdDVec3(0.0, 7'800.0, 0.0); // LEO orbital speed
		bd.angular_velocity = SimdDVec3(1.0, 0.5, -0.25);
		bd.mass = 500.0f;
		bd.shape = sphere_h.value();
		bd.motion_type = MotionType::Dynamic;
		const auto sat_h = bodies.create(bd);
		REQUIRE(sat_h.ok());

		AeroSurface panel{};
		panel.body_slot = bodies.slot_of(sat_h.value());
		panel.local_cp = SimdVec3(0.0f, 0.0f, -3.0f);
		panel.area = 20.0f;
		REQUIRE(solver.add_aero_surface(panel).ok());

		AlignedBuffer<FluidWrench, 16> wrenches;
		REQUIRE(solver.compute_body_wrenches(bodies, shapes, wrenches).ok());
		CHECK(wrenches.empty());
	}

	TEST_CASE("DYN12_TerminalVelocityEquilibriumProof") {
		constexpr float kMass = 10.0f;
		constexpr float kRadius = 0.25f;
		constexpr float kCd = 0.47f;
		constexpr double kRho = 1.225;
		constexpr double kG = boil::units::kGravityEarth;
		const double area = boil::units::kPi * static_cast<double>(kRadius) * static_cast<double>(kRadius);
		const double v_terminal = std::sqrt((2.0 * static_cast<double>(kMass) * kG) / (kRho * static_cast<double>(kCd) * area));

		AtmosphereDesc desc{};
		desc.spherical = false;
		desc.sea_level_y = 0.0;
		desc.sea_level_density = kRho;
		desc.scale_height = 1.0e9; // keep density constant during drop
		desc.vacuum_cutoff_altitude = 1.0e10;

		AirSolver solver;
		solver.set_body_drag_coefficient(kCd);
		REQUIRE(solver.init(desc).ok());

		ShapeStore shapes;
		const auto sphere_h = shapes.add_primitive(ConvexPrimitive::make_sphere(kRadius));
		REQUIRE(sphere_h.ok());

		BodyStore bodies;
		BodyCreateDesc bd{};
		bd.position = SpacePos::from_dvec3(SimdDVec3(0.0, 500.0, 0.0));
		bd.mass = kMass;
		bd.shape = sphere_h.value();
		bd.motion_type = MotionType::Dynamic;
		const auto body_h = bodies.create(bd);
		REQUIRE(body_h.ok());
		const uint32_t slot = bodies.slot_of(body_h.value());

		AlignedBuffer<FluidWrench, 16> wrenches;
		const SimdDVec3 gravity(0.0, -kG, 0.0);
		constexpr double kDt = 1.0 / 60.0;
		for (int step = 0; step < 1'200; ++step) {
			REQUIRE(solver.compute_body_wrenches(bodies, shapes, wrenches).ok());
			REQUIRE(wrenches.size() <= 1u);
			if (!wrenches.empty()) {
				CHECK(bodies.apply_force(body_h.value(), wrenches[0].force, false));
			}
			bodies.integrate_active_free_motion(kDt, gravity);
		}

		const double vy = bodies.linear_velocities()[slot].y();
		const double speed = -vy;
		const double rel_err = std::abs(speed - v_terminal) / v_terminal;
		std::printf(
			"[Boil L5_Air] DYN-12 Terminal Velocity | sim=%.4f m/s | exact=%.4f m/s | rel_err=%.4f%%\n",
			speed, v_terminal, rel_err * 100.0);
		CHECK(rel_err < 0.005);
	}

	TEST_CASE("AER_AirfoilLiftStallAndPitchingTorqueProof") {
		AtmosphereDesc desc{};
		desc.spherical = false;
		desc.sea_level_density = 1.225;
		AirSolver solver;
		solver.set_body_drag_coefficient(0.0f);
		solver.set_body_angular_damping(0.0f);
		REQUIRE(solver.init(desc).ok());

		AeroSurface wing{};
		wing.body_slot = 0u;
		wing.local_cp = SimdVec3(0.0f, 0.0f, -1.5f); // 1.5 m aft of COM
		wing.local_normal = SimdVec3::unit_y();
		wing.local_chord_axis = SimdVec3::unit_z();
		wing.area = 2.0f;
		wing.cl_slope = boil::units::kTwoPiF;
		wing.stall_angle_rad = boil::units::deg_to_rad(15.0f);
		wing.cd0 = 0.02f;
		wing.aspect_ratio = 6.0f;
		wing.oswald_efficiency = 0.8f;

		// Coefficient sweep across [0, 45] deg.
		float cl_0 = 0.0f, cd_0 = 0.0f;
		float cl_5 = 0.0f, cd_5 = 0.0f;
		float cl_10 = 0.0f, cd_10 = 0.0f;
		float cl_15 = 0.0f, cd_15 = 0.0f;
		float cl_20 = 0.0f, cd_20 = 0.0f;
		float cl_30 = 0.0f, cd_30 = 0.0f;
		float cl_45 = 0.0f, cd_45 = 0.0f;
		AirSolver::evaluate_surface_coefficients(wing, boil::units::deg_to_rad(0.0f), cl_0, cd_0);
		AirSolver::evaluate_surface_coefficients(wing, boil::units::deg_to_rad(5.0f), cl_5, cd_5);
		AirSolver::evaluate_surface_coefficients(wing, boil::units::deg_to_rad(10.0f), cl_10, cd_10);
		AirSolver::evaluate_surface_coefficients(wing, boil::units::deg_to_rad(15.0f), cl_15, cd_15);
		AirSolver::evaluate_surface_coefficients(wing, boil::units::deg_to_rad(20.0f), cl_20, cd_20);
		AirSolver::evaluate_surface_coefficients(wing, boil::units::deg_to_rad(30.0f), cl_30, cd_30);
		AirSolver::evaluate_surface_coefficients(wing, boil::units::deg_to_rad(45.0f), cl_45, cd_45);

		// Linear thin-airfoil lift slope below stall and exact induced drag formula.
		CHECK(cl_0 == doctest::Approx(0.0f).epsilon(1e-6f));
		CHECK(cd_0 == doctest::Approx(0.02f).epsilon(1e-6f));
		CHECK(cl_5 == doctest::Approx(boil::units::kTwoPiF * std::sin(boil::units::deg_to_rad(5.0f))).epsilon(1e-4f));
		CHECK(cl_10 == doctest::Approx(boil::units::kTwoPiF * std::sin(boil::units::deg_to_rad(10.0f))).epsilon(1e-4f));
		const float exp_cd10 = wing.cd0 + (cl_10 * cl_10) / (boil::units::kPiF * wing.aspect_ratio * wing.oswald_efficiency);
		CHECK(cd_10 == doctest::Approx(exp_cd10).epsilon(1e-5f));

		// Peak near stall (~15 deg) with smooth post-stall drop and induced+plate drag growth.
		float max_cl = 0.0f;
		int peak_deg = 0;
		for (int deg = 0; deg <= 45; ++deg) {
			float cl = 0.0f, cd = 0.0f;
			AirSolver::evaluate_surface_coefficients(wing, boil::units::deg_to_rad(static_cast<float>(deg)), cl, cd);
			if (cl > max_cl) {
				max_cl = cl;
				peak_deg = deg;
			}
		}
		CHECK(peak_deg == 15);
		CHECK(cl_20 < cl_15);
		CHECK(cl_30 < cl_20);
		CHECK(cl_45 < cl_15);
		CHECK(cd_15 > cd_10);
		CHECK(cd_30 > cd_15);
		CHECK(cd_45 > cd_30);

		// Full body wrench check: nose pitched up +10 deg flying along +Z with CP aft at -Z -> +X weathervane torque.
		ShapeStore shapes;
		BodyStore bodies;
		BodyCreateDesc bd{};
		bd.position = SpacePos::origin();
		bd.rotation = DQuat::from_axis_angle(SimdDVec3::unit_x(), boil::units::deg_to_rad(-10.0)); // +Z tilts toward +Y
		bd.linear_velocity = SimdDVec3(0.0, 0.0, 40.0);
		bd.mass = 50.0f;
		bd.inertia_diag = SimdVec3(100.0f, 150.0f, 50.0f);
		const auto body_h = bodies.create(bd);
		REQUIRE(body_h.ok());
		wing.body_slot = bodies.slot_of(body_h.value());
		REQUIRE(solver.add_aero_surface(wing).ok());

		AlignedBuffer<FluidWrench, 16> wrenches;
		REQUIRE(solver.compute_body_wrenches(bodies, shapes, wrenches).ok());
		REQUIRE(wrenches.size() == 1u);
		const double mach_40 = 40.0 / static_cast<double>(solver.sample_air(SpacePos::origin()).speed_of_sound);
		const double pg_40 = 1.0 / std::sqrt(1.0 - mach_40 * mach_40);
		const double cl_10_pg = static_cast<double>(cl_10) * pg_40;
		const double cd_10_pg = static_cast<double>(wing.cd0) + (cl_10_pg * cl_10_pg) / (boil::units::kPi * static_cast<double>(wing.aspect_ratio) * static_cast<double>(wing.oswald_efficiency));
		const float q_expected = 0.5f * 1.225f * 40.0f * 40.0f;
		CHECK(wrenches[0].dynamic_pressure == doctest::Approx(q_expected).epsilon(1e-3f));
		CHECK(wrenches[0].force.y() == doctest::Approx(static_cast<double>(q_expected) * cl_10_pg * static_cast<double>(wing.area)).epsilon(1e-2));
		CHECK(wrenches[0].force.z() == doctest::Approx(-static_cast<double>(q_expected) * cd_10_pg * static_cast<double>(wing.area)).epsilon(1e-2));
		// r_cp = (0, 0, -1.5) rotated; r x F gives positive X torque pitching the nose back down.
		CHECK(wrenches[0].torque.x() > 1000.0);
	}

	TEST_CASE("WakeDownwashCouplingProof") {
		AtmosphereDesc desc{};
		desc.spherical = false;
		desc.sea_level_density = 1.225;
		desc.grid_origin = SpacePos::from_dvec3(SimdDVec3(-16.0, -16.0, -16.0));
		desc.grid_nx = 32u;
		desc.grid_ny = 32u;
		desc.grid_nz = 32u;
		desc.cell_size = 1.0f;
		desc.ambient_wind = SimdVec3(0.0f, 0.0f, 0.0f);
		desc.vorticity_confinement = 1.5f;
		desc.wake_damping = 0.1f;

		AirSolver solver;
		solver.set_body_drag_coefficient(0.0f);
		REQUIRE(solver.init(desc).ok());

		// Inject strong downward rotor wash at (0, 4, 0).
		solver.inject_wake_impulse(SpacePos::from_dvec3(SimdDVec3(0.0, 4.0, 0.0)), SimdVec3(0.0f, -20.0f, 0.0f), 4.0f);

		AdaptiveBudget cpu_budget = compute_adaptive_budget(ThermalLevel::Nominal, false, PowerMode::CpuOnly);
		cpu_budget.fluid_grid_max_dim = 32u;
		for (int i = 0; i < 6; ++i) {
			REQUIRE(solver.step(1.0 / 60.0, cpu_budget).ok());
			CHECK(!solver.using_gpu_path());
		}

		// Trailing canopy directly below the rotor experiences downward air velocity & force.
		const SpacePos canopy_pos = SpacePos::from_dvec3(SimdDVec3(0.0, 2.0, 0.0));
		const AirSample sample = solver.sample_air(canopy_pos);
		CHECK(sample.wind_velocity.y() < -4.0f);

		ShapeStore shapes;
		BodyStore bodies;
		BodyCreateDesc bd{};
		bd.position = canopy_pos;
		bd.mass = 20.0f;
		const auto canopy_h = bodies.create(bd);
		REQUIRE(canopy_h.ok());

		AeroSurface canopy{};
		canopy.body_slot = bodies.slot_of(canopy_h.value());
		canopy.local_normal = SimdVec3::unit_y();
		canopy.local_chord_axis = SimdVec3::unit_z();
		canopy.area = 10.0f;
		REQUIRE(solver.add_aero_surface(canopy).ok());

		AlignedBuffer<FluidWrench, 16> wrenches;
		REQUIRE(solver.compute_body_wrenches(bodies, shapes, wrenches).ok());
		REQUIRE(wrenches.size() == 1u);
		CHECK(wrenches[0].force.y() < -100.0);
		std::printf(
			"[Boil L5_Air] Wake Downwash | vy_at_canopy=%.3f m/s | Fy=%.2f N\n",
			sample.wind_velocity.y(), wrenches[0].force.y());
	}

	TEST_CASE("LiveMetal4_64CubedFP16VorticityAdvectProof") {
		ScopedAirMetallib metallib;
		REQUIRE_MESSAGE(metallib.valid, "Failed to compile shaders/boil_air_metal4.metal");

		auto rt_res = MetalRuntime::create();
		REQUIRE(rt_res.ok());
		MetalRuntime *rt = rt_res.value();
		REQUIRE(rt != nullptr);

		AtmosphereDesc desc{};
		desc.spherical = false;
		desc.sea_level_density = 1.225;
		desc.grid_origin = SpacePos::from_dvec3(SimdDVec3(-32.0, -32.0, -32.0));
		desc.grid_nx = 64u;
		desc.grid_ny = 64u;
		desc.grid_nz = 64u;
		desc.cell_size = 1.0f;
		desc.ambient_wind = SimdVec3(6.0f, 0.0f, 0.0f);
		desc.vorticity_confinement = 2.0f;
		desc.wake_damping = 0.25f;
		desc.wake_viscosity = 0.04f;

		AirSolver solver;
		REQUIRE(solver.init(desc, rt, metallib.lib_path.c_str()).ok());
		REQUIRE(solver.has_gpu_pipeline());

		// Seed a rotor downwash jet + opposing shear pair for non-zero vorticity.
		solver.inject_wake_impulse(SpacePos::from_dvec3(SimdDVec3(-4.0, 2.0, 0.0)), SimdVec3(0.0f, -18.0f, 6.0f), 5.0f);
		solver.inject_wake_impulse(SpacePos::from_dvec3(SimdDVec3(-4.0, -2.0, 3.0)), SimdVec3(0.0f, 10.0f, -8.0f), 5.0f);

		const AdaptiveBudget gpu_budget = compute_adaptive_budget(ThermalLevel::Nominal, false, PowerMode::Performance);
		double sum_ms = 0.0;
		double min_ms = 1.0e9;
		double max_ms = 0.0;
		constexpr int kSteps = 10;
		for (int i = 0; i < kSteps; ++i) {
			double gpu_ms = 0.0;
			REQUIRE_MESSAGE(solver.step(1.0 / 60.0, gpu_budget, &gpu_ms).ok(), rt->last_error());
			CHECK(solver.using_gpu_path());
			sum_ms += gpu_ms;
			min_ms = std::min(min_ms, gpu_ms);
			max_ms = std::max(max_ms, gpu_ms);
		}

		const WakeGridStats stats = solver.wake_grid_stats();
		CHECK(stats.cell_count == 64ull * 64ull * 64ull);
		CHECK(stats.nonfinite_count == 0u);
		CHECK(stats.max_speed > 0.5f);
		CHECK(stats.max_speed <= desc.wake_max_speed + 0.1f);
		CHECK(stats.max_vorticity > 0.1f);

		// Verify downwind transport along +X from ambient wind (6 m/s * 10/60 s = +1.0 m).
		const AirSample downwind = solver.sample_air(SpacePos::from_dvec3(SimdDVec3(-3.0, 2.0, 0.0)));
		CHECK(downwind.wind_velocity.y() < -5.0f);

		std::printf(
			"[Boil L5_Air] Metal4 64^3 FP16 | backend=%s | steps=%d | avg=%.4f ms (min=%.4f, max=%.4f) | max_v=%.2f m/s | max_vort=%.2f 1/s | nonfinite=%u\n",
			rt->using_metal4_path() ? "Metal4" : "Metal3.2",
			kSteps,
			sum_ms / static_cast<double>(kSteps),
			min_ms,
			max_ms,
			stats.max_speed,
			stats.max_vorticity,
			stats.nonfinite_count);

		solver.shutdown();
		MetalRuntime::destroy(rt);
	}

	TEST_CASE("GentleBreezeDoesNotWakeHeavySleepingBodiesWhileStrongWindWakesLightBodies") {
		AtmosphereDesc desc{};
		desc.spherical = false;
		desc.sea_level_density = 1.225;
		desc.ambient_wind = SimdVec3(-4.5f, 0.0f, 0.0f);

		AirSolver solver;
		REQUIRE(solver.init(desc).ok());

		ShapeStore shapes;
		const auto box_h = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(0.55f, 0.24f, 0.42f))).value();

		BodyStore bodies;
		BodyCreateDesc heavy{};
		heavy.position = SpacePos::from_dvec3(SimdDVec3(0.0, 2.0, 0.0));
		heavy.shape = box_h;
		heavy.motion_type = MotionType::Dynamic;
		heavy.mass = 26.0f;
		heavy.inertia_diag = SimdVec3::splat(4.0f);
		heavy.start_active = false;
		const auto h_heavy = bodies.create(heavy).value();

		BodyCreateDesc light = heavy;
		light.position = SpacePos::from_dvec3(SimdDVec3(4.0, 2.0, 0.0));
		light.mass = 0.5f;
		const auto h_light = bodies.create(light).value();

		// Under Earth-gravity min_accel (1.18 m/s^2): 4.5 m/s breeze (~3.2 N) leaves 26 kg rock asleep, wakes 0.5 kg debris!
		const uint32_t woken_grav = solver.wake_bodies_in_wind(bodies, shapes, 1.0f, 1.18f);
		CHECK(woken_grav == 1u);
		CHECK(bodies.active_flags()[bodies.slot_of(h_heavy)] == 0u);
		CHECK(bodies.active_flags()[bodies.slot_of(h_light)] == 1u);

		// Under zero-g default (min_accel = 0.0f): exact force_threshold_n contract wakes the unanchored 26 kg body too!
		const uint32_t woken_zerog = solver.wake_bodies_in_wind(bodies, shapes, 1.0f, 0.0f);
		CHECK(woken_zerog == 1u);
		CHECK(bodies.active_flags()[bodies.slot_of(h_heavy)] == 1u);
	}
}

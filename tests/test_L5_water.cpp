// Boil Physics Engine — Layer 5 Dual-Tier Water Hydrodynamics & Metal 4 FP16 GPU Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L5_domains/fluid/water_solver.hpp"

#include <boil/units.hpp>

#include <cmath>
#include <cstdio>

namespace {

using boil::fluid::WaterSample;
using boil::fluid::WaterSolver;
using boil::fluid::WaterVolumeDesc;
using boil::geom::ConvexPrimitive;
using boil::geom::ShapeStore;
using boil::matter::BodyCreateDesc;
using boil::matter::BodyStore;
using boil::matter::FluidWrench;
using boil::matter::MotionType;
using boil::matter::SpacePos;
using boil::math::DQuat;
using boil::math::SimdDVec3;
using boil::math::SimdVec3;
using boil::substrate::AdaptiveBudget;
using boil::substrate::PowerMode;
using boil::substrate::ThermalLevel;
using boil::substrate::compute_adaptive_budget;

void apply_wrenches_and_step(
	WaterSolver &water,
	BodyStore &bodies,
	const ShapeStore &shapes,
	boil::core::AlignedBuffer<FluidWrench> &wrenches,
	float dt,
	double gravity,
	const AdaptiveBudget &budget)
{
	water.couple_bodies(bodies, shapes, dt, wrenches);
	for (const FluidWrench &w : wrenches) {
		const auto bh = bodies.handle_at_slot(w.body_slot);
		bodies.apply_force(bh, w.force, true);
		bodies.apply_torque(bh, w.torque, true);
	}
	bodies.integrate_active_free_motion(static_cast<double>(dt), SimdDVec3(0.0, -gravity, 0.0));
	const auto step_res = water.step(dt, budget);
	REQUIRE(step_res.ok());
}

} // namespace

TEST_SUITE("L5_WaterHydrodynamics") {
	TEST_CASE("ArchimedesBuoyancyEquilibriumSinkingAndRightingTorque") {
		constexpr double kG = boil::units::kGravityEarth;
		constexpr float kDt = 1.0f / 120.0f;

		WaterVolumeDesc desc{};
		desc.origin = SpacePos::origin();
		desc.cell_size = 0.5f;
		desc.dim_x = 32u;
		desc.dim_y = 16u;
		desc.dim_z = 32u;
		desc.surface_y = 0.0f;
		desc.density_kg_m3 = 1000.0f; // Exact 50% equilibrium draft for 500 kg/m^3 cube.
		desc.viscosity = 0.25f;
		desc.gravity = static_cast<float>(kG);
		desc.enable_3d_gpu = false;

		WaterSolver water;
		REQUIRE(water.init(desc).ok());

		ShapeStore shapes;
		auto box_res = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3::splat(0.5f)));
		REQUIRE(box_res.ok());

		BodyStore bodies;
		// 1) Half-density 1 m^3 cube (500 kg/m^3) dropped slightly above equilibrium.
		BodyCreateDesc float_desc{};
		float_desc.position = SpacePos::from_dvec3(SimdDVec3(-2.0, 0.25, 0.0));
		float_desc.shape = box_res.value();
		float_desc.motion_type = MotionType::Dynamic;
		float_desc.mass = 500.0f;
		float_desc.inertia_diag = SimdVec3::splat(500.0f / 6.0f);
		float_desc.linear_damping = 0.8f;
		float_desc.angular_damping = 0.8f;
		auto h_float = bodies.create(float_desc);
		REQUIRE(h_float.ok());

		// 2) Dense 1 m^3 cube (1500 kg/m^3) must sink continuously (F_b < m * g).
		BodyCreateDesc sink_desc = float_desc;
		sink_desc.position = SpacePos::from_dvec3(SimdDVec3(2.0, 0.0, 0.0));
		sink_desc.mass = 1500.0f;
		sink_desc.inertia_diag = SimdVec3::splat(1500.0f / 6.0f);
		auto h_sink = bodies.create(sink_desc);
		REQUIRE(h_sink.ok());

		// 3) Hydrostatically stable wide barge (2x1x2 m, B/H=2 -> GM > 0) tilted +25 deg around +Z
		//    must experience a negative Z restoring righting torque.
		auto barge_res = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(1.0f, 0.5f, 1.0f)));
		REQUIRE(barge_res.ok());
		BodyCreateDesc tilt_desc = float_desc;
		tilt_desc.shape = barge_res.value();
		tilt_desc.mass = 2000.0f;
		tilt_desc.inertia_diag = SimdVec3(800.0f, 1300.0f, 800.0f);
		tilt_desc.position = SpacePos::from_dvec3(SimdDVec3(0.0, 0.0, 3.0));
		tilt_desc.rotation = DQuat::from_axis_angle(SimdDVec3::unit_z(), boil::units::deg_to_rad(25.0));
		tilt_desc.linear_damping = 0.0f;
		tilt_desc.angular_damping = 0.0f;
		auto h_tilt = bodies.create(tilt_desc);
		REQUIRE(h_tilt.ok());

		// 4) Uniform 1 m^3 cube (500 kg/m^3, B/H=1 -> theoretical GM = -0.083 m < 0) tilted +25 deg
		//    exhibits real naval-architecture capsizing torque (positive Z toward diamond equilibrium).
		BodyCreateDesc capsize_desc = float_desc;
		capsize_desc.position = SpacePos::from_dvec3(SimdDVec3(0.0, -0.05, -3.0));
		capsize_desc.rotation = DQuat::from_axis_angle(SimdDVec3::unit_z(), boil::units::deg_to_rad(25.0));
		capsize_desc.linear_damping = 0.0f;
		capsize_desc.angular_damping = 0.0f;
		auto h_capsize = bodies.create(capsize_desc);
		REQUIRE(h_capsize.ok());

		boil::core::AlignedBuffer<FluidWrench> wrenches;
		water.couple_bodies(bodies, shapes, kDt, wrenches);

		bool checked_tilt = false;
		bool checked_capsize = false;
		bool checked_sink_force = false;
		const uint32_t slot_float = bodies.slot_of(h_float.value());
		const uint32_t slot_sink = bodies.slot_of(h_sink.value());
		const uint32_t slot_tilt = bodies.slot_of(h_tilt.value());
		const uint32_t slot_capsize = bodies.slot_of(h_capsize.value());

		for (const FluidWrench &w : wrenches) {
			if (w.body_slot == slot_tilt) {
				// Wide barge (+GM): +Z tilt creates restoring negative Z righting torque.
				CHECK(w.torque.z() < -500.0);
				checked_tilt = true;
			} else if (w.body_slot == slot_capsize) {
				// Narrow cube (-GM): +Z tilt tips further toward 45 deg diamond equilibrium.
				CHECK(w.torque.z() > 50.0);
				checked_capsize = true;
			} else if (w.body_slot == slot_sink) {
				CHECK(w.force.y() < 1500.0 * kG * 0.7);
				checked_sink_force = true;
			}
		}
		CHECK(checked_tilt);
		CHECK(checked_capsize);
		CHECK(checked_sink_force);
		// Exclusive wrench per submerged body slot (zero double-counting).
		CHECK(wrenches.size() == 4u);

		// Remove tilted bodies before settling check so waves stay calm around the floating cube.
		REQUIRE(bodies.destroy(h_tilt.value()));
		REQUIRE(bodies.destroy(h_capsize.value()));

		const AdaptiveBudget cpu_budget = compute_adaptive_budget(ThermalLevel::Critical, true, PowerMode::CpuOnly, false);
		CHECK(cpu_budget.fluid_grid_max_dim == 0u);

		for (int i = 0; i < 600; ++i) {
			apply_wrenches_and_step(water, bodies, shapes, wrenches, kDt, kG, cpu_budget);
		}

		const double float_y = bodies.positions()[bodies.slot_of(h_float.value())].to_dvec3().y();
		const double draft = 0.5 - float_y;
		const double sink_y = bodies.positions()[bodies.slot_of(h_sink.value())].to_dvec3().y();
		const double sink_vy = bodies.linear_velocities()[bodies.slot_of(h_sink.value())].y();
		std::printf("[Boil L5_Water] Archimedes | float_y=%.4f m (draft=%.4f m, target=0.5000 m) | sink_y=%.3f m (vy=%.3f m/s)\n",
			float_y, draft, sink_y, sink_vy);
		CHECK(std::fabs(draft - 0.5) < 0.03);
		CHECK(sink_y < -2.0);
		CHECK(sink_vy < -0.5);
		(void)slot_float;
	}

	TEST_CASE("BowWaveTwoWayCouplingPushesDistantUnmooredBoatBeforeContact") {
		constexpr double kG = boil::units::kGravityEarth;
		constexpr float kDt = 1.0f / 60.0f;

		WaterVolumeDesc desc{};
		desc.origin = SpacePos::origin();
		desc.cell_size = 0.4f;
		desc.dim_x = 96u;
		desc.dim_y = 16u;
		desc.dim_z = 48u;
		desc.surface_y = 0.0f;
		desc.density_kg_m3 = static_cast<float>(boil::units::kWaterDensity);
		desc.viscosity = 0.05f;
		desc.gravity = static_cast<float>(kG);
		desc.rest_depth = 3.0f;
		desc.enable_3d_gpu = false;

		WaterSolver water;
		REQUIRE(water.init(desc).ok());

		ShapeStore shapes;
		auto hull_shape = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(0.9f, 0.5f, 0.7f)));
		auto boat_shape = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(0.5f, 0.4f, 0.5f)));
		REQUIRE(hull_shape.ok());
		REQUIRE(boat_shape.ok());

		BodyStore bodies;
		// Heavy kinematic hull moving along +X from x = -5.0 toward x = -1.5 (stays well away from boat!).
		BodyCreateDesc hull_desc{};
		hull_desc.position = SpacePos::from_dvec3(SimdDVec3(-5.0, -0.1, 0.0));
		hull_desc.linear_velocity = SimdDVec3(4.5, 0.0, 0.0);
		hull_desc.shape = hull_shape.value();
		hull_desc.motion_type = MotionType::Kinematic;
		hull_desc.mass = 2000.0f;
		auto h_hull = bodies.create(hull_desc);
		REQUIRE(h_hull.ok());

		// Unmoored lightweight floating boat initially at rest at x = +1.5 (6.5 m gap center-to-center).
		BodyCreateDesc boat_desc{};
		boat_desc.position = SpacePos::from_dvec3(SimdDVec3(1.5, 0.1, 0.0));
		boat_desc.shape = boat_shape.value();
		boat_desc.motion_type = MotionType::Dynamic;
		boat_desc.mass = 200.0f;
		boat_desc.inertia_diag = SimdVec3::splat(25.0f);
		boat_desc.linear_damping = 0.05f;
		boat_desc.angular_damping = 0.2f;
		auto h_boat = bodies.create(boat_desc);
		REQUIRE(h_boat.ok());

		const AdaptiveBudget budget = compute_adaptive_budget(ThermalLevel::Nominal, false, PowerMode::CpuOnly, false);
		boil::core::AlignedBuffer<FluidWrench> wrenches;

		double min_gap = 100.0;
		double max_boat_vx = 0.0;
		double max_boat_dx = 0.0;
		double max_wave_at_boat = 0.0;
		const double x0_boat = 1.5;

		for (int i = 0; i < 150; ++i) {
			const uint32_t s_hull = bodies.slot_of(h_hull.value());
			const double hx = bodies.positions()[s_hull].to_dvec3().x();
			if (hx >= -3.0) {
				// Halt the driving hull while keeping > 3.0 m center-to-center gap from the boat!
				bodies.linear_velocities()[s_hull] = SimdDVec3::zero();
			}

			apply_wrenches_and_step(water, bodies, shapes, wrenches, kDt, kG, budget);

			const uint32_t s_boat = bodies.slot_of(h_boat.value());
			const double bx = bodies.positions()[s_boat].to_dvec3().x();
			const double bvx = bodies.linear_velocities()[s_boat].x();
			min_gap = std::min(min_gap, bx - bodies.positions()[s_hull].to_dvec3().x());
			max_boat_vx = std::max(max_boat_vx, bvx);
			max_boat_dx = std::max(max_boat_dx, bx - x0_boat);
			const WaterSample ws = water.sample_water(SpacePos::from_dvec3(SimdDVec3(bx, 0.0, 0.0)));
			max_wave_at_boat = std::max(max_wave_at_boat, static_cast<double>(std::fabs(ws.surface_y)));
		}

		std::printf("[Boil L5_Water] BowWave | min_gap=%.2f m | max_wave=%.4f m | boat_vx_peak=%.4f m/s | boat_dx=%.4f m\n",
			min_gap, max_wave_at_boat, max_boat_vx, max_boat_dx);
		CHECK(min_gap > 3.0);
		CHECK(max_wave_at_boat > 0.02);
		CHECK(max_boat_vx > 0.02);
		CHECK(max_boat_dx > 0.02);
	}

	TEST_CASE("MultiBodySplashConservesVolumeNoWallPileupAndDecays") {
		constexpr double kG = boil::units::kGravityEarth;
		constexpr float kDt = 1.0f / 120.0f;

		// Exact Divers Stress ocean geometry & WaterDesc defaults (4 m cells, rest_depth=8 m, viscosity=0.01).
		WaterVolumeDesc desc{};
		desc.origin = SpacePos::from_dvec3(SimdDVec3(88.0, 0.0, 0.0));
		desc.cell_size = 4.0f;
		desc.dim_x = 28u;
		desc.dim_y = 8u;
		desc.dim_z = 16u;
		desc.surface_y = 0.0f;
		desc.rest_depth = 8.0f;
		desc.density_kg_m3 = 1025.0f;
		desc.viscosity = 0.01f;
		desc.gravity = static_cast<float>(kG);
		desc.enable_3d_gpu = false;

		WaterSolver water;
		REQUIRE(water.init(desc).ok());

		ShapeStore shapes;
		auto float_sh = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(0.68f, 0.28f, 0.56f)));
		auto sink_sh = shapes.add_primitive(ConvexPrimitive::make_sphere(0.34f));
		REQUIRE(float_sh.ok());
		REQUIRE(sink_sh.ok());

		BodyStore bodies;
		for (int i = 0; i < 60; ++i) {
			const bool is_float = (i % 2) == 0;
			BodyCreateDesc bd{};
			const double px = 48.0 + static_cast<double>(i % 15) * 5.2;
			const double pz = -18.0 + static_cast<double>(i / 15) * 12.0;
			bd.position = SpacePos::from_dvec3(SimdDVec3(px, 0.8 + 0.1 * (i % 5), pz));
			bd.linear_velocity = SimdDVec3(10.0, -12.0, (i % 3 - 1) * 3.0);
			bd.shape = is_float ? float_sh.value() : sink_sh.value();
			bd.motion_type = MotionType::Dynamic;
			bd.mass = is_float ? 260.0f : 380.0f;
			bd.inertia_diag = SimdVec3::splat(is_float ? 80.0f : 20.0f);
			bd.linear_damping = 0.35f;
			bd.angular_damping = 0.40f;
			REQUIRE(bodies.create(bd).ok());
		}

		const AdaptiveBudget budget = compute_adaptive_budget(ThermalLevel::Nominal, false, PowerMode::CpuOnly, false);
		boil::core::AlignedBuffer<FluidWrench> wrenches;
		double peak_abs_eta = 0.0;
		double peak_right_edge = 0.0;
		double max_abs_mean_eta = 0.0;

		for (int step = 0; step < 360; ++step) {
			apply_wrenches_and_step(water, bodies, shapes, wrenches, kDt, kG, budget);
			if ((step % 12) == 11) {
				double sum_eta = 0.0;
				uint32_t samples = 0u;
				for (uint32_t iz = 0u; iz < 16u; ++iz) {
					const double wz = -30.0 + static_cast<double>(iz) * 4.0;
					for (uint32_t ix = 0u; ix < 28u; ++ix) {
						const double wx = 34.0 + static_cast<double>(ix) * 4.0;
						const float eta = water.sample_water(SpacePos::from_dvec3(SimdDVec3(wx, -0.5, wz))).surface_y;
						REQUIRE(std::isfinite(eta));
						sum_eta += static_cast<double>(eta);
						++samples;
						peak_abs_eta = std::max(peak_abs_eta, static_cast<double>(std::fabs(eta)));
						if (ix >= 25u) peak_right_edge = std::max(peak_right_edge, static_cast<double>(std::fabs(eta)));
					}
				}
				max_abs_mean_eta = std::max(max_abs_mean_eta, std::fabs(sum_eta / static_cast<double>(samples)));
			}
		}

		// After bodies settle/leave, ocean surface waves must decay smoothly rather than staying pinned at walls.
		for (int step = 0; step < 600; ++step) {
			REQUIRE(water.step(kDt, budget).ok());
		}
		double post_decay_peak = 0.0;
		for (uint32_t iz = 0u; iz < 16u; ++iz) {
			const double wz = -30.0 + static_cast<double>(iz) * 4.0;
			for (uint32_t ix = 0u; ix < 28u; ++ix) {
				const double wx = 34.0 + static_cast<double>(ix) * 4.0;
				const float eta = water.sample_water(SpacePos::from_dvec3(SimdDVec3(wx, -0.5, wz))).surface_y;
				post_decay_peak = std::max(post_decay_peak, static_cast<double>(std::fabs(eta)));
			}
		}

		std::printf("[Boil L5_Water] MultiSplash | peak_eta=%.3f m | right_edge=%.3f m | max_|mean_eta|=%.4f m | post_decay=%.4f m\n",
			peak_abs_eta, peak_right_edge, max_abs_mean_eta, post_decay_peak);
		CHECK(peak_abs_eta > 0.01);
		CHECK(peak_abs_eta < 3.0);
		CHECK(peak_right_edge < 2.0);
		CHECK(max_abs_mean_eta < 0.002);
		CHECK(post_decay_peak < 0.20);
	}

	TEST_CASE("ThermalGovernorZeroDimSkipsGpuDispatches") {
		WaterVolumeDesc desc{};
		desc.cell_size = 0.5f;
		desc.dim_x = 64u;
		desc.dim_y = 64u;
		desc.dim_z = 64u;
		desc.enable_3d_gpu = true;

		WaterSolver water;
		REQUIRE(water.init(desc).ok());
		REQUIRE(water.gpu_ready());

		AdaptiveBudget critical_budget = compute_adaptive_budget(ThermalLevel::Critical, true, PowerMode::Balanced, true);
		CHECK(critical_budget.fluid_grid_max_dim == 0u);

		REQUIRE(water.step(1.0f / 60.0f, critical_budget).ok());
		CHECK(water.last_stats().used_3d_gpu == false);
		CHECK(water.last_stats().gpu_dispatches == 0u);
		CHECK(water.last_stats().gpu_ms == 0.0);

		AdaptiveBudget serious_budget = compute_adaptive_budget(ThermalLevel::Serious, false, PowerMode::Balanced, true);
		CHECK(serious_budget.fluid_grid_max_dim == 32u);
		REQUIRE(water.step_3d_gpu(1.0f / 60.0f, serious_budget).ok());
		CHECK(water.last_stats().used_3d_gpu == true);
		CHECK(water.last_stats().active_3d_dim_x == 32u);
		CHECK(water.last_stats().active_3d_dim_y == 32u);
		CHECK(water.last_stats().active_3d_dim_z == 32u);
		CHECK(water.last_stats().gpu_dispatches == 11u); // advect + div + 8 jacobi + project
	}

	TEST_CASE("LiveMetal4Fp16Water3D_64CubedAnd128x64x128") {
		auto run_grid = [](uint32_t dx, uint32_t dy, uint32_t dz, const char *label) {
			WaterVolumeDesc desc{};
			desc.cell_size = 0.25f;
			desc.dim_x = dx;
			desc.dim_y = dy;
			desc.dim_z = dz;
			desc.viscosity = 0.02f;
			desc.jacobi_iterations = 8u;
			desc.enable_3d_gpu = true;

			WaterSolver water;
			REQUIRE(water.init(desc).ok());
			REQUIRE(water.gpu_ready());

			// Inject a strongly divergent smooth jet in the volume center.
			REQUIRE(water.inject_3d_velocity_impulse(
				dx / 2u, dy / 2u, dz / 2u, 6.0f, SimdVec3(6.0f, 3.0f, -2.0f), 1.0f).ok());

			AdaptiveBudget perf = compute_adaptive_budget(ThermalLevel::Nominal, false, PowerMode::Performance, true);
			CHECK(perf.fluid_grid_max_dim == 128u);

			// Single projection step measures pre- vs post-projection divergence directly.
			REQUIRE(water.step_3d_gpu(1.0f / 60.0f, perf).ok());
			const auto stats_first = water.last_stats();
			CHECK(stats_first.used_3d_gpu == true);
			CHECK(stats_first.active_3d_dim_x == dx);
			CHECK(stats_first.active_3d_dim_y == dy);
			CHECK(stats_first.active_3d_dim_z == dz);
			CHECK(stats_first.gpu_dispatches == 11u);

			float pre_rms = 0.0f, post_rms = 0.0f, post_max = 0.0f;
			uint32_t nonfinite = 0u;
			REQUIRE(water.measure_3d_divergence(pre_rms, post_rms, post_max, nonfinite).ok());

			// Warm-up + steady-state timing over 8 batched Metal 4 steps.
			double total_ms = 0.0;
			constexpr int kTimedSteps = 8;
			for (int i = 0; i < kTimedSteps; ++i) {
				REQUIRE(water.step_3d_gpu(1.0f / 60.0f, perf).ok());
				total_ms += water.last_stats().gpu_ms;
			}
			const double avg_ms = total_ms / static_cast<double>(kTimedSteps);

			float final_pre = 0.0f, final_post = 0.0f, final_max = 0.0f;
			uint32_t final_nonfinite = 0u;
			REQUIRE(water.measure_3d_divergence(final_pre, final_post, final_max, final_nonfinite).ok());

			const float drop_ratio = (pre_rms > 1.0e-7f) ? (post_rms / pre_rms) : 1.0f;
			std::printf(
				"[Boil L5_Water GPU] %s (%ux%ux%u=%u vox, %.2f MB FP16) | 11 passes GPU=%.4f ms/step | pre_div=%.5f -> post_div=%.5f (ratio=%.3f, max=%.4f) | NaN=%u\n",
				label,
				dx, dy, dz, dx * dy * dz,
				static_cast<double>(water.gpu_memory_bytes()) / (1024.0 * 1024.0),
				avg_ms,
				pre_rms, post_rms, drop_ratio, post_max,
				final_nonfinite);

			CHECK(nonfinite == 0u);
			CHECK(final_nonfinite == 0u);
			CHECK(pre_rms > 1.0e-4f);
			CHECK(post_rms < pre_rms * 0.55f);
			CHECK(avg_ms >= 0.0);
		};

		run_grid(64u, 64u, 64u, "64^3");
		run_grid(128u, 64u, 128u, "128x64x128");
	}
}

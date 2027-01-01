// Boil Physics Engine — Layer 5B Metal 4 Global Terrain & Volumetric SDF Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L1_substrate/metal_runtime.hpp"
#include "L1_substrate/thermal_governor.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L5_domains/terrain/terrain_metal4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace {

using boil::geom::HeightFieldGrid;
using boil::gpu::MetalRuntime;
using boil::math::SimdVec3;
using boil::math::SimdVec4;
using boil::substrate::AdaptiveBudget;
using boil::substrate::PowerMode;
using boil::substrate::ThermalLevel;
using boil::substrate::compute_adaptive_budget;
using boil::terrain::GpuCraterCmd;
using boil::terrain::MetalTerrainAccelerator;

[[nodiscard]] uint32_t lcg_next(uint32_t &state) noexcept {
	state = state * 1664525u + 1013904223u;
	return state;
}

[[nodiscard]] float lcg_unit(uint32_t &state) noexcept {
	return static_cast<float>(lcg_next(state) >> 8u) * (1.0f / 16777216.0f);
}

[[nodiscard]] std::vector<GpuCraterCmd> make_crater_batch(uint32_t count, uint32_t width, uint32_t height) {
	std::vector<GpuCraterCmd> craters;
	craters.reserve(count);
	uint32_t rng = 0xC0A7E25Bu;
	for (uint32_t i = 0u; i < count; ++i) {
		GpuCraterCmd c{};
		c.gx = 32.0f + lcg_unit(rng) * static_cast<float>(width - 64u);
		c.gz = 32.0f + lcg_unit(rng) * static_cast<float>(height - 64u);
		c.radius_cells = 6.0f + lcg_unit(rng) * 18.0f;
		c.depth = 1.0f + lcg_unit(rng) * 5.0f;
		c.rim_factor = 0.2f + lcg_unit(rng) * 0.35f;
		c.compaction = lcg_unit(rng);
		craters.push_back(c);
	}
	return craters;
}

void seed_rolling_hills(HeightFieldGrid &grid) {
	const uint32_t w = grid.width();
	const uint32_t h = grid.height();
	for (uint32_t gz = 0u; gz < h; ++gz) {
		const float fz = static_cast<float>(gz) * 0.015f;
		for (uint32_t gx = 0u; gx < w; ++gx) {
			const float fx = static_cast<float>(gx) * 0.015f;
			const float y = 10.0f + 4.0f * std::sin(fx) * std::cos(fz) + 1.5f * std::sin(fx * 2.3f + fz * 1.7f);
			grid.set_height(gx, gz, y);
		}
	}
	(void)grid.commit_dirty_tiles();
}

[[nodiscard]] std::string resolve_boil_metallib_path() {
#ifdef BOIL_TEST_METALLIB_PATH
	if (::access(BOIL_TEST_METALLIB_PATH, R_OK) == 0) {
		return BOIL_TEST_METALLIB_PATH;
	}
#endif
#ifdef BOIL_METALLIB_PATH
	if (::access(BOIL_METALLIB_PATH, R_OK) == 0) {
		return BOIL_METALLIB_PATH;
	}
#endif
#if defined(__APPLE__)
	uint32_t exe_size = 0u;
	(void)_NSGetExecutablePath(nullptr, &exe_size);
	if (exe_size > 0u) {
		std::string exe_path(exe_size, '\0');
		if (_NSGetExecutablePath(exe_path.data(), &exe_size) == 0) {
			exe_path.resize(std::strlen(exe_path.c_str()));
			const std::size_t slash = exe_path.find_last_of('/');
			if (slash != std::string::npos) {
				const std::string beside_exe = exe_path.substr(0u, slash + 1u) + "boil.metallib";
				if (::access(beside_exe.c_str(), R_OK) == 0) {
					return beside_exe;
				}
			}
		}
	}
#endif
	for (const char *cand : {"./boil.metallib", ".build/release/boil.metallib"}) {
		if (::access(cand, R_OK) == 0) {
			return cand;
		}
	}
	return {};
}

[[nodiscard]] MetalRuntime *create_terrain_metal_runtime() {
	auto rt_res = MetalRuntime::create();
	REQUIRE(rt_res.ok());
	MetalRuntime *rt = rt_res.value();
	REQUIRE(rt != nullptr);
	const std::string metallib_path = resolve_boil_metallib_path();
	REQUIRE_MESSAGE(!metallib_path.empty(), "Could not locate boil.metallib");
	REQUIRE_MESSAGE(rt->load_library_from_file(metallib_path.c_str()).ok(), rt->last_error());
	return rt;
}

} // namespace

TEST_SUITE("L5_TerrainMetal4") {
	TEST_CASE("Shockwave100CratersAndThermalErosion_1024x1024_LiveMetal4") {
		constexpr uint32_t kDim = 1024u;
		constexpr uint32_t kCraters = 100u;
		constexpr uint32_t kErosionIters = 6u;
		constexpr float kTalusSlope = 0.35f;

		auto gpu_grid_res = HeightFieldGrid::create(kDim, kDim, SimdVec3::zero(), SimdVec3(1.0f, 1.0f, 1.0f), 0.0f);
		auto cpu_grid_res = HeightFieldGrid::create(kDim, kDim, SimdVec3::zero(), SimdVec3(1.0f, 1.0f, 1.0f), 0.0f);
		REQUIRE(gpu_grid_res.ok());
		REQUIRE(cpu_grid_res.ok());
		HeightFieldGrid gpu_grid = std::move(gpu_grid_res.value());
		HeightFieldGrid cpu_grid = std::move(cpu_grid_res.value());

		seed_rolling_hills(gpu_grid);
		seed_rolling_hills(cpu_grid);
		const uint64_t rev_before = gpu_grid.revision();
		const auto craters = make_crater_batch(kCraters, kDim, kDim);

		MetalRuntime *rt = create_terrain_metal_runtime();

		const AdaptiveBudget perf_budget = compute_adaptive_budget(ThermalLevel::Nominal, false, PowerMode::Performance);
		double gpu_ms = 0.0;
		const auto gpu_res = MetalTerrainAccelerator::apply_shockwave_batch(
			gpu_grid, craters, kErosionIters, kTalusSlope, rt, &perf_budget, &gpu_ms);
		REQUIRE_MESSAGE(gpu_res.ok(), rt->last_error());
		const uint32_t gpu_dirty_tiles = gpu_res.value();

		double cpu_ms = 0.0;
		const auto cpu_res = MetalTerrainAccelerator::apply_shockwave_batch(
			cpu_grid, craters, kErosionIters, kTalusSlope, nullptr, &perf_budget, &cpu_ms);
		REQUIRE(cpu_res.ok());
		const uint32_t cpu_dirty_tiles = cpu_res.value();

		CHECK(gpu_dirty_tiles > 0u);
		CHECK(gpu_dirty_tiles == cpu_dirty_tiles);
		CHECK(gpu_grid.revision() == rev_before + 1u);
		CHECK(gpu_grid.dirty_tile_count() == 0u);

		double max_abs_err = 0.0;
		uint32_t non_finite_count = 0u;
		float min_h = 1.0e30f;
		float max_h = -1.0e30f;
		for (uint32_t gz = 0u; gz < kDim; ++gz) {
			for (uint32_t gx = 0u; gx < kDim; ++gx) {
				const float hg = gpu_grid.height_at(gx, gz);
				const float hc = cpu_grid.height_at(gx, gz);
				if (!std::isfinite(hg) || !std::isfinite(hc)) {
					++non_finite_count;
					continue;
				}
				min_h = std::min(min_h, hg);
				max_h = std::max(max_h, hg);
				max_abs_err = std::max(max_abs_err, std::fabs(static_cast<double>(hg) - static_cast<double>(hc)));
			}
		}

		// Verify refitted global bounds match actual min/max heights.
		CHECK(std::fabs(gpu_grid.bounds().min.y() - min_h) < 1.0e-4f);
		CHECK(std::fabs(gpu_grid.bounds().max.y() - max_h) < 1.0e-4f);
		CHECK(non_finite_count == 0u);
		CHECK(max_abs_err < 1.0e-4);
		CHECK(gpu_ms > 0.0);

		std::printf(
			"[Boil L5_TerrainMetal4] GPU='%s' | backend=%s | 1024x1024 (%u craters, %u erosion iters) | "
			"gpu=%.4f ms | cpu=%.2f ms | dirty_tiles=%u | max_err=%.3e m | h=[%.2f, %.2f]\n",
			rt->device_info().name,
			rt->using_metal4_path() ? "Metal4" : "Metal3.2",
			kCraters,
			kErosionIters,
			gpu_ms,
			cpu_ms,
			gpu_dirty_tiles,
			max_abs_err,
			min_h,
			max_h);

		MetalRuntime::destroy(rt);
	}

	TEST_CASE("ThermalErosion_ExactMassConservation") {
		constexpr uint32_t kDim = 128u;
		constexpr uint32_t kErosionIters = 12u;
		constexpr float kTalusSlope = 0.25f;

		auto grid_res = HeightFieldGrid::create(kDim, kDim, SimdVec3::zero(), SimdVec3(1.0f, 1.0f, 1.0f), 5.0f);
		REQUIRE(grid_res.ok());
		HeightFieldGrid grid = std::move(grid_res.value());

		// Steep central mesa cone that strongly exceeds talus slope.
		double mass_before = 0.0;
		for (uint32_t gz = 0u; gz < kDim; ++gz) {
			for (uint32_t gx = 0u; gx < kDim; ++gx) {
				const float dx = static_cast<float>(gx) - 64.0f;
				const float dz = static_cast<float>(gz) - 64.0f;
				const float dist = std::sqrt(dx * dx + dz * dz);
				const float h = 5.0f + std::max(0.0f, 30.0f - dist * 1.4f);
				grid.set_height(gx, gz, h);
				mass_before += static_cast<double>(h);
			}
		}
		(void)grid.commit_dirty_tiles();
		const float peak_before = grid.height_at(64u, 64u);

		MetalRuntime *rt = create_terrain_metal_runtime();

		const auto res = MetalTerrainAccelerator::apply_shockwave_batch(
			grid, {}, kErosionIters, kTalusSlope, rt, nullptr, nullptr);
		REQUIRE_MESSAGE(res.ok(), rt->last_error());
		CHECK(res.value() > 0u);

		double mass_after = 0.0;
		for (uint32_t gz = 0u; gz < kDim; ++gz) {
			for (uint32_t gx = 0u; gx < kDim; ++gx) {
				mass_after += static_cast<double>(grid.height_at(gx, gz));
			}
		}
		const float peak_after = grid.height_at(64u, 64u);
		CHECK(peak_after < peak_before - 1.0f);
		CHECK(std::fabs(mass_after - mass_before) < 1.0e-2);

		MetalRuntime::destroy(rt);
	}

	TEST_CASE("ThermalGovernorFallback_CpuOnlyMatchesGpu") {
		constexpr uint32_t kDim = 256u;
		constexpr uint32_t kCraters = 24u;
		constexpr uint32_t kErosionIters = 10u;
		constexpr float kTalusSlope = 0.4f;

		auto g_res = HeightFieldGrid::create(kDim, kDim, SimdVec3::zero(), SimdVec3(1.0f, 1.0f, 1.0f), 8.0f);
		auto c_res = HeightFieldGrid::create(kDim, kDim, SimdVec3::zero(), SimdVec3(1.0f, 1.0f, 1.0f), 8.0f);
		REQUIRE(g_res.ok());
		REQUIRE(c_res.ok());
		HeightFieldGrid gpu_grid = std::move(g_res.value());
		HeightFieldGrid cpu_grid = std::move(c_res.value());
		const auto craters = make_crater_batch(kCraters, kDim, kDim);

		MetalRuntime *rt = create_terrain_metal_runtime();

		// BatterySaver serious thermal budget caps erosion iterations and disables offload when requested.
		AdaptiveBudget cpu_only = compute_adaptive_budget(ThermalLevel::Critical, true, PowerMode::CpuOnly);
		REQUIRE(!cpu_only.allow_gpu_offload);
		CHECK(MetalTerrainAccelerator::effective_erosion_iters(kErosionIters, &cpu_only) == 1u);

		AdaptiveBudget capped_gpu = cpu_only;
		capped_gpu.allow_gpu_offload = true;

		const auto r_cpu = MetalTerrainAccelerator::apply_shockwave_batch(
			cpu_grid, craters, kErosionIters, kTalusSlope, rt, &cpu_only, nullptr);
		const auto r_gpu = MetalTerrainAccelerator::apply_shockwave_batch(
			gpu_grid, craters, kErosionIters, kTalusSlope, rt, &capped_gpu, nullptr);
		REQUIRE(r_cpu.ok());
		REQUIRE(r_gpu.ok());
		CHECK(r_cpu.value() == r_gpu.value());
		CHECK(r_cpu.value() > 0u);

		double max_err = 0.0;
		for (uint32_t gz = 0u; gz < kDim; ++gz) {
			for (uint32_t gx = 0u; gx < kDim; ++gx) {
				max_err = std::max(
					max_err,
					std::fabs(static_cast<double>(gpu_grid.height_at(gx, gz)) -
					          static_cast<double>(cpu_grid.height_at(gx, gz))));
			}
		}
		CHECK(max_err < 1.0e-4);

		MetalRuntime::destroy(rt);
	}

	TEST_CASE("VolumetricSdf64Cubed_Carve32BlastSpheres_LiveMetal4") {
		constexpr uint32_t kDim = 64u;
		constexpr uint32_t kVoxels = kDim * kDim * kDim;
		constexpr uint32_t kSpheres = 32u;
		constexpr float kVoxelSize = 0.5f;
		const SimdVec3 origin(-16.0f, -16.0f, -16.0f);

		// Solid rock half-space below y = 6.0m (negative inside solid, positive air above).
		std::vector<float> gpu_sdf(kVoxels);
		for (uint32_t vz = 0u; vz < kDim; ++vz) {
			for (uint32_t vy = 0u; vy < kDim; ++vy) {
				const float py = origin.y() + (static_cast<float>(vy) + 0.5f) * kVoxelSize;
				const float d_init = py - 6.0f;
				const size_t base = (static_cast<size_t>(vz) * kDim + vy) * kDim;
				for (uint32_t vx = 0u; vx < kDim; ++vx) {
					gpu_sdf[base + vx] = d_init;
				}
			}
		}
		std::vector<float> cpu_sdf = gpu_sdf;

		std::vector<SimdVec4> spheres;
		spheres.reserve(kSpheres);
		uint32_t rng = 0x5DFB1A57u;
		for (uint32_t i = 0u; i < kSpheres; ++i) {
			const float x = -12.0f + lcg_unit(rng) * 24.0f;
			const float y = -10.0f + lcg_unit(rng) * 16.0f;
			const float z = -12.0f + lcg_unit(rng) * 24.0f;
			const float r = 1.5f + lcg_unit(rng) * 4.5f;
			spheres.emplace_back(x, y, z, r);
		}

		MetalRuntime *rt = create_terrain_metal_runtime();

		double gpu_ms = 0.0;
		const auto gpu_res = MetalTerrainAccelerator::carve_sdf_spheres_gpu(
			gpu_sdf, kDim, kDim, kDim, kVoxelSize, origin, spheres, rt, &gpu_ms);
		REQUIRE_MESSAGE(gpu_res.ok(), rt->last_error());

		double cpu_ms = 0.0;
		const auto cpu_res = MetalTerrainAccelerator::carve_sdf_spheres_gpu(
			cpu_sdf, kDim, kDim, kDim, kVoxelSize, origin, spheres, nullptr, &cpu_ms);
		REQUIRE(cpu_res.ok());

		double max_err = 0.0;
		uint32_t carved_voxels = 0u;
		for (uint32_t i = 0u; i < kVoxels; ++i) {
			REQUIRE(std::isfinite(gpu_sdf[i]));
			REQUIRE(std::isfinite(cpu_sdf[i]));
			max_err = std::max(
				max_err,
				std::fabs(static_cast<double>(gpu_sdf[i]) - static_cast<double>(cpu_sdf[i])));
			const uint32_t vy = (i / kDim) % kDim;
			const float d_init = (origin.y() + (static_cast<float>(vy) + 0.5f) * kVoxelSize) - 6.0f;
			if (gpu_sdf[i] > d_init + 1.0e-4f) {
				++carved_voxels;
			}
		}

		CHECK(carved_voxels > 0u);
		CHECK(max_err < 1.0e-5);
		CHECK(gpu_ms > 0.0);

		std::printf(
			"[Boil L5_TerrainMetal4] SDF 64^3 (%u voxels, %u blast spheres) | gpu=%.4f ms | cpu=%.2f ms | "
			"carved=%u | max_err=%.3e m\n",
			kVoxels,
			kSpheres,
			gpu_ms,
			cpu_ms,
			carved_voxels,
			max_err);

		MetalRuntime::destroy(rt);
	}
}

// Boil Physics Engine — Layer 5B Metal 4 Global Terrain & Volumetric SDF Accelerator
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>
#include <boil/result.hpp>

#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L1_substrate/metal_runtime.hpp"
#include "L1_substrate/thermal_governor.hpp"
#include "L2_geometry/heightfield_tile.hpp"

#include <cstdint>
#include <span>

namespace boil::terrain {

/// GPU-ready crater impact descriptor (32-byte aligned, matches shaders/boil_terrain_metal4.metal).
struct alignas(16) GpuCraterCmd {
	float gx = 0.0f;
	float gz = 0.0f;
	float radius_cells = 0.0f;
	float depth = 0.0f;
	float rim_factor = 0.25f;
	float compaction = 0.0f;
	float _pad0 = 0.0f;
	float _pad1 = 0.0f;
};
static_assert(sizeof(GpuCraterCmd) == 32u && alignof(GpuCraterCmd) == 16u);

/// Native Metal 4 GPU accelerator for global heightfield crater batches, mass-conserving
/// thermal/talus erosion, and batched volumetric SDF sphere CSG carving.
/// Automatically caps erosion iterations under thermal/battery pressure, caches compiled
/// pipelines and persistent shared UMA buffers per MetalRuntime, and falls back cleanly to an
/// identical CPU reference path when `metal == nullptr` or `!budget->allow_gpu_offload`.
class BOIL_EXPORT MetalTerrainAccelerator {
public:
	static constexpr uint32_t kTerrainGroupDim = 16u;
	static constexpr uint32_t kSdfBrickDim = 8u;
	static constexpr float kDefaultErosionRate = 0.0625f;

	/// Computes the thermally throttled erosion iteration budget from an optional AdaptiveBudget.
	[[nodiscard]] static uint32_t effective_erosion_iters(
		uint32_t requested_iters,
		const substrate::AdaptiveBudget *budget) noexcept;

	/// Applies a batch of simultaneous impact craters and `erosion_iters` thermal erosion passes
	/// across `grid`, updates only dirty samples/tiles, refits dirty 64x64 tiles (in parallel when
	/// `scheduler != nullptr`), and bumps `grid.revision()` atomically. Returns refitted tile count.
	[[nodiscard]] static Result<uint32_t> apply_shockwave_batch(
		geom::HeightFieldGrid &grid,
		std::span<const GpuCraterCmd> craters,
		uint32_t erosion_iters,
		float talus_slope,
		gpu::MetalRuntime *metal,
		const substrate::AdaptiveBudget *budget,
		double *out_gpu_ms = nullptr,
		substrate::JobScheduler *scheduler = nullptr) noexcept;

	/// Subtracts a batch of blast spheres (xyz = world center, w = radius) from a dense
	/// row-major `[vz * dim_y * dim_x + vy * dim_x + vx]` signed distance field using
	/// 8x8x8 SDF brick threadgroups. Uses cached zero-copy UMA shared buffers when `metal != nullptr`.
	[[nodiscard]] static Result<void> carve_sdf_spheres_gpu(
		std::span<float> dense_sdf_voxels,
		uint32_t dim_x,
		uint32_t dim_y,
		uint32_t dim_z,
		float voxel_size,
		math::SimdVec3 origin,
		std::span<const math::SimdVec4> spheres_xyzr,
		gpu::MetalRuntime *metal,
		double *out_gpu_ms = nullptr) noexcept;
};

} // namespace boil::terrain

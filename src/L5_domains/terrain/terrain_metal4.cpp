// Boil Physics Engine — Layer 5B Metal 4 Global Terrain & Volumetric SDF Accelerator
// SPDX-License-Identifier: MIT

#include "L5_domains/terrain/terrain_metal4.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace boil::terrain {

namespace {

struct alignas(16) BoilTerrainParams {
	uint32_t width = 0u, height = 0u, crater_count = 0u, _pad0 = 0u;
	float talus_slope = 0.7f, erosion_rate = MetalTerrainAccelerator::kDefaultErosionRate;
	float cell_x = 1.0f, cell_y = 1.0f, cell_z = 1.0f, _pad1 = 0.0f, _pad2 = 0.0f, _pad3 = 0.0f;
};
static_assert(sizeof(BoilTerrainParams) == 48u && alignof(BoilTerrainParams) == 16u);

struct alignas(16) BoilSdfCarveParams {
	uint32_t dim_x = 0u, dim_y = 0u, dim_z = 0u, sphere_count = 0u;
	float origin_x = 0.0f, origin_y = 0.0f, origin_z = 0.0f, voxel_size = 1.0f;
};
static_assert(sizeof(BoilSdfCarveParams) == 32u && alignof(BoilSdfCarveParams) == 16u);

struct alignas(16) GpuFloat4 { float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f; };
static_assert(sizeof(GpuFloat4) == 16u && alignof(GpuFloat4) == 16u);

[[nodiscard]] constexpr uint32_t round_up(uint32_t value, uint32_t align) noexcept {
	return ((value + align - 1u) / align) * align;
}

[[nodiscard]] bool read_file_text(const char *path, std::string &out_text) noexcept {
	std::ifstream file(path);
	if (!file.is_open()) { return false; }
	std::ostringstream ss;
	ss << file.rdbuf();
	out_text = ss.str();
	return !out_text.empty();
}

[[nodiscard]] bool load_terrain_shader_source(std::string &out_src) noexcept {
	const char *candidates[] = {
		"shaders/boil_terrain_metal4.metal",
		"../shaders/boil_terrain_metal4.metal",
		"../../shaders/boil_terrain_metal4.metal",
	};
	for (const char *path : candidates) {
		if (read_file_text(path, out_src)) { return true; }
	}
	return false;
}

[[nodiscard]] Result<gpu::PipelineHandle> acquire_pipeline(
	gpu::MetalRuntime *metal, const char *kernel_name, bool &io_tried_load_source) noexcept
{
	if (const auto existing = metal->create_pipeline(kernel_name); existing) { return existing; }
	if (!io_tried_load_source) {
		io_tried_load_source = true;
		std::string src;
		if (!load_terrain_shader_source(src)) { return ErrorCode::NotFound; }
		if (const auto loaded = metal->load_library_from_source(src.c_str()); !loaded) { return loaded.error(); }
	}
	return metal->create_pipeline(kernel_name);
}

void run_shockwave_cpu(
	const float *heights_in,
	float *heights_out,
	std::span<const GpuCraterCmd> craters,
	const BoilTerrainParams &params) noexcept
{
	for (uint32_t gz = 0u; gz < params.height; ++gz) {
		const float fz = static_cast<float>(gz);
		const size_t row = static_cast<size_t>(gz) * params.width;
		for (uint32_t gx = 0u; gx < params.width; ++gx) {
			const size_t idx = row + gx;
			const float h0 = heights_in[idx];
			if (!std::isfinite(h0)) {
				heights_out[idx] = h0;
				continue;
			}
			const float fx = static_cast<float>(gx);
			float delta = 0.0f;
			for (const GpuCraterCmd &c : craters) {
				const float r = std::max(c.radius_cells, 1.0e-4f);
				const float dx = fx - c.gx;
				const float dz = fz - c.gz;
				const float dist2 = dx * dx + dz * dz;
				const float outer_r = 1.5f * r;
				if (dist2 >= outer_r * outer_r) {
					continue;
				}
				const float u = std::sqrt(dist2) / r;
				if (u < 1.0f) {
					const float comp = std::clamp(c.compaction, 0.0f, 1.0f);
					const float bowl = 1.0f - u * u;
					delta -= c.depth * bowl * (1.0f + 0.25f * comp);
				}
				const float rim_t = (u - 1.0f) * 2.0f;
				if (std::fabs(rim_t) < 1.0f) {
					const float w = 1.0f - rim_t * rim_t;
					delta += c.depth * std::max(c.rim_factor, 0.0f) * w * w;
				}
			}
			heights_out[idx] = h0 + delta;
		}
	}
}

void run_erosion_iter_cpu(
	const float *heights_in,
	float *heights_out,
	const BoilTerrainParams &params) noexcept
{
	const float inv_cy = 1.0f / params.cell_y;
	const float thresh_x = params.talus_slope * (params.cell_x * inv_cy);
	const float thresh_z = params.talus_slope * (params.cell_z * inv_cy);
	const float thresh_d = params.talus_slope *
		(std::sqrt(params.cell_x * params.cell_x + params.cell_z * params.cell_z) * inv_cy);
	const float rate = params.erosion_rate;

	constexpr int32_t kOx[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
	constexpr int32_t kOz[8] = {0, 0, -1, 1, -1, -1, 1, 1};
	const float th[8] = {thresh_x, thresh_x, thresh_z, thresh_z, thresh_d, thresh_d, thresh_d, thresh_d};

	const int32_t w_i = static_cast<int32_t>(params.width);
	const int32_t h_i = static_cast<int32_t>(params.height);

	for (uint32_t gz = 0u; gz < params.height; ++gz) {
		const size_t row = static_cast<size_t>(gz) * params.width;
		for (uint32_t gx = 0u; gx < params.width; ++gx) {
			const size_t idx = row + gx;
			const float h_c = heights_in[idx];
			if (!std::isfinite(h_c)) {
				heights_out[idx] = h_c;
				continue;
			}
			float delta = 0.0f;
			for (uint32_t n = 0u; n < 8u; ++n) {
				const int32_t nx = static_cast<int32_t>(gx) + kOx[n];
				const int32_t nz = static_cast<int32_t>(gz) + kOz[n];
				if (nx < 0 || nx >= w_i || nz < 0 || nz >= h_i) {
					continue;
				}
				const float h_n = heights_in[static_cast<size_t>(nz) * params.width + static_cast<size_t>(nx)];
				if (!std::isfinite(h_n)) {
					continue;
				}
				const float dh = h_c - h_n;
				const float excess = std::fabs(dh) - th[n];
				if (excess > 0.0f) {
					const float flow = rate * excess;
					delta += (dh < 0.0f) ? flow : -flow;
				}
			}
			heights_out[idx] = h_c + delta;
		}
	}
}

void run_sdf_carve_cpu(
	std::span<float> voxels,
	const BoilSdfCarveParams &params,
	std::span<const GpuFloat4> spheres) noexcept
{
	for (uint32_t vz = 0u; vz < params.dim_z; ++vz) {
		const float pz = params.origin_z + (static_cast<float>(vz) + 0.5f) * params.voxel_size;
		const size_t slice = static_cast<size_t>(vz) * params.dim_y * params.dim_x;
		for (uint32_t vy = 0u; vy < params.dim_y; ++vy) {
			const float py = params.origin_y + (static_cast<float>(vy) + 0.5f) * params.voxel_size;
			const size_t row = slice + static_cast<size_t>(vy) * params.dim_x;
			for (uint32_t vx = 0u; vx < params.dim_x; ++vx) {
				const float px = params.origin_x + (static_cast<float>(vx) + 0.5f) * params.voxel_size;
				float d = voxels[row + vx];
				for (const GpuFloat4 &s : spheres) {
					if (s.w > 0.0f) {
						const float dx = px - s.x;
						const float dy = py - s.y;
						const float dz = pz - s.z;
						const float d_tool = std::sqrt(dx * dx + dy * dy + dz * dz) - s.w;
						d = std::max(d, -d_tool);
					}
				}
				voxels[row + vx] = d;
			}
		}
	}
}

uint32_t apply_results_and_commit(
	geom::HeightFieldGrid &grid,
	const float *orig_heights,
	const float *final_heights,
	uint32_t width,
	uint32_t height) noexcept
{
	for (uint32_t gz = 0u; gz < height; ++gz) {
		const size_t row = static_cast<size_t>(gz) * width;
		for (uint32_t gx = 0u; gx < width; ++gx) {
			const size_t idx = row + gx;
			const float next = final_heights[idx];
			if (std::bit_cast<uint32_t>(next) != std::bit_cast<uint32_t>(orig_heights[idx])) {
				grid.set_height(gx, gz, next);
			}
		}
	}
	return static_cast<uint32_t>(grid.commit_dirty_tiles());
}

[[nodiscard]] bool validate_craters(std::span<const GpuCraterCmd> craters) noexcept {
	for (const GpuCraterCmd &c : craters) {
		if (!std::isfinite(c.gx) || !std::isfinite(c.gz) || !std::isfinite(c.radius_cells) ||
		    !std::isfinite(c.depth) || !std::isfinite(c.rim_factor) || !std::isfinite(c.compaction) ||
		    c.radius_cells < 0.0f) {
			return false;
		}
	}
	return true;
}

} // namespace

uint32_t MetalTerrainAccelerator::effective_erosion_iters(
	uint32_t requested_iters, const substrate::AdaptiveBudget *budget) noexcept
{
	if (budget == nullptr) { return requested_iters; }
	if (budget->thermal_level == substrate::ThermalLevel::Critical) { return std::min(requested_iters, 1u); }
	if (budget->thermal_level == substrate::ThermalLevel::Serious ||
	    budget->low_power_mode || budget->power_mode == substrate::PowerMode::BatterySaver) {
		return std::min(requested_iters, 4u);
	}
	if (budget->thermal_level == substrate::ThermalLevel::Fair) { return std::min(requested_iters, 8u); }
	return requested_iters;
}

Result<uint32_t> MetalTerrainAccelerator::apply_shockwave_batch(
	geom::HeightFieldGrid &grid, std::span<const GpuCraterCmd> craters, uint32_t erosion_iters,
	float talus_slope, gpu::MetalRuntime *metal, const substrate::AdaptiveBudget *budget,
	double *out_gpu_ms) noexcept
{
	if (out_gpu_ms != nullptr) { *out_gpu_ms = 0.0; }
	if (!grid.is_initialized()) { return ErrorCode::InvalidState; }
	if (!std::isfinite(talus_slope) || talus_slope < 0.0f || !validate_craters(craters)) {
		return ErrorCode::InvalidArgument;
	}
	const uint32_t eff_iters = effective_erosion_iters(erosion_iters, budget);
	if (craters.empty() && eff_iters == 0u) { return 0u; }

	const uint32_t width = grid.width(), height = grid.height();
	const uint64_t sample_count = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
	const uint64_t field_bytes = sample_count * sizeof(float);
	const math::SimdVec3 scale = grid.cell_scale();
	const BoilTerrainParams params{
		width, height, static_cast<uint32_t>(craters.size()), 0u,
		talus_slope, kDefaultErosionRate, scale.x(), scale.y(), scale.z(), 0.0f, 0.0f, 0.0f,
	};

	std::vector<float> orig_heights(static_cast<size_t>(sample_count));
	for (uint32_t gz = 0u; gz < height; ++gz) {
		const size_t row = static_cast<size_t>(gz) * width;
		for (uint32_t gx = 0u; gx < width; ++gx) {
			orig_heights[row + gx] = grid.height_at(gx, gz);
		}
	}

	const bool use_gpu = (metal != nullptr) && (budget == nullptr || budget->allow_gpu_offload);
	if (!use_gpu) {
		const auto t0 = std::chrono::steady_clock::now();
		std::vector<float> buf_a = orig_heights;
		std::vector<float> buf_b(static_cast<size_t>(sample_count));
		const float *curr = buf_a.data();
		float *next = buf_b.data();
		if (!craters.empty()) {
			run_shockwave_cpu(curr, next, craters, params);
			std::swap(buf_a, buf_b);
			curr = buf_a.data();
			next = buf_b.data();
		}
		for (uint32_t it = 0u; it < eff_iters; ++it) {
			run_erosion_iter_cpu(curr, next, params);
			std::swap(buf_a, buf_b);
			curr = buf_a.data();
			next = buf_b.data();
		}
		if (out_gpu_ms != nullptr) {
			*out_gpu_ms = std::chrono::duration<double, std::milli>(
				std::chrono::steady_clock::now() - t0).count();
		}
		return apply_results_and_commit(grid, orig_heights.data(), curr, width, height);
	}

	if (metal->device_info().max_threads_per_threadgroup < kTerrainGroupDim * kTerrainGroupDim) {
		return ErrorCode::UnsupportedOperation;
	}

	bool tried_source = false;
	gpu::PipelineHandle pso_shock{};
	gpu::PipelineHandle pso_erode{};
	if (!craters.empty()) {
		const auto r = acquire_pipeline(metal, "boil_terrain_shockwave_batch", tried_source);
		if (!r) { return r.error(); }
		pso_shock = r.value();
	}
	if (eff_iters > 0u) {
		const auto r = acquire_pipeline(metal, "boil_terrain_thermal_erosion", tried_source);
		if (!r) { return r.error(); }
		pso_erode = r.value();
	}

	const auto buf_a_res = metal->create_shared_buffer(field_bytes);
	if (!buf_a_res) { return buf_a_res.error(); }
	const auto buf_b_res = metal->create_shared_buffer(field_bytes);
	if (!buf_b_res) {
		metal->destroy_buffer(buf_a_res.value());
		return buf_b_res.error();
	}
	const gpu::BufferHandle buf_a = buf_a_res.value();
	const gpu::BufferHandle buf_b = buf_b_res.value();
	gpu::BufferHandle buf_craters{};

	auto cleanup = [&]() noexcept {
		if (buf_craters.is_valid()) { metal->destroy_buffer(buf_craters); }
		metal->destroy_buffer(buf_b);
		metal->destroy_buffer(buf_a);
	};

	if (!craters.empty()) {
		const uint64_t crater_bytes = static_cast<uint64_t>(craters.size()) * sizeof(GpuCraterCmd);
		const auto c_res = metal->create_shared_buffer(crater_bytes);
		if (!c_res) {
			cleanup();
			return c_res.error();
		}
		buf_craters = c_res.value();
		std::memcpy(metal->buffer_contents(buf_craters), craters.data(), static_cast<size_t>(crater_bytes));
	}

	std::memcpy(metal->buffer_contents(buf_a), orig_heights.data(), static_cast<size_t>(field_bytes));

	const uint32_t grid_x = round_up(width, kTerrainGroupDim);
	const uint32_t grid_y = round_up(height, kTerrainGroupDim);
	const uint32_t pass_count = (craters.empty() ? 0u : 1u) + eff_iters;

	std::vector<gpu::BufferBinding> bindings;
	std::vector<gpu::DispatchDesc> dispatches;
	bindings.reserve((craters.empty() ? 0u : 3u) + static_cast<size_t>(eff_iters) * 2u);
	dispatches.reserve(pass_count);

	gpu::BufferHandle curr = buf_a;
	gpu::BufferHandle next = buf_b;
	if (!craters.empty()) {
		const size_t off = bindings.size();
		bindings.push_back({0u, curr, 0u});
		bindings.push_back({1u, next, 0u});
		bindings.push_back({2u, buf_craters, 0u});
		dispatches.push_back({
			pso_shock, grid_x, grid_y, 1u, kTerrainGroupDim, kTerrainGroupDim, 1u,
			bindings.data() + off, 3u, &params, sizeof(params), 3u,
		});
		std::swap(curr, next);
	}
	for (uint32_t it = 0u; it < eff_iters; ++it) {
		const size_t off = bindings.size();
		bindings.push_back({0u, curr, 0u});
		bindings.push_back({1u, next, 0u});
		dispatches.push_back({
			pso_erode, grid_x, grid_y, 1u, kTerrainGroupDim, kTerrainGroupDim, 1u,
			bindings.data() + off, 2u, &params, sizeof(params), 2u,
		});
		std::swap(curr, next);
	}

	const auto dispatch_res = metal->dispatch_batch_sync(
		dispatches.data(), static_cast<uint32_t>(dispatches.size()), out_gpu_ms);
	if (!dispatch_res) {
		cleanup();
		return dispatch_res.error();
	}

	const auto *final_heights = static_cast<const float *>(metal->buffer_contents(curr));
	const uint32_t dirty_tiles = apply_results_and_commit(
		grid, orig_heights.data(), final_heights, width, height);
	cleanup();
	return dirty_tiles;
}

Result<void> MetalTerrainAccelerator::carve_sdf_spheres_gpu(
	std::span<float> dense_sdf_voxels, uint32_t dim_x, uint32_t dim_y, uint32_t dim_z,
	float voxel_size, math::SimdVec3 origin, std::span<const math::SimdVec4> spheres_xyzr,
	gpu::MetalRuntime *metal, double *out_gpu_ms) noexcept
{
	if (out_gpu_ms != nullptr) { *out_gpu_ms = 0.0; }
	if (dim_x == 0u || dim_y == 0u || dim_z == 0u) { return ErrorCode::InvalidArgument; }
	const uint64_t voxel_count = static_cast<uint64_t>(dim_x) * dim_y * dim_z;
	if (dense_sdf_voxels.size() != static_cast<size_t>(voxel_count) ||
	    !std::isfinite(voxel_size) || voxel_size <= 0.0f || !origin.is_finite()) {
		return ErrorCode::InvalidArgument;
	}
	if (spheres_xyzr.empty()) { return Result<void>::success(); }

	std::vector<GpuFloat4> packed_spheres;
	packed_spheres.reserve(spheres_xyzr.size());
	for (const math::SimdVec4 &s : spheres_xyzr) {
		const float sx = s.x(), sy = s.y(), sz = s.z(), sr = s.w();
		if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(sz) || !std::isfinite(sr)) {
			return ErrorCode::InvalidArgument;
		}
		packed_spheres.push_back(GpuFloat4{sx, sy, sz, sr});
	}

	const BoilSdfCarveParams params{
		dim_x, dim_y, dim_z, static_cast<uint32_t>(packed_spheres.size()),
		origin.x(), origin.y(), origin.z(), voxel_size,
	};

	if (metal == nullptr) {
		const auto t0 = std::chrono::steady_clock::now();
		run_sdf_carve_cpu(dense_sdf_voxels, params, packed_spheres);
		if (out_gpu_ms != nullptr) {
			*out_gpu_ms = std::chrono::duration<double, std::milli>(
				std::chrono::steady_clock::now() - t0).count();
		}
		return Result<void>::success();
	}

	const uint32_t brick_threads = kSdfBrickDim * kSdfBrickDim * kSdfBrickDim;
	if (metal->device_info().max_threads_per_threadgroup < brick_threads) {
		return ErrorCode::UnsupportedOperation;
	}
	bool tried_source = false;
	const auto pso_res = acquire_pipeline(metal, "boil_sdf_carve_sphere_batch", tried_source);
	if (!pso_res) { return pso_res.error(); }

	const uint64_t voxel_bytes = voxel_count * sizeof(float);
	const uint64_t sphere_bytes = static_cast<uint64_t>(packed_spheres.size()) * sizeof(GpuFloat4);
	const auto buf_sdf_res = metal->create_shared_buffer(voxel_bytes);
	if (!buf_sdf_res) { return buf_sdf_res.error(); }
	const auto buf_sph_res = metal->create_shared_buffer(sphere_bytes);
	if (!buf_sph_res) {
		metal->destroy_buffer(buf_sdf_res.value());
		return buf_sph_res.error();
	}
	const gpu::BufferHandle buf_sdf = buf_sdf_res.value(), buf_sph = buf_sph_res.value();
	std::memcpy(metal->buffer_contents(buf_sdf), dense_sdf_voxels.data(), static_cast<size_t>(voxel_bytes));
	std::memcpy(metal->buffer_contents(buf_sph), packed_spheres.data(), static_cast<size_t>(sphere_bytes));

	const gpu::BufferBinding bindings[2] = {{0u, buf_sdf, 0u}, {1u, buf_sph, 0u}};
	const gpu::DispatchDesc desc{
		pso_res.value(),
		round_up(dim_x, kSdfBrickDim), round_up(dim_y, kSdfBrickDim), round_up(dim_z, kSdfBrickDim),
		kSdfBrickDim, kSdfBrickDim, kSdfBrickDim,
		bindings, 2u, &params, sizeof(params), 2u,
	};
	const auto dispatch_res = metal->dispatch_batch_sync(&desc, 1u, out_gpu_ms);
	if (dispatch_res) {
		std::memcpy(dense_sdf_voxels.data(), metal->buffer_contents(buf_sdf), static_cast<size_t>(voxel_bytes));
	}
	metal->destroy_buffer(buf_sph);
	metal->destroy_buffer(buf_sdf);
	return dispatch_res;
}

} // namespace boil::terrain

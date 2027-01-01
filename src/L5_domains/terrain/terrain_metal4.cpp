// Boil Physics Engine — Layer 5B Metal 4 Global Terrain & Volumetric SDF Accelerator
// SPDX-License-Identifier: MIT

#include "L5_domains/terrain/terrain_metal4.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace boil::terrain {

namespace {

inline constexpr uint32_t kMaxCachedRuntimes = 8u;
inline constexpr uint64_t kSentinelMagic = 0xB0117E44A14C4C54ull;
inline constexpr uint64_t kSentinelBytes = 64u;
inline constexpr uint32_t kParallelRefitMinTiles = 4u;

struct alignas(16) BoilTerrainParams {
	uint32_t width = 0u, height = 0u, crater_count = 0u, tiles_x = 0u;
	float talus_slope = 0.7f, erosion_rate = MetalTerrainAccelerator::kDefaultErosionRate;
	float cell_x = 1.0f, cell_y = 1.0f, cell_z = 1.0f;
	uint32_t tiles_y = 0u, _pad0 = 0u, _pad1 = 0u;
};
static_assert(sizeof(BoilTerrainParams) == 48u && alignof(BoilTerrainParams) == 16u);

struct alignas(16) BoilSdfCarveParams {
	uint32_t dim_x = 0u, dim_y = 0u, dim_z = 0u, sphere_count = 0u;
	float origin_x = 0.0f, origin_y = 0.0f, origin_z = 0.0f, voxel_size = 1.0f;
};
static_assert(sizeof(BoilSdfCarveParams) == 32u && alignof(BoilSdfCarveParams) == 16u);

struct alignas(16) GpuFloat4 { float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f; };
static_assert(sizeof(GpuFloat4) == 16u && alignof(GpuFloat4) == 16u);

struct SentinelPayload {
	uint64_t magic = 0u;
	uint64_t token = 0u;
	uintptr_t runtime_addr = 0u;
};

struct TerrainGpuCache {
	gpu::MetalRuntime *runtime = nullptr;
	uint64_t last_use = 0u;
	uint64_t sentinel_token = 0u;
	const void *sentinel_ptr = nullptr;
	gpu::BufferHandle sentinel_buf{};
	bool tried_load_source = false;

	gpu::PipelineHandle pso_shock{};
	gpu::PipelineHandle pso_erode1{};
	gpu::PipelineHandle pso_erode2{};
	gpu::PipelineHandle pso_sdf{};

	gpu::BufferHandle buf_a{};
	gpu::BufferHandle buf_b{};
	gpu::BufferHandle buf_craters{};
	gpu::BufferHandle buf_tile_dirty{};
	gpu::BufferHandle buf_sdf{};
	gpu::BufferHandle buf_sph{};

	std::vector<gpu::BufferBinding> bindings;
	std::vector<gpu::DispatchDesc> dispatches;
	std::vector<uint8_t> need_refit;
	std::vector<uint8_t> tile_flags;
	std::vector<uint32_t> gpu_dirty_indices;
	std::vector<geom::TileCoord> dirty_list;

	void release_live_buffers() noexcept {
		if (runtime != nullptr) {
			gpu::BufferHandle *bufs[] = {&sentinel_buf, &buf_a, &buf_b, &buf_craters, &buf_tile_dirty, &buf_sdf, &buf_sph};
			for (gpu::BufferHandle *b : bufs) {
				if (b->is_valid()) { runtime->destroy_buffer(*b); *b = {}; }
			}
		}
		reset_stale();
	}

	void reset_stale() noexcept {
		runtime = nullptr;
		sentinel_token = 0u;
		sentinel_ptr = nullptr;
		sentinel_buf = {};
		tried_load_source = false;
		pso_shock = pso_erode1 = pso_erode2 = pso_sdf = {};
		buf_a = buf_b = buf_craters = buf_tile_dirty = buf_sdf = buf_sph = {};
	}
};

std::mutex g_cache_mutex;
TerrainGpuCache g_caches[kMaxCachedRuntimes];
uint64_t g_cache_tick = 0u;
std::atomic<uint64_t> g_next_token{1u};
std::once_flag g_destroy_hook_once;

void on_metal_runtime_destroyed(gpu::MetalRuntime *rt) noexcept {
	std::lock_guard<std::mutex> lock(g_cache_mutex);
	for (TerrainGpuCache &c : g_caches) {
		if (c.runtime == rt) { c.release_live_buffers(); }
	}
}

[[nodiscard]] bool sentinel_matches(const TerrainGpuCache &c, gpu::MetalRuntime *metal) noexcept {
	if (c.runtime != metal || !c.sentinel_buf.is_valid()) { return false; }
	if (metal->buffer_size(c.sentinel_buf) != kSentinelBytes) { return false; }
	const void *ptr = metal->buffer_contents(c.sentinel_buf);
	if (ptr == nullptr || ptr != c.sentinel_ptr) { return false; }
	SentinelPayload payload{};
	std::memcpy(&payload, ptr, sizeof(payload));
	return payload.magic == kSentinelMagic && payload.token == c.sentinel_token &&
	       payload.runtime_addr == reinterpret_cast<uintptr_t>(metal);
}

[[nodiscard]] TerrainGpuCache *acquire_cache(gpu::MetalRuntime *metal) noexcept {
	std::call_once(g_destroy_hook_once, []() noexcept {
		gpu::MetalRuntime::register_destroy_hook(&on_metal_runtime_destroyed);
	});
	++g_cache_tick;
	for (TerrainGpuCache &c : g_caches) {
		if (sentinel_matches(c, metal)) {
			c.last_use = g_cache_tick;
			return &c;
		}
	}
	TerrainGpuCache *slot = nullptr;
	for (TerrainGpuCache &c : g_caches) {
		if (c.runtime == metal || c.runtime == nullptr) { slot = &c; break; }
		if (slot == nullptr || c.last_use < slot->last_use) { slot = &c; }
	}
	if (slot->runtime != nullptr && slot->runtime != metal) {
		slot->release_live_buffers();
	} else {
		slot->reset_stale();
	}
	const auto s_res = metal->create_shared_buffer(kSentinelBytes);
	if (!s_res) { return nullptr; }
	const uint64_t tok = g_next_token.fetch_add(1u, std::memory_order_relaxed);
	void *ptr = metal->buffer_contents(s_res.value());
	SentinelPayload payload{kSentinelMagic, tok, reinterpret_cast<uintptr_t>(metal)};
	std::memset(ptr, 0, static_cast<size_t>(kSentinelBytes));
	std::memcpy(ptr, &payload, sizeof(payload));
	slot->runtime = metal;
	slot->last_use = g_cache_tick;
	slot->sentinel_token = tok;
	slot->sentinel_ptr = ptr;
	slot->sentinel_buf = s_res.value();
	return slot;
}

[[nodiscard]] bool ensure_buffer(
	gpu::MetalRuntime *metal, gpu::BufferHandle &io_buf, uint64_t min_bytes) noexcept
{
	const uint64_t req = std::max<uint64_t>(min_bytes, 16u);
	if (io_buf.is_valid() && metal->buffer_size(io_buf) >= req) { return true; }
	if (io_buf.is_valid()) { metal->destroy_buffer(io_buf); io_buf = {}; }
	const auto res = metal->create_shared_buffer(req);
	if (!res) { return false; }
	io_buf = res.value();
	return true;
}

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

[[nodiscard]] Result<gpu::PipelineHandle> ensure_pipeline(
	TerrainGpuCache &cache, const char *kernel_name, gpu::PipelineHandle &io_pso) noexcept
{
	if (io_pso.is_valid()) { return io_pso; }
	gpu::MetalRuntime *metal = cache.runtime;
	if (const auto existing = metal->create_pipeline(kernel_name); existing) {
		io_pso = existing.value();
		return io_pso;
	}
	if (!cache.tried_load_source) {
		cache.tried_load_source = true;
		std::string src;
		if (!load_terrain_shader_source(src)) { return ErrorCode::NotFound; }
		if (const auto loaded = metal->load_library_from_source(src.c_str()); !loaded) { return loaded.error(); }
	}
	const auto created = metal->create_pipeline(kernel_name);
	if (!created) { return created.error(); }
	io_pso = created.value();
	return io_pso;
}

void run_shockwave_cpu(
	const float *heights_in, float *heights_out,
	std::span<const GpuCraterCmd> craters, const BoilTerrainParams &params) noexcept
{
	for (uint32_t gz = 0u; gz < params.height; ++gz) {
		const float fz = static_cast<float>(gz);
		const size_t row = static_cast<size_t>(gz) * params.width;
		for (uint32_t gx = 0u; gx < params.width; ++gx) {
			const size_t idx = row + gx;
			const float h0 = heights_in[idx];
			if (!std::isfinite(h0)) { heights_out[idx] = h0; continue; }
			const float fx = static_cast<float>(gx);
			float delta = 0.0f;
			for (const GpuCraterCmd &c : craters) {
				const float r = std::max(c.radius_cells, 1.0e-4f);
				const float dx = fx - c.gx, dz = fz - c.gz;
				const float dist2 = dx * dx + dz * dz, outer_r = 1.5f * r;
				if (dist2 >= outer_r * outer_r) { continue; }
				const float u = std::sqrt(dist2) / r;
				if (u < 1.0f) {
					const float comp = std::clamp(c.compaction, 0.0f, 1.0f);
					delta -= c.depth * (1.0f - u * u) * (1.0f + 0.25f * comp);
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
	const float *heights_in, float *heights_out, const BoilTerrainParams &params) noexcept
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
	const int32_t w_i = static_cast<int32_t>(params.width), h_i = static_cast<int32_t>(params.height);

	for (uint32_t gz = 0u; gz < params.height; ++gz) {
		const size_t row = static_cast<size_t>(gz) * params.width;
		for (uint32_t gx = 0u; gx < params.width; ++gx) {
			const size_t idx = row + gx;
			const float h_c = heights_in[idx];
			if (!std::isfinite(h_c)) { heights_out[idx] = h_c; continue; }
			float delta = 0.0f;
			for (uint32_t n = 0u; n < 8u; ++n) {
				const int32_t nx = static_cast<int32_t>(gx) + kOx[n];
				const int32_t nz = static_cast<int32_t>(gz) + kOz[n];
				if (nx < 0 || nx >= w_i || nz < 0 || nz >= h_i) { continue; }
				const float h_n = heights_in[static_cast<size_t>(nz) * params.width + static_cast<size_t>(nx)];
				if (!std::isfinite(h_n)) { continue; }
				const float dh = h_c - h_n;
				const float excess = std::fabs(dh) - th[n];
				if (excess > 0.0f) { const float flow = rate * excess; delta += (dh < 0.0f) ? flow : -flow; }
			}
			heights_out[idx] = h_c + delta;
		}
	}
}

void run_sdf_carve_cpu(
	std::span<float> voxels, const BoilSdfCarveParams &params, std::span<const GpuFloat4> spheres) noexcept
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
						const float dx = px - s.x, dy = py - s.y, dz = pz - s.z;
						d = std::max(d, -(std::sqrt(dx * dx + dy * dy + dz * dz) - s.w));
					}
				}
				voxels[row + vx] = d;
			}
		}
	}
}

uint32_t copy_dirty_tiles_and_refit(
	geom::HeightFieldGrid &grid,
	const float *final_heights,
	const uint32_t *gpu_tile_dirty,
	std::vector<uint8_t> &need_refit,
	std::vector<uint8_t> &tile_flags,
	std::vector<uint32_t> &gpu_dirty_indices,
	std::vector<geom::TileCoord> &dirty_list,
	substrate::JobScheduler *scheduler) noexcept
{
	const uint32_t width = grid.width(), height = grid.height();
	const uint32_t tiles_x = grid.tiles_x(), tiles_y = grid.tiles_y();
	const uint32_t tile_count = tiles_x * tiles_y;
	float *dst_heights = grid.heights_mut();

	need_refit.assign(tile_count, 0u);
	tile_flags.assign(tile_count, 0u);
	gpu_dirty_indices.clear();
	gpu_dirty_indices.reserve(tile_count);
	dirty_list.clear();

	for (uint32_t ti = 0u; ti < tile_count; ++ti) {
		const uint32_t tx = ti % tiles_x;
		const uint32_t ty = ti / tiles_x;
		if (grid.is_tile_dirty(tx, ty)) { need_refit[ti] = 1u; }
		if (gpu_tile_dirty == nullptr || gpu_tile_dirty[ti] != 0u) {
			gpu_dirty_indices.push_back(ti);
		}
	}

	auto copy_range = [&](uint32_t begin, uint32_t end) noexcept {
		for (uint32_t idx = begin; idx < end; ++idx) {
			const uint32_t ti = gpu_dirty_indices[idx];
			const uint32_t tx = ti % tiles_x;
			const uint32_t ty = ti / tiles_x;
			const uint32_t base_gx = tx << geom::HeightFieldGrid::kTileShift;
			const uint32_t base_gy = ty << geom::HeightFieldGrid::kTileShift;
			const uint32_t tw = std::min(geom::HeightFieldGrid::kTileSize, width - base_gx);
			const uint32_t th = std::min(geom::HeightFieldGrid::kTileSize, height - base_gy);
			uint8_t flags = 0u;

			for (uint32_t ly = 0u; ly < th; ++ly) {
				const size_t row_off = static_cast<size_t>(base_gy + ly) * width + base_gx;
				const float *src_row = final_heights + row_off;
				float *dst_row = dst_heights + row_off;
				const bool check_y0 = (ly == 0u);

				if (std::bit_cast<uint32_t>(src_row[0]) != std::bit_cast<uint32_t>(dst_row[0])) {
					flags |= 0x3u;
					if (check_y0) { flags |= 0xCu; }
				}

				uint32_t lx = 0u;
				for (; lx + 4u <= tw; lx += 4u) {
					const float32x4_t sv = vld1q_f32(src_row + lx);
					const float32x4_t dv = vld1q_f32(dst_row + lx);
					if (vminvq_u32(vceqq_u32(vreinterpretq_u32_f32(sv), vreinterpretq_u32_f32(dv))) == 0u) {
						flags |= check_y0 ? 0x5u : 0x1u;
						vst1q_f32(dst_row + lx, sv);
					}
				}
				for (; lx < tw; ++lx) {
					if (std::bit_cast<uint32_t>(src_row[lx]) != std::bit_cast<uint32_t>(dst_row[lx])) {
						flags |= check_y0 ? 0x5u : 0x1u;
						dst_row[lx] = src_row[lx];
					}
				}
			}
			tile_flags[ti] = flags;
		}
	};

	const uint32_t n_copy = static_cast<uint32_t>(gpu_dirty_indices.size());
	if (scheduler != nullptr && n_copy >= kParallelRefitMinTiles) {
		scheduler->parallel_for(n_copy, 4u, copy_range);
	} else {
		copy_range(0u, n_copy);
	}

	for (uint32_t ti : gpu_dirty_indices) {
		const uint8_t flags = tile_flags[ti];
		if (flags == 0u) { continue; }
		const uint32_t tx = ti % tiles_x;
		const uint32_t ty = ti / tiles_x;
		need_refit[ti] = 1u;
		if ((flags & 0x2u) != 0u && tx > 0u) { need_refit[ti - 1u] = 1u; }
		if ((flags & 0x4u) != 0u && ty > 0u) { need_refit[ti - tiles_x] = 1u; }
		if ((flags & 0x8u) != 0u && tx > 0u && ty > 0u) { need_refit[ti - tiles_x - 1u] = 1u; }
	}

	dirty_list.reserve(tile_count);
	for (uint32_t ty = 0u; ty < tiles_y; ++ty) {
		for (uint32_t tx = 0u; tx < tiles_x; ++tx) {
			if (need_refit[static_cast<size_t>(ty) * tiles_x + tx] != 0u) {
				dirty_list.push_back(geom::TileCoord{tx, ty});
			}
		}
	}
	if (dirty_list.empty()) { return 0u; }

	const uint32_t n_dirty = static_cast<uint32_t>(dirty_list.size());
	if (scheduler != nullptr && n_dirty >= kParallelRefitMinTiles) {
		scheduler->parallel_for(n_dirty, 1u, [&](uint32_t b, uint32_t e) noexcept {
			for (uint32_t i = b; i < e; ++i) {
				grid.refit_tile_unchecked(dirty_list[i].tx, dirty_list[i].ty);
			}
		});
	} else {
		for (const geom::TileCoord tc : dirty_list) {
			grid.refit_tile_unchecked(tc.tx, tc.ty);
		}
	}
	return static_cast<uint32_t>(grid.finish_dirty_commit(dirty_list));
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
	double *out_gpu_ms, substrate::JobScheduler *scheduler) noexcept
{
	if (out_gpu_ms != nullptr) { *out_gpu_ms = 0.0; }
	if (!grid.is_initialized()) { return ErrorCode::InvalidState; }
	if (!std::isfinite(talus_slope) || talus_slope < 0.0f || !validate_craters(craters)) {
		return ErrorCode::InvalidArgument;
	}
	const uint32_t eff_iters = effective_erosion_iters(erosion_iters, budget);
	if (craters.empty() && eff_iters == 0u) { return 0u; }

	const uint32_t width = grid.width(), height = grid.height();
	const uint32_t tiles_x = grid.tiles_x(), tiles_y = grid.tiles_y();
	const size_t sample_count = grid.sample_count();
	const uint64_t field_bytes = static_cast<uint64_t>(sample_count) * sizeof(float);
	const uint64_t dirty_bytes = static_cast<uint64_t>(tiles_x) * tiles_y * sizeof(uint32_t);
	const math::SimdVec3 scale = grid.cell_scale();
	const BoilTerrainParams params{
		width, height, static_cast<uint32_t>(craters.size()), tiles_x,
		talus_slope, kDefaultErosionRate, scale.x(), scale.y(), scale.z(), tiles_y, 0u, 0u,
	};

	const bool use_gpu = (metal != nullptr) && (budget == nullptr || budget->allow_gpu_offload);
	if (!use_gpu) {
		const auto t0 = std::chrono::steady_clock::now();
		std::vector<float> buf_a(sample_count), buf_b(sample_count);
		std::memcpy(buf_a.data(), grid.heights_data(), static_cast<size_t>(field_bytes));
		const float *curr = buf_a.data();
		float *next = buf_b.data();
		if (!craters.empty()) {
			run_shockwave_cpu(curr, next, craters, params);
			std::swap(buf_a, buf_b);
			curr = buf_a.data(); next = buf_b.data();
		}
		for (uint32_t it = 0u; it < eff_iters; ++it) {
			run_erosion_iter_cpu(curr, next, params);
			std::swap(buf_a, buf_b);
			curr = buf_a.data(); next = buf_b.data();
		}
		if (out_gpu_ms != nullptr) {
			*out_gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		}
		std::vector<uint8_t> need_refit, tile_flags;
		std::vector<uint32_t> gpu_dirty_indices;
		std::vector<geom::TileCoord> dirty_list;
		return copy_dirty_tiles_and_refit(grid, curr, nullptr, need_refit, tile_flags, gpu_dirty_indices, dirty_list, scheduler);
	}

	if (metal->device_info().max_threads_per_threadgroup < kTerrainGroupDim * kTerrainGroupDim) {
		return ErrorCode::UnsupportedOperation;
	}

	std::lock_guard<std::mutex> lock(g_cache_mutex);
	TerrainGpuCache *cache = acquire_cache(metal);
	if (cache == nullptr) { return ErrorCode::OutOfMemory; }

	const uint32_t pairs = eff_iters >> 1u;
	const bool has_odd = (eff_iters & 1u) != 0u;

	if (!craters.empty()) {
		if (const auto r = ensure_pipeline(*cache, "boil_terrain_shockwave_batch", cache->pso_shock); !r) { return r.error(); }
	}
	if (pairs > 0u) {
		if (const auto r = ensure_pipeline(*cache, "boil_terrain_thermal_erosion_2iter", cache->pso_erode2); !r) { return r.error(); }
	}
	if (has_odd) {
		if (const auto r = ensure_pipeline(*cache, "boil_terrain_thermal_erosion", cache->pso_erode1); !r) { return r.error(); }
	}

	if (!ensure_buffer(metal, cache->buf_a, field_bytes) ||
	    !ensure_buffer(metal, cache->buf_b, field_bytes) ||
	    !ensure_buffer(metal, cache->buf_tile_dirty, dirty_bytes)) {
		return ErrorCode::OutOfMemory;
	}
	const bool was_deferred = metal->is_deferred_batch_active();
	if (was_deferred) {
		if (const auto flush_res = metal->flush_deferred_batch(); !flush_res) { return flush_res.error(); }
	}
	if (!craters.empty()) {
		const uint64_t crater_bytes = static_cast<uint64_t>(craters.size()) * sizeof(GpuCraterCmd);
		if (!ensure_buffer(metal, cache->buf_craters, crater_bytes)) { if (was_deferred) metal->begin_deferred_batch(); return ErrorCode::OutOfMemory; }
		std::memcpy(metal->buffer_contents(cache->buf_craters), craters.data(), static_cast<size_t>(crater_bytes));
	}

	std::memcpy(metal->buffer_contents(cache->buf_a), grid.heights_data(), static_cast<size_t>(field_bytes));
	std::memset(metal->buffer_contents(cache->buf_tile_dirty), 0, static_cast<size_t>(dirty_bytes));

	const uint32_t grid_x = round_up(width, kTerrainGroupDim);
	const uint32_t grid_y = round_up(height, kTerrainGroupDim);
	const uint32_t pass_count = (craters.empty() ? 0u : 1u) + pairs + (has_odd ? 1u : 0u);

	cache->bindings.clear();
	cache->dispatches.clear();
	cache->bindings.reserve((craters.empty() ? 0u : 4u) + static_cast<size_t>(pairs + (has_odd ? 1u : 0u)) * 3u);
	cache->dispatches.reserve(pass_count);

	gpu::BufferHandle curr = cache->buf_a, next = cache->buf_b;
	if (!craters.empty()) {
		const size_t off = cache->bindings.size();
		cache->bindings.push_back({0u, curr, 0u});
		cache->bindings.push_back({1u, next, 0u});
		cache->bindings.push_back({2u, cache->buf_craters, 0u});
		cache->bindings.push_back({3u, cache->buf_tile_dirty, 0u});
		cache->dispatches.push_back({
			cache->pso_shock, grid_x, grid_y, 1u, kTerrainGroupDim, kTerrainGroupDim, 1u,
			cache->bindings.data() + off, 4u, &params, sizeof(params), 4u,
		});
		std::swap(curr, next);
	}
	for (uint32_t p = 0u; p < pairs; ++p) {
		const size_t off = cache->bindings.size();
		cache->bindings.push_back({0u, curr, 0u});
		cache->bindings.push_back({1u, next, 0u});
		cache->bindings.push_back({2u, cache->buf_tile_dirty, 0u});
		cache->dispatches.push_back({
			cache->pso_erode2, grid_x, grid_y, 1u, kTerrainGroupDim, kTerrainGroupDim, 1u,
			cache->bindings.data() + off, 3u, &params, sizeof(params), 3u,
		});
		std::swap(curr, next);
	}
	if (has_odd) {
		const size_t off = cache->bindings.size();
		cache->bindings.push_back({0u, curr, 0u});
		cache->bindings.push_back({1u, next, 0u});
		cache->bindings.push_back({2u, cache->buf_tile_dirty, 0u});
		cache->dispatches.push_back({
			cache->pso_erode1, grid_x, grid_y, 1u, kTerrainGroupDim, kTerrainGroupDim, 1u,
			cache->bindings.data() + off, 3u, &params, sizeof(params), 3u,
		});
		std::swap(curr, next);
	}

	const auto dispatch_res = metal->dispatch_batch_sync(
		cache->dispatches.data(), static_cast<uint32_t>(cache->dispatches.size()), out_gpu_ms);
	if (was_deferred) { metal->begin_deferred_batch(); }
	if (!dispatch_res) { return dispatch_res.error(); }

	const auto *final_heights = static_cast<const float *>(metal->buffer_contents(curr));
	const auto *gpu_dirty = static_cast<const uint32_t *>(metal->buffer_contents(cache->buf_tile_dirty));
	return copy_dirty_tiles_and_refit(grid, final_heights, gpu_dirty, cache->need_refit, cache->tile_flags, cache->gpu_dirty_indices, cache->dirty_list, scheduler);
}

Result<void> MetalTerrainAccelerator::carve_sdf_spheres_gpu(
	std::span<float> dense_sdf_voxels, uint32_t dim_x, uint32_t dim_y, uint32_t dim_z,
	float voxel_size, math::SimdVec3 origin, std::span<const math::SimdVec4> spheres_xyzr,
	gpu::MetalRuntime *metal, double *out_gpu_ms) noexcept
{
	if (out_gpu_ms != nullptr) { *out_gpu_ms = 0.0; }
	if (dim_x == 0u || dim_y == 0u || dim_z == 0u) { return ErrorCode::InvalidArgument; }
	const uint64_t xy = static_cast<uint64_t>(dim_x) * static_cast<uint64_t>(dim_y);
	constexpr uint64_t kMaxSdfVoxels = std::numeric_limits<uint64_t>::max() / sizeof(float);
	if (static_cast<uint64_t>(dim_z) > kMaxSdfVoxels / xy) { return ErrorCode::OutOfCapacity; }
	const uint64_t voxel_count = xy * static_cast<uint64_t>(dim_z);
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
			*out_gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
		}
		return Result<void>::success();
	}

	const uint32_t brick_threads = kSdfBrickDim * kSdfBrickDim * kSdfBrickDim;
	if (metal->device_info().max_threads_per_threadgroup < brick_threads) {
		return ErrorCode::UnsupportedOperation;
	}

	std::lock_guard<std::mutex> lock(g_cache_mutex);
	TerrainGpuCache *cache = acquire_cache(metal);
	if (cache == nullptr) { return ErrorCode::OutOfMemory; }
	const auto pso_res = ensure_pipeline(*cache, "boil_sdf_carve_sphere_batch", cache->pso_sdf);
	if (!pso_res) { return pso_res.error(); }

	const uint64_t voxel_bytes = voxel_count * sizeof(float);
	const uint64_t sphere_bytes = static_cast<uint64_t>(packed_spheres.size()) * sizeof(GpuFloat4);
	if (!ensure_buffer(metal, cache->buf_sdf, voxel_bytes) ||
	    !ensure_buffer(metal, cache->buf_sph, sphere_bytes)) {
		return ErrorCode::OutOfMemory;
	}
	const bool was_deferred = metal->is_deferred_batch_active();
	if (was_deferred) {
		if (const auto flush_res = metal->flush_deferred_batch(); !flush_res) { return flush_res.error(); }
	}
	std::memcpy(metal->buffer_contents(cache->buf_sdf), dense_sdf_voxels.data(), static_cast<size_t>(voxel_bytes));
	std::memcpy(metal->buffer_contents(cache->buf_sph), packed_spheres.data(), static_cast<size_t>(sphere_bytes));

	const gpu::BufferBinding bindings[2] = {{0u, cache->buf_sdf, 0u}, {1u, cache->buf_sph, 0u}};
	const gpu::DispatchDesc desc{
		pso_res.value(),
		round_up(dim_x, kSdfBrickDim), round_up(dim_y, kSdfBrickDim), round_up(dim_z, kSdfBrickDim),
		kSdfBrickDim, kSdfBrickDim, kSdfBrickDim,
		bindings, 2u, &params, sizeof(params), 2u,
	};
	const auto dispatch_res = metal->dispatch_batch_sync(&desc, 1u, out_gpu_ms);
	if (was_deferred) { metal->begin_deferred_batch(); }
	if (dispatch_res) {
		std::memcpy(dense_sdf_voxels.data(), metal->buffer_contents(cache->buf_sdf), static_cast<size_t>(voxel_bytes));
	}
	return dispatch_res;
}

} // namespace boil::terrain

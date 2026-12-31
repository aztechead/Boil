// Boil Physics Engine — Layer 5B Native Metal 4 Terrain Shockwave, Erosion & Volumetric SDF Kernels
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
using namespace metal;

constant uint kBoilTerrainTileDim = 16u;
constant uint kBoilTerrainHaloDim = 18u;
constant uint kBoilTerrainHalo2Dim = 20u;
constant uint kBoilTerrainTileThreads = kBoilTerrainTileDim * kBoilTerrainTileDim;
constant uint kBoilTerrainHaloElems = kBoilTerrainHaloDim * kBoilTerrainHaloDim;
constant uint kBoilTerrainHalo2Elems = kBoilTerrainHalo2Dim * kBoilTerrainHalo2Dim;
constant uint kBoilCraterBatchSize = 256u;
constant uint kBoilSdfSphereTile = 64u;

struct alignas(16) BoilGpuCraterCmd {
	float gx;
	float gz;
	float radius_cells;
	float depth;
	float rim_factor;
	float compaction;
	float _pad0;
	float _pad1;
};

struct alignas(16) BoilTerrainParams {
	uint width;
	uint height;
	uint crater_count;
	uint tiles_x;
	float talus_slope;
	float erosion_rate;
	float cell_x;
	float cell_y;
	float cell_z;
	uint tiles_y;
	uint _pad0;
	uint _pad1;
};

struct alignas(16) BoilSdfCarveParams {
	uint dim_x;
	uint dim_y;
	uint dim_z;
	uint sphere_count;
	float origin_x;
	float origin_y;
	float origin_z;
	float voxel_size;
};

inline void boil_flush_tile_dirty(
	bool changed,
	uint2 gid,
	uint2 group_id,
	uint tid,
	uint simd_lane,
	constant BoilTerrainParams &params,
	device atomic_uint *tile_dirty,
	threadgroup atomic_uint &s_dirty_mask)
{
	uint dmask = 0u;
	if (changed) {
		const bool xs = ((gid.x & 63u) == 0u) && (gid.x > 0u);
		const bool ys = ((gid.y & 63u) == 0u) && (gid.y > 0u);
		dmask = 1u | (xs ? 2u : 0u) | (ys ? 4u : 0u) | ((xs && ys) ? 8u : 0u);
	}
	const uint sg_or = simd_or(dmask);
	if (simd_lane == 0u && sg_or != 0u) {
		atomic_fetch_or_explicit(&s_dirty_mask, sg_or, memory_order_relaxed);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (tid == 0u) {
		const uint m = atomic_load_explicit(&s_dirty_mask, memory_order_relaxed);
		if (m != 0u) {
			const uint tx = group_id.x >> 2u;
			const uint ty = group_id.y >> 2u;
			if (tx < params.tiles_x && ty < params.tiles_y) {
				atomic_store_explicit(&tile_dirty[ty * params.tiles_x + tx], 1u, memory_order_relaxed);
				if ((m & 2u) != 0u) { atomic_store_explicit(&tile_dirty[ty * params.tiles_x + (tx - 1u)], 1u, memory_order_relaxed); }
				if ((m & 4u) != 0u) { atomic_store_explicit(&tile_dirty[(ty - 1u) * params.tiles_x + tx], 1u, memory_order_relaxed); }
				if ((m & 8u) != 0u) { atomic_store_explicit(&tile_dirty[(ty - 1u) * params.tiles_x + (tx - 1u)], 1u, memory_order_relaxed); }
			}
		}
	}
}

inline float boil_erode_pair(float h_c, float h_n, float thresh, float rate) {
	if (!isfinite(h_n)) { return 0.0f; }
	const float dh = h_c - h_n;
	const float excess = fabs(dh) - thresh;
	if (excess <= 0.0f) { return 0.0f; }
	const float flow = rate * excess;
	return (dh < 0.0f) ? flow : -flow;
}

inline float boil_erode_8_step(
	float h_c, float h_l, float h_r, float h_u, float h_d,
	float h_ul, float h_ur, float h_dl, float h_dr,
	float thresh_x, float thresh_z, float thresh_d, float rate)
{
	if (!isfinite(h_c)) { return h_c; }
	float delta = 0.0f;
	delta += boil_erode_pair(h_c, h_l, thresh_x, rate);
	delta += boil_erode_pair(h_c, h_r, thresh_x, rate);
	delta += boil_erode_pair(h_c, h_u, thresh_z, rate);
	delta += boil_erode_pair(h_c, h_d, thresh_z, rate);
	delta += boil_erode_pair(h_c, h_ul, thresh_d, rate);
	delta += boil_erode_pair(h_c, h_ur, thresh_d, rate);
	delta += boil_erode_pair(h_c, h_dl, thresh_d, rate);
	delta += boil_erode_pair(h_c, h_dr, thresh_d, rate);
	return h_c + delta;
}

/// Applies N simultaneous impact craters using 16x16 cooperative threadgroup crater culling.
/// Host MUST dispatch grid_x/grid_y rounded up to multiples of 16 so cooperative loads complete.
kernel void boil_terrain_shockwave_batch(
	device const float *heights_in [[buffer(0)]],
	device float *heights_out [[buffer(1)]],
	device const BoilGpuCraterCmd *craters [[buffer(2)]],
	device atomic_uint *tile_dirty [[buffer(3)]],
	constant BoilTerrainParams &params [[buffer(4)]],
	uint2 gid [[thread_position_in_grid]],
	uint2 lid [[thread_position_in_threadgroup]],
	uint2 group_id [[threadgroup_position_in_grid]],
	uint simd_lane [[thread_index_in_simdgroup]])
{
	threadgroup uint s_crater_idx[kBoilCraterBatchSize];
	threadgroup atomic_uint s_local_count;
	threadgroup atomic_uint s_dirty_mask;

	const uint tid = lid.y * kBoilTerrainTileDim + lid.x;
	const bool in_bounds = (gid.x < params.width && gid.y < params.height);
	const uint idx = gid.y * params.width + gid.x;
	const float h0 = in_bounds ? heights_in[idx] : as_type<float>(0x7FC00000u);
	const bool valid_h = in_bounds && isfinite(h0);

	const float tg_x0 = float(group_id.x * kBoilTerrainTileDim);
	const float tg_y0 = float(group_id.y * kBoilTerrainTileDim);
	const float tg_x1 = tg_x0 + float(kBoilTerrainTileDim - 1u);
	const float tg_y1 = tg_y0 + float(kBoilTerrainTileDim - 1u);
	const float fx = float(gid.x);
	const float fz = float(gid.y);
	float delta = 0.0f;

	if (tid == 0u) { atomic_store_explicit(&s_dirty_mask, 0u, memory_order_relaxed); }

	for (uint base = 0u; base < params.crater_count; base += kBoilCraterBatchSize) {
		if (tid == 0u) { atomic_store_explicit(&s_local_count, 0u, memory_order_relaxed); }
		threadgroup_barrier(mem_flags::mem_threadgroup);

		const uint ci = base + tid;
		if (ci < params.crater_count) {
			const BoilGpuCraterCmd c = craters[ci];
			const float outer_r = 1.5f * max(c.radius_cells, 1.0e-4f);
			const float dx = c.gx - clamp(c.gx, tg_x0, tg_x1);
			const float dz = c.gz - clamp(c.gz, tg_y0, tg_y1);
			if (dx * dx + dz * dz <= outer_r * outer_r) {
				const uint slot = atomic_fetch_add_explicit(&s_local_count, 1u, memory_order_relaxed);
				s_crater_idx[slot] = ci;
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		const uint local_n = atomic_load_explicit(&s_local_count, memory_order_relaxed);
		if (valid_h && local_n > 0u) {
			for (uint i = 0u; i < local_n; ++i) {
				const BoilGpuCraterCmd c = craters[s_crater_idx[i]];
				const float r = max(c.radius_cells, 1.0e-4f);
				const float dx = fx - c.gx;
				const float dz = fz - c.gz;
				const float dist2 = dx * dx + dz * dz;
				const float outer_r = 1.5f * r;
				if (dist2 >= outer_r * outer_r) { continue; }
				const float u = sqrt(dist2) / r;
				if (u < 1.0f) {
					const float comp = clamp(c.compaction, 0.0f, 1.0f);
					const float bowl = 1.0f - u * u;
					delta -= c.depth * bowl * (1.0f + 0.25f * comp);
				}
				const float rim_t = (u - 1.0f) * 2.0f;
				if (fabs(rim_t) < 1.0f) {
					const float w = 1.0f - rim_t * rim_t;
					delta += c.depth * max(c.rim_factor, 0.0f) * w * w;
				}
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	const float h_out = valid_h ? (h0 + delta) : h0;
	if (in_bounds) { heights_out[idx] = h_out; }
	const bool changed = valid_h && (as_type<uint>(h_out) != as_type<uint>(h0));
	boil_flush_tile_dirty(changed, gid, group_id, tid, simd_lane, params, tile_dirty, s_dirty_mask);
}

/// Single mass-conserving 8-neighbor thermal erosion pass using an 18x18 threadgroup halo apron.
/// Host MUST dispatch grid_x/grid_y rounded up to multiples of 16 so cooperative loads complete.
kernel void boil_terrain_thermal_erosion(
	device const float *heights_in [[buffer(0)]],
	device float *heights_out [[buffer(1)]],
	device atomic_uint *tile_dirty [[buffer(2)]],
	constant BoilTerrainParams &params [[buffer(3)]],
	uint2 gid [[thread_position_in_grid]],
	uint2 lid [[thread_position_in_threadgroup]],
	uint2 group_id [[threadgroup_position_in_grid]],
	uint simd_lane [[thread_index_in_simdgroup]])
{
	threadgroup float halo[kBoilTerrainHaloDim][kBoilTerrainHaloDim];
	threadgroup atomic_uint s_dirty_mask;

	const uint tid = lid.y * kBoilTerrainTileDim + lid.x;
	if (tid == 0u) { atomic_store_explicit(&s_dirty_mask, 0u, memory_order_relaxed); }

	const int base_x = int(group_id.x * kBoilTerrainTileDim) - 1;
	const int base_y = int(group_id.y * kBoilTerrainTileDim) - 1;
	const int w_i = int(params.width);
	const int h_i = int(params.height);

	for (uint s = tid; s < kBoilTerrainHaloElems; s += kBoilTerrainTileThreads) {
		const uint ty = s / kBoilTerrainHaloDim;
		const uint tx = s - ty * kBoilTerrainHaloDim;
		const int sx = base_x + int(tx);
		const int sy = base_y + int(ty);
		halo[ty][tx] = (sx >= 0 && sx < w_i && sy >= 0 && sy < h_i)
			? heights_in[uint(sy) * params.width + uint(sx)]
			: as_type<float>(0x7FC00000u);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const bool in_bounds = (gid.x < params.width && gid.y < params.height);
	const int hx = int(lid.x) + 1;
	const int hy = int(lid.y) + 1;
	const float h_c = halo[hy][hx];
	float h_out = h_c;
	if (in_bounds && isfinite(h_c)) {
		const float inv_cy = 1.0f / params.cell_y;
		const float thresh_x = params.talus_slope * (params.cell_x * inv_cy);
		const float thresh_z = params.talus_slope * (params.cell_z * inv_cy);
		const float thresh_d = params.talus_slope * (sqrt(params.cell_x * params.cell_x + params.cell_z * params.cell_z) * inv_cy);
		h_out = boil_erode_8_step(
			h_c, halo[hy][hx - 1], halo[hy][hx + 1], halo[hy - 1][hx], halo[hy + 1][hx],
			halo[hy - 1][hx - 1], halo[hy - 1][hx + 1], halo[hy + 1][hx - 1], halo[hy + 1][hx + 1],
			thresh_x, thresh_z, thresh_d, params.erosion_rate);
	}
	if (in_bounds) { heights_out[gid.y * params.width + gid.x] = h_out; }
	const bool changed = in_bounds && isfinite(h_c) && (as_type<uint>(h_out) != as_type<uint>(h_c));
	boil_flush_tile_dirty(changed, gid, group_id, tid, simd_lane, params, tile_dirty, s_dirty_mask);
}

/// Fuses 2 consecutive mass-conserving thermal erosion iterations per dispatch via a 20x20 input
/// halo apron and an 18x18 intermediate tile buffer, halving global bandwidth and barriers.
/// Host MUST dispatch grid_x/grid_y rounded up to multiples of 16 so cooperative loads complete.
kernel void boil_terrain_thermal_erosion_2iter(
	device const float *heights_in [[buffer(0)]],
	device float *heights_out [[buffer(1)]],
	device atomic_uint *tile_dirty [[buffer(2)]],
	constant BoilTerrainParams &params [[buffer(3)]],
	uint2 gid [[thread_position_in_grid]],
	uint2 lid [[thread_position_in_threadgroup]],
	uint2 group_id [[threadgroup_position_in_grid]],
	uint simd_lane [[thread_index_in_simdgroup]])
{
	threadgroup float h0[kBoilTerrainHalo2Dim][kBoilTerrainHalo2Dim];
	threadgroup float h1[kBoilTerrainHaloDim][kBoilTerrainHaloDim];
	threadgroup atomic_uint s_dirty_mask;

	const uint tid = lid.y * kBoilTerrainTileDim + lid.x;
	if (tid == 0u) { atomic_store_explicit(&s_dirty_mask, 0u, memory_order_relaxed); }

	const int base_x = int(group_id.x * kBoilTerrainTileDim) - 2;
	const int base_y = int(group_id.y * kBoilTerrainTileDim) - 2;
	const int w_i = int(params.width);
	const int h_i = int(params.height);

	for (uint s = tid; s < kBoilTerrainHalo2Elems; s += kBoilTerrainTileThreads) {
		const uint ty = s / kBoilTerrainHalo2Dim;
		const uint tx = s - ty * kBoilTerrainHalo2Dim;
		const int sx = base_x + int(tx);
		const int sy = base_y + int(ty);
		h0[ty][tx] = (sx >= 0 && sx < w_i && sy >= 0 && sy < h_i)
			? heights_in[uint(sy) * params.width + uint(sx)]
			: as_type<float>(0x7FC00000u);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float inv_cy = 1.0f / params.cell_y;
	const float thresh_x = params.talus_slope * (params.cell_x * inv_cy);
	const float thresh_z = params.talus_slope * (params.cell_z * inv_cy);
	const float thresh_d = params.talus_slope * (sqrt(params.cell_x * params.cell_x + params.cell_z * params.cell_z) * inv_cy);
	const float rate = params.erosion_rate;

	// Iteration 1: 20x20 -> 18x18 intermediate tile.
	for (uint s = tid; s < kBoilTerrainHaloElems; s += kBoilTerrainTileThreads) {
		const uint ty = s / kBoilTerrainHaloDim;
		const uint tx = s - ty * kBoilTerrainHaloDim;
		const uint hx = tx + 1u;
		const uint hy = ty + 1u;
		h1[ty][tx] = boil_erode_8_step(
			h0[hy][hx], h0[hy][hx - 1u], h0[hy][hx + 1u], h0[hy - 1u][hx], h0[hy + 1u][hx],
			h0[hy - 1u][hx - 1u], h0[hy - 1u][hx + 1u], h0[hy + 1u][hx - 1u], h0[hy + 1u][hx + 1u],
			thresh_x, thresh_z, thresh_d, rate);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	// Iteration 2: 18x18 -> 16x16 output tile.
	const bool in_bounds = (gid.x < params.width && gid.y < params.height);
	const uint hx1 = lid.x + 1u;
	const uint hy1 = lid.y + 1u;
	const float h_orig = h0[lid.y + 2u][lid.x + 2u];
	float h_out = h_orig;
	if (in_bounds && isfinite(h_orig)) {
		h_out = boil_erode_8_step(
			h1[hy1][hx1], h1[hy1][hx1 - 1u], h1[hy1][hx1 + 1u], h1[hy1 - 1u][hx1], h1[hy1 + 1u][hx1],
			h1[hy1 - 1u][hx1 - 1u], h1[hy1 - 1u][hx1 + 1u], h1[hy1 + 1u][hx1 - 1u], h1[hy1 + 1u][hx1 + 1u],
			thresh_x, thresh_z, thresh_d, rate);
	}
	if (in_bounds) { heights_out[gid.y * params.width + gid.x] = h_out; }
	const bool changed = in_bounds && isfinite(h_orig) && (as_type<uint>(h_out) != as_type<uint>(h_orig));
	boil_flush_tile_dirty(changed, gid, group_id, tid, simd_lane, params, tile_dirty, s_dirty_mask);
}

/// Parallel volumetric CSG subtraction of a batch of blast spheres across 8x8x8 SDF brick
/// threadgroups using cooperative shared-memory sphere tiling.
/// Host MUST dispatch grid_x/y/z rounded up to multiples of 8 with group = (8, 8, 8).
kernel void boil_sdf_carve_sphere_batch(
	device float *sdf_voxels [[buffer(0)]],
	device const float4 *spheres_xyzr [[buffer(1)]],
	constant BoilSdfCarveParams &params [[buffer(2)]],
	uint3 gid [[thread_position_in_grid]],
	uint3 lid [[thread_position_in_threadgroup]])
{
	threadgroup float4 s_spheres[kBoilSdfSphereTile];

	const bool in_bounds = (gid.x < params.dim_x && gid.y < params.dim_y && gid.z < params.dim_z);
	const uint tid = (lid.z << 6) | (lid.y << 3) | lid.x;
	const uint voxel_idx = (gid.z * params.dim_y + gid.y) * params.dim_x + gid.x;

	float d = in_bounds ? sdf_voxels[voxel_idx] : 0.0f;
	const float3 p = float3(
		params.origin_x + (float(gid.x) + 0.5f) * params.voxel_size,
		params.origin_y + (float(gid.y) + 0.5f) * params.voxel_size,
		params.origin_z + (float(gid.z) + 0.5f) * params.voxel_size);

	for (uint base = 0u; base < params.sphere_count; base += kBoilSdfSphereTile) {
		const uint batch = min(kBoilSdfSphereTile, params.sphere_count - base);
		if (tid < batch) {
			s_spheres[tid] = spheres_xyzr[base + tid];
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (in_bounds) {
			for (uint i = 0u; i < batch; ++i) {
				const float4 s = s_spheres[i];
				if (s.w > 0.0f) {
					const float d_tool = length(p - s.xyz) - s.w;
					d = max(d, -d_tool);
				}
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	if (in_bounds) {
		sdf_voxels[voxel_idx] = d;
	}
}

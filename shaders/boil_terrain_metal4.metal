// Boil Physics Engine — Layer 5B Native Metal 4 Terrain Shockwave, Erosion & Volumetric SDF Kernels
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
using namespace metal;

constant uint kBoilTerrainTileDim = 16u;
constant uint kBoilTerrainHaloDim = 18u;
constant uint kBoilTerrainTileThreads = kBoilTerrainTileDim * kBoilTerrainTileDim;
constant uint kBoilTerrainHaloElems = kBoilTerrainHaloDim * kBoilTerrainHaloDim;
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
	uint _pad0;
	float talus_slope;
	float erosion_rate;
	float cell_x;
	float cell_y;
	float cell_z;
	float _pad1;
	float _pad2;
	float _pad3;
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

/// Applies N simultaneous impact craters (bowl excavation, compaction scaling, ejecta rim)
/// across the full heightfield grid in parallel. Preserves NaN hole samples verbatim.
kernel void boil_terrain_shockwave_batch(
	device const float *heights_in [[buffer(0)]],
	device float *heights_out [[buffer(1)]],
	device const BoilGpuCraterCmd *craters [[buffer(2)]],
	constant BoilTerrainParams &params [[buffer(3)]],
	uint2 gid [[thread_position_in_grid]])
{
	if (gid.x >= params.width || gid.y >= params.height) {
		return;
	}
	const uint idx = gid.y * params.width + gid.x;
	const float h0 = heights_in[idx];
	if (!isfinite(h0)) {
		heights_out[idx] = h0;
		return;
	}

	const float fx = float(gid.x);
	const float fz = float(gid.y);
	float delta = 0.0f;

	for (uint i = 0u; i < params.crater_count; ++i) {
		const BoilGpuCraterCmd c = craters[i];
		const float r = max(c.radius_cells, 1.0e-4f);
		const float dx = fx - c.gx;
		const float dz = fz - c.gz;
		const float dist2 = dx * dx + dz * dz;
		const float outer_r = 1.5f * r;
		if (dist2 >= outer_r * outer_r) {
			continue;
		}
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

	heights_out[idx] = h0 + delta;
}

/// Parallel mass-conserving 8-neighbor thermal/talus erosion pass using an 18x18 threadgroup
/// halo tile (16x16 active threads + 1-cell border apron).
/// Pairwise symmetric flux guarantees zero net mass drift across all finite non-hole cells.
/// Host MUST dispatch grid_x/grid_y rounded up to multiples of 16 so cooperative loads complete.
kernel void boil_terrain_thermal_erosion(
	device const float *heights_in [[buffer(0)]],
	device float *heights_out [[buffer(1)]],
	constant BoilTerrainParams &params [[buffer(2)]],
	uint2 gid [[thread_position_in_grid]],
	uint2 lid [[thread_position_in_threadgroup]],
	uint2 group_id [[threadgroup_position_in_grid]])
{
	threadgroup float halo[kBoilTerrainHaloDim][kBoilTerrainHaloDim];

	const uint tid = lid.y * kBoilTerrainTileDim + lid.x;
	const int base_x = int(group_id.x * kBoilTerrainTileDim) - 1;
	const int base_y = int(group_id.y * kBoilTerrainTileDim) - 1;
	const int w_i = int(params.width);
	const int h_i = int(params.height);

	for (uint s = tid; s < kBoilTerrainHaloElems; s += kBoilTerrainTileThreads) {
		const uint ty = s / kBoilTerrainHaloDim;
		const uint tx = s - ty * kBoilTerrainHaloDim;
		const int sx = base_x + int(tx);
		const int sy = base_y + int(ty);
		if (sx >= 0 && sx < w_i && sy >= 0 && sy < h_i) {
			halo[ty][tx] = heights_in[uint(sy) * params.width + uint(sx)];
		} else {
			halo[ty][tx] = as_type<float>(0x7FC00000u); // quiet NaN sentinel blocks OOB flux
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (gid.x >= params.width || gid.y >= params.height) {
		return;
	}
	const uint out_idx = gid.y * params.width + gid.x;
	const int hx = int(lid.x) + 1;
	const int hy = int(lid.y) + 1;
	const float h_c = halo[hy][hx];
	if (!isfinite(h_c)) {
		heights_out[out_idx] = h_c;
		return;
	}

	const float inv_cy = 1.0f / params.cell_y;
	const float thresh_x = params.talus_slope * (params.cell_x * inv_cy);
	const float thresh_z = params.talus_slope * (params.cell_z * inv_cy);
	const float thresh_d = params.talus_slope * (sqrt(params.cell_x * params.cell_x + params.cell_z * params.cell_z) * inv_cy);
	const float rate = params.erosion_rate;

	float delta = 0.0f;
	const int ox[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
	const int oz[8] = {0, 0, -1, 1, -1, -1, 1, 1};
	const float th[8] = {thresh_x, thresh_x, thresh_z, thresh_z, thresh_d, thresh_d, thresh_d, thresh_d};

	for (uint n = 0u; n < 8u; ++n) {
		const float h_n = halo[hy + oz[n]][hx + ox[n]];
		if (!isfinite(h_n)) {
			continue;
		}
		const float dh = h_c - h_n;
		const float excess = fabs(dh) - th[n];
		if (excess > 0.0f) {
			const float flow = rate * excess;
			delta += (dh < 0.0f) ? flow : -flow;
		}
	}

	heights_out[out_idx] = h_c + delta;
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

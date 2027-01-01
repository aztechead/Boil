// Boil Physics Engine — Layer 5 Metal 4 FP16 + Threadgroup-Halo 3D Water Kernels
// SPDX-License-Identifier: MIT

#include <metal_stdlib>

using namespace metal;

// Threadgroup 8x8x4 (256 threads) + 1-cell face halo -> 10x10x6 SRAM tile (4.8 KB half4 / 1.2 KB half).
// SLC footprint: 64^3 = 5.5 MB; 128x64x128 = 22.0 MB.
constant uint kTileX = 8u;
constant uint kTileY = 8u;
constant uint kTileZ = 4u;
constant uint kHaloX = kTileX + 2u;
constant uint kHaloY = kTileY + 2u;
constant uint kHaloZ = kTileZ + 2u;
constant half kMaxVelHalf = half(64.0h);
constant half kMaxPressureHalf = half(256.0h);

struct alignas(16) BoilWaterParams {
	uint dim_x;
	uint dim_y;
	uint dim_z;
	float dt;
	float inv_cell_x;
	float inv_cell_y;
	float inv_cell_z;
	float damping;
	float buoyancy_accel;
	float scale_x;
	float scale_y;
	float scale_z;
};

static_assert(sizeof(BoilWaterParams) == 48u, "BoilWaterParams must be 48 bytes");
static_assert(alignof(BoilWaterParams) == 16u, "BoilWaterParams must be 16-byte aligned");

inline uint water_idx(uint x, uint y, uint z, uint dim_x, uint dim_y) {
	return (z * dim_y + y) * dim_x + x;
}

inline half4 clamp_vel(half4 v) {
	v.xyz = clamp(v.xyz, half3(-kMaxVelHalf), half3(kMaxVelHalf));
	return v;
}

inline half4 sample_vel_clamped(
	device const half4 *vel_in,
	int x,
	int y,
	int z,
	constant BoilWaterParams &params)
{
	const uint cx = uint(clamp(x, 0, int(params.dim_x) - 1));
	const uint cy = uint(clamp(y, 0, int(params.dim_y) - 1));
	const uint cz = uint(clamp(z, 0, int(params.dim_z) - 1));
	half4 v = vel_in[water_idx(cx, cy, cz, params.dim_x, params.dim_y)];
	// No-through-wall boundary on closed sides and floor; open free surface at top (y >= dim_y).
	if (x < 0 || x >= int(params.dim_x)) { v.x = half(0.0h); }
	if (y < 0) { v.y = half(0.0h); }
	if (z < 0 || z >= int(params.dim_z)) { v.z = half(0.0h); }
	return v;
}

inline half sample_pressure_clamped(
	device const half *p_in,
	int x,
	int y,
	int z,
	constant BoilWaterParams &params)
{
	// Open atmospheric free surface at top (Dirichlet p = 0); Neumann dp/dn = 0 at walls/floor.
	if (y >= int(params.dim_y)) { return half(0.0h); }
	const uint cx = uint(clamp(x, 0, int(params.dim_x) - 1));
	const uint cy = uint(clamp(y, 0, int(params.dim_y) - 1));
	const uint cz = uint(clamp(z, 0, int(params.dim_z) - 1));
	return p_in[water_idx(cx, cy, cz, params.dim_x, params.dim_y)];
}

inline half4 trilinear_sample_vel(
	device const half4 *vel_in,
	float3 pos,
	constant BoilWaterParams &params)
{
	const float3 max_p = float3(float(params.dim_x - 1u), float(params.dim_y - 1u), float(params.dim_z - 1u));
	const float3 p = clamp(pos, float3(0.0f), max_p);
	const uint x0 = uint(floor(p.x)), y0 = uint(floor(p.y)), z0 = uint(floor(p.z));
	const uint x1 = min(x0 + 1u, params.dim_x - 1u), y1 = min(y0 + 1u, params.dim_y - 1u), z1 = min(z0 + 1u, params.dim_z - 1u);
	const half fx = half(p.x - float(x0)), fy = half(p.y - float(y0)), fz = half(p.z - float(z0));
	const half4 c00 = mix(vel_in[water_idx(x0, y0, z0, params.dim_x, params.dim_y)], vel_in[water_idx(x1, y0, z0, params.dim_x, params.dim_y)], fx);
	const half4 c10 = mix(vel_in[water_idx(x0, y1, z0, params.dim_x, params.dim_y)], vel_in[water_idx(x1, y1, z0, params.dim_x, params.dim_y)], fx);
	const half4 c01 = mix(vel_in[water_idx(x0, y0, z1, params.dim_x, params.dim_y)], vel_in[water_idx(x1, y0, z1, params.dim_x, params.dim_y)], fx);
	const half4 c11 = mix(vel_in[water_idx(x0, y1, z1, params.dim_x, params.dim_y)], vel_in[water_idx(x1, y1, z1, params.dim_x, params.dim_y)], fx);
	return mix(mix(c00, c10, fy), mix(c01, c11, fy), fz);
}

// Kernel 1: Semi-Lagrangian FP16 velocity advection with scalar buoyancy forcing (vel.w).
kernel void boil_water3d_advect_fp16(
	device const half4 *vel_in [[buffer(0)]],
	device half4 *vel_out [[buffer(1)]],
	constant BoilWaterParams &params [[buffer(2)]],
	uint3 gid [[thread_position_in_grid]])
{
	if (gid.x >= params.dim_x || gid.y >= params.dim_y || gid.z >= params.dim_z) { return; }
	const uint idx = water_idx(gid.x, gid.y, gid.z, params.dim_x, params.dim_y);
	const float3 back_pos = float3(gid) - float3(vel_in[idx].xyz) * (params.dt * float3(params.inv_cell_x, params.inv_cell_y, params.inv_cell_z));
	half4 v_next = trilinear_sample_vel(vel_in, back_pos, params);
	v_next.y += half(params.buoyancy_accel * params.dt) * v_next.w;
	v_next = clamp_vel(v_next * half(params.damping));
	if (gid.x == 0u || gid.x + 1u == params.dim_x) { v_next.x = half(0.0h); }
	if (gid.y == 0u) { v_next.y = half(0.0h); }
	if (gid.z == 0u || gid.z + 1u == params.dim_z) { v_next.z = half(0.0h); }
	vel_out[idx] = v_next;
}

// Kernel 2: Computes scaled velocity divergence 0.5 * ((u_R-u_L) + (v_U-v_D) + (w_F-w_B))
// using a 3D threadgroup halo tile (8x8x4 core + 1-cell face halos).
// Scaling by cell_size cancels h^2 in Poisson Jacobi and prevents FP16 overflow/underflow.
kernel void boil_water3d_divergence_fp16(
	device const half4 *vel_in [[buffer(0)]],
	device half *div_out [[buffer(1)]],
	constant BoilWaterParams &params [[buffer(2)]],
	uint3 gid [[thread_position_in_grid]],
	uint3 lid [[thread_position_in_threadgroup]],
	uint3 tg_dim [[threads_per_threadgroup]])
{
	threadgroup half4 tile[kHaloZ][kHaloY][kHaloX];

	const int ix = int(gid.x), iy = int(gid.y), iz = int(gid.z);
	const uint tx = lid.x + 1u, ty = lid.y + 1u, tz = lid.z + 1u;
	tile[tz][ty][tx] = sample_vel_clamped(vel_in, ix, iy, iz, params);
	if (lid.x == 0u) { tile[tz][ty][0u] = sample_vel_clamped(vel_in, ix - 1, iy, iz, params); }
	if (lid.x + 1u == tg_dim.x) { tile[tz][ty][tx + 1u] = sample_vel_clamped(vel_in, ix + 1, iy, iz, params); }
	if (lid.y == 0u) { tile[tz][0u][tx] = sample_vel_clamped(vel_in, ix, iy - 1, iz, params); }
	if (lid.y + 1u == tg_dim.y) { tile[tz][ty + 1u][tx] = sample_vel_clamped(vel_in, ix, iy + 1, iz, params); }
	if (lid.z == 0u) { tile[0u][ty][tx] = sample_vel_clamped(vel_in, ix, iy, iz - 1, params); }
	if (lid.z + 1u == tg_dim.z) { tile[tz + 1u][ty][tx] = sample_vel_clamped(vel_in, ix, iy, iz + 1, params); }
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (gid.x >= params.dim_x || gid.y >= params.dim_y || gid.z >= params.dim_z) { return; }
	const half du = (tile[tz][ty][tx + 1u].x - tile[tz][ty][tx].x) * half(params.scale_x);
	const half dv = (tile[tz][ty + 1u][tx].y - tile[tz][ty][tx].y) * half(params.scale_y);
	const half dw = (tile[tz + 1u][ty][tx].z - tile[tz][ty][tx].z) * half(params.scale_z);
	div_out[water_idx(gid.x, gid.y, gid.z, params.dim_x, params.dim_y)] = du + dv + dw;
}

// Kernel 3: Ping-pong FP16 Jacobi Poisson pressure solve (nabla^2 p = div)
// staged in a 1.7 KB threadgroup halo tile with 3 in-SRAM red-black sweeps per dispatch.
kernel void boil_water3d_jacobi_pressure_fp16(
	device const half *p_in [[buffer(0)]],
	device const half *div_in [[buffer(1)]],
	device half *p_out [[buffer(2)]],
	constant BoilWaterParams &params [[buffer(3)]],
	uint3 gid [[thread_position_in_grid]],
	uint3 lid [[thread_position_in_threadgroup]],
	uint3 tg_dim [[threads_per_threadgroup]])
{
	threadgroup half p_tile[kHaloZ][kHaloY][kHaloX];

	const int ix = int(gid.x), iy = int(gid.y), iz = int(gid.z);
	const uint tx = lid.x + 1u, ty = lid.y + 1u, tz = lid.z + 1u;
	const bool in_bounds = (gid.x < params.dim_x && gid.y < params.dim_y && gid.z < params.dim_z);

	p_tile[tz][ty][tx] = sample_pressure_clamped(p_in, ix, iy, iz, params);
	if (lid.x == 0u) { p_tile[tz][ty][0u] = sample_pressure_clamped(p_in, ix - 1, iy, iz, params); }
	if (lid.x + 1u == tg_dim.x) { p_tile[tz][ty][tx + 1u] = sample_pressure_clamped(p_in, ix + 1, iy, iz, params); }
	if (lid.y == 0u) { p_tile[tz][0u][tx] = sample_pressure_clamped(p_in, ix, iy - 1, iz, params); }
	if (lid.y + 1u == tg_dim.y) { p_tile[tz][ty + 1u][tx] = sample_pressure_clamped(p_in, ix, iy + 1, iz, params); }
	if (lid.z == 0u) { p_tile[0u][ty][tx] = sample_pressure_clamped(p_in, ix, iy, iz - 1, params); }
	if (lid.z + 1u == tg_dim.z) { p_tile[tz + 1u][ty][tx] = sample_pressure_clamped(p_in, ix, iy, iz + 1, params); }
	const half div_c = in_bounds ? div_in[water_idx(gid.x, gid.y, gid.z, params.dim_x, params.dim_y)] : half(0.0h);
	const uint parity = (lid.x + lid.y + lid.z) & 1u;
	const half omega = half(1.25h);
	const half wx2 = half(params.scale_x * params.scale_x);
	const half wy2 = half(params.scale_y * params.scale_y);
	const half wz2 = half(params.scale_z * params.scale_z);
	const half inv_diag = half(1.0h) / max(half(2.0h) * (wx2 + wy2 + wz2), half(1.0e-4h));

	// 3 in-SRAM Schwarz red-black SOR sub-sweeps reuse the halo tile with zero extra SLC traffic.
	for (uint sub = 0u; sub < 3u; ++sub) {
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (in_bounds && parity == 0u) {
			const half p_sum =
				wx2 * (p_tile[tz][ty][tx - 1u] + p_tile[tz][ty][tx + 1u]) +
				wy2 * (p_tile[tz][ty - 1u][tx] + p_tile[tz][ty + 1u][tx]) +
				wz2 * (p_tile[tz - 1u][ty][tx] + p_tile[tz + 1u][ty][tx]);
			const half p_gs = (p_sum - div_c) * inv_diag;
			p_tile[tz][ty][tx] = clamp(mix(p_tile[tz][ty][tx], p_gs, omega), half(-kMaxPressureHalf), half(kMaxPressureHalf));
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (in_bounds && parity == 1u) {
			const half p_sum =
				wx2 * (p_tile[tz][ty][tx - 1u] + p_tile[tz][ty][tx + 1u]) +
				wy2 * (p_tile[tz][ty - 1u][tx] + p_tile[tz][ty + 1u][tx]) +
				wz2 * (p_tile[tz - 1u][ty][tx] + p_tile[tz + 1u][ty][tx]);
			const half p_gs = (p_sum - div_c) * inv_diag;
			p_tile[tz][ty][tx] = clamp(mix(p_tile[tz][ty][tx], p_gs, omega), half(-kMaxPressureHalf), half(kMaxPressureHalf));
		}
	}

	if (in_bounds) {
		p_out[water_idx(gid.x, gid.y, gid.z, params.dim_x, params.dim_y)] = p_tile[tz][ty][tx];
	}
}

// Kernel 4: Subtracts pressure gradient (u <- u - grad p) using a threadgroup pressure halo tile,
// enforcing divergence-free incompressible flow and closed-wall boundary conditions.
kernel void boil_water3d_project_fp16(
	device const half4 *vel_in [[buffer(0)]],
	device const half *p_in [[buffer(1)]],
	device half4 *vel_out [[buffer(2)]],
	constant BoilWaterParams &params [[buffer(3)]],
	uint3 gid [[thread_position_in_grid]],
	uint3 lid [[thread_position_in_threadgroup]],
	uint3 tg_dim [[threads_per_threadgroup]])
{
	threadgroup half p_tile[kHaloZ][kHaloY][kHaloX];

	const int ix = int(gid.x);
	const int iy = int(gid.y);
	const int iz = int(gid.z);
	const uint tx = lid.x + 1u;
	const uint ty = lid.y + 1u;
	const uint tz = lid.z + 1u;

	p_tile[tz][ty][tx] = sample_pressure_clamped(p_in, ix, iy, iz, params);
	if (lid.x == 0u) { p_tile[tz][ty][0u] = sample_pressure_clamped(p_in, ix - 1, iy, iz, params); }
	if (lid.x + 1u == tg_dim.x) { p_tile[tz][ty][tx + 1u] = sample_pressure_clamped(p_in, ix + 1, iy, iz, params); }
	if (lid.y == 0u) { p_tile[tz][0u][tx] = sample_pressure_clamped(p_in, ix, iy - 1, iz, params); }
	if (lid.y + 1u == tg_dim.y) { p_tile[tz][ty + 1u][tx] = sample_pressure_clamped(p_in, ix, iy + 1, iz, params); }
	if (lid.z == 0u) { p_tile[0u][ty][tx] = sample_pressure_clamped(p_in, ix, iy, iz - 1, params); }
	if (lid.z + 1u == tg_dim.z) { p_tile[tz + 1u][ty][tx] = sample_pressure_clamped(p_in, ix, iy, iz + 1, params); }

	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (gid.x >= params.dim_x || gid.y >= params.dim_y || gid.z >= params.dim_z) {
		return;
	}

	const uint idx = water_idx(gid.x, gid.y, gid.z, params.dim_x, params.dim_y);
	half4 v = vel_in[idx];
	const half3 grad_p = half3(
		(p_tile[tz][ty][tx] - p_tile[tz][ty][tx - 1u]) * half(params.scale_x),
		(p_tile[tz][ty][tx] - p_tile[tz][ty - 1u][tx]) * half(params.scale_y),
		(p_tile[tz][ty][tx] - p_tile[tz - 1u][ty][tx]) * half(params.scale_z));
	v.xyz -= grad_p;
	v = clamp_vel(v);

	if (gid.x == 0u || gid.x + 1u == params.dim_x) { v.x = half(0.0h); }
	if (gid.y == 0u) { v.y = half(0.0h); }
	if (gid.z == 0u || gid.z + 1u == params.dim_z) { v.z = half(0.0h); }
	vel_out[idx] = v;
}

// Boil Physics Engine — Layer 5D Native Metal 3.2/4 FP16 3D Atmosphere & Wake Compute
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
#include "boil_common.h"

using namespace metal;

// 64-byte dispatch constants mirrored bit-for-bit in boil::fluid::AirWakeGrid / AirSolver.
struct BOIL_SHADER_ALIGN(16) BoilAirParams {
	boil_u32 nx, ny, nz, jacobi_iter;
	boil_f32 dt, inv_dx, vorticity_eps, damping;
	boil_f32 viscosity, max_speed, time_sec, gust_strength;
	boil_f32 ambient_vx, ambient_vy, ambient_vz, gust_freq;
};
BOIL_STATIC_ASSERT(sizeof(BoilAirParams) == 64, "BoilAirParams must be exactly 64 bytes");
BOIL_STATIC_ASSERT(alignof(BoilAirParams) == 16, "BoilAirParams must be 16-byte aligned");

constant float kAirMaxPressure = 4096.0f;

inline uint boil_air_idx(uint x, uint y, uint z, uint nx, uint ny) {
	return (z * ny + y) * nx + x;
}

inline bool boil_air_is_border_u(uint3 gid, uint nx, uint ny, uint nz) {
	return (gid.x == 0u || gid.x + 1u == nx ||
	        gid.y == 0u || gid.y + 1u == ny ||
	        gid.z == 0u || gid.z + 1u == nz);
}

inline bool boil_air_is_border_i(int x, int y, int z, uint nx, uint ny, uint nz) {
	return (x <= 0 || x >= int(nx) - 1 ||
	        y <= 0 || y >= int(ny) - 1 ||
	        z <= 0 || z >= int(nz) - 1);
}

// Open-boundary zero-Dirichlet loader: perturbation vanishes at/outside outer domain faces.
inline half3 boil_air_load_open(device const half4 *field, int x, int y, int z, uint nx, uint ny, uint nz) {
	if (boil_air_is_border_i(x, y, z, nx, ny, nz)) {
		return half3(0.0h);
	}
	const half3 v = field[boil_air_idx(uint(x), uint(y), uint(z), nx, ny)].xyz;
	return (isfinite(v.x) && isfinite(v.y) && isfinite(v.z)) ? v : half3(0.0h);
}

inline float boil_air_load_p_open(device const half *p_field, int x, int y, int z, uint nx, uint ny, uint nz) {
	if (boil_air_is_border_i(x, y, z, nx, ny, nz)) {
		return 0.0f;
	}
	const float p = float(p_field[boil_air_idx(uint(x), uint(y), uint(z), nx, ny)]);
	return isfinite(p) ? p : 0.0f;
}

inline half3 boil_air_sample_trilinear_open(device const half4 *field, float3 pos, uint nx, uint ny, uint nz) {
	if (pos.x < -1.0f || pos.y < -1.0f || pos.z < -1.0f ||
	    pos.x > float(nx) || pos.y > float(ny) || pos.z > float(nz)) {
		return half3(0.0h);
	}
	const int3 p0 = int3(floor(pos));
	const half3 t = half3(pos - float3(p0));

	const half3 c000 = boil_air_load_open(field, p0.x, p0.y, p0.z, nx, ny, nz);
	const half3 c100 = boil_air_load_open(field, p0.x + 1, p0.y, p0.z, nx, ny, nz);
	const half3 c010 = boil_air_load_open(field, p0.x, p0.y + 1, p0.z, nx, ny, nz);
	const half3 c110 = boil_air_load_open(field, p0.x + 1, p0.y + 1, p0.z, nx, ny, nz);
	const half3 c001 = boil_air_load_open(field, p0.x, p0.y, p0.z + 1, nx, ny, nz);
	const half3 c101 = boil_air_load_open(field, p0.x + 1, p0.y, p0.z + 1, nx, ny, nz);
	const half3 c011 = boil_air_load_open(field, p0.x, p0.y + 1, p0.z + 1, nx, ny, nz);
	const half3 c111 = boil_air_load_open(field, p0.x + 1, p0.y + 1, p0.z + 1, nx, ny, nz);

	const half3 y0 = mix(mix(c000, c100, t.x), mix(c010, c110, t.x), t.y);
	const half3 y1 = mix(mix(c001, c101, t.x), mix(c011, c111, t.x), t.y);
	return mix(y0, y1, t.z);
}

inline float3 boil_air_compute_curl(device const half4 *field, int3 c, uint nx, uint ny, uint nz, float half_inv_dx) {
	const float3 vx_p = float3(boil_air_load_open(field, c.x + 1, c.y, c.z, nx, ny, nz));
	const float3 vx_m = float3(boil_air_load_open(field, c.x - 1, c.y, c.z, nx, ny, nz));
	const float3 vy_p = float3(boil_air_load_open(field, c.x, c.y + 1, c.z, nx, ny, nz));
	const float3 vy_m = float3(boil_air_load_open(field, c.x, c.y - 1, c.z, nx, ny, nz));
	const float3 vz_p = float3(boil_air_load_open(field, c.x, c.y, c.z + 1, nx, ny, nz));
	const float3 vz_m = float3(boil_air_load_open(field, c.x, c.y, c.z - 1, nx, ny, nz));
	return float3(
		(vy_p.z - vy_m.z) - (vz_p.y - vz_m.y),
		(vz_p.x - vz_m.x) - (vx_p.z - vx_m.z),
		(vx_p.y - vx_m.y) - (vy_p.x - vy_m.x)) * half_inv_dx;
}

inline float boil_air_sponge_damp(uint3 gid, uint nx, uint ny, uint nz, float base_damp, float dt) {
	const uint dist = min(
		min(gid.x, (nx - 1u) - gid.x),
		min(min(gid.y, (ny - 1u) - gid.y), min(gid.z, (nz - 1u) - gid.z)));
	if (dist == 0u) {
		return 0.0f;
	}
	const uint min_dim = min(nx, min(ny, nz));
	const uint sponge_w = (min_dim > 4u) ? min(3u, (min_dim - 2u) / 4u) : 0u;
	if (sponge_w > 0u && dist <= sponge_w) {
		const float sigma = float(sponge_w + 1u - dist) / float(sponge_w + 1u);
		return base_damp * exp(-3.0f * sigma * sigma * max(dt, 0.0f));
	}
	return base_damp;
}

inline float3 boil_air_clamp_vel(float3 v, float max_speed) {
	const float speed_sq = dot(v, v);
	const float max_s = max(max_speed, 1.0f);
	if (!isfinite(speed_sq)) {
		return float3(0.0f);
	}
	if (speed_sq > max_s * max_s) {
		return v * (max_s / sqrt(speed_sq));
	}
	return v;
}

// Kernel 1: Operator-split explicit viscosity diffusion pass (open zero-Dirichlet faces).
kernel void boil_air3d_diffuse_fp16(
	device const half4 *vel_in [[buffer(0)]],
	device half4 *vel_out [[buffer(1)]],
	constant BoilAirParams &params [[buffer(2)]],
	uint3 gid [[thread_position_in_grid]])
{
	if (gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz) {
		return;
	}
	const uint out_idx = boil_air_idx(gid.x, gid.y, gid.z, params.nx, params.ny);
	if (boil_air_is_border_u(gid, params.nx, params.ny, params.nz)) {
		vel_out[out_idx] = half4(0.0h);
		return;
	}
	const int3 c = int3(int(gid.x), int(gid.y), int(gid.z));
	const float3 vc = float3(boil_air_load_open(vel_in, c.x, c.y, c.z, params.nx, params.ny, params.nz));
	const float3 sum =
		float3(boil_air_load_open(vel_in, c.x + 1, c.y, c.z, params.nx, params.ny, params.nz)) +
		float3(boil_air_load_open(vel_in, c.x - 1, c.y, c.z, params.nx, params.ny, params.nz)) +
		float3(boil_air_load_open(vel_in, c.x, c.y + 1, c.z, params.nx, params.ny, params.nz)) +
		float3(boil_air_load_open(vel_in, c.x, c.y - 1, c.z, params.nx, params.ny, params.nz)) +
		float3(boil_air_load_open(vel_in, c.x, c.y, c.z + 1, params.nx, params.ny, params.nz)) +
		float3(boil_air_load_open(vel_in, c.x, c.y, c.z - 1, params.nx, params.ny, params.nz));
	const float lap_scale = clamp(params.viscosity * params.dt * params.inv_dx * params.inv_dx, 0.0f, 0.16f);
	const float3 v_next = boil_air_clamp_vel(vc + (sum - 6.0f * vc) * lap_scale, params.max_speed);
	vel_out[out_idx] = half4(half3(v_next), 0.0h);
}

// Kernel 2: Semi-Lagrangian advection + fresh-curl Fedkiw vorticity confinement + open sponge damping.
// Computes curl fresh from vel_in.xyz (never reads stale .w) for exact CPU/GPU parity.
kernel void boil_air3d_vorticity_advect_fp16(
	device const half4 *vel_in [[buffer(0)]],
	device half4 *vel_out [[buffer(1)]],
	constant BoilAirParams &params [[buffer(2)]],
	uint3 gid [[thread_position_in_grid]])
{
	if (gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz) {
		return;
	}
	const uint out_idx = boil_air_idx(gid.x, gid.y, gid.z, params.nx, params.ny);
	if (boil_air_is_border_u(gid, params.nx, params.ny, params.nz)) {
		vel_out[out_idx] = half4(0.0h);
		return;
	}

	const int3 c = int3(int(gid.x), int(gid.y), int(gid.z));
	const float3 vc = float3(boil_air_load_open(vel_in, c.x, c.y, c.z, params.nx, params.ny, params.nz));
	const float3 transport = float3(params.ambient_vx, params.ambient_vy, params.ambient_vz) + vc;
	const float3 back_pos = float3(gid) - transport * (params.dt * params.inv_dx);
	float3 v_next = float3(boil_air_sample_trilinear_open(vel_in, back_pos, params.nx, params.ny, params.nz));

	const float half_inv_dx = 0.5f * params.inv_dx;
	const float3 omega = boil_air_compute_curl(vel_in, c, params.nx, params.ny, params.nz, half_inv_dx);
	const float omega_mag = length(omega);
	if (params.vorticity_eps > 0.0f && omega_mag > 1.0e-4f) {
		const float3 grad = float3(
			length(boil_air_compute_curl(vel_in, c + int3(1, 0, 0), params.nx, params.ny, params.nz, half_inv_dx)) -
				length(boil_air_compute_curl(vel_in, c - int3(1, 0, 0), params.nx, params.ny, params.nz, half_inv_dx)),
			length(boil_air_compute_curl(vel_in, c + int3(0, 1, 0), params.nx, params.ny, params.nz, half_inv_dx)) -
				length(boil_air_compute_curl(vel_in, c - int3(0, 1, 0), params.nx, params.ny, params.nz, half_inv_dx)),
			length(boil_air_compute_curl(vel_in, c + int3(0, 0, 1), params.nx, params.ny, params.nz, half_inv_dx)) -
				length(boil_air_compute_curl(vel_in, c - int3(0, 0, 1), params.nx, params.ny, params.nz, half_inv_dx)));
		const float grad_len = length(grad);
		if (grad_len > 1.0e-5f) {
			const float dx = 1.0f / max(params.inv_dx, 1.0e-5f);
			v_next += cross(grad / grad_len, omega) * (params.vorticity_eps * dx * params.dt);
		}
	}

	const float base_damp = exp(-max(params.damping, 0.0f) * max(params.dt, 0.0f));
	v_next *= boil_air_sponge_damp(gid, params.nx, params.ny, params.nz, base_damp, params.dt);
	v_next = boil_air_clamp_vel(v_next, params.max_speed);

	const float out_w = isfinite(omega_mag) ? min(omega_mag, 60000.0f) : 0.0f;
	vel_out[out_idx] = half4(half3(v_next), half(out_w));
}

// Kernel 3: Central-difference divergence div = 0.5 * (u(x+1)-u(x-1) + v(y+1)-v(y-1) + w(z+1)-w(z-1)).
kernel void boil_air3d_divergence_fp16(
	device const half4 *vel_in [[buffer(0)]],
	device half *div_out [[buffer(1)]],
	constant BoilAirParams &params [[buffer(2)]],
	uint3 gid [[thread_position_in_grid]])
{
	if (gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz) {
		return;
	}
	const uint out_idx = boil_air_idx(gid.x, gid.y, gid.z, params.nx, params.ny);
	if (boil_air_is_border_u(gid, params.nx, params.ny, params.nz)) {
		div_out[out_idx] = 0.0h;
		return;
	}
	const int3 c = int3(int(gid.x), int(gid.y), int(gid.z));
	const float d = 0.5f * (
		(float(boil_air_load_open(vel_in, c.x + 1, c.y, c.z, params.nx, params.ny, params.nz).x) -
		 float(boil_air_load_open(vel_in, c.x - 1, c.y, c.z, params.nx, params.ny, params.nz).x)) +
		(float(boil_air_load_open(vel_in, c.x, c.y + 1, c.z, params.nx, params.ny, params.nz).y) -
		 float(boil_air_load_open(vel_in, c.x, c.y - 1, c.z, params.nx, params.ny, params.nz).y)) +
		(float(boil_air_load_open(vel_in, c.x, c.y, c.z + 1, params.nx, params.ny, params.nz).z) -
		 float(boil_air_load_open(vel_in, c.x, c.y, c.z - 1, params.nx, params.ny, params.nz).z)));
	div_out[out_idx] = half(isfinite(d) ? clamp(d, -kAirMaxPressure, kAirMaxPressure) : 0.0f);
}

// Kernel 4: 2h-consistent Jacobi Poisson solve (open-boundary p = 0 at outer faces; jacobi_iter == 0 starts from 0).
kernel void boil_air3d_jacobi_pressure_fp16(
	device const half *p_in [[buffer(0)]],
	device const half *div_in [[buffer(1)]],
	device half *p_out [[buffer(2)]],
	constant BoilAirParams &params [[buffer(3)]],
	uint3 gid [[thread_position_in_grid]])
{
	if (gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz) {
		return;
	}
	const uint out_idx = boil_air_idx(gid.x, gid.y, gid.z, params.nx, params.ny);
	if (boil_air_is_border_u(gid, params.nx, params.ny, params.nz)) {
		p_out[out_idx] = 0.0h;
		return;
	}
	const float div_c = float(div_in[out_idx]);
	float p_sum = 0.0f;
	if (params.jacobi_iter != 0u) {
		const int3 c = int3(int(gid.x), int(gid.y), int(gid.z));
		p_sum =
			boil_air_load_p_open(p_in, c.x + 2, c.y, c.z, params.nx, params.ny, params.nz) +
			boil_air_load_p_open(p_in, c.x - 2, c.y, c.z, params.nx, params.ny, params.nz) +
			boil_air_load_p_open(p_in, c.x, c.y + 2, c.z, params.nx, params.ny, params.nz) +
			boil_air_load_p_open(p_in, c.x, c.y - 2, c.z, params.nx, params.ny, params.nz) +
			boil_air_load_p_open(p_in, c.x, c.y, c.z + 2, params.nx, params.ny, params.nz) +
			boil_air_load_p_open(p_in, c.x, c.y, c.z - 2, params.nx, params.ny, params.nz);
	}
	const float p_next = (p_sum - 4.0f * div_c) * (1.0f / 6.0f);
	p_out[out_idx] = half(isfinite(p_next) ? clamp(p_next, -kAirMaxPressure, kAirMaxPressure) : 0.0f);
}

// Kernel 5: Subtracts 0.5 * grad(p) to enforce divergence-free interior velocity with u_border = 0.
kernel void boil_air3d_project_fp16(
	device const half4 *vel_in [[buffer(0)]],
	device const half *p_in [[buffer(1)]],
	device half4 *vel_out [[buffer(2)]],
	constant BoilAirParams &params [[buffer(3)]],
	uint3 gid [[thread_position_in_grid]])
{
	if (gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz) {
		return;
	}
	const uint out_idx = boil_air_idx(gid.x, gid.y, gid.z, params.nx, params.ny);
	if (boil_air_is_border_u(gid, params.nx, params.ny, params.nz)) {
		vel_out[out_idx] = half4(0.0h);
		return;
	}
	const int3 c = int3(int(gid.x), int(gid.y), int(gid.z));
	const float3 grad_p = float3(
		boil_air_load_p_open(p_in, c.x + 1, c.y, c.z, params.nx, params.ny, params.nz) -
			boil_air_load_p_open(p_in, c.x - 1, c.y, c.z, params.nx, params.ny, params.nz),
		boil_air_load_p_open(p_in, c.x, c.y + 1, c.z, params.nx, params.ny, params.nz) -
			boil_air_load_p_open(p_in, c.x, c.y - 1, c.z, params.nx, params.ny, params.nz),
		boil_air_load_p_open(p_in, c.x, c.y, c.z + 1, params.nx, params.ny, params.nz) -
			boil_air_load_p_open(p_in, c.x, c.y, c.z - 1, params.nx, params.ny, params.nz));
	const float3 vc = float3(boil_air_load_open(vel_in, c.x, c.y, c.z, params.nx, params.ny, params.nz));
	const float3 v_next = boil_air_clamp_vel(vc - 0.5f * grad_p, params.max_speed);
	vel_out[out_idx] = half4(half3(v_next), 0.0h);
}

// Kernel 6: Refreshes .w with exact |curl(vel_in)| from the final velocity field.
kernel void boil_air3d_curl_fp16(
	device const half4 *vel_in [[buffer(0)]],
	device half4 *vel_out [[buffer(1)]],
	constant BoilAirParams &params [[buffer(2)]],
	uint3 gid [[thread_position_in_grid]])
{
	if (gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz) {
		return;
	}
	const uint out_idx = boil_air_idx(gid.x, gid.y, gid.z, params.nx, params.ny);
	if (boil_air_is_border_u(gid, params.nx, params.ny, params.nz)) {
		vel_out[out_idx] = half4(0.0h);
		return;
	}
	const int3 c = int3(int(gid.x), int(gid.y), int(gid.z));
	const half3 vc = boil_air_load_open(vel_in, c.x, c.y, c.z, params.nx, params.ny, params.nz);
	const float omega_mag = length(boil_air_compute_curl(vel_in, c, params.nx, params.ny, params.nz, 0.5f * params.inv_dx));
	const float out_w = isfinite(omega_mag) ? min(omega_mag, 60000.0f) : 0.0f;
	vel_out[out_idx] = half4(vc, half(out_w));
}

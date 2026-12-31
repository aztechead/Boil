// Boil Physics Engine — Layer 5D Native Metal 3.2/4 FP16 3D Atmosphere & Wake Compute
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
#include "boil_common.h"

using namespace metal;

// 64-byte dispatch constants mirrored bit-for-bit in boil::fluid::AirSolver.
struct BOIL_SHADER_ALIGN(16) BoilAirParams {
	boil_u32 nx, ny, nz, _pad0;
	boil_f32 dt, inv_dx, vorticity_eps, damping;
	boil_f32 viscosity, max_speed, time_sec, gust_strength;
	boil_f32 ambient_vx, ambient_vy, ambient_vz, gust_freq;
};
BOIL_STATIC_ASSERT(sizeof(BoilAirParams) == 64, "BoilAirParams must be exactly 64 bytes");
BOIL_STATIC_ASSERT(alignof(BoilAirParams) == 16, "BoilAirParams must be 16-byte aligned");

inline uint boil_air_idx(uint x, uint y, uint z, uint nx, uint ny) {
	return (z * ny + y) * nx + x;
}

inline half3 boil_air_load(device const half4 *field, int x, int y, int z, uint nx, uint ny, uint nz) {
	const uint cx = uint(clamp(x, 0, int(nx) - 1));
	const uint cy = uint(clamp(y, 0, int(ny) - 1));
	const uint cz = uint(clamp(z, 0, int(nz) - 1));
	const half3 v = field[boil_air_idx(cx, cy, cz, nx, ny)].xyz;
	return (isfinite(v.x) && isfinite(v.y) && isfinite(v.z)) ? v : half3(0.0h);
}

inline half3 boil_air_sample_trilinear(device const half4 *field, float3 pos, uint nx, uint ny, uint nz) {
	const float3 hi = float3(float(nx - 1u), float(ny - 1u), float(nz - 1u));
	const float3 p = clamp(pos, float3(0.0f), hi);
	const int3 p0 = int3(floor(p));
	const int3 p1 = min(p0 + int3(1), int3(int(nx) - 1, int(ny) - 1, int(nz) - 1));
	const half3 t = half3(p - float3(p0));

	const half3 c000 = boil_air_load(field, p0.x, p0.y, p0.z, nx, ny, nz);
	const half3 c100 = boil_air_load(field, p1.x, p0.y, p0.z, nx, ny, nz);
	const half3 c010 = boil_air_load(field, p0.x, p1.y, p0.z, nx, ny, nz);
	const half3 c110 = boil_air_load(field, p1.x, p1.y, p0.z, nx, ny, nz);
	const half3 c001 = boil_air_load(field, p0.x, p0.y, p1.z, nx, ny, nz);
	const half3 c101 = boil_air_load(field, p1.x, p0.y, p1.z, nx, ny, nz);
	const half3 c011 = boil_air_load(field, p0.x, p1.y, p1.z, nx, ny, nz);
	const half3 c111 = boil_air_load(field, p1.x, p1.y, p1.z, nx, ny, nz);

	const half3 y0 = mix(mix(c000, c100, t.x), mix(c010, c110, t.x), t.y);
	const half3 y1 = mix(mix(c001, c101, t.x), mix(c011, c111, t.x), t.y);
	return mix(y0, y1, t.z);
}

inline float boil_air_curl_mag(device const half4 *field, int3 c, uint nx, uint ny, uint nz, float half_inv_dx) {
	const float3 vx_p = float3(boil_air_load(field, c.x + 1, c.y, c.z, nx, ny, nz));
	const float3 vx_m = float3(boil_air_load(field, c.x - 1, c.y, c.z, nx, ny, nz));
	const float3 vy_p = float3(boil_air_load(field, c.x, c.y + 1, c.z, nx, ny, nz));
	const float3 vy_m = float3(boil_air_load(field, c.x, c.y - 1, c.z, nx, ny, nz));
	const float3 vz_p = float3(boil_air_load(field, c.x, c.y, c.z + 1, nx, ny, nz));
	const float3 vz_m = float3(boil_air_load(field, c.x, c.y, c.z - 1, nx, ny, nz));
	const float3 w = float3(
		(vy_p.z - vy_m.z) - (vz_p.y - vz_m.y),
		(vz_p.x - vz_m.x) - (vx_p.z - vx_m.z),
		(vx_p.y - vx_m.y) - (vy_p.x - vy_m.x)) * half_inv_dx;
	return length(w);
}

// 3D FP16 atmospheric wake semi-Lagrangian advection + viscosity + vorticity confinement.
// half4 stores perturbation velocity (xyz, m/s) and vorticity magnitude (w, 1/s); 64^3 = 2 MiB in SLC.
kernel void boil_air3d_vorticity_advect_fp16(
	device const half4 *vel_in [[buffer(0)]],
	device half4 *vel_out [[buffer(1)]],
	constant BoilAirParams &params [[buffer(2)]],
	uint3 gid [[thread_position_in_grid]])
{
	if (gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz) {
		return;
	}

	const int3 c = int3(int(gid.x), int(gid.y), int(gid.z));
	const uint out_idx = boil_air_idx(gid.x, gid.y, gid.z, params.nx, params.ny);
	const half3 vc_h = boil_air_load(vel_in, c.x, c.y, c.z, params.nx, params.ny, params.nz);
	const float3 transport = float3(params.ambient_vx, params.ambient_vy, params.ambient_vz) + float3(vc_h);
	const float3 back_pos = float3(gid) - transport * (params.dt * params.inv_dx);
	float3 v_next = float3(boil_air_sample_trilinear(vel_in, back_pos, params.nx, params.ny, params.nz));

	// 6-neighbor stencil reused for viscosity diffusion and central-difference curl.
	const float3 vx_p = float3(boil_air_load(vel_in, c.x + 1, c.y, c.z, params.nx, params.ny, params.nz));
	const float3 vx_m = float3(boil_air_load(vel_in, c.x - 1, c.y, c.z, params.nx, params.ny, params.nz));
	const float3 vy_p = float3(boil_air_load(vel_in, c.x, c.y + 1, c.z, params.nx, params.ny, params.nz));
	const float3 vy_m = float3(boil_air_load(vel_in, c.x, c.y - 1, c.z, params.nx, params.ny, params.nz));
	const float3 vz_p = float3(boil_air_load(vel_in, c.x, c.y, c.z + 1, params.nx, params.ny, params.nz));
	const float3 vz_m = float3(boil_air_load(vel_in, c.x, c.y, c.z - 1, params.nx, params.ny, params.nz));

	if (params.viscosity > 0.0f) {
		const float lap_scale = clamp(params.viscosity * params.dt * params.inv_dx * params.inv_dx, 0.0f, 0.16f);
		v_next += ((vx_p + vx_m + vy_p + vy_m + vz_p + vz_m) - 6.0f * float3(vc_h)) * lap_scale;
	}

	const float half_inv_dx = 0.5f * params.inv_dx;
	const float3 omega = float3(
		(vy_p.z - vy_m.z) - (vz_p.y - vz_m.y),
		(vz_p.x - vz_m.x) - (vx_p.z - vx_m.z),
		(vx_p.y - vx_m.y) - (vy_p.x - vy_m.x)) * half_inv_dx;
	const float omega_mag = length(omega);

	// Fedkiw vorticity confinement preserves fine-scale rotor and hull wake swirl.
	if (params.vorticity_eps > 0.0f && omega_mag > 1.0e-4f) {
		const float gx = boil_air_curl_mag(vel_in, c + int3(1, 0, 0), params.nx, params.ny, params.nz, half_inv_dx)
		               - boil_air_curl_mag(vel_in, c - int3(1, 0, 0), params.nx, params.ny, params.nz, half_inv_dx);
		const float gy = boil_air_curl_mag(vel_in, c + int3(0, 1, 0), params.nx, params.ny, params.nz, half_inv_dx)
		               - boil_air_curl_mag(vel_in, c - int3(0, 1, 0), params.nx, params.ny, params.nz, half_inv_dx);
		const float gz = boil_air_curl_mag(vel_in, c + int3(0, 0, 1), params.nx, params.ny, params.nz, half_inv_dx)
		               - boil_air_curl_mag(vel_in, c - int3(0, 0, 1), params.nx, params.ny, params.nz, half_inv_dx);
		const float3 grad = float3(gx, gy, gz);
		const float grad_len = length(grad);
		if (grad_len > 1.0e-5f) {
			const float dx = 1.0f / max(params.inv_dx, 1.0e-5f);
			v_next += cross(grad / grad_len, omega) * (params.vorticity_eps * dx * params.dt);
		}
	}

	const bool on_border =
		(gid.x == 0u || gid.x + 1u == params.nx ||
		 gid.y == 0u || gid.y + 1u == params.ny ||
		 gid.z == 0u || gid.z + 1u == params.nz);
	const float damp = exp(-max(params.damping, 0.0f) * max(params.dt, 0.0f)) * (on_border ? 0.5f : 1.0f);
	v_next *= damp;

	const float speed_sq = dot(v_next, v_next);
	const float max_s = max(params.max_speed, 1.0f);
	if (!isfinite(speed_sq)) {
		v_next = float3(0.0f);
	} else if (speed_sq > max_s * max_s) {
		v_next *= (max_s / sqrt(speed_sq));
	}

	const float out_w = isfinite(omega_mag) ? min(omega_mag, 60000.0f) : 0.0f;
	vel_out[out_idx] = half4(half3(v_next), half(out_w));
}

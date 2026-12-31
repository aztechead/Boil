// Boil Physics Engine — L1 Metal Compute Smoke Kernels
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
#include "boil_common.h"

using namespace metal;

// Smoke kernel 1: FP32 fused multiply-add over contiguous unified-memory buffers.
// Computes out[i] = fma(a[i], params.dt, b[i]) for i < params.count.
kernel void boil_smoke_fma_f32(
	device const float *a [[buffer(0)]],
	device const float *b [[buffer(1)]],
	device float *out [[buffer(2)]],
	constant BoilSmokeParams &params [[buffer(3)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.count) {
		return;
	}
	out[gid] = fma(a[gid], params.dt, b[gid]);
}

// Smoke kernel 2: FP16 SLC-friendly integration + 1D halo stencil using threadgroup memory.
// Proves FP16 compute, threadgroup SRAM staging, and intra-group barriers on Apple Silicon.
kernel void boil_smoke_integrate_fp16(
	device const half *pos_in [[buffer(0)]],
	device const half *vel_in [[buffer(1)]],
	device half *pos_out [[buffer(2)]],
	device half *vel_out [[buffer(3)]],
	constant BoilSmokeParams &params [[buffer(4)]],
	uint gid [[thread_position_in_grid]],
	uint lid [[thread_position_in_threadgroup]],
	uint tg_size [[threads_per_threadgroup]])
{
	if (params.count == 0u || tg_size > BOIL_SMOKE_GROUP_SIZE) {
		return;
	}

	threadgroup half tile[BOIL_SMOKE_GROUP_SIZE + 2u];

	const uint max_idx = params.count - 1u;
	const uint clamped_gid = min(gid, max_idx);

	tile[lid + 1u] = pos_in[clamped_gid];
	if (lid == 0u) {
		const uint left_gid = (clamped_gid > 0u) ? (clamped_gid - 1u) : 0u;
		tile[0u] = pos_in[left_gid];
	}
	if (lid == tg_size - 1u) {
		const uint right_gid = min(clamped_gid + 1u, max_idx);
		tile[lid + 2u] = pos_in[right_gid];
	}

	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (gid < params.count) {
		const half h_dt = half(params.dt);
		const half h_g = half(params.gravity);
		const half center = tile[lid + 1u];
		const half avg_neighbors = (tile[lid] + tile[lid + 2u]) * half(0.5h);
		const half laplacian = avg_neighbors - center;
		const half v_next = fma(h_g, h_dt, vel_in[gid]) + laplacian * half(0.125h);
		vel_out[gid] = v_next;
		pos_out[gid] = fma(v_next, h_dt, center);
	}
}

// Boil Physics Engine — Layer 5A Native Metal 4 GPU Massive Rigid-Body Batch Kernels
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
using namespace metal;

constant uint kBoilRigidGroupSize = 256u;
constant uint kBoilRigidEmptyCell = 0xFFFFFFFFu;

struct alignas(16) BoilRigidBatchParams {
	uint body_count, table_size, block_count, _pad0;
	float dt, gravity, floor_y, cell_size;
	float bound_xz, restitution, friction, max_corr;
	float relax, damping, _pad1, _pad2;
};

inline uint boil_hash_cell(int3 c, uint table_mask) {
	return ((uint(c.x) * 73856093u) ^ (uint(c.y) * 19349663u) ^ (uint(c.z) * 83492791u)) & table_mask;
}

inline int3 boil_pos_to_cell(float3 p, float inv_cell_size) {
	return int3(floor(p * inv_cell_size));
}

inline void boil_apply_domain_bounds(thread float3 &p, thread float3 &v, float r, constant BoilRigidBatchParams &params) {
	const float min_y = params.floor_y + r;
	if (p.y < min_y) {
		p.y = min_y;
		if (v.y < 0.0f) { v.y = (fabs(v.y) > 0.5f) ? (-v.y * params.restitution) : 0.0f; }
		const float damp_xz = clamp(1.0f - params.friction * 0.25f, 0.0f, 1.0f);
		v.x *= damp_xz;
		v.z *= damp_xz;
	}
	const float lim = max(r, params.bound_xz - r);
	if (p.x < -lim) { p.x = -lim; if (v.x < 0.0f) { v.x = -v.x * params.restitution; } }
	else if (p.x > lim) { p.x = lim; if (v.x > 0.0f) { v.x = -v.x * params.restitution; } }
	if (p.z < -lim) { p.z = -lim; if (v.z < 0.0f) { v.z = -v.z * params.restitution; } }
	else if (p.z > lim) { p.z = lim; if (v.z > 0.0f) { v.z = -v.z * params.restitution; } }
}

inline void boil_sanitize(thread float3 &p, thread float3 &v, float r, float floor_y) {
	if (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z) || !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z)) {
		p = float3(0.0f, floor_y + r, 0.0f);
		v = float3(0.0f);
	}
}

inline uint boil_exclusive_scan_tg(uint val, uint lid, threadgroup uint *sdata) {
	sdata[lid] = val;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint offset = 1u; offset < kBoilRigidGroupSize; offset <<= 1u) {
		const uint add = (lid >= offset) ? sdata[lid - offset] : 0u;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		sdata[lid] += add;
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	return sdata[lid] - val;
}

kernel void boil_rigid_clear_grid(
	device atomic_uint *cell_count [[buffer(0)]],
	device uint *cell_start [[buffer(1)]],
	device uint *cell_end [[buffer(2)]],
	constant BoilRigidBatchParams &params [[buffer(3)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.table_size) { return; }
	atomic_store_explicit(&cell_count[gid], 0u, memory_order_relaxed);
	cell_start[gid] = kBoilRigidEmptyCell;
	cell_end[gid] = 0u;
}

kernel void boil_rigid_integrate_and_hash(
	device float4 *pos_radius [[buffer(0)]],
	device float4 *vel_invmass [[buffer(1)]],
	device uint *grid_cell [[buffer(2)]],
	device uint *cell_slot [[buffer(3)]],
	device atomic_uint *cell_count [[buffer(4)]],
	constant BoilRigidBatchParams &params [[buffer(5)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.body_count) { return; }
	const float4 pr = pos_radius[gid];
	const float4 vm = vel_invmass[gid];
	float3 p = pr.xyz;
	float3 v = vm.xyz;
	const float r = max(pr.w, 1e-4f);
	if (vm.w > 0.0f) {
		v.y += params.gravity * params.dt;
		v *= max(0.0f, 1.0f - params.damping * params.dt);
		p += v * params.dt;
		boil_apply_domain_bounds(p, v, r, params);
	}
	boil_sanitize(p, v, r, params.floor_y);
	pos_radius[gid] = float4(p, r);
	vel_invmass[gid] = float4(v, vm.w);

	const uint h = boil_hash_cell(boil_pos_to_cell(p, 1.0f / max(params.cell_size, 1e-4f)), params.table_size - 1u);
	grid_cell[gid] = h;
	cell_slot[gid] = atomic_fetch_add_explicit(&cell_count[h], 1u, memory_order_relaxed);
}

kernel void boil_rigid_scan_local(
	device const uint *cell_count [[buffer(0)]],
	device uint *cell_start [[buffer(1)]],
	device uint *block_sums [[buffer(2)]],
	constant BoilRigidBatchParams &params [[buffer(3)]],
	uint gid [[thread_position_in_grid]],
	uint lid [[thread_position_in_threadgroup]],
	uint group_id [[threadgroup_position_in_grid]])
{
	threadgroup uint sdata[kBoilRigidGroupSize];
	const uint val = (gid < params.table_size) ? cell_count[gid] : 0u;
	const uint excl = boil_exclusive_scan_tg(val, lid, sdata);
	if (gid < params.table_size) { cell_start[gid] = excl; }
	if (lid == kBoilRigidGroupSize - 1u && group_id < params.block_count) { block_sums[group_id] = sdata[lid]; }
}

kernel void boil_rigid_scan_blocks(
	device uint *block_sums [[buffer(0)]],
	constant BoilRigidBatchParams &params [[buffer(1)]],
	uint lid [[thread_position_in_threadgroup]])
{
	threadgroup uint sdata[kBoilRigidGroupSize];
	const uint val = (lid < params.block_count) ? block_sums[lid] : 0u;
	const uint excl = boil_exclusive_scan_tg(val, lid, sdata);
	if (lid < params.block_count) { block_sums[lid] = excl; }
}

kernel void boil_rigid_scan_add(
	device const uint *cell_count [[buffer(0)]],
	device uint *cell_start [[buffer(1)]],
	device uint *cell_end [[buffer(2)]],
	device const uint *block_sums [[buffer(3)]],
	constant BoilRigidBatchParams &params [[buffer(4)]],
	uint gid [[thread_position_in_grid]],
	uint group_id [[threadgroup_position_in_grid]])
{
	if (gid >= params.table_size) { return; }
	const uint count = cell_count[gid];
	if (count == 0u) {
		cell_start[gid] = kBoilRigidEmptyCell;
		cell_end[gid] = 0u;
		return;
	}
	const uint start = cell_start[gid] + block_sums[group_id];
	cell_start[gid] = start;
	cell_end[gid] = start + count;
}

kernel void boil_rigid_scatter(
	device const uint *grid_cell [[buffer(0)]],
	device const uint *cell_slot [[buffer(1)]],
	device const uint *cell_start [[buffer(2)]],
	device uint *sorted_bodies [[buffer(3)]],
	constant BoilRigidBatchParams &params [[buffer(4)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.body_count) { return; }
	const uint dst = cell_start[grid_cell[gid]] + cell_slot[gid];
	if (dst < params.body_count) { sorted_bodies[dst] = gid; }
}

kernel void boil_rigid_jacobi_collide(
	device const float4 *pos_in [[buffer(0)]],
	device const float4 *vel_in [[buffer(1)]],
	device float4 *pos_out [[buffer(2)]],
	device float4 *vel_out [[buffer(3)]],
	device const uint *cell_start [[buffer(4)]],
	device const uint *cell_end [[buffer(5)]],
	device const uint *sorted_bodies [[buffer(6)]],
	constant BoilRigidBatchParams &params [[buffer(7)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.body_count) { return; }
	const float4 pr_i = pos_in[gid];
	const float4 vm_i = vel_in[gid];
	float3 p_i = pr_i.xyz;
	float3 v_i = vm_i.xyz;
	const float r_i = max(pr_i.w, 1e-4f);
	const float inv_m_i = vm_i.w;
	if (inv_m_i <= 0.0f) {
		pos_out[gid] = pr_i;
		vel_out[gid] = vm_i;
		return;
	}

	const int3 base_cell = boil_pos_to_cell(p_i, 1.0f / max(params.cell_size, 1e-4f));
	const uint table_mask = params.table_size - 1u;
	float3 pos_corr = float3(0.0f);
	float3 dv_acc = float3(0.0f);
	uint hit_count = 0u;
	uint seen[27];
	uint seen_count = 0u;

	for (int dz = -1; dz <= 1; ++dz) {
		for (int dy = -1; dy <= 1; ++dy) {
			for (int dx = -1; dx <= 1; ++dx) {
				const uint h = boil_hash_cell(base_cell + int3(dx, dy, dz), table_mask);
				bool dup = false;
				for (uint s = 0u; s < seen_count; ++s) { if (seen[s] == h) { dup = true; break; } }
				if (dup) { continue; }
				seen[seen_count++] = h;
				const uint begin = cell_start[h];
				if (begin == kBoilRigidEmptyCell) { continue; }
				const uint end = cell_end[h];

				for (uint k = begin; k < end; ++k) {
					const uint j = sorted_bodies[k];
					if (j == gid) { continue; }
					const float4 pr_j = pos_in[j];
					const float4 vm_j = vel_in[j];
					const float inv_m_sum = inv_m_i + vm_j.w;
					if (inv_m_sum <= 0.0f) { continue; }
					const float3 diff = p_i - pr_j.xyz;
					const float min_d = r_i + max(pr_j.w, 1e-4f);
					const float d2 = dot(diff, diff);
					if (d2 >= min_d * min_d) { continue; }

					const float dist = (d2 > 1e-10f) ? sqrt(d2) : 0.0f;
					const float3 n = (d2 > 1e-10f) ? (diff / dist) : ((gid < j) ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, -1.0f, 0.0f));
					const float w_share = inv_m_i / inv_m_sum;
					pos_corr += n * ((min_d - dist) * w_share * params.relax);
					const float3 dv = v_i - vm_j.xyz;
					const float vn = dot(dv, n);
					if (vn < 0.0f) {
						const float j_n = -(1.0f + ((vn < -0.75f) ? params.restitution : 0.0f)) * vn * w_share;
						dv_acc += n * j_n;
						const float3 vt = dv - n * vn;
						const float vt_len = length(vt);
						if (vt_len > 1e-6f && params.friction > 0.0f) {
							dv_acc -= (vt / vt_len) * min(vt_len * w_share, params.friction * j_n);
						}
					}
					++hit_count;
				}
			}
		}
	}

	if (hit_count > 0u) {
		const float inv_scale = 1.0f / max(1.0f, float(hit_count) * 0.5f);
		float3 corr = pos_corr * inv_scale;
		const float corr_len = length(corr);
		if (corr_len > params.max_corr) { corr *= (params.max_corr / corr_len); }
		p_i += corr;
		v_i += dv_acc * inv_scale;
	}
	boil_apply_domain_bounds(p_i, v_i, r_i, params);
	boil_sanitize(p_i, v_i, r_i, params.floor_y);
	pos_out[gid] = float4(p_i, r_i);
	vel_out[gid] = float4(v_i, inv_m_i);
}

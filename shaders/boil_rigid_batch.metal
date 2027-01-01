// Boil Physics Engine — Layer 5A Native Metal 4 GPU Massive Rigid-Body Batch Kernels
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
using namespace metal;

constant uint kBoilRigidGroupSize = 256u;
constant uint kBoilRigidEmptyCell = 0xFFFFFFFFu;
constant uint kBoilRigidMaxSimdGroups = 32u;

struct alignas(16) BoilRigidBatchParams {
	uint body_count, table_size, block_count, mode;
	float dt, gravity, floor_y, cell_size;
	float bound_xz, restitution, friction, max_corr;
	float relax, damping, inv_cell_size, _pad2;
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

inline uint boil_exclusive_scan_tg(
	uint val, uint simd_lane, uint simd_id, uint simd_w,
	threadgroup uint *sg_sums, thread uint &out_total)
{
	const uint sg_count = (kBoilRigidGroupSize + simd_w - 1u) / simd_w;
	const uint sg_excl = simd_prefix_exclusive_sum(val);
	const uint sg_sum = simd_sum(val);
	if (simd_lane == 0u) { sg_sums[simd_id] = sg_sum; }
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (simd_id == 0u) {
		const uint v = (simd_lane < sg_count) ? sg_sums[simd_lane] : 0u;
		const uint p = simd_prefix_exclusive_sum(v);
		const uint tot = simd_sum(v);
		if (simd_lane < sg_count) { sg_sums[simd_lane] = p; }
		if (simd_lane == 0u) { sg_sums[kBoilRigidMaxSimdGroups] = tot; }
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	out_total = sg_sums[kBoilRigidMaxSimdGroups];
	return sg_excl + sg_sums[simd_id];
}

// Host dispatches grid = round_up(table_size / 4, 256); table_size is a power-of-two >= 256.
kernel void boil_rigid_clear_grid(
	device uint4 *cell_count4 [[buffer(0)]],
	device atomic_uint *max_radius_bits [[buffer(1)]],
	constant BoilRigidBatchParams &params [[buffer(2)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid == 0u) { atomic_store_explicit(max_radius_bits, 0u, memory_order_relaxed); }
	if ((gid << 2u) >= params.table_size) { return; }
	cell_count4[gid] = uint4(0u);
}

// Host dispatches grid = round_up(body_count, 256) so every thread reaches threadgroup barriers.
kernel void boil_rigid_integrate_and_hash(
	device float4 *pos_radius [[buffer(0)]],
	device float4 *vel_invmass [[buffer(1)]],
	device uint *grid_cell [[buffer(2)]],
	device uint *cell_slot [[buffer(3)]],
	device atomic_uint *cell_count [[buffer(4)]],
	device atomic_uint *max_radius_bits [[buffer(5)]],
	constant BoilRigidBatchParams &params [[buffer(6)]],
	uint gid [[thread_position_in_grid]],
	uint lid [[thread_position_in_threadgroup]],
	uint simd_lane [[thread_index_in_simdgroup]],
	uint simd_id [[simdgroup_index_in_threadgroup]],
	uint simd_w [[threads_per_simdgroup]])
{
	threadgroup float sg_max[kBoilRigidMaxSimdGroups];
	float r_local = 0.0f;
	if (gid < params.body_count) {
		const float4 pr = pos_radius[gid];
		const float4 vm = vel_invmass[gid];
		float3 p = pr.xyz;
		float3 v = vm.xyz;
		const float r = max(pr.w, 1e-4f);
		r_local = r;
		if (vm.w > 0.0f && params.dt > 0.0f) {
			v.y += params.gravity * params.dt;
			v *= max(0.0f, 1.0f - params.damping * params.dt);
			p += v * params.dt;
			boil_apply_domain_bounds(p, v, r, params);
		}
		boil_sanitize(p, v, r, params.floor_y);
		pos_radius[gid] = float4(p, r);
		vel_invmass[gid] = float4(v, vm.w);

		const uint h = boil_hash_cell(boil_pos_to_cell(p, params.inv_cell_size), params.table_size - 1u);
		grid_cell[gid] = h;
		cell_slot[gid] = atomic_fetch_add_explicit(&cell_count[h], 1u, memory_order_relaxed);
	}

	const uint sg_count = (kBoilRigidGroupSize + simd_w - 1u) / simd_w;
	const float smax = simd_max(r_local);
	if (simd_lane == 0u) { sg_max[simd_id] = smax; }
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (lid == 0u) {
		float tg_max = 0.0f;
		for (uint s = 0u; s < sg_count; ++s) { tg_max = max(tg_max, sg_max[s]); }
		if (tg_max > 0.0f) {
			atomic_fetch_max_explicit(max_radius_bits, as_type<uint>(tg_max), memory_order_relaxed);
		}
	}
}

// 4 buckets/thread => 1,024 buckets/threadgroup => up to 1,048,576 buckets in 2 scan levels.
kernel void boil_rigid_scan_local(
	device const uint4 *cell_count4 [[buffer(0)]],
	device uint4 *cell_range4 [[buffer(1)]],
	device uint *block_sums [[buffer(2)]],
	constant BoilRigidBatchParams &params [[buffer(3)]],
	uint gid [[thread_position_in_grid]],
	uint lid [[thread_position_in_threadgroup]],
	uint group_id [[threadgroup_position_in_grid]],
	uint simd_lane [[thread_index_in_simdgroup]],
	uint simd_id [[simdgroup_index_in_threadgroup]],
	uint simd_w [[threads_per_simdgroup]])
{
	threadgroup uint sg_sums[kBoilRigidMaxSimdGroups + 1u];
	const uint base = gid << 2u;
	const uint4 c = (base < params.table_size) ? cell_count4[gid] : uint4(0u);
	const uint s0 = c.x;
	const uint s1 = s0 + c.y;
	const uint s2 = s1 + c.z;
	const uint sum = s2 + c.w;

	uint tg_total = 0u;
	const uint excl = boil_exclusive_scan_tg(sum, simd_lane, simd_id, simd_w, sg_sums, tg_total);
	if (base < params.table_size) {
		cell_range4[gid * 2u] = uint4(excl, c.x, excl + s0, c.y);
		cell_range4[gid * 2u + 1u] = uint4(excl + s1, c.z, excl + s2, c.w);
	}
	if (lid == kBoilRigidGroupSize - 1u && group_id < params.block_count) {
		block_sums[group_id] = tg_total;
	}
}

// Single threadgroup of 256 threads x 4 entries/thread scans up to 1,024 block sums (1,048,576 buckets).
kernel void boil_rigid_scan_blocks(
	device uint *block_sums [[buffer(0)]],
	constant BoilRigidBatchParams &params [[buffer(1)]],
	uint lid [[thread_position_in_threadgroup]],
	uint simd_lane [[thread_index_in_simdgroup]],
	uint simd_id [[simdgroup_index_in_threadgroup]],
	uint simd_w [[threads_per_simdgroup]])
{
	threadgroup uint sg_sums[kBoilRigidMaxSimdGroups + 1u];
	const uint base = lid << 2u;
	const uint bc = params.block_count;
	const uint c0 = (base < bc) ? block_sums[base] : 0u;
	const uint c1 = (base + 1u < bc) ? block_sums[base + 1u] : 0u;
	const uint c2 = (base + 2u < bc) ? block_sums[base + 2u] : 0u;
	const uint c3 = (base + 3u < bc) ? block_sums[base + 3u] : 0u;
	const uint s0 = c0;
	const uint s1 = s0 + c1;
	const uint s2 = s1 + c2;
	const uint sum = s2 + c3;

	uint tg_total = 0u;
	const uint excl = boil_exclusive_scan_tg(sum, simd_lane, simd_id, simd_w, sg_sums, tg_total);
	if (base < bc) { block_sums[base] = excl; }
	if (base + 1u < bc) { block_sums[base + 1u] = excl + s0; }
	if (base + 2u < bc) { block_sums[base + 2u] = excl + s1; }
	if (base + 3u < bc) { block_sums[base + 3u] = excl + s2; }
}

kernel void boil_rigid_scan_add(
	device uint4 *cell_range4 [[buffer(0)]],
	device const uint *block_sums [[buffer(1)]],
	constant BoilRigidBatchParams &params [[buffer(2)]],
	uint gid [[thread_position_in_grid]],
	uint group_id [[threadgroup_position_in_grid]])
{
	if ((gid << 2u) >= params.table_size) { return; }
	const uint bs = block_sums[group_id];
	const uint4 r01 = cell_range4[gid * 2u];
	const uint4 r23 = cell_range4[gid * 2u + 1u];
	const uint2 e0 = (r01.y == 0u) ? uint2(kBoilRigidEmptyCell, 0u) : uint2(r01.x + bs, r01.x + bs + r01.y);
	const uint2 e1 = (r01.w == 0u) ? uint2(kBoilRigidEmptyCell, 0u) : uint2(r01.z + bs, r01.z + bs + r01.w);
	const uint2 e2 = (r23.y == 0u) ? uint2(kBoilRigidEmptyCell, 0u) : uint2(r23.x + bs, r23.x + bs + r23.y);
	const uint2 e3 = (r23.w == 0u) ? uint2(kBoilRigidEmptyCell, 0u) : uint2(r23.z + bs, r23.z + bs + r23.w);
	cell_range4[gid * 2u] = uint4(e0.x, e0.y, e1.x, e1.y);
	cell_range4[gid * 2u + 1u] = uint4(e2.x, e2.y, e3.x, e3.y);
}

kernel void boil_rigid_scatter(
	device const float4 *pos_in [[buffer(0)]],
	device const float4 *vel_in [[buffer(1)]],
	device const uint *grid_cell [[buffer(2)]],
	device const uint *cell_slot [[buffer(3)]],
	device const uint2 *cell_range [[buffer(4)]],
	device float4 *pos_sorted [[buffer(5)]],
	device float4 *vel_sorted [[buffer(6)]],
	device int4 *cell_coord [[buffer(7)]],
	device uint *sorted_bodies [[buffer(8)]],
	constant BoilRigidBatchParams &params [[buffer(9)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.body_count) { return; }
	const uint dst = cell_range[grid_cell[gid]].x + cell_slot[gid];
	if (dst >= params.body_count) { return; }
	const float4 pr = pos_in[gid];
	pos_sorted[dst] = pr;
	vel_sorted[dst] = vel_in[gid];
	cell_coord[dst] = int4(boil_pos_to_cell(pr.xyz, params.inv_cell_size), 0);
	sorted_bodies[dst] = gid;
}

// Canonicalizes each hash bucket by ascending original body ID so Jacobi sums and tie-breaks
// are 100% deterministic across GPU thread schedules and match the CPU fallback.
kernel void boil_rigid_sort_buckets(
	device const uint2 *cell_range [[buffer(0)]],
	device float4 *pos_sorted [[buffer(1)]],
	device float4 *vel_sorted [[buffer(2)]],
	device int4 *cell_coord [[buffer(3)]],
	device uint *sorted_bodies [[buffer(4)]],
	constant BoilRigidBatchParams &params [[buffer(5)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.table_size) { return; }
	const uint2 range = cell_range[gid];
	if (range.x == kBoilRigidEmptyCell || range.y <= range.x + 1u) { return; }
	const uint n = range.y - range.x;
	for (uint gap = n >> 1u; gap > 0u; gap >>= 1u) {
		for (uint i = gap; i < n; ++i) {
			const uint idx_i = range.x + i;
			const uint b_id = sorted_bodies[idx_i];
			const float4 p_tmp = pos_sorted[idx_i];
			const float4 v_tmp = vel_sorted[idx_i];
			const int4 c_tmp = cell_coord[idx_i];
			uint j = i;
			while (j >= gap && sorted_bodies[range.x + j - gap] > b_id) {
				const uint dst = range.x + j;
				const uint src = range.x + j - gap;
				sorted_bodies[dst] = sorted_bodies[src];
				pos_sorted[dst] = pos_sorted[src];
				vel_sorted[dst] = vel_sorted[src];
				cell_coord[dst] = cell_coord[src];
				j -= gap;
			}
			const uint out_idx = range.x + j;
			sorted_bodies[out_idx] = b_id;
			pos_sorted[out_idx] = p_tmp;
			vel_sorted[out_idx] = v_tmp;
			cell_coord[out_idx] = c_tmp;
		}
	}
}

// Pre-pass counting exact overlapping dynamic neighbors per body so Jacobi impulses use
// symmetric pair weights max(contact_counts[i], contact_counts[j]) for exact Δp_i + Δp_j == 0.
kernel void boil_rigid_count_contacts(
	device const float4 *pos_sorted_in [[buffer(0)]],
	device const float4 *vel_sorted_in [[buffer(1)]],
	device const uint2 *cell_range [[buffer(2)]],
	device const int4 *cell_coord [[buffer(3)]],
	device const atomic_uint *max_radius_bits [[buffer(4)]],
	device uint *contact_counts [[buffer(5)]],
	constant BoilRigidBatchParams &params [[buffer(6)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.body_count) { return; }
	const float4 pr_i = pos_sorted_in[gid];
	const float inv_m_i = vel_sorted_in[gid].w;
	if (inv_m_i <= 0.0f) {
		contact_counts[gid] = 0u;
		return;
	}

	const float3 p_i = pr_i.xyz;
	const float r_i = max(pr_i.w, 1e-4f);
	const float max_r = as_type<float>(atomic_load_explicit(max_radius_bits, memory_order_relaxed));
	const float reach = r_i + max_r + 1e-4f;
	const int3 lo = boil_pos_to_cell(p_i - float3(reach), params.inv_cell_size);
	const int3 hi = boil_pos_to_cell(p_i + float3(reach), params.inv_cell_size);
	const uint table_mask = params.table_size - 1u;

	uint hit_count = 0u;
	for (int dz = lo.z; dz <= hi.z; ++dz) {
		for (int dy = lo.y; dy <= hi.y; ++dy) {
			for (int dx = lo.x; dx <= hi.x; ++dx) {
				const int3 c = int3(dx, dy, dz);
				const uint h = boil_hash_cell(c, table_mask);
				const uint2 range = cell_range[h];
				if (range.x == kBoilRigidEmptyCell) { continue; }

				for (uint k = range.x; k < range.y; ++k) {
					if (k == gid || any(cell_coord[k].xyz != c)) { continue; }
					const float4 pr_j = pos_sorted_in[k];
					const float3 diff = p_i - pr_j.xyz;
					const float min_d = r_i + max(pr_j.w, 1e-4f);
					if (dot(diff, diff) >= min_d * min_d) { continue; }
					if (inv_m_i + vel_sorted_in[k].w <= 0.0f) { continue; }
					++hit_count;
				}
			}
		}
	}
	contact_counts[gid] = hit_count;
}

// Executes in sorted spatial order with mode=0 (velocity-only Jacobi over immutable hashed positions)
// and mode=1 (position-only separation + domain bounds). Uses symmetric weight 1 / max(deg_i, deg_j)
// so total linear momentum is conserved and total KE never increases for restitution <= 1.
kernel void boil_rigid_jacobi_collide(
	device const float4 *pos_sorted_in [[buffer(0)]],
	device const float4 *vel_sorted_in [[buffer(1)]],
	device float4 *pos_sorted_out [[buffer(2)]],
	device float4 *vel_sorted_out [[buffer(3)]],
	device const uint2 *cell_range [[buffer(4)]],
	device const int4 *cell_coord [[buffer(5)]],
	device const atomic_uint *max_radius_bits [[buffer(6)]],
	device const uint *contact_counts [[buffer(7)]],
	device const uint *sorted_bodies [[buffer(8)]],
	constant BoilRigidBatchParams &params [[buffer(9)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.body_count) { return; }
	const float4 pr_i = pos_sorted_in[gid];
	const float4 vm_i = vel_sorted_in[gid];
	float3 p_i = pr_i.xyz;
	float3 v_i = vm_i.xyz;
	const float r_i = max(pr_i.w, 1e-4f);
	const float inv_m_i = vm_i.w;
	const bool do_pos = (params.mode != 0u);
	if (inv_m_i <= 0.0f) {
		if (do_pos) { pos_sorted_out[gid] = pr_i; }
		vel_sorted_out[gid] = vm_i;
		return;
	}

	const uint my_count = contact_counts[gid];
	const uint my_body_id = sorted_bodies[gid];
	if (my_count > 0u) {
		const float max_r = as_type<float>(atomic_load_explicit(max_radius_bits, memory_order_relaxed));
		const float reach = r_i + max_r + 1e-4f;
		const int3 lo = boil_pos_to_cell(p_i - float3(reach), params.inv_cell_size);
		const int3 hi = boil_pos_to_cell(p_i + float3(reach), params.inv_cell_size);
		const uint table_mask = params.table_size - 1u;

		float3 pos_corr = float3(0.0f);
		float3 dv_acc = float3(0.0f);

		for (int dz = lo.z; dz <= hi.z; ++dz) {
			for (int dy = lo.y; dy <= hi.y; ++dy) {
				for (int dx = lo.x; dx <= hi.x; ++dx) {
					const int3 c = int3(dx, dy, dz);
					const uint h = boil_hash_cell(c, table_mask);
					const uint2 range = cell_range[h];
					if (range.x == kBoilRigidEmptyCell) { continue; }

					for (uint k = range.x; k < range.y; ++k) {
						if (k == gid || any(cell_coord[k].xyz != c)) { continue; }
						const float4 pr_j = pos_sorted_in[k];
						const float3 diff = p_i - pr_j.xyz;
						const float min_d = r_i + max(pr_j.w, 1e-4f);
						const float d2 = dot(diff, diff);
						if (d2 >= min_d * min_d) { continue; }

						const float4 vm_j = vel_sorted_in[k];
						const float inv_m_sum = inv_m_i + vm_j.w;
						if (inv_m_sum <= 0.0f) { continue; }

						const uint pair_deg = max(my_count, contact_counts[k]);
						const float pair_scale = 1.0f / float(max(pair_deg, 1u));
						const float inv_dist = (d2 > 1e-10f) ? rsqrt(d2) : 0.0f;
						const float dist = d2 * inv_dist;
						const float3 n = (d2 > 1e-10f) ? (diff * inv_dist) : ((my_body_id < sorted_bodies[k]) ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, -1.0f, 0.0f));
						const float w_share = inv_m_i / inv_m_sum;
						if (do_pos) {
							pos_corr += n * ((min_d - dist) * w_share * params.relax * pair_scale);
						} else {
							const float3 dv = v_i - vm_j.xyz;
							const float vn = dot(dv, n);
							if (vn < 0.0f) {
								const float j_n = -(1.0f + ((vn < -0.75f) ? params.restitution : 0.0f)) * vn * w_share * pair_scale;
								dv_acc += n * j_n;
								const float3 vt = dv - n * vn;
								const float vt_d2 = dot(vt, vt);
								if (vt_d2 > 1e-12f && params.friction > 0.0f) {
									const float vt_inv = rsqrt(vt_d2);
									const float vt_len = vt_d2 * vt_inv;
									dv_acc -= (vt * vt_inv) * min(vt_len * w_share * pair_scale, params.friction * j_n);
								}
							}
						}
					}
				}
			}
		}

		if (do_pos) {
			const float corr_len = length(pos_corr);
			if (corr_len > params.max_corr) { pos_corr *= (params.max_corr / corr_len); }
			p_i += pos_corr;
		} else {
			v_i += dv_acc;
		}
	}
	if (do_pos) {
		boil_apply_domain_bounds(p_i, v_i, r_i, params);
		boil_sanitize(p_i, v_i, r_i, params.floor_y);
		pos_sorted_out[gid] = float4(p_i, r_i);
	}
	vel_sorted_out[gid] = float4(v_i, inv_m_i);
}

kernel void boil_rigid_unsort(
	device const float4 *pos_sorted [[buffer(0)]],
	device const float4 *vel_sorted [[buffer(1)]],
	device const uint *sorted_bodies [[buffer(2)]],
	device float4 *pos_out [[buffer(3)]],
	device float4 *vel_out [[buffer(4)]],
	constant BoilRigidBatchParams &params [[buffer(5)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.body_count) { return; }
	const uint orig = sorted_bodies[gid];
	pos_out[orig] = pos_sorted[gid];
	vel_out[orig] = vel_sorted[gid];
}

// Boil Physics Engine — L5 Soft Body XPBD & Strand Hair Metal Compute Kernels
// SPDX-License-Identifier: MIT

#include <metal_stdlib>
#include "boil_common.h"

using namespace metal;

#define BOIL_XPBD_GROUP_SIZE 256u
#define BOIL_XPBD_EDGE_TENSION_ONLY 1u

struct BOIL_SHADER_ALIGN(16) BoilXpbdSphereCollider { boil_f32 cx, cy, cz, radius; };
struct BOIL_SHADER_ALIGN(16) BoilXpbdEdge { boil_u32 v0, v1; boil_f32 rest_len, compliance; boil_u32 flags, _pad0, _pad1, _pad2; };
struct BOIL_SHADER_ALIGN(16) BoilXpbdBend { boil_u32 v0, v1, v2, v3; boil_f32 rest_angle, compliance, _pad0, _pad1; };
struct BOIL_SHADER_ALIGN(16) BoilXpbdPredictParams { boil_u32 vert_count; boil_f32 dt, damping, drag_coeff; BoilVec4f accel, wind_vel; };
struct BOIL_SHADER_ALIGN(16) BoilXpbdEdgeParams { boil_u32 edge_offset, edge_count; boil_f32 inv_dt_sq; boil_u32 first_iter; };
struct BOIL_SHADER_ALIGN(16) BoilXpbdBendParams { boil_u32 bend_offset, bend_count; boil_f32 inv_dt_sq; boil_u32 first_iter; };
struct BOIL_SHADER_ALIGN(16) BoilXpbdFinalizeParams {
	boil_u32 vert_count;
	boil_f32 inv_dt, floor_y;
	boil_u32 has_floor;
	boil_f32 restitution, friction;
	boil_u32 sphere_count, _pad0;
};
struct BOIL_SHADER_ALIGN(16) BoilHairParams {
	boil_u32 strand_count, sphere_count, iterations, _pad0;
	boil_f32 dt, inv_dt, damping, lra_slack;
	boil_f32 stretch_compliance, bend_compliance, hair_radius, sphere_friction;
	BoilVec4f accel, wind_vel; // wind_vel.w = air_density (kg/m^3)
};

BOIL_STATIC_ASSERT(sizeof(BoilXpbdSphereCollider) == 16, "SphereCollider must be 16 B");
BOIL_STATIC_ASSERT(sizeof(BoilXpbdEdge) == 32, "XpbdEdge must be 32 B");
BOIL_STATIC_ASSERT(sizeof(BoilXpbdBend) == 32, "XpbdBend must be 32 B");
BOIL_STATIC_ASSERT(sizeof(BoilXpbdPredictParams) == 48, "PredictParams must be 48 B");
BOIL_STATIC_ASSERT(sizeof(BoilXpbdEdgeParams) == 16, "EdgeParams must be 16 B");
BOIL_STATIC_ASSERT(sizeof(BoilXpbdBendParams) == 16, "BendParams must be 16 B");
BOIL_STATIC_ASSERT(sizeof(BoilXpbdFinalizeParams) == 32, "FinalizeParams must be 32 B");
BOIL_STATIC_ASSERT(sizeof(BoilHairParams) == 80, "HairParams must be 80 B");

inline float3 boil_wind_accel(float3 v, float w, BoilVec4f wind, float drag_coeff, float dt) {
	if (wind.w <= 0.0f || drag_coeff <= 0.0f) return float3(0.0f);
	const float3 rel = float3(wind.x, wind.y, wind.z) - v;
	const float k = 0.5f * wind.w * drag_coeff * length(rel) * w;
	return rel * (k / fma(k, dt, 1.0f));
}

inline bool boil_resolve_spheres(
	thread float3 &p, constant BoilXpbdSphereCollider *spheres,
	uint sphere_count, float pad_r, thread float3 &out_n)
{
	bool hit = false;
	for (uint s = 0u; s < sphere_count; ++s) {
		const float3 c = float3(spheres[s].cx, spheres[s].cy, spheres[s].cz);
		const float r = spheres[s].radius + pad_r;
		const float3 d = p - c;
		const float dsq = dot(d, d);
		if (dsq < r * r) {
			const float dist = sqrt(dsq);
			out_n = (dist > 1e-6f) ? (d / dist) : float3(0.0f, 1.0f, 0.0f);
			p = c + out_n * r;
			hit = true;
		}
	}
	return hit;
}

inline void boil_solve_hair_pair(
	device float *px, device float *py, device float *pz, device const float *inv_m,
	uint i0, uint i1, float rest_len, float alpha)
{
	const float w0 = inv_m[i0], w1 = inv_m[i1], ws = w0 + w1;
	if (ws <= 0.0f) return;
	float3 p0 = float3(px[i0], py[i0], pz[i0]);
	float3 p1 = float3(px[i1], py[i1], pz[i1]);
	const float3 d = p1 - p0;
	const float lsq = dot(d, d);
	if (lsq <= 1e-16f) return;
	const float l = sqrt(lsq);
	const float s = -(l - rest_len) / ((ws + alpha) * l);
	p0 = fma(d, float3(-w0 * s), p0);
	p1 = fma(d, float3(w1 * s), p1);
	px[i0] = p0.x; py[i0] = p0.y; pz[i0] = p0.z;
	px[i1] = p1.x; py[i1] = p1.y; pz[i1] = p1.z;
}

inline void boil_clamp_lra(thread float3 &p, float3 root_p, float rest_l, float slack) {
	const float3 dr = p - root_p;
	const float max_l = rest_l * (1.0f + slack);
	const float rsq = dot(dr, dr);
	if (rsq > max_l * max_l && rsq > 1e-16f) p = root_p + dr * (max_l / sqrt(rsq));
}

kernel void boil_xpbd_predict(
	device float *pos_x [[buffer(0)]], device float *pos_y [[buffer(1)]], device float *pos_z [[buffer(2)]],
	device float *prev_x [[buffer(3)]], device float *prev_y [[buffer(4)]], device float *prev_z [[buffer(5)]],
	device float *vel_x [[buffer(6)]], device float *vel_y [[buffer(7)]], device float *vel_z [[buffer(8)]],
	device const float *inv_mass [[buffer(9)]],
	constant BoilXpbdPredictParams &params [[buffer(10)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.vert_count) return;
	const float px = pos_x[gid], py = pos_y[gid], pz = pos_z[gid];
	prev_x[gid] = px; prev_y[gid] = py; prev_z[gid] = pz;
	const float w = inv_mass[gid];
	if (w <= 0.0f) { vel_x[gid] = 0.0f; vel_y[gid] = 0.0f; vel_z[gid] = 0.0f; return; }
	float3 v = float3(vel_x[gid], vel_y[gid], vel_z[gid]) * params.damping;
	const float3 a = float3(params.accel.x, params.accel.y, params.accel.z) + boil_wind_accel(v, w, params.wind_vel, params.drag_coeff, params.dt);
	v = fma(a, float3(params.dt), v);
	vel_x[gid] = v.x; vel_y[gid] = v.y; vel_z[gid] = v.z;
	pos_x[gid] = fma(v.x, params.dt, px);
	pos_y[gid] = fma(v.y, params.dt, py);
	pos_z[gid] = fma(v.z, params.dt, pz);
}

inline void boil_solve_edge_one(
	device float *pos_x, device float *pos_y, device float *pos_z,
	device const float *inv_mass, device const BoilXpbdEdge *edges, device float *edge_lambda,
	uint ei, float inv_dt_sq, bool first_iter)
{
	const BoilXpbdEdge e = edges[ei];
	const float w0 = inv_mass[e.v0], w1 = inv_mass[e.v1], w_sum = w0 + w1;
	if (w_sum <= 0.0f) { edge_lambda[ei] = 0.0f; return; }
	const float3 p0 = float3(pos_x[e.v0], pos_y[e.v0], pos_z[e.v0]);
	const float3 p1 = float3(pos_x[e.v1], pos_y[e.v1], pos_z[e.v1]);
	const float3 d = p1 - p0;
	const float len_sq = dot(d, d);
	const float lambda_prev = first_iter ? 0.0f : edge_lambda[ei];
	if (len_sq <= 1e-16f) { edge_lambda[ei] = lambda_prev; return; }

	const float len = sqrt(len_sq);
	const float alpha = e.compliance * inv_dt_sq;
	float dlambda = -((len - e.rest_len) + alpha * lambda_prev) / (w_sum + alpha);
	float lambda_next = lambda_prev + dlambda;
	if ((e.flags & BOIL_XPBD_EDGE_TENSION_ONLY) != 0u && lambda_next > 0.0f) {
		lambda_next = 0.0f;
		dlambda = lambda_next - lambda_prev;
	}
	edge_lambda[ei] = lambda_next;
	if (dlambda == 0.0f) return;

	const float3 corr = d * (dlambda / len);
	if (w0 > 0.0f) {
		pos_x[e.v0] = fma(-w0, corr.x, p0.x);
		pos_y[e.v0] = fma(-w0, corr.y, p0.y);
		pos_z[e.v0] = fma(-w0, corr.z, p0.z);
	}
	if (w1 > 0.0f) {
		pos_x[e.v1] = fma(w1, corr.x, p1.x);
		pos_y[e.v1] = fma(w1, corr.y, p1.y);
		pos_z[e.v1] = fma(w1, corr.z, p1.z);
	}
}

inline void boil_solve_bend_one(
	device float *pos_x, device float *pos_y, device float *pos_z,
	device const float *inv_mass, device const BoilXpbdBend *bends, device float *bend_lambda,
	uint bi, float inv_dt_sq, bool first_iter)
{
	const BoilXpbdBend b = bends[bi];
	const float w0 = inv_mass[b.v0], w1 = inv_mass[b.v1], w2 = inv_mass[b.v2], w3 = inv_mass[b.v3];
	const float lambda_prev = first_iter ? 0.0f : bend_lambda[bi];
	if (w0 + w1 + w2 + w3 <= 0.0f) { bend_lambda[bi] = 0.0f; return; }
	const float3 p1 = float3(pos_x[b.v0], pos_y[b.v0], pos_z[b.v0]);
	const float3 p2 = float3(pos_x[b.v1], pos_y[b.v1], pos_z[b.v1]);
	const float3 p3 = float3(pos_x[b.v2], pos_y[b.v2], pos_z[b.v2]);
	const float3 p4 = float3(pos_x[b.v3], pos_y[b.v3], pos_z[b.v3]);
	const float3 e = p2 - p1;
	const float e_len = length(e);
	if (e_len <= 1e-7f) { bend_lambda[bi] = lambda_prev; return; }
	const float3 p3r = p3 - p1, p4r = p4 - p1;
	const float3 c1 = cross(e, p3r), c2 = cross(p4r, e);
	const float l1 = length(c1), l2 = length(c2);
	if (l1 <= 1e-8f || l2 <= 1e-8f) { bend_lambda[bi] = lambda_prev; return; }
	const float3 n1 = c1 / l1, n2 = c2 / l2, eh = e / e_len;
	const float theta = atan2(dot(cross(n1, n2), eh), dot(n1, n2));
	const float kTwoPi = 6.28318530717958647692f;
	const float kInvTwoPi = 0.15915494309189533577f;
	const float diff = theta - b.rest_angle;
	const float c = diff - kTwoPi * rint(diff * kInvTwoPi);
	const float3 g3 = n1 * (-e_len / l1), g4 = n2 * (-e_len / l2);
	const float t3 = dot(eh, p3r) / e_len, t4 = dot(eh, p4r) / e_len;
	const float3 g2 = g3 * (-t3) + g4 * (-t4);
	const float3 g1 = g3 * (t3 - 1.0f) + g4 * (t4 - 1.0f);
	const float alpha = b.compliance * inv_dt_sq;
	const float denom = w0 * dot(g1, g1) + w1 * dot(g2, g2) + w2 * dot(g3, g3) + w3 * dot(g4, g4) + alpha;
	if (denom <= 1e-12f) { bend_lambda[bi] = lambda_prev; return; }
	const float dl = -(c + alpha * lambda_prev) / denom;
	bend_lambda[bi] = lambda_prev + dl;
	if (w0 > 0.0f) { const float3 dp = g1 * (w0 * dl); pos_x[b.v0] = p1.x + dp.x; pos_y[b.v0] = p1.y + dp.y; pos_z[b.v0] = p1.z + dp.z; }
	if (w1 > 0.0f) { const float3 dp = g2 * (w1 * dl); pos_x[b.v1] = p2.x + dp.x; pos_y[b.v1] = p2.y + dp.y; pos_z[b.v1] = p2.z + dp.z; }
	if (w2 > 0.0f) { const float3 dp = g3 * (w2 * dl); pos_x[b.v2] = p3.x + dp.x; pos_y[b.v2] = p3.y + dp.y; pos_z[b.v2] = p3.z + dp.z; }
	if (w3 > 0.0f) { const float3 dp = g4 * (w3 * dl); pos_x[b.v3] = p4.x + dp.x; pos_y[b.v3] = p4.y + dp.y; pos_z[b.v3] = p4.z + dp.z; }
}

kernel void boil_xpbd_edge_batch(
	device float *pos_x [[buffer(0)]], device float *pos_y [[buffer(1)]], device float *pos_z [[buffer(2)]],
	device const float *inv_mass [[buffer(3)]],
	device const BoilXpbdEdge *edges [[buffer(4)]],
	device float *edge_lambda [[buffer(5)]],
	constant BoilXpbdEdgeParams &params [[buffer(6)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.edge_count) return;
	boil_solve_edge_one(pos_x, pos_y, pos_z, inv_mass, edges, edge_lambda, params.edge_offset + gid, params.inv_dt_sq, params.first_iter != 0u);
}

kernel void boil_xpbd_bend_batch(
	device float *pos_x [[buffer(0)]], device float *pos_y [[buffer(1)]], device float *pos_z [[buffer(2)]],
	device const float *inv_mass [[buffer(3)]],
	device const BoilXpbdBend *bends [[buffer(4)]],
	device float *bend_lambda [[buffer(5)]],
	constant BoilXpbdBendParams &params [[buffer(6)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.bend_count) return;
	boil_solve_bend_one(pos_x, pos_y, pos_z, inv_mass, bends, bend_lambda, params.bend_offset + gid, params.inv_dt_sq, params.first_iter != 0u);
}

kernel void boil_xpbd_finalize(
	device float *pos_x [[buffer(0)]], device float *pos_y [[buffer(1)]], device float *pos_z [[buffer(2)]],
	device const float *prev_x [[buffer(3)]], device const float *prev_y [[buffer(4)]], device const float *prev_z [[buffer(5)]],
	device float *vel_x [[buffer(6)]], device float *vel_y [[buffer(7)]], device float *vel_z [[buffer(8)]],
	device const float *inv_mass [[buffer(9)]],
	constant BoilXpbdSphereCollider *spheres [[buffer(10)]],
	constant BoilXpbdFinalizeParams &params [[buffer(11)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.vert_count) return;
	if (inv_mass[gid] <= 0.0f) { vel_x[gid] = 0.0f; vel_y[gid] = 0.0f; vel_z[gid] = 0.0f; return; }
	float3 p = float3(pos_x[gid], pos_y[gid], pos_z[gid]);
	const float3 prev = float3(prev_x[gid], prev_y[gid], prev_z[gid]);
	const float3 v_pre = (p - prev) * params.inv_dt;
	float3 hit_n = float3(0.0f, 1.0f, 0.0f);
	bool collided = boil_resolve_spheres(p, spheres, params.sphere_count, 0.0f, hit_n);
	if (params.has_floor != 0u && p.y < params.floor_y) {
		p.y = params.floor_y; hit_n = float3(0.0f, 1.0f, 0.0f); collided = true;
	}
	float3 v = (p - prev) * params.inv_dt;
	if (collided) {
		const float vn_pre = dot(v_pre, hit_n), vn = dot(v, hit_n);
		const float3 vt = (v - hit_n * vn) * max(0.0f, 1.0f - params.friction);
		v = vt + hit_n * ((vn_pre < 0.0f) ? max(vn, -params.restitution * vn_pre) : vn);
	}
	pos_x[gid] = p.x; pos_y[gid] = p.y; pos_z[gid] = p.z;
	vel_x[gid] = v.x; vel_y[gid] = v.y; vel_z[gid] = v.z;
}

kernel void boil_hair_step_strand(
	device float *pos_x [[buffer(0)]], device float *pos_y [[buffer(1)]], device float *pos_z [[buffer(2)]],
	device float *prev_x [[buffer(3)]], device float *prev_y [[buffer(4)]], device float *prev_z [[buffer(5)]],
	device float *vel_x [[buffer(6)]], device float *vel_y [[buffer(7)]], device float *vel_z [[buffer(8)]],
	device const float *inv_mass [[buffer(9)]],
	device const uint *strand_offsets [[buffer(10)]],
	device const float *seg_rest_len [[buffer(11)]],
	device const float *skip_rest_len [[buffer(12)]],
	device const float *lra_rest_len [[buffer(13)]],
	constant BoilXpbdSphereCollider *spheres [[buffer(14)]],
	constant BoilHairParams &params [[buffer(15)]],
	uint gid [[thread_position_in_grid]])
{
	if (gid >= params.strand_count) return;
	const uint base = strand_offsets[gid], end = strand_offsets[gid + 1u];
	if (end <= base + 1u) return;
	const uint count = end - base;
	const float dt = params.dt, inv_dt_sq = params.inv_dt * params.inv_dt;
	const float alpha_s = params.stretch_compliance * inv_dt_sq;
	const float alpha_b = params.bend_compliance * inv_dt_sq;
	const float3 root_p = float3(pos_x[base], pos_y[base], pos_z[base]);
	const bool root_pinned = (inv_mass[base] <= 0.0f);
	const float3 g = float3(params.accel.x, params.accel.y, params.accel.z);

	for (uint i = 0u; i < count; ++i) {
		const uint vi = base + i;
		const float3 p = float3(pos_x[vi], pos_y[vi], pos_z[vi]);
		prev_x[vi] = p.x; prev_y[vi] = p.y; prev_z[vi] = p.z;
		const float w = inv_mass[vi];
		if (w <= 0.0f) { vel_x[vi] = 0.0f; vel_y[vi] = 0.0f; vel_z[vi] = 0.0f; continue; }
		float3 v = float3(vel_x[vi], vel_y[vi], vel_z[vi]) * params.damping;
		v = fma(g + boil_wind_accel(v, w, params.wind_vel, 0.02f, dt), float3(dt), v);
		const float3 pn = fma(v, float3(dt), p);
		pos_x[vi] = pn.x; pos_y[vi] = pn.y; pos_z[vi] = pn.z;
	}
	for (uint it = 0u; it < params.iterations; ++it) {
		for (uint i = 1u; i < count; ++i) {
			const uint i0 = base + i - 1u, i1 = base + i;
			boil_solve_hair_pair(pos_x, pos_y, pos_z, inv_mass, i0, i1, seg_rest_len[i1], alpha_s);
			if (i + 1u < count && alpha_b < 1e12f) {
				boil_solve_hair_pair(pos_x, pos_y, pos_z, inv_mass, i0, base + i + 1u, skip_rest_len[i1], alpha_b);
			}
			if (inv_mass[i1] > 0.0f) {
				float3 p1 = float3(pos_x[i1], pos_y[i1], pos_z[i1]);
				if (root_pinned) boil_clamp_lra(p1, root_p, lra_rest_len[i1], params.lra_slack);
				float3 n = float3(0.0f, 1.0f, 0.0f);
				(void)boil_resolve_spheres(p1, spheres, params.sphere_count, params.hair_radius, n);
				pos_x[i1] = p1.x; pos_y[i1] = p1.y; pos_z[i1] = p1.z;
			}
		}
		if (inv_mass[base] <= 0.0f) { pos_x[base] = root_p.x; pos_y[base] = root_p.y; pos_z[base] = root_p.z; }
	}
	const float damp_hit = max(0.0f, 1.0f - params.sphere_friction);
	for (uint i = 0u; i < count; ++i) {
		const uint vi = base + i;
		if (inv_mass[vi] <= 0.0f) { vel_x[vi] = 0.0f; vel_y[vi] = 0.0f; vel_z[vi] = 0.0f; continue; }
		float3 p = float3(pos_x[vi], pos_y[vi], pos_z[vi]);
		if (root_pinned && i > 0u) boil_clamp_lra(p, root_p, lra_rest_len[vi], params.lra_slack);
		float3 n = float3(0.0f, 1.0f, 0.0f);
		const bool hit = boil_resolve_spheres(p, spheres, params.sphere_count, params.hair_radius, n);
		float3 v = (p - float3(prev_x[vi], prev_y[vi], prev_z[vi])) * params.inv_dt;
		if (hit) { const float vn = dot(v, n); v = (v - n * vn) * damp_hit + n * max(0.0f, vn); }
		pos_x[vi] = p.x; pos_y[vi] = p.y; pos_z[vi] = p.z;
		vel_x[vi] = v.x; vel_y[vi] = v.y; vel_z[vi] = v.z;
	}
}

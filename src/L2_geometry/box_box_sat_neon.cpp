// Boil Physics Engine — Layer 2 Algebraic 4-Wide NEON Box-Box SAT & 2D Face Clipping
// SPDX-License-Identifier: MIT

#include "L2_geometry/box_box_sat_neon.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace boil::geom {
namespace {

using math::SimdMat44;
using math::SimdVec3;
using math::boil_fmaq_f32;
using math::boil_fmsq_f32;

constexpr float kEps = 1.0e-6f;
constexpr float kMinContactSlop = 1.0e-6f;
constexpr float kParallelSq = 1.0e-6f;
constexpr float kFaceRelTol = 0.95f;
constexpr float kMaxFaceAbsTol = 0.005f;
constexpr float kFaceAbsTolScale = 0.02f;
constexpr float kNoPenSentinel = 1.0e30f;

[[nodiscard]] BOIL_FORCE_INLINE float clampf(float v, float lo, float hi) noexcept {
	return std::max(lo, std::min(v, hi));
}

/// Canonical 12-edge box ID in [0, 11]: 4 edges per axis `k`, ordered by signs on `(k+1)%3`, `(k+2)%3`.
[[nodiscard]] BOIL_FORCE_INLINE uint32_t box_edge_id(int k, int a, int sa, int sb) noexcept {
	const int k1 = (k + 1) % 3;
	const int s1 = (a == k1) ? sa : sb;
	const int s2 = (a == k1) ? sb : sa;
	return static_cast<uint32_t>(k * 4 + (s1 > 0 ? 2 : 0) + (s2 > 0 ? 1 : 0));
}

/// Canonical 3-bit box face ID in [0, 5]: `+X=0, -X=1, +Y=2, -Y=3, +Z=4, -Z=5`.
[[nodiscard]] BOIL_FORCE_INLINE uint32_t box_face_id(int axis, float sign) noexcept {
	return static_cast<uint32_t>(axis * 2 + (sign < 0.0f ? 1 : 0));
}

/// Canonical non-zero 32-bit face-face topological feature ID (bit 31 = 0).
[[nodiscard]] BOIL_FORCE_INLINE uint32_t pack_face_feature(
	uint32_t kind,
	uint32_t ref_is_a,
	uint32_t ref_face,
	uint32_t inc_face,
	uint32_t inc_edge_or_vtx,
	uint32_t in_ref_edge,
	uint32_t out_ref_edge) noexcept
{
	return (in_ref_edge & 0xFu)
	     | ((out_ref_edge & 0xFu) << 4u)
	     | ((inc_edge_or_vtx & 0xFu) << 8u)
	     | ((ref_face & 0x7u) << 12u)
	     | ((inc_face & 0x7u) << 15u)
	     | ((ref_is_a & 0x1u) << 18u)
	     | ((kind & 0x3u) << 19u);
}

/// Canonical non-zero 32-bit edge-edge topological feature ID (bit 31 = 1).
[[nodiscard]] BOIL_FORCE_INLINE uint32_t pack_edge_feature(uint32_t edge_a, uint32_t edge_b) noexcept {
	return 0x8000'0000u | ((edge_a & 0xFu) << 4u) | (edge_b & 0xFu);
}

/// Incident face vertex expressed in 2D reference-face local coordinates `(x, y, z)`.
/// `edge_id` records the topological edge leaving this vertex (`0..11` = incident edge,
/// `0x80 | ref_edge` = reference clip boundary edge).
struct ClipVert2D {
	float x = 0.0f;
	float y = 0.0f;
	float z = 0.0f;
	uint8_t in_ref = 0xFu;
	uint8_t out_ref = 0xFu;
	uint8_t inc_id = 0u;
	uint8_t kind = 1u;
	uint8_t edge_id = 0u;
};

[[nodiscard]] BOIL_FORCE_INLINE ClipVert2D make_clipped_vert(
	float x, float y, float z, uint8_t prev_edge_id, uint8_t ref_edge_id, bool exiting) noexcept
{
	ClipVert2D v{};
	v.x = x;
	v.y = y;
	v.z = z;
	if ((prev_edge_id & 0x80u) != 0u) {
		// Reference corner formed by crossing a previous reference clip edge and `ref_edge_id`.
		v.kind = 3u;
		v.inc_id = 0u;
		const uint8_t other_ref = static_cast<uint8_t>(prev_edge_id & 0xFu);
		v.in_ref = exiting ? other_ref : ref_edge_id;
		v.out_ref = exiting ? ref_edge_id : other_ref;
	} else {
		// Incident edge crossing `ref_edge_id`.
		v.kind = 2u;
		v.inc_id = static_cast<uint8_t>(prev_edge_id & 0xFu);
		v.in_ref = exiting ? 0xFu : ref_edge_id;
		v.out_ref = exiting ? ref_edge_id : 0xFu;
	}
	v.edge_id = exiting ? static_cast<uint8_t>(0x80u | ref_edge_id) : prev_edge_id;
	return v;
}

/// Exact 2D axis-aligned Sutherland-Hodgman clip against `x >= -hx`, `x <= hx`, `y >= -hy`, or `y <= hy`.
/// Uses inclusive `<=` inside checks (fixes ODE's `<` drop bug) and exact boundary snapping.
template <int Axis, bool IsMax>
[[nodiscard]] BOIL_FORCE_INLINE uint32_t clip_poly_aabb_plane(
	const ClipVert2D *in,
	uint32_t in_n,
	float bound,
	uint8_t ref_edge_id,
	ClipVert2D *out) noexcept
{
	if (in_n == 0u) {
		return 0u;
	}
	constexpr uint32_t kCap = 16u;
	uint32_t out_n = 0u;
	ClipVert2D prev = in[in_n - 1u];
	const float prev_coord = (Axis == 0) ? prev.x : prev.y;
	float prev_d = IsMax ? (prev_coord - bound) : (bound - prev_coord);
	bool prev_in = (prev_d <= 0.0f);

	for (uint32_t i = 0u; i < in_n; ++i) {
		const ClipVert2D curr = in[i];
		const float curr_coord = (Axis == 0) ? curr.x : curr.y;
		const float curr_d = IsMax ? (curr_coord - bound) : (bound - curr_coord);
		const bool curr_in = (curr_d <= 0.0f);

		if (curr_in != prev_in && out_n < kCap) {
			const float denom = prev_d - curr_d;
			const float t = (std::abs(denom) > 1.0e-12f) ? clampf(prev_d / denom, 0.0f, 1.0f) : 0.0f;
			// Skip duplicate vertices when a vertex sits strictly on +-bound on exit or entry.
			if (!(prev_in && t <= 0.0f) && !(curr_in && t >= 1.0f)) {
				const float hit_x = (Axis == 0) ? bound : (prev.x + (curr.x - prev.x) * t);
				const float hit_y = (Axis == 1) ? bound : (prev.y + (curr.y - prev.y) * t);
				const float hit_z = prev.z + (curr.z - prev.z) * t;
				out[out_n++] = make_clipped_vert(hit_x, hit_y, hit_z, prev.edge_id, ref_edge_id, prev_in);
			}
		}
		if (curr_in && out_n < kCap) {
			out[out_n++] = curr;
		}
		prev = curr;
		prev_d = curr_d;
		prev_in = curr_in;
	}
	return out_n;
}

[[nodiscard]] BOIL_FORCE_INLINE float cross2d(float ax, float ay, float bx, float by) noexcept {
	return ax * by - ay * bx;
}

/// 2D Gregorius 4-point reduction in reference-face space (zero sqrt, zero atan2, CCW output).
uint32_t reduce_2d_gregorius_to_4(
	const float *px,
	const float *py,
	const float *depths,
	const uint32_t *feats,
	uint32_t count,
	uint32_t out_idx[4]) noexcept
{
	if (count <= 4u) {
		for (uint32_t i = 0u; i < count; ++i) {
			out_idx[i] = i;
		}
		return count;
	}

	// i0: deepest candidate (tolerance + feature ID tie-break suppresses frame-to-frame jitter).
	uint32_t i0 = 0u;
	for (uint32_t i = 1u; i < count; ++i) {
		if (depths[i] > depths[i0] + 1.0e-5f ||
		    (std::abs(depths[i] - depths[i0]) <= 1.0e-5f && feats[i] < feats[i0])) {
			i0 = i;
		}
	}

	// i1: farthest from i0 in reference tangent plane.
	uint32_t i1 = (i0 == 0u) ? 1u : 0u;
	float best_d2 = -1.0f;
	for (uint32_t i = 0u; i < count; ++i) {
		if (i == i0) continue;
		const float dx = px[i] - px[i0];
		const float dy = py[i] - py[i0];
		const float d2 = dx * dx + dy * dy;
		if (d2 > best_d2 || (d2 == best_d2 && feats[i] < feats[i1])) {
			best_d2 = d2;
			i1 = i;
		}
	}

	// i2: maximizes signed triangle area |cross2d(p1 - p0, p - p0)|.
	uint32_t i2 = 0u;
	while (i2 == i0 || i2 == i1) ++i2;
	float best_area = -1.0f;
	const float e01x = px[i1] - px[i0];
	const float e01y = py[i1] - py[i0];
	for (uint32_t i = 0u; i < count; ++i) {
		if (i == i0 || i == i1) continue;
		const float area = std::abs(cross2d(e01x, e01y, px[i] - px[i0], py[i] - py[i0]));
		if (area > best_area || (area == best_area && feats[i] < feats[i2])) {
			best_area = area;
			i2 = i;
		}
	}

	// Ensure CCW winding for (i0, i1, i2).
	if (cross2d(e01x, e01y, px[i2] - px[i0], py[i2] - py[i0]) < 0.0f) {
		std::swap(i1, i2);
	}

	// i3: maximizes exterior overhang area max(-a0, -a1, -a2) outside CCW triangle (i0, i1, i2).
	const float d01x = px[i1] - px[i0], d01y = py[i1] - py[i0];
	const float d12x = px[i2] - px[i1], d12y = py[i2] - py[i1];
	const float d20x = px[i0] - px[i2], d20y = py[i0] - py[i2];

	uint32_t i3 = 0u;
	while (i3 == i0 || i3 == i1 || i3 == i2) ++i3;
	float best_ext = 0.0f;
	int best_edge = -1;
	uint32_t fallback_i3 = i3;
	float fallback_d2 = -1.0f;

	for (uint32_t i = 0u; i < count; ++i) {
		if (i == i0 || i == i1 || i == i2) continue;
		const float a0 = cross2d(d01x, d01y, px[i] - px[i0], py[i] - py[i0]);
		const float a1 = cross2d(d12x, d12y, px[i] - px[i1], py[i] - py[i1]);
		const float a2 = cross2d(d20x, d20y, px[i] - px[i2], py[i] - py[i2]);

		float ext = -a0;
		int edge = 0;
		if (-a1 > ext) { ext = -a1; edge = 1; }
		if (-a2 > ext) { ext = -a2; edge = 2; }
		if (ext > best_ext || (ext == best_ext && best_edge >= 0 && feats[i] < feats[i3])) {
			best_ext = ext;
			best_edge = edge;
			i3 = i;
		}
		const float dx = px[i] - px[i0];
		const float dy = py[i] - py[i0];
		const float d2 = dx * dx + dy * dy;
		if (d2 > fallback_d2) {
			fallback_d2 = d2;
			fallback_i3 = i;
		}
	}

	if (best_edge == 0) {
		out_idx[0] = i0; out_idx[1] = i3; out_idx[2] = i1; out_idx[3] = i2;
	} else if (best_edge == 1) {
		out_idx[0] = i0; out_idx[1] = i1; out_idx[2] = i3; out_idx[3] = i2;
	} else if (best_edge == 2) {
		out_idx[0] = i0; out_idx[1] = i1; out_idx[2] = i2; out_idx[3] = i3;
	} else {
		// Degenerate collinear/duplicate cluster: keep farthest remaining point cleanly.
		out_idx[0] = i0; out_idx[1] = i1; out_idx[2] = i2; out_idx[3] = fallback_i3;
	}
	return 4u;
}

template <bool Rounded>
[[nodiscard]] bool collide_box_box_sat_neon_impl(
	const BoxDesc &a,
	const SimdMat44 &tf_a,
	const BoxDesc &b,
	const SimdMat44 &tf_b,
	float contact_slop,
	float ra,
	float rb,
	ContactPatch &out_patch) noexcept
{
	const float slop = std::max(kMinContactSlop, contact_slop);
	const float r_sum = Rounded ? (ra + rb) : 0.0f;

	// Core half-extents (subtract convex_radius only on Rounded instantiation).
	const float ha0 = Rounded ? std::max(0.0f, a.half_extents.x() - ra) : a.half_extents.x();
	const float ha1 = Rounded ? std::max(0.0f, a.half_extents.y() - ra) : a.half_extents.y();
	const float ha2 = Rounded ? std::max(0.0f, a.half_extents.z() - ra) : a.half_extents.z();
	const float hb0 = Rounded ? std::max(0.0f, b.half_extents.x() - rb) : b.half_extents.x();
	const float hb1 = Rounded ? std::max(0.0f, b.half_extents.y() - rb) : b.half_extents.y();
	const float hb2 = Rounded ? std::max(0.0f, b.half_extents.z() - rb) : b.half_extents.z();

	const float32x4_t zero_v = vdupq_n_f32(0.0f);
	const float32x4_t neg_slop_v = vdupq_n_f32(-slop);
	const float32x4_t rsum_v = Rounded ? vdupq_n_f32(r_sum) : zero_v;
	const float32x4_t ha_v = {ha0, ha1, ha2, 0.0f};
	const float32x4_t hb_v = {hb0, hb1, hb2, 0.0f};

	// Orthonormal basis columns directly from SimdMat44 (zero redundant normalized_or calls).
	const float32x4_t ua0 = tf_a.c[0].v;
	const float32x4_t ua1 = tf_a.c[1].v;
	const float32x4_t ua2 = tf_a.c[2].v;
	const float32x4_t ub0 = tf_b.c[0].v;
	const float32x4_t ub1 = tf_b.c[1].v;
	const float32x4_t ub2 = tf_b.c[2].v;

	// Transpose U_A into rows uat_x/y/z so all 12 projections (t_a, c0, c1, c2) use zero horizontal adds.
	const float32x4_t t0 = vtrn1q_f32(ua0, ua1);
	const float32x4_t t1 = vtrn2q_f32(ua0, ua1);
	const float32x4_t t2 = vtrn1q_f32(ua2, zero_v);
	const float32x4_t t3 = vtrn2q_f32(ua2, zero_v);
	const float32x4_t uat_x = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
	const float32x4_t uat_y = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
	const float32x4_t uat_z = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));

	auto project_to_a = [&](float32x4_t v) noexcept -> float32x4_t {
		const float32x4_t p0 = vmulq_f32(uat_x, vdupq_laneq_f32(v, 0));
		const float32x4_t p1 = boil_fmaq_f32(p0, uat_y, vdupq_laneq_f32(v, 1));
		return boil_fmaq_f32(p1, uat_z, vdupq_laneq_f32(v, 2));
	};

	const float32x4_t d_v = vsubq_f32(tf_b.c[3].v, tf_a.c[3].v);
	const float32x4_t t_a_v = project_to_a(d_v);
	const float32x4_t c0 = project_to_a(ub0);
	const float32x4_t c1 = project_to_a(ub1);
	const float32x4_t c2 = project_to_a(ub2);

	// Step 1: Test all 3 Box A face axes simultaneously (zero sqrts, zero horizontal adds).
	const float32x4_t abs_c0 = vabsq_f32(c0);
	const float32x4_t abs_c1 = vabsq_f32(c1);
	const float32x4_t abs_c2 = vabsq_f32(c2);
	const float32x4_t rb_on_a = boil_fmaq_f32(
		boil_fmaq_f32(vmulq_n_f32(abs_c0, hb0), abs_c1, vdupq_n_f32(hb1)),
		abs_c2, vdupq_n_f32(hb2));
	const float32x4_t ha_sum = Rounded ? vaddq_f32(ha_v, rsum_v) : ha_v;
	const float32x4_t pen_a = vsubq_f32(vaddq_f32(ha_sum, rb_on_a), vabsq_f32(t_a_v));
	if (vmaxvq_u32(vcltq_f32(vsetq_lane_f32(1.0f, pen_a, 3), neg_slop_v)) != 0u) {
		out_patch = ContactPatch{};
		return true;
	}

	// Transpose R columns [c0, c1, c2] into rows [r0, r1, r2], where r[i][j] = dot(ua[i], ub[j]).
	const float32x4_t s0 = vtrn1q_f32(c0, c1);
	const float32x4_t s1 = vtrn2q_f32(c0, c1);
	const float32x4_t s2 = vtrn1q_f32(c2, zero_v);
	const float32x4_t s3 = vtrn2q_f32(c2, zero_v);
	const float32x4_t r0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(s0), vreinterpretq_f64_f32(s2)));
	const float32x4_t r1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(s1), vreinterpretq_f64_f32(s3)));
	const float32x4_t r2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(s0), vreinterpretq_f64_f32(s2)));
	const float32x4_t abs_r0 = vabsq_f32(r0);
	const float32x4_t abs_r1 = vabsq_f32(r1);
	const float32x4_t abs_r2 = vabsq_f32(r2);

	// Step 2: Test all 3 Box B face axes simultaneously (zero sqrts, zero horizontal adds).
	const float32x4_t t_b_v = boil_fmaq_f32(
		boil_fmaq_f32(vmulq_f32(r0, vdupq_laneq_f32(t_a_v, 0)), r1, vdupq_laneq_f32(t_a_v, 1)),
		r2, vdupq_laneq_f32(t_a_v, 2));
	const float32x4_t ra_on_b = boil_fmaq_f32(
		boil_fmaq_f32(vmulq_n_f32(abs_r0, ha0), abs_r1, vdupq_n_f32(ha1)),
		abs_r2, vdupq_n_f32(ha2));
	const float32x4_t hb_sum = Rounded ? vaddq_f32(hb_v, rsum_v) : hb_v;
	const float32x4_t pen_b = vsubq_f32(vaddq_f32(ra_on_b, hb_sum), vabsq_f32(t_b_v));
	if (vmaxvq_u32(vcltq_f32(vsetq_lane_f32(1.0f, pen_b, 3), neg_slop_v)) != 0u) {
		out_patch = ContactPatch{};
		return true;
	}

	alignas(16) float pa_arr[4], pb_arr[4], t_a[4], t_b[4];
	vst1q_f32(pa_arr, pen_a);
	vst1q_f32(pb_arr, pen_b);
	vst1q_f32(t_a, t_a_v);
	vst1q_f32(t_b, t_b_v);

	float best_face_pen = pa_arr[0];
	int best_face_axis = 0;
	if (pa_arr[1] < best_face_pen) { best_face_pen = pa_arr[1]; best_face_axis = 1; }
	if (pa_arr[2] < best_face_pen) { best_face_pen = pa_arr[2]; best_face_axis = 2; }
	if (pb_arr[0] < best_face_pen) { best_face_pen = pb_arr[0]; best_face_axis = 3; }
	if (pb_arr[1] < best_face_pen) { best_face_pen = pb_arr[1]; best_face_axis = 4; }
	if (pb_arr[2] < best_face_pen) { best_face_pen = pb_arr[2]; best_face_axis = 5; }

	// Step 3: Test all 9 edge-edge axes A_i x B_j (3 axes per NEON batch, zero-sqrt early-out).
	const float32x4_t r_rows[3] = {r0, r1, r2};
	const float32x4_t abs_rows[3] = {abs_r0, abs_r1, abs_r2};
	const float ha[3] = {ha0, ha1, ha2};
	const float hb[3] = {hb0, hb1, hb2};
	const float32x4_t hb_j1 = {hb1, hb2, hb0, 0.0f};
	const float32x4_t hb_j2 = {hb2, hb0, hb1, 0.0f};
	const float32x4_t par_sq_v = vdupq_n_f32(kParallelSq);
	const float sep_bound = r_sum + slop;
	const float32x4_t sep_bound_sq_v = vdupq_n_f32(sep_bound * sep_bound);
	const float32x4_t inf_v = vdupq_n_f32(kNoPenSentinel);
	static constexpr uint32_t kLane012Arr[4] = {0xFFFF'FFFFu, 0xFFFF'FFFFu, 0xFFFF'FFFFu, 0u};
	const uint32x4_t lane012_mask = vld1q_u32(kLane012Arr);

	float32x4_t best_edge_pen_v = inf_v;
	uint32x4_t best_edge_id_v = vdupq_n_u32(0xFFFFFFFFu);

	for (int i = 0; i < 3; ++i) {
		const int i1 = (i + 1) % 3;
		const int i2 = (i + 2) % 3;
		const float32x4_t ri_abs = abs_rows[i];
		const float32x4_t ri_rot1 = __builtin_shufflevector(ri_abs, ri_abs, 1, 2, 0, 3);
		const float32x4_t ri_rot2 = __builtin_shufflevector(ri_abs, ri_abs, 2, 0, 1, 3);

		const float32x4_t sdist = boil_fmsq_f32(
			vmulq_n_f32(r_rows[i1], t_a[i2]), r_rows[i2], vdupq_n_f32(t_a[i1]));
		const float32x4_t dist = vabsq_f32(sdist);
		const float32x4_t ra_ext = boil_fmaq_f32(
			vmulq_n_f32(abs_rows[i2], ha[i1]), abs_rows[i1], vdupq_n_f32(ha[i2]));
		const float32x4_t rb_ext = boil_fmaq_f32(
			vmulq_f32(hb_j1, ri_rot2), hb_j2, ri_rot1);
		const float32x4_t unnorm_pen = vsubq_f32(vaddq_f32(ra_ext, rb_ext), dist);
		// Cancellation-free squared axis length: r[i1]^2 + r[i2]^2 (never 1 - r[i]^2).
		const float32x4_t len2 = boil_fmaq_f32(
			vmulq_f32(r_rows[i1], r_rows[i1]), r_rows[i2], r_rows[i2]);

		const uint32x4_t valid = vandq_u32(vcgeq_f32(len2, par_sq_v), lane012_mask);
		// Zero-sqrt exact early-out: unnorm_pen < -(r_sum + slop) * sqrt(len2).
		const uint32x4_t neg_pen = vcltq_f32(unnorm_pen, zero_v);
		const uint32x4_t far_sep = vcgtq_f32(
			vmulq_f32(unnorm_pen, unnorm_pen), vmulq_f32(sep_bound_sq_v, len2));
		if (vmaxvq_u32(vandq_u32(valid, vandq_u32(neg_pen, far_sep))) != 0u) {
			out_patch = ContactPatch{};
			return true;
		}

		// Exact hardware sqrt + div only on axes that survived separation (bit-exact across M1-M5/A15-A19).
		const float32x4_t len = vsqrtq_f32(vmaxq_f32(len2, par_sq_v));
		const float32x4_t pen_raw = vdivq_f32(unnorm_pen, len);
		const float32x4_t pen_edge = Rounded ? vaddq_f32(pen_raw, rsum_v) : pen_raw;
		const float32x4_t masked_pen = vbslq_f32(valid, pen_edge, inf_v);

		const uint32_t base_id = static_cast<uint32_t>(i * 3);
		const uint32x4_t ids = {base_id, base_id + 1u, base_id + 2u, 0xFFFFFFFFu};
		const uint32x4_t better = vcltq_f32(masked_pen, best_edge_pen_v);
		best_edge_pen_v = vbslq_f32(better, masked_pen, best_edge_pen_v);
		best_edge_id_v = vbslq_u32(better, ids, best_edge_id_v);
	}

	alignas(16) float be_pen_arr[4];
	alignas(16) uint32_t be_id_arr[4];
	vst1q_f32(be_pen_arr, best_edge_pen_v);
	vst1q_u32(be_id_arr, best_edge_id_v);
	float best_edge_pen = be_pen_arr[0];
	uint32_t best_edge_idx = be_id_arr[0];
	if (be_pen_arr[1] < best_edge_pen) { best_edge_pen = be_pen_arr[1]; best_edge_idx = be_id_arr[1]; }
	if (be_pen_arr[2] < best_edge_pen) { best_edge_pen = be_pen_arr[2]; best_edge_idx = be_id_arr[2]; }

	// Materialize scalar R[3][3] only after passing all 15 separating axes.
	alignas(16) float r_mat[3][4];
	vst1q_f32(r_mat[0], r0);
	vst1q_f32(r_mat[1], r1);
	vst1q_f32(r_mat[2], r2);

	const SimdVec3 ua[3] = {SimdVec3(ua0), SimdVec3(ua1), SimdVec3(ua2)};
	const SimdVec3 ub[3] = {SimdVec3(ub0), SimdVec3(ub1), SimdVec3(ub2)};
	const SimdVec3 ca_pos = tf_a.translation();
	const SimdVec3 cb_pos = tf_b.translation();

	// Gregorius face-over-edge stability bias (scaled down for tiny boxes).
	const float min_dim = std::min(std::min(ha0, std::min(ha1, ha2)), std::min(hb0, std::min(hb1, hb2))) + r_sum;
	const float face_abs_tol = std::min(kMaxFaceAbsTol, kFaceAbsTolScale * min_dim);

	if (best_edge_idx != 0xFFFFFFFFu && best_edge_pen < best_face_pen * kFaceRelTol - face_abs_tol) {
		const int ei = static_cast<int>(best_edge_idx / 3u);
		const int ej = static_cast<int>(best_edge_idx % 3u);
		const int ei1 = (ei + 1) % 3, ei2 = (ei + 2) % 3;
		const int ej1 = (ej + 1) % 3, ej2 = (ej + 2) % 3;

		const float sdist_e = r_mat[ei1][ej] * t_a[ei2] - r_mat[ei2][ej] * t_a[ei1];
		const float sign_e = (sdist_e >= 0.0f) ? 1.0f : -1.0f;
		const float l2 = r_mat[ei1][ej] * r_mat[ei1][ej] + r_mat[ei2][ej] * r_mat[ei2][ej];
		const float inv_l = (l2 > 1.0e-12f) ? (sign_e / std::sqrt(l2)) : sign_e;
		const SimdVec3 best_edge_n = (ua[ei2] * r_mat[ei1][ej] - ua[ei1] * r_mat[ei2][ej]) * inv_l;

		// Edge endpoint signs derived algebraically from R (zero extra dot products).
		const int sa1 = (-sign_e * r_mat[ei2][ej] >= 0.0f) ? 1 : -1;
		const int sa2 = (sign_e * r_mat[ei1][ej] >= 0.0f) ? 1 : -1;
		const int sb1 = (-sign_e * r_mat[ei][ej2] >= 0.0f) ? 1 : -1;
		const int sb2 = (sign_e * r_mat[ei][ej1] >= 0.0f) ? 1 : -1;

		const SimdVec3 mid_a = ca_pos + ua[ei1] * (static_cast<float>(sa1) * ha[ei1]) + ua[ei2] * (static_cast<float>(sa2) * ha[ei2]);
		const SimdVec3 mid_b = cb_pos + ub[ej1] * (static_cast<float>(sb1) * hb[ej1]) + ub[ej2] * (static_cast<float>(sb2) * hb[ej2]);
		const uint32_t edge_a = box_edge_id(ei, ei1, sa1, sa2);
		const uint32_t edge_b = box_edge_id(ej, ej1, sb1, sb2);
		const uint32_t feat = pack_edge_feature(edge_a, edge_b);

		float s = 0.0f, t = 0.0f;
		SimdVec3 pa_c, pb_c;
		closest_points_segment_segment(
			mid_a - ua[ei] * ha[ei], mid_a + ua[ei] * ha[ei],
			mid_b - ub[ej] * hb[ej], mid_b + ub[ej] * hb[ej],
			s, t, pa_c, pb_c);

		if constexpr (Rounded) {
			if (s <= 1.0e-4f || s >= 1.0f - 1.0e-4f || t <= 1.0e-4f || t >= 1.0f - 1.0e-4f) {
				return false;
			}
			if (best_face_pen <= r_sum) {
				const SimdVec3 diff = pb_c - pa_c;
				const float dist_sq = diff.length_sq();
				if (dist_sq > (r_sum + slop) * (r_sum + slop)) {
					out_patch = ContactPatch{};
					return true;
				}
				const float dist = std::sqrt(dist_sq);
				const SimdVec3 n = (dist > kEps) ? (diff / dist) : best_edge_n;
				out_patch = ContactPatch{};
				out_patch.normal = n;
				out_patch.penetration = std::max(0.0f, r_sum - dist);
				out_patch.count = 1u;
				out_patch.points_a[0] = pa_c + n * ra;
				out_patch.points_b[0] = pb_c - n * rb;
				out_patch.feature_ids[0] = feat;
				return true;
			}
			out_patch = ContactPatch{};
			out_patch.normal = best_edge_n;
			out_patch.penetration = std::max(0.0f, best_edge_pen);
			out_patch.count = 1u;
			out_patch.points_a[0] = pa_c + best_edge_n * ra;
			out_patch.points_b[0] = pb_c - best_edge_n * rb;
			out_patch.feature_ids[0] = feat;
			return true;
		} else {
			out_patch = ContactPatch{};
			out_patch.normal = best_edge_n;
			out_patch.penetration = std::max(0.0f, best_edge_pen);
			out_patch.count = 1u;
			out_patch.points_a[0] = pa_c;
			out_patch.points_b[0] = pb_c;
			out_patch.feature_ids[0] = feat;
			return true;
		}
	}

	// Step 4: Express incident face directly in 2D reference-face local space using signed R.
	const bool ref_is_a = (best_face_axis < 3);
	const int ref_idx = ref_is_a ? best_face_axis : (best_face_axis - 3);
	const SimdVec3 *ref_ax = ref_is_a ? ua : ub;
	const float *ref_h = ref_is_a ? ha : hb;
	const float *inc_h = ref_is_a ? hb : ha;
	const SimdVec3 ref_c = ref_is_a ? ca_pos : cb_pos;
	const float inc_r = Rounded ? (ref_is_a ? rb : ra) : 0.0f;

	// best_face_n points A -> B; ref_n points outward from reference box toward incident box.
	const float dist_ref = ref_is_a ? t_a[ref_idx] : t_b[ref_idx];
	const SimdVec3 best_face_n = (dist_ref >= 0.0f) ? ref_ax[ref_idx] : -ref_ax[ref_idx];
	const float ref_sign = ref_is_a ? ((dist_ref >= 0.0f) ? 1.0f : -1.0f) : ((dist_ref >= 0.0f) ? -1.0f : 1.0f);
	const int ref_sign_i = (ref_sign >= 0.0f) ? 1 : -1;
	const uint32_t ref_face = box_face_id(ref_idx, ref_sign);

	const int ru_idx = (ref_idx + 1) % 3;
	const int rv_idx = (ref_idx + 2) % 3;
	const SimdVec3 ref_u = ref_ax[ru_idx];
	const SimdVec3 ref_v = ref_ax[rv_idx];
	const SimdVec3 ref_n = ref_is_a ? best_face_n : -best_face_n;
	const float hx = ref_h[ru_idx];
	const float hy = ref_h[rv_idx];
	const float hz = ref_h[ref_idx];

	auto r_ri = [&](int r, int c) noexcept -> float {
		return ref_is_a ? r_mat[r][c] : r_mat[c][r];
	};
	const float d_ri[3] = {
		ref_is_a ? t_a[0] : -t_b[0],
		ref_is_a ? t_a[1] : -t_b[1],
		ref_is_a ? t_a[2] : -t_b[2],
	};

	// Most anti-parallel incident face maximizes |dot(inc_ax[k], ref_n)| = |R_ri(ref_idx, k)|.
	int inc_idx = 0;
	float max_abs = std::abs(r_ri(ref_idx, 0));
	const float a1 = std::abs(r_ri(ref_idx, 1));
	const float a2 = std::abs(r_ri(ref_idx, 2));
	if (a1 > max_abs) { max_abs = a1; inc_idx = 1; }
	if (a2 > max_abs) { inc_idx = 2; }
	const float inc_dot_refn = ref_sign * r_ri(ref_idx, inc_idx);
	const float inc_sign = (inc_dot_refn > 0.0f) ? -1.0f : 1.0f;
	const int inc_sign_i = (inc_sign >= 0.0f) ? 1 : -1;
	const uint32_t inc_face = box_face_id(inc_idx, inc_sign);

	const int iu_idx = (inc_idx + 1) % 3;
	const int iv_idx = (inc_idx + 2) % 3;
	const float ix_u = r_ri(ru_idx, inc_idx), ix_v = r_ri(rv_idx, inc_idx), ix_n = ref_sign * r_ri(ref_idx, inc_idx);
	const float ex0 = inc_h[iu_idx] * r_ri(ru_idx, iu_idx);
	const float ey0 = inc_h[iu_idx] * r_ri(rv_idx, iu_idx);
	const float ez0 = inc_h[iu_idx] * (ref_sign * r_ri(ref_idx, iu_idx));
	const float ex1 = inc_h[iv_idx] * r_ri(ru_idx, iv_idx);
	const float ey1 = inc_h[iv_idx] * r_ri(rv_idx, iv_idx);
	const float ez1 = inc_h[iv_idx] * (ref_sign * r_ri(ref_idx, iv_idx));

	const float cx = d_ri[ru_idx] + (inc_sign * inc_h[inc_idx]) * ix_u;
	const float cy = d_ri[rv_idx] + (inc_sign * inc_h[inc_idx]) * ix_v;
	const float cz = (ref_sign * d_ri[ref_idx]) + (inc_sign * inc_h[inc_idx]) * ix_n;

	auto vtx_id = [&](int su, int sv) noexcept -> uint8_t {
		int bits = (inc_sign_i > 0) ? (1 << inc_idx) : 0;
		if (su > 0) bits |= (1 << iu_idx);
		if (sv > 0) bits |= (1 << iv_idx);
		return static_cast<uint8_t>(bits);
	};

	const uint32_t ref_is_a_bit = ref_is_a ? 1u : 0u;
	ClipVert2D buf_a[16], buf_b[16];
	buf_a[0] = {cx - ex0 - ex1, cy - ey0 - ey1, cz - ez0 - ez1, 0xFu, 0xFu, vtx_id(-1, -1), 1u,
	            static_cast<uint8_t>(box_edge_id(iu_idx, inc_idx, inc_sign_i, -1))};
	buf_a[1] = {cx + ex0 - ex1, cy + ey0 - ey1, cz + ez0 - ez1, 0xFu, 0xFu, vtx_id(+1, -1), 1u,
	            static_cast<uint8_t>(box_edge_id(iv_idx, inc_idx, inc_sign_i, +1))};
	buf_a[2] = {cx + ex0 + ex1, cy + ey0 + ey1, cz + ez0 + ez1, 0xFu, 0xFu, vtx_id(+1, +1), 1u,
	            static_cast<uint8_t>(box_edge_id(iu_idx, inc_idx, inc_sign_i, +1))};
	buf_a[3] = {cx - ex0 + ex1, cy - ey0 + ey1, cz - ez0 + ez1, 0xFu, 0xFu, vtx_id(-1, +1), 1u,
	            static_cast<uint8_t>(box_edge_id(iv_idx, inc_idx, inc_sign_i, -1))};

	// All-inside 4-bit outcode fast path: skip clipping AND reduction completely!
	uint32_t outcode = 0u;
	for (uint32_t i = 0u; i < 4u; ++i) {
		outcode |= (buf_a[i].x < -hx) ? 1u : 0u;
		outcode |= (buf_a[i].x > hx) ? 2u : 0u;
		outcode |= (buf_a[i].y < -hy) ? 4u : 0u;
		outcode |= (buf_a[i].y > hy) ? 8u : 0u;
	}

	const ClipVert2D *clipped = buf_a;
	uint32_t clip_n = 4u;
	if (outcode != 0u) {
		const uint8_t re_x_min = static_cast<uint8_t>(box_edge_id(rv_idx, ref_idx, ref_sign_i, -1));
		const uint8_t re_x_max = static_cast<uint8_t>(box_edge_id(rv_idx, ref_idx, ref_sign_i, +1));
		const uint8_t re_y_min = static_cast<uint8_t>(box_edge_id(ru_idx, ref_idx, ref_sign_i, -1));
		const uint8_t re_y_max = static_cast<uint8_t>(box_edge_id(ru_idx, ref_idx, ref_sign_i, +1));

		clip_n = clip_poly_aabb_plane<0, false>(buf_a, 4u, -hx, re_x_min, buf_b);
		clip_n = clip_poly_aabb_plane<0, true>(buf_b, clip_n, hx, re_x_max, buf_a);
		clip_n = clip_poly_aabb_plane<1, false>(buf_a, clip_n, -hy, re_y_min, buf_b);
		clip_n = clip_poly_aabb_plane<1, true>(buf_b, clip_n, hy, re_y_max, buf_a);
		clipped = buf_a;
	}

	float cx_cand[16], cy_cand[16], cz_cand[16], cd_cand[16];
	uint32_t feat_cand[16];
	uint32_t cand_n = 0u;
	float max_d = 0.0f;
	float max_raw_d = -1.0f;

	for (uint32_t i = 0u; i < clip_n; ++i) {
		const float depth = Rounded ? ((hz - clipped[i].z) + r_sum) : (hz - clipped[i].z);
		if (depth >= -slop) {
			cx_cand[cand_n] = clipped[i].x;
			cy_cand[cand_n] = clipped[i].y;
			cz_cand[cand_n] = clipped[i].z;
			const float clamped_d = std::max(0.0f, depth);
			cd_cand[cand_n] = clamped_d;
			feat_cand[cand_n] = pack_face_feature(
				clipped[i].kind, ref_is_a_bit, ref_face, inc_face,
				clipped[i].inc_id, clipped[i].in_ref, clipped[i].out_ref);
			if (clamped_d > max_d) max_d = clamped_d;
			if constexpr (Rounded) {
				if (depth > max_raw_d) max_raw_d = depth;
			}
			++cand_n;
		}
	}

	if constexpr (Rounded) {
		if (cand_n == 0u || (best_face_pen <= r_sum + slop && max_raw_d < best_face_pen - 1.0e-4f)) {
			return false;
		}
	} else {
		if (cand_n == 0u) {
			out_patch = ContactPatch{};
			return true;
		}
	}

	uint32_t pick[4] = {};
	const uint32_t out_count = (outcode == 0u && cand_n <= 4u)
		? [&]() noexcept { for (uint32_t i = 0u; i < cand_n; ++i) pick[i] = i; return cand_n; }()
		: reduce_2d_gregorius_to_4(cx_cand, cy_cand, cd_cand, feat_cand, cand_n, pick);

	out_patch = ContactPatch{};
	out_patch.normal = best_face_n;
	out_patch.penetration = max_d;
	out_patch.count = out_count;

	// Reconstruct world contact points ONLY for the <= 4 surviving points.
	for (uint32_t k = 0u; k < out_count; ++k) {
		const uint32_t idx = pick[k];
		const SimdVec3 pt_clip = ref_c + ref_u * cx_cand[idx] + ref_v * cy_cand[idx] + ref_n * cz_cand[idx];
		const SimdVec3 on_inc = Rounded ? (pt_clip - ref_n * inc_r) : pt_clip;
		const SimdVec3 on_ref = Rounded
			? (pt_clip + ref_n * (cd_cand[idx] - inc_r))
			: (pt_clip + ref_n * cd_cand[idx]);
		out_patch.points_a[k] = ref_is_a ? on_ref : on_inc;
		out_patch.points_b[k] = ref_is_a ? on_inc : on_ref;
		out_patch.feature_ids[k] = feat_cand[idx];
	}
	return true;
}

} // namespace

ContactPatch collide_box_box_sat_neon(
	const BoxDesc &a,
	const SimdMat44 &tf_a,
	const BoxDesc &b,
	const SimdMat44 &tf_b,
	float contact_slop) noexcept
{
	ContactPatch patch;
	(void)collide_box_box_sat_neon_impl<false>(a, tf_a, b, tf_b, contact_slop, 0.0f, 0.0f, patch);
	return patch;
}

bool collide_box_box_rounded_sat_neon(
	const BoxDesc &a,
	const SimdMat44 &tf_a,
	const BoxDesc &b,
	const SimdMat44 &tf_b,
	float contact_slop,
	ContactPatch &out_patch) noexcept
{
	const float min_ha = std::min(a.half_extents.x(), std::min(a.half_extents.y(), a.half_extents.z()));
	const float min_hb = std::min(b.half_extents.x(), std::min(b.half_extents.y(), b.half_extents.z()));
	const float ra = clampf(a.convex_radius, 0.0f, std::max(0.0f, min_ha));
	const float rb = clampf(b.convex_radius, 0.0f, std::max(0.0f, min_hb));
	if (ra == 0.0f && rb == 0.0f) {
		return collide_box_box_sat_neon_impl<false>(a, tf_a, b, tf_b, contact_slop, 0.0f, 0.0f, out_patch);
	}
	return collide_box_box_sat_neon_impl<true>(a, tf_a, b, tf_b, contact_slop, ra, rb, out_patch);
}

} // namespace boil::geom

// Boil Physics Engine — Layer 5A 4-Wide NEON AoSoA Contact Velocity Solver Kernels
// SPDX-License-Identifier: MIT

#include "L5_domains/rigid/contact_solver_simd.hpp"

#include "L5_domains/rigid/contact_solver.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>

namespace boil::rigid {

namespace {

inline constexpr uint32_t kMinParallelBatchManifolds = 64u;
inline constexpr uint32_t kBundleChunkAlign = 8u; // 8 * 112 B = 896 B = 7 exact 128 B cache lines

[[nodiscard]] BOIL_FORCE_INLINE float32x4_t max_std_f32(float32x4_t a, float32x4_t b) noexcept {
	// Matches C++ std::max(a, b): returns a when b is NaN or b <= a (never propagates NaN from b).
	return vbslq_f32(vcgtq_f32(b, a), b, a);
}

[[nodiscard]] BOIL_FORCE_INLINE float32x4_t min_std_f32(float32x4_t a, float32x4_t b) noexcept {
	// Matches C++ std::min(a, b): returns a when b is NaN or b >= a (never propagates NaN from b).
	return vbslq_f32(vcltq_f32(b, a), b, a);
}

[[nodiscard]] BOIL_FORCE_INLINE float32x4_t dot3_q(
	float32x4_t ax, float32x4_t ay, float32x4_t az,
	float32x4_t bx, float32x4_t by, float32x4_t bz) noexcept
{
	return math::boil_fmaq_f32(math::boil_fmaq_f32(vmulq_f32(ax, bx), ay, by), az, bz);
}

BOIL_FORCE_INLINE void transpose4x4_f32(
	float32x4_t r0, float32x4_t r1, float32x4_t r2, float32x4_t r3,
	float32x4_t &c0, float32x4_t &c1, float32x4_t &c2, float32x4_t &c3) noexcept
{
	const float32x4_t t0 = vtrn1q_f32(r0, r1), t1 = vtrn2q_f32(r0, r1);
	const float32x4_t t2 = vtrn1q_f32(r2, r3), t3 = vtrn2q_f32(r2, r3);
	c0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
	c1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
	c2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
	c3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}

BOIL_FORCE_INLINE void gather_vel4(
	const HotVelBody *__restrict__ bodies, const uint32_t idx[4],
	float32x4_t &vx, float32x4_t &vy, float32x4_t &vz, float32x4_t &invm,
	float32x4_t &wx, float32x4_t &wy, float32x4_t &wz, float32x4_t &dof_raw) noexcept
{
	transpose4x4_f32(
		vld1q_f32(&bodies[idx[0]].vx), vld1q_f32(&bodies[idx[1]].vx),
		vld1q_f32(&bodies[idx[2]].vx), vld1q_f32(&bodies[idx[3]].vx),
		vx, vy, vz, invm);
	float32x4_t w0, w1, w2, w3;
	std::memcpy(&w0, &bodies[idx[0]].wx, 16u);
	std::memcpy(&w1, &bodies[idx[1]].wx, 16u);
	std::memcpy(&w2, &bodies[idx[2]].wx, 16u);
	std::memcpy(&w3, &bodies[idx[3]].wx, 16u);
	transpose4x4_f32(w0, w1, w2, w3, wx, wy, wz, dof_raw);
}

BOIL_FORCE_INLINE void scatter_vel4(
	HotVelBody *__restrict__ bodies, const uint32_t idx[4],
	float32x4_t vx, float32x4_t vy, float32x4_t vz, float32x4_t invm,
	float32x4_t wx, float32x4_t wy, float32x4_t wz, float32x4_t dof_raw) noexcept
{
	float32x4_t v0, v1, v2, v3, w0, w1, w2, w3;
	transpose4x4_f32(vx, vy, vz, invm, v0, v1, v2, v3);
	vst1q_f32(&bodies[idx[0]].vx, v0); vst1q_f32(&bodies[idx[1]].vx, v1);
	vst1q_f32(&bodies[idx[2]].vx, v2); vst1q_f32(&bodies[idx[3]].vx, v3);
	transpose4x4_f32(wx, wy, wz, dof_raw, w0, w1, w2, w3);
	std::memcpy(&bodies[idx[0]].wx, &w0, 16u); std::memcpy(&bodies[idx[1]].wx, &w1, 16u);
	std::memcpy(&bodies[idx[2]].wx, &w2, 16u); std::memcpy(&bodies[idx[3]].wx, &w3, 16u);
}

void warm_start_two_body4(
	HotVelBody *__restrict__ bodies, const TwoBodyPrestep4 &__restrict__ ro, const ImpulseBlock4 &__restrict__ rw) noexcept
{
	const float32x4_t ln0 = vld1q_f32(rw.lambda_n[0]), ln1 = vld1q_f32(rw.lambda_n[1]);
	const float32x4_t ln2 = vld1q_f32(rw.lambda_n[2]), ln3 = vld1q_f32(rw.lambda_n[3]);
	const float32x4_t sum_n = vaddq_f32(vaddq_f32(ln0, ln1), vaddq_f32(ln2, ln3));
	const float32x4_t t1i = vld1q_f32(rw.t1_imp), t2i = vld1q_f32(rw.t2_imp), zero = vdupq_n_f32(0.0f);
	const uint32x4_t nz = vorrq_u32(
		vmvnq_u32(vceqq_f32(sum_n, zero)),
		vorrq_u32(vmvnq_u32(vceqq_f32(t1i, zero)), vmvnq_u32(vceqq_f32(t2i, zero))));
	if (vmaxvq_u32(nz) == 0u) return;

	float32x4_t va_x, va_y, va_z, inv_ma, wa_x, wa_y, wa_z, dof_a;
	float32x4_t vb_x, vb_y, vb_z, inv_mb, wb_x, wb_y, wb_z, dof_b;
	gather_vel4(bodies, ro.body_a, va_x, va_y, va_z, inv_ma, wa_x, wa_y, wa_z, dof_a);
	gather_vel4(bodies, ro.body_b, vb_x, vb_y, vb_z, inv_mb, wb_x, wb_y, wb_z, dof_b);

	const float32x4_t lix = math::boil_fmaq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.nx), sum_n), vld1q_f32(ro.t1x), t1i), vld1q_f32(ro.t2x), t2i);
	const float32x4_t liy = math::boil_fmaq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.ny), sum_n), vld1q_f32(ro.t1y), t1i), vld1q_f32(ro.t2y), t2i);
	const float32x4_t liz = math::boil_fmaq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.nz), sum_n), vld1q_f32(ro.t1z), t1i), vld1q_f32(ro.t2z), t2i);
	va_x = math::boil_fmsq_f32(va_x, lix, inv_ma); va_y = math::boil_fmsq_f32(va_y, liy, inv_ma); va_z = math::boil_fmsq_f32(va_z, liz, inv_ma);
	vb_x = math::boil_fmaq_f32(vb_x, lix, inv_mb); vb_y = math::boil_fmaq_f32(vb_y, liy, inv_mb); vb_z = math::boil_fmaq_f32(vb_z, liz, inv_mb);

	const float32x4_t sa1 = vaddq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha1[0]), ln0), vld1q_f32(ro.alpha1[1]), ln1),
		math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha1[2]), ln2), vld1q_f32(ro.alpha1[3]), ln3));
	const float32x4_t sa2 = vaddq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha2[0]), ln0), vld1q_f32(ro.alpha2[1]), ln1),
		math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha2[2]), ln2), vld1q_f32(ro.alpha2[3]), ln3));
	const float32x4_t sb1 = vaddq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.beta1[0]), ln0), vld1q_f32(ro.beta1[1]), ln1),
		math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.beta1[2]), ln2), vld1q_f32(ro.beta1[3]), ln3));
	const float32x4_t sb2 = vaddq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.beta2[0]), ln0), vld1q_f32(ro.beta2[1]), ln1),
		math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.beta2[2]), ln2), vld1q_f32(ro.beta2[3]), ln3));

	const float32x4_t s_an = vld1q_f32(ro.s_an), s_bn = vld1q_f32(ro.s_bn);
	const float32x4_t ta1 = math::boil_fmsq_f32(sa1, s_an, t2i), ta2 = math::boil_fmaq_f32(sa2, s_an, t1i);
	const float32x4_t tan = math::boil_fmsq_f32(vmulq_f32(vld1q_f32(ro.s_a1), t2i), vld1q_f32(ro.s_a2), t1i);
	wa_x = math::boil_fmsq_f32(math::boil_fmsq_f32(math::boil_fmsq_f32(wa_x, vld1q_f32(ro.ua1x), ta1), vld1q_f32(ro.ua2x), ta2), vld1q_f32(ro.uanx), tan);
	wa_y = math::boil_fmsq_f32(math::boil_fmsq_f32(math::boil_fmsq_f32(wa_y, vld1q_f32(ro.ua1y), ta1), vld1q_f32(ro.ua2y), ta2), vld1q_f32(ro.uany), tan);
	wa_z = math::boil_fmsq_f32(math::boil_fmsq_f32(math::boil_fmsq_f32(wa_z, vld1q_f32(ro.ua1z), ta1), vld1q_f32(ro.ua2z), ta2), vld1q_f32(ro.uanz), tan);

	const float32x4_t tb1 = math::boil_fmsq_f32(sb1, s_bn, t2i), tb2 = math::boil_fmaq_f32(sb2, s_bn, t1i);
	const float32x4_t tbn = math::boil_fmsq_f32(vmulq_f32(vld1q_f32(ro.s_b1), t2i), vld1q_f32(ro.s_b2), t1i);
	wb_x = math::boil_fmaq_f32(math::boil_fmaq_f32(math::boil_fmaq_f32(wb_x, vld1q_f32(ro.ub1x), tb1), vld1q_f32(ro.ub2x), tb2), vld1q_f32(ro.ubnx), tbn);
	wb_y = math::boil_fmaq_f32(math::boil_fmaq_f32(math::boil_fmaq_f32(wb_y, vld1q_f32(ro.ub1y), tb1), vld1q_f32(ro.ub2y), tb2), vld1q_f32(ro.ubny), tbn);
	wb_z = math::boil_fmaq_f32(math::boil_fmaq_f32(math::boil_fmaq_f32(wb_z, vld1q_f32(ro.ub1z), tb1), vld1q_f32(ro.ub2z), tb2), vld1q_f32(ro.ubnz), tbn);

	scatter_vel4(bodies, ro.body_a, va_x, va_y, va_z, inv_ma, wa_x, wa_y, wa_z, dof_a);
	scatter_vel4(bodies, ro.body_b, vb_x, vb_y, vb_z, inv_mb, wb_x, wb_y, wb_z, dof_b);
}

void warm_start_one_body4(
	HotVelBody *__restrict__ bodies, const OneBodyPrestep4 &__restrict__ ro, const ImpulseBlock4 &__restrict__ rw) noexcept
{
	const float32x4_t ln0 = vld1q_f32(rw.lambda_n[0]), ln1 = vld1q_f32(rw.lambda_n[1]);
	const float32x4_t ln2 = vld1q_f32(rw.lambda_n[2]), ln3 = vld1q_f32(rw.lambda_n[3]);
	const float32x4_t sum_n = vaddq_f32(vaddq_f32(ln0, ln1), vaddq_f32(ln2, ln3));
	const float32x4_t t1i = vld1q_f32(rw.t1_imp), t2i = vld1q_f32(rw.t2_imp), zero = vdupq_n_f32(0.0f);
	const uint32x4_t nz = vorrq_u32(
		vmvnq_u32(vceqq_f32(sum_n, zero)),
		vorrq_u32(vmvnq_u32(vceqq_f32(t1i, zero)), vmvnq_u32(vceqq_f32(t2i, zero))));
	if (vmaxvq_u32(nz) == 0u) return;

	float32x4_t va_x, va_y, va_z, inv_ma, wa_x, wa_y, wa_z, dof_a;
	gather_vel4(bodies, ro.body_a, va_x, va_y, va_z, inv_ma, wa_x, wa_y, wa_z, dof_a);

	const float32x4_t lix = math::boil_fmaq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.nx), sum_n), vld1q_f32(ro.t1x), t1i), vld1q_f32(ro.t2x), t2i);
	const float32x4_t liy = math::boil_fmaq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.ny), sum_n), vld1q_f32(ro.t1y), t1i), vld1q_f32(ro.t2y), t2i);
	const float32x4_t liz = math::boil_fmaq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.nz), sum_n), vld1q_f32(ro.t1z), t1i), vld1q_f32(ro.t2z), t2i);
	va_x = math::boil_fmsq_f32(va_x, lix, inv_ma); va_y = math::boil_fmsq_f32(va_y, liy, inv_ma); va_z = math::boil_fmsq_f32(va_z, liz, inv_ma);

	const float32x4_t sa1 = vaddq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha1[0]), ln0), vld1q_f32(ro.alpha1[1]), ln1),
		math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha1[2]), ln2), vld1q_f32(ro.alpha1[3]), ln3));
	const float32x4_t sa2 = vaddq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha2[0]), ln0), vld1q_f32(ro.alpha2[1]), ln1),
		math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha2[2]), ln2), vld1q_f32(ro.alpha2[3]), ln3));
	const float32x4_t s_an = vld1q_f32(ro.s_an);
	const float32x4_t ta1 = math::boil_fmsq_f32(sa1, s_an, t2i), ta2 = math::boil_fmaq_f32(sa2, s_an, t1i);
	const float32x4_t tan = math::boil_fmsq_f32(vmulq_f32(vld1q_f32(ro.s_a1), t2i), vld1q_f32(ro.s_a2), t1i);
	wa_x = math::boil_fmsq_f32(math::boil_fmsq_f32(math::boil_fmsq_f32(wa_x, vld1q_f32(ro.ua1x), ta1), vld1q_f32(ro.ua2x), ta2), vld1q_f32(ro.uanx), tan);
	wa_y = math::boil_fmsq_f32(math::boil_fmsq_f32(math::boil_fmsq_f32(wa_y, vld1q_f32(ro.ua1y), ta1), vld1q_f32(ro.ua2y), ta2), vld1q_f32(ro.uany), tan);
	wa_z = math::boil_fmsq_f32(math::boil_fmsq_f32(math::boil_fmsq_f32(wa_z, vld1q_f32(ro.ua1z), ta1), vld1q_f32(ro.ua2z), ta2), vld1q_f32(ro.uanz), tan);

	scatter_vel4(bodies, ro.body_a, va_x, va_y, va_z, inv_ma, wa_x, wa_y, wa_z, dof_a);
}

void solve_two_body4(
	HotVelBody *__restrict__ bodies, const TwoBodyPrestep4 &__restrict__ ro, ImpulseBlock4 &__restrict__ rw) noexcept
{
	float32x4_t va_x, va_y, va_z, inv_ma, wa_x, wa_y, wa_z, dof_a;
	float32x4_t vb_x, vb_y, vb_z, inv_mb, wb_x, wb_y, wb_z, dof_b;
	gather_vel4(bodies, ro.body_a, va_x, va_y, va_z, inv_ma, wa_x, wa_y, wa_z, dof_a);
	gather_vel4(bodies, ro.body_b, vb_x, vb_y, vb_z, inv_mb, wb_x, wb_y, wb_z, dof_b);

	// Phase 1: Unrolled 4-point normal Delassus update (6 FMAs total) + single tree writeback.
	const TwoBodyPrestep4 *ro_p = &ro;
	float32x4_t sum_ln;
	{
		const float32x4_t vn_lin = dot3_q(vsubq_f32(vb_x, va_x), vsubq_f32(vb_y, va_y), vsubq_f32(vb_z, va_z), vld1q_f32(ro_p->nx), vld1q_f32(ro_p->ny), vld1q_f32(ro_p->nz));
		const float32x4_t t1x = vld1q_f32(ro_p->t1x), t1y = vld1q_f32(ro_p->t1y), t1z = vld1q_f32(ro_p->t1z);
		const float32x4_t t2x = vld1q_f32(ro_p->t2x), t2y = vld1q_f32(ro_p->t2y), t2z = vld1q_f32(ro_p->t2z);
		const float32x4_t wa_t1 = dot3_q(wa_x, wa_y, wa_z, t1x, t1y, t1z), wa_t2 = dot3_q(wa_x, wa_y, wa_z, t2x, t2y, t2z);
		const float32x4_t wb_t1 = dot3_q(wb_x, wb_y, wb_z, t1x, t1y, t1z), wb_t2 = dot3_q(wb_x, wb_y, wb_z, t2x, t2y, t2z);
		auto init_vn = [&](uint32_t p) noexcept {
			const float32x4_t bt = math::boil_fmaq_f32(vmulq_f32(wb_t1, vld1q_f32(ro.beta1[p])), wb_t2, vld1q_f32(ro.beta2[p]));
			const float32x4_t at = math::boil_fmaq_f32(vmulq_f32(wa_t1, vld1q_f32(ro.alpha1[p])), wa_t2, vld1q_f32(ro.alpha2[p]));
			return vaddq_f32(vn_lin, vsubq_f32(bt, at));
		};
		float32x4_t vn0 = init_vn(0u), vn1 = init_vn(1u), vn2 = init_vn(2u), vn3 = init_vn(3u);
		asm volatile("" : "+r"(ro_p));

		const float32x4_t old0 = vld1q_f32(rw.lambda_n[0]);
		const float32x4_t d0 = max_std_f32(vnegq_f32(old0), math::boil_fmsq_f32(vld1q_f32(ro.scaled_bias[0]), vn0, vld1q_f32(ro.inv_k_n[0])));
		const float32x4_t new0 = vaddq_f32(old0, d0); vst1q_f32(rw.lambda_n[0], new0);
		vn1 = math::boil_fmaq_f32(vn1, vld1q_f32(ro.k01), d0);
		vn2 = math::boil_fmaq_f32(vn2, vld1q_f32(ro.k02), d0);
		vn3 = math::boil_fmaq_f32(vn3, vld1q_f32(ro.k03), d0);

		const float32x4_t old1 = vld1q_f32(rw.lambda_n[1]);
		const float32x4_t d1 = max_std_f32(vnegq_f32(old1), math::boil_fmsq_f32(vld1q_f32(ro.scaled_bias[1]), vn1, vld1q_f32(ro.inv_k_n[1])));
		const float32x4_t new1 = vaddq_f32(old1, d1); vst1q_f32(rw.lambda_n[1], new1);
		vn2 = math::boil_fmaq_f32(vn2, vld1q_f32(ro.k12), d1);
		vn3 = math::boil_fmaq_f32(vn3, vld1q_f32(ro.k13), d1);

		const float32x4_t old2 = vld1q_f32(rw.lambda_n[2]);
		const float32x4_t d2 = max_std_f32(vnegq_f32(old2), math::boil_fmsq_f32(vld1q_f32(ro.scaled_bias[2]), vn2, vld1q_f32(ro.inv_k_n[2])));
		const float32x4_t new2 = vaddq_f32(old2, d2); vst1q_f32(rw.lambda_n[2], new2);
		vn3 = math::boil_fmaq_f32(vn3, vld1q_f32(ro.k23), d2);

		const float32x4_t old3 = vld1q_f32(rw.lambda_n[3]);
		const float32x4_t d3 = max_std_f32(vnegq_f32(old3), math::boil_fmsq_f32(vld1q_f32(ro.scaled_bias[3]), vn3, vld1q_f32(ro.inv_k_n[3])));
		const float32x4_t new3 = vaddq_f32(old3, d3); vst1q_f32(rw.lambda_n[3], new3);

		sum_ln = vaddq_f32(vaddq_f32(new0, new1), vaddq_f32(new2, new3));
		const float32x4_t d_sum = vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3));
		const float32x4_t dla = vmulq_f32(inv_ma, d_sum), dlb = vmulq_f32(inv_mb, d_sum);
		asm volatile("" : "+r"(ro_p));
		const float32x4_t nx_w = vld1q_f32(ro_p->nx), ny_w = vld1q_f32(ro_p->ny), nz_w = vld1q_f32(ro_p->nz);
		va_x = math::boil_fmsq_f32(va_x, nx_w, dla); va_y = math::boil_fmsq_f32(va_y, ny_w, dla); va_z = math::boil_fmsq_f32(va_z, nz_w, dla);
		vb_x = math::boil_fmaq_f32(vb_x, nx_w, dlb); vb_y = math::boil_fmaq_f32(vb_y, ny_w, dlb); vb_z = math::boil_fmaq_f32(vb_z, nz_w, dlb);

		const float32x4_t sa1 = vaddq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha1[0]), d0), vld1q_f32(ro.alpha1[1]), d1),
			math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha1[2]), d2), vld1q_f32(ro.alpha1[3]), d3));
		const float32x4_t sa2 = vaddq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha2[0]), d0), vld1q_f32(ro.alpha2[1]), d1),
			math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha2[2]), d2), vld1q_f32(ro.alpha2[3]), d3));
		wa_x = math::boil_fmsq_f32(math::boil_fmsq_f32(wa_x, vld1q_f32(ro.ua1x), sa1), vld1q_f32(ro.ua2x), sa2);
		wa_y = math::boil_fmsq_f32(math::boil_fmsq_f32(wa_y, vld1q_f32(ro.ua1y), sa1), vld1q_f32(ro.ua2y), sa2);
		wa_z = math::boil_fmsq_f32(math::boil_fmsq_f32(wa_z, vld1q_f32(ro.ua1z), sa1), vld1q_f32(ro.ua2z), sa2);

		const float32x4_t sb1 = vaddq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.beta1[0]), d0), vld1q_f32(ro.beta1[1]), d1),
			math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.beta1[2]), d2), vld1q_f32(ro.beta1[3]), d3));
		const float32x4_t sb2 = vaddq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.beta2[0]), d0), vld1q_f32(ro.beta2[1]), d1),
			math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.beta2[2]), d2), vld1q_f32(ro.beta2[3]), d3));
		wb_x = math::boil_fmaq_f32(math::boil_fmaq_f32(wb_x, vld1q_f32(ro.ub1x), sb1), vld1q_f32(ro.ub2x), sb2);
		wb_y = math::boil_fmaq_f32(math::boil_fmaq_f32(wb_y, vld1q_f32(ro.ub1y), sb1), vld1q_f32(ro.ub2y), sb2);
		wb_z = math::boil_fmaq_f32(math::boil_fmaq_f32(wb_z, vld1q_f32(ro.ub1z), sb1), vld1q_f32(ro.ub2z), sb2);
	}

	// Phase 2: Branchless exact isotropic Coulomb disk + normal twist friction (streamed basis to stay <= 26/32 regs).
	asm volatile("" : "+r"(ro_p));
	const float32x4_t zero = vdupq_n_f32(0.0f);
	const uint32x4_t has_n = vcgtq_f32(sum_ln, zero);
	if (vmaxvq_u32(has_n) != 0u) {
		const float32x4_t fric_s = vld1q_f32(ro_p->fric_s), fric_k = vld1q_f32(ro_p->fric_k);
		const uint32x4_t do_fric = vandq_u32(has_n, vcgtq_f32(max_std_f32(fric_s, fric_k), zero));
		if (vmaxvq_u32(do_fric) != 0u) {
			float32x4_t vt1, vt2;
			{
				const float32x4_t wa_n = dot3_q(wa_x, wa_y, wa_z, vld1q_f32(ro_p->nx), vld1q_f32(ro_p->ny), vld1q_f32(ro_p->nz));
				const float32x4_t wb_n = dot3_q(wb_x, wb_y, wb_z, vld1q_f32(ro_p->nx), vld1q_f32(ro_p->ny), vld1q_f32(ro_p->nz));
				const float32x4_t wa_t2 = dot3_q(wa_x, wa_y, wa_z, vld1q_f32(ro_p->t2x), vld1q_f32(ro_p->t2y), vld1q_f32(ro_p->t2z));
				const float32x4_t wb_t2 = dot3_q(wb_x, wb_y, wb_z, vld1q_f32(ro_p->t2x), vld1q_f32(ro_p->t2y), vld1q_f32(ro_p->t2z));
				const float32x4_t dv_t1 = dot3_q(vsubq_f32(vb_x, va_x), vsubq_f32(vb_y, va_y), vsubq_f32(vb_z, va_z),
					vld1q_f32(ro_p->t1x), vld1q_f32(ro_p->t1y), vld1q_f32(ro_p->t1z));
				vt1 = vaddq_f32(dv_t1, vsubq_f32(
					math::boil_fmsq_f32(vmulq_f32(vld1q_f32(ro_p->s_bn), wb_t2), vld1q_f32(ro_p->s_b2), wb_n),
					math::boil_fmsq_f32(vmulq_f32(vld1q_f32(ro_p->s_an), wa_t2), vld1q_f32(ro_p->s_a2), wa_n)));
				asm volatile("" : "+r"(ro_p));
				const float32x4_t wa_t1 = dot3_q(wa_x, wa_y, wa_z, vld1q_f32(ro_p->t1x), vld1q_f32(ro_p->t1y), vld1q_f32(ro_p->t1z));
				const float32x4_t wb_t1 = dot3_q(wb_x, wb_y, wb_z, vld1q_f32(ro_p->t1x), vld1q_f32(ro_p->t1y), vld1q_f32(ro_p->t1z));
				const float32x4_t dv_t2 = dot3_q(vsubq_f32(vb_x, va_x), vsubq_f32(vb_y, va_y), vsubq_f32(vb_z, va_z),
					vld1q_f32(ro_p->t2x), vld1q_f32(ro_p->t2y), vld1q_f32(ro_p->t2z));
				vt2 = vaddq_f32(dv_t2, vsubq_f32(
					math::boil_fmsq_f32(vmulq_f32(vld1q_f32(ro_p->s_b1), wb_n), vld1q_f32(ro_p->s_bn), wb_t1),
					math::boil_fmsq_f32(vmulq_f32(vld1q_f32(ro_p->s_a1), wa_n), vld1q_f32(ro_p->s_an), wa_t1)));
			}
			asm volatile("" : "+r"(ro_p));
			const float32x4_t old_t1 = vld1q_f32(rw.t1_imp), old_t2 = vld1q_f32(rw.t2_imp), kt01 = vld1q_f32(ro_p->kt01);
			float32x4_t new_t1 = vsubq_f32(old_t1, math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro_p->kt00), vt1), kt01, vt2));
			float32x4_t new_t2 = vsubq_f32(old_t2, math::boil_fmaq_f32(vmulq_f32(kt01, vt1), vld1q_f32(ro_p->kt11), vt2));
			const float32x4_t mag_sq = math::boil_fmaq_f32(vmulq_f32(new_t1, new_t1), new_t2, new_t2);
			const float32x4_t s_lim = vmulq_f32(vld1q_f32(ro_p->fric_s), sum_ln);
			const uint32x4_t slip_mask = vandq_u32(do_fric, vcgtq_f32(mag_sq, vmulq_f32(s_lim, s_lim)));
			if (vmaxvq_u32(slip_mask) != 0u) {
				const float32x4_t mag = vsqrtq_f32(max_std_f32(vdupq_n_f32(1e-24f), mag_sq));
				const uint32x4_t nz_mag = vcgtq_f32(mag, vdupq_n_f32(1e-12f));
				const float32x4_t scale = vbslq_f32(slip_mask, vbslq_f32(nz_mag, vdivq_f32(vmulq_f32(vld1q_f32(ro_p->fric_k), sum_ln), mag), zero), vdupq_n_f32(1.0f));
				new_t1 = vmulq_f32(new_t1, scale); new_t2 = vmulq_f32(new_t2, scale);
			}
			new_t1 = vbslq_f32(do_fric, new_t1, old_t1); new_t2 = vbslq_f32(do_fric, new_t2, old_t2);
			vst1q_f32(rw.t1_imp, new_t1); vst1q_f32(rw.t2_imp, new_t2);

			const float32x4_t at1 = vsubq_f32(new_t1, old_t1), at2 = vsubq_f32(new_t2, old_t2);
			const float32x4_t tix = math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro_p->t1x), at1), vld1q_f32(ro_p->t2x), at2);
			const float32x4_t tiy = math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro_p->t1y), at1), vld1q_f32(ro_p->t2y), at2);
			const float32x4_t tiz = math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro_p->t1z), at1), vld1q_f32(ro_p->t2z), at2);
			va_x = math::boil_fmsq_f32(va_x, tix, inv_ma); va_y = math::boil_fmsq_f32(va_y, tiy, inv_ma); va_z = math::boil_fmsq_f32(va_z, tiz, inv_ma);
			vb_x = math::boil_fmaq_f32(vb_x, tix, inv_mb); vb_y = math::boil_fmaq_f32(vb_y, tiy, inv_mb); vb_z = math::boil_fmaq_f32(vb_z, tiz, inv_mb);

			asm volatile("" : "+r"(ro_p));
			const float32x4_t s_an = vld1q_f32(ro_p->s_an);
			const float32x4_t ta1 = vnegq_f32(vmulq_f32(s_an, at2)), ta2 = vmulq_f32(s_an, at1);
			const float32x4_t tan = math::boil_fmsq_f32(vmulq_f32(vld1q_f32(ro_p->s_a1), at2), vld1q_f32(ro_p->s_a2), at1);
			wa_x = math::boil_fmsq_f32(math::boil_fmsq_f32(math::boil_fmsq_f32(wa_x, vld1q_f32(ro_p->ua1x), ta1), vld1q_f32(ro_p->ua2x), ta2), vld1q_f32(ro_p->uanx), tan);
			wa_y = math::boil_fmsq_f32(math::boil_fmsq_f32(math::boil_fmsq_f32(wa_y, vld1q_f32(ro_p->ua1y), ta1), vld1q_f32(ro_p->ua2y), ta2), vld1q_f32(ro_p->uany), tan);
			wa_z = math::boil_fmsq_f32(math::boil_fmsq_f32(math::boil_fmsq_f32(wa_z, vld1q_f32(ro_p->ua1z), ta1), vld1q_f32(ro_p->ua2z), ta2), vld1q_f32(ro_p->uanz), tan);

			const float32x4_t s_bn = vld1q_f32(ro_p->s_bn);
			const float32x4_t tb1 = vnegq_f32(vmulq_f32(s_bn, at2)), tb2 = vmulq_f32(s_bn, at1);
			const float32x4_t tbn = math::boil_fmsq_f32(vmulq_f32(vld1q_f32(ro_p->s_b1), at2), vld1q_f32(ro_p->s_b2), at1);
			wb_x = math::boil_fmaq_f32(math::boil_fmaq_f32(math::boil_fmaq_f32(wb_x, vld1q_f32(ro_p->ub1x), tb1), vld1q_f32(ro_p->ub2x), tb2), vld1q_f32(ro_p->ubnx), tbn);
			wb_y = math::boil_fmaq_f32(math::boil_fmaq_f32(math::boil_fmaq_f32(wb_y, vld1q_f32(ro_p->ub1y), tb1), vld1q_f32(ro_p->ub2y), tb2), vld1q_f32(ro_p->ubny), tbn);
			wb_z = math::boil_fmaq_f32(math::boil_fmaq_f32(math::boil_fmaq_f32(wb_z, vld1q_f32(ro_p->ub1z), tb1), vld1q_f32(ro_p->ub2z), tb2), vld1q_f32(ro_p->ubnz), tbn);
		}
		asm volatile("" : "+r"(ro_p));
		const float32x4_t fk_tw = vld1q_f32(ro_p->fric_k), inv_k_tw = vld1q_f32(ro_p->inv_k_twist);
		const uint32x4_t do_tw = vandq_u32(has_n, vandq_u32(vcgtq_f32(inv_k_tw, zero), vcgtq_f32(fk_tw, zero)));
		if (vmaxvq_u32(do_tw) != 0u) {
			const float32x4_t omega_n = dot3_q(vsubq_f32(wb_x, wa_x), vsubq_f32(wb_y, wa_y), vsubq_f32(wb_z, wa_z),
				vld1q_f32(ro_p->nx), vld1q_f32(ro_p->ny), vld1q_f32(ro_p->nz));
			const float32x4_t max_tw = vmulq_f32(vmulq_f32(fk_tw, vld1q_f32(ro_p->twist_radius)), sum_ln);
			const float32x4_t old_tw = vld1q_f32(rw.twist_imp);
			const float32x4_t new_tw = vbslq_f32(do_tw, min_std_f32(max_tw, max_std_f32(vnegq_f32(max_tw), math::boil_fmsq_f32(old_tw, omega_n, inv_k_tw))), old_tw);
			vst1q_f32(rw.twist_imp, new_tw);
			const float32x4_t dtw = vsubq_f32(new_tw, old_tw);
			wa_x = math::boil_fmsq_f32(wa_x, vld1q_f32(ro_p->uanx), dtw); wa_y = math::boil_fmsq_f32(wa_y, vld1q_f32(ro_p->uany), dtw); wa_z = math::boil_fmsq_f32(wa_z, vld1q_f32(ro_p->uanz), dtw);
			wb_x = math::boil_fmaq_f32(wb_x, vld1q_f32(ro_p->ubnx), dtw); wb_y = math::boil_fmaq_f32(wb_y, vld1q_f32(ro_p->ubny), dtw); wb_z = math::boil_fmaq_f32(wb_z, vld1q_f32(ro_p->ubnz), dtw);
		}
	}

	scatter_vel4(bodies, ro_p->body_a, va_x, va_y, va_z, inv_ma, wa_x, wa_y, wa_z, dof_a);
	scatter_vel4(bodies, ro_p->body_b, vb_x, vb_y, vb_z, inv_mb, wb_x, wb_y, wb_z, dof_b);
}

void solve_one_body4(
	HotVelBody *__restrict__ bodies, const OneBodyPrestep4 &__restrict__ ro, ImpulseBlock4 &__restrict__ rw) noexcept
{
	float32x4_t va_x, va_y, va_z, inv_ma, wa_x, wa_y, wa_z, dof_a;
	gather_vel4(bodies, ro.body_a, va_x, va_y, va_z, inv_ma, wa_x, wa_y, wa_z, dof_a);

	float32x4_t sum_ln;
	{
		const float32x4_t nx = vld1q_f32(ro.nx), ny = vld1q_f32(ro.ny), nz = vld1q_f32(ro.nz);
		const float32x4_t t1x = vld1q_f32(ro.t1x), t1y = vld1q_f32(ro.t1y), t1z = vld1q_f32(ro.t1z);
		const float32x4_t t2x = vld1q_f32(ro.t2x), t2y = vld1q_f32(ro.t2y), t2z = vld1q_f32(ro.t2z);
		const float32x4_t va_n = dot3_q(va_x, va_y, va_z, nx, ny, nz);
		const float32x4_t wa_t1 = dot3_q(wa_x, wa_y, wa_z, t1x, t1y, t1z), wa_t2 = dot3_q(wa_x, wa_y, wa_z, t2x, t2y, t2z);
		auto init_vn = [&](uint32_t p) noexcept {
			return math::boil_fmaq_f32(math::boil_fmaq_f32(va_n, wa_t1, vld1q_f32(ro.alpha1[p])), wa_t2, vld1q_f32(ro.alpha2[p]));
		};
		float32x4_t vn0 = init_vn(0u), vn1 = init_vn(1u), vn2 = init_vn(2u), vn3 = init_vn(3u);

		const float32x4_t old0 = vld1q_f32(rw.lambda_n[0]);
		const float32x4_t d0 = max_std_f32(vnegq_f32(old0), math::boil_fmaq_f32(vld1q_f32(ro.scaled_bias[0]), vn0, vld1q_f32(ro.inv_k_n[0])));
		const float32x4_t new0 = vaddq_f32(old0, d0); vst1q_f32(rw.lambda_n[0], new0);
		vn1 = math::boil_fmsq_f32(vn1, vld1q_f32(ro.k01), d0);
		vn2 = math::boil_fmsq_f32(vn2, vld1q_f32(ro.k02), d0);
		vn3 = math::boil_fmsq_f32(vn3, vld1q_f32(ro.k03), d0);

		const float32x4_t old1 = vld1q_f32(rw.lambda_n[1]);
		const float32x4_t d1 = max_std_f32(vnegq_f32(old1), math::boil_fmaq_f32(vld1q_f32(ro.scaled_bias[1]), vn1, vld1q_f32(ro.inv_k_n[1])));
		const float32x4_t new1 = vaddq_f32(old1, d1); vst1q_f32(rw.lambda_n[1], new1);
		vn2 = math::boil_fmsq_f32(vn2, vld1q_f32(ro.k12), d1);
		vn3 = math::boil_fmsq_f32(vn3, vld1q_f32(ro.k13), d1);

		const float32x4_t old2 = vld1q_f32(rw.lambda_n[2]);
		const float32x4_t d2 = max_std_f32(vnegq_f32(old2), math::boil_fmaq_f32(vld1q_f32(ro.scaled_bias[2]), vn2, vld1q_f32(ro.inv_k_n[2])));
		const float32x4_t new2 = vaddq_f32(old2, d2); vst1q_f32(rw.lambda_n[2], new2);
		vn3 = math::boil_fmsq_f32(vn3, vld1q_f32(ro.k23), d2);

		const float32x4_t old3 = vld1q_f32(rw.lambda_n[3]);
		const float32x4_t d3 = max_std_f32(vnegq_f32(old3), math::boil_fmaq_f32(vld1q_f32(ro.scaled_bias[3]), vn3, vld1q_f32(ro.inv_k_n[3])));
		const float32x4_t new3 = vaddq_f32(old3, d3); vst1q_f32(rw.lambda_n[3], new3);

		sum_ln = vaddq_f32(vaddq_f32(new0, new1), vaddq_f32(new2, new3));
		const float32x4_t dla = vmulq_f32(inv_ma, vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3)));
		va_x = math::boil_fmsq_f32(va_x, nx, dla); va_y = math::boil_fmsq_f32(va_y, ny, dla); va_z = math::boil_fmsq_f32(va_z, nz, dla);

		const float32x4_t sa1 = vaddq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha1[0]), d0), vld1q_f32(ro.alpha1[1]), d1),
			math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha1[2]), d2), vld1q_f32(ro.alpha1[3]), d3));
		const float32x4_t sa2 = vaddq_f32(math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha2[0]), d0), vld1q_f32(ro.alpha2[1]), d1),
			math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.alpha2[2]), d2), vld1q_f32(ro.alpha2[3]), d3));
		wa_x = math::boil_fmsq_f32(math::boil_fmsq_f32(wa_x, vld1q_f32(ro.ua1x), sa1), vld1q_f32(ro.ua2x), sa2);
		wa_y = math::boil_fmsq_f32(math::boil_fmsq_f32(wa_y, vld1q_f32(ro.ua1y), sa1), vld1q_f32(ro.ua2y), sa2);
		wa_z = math::boil_fmsq_f32(math::boil_fmsq_f32(wa_z, vld1q_f32(ro.ua1z), sa1), vld1q_f32(ro.ua2z), sa2);
	}

	const float32x4_t zero = vdupq_n_f32(0.0f);
	const uint32x4_t has_n = vcgtq_f32(sum_ln, zero);
	if (vmaxvq_u32(has_n) != 0u) {
		const float32x4_t fric_s = vld1q_f32(ro.fric_s), fric_k = vld1q_f32(ro.fric_k);
		const float32x4_t nx = vld1q_f32(ro.nx), ny = vld1q_f32(ro.ny), nz = vld1q_f32(ro.nz);
		const uint32x4_t do_fric = vandq_u32(has_n, vcgtq_f32(max_std_f32(fric_s, fric_k), zero));
		if (vmaxvq_u32(do_fric) != 0u) {
			const float32x4_t t1x = vld1q_f32(ro.t1x), t1y = vld1q_f32(ro.t1y), t1z = vld1q_f32(ro.t1z);
			const float32x4_t t2x = vld1q_f32(ro.t2x), t2y = vld1q_f32(ro.t2y), t2z = vld1q_f32(ro.t2z);
			const float32x4_t wa_n = dot3_q(wa_x, wa_y, wa_z, nx, ny, nz);
			const float32x4_t wa_t1 = dot3_q(wa_x, wa_y, wa_z, t1x, t1y, t1z), wa_t2 = dot3_q(wa_x, wa_y, wa_z, t2x, t2y, t2z);
			const float32x4_t s_a1 = vld1q_f32(ro.s_a1), s_a2 = vld1q_f32(ro.s_a2), s_an = vld1q_f32(ro.s_an);
			const float32x4_t vt1 = vsubq_f32(vsubq_f32(vld1q_f32(ro.b_vt1), dot3_q(va_x, va_y, va_z, t1x, t1y, t1z)),
				math::boil_fmsq_f32(vmulq_f32(s_an, wa_t2), s_a2, wa_n));
			const float32x4_t vt2 = vsubq_f32(vsubq_f32(vld1q_f32(ro.b_vt2), dot3_q(va_x, va_y, va_z, t2x, t2y, t2z)),
				math::boil_fmsq_f32(vmulq_f32(s_a1, wa_n), s_an, wa_t1));

			const float32x4_t old_t1 = vld1q_f32(rw.t1_imp), old_t2 = vld1q_f32(rw.t2_imp), kt01 = vld1q_f32(ro.kt01);
			float32x4_t new_t1 = vsubq_f32(old_t1, math::boil_fmaq_f32(vmulq_f32(vld1q_f32(ro.kt00), vt1), kt01, vt2));
			float32x4_t new_t2 = vsubq_f32(old_t2, math::boil_fmaq_f32(vmulq_f32(kt01, vt1), vld1q_f32(ro.kt11), vt2));
			const float32x4_t mag_sq = math::boil_fmaq_f32(vmulq_f32(new_t1, new_t1), new_t2, new_t2);
			const float32x4_t s_lim = vmulq_f32(fric_s, sum_ln);
			const uint32x4_t slip_mask = vandq_u32(do_fric, vcgtq_f32(mag_sq, vmulq_f32(s_lim, s_lim)));
			if (vmaxvq_u32(slip_mask) != 0u) {
				const float32x4_t mag = vsqrtq_f32(max_std_f32(vdupq_n_f32(1e-24f), mag_sq));
				const uint32x4_t nz_mag = vcgtq_f32(mag, vdupq_n_f32(1e-12f));
				const float32x4_t scale = vbslq_f32(slip_mask, vbslq_f32(nz_mag, vdivq_f32(vmulq_f32(fric_k, sum_ln), mag), zero), vdupq_n_f32(1.0f));
				new_t1 = vmulq_f32(new_t1, scale); new_t2 = vmulq_f32(new_t2, scale);
			}
			new_t1 = vbslq_f32(do_fric, new_t1, old_t1); new_t2 = vbslq_f32(do_fric, new_t2, old_t2);
			vst1q_f32(rw.t1_imp, new_t1); vst1q_f32(rw.t2_imp, new_t2);

			const float32x4_t at1 = vsubq_f32(new_t1, old_t1), at2 = vsubq_f32(new_t2, old_t2);
			va_x = math::boil_fmsq_f32(va_x, math::boil_fmaq_f32(vmulq_f32(t1x, at1), t2x, at2), inv_ma);
			va_y = math::boil_fmsq_f32(va_y, math::boil_fmaq_f32(vmulq_f32(t1y, at1), t2y, at2), inv_ma);
			va_z = math::boil_fmsq_f32(va_z, math::boil_fmaq_f32(vmulq_f32(t1z, at1), t2z, at2), inv_ma);

			const float32x4_t ta1 = vnegq_f32(vmulq_f32(s_an, at2)), ta2 = vmulq_f32(s_an, at1);
			const float32x4_t tan = math::boil_fmsq_f32(vmulq_f32(s_a1, at2), s_a2, at1);
			wa_x = math::boil_fmsq_f32(math::boil_fmsq_f32(math::boil_fmsq_f32(wa_x, vld1q_f32(ro.ua1x), ta1), vld1q_f32(ro.ua2x), ta2), vld1q_f32(ro.uanx), tan);
			wa_y = math::boil_fmsq_f32(math::boil_fmsq_f32(math::boil_fmsq_f32(wa_y, vld1q_f32(ro.ua1y), ta1), vld1q_f32(ro.ua2y), ta2), vld1q_f32(ro.uany), tan);
			wa_z = math::boil_fmsq_f32(math::boil_fmsq_f32(math::boil_fmsq_f32(wa_z, vld1q_f32(ro.ua1z), ta1), vld1q_f32(ro.ua2z), ta2), vld1q_f32(ro.uanz), tan);
		}
		const float32x4_t inv_k_tw = vld1q_f32(ro.inv_k_twist);
		const uint32x4_t do_tw = vandq_u32(has_n, vandq_u32(vcgtq_f32(inv_k_tw, zero), vcgtq_f32(fric_k, zero)));
		if (vmaxvq_u32(do_tw) != 0u) {
			const float32x4_t omega_n = vsubq_f32(vld1q_f32(ro.b_omega_n), dot3_q(wa_x, wa_y, wa_z, nx, ny, nz));
			const float32x4_t max_tw = vmulq_f32(vmulq_f32(fric_k, vld1q_f32(ro.twist_radius)), sum_ln);
			const float32x4_t old_tw = vld1q_f32(rw.twist_imp);
			const float32x4_t new_tw = vbslq_f32(do_tw, min_std_f32(max_tw, max_std_f32(vnegq_f32(max_tw), math::boil_fmsq_f32(old_tw, omega_n, inv_k_tw))), old_tw);
			vst1q_f32(rw.twist_imp, new_tw);
			const float32x4_t dtw = vsubq_f32(new_tw, old_tw);
			wa_x = math::boil_fmsq_f32(wa_x, vld1q_f32(ro.uanx), dtw); wa_y = math::boil_fmsq_f32(wa_y, vld1q_f32(ro.uany), dtw); wa_z = math::boil_fmsq_f32(wa_z, vld1q_f32(ro.uanz), dtw);
		}
	}

	scatter_vel4(bodies, ro.body_a, va_x, va_y, va_z, inv_ma, wa_x, wa_y, wa_z, dof_a);
}

void run_slice_range(
	SimdVelPlan &plan, std::span<CompiledContactConstraint> compiled,
	const ColorSimdSlice &slice, uint32_t begin, uint32_t end, bool is_warm_start) noexcept
{
	HotVelBody *__restrict__ const hb = plan.hot_bodies.data();
	const uint32_t n_two = slice.two_count, n_two_one = n_two + slice.one_count;

	if (begin < n_two) {
		const uint32_t tb = begin, te = std::min(end, n_two);
		const TwoBodyPrestep4 *__restrict__ const ro = plan.two_ro.data() + slice.two_start;
		ImpulseBlock4 *__restrict__ const rw = plan.two_rw.data() + slice.two_start;
		if (is_warm_start) {
			for (uint32_t k = tb; k < te; ++k) warm_start_two_body4(hb, ro[k], rw[k]);
		} else {
			for (uint32_t k = tb; k < te; ++k) {
				if (k + 1u < te) { __builtin_prefetch(&ro[k + 1u], 0, 1); __builtin_prefetch(&rw[k + 1u], 1, 1); }
				solve_two_body4(hb, ro[k], rw[k]);
			}
		}
	}
	if (end > n_two && begin < n_two_one) {
		const uint32_t ob = (begin > n_two) ? (begin - n_two) : 0u;
		const uint32_t oe = std::min(end, n_two_one) - n_two;
		const OneBodyPrestep4 *__restrict__ const ro = plan.one_ro.data() + slice.one_start;
		ImpulseBlock4 *__restrict__ const rw = plan.one_rw.data() + slice.one_start;
		if (is_warm_start) {
			for (uint32_t k = ob; k < oe; ++k) warm_start_one_body4(hb, ro[k], rw[k]);
		} else {
			for (uint32_t k = ob; k < oe; ++k) solve_one_body4(hb, ro[k], rw[k]);
		}
	}
	if (end > n_two_one) {
		const uint32_t fb_b = (begin > n_two_one) ? (begin - n_two_one) : 0u, fb_e = end - n_two_one;
		const FallbackHot *const fb = plan.fallback.data() + slice.fb_start;
		if (is_warm_start) {
			for (uint32_t k = fb_b; k < fb_e; ++k) simd_detail::warm_start_fallback_hot(hb, fb[k], compiled[fb[k].compiled_idx]);
		} else {
			for (uint32_t k = fb_b; k < fb_e; ++k) simd_detail::solve_fallback_hot(hb, fb[k], compiled[fb[k].compiled_idx]);
		}
	}
}

void dispatch_simd_vel_phases(
	SimdVelPlan &plan, std::span<CompiledContactConstraint> compiled,
	uint32_t iterations, bool fused_warm_start,
	substrate::JobScheduler *scheduler, substrate::JobTier tier) noexcept
{
	const uint32_t active_colors = plan.active_colors;
	const uint32_t total_iters = iterations + (fused_warm_start ? 1u : 0u);
	const uint32_t serial_work = plan.serial.two_count + plan.serial.one_count + plan.serial.fb_count;

	if (active_colors == 0u) {
		for (uint32_t iter = 0u; iter < total_iters; ++iter) {
			run_slice_range(plan, compiled, plan.serial, 0u, serial_work, fused_warm_start && iter == 0u);
		}
		return;
	}

	const substrate::JobTier effective_tier =
		(tier == substrate::JobTier::All && scheduler != nullptr &&
		 scheduler->should_use_all_cores(plan.max_raw_batch, kMinParallelBatchManifolds))
			? substrate::JobTier::All : substrate::JobTier::Performance;
	const uint32_t worker_count = (scheduler != nullptr) ? scheduler->active_worker_count(effective_tier) : 0u;
	const uint32_t team_size = (worker_count > 0u && plan.max_raw_batch >= kMinParallelBatchManifolds)
		? std::min(1u + worker_count, std::max(1u, plan.max_raw_batch / kMinParallelBatchManifolds)) : 1u;

	const uint32_t total_phases = total_iters * active_colors;
	if (worker_count == 0u || team_size <= 1u || plan.max_work_batch < kBundleChunkAlign) {
		for (uint32_t p = 0u; p < total_phases; ++p) {
			const uint32_t bi = p % active_colors;
			const bool is_ws = fused_warm_start && (p < active_colors);
			const ColorSimdSlice &sl = plan.colors[bi];
			run_slice_range(plan, compiled, sl, 0u, sl.two_count + sl.one_count + sl.fb_count, is_ws);
			if (bi + 1u == active_colors && serial_work > 0u) run_slice_range(plan, compiled, plan.serial, 0u, serial_work, is_ws);
		}
		return;
	}

	auto advance_inline = [&](uint32_t &io_phase) noexcept {
		while (io_phase < total_phases) {
			const uint32_t bi = io_phase % active_colors;
			const ColorSimdSlice &sl = plan.colors[bi];
			const uint32_t work = sl.two_count + sl.one_count + sl.fb_count;
			if (sl.raw_count >= kMinParallelBatchManifolds && work >= kBundleChunkAlign) break;
			const bool is_ws = fused_warm_start && (io_phase < active_colors);
			run_slice_range(plan, compiled, sl, 0u, work, is_ws);
			if (bi + 1u == active_colors && serial_work > 0u) run_slice_range(plan, compiled, plan.serial, 0u, serial_work, is_ws);
			++io_phase;
		}
	};

	uint32_t start_phase = 0u;
	advance_inline(start_phase);
	if (start_phase >= total_phases) return;

	struct alignas(BOIL_CACHE_LINE_SIZE) AlignedCursor { std::atomic<uint32_t> value{0u}; };
	struct alignas(BOIL_CACHE_LINE_SIZE) PhaseSlotState { std::atomic<uint64_t> value{0u}; };
	constexpr uint64_t kSlotClosedBit = uint64_t{1} << 63u;
	constexpr uint64_t kSlotActiveMask = uint64_t{0xFFFF'FFFFu};

	const bool is_all = (effective_tier == substrate::JobTier::All);
	const uint32_t p_cores = is_all ? std::min(team_size, 1u + scheduler->perf_worker_count()) : team_size;
	const uint32_t e_cores = is_all ? (team_size - p_cores) : 0u;
	const float rho = is_all ? scheduler->hetero_ratio() : 1.0f;

	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint32_t> phase_word{start_phase << 1u};
	PhaseSlotState slots[2]{};
	AlignedCursor cursors[2]{};

	auto run_batch = [&](std::atomic<uint32_t> &cursor, uint32_t phase, bool is_eff) noexcept {
		const ColorSimdSlice &sl = plan.colors[phase % active_colors];
		const uint32_t work = sl.two_count + sl.one_count + sl.fb_count;
		const bool is_ws = fused_warm_start && (phase < active_colors);
		const uint32_t tail_cutoff = (is_all && is_eff)
			? substrate::compute_e_core_tail_cutoff(p_cores, rho, kBundleChunkAlign, 1.0f) : 0u;
		while (true) {
			uint32_t cur = cursor.load(std::memory_order_relaxed);
			while (true) {
				if (cur >= work) return;
				const uint32_t rem = work - cur;
				if (is_all && is_eff && rem <= tail_cutoff) return;
				const uint32_t raw_chunk = is_all
					? substrate::compute_hetero_chunk(rem, p_cores, e_cores, rho, is_eff, 2.0f, kBundleChunkAlign, kBundleChunkAlign)
					: std::max<uint32_t>(kBundleChunkAlign, (rem + team_size * 2u - 1u) / (team_size * 2u));
				const uint32_t chunk = std::min(rem, (raw_chunk + kBundleChunkAlign - 1u) & ~(kBundleChunkAlign - 1u));
				if (cursor.compare_exchange_weak(cur, cur + chunk, std::memory_order_relaxed, std::memory_order_relaxed)) {
					run_slice_range(plan, compiled, sl, cur, cur + chunk, is_ws);
					break;
				}
			}
		}
	};

	scheduler->parallel_for_team(team_size, [&](uint32_t slot_begin, uint32_t slot_end) noexcept {
		if (slot_end - slot_begin > 1u) {
			for (uint32_t p = start_phase; p < total_phases; ++p) {
				const uint32_t bi = p % active_colors;
				const bool is_ws = fused_warm_start && (p < active_colors);
				const ColorSimdSlice &sl = plan.colors[bi];
				run_slice_range(plan, compiled, sl, 0u, sl.two_count + sl.one_count + sl.fb_count, is_ws);
				if (bi + 1u == active_colors && serial_work > 0u) run_slice_range(plan, compiled, plan.serial, 0u, serial_work, is_ws);
			}
			return;
		}
		if (slot_begin == 0u) {
			const bool master_is_eff = is_all && substrate::JobScheduler::is_current_thread_eff();
			uint32_t cur_phase = start_phase;
			while (cur_phase < total_phases) {
				const uint32_t s_idx = cur_phase & 1u;
				run_batch(cursors[s_idx].value, cur_phase, master_is_eff);
				slots[s_idx].value.fetch_or(kSlotClosedBit, std::memory_order_seq_cst);
				phase_word.store((cur_phase << 1u) | 1u, std::memory_order_seq_cst);
				uint64_t st = slots[s_idx].value.load(std::memory_order_acquire);
				for (uint32_t spins = 0u; (st & kSlotActiveMask) != 0u; st = slots[s_idx].value.load(std::memory_order_acquire)) {
					if (spins < 16u) { substrate::cpu_yield(); ++spins; }
					else substrate::wait_u64_if_equal(slots[s_idx].value, st, 1u);
				}
				uint32_t next_phase = cur_phase;
				if ((next_phase % active_colors) + 1u == active_colors && serial_work > 0u) {
					run_slice_range(plan, compiled, plan.serial, 0u, serial_work, fused_warm_start && (next_phase < active_colors));
				}
				++next_phase;
				advance_inline(next_phase);
				if (next_phase >= total_phases) { phase_word.store(total_phases << 1u, std::memory_order_release); return; }
				const uint32_t next_slot = next_phase & 1u;
				cursors[next_slot].value.store(0u, std::memory_order_relaxed);
				slots[next_slot].value.fetch_and(~kSlotClosedBit, std::memory_order_release);
				phase_word.store(next_phase << 1u, std::memory_order_release);
				cur_phase = next_phase;
			}
			return;
		}
		const bool is_eff_worker = is_all && substrate::JobScheduler::is_current_thread_eff();
		while (true) {
			const uint32_t pw = phase_word.load(std::memory_order_acquire);
			const uint32_t p = pw >> 1u;
			if (p >= total_phases) return;
			if ((pw & 1u) != 0u) { substrate::backoff_wait_u32_equal(phase_word, pw, 16u, 1u); continue; }
			const uint32_t s_idx = p & 1u;
			const uint64_t prev = slots[s_idx].value.fetch_add(1u, std::memory_order_seq_cst);
			if ((prev & kSlotClosedBit) != 0u || phase_word.load(std::memory_order_seq_cst) != pw) {
				slots[s_idx].value.fetch_sub(1u, std::memory_order_release);
				substrate::backoff_wait_u32_equal(phase_word, pw, 16u, 1u);
				continue;
			}
			run_batch(cursors[s_idx].value, p, is_eff_worker);
			slots[s_idx].value.fetch_sub(1u, std::memory_order_acq_rel);
			substrate::backoff_wait_u32_equal(phase_word, pw, 16u, 1u);
		}
	}, effective_tier);
}

} // namespace

void solve_velocity_simd(
	std::span<matter::LocalSolverBody> bodies,
	std::span<CompiledContactConstraint> compiled,
	uint32_t iterations,
	std::span<const LargeIslandSplitter::BatchRange> color_batches,
	const LargeIslandSplitter::BatchRange &serial_batch,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier,
	bool fused_warm_start,
	SimdVelPlan &plan) noexcept
{
	if (compiled.empty() || (iterations == 0u && !fused_warm_start)) return;
	simd_detail::pack_hot_bodies(bodies, plan.hot_bodies);
	simd_detail::build_simd_plan(compiled, color_batches, serial_batch, scheduler, tier, plan);
	dispatch_simd_vel_phases(plan, compiled, iterations, fused_warm_start, scheduler, tier);
	simd_detail::unpack_impulses(plan, compiled, scheduler, tier);
	simd_detail::unpack_hot_bodies(plan.hot_bodies, bodies);
}

} // namespace boil::rigid

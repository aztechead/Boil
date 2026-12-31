// Boil Physics Engine — Layer 1 Vectorized NEON Trig & Native ARM64 FP16 Conversions
// SPDX-License-Identifier: MIT

#pragma once

#include "math_simd.hpp"

#include <boil/platform.hpp>
#include <boil/units.hpp>

#include <arm_neon.h>
#include <bit>
#include <cmath>
#include <cstdint>

namespace boil::math {

/// Fast 4-wide NEON sin/cos using Cody-Waite range reduction (exact split of pi/2)
/// and Cephes degree-7/8 minimax polynomials. Accuracy < 1e-6 across [-100*pi, 100*pi].
BOIL_FORCE_INLINE void sin_cos_f32x4(const SimdVec4 &x, SimdVec4 &out_sin, SimdVec4 &out_cos) noexcept {
	constexpr float kTwoOverPi = 0.63661977236758134308f;
	constexpr float kPiOver2C1 = 0x1.921fb6p+0f;
	constexpr float kPiOver2C2 = -0x1.777a5cp-25f;
	constexpr float kPiOver2C3 = -0x1.0p-49f;

	const float32x4_t k = vrndnq_f32(vmulq_n_f32(x.v, kTwoOverPi));
	float32x4_t r = vfmsq_n_f32(x.v, k, kPiOver2C1);
	r = vfmsq_n_f32(r, k, kPiOver2C2);
	r = vfmsq_n_f32(r, k, kPiOver2C3);

	const float32x4_t r2 = vmulq_f32(r, r);
	const float32x4_t r3 = vmulq_f32(r2, r);
	const float32x4_t r4 = vmulq_f32(r2, r2);

	// sin(r) ≈ r + r^3 * (-1/6 + r^2 * (1/120 + r^2 * (-1/5040)))
	float32x4_t sin_p = vfmaq_n_f32(vdupq_n_f32(8.3321608736e-3f), r2, -1.9515295891e-4f);
	sin_p = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), sin_p, r2);
	const float32x4_t sin_r = vfmaq_f32(r, sin_p, r3);

	// cos(r) ≈ 1 - 0.5*r^2 + r^4 * (1/24 + r^2 * (-1/720 + r^2 * 1/40320))
	float32x4_t cos_p = vfmaq_n_f32(vdupq_n_f32(-1.388731625493765e-3f), r2, 2.443315711809948e-5f);
	cos_p = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), cos_p, r2);
	const float32x4_t cos_r = vfmaq_f32(vfmsq_n_f32(vdupq_n_f32(1.0f), r2, 0.5f), cos_p, r4);

	const uint32x4_t q = vreinterpretq_u32_s32(vcvtq_s32_f32(k));
	const uint32x4_t one_u = vdupq_n_u32(1u);
	const uint32x4_t two_u = vdupq_n_u32(2u);
	const uint32x4_t swap_mask = vceqq_u32(vandq_u32(q, one_u), one_u);

	const uint32x4_t sin_sign = vshlq_n_u32(vandq_u32(q, two_u), 30);
	const uint32x4_t cos_sign = vshlq_n_u32(vandq_u32(vaddq_u32(q, one_u), two_u), 30);

	const uint32x4_t s_mag = vreinterpretq_u32_f32(vbslq_f32(swap_mask, cos_r, sin_r));
	const uint32x4_t c_mag = vreinterpretq_u32_f32(vbslq_f32(swap_mask, sin_r, cos_r));

	out_sin = SimdVec4(vreinterpretq_f32_u32(veorq_u32(s_mag, sin_sign)));
	out_cos = SimdVec4(vreinterpretq_f32_u32(veorq_u32(c_mag, cos_sign)));
}

[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 sin_f32x4(const SimdVec4 &x) noexcept {
	SimdVec4 s, c;
	sin_cos_f32x4(x, s, c);
	return s;
}

[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 cos_f32x4(const SimdVec4 &x) noexcept {
	SimdVec4 s, c;
	sin_cos_f32x4(x, s, c);
	return c;
}

BOIL_FORCE_INLINE void sin_cos_f32(float x, float &out_sin, float &out_cos) noexcept {
	SimdVec4 s, c;
	sin_cos_f32x4(SimdVec4::splat(x), s, c);
	out_sin = s.x();
	out_cos = c.x();
}

/// Vectorized 4-wide NEON arccosine using range-reduced asin minimax polynomial.
/// Inputs are clamped to [-1, 1]; accuracy < 5e-7 across [-1, 1].
[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 acos_f32x4(const SimdVec4 &x_in) noexcept {
	const float32x4_t one = vdupq_n_f32(1.0f);
	const float32x4_t neg_one = vdupq_n_f32(-1.0f);
	const float32x4_t x = vminq_f32(vmaxq_f32(x_in.v, neg_one), one);
	const float32x4_t ax = vabsq_f32(x);
	const uint32x4_t large = vcgtq_f32(ax, vdupq_n_f32(0.5f));
	const uint32x4_t neg = vcltq_f32(x, vdupq_n_f32(0.0f));

	const float32x4_t z_large = vmulq_n_f32(vsubq_f32(one, ax), 0.5f);
	const float32x4_t z = vbslq_f32(large, z_large, vmulq_f32(ax, ax));
	const float32x4_t t = vbslq_f32(large, vsqrtq_f32(z_large), ax);

	// Exact Cephes float32 polynomial for asin(t) - t = t * z * P(z), |t| <= 0.5 (max err < 3e-9).
	float32x4_t poly = vfmaq_n_f32(vdupq_n_f32(2.4181311049e-2f), z, 4.2163199048e-2f);
	poly = vfmaq_f32(vdupq_n_f32(4.5470025998e-2f), poly, z);
	poly = vfmaq_f32(vdupq_n_f32(7.4953002686e-2f), poly, z);
	poly = vfmaq_f32(vdupq_n_f32(1.6666752422e-1f), poly, z);
	const float32x4_t asin_t = vfmaq_f32(t, vmulq_f32(t, z), poly);

	const float32x4_t half_pi = vdupq_n_f32(units::kPiF * 0.5f);
	const float32x4_t pi = vdupq_n_f32(units::kPiF);
	const float32x4_t acos_small = vsubq_f32(half_pi, asin_t);
	const float32x4_t acos_large = vmulq_n_f32(asin_t, 2.0f);
	const float32x4_t acos_abs = vbslq_f32(large, acos_large, acos_small);
	return SimdVec4(vbslq_f32(neg, vsubq_f32(pi, acos_abs), acos_abs));
}

[[nodiscard]] BOIL_FORCE_INLINE float acos_f32(float x) noexcept {
	return acos_f32x4(SimdVec4::splat(x)).x();
}

/// Vectorized 4-wide NEON atan2(y, x). Accuracy < 1e-6 across all quadrants.
[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 atan2_f32x4(const SimdVec4 &y_in, const SimdVec4 &x_in) noexcept {
	const float32x4_t zero = vdupq_n_f32(0.0f);
	const float32x4_t ax = vabsq_f32(x_in.v);
	const float32x4_t ay = vabsq_f32(y_in.v);
	const float32x4_t mx = vmaxq_f32(ax, ay);
	const float32x4_t mn = vminq_f32(ax, ay);
	const uint32x4_t zero_both = vceqq_f32(mx, zero);
	const float32x4_t safe_mx = vbslq_f32(zero_both, vdupq_n_f32(1.0f), mx);
	const float32x4_t t = vdivq_f32(mn, safe_mx);
	const float32x4_t t2 = vmulq_f32(t, t);

	// Abramowitz & Stegun 4.4.49 minimax polynomial for atan(t) on [0, 1] (max err < 2e-8).
	float32x4_t p = vfmaq_n_f32(vdupq_n_f32(-0.0161657367f), t2, 0.0028662257f);
	p = vfmaq_f32(vdupq_n_f32(0.0429096138f), p, t2);
	p = vfmaq_f32(vdupq_n_f32(-0.0752896400f), p, t2);
	p = vfmaq_f32(vdupq_n_f32(0.1065626393f), p, t2);
	p = vfmaq_f32(vdupq_n_f32(-0.1420889944f), p, t2);
	p = vfmaq_f32(vdupq_n_f32(0.1999355085f), p, t2);
	p = vfmaq_f32(vdupq_n_f32(-0.3333314528f), p, t2);
	p = vfmaq_f32(vdupq_n_f32(1.0f), p, t2);
	float32x4_t r = vmulq_f32(p, t);

	const float32x4_t half_pi = vdupq_n_f32(units::kPiF * 0.5f);
	const float32x4_t pi = vdupq_n_f32(units::kPiF);
	const uint32x4_t swapped = vcgtq_f32(ay, ax);
	r = vbslq_f32(swapped, vsubq_f32(half_pi, r), r);

	const uint32x4_t neg_x = vcltq_f32(x_in.v, zero);
	r = vbslq_f32(neg_x, vsubq_f32(pi, r), r);
	r = vbslq_f32(zero_both, zero, r);

	const uint32x4_t y_sign = vandq_u32(vreinterpretq_u32_f32(y_in.v), vdupq_n_u32(0x8000'0000u));
	return SimdVec4(vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(r), y_sign)));
}

[[nodiscard]] BOIL_FORCE_INLINE float atan2_f32(float y, float x) noexcept {
	return atan2_f32x4(SimdVec4::splat(y), SimdVec4::splat(x)).x();
}

/// Native Apple ARM64 FP32 -> FP16 vector conversion (`fcvt` hardware instruction).
[[nodiscard]] BOIL_FORCE_INLINE float16x4_t f32x4_to_f16x4(const SimdVec4 &v) noexcept {
	return vcvt_f16_f32(v.v);
}

/// Native Apple ARM64 FP16 -> FP32 vector conversion (`fcvt` hardware instruction).
[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 f16x4_to_f32x4(float16x4_t h) noexcept {
	return SimdVec4(vcvt_f32_f16(h));
}

/// Native Apple ARM64 FP32 -> IEEE-754 binary16 lane bits.
[[nodiscard]] BOIL_FORCE_INLINE uint16x4_t f32x4_to_f16x4_bits(const SimdVec4 &v) noexcept {
	return vreinterpret_u16_f16(vcvt_f16_f32(v.v));
}

/// Native Apple ARM64 IEEE-754 binary16 lane bits -> FP32.
[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 f16x4_bits_to_f32x4(uint16x4_t bits) noexcept {
	return SimdVec4(vcvt_f32_f16(vreinterpret_f16_u16(bits)));
}

/// Scalar native Apple ARM64 FP32 -> IEEE-754 binary16 bit pattern.
[[nodiscard]] BOIL_FORCE_INLINE uint16_t f32_to_f16(float f) noexcept {
	const float16_t h = static_cast<float16_t>(f);
	return std::bit_cast<uint16_t>(h);
}

/// Scalar native Apple ARM64 IEEE-754 binary16 bit pattern -> FP32.
[[nodiscard]] BOIL_FORCE_INLINE float f16_to_f32(uint16_t bits) noexcept {
	const float16_t h = std::bit_cast<float16_t>(bits);
	return static_cast<float>(h);
}

} // namespace boil::math

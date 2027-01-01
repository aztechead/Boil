// Boil Physics Engine — Layer 1 Pure ARM64 NEON SIMD Vector Types
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>
#include <boil/units.hpp>

#include <arm_neon.h>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace boil::math {

#ifndef BOIL_NEON_EXPLICIT_FMA
#define BOIL_NEON_EXPLICIT_FMA 1
#endif

/// Deterministic IEEE 754-2008 ARM64 fused multiply-add: computes `acc + a * b`.
/// Hardware FMLA is single-rounding and bit-exact across M1-M5 and A15-A19 under identical FPCR.
[[nodiscard]] BOIL_FORCE_INLINE float32x4_t boil_fmaq_f32(
	float32x4_t acc, float32x4_t a, float32x4_t b) noexcept
{
#if BOIL_NEON_EXPLICIT_FMA
	return vfmaq_f32(acc, a, b);
#else
	return vaddq_f32(acc, vmulq_f32(a, b));
#endif
}

/// Deterministic IEEE 754-2008 ARM64 fused multiply-subtract: computes `acc - a * b`.
/// Hardware FMLS is single-rounding and bit-exact across M1-M5 and A15-A19 under identical FPCR.
[[nodiscard]] BOIL_FORCE_INLINE float32x4_t boil_fmsq_f32(
	float32x4_t acc, float32x4_t a, float32x4_t b) noexcept
{
#if BOIL_NEON_EXPLICIT_FMA
	return vfmsq_f32(acc, a, b);
#else
	return vsubq_f32(acc, vmulq_f32(a, b));
#endif
}

/// 4-lane unsigned 32-bit NEON vector for masks, bit ops, indices, and BVH4 lane compaction.
struct alignas(BOIL_SIMD_ALIGN) SimdUVec4 {
	uint32x4_t v;

	BOIL_FORCE_INLINE SimdUVec4() noexcept : v(vdupq_n_u32(0u)) {}
	BOIL_FORCE_INLINE explicit SimdUVec4(uint32x4_t raw) noexcept : v(raw) {}
	BOIL_FORCE_INLINE SimdUVec4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) noexcept {
		const uint32_t vals[4] = {x, y, z, w};
		v = vld1q_u32(vals);
	}

	[[nodiscard]] BOIL_FORCE_INLINE static SimdUVec4 zero() noexcept { return SimdUVec4(vdupq_n_u32(0u)); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdUVec4 all_ones() noexcept { return SimdUVec4(vdupq_n_u32(0xFFFF'FFFFu)); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdUVec4 splat(uint32_t s) noexcept { return SimdUVec4(vdupq_n_u32(s)); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdUVec4 load4(const uint32_t *ptr) noexcept { return SimdUVec4(vld1q_u32(ptr)); }
	BOIL_FORCE_INLINE void store4(uint32_t *ptr) const noexcept { vst1q_u32(ptr, v); }

	[[nodiscard]] BOIL_FORCE_INLINE uint32_t x() const noexcept { return vgetq_lane_u32(v, 0); }
	[[nodiscard]] BOIL_FORCE_INLINE uint32_t y() const noexcept { return vgetq_lane_u32(v, 1); }
	[[nodiscard]] BOIL_FORCE_INLINE uint32_t z() const noexcept { return vgetq_lane_u32(v, 2); }
	[[nodiscard]] BOIL_FORCE_INLINE uint32_t w() const noexcept { return vgetq_lane_u32(v, 3); }

	template <int I>
	[[nodiscard]] BOIL_FORCE_INLINE uint32_t lane() const noexcept {
		static_assert(I >= 0 && I < 4);
		return vgetq_lane_u32(v, I);
	}

	[[nodiscard]] BOIL_FORCE_INLINE uint32_t operator[](uint32_t i) const noexcept {
		alignas(16) uint32_t tmp[4];
		vst1q_u32(tmp, v);
		return tmp[i];
	}

	template <int X, int Y, int Z, int W>
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 swizzle() const noexcept {
		return SimdUVec4(__builtin_shufflevector(v, v, X, Y, Z, W));
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 operator&(const SimdUVec4 &rhs) const noexcept { return SimdUVec4(vandq_u32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 operator|(const SimdUVec4 &rhs) const noexcept { return SimdUVec4(vorrq_u32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 operator^(const SimdUVec4 &rhs) const noexcept { return SimdUVec4(veorq_u32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 operator~() const noexcept { return SimdUVec4(vmvnq_u32(v)); }

	BOIL_FORCE_INLINE SimdUVec4 &operator&=(const SimdUVec4 &rhs) noexcept { v = vandq_u32(v, rhs.v); return *this; }
	BOIL_FORCE_INLINE SimdUVec4 &operator|=(const SimdUVec4 &rhs) noexcept { v = vorrq_u32(v, rhs.v); return *this; }
	BOIL_FORCE_INLINE SimdUVec4 &operator^=(const SimdUVec4 &rhs) noexcept { v = veorq_u32(v, rhs.v); return *this; }

	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 operator+(const SimdUVec4 &rhs) const noexcept { return SimdUVec4(vaddq_u32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 operator-(const SimdUVec4 &rhs) const noexcept { return SimdUVec4(vsubq_u32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 operator*(const SimdUVec4 &rhs) const noexcept { return SimdUVec4(vmulq_u32(v, rhs.v)); }

	template <int Shift>
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 shift_left() const noexcept {
		return SimdUVec4(vshlq_n_u32(v, Shift));
	}
	template <int Shift>
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 shift_right() const noexcept {
		return SimdUVec4(vshrq_n_u32(v, Shift));
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_eq(const SimdUVec4 &rhs) const noexcept { return SimdUVec4(vceqq_u32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_lt(const SimdUVec4 &rhs) const noexcept { return SimdUVec4(vcltq_u32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_le(const SimdUVec4 &rhs) const noexcept { return SimdUVec4(vcleq_u32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_gt(const SimdUVec4 &rhs) const noexcept { return SimdUVec4(vcgtq_u32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_ge(const SimdUVec4 &rhs) const noexcept { return SimdUVec4(vcgeq_u32(v, rhs.v)); }

	[[nodiscard]] BOIL_FORCE_INLINE bool operator==(const SimdUVec4 &rhs) const noexcept {
		return vminvq_u32(vceqq_u32(v, rhs.v)) != 0u;
	}
	[[nodiscard]] BOIL_FORCE_INLINE bool operator!=(const SimdUVec4 &rhs) const noexcept {
		return !(*this == rhs);
	}

	/// Extracts bit 31 of each lane into a 4-bit mask (bit i corresponds to lane i).
	[[nodiscard]] BOIL_FORCE_INLINE uint32_t movemask() const noexcept {
		// Arithmetic shift propagates bit 31 across all 32 bits before masking lane weights.
		const uint32x4_t sign_mask = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(v), 31));
		static constexpr uint32_t kBits[4] = {1u, 2u, 4u, 8u};
		return vaddvq_u32(vandq_u32(sign_mask, vld1q_u32(kBits)));
	}

	/// Extracts a 4-bit mask from an all-0 / all-1 comparison mask vector (skips shift).
	[[nodiscard]] BOIL_FORCE_INLINE uint32_t movemask_cmp() const noexcept {
		static constexpr uint32_t kBits[4] = {1u, 2u, 4u, 8u};
		return vaddvq_u32(vandq_u32(v, vld1q_u32(kBits)));
	}

	/// Extracts a 4-bit mask where bit i is 1 iff lane i is non-zero.
	[[nodiscard]] BOIL_FORCE_INLINE uint32_t movemask_nz() const noexcept {
		const uint32x4_t nz = vtstq_u32(v, v);
		return SimdUVec4(nz).movemask_cmp();
	}

	/// True if any lane is non-zero.
	[[nodiscard]] BOIL_FORCE_INLINE bool any_true() const noexcept { return vmaxvq_u32(v) != 0u; }
	/// True if all 4 lanes are non-zero.
	[[nodiscard]] BOIL_FORCE_INLINE bool all_true() const noexcept { return vminvq_u32(v) != 0u; }
	/// Count of non-zero lanes (0..4).
	[[nodiscard]] BOIL_FORCE_INLINE uint32_t count_true() const noexcept {
		return static_cast<uint32_t>(std::popcount(movemask_nz()));
	}

	[[nodiscard]] BOIL_FORCE_INLINE static SimdUVec4 min(const SimdUVec4 &a, const SimdUVec4 &b) noexcept {
		return SimdUVec4(vminq_u32(a.v, b.v));
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdUVec4 max(const SimdUVec4 &a, const SimdUVec4 &b) noexcept {
		return SimdUVec4(vmaxq_u32(a.v, b.v));
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdUVec4 select(const SimdUVec4 &mask, const SimdUVec4 &when_true, const SimdUVec4 &when_false) noexcept {
		return SimdUVec4(vbslq_u32(mask.v, when_true.v, when_false.v));
	}

	/// Branchless BVH4 compaction: moves lanes of `io_values` where `cond` lane is non-zero to the front
	/// while preserving relative order among true lanes and among false lanes. Returns count of true lanes (0..4).
	BOIL_FORCE_INLINE static uint32_t sort4_true(const SimdUVec4 &cond, SimdUVec4 &io_values) noexcept {
		alignas(16) static constexpr uint8_t kPermute[16][16] = {
			{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},     // 0000
			{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},     // 0001
			{4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15},     // 0010
			{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},     // 0011
			{8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15},     // 0100
			{0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15},     // 0101
			{4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 12, 13, 14, 15},     // 0110
			{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},     // 0111
			{12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},     // 1000
			{0, 1, 2, 3, 12, 13, 14, 15, 4, 5, 6, 7, 8, 9, 10, 11},     // 1001
			{4, 5, 6, 7, 12, 13, 14, 15, 0, 1, 2, 3, 8, 9, 10, 11},     // 1010
			{0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 10, 11},     // 1011
			{8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7},     // 1100
			{0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 4, 5, 6, 7},     // 1101
			{4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3},     // 1110
			{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},     // 1111
		};
		const uint32_t mask = cond.movemask_nz();
		const uint8x16_t tbl = vld1q_u8(kPermute[mask]);
		io_values.v = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(io_values.v), tbl));
		return static_cast<uint32_t>(std::popcount(mask));
	}
};

/// 4-lane FP32 ARM64 NEON vector (16-byte aligned).
struct alignas(BOIL_SIMD_ALIGN) SimdVec4 {
	float32x4_t v;

	BOIL_FORCE_INLINE SimdVec4() noexcept : v(vdupq_n_f32(0.0f)) {}
	BOIL_FORCE_INLINE explicit SimdVec4(float32x4_t raw) noexcept : v(raw) {}
	BOIL_FORCE_INLINE SimdVec4(float x, float y, float z, float w) noexcept {
		const float vals[4] = {x, y, z, w};
		v = vld1q_f32(vals);
	}

	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 zero() noexcept { return SimdVec4(vdupq_n_f32(0.0f)); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 one() noexcept { return SimdVec4(vdupq_n_f32(1.0f)); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 splat(float s) noexcept { return SimdVec4(vdupq_n_f32(s)); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 load4(const float *ptr) noexcept { return SimdVec4(vld1q_f32(ptr)); }
	BOIL_FORCE_INLINE void store4(float *ptr) const noexcept { vst1q_f32(ptr, v); }

	/// Native NEON gather of 4 FP32 elements at `base[indices[i]]`.
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 gather_f32x4(const float *base, const SimdUVec4 &indices) noexcept {
		float32x4_t r = vld1q_dup_f32(base + vgetq_lane_u32(indices.v, 0));
		r = vld1q_lane_f32(base + vgetq_lane_u32(indices.v, 1), r, 1);
		r = vld1q_lane_f32(base + vgetq_lane_u32(indices.v, 2), r, 2);
		r = vld1q_lane_f32(base + vgetq_lane_u32(indices.v, 3), r, 3);
		return SimdVec4(r);
	}

	/// Native NEON gather with byte/element stride: `base[indices[i] * stride_floats]`.
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 gather_f32x4_strided(
		const float *base, const SimdUVec4 &indices, uint32_t stride_floats) noexcept {
		float32x4_t r = vld1q_dup_f32(base + static_cast<size_t>(vgetq_lane_u32(indices.v, 0)) * stride_floats);
		r = vld1q_lane_f32(base + static_cast<size_t>(vgetq_lane_u32(indices.v, 1)) * stride_floats, r, 1);
		r = vld1q_lane_f32(base + static_cast<size_t>(vgetq_lane_u32(indices.v, 2)) * stride_floats, r, 2);
		r = vld1q_lane_f32(base + static_cast<size_t>(vgetq_lane_u32(indices.v, 3)) * stride_floats, r, 3);
		return SimdVec4(r);
	}

	[[nodiscard]] BOIL_FORCE_INLINE float x() const noexcept { return vgetq_lane_f32(v, 0); }
	[[nodiscard]] BOIL_FORCE_INLINE float y() const noexcept { return vgetq_lane_f32(v, 1); }
	[[nodiscard]] BOIL_FORCE_INLINE float z() const noexcept { return vgetq_lane_f32(v, 2); }
	[[nodiscard]] BOIL_FORCE_INLINE float w() const noexcept { return vgetq_lane_f32(v, 3); }

	template <int I>
	[[nodiscard]] BOIL_FORCE_INLINE float lane() const noexcept {
		static_assert(I >= 0 && I < 4);
		return vgetq_lane_f32(v, I);
	}
	template <int I>
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 with_lane(float val) const noexcept {
		static_assert(I >= 0 && I < 4);
		return SimdVec4(vsetq_lane_f32(val, v, I));
	}

	[[nodiscard]] BOIL_FORCE_INLINE float operator[](uint32_t i) const noexcept {
		alignas(16) float tmp[4];
		vst1q_f32(tmp, v);
		return tmp[i];
	}

	template <int X, int Y, int Z, int W>
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 swizzle() const noexcept {
		return SimdVec4(__builtin_shufflevector(v, v, X, Y, Z, W));
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 splat_x() const noexcept { return SimdVec4(vdupq_laneq_f32(v, 0)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 splat_y() const noexcept { return SimdVec4(vdupq_laneq_f32(v, 1)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 splat_z() const noexcept { return SimdVec4(vdupq_laneq_f32(v, 2)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 splat_w() const noexcept { return SimdVec4(vdupq_laneq_f32(v, 3)); }

	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 as_u32() const noexcept { return SimdUVec4(vreinterpretq_u32_f32(v)); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 from_u32_bits(const SimdUVec4 &u) noexcept {
		return SimdVec4(vreinterpretq_f32_u32(u.v));
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 operator+(const SimdVec4 &rhs) const noexcept { return SimdVec4(vaddq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 operator-(const SimdVec4 &rhs) const noexcept { return SimdVec4(vsubq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 operator*(const SimdVec4 &rhs) const noexcept { return SimdVec4(vmulq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 operator/(const SimdVec4 &rhs) const noexcept { return SimdVec4(vdivq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 operator*(float s) const noexcept { return SimdVec4(vmulq_n_f32(v, s)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 operator/(float s) const noexcept { return SimdVec4(vdivq_f32(v, vdupq_n_f32(s))); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 operator-() const noexcept { return SimdVec4(vnegq_f32(v)); }

	BOIL_FORCE_INLINE SimdVec4 &operator+=(const SimdVec4 &rhs) noexcept { v = vaddq_f32(v, rhs.v); return *this; }
	BOIL_FORCE_INLINE SimdVec4 &operator-=(const SimdVec4 &rhs) noexcept { v = vsubq_f32(v, rhs.v); return *this; }
	BOIL_FORCE_INLINE SimdVec4 &operator*=(const SimdVec4 &rhs) noexcept { v = vmulq_f32(v, rhs.v); return *this; }
	BOIL_FORCE_INLINE SimdVec4 &operator/=(const SimdVec4 &rhs) noexcept { v = vdivq_f32(v, rhs.v); return *this; }
	BOIL_FORCE_INLINE SimdVec4 &operator*=(float s) noexcept { v = vmulq_n_f32(v, s); return *this; }
	BOIL_FORCE_INLINE SimdVec4 &operator/=(float s) noexcept { v = vdivq_f32(v, vdupq_n_f32(s)); return *this; }

	/// Computes a * b + c using IEEE-754 fused multiply-add.
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 fma(const SimdVec4 &a, const SimdVec4 &b, const SimdVec4 &c) noexcept {
		return SimdVec4(vfmaq_f32(c.v, a.v, b.v));
	}
	/// Computes c - a * b using IEEE-754 fused multiply-subtract.
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 fnma(const SimdVec4 &a, const SimdVec4 &b, const SimdVec4 &c) noexcept {
		return SimdVec4(vfmsq_f32(c.v, a.v, b.v));
	}
	/// Computes a * b - c using IEEE-754 fused multiply-add.
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 fms(const SimdVec4 &a, const SimdVec4 &b, const SimdVec4 &c) noexcept {
		return SimdVec4(vfmaq_f32(vnegq_f32(c.v), a.v, b.v));
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 abs() const noexcept { return SimdVec4(vabsq_f32(v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 sqrt() const noexcept { return SimdVec4(vsqrtq_f32(v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 floor() const noexcept { return SimdVec4(vrndmq_f32(v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 ceil() const noexcept { return SimdVec4(vrndpq_f32(v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 round_nearest() const noexcept { return SimdVec4(vrndnq_f32(v)); }

	/// Reciprocal square root approximation refined with 1 Newton-Raphson step (~23 bits accuracy).
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 rsqrt_approx() const noexcept {
		const float32x4_t est = vrsqrteq_f32(v);
		const float32x4_t step = vrsqrtsq_f32(vmulq_f32(v, est), est);
		return SimdVec4(vmulq_f32(est, step));
	}
	/// Reciprocal approximation refined with 1 Newton-Raphson step.
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 rcp_approx() const noexcept {
		const float32x4_t est = vrecpeq_f32(v);
		return SimdVec4(vmulq_f32(est, vrecpsq_f32(v, est)));
	}

	[[nodiscard]] BOIL_FORCE_INLINE float reduce_add() const noexcept { return vaddvq_f32(v); }
	[[nodiscard]] BOIL_FORCE_INLINE float reduce_min() const noexcept { return vminvq_f32(v); }
	[[nodiscard]] BOIL_FORCE_INLINE float reduce_max() const noexcept { return vmaxvq_f32(v); }

	[[nodiscard]] BOIL_FORCE_INLINE static float dot(const SimdVec4 &a, const SimdVec4 &b) noexcept {
		return vaddvq_f32(vmulq_f32(a.v, b.v));
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 dot_splat(const SimdVec4 &a, const SimdVec4 &b) noexcept {
		return splat(dot(a, b));
	}
	[[nodiscard]] BOIL_FORCE_INLINE float length_sq() const noexcept { return dot(*this, *this); }
	[[nodiscard]] BOIL_FORCE_INLINE float length() const noexcept { return std::sqrt(length_sq()); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 normalized() const noexcept { return *this / length(); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 normalized_or(const SimdVec4 &fallback, float min_len_sq = 1e-12f) const noexcept {
		const float lsq = length_sq();
		return (lsq > min_len_sq) ? (*this / std::sqrt(lsq)) : fallback;
	}

	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 min(const SimdVec4 &a, const SimdVec4 &b) noexcept { return SimdVec4(vminq_f32(a.v, b.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 max(const SimdVec4 &a, const SimdVec4 &b) noexcept { return SimdVec4(vmaxq_f32(a.v, b.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 clamp(const SimdVec4 &val, const SimdVec4 &lo, const SimdVec4 &hi) noexcept {
		return min(max(val, lo), hi);
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec4 select(const SimdUVec4 &mask, const SimdVec4 &when_true, const SimdVec4 &when_false) noexcept {
		return SimdVec4(vbslq_f32(mask.v, when_true.v, when_false.v));
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_eq(const SimdVec4 &rhs) const noexcept { return SimdUVec4(vceqq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_neq(const SimdVec4 &rhs) const noexcept { return SimdUVec4(vmvnq_u32(vceqq_f32(v, rhs.v))); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_lt(const SimdVec4 &rhs) const noexcept { return SimdUVec4(vcltq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_le(const SimdVec4 &rhs) const noexcept { return SimdUVec4(vcleq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_gt(const SimdVec4 &rhs) const noexcept { return SimdUVec4(vcgtq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_ge(const SimdVec4 &rhs) const noexcept { return SimdUVec4(vcgeq_f32(v, rhs.v)); }

	[[nodiscard]] BOIL_FORCE_INLINE bool is_finite() const noexcept {
		const uint32x4_t exp_mask = vdupq_n_u32(0x7F80'0000u);
		const uint32x4_t non_finite = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), exp_mask), exp_mask);
		return vmaxvq_u32(non_finite) == 0u;
	}
	[[nodiscard]] BOIL_FORCE_INLINE bool any_nan() const noexcept {
		return vminvq_u32(vceqq_f32(v, v)) == 0u;
	}

	/// Optimal 8-instruction ARM64 NEON 4x4 matrix transpose.
	BOIL_FORCE_INLINE static void transpose4x4(SimdVec4 &r0, SimdVec4 &r1, SimdVec4 &r2, SimdVec4 &r3) noexcept {
		const float32x4_t t0 = vtrn1q_f32(r0.v, r1.v);
		const float32x4_t t1 = vtrn2q_f32(r0.v, r1.v);
		const float32x4_t t2 = vtrn1q_f32(r2.v, r3.v);
		const float32x4_t t3 = vtrn2q_f32(r2.v, r3.v);
		r0.v = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
		r1.v = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
		r2.v = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
		r3.v = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
	}
};

[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 operator*(float s, const SimdVec4 &v) noexcept {
	return v * s;
}

/// Branchless NEON 5-comparator sorting network for BVH4 traversal:
/// compacts lanes matching `cond` to the front and sorts them ascending by `io_dist`.
/// False lanes are placed at the back with `+inf`. Returns number of true lanes (0..4).
BOIL_FORCE_INLINE uint32_t sort4_true_ascending(const SimdUVec4 &cond, SimdVec4 &io_dist, SimdUVec4 &io_indices) noexcept {
	static constexpr uint32_t kOnes[4] = {1u, 1u, 1u, 1u};
	static constexpr uint32_t kMidMask[4] = {0u, 0xFFFF'FFFFu, 0xFFFF'FFFFu, 0u};

	uint32x4_t tmask = vtstq_u32(cond.v, cond.v);
	const uint32_t hit_count = vaddvq_u32(vandq_u32(tmask, vld1q_u32(kOnes)));

	float32x4_t d = vbslq_f32(tmask, io_dist.v, vdupq_n_f32(std::numeric_limits<float>::infinity()));
	uint32x4_t idx = io_indices.v;

	auto less_mask = [](float32x4_t dp, float32x4_t da, uint32x4_t tp, uint32x4_t ta) noexcept -> uint32x4_t {
		const uint32x4_t false_vs_true = vandq_u32(vmvnq_u32(ta), tp);
		const uint32x4_t both_true_lt = vandq_u32(vandq_u32(ta, tp), vcltq_f32(dp, da));
		return vorrq_u32(false_vs_true, both_true_lt);
	};

	// Stage 1: compare-swap pairs (0, 1) and (2, 3).
	{
		const float32x4_t d_p = vrev64q_f32(d);
		const uint32x4_t i_p = vrev64q_u32(idx);
		const uint32x4_t t_p = vrev64q_u32(tmask);
		const uint32x4_t lt = less_mask(d_p, d, t_p, tmask);
		const uint32x4_t sel = vtrn1q_u32(lt, lt);
		d = vbslq_f32(sel, d_p, d);
		idx = vbslq_u32(sel, i_p, idx);
		tmask = vbslq_u32(sel, t_p, tmask);
	}

	// Stage 2: compare-swap pairs (0, 2) and (1, 3).
	{
		const float32x4_t d_p = __builtin_shufflevector(d, d, 2, 3, 0, 1);
		const uint32x4_t i_p = __builtin_shufflevector(idx, idx, 2, 3, 0, 1);
		const uint32x4_t t_p = __builtin_shufflevector(tmask, tmask, 2, 3, 0, 1);
		const uint32x4_t lt = less_mask(d_p, d, t_p, tmask);
		const uint32x4_t sel = __builtin_shufflevector(lt, lt, 0, 1, 0, 1);
		d = vbslq_f32(sel, d_p, d);
		idx = vbslq_u32(sel, i_p, idx);
		tmask = vbslq_u32(sel, t_p, tmask);
	}

	// Stage 3: compare-swap middle pair (1, 2).
	{
		const float32x4_t d_p = __builtin_shufflevector(d, d, 0, 2, 1, 3);
		const uint32x4_t i_p = __builtin_shufflevector(idx, idx, 0, 2, 1, 3);
		const uint32x4_t t_p = __builtin_shufflevector(tmask, tmask, 0, 2, 1, 3);
		const uint32x4_t lt = less_mask(d_p, d, t_p, tmask);
		const uint32x4_t sel = vandq_u32(vdupq_laneq_u32(lt, 1), vld1q_u32(kMidMask));
		d = vbslq_f32(sel, d_p, d);
		idx = vbslq_u32(sel, i_p, idx);
	}

	io_dist = SimdVec4(d);
	io_indices = SimdUVec4(idx);
	return hit_count;
}

/// 3D FP32 ARM64 NEON vector stored in a 16-byte aligned `float32x4_t` (lane 3 ignored in geometric ops).
struct alignas(BOIL_SIMD_ALIGN) SimdVec3 {
	float32x4_t v;

	BOIL_FORCE_INLINE SimdVec3() noexcept : v(vdupq_n_f32(0.0f)) {}
	BOIL_FORCE_INLINE explicit SimdVec3(float32x4_t raw) noexcept : v(raw) {}
	BOIL_FORCE_INLINE explicit SimdVec3(const SimdVec4 &v4) noexcept : v(v4.v) {}
	BOIL_FORCE_INLINE SimdVec3(float x, float y, float z) noexcept {
		const float vals[4] = {x, y, z, 0.0f};
		v = vld1q_f32(vals);
	}

	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec3 zero() noexcept { return SimdVec3(vdupq_n_f32(0.0f)); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec3 splat(float s) noexcept { return SimdVec3(vdupq_n_f32(s)); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec3 unit_x() noexcept { return SimdVec3(1.0f, 0.0f, 0.0f); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec3 unit_y() noexcept { return SimdVec3(0.0f, 1.0f, 0.0f); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec3 unit_z() noexcept { return SimdVec3(0.0f, 0.0f, 1.0f); }

	/// Safe 3-float load (reads exactly 12 bytes — safe at buffer/page boundaries).
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec3 load3(const float *ptr) noexcept {
		float32x4_t r = vcombine_f32(vld1_f32(ptr), vdup_n_f32(0.0f));
		r = vld1q_lane_f32(ptr + 2, r, 2);
		return SimdVec3(r);
	}
	/// Safe 3-float store (writes exactly 12 bytes).
	BOIL_FORCE_INLINE void store3(float *ptr) const noexcept {
		vst1_f32(ptr, vget_low_f32(v));
		vst1q_lane_f32(ptr + 2, v, 2);
	}

	[[nodiscard]] BOIL_FORCE_INLINE float x() const noexcept { return vgetq_lane_f32(v, 0); }
	[[nodiscard]] BOIL_FORCE_INLINE float y() const noexcept { return vgetq_lane_f32(v, 1); }
	[[nodiscard]] BOIL_FORCE_INLINE float z() const noexcept { return vgetq_lane_f32(v, 2); }

	template <int I>
	[[nodiscard]] BOIL_FORCE_INLINE float lane() const noexcept {
		static_assert(I >= 0 && I < 3);
		return vgetq_lane_f32(v, I);
	}

	[[nodiscard]] BOIL_FORCE_INLINE float operator[](uint32_t i) const noexcept {
		alignas(16) float tmp[4];
		vst1q_f32(tmp, v);
		return tmp[i];
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 to_vec4(float w = 0.0f) const noexcept {
		return SimdVec4(vsetq_lane_f32(w, v, 3));
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 operator+(const SimdVec3 &rhs) const noexcept { return SimdVec3(vaddq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 operator-(const SimdVec3 &rhs) const noexcept { return SimdVec3(vsubq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 operator*(const SimdVec3 &rhs) const noexcept { return SimdVec3(vmulq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 operator/(const SimdVec3 &rhs) const noexcept { return SimdVec3(vdivq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 operator*(float s) const noexcept { return SimdVec3(vmulq_n_f32(v, s)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 operator/(float s) const noexcept { return SimdVec3(vdivq_f32(v, vdupq_n_f32(s))); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 operator-() const noexcept { return SimdVec3(vnegq_f32(v)); }

	BOIL_FORCE_INLINE SimdVec3 &operator+=(const SimdVec3 &rhs) noexcept { v = vaddq_f32(v, rhs.v); return *this; }
	BOIL_FORCE_INLINE SimdVec3 &operator-=(const SimdVec3 &rhs) noexcept { v = vsubq_f32(v, rhs.v); return *this; }
	BOIL_FORCE_INLINE SimdVec3 &operator*=(const SimdVec3 &rhs) noexcept { v = vmulq_f32(v, rhs.v); return *this; }
	BOIL_FORCE_INLINE SimdVec3 &operator/=(const SimdVec3 &rhs) noexcept { v = vdivq_f32(v, rhs.v); return *this; }
	BOIL_FORCE_INLINE SimdVec3 &operator*=(float s) noexcept { v = vmulq_n_f32(v, s); return *this; }
	BOIL_FORCE_INLINE SimdVec3 &operator/=(float s) noexcept { v = vdivq_f32(v, vdupq_n_f32(s)); return *this; }

	/// Computes a * b + c using IEEE-754 fused multiply-add.
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec3 fma(const SimdVec3 &a, const SimdVec3 &b, const SimdVec3 &c) noexcept {
		return SimdVec3(vfmaq_f32(c.v, a.v, b.v));
	}
	/// Computes c - a * b using IEEE-754 fused multiply-subtract.
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec3 fnma(const SimdVec3 &a, const SimdVec3 &b, const SimdVec3 &c) noexcept {
		return SimdVec3(vfmsq_f32(c.v, a.v, b.v));
	}

	/// 3D dot product ignoring lane 3 completely (safe even if lane 3 holds NaN/Inf).
	[[nodiscard]] BOIL_FORCE_INLINE static float dot(const SimdVec3 &a, const SimdVec3 &b) noexcept {
		const float32x4_t prod = vsetq_lane_f32(0.0f, vmulq_f32(a.v, b.v), 3);
		return vaddvq_f32(prod);
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec3 dot_splat(const SimdVec3 &a, const SimdVec3 &b) noexcept {
		return splat(dot(a, b));
	}

	/// 3D right-handed cross product using NEON shuffles + fused multiply-subtract.
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec3 cross(const SimdVec3 &a, const SimdVec3 &b) noexcept {
		const float32x4_t a_yzx = __builtin_shufflevector(a.v, a.v, 1, 2, 0, 0);
		const float32x4_t b_yzx = __builtin_shufflevector(b.v, b.v, 1, 2, 0, 0);
		const float32x4_t tmp = vfmsq_f32(vmulq_f32(a.v, b_yzx), a_yzx, b.v);
		return SimdVec3(__builtin_shufflevector(tmp, tmp, 1, 2, 0, 0));
	}

	[[nodiscard]] BOIL_FORCE_INLINE float length_sq() const noexcept { return dot(*this, *this); }
	[[nodiscard]] BOIL_FORCE_INLINE float length() const noexcept { return std::sqrt(length_sq()); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 normalized() const noexcept { return *this / length(); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 normalized_or(const SimdVec3 &fallback, float min_len_sq = 1e-12f) const noexcept {
		const float lsq = length_sq();
		return (lsq > min_len_sq) ? (*this / std::sqrt(lsq)) : fallback;
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 abs() const noexcept { return SimdVec3(vabsq_f32(v)); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec3 min(const SimdVec3 &a, const SimdVec3 &b) noexcept { return SimdVec3(vminq_f32(a.v, b.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec3 max(const SimdVec3 &a, const SimdVec3 &b) noexcept { return SimdVec3(vmaxq_f32(a.v, b.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec3 clamp(const SimdVec3 &val, const SimdVec3 &lo, const SimdVec3 &hi) noexcept {
		return min(max(val, lo), hi);
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdVec3 select(const SimdUVec4 &mask, const SimdVec3 &when_true, const SimdVec3 &when_false) noexcept {
		return SimdVec3(vbslq_f32(mask.v, when_true.v, when_false.v));
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_eq(const SimdVec3 &rhs) const noexcept { return SimdUVec4(vceqq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_lt(const SimdVec3 &rhs) const noexcept { return SimdUVec4(vcltq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_le(const SimdVec3 &rhs) const noexcept { return SimdUVec4(vcleq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_gt(const SimdVec3 &rhs) const noexcept { return SimdUVec4(vcgtq_f32(v, rhs.v)); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdUVec4 cmp_ge(const SimdVec3 &rhs) const noexcept { return SimdUVec4(vcgeq_f32(v, rhs.v)); }

	[[nodiscard]] BOIL_FORCE_INLINE bool is_finite() const noexcept {
		const uint32x4_t exp_mask = vdupq_n_u32(0x7F80'0000u);
		const uint32x4_t nf = vsetq_lane_u32(0u, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v), exp_mask), exp_mask), 3);
		return vmaxvq_u32(nf) == 0u;
	}
	[[nodiscard]] BOIL_FORCE_INLINE bool any_nan() const noexcept {
		const uint32x4_t eq = vsetq_lane_u32(0xFFFF'FFFFu, vceqq_f32(v, v), 3);
		return vminvq_u32(eq) == 0u;
	}
	[[nodiscard]] BOIL_FORCE_INLINE bool is_near_zero(float eps_sq = 1e-12f) const noexcept { return length_sq() <= eps_sq; }
	[[nodiscard]] BOIL_FORCE_INLINE bool is_close(const SimdVec3 &rhs, float eps_sq = 1e-12f) const noexcept {
		return (*this - rhs).length_sq() <= eps_sq;
	}

	/// Returns an arbitrary unit vector perpendicular to this vector (assumed non-zero).
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 perpendicular() const noexcept {
		const float ax = std::abs(x());
		const float ay = std::abs(y());
		const SimdVec3 ref = (ax < ay) ? unit_x() : unit_y();
		return cross(*this, ref).normalized_or(unit_z());
	}
};

[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 operator*(float s, const SimdVec3 &v) noexcept {
	return v * s;
}

/// 3D FP64 ARM64 NEON vector stored as paired `float64x2_t` registers (`lo = {x, y}`, `hi = {z, 0}`).
/// Eliminates Jolt's scalar DVec3::Cross and DVec3::IsNaN gaps using full 2-wide NEON FP64 instructions.
struct alignas(BOIL_SIMD_ALIGN) SimdDVec3 {
	float64x2_t lo;
	float64x2_t hi;

	BOIL_FORCE_INLINE SimdDVec3() noexcept : lo(vdupq_n_f64(0.0)), hi(vdupq_n_f64(0.0)) {}
	BOIL_FORCE_INLINE SimdDVec3(float64x2_t in_lo, float64x2_t in_hi) noexcept : lo(in_lo), hi(in_hi) {}
	BOIL_FORCE_INLINE SimdDVec3(double x, double y, double z) noexcept {
		const double xy[2] = {x, y};
		lo = vld1q_f64(xy);
		hi = vsetq_lane_f64(z, vdupq_n_f64(0.0), 0);
	}
	BOIL_FORCE_INLINE explicit SimdDVec3(const SimdVec3 &v3f) noexcept
		: lo(vcvt_f64_f32(vget_low_f32(v3f.v)))
		, hi(vsetq_lane_f64(0.0, vcvt_f64_f32(vget_high_f32(v3f.v)), 1)) {}

	[[nodiscard]] BOIL_FORCE_INLINE static SimdDVec3 zero() noexcept { return SimdDVec3(); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdDVec3 splat(double s) noexcept {
		return SimdDVec3(vdupq_n_f64(s), vsetq_lane_f64(s, vdupq_n_f64(0.0), 0));
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdDVec3 unit_x() noexcept { return SimdDVec3(1.0, 0.0, 0.0); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdDVec3 unit_y() noexcept { return SimdDVec3(0.0, 1.0, 0.0); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdDVec3 unit_z() noexcept { return SimdDVec3(0.0, 0.0, 1.0); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdDVec3 from_vec3f(const SimdVec3 &v3f) noexcept { return SimdDVec3(v3f); }

	[[nodiscard]] BOIL_FORCE_INLINE static SimdDVec3 load3(const double *ptr) noexcept {
		return SimdDVec3(vld1q_f64(ptr), vsetq_lane_f64(ptr[2], vdupq_n_f64(0.0), 0));
	}
	BOIL_FORCE_INLINE void store3(double *ptr) const noexcept {
		vst1q_f64(ptr, lo);
		vst1q_lane_f64(ptr + 2, hi, 0);
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 to_vec3f() const noexcept {
		return SimdVec3(vcombine_f32(vcvt_f32_f64(lo), vcvt_f32_f64(vsetq_lane_f64(0.0, hi, 1))));
	}

	[[nodiscard]] BOIL_FORCE_INLINE double x() const noexcept { return vgetq_lane_f64(lo, 0); }
	[[nodiscard]] BOIL_FORCE_INLINE double y() const noexcept { return vgetq_lane_f64(lo, 1); }
	[[nodiscard]] BOIL_FORCE_INLINE double z() const noexcept { return vgetq_lane_f64(hi, 0); }

	[[nodiscard]] BOIL_FORCE_INLINE double operator[](uint32_t i) const noexcept {
		const double vals[3] = {x(), y(), z()};
		return vals[i];
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 operator+(const SimdDVec3 &rhs) const noexcept {
		return SimdDVec3(vaddq_f64(lo, rhs.lo), vaddq_f64(hi, rhs.hi));
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 operator-(const SimdDVec3 &rhs) const noexcept {
		return SimdDVec3(vsubq_f64(lo, rhs.lo), vsubq_f64(hi, rhs.hi));
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 operator*(const SimdDVec3 &rhs) const noexcept {
		return SimdDVec3(vmulq_f64(lo, rhs.lo), vmulq_f64(hi, rhs.hi));
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 operator/(const SimdDVec3 &rhs) const noexcept {
		return SimdDVec3(vdivq_f64(lo, rhs.lo), vsetq_lane_f64(vgetq_lane_f64(hi, 0) / vgetq_lane_f64(rhs.hi, 0), vdupq_n_f64(0.0), 0));
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 operator*(double s) const noexcept {
		const float64x2_t sv = vdupq_n_f64(s);
		return SimdDVec3(vmulq_f64(lo, sv), vmulq_f64(hi, sv));
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 operator/(double s) const noexcept {
		const float64x2_t sv = vdupq_n_f64(s);
		return SimdDVec3(vdivq_f64(lo, sv), vdivq_f64(hi, sv));
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 operator-() const noexcept {
		return SimdDVec3(vnegq_f64(lo), vnegq_f64(hi));
	}

	BOIL_FORCE_INLINE SimdDVec3 &operator+=(const SimdDVec3 &rhs) noexcept { lo = vaddq_f64(lo, rhs.lo); hi = vaddq_f64(hi, rhs.hi); return *this; }
	BOIL_FORCE_INLINE SimdDVec3 &operator-=(const SimdDVec3 &rhs) noexcept { lo = vsubq_f64(lo, rhs.lo); hi = vsubq_f64(hi, rhs.hi); return *this; }
	BOIL_FORCE_INLINE SimdDVec3 &operator*=(const SimdDVec3 &rhs) noexcept { lo = vmulq_f64(lo, rhs.lo); hi = vmulq_f64(hi, rhs.hi); return *this; }
	BOIL_FORCE_INLINE SimdDVec3 &operator*=(double s) noexcept {
		const float64x2_t sv = vdupq_n_f64(s);
		lo = vmulq_f64(lo, sv);
		hi = vmulq_f64(hi, sv);
		return *this;
	}
	BOIL_FORCE_INLINE SimdDVec3 &operator/=(double s) noexcept {
		const float64x2_t sv = vdupq_n_f64(s);
		lo = vdivq_f64(lo, sv);
		hi = vdivq_f64(hi, sv);
		return *this;
	}

	[[nodiscard]] BOIL_FORCE_INLINE static SimdDVec3 fma(const SimdDVec3 &a, const SimdDVec3 &b, const SimdDVec3 &c) noexcept {
		return SimdDVec3(vfmaq_f64(c.lo, a.lo, b.lo), vfmaq_f64(c.hi, a.hi, b.hi));
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdDVec3 fnma(const SimdDVec3 &a, const SimdDVec3 &b, const SimdDVec3 &c) noexcept {
		return SimdDVec3(vfmsq_f64(c.lo, a.lo, b.lo), vfmsq_f64(c.hi, a.hi, b.hi));
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 abs() const noexcept {
		return SimdDVec3(vabsq_f64(lo), vabsq_f64(hi));
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 sqrt() const noexcept {
		return SimdDVec3(vsqrtq_f64(lo), vsqrtq_f64(hi));
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdDVec3 min(const SimdDVec3 &a, const SimdDVec3 &b) noexcept {
		return SimdDVec3(vminq_f64(a.lo, b.lo), vminq_f64(a.hi, b.hi));
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdDVec3 max(const SimdDVec3 &a, const SimdDVec3 &b) noexcept {
		return SimdDVec3(vmaxq_f64(a.lo, b.lo), vmaxq_f64(a.hi, b.hi));
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdDVec3 clamp(const SimdDVec3 &val, const SimdDVec3 &lo_v, const SimdDVec3 &hi_v) noexcept {
		return min(max(val, lo_v), hi_v);
	}

	/// 3D FP64 dot product ignoring lane `hi[1]`.
	[[nodiscard]] BOIL_FORCE_INLINE static double dot(const SimdDVec3 &a, const SimdDVec3 &b) noexcept {
		const float64x2_t p_lo = vmulq_f64(a.lo, b.lo);
		return vaddvq_f64(p_lo) + vgetq_lane_f64(a.hi, 0) * vgetq_lane_f64(b.hi, 0);
	}

	/// Vectorized NEON FP64 3D cross product (eliminates Jolt's scalar DVec3::Cross fallback).
	[[nodiscard]] BOIL_FORCE_INLINE static SimdDVec3 cross(const SimdDVec3 &a, const SimdDVec3 &b) noexcept {
		const float64x2_t zero_d = vdupq_n_f64(0.0);
		const float64x2_t a_yz = vextq_f64(a.lo, a.hi, 1);
		const float64x2_t a_zx = vcombine_f64(vget_low_f64(a.hi), vget_low_f64(a.lo));
		const float64x2_t b_yz = vextq_f64(b.lo, b.hi, 1);
		const float64x2_t b_zx = vcombine_f64(vget_low_f64(b.hi), vget_low_f64(b.lo));

		const float64x2_t out_lo = vfmsq_f64(vmulq_f64(a_yz, b_zx), a_zx, b_yz);
		const float64x2_t a_xy = a.lo;
		const float64x2_t b_yx = vcombine_f64(vget_high_f64(b.lo), vget_low_f64(b.lo));
		const float64x2_t z_pair = vmulq_f64(a_xy, b_yx);
		const float64x2_t out_hi = vsetq_lane_f64(vgetq_lane_f64(z_pair, 0) - vgetq_lane_f64(z_pair, 1), zero_d, 0);
		return SimdDVec3(out_lo, out_hi);
	}

	[[nodiscard]] BOIL_FORCE_INLINE double length_sq() const noexcept { return dot(*this, *this); }
	[[nodiscard]] BOIL_FORCE_INLINE double length() const noexcept { return std::sqrt(length_sq()); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 normalized() const noexcept { return *this / length(); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 normalized_or(const SimdDVec3 &fallback, double min_len_sq = 1e-24) const noexcept {
		const double lsq = length_sq();
		return (lsq > min_len_sq) ? (*this / std::sqrt(lsq)) : fallback;
	}

	/// Bit-exact NEON FP64 finiteness test (checks x, y, z; ignores `hi[1]`).
	[[nodiscard]] BOIL_FORCE_INLINE bool is_finite() const noexcept {
		const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0'0000'0000'0000ull);
		const uint64x2_t nf_lo = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(lo), exp_mask), exp_mask);
		const uint64x2_t nf_hi = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(hi), exp_mask), exp_mask);
		return (vgetq_lane_u64(nf_lo, 0) | vgetq_lane_u64(nf_lo, 1) | vgetq_lane_u64(nf_hi, 0)) == 0ull;
	}

	/// NEON FP64 NaN test (checks x, y, z; ignores `hi[1]`).
	[[nodiscard]] BOIL_FORCE_INLINE bool is_nan() const noexcept {
		const uint64x2_t ok_lo = vceqq_f64(lo, lo);
		const uint64x2_t ok_hi = vceqq_f64(hi, hi);
		return (~vgetq_lane_u64(ok_lo, 0) | ~vgetq_lane_u64(ok_lo, 1) | ~vgetq_lane_u64(ok_hi, 0)) != 0ull;
	}

	[[nodiscard]] BOIL_FORCE_INLINE bool is_close(const SimdDVec3 &rhs, double eps_sq = 1e-20) const noexcept {
		return (*this - rhs).length_sq() <= eps_sq;
	}
};

[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 operator*(double s, const SimdDVec3 &v) noexcept {
	return v * s;
}

} // namespace boil::math

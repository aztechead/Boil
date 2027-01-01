// Boil Physics Engine — Layer 1 Quaternions (FP32 + Full FP64 DQuat) & Matrices (NEON)
// SPDX-License-Identifier: MIT

#pragma once

#include "math_simd.hpp"

#include <boil/platform.hpp>
#include <boil/units.hpp>

#include <arm_neon.h>
#include <cmath>
#include <cstdint>

namespace boil::math {

/// Unit quaternion in FP32 stored as `(x, y, z, w)` in a 16-byte aligned NEON register.
struct alignas(BOIL_SIMD_ALIGN) SimdQuat {
	float32x4_t v;

	BOIL_FORCE_INLINE SimdQuat() noexcept {
		const float id[4] = {0.0f, 0.0f, 0.0f, 1.0f};
		v = vld1q_f32(id);
	}
	BOIL_FORCE_INLINE explicit SimdQuat(float32x4_t raw) noexcept : v(raw) {}
	BOIL_FORCE_INLINE SimdQuat(float x, float y, float z, float w) noexcept {
		const float vals[4] = {x, y, z, w};
		v = vld1q_f32(vals);
	}

	[[nodiscard]] BOIL_FORCE_INLINE static SimdQuat identity() noexcept { return SimdQuat(); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdQuat from_vec4(const SimdVec4 &v4) noexcept { return SimdQuat(v4.v); }

	[[nodiscard]] BOIL_FORCE_INLINE float x() const noexcept { return vgetq_lane_f32(v, 0); }
	[[nodiscard]] BOIL_FORCE_INLINE float y() const noexcept { return vgetq_lane_f32(v, 1); }
	[[nodiscard]] BOIL_FORCE_INLINE float z() const noexcept { return vgetq_lane_f32(v, 2); }
	[[nodiscard]] BOIL_FORCE_INLINE float w() const noexcept { return vgetq_lane_f32(v, 3); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 imaginary() const noexcept { return SimdVec3(vsetq_lane_f32(0.0f, v, 3)); }
	[[nodiscard]] BOIL_FORCE_INLINE float real() const noexcept { return w(); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 as_vec4() const noexcept { return SimdVec4(v); }

	[[nodiscard]] BOIL_FORCE_INLINE SimdQuat conjugate() const noexcept {
		static constexpr float kSign[4] = {-1.0f, -1.0f, -1.0f, 1.0f};
		return SimdQuat(vmulq_f32(v, vld1q_f32(kSign)));
	}
	[[nodiscard]] BOIL_FORCE_INLINE static float dot(const SimdQuat &a, const SimdQuat &b) noexcept {
		return vaddvq_f32(vmulq_f32(a.v, b.v));
	}
	[[nodiscard]] BOIL_FORCE_INLINE float length_sq() const noexcept { return dot(*this, *this); }
	[[nodiscard]] BOIL_FORCE_INLINE float length() const noexcept { return std::sqrt(length_sq()); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdQuat normalized() const noexcept {
		return SimdQuat(vdivq_f32(v, vdupq_n_f32(length())));
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdQuat normalized_or_identity() const noexcept {
		const float lsq = length_sq();
		return (lsq > 1e-12f) ? SimdQuat(vdivq_f32(v, vdupq_n_f32(std::sqrt(lsq)))) : identity();
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdQuat inverse() const noexcept {
		const float lsq = length_sq();
		const SimdQuat c = conjugate();
		return (lsq > 1e-12f) ? SimdQuat(vdivq_f32(c.v, vdupq_n_f32(lsq))) : identity();
	}

	/// Vectorized NEON Hamilton product `a * b`.
	[[nodiscard]] BOIL_FORCE_INLINE SimdQuat operator*(const SimdQuat &b) const noexcept {
		static constexpr float kSignX[4] = {1.0f, -1.0f, 1.0f, -1.0f};
		static constexpr float kSignY[4] = {1.0f, 1.0f, -1.0f, -1.0f};
		static constexpr float kSignZ[4] = {-1.0f, 1.0f, 1.0f, -1.0f};

		const float32x4_t b_wzyx = __builtin_shufflevector(b.v, b.v, 3, 2, 1, 0);
		const float32x4_t b_zwxy = __builtin_shufflevector(b.v, b.v, 2, 3, 0, 1);
		const float32x4_t b_yxwz = __builtin_shufflevector(b.v, b.v, 1, 0, 3, 2);

		float32x4_t acc = vmulq_f32(vdupq_laneq_f32(v, 3), b.v);
		acc = vfmaq_f32(acc, vdupq_laneq_f32(v, 0), vmulq_f32(b_wzyx, vld1q_f32(kSignX)));
		acc = vfmaq_f32(acc, vdupq_laneq_f32(v, 1), vmulq_f32(b_zwxy, vld1q_f32(kSignY)));
		acc = vfmaq_f32(acc, vdupq_laneq_f32(v, 2), vmulq_f32(b_yxwz, vld1q_f32(kSignZ)));
		return SimdQuat(acc);
	}

	/// Rotates `vec` by this unit quaternion without converting to a matrix.
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 rotate(const SimdVec3 &vec) const noexcept {
		const SimdVec3 qv = imaginary();
		const SimdVec3 t = SimdVec3::cross(qv, vec) * 2.0f;
		return SimdVec3::fma(t, SimdVec3(vdupq_laneq_f32(v, 3)), vec) + SimdVec3::cross(qv, t);
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 inv_rotate(const SimdVec3 &vec) const noexcept {
		return conjugate().rotate(vec);
	}

	[[nodiscard]] BOIL_FORCE_INLINE static SimdQuat from_axis_angle(const SimdVec3 &axis, float angle_rad) noexcept {
		const float half = 0.5f * angle_rad;
		const float s = std::sin(half);
		const float c = std::cos(half);
		const SimdVec3 u = axis.normalized_or(SimdVec3::unit_y());
		return SimdQuat(vsetq_lane_f32(c, (u * s).v, 3));
	}

	/// Exponential map `exp(0.5 * rot_vec)` with Taylor fallback for small rotation angles.
	[[nodiscard]] BOIL_FORCE_INLINE static SimdQuat from_rotation_vector(const SimdVec3 &rot_vec) noexcept {
		const float theta_sq = rot_vec.length_sq();
		if (theta_sq < 1e-8f) {
			const float c = 1.0f - theta_sq * (1.0f / 8.0f);
			const float k = 0.5f - theta_sq * (1.0f / 48.0f);
			return SimdQuat(vsetq_lane_f32(c, (rot_vec * k).v, 3)).normalized();
		}
		const float theta = std::sqrt(theta_sq);
		const float half = 0.5f * theta;
		const float k = std::sin(half) / theta;
		return SimdQuat(vsetq_lane_f32(std::cos(half), (rot_vec * k).v, 3));
	}

	/// Shortest-arc unit quaternion rotating direction `from` onto direction `to`.
	[[nodiscard]] BOIL_FORCE_INLINE static SimdQuat from_to(const SimdVec3 &from, const SimdVec3 &to) noexcept {
		const SimdVec3 u = from.normalized_or(SimdVec3::unit_x());
		const SimdVec3 v_dir = to.normalized_or(SimdVec3::unit_x());
		const float d = SimdVec3::dot(u, v_dir);
		if (d < -0.999999f) {
			const SimdVec3 ortho = u.perpendicular();
			return SimdQuat(ortho.x(), ortho.y(), ortho.z(), 0.0f);
		}
		const SimdVec3 cr = SimdVec3::cross(u, v_dir);
		return SimdQuat(cr.x(), cr.y(), cr.z(), 1.0f + d).normalized();
	}

	/// Shortest-path spherical linear interpolation between unit quaternions `a` and `b`.
	[[nodiscard]] BOIL_FORCE_INLINE static SimdQuat slerp(const SimdQuat &a, const SimdQuat &b, float t) noexcept {
		float cos_theta = dot(a, b);
		SimdQuat b_adj = b;
		if (cos_theta < 0.0f) {
			cos_theta = -cos_theta;
			b_adj = SimdQuat(vnegq_f32(b.v));
		}
		if (cos_theta > 0.9995f) {
			const float32x4_t lerp = vfmaq_f32(vmulq_n_f32(a.v, 1.0f - t), b_adj.v, vdupq_n_f32(t));
			return SimdQuat(lerp).normalized();
		}
		const float theta = std::acos(cos_theta);
		const float inv_sin = 1.0f / std::sin(theta);
		const float w0 = std::sin((1.0f - t) * theta) * inv_sin;
		const float w1 = std::sin(t * theta) * inv_sin;
		return SimdQuat(vfmaq_f32(vmulq_n_f32(a.v, w0), b_adj.v, vdupq_n_f32(w1)));
	}

	/// Integrates world-space angular velocity `omega` over `dt`: `q_next = normalize(exp(0.5 * omega * dt) * q)`.
	[[nodiscard]] BOIL_FORCE_INLINE SimdQuat integrate_angular_velocity(const SimdVec3 &omega, float dt) const noexcept {
		return (from_rotation_vector(omega * dt) * (*this)).normalized();
	}

	BOIL_FORCE_INLINE void to_axis_angle(SimdVec3 &out_axis, float &out_angle) const noexcept {
		const SimdQuat q = (w() < 0.0f) ? SimdQuat(vnegq_f32(v)) : *this;
		const float sin_half_sq = q.imaginary().length_sq();
		if (sin_half_sq < 1e-12f) {
			out_axis = SimdVec3::unit_x();
			out_angle = 0.0f;
			return;
		}
		const float sin_half = std::sqrt(sin_half_sq);
		out_axis = q.imaginary() / sin_half;
		out_angle = 2.0f * std::atan2(sin_half, q.w());
	}

	[[nodiscard]] BOIL_FORCE_INLINE bool is_unit(float eps = 1e-4f) const noexcept {
		return std::abs(length_sq() - 1.0f) <= eps;
	}
	[[nodiscard]] BOIL_FORCE_INLINE bool is_finite() const noexcept {
		return as_vec4().is_finite();
	}
};

/// Full 64-bit precision unit quaternion (`lo = {x, y}`, `hi = {z, w}`) vectorized with ARM64 NEON FP64.
/// Preserves sub-nanometer surface accuracy when rotating planetary-scale bodies (e.g. 6,371 km radius).
struct alignas(BOIL_SIMD_ALIGN) DQuat {
	float64x2_t lo;
	float64x2_t hi;

	BOIL_FORCE_INLINE DQuat() noexcept {
		lo = vdupq_n_f64(0.0);
		const double zw[2] = {0.0, 1.0};
		hi = vld1q_f64(zw);
	}
	BOIL_FORCE_INLINE DQuat(float64x2_t in_lo, float64x2_t in_hi) noexcept : lo(in_lo), hi(in_hi) {}
	BOIL_FORCE_INLINE DQuat(double x, double y, double z, double w) noexcept {
		const double xy[2] = {x, y};
		const double zw[2] = {z, w};
		lo = vld1q_f64(xy);
		hi = vld1q_f64(zw);
	}

	[[nodiscard]] BOIL_FORCE_INLINE static DQuat identity() noexcept { return DQuat(); }
	[[nodiscard]] BOIL_FORCE_INLINE static DQuat from_quat_f32(const SimdQuat &q) noexcept {
		return DQuat(vcvt_f64_f32(vget_low_f32(q.v)), vcvt_f64_f32(vget_high_f32(q.v)));
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdQuat to_quat_f32() const noexcept {
		return SimdQuat(vcombine_f32(vcvt_f32_f64(lo), vcvt_f32_f64(hi)));
	}

	[[nodiscard]] BOIL_FORCE_INLINE double x() const noexcept { return vgetq_lane_f64(lo, 0); }
	[[nodiscard]] BOIL_FORCE_INLINE double y() const noexcept { return vgetq_lane_f64(lo, 1); }
	[[nodiscard]] BOIL_FORCE_INLINE double z() const noexcept { return vgetq_lane_f64(hi, 0); }
	[[nodiscard]] BOIL_FORCE_INLINE double w() const noexcept { return vgetq_lane_f64(hi, 1); }
	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 imaginary() const noexcept {
		return SimdDVec3(lo, vsetq_lane_f64(0.0, hi, 1));
	}
	[[nodiscard]] BOIL_FORCE_INLINE double real() const noexcept { return w(); }

	[[nodiscard]] BOIL_FORCE_INLINE DQuat conjugate() const noexcept {
		static constexpr double kSignHi[2] = {-1.0, 1.0};
		return DQuat(vnegq_f64(lo), vmulq_f64(hi, vld1q_f64(kSignHi)));
	}
	[[nodiscard]] BOIL_FORCE_INLINE static double dot(const DQuat &a, const DQuat &b) noexcept {
		return vaddvq_f64(vfmaq_f64(vmulq_f64(a.lo, b.lo), a.hi, b.hi));
	}
	[[nodiscard]] BOIL_FORCE_INLINE double length_sq() const noexcept { return dot(*this, *this); }
	[[nodiscard]] BOIL_FORCE_INLINE double length() const noexcept { return std::sqrt(length_sq()); }
	[[nodiscard]] BOIL_FORCE_INLINE DQuat normalized() const noexcept {
		const float64x2_t len = vdupq_n_f64(length());
		return DQuat(vdivq_f64(lo, len), vdivq_f64(hi, len));
	}
	[[nodiscard]] BOIL_FORCE_INLINE DQuat normalized_or_identity() const noexcept {
		const double lsq = length_sq();
		if (lsq <= 1e-24) {
			return identity();
		}
		const float64x2_t len = vdupq_n_f64(std::sqrt(lsq));
		return DQuat(vdivq_f64(lo, len), vdivq_f64(hi, len));
	}
	[[nodiscard]] BOIL_FORCE_INLINE DQuat inverse() const noexcept {
		const double lsq = length_sq();
		if (lsq <= 1e-24) {
			return identity();
		}
		const DQuat c = conjugate();
		const float64x2_t denom = vdupq_n_f64(lsq);
		return DQuat(vdivq_f64(c.lo, denom), vdivq_f64(c.hi, denom));
	}

	/// Full 64-bit NEON Hamilton product `a * b`.
	[[nodiscard]] BOIL_FORCE_INLINE DQuat operator*(const DQuat &b) const noexcept {
		static constexpr double kPosNeg[2] = {1.0, -1.0};
		static constexpr double kNegPos[2] = {-1.0, 1.0};
		const float64x2_t pn = vld1q_f64(kPosNeg);
		const float64x2_t np = vld1q_f64(kNegPos);

		const float64x2_t ax = vdupq_laneq_f64(lo, 0);
		const float64x2_t ay = vdupq_laneq_f64(lo, 1);
		const float64x2_t az = vdupq_laneq_f64(hi, 0);
		const float64x2_t aw = vdupq_laneq_f64(hi, 1);

		const float64x2_t b_wz = vcombine_f64(vget_high_f64(b.hi), vget_low_f64(b.hi));
		const float64x2_t b_yx = vcombine_f64(vget_high_f64(b.lo), vget_low_f64(b.lo));
		const float64x2_t b_w_nz = vmulq_f64(b_wz, pn);

		float64x2_t r_lo = vmulq_f64(aw, b.lo);
		r_lo = vfmaq_f64(r_lo, ax, b_w_nz);
		r_lo = vfmaq_f64(r_lo, ay, b.hi);
		r_lo = vfmaq_f64(r_lo, az, vmulq_f64(b_yx, np));

		float64x2_t r_hi = vmulq_f64(aw, b.hi);
		r_hi = vfmaq_f64(r_hi, ax, vmulq_f64(b_yx, pn));
		r_hi = vfmaq_f64(r_hi, ay, vnegq_f64(b.lo));
		r_hi = vfmaq_f64(r_hi, az, b_w_nz);

		return DQuat(r_lo, r_hi);
	}

	/// Exact FP64 rotation of `vec` by this unit quaternion (sub-nanometer accuracy at planetary scale).
	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 rotate(const SimdDVec3 &vec) const noexcept {
		const SimdDVec3 qv = imaginary();
		const SimdDVec3 t = SimdDVec3::cross(qv, vec) * 2.0;
		return SimdDVec3::fma(t, SimdDVec3::splat(w()), vec) + SimdDVec3::cross(qv, t);
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 inv_rotate(const SimdDVec3 &vec) const noexcept {
		return conjugate().rotate(vec);
	}

	[[nodiscard]] BOIL_FORCE_INLINE static DQuat from_axis_angle(const SimdDVec3 &axis, double angle_rad) noexcept {
		const double half = 0.5 * angle_rad;
		const double s = std::sin(half);
		const double c = std::cos(half);
		const SimdDVec3 u = axis.normalized_or(SimdDVec3::unit_y());
		return DQuat(vmulq_n_f64(u.lo, s), vsetq_lane_f64(c, vmulq_n_f64(u.hi, s), 1));
	}

	/// Exponential map `exp(0.5 * rot_vec)` with full-FP64 Horner polynomial for `|theta| <= 0.25 rad`.
	[[nodiscard]] BOIL_FORCE_INLINE static DQuat from_rotation_vector(const SimdDVec3 &rot_vec) noexcept {
		const double theta_sq = rot_vec.length_sq();
		if (theta_sq <= 0.0625) {
			const double u2 = 0.25 * theta_sq;
			const double c = 1.0 + u2 * (-0.5 + u2 * ((1.0 / 24.0) + u2 * ((-1.0 / 720.0) + u2 * (1.0 / 40320.0))));
			const double k = 0.5 * (1.0 + u2 * ((-1.0 / 6.0) + u2 * ((1.0 / 120.0) + u2 * ((-1.0 / 5040.0) + u2 * (1.0 / 362880.0)))));
			return DQuat(vmulq_n_f64(rot_vec.lo, k), vsetq_lane_f64(c, vmulq_n_f64(rot_vec.hi, k), 1));
		}
		const double theta = std::sqrt(theta_sq);
		const double half = 0.5 * theta;
		const double k = std::sin(half) / theta;
		return DQuat(vmulq_n_f64(rot_vec.lo, k), vsetq_lane_f64(std::cos(half), vmulq_n_f64(rot_vec.hi, k), 1));
	}

	[[nodiscard]] BOIL_FORCE_INLINE static DQuat from_to(const SimdDVec3 &from, const SimdDVec3 &to) noexcept {
		const SimdDVec3 u = from.normalized_or(SimdDVec3::unit_x());
		const SimdDVec3 v_dir = to.normalized_or(SimdDVec3::unit_x());
		const double d = SimdDVec3::dot(u, v_dir);
		if (d < -1.0 + 1e-14) {
			const SimdDVec3 ref = (std::abs(u.x()) < std::abs(u.y())) ? SimdDVec3::unit_x() : SimdDVec3::unit_y();
			const SimdDVec3 ortho = SimdDVec3::cross(u, ref).normalized_or(SimdDVec3::unit_z());
			return DQuat(ortho.x(), ortho.y(), ortho.z(), 0.0);
		}
		const SimdDVec3 cr = SimdDVec3::cross(u, v_dir);
		return DQuat(cr.x(), cr.y(), cr.z(), 1.0 + d).normalized();
	}

	[[nodiscard]] BOIL_FORCE_INLINE static DQuat slerp(const DQuat &a, const DQuat &b, double t) noexcept {
		double cos_theta = dot(a, b);
		DQuat b_adj = b;
		if (cos_theta < 0.0) {
			cos_theta = -cos_theta;
			b_adj = DQuat(vnegq_f64(b.lo), vnegq_f64(b.hi));
		}
		if (cos_theta > 1.0 - 1e-12) {
			const float64x2_t w0 = vdupq_n_f64(1.0 - t);
			const float64x2_t w1 = vdupq_n_f64(t);
			return DQuat(vfmaq_f64(vmulq_f64(a.lo, w0), b_adj.lo, w1), vfmaq_f64(vmulq_f64(a.hi, w0), b_adj.hi, w1)).normalized();
		}
		const double theta = std::acos(cos_theta);
		const double inv_sin = 1.0 / std::sin(theta);
		const float64x2_t w0 = vdupq_n_f64(std::sin((1.0 - t) * theta) * inv_sin);
		const float64x2_t w1 = vdupq_n_f64(std::sin(t * theta) * inv_sin);
		return DQuat(vfmaq_f64(vmulq_f64(a.lo, w0), b_adj.lo, w1), vfmaq_f64(vmulq_f64(a.hi, w0), b_adj.hi, w1));
	}

	/// Integrates world-space angular velocity `omega` (rad/s) over `dt` (s) in full FP64.
	[[nodiscard]] BOIL_FORCE_INLINE DQuat integrate_angular_velocity(const SimdDVec3 &omega, double dt) const noexcept {
		return (from_rotation_vector(omega * dt) * (*this)).normalized();
	}

	[[nodiscard]] BOIL_FORCE_INLINE bool is_unit(double eps = 1e-10) const noexcept {
		return std::abs(length_sq() - 1.0) <= eps;
	}
	[[nodiscard]] BOIL_FORCE_INLINE bool is_finite() const noexcept {
		const uint64x2_t exp_mask = vdupq_n_u64(0x7FF0'0000'0000'0000ull);
		const uint64x2_t nf_lo = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(lo), exp_mask), exp_mask);
		const uint64x2_t nf_hi = vceqq_u64(vandq_u64(vreinterpretq_u64_f64(hi), exp_mask), exp_mask);
		return (vgetq_lane_u64(nf_lo, 0) | vgetq_lane_u64(nf_lo, 1) | vgetq_lane_u64(nf_hi, 0) | vgetq_lane_u64(nf_hi, 1)) == 0ull;
	}
};

/// Column-major 4x4 FP32 ARM64 NEON matrix (`c[0..3]` are columns).
struct alignas(BOIL_SIMD_ALIGN) SimdMat44 {
	SimdVec4 c[4];

	BOIL_FORCE_INLINE SimdMat44() noexcept {
		c[0] = SimdVec4(1.0f, 0.0f, 0.0f, 0.0f);
		c[1] = SimdVec4(0.0f, 1.0f, 0.0f, 0.0f);
		c[2] = SimdVec4(0.0f, 0.0f, 1.0f, 0.0f);
		c[3] = SimdVec4(0.0f, 0.0f, 0.0f, 1.0f);
	}
	BOIL_FORCE_INLINE SimdMat44(const SimdVec4 &c0, const SimdVec4 &c1, const SimdVec4 &c2, const SimdVec4 &c3) noexcept {
		c[0] = c0;
		c[1] = c1;
		c[2] = c2;
		c[3] = c3;
	}

	[[nodiscard]] BOIL_FORCE_INLINE static SimdMat44 identity() noexcept { return SimdMat44(); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdMat44 zero() noexcept {
		return SimdMat44(SimdVec4::zero(), SimdVec4::zero(), SimdVec4::zero(), SimdVec4::zero());
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdMat44 from_columns(
		const SimdVec4 &c0, const SimdVec4 &c1, const SimdVec4 &c2, const SimdVec4 &c3) noexcept {
		return SimdMat44(c0, c1, c2, c3);
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdMat44 translation(const SimdVec3 &t) noexcept {
		SimdMat44 m;
		m.c[3] = t.to_vec4(1.0f);
		return m;
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdMat44 scale(const SimdVec3 &s) noexcept {
		return SimdMat44(
			SimdVec4(s.x(), 0.0f, 0.0f, 0.0f),
			SimdVec4(0.0f, s.y(), 0.0f, 0.0f),
			SimdVec4(0.0f, 0.0f, s.z(), 0.0f),
			SimdVec4(0.0f, 0.0f, 0.0f, 1.0f));
	}
	[[nodiscard]] BOIL_FORCE_INLINE static SimdMat44 scale(float s) noexcept { return scale(SimdVec3::splat(s)); }

	/// Fully NEON-vectorized quaternion-to-matrix conversion (zero scalar lane extractions).
	[[nodiscard]] BOIL_FORCE_INLINE static SimdMat44 from_quat(const SimdQuat &q) noexcept {
		const float32x4_t qv = q.v;
		const float32x4_t q2 = vaddq_f32(qv, qv);

		static constexpr float kS0A[4] = {-1.0f, 1.0f, 1.0f, 0.0f};
		static constexpr float kS0B[4] = {-1.0f, 1.0f, -1.0f, 0.0f};
		static constexpr float kS1A[4] = {1.0f, -1.0f, 1.0f, 0.0f};
		static constexpr float kS1B[4] = {-1.0f, -1.0f, 1.0f, 0.0f};
		static constexpr float kS2A[4] = {1.0f, 1.0f, -1.0f, 0.0f};
		static constexpr float kS2B[4] = {1.0f, -1.0f, -1.0f, 0.0f};

		const float32x4_t e0 = vsetq_lane_f32(1.0f, vdupq_n_f32(0.0f), 0);
		const float32x4_t e1 = vsetq_lane_f32(1.0f, vdupq_n_f32(0.0f), 1);
		const float32x4_t e2 = vsetq_lane_f32(1.0f, vdupq_n_f32(0.0f), 2);
		const float32x4_t e3 = vsetq_lane_f32(1.0f, vdupq_n_f32(0.0f), 3);

		// Col 0: (1 - 2yy - 2zz, 2xy + 2wz, 2xz - 2wy, 0)
		const float32x4_t a0 = vmulq_f32(__builtin_shufflevector(qv, qv, 1, 0, 0, 3), __builtin_shufflevector(q2, q2, 1, 1, 2, 3));
		const float32x4_t b0 = vmulq_f32(__builtin_shufflevector(qv, qv, 2, 3, 3, 3), __builtin_shufflevector(q2, q2, 2, 2, 1, 3));
		const float32x4_t c0 = vfmaq_f32(vfmaq_f32(e0, a0, vld1q_f32(kS0A)), b0, vld1q_f32(kS0B));

		// Col 1: (2xy - 2wz, 1 - 2xx - 2zz, 2yz + 2wx, 0)
		const float32x4_t a1 = vmulq_f32(__builtin_shufflevector(qv, qv, 0, 0, 1, 3), __builtin_shufflevector(q2, q2, 1, 0, 2, 3));
		const float32x4_t b1 = vmulq_f32(__builtin_shufflevector(qv, qv, 3, 2, 3, 3), __builtin_shufflevector(q2, q2, 2, 2, 0, 3));
		const float32x4_t c1 = vfmaq_f32(vfmaq_f32(e1, a1, vld1q_f32(kS1A)), b1, vld1q_f32(kS1B));

		// Col 2: (2xz + 2wy, 2yz - 2wx, 1 - 2xx - 2yy, 0)
		const float32x4_t a2 = vmulq_f32(__builtin_shufflevector(qv, qv, 0, 1, 0, 3), __builtin_shufflevector(q2, q2, 2, 2, 0, 3));
		const float32x4_t b2 = vmulq_f32(__builtin_shufflevector(qv, qv, 3, 3, 1, 3), __builtin_shufflevector(q2, q2, 1, 0, 1, 3));
		const float32x4_t c2 = vfmaq_f32(vfmaq_f32(e2, a2, vld1q_f32(kS2A)), b2, vld1q_f32(kS2B));

		return SimdMat44(SimdVec4(c0), SimdVec4(c1), SimdVec4(c2), SimdVec4(e3));
	}

	[[nodiscard]] BOIL_FORCE_INLINE static SimdMat44 from_rotation_translation(const SimdQuat &q, const SimdVec3 &t) noexcept {
		SimdMat44 m = from_quat(q);
		m.c[3] = t.to_vec4(1.0f);
		return m;
	}

	/// Skew-symmetric cross-product matrix `[v]_x` in NEON such that `[v]_x * u == cross(v, u)`.
	[[nodiscard]] BOIL_FORCE_INLINE static SimdMat44 cross_product_matrix(const SimdVec3 &vec) noexcept {
		const float32x4_t neg = vnegq_f32(vec.v);
		// col 0: (0, z, -y, 0)
		const float32x4_t c0 = vsetq_lane_f32(0.0f, __builtin_shufflevector(vec.v, neg, 0, 2, 5, 0), 0);
		// col 1: (-z, 0, x, 0)
		const float32x4_t c1 = vsetq_lane_f32(0.0f, __builtin_shufflevector(vec.v, neg, 6, 0, 0, 0), 1);
		// col 2: (y, -x, 0, 0)
		const float32x4_t c2 = vsetq_lane_f32(0.0f, __builtin_shufflevector(vec.v, neg, 1, 4, 0, 0), 2);
		return SimdMat44(
			SimdVec4(vsetq_lane_f32(0.0f, c0, 3)),
			SimdVec4(vsetq_lane_f32(0.0f, c1, 3)),
			SimdVec4(vsetq_lane_f32(0.0f, c2, 3)),
			SimdVec4::zero());
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 translation() const noexcept { return SimdVec3(c[3]); }

	[[nodiscard]] BOIL_FORCE_INLINE SimdVec4 operator*(const SimdVec4 &rhs) const noexcept {
		float32x4_t r = vmulq_laneq_f32(c[0].v, rhs.v, 0);
		r = vfmaq_laneq_f32(r, c[1].v, rhs.v, 1);
		r = vfmaq_laneq_f32(r, c[2].v, rhs.v, 2);
		r = vfmaq_laneq_f32(r, c[3].v, rhs.v, 3);
		return SimdVec4(r);
	}

	/// Transforms a 3D point (assumes homogeneous `w = 1`).
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 transform_point(const SimdVec3 &p) const noexcept {
		float32x4_t r = vfmaq_laneq_f32(c[3].v, c[0].v, p.v, 0);
		r = vfmaq_laneq_f32(r, c[1].v, p.v, 1);
		r = vfmaq_laneq_f32(r, c[2].v, p.v, 2);
		return SimdVec3(r);
	}
	/// Transforms a 3D direction (upper-left 3x3 only, `w = 0`).
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 transform_dir(const SimdVec3 &d) const noexcept {
		float32x4_t r = vmulq_laneq_f32(c[0].v, d.v, 0);
		r = vfmaq_laneq_f32(r, c[1].v, d.v, 1);
		r = vfmaq_laneq_f32(r, c[2].v, d.v, 2);
		return SimdVec3(r);
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdVec3 operator*(const SimdVec3 &p) const noexcept { return transform_point(p); }

	[[nodiscard]] BOIL_FORCE_INLINE SimdMat44 operator*(const SimdMat44 &b) const noexcept {
		return SimdMat44(*this * b.c[0], *this * b.c[1], *this * b.c[2], *this * b.c[3]);
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdMat44 transposed() const noexcept {
		SimdMat44 out = *this;
		SimdVec4::transpose4x4(out.c[0], out.c[1], out.c[2], out.c[3]);
		return out;
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdMat44 transposed_3x3() const noexcept {
		SimdVec4 r0 = c[0], r1 = c[1], r2 = c[2], r3 = SimdVec4(0.0f, 0.0f, 0.0f, 1.0f);
		SimdVec4::transpose4x4(r0, r1, r2, r3);
		return SimdMat44(r0, r1, r2, SimdVec4(0.0f, 0.0f, 0.0f, 1.0f));
	}

	/// Fast rigid-body inverse assuming orthonormal upper-left 3x3 rotation and affine last row.
	[[nodiscard]] BOIL_FORCE_INLINE SimdMat44 inversed_rigid() const noexcept {
		SimdMat44 inv = transposed_3x3();
		inv.c[3] = (-inv.transform_dir(SimdVec3(c[3]))).to_vec4(1.0f);
		return inv;
	}

	[[nodiscard]] BOIL_FORCE_INLINE float determinant_3x3() const noexcept {
		return SimdVec3::dot(SimdVec3(c[0]), SimdVec3::cross(SimdVec3(c[1]), SimdVec3(c[2])));
	}

	/// Exact inverse of the upper-left 3x3 submatrix (sets column 3 and row 3 to identity).
	[[nodiscard]] BOIL_FORCE_INLINE SimdMat44 inversed_3x3() const noexcept {
		const SimdVec3 col0(c[0]);
		const SimdVec3 col1(c[1]);
		const SimdVec3 col2(c[2]);
		const SimdVec3 r0 = SimdVec3::cross(col1, col2);
		const SimdVec3 r1 = SimdVec3::cross(col2, col0);
		const SimdVec3 r2 = SimdVec3::cross(col0, col1);
		const float det = SimdVec3::dot(col0, r0);
		if (!std::isfinite(det) || std::abs(det) <= 1.0e-12f) {
			return identity();
		}
		const float inv_det = 1.0f / det;
		SimdVec4 o0 = (r0 * inv_det).to_vec4(0.0f);
		SimdVec4 o1 = (r1 * inv_det).to_vec4(0.0f);
		SimdVec4 o2 = (r2 * inv_det).to_vec4(0.0f);
		SimdVec4 o3(0.0f, 0.0f, 0.0f, 1.0f);
		SimdVec4::transpose4x4(o0, o1, o2, o3);
		return SimdMat44(o0, o1, o2, o3);
	}

	/// Full 4x4 cofactor/Laplace inverse vectorized in NEON (handles general invertible 4x4 matrices).
	[[nodiscard]] BOIL_FORCE_INLINE SimdMat44 inversed_4x4() const noexcept {
		const float32x4_t c0 = c[0].v;
		const float32x4_t c1 = c[1].v;
		const float32x4_t c2 = c[2].v;
		const float32x4_t c3 = c[3].v;

		// 2x2 sub-determinants of (c0, c1) and (c2, c3)
		const float s0 = vgetq_lane_f32(c0, 0) * vgetq_lane_f32(c1, 1) - vgetq_lane_f32(c1, 0) * vgetq_lane_f32(c0, 1);
		const float s1 = vgetq_lane_f32(c0, 0) * vgetq_lane_f32(c1, 2) - vgetq_lane_f32(c1, 0) * vgetq_lane_f32(c0, 2);
		const float s2 = vgetq_lane_f32(c0, 0) * vgetq_lane_f32(c1, 3) - vgetq_lane_f32(c1, 0) * vgetq_lane_f32(c0, 3);
		const float s3 = vgetq_lane_f32(c0, 1) * vgetq_lane_f32(c1, 2) - vgetq_lane_f32(c1, 1) * vgetq_lane_f32(c0, 2);
		const float s4 = vgetq_lane_f32(c0, 1) * vgetq_lane_f32(c1, 3) - vgetq_lane_f32(c1, 1) * vgetq_lane_f32(c0, 3);
		const float s5 = vgetq_lane_f32(c0, 2) * vgetq_lane_f32(c1, 3) - vgetq_lane_f32(c1, 2) * vgetq_lane_f32(c0, 3);

		const float t5 = vgetq_lane_f32(c2, 2) * vgetq_lane_f32(c3, 3) - vgetq_lane_f32(c3, 2) * vgetq_lane_f32(c2, 3);
		const float t4 = vgetq_lane_f32(c2, 1) * vgetq_lane_f32(c3, 3) - vgetq_lane_f32(c3, 1) * vgetq_lane_f32(c2, 3);
		const float t3 = vgetq_lane_f32(c2, 1) * vgetq_lane_f32(c3, 2) - vgetq_lane_f32(c3, 1) * vgetq_lane_f32(c2, 2);
		const float t2 = vgetq_lane_f32(c2, 0) * vgetq_lane_f32(c3, 3) - vgetq_lane_f32(c3, 0) * vgetq_lane_f32(c2, 3);
		const float t1 = vgetq_lane_f32(c2, 0) * vgetq_lane_f32(c3, 2) - vgetq_lane_f32(c3, 0) * vgetq_lane_f32(c2, 2);
		const float t0 = vgetq_lane_f32(c2, 0) * vgetq_lane_f32(c3, 1) - vgetq_lane_f32(c3, 0) * vgetq_lane_f32(c2, 1);

		const float det = s0 * t5 - s1 * t4 + s2 * t3 + s3 * t2 - s4 * t1 + s5 * t0;
		if (!std::isfinite(det) || std::abs(det) <= 1.0e-12f) {
			return identity();
		}
		const float inv_det = 1.0f / det;

		// Transpose so r[row] = (c0[row], c1[row], c2[row], c3[row]), then shuffle to (c1, c0, c3, c2).
		SimdVec4 r0(c0), r1(c1), r2(c2), r3(c3);
		SimdVec4::transpose4x4(r0, r1, r2, r3);
		const float32x4_t rx = __builtin_shufflevector(r0.v, r0.v, 1, 0, 3, 2);
		const float32x4_t ry = __builtin_shufflevector(r1.v, r1.v, 1, 0, 3, 2);
		const float32x4_t rz = __builtin_shufflevector(r2.v, r2.v, 1, 0, 3, 2);
		const float32x4_t rw = __builtin_shufflevector(r3.v, r3.v, 1, 0, 3, 2);

		const float a_t5_s5[4] = {t5, t5, s5, s5};
		const float a_t4_s4[4] = {t4, t4, s4, s4};
		const float a_t3_s3[4] = {t3, t3, s3, s3};
		const float a_t2_s2[4] = {t2, t2, s2, s2};
		const float a_t1_s1[4] = {t1, t1, s1, s1};
		const float a_t0_s0[4] = {t0, t0, s0, s0};
		static constexpr float kSignEven[4] = {1.0f, -1.0f, 1.0f, -1.0f};

		const float32x4_t p_t5_s5 = vld1q_f32(a_t5_s5);
		const float32x4_t p_t4_s4 = vld1q_f32(a_t4_s4);
		const float32x4_t p_t3_s3 = vld1q_f32(a_t3_s3);
		const float32x4_t p_t2_s2 = vld1q_f32(a_t2_s2);
		const float32x4_t p_t1_s1 = vld1q_f32(a_t1_s1);
		const float32x4_t p_t0_s0 = vld1q_f32(a_t0_s0);

		const float32x4_t sign_even = vmulq_n_f32(vld1q_f32(kSignEven), inv_det);
		const float32x4_t sign_odd = vnegq_f32(sign_even);

		const float32x4_t o0 = vmulq_f32(vfmaq_f32(vfmsq_f32(vmulq_f32(ry, p_t5_s5), rz, p_t4_s4), rw, p_t3_s3), sign_even);
		const float32x4_t o1 = vmulq_f32(vfmaq_f32(vfmsq_f32(vmulq_f32(rx, p_t5_s5), rz, p_t2_s2), rw, p_t1_s1), sign_odd);
		const float32x4_t o2 = vmulq_f32(vfmaq_f32(vfmsq_f32(vmulq_f32(rx, p_t4_s4), ry, p_t2_s2), rw, p_t0_s0), sign_even);
		const float32x4_t o3 = vmulq_f32(vfmaq_f32(vfmsq_f32(vmulq_f32(rx, p_t3_s3), ry, p_t1_s1), rz, p_t0_s0), sign_odd);

		return SimdMat44(SimdVec4(o0), SimdVec4(o1), SimdVec4(o2), SimdVec4(o3));
	}
};

/// Big-world / cosmic 3D affine transform in full FP64 (`c[0..2]` basis columns + `t` translation).
/// Occupies exactly 128 bytes (one Apple Silicon cache line).
struct alignas(BOIL_SIMD_ALIGN) SimdDMat44 {
	SimdDVec3 c[3];
	SimdDVec3 t;

	BOIL_FORCE_INLINE SimdDMat44() noexcept {
		c[0] = SimdDVec3::unit_x();
		c[1] = SimdDVec3::unit_y();
		c[2] = SimdDVec3::unit_z();
		t = SimdDVec3::zero();
	}
	BOIL_FORCE_INLINE SimdDMat44(
		const SimdDVec3 &c0, const SimdDVec3 &c1, const SimdDVec3 &c2, const SimdDVec3 &in_t) noexcept {
		c[0] = c0;
		c[1] = c1;
		c[2] = c2;
		t = in_t;
	}

	[[nodiscard]] BOIL_FORCE_INLINE static SimdDMat44 identity() noexcept { return SimdDMat44(); }
	[[nodiscard]] BOIL_FORCE_INLINE static SimdDMat44 translation(const SimdDVec3 &in_t) noexcept {
		return SimdDMat44(SimdDVec3::unit_x(), SimdDVec3::unit_y(), SimdDVec3::unit_z(), in_t);
	}

	[[nodiscard]] BOIL_FORCE_INLINE static SimdDMat44 from_rotation_translation(const DQuat &q, const SimdDVec3 &in_t) noexcept {
		const double x = q.x(), y = q.y(), z = q.z(), w = q.w();
		const double x2 = x + x, y2 = y + y, z2 = z + z;
		const double xx = x * x2, xy = x * y2, xz = x * z2;
		const double yy = y * y2, yz = y * z2, zz = z * z2;
		const double wx = w * x2, wy = w * y2, wz = w * z2;
		return SimdDMat44(
			SimdDVec3(1.0 - yy - zz, xy + wz, xz - wy),
			SimdDVec3(xy - wz, 1.0 - xx - zz, yz + wx),
			SimdDVec3(xz + wy, yz - wx, 1.0 - xx - yy),
			in_t);
	}

	[[nodiscard]] BOIL_FORCE_INLINE static SimdDMat44 from_mat44_f32(const SimdMat44 &m) noexcept {
		return SimdDMat44(
			SimdDVec3::from_vec3f(SimdVec3(m.c[0])),
			SimdDVec3::from_vec3f(SimdVec3(m.c[1])),
			SimdDVec3::from_vec3f(SimdVec3(m.c[2])),
			SimdDVec3::from_vec3f(SimdVec3(m.c[3])));
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdMat44 to_mat44_f32() const noexcept {
		return SimdMat44(
			c[0].to_vec3f().to_vec4(0.0f),
			c[1].to_vec3f().to_vec4(0.0f),
			c[2].to_vec3f().to_vec4(0.0f),
			t.to_vec3f().to_vec4(1.0f));
	}

	/// Floating-origin conversion: shifts translation relative to `origin` before downcasting to FP32.
	[[nodiscard]] BOIL_FORCE_INLINE SimdMat44 to_relative(const SimdDVec3 &origin) const noexcept {
		return SimdMat44(
			c[0].to_vec3f().to_vec4(0.0f),
			c[1].to_vec3f().to_vec4(0.0f),
			c[2].to_vec3f().to_vec4(0.0f),
			(t - origin).to_vec3f().to_vec4(1.0f));
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 transform_dir(const SimdDVec3 &d) const noexcept {
		SimdDVec3 r = c[0] * d.x();
		r = SimdDVec3::fma(c[1], SimdDVec3::splat(d.y()), r);
		r = SimdDVec3::fma(c[2], SimdDVec3::splat(d.z()), r);
		return r;
	}
	[[nodiscard]] BOIL_FORCE_INLINE SimdDVec3 transform_point(const SimdDVec3 &p) const noexcept {
		SimdDVec3 r = SimdDVec3::fma(c[0], SimdDVec3::splat(p.x()), t);
		r = SimdDVec3::fma(c[1], SimdDVec3::splat(p.y()), r);
		r = SimdDVec3::fma(c[2], SimdDVec3::splat(p.z()), r);
		return r;
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdDMat44 operator*(const SimdDMat44 &b) const noexcept {
		return SimdDMat44(transform_dir(b.c[0]), transform_dir(b.c[1]), transform_dir(b.c[2]), transform_point(b.t));
	}

	[[nodiscard]] BOIL_FORCE_INLINE SimdDMat44 inversed_rigid() const noexcept {
		const SimdDVec3 ic0(c[0].x(), c[1].x(), c[2].x());
		const SimdDVec3 ic1(c[0].y(), c[1].y(), c[2].y());
		const SimdDVec3 ic2(c[0].z(), c[1].z(), c[2].z());
		const SimdDMat44 r_inv(ic0, ic1, ic2, SimdDVec3::zero());
		return SimdDMat44(ic0, ic1, ic2, -r_inv.transform_dir(t));
	}
};

} // namespace boil::math

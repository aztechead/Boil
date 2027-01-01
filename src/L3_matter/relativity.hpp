// Boil Physics Engine — Layer 3 Special Relativity Math Primitives
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>
#include <boil/units.hpp>

#include "L1_substrate/math_simd.hpp"

#include <algorithm>
#include <cmath>

namespace boil::matter::relativity {

inline constexpr double kSpeedOfLight = units::kSpeedOfLight;
inline constexpr double kMaxBetaSq = 1.0 - 1.0e-14;

/// Clamps (v/c)^2 to [0.0, 1.0 - 1e-14] so Lorentz gamma remains finite up to ~0.999999999999995c.
[[nodiscard]] inline double clamp_beta_sq(double beta_sq) noexcept {
	if (std::isnan(beta_sq) || beta_sq <= 0.0) {
		return 0.0;
	}
	return std::clamp(beta_sq, 0.0, kMaxBetaSq);
}

/// Computes Lorentz factor gamma = 1 / sqrt(1 - |v|^2 / c^2) with clamped beta^2.
[[nodiscard]] inline double lorentz_gamma(
	const math::SimdDVec3 &vel,
	double c = kSpeedOfLight) noexcept {
	if (!vel.is_finite() || !std::isfinite(c) || c <= 0.0) {
		return 1.0;
	}
	const math::SimdDVec3 beta = vel / c;
	const double beta_sq = clamp_beta_sq(beta.length_sq());
	return 1.0 / std::sqrt(1.0 - beta_sq);
}

/// Converts coordinate velocity v to proper relativistic momentum p = gamma * m * v.
[[nodiscard]] inline math::SimdDVec3 velocity_to_proper_momentum(
	const math::SimdDVec3 &vel,
	double mass,
	double c = kSpeedOfLight) noexcept {
	if (!vel.is_finite() || !std::isfinite(mass) || mass <= 0.0 || !std::isfinite(c) || c <= 0.0) {
		return math::SimdDVec3::zero();
	}
	return vel * (lorentz_gamma(vel, c) * mass);
}

/// Converts proper relativistic momentum p to coordinate velocity v = p / sqrt(m^2 + |p|^2 / c^2).
/// Guarantees |v| < c for any finite momentum p (with overflow-safe rescaling for extreme |p|).
[[nodiscard]] inline math::SimdDVec3 proper_momentum_to_velocity(
	const math::SimdDVec3 &p,
	double mass,
	double c = kSpeedOfLight) noexcept {
	if (!p.is_finite() || !std::isfinite(mass) || mass <= 0.0 || !std::isfinite(c) || c <= 0.0) {
		return math::SimdDVec3::zero();
	}
	if (p.x() == 0.0 && p.y() == 0.0 && p.z() == 0.0) {
		return math::SimdDVec3::zero();
	}
	const math::SimdDVec3 p_over_c = p / c;
	const double p_over_c_sq = p_over_c.length_sq();
	const double m_sq = mass * mass;
	math::SimdDVec3 v = math::SimdDVec3::zero();
	if (!std::isfinite(p_over_c_sq) || !std::isfinite(m_sq)) {
		const math::SimdDVec3 ap = p.abs();
		const double max_p = std::max(ap.x(), std::max(ap.y(), ap.z()));
		const math::SimdDVec3 ps = p / max_p;
		const double mc_scaled = (mass / max_p) * c;
		const double denom_s = std::sqrt(mc_scaled * mc_scaled + ps.length_sq());
		if (!std::isfinite(denom_s) || denom_s <= 0.0) {
			return math::SimdDVec3::zero();
		}
		v = ps * (c / denom_s);
	} else {
		const double denom = std::sqrt(m_sq + p_over_c_sq);
		if (!std::isfinite(denom) || denom <= 0.0) {
			return math::SimdDVec3::zero();
		}
		v = p / denom;
	}
	// Guard IEEE-754 rounding at extreme |p| >> m*c so |v| remains strictly < c and gamma stays finite.
	const double c_lim = c * std::sqrt(kMaxBetaSq);
	const double v_sq = v.length_sq();
	if (!std::isfinite(v_sq) || v_sq >= c_lim * c_lim) {
		const double v_len = std::sqrt(v_sq);
		v = (std::isfinite(v_len) && v_len > 0.0) ? (v * (c_lim / v_len)) : math::SimdDVec3::zero();
	}
	return v;
}

/// Computes Lorentz factor from proper momentum: gamma = sqrt(1 + |p|^2 / (m * c)^2).
[[nodiscard]] inline double proper_momentum_gamma(
	const math::SimdDVec3 &p,
	double mass,
	double c = kSpeedOfLight) noexcept {
	if (!p.is_finite() || !std::isfinite(mass) || mass <= 0.0 || !std::isfinite(c) || c <= 0.0) {
		return 1.0;
	}
	const math::SimdDVec3 u = (p / c) / mass;
	const double u_sq = u.length_sq();
	if (!std::isfinite(u_sq)) {
		return std::hypot(u.x(), u.y(), u.z());
	}
	return std::sqrt(1.0 + u_sq);
}

/// Cancellation-free relativistic kinetic energy: K = |p|^2 / (m * (gamma + 1)).
/// Matches 0.5 * m * |v|^2 to full precision at low speed and (gamma - 1) * m * c^2 at ultra-relativistic speed.
[[nodiscard]] inline double relativistic_kinetic_energy(
	const math::SimdDVec3 &p,
	double mass,
	double c = kSpeedOfLight) noexcept {
	if (!p.is_finite() || !std::isfinite(mass) || mass <= 0.0 || !std::isfinite(c) || c <= 0.0) {
		return 0.0;
	}
	const double gamma = proper_momentum_gamma(p, mass, c);
	const double p_sq = p.length_sq();
	const double denom = mass * (gamma + 1.0);
	if (std::isfinite(p_sq) && std::isfinite(denom) && denom > 0.0) {
		return p_sq / denom;
	}
	const double p_over_m_sq = (p / mass).length_sq();
	if (std::isfinite(p_over_m_sq) && std::isfinite(gamma)) {
		return (p_over_m_sq / (gamma + 1.0)) * mass;
	}
	return (gamma - 1.0) * mass * c * c;
}

/// Applies impulse J in proper-momentum space: converts v -> p, adds J, converts p -> v.
[[nodiscard]] inline math::SimdDVec3 apply_relativistic_impulse(
	const math::SimdDVec3 &vel,
	const math::SimdDVec3 &impulse,
	double mass,
	double c = kSpeedOfLight) noexcept {
	if (!vel.is_finite() || !impulse.is_finite() || !std::isfinite(mass) || mass <= 0.0 || !std::isfinite(c) || c <= 0.0) {
		return vel.is_finite() ? vel : math::SimdDVec3::zero();
	}
	const math::SimdDVec3 p = velocity_to_proper_momentum(vel, mass, c) + impulse;
	return proper_momentum_to_velocity(p, mass, c);
}

/// Exact 3D Einstein relativistic velocity addition (u (+) v).
/// Uses the cancellation-free form: (1 / (1 + u.v/c^2)) * (u + v/gamma_u + (1/(1 + 1/gamma_u)) * (u.v/c^2) * u).
[[nodiscard]] inline math::SimdDVec3 velocity_add(
	const math::SimdDVec3 &u,
	const math::SimdDVec3 &v,
	double c = kSpeedOfLight) noexcept {
	if (!u.is_finite() || !v.is_finite() || !std::isfinite(c) || c <= 0.0) {
		return math::SimdDVec3::zero();
	}
	auto clamp_beta_vec = [](math::SimdDVec3 beta) noexcept -> math::SimdDVec3 {
		const double b_sq = beta.length_sq();
		if (b_sq <= kMaxBetaSq) {
			return beta;
		}
		if (!std::isfinite(b_sq)) {
			const math::SimdDVec3 ab = beta.abs();
			const double max_c = std::max(ab.x(), std::max(ab.y(), ab.z()));
			const math::SimdDVec3 scaled = beta / max_c;
			return scaled * std::sqrt(kMaxBetaSq / scaled.length_sq());
		}
		return beta * std::sqrt(kMaxBetaSq / b_sq);
	};

	const math::SimdDVec3 u_beta = clamp_beta_vec(u / c);
	const math::SimdDVec3 v_beta = clamp_beta_vec(v / c);
	const double u_beta_sq = clamp_beta_sq(u_beta.length_sq());
	const double inv_gamma_u = std::sqrt(1.0 - u_beta_sq);
	const double u_dot_v = math::SimdDVec3::dot(u_beta, v_beta);
	const double parallel_factor = u_dot_v / (1.0 + inv_gamma_u);
	const double denom = 1.0 + u_dot_v;
	if (!std::isfinite(denom) || denom <= 0.0) {
		return math::SimdDVec3::zero();
	}
	const math::SimdDVec3 sum_beta =
		(u_beta * (1.0 + parallel_factor) + v_beta * inv_gamma_u) / denom;
	return clamp_beta_vec(sum_beta) * c;
}

} // namespace boil::matter::relativity

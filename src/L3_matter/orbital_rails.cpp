// Boil Physics Engine — Layer 3 Analytic FP64 Universal-Variable Kepler & Orbital Rails
// SPDX-License-Identifier: MIT

#include "L3_matter/orbital_rails.hpp"

#include <boil/units.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace boil::matter {

namespace {

inline constexpr double kMaxNegZ = -4.0e5; // sqrt(-z) <= 632.5 so cosh/sinh stay finite in FP64.
inline constexpr double kPhiInv = 0.6180339887498948482;

struct KeplerEval { double f = 0.0, fp = 0.0, c = 0.0, s = 0.0, z = 0.0; };

[[nodiscard]] BOIL_FORCE_INLINE KeplerEval eval_kepler(
	double chi, double r0, double vr0, double alpha, double sqrt_mu_dt) noexcept {
	const double chi2 = chi * chi, z = std::max(alpha * chi2, kMaxNegZ);
	const double c = stumpff_c(z), s = stumpff_s(z), k = 1.0 - alpha * r0;
	return KeplerEval{
		vr0 * chi2 * c + k * chi * chi2 * s + r0 * chi - sqrt_mu_dt,
		vr0 * chi * (1.0 - z * s) + k * chi2 * c + r0, c, s, z};
}

[[nodiscard]] uint32_t sample_count(math::SimdDVec3 r0, math::SimdDVec3 v0, double mu, double dt_max) noexcept {
	const auto el = compute_orbital_elements(r0, v0, mu);
	if (el.ok() && std::isfinite(el.value().period_s) && el.value().period_s > 0.0) {
		const double n = std::ceil(32.0 * (dt_max / el.value().period_s));
		if (n > 64.0) return static_cast<uint32_t>(std::min(n, 4096.0));
	}
	return 64u;
}

template <typename EvalFn>
[[nodiscard]] ClosestApproachResult find_closest(uint32_t steps, double dt_max, EvalFn &&eval_fn) noexcept {
	ClosestApproachResult out{};
	auto d2_at = [&](double t) noexcept -> double {
		math::SimdDVec3 r, v;
		return eval_fn(t, r, v) ? r.length_sq() : std::numeric_limits<double>::infinity();
	};
	uint32_t best_i = 0u;
	double best_d2 = d2_at(0.0);
	for (uint32_t i = 1u; i <= steps; ++i) {
		const double d2 = d2_at(dt_max * (static_cast<double>(i) / static_cast<double>(steps)));
		if (d2 < best_d2) { best_d2 = d2; best_i = i; }
	}
	double t_best = (steps > 0u) ? dt_max * (static_cast<double>(best_i) / static_cast<double>(steps)) : 0.0;
	if (steps > 0u) {
		double a = (best_i > 0u) ? dt_max * (static_cast<double>(best_i - 1u) / static_cast<double>(steps)) : 0.0;
		double b = (best_i < steps) ? dt_max * (static_cast<double>(best_i + 1u) / static_cast<double>(steps)) : dt_max;
		double c = b - kPhiInv * (b - a), d = a + kPhiInv * (b - a), fc = d2_at(c), fd = d2_at(d);
		for (int it = 0; it < 64 && (b - a) > 1.0e-11 * std::max(1.0, std::abs(b)); ++it) {
			if (fc < fd) { b = d; d = c; fd = fc; c = b - kPhiInv * (b - a); fc = d2_at(c); }
			else { a = c; c = d; fc = fd; d = a + kPhiInv * (b - a); fd = d2_at(d); }
		}
		t_best = 0.5 * (a + b);
	}
	if (eval_fn(t_best, out.r, out.v)) { out.valid = true; out.time_s = t_best; out.distance_m = out.r.length(); }
	return out;
}

} // namespace

double stumpff_c(double z) noexcept {
	if (z > 1.0e-3) { const double sz = std::sqrt(z); return (1.0 - std::cos(sz)) / z; }
	if (z < -1.0e-3) { const double sz = std::sqrt(-std::max(z, kMaxNegZ)); return (std::cosh(sz) - 1.0) / (-z); }
	return 0.5 + z * (-1.0 / 24.0 + z * (1.0 / 720.0 + z * (-1.0 / 40320.0 + z * (1.0 / 3628800.0 - z / 479001600.0))));
}

double stumpff_s(double z) noexcept {
	if (z > 1.0e-3) { const double sz = std::sqrt(z); return (sz - std::sin(sz)) / (sz * z); }
	if (z < -1.0e-3) { const double sz = std::sqrt(-std::max(z, kMaxNegZ)); return (std::sinh(sz) - sz) / (sz * (-z)); }
	return (1.0 / 6.0) + z * (-1.0 / 120.0 + z * (1.0 / 5040.0 + z * (-1.0 / 362880.0 + z * (1.0 / 39916800.0 - z / 6227020800.0))));
}

Result<void> propagate_kepler_universal(
	math::SimdDVec3 r0, math::SimdDVec3 v0, double mu, double dt,
	math::SimdDVec3 &out_r, math::SimdDVec3 &out_v) noexcept {
	if (!r0.is_finite() || !v0.is_finite() || !std::isfinite(mu) || mu <= 0.0 || !std::isfinite(dt)) return ErrorCode::InvalidArgument;
	const double r0_mag = r0.length();
	if (!std::isfinite(r0_mag) || r0_mag <= 1.0e-12) return ErrorCode::DegenerateGeometry;
	if (dt == 0.0) { out_r = r0; out_v = v0; return Result<void>::success(); }

	const double sqrt_mu = std::sqrt(mu), rdotv = math::SimdDVec3::dot(r0, v0), vr0 = rdotv / sqrt_mu;
	const double alpha = 2.0 / r0_mag - v0.length_sq() / mu;
	const double alpha_r0 = alpha * r0_mag;
	double dt_rem = dt, chi = 0.0;
	if (alpha_r0 > 1.0e-12) {
		const double period = units::kTwoPi / (sqrt_mu * alpha * std::sqrt(alpha));
		if (std::isfinite(period) && period > 0.0) dt_rem = std::remainder(dt, period);
		if (dt_rem == 0.0) { out_r = r0; out_v = v0; return Result<void>::success(); }
		chi = sqrt_mu * alpha * dt_rem;
	} else if (alpha_r0 < -1.0e-12) {
		const double a = 1.0 / alpha, sgn = (dt_rem >= 0.0) ? 1.0 : -1.0;
		const double den = rdotv + sgn * std::sqrt(-mu * a) * (1.0 - r0_mag * alpha);
		const double ratio = (std::abs(den) > 1.0e-30) ? ((-2.0 * mu * alpha * dt_rem) / den) : 0.0;
		chi = (std::isfinite(ratio) && ratio > 0.0) ? (sgn * std::sqrt(-a) * std::log(ratio)) : (sgn * std::sqrt(-a));
		if (!std::isfinite(chi) || chi * dt_rem < 0.0) chi = sgn * std::sqrt(-a);
	} else {
		const double lin = sqrt_mu * dt_rem / r0_mag;
		chi = (std::abs(lin) < r0_mag) ? lin : std::cbrt(6.0 * sqrt_mu * dt_rem);
	}

	const double sqrt_mu_dt = sqrt_mu * dt_rem, chi_cap = (alpha_r0 < -1.0e-12) ? std::sqrt(kMaxNegZ / alpha) : std::numeric_limits<double>::infinity();
	double step = std::max(std::abs(chi), std::abs(sqrt_mu_dt) / r0_mag);
	if (!std::isfinite(step) || step <= 0.0) step = std::sqrt(r0_mag);
	step = std::min(step, 0.5 * chi_cap);
	double lo = (dt_rem > 0.0) ? 0.0 : -step, hi = (dt_rem > 0.0) ? step : 0.0;
	if (dt_rem > 0.0) {
		for (int i = 0; i < 64 && eval_kepler(hi, r0_mag, vr0, alpha, sqrt_mu_dt).f < 0.0; ++i) {
			hi = std::min(hi * 2.0, chi_cap);
			if (hi == chi_cap) break;
		}
	} else {
		for (int i = 0; i < 64 && eval_kepler(lo, r0_mag, vr0, alpha, sqrt_mu_dt).f > 0.0; ++i) {
			lo = std::max(lo * 2.0, -chi_cap);
			if (lo == -chi_cap) break;
		}
	}
	if (!std::isfinite(chi) || chi <= lo || chi >= hi) chi = 0.5 * (lo + hi);

	KeplerEval ev{};
	const double tol_f = 1.0e-13 * std::max(1.0, std::abs(sqrt_mu_dt));
	for (int iter = 0; iter < 64; ++iter) {
		ev = eval_kepler(chi, r0_mag, vr0, alpha, sqrt_mu_dt);
		if (!std::isfinite(ev.f)) { chi = 0.5 * (lo + hi); continue; }
		if (ev.f < 0.0) lo = chi; else if (ev.f > 0.0) hi = chi; else break;
		const double tol_x = 1.0e-13 * std::max(1.0, std::abs(chi));
		if (std::abs(ev.f) <= tol_f && (hi - lo) <= 1.0e-9 * std::max(1.0, std::abs(chi))) break;
		double next = (std::isfinite(ev.fp) && ev.fp > 0.0) ? (chi - ev.f / ev.fp) : (0.5 * (lo + hi));
		if (!std::isfinite(next) || next <= lo || next >= hi) next = 0.5 * (lo + hi);
		const double dchi = std::abs(next - chi);
		chi = next;
		if (dchi <= tol_x && std::abs(ev.f) <= tol_f) { ev = eval_kepler(chi, r0_mag, vr0, alpha, sqrt_mu_dt); break; }
	}
	const double chi2 = chi * chi;
	const math::SimdDVec3 rn = r0 * (1.0 - (chi2 / r0_mag) * ev.c) + v0 * (dt_rem - (chi * chi2 / sqrt_mu) * ev.s);
	const double rm = rn.length();
	if (!rn.is_finite() || !std::isfinite(rm) || rm <= 1.0e-12) return ErrorCode::DegenerateGeometry;
	const math::SimdDVec3 vn = r0 * ((sqrt_mu / (rm * r0_mag)) * (ev.z * ev.s - 1.0) * chi) + v0 * (1.0 - (chi2 / rm) * ev.c);
	if (!vn.is_finite()) return ErrorCode::DegenerateGeometry;
	out_r = rn; out_v = vn;
	return Result<void>::success();
}

Result<OrbitalElements> compute_orbital_elements(math::SimdDVec3 r, math::SimdDVec3 v, double mu) noexcept {
	if (!r.is_finite() || !v.is_finite() || !std::isfinite(mu) || mu <= 0.0) return ErrorCode::InvalidArgument;
	const double rm = r.length();
	if (!std::isfinite(rm) || rm <= 1.0e-12) return ErrorCode::DegenerateGeometry;
	const double v2 = v.length_sq(), eps = 0.5 * v2 - mu / rm;
	const math::SimdDVec3 h = math::SimdDVec3::cross(r, v);
	const double hm = h.length(), e = ((r * (v2 - mu / rm) - v * math::SimdDVec3::dot(r, v)) / mu).length();
	const double inf = std::numeric_limits<double>::infinity();
	OrbitalElements el{inf, e, hm > 0.0 ? std::acos(std::clamp(h.z() / hm, -1.0, 1.0)) : 0.0,
		hm > 0.0 ? ((hm * hm / mu) / (1.0 + e)) : 0.0, inf, inf, eps, h, hm};
	if (std::abs(eps) > 1.0e-12 * (mu / rm)) {
		el.semi_major_axis = -mu / (2.0 * eps);
		if (eps < 0.0 && e < 1.0) {
			el.apoapsis = el.semi_major_axis * (1.0 + e);
			el.period_s = units::kTwoPi * std::sqrt((el.semi_major_axis * el.semi_major_axis * el.semi_major_axis) / mu);
		}
	}
	return el;
}

SoiCrossingResult detect_soi_crossing(
	math::SimdDVec3 r0, math::SimdDVec3 v0, double mu, double soi_radius, double dt_max) noexcept {
	SoiCrossingResult out{};
	if (!r0.is_finite() || !v0.is_finite() || !std::isfinite(mu) || mu <= 0.0 ||
	    !std::isfinite(soi_radius) || soi_radius <= 0.0 || !std::isfinite(dt_max) || dt_max <= 0.0) return out;
	const uint32_t steps = sample_count(r0, v0, mu, dt_max);
	double t_prev = 0.0, g_prev = r0.length() - soi_radius;
	for (uint32_t i = 1u; i <= steps; ++i) {
		const double t = dt_max * (static_cast<double>(i) / static_cast<double>(steps));
		math::SimdDVec3 r, v;
		if (!propagate_kepler_universal(r0, v0, mu, t, r, v).ok()) return out;
		const double g = r.length() - soi_radius;
		if ((g_prev < 0.0 && g >= 0.0) || (g_prev > 0.0 && g <= 0.0)) {
			double lo = t_prev, hi = t;
			const bool exiting = (g_prev < 0.0);
			for (int it = 0; it < 60 && (hi - lo) > 1.0e-11 * std::max(1.0, dt_max); ++it) {
				const double mid = 0.5 * (lo + hi);
				math::SimdDVec3 rm, vm;
				if (!propagate_kepler_universal(r0, v0, mu, mid, rm, vm).ok()) break;
				if (((rm.length() - soi_radius) < 0.0) == exiting) lo = mid; else hi = mid;
			}
			const double t_hit = 0.5 * (lo + hi);
			if (propagate_kepler_universal(r0, v0, mu, t_hit, out.r, out.v).ok()) {
				out.found = true; out.exiting = exiting; out.time_s = t_hit;
			}
			return out;
		}
		t_prev = t; g_prev = g;
	}
	return out;
}

ClosestApproachResult closest_approach_kepler(
	math::SimdDVec3 r0, math::SimdDVec3 v0, double mu, double dt_max) noexcept {
	if (!r0.is_finite() || !v0.is_finite() || !std::isfinite(mu) || mu <= 0.0 || !std::isfinite(dt_max) || dt_max < 0.0) return {};
	return find_closest(dt_max > 0.0 ? sample_count(r0, v0, mu, dt_max) : 0u, dt_max,
		[&](double t, math::SimdDVec3 &r, math::SimdDVec3 &v) noexcept { return propagate_kepler_universal(r0, v0, mu, t, r, v).ok(); });
}

ClosestApproachResult closest_approach_kepler(
	math::SimdDVec3 r0_a, math::SimdDVec3 v0_a, math::SimdDVec3 r0_b, math::SimdDVec3 v0_b,
	double mu, double dt_max) noexcept {
	if (!r0_a.is_finite() || !v0_a.is_finite() || !r0_b.is_finite() || !v0_b.is_finite() ||
	    !std::isfinite(mu) || mu <= 0.0 || !std::isfinite(dt_max) || dt_max < 0.0) return {};
	const uint32_t steps = dt_max > 0.0 ? std::max(sample_count(r0_a, v0_a, mu, dt_max), sample_count(r0_b, v0_b, mu, dt_max)) : 0u;
	return find_closest(steps, dt_max, [&](double t, math::SimdDVec3 &rr, math::SimdDVec3 &rv) noexcept {
		math::SimdDVec3 ra, va, rb, vb;
		if (!propagate_kepler_universal(r0_a, v0_a, mu, t, ra, va).ok() || !propagate_kepler_universal(r0_b, v0_b, mu, t, rb, vb).ok()) return false;
		rr = ra - rb; rv = va - vb;
		return true;
	});
}

FrozenCoastState freeze_body_to_rails(
	SpacePos body_pos, math::SimdDVec3 body_vel, math::DQuat body_rot, math::SimdDVec3 body_omega,
	SpacePos primary_pos, math::SimdDVec3 primary_vel) noexcept {
	return FrozenCoastState{body_pos - primary_pos, body_vel - primary_vel, body_rot.normalized_or_identity(), body_omega};
}

Result<void> thaw_rails_to_body(
	const FrozenCoastState &st, double dt, double mu,
	SpacePos primary_pos_end, math::SimdDVec3 primary_vel_end,
	SpacePos &out_body_pos, math::SimdDVec3 &out_body_vel,
	math::DQuat &out_body_rot, math::SimdDVec3 &out_body_omega) noexcept {
	if (!primary_pos_end.is_finite() || !primary_vel_end.is_finite() || !st.rotation.is_finite() || !st.omega.is_finite()) return ErrorCode::InvalidArgument;
	math::SimdDVec3 r_end, v_end;
	if (const auto res = propagate_kepler_universal(st.rel_pos, st.rel_vel, mu, dt, r_end, v_end); !res.ok()) return res.error();
	out_body_pos = primary_pos_end.translated(r_end);
	out_body_vel = primary_vel_end + v_end;
	const double wm = st.omega.length();
	const math::SimdDVec3 axis = (wm > 0.0) ? (st.omega / wm) : math::SimdDVec3::unit_y();
	out_body_rot = (wm > 0.0 && dt != 0.0 && axis.is_finite())
		? (math::DQuat::from_axis_angle(axis, std::remainder(wm * dt, 2.0 * units::kTwoPi)) * st.rotation.normalized_or_identity()).normalized()
		: st.rotation.normalized_or_identity();
	out_body_omega = st.omega;
	return Result<void>::success();
}

} // namespace boil::matter

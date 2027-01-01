// Boil Physics Engine — Layer 5D Compressible Gas Dynamics, Rarefied Aero & Wake Shielding
// SPDX-License-Identifier: MIT

#include "L5_domains/fluid/compressible_aero.hpp"

#include "L4_spatial/query_engine.hpp"

#include <boil/units.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace boil::fluid {

namespace {

constexpr double kAvogadro = 6.02214076e23; // 1 / mol
constexpr double kSqrt2 = 1.4142135623730950488;
constexpr uint32_t kMaxRayCandidates = 64u;

[[nodiscard]] inline double safe_gamma(double g) noexcept {
	return (std::isfinite(g) && g > 1.01) ? g : 1.4;
}

[[nodiscard]] inline double smoothstep01(double a, double b, double x) noexcept {
	if (b <= a) return (x >= b) ? 1.0 : 0.0;
	const double t = std::clamp((x - a) / (b - a), 0.0, 1.0);
	return t * t * (3.0 - 2.0 * t);
}

struct RayCandidateCollector {
	uint32_t target_slot = kInvalidIndex;
	uint32_t count = 0u;
	uint32_t slots[kMaxRayCandidates] = {};
};

void collect_ray_candidate(void *user, uint32_t slot) noexcept {
	auto *col = static_cast<RayCandidateCollector *>(user);
	if (slot == col->target_slot || col->count >= kMaxRayCandidates) return;
	for (uint32_t i = 0u; i < col->count; ++i) {
		if (col->slots[i] == slot) return;
	}
	col->slots[col->count++] = slot;
}

} // namespace

double sutherland_viscosity(double temp_k, const GasProperties &gas) noexcept {
	if (!std::isfinite(temp_k) || temp_k <= 0.0 ||
	    !std::isfinite(gas.sutherland_mu0) || gas.sutherland_mu0 <= 0.0 ||
	    !std::isfinite(gas.sutherland_t0) || gas.sutherland_t0 <= 0.0 ||
	    !std::isfinite(gas.sutherland_s)) {
		return 0.0;
	}
	const double denom = temp_k + gas.sutherland_s;
	const double numer = gas.sutherland_t0 + gas.sutherland_s;
	if (denom <= 0.0 || numer <= 0.0) return 0.0;
	const double ratio = temp_k / gas.sutherland_t0;
	const double mu = gas.sutherland_mu0 * ratio * std::sqrt(ratio) * (numer / denom);
	return std::isfinite(mu) ? std::max(0.0, mu) : 0.0;
}

double mean_free_path(double rho, const GasProperties &gas) noexcept {
	if (!std::isfinite(rho) || rho <= 0.0) {
		return std::numeric_limits<double>::infinity();
	}
	if (!std::isfinite(gas.molar_mass_kg_mol) || gas.molar_mass_kg_mol <= 0.0 ||
	    !std::isfinite(gas.molecular_diameter_m) || gas.molecular_diameter_m <= 0.0) {
		return 0.0;
	}
	const double d2 = gas.molecular_diameter_m * gas.molecular_diameter_m;
	const double denom = kSqrt2 * units::kPi * d2 * kAvogadro * rho;
	if (denom <= 0.0 || !std::isfinite(denom)) {
		return std::numeric_limits<double>::infinity();
	}
	const double lambda = gas.molar_mass_kg_mol / denom;
	return std::isfinite(lambda) ? std::max(0.0, lambda) : std::numeric_limits<double>::infinity();
}

double knudsen_number(double rho, double char_len, const GasProperties &gas) noexcept {
	if (!std::isfinite(char_len) || char_len <= 0.0) {
		return std::numeric_limits<double>::infinity();
	}
	const double lambda = mean_free_path(rho, gas);
	if (!std::isfinite(lambda)) {
		return std::numeric_limits<double>::infinity();
	}
	const double kn = lambda / char_len;
	return std::isfinite(kn) ? std::max(0.0, kn) : std::numeric_limits<double>::infinity();
}

double rayleigh_pitot_cp_max(double mach, double gamma) noexcept {
	const double g = safe_gamma(gamma);
	if (!std::isfinite(mach) || mach <= 0.0) return 1.0;
	const double m2 = mach * mach;
	if (mach < 1.0e-3) {
		return 1.0 + 0.25 * m2 + ((2.0 - g) / 24.0) * m2 * m2;
	}
	const double gm1 = g - 1.0;
	const double gp1 = g + 1.0;
	if (mach <= 1.0) {
		const double p0_p = std::pow(1.0 + 0.5 * gm1 * m2, g / gm1);
		const double cp = (2.0 / (g * m2)) * (p0_p - 1.0);
		return std::isfinite(cp) ? std::max(1.0, cp) : 1.0;
	}
	// Overflow-safe factored Rayleigh-Pitot form: base stays O(1) for all M in [1, +inf).
	const double base = (gp1 * gp1 * m2) / (4.0 * g * m2 - 2.0 * gm1);
	const double cp = (gp1 / g) * std::pow(base, 1.0 / gm1) - (2.0 / (g * m2));
	return std::isfinite(cp) ? std::max(0.0, cp) : (gp1 / g) * std::pow((gp1 * gp1) / (4.0 * g), 1.0 / gm1);
}

double leeward_base_suction_cp(double mach, double gamma) noexcept {
	const double g = safe_gamma(gamma);
	if (!std::isfinite(mach) || mach <= 0.0) return -0.12;
	const double m2 = mach * mach;
	const double cp_vac = (m2 > 1.0e-12) ? (-2.0 / (g * m2)) : -1.0e12;
	if (mach <= 1.0) {
		return std::max(cp_vac, -(0.12 + 0.13 * m2));
	}
	const double cp_sup = -0.25 / mach;
	return std::max(cp_vac, cp_sup);
}

double compressible_skin_friction_cf(double reynolds, double mach, double gamma) noexcept {
	if (!std::isfinite(reynolds) || reynolds <= 0.0) return 0.0;
	const double g = safe_gamma(gamma);
	const double m = (std::isfinite(mach) && mach > 0.0) ? mach : 0.0;

	const double cf_lam = std::min(1.5, 1.328 / std::sqrt(std::max(reynolds, 1.0e-2)));
	const double log_re = std::log10(std::max(reynolds, 10.0));
	const double cf_turb = 0.455 / std::pow(log_re, 2.58);
	const double w_turb = smoothstep01(2.0e5, 1.0e6, reynolds);
	const double cf0 = cf_lam * (1.0 - w_turb) + cf_turb * w_turb;

	// Adiabatic recovery-temperature compressibility factor (r ~ 0.88).
	constexpr double kRecoveryFactor = 0.88;
	const double t_aw_ratio = 1.0 + 0.5 * (g - 1.0) * kRecoveryFactor * m * m;
	const double cf = cf0 * std::pow(t_aw_ratio, -0.58);
	return std::isfinite(cf) ? std::clamp(cf, 0.0, 2.0) : 0.0;
}

double bluff_body_drag_coeff(
	double mach,
	double reynolds,
	double knudsen,
	double cd_subsonic,
	const GasProperties &gas) noexcept {
	if (std::isfinite(cd_subsonic) && cd_subsonic <= 0.0) {
		return 0.0;
	}
	const double g = safe_gamma(gas.gamma);
	const double m = (std::isfinite(mach) && mach > 0.0) ? mach : 0.0;
	const double cd0 = std::isfinite(cd_subsonic) ? cd_subsonic : 0.47;

	// Exact Schiller-Naumann drag at low Re, smoothly blending to high-Re cd_subsonic without double-counting.
	double cd_sub = cd0;
	if (std::isfinite(reynolds) && reynolds > 0.0) {
		const double re_safe = std::max(reynolds, 1.0e-3);
		const double cd_stokes = std::min(240.0, (24.0 / re_safe) * (1.0 + 0.15 * std::pow(re_safe, 0.687)));
		const double w_high_re = smoothstep01(200.0, 1000.0, re_safe);
		cd_sub = std::max(cd_stokes, cd0) * (1.0 - w_high_re) + cd0 * w_high_re;
	}

	// Modified-Newtonian Rayleigh-Pitot forebody drag + leeward base suction.
	const double cp_max = rayleigh_pitot_cp_max(m, g);
	const double cp_base = leeward_base_suction_cp(m, g);
	const double shape_scale = (cd0 > 0.47) ? std::clamp(cd0 / 0.47, 1.0, 2.2) : 1.0;
	const double cd_fore = std::min(cp_max, 0.5 * cp_max * shape_scale);
	const double cd_sup = std::max(cd_sub * 0.5, cd_fore - cp_base);

	// Smooth subsonic -> transonic drag rise -> supersonic/hypersonic transition.
	const double w_sup = smoothstep01(0.65, 1.25, m);
	const double d_trans = (m - 1.15) / 0.28;
	const double transonic_bump = 0.12 * std::exp(-(d_trans * d_trans));
	const double cd_cont = cd_sub * (1.0 - w_sup) + cd_sup * w_sup + transonic_bump * smoothstep01(0.6, 0.9, m);

	// Rarefied free-molecular bridge (hyperthermal convex bluff body limit C_d,fm >= 2.0).
	const double cd_fm = std::max(cd_cont, 2.0);
	double kn_blend = 0.0;
	if (std::isinf(knudsen) && knudsen > 0.0) {
		kn_blend = 1.0;
	} else if (std::isfinite(knudsen) && knudsen > 0.0) {
		kn_blend = knudsen / (knudsen + 1.0);
	}
	const double cd = cd_cont * (1.0 - kn_blend) + cd_fm * kn_blend;
	return std::isfinite(cd) ? std::max(0.0, cd) : cd0;
}

float evaluate_body_wake_occlusion(
	uint32_t target_slot,
	math::SimdVec3 flow_dir_world,
	const matter::BodyStore &bodies,
	const geom::ShapeStore &shapes,
	const spatial::SpaceBroadphase &broadphase) noexcept {
	if (target_slot >= bodies.size() || !flow_dir_world.is_finite()) return 1.0f;
	const double flow_len_sq = static_cast<double>(flow_dir_world.length_sq());
	if (flow_len_sq <= 1.0e-12) return 1.0f;

	const ShapeHandle sh = bodies.shapes()[target_slot];
	const geom::ShapeRecord *rec = shapes.find(sh);
	if (rec == nullptr || !rec->local_bounds.is_valid()) return 1.0f;

	const matter::SpacePos pos = bodies.positions()[target_slot];
	const math::DQuat rot = bodies.rotations()[target_slot];
	const spatial::SpaceBounds sb = spatial::SpaceBounds::from_local_bounds(pos, rot, rec->local_bounds);
	if (!sb.is_valid()) return 1.0f;

	// Upwind points opposite the incoming freestream flow direction toward any blocking shield/fairing.
	const math::SimdDVec3 upwind = (-math::SimdDVec3::from_vec3f(flow_dir_world)).normalized_or(math::SimdDVec3::unit_y());
	const math::SimdDVec3 ref = (std::abs(upwind.x()) < 0.8) ? math::SimdDVec3::unit_x() : math::SimdDVec3::unit_y();
	const math::SimdDVec3 u_axis = math::SimdDVec3::cross(upwind, ref).normalized_or(math::SimdDVec3::unit_z());
	const math::SimdDVec3 v_axis = math::SimdDVec3::cross(upwind, u_axis).normalized_or(math::SimdDVec3::unit_x());

	const math::SimdDVec3 he = math::SimdDVec3::max(sb.half_extents, math::SimdDVec3::splat(0.01));
	const double ru = std::abs(u_axis.x()) * he.x() + std::abs(u_axis.y()) * he.y() + std::abs(u_axis.z()) * he.z();
	const double rv = std::abs(v_axis.x()) * he.x() + std::abs(v_axis.y()) * he.y() + std::abs(v_axis.z()) * he.z();
	const double body_radius = std::max(ru, rv);
	const double recovery_len = 20.0 * std::max(body_radius, 0.5);
	const double max_dist = std::clamp(body_radius * 16.0, 20.0, 500.0);

	constexpr double kSpread = 0.6;
	const double offsets[5][2] = {
		{0.0, 0.0},
		{kSpread * ru, 0.0},
		{-kSpread * ru, 0.0},
		{0.0, kSpread * rv},
		{0.0, -kSpread * rv},
	};

	spatial::QueryFilter filter{};
	filter.ignore_body = bodies.handle_at_slot(target_slot);
	filter.include_static = true;
	filter.include_dynamic = true;
	filter.include_kinematic = true;

	double open_sum = 0.0;
	for (uint32_t i = 0u; i < 5u; ++i) {
		const math::SimdDVec3 off = u_axis * offsets[i][0] + v_axis * offsets[i][1];
		const spatial::SpaceRay ray{sb.center.translated(off), upwind, max_dist};

		RayCandidateCollector col{};
		col.target_slot = target_slot;
		broadphase.query_ray(ray, filter, &collect_ray_candidate, &col);
		if (col.count == 0u) {
			open_sum += 1.0;
			continue;
		}
		const std::span<const uint32_t> cand_span(col.slots, col.count);
		const spatial::SpaceRayHit hit = spatial::QueryEngine::ray_cast_closest(ray, filter, bodies, shapes, cand_span);
		if (!hit.hit) {
			open_sum += 1.0;
		} else {
			open_sum += 1.0 - std::exp(-std::max(0.0, hit.t) / recovery_len);
		}
	}
	return static_cast<float>(std::clamp(open_sum * 0.2, 0.0, 1.0));
}

} // namespace boil::fluid

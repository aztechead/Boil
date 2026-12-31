// Boil Physics Engine — Layer 5 Asteroid-Scale Kinetic Impact Ablation & Crust Ejecta
// SPDX-License-Identifier: MIT

#include "L5_domains/terrain/terrain_ablation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace boil::terrain {

namespace {

constexpr double kMaxCouplingEfficiency = 0.5;
constexpr double kDepthToRadiusRatio = 0.25;
constexpr double kEjectaVolumeFraction = 0.35;
constexpr double kMinLaunchAngleDeg = 35.0;
constexpr double kMaxLaunchAngleDeg = 60.0;
constexpr double kMinRadialRatio = 0.25;
constexpr double kMaxRadialRatio = 0.95;
constexpr double kVelocityDecayExponent = -1.8;
constexpr double kSphereVolumeCoeff = (4.0 / 3.0) * units::kPi;
constexpr double kEnergySafetyFactor = 1.0 - 1.0e-12;
constexpr double kEscapeClampFactor = 1.1;
constexpr double kMaxAngularSpeedRadS = 10.0;
constexpr double kSurfaceClearanceM = 0.05;

// Housen & Holsapple (2011) competent rock / silicate crust pi-scaling constants.
constexpr double kMu = 0.55;
constexpr double kNu = 0.4;
constexpr double kH1Gravity = 0.93;
constexpr double kH2Strength = 1.03;

/// Deterministic SplitMix64 stream returning uniform doubles in `[0, 1)`.
[[nodiscard]] double next_unit_double(uint64_t &state) noexcept {
	state += 0x9E37'79B9'7F4A'7C15ull;
	uint64_t z = state;
	z = (z ^ (z >> 30u)) * 0xBF58'476D'1CE4'E5B9ull;
	z = (z ^ (z >> 27u)) * 0x94D0'49BB'1331'11EBull;
	z = z ^ (z >> 31u);
	return static_cast<double>(z >> 11u) * (1.0 / 9007199254740992.0);
}

[[nodiscard]] bool is_valid_config(const AblationConfig &cfg) noexcept {
	return std::isfinite(cfg.target_density_kg_m3) && cfg.target_density_kg_m3 > 0.0 &&
	       std::isfinite(cfg.target_strength_pa) && cfg.target_strength_pa >= 0.0 &&
	       std::isfinite(cfg.surface_gravity_m_s2) && cfg.surface_gravity_m_s2 >= 0.0 &&
	       std::isfinite(cfg.escape_velocity_m_s) && cfg.escape_velocity_m_s >= 0.0 &&
	       std::isfinite(cfg.kinetic_coupling_efficiency) &&
	       std::isfinite(cfg.peel_energy_threshold_j) && cfg.peel_energy_threshold_j >= 0.0 &&
	       std::isfinite(cfg.min_chunk_radius_m) && cfg.min_chunk_radius_m > 0.0f &&
	       std::isfinite(cfg.max_chunk_radius_m) && cfg.max_chunk_radius_m >= cfg.min_chunk_radius_m;
}

[[nodiscard]] bool is_valid_input(const AblationInput &in) noexcept {
	return in.impact_world_pos.is_finite() &&
	       in.surface_normal.is_finite() &&
	       in.impactor_velocity.is_finite() &&
	       std::isfinite(in.impactor_mass_kg) && in.impactor_mass_kg > 0.0 &&
	       std::isfinite(in.impactor_radius_m) && in.impactor_radius_m > 0.0;
}

[[nodiscard]] double compute_crater_radius(
	const AblationConfig &cfg,
	double impactor_mass_kg,
	double impactor_radius_m,
	double impact_speed_m_s) noexcept {
	const double rho_t = cfg.target_density_kg_m3;
	const double impactor_vol = kSphereVolumeCoeff * impactor_radius_m * impactor_radius_m * impactor_radius_m;
	const double rho_i = impactor_mass_kg / std::max(impactor_vol, 1.0e-30);
	const double pi4 = std::max(rho_t / rho_i, 1.0e-12);
	const double mass_length = std::cbrt(impactor_mass_kg / rho_t);
	const double v_sq = impact_speed_m_s * impact_speed_m_s;

	double inv_r_sq_sum = 0.0;
	if (cfg.surface_gravity_m_s2 > 0.0) {
		const double pi2 = (cfg.surface_gravity_m_s2 * impactor_radius_m) / v_sq;
		const double exp_g = -kMu / (2.0 + kMu);
		const double exp_rho_g = (2.0 + kMu - 6.0 * kNu) / (3.0 * (2.0 + kMu));
		const double r_grav = mass_length * kH1Gravity * std::pow(pi2, exp_g) * std::pow(pi4, exp_rho_g);
		if (std::isfinite(r_grav) && r_grav > 0.0) {
			inv_r_sq_sum += 1.0 / (r_grav * r_grav);
		}
	}

	if (cfg.target_strength_pa > 0.0) {
		const double pi3 = cfg.target_strength_pa / (rho_t * v_sq);
		const double exp_s = -0.5 * kMu;
		const double exp_rho_s = (1.0 - 3.0 * kNu) / 3.0;
		const double r_strength = mass_length * kH2Strength * std::pow(pi3, exp_s) * std::pow(pi4, exp_rho_s);
		if (std::isfinite(r_strength) && r_strength > 0.0) {
			inv_r_sq_sum += 1.0 / (r_strength * r_strength);
		}
	}

	if (inv_r_sq_sum <= 0.0) {
		return impactor_radius_m;
	}
	return 1.0 / std::sqrt(inv_r_sq_sum);
}

[[nodiscard]] math::SimdDVec3 orthonormal_tangent(math::SimdDVec3 n) noexcept {
	const math::SimdDVec3 ref = (std::abs(n.y()) < 0.9) ? math::SimdDVec3::unit_y() : math::SimdDVec3::unit_x();
	return math::SimdDVec3::cross(ref, n).normalized_or(math::SimdDVec3::unit_z());
}

} // namespace

AblationResult KineticAblationModel::evaluate_impact(
	const AblationConfig &cfg,
	const AblationInput &in,
	std::span<matter::EjectaSpawn> out_ejecta) noexcept {
	AblationResult result{};
	if (!is_valid_config(cfg) || !is_valid_input(in)) {
		return result;
	}

	const math::SimdDVec3 n = in.surface_normal.normalized_or(math::SimdDVec3::zero());
	if (n.length_sq() <= 0.5) {
		return result;
	}

	// Only inward-directed impact velocity drives excavation and crust spallation.
	const double v_in = -math::SimdDVec3::dot(in.impactor_velocity, n);
	if (v_in <= 0.0) {
		return result;
	}

	const double ke_impact = 0.5 * in.impactor_mass_kg * v_in * v_in;
	if (!std::isfinite(ke_impact) || ke_impact <= 0.0) {
		return result;
	}

	const double crater_radius = compute_crater_radius(cfg, in.impactor_mass_kg, in.impactor_radius_m, v_in);
	const double crater_depth = kDepthToRadiusRatio * crater_radius;
	const double excavated_volume = 0.5 * units::kPi * crater_radius * crater_radius * crater_depth;
	const double excavated_mass = cfg.target_density_kg_m3 * excavated_volume;
	if (!std::isfinite(excavated_mass) || excavated_mass <= 0.0) {
		return result;
	}

	result.crater_radius_m = crater_radius;
	result.crater_depth_m = crater_depth;
	result.excavated_mass_kg = excavated_mass;

	const double coupling_eff = std::clamp(cfg.kinetic_coupling_efficiency, 0.0, kMaxCouplingEfficiency);
	const double budget_ke = coupling_eff * ke_impact;
	if (ke_impact < cfg.peel_energy_threshold_j || budget_ke <= 0.0 ||
	    cfg.max_ejecta_per_impact == 0u || out_ejecta.empty()) {
		return result;
	}

	uint32_t count = std::min<uint32_t>(cfg.max_ejecta_per_impact, static_cast<uint32_t>(out_ejecta.size()));
	const double min_r = static_cast<double>(cfg.min_chunk_radius_m);
	const double max_r = static_cast<double>(cfg.max_chunk_radius_m);
	const double min_chunk_mass = cfg.target_density_kg_m3 * kSphereVolumeCoeff * min_r * min_r * min_r;
	if (min_chunk_mass > excavated_mass) {
		return result;
	}
	const uint32_t max_affordable = static_cast<uint32_t>(std::floor(excavated_mass / min_chunk_mass));
	count = std::min(count, std::max<uint32_t>(1u, max_affordable));

	const math::SimdDVec3 t1 = orthonormal_tangent(n);
	const math::SimdDVec3 t2 = math::SimdDVec3::cross(n, t1).normalized_or(math::SimdDVec3::unit_x());

	const double target_ejecta_vol = kEjectaVolumeFraction * excavated_volume;
	const double avg_chunk_vol = target_ejecta_vol / static_cast<double>(count);
	const double phi_step = units::kTwoPi / static_cast<double>(count);
	uint64_t rng = in.deterministic_seed ^ 0xA24B'AED4'963E'E407ull;

	double total_mass = 0.0;
	double raw_ke_sum = 0.0;

	// Pass 1: Sample deterministic slab sizes, ring offsets, launch angles, and unscaled Z-model speeds.
	for (uint32_t k = 0u; k < count; ++k) {
		const double u_rad = next_unit_double(rng);
		const double u_phi = next_unit_double(rng);
		const double u_size = next_unit_double(rng);
		const double u_ang = next_unit_double(rng);

		const double rho_ratio = kMinRadialRatio + (kMaxRadialRatio - kMinRadialRatio) *
			std::clamp((static_cast<double>(k) + 0.2 + 0.6 * u_rad) / static_cast<double>(count), 0.0, 1.0);
		const double phi = (static_cast<double>(k) + 0.15 + 0.7 * u_phi) * phi_step;
		const double chunk_vol = avg_chunk_vol * (0.7 + 0.6 * u_size);
		const double chunk_r = std::clamp(std::cbrt(chunk_vol / kSphereVolumeCoeff), min_r, max_r);
		const double chunk_mass = cfg.target_density_kg_m3 * kSphereVolumeCoeff * chunk_r * chunk_r * chunk_r;

		const double launch_rad = units::deg_to_rad(kMinLaunchAngleDeg + (kMaxLaunchAngleDeg - kMinLaunchAngleDeg) * u_ang);
		const math::SimdDVec3 radial_dir = t1 * std::cos(phi) + t2 * std::sin(phi);
		const math::SimdDVec3 launch_dir = (radial_dir * std::cos(launch_rad) + n * std::sin(launch_rad)).normalized_or(n);
		const double weight_speed = std::pow(rho_ratio, kVelocityDecayExponent);

		const math::SimdDVec3 spawn_offset = radial_dir * (rho_ratio * crater_radius) + n * (chunk_r + kSurfaceClearanceM);

		matter::EjectaSpawn spawn{};
		spawn.world_pos = in.impact_world_pos.translated(spawn_offset);
		spawn.velocity = launch_dir * weight_speed;
		spawn.radius = static_cast<float>(chunk_r);
		spawn.mass = static_cast<float>(chunk_mass);
		spawn.material = in.terrain_material;
		out_ejecta[k] = spawn;

		total_mass += chunk_mass;
		raw_ke_sum += 0.5 * chunk_mass * weight_speed * weight_speed;
	}

	// Guarantee spawned crust mass never exceeds excavated crater mass.
	if (total_mass > excavated_mass && total_mass > 0.0) {
		const double mass_scale = excavated_mass / total_mass;
		total_mass = 0.0;
		raw_ke_sum = 0.0;
		for (uint32_t k = 0u; k < count; ++k) {
			const double m = static_cast<double>(out_ejecta[k].mass) * mass_scale;
			out_ejecta[k].mass = static_cast<float>(m);
			total_mass += m;
			raw_ke_sum += 0.5 * m * out_ejecta[k].velocity.length_sq();
		}
	}

	if (raw_ke_sum <= 0.0 || !std::isfinite(raw_ke_sum)) {
		return result;
	}

	// Pass 2: Scale ejecta velocities to match kinetic coupling budget, then apply optional escape ceiling.
	const double vel_scale = std::sqrt((budget_ke * kEnergySafetyFactor) / raw_ke_sum);
	const double speed_cap = (cfg.escape_velocity_m_s > 0.0) ? (kEscapeClampFactor * cfg.escape_velocity_m_s) : 0.0;
	for (uint32_t k = 0u; k < count; ++k) {
		math::SimdDVec3 v = out_ejecta[k].velocity * vel_scale;
		if (speed_cap > 0.0) {
			const double spd = v.length();
			if (spd > speed_cap) {
				v *= (speed_cap / spd);
			}
		}
		out_ejecta[k].velocity = v;
	}

	// Hard energy conservation guard: uniformly rescale if rounding ever nudges KE above budget.
	double final_ke = 0.0;
	for (uint32_t k = 0u; k < count; ++k) {
		final_ke += 0.5 * static_cast<double>(out_ejecta[k].mass) * out_ejecta[k].velocity.length_sq();
	}
	if (final_ke > budget_ke && final_ke > 0.0) {
		const double guard = std::sqrt((budget_ke * kEnergySafetyFactor) / final_ke);
		final_ke = 0.0;
		for (uint32_t k = 0u; k < count; ++k) {
			out_ejecta[k].velocity *= guard;
			final_ke += 0.5 * static_cast<double>(out_ejecta[k].mass) * out_ejecta[k].velocity.length_sq();
		}
	}

	// Pass 3: Deterministic tumbling spin + exact momentum recoil balance (`-sum(m_k * v_k)`).
	double final_mass = 0.0;
	math::SimdDVec3 total_momentum = math::SimdDVec3::zero();
	for (uint32_t k = 0u; k < count; ++k) {
		matter::EjectaSpawn &sp = out_ejecta[k];
		const double m = static_cast<double>(sp.mass);
		const double spd = sp.velocity.length();
		const double ax = next_unit_double(rng) * 2.0 - 1.0;
		const double ay = next_unit_double(rng) * 2.0 - 1.0;
		const double az = next_unit_double(rng) * 2.0 - 1.0;
		const double spin_mag = std::min(kMaxAngularSpeedRadS, 0.5 * spd / std::max(static_cast<double>(sp.radius), 0.25));
		sp.angular_velocity = math::SimdDVec3(ax, ay, az).normalized_or(t1) * spin_mag;

		final_mass += m;
		total_momentum += sp.velocity * m;
	}

	result.ejecta_total_mass_kg = final_mass;
	result.ejecta_total_ke_j = final_ke;
	result.recoil_impulse_ns = -total_momentum;
	result.ejecta_count = count;
	return result;
}

} // namespace boil::terrain

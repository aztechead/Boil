// Boil Physics Engine — Layer 5D Atmospheric Sutton-Graves Heating & Thermal Ablation
// SPDX-License-Identifier: MIT

#include "L5_domains/fluid/thermal_heating.hpp"

#include <algorithm>
#include <cmath>

namespace boil::fluid {

namespace {

constexpr double kStefanBoltzmann = 5.670374419e-8; // W / (m^2 * K^4)
constexpr double kTauberSuttonOnsetMs = 6000.0;

[[nodiscard]] matter::ThermalLoad evaluate_heating_impl(
	const ThermalHeatingDesc &desc,
	double rho,
	double speed_m_s,
	double speed_of_sound,
	float current_temp_k,
	double dt,
	uint32_t body_slot,
	bool default_amb_220) noexcept {
	matter::ThermalLoad out{};
	out.body_slot = body_slot;

	const double rho_safe = (std::isfinite(rho) && rho > 0.0) ? rho : 0.0;
	const double v_safe = (std::isfinite(speed_m_s) && speed_m_s > 0.0) ? speed_m_s : 0.0;
	const double fallback_amb = default_amb_220 ? 220.0 : 288.15;
	const double t_amb = (std::isfinite(desc.ambient_temp_k) && desc.ambient_temp_k > 0.0)
		? desc.ambient_temp_k
		: fallback_amb;
	const double t0 = (std::isfinite(current_temp_k) && current_temp_k > 0.0f)
		? static_cast<double>(current_temp_k)
		: t_amb;
	const double safe_dt = (std::isfinite(dt) && dt > 0.0) ? dt : 0.0;
	const double mach = (std::isfinite(speed_of_sound) && speed_of_sound > 1.0) ? (v_safe / speed_of_sound) : 0.0;

	const double r_n = (std::isfinite(desc.nose_radius_m) && desc.nose_radius_m > 0.0f)
		? std::max(1.0e-3, static_cast<double>(desc.nose_radius_m))
		: 1.0;
	const double k_sg = (std::isfinite(desc.sutton_graves_k) && desc.sutton_graves_k > 0.0f)
		? static_cast<double>(desc.sutton_graves_k)
		: 0.0;
	const double rad_coeff = (std::isfinite(desc.radiative_coeff) && desc.radiative_coeff > 0.0)
		? desc.radiative_coeff
		: 0.0;

	// Knudsen rarefied Matting heat-flux bridge: 1 / sqrt(1 + Kn_eff), Kn_eff = lambda / R_n.
	double kn_bridge = 1.0;
	if (std::isfinite(desc.mean_free_path_m) && desc.mean_free_path_m > 0.0) {
		const double kn_eff = desc.mean_free_path_m / r_n;
		kn_bridge = 1.0 / std::sqrt(1.0 + kn_eff);
	} else if (std::isinf(desc.mean_free_path_m) && desc.mean_free_path_m > 0.0) {
		kn_bridge = 0.0;
	}

	// Sutton-Graves convective stagnation heat flux + optional Tauber-Sutton radiative shock term.
	double q_conv = 0.0;
	double q_rad_shock = 0.0;
	if (rho_safe > 0.0 && v_safe > 0.0) {
		q_conv = k_sg * std::sqrt(rho_safe / r_n) * v_safe * v_safe * v_safe;

		if (desc.enable_hot_wall) {
			const double gamma_safe = (std::isfinite(desc.gamma) && desc.gamma > 1.01) ? desc.gamma : 1.4;
			const double r_gas_safe = (std::isfinite(desc.gas_constant_r) && desc.gas_constant_r > 0.0)
				? desc.gas_constant_r
				: 287.058;
			const double c_p_gas = (gamma_safe * r_gas_safe) / (gamma_safe - 1.0);
			const double h_r = c_p_gas * t_amb + 0.5 * v_safe * v_safe;
			const double h_w = c_p_gas * t0;
			const double hot_wall_scale = (h_r > 1.0e-9) ? std::clamp((h_r - h_w) / h_r, 0.0, 1.0) : 0.0;
			q_conv *= hot_wall_scale;
		}
		q_conv *= kn_bridge;

		if (rad_coeff > 0.0 && v_safe > kTauberSuttonOnsetMs) {
			const double r_eff = std::clamp(r_n, 0.01, 5.0);
			const double dv = std::min((v_safe - kTauberSuttonOnsetMs) * 1.0e-3, 25.0);
			const double dv_norm = dv * 0.2;
			q_rad_shock = rad_coeff * std::sqrt(r_eff) * std::pow(rho_safe, 1.22) *
			              (dv_norm * dv_norm * dv_norm) * 1.0e2 * kn_bridge;
		}
	}
	const double q_in = (std::isfinite(q_conv) ? q_conv : 0.0) + (std::isfinite(q_rad_shock) ? q_rad_shock : 0.0);

	const double cp = (std::isfinite(desc.specific_heat_j_kg_k) && desc.specific_heat_j_kg_k > 0.0f)
		? static_cast<double>(desc.specific_heat_j_kg_k)
		: 900.0;
	const double areal_m = (std::isfinite(desc.thermal_mass_area_kg_m2) && desc.thermal_mass_area_kg_m2 > 0.0f)
		? static_cast<double>(desc.thermal_mass_area_kg_m2)
		: 12.0;
	const double c_areal = std::max(1.0, cp * areal_m);
	const double eps = std::isfinite(desc.emissivity) ? std::clamp(static_cast<double>(desc.emissivity), 0.0, 1.0) : 0.0;
	const double rad_k = eps * kStefanBoltzmann;

	double t_next = t0;
	double ablated_mass = 0.0;

	if (safe_dt > 0.0) {
		if (rad_k > 0.0) {
			// Solve convex monotone residual g(T) = (C/dt)*(T - T0) + rad_k*(T^4 - T_amb^4) - q_in = 0.
			// Starting from max(T0, T_eq) ensures g(T) >= 0 and unconditional monotone quadratic convergence.
			const double t_amb2 = t_amb * t_amb;
			const double t_amb4 = t_amb2 * t_amb2;
			const double t_eq = std::pow(t_amb4 + q_in / rad_k, 0.25);
			const double inv_dt_c = c_areal / safe_dt;
			double t = std::max(t0, t_eq);
			for (int iter = 0; iter < 12; ++iter) {
				const double t2 = t * t;
				const double t3 = t2 * t;
				const double t4 = t2 * t2;
				const double g = inv_dt_c * (t - t0) + rad_k * (t4 - t_amb4) - q_in;
				const double dg = inv_dt_c + 4.0 * rad_k * t3;
				const double step = g / dg;
				t = std::max(0.0, t - step);
				if (std::abs(step) <= 1.0e-5 * std::max(1.0, t)) {
					break;
				}
			}
			t_next = t;
		} else {
			t_next = std::max(0.0, t0 + (q_in * safe_dt) / c_areal);
		}

		if (desc.enable_ablation && std::isfinite(desc.ablation_temp_k)) {
			const double t_abl = std::max(t_amb, static_cast<double>(desc.ablation_temp_k));
			if (t_next > t_abl) {
				const double t_abl2 = t_abl * t_abl;
				const double t_amb2 = t_amb * t_amb;
				const double q_rad_abl = rad_k * (t_abl2 * t_abl2 - t_amb2 * t_amb2);
				const double q_sensible = c_areal * std::max(0.0, t_abl - t0) / safe_dt;
				const double q_excess = std::max(0.0, q_in - q_rad_abl - q_sensible);
				const double area = (std::isfinite(desc.exposed_area_m2) && desc.exposed_area_m2 > 0.0f)
					? static_cast<double>(desc.exposed_area_m2)
					: 0.0;
				const double h_abl = (std::isfinite(desc.heat_of_ablation_j_kg) && desc.heat_of_ablation_j_kg > 0.0f)
					? std::max(1.0, static_cast<double>(desc.heat_of_ablation_j_kg))
					: 1.2e7;
				ablated_mass = (q_excess * area * safe_dt) / h_abl;
				t_next = t_abl;
			}
		}
	}

	out.heat_flux_w_m2 = static_cast<float>(std::isfinite(q_in) ? q_in : 0.0);
	out.mach_number = static_cast<float>(std::isfinite(mach) ? mach : 0.0);
	out.ablated_mass_kg = static_cast<float>(std::isfinite(ablated_mass) ? ablated_mass : 0.0);
	out.surface_temp_k = static_cast<float>(std::isfinite(t_next) ? t_next : t_amb);
	return out;
}

} // namespace

ThermalHeatingDesc preset_thermal_material(AerospaceMaterialClass cls) noexcept {
	ThermalHeatingDesc d{};
	switch (cls) {
	case AerospaceMaterialClass::Aluminum:
		d.emissivity = 0.15f;
		d.specific_heat_j_kg_k = 896.0f;
		d.thermal_mass_area_kg_m2 = 13.5f;
		d.ablation_temp_k = 933.0f;
		d.heat_of_ablation_j_kg = 1.08e7f;
		d.enable_ablation = true;
		break;
	case AerospaceMaterialClass::Titanium:
		d.emissivity = 0.35f;
		d.specific_heat_j_kg_k = 526.0f;
		d.thermal_mass_area_kg_m2 = 22.15f;
		d.ablation_temp_k = 1941.0f;
		d.heat_of_ablation_j_kg = 9.0e6f;
		d.enable_ablation = true;
		break;
	case AerospaceMaterialClass::Steel:
		d.emissivity = 0.60f;
		d.specific_heat_j_kg_k = 500.0f;
		d.thermal_mass_area_kg_m2 = 32.0f;
		d.ablation_temp_k = 1700.0f;
		d.heat_of_ablation_j_kg = 7.0e6f;
		d.enable_ablation = true;
		break;
	case AerospaceMaterialClass::CarbonComposite:
		d.emissivity = 0.82f;
		d.specific_heat_j_kg_k = 1050.0f;
		d.thermal_mass_area_kg_m2 = 9.6f;
		d.ablation_temp_k = 600.0f;
		d.heat_of_ablation_j_kg = 5.0e6f;
		d.enable_ablation = true;
		break;
	case AerospaceMaterialClass::CeramicTile:
		d.emissivity = 0.88f;
		d.specific_heat_j_kg_k = 1050.0f;
		d.thermal_mass_area_kg_m2 = 7.2f;
		d.ablation_temp_k = 1920.0f;
		d.heat_of_ablation_j_kg = 1.2e7f;
		d.enable_ablation = false;
		break;
	case AerospaceMaterialClass::PhenolicAblator:
		d.emissivity = 0.85f;
		d.specific_heat_j_kg_k = 1600.0f;
		d.thermal_mass_area_kg_m2 = 12.0f;
		d.ablation_temp_k = 1800.0f;
		d.heat_of_ablation_j_kg = 2.0e7f;
		d.enable_ablation = true;
		break;
	case AerospaceMaterialClass::ReinforcedCarbon:
		d.emissivity = 0.90f;
		d.specific_heat_j_kg_k = 1100.0f;
		d.thermal_mass_area_kg_m2 = 16.0f;
		d.ablation_temp_k = 2200.0f;
		d.heat_of_ablation_j_kg = 3.0e7f;
		d.enable_ablation = true;
		break;
	}
	return d;
}

matter::ThermalLoad evaluate_atmospheric_heating(
	const ThermalHeatingConfig &cfg,
	double rho,
	double speed_m_s,
	double speed_of_sound,
	float current_temp_k,
	double dt,
	uint32_t body_slot) noexcept {
	ThermalHeatingDesc desc{};
	desc.sutton_graves_k = cfg.sutton_graves_k;
	desc.emissivity = cfg.emissivity;
	desc.specific_heat_j_kg_k = cfg.specific_heat_j_kg_k;
	desc.thermal_mass_area_kg_m2 = cfg.thermal_mass_area_kg_m2;
	desc.ablation_temp_k = cfg.ablation_temp_k;
	desc.heat_of_ablation_j_kg = cfg.heat_of_ablation_j_kg;
	desc.nose_radius_m = cfg.nose_radius_m;
	desc.exposed_area_m2 = cfg.exposed_area_m2;
	desc.enable_ablation = cfg.enable_ablation;
	desc.ambient_temp_k = static_cast<double>(cfg.ambient_temp_k);
	desc.gamma = 1.4;
	desc.gas_constant_r = 287.058;
	desc.mean_free_path_m = 0.0;
	desc.radiative_coeff = kTauberSuttonEarthRadiativeCoeff;
	desc.enable_hot_wall = false; // Preserve exact V^3 homogeneous scaling for legacy callers.
	return evaluate_heating_impl(desc, rho, speed_m_s, speed_of_sound, current_temp_k, dt, body_slot, true);
}

matter::ThermalLoad evaluate_atmospheric_heating(
	const ThermalHeatingDesc &desc,
	double rho,
	double speed_m_s,
	double speed_of_sound,
	float current_temp_k,
	double dt,
	uint32_t body_slot) noexcept {
	return evaluate_heating_impl(desc, rho, speed_m_s, speed_of_sound, current_temp_k, dt, body_slot, false);
}

} // namespace boil::fluid

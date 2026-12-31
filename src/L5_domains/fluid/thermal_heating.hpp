// Boil Physics Engine — Layer 5D Atmospheric Sutton-Graves Heating & Thermal Ablation
// SPDX-License-Identifier: MIT

#pragma once

#include "L3_matter/exchange_buffers.hpp"

#include <boil/platform.hpp>

#include <cstdint>

namespace boil::fluid {

/// Aerospace TPS / structural wall material presets for thermal heating & ablation.
enum class AerospaceMaterialClass : uint8_t {
	Aluminum = 0,
	Titanium = 1,
	Steel = 2,
	CarbonComposite = 3,
	CeramicTile = 4,
	PhenolicAblator = 5,
	ReinforcedCarbon = 6,
};

/// Reference Earth Tauber-Sutton shock-layer radiative heating coefficient (W / m^2 reference scale).
inline constexpr double kTauberSuttonEarthRadiativeCoeff = 4.736e8;

/// Legacy configuration for Sutton-Graves convective stagnation heating + Earth Tauber-Sutton
/// radiative heating (> 6 km/s) and ablative mass loss. Preserved for backward compatibility.
struct ThermalHeatingConfig {
	float sutton_graves_k = 1.7415e-4f;      // Earth air W / (m^2 * (kg/m^3)^0.5 * (m/s)^3)
	float emissivity = 0.85f;
	float ambient_temp_k = 220.0f;
	float specific_heat_j_kg_k = 900.0f;
	float thermal_mass_area_kg_m2 = 12.0f;   // heat-shield areal thermal capacity
	float ablation_temp_k = 1800.0f;         // above this temperature, excess heat ablates mass
	float heat_of_ablation_j_kg = 1.2e7f;    // phenolic/carbon ablator (~12 MJ/kg)
	float nose_radius_m = 1.0f;
	float exposed_area_m2 = 2.0f;
	bool enable_ablation = true;
};

/// Extended configuration for atmospheric hypersonic/reentry convective + radiative heating,
/// Knudsen rarefied Matting heat-flux bridging, hot-wall enthalpy scaling, and thermal ablation.
struct ThermalHeatingDesc {
	float sutton_graves_k = 1.7415e-4f;      // W / (m^2 * (kg/m^3)^0.5 * (m/s)^3)
	float emissivity = 0.85f;
	float specific_heat_j_kg_k = 900.0f;
	float thermal_mass_area_kg_m2 = 12.0f;   // heat-shield areal thermal capacity (kg / m^2)
	float ablation_temp_k = 1800.0f;         // above this temperature, excess heat ablates mass
	float heat_of_ablation_j_kg = 1.2e7f;    // phenolic/carbon ablator (~12 MJ/kg)
	float nose_radius_m = 1.0f;
	float exposed_area_m2 = 2.0f;
	bool enable_ablation = true;

	double ambient_temp_k = 288.15;          // freestream static temperature (K)
	double gamma = 1.4;                      // adiabatic index c_p / c_v
	double gas_constant_r = 287.058;         // specific gas constant (J / (kg * K))
	double mean_free_path_m = 0.0;           // > 0 enables Matting rarefied bridge 1 / sqrt(1 + Kn_eff)
	double radiative_coeff = 0.0;            // Tauber-Sutton radiative heating term (> 6 km/s)
	bool enable_hot_wall = true;             // scales q_conv by (h_r - c_p * T_w) / h_r
};

/// Returns canonical thermal/ablative material properties for an aerospace wall class.
[[nodiscard]] BOIL_EXPORT ThermalHeatingDesc preset_thermal_material(AerospaceMaterialClass cls) noexcept;

/// Legacy overload: evaluates Sutton-Graves convective heating + built-in Tauber-Sutton (> 6 km/s),
/// semi-implicit Stefan-Boltzmann radiative cooling, and ablative mass loss above ablation_temp_k.
[[nodiscard]] BOIL_EXPORT matter::ThermalLoad evaluate_atmospheric_heating(
	const ThermalHeatingConfig &cfg,
	double rho,
	double speed_m_s,
	double speed_of_sound,
	float current_temp_k,
	double dt,
	uint32_t body_slot) noexcept;

/// Extended overload: adds hot-wall recovery enthalpy scaling, Knudsen rarefied Matting heat-flux
/// bridge (when mean_free_path_m > 0), and configurable Tauber-Sutton radiative heating coeff.
[[nodiscard]] BOIL_EXPORT matter::ThermalLoad evaluate_atmospheric_heating(
	const ThermalHeatingDesc &desc,
	double rho,
	double speed_m_s,
	double speed_of_sound,
	float current_temp_k,
	double dt,
	uint32_t body_slot) noexcept;

} // namespace boil::fluid

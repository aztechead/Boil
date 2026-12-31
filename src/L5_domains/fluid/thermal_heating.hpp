// Boil Physics Engine — Layer 5D Atmospheric Sutton-Graves Heating & Thermal Ablation
// SPDX-License-Identifier: MIT

#pragma once

#include "L3_matter/exchange_buffers.hpp"

#include <boil/platform.hpp>

#include <cstdint>

namespace boil::fluid {

/// Configuration for atmospheric hypersonic/reentry convective + radiative heating and thermal ablation.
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

/// Evaluates Sutton-Graves convective stagnation heating plus Tauber-Sutton radiative heating (> 6 km/s),
/// semi-implicit Stefan-Boltzmann radiative cooling (globally convergent, oscillation-free at any dt),
/// and ablative mass loss above ablation_temp_k.
[[nodiscard]] BOIL_EXPORT matter::ThermalLoad evaluate_atmospheric_heating(
	const ThermalHeatingConfig &cfg,
	double rho,
	double speed_m_s,
	double speed_of_sound,
	float current_temp_k,
	double dt,
	uint32_t body_slot) noexcept;

} // namespace boil::fluid

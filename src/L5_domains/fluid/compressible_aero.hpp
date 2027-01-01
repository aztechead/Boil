// Boil Physics Engine — Layer 5D Compressible Gas Dynamics, Rarefied Aero & Wake Shielding
// SPDX-License-Identifier: MIT

#pragma once

#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L3_matter/body_store.hpp"
#include "L4_spatial/space_broadphase.hpp"

#include <boil/platform.hpp>

#include <cstdint>

namespace boil::fluid {

/// Planetary gas thermodynamic & transport properties for compressible / rarefied flight.
struct GasProperties {
	double molar_mass_kg_mol = 0.0289647;
	double gas_constant_r = 287.058;       // J / (kg * K)
	double gamma = 1.4;                    // c_p / c_v
	double sutton_graves_k = 1.7415e-4;    // W / (m^2 * (kg/m^3)^0.5 * (m/s)^3)
	double molecular_diameter_m = 3.70e-10; // kinetic hard-sphere diameter (m)
	double sutherland_mu0 = 1.716e-5;      // Pa * s at sutherland_t0
	double sutherland_t0 = 273.15;         // K
	double sutherland_s = 110.4;           // K (Sutherland constant)

	[[nodiscard]] static constexpr GasProperties earth_air() noexcept {
		return GasProperties{0.0289647, 287.058, 1.4, 1.7415e-4, 3.70e-10, 1.716e-5, 273.15, 110.4};
	}
	[[nodiscard]] static constexpr GasProperties mars_co2() noexcept {
		return GasProperties{0.04334, 191.84, 1.29, 1.896e-4, 3.30e-10, 1.370e-5, 273.15, 222.0};
	}
	[[nodiscard]] static constexpr GasProperties titan_n2_ch4() noexcept {
		return GasProperties{0.02742, 303.22, 1.39, 1.67e-4, 3.64e-10, 1.663e-5, 273.15, 111.0};
	}
	[[nodiscard]] static constexpr GasProperties gas_giant_h2_he() noexcept {
		return GasProperties{0.00231, 3599.33, 1.43, 6.50e-5, 2.82e-10, 8.411e-6, 273.15, 72.0};
	}
};

/// Dynamic viscosity mu(T) in Pa*s from Sutherland's law.
[[nodiscard]] BOIL_EXPORT double sutherland_viscosity(double temp_k, const GasProperties &gas) noexcept;

/// Hard-sphere molecular mean free path lambda in meters (returns +inf when rho <= 0).
[[nodiscard]] BOIL_EXPORT double mean_free_path(double rho, const GasProperties &gas) noexcept;

/// Knudsen number Kn = lambda / char_len (returns +inf when rho <= 0 or char_len <= 0).
[[nodiscard]] BOIL_EXPORT double knudsen_number(double rho, double char_len, const GasProperties &gas) noexcept;

/// Exact stagnation pressure coefficient C_p,max: subsonic isentropic (M <= 1) and overflow-safe
/// supersonic/hypersonic Rayleigh-Pitot formula (M > 1), accurate from M = 0 through M = 30+.
[[nodiscard]] BOIL_EXPORT double rayleigh_pitot_cp_max(double mach, double gamma) noexcept;

/// Compressible leeward base-suction pressure coefficient C_p,base <= 0, clamped to vacuum limit -2/(gamma*M^2).
[[nodiscard]] BOIL_EXPORT double leeward_base_suction_cp(double mach, double gamma) noexcept;

/// Flat-plate skin friction C_f combining Blasius laminar, Prandtl-Schlichting turbulent, and
/// adiabatic reference-temperature compressibility reduction.
[[nodiscard]] BOIL_EXPORT double compressible_skin_friction_cf(double reynolds, double mach, double gamma) noexcept;

/// Smooth bluff-body drag coefficient spanning Schiller-Naumann low-Re -> subsonic -> transonic
/// drag rise -> supersonic/hypersonic modified-Newtonian Rayleigh-Pitot + base suction -> rarefied
/// free-molecular Knudsen bridge. Returns 0.0 when cd_subsonic <= 0.0.
[[nodiscard]] BOIL_EXPORT double bluff_body_drag_coeff(
	double mach,
	double reynolds,
	double knudsen,
	double cd_subsonic,
	const GasProperties &gas) noexcept;

/// Geometric aerodynamic shielding / wake occlusion via a 5-ray upwind bundle cast from the target
/// body's projected cross-section against the broadphase/query engine, with exponential upwind
/// wake recovery toward 1.0 over distance.
/// Returns open fraction in [0, 1] (0 = fully shielded upwind, 1 = fully exposed to freestream).
[[nodiscard]] BOIL_EXPORT float evaluate_body_wake_occlusion(
	uint32_t target_slot,
	math::SimdVec3 flow_dir_world,
	const matter::BodyStore &bodies,
	const geom::ShapeStore &shapes,
	const spatial::SpaceBroadphase &broadphase) noexcept;

} // namespace boil::fluid

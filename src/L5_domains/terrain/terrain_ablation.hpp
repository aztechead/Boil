// Boil Physics Engine — Layer 5 Asteroid-Scale Kinetic Impact Ablation & Crust Ejecta
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/units.hpp>

#include "L1_substrate/math_simd.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L3_matter/space_coord.hpp"

#include <cstdint>
#include <span>

namespace boil::terrain {

/// Physical parameters governing Housen-Holsapple cratering and crust peel-off ejecta.
struct AblationConfig {
	double target_density_kg_m3 = 2700.0;        // Silicate rock
	double target_strength_pa = 1.0e6;           // Crust compressive strength
	double surface_gravity_m_s2 = units::kGravityEarth;
	double escape_velocity_m_s = 11186.0;        // Telemetry / ejecta speed ceiling
	double kinetic_coupling_efficiency = 0.15;   // Fraction of impact KE into ejecta (clamped <= 0.5)
	double peel_energy_threshold_j = 1.0e4;      // Below this: pure indentation with 0 ejecta
	uint32_t max_ejecta_per_impact = 24u;
	float min_chunk_radius_m = 0.25f;
	float max_chunk_radius_m = 250.0f;
};

/// Input state describing a kinetic impactor striking a planetary or terrain surface.
struct AblationInput {
	matter::SpacePos impact_world_pos = matter::SpacePos::origin();
	math::SimdDVec3 surface_normal = math::SimdDVec3::unit_y(); // Outward normal from planet/terrain
	math::SimdDVec3 impactor_velocity = math::SimdDVec3::zero();
	double impactor_mass_kg = 1.0;
	double impactor_radius_m = 0.5;
	MaterialId terrain_material = kDefaultMaterialId;
	uint64_t deterministic_seed = 0u;
};

/// Crater geometry and strict energy/momentum conservation totals returned by `evaluate_impact`.
struct AblationResult {
	double crater_radius_m = 0.0;
	double crater_depth_m = 0.0;
	double excavated_mass_kg = 0.0;
	double ejecta_total_mass_kg = 0.0;
	double ejecta_total_ke_j = 0.0;
	math::SimdDVec3 recoil_impulse_ns = math::SimdDVec3::zero(); // Exact -sum(m_k * v_k)
	uint32_t ejecta_count = 0u;
};

/// Stateless deterministic kinetic impact ablation & crust peel-off ejecta generator.
///
/// Scales continuously from a 400 m/s lander strike up to a 10 km, 20 km/s asteroid impact using
/// Housen-Holsapple (2011) gravity/strength crater pi-scaling and Maxwell Z-model launch curtains.
/// Guarantees `ejecta_total_ke_j <= clamp(kinetic_coupling_efficiency, 0, 0.5) * KE_impact` and
/// exact linear momentum balance `recoil_impulse_ns + sum(m_k * v_k) == 0`.
class KineticAblationModel {
public:
	/// Evaluates crater dimensions and populates up to `min(max_ejecta_per_impact, out_ejecta.size())`
	/// deterministic ejecta slabs positioned safely above the terrain surface.
	[[nodiscard]] static AblationResult evaluate_impact(
		const AblationConfig &cfg,
		const AblationInput &in,
		std::span<matter::EjectaSpawn> out_ejecta) noexcept;
};

} // namespace boil::terrain

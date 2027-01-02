// Boil Physics Engine — Layer 5 Multi-Body Thermal Conduction, Skid Heating & Solar Radiation
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/space_coord.hpp"

#include <boil/handles.hpp>
#include <boil/platform.hpp>

#include <cstddef>
#include <cstdint>

namespace boil::fields {

/// Thermal and solar-sail properties attached sparsely to a rigid body.
struct ThermalBodyDesc {
	BodyHandle body = BodyHandle::invalid();
	double heat_capacity_j_k = 5000.0;                           ///< Bulk heat capacity C = m * c_p (J/K).
	double emissivity = 0.85;                                    ///< Infrared emissivity [0..1].
	double absorptivity = 0.85;                                  ///< Solar absorptivity [0..1].
	double reflectivity = 0.0;                                   ///< Specular solar reflectivity [0..1].
	double radiative_area_m2 = 1.0;                              ///< Total radiating surface area (m^2); absorbed area uses A / 4.
	double sail_area_m2 = 0.0;                                   ///< > 0 enables solar radiation pressure thrust along sail normal.
	math::SimdVec3 sail_normal_local = math::SimdVec3::unit_y(); ///< Body-local sail surface normal.
	double conductivity_w_k = 0.0;                               ///< Effective conductance G (W/K) for contact/joint conduction.
	double temperature_k = 293.15;                               ///< Bulk body temperature (K).
	double skid_heating_fraction = 0.5;                          ///< Fraction of contact dissipated energy absorbed [0..1].
};

/// Point-source or infinite directional stellar radiation emitter.
struct RadiationStarDesc {
	matter::SpacePos position = matter::SpacePos::origin();
	double luminosity_w = 3.828e26;                              ///< Bolometric luminosity L (W): I(r) = L / (4 pi r^2).
	bool is_directional = false;                                 ///< True for constant irradiance along `direction_unit`.
	math::SimdDVec3 direction_unit = math::SimdDVec3(1.0, 0.0, 0.0); ///< Unit ray direction from star toward scene.
	double directional_irradiance_w_m2 = 1361.0;                 ///< Irradiance (W/m^2) when `is_directional == true` (1 AU).
};

/// Spherical eclipse umbra occluder (planet, moon, or station).
struct EclipseOccluderDesc {
	matter::SpacePos center = matter::SpacePos::origin();
	double radius_m = 0.0;
	BodyHandle owner_body = BodyHandle::invalid();
};

/// Explicit two-body thermal conduction link (joint or persistent contact).
struct ThermalLinkDesc {
	BodyHandle body_a = BodyHandle::invalid();
	BodyHandle body_b = BodyHandle::invalid();
	double conductance_w_k = 0.0;                                ///< Thermal conductance G (W/K).
};

/// Hermetically isolated L5 thermal & radiative solver supporting:
/// - Exact analytical two-node exponential thermal conduction (conserves C_a T_a + C_b T_b to ~1e-15)
/// - Frictional / skid heating deposit mirrored to BodyStore::surface_temps_k
/// - Exact ray-sphere umbra eclipse checks against registered occluders
/// - Solar irradiance heating + unconditional semi-implicit Stefan-Boltzmann cooling (T >= T_cmb)
/// - Exact photon-momentum solar radiation pressure thrust for reflective sails
/// Zero dormant overhead: returns immediately in a single branch when no bodies are registered.
class ThermalRadiationSolver {
public:
	static constexpr double kStefanBoltzmann = 5.670374419e-8;   ///< sigma (W / (m^2 * K^4)).
	static constexpr double kCmbTempK = 2.725;                   ///< Cosmic microwave background floor (K).

	ThermalRadiationSolver() noexcept = default;

	bool set_body(const ThermalBodyDesc &desc) noexcept;
	bool remove_body(BodyHandle body) noexcept;
	[[nodiscard]] bool has_body(BodyHandle body) const noexcept;
	[[nodiscard]] double get_temperature(BodyHandle body) const noexcept;

	bool add_star(const RadiationStarDesc &star) noexcept;
	bool add_occluder(const EclipseOccluderDesc &occluder) noexcept;
	bool add_thermal_link(const ThermalLinkDesc &link) noexcept;
	void clear() noexcept;

	[[nodiscard]] bool is_empty() const noexcept {
		return m_bodies.empty() && m_stars.empty() && m_occluders.empty() && m_links.empty();
	}
	[[nodiscard]] std::size_t body_count() const noexcept { return m_bodies.size(); }
	[[nodiscard]] std::span<const ThermalBodyDesc> bodies() const noexcept { return m_bodies.span(); }
	[[nodiscard]] std::span<ThermalBodyDesc> bodies_mut() noexcept { return m_bodies.span(); }
	[[nodiscard]] std::span<const RadiationStarDesc> stars() const noexcept { return m_stars.span(); }
	[[nodiscard]] std::span<const EclipseOccluderDesc> occluders() const noexcept { return m_occluders.span(); }
	[[nodiscard]] std::span<const ThermalLinkDesc> links() const noexcept { return m_links.span(); }
	[[nodiscard]] std::size_t star_count() const noexcept { return m_stars.size(); }
	[[nodiscard]] std::size_t occluder_count() const noexcept { return m_occluders.size(); }
	[[nodiscard]] std::size_t link_count() const noexcept { return m_links.size(); }

	/// Adds frac * dissipated_energy_j / C to the body's temperature and optionally mirrors to `bodies->surface_temps_k()`.
	void record_frictional_heat(
		BodyHandle body,
		double dissipated_energy_j,
		matter::BodyStore *bodies = nullptr) noexcept;

	/// Deposits frictional heat across a contacting pair, normalizing fractions so total absorption never exceeds 100%.
	void record_frictional_heat_pair(
		BodyHandle a,
		BodyHandle b,
		double dissipated_energy_j,
		matter::BodyStore *bodies = nullptr) noexcept;

	/// Applies exact two-node harmonic-mean contact conduction between two registered bodies with positive conductivity.
	void conduct_contact_pair(
		BodyHandle a,
		BodyHandle b,
		double dt,
		matter::BodyStore *bodies = nullptr) noexcept;

	/// Syncs occluders with a valid `owner_body` from `bodies`, swap-removing any whose owner is no longer alive.
	void sync_owned_occluders(const matter::BodyStore &bodies) noexcept;

	/// Exact ray-sphere umbra test from `pos` toward `star` against all registered occluders.
	/// When `bodies` is supplied, owned occluders use live body positions without mutating solver state.
	[[nodiscard]] bool is_in_eclipse(
		const matter::SpacePos &pos,
		const RadiationStarDesc &star,
		const matter::BodyStore *bodies = nullptr) const noexcept;

	/// Advances conduction links, irradiance heating, blackbody cooling, solar-sail thrust, and syncs surface temperatures.
	void step_and_apply(matter::BodyStore &bodies, double dt) noexcept;

private:
	[[nodiscard]] std::size_t find_body_index(BodyHandle body) const noexcept;
	[[nodiscard]] bool is_in_eclipse_impl(
		const matter::SpacePos &pos,
		const RadiationStarDesc &star,
		BodyHandle ignore_owner,
		const matter::BodyStore *bodies = nullptr) const noexcept;

	core::AlignedBuffer<ThermalBodyDesc, BOIL_SIMD_ALIGN> m_bodies;
	core::AlignedBuffer<RadiationStarDesc, BOIL_SIMD_ALIGN> m_stars;
	core::AlignedBuffer<EclipseOccluderDesc, BOIL_SIMD_ALIGN> m_occluders;
	core::AlignedBuffer<ThermalLinkDesc, BOIL_SIMD_ALIGN> m_links;
};

} // namespace boil::fields

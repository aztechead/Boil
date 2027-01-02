// Boil Physics Engine — Layer 5 Electromagnetism Field & Particle/Dipole Solver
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

/// Electromagnetic properties attached sparsely to a rigid body.
struct EmBodyDesc {
	BodyHandle body = BodyHandle::invalid();
	double charge_c = 0.0;                                         ///< Electric charge q (Coulombs).
	math::SimdVec3 magnetic_dipole_local = math::SimdVec3::zero(); ///< Magnetic dipole moment m (A*m^2) in body-local frame.
	double eddy_conductivity = 0.0;                                ///< Effective eddy-current braking coefficient k_eddy (N*s/(m*T^2)).
};

/// Uniform or finite-sphere electromagnetic field region.
struct EmFieldRegion {
	matter::SpacePos center = matter::SpacePos::origin();
	double radius_m = 0.0;                                         ///< <= 0 means infinite uniform field.
	math::SimdDVec3 electric_e = math::SimdDVec3::zero();          ///< Electric field E (V/m).
	math::SimdDVec3 magnetic_b = math::SimdDVec3::zero();          ///< Magnetic flux density B (Tesla).
	bool active = true;
};

/// Hermetically isolated L5 electromagnetic solver supporting:
/// - Uniform and spherical E/B field regions
/// - Coulomb E-fields and magnetic dipole B-fields from registered bodies
/// - Exact energy-conserving Boris pusher for Lorentz q(E + v x B) motion
/// - Magnetic dipole torque (tau = m x B) and exact Newton-3rd-law dipole-dipole forces
/// - Strictly dissipative exponential eddy-current braking perpendicular to B
/// Zero dormant overhead: returns immediately in a single branch when no bodies are registered.
class EmSolver {
public:
	static constexpr double kCoulombConstant = 8.9875517923e9;     ///< 1 / (4 pi eps_0) (N*m^2/C^2).
	static constexpr double kMu0Over4Pi = 1.0e-7;                  ///< mu_0 / (4 pi) (N/A^2).
	static constexpr double kDefaultSofteningM = 1.0e-4;           ///< Plummer softening length (m).

	EmSolver() noexcept = default;

	bool set_body(const EmBodyDesc &desc) noexcept;
	bool remove_body(BodyHandle body) noexcept;
	bool add_field_region(const EmFieldRegion &region) noexcept;
	void set_softening(double eps_m) noexcept;
	void clear() noexcept;

	[[nodiscard]] bool is_empty() const noexcept { return m_bodies.empty() && m_regions.empty(); }
	[[nodiscard]] std::size_t body_count() const noexcept { return m_bodies.size(); }
	[[nodiscard]] std::size_t region_count() const noexcept { return m_regions.size(); }
	[[nodiscard]] std::span<const EmBodyDesc> bodies() const noexcept { return m_bodies.span(); }
	[[nodiscard]] std::span<const EmFieldRegion> regions() const noexcept { return m_regions.span(); }
	[[nodiscard]] double softening() const noexcept { return m_softening_m; }

	/// Sums active field regions plus softened Coulomb E and magnetic dipole B from registered bodies.
	void sample_field(
		const matter::SpacePos &pos,
		BodyHandle ignore_body,
		math::SimdDVec3 &out_e,
		math::SimdDVec3 &out_b,
		const matter::BodyStore *bodies = nullptr) const noexcept;

	/// Advances Lorentz velocities (Newtonian or relativistic Boris pusher), passive eddy braking,
	/// dipole torques, and dipole-dipole forces, waking affected sleeping dynamic bodies.
	void step_and_apply(
		matter::BodyStore &bodies,
		double dt,
		bool enable_relativity = false,
		double speed_of_light = units::kSpeedOfLight) noexcept;

private:
	[[nodiscard]] std::size_t find_body_index(BodyHandle body) const noexcept;

	core::AlignedBuffer<EmBodyDesc, BOIL_SIMD_ALIGN> m_bodies;
	core::AlignedBuffer<EmFieldRegion, BOIL_SIMD_ALIGN> m_regions;
	double m_softening_m = kDefaultSofteningM;
};

} // namespace boil::fields

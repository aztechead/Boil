// Boil Physics Engine — Layer 3 Cosmic & Planetary Gravity Field
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L3_matter/space_coord.hpp"

#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <cstddef>
#include <cstdint>

namespace boil::matter {

/// Extended spherical or softened point-mass gravitational source (ORB-01..06, ORB-12..13).
struct GravitySource {
	SpacePos center = SpacePos::origin();
	double mu_gm = 0.0;          // Standard gravitational parameter G * M (m^3 / s^2)
	double surface_radius = 0.0; // Uniform-density sphere radius R (m); 0 = point source
	double softening = 0.0;      // Plummer softening length eps (m)
	bool active = true;
};

/// State pair for symplectic Velocity-Verlet orbital integration.
struct OrbitalState {
	SpacePos position = SpacePos::origin();
	math::SimdDVec3 velocity = math::SimdDVec3::zero();
};

/// Pluggable gravity field supporting uniform gravity plus multiple extended spherical sources.
class GravityField {
public:
	GravityField() noexcept = default;

	void set_uniform_gravity(math::SimdDVec3 g_vec) noexcept { m_uniform_gravity = g_vec; }
	[[nodiscard]] math::SimdDVec3 uniform_gravity() const noexcept { return m_uniform_gravity; }

	[[nodiscard]] ErrorCode try_reserve_sources(std::size_t capacity) noexcept;
	[[nodiscard]] Result<uint32_t> add_source(const GravitySource &source) noexcept;
	[[nodiscard]] Result<void> set_source(uint32_t index, const GravitySource &source) noexcept;
	[[nodiscard]] Result<void> set_source_center(uint32_t id, const SpacePos &center) noexcept;
	[[nodiscard]] Result<void> set_source_active(uint32_t index, bool active) noexcept;
	[[nodiscard]] Result<GravitySource> source(uint32_t index) const noexcept;
	[[nodiscard]] uint32_t source_count() const noexcept { return static_cast<uint32_t>(m_sources.size()); }
	void clear_sources() noexcept { m_sources.clear(); }

	/// Total gravitational acceleration at `pos` (superposition of uniform + active sources, ORB-01/03/04/05).
	[[nodiscard]] math::SimdDVec3 acceleration_at(const SpacePos &pos) const noexcept;

	/// Total gravitational potential phi(pos) such that -grad(phi) == acceleration_at(pos) (ORB-02).
	[[nodiscard]] double potential_at(const SpacePos &pos) const noexcept;

	/// Cancellation-free tidal acceleration difference `a(pos_b) - a(pos_a)` (ORB-12).
	/// Uses exact algebraic difference `r_b^2 - r_a^2 = d . (2 r + d)` to preserve precision when `|d| << |r|`.
	[[nodiscard]] math::SimdDVec3 tidal_acceleration_diff(
		const SpacePos &pos_a, const SpacePos &pos_b) const noexcept;

	/// Total gravity-gradient torque `sum_i (3 mu_i / r_i^3) r_hat_i x (I r_hat_i)` in world basis (ORB-13).
	/// `inertia_diag_local` gives principal moments (Ixx, Iyy, Izz) in the body's local frame.
	[[nodiscard]] math::SimdDVec3 gravity_gradient_torque(
		const SpacePos &body_pos,
		const math::DQuat &body_orientation,
		math::SimdDVec3 inertia_diag_local) const noexcept;

	/// Single-source gravity-gradient torque helper in world basis (ORB-13).
	[[nodiscard]] static math::SimdDVec3 compute_gravity_gradient_torque(
		math::SimdDVec3 r_vec,
		double mu_gm,
		const math::DQuat &body_orientation,
		math::SimdDVec3 inertia_diag_local) noexcept;

	/// Specific Keplerian orbital energy `epsilon = 0.5 * v^2 - mu / r` (ORB-07).
	[[nodiscard]] static double specific_orbital_energy(double r, double v, double mu_gm) noexcept;

	/// Circular orbital speed `v_c = sqrt(mu / r)` (ORB-08).
	[[nodiscard]] static double circular_orbital_speed(double r, double mu_gm) noexcept;

	/// Escape speed `v_esc = sqrt(2 * mu / r)` (ORB-09).
	[[nodiscard]] static double escape_speed(double r, double mu_gm) noexcept;

	/// Symplectic Kick-Drift-Kick Velocity-Verlet orbital integration step (with optional cached substeps).
	void step_orbital_verlet(OrbitalState &io_state, double dt, uint32_t substeps = 1u) const noexcept;

private:
	[[nodiscard]] static bool validate_source(const GravitySource &source) noexcept;
	[[nodiscard]] static math::SimdDVec3 source_acceleration(
		const GravitySource &src, const SpacePos &pos) noexcept;
	[[nodiscard]] static double source_potential(
		const GravitySource &src, const SpacePos &pos) noexcept;
	[[nodiscard]] static math::SimdDVec3 source_tidal_diff(
		const GravitySource &src, const SpacePos &pos_a, const SpacePos &pos_b) noexcept;

	math::SimdDVec3 m_uniform_gravity = math::SimdDVec3::zero();
	core::AlignedBuffer<GravitySource, BOIL_SIMD_ALIGN> m_sources;
};

} // namespace boil::matter

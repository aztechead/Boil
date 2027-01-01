// Boil Physics Engine — Layer 5 Continuum Neo-Hookean / Von Mises Elastoplastic FEM Solid Solver
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L3_matter/space_coord.hpp"

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::soft {

/// Isotropic continuum material properties for Stable Neo-Hookean + optional Von Mises plasticity.
struct FemMaterialDesc {
	float youngs_modulus_pa = 2.0e6f;   // E (Pa)
	float poissons_ratio = 0.30f;       // nu in [0.0, 0.48]
	float density_kg_m3 = 2700.0f;      // rho (kg/m^3)
	float yield_stress_pa = 0.0f;       // 0.0f = hyperelastic; > 0.0f = Von Mises elastoplastic
	float hardening_modulus = 0.1f;     // isotropic hardening fraction [0..1]
	float damping = 0.04f;              // strain-rate damping ratio
	float max_plastic_strain = 0.45f;   // stability cap on accumulated plastic strain
};

/// Solver stepping and floor contact configuration.
struct FemSolidConfig {
	uint32_t substeps = 8u;
	float floor_y = 0.0f;
	bool has_floor = false;
	float floor_friction = 0.6f;
	float floor_restitution = 0.05f;
	math::SimdVec3 gravity = math::SimdVec3(0.0f, -9.80665f, 0.0f);
};

/// Local-space axis-aligned bounding box of a FEM solid.
struct FemBounds {
	math::SimdVec3 min_pt = math::SimdVec3::zero();
	math::SimdVec3 max_pt = math::SimdVec3::zero();
	bool valid = false;
};

/// Tetrahedral element state with plasticized inverse rest shape and warm-started polar rotation.
struct FemTet {
	uint32_t v0 = 0u;
	uint32_t v1 = 0u;
	uint32_t v2 = 0u;
	uint32_t v3 = 0u;
	float rest_volume = 0.0f;
	float h_min = 0.0f;
	float plastic_strain = 0.0f;
	float dm_inv[9] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f}; // column-major
	float rot_q[4] = {0.0f, 0.0f, 0.0f, 1.0f}; // (x, y, z, w) polar rotation warm start
};

/// Outward-oriented exterior boundary triangle of a tetrahedral FEM solid.
struct FemSurfaceTri {
	uint32_t v0 = 0u;
	uint32_t v1 = 0u;
	uint32_t v2 = 0u;
};

/// Standalone continuum tetrahedral FEM solver using singularity-free Stable Neo-Hookean elasticity
/// (Smith et al. 2018) with optional Von Mises J2 return-mapping plasticity and Big-World origin anchoring.
class BOIL_EXPORT FemSolidSim {
public:
	FemSolidSim() noexcept = default;
	~FemSolidSim() noexcept = default;
	FemSolidSim(const FemSolidSim &) = delete;
	FemSolidSim &operator=(const FemSolidSim &) = delete;
	FemSolidSim(FemSolidSim &&other) noexcept = default;
	FemSolidSim &operator=(FemSolidSim &&other) noexcept = default;

	void clear() noexcept;
	void set_config(const FemSolidConfig &cfg) noexcept { m_config = cfg; }
	[[nodiscard]] const FemSolidConfig &config() const noexcept { return m_config; }
	void set_origin(const matter::SpacePos &origin) noexcept { m_origin = origin; }
	[[nodiscard]] const matter::SpacePos &origin() const noexcept { return m_origin; }
	void set_material(const FemMaterialDesc &mat) noexcept;
	[[nodiscard]] const FemMaterialDesc &material() const noexcept { return m_material; }

	/// Builds a crack-free alternating-parity 5-tet box mesh centered at local (0,0,0) anchored at `origin`.
	[[nodiscard]] Result<void> build_box_grid(
		const matter::SpacePos &origin,
		uint32_t nx,
		uint32_t ny,
		uint32_t nz,
		math::SimdVec3 half_extents,
		const FemMaterialDesc &mat,
		bool pin_min_x = false) noexcept;

	[[nodiscard]] Result<uint32_t> add_vertex(
		math::SimdVec3 local_pos,
		float mass = 0.0f,
		math::SimdVec3 initial_vel = math::SimdVec3::zero()) noexcept;

	/// Adds a tetrahedron, flipping orientation if needed so rest volume V0 > 0.
	[[nodiscard]] Result<uint32_t> add_tet(
		uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) noexcept;

	bool pin_vertex(uint32_t vertex) noexcept;

	/// Distributes `impulse` across dynamic vertices inside the local-space sphere (momentum-conserving).
	uint32_t apply_impulse_sphere(
		math::SimdVec3 local_center,
		float radius,
		math::SimdVec3 impulse) noexcept;

	/// Performs two-way impulse & optional positional separation coupling against a rigid sphere in local space.
	uint32_t collide_sphere(
		math::SimdVec3 local_center,
		float radius,
		math::SimdVec3 sphere_vel,
		float restitution,
		math::SimdVec3 &out_impulse_on_sphere,
		float sphere_inv_mass = 0.0f,
		math::SimdVec3 *out_pos_corr_on_sphere = nullptr) noexcept;

	/// Advances the FEM simulation by `dt` seconds using substepped symplectic integration.
	[[nodiscard]] Result<void> step(float dt) noexcept;

	[[nodiscard]] uint32_t vertex_count() const noexcept { return static_cast<uint32_t>(m_pos_x.size()); }
	[[nodiscard]] uint32_t tet_count() const noexcept { return static_cast<uint32_t>(m_tets.size()); }
	[[nodiscard]] uint32_t surface_tri_count() const noexcept { return static_cast<uint32_t>(m_surface_tris.size()); }
	[[nodiscard]] uint64_t topology_revision() const noexcept { return m_topology_rev; }
	void ensure_surface_tris() noexcept { if (m_surface_dirty) rebuild_surface_tris(); }
	[[nodiscard]] std::span<const FemSurfaceTri> surface_tris() const noexcept { return m_surface_tris.span(); }

	[[nodiscard]] std::span<const float> pos_x() const noexcept { return m_pos_x.span(); }
	[[nodiscard]] std::span<const float> pos_y() const noexcept { return m_pos_y.span(); }
	[[nodiscard]] std::span<const float> pos_z() const noexcept { return m_pos_z.span(); }
	[[nodiscard]] std::span<const float> vel_x() const noexcept { return m_vel_x.span(); }
	[[nodiscard]] std::span<const float> vel_y() const noexcept { return m_vel_y.span(); }
	[[nodiscard]] std::span<const float> vel_z() const noexcept { return m_vel_z.span(); }
	[[nodiscard]] std::span<const float> inv_masses() const noexcept { return m_inv_mass.span(); }
	[[nodiscard]] std::span<const FemTet> tets() const noexcept { return m_tets.span(); }
	[[nodiscard]] std::span<float> pos_x_mut() noexcept { return m_pos_x.span(); }
	[[nodiscard]] std::span<float> pos_y_mut() noexcept { return m_pos_y.span(); }
	[[nodiscard]] std::span<float> pos_z_mut() noexcept { return m_pos_z.span(); }
	[[nodiscard]] std::span<float> vel_x_mut() noexcept { return m_vel_x.span(); }
	[[nodiscard]] std::span<float> vel_y_mut() noexcept { return m_vel_y.span(); }
	[[nodiscard]] std::span<float> vel_z_mut() noexcept { return m_vel_z.span(); }
	[[nodiscard]] std::span<float> inv_masses_mut() noexcept { return m_inv_mass.span(); }
	[[nodiscard]] std::span<FemTet> tets_mut() noexcept { return m_tets.span(); }
	void mark_surface_dirty() noexcept { m_surface_dirty = true; }

	[[nodiscard]] math::SimdVec3 vertex_pos(uint32_t v) const noexcept {
		return math::SimdVec3(m_pos_x[v], m_pos_y[v], m_pos_z[v]);
	}
	[[nodiscard]] math::SimdVec3 vertex_vel(uint32_t v) const noexcept {
		return math::SimdVec3(m_vel_x[v], m_vel_y[v], m_vel_z[v]);
	}
	[[nodiscard]] float max_plastic_strain() const noexcept;
	[[nodiscard]] float mean_plastic_strain() const noexcept;
	[[nodiscard]] float elastic_energy_j() const noexcept;
	[[nodiscard]] FemBounds bounds() const noexcept;
	[[nodiscard]] bool all_finite() const noexcept;

private:
	void step_substep(float dt_sub) noexcept;
	void rebuild_surface_tris() noexcept;
	void compute_lame_params(float &out_mu, float &out_lambda_phys, float &out_lambda_snh) const noexcept;
	[[nodiscard]] math::SimdVec3 vertex_pos_fast(uint32_t v) const noexcept {
		return math::SimdVec3(m_pos_x[v], m_pos_y[v], m_pos_z[v]);
	}
	[[nodiscard]] math::SimdVec3 vertex_vel_fast(uint32_t v) const noexcept {
		return math::SimdVec3(m_vel_x[v], m_vel_y[v], m_vel_z[v]);
	}

	core::AlignedBuffer<float, 64> m_pos_x, m_pos_y, m_pos_z;
	core::AlignedBuffer<float, 64> m_vel_x, m_vel_y, m_vel_z;
	core::AlignedBuffer<float, 64> m_inv_mass;
	core::AlignedBuffer<float, 64> m_force_x, m_force_y, m_force_z;
	core::AlignedBuffer<FemTet, 16> m_tets;
	core::AlignedBuffer<FemSurfaceTri, 16> m_surface_tris;
	uint64_t m_topology_rev = 0u;
	bool m_surface_dirty = false;

	FemSolidConfig m_config{};
	FemMaterialDesc m_material{};
	matter::SpacePos m_origin = matter::SpacePos::origin();
};

} // namespace boil::soft

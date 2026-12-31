// Boil Physics Engine — Layer 5A Flat SoA Warm-Started PGS/TGS Contact Solver
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>

#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L3_matter/space_coord.hpp"
#include "L4_spatial/spatial_types.hpp"
#include "L5_domains/rigid/large_island_splitter.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace boil::rigid {

/// Tuning knobs for ContactSolver compilation, velocity solving, and position projection.
struct ContactSolverConfig {
	float restitution_velocity_threshold = 1.0f; ///< Below this closing speed (m/s), restitution is gated off (CNT-16/22)
	uint32_t parallel_threshold = 128u;          ///< Minimum compiled manifold count before graph-coloring dispatch
	float twist_friction_scale = 1.0f;           ///< Multiplier for optional manifold twist friction (0 disables)
	float penetration_slop = 0.01f;              ///< Allowed overlap (m) before position correction activates
	float position_baumgarte = 0.25f;            ///< Fraction of excess overlap resolved per position iteration
	float max_position_correction = 0.2f;        ///< Clamp (m) on single-point overlap correction per iteration
};

/// Precompiled per-point contact constraint term using cached world_inv_inertia.
struct alignas(16) CompiledContactPoint {
	math::SimdVec3 r_a = math::SimdVec3::zero();
	math::SimdVec3 r_b = math::SimdVec3::zero();
	math::SimdVec3 r_a_local = math::SimdVec3::zero();
	math::SimdVec3 r_b_local = math::SimdVec3::zero();
	math::SimdVec3 r_a_cross_n = math::SimdVec3::zero();
	math::SimdVec3 r_b_cross_n = math::SimdVec3::zero();
	math::SimdVec3 inv_i_a_rn = math::SimdVec3::zero();
	math::SimdVec3 inv_i_b_rn = math::SimdVec3::zero();
	float inv_k_n = 0.0f;
	float restitution_bias = 0.0f;
	float normal_impulse = 0.0f;
	float initial_vn = 0.0f;
	float pen_offset = 0.0f;
	float _pad0 = 0.0f;
	float _pad1 = 0.0f;
	float _pad2 = 0.0f;
};

/// Flat fixed-stride compiled manifold with orthonormal tangent basis and shared 2-axis Coulomb friction.
struct alignas(16) CompiledContactConstraint {
	static constexpr uint32_t kMaxPoints = spatial::ContactManifold::kMaxPoints;

	uint32_t manifold_index = 0u;
	uint32_t local_a = kInvalidIndex;
	uint32_t local_b = kInvalidIndex;
	uint32_t point_count = 0u;

	math::SimdVec3 normal = math::SimdVec3::unit_y(); // unit A -> B
	math::SimdVec3 tangent1 = math::SimdVec3::unit_x();
	math::SimdVec3 tangent2 = math::SimdVec3::unit_z();
	math::SimdVec3 friction_anchor_a = math::SimdVec3::zero();
	math::SimdVec3 friction_anchor_b = math::SimdVec3::zero();
	math::SimdVec3 friction_point = math::SimdVec3::zero(); // relative to island origin

	math::SimdVec3 ra_cross_t1 = math::SimdVec3::zero();
	math::SimdVec3 rb_cross_t1 = math::SimdVec3::zero();
	math::SimdVec3 ra_cross_t2 = math::SimdVec3::zero();
	math::SimdVec3 rb_cross_t2 = math::SimdVec3::zero();
	math::SimdVec3 inv_i_a_rt1 = math::SimdVec3::zero();
	math::SimdVec3 inv_i_b_rt1 = math::SimdVec3::zero();
	math::SimdVec3 inv_i_a_rt2 = math::SimdVec3::zero();
	math::SimdVec3 inv_i_b_rt2 = math::SimdVec3::zero();
	math::SimdVec3 inv_i_a_n = math::SimdVec3::zero();
	math::SimdVec3 inv_i_b_n = math::SimdVec3::zero();

	// Inverse 2x2 effective mass matrix for isotropic Coulomb tangent impulse solve.
	float k_t_inv_00 = 0.0f;
	float k_t_inv_01 = 0.0f;
	float k_t_inv_11 = 0.0f;
	float inv_k_twist = 0.0f;

	float tangent1_impulse = 0.0f;
	float tangent2_impulse = 0.0f;
	float twist_impulse = 0.0f;
	float friction_static = 0.5f;
	float friction_kinetic = 0.45f;
	float restitution = 0.0f;
	float restitution_threshold = 1.0f;
	float twist_radius = 0.0f;
	float footprint_radius = 0.1f;
	uint8_t a_dynamic = 0u;
	uint8_t b_dynamic = 0u;
	uint16_t _pad = 0u;

	CompiledContactPoint points[kMaxPoints] = {};
};

/// Flat SoA warm-started PGS/TGS contact solver operating directly on LocalSolverBody and ContactManifold spans.
/// Uses cached world_inv_inertia with zero virtual/function-pointer dispatch tables.
class ContactSolver {
public:
	ContactSolver() noexcept = default;

	/// Helper to compute and cache body.world_inv_inertia = R * diag(inv_inertia_diag) * R^T.
	static void update_world_inv_inertia(matter::LocalSolverBody &body) noexcept;

	/// Compiles contact manifolds into flat fixed-stride solver constraints.
	/// `manifold.slot_a/b` must index directly into `bodies`.
	void compile(
		std::span<const matter::LocalSolverBody> bodies,
		std::span<const spatial::ContactManifold> manifolds,
		std::vector<CompiledContactConstraint> &out_compiled,
		const matter::SpacePos &island_origin = matter::SpacePos::origin(),
		const ContactSolverConfig &config = ContactSolverConfig{}) const noexcept;

	/// Applies warm-start normal and tangent impulses stored in `compiled` directly to `bodies`.
	void warm_start(
		std::span<matter::LocalSolverBody> bodies,
		std::span<const CompiledContactConstraint> compiled) const noexcept;

	/// Runs warm-started PGS velocity iterations. Uses LargeIslandSplitter + JobScheduler when
	/// `compiled.size() >= parallel_threshold` and `scheduler != nullptr`.
	void solve_velocity(
		std::span<matter::LocalSolverBody> bodies,
		std::span<CompiledContactConstraint> compiled,
		uint32_t iterations,
		LargeIslandSplitter *splitter = nullptr,
		substrate::JobScheduler *scheduler = nullptr,
		uint32_t parallel_threshold = 128u) noexcept;

	/// Resolves penetration overlap directly on body pos/rot without injecting rebound velocity (CNT-16).
	/// Uses each body's cached world_inv_inertia without recomputing inertia tensors per iteration.
	void solve_position(
		std::span<matter::LocalSolverBody> bodies,
		std::span<const CompiledContactConstraint> compiled,
		uint32_t iterations,
		float penetration_slop = 0.01f,
		float baumgarte = 0.25f,
		float max_corr = 0.2f) const noexcept;

	/// Copies solved impulses back into `manifolds` (for ManifoldCache warm starting) and emits
	/// ImpactEvents whenever impact kinetic energy exceeds `impact_energy_threshold`.
	void write_back_impulses_and_impacts(
		std::span<const matter::LocalSolverBody> bodies,
		std::span<spatial::ContactManifold> manifolds,
		std::span<const CompiledContactConstraint> compiled,
		float impact_energy_threshold,
		std::vector<matter::ImpactEvent> &out_impacts,
		const matter::SpacePos &island_origin = matter::SpacePos::origin()) const noexcept;

private:
	static void solve_constraint_velocity(
		std::span<matter::LocalSolverBody> bodies,
		CompiledContactConstraint &c) noexcept;

	std::vector<LargeIslandSplitter::EdgeRef> m_edge_scratch;
	LargeIslandSplitter m_internal_splitter;
};

} // namespace boil::rigid

// Boil Physics Engine — Layer 5A Flat SoA Warm-Started PGS/TGS Contact Solver
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L3_matter/space_coord.hpp"
#include "L4_spatial/spatial_types.hpp"
#include "L5_domains/rigid/contact_shock_prop.hpp"
#include "L5_domains/rigid/contact_solver_simd.hpp"
#include "L5_domains/rigid/contact_sort_color.hpp"
#include "L5_domains/rigid/large_island_splitter.hpp"

#include <array>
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
	float position_baumgarte = 0.35f;            ///< Fraction of excess overlap resolved per position iteration
	float max_position_correction = 0.35f;       ///< Clamp (m) on single-point overlap correction per iteration
};

/// Cold per-manifold data used exclusively during position projection and impulse/impact writeback.
/// Stored separately on ContactSolver so the hot velocity loop streams only 320 B per manifold.
struct alignas(16) CompiledContactCold {
	static constexpr uint32_t kMaxPoints = spatial::ContactManifold::kMaxPoints;

	float r_a_local[kMaxPoints][3] = {};
	float r_b_local[kMaxPoints][3] = {};
	float pen_offset[kMaxPoints] = {};

	float normal[3] = {0.0f, 1.0f, 0.0f};
	uint32_t manifold_index = 0u;

	uint32_t local_a = kInvalidIndex;
	uint32_t local_b = kInvalidIndex;
	uint32_t point_count = 0u;
	uint8_t a_dynamic = 0u;
	uint8_t b_dynamic = 0u;
	uint8_t is_new_mask = 0u; // bit i == 1 when point i started with zero warm-start impulse
	uint8_t _pad = 0u;

	float initial_vn[kMaxPoints] = {};

	float friction_point[3] = {}; // relative to island origin
	float footprint_radius = 0.1f;

	float restitution = 0.0f;
	float restitution_threshold = 1.0f;
	float initial_vt1 = 0.0f;
	float initial_vt2 = 0.0f;
};
static_assert(sizeof(CompiledContactCold) == 192u);

/// Hot velocity-only compiled manifold (320 B, packed 16 B rows for single-cycle NEON loads).
/// Exploits the exact orthonormal basis (n, t1, t2) with t2 = n x t1:
///   r_a_i x n = alpha1[i] * t1 + alpha2[i] * t2   (alpha1 = dot(r_a_i, t2), alpha2 = -dot(r_a_i, t1))
///   r_b_i x n = beta1[i]  * t1 + beta2[i]  * t2   (beta1  = dot(r_b_i, t2), beta2  = -dot(r_b_i, t1))
///   u_a1 = invI_a * t1, u_a2 = invI_a * t2, u_an = invI_a * n (same for b)
struct alignas(16) CompiledContactConstraint {
	static constexpr uint32_t kMaxPoints = spatial::ContactManifold::kMaxPoints;

	uint32_t local_a = kInvalidIndex;
	uint32_t local_b = kInvalidIndex;
	uint32_t point_count = 0u;
	uint8_t a_dynamic = 0u;
	uint8_t b_dynamic = 0u;
	uint8_t is_new_mask = 0u; // bit i == 1 when point i started with zero warm-start impulse
	uint8_t _pad = 0u;

	float normal[3] = {0.0f, 1.0f, 0.0f};
	float k_t_inv_00 = 0.0f;
	float tangent1[3] = {1.0f, 0.0f, 0.0f};
	float k_t_inv_01 = 0.0f;
	float tangent2[3] = {0.0f, 0.0f, 1.0f};
	float k_t_inv_11 = 0.0f;

	float u_an[3] = {};
	float inv_k_twist = 0.0f;
	float u_bn[3] = {};
	float twist_radius = 0.0f;
	float u_a1[3] = {};
	float tangent1_impulse = 0.0f;
	float u_a2[3] = {};
	float tangent2_impulse = 0.0f;
	float u_b1[3] = {};
	float twist_impulse = 0.0f;
	float u_b2[3] = {};
	float friction_static = 0.5f;

	float s_an = 0.0f;
	float s_bn = 0.0f;
	float friction_kinetic = 0.45f;
	uint32_t cold_index = 0u;

	float alpha1[kMaxPoints] = {};
	float alpha2[kMaxPoints] = {};
	float beta1[kMaxPoints] = {};
	float beta2[kMaxPoints] = {};
	float inv_k_n[kMaxPoints] = {};
	float restitution_bias[kMaxPoints] = {};
	float normal_impulse[kMaxPoints] = {};

	float friction_rolling = 0.0f;
	float friction_spin = 0.0f;
	float spin_mass = 0.0f;
	float roll_mass_1 = 0.0f;
	float roll_mass_2 = 0.0f;
	float lambda_spin = 0.0f;
	float lambda_roll_1 = 0.0f;
	float lambda_roll_2 = 0.0f;
};
static_assert(sizeof(CompiledContactConstraint) == 320u);

/// Per-contact-point solved telemetry emitted when an output buffer is supplied to write_back_impulses_and_impacts().
struct SolvedContactRecord {
	uint32_t slot_a = kInvalidIndex;
	uint32_t slot_b = kInvalidIndex;
	SubShapeId sub_shape_a = SubShapeId::empty();
	SubShapeId sub_shape_b = SubShapeId::empty();
	MaterialId material_a = kDefaultMaterialId;
	MaterialId material_b = kDefaultMaterialId;
	matter::SpacePos world_point = matter::SpacePos::origin();
	math::SimdVec3 world_normal = math::SimdVec3::unit_y();
	math::SimdVec3 impulse_vec = math::SimdVec3::zero();
	float normal_impulse = 0.0f;
	float tangent_impulse = 0.0f;
	float dissipated_energy_j = 0.0f;
	float penetration_depth = 0.0f;
	float closing_speed = 0.0f;
	float post_closing_speed = 0.0f;
	bool is_new = false;
	uint8_t point_idx = 0u;
};

/// Flat SoA warm-started PGS/TGS contact solver operating directly on LocalSolverBody and ContactManifold spans.
/// Uses cached world_inv_inertia with zero virtual/function-pointer dispatch tables.
class ContactSolver {
public:
	ContactSolver() noexcept = default;

	/// Helper to compute and cache body.world_inv_inertia = R * diag(inv_inertia_diag) * R^T.
	static void update_world_inv_inertia(matter::LocalSolverBody &body) noexcept;

	/// Compiles contact manifolds into flat fixed-stride hot constraints + parallel cold array.
	/// `manifold.slot_a/b` must index directly into `bodies`.
	void compile(
		std::span<const matter::LocalSolverBody> bodies,
		std::span<const spatial::ContactManifold> manifolds,
		std::vector<CompiledContactConstraint> &out_compiled,
		const matter::SpacePos &island_origin = matter::SpacePos::origin(),
		const ContactSolverConfig &config = ContactSolverConfig{}) const noexcept;

	/// Parallel overload of compile(); dispatches via JobScheduler when manifolds.size() >= parallel_threshold.
	/// When parallel, builds bottom-up keys via O(N) radix sort, colors via LargeIslandSplitter,
	/// and compiles directly into final color-batched order (eliminating hot/cold permute & scatter).
	void compile(
		std::span<const matter::LocalSolverBody> bodies,
		std::span<const spatial::ContactManifold> manifolds,
		std::vector<CompiledContactConstraint> &out_compiled,
		const matter::SpacePos &island_origin,
		const ContactSolverConfig &config,
		substrate::JobScheduler *scheduler,
		uint32_t parallel_threshold = 128u,
		LargeIslandSplitter *splitter = nullptr) const noexcept;

	/// Applies warm-start normal and tangent impulses stored in `compiled` directly to `bodies`.
	void warm_start(
		std::span<matter::LocalSolverBody> bodies,
		std::span<const CompiledContactConstraint> compiled) const noexcept;

	/// Runs warm-started PGS velocity iterations. Uses LargeIslandSplitter + 4-wide NEON AoSoA
	/// bundles inside a single persistent JobScheduler worker team when
	/// `compiled.size() >= parallel_threshold` and `scheduler != nullptr`.
	/// When `fused_warm_start` is true, Color Pass 0 applies warm-start impulses in parallel.
	void solve_velocity(
		std::span<matter::LocalSolverBody> bodies,
		std::span<CompiledContactConstraint> compiled,
		uint32_t iterations,
		LargeIslandSplitter *splitter = nullptr,
		substrate::JobScheduler *scheduler = nullptr,
		uint32_t parallel_threshold = 128u,
		substrate::JobTier tier = substrate::JobTier::Performance,
		bool fused_warm_start = false) noexcept;

	/// Resolves penetration overlap directly on body pos/rot without injecting rebound velocity (CNT-16).
	/// Uses fast linearized small-angle quaternion updates and cached cold contact data.
	void solve_position(
		std::span<matter::LocalSolverBody> bodies,
		std::span<const CompiledContactConstraint> compiled,
		uint32_t iterations,
		float penetration_slop = 0.01f,
		float baumgarte = 0.35f,
		float max_corr = 0.35f) const noexcept;

	/// Parallel overload of solve_position(); reuses color batches built in solve_velocity when valid.
	void solve_position(
		std::span<matter::LocalSolverBody> bodies,
		std::span<const CompiledContactConstraint> compiled,
		uint32_t iterations,
		float penetration_slop,
		float baumgarte,
		float max_corr,
		LargeIslandSplitter *splitter,
		substrate::JobScheduler *scheduler,
		uint32_t parallel_threshold = 128u,
		substrate::JobTier tier = substrate::JobTier::Performance) noexcept;

	/// Copies solved impulses back into `manifolds` (for ManifoldCache warm starting) without
	/// computing contact telemetry or impact events. Runs in parallel when compiled.size() >= parallel_threshold.
	void write_back_impulses_only(
		std::span<spatial::ContactManifold> manifolds,
		std::span<const CompiledContactConstraint> compiled,
		substrate::JobScheduler *scheduler = nullptr,
		uint32_t parallel_threshold = 128u,
		substrate::JobTier tier = substrate::JobTier::Performance) const noexcept;

	/// Copies solved impulses back into `manifolds` (for ManifoldCache warm starting), emits
	/// ImpactEvents whenever impact kinetic energy exceeds `impact_energy_threshold`, and optionally
	/// appends one SolvedContactRecord per active contact point (with exact dissipated energy).
	void write_back_impulses_and_impacts(
		std::span<const matter::LocalSolverBody> bodies,
		std::span<spatial::ContactManifold> manifolds,
		std::span<const CompiledContactConstraint> compiled,
		float impact_energy_threshold,
		std::vector<matter::ImpactEvent> &out_impacts,
		const matter::SpacePos &island_origin = matter::SpacePos::origin(),
		core::AlignedBuffer<SolvedContactRecord> *out_contacts = nullptr,
		std::span<const MaterialId> body_materials = {},
		bool merge_substep = false) const noexcept;

	/// Read-only view of the cold per-manifold array populated by the most recent compile().
	[[nodiscard]] std::span<const CompiledContactCold> cold_contacts() const noexcept {
		return m_cold_contacts;
	}

private:
	static void solve_constraint_velocity(
		std::span<matter::LocalSolverBody> bodies,
		CompiledContactConstraint &c) noexcept;

	static void solve_constraint_position(
		std::span<matter::LocalSolverBody> bodies,
		const CompiledContactCold &cold,
		float slop,
		float gain,
		float max_corr,
		std::span<const uint8_t> supported,
		bool has_gravity,
		const math::SimdVec3 &up) noexcept;

	void compute_supported(
		std::span<const matter::LocalSolverBody> bodies,
		std::span<const CompiledContactConstraint> compiled) const noexcept;
	void undo_shock_propagation(std::span<matter::LocalSolverBody> bodies) const noexcept;
	void apply_shock_propagation(
		std::span<matter::LocalSolverBody> bodies,
		std::span<const CompiledContactConstraint> compiled,
		substrate::JobScheduler *scheduler = nullptr) const noexcept;

	void ensure_color_split(
		std::span<const matter::LocalSolverBody> bodies,
		std::span<const CompiledContactConstraint> compiled,
		LargeIslandSplitter *splitter) noexcept;

	using PhaseBatchFn = void (*)(void *, const LargeIslandSplitter::BatchRange &, uint32_t, uint32_t) noexcept;
	using PhaseSerialFn = void (*)(void *) noexcept;

	void dispatch_color_phases(
		substrate::JobScheduler *scheduler,
		uint32_t iterations,
		PhaseBatchFn batch_fn,
		PhaseSerialFn serial_fn,
		void *ctx,
		substrate::JobTier tier = substrate::JobTier::Performance) const noexcept;

	mutable std::vector<CompiledContactCold> m_cold_contacts;
	mutable ContactSortColorScratch m_sort_color;
	mutable std::vector<uint8_t> m_supported;
	mutable ContactShockProp m_shock_prop;
	mutable SimdVelPlan m_simd_plan;
	mutable math::SimdVec3 m_up = math::SimdVec3::unit_y();
	mutable bool m_has_gravity = false;

	std::vector<CompiledContactConstraint> m_ordered_hot;
	std::vector<CompiledContactCold> m_ordered_cold;
	std::vector<LargeIslandSplitter::EdgeRef> m_edge_scratch;
	mutable LargeIslandSplitter m_internal_splitter;
	mutable std::vector<uint32_t> m_substep_contact_idx;
	mutable std::vector<uint32_t> m_substep_impact_idx;

	// Cached color-batch split from compile()/solve_velocity() so solve_velocity/solve_position avoid re-splitting.
	mutable std::array<LargeIslandSplitter::BatchRange, LargeIslandSplitter::kMaxColorBatches> m_cached_batches{};
	mutable uint32_t m_cached_active_count = 0u;
	mutable uint32_t m_cached_max_batch = 0u;
	mutable LargeIslandSplitter::BatchRange m_cached_serial{};
	mutable std::vector<uint32_t> m_cached_order;
	mutable const CompiledContactConstraint *m_cached_compiled_ptr = nullptr;
	mutable uint32_t m_cached_count = 0u;
	mutable bool m_cached_split_valid = false;
	mutable bool m_cached_in_color_order = false;
};

} // namespace boil::rigid

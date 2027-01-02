// Boil Physics Engine — Layer 5 Compact SoA XPBD Soft Body & Cloth Solver
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L1_substrate/metal_runtime.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/space_coord.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::soft {

struct EdgeConstraint {
	uint32_t v0 = 0u, v1 = 0u;
	float rest_len = 0.0f, compliance = 0.0f;
	bool tension_only = false; // slack cable / parachute cord: zero compression force (FLX-03)
	float break_strain = 0.0f; // 0 = unbreakable; e.g. 0.35 tears when len > rest_len * 1.35
	bool torn = false;
};

struct BendConstraint {
	uint32_t v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u; // shared edge (v0,v1), opposite verts v2,v3
	float rest_angle = 0.0f, compliance = 0.0f;
};

struct VolumeConstraint {
	uint32_t v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
	float rest_volume = 0.0f, compliance = 0.0f;
};

struct PinConstraint {
	uint32_t vertex = 0u, body_slot = kInvalidIndex;
	math::SimdVec3 local_anchor = math::SimdVec3::zero();
	float compliance = 0.0f;
	BodyHandle body_handle = BodyHandle::invalid();
	float rest_length = 0.0f;   // 0 = exact point weld; > 0 = riser/tether cord of length L
	bool tension_only = false;  // true = unilateral cable (zero compression when d <= rest_length)
};

struct TriangleFace { uint32_t v0 = 0u, v1 = 0u, v2 = 0u; };
struct SphereCollider { math::SimdVec3 center = math::SimdVec3::zero(); float radius = 0.0f; };

struct SoftBodyConfig {
	uint32_t gpu_vertex_threshold = 1024u; // Option C adaptive CPU NEON vs Metal 4 GPU cutoff
	uint32_t substeps = 4u;
	uint32_t iterations = 4u;
	float linear_damping = 0.05f;
	float floor_y = 0.0f;
	bool has_floor = false;
	float floor_restitution = 0.0f;
	float floor_friction = 0.5f;
	float pressure_pa = 0.0f; // closed-mesh / membrane pressure (FLX-14, FLX-21)
	bool adiabatic_gas = false;
	float gas_gamma = 1.4f;
	float gas_rest_volume = 0.0f; // <= 0 auto-captures initial closed-mesh signed volume
	float gas_ambient_pressure_pa = 101325.0f;
	math::SimdVec3 wind_vel = math::SimdVec3::zero();
	float air_density = 0.0f; // kg/m^3; 0 disables aerodynamic drag/wind pressure
	float drag_coeff = 1.0f;
	bool has_water_surface = false;
	float water_surface_y_local = 0.0f; // soft-body local Y, shifted on recenter_origin_if_far
	float water_density = 1000.0f;
	float water_drag = 6.0f;
	float buoyancy_volume_per_kg = 0.0018f; // m^3/kg (~555 kg/m^3 floats; denser sinks slowly)
};

struct SoftStepParams {
	float dt = 1.0f / 60.0f;
	math::SimdVec3 gravity = math::SimdVec3(0.0f, -9.80665f, 0.0f);
};

struct PinBodyImpulse {
	uint32_t slot = kInvalidIndex;
	math::SimdDVec3 dp = math::SimdDVec3::zero();
	math::SimdDVec3 dv = math::SimdDVec3::zero();
	math::SimdDVec3 dw = math::SimdDVec3::zero();
	math::SimdDVec3 dtheta = math::SimdDVec3::zero();
	uint8_t dof = 0u;
	bool changed = false;
};

struct SoftPinReaction {
	math::SimdDVec3 force_n = math::SimdDVec3::zero();
	math::SimdDVec3 torque_nm = math::SimdDVec3::zero();
	math::SimdDVec3 impulse_ns = math::SimdDVec3::zero();
	math::SimdDVec3 angular_impulse_nms = math::SimdDVec3::zero();
	float max_pin_force_n = 0.0f;
	uint32_t active_pin_count = 0u;
	uint32_t taut_pin_count = 0u;
};

struct ClothGridDesc {
	uint32_t width = 20u, height = 20u;
	float spacing = 0.1f;
	math::SimdVec3 top_left = math::SimdVec3::zero();
	float vertex_mass = 0.05f;
	float stretch_compliance = 0.0f, bend_compliance = 1e-4f;
	bool pin_top_corners = true, add_shear_edges = true, add_dihedral_bends = true;
	bool horizontal_xz = false;
};

/// Compact SoA XPBD soft-body & cloth solver (40 B/vertex core SoA state; 52 B with face forces).
/// Local-space particle coordinates anchor at `SpacePos origin` for full Big-World invariance.
class BOIL_EXPORT SoftBodySim {
public:
	static constexpr std::size_t kCoreBytesPerVertex = 10u * sizeof(float);

	SoftBodySim() noexcept = default;
	~SoftBodySim() noexcept;
	SoftBodySim(const SoftBodySim &) = delete;
	SoftBodySim &operator=(const SoftBodySim &) = delete;
	SoftBodySim(SoftBodySim &&other) noexcept;
	SoftBodySim &operator=(SoftBodySim &&other) noexcept;

	void clear() noexcept;
	void set_config(const SoftBodyConfig &cfg) noexcept { m_config = cfg; }
	[[nodiscard]] const SoftBodyConfig &config() const noexcept { return m_config; }
	void set_wind(math::SimdVec3 wind_vel, float air_density) noexcept;
	void set_floor(bool enabled, float floor_y) noexcept;
	void set_origin(const matter::SpacePos &origin) noexcept { m_origin = origin; }
	void restore_origin_compensating_local_colliders(const matter::SpacePos &new_origin) noexcept;
	[[nodiscard]] const matter::SpacePos &origin() const noexcept { return m_origin; }
	[[nodiscard]] float gas_rest_volume_captured() const noexcept { return m_gas_rest_vol; }
	void set_gas_rest_volume_captured(float v) noexcept { m_gas_rest_vol = v; }
	[[nodiscard]] std::span<const SphereCollider> sphere_colliders() const noexcept { return m_spheres.span(); }
	[[nodiscard]] Result<void> restore_sphere_colliders(std::span<const SphereCollider> spheres) noexcept;
	[[nodiscard]] std::span<const BendConstraint> bends_raw() const noexcept { return m_bends.span(); }
	[[nodiscard]] Result<void> restore_bend_compliances(std::span<const float> compliances) noexcept;
	void set_origin_velocity(math::SimdDVec3 vel) noexcept { m_origin_vel = vel; }
	[[nodiscard]] math::SimdDVec3 origin_velocity() const noexcept { return m_origin_vel; }
	void recenter_origin_if_far(float threshold = 256.0f) noexcept;

	[[nodiscard]] Result<void> reserve_vertices(std::size_t count) noexcept;
	[[nodiscard]] Result<uint32_t> add_vertex(
		math::SimdVec3 local_pos, float mass, math::SimdVec3 initial_vel = math::SimdVec3::zero()) noexcept;
	[[nodiscard]] Result<void> add_edge(const EdgeConstraint &edge) noexcept;
	[[nodiscard]] Result<void> add_edge_auto_len(
		uint32_t v0, uint32_t v1, float compliance = 0.0f, bool tension_only = false) noexcept;
	[[nodiscard]] Result<void> add_bend(const BendConstraint &bend) noexcept;
	[[nodiscard]] Result<void> add_bend_auto_angle(
		uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, float compliance = 0.0f) noexcept;
	[[nodiscard]] Result<void> add_volume(const VolumeConstraint &vol) noexcept;
	[[nodiscard]] Result<void> add_volume_auto_rest(
		uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, float compliance = 0.0f) noexcept;
	[[nodiscard]] Result<void> add_pin(const PinConstraint &pin) noexcept;
	void refresh_pin_slots(const matter::BodyStore &bodies) noexcept;
	uint32_t prune_dead_pins(const matter::BodyStore &bodies) noexcept;
	[[nodiscard]] Result<void> add_triangle(uint32_t v0, uint32_t v1, uint32_t v2) noexcept;
	[[nodiscard]] Result<void> add_sphere_collider(math::SimdVec3 center, float radius) noexcept;
	void clear_sphere_colliders() noexcept;

	[[nodiscard]] Result<void> build_cloth_grid(const ClothGridDesc &desc) noexcept;
	/// Builds a custom XPBD mesh from caller-authored vertices, inverse masses, edges, and triangles.
	[[nodiscard]] Result<void> build_custom_mesh(
		const matter::SpacePos &origin,
		std::span<const math::SimdVec3> local_verts,
		std::span<const float> inv_masses,
		std::span<const uint32_t> edge_indices,
		std::span<const float> edge_compliances,
		std::span<const uint32_t> tri_indices,
		const SoftBodyConfig &cfg = SoftBodyConfig{}) noexcept;
	/// Builds a custom XPBD mesh with per-edge tension-only flags and optional dihedral bends.
	/// Pass `bend_compliance < 0.0f` to disable automatic dihedral bends across shared interior edges.
	[[nodiscard]] Result<void> build_custom_mesh_ex(
		const matter::SpacePos &origin,
		std::span<const math::SimdVec3> local_verts,
		std::span<const float> inv_masses,
		std::span<const uint32_t> edge_indices,
		std::span<const float> edge_compliances,
		std::span<const uint8_t> edge_tension_only,
		std::span<const uint32_t> tri_indices,
		float bend_compliance = 1.0e-4f,
		bool default_tension_only = false,
		const SoftBodyConfig &cfg = SoftBodyConfig{}) noexcept;
	/// Updates edge rest lengths in O(1) per edge for both raw and colored arrays.
	[[nodiscard]] Result<void> set_edge_rest_lengths(
		std::span<const uint32_t> edge_indices,
		std::span<const float> rest_lengths) noexcept;
	void begin_step_pin_reactions() noexcept;
	void end_step_pin_reactions() noexcept { m_pin_step_begun = false; }
	[[nodiscard]] SoftPinReaction pin_reaction(BodyHandle body_filter = BodyHandle::invalid()) const noexcept;
	bool apply_impulse(uint32_t vertex, math::SimdVec3 impulse) noexcept;
	void set_vertex_position(uint32_t vertex, math::SimdVec3 local_pos) noexcept;
	void set_vertex_velocity(uint32_t vertex, math::SimdVec3 local_vel) noexcept;
	void set_vertex_inv_mass(uint32_t vertex, float inv_mass) noexcept;
	/// Checked, GPU-sync-safe inverse mass update that wakes the soft body when `inv_mass > 0`.
	[[nodiscard]] Result<void> set_vertex_inv_mass_checked(uint32_t vertex, float inv_mass) noexcept;
	/// Copies per-vertex velocities (or returns `vertex_count()` when `out_vel` is empty for sizing).
	[[nodiscard]] Result<uint32_t> get_velocities(std::span<math::SimdVec3> out_vel) const noexcept;
	/// Replaces all per-vertex velocities, wakes the soft body, and marks GPU vertex state dirty.
	[[nodiscard]] Result<void> set_velocities(std::span<const math::SimdVec3> in_vel) noexcept;
	/// Atomically validates and restores pins and ignored body handles (e.g. for checkpoint reload).
	[[nodiscard]] Result<void> restore_pins_and_ignored(
		std::span<const PinConstraint> pins,
		std::span<const BodyHandle> ignored) noexcept;
	void set_all_dynamic_velocity(math::SimdVec3 local_vel) noexcept;
	void set_material_compliances(float stretch_compliance, float bend_compliance) noexcept;
	void set_edge_tear_strain(float strain) noexcept;
	[[nodiscard]] bool has_breakable_edges() const noexcept { return m_has_breakable_edges; }
	[[nodiscard]] Result<void> restore_edge_break_strains(std::span<const float> strains, bool has_breakable) noexcept;
	[[nodiscard]] Result<void> transform_rigid(
		const matter::SpacePos &old_pivot, const matter::SpacePos &new_pivot,
		const math::DQuat &turn_quat, math::SimdDVec3 old_vel,
		math::SimdDVec3 new_vel, math::SimdDVec3 spin_delta) noexcept;
	[[nodiscard]] Result<void> set_vertices_state(
		const matter::SpacePos &new_origin, std::span<const math::SimdVec3> local_pos) noexcept;
	[[nodiscard]] uint32_t torn_edge_count() const noexcept { return m_torn_edges; }
	[[nodiscard]] uint32_t export_torn_mask(std::span<uint8_t> out_bits) const noexcept;
	[[nodiscard]] bool import_torn_mask(std::span<const uint8_t> in_bits, uint32_t edge_cnt) noexcept;
	void enforce_floor_cpu() noexcept;
	[[nodiscard]] std::span<const PinConstraint> pins() const noexcept { return m_pins.span(); }
	[[nodiscard]] std::span<const EdgeConstraint> edges() const noexcept {
		return (!m_colors_dirty && m_edges_colored.size() == m_edges_raw.size()) ? m_edges_colored.span() : m_edges_raw.span();
	}
	[[nodiscard]] std::span<const EdgeConstraint> edges_raw() const noexcept { return m_edges_raw.span(); }
	[[nodiscard]] Result<void> restore_edge_params(
		std::span<const float> rest_lens,
		std::span<const float> compliances,
		std::span<const uint8_t> tension_only) noexcept;
	[[nodiscard]] std::span<const TriangleFace> triangles() const noexcept { return m_tris.span(); }

	[[nodiscard]] Result<void> build_edge_colors() noexcept;
	[[nodiscard]] Result<void> build_bend_colors() noexcept;
	void sync_from_gpu() const noexcept { if (m_gpu_dirty_cpu) sync_from_gpu_slow(); }
	void detach_metal() noexcept;

	[[nodiscard]] Result<void> prepare_cpu_step() noexcept;
	[[nodiscard]] Result<void> step_cpu_deferred_pins(
		float dt,
		math::SimdVec3 gravity,
		substrate::JobScheduler *scheduler,
		const matter::BodyStore &bodies,
		std::span<const uint32_t> pin_share_counts,
		std::span<PinBodyImpulse> out_impulses,
		uint32_t &out_impulse_count) noexcept;
	void reconcile_shared_pins(
		const matter::BodyStore &bodies,
		std::span<const uint32_t> pin_share_counts,
		float dt) noexcept;

	[[nodiscard]] Result<void> step(
		const SoftStepParams &params,
		substrate::JobScheduler *scheduler = nullptr,
		gpu::MetalRuntime *metal = nullptr,
		matter::BodyStore *bodies = nullptr) noexcept;

	void set_sleeping(bool sleeping) noexcept { m_sleeping = sleeping; }
	[[nodiscard]] bool is_sleeping() const noexcept { return m_sleeping; }
	[[nodiscard]] Result<void> step_if_awake(
		const SoftStepParams &params,
		substrate::JobScheduler *scheduler = nullptr,
		gpu::MetalRuntime *metal = nullptr,
		matter::BodyStore *bodies = nullptr) noexcept {
		if (m_sleeping) { m_last_used_gpu = false; m_last_gpu_ms = 0.0; return Result<void>::success(); }
		return step(params, scheduler, metal, bodies);
	}
	[[nodiscard]] Result<void> add_ignored_body(BodyHandle body) noexcept;
	void clear_ignored_bodies() noexcept;
	[[nodiscard]] bool is_ignored_body(BodyHandle body) const noexcept;
	[[nodiscard]] std::span<const BodyHandle> ignored_bodies() const noexcept { return m_ignored_bodies.span(); }
	uint32_t detach_pins_for_body(BodyHandle body) noexcept;
	[[nodiscard]] Result<void> set_tether_rest_length(uint32_t pin_idx, float new_rest_len) noexcept;
	[[nodiscard]] Result<void> build_cable_1d(
		uint32_t num_verts,
		math::SimdVec3 start_local,
		math::SimdVec3 end_local,
		float total_mass,
		float stretch_compliance,
		float bend_compliance,
		bool tension_only = true) noexcept;

	[[nodiscard]] uint32_t vertex_count() const noexcept { return static_cast<uint32_t>(m_pos_x.size()); }
	[[nodiscard]] uint32_t edge_count() const noexcept { return static_cast<uint32_t>(m_edges_raw.size()); }
	[[nodiscard]] uint32_t color_count() const noexcept { return static_cast<uint32_t>(m_color_ranges.size()); }
	[[nodiscard]] uint32_t bend_count() const noexcept { return static_cast<uint32_t>(m_bends.size()); }
	[[nodiscard]] uint32_t bend_color_count() const noexcept { return static_cast<uint32_t>(m_bend_color_ranges.size()); }
	[[nodiscard]] uint32_t volume_count() const noexcept { return static_cast<uint32_t>(m_volumes.size()); }
	[[nodiscard]] uint32_t pin_count() const noexcept { return static_cast<uint32_t>(m_pins.size()); }
	[[nodiscard]] uint32_t triangle_count() const noexcept { return static_cast<uint32_t>(m_tris.size()); }
	[[nodiscard]] std::size_t bytes_per_vertex() const noexcept { return kCoreBytesPerVertex; }

	[[nodiscard]] math::SimdVec3 vertex_pos(uint32_t v) const noexcept;
	[[nodiscard]] math::SimdVec3 vertex_vel(uint32_t v) const noexcept;
	[[nodiscard]] float vertex_inv_mass(uint32_t v) const noexcept { return m_inv_mass[v]; }
	[[nodiscard]] matter::SpacePos world_vertex_pos(uint32_t v) const noexcept;
	[[nodiscard]] spatial::SpaceBounds aggregate_bounds() const noexcept;
	[[nodiscard]] bool all_finite() const noexcept;
	[[nodiscard]] bool last_used_gpu() const noexcept { return m_last_used_gpu; }
	[[nodiscard]] double last_gpu_ms() const noexcept { return m_last_gpu_ms; }

	[[nodiscard]] float compute_dihedral_angle(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) const noexcept;
	[[nodiscard]] float compute_tet_signed_volume(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) const noexcept;

	[[nodiscard]] std::span<const float> pos_x() const noexcept { sync_from_gpu(); return m_pos_x.span(); }
	[[nodiscard]] std::span<const float> pos_y() const noexcept { sync_from_gpu(); return m_pos_y.span(); }
	[[nodiscard]] std::span<const float> pos_z() const noexcept { sync_from_gpu(); return m_pos_z.span(); }
	[[nodiscard]] std::span<const float> prev_x() const noexcept { sync_from_gpu(); return m_prev_x.span(); }
	[[nodiscard]] std::span<const float> prev_y() const noexcept { sync_from_gpu(); return m_prev_y.span(); }
	[[nodiscard]] std::span<const float> prev_z() const noexcept { sync_from_gpu(); return m_prev_z.span(); }
	[[nodiscard]] std::span<const float> step_start_x() const noexcept { sync_from_gpu(); return m_step_start_x.span(); }
	[[nodiscard]] std::span<const float> step_start_y() const noexcept { sync_from_gpu(); return m_step_start_y.span(); }
	[[nodiscard]] std::span<const float> step_start_z() const noexcept { sync_from_gpu(); return m_step_start_z.span(); }
	[[nodiscard]] std::span<const float> vel_x() const noexcept { sync_from_gpu(); return m_vel_x.span(); }
	[[nodiscard]] std::span<const float> vel_y() const noexcept { sync_from_gpu(); return m_vel_y.span(); }
	[[nodiscard]] std::span<const float> vel_z() const noexcept { sync_from_gpu(); return m_vel_z.span(); }
	[[nodiscard]] std::span<const float> inv_masses() const noexcept { return m_inv_mass.span(); }
	[[nodiscard]] std::span<float> pos_x_mut() noexcept { sync_from_gpu(); return m_pos_x.span(); }
	[[nodiscard]] std::span<float> pos_y_mut() noexcept { sync_from_gpu(); return m_pos_y.span(); }
	[[nodiscard]] std::span<float> pos_z_mut() noexcept { sync_from_gpu(); return m_pos_z.span(); }
	[[nodiscard]] std::span<float> vel_x_mut() noexcept { sync_from_gpu(); return m_vel_x.span(); }
	[[nodiscard]] std::span<float> vel_y_mut() noexcept { sync_from_gpu(); return m_vel_y.span(); }
	[[nodiscard]] std::span<float> vel_z_mut() noexcept { sync_from_gpu(); return m_vel_z.span(); }
	void mark_dirty_for_gpu() noexcept { m_gpu.dirty_verts = true; m_gpu_dirty_cpu = false; }

private:
	struct ColorRange { uint32_t offset = 0u, count = 0u; };
	struct PinReactionAccum {
		math::SimdDVec3 impulse_ns = math::SimdDVec3::zero();
		math::SimdDVec3 ang_impulse_nms = math::SimdDVec3::zero();
		double peak_force_n = 0.0;
		bool taut = false;
	};
	struct alignas(16) GpuConstraintParams { uint32_t offset = 0u, count = 0u; float inv_dt_sq = 0.0f; uint32_t first_iter = 0u; };
	struct GpuState {
		gpu::MetalRuntime *runtime = nullptr;
		gpu::PipelineHandle pso_predict{}, pso_edge{}, pso_bend{}, pso_finalize{};
		gpu::BufferHandle pos_x{}, pos_y{}, pos_z{}, prev_x{}, prev_y{}, prev_z{};
		gpu::BufferHandle vel_x{}, vel_y{}, vel_z{}, inv_mass{};
		gpu::BufferHandle edges{}, edge_lambda{}, bends{}, bend_lambda{}, spheres{};
		core::AlignedBuffer<GpuConstraintParams, 16> edge_params, bend_params;
		core::AlignedBuffer<gpu::DispatchDesc, 16> descs;
		float avg_vert_area = 0.02f;
		bool dirty_verts = true, dirty_edges = true, dirty_bends = true, dirty_spheres = true, dirty_tris = true;
	};

	[[nodiscard]] Result<void> step_cpu(
		float dt, math::SimdVec3 gravity, substrate::JobScheduler *scheduler, matter::BodyStore *bodies) noexcept;
	[[nodiscard]] Result<void> step_cpu_impl(
		float dt, math::SimdVec3 gravity, substrate::JobScheduler *scheduler,
		const matter::BodyStore *bodies_ro, matter::BodyStore *bodies_rw,
		std::span<const uint32_t> pin_share_counts,
		std::span<PinBodyImpulse> out_impulses, uint32_t *out_impulse_count) noexcept;
	[[nodiscard]] Result<void> step_gpu(float dt, math::SimdVec3 gravity, gpu::MetalRuntime *metal) noexcept;
	[[nodiscard]] bool ensure_gpu_ready(gpu::MetalRuntime *metal) noexcept;
	void sync_from_gpu_slow() const noexcept;
	void release_gpu_buffers() noexcept;
	void move_from(SoftBodySim &&other) noexcept;
	void solve_edge_range_cpu(uint32_t begin, uint32_t end, float inv_dt_sq, bool first_iter) noexcept;
	void solve_bends_cpu(float inv_dt_sq) noexcept;
	void solve_volumes_cpu(float inv_dt_sq) noexcept;
	void sync_torn_bends_cpu() noexcept;
	void prepare_pin_reaction_accum(uint32_t pin_count, double dt_d) noexcept;
	void record_substep_pin_impulses(
		std::span<const math::SimdDVec3> sub_j,
		std::span<const math::SimdDVec3> sub_t,
		double inv_dt_sub) noexcept;
	void apply_water_buoyancy_cpu(float dt_sub, math::SimdVec3 gravity) noexcept;
	[[nodiscard]] float compute_adiabatic_overpressure_cpu(float dt_sub) noexcept;
	[[nodiscard]] ErrorCode accumulate_face_forces_cpu(float dt_sub) noexcept;

	mutable core::AlignedBuffer<float, 64> m_pos_x, m_pos_y, m_pos_z;
	mutable core::AlignedBuffer<float, 64> m_prev_x, m_prev_y, m_prev_z;
	mutable core::AlignedBuffer<float, 64> m_step_start_x, m_step_start_y, m_step_start_z;
	mutable core::AlignedBuffer<float, 64> m_vel_x, m_vel_y, m_vel_z;
	core::AlignedBuffer<float, 64> m_inv_mass;
	core::AlignedBuffer<float, 64> m_force_x, m_force_y, m_force_z;
	core::AlignedBuffer<EdgeConstraint, 16> m_edges_raw, m_edges_colored;
	core::AlignedBuffer<uint32_t, 16> m_edge_raw_to_colored;
	core::AlignedBuffer<float, 64> m_edge_lambda;
	core::AlignedBuffer<ColorRange, 16> m_color_ranges;
	core::AlignedBuffer<BendConstraint, 16> m_bends, m_bends_colored;
	core::AlignedBuffer<uint32_t, 16> m_bend_raw_to_colored;
	core::AlignedBuffer<float, 64> m_bend_lambda;
	core::AlignedBuffer<ColorRange, 16> m_bend_color_ranges;
	core::AlignedBuffer<VolumeConstraint, 16> m_volumes;
	core::AlignedBuffer<float, 16> m_vol_lambda;
	core::AlignedBuffer<PinConstraint, 16> m_pins;
	core::AlignedBuffer<PinReactionAccum, 16> m_pin_reactions;
	core::AlignedBuffer<TriangleFace, 16> m_tris;
	core::AlignedBuffer<SphereCollider, 16> m_spheres;
	core::AlignedBuffer<BodyHandle, 16> m_ignored_bodies;
	core::AlignedBuffer<uint64_t, 16> m_torn_edge_keys;
	core::AlignedBuffer<uint8_t, 16> m_bend_disabled;

	SoftBodyConfig m_config{};
	matter::SpacePos m_origin = matter::SpacePos::origin();
	math::SimdDVec3 m_origin_vel = math::SimdDVec3::zero();
	float m_gas_rest_vol = 0.0f;
	uint32_t m_torn_edges = 0u;
	bool m_has_breakable_edges = false, m_bend_torn_dirty = false;
	bool m_colors_dirty = false, m_bend_colors_dirty = false, m_last_used_gpu = false;
	bool m_sleeping = false, m_pin_step_begun = false;
	mutable bool m_gpu_dirty_cpu = false;
	double m_last_gpu_ms = 0.0, m_pin_reaction_dt = 0.0;
	GpuState m_gpu{};
};

} // namespace boil::soft

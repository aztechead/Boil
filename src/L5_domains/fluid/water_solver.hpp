// Boil Physics Engine — Layer 5 Dual-Tier Power-Aware Water Hydrodynamics Solver
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/units.hpp>

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L1_substrate/metal_runtime.hpp"
#include "L1_substrate/thermal_governor.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L3_matter/gravity_field.hpp"
#include "L3_matter/space_coord.hpp"
#include "L5_domains/fluid/fluid_surface.hpp"

#include <cstdint>
#include <span>

namespace boil::fluid {

/// Configuration descriptor for a coupled 2.5D shallow-water / 3D Metal 4 FP16 water volume.
struct WaterVolumeDesc {
	matter::SpacePos origin = matter::SpacePos::origin();
	float cell_size = 0.5f;
	uint32_t dim_x = 64u;
	uint32_t dim_y = 64u;
	uint32_t dim_z = 64u;
	float surface_y = 0.0f; ///< Rest water level in volume-local Y (meters relative to origin).
	float density_kg_m3 = static_cast<float>(units::kWaterDensity); ///< 998.2 fresh / 1025.0 sea.
	float viscosity = 0.05f;
	float gravity = static_cast<float>(units::kGravityEarth);
	bool enable_3d_gpu = false;

	// Optional overrides (0 defaults to matching dim_x / dim_z / cell_size).
	uint32_t shallow_dim_x = 0u;
	uint32_t shallow_dim_z = 0u;
	float shallow_cell_size = 0.0f;
	float rest_depth = 4.0f;        ///< Equilibrium column depth H_0 for wave speed c = sqrt(g * H_0).
	uint32_t jacobi_iterations = 8u;
	float drag_coefficient = 1.05f;
	float angular_drag = 0.8f;
	float buoyancy_accel = 0.0f;    ///< Optional 3D passive-scalar vertical buoyancy acceleration.
	bool auto_added_mass = false;   ///< Auto-estimate geometry-derived added mass/inertia via Lamb (1932).
};

/// Read-only hydrodynamic sample at a world-space point.
struct WaterSample {
	float surface_y = 0.0f;        ///< Water surface elevation in volume-local Y (relative to origin).
	float depth = 0.0f;            ///< Positive when submerged (surface_y - local_y).
	math::SimdVec3 velocity = math::SimdVec3::zero();
	float pressure = 0.0f;         ///< Gauge hydrostatic (+ 3D dynamic) pressure in Pascals (0 above surface).
	float pressure_pa = 101325.0f; ///< Absolute hydrostatic pressure in Pascals (101325 + rho*g*max(0, depth)).
	bool submerged = false;
};

/// Submarine dive plane, rudder, or hydrofoil attached to a rigid body.
struct HydroSurface {
	BodyHandle body;
	FluidSurfaceSpec spec;
};

/// Per-body submarine/vessel buoyancy override, variable ballast, COB offset, and added mass.
struct BuoyancyBodyParams {
	float displaced_volume_m3 = 0.0f;
	float ballast_mass_kg = 0.0f;
	math::SimdVec3 cob_offset_local = math::SimdVec3::zero();
	math::SimdVec3 added_mass_diag = math::SimdVec3::zero();
	math::SimdVec3 added_inertia_diag = math::SimdVec3::zero();
	uint8_t auto_added_mass_mode = 0u; ///< 0=inherit water desc, 1=explicitly off, 2=explicitly on
};

/// Per-step execution telemetry for adaptive-budget and GPU profiling validation.
struct WaterStepStats {
	double gpu_ms = 0.0;
	uint32_t active_3d_dim_x = 0u;
	uint32_t active_3d_dim_y = 0u;
	uint32_t active_3d_dim_z = 0u;
	uint32_t gpu_dispatches = 0u;
	bool used_3d_gpu = false;
};

/// Dual-tier Apple Silicon water hydrodynamics engine:
///   - Tier 1: Ultra-low-power staggered MAC 2.5D shallow-water heightfield (always ready).
///   - Tier 2: SLC-sized 3D Metal 4 FP16 Eulerian incompressible fluid volume (thermal-gated).
/// Emits exclusive matter::FluidWrench entries with zero sibling coupling to Rigid/Soft/Terrain.
class BOIL_EXPORT WaterSolver {
public:
	WaterSolver() noexcept = default;
	~WaterSolver() noexcept;

	WaterSolver(const WaterSolver &) = delete;
	WaterSolver &operator=(const WaterSolver &) = delete;
	WaterSolver(WaterSolver &&other) noexcept;
	WaterSolver &operator=(WaterSolver &&other) noexcept;

	/// Initializes Tier 1 shallow water and (if desc.enable_3d_gpu) Tier 2 Metal 4 FP16 compute.
	/// If external_runtime is null when enable_3d_gpu is true, creates and owns a MetalRuntime.
	[[nodiscard]] Result<void> init(
		const WaterVolumeDesc &desc,
		gpu::MetalRuntime *external_runtime = nullptr,
		const char *shader_path = nullptr) noexcept;

	void shutdown() noexcept;
	void reset() noexcept;

	/// Tier 1: CFL-substepped staggered MAC shallow-water heightfield update.
	void step_shallow_water(float dt) noexcept;

	/// Injects a body displacement bow wave (dipole height + radial/forward momentum) into Tier 1.
	void inject_body_displacement(
		const matter::SpacePos &world_p,
		const math::SimdVec3 &body_vel,
		float radius,
		float strength = 1.0f) noexcept;

	/// Injects a zero-mean volume-conserving radial surface depression and outward wave momentum
	/// driven by directed exhaust/jet impingement pressure (e.g., hovering lander rocket plume).
	void inject_surface_pressure(
		const matter::SpacePos &world_p,
		float radius_m,
		float pressure_pa,
		float dt) noexcept;

	/// Tier 2: Runs one batched Metal 4 FP16 Eulerian step (advect -> divergence -> Jacobi -> project)
	/// capped to budget.fluid_grid_max_dim. Dim == 0 gracefully skips GPU work (0 dispatches).
	[[nodiscard]] Result<void> step_3d_gpu(
		float dt,
		const substrate::AdaptiveBudget &budget) noexcept;

	/// Convenience full step: updates Tier 1 shallow water, and Tier 2 when thermal budget permits.
	[[nodiscard]] Result<void> step(
		float dt,
		const substrate::AdaptiveBudget &budget) noexcept;

	/// Wakes sleeping Dynamic bodies inside the water XZ footprint if submerged with active
	/// waves (|eta| > 0.005 m or speed^2 > 0.01 (m/s)^2) or upward buoyancy mismatch.
	uint32_t wake_sleeping_in_waves(
		matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		const matter::GravityField *gravity = nullptr) const noexcept;

	/// Two-way rigid-body coupling: computes exact Archimedes buoyancy at true COB, wave slope
	/// pressure-gradient push, quadratic hydrodynamic drag, angular damping, and injects displacement
	/// back into the water grid. Clears out_wrenches before writing (zero double-counting).
	void couple_bodies(
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		float dt,
		core::AlignedBuffer<matter::FluidWrench> &out_wrenches,
		const matter::GravityField *gravity = nullptr) noexcept;

	/// Registers submarine dive planes, rudders, or hydrofoils evaluated during couple_bodies().
	[[nodiscard]] Result<uint32_t> add_hydro_surface(const HydroSurface &s) noexcept;
	bool set_hydro_surface_deflection(uint32_t idx, float rad) noexcept;
	[[nodiscard]] uint32_t hydro_surface_count() const noexcept { return static_cast<uint32_t>(m_hydro_surfaces.size()); }
	[[nodiscard]] float hydro_surface_deflection(uint32_t idx) const noexcept {
		return (idx < m_hydro_surfaces.size()) ? m_hydro_surfaces[idx].spec.control_deflection_rad : 0.0f;
	}
	void clear_hydro_surfaces() noexcept { m_hydro_surfaces.clear(); }

	struct BuoyancyBodyEntry {
		BodyHandle body{};
		BuoyancyBodyParams params{};
	};

	/// Overrides displaced volume, ballast mass, COB offset, and added-mass damping for a body.
	[[nodiscard]] Result<void> set_body_buoyancy_params(BodyHandle body, const BuoyancyBodyParams &p) noexcept;
	[[nodiscard]] const BuoyancyBodyParams *body_buoyancy_params(BodyHandle body) const noexcept { return find_buoyancy_params(body); }
	[[nodiscard]] std::span<const BuoyancyBodyEntry> buoyancy_params_entries() const noexcept { return m_buoyancy_params.span(); }
	void clear_buoyancy_params() noexcept { m_buoyancy_params.clear(); }
	void remove_body(BodyHandle body) noexcept {
		for (std::size_t i = 0u; i < m_buoyancy_params.size(); ++i) {
			if (m_buoyancy_params[i].body == body) {
				const std::size_t last = m_buoyancy_params.size() - 1u;
				if (i != last) m_buoyancy_params[i] = m_buoyancy_params[last];
				m_buoyancy_params.pop_back();
				break;
			}
		}
		for (HydroSurface &hs : m_hydro_surfaces.span()) {
			if (hs.body == body) { hs.body = BodyHandle::invalid(); hs.spec.area = 0.0f; }
		}
	}
	void set_auto_added_mass(bool enabled) noexcept { m_desc.auto_added_mass = enabled; }

	/// Read-only water surface, depth, velocity, and pressure query at world_p.
	[[nodiscard]] WaterSample sample_water(
		const matter::SpacePos &world_p,
		const matter::GravityField *gravity = nullptr) const noexcept;

	/// Injects a localized 3D velocity impulse (and optional passive scalar dye) into unified-memory vel_a.
	[[nodiscard]] Result<void> inject_3d_velocity_impulse(
		uint32_t cx,
		uint32_t cy,
		uint32_t cz,
		float radius_cells,
		const math::SimdVec3 &vel,
		float dye = 0.0f) noexcept;

	/// Measures scaled divergence RMS/max and counts any non-finite FP16 values in the active 3D volume.
	[[nodiscard]] Result<void> measure_3d_divergence(
		float &out_pre_rms_div,
		float &out_post_rms_div,
		float &out_post_max_div,
		uint32_t &out_nonfinite_count) const noexcept;

	[[nodiscard]] const WaterVolumeDesc &desc() const noexcept { return m_desc; }
	[[nodiscard]] const WaterStepStats &last_stats() const noexcept { return m_last_stats; }
	[[nodiscard]] bool is_initialized() const noexcept { return m_initialized; }
	[[nodiscard]] bool gpu_ready() const noexcept { return m_gpu_ready; }
	[[nodiscard]] uint32_t shallow_dim_x() const noexcept { return m_sw_nx; }
	[[nodiscard]] uint32_t shallow_dim_z() const noexcept { return m_sw_nz; }
	[[nodiscard]] float shallow_cell_size() const noexcept { return m_sw_dx; }
	[[nodiscard]] float shallow_origin_x() const noexcept { return m_sw_origin_x; }
	[[nodiscard]] float shallow_origin_z() const noexcept { return m_sw_origin_z; }
	[[nodiscard]] std::span<const float> shallow_eta() const noexcept { return m_eta.span(); }
	[[nodiscard]] std::span<const float> shallow_vx() const noexcept { return m_vx.span(); }
	[[nodiscard]] std::span<const float> shallow_vz() const noexcept { return m_vz.span(); }
	[[nodiscard]] std::span<float> shallow_eta_mut() noexcept { return m_eta.span(); }
	[[nodiscard]] std::span<float> shallow_vx_mut() noexcept { return m_vx.span(); }
	[[nodiscard]] std::span<float> shallow_vz_mut() noexcept { return m_vz.span(); }
	[[nodiscard]] uint64_t gpu_memory_bytes() const noexcept { return m_gpu_total_bytes; }
	[[nodiscard]] uint32_t active_3d_dim_x() const noexcept { return m_active_3d_x; }
	[[nodiscard]] uint32_t active_3d_dim_y() const noexcept { return m_active_3d_y; }
	[[nodiscard]] uint32_t active_3d_dim_z() const noexcept { return m_active_3d_z; }
	[[nodiscard]] bool last_p_in_b() const noexcept { return m_last_p_in_b; }
	[[nodiscard]] gpu::BufferHandle gpu_vel_buffer() const noexcept { return m_buf_vel_a; }
	[[nodiscard]] gpu::BufferHandle gpu_pressure_buffer() const noexcept { return m_last_p_in_b ? m_buf_p_b : m_buf_p_a; }
	[[nodiscard]] uint32_t gpu_alloc_dim_x() const noexcept { return m_gpu_ready ? m_desc.dim_x : 0u; }
	[[nodiscard]] uint32_t gpu_alloc_dim_y() const noexcept { return m_gpu_ready ? m_desc.dim_y : 0u; }
	[[nodiscard]] uint32_t gpu_alloc_dim_z() const noexcept { return m_gpu_ready ? m_desc.dim_z : 0u; }
	[[nodiscard]] uint32_t gpu_alloc_voxels() const noexcept { return m_alloc_voxels; }
	[[nodiscard]] bool has_3d_checkpoint_state() const noexcept {
		return m_gpu_ready && m_runtime != nullptr && m_active_3d_x > 0u && m_active_3d_y > 0u && m_active_3d_z > 0u;
	}
	void sync_3d_gpu() const noexcept {
		if (m_runtime != nullptr) {
			if (m_runtime->is_deferred_batch_active()) (void)m_runtime->flush_deferred_batch();
			(void)m_runtime->wait_pending_async();
		}
	}

private:
	friend struct WaterCheckpointAccess;
	friend Result<uint64_t> compute_water_3d_checkpoint_bytes(const WaterSolver &) noexcept;
	friend Result<uint64_t> write_water_3d_checkpoint(const WaterSolver &, std::span<uint8_t>) noexcept;
	friend ErrorCode validate_water_3d_checkpoint(const WaterSolver &, std::span<const uint8_t>) noexcept;
	friend void apply_water_3d_checkpoint(WaterSolver &, std::span<const uint8_t>) noexcept;
	friend void clear_water_3d_state(WaterSolver &) noexcept;

	[[nodiscard]] Result<void> init_gpu(gpu::MetalRuntime *external_runtime, const char *shader_path) noexcept;
	void release_gpu() noexcept;
	void clear_3d_buffers() noexcept;
	void resample_3d_buffers(uint32_t ox, uint32_t oy, uint32_t oz, uint32_t nx, uint32_t ny, uint32_t nz) noexcept;
	void inject_3d_world_nudge(
		const math::SimdDVec3 &local_p,
		const math::SimdVec3 &vel,
		float radius,
		float weight) noexcept;
	void world_to_3d_coords(
		float lx, float ly, float lz,
		float &out_gx, float &out_gy, float &out_gz,
		float &out_ec_x, float &out_ec_y, float &out_ec_z) const noexcept;
	[[nodiscard]] math::SimdVec3 combine_water_vel(float vx, float vz, const math::SimdVec3 &v3) const noexcept;
	void sample_surface_and_grad(
		float local_x, float local_z, float &out_eta, float &out_deta_dx, float &out_deta_dz,
		float &out_vx, float &out_vz) const noexcept;
	[[nodiscard]] const BuoyancyBodyParams *find_buoyancy_params(BodyHandle body) const noexcept;
	[[nodiscard]] math::SimdVec3 sample_3d_vel_pressure(
		float local_x, float local_y, float local_z, float *out_pressure_scaled) const noexcept;

	WaterVolumeDesc m_desc{};
	WaterStepStats m_last_stats{};
	core::AlignedBuffer<HydroSurface, 16> m_hydro_surfaces;
	core::AlignedBuffer<BuoyancyBodyEntry, 16> m_buoyancy_params;

	// Tier 1 staggered MAC 2.5D shallow-water state (64-byte aligned SoA).
	uint32_t m_sw_nx = 0u;
	uint32_t m_sw_nz = 0u;
	float m_sw_dx = 0.5f;
	float m_sw_origin_x = 0.0f;
	float m_sw_origin_z = 0.0f;
	core::AlignedBuffer<float, 64> m_eta;
	core::AlignedBuffer<float, 64> m_vx; ///< (m_sw_nx + 1) * m_sw_nz
	core::AlignedBuffer<float, 64> m_vz; ///< m_sw_nx * (m_sw_nz + 1)

	// Tier 2 Metal 4 FP16 Eulerian 3D fluid resources.
	gpu::MetalRuntime *m_runtime = nullptr;
	bool m_owns_runtime = false;
	bool m_gpu_ready = false;
	bool m_initialized = false;

	gpu::PipelineHandle m_pso_advect{};
	gpu::PipelineHandle m_pso_divergence{};
	gpu::PipelineHandle m_pso_jacobi{};
	gpu::PipelineHandle m_pso_project{};

	gpu::BufferHandle m_buf_vel_a{};
	gpu::BufferHandle m_buf_vel_b{};
	gpu::BufferHandle m_buf_div{};
	gpu::BufferHandle m_buf_p_a{};
	gpu::BufferHandle m_buf_p_b{};
	uint64_t m_gpu_total_bytes = 0u;
	uint32_t m_alloc_voxels = 0u;
	uint32_t m_active_3d_x = 0u;
	uint32_t m_active_3d_y = 0u;
	uint32_t m_active_3d_z = 0u;
	bool m_last_p_in_b = false;

	core::AlignedBuffer<gpu::DispatchDesc, 16> m_dispatch_scratch;
	core::AlignedBuffer<gpu::BufferBinding, 16> m_binding_scratch;
};

} // namespace boil::fluid

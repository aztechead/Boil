// Boil Physics Engine — Layer 5D Standalone 3D Air Wake Grid (CPU & Metal 4 FP16)
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L1_substrate/metal_runtime.hpp"
#include "L1_substrate/thermal_governor.hpp"
#include "L3_matter/space_coord.hpp"

#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::fluid {

/// Compact 8-byte FP16 cell matching Metal `half4` layout (64^3 = 2 MiB, SLC-resident).
struct alignas(8) AirWakeCell {
	_Float16 x = static_cast<_Float16>(0.0f);
	_Float16 y = static_cast<_Float16>(0.0f);
	_Float16 z = static_cast<_Float16>(0.0f);
	_Float16 w = static_cast<_Float16>(0.0f); // fresh vorticity magnitude (1/s)
};
static_assert(sizeof(AirWakeCell) == 8u, "AirWakeCell must match Metal half4 size");
static_assert(alignof(AirWakeCell) == 8u, "AirWakeCell must match Metal half4 alignment");

/// Diagnostic snapshot of the 3D wake grid.
struct WakeGridStats {
	float max_speed = 0.0f;
	float max_vorticity = 0.0f;
	uint32_t nonfinite_count = 0u;
	uint64_t cell_count = 0u;
};

/// Configuration for the localized 3D open-boundary wake/vorticity grid.
/// Setting `enabled = false` or any dimension to 0 incurs zero allocations and zero runtime cost.
struct AirWakeGridDesc {
	bool enabled = true;
	matter::SpacePos origin = matter::SpacePos::origin();
	uint32_t nx = 0u;
	uint32_t ny = 0u;
	uint32_t nz = 0u;
	float cell_size = 1.0f;                    // m
	float vorticity_confinement = 1.5f;
	float wake_damping = 0.35f;                // 1 / s
	float wake_viscosity = 0.05f;              // m^2 / s
	float wake_max_speed = 120.0f;             // m / s clamp
	bool enable_pressure_projection = false;   // opt-in divergence-free projection (zero RAM/cost when false)
	uint32_t jacobi_iterations = 8u;           // RBGS (CPU) / Jacobi (Metal 4) iterations when enabled
};

/// Standalone 3D Eulerian wake velocity grid with operator-split viscosity diffusion,
/// fresh-curl vorticity confinement, open-boundary sponge/Dirichlet faces, origin scrolling,
/// exact volume-normalized momentum deposition, and opt-in divergence-free pressure projection.
class BOIL_EXPORT AirWakeGrid {
public:
	AirWakeGrid() noexcept = default;
	~AirWakeGrid() noexcept;

	AirWakeGrid(const AirWakeGrid &) = delete;
	AirWakeGrid &operator=(const AirWakeGrid &) = delete;
	AirWakeGrid(AirWakeGrid &&) = delete;
	AirWakeGrid &operator=(AirWakeGrid &&) = delete;

	/// Allocates wake buffers (and optional projection buffers when enabled).
	/// If `desc.enabled == false` or `desc.nx/ny/nz == 0`, allocates zero memory and returns success.
	[[nodiscard]] Result<void> init(
		const AirWakeGridDesc &desc,
		gpu::MetalRuntime *metal_runtime = nullptr,
		const char *metallib_path = nullptr) noexcept;

	/// Releases all CPU and GPU wake/projection buffers.
	void shutdown() noexcept;

	/// Updates live wake tuning parameters without reallocating storage.
	void set_tuning(
		float vorticity_confinement,
		float wake_damping,
		float wake_viscosity,
		float wake_max_speed) noexcept;

	/// Scrolls the grid world-space origin by shifting cell contents by integer cell delta
	/// (zero-filling newly entered cells) instead of merely relabeling the origin.
	/// Advances the origin strictly by the applied integer cell shift to eliminate sub-cell drift.
	void set_origin(const matter::SpacePos &new_origin) noexcept;

	[[nodiscard]] const matter::SpacePos &origin() const noexcept { return m_desc.origin; }
	[[nodiscard]] const AirWakeGridDesc &desc() const noexcept { return m_desc; }

	/// Trilinearly samples wake perturbation velocity (m/s).
	/// Returns zero immediately when disabled, zero-sized, or suspended by thermal budget.
	[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 sample(const matter::SpacePos &world_pos) const noexcept {
		if (!m_active) {
			return math::SimdVec3::zero();
		}
		if (m_metal != nullptr && m_metal->has_pending_async()) {
			(void)m_metal->wait_pending_async_only();
		}
		return sample_active_trilinear(world_pos);
	}

	/// Injects a localized velocity impulse (backward-compatible with AirSolver::inject_wake_impulse).
	void inject_velocity_impulse(
		const matter::SpacePos &world_pos,
		math::SimdVec3 delta_velocity,
		float radius_m) noexcept;

	/// Exact volume-normalized momentum deposition:
	/// computes W = sum_k (rho * dV * w_k) over active interior cells within `radius_m` and deposits
	/// du_j = J * (w_j / W) so sum_j (rho * du_j * dV) = J (up to FP16 cell quantization).
	void inject_momentum_impulse(
		const matter::SpacePos &world_pos,
		math::SimdVec3 impulse_newton_s,
		float rho_kg_m3,
		float radius_m) noexcept;

	/// Clears wake velocity and optional pressure/divergence buffers to zero.
	void clear() noexcept;

	/// Updates pressure-projection toggle and Jacobi iteration count in place without clearing wake velocity cells.
	[[nodiscard]] Result<void> reconfigure_projection_preserving_cells(
		bool enable_pressure_projection, uint32_t jacobi_iterations) noexcept;

	/// Advances the wake field by `dt` seconds under `ambient_wind` and thermal `budget`.
	/// Sets `is_active() = false` when `budget.fluid_grid_max_dim < 3` so stale cells are never sampled.
	[[nodiscard]] Result<void> step(
		double dt,
		math::SimdVec3 ambient_wind,
		const substrate::AdaptiveBudget &budget = substrate::AdaptiveBudget{},
		double *out_gpu_ms = nullptr) noexcept;

	/// Outputs pre-projection and post-projection RMS velocity divergence over interior cells.
	/// When projection has not run since the last mutation (or is disabled), writes live RMS to both.
	void measure_divergence(float &out_pre_rms, float &out_post_rms) const noexcept;

	/// Scans the active wake grid buffer for max speed, max vorticity, and non-finite entries.
	[[nodiscard]] WakeGridStats stats() const noexcept;

	/// Compact lossless checkpoint codec for active wake grid state (0 bytes when inactive/unallocated).
	[[nodiscard]] uint64_t checkpoint_byte_size() const noexcept;
	[[nodiscard]] bool export_checkpoint(std::span<uint8_t> out_bytes) const noexcept;
	[[nodiscard]] ErrorCode validate_checkpoint(std::span<const uint8_t> in_bytes) const noexcept;
	[[nodiscard]] ErrorCode import_checkpoint(std::span<const uint8_t> in_bytes) noexcept;

	[[nodiscard]] bool is_active() const noexcept { return m_active; }
	[[nodiscard]] bool has_grid() const noexcept { return m_has_storage; }
	[[nodiscard]] bool has_gpu_pipeline() const noexcept { return m_gpu_ready; }
	[[nodiscard]] bool using_gpu_path() const noexcept { return m_last_step_used_gpu; }
	[[nodiscard]] bool pressure_projection_enabled() const noexcept { return m_desc.enable_pressure_projection; }

	[[nodiscard]] uint64_t cell_count() const noexcept {
		return m_active
			? (static_cast<uint64_t>(m_active_nx) *
			   static_cast<uint64_t>(m_active_ny) *
			   static_cast<uint64_t>(m_active_nz))
			: 0u;
	}
	[[nodiscard]] uint64_t allocated_cell_count() const noexcept {
		return m_has_storage
			? (static_cast<uint64_t>(m_desc.nx) *
			   static_cast<uint64_t>(m_desc.ny) *
			   static_cast<uint64_t>(m_desc.nz))
			: 0u;
	}
	[[nodiscard]] float active_cell_size() const noexcept;
	[[nodiscard]] uint32_t active_nx() const noexcept { return m_active_nx; }
	[[nodiscard]] uint32_t active_ny() const noexcept { return m_active_ny; }
	[[nodiscard]] uint32_t active_nz() const noexcept { return m_active_nz; }
	[[nodiscard]] uint32_t allocated_nx() const noexcept { return m_has_storage ? m_desc.nx : 0u; }
	[[nodiscard]] uint32_t allocated_ny() const noexcept { return m_has_storage ? m_desc.ny : 0u; }
	[[nodiscard]] uint32_t allocated_nz() const noexcept { return m_has_storage ? m_desc.nz : 0u; }
	[[nodiscard]] gpu::BufferHandle gpu_active_vel_buffer() const noexcept { return m_gpu_ready ? m_gpu_vel[m_active_buf] : gpu::BufferHandle{}; }

private:
	[[nodiscard]] const AirWakeCell *active_cells() const noexcept;
	[[nodiscard]] AirWakeCell *active_cells_mut() noexcept;
	[[nodiscard]] AirWakeCell *scratch_cells_mut() noexcept;
	[[nodiscard]] math::SimdVec3 sample_active_trilinear(const matter::SpacePos &world_pos) const noexcept;
	void clear_storage() noexcept;
	void wait_gpu_before_write() noexcept;
	void resample_grid(uint32_t nx, uint32_t ny, uint32_t nz) noexcept;
	void diffuse_cpu(float dt) noexcept;
	void advect_vorticity_cpu(float dt, math::SimdVec3 ambient_wind) noexcept;
	void project_cpu() noexcept;
	void refresh_curl_cpu() noexcept;
	[[nodiscard]] Result<void> step_gpu(float dt, math::SimdVec3 ambient_wind, double *out_gpu_ms) noexcept;
	[[nodiscard]] float compute_live_divergence_rms() const noexcept;
	[[nodiscard]] float compute_cached_pre_div_rms() const noexcept;
	[[nodiscard]] bool init_gpu(
		uint64_t cell_count,
		gpu::MetalRuntime *metal_runtime,
		const char *metallib_path) noexcept;

	bool m_active = false;
	bool m_has_storage = false;
	bool m_gpu_ready = false;
	bool m_last_step_used_gpu = false;
	bool m_has_projection_div = false;
	uint32_t m_active_buf = 0u;
	uint32_t m_active_nx = 0u;
	uint32_t m_active_ny = 0u;
	uint32_t m_active_nz = 0u;

	AirWakeGridDesc m_desc{};

	core::AlignedBuffer<AirWakeCell, 64> m_cpu_vel[2];
	core::AlignedBuffer<float, 64> m_cpu_div;
	core::AlignedBuffer<float, 64> m_cpu_p;

	gpu::MetalRuntime *m_metal = nullptr;
	gpu::PipelineHandle m_pso_diffuse{};
	gpu::PipelineHandle m_pso_advect{};
	gpu::PipelineHandle m_pso_divergence{};
	gpu::PipelineHandle m_pso_jacobi{};
	gpu::PipelineHandle m_pso_project{};
	gpu::PipelineHandle m_pso_curl{};
	gpu::BufferHandle m_gpu_vel[2]{};
	gpu::BufferHandle m_gpu_div{};
	gpu::BufferHandle m_gpu_p[2]{};
	AirWakeCell *m_gpu_vel_ptr[2]{nullptr, nullptr};
	_Float16 *m_gpu_div_ptr = nullptr;
	_Float16 *m_gpu_p_ptr[2]{nullptr, nullptr};
};

} // namespace boil::fluid

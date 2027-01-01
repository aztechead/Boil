// Boil Physics Engine — Layer 5A Native Metal 4 GPU Massive Rigid-Body Batch Solver
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>
#include <boil/result.hpp>

#include "L1_substrate/metal_runtime.hpp"
#include "boil_common.h"

#include <cstdint>
#include <span>
#include <vector>

namespace boil::rigid {

/// Configuration for MetalRigidBatchSolver shared UMA SoA buffers and Jacobi solver parameters.
struct RigidBatchConfig {
	uint32_t max_bodies = 16'384u;
	uint32_t hash_table_size = 0u;      ///< 0 = auto-size to clamp(next_pow2(max_bodies * 2), 4096, kMaxHashTableSize)
	float cell_size = 0.75f;            ///< Recommended >= 2 * max_radius for minimal neighbor stencil coverage
	float bound_xz = 24.0f;             ///< Half-width of XZ containment box around origin
	float restitution = 0.15f;
	float friction = 0.4f;
	float damping = 0.05f;
	float relax = 0.85f;
	float max_corr = 0.25f;
	uint32_t jacobi_iters = 4u;         ///< Simultaneous Jacobi collision passes per substep
	const char *metallib_path = nullptr; ///< Optional precompiled .metallib archive
	const char *msl_source_path = nullptr; ///< Optional .metal source path when metallib_path is null
};

/// Native Metal 4 GPU massive rigid-body batch solver for dense sphere / bounding-sphere swarms.
/// Keeps pos_radius, vel_invmass, sorted spatial buffers, cell_range, and cell_key resident in
/// shared UMA buffers with zero CPU readback during multi-step GPU execution.
/// Falls back cleanly to CPU if runtime is null.
class MetalRigidBatchSolver {
public:
	static constexpr uint32_t kGroupSize = 256u;
	static constexpr uint32_t kScanElemsPerThread = 4u;
	static constexpr uint32_t kScanBlockSize = kGroupSize * kScanElemsPerThread;
	static constexpr uint32_t kMaxHashTableSize = 1'048'576u;

	MetalRigidBatchSolver() noexcept = default;
	~MetalRigidBatchSolver() noexcept;

	MetalRigidBatchSolver(const MetalRigidBatchSolver &) = delete;
	MetalRigidBatchSolver &operator=(const MetalRigidBatchSolver &) = delete;
	MetalRigidBatchSolver(MetalRigidBatchSolver &&other) noexcept;
	MetalRigidBatchSolver &operator=(MetalRigidBatchSolver &&other) noexcept;

	/// Initializes shared UMA GPU buffers and Metal compute pipelines (or CPU fallback if runtime == nullptr).
	[[nodiscard]] Result<void> init(
		gpu::MetalRuntime *runtime,
		const RigidBatchConfig &config = RigidBatchConfig{}) noexcept;

	/// Releases all GPU buffers held by this solver (does not destroy the borrowed MetalRuntime).
	void release() noexcept;

	/// Uploads initial body state into the active front buffer (zero-copy UMA write on Apple Silicon).
	[[nodiscard]] Result<void> upload_bodies(
		std::span<const BoilVec4f> pos_radius,
		std::span<const BoilVec4f> vel_invmass) noexcept;

	/// Steps `count` dynamic rigid bodies for `substeps` substeps over total step duration `dt`.
	/// Executes entirely on the GPU in a single batched Metal 4 command buffer when active.
	/// Writes measured GPU execution duration (or CPU fallback wall duration) into `*out_gpu_ms`.
	[[nodiscard]] Result<void> step_gpu(
		uint32_t count,
		float dt,
		float gravity,
		float floor_y,
		uint32_t substeps = 1u,
		double *out_gpu_ms = nullptr) noexcept;

	/// Zero-copy view of the current active pos_radius buffer (xyz = position, w = radius).
	[[nodiscard]] std::span<BoilVec4f> positions() noexcept;
	[[nodiscard]] std::span<const BoilVec4f> positions() const noexcept;

	/// Zero-copy view of the current active vel_invmass buffer (xyz = velocity, w = inv_mass).
	[[nodiscard]] std::span<BoilVec4f> velocities() noexcept;
	[[nodiscard]] std::span<const BoilVec4f> velocities() const noexcept;

	[[nodiscard]] bool is_initialized() const noexcept { return m_initialized; }
	[[nodiscard]] bool using_gpu() const noexcept { return m_using_gpu; }
	[[nodiscard]] uint32_t max_bodies() const noexcept { return m_config.max_bodies; }
	[[nodiscard]] uint32_t hash_table_size() const noexcept { return m_config.hash_table_size; }
	[[nodiscard]] const char *last_error() const noexcept;

private:
	[[nodiscard]] Result<void> init_gpu_pipelines() noexcept;
	[[nodiscard]] Result<void> step_cpu_fallback(
		uint32_t count,
		float dt,
		float gravity,
		float floor_y,
		uint32_t substeps,
		double *out_ms) noexcept;

	gpu::MetalRuntime *m_runtime = nullptr;
	RigidBatchConfig m_config{};
	bool m_initialized = false;
	bool m_using_gpu = false;
	uint32_t m_front_index = 0u;
	uint32_t m_block_count = 0u;

	// Shared UMA GPU buffers (unsorted canonical state + ping-pong sorted Jacobi state).
	gpu::BufferHandle m_pos_radius{};
	gpu::BufferHandle m_vel_invmass{};
	gpu::BufferHandle m_pos_sorted[2]{};
	gpu::BufferHandle m_vel_sorted[2]{};
	gpu::BufferHandle m_grid_cell{};
	gpu::BufferHandle m_cell_slot{};
	gpu::BufferHandle m_cell_key{};
	gpu::BufferHandle m_cell_count{};
	gpu::BufferHandle m_cell_range{};
	gpu::BufferHandle m_block_sums{};
	gpu::BufferHandle m_sorted_bodies{};
	gpu::BufferHandle m_max_radius_bits{};
	gpu::BufferHandle m_contact_counts{};

	gpu::PipelineHandle m_pso_clear{};
	gpu::PipelineHandle m_pso_integrate_hash{};
	gpu::PipelineHandle m_pso_scan_local{};
	gpu::PipelineHandle m_pso_scan_blocks{};
	gpu::PipelineHandle m_pso_scan_add{};
	gpu::PipelineHandle m_pso_scatter{};
	gpu::PipelineHandle m_pso_sort_buckets{};
	gpu::PipelineHandle m_pso_count_contacts{};
	gpu::PipelineHandle m_pso_jacobi{};
	gpu::PipelineHandle m_pso_unsort{};

	std::vector<gpu::DispatchDesc> m_dispatch_scratch;
	std::vector<gpu::BufferBinding> m_binding_scratch;

	// CPU fallback storage (allocated only when runtime == nullptr).
	struct CpuCellCoord { int32_t x = 0, y = 0, z = 0; };
	std::vector<BoilVec4f> m_cpu_pos[2];
	std::vector<BoilVec4f> m_cpu_vel[2];
	std::vector<uint32_t> m_cpu_cell;
	std::vector<CpuCellCoord> m_cpu_cell_coord;
	std::vector<uint32_t> m_cpu_slot;
	std::vector<uint32_t> m_cpu_count;
	std::vector<uint32_t> m_cpu_start;
	std::vector<uint32_t> m_cpu_end;
	std::vector<uint32_t> m_cpu_sorted;
	std::vector<uint32_t> m_cpu_contact_count;
};

} // namespace boil::rigid

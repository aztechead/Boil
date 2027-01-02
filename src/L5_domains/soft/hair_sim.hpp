// Boil Physics Engine — Layer 5 Strand Hair Solver (Cosserat / LRA, CPU + Metal 4 GPU)
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L1_substrate/metal_runtime.hpp"
#include "L3_matter/space_coord.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::soft {

struct HairSphereCollider {
	math::SimdVec3 center = math::SimdVec3::zero();
	float radius = 0.0f;
};

struct HairConfig {
	uint32_t gpu_vertex_threshold = 2048u;
	uint32_t substeps = 2u;
	uint32_t iterations = 4u;
	float linear_damping = 0.08f;
	float stretch_compliance = 0.0f;
	float bend_compliance = 1e-4f;
	float lra_slack = 0.02f;
	float hair_radius = 0.002f;
	float sphere_friction = 0.25f;
	math::SimdVec3 wind_vel = math::SimdVec3::zero();
	float air_density = 0.0f;
};

struct HairStepParams {
	float dt = 1.0f / 60.0f;
	math::SimdVec3 gravity = math::SimdVec3(0.0f, -9.80665f, 0.0f);
};

/// Guide-strand hair solver with scalp-root pinning, segment inextensibility, LRA limits,
/// rotation-invariant Cosserat/skip-edge bend stiffness, head spheres, and adaptive Metal 4 dispatch.
class BOIL_EXPORT HairSim {
public:
	HairSim() noexcept;
	~HairSim() noexcept;

	HairSim(const HairSim &) = delete;
	HairSim &operator=(const HairSim &) = delete;
	HairSim(HairSim &&other) noexcept;
	HairSim &operator=(HairSim &&other) noexcept;

	void clear() noexcept;
	void set_config(const HairConfig &cfg) noexcept { m_config = cfg; }
	[[nodiscard]] const HairConfig &config() const noexcept { return m_config; }
	void set_wind(math::SimdVec3 wind_vel, float air_density) noexcept;

	void set_origin(const matter::SpacePos &origin) noexcept { m_origin = origin; }
	[[nodiscard]] const matter::SpacePos &origin() const noexcept { return m_origin; }

	[[nodiscard]] Result<void> reserve(std::size_t strand_cap, std::size_t vert_cap) noexcept;
	[[nodiscard]] Result<uint32_t> add_strand(
		std::span<const math::SimdVec3> local_points,
		float mass_per_vertex,
		bool pin_root = true) noexcept;

	[[nodiscard]] Result<void> add_sphere_collider(math::SimdVec3 center, float radius) noexcept;
	bool set_sphere_collider(uint32_t index, math::SimdVec3 center, float radius) noexcept;
	void clear_sphere_colliders() noexcept;
	void clear_head_colliders() noexcept;
	[[nodiscard]] Result<void> set_single_head_collider(math::SimdVec3 local_center, float radius) noexcept;
	[[nodiscard]] std::span<const HairSphereCollider> sphere_colliders() const noexcept { return m_spheres.span(); }

	void set_vertex_position(uint32_t v, math::SimdVec3 local_pos) noexcept;
	void sync_from_gpu() const noexcept {
		if (m_gpu.dirty_cpu_from_gpu) {
			if (m_gpu.runtime != nullptr && m_gpu.runtime->has_pending_async()) {
				(void)m_gpu.runtime->wait_pending_async();
			}
			sync_from_gpu_slow();
		}
	}
	void detach_metal() noexcept;

	[[nodiscard]] Result<void> step(
		const HairStepParams &params,
		substrate::JobScheduler *scheduler = nullptr,
		gpu::MetalRuntime *metal = nullptr) noexcept;

	[[nodiscard]] uint32_t strand_count() const noexcept {
		return m_strand_offsets.empty() ? 0u : static_cast<uint32_t>(m_strand_offsets.size() - 1u);
	}
	[[nodiscard]] uint32_t vertex_count() const noexcept { return static_cast<uint32_t>(m_pos_x.size()); }
	[[nodiscard]] uint32_t strand_offset(uint32_t s) const noexcept { return m_strand_offsets[s]; }
	[[nodiscard]] std::span<const uint32_t> strand_offsets() const noexcept { return m_strand_offsets.span(); }
	[[nodiscard]] uint32_t strand_vertex_count(uint32_t s) const noexcept {
		return m_strand_offsets[s + 1u] - m_strand_offsets[s];
	}
	[[nodiscard]] math::SimdVec3 vertex_pos(uint32_t v) const noexcept {
		sync_from_gpu();
		return math::SimdVec3(m_pos_x[v], m_pos_y[v], m_pos_z[v]);
	}
	[[nodiscard]] math::SimdVec3 vertex_vel(uint32_t v) const noexcept {
		sync_from_gpu();
		return math::SimdVec3(m_vel_x[v], m_vel_y[v], m_vel_z[v]);
	}
	void restore_vertex_state(uint32_t v, math::SimdVec3 pos, math::SimdVec3 vel) noexcept {
		if (v < m_pos_x.size()) {
			m_pos_x[v] = pos.x(); m_pos_y[v] = pos.y(); m_pos_z[v] = pos.z();
			m_prev_x[v] = pos.x(); m_prev_y[v] = pos.y(); m_prev_z[v] = pos.z();
			m_vel_x[v] = vel.x(); m_vel_y[v] = vel.y(); m_vel_z[v] = vel.z();
			m_gpu.dirty_verts = true; m_gpu.dirty_gpu_from_cpu = true; m_gpu.dirty_cpu_from_gpu = false;
		}
	}
	[[nodiscard]] float lra_rest_length(uint32_t v) const noexcept { return m_lra_rest_len[v]; }
	[[nodiscard]] spatial::SpaceBounds aggregate_bounds() const noexcept;
	[[nodiscard]] bool all_finite() const noexcept;
	[[nodiscard]] bool last_used_gpu() const noexcept { return m_last_used_gpu; }
	[[nodiscard]] double last_gpu_ms() const noexcept { return m_last_gpu_ms; }
	[[nodiscard]] gpu::BufferHandle gpu_pos_buffer(uint32_t axis) const noexcept {
		if (axis == 0u) return m_gpu.pos_x;
		if (axis == 1u) return m_gpu.pos_y;
		if (axis == 2u) return m_gpu.pos_z;
		return gpu::BufferHandle{};
	}
	[[nodiscard]] bool gpu_active() const noexcept { return m_gpu.runtime != nullptr && m_gpu.dirty_cpu_from_gpu; }

private:
	struct GpuState {
		gpu::MetalRuntime *runtime = nullptr;
		gpu::PipelineHandle pso_step{};
		gpu::BufferHandle pos_x{}, pos_y{}, pos_z{};
		gpu::BufferHandle prev_x{}, prev_y{}, prev_z{};
		gpu::BufferHandle vel_x{}, vel_y{}, vel_z{};
		gpu::BufferHandle inv_mass{};
		gpu::BufferHandle strand_offsets{};
		gpu::BufferHandle seg_rest_len{};
		gpu::BufferHandle skip_rest_len{};
		gpu::BufferHandle lra_rest_len{};
		gpu::BufferHandle spheres{};
		core::AlignedBuffer<gpu::DispatchDesc, 16> descs;
		uint32_t vert_cap = 0u;
		uint32_t strand_cap = 0u;
		uint32_t sphere_cap = 0u;
		bool dirty_verts = true;
		bool dirty_topology = true;
		bool dirty_spheres = true;
		bool dirty_gpu_from_cpu = true;
		mutable bool dirty_cpu_from_gpu = false;
	};

	void step_strand_cpu(uint32_t strand_idx, float dt, float inv_dt, float damping, math::SimdVec3 accel) noexcept;
	[[nodiscard]] Result<void> step_cpu(float dt, math::SimdVec3 gravity, substrate::JobScheduler *scheduler) noexcept;
	[[nodiscard]] Result<void> step_gpu(float dt, math::SimdVec3 gravity, gpu::MetalRuntime *metal) noexcept;
	[[nodiscard]] bool ensure_gpu_ready(gpu::MetalRuntime *metal) noexcept;
	void sync_from_gpu_slow() const noexcept;
	void release_gpu_buffers() noexcept;

	mutable core::AlignedBuffer<float, 64> m_pos_x, m_pos_y, m_pos_z;
	mutable core::AlignedBuffer<float, 64> m_prev_x, m_prev_y, m_prev_z;
	mutable core::AlignedBuffer<float, 64> m_vel_x, m_vel_y, m_vel_z;
	core::AlignedBuffer<float, 64> m_inv_mass;
	core::AlignedBuffer<uint32_t, 64> m_strand_offsets;
	core::AlignedBuffer<float, 64> m_seg_rest_len;
	core::AlignedBuffer<float, 64> m_skip_rest_len;
	core::AlignedBuffer<float, 64> m_lra_rest_len;
	core::AlignedBuffer<HairSphereCollider, 16> m_spheres;

	HairConfig m_config{};
	matter::SpacePos m_origin = matter::SpacePos::origin();
	bool m_last_used_gpu = false;
	double m_last_gpu_ms = 0.0;
	GpuState m_gpu{};
};

} // namespace boil::soft

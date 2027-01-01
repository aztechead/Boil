// Boil Physics Engine — Layer 5 Compact SoA XPBD Soft Body Metal 4 GPU Backend
// SPDX-License-Identifier: MIT

#include "L5_domains/soft/soft_body.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace boil::soft {
namespace {

inline constexpr uint32_t kXpbdGroupSize = 256u;
inline constexpr uint32_t kEdgeTensionOnly = 1u;

struct alignas(16) GpuVec4f { float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f; };
struct alignas(16) GpuSphere { float cx = 0.0f, cy = 0.0f, cz = 0.0f, radius = 0.0f; };
struct alignas(16) GpuEdge { uint32_t v0 = 0u, v1 = 0u; float rest_len = 0.0f, compliance = 0.0f; uint32_t flags = 0u, _p0 = 0u, _p1 = 0u, _p2 = 0u; };
struct alignas(16) GpuBend { uint32_t v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u; float rest_angle = 0.0f, compliance = 0.0f, _p0 = 0u, _p1 = 0u; };
struct alignas(16) GpuPredictParams { uint32_t vert_count = 0u; float dt = 0.0f, damping = 1.0f, drag_coeff = 0.0f; GpuVec4f accel{}, wind_vel{}; };
struct alignas(16) GpuFinalizeParams { uint32_t vert_count = 0u; float inv_dt = 0.0f, floor_y = 0.0f; uint32_t has_floor = 0u; float restitution = 0.0f, friction = 0.0f; uint32_t sphere_count = 0u, _p0 = 0u; };

static_assert(sizeof(GpuSphere) == 16 && sizeof(GpuEdge) == 32 && sizeof(GpuBend) == 32);
static_assert(sizeof(GpuPredictParams) == 48 && sizeof(GpuFinalizeParams) == 32);

[[nodiscard]] inline bool ensure_shared_buf(
	gpu::MetalRuntime *metal, gpu::BufferHandle &io_buf, uint64_t min_bytes) noexcept {
	const uint64_t req = std::max<uint64_t>(min_bytes, 16u);
	if (io_buf.is_valid() && metal->buffer_size(io_buf) >= req) return true;
	if (io_buf.is_valid()) { metal->destroy_buffer(io_buf); io_buf = gpu::BufferHandle{}; }
	auto created = metal->create_shared_buffer(req);
	if (!created.ok()) return false;
	io_buf = created.value();
	return true;
}

} // namespace

void SoftBodySim::detach_metal() noexcept {
	sync_from_gpu();
	release_gpu_buffers();
}

void SoftBodySim::release_gpu_buffers() noexcept {
	if (m_gpu.runtime != nullptr) {
		auto *rt = m_gpu.runtime;
		auto kill = [rt](gpu::BufferHandle &h) noexcept {
			if (h.is_valid()) { rt->destroy_buffer(h); h = gpu::BufferHandle{}; }
		};
		kill(m_gpu.pos_x); kill(m_gpu.pos_y); kill(m_gpu.pos_z);
		kill(m_gpu.prev_x); kill(m_gpu.prev_y); kill(m_gpu.prev_z);
		kill(m_gpu.vel_x); kill(m_gpu.vel_y); kill(m_gpu.vel_z);
		kill(m_gpu.inv_mass); kill(m_gpu.edges); kill(m_gpu.edge_lambda);
		kill(m_gpu.bends); kill(m_gpu.bend_lambda); kill(m_gpu.spheres);
	}
	m_gpu = GpuState{};
	m_gpu_dirty_cpu = false;
}

void SoftBodySim::sync_from_gpu_slow() const noexcept {
	if (!m_gpu_dirty_cpu) return;
	if (m_gpu.runtime != nullptr && m_gpu.pos_x.is_valid() && vertex_count() > 0u) {
		auto *rt = m_gpu.runtime;
		if (rt->is_deferred_batch_active() && !rt->flush_deferred_batch().ok()) return;
		const std::size_t nb = static_cast<std::size_t>(vertex_count()) * sizeof(float);
		std::memcpy(m_pos_x.data(), rt->buffer_contents(m_gpu.pos_x), nb);
		std::memcpy(m_pos_y.data(), rt->buffer_contents(m_gpu.pos_y), nb);
		std::memcpy(m_pos_z.data(), rt->buffer_contents(m_gpu.pos_z), nb);
		std::memcpy(m_prev_x.data(), rt->buffer_contents(m_gpu.prev_x), nb);
		std::memcpy(m_prev_y.data(), rt->buffer_contents(m_gpu.prev_y), nb);
		std::memcpy(m_prev_z.data(), rt->buffer_contents(m_gpu.prev_z), nb);
		std::memcpy(m_vel_x.data(), rt->buffer_contents(m_gpu.vel_x), nb);
		std::memcpy(m_vel_y.data(), rt->buffer_contents(m_gpu.vel_y), nb);
		std::memcpy(m_vel_z.data(), rt->buffer_contents(m_gpu.vel_z), nb);
	}
	m_gpu_dirty_cpu = false;
}

bool SoftBodySim::ensure_gpu_ready(gpu::MetalRuntime *metal) noexcept {
	if (m_gpu.runtime != metal) {
		sync_from_gpu();
		release_gpu_buffers();
		auto p0 = metal->create_pipeline("boil_xpbd_predict");
		auto p1 = metal->create_pipeline("boil_xpbd_edge_batch");
		auto p2 = metal->create_pipeline("boil_xpbd_finalize");
		if (!p0.ok() || !p1.ok() || !p2.ok()) return false;
		auto pb = metal->create_pipeline("boil_xpbd_bend_batch");
		m_gpu.runtime = metal;
		m_gpu.pso_predict = p0.value();
		m_gpu.pso_edge = p1.value();
		m_gpu.pso_bend = pb.ok() ? pb.value() : gpu::PipelineHandle{};
		m_gpu.pso_finalize = p2.value();
		m_gpu.dirty_verts = m_gpu.dirty_edges = m_gpu.dirty_bends = m_gpu.dirty_spheres = m_gpu.dirty_tris = true;
	}
	if (!m_bends_colored.empty() && !m_gpu.pso_bend.is_valid()) {
		auto pb = metal->create_pipeline("boil_xpbd_bend_batch");
		if (!pb.ok()) return false;
		m_gpu.pso_bend = pb.value();
	}

	const uint64_t vb = static_cast<uint64_t>(vertex_count()) * sizeof(float);
	const uint64_t ne = static_cast<uint64_t>(m_edges_colored.size());
	const uint64_t nb_c = static_cast<uint64_t>(m_bends_colored.size());
	const uint64_t ns = static_cast<uint64_t>(m_spheres.size());

	const bool ok =
		ensure_shared_buf(metal, m_gpu.pos_x, vb) && ensure_shared_buf(metal, m_gpu.pos_y, vb) && ensure_shared_buf(metal, m_gpu.pos_z, vb) &&
		ensure_shared_buf(metal, m_gpu.prev_x, vb) && ensure_shared_buf(metal, m_gpu.prev_y, vb) && ensure_shared_buf(metal, m_gpu.prev_z, vb) &&
		ensure_shared_buf(metal, m_gpu.vel_x, vb) && ensure_shared_buf(metal, m_gpu.vel_y, vb) && ensure_shared_buf(metal, m_gpu.vel_z, vb) &&
		ensure_shared_buf(metal, m_gpu.inv_mass, vb) && ensure_shared_buf(metal, m_gpu.edges, ne * sizeof(GpuEdge)) &&
		ensure_shared_buf(metal, m_gpu.edge_lambda, ne * sizeof(float)) &&
		ensure_shared_buf(metal, m_gpu.bends, nb_c * sizeof(GpuBend)) &&
		ensure_shared_buf(metal, m_gpu.bend_lambda, nb_c * sizeof(float)) &&
		ensure_shared_buf(metal, m_gpu.spheres, ns * sizeof(GpuSphere));
	if (!ok) return false;

	if (m_gpu.dirty_verts) {
		const std::size_t nbytes = static_cast<std::size_t>(vb);
		std::memcpy(metal->buffer_contents(m_gpu.pos_x), m_pos_x.data(), nbytes);
		std::memcpy(metal->buffer_contents(m_gpu.pos_y), m_pos_y.data(), nbytes);
		std::memcpy(metal->buffer_contents(m_gpu.pos_z), m_pos_z.data(), nbytes);
		std::memcpy(metal->buffer_contents(m_gpu.prev_x), m_prev_x.data(), nbytes);
		std::memcpy(metal->buffer_contents(m_gpu.prev_y), m_prev_y.data(), nbytes);
		std::memcpy(metal->buffer_contents(m_gpu.prev_z), m_prev_z.data(), nbytes);
		std::memcpy(metal->buffer_contents(m_gpu.vel_x), m_vel_x.data(), nbytes);
		std::memcpy(metal->buffer_contents(m_gpu.vel_y), m_vel_y.data(), nbytes);
		std::memcpy(metal->buffer_contents(m_gpu.vel_z), m_vel_z.data(), nbytes);
		std::memcpy(metal->buffer_contents(m_gpu.inv_mass), m_inv_mass.data(), nbytes);
		m_gpu.dirty_verts = false;
	}
	if (m_gpu.dirty_edges) {
		auto *dst = static_cast<GpuEdge *>(metal->buffer_contents(m_gpu.edges));
		for (uint32_t i = 0u; i < static_cast<uint32_t>(ne); ++i) {
			const EdgeConstraint &e = m_edges_colored[i];
			dst[i] = GpuEdge{e.v0, e.v1, e.rest_len, e.compliance, e.tension_only ? kEdgeTensionOnly : 0u, 0u, 0u, 0u};
		}
		std::memset(metal->buffer_contents(m_gpu.edge_lambda), 0, std::max<std::size_t>(static_cast<std::size_t>(ne) * sizeof(float), 16u));
		m_gpu.dirty_edges = false;
	}
	if (m_gpu.dirty_bends) {
		auto *dst = static_cast<GpuBend *>(metal->buffer_contents(m_gpu.bends));
		for (uint32_t i = 0u; i < static_cast<uint32_t>(nb_c); ++i) {
			const BendConstraint &b = m_bends_colored[i];
			dst[i] = GpuBend{b.v0, b.v1, b.v2, b.v3, b.rest_angle, b.compliance, 0u, 0u};
		}
		std::memset(metal->buffer_contents(m_gpu.bend_lambda), 0, std::max<std::size_t>(static_cast<std::size_t>(nb_c) * sizeof(float), 16u));
		m_gpu.dirty_bends = false;
	}
	if (m_gpu.dirty_spheres) {
		auto *dst = static_cast<GpuSphere *>(metal->buffer_contents(m_gpu.spheres));
		if (ns == 0u) dst[0] = GpuSphere{};
		else for (uint32_t i = 0u; i < static_cast<uint32_t>(ns); ++i) dst[i] = {m_spheres[i].center.x(), m_spheres[i].center.y(), m_spheres[i].center.z(), m_spheres[i].radius};
		m_gpu.dirty_spheres = false;
	}
	if (m_gpu.dirty_tris) {
		const uint32_t nv = vertex_count();
		if (!m_tris.empty() && nv > 0u) {
			sync_from_gpu();
			float total_area = 0.0f;
			for (const TriangleFace &tri : m_tris.span()) {
				const math::SimdVec3 p0(m_pos_x[tri.v0], m_pos_y[tri.v0], m_pos_z[tri.v0]);
				const math::SimdVec3 e1 = math::SimdVec3(m_pos_x[tri.v1], m_pos_y[tri.v1], m_pos_z[tri.v1]) - p0;
				const math::SimdVec3 e2 = math::SimdVec3(m_pos_x[tri.v2], m_pos_y[tri.v2], m_pos_z[tri.v2]) - p0;
				total_area += 0.5f * math::SimdVec3::cross(e1, e2).length();
			}
			m_gpu.avg_vert_area = total_area / static_cast<float>(nv);
		} else {
			m_gpu.avg_vert_area = 0.02f;
		}
		m_gpu.dirty_tris = false;
	}
	return true;
}

Result<void> SoftBodySim::step_gpu(float dt, math::SimdVec3 gravity, gpu::MetalRuntime *metal) noexcept {
	const uint32_t nv = vertex_count(), substeps = std::max(1u, m_config.substeps), iters = std::max(1u, m_config.iterations);
	if (m_step_start_x.size() != nv &&
	    (m_step_start_x.try_resize(nv) != ErrorCode::Ok ||
	     m_step_start_y.try_resize(nv) != ErrorCode::Ok ||
	     m_step_start_z.try_resize(nv) != ErrorCode::Ok)) {
		return ErrorCode::OutOfMemory;
	}
	if (nv > 0u) {
		const std::size_t nb = static_cast<std::size_t>(nv) * sizeof(float);
		if (m_gpu_dirty_cpu && m_gpu.runtime == metal && m_gpu.pos_x.is_valid()) {
			if (metal->is_deferred_batch_active() && !metal->flush_deferred_batch().ok()) {
				return ErrorCode::InvalidState;
			}
			std::memcpy(m_step_start_x.data(), metal->buffer_contents(m_gpu.pos_x), nb);
			std::memcpy(m_step_start_y.data(), metal->buffer_contents(m_gpu.pos_y), nb);
			std::memcpy(m_step_start_z.data(), metal->buffer_contents(m_gpu.pos_z), nb);
		} else {
			std::memcpy(m_step_start_x.data(), m_pos_x.data(), nb);
			std::memcpy(m_step_start_y.data(), m_pos_y.data(), nb);
			std::memcpy(m_step_start_z.data(), m_pos_z.data(), nb);
		}
	}
	const uint32_t ncolors = static_cast<uint32_t>(m_color_ranges.size());
	const uint32_t nbcolors = static_cast<uint32_t>(m_bend_color_ranges.size());
	const float dt_sub = dt / static_cast<float>(substeps), inv_dt = 1.0f / dt_sub, inv_dt_sq = inv_dt * inv_dt;
	const float damping = std::exp(-std::max(0.0f, m_config.linear_damping) * dt_sub);

	const gpu::BufferBinding pred_b[10] = {
		{0u, m_gpu.pos_x, 0u}, {1u, m_gpu.pos_y, 0u}, {2u, m_gpu.pos_z, 0u},
		{3u, m_gpu.prev_x, 0u}, {4u, m_gpu.prev_y, 0u}, {5u, m_gpu.prev_z, 0u},
		{6u, m_gpu.vel_x, 0u}, {7u, m_gpu.vel_y, 0u}, {8u, m_gpu.vel_z, 0u}, {9u, m_gpu.inv_mass, 0u},
	};
	const gpu::BufferBinding edge_b[6] = {
		{0u, m_gpu.pos_x, 0u}, {1u, m_gpu.pos_y, 0u}, {2u, m_gpu.pos_z, 0u},
		{3u, m_gpu.inv_mass, 0u}, {4u, m_gpu.edges, 0u}, {5u, m_gpu.edge_lambda, 0u},
	};
	const gpu::BufferBinding bend_b[6] = {
		{0u, m_gpu.pos_x, 0u}, {1u, m_gpu.pos_y, 0u}, {2u, m_gpu.pos_z, 0u},
		{3u, m_gpu.inv_mass, 0u}, {4u, m_gpu.bends, 0u}, {5u, m_gpu.bend_lambda, 0u},
	};
	const gpu::BufferBinding fin_b[11] = {
		{0u, m_gpu.pos_x, 0u}, {1u, m_gpu.pos_y, 0u}, {2u, m_gpu.pos_z, 0u},
		{3u, m_gpu.prev_x, 0u}, {4u, m_gpu.prev_y, 0u}, {5u, m_gpu.prev_z, 0u},
		{6u, m_gpu.vel_x, 0u}, {7u, m_gpu.vel_y, 0u}, {8u, m_gpu.vel_z, 0u},
		{9u, m_gpu.inv_mass, 0u}, {10u, m_gpu.spheres, 0u},
	};

	const float eff_drag = std::max(0.0f, m_config.drag_coeff) * m_gpu.avg_vert_area;
	const GpuPredictParams pred_p{nv, dt_sub, damping, eff_drag, {gravity.x(), gravity.y(), gravity.z(), 0.0f},
	                              {m_config.wind_vel.x(), m_config.wind_vel.y(), m_config.wind_vel.z(), m_config.air_density}};
	const GpuFinalizeParams fin_p{nv, inv_dt, m_config.floor_y, m_config.has_floor ? 1u : 0u,
	                              m_config.floor_restitution, m_config.floor_friction, static_cast<uint32_t>(m_spheres.size()), 0u};

	const std::size_t ep_count = static_cast<std::size_t>(iters) * ncolors;
	const std::size_t bp_count = static_cast<std::size_t>(iters) * nbcolors;
	const std::size_t total_descs = static_cast<std::size_t>(substeps) * (2u + ep_count + bp_count);

	m_gpu.edge_params.clear();
	m_gpu.bend_params.clear();
	m_gpu.descs.clear();
	if (m_gpu.edge_params.try_reserve(ep_count) != ErrorCode::Ok ||
	    m_gpu.bend_params.try_reserve(bp_count) != ErrorCode::Ok ||
	    m_gpu.descs.try_reserve(total_descs) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}

	for (uint32_t it = 0u; it < iters; ++it) {
		const uint32_t fi = (it == 0u) ? 1u : 0u;
		for (const ColorRange &cr : m_color_ranges.span()) (void)m_gpu.edge_params.try_push_back({cr.offset, cr.count, inv_dt_sq, fi});
		for (const ColorRange &br : m_bend_color_ranges.span()) (void)m_gpu.bend_params.try_push_back({br.offset, br.count, inv_dt_sq, fi});
	}

	for (uint32_t s = 0u; s < substeps; ++s) {
		(void)m_gpu.descs.try_push_back({m_gpu.pso_predict, nv, 1u, 1u, kXpbdGroupSize, 1u, 1u, pred_b, 10u, &pred_p, sizeof(pred_p), 10u});
		for (uint32_t it = 0u; it < iters; ++it) {
			const uint32_t e_base = it * ncolors;
			for (uint32_t c = 0u; c < ncolors; ++c) {
				const GpuConstraintParams &ep = m_gpu.edge_params[e_base + c];
				(void)m_gpu.descs.try_push_back({m_gpu.pso_edge, ep.count, 1u, 1u, kXpbdGroupSize, 1u, 1u, edge_b, 6u, &ep, sizeof(GpuConstraintParams), 6u});
			}
			const uint32_t b_base = it * nbcolors;
			for (uint32_t c = 0u; c < nbcolors; ++c) {
				const GpuConstraintParams &bp = m_gpu.bend_params[b_base + c];
				(void)m_gpu.descs.try_push_back({m_gpu.pso_bend, bp.count, 1u, 1u, kXpbdGroupSize, 1u, 1u, bend_b, 6u, &bp, sizeof(GpuConstraintParams), 6u});
			}
		}
		(void)m_gpu.descs.try_push_back({m_gpu.pso_finalize, nv, 1u, 1u, kXpbdGroupSize, 1u, 1u, fin_b, 11u, &fin_p, sizeof(fin_p), 11u});
	}

	double gpu_ms = 0.0;
	if (const auto dr = metal->dispatch_batch_sync(m_gpu.descs.data(), static_cast<uint32_t>(m_gpu.descs.size()), &gpu_ms); !dr.ok()) {
		return dr;
	}
	m_last_gpu_ms = gpu_ms;
	// Lazy readback: positions/velocities stay resident on GPU until CPU accesses them via sync_from_gpu().
	return Result<void>::success();
}

} // namespace boil::soft

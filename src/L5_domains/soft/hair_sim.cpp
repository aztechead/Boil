// Boil Physics Engine — Layer 5 Strand Hair Solver Implementation (CPU + Metal 4 GPU)
// SPDX-License-Identifier: MIT

#include "L5_domains/soft/hair_sim.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace boil::soft {
namespace {

inline constexpr uint32_t kHairGroupSize = 128u;
inline constexpr uint32_t kParallelStrandMin = 128u;

struct alignas(16) GpuVec4f { float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f; };
struct alignas(16) GpuHairSphere { float cx = 0.0f, cy = 0.0f, cz = 0.0f, radius = 0.0f; };
struct alignas(16) GpuHairParams {
	uint32_t strand_count = 0u, sphere_count = 0u, iterations = 0u, _p0 = 0u;
	float dt = 0.0f, inv_dt = 0.0f, damping = 1.0f, lra_slack = 0.0f;
	float stretch_compliance = 0.0f, bend_compliance = 0.0f, hair_radius = 0.0f, sphere_friction = 0.0f;
	GpuVec4f accel{}, wind_vel{};
};
static_assert(sizeof(GpuHairSphere) == 16 && sizeof(GpuHairParams) == 80);

[[nodiscard]] inline bool resolve_hair_spheres(
	math::SimdVec3 &io_p, std::span<const HairSphereCollider> spheres, float pad_r, math::SimdVec3 &out_n) noexcept {
	bool hit = false;
	for (const HairSphereCollider &s : spheres) {
		const float r = s.radius + pad_r;
		const math::SimdVec3 d = io_p - s.center;
		const float dsq = d.length_sq();
		if (dsq < r * r) {
			const float dist = std::sqrt(dsq);
			out_n = (dist > 1e-6f) ? (d / dist) : math::SimdVec3::unit_y();
			io_p = s.center + out_n * r;
			hit = true;
		}
	}
	return hit;
}

inline void solve_hair_pair_cpu(
	float *px, float *py, float *pz, const float *inv_m,
	uint32_t i0, uint32_t i1, float rest_l, float alpha) noexcept {
	const float w0 = inv_m[i0], w1 = inv_m[i1], ws = w0 + w1;
	if (ws <= 0.0f) return;
	const math::SimdVec3 p0(px[i0], py[i0], pz[i0]), p1(px[i1], py[i1], pz[i1]);
	const math::SimdVec3 d = p1 - p0;
	const float lsq = d.length_sq();
	if (lsq <= 1e-16f) return;
	const float l = std::sqrt(lsq), s = -(l - rest_l) / ((ws + alpha) * l);
	const math::SimdVec3 np0 = p0 + d * (-w0 * s), np1 = p1 + d * (w1 * s);
	px[i0] = np0.x(); py[i0] = np0.y(); pz[i0] = np0.z();
	px[i1] = np1.x(); py[i1] = np1.y(); pz[i1] = np1.z();
}

inline void clamp_lra_cpu(math::SimdVec3 &io_p, math::SimdVec3 root_p, float rest_l, float slack) noexcept {
	const math::SimdVec3 dr = io_p - root_p;
	const float max_l = rest_l * (1.0f + slack), rsq = dr.length_sq();
	if (rsq > max_l * max_l && rsq > 1e-16f) io_p = root_p + dr * (max_l / std::sqrt(rsq));
}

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

HairSim::HairSim() noexcept { (void)m_strand_offsets.try_push_back(0u); }
HairSim::~HairSim() noexcept { release_gpu_buffers(); }

HairSim::HairSim(HairSim &&o) noexcept
	: m_pos_x(std::move(o.m_pos_x)), m_pos_y(std::move(o.m_pos_y)), m_pos_z(std::move(o.m_pos_z))
	, m_prev_x(std::move(o.m_prev_x)), m_prev_y(std::move(o.m_prev_y)), m_prev_z(std::move(o.m_prev_z))
	, m_vel_x(std::move(o.m_vel_x)), m_vel_y(std::move(o.m_vel_y)), m_vel_z(std::move(o.m_vel_z))
	, m_inv_mass(std::move(o.m_inv_mass)), m_strand_offsets(std::move(o.m_strand_offsets))
	, m_seg_rest_len(std::move(o.m_seg_rest_len)), m_skip_rest_len(std::move(o.m_skip_rest_len))
	, m_lra_rest_len(std::move(o.m_lra_rest_len)), m_spheres(std::move(o.m_spheres))
	, m_config(o.m_config), m_origin(o.m_origin)
	, m_last_used_gpu(o.m_last_used_gpu), m_last_gpu_ms(o.m_last_gpu_ms), m_gpu(std::move(o.m_gpu)) {
	o.m_gpu = GpuState{};
}

HairSim &HairSim::operator=(HairSim &&o) noexcept {
	if (this != &o) {
		release_gpu_buffers();
		m_pos_x = std::move(o.m_pos_x); m_pos_y = std::move(o.m_pos_y); m_pos_z = std::move(o.m_pos_z);
		m_prev_x = std::move(o.m_prev_x); m_prev_y = std::move(o.m_prev_y); m_prev_z = std::move(o.m_prev_z);
		m_vel_x = std::move(o.m_vel_x); m_vel_y = std::move(o.m_vel_y); m_vel_z = std::move(o.m_vel_z);
		m_inv_mass = std::move(o.m_inv_mass); m_strand_offsets = std::move(o.m_strand_offsets);
		m_seg_rest_len = std::move(o.m_seg_rest_len); m_skip_rest_len = std::move(o.m_skip_rest_len);
		m_lra_rest_len = std::move(o.m_lra_rest_len); m_spheres = std::move(o.m_spheres);
		m_config = o.m_config; m_origin = o.m_origin;
		m_last_used_gpu = o.m_last_used_gpu; m_last_gpu_ms = o.m_last_gpu_ms;
		m_gpu = std::move(o.m_gpu); o.m_gpu = GpuState{};
	}
	return *this;
}

void HairSim::clear() noexcept {
	m_pos_x.clear(); m_pos_y.clear(); m_pos_z.clear();
	m_prev_x.clear(); m_prev_y.clear(); m_prev_z.clear();
	m_vel_x.clear(); m_vel_y.clear(); m_vel_z.clear();
	m_inv_mass.clear(); m_strand_offsets.clear(); (void)m_strand_offsets.try_push_back(0u);
	m_seg_rest_len.clear(); m_skip_rest_len.clear(); m_lra_rest_len.clear(); m_spheres.clear();
	m_last_used_gpu = false; m_last_gpu_ms = 0.0;
	m_gpu.dirty_verts = m_gpu.dirty_topology = m_gpu.dirty_spheres = m_gpu.dirty_gpu_from_cpu = true;
	m_gpu.dirty_cpu_from_gpu = false;
}

void HairSim::detach_metal() noexcept {
	sync_from_gpu();
	release_gpu_buffers();
}

void HairSim::sync_from_gpu_slow() const noexcept {
	if (!m_gpu.dirty_cpu_from_gpu || m_gpu.runtime == nullptr) return;
	if (m_gpu.runtime->is_deferred_batch_active() && !m_gpu.runtime->flush_deferred_batch().ok()) return;
	const std::size_t nb = static_cast<std::size_t>(vertex_count()) * sizeof(float);
	if (nb > 0u) {
		std::memcpy(m_pos_x.data(), m_gpu.runtime->buffer_contents(m_gpu.pos_x), nb);
		std::memcpy(m_pos_y.data(), m_gpu.runtime->buffer_contents(m_gpu.pos_y), nb);
		std::memcpy(m_pos_z.data(), m_gpu.runtime->buffer_contents(m_gpu.pos_z), nb);
		std::memcpy(m_prev_x.data(), m_gpu.runtime->buffer_contents(m_gpu.prev_x), nb);
		std::memcpy(m_prev_y.data(), m_gpu.runtime->buffer_contents(m_gpu.prev_y), nb);
		std::memcpy(m_prev_z.data(), m_gpu.runtime->buffer_contents(m_gpu.prev_z), nb);
		std::memcpy(m_vel_x.data(), m_gpu.runtime->buffer_contents(m_gpu.vel_x), nb);
		std::memcpy(m_vel_y.data(), m_gpu.runtime->buffer_contents(m_gpu.vel_y), nb);
		std::memcpy(m_vel_z.data(), m_gpu.runtime->buffer_contents(m_gpu.vel_z), nb);
	}
	m_gpu.dirty_cpu_from_gpu = false;
}

void HairSim::release_gpu_buffers() noexcept {
	if (m_gpu.runtime != nullptr) {
		auto *rt = m_gpu.runtime;
		auto kill = [rt](gpu::BufferHandle &h) noexcept {
			if (h.is_valid()) { rt->destroy_buffer(h); h = gpu::BufferHandle{}; }
		};
		kill(m_gpu.pos_x); kill(m_gpu.pos_y); kill(m_gpu.pos_z);
		kill(m_gpu.prev_x); kill(m_gpu.prev_y); kill(m_gpu.prev_z);
		kill(m_gpu.vel_x); kill(m_gpu.vel_y); kill(m_gpu.vel_z);
		kill(m_gpu.inv_mass); kill(m_gpu.strand_offsets);
		kill(m_gpu.seg_rest_len); kill(m_gpu.skip_rest_len); kill(m_gpu.lra_rest_len); kill(m_gpu.spheres);
	}
	m_gpu = GpuState{};
}

Result<void> HairSim::reserve(std::size_t sc, std::size_t vc) noexcept {
	const bool ok =
		m_strand_offsets.try_reserve(sc + 1u) == ErrorCode::Ok &&
		m_pos_x.try_reserve(vc) == ErrorCode::Ok && m_pos_y.try_reserve(vc) == ErrorCode::Ok && m_pos_z.try_reserve(vc) == ErrorCode::Ok &&
		m_prev_x.try_reserve(vc) == ErrorCode::Ok && m_prev_y.try_reserve(vc) == ErrorCode::Ok && m_prev_z.try_reserve(vc) == ErrorCode::Ok &&
		m_vel_x.try_reserve(vc) == ErrorCode::Ok && m_vel_y.try_reserve(vc) == ErrorCode::Ok && m_vel_z.try_reserve(vc) == ErrorCode::Ok &&
		m_inv_mass.try_reserve(vc) == ErrorCode::Ok && m_seg_rest_len.try_reserve(vc) == ErrorCode::Ok &&
		m_skip_rest_len.try_reserve(vc) == ErrorCode::Ok && m_lra_rest_len.try_reserve(vc) == ErrorCode::Ok;
	return ok ? Result<void>::success() : ErrorCode::OutOfMemory;
}

Result<uint32_t> HairSim::add_strand(
	std::span<const math::SimdVec3> pts, float mass_per_vertex, bool pin_root) noexcept {
	if (pts.size() < 2u || !std::isfinite(mass_per_vertex) || mass_per_vertex <= 0.0f) return ErrorCode::InvalidArgument;
	for (const math::SimdVec3 &pt : pts) if (!pt.is_finite()) return ErrorCode::InvalidArgument;
	sync_from_gpu();
	const uint32_t sid = strand_count();
	const float inv_m = 1.0f / mass_per_vertex;
	float cum = 0.0f;
	for (std::size_t i = 0u; i < pts.size(); ++i) {
		const math::SimdVec3 &p = pts[i];
		const float seg_l = (i > 0u) ? (p - pts[i - 1u]).length() : 0.0f;
		cum += seg_l;
		const float skip_l = (i > 0u && i + 1u < pts.size()) ? (pts[i + 1u] - pts[i - 1u]).length() : 0.0f;
		const float w = (i == 0u && pin_root) ? 0.0f : inv_m;
		const bool ok =
			m_pos_x.try_push_back(p.x()) == ErrorCode::Ok && m_pos_y.try_push_back(p.y()) == ErrorCode::Ok &&
			m_pos_z.try_push_back(p.z()) == ErrorCode::Ok && m_prev_x.try_push_back(p.x()) == ErrorCode::Ok &&
			m_prev_y.try_push_back(p.y()) == ErrorCode::Ok && m_prev_z.try_push_back(p.z()) == ErrorCode::Ok &&
			m_vel_x.try_push_back(0.0f) == ErrorCode::Ok && m_vel_y.try_push_back(0.0f) == ErrorCode::Ok &&
			m_vel_z.try_push_back(0.0f) == ErrorCode::Ok && m_inv_mass.try_push_back(w) == ErrorCode::Ok &&
			m_seg_rest_len.try_push_back(seg_l) == ErrorCode::Ok && m_skip_rest_len.try_push_back(skip_l) == ErrorCode::Ok &&
			m_lra_rest_len.try_push_back(cum) == ErrorCode::Ok;
		if (!ok) return ErrorCode::OutOfMemory;
	}
	if (m_strand_offsets.try_push_back(vertex_count()) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	m_gpu.dirty_verts = m_gpu.dirty_topology = m_gpu.dirty_gpu_from_cpu = true;
	return sid;
}

Result<void> HairSim::add_sphere_collider(math::SimdVec3 center, float radius) noexcept {
	if (!center.is_finite() || !std::isfinite(radius) || radius < 0.0f) return ErrorCode::InvalidArgument;
	if (m_spheres.try_push_back(HairSphereCollider{center, radius}) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	m_gpu.dirty_spheres = true;
	return Result<void>::success();
}

bool HairSim::set_sphere_collider(uint32_t i, math::SimdVec3 center, float radius) noexcept {
	if (i >= m_spheres.size() || !center.is_finite() || !std::isfinite(radius) || radius < 0.0f) return false;
	m_spheres[i] = HairSphereCollider{center, radius}; m_gpu.dirty_spheres = true;
	return true;
}

void HairSim::clear_sphere_colliders() noexcept { m_spheres.clear(); m_gpu.dirty_spheres = true; }
void HairSim::clear_head_colliders() noexcept { clear_sphere_colliders(); }

void HairSim::set_wind(math::SimdVec3 wind_vel, float air_density) noexcept {
	if (wind_vel.is_finite()) m_config.wind_vel = wind_vel;
	if (std::isfinite(air_density)) m_config.air_density = std::max(0.0f, air_density);
}

Result<void> HairSim::set_single_head_collider(math::SimdVec3 local_center, float radius) noexcept {
	if (!local_center.is_finite() || !std::isfinite(radius) || radius < 0.0f) return ErrorCode::InvalidArgument;
	if (m_spheres.size() == 1u) {
		m_spheres[0] = HairSphereCollider{local_center, radius};
		m_gpu.dirty_spheres = true;
	} else {
		if (m_spheres.size() > 1u) m_spheres.clear();
		if (const Result<void> r = add_sphere_collider(local_center, radius); !r.ok()) return r;
	}
	const uint32_t nv = vertex_count();
	if (nv > 0u && radius > 0.0f) {
		sync_from_gpu();
		const float eff_r = radius + 0.015f;
		const float eff_r_sq = eff_r * eff_r;
		bool projected = false;
		for (uint32_t i = 0u; i < nv; ++i) {
			if (m_inv_mass[i] <= 0.0f) continue;
			const math::SimdVec3 p(m_pos_x[i], m_pos_y[i], m_pos_z[i]);
			const math::SimdVec3 d = p - local_center;
			const float dsq = d.length_sq();
			if (dsq < eff_r_sq) {
				const float dist = std::sqrt(dsq);
				const math::SimdVec3 n = (dist > 1e-6f) ? (d / dist) : math::SimdVec3::unit_y();
				const math::SimdVec3 np = local_center + n * eff_r;
				m_pos_x[i] = m_prev_x[i] = np.x();
				m_pos_y[i] = m_prev_y[i] = np.y();
				m_pos_z[i] = m_prev_z[i] = np.z();
				m_vel_x[i] = m_vel_y[i] = m_vel_z[i] = 0.0f;
				projected = true;
			}
		}
		if (projected) {
			m_gpu.dirty_verts = m_gpu.dirty_gpu_from_cpu = true;
		}
	}
	return Result<void>::success();
}

void HairSim::set_vertex_position(uint32_t v, math::SimdVec3 p) noexcept {
	if (v >= vertex_count() || !p.is_finite()) return;
	sync_from_gpu();
	m_pos_x[v] = m_prev_x[v] = p.x(); m_pos_y[v] = m_prev_y[v] = p.y(); m_pos_z[v] = m_prev_z[v] = p.z();
	m_gpu.dirty_verts = m_gpu.dirty_gpu_from_cpu = true;
}

spatial::SpaceBounds HairSim::aggregate_bounds() const noexcept {
	sync_from_gpu();
	const uint32_t nv = vertex_count();
	if (nv == 0u) return spatial::SpaceBounds::empty();
	float min_x = m_pos_x[0], max_x = m_pos_x[0], min_y = m_pos_y[0], max_y = m_pos_y[0], min_z = m_pos_z[0], max_z = m_pos_z[0];
	for (uint32_t i = 1u; i < nv; ++i) {
		min_x = std::min(min_x, m_pos_x[i]); max_x = std::max(max_x, m_pos_x[i]);
		min_y = std::min(min_y, m_pos_y[i]); max_y = std::max(max_y, m_pos_y[i]);
		min_z = std::min(min_z, m_pos_z[i]); max_z = std::max(max_z, m_pos_z[i]);
	}
	const math::SimdDVec3 lo(min_x, min_y, min_z), hi(max_x, max_y, max_z);
	return spatial::SpaceBounds::from_center_extents(m_origin.translated((lo + hi) * 0.5), (hi - lo) * 0.5);
}

bool HairSim::all_finite() const noexcept {
	sync_from_gpu();
	for (uint32_t i = 0u; i < vertex_count(); ++i) {
		if (!std::isfinite(m_pos_x[i]) || !std::isfinite(m_pos_y[i]) || !std::isfinite(m_pos_z[i]) ||
		    !std::isfinite(m_vel_x[i]) || !std::isfinite(m_vel_y[i]) || !std::isfinite(m_vel_z[i])) return false;
	}
	return true;
}

void HairSim::step_strand_cpu(uint32_t sid, float dt, float inv_dt, float damping, math::SimdVec3 accel) noexcept {
	const uint32_t base = m_strand_offsets[sid], end = m_strand_offsets[sid + 1u];
	if (end <= base + 1u) return;
	const uint32_t count = end - base, iters = std::max(1u, m_config.iterations);
	const float inv_dt_sq = inv_dt * inv_dt;
	const float alpha_s = m_config.stretch_compliance * inv_dt_sq, alpha_b = m_config.bend_compliance * inv_dt_sq;
	const math::SimdVec3 root_p(m_pos_x[base], m_pos_y[base], m_pos_z[base]);
	const bool root_pinned = (m_inv_mass[base] <= 0.0f);
	const auto spheres = m_spheres.span();

	for (uint32_t i = 0u; i < count; ++i) {
		const uint32_t vi = base + i;
		const math::SimdVec3 p(m_pos_x[vi], m_pos_y[vi], m_pos_z[vi]);
		m_prev_x[vi] = p.x(); m_prev_y[vi] = p.y(); m_prev_z[vi] = p.z();
		const float w = m_inv_mass[vi];
		if (w <= 0.0f) { m_vel_x[vi] = m_vel_y[vi] = m_vel_z[vi] = 0.0f; continue; }
		math::SimdVec3 v = math::SimdVec3(m_vel_x[vi], m_vel_y[vi], m_vel_z[vi]) * damping, a = accel;
		if (m_config.air_density > 0.0f) {
			const math::SimdVec3 rel = m_config.wind_vel - v;
			const float k = 0.5f * m_config.air_density * 0.02f * rel.length() * w;
			a += rel * (k / (1.0f + k * dt));
		}
		v += a * dt;
		const math::SimdVec3 pn = p + v * dt;
		m_pos_x[vi] = pn.x(); m_pos_y[vi] = pn.y(); m_pos_z[vi] = pn.z();
	}
	for (uint32_t it = 0u; it < iters; ++it) {
		for (uint32_t i = 1u; i < count; ++i) {
			const uint32_t i0 = base + i - 1u, i1 = base + i;
			solve_hair_pair_cpu(m_pos_x.data(), m_pos_y.data(), m_pos_z.data(), m_inv_mass.data(), i0, i1, m_seg_rest_len[i1], alpha_s);
			if (i + 1u < count && alpha_b < 1e12f) {
				solve_hair_pair_cpu(m_pos_x.data(), m_pos_y.data(), m_pos_z.data(), m_inv_mass.data(), i0, base + i + 1u, m_skip_rest_len[i1], alpha_b);
			}
			if (m_inv_mass[i1] > 0.0f) {
				math::SimdVec3 p1(m_pos_x[i1], m_pos_y[i1], m_pos_z[i1]), n = math::SimdVec3::unit_y();
				if (root_pinned) clamp_lra_cpu(p1, root_p, m_lra_rest_len[i1], m_config.lra_slack);
				(void)resolve_hair_spheres(p1, spheres, m_config.hair_radius, n);
				m_pos_x[i1] = p1.x(); m_pos_y[i1] = p1.y(); m_pos_z[i1] = p1.z();
			}
		}
		if (root_pinned) { m_pos_x[base] = root_p.x(); m_pos_y[base] = root_p.y(); m_pos_z[base] = root_p.z(); }
	}
	const float damp_hit = std::max(0.0f, 1.0f - m_config.sphere_friction);
	for (uint32_t i = 0u; i < count; ++i) {
		const uint32_t vi = base + i;
		if (m_inv_mass[vi] <= 0.0f) { m_vel_x[vi] = m_vel_y[vi] = m_vel_z[vi] = 0.0f; continue; }
		math::SimdVec3 p(m_pos_x[vi], m_pos_y[vi], m_pos_z[vi]), n = math::SimdVec3::unit_y();
		if (root_pinned && i > 0u) clamp_lra_cpu(p, root_p, m_lra_rest_len[vi], m_config.lra_slack);
		const bool hit = resolve_hair_spheres(p, spheres, m_config.hair_radius, n);
		math::SimdVec3 v = (p - math::SimdVec3(m_prev_x[vi], m_prev_y[vi], m_prev_z[vi])) * inv_dt;
		if (hit) { const float vn = math::SimdVec3::dot(v, n); v = (v - n * vn) * damp_hit + n * std::max(0.0f, vn); }
		m_pos_x[vi] = p.x(); m_pos_y[vi] = p.y(); m_pos_z[vi] = p.z();
		m_vel_x[vi] = v.x(); m_vel_y[vi] = v.y(); m_vel_z[vi] = v.z();
	}
}

Result<void> HairSim::step(const HairStepParams &params, substrate::JobScheduler *scheduler, gpu::MetalRuntime *metal) noexcept {
	if (!std::isfinite(params.dt) || params.dt <= 0.0f || !params.gravity.is_finite()) return ErrorCode::InvalidArgument;
	if (strand_count() == 0u || vertex_count() == 0u) { m_last_used_gpu = false; m_last_gpu_ms = 0.0; return Result<void>::success(); }
	if (metal != nullptr && vertex_count() >= m_config.gpu_vertex_threshold && ensure_gpu_ready(metal)) {
		if (const auto gr = step_gpu(params.dt, params.gravity, metal); gr.ok()) { m_last_used_gpu = true; return gr; }
	}
	m_last_used_gpu = false; m_last_gpu_ms = 0.0;
	return step_cpu(params.dt, params.gravity, scheduler);
}

Result<void> HairSim::step_cpu(float dt, math::SimdVec3 gravity, substrate::JobScheduler *scheduler) noexcept {
	sync_from_gpu();
	if (m_gpu.dirty_cpu_from_gpu) return ErrorCode::InvalidState;
	const uint32_t ns = strand_count(), substeps = std::max(1u, m_config.substeps);
	const float dt_sub = dt / static_cast<float>(substeps), inv_dt = 1.0f / dt_sub;
	const float damping = std::exp(-std::max(0.0f, m_config.linear_damping) * dt_sub);
	for (uint32_t s = 0u; s < substeps; ++s) {
		if (scheduler != nullptr && ns >= kParallelStrandMin) {
			scheduler->parallel_for(ns, 32u, [&](uint32_t b, uint32_t e) noexcept {
				for (uint32_t st = b; st < e; ++st) step_strand_cpu(st, dt_sub, inv_dt, damping, gravity);
			});
		} else {
			for (uint32_t st = 0u; st < ns; ++st) step_strand_cpu(st, dt_sub, inv_dt, damping, gravity);
		}
	}
	m_gpu.dirty_verts = m_gpu.dirty_gpu_from_cpu = true;
	return Result<void>::success();
}

bool HairSim::ensure_gpu_ready(gpu::MetalRuntime *metal) noexcept {
	if (m_gpu.runtime != metal) {
		sync_from_gpu();
		release_gpu_buffers();
		auto p = metal->create_pipeline("boil_hair_step_strand");
		if (!p.ok()) return false;
		m_gpu.runtime = metal; m_gpu.pso_step = p.value();
		m_gpu.dirty_verts = m_gpu.dirty_topology = m_gpu.dirty_spheres = m_gpu.dirty_gpu_from_cpu = true;
	}
	const uint64_t vb = static_cast<uint64_t>(vertex_count()) * sizeof(float);
	const uint64_t ob = static_cast<uint64_t>(m_strand_offsets.size()) * sizeof(uint32_t);
	const uint64_t sb = static_cast<uint64_t>(m_spheres.size()) * sizeof(GpuHairSphere);
	const bool ok =
		ensure_shared_buf(metal, m_gpu.pos_x, vb) && ensure_shared_buf(metal, m_gpu.pos_y, vb) && ensure_shared_buf(metal, m_gpu.pos_z, vb) &&
		ensure_shared_buf(metal, m_gpu.prev_x, vb) && ensure_shared_buf(metal, m_gpu.prev_y, vb) && ensure_shared_buf(metal, m_gpu.prev_z, vb) &&
		ensure_shared_buf(metal, m_gpu.vel_x, vb) && ensure_shared_buf(metal, m_gpu.vel_y, vb) && ensure_shared_buf(metal, m_gpu.vel_z, vb) &&
		ensure_shared_buf(metal, m_gpu.inv_mass, vb) && ensure_shared_buf(metal, m_gpu.strand_offsets, ob) &&
		ensure_shared_buf(metal, m_gpu.seg_rest_len, vb) && ensure_shared_buf(metal, m_gpu.skip_rest_len, vb) &&
		ensure_shared_buf(metal, m_gpu.lra_rest_len, vb) && ensure_shared_buf(metal, m_gpu.spheres, sb);
	if (!ok) return false;
	const std::size_t nb = static_cast<std::size_t>(vb);
	if (m_gpu.dirty_verts || m_gpu.dirty_gpu_from_cpu) {
		std::memcpy(metal->buffer_contents(m_gpu.pos_x), m_pos_x.data(), nb);
		std::memcpy(metal->buffer_contents(m_gpu.pos_y), m_pos_y.data(), nb);
		std::memcpy(metal->buffer_contents(m_gpu.pos_z), m_pos_z.data(), nb);
		std::memcpy(metal->buffer_contents(m_gpu.prev_x), m_prev_x.data(), nb);
		std::memcpy(metal->buffer_contents(m_gpu.prev_y), m_prev_y.data(), nb);
		std::memcpy(metal->buffer_contents(m_gpu.prev_z), m_prev_z.data(), nb);
		std::memcpy(metal->buffer_contents(m_gpu.vel_x), m_vel_x.data(), nb);
		std::memcpy(metal->buffer_contents(m_gpu.vel_y), m_vel_y.data(), nb);
		std::memcpy(metal->buffer_contents(m_gpu.vel_z), m_vel_z.data(), nb);
		std::memcpy(metal->buffer_contents(m_gpu.inv_mass), m_inv_mass.data(), nb);
		m_gpu.dirty_verts = m_gpu.dirty_gpu_from_cpu = false;
	}
	if (m_gpu.dirty_topology) {
		std::memcpy(metal->buffer_contents(m_gpu.strand_offsets), m_strand_offsets.data(), static_cast<std::size_t>(ob));
		std::memcpy(metal->buffer_contents(m_gpu.seg_rest_len), m_seg_rest_len.data(), nb);
		std::memcpy(metal->buffer_contents(m_gpu.skip_rest_len), m_skip_rest_len.data(), nb);
		std::memcpy(metal->buffer_contents(m_gpu.lra_rest_len), m_lra_rest_len.data(), nb);
		m_gpu.dirty_topology = false;
	}
	if (m_gpu.dirty_spheres) {
		auto *dst = static_cast<GpuHairSphere *>(metal->buffer_contents(m_gpu.spheres));
		if (m_spheres.empty()) dst[0] = GpuHairSphere{};
		else for (uint32_t i = 0u; i < static_cast<uint32_t>(m_spheres.size()); ++i) dst[i] = {m_spheres[i].center.x(), m_spheres[i].center.y(), m_spheres[i].center.z(), m_spheres[i].radius};
		m_gpu.dirty_spheres = false;
	}
	return true;
}

Result<void> HairSim::step_gpu(float dt, math::SimdVec3 gravity, gpu::MetalRuntime *metal) noexcept {
	const uint32_t ns = strand_count(), substeps = std::max(1u, m_config.substeps);
	const float dt_sub = dt / static_cast<float>(substeps), inv_dt = 1.0f / dt_sub;
	const float damping = std::exp(-std::max(0.0f, m_config.linear_damping) * dt_sub);
	const gpu::BufferBinding binds[15] = {
		{0u, m_gpu.pos_x, 0u}, {1u, m_gpu.pos_y, 0u}, {2u, m_gpu.pos_z, 0u},
		{3u, m_gpu.prev_x, 0u}, {4u, m_gpu.prev_y, 0u}, {5u, m_gpu.prev_z, 0u},
		{6u, m_gpu.vel_x, 0u}, {7u, m_gpu.vel_y, 0u}, {8u, m_gpu.vel_z, 0u},
		{9u, m_gpu.inv_mass, 0u}, {10u, m_gpu.strand_offsets, 0u},
		{11u, m_gpu.seg_rest_len, 0u}, {12u, m_gpu.skip_rest_len, 0u},
		{13u, m_gpu.lra_rest_len, 0u}, {14u, m_gpu.spheres, 0u},
	};
	const GpuHairParams params{
		ns, static_cast<uint32_t>(m_spheres.size()), std::max(1u, m_config.iterations), 0u,
		dt_sub, inv_dt, damping, m_config.lra_slack, m_config.stretch_compliance, m_config.bend_compliance,
		m_config.hair_radius, m_config.sphere_friction,
		{gravity.x(), gravity.y(), gravity.z(), 0.0f},
		{m_config.wind_vel.x(), m_config.wind_vel.y(), m_config.wind_vel.z(), m_config.air_density},
	};
	m_gpu.descs.clear();
	if (m_gpu.descs.try_reserve(substeps) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	for (uint32_t s = 0u; s < substeps; ++s) {
		(void)m_gpu.descs.try_push_back({m_gpu.pso_step, ns, 1u, 1u, kHairGroupSize, 1u, 1u, binds, 15u, &params, sizeof(params), 15u});
	}
	double gpu_ms = 0.0;
	if (const auto dr = metal->dispatch_batch_sync(m_gpu.descs.data(), static_cast<uint32_t>(m_gpu.descs.size()), &gpu_ms); !dr.ok()) return dr;
	m_last_gpu_ms = gpu_ms;
	m_gpu.dirty_cpu_from_gpu = true;
	return Result<void>::success();
}

} // namespace boil::soft

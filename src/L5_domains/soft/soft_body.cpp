// Boil Physics Engine — Layer 5 Compact SoA XPBD Soft Body & Cloth Implementation
// SPDX-License-Identifier: MIT

#include "L5_domains/soft/soft_body.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <numbers>

namespace boil::soft {
namespace {

inline constexpr uint32_t kXpbdGroupSize = 256u;
inline constexpr uint32_t kEdgeTensionOnly = 1u;
inline constexpr uint32_t kParallelMin = 1024u;
inline constexpr uint32_t kMaxColorWords = 4u;

struct alignas(16) GpuVec4f { float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f; };
struct alignas(16) GpuSphere { float cx = 0.0f, cy = 0.0f, cz = 0.0f, radius = 0.0f; };
struct alignas(16) GpuEdge { uint32_t v0 = 0u, v1 = 0u; float rest_len = 0.0f, compliance = 0.0f; uint32_t flags = 0u, _p0 = 0u, _p1 = 0u, _p2 = 0u; };
struct alignas(16) GpuPredictParams { uint32_t vert_count = 0u; float dt = 0.0f, damping = 1.0f; uint32_t _p0 = 0u; GpuVec4f accel{}, wind_vel{}; };
struct alignas(16) GpuEdgeParams { uint32_t edge_offset = 0u, edge_count = 0u; float inv_dt_sq = 0.0f; uint32_t first_iter = 0u; };
struct alignas(16) GpuFinalizeParams { uint32_t vert_count = 0u; float inv_dt = 0.0f, floor_y = 0.0f; uint32_t has_floor = 0u; float restitution = 0.0f, friction = 0.0f; uint32_t sphere_count = 0u, _p0 = 0u; };
static_assert(sizeof(GpuSphere) == 16 && sizeof(GpuEdge) == 32);
static_assert(sizeof(GpuPredictParams) == 48 && sizeof(GpuEdgeParams) == 16 && sizeof(GpuFinalizeParams) == 32);

[[nodiscard]] inline bool resolve_spheres_cpu(
	math::SimdVec3 &io_p, std::span<const SphereCollider> spheres, math::SimdVec3 &out_n) noexcept {
	bool hit = false;
	for (const SphereCollider &s : spheres) {
		const math::SimdVec3 d = io_p - s.center;
		const float dsq = d.length_sq();
		if (dsq < s.radius * s.radius) {
			const float dist = std::sqrt(dsq);
			out_n = (dist > 1e-6f) ? (d / dist) : math::SimdVec3::unit_y();
			io_p = s.center + out_n * s.radius;
			hit = true;
		}
	}
	return hit;
}

[[nodiscard]] inline math::SimdDVec3 mask_lin_dof(math::SimdDVec3 v, uint8_t m) noexcept {
	return math::SimdDVec3(
		(m & matter::kDofTx) ? v.x() : 0.0, (m & matter::kDofTy) ? v.y() : 0.0, (m & matter::kDofTz) ? v.z() : 0.0);
}

[[nodiscard]] inline math::SimdDVec3 apply_body_inv_inertia(
	const math::DQuat &q, const math::SimdVec3 &inv_i, math::SimdDVec3 wv, uint8_t m) noexcept {
	const math::SimdDVec3 masked(
		(m & matter::kDofRx) ? wv.x() : 0.0, (m & matter::kDofRy) ? wv.y() : 0.0, (m & matter::kDofRz) ? wv.z() : 0.0);
	if (masked.length_sq() == 0.0) return math::SimdDVec3::zero();
	const math::SimdDVec3 loc = q.inv_rotate(masked);
	const math::SimdDVec3 w = q.rotate(math::SimdDVec3(
		loc.x() * static_cast<double>(inv_i.x()),
		loc.y() * static_cast<double>(inv_i.y()),
		loc.z() * static_cast<double>(inv_i.z())));
	return math::SimdDVec3(
		(m & matter::kDofRx) ? w.x() : 0.0, (m & matter::kDofRy) ? w.y() : 0.0, (m & matter::kDofRz) ? w.z() : 0.0);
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

template <typename Fn>
inline void maybe_par(substrate::JobScheduler *sched, uint32_t count, Fn &&fn) noexcept {
	if (sched != nullptr && count >= kParallelMin) sched->parallel_for(count, 256u, fn);
	else fn(0u, count);
}

} // namespace

SoftBodySim::~SoftBodySim() noexcept { release_gpu_buffers(); }
SoftBodySim::SoftBodySim(SoftBodySim &&other) noexcept { move_from(std::move(other)); }
SoftBodySim &SoftBodySim::operator=(SoftBodySim &&other) noexcept {
	if (this != &other) { release_gpu_buffers(); move_from(std::move(other)); }
	return *this;
}

void SoftBodySim::move_from(SoftBodySim &&o) noexcept {
	m_pos_x = std::move(o.m_pos_x); m_pos_y = std::move(o.m_pos_y); m_pos_z = std::move(o.m_pos_z);
	m_prev_x = std::move(o.m_prev_x); m_prev_y = std::move(o.m_prev_y); m_prev_z = std::move(o.m_prev_z);
	m_vel_x = std::move(o.m_vel_x); m_vel_y = std::move(o.m_vel_y); m_vel_z = std::move(o.m_vel_z);
	m_inv_mass = std::move(o.m_inv_mass);
	m_force_x = std::move(o.m_force_x); m_force_y = std::move(o.m_force_y); m_force_z = std::move(o.m_force_z);
	m_edges_raw = std::move(o.m_edges_raw); m_edges_colored = std::move(o.m_edges_colored);
	m_edge_lambda = std::move(o.m_edge_lambda); m_color_ranges = std::move(o.m_color_ranges);
	m_bends = std::move(o.m_bends); m_bend_lambda = std::move(o.m_bend_lambda);
	m_volumes = std::move(o.m_volumes); m_vol_lambda = std::move(o.m_vol_lambda);
	m_pins = std::move(o.m_pins); m_tris = std::move(o.m_tris); m_spheres = std::move(o.m_spheres);
	m_config = o.m_config; m_origin = o.m_origin; m_origin_vel = o.m_origin_vel;
	m_colors_dirty = o.m_colors_dirty; m_last_used_gpu = o.m_last_used_gpu; m_last_gpu_ms = o.m_last_gpu_ms;
	m_gpu = o.m_gpu; o.m_gpu = GpuState{};
}

void SoftBodySim::clear() noexcept {
	m_pos_x.clear(); m_pos_y.clear(); m_pos_z.clear();
	m_prev_x.clear(); m_prev_y.clear(); m_prev_z.clear();
	m_vel_x.clear(); m_vel_y.clear(); m_vel_z.clear();
	m_inv_mass.clear(); m_force_x.clear(); m_force_y.clear(); m_force_z.clear();
	m_edges_raw.clear(); m_edges_colored.clear(); m_edge_lambda.clear(); m_color_ranges.clear();
	m_bends.clear(); m_bend_lambda.clear(); m_volumes.clear(); m_vol_lambda.clear();
	m_pins.clear(); m_tris.clear(); m_spheres.clear();
	m_colors_dirty = false; m_last_used_gpu = false; m_last_gpu_ms = 0.0;
	m_gpu.dirty_verts = true; m_gpu.dirty_edges = true; m_gpu.dirty_spheres = true;
}

void SoftBodySim::detach_metal() noexcept { release_gpu_buffers(); }

void SoftBodySim::release_gpu_buffers() noexcept {
	if (m_gpu.runtime != nullptr) {
		auto *rt = m_gpu.runtime;
		auto kill = [rt](gpu::BufferHandle &h) noexcept {
			if (h.is_valid()) { rt->destroy_buffer(h); h = gpu::BufferHandle{}; }
		};
		kill(m_gpu.pos_x); kill(m_gpu.pos_y); kill(m_gpu.pos_z);
		kill(m_gpu.prev_x); kill(m_gpu.prev_y); kill(m_gpu.prev_z);
		kill(m_gpu.vel_x); kill(m_gpu.vel_y); kill(m_gpu.vel_z);
		kill(m_gpu.inv_mass); kill(m_gpu.edges); kill(m_gpu.edge_lambda); kill(m_gpu.spheres);
	}
	m_gpu = GpuState{};
}

Result<void> SoftBodySim::reserve_vertices(std::size_t n) noexcept {
	const bool ok =
		m_pos_x.try_reserve(n) == ErrorCode::Ok && m_pos_y.try_reserve(n) == ErrorCode::Ok &&
		m_pos_z.try_reserve(n) == ErrorCode::Ok && m_prev_x.try_reserve(n) == ErrorCode::Ok &&
		m_prev_y.try_reserve(n) == ErrorCode::Ok && m_prev_z.try_reserve(n) == ErrorCode::Ok &&
		m_vel_x.try_reserve(n) == ErrorCode::Ok && m_vel_y.try_reserve(n) == ErrorCode::Ok &&
		m_vel_z.try_reserve(n) == ErrorCode::Ok && m_inv_mass.try_reserve(n) == ErrorCode::Ok;
	return ok ? Result<void>::success() : ErrorCode::OutOfMemory;
}

Result<uint32_t> SoftBodySim::add_vertex(math::SimdVec3 p, float mass, math::SimdVec3 v) noexcept {
	if (!p.is_finite() || !v.is_finite() || !std::isfinite(mass) || mass < 0.0f) return ErrorCode::InvalidArgument;
	const uint32_t id = vertex_count();
	const float w = (mass > 0.0f) ? (1.0f / mass) : 0.0f;
	const bool ok =
		m_pos_x.try_push_back(p.x()) == ErrorCode::Ok && m_pos_y.try_push_back(p.y()) == ErrorCode::Ok &&
		m_pos_z.try_push_back(p.z()) == ErrorCode::Ok && m_prev_x.try_push_back(p.x()) == ErrorCode::Ok &&
		m_prev_y.try_push_back(p.y()) == ErrorCode::Ok && m_prev_z.try_push_back(p.z()) == ErrorCode::Ok &&
		m_vel_x.try_push_back(v.x()) == ErrorCode::Ok && m_vel_y.try_push_back(v.y()) == ErrorCode::Ok &&
		m_vel_z.try_push_back(v.z()) == ErrorCode::Ok && m_inv_mass.try_push_back(w) == ErrorCode::Ok;
	if (!ok) return ErrorCode::OutOfMemory;
	m_gpu.dirty_verts = true;
	return id;
}

Result<void> SoftBodySim::add_edge(const EdgeConstraint &e) noexcept {
	const uint32_t nv = vertex_count();
	if (e.v0 >= nv || e.v1 >= nv || e.v0 == e.v1 || !std::isfinite(e.rest_len) ||
	    e.rest_len < 0.0f || !std::isfinite(e.compliance) || e.compliance < 0.0f) return ErrorCode::InvalidArgument;
	if (m_edges_raw.try_push_back(e) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	m_colors_dirty = true; m_gpu.dirty_edges = true;
	return Result<void>::success();
}

Result<void> SoftBodySim::add_edge_auto_len(uint32_t v0, uint32_t v1, float compliance, bool tension_only) noexcept {
	if (v0 >= vertex_count() || v1 >= vertex_count() || v0 == v1) return ErrorCode::InvalidArgument;
	return add_edge(EdgeConstraint{v0, v1, (vertex_pos(v1) - vertex_pos(v0)).length(), compliance, tension_only});
}

Result<void> SoftBodySim::add_bend(const BendConstraint &b) noexcept {
	const uint32_t nv = vertex_count();
	if (b.v0 >= nv || b.v1 >= nv || b.v2 >= nv || b.v3 >= nv ||
	    !std::isfinite(b.rest_angle) || !std::isfinite(b.compliance) || b.compliance < 0.0f) return ErrorCode::InvalidArgument;
	if (m_bends.try_push_back(b) != ErrorCode::Ok || m_bend_lambda.try_push_back(0.0f) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	return Result<void>::success();
}

Result<void> SoftBodySim::add_bend_auto_angle(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, float c) noexcept {
	const uint32_t nv = vertex_count();
	if (v0 >= nv || v1 >= nv || v2 >= nv || v3 >= nv) return ErrorCode::InvalidArgument;
	return add_bend(BendConstraint{v0, v1, v2, v3, compute_dihedral_angle(v0, v1, v2, v3), c});
}

Result<void> SoftBodySim::add_volume(const VolumeConstraint &vc) noexcept {
	const uint32_t nv = vertex_count();
	if (vc.v0 >= nv || vc.v1 >= nv || vc.v2 >= nv || vc.v3 >= nv ||
	    !std::isfinite(vc.rest_volume) || !std::isfinite(vc.compliance) || vc.compliance < 0.0f) return ErrorCode::InvalidArgument;
	if (m_volumes.try_push_back(vc) != ErrorCode::Ok || m_vol_lambda.try_push_back(0.0f) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	return Result<void>::success();
}

Result<void> SoftBodySim::add_volume_auto_rest(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, float c) noexcept {
	const uint32_t nv = vertex_count();
	if (v0 >= nv || v1 >= nv || v2 >= nv || v3 >= nv) return ErrorCode::InvalidArgument;
	return add_volume(VolumeConstraint{v0, v1, v2, v3, compute_tet_signed_volume(v0, v1, v2, v3), c});
}

Result<void> SoftBodySim::add_pin(const PinConstraint &pin) noexcept {
	if (pin.vertex >= vertex_count() || pin.body_slot == kInvalidIndex ||
	    !pin.local_anchor.is_finite() || !std::isfinite(pin.compliance) || pin.compliance < 0.0f) return ErrorCode::InvalidArgument;
	return (m_pins.try_push_back(pin) == ErrorCode::Ok) ? Result<void>::success() : ErrorCode::OutOfMemory;
}

Result<void> SoftBodySim::add_triangle(uint32_t v0, uint32_t v1, uint32_t v2) noexcept {
	const uint32_t nv = vertex_count();
	if (v0 >= nv || v1 >= nv || v2 >= nv) return ErrorCode::InvalidArgument;
	return (m_tris.try_push_back(TriangleFace{v0, v1, v2}) == ErrorCode::Ok) ? Result<void>::success() : ErrorCode::OutOfMemory;
}

Result<void> SoftBodySim::add_sphere_collider(math::SimdVec3 center, float radius) noexcept {
	if (!center.is_finite() || !std::isfinite(radius) || radius < 0.0f) return ErrorCode::InvalidArgument;
	if (m_spheres.try_push_back(SphereCollider{center, radius}) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	m_gpu.dirty_spheres = true;
	return Result<void>::success();
}

void SoftBodySim::clear_sphere_colliders() noexcept { m_spheres.clear(); m_gpu.dirty_spheres = true; }

Result<void> SoftBodySim::build_cloth_grid(const ClothGridDesc &d) noexcept {
	if (d.width < 2u || d.height < 2u || !std::isfinite(d.spacing) || d.spacing <= 0.0f ||
	    !std::isfinite(d.vertex_mass) || d.vertex_mass <= 0.0f) return ErrorCode::InvalidArgument;
	clear();
	if (const auto rc = reserve_vertices(static_cast<std::size_t>(d.width) * d.height); !rc.ok()) return rc;
	const uint32_t w = d.width, h = d.height;
	auto idx = [w](uint32_t x, uint32_t y) noexcept { return y * w + x; };
	for (uint32_t y = 0u; y < h; ++y) {
		for (uint32_t x = 0u; x < w; ++x) {
			const bool pin = d.pin_top_corners && y == 0u && (x == 0u || x + 1u == w);
			const math::SimdVec3 p(d.top_left.x() + static_cast<float>(x) * d.spacing,
			                       d.top_left.y() - static_cast<float>(y) * d.spacing, d.top_left.z());
			if (const auto vr = add_vertex(p, pin ? 0.0f : d.vertex_mass); !vr.ok()) return vr.error();
		}
	}
	const float diag = d.spacing * std::numbers::sqrt2_v<float>;
	for (uint32_t y = 0u; y < h; ++y) {
		for (uint32_t x = 0u; x < w; ++x) {
			if (x + 1u < w) if (const auto r = add_edge({idx(x, y), idx(x + 1u, y), d.spacing, d.stretch_compliance, false}); !r.ok()) return r;
			if (y + 1u < h) if (const auto r = add_edge({idx(x, y), idx(x, y + 1u), d.spacing, d.stretch_compliance, false}); !r.ok()) return r;
			if (x + 1u < w && y + 1u < h) {
				const uint32_t v00 = idx(x, y), v10 = idx(x + 1u, y), v01 = idx(x, y + 1u), v11 = idx(x + 1u, y + 1u);
				if (d.add_shear_edges) {
					if (const auto r = add_edge({v00, v11, diag, d.stretch_compliance, false}); !r.ok()) return r;
					if (const auto r = add_edge({v10, v01, diag, d.stretch_compliance, false}); !r.ok()) return r;
				}
				if (const auto r = add_triangle(v00, v01, v10); !r.ok()) return r;
				if (const auto r = add_triangle(v10, v01, v11); !r.ok()) return r;
				if (d.add_dihedral_bends) if (const auto r = add_bend({v10, v01, v00, v11, 0.0f, d.bend_compliance}); !r.ok()) return r;
			}
		}
	}
	return build_edge_colors();
}

bool SoftBodySim::apply_impulse(uint32_t v, math::SimdVec3 impulse) noexcept {
	if (v >= vertex_count() || !impulse.is_finite() || m_inv_mass[v] <= 0.0f) return false;
	const float w = m_inv_mass[v];
	m_vel_x[v] += impulse.x() * w; m_vel_y[v] += impulse.y() * w; m_vel_z[v] += impulse.z() * w;
	m_gpu.dirty_verts = true;
	return true;
}

void SoftBodySim::set_vertex_position(uint32_t v, math::SimdVec3 p) noexcept {
	if (v >= vertex_count() || !p.is_finite()) return;
	m_pos_x[v] = m_prev_x[v] = p.x(); m_pos_y[v] = m_prev_y[v] = p.y(); m_pos_z[v] = m_prev_z[v] = p.z();
	m_gpu.dirty_verts = true;
}

void SoftBodySim::set_vertex_velocity(uint32_t v, math::SimdVec3 vel) noexcept {
	if (v >= vertex_count() || !vel.is_finite()) return;
	m_vel_x[v] = vel.x(); m_vel_y[v] = vel.y(); m_vel_z[v] = vel.z();
	m_gpu.dirty_verts = true;
}

void SoftBodySim::set_vertex_inv_mass(uint32_t v, float w) noexcept {
	if (v >= vertex_count() || !std::isfinite(w) || w < 0.0f) return;
	m_inv_mass[v] = w; m_gpu.dirty_verts = true;
}

Result<void> SoftBodySim::build_edge_colors() noexcept {
	m_edges_colored.clear(); m_color_ranges.clear(); m_edge_lambda.clear();
	const uint32_t ne = edge_count(), nv = vertex_count();
	if (ne == 0u) { m_colors_dirty = false; m_gpu.dirty_edges = true; return Result<void>::success(); }

	core::AlignedBuffer<uint64_t, 16> masks;
	core::AlignedBuffer<uint32_t, 16> ecolor, counts, cursor;
	if (masks.try_resize(static_cast<std::size_t>(nv) * kMaxColorWords, 0ull) != ErrorCode::Ok ||
	    ecolor.try_resize(ne, 0u) != ErrorCode::Ok) return ErrorCode::OutOfMemory;

	uint32_t num_colors = 0u;
	constexpr uint32_t kMaxBits = kMaxColorWords * 64u;
	for (uint32_t i = 0u; i < ne; ++i) {
		const EdgeConstraint &e = m_edges_raw[i];
		const std::size_t b0 = static_cast<std::size_t>(e.v0) * kMaxColorWords;
		const std::size_t b1 = static_cast<std::size_t>(e.v1) * kMaxColorWords;
		uint32_t c = kMaxBits;
		for (uint32_t w = 0u; w < kMaxColorWords; ++w) {
			const uint64_t avail = ~(masks[b0 + w] | masks[b1 + w]);
			if (avail != 0ull) { c = w * 64u + static_cast<uint32_t>(std::countr_zero(avail)); break; }
		}
		if (c < kMaxBits) {
			const uint64_t bit = 1ull << (c % 64u);
			masks[b0 + c / 64u] |= bit; masks[b1 + c / 64u] |= bit;
		} else {
			c = std::max(num_colors, kMaxBits);
		}
		ecolor[i] = c;
		num_colors = std::max(num_colors, c + 1u);
	}
	if (counts.try_resize(num_colors, 0u) != ErrorCode::Ok || cursor.try_resize(num_colors, 0u) != ErrorCode::Ok ||
	    m_edges_colored.try_resize(ne) != ErrorCode::Ok || m_edge_lambda.try_resize(ne, 0.0f) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}
	for (uint32_t i = 0u; i < ne; ++i) ++counts[ecolor[i]];
	uint32_t off = 0u;
	for (uint32_t c = 0u; c < num_colors; ++c) {
		if (counts[c] == 0u) continue;
		if (m_color_ranges.try_push_back(ColorRange{off, counts[c]}) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
		cursor[c] = off; off += counts[c];
	}
	for (uint32_t i = 0u; i < ne; ++i) m_edges_colored[cursor[ecolor[i]]++] = m_edges_raw[i];
	m_colors_dirty = false; m_gpu.dirty_edges = true;
	return Result<void>::success();
}

math::SimdVec3 SoftBodySim::vertex_pos(uint32_t v) const noexcept { return math::SimdVec3(m_pos_x[v], m_pos_y[v], m_pos_z[v]); }
math::SimdVec3 SoftBodySim::vertex_vel(uint32_t v) const noexcept { return math::SimdVec3(m_vel_x[v], m_vel_y[v], m_vel_z[v]); }
matter::SpacePos SoftBodySim::world_vertex_pos(uint32_t v) const noexcept { return m_origin.translated(math::SimdDVec3::from_vec3f(vertex_pos(v))); }

spatial::SpaceBounds SoftBodySim::aggregate_bounds() const noexcept {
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

bool SoftBodySim::all_finite() const noexcept {
	for (uint32_t i = 0u; i < vertex_count(); ++i) {
		if (!std::isfinite(m_pos_x[i]) || !std::isfinite(m_pos_y[i]) || !std::isfinite(m_pos_z[i]) ||
		    !std::isfinite(m_vel_x[i]) || !std::isfinite(m_vel_y[i]) || !std::isfinite(m_vel_z[i])) return false;
	}
	return true;
}

float SoftBodySim::compute_dihedral_angle(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) const noexcept {
	const math::SimdVec3 p1 = vertex_pos(v0), e = vertex_pos(v1) - p1;
	const float e_len = e.length();
	if (e_len <= 1e-7f) return 0.0f;
	const math::SimdVec3 c1 = math::SimdVec3::cross(e, vertex_pos(v2) - p1), c2 = math::SimdVec3::cross(vertex_pos(v3) - p1, e);
	const float l1 = c1.length(), l2 = c2.length();
	if (l1 <= 1e-8f || l2 <= 1e-8f) return 0.0f;
	const math::SimdVec3 n1 = c1 / l1, n2 = c2 / l2;
	return std::atan2(math::SimdVec3::dot(math::SimdVec3::cross(n1, n2), e / e_len), math::SimdVec3::dot(n1, n2));
}

float SoftBodySim::compute_tet_signed_volume(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) const noexcept {
	const math::SimdVec3 p0 = vertex_pos(v0);
	return math::SimdVec3::dot(math::SimdVec3::cross(vertex_pos(v1) - p0, vertex_pos(v2) - p0), vertex_pos(v3) - p0) * (1.0f / 6.0f);
}

void SoftBodySim::accumulate_face_forces_cpu() noexcept {
	const uint32_t nv = vertex_count();
	if (m_tris.empty() || (m_config.pressure_pa == 0.0f && m_config.air_density <= 0.0f)) return;
	(void)m_force_x.try_resize(nv, 0.0f); (void)m_force_y.try_resize(nv, 0.0f); (void)m_force_z.try_resize(nv, 0.0f);
	std::memset(m_force_x.data(), 0, nv * sizeof(float));
	std::memset(m_force_y.data(), 0, nv * sizeof(float));
	std::memset(m_force_z.data(), 0, nv * sizeof(float));
	const float p_coeff = 0.5f * m_config.pressure_pa, rho = std::max(0.0f, m_config.air_density);
	for (const TriangleFace &tri : m_tris.span()) {
		const math::SimdVec3 p0 = vertex_pos(tri.v0);
		const math::SimdVec3 cn = math::SimdVec3::cross(vertex_pos(tri.v1) - p0, vertex_pos(tri.v2) - p0);
		const float twice_a = cn.length();
		if (twice_a <= 1e-8f) continue;
		math::SimdVec3 f = cn * p_coeff; // P * A * n = 0.5 * P * (e1 x e2)
		if (rho > 0.0f) {
			const math::SimdVec3 n = cn / twice_a;
			const math::SimdVec3 v_avg = (vertex_vel(tri.v0) + vertex_vel(tri.v1) + vertex_vel(tri.v2)) * (1.0f / 3.0f);
			const float vn = math::SimdVec3::dot(m_config.wind_vel - v_avg, n);
			f += n * (0.25f * rho * m_config.drag_coeff * std::abs(vn) * vn * twice_a);
		}
		const math::SimdVec3 f3 = f * (1.0f / 3.0f);
		for (uint32_t v : {tri.v0, tri.v1, tri.v2}) {
			m_force_x[v] += f3.x(); m_force_y[v] += f3.y(); m_force_z[v] += f3.z();
		}
	}
}

void SoftBodySim::solve_edge_range_cpu(uint32_t begin, uint32_t end, float inv_dt_sq, bool first_iter) noexcept {
	for (uint32_t i = begin; i < end; ++i) {
		const EdgeConstraint &e = m_edges_colored[i];
		const float w0 = m_inv_mass[e.v0], w1 = m_inv_mass[e.v1], ws = w0 + w1;
		if (ws <= 0.0f) { m_edge_lambda[i] = 0.0f; continue; }
		const math::SimdVec3 p0 = vertex_pos(e.v0), d = vertex_pos(e.v1) - p0;
		const float lsq = d.length_sq(), lp = first_iter ? 0.0f : m_edge_lambda[i];
		if (lsq <= 1e-16f) { m_edge_lambda[i] = lp; continue; }
		const float len = std::sqrt(lsq), alpha = e.compliance * inv_dt_sq;
		float dl = -((len - e.rest_len) + alpha * lp) / (ws + alpha), ln = lp + dl;
		if (e.tension_only && ln > 0.0f) { ln = 0.0f; dl = ln - lp; }
		m_edge_lambda[i] = ln;
		if (dl == 0.0f) continue;
		const math::SimdVec3 corr = d * (dl / len);
		if (w0 > 0.0f) { m_pos_x[e.v0] -= w0 * corr.x(); m_pos_y[e.v0] -= w0 * corr.y(); m_pos_z[e.v0] -= w0 * corr.z(); }
		if (w1 > 0.0f) { m_pos_x[e.v1] += w1 * corr.x(); m_pos_y[e.v1] += w1 * corr.y(); m_pos_z[e.v1] += w1 * corr.z(); }
	}
}

void SoftBodySim::solve_bends_cpu(float inv_dt_sq) noexcept {
	constexpr float kTwoPi = 2.0f * std::numbers::pi_v<float>;
	for (uint32_t i = 0u; i < static_cast<uint32_t>(m_bends.size()); ++i) {
		const BendConstraint &b = m_bends[i];
		const float w0 = m_inv_mass[b.v0], w1 = m_inv_mass[b.v1], w2 = m_inv_mass[b.v2], w3 = m_inv_mass[b.v3];
		if (w0 + w1 + w2 + w3 <= 0.0f) continue;
		const math::SimdVec3 p1 = vertex_pos(b.v0), e = vertex_pos(b.v1) - p1;
		const float e_len = e.length();
		if (e_len <= 1e-7f) continue;
		const math::SimdVec3 p3r = vertex_pos(b.v2) - p1, p4r = vertex_pos(b.v3) - p1;
		const math::SimdVec3 c1 = math::SimdVec3::cross(e, p3r), c2 = math::SimdVec3::cross(p4r, e);
		const float l1 = c1.length(), l2 = c2.length();
		if (l1 <= 1e-8f || l2 <= 1e-8f) continue;
		const math::SimdVec3 n1 = c1 / l1, n2 = c2 / l2, eh = e / e_len;
		const float theta = std::atan2(math::SimdVec3::dot(math::SimdVec3::cross(n1, n2), eh), math::SimdVec3::dot(n1, n2));
		const float c = std::remainder(theta - b.rest_angle, kTwoPi);
		const math::SimdVec3 g3 = n1 * (-e_len / l1), g4 = n2 * (-e_len / l2);
		const float t3 = math::SimdVec3::dot(eh, p3r) / e_len, t4 = math::SimdVec3::dot(eh, p4r) / e_len;
		const math::SimdVec3 g2 = g3 * (-t3) + g4 * (-t4), g1 = g3 * (t3 - 1.0f) + g4 * (t4 - 1.0f);
		const float alpha = b.compliance * inv_dt_sq;
		const float denom = w0 * g1.length_sq() + w1 * g2.length_sq() + w2 * g3.length_sq() + w3 * g4.length_sq() + alpha;
		if (denom <= 1e-12f) continue;
		const float dl = -(c + alpha * m_bend_lambda[i]) / denom;
		m_bend_lambda[i] += dl;
		auto ap = [&](uint32_t v, float w, math::SimdVec3 g) noexcept {
			if (w > 0.0f) { const math::SimdVec3 dp = g * (w * dl); m_pos_x[v] += dp.x(); m_pos_y[v] += dp.y(); m_pos_z[v] += dp.z(); }
		};
		ap(b.v0, w0, g1); ap(b.v1, w1, g2); ap(b.v2, w2, g3); ap(b.v3, w3, g4);
	}
}

void SoftBodySim::solve_volumes_cpu(float inv_dt_sq) noexcept {
	for (uint32_t i = 0u; i < static_cast<uint32_t>(m_volumes.size()); ++i) {
		const VolumeConstraint &vc = m_volumes[i];
		const float w0 = m_inv_mass[vc.v0], w1 = m_inv_mass[vc.v1], w2 = m_inv_mass[vc.v2], w3 = m_inv_mass[vc.v3];
		if (w0 + w1 + w2 + w3 <= 0.0f) continue;
		const math::SimdVec3 p0 = vertex_pos(vc.v0);
		const math::SimdVec3 e1 = vertex_pos(vc.v1) - p0, e2 = vertex_pos(vc.v2) - p0, e3 = vertex_pos(vc.v3) - p0;
		const math::SimdVec3 g1 = math::SimdVec3::cross(e2, e3) * (1.0f / 6.0f);
		const math::SimdVec3 g2 = math::SimdVec3::cross(e3, e1) * (1.0f / 6.0f);
		const math::SimdVec3 g3 = math::SimdVec3::cross(e1, e2) * (1.0f / 6.0f);
		const math::SimdVec3 g0 = -(g1 + g2 + g3);
		const float alpha = vc.compliance * inv_dt_sq;
		const float denom = w0 * g0.length_sq() + w1 * g1.length_sq() + w2 * g2.length_sq() + w3 * g3.length_sq() + alpha;
		if (denom <= 1e-12f) continue;
		const float dl = -((math::SimdVec3::dot(g3, e3) - vc.rest_volume) + alpha * m_vol_lambda[i]) / denom;
		m_vol_lambda[i] += dl;
		auto ap = [&](uint32_t v, float w, math::SimdVec3 g) noexcept {
			if (w > 0.0f) { const math::SimdVec3 dp = g * (w * dl); m_pos_x[v] += dp.x(); m_pos_y[v] += dp.y(); m_pos_z[v] += dp.z(); }
		};
		ap(vc.v0, w0, g0); ap(vc.v1, w1, g1); ap(vc.v2, w2, g2); ap(vc.v3, w3, g3);
	}
}

Result<void> SoftBodySim::step(
	const SoftStepParams &params, substrate::JobScheduler *scheduler,
	gpu::MetalRuntime *metal, matter::BodyStore *bodies) noexcept {
	if (!std::isfinite(params.dt) || params.dt <= 0.0f || !params.gravity.is_finite()) return ErrorCode::InvalidArgument;
	if (vertex_count() == 0u) { m_last_used_gpu = false; m_last_gpu_ms = 0.0; return Result<void>::success(); }
	if (m_colors_dirty) if (const auto cr = build_edge_colors(); !cr.ok()) return cr;
	const bool wants_gpu = (metal != nullptr) && (vertex_count() >= m_config.gpu_vertex_threshold) &&
	                       m_bends.empty() && m_volumes.empty() && m_pins.empty() && (m_config.pressure_pa == 0.0f);
	if (wants_gpu && ensure_gpu_ready(metal)) {
		if (const auto gr = step_gpu(params.dt, params.gravity, metal); gr.ok()) { m_last_used_gpu = true; return gr; }
	}
	m_last_used_gpu = false; m_last_gpu_ms = 0.0;
	return step_cpu(params.dt, params.gravity, scheduler, bodies);
}

Result<void> SoftBodySim::step_cpu(
	float dt, math::SimdVec3 gravity, substrate::JobScheduler *scheduler, matter::BodyStore *bodies) noexcept {
	const uint32_t nv = vertex_count(), substeps = std::max(1u, m_config.substeps), iters = std::max(1u, m_config.iterations);
	const float dt_sub = dt / static_cast<float>(substeps), inv_dt = 1.0f / dt_sub, inv_dt_sq = inv_dt * inv_dt;
	const float damping = std::exp(-std::max(0.0f, m_config.linear_damping) * dt_sub);
	const bool has_faces = !m_tris.empty() && (m_config.pressure_pa != 0.0f || m_config.air_density > 0.0f);

	struct PinState {
		math::SimdDVec3 virt_anchor{}, anchor_rel{}, r_world{}, dp_b{}, dtheta_b{}, lambda{};
		math::DQuat q_b = math::DQuat::identity();
		math::SimdVec3 inv_i = math::SimdVec3::zero();
		float inv_m = 0.0f;
		uint8_t dof = 0u;
		bool dynamic = false, valid = false;
	};
	core::AlignedBuffer<PinState, 16> pins;
	if (!m_pins.empty() && bodies != nullptr) {
		if (pins.try_resize(m_pins.size()) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
		for (uint32_t p = 0u; p < static_cast<uint32_t>(m_pins.size()); ++p) {
			const uint32_t slot = m_pins[p].body_slot;
			if (slot >= bodies->size()) continue;
			PinState &ps = pins[p];
			ps.q_b = bodies->rotations()[slot];
			ps.r_world = ps.q_b.rotate(math::SimdDVec3::from_vec3f(m_pins[p].local_anchor));
			ps.virt_anchor = (bodies->positions()[slot] - m_origin) + ps.r_world;
			ps.dynamic = static_cast<matter::MotionType>(bodies->motion_types()[slot]) == matter::MotionType::Dynamic;
			ps.inv_m = ps.dynamic ? bodies->inv_masses()[slot] : 0.0f;
			ps.inv_i = ps.dynamic ? bodies->inv_inertia_diags()[slot] : math::SimdVec3::zero();
			ps.dof = bodies->dof_masks()[slot]; ps.valid = true;
		}
	}

	const float32x4_t v_dt = vdupq_n_f32(dt_sub), v_idt = vdupq_n_f32(inv_dt), v_dmp = vdupq_n_f32(damping);
	const float32x4_t v_gx = vdupq_n_f32(gravity.x()), v_gy = vdupq_n_f32(gravity.y()), v_gz = vdupq_n_f32(gravity.z()), v_z = vdupq_n_f32(0.0f);
	const auto spheres = m_spheres.span();
	const bool has_col = m_config.has_floor || !spheres.empty();
	const float tang_keep = std::max(0.0f, 1.0f - m_config.floor_friction);

	for (uint32_t s = 0u; s < substeps; ++s) {
		if (has_faces) accumulate_face_forces_cpu();
		maybe_par(scheduler, nv, [&](uint32_t begin, uint32_t end) noexcept {
			uint32_t i = begin;
			for (; i + 4u <= end; i += 4u) {
				const float32x4_t px = vld1q_f32(m_pos_x.data() + i), py = vld1q_f32(m_pos_y.data() + i), pz = vld1q_f32(m_pos_z.data() + i);
				vst1q_f32(m_prev_x.data() + i, px); vst1q_f32(m_prev_y.data() + i, py); vst1q_f32(m_prev_z.data() + i, pz);
				const float32x4_t w = vld1q_f32(m_inv_mass.data() + i);
				const uint32x4_t fm = vcgtq_f32(w, v_z);
				const float32x4_t ax = has_faces ? vfmaq_f32(v_gx, vld1q_f32(m_force_x.data() + i), w) : v_gx;
				const float32x4_t ay = has_faces ? vfmaq_f32(v_gy, vld1q_f32(m_force_y.data() + i), w) : v_gy;
				const float32x4_t az = has_faces ? vfmaq_f32(v_gz, vld1q_f32(m_force_z.data() + i), w) : v_gz;
				const float32x4_t vx = vbslq_f32(fm, vfmaq_f32(vmulq_f32(vld1q_f32(m_vel_x.data() + i), v_dmp), ax, v_dt), v_z);
				const float32x4_t vy = vbslq_f32(fm, vfmaq_f32(vmulq_f32(vld1q_f32(m_vel_y.data() + i), v_dmp), ay, v_dt), v_z);
				const float32x4_t vz = vbslq_f32(fm, vfmaq_f32(vmulq_f32(vld1q_f32(m_vel_z.data() + i), v_dmp), az, v_dt), v_z);
				vst1q_f32(m_vel_x.data() + i, vx); vst1q_f32(m_vel_y.data() + i, vy); vst1q_f32(m_vel_z.data() + i, vz);
				vst1q_f32(m_pos_x.data() + i, vfmaq_f32(px, vx, v_dt));
				vst1q_f32(m_pos_y.data() + i, vfmaq_f32(py, vy, v_dt));
				vst1q_f32(m_pos_z.data() + i, vfmaq_f32(pz, vz, v_dt));
			}
			for (; i < end; ++i) {
				m_prev_x[i] = m_pos_x[i]; m_prev_y[i] = m_pos_y[i]; m_prev_z[i] = m_pos_z[i];
				const float w = m_inv_mass[i];
				if (w <= 0.0f) { m_vel_x[i] = m_vel_y[i] = m_vel_z[i] = 0.0f; continue; }
				const float vx = m_vel_x[i] * damping + (gravity.x() + (has_faces ? m_force_x[i] * w : 0.0f)) * dt_sub;
				const float vy = m_vel_y[i] * damping + (gravity.y() + (has_faces ? m_force_y[i] * w : 0.0f)) * dt_sub;
				const float vz = m_vel_z[i] * damping + (gravity.z() + (has_faces ? m_force_z[i] * w : 0.0f)) * dt_sub;
				m_vel_x[i] = vx; m_vel_y[i] = vy; m_vel_z[i] = vz;
				m_pos_x[i] += vx * dt_sub; m_pos_y[i] += vy * dt_sub; m_pos_z[i] += vz * dt_sub;
			}
		});
		std::memset(m_bend_lambda.data(), 0, m_bend_lambda.size() * sizeof(float));
		std::memset(m_vol_lambda.data(), 0, m_vol_lambda.size() * sizeof(float));
		for (uint32_t p = 0u; p < static_cast<uint32_t>(pins.size()); ++p) {
			if (!pins[p].valid) continue;
			const uint32_t slot = m_pins[p].body_slot;
			const auto va = bodies->linear_velocities()[slot] + math::SimdDVec3::cross(bodies->angular_velocities()[slot], pins[p].r_world);
			pins[p].anchor_rel = pins[p].virt_anchor + va * static_cast<double>(dt_sub);
			pins[p].dp_b = pins[p].dtheta_b = pins[p].lambda = math::SimdDVec3::zero();
		}

		for (uint32_t it = 0u; it < iters; ++it) {
			for (const ColorRange &cr : m_color_ranges.span()) {
				maybe_par(scheduler, cr.count, [&](uint32_t b, uint32_t e) noexcept {
					solve_edge_range_cpu(cr.offset + b, cr.offset + e, inv_dt_sq, it == 0u);
				});
			}
			if (!m_bends.empty()) solve_bends_cpu(inv_dt_sq);
			if (!m_volumes.empty()) solve_volumes_cpu(inv_dt_sq);
			for (uint32_t p = 0u; p < static_cast<uint32_t>(pins.size()); ++p) {
				PinState &ps = pins[p];
				if (!ps.valid) continue;
				const PinConstraint &pin = m_pins[p];
				const float wv = m_inv_mass[pin.vertex];
				const math::SimdDVec3 c_vec = math::SimdDVec3::from_vec3f(vertex_pos(pin.vertex)) -
				                              (ps.anchor_rel + ps.dp_b + math::SimdDVec3::cross(ps.dtheta_b, ps.r_world));
				const double d = c_vec.length();
				if (d <= 1e-12) continue;
				const math::SimdDVec3 n = c_vec / d, rxn = math::SimdDVec3::cross(ps.r_world, n);
				const double wb_lin = ps.dynamic ? static_cast<double>(ps.inv_m) * mask_lin_dof(n, ps.dof).length_sq() : 0.0;
				const double wb_ang = ps.dynamic ? math::SimdDVec3::dot(rxn, apply_body_inv_inertia(ps.q_b, ps.inv_i, rxn, ps.dof)) : 0.0;
				const double alpha = static_cast<double>(pin.compliance) * static_cast<double>(inv_dt_sq);
				const double denom = static_cast<double>(wv) + wb_lin + wb_ang + alpha;
				if (denom <= 1e-16) continue;
				const math::SimdDVec3 jd = n * (-(d + alpha * math::SimdDVec3::dot(ps.lambda, n)) / denom);
				ps.lambda += jd;
				if (wv > 0.0f) {
					const math::SimdDVec3 dpv = jd * static_cast<double>(wv);
					m_pos_x[pin.vertex] += static_cast<float>(dpv.x());
					m_pos_y[pin.vertex] += static_cast<float>(dpv.y());
					m_pos_z[pin.vertex] += static_cast<float>(dpv.z());
				}
				if (ps.dynamic) {
					ps.dp_b -= mask_lin_dof(jd, ps.dof) * static_cast<double>(ps.inv_m);
					ps.dtheta_b -= apply_body_inv_inertia(ps.q_b, ps.inv_i, math::SimdDVec3::cross(ps.r_world, jd), ps.dof);
				}
			}
		}

		for (uint32_t p = 0u; p < static_cast<uint32_t>(pins.size()); ++p) {
			PinState &ps = pins[p];
			if (!ps.valid) continue;
			ps.virt_anchor = ps.anchor_rel + ps.dp_b + math::SimdDVec3::cross(ps.dtheta_b, ps.r_world);
			if (ps.dynamic && ps.lambda.length_sq() > 0.0) {
				(void)bodies->apply_impulse_at_offset(bodies->handle_at_slot(m_pins[p].body_slot), ps.lambda * (-static_cast<double>(inv_dt)), ps.r_world, true);
			}
		}

		maybe_par(scheduler, nv, [&](uint32_t begin, uint32_t end) noexcept {
			if (!has_col) {
				uint32_t i = begin;
				for (; i + 4u <= end; i += 4u) {
					const uint32x4_t fm = vcgtq_f32(vld1q_f32(m_inv_mass.data() + i), v_z);
					vst1q_f32(m_vel_x.data() + i, vbslq_f32(fm, vmulq_f32(vsubq_f32(vld1q_f32(m_pos_x.data() + i), vld1q_f32(m_prev_x.data() + i)), v_idt), v_z));
					vst1q_f32(m_vel_y.data() + i, vbslq_f32(fm, vmulq_f32(vsubq_f32(vld1q_f32(m_pos_y.data() + i), vld1q_f32(m_prev_y.data() + i)), v_idt), v_z));
					vst1q_f32(m_vel_z.data() + i, vbslq_f32(fm, vmulq_f32(vsubq_f32(vld1q_f32(m_pos_z.data() + i), vld1q_f32(m_prev_z.data() + i)), v_idt), v_z));
				}
				for (; i < end; ++i) {
					if (m_inv_mass[i] <= 0.0f) { m_vel_x[i] = m_vel_y[i] = m_vel_z[i] = 0.0f; continue; }
					m_vel_x[i] = (m_pos_x[i] - m_prev_x[i]) * inv_dt;
					m_vel_y[i] = (m_pos_y[i] - m_prev_y[i]) * inv_dt;
					m_vel_z[i] = (m_pos_z[i] - m_prev_z[i]) * inv_dt;
				}
				return;
			}
			for (uint32_t i = begin; i < end; ++i) {
				if (m_inv_mass[i] <= 0.0f) { m_vel_x[i] = m_vel_y[i] = m_vel_z[i] = 0.0f; continue; }
				math::SimdVec3 p = vertex_pos(i), prev(m_prev_x[i], m_prev_y[i], m_prev_z[i]);
				const math::SimdVec3 v_pre = (p - prev) * inv_dt;
				math::SimdVec3 n = math::SimdVec3::unit_y();
				bool hit = resolve_spheres_cpu(p, spheres, n);
				if (m_config.has_floor && p.y() < m_config.floor_y) { p = math::SimdVec3(p.x(), m_config.floor_y, p.z()); n = math::SimdVec3::unit_y(); hit = true; }
				math::SimdVec3 v = (p - prev) * inv_dt;
				if (hit) {
					const float vn_pre = math::SimdVec3::dot(v_pre, n), vn = math::SimdVec3::dot(v, n);
					v = (v - n * vn) * tang_keep + n * ((vn_pre < 0.0f) ? std::max(vn, -m_config.floor_restitution * vn_pre) : vn);
				}
				m_pos_x[i] = p.x(); m_pos_y[i] = p.y(); m_pos_z[i] = p.z();
				m_vel_x[i] = v.x(); m_vel_y[i] = v.y(); m_vel_z[i] = v.z();
			}
		});
	}
	return Result<void>::success();
}

bool SoftBodySim::ensure_gpu_ready(gpu::MetalRuntime *metal) noexcept {
	if (m_gpu.runtime != metal) {
		release_gpu_buffers();
		auto p0 = metal->create_pipeline("boil_xpbd_predict");
		auto p1 = metal->create_pipeline("boil_xpbd_edge_batch");
		auto p2 = metal->create_pipeline("boil_xpbd_finalize");
		if (!p0.ok() || !p1.ok() || !p2.ok()) return false;
		m_gpu.runtime = metal; m_gpu.pso_predict = p0.value(); m_gpu.pso_edge = p1.value(); m_gpu.pso_finalize = p2.value();
		m_gpu.dirty_verts = m_gpu.dirty_edges = m_gpu.dirty_spheres = true;
	}
	const uint64_t vb = static_cast<uint64_t>(vertex_count()) * sizeof(float);
	const uint64_t ne = static_cast<uint64_t>(m_edges_colored.size()), ns = static_cast<uint64_t>(m_spheres.size());
	const bool ok =
		ensure_shared_buf(metal, m_gpu.pos_x, vb) && ensure_shared_buf(metal, m_gpu.pos_y, vb) && ensure_shared_buf(metal, m_gpu.pos_z, vb) &&
		ensure_shared_buf(metal, m_gpu.prev_x, vb) && ensure_shared_buf(metal, m_gpu.prev_y, vb) && ensure_shared_buf(metal, m_gpu.prev_z, vb) &&
		ensure_shared_buf(metal, m_gpu.vel_x, vb) && ensure_shared_buf(metal, m_gpu.vel_y, vb) && ensure_shared_buf(metal, m_gpu.vel_z, vb) &&
		ensure_shared_buf(metal, m_gpu.inv_mass, vb) && ensure_shared_buf(metal, m_gpu.edges, ne * sizeof(GpuEdge)) &&
		ensure_shared_buf(metal, m_gpu.edge_lambda, ne * sizeof(float)) && ensure_shared_buf(metal, m_gpu.spheres, ns * sizeof(GpuSphere));
	if (!ok) return false;
	if (m_gpu.dirty_verts) {
		const std::size_t nb = static_cast<std::size_t>(vb);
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
	if (m_gpu.dirty_spheres) {
		auto *dst = static_cast<GpuSphere *>(metal->buffer_contents(m_gpu.spheres));
		if (ns == 0u) dst[0] = GpuSphere{};
		else for (uint32_t i = 0u; i < static_cast<uint32_t>(ns); ++i) dst[i] = {m_spheres[i].center.x(), m_spheres[i].center.y(), m_spheres[i].center.z(), m_spheres[i].radius};
		m_gpu.dirty_spheres = false;
	}
	return true;
}

Result<void> SoftBodySim::step_gpu(float dt, math::SimdVec3 gravity, gpu::MetalRuntime *metal) noexcept {
	const uint32_t nv = vertex_count(), substeps = std::max(1u, m_config.substeps), iters = std::max(1u, m_config.iterations);
	const uint32_t ncolors = static_cast<uint32_t>(m_color_ranges.size());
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
	const gpu::BufferBinding fin_b[11] = {
		{0u, m_gpu.pos_x, 0u}, {1u, m_gpu.pos_y, 0u}, {2u, m_gpu.pos_z, 0u},
		{3u, m_gpu.prev_x, 0u}, {4u, m_gpu.prev_y, 0u}, {5u, m_gpu.prev_z, 0u},
		{6u, m_gpu.vel_x, 0u}, {7u, m_gpu.vel_y, 0u}, {8u, m_gpu.vel_z, 0u},
		{9u, m_gpu.inv_mass, 0u}, {10u, m_gpu.spheres, 0u},
	};
	const GpuPredictParams pred_p{nv, dt_sub, damping, 0u, {gravity.x(), gravity.y(), gravity.z(), 0.0f},
	                              {m_config.wind_vel.x(), m_config.wind_vel.y(), m_config.wind_vel.z(), m_config.air_density}};
	const GpuFinalizeParams fin_p{nv, inv_dt, m_config.floor_y, m_config.has_floor ? 1u : 0u,
	                              m_config.floor_restitution, m_config.floor_friction, static_cast<uint32_t>(m_spheres.size()), 0u};

	const std::size_t ep_count = static_cast<std::size_t>(iters) * ncolors;
	core::AlignedBuffer<GpuEdgeParams, 16> ep;
	core::AlignedBuffer<gpu::DispatchDesc, 16> descs;
	if (ep.try_reserve(ep_count) != ErrorCode::Ok || descs.try_reserve(static_cast<std::size_t>(substeps) * (2u + ep_count)) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}
	for (uint32_t it = 0u; it < iters; ++it) {
		for (const ColorRange &cr : m_color_ranges.span()) (void)ep.try_push_back(GpuEdgeParams{cr.offset, cr.count, inv_dt_sq, it == 0u ? 1u : 0u});
	}
	for (uint32_t s = 0u; s < substeps; ++s) {
		(void)descs.try_push_back({m_gpu.pso_predict, nv, 1u, 1u, kXpbdGroupSize, 1u, 1u, pred_b, 10u, &pred_p, sizeof(pred_p), 10u});
		for (uint32_t i = 0u; i < static_cast<uint32_t>(ep_count); ++i) {
			(void)descs.try_push_back({m_gpu.pso_edge, ep[i].edge_count, 1u, 1u, kXpbdGroupSize, 1u, 1u, edge_b, 6u, &ep[i], sizeof(GpuEdgeParams), 6u});
		}
		(void)descs.try_push_back({m_gpu.pso_finalize, nv, 1u, 1u, kXpbdGroupSize, 1u, 1u, fin_b, 11u, &fin_p, sizeof(fin_p), 11u});
	}
	double gpu_ms = 0.0;
	if (const auto dr = metal->dispatch_batch_sync(descs.data(), static_cast<uint32_t>(descs.size()), &gpu_ms); !dr.ok()) return dr;
	m_last_gpu_ms = gpu_ms;
	const std::size_t nb = static_cast<std::size_t>(nv) * sizeof(float);
	std::memcpy(m_pos_x.data(), metal->buffer_contents(m_gpu.pos_x), nb);
	std::memcpy(m_pos_y.data(), metal->buffer_contents(m_gpu.pos_y), nb);
	std::memcpy(m_pos_z.data(), metal->buffer_contents(m_gpu.pos_z), nb);
	std::memcpy(m_vel_x.data(), metal->buffer_contents(m_gpu.vel_x), nb);
	std::memcpy(m_vel_y.data(), metal->buffer_contents(m_gpu.vel_y), nb);
	std::memcpy(m_vel_z.data(), metal->buffer_contents(m_gpu.vel_z), nb);
	return Result<void>::success();
}

} // namespace boil::soft

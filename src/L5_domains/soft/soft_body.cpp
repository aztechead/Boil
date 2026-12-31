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

inline constexpr uint32_t kParallelMin = 1024u;
inline constexpr uint32_t kMaxColorWords = 4u;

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
	m_bends = std::move(o.m_bends); m_bends_colored = std::move(o.m_bends_colored);
	m_bend_lambda = std::move(o.m_bend_lambda); m_bend_color_ranges = std::move(o.m_bend_color_ranges);
	m_volumes = std::move(o.m_volumes); m_vol_lambda = std::move(o.m_vol_lambda);
	m_pins = std::move(o.m_pins); m_tris = std::move(o.m_tris); m_spheres = std::move(o.m_spheres); m_ignored_bodies = std::move(o.m_ignored_bodies);
	m_config = o.m_config; m_origin = o.m_origin; m_origin_vel = o.m_origin_vel; m_sleeping = o.m_sleeping; o.m_sleeping = false;
	m_colors_dirty = o.m_colors_dirty; m_bend_colors_dirty = o.m_bend_colors_dirty;
	m_last_used_gpu = o.m_last_used_gpu; m_gpu_dirty_cpu = o.m_gpu_dirty_cpu; m_last_gpu_ms = o.m_last_gpu_ms;
	m_gpu = std::move(o.m_gpu); o.m_gpu = GpuState{}; o.m_gpu_dirty_cpu = false;
}

void SoftBodySim::clear() noexcept {
	m_pos_x.clear(); m_pos_y.clear(); m_pos_z.clear();
	m_prev_x.clear(); m_prev_y.clear(); m_prev_z.clear();
	m_vel_x.clear(); m_vel_y.clear(); m_vel_z.clear();
	m_inv_mass.clear(); m_force_x.clear(); m_force_y.clear(); m_force_z.clear();
	m_edges_raw.clear(); m_edges_colored.clear(); m_edge_lambda.clear(); m_color_ranges.clear();
	m_bends.clear(); m_bends_colored.clear(); m_bend_lambda.clear(); m_bend_color_ranges.clear();
	m_volumes.clear(); m_vol_lambda.clear();
	m_pins.clear(); m_tris.clear(); m_spheres.clear(); m_ignored_bodies.clear(); m_sleeping = false;
	m_colors_dirty = false; m_bend_colors_dirty = false; m_last_used_gpu = false;
	m_gpu_dirty_cpu = false; m_last_gpu_ms = 0.0;
	m_gpu.dirty_verts = true; m_gpu.dirty_edges = true; m_gpu.dirty_bends = true; m_gpu.dirty_spheres = true;
	m_gpu.dirty_tris = true;
}

void SoftBodySim::set_wind(math::SimdVec3 wind_vel, float air_density) noexcept {
	if (wind_vel.is_finite()) m_config.wind_vel = wind_vel;
	if (std::isfinite(air_density)) m_config.air_density = std::max(0.0f, air_density);
}
void SoftBodySim::set_floor(bool enabled, float floor_y) noexcept { m_config.has_floor = enabled; if (std::isfinite(floor_y)) m_config.floor_y = floor_y; }
void SoftBodySim::recenter_origin_if_far(float threshold) noexcept {
	const uint32_t nv = vertex_count();
	if (nv == 0u || m_gpu_dirty_cpu || !std::isfinite(threshold) || threshold < 0.0f) return;
	for (uint32_t i = 0u; i < nv; ++i) if (m_inv_mass[i] <= 0.0f) return;
	double sx = 0.0, sy = 0.0, sz = 0.0;
	for (uint32_t i = 0u; i < nv; ++i) { sx += static_cast<double>(m_pos_x[i]); sy += static_cast<double>(m_pos_y[i]); sz += static_cast<double>(m_pos_z[i]); }
	const double inv_n = 1.0 / static_cast<double>(nv), cx = sx * inv_n, cy = sy * inv_n, cz = sz * inv_n, t = static_cast<double>(threshold);
	if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(cz) || cx * cx + cy * cy + cz * cz <= t * t) return;
	const float ox = static_cast<float>(cx), oy = static_cast<float>(cy), oz = static_cast<float>(cz);
	m_origin = m_origin.translated(math::SimdDVec3(ox, oy, oz));
	if (m_config.has_floor) m_config.floor_y -= oy;
	if (!m_spheres.empty()) { const math::SimdVec3 shift(ox, oy, oz); for (SphereCollider &s : m_spheres.span()) s.center -= shift; m_gpu.dirty_spheres = true; }
	for (uint32_t i = 0u; i < nv; ++i) { m_pos_x[i] -= ox; m_pos_y[i] -= oy; m_pos_z[i] -= oz; m_prev_x[i] -= ox; m_prev_y[i] -= oy; m_prev_z[i] -= oz; }
	m_gpu.dirty_verts = true;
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
	sync_from_gpu();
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
	m_bend_colors_dirty = true; m_gpu.dirty_bends = true;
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
	if (pin.vertex >= vertex_count() || (pin.body_slot == kInvalidIndex && !pin.body_handle.is_valid()) ||
	    !pin.local_anchor.is_finite() || !std::isfinite(pin.compliance) || pin.compliance < 0.0f ||
	    !std::isfinite(pin.rest_length) || pin.rest_length < 0.0f) return ErrorCode::InvalidArgument;
	return (m_pins.try_push_back(pin) == ErrorCode::Ok) ? Result<void>::success() : ErrorCode::OutOfMemory;
}

void SoftBodySim::refresh_pin_slots(const matter::BodyStore &bodies) noexcept {
	for (PinConstraint &pin : m_pins.span()) {
		if (pin.body_handle.is_valid()) pin.body_slot = bodies.slot_of(pin.body_handle);
	}
}

uint32_t SoftBodySim::prune_dead_pins(const matter::BodyStore &bodies) noexcept {
	uint32_t removed = 0u, i = 0u;
	while (i < static_cast<uint32_t>(m_pins.size())) {
		PinConstraint &pin = m_pins[i];
		const bool alive = pin.body_handle.is_valid()
			? bodies.is_alive(pin.body_handle)
			: (pin.body_slot < bodies.size() && bodies.handle_at_slot(pin.body_slot).is_valid());
		if (!alive) {
			const uint32_t last = static_cast<uint32_t>(m_pins.size()) - 1u;
			if (i != last) m_pins[i] = m_pins[last];
			m_pins.pop_back(); ++removed;
		} else {
			if (pin.body_handle.is_valid()) pin.body_slot = bodies.slot_of(pin.body_handle);
			++i;
		}
	}
	return removed;
}

Result<void> SoftBodySim::add_triangle(uint32_t v0, uint32_t v1, uint32_t v2) noexcept {
	const uint32_t nv = vertex_count();
	if (v0 >= nv || v1 >= nv || v2 >= nv) return ErrorCode::InvalidArgument;
	if (m_tris.try_push_back(TriangleFace{v0, v1, v2}) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	m_gpu.dirty_tris = true;
	return Result<void>::success();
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
			const bool pin = d.horizontal_xz
				? (d.pin_top_corners && (y == 0u || y + 1u == h) && (x == 0u || x + 1u == w))
				: (d.pin_top_corners && y == 0u && (x == 0u || x + 1u == w));
			const math::SimdVec3 p = d.horizontal_xz
				? math::SimdVec3(d.top_left.x() + static_cast<float>(x) * d.spacing, d.top_left.y(),
				                 d.top_left.z() + static_cast<float>(y) * d.spacing)
				: math::SimdVec3(d.top_left.x() + static_cast<float>(x) * d.spacing,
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
	if (const auto er = build_edge_colors(); !er.ok()) return er;
	return build_bend_colors();
}

bool SoftBodySim::apply_impulse(uint32_t v, math::SimdVec3 impulse) noexcept {
	if (v >= vertex_count() || !impulse.is_finite() || m_inv_mass[v] <= 0.0f) return false;
	sync_from_gpu();
	const float w = m_inv_mass[v];
	m_vel_x[v] += impulse.x() * w; m_vel_y[v] += impulse.y() * w; m_vel_z[v] += impulse.z() * w;
	m_gpu.dirty_verts = true;
	return true;
}

void SoftBodySim::set_vertex_position(uint32_t v, math::SimdVec3 p) noexcept {
	if (v >= vertex_count() || !p.is_finite()) return;
	sync_from_gpu(); m_pos_x[v] = m_prev_x[v] = p.x(); m_pos_y[v] = m_prev_y[v] = p.y(); m_pos_z[v] = m_prev_z[v] = p.z(); m_gpu.dirty_verts = true;
}
void SoftBodySim::set_vertex_velocity(uint32_t v, math::SimdVec3 vel) noexcept {
	if (v >= vertex_count() || !vel.is_finite()) return;
	sync_from_gpu(); m_vel_x[v] = vel.x(); m_vel_y[v] = vel.y(); m_vel_z[v] = vel.z(); m_gpu.dirty_verts = true;
}
void SoftBodySim::set_vertex_inv_mass(uint32_t v, float w) noexcept {
	if (v >= vertex_count() || !std::isfinite(w) || w < 0.0f) return;
	sync_from_gpu(); m_inv_mass[v] = w; m_gpu.dirty_verts = true;
}
void SoftBodySim::set_all_dynamic_velocity(math::SimdVec3 vel) noexcept {
	if (!vel.is_finite()) return;
	sync_from_gpu();
	for (uint32_t i = 0u; i < vertex_count(); ++i) if (m_inv_mass[i] > 0.0f) { m_vel_x[i] = vel.x(); m_vel_y[i] = vel.y(); m_vel_z[i] = vel.z(); }
	m_gpu.dirty_verts = true;
}
void SoftBodySim::set_material_compliances(float stretch_c, float bend_c) noexcept {
	if (std::isfinite(stretch_c) && stretch_c >= 0.0f) { for (auto &e : m_edges_raw.span()) e.compliance = stretch_c; for (auto &e : m_edges_colored.span()) e.compliance = stretch_c; m_gpu.dirty_edges = true; }
	if (std::isfinite(bend_c) && bend_c >= 0.0f) { for (auto &b : m_bends.span()) b.compliance = bend_c; for (auto &b : m_bends_colored.span()) b.compliance = bend_c; m_gpu.dirty_bends = true; }
}
void SoftBodySim::enforce_floor_cpu() noexcept {
	if (!m_config.has_floor || vertex_count() == 0u || m_gpu_dirty_cpu) return;
	const float fy = m_config.floor_y, keep = std::max(0.0f, 1.0f - m_config.floor_friction);
	bool touched = false;
	for (uint32_t i = 0u; i < vertex_count(); ++i) {
		if (m_inv_mass[i] <= 0.0f || m_pos_y[i] >= fy) continue;
		m_pos_y[i] = fy; touched = true;
		if (m_vel_y[i] < 0.0f) { m_vel_y[i] = -m_config.floor_restitution * m_vel_y[i]; m_vel_x[i] *= keep; m_vel_z[i] *= keep; }
	}
	if (touched) m_gpu.dirty_verts = true;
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
		const std::size_t b0 = static_cast<std::size_t>(e.v0) * kMaxColorWords, b1 = static_cast<std::size_t>(e.v1) * kMaxColorWords;
		uint32_t c = kMaxBits;
		for (uint32_t w = 0u; w < kMaxColorWords; ++w) {
			if (const uint64_t avail = ~(masks[b0 + w] | masks[b1 + w]); avail != 0ull) { c = w * 64u + static_cast<uint32_t>(std::countr_zero(avail)); break; }
		}
		if (c < kMaxBits) { const uint64_t bit = 1ull << (c % 64u); masks[b0 + c / 64u] |= bit; masks[b1 + c / 64u] |= bit; }
		else c = std::max(num_colors, kMaxBits);
		ecolor[i] = c; num_colors = std::max(num_colors, c + 1u);
	}
	if (counts.try_resize(num_colors, 0u) != ErrorCode::Ok || cursor.try_resize(num_colors, 0u) != ErrorCode::Ok ||
	    m_edges_colored.try_resize(ne) != ErrorCode::Ok || m_edge_lambda.try_resize(ne, 0.0f) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	for (uint32_t i = 0u; i < ne; ++i) ++counts[ecolor[i]];
	uint32_t off = 0u;
	for (uint32_t c = 0u; c < num_colors; ++c) {
		if (counts[c] == 0u) continue;
		if (m_color_ranges.try_push_back(ColorRange{off, counts[c]}) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
		cursor[c] = off; off += counts[c];
	}
	for (uint32_t i = 0u; i < ne; ++i) m_edges_colored[cursor[ecolor[i]]++] = m_edges_raw[i];
	m_colors_dirty = false; m_gpu.dirty_edges = true; return Result<void>::success();
}
Result<void> SoftBodySim::build_bend_colors() noexcept {
	m_bends_colored.clear(); m_bend_color_ranges.clear(); m_bend_lambda.clear();
	const uint32_t nb = bend_count(), nv = vertex_count();
	if (nb == 0u) { m_bend_colors_dirty = false; m_gpu.dirty_bends = true; return Result<void>::success(); }
	core::AlignedBuffer<uint64_t, 16> masks;
	core::AlignedBuffer<uint32_t, 16> bcolor, counts, cursor;
	if (masks.try_resize(static_cast<std::size_t>(nv) * kMaxColorWords, 0ull) != ErrorCode::Ok || bcolor.try_resize(nb, 0u) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	uint32_t num_colors = 0u;
	constexpr uint32_t kMaxBits = kMaxColorWords * 64u;
	for (uint32_t i = 0u; i < nb; ++i) {
		const BendConstraint &b = m_bends[i];
		const uint32_t raw_v[4] = {b.v0, b.v1, b.v2, b.v3};
		uint32_t uniq_v[4] = {}, nu = 0u;
		for (uint32_t v : raw_v) {
			bool seen = false;
			for (uint32_t k = 0u; k < nu; ++k) if (uniq_v[k] == v) { seen = true; break; }
			if (!seen) uniq_v[nu++] = v;
		}
		uint32_t c = kMaxBits;
		for (uint32_t w = 0u; w < kMaxColorWords; ++w) {
			uint64_t used = 0ull;
			for (uint32_t k = 0u; k < nu; ++k) used |= masks[static_cast<std::size_t>(uniq_v[k]) * kMaxColorWords + w];
			if (const uint64_t avail = ~used; avail != 0ull) { c = w * 64u + static_cast<uint32_t>(std::countr_zero(avail)); break; }
		}
		if (c < kMaxBits) {
			const uint64_t bit = 1ull << (c % 64u);
			const uint32_t word = c / 64u;
			for (uint32_t k = 0u; k < nu; ++k) masks[static_cast<std::size_t>(uniq_v[k]) * kMaxColorWords + word] |= bit;
		} else c = std::max(num_colors, kMaxBits);
		bcolor[i] = c; num_colors = std::max(num_colors, c + 1u);
	}
	if (counts.try_resize(num_colors, 0u) != ErrorCode::Ok || cursor.try_resize(num_colors, 0u) != ErrorCode::Ok ||
	    m_bends_colored.try_resize(nb) != ErrorCode::Ok || m_bend_lambda.try_resize(nb, 0.0f) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	for (uint32_t i = 0u; i < nb; ++i) ++counts[bcolor[i]];
	uint32_t off = 0u;
	for (uint32_t c = 0u; c < num_colors; ++c) {
		if (counts[c] == 0u) continue;
		if (m_bend_color_ranges.try_push_back(ColorRange{off, counts[c]}) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
		cursor[c] = off; off += counts[c];
	}
	for (uint32_t i = 0u; i < nb; ++i) m_bends_colored[cursor[bcolor[i]]++] = m_bends[i];
	m_bend_colors_dirty = false; m_gpu.dirty_bends = true; return Result<void>::success();
}

math::SimdVec3 SoftBodySim::vertex_pos(uint32_t v) const noexcept {
	sync_from_gpu();
	return math::SimdVec3(m_pos_x[v], m_pos_y[v], m_pos_z[v]);
}
math::SimdVec3 SoftBodySim::vertex_vel(uint32_t v) const noexcept {
	sync_from_gpu();
	return math::SimdVec3(m_vel_x[v], m_vel_y[v], m_vel_z[v]);
}
matter::SpacePos SoftBodySim::world_vertex_pos(uint32_t v) const noexcept {
	return m_origin.translated(math::SimdDVec3::from_vec3f(vertex_pos(v)));
}
spatial::SpaceBounds SoftBodySim::aggregate_bounds() const noexcept {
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
bool SoftBodySim::all_finite() const noexcept {
	sync_from_gpu();
	for (uint32_t i = 0u; i < vertex_count(); ++i)
		if (!std::isfinite(m_pos_x[i]) || !std::isfinite(m_pos_y[i]) || !std::isfinite(m_pos_z[i]) || !std::isfinite(m_vel_x[i]) || !std::isfinite(m_vel_y[i]) || !std::isfinite(m_vel_z[i])) return false;
	return true;
}
float SoftBodySim::compute_dihedral_angle(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) const noexcept {
	sync_from_gpu();
	const math::SimdVec3 p1(m_pos_x[v0], m_pos_y[v0], m_pos_z[v0]), e = math::SimdVec3(m_pos_x[v1], m_pos_y[v1], m_pos_z[v1]) - p1;
	const float e_len = e.length();
	if (e_len <= 1e-7f) return 0.0f;
	const math::SimdVec3 c1 = math::SimdVec3::cross(e, math::SimdVec3(m_pos_x[v2], m_pos_y[v2], m_pos_z[v2]) - p1);
	const math::SimdVec3 c2 = math::SimdVec3::cross(math::SimdVec3(m_pos_x[v3], m_pos_y[v3], m_pos_z[v3]) - p1, e);
	const float l1 = c1.length(), l2 = c2.length();
	if (l1 <= 1e-8f || l2 <= 1e-8f) return 0.0f;
	const math::SimdVec3 n1 = c1 / l1, n2 = c2 / l2;
	return std::atan2(math::SimdVec3::dot(math::SimdVec3::cross(n1, n2), e / e_len), math::SimdVec3::dot(n1, n2));
}
float SoftBodySim::compute_tet_signed_volume(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) const noexcept {
	sync_from_gpu();
	const math::SimdVec3 p0(m_pos_x[v0], m_pos_y[v0], m_pos_z[v0]);
	return math::SimdVec3::dot(math::SimdVec3::cross(math::SimdVec3(m_pos_x[v1], m_pos_y[v1], m_pos_z[v1]) - p0,
		math::SimdVec3(m_pos_x[v2], m_pos_y[v2], m_pos_z[v2]) - p0), math::SimdVec3(m_pos_x[v3], m_pos_y[v3], m_pos_z[v3]) - p0) * (1.0f / 6.0f);
}

ErrorCode SoftBodySim::accumulate_face_forces_cpu(float dt_sub) noexcept {
	const uint32_t nv = vertex_count();
	if (m_tris.empty() || (m_config.pressure_pa == 0.0f && m_config.air_density <= 0.0f)) return ErrorCode::Ok;
	if (m_force_x.try_resize(nv, 0.0f) != ErrorCode::Ok || m_force_y.try_resize(nv, 0.0f) != ErrorCode::Ok ||
	    m_force_z.try_resize(nv, 0.0f) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	std::memset(m_force_x.data(), 0, nv * sizeof(float));
	std::memset(m_force_y.data(), 0, nv * sizeof(float));
	std::memset(m_force_z.data(), 0, nv * sizeof(float));
	const float p_coeff = 0.5f * m_config.pressure_pa, rho = std::max(0.0f, m_config.air_density);
	core::AlignedBuffer<float, 64> dk, dx, dy, dz;
	if (rho > 0.0f) {
		if (dk.try_resize(nv, 0.0f) != ErrorCode::Ok || dx.try_resize(nv, 0.0f) != ErrorCode::Ok ||
		    dy.try_resize(nv, 0.0f) != ErrorCode::Ok || dz.try_resize(nv, 0.0f) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
		std::memset(dk.data(), 0, nv * sizeof(float)); std::memset(dx.data(), 0, nv * sizeof(float));
		std::memset(dy.data(), 0, nv * sizeof(float)); std::memset(dz.data(), 0, nv * sizeof(float));
	}
	for (const TriangleFace &tri : m_tris.span()) {
		const math::SimdVec3 p0(m_pos_x[tri.v0], m_pos_y[tri.v0], m_pos_z[tri.v0]);
		const math::SimdVec3 cn = math::SimdVec3::cross(
			math::SimdVec3(m_pos_x[tri.v1], m_pos_y[tri.v1], m_pos_z[tri.v1]) - p0,
			math::SimdVec3(m_pos_x[tri.v2], m_pos_y[tri.v2], m_pos_z[tri.v2]) - p0);
		const float twice_a = cn.length();
		if (twice_a <= 1e-8f) continue;
		const math::SimdVec3 fp3 = cn * (p_coeff * (1.0f / 3.0f));
		for (uint32_t v : {tri.v0, tri.v1, tri.v2}) { m_force_x[v] += fp3.x(); m_force_y[v] += fp3.y(); m_force_z[v] += fp3.z(); }
		if (rho > 0.0f) {
			const math::SimdVec3 n = cn / twice_a;
			const math::SimdVec3 v_avg = (math::SimdVec3(m_vel_x[tri.v0], m_vel_y[tri.v0], m_vel_z[tri.v0]) +
				math::SimdVec3(m_vel_x[tri.v1], m_vel_y[tri.v1], m_vel_z[tri.v1]) +
				math::SimdVec3(m_vel_x[tri.v2], m_vel_y[tri.v2], m_vel_z[tri.v2])) * (1.0f / 3.0f);
			const float vn = math::SimdVec3::dot(m_config.wind_vel - v_avg, n);
			const float c3 = (0.25f * rho * m_config.drag_coeff * std::abs(vn) * twice_a) * (1.0f / 3.0f);
			const math::SimdVec3 fd3 = n * (c3 * vn);
			for (uint32_t v : {tri.v0, tri.v1, tri.v2}) { dk[v] += c3; dx[v] += fd3.x(); dy[v] += fd3.y(); dz[v] += fd3.z(); }
		}
	}
	if (rho > 0.0f) {
		for (uint32_t v = 0u; v < nv; ++v) {
			const float denom = 1.0f + dk[v] * m_inv_mass[v] * dt_sub;
			const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 1.0f;
			m_force_x[v] += dx[v] * inv_d; m_force_y[v] += dy[v] * inv_d; m_force_z[v] += dz[v] * inv_d;
		}
	}
	return ErrorCode::Ok;
}

void SoftBodySim::solve_edge_range_cpu(uint32_t begin, uint32_t end, float inv_dt_sq, bool first_iter) noexcept {
	for (uint32_t i = begin; i < end; ++i) {
		const EdgeConstraint &e = m_edges_colored[i];
		const float w0 = m_inv_mass[e.v0], w1 = m_inv_mass[e.v1], ws = w0 + w1;
		if (ws <= 0.0f) { m_edge_lambda[i] = 0.0f; continue; }
		const math::SimdVec3 p0(m_pos_x[e.v0], m_pos_y[e.v0], m_pos_z[e.v0]);
		const math::SimdVec3 d = math::SimdVec3(m_pos_x[e.v1], m_pos_y[e.v1], m_pos_z[e.v1]) - p0;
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
		const math::SimdVec3 p1(m_pos_x[b.v0], m_pos_y[b.v0], m_pos_z[b.v0]);
		const math::SimdVec3 e = math::SimdVec3(m_pos_x[b.v1], m_pos_y[b.v1], m_pos_z[b.v1]) - p1;
		const float e_len = e.length();
		if (e_len <= 1e-7f) continue;
		const math::SimdVec3 p3r = math::SimdVec3(m_pos_x[b.v2], m_pos_y[b.v2], m_pos_z[b.v2]) - p1;
		const math::SimdVec3 p4r = math::SimdVec3(m_pos_x[b.v3], m_pos_y[b.v3], m_pos_z[b.v3]) - p1;
		const math::SimdVec3 c1 = math::SimdVec3::cross(e, p3r), c2 = math::SimdVec3::cross(p4r, e);
		const float l1 = c1.length(), l2 = c2.length();
		if (l1 <= 1e-8f || l2 <= 1e-8f) continue;
		const math::SimdVec3 n1 = c1 / l1, n2 = c2 / l2, eh = e / e_len;
		const float theta = std::atan2(math::SimdVec3::dot(math::SimdVec3::cross(n1, n2), eh), math::SimdVec3::dot(n1, n2));
		const float c = std::remainder(theta - b.rest_angle, kTwoPi);
		const math::SimdVec3 g3 = n1 * (-e_len / l1), g4 = n2 * (-e_len / l2);
		const float t3 = math::SimdVec3::dot(eh, p3r) / e_len, t4 = math::SimdVec3::dot(eh, p4r) / e_len;
		const math::SimdVec3 g2 = g3 * (-t3) + g4 * (-t4), g1 = -(g2 + g3 + g4);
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
		const math::SimdVec3 p0(m_pos_x[vc.v0], m_pos_y[vc.v0], m_pos_z[vc.v0]);
		const math::SimdVec3 e1 = math::SimdVec3(m_pos_x[vc.v1], m_pos_y[vc.v1], m_pos_z[vc.v1]) - p0;
		const math::SimdVec3 e2 = math::SimdVec3(m_pos_x[vc.v2], m_pos_y[vc.v2], m_pos_z[vc.v2]) - p0;
		const math::SimdVec3 e3 = math::SimdVec3(m_pos_x[vc.v3], m_pos_y[vc.v3], m_pos_z[vc.v3]) - p0;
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
	if (m_bend_colors_dirty) if (const auto br = build_bend_colors(); !br.ok()) return br;
	const bool wants_gpu = (metal != nullptr) && (vertex_count() >= m_config.gpu_vertex_threshold) &&
	                       m_volumes.empty() && m_pins.empty() && (m_config.pressure_pa == 0.0f);
	if (wants_gpu && ensure_gpu_ready(metal)) {
		if (const auto gr = step_gpu(params.dt, params.gravity, metal); gr.ok()) {
			m_last_used_gpu = true;
			m_gpu_dirty_cpu = true;
			return gr;
		}
	}
	sync_from_gpu();
	m_last_used_gpu = false; m_last_gpu_ms = 0.0;
	return step_cpu(params.dt, params.gravity, scheduler, bodies);
}

Result<void> SoftBodySim::step_cpu(
	float dt, math::SimdVec3 gravity, substrate::JobScheduler *scheduler, matter::BodyStore *bodies) noexcept {
	const uint32_t nv = vertex_count(), substeps = std::max(1u, m_config.substeps), iters = std::max(1u, m_config.iterations);
	const float dt_sub = dt / static_cast<float>(substeps), inv_dt = 1.0f / dt_sub, inv_dt_sq = inv_dt * inv_dt;
	const float damping = std::exp(-std::max(0.0f, m_config.linear_damping) * dt_sub);
	const bool has_faces = !m_tris.empty() && (m_config.pressure_pa != 0.0f || m_config.air_density > 0.0f);

	struct SharedPinBody {
		uint32_t slot = kInvalidIndex;
		math::SimdDVec3 pos_rel{}, pos_start{}, vel{}, vel_init{}, omega{}, omega_init{};
		math::DQuat q = math::DQuat::identity(), q_start = math::DQuat::identity();
		math::SimdVec3 inv_i = math::SimdVec3::zero();
		float inv_m = 0.0f;
		uint8_t dof = 0u;
		bool dynamic = false, changed = false;
	};
	struct PinLink { uint32_t shared_idx = kInvalidIndex; math::SimdDVec3 r_world{}, lambda{}; double lambda_s = 0.0; };
	core::AlignedBuffer<SharedPinBody, 16> s_bodies;
	core::AlignedBuffer<PinLink, 16> links;
	const double dt_d = static_cast<double>(dt), dt_sub_d = static_cast<double>(dt_sub), inv_dt_d = static_cast<double>(inv_dt);
	if (!m_pins.empty() && bodies != nullptr) {
		(void)prune_dead_pins(*bodies);
		if (links.try_resize(m_pins.size()) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
		for (uint32_t p = 0u; p < static_cast<uint32_t>(m_pins.size()); ++p) {
			const uint32_t slot = m_pins[p].body_slot;
			if (slot >= bodies->size()) continue;
			uint32_t sidx = kInvalidIndex;
			for (uint32_t k = 0u; k < static_cast<uint32_t>(s_bodies.size()); ++k) if (s_bodies[k].slot == slot) { sidx = k; break; }
			if (sidx == kInvalidIndex) {
				SharedPinBody sb{}; sb.slot = slot;
				sb.dynamic = static_cast<matter::MotionType>(bodies->motion_types()[slot]) == matter::MotionType::Dynamic;
				sb.vel = sb.vel_init = bodies->linear_velocities()[slot]; sb.omega = sb.omega_init = bodies->angular_velocities()[slot];
				sb.q = sb.dynamic ? bodies->rotations()[slot].integrate_angular_velocity(-sb.omega, dt_d) : bodies->rotations()[slot];
				const math::SimdDVec3 rel_pos = bodies->positions()[slot] - m_origin;
				sb.pos_rel = sb.dynamic ? (rel_pos - sb.vel * dt_d) : rel_pos;
				sb.inv_m = sb.dynamic ? bodies->inv_masses()[slot] : 0.0f;
				sb.inv_i = sb.dynamic ? bodies->inv_inertia_diags()[slot] : math::SimdVec3::zero();
				sb.dof = bodies->dof_masks()[slot];
				sidx = static_cast<uint32_t>(s_bodies.size());
				if (s_bodies.try_push_back(sb) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
			}
			links[p].shared_idx = sidx;
		}
	}

	const float32x4_t v_dt = vdupq_n_f32(dt_sub), v_idt = vdupq_n_f32(inv_dt), v_dmp = vdupq_n_f32(damping);
	const float32x4_t v_gx = vdupq_n_f32(gravity.x()), v_gy = vdupq_n_f32(gravity.y()), v_gz = vdupq_n_f32(gravity.z()), v_z = vdupq_n_f32(0.0f);
	const auto spheres = m_spheres.span();
	const bool has_col = m_config.has_floor || !spheres.empty();
	const float tang_keep = std::max(0.0f, 1.0f - m_config.floor_friction);

	for (uint32_t s = 0u; s < substeps; ++s) {
		if (has_faces) if (const ErrorCode fe = accumulate_face_forces_cpu(dt_sub); fe != ErrorCode::Ok) return fe;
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
		if (!m_bend_lambda.empty()) std::memset(m_bend_lambda.data(), 0, m_bend_lambda.size() * sizeof(float));
		if (!m_vol_lambda.empty()) std::memset(m_vol_lambda.data(), 0, m_vol_lambda.size() * sizeof(float));
		const double back_dt = (s + 1u == substeps) ? 0.0 : (1.0 - static_cast<double>(s + 1u) / static_cast<double>(substeps)) * dt_d;
		for (SharedPinBody &sb : s_bodies.span()) {
			sb.pos_start = sb.pos_rel; sb.q_start = sb.q;
			if (sb.dynamic) {
				sb.pos_rel += mask_lin_dof(sb.vel * dt_sub_d, sb.dof);
				sb.q = sb.q.integrate_angular_velocity(math::SimdDVec3((sb.dof & matter::kDofRx) ? sb.omega.x() : 0.0, (sb.dof & matter::kDofRy) ? sb.omega.y() : 0.0, (sb.dof & matter::kDofRz) ? sb.omega.z() : 0.0), dt_sub_d);
			} else {
				const math::DQuat q_end = bodies->rotations()[sb.slot];
				sb.q = (back_dt > 0.0) ? q_end.integrate_angular_velocity(-bodies->angular_velocities()[sb.slot], back_dt) : q_end;
				sb.pos_rel = (bodies->positions()[sb.slot] - m_origin) - bodies->linear_velocities()[sb.slot] * back_dt;
			}
		}
		for (PinLink &pl : links.span()) { pl.lambda = math::SimdDVec3::zero(); pl.lambda_s = 0.0; }

		for (uint32_t it = 0u; it < iters; ++it) {
			for (const ColorRange &cr : m_color_ranges.span())
				maybe_par(scheduler, cr.count, [&](uint32_t b, uint32_t e) noexcept { solve_edge_range_cpu(cr.offset + b, cr.offset + e, inv_dt_sq, it == 0u); });
			if (!m_bends.empty()) solve_bends_cpu(inv_dt_sq);
			if (!m_volumes.empty()) solve_volumes_cpu(inv_dt_sq);
			for (uint32_t p = 0u; p < static_cast<uint32_t>(links.size()); ++p) {
				PinLink &pl = links[p];
				if (pl.shared_idx == kInvalidIndex) continue;
				SharedPinBody &sb = s_bodies[pl.shared_idx];
				const PinConstraint &pin = m_pins[p];
				const float wv = m_inv_mass[pin.vertex];
				if (sb.dynamic && wv <= 0.0f) continue;
				pl.r_world = sb.q.rotate(math::SimdDVec3::from_vec3f(pin.local_anchor));
				const math::SimdDVec3 pv(m_pos_x[pin.vertex], m_pos_y[pin.vertex], m_pos_z[pin.vertex]);
				const math::SimdDVec3 c_vec = pv - (sb.pos_rel + pl.r_world);
				const double d = c_vec.length();
				const bool is_tether = (pin.rest_length > 0.0f);
				if (!is_tether && d <= 1e-12) continue;
				const double c_err = d - static_cast<double>(pin.rest_length);
				if (is_tether && pin.tension_only && c_err <= 0.0 && pl.lambda_s >= 0.0) continue;
				const math::SimdDVec3 n = (d > 1e-12) ? (c_vec / d) : math::SimdDVec3::unit_y(), rxn = math::SimdDVec3::cross(pl.r_world, n);
				const double wb_lin = sb.dynamic ? static_cast<double>(sb.inv_m) * mask_lin_dof(n, sb.dof).length_sq() : 0.0;
				const double wb_ang = sb.dynamic ? math::SimdDVec3::dot(rxn, apply_body_inv_inertia(sb.q, sb.inv_i, rxn, sb.dof)) : 0.0;
				const double alpha = static_cast<double>(pin.compliance) * static_cast<double>(inv_dt_sq), denom = static_cast<double>(wv) + wb_lin + wb_ang + alpha;
				if (denom <= 1e-16) continue;
				math::SimdDVec3 jd = math::SimdDVec3::zero();
				if (is_tether) {
					double dl = -(c_err + alpha * pl.lambda_s) / denom, ln = pl.lambda_s + dl;
					if (pin.tension_only && ln > 0.0) { ln = 0.0; dl = ln - pl.lambda_s; }
					pl.lambda_s = ln; if (dl == 0.0) continue; jd = n * dl;
				} else { jd = n * (-(d + alpha * math::SimdDVec3::dot(pl.lambda, n)) / denom); pl.lambda += jd; }
				if (wv > 0.0f) { const math::SimdDVec3 dpv = jd * static_cast<double>(wv); m_pos_x[pin.vertex] += static_cast<float>(dpv.x()); m_pos_y[pin.vertex] += static_cast<float>(dpv.y()); m_pos_z[pin.vertex] += static_cast<float>(dpv.z()); }
				if (sb.dynamic) { sb.pos_rel -= mask_lin_dof(jd, sb.dof) * static_cast<double>(sb.inv_m); sb.q = sb.q.integrate_angular_velocity(-apply_body_inv_inertia(sb.q, sb.inv_i, math::SimdDVec3::cross(pl.r_world, jd), sb.dof), 1.0); sb.changed = true; }
			}
		}

		for (SharedPinBody &sb : s_bodies.span()) {
			if (!sb.dynamic) continue;
			sb.vel = (sb.pos_rel - sb.pos_start) * inv_dt_d;
			math::DQuat dq = sb.q * sb.q_start.conjugate();
			if (dq.w() < 0.0) dq = math::DQuat(vnegq_f64(dq.lo), vnegq_f64(dq.hi));
			const double sh_sq = dq.imaginary().length_sq();
			const math::SimdDVec3 theta = (sh_sq > 1e-24) ? (dq.imaginary() * ((2.0 * std::atan2(std::sqrt(sh_sq), dq.w())) / std::sqrt(sh_sq))) : (dq.imaginary() * 2.0);
			sb.omega = theta * inv_dt_d;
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
					m_vel_x[i] = (m_pos_x[i] - m_prev_x[i]) * inv_dt; m_vel_y[i] = (m_pos_y[i] - m_prev_y[i]) * inv_dt; m_vel_z[i] = (m_pos_z[i] - m_prev_z[i]) * inv_dt;
				}
				return;
			}
			for (uint32_t i = begin; i < end; ++i) {
				if (m_inv_mass[i] <= 0.0f) { m_vel_x[i] = m_vel_y[i] = m_vel_z[i] = 0.0f; continue; }
				math::SimdVec3 p(m_pos_x[i], m_pos_y[i], m_pos_z[i]), prev(m_prev_x[i], m_prev_y[i], m_prev_z[i]), n = math::SimdVec3::unit_y();
				const math::SimdVec3 v_pre = (p - prev) * inv_dt;
				bool hit = resolve_spheres_cpu(p, spheres, n);
				if (m_config.has_floor && p.y() < m_config.floor_y) { p = math::SimdVec3(p.x(), m_config.floor_y, p.z()); n = math::SimdVec3::unit_y(); hit = true; }
				math::SimdVec3 v = (p - prev) * inv_dt;
				if (hit) { const float vn_pre = math::SimdVec3::dot(v_pre, n), vn = math::SimdVec3::dot(v, n); v = (v - n * vn) * tang_keep + n * ((vn_pre < 0.0f) ? std::max(vn, -m_config.floor_restitution * vn_pre) : vn); }
				m_pos_x[i] = p.x(); m_pos_y[i] = p.y(); m_pos_z[i] = p.z(); m_vel_x[i] = v.x(); m_vel_y[i] = v.y(); m_vel_z[i] = v.z();
			}
		});
	}
	for (const SharedPinBody &sb : s_bodies.span()) {
		if (!sb.dynamic || !sb.changed || bodies == nullptr) continue;
		const BodyHandle bh = bodies->handle_at_slot(sb.slot);
		// Commit both solved pose and velocity so multi-canopy & soft-rigid stages see exact pin alignment.
		if ((sb.dof & matter::kDofTranslationMask) != 0u) {
			const matter::SpacePos old_p = bodies->positions()[sb.slot];
			const math::SimdDVec3 dp = mask_lin_dof((m_origin.translated(sb.pos_rel)) - old_p, sb.dof);
			bodies->positions()[sb.slot] = old_p.translated(dp);
		}
		if ((sb.dof & matter::kDofRotationMask) != 0u) {
			bodies->rotations()[sb.slot] = sb.q.normalized();
		}
		if (sb.inv_m > 0.0f) {
			auto &lv = bodies->linear_velocities()[sb.slot];
			lv = math::SimdDVec3((sb.dof & matter::kDofTx) ? sb.vel.x() : lv.x(), (sb.dof & matter::kDofTy) ? sb.vel.y() : lv.y(), (sb.dof & matter::kDofTz) ? sb.vel.z() : lv.z());
			(void)bodies->activate(bh);
		}
		if ((sb.omega - sb.omega_init).length_sq() > 0.0) {
			auto &av = bodies->angular_velocities()[sb.slot];
			av = math::SimdDVec3((sb.dof & matter::kDofRx) ? sb.omega.x() : av.x(), (sb.dof & matter::kDofRy) ? sb.omega.y() : av.y(), (sb.dof & matter::kDofRz) ? sb.omega.z() : av.z());
			(void)bodies->activate(bh);
		}
	}
	m_gpu.dirty_verts = true;
	return Result<void>::success();
}

} // namespace boil::soft

// Boil Physics Engine — Layer 5 Soft Body Custom Mesh, Dihedral Bends & Pin Reactions
// SPDX-License-Identifier: MIT

#include "L5_domains/soft/soft_body.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace boil::soft {
namespace {

struct TriHalfEdge {
	uint32_t u = 0u;
	uint32_t v = 0u;
	uint32_t opp = 0u;
};

[[nodiscard]] inline TriHalfEdge make_half_edge(uint32_t a, uint32_t b, uint32_t opp) noexcept {
	return TriHalfEdge{std::min(a, b), std::max(a, b), opp};
}

} // namespace

Result<void> SoftBodySim::build_custom_mesh_ex(
	const matter::SpacePos &origin,
	std::span<const math::SimdVec3> local_verts,
	std::span<const float> inv_masses,
	std::span<const uint32_t> edge_indices,
	std::span<const float> edge_compliances,
	std::span<const uint8_t> edge_tension_only,
	std::span<const uint32_t> tri_indices,
	float bend_compliance,
	bool default_tension_only,
	const SoftBodyConfig &cfg) noexcept {
	if (!origin.is_finite() || local_verts.size() < 2u ||
	    local_verts.size() > static_cast<std::size_t>(std::numeric_limits<uint32_t>::max()) ||
	    inv_masses.size() != local_verts.size() ||
	    (edge_indices.size() % 2u) != 0u || (tri_indices.size() % 3u) != 0u ||
	    !std::isfinite(bend_compliance)) {
		return ErrorCode::InvalidArgument;
	}
	const std::size_t edge_count_sz = edge_indices.size() / 2u;
	const std::size_t tri_count_sz = tri_indices.size() / 3u;
	if (!edge_compliances.empty() && edge_compliances.size() != edge_count_sz) {
		return ErrorCode::InvalidArgument;
	}
	if (!edge_tension_only.empty() && edge_tension_only.size() != edge_count_sz) {
		return ErrorCode::InvalidArgument;
	}
	const uint32_t nv = static_cast<uint32_t>(local_verts.size());
	for (uint32_t i = 0u; i < nv; ++i) {
		if (!local_verts[i].is_finite() || !std::isfinite(inv_masses[i]) || inv_masses[i] < 0.0f) {
			return ErrorCode::InvalidArgument;
		}
	}
	for (std::size_t e = 0u; e < edge_count_sz; ++e) {
		const uint32_t u = edge_indices[e * 2u], v = edge_indices[e * 2u + 1u];
		if (u >= nv || v >= nv || u == v) {
			return ErrorCode::InvalidArgument;
		}
		if (!edge_compliances.empty() && (!std::isfinite(edge_compliances[e]) || edge_compliances[e] < 0.0f)) {
			return ErrorCode::InvalidArgument;
		}
	}
	for (uint32_t idx : tri_indices) {
		if (idx >= nv) {
			return ErrorCode::InvalidArgument;
		}
	}

	clear();
	set_origin(origin);
	set_origin_velocity(math::SimdDVec3::zero());
	set_config(cfg);
	if (const auto rc = reserve_vertices(nv); !rc.ok()) {
		return rc;
	}
	if (edge_count_sz > 0u && m_edges_raw.try_reserve(edge_count_sz) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}
	if (tri_count_sz > 0u && m_tris.try_reserve(tri_count_sz) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}
	for (uint32_t i = 0u; i < nv; ++i) {
		const auto vr = add_vertex(local_verts[i], 0.0f);
		if (!vr.ok()) {
			return vr.error();
		}
		m_inv_mass[vr.value()] = inv_masses[i];
	}
	for (std::size_t e = 0u; e < edge_count_sz; ++e) {
		const uint32_t u = edge_indices[e * 2u], v = edge_indices[e * 2u + 1u];
		const float rest_len = (local_verts[v] - local_verts[u]).length();
		const float compliance = edge_compliances.empty() ? 0.0f : edge_compliances[e];
		const bool t_only = edge_tension_only.empty() ? default_tension_only : (edge_tension_only[e] != 0u);
		if (const auto er = add_edge(EdgeConstraint{u, v, rest_len, compliance, t_only}); !er.ok()) {
			return er;
		}
	}
	for (std::size_t t = 0u; t < tri_count_sz; ++t) {
		if (const auto tr = add_triangle(tri_indices[t * 3u], tri_indices[t * 3u + 1u], tri_indices[t * 3u + 2u]); !tr.ok()) {
			return tr;
		}
	}

	if (bend_compliance >= 0.0f && tri_count_sz >= 2u) {
		core::AlignedBuffer<TriHalfEdge, 16> half_edges;
		if (half_edges.try_reserve(tri_count_sz * 3u) != ErrorCode::Ok) {
			return ErrorCode::OutOfMemory;
		}
		for (std::size_t t = 0u; t < tri_count_sz; ++t) {
			const uint32_t a = tri_indices[t * 3u];
			const uint32_t b = tri_indices[t * 3u + 1u];
			const uint32_t c = tri_indices[t * 3u + 2u];
			if (a == b || b == c || c == a) {
				continue;
			}
			(void)half_edges.try_push_back(make_half_edge(a, b, c));
			(void)half_edges.try_push_back(make_half_edge(b, c, a));
			(void)half_edges.try_push_back(make_half_edge(c, a, b));
		}
		std::sort(half_edges.begin(), half_edges.end(), [](const TriHalfEdge &lhs, const TriHalfEdge &rhs) noexcept {
			if (lhs.u != rhs.u) return lhs.u < rhs.u;
			if (lhs.v != rhs.v) return lhs.v < rhs.v;
			return lhs.opp < rhs.opp;
		});
		std::size_t i = 0u;
		while (i < half_edges.size()) {
			std::size_t j = i + 1u;
			while (j < half_edges.size() && half_edges[j].u == half_edges[i].u && half_edges[j].v == half_edges[i].v) {
				++j;
			}
			if ((j - i) == 2u && half_edges[i].opp != half_edges[i + 1u].opp) {
				if (const auto br = add_bend_auto_angle(
						half_edges[i].u, half_edges[i].v, half_edges[i].opp, half_edges[i + 1u].opp, bend_compliance); !br.ok()) {
					return br;
				}
			}
			i = j;
		}
	}

	if (const auto er = build_edge_colors(); !er.ok()) {
		return er;
	}
	return build_bend_colors();
}

Result<void> SoftBodySim::build_custom_mesh(
	const matter::SpacePos &origin,
	std::span<const math::SimdVec3> local_verts,
	std::span<const float> inv_masses,
	std::span<const uint32_t> edge_indices,
	std::span<const float> edge_compliances,
	std::span<const uint32_t> tri_indices,
	const SoftBodyConfig &cfg) noexcept {
	return build_custom_mesh_ex(
		origin, local_verts, inv_masses, edge_indices, edge_compliances, {}, tri_indices, 1.0e-4f, false, cfg);
}

Result<void> SoftBodySim::set_edge_rest_lengths(
	std::span<const uint32_t> edge_indices,
	std::span<const float> rest_lengths) noexcept {
	const std::size_t ne = m_edges_raw.size();
	const bool update_all = edge_indices.empty();
	if (update_all) {
		if (rest_lengths.size() != ne) {
			return ErrorCode::InvalidArgument;
		}
		for (std::size_t i = 0u; i < ne; ++i) {
			if (!std::isfinite(rest_lengths[i]) || rest_lengths[i] < 0.0f) {
				return ErrorCode::InvalidArgument;
			}
		}
	} else {
		if (edge_indices.size() != rest_lengths.size()) {
			return ErrorCode::InvalidArgument;
		}
		for (std::size_t k = 0u; k < edge_indices.size(); ++k) {
			if (edge_indices[k] >= ne || !std::isfinite(rest_lengths[k]) || rest_lengths[k] < 0.0f) {
				return ErrorCode::InvalidArgument;
			}
		}
	}

	const bool has_map = !m_colors_dirty && m_edge_raw_to_colored.size() == ne && m_edges_colored.size() == ne;
	bool changed = false;
	const std::size_t count = update_all ? ne : edge_indices.size();
	for (std::size_t k = 0u; k < count; ++k) {
		const std::size_t idx = update_all ? k : static_cast<std::size_t>(edge_indices[k]);
		const float len = rest_lengths[k];
		if (m_edges_raw[idx].rest_len != len) {
			m_edges_raw[idx].rest_len = len;
			if (has_map) {
				const uint32_t cidx = m_edge_raw_to_colored[idx];
				if (cidx < m_edges_colored.size()) {
					m_edges_colored[cidx].rest_len = len;
				}
			}
			changed = true;
		}
	}
	if (changed) {
		m_sleeping = false;
	}
	m_gpu.dirty_edges = true;
	return Result<void>::success();
}

void SoftBodySim::begin_step_pin_reactions() noexcept {
	m_pin_reactions.clear();
	if (!m_pins.empty()) {
		(void)m_pin_reactions.try_resize(m_pins.size(), PinReactionAccum{});
	}
	m_pin_reaction_dt = 0.0;
	m_pin_step_begun = true;
}

void SoftBodySim::prepare_pin_reaction_accum(uint32_t pin_count, double dt_d) noexcept {
	if (!m_pin_step_begun) {
		m_pin_reactions.clear();
		m_pin_reaction_dt = 0.0;
	}
	if (m_pin_reactions.size() != static_cast<std::size_t>(pin_count)) {
		m_pin_reactions.clear();
		if (pin_count > 0u) {
			(void)m_pin_reactions.try_resize(pin_count, PinReactionAccum{});
		}
	}
	if (dt_d > 0.0) {
		m_pin_reaction_dt += dt_d;
	}
}

void SoftBodySim::record_substep_pin_impulses(
	std::span<const math::SimdDVec3> sub_j,
	std::span<const math::SimdDVec3> sub_t,
	double inv_dt_sub) noexcept {
	const std::size_t n = std::min(m_pin_reactions.size(), std::min(sub_j.size(), sub_t.size()));
	for (std::size_t p = 0u; p < n; ++p) {
		const double jsq = sub_j[p].length_sq();
		if (jsq > 0.0) {
			m_pin_reactions[p].impulse_ns += sub_j[p];
			m_pin_reactions[p].ang_impulse_nms += sub_t[p];
			m_pin_reactions[p].peak_force_n = std::max(m_pin_reactions[p].peak_force_n, std::sqrt(jsq) * inv_dt_sub);
			m_pin_reactions[p].taut = true;
		}
	}
}

SoftPinReaction SoftBodySim::pin_reaction(BodyHandle body_filter) const noexcept {
	SoftPinReaction out{};
	const std::size_t np = m_pins.size();
	const std::size_t nr = m_pin_reactions.size();
	const bool filter = body_filter.is_valid();
	for (std::size_t p = 0u; p < np; ++p) {
		if (filter && m_pins[p].body_handle != body_filter) {
			continue;
		}
		++out.active_pin_count;
		if (p < nr) {
			const PinReactionAccum &acc = m_pin_reactions[p];
			out.impulse_ns += acc.impulse_ns;
			out.angular_impulse_nms += acc.ang_impulse_nms;
			out.max_pin_force_n = std::max(out.max_pin_force_n, static_cast<float>(acc.peak_force_n));
			if (acc.taut) {
				++out.taut_pin_count;
			}
		}
	}
	if (m_pin_reaction_dt > 0.0) {
		const double inv_dt = 1.0 / m_pin_reaction_dt;
		out.force_n = out.impulse_ns * inv_dt;
		out.torque_nm = out.angular_impulse_nms * inv_dt;
	}
	return out;
}

Result<void> SoftBodySim::restore_edge_params(
	std::span<const float> rest_lens,
	std::span<const float> compliances,
	std::span<const uint8_t> tension_only) noexcept {
	const std::size_t ne = m_edges_raw.size();
	if (rest_lens.size() != ne || compliances.size() != ne || tension_only.size() != ne) {
		return ErrorCode::InvalidArgument;
	}
	for (std::size_t i = 0u; i < ne; ++i) {
		if (!std::isfinite(rest_lens[i]) || rest_lens[i] < 0.0f ||
		    !std::isfinite(compliances[i]) || compliances[i] < 0.0f) {
			return ErrorCode::InvalidArgument;
		}
	}
	const bool has_map = !m_colors_dirty && m_edge_raw_to_colored.size() == ne && m_edges_colored.size() == ne;
	for (std::size_t i = 0u; i < ne; ++i) {
		const bool t_only = (tension_only[i] != 0u);
		m_edges_raw[i].rest_len = rest_lens[i];
		m_edges_raw[i].compliance = compliances[i];
		m_edges_raw[i].tension_only = t_only;
		if (has_map) {
			const uint32_t cidx = m_edge_raw_to_colored[i];
			if (cidx < m_edges_colored.size()) {
				m_edges_colored[cidx].rest_len = rest_lens[i];
				m_edges_colored[cidx].compliance = compliances[i];
				m_edges_colored[cidx].tension_only = t_only;
			}
		}
	}
	m_gpu.dirty_edges = true;
	return Result<void>::success();
}

void SoftBodySim::restore_origin_compensating_local_colliders(const matter::SpacePos &new_origin) noexcept {
	if (!new_origin.is_finite()) {
		return;
	}
	const math::SimdDVec3 delta = m_origin - new_origin;
	if (m_config.has_floor) {
		m_config.floor_y += static_cast<float>(delta.y());
	}
	if (m_config.has_water_surface) {
		m_config.water_surface_y_local += static_cast<float>(delta.y());
	}
	if (!m_spheres.empty()) {
		const math::SimdVec3 shift = delta.to_vec3f();
		for (SphereCollider &s : m_spheres.span()) {
			s.center += shift;
		}
	}
	m_origin = new_origin;
	m_gpu.dirty_spheres = true;
}

Result<void> SoftBodySim::restore_sphere_colliders(std::span<const SphereCollider> spheres) noexcept {
	for (const SphereCollider &s : spheres) {
		if (!s.center.is_finite() || !std::isfinite(s.radius) || s.radius < 0.0f) {
			return ErrorCode::InvalidArgument;
		}
	}
	core::AlignedBuffer<SphereCollider, 16> tmp;
	if (!spheres.empty()) {
		if (tmp.try_reserve(spheres.size()) != ErrorCode::Ok) {
			return ErrorCode::OutOfMemory;
		}
		for (const SphereCollider &s : spheres) {
			(void)tmp.try_push_back(s);
		}
	}
	m_spheres = std::move(tmp);
	m_gpu.dirty_spheres = true;
	return Result<void>::success();
}

Result<void> SoftBodySim::restore_bend_compliances(std::span<const float> compliances) noexcept {
	const std::size_t nb = m_bends.size();
	if (compliances.size() != nb) {
		return ErrorCode::InvalidArgument;
	}
	for (const float c : compliances) {
		if (!std::isfinite(c) || c < 0.0f) {
			return ErrorCode::InvalidArgument;
		}
	}
	const bool has_map = !m_bend_colors_dirty &&
	                     m_bend_raw_to_colored.size() == nb &&
	                     m_bends_colored.size() == nb;
	for (std::size_t i = 0u; i < nb; ++i) {
		const float c = compliances[i];
		m_bends[i].compliance = c;
		if (has_map) {
			const uint32_t cidx = m_bend_raw_to_colored[i];
			if (cidx < m_bends_colored.size()) {
				m_bends_colored[cidx].compliance = c;
			}
		}
	}
	m_gpu.dirty_bends = true;
	return Result<void>::success();
}

Result<void> SoftBodySim::restore_edge_break_strains(std::span<const float> strains, bool has_breakable) noexcept {
	const std::size_t ne = m_edges_raw.size();
	if (strains.size() != ne) {
		return ErrorCode::InvalidArgument;
	}
	for (const float s : strains) {
		if (!std::isfinite(s) || s < 0.0f) {
			return ErrorCode::InvalidArgument;
		}
	}
	const bool has_map = !m_colors_dirty && m_edge_raw_to_colored.size() == ne && m_edges_colored.size() == ne;
	for (std::size_t i = 0u; i < ne; ++i) {
		const float s = strains[i];
		m_edges_raw[i].break_strain = s;
		if (has_map) {
			const uint32_t cidx = m_edge_raw_to_colored[i];
			if (cidx < m_edges_colored.size()) {
				m_edges_colored[cidx].break_strain = s;
			}
		}
	}
	m_has_breakable_edges = has_breakable && !m_edges_raw.empty();
	m_gpu.dirty_edges = true;
	return Result<void>::success();
}

Result<void> SoftBodySim::transform_rigid(
	const matter::SpacePos &old_pivot, const matter::SpacePos &new_pivot,
	const math::DQuat &turn_quat, math::SimdDVec3 old_vel,
	math::SimdDVec3 new_vel, math::SimdDVec3 spin_delta) noexcept {
	if (!old_pivot.is_finite() || !new_pivot.is_finite() || !turn_quat.is_finite() ||
	    turn_quat.length_sq() <= 1.0e-12 || !old_vel.is_finite() || !new_vel.is_finite() ||
	    !spin_delta.is_finite()) {
		return ErrorCode::InvalidArgument;
	}
	sync_from_gpu();
	const math::DQuat q = turn_quat.normalized();
	const matter::SpacePos old_origin = m_origin;
	const math::SimdDVec3 rel_orig_new = q.rotate(old_origin - old_pivot);
	const matter::SpacePos new_origin = new_pivot.translated(rel_orig_new);
	if (!new_origin.is_finite()) {
		return ErrorCode::InvalidArgument;
	}
	const double delta_y = (old_origin - new_origin).y();
	if (m_config.has_floor) {
		m_config.floor_y += static_cast<float>(delta_y);
	}
	if (m_config.has_water_surface) {
		m_config.water_surface_y_local += static_cast<float>(delta_y);
	}
	for (SphereCollider &s : m_spheres.span()) {
		s.center = q.rotate(math::SimdDVec3::from_vec3f(s.center)).to_vec3f();
	}
	m_origin = new_origin;
	const uint32_t nv = vertex_count();
	const bool has_prev = (m_prev_x.size() == nv && m_prev_y.size() == nv && m_prev_z.size() == nv);
	const bool has_start = (m_step_start_x.size() == nv && m_step_start_y.size() == nv && m_step_start_z.size() == nv);
	for (uint32_t i = 0u; i < nv; ++i) {
		const math::SimdVec3 p_rot = q.rotate(math::SimdDVec3(m_pos_x[i], m_pos_y[i], m_pos_z[i])).to_vec3f();
		m_pos_x[i] = p_rot.x(); m_pos_y[i] = p_rot.y(); m_pos_z[i] = p_rot.z();
		if (has_prev) {
			const math::SimdVec3 pr = q.rotate(math::SimdDVec3(m_prev_x[i], m_prev_y[i], m_prev_z[i])).to_vec3f();
			m_prev_x[i] = pr.x(); m_prev_y[i] = pr.y(); m_prev_z[i] = pr.z();
		}
		if (has_start) {
			const math::SimdVec3 ps = q.rotate(math::SimdDVec3(m_step_start_x[i], m_step_start_y[i], m_step_start_z[i])).to_vec3f();
			m_step_start_x[i] = ps.x(); m_step_start_y[i] = ps.y(); m_step_start_z[i] = ps.z();
		}
		const math::SimdDVec3 p_new(m_pos_x[i], m_pos_y[i], m_pos_z[i]);
		const math::SimdDVec3 r_from_new_pivot = rel_orig_new + p_new;
		const math::SimdDVec3 v_old(m_vel_x[i], m_vel_y[i], m_vel_z[i]);
		const math::SimdDVec3 v_new = (m_inv_mass[i] > 0.0f)
			? (new_vel + q.rotate(v_old - old_vel) + math::SimdDVec3::cross(spin_delta, r_from_new_pivot))
			: math::SimdDVec3::zero();
		m_vel_x[i] = static_cast<float>(v_new.x());
		m_vel_y[i] = static_cast<float>(v_new.y());
		m_vel_z[i] = static_cast<float>(v_new.z());
	}
	m_sleeping = false;
	m_gpu.dirty_verts = true;
	m_gpu.dirty_spheres = true;
	return Result<void>::success();
}

Result<void> SoftBodySim::set_vertices_state(
	const matter::SpacePos &new_origin, std::span<const math::SimdVec3> local_pos) noexcept {
	const uint32_t nv = vertex_count();
	if (!new_origin.is_finite() || local_pos.size() != static_cast<std::size_t>(nv)) {
		return ErrorCode::InvalidArgument;
	}
	for (uint32_t i = 0u; i < nv; ++i) {
		if (!local_pos[i].is_finite()) {
			return ErrorCode::InvalidArgument;
		}
	}
	sync_from_gpu();
	restore_origin_compensating_local_colliders(new_origin);
	const bool has_prev = (m_prev_x.size() == nv && m_prev_y.size() == nv && m_prev_z.size() == nv);
	const bool has_start = (m_step_start_x.size() == nv && m_step_start_y.size() == nv && m_step_start_z.size() == nv);
	for (uint32_t i = 0u; i < nv; ++i) {
		const float x = local_pos[i].x(), y = local_pos[i].y(), z = local_pos[i].z();
		m_pos_x[i] = x; m_pos_y[i] = y; m_pos_z[i] = z;
		if (has_prev) { m_prev_x[i] = x; m_prev_y[i] = y; m_prev_z[i] = z; }
		if (has_start) { m_step_start_x[i] = x; m_step_start_y[i] = y; m_step_start_z[i] = z; }
	}
	m_sleeping = false;
	m_gpu.dirty_verts = true;
	m_gpu.dirty_spheres = true;
	return Result<void>::success();
}

} // namespace boil::soft

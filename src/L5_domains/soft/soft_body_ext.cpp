// Boil Physics Engine — Layer 5 Soft Body Extensions (Sleep, Ignore List, Tethers, 1D Cables)
// SPDX-License-Identifier: MIT

#include "L5_domains/soft/soft_body.hpp"

#include <cmath>
#include <cstdint>

namespace boil::soft {

Result<void> SoftBodySim::add_ignored_body(BodyHandle body) noexcept {
	if (!body.is_valid()) {
		return ErrorCode::InvalidArgument;
	}
	if (is_ignored_body(body)) {
		return Result<void>::success();
	}
	if (m_ignored_bodies.try_push_back(body) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}
	return Result<void>::success();
}

void SoftBodySim::clear_ignored_bodies() noexcept {
	m_ignored_bodies.clear();
}

bool SoftBodySim::is_ignored_body(BodyHandle body) const noexcept {
	if (!body.is_valid()) {
		return false;
	}
	for (const BodyHandle h : m_ignored_bodies.span()) {
		if (h == body) {
			return true;
		}
	}
	return false;
}

uint32_t SoftBodySim::detach_pins_for_body(BodyHandle body) noexcept {
	if (!body.is_valid()) {
		return 0u;
	}
	uint32_t removed = 0u;
	uint32_t i = 0u;
	while (i < static_cast<uint32_t>(m_pins.size())) {
		if (m_pins[i].body_handle == body) {
			const uint32_t last = static_cast<uint32_t>(m_pins.size()) - 1u;
			if (i != last) {
				m_pins[i] = m_pins[last];
			}
			m_pins.pop_back();
			++removed;
		} else {
			++i;
		}
	}
	if (removed > 0u) {
		m_sleeping = false;
	}
	return removed;
}

Result<void> SoftBodySim::set_tether_rest_length(uint32_t pin_idx, float new_rest_len) noexcept {
	if (pin_idx >= static_cast<uint32_t>(m_pins.size())) {
		return ErrorCode::InvalidArgument;
	}
	if (!std::isfinite(new_rest_len) || new_rest_len < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	if (m_pins[pin_idx].rest_length != new_rest_len) {
		m_pins[pin_idx].rest_length = new_rest_len;
		m_sleeping = false;
	}
	return Result<void>::success();
}

Result<void> SoftBodySim::build_cable_1d(
	uint32_t num_verts,
	math::SimdVec3 start_local,
	math::SimdVec3 end_local,
	float total_mass,
	float stretch_compliance,
	float bend_compliance,
	bool tension_only) noexcept {
	if (num_verts < 2u ||
	    !start_local.is_finite() || !end_local.is_finite() ||
	    !std::isfinite(total_mass) || total_mass <= 0.0f ||
	    !std::isfinite(stretch_compliance) || stretch_compliance < 0.0f ||
	    !std::isfinite(bend_compliance) || bend_compliance < 0.0f) {
		return ErrorCode::InvalidArgument;
	}

	clear();
	m_sleeping = false;

	if (const auto rc = reserve_vertices(num_verts); !rc.ok()) {
		return rc;
	}

	const float inv_segs = 1.0f / static_cast<float>(num_verts - 1u);
	const float vert_mass = total_mass / static_cast<float>(num_verts);
	const math::SimdVec3 span = end_local - start_local;
	const float seg_len = span.length() * inv_segs;

	for (uint32_t i = 0u; i < num_verts; ++i) {
		const float t = static_cast<float>(i) * inv_segs;
		const math::SimdVec3 p = start_local + span * t;
		if (const auto vr = add_vertex(p, vert_mass); !vr.ok()) {
			return vr.error();
		}
	}

	// Structural stretch edges (tension-only by default for slack EVA tethers/lanyards/cables).
	for (uint32_t i = 0u; i + 1u < num_verts; ++i) {
		const EdgeConstraint e{i, i + 1u, seg_len, stretch_compliance, tension_only};
		if (const auto er = add_edge(e); !er.ok()) {
			return er;
		}
	}

	// Distance-based (i, i+2) bend-stiffening edges resisting kinking/folding (always bilateral).
	const float bend_rest_len = 2.0f * seg_len;
	for (uint32_t i = 0u; i + 2u < num_verts; ++i) {
		const EdgeConstraint b{i, i + 2u, bend_rest_len, bend_compliance, false};
		if (const auto br = add_edge(b); !br.ok()) {
			return br;
		}
	}

	return build_edge_colors();
}

} // namespace boil::soft

// Boil Physics Engine — Layer 5 Soft Body Extensions (Sleep, Ignore List, Tethers, 1D Cables)
// SPDX-License-Identifier: MIT

#include "L5_domains/soft/soft_body.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>

namespace boil::soft {
namespace {

inline constexpr float kWaterSurfaceLayerM = 0.15f;

[[nodiscard]] inline uint64_t pack_edge_key(uint32_t a, uint32_t b) noexcept {
	const uint32_t lo = std::min(a, b);
	const uint32_t hi = std::max(a, b);
	return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
}

} // namespace

void SoftBodySim::set_edge_tear_strain(float strain) noexcept {
	if (!std::isfinite(strain) || strain < 0.0f) {
		return;
	}
	for (EdgeConstraint &e : m_edges_raw.span()) {
		e.break_strain = strain;
	}
	for (EdgeConstraint &e : m_edges_colored.span()) {
		e.break_strain = strain;
	}
	m_has_breakable_edges = (strain > 0.0f) && !m_edges_raw.empty();
	m_gpu.dirty_edges = true;
}

uint32_t SoftBodySim::export_torn_mask(std::span<uint8_t> out_bits) const noexcept {
	const auto es = edges();
	const uint32_t ne = static_cast<uint32_t>(es.size());
	const uint32_t nbytes = (ne + 7u) / 8u;
	if (out_bits.empty() || out_bits.size() < nbytes) {
		return nbytes;
	}
	std::memset(out_bits.data(), 0, nbytes);
	for (uint32_t i = 0u; i < ne; ++i) {
		if (es[i].torn) {
			out_bits[i >> 3u] |= static_cast<uint8_t>(1u << (i & 7u));
		}
	}
	return nbytes;
}

bool SoftBodySim::import_torn_mask(std::span<const uint8_t> in_bits, uint32_t edge_cnt) noexcept {
	const uint32_t ne = static_cast<uint32_t>(m_edges_raw.size());
	const uint32_t nbytes = (ne + 7u) / 8u;
	if (edge_cnt != ne || in_bits.size() != nbytes) {
		return false;
	}
	m_torn_edges = 0u;
	m_torn_edge_keys.clear();
	m_bend_disabled.clear();
	m_bend_torn_dirty = false;
	for (EdgeConstraint &e : m_edges_raw.span()) {
		e.torn = false;
	}
	const bool has_colored = (!m_colors_dirty && m_edges_colored.size() == m_edges_raw.size());
	if (has_colored) {
		for (EdgeConstraint &e : m_edges_colored.span()) {
			e.torn = false;
		}
		for (uint32_t i = 0u; i < ne; ++i) {
			if ((in_bits[i >> 3u] & static_cast<uint8_t>(1u << (i & 7u))) == 0u) {
				continue;
			}
			m_edges_colored[i].torn = true;
			++m_torn_edges;
			if (i < m_edge_lambda.size()) {
				m_edge_lambda[i] = 0.0f;
			}
			(void)m_torn_edge_keys.try_push_back(pack_edge_key(m_edges_colored[i].v0, m_edges_colored[i].v1));
		}
		if (m_torn_edges > 0u) {
			std::sort(m_torn_edge_keys.begin(), m_torn_edge_keys.end());
			for (EdgeConstraint &raw_e : m_edges_raw.span()) {
				if (std::binary_search(m_torn_edge_keys.begin(), m_torn_edge_keys.end(), pack_edge_key(raw_e.v0, raw_e.v1))) {
					raw_e.torn = true;
				}
			}
			m_bend_torn_dirty = true;
		}
	} else {
		for (uint32_t i = 0u; i < ne; ++i) {
			if ((in_bits[i >> 3u] & static_cast<uint8_t>(1u << (i & 7u))) == 0u) {
				continue;
			}
			m_edges_raw[i].torn = true;
			++m_torn_edges;
			(void)m_torn_edge_keys.try_push_back(pack_edge_key(m_edges_raw[i].v0, m_edges_raw[i].v1));
		}
		if (m_torn_edges > 0u) {
			m_bend_torn_dirty = true;
		}
	}
	m_gpu.dirty_edges = true;
	return true;
}

void SoftBodySim::apply_water_buoyancy_cpu(float dt_sub, math::SimdVec3 gravity) noexcept {
	const uint32_t nv = vertex_count();
	const float wy = m_config.water_surface_y_local;
	const float rho = std::max(0.0f, m_config.water_density);
	const float drag = std::max(0.0f, m_config.water_drag);
	const float vol_per_kg = std::max(0.0f, m_config.buoyancy_volume_per_kg);
	const float buoy_coeff = vol_per_kg * rho * (-gravity.y());
	const float inv_layer = 1.0f / kWaterSurfaceLayerM;
	for (uint32_t i = 0u; i < nv; ++i) {
		if (m_inv_mass[i] <= 0.0f || m_pos_y[i] >= wy) {
			continue;
		}
		const float sub_frac = std::clamp((wy - m_pos_y[i]) * inv_layer, 0.0f, 1.0f);
		const float damp = std::exp(-drag * dt_sub * sub_frac);
		m_vel_x[i] *= damp;
		m_vel_y[i] = m_vel_y[i] * damp + (buoy_coeff * sub_frac) * dt_sub;
		m_vel_z[i] *= damp;
	}
}

float SoftBodySim::compute_adiabatic_overpressure_cpu(float dt_sub) noexcept {
	double vol_sum = 0.0, dvol_dt = 0.0, area_sum = 0.0, inv_m_sum = 0.0;
	for (const TriangleFace &tri : m_tris.span()) {
		const math::SimdDVec3 p0(m_pos_x[tri.v0], m_pos_y[tri.v0], m_pos_z[tri.v0]);
		const math::SimdDVec3 p1(m_pos_x[tri.v1], m_pos_y[tri.v1], m_pos_z[tri.v1]);
		const math::SimdDVec3 p2(m_pos_x[tri.v2], m_pos_y[tri.v2], m_pos_z[tri.v2]);
		const math::SimdDVec3 cn = math::SimdDVec3::cross(p1 - p0, p2 - p0);
		vol_sum += math::SimdDVec3::dot(p0, math::SimdDVec3::cross(p1, p2));
		const math::SimdDVec3 v_avg(
			(m_vel_x[tri.v0] + m_vel_x[tri.v1] + m_vel_x[tri.v2]) * (1.0 / 3.0),
			(m_vel_y[tri.v0] + m_vel_y[tri.v1] + m_vel_y[tri.v2]) * (1.0 / 3.0),
			(m_vel_z[tri.v0] + m_vel_z[tri.v1] + m_vel_z[tri.v2]) * (1.0 / 3.0));
		dvol_dt += 0.5 * math::SimdDVec3::dot(cn, v_avg);
		area_sum += 0.5 * cn.length();
	}
	for (uint32_t v = 0u, nv = vertex_count(); v < nv; ++v) inv_m_sum += static_cast<double>(m_inv_mass[v]);
	const double vol = vol_sum * (1.0 / 6.0);
	double v0 = static_cast<double>(m_config.gas_rest_volume);
	if (v0 <= 0.0) {
		if (m_gas_rest_vol <= 0.0f) m_gas_rest_vol = static_cast<float>(std::max(vol, 1.0e-4));
		v0 = static_cast<double>(m_gas_rest_vol);
	}
	const double p_amb = std::max(0.0, static_cast<double>(m_config.gas_ambient_pressure_pa));
	const double gamma = std::max(0.1, static_cast<double>(m_config.gas_gamma));
	const double p0_abs = std::max(0.0, p_amb + static_cast<double>(m_config.pressure_pa));
	const double v_clamped = std::max(vol, 0.1 * v0);
	const double raw_dp = p0_abs * std::pow(v0 / v_clamped, gamma) - p_amb;
	if (!std::isfinite(raw_dp)) return 0.0f;
	// Implicit acoustic-CFL stabilization: effective stiffness K_v = -dP/dV = gamma * P_abs / V;
	// denominator (1 + dt^2 * K_v * A^2 * avg_inv_m / N) + critical bulk viscosity prevents acoustic overshoot.
	const double p_abs_cur = p_amb + raw_dp;
	const double k_vol = (v_clamped > 1.0e-6) ? (gamma * std::max(p_abs_cur, 1.0) / v_clamped) : 0.0;
	const double nv_d = std::max(1.0, static_cast<double>(vertex_count()));
	const double eff_c = (area_sum * area_sum * (inv_m_sum / (nv_d * nv_d)));
	const double dt_d = std::max(1.0e-5, static_cast<double>(dt_sub));
	const double denom = 1.0 + dt_d * dt_d * k_vol * eff_c;
	const double damp_dp = (eff_c > 1.0e-12 && k_vol > 0.0) ? (std::sqrt(k_vol / eff_c) * 0.8 * dvol_dt / nv_d) : 0.0;
	const double dp_stab = (raw_dp - damp_dp) / denom;
	return static_cast<float>(std::clamp(dp_stab, -p_amb, std::max(25.0 * std::max(p0_abs, 1.0), 1.0e6)));
}

void SoftBodySim::sync_torn_bends_cpu() noexcept {
	if (m_torn_edges == 0u || m_bends.empty()) {
		return;
	}
	if (!m_bend_torn_dirty && m_bend_disabled.size() == m_bends.size()) {
		return;
	}
	if (m_bend_disabled.try_resize(m_bends.size(), 0u) != ErrorCode::Ok) {
		return;
	}
	std::sort(m_torn_edge_keys.begin(), m_torn_edge_keys.end());
	auto is_torn = [&](uint32_t a, uint32_t b) noexcept {
		return std::binary_search(m_torn_edge_keys.begin(), m_torn_edge_keys.end(), pack_edge_key(a, b));
	};
	for (uint32_t i = 0u; i < static_cast<uint32_t>(m_bends.size()); ++i) {
		if (m_bend_disabled[i] != 0u) {
			continue;
		}
		const BendConstraint &b = m_bends[i];
		if (is_torn(b.v0, b.v1) || is_torn(b.v0, b.v2) || is_torn(b.v1, b.v2) ||
		    is_torn(b.v0, b.v3) || is_torn(b.v1, b.v3)) {
			m_bend_disabled[i] = 1u;
		}
	}
	m_bend_torn_dirty = false;
}

ErrorCode SoftBodySim::accumulate_face_forces_cpu(float dt_sub) noexcept {
	const uint32_t nv = vertex_count();
	const bool has_pressure = (m_config.pressure_pa != 0.0f) || m_config.adiabatic_gas;
	if (m_tris.empty() || (!has_pressure && m_config.air_density <= 0.0f)) {
		return ErrorCode::Ok;
	}
	if (m_force_x.size() != nv || m_force_y.size() != nv || m_force_z.size() != nv) {
		if (m_force_x.try_resize(nv, 0.0f) != ErrorCode::Ok || m_force_y.try_resize(nv, 0.0f) != ErrorCode::Ok ||
		    m_force_z.try_resize(nv, 0.0f) != ErrorCode::Ok) {
			return ErrorCode::OutOfMemory;
		}
	}
	std::memset(m_force_x.data(), 0, nv * sizeof(float));
	std::memset(m_force_y.data(), 0, nv * sizeof(float));
	std::memset(m_force_z.data(), 0, nv * sizeof(float));
	const float eff_pressure = m_config.adiabatic_gas ? compute_adiabatic_overpressure_cpu(dt_sub) : m_config.pressure_pa;
	const float p_coeff = 0.5f * eff_pressure;
	const float rho = std::max(0.0f, m_config.air_density);
	constexpr uint32_t kStackVerts = 512u;
	alignas(64) float stack_dk[kStackVerts];
	alignas(64) float stack_dx[kStackVerts];
	alignas(64) float stack_dy[kStackVerts];
	alignas(64) float stack_dz[kStackVerts];
	core::AlignedBuffer<float, 64> heap_dk, heap_dx, heap_dy, heap_dz;
	float *dk = nullptr, *dx = nullptr, *dy = nullptr, *dz = nullptr;
	if (rho > 0.0f) {
		if (nv <= kStackVerts) {
			dk = stack_dk; dx = stack_dx; dy = stack_dy; dz = stack_dz;
		} else {
			if (heap_dk.try_resize(nv, 0.0f) != ErrorCode::Ok || heap_dx.try_resize(nv, 0.0f) != ErrorCode::Ok ||
			    heap_dy.try_resize(nv, 0.0f) != ErrorCode::Ok || heap_dz.try_resize(nv, 0.0f) != ErrorCode::Ok) {
				return ErrorCode::OutOfMemory;
			}
			dk = heap_dk.data(); dx = heap_dx.data(); dy = heap_dy.data(); dz = heap_dz.data();
		}
		std::memset(dk, 0, nv * sizeof(float));
		std::memset(dx, 0, nv * sizeof(float));
		std::memset(dy, 0, nv * sizeof(float));
		std::memset(dz, 0, nv * sizeof(float));
	}
	for (const TriangleFace &tri : m_tris.span()) {
		const math::SimdVec3 p0(m_pos_x[tri.v0], m_pos_y[tri.v0], m_pos_z[tri.v0]);
		const math::SimdVec3 cn = math::SimdVec3::cross(
			math::SimdVec3(m_pos_x[tri.v1], m_pos_y[tri.v1], m_pos_z[tri.v1]) - p0,
			math::SimdVec3(m_pos_x[tri.v2], m_pos_y[tri.v2], m_pos_z[tri.v2]) - p0);
		const float twice_a = cn.length();
		if (twice_a <= 1e-8f) {
			continue;
		}
		const math::SimdVec3 fp3 = cn * (p_coeff * (1.0f / 3.0f));
		for (uint32_t v : {tri.v0, tri.v1, tri.v2}) {
			m_force_x[v] += fp3.x();
			m_force_y[v] += fp3.y();
			m_force_z[v] += fp3.z();
		}
		if (rho > 0.0f) {
			const math::SimdVec3 n = cn / twice_a;
			const math::SimdVec3 v_avg = (math::SimdVec3(m_vel_x[tri.v0], m_vel_y[tri.v0], m_vel_z[tri.v0]) +
				math::SimdVec3(m_vel_x[tri.v1], m_vel_y[tri.v1], m_vel_z[tri.v1]) +
				math::SimdVec3(m_vel_x[tri.v2], m_vel_y[tri.v2], m_vel_z[tri.v2])) * (1.0f / 3.0f);
			const float vn = math::SimdVec3::dot(m_config.wind_vel - v_avg, n);
			const float c3 = (0.25f * rho * m_config.drag_coeff * std::abs(vn) * twice_a) * (1.0f / 3.0f);
			const math::SimdVec3 fd3 = n * (c3 * vn);
			for (uint32_t v : {tri.v0, tri.v1, tri.v2}) {
				dk[v] += c3;
				dx[v] += fd3.x();
				dy[v] += fd3.y();
				dz[v] += fd3.z();
			}
		}
	}
	if (has_pressure && dt_sub > 1.0e-6f) {
		for (uint32_t v = 0u; v < nv; ++v) {
			const float inv_m = m_inv_mass[v];
			if (inv_m <= 0.0f) continue;
			const float f_sq = m_force_x[v] * m_force_x[v] + m_force_y[v] * m_force_y[v] + m_force_z[v] * m_force_z[v];
			const float max_f = 30.0f / (inv_m * dt_sub);
			if (f_sq > max_f * max_f) {
				const float sc = max_f / std::sqrt(f_sq);
				m_force_x[v] *= sc; m_force_y[v] *= sc; m_force_z[v] *= sc;
			}
		}
	}
	if (rho > 0.0f) {
		for (uint32_t v = 0u; v < nv; ++v) {
			const float denom = 1.0f + dk[v] * m_inv_mass[v] * dt_sub;
			const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 1.0f;
			m_force_x[v] += dx[v] * inv_d;
			m_force_y[v] += dy[v] * inv_d;
			m_force_z[v] += dz[v] * inv_d;
		}
	}
	return ErrorCode::Ok;
}

void SoftBodySim::solve_edge_range_cpu(uint32_t begin, uint32_t end, float inv_dt_sq, bool first_iter) noexcept {
	for (uint32_t i = begin; i < end; ++i) {
		EdgeConstraint &e = m_edges_colored[i];
		if (e.torn) {
			m_edge_lambda[i] = 0.0f;
			continue;
		}
		const float w0 = m_inv_mass[e.v0], w1 = m_inv_mass[e.v1], ws = w0 + w1;
		if (ws <= 0.0f) {
			m_edge_lambda[i] = 0.0f;
			continue;
		}
		const math::SimdVec3 p0(m_pos_x[e.v0], m_pos_y[e.v0], m_pos_z[e.v0]);
		const math::SimdVec3 d = math::SimdVec3(m_pos_x[e.v1], m_pos_y[e.v1], m_pos_z[e.v1]) - p0;
		const float lsq = d.length_sq(), lp = first_iter ? 0.0f : m_edge_lambda[i];
		if (lsq <= 1e-16f) {
			m_edge_lambda[i] = lp;
			continue;
		}
		const float len = std::sqrt(lsq);
		if (e.break_strain > 0.0f && e.rest_len > 0.0f && len > e.rest_len * (1.0f + e.break_strain)) {
			e.torn = true;
			m_edge_lambda[i] = 0.0f;
			++m_torn_edges;
			const uint64_t edge_key = pack_edge_key(e.v0, e.v1);
			if (m_torn_edge_keys.try_push_back(edge_key) == ErrorCode::Ok) {
				m_bend_torn_dirty = true;
			} else {
				for (EdgeConstraint &raw_e : m_edges_raw.span()) {
					if (!raw_e.torn && pack_edge_key(raw_e.v0, raw_e.v1) == edge_key) {
						raw_e.torn = true;
					}
				}
			}
			continue;
		}
		const float alpha = e.compliance * inv_dt_sq;
		float dl = -((len - e.rest_len) + alpha * lp) / (ws + alpha), ln = lp + dl;
		if (e.tension_only && ln > 0.0f) {
			ln = 0.0f;
			dl = ln - lp;
		}
		m_edge_lambda[i] = ln;
		if (dl == 0.0f) {
			continue;
		}
		const math::SimdVec3 corr = d * (dl / len);
		if (w0 > 0.0f) {
			m_pos_x[e.v0] -= w0 * corr.x();
			m_pos_y[e.v0] -= w0 * corr.y();
			m_pos_z[e.v0] -= w0 * corr.z();
		}
		if (w1 > 0.0f) {
			m_pos_x[e.v1] += w1 * corr.x();
			m_pos_y[e.v1] += w1 * corr.y();
			m_pos_z[e.v1] += w1 * corr.z();
		}
	}
}

void SoftBodySim::solve_bends_cpu(float inv_dt_sq) noexcept {
	if (m_bends.empty()) {
		return;
	}
	sync_torn_bends_cpu();
	const bool check_disabled = (m_torn_edges > 0u) && (m_bend_disabled.size() == m_bends.size());
	constexpr float kPi = std::numbers::pi_v<float>;
	constexpr float kTwoPi = 2.0f * kPi;
	for (uint32_t i = 0u; i < static_cast<uint32_t>(m_bends.size()); ++i) {
		if (check_disabled && m_bend_disabled[i] != 0u) {
			continue;
		}
		const BendConstraint &b = m_bends[i];
		const float w0 = m_inv_mass[b.v0], w1 = m_inv_mass[b.v1], w2 = m_inv_mass[b.v2], w3 = m_inv_mass[b.v3];
		if (w0 + w1 + w2 + w3 <= 0.0f) {
			continue;
		}
		const math::SimdVec3 p1(m_pos_x[b.v0], m_pos_y[b.v0], m_pos_z[b.v0]);
		const math::SimdVec3 e = math::SimdVec3(m_pos_x[b.v1], m_pos_y[b.v1], m_pos_z[b.v1]) - p1;
		const float e_len = e.length();
		if (e_len <= 1e-7f) {
			continue;
		}
		const math::SimdVec3 p3r = math::SimdVec3(m_pos_x[b.v2], m_pos_y[b.v2], m_pos_z[b.v2]) - p1;
		const math::SimdVec3 p4r = math::SimdVec3(m_pos_x[b.v3], m_pos_y[b.v3], m_pos_z[b.v3]) - p1;
		const math::SimdVec3 c1 = math::SimdVec3::cross(e, p3r), c2 = math::SimdVec3::cross(p4r, e);
		const float l1 = c1.length(), l2 = c2.length();
		if (l1 <= 1e-8f || l2 <= 1e-8f) {
			continue;
		}
		const float inv_l1 = 1.0f / l1, inv_l2 = 1.0f / l2, inv_e_len = 1.0f / e_len;
		const math::SimdVec3 n1 = c1 * inv_l1, n2 = c2 * inv_l2, eh = e * inv_e_len;
		const float theta = std::atan2(math::SimdVec3::dot(math::SimdVec3::cross(n1, n2), eh), math::SimdVec3::dot(n1, n2));
		float c = theta - b.rest_angle;
		if (c > kPi) c -= kTwoPi;
		else if (c < -kPi) c += kTwoPi;
		if (c > kPi || c < -kPi) c = std::remainder(theta - b.rest_angle, kTwoPi);
		const math::SimdVec3 g3 = n1 * (-e_len * inv_l1), g4 = n2 * (-e_len * inv_l2);
		const float t3 = math::SimdVec3::dot(eh, p3r) * inv_e_len, t4 = math::SimdVec3::dot(eh, p4r) * inv_e_len;
		const math::SimdVec3 g2 = g3 * (-t3) + g4 * (-t4), g1 = -(g2 + g3 + g4);
		const float alpha = b.compliance * inv_dt_sq;
		const float denom = w0 * g1.length_sq() + w1 * g2.length_sq() + w2 * g3.length_sq() + w3 * g4.length_sq() + alpha;
		if (denom <= 1e-12f) {
			continue;
		}
		const float dl = -(c + alpha * m_bend_lambda[i]) / denom;
		m_bend_lambda[i] += dl;
		auto ap = [&](uint32_t v, float w, math::SimdVec3 g) noexcept {
			if (w > 0.0f) {
				const math::SimdVec3 dp = g * (w * dl);
				m_pos_x[v] += dp.x();
				m_pos_y[v] += dp.y();
				m_pos_z[v] += dp.z();
			}
		};
		ap(b.v0, w0, g1);
		ap(b.v1, w1, g2);
		ap(b.v2, w2, g3);
		ap(b.v3, w3, g4);
	}
}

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

Result<void> SoftBodySim::build_custom_mesh(
	const matter::SpacePos &origin,
	std::span<const math::SimdVec3> local_verts,
	std::span<const float> inv_masses,
	std::span<const uint32_t> edge_indices,
	std::span<const float> edge_compliances,
	std::span<const uint32_t> tri_indices,
	const SoftBodyConfig &cfg) noexcept {
	if (!origin.is_finite() || local_verts.size() < 2u ||
	    local_verts.size() > static_cast<std::size_t>(std::numeric_limits<uint32_t>::max()) ||
	    inv_masses.size() != local_verts.size() ||
	    (edge_indices.size() % 2u) != 0u || (tri_indices.size() % 3u) != 0u) {
		return ErrorCode::InvalidArgument;
	}
	const std::size_t edge_count_sz = edge_indices.size() / 2u;
	const std::size_t tri_count_sz = tri_indices.size() / 3u;
	if (!edge_compliances.empty() && edge_compliances.size() != edge_count_sz) return ErrorCode::InvalidArgument;
	const uint32_t nv = static_cast<uint32_t>(local_verts.size());
	for (uint32_t i = 0u; i < nv; ++i) {
		if (!local_verts[i].is_finite() || !std::isfinite(inv_masses[i]) || inv_masses[i] < 0.0f) return ErrorCode::InvalidArgument;
	}
	for (std::size_t e = 0u; e < edge_count_sz; ++e) {
		const uint32_t u = edge_indices[e * 2u], v = edge_indices[e * 2u + 1u];
		if (u >= nv || v >= nv || u == v) return ErrorCode::InvalidArgument;
		if (!edge_compliances.empty() && (!std::isfinite(edge_compliances[e]) || edge_compliances[e] < 0.0f)) return ErrorCode::InvalidArgument;
	}
	for (uint32_t idx : tri_indices) {
		if (idx >= nv) return ErrorCode::InvalidArgument;
	}
	clear();
	set_origin(origin);
	set_origin_velocity(math::SimdDVec3::zero());
	set_config(cfg);
	if (const auto rc = reserve_vertices(nv); !rc.ok()) return rc;
	if (edge_count_sz > 0u && m_edges_raw.try_reserve(edge_count_sz) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	if (tri_count_sz > 0u && m_tris.try_reserve(tri_count_sz) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	for (uint32_t i = 0u; i < nv; ++i) {
		const auto vr = add_vertex(local_verts[i], 0.0f);
		if (!vr.ok()) return vr.error();
		m_inv_mass[vr.value()] = inv_masses[i];
	}
	for (std::size_t e = 0u; e < edge_count_sz; ++e) {
		const uint32_t u = edge_indices[e * 2u], v = edge_indices[e * 2u + 1u];
		const float rest_len = (local_verts[v] - local_verts[u]).length();
		const float compliance = edge_compliances.empty() ? 0.0f : edge_compliances[e];
		if (const auto er = add_edge(EdgeConstraint{u, v, rest_len, compliance, false}); !er.ok()) return er;
	}
	for (std::size_t t = 0u; t < tri_count_sz; ++t) {
		if (const auto tr = add_triangle(tri_indices[t * 3u], tri_indices[t * 3u + 1u], tri_indices[t * 3u + 2u]); !tr.ok()) return tr;
	}
	if (const auto er = build_edge_colors(); !er.ok()) return er;
	return build_bend_colors();
}

Result<void> SoftBodySim::set_vertex_inv_mass_checked(uint32_t vertex, float inv_mass) noexcept {
	if (vertex >= vertex_count() || !std::isfinite(inv_mass) || inv_mass < 0.0f) return ErrorCode::InvalidArgument;
	sync_from_gpu();
	m_inv_mass[vertex] = inv_mass;
	if (inv_mass > 0.0f) m_sleeping = false;
	m_gpu.dirty_verts = true;
	return Result<void>::success();
}

Result<uint32_t> SoftBodySim::get_velocities(std::span<math::SimdVec3> out_vel) const noexcept {
	sync_from_gpu();
	const uint32_t count = vertex_count();
	if (out_vel.empty()) return count;
	const uint32_t n = std::min(count, static_cast<uint32_t>(out_vel.size()));
	for (uint32_t i = 0u; i < n; ++i) out_vel[i] = math::SimdVec3(m_vel_x[i], m_vel_y[i], m_vel_z[i]);
	return n;
}

Result<void> SoftBodySim::set_velocities(std::span<const math::SimdVec3> in_vel) noexcept {
	const uint32_t count = vertex_count();
	if (in_vel.size() != static_cast<std::size_t>(count)) return ErrorCode::InvalidArgument;
	for (uint32_t i = 0u; i < count; ++i) {
		if (!in_vel[i].is_finite()) return ErrorCode::InvalidArgument;
	}
	sync_from_gpu();
	for (uint32_t i = 0u; i < count; ++i) {
		m_vel_x[i] = in_vel[i].x();
		m_vel_y[i] = in_vel[i].y();
		m_vel_z[i] = in_vel[i].z();
	}
	if (count > 0u) {
		m_sleeping = false;
		m_gpu.dirty_verts = true;
	}
	return Result<void>::success();
}

Result<void> SoftBodySim::restore_pins_and_ignored(
	std::span<const PinConstraint> pins, std::span<const BodyHandle> ignored) noexcept {
	const uint32_t nv = vertex_count();
	for (const PinConstraint &pin : pins) {
		if (pin.vertex >= nv || (pin.body_slot == kInvalidIndex && !pin.body_handle.is_valid()) ||
		    !pin.local_anchor.is_finite() || !std::isfinite(pin.compliance) || pin.compliance < 0.0f ||
		    !std::isfinite(pin.rest_length) || pin.rest_length < 0.0f) {
			return ErrorCode::InvalidArgument;
		}
	}
	for (const BodyHandle b : ignored) {
		if (!b.is_valid()) return ErrorCode::InvalidArgument;
	}
	if (!pins.empty() && m_pins.try_reserve(pins.size()) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	if (!ignored.empty() && m_ignored_bodies.try_reserve(ignored.size()) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	if (!pins.empty()) sync_from_gpu();
	m_pins.clear();
	for (const PinConstraint &pin : pins) (void)m_pins.try_push_back(pin);
	m_ignored_bodies.clear();
	for (const BodyHandle b : ignored) {
		if (!is_ignored_body(b)) (void)m_ignored_bodies.try_push_back(b);
	}
	return Result<void>::success();
}

void SoftBodySim::reconcile_shared_pins(
	const matter::BodyStore &bodies,
	std::span<const uint32_t> pin_share_counts,
	float dt) noexcept {
	if (m_pins.empty() || !std::isfinite(dt) || dt <= 1.0e-6f) {
		return;
	}
	const uint32_t nv = vertex_count();
	const uint32_t bc = static_cast<uint32_t>(bodies.size());
	const auto mtypes = bodies.motion_types();
	const auto dofs = bodies.dof_masks();
	const auto positions = bodies.positions();
	const auto rotations = bodies.rotations();
	const auto lin_vels = bodies.linear_velocities();
	const auto ang_vels = bodies.angular_velocities();
	const uint8_t kDyn = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const double inv_dt_sq = 1.0 / (static_cast<double>(dt) * static_cast<double>(dt));

	bool touched = false;
	for (const PinConstraint &pin : m_pins.span()) {
		const uint32_t s = pin.body_slot;
		if (s >= bc || s >= pin_share_counts.size() || pin_share_counts[s] <= 1u || mtypes[s] != kDyn) {
			continue;
		}
		const uint32_t v = pin.vertex;
		if (v >= nv) {
			continue;
		}
		const double wv = static_cast<double>(m_inv_mass[v]);
		if (wv <= 0.0) {
			continue;
		}
		const math::SimdDVec3 r_world = rotations[s].rotate(math::SimdDVec3::from_vec3f(pin.local_anchor));
		const math::SimdDVec3 anchor_rel = (positions[s] - m_origin) + r_world;
		const uint8_t dof = dofs[s];
		const math::SimdDVec3 vb(
			(dof & matter::kDofTx) ? lin_vels[s].x() : 0.0,
			(dof & matter::kDofTy) ? lin_vels[s].y() : 0.0,
			(dof & matter::kDofTz) ? lin_vels[s].z() : 0.0);
		const math::SimdDVec3 wb(
			(dof & matter::kDofRx) ? ang_vels[s].x() : 0.0,
			(dof & matter::kDofRy) ? ang_vels[s].y() : 0.0,
			(dof & matter::kDofRz) ? ang_vels[s].z() : 0.0);
		const math::SimdDVec3 v_anchor = vb + math::SimdDVec3::cross(wb, r_world);
		const math::SimdDVec3 pv(
			static_cast<double>(m_pos_x[v]),
			static_cast<double>(m_pos_y[v]),
			static_cast<double>(m_pos_z[v]));
		const math::SimdDVec3 vv(
			static_cast<double>(m_vel_x[v]),
			static_cast<double>(m_vel_y[v]),
			static_cast<double>(m_vel_z[v]));
		const double alpha = std::max(0.0, static_cast<double>(pin.compliance)) * inv_dt_sq;
		const double scale = wv / (wv + alpha);
		const math::SimdDVec3 c_vec = pv - anchor_rel;

		if (pin.rest_length <= 0.0f) {
			const math::SimdDVec3 new_p = pv - c_vec * scale;
			const math::SimdDVec3 new_v = vv + (v_anchor - vv) * scale;
			m_pos_x[v] = static_cast<float>(new_p.x());
			m_pos_y[v] = static_cast<float>(new_p.y());
			m_pos_z[v] = static_cast<float>(new_p.z());
			m_vel_x[v] = static_cast<float>(new_v.x());
			m_vel_y[v] = static_cast<float>(new_v.y());
			m_vel_z[v] = static_cast<float>(new_v.z());
			touched = true;
			continue;
		}
		const double d = c_vec.length();
		const double rest = static_cast<double>(pin.rest_length);
		if (d <= 1.0e-12) {
			continue;
		}
		const double c = d - rest;
		if (pin.tension_only && c <= 0.0) {
			continue;
		}
		const math::SimdDVec3 n = c_vec * (1.0 / d);
		const math::SimdDVec3 new_p = pv - n * (c * scale);
		const double vn = math::SimdDVec3::dot(vv - v_anchor, n);
		math::SimdDVec3 new_v = vv;
		if (!pin.tension_only || vn > 0.0) {
			new_v = vv - n * (vn * scale);
		}
		m_pos_x[v] = static_cast<float>(new_p.x());
		m_pos_y[v] = static_cast<float>(new_p.y());
		m_pos_z[v] = static_cast<float>(new_p.z());
		m_vel_x[v] = static_cast<float>(new_v.x());
		m_vel_y[v] = static_cast<float>(new_v.y());
		m_vel_z[v] = static_cast<float>(new_v.z());
		touched = true;
	}
	if (touched) {
		m_gpu.dirty_verts = true;
	}
}

} // namespace boil::soft

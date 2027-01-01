// Boil Physics Engine — Layer 5A BFS Level-Parallel Shock Propagation
// SPDX-License-Identifier: MIT

#include "L5_domains/rigid/contact_shock_prop.hpp"

#include "L3_matter/body_store.hpp"
#include "L5_domains/rigid/contact_solver.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>

namespace boil::rigid {

namespace {

inline constexpr float kMinEffectiveMass = 1e-8f;
inline constexpr float kSupportNormalDot = 0.7f;
inline constexpr float kRestingVnThreshold = 0.5f;
inline constexpr float kHeavyMassRatio = 8.0f;
inline constexpr uint32_t kUnvisitedLevel = UINT32_MAX;
inline constexpr uint32_t kMaxPackedUpper = 0x3FFF'FFFFu;
inline constexpr uint32_t kMinParallelLevelBodies = 32u;
inline constexpr uint32_t kInlineSupportCap = 8u;

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 load_vec3_packed(const float src[3]) noexcept {
	return math::SimdVec3(vld1q_f32(src));
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 mask_lin_dof(const math::SimdVec3 &v, uint8_t dof) noexcept {
	if ((dof & matter::kDofTranslationMask) == matter::kDofTranslationMask) return v;
	return math::SimdVec3(
		(dof & matter::kDofTx) != 0u ? v.x() : 0.0f,
		(dof & matter::kDofTy) != 0u ? v.y() : 0.0f,
		(dof & matter::kDofTz) != 0u ? v.z() : 0.0f);
}

// Per-manifold cached state kept on the stack for an upper body's supporting manifolds.
// Stores the symmetric 4x4 normal Delassus submatrix (k_diag + 6 off-diagonal couplings) so
// Pass 1 executes completely in L1D with zero 1/k_up divisions and minimal critical-path latency.
struct LocalManifoldState {
	math::SimdVec3 n_up{}, t1{}, t2{}, u_up1{}, u_up2{};
	float s1[4] = {}, s2[4] = {}, neg_inv_k_up[4] = {}, base_vn[4] = {}, sp_imp[4] = {}, k_diag[4] = {};
	float k01 = 0.0f, k02 = 0.0f, k03 = 0.0f, k12 = 0.0f, k13 = 0.0f, k23 = 0.0f;
	float inv_m_up_n = 0.0f, m_u11 = 0.0f, m_u12 = 0.0f, m_u22 = 0.0f;
	uint32_t point_count = 0u, upper = 0u;
};

BOIL_FORCE_INLINE bool run_two_sweeps_delassus4(
	float vn0, float vn1, float vn2, float vn3,
	float k00, float k11, float k22, float k33,
	float k01, float k02, float k03, float k12, float k13, float k23,
	const float neg_ik[4], const float s1[4], const float s2[4], float sp_imp[4],
	float inv_m_up, const math::SimdVec3 &n_up_m, const math::SimdVec3 &u_up1, const math::SimdVec3 &u_up2,
	math::SimdVec3 &io_v_u, math::SimdVec3 &io_w_u,
	math::SimdVec3 &io_dv_total, math::SimdVec3 &io_dw_total) noexcept
{
	float sp0 = sp_imp[0], sp1 = sp_imp[1], sp2 = sp_imp[2], sp3 = sp_imp[3];
	const float nik0 = neg_ik[0], nik1 = neg_ik[1], nik2 = neg_ik[2], nik3 = neg_ik[3];

	// Sweep 0: full symmetric update to feed Sweep 1.
	const float r0a = vn0 * nik0, d0a = (r0a > -sp0) ? r0a : -sp0; sp0 += d0a;
	vn0 += k00 * d0a; vn1 += k01 * d0a; vn2 += k02 * d0a; vn3 += k03 * d0a;
	const float r1a = vn1 * nik1, d1a = (r1a > -sp1) ? r1a : -sp1; sp1 += d1a;
	vn0 += k01 * d1a; vn1 += k11 * d1a; vn2 += k12 * d1a; vn3 += k13 * d1a;
	const float r2a = vn2 * nik2, d2a = (r2a > -sp2) ? r2a : -sp2; sp2 += d2a;
	vn0 += k02 * d2a; vn1 += k12 * d2a; vn2 += k22 * d2a; vn3 += k23 * d2a;
	const float r3a = vn3 * nik3, d3a = (r3a > -sp3) ? r3a : -sp3; sp3 += d3a;
	vn0 += k03 * d3a; vn1 += k13 * d3a; vn2 += k23 * d3a; vn3 += k33 * d3a;

	// Sweep 1: upper-triangular forward updates only (skip 10 dead vn writes).
	const float r0b = vn0 * nik0, d0b = (r0b > -sp0) ? r0b : -sp0; sp0 += d0b;
	vn1 += k01 * d0b; vn2 += k02 * d0b; vn3 += k03 * d0b;
	const float r1b = vn1 * nik1, d1b = (r1b > -sp1) ? r1b : -sp1; sp1 += d1b;
	vn2 += k12 * d1b; vn3 += k13 * d1b;
	const float r2b = vn2 * nik2, d2b = (r2b > -sp2) ? r2b : -sp2; sp2 += d2b;
	vn3 += k23 * d2b;
	const float r3b = vn3 * nik3, d3b = (r3b > -sp3) ? r3b : -sp3; sp3 += d3b;

	sp_imp[0] = sp0; sp_imp[1] = sp1; sp_imp[2] = sp2; sp_imp[3] = sp3;
	const float d0_tot = d0a + d0b, d1_tot = d1a + d1b, d2_tot = d2a + d2b, d3_tot = d3a + d3b;
	const bool changed = (d0_tot != 0.0f || d1_tot != 0.0f || d2_tot != 0.0f || d3_tot != 0.0f);
	if (changed) {
		const float sum_d = (d0_tot + d1_tot) + (d2_tot + d3_tot);
		const float sum_sn1 = (s1[0] * d0_tot + s1[1] * d1_tot) + (s1[2] * d2_tot + s1[3] * d3_tot);
		const float sum_sn2 = (s2[0] * d0_tot + s2[1] * d1_tot) + (s2[2] * d2_tot + s2[3] * d3_tot);
		const math::SimdVec3 dv_m = n_up_m * (inv_m_up * sum_d);
		const math::SimdVec3 dw_m = u_up1 * sum_sn1 + u_up2 * sum_sn2;
		io_v_u += dv_m; io_w_u += dw_m;
		io_dv_total += dv_m; io_dw_total += dw_m;
	}
	return changed;
}

BOIL_FORCE_INLINE bool run_two_local_sweeps(
	float vn_lin, float w_up_t1, float w_up_t2, float inv_m_up, float inv_m_up_n,
	float m_u11, float m_u12, float m_u22, uint32_t pt_count,
	const float s1_arr[4], const float s2_arr[4], const float base_vn[4],
	const float neg_inv_k_up[4], float sp_imp[4],
	const math::SimdVec3 &n_up_m, const math::SimdVec3 &u_up1, const math::SimdVec3 &u_up2,
	math::SimdVec3 &io_v_u, math::SimdVec3 &io_w_u,
	math::SimdVec3 &io_dv_total, math::SimdVec3 &io_dw_total) noexcept
{
	float sum_d_sp = 0.0f, sum_sn1 = 0.0f, sum_sn2 = 0.0f;
	bool changed = false;
	for (uint32_t sweep = 0u; sweep < 2u; ++sweep) {
		for (uint32_t i = 0u; i < pt_count; ++i) {
			const float s1 = s1_arr[i], s2 = s2_arr[i];
			const float vn = vn_lin + (w_up_t1 * s1 + w_up_t2 * s2) + base_vn[i];
			const float old_sp = sp_imp[i];
			const float raw_d = vn * neg_inv_k_up[i];
			const float d_sp = (raw_d > -old_sp) ? raw_d : -old_sp;
			sp_imp[i] = old_sp + d_sp;
			if (d_sp != 0.0f) {
				changed = true;
				vn_lin += inv_m_up_n * d_sp;
				const float sn1 = s1 * d_sp, sn2 = s2 * d_sp;
				w_up_t1 += m_u11 * sn1 + m_u12 * sn2;
				w_up_t2 += m_u12 * sn1 + m_u22 * sn2;
				sum_d_sp += d_sp; sum_sn1 += sn1; sum_sn2 += sn2;
			}
		}
	}
	if (changed) {
		const math::SimdVec3 dv_m = n_up_m * (inv_m_up * sum_d_sp);
		const math::SimdVec3 dw_m = u_up1 * sum_sn1 + u_up2 * sum_sn2;
		io_v_u += dv_m; io_w_u += dw_m;
		io_dv_total += dv_m; io_dw_total += dw_m;
	}
	return changed;
}

[[nodiscard]] bool init_and_relax_pass0_edge(
	const CompiledContactConstraint &c, const matter::LocalSolverBody &bl, uint32_t upper_idx,
	bool flip, bool lower_dyn, float inv_m_up, uint8_t u_dof_mask, bool u_all_lin,
	math::SimdVec3 &io_v_u, math::SimdVec3 &io_w_u,
	math::SimdVec3 &io_dv_total, math::SimdVec3 &io_dw_total,
	bool &io_body_changed, LocalManifoldState *out_state) noexcept
{
	const uint32_t pt_count = std::min<uint32_t>(c.point_count, CompiledContactConstraint::kMaxPoints);
	const math::SimdVec3 n = load_vec3_packed(c.normal);
	const math::SimdVec3 n_up = flip ? -n : n;
	const math::SimdVec3 t1 = load_vec3_packed(c.tangent1);
	const math::SimdVec3 t2 = load_vec3_packed(c.tangent2);
	const math::SimdVec3 u_up1 = load_vec3_packed(flip ? c.u_a1 : c.u_b1);
	const math::SimdVec3 u_up2 = load_vec3_packed(flip ? c.u_a2 : c.u_b2);
	const float *const s1_src = flip ? c.alpha1 : c.beta1;
	const float *const s2_src = flip ? c.alpha2 : c.beta2;
	const float *const l1_src = flip ? c.beta1 : c.alpha1;
	const float *const l2_src = flip ? c.beta2 : c.alpha2;
	const float s_sign = flip ? -1.0f : 1.0f;

	const float vn_up_lin = math::SimdVec3::dot(io_v_u, n_up);
	const float vn_lo_lin = math::SimdVec3::dot(bl.vel, n_up);
	const float w_up_t1 = math::SimdVec3::dot(io_w_u, t1);
	const float w_up_t2 = math::SimdVec3::dot(io_w_u, t2);
	const float w_lo_t1 = math::SimdVec3::dot(bl.omega, t1);
	const float w_lo_t2 = math::SimdVec3::dot(bl.omega, t2);

	const bool heavy_on_light = lower_dyn && (bl.inv_mass > kHeavyMassRatio * inv_m_up);
	float min_vn = 1.0e30f, max_abs_vn = 0.0f;
	float s1_buf[4] = {}, s2_buf[4] = {}, base_vn[4] = {}, vn_init[4] = {};
	for (uint32_t i = 0u; i < pt_count; ++i) {
		const float s1 = s_sign * s1_src[i], s2 = s_sign * s2_src[i];
		const float l1 = s_sign * l1_src[i], l2 = s_sign * l2_src[i];
		const float bvn = -(vn_lo_lin + (w_lo_t1 * l1 + w_lo_t2 * l2));
		const float vn = vn_up_lin + (w_up_t1 * s1 + w_up_t2 * s2) + bvn;
		s1_buf[i] = s1; s2_buf[i] = s2; base_vn[i] = bvn; vn_init[i] = vn;
		min_vn = std::min(min_vn, vn);
		max_abs_vn = std::max(max_abs_vn, std::fabs(vn));
	}
	const bool eligible = (!lower_dyn || heavy_on_light)
		? (min_vn < kRestingVnThreshold) : (max_abs_vn < kRestingVnThreshold);
	if (!eligible) return false;

	const math::SimdVec3 n_up_m = u_all_lin ? n_up : mask_lin_dof(n_up, u_dof_mask);
	const float inv_m_up_n = u_all_lin ? inv_m_up : (inv_m_up * n_up_m.length_sq());
	const float m_u11 = math::SimdVec3::dot(u_up1, t1);
	const float m_u12 = math::SimdVec3::dot(u_up1, t2);
	const float m_u22 = math::SimdVec3::dot(u_up2, t2);

	float k_diag[4] = {}, neg_inv_k_up[4] = {}, sp_imp[4] = {};
	for (uint32_t i = 0u; i < pt_count; ++i) {
		const float s1 = s1_buf[i], s2 = s2_buf[i];
		const float k_up = inv_m_up_n + s1 * s1 * m_u11 + 2.0f * s1 * s2 * m_u12 + s2 * s2 * m_u22;
		k_diag[i] = k_up;
		neg_inv_k_up[i] = (k_up > kMinEffectiveMass) ? (-1.0f / k_up) : 0.0f;
		sp_imp[i] = c.normal_impulse[i];
	}

	float k01 = 0.0f, k02 = 0.0f, k03 = 0.0f, k12 = 0.0f, k13 = 0.0f, k23 = 0.0f;
	if (pt_count == 4u) {
		const float ms0_1 = m_u11 * s1_buf[0] + m_u12 * s2_buf[0];
		const float ms0_2 = m_u12 * s1_buf[0] + m_u22 * s2_buf[0];
		const float ms1_1 = m_u11 * s1_buf[1] + m_u12 * s2_buf[1];
		const float ms1_2 = m_u12 * s1_buf[1] + m_u22 * s2_buf[1];
		const float ms2_1 = m_u11 * s1_buf[2] + m_u12 * s2_buf[2];
		const float ms2_2 = m_u12 * s1_buf[2] + m_u22 * s2_buf[2];
		k01 = inv_m_up_n + ms0_1 * s1_buf[1] + ms0_2 * s2_buf[1];
		k02 = inv_m_up_n + ms0_1 * s1_buf[2] + ms0_2 * s2_buf[2];
		k03 = inv_m_up_n + ms0_1 * s1_buf[3] + ms0_2 * s2_buf[3];
		k12 = inv_m_up_n + ms1_1 * s1_buf[2] + ms1_2 * s2_buf[2];
		k13 = inv_m_up_n + ms1_1 * s1_buf[3] + ms1_2 * s2_buf[3];
		k23 = inv_m_up_n + ms2_1 * s1_buf[3] + ms2_2 * s2_buf[3];
		if (run_two_sweeps_delassus4(
				vn_init[0], vn_init[1], vn_init[2], vn_init[3],
				k_diag[0], k_diag[1], k_diag[2], k_diag[3],
				k01, k02, k03, k12, k13, k23, neg_inv_k_up, s1_buf, s2_buf, sp_imp,
				inv_m_up, n_up_m, u_up1, u_up2, io_v_u, io_w_u, io_dv_total, io_dw_total))
		{
			io_body_changed = true;
		}
	} else if (run_two_local_sweeps(
			vn_up_lin, w_up_t1, w_up_t2, inv_m_up, inv_m_up_n, m_u11, m_u12, m_u22,
			pt_count, s1_buf, s2_buf, base_vn, neg_inv_k_up, sp_imp,
			n_up_m, u_up1, u_up2, io_v_u, io_w_u, io_dv_total, io_dw_total))
	{
		io_body_changed = true;
	}

	if (out_state != nullptr) {
		out_state->n_up = n_up; out_state->t1 = t1; out_state->t2 = t2;
		out_state->u_up1 = u_up1; out_state->u_up2 = u_up2;
		for (uint32_t i = 0u; i < 4u; ++i) {
			out_state->s1[i] = s1_buf[i]; out_state->s2[i] = s2_buf[i];
			out_state->neg_inv_k_up[i] = neg_inv_k_up[i]; out_state->base_vn[i] = base_vn[i];
			out_state->sp_imp[i] = sp_imp[i]; out_state->k_diag[i] = k_diag[i];
		}
		out_state->k01 = k01; out_state->k02 = k02; out_state->k03 = k03;
		out_state->k12 = k12; out_state->k13 = k13; out_state->k23 = k23;
		out_state->inv_m_up_n = inv_m_up_n;
		out_state->m_u11 = m_u11; out_state->m_u12 = m_u12; out_state->m_u22 = m_u22;
		out_state->point_count = pt_count; out_state->upper = upper_idx;
	}
	return true;
}

BOIL_FORCE_INLINE bool relax_pass1_cached_state(
	LocalManifoldState &st, float inv_m_up, uint8_t u_dof_mask, bool u_all_lin,
	math::SimdVec3 &io_v_u, math::SimdVec3 &io_w_u,
	math::SimdVec3 &io_dv_total, math::SimdVec3 &io_dw_total) noexcept
{
	const float vn_up_lin = math::SimdVec3::dot(io_v_u, st.n_up);
	const float w_up_t1 = math::SimdVec3::dot(io_w_u, st.t1);
	const float w_up_t2 = math::SimdVec3::dot(io_w_u, st.t2);
	const math::SimdVec3 n_up_m = u_all_lin ? st.n_up : mask_lin_dof(st.n_up, u_dof_mask);
	if (st.point_count == 4u) {
		const float vn0 = vn_up_lin + (w_up_t1 * st.s1[0] + w_up_t2 * st.s2[0]) + st.base_vn[0];
		const float vn1 = vn_up_lin + (w_up_t1 * st.s1[1] + w_up_t2 * st.s2[1]) + st.base_vn[1];
		const float vn2 = vn_up_lin + (w_up_t1 * st.s1[2] + w_up_t2 * st.s2[2]) + st.base_vn[2];
		const float vn3 = vn_up_lin + (w_up_t1 * st.s1[3] + w_up_t2 * st.s2[3]) + st.base_vn[3];
		return run_two_sweeps_delassus4(
			vn0, vn1, vn2, vn3,
			st.k_diag[0], st.k_diag[1], st.k_diag[2], st.k_diag[3],
			st.k01, st.k02, st.k03, st.k12, st.k13, st.k23,
			st.neg_inv_k_up, st.s1, st.s2, st.sp_imp,
			inv_m_up, n_up_m, st.u_up1, st.u_up2, io_v_u, io_w_u, io_dv_total, io_dw_total);
	}
	return run_two_local_sweeps(
		vn_up_lin, w_up_t1, w_up_t2, inv_m_up, st.inv_m_up_n, st.m_u11, st.m_u12, st.m_u22,
		st.point_count, st.s1, st.s2, st.base_vn, st.neg_inv_k_up, st.sp_imp,
		n_up_m, st.u_up1, st.u_up2, io_v_u, io_w_u, io_dv_total, io_dw_total);
}

} // namespace

bool ContactShockProp::has_valid_supported(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const CompiledContactConstraint> compiled,
	std::size_t supported_size) const noexcept
{
	return m_supported_valid && m_sup_bodies_ptr == bodies.data() &&
		m_sup_body_count == bodies.size() && m_sup_compiled_ptr == compiled.data() &&
		m_sup_compiled_count == compiled.size() && supported_size == bodies.size();
}

uint32_t ContactShockProp::build_bfs_levels(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const CompiledContactConstraint> compiled,
	const math::SimdVec3 &up,
	std::vector<uint8_t> &out_supported,
	bool build_relax_csr) const noexcept
{
	const uint32_t body_count = static_cast<uint32_t>(bodies.size());
	const uint32_t count = static_cast<uint32_t>(compiled.size());

	m_edges.clear();
	m_lower_offsets.assign(static_cast<std::size_t>(body_count) + 1u, 0u);
	m_level.assign(body_count, kUnvisitedLevel);
	m_bfs_queue.clear();
	out_supported.assign(body_count, 0u);
	for (uint32_t b = 0u; b < body_count; ++b) {
		if (!bodies[b].is_dynamic()) { m_level[b] = 0u; out_supported[b] = 1u; }
	}
	if (count == 0u || body_count == 0u) return 0u;

	m_edges.reserve(count);
	for (uint32_t idx = 0u; idx < count; ++idx) {
		if (idx + 4u < count) __builtin_prefetch(&compiled[idx + 4u], 0, 1);
		const CompiledContactConstraint &c = compiled[idx];
		if (c.point_count == 0u || c.local_a >= body_count || c.local_b >= body_count) continue;
		const float n_dot_up = math::SimdVec3::dot(load_vec3_packed(c.normal), up);
		if (std::fabs(n_dot_up) <= kSupportNormalDot) continue;
		const bool flip = (n_dot_up < 0.0f);
		const uint32_t lower = flip ? c.local_b : c.local_a;
		const uint32_t upper = flip ? c.local_a : c.local_b;
		const bool upper_dyn = flip ? (c.a_dynamic != 0u) : (c.b_dynamic != 0u);
		if (!upper_dyn || upper > kMaxPackedUpper) continue;
		const bool lower_dyn = flip ? (c.b_dynamic != 0u) : (c.a_dynamic != 0u);
		const uint32_t upper_flags = upper | (flip ? 0x8000'0000u : 0u) | (lower_dyn ? 0x4000'0000u : 0u);
		m_edges.push_back(SupportEdge{idx, lower, upper_flags});
		++m_lower_offsets[lower + 1u];
	}

	const uint32_t edge_count = static_cast<uint32_t>(m_edges.size());
	if (edge_count == 0u) return 0u;

	for (uint32_t b = 0u; b < body_count; ++b) {
		const uint32_t deg = m_lower_offsets[b + 1u];
		if (deg > 0u && m_level[b] == 0u) m_bfs_queue.push_back(b);
		m_lower_offsets[b + 1u] = m_lower_offsets[b] + deg;
	}
	m_lower_edges.resize(edge_count);
	m_scratch_cursor.assign(m_lower_offsets.begin(), m_lower_offsets.end());
	for (uint32_t ei = 0u; ei < edge_count; ++ei) {
		m_lower_edges[m_scratch_cursor[m_edges[ei].lower]++] = ei;
	}

	uint32_t max_level = 0u, q_head = 0u;
	while (q_head < m_bfs_queue.size()) {
		const uint32_t lo = m_bfs_queue[q_head++];
		const uint32_t next_lvl = m_level[lo] + 1u;
		const uint32_t begin = m_lower_offsets[lo], end = m_lower_offsets[lo + 1u];
		for (uint32_t k = begin; k < end; ++k) {
			const uint32_t up_body = m_edges[m_lower_edges[k]].upper();
			if (m_level[up_body] == kUnvisitedLevel) {
				m_level[up_body] = next_lvl;
				out_supported[up_body] = 1u;
				if (next_lvl > max_level) max_level = next_lvl;
				m_bfs_queue.push_back(up_body);
			}
		}
	}
	if (!build_relax_csr || max_level == 0u) return max_level;

	const std::size_t lvl_slots = static_cast<std::size_t>(max_level) + 2u;
	m_level_offsets.assign(lvl_slots, 0u);
	for (uint32_t b = 0u; b < body_count; ++b) {
		const uint32_t lvl = m_level[b];
		if (lvl >= 1u && lvl != kUnvisitedLevel) ++m_level_offsets[lvl + 1u];
	}
	for (uint32_t lvl = 1u; lvl <= max_level; ++lvl) m_level_offsets[lvl + 1u] += m_level_offsets[lvl];
	m_level_bodies.resize(m_level_offsets[max_level + 1u]);
	m_scratch_cursor.assign(m_level_offsets.begin(), m_level_offsets.end());
	for (uint32_t b = 0u; b < body_count; ++b) {
		const uint32_t lvl = m_level[b];
		if (lvl >= 1u && lvl != kUnvisitedLevel) m_level_bodies[m_scratch_cursor[lvl]++] = b;
	}

	// Build strict lower-level upper-body CSR and optional per-level same-level edge lists.
	m_upper_offsets.assign(static_cast<std::size_t>(body_count) + 1u, 0u);
	m_same_offsets.assign(lvl_slots, 0u);
	bool any_same = false;
	for (uint32_t ei = 0u; ei < edge_count; ++ei) {
		const SupportEdge &e = m_edges[ei];
		const uint32_t lvl_lo = m_level[e.lower], lvl_up = m_level[e.upper()];
		if (lvl_lo == kUnvisitedLevel || lvl_up == kUnvisitedLevel) continue;
		if (lvl_lo < lvl_up) ++m_upper_offsets[e.upper() + 1u];
		else if (lvl_lo == lvl_up) { ++m_same_offsets[lvl_up + 1u]; any_same = true; }
	}
	for (uint32_t b = 0u; b < body_count; ++b) m_upper_offsets[b + 1u] += m_upper_offsets[b];
	m_upper_edges.resize(m_upper_offsets[body_count]);
	m_scratch_cursor.assign(m_upper_offsets.begin(), m_upper_offsets.end());

	if (any_same) {
		for (uint32_t lvl = 1u; lvl <= max_level; ++lvl) m_same_offsets[lvl + 1u] += m_same_offsets[lvl];
		m_same_edges.resize(m_same_offsets[max_level + 1u]);
		m_same_cursor.assign(m_same_offsets.begin(), m_same_offsets.end());
		for (uint32_t ei = 0u; ei < edge_count; ++ei) {
			const SupportEdge &e = m_edges[ei];
			const uint32_t lvl_lo = m_level[e.lower], lvl_up = m_level[e.upper()];
			if (lvl_lo == kUnvisitedLevel || lvl_up == kUnvisitedLevel) continue;
			if (lvl_lo < lvl_up) m_upper_edges[m_scratch_cursor[e.upper()]++] = ei;
			else if (lvl_lo == lvl_up) m_same_edges[m_same_cursor[lvl_up]++] = ei;
		}
	} else {
		m_same_edges.clear();
		for (uint32_t ei = 0u; ei < edge_count; ++ei) {
			const SupportEdge &e = m_edges[ei];
			const uint32_t lvl_lo = m_level[e.lower], lvl_up = m_level[e.upper()];
			if (lvl_lo < lvl_up && lvl_up != kUnvisitedLevel) m_upper_edges[m_scratch_cursor[e.upper()]++] = ei;
		}
	}
	return max_level;
}

void ContactShockProp::compute_supported(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const CompiledContactConstraint> compiled,
	const math::SimdVec3 &up,
	std::vector<uint8_t> &out_supported) const noexcept
{
	(void)build_bfs_levels(bodies, compiled, up, out_supported, false);
	m_supported_valid = true;
	m_sup_bodies_ptr = bodies.data(); m_sup_body_count = bodies.size();
	m_sup_compiled_ptr = compiled.data(); m_sup_compiled_count = compiled.size();
}

void ContactShockProp::undo(std::span<matter::LocalSolverBody> bodies) const noexcept {
	if (!m_active || m_bodies_ptr != bodies.data() || m_body_count != bodies.size()) {
		m_active = false;
		return;
	}
	for (std::size_t b = 0u; b < bodies.size(); ++b) {
		if (bodies[b].is_dynamic()) { bodies[b].vel -= m_sp_dv[b]; bodies[b].omega -= m_sp_dw[b]; }
	}
	m_active = false;
}

void ContactShockProp::apply(
	std::span<matter::LocalSolverBody> bodies,
	std::span<const CompiledContactConstraint> compiled,
	const math::SimdVec3 &up,
	std::vector<uint8_t> &out_supported,
	substrate::JobScheduler *scheduler) const noexcept
{
	const uint32_t body_count = static_cast<uint32_t>(bodies.size());
	const uint32_t count = static_cast<uint32_t>(compiled.size());
	if (body_count == 0u || count == 0u) { m_active = false; return; }

	const uint32_t max_level = build_bfs_levels(bodies, compiled, up, out_supported, true);
	m_supported_valid = true;
	m_sup_bodies_ptr = bodies.data(); m_sup_body_count = bodies.size();
	m_sup_compiled_ptr = compiled.data(); m_sup_compiled_count = compiled.size();
	if (max_level == 0u) { m_active = false; return; }

	m_sp_dv.assign(body_count, math::SimdVec3::zero());
	m_sp_dw.assign(body_count, math::SimdVec3::zero());
	m_sp_supported.assign(body_count, 0u);
	for (uint32_t b = 0u; b < body_count; ++b) {
		if (!bodies[b].is_dynamic()) m_sp_supported[b] = 1u;
	}

	const SupportEdge *const edges_ptr = m_edges.data();
	const uint32_t *const upper_offsets_ptr = m_upper_offsets.data();
	const uint32_t *const upper_edges_ptr = m_upper_edges.data();
	const CompiledContactConstraint *const compiled_ptr = compiled.data();
	matter::LocalSolverBody *const bodies_ptr = bodies.data();

	auto relax_upper_body = [&](uint32_t upper) noexcept -> bool {
		const uint32_t begin = upper_offsets_ptr[upper], end = upper_offsets_ptr[upper + 1u];
		const uint32_t deg = end - begin;
		if (deg == 0u) return false;

		matter::LocalSolverBody &bu = bodies_ptr[upper];
		const float inv_m_up = bu.inv_mass;
		const uint8_t u_dof = bu.dof_mask;
		const bool u_all_lin = (u_dof & matter::kDofTranslationMask) == matter::kDofTranslationMask;
		math::SimdVec3 v_u = bu.vel, w_u = bu.omega;
		math::SimdVec3 dv_total = math::SimdVec3::zero(), dw_total = math::SimdVec3::zero();

		const bool may_need_pass1 = (deg >= 2u);
		std::array<LocalManifoldState, kInlineSupportCap> inline_states;
		std::vector<LocalManifoldState> heap_states;
		LocalManifoldState *states = nullptr;
		if (may_need_pass1) {
			if (deg <= kInlineSupportCap) states = inline_states.data();
			else { heap_states.resize(deg); states = heap_states.data(); }
		}

		uint32_t eligible_count = 0u;
		bool body_changed = false;
		for (uint32_t k = begin; k < end; ++k) {
			if (k + 1u < end) {
				const CompiledContactConstraint *const pf = &compiled_ptr[edges_ptr[upper_edges_ptr[k + 1u]].compiled_idx];
				__builtin_prefetch(pf, 0, 1);
				__builtin_prefetch(reinterpret_cast<const char *>(pf) + BOIL_CACHE_LINE_SIZE, 0, 1);
			}
			const SupportEdge &e = edges_ptr[upper_edges_ptr[k]];
			if (m_sp_supported[e.lower] == 0u) continue;
			LocalManifoldState *const dst = may_need_pass1 ? &states[eligible_count] : nullptr;
			if (init_and_relax_pass0_edge(
					compiled_ptr[e.compiled_idx], bodies_ptr[e.lower], upper,
					e.flip(), e.lower_dyn(), inv_m_up, u_dof, u_all_lin,
					v_u, w_u, dv_total, dw_total, body_changed, dst))
			{
				++eligible_count;
			}
		}
		if (eligible_count == 0u) return false;
		m_sp_supported[upper] = 1u;

		// W05 Pass-1 Multi-Support Pruning: single-support bodies are converged by Pass 0's 2 sweeps.
		if (eligible_count >= 2u && body_changed) {
			for (uint32_t s = 0u; s < eligible_count; ++s) {
				(void)relax_pass1_cached_state(states[s], inv_m_up, u_dof, u_all_lin, v_u, w_u, dv_total, dw_total);
			}
		}
		if (body_changed) {
			bu.vel = v_u; bu.omega = w_u;
			m_sp_dv[upper] = dv_total; m_sp_dw[upper] = dw_total;
		}
		return body_changed;
	};

	auto relax_same_level_edges = [&](uint32_t same_begin, uint32_t same_end) noexcept -> bool {
		const uint32_t same_count = same_end - same_begin;
		std::array<LocalManifoldState, kInlineSupportCap> inline_states;
		std::vector<LocalManifoldState> heap_states;
		const bool may_need_pass1 = (same_count >= 2u);
		LocalManifoldState *states = nullptr;
		if (may_need_pass1) {
			if (same_count <= kInlineSupportCap) states = inline_states.data();
			else { heap_states.resize(same_count); states = heap_states.data(); }
		}
		uint32_t eligible_count = 0u;
		bool any_changed = false;
		for (uint32_t k = same_begin; k < same_end; ++k) {
			const SupportEdge &e = edges_ptr[m_same_edges[k]];
			if (m_sp_supported[e.lower] == 0u) continue;
			const uint32_t upper = e.upper();
			matter::LocalSolverBody &bu = bodies_ptr[upper];
			const uint8_t u_dof = bu.dof_mask;
			const bool u_all_lin = (u_dof & matter::kDofTranslationMask) == matter::kDofTranslationMask;
			math::SimdVec3 v_u = bu.vel, w_u = bu.omega;
			math::SimdVec3 dv_m = math::SimdVec3::zero(), dw_m = math::SimdVec3::zero();
			bool changed = false;
			if (init_and_relax_pass0_edge(
					compiled_ptr[e.compiled_idx], bodies_ptr[e.lower], upper,
					e.flip(), e.lower_dyn(), bu.inv_mass, u_dof, u_all_lin,
					v_u, w_u, dv_m, dw_m, changed, may_need_pass1 ? &states[eligible_count] : nullptr))
			{
				m_sp_supported[upper] = 1u;
				++eligible_count;
				if (changed) {
					bu.vel = v_u; bu.omega = w_u;
					m_sp_dv[upper] += dv_m; m_sp_dw[upper] += dw_m;
					any_changed = true;
				}
			}
		}
		if (eligible_count >= 2u && any_changed) {
			for (uint32_t s = 0u; s < eligible_count; ++s) {
				LocalManifoldState &st = states[s];
				matter::LocalSolverBody &bu = bodies_ptr[st.upper];
				const uint8_t u_dof = bu.dof_mask;
				const bool u_all_lin = (u_dof & matter::kDofTranslationMask) == matter::kDofTranslationMask;
				math::SimdVec3 v_u = bu.vel, w_u = bu.omega;
				math::SimdVec3 dv_m = math::SimdVec3::zero(), dw_m = math::SimdVec3::zero();
				if (relax_pass1_cached_state(st, bu.inv_mass, u_dof, u_all_lin, v_u, w_u, dv_m, dw_m)) {
					bu.vel = v_u; bu.omega = w_u;
					m_sp_dv[st.upper] += dv_m; m_sp_dw[st.upper] += dw_m;
				}
			}
		}
		return any_changed;
	};

	const uint32_t perf_workers = (scheduler != nullptr) ? scheduler->perf_worker_count() : 0u;
	bool any_delta = false;
	for (uint32_t lvl = 1u; lvl <= max_level; ++lvl) {
		const uint32_t lvl_begin = m_level_offsets[lvl];
		const uint32_t lvl_count = m_level_offsets[lvl + 1u] - lvl_begin;
		const uint32_t *const lvl_bodies = m_level_bodies.data() + lvl_begin;
		if (lvl_count >= kMinParallelLevelBodies && perf_workers > 0u) {
			const uint32_t team_size = perf_workers + 1u;
			const uint32_t grain = std::max<uint32_t>(4u, (lvl_count + team_size * 2u - 1u) / (team_size * 2u));
			std::atomic<uint8_t> level_delta{0u};
			scheduler->parallel_for(lvl_count, grain, [&](uint32_t begin, uint32_t end) noexcept {
				bool local_delta = false;
				for (uint32_t i = begin; i < end; ++i) {
					if (relax_upper_body(lvl_bodies[i])) local_delta = true;
				}
				if (local_delta) level_delta.store(1u, std::memory_order_relaxed);
			}, substrate::JobTier::Performance);
			if (level_delta.load(std::memory_order_relaxed) != 0u) any_delta = true;
		} else {
			for (uint32_t i = 0u; i < lvl_count; ++i) {
				if (relax_upper_body(lvl_bodies[i])) any_delta = true;
			}
		}
		const uint32_t same_begin = m_same_offsets[lvl], same_end = m_same_offsets[lvl + 1u];
		if (same_begin < same_end && relax_same_level_edges(same_begin, same_end)) any_delta = true;
	}

	m_active = any_delta;
	if (any_delta) {
		m_bodies_ptr = bodies.data();
		m_body_count = bodies.size();
	}
}

} // namespace boil::rigid

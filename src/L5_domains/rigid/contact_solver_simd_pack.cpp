// Boil Physics Engine — Layer 5A 4-Wide NEON AoSoA Velocity Solver Packing & Fallback
// SPDX-License-Identifier: MIT

#include "L5_domains/rigid/contact_solver_simd.hpp"

#include "L3_matter/body_store.hpp"
#include "L5_domains/rigid/contact_solver.hpp"

#include <algorithm>
#include <cmath>

namespace boil::rigid::simd_detail {

namespace {

inline constexpr float kInvCountLut[5] = {0.0f, 1.0f, 0.5f, 1.0f / 3.0f, 0.25f};

[[nodiscard]] BOIL_FORCE_INLINE float dot3_arr(const float a[3], const float b[3]) noexcept {
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 load_vec3_packed(const float src[3]) noexcept {
	return math::SimdVec3(vld1q_f32(src));
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 mask_lin_dof_u32(
	const math::SimdVec3 &v, uint32_t dof) noexcept
{
	if ((dof & matter::kDofTranslationMask) == matter::kDofTranslationMask) {
		return v;
	}
	return math::SimdVec3(
		(dof & matter::kDofTx) != 0u ? v.x() : 0.0f,
		(dof & matter::kDofTy) != 0u ? v.y() : 0.0f,
		(dof & matter::kDofTz) != 0u ? v.z() : 0.0f);
}

void pack_two_body_bundle(
	std::span<const CompiledContactConstraint> compiled,
	std::span<const HotVelBody> hot_bodies,
	const uint32_t idxs[4],
	TwoBodyPrestep4 &ro,
	ImpulseBlock4 &rw,
	BundleMeta4 &meta) noexcept
{
	for (uint32_t lane = 0u; lane < 4u; ++lane) {
		const uint32_t ci = idxs[lane];
		const CompiledContactConstraint &c = compiled[ci];
		const uint32_t pt_count = std::min<uint32_t>(c.point_count, 4u);
		const float inv_c = kInvCountLut[pt_count];
		meta.compiled_idx[lane] = ci;
		meta.point_count[lane] = static_cast<uint8_t>(pt_count);
		meta.flipped[lane] = 0u;

		ro.body_a[lane] = c.local_a;
		ro.body_b[lane] = c.local_b;
		ro.nx[lane] = c.normal[0]; ro.ny[lane] = c.normal[1]; ro.nz[lane] = c.normal[2];
		ro.t1x[lane] = c.tangent1[0]; ro.t1y[lane] = c.tangent1[1]; ro.t1z[lane] = c.tangent1[2];
		ro.t2x[lane] = c.tangent2[0]; ro.t2y[lane] = c.tangent2[1]; ro.t2z[lane] = c.tangent2[2];
		ro.ua1x[lane] = c.u_a1[0]; ro.ua1y[lane] = c.u_a1[1]; ro.ua1z[lane] = c.u_a1[2];
		ro.ua2x[lane] = c.u_a2[0]; ro.ua2y[lane] = c.u_a2[1]; ro.ua2z[lane] = c.u_a2[2];
		ro.ub1x[lane] = c.u_b1[0]; ro.ub1y[lane] = c.u_b1[1]; ro.ub1z[lane] = c.u_b1[2];
		ro.ub2x[lane] = c.u_b2[0]; ro.ub2y[lane] = c.u_b2[1]; ro.ub2z[lane] = c.u_b2[2];
		ro.uanx[lane] = c.u_an[0]; ro.uany[lane] = c.u_an[1]; ro.uanz[lane] = c.u_an[2];
		ro.ubnx[lane] = c.u_bn[0]; ro.ubny[lane] = c.u_bn[1]; ro.ubnz[lane] = c.u_bn[2];

		ro.kt00[lane] = c.k_t_inv_00; ro.kt01[lane] = c.k_t_inv_01; ro.kt11[lane] = c.k_t_inv_11;
		ro.s_an[lane] = c.s_an; ro.s_bn[lane] = c.s_bn;
		ro.fric_s[lane] = c.friction_static; ro.fric_k[lane] = c.friction_kinetic;
		ro.inv_k_twist[lane] = c.inv_k_twist; ro.twist_radius[lane] = c.twist_radius;

		rw.t1_imp[lane] = c.tangent1_impulse;
		rw.t2_imp[lane] = c.tangent2_impulse;
		rw.twist_imp[lane] = c.twist_impulse;

		float a1[4] = {}, a2[4] = {}, b1[4] = {}, b2[4] = {};
		float sum_a1 = 0.0f, sum_a2 = 0.0f, sum_b1 = 0.0f, sum_b2 = 0.0f;
		for (uint32_t p = 0u; p < 4u; ++p) {
			if (p < pt_count) {
				a1[p] = c.alpha1[p]; a2[p] = c.alpha2[p];
				b1[p] = c.beta1[p]; b2[p] = c.beta2[p];
				sum_a1 += a1[p]; sum_a2 += a2[p]; sum_b1 += b1[p]; sum_b2 += b2[p];
				ro.inv_k_n[p][lane] = c.inv_k_n[p];
				ro.scaled_bias[p][lane] = c.inv_k_n[p] * c.restitution_bias[p];
				rw.lambda_n[p][lane] = c.normal_impulse[p];
			} else {
				ro.inv_k_n[p][lane] = 0.0f;
				ro.scaled_bias[p][lane] = 0.0f;
				rw.lambda_n[p][lane] = 0.0f;
			}
			ro.alpha1[p][lane] = a1[p]; ro.alpha2[p][lane] = a2[p];
			ro.beta1[p][lane] = b1[p]; ro.beta2[p][lane] = b2[p];
		}

		ro.s_a2[lane] = sum_a1 * inv_c; ro.s_a1[lane] = -sum_a2 * inv_c;
		ro.s_b2[lane] = sum_b1 * inv_c; ro.s_b1[lane] = -sum_b2 * inv_c;

		const float m_a11 = dot3_arr(c.u_a1, c.tangent1), m_a12 = dot3_arr(c.u_a1, c.tangent2), m_a22 = dot3_arr(c.u_a2, c.tangent2);
		const float m_b11 = dot3_arr(c.u_b1, c.tangent1), m_b12 = dot3_arr(c.u_b1, c.tangent2), m_b22 = dot3_arr(c.u_b2, c.tangent2);
		const float inv_m_sum = hot_bodies[c.local_a].inv_m + hot_bodies[c.local_b].inv_m;
		auto k_ij = [&](uint32_t i, uint32_t j) noexcept -> float {
			if (i >= pt_count || j >= pt_count) return 0.0f;
			return inv_m_sum
				+ a1[i] * (m_a11 * a1[j] + m_a12 * a2[j]) + a2[i] * (m_a12 * a1[j] + m_a22 * a2[j])
				+ b1[i] * (m_b11 * b1[j] + m_b12 * b2[j]) + b2[i] * (m_b12 * b1[j] + m_b22 * b2[j]);
		};
		ro.k01[lane] = k_ij(0u, 1u); ro.k02[lane] = k_ij(0u, 2u); ro.k03[lane] = k_ij(0u, 3u);
		ro.k12[lane] = k_ij(1u, 2u); ro.k13[lane] = k_ij(1u, 3u); ro.k23[lane] = k_ij(2u, 3u);
	}
}

void pack_one_body_bundle(
	std::span<const CompiledContactConstraint> compiled,
	std::span<const HotVelBody> hot_bodies,
	const uint32_t idxs[4],
	OneBodyPrestep4 &ro,
	ImpulseBlock4 &rw,
	BundleMeta4 &meta) noexcept
{
	for (uint32_t lane = 0u; lane < 4u; ++lane) {
		const uint32_t ci = idxs[lane];
		const CompiledContactConstraint &c = compiled[ci];
		const bool flip = (c.a_dynamic == 0u);
		const uint32_t dyn_idx = flip ? c.local_b : c.local_a;
		const uint32_t stat_idx = flip ? c.local_a : c.local_b;
		const uint32_t pt_count = std::min<uint32_t>(c.point_count, 4u);
		const float inv_c = kInvCountLut[pt_count];
		meta.compiled_idx[lane] = ci;
		meta.point_count[lane] = static_cast<uint8_t>(pt_count);
		meta.flipped[lane] = flip ? 1u : 0u;

		ro.body_a[lane] = dyn_idx;
		const float ns = flip ? -1.0f : 1.0f;
		const float n[3] = {ns * c.normal[0], ns * c.normal[1], ns * c.normal[2]};
		const float t1[3] = {c.tangent1[0], c.tangent1[1], c.tangent1[2]};
		const float t2[3] = {ns * c.tangent2[0], ns * c.tangent2[1], ns * c.tangent2[2]};
		const float *const ua1 = flip ? c.u_b1 : c.u_a1;
		const float ua2[3] = {ns * (flip ? c.u_b2[0] : c.u_a2[0]), ns * (flip ? c.u_b2[1] : c.u_a2[1]), ns * (flip ? c.u_b2[2] : c.u_a2[2])};
		const float uan[3] = {ns * (flip ? c.u_bn[0] : c.u_an[0]), ns * (flip ? c.u_bn[1] : c.u_an[1]), ns * (flip ? c.u_bn[2] : c.u_an[2])};

		ro.nx[lane] = n[0]; ro.ny[lane] = n[1]; ro.nz[lane] = n[2];
		ro.t1x[lane] = t1[0]; ro.t1y[lane] = t1[1]; ro.t1z[lane] = t1[2];
		ro.t2x[lane] = t2[0]; ro.t2y[lane] = t2[1]; ro.t2z[lane] = t2[2];
		ro.ua1x[lane] = ua1[0]; ro.ua1y[lane] = ua1[1]; ro.ua1z[lane] = ua1[2];
		ro.ua2x[lane] = ua2[0]; ro.ua2y[lane] = ua2[1]; ro.ua2z[lane] = ua2[2];
		ro.uanx[lane] = uan[0]; ro.uany[lane] = uan[1]; ro.uanz[lane] = uan[2];

		ro.kt00[lane] = c.k_t_inv_00; ro.kt01[lane] = flip ? -c.k_t_inv_01 : c.k_t_inv_01; ro.kt11[lane] = c.k_t_inv_11;
		ro.s_an[lane] = flip ? -c.s_bn : c.s_an;
		ro.fric_s[lane] = c.friction_static; ro.fric_k[lane] = c.friction_kinetic;
		ro.inv_k_twist[lane] = c.inv_k_twist; ro.twist_radius[lane] = c.twist_radius;

		rw.t1_imp[lane] = flip ? -c.tangent1_impulse : c.tangent1_impulse;
		rw.t2_imp[lane] = c.tangent2_impulse;
		rw.twist_imp[lane] = c.twist_impulse;

		const HotVelBody &bs = hot_bodies[stat_idx];
		const float sv[3] = {bs.vx, bs.vy, bs.vz};
		const float sw[3] = {bs.wx, bs.wy, bs.wz};
		const bool stat_moving = (bs.vx != 0.0f || bs.vy != 0.0f || bs.vz != 0.0f ||
			bs.wx != 0.0f || bs.wy != 0.0f || bs.wz != 0.0f);
		const float sv_n = stat_moving ? dot3_arr(sv, n) : 0.0f;
		const float sw_t1 = stat_moving ? dot3_arr(sw, t1) : 0.0f;
		const float sw_t2 = stat_moving ? dot3_arr(sw, t2) : 0.0f;
		const float sw_n = stat_moving ? dot3_arr(sw, n) : 0.0f;

		float a1[4] = {}, a2[4] = {};
		float sum_a1 = 0.0f, sum_a2 = 0.0f, sum_b1 = 0.0f, sum_b2 = 0.0f;
		for (uint32_t p = 0u; p < 4u; ++p) {
			float b_vn = 0.0f;
			if (p < pt_count) {
				a1[p] = flip ? -c.beta1[p] : c.alpha1[p];
				a2[p] = flip ? c.beta2[p] : c.alpha2[p];
				sum_a1 += a1[p]; sum_a2 += a2[p];
				if (stat_moving) {
					const float bp1 = flip ? -c.alpha1[p] : c.beta1[p];
					const float bp2 = flip ? c.alpha2[p] : c.beta2[p];
					sum_b1 += bp1; sum_b2 += bp2;
					b_vn = sv_n + (sw_t1 * bp1 + sw_t2 * bp2);
				}
				ro.inv_k_n[p][lane] = c.inv_k_n[p];
				ro.scaled_bias[p][lane] = c.inv_k_n[p] * (c.restitution_bias[p] - b_vn);
				rw.lambda_n[p][lane] = c.normal_impulse[p];
			} else {
				ro.inv_k_n[p][lane] = 0.0f;
				ro.scaled_bias[p][lane] = 0.0f;
				rw.lambda_n[p][lane] = 0.0f;
			}
			ro.alpha1[p][lane] = a1[p]; ro.alpha2[p][lane] = a2[p];
		}

		ro.s_a2[lane] = sum_a1 * inv_c; ro.s_a1[lane] = -sum_a2 * inv_c;
		if (stat_moving) {
			const float s_bn = flip ? -c.s_an : c.s_bn;
			const float s_b2 = sum_b1 * inv_c, s_b1 = -sum_b2 * inv_c;
			ro.b_vt1[lane] = dot3_arr(sv, t1) + (s_bn * sw_t2 - s_b2 * sw_n);
			ro.b_vt2[lane] = dot3_arr(sv, t2) + (s_b1 * sw_n - s_bn * sw_t1);
			ro.b_omega_n[lane] = sw_n;
		} else {
			ro.b_vt1[lane] = 0.0f; ro.b_vt2[lane] = 0.0f; ro.b_omega_n[lane] = 0.0f;
		}

		const float m_a11 = dot3_arr(ua1, t1), m_a12 = dot3_arr(ua1, t2), m_a22 = dot3_arr(ua2, t2);
		const float inv_ma = hot_bodies[dyn_idx].inv_m;
		auto k_ij = [&](uint32_t i, uint32_t j) noexcept -> float {
			if (i >= pt_count || j >= pt_count) return 0.0f;
			return inv_ma + a1[i] * (m_a11 * a1[j] + m_a12 * a2[j]) + a2[i] * (m_a12 * a1[j] + m_a22 * a2[j]);
		};
		ro.k01[lane] = k_ij(0u, 1u); ro.k02[lane] = k_ij(0u, 2u); ro.k03[lane] = k_ij(0u, 3u);
		ro.k12[lane] = k_ij(1u, 2u); ro.k13[lane] = k_ij(1u, 3u); ro.k23[lane] = k_ij(2u, 3u);
	}
}

void pack_fallback_hot(
	const CompiledContactConstraint &c, uint32_t ci,
	std::span<const HotVelBody> hot_bodies, FallbackHot &out) noexcept
{
	const bool a_dyn = c.a_dynamic != 0u, b_dyn = c.b_dynamic != 0u;
	const uint32_t pt_count = std::min<uint32_t>(c.point_count, 4u);
	const float inv_c = kInvCountLut[pt_count];
	const HotVelBody &ba = hot_bodies[c.local_a], &bb = hot_bodies[c.local_b];

	out.compiled_idx = ci;
	out.m_a11 = a_dyn ? dot3_arr(c.u_a1, c.tangent1) : 0.0f;
	out.m_a12 = a_dyn ? dot3_arr(c.u_a1, c.tangent2) : 0.0f;
	out.m_a22 = a_dyn ? dot3_arr(c.u_a2, c.tangent2) : 0.0f;
	out.m_b11 = b_dyn ? dot3_arr(c.u_b1, c.tangent1) : 0.0f;
	out.m_b12 = b_dyn ? dot3_arr(c.u_b1, c.tangent2) : 0.0f;
	out.m_b22 = b_dyn ? dot3_arr(c.u_b2, c.tangent2) : 0.0f;

	const math::SimdVec3 n = load_vec3_packed(c.normal);
	const bool a_all = a_dyn && ((ba.dof_mask & matter::kDofTranslationMask) == matter::kDofTranslationMask);
	const bool b_all = b_dyn && ((bb.dof_mask & matter::kDofTranslationMask) == matter::kDofTranslationMask);
	out.inv_m_sum =
		(a_dyn ? (a_all ? ba.inv_m : (ba.inv_m * mask_lin_dof_u32(n, ba.dof_mask).length_sq())) : 0.0f) +
		(b_dyn ? (b_all ? bb.inv_m : (bb.inv_m * mask_lin_dof_u32(n, bb.dof_mask).length_sq())) : 0.0f);

	float sa1 = 0.0f, sa2 = 0.0f, sb1 = 0.0f, sb2 = 0.0f;
	for (uint32_t p = 0u; p < pt_count; ++p) {
		sa1 += c.alpha1[p]; sa2 += c.alpha2[p]; sb1 += c.beta1[p]; sb2 += c.beta2[p];
		out.scaled_bias[p] = c.inv_k_n[p] * c.restitution_bias[p];
	}
	out.s_a2 = sa1 * inv_c; out.s_a1 = -sa2 * inv_c;
	out.s_b2 = sb1 * inv_c; out.s_b1 = -sb2 * inv_c;
}

} // namespace

void pack_hot_bodies(
	std::span<const matter::LocalSolverBody> src, std::vector<HotVelBody> &dst) noexcept
{
	const uint32_t n = static_cast<uint32_t>(src.size());
	dst.resize(n);
	for (uint32_t i = 0u; i < n; ++i) {
		const matter::LocalSolverBody &b = src[i];
		const bool dyn = b.is_dynamic();
		dst[i] = HotVelBody{
			b.vel.x(), b.vel.y(), b.vel.z(), dyn ? b.inv_mass : 0.0f,
			b.omega.x(), b.omega.y(), b.omega.z(), dyn ? static_cast<uint32_t>(b.dof_mask) : 0u};
	}
}

void unpack_hot_bodies(
	std::span<const HotVelBody> src, std::span<matter::LocalSolverBody> dst) noexcept
{
	const uint32_t n = static_cast<uint32_t>(dst.size());
	for (uint32_t i = 0u; i < n; ++i) {
		matter::LocalSolverBody &b = dst[i];
		if (!b.is_dynamic()) continue;
		const HotVelBody &hb = src[i];
		b.vel = math::SimdVec3(hb.vx, hb.vy, hb.vz);
		b.omega = math::SimdVec3(hb.wx, hb.wy, hb.wz);
	}
}

void build_simd_plan(
	std::span<const CompiledContactConstraint> compiled,
	std::span<const LargeIslandSplitter::BatchRange> color_batches,
	const LargeIslandSplitter::BatchRange &serial_batch,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier,
	SimdVelPlan &plan) noexcept
{
	const uint32_t active_colors = static_cast<uint32_t>(color_batches.size());
	plan.active_colors = active_colors;
	plan.max_raw_batch = 0u;
	plan.max_work_batch = 0u;
	plan.part_two.clear(); plan.part_one.clear(); plan.part_fb.clear();

	uint32_t two_bundles_total = 0u, one_bundles_total = 0u, fb_total = 0u;
	const std::span<const HotVelBody> hb_span(plan.hot_bodies);

	auto partition_batch = [&](const LargeIslandSplitter::BatchRange &batch, ColorSimdSlice &slice) noexcept {
		slice = ColorSimdSlice{};
		slice.raw_count = batch.count;
		const uint32_t two_idx_start = static_cast<uint32_t>(plan.part_two.size());
		const uint32_t one_idx_start = static_cast<uint32_t>(plan.part_one.size());
		for (uint32_t k = 0u; k < batch.count; ++k) {
			const uint32_t ci = batch.start + k;
			const CompiledContactConstraint &c = compiled[ci];
			const bool a_dyn = c.a_dynamic != 0u, b_dyn = c.b_dynamic != 0u;
			const bool exotic = (c.friction_rolling > 0.0f || c.friction_spin > 0.0f || c.point_count == 0u);
			if (!exotic && a_dyn && b_dyn) {
				if (((hb_span[c.local_a].dof_mask & matter::kDofTranslationMask) == matter::kDofTranslationMask) &&
					((hb_span[c.local_b].dof_mask & matter::kDofTranslationMask) == matter::kDofTranslationMask)) {
					plan.part_two.push_back(ci);
					continue;
				}
			} else if (!exotic && (a_dyn != b_dyn)) {
				const uint32_t dyn_idx = a_dyn ? c.local_a : c.local_b;
				if ((hb_span[dyn_idx].dof_mask & matter::kDofTranslationMask) == matter::kDofTranslationMask) {
					plan.part_one.push_back(ci);
					continue;
				}
			}
			plan.part_fb.push_back(ci);
		}
		const uint32_t two_n = static_cast<uint32_t>(plan.part_two.size()) - two_idx_start;
		const uint32_t two_full = two_n & ~3u;
		for (uint32_t r = two_full; r < two_n; ++r) plan.part_fb.push_back(plan.part_two[two_idx_start + r]);
		plan.part_two.resize(two_idx_start + two_full);

		const uint32_t one_n = static_cast<uint32_t>(plan.part_one.size()) - one_idx_start;
		const uint32_t one_full = one_n & ~3u;
		for (uint32_t r = one_full; r < one_n; ++r) plan.part_fb.push_back(plan.part_one[one_idx_start + r]);
		plan.part_one.resize(one_idx_start + one_full);

		slice.two_start = two_bundles_total; slice.two_count = two_full >> 2u;
		slice.one_start = one_bundles_total; slice.one_count = one_full >> 2u;
		slice.fb_start = fb_total; slice.fb_count = static_cast<uint32_t>(plan.part_fb.size()) - fb_total;

		two_bundles_total += slice.two_count;
		one_bundles_total += slice.one_count;
		fb_total = static_cast<uint32_t>(plan.part_fb.size());
	};

	for (uint32_t bi = 0u; bi < active_colors; ++bi) {
		partition_batch(color_batches[bi], plan.colors[bi]);
		const ColorSimdSlice &sl = plan.colors[bi];
		plan.max_raw_batch = std::max(plan.max_raw_batch, sl.raw_count);
		plan.max_work_batch = std::max(plan.max_work_batch, sl.two_count + sl.one_count + sl.fb_count);
	}
	partition_batch(serial_batch, plan.serial);

	plan.two_ro.resize(two_bundles_total); plan.two_rw.resize(two_bundles_total); plan.two_meta.resize(two_bundles_total);
	plan.one_ro.resize(one_bundles_total); plan.one_rw.resize(one_bundles_total); plan.one_meta.resize(one_bundles_total);
	plan.fallback.resize(fb_total);

	const uint32_t total_pack = two_bundles_total + one_bundles_total + fb_total;
	auto pack_range = [&](uint32_t begin, uint32_t end) noexcept {
		const uint32_t t_end = std::min(end, two_bundles_total);
		for (uint32_t b = begin; b < t_end; ++b) {
			pack_two_body_bundle(compiled, hb_span, plan.part_two.data() + (b << 2u), plan.two_ro[b], plan.two_rw[b], plan.two_meta[b]);
		}
		const uint32_t to_end = two_bundles_total + one_bundles_total;
		if (end > two_bundles_total && begin < to_end) {
			const uint32_t ob = (begin > two_bundles_total) ? (begin - two_bundles_total) : 0u;
			const uint32_t oe = std::min(end, to_end) - two_bundles_total;
			for (uint32_t b = ob; b < oe; ++b) {
				pack_one_body_bundle(compiled, hb_span, plan.part_one.data() + (b << 2u), plan.one_ro[b], plan.one_rw[b], plan.one_meta[b]);
			}
		}
		if (end > to_end) {
			const uint32_t fb_b = (begin > to_end) ? (begin - to_end) : 0u;
			const uint32_t fb_e = end - to_end;
			for (uint32_t k = fb_b; k < fb_e; ++k) {
				const uint32_t ci = plan.part_fb[k];
				pack_fallback_hot(compiled[ci], ci, hb_span, plan.fallback[k]);
			}
		}
	};

	if (scheduler != nullptr && total_pack >= 64u) {
		const substrate::JobTier pack_tier =
			(tier == substrate::JobTier::All && scheduler->should_use_all_cores(total_pack, 16u))
				? substrate::JobTier::All : substrate::JobTier::Performance;
		scheduler->parallel_for(total_pack, 16u, pack_range, pack_tier);
	} else {
		pack_range(0u, total_pack);
	}
}

void unpack_impulses(
	const SimdVelPlan &plan,
	std::span<CompiledContactConstraint> compiled,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier) noexcept
{
	const uint32_t n_two = static_cast<uint32_t>(plan.two_meta.size());
	const uint32_t n_one = static_cast<uint32_t>(plan.one_meta.size());
	const uint32_t total = n_two + n_one;
	auto unpack_range = [&](uint32_t begin, uint32_t end) noexcept {
		const uint32_t t_end = std::min(end, n_two);
		for (uint32_t b = begin; b < t_end; ++b) {
			const BundleMeta4 &meta = plan.two_meta[b];
			const ImpulseBlock4 &rw = plan.two_rw[b];
			for (uint32_t lane = 0u; lane < 4u; ++lane) {
				CompiledContactConstraint &dst = compiled[meta.compiled_idx[lane]];
				for (uint32_t p = 0u; p < meta.point_count[lane]; ++p) dst.normal_impulse[p] = rw.lambda_n[p][lane];
				dst.tangent1_impulse = rw.t1_imp[lane];
				dst.tangent2_impulse = rw.t2_imp[lane];
				dst.twist_impulse = rw.twist_imp[lane];
			}
		}
		if (end > n_two) {
			const uint32_t ob = (begin > n_two) ? (begin - n_two) : 0u;
			const uint32_t oe = end - n_two;
			for (uint32_t b = ob; b < oe; ++b) {
				const BundleMeta4 &meta = plan.one_meta[b];
				const ImpulseBlock4 &rw = plan.one_rw[b];
				for (uint32_t lane = 0u; lane < 4u; ++lane) {
					CompiledContactConstraint &dst = compiled[meta.compiled_idx[lane]];
					for (uint32_t p = 0u; p < meta.point_count[lane]; ++p) dst.normal_impulse[p] = rw.lambda_n[p][lane];
					dst.tangent1_impulse = (meta.flipped[lane] != 0u) ? -rw.t1_imp[lane] : rw.t1_imp[lane];
					dst.tangent2_impulse = rw.t2_imp[lane];
					dst.twist_impulse = rw.twist_imp[lane];
				}
			}
		}
	};

	if (scheduler != nullptr && total >= 128u) {
		const substrate::JobTier unpack_tier =
			(tier == substrate::JobTier::All && scheduler->should_use_all_cores(total, 32u))
				? substrate::JobTier::All : substrate::JobTier::Performance;
		scheduler->parallel_for(total, 32u, unpack_range, unpack_tier);
	} else {
		unpack_range(0u, total);
	}
}

void warm_start_fallback_hot(
	HotVelBody *bodies, const FallbackHot &fb, const CompiledContactConstraint &c) noexcept
{
	float sum_n = 0.0f, sum_a1 = 0.0f, sum_a2 = 0.0f, sum_b1 = 0.0f, sum_b2 = 0.0f;
	for (uint32_t i = 0u; i < c.point_count; ++i) {
		const float imp = c.normal_impulse[i];
		sum_n += imp;
		sum_a1 += c.alpha1[i] * imp; sum_a2 += c.alpha2[i] * imp;
		sum_b1 += c.beta1[i] * imp; sum_b2 += c.beta2[i] * imp;
	}
	const float t1_imp = c.tangent1_impulse, t2_imp = c.tangent2_impulse;
	if (sum_n == 0.0f && t1_imp == 0.0f && t2_imp == 0.0f) return;
	const math::SimdVec3 lin_imp = load_vec3_packed(c.normal) * sum_n + load_vec3_packed(c.tangent1) * t1_imp + load_vec3_packed(c.tangent2) * t2_imp;
	const bool has_t = (t1_imp != 0.0f || t2_imp != 0.0f);
	if (c.a_dynamic != 0u) {
		HotVelBody &ba = bodies[c.local_a];
		const math::SimdVec3 dv = mask_lin_dof_u32(lin_imp, ba.dof_mask) * ba.inv_m;
		ba.vx -= dv.x(); ba.vy -= dv.y(); ba.vz -= dv.z();
		math::SimdVec3 ang = load_vec3_packed(c.u_a1) * sum_a1 + load_vec3_packed(c.u_a2) * sum_a2;
		if (has_t) ang += load_vec3_packed(c.u_a1) * (-c.s_an * t2_imp) + load_vec3_packed(c.u_a2) * (c.s_an * t1_imp) + load_vec3_packed(c.u_an) * (fb.s_a1 * t2_imp - fb.s_a2 * t1_imp);
		ba.wx -= ang.x(); ba.wy -= ang.y(); ba.wz -= ang.z();
	}
	if (c.b_dynamic != 0u) {
		HotVelBody &bb = bodies[c.local_b];
		const math::SimdVec3 dv = mask_lin_dof_u32(lin_imp, bb.dof_mask) * bb.inv_m;
		bb.vx += dv.x(); bb.vy += dv.y(); bb.vz += dv.z();
		math::SimdVec3 ang = load_vec3_packed(c.u_b1) * sum_b1 + load_vec3_packed(c.u_b2) * sum_b2;
		if (has_t) ang += load_vec3_packed(c.u_b1) * (-c.s_bn * t2_imp) + load_vec3_packed(c.u_b2) * (c.s_bn * t1_imp) + load_vec3_packed(c.u_bn) * (fb.s_b1 * t2_imp - fb.s_b2 * t1_imp);
		bb.wx += ang.x(); bb.wy += ang.y(); bb.wz += ang.z();
	}
}

void solve_fallback_hot(
	HotVelBody *bodies, const FallbackHot &fb, CompiledContactConstraint &c) noexcept
{
	HotVelBody &ba = bodies[c.local_a], &bb = bodies[c.local_b];
	const bool a_dyn = c.a_dynamic != 0u, b_dyn = c.b_dynamic != 0u;
	const math::SimdVec3 n = load_vec3_packed(c.normal), t1 = load_vec3_packed(c.tangent1), t2 = load_vec3_packed(c.tangent2);
	const math::SimdVec3 u_a1 = load_vec3_packed(c.u_a1), u_a2 = load_vec3_packed(c.u_a2);
	const math::SimdVec3 u_b1 = load_vec3_packed(c.u_b1), u_b2 = load_vec3_packed(c.u_b2);
	math::SimdVec3 v_a(ba.vx, ba.vy, ba.vz), w_a(ba.wx, ba.wy, ba.wz);
	math::SimdVec3 v_b(bb.vx, bb.vy, bb.vz), w_b(bb.wx, bb.wy, bb.wz);
	const math::SimdVec3 n_a = a_dyn ? mask_lin_dof_u32(n, ba.dof_mask) : math::SimdVec3::zero();
	const math::SimdVec3 n_b = b_dyn ? mask_lin_dof_u32(n, bb.dof_mask) : math::SimdVec3::zero();

	float vn_lin = math::SimdVec3::dot(v_b - v_a, n);
	float wa_t1 = math::SimdVec3::dot(w_a, t1), wa_t2 = math::SimdVec3::dot(w_a, t2);
	float wb_t1 = math::SimdVec3::dot(w_b, t1), wb_t2 = math::SimdVec3::dot(w_b, t2);
	float sum_lambda_n = 0.0f, sum_applied_n = 0.0f;
	float sum_a1_n = 0.0f, sum_a2_n = 0.0f, sum_b1_n = 0.0f, sum_b2_n = 0.0f;

	for (uint32_t i = 0u; i < c.point_count; ++i) {
		const float a1 = c.alpha1[i], a2 = c.alpha2[i], b1 = c.beta1[i], b2 = c.beta2[i];
		const float vn = vn_lin + (wb_t1 * b1 + wb_t2 * b2) - (wa_t1 * a1 + wa_t2 * a2);
		const float old_n = c.normal_impulse[i];
		const float applied_n = std::max(-old_n, fb.scaled_bias[i] - vn * c.inv_k_n[i]);
		const float new_n = old_n + applied_n;
		c.normal_impulse[i] = new_n;
		sum_lambda_n += new_n;
		if (applied_n != 0.0f) {
			sum_applied_n += applied_n;
			vn_lin += fb.inv_m_sum * applied_n;
			if (a_dyn) {
				const float an1 = a1 * applied_n, an2 = a2 * applied_n;
				sum_a1_n += an1; sum_a2_n += an2;
				wa_t1 -= fb.m_a11 * an1 + fb.m_a12 * an2;
				wa_t2 -= fb.m_a12 * an1 + fb.m_a22 * an2;
			}
			if (b_dyn) {
				const float bn1 = b1 * applied_n, bn2 = b2 * applied_n;
				sum_b1_n += bn1; sum_b2_n += bn2;
				wb_t1 += fb.m_b11 * bn1 + fb.m_b12 * bn2;
				wb_t2 += fb.m_b12 * bn1 + fb.m_b22 * bn2;
			}
		}
	}
	if (sum_applied_n != 0.0f) {
		if (a_dyn) { v_a -= n_a * (ba.inv_m * sum_applied_n); w_a -= u_a1 * sum_a1_n + u_a2 * sum_a2_n; }
		if (b_dyn) { v_b += n_b * (bb.inv_m * sum_applied_n); w_b += u_b1 * sum_b1_n + u_b2 * sum_b2_n; }
	}
	if (sum_lambda_n > 0.0f) {
		const math::SimdVec3 u_an = load_vec3_packed(c.u_an), u_bn = load_vec3_packed(c.u_bn);
		if (c.friction_static > 0.0f || c.friction_kinetic > 0.0f) {
			const math::SimdVec3 dv = v_b - v_a;
			const float wa_n = math::SimdVec3::dot(w_a, n), wb_n = math::SimdVec3::dot(w_b, n);
			wa_t1 = math::SimdVec3::dot(w_a, t1); wa_t2 = math::SimdVec3::dot(w_a, t2);
			wb_t1 = math::SimdVec3::dot(w_b, t1); wb_t2 = math::SimdVec3::dot(w_b, t2);
			const float vt1 = math::SimdVec3::dot(dv, t1) + (c.s_bn * wb_t2 - fb.s_b2 * wb_n) - (c.s_an * wa_t2 - fb.s_a2 * wa_n);
			const float vt2 = math::SimdVec3::dot(dv, t2) + (fb.s_b1 * wb_n - c.s_bn * wb_t1) - (fb.s_a1 * wa_n - c.s_an * wa_t1);
			const float old_t1 = c.tangent1_impulse, old_t2 = c.tangent2_impulse;
			float new_t1 = old_t1 - (c.k_t_inv_00 * vt1 + c.k_t_inv_01 * vt2);
			float new_t2 = old_t2 - (c.k_t_inv_01 * vt1 + c.k_t_inv_11 * vt2);
			const float mag_sq = new_t1 * new_t1 + new_t2 * new_t2, static_lim = c.friction_static * sum_lambda_n;
			if (mag_sq > static_lim * static_lim) {
				const float mag = std::sqrt(mag_sq), scale = (mag > 1e-12f) ? ((c.friction_kinetic * sum_lambda_n) / mag) : 0.0f;
				new_t1 *= scale; new_t2 *= scale;
			}
			const float at1 = new_t1 - old_t1, at2 = new_t2 - old_t2;
			c.tangent1_impulse = new_t1; c.tangent2_impulse = new_t2;
			if (at1 != 0.0f || at2 != 0.0f) {
				const math::SimdVec3 ti = t1 * at1 + t2 * at2;
				if (a_dyn) { v_a -= mask_lin_dof_u32(ti, ba.dof_mask) * ba.inv_m; w_a -= u_a1 * (-c.s_an * at2) + u_a2 * (c.s_an * at1) + u_an * (fb.s_a1 * at2 - fb.s_a2 * at1); }
				if (b_dyn) { v_b += mask_lin_dof_u32(ti, bb.dof_mask) * bb.inv_m; w_b += u_b1 * (-c.s_bn * at2) + u_b2 * (c.s_bn * at1) + u_bn * (fb.s_b1 * at2 - fb.s_b2 * at1); }
			}
		}
		if (c.inv_k_twist > 0.0f && c.friction_kinetic > 0.0f) {
			const float max_tw = c.friction_kinetic * c.twist_radius * sum_lambda_n, old_tw = c.twist_impulse;
			const float new_tw = std::clamp(old_tw - math::SimdVec3::dot(w_b - w_a, n) * c.inv_k_twist, -max_tw, max_tw);
			const float dtw = new_tw - old_tw;
			c.twist_impulse = new_tw;
			if (dtw != 0.0f) { if (a_dyn) { w_a -= u_an * dtw; } if (b_dyn) { w_b += u_bn * dtw; } }
		}
		if (c.friction_rolling > 0.0f || c.friction_spin > 0.0f) {
			if (c.friction_spin > 0.0f && c.spin_mass > 0.0f) {
				const float max_s = c.friction_spin * sum_lambda_n;
				const float new_s = std::clamp(c.lambda_spin - math::SimdVec3::dot(w_b - w_a, n) * c.spin_mass, -max_s, max_s);
				const float ds = new_s - c.lambda_spin; c.lambda_spin = new_s;
				if (ds != 0.0f) { if (a_dyn) { w_a -= u_an * ds; } if (b_dyn) { w_b += u_bn * ds; } }
			}
			if (c.friction_rolling > 0.0f && (c.roll_mass_1 > 0.0f || c.roll_mass_2 > 0.0f)) {
				const math::SimdVec3 dw = w_b - w_a;
				float new_r1 = c.lambda_roll_1 - math::SimdVec3::dot(dw, t1) * c.roll_mass_1;
				float new_r2 = c.lambda_roll_2 - math::SimdVec3::dot(dw, t2) * c.roll_mass_2;
				const float max_r = c.friction_rolling * sum_lambda_n, r_sq = new_r1 * new_r1 + new_r2 * new_r2;
				if (r_sq > max_r * max_r) {
					const float mag = std::sqrt(r_sq), scale = (mag > 1e-12f) ? (max_r / mag) : 0.0f;
					new_r1 *= scale; new_r2 *= scale;
				}
				const float dr1 = new_r1 - c.lambda_roll_1, dr2 = new_r2 - c.lambda_roll_2;
				c.lambda_roll_1 = new_r1; c.lambda_roll_2 = new_r2;
				if (dr1 != 0.0f || dr2 != 0.0f) {
					if (a_dyn) { w_a -= u_a1 * dr1 + u_a2 * dr2; }
					if (b_dyn) { w_b += u_b1 * dr1 + u_b2 * dr2; }
				}
			}
		}
	}
	if (a_dyn) { ba.vx = v_a.x(); ba.vy = v_a.y(); ba.vz = v_a.z(); ba.wx = w_a.x(); ba.wy = w_a.y(); ba.wz = w_a.z(); }
	if (b_dyn) { bb.vx = v_b.x(); bb.vy = v_b.y(); bb.vz = v_b.z(); bb.wx = w_b.x(); bb.wy = w_b.y(); bb.wz = w_b.z(); }
}

} // namespace boil::rigid::simd_detail

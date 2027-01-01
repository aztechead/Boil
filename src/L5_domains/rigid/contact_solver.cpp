// Boil Physics Engine — Layer 5A Flat SoA Warm-Started PGS/TGS Contact Solver
// SPDX-License-Identifier: MIT

#include "L5_domains/rigid/contact_solver.hpp"

#include "L1_substrate/math_mat_quat.hpp"
#include "L3_matter/body_store.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace boil::rigid {

namespace {

inline constexpr float kMinEffectiveMass = 1e-8f;
inline constexpr float kMinDeterminant = 1e-12f;
inline constexpr float kInvCountLut[5] = {0.0f, 1.0f, 0.5f, 1.0f / 3.0f, 0.25f};

BOIL_FORCE_INLINE void store_vec3_scalar(float dst[3], const math::SimdVec3 &v, float w) noexcept {
	vst1q_f32(dst, vsetq_lane_f32(w, v.v, 3));
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 load_vec3_packed(const float src[3]) noexcept {
	return math::SimdVec3(vld1q_f32(src));
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 point_velocity(
	const matter::LocalSolverBody &b, const math::SimdVec3 &r) noexcept
{
	return b.vel + math::SimdVec3::cross(b.omega, r);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 mask_lin_dof(
	const math::SimdVec3 &v, uint8_t dof) noexcept
{
	if ((dof & matter::kDofTranslationMask) == matter::kDofTranslationMask) {
		return v;
	}
	return math::SimdVec3(
		(dof & matter::kDofTx) != 0u ? v.x() : 0.0f,
		(dof & matter::kDofTy) != 0u ? v.y() : 0.0f,
		(dof & matter::kDofTz) != 0u ? v.z() : 0.0f);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 apply_inv_inertia(
	const matter::LocalSolverBody &b, const math::SimdVec3 &v) noexcept
{
	return b.world_inv_inertia.transform_dir(v);
}

void build_tangent_basis(const math::SimdVec3 &n, math::SimdVec3 &out_t1, math::SimdVec3 &out_t2) noexcept {
	out_t1 = n.perpendicular();
	out_t2 = math::SimdVec3::cross(n, out_t1).normalized_or(math::SimdVec3::unit_z());
}

[[nodiscard]] bool compile_single_manifold(
	uint32_t mi,
	std::span<const matter::LocalSolverBody> bodies,
	const spatial::ContactManifold &m,
	const matter::SpacePos &island_origin,
	const ContactSolverConfig &config,
	CompiledContactConstraint &c,
	CompiledContactCold &cold) noexcept
{
	const uint32_t body_count = static_cast<uint32_t>(bodies.size());
	if (m.point_count == 0u || m.slot_a >= body_count || m.slot_b >= body_count || m.slot_a == m.slot_b) {
		return false;
	}
	const matter::LocalSolverBody &ba = bodies[m.slot_a];
	const matter::LocalSolverBody &bb = bodies[m.slot_b];
	const bool a_dyn = ba.is_dynamic();
	const bool b_dyn = bb.is_dynamic();
	if (!a_dyn && !b_dyn) {
		return false;
	}

	const uint32_t count = std::min(m.point_count, CompiledContactConstraint::kMaxPoints);
	const math::SimdVec3 n = m.normal.normalized_or(math::SimdVec3::unit_y());
	math::SimdVec3 t1 = math::SimdVec3::unit_x();
	math::SimdVec3 t2 = math::SimdVec3::unit_z();
	build_tangent_basis(n, t1, t2);
	const math::SimdVec3 base_offset = (m.base_origin - island_origin).to_vec3f();

	c = CompiledContactConstraint{};
	cold = CompiledContactCold{};
	c.local_a = m.slot_a;
	c.local_b = m.slot_b;
	c.point_count = count;
	c.a_dynamic = a_dyn ? 1u : 0u;
	c.b_dynamic = b_dyn ? 1u : 0u;
	c.friction_static = std::max(0.0f, m.friction_static);
	c.friction_kinetic = std::max(0.0f, m.friction_kinetic);
	c.friction_rolling = std::max(0.0f, m.friction_rolling);
	c.friction_spin = std::max(0.0f, m.friction_spin);

	cold.manifold_index = mi;
	cold.local_a = m.slot_a;
	cold.local_b = m.slot_b;
	cold.point_count = count;
	cold.a_dynamic = c.a_dynamic;
	cold.b_dynamic = c.b_dynamic;
	n.store3(cold.normal);
	cold.restitution = std::clamp(m.restitution, 0.0f, 1.0f);
	cold.restitution_threshold = std::max(0.0f, config.restitution_velocity_threshold);

	const bool a_all_lin = a_dyn && ((ba.dof_mask & matter::kDofTranslationMask) == matter::kDofTranslationMask);
	const bool b_all_lin = b_dyn && ((bb.dof_mask & matter::kDofTranslationMask) == matter::kDofTranslationMask);
	const float inv_mass_n_sum =
		(a_dyn ? (a_all_lin ? ba.inv_mass : (ba.inv_mass * mask_lin_dof(n, ba.dof_mask).length_sq())) : 0.0f) +
		(b_dyn ? (b_all_lin ? bb.inv_mass : (bb.inv_mass * mask_lin_dof(n, bb.dof_mask).length_sq())) : 0.0f);
	const math::SimdQuat inv_rot_a = ba.rot.conjugate();
	const math::SimdQuat inv_rot_b = bb.rot.conjugate();

	// Only 6 matrix-vector multiplies per manifold (down from 14) via orthonormal basis linearity.
	const math::SimdVec3 u_an = a_dyn ? apply_inv_inertia(ba, n) : math::SimdVec3::zero();
	const math::SimdVec3 u_bn = b_dyn ? apply_inv_inertia(bb, n) : math::SimdVec3::zero();
	const math::SimdVec3 u_a1 = a_dyn ? apply_inv_inertia(ba, t1) : math::SimdVec3::zero();
	const math::SimdVec3 u_a2 = a_dyn ? apply_inv_inertia(ba, t2) : math::SimdVec3::zero();
	const math::SimdVec3 u_b1 = b_dyn ? apply_inv_inertia(bb, t1) : math::SimdVec3::zero();
	const math::SimdVec3 u_b2 = b_dyn ? apply_inv_inertia(bb, t2) : math::SimdVec3::zero();

	const math::SimdVec3 grav_a = a_dyn ? ba.grav_delta_v : math::SimdVec3::zero();
	const math::SimdVec3 grav_b = b_dyn ? bb.grav_delta_v : math::SimdVec3::zero();
	const float vn_grav = math::SimdVec3::dot(grav_b - grav_a, n);

	math::SimdVec3 anchor_a_acc = math::SimdVec3::zero();
	math::SimdVec3 anchor_b_acc = math::SimdVec3::zero();
	math::SimdVec3 mid_pt_acc = math::SimdVec3::zero();
	float warm_t1_sum = 0.0f;
	float warm_t2_sum = 0.0f;
	math::SimdVec3 world_pts[CompiledContactConstraint::kMaxPoints] = {};

	for (uint32_t i = 0u; i < count; ++i) {
		const spatial::ContactPoint &src = m.points[i];
		const math::SimdVec3 pa = src.local_a + base_offset;
		const math::SimdVec3 pb = src.local_b + base_offset;
		const math::SimdVec3 pm = (pa + pb) * 0.5f;
		world_pts[i] = pm;

		const math::SimdVec3 ra = pa - ba.pos;
		const math::SimdVec3 rb = pb - bb.pos;
		// r x n = s_2 * t1 - s_1 * t2 = alpha1 * t1 + alpha2 * t2.
		const float a1 = math::SimdVec3::dot(ra, t2);
		const float a2 = -math::SimdVec3::dot(ra, t1);
		const float b1 = math::SimdVec3::dot(rb, t2);
		const float b2 = -math::SimdVec3::dot(rb, t1);

		const math::SimdVec3 ra_n = t1 * a1 + t2 * a2;
		const math::SimdVec3 rb_n = t1 * b1 + t2 * b2;
		const math::SimdVec3 inv_i_a_rn = a_dyn ? (u_a1 * a1 + u_a2 * a2) : math::SimdVec3::zero();
		const math::SimdVec3 inv_i_b_rn = b_dyn ? (u_b1 * b1 + u_b2 * b2) : math::SimdVec3::zero();
		const float k_n = inv_mass_n_sum
			+ (a_dyn ? math::SimdVec3::dot(inv_i_a_rn, ra_n) : 0.0f)
			+ (b_dyn ? math::SimdVec3::dot(inv_i_b_rn, rb_n) : 0.0f);

		const math::SimdVec3 v_rel = point_velocity(bb, rb) - point_velocity(ba, ra);
		const float vn = math::SimdVec3::dot(v_rel, n);
		const float vn_impact = vn - vn_grav;
		const float rest_bias = (-vn_impact > cold.restitution_threshold && cold.restitution > 0.0f)
			? std::max(0.0f, -cold.restitution * vn_impact) : 0.0f;

		c.alpha1[i] = a1;
		c.alpha2[i] = a2;
		c.beta1[i] = b1;
		c.beta2[i] = b2;
		c.inv_k_n[i] = (k_n > kMinEffectiveMass) ? (1.0f / k_n) : 0.0f;
		c.restitution_bias[i] = rest_bias;
		c.normal_impulse[i] = std::max(0.0f, src.normal_impulse);
		if (src.normal_impulse <= 0.0f) {
			cold.is_new_mask |= static_cast<uint8_t>(1u << i);
		}

		inv_rot_a.rotate(ra).store3(cold.r_a_local[i]);
		inv_rot_b.rotate(rb).store3(cold.r_b_local[i]);
		cold.initial_vn[i] = vn;
		cold.pen_offset[i] = src.penetration - math::SimdVec3::dot(pa - pb, n);

		anchor_a_acc += ra;
		anchor_b_acc += rb;
		mid_pt_acc += pm;
		warm_t1_sum += src.tangent1_impulse;
		warm_t2_sum += src.tangent2_impulse;
	}

	const float inv_count = kInvCountLut[count];
	const math::SimdVec3 anchor_a = anchor_a_acc * inv_count;
	const math::SimdVec3 anchor_b = anchor_b_acc * inv_count;
	const math::SimdVec3 friction_pt = mid_pt_acc * inv_count;
	friction_pt.store3(cold.friction_point);
	const math::SimdVec3 v_rel_f = point_velocity(bb, anchor_b) - point_velocity(ba, anchor_a);
	cold.initial_vt1 = math::SimdVec3::dot(v_rel_f, t1);
	cold.initial_vt2 = math::SimdVec3::dot(v_rel_f, t2);

	float max_radius = 0.0f;
	float sum_radius = 0.0f;
	for (uint32_t i = 0u; i < count; ++i) {
		const float r_len = (world_pts[i] - friction_pt).length();
		max_radius = std::max(max_radius, r_len);
		sum_radius += r_len;
	}
	const float avg_radius = sum_radius * inv_count;
	cold.footprint_radius = std::max(0.1f, max_radius);

	// Exact 2x2 tangent effective mass inverse: r x t1 = s_n*t2 - s_2*n, r x t2 = s_1*n - s_n*t1.
	const float s_an = math::SimdVec3::dot(anchor_a, n);
	const float s_a1 = math::SimdVec3::dot(anchor_a, t1);
	const float s_a2 = math::SimdVec3::dot(anchor_a, t2);
	const float s_bn = math::SimdVec3::dot(anchor_b, n);
	const float s_b1 = math::SimdVec3::dot(anchor_b, t1);
	const float s_b2 = math::SimdVec3::dot(anchor_b, t2);

	const math::SimdVec3 ra_t1 = t2 * s_an - n * s_a2;
	const math::SimdVec3 rb_t1 = t2 * s_bn - n * s_b2;
	const math::SimdVec3 ra_t2 = n * s_a1 - t1 * s_an;
	const math::SimdVec3 rb_t2 = n * s_b1 - t1 * s_bn;
	const math::SimdVec3 inv_a_rt1 = a_dyn ? (u_a2 * s_an - u_an * s_a2) : math::SimdVec3::zero();
	const math::SimdVec3 inv_b_rt1 = b_dyn ? (u_b2 * s_bn - u_bn * s_b2) : math::SimdVec3::zero();
	const math::SimdVec3 inv_a_rt2 = a_dyn ? (u_an * s_a1 - u_a1 * s_an) : math::SimdVec3::zero();
	const math::SimdVec3 inv_b_rt2 = b_dyn ? (u_bn * s_b1 - u_b1 * s_bn) : math::SimdVec3::zero();

	const math::SimdVec3 t1_a = a_dyn ? mask_lin_dof(t1, ba.dof_mask) : math::SimdVec3::zero();
	const math::SimdVec3 t2_a = a_dyn ? mask_lin_dof(t2, ba.dof_mask) : math::SimdVec3::zero();
	const math::SimdVec3 t1_b = b_dyn ? mask_lin_dof(t1, bb.dof_mask) : math::SimdVec3::zero();
	const math::SimdVec3 t2_b = b_dyn ? mask_lin_dof(t2, bb.dof_mask) : math::SimdVec3::zero();
	const float lin_k00 =
		(a_dyn ? (a_all_lin ? ba.inv_mass : (ba.inv_mass * t1_a.length_sq())) : 0.0f) +
		(b_dyn ? (b_all_lin ? bb.inv_mass : (bb.inv_mass * t1_b.length_sq())) : 0.0f);
	const float lin_k11 =
		(a_dyn ? (a_all_lin ? ba.inv_mass : (ba.inv_mass * t2_a.length_sq())) : 0.0f) +
		(b_dyn ? (b_all_lin ? bb.inv_mass : (bb.inv_mass * t2_b.length_sq())) : 0.0f);
	const float lin_k01 =
		((a_dyn && !a_all_lin) ? (ba.inv_mass * math::SimdVec3::dot(t1_a, t2_a)) : 0.0f) +
		((b_dyn && !b_all_lin) ? (bb.inv_mass * math::SimdVec3::dot(t1_b, t2_b)) : 0.0f);

	const float k00 = lin_k00
		+ (a_dyn ? math::SimdVec3::dot(inv_a_rt1, ra_t1) : 0.0f)
		+ (b_dyn ? math::SimdVec3::dot(inv_b_rt1, rb_t1) : 0.0f);
	const float k11 = lin_k11
		+ (a_dyn ? math::SimdVec3::dot(inv_a_rt2, ra_t2) : 0.0f)
		+ (b_dyn ? math::SimdVec3::dot(inv_b_rt2, rb_t2) : 0.0f);
	const float k01 = lin_k01
		+ (a_dyn ? math::SimdVec3::dot(inv_a_rt1, ra_t2) : 0.0f)
		+ (b_dyn ? math::SimdVec3::dot(inv_b_rt1, rb_t2) : 0.0f);

	float kt00 = 0.0f, kt01 = 0.0f, kt11 = 0.0f;
	const float det = k00 * k11 - k01 * k01;
	if (det > kMinDeterminant) {
		const float inv_det = 1.0f / det;
		kt00 = k11 * inv_det;
		kt01 = -k01 * inv_det;
		kt11 = k00 * inv_det;
	} else {
		kt00 = (k00 > kMinEffectiveMass) ? (1.0f / k00) : 0.0f;
		kt11 = (k11 > kMinEffectiveMass) ? (1.0f / k11) : 0.0f;
	}

	float inv_k_twist = 0.0f;
	float twist_radius = 0.0f;
	if (c.friction_spin <= 0.0f && config.twist_friction_scale > 0.0f && avg_radius > 1e-4f) {
		const float k_twist = (a_dyn ? math::SimdVec3::dot(u_an, n) : 0.0f)
			+ (b_dyn ? math::SimdVec3::dot(u_bn, n) : 0.0f);
		inv_k_twist = (k_twist > kMinEffectiveMass) ? (1.0f / k_twist) : 0.0f;
		twist_radius = avg_radius * (0.55f * config.twist_friction_scale);
	}
	if (c.friction_rolling > 0.0f || c.friction_spin > 0.0f) {
		if (c.friction_spin > 0.0f) {
			const float k_n = math::SimdVec3::dot(u_an + u_bn, n);
			c.spin_mass = (k_n > kMinEffectiveMass) ? (1.0f / k_n) : 0.0f;
		}
		if (c.friction_rolling > 0.0f) {
			const float k_t1 = math::SimdVec3::dot(u_a1 + u_b1, t1);
			const float k_t2 = math::SimdVec3::dot(u_a2 + u_b2, t2);
			c.roll_mass_1 = (k_t1 > kMinEffectiveMass) ? (1.0f / k_t1) : 0.0f;
			c.roll_mass_2 = (k_t2 > kMinEffectiveMass) ? (1.0f / k_t2) : 0.0f;
		}
	}

	store_vec3_scalar(c.normal, n, kt00);
	store_vec3_scalar(c.tangent1, t1, kt01);
	store_vec3_scalar(c.tangent2, t2, kt11);
	store_vec3_scalar(c.u_an, u_an, inv_k_twist);
	store_vec3_scalar(c.u_bn, u_bn, twist_radius);
	store_vec3_scalar(c.u_a1, u_a1, warm_t1_sum);
	store_vec3_scalar(c.u_a2, u_a2, warm_t2_sum);
	store_vec3_scalar(c.u_b1, u_b1, 0.0f);
	store_vec3_scalar(c.u_b2, u_b2, c.friction_static);
	c.s_an = s_an;
	c.s_bn = s_bn;
	return true;
}

} // namespace

void ContactSolver::update_world_inv_inertia(matter::LocalSolverBody &body) noexcept {
	if (!body.is_dynamic()) {
		body.world_inv_inertia = math::SimdMat44::zero();
		return;
	}
	const math::SimdQuat q_eff = (body.inertia_rot.x() == 0.0f && body.inertia_rot.y() == 0.0f && body.inertia_rot.z() == 0.0f)
		? body.rot
		: (body.rot * body.inertia_rot).normalized();
	const math::SimdMat44 rot = math::SimdMat44::from_quat(q_eff);
	const math::SimdVec3 d = body.inv_inertia_diag;
	const math::SimdMat44 scaled(
		(math::SimdVec3(rot.c[0]) * d.x()).to_vec4(0.0f),
		(math::SimdVec3(rot.c[1]) * d.y()).to_vec4(0.0f),
		(math::SimdVec3(rot.c[2]) * d.z()).to_vec4(0.0f),
		math::SimdVec4(0.0f, 0.0f, 0.0f, 1.0f));
	body.world_inv_inertia = scaled * rot.transposed_3x3();
}

void ContactSolver::compile(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const spatial::ContactManifold> manifolds,
	std::vector<CompiledContactConstraint> &out_compiled,
	const matter::SpacePos &island_origin,
	const ContactSolverConfig &config) const noexcept
{
	compile(bodies, manifolds, out_compiled, island_origin, config, nullptr, UINT32_MAX);
}

void ContactSolver::compile(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const spatial::ContactManifold> manifolds,
	std::vector<CompiledContactConstraint> &out_compiled,
	const matter::SpacePos &island_origin,
	const ContactSolverConfig &config,
	substrate::JobScheduler *scheduler,
	uint32_t parallel_threshold,
	LargeIslandSplitter *splitter) const noexcept
{
	m_cached_split_valid = false;
	m_cached_in_color_order = false;
	m_shock_prop.reset();
	m_has_gravity = false;
	m_up = math::SimdVec3::unit_y();
	for (const matter::LocalSolverBody &b : bodies) {
		if (b.is_dynamic() && b.grav_delta_v.length_sq() > 1e-12f) {
			m_up = (-b.grav_delta_v).normalized_or(math::SimdVec3::unit_y());
			m_has_gravity = true;
			break;
		}
	}
	const uint32_t manifold_count = static_cast<uint32_t>(manifolds.size());
	out_compiled.clear();
	m_cold_contacts.clear();
	if (manifold_count == 0u) {
		return;
	}

	const bool use_color_first = (scheduler != nullptr && manifold_count >= parallel_threshold);
	const bool use_parallel = (use_color_first && scheduler->perf_worker_count() > 0u);
	LargeIslandSplitter &active_splitter = (splitter != nullptr) ? *splitter : m_internal_splitter;
	const ColorFirstPlan plan = build_color_first_plan(
		bodies, manifolds, m_has_gravity, m_up, use_color_first, active_splitter, m_sort_color);
	const uint32_t valid_count = plan.valid_count;
	if (valid_count == 0u) {
		return;
	}

	out_compiled.resize(valid_count);
	m_cold_contacts.resize(valid_count);
	const uint32_t *const c2m = m_sort_color.color_to_manifold.data();

	if (!use_parallel || valid_count < parallel_threshold) {
		for (uint32_t k = 0u; k < valid_count; ++k) {
			const uint32_t mi = c2m[k];
			(void)compile_single_manifold(mi, bodies, manifolds[mi], island_origin, config,
				out_compiled[k], m_cold_contacts[k]);
			out_compiled[k].cold_index = k;
		}
		if (plan.colored) {
			m_cached_batches = plan.batches;
			m_cached_active_count = plan.active_batch_count;
			m_cached_max_batch = plan.max_batch_count;
			m_cached_serial = plan.serial_batch;
			m_cached_compiled_ptr = out_compiled.data();
			m_cached_count = valid_count;
			m_cached_split_valid = true;
			m_cached_in_color_order = true;
		}
		return;
	}

	scheduler->parallel_for(
		valid_count,
		32u,
		[&](uint32_t begin, uint32_t end) noexcept {
			for (uint32_t k = begin; k < end; ++k) {
				const uint32_t mi = c2m[k];
				(void)compile_single_manifold(mi, bodies, manifolds[mi], island_origin, config,
					out_compiled[k], m_cold_contacts[k]);
				out_compiled[k].cold_index = k;
			}
		},
		substrate::JobTier::Performance);

	m_cached_batches = plan.batches;
	m_cached_active_count = plan.active_batch_count;
	m_cached_max_batch = plan.max_batch_count;
	m_cached_serial = plan.serial_batch;
	m_cached_compiled_ptr = out_compiled.data();
	m_cached_count = valid_count;
	m_cached_split_valid = true;
	m_cached_in_color_order = true;
}

void ContactSolver::warm_start(
	std::span<matter::LocalSolverBody> bodies,
	std::span<const CompiledContactConstraint> compiled) const noexcept
{
	m_shock_prop.invalidate_active();
	const uint32_t count = static_cast<uint32_t>(compiled.size());
	for (uint32_t idx = 0u; idx < count; ++idx) {
		if (idx + 2u < count) {
			__builtin_prefetch(&compiled[idx + 2u], 0, 1);
		}
		const CompiledContactConstraint &c = compiled[idx];
		matter::LocalSolverBody &ba = bodies[c.local_a];
		matter::LocalSolverBody &bb = bodies[c.local_b];
		const bool a_dyn = c.a_dynamic != 0u;
		const bool b_dyn = c.b_dynamic != 0u;

		float sum_n = 0.0f, sum_a1 = 0.0f, sum_a2 = 0.0f, sum_b1 = 0.0f, sum_b2 = 0.0f;
		for (uint32_t i = 0u; i < c.point_count; ++i) {
			const float imp = c.normal_impulse[i];
			sum_n += imp;
			sum_a1 += c.alpha1[i] * imp;
			sum_a2 += c.alpha2[i] * imp;
			sum_b1 += c.beta1[i] * imp;
			sum_b2 += c.beta2[i] * imp;
		}

		const float t1_imp = c.tangent1_impulse;
		const float t2_imp = c.tangent2_impulse;
		if (sum_n == 0.0f && t1_imp == 0.0f && t2_imp == 0.0f) {
			continue;
		}

		const math::SimdVec3 n = load_vec3_packed(c.normal);
		const math::SimdVec3 t1 = load_vec3_packed(c.tangent1);
		const math::SimdVec3 t2 = load_vec3_packed(c.tangent2);
		const math::SimdVec3 lin_imp = n * sum_n + t1 * t1_imp + t2 * t2_imp;
		const bool has_t = (t1_imp != 0.0f || t2_imp != 0.0f);
		const float inv_c = kInvCountLut[c.point_count];

		if (a_dyn) {
			ba.vel -= mask_lin_dof(lin_imp, ba.dof_mask) * ba.inv_mass;
			const math::SimdVec3 u_a1 = load_vec3_packed(c.u_a1);
			const math::SimdVec3 u_a2 = load_vec3_packed(c.u_a2);
			math::SimdVec3 ang = u_a1 * sum_a1 + u_a2 * sum_a2;
			if (has_t) {
				const float s_a2 = vaddvq_f32(vld1q_f32(c.alpha1)) * inv_c;
				const float s_a1 = -vaddvq_f32(vld1q_f32(c.alpha2)) * inv_c;
				ang += u_a1 * (-c.s_an * t2_imp) + u_a2 * (c.s_an * t1_imp)
					+ load_vec3_packed(c.u_an) * (s_a1 * t2_imp - s_a2 * t1_imp);
			}
			ba.omega -= ang;
		}
		if (b_dyn) {
			bb.vel += mask_lin_dof(lin_imp, bb.dof_mask) * bb.inv_mass;
			const math::SimdVec3 u_b1 = load_vec3_packed(c.u_b1);
			const math::SimdVec3 u_b2 = load_vec3_packed(c.u_b2);
			math::SimdVec3 ang = u_b1 * sum_b1 + u_b2 * sum_b2;
			if (has_t) {
				const float s_b2 = vaddvq_f32(vld1q_f32(c.beta1)) * inv_c;
				const float s_b1 = -vaddvq_f32(vld1q_f32(c.beta2)) * inv_c;
				ang += u_b1 * (-c.s_bn * t2_imp) + u_b2 * (c.s_bn * t1_imp)
					+ load_vec3_packed(c.u_bn) * (s_b1 * t2_imp - s_b2 * t1_imp);
			}
			bb.omega += ang;
		}
	}
}

void ContactSolver::solve_constraint_velocity(
	std::span<matter::LocalSolverBody> bodies,
	CompiledContactConstraint &c) noexcept
{
	matter::LocalSolverBody &ba = bodies[c.local_a];
	matter::LocalSolverBody &bb = bodies[c.local_b];
	const bool a_dyn = c.a_dynamic != 0u;
	const bool b_dyn = c.b_dynamic != 0u;

	const math::SimdVec3 n = load_vec3_packed(c.normal);
	const math::SimdVec3 t1 = load_vec3_packed(c.tangent1);
	const math::SimdVec3 t2 = load_vec3_packed(c.tangent2);
	const math::SimdVec3 u_a1 = load_vec3_packed(c.u_a1);
	const math::SimdVec3 u_a2 = load_vec3_packed(c.u_a2);
	const math::SimdVec3 u_b1 = load_vec3_packed(c.u_b1);
	const math::SimdVec3 u_b2 = load_vec3_packed(c.u_b2);

	math::SimdVec3 v_a = ba.vel, w_a = ba.omega;
	math::SimdVec3 v_b = bb.vel, w_b = bb.omega;
	const float inv_ma = a_dyn ? ba.inv_mass : 0.0f;
	const float inv_mb = b_dyn ? bb.inv_mass : 0.0f;
	const math::SimdVec3 n_a = a_dyn ? mask_lin_dof(n, ba.dof_mask) : math::SimdVec3::zero();
	const math::SimdVec3 n_b = b_dyn ? mask_lin_dof(n, bb.dof_mask) : math::SimdVec3::zero();
	const bool a_all_lin = a_dyn && ((ba.dof_mask & matter::kDofTranslationMask) == matter::kDofTranslationMask);
	const bool b_all_lin = b_dyn && ((bb.dof_mask & matter::kDofTranslationMask) == matter::kDofTranslationMask);
	const float inv_m_sum =
		(a_all_lin ? inv_ma : (inv_ma * n_a.length_sq())) +
		(b_all_lin ? inv_mb : (inv_mb * n_b.length_sq()));

	float vn_lin = math::SimdVec3::dot(v_b - v_a, n);
	float wa_t1 = math::SimdVec3::dot(w_a, t1);
	float wa_t2 = math::SimdVec3::dot(w_a, t2);
	float wb_t1 = math::SimdVec3::dot(w_b, t1);
	float wb_t2 = math::SimdVec3::dot(w_b, t2);

	const float m_a11 = a_dyn ? math::SimdVec3::dot(u_a1, t1) : 0.0f;
	const float m_a12 = a_dyn ? math::SimdVec3::dot(u_a1, t2) : 0.0f;
	const float m_a22 = a_dyn ? math::SimdVec3::dot(u_a2, t2) : 0.0f;
	const float m_b11 = b_dyn ? math::SimdVec3::dot(u_b1, t1) : 0.0f;
	const float m_b12 = b_dyn ? math::SimdVec3::dot(u_b1, t2) : 0.0f;
	const float m_b22 = b_dyn ? math::SimdVec3::dot(u_b2, t2) : 0.0f;

	// 1. Unilateral normal impulse constraints in pure scalar register FMAs (CNT-03).
	float sum_lambda_n = 0.0f, sum_applied_n = 0.0f;
	float sum_a1_n = 0.0f, sum_a2_n = 0.0f, sum_b1_n = 0.0f, sum_b2_n = 0.0f;
	const uint32_t pt_count = c.point_count;

	for (uint32_t i = 0u; i < pt_count; ++i) {
		const float a1 = c.alpha1[i], a2 = c.alpha2[i];
		const float b1 = c.beta1[i], b2 = c.beta2[i];
		const float vn = vn_lin + (wb_t1 * b1 + wb_t2 * b2) - (wa_t1 * a1 + wa_t2 * a2);
		const float old_n = c.normal_impulse[i];
		const float new_n = std::max(0.0f, old_n + (c.restitution_bias[i] - vn) * c.inv_k_n[i]);
		const float applied_n = new_n - old_n;
		c.normal_impulse[i] = new_n;
		sum_lambda_n += new_n;

		if (applied_n != 0.0f) {
			sum_applied_n += applied_n;
			vn_lin += inv_m_sum * applied_n;
			if (a_dyn) {
				const float an1 = a1 * applied_n, an2 = a2 * applied_n;
				sum_a1_n += an1;
				sum_a2_n += an2;
				wa_t1 -= m_a11 * an1 + m_a12 * an2;
				wa_t2 -= m_a12 * an1 + m_a22 * an2;
			}
			if (b_dyn) {
				const float bn1 = b1 * applied_n, bn2 = b2 * applied_n;
				sum_b1_n += bn1;
				sum_b2_n += bn2;
				wb_t1 += m_b11 * bn1 + m_b12 * bn2;
				wb_t2 += m_b12 * bn1 + m_b22 * bn2;
			}
		}
	}

	if (sum_applied_n != 0.0f) {
		if (a_dyn) {
			v_a -= n_a * (inv_ma * sum_applied_n);
			w_a -= u_a1 * sum_a1_n + u_a2 * sum_a2_n;
		}
		if (b_dyn) {
			v_b += n_b * (inv_mb * sum_applied_n);
			w_b += u_b1 * sum_b1_n + u_b2 * sum_b2_n;
		}
	}
	if (sum_lambda_n <= 0.0f) {
		if (sum_applied_n != 0.0f) {
			if (a_dyn) { ba.vel = v_a; ba.omega = w_a; }
			if (b_dyn) { bb.vel = v_b; bb.omega = w_b; }
		}
		return;
	}

	const math::SimdVec3 u_an = load_vec3_packed(c.u_an);
	const math::SimdVec3 u_bn = load_vec3_packed(c.u_bn);

	// 2. Shared 2-axis isotropic Coulomb friction disk with static -> kinetic transition (CNT-09/10/12).
	if (c.friction_static > 0.0f || c.friction_kinetic > 0.0f) {
		const float inv_c = kInvCountLut[pt_count];
		const float s_a2 = vaddvq_f32(vld1q_f32(c.alpha1)) * inv_c;
		const float s_a1 = -vaddvq_f32(vld1q_f32(c.alpha2)) * inv_c;
		const float s_b2 = vaddvq_f32(vld1q_f32(c.beta1)) * inv_c;
		const float s_b1 = -vaddvq_f32(vld1q_f32(c.beta2)) * inv_c;
		const float s_an = c.s_an, s_bn = c.s_bn;

		const math::SimdVec3 dv = v_b - v_a;
		const float wa_n = math::SimdVec3::dot(w_a, n);
		const float wb_n = math::SimdVec3::dot(w_b, n);
		const float vt1 = math::SimdVec3::dot(dv, t1) + (s_bn * wb_t2 - s_b2 * wb_n) - (s_an * wa_t2 - s_a2 * wa_n);
		const float vt2 = math::SimdVec3::dot(dv, t2) + (s_b1 * wb_n - s_bn * wb_t1) - (s_a1 * wa_n - s_an * wa_t1);

		const float old_t1 = c.tangent1_impulse, old_t2 = c.tangent2_impulse;
		float new_t1 = old_t1 - (c.k_t_inv_00 * vt1 + c.k_t_inv_01 * vt2);
		float new_t2 = old_t2 - (c.k_t_inv_01 * vt1 + c.k_t_inv_11 * vt2);

		const float mag_sq = new_t1 * new_t1 + new_t2 * new_t2;
		const float static_limit = c.friction_static * sum_lambda_n;
		if (mag_sq > static_limit * static_limit) {
			const float mag = std::sqrt(mag_sq);
			const float scale = (mag > 1e-12f) ? ((c.friction_kinetic * sum_lambda_n) / mag) : 0.0f;
			new_t1 *= scale;
			new_t2 *= scale;
		}

		const float applied_t1 = new_t1 - old_t1, applied_t2 = new_t2 - old_t2;
		c.tangent1_impulse = new_t1;
		c.tangent2_impulse = new_t2;
		if (applied_t1 != 0.0f || applied_t2 != 0.0f) {
			const math::SimdVec3 t_imp = t1 * applied_t1 + t2 * applied_t2;
			if (a_dyn) {
				v_a -= mask_lin_dof(t_imp, ba.dof_mask) * inv_ma;
				w_a -= u_a1 * (-s_an * applied_t2) + u_a2 * (s_an * applied_t1)
					+ u_an * (s_a1 * applied_t2 - s_a2 * applied_t1);
			}
			if (b_dyn) {
				v_b += mask_lin_dof(t_imp, bb.dof_mask) * inv_mb;
				w_b += u_b1 * (-s_bn * applied_t2) + u_b2 * (s_bn * applied_t1)
					+ u_bn * (s_b1 * applied_t2 - s_b2 * applied_t1);
			}
		}
	}

	// 3. Optional twist friction around the manifold normal.
	if (c.inv_k_twist > 0.0f && c.friction_kinetic > 0.0f) {
		const float omega_n = math::SimdVec3::dot(w_b - w_a, n);
		const float max_tw = c.friction_kinetic * c.twist_radius * sum_lambda_n;
		const float old_tw = c.twist_impulse;
		const float new_tw = std::clamp(old_tw - omega_n * c.inv_k_twist, -max_tw, max_tw);
		const float applied_tw = new_tw - old_tw;
		c.twist_impulse = new_tw;
		if (applied_tw != 0.0f) {
			if (a_dyn) { w_a -= u_an * applied_tw; }
			if (b_dyn) { w_b += u_bn * applied_tw; }
		}
	}

	// 4. Optional torsional (spin) friction about n and circular-cone rolling resistance about t1, t2.
	if (c.friction_rolling > 0.0f || c.friction_spin > 0.0f) {
		if (c.friction_spin > 0.0f && c.spin_mass > 0.0f) {
			const float max_s = c.friction_spin * sum_lambda_n;
			const float new_s = std::clamp(c.lambda_spin - math::SimdVec3::dot(w_b - w_a, n) * c.spin_mass, -max_s, max_s);
			const float ds = new_s - c.lambda_spin;
			c.lambda_spin = new_s;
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

	if (a_dyn) { ba.vel = v_a; ba.omega = w_a; }
	if (b_dyn) { bb.vel = v_b; bb.omega = w_b; }
}

void ContactSolver::ensure_color_split(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const CompiledContactConstraint> compiled,
	LargeIslandSplitter *splitter) noexcept
{
	const uint32_t count = static_cast<uint32_t>(compiled.size());
	if (m_cached_split_valid && m_cached_compiled_ptr == compiled.data() && m_cached_count == count) {
		return;
	}
	LargeIslandSplitter &active_splitter = (splitter != nullptr) ? *splitter : m_internal_splitter;
	m_edge_scratch.resize(count);
	for (uint32_t i = 0u; i < count; ++i) {
		m_edge_scratch[i] = LargeIslandSplitter::EdgeRef{compiled[i].local_a, compiled[i].local_b};
	}
	active_splitter.split(bodies, m_edge_scratch);

	m_cached_active_count = 0u;
	m_cached_max_batch = 0u;
	for (const LargeIslandSplitter::BatchRange &b : active_splitter.parallel_batches()) {
		if (b.count == 0u) {
			continue;
		}
		m_cached_batches[m_cached_active_count++] = b;
		m_cached_max_batch = std::max(m_cached_max_batch, b.count);
	}
	m_cached_serial = active_splitter.serial_batch();
	const std::span<const uint32_t> order = active_splitter.reordered_indices();
	m_cached_order.assign(order.begin(), order.end());
	m_cached_compiled_ptr = compiled.data();
	m_cached_count = count;
	m_cached_split_valid = true;
	m_cached_in_color_order = false;
}

void ContactSolver::solve_velocity(
	std::span<matter::LocalSolverBody> bodies,
	std::span<CompiledContactConstraint> compiled,
	uint32_t iterations,
	LargeIslandSplitter *splitter,
	substrate::JobScheduler *scheduler,
	uint32_t parallel_threshold,
	substrate::JobTier tier,
	bool fused_warm_start) noexcept
{
	const uint32_t count = static_cast<uint32_t>(compiled.size());
	if (count == 0u || (iterations == 0u && !fused_warm_start)) {
		return;
	}

	if (scheduler == nullptr || count < parallel_threshold) {
		undo_shock_propagation(bodies);
		if (fused_warm_start) {
			warm_start(bodies, compiled);
		}
		for (uint32_t iter = 0u; iter < iterations; ++iter) {
			for (uint32_t i = 0u; i < count; ++i) {
				if (i + 2u < count) {
					__builtin_prefetch(&compiled[i + 2u], 0, 1);
				}
				solve_constraint_velocity(bodies, compiled[i]);
			}
		}
		if (m_has_gravity && iterations > 1u) {
			apply_shock_propagation(bodies, compiled);
		}
		return;
	}

	undo_shock_propagation(bodies);
	ensure_color_split(bodies, compiled, splitter);

	const bool in_place = m_cached_in_color_order && m_cached_compiled_ptr == compiled.data() &&
		m_cached_count == count;
	CompiledContactConstraint *hot_ptr = nullptr;
	if (in_place) {
		hot_ptr = compiled.data();
	} else {
		// Fallback for callers that did not use color-first compile(): permute into contiguous color order once.
		m_ordered_hot.resize(count);
		const uint32_t *const order = m_cached_order.data();
		for (uint32_t k = 0u; k < count; ++k) {
			m_ordered_hot[k] = compiled[order[k]];
		}
		hot_ptr = m_ordered_hot.data();
	}

	if (iterations >= 2u || fused_warm_start) {
		const std::span<const LargeIslandSplitter::BatchRange> active_batches(
			m_cached_batches.data(), m_cached_active_count);
		solve_velocity_simd(
			bodies, std::span<CompiledContactConstraint>(hot_ptr, count), iterations,
			active_batches, m_cached_serial, scheduler, tier, fused_warm_start, m_simd_plan);
	} else {
		// Single-iteration joint-interleaved path avoids repacking SIMD bundles per outer iteration.
		struct PhaseCtx { std::span<matter::LocalSolverBody> b; CompiledContactConstraint *h; LargeIslandSplitter::BatchRange s; } ctx{bodies, hot_ptr, m_cached_serial};
		auto bf = [](void *raw, const LargeIslandSplitter::BatchRange &br, uint32_t beg, uint32_t end) noexcept {
			auto *const p = static_cast<PhaseCtx *>(raw);
			CompiledContactConstraint *const base = p->h + br.start;
			for (uint32_t k = beg; k < end; ++k) solve_constraint_velocity(p->b, base[k]);
		};
		auto sf = [](void *raw) noexcept {
			auto *const p = static_cast<PhaseCtx *>(raw);
			for (uint32_t k = 0u; k < p->s.count; ++k) solve_constraint_velocity(p->b, p->h[p->s.start + k]);
		};
		dispatch_color_phases(scheduler, iterations, bf, sf, &ctx, tier);
	}

	if (!in_place) {
		const uint32_t *const order = m_cached_order.data();
		for (uint32_t k = 0u; k < count; ++k) {
			CompiledContactConstraint &dst = compiled[order[k]];
			const CompiledContactConstraint &src = m_ordered_hot[k];
			dst.tangent1_impulse = src.tangent1_impulse;
			dst.tangent2_impulse = src.tangent2_impulse;
			dst.twist_impulse = src.twist_impulse;
			dst.lambda_spin = src.lambda_spin;
			dst.lambda_roll_1 = src.lambda_roll_1;
			dst.lambda_roll_2 = src.lambda_roll_2;
			vst1q_f32(dst.normal_impulse, vld1q_f32(src.normal_impulse));
		}
	}
	if (m_has_gravity && iterations > 1u) {
		apply_shock_propagation(bodies, compiled, scheduler);
	}
}

} // namespace boil::rigid

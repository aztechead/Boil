// Boil Physics Engine — Layer 5A Flat SoA Warm-Started PGS/TGS Contact Solver
// SPDX-License-Identifier: MIT

#include "L5_domains/rigid/contact_solver.hpp"

#include "L1_substrate/math_mat_quat.hpp"

#include <algorithm>
#include <cmath>

namespace boil::rigid {

namespace {

inline constexpr float kMinEffectiveMass = 1e-8f;
inline constexpr float kMinDeterminant = 1e-12f;

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 point_velocity(
	const matter::LocalSolverBody &b,
	const math::SimdVec3 &r) noexcept
{
	return b.vel + math::SimdVec3::cross(b.omega, r);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 apply_world_inv_inertia(
	const matter::LocalSolverBody &b,
	const math::SimdVec3 &v) noexcept
{
	return b.world_inv_inertia.transform_dir(v);
}

BOIL_FORCE_INLINE void apply_impulse_pair(
	matter::LocalSolverBody &a,
	matter::LocalSolverBody &b,
	bool a_dyn,
	bool b_dyn,
	const math::SimdVec3 &linear_dir,
	const math::SimdVec3 &inv_i_a_r_cross_dir,
	const math::SimdVec3 &inv_i_b_r_cross_dir,
	float lambda) noexcept
{
	if (a_dyn) {
		a.vel -= linear_dir * (a.inv_mass * lambda);
		a.omega -= inv_i_a_r_cross_dir * lambda;
	}
	if (b_dyn) {
		b.vel += linear_dir * (b.inv_mass * lambda);
		b.omega += inv_i_b_r_cross_dir * lambda;
	}
}

void build_tangent_basis(
	const math::SimdVec3 &n,
	math::SimdVec3 &out_t1,
	math::SimdVec3 &out_t2) noexcept
{
	out_t1 = n.perpendicular();
	out_t2 = math::SimdVec3::cross(n, out_t1).normalized_or(math::SimdVec3::unit_z());
}

} // namespace

void ContactSolver::update_world_inv_inertia(matter::LocalSolverBody &body) noexcept {
	if (!body.is_dynamic()) {
		body.world_inv_inertia = math::SimdMat44::zero();
		return;
	}
	const math::SimdMat44 rot = math::SimdMat44::from_quat(body.rot);
	const math::SimdVec3 d = body.inv_inertia_diag;
	const math::SimdVec4 c0 = (math::SimdVec3(rot.c[0]) * d.x()).to_vec4(0.0f);
	const math::SimdVec4 c1 = (math::SimdVec3(rot.c[1]) * d.y()).to_vec4(0.0f);
	const math::SimdVec4 c2 = (math::SimdVec3(rot.c[2]) * d.z()).to_vec4(0.0f);
	const math::SimdMat44 scaled(c0, c1, c2, math::SimdVec4(0.0f, 0.0f, 0.0f, 1.0f));
	body.world_inv_inertia = scaled * rot.transposed_3x3();
}

void ContactSolver::compile(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const spatial::ContactManifold> manifolds,
	std::vector<CompiledContactConstraint> &out_compiled,
	const matter::SpacePos &island_origin,
	const ContactSolverConfig &config) const noexcept
{
	out_compiled.clear();
	out_compiled.reserve(manifolds.size());

	const uint32_t body_count = static_cast<uint32_t>(bodies.size());
	const uint32_t manifold_count = static_cast<uint32_t>(manifolds.size());

	for (uint32_t mi = 0u; mi < manifold_count; ++mi) {
		const spatial::ContactManifold &m = manifolds[mi];
		if (m.point_count == 0u || m.slot_a >= body_count || m.slot_b >= body_count) {
			continue;
		}
		if (m.slot_a == m.slot_b) {
			continue;
		}

		const matter::LocalSolverBody &ba = bodies[m.slot_a];
		const matter::LocalSolverBody &bb = bodies[m.slot_b];
		const bool a_dyn = ba.is_dynamic();
		const bool b_dyn = bb.is_dynamic();
		if (!a_dyn && !b_dyn) {
			continue;
		}

		const uint32_t count = std::min(m.point_count, CompiledContactConstraint::kMaxPoints);
		const math::SimdVec3 n = m.normal.normalized_or(math::SimdVec3::unit_y());
		const math::SimdVec3 base_offset = (m.base_origin - island_origin).to_vec3f();

		CompiledContactConstraint c{};
		c.manifold_index = mi;
		c.local_a = m.slot_a;
		c.local_b = m.slot_b;
		c.point_count = count;
		c.normal = n;
		build_tangent_basis(n, c.tangent1, c.tangent2);
		c.friction_static = std::max(0.0f, m.friction_static);
		c.friction_kinetic = std::max(0.0f, m.friction_kinetic);
		c.restitution = std::clamp(m.restitution, 0.0f, 1.0f);
		c.restitution_threshold = std::max(0.0f, config.restitution_velocity_threshold);
		c.a_dynamic = a_dyn ? 1u : 0u;
		c.b_dynamic = b_dyn ? 1u : 0u;

		const float inv_mass_sum = (a_dyn ? ba.inv_mass : 0.0f) + (b_dyn ? bb.inv_mass : 0.0f);
		const math::SimdQuat inv_rot_a = ba.rot.conjugate();
		const math::SimdQuat inv_rot_b = bb.rot.conjugate();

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
			const math::SimdVec3 ra_n = math::SimdVec3::cross(ra, n);
			const math::SimdVec3 rb_n = math::SimdVec3::cross(rb, n);
			const math::SimdVec3 inv_i_a_rn = a_dyn ? apply_world_inv_inertia(ba, ra_n) : math::SimdVec3::zero();
			const math::SimdVec3 inv_i_b_rn = b_dyn ? apply_world_inv_inertia(bb, rb_n) : math::SimdVec3::zero();

			const float k_n = inv_mass_sum
				+ (a_dyn ? math::SimdVec3::dot(inv_i_a_rn, ra_n) : 0.0f)
				+ (b_dyn ? math::SimdVec3::dot(inv_i_b_rn, rb_n) : 0.0f);

			const math::SimdVec3 v_rel = point_velocity(bb, rb) - point_velocity(ba, ra);
			const float vn = math::SimdVec3::dot(v_rel, n);
			const float rest_bias =
				(vn < -c.restitution_threshold && c.restitution > 0.0f)
					? (-c.restitution * vn)
					: 0.0f;

			CompiledContactPoint &dst = c.points[i];
			dst.r_a = ra;
			dst.r_b = rb;
			dst.r_a_local = inv_rot_a.rotate(ra);
			dst.r_b_local = inv_rot_b.rotate(rb);
			dst.r_a_cross_n = ra_n;
			dst.r_b_cross_n = rb_n;
			dst.inv_i_a_rn = inv_i_a_rn;
			dst.inv_i_b_rn = inv_i_b_rn;
			dst.inv_k_n = (k_n > kMinEffectiveMass) ? (1.0f / k_n) : 0.0f;
			dst.restitution_bias = rest_bias;
			dst.normal_impulse = std::max(0.0f, src.normal_impulse);
			dst.initial_vn = vn;
			// Preserve explicit penetration even if synthetic contacts collapse local_a == local_b.
			dst.pen_offset = src.penetration - math::SimdVec3::dot(pa - pb, n);

			anchor_a_acc += ra;
			anchor_b_acc += rb;
			mid_pt_acc += pm;
			warm_t1_sum += src.tangent1_impulse;
			warm_t2_sum += src.tangent2_impulse;
		}

		const float inv_count = 1.0f / static_cast<float>(count);
		c.friction_anchor_a = anchor_a_acc * inv_count;
		c.friction_anchor_b = anchor_b_acc * inv_count;
		c.friction_point = mid_pt_acc * inv_count;
		c.tangent1_impulse = warm_t1_sum;
		c.tangent2_impulse = warm_t2_sum;

		float max_radius = 0.0f;
		for (uint32_t i = 0u; i < count; ++i) {
			max_radius = std::max(max_radius, (world_pts[i] - c.friction_point).length());
		}
		c.twist_radius = max_radius;
		c.footprint_radius = std::max(0.1f, max_radius);

		// Precompute exact 2x2 tangent effective mass inverse at the shared manifold anchor.
		c.ra_cross_t1 = math::SimdVec3::cross(c.friction_anchor_a, c.tangent1);
		c.rb_cross_t1 = math::SimdVec3::cross(c.friction_anchor_b, c.tangent1);
		c.ra_cross_t2 = math::SimdVec3::cross(c.friction_anchor_a, c.tangent2);
		c.rb_cross_t2 = math::SimdVec3::cross(c.friction_anchor_b, c.tangent2);

		c.inv_i_a_rt1 = a_dyn ? apply_world_inv_inertia(ba, c.ra_cross_t1) : math::SimdVec3::zero();
		c.inv_i_b_rt1 = b_dyn ? apply_world_inv_inertia(bb, c.rb_cross_t1) : math::SimdVec3::zero();
		c.inv_i_a_rt2 = a_dyn ? apply_world_inv_inertia(ba, c.ra_cross_t2) : math::SimdVec3::zero();
		c.inv_i_b_rt2 = b_dyn ? apply_world_inv_inertia(bb, c.rb_cross_t2) : math::SimdVec3::zero();

		const float k00 = inv_mass_sum
			+ (a_dyn ? math::SimdVec3::dot(c.inv_i_a_rt1, c.ra_cross_t1) : 0.0f)
			+ (b_dyn ? math::SimdVec3::dot(c.inv_i_b_rt1, c.rb_cross_t1) : 0.0f);
		const float k11 = inv_mass_sum
			+ (a_dyn ? math::SimdVec3::dot(c.inv_i_a_rt2, c.ra_cross_t2) : 0.0f)
			+ (b_dyn ? math::SimdVec3::dot(c.inv_i_b_rt2, c.rb_cross_t2) : 0.0f);
		const float k01 =
			(a_dyn ? math::SimdVec3::dot(c.inv_i_a_rt1, c.ra_cross_t2) : 0.0f)
			+ (b_dyn ? math::SimdVec3::dot(c.inv_i_b_rt1, c.rb_cross_t2) : 0.0f);

		const float det = k00 * k11 - k01 * k01;
		if (det > kMinDeterminant) {
			const float inv_det = 1.0f / det;
			c.k_t_inv_00 = k11 * inv_det;
			c.k_t_inv_01 = -k01 * inv_det;
			c.k_t_inv_11 = k00 * inv_det;
		} else {
			c.k_t_inv_00 = (k00 > kMinEffectiveMass) ? (1.0f / k00) : 0.0f;
			c.k_t_inv_01 = 0.0f;
			c.k_t_inv_11 = (k11 > kMinEffectiveMass) ? (1.0f / k11) : 0.0f;
		}

		// Optional twist friction effective mass around manifold normal.
		if (config.twist_friction_scale > 0.0f && c.twist_radius > 1e-4f) {
			c.inv_i_a_n = a_dyn ? apply_world_inv_inertia(ba, n) : math::SimdVec3::zero();
			c.inv_i_b_n = b_dyn ? apply_world_inv_inertia(bb, n) : math::SimdVec3::zero();
			const float k_twist =
				(a_dyn ? math::SimdVec3::dot(c.inv_i_a_n, n) : 0.0f)
				+ (b_dyn ? math::SimdVec3::dot(c.inv_i_b_n, n) : 0.0f);
			c.inv_k_twist = (k_twist > kMinEffectiveMass) ? (1.0f / k_twist) : 0.0f;
			c.twist_radius *= config.twist_friction_scale;
		}

		out_compiled.push_back(c);
	}
}

void ContactSolver::warm_start(
	std::span<matter::LocalSolverBody> bodies,
	std::span<const CompiledContactConstraint> compiled) const noexcept
{
	for (const CompiledContactConstraint &c : compiled) {
		matter::LocalSolverBody &ba = bodies[c.local_a];
		matter::LocalSolverBody &bb = bodies[c.local_b];
		const bool a_dyn = c.a_dynamic != 0u;
		const bool b_dyn = c.b_dynamic != 0u;

		for (uint32_t i = 0u; i < c.point_count; ++i) {
			const CompiledContactPoint &pt = c.points[i];
			if (pt.normal_impulse != 0.0f) {
				apply_impulse_pair(
					ba, bb, a_dyn, b_dyn,
					c.normal, pt.inv_i_a_rn, pt.inv_i_b_rn,
					pt.normal_impulse);
			}
		}

		if (c.tangent1_impulse != 0.0f) {
			apply_impulse_pair(
				ba, bb, a_dyn, b_dyn,
				c.tangent1, c.inv_i_a_rt1, c.inv_i_b_rt1,
				c.tangent1_impulse);
		}
		if (c.tangent2_impulse != 0.0f) {
			apply_impulse_pair(
				ba, bb, a_dyn, b_dyn,
				c.tangent2, c.inv_i_a_rt2, c.inv_i_b_rt2,
				c.tangent2_impulse);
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

	// 1. Unilateral normal impulse constraints (lambda_n >= 0, CNT-03).
	float sum_lambda_n = 0.0f;
	for (uint32_t i = 0u; i < c.point_count; ++i) {
		CompiledContactPoint &pt = c.points[i];
		const math::SimdVec3 v_rel = point_velocity(bb, pt.r_b) - point_velocity(ba, pt.r_a);
		const float vn = math::SimdVec3::dot(v_rel, c.normal);
		const float delta_n = (pt.restitution_bias - vn) * pt.inv_k_n;
		const float old_n = pt.normal_impulse;
		const float new_n = std::max(0.0f, old_n + delta_n);
		const float applied_n = new_n - old_n;
		pt.normal_impulse = new_n;
		sum_lambda_n += new_n;

		if (applied_n != 0.0f) {
			apply_impulse_pair(
				ba, bb, a_dyn, b_dyn,
				c.normal, pt.inv_i_a_rn, pt.inv_i_b_rn,
				applied_n);
		}
	}

	if (sum_lambda_n <= 0.0f) {
		return;
	}

	// 2. Shared 2-axis isotropic Coulomb friction disk with static -> kinetic transition (CNT-09/10/12).
	if (c.friction_static > 0.0f || c.friction_kinetic > 0.0f) {
		const math::SimdVec3 v_rel =
			point_velocity(bb, c.friction_anchor_b) - point_velocity(ba, c.friction_anchor_a);
		const float vt1 = math::SimdVec3::dot(v_rel, c.tangent1);
		const float vt2 = math::SimdVec3::dot(v_rel, c.tangent2);

		const float delta_t1 = -(c.k_t_inv_00 * vt1 + c.k_t_inv_01 * vt2);
		const float delta_t2 = -(c.k_t_inv_01 * vt1 + c.k_t_inv_11 * vt2);

		const float old_t1 = c.tangent1_impulse;
		const float old_t2 = c.tangent2_impulse;
		float new_t1 = old_t1 + delta_t1;
		float new_t2 = old_t2 + delta_t2;

		const float mag_sq = new_t1 * new_t1 + new_t2 * new_t2;
		const float static_limit = c.friction_static * sum_lambda_n;
		if (mag_sq > static_limit * static_limit) {
			const float kinetic_limit = c.friction_kinetic * sum_lambda_n;
			const float mag = std::sqrt(mag_sq);
			const float scale = (mag > 1e-12f) ? (kinetic_limit / mag) : 0.0f;
			new_t1 *= scale;
			new_t2 *= scale;
		}

		const float applied_t1 = new_t1 - old_t1;
		const float applied_t2 = new_t2 - old_t2;
		c.tangent1_impulse = new_t1;
		c.tangent2_impulse = new_t2;

		if (applied_t1 != 0.0f) {
			apply_impulse_pair(
				ba, bb, a_dyn, b_dyn,
				c.tangent1, c.inv_i_a_rt1, c.inv_i_b_rt1,
				applied_t1);
		}
		if (applied_t2 != 0.0f) {
			apply_impulse_pair(
				ba, bb, a_dyn, b_dyn,
				c.tangent2, c.inv_i_a_rt2, c.inv_i_b_rt2,
				applied_t2);
		}
	}

	// 3. Optional twist friction around the manifold normal.
	if (c.inv_k_twist > 0.0f && c.friction_kinetic > 0.0f) {
		const float omega_n = math::SimdVec3::dot(bb.omega - ba.omega, c.normal);
		const float delta_tw = -omega_n * c.inv_k_twist;
		const float max_tw = c.friction_kinetic * c.twist_radius * sum_lambda_n;
		const float old_tw = c.twist_impulse;
		const float new_tw = std::clamp(old_tw + delta_tw, -max_tw, max_tw);
		const float applied_tw = new_tw - old_tw;
		c.twist_impulse = new_tw;

		if (applied_tw != 0.0f) {
			if (a_dyn) {
				ba.omega -= c.inv_i_a_n * applied_tw;
			}
			if (b_dyn) {
				bb.omega += c.inv_i_b_n * applied_tw;
			}
		}
	}
}

void ContactSolver::solve_velocity(
	std::span<matter::LocalSolverBody> bodies,
	std::span<CompiledContactConstraint> compiled,
	uint32_t iterations,
	LargeIslandSplitter *splitter,
	substrate::JobScheduler *scheduler,
	uint32_t parallel_threshold) noexcept
{
	const uint32_t count = static_cast<uint32_t>(compiled.size());
	if (count == 0u || iterations == 0u) {
		return;
	}

	if (scheduler == nullptr || count < parallel_threshold) {
		for (uint32_t iter = 0u; iter < iterations; ++iter) {
			for (uint32_t i = 0u; i < count; ++i) {
				solve_constraint_velocity(bodies, compiled[i]);
			}
		}
		return;
	}

	LargeIslandSplitter &active_splitter = (splitter != nullptr) ? *splitter : m_internal_splitter;
	m_edge_scratch.resize(count);
	for (uint32_t i = 0u; i < count; ++i) {
		m_edge_scratch[i] = LargeIslandSplitter::EdgeRef{compiled[i].local_a, compiled[i].local_b};
	}
	active_splitter.split(bodies, m_edge_scratch);

	const std::span<const LargeIslandSplitter::BatchRange> batches = active_splitter.parallel_batches();
	const LargeIslandSplitter::BatchRange serial = active_splitter.serial_batch();
	const std::span<const uint32_t> order = active_splitter.reordered_indices();

	for (uint32_t iter = 0u; iter < iterations; ++iter) {
		for (const LargeIslandSplitter::BatchRange &batch : batches) {
			if (batch.count == 0u) {
				continue;
			}
			if (batch.count < 32u) {
				for (uint32_t k = 0u; k < batch.count; ++k) {
					solve_constraint_velocity(bodies, compiled[order[batch.start + k]]);
				}
			} else {
				scheduler->parallel_for(
					batch.count,
					0u,
					[&](uint32_t begin, uint32_t end) noexcept {
						for (uint32_t k = begin; k < end; ++k) {
							solve_constraint_velocity(bodies, compiled[order[batch.start + k]]);
						}
					},
					substrate::JobTier::Performance);
			}
		}

		for (uint32_t k = 0u; k < serial.count; ++k) {
			solve_constraint_velocity(bodies, compiled[order[serial.start + k]]);
		}
	}
}

void ContactSolver::solve_position(
	std::span<matter::LocalSolverBody> bodies,
	std::span<const CompiledContactConstraint> compiled,
	uint32_t iterations,
	float penetration_slop,
	float baumgarte,
	float max_corr) const noexcept
{
	if (compiled.empty() || iterations == 0u || max_corr <= 0.0f || baumgarte <= 0.0f) {
		return;
	}

	const float slop = std::max(0.0f, penetration_slop);
	const float gain = std::clamp(baumgarte, 0.0f, 1.0f);

	for (uint32_t iter = 0u; iter < iterations; ++iter) {
		for (const CompiledContactConstraint &c : compiled) {
			matter::LocalSolverBody &ba = bodies[c.local_a];
			matter::LocalSolverBody &bb = bodies[c.local_b];
			const bool a_dyn = c.a_dynamic != 0u;
			const bool b_dyn = c.b_dynamic != 0u;
			const float inv_mass_sum = (a_dyn ? ba.inv_mass : 0.0f) + (b_dyn ? bb.inv_mass : 0.0f);

			for (uint32_t i = 0u; i < c.point_count; ++i) {
				const CompiledContactPoint &pt = c.points[i];
				const math::SimdVec3 ra = ba.rot.rotate(pt.r_a_local);
				const math::SimdVec3 rb = bb.rot.rotate(pt.r_b_local);
				const math::SimdVec3 pa = ba.pos + ra;
				const math::SimdVec3 pb = bb.pos + rb;

				const float penetration = math::SimdVec3::dot(pa - pb, c.normal) + pt.pen_offset;
				const float excess = penetration - slop;
				if (excess <= 0.0f) {
					continue;
				}

				const math::SimdVec3 ra_n = math::SimdVec3::cross(ra, c.normal);
				const math::SimdVec3 rb_n = math::SimdVec3::cross(rb, c.normal);
				const math::SimdVec3 inv_i_a_rn = a_dyn ? apply_world_inv_inertia(ba, ra_n) : math::SimdVec3::zero();
				const math::SimdVec3 inv_i_b_rn = b_dyn ? apply_world_inv_inertia(bb, rb_n) : math::SimdVec3::zero();

				const float k_n = inv_mass_sum
					+ (a_dyn ? math::SimdVec3::dot(inv_i_a_rn, ra_n) : 0.0f)
					+ (b_dyn ? math::SimdVec3::dot(inv_i_b_rn, rb_n) : 0.0f);
				if (k_n <= kMinEffectiveMass) {
					continue;
				}

				const float steering = std::min(excess * gain, max_corr);
				const float lambda_p = steering / k_n;

				if (a_dyn) {
					ba.pos -= c.normal * (ba.inv_mass * lambda_p);
					const math::SimdVec3 dtheta_a = -inv_i_a_rn * lambda_p;
					if (dtheta_a.length_sq() > 1e-12f) {
						ba.rot = (math::SimdQuat::from_rotation_vector(dtheta_a) * ba.rot).normalized_or_identity();
					}
				}
				if (b_dyn) {
					bb.pos += c.normal * (bb.inv_mass * lambda_p);
					const math::SimdVec3 dtheta_b = inv_i_b_rn * lambda_p;
					if (dtheta_b.length_sq() > 1e-12f) {
						bb.rot = (math::SimdQuat::from_rotation_vector(dtheta_b) * bb.rot).normalized_or_identity();
					}
				}
			}
		}
	}
}

void ContactSolver::write_back_impulses_and_impacts(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<spatial::ContactManifold> manifolds,
	std::span<const CompiledContactConstraint> compiled,
	float impact_energy_threshold,
	std::vector<matter::ImpactEvent> &out_impacts,
	const matter::SpacePos &island_origin) const noexcept
{
	const uint32_t manifold_count = static_cast<uint32_t>(manifolds.size());
	const uint32_t body_count = static_cast<uint32_t>(bodies.size());

	for (const CompiledContactConstraint &c : compiled) {
		if (c.manifold_index >= manifold_count) {
			continue;
		}
		spatial::ContactManifold &m = manifolds[c.manifold_index];
		const uint32_t count = std::min(c.point_count, m.point_count);
		if (count == 0u) {
			continue;
		}

		const float inv_count = 1.0f / static_cast<float>(count);
		const float t1_share = c.tangent1_impulse * inv_count;
		const float t2_share = c.tangent2_impulse * inv_count;

		float total_normal_impulse = 0.0f;
		float max_approach_vn = 0.0f;

		for (uint32_t i = 0u; i < count; ++i) {
			const CompiledContactPoint &pt = c.points[i];
			m.points[i].normal_impulse = pt.normal_impulse;
			m.points[i].tangent1_impulse = t1_share;
			m.points[i].tangent2_impulse = t2_share;
			total_normal_impulse += pt.normal_impulse;
			max_approach_vn = std::max(max_approach_vn, -pt.initial_vn);
		}

		if (total_normal_impulse <= 0.0f || max_approach_vn <= 0.0f) {
			continue;
		}

		const float eff_e = (max_approach_vn > c.restitution_threshold) ? c.restitution : 0.0f;
		const float impact_ke = 0.5f * (total_normal_impulse / (1.0f + eff_e)) * max_approach_vn;
		if (impact_ke <= impact_energy_threshold) {
			continue;
		}

		const uint32_t slot_a = (c.local_a < body_count && bodies[c.local_a].body_slot != kInvalidIndex)
			? bodies[c.local_a].body_slot
			: c.local_a;
		const uint32_t slot_b = (c.local_b < body_count && bodies[c.local_b].body_slot != kInvalidIndex)
			? bodies[c.local_b].body_slot
			: c.local_b;

		const bool b_is_impactor = (c.a_dynamic == 0u && c.b_dynamic != 0u);
		matter::ImpactEvent ev{};
		ev.world_point = island_origin.translated(math::SimdDVec3::from_vec3f(c.friction_point));
		ev.normal = b_is_impactor ? c.normal : -c.normal;
		ev.normal_impulse = total_normal_impulse;
		ev.kinetic_energy = impact_ke;
		ev.footprint_radius = c.footprint_radius;
		ev.impactor_slot = b_is_impactor ? slot_b : slot_a;
		ev.terrain_slot = b_is_impactor ? slot_a : slot_b;
		out_impacts.push_back(ev);
	}
}

} // namespace boil::rigid

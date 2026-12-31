// Boil Physics Engine — Layer 6 Unified Multi-Physics Step Pipeline Implementation
// SPDX-License-Identifier: MIT

#include "L6_world/step_pipeline.hpp"

#include "L6_world/ccd_stage.hpp"
#include "L6_world/domain_stage.hpp"
#include "L6_world/frame_integration_stage.hpp"
#include "L6_world/relative_frame_projector.hpp"

#include <algorithm>
#include <cmath>
#include <span>

namespace boil::world {

namespace {

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_linear_dof(math::SimdDVec3 v, uint8_t dof) noexcept {
	return math::SimdDVec3((dof & matter::kDofTx) ? v.x() : 0.0, (dof & matter::kDofTy) ? v.y() : 0.0, (dof & matter::kDofTz) ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_angular_dof(math::SimdDVec3 v, uint8_t dof) noexcept {
	return math::SimdDVec3((dof & matter::kDofRx) ? v.x() : 0.0, (dof & matter::kDofRy) ? v.y() : 0.0, (dof & matter::kDofRz) ? v.z() : 0.0);
}

inline constexpr uint32_t kHashSlotThreshold = 16u;
inline constexpr uint32_t kLargeIslandContactThreshold = 256u;

[[nodiscard]] BOIL_FORCE_INLINE uint32_t hash_body_slot(uint32_t s) noexcept {
	s ^= s >> 16u; s *= 0x7FEB352Du; s ^= s >> 15u; return s;
}

void build_slot_to_local(IslandScratch &work, std::span<const matter::LocalSolverBody> lb) noexcept {
	const uint32_t n = static_cast<uint32_t>(lb.size());
	if (n <= kHashSlotThreshold) { work.slot_hash_mask = 0u; return; }
	uint32_t cap = 64u;
	while (cap < n * 2u) cap <<= 1u;
	work.slot_hash_keys.assign(cap, kInvalidIndex);
	work.slot_hash_vals.resize(cap);
	const uint32_t mask = cap - 1u;
	work.slot_hash_mask = mask;
	for (uint32_t i = 0u; i < n; ++i) {
		const uint32_t slot = lb[i].body_slot;
		uint32_t idx = hash_body_slot(slot) & mask;
		while (work.slot_hash_keys[idx] != kInvalidIndex) idx = (idx + 1u) & mask;
		work.slot_hash_keys[idx] = slot; work.slot_hash_vals[idx] = i;
	}
}

[[nodiscard]] BOIL_FORCE_INLINE uint32_t find_local_body_index(
	const IslandScratch &work, std::span<const matter::LocalSolverBody> lb, uint32_t slot) noexcept {
	if (slot == kInvalidIndex) return kInvalidIndex;
	if (work.slot_hash_mask == 0u) {
		for (uint32_t i = 0u, n = static_cast<uint32_t>(lb.size()); i < n; ++i) if (lb[i].body_slot == slot) return i;
		return kInvalidIndex;
	}
	const uint32_t mask = work.slot_hash_mask;
	for (uint32_t idx = hash_body_slot(slot) & mask;; idx = (idx + 1u) & mask) {
		const uint32_t key = work.slot_hash_keys[idx];
		if (key == slot) return work.slot_hash_vals[idx];
		if (key == kInvalidIndex) return kInvalidIndex;
	}
}

void solve_single_island(
	WorldCore &core, uint32_t island_idx, IslandScratch &work, double dt_sub,
	const substrate::AdaptiveBudget &budget, substrate::JobScheduler *inner_scheduler) noexcept {
	const matter::IslandSlice &island = core.islands.islands()[island_idx];
	const float dt_f = static_cast<float>(dt_sub);
	const uint32_t dyn_count = core.islands.dynamic_body_count(island_idx);

	work.local_bodies.resize(island.body_count); work.init_pos.resize(island.body_count);
	work.init_rot.resize(island.body_count); work.pos_deltas.resize(island.body_count);
	work.local_manifolds.resize(island.contact_count);
	work.local_constraints.resize(island.constraint_count);
	work.global_constraint_idx.resize(island.constraint_count);
	work.impacts.clear();

	const auto all_body_slots = core.islands.body_slots();
	const auto all_contact_indices = core.islands.contact_indices();
	const auto all_constraint_indices = core.islands.constraint_indices();

	// Pulley sheaves are fixed in world space, so an island with any Pulley must solve in world velocity frame (origin_vel = 0).
	matter::IslandSlice proj_island = island;
	for (uint32_t k = 0u; k < island.constraint_count; ++k) {
		const JointMeta &meta = core.joint_meta[all_constraint_indices[island.constraint_offset + k]];
		const rigid::ConstraintEntry *src = core.constraints.find(meta.handle);
		if (src != nullptr && src->desc.kind == rigid::ConstraintKind::Pulley) {
			proj_island.origin_vel = math::SimdDVec3::zero();
			break;
		}
	}

	if (!RelativeFrameProjector::project_island_to_local(
			proj_island, all_body_slots, core.bodies, all_contact_indices,
			core.scratch_manifolds.span(), work.local_bodies).ok()) return;

	const std::span<matter::LocalSolverBody> lb_span(work.local_bodies);
	for (uint32_t b = 0u; b < island.body_count; ++b) {
		work.init_pos[b] = lb_span[b].pos; work.init_rot[b] = lb_span[b].rot;
	}
	build_slot_to_local(work, lb_span);

	for (uint32_t k = 0u; k < island.contact_count; ++k) {
		spatial::ContactManifold m = core.scratch_manifolds[all_contact_indices[island.contact_offset + k]];
		m.slot_a = find_local_body_index(work, lb_span, m.slot_a);
		m.slot_b = find_local_body_index(work, lb_span, m.slot_b);
		work.local_manifolds[k] = m;
	}
	for (uint32_t k = 0u; k < island.constraint_count; ++k) {
		const uint32_t meta_idx = all_constraint_indices[island.constraint_offset + k];
		work.global_constraint_idx[k] = meta_idx;
		const JointMeta &meta = core.joint_meta[meta_idx];
		const rigid::ConstraintEntry *src = core.constraints.find(meta.handle);
		if (src == nullptr) { work.local_constraints[k] = rigid::ConstraintEntry{}; work.local_constraints[k].desc.enabled = false; continue; }
		rigid::ConstraintEntry local_e = *src;
		local_e.desc.body_a = find_local_body_index(work, lb_span, src->desc.body_a);
		local_e.desc.body_b = find_local_body_index(work, lb_span, src->desc.body_b);
		if (local_e.desc.kind == rigid::ConstraintKind::Pulley && meta.has_fixed_points) {
			local_e.desc.fixed_point_a = (meta.fixed_point_a - island.origin_pos).to_vec3f();
			local_e.desc.fixed_point_b = (meta.fixed_point_b - island.origin_pos).to_vec3f();
		}
		work.local_constraints[k] = local_e;
	}

	const std::span<spatial::ContactManifold> lm_span(work.local_manifolds);
	const std::span<rigid::ConstraintEntry> lc_span(work.local_constraints);
	rigid::ContactSolverConfig cs_cfg{};
	work.solver.compile(lb_span, lm_span, work.compiled_contacts, island.origin_pos, cs_cfg, inner_scheduler, cs_cfg.parallel_threshold);
	rigid::ConstraintSolver::setup_velocity_constraints(lb_span, lc_span, dt_f);
	work.solver.warm_start(lb_span, work.compiled_contacts);
	rigid::ConstraintSolver::warm_start(lb_span, lc_span);

	const uint32_t vel_iters = std::max(1u, budget.velocity_solver_iters);
	const uint32_t pos_iters = budget.position_solver_iters;
	const bool use_parallel = (work.compiled_contacts.size() >= cs_cfg.parallel_threshold && inner_scheduler != nullptr);
	if (use_parallel && lc_span.empty()) {
		work.solver.solve_velocity(lb_span, work.compiled_contacts, vel_iters, &work.splitter, inner_scheduler, cs_cfg.parallel_threshold);
	} else {
		for (uint32_t iter = 0u; iter < vel_iters; ++iter) {
			work.solver.solve_velocity(lb_span, work.compiled_contacts, 1u, &work.splitter, use_parallel ? inner_scheduler : nullptr, cs_cfg.parallel_threshold);
			rigid::ConstraintSolver::solve_velocity(lb_span, lc_span, 1u);
		}
	}
	if (pos_iters > 0u) {
		if (!lc_span.empty() && !work.compiled_contacts.empty()) {
			for (uint32_t iter = 0u; iter < pos_iters; ++iter) {
				rigid::ConstraintSolver::solve_position(lb_span, lc_span, 1u, 0.30f);
				work.solver.solve_position(lb_span, work.compiled_contacts, 1u, cs_cfg.penetration_slop,
					cs_cfg.position_baumgarte, cs_cfg.max_position_correction, &work.splitter, inner_scheduler, cs_cfg.parallel_threshold);
			}
		} else {
			work.solver.solve_position(lb_span, work.compiled_contacts, pos_iters, cs_cfg.penetration_slop,
				cs_cfg.position_baumgarte, cs_cfg.max_position_correction, &work.splitter, inner_scheduler, cs_cfg.parallel_threshold);
			rigid::ConstraintSolver::solve_position(lb_span, lc_span, pos_iters, 0.35f);
		}
	}

	auto body_rotations = core.bodies.rotations();
	auto body_lin_vels = core.bodies.linear_velocities();
	auto body_ang_vels = core.bodies.angular_velocities();
	const auto body_inv_inertias = core.bodies.inv_inertia_diags();
	const auto body_dofs = core.bodies.dof_masks();
	const auto body_mtypes = core.bodies.motion_types();
	const auto staged_deltas = core.scratch_pos_deltas.span();
	const auto staged_flags = core.scratch_has_pos_delta.span();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	for (uint32_t b = 0u; b < dyn_count; ++b) {
		const matter::LocalSolverBody &local = lb_span[b];
		const uint32_t slot = local.body_slot;
		if (slot >= core.bodies.size() || body_mtypes[slot] != kDynamic) continue;
		const uint8_t dof = body_dofs[slot];
		const math::SimdVec3 dv_f32 = local.vel - (body_lin_vels[slot] - proj_island.origin_vel).to_vec3f();
		const math::SimdVec3 dw_f32 = local.omega - body_ang_vels[slot].to_vec3f();
		const math::SimdDVec3 new_vel = mask_linear_dof(dv_f32.length_sq() > 0.0f ? (body_lin_vels[slot] + math::SimdDVec3::from_vec3f(dv_f32)) : body_lin_vels[slot], dof);
		const math::SimdDVec3 new_omega = mask_angular_dof(dw_f32.length_sq() > 0.0f ? (body_ang_vels[slot] + math::SimdDVec3::from_vec3f(dw_f32)) : body_ang_vels[slot], dof);
		const math::SimdVec3 pos_corr_f32 = local.pos - work.init_pos[b];
		work.pos_deltas[b] = local.vel * dt_f + pos_corr_f32;
		body_lin_vels[slot] = new_vel;
		body_ang_vels[slot] = new_omega;
		if (slot < staged_deltas.size() && slot < staged_flags.size()) {
			staged_deltas[slot] = mask_linear_dof(new_vel * dt_sub + math::SimdDVec3::from_vec3f(pos_corr_f32), dof);
			staged_flags[slot] = 1u;
		}
		integrate_rotation_conserving_angular_momentum(body_rotations[slot], body_ang_vels[slot], body_inv_inertias[slot], dof, dt_sub);
		const math::SimdQuat drot = local.rot * work.init_rot[b].conjugate();
		if (1.0f - std::abs(drot.w()) > 1.0e-9f) body_rotations[slot] = (math::DQuat::from_quat_f32(drot) * body_rotations[slot]).normalized();
	}

	work.solver.write_back_impulses_and_impacts(lb_span, lm_span, work.compiled_contacts, 10.0f, work.impacts, island.origin_pos);
	auto store_contact = [&](uint32_t k) noexcept {
		const uint32_t m_idx = all_contact_indices[island.contact_offset + k];
		const spatial::ContactManifold &orig = core.scratch_manifolds[m_idx];
		spatial::ContactManifold &lm = work.local_manifolds[k];
		lm.slot_a = orig.slot_a; lm.slot_b = orig.slot_b;
		core.scratch_manifolds[m_idx] = lm;
		(void)core.manifold_cache.store_impulses_fast(lm);
	};
	if (island.contact_count >= kLargeIslandContactThreshold && inner_scheduler != nullptr) {
		inner_scheduler->parallel_for(island.contact_count, 64u, [&](uint32_t begin, uint32_t end) noexcept {
			for (uint32_t k = begin; k < end; ++k) store_contact(k);
		}, substrate::JobTier::Performance);
	} else {
		for (uint32_t k = 0u; k < island.contact_count; ++k) store_contact(k);
	}
	for (uint32_t k = 0u; k < island.constraint_count; ++k) {
		const JointMeta &meta = core.joint_meta[work.global_constraint_idx[k]];
		if (rigid::ConstraintEntry *dst = core.constraints.find(meta.handle)) {
			const uint32_t oa = dst->desc.body_a, ob = dst->desc.body_b;
			const math::SimdVec3 ofa = dst->desc.fixed_point_a, ofb = dst->desc.fixed_point_b;
			*dst = work.local_constraints[k];
			dst->desc.body_a = oa; dst->desc.body_b = ob;
			dst->desc.fixed_point_a = ofa; dst->desc.fixed_point_b = ofb;
		}
	}
}

void solve_ground_anchored_joints(WorldCore &core, double dt_sub, const substrate::AdaptiveBudget &budget) noexcept {
	if (core.scratch_ground_joints.empty()) return;
	const float dt_f = static_cast<float>(dt_sub);
	const uint32_t vel_iters = std::max(1u, budget.velocity_solver_iters);
	const uint32_t pos_iters = budget.position_solver_iters;
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	for (const uint32_t meta_idx : core.scratch_ground_joints.span()) {
		const JointMeta &meta = core.joint_meta[meta_idx];
		rigid::ConstraintEntry *entry = core.constraints.find(meta.handle);
		if (entry == nullptr || !entry->desc.enabled || entry->reaction.broken) continue;
		const bool a_ground = (entry->desc.body_a == kInvalidIndex);
		const uint32_t dyn_slot = a_ground ? entry->desc.body_b : entry->desc.body_a;
		if (dyn_slot >= core.bodies.size() || core.bodies.motion_types()[dyn_slot] != kDynamic ||
		    core.bodies.active_flags()[dyn_slot] == 0u) continue;
		const matter::SpacePos origin = core.bodies.positions()[dyn_slot];
		matter::LocalSolverBody local = RelativeFrameProjector::project_body(dyn_slot, core.bodies, origin, math::SimdDVec3::zero());
		const math::SimdVec3 init_pos = local.pos;
		const math::SimdQuat init_rot = local.rot;

		const uint32_t oa = entry->desc.body_a, ob = entry->desc.body_b;
		const math::SimdVec3 ogp = entry->desc.ground_pos, ofa = entry->desc.fixed_point_a, ofb = entry->desc.fixed_point_b;
		const math::SimdQuat ogr = entry->desc.ground_rot;
		const matter::SpacePos ground_world = meta.has_world_anchor ? meta.world_anchor : matter::SpacePos::origin();
		entry->desc.ground_pos = (ground_world - origin).to_vec3f();
		entry->desc.ground_rot = math::SimdQuat::identity();
		if (entry->desc.kind == rigid::ConstraintKind::Pulley && meta.has_fixed_points) {
			entry->desc.fixed_point_a = (meta.fixed_point_a - origin).to_vec3f();
			entry->desc.fixed_point_b = (meta.fixed_point_b - origin).to_vec3f();
		}
		entry->desc.body_a = a_ground ? kInvalidIndex : 0u;
		entry->desc.body_b = a_ground ? 0u : kInvalidIndex;

		std::span<matter::LocalSolverBody> b_span(&local, 1u);
		std::span<rigid::ConstraintEntry> c_span(entry, 1u);
		rigid::ConstraintSolver::setup_velocity_constraints(b_span, c_span, dt_f);
		rigid::ConstraintSolver::warm_start(b_span, c_span);
		rigid::ConstraintSolver::solve_velocity(b_span, c_span, vel_iters);
		if (pos_iters > 0u) rigid::ConstraintSolver::solve_position(b_span, c_span, pos_iters, 0.35f);

		entry->desc.body_a = oa; entry->desc.body_b = ob;
		entry->desc.ground_pos = ogp; entry->desc.ground_rot = ogr;
		entry->desc.fixed_point_a = ofa; entry->desc.fixed_point_b = ofb;

		const uint8_t dof = core.bodies.dof_masks()[dyn_slot];
		if (dyn_slot < core.scratch_free_body_flags.size()) core.scratch_free_body_flags[dyn_slot] = 0u;
		const math::SimdDVec3 old_vel = core.bodies.linear_velocities()[dyn_slot];
		const math::SimdDVec3 old_omega = core.bodies.angular_velocities()[dyn_slot];
		const math::SimdVec3 dv_f32 = local.vel - old_vel.to_vec3f();
		const math::SimdVec3 dw_f32 = local.omega - old_omega.to_vec3f();
		const math::SimdDVec3 new_vel = mask_linear_dof(dv_f32.length_sq() > 0.0f ? (old_vel + math::SimdDVec3::from_vec3f(dv_f32)) : old_vel, dof);
		const math::SimdDVec3 pos_corr = mask_linear_dof(math::SimdDVec3::from_vec3f(local.pos - init_pos), dof);
		core.bodies.linear_velocities()[dyn_slot] = new_vel;
		core.bodies.angular_velocities()[dyn_slot] = mask_angular_dof(dw_f32.length_sq() > 0.0f ? (old_omega + math::SimdDVec3::from_vec3f(dw_f32)) : old_omega, dof);
		if (dyn_slot < core.scratch_pos_deltas.size() && dyn_slot < core.scratch_has_pos_delta.size()) {
			const math::SimdDVec3 prev_corr = (core.scratch_has_pos_delta[dyn_slot] != 0u)
				? (core.scratch_pos_deltas[dyn_slot] - old_vel * dt_sub) : math::SimdDVec3::zero();
			core.scratch_pos_deltas[dyn_slot] = mask_linear_dof(new_vel * dt_sub + prev_corr + pos_corr, dof);
			core.scratch_has_pos_delta[dyn_slot] = 1u;
		} else {
			core.bodies.positions()[dyn_slot].advance(pos_corr);
		}
		const math::SimdQuat drot = local.rot * init_rot.conjugate();
		if (1.0f - std::abs(drot.w()) > 1.0e-9f) {
			core.bodies.rotations()[dyn_slot] = (math::DQuat::from_quat_f32(drot) * core.bodies.rotations()[dyn_slot]).normalized();
		}
	}
}

void update_post_solve_island_sleep(WorldCore &core, float dt_sub_f) noexcept {
	const IslandBuildConfig &cfg = core.island_config;
	if (!cfg.allow_sleep || !std::isfinite(dt_sub_f) || dt_sub_f <= 0.0f) return;
	const double lin_sq = static_cast<double>(cfg.sleep_linear_threshold) * cfg.sleep_linear_threshold;
	const double ang_sq = static_cast<double>(cfg.sleep_angular_threshold) * cfg.sleep_angular_threshold;
	const auto positions = core.bodies.positions();
	const auto lin_vels = core.bodies.linear_velocities();
	const auto ang_vels = core.bodies.angular_velocities();
	const auto inv_masses = core.bodies.inv_masses();
	const auto mtypes = core.bodies.motion_types();
	auto sleep_timers = core.bodies.sleep_timers();
	auto island_ids = core.bodies.island_ids();
	const auto all_slots = core.islands.body_slots();
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static);
	const uint8_t kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);
	bool any_slept = false;

	for (uint32_t ii = 0u; ii < static_cast<uint32_t>(core.islands.islands().size()); ++ii) {
		const matter::IslandSlice &isl = core.islands.islands()[ii];
		if (isl.sleeping) continue;
		const uint32_t dyn_count = core.islands.dynamic_body_count(ii);
		if (dyn_count == 0u) continue;
		bool has_ground_joint = false;
		if (!core.scratch_ground_joints.empty()) {
			const auto gj_flags = core.scratch_ground_joint_flags.span();
			for (uint32_t k = 0u; k < dyn_count && !has_ground_joint; ++k) {
				const uint32_t s = all_slots[isl.body_offset + k];
				if (s < gj_flags.size() && gj_flags[s] != 0u) has_ground_joint = true;
			}
		}
		if (!cfg.allow_free_body_sleep && !has_ground_joint && isl.contact_count == 0u && isl.constraint_count == 0u) {
			for (uint32_t k = 0u; k < dyn_count; ++k) sleep_timers[all_slots[isl.body_offset + k]] = 0.0f;
			continue;
		}
		math::SimdDVec3 sum_p = math::SimdDVec3::zero(), sum_v = math::SimdDVec3::zero();
		double sum_m = 0.0;
		for (uint32_t k = 0u; k < dyn_count; ++k) {
			const uint32_t s = all_slots[isl.body_offset + k];
			sum_v += lin_vels[s];
			const double im = static_cast<double>(inv_masses[s]);
			if (im > 0.0) { const double m = 1.0 / im; sum_p += lin_vels[s] * m; sum_m += m; }
		}
		const math::SimdDVec3 post_ov = (sum_m > 0.0) ? (sum_p / sum_m) : (sum_v / static_cast<double>(dyn_count));
		const uint32_t non_dyn_count = isl.body_count - dyn_count, non_dyn_begin = isl.body_offset + dyn_count;
		if (non_dyn_count == 0u && post_ov.length_sq() > lin_sq) {
			for (uint32_t k = 0u; k < dyn_count; ++k) sleep_timers[all_slots[isl.body_offset + k]] = 0.0f;
			continue;
		}
		bool all_quiet = true;
		for (uint32_t k = 0u; k < dyn_count && all_quiet; ++k) {
			const uint32_t s = all_slots[isl.body_offset + k];
			const math::SimdDVec3 v = lin_vels[s], w = ang_vels[s];
			if ((v - post_ov).length_sq() > lin_sq || w.length_sq() > ang_sq) { all_quiet = false; break; }
			for (uint32_t j = 0u; j < non_dyn_count; ++j) {
				const uint32_t nd = all_slots[non_dyn_begin + j];
				if (mtypes[nd] == kStatic) {
					if (v.length_sq() > lin_sq || w.length_sq() > ang_sq) { all_quiet = false; break; }
				} else if (mtypes[nd] == kKinematic) {
					const math::SimdDVec3 ref_v = lin_vels[nd] + math::SimdDVec3::cross(ang_vels[nd], positions[s] - positions[nd]);
					if ((v - ref_v).length_sq() > lin_sq || (w - ang_vels[nd]).length_sq() > ang_sq) { all_quiet = false; break; }
				}
			}
		}
		if (!all_quiet) {
			for (uint32_t k = 0u; k < dyn_count; ++k) sleep_timers[all_slots[isl.body_offset + k]] = 0.0f;
			continue;
		}
		float min_t = cfg.time_before_sleep + 1.0f;
		for (uint32_t k = 0u; k < dyn_count; ++k) {
			const uint32_t s = all_slots[isl.body_offset + k];
			sleep_timers[s] += dt_sub_f;
			min_t = std::min(min_t, sleep_timers[s]);
		}
		if (min_t >= cfg.time_before_sleep) {
			for (uint32_t k = 0u; k < dyn_count; ++k) {
				const uint32_t s = all_slots[isl.body_offset + k];
				sleep_timers[s] = 0.0f; island_ids[s] = kInvalidIndex;
				sync_single_body_bounds(core, s);
				(void)core.bodies.deactivate(core.bodies.handle_at_slot(s));
			}
			any_slept = true;
		}
	}
	if (any_slept) core.broadphase.optimize();
}

} // namespace

Result<void> run_step(WorldCore &core, double dt, uint32_t substeps) noexcept {
	if (!std::isfinite(dt) || dt < 0.0 || substeps == 0u) return ErrorCode::InvalidArgument;
	if (dt == 0.0) return Result<void>::success();

	core.telemetry.begin_step();
	const double dt_sub = dt / static_cast<double>(substeps);
	const float dt_sub_f = static_cast<float>(dt_sub);
	substrate::AdaptiveBudget last_budget{};
	core.user_wrenches_snapshotted = false;
	if (substeps > 1u) snapshot_user_wrenches(core);

	for (uint32_t sub = 0u; sub < substeps; ++sub) {
		last_budget = core.thermal.evaluate_budget(to_power_mode(core.power_profile), core.gpu_render_active);
		core.telemetry.set_thermal_state(to_thermal_state(last_budget.thermal_level));
		core.telemetry.set_low_power_mode(last_budget.low_power_mode);

		(void)core.frames.advance_frames(dt_sub);
		sync_frame_attached_bodies(core);
		pre_integrate_and_kick_verlet(core, dt_sub);

		{
			core::ScopedTimer timer(core.telemetry, core::StepPhase::Broadphase);
			core.broadphase.find_overlapping_pairs(core.bodies, core.scratch_pairs, &core.scheduler);
		}
		{
			core::ScopedTimer timer(core.telemetry, core::StepPhase::Narrowphase);
			core.narrowphase.collide_pairs(core.scratch_pairs.span(), core.bodies, core.shapes,
				core.materials, core.scratch_manifolds, &core.scheduler, core.scratch_np);
			const uint32_t m_count = static_cast<uint32_t>(core.scratch_manifolds.size());
			if (m_count >= 128u) {
				core.scheduler.parallel_for(m_count, 32u, [&](uint32_t begin, uint32_t end) noexcept {
					for (uint32_t i = begin; i < end; ++i) (void)core.manifold_cache.warm_start_manifold(core.scratch_manifolds[i]);
				}, substrate::JobTier::Performance);
			} else {
				for (uint32_t i = 0u; i < m_count; ++i) (void)core.manifold_cache.warm_start_manifold(core.scratch_manifolds[i]);
			}
		}

		core.scratch_edges.clear(); core.scratch_ground_joints.clear();
		for (uint32_t mi = 0u; mi < static_cast<uint32_t>(core.joint_meta.size()); ++mi) {
			const JointMeta &meta = core.joint_meta[mi];
			rigid::ConstraintEntry *e = core.constraints.find(meta.handle);
			if (e == nullptr || !e->desc.enabled || e->reaction.broken) continue;
			const uint32_t sa = meta.body_a.is_valid() ? core.bodies.slot_of(meta.body_a) : kInvalidIndex;
			const uint32_t sb = meta.body_b.is_valid() ? core.bodies.slot_of(meta.body_b) : kInvalidIndex;
			if ((meta.body_a.is_valid() && sa == kInvalidIndex) || (meta.body_b.is_valid() && sb == kInvalidIndex)) { e->desc.enabled = false; continue; }
			e->desc.body_a = sa; e->desc.body_b = sb;
			if (sa != kInvalidIndex && sb != kInvalidIndex) (void)core.scratch_edges.try_push_back(matter::ConstraintEdge{sa, sb, mi});
			else (void)core.scratch_ground_joints.try_push_back(mi);
		}

		{
			core::ScopedTimer timer(core.telemetry, core::StepPhase::Solver);
			const std::size_t body_count = core.bodies.size();
			if (core.scratch_pos_deltas.try_resize(body_count, math::SimdDVec3::zero()) != ErrorCode::Ok ||
			    core.scratch_has_pos_delta.try_resize(body_count, 0u) != ErrorCode::Ok) {
				clear_user_wrenches(core);
				return ErrorCode::OutOfMemory;
			}
			std::fill(core.scratch_has_pos_delta.begin(), core.scratch_has_pos_delta.end(), uint8_t{0u});
			if (!core.scratch_ground_joints.empty()) {
				if (core.scratch_ground_joint_flags.try_resize(body_count, 0u) != ErrorCode::Ok) {
					clear_user_wrenches(core);
					return ErrorCode::OutOfMemory;
				}
				std::fill(core.scratch_ground_joint_flags.begin(), core.scratch_ground_joint_flags.end(), uint8_t{0u});
				for (const uint32_t mi : core.scratch_ground_joints.span()) {
					const rigid::ConstraintEntry *ce = core.constraints.find(core.joint_meta[mi].handle);
					if (ce == nullptr) continue;
					if (ce->desc.body_a != kInvalidIndex && ce->desc.body_a < body_count) core.scratch_ground_joint_flags[ce->desc.body_a] = 1u;
					if (ce->desc.body_b != kInvalidIndex && ce->desc.body_b < body_count) core.scratch_ground_joint_flags[ce->desc.body_b] = 1u;
				}
			}
			if (const ErrorCode err = core.islands.build(
					core.bodies, core.scratch_manifolds.span(), core.scratch_edges.span(), core.island_config);
			    err != ErrorCode::Ok) {
				clear_user_wrenches(core);
				return err;
			}
			const uint32_t island_count = static_cast<uint32_t>(core.islands.islands().size());
			const auto gj_flags = core.scratch_ground_joint_flags.span();
			const bool has_any_ground_joint = !core.scratch_ground_joints.empty();
			core.scratch_large_islands.clear(); core.scratch_small_islands.clear();
			for (uint32_t ii = 0u; ii < island_count; ++ii) {
				const matter::IslandSlice &isl = core.islands.islands()[ii];
				if (isl.contact_count == 0u && isl.constraint_count == 0u) {
					bool has_gj = false;
					if (has_any_ground_joint) {
						const auto all_slots = core.islands.body_slots();
						const uint32_t dyn_count = core.islands.dynamic_body_count(ii);
						for (uint32_t k = 0u; k < dyn_count; ++k) {
							const uint32_t s = all_slots[isl.body_offset + k];
							if (s < gj_flags.size() && gj_flags[s] != 0u) { has_gj = true; break; }
						}
					}
					if (!has_gj) {
						integrate_free_island_f64(core, ii, dt_sub);
					} else {
						const auto all_slots = core.islands.body_slots();
						const uint32_t dyn_count = core.islands.dynamic_body_count(ii);
						auto rotations = core.bodies.rotations();
						const auto lin_vels = core.bodies.linear_velocities();
						auto ang_vels = core.bodies.angular_velocities();
						const auto inv_inertias = core.bodies.inv_inertia_diags();
						const auto dofs = core.bodies.dof_masks();
						const auto mtypes = core.bodies.motion_types();
						const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
						for (uint32_t k = 0u; k < dyn_count; ++k) {
							const uint32_t s = all_slots[isl.body_offset + k];
							if (s >= body_count || mtypes[s] != kDynamic) continue;
							const uint8_t dof = dofs[s];
							core.scratch_pos_deltas[s] = mask_linear_dof(lin_vels[s] * dt_sub, dof);
							core.scratch_has_pos_delta[s] = 1u;
							integrate_rotation_conserving_angular_momentum(rotations[s], ang_vels[s], inv_inertias[s], dof, dt_sub);
						}
					}
					continue;
				}
				auto &dst = (isl.contact_count >= kLargeIslandContactThreshold) ? core.scratch_large_islands : core.scratch_small_islands;
				(void)dst.try_push_back(ii);
			}
			const uint32_t large_count = static_cast<uint32_t>(core.scratch_large_islands.size());
			const uint32_t small_count = static_cast<uint32_t>(core.scratch_small_islands.size());
			const std::size_t work_needed = std::max<std::size_t>(1u, static_cast<std::size_t>(large_count) + static_cast<std::size_t>(small_count));
			if (core.scratch_island_work.size() < work_needed) core.scratch_island_work.resize(work_needed);
			for (uint32_t idx = 0u; idx < large_count; ++idx) {
				const uint32_t ii = core.scratch_large_islands[idx];
				solve_single_island(core, ii, core.scratch_island_work[idx], dt_sub, last_budget, &core.scheduler);
			}
			if (small_count >= 2u) {
				core.scheduler.parallel_for(small_count, 1u, [&](uint32_t begin, uint32_t end) noexcept {
					for (uint32_t idx = begin; idx < end; ++idx) {
						const uint32_t ii = core.scratch_small_islands[idx];
						solve_single_island(core, ii, core.scratch_island_work[large_count + idx], dt_sub, last_budget, nullptr);
					}
				}, substrate::JobTier::Performance);
			} else if (small_count == 1u) {
				const uint32_t ii = core.scratch_small_islands[0u];
				solve_single_island(core, ii, core.scratch_island_work[large_count], dt_sub, last_budget, &core.scheduler);
			}

			solve_ground_anchored_joints(core, dt_sub, last_budget);
			apply_ccd_and_positions(core, dt_sub);
			finish_free_body_verlet_kicks(core, dt_sub);

			core.scratch_impacts.clear();
			for (uint32_t idx = 0u; idx < large_count; ++idx) {
				const auto &imp = core.scratch_island_work[idx].impacts;
				core.scratch_impacts.insert(core.scratch_impacts.end(), imp.begin(), imp.end());
			}
			for (uint32_t idx = 0u; idx < small_count; ++idx) {
				const auto &imp = core.scratch_island_work[large_count + idx].impacts;
				core.scratch_impacts.insert(core.scratch_impacts.end(), imp.begin(), imp.end());
			}
			update_post_solve_island_sleep(core, dt_sub_f);
		}

		core.manifold_cache.finalize_and_swap();
		core.scratch_broken_joints.clear();
		(void)rigid::ConstraintSolver::check_breakage(core.constraints.dense_span(), dt_sub_f, core.scratch_broken_joints);
		core.scratch_dirty_terrain.clear();
		route_terrain_impacts(core, core.scratch_ccd_impacts.span());
		route_terrain_impacts(core, core.scratch_impacts);
		{ core::ScopedTimer timer(core.telemetry, core::StepPhase::Broadphase); sync_active_body_bounds(core); }
		step_domains_and_actors(core, dt_sub, last_budget);
	}

	clear_user_wrenches(core);
	core.telemetry.set_active_bodies(static_cast<uint32_t>(core.bodies.active_count()));
	core.telemetry.set_active_islands(core.islands.active_island_count());
	core.telemetry.set_contacts(static_cast<uint32_t>(core.scratch_manifolds.size()));
	core.telemetry.end_step();
	++core.step_count;
	return Result<void>::success();
}

} // namespace boil::world

// Boil Physics Engine — Layer 6 Unified Multi-Physics Step Pipeline Implementation
// SPDX-License-Identifier: MIT

#include "L6_world/step_pipeline.hpp"

#include "L6_world/ccd_stage.hpp"
#include "L6_world/relative_frame_projector.hpp"

#include <algorithm>
#include <cmath>
#include <span>

namespace boil::world {

namespace {

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_linear_dof(
	math::SimdDVec3 v, uint8_t dof_mask) noexcept {
	return math::SimdDVec3(
		(dof_mask & matter::kDofTx) != 0u ? v.x() : 0.0,
		(dof_mask & matter::kDofTy) != 0u ? v.y() : 0.0,
		(dof_mask & matter::kDofTz) != 0u ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_angular_dof(
	math::SimdDVec3 v, uint8_t dof_mask) noexcept {
	return math::SimdDVec3(
		(dof_mask & matter::kDofRx) != 0u ? v.x() : 0.0,
		(dof_mask & matter::kDofRy) != 0u ? v.y() : 0.0,
		(dof_mask & matter::kDofRz) != 0u ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 apply_world_inv_inertia_f64(
	const math::DQuat &rot,
	const math::SimdVec3 &inv_inertia_diag,
	math::SimdDVec3 world_vec,
	uint8_t dof_mask) noexcept {
	const math::SimdDVec3 masked = mask_angular_dof(world_vec, dof_mask);
	if (masked.length_sq() == 0.0) {
		return math::SimdDVec3::zero();
	}
	const math::SimdDVec3 local = rot.inv_rotate(masked);
	const math::SimdDVec3 scaled(
		local.x() * static_cast<double>(inv_inertia_diag.x()),
		local.y() * static_cast<double>(inv_inertia_diag.y()),
		local.z() * static_cast<double>(inv_inertia_diag.z()));
	return mask_angular_dof(rot.rotate(scaled), dof_mask);
}

inline constexpr uint32_t kHashSlotThreshold = 16u;
inline constexpr uint32_t kLargeIslandContactThreshold = 256u;

[[nodiscard]] BOIL_FORCE_INLINE uint32_t hash_body_slot(uint32_t s) noexcept {
	s ^= s >> 16u;
	s *= 0x7FEB352Du;
	s ^= s >> 15u;
	return s;
}

void build_slot_to_local(IslandScratch &work, std::span<const matter::LocalSolverBody> local_bodies) noexcept {
	const uint32_t n = static_cast<uint32_t>(local_bodies.size());
	if (n <= kHashSlotThreshold) { work.slot_hash_mask = 0u; return; }
	uint32_t cap = 64u;
	while (cap < n * 2u) cap <<= 1u;
	work.slot_hash_keys.assign(cap, kInvalidIndex);
	work.slot_hash_vals.resize(cap);
	const uint32_t mask = cap - 1u;
	work.slot_hash_mask = mask;
	for (uint32_t i = 0u; i < n; ++i) {
		const uint32_t slot = local_bodies[i].body_slot;
		uint32_t idx = hash_body_slot(slot) & mask;
		while (work.slot_hash_keys[idx] != kInvalidIndex) idx = (idx + 1u) & mask;
		work.slot_hash_keys[idx] = slot;
		work.slot_hash_vals[idx] = i;
	}
}

[[nodiscard]] BOIL_FORCE_INLINE uint32_t find_local_body_index(
	const IslandScratch &work, std::span<const matter::LocalSolverBody> local_bodies, uint32_t body_slot) noexcept {
	if (body_slot == kInvalidIndex) return kInvalidIndex;
	if (work.slot_hash_mask == 0u) {
		for (uint32_t i = 0u, n = static_cast<uint32_t>(local_bodies.size()); i < n; ++i) {
			if (local_bodies[i].body_slot == body_slot) return i;
		}
		return kInvalidIndex;
	}
	const uint32_t mask = work.slot_hash_mask;
	for (uint32_t idx = hash_body_slot(body_slot) & mask;; idx = (idx + 1u) & mask) {
		const uint32_t key = work.slot_hash_keys[idx];
		if (key == body_slot) return work.slot_hash_vals[idx];
		if (key == kInvalidIndex) return kInvalidIndex;
	}
}

void apply_fluid_wrenches(
	matter::BodyStore &bodies,
	std::span<const matter::FluidWrench> wrenches) noexcept {
	const std::size_t n = bodies.size();
	auto forces = bodies.forces();
	auto torques = bodies.torques();
	const auto mtypes = bodies.motion_types();
	const auto dofs = bodies.dof_masks();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	for (const matter::FluidWrench &w : wrenches) {
		if (w.body_slot >= n || mtypes[w.body_slot] != kDynamic) continue;
		if (w.force.is_finite()) forces[w.body_slot] += mask_linear_dof(w.force, dofs[w.body_slot]);
		if (w.torque.is_finite()) torques[w.body_slot] += mask_angular_dof(w.torque, dofs[w.body_slot]);
	}
}

void integrate_forces_and_kinematics(WorldCore &core, double dt_sub) noexcept {
	const float dt_f = static_cast<float>(dt_sub);

	// 1. Gather exclusive fluid wrenches from WaterSolvers and AirSolver.
	for (fluid::WaterSolver &ws : core.waters.dense_span()) {
		ws.couple_bodies(core.bodies, core.shapes, dt_f, core.scratch_wrenches);
		apply_fluid_wrenches(core.bodies, core.scratch_wrenches.span());
	}
	if (core.has_atmosphere) {
		// Refresh aero surface slots in case BodyStore performed swap-remove.
		const auto &surfaces = core.air.aero_surfaces();
		for (const AeroSurfaceMeta &meta : core.aero_meta.span()) {
			if (meta.index < surfaces.size()) {
				fluid::AeroSurface updated = surfaces[meta.index];
				updated.body_slot = core.bodies.slot_of(meta.body);
				(void)core.air.set_aero_surface(meta.index, updated);
			}
		}
		if (core.air.compute_body_wrenches(core.bodies, core.shapes, core.scratch_wrenches, dt_f).ok()) {
			apply_fluid_wrenches(core.bodies, core.scratch_wrenches.span());
		}
	}

	// 2. Advance active kinematics and kick dynamic velocities with gravity + forces + damping.
	auto positions = core.bodies.positions();
	auto rotations = core.bodies.rotations();
	auto lin_vels = core.bodies.linear_velocities();
	auto ang_vels = core.bodies.angular_velocities();
	auto forces = core.bodies.forces();
	auto torques = core.bodies.torques();
	const auto inv_masses = core.bodies.inv_masses();
	const auto inv_inertias = core.bodies.inv_inertia_diags();
	const auto lin_damps = core.bodies.linear_dampings();
	const auto ang_damps = core.bodies.angular_dampings();
	const auto mtypes = core.bodies.motion_types();
	const auto dofs = core.bodies.dof_masks();

	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static);
	const uint8_t kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);

	bool any_kinematic_moved = false;
	for (const uint32_t s : core.bodies.active_slots()) {
		const uint8_t mt = mtypes[s];
		if (mt == kStatic) {
			continue;
		}
		const uint8_t dof = dofs[s];
		if (mt == kKinematic) {
			const math::SimdDVec3 v = mask_linear_dof(lin_vels[s], dof);
			const math::SimdDVec3 w = mask_angular_dof(ang_vels[s], dof);
			positions[s].advance(v * dt_sub);
			if (w.length_sq() > 0.0) {
				rotations[s] = rotations[s].integrate_angular_velocity(w, dt_sub);
			}
			lin_vels[s] = v;
			ang_vels[s] = w;
			sync_single_body_bounds(core, s);
			any_kinematic_moved = true;
			continue;
		}

		const double inv_m = static_cast<double>(inv_masses[s]);
		const math::SimdDVec3 g_acc = core.gravity.acceleration_at(positions[s]);
		const math::SimdDVec3 f_acc = (inv_m > 0.0) ? (forces[s] * inv_m) : math::SimdDVec3::zero();
		const math::SimdDVec3 lin_acc = mask_linear_dof(g_acc + f_acc, dof);
		const double ld = static_cast<double>(lin_damps[s]);
		const double lin_damp = (ld > 0.0) ? std::exp(-ld * dt_sub) : 1.0;
		lin_vels[s] = mask_linear_dof(lin_vels[s] * lin_damp + lin_acc * dt_sub, dof);

		const math::SimdDVec3 ang_acc = apply_world_inv_inertia_f64(rotations[s], inv_inertias[s], torques[s], dof);
		const double ad = static_cast<double>(ang_damps[s]);
		const double ang_damp = (ad > 0.0) ? std::exp(-ad * dt_sub) : 1.0;
		ang_vels[s] = mask_angular_dof(ang_vels[s] * ang_damp + ang_acc * dt_sub, dof);

		forces[s] = math::SimdDVec3::zero();
		torques[s] = math::SimdDVec3::zero();
	}
	if (any_kinematic_moved) {
		core.broadphase.optimize();
	}
}

void solve_single_island(
	WorldCore &core,
	uint32_t island_idx,
	IslandScratch &work,
	double dt_sub,
	const substrate::AdaptiveBudget &budget,
	substrate::JobScheduler *inner_scheduler) noexcept {
	const matter::IslandSlice &island = core.islands.islands()[island_idx];
	const float dt_f = static_cast<float>(dt_sub);
	const uint32_t dyn_count = core.islands.dynamic_body_count(island_idx);

	work.local_bodies.resize(island.body_count);
	work.init_pos.resize(island.body_count);
	work.init_rot.resize(island.body_count);
	work.pos_deltas.resize(island.body_count);
	work.local_manifolds.resize(island.contact_count);
	work.local_constraints.resize(island.constraint_count);
	work.global_constraint_idx.resize(island.constraint_count);
	work.impacts.clear();

	const auto all_body_slots = core.islands.body_slots();
	const auto all_contact_indices = core.islands.contact_indices();
	const auto all_constraint_indices = core.islands.constraint_indices();

	const Result<void> proj_res = RelativeFrameProjector::project_island_to_local(
		island,
		all_body_slots,
		core.bodies,
		all_contact_indices,
		core.scratch_manifolds.span(),
		work.local_bodies);
	if (!proj_res.ok()) {
		return;
	}

	const std::span<matter::LocalSolverBody> lb_span(work.local_bodies);
	for (uint32_t b = 0u; b < island.body_count; ++b) {
		work.init_pos[b] = lb_span[b].pos;
		work.init_rot[b] = lb_span[b].rot;
	}
	build_slot_to_local(work, lb_span);

	// Copy and remap manifold slot indices to island-local [0, body_count) in O(1).
	for (uint32_t k = 0u; k < island.contact_count; ++k) {
		const uint32_t m_idx = all_contact_indices[island.contact_offset + k];
		spatial::ContactManifold m = core.scratch_manifolds[m_idx];
		m.slot_a = find_local_body_index(work, lb_span, m.slot_a);
		m.slot_b = find_local_body_index(work, lb_span, m.slot_b);
		work.local_manifolds[k] = m;
	}

	// Copy and remap constraint entries to island-local indices in O(1).
	for (uint32_t k = 0u; k < island.constraint_count; ++k) {
		const uint32_t meta_idx = all_constraint_indices[island.constraint_offset + k];
		work.global_constraint_idx[k] = meta_idx;
		const JointMeta &meta = core.joint_meta[meta_idx];
		const rigid::ConstraintEntry *src = core.constraints.find(meta.handle);
		if (src == nullptr) {
			work.local_constraints[k] = rigid::ConstraintEntry{};
			work.local_constraints[k].desc.enabled = false;
			continue;
		}
		rigid::ConstraintEntry local_e = *src;
		local_e.desc.body_a = find_local_body_index(work, lb_span, src->desc.body_a);
		local_e.desc.body_b = find_local_body_index(work, lb_span, src->desc.body_b);
		work.local_constraints[k] = local_e;
	}

	const std::span<spatial::ContactManifold> lm_span(work.local_manifolds);
	const std::span<rigid::ConstraintEntry> lc_span(work.local_constraints);

	rigid::ContactSolverConfig cs_cfg{};
	work.solver.compile(
		lb_span, lm_span, work.compiled_contacts, island.origin_pos, cs_cfg,
		inner_scheduler, cs_cfg.parallel_threshold);
	rigid::ConstraintSolver::setup_velocity_constraints(lb_span, lc_span, dt_f);

	work.solver.warm_start(lb_span, work.compiled_contacts);
	rigid::ConstraintSolver::warm_start(lb_span, lc_span);

	const uint32_t vel_iters = std::max(1u, budget.velocity_solver_iters);
	const uint32_t pos_iters = budget.position_solver_iters;
	if (work.compiled_contacts.size() >= cs_cfg.parallel_threshold && inner_scheduler != nullptr) {
		work.solver.solve_velocity(
			lb_span, work.compiled_contacts, vel_iters, &work.splitter, inner_scheduler, cs_cfg.parallel_threshold);
		rigid::ConstraintSolver::solve_velocity(lb_span, lc_span, vel_iters);
	} else {
		for (uint32_t iter = 0u; iter < vel_iters; ++iter) {
			work.solver.solve_velocity(lb_span, work.compiled_contacts, 1u, &work.splitter, nullptr, cs_cfg.parallel_threshold);
			rigid::ConstraintSolver::solve_velocity(lb_span, lc_span, 1u);
		}
	}

	if (pos_iters > 0u) {
		work.solver.solve_position(
			lb_span, work.compiled_contacts, pos_iters, cs_cfg.penetration_slop,
			cs_cfg.position_baumgarte, cs_cfg.max_position_correction,
			&work.splitter, inner_scheduler, cs_cfg.parallel_threshold);
		rigid::ConstraintSolver::solve_position(lb_span, lc_span, pos_iters, 0.35f);
	}

	// Write back velocities and rotations immediately, staging position deltas so post-solve
	// CCD still sees exact start-of-step positions in BodyStore and SpaceBroadphase.
	auto body_rotations = core.bodies.rotations();
	auto body_lin_vels = core.bodies.linear_velocities();
	auto body_ang_vels = core.bodies.angular_velocities();
	const auto body_dofs = core.bodies.dof_masks();
	const auto body_mtypes = core.bodies.motion_types();
	const auto staged_deltas = core.scratch_pos_deltas.span();
	const auto staged_flags = core.scratch_has_pos_delta.span();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const math::SimdDVec3 origin_disp = island.origin_vel * dt_sub;

	for (uint32_t b = 0u; b < dyn_count; ++b) {
		const matter::LocalSolverBody &local = lb_span[b];
		const uint32_t slot = local.body_slot;
		if (slot >= core.bodies.size() || body_mtypes[slot] != kDynamic) {
			continue;
		}
		const uint8_t dof = body_dofs[slot];
		const math::SimdDVec3 local_vel_d = math::SimdDVec3::from_vec3f(local.vel);
		const math::SimdDVec3 omega_f64 = mask_angular_dof(math::SimdDVec3::from_vec3f(local.omega), dof);
		const math::SimdVec3 local_delta = local.vel * dt_f + (local.pos - work.init_pos[b]);
		work.pos_deltas[b] = local_delta;
		body_lin_vels[slot] = mask_linear_dof(island.origin_vel + local_vel_d, dof);
		body_ang_vels[slot] = omega_f64;
		if (slot < staged_deltas.size() && slot < staged_flags.size()) {
			staged_deltas[slot] = mask_linear_dof(origin_disp + math::SimdDVec3::from_vec3f(local_delta), dof);
			staged_flags[slot] = 1u;
		}
		if (dt_sub > 0.0 && omega_f64.length_sq() > 0.0) {
			body_rotations[slot] = body_rotations[slot].integrate_angular_velocity(omega_f64, dt_sub);
		}
		const math::SimdQuat drot = local.rot * work.init_rot[b].conjugate();
		if (1.0f - std::abs(drot.w()) > 1.0e-7f) {
			body_rotations[slot] = (math::DQuat::from_quat_f32(drot) * body_rotations[slot]).normalized();
		}
	}

	work.solver.write_back_impulses_and_impacts(
		lb_span, lm_span, work.compiled_contacts, 10.0f, work.impacts, island.origin_pos);

	// Restore global BodyStore slots and persist impulses into sharded ManifoldCache.
	auto store_contact = [&](uint32_t k) noexcept {
		const uint32_t m_idx = all_contact_indices[island.contact_offset + k];
		const spatial::ContactManifold &orig = core.scratch_manifolds[m_idx];
		spatial::ContactManifold &lm = work.local_manifolds[k];
		lm.slot_a = orig.slot_a;
		lm.slot_b = orig.slot_b;
		core.scratch_manifolds[m_idx] = lm;
		(void)core.manifold_cache.store_impulses_fast(lm);
	};
	if (island.contact_count >= kLargeIslandContactThreshold && inner_scheduler != nullptr) {
		inner_scheduler->parallel_for(island.contact_count, 64u, [&](uint32_t begin, uint32_t end) noexcept {
			for (uint32_t k = begin; k < end; ++k) {
				store_contact(k);
			}
		}, substrate::JobTier::Performance);
	} else {
		for (uint32_t k = 0u; k < island.contact_count; ++k) {
			store_contact(k);
		}
	}

	// Persist warm-start impulses & reaction magnitudes back into ConstraintBank.
	for (uint32_t k = 0u; k < island.constraint_count; ++k) {
		const uint32_t meta_idx = work.global_constraint_idx[k];
		const JointMeta &meta = core.joint_meta[meta_idx];
		if (rigid::ConstraintEntry *dst = core.constraints.find(meta.handle)) {
			const uint32_t orig_a = dst->desc.body_a;
			const uint32_t orig_b = dst->desc.body_b;
			*dst = work.local_constraints[k];
			dst->desc.body_a = orig_a;
			dst->desc.body_b = orig_b;
		}
	}
}

void solve_ground_anchored_joints(
	WorldCore &core,
	double dt_sub,
	const substrate::AdaptiveBudget &budget) noexcept {
	if (core.scratch_ground_joints.empty()) {
		return;
	}
	const float dt_f = static_cast<float>(dt_sub);
	const uint32_t vel_iters = std::max(1u, budget.velocity_solver_iters);
	const uint32_t pos_iters = budget.position_solver_iters;

	for (const uint32_t meta_idx : core.scratch_ground_joints.span()) {
		const JointMeta &meta = core.joint_meta[meta_idx];
		rigid::ConstraintEntry *entry = core.constraints.find(meta.handle);
		if (entry == nullptr || !entry->desc.enabled || entry->reaction.broken) {
			continue;
		}
		const bool a_ground = (entry->desc.body_a == kInvalidIndex);
		const uint32_t dyn_slot = a_ground ? entry->desc.body_b : entry->desc.body_a;
		if (dyn_slot >= core.bodies.size() ||
		    core.bodies.motion_types()[dyn_slot] != static_cast<uint8_t>(matter::MotionType::Dynamic)) {
			continue;
		}
		const matter::SpacePos origin = core.bodies.positions()[dyn_slot];
		matter::LocalSolverBody local = RelativeFrameProjector::project_body(
			dyn_slot, core.bodies, origin, math::SimdDVec3::zero());
		const math::SimdVec3 init_pos = local.pos;
		const math::SimdQuat init_rot = local.rot;

		const uint32_t orig_a = entry->desc.body_a;
		const uint32_t orig_b = entry->desc.body_b;
		entry->desc.body_a = a_ground ? kInvalidIndex : 0u;
		entry->desc.body_b = a_ground ? 0u : kInvalidIndex;

		std::span<matter::LocalSolverBody> b_span(&local, 1u);
		std::span<rigid::ConstraintEntry> c_span(entry, 1u);
		rigid::ConstraintSolver::setup_velocity_constraints(b_span, c_span, dt_f);
		rigid::ConstraintSolver::warm_start(b_span, c_span);
		rigid::ConstraintSolver::solve_velocity(b_span, c_span, vel_iters);
		if (pos_iters > 0u) {
			rigid::ConstraintSolver::solve_position(b_span, c_span, pos_iters, 0.35f);
		}

		entry->desc.body_a = orig_a;
		entry->desc.body_b = orig_b;

		const uint8_t dof = core.bodies.dof_masks()[dyn_slot];
		const math::SimdDVec3 old_vel = core.bodies.linear_velocities()[dyn_slot];
		const math::SimdDVec3 new_vel = mask_linear_dof(math::SimdDVec3::from_vec3f(local.vel), dof);
		const math::SimdDVec3 pos_corr = mask_linear_dof(math::SimdDVec3::from_vec3f(local.pos - init_pos), dof);
		core.bodies.linear_velocities()[dyn_slot] = new_vel;
		core.bodies.angular_velocities()[dyn_slot] = mask_angular_dof(math::SimdDVec3::from_vec3f(local.omega), dof);
		if (dyn_slot < core.scratch_pos_deltas.size() && dyn_slot < core.scratch_has_pos_delta.size()) {
			const math::SimdDVec3 prev_corr = (core.scratch_has_pos_delta[dyn_slot] != 0u)
				? (core.scratch_pos_deltas[dyn_slot] - old_vel * dt_sub)
				: math::SimdDVec3::zero();
			core.scratch_pos_deltas[dyn_slot] = mask_linear_dof(new_vel * dt_sub + prev_corr + pos_corr, dof);
			core.scratch_has_pos_delta[dyn_slot] = 1u;
		} else {
			core.bodies.positions()[dyn_slot].advance(pos_corr);
		}
		const math::SimdQuat drot = local.rot * init_rot.conjugate();
		if (1.0f - std::abs(drot.w()) > 1.0e-7f) {
			core.bodies.rotations()[dyn_slot] =
				(math::DQuat::from_quat_f32(drot) * core.bodies.rotations()[dyn_slot]).normalized();
		}
	}
}

void update_post_solve_island_sleep(WorldCore &core, float dt_sub_f) noexcept {
	const IslandBuildConfig &cfg = core.island_config;
	if (!cfg.allow_sleep || !std::isfinite(dt_sub_f) || dt_sub_f <= 0.0f) {
		return;
	}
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

	for (uint32_t ii = 0u; ii < static_cast<uint32_t>(core.islands.islands().size()); ++ii) {
		const matter::IslandSlice &isl = core.islands.islands()[ii];
		if (isl.sleeping) continue;
		const uint32_t dyn_count = core.islands.dynamic_body_count(ii);
		if (dyn_count == 0u) continue;
		if (!cfg.allow_free_body_sleep && isl.contact_count == 0u && isl.constraint_count == 0u) {
			for (uint32_t k = 0u; k < dyn_count; ++k) sleep_timers[all_slots[isl.body_offset + k]] = 0.0f;
			continue;
		}
		math::SimdDVec3 sum_p = math::SimdDVec3::zero();
		math::SimdDVec3 sum_v = math::SimdDVec3::zero();
		double sum_m = 0.0;
		for (uint32_t k = 0u; k < dyn_count; ++k) {
			const uint32_t s = all_slots[isl.body_offset + k];
			sum_v += lin_vels[s];
			const double im = static_cast<double>(inv_masses[s]);
			if (im > 0.0) { const double m = 1.0 / im; sum_p += lin_vels[s] * m; sum_m += m; }
		}
		const math::SimdDVec3 post_ov = (sum_m > 0.0) ? (sum_p / sum_m) : (sum_v / static_cast<double>(dyn_count));
		const uint32_t non_dyn_count = isl.body_count - dyn_count;
		const uint32_t non_dyn_begin = isl.body_offset + dyn_count;

		// Never freeze unanchored islands cruising in world space (e.g. interstellar ships / orbital craft).
		if (non_dyn_count == 0u && post_ov.length_sq() > lin_sq) {
			for (uint32_t k = 0u; k < dyn_count; ++k) sleep_timers[all_slots[isl.body_offset + k]] = 0.0f;
			continue;
		}
		bool all_quiet = true;
		for (uint32_t k = 0u; k < dyn_count && all_quiet; ++k) {
			const uint32_t s = all_slots[isl.body_offset + k];
			const math::SimdDVec3 v = lin_vels[s];
			const math::SimdDVec3 w = ang_vels[s];
			if ((v - post_ov).length_sq() > lin_sq || w.length_sq() > ang_sq) {
				all_quiet = false;
				break;
			}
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
				sleep_timers[s] = 0.0f;
				island_ids[s] = kInvalidIndex;
				(void)core.bodies.deactivate(core.bodies.handle_at_slot(s));
			}
		}
	}
}

void route_terrain_impacts(WorldCore &core, std::span<const matter::ImpactEvent> impacts) noexcept {
	if (impacts.empty() || core.terrains.empty()) {
		return;
	}
	bool any_deformed = false;
	for (const matter::ImpactEvent &ev : impacts) {
		for (std::size_t ti = 0u; ti < core.terrains.size(); ++ti) {
			TerrainEntry &entry = core.terrains.dense_span()[ti];
			if (!entry.deformable) {
				continue;
			}
			const uint32_t t_slot = core.bodies.slot_of(entry.body);
			if (t_slot == kInvalidIndex || ev.terrain_slot != t_slot) {
				continue;
			}
			const TerrainHandle th = core.terrains.handle_at(ti);
			rebind_terrain_entry(core, th, entry);
			matter::ImpactEvent routed = ev;
			routed.terrain_material = entry.material;
			const terrain::CraterResult res = entry.terrain.apply_impact(routed, &core.scratch_dirty_terrain);
			if (res.deformed) {
				core.shapes.refresh_bounds(entry.shape);
				sync_single_body_bounds(core, t_slot);
				any_deformed = true;
			}
			break;
		}
	}
	if (any_deformed) {
		core.broadphase.optimize();
	}
}

} // namespace

Result<void> run_step(WorldCore &core, double dt, uint32_t substeps) noexcept {
	if (!std::isfinite(dt) || dt < 0.0 || substeps == 0u) {
		return ErrorCode::InvalidArgument;
	}
	if (dt == 0.0) {
		return Result<void>::success();
	}

	core.telemetry.begin_step();
	const double dt_sub = dt / static_cast<double>(substeps);
	const float dt_sub_f = static_cast<float>(dt_sub);

	substrate::AdaptiveBudget last_budget{};

	for (uint32_t sub = 0u; sub < substeps; ++sub) {
		// 1. Evaluate thermal & power budget
		last_budget = core.thermal.evaluate_budget(to_power_mode(core.power_profile), core.gpu_render_active);
		core.telemetry.set_thermal_state(to_thermal_state(last_budget.thermal_level));
		core.telemetry.set_low_power_mode(last_budget.low_power_mode);

		// 2. Advance hierarchical reference frames
		(void)core.frames.advance_frames(dt_sub);

		// 3. Apply gravity + fluid wrenches + damping to velocities & advance kinematics
		integrate_forces_and_kinematics(core, dt_sub);

		// 4. Broadphase pair discovery + parallel narrowphase + lock-free warm start
		{
			core::ScopedTimer timer(core.telemetry, core::StepPhase::Broadphase);
			core.broadphase.find_overlapping_pairs(core.bodies, core.scratch_pairs, &core.scheduler);
		}
		{
			core::ScopedTimer timer(core.telemetry, core::StepPhase::Narrowphase);
			core.narrowphase.collide_pairs(
				core.scratch_pairs.span(), core.bodies, core.shapes, core.materials,
				core.scratch_manifolds, &core.scheduler, core.scratch_np);
			const uint32_t m_count = static_cast<uint32_t>(core.scratch_manifolds.size());
			if (m_count >= 128u) {
				core.scheduler.parallel_for(m_count, 32u, [&](uint32_t begin, uint32_t end) noexcept {
					for (uint32_t i = begin; i < end; ++i) {
						(void)core.manifold_cache.warm_start_manifold(core.scratch_manifolds[i]);
					}
				}, substrate::JobTier::Performance);
			} else {
				for (uint32_t i = 0u; i < m_count; ++i) {
					(void)core.manifold_cache.warm_start_manifold(core.scratch_manifolds[i]);
				}
			}
		}

		// 5. Resolve joints keyed by BodyHandle -> dense BodyStore slots & build active islands
		core.scratch_edges.clear();
		core.scratch_ground_joints.clear();
		for (uint32_t mi = 0u; mi < static_cast<uint32_t>(core.joint_meta.size()); ++mi) {
			const JointMeta &meta = core.joint_meta[mi];
			rigid::ConstraintEntry *e = core.constraints.find(meta.handle);
			if (e == nullptr || !e->desc.enabled || e->reaction.broken) {
				continue;
			}
			const uint32_t sa = meta.body_a.is_valid() ? core.bodies.slot_of(meta.body_a) : kInvalidIndex;
			const uint32_t sb = meta.body_b.is_valid() ? core.bodies.slot_of(meta.body_b) : kInvalidIndex;
			if ((meta.body_a.is_valid() && sa == kInvalidIndex) ||
			    (meta.body_b.is_valid() && sb == kInvalidIndex)) {
				e->desc.enabled = false;
				continue;
			}
			e->desc.body_a = sa;
			e->desc.body_b = sb;
			if (sa != kInvalidIndex && sb != kInvalidIndex) {
				(void)core.scratch_edges.try_push_back(matter::ConstraintEdge{sa, sb, mi});
			} else {
				(void)core.scratch_ground_joints.try_push_back(mi);
			}
		}

		{
			core::ScopedTimer timer(core.telemetry, core::StepPhase::Solver);
			const std::size_t body_count = core.bodies.size();
			(void)core.scratch_pos_deltas.try_resize(body_count, math::SimdDVec3::zero());
			if (core.scratch_has_pos_delta.try_resize(body_count, 0u) == ErrorCode::Ok) {
				std::fill(core.scratch_has_pos_delta.begin(), core.scratch_has_pos_delta.end(), uint8_t{0u});
			}

			(void)core.islands.build(
				core.bodies, core.scratch_manifolds.span(), core.scratch_edges.span(), core.island_config);

			const uint32_t island_count = static_cast<uint32_t>(core.islands.islands().size());
			if (core.scratch_island_work.size() < island_count) core.scratch_island_work.resize(island_count);
			core.scratch_large_islands.clear();
			core.scratch_small_islands.clear();
			for (uint32_t ii = 0u; ii < island_count; ++ii) {
				auto &dst = (core.islands.islands()[ii].contact_count >= kLargeIslandContactThreshold)
					? core.scratch_large_islands : core.scratch_small_islands;
				(void)dst.try_push_back(ii);
			}
			for (const uint32_t ii : core.scratch_large_islands.span()) {
				solve_single_island(core, ii, core.scratch_island_work[ii], dt_sub, last_budget, &core.scheduler);
			}
			const uint32_t small_count = static_cast<uint32_t>(core.scratch_small_islands.size());
			if (small_count >= 2u) {
				core.scheduler.parallel_for(small_count, 1u, [&](uint32_t begin, uint32_t end) noexcept {
					for (uint32_t idx = begin; idx < end; ++idx) {
						const uint32_t ii = core.scratch_small_islands[idx];
						solve_single_island(core, ii, core.scratch_island_work[ii], dt_sub, last_budget, nullptr);
					}
				}, substrate::JobTier::Performance);
			} else if (small_count == 1u) {
				const uint32_t ii = core.scratch_small_islands[0u];
				solve_single_island(core, ii, core.scratch_island_work[ii], dt_sub, last_budget, &core.scheduler);
			}

			solve_ground_anchored_joints(core, dt_sub, last_budget);

			// 6. Post-solve fused swept CCD (sees start-of-step positions & broadphase) + position commit
			apply_ccd_and_positions(core, dt_sub);

			core.scratch_impacts.clear();
			for (uint32_t ii = 0u; ii < island_count; ++ii) {
				const auto &imp = core.scratch_island_work[ii].impacts;
				core.scratch_impacts.insert(core.scratch_impacts.end(), imp.begin(), imp.end());
			}

			update_post_solve_island_sleep(core, dt_sub_f);
		}

		// 7. Finalize manifold cache double-buffer & check constraint breakage
		core.manifold_cache.finalize_and_swap();
		core.scratch_broken_joints.clear();
		(void)rigid::ConstraintSolver::check_breakage(
			core.constraints.dense_span(), dt_sub_f, core.scratch_broken_joints);

		// 8. Route CCD + solver ImpactEvents -> DeformableTerrain (One Spatial Truth)
		core.scratch_dirty_terrain.clear();
		route_terrain_impacts(core, core.scratch_ccd_impacts.span());
		route_terrain_impacts(core, core.scratch_impacts);

		// 9. Single per-substep broadphase sync post-solve/CCD before characters & queries
		{
			core::ScopedTimer timer(core.telemetry, core::StepPhase::Broadphase);
			sync_all_body_bounds(core);
		}

		// 11. Step soft bodies, parallel characters, water volumes, and atmosphere
		{
			core::ScopedTimer timer(core.telemetry, core::StepPhase::Soft);
			gpu::MetalRuntime *soft_gpu = last_budget.allow_gpu_offload ? core.metal : nullptr;
			for (soft::SoftBodySim &sb : core.soft_bodies.dense_span()) {
				const math::SimdVec3 g_f32 = core.gravity.acceleration_at(sb.origin()).to_vec3f();
				soft::SoftStepParams sp{dt_sub_f, g_f32};
				(void)sb.step(sp, &core.scheduler, soft_gpu, &core.bodies);
				if (sb.last_used_gpu()) {
					core.telemetry.add_gpu_dispatch();
				}
			}
		}

		if (core.characters.count() > 0u) {
			core.characters.update_batch(dt_sub, core.bodies, core.shapes, core.broadphase, &core.scheduler);
		}

		{
			core::ScopedTimer timer(core.telemetry, core::StepPhase::Fluid);
			for (fluid::WaterSolver &ws : core.waters.dense_span()) {
				(void)ws.step(dt_sub_f, last_budget);
				core.telemetry.add_gpu_dispatch(ws.last_stats().gpu_dispatches);
			}
			if (core.has_atmosphere) {
				(void)core.air.step(dt_sub, last_budget);
				if (core.air.using_gpu_path()) {
					core.telemetry.add_gpu_dispatch();
				}
			}
		}
	}

	core.telemetry.set_active_bodies(static_cast<uint32_t>(core.bodies.active_count()));
	core.telemetry.set_active_islands(core.islands.active_island_count());
	core.telemetry.set_contacts(static_cast<uint32_t>(core.scratch_manifolds.size()));
	core.telemetry.end_step();
	++core.step_count;
	return Result<void>::success();
}

} // namespace boil::world

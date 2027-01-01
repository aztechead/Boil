// Boil Physics Engine — Layer 6 Unified Multi-Physics Step Pipeline Implementation
// SPDX-License-Identifier: MIT

#include "L6_world/step_pipeline.hpp"

#include "L5_domains/rigid/relativistic_contact.hpp"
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

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 mask_lin_f32(math::SimdVec3 v, uint8_t dof) noexcept {
	return math::SimdVec3((dof & matter::kDofTx) ? v.x() : 0.0f, (dof & matter::kDofTy) ? v.y() : 0.0f, (dof & matter::kDofTz) ? v.z() : 0.0f);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 mask_ang_f32(math::SimdVec3 v, uint8_t dof) noexcept {
	return math::SimdVec3((dof & matter::kDofRx) ? v.x() : 0.0f, (dof & matter::kDofRy) ? v.y() : 0.0f, (dof & matter::kDofRz) ? v.z() : 0.0f);
}

inline constexpr uint32_t kHashSlotThreshold = 16u;
inline constexpr uint32_t kLargeIslandContactThreshold = 256u;
inline constexpr std::size_t kMaxContactEventsPerStep = 16384u;

[[nodiscard]] bool can_rel_dyn(uint8_t dof, const math::SimdDVec3 &n) noexcept {
	const uint8_t lin = dof & matter::kDofTranslationMask;
	if (lin == matter::kDofTranslationMask) return true;
	if (lin == 0u) return false;
	const double free_sq = mask_linear_dof(n, lin).length_sq();
	const double locked_sq = std::max(0.0, n.length_sq() - free_sq);
	return free_sq > 1.0e-12 && locked_sq <= 1.0e-10;
}

void record_thermal_contact_pair(
	WorldCore &core, uint32_t slot_a, uint32_t slot_b, BodyHandle body_a, BodyHandle body_b,
	double dissipated_j, double dt_sub) noexcept {
	if (dissipated_j > 0.0) core.thermal_rad.record_frictional_heat_pair(body_a, body_b, dissipated_j, &core.bodies);
	if (!body_a.is_valid() || !body_b.is_valid() || body_a == body_b) return;
	if (core.thermal_rad.get_temperature(body_a) <= 0.0 || core.thermal_rad.get_temperature(body_b) <= 0.0) return;
	const uint64_t key = (static_cast<uint64_t>(std::min(slot_a, slot_b)) << 32u) | static_cast<uint64_t>(std::max(slot_a, slot_b));
	for (const uint64_t prev : core.scratch_thermal_pairs.span()) if (prev == key) return;
	(void)core.scratch_thermal_pairs.try_push_back(key);
	core.thermal_rad.conduct_contact_pair(body_a, body_b, dt_sub, &core.bodies);
}

void append_solved_contacts(
	WorldCore &core, std::span<const rigid::SolvedContactRecord> records, double dt_sub, bool do_ablation) noexcept {
	const bool do_thermal = !core.thermal_rad.is_empty();
	if (records.empty() || (!do_thermal && !do_ablation && core.contact_events.size() >= kMaxContactEventsPerStep)) return;
	const auto mats = core.bodies.materials(); const std::size_t body_count = core.bodies.size();
	for (const rigid::SolvedContactRecord &r : records) {
		const BodyHandle body_a = (r.slot_a < body_count) ? core.bodies.handle_at_slot(r.slot_a) : BodyHandle::invalid();
		const BodyHandle body_b = (r.slot_b < body_count) ? core.bodies.handle_at_slot(r.slot_b) : BodyHandle::invalid();
		if (do_thermal) record_thermal_contact_pair(core, r.slot_a, r.slot_b, body_a, body_b, static_cast<double>(r.dissipated_energy_j), dt_sub);
		const bool want_ev = (core.contact_events.size() < kMaxContactEventsPerStep), want_abl = do_ablation && (r.closing_speed > 5.0f);
		if (!want_ev && !want_abl) { if (!do_thermal && !do_ablation) break; continue; }
		matter::ContactEvent ev{};
		ev.world_point = r.world_point; ev.world_normal = r.world_normal; ev.body_a = body_a; ev.body_b = body_b;
		ev.sub_shape_a = r.sub_shape_a; ev.sub_shape_b = r.sub_shape_b;
		ev.material_a = (r.slot_a < body_count) ? mats[r.slot_a] : kDefaultMaterialId;
		ev.material_b = (r.slot_b < body_count) ? mats[r.slot_b] : kDefaultMaterialId;
		ev.normal_impulse = r.normal_impulse; ev.tangent_impulse = r.tangent_impulse;
		ev.dissipated_energy_j = r.dissipated_energy_j; ev.penetration_depth = r.penetration_depth;
		ev.closing_speed = r.closing_speed; ev.is_sensor = false; ev.is_new = r.is_new;
		if (want_ev) (void)core.contact_events.try_push_back(ev);
		if (want_abl) (void)core.scratch_ablation_events.try_push_back(ev);
	}
}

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

	work.local_manifolds.resize(island.contact_count);
	work.local_constraints.resize(island.constraint_count);
	work.global_constraint_idx.resize(island.constraint_count);
	work.impacts.clear();
	work.solved_contacts.clear();

	const auto all_body_slots = core.islands.body_slots();
	const auto all_contact_indices = core.islands.contact_indices();
	const auto all_constraint_indices = core.islands.constraint_indices();

	// Pulley sheaves are fixed in world space, RackAndPinion couples linear rack velocity to angular pinion velocity,
	// and ground-anchored joints attach to static world anchors — solve these islands in world velocity frame (origin_vel = 0).
	matter::IslandSlice proj_island = island;
	uint32_t ground_joint_count = 0u;
	for (uint32_t k = 0u; k < island.constraint_count; ++k) {
		const JointMeta &meta = core.joint_meta[all_constraint_indices[island.constraint_offset + k]];
		const rigid::ConstraintEntry *src = core.constraints.find(meta.handle);
		if (src == nullptr) continue;
		const bool is_ground = (src->desc.body_a == kInvalidIndex || src->desc.body_b == kInvalidIndex);
		if (is_ground) ++ground_joint_count;
		if (is_ground || src->desc.kind == rigid::ConstraintKind::Pulley ||
		    src->desc.kind == rigid::ConstraintKind::RackAndPinion) {
			proj_island.origin_vel = math::SimdDVec3::zero();
		}
	}

	const uint32_t real_body_count = island.body_count;
	const uint32_t total_body_count = real_body_count + ground_joint_count;
	work.local_bodies.resize(total_body_count);
	work.init_pos.resize(real_body_count);
	work.init_rot.resize(real_body_count);
	work.pos_deltas.resize(real_body_count);

	const std::span<matter::LocalSolverBody> real_lb_span(work.local_bodies.data(), real_body_count);
	if (!RelativeFrameProjector::project_island_to_local(
			proj_island, all_body_slots, core.bodies, all_contact_indices,
			core.scratch_manifolds.span(), real_lb_span,
			core.scratch_verlet_grav.span(), dt_sub).ok()) return;

	const std::span<matter::LocalSolverBody> lb_span(work.local_bodies);
	for (uint32_t b = 0u; b < real_body_count; ++b) {
		work.init_pos[b] = real_lb_span[b].pos; work.init_rot[b] = real_lb_span[b].rot;
	}
	build_slot_to_local(work, real_lb_span);

	for (uint32_t k = 0u; k < island.contact_count; ++k) {
		spatial::ContactManifold m = core.scratch_manifolds[all_contact_indices[island.contact_offset + k]];
		m.slot_a = find_local_body_index(work, real_lb_span, m.slot_a);
		m.slot_b = find_local_body_index(work, real_lb_span, m.slot_b);
		work.local_manifolds[k] = m;
	}
	uint32_t virtual_cursor = real_body_count;
	for (uint32_t k = 0u; k < island.constraint_count; ++k) {
		const uint32_t meta_idx = all_constraint_indices[island.constraint_offset + k];
		work.global_constraint_idx[k] = meta_idx;
		const JointMeta &meta = core.joint_meta[meta_idx];
		const rigid::ConstraintEntry *src = core.constraints.find(meta.handle);
		if (src == nullptr) { work.local_constraints[k] = rigid::ConstraintEntry{}; work.local_constraints[k].desc.enabled = false; continue; }
		rigid::ConstraintEntry local_e = *src;
		const bool a_ground = (src->desc.body_a == kInvalidIndex);
		const bool b_ground = (src->desc.body_b == kInvalidIndex);
		if (a_ground || b_ground) {
			const matter::SpacePos ground_world = meta.has_world_anchor ? meta.world_anchor : matter::SpacePos::origin();
			const uint32_t v_idx = virtual_cursor++;
			matter::LocalSolverBody g{};
			g.pos = (ground_world - island.origin_pos).to_vec3f(); g.vel = (-proj_island.origin_vel).to_vec3f();
			g.omega = math::SimdVec3::zero(); g.grav_delta_v = math::SimdVec3::zero();
			g.rot = math::SimdQuat::identity(); g.world_inv_inertia = math::SimdMat44::zero();
			g.inv_inertia_diag = math::SimdVec3::zero(); g.inv_mass = 0.0f;
			g.body_slot = kInvalidIndex; g.motion_type = 0u; g.dof_mask = 63u;
			work.local_bodies[v_idx] = g;
			local_e.desc.body_a = a_ground ? v_idx : find_local_body_index(work, real_lb_span, src->desc.body_a);
			local_e.desc.body_b = b_ground ? v_idx : find_local_body_index(work, real_lb_span, src->desc.body_b);
			if (meta.has_world_anchor) {
				if (a_ground) local_e.desc.local_pos_a = math::SimdVec3::zero();
				if (b_ground) local_e.desc.local_pos_b = math::SimdVec3::zero();
			}
		} else {
			local_e.desc.body_a = find_local_body_index(work, real_lb_span, src->desc.body_a);
			local_e.desc.body_b = find_local_body_index(work, real_lb_span, src->desc.body_b);
		}
		if (local_e.desc.kind == rigid::ConstraintKind::Pulley && meta.has_fixed_points) {
			local_e.desc.fixed_point_a = (meta.fixed_point_a - island.origin_pos).to_vec3f();
			local_e.desc.fixed_point_b = (meta.fixed_point_b - island.origin_pos).to_vec3f();
		}
		work.local_constraints[k] = local_e;
	}

	const std::span<spatial::ContactManifold> lm_span(work.local_manifolds);
	const std::span<rigid::ConstraintEntry> lc_span(work.local_constraints);
	rigid::ContactSolverConfig cs_cfg{};

	uint32_t max_min_vel = 0u, max_min_pos = 0u, max_min_sub = 0u;
	const auto overrides = core.bodies.solver_overrides();
	const std::size_t body_slot_count = core.bodies.size();
	for (uint32_t b = 0u; b < real_body_count; ++b) {
		const uint32_t s = all_body_slots[island.body_offset + b];
		if (s < body_slot_count && s < overrides.size()) {
			const uint32_t ov = overrides[s];
			if (ov != 0u) {
				max_min_vel = std::max(max_min_vel, ov & 0xFFu);
				max_min_pos = std::max(max_min_pos, (ov >> 8u) & 0xFFu);
				max_min_sub = std::max(max_min_sub, (ov >> 16u) & 0xFFu);
			}
		}
	}
	const uint32_t local_substeps = (max_min_sub > 1u) ? std::min(max_min_sub, 8u) : 1u;
	const uint32_t vel_iters = std::max(std::max(1u, budget.velocity_solver_iters), max_min_vel);
	const uint32_t pos_iters = std::max(budget.position_solver_iters, max_min_pos);
	const bool use_parallel = (inner_scheduler != nullptr);

	auto run_solver_iters = [&](bool parallel_ok) noexcept {
		if (lc_span.empty()) {
			work.solver.solve_velocity(lb_span, work.compiled_contacts, vel_iters, &work.splitter, parallel_ok ? inner_scheduler : nullptr, cs_cfg.parallel_threshold);
		} else {
			for (uint32_t iter = 0u; iter < vel_iters; ++iter) {
				work.solver.solve_velocity(lb_span, work.compiled_contacts, 1u, &work.splitter, parallel_ok ? inner_scheduler : nullptr, cs_cfg.parallel_threshold);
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
	};

	if (local_substeps == 1u) {
		work.solver.compile(lb_span, lm_span, work.compiled_contacts, island.origin_pos, cs_cfg, inner_scheduler, cs_cfg.parallel_threshold);
		rigid::ConstraintSolver::setup_velocity_constraints(lb_span, lc_span, dt_f);
		work.solver.warm_start(lb_span, work.compiled_contacts);
		rigid::ConstraintSolver::warm_start(lb_span, lc_span);
		run_solver_iters(use_parallel && work.compiled_contacts.size() >= cs_cfg.parallel_threshold);
		work.solver.write_back_impulses_and_impacts(lb_span, lm_span, work.compiled_contacts, 10.0f, work.impacts, island.origin_pos, &work.solved_contacts);
	} else {
		const double dt_mini = dt_sub / static_cast<double>(local_substeps);
		const float dt_mini_f = static_cast<float>(dt_mini);
		for (uint32_t s = 0u; s < local_substeps; ++s) {
			for (uint32_t b = 0u; b < real_body_count; ++b) work.pos_deltas[b] = lb_span[b].pos;
			work.solver.compile(lb_span, lm_span, work.compiled_contacts, island.origin_pos, cs_cfg, inner_scheduler, cs_cfg.parallel_threshold);
			rigid::ConstraintSolver::setup_velocity_constraints(lb_span, lc_span, dt_mini_f);
			if (s == 0u) {
				work.solver.warm_start(lb_span, work.compiled_contacts);
				rigid::ConstraintSolver::warm_start(lb_span, lc_span);
			} else {
				for (rigid::CompiledContactConstraint &cc : work.compiled_contacts) {
					for (uint32_t p = 0u; p < cc.point_count; ++p) cc.normal_impulse[p] = 0.0f;
					cc.tangent1_impulse = 0.0f;
					cc.tangent2_impulse = 0.0f;
					cc.twist_impulse = 0.0f;
				}
			}
			run_solver_iters(use_parallel && work.compiled_contacts.size() >= cs_cfg.parallel_threshold);
			const bool is_last = (s + 1u == local_substeps);
			if (s == 0u) {
				work.solver.write_back_impulses_and_impacts(
					lb_span, lm_span, work.compiled_contacts, 10.0f, work.impacts, island.origin_pos, &work.solved_contacts);
			}
			const double c_lim_sub = core.enable_relativity ? (core.speed_of_light * std::sqrt(matter::relativity::kMaxBetaSq)) : 0.0;
			for (uint32_t b = 0u; b < real_body_count; ++b) {
				matter::LocalSolverBody &lb = lb_span[b];
				math::SimdVec3 v_step = lb.is_dynamic() ? mask_lin_f32(lb.vel, lb.dof_mask) : lb.vel;
				if (core.enable_relativity && lb.is_dynamic()) {
					const math::SimdDVec3 vw = proj_island.origin_vel + math::SimdDVec3::from_vec3f(v_step);
					if (const double vw_sq = vw.length_sq(); vw_sq >= c_lim_sub * c_lim_sub) {
						v_step = mask_lin_f32((vw * (c_lim_sub / std::sqrt(vw_sq)) - proj_island.origin_vel).to_vec3f(), lb.dof_mask);
						lb.vel = v_step;
					}
				}
				const math::SimdVec3 w_step = lb.is_dynamic() ? mask_ang_f32(lb.omega, lb.dof_mask) : lb.omega;
				lb.pos += v_step * dt_mini_f;
				if (w_step.length_sq() > 0.0f) {
					lb.rot = lb.rot.integrate_angular_velocity(w_step, dt_mini_f);
					if (lb.is_dynamic()) rigid::ContactSolver::update_world_inv_inertia(lb);
				}
			}
			if (!is_last) {
				for (spatial::ContactManifold &m : lm_span) {
					if (m.slot_a >= real_body_count || m.slot_b >= real_body_count) continue;
					const math::SimdVec3 dp_a = lb_span[m.slot_a].pos - work.pos_deltas[m.slot_a];
					const math::SimdVec3 dp_b = lb_span[m.slot_b].pos - work.pos_deltas[m.slot_b];
					const float d_sep = math::SimdVec3::dot(dp_b - dp_a, m.normal);
					for (uint32_t p = 0u; p < m.point_count; ++p) {
						m.points[p].local_a += dp_a;
						m.points[p].local_b += dp_b;
						m.points[p].penetration = std::max(0.0f, m.points[p].penetration - d_sep);
					}
				}
			}
		}
	}

	auto body_rotations = core.bodies.rotations();
	auto body_lin_vels = core.bodies.linear_velocities(); auto body_ang_vels = core.bodies.angular_velocities();
	const auto body_inv_masses = core.bodies.inv_masses(); const auto body_inv_inertias = core.bodies.inv_inertia_diags();
	const auto body_inertia_rots = core.bodies.inertia_rots(); const auto body_internal_ang_moms = core.bodies.internal_ang_moms();
	const auto body_dofs = core.bodies.dof_masks(); const auto body_mtypes = core.bodies.motion_types();
	const auto staged_deltas = core.scratch_pos_deltas.span(); const auto staged_flags = core.scratch_has_pos_delta.span();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const bool rel_on = core.enable_relativity; const double c_light = core.speed_of_light;

	for (uint32_t b = 0u; b < dyn_count; ++b) {
		const matter::LocalSolverBody &local = lb_span[b];
		const uint32_t slot = local.body_slot;
		if (slot >= core.bodies.size() || body_mtypes[slot] != kDynamic) continue;
		const uint8_t dof = body_dofs[slot];
		const math::SimdVec3 dv_f32 = local.vel - (body_lin_vels[slot] - proj_island.origin_vel).to_vec3f();
		const math::SimdVec3 dw_f32 = local.omega - body_ang_vels[slot].to_vec3f();
		math::SimdDVec3 raw_vel = body_lin_vels[slot];
		if (dv_f32.length_sq() > 0.0f) {
			const math::SimdDVec3 dv = math::SimdDVec3::from_vec3f(dv_f32);
			if (rel_on && body_inv_masses[slot] > 0.0f) {
				const double m_kg = 1.0 / static_cast<double>(body_inv_masses[slot]);
				raw_vel = matter::relativity::apply_relativistic_impulse(body_lin_vels[slot], dv * m_kg, m_kg, c_light);
			} else {
				raw_vel = body_lin_vels[slot] + dv;
			}
		}
		const math::SimdDVec3 new_vel = mask_linear_dof(raw_vel, dof);
		const math::SimdDVec3 new_omega = mask_angular_dof(dw_f32.length_sq() > 0.0f ? (body_ang_vels[slot] + math::SimdDVec3::from_vec3f(dw_f32)) : body_ang_vels[slot], dof);
		const math::SimdVec3 pos_corr_f32 = local.pos - work.init_pos[b];
		body_lin_vels[slot] = new_vel;
		body_ang_vels[slot] = new_omega;
		work.pos_deltas[b] = (local_substeps > 1u) ? (proj_island.origin_vel.to_vec3f() * dt_f + pos_corr_f32) : (local.vel * dt_f + pos_corr_f32);
		if (slot < staged_deltas.size() && slot < staged_flags.size()) {
			math::SimdDVec3 delta = (local_substeps > 1u)
				? mask_linear_dof(proj_island.origin_vel * dt_sub + math::SimdDVec3::from_vec3f(pos_corr_f32), dof)
				: mask_linear_dof(new_vel * dt_sub + math::SimdDVec3::from_vec3f(pos_corr_f32), dof);
			if (rel_on) {
				const double max_d = c_light * std::sqrt(matter::relativity::kMaxBetaSq) * dt_sub;
				if (const double d_sq = delta.length_sq(); d_sq >= max_d * max_d && d_sq > 0.0) delta *= (max_d / std::sqrt(d_sq));
			}
			staged_deltas[slot] = delta;
			staged_flags[slot] = 1u;
		}
		if (local_substeps == 1u) {
			const math::SimdDVec3 l_int = (slot < body_internal_ang_moms.size()) ? body_internal_ang_moms[slot] : math::SimdDVec3::zero();
			integrate_rotation_with_rotor(body_rotations[slot], body_ang_vels[slot], body_inv_inertias[slot], dof, dt_sub, l_int, body_inertia_rots[slot]);
		}
		const math::SimdQuat drot = local.rot * work.init_rot[b].conjugate();
		if (1.0f - std::abs(drot.w()) > 1.0e-9f) body_rotations[slot] = (math::DQuat::from_quat_f32(drot) * body_rotations[slot]).normalized();
	}

	auto store_contact = [&](uint32_t k) noexcept {
		const uint32_t m_idx = all_contact_indices[island.contact_offset + k];
		const spatial::ContactManifold &orig = core.scratch_manifolds[m_idx];
		spatial::ContactManifold &lm = work.local_manifolds[k];
		lm.slot_a = orig.slot_a; lm.slot_b = orig.slot_b; core.scratch_manifolds[m_idx] = lm;
		spatial::ContactManifold cache_m = lm;
		if (cache_m.slot_a < core.bodies.size()) RelativeFrameProjector::project_manifold_to_origin(cache_m, core.bodies.positions()[cache_m.slot_a]);
		(void)core.manifold_cache.store_impulses_fast(cache_m);
	};
	if (island.contact_count >= kLargeIslandContactThreshold && inner_scheduler != nullptr) {
		inner_scheduler->parallel_for(island.contact_count, 64u, [&](uint32_t begin, uint32_t end) noexcept { for (uint32_t k = begin; k < end; ++k) store_contact(k); }, substrate::JobTier::Performance);
	} else { for (uint32_t k = 0u; k < island.contact_count; ++k) store_contact(k); }
	for (uint32_t k = 0u; k < island.constraint_count; ++k) {
		if (rigid::ConstraintEntry *dst = core.constraints.find(core.joint_meta[work.global_constraint_idx[k]].handle)) {
			const uint32_t oa = dst->desc.body_a, ob = dst->desc.body_b;
			const math::SimdVec3 ofa = dst->desc.fixed_point_a, ofb = dst->desc.fixed_point_b;
			*dst = work.local_constraints[k];
			dst->desc.body_a = oa; dst->desc.body_b = ob; dst->desc.fixed_point_a = ofa; dst->desc.fixed_point_b = ofb;
		}
	}
}

void update_post_solve_island_sleep(WorldCore &core, float dt_sub_f) noexcept {
	const IslandBuildConfig &cfg = core.island_config;
	if (!cfg.allow_sleep || !std::isfinite(dt_sub_f) || dt_sub_f <= 0.0f) return;
	const double lin_sq = static_cast<double>(cfg.sleep_linear_threshold) * cfg.sleep_linear_threshold;
	const double ang_sq = static_cast<double>(cfg.sleep_angular_threshold) * cfg.sleep_angular_threshold;
	const auto positions = core.bodies.positions(); const auto lin_vels = core.bodies.linear_velocities();
	const auto ang_vels = core.bodies.angular_velocities(); const auto inv_masses = core.bodies.inv_masses();
	const auto mtypes = core.bodies.motion_types(); const auto body_frames = core.bodies.frames();
	const auto can_sleep_flags = core.bodies.can_sleep_flags(); auto sleep_timers = core.bodies.sleep_timers();
	auto island_ids = core.bodies.island_ids(); const auto all_slots = core.islands.body_slots();
	const auto gj_flags = core.scratch_ground_joint_flags.span();
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static), kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);
	bool any_slept = false;

	for (uint32_t ii = 0u; ii < static_cast<uint32_t>(core.islands.islands().size()); ++ii) {
		const matter::IslandSlice &isl = core.islands.islands()[ii];
		if (isl.sleeping) continue;
		const uint32_t dyn_count = core.islands.dynamic_body_count(ii);
		if (dyn_count == 0u) continue;
		bool any_no_sleep = false;
		for (uint32_t k = 0u; k < dyn_count; ++k) {
			const uint32_t s = all_slots[isl.body_offset + k];
			if (s < can_sleep_flags.size() && can_sleep_flags[s] == 0u) { any_no_sleep = true; break; }
		}
		if (any_no_sleep) { for (uint32_t k = 0u; k < dyn_count; ++k) if (const uint32_t s = all_slots[isl.body_offset + k]; sleep_timers[s] != 0.0f) sleep_timers[s] = 0.0f; continue; }
		if (!cfg.allow_free_body_sleep && isl.contact_count == 0u && isl.constraint_count == 0u && core.scratch_ground_joints.empty()) {
			for (uint32_t k = 0u; k < dyn_count; ++k) if (const uint32_t s = all_slots[isl.body_offset + k]; sleep_timers[s] != 0.0f) sleep_timers[s] = 0.0f;
			continue;
		}
		bool has_ground_joint = false;
		if (!core.scratch_ground_joints.empty()) {
			for (uint32_t k = 0u; k < dyn_count && !has_ground_joint; ++k)
				if (const uint32_t s = all_slots[isl.body_offset + k]; s < gj_flags.size() && gj_flags[s] != 0u) has_ground_joint = true;
		}
		if (!cfg.allow_free_body_sleep && !has_ground_joint && isl.contact_count == 0u && isl.constraint_count == 0u) {
			for (uint32_t k = 0u; k < dyn_count; ++k) if (const uint32_t s = all_slots[isl.body_offset + k]; sleep_timers[s] != 0.0f) sleep_timers[s] = 0.0f;
			continue;
		}
		math::SimdDVec3 sum_p = math::SimdDVec3::zero(), sum_v = math::SimdDVec3::zero();
		double sum_m = 0.0;
		for (uint32_t k = 0u; k < dyn_count; ++k) {
			const uint32_t s = all_slots[isl.body_offset + k];
			sum_v += lin_vels[s];
			if (const double im = static_cast<double>(inv_masses[s]); im > 0.0) { const double m = 1.0 / im; sum_p += lin_vels[s] * m; sum_m += m; }
		}
		const math::SimdDVec3 post_ov = (sum_m > 0.0) ? (sum_p / sum_m) : (sum_v / static_cast<double>(dyn_count));
		const uint32_t non_dyn_count = isl.body_count - dyn_count, non_dyn_begin = isl.body_offset + dyn_count;
		bool all_quiet = true;
		for (uint32_t k = 0u; k < dyn_count && all_quiet; ++k) {
			const uint32_t s = all_slots[isl.body_offset + k];
			const math::SimdDVec3 v = lin_vels[s], w = ang_vels[s];
			math::SimdDVec3 v_ref = post_ov, w_ref = math::SimdDVec3::zero();
			bool has_frame_ref = false;
			if (const FrameHandle fh = body_frames[s]; fh.is_valid()) {
				if (const Result<matter::FrameWorldState> ws_res = core.frames.world_state(fh); ws_res.ok()) {
					const matter::FrameWorldState &ws = ws_res.value();
					w_ref = ws.orientation.rotate(ws.omega_local);
					v_ref = ws.vel + math::SimdDVec3::cross(w_ref, positions[s] - ws.origin);
					has_frame_ref = true;
				}
			}
			if (has_frame_ref) {
				if ((v - v_ref).length_sq() > lin_sq || (w - w_ref).length_sq() > ang_sq) { all_quiet = false; break; }
			} else if (has_ground_joint) {
				if (v.length_sq() > lin_sq || w.length_sq() > ang_sq) { all_quiet = false; break; }
			} else if (non_dyn_count == 0u && post_ov.length_sq() > lin_sq) {
				all_quiet = false; break;
			} else if ((v - post_ov).length_sq() > lin_sq || w.length_sq() > ang_sq) {
				bool matched_support = false;
				for (uint32_t j = 0u; j < non_dyn_count; ++j) {
					const uint32_t nd = all_slots[non_dyn_begin + j];
					if ((mtypes[nd] == kKinematic || mtypes[nd] == kStatic) && (ang_vels[nd].length_sq() > 0.0 || lin_vels[nd].length_sq() > 0.0)) {
						const math::SimdDVec3 ref_v = lin_vels[nd] + math::SimdDVec3::cross(ang_vels[nd], positions[s] - positions[nd]);
						if ((v - ref_v).length_sq() <= lin_sq && (w - ang_vels[nd]).length_sq() <= ang_sq) { matched_support = true; break; }
					}
				}
				if (!matched_support) { all_quiet = false; break; }
			}
			for (uint32_t j = 0u; j < non_dyn_count; ++j) {
				const uint32_t nd = all_slots[non_dyn_begin + j];
				if (mtypes[nd] == kStatic || mtypes[nd] == kKinematic) {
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
	core.constraints.begin_step_reactions();
	core.contact_events.clear();
	const double dt_sub = dt / static_cast<double>(substeps);
	const float dt_sub_f = static_cast<float>(dt_sub);
	substrate::AdaptiveBudget last_budget{};
	core.user_wrenches_snapshotted = false;
	if (substeps > 1u) snapshot_user_wrenches(core);

	for (uint32_t sub = 0u; sub < substeps; ++sub) {
		last_budget = core.thermal.evaluate_budget(to_power_mode(core.power_profile), core.gpu_render_active);
		core.step_allow_all_cores = last_budget.allow_all_core_fanout; core.scheduler.set_all_core_burst(core.step_allow_all_cores);
		const substrate::JobTier all_tier = core.step_allow_all_cores ? substrate::JobTier::All : substrate::JobTier::Performance;
		core.telemetry.set_thermal_state(to_thermal_state(last_budget.thermal_level));
		core.telemetry.set_low_power_mode(last_budget.low_power_mode);

		// Keep frame-attached Static/Kinematic bodies at time t during narrowphase, solve, and CCD.
		sync_frame_attached_bodies(core);
		pre_integrate_and_kick_verlet(core, dt_sub);
		if (core.bodies.active_count() < core.bodies.nonstatic_count()) {
			(void)propagate_wake_flood_fill(core.bodies, core.shapes, core.broadphase, core.scratch_wake_queue, core.bodies.active_slots(), 0.05);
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
			if (const ErrorCode err = core.scratch_edges.try_push_back(matter::ConstraintEdge{sa, sb, mi}); err != ErrorCode::Ok) {
				clear_user_wrenches(core);
				return err;
			}
			if (sa == kInvalidIndex || sb == kInvalidIndex) {
				if (const ErrorCode err = core.scratch_ground_joints.try_push_back(mi); err != ErrorCode::Ok) {
					clear_user_wrenches(core);
					return err;
				}
			}
		}

		{
			core::ScopedTimer timer(core.telemetry, core::StepPhase::Broadphase);
			core.broadphase.find_overlapping_pairs(core.bodies, core.scratch_pairs, &core.scheduler,
				(core.bodies.active_count() >= 512u) ? all_tier : substrate::JobTier::Performance);
		}
		bool any_auto_ablation = false;
		for (const TerrainEntry &te : core.terrains.dense_span()) if (te.terrain.auto_ablation_enabled()) { any_auto_ablation = true; break; }
		core.scratch_thermal_pairs.clear();
		core.scratch_ablation_events.clear();
		{
			core::ScopedTimer timer(core.telemetry, core::StepPhase::Narrowphase);
			core.narrowphase.collide_pairs(core.scratch_pairs.span(), core.bodies, core.shapes,
				core.materials, core.scratch_manifolds, &core.scheduler, core.scratch_np,
				(core.scratch_pairs.size() >= 256u) ? all_tier : substrate::JobTier::Performance);
			const auto is_sensor = core.bodies.is_sensor_flags();
			const auto body_mats = core.bodies.materials();
			auto body_vels = core.bodies.linear_velocities();
			const auto mtypes = core.bodies.motion_types();
			const auto inv_masses = core.bodies.inv_masses();
			const auto dof_masks = core.bodies.dof_masks();
			const std::size_t bc = core.bodies.size();
			const bool has_joints = !core.constraints.empty();
			const bool rel_on = core.enable_relativity;
			const double rel_v_thr_sq = rel_on ? (0.01 * core.speed_of_light) * (0.01 * core.speed_of_light) : 0.0;
			const double rel_abs_thr_sq = rel_on ? (0.1 * core.speed_of_light) * (0.1 * core.speed_of_light) : 0.0;
			const uint8_t kDyn = static_cast<uint8_t>(matter::MotionType::Dynamic);
			uint32_t raw_count = static_cast<uint32_t>(core.scratch_manifolds.size());
			uint32_t write = 0u;
			for (uint32_t i = 0u; i < raw_count; ++i) {
				const spatial::ContactManifold &m = core.scratch_manifolds[i];
				if (m.point_count == 0u) continue;
				if (has_joints && core.constraints.has_non_colliding_joint(m.slot_a, m.slot_b)) continue;
				const bool sensor_pair = (m.slot_a < bc && is_sensor[m.slot_a] != 0u) ||
				                         (m.slot_b < bc && is_sensor[m.slot_b] != 0u);
				if (sensor_pair) {
					if (core.contact_events.size() < kMaxContactEventsPerStep) {
						uint32_t best_pt = 0u;
						for (uint32_t p = 1u; p < m.point_count; ++p) if (m.points[p].penetration > m.points[best_pt].penetration) best_pt = p;
						const spatial::ContactPoint &cp = m.points[best_pt];
						matter::ContactEvent ev{};
						ev.world_point = m.base_origin.translated(math::SimdDVec3::from_vec3f((cp.local_a + cp.local_b) * 0.5f));
						ev.world_normal = m.normal;
						ev.body_a = (m.slot_a < bc) ? core.bodies.handle_at_slot(m.slot_a) : BodyHandle::invalid();
						ev.body_b = (m.slot_b < bc) ? core.bodies.handle_at_slot(m.slot_b) : BodyHandle::invalid();
						ev.sub_shape_a = m.sub_a; ev.sub_shape_b = m.sub_b;
						ev.material_a = (m.slot_a < bc) ? body_mats[m.slot_a] : kDefaultMaterialId;
						ev.material_b = (m.slot_b < bc) ? body_mats[m.slot_b] : kDefaultMaterialId;
						ev.penetration_depth = cp.penetration; ev.is_sensor = true; ev.is_new = true;
						ev.closing_speed = (m.slot_a < bc && m.slot_b < bc)
							? std::max(0.0f, static_cast<float>(math::SimdDVec3::dot(body_vels[m.slot_a] - body_vels[m.slot_b], math::SimdDVec3::from_vec3f(m.normal)))) : 0.0f;
						(void)core.contact_events.try_push_back(ev);
					}
					continue;
				}
				if (rel_on) {
					const bool a_ok = (m.slot_a < bc), b_ok = (m.slot_b < bc);
					const math::SimdDVec3 va = a_ok ? body_vels[m.slot_a] : math::SimdDVec3::zero();
					const math::SimdDVec3 vb = b_ok ? body_vels[m.slot_b] : math::SimdDVec3::zero();
					if ((va - vb).length_sq() > rel_v_thr_sq || va.length_sq() > rel_abs_thr_sq || vb.length_sq() > rel_abs_thr_sq) {
						const math::SimdDVec3 n = math::SimdDVec3::from_vec3f(m.normal).normalized_or(math::SimdDVec3::unit_y());
						const bool da = a_ok && mtypes[m.slot_a] == kDyn && inv_masses[m.slot_a] > 0.0f && can_rel_dyn(dof_masks[m.slot_a], n);
						const bool db = b_ok && mtypes[m.slot_b] == kDyn && inv_masses[m.slot_b] > 0.0f && can_rel_dyn(dof_masks[m.slot_b], n);
						const rigid::RelativisticCollisionResult rel = rigid::resolve_relativistic_pair_collision(
							va, da ? (1.0 / static_cast<double>(inv_masses[m.slot_a])) : 0.0, da,
							vb, db ? (1.0 / static_cast<double>(inv_masses[m.slot_b])) : 0.0, db,
							n, static_cast<double>(m.restitution), core.speed_of_light);
						if (rel.resolved) {
							if (da) body_vels[m.slot_a] = mask_linear_dof(rel.new_vel_a, dof_masks[m.slot_a]);
							if (db) body_vels[m.slot_b] = mask_linear_dof(rel.new_vel_b, dof_masks[m.slot_b]);
							const BodyHandle ha = a_ok ? core.bodies.handle_at_slot(m.slot_a) : BodyHandle::invalid();
							const BodyHandle hb = b_ok ? core.bodies.handle_at_slot(m.slot_b) : BodyHandle::invalid();
							if (!core.thermal_rad.is_empty()) {
								record_thermal_contact_pair(core, m.slot_a, m.slot_b, ha, hb, std::max(0.0, rel.energy_before_j - rel.energy_after_j), dt_sub);
							}
							if (any_auto_ablation) {
								if (const double vn = math::SimdDVec3::dot(va - vb, n); vn > 5.0) {
									const spatial::ContactPoint &cp = m.points[0u];
									matter::ContactEvent aev{};
									aev.world_point = m.base_origin.translated(math::SimdDVec3::from_vec3f((cp.local_a + cp.local_b) * 0.5f));
									aev.world_normal = m.normal; aev.body_a = ha; aev.body_b = hb;
									aev.closing_speed = static_cast<float>(vn); aev.is_new = true;
									(void)core.scratch_ablation_events.try_push_back(aev);
								}
							}
							continue;
						}
					}
				}
				if (write != i) core.scratch_manifolds[write] = m;
				++write;
			}
			if (write != raw_count) (void)core.scratch_manifolds.try_resize(write);
			const uint32_t m_count = write;
			if (m_count >= 512u) {
				core.scheduler.parallel_for(m_count, 64u, [&](uint32_t begin, uint32_t end) noexcept {
					for (uint32_t i = begin; i < end; ++i) (void)core.manifold_cache.warm_start_manifold(core.scratch_manifolds[i]);
				}, (m_count >= 1024u) ? all_tier : substrate::JobTier::Performance);
			} else {
				for (uint32_t i = 0u; i < m_count; ++i) (void)core.manifold_cache.warm_start_manifold(core.scratch_manifolds[i]);
			}
		}

		{
			core::ScopedTimer timer(core.telemetry, core::StepPhase::Solver);
			const std::size_t body_count = core.bodies.size();
			if (core.scratch_pos_deltas.try_resize(body_count, math::SimdDVec3::zero()) != ErrorCode::Ok ||
			    core.scratch_has_pos_delta.try_resize(body_count, 0u) != ErrorCode::Ok) { clear_user_wrenches(core); return ErrorCode::OutOfMemory; }
			std::fill(core.scratch_has_pos_delta.begin(), core.scratch_has_pos_delta.end(), uint8_t{0u});
			if (!core.scratch_ground_joints.empty()) {
				if (core.scratch_ground_joint_flags.try_resize(body_count, 0u) != ErrorCode::Ok) { clear_user_wrenches(core); return ErrorCode::OutOfMemory; }
				std::fill(core.scratch_ground_joint_flags.begin(), core.scratch_ground_joint_flags.end(), uint8_t{0u});
				for (const uint32_t mi : core.scratch_ground_joints.span()) {
					const rigid::ConstraintEntry *ce = core.constraints.find(core.joint_meta[mi].handle);
					if (ce == nullptr) continue;
					if (ce->desc.body_a != kInvalidIndex && ce->desc.body_a < body_count) core.scratch_ground_joint_flags[ce->desc.body_a] = 1u;
					if (ce->desc.body_b != kInvalidIndex && ce->desc.body_b < body_count) core.scratch_ground_joint_flags[ce->desc.body_b] = 1u;
				}
			}
			if (const ErrorCode err = core.islands.build(core.bodies, core.scratch_manifolds.span(), core.scratch_edges.span(), core.island_config); err != ErrorCode::Ok) { clear_user_wrenches(core); return err; }
			if (!core.islands.woken_slots().empty()) (void)propagate_wake_flood_fill(core.bodies, core.shapes, core.broadphase, core.scratch_wake_queue, core.islands.woken_slots(), 0.05);
			const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
			const uint8_t kLinearCast = static_cast<uint8_t>(matter::MotionQuality::LinearCast);
			const auto active_slots = core.bodies.active_slots();
			const auto mqual = core.bodies.motion_qualities();
			bool any_linear_cast = false;
			for (const uint32_t s : active_slots) if (s < body_count && mqual[s] == kLinearCast) { any_linear_cast = true; break; }
			core.scratch_rot_saved_slots.clear();
			if (any_linear_cast) {
				if (core.scratch_prev_rot.try_resize(body_count, math::DQuat::identity()) != ErrorCode::Ok) { clear_user_wrenches(core); return ErrorCode::OutOfMemory; }
				const auto rots = core.bodies.rotations(); const auto mt = core.bodies.motion_types();
				for (const uint32_t s : active_slots) if (s < body_count && mt[s] == kDynamic) { if (core.scratch_rot_saved_slots.try_push_back(s) != ErrorCode::Ok) { clear_user_wrenches(core); return ErrorCode::OutOfMemory; } core.scratch_prev_rot[s] = rots[s]; }
			}
			const auto isl_span = core.islands.islands();
			const uint32_t island_count = static_cast<uint32_t>(isl_span.size());
			const bool use_verlet = (core.gravity.source_count() > 0u);
			core.scratch_large_islands.clear(); core.scratch_small_islands.clear();
			uint32_t free_begin = island_count, free_count = 0u;
			for (uint32_t ii = 0u; ii < island_count; ++ii) {
				const matter::IslandSlice &isl = isl_span[ii];
				if (isl.contact_count == 0u && isl.constraint_count == 0u) {
					if (use_verlet) integrate_free_island_f64(core, ii, dt_sub);
					else { if (free_begin == island_count) free_begin = ii; ++free_count; }
					continue;
				}
				auto &dst = (isl.contact_count >= kLargeIslandContactThreshold) ? core.scratch_large_islands : core.scratch_small_islands;
				if (const ErrorCode err = dst.try_push_back(ii); err != ErrorCode::Ok) { clear_user_wrenches(core); return err; }
			}
			if (free_count > 0u) {
				const auto all_slots = core.islands.body_slots();
				auto b_pos = core.bodies.positions(); auto b_rot = core.bodies.rotations();
				auto b_lv = core.bodies.linear_velocities(); auto b_av = core.bodies.angular_velocities();
				const auto b_ii = core.bodies.inv_inertia_diags(); const auto b_ir = core.bodies.inertia_rots();
				const auto b_l = core.bodies.internal_ang_moms(); const auto b_dof = core.bodies.dof_masks();
				const auto b_mt = core.bodies.motion_types();
				auto sd = core.scratch_pos_deltas.span(); auto sf = core.scratch_has_pos_delta.span();
				auto run_free = [&](uint32_t begin, uint32_t end) noexcept {
					for (uint32_t ii = begin; ii < end; ++ii) {
						const matter::IslandSlice &isl = isl_span[ii];
						if (isl.contact_count != 0u || isl.constraint_count != 0u) continue;
						const uint32_t dc = core.islands.dynamic_body_count(ii);
						for (uint32_t k = 0u; k < dc; ++k) {
							const uint32_t s = all_slots[isl.body_offset + k];
							if (s >= body_count || b_mt[s] != kDynamic) continue;
							const uint8_t dof = b_dof[s];
							const math::SimdDVec3 disp = mask_linear_dof(b_lv[s] * dt_sub, dof);
							if (!any_linear_cast) b_pos[s].advance(disp);
							else if (s < sd.size() && s < sf.size()) { sd[s] = disp; sf[s] = 1u; }
							if ((dof & matter::kDofRotationMask) == 0u) { if (b_av[s].length_sq() != 0.0) b_av[s] = math::SimdDVec3::zero(); }
							else if (b_av[s].length_sq() != 0.0) integrate_rotation_with_rotor(b_rot[s], b_av[s], b_ii[s], dof, dt_sub, (s < b_l.size()) ? b_l[s] : math::SimdDVec3::zero(), b_ir[s]);
						}
					}
				};
				if (free_count >= 256u) core.scheduler.parallel_for(island_count - free_begin, 32u, [&](uint32_t b, uint32_t e) noexcept { run_free(free_begin + b, free_begin + e); }, (free_count >= 512u) ? all_tier : substrate::JobTier::Performance);
				else run_free(free_begin, island_count);
			}
			const uint32_t large_count = static_cast<uint32_t>(core.scratch_large_islands.size());
			const uint32_t small_count = static_cast<uint32_t>(core.scratch_small_islands.size());
			const std::size_t work_needed = std::max<std::size_t>(1u, static_cast<std::size_t>(large_count) + small_count);
			if (core.scratch_island_work.size() < work_needed) core.scratch_island_work.resize(work_needed);
			for (uint32_t idx = 0u; idx < large_count; ++idx)
				solve_single_island(core, core.scratch_large_islands[idx], core.scratch_island_work[idx], dt_sub, last_budget, &core.scheduler);
			if (small_count >= 2u) {
				core.scheduler.parallel_for(small_count, 1u, [&](uint32_t begin, uint32_t end) noexcept {
					for (uint32_t idx = begin; idx < end; ++idx)
						solve_single_island(core, core.scratch_small_islands[idx], core.scratch_island_work[large_count + idx], dt_sub, last_budget, nullptr);
				}, (small_count >= 16u) ? all_tier : substrate::JobTier::Performance);
			} else if (small_count == 1u) {
				solve_single_island(core, core.scratch_small_islands[0u], core.scratch_island_work[large_count], dt_sub, last_budget, &core.scheduler);
			}
			if (any_linear_cast) {
				auto rots = core.bodies.rotations(); const auto saved = core.scratch_rot_saved_slots.span();
				for (const uint32_t s : saved) std::swap(rots[s], core.scratch_prev_rot[s]);
				apply_ccd_and_positions(core, dt_sub);
				for (const uint32_t s : saved) rots[s] = core.scratch_prev_rot[s];
			} else {
				core.scratch_ccd_impacts.clear();
				if (!core.scratch_ccd_handled.empty()) std::fill(core.scratch_ccd_handled.begin(), core.scratch_ccd_handled.end(), uint8_t{0u});
				auto b_pos = core.bodies.positions(); const auto mt = core.bodies.motion_types();
				const auto sd = core.scratch_pos_deltas.span(); const auto sf = core.scratch_has_pos_delta.span();
				for (const uint32_t s : active_slots) if (s < sf.size() && sf[s] != 0u && mt[s] == kDynamic) b_pos[s].advance(sd[s]);
			}
			advance_unattached_kinematics_post_ccd(core, dt_sub, core.scratch_ccd_handled.span());
			(void)core.frames.advance_frames(dt_sub);
			sync_frame_attached_bodies(core);
			finish_free_body_verlet_kicks(core, dt_sub);
			core.scratch_impacts.clear();
			for (uint32_t idx = 0u; idx < large_count + small_count; ++idx) {
				const auto &work = core.scratch_island_work[idx];
				core.scratch_impacts.insert(core.scratch_impacts.end(), work.impacts.begin(), work.impacts.end());
				append_solved_contacts(core, work.solved_contacts.span(), dt_sub, any_auto_ablation);
			}
			update_post_solve_island_sleep(core, dt_sub_f);
		}
		core.manifold_cache.finalize_and_swap();
		core.scratch_broken_joints.clear();
		(void)rigid::ConstraintSolver::check_breakage(core.constraints.dense_span(), dt_sub_f, core.scratch_broken_joints);
		core.scratch_dirty_terrain.clear();
		route_terrain_impacts(core, core.scratch_ccd_impacts.span());
		route_terrain_impacts(core, core.scratch_impacts);
		if (any_auto_ablation && (!core.scratch_ablation_events.empty() || !core.scratch_ccd_impacts.empty())) {
			process_auto_ablation(core, core.scratch_ablation_events.span(), core.scratch_ccd_impacts.span());
		}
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

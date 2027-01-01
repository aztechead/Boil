// Boil Physics Engine — Layer 6 Island, Remap, Sleep & Free-Singleton Fast Paths
// SPDX-License-Identifier: MIT

#include "L6_world/island_fast_paths.hpp"

#include "L3_matter/relativity.hpp"
#include "L6_world/relative_frame_projector.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace boil::world {

namespace {

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_linear_dof(math::SimdDVec3 v, uint8_t dof) noexcept {
	return math::SimdDVec3(
		(dof & matter::kDofTx) ? v.x() : 0.0,
		(dof & matter::kDofTy) ? v.y() : 0.0,
		(dof & matter::kDofTz) ? v.z() : 0.0);
}

void prepare_direct_slot_map(IslandScratch &work, uint32_t real_body_count, std::size_t world_body_count) noexcept {
	if (real_body_count <= kHashSlotThreshold || world_body_count == 0u) {
		work.use_direct_slot_map = false;
		return;
	}
	if (work.slot_to_local.size() < world_body_count) {
		work.slot_to_local.resize(world_body_count, kInvalidIndex);
	}
	if (work.slot_to_local_gen.size() < world_body_count) {
		work.slot_to_local_gen.resize(world_body_count, 0u);
	}
	if (++work.slot_gen_cur == 0u) {
		std::fill(work.slot_to_local_gen.begin(), work.slot_to_local_gen.end(), 0u);
		work.slot_gen_cur = 1u;
	}
	work.use_direct_slot_map = true;
}

} // namespace

ErrorCode ensure_and_advance_pos_delta_gen(
	WorldCore &core, std::size_t body_count, bool any_linear_cast) noexcept
{
	if (core.scratch_pos_deltas.try_resize(body_count, math::SimdDVec3::zero()) != ErrorCode::Ok ||
	    core.scratch_has_pos_delta.try_resize(body_count, uint8_t{0u}) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}
	if (any_linear_cast) {
		if (core.scratch_prev_rot.try_resize(body_count, math::DQuat::identity()) != ErrorCode::Ok ||
		    core.scratch_rot_dirty.try_resize(body_count, uint8_t{0u}) != ErrorCode::Ok) {
			return ErrorCode::OutOfMemory;
		}
	}
	if (++core.pos_delta_gen_cur == 0u) {
		std::fill(core.scratch_has_pos_delta.begin(), core.scratch_has_pos_delta.end(), uint8_t{0u});
		if (!core.scratch_rot_dirty.empty()) {
			std::fill(core.scratch_rot_dirty.begin(), core.scratch_rot_dirty.end(), uint8_t{0u});
		}
		core.pos_delta_gen_cur = 1u;
	}
	return ErrorCode::Ok;
}

ErrorCode project_island_to_local_fast(
	WorldCore &core,
	const matter::IslandSlice &proj_island,
	std::span<const uint32_t> all_body_slots,
	IslandScratch &work,
	double dt_sub,
	substrate::JobScheduler *inner_scheduler,
	substrate::JobTier island_tier) noexcept
{
	const uint32_t real_body_count = proj_island.body_count;
	const std::size_t world_body_count = core.bodies.size();
	if (proj_island.body_offset > all_body_slots.size() ||
	    real_body_count > all_body_slots.size() - proj_island.body_offset) {
		return ErrorCode::InvalidArgument;
	}

	prepare_direct_slot_map(work, real_body_count, world_body_count);
	const bool use_direct = work.use_direct_slot_map;
	const uint32_t gen = work.slot_gen_cur;
	uint32_t *const slot_map = use_direct ? work.slot_to_local.data() : nullptr;
	uint32_t *const slot_gen = use_direct ? work.slot_to_local_gen.data() : nullptr;

	const bool has_grav_sources = (core.gravity.source_count() > 0u);
	const math::SimdDVec3 uniform_g_dv = (dt_sub > 0.0 && !has_grav_sources)
		? (core.gravity.uniform_gravity() * dt_sub)
		: math::SimdDVec3::zero();
	const auto grav_accels = core.scratch_verlet_grav.span();
	const bool use_grav_buf = (dt_sub > 0.0 && has_grav_sources && !grav_accels.empty());

	std::atomic<bool> any_invalid{false};
	auto project_range = [&](uint32_t begin, uint32_t end) noexcept {
		bool local_invalid = false;
		for (uint32_t b = begin; b < end; ++b) {
			const uint32_t slot = all_body_slots[proj_island.body_offset + b];
			if (slot >= world_body_count) {
				local_invalid = true;
				continue;
			}
			const math::SimdDVec3 g_dv = use_grav_buf
				? ((slot < grav_accels.size()) ? (grav_accels[slot] * dt_sub) : math::SimdDVec3::zero())
				: uniform_g_dv;
			const matter::LocalSolverBody lb = RelativeFrameProjector::project_body(
				slot, core.bodies, proj_island.origin_pos, proj_island.origin_vel, g_dv);
			work.local_bodies[b] = lb;
			work.init_pos[b] = lb.pos;
			work.init_rot[b] = lb.rot;
			if (use_direct) {
				slot_map[slot] = b;
				slot_gen[slot] = gen;
			}
		}
		if (local_invalid) any_invalid.store(true, std::memory_order_relaxed);
	};

	if (real_body_count >= kParallelProjectThreshold && inner_scheduler != nullptr) {
		inner_scheduler->parallel_for(real_body_count, 64u, project_range, island_tier);
	} else {
		project_range(0u, real_body_count);
	}
	return any_invalid.load(std::memory_order_relaxed) ? ErrorCode::InvalidHandle : ErrorCode::Ok;
}

void remap_island_contacts_fast(
	WorldCore &core,
	const matter::IslandSlice &proj_island,
	std::span<const uint32_t> all_contact_indices,
	IslandScratch &work,
	std::span<const matter::LocalSolverBody> real_lb_span,
	substrate::JobScheduler *inner_scheduler,
	substrate::JobTier island_tier) noexcept
{
	const uint32_t contact_count = proj_island.contact_count;
	const auto all_manifolds = core.scratch_manifolds.span();
	const matter::SpacePos origin = proj_island.origin_pos;
	auto remap_range = [&](uint32_t begin, uint32_t end) noexcept {
		for (uint32_t k = begin; k < end; ++k) {
			const uint32_t m_idx = all_contact_indices[proj_island.contact_offset + k];
			spatial::ContactManifold m = all_manifolds[m_idx];
			RelativeFrameProjector::project_manifold_to_origin(m, origin);
			m.slot_a = find_local_body_index_fast(work, real_lb_span, m.slot_a);
			m.slot_b = find_local_body_index_fast(work, real_lb_span, m.slot_b);
			work.local_manifolds[k] = m;
		}
	};
	if (contact_count >= kLargeIslandContactThreshold && inner_scheduler != nullptr) {
		inner_scheduler->parallel_for(contact_count, 64u, remap_range, island_tier);
	} else {
		remap_range(0u, contact_count);
	}
}

void integrate_free_singletons_fast(
	WorldCore &core,
	double dt_sub,
	bool any_linear_cast,
	substrate::JobTier all_tier,
	bool &out_any_free_rot_dirty) noexcept
{
	out_any_free_rot_dirty = false;
	const auto free_slots = core.islands.free_slots();
	const uint32_t free_count = static_cast<uint32_t>(free_slots.size());
	if (free_count == 0u || dt_sub <= 0.0) return;

	const std::size_t body_count = core.bodies.size();
	auto b_pos = core.bodies.positions();
	auto b_rot = core.bodies.rotations();
	auto b_lv = core.bodies.linear_velocities();
	auto b_av = core.bodies.angular_velocities();
	const auto b_im = core.bodies.inv_masses();
	const auto b_ii = core.bodies.inv_inertia_diags();
	const auto b_ir = core.bodies.inertia_rots();
	const auto b_l = core.bodies.internal_ang_moms();
	const auto b_dof = core.bodies.dof_masks();
	const auto b_mt = core.bodies.motion_types();
	auto sleep_timers = core.bodies.sleep_timers();
	const auto verlet_grav = core.scratch_verlet_grav.span();
	auto free_flags = core.scratch_free_body_flags.span();
	auto sd = core.scratch_pos_deltas.span();
	auto sf = core.scratch_has_pos_delta.span();
	auto prev_rot = core.scratch_prev_rot.span();
	auto rot_dirty = core.scratch_rot_dirty.span();

	const bool use_verlet = (core.gravity.source_count() > 0u);
	const bool clear_free_timers = core.island_config.allow_sleep && !core.island_config.allow_free_body_sleep;
	const uint8_t pd_gen = core.pos_delta_gen_cur;
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const double half_dt = 0.5 * dt_sub;

	std::atomic<bool> any_rot_dirty{false};
	auto run_range = [&](uint32_t begin, uint32_t end) noexcept {
		bool local_rot_dirty = false;
		for (uint32_t i = begin; i < end; ++i) {
			const uint32_t s = free_slots[i];
			if (s >= body_count || b_mt[s] != kDynamic) continue;
			const uint8_t dof = b_dof[s];
			math::SimdDVec3 v = b_lv[s];
			if (use_verlet && s < verlet_grav.size() && s < free_flags.size()) {
				if (core.enable_relativity && b_im[s] > 0.0f) {
					const double m = 1.0 / static_cast<double>(b_im[s]);
					v = mask_linear_dof(matter::relativity::apply_relativistic_impulse(
						v, verlet_grav[s] * (-m * half_dt), m, core.speed_of_light), dof);
				} else {
					v = mask_linear_dof(v - verlet_grav[s] * half_dt, dof);
				}
				b_lv[s] = v;
				free_flags[s] = 1u;
			}
			const math::SimdDVec3 disp = mask_linear_dof(v * dt_sub, dof);
			if (!any_linear_cast && !use_verlet) {
				b_pos[s].advance(disp);
			} else if (s < sd.size() && s < sf.size()) {
				sd[s] = disp;
				sf[s] = pd_gen;
			}
			if ((dof & matter::kDofRotationMask) == 0u) {
				if (b_av[s].length_sq() != 0.0) b_av[s] = math::SimdDVec3::zero();
			} else if (b_av[s].length_sq() != 0.0) {
				const math::SimdDVec3 l_int = (s < b_l.size()) ? b_l[s] : math::SimdDVec3::zero();
				if (any_linear_cast && s < prev_rot.size() && s < rot_dirty.size()) {
					math::DQuat q_new = b_rot[s];
					integrate_rotation_with_rotor(q_new, b_av[s], b_ii[s], dof, dt_sub, l_int, b_ir[s]);
					prev_rot[s] = q_new;
					rot_dirty[s] = pd_gen;
					local_rot_dirty = true;
				} else {
					integrate_rotation_with_rotor(b_rot[s], b_av[s], b_ii[s], dof, dt_sub, l_int, b_ir[s]);
				}
			}
			if (clear_free_timers && sleep_timers[s] != 0.0f) sleep_timers[s] = 0.0f;
		}
		if (local_rot_dirty) any_rot_dirty.store(true, std::memory_order_relaxed);
	};

	if (free_count >= 256u) {
		const substrate::JobTier tier =
			(all_tier == substrate::JobTier::All && core.scheduler.should_use_all_cores(free_count, 64u))
				? substrate::JobTier::All
				: substrate::JobTier::Performance;
		core.scheduler.parallel_for(free_count, 64u, run_range, tier);
	} else {
		run_range(0u, free_count);
	}
	out_any_free_rot_dirty = any_rot_dirty.load(std::memory_order_relaxed);
}

ErrorCode save_connected_island_rots(WorldCore &core) noexcept {
	core.scratch_rot_saved_slots.clear();
	const auto rots = core.bodies.rotations();
	const auto mt = core.bodies.motion_types();
	const auto all_slots = core.islands.body_slots();
	const auto isl_span = core.islands.islands();
	const std::size_t body_count = core.bodies.size();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	for (uint32_t ii = 0u; ii < static_cast<uint32_t>(isl_span.size()); ++ii) {
		const matter::IslandSlice &isl = isl_span[ii];
		const uint32_t dc = core.islands.dynamic_body_count(ii);
		for (uint32_t k = 0u; k < dc; ++k) {
			const uint32_t s = all_slots[isl.body_offset + k];
			if (s >= body_count || mt[s] != kDynamic) continue;
			if (const ErrorCode err = core.scratch_rot_saved_slots.try_push_back(s); err != ErrorCode::Ok) {
				return err;
			}
			core.scratch_prev_rot[s] = rots[s];
		}
	}
	return ErrorCode::Ok;
}

void restore_dirty_free_rots(WorldCore &core) noexcept {
	auto rots = core.bodies.rotations();
	const auto prev_rot = core.scratch_prev_rot.span();
	const auto rot_dirty = core.scratch_rot_dirty.span();
	const auto handled = core.scratch_ccd_handled.span();
	const auto state_gen = core.scratch_ccd_state_gen.span();
	const auto rot_scale = core.scratch_ccd_rot_scale.span();
	const uint32_t cur_gen = core.ccd_state_gen_cur;
	const uint8_t pd_gen = core.pos_delta_gen_cur;
	for (const uint32_t s : core.islands.free_slots()) {
		if (s >= rot_dirty.size() || rot_dirty[s] != pd_gen) continue;
		const float sc = (s < handled.size() && handled[s] == 2u && s < state_gen.size() && state_gen[s] == cur_gen && s < rot_scale.size())
			? rot_scale[s] : 1.0f;
		if (sc <= 0.0f) continue;
		if (sc < 1.0f) {
			const math::DQuat &a = rots[s], &b = prev_rot[s];
			double cos_t = math::DQuat::dot(a, b);
			const math::DQuat b_adj = (cos_t < 0.0) ? math::DQuat(vnegq_f64(b.lo), vnegq_f64(b.hi)) : b;
			if (cos_t < 0.0) cos_t = -cos_t;
			const double t = static_cast<double>(sc);
			if (cos_t > 0.999995) {
				const float64x2_t w0 = vdupq_n_f64(1.0 - t), w1 = vdupq_n_f64(t);
				rots[s] = math::DQuat(vfmaq_f64(vmulq_f64(a.lo, w0), b_adj.lo, w1), vfmaq_f64(vmulq_f64(a.hi, w0), b_adj.hi, w1)).normalized_or_identity();
			} else {
				const double th = std::acos(std::clamp(cos_t, -1.0, 1.0)), inv_s = 1.0 / std::sin(th);
				const float64x2_t w0 = vdupq_n_f64(std::sin((1.0 - t) * th) * inv_s), w1 = vdupq_n_f64(std::sin(t * th) * inv_s);
				rots[s] = math::DQuat(vfmaq_f64(vmulq_f64(a.lo, w0), b_adj.lo, w1), vfmaq_f64(vmulq_f64(a.hi, w0), b_adj.hi, w1)).normalized_or_identity();
			}
		} else {
			rots[s] = prev_rot[s];
		}
	}
}

uint32_t select_sequential_large_island_count(
	const WorldCore &core,
	std::span<const matter::IslandSlice> isl_span,
	uint32_t large_count,
	uint32_t small_count) noexcept
{
	if (large_count < 2u) return large_count;
	// Thread-count-independent threshold guarantees bit-exact determinism across 1T, 2P+4E, 6P+12E, Ultra.
	// Islands >= 1024 contacts keep internal parallel coloring + 4-wide NEON AoSoA; smaller disjoint
	// islands run concurrently across cores with zero nested barriers.
	uint32_t seq_large = 0u;
	for (uint32_t idx = 0u; idx < large_count; ++idx) {
		if (isl_span[core.scratch_large_islands[idx]].contact_count >= 1024u) ++seq_large;
	}
	if ((large_count - seq_large) + small_count < 2u) return large_count;
	return seq_large;
}

void update_post_solve_island_sleep_fast(WorldCore &core, float dt_sub_f) noexcept {
	const IslandBuildConfig &cfg = core.island_config;
	if (!cfg.allow_sleep || !std::isfinite(dt_sub_f) || dt_sub_f <= 0.0f) return;
	const double lin_sq = static_cast<double>(cfg.sleep_linear_threshold) * cfg.sleep_linear_threshold;
	const double ang_sq = static_cast<double>(cfg.sleep_angular_threshold) * cfg.sleep_angular_threshold;
	const auto positions = core.bodies.positions();
	const auto lin_vels = core.bodies.linear_velocities();
	const auto ang_vels = core.bodies.angular_velocities();
	const auto inv_masses = core.bodies.inv_masses();
	const auto mtypes = core.bodies.motion_types();
	const auto body_frames = core.bodies.frames();
	const auto can_sleep_flags = core.bodies.can_sleep_flags();
	auto sleep_timers = core.bodies.sleep_timers();
	auto island_ids = core.bodies.island_ids();
	const auto all_slots = core.islands.body_slots();
	const auto gj_flags = core.scratch_ground_joint_flags.span();
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static);
	const uint8_t kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);
	const bool has_any_gj = !core.scratch_ground_joints.empty();
	bool any_slept = false;

	auto compute_post_ov = [&](uint32_t body_offset, uint32_t dyn_count) noexcept -> math::SimdDVec3 {
		math::SimdDVec3 sum_p = math::SimdDVec3::zero();
		math::SimdDVec3 sum_v = math::SimdDVec3::zero();
		double sum_m = 0.0;
		for (uint32_t k = 0u; k < dyn_count; ++k) {
			const uint32_t s = all_slots[body_offset + k];
			sum_v += lin_vels[s];
			if (const double im = static_cast<double>(inv_masses[s]); im > 0.0) {
				const double m = 1.0 / im;
				sum_p += lin_vels[s] * m;
				sum_m += m;
			}
		}
		return (sum_m > 0.0) ? (sum_p / sum_m) : (sum_v / static_cast<double>(dyn_count));
	};

	const auto isl_span = core.islands.islands();
	for (uint32_t ii = 0u; ii < static_cast<uint32_t>(isl_span.size()); ++ii) {
		const matter::IslandSlice &isl = isl_span[ii];
		if (isl.sleeping) continue;
		const uint32_t dyn_count = core.islands.dynamic_body_count(ii);
		if (dyn_count == 0u) continue;

		bool any_no_sleep = false;
		for (uint32_t k = 0u; k < dyn_count; ++k) {
			const uint32_t s = all_slots[isl.body_offset + k];
			if (s < can_sleep_flags.size() && can_sleep_flags[s] == 0u) { any_no_sleep = true; break; }
		}
		if (any_no_sleep) {
			for (uint32_t k = 0u; k < dyn_count; ++k) {
				const uint32_t s = all_slots[isl.body_offset + k];
				if (sleep_timers[s] != 0.0f) sleep_timers[s] = 0.0f;
			}
			continue;
		}
		bool has_ground_joint = false;
		if (has_any_gj) {
			for (uint32_t k = 0u; k < dyn_count && !has_ground_joint; ++k) {
				const uint32_t s = all_slots[isl.body_offset + k];
				if (s < gj_flags.size() && gj_flags[s] != 0u) has_ground_joint = true;
			}
		}
		if (!cfg.allow_free_body_sleep && !has_ground_joint && isl.contact_count == 0u && isl.constraint_count == 0u) {
			for (uint32_t k = 0u; k < dyn_count; ++k) {
				const uint32_t s = all_slots[isl.body_offset + k];
				if (sleep_timers[s] != 0.0f) sleep_timers[s] = 0.0f;
			}
			continue;
		}

		const uint32_t non_dyn_count = isl.body_count - dyn_count;
		const uint32_t non_dyn_begin = isl.body_offset + dyn_count;
		bool has_static_or_kin = false;
		bool all_non_dyn_static_rest = true;
		for (uint32_t j = 0u; j < non_dyn_count; ++j) {
			const uint32_t nd = all_slots[non_dyn_begin + j];
			if (mtypes[nd] == kStatic || mtypes[nd] == kKinematic) {
				has_static_or_kin = true;
				if (lin_vels[nd].length_sq() > 0.0 || ang_vels[nd].length_sq() > 0.0) {
					all_non_dyn_static_rest = false;
					break;
				}
			}
		}

		bool all_quiet = true;
		if (has_ground_joint || (has_static_or_kin && all_non_dyn_static_rest)) {
			// Fast O(dyn_count) pass: early-out before computing `1.0 / inv_m` island origin_vel.
			bool need_post_ov_check = false;
			for (uint32_t k = 0u; k < dyn_count; ++k) {
				const uint32_t s = all_slots[isl.body_offset + k];
				const math::SimdDVec3 v = lin_vels[s], w = ang_vels[s];
				bool has_frame_ref = false;
				if (const FrameHandle fh = body_frames[s]; fh.is_valid()) {
					if (const Result<matter::FrameWorldState> ws_res = core.frames.world_state(fh); ws_res.ok()) {
						const matter::FrameWorldState &ws = ws_res.value();
						const math::SimdDVec3 w_ref = ws.orientation.rotate(ws.omega_local);
						const math::SimdDVec3 v_ref = ws.vel + math::SimdDVec3::cross(w_ref, positions[s] - ws.origin);
						if ((v - v_ref).length_sq() > lin_sq || (w - w_ref).length_sq() > ang_sq) { all_quiet = false; break; }
						has_frame_ref = true;
					}
				}
				if (has_static_or_kin && (v.length_sq() > lin_sq || w.length_sq() > ang_sq)) { all_quiet = false; break; }
				if (!has_frame_ref && !has_ground_joint) {
					if (w.length_sq() > ang_sq) { all_quiet = false; break; }
					need_post_ov_check = true;
				} else if (has_ground_joint && !has_frame_ref && (v.length_sq() > lin_sq || w.length_sq() > ang_sq)) {
					all_quiet = false; break;
				}
			}
			if (all_quiet && need_post_ov_check) {
				const math::SimdDVec3 post_ov = compute_post_ov(isl.body_offset, dyn_count);
				for (uint32_t k = 0u; k < dyn_count; ++k) {
					const uint32_t s = all_slots[isl.body_offset + k];
					if (body_frames[s].is_valid() && core.frames.world_state(body_frames[s]).ok()) continue;
					if ((lin_vels[s] - post_ov).length_sq() > lin_sq) { all_quiet = false; break; }
				}
			}
		} else {
			const math::SimdDVec3 post_ov = compute_post_ov(isl.body_offset, dyn_count);
			for (uint32_t k = 0u; k < dyn_count && all_quiet; ++k) {
				const uint32_t s = all_slots[isl.body_offset + k];
				const math::SimdDVec3 v = lin_vels[s], w = ang_vels[s];
				bool has_frame_ref = false;
				if (const FrameHandle fh = body_frames[s]; fh.is_valid()) {
					if (const Result<matter::FrameWorldState> ws_res = core.frames.world_state(fh); ws_res.ok()) {
						const matter::FrameWorldState &ws = ws_res.value();
						const math::SimdDVec3 w_ref = ws.orientation.rotate(ws.omega_local);
						const math::SimdDVec3 v_ref = ws.vel + math::SimdDVec3::cross(w_ref, positions[s] - ws.origin);
						if ((v - v_ref).length_sq() > lin_sq || (w - w_ref).length_sq() > ang_sq) { all_quiet = false; break; }
						has_frame_ref = true;
					}
				}
				if (!has_frame_ref) {
					if (has_ground_joint) {
						if (v.length_sq() > lin_sq || w.length_sq() > ang_sq) { all_quiet = false; break; }
					} else if (non_dyn_count == 0u && post_ov.length_sq() > lin_sq) {
						all_quiet = false; break;
					} else if ((v - post_ov).length_sq() > lin_sq || w.length_sq() > ang_sq) {
						bool matched_support = false;
						for (uint32_t j = 0u; j < non_dyn_count; ++j) {
							const uint32_t nd = all_slots[non_dyn_begin + j];
							if ((mtypes[nd] == kKinematic || mtypes[nd] == kStatic) &&
							    (ang_vels[nd].length_sq() > 0.0 || lin_vels[nd].length_sq() > 0.0)) {
								const math::SimdDVec3 ref_v = lin_vels[nd] + math::SimdDVec3::cross(ang_vels[nd], positions[s] - positions[nd]);
								if ((v - ref_v).length_sq() <= lin_sq && (w - ang_vels[nd]).length_sq() <= ang_sq) {
									matched_support = true; break;
								}
							}
						}
						if (!matched_support) { all_quiet = false; break; }
					}
				}
				for (uint32_t j = 0u; j < non_dyn_count; ++j) {
					const uint32_t nd = all_slots[non_dyn_begin + j];
					if (mtypes[nd] == kStatic || mtypes[nd] == kKinematic) {
						const math::SimdDVec3 ref_v = lin_vels[nd] + math::SimdDVec3::cross(ang_vels[nd], positions[s] - positions[nd]);
						if ((v - ref_v).length_sq() > lin_sq || (w - ang_vels[nd]).length_sq() > ang_sq) { all_quiet = false; break; }
					}
				}
			}
		}

		if (!all_quiet) {
			for (uint32_t k = 0u; k < dyn_count; ++k) {
				const uint32_t s = all_slots[isl.body_offset + k];
				if (sleep_timers[s] != 0.0f) sleep_timers[s] = 0.0f;
			}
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
				sync_single_body_bounds(core, s);
				(void)core.bodies.deactivate(core.bodies.handle_at_slot(s));
			}
			any_slept = true;
		}
	}

	if (cfg.allow_free_body_sleep) {
		for (const uint32_t s : core.islands.free_slots()) {
			if (s >= can_sleep_flags.size() || can_sleep_flags[s] == 0u) {
				if (sleep_timers[s] != 0.0f) sleep_timers[s] = 0.0f;
				continue;
			}
			const math::SimdDVec3 v = lin_vels[s], w = ang_vels[s];
			bool quiet = (v.length_sq() <= lin_sq && w.length_sq() <= ang_sq);
			if (const FrameHandle fh = body_frames[s]; fh.is_valid()) {
				if (const Result<matter::FrameWorldState> ws_res = core.frames.world_state(fh); ws_res.ok()) {
					const matter::FrameWorldState &ws = ws_res.value();
					const math::SimdDVec3 w_ref = ws.orientation.rotate(ws.omega_local);
					const math::SimdDVec3 v_ref = ws.vel + math::SimdDVec3::cross(w_ref, positions[s] - ws.origin);
					quiet = ((v - v_ref).length_sq() <= lin_sq && (w - w_ref).length_sq() <= ang_sq);
				}
			}
			if (!quiet) {
				if (sleep_timers[s] != 0.0f) sleep_timers[s] = 0.0f;
				continue;
			}
			sleep_timers[s] += dt_sub_f;
			if (sleep_timers[s] >= cfg.time_before_sleep) {
				sleep_timers[s] = 0.0f;
				island_ids[s] = kInvalidIndex;
				sync_single_body_bounds(core, s);
				(void)core.bodies.deactivate(core.bodies.handle_at_slot(s));
				any_slept = true;
			}
		}
	}

	if (any_slept) core.broadphase.optimize();
}

void finish_free_body_verlet_kicks(WorldCore &core, double dt_sub) noexcept {
	if (core.gravity.source_count() == 0u || dt_sub <= 0.0) return;
	if (core.gravity.has_owned_sources()) core.gravity.sync_owned_sources(core.bodies);
	const auto free_flags = core.scratch_free_body_flags.span();
	const auto positions = core.bodies.positions();
	auto lin_vels = core.bodies.linear_velocities();
	const auto inv_masses = core.bodies.inv_masses();
	const auto mtypes = core.bodies.motion_types();
	const auto dofs = core.bodies.dof_masks();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const double half_dt = 0.5 * dt_sub;

	for (const uint32_t s : core.bodies.active_slots()) {
		if (s >= free_flags.size() || free_flags[s] == 0u || mtypes[s] != kDynamic) continue;
		const BodyHandle bh = core.bodies.handle_at_slot(s);
		const math::SimdDVec3 g_acc = core.gravity.acceleration_at_for_body(positions[s], bh);
		if (core.enable_relativity && inv_masses[s] > 0.0f) {
			const double m = 1.0 / static_cast<double>(inv_masses[s]);
			lin_vels[s] = mask_linear_dof(matter::relativity::apply_relativistic_impulse(
				lin_vels[s], g_acc * (m * half_dt), m, core.speed_of_light), dofs[s]);
		} else {
			lin_vels[s] = mask_linear_dof(lin_vels[s] + g_acc * half_dt, dofs[s]);
		}
	}
}

uint32_t propagate_wake_flood_fill(
	matter::BodyStore &bodies,
	const geom::ShapeStore &shapes,
	const spatial::SpaceBroadphase &broadphase,
	core::AlignedBuffer<uint32_t> &wake_queue,
	std::span<const uint32_t> seed_slots,
	double pad) noexcept {
	const std::size_t body_count = bodies.size();
	if (body_count == 0u || seed_slots.empty()) return 0u;
	const auto motion_types = bodies.motion_types();
	const auto active_flags = bodies.active_flags();
	const auto inv_masses = bodies.inv_masses();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	bool any_sleeping_dynamic = false;
	for (std::size_t s = 0u; s < body_count; ++s) {
		if (active_flags[s] == 0u && motion_types[s] == kDynamic && inv_masses[s] > 0.0f) {
			any_sleeping_dynamic = true;
			break;
		}
	}
	if (!any_sleeping_dynamic) return 0u;

	const auto positions = bodies.positions();
	const auto rotations = bodies.rotations();
	const auto body_shapes = bodies.shapes();
	const auto layers = bodies.layers();
	const auto masks = bodies.masks();
	const double safe_pad = (std::isfinite(pad) && pad > 0.0) ? pad : 0.0;

	wake_queue.clear();
	for (const uint32_t s : seed_slots) {
		if (s < body_count && motion_types[s] == kDynamic && active_flags[s] != 0u) {
			(void)wake_queue.try_push_back(s);
		}
	}

	uint32_t woken = 0u;
	std::size_t head = 0u;
	while (head < wake_queue.size()) {
		const uint32_t cur = wake_queue[head++];
		const geom::ShapeRecord *rec = shapes.find(body_shapes[cur]);
		if (rec == nullptr || rec->kind == geom::ShapeKind::Empty || rec->kind == geom::ShapeKind::Plane) continue;
		spatial::SpaceBounds qb = spatial::SpaceBounds::from_local_bounds(positions[cur], rotations[cur], rec->local_bounds);
		if (!qb.is_valid()) continue;
		qb.half_extents += math::SimdDVec3::splat(safe_pad);
		const CollisionMask bit_cur = (layers[cur] < 64u) ? (1ull << layers[cur]) : 0ull;
		const spatial::QueryFilter filter{masks[cur], BodyHandle::invalid(), false, true, false};
		broadphase.query_aabb(qb, filter, [&](uint32_t nb) noexcept {
			if (nb >= body_count || nb == cur || active_flags[nb] != 0u ||
			    motion_types[nb] != kDynamic || inv_masses[nb] <= 0.0f) return;
			const CollisionMask bit_nb = (layers[nb] < 64u) ? (1ull << layers[nb]) : 0ull;
			if ((masks[cur] & bit_nb) == 0ull || (masks[nb] & bit_cur) == 0ull) return;
			if (bodies.activate(bodies.handle_at_slot(nb))) {
				++woken;
				(void)wake_queue.try_push_back(nb);
			}
		});
	}
	return woken;
}

} // namespace boil::world

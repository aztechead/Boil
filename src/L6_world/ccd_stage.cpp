// Boil Physics Engine — Layer 6 Post-Solve Swept CCD & Position Commit Stage
// SPDX-License-Identifier: MIT

#include "L6_world/ccd_stage.hpp"

#include "L4_spatial/swept_ccd.hpp"

#include <algorithm>
#include <cmath>

namespace boil::world {

namespace {

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_linear_dof(math::SimdDVec3 v, uint8_t dof) noexcept {
	return math::SimdDVec3((dof & matter::kDofTx) ? v.x() : 0.0, (dof & matter::kDofTy) ? v.y() : 0.0, (dof & matter::kDofTz) ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_angular_dof(math::SimdDVec3 v, uint8_t dof) noexcept {
	return math::SimdDVec3((dof & matter::kDofRx) ? v.x() : 0.0, (dof & matter::kDofRy) ? v.y() : 0.0, (dof & matter::kDofRz) ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 apply_world_inv_inertia_f64(
	const math::DQuat &rot, const math::SimdVec3 &inv_i, math::SimdDVec3 w, uint8_t dof) noexcept {
	const math::SimdDVec3 loc = rot.inv_rotate(mask_angular_dof(w, dof));
	return mask_angular_dof(rot.rotate(math::SimdDVec3(
		loc.x() * static_cast<double>(inv_i.x()),
		loc.y() * static_cast<double>(inv_i.y()),
		loc.z() * static_cast<double>(inv_i.z()))), dof);
}

void commit_staged_positions(WorldCore &core, std::span<const uint8_t> skip_flags) noexcept {
	const auto active_slots = core.bodies.active_slots();
	const auto mtypes = core.bodies.motion_types();
	const auto has_delta = core.scratch_has_pos_delta.span();
	const auto pos_deltas = core.scratch_pos_deltas.span();
	auto positions = core.bodies.positions();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	for (const uint32_t slot : active_slots) {
		if (slot < skip_flags.size() && skip_flags[slot] != 0u) continue;
		if (slot < has_delta.size() && has_delta[slot] != 0u && mtypes[slot] == kDynamic) {
			positions[slot].advance(pos_deltas[slot]);
		}
	}
}

[[nodiscard]] BOIL_FORCE_INLINE double compute_safe_toi(
	const spatial::CcdHit &hit, double sweep_vn, double dt, float linear_slop_fraction = 0.25f) noexcept {
	if (hit.initial_overlap) return 0.0;
	double safe_toi = std::clamp(static_cast<double>(hit.toi), 0.0, 1.0);
	if (sweep_vn > 1.0e-12 && dt > 0.0) {
		const double travel = sweep_vn * dt;
		const double slop = std::max(1.5e-3, 1.0e-3 * std::clamp(static_cast<double>(linear_slop_fraction), 0.0, 1.0));
		safe_toi = std::max(0.0, safe_toi - std::min(slop, 0.05 * travel) / travel);
	}
	return safe_toi;
}

[[nodiscard]] BOIL_FORCE_INLINE bool pair_needs_ccd_rel_vel(
	const WorldCore &core, uint32_t slot_a, uint32_t slot_b,
	math::SimdDVec3 vel_a, math::SimdDVec3 vel_b, double dt) noexcept {
	const auto mtypes = core.bodies.motion_types();
	if (mtypes[slot_b] != static_cast<uint8_t>(matter::MotionType::Dynamic)) {
		return true; // Static & Kinematic obstacles ALWAYS run full CCD (zero wall/floor tunneling).
	}
	const geom::ShapeRecord *rec_a = core.shapes.find(core.bodies.shapes()[slot_a]);
	const geom::ShapeRecord *rec_b = core.shapes.find(core.bodies.shapes()[slot_b]);
	const float ra = (rec_a != nullptr && rec_a->inner_radius > 0.0f) ? rec_a->inner_radius : 0.25f;
	const float rb = (rec_b != nullptr && rec_b->inner_radius > 0.0f) ? rec_b->inner_radius : 0.25f;
	const double r_min = std::max(0.05, static_cast<double>(std::min(ra, rb)));
	return (vel_a - vel_b).length() * dt > 0.35 * r_min;
}

void advance_remaining_continuous_ccd(
	WorldCore &core,
	uint32_t slot_a,
	double rem_dt,
	uint32_t max_bounces,
	std::span<const spatial::SpaceBounds> cached_bounds,
	bool have_cached_bounds,
	std::span<uint8_t> ccd_handled) noexcept {
	const std::size_t body_count = core.bodies.size();
	if (slot_a >= body_count || rem_dt <= 1.0e-6) return;
	const auto mtypes = core.bodies.motion_types();
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static);
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	if (mtypes[slot_a] != kDynamic) return;

	const auto layers = core.bodies.layers();
	const auto masks = core.bodies.masks();
	const auto materials = core.bodies.materials();
	const auto dofs = core.bodies.dof_masks();
	const auto lin_vels = core.bodies.linear_velocities();
	auto positions = core.bodies.positions();
	const uint8_t dof_a = dofs[slot_a];
	const CollisionMask bit_a = (layers[slot_a] < 64u) ? (1ull << layers[slot_a]) : 0ull;

	for (uint32_t bounce = 0u; bounce <= max_bounces && rem_dt > 1.0e-6; ++bounce) {
		const math::SimdDVec3 v_cur = mask_linear_dof(lin_vels[slot_a], dof_a);
		const double disp_len = v_cur.length() * rem_dt;
		if (disp_len <= 1.0e-6) break;

		const spatial::SpaceBounds bounds_a = compute_body_space_bounds(core, slot_a);
		if (!bounds_a.is_valid()) {
			positions[slot_a].advance(v_cur * rem_dt);
			break;
		}
		spatial::QueryFilter filter{masks[slot_a], core.bodies.handle_at_slot(slot_a), true, true, true};
		spatial::CcdHit hit{};
		double best_t = 1.0, q_max = 1.0;

		core.broadphase.query_swept_aabb(
			bounds_a, v_cur * rem_dt, filter, q_max,
			[&](uint32_t slot_b, double &io_max_t) noexcept {
				if (slot_b == slot_a || slot_b >= body_count) return;
				const CollisionMask bit_b = (layers[slot_b] < 64u) ? (1ull << layers[slot_b]) : 0ull;
				if ((masks[slot_a] & bit_b) == 0ull || (masks[slot_b] & bit_a) == 0ull) return;
				const bool b_stat = (mtypes[slot_b] == kStatic);
				const math::SimdDVec3 vb = b_stat ? math::SimdDVec3::zero() : lin_vels[slot_b];
				if (!pair_needs_ccd_rel_vel(core, slot_a, slot_b, v_cur, vb, rem_dt)) return;
				const spatial::SpaceBounds bounds_b = (b_stat && have_cached_bounds)
					? cached_bounds[slot_b] : compute_body_space_bounds(core, slot_b);
				const spatial::CcdHit cand = spatial::SweptCcd::sweep_body_pair(
					slot_a, slot_b, core.bodies, core.shapes, rem_dt, bounds_a, bounds_b, best_t);
				if (cand.hit && (!hit.hit || cand.toi < hit.toi || (cand.toi == hit.toi && slot_b < hit.slot_b))) {
					hit = cand;
					best_t = std::min(best_t, std::min(1.0, static_cast<double>(cand.toi) + 1.0e-7));
					io_max_t = std::min(io_max_t, best_t);
				}
			});

		if (!hit.hit) {
			positions[slot_a].advance(v_cur * rem_dt);
			break;
		}
		if (bounce == max_bounces) {
			const uint32_t slot_b = hit.slot_b;
			const bool b_stat = (slot_b >= body_count || mtypes[slot_b] == kStatic);
			const math::SimdDVec3 vb = b_stat ? math::SimdDVec3::zero() : lin_vels[slot_b];
			const math::SimdDVec3 n = math::SimdDVec3::from_vec3f(hit.normal).normalized_or(math::SimdDVec3::unit_y());
			const double safe_t = compute_safe_toi(hit, math::SimdDVec3::dot(v_cur - vb, n), rem_dt);
			if (safe_t > 0.0) positions[slot_a].advance(v_cur * (rem_dt * safe_t));
			break;
		}

		const uint32_t slot_b = hit.slot_b;
		const bool b_stat = (slot_b >= body_count || mtypes[slot_b] == kStatic);
		const bool b_dyn = (!b_stat && mtypes[slot_b] == kDynamic);
		const math::SimdDVec3 vb = b_stat ? math::SimdDVec3::zero() : lin_vels[slot_b];
		const math::SimdDVec3 n = math::SimdDVec3::from_vec3f(hit.normal).normalized_or(math::SimdDVec3::unit_y());
		const double safe_t = compute_safe_toi(hit, math::SimdDVec3::dot(v_cur - vb, n), rem_dt);
		const MaterialId mat_b = (slot_b < body_count) ? materials[slot_b] : kDefaultMaterialId;
		const matter::CombinedMaterial mat = core.materials.combine(materials[slot_a], mat_b);
		(void)spatial::SweptCcd::resolve_ccd_time_steal(
			slot_a, hit, core.bodies, rem_dt, 0.25f, mat.restitution, &v_cur, b_stat ? nullptr : &vb);
		if (b_dyn && slot_b < ccd_handled.size() && ccd_handled[slot_b] == 0u) {
			if (safe_t > 0.0) positions[slot_b].advance(mask_linear_dof(vb * (rem_dt * safe_t), dofs[slot_b]));
			ccd_handled[slot_b] = 1u;
		}
		if (safe_t <= 1.0e-4) break;
		rem_dt *= (1.0 - safe_t);
	}
}

void refresh_cached_bounds(WorldCore &core) noexcept {
	const std::size_t body_count = core.bodies.size();
	if (core.scratch_bounds.try_resize(body_count) != ErrorCode::Ok) return;
	auto fill_range = [&](uint32_t begin, uint32_t end) noexcept {
		for (uint32_t s = begin; s < end; ++s) core.scratch_bounds[s] = compute_body_space_bounds(core, s);
	};
	if (body_count >= 512u) {
		core.scheduler.parallel_for(static_cast<uint32_t>(body_count), 128u, fill_range, substrate::JobTier::Performance);
	} else {
		fill_range(0u, static_cast<uint32_t>(body_count));
	}
}

} // namespace

void apply_ccd_and_positions(WorldCore &core, double dt_sub) noexcept {
	const std::size_t body_count = core.bodies.size();
	core.scratch_ccd_slots.clear();
	core.scratch_ccd_impacts.clear();

	const auto active_slots = core.bodies.active_slots();
	for (const uint32_t slot : active_slots) {
		if (spatial::SweptCcd::needs_ccd(core.bodies, core.shapes, slot, dt_sub)) {
			(void)core.scratch_ccd_slots.try_push_back(slot);
		}
	}
	if (core.scratch_ccd_slots.empty()) {
		commit_staged_positions(core, {});
		return;
	}

	const uint32_t ccd_count = static_cast<uint32_t>(core.scratch_ccd_slots.size());
	if (core.scratch_ccd_handled.try_resize(body_count, 0u) != ErrorCode::Ok ||
	    core.scratch_ccd_hits.try_resize(ccd_count) != ErrorCode::Ok) {
		commit_staged_positions(core, {});
		return;
	}
	std::fill(core.scratch_ccd_handled.begin(), core.scratch_ccd_handled.end(), uint8_t{0u});
	for (const uint32_t slot_a : core.scratch_ccd_slots.span()) core.scratch_ccd_handled[slot_a] = 1u;

	refresh_cached_bounds(core);
	const auto cached_bounds = core.scratch_bounds.span();
	const bool have_cached_bounds = (cached_bounds.size() == body_count);

	const auto lin_vels = core.bodies.linear_velocities();
	const auto ang_vels = core.bodies.angular_velocities();
	const auto rotations = core.bodies.rotations();
	const auto shapes = core.bodies.shapes();
	const auto layers = core.bodies.layers();
	const auto masks = core.bodies.masks();
	const auto materials = core.bodies.materials();
	const auto inv_masses = core.bodies.inv_masses();
	const auto inv_inertias = core.bodies.inv_inertia_diags();
	const auto mtypes = core.bodies.motion_types();
	const auto dofs = core.bodies.dof_masks();
	auto positions = core.bodies.positions();
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static);
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	// Track top-2 non-static speeds so swept rays conservatively catch oncoming targets without 3D bloat.
	// For small counts of fast bodies (<= 128), also check mutual swept-AABB overlaps to catch
	// arbitrary-angle crossing trajectories (e.g. perpendicular 90-deg hypervelocity impacts).
	static constexpr uint32_t kMaxFastOtherSlots = 128u;
	uint32_t fast_other_slots[kMaxFastOtherSlots];
	spatial::SpaceBounds fast_other_swept[kMaxFastOtherSlots];
	uint32_t fast_other_count = 0u;
	bool use_fast_other_list = true;
	double top1_speed = 0.0, top2_speed = 0.0;
	uint32_t top1_slot = kInvalidIndex;
	for (const uint32_t s : active_slots) {
		if (mtypes[s] == kStatic) continue;
		const double spd = lin_vels[s].length();
		if (spd > top1_speed) { top2_speed = top1_speed; top1_speed = spd; top1_slot = s; }
		else if (spd > top2_speed) { top2_speed = spd; }
		if (use_fast_other_list && spd * dt_sub > 0.25) {
			if (fast_other_count < kMaxFastOtherSlots) {
				const spatial::SpaceBounds b0 = have_cached_bounds
					? cached_bounds[s] : compute_body_space_bounds(core, s);
				const geom::ShapeRecord *rec = core.shapes.find(shapes[s]);
				fast_other_slots[fast_other_count] = s;
				fast_other_swept[fast_other_count] = (b0.is_valid() && rec != nullptr)
					? spatial::SweptCcd::compute_swept_bounds(
						positions[s], rotations[s], lin_vels[s], ang_vels[s], dt_sub, rec->local_bounds)
					: spatial::SpaceBounds::empty();
				++fast_other_count;
			} else {
				use_fast_other_list = false;
			}
		}
	}

	auto sweep_range = [&](uint32_t begin, uint32_t end) noexcept {
		for (uint32_t idx = begin; idx < end; ++idx) {
			const uint32_t slot_a = core.scratch_ccd_slots[idx];
			spatial::CcdHit best{};
			const spatial::SpaceBounds bounds_a = have_cached_bounds
				? cached_bounds[slot_a] : compute_body_space_bounds(core, slot_a);
			if (!bounds_a.is_valid()) { core.scratch_ccd_hits[idx] = best; continue; }

			const math::SimdDVec3 disp = lin_vels[slot_a] * dt_sub;
			const double speed_a = lin_vels[slot_a].length();
			const double max_other_speed = (slot_a == top1_slot) ? top2_speed : top1_speed;
			const double extend = (max_other_speed > 0.0)
				? std::min(1.0 + max_other_speed / std::max(speed_a, 1.0), 2.5) : 1.0;
			const CollisionMask bit_a = (layers[slot_a] < 64u) ? (1ull << layers[slot_a]) : 0ull;
			spatial::QueryFilter filter{masks[slot_a], core.bodies.handle_at_slot(slot_a), true, true, true};
			double best_t = 1.0, query_max_t = 1.0;

			auto test_candidate = [&](uint32_t slot_b, double &io_max_t) noexcept {
				if (slot_b == slot_a || slot_b >= body_count) return;
				const CollisionMask bit_b = (layers[slot_b] < 64u) ? (1ull << layers[slot_b]) : 0ull;
				if ((masks[slot_a] & bit_b) == 0ull || (masks[slot_b] & bit_a) == 0ull) return;
				const math::SimdDVec3 vb = (mtypes[slot_b] == kStatic) ? math::SimdDVec3::zero() : lin_vels[slot_b];
				if (!pair_needs_ccd_rel_vel(core, slot_a, slot_b, lin_vels[slot_a], vb, dt_sub)) return;
				const spatial::SpaceBounds bounds_b = have_cached_bounds
					? cached_bounds[slot_b] : compute_body_space_bounds(core, slot_b);
				const spatial::CcdHit hit = spatial::SweptCcd::sweep_body_pair(
					slot_a, slot_b, core.bodies, core.shapes, dt_sub, bounds_a, bounds_b, best_t);
				if (hit.hit && (!best.hit || hit.toi < best.toi || (hit.toi == best.toi && slot_b < best.slot_b))) {
					best = hit;
					best_t = std::min(best_t, std::min(1.0, static_cast<double>(hit.toi) + 1.0e-7));
					io_max_t = std::min(io_max_t, best_t);
				}
			};
			core.broadphase.query_swept_aabb(bounds_a, disp * extend, filter, query_max_t, test_candidate);
			if (use_fast_other_list && fast_other_count > 1u) {
				const geom::ShapeRecord *rec_a = core.shapes.find(shapes[slot_a]);
				const spatial::SpaceBounds swept_a = (rec_a != nullptr)
					? spatial::SweptCcd::compute_swept_bounds(
						positions[slot_a], rotations[slot_a], lin_vels[slot_a], ang_vels[slot_a], dt_sub, rec_a->local_bounds)
					: spatial::SpaceBounds::empty();
				if (swept_a.is_valid()) {
					for (uint32_t fi = 0u; fi < fast_other_count; ++fi) {
						const uint32_t slot_b = fast_other_slots[fi];
						if (slot_b == slot_a) continue;
						if (fast_other_swept[fi].is_valid() && swept_a.overlaps(fast_other_swept[fi])) {
							test_candidate(slot_b, query_max_t);
						}
					}
				}
			}
			core.scratch_ccd_hits[idx] = best;
		}
	};

	if (ccd_count >= 16u) core.scheduler.parallel_for(ccd_count, 16u, sweep_range, substrate::JobTier::Performance);
	else sweep_range(0u, ccd_count);

	if (core.scratch_ccd_swept_vels.try_resize(ccd_count) != ErrorCode::Ok ||
	    core.scratch_ccd_candidates.try_resize(body_count, kInvalidIndex) != ErrorCode::Ok) {
		commit_staged_positions(core, core.scratch_ccd_handled.span());
		return;
	}
	auto swept_vels = core.scratch_ccd_swept_vels.span();
	auto slot_to_ccd = core.scratch_ccd_candidates.span();
	std::fill(slot_to_ccd.begin(), slot_to_ccd.end(), kInvalidIndex);
	for (uint32_t idx = 0u; idx < ccd_count; ++idx) {
		const uint32_t slot = core.scratch_ccd_slots[idx];
		swept_vels[idx] = lin_vels[slot];
		slot_to_ccd[slot] = idx;
	}

	const auto has_delta = core.scratch_has_pos_delta.span();
	const auto pos_deltas = core.scratch_pos_deltas.span();
	for (uint32_t idx = 0u; idx < ccd_count; ++idx) {
		const uint32_t slot_a = core.scratch_ccd_slots[idx];
		const spatial::CcdHit &best = core.scratch_ccd_hits[idx];
		const geom::ShapeRecord *rec_a = best.hit ? core.shapes.find(shapes[slot_a]) : nullptr;
		if (!best.hit || rec_a == nullptr) {
			const math::SimdDVec3 adv = (slot_a < has_delta.size() && has_delta[slot_a] != 0u)
				? pos_deltas[slot_a] : mask_linear_dof(swept_vels[idx] * dt_sub, dofs[slot_a]);
			positions[slot_a].advance(adv);
			continue;
		}

		const uint32_t slot_b = best.slot_b;
		const bool b_stat = (slot_b >= body_count || mtypes[slot_b] == kStatic);
		const uint32_t other_ccd = (!b_stat && slot_b < slot_to_ccd.size()) ? slot_to_ccd[slot_b] : kInvalidIndex;
		const math::SimdDVec3 other_sv = b_stat
			? math::SimdDVec3::zero()
			: ((other_ccd != kInvalidIndex) ? swept_vels[other_ccd] : lin_vels[slot_b]);
		const math::SimdDVec3 *other_sv_ptr = b_stat ? nullptr : &other_sv;

		const MaterialId mat_b = (slot_b < body_count) ? materials[slot_b] : kDefaultMaterialId;
		const matter::CombinedMaterial mat = core.materials.combine(materials[slot_a], mat_b);
		const math::SimdDVec3 n = math::SimdDVec3::from_vec3f(best.normal).normalized_or(math::SimdDVec3::unit_y());
		const bool a_dyn = (mtypes[slot_a] == kDynamic);
		const bool b_dyn = (!b_stat && mtypes[slot_b] == kDynamic);
		const uint8_t dof_a = dofs[slot_a], dof_b = b_stat ? uint8_t{0u} : dofs[slot_b];
		const math::SimdDVec3 ra = a_dyn ? (best.contact_point - positions[slot_a]) : math::SimdDVec3::zero();
		const math::SimdDVec3 rb = b_dyn ? (best.contact_point - positions[slot_b]) : math::SimdDVec3::zero();
		const math::SimdDVec3 va_pt = swept_vels[idx] + (a_dyn ? math::SimdDVec3::cross(ang_vels[slot_a], ra) : math::SimdDVec3::zero());
		const math::SimdDVec3 vb_pt = b_stat ? math::SimdDVec3::zero()
			: (other_sv + (b_dyn ? math::SimdDVec3::cross(ang_vels[slot_b], rb) : math::SimdDVec3::zero()));
		const double v_n = std::max(0.0, math::SimdDVec3::dot(va_pt - vb_pt, n));
		const math::SimdDVec3 rna = a_dyn ? mask_angular_dof(math::SimdDVec3::cross(ra, n), dof_a) : math::SimdDVec3::zero();
		const math::SimdDVec3 rnb = b_dyn ? mask_angular_dof(math::SimdDVec3::cross(rb, n), dof_b) : math::SimdDVec3::zero();
		const double inv_a = a_dyn ? (static_cast<double>(inv_masses[slot_a]) * mask_linear_dof(n, dof_a).length_sq() +
			math::SimdDVec3::dot(rna, apply_world_inv_inertia_f64(rotations[slot_a], inv_inertias[slot_a], rna, dof_a))) : 0.0;
		const double inv_b = b_dyn ? (static_cast<double>(inv_masses[slot_b]) * mask_linear_dof(n, dof_b).length_sq() +
			math::SimdDVec3::dot(rnb, apply_world_inv_inertia_f64(rotations[slot_b], inv_inertias[slot_b], rnb, dof_b))) : 0.0;
		const double inv_sum = inv_a + inv_b;
		const double m_eff = (inv_sum > 1.0e-12) ? (1.0 / inv_sum) : 0.0;
		const float ke = static_cast<float>(0.5 * m_eff * v_n * v_n);

		if (ke > 0.0f) {
			matter::ImpactEvent ev{best.contact_point, -best.normal,
				static_cast<float>(m_eff * (1.0 + static_cast<double>(mat.restitution)) * v_n),
				ke, std::max(0.1f, rec_a->inner_radius), slot_a, slot_b, mat_b};
			(void)core.scratch_ccd_impacts.try_push_back(ev);
		}
		const double safe_toi_a = compute_safe_toi(
			best, math::SimdDVec3::dot(swept_vels[idx] - other_sv, n), dt_sub, 0.25f);
		(void)spatial::SweptCcd::resolve_ccd_time_steal(
			slot_a, best, core.bodies, dt_sub, 0.25f, mat.restitution, &swept_vels[idx], other_sv_ptr);
		const bool b_discrete_hit = (b_dyn && other_ccd == kInvalidIndex && core.scratch_ccd_handled[slot_b] == 0u);
		if (b_discrete_hit) {
			if (safe_toi_a > 0.0) {
				positions[slot_b].advance(mask_linear_dof(other_sv * (dt_sub * safe_toi_a), dof_b));
			}
			core.scratch_ccd_handled[slot_b] = 1u;
		}
		// Continuous remaining-time advancement: prevents time-stealing CCD stutter when a heavy
		// projectile plows through lighter dynamic stacks or bounces off walls at mid-substep.
		const double rem_dt = (1.0 - safe_toi_a) * dt_sub;
		if (ccd_count < 256u && rem_dt > 1.0e-6) {
			if (b_discrete_hit) {
				advance_remaining_continuous_ccd(
					core, slot_b, rem_dt, 1u, cached_bounds, have_cached_bounds, core.scratch_ccd_handled.span());
			}
			if (a_dyn) {
				advance_remaining_continuous_ccd(
					core, slot_a, rem_dt, 3u, cached_bounds, have_cached_bounds, core.scratch_ccd_handled.span());
			}
		}
	}

	commit_staged_positions(core, core.scratch_ccd_handled.span());
}

} // namespace boil::world

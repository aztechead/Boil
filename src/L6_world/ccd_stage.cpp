// Boil Physics Engine — Layer 6 Post-Solve Swept CCD & Position Commit Stage
// SPDX-License-Identifier: MIT

#include "L6_world/ccd_stage.hpp"

#include "L4_spatial/swept_ccd.hpp"

#include <algorithm>
#include <cmath>

namespace boil::world {

namespace {

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_linear_dof(
	math::SimdDVec3 v, uint8_t dof_mask) noexcept {
	return math::SimdDVec3(
		(dof_mask & matter::kDofTx) != 0u ? v.x() : 0.0,
		(dof_mask & matter::kDofTy) != 0u ? v.y() : 0.0,
		(dof_mask & matter::kDofTz) != 0u ? v.z() : 0.0);
}

void commit_staged_positions(
	WorldCore &core,
	std::span<const uint8_t> skip_flags) noexcept {
	const auto active_slots = core.bodies.active_slots();
	const auto mtypes = core.bodies.motion_types();
	const auto has_delta = core.scratch_has_pos_delta.span();
	const auto pos_deltas = core.scratch_pos_deltas.span();
	auto positions = core.bodies.positions();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	for (const uint32_t slot : active_slots) {
		if (slot < skip_flags.size() && skip_flags[slot] != 0u) {
			continue;
		}
		if (slot < has_delta.size() && has_delta[slot] != 0u && mtypes[slot] == kDynamic) {
			positions[slot].advance(pos_deltas[slot]);
		}
	}
}

void refresh_cached_bounds(WorldCore &core) noexcept {
	const std::size_t body_count = core.bodies.size();
	if (core.scratch_bounds.try_resize(body_count) != ErrorCode::Ok) {
		return;
	}
	auto fill_range = [&](uint32_t begin, uint32_t end) noexcept {
		for (uint32_t s = begin; s < end; ++s) {
			core.scratch_bounds[s] = compute_body_space_bounds(core, s);
		}
	};
	if (body_count >= 512u) {
		core.scheduler.parallel_for(
			static_cast<uint32_t>(body_count), 128u, fill_range, substrate::JobTier::Performance);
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
	for (const uint32_t slot_a : core.scratch_ccd_slots.span()) {
		core.scratch_ccd_handled[slot_a] = 1u;
	}

	refresh_cached_bounds(core);
	const auto cached_bounds = core.scratch_bounds.span();
	const bool have_cached_bounds = (cached_bounds.size() == body_count);

	const auto lin_vels = core.bodies.linear_velocities();
	const auto shapes = core.bodies.shapes();
	const auto layers = core.bodies.layers();
	const auto masks = core.bodies.masks();
	const auto materials = core.bodies.materials();
	const auto inv_masses = core.bodies.inv_masses();
	const auto mtypes = core.bodies.motion_types();
	const auto dofs = core.bodies.dof_masks();
	auto positions = core.bodies.positions();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	auto sweep_range = [&](uint32_t begin, uint32_t end) noexcept {
		for (uint32_t idx = begin; idx < end; ++idx) {
			const uint32_t slot_a = core.scratch_ccd_slots[idx];
			spatial::CcdHit best{};
			const spatial::SpaceBounds bounds_a = have_cached_bounds
				? cached_bounds[slot_a]
				: compute_body_space_bounds(core, slot_a);
			if (!bounds_a.is_valid()) {
				core.scratch_ccd_hits[idx] = best;
				continue;
			}
			const math::SimdDVec3 disp = lin_vels[slot_a] * dt_sub;
			const CollisionMask bit_a = (layers[slot_a] < 64u) ? (1ull << layers[slot_a]) : 0ull;
			spatial::QueryFilter filter{};
			filter.layer_mask = masks[slot_a];
			filter.ignore_body = core.bodies.handle_at_slot(slot_a);
			double best_t = 1.0;

			core.broadphase.query_swept_aabb(
				bounds_a, disp, filter, best_t,
				[&](uint32_t slot_b, double &io_max_t) noexcept {
					if (slot_b == slot_a || slot_b >= body_count) {
						return;
					}
					const CollisionMask bit_b = (layers[slot_b] < 64u) ? (1ull << layers[slot_b]) : 0ull;
					if ((masks[slot_a] & bit_b) == 0ull || (masks[slot_b] & bit_a) == 0ull) {
						return;
					}
					const spatial::SpaceBounds bounds_b = have_cached_bounds
						? cached_bounds[slot_b]
						: compute_body_space_bounds(core, slot_b);
					const spatial::CcdHit hit = spatial::SweptCcd::sweep_body_pair(
						slot_a, slot_b, core.bodies, core.shapes, dt_sub,
						bounds_a, bounds_b, io_max_t);
					if (hit.hit && (!best.hit || hit.toi < best.toi ||
					    (hit.toi == best.toi && slot_b < best.slot_b))) {
						best = hit;
						io_max_t = std::min(io_max_t, std::min(1.0, static_cast<double>(hit.toi) + 1.0e-7));
					}
				});
			core.scratch_ccd_hits[idx] = best;
		}
	};

	if (ccd_count >= 16u) {
		core.scheduler.parallel_for(ccd_count, 16u, sweep_range, substrate::JobTier::Performance);
	} else {
		sweep_range(0u, ccd_count);
	}

	for (uint32_t idx = 0u; idx < ccd_count; ++idx) {
		const uint32_t slot_a = core.scratch_ccd_slots[idx];
		const spatial::CcdHit &best = core.scratch_ccd_hits[idx];
		if (!best.hit) {
			positions[slot_a].advance(mask_linear_dof(lin_vels[slot_a] * dt_sub, dofs[slot_a]));
			continue;
		}
		const geom::ShapeRecord *rec_a = core.shapes.find(shapes[slot_a]);
		if (rec_a == nullptr) {
			positions[slot_a].advance(mask_linear_dof(lin_vels[slot_a] * dt_sub, dofs[slot_a]));
			continue;
		}

		const uint32_t slot_b = best.slot_b;
		const matter::CombinedMaterial mat = core.materials.combine(materials[slot_a], materials[slot_b]);
		const math::SimdDVec3 n = math::SimdDVec3::from_vec3f(best.normal).normalized_or(math::SimdDVec3::unit_y());
		const math::SimdDVec3 v_rel = lin_vels[slot_a] - lin_vels[slot_b];
		const double v_n = std::max(0.0, math::SimdDVec3::dot(v_rel, n));
		const double inv_ma = (mtypes[slot_a] == kDynamic) ? static_cast<double>(inv_masses[slot_a]) : 0.0;
		const double inv_mb = (mtypes[slot_b] == kDynamic) ? static_cast<double>(inv_masses[slot_b]) : 0.0;
		const double inv_sum = inv_ma + inv_mb;
		const double m_eff = (inv_sum > 1.0e-12) ? (1.0 / inv_sum) : 0.0;
		const float ke = static_cast<float>(0.5 * m_eff * v_n * v_n);

		if (ke > 0.0f) {
			matter::ImpactEvent ev{};
			ev.world_point = best.contact_point;
			ev.normal = -best.normal;
			ev.normal_impulse = static_cast<float>(m_eff * (1.0 + static_cast<double>(mat.restitution)) * v_n);
			ev.kinetic_energy = ke;
			ev.footprint_radius = std::max(0.1f, rec_a->inner_radius);
			ev.impactor_slot = slot_a;
			ev.terrain_slot = slot_b;
			ev.terrain_material = materials[slot_b];
			(void)core.scratch_ccd_impacts.try_push_back(ev);
		}

		(void)spatial::SweptCcd::resolve_ccd_time_steal(slot_a, best, core.bodies, dt_sub, 0.25f, mat.restitution);
	}

	commit_staged_positions(core, core.scratch_ccd_handled.span());
}

} // namespace boil::world

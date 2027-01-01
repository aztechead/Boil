// Boil Physics Engine — Layer 6 Batched Crater Routing & Deferred Sync Stage
// SPDX-License-Identifier: MIT

#include "L6_world/crater_stage.hpp"

#include <algorithm>
#include <cmath>

namespace boil::world {

namespace {

void append_deduped_event(
	core::AlignedBuffer<matter::ImpactEvent> &deduped,
	const matter::ImpactEvent &ev,
	const WorldCore &core,
	std::span<const TerrainEntry> terrains) noexcept {
	bool matched = false;
	for (const TerrainEntry &entry : terrains) {
		if (!entry.deformable) continue;
		const uint32_t t_slot = core.bodies.slot_of(entry.body);
		if (t_slot != kInvalidIndex && ev.terrain_slot == t_slot) {
			matched = true;
			break;
		}
	}
	if (!matched) return;
	if (ev.impactor_slot != kInvalidIndex) {
		for (matter::ImpactEvent &prev : deduped.span()) {
			if (prev.terrain_slot == ev.terrain_slot && prev.impactor_slot == ev.impactor_slot) {
				if (ev.kinetic_energy > prev.kinetic_energy) prev = ev;
				return;
			}
		}
	}
	(void)deduped.try_push_back(ev);
}

} // namespace

void route_terrain_impacts_batched(
	WorldCore &core,
	std::span<const matter::ImpactEvent> ccd_impacts,
	std::span<const matter::ImpactEvent> solver_impacts,
	uint32_t tile_budget) noexcept {
	if (core.terrains.empty()) {
		core.pending_crater_ops.clear();
		return;
	}
	if (ccd_impacts.empty() && solver_impacts.empty() && core.pending_crater_ops.empty()) {
		return;
	}

	auto terrains = core.terrains.dense_span();
	const std::size_t terrain_count = terrains.size();

	// 1) Deduplicate per (impactor_slot, terrain_slot) keeping highest kinetic energy.
	core::AlignedBuffer<matter::ImpactEvent> deduped;
	(void)deduped.try_reserve(ccd_impacts.size() + solver_impacts.size());
	for (const matter::ImpactEvent &ev : ccd_impacts) append_deduped_event(deduped, ev, core, terrains);
	for (const matter::ImpactEvent &ev : solver_impacts) append_deduped_event(deduped, ev, core, terrains);

	// 2) Move queued overflow ops from prior ticks into a local list so we can rebuild deterministically.
	core::AlignedBuffer<terrain::PreparedCraterOp> prev_pending = std::move(core.pending_crater_ops);
	core.pending_crater_ops.clear();

	const uint32_t effective_tile_budget = (tile_budget == 0u) ? 0xFFFF'FFFFu : tile_budget;
	uint32_t remaining_tile_budget = effective_tile_budget;
	uint32_t remaining_crater_budget = terrain::CraterBatchConfig::kDefaultCraterBudget;

	core::StepTelemetryRecorder &telemetry = core.telemetry;
	const uint64_t t_start_ns = core::now_ns();

	for (std::size_t ti = 0u; ti < terrain_count; ++ti) {
		TerrainEntry &entry = terrains[ti];
		if (!entry.deformable) continue;
		const uint32_t t_slot = core.bodies.slot_of(entry.body);
		if (t_slot == kInvalidIndex) continue;
		geom::HeightFieldGrid *hf = core.shapes.heightfield_mut(entry.hf_payload);
		if (hf == nullptr || !hf->is_initialized()) continue;

		const TerrainHandle th = core.terrains.handle_at(ti);
		rebind_terrain_entry(core, th, entry);

		terrain::CraterBatchScratch &scratch = core.scratch_crater_batch;
		scratch.ops.clear();

		for (const terrain::PreparedCraterOp &pop : prev_pending.span()) {
			if (pop.event.terrain_slot == t_slot) {
				(void)scratch.ops.try_push_back(pop);
			}
		}
		for (const matter::ImpactEvent &ev : deduped.span()) {
			if (ev.terrain_slot != t_slot) continue;
			matter::ImpactEvent routed = ev;
			if (routed.terrain_material == kInvalidIndex || !core.materials.is_valid(routed.terrain_material)) {
				routed.terrain_material = entry.material;
			}
			terrain::PreparedCraterOp op{};
			if (terrain::prepare_crater_op(*hf, core.materials, entry.origin, entry.params, routed, false, op)) {
				(void)scratch.ops.try_push_back(op);
			}
		}
		if (scratch.ops.empty()) continue;

		// 3) Deterministic canonical sort & overlapping-AABB union-find coalescing.
		terrain::build_crater_clusters(scratch.ops, scratch);
		if (scratch.clusters.empty()) continue;

		bool any_deformed = false;
		bool any_sdf_carved = false;
		spatial::SpaceBounds union_region = spatial::SpaceBounds::empty();
		const math::SimdVec3 hf_origin = hf->origin();
		const math::SimdVec3 hf_scale = hf->cell_scale();
		uint32_t admitted_clusters = 0u;

		for (const terrain::CraterCluster &cl : scratch.clusters.span()) {
			const auto cl_ops = scratch.ops.span().subspan(cl.op_begin, cl.op_count);
			const bool must_admit = (admitted_clusters == 0u);
			const bool fits_budget = (cl.op_count <= remaining_crater_budget) &&
			                         (cl.estimated_tiles <= remaining_tile_budget);
			if (!must_admit && !fits_budget) {
				// Defer uncarved cluster to next tick so One Spatial Truth holds on every frame!
				for (const terrain::PreparedCraterOp &pop : cl_ops) {
					(void)core.pending_crater_ops.try_push_back(pop);
				}
				continue;
			}

			const terrain::CraterClusterResult cres =
				terrain::apply_crater_cluster_deferred(*hf, entry.params, cl_ops, cl, scratch);
			++admitted_clusters;
			remaining_crater_budget = (cl.op_count < remaining_crater_budget) ? (remaining_crater_budget - cl.op_count) : 0u;
			remaining_tile_budget = (cl.estimated_tiles < remaining_tile_budget) ? (remaining_tile_budget - cl.estimated_tiles) : 0u;

			if (!cres.deformed) continue;
			any_deformed = true;

			for (const terrain::PreparedCraterOp &pop : cl_ops) {
				(void)entry.edit_log.record_crater(pop.event);
				if (entry.sdf_shape.is_valid() && entry.sdf_payload != kInvalidIndex) {
					const float sdf_r = std::max(pop.radius, pop.event.footprint_radius);
					const terrain::SdfCarveResult sdf_res = entry.terrain.carve_crater_sdf_world(pop.event.world_point, sdf_r);
					if (sdf_res.carved) any_sdf_carved = true;
				}
			}

			// Accumulate world-space union AABB covering bowl + rim + wake margin.
			const double x0 = static_cast<double>(hf_origin.x()) + static_cast<double>(cres.gx0) * hf_scale.x() - 4.0;
			const double x1 = static_cast<double>(hf_origin.x()) + static_cast<double>(cres.gx1) * hf_scale.x() + 4.0;
			const double z0 = static_cast<double>(hf_origin.z()) + static_cast<double>(cres.gy0) * hf_scale.z() - 4.0;
			const double z1 = static_cast<double>(hf_origin.z()) + static_cast<double>(cres.gy1) * hf_scale.z() + 4.0;
			const auto [tmin, tmax] = hf->tile_root_bounds(
				static_cast<uint32_t>(std::max(0, cres.gx0)) >> geom::HeightFieldGrid::kTileShift,
				static_cast<uint32_t>(std::max(0, cres.gy0)) >> geom::HeightFieldGrid::kTileShift);
			const double y_lo = (std::isfinite(tmin) ? static_cast<double>(tmin) : 0.0) - static_cast<double>(std::max(cres.max_depth, 2.0f)) - 3.0;
			const double y_hi = (std::isfinite(tmax) ? static_cast<double>(tmax) : 0.0) + static_cast<double>(std::max(cres.max_depth, 2.0f)) + 3.0;
			const spatial::SpaceBounds cl_bounds{
				entry.origin.translated(math::SimdDVec3(0.5 * (x0 + x1), 0.5 * (y_lo + y_hi), 0.5 * (z0 + z1))),
				math::SimdDVec3(0.5 * (x1 - x0), 0.5 * (y_hi - y_lo), 0.5 * (z1 - z0))};
			union_region.expand_to_include(cl_bounds);
		}

		if (!any_deformed) continue;

		// 4) Single parallel dirty-tile commit (JobTier::Performance) — One Spatial Truth.
		(void)terrain::commit_crater_batch_tiles(*hf, &core.scheduler, 0u, scratch.dirty_tiles);
		const uint64_t new_rev = hf->revision();
		for (const geom::TileCoord tc : scratch.dirty_tiles.span()) {
			(void)core.scratch_dirty_terrain.try_push_back(
				matter::DirtyTerrainRegion{th, entry.shape, tc.tx, tc.ty, new_rev});
		}

		// Expand union_region Y range after refit so tall rims/deep bowls are strictly covered.
		const geom::LocalBounds hb = hf->bounds();
		if (hb.is_valid() && union_region.is_valid()) {
			const double hy0 = static_cast<double>(entry.origin.ly) + static_cast<double>(hb.min.y()) - 4.0;
			const double hy1 = static_cast<double>(entry.origin.ly) + static_cast<double>(hb.max.y()) + 4.0;
			const double cy = 0.5 * (hy0 + hy1);
			const double half_y = std::max(union_region.half_extents.y(), 0.5 * (hy1 - hy0));
			union_region.center.ly = cy;
			union_region.center.cy = entry.origin.cy;
			union_region.center.canonicalize();
			union_region.half_extents = math::SimdDVec3(union_region.half_extents.x(), half_y, union_region.half_extents.z());
		}

		// 5) Single shape/bounds sync + single region-scoped Swiss manifold invalidation + wake.
		// broadphase.optimize() is deferred to sync_active_body_bounds() once per substep.
		core.shapes.refresh_bounds(entry.shape);
		sync_single_body_bounds(core, t_slot);
		const auto body_pos = core.bodies.positions();
		(void)core.manifold_cache.invalidate_slot_in_bounds(t_slot, union_region, body_pos);
		if (any_sdf_carved) {
			core.shapes.refresh_bounds(entry.sdf_shape);
			if (entry.sdf_body.is_valid()) {
				const uint32_t sdf_slot = core.bodies.slot_of(entry.sdf_body);
				if (sdf_slot != kInvalidIndex) {
					(void)core.manifold_cache.invalidate_slot_in_bounds(sdf_slot, union_region, body_pos);
					sync_single_body_bounds(core, sdf_slot);
				}
			}
		}
		wake_dynamic_in_bounds(core, union_region, 0.25);
	}

	const uint64_t end_ns = core::now_ns();
	telemetry.add_phase_ns(core::StepPhase::Terrain, (end_ns >= t_start_ns) ? (end_ns - t_start_ns) : 0u);
}

} // namespace boil::world

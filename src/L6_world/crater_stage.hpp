// Boil Physics Engine — Layer 6 Batched Crater Routing & Deferred Sync Stage
// SPDX-License-Identifier: MIT

#pragma once

#include "L6_world/world_impl.hpp"

#include <cstdint>
#include <span>

namespace boil::world {

/// Deterministically sorts, deduplicates, coalesces, and applies CCD + solver terrain impacts
/// (plus any queued overflow ops from prior ticks) using:
///   - Deterministic work-unit budgets (`B_tile = 8` on `JobTier::Performance`)
///   - Single parallel `commit_dirty_tiles_parallel` per terrain
///   - Single region-scoped `manifold_cache.invalidate_slot_in_bounds` pass per terrain
///     (preserving warm-start manifolds for distant resting craft)
///   - Deferred `broadphase.optimize()` handled once at `sync_active_body_bounds()`
void route_terrain_impacts_batched(
	WorldCore &core,
	std::span<const matter::ImpactEvent> ccd_impacts,
	std::span<const matter::ImpactEvent> solver_impacts,
	uint32_t tile_budget = terrain::CraterBatchConfig::kDefaultTileBudget) noexcept;

/// Convenience wrapper draining any pending queued crater operations up to `tile_budget`.
inline void drain_pending_terrain_craters(
	WorldCore &core,
	uint32_t tile_budget = terrain::CraterBatchConfig::kDefaultTileBudget) noexcept {
	route_terrain_impacts_batched(core, {}, {}, tile_budget);
}

} // namespace boil::world

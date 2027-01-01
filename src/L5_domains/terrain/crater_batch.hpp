// Boil Physics Engine — Layer 5 Deterministic Sort-and-Coalesce Crater Batching
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>

#include "L0_core/soa_buffer.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L3_matter/material_table.hpp"
#include "L3_matter/space_coord.hpp"
#include "L5_domains/terrain/deformable_terrain.hpp"

#include <cstdint>
#include <span>

namespace boil::substrate {
class JobScheduler;
} // namespace boil::substrate

namespace boil::terrain {

/// Deterministic work-unit budgets (never wall-clock time) for crater salvo pacing.
struct CraterBatchConfig {
	static constexpr uint32_t kDefaultTileBudget = 8u;   ///< Locked Proto A B_tile = 8 on JobTier::Performance
	static constexpr uint32_t kDefaultCraterBudget = 64u;
	uint32_t max_craters_per_tick = kDefaultCraterBudget;
	uint32_t max_dirty_tiles_per_tick = kDefaultTileBudget;
};

/// Pre-validated crater excavation footprint prepared for deterministic clustering.
struct PreparedCraterOp {
	matter::ImpactEvent event{};
	float radius = 0.0f;
	float depth = 0.0f;
	float rim_outer = 0.0f;
	float compaction = 0.0f;
	double max_slope = 0.0;
	double local_x = 0.0;
	double local_z = 0.0;
	int32_t gx0 = 0, gx1 = 0, gy0 = 0, gy1 = 0;
	bool has_rim = false;
	bool bypass_threshold = false;
};

/// Result metadata for one coalesced crater cluster application.
struct CraterClusterResult {
	bool deformed = false;
	uint32_t crater_count = 0u;
	int32_t gx0 = 0, gx1 = 0, gy0 = 0, gy1 = 0;
	double excavated_volume = 0.0;
	double rim_deposited_volume = 0.0;
	float max_radius = 0.0f;
	float max_depth = 0.0f;
};

/// Coalesced group of spatially overlapping craters solved in a single bowl+rim+FCT pass.
struct CraterCluster {
	uint32_t op_begin = 0u;
	uint32_t op_count = 0u;
	int32_t gx0 = 0, gx1 = 0, gy0 = 0, gy1 = 0;
	uint32_t estimated_tiles = 0u;
};

/// Persistent reusable scratch buffers for zero steady-state crater batch allocations.
struct CraterBatchScratch {
	core::AlignedBuffer<PreparedCraterOp> ops;
	core::AlignedBuffer<PreparedCraterOp> sorted_ops;
	core::AlignedBuffer<uint32_t> parent;
	core::AlignedBuffer<uint32_t> comp_to_cluster;
	core::AlignedBuffer<CraterCluster> clusters;
	core::AlignedBuffer<double> patch_cur;
	core::AlignedBuffer<double> patch_orig;
	core::AlignedBuffer<double> patch_weights;
	core::AlignedBuffer<double> patch_rim;
	core::AlignedBuffer<double> patch_flux;
	core::AlignedBuffer<double> patch_cap;
	core::AlignedBuffer<uint8_t> patch_flags;
	core::AlignedBuffer<geom::TileCoord> dirty_tiles;
};

/// Builds a `PreparedCraterOp` matching `DeformableTerrain::apply_impact` sizing & guards.
/// Returns false if the impact is sub-threshold, invalid, or completely outside the grid.
[[nodiscard]] bool prepare_crater_op(
	const geom::HeightFieldGrid &hf,
	const matter::MaterialTable &materials,
	const matter::SpacePos &terrain_origin,
	const CraterParams &params,
	const matter::ImpactEvent &event,
	bool bypass_threshold,
	PreparedCraterOp &out_op) noexcept;

/// Deterministically sorts `io_ops` canonically and coalesces overlapping AABBs via union-find.
/// Reorders `io_ops` into cluster-contiguous order matching `out_clusters`.
void build_crater_clusters(
	core::AlignedBuffer<PreparedCraterOp> &io_ops,
	CraterBatchScratch &scratch) noexcept;

/// Executes one coalesced cluster (single bowl pass + single normalized rim pass + single FCT
/// talus pass) writing dirty heights into `hf` without committing tile quadtrees yet.
[[nodiscard]] CraterClusterResult apply_crater_cluster_deferred(
	geom::HeightFieldGrid &hf,
	const CraterParams &params,
	std::span<const PreparedCraterOp> cluster_ops,
	const CraterCluster &cluster,
	CraterBatchScratch &scratch) noexcept;

/// Commits dirty tiles in `hf` using `B_tile = max_dirty_tiles_per_tick` on `JobTier::Performance`.
size_t commit_crater_batch_tiles(
	geom::HeightFieldGrid &hf,
	substrate::JobScheduler *scheduler,
	uint32_t max_dirty_tiles_per_tick,
	core::AlignedBuffer<geom::TileCoord> &out_dirty_tiles) noexcept;

} // namespace boil::terrain

// Boil Physics Engine — Layer 4 Non-Virtual Parallel Space Narrowphase
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/types.hpp>

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/job_scheduler.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/material_table.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <cstdint>
#include <span>

namespace boil::spatial {

class ManifoldCache;

struct NarrowphaseConfig {
	float contact_slop = 1.0e-3f;          // Speculative / touching distance tolerance (m)
	uint32_t parallel_grain_size = 32u;    // Candidate broadphase pairs per worker chunk
	uint32_t max_hierarchy_depth = 16u;    // Maximum compound / decorator recursion depth
	uint32_t max_manifolds_per_pair = 16u; // Safety cap on distinct manifolds emitted per pair
};

/// Reusable per-step narrowphase scratch storage eliminating per-frame chunk heap allocations.
struct NarrowphaseScratch {
	struct alignas(BOIL_CACHE_LINE_SIZE) ChunkOutput {
		core::AlignedBuffer<ContactManifold> manifolds;
		uint32_t min_slot_a = kInvalidIndex;
		uint32_t min_slot_b = kInvalidIndex;
		uint32_t max_slot_a = 0u;
		uint32_t max_slot_b = 0u;
		bool needs_global_sort = false;
	};
	core::AlignedBuffer<ChunkOutput, BOIL_CACHE_LINE_SIZE> chunks;
	core::AlignedBuffer<std::size_t> chunk_offsets;
};

/// Non-virtual parallel narrowphase anchored at each pair's `pos_a` (SpacePos) before
/// dropping into local FP32 NEON geometry. Preserves sub-millimeter precision at 10^15 m+.
class BOIL_EXPORT Narrowphase {
public:
	Narrowphase() noexcept = default;
	explicit Narrowphase(const NarrowphaseConfig &config) noexcept : m_config(config) {}

	/// Collides a single broadphase pair `(slot_a, slot_b)` using exact `SpacePos` subtraction
	/// (`rel_pos = pos_b - pos_a`, `base_origin = pos_a`) and appends resulting manifolds.
	/// Set `skip_bp_bounds_recheck = true` when pairs already passed exact broadphase overlap checks.
	void collide_pair(
		const BroadPhasePair &pair,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		const matter::MaterialTable &materials,
		core::AlignedBuffer<ContactManifold> &out_manifolds,
		bool skip_bp_bounds_recheck = false) const noexcept;

	/// Executes narrowphase over all candidate pairs, optionally fanning out across `scheduler`
	/// into cache-line-isolated per-chunk buffers. Clears `out_manifolds`, merges results, and
	/// sorts canonically by `(slot_a, slot_b, sub_a.bits, sub_b.bits)` (with deterministic
	/// geometric tie-breakers) so serial and parallel runs are bit-identical.
	void collide_pairs(
		std::span<const BroadPhasePair> pairs,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		const matter::MaterialTable &materials,
		core::AlignedBuffer<ContactManifold> &out_manifolds,
		substrate::JobScheduler *scheduler = nullptr) const noexcept;

	/// Reusable-scratch overload supporting fused lock-free warm-start cache reads, parallel
	/// prefix-sum compaction, and skipping redundant single-leaf broadphase AABB re-checks.
	void collide_pairs(
		std::span<const BroadPhasePair> pairs,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		const matter::MaterialTable &materials,
		core::AlignedBuffer<ContactManifold> &out_manifolds,
		substrate::JobScheduler *scheduler,
		NarrowphaseScratch &scratch,
		substrate::JobTier tier = substrate::JobTier::Performance,
		const ManifoldCache *warm_cache = nullptr,
		bool skip_bp_bounds_recheck = false) const noexcept;

	[[nodiscard]] const NarrowphaseConfig &config() const noexcept { return m_config; }
	void set_config(const NarrowphaseConfig &config) noexcept { m_config = config; }

private:
	NarrowphaseConfig m_config{};
};

} // namespace boil::spatial

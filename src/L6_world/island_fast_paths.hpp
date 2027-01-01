// Boil Physics Engine — Layer 6 Island, Remap, Sleep & Free-Singleton Fast Paths
// SPDX-License-Identifier: MIT

#pragma once

#include "L6_world/world_impl.hpp"

#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>

#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::world {

inline constexpr uint32_t kHashSlotThreshold = 16u;
inline constexpr uint32_t kLargeIslandContactThreshold = 256u;
inline constexpr uint32_t kParallelProjectThreshold = 256u;

/// Sizes `scratch_pos_deltas` / `scratch_has_pos_delta` (and optional rotation dirty buffers)
/// and advances the O(1) generation stamp `core.pos_delta_gen_cur` (clearing only on wrap).
[[nodiscard]] ErrorCode ensure_and_advance_pos_delta_gen(
	WorldCore &core,
	std::size_t body_count,
	bool any_linear_cast) noexcept;

/// Direct-indexed generation-stamped slot lookup (O(1) L1D load, zero hashing) for islands
/// with > kHashSlotThreshold bodies, and compact linear scan for tiny islands.
[[nodiscard]] BOIL_FORCE_INLINE uint32_t find_local_body_index_fast(
	const IslandScratch &work,
	std::span<const matter::LocalSolverBody> lb,
	uint32_t slot) noexcept
{
	if (slot == kInvalidIndex) return kInvalidIndex;
	if (!work.use_direct_slot_map) {
		for (uint32_t i = 0u, n = static_cast<uint32_t>(lb.size()); i < n; ++i) {
			if (lb[i].body_slot == slot) return i;
		}
		return kInvalidIndex;
	}
	if (slot < work.slot_to_local_gen.size() && work.slot_to_local_gen[slot] == work.slot_gen_cur) {
		return work.slot_to_local[slot];
	}
	return kInvalidIndex;
}

/// Projects island bodies into local solver space (parallelized for large islands), records
/// `init_pos`/`init_rot`, and populates the direct generation-stamped `slot_to_local` table
/// in a single fused pass. When `core.gravity.source_count() == 0`, reads uniform gravity
/// directly instead of `scratch_verlet_grav` (safe even for bodies woken during island build).
[[nodiscard]] ErrorCode project_island_to_local_fast(
	WorldCore &core,
	const matter::IslandSlice &proj_island,
	std::span<const uint32_t> all_body_slots,
	IslandScratch &work,
	double dt_sub,
	substrate::JobScheduler *inner_scheduler,
	substrate::JobTier island_tier) noexcept;

/// Fuses `project_manifold_to_origin` directly into contact remapping (eliminating a full
/// extra sweep over `core.scratch_manifolds`) and parallelizes for large islands.
void remap_island_contacts_fast(
	WorldCore &core,
	const matter::IslandSlice &proj_island,
	std::span<const uint32_t> all_contact_indices,
	IslandScratch &work,
	std::span<const matter::LocalSolverBody> real_lb_span,
	substrate::JobScheduler *inner_scheduler,
	substrate::JobTier island_tier) noexcept;

/// Integrates all untouched free-singleton dynamic bodies straight from `core.islands.free_slots()`
/// with zero `IslandSlice` indirection, zero sorting, and zero redundant `DQuat` swap for
/// non-spinning bodies when `any_linear_cast` is true.
void integrate_free_singletons_fast(
	WorldCore &core,
	double dt_sub,
	bool any_linear_cast,
	substrate::JobTier all_tier,
	bool &out_any_free_rot_dirty) noexcept;

/// Saves start-of-step rotations strictly for dynamic bodies inside connected islands (skipping
/// thousands of free singletons) before solving when `any_linear_cast` is true.
[[nodiscard]] ErrorCode save_connected_island_rots(WorldCore &core) noexcept;

/// Restores deferred free-singleton rotations written into `core.scratch_prev_rot` after CCD.
void restore_dirty_free_rots(WorldCore &core) noexcept;

/// Computes how many leading large islands to run sequentially with internal parallelism;
/// remaining large islands (e.g. EARLY Pyramid's 6 horizontal layers) run concurrently with
/// small islands using `inner_scheduler = nullptr`, scaled dynamically to `perf_worker_count()`.
[[nodiscard]] uint32_t select_sequential_large_island_count(
	const WorldCore &core,
	std::span<const matter::IslandSlice> isl_span,
	uint32_t large_count,
	uint32_t small_count) noexcept;

/// Post-solve sleep evaluation using an `all_non_dyn_static_rest` fast path, lazy `post_ov`
/// computation (avoiding `1.0 / inv_m` when any body is moving), and free-singleton bypass
/// when `!cfg.allow_free_body_sleep`.
void update_post_solve_island_sleep_fast(WorldCore &core, float dt_sub_f) noexcept;

} // namespace boil::world

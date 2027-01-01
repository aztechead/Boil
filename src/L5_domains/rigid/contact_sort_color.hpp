// Boil Physics Engine — Layer 5A Contact Bottom-Up Radix Sort & Color-First Planner
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>

#include "L1_substrate/math_simd.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L4_spatial/spatial_types.hpp"
#include "L5_domains/rigid/large_island_splitter.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace boil::rigid {

/// Compact 16-byte sort key used to order contact manifolds bottom-up along gravity
/// BEFORE running graph coloring or compiling 320 B hot / 192 B cold solver structs.
struct HeightOrderKey {
	uint32_t h_key = 0u;        ///< Float-flipped height along gravity up-axis (ascending = bottom-up)
	uint32_t local_a = 0u;      ///< Local body A index into the solver bodies span
	uint32_t local_b = 0u;      ///< Local body B index into the solver bodies span
	uint32_t manifold_idx = 0u; ///< Original index into the input manifolds span
};
static_assert(sizeof(HeightOrderKey) == 16u);

/// Reusable scratch storage for bottom-up radix sorting and color-first compilation.
struct ContactSortColorScratch {
	std::vector<HeightOrderKey> keys;
	std::vector<HeightOrderKey> keys_scratch;
	std::vector<LargeIslandSplitter::EdgeRef> edges;
	std::vector<uint32_t> color_to_manifold;
	std::vector<uint32_t> bu_to_color;
	uint32_t diff_b = 0u;
	uint32_t diff_a = 0u;
	uint32_t diff_h = 0u;
};

/// Output batch layout produced by build_color_first_plan() when graph coloring runs.
struct ColorFirstPlan {
	std::array<LargeIslandSplitter::BatchRange, LargeIslandSplitter::kMaxColorBatches> batches{};
	uint32_t active_batch_count = 0u;
	uint32_t max_batch_count = 0u;
	LargeIslandSplitter::BatchRange serial_batch{};
	uint32_t valid_count = 0u;
	bool colored = false;
};

/// Branchless IEEE-754 float -> order-preserving uint32_t key (normalizes -0.0f and non-finite to +0.0f).
[[nodiscard]] BOIL_FORCE_INLINE uint32_t float_to_sortable_u32(float f) noexcept {
	if (!std::isfinite(f)) {
		f = 0.0f;
	}
	uint32_t bits = 0u;
	__builtin_memcpy(&bits, &f, sizeof(bits));
	if (bits == 0x8000'0000u) {
		bits = 0u;
	}
	const uint32_t mask = (bits & 0x8000'0000u) ? 0xFFFF'FFFFu : 0x8000'0000u;
	return bits ^ mask;
}

/// Stable, deterministic O(N) LSB 11-bit radix sort ordering HeightOrderKey by
/// (h_key, local_a, local_b) while preserving relative manifold_idx order on ties.
void radix_sort_height_keys(
	std::vector<HeightOrderKey> &keys,
	std::vector<HeightOrderKey> &scratch,
	uint32_t diff_b = 0xFFFF'FFFFu,
	uint32_t diff_a = 0xFFFF'FFFFu,
	uint32_t diff_h = 0xFFFF'FFFFu) noexcept;

/// Filters valid contact manifolds and builds compact 16 B keys directly from local bodies
/// and manifold slot pairs without touching contact point arrays or compiled structs.
void build_bottom_up_keys(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const spatial::ContactManifold> manifolds,
	bool has_gravity,
	const math::SimdVec3 &up,
	std::vector<HeightOrderKey> &out_keys,
	uint32_t *out_diff_b = nullptr,
	uint32_t *out_diff_a = nullptr,
	uint32_t *out_diff_h = nullptr) noexcept;

/// Builds the direct color-first compile plan:
///  1. Collects valid manifolds into 16 B HeightOrderKeys (bottom-up order).
///  2. When has_gravity, sorts keys in O(N) via radix_sort_height_keys().
///  3. When color_split is true, colors bottom-up edges via LargeIslandSplitter, writes
///     scratch.color_to_manifold[color_idx] = raw_manifold_idx, and writes the inverse
///     permutation scratch.bu_to_color[bu_idx] = color_idx for shock propagation.
///  4. When color_split is false, writes scratch.color_to_manifold[bu_idx] = raw_manifold_idx.
[[nodiscard]] ColorFirstPlan build_color_first_plan(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const spatial::ContactManifold> manifolds,
	bool has_gravity,
	const math::SimdVec3 &up,
	bool color_split,
	LargeIslandSplitter &splitter,
	ContactSortColorScratch &scratch) noexcept;

} // namespace boil::rigid

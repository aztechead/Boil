// Boil Physics Engine — Layer 2 Pure 4-Wide ARM64 NEON SoA BVH4
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_types.hpp"

#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <bit>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

namespace boil::substrate {
class JobScheduler;
enum class JobTier : uint8_t;
} // namespace boil::substrate

namespace boil::geom {

/// 128-byte (1 Apple Silicon cache line) 4-wide SoA BVH node.
/// Encoding per lane `l` in [0..3]:
///   - `counts[l] > 0`                        : leaf covering `item_indices[children[l] .. children[l] + counts[l])`.
///   - `counts[l] == 0 && children[l] != kInv`: internal node index into `nodes()`.
///   - `counts[l] == 0 && children[l] == kInv`: empty slot (bounds = [+inf, -inf]).
struct alignas(64) Bvh4Node {
	float min_x[4];
	float min_y[4];
	float min_z[4];
	float max_x[4];
	float max_y[4];
	float max_z[4];
	uint32_t children[4];
	uint32_t counts[4];
};
static_assert(sizeof(Bvh4Node) == 128u, "Bvh4Node must occupy exactly one 128-byte Apple Silicon cache line");

/// Persistent scratch buffers reused by `Bvh4Tree::build_fast_dynamic` for zero steady-state allocations.
struct Bvh4BuildScratch {
	struct StackItem {
		uint32_t node_idx;
		uint32_t start;
		uint32_t count;
		uint32_t depth;
	};

	core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> packed_morton;
	core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> packed_morton_tmp;
	core::AlignedBuffer<StackItem, BOIL_SIMD_ALIGN> build_stack;
	core::AlignedBuffer<LocalBounds, BOIL_SIMD_ALIGN> chunk_c2_bounds;
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> chunk_hist;
	core::AlignedBuffer<core::AlignedBuffer<Bvh4Node, BOIL_CACHE_LINE_SIZE>, BOIL_SIMD_ALIGN> bucket_nodes;
	core::AlignedBuffer<core::AlignedBuffer<StackItem, BOIL_SIMD_ALIGN>, BOIL_SIMD_ALIGN> bucket_stacks;
};

/// Pure 4-wide ARM64 NEON BVH4 acceleration structure with SAH-binned builder and incremental refit.
class Bvh4Tree {
public:
	static constexpr uint32_t kDefaultMaxLeafItems = 4u;
	static constexpr uint32_t kMaxTraversalStack = 256u;

	Bvh4Tree() noexcept = default;
	~Bvh4Tree() noexcept = default;

	Bvh4Tree(const Bvh4Tree &) = delete;
	Bvh4Tree &operator=(const Bvh4Tree &) = delete;
	Bvh4Tree(Bvh4Tree &&) noexcept = default;
	Bvh4Tree &operator=(Bvh4Tree &&) noexcept = default;

	/// Builds a 4-wide BVH by constructing a binned SAH binary BVH and collapsing top-down.
	[[nodiscard]] Result<void> build(
		std::span<const LocalBounds> item_bounds,
		uint32_t max_leaf_items = kDefaultMaxLeafItems) noexcept;

	/// Cached subtree descriptor for zero-atomic parallel bottom-up refit.
	struct RefitSubtree {
		uint32_t root = 0u;
		uint32_t node_begin = 0u;
		uint32_t node_end = 0u; ///< When > node_begin, slice is contiguous for zero-stack reverse scan.
	};

	/// Fast dynamic 4-wide BVH builder using packed u64 Morton codes and 8-bit LSB radix sort
	/// (or top-6-bit MSD parallel subtree build when `scheduler != nullptr` and N is large).
	/// Reuses `scratch` and internal node/index buffers for zero steady-state heap allocations.
	[[nodiscard]] Result<void> build_fast_dynamic(
		std::span<const LocalBounds> item_bounds,
		Bvh4BuildScratch &scratch,
		uint32_t max_leaf_items = kDefaultMaxLeafItems,
		substrate::JobScheduler *scheduler = nullptr,
		substrate::JobTier tier = static_cast<substrate::JobTier>(0)) noexcept;

	/// Bottom-up O(N) refit preserving topology for dynamic or mutated item bounds.
	/// When `scheduler != nullptr`, refits cached depth-2/3 disjoint subtrees in parallel with zero atomics.
	/// `item_bounds.size()` must match `item_count()`.
	[[nodiscard]] Result<void> refit(
		std::span<const LocalBounds> item_bounds,
		substrate::JobScheduler *scheduler = nullptr,
		substrate::JobTier tier = static_cast<substrate::JobTier>(0)) noexcept;

	/// Lazily constructs parent-link and item-to-leaf metadata for O(log N) incremental refits.
	/// Static meshes never allocate these buffers unless requested.
	[[nodiscard]] Result<void> ensure_incremental_index() noexcept;

	/// Recomputes only the leaf containing `item_index` and walks its ancestor chain to root,
	/// early-exiting immediately when an ancestor's union bounds are unchanged.
	/// Lazily calls `ensure_incremental_index()` when needed; returns `false` if unbuilt,
	/// out of range, or indexing failed.
	bool refit_item(uint32_t item_index, std::span<const LocalBounds> all_item_bounds) noexcept;

	/// Incrementally refits each dirty item index in `dirty_items` via the ancestor-only path.
	void refit_items(std::span<const uint32_t> dirty_items, std::span<const LocalBounds> all_item_bounds) noexcept;

	/// Releases optional incremental refit index buffers without altering tree topology.
	void clear_incremental_index() noexcept;

	/// Deterministic Kopta 12+16 BVH4 lane-swap treelet rotations driven by `io_opath`.
	/// Performs up to `max_rotations` improving swaps (sibling 16-pair + parent-child 12-pair)
	/// strictly preserving tree acyclicity and parent union bounds. Returns rotations applied.
	uint32_t optimize_incremental_rotations(uint32_t max_rotations, uint32_t &io_opath) noexcept;

	/// Ratio of current refitted SAH surface-area cost to the last build's SAH cost (1.0 when freshly built).
	[[nodiscard]] float sah_bloat_ratio() const noexcept {
		return (m_build_sah_cost > 0.0f) ? (m_cur_sah_cost / m_build_sah_cost) : 1.0f;
	}

	void clear() noexcept;

	/// Visits every conservative candidate item index whose leaf bounds overlap `box` (100% recall, zero false negatives).
	/// `on_leaf_item` may return `void` or `bool` (returning `false` stops traversal early).
	template <typename Visitor>
	void query_aabb(const LocalBounds &box, Visitor &&on_leaf_item) const noexcept {
		if (m_nodes.empty() || !box.is_valid()) {
			return;
		}

		const math::SimdVec4 q_min_x = math::SimdVec4::splat(box.min.x());
		const math::SimdVec4 q_min_y = math::SimdVec4::splat(box.min.y());
		const math::SimdVec4 q_min_z = math::SimdVec4::splat(box.min.z());
		const math::SimdVec4 q_max_x = math::SimdVec4::splat(box.max.x());
		const math::SimdVec4 q_max_y = math::SimdVec4::splat(box.max.y());
		const math::SimdVec4 q_max_z = math::SimdVec4::splat(box.max.z());
		static constexpr uint32_t kLaneBits[4] = {1u, 2u, 4u, 8u};
		const uint32x4_t lane_bits = vld1q_u32(kLaneBits);

		uint32_t stack[kMaxTraversalStack];
		uint32_t sp = 0u;
		stack[sp++] = 0u;

		if (BOIL_LIKELY(box.min.is_finite() && box.max.is_finite())) {
			// Empty lanes hold [+inf, -inf], so finite queries strictly fail the 6-compare NEON slab.
			while (sp > 0u) {
				const Bvh4Node &node = m_nodes[stack[--sp]];
				const math::SimdVec4 bmin_x = math::SimdVec4::load4(node.min_x);
				const math::SimdVec4 bmin_y = math::SimdVec4::load4(node.min_y);
				const math::SimdVec4 bmin_z = math::SimdVec4::load4(node.min_z);
				const math::SimdVec4 bmax_x = math::SimdVec4::load4(node.max_x);
				const math::SimdVec4 bmax_y = math::SimdVec4::load4(node.max_y);
				const math::SimdVec4 bmax_z = math::SimdVec4::load4(node.max_z);

				const uint32x4_t h_x = vandq_u32(bmin_x.cmp_le(q_max_x).v, bmax_x.cmp_ge(q_min_x).v);
				const uint32x4_t h_y = vandq_u32(bmin_y.cmp_le(q_max_y).v, bmax_y.cmp_ge(q_min_y).v);
				const uint32x4_t h_z = vandq_u32(bmin_z.cmp_le(q_max_z).v, bmax_z.cmp_ge(q_min_z).v);
				const uint32x4_t hit = vandq_u32(vandq_u32(h_x, h_y), h_z);

				uint32_t hit_mask = vaddvq_u32(vandq_u32(hit, lane_bits));
				while (hit_mask != 0u) {
					const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hit_mask));
					hit_mask &= (hit_mask - 1u);
					const uint32_t child = node.children[lane];
					const uint32_t count = node.counts[lane];
					if (count > 0u) {
						for (uint32_t j = 0u; j < count; ++j) {
							const uint32_t item_idx = m_item_indices[child + j];
							if constexpr (std::is_convertible_v<std::invoke_result_t<Visitor &, uint32_t>, bool>) {
								if (!on_leaf_item(item_idx)) {
									return;
								}
							} else {
								on_leaf_item(item_idx);
							}
						}
					} else if (sp < kMaxTraversalStack) {
						stack[sp++] = child;
					}
				}
			}
			return;
		}

		// Non-finite query box guard (e.g. +/-inf): mask out empty sentinel lanes explicitly.
		const math::SimdUVec4 k_invalid = math::SimdUVec4::splat(kInvalidIndex);
		while (sp > 0u) {
			const Bvh4Node &node = m_nodes[stack[--sp]];
			const math::SimdVec4 bmin_x = math::SimdVec4::load4(node.min_x);
			const math::SimdVec4 bmin_y = math::SimdVec4::load4(node.min_y);
			const math::SimdVec4 bmin_z = math::SimdVec4::load4(node.min_z);
			const math::SimdVec4 bmax_x = math::SimdVec4::load4(node.max_x);
			const math::SimdVec4 bmax_y = math::SimdVec4::load4(node.max_y);
			const math::SimdVec4 bmax_z = math::SimdVec4::load4(node.max_z);
			const math::SimdUVec4 ch_vec = math::SimdUVec4::load4(node.children);

			const math::SimdUVec4 hit =
				bmin_x.cmp_le(bmax_x) & bmin_y.cmp_le(bmax_y) & bmin_z.cmp_le(bmax_z) &
				bmin_x.cmp_le(q_max_x) & bmax_x.cmp_ge(q_min_x) &
				bmin_y.cmp_le(q_max_y) & bmax_y.cmp_ge(q_min_y) &
				bmin_z.cmp_le(q_max_z) & bmax_z.cmp_ge(q_min_z) &
				~ch_vec.cmp_eq(k_invalid);

			uint32_t hit_mask = vaddvq_u32(vandq_u32(hit.v, lane_bits));
			while (hit_mask != 0u) {
				const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hit_mask));
				hit_mask &= (hit_mask - 1u);
				const uint32_t child = node.children[lane];
				const uint32_t count = node.counts[lane];
				if (count > 0u) {
					for (uint32_t j = 0u; j < count; ++j) {
						const uint32_t item_idx = m_item_indices[child + j];
						if constexpr (std::is_convertible_v<std::invoke_result_t<Visitor &, uint32_t>, bool>) {
							if (!on_leaf_item(item_idx)) {
								return;
							}
						} else {
							on_leaf_item(item_idx);
						}
					}
				} else if (sp < kMaxTraversalStack) {
					stack[sp++] = child;
				}
			}
		}
	}

	/// Visits every conservative candidate item index whose leaf bounds overlap `(center, radius)` (100% recall, zero false negatives).
	/// `on_leaf_item` may return `void` or `bool` (returning `false` stops traversal early).
	template <typename Visitor>
	void query_sphere(math::SimdVec3 center, float radius, Visitor &&on_leaf_item) const noexcept {
		if (m_nodes.empty() || radius < 0.0f) {
			return;
		}

		const math::SimdVec4 cx = math::SimdVec4::splat(center.x());
		const math::SimdVec4 cy = math::SimdVec4::splat(center.y());
		const math::SimdVec4 cz = math::SimdVec4::splat(center.z());
		const math::SimdVec4 zero = math::SimdVec4::zero();
		const math::SimdVec4 r_sq = math::SimdVec4::splat(radius * radius);
		const math::SimdUVec4 k_invalid = math::SimdUVec4::splat(kInvalidIndex);
		static constexpr uint32_t kLaneBits[4] = {1u, 2u, 4u, 8u};
		const uint32x4_t lane_bits = vld1q_u32(kLaneBits);

		uint32_t stack[kMaxTraversalStack];
		uint32_t sp = 0u;
		stack[sp++] = 0u;

		while (sp > 0u) {
			const Bvh4Node &node = m_nodes[stack[--sp]];
			const math::SimdVec4 bmin_x = math::SimdVec4::load4(node.min_x);
			const math::SimdVec4 bmin_y = math::SimdVec4::load4(node.min_y);
			const math::SimdVec4 bmin_z = math::SimdVec4::load4(node.min_z);
			const math::SimdVec4 bmax_x = math::SimdVec4::load4(node.max_x);
			const math::SimdVec4 bmax_y = math::SimdVec4::load4(node.max_y);
			const math::SimdVec4 bmax_z = math::SimdVec4::load4(node.max_z);
			const math::SimdUVec4 ch_vec = math::SimdUVec4::load4(node.children);

			const math::SimdVec4 dx = math::SimdVec4::max(math::SimdVec4::max(bmin_x - cx, zero), cx - bmax_x);
			const math::SimdVec4 dy = math::SimdVec4::max(math::SimdVec4::max(bmin_y - cy, zero), cy - bmax_y);
			const math::SimdVec4 dz = math::SimdVec4::max(math::SimdVec4::max(bmin_z - cz, zero), cz - bmax_z);
			const math::SimdVec4 dist_sq = math::SimdVec4::fma(dz, dz, math::SimdVec4::fma(dy, dy, dx * dx));

			const math::SimdUVec4 hit =
				bmin_x.cmp_le(bmax_x) & bmin_y.cmp_le(bmax_y) & bmin_z.cmp_le(bmax_z) &
				dist_sq.cmp_le(r_sq) & ~ch_vec.cmp_eq(k_invalid);

			uint32_t hit_mask = vaddvq_u32(vandq_u32(hit.v, lane_bits));
			while (hit_mask != 0u) {
				const uint32_t lane = static_cast<uint32_t>(std::countr_zero(hit_mask));
				hit_mask &= (hit_mask - 1u);
				const uint32_t child = node.children[lane];
				const uint32_t count = node.counts[lane];
				if (count > 0u) {
					for (uint32_t j = 0u; j < count; ++j) {
						const uint32_t item_idx = m_item_indices[child + j];
						if constexpr (std::is_convertible_v<std::invoke_result_t<Visitor &, uint32_t>, bool>) {
							if (!on_leaf_item(item_idx)) {
								return;
							}
						} else {
							on_leaf_item(item_idx);
						}
					}
				} else if (sp < kMaxTraversalStack) {
					stack[sp++] = child;
				}
			}
		}
	}

	/// Front-to-back 4-wide NEON slab ray traversal updating `best_t` via `on_leaf_item(item_idx, io_best_t)`.
	/// Returns the final `best_t` (initialized to `ray.max_t`).
	template <typename RayLeafFn>
	float query_ray(const Ray3f &ray, RayLeafFn &&on_leaf_item) const noexcept {
		if (m_nodes.empty() || ray.max_t < 0.0f) {
			return ray.max_t;
		}

		float best_t = ray.max_t;
		const float ox = ray.origin.x();
		const float oy = ray.origin.y();
		const float oz = ray.origin.z();
		const float dx = ray.direction.x();
		const float dy = ray.direction.y();
		const float dz = ray.direction.z();

		const bool active_x = (dx != 0.0f);
		const bool active_y = (dy != 0.0f);
		const bool active_z = (dz != 0.0f);

		const math::SimdVec4 orig_x = math::SimdVec4::splat(ox);
		const math::SimdVec4 orig_y = math::SimdVec4::splat(oy);
		const math::SimdVec4 orig_z = math::SimdVec4::splat(oz);
		const math::SimdVec4 inv_x = math::SimdVec4::splat(active_x ? (1.0f / dx) : 0.0f);
		const math::SimdVec4 inv_y = math::SimdVec4::splat(active_y ? (1.0f / dy) : 0.0f);
		const math::SimdVec4 inv_z = math::SimdVec4::splat(active_z ? (1.0f / dz) : 0.0f);
		const math::SimdVec4 zero = math::SimdVec4::zero();
		const math::SimdUVec4 k_invalid = math::SimdUVec4::splat(kInvalidIndex);

		struct StackEntry {
			uint32_t index;
			uint32_t count;
			float t_enter;
		};

		StackEntry stack[kMaxTraversalStack];
		uint32_t sp = 0u;
		stack[sp++] = StackEntry{0u, 0u, 0.0f};

		while (sp > 0u) {
			const StackEntry entry = stack[--sp];
			if (entry.t_enter > best_t) {
				continue;
			}
			if (entry.count > 0u) {
				for (uint32_t j = 0u; j < entry.count; ++j) {
					on_leaf_item(m_item_indices[entry.index + j], best_t);
				}
				continue;
			}

			const Bvh4Node &node = m_nodes[entry.index];
			const math::SimdVec4 bmin_x = math::SimdVec4::load4(node.min_x);
			const math::SimdVec4 bmin_y = math::SimdVec4::load4(node.min_y);
			const math::SimdVec4 bmin_z = math::SimdVec4::load4(node.min_z);
			const math::SimdVec4 bmax_x = math::SimdVec4::load4(node.max_x);
			const math::SimdVec4 bmax_y = math::SimdVec4::load4(node.max_y);
			const math::SimdVec4 bmax_z = math::SimdVec4::load4(node.max_z);
			const math::SimdUVec4 ch_vec = math::SimdUVec4::load4(node.children);

			math::SimdVec4 tmin = zero;
			math::SimdVec4 tmax = math::SimdVec4::splat(best_t);
			math::SimdUVec4 valid =
				~ch_vec.cmp_eq(k_invalid) &
				bmin_x.cmp_le(bmax_x) & bmin_y.cmp_le(bmax_y) & bmin_z.cmp_le(bmax_z);

			if (active_x) {
				const math::SimdVec4 tx0 = (bmin_x - orig_x) * inv_x;
				const math::SimdVec4 tx1 = (bmax_x - orig_x) * inv_x;
				tmin = math::SimdVec4::max(tmin, math::SimdVec4::min(tx0, tx1));
				tmax = math::SimdVec4::min(tmax, math::SimdVec4::max(tx0, tx1));
			} else {
				valid &= bmin_x.cmp_le(orig_x) & bmax_x.cmp_ge(orig_x);
			}

			if (active_y) {
				const math::SimdVec4 ty0 = (bmin_y - orig_y) * inv_y;
				const math::SimdVec4 ty1 = (bmax_y - orig_y) * inv_y;
				tmin = math::SimdVec4::max(tmin, math::SimdVec4::min(ty0, ty1));
				tmax = math::SimdVec4::min(tmax, math::SimdVec4::max(ty0, ty1));
			} else {
				valid &= bmin_y.cmp_le(orig_y) & bmax_y.cmp_ge(orig_y);
			}

			if (active_z) {
				const math::SimdVec4 tz0 = (bmin_z - orig_z) * inv_z;
				const math::SimdVec4 tz1 = (bmax_z - orig_z) * inv_z;
				tmin = math::SimdVec4::max(tmin, math::SimdVec4::min(tz0, tz1));
				tmax = math::SimdVec4::min(tmax, math::SimdVec4::max(tz0, tz1));
			} else {
				valid &= bmin_z.cmp_le(orig_z) & bmax_z.cmp_ge(orig_z);
			}

			const math::SimdUVec4 hit = valid & tmin.cmp_le(tmax);
			math::SimdVec4 t_sorted = tmin;
			math::SimdUVec4 lane_ids(0u, 1u, 2u, 3u);
			const uint32_t hit_count = math::sort4_true_ascending(hit, t_sorted, lane_ids);

			alignas(16) float sorted_t[4];
			alignas(16) uint32_t sorted_lanes[4];
			t_sorted.store4(sorted_t);
			lane_ids.store4(sorted_lanes);

			// Push farthest-to-nearest so nearest entry is popped first and tightens `best_t`.
			for (uint32_t i = hit_count; i > 0u; --i) {
				const uint32_t k = i - 1u;
				if (sp < kMaxTraversalStack) {
					const uint32_t lane = sorted_lanes[k];
					stack[sp++] = StackEntry{node.children[lane], node.counts[lane], sorted_t[k]};
				}
			}
		}

		return best_t;
	}

	/// Front-to-back 4-wide NEON Minkowski-inflated swept-AABB traversal over `[0, io_max_t]`.
	/// `on_leaf_item(item_idx, io_max_t)` may tighten `io_max_t` dynamically to prune farther subtrees.
	template <typename Visitor>
	void query_swept_aabb(
		math::SimdVec3 start_min,
		math::SimdVec3 start_max,
		math::SimdVec3 disp,
		float &io_max_t,
		Visitor &&on_leaf_item) const noexcept {
		if (m_nodes.empty() || io_max_t < 0.0f) {
			return;
		}
		if (!(start_min.x() <= start_max.x() && start_min.y() <= start_max.y() && start_min.z() <= start_max.z())) {
			return;
		}

		const math::SimdVec3 center = (start_min + start_max) * 0.5f;
		const math::SimdVec3 raw_he = math::SimdVec3::max(center - start_min, start_max - center);
		const math::SimdVec3 half_ext = math::SimdVec3::fma(center.abs() + raw_he, math::SimdVec3::splat(1.0e-6f), raw_he);

		const float ox = center.x();
		const float oy = center.y();
		const float oz = center.z();
		const float dx = disp.x();
		const float dy = disp.y();
		const float dz = disp.z();

		const float rcp_x = (dx != 0.0f) ? (1.0f / dx) : 0.0f;
		const float rcp_y = (dy != 0.0f) ? (1.0f / dy) : 0.0f;
		const float rcp_z = (dz != 0.0f) ? (1.0f / dz) : 0.0f;
		const bool active_x = (dx != 0.0f) && std::isfinite(rcp_x);
		const bool active_y = (dy != 0.0f) && std::isfinite(rcp_y);
		const bool active_z = (dz != 0.0f) && std::isfinite(rcp_z);

		const math::SimdVec4 orig_x = math::SimdVec4::splat(ox);
		const math::SimdVec4 orig_y = math::SimdVec4::splat(oy);
		const math::SimdVec4 orig_z = math::SimdVec4::splat(oz);
		const math::SimdVec4 he_x = math::SimdVec4::splat(half_ext.x());
		const math::SimdVec4 he_y = math::SimdVec4::splat(half_ext.y());
		const math::SimdVec4 he_z = math::SimdVec4::splat(half_ext.z());
		const math::SimdVec4 inv_x = math::SimdVec4::splat(active_x ? rcp_x : 0.0f);
		const math::SimdVec4 inv_y = math::SimdVec4::splat(active_y ? rcp_y : 0.0f);
		const math::SimdVec4 inv_z = math::SimdVec4::splat(active_z ? rcp_z : 0.0f);
		const math::SimdVec4 zero = math::SimdVec4::zero();
		const math::SimdUVec4 k_invalid = math::SimdUVec4::splat(kInvalidIndex);

		struct StackEntry {
			uint32_t index;
			uint32_t count;
			float t_enter;
		};

		StackEntry stack[kMaxTraversalStack];
		uint32_t sp = 0u;
		stack[sp++] = StackEntry{0u, 0u, 0.0f};

		while (sp > 0u) {
			const StackEntry entry = stack[--sp];
			if (entry.t_enter > io_max_t) {
				continue;
			}
			if (entry.count > 0u) {
				for (uint32_t j = 0u; j < entry.count; ++j) {
					on_leaf_item(m_item_indices[entry.index + j], io_max_t);
					if (entry.t_enter > io_max_t) {
						break;
					}
				}
				continue;
			}

			const Bvh4Node &node = m_nodes[entry.index];
			const math::SimdVec4 bmin_x = math::SimdVec4::load4(node.min_x);
			const math::SimdVec4 bmin_y = math::SimdVec4::load4(node.min_y);
			const math::SimdVec4 bmin_z = math::SimdVec4::load4(node.min_z);
			const math::SimdVec4 bmax_x = math::SimdVec4::load4(node.max_x);
			const math::SimdVec4 bmax_y = math::SimdVec4::load4(node.max_y);
			const math::SimdVec4 bmax_z = math::SimdVec4::load4(node.max_z);
			const math::SimdVec4 imin_x = bmin_x - he_x;
			const math::SimdVec4 imin_y = bmin_y - he_y;
			const math::SimdVec4 imin_z = bmin_z - he_z;
			const math::SimdVec4 imax_x = bmax_x + he_x;
			const math::SimdVec4 imax_y = bmax_y + he_y;
			const math::SimdVec4 imax_z = bmax_z + he_z;
			const math::SimdUVec4 ch_vec = math::SimdUVec4::load4(node.children);

			math::SimdVec4 tmin = zero;
			math::SimdVec4 tmax = math::SimdVec4::splat(io_max_t);
			math::SimdUVec4 valid =
				~ch_vec.cmp_eq(k_invalid) &
				bmin_x.cmp_le(bmax_x) & bmin_y.cmp_le(bmax_y) & bmin_z.cmp_le(bmax_z);

			if (active_x) {
				const math::SimdVec4 tx0 = (imin_x - orig_x) * inv_x;
				const math::SimdVec4 tx1 = (imax_x - orig_x) * inv_x;
				tmin = math::SimdVec4::max(tmin, math::SimdVec4::min(tx0, tx1));
				tmax = math::SimdVec4::min(tmax, math::SimdVec4::max(tx0, tx1));
			} else {
				valid &= imin_x.cmp_le(orig_x) & imax_x.cmp_ge(orig_x);
			}

			if (active_y) {
				const math::SimdVec4 ty0 = (imin_y - orig_y) * inv_y;
				const math::SimdVec4 ty1 = (imax_y - orig_y) * inv_y;
				tmin = math::SimdVec4::max(tmin, math::SimdVec4::min(ty0, ty1));
				tmax = math::SimdVec4::min(tmax, math::SimdVec4::max(ty0, ty1));
			} else {
				valid &= imin_y.cmp_le(orig_y) & imax_y.cmp_ge(orig_y);
			}

			if (active_z) {
				const math::SimdVec4 tz0 = (imin_z - orig_z) * inv_z;
				const math::SimdVec4 tz1 = (imax_z - orig_z) * inv_z;
				tmin = math::SimdVec4::max(tmin, math::SimdVec4::min(tz0, tz1));
				tmax = math::SimdVec4::min(tmax, math::SimdVec4::max(tz0, tz1));
			} else {
				valid &= imin_z.cmp_le(orig_z) & imax_z.cmp_ge(orig_z);
			}

			const math::SimdUVec4 hit = valid & tmin.cmp_le(tmax);
			math::SimdVec4 t_sorted = tmin;
			math::SimdUVec4 lane_ids(0u, 1u, 2u, 3u);
			const uint32_t hit_count = math::sort4_true_ascending(hit, t_sorted, lane_ids);

			alignas(16) float sorted_t[4];
			alignas(16) uint32_t sorted_lanes[4];
			t_sorted.store4(sorted_t);
			lane_ids.store4(sorted_lanes);

			for (uint32_t i = hit_count; i > 0u; --i) {
				const uint32_t k = i - 1u;
				if (sp < kMaxTraversalStack) {
					const uint32_t lane = sorted_lanes[k];
					stack[sp++] = StackEntry{node.children[lane], node.counts[lane], sorted_t[k]};
				}
			}
		}
	}

	/// Visits every item index whose bounding box is within `max_dist_sq` of `point`, ordered best-first.
	/// `on_leaf_item(item_idx, io_best_dist_sq)` may shrink `io_best_dist_sq` to prune farther subtrees.
	template <typename ClosestLeafFn>
	float query_closest(math::SimdVec3 point, float max_dist_sq, ClosestLeafFn &&on_leaf_item) const noexcept {
		if (m_nodes.empty() || max_dist_sq < 0.0f) {
			return max_dist_sq;
		}

		float best_dist_sq = max_dist_sq;
		const math::SimdVec4 px = math::SimdVec4::splat(point.x());
		const math::SimdVec4 py = math::SimdVec4::splat(point.y());
		const math::SimdVec4 pz = math::SimdVec4::splat(point.z());
		const math::SimdVec4 zero = math::SimdVec4::zero();
		const math::SimdUVec4 k_invalid = math::SimdUVec4::splat(kInvalidIndex);

		struct StackEntry {
			uint32_t index;
			uint32_t count;
			float dist_sq;
		};

		StackEntry stack[kMaxTraversalStack];
		uint32_t sp = 0u;
		stack[sp++] = StackEntry{0u, 0u, 0.0f};

		while (sp > 0u) {
			const StackEntry entry = stack[--sp];
			if (entry.dist_sq > best_dist_sq) {
				continue;
			}
			if (entry.count > 0u) {
				for (uint32_t j = 0u; j < entry.count; ++j) {
					on_leaf_item(m_item_indices[entry.index + j], best_dist_sq);
				}
				continue;
			}

			const Bvh4Node &node = m_nodes[entry.index];
			const math::SimdVec4 bmin_x = math::SimdVec4::load4(node.min_x);
			const math::SimdVec4 bmin_y = math::SimdVec4::load4(node.min_y);
			const math::SimdVec4 bmin_z = math::SimdVec4::load4(node.min_z);
			const math::SimdVec4 bmax_x = math::SimdVec4::load4(node.max_x);
			const math::SimdVec4 bmax_y = math::SimdVec4::load4(node.max_y);
			const math::SimdVec4 bmax_z = math::SimdVec4::load4(node.max_z);
			const math::SimdUVec4 ch_vec = math::SimdUVec4::load4(node.children);

			const math::SimdVec4 dx = math::SimdVec4::max(math::SimdVec4::max(bmin_x - px, zero), px - bmax_x);
			const math::SimdVec4 dy = math::SimdVec4::max(math::SimdVec4::max(bmin_y - py, zero), py - bmax_y);
			const math::SimdVec4 dz = math::SimdVec4::max(math::SimdVec4::max(bmin_z - pz, zero), pz - bmax_z);
			const math::SimdVec4 dist_sq = math::SimdVec4::fma(dz, dz, math::SimdVec4::fma(dy, dy, dx * dx));

			const math::SimdUVec4 hit =
				bmin_x.cmp_le(bmax_x) & bmin_y.cmp_le(bmax_y) & bmin_z.cmp_le(bmax_z) &
				dist_sq.cmp_le(math::SimdVec4::splat(best_dist_sq)) & ~ch_vec.cmp_eq(k_invalid);
			math::SimdVec4 d_sorted = dist_sq;
			math::SimdUVec4 lane_ids(0u, 1u, 2u, 3u);
			const uint32_t hit_count = math::sort4_true_ascending(hit, d_sorted, lane_ids);

			alignas(16) float sorted_d[4];
			alignas(16) uint32_t sorted_lanes[4];
			d_sorted.store4(sorted_d);
			lane_ids.store4(sorted_lanes);

			for (uint32_t i = hit_count; i > 0u; --i) {
				const uint32_t k = i - 1u;
				if (sp < kMaxTraversalStack) {
					const uint32_t lane = sorted_lanes[k];
					stack[sp++] = StackEntry{node.children[lane], node.counts[lane], sorted_d[k]};
				}
			}
		}

		return best_dist_sq;
	}

	[[nodiscard]] bool empty() const noexcept { return m_nodes.empty(); }
	[[nodiscard]] uint32_t node_count() const noexcept { return static_cast<uint32_t>(m_nodes.size()); }
	[[nodiscard]] uint32_t item_count() const noexcept { return m_item_count; }
	[[nodiscard]] uint32_t max_depth() const noexcept { return m_max_depth; }
	[[nodiscard]] const LocalBounds &root_bounds() const noexcept { return m_root_bounds; }
	[[nodiscard]] std::span<const Bvh4Node> nodes() const noexcept { return m_nodes.span(); }
	[[nodiscard]] std::span<const uint32_t> item_indices() const noexcept { return m_item_indices.span(); }

private:
	core::AlignedBuffer<Bvh4Node, BOIL_CACHE_LINE_SIZE> m_nodes;
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> m_item_indices;
	core::AlignedBuffer<uint32_t, 16> m_parent_node;
	core::AlignedBuffer<uint8_t, 16> m_parent_lane;
	core::AlignedBuffer<uint32_t, 16> m_item_to_node;
	core::AlignedBuffer<uint8_t, 16> m_item_to_lane;
	core::AlignedBuffer<RefitSubtree, 16> m_refit_subtrees;
	core::AlignedBuffer<uint32_t, 16> m_refit_top_nodes;
	core::AlignedBuffer<float, 16> m_refit_sah_scratch;
	LocalBounds m_root_bounds = LocalBounds::empty();
	uint32_t m_item_count = 0u;
	uint32_t m_max_depth = 0u;
	float m_build_sah_cost = 0.0f;
	float m_cur_sah_cost = 0.0f;
};

} // namespace boil::geom

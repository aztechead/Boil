// Boil Physics Engine — Layer 4 Two-Level Interstellar Space Broadphase
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/job_scheduler.hpp"
#include "L2_geometry/bvh4.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/collision_group_filter.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/types.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>

namespace boil::spatial {

namespace bp_detail {

inline constexpr float kBvhLocalMinPad = 0.02f;
inline constexpr float kBvhLocalRelPad = 1.0e-5f;
inline constexpr float kMaxAdaptiveVelPad = 2.0f;
inline constexpr float kDynamicSahBloatThreshold = 2.0f;
inline constexpr float kRotationTriggerBloatRatio = 1.2f;
inline constexpr uint32_t kPendingDynamicMaxCapacity = 256u;
inline constexpr uint32_t kPendingDynamicDrainThreshold = 64u;
inline constexpr uint32_t kDefaultRotationBudget = 64u;
inline constexpr double kMaxLocalQueryRange = 1.0e5;
inline constexpr double kUnboundedHalfExtent = 1.0e15;
inline constexpr uint32_t kParallelGrainSize = 32u;
inline constexpr uint32_t kTlasMaxStack = 128u;

[[nodiscard]] inline CollisionMask layer_bit(CollisionLayer layer) noexcept {
	return (layer < 64u) ? (1ull << layer) : 0ull;
}

[[nodiscard]] inline bool is_valid_finite_bounds(const SpaceBounds &b) noexcept {
	return b.is_valid() && b.center.is_finite() && b.half_extents.is_finite();
}

[[nodiscard]] inline bool is_unbounded_bounds(const SpaceBounds &b) noexcept {
	if (!b.is_valid() || !b.center.is_finite()) return false;
	const math::SimdDVec3 &h = b.half_extents;
	if (std::isnan(h.x()) || std::isnan(h.y()) || std::isnan(h.z())) return false;
	return h.x() >= kUnboundedHalfExtent || h.y() >= kUnboundedHalfExtent || h.z() >= kUnboundedHalfExtent;
}

[[nodiscard]] inline double max_abs3(const math::SimdDVec3 &v) noexcept {
	const math::SimdDVec3 a = v.abs();
	return std::max({a.x(), a.y(), a.z()});
}

[[nodiscard]] inline geom::LocalBounds pad_local_box(math::SimdVec3 lo, math::SimdVec3 hi) noexcept {
	const math::SimdVec3 min_pad = math::SimdVec3::splat(kBvhLocalMinPad);
	const math::SimdVec3 rel_pad = math::SimdVec3::splat(kBvhLocalRelPad);
	return geom::LocalBounds{
		lo - math::SimdVec3::fma(lo.abs(), rel_pad, min_pad),
		hi + math::SimdVec3::fma(hi.abs(), rel_pad, min_pad),
	};
}

[[nodiscard]] inline geom::LocalBounds pad_local_box_adaptive(
	math::SimdVec3 lo, math::SimdVec3 hi, float speed_ms, float dt_s) noexcept {
	const float vel_pad = std::min(kMaxAdaptiveVelPad, 2.0f * std::max(0.0f, speed_ms) * std::max(0.0f, dt_s));
	const math::SimdVec3 min_pad = math::SimdVec3::splat(kBvhLocalMinPad + vel_pad);
	const math::SimdVec3 rel_pad = math::SimdVec3::splat(kBvhLocalRelPad);
	return geom::LocalBounds{
		lo - math::SimdVec3::fma(lo.abs(), rel_pad, min_pad),
		hi + math::SimdVec3::fma(hi.abs(), rel_pad, min_pad),
	};
}

[[nodiscard]] inline geom::LocalBounds to_padded_local_bounds(
	const SpaceBounds &b, const matter::SpacePos &origin_ref) noexcept {
	const math::SimdDVec3 rel = b.center - origin_ref;
	return pad_local_box((rel - b.half_extents).to_vec3f(), (rel + b.half_extents).to_vec3f());
}

[[nodiscard]] inline geom::LocalBounds to_padded_local_bounds_same_cell(const SpaceBounds &b) noexcept {
	const math::SimdDVec3 rel(b.center.lx, b.center.ly, b.center.lz);
	return pad_local_box((rel - b.half_extents).to_vec3f(), (rel + b.half_extents).to_vec3f());
}

[[nodiscard]] inline bool local_box_broke_out(
	const geom::LocalBounds &prev_padded,
	const math::SimdVec3 &raw_lo,
	const math::SimdVec3 &raw_hi) noexcept {
	return raw_lo.x() < prev_padded.min.x() || raw_lo.y() < prev_padded.min.y() || raw_lo.z() < prev_padded.min.z() ||
	       raw_hi.x() > prev_padded.max.x() || raw_hi.y() > prev_padded.max.y() || raw_hi.z() > prev_padded.max.z();
}

[[nodiscard]] inline bool is_overflow_bounds(const SpaceBounds &b, double overflow_lim) noexcept {
	return b.half_extents.x() > overflow_lim || b.half_extents.y() > overflow_lim || b.half_extents.z() > overflow_lim;
}

[[nodiscard]] inline bool same_bounds(const SpaceBounds &a, const SpaceBounds &b) noexcept {
	return a.center == b.center && a.half_extents.x() == b.half_extents.x() &&
	       a.half_extents.y() == b.half_extents.y() && a.half_extents.z() == b.half_extents.z();
}

[[nodiscard]] inline bool overlaps_valid(const SpaceBounds &a, const SpaceBounds &b) noexcept {
	if (!b.is_valid()) return false;
	const math::SimdDVec3 d = (a.center - b.center).abs();
	const math::SimdDVec3 sum = a.half_extents + b.half_extents;
	return d.x() <= sum.x() && d.y() <= sum.y() && d.z() <= sum.z();
}

[[nodiscard]] inline bool bounds_overlap_conservative(const SpaceBounds &a, const SpaceBounds &b) noexcept {
	if (!a.is_valid() || !b.is_valid()) return false;
	const math::SimdDVec3 d = (a.center - b.center).abs();
	const math::SimdDVec3 sum = a.half_extents + b.half_extents;
	const double eps = std::max(1.0e-9, std::max(max_abs3(d), max_abs3(sum)) * 1.0e-12);
	return d.x() <= sum.x() + eps && d.y() <= sum.y() + eps && d.z() <= sum.z() + eps;
}

[[nodiscard]] inline bool layers_allow_pair(
	CollisionLayer la, CollisionMask ma, CollisionLayer lb, CollisionMask mb) noexcept {
	return (ma & layer_bit(lb)) != 0ull && (mb & layer_bit(la)) != 0ull;
}

struct ItemMeta {
	CollisionMask mask = 0ull;
	uint32_t slot = kInvalidIndex;
	CollisionLayer layer = 0u;
	uint8_t is_kinematic = 0u;
	uint8_t pad = 0u;
};
static_assert(sizeof(ItemMeta) == 16u, "ItemMeta must stay compact at 16 bytes for SoA leaf filtering");

struct ItemEntry {
	SpaceBounds bounds = SpaceBounds::empty();
	CollisionMask mask = 0ull;
	uint32_t slot = kInvalidIndex;
	uint32_t handle_index = kInvalidIndex;
	uint32_t handle_generation = 0u;
	uint32_t collision_group = 0u;
	CollisionLayer layer = 0u;
	uint8_t is_kinematic = 0u;
	uint8_t is_unbounded = 0u;
	uint8_t is_pending = 0u;
};

struct Sector {
	int64_t sx = 0, sy = 0, sz = 0;
	matter::SpacePos origin = matter::SpacePos::origin();
	SpaceBounds bounds = SpaceBounds::empty();
	CollisionMask layer_bits_or = 0ull;
	core::AlignedBuffer<ItemEntry, BOIL_SIMD_ALIGN> entries;
	core::AlignedBuffer<ItemMeta, BOIL_SIMD_ALIGN> metas;
	core::AlignedBuffer<geom::LocalBounds, BOIL_SIMD_ALIGN> local_bounds;
	geom::Bvh4Tree bvh;
	uint32_t breakout_count = 0u;
	uint32_t opath = 0u;
	bool needs_rebuild = false, needs_refit = false, layer_dirty = false, bounds_dirty = false;
};

struct TlasNode {
	SpaceBounds bounds = SpaceBounds::empty();
	CollisionMask layer_bits_or = 0ull;
	uint32_t left_or_sector = kInvalidIndex;
	uint32_t right = kInvalidIndex;
	uint8_t is_leaf = 0u;
};

struct MapSlot {
	int64_t sx = 0, sy = 0, sz = 0;
	uint32_t value = kInvalidIndex;
	uint8_t state = 0u; // 0=empty, 1=occupied, 2=tombstone
};

struct SectorMap {
	core::AlignedBuffer<MapSlot, BOIL_SIMD_ALIGN> slots;
	uint32_t count = 0u, tombstones = 0u;

	void clear() noexcept;
	[[nodiscard]] std::size_t probe(int64_t sx, int64_t sy, int64_t sz, bool &out_found) const noexcept;
	[[nodiscard]] uint32_t find(int64_t sx, int64_t sy, int64_t sz) const noexcept;
	void rehash(std::size_t new_cap) noexcept;
	void set(int64_t sx, int64_t sy, int64_t sz, uint32_t value) noexcept;
	void erase(int64_t sx, int64_t sy, int64_t sz) noexcept;
};

} // namespace bp_detail

/// Two-level interstellar-precision broadphase eliminating Jolt's float QuadTree 1e15f ceiling.
///
/// Architecture:
///   - Strict separation between static (`m_static`) and dynamic/kinematic (`m_dynamic`) trees:
///     dynamic motion never dirties or rebuilds the static tree.
///   - Sector-level TLAS keyed by integer 4096 m cell coordinates `(sx, sy, sz)` with exact
///     `SpaceBounds` and combined `CollisionMask` (`layer_bits_or`) for internal-node pruning.
///   - Per-sector local-origin `f32` 4-wide NEON `Bvh4Tree` BLAS with compact 16-byte SoA `ItemMeta`
///     leaf filtering, conservative outward padding, and exact `f64` `SpaceBounds` verification.
///   - Oversized-body overflow list for planets/stations/giant hulls spanning more than one sector.
class BOIL_EXPORT SpaceBroadphase {
public:
	static constexpr double kSectorSize = matter::kSpaceCellSize;
	static constexpr double kOverflowHalfExtent = 1024.0;
	static constexpr uint32_t kParallelActiveThreshold = 256u;

	SpaceBroadphase() noexcept;
	~SpaceBroadphase() noexcept;

	SpaceBroadphase(const SpaceBroadphase &) = delete;
	SpaceBroadphase &operator=(const SpaceBroadphase &) = delete;
	SpaceBroadphase(SpaceBroadphase &&other) noexcept;
	SpaceBroadphase &operator=(SpaceBroadphase &&other) noexcept;

	void clear() noexcept;
	void reserve(std::size_t body_capacity) noexcept;

	/// Inserts or incrementally updates a body slot in the static or dynamic tree layer.
	/// Passing invalid bounds removes the slot unless `is_unbounded` is true (or half-extents >= 1e15).
	/// Unchanged state is a no-op so static trees stay clean.
	/// When `handle_index == kInvalidIndex` on a new slot, it defaults to `slot`; on an existing slot,
	/// defaulted `handle_index` / `collision_group` / `handle_generation` preserve stored metadata.
	void update_body(
		uint32_t slot,
		const SpaceBounds &bounds,
		bool is_static,
		CollisionLayer layer,
		CollisionMask mask,
		bool is_kinematic = false,
		bool is_unbounded = false,
		uint32_t handle_index = kInvalidIndex,
		uint32_t collision_group = 0u,
		uint32_t handle_generation = kInvalidIndex) noexcept;

	/// Removes a body slot if present.
	void remove_body(uint32_t slot) noexcept;

	/// Synchronizes all slots and handle generations from a `BodyStore` and parallel `SpaceBounds` array.
	/// Static bodies whose bounds/layer/mask/motion type did not change leave the static tree untouched.
	void sync_from_body_store(
		const matter::BodyStore &bodies,
		std::span<const SpaceBounds> bounds) noexcept;

	/// Returns a reusable scratch buffer of size `count` for parallel callers caching unbounded flags.
	[[nodiscard]] std::span<uint8_t> acquire_unbounded_scratch(std::size_t count) noexcept;

	/// Batch-updates active body slots from a precomputed bounds array and optional unbounded flags.
	/// Parallel dispatch requires `slots` to contain unique slot indices; callers must pass
	/// `slots_guaranteed_unique = true` to opt in. When false, updates execute serially to
	/// preserve exact last-write semantics even if `slots` contains duplicates.
	void update_active_bounds_batch(
		const matter::BodyStore &bodies,
		std::span<const uint32_t> slots,
		std::span<const SpaceBounds> bounds,
		std::span<const uint8_t> unbounded = {},
		substrate::JobScheduler *scheduler = nullptr,
		substrate::JobTier tier = substrate::JobTier::Performance,
		bool slots_guaranteed_unique = false) noexcept;

	/// Fused single-pass parallel bounds computation + broadphase update for unique active slots.
	/// Eliminates the second barrier and intermediate SpaceBounds/unbounded buffer round-trip.
	using ComputeBoundsFn = SpaceBounds (*)(void *ctx, uint32_t slot, uint8_t &out_unbounded) noexcept;
	void sync_active_bounds_fused(
		const matter::BodyStore &bodies,
		std::span<const uint32_t> unique_slots,
		ComputeBoundsFn compute_fn,
		void *ctx,
		substrate::JobScheduler *scheduler = nullptr,
		substrate::JobTier tier = substrate::JobTier::Performance) noexcept;

	/// Flushes dirty dynamic sectors/TLAS (refit or rebuild) and dirty static sectors/TLAS (if any).
	/// Calling `optimize()` when nothing is dirty performs zero rebuilds.
	void optimize(
		substrate::JobScheduler *scheduler = nullptr,
		substrate::JobTier tier = substrate::JobTier::Performance) noexcept;

	/// Finds all canonical deduplicated overlapping pairs (`slot_a < slot_b`) involving at least one
	/// active body from `bodies.active_slots()`, respecting mutual layer/mask filtering and exact
	/// `SpaceBounds::overlaps` verification. Output is canonically sorted for determinism.
	void find_overlapping_pairs(
		const matter::BodyStore &bodies,
		core::AlignedBuffer<BroadPhasePair> &out_pairs,
		substrate::JobScheduler *scheduler = nullptr,
		substrate::JobTier tier = substrate::JobTier::Performance) noexcept;

	void query_aabb(
		const SpaceBounds &box,
		const QueryFilter &filter,
		void (*on_slot)(void *, uint32_t),
		void *user) const noexcept;

	template <typename Fn>
	void query_aabb(const SpaceBounds &box, const QueryFilter &filter, Fn &&fn) const noexcept {
		using FnRef = std::remove_reference_t<Fn>;
		auto thunk = [](void *ctx, uint32_t slot) {
			(*static_cast<FnRef *>(ctx))(slot);
		};
		query_aabb(box, filter, thunk, static_cast<void *>(std::addressof(fn)));
	}

	void query_ray(
		const SpaceRay &ray,
		const QueryFilter &filter,
		void (*on_slot)(void *, uint32_t),
		void *user) const noexcept;

	template <typename Fn>
	void query_ray(const SpaceRay &ray, const QueryFilter &filter, Fn &&fn) const noexcept {
		using FnRef = std::remove_reference_t<Fn>;
		auto thunk = [](void *ctx, uint32_t slot) {
			(*static_cast<FnRef *>(ctx))(slot);
		};
		query_ray(ray, filter, thunk, static_cast<void *>(std::addressof(fn)));
	}

	void query_sphere(
		const matter::SpacePos &center,
		double radius,
		const QueryFilter &filter,
		void (*on_slot)(void *, uint32_t),
		void *user) const noexcept;

	template <typename Fn>
	void query_sphere(
		const matter::SpacePos &center,
		double radius,
		const QueryFilter &filter,
		Fn &&fn) const noexcept {
		using FnRef = std::remove_reference_t<Fn>;
		auto thunk = [](void *ctx, uint32_t slot) {
			(*static_cast<FnRef *>(ctx))(slot);
		};
		query_sphere(center, radius, filter, thunk, static_cast<void *>(std::addressof(fn)));
	}

	/// Swept-AABB broadphase query visiting static sectors first so hits tighten `io_max_t` early.
	void query_swept_aabb(
		const SpaceBounds &start_bounds,
		math::SimdDVec3 disp,
		const QueryFilter &filter,
		double &io_max_t,
		void (*on_slot)(void *, uint32_t, double &),
		void *user) const noexcept;

	template <typename Fn>
	void query_swept_aabb(
		const SpaceBounds &start_bounds,
		math::SimdDVec3 disp,
		const QueryFilter &filter,
		double &io_max_t,
		Fn &&fn) const noexcept {
		using FnRef = std::remove_reference_t<Fn>;
		auto thunk = [](void *ctx, uint32_t slot, double &max_t) {
			(*static_cast<FnRef *>(ctx))(slot, max_t);
		};
		query_swept_aabb(start_bounds, disp, filter, io_max_t, thunk, static_cast<void *>(std::addressof(fn)));
	}

	// Diagnostics & step pacing hints
	void set_collision_group_filter(const matter::CollisionGroupFilter *filter) noexcept {
		m_group_filter = filter;
	}
	void set_step_hints(float dt_s, uint32_t rotation_budget) noexcept {
		m_step_dt_s = (std::isfinite(dt_s) && dt_s > 0.0f) ? dt_s : (1.0f / 120.0f);
		m_rotation_budget = rotation_budget;
	}
	[[nodiscard]] uint64_t static_rebuild_count() const noexcept { return m_static_rebuild_count; }
	[[nodiscard]] uint64_t dynamic_rebuild_count() const noexcept { return m_dynamic_rebuild_count; }
	[[nodiscard]] uint32_t pending_dynamic_count() const noexcept;
	[[nodiscard]] uint32_t dynamic_sector_count() const noexcept;
	[[nodiscard]] uint32_t static_sector_count() const noexcept;
	[[nodiscard]] uint32_t overflow_body_count() const noexcept;
	[[nodiscard]] uint32_t body_count() const noexcept { return m_body_count; }
	[[nodiscard]] uint32_t dynamic_body_count() const noexcept { return m_dynamic_body_count; }

	/// Returns cached start-of-step bounds for a finite, in-use body slot, or nullptr otherwise.
	[[nodiscard]] const SpaceBounds *cached_body_bounds(uint32_t slot) const noexcept {
		if (slot >= m_records.size()) return nullptr;
		const BodyRecord &rec = m_records[slot];
		return (rec.in_use != 0u && rec.is_unbounded == 0u) ? &rec.bounds : nullptr;
	}

private:
	struct SectorKey {
		int64_t sx = 0;
		int64_t sy = 0;
		int64_t sz = 0;

		[[nodiscard]] constexpr bool operator==(const SectorKey &) const noexcept = default;
	};

	struct BodyRecord {
		SpaceBounds bounds = SpaceBounds::empty();
		SectorKey sector_key{};
		CollisionMask mask = 0ull;
		uint32_t local_index = kInvalidIndex;
		uint32_t handle_index = kInvalidIndex;
		uint32_t handle_generation = 0u;
		uint32_t collision_group = 0u;
		CollisionLayer layer = 0u;
		uint8_t in_use = 0u;
		uint8_t is_static = 0u;
		uint8_t is_kinematic = 0u;
		uint8_t in_overflow = 0u;
		uint8_t is_unbounded = 0u;
		uint8_t is_pending = 0u;
	};

	struct TreeLayer {
		bool is_static = false;
		core::AlignedBuffer<bp_detail::Sector, BOIL_SIMD_ALIGN> sectors;
		bp_detail::SectorMap sector_map;
		core::AlignedBuffer<bp_detail::TlasNode, BOIL_SIMD_ALIGN> tlas_nodes;
		core::AlignedBuffer<bp_detail::ItemEntry, BOIL_SIMD_ALIGN> overflow;
		geom::Bvh4BuildScratch build_scratch;
		SpaceBounds overflow_bounds = SpaceBounds::empty();
		CollisionMask overflow_layer_bits_or = 0ull;
		uint32_t pending_count = 0u;
		bool pending_added_this_flush = false;
		bool overflow_has_unbounded = false;
		bool tlas_needs_rebuild = false, tlas_needs_refit = false, overflow_dirty = false;
		bool last_high_breakout = false;

		explicit TreeLayer(bool static_layer) noexcept : is_static(static_layer) {}

		void clear() noexcept;
		void refit_tlas_nodes() noexcept;
		void build_tlas() noexcept;
		bool try_buffer_pending_dynamic(
			const bp_detail::ItemEntry &entry,
			const SectorKey &key,
			uint32_t &out_local_index) noexcept;
		void update_pending_dynamic(
			uint32_t local_index,
			const bp_detail::ItemEntry &entry) noexcept;
		void remove_pending_dynamic(
			uint32_t local_index,
			std::span<BodyRecord> records) noexcept;
		void drain_pending_dynamic(
			std::span<BodyRecord> records,
			bool force_all,
			bool high_breakout) noexcept;
		bool flush(
			substrate::JobScheduler *scheduler = nullptr,
			substrate::JobTier tier = substrate::JobTier::Performance,
			std::span<BodyRecord> records = {},
			uint32_t rotation_budget = bp_detail::kDefaultRotationBudget,
			uint64_t *out_rebuild_count = nullptr) noexcept;
		uint32_t get_or_create_sector(int64_t sx, int64_t sy, int64_t sz) noexcept;
		void erase_sector_if_empty(uint32_t sec_idx) noexcept;

		void query_aabb_cb(const SpaceBounds &box, const QueryFilter &f, void (*on_slot)(void *, uint32_t), void *user) const noexcept;
		void query_sphere_cb(const matter::SpacePos &c, double r, const QueryFilter &f, void (*on_slot)(void *, uint32_t), void *user) const noexcept;
		void query_ray_cb(const SpaceRay &orig_ray, const SpaceRay &unit_ray, const QueryFilter &f, void (*on_slot)(void *, uint32_t), void *user) const noexcept;
		void query_swept_aabb_cb(const SpaceBounds &start, const math::SimdDVec3 &disp, const QueryFilter &f, double &io_max_t, void (*on_slot)(void *, uint32_t, double &), void *user) const noexcept;
	};

	void update_body_impl(
		uint32_t slot,
		const SpaceBounds &bounds,
		bool is_static,
		CollisionLayer layer,
		CollisionMask mask,
		bool is_kinematic,
		uint32_t handle_index,
		uint32_t handle_generation,
		uint32_t collision_group,
		bool is_unbounded,
		float speed_ms = 0.0f) noexcept;

	void collect_pairs_for_slot(
		uint32_t slot_a,
		const matter::BodyStore &bodies,
		core::AlignedBuffer<BroadPhasePair> &out_pairs) const noexcept;

	[[nodiscard]] bool find_pairs_single_sector_grid(
		const matter::BodyStore &bodies,
		core::AlignedBuffer<BroadPhasePair> &out_pairs,
		substrate::JobScheduler *scheduler,
		substrate::JobTier tier) noexcept;

	void flush_dirty(
		substrate::JobScheduler *scheduler = nullptr,
		substrate::JobTier tier = substrate::JobTier::Performance) noexcept;

	TreeLayer *m_static = nullptr;
	TreeLayer *m_dynamic = nullptr;
	const matter::CollisionGroupFilter *m_group_filter = nullptr;
	core::AlignedBuffer<BodyRecord, BOIL_SIMD_ALIGN> m_records;
	core::AlignedBuffer<core::AlignedBuffer<BroadPhasePair>, BOIL_SIMD_ALIGN> m_pair_chunks;
	core::AlignedBuffer<uint8_t, BOIL_SIMD_ALIGN> m_unbounded_scratch;
	core::AlignedBuffer<uint8_t, BOIL_SIMD_ALIGN> m_slow_flags_scratch;
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> m_count_scratch;
	core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> m_radix_scratch_a;
	core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> m_radix_scratch_b;
	struct GridScratch;
	static void delete_grid_scratch(GridScratch *ptr) noexcept;
	GridScratch *m_grid_scratch = nullptr;
	uint64_t m_static_rebuild_count = 0u;
	uint64_t m_dynamic_rebuild_count = 0u;
	float m_step_dt_s = 1.0f / 120.0f;
	uint32_t m_rotation_budget = bp_detail::kDefaultRotationBudget;
	uint32_t m_body_count = 0u;
	uint32_t m_dynamic_body_count = 0u;
};

} // namespace boil::spatial

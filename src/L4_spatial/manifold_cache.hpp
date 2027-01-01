// Boil Physics Engine — Layer 4 Double-Buffered Flat-Arena SwissTable Manifold Cache
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L4_spatial/manifold_cache_swiss.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <os/lock.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::spatial {

/// Manifold contact lifecycle status reported during narrowphase warm-start lookup.
enum class ContactState : uint8_t {
	Added = 0u,
	Persisted = 1u,
};

/// Canonical key identifying a persistent contact manifold between two (slot, sub-shape) pairs.
struct ManifoldKey {
	uint32_t slot_a = kInvalidIndex;
	uint32_t slot_b = kInvalidIndex;
	SubShapeId sub_a = SubShapeId::empty();
	SubShapeId sub_b = SubShapeId::empty();

	[[nodiscard]] constexpr bool operator==(const ManifoldKey &) const noexcept = default;

	[[nodiscard]] static constexpr bool needs_swap(
		uint32_t a, uint32_t b, SubShapeId sa, SubShapeId sb) noexcept {
		return a > b || (a == b && sa.bits > sb.bits);
	}

	[[nodiscard]] static constexpr ManifoldKey make_canonical(
		uint32_t a, uint32_t b, SubShapeId sa, SubShapeId sb) noexcept {
		if (needs_swap(a, b, sa, sb)) {
			return ManifoldKey{b, a, sb, sa};
		}
		return ManifoldKey{a, b, sa, sb};
	}

	[[nodiscard]] static constexpr uint64_t splitmix64(uint64_t x) noexcept {
		x += 0x9E37'79B9'7F4A'7C15ull;
		x = (x ^ (x >> 30u)) * 0xBF58'476D'1CE4'E5B9ull;
		x = (x ^ (x >> 27u)) * 0x94D0'49BB'1331'11EBull;
		return x ^ (x >> 31u);
	}

	[[nodiscard]] static constexpr uint64_t hash(const ManifoldKey &key) noexcept {
		const uint64_t slots =
			(static_cast<uint64_t>(key.slot_a) << 32u) | static_cast<uint64_t>(key.slot_b);
		uint64_t h = splitmix64(slots);
		h ^= splitmix64(key.sub_a.bits ^ 0xD1B5'4A32'D192'ED03ull);
		h ^= splitmix64(key.sub_b.bits ^ 0x94D0'49BB'1331'11EBull);
		return splitmix64(h);
	}
};

/// Cached impulse, anchor, and tangent-basis state for up to 4 points in canonical (A <= B) order.
/// Exactly 256 B (2 x 128 B Apple Silicon cache lines) so parallel direct-slot writes never false-share.
struct alignas(BOIL_SIMD_ALIGN) CachedManifold {
	math::SimdVec3 local_a[ContactManifold::kMaxPoints] = {};
	math::SimdVec3 local_b[ContactManifold::kMaxPoints] = {};
	math::SimdVec3 normal = math::SimdVec3::zero();
	// World-space accumulated tangent friction impulse in canonical (A <= B) order.
	math::SimdVec3 total_tangent_impulse = math::SimdVec3::zero();
	// Persisted canonical tangent1 basis vector (eliminates redundant ONB rebuilds on resting contacts).
	math::SimdVec3 tangent1 = math::SimdVec3::zero();
	float normal_impulse[ContactManifold::kMaxPoints] = {};
	float tangent1_impulse[ContactManifold::kMaxPoints] = {};
	float tangent2_impulse[ContactManifold::kMaxPoints] = {};
	uint32_t feature_ids[ContactManifold::kMaxPoints] = {};
	uint32_t point_count = 0u;
	uint8_t persisted = 0u;
	uint8_t has_tangent1 = 0u;
	uint16_t pad_flags = 0u;
	uint32_t write_gen = 0u;
	uint32_t pad_tail = 0u;
};

static_assert(sizeof(CachedManifold) == 256u);

/// Canonical read-buffer entry snapshot for deterministic binary checkpoints.
struct SerializedManifoldEntry {
	ManifoldKey key{};
	CachedManifold value{};
};

/// Double-buffered flat-arena ARM64 NEON SwissTable persistent contact manifold cache.
///
/// Concurrency protocol per simulation step:
///  1. Narrowphase: many threads may call `warm_start_manifold()` / `find_read()` concurrently
///     against immutable `m_read` with zero locks and zero atomic writes. Matched slots are
///     recorded in `io_manifold.cache_slot`.
///  2. Post-solver: many threads may call `store_impulses()` / `store_impulses_fast()` concurrently
///     against `m_write`. Persistent manifolds write lock-free directly into 256 B cache-line-isolated
///     `m_write.values[cache_slot]` with zero hashing and zero atomics. Callers must ensure each
///     emitted `(slot_a, slot_b, sub_a, sub_b)` key is unique per step (no duplicate-key concurrent
///     writebacks to the same `cache_slot`). Genuinely new entries append into 64 cache-line-aligned
///     staging shards merged canonically during `finalize_and_swap()`.
///     Concurrent `warm_start_manifold()` and `store_impulses()` calls are also race-free.
///  3. Frame finalize / structural maintenance: `finalize_and_swap()`, `invalidate_slot()`,
///     `remap_slot()`, `reserve()`, `clear()`, and `release()` require exclusive access.
class ManifoldCache {
public:
	static constexpr uint32_t kNumShards = 64u;
	static constexpr uint32_t kShardMask = kNumShards - 1u;
	static constexpr uint32_t kShardShift = 58u;
	static constexpr uint32_t kMinShardCapacity = 16u;

	explicit ManifoldCache(uint32_t initial_capacity = 0u) noexcept;
	~ManifoldCache() noexcept;

	ManifoldCache(const ManifoldCache &) = delete;
	ManifoldCache &operator=(const ManifoldCache &) = delete;
	ManifoldCache(ManifoldCache &&) = delete;
	ManifoldCache &operator=(ManifoldCache &&) = delete;

	/// Pre-allocates both read and write flat arenas to hold `total_capacity` manifolds without rehashing.
	[[nodiscard]] ErrorCode reserve(uint32_t total_capacity) noexcept;

	/// Empties both buffers while retaining allocated storage (zero heap churn on subsequent frames).
	void clear() noexcept;

	/// Empties both buffers and releases all backing heap storage.
	void release() noexcept;

	/// Lock-free NEON SwissTable warm-start lookup against immutable `m_read`.
	/// Matches contact points 1-to-1 by non-zero `feature_id` first, then closest local points within
	/// `match_dist_sq`. Records the matched `m_read` slot in `io_manifold.cache_slot` for lock-free
	/// direct-slot writeback. Unmatched points—and all points on `ContactState::Added`—receive zero impulses.
	ContactState warm_start_manifold(
		ContactManifold &io_manifold,
		float match_dist_sq = 1.0e-4f) const noexcept;

	/// Stores solved impulses into the active write buffer `m_write` (lock-free for persistent slots).
	/// Passing `point_count == 0` erases any entry stored earlier this frame for the same key.
	ErrorCode store_impulses(const ContactManifold &manifold) noexcept;

	/// Fast write-path variant skipping `CachedManifold::persisted` tracking.
	/// Persistent manifolds with a valid `cache_slot` bypass hashing, probing, and locking completely.
	bool store_impulses_fast(const ContactManifold &manifold) noexcept;

	/// Fast write-path overload applying `origin_shift` to `local_a`/`local_b` on store so callers
	/// avoid copying a full `ContactManifold` solely to re-anchor it to `body_a`'s origin.
	bool store_impulses_fast(
		const ContactManifold &manifold,
		const math::SimdVec3 &origin_shift) noexcept;

	/// Emits all keys present in `m_read` that were not written to `m_write` (when `out_removed != nullptr`)
	/// in deterministic canonical order, merges staged new entries deterministically, swaps buffers,
	/// and keeps `m_write`'s index layout mirrored to `m_read` for next frame's lock-free writeback.
	void finalize_and_swap(core::AlignedBuffer<ManifoldKey> *out_removed = nullptr) noexcept;

	/// Removes all manifolds referencing `body_slot` from both read and write buffers.
	/// Call before `remap_slot(last_slot, body_slot)` when performing swap-remove in BodyStore.
	void invalidate_slot(uint32_t body_slot) noexcept;

	/// Removes only manifolds referencing `body_slot` whose contact points touch `region`,
	/// preserving warm-start manifolds for distant resting craft. Scans each table ONCE.
	/// When `body_positions` is non-empty, `local_a`/`local_b` are translated from `body_positions[key.slot_a]`.
	uint32_t invalidate_slot_in_bounds(
		uint32_t body_slot,
		const SpaceBounds &region,
		std::span<const matter::SpacePos> body_positions = {}) noexcept;

	/// Rewrites all manifolds referencing `old_slot` to `new_slot` in both read and write buffers,
	/// re-canonicalizing key order (swapping local anchors, negating normal/tangent1/tangent2_impulse).
	ErrorCode remap_slot(uint32_t old_slot, uint32_t new_slot) noexcept;

	/// Lock-free lookup of a manifold in immutable `m_read` (canonicalizes `key` internally).
	[[nodiscard]] const CachedManifold *find_read(const ManifoldKey &key) const noexcept;

	/// Lookup of a manifold in `m_write` (requires exclusive access relative to `store_impulses`).
	[[nodiscard]] const CachedManifold *find_write(const ManifoldKey &key) const noexcept;

	/// Exports all occupied entries in `m_read`, sorted canonically for deterministic checkpoints.
	void export_read_entries(core::AlignedBuffer<SerializedManifoldEntry> &out) const noexcept;

	/// Pre-sizes `m_read` (and mirrors `m_write`) for exact occupancy of `entries`.
	[[nodiscard]] ErrorCode reserve_for_entries(std::span<const SerializedManifoldEntry> entries) noexcept;

	/// Validates canonical keys, clears both buffers, and inserts `entries` into `m_read`.
	ErrorCode import_read_entries(std::span<const SerializedManifoldEntry> entries) noexcept;

	[[nodiscard]] uint32_t read_count() const noexcept;
	[[nodiscard]] uint32_t write_count() const noexcept;
	[[nodiscard]] uint32_t read_buffer_index() const noexcept { return m_read_idx; }
	[[nodiscard]] uint32_t write_buffer_index() const noexcept { return m_write_idx; }
	[[nodiscard]] uint32_t arena_capacity(uint32_t buffer_idx) const noexcept;
	[[nodiscard]] uint32_t shard_capacity(uint32_t buffer_idx, uint32_t shard_idx) const noexcept;
	[[nodiscard]] uint32_t shard_read_count(uint32_t shard_idx) const noexcept;
	[[nodiscard]] uint32_t shard_write_count(uint32_t shard_idx) const noexcept;

	[[nodiscard]] static constexpr uint32_t shard_index(uint64_t hash) noexcept {
		return static_cast<uint32_t>((hash >> kShardShift) & kShardMask);
	}

private:
	struct PendingOp {
		ManifoldKey key{};
		uint64_t hash = 0u;
		uint32_t seq = 0u;
		uint8_t is_erase = 0u;
		CachedManifold value{};
	};

	struct alignas(BOIL_CACHE_LINE_SIZE) PendingShard {
		os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
		uint32_t next_seq = 0u;
		core::AlignedBuffer<PendingOp, BOIL_SIMD_ALIGN> ops;
	};

	static_assert(alignof(PendingShard) == BOIL_CACHE_LINE_SIZE);

	[[nodiscard]] ErrorCode store_impl(
		const ContactManifold &manifold,
		const math::SimdVec3 &origin_shift,
		bool compute_persisted) noexcept;
	[[nodiscard]] ErrorCode append_pending(
		uint32_t shard_idx,
		const ManifoldKey &key,
		uint64_t hash,
		bool is_erase,
		const CachedManifold &value) noexcept;
	void collect_and_dedup_pending(core::AlignedBuffer<PendingOp, BOIL_SIMD_ALIGN> &out) noexcept;
	void clear_pending() noexcept;
	void advance_write_gen() noexcept;
	[[nodiscard]] ErrorCode apply_pending_to_write(
		std::span<const PendingOp> ops,
		bool allow_compact_into_read,
		bool &out_compacted_into_read) noexcept;
	void flush_pending_to_write() noexcept;
	void sync_write_mirror() noexcept;
	[[nodiscard]] int64_t pending_delta_for_shard(uint32_t shard_idx) const noexcept;

	swiss::SwissFlatArena m_buffers[2];
	PendingShard m_pending[kNumShards];
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> m_added_slots;
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> m_removed_slots;
	core::AlignedBuffer<PendingOp, BOIL_SIMD_ALIGN> m_sort_pending;
	uint32_t m_read_idx = 0u;
	uint32_t m_write_idx = 1u;
	uint32_t m_write_gen = 1u;
	bool m_layout_synced = true;
	bool m_need_full_mirror = false;
};

} // namespace boil::spatial

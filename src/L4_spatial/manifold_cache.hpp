// Boil Physics Engine — Layer 4 Double-Buffered Sharded Persistent Contact Manifold Cache
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <atomic>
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

/// Cached impulse and anchor state for up to 4 contact points, stored in canonical (A <= B) order.
struct alignas(BOIL_SIMD_ALIGN) CachedManifold {
	math::SimdVec3 local_a[ContactManifold::kMaxPoints] = {};
	math::SimdVec3 local_b[ContactManifold::kMaxPoints] = {};
	math::SimdVec3 normal = math::SimdVec3::zero();
	// World-space accumulated tangent friction impulse in canonical (A <= B) order.
	math::SimdVec3 total_tangent_impulse = math::SimdVec3::zero();
	float normal_impulse[ContactManifold::kMaxPoints] = {};
	float tangent1_impulse[ContactManifold::kMaxPoints] = {};
	float tangent2_impulse[ContactManifold::kMaxPoints] = {};
	uint32_t feature_ids[ContactManifold::kMaxPoints] = {};
	uint32_t point_count = 0u;
	uint8_t persisted = 0u;
};

/// Canonical read-buffer entry snapshot for deterministic binary checkpoints.
struct SerializedManifoldEntry {
	ManifoldKey key{};
	CachedManifold value{};
};

/// Double-buffered, 64-shard persistent contact manifold cache optimized for Apple Silicon.
///
/// Concurrency protocol per simulation step:
///  1. Narrowphase: many threads may call `warm_start_manifold()` / `find_read()` concurrently
///     against immutable `m_read` with zero locks and zero atomic writes.
///  2. Post-solver: many threads may call `store_impulses()` concurrently against `m_write`
///     (synchronized per 128B cache-line-aligned shard via lightweight `std::atomic_flag` spinlock).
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
	~ManifoldCache() noexcept = default;

	ManifoldCache(const ManifoldCache &) = delete;
	ManifoldCache &operator=(const ManifoldCache &) = delete;
	ManifoldCache(ManifoldCache &&) = delete;
	ManifoldCache &operator=(ManifoldCache &&) = delete;

	/// Pre-allocates both read and write buffers to hold `total_capacity` manifolds without rehashing.
	[[nodiscard]] ErrorCode reserve(uint32_t total_capacity) noexcept;

	/// Empties both buffers while retaining allocated storage (zero heap churn on subsequent frames).
	void clear() noexcept;

	/// Empties both buffers and releases all backing heap storage.
	void release() noexcept;

	/// Lock-free warm-start lookup against immutable `m_read`.
	/// Matches contact points 1-to-1 by non-zero `feature_id` first, then closest local points within
	/// `match_dist_sq`. Unmatched points—and all points on `ContactState::Added`—receive zero impulses.
	ContactState warm_start_manifold(
		ContactManifold &io_manifold,
		float match_dist_sq = 1.0e-4f) const noexcept;

	/// Stores solved impulses into the active write buffer `m_write` (thread-safe across shards).
	/// Passing `point_count == 0` erases any entry stored earlier this frame for the same key.
	ErrorCode store_impulses(const ContactManifold &manifold) noexcept;

	/// Fast write-path variant skipping the read-buffer lookup used solely for `CachedManifold::persisted`,
	/// cutting per-manifold cache hashing in half. Returns true on success.
	bool store_impulses_fast(const ContactManifold &manifold) noexcept;

	/// Emits all keys present in `m_read` that were not written to `m_write` (when `out_removed != nullptr`),
	/// clears `m_read` shards without freeing capacity, and swaps read/write buffer indices.
	/// `*out_removed` is cleared at entry to reuse caller capacity with zero steady-state allocations.
	void finalize_and_swap(core::AlignedBuffer<ManifoldKey> *out_removed = nullptr) noexcept;

	/// Removes all manifolds referencing `body_slot` from both read and write buffers.
	/// Call before `remap_slot(last_slot, body_slot)` when performing swap-remove in BodyStore.
	void invalidate_slot(uint32_t body_slot) noexcept;

	/// Rewrites all manifolds referencing `old_slot` to `new_slot` in both read and write buffers,
	/// re-canonicalizing key order (swapping local anchors and negating normal when needed) and
	/// migrating entries to their new hash shards.
	ErrorCode remap_slot(uint32_t old_slot, uint32_t new_slot) noexcept;

	/// Lock-free lookup of a manifold in immutable `m_read` (canonicalizes `key` internally).
	[[nodiscard]] const CachedManifold *find_read(const ManifoldKey &key) const noexcept;

	/// Lookup of a manifold in `m_write` (requires exclusive access relative to `store_impulses`).
	[[nodiscard]] const CachedManifold *find_write(const ManifoldKey &key) const noexcept;

	/// Exports all occupied entries in `m_read`, sorted canonically for deterministic checkpoints.
	void export_read_entries(core::AlignedBuffer<SerializedManifoldEntry> &out) const noexcept;

	/// Pre-sizes every shard in `m_read` for exact per-shard occupancy of `entries` (atomic before import).
	[[nodiscard]] ErrorCode reserve_for_entries(std::span<const SerializedManifoldEntry> entries) noexcept;

	/// Validates canonical keys, clears both buffers, and inserts `entries` into `m_read`.
	ErrorCode import_read_entries(std::span<const SerializedManifoldEntry> entries) noexcept;

	[[nodiscard]] uint32_t read_count() const noexcept;
	[[nodiscard]] uint32_t write_count() const noexcept;
	[[nodiscard]] uint32_t read_buffer_index() const noexcept { return m_read_idx; }
	[[nodiscard]] uint32_t write_buffer_index() const noexcept { return m_write_idx; }
	[[nodiscard]] uint32_t shard_capacity(uint32_t buffer_idx, uint32_t shard_idx) const noexcept;
	[[nodiscard]] uint32_t shard_read_count(uint32_t shard_idx) const noexcept;
	[[nodiscard]] uint32_t shard_write_count(uint32_t shard_idx) const noexcept;

	[[nodiscard]] static constexpr uint32_t shard_index(uint64_t hash) noexcept {
		return static_cast<uint32_t>((hash >> kShardShift) & kShardMask);
	}

private:
	enum class SlotState : uint8_t {
		Empty = 0u,
		Occupied = 1u,
		Tombstone = 2u,
	};

	struct alignas(BOIL_CACHE_LINE_SIZE) Shard {
		std::atomic_flag lock{};
		uint32_t count = 0u;
		uint32_t tombstones = 0u;
		uint32_t capacity = 0u;
		uint32_t mask = 0u;
		core::AlignedBuffer<SlotState, BOIL_SIMD_ALIGN> states;
		core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> hashes;
		core::AlignedBuffer<ManifoldKey, BOIL_SIMD_ALIGN> keys;
		core::AlignedBuffer<CachedManifold, BOIL_SIMD_ALIGN> values;
	};

	static_assert(alignof(Shard) == BOIL_CACHE_LINE_SIZE);
	static_assert(sizeof(Shard) == BOIL_CACHE_LINE_SIZE);

	struct Buffer {
		Shard shards[kNumShards];
	};

	[[nodiscard]] static uint32_t find_slot_const(
		const Shard &shard, const ManifoldKey &key, uint64_t hash) noexcept;
	[[nodiscard]] static ErrorCode rehash_shard(Shard &shard, uint32_t new_capacity) noexcept;
	[[nodiscard]] static ErrorCode upsert_locked(
		Shard &shard, const ManifoldKey &key, uint64_t hash, const CachedManifold &value) noexcept;
	static void erase_locked(Shard &shard, const ManifoldKey &key, uint64_t hash) noexcept;
	static void clear_shard_fast(Shard &shard) noexcept;
	static void release_shard(Shard &shard) noexcept;
	[[nodiscard]] static ErrorCode remap_buffer(
		Buffer &buf, uint32_t old_slot, uint32_t new_slot) noexcept;

	Buffer m_buffers[2];
	uint32_t m_read_idx = 0u;
	uint32_t m_write_idx = 1u;
};

} // namespace boil::spatial

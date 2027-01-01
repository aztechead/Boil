// Boil Physics Engine — Layer 4 Double-Buffered Sharded Persistent Contact Manifold Cache
// SPDX-License-Identifier: MIT

#include "L4_spatial/manifold_cache.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>

namespace boil::spatial {

namespace {

constexpr uint32_t kMaxShardCapacity = 1u << 24u;

BOIL_FORCE_INLINE void cpu_yield() noexcept {
	asm volatile("yield" ::: "memory");
}

struct SpinLockGuard {
	std::atomic_flag &flag;

	explicit SpinLockGuard(std::atomic_flag &f) noexcept : flag(f) {
		while (flag.test_and_set(std::memory_order_acquire)) {
			cpu_yield();
		}
	}

	~SpinLockGuard() noexcept {
		flag.clear(std::memory_order_release);
	}

	SpinLockGuard(const SpinLockGuard &) = delete;
	SpinLockGuard &operator=(const SpinLockGuard &) = delete;
};

[[nodiscard]] uint32_t compute_target_shard_capacity(uint32_t total_capacity) noexcept {
	const uint64_t mean =
		(static_cast<uint64_t>(total_capacity) + ManifoldCache::kNumShards - 1u) /
		ManifoldCache::kNumShards;
	// Include headroom for Poisson variance across 64 shards plus <= 50% max load factor.
	const uint64_t needed_entries = mean + (mean / 4u) + 16u;
	const uint64_t needed_slots = needed_entries * 2ull;
	if (needed_slots <= ManifoldCache::kMinShardCapacity) {
		return ManifoldCache::kMinShardCapacity;
	}
	if (needed_slots >= kMaxShardCapacity) {
		return kMaxShardCapacity;
	}
	return static_cast<uint32_t>(std::bit_ceil(needed_slots));
}

BOIL_FORCE_INLINE void zero_point_impulses(ContactPoint &pt) noexcept {
	pt.normal_impulse = 0.0f;
	pt.tangent1_impulse = 0.0f;
	pt.tangent2_impulse = 0.0f;
}

BOIL_FORCE_INLINE void zero_manifold_impulses(ContactManifold &manifold, uint32_t count) noexcept {
	for (uint32_t i = 0u; i < count; ++i) {
		zero_point_impulses(manifold.points[i]);
	}
}

// Matches rigid/contact_solver.cpp build_tangent_basis exactly.
BOIL_FORCE_INLINE void build_tangent_basis(
	const math::SimdVec3 &n, math::SimdVec3 &out_t1, math::SimdVec3 &out_t2) noexcept {
	out_t1 = n.perpendicular();
	out_t2 = math::SimdVec3::cross(n, out_t1).normalized_or(math::SimdVec3::unit_z());
}

[[nodiscard]] BOIL_FORCE_INLINE CachedManifold build_cached_manifold(
	const ContactManifold &manifold, uint32_t count, bool swapped, uint8_t persisted) noexcept {
	CachedManifold entry{};
	entry.point_count = count;
	entry.normal = swapped ? -manifold.normal : manifold.normal;
	entry.persisted = persisted;

	const math::SimdVec3 n_m = manifold.normal.normalized_or(math::SimdVec3::unit_y());
	math::SimdVec3 t1_m = math::SimdVec3::unit_x();
	math::SimdVec3 t2_m = math::SimdVec3::unit_z();
	build_tangent_basis(n_m, t1_m, t2_m);

	float sum_t1 = 0.0f;
	float sum_t2 = 0.0f;
	for (uint32_t i = 0u; i < count; ++i) {
		const ContactPoint &pt = manifold.points[i];
		entry.local_a[i] = swapped ? pt.local_b : pt.local_a;
		entry.local_b[i] = swapped ? pt.local_a : pt.local_b;
		entry.normal_impulse[i] = pt.normal_impulse;
		// For -n, (-n).perpendicular() == -t1 and cross(-n, -t1) == +t2, so canonicalizing
		// the per-point tangent components negates only tangent2_impulse.
		entry.tangent1_impulse[i] = pt.tangent1_impulse;
		entry.tangent2_impulse[i] = swapped ? -pt.tangent2_impulse : pt.tangent2_impulse;
		entry.feature_ids[i] = pt.feature_id;
		sum_t1 += pt.tangent1_impulse;
		sum_t2 += pt.tangent2_impulse;
	}
	const math::SimdVec3 manifold_tangent = t1_m * sum_t1 + t2_m * sum_t2;
	entry.total_tangent_impulse = swapped ? -manifold_tangent : manifold_tangent;
	return entry;
}

} // namespace

ManifoldCache::ManifoldCache(uint32_t initial_capacity) noexcept {
	if (initial_capacity > 0u) {
		(void)reserve(initial_capacity);
	}
}

ErrorCode ManifoldCache::reserve(uint32_t total_capacity) noexcept {
	if (total_capacity == 0u) {
		return ErrorCode::Ok;
	}
	const uint32_t target_cap = compute_target_shard_capacity(total_capacity);
	for (uint32_t b = 0u; b < 2u; ++b) {
		for (uint32_t s = 0u; s < kNumShards; ++s) {
			Shard &shard = m_buffers[b].shards[s];
			if (shard.capacity < target_cap) {
				const ErrorCode err = rehash_shard(shard, target_cap);
				if (err != ErrorCode::Ok) {
					return err;
				}
			}
		}
	}
	return ErrorCode::Ok;
}

void ManifoldCache::clear() noexcept {
	for (uint32_t b = 0u; b < 2u; ++b) {
		for (uint32_t s = 0u; s < kNumShards; ++s) {
			clear_shard_fast(m_buffers[b].shards[s]);
		}
	}
}

void ManifoldCache::release() noexcept {
	for (uint32_t b = 0u; b < 2u; ++b) {
		for (uint32_t s = 0u; s < kNumShards; ++s) {
			release_shard(m_buffers[b].shards[s]);
		}
	}
}

uint32_t ManifoldCache::find_slot_const(
	const Shard &shard, const ManifoldKey &key, uint64_t hash) noexcept {
	if (shard.capacity == 0u || shard.count == 0u) {
		return kInvalidIndex;
	}
	const SlotState *BOIL_RESTRICT states = shard.states.data();
	const uint64_t *BOIL_RESTRICT hashes = shard.hashes.data();
	const ManifoldKey *BOIL_RESTRICT keys = shard.keys.data();
	const uint32_t mask = shard.mask;

	uint32_t idx = static_cast<uint32_t>(hash) & mask;
	for (uint32_t probe = 0u; probe < shard.capacity; ++probe) {
		const SlotState st = states[idx];
		if (st == SlotState::Empty) {
			return kInvalidIndex;
		}
		if (st == SlotState::Occupied && hashes[idx] == hash && keys[idx] == key) {
			return idx;
		}
		idx = (idx + 1u) & mask;
	}
	return kInvalidIndex;
}

ErrorCode ManifoldCache::rehash_shard(Shard &shard, uint32_t new_capacity) noexcept {
	if (new_capacity < kMinShardCapacity || !std::has_single_bit(new_capacity)) {
		return ErrorCode::InvalidArgument;
	}
	if (new_capacity > kMaxShardCapacity) {
		return ErrorCode::OutOfCapacity;
	}

	core::AlignedBuffer<SlotState, BOIL_SIMD_ALIGN> new_states;
	core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> new_hashes;
	core::AlignedBuffer<ManifoldKey, BOIL_SIMD_ALIGN> new_keys;
	core::AlignedBuffer<CachedManifold, BOIL_SIMD_ALIGN> new_values;

	if (const ErrorCode err = new_states.try_resize(new_capacity, SlotState::Empty); err != ErrorCode::Ok) {
		return err;
	}
	if (const ErrorCode err = new_hashes.try_resize(new_capacity); err != ErrorCode::Ok) {
		return err;
	}
	if (const ErrorCode err = new_keys.try_resize(new_capacity); err != ErrorCode::Ok) {
		return err;
	}
	if (const ErrorCode err = new_values.try_resize(new_capacity); err != ErrorCode::Ok) {
		return err;
	}

	const uint32_t new_mask = new_capacity - 1u;
	if (shard.count > 0u) {
		const SlotState *old_states = shard.states.data();
		const uint64_t *old_hashes = shard.hashes.data();
		const ManifoldKey *old_keys = shard.keys.data();
		const CachedManifold *old_values = shard.values.data();

		for (uint32_t i = 0u; i < shard.capacity; ++i) {
			if (old_states[i] != SlotState::Occupied) {
				continue;
			}
			const uint64_t h = old_hashes[i];
			uint32_t dst = static_cast<uint32_t>(h) & new_mask;
			while (new_states[dst] == SlotState::Occupied) {
				dst = (dst + 1u) & new_mask;
			}
			new_states[dst] = SlotState::Occupied;
			new_hashes[dst] = h;
			new_keys[dst] = old_keys[i];
			new_values[dst] = old_values[i];
		}
	}

	shard.states = std::move(new_states);
	shard.hashes = std::move(new_hashes);
	shard.keys = std::move(new_keys);
	shard.values = std::move(new_values);
	shard.capacity = new_capacity;
	shard.mask = new_mask;
	shard.tombstones = 0u;
	return ErrorCode::Ok;
}

ErrorCode ManifoldCache::upsert_locked(
	Shard &shard, const ManifoldKey &key, uint64_t hash, const CachedManifold &value) noexcept {
	if (shard.capacity == 0u) {
		if (const ErrorCode err = rehash_shard(shard, kMinShardCapacity); err != ErrorCode::Ok) {
			return err;
		}
	}

	auto find_or_slot = [&](uint32_t &out_existing, uint32_t &out_insert) noexcept {
		out_existing = kInvalidIndex;
		out_insert = kInvalidIndex;
		uint32_t first_tombstone = kInvalidIndex;
		const uint32_t mask = shard.mask;
		uint32_t idx = static_cast<uint32_t>(hash) & mask;
		for (uint32_t probe = 0u; probe < shard.capacity; ++probe) {
			const SlotState st = shard.states[idx];
			if (st == SlotState::Empty) {
				out_insert = (first_tombstone != kInvalidIndex) ? first_tombstone : idx;
				return;
			}
			if (st == SlotState::Tombstone) {
				if (first_tombstone == kInvalidIndex) {
					first_tombstone = idx;
				}
			} else if (shard.hashes[idx] == hash && shard.keys[idx] == key) {
				out_existing = idx;
				return;
			}
			idx = (idx + 1u) & mask;
		}
		out_insert = first_tombstone;
	};

	uint32_t existing_idx = kInvalidIndex;
	uint32_t insert_idx = kInvalidIndex;
	find_or_slot(existing_idx, insert_idx);
	if (existing_idx != kInvalidIndex) {
		shard.values[existing_idx] = value;
		return ErrorCode::Ok;
	}

	const bool reusing_tombstone =
		(insert_idx != kInvalidIndex) && (shard.states[insert_idx] == SlotState::Tombstone);
	const bool count_exceeds = ((shard.count + 1u) * 2u) > shard.capacity;
	const bool load_exceeds =
		!reusing_tombstone && (((shard.count + shard.tombstones + 1u) * 2u) > shard.capacity);

	if (insert_idx == kInvalidIndex || count_exceeds || load_exceeds) {
		uint32_t next_cap = shard.capacity;
		if (count_exceeds) {
			if (shard.capacity >= kMaxShardCapacity) {
				return ErrorCode::OutOfCapacity;
			}
			next_cap = shard.capacity * 2u;
		}
		if (const ErrorCode err = rehash_shard(shard, next_cap); err != ErrorCode::Ok) {
			return err;
		}
		uint32_t dst = static_cast<uint32_t>(hash) & shard.mask;
		while (shard.states[dst] == SlotState::Occupied) {
			dst = (dst + 1u) & shard.mask;
		}
		insert_idx = dst;
	} else if (reusing_tombstone) {
		--shard.tombstones;
	}

	shard.states[insert_idx] = SlotState::Occupied;
	shard.hashes[insert_idx] = hash;
	shard.keys[insert_idx] = key;
	shard.values[insert_idx] = value;
	++shard.count;
	return ErrorCode::Ok;
}

void ManifoldCache::erase_locked(Shard &shard, const ManifoldKey &key, uint64_t hash) noexcept {
	const uint32_t idx = find_slot_const(shard, key, hash);
	if (idx == kInvalidIndex) {
		return;
	}
	shard.states[idx] = SlotState::Tombstone;
	--shard.count;
	++shard.tombstones;
}

void ManifoldCache::clear_shard_fast(Shard &shard) noexcept {
	if (shard.count == 0u && shard.tombstones == 0u) {
		return;
	}
	std::memset(shard.states.data(), 0, shard.capacity * sizeof(SlotState));
	shard.count = 0u;
	shard.tombstones = 0u;
}

void ManifoldCache::release_shard(Shard &shard) noexcept {
	shard.states.release();
	shard.hashes.release();
	shard.keys.release();
	shard.values.release();
	shard.count = 0u;
	shard.tombstones = 0u;
	shard.capacity = 0u;
	shard.mask = 0u;
}

ContactState ManifoldCache::warm_start_manifold(
	ContactManifold &io_manifold, float match_dist_sq) const noexcept {
	const uint32_t count = std::min(io_manifold.point_count, ContactManifold::kMaxPoints);
	if (count == 0u || io_manifold.slot_a == kInvalidIndex || io_manifold.slot_b == kInvalidIndex) {
		zero_manifold_impulses(io_manifold, count);
		return ContactState::Added;
	}

	const bool swapped = ManifoldKey::needs_swap(
		io_manifold.slot_a, io_manifold.slot_b, io_manifold.sub_a, io_manifold.sub_b);
	const ManifoldKey key = swapped
		? ManifoldKey{io_manifold.slot_b, io_manifold.slot_a, io_manifold.sub_b, io_manifold.sub_a}
		: ManifoldKey{io_manifold.slot_a, io_manifold.slot_b, io_manifold.sub_a, io_manifold.sub_b};
	const uint64_t hash = ManifoldKey::hash(key);
	const Shard &shard = m_buffers[m_read_idx].shards[shard_index(hash)];

	const uint32_t slot = find_slot_const(shard, key, hash);
	if (slot == kInvalidIndex) {
		// QRY-18: separated last frame -> Added with zero stale impulses.
		zero_manifold_impulses(io_manifold, count);
		return ContactState::Added;
	}

	const CachedManifold &cached = shard.values[slot];
	const uint32_t cached_count = std::min(cached.point_count, ContactManifold::kMaxPoints);

	uint8_t used_mask = 0u;
	uint8_t matched_mask = 0u;
	uint8_t matched_old[ContactManifold::kMaxPoints] = {};

	auto match_point = [&](uint32_t new_i, uint32_t old_j) noexcept {
		io_manifold.points[new_i].normal_impulse = cached.normal_impulse[old_j];
		used_mask |= static_cast<uint8_t>(1u << old_j);
		matched_mask |= static_cast<uint8_t>(1u << new_i);
		matched_old[new_i] = static_cast<uint8_t>(old_j);
	};

	// Pass 1: exact non-zero feature_id matching (breaking ties by closest local distance).
	for (uint32_t i = 0u; i < count; ++i) {
		const ContactPoint &np = io_manifold.points[i];
		if (np.feature_id == 0u) {
			continue;
		}
		const math::SimdVec3 qa = swapped ? np.local_b : np.local_a;
		const math::SimdVec3 qb = swapped ? np.local_a : np.local_b;

		uint32_t best_j = kInvalidIndex;
		float best_dist_sum = std::numeric_limits<float>::infinity();
		for (uint32_t j = 0u; j < cached_count; ++j) {
			if ((used_mask & static_cast<uint8_t>(1u << j)) != 0u) {
				continue;
			}
			if (cached.feature_ids[j] != np.feature_id) {
				continue;
			}
			const float da_sq = (qa - cached.local_a[j]).length_sq();
			const float db_sq = (qb - cached.local_b[j]).length_sq();
			const float dist_sum = da_sq + db_sq;
			if (dist_sum < best_dist_sum) {
				best_dist_sum = dist_sum;
				best_j = j;
			}
		}
		if (best_j != kInvalidIndex) {
			match_point(i, best_j);
		}
	}

	// Pass 2: closest spatial match within match_dist_sq on both anchors.
	for (uint32_t i = 0u; i < count; ++i) {
		if ((matched_mask & static_cast<uint8_t>(1u << i)) != 0u) {
			continue;
		}
		const ContactPoint &np = io_manifold.points[i];
		const math::SimdVec3 qa = swapped ? np.local_b : np.local_a;
		const math::SimdVec3 qb = swapped ? np.local_a : np.local_b;

		uint32_t best_j = kInvalidIndex;
		float best_dist_sum = std::numeric_limits<float>::infinity();
		for (uint32_t j = 0u; j < cached_count; ++j) {
			if ((used_mask & static_cast<uint8_t>(1u << j)) != 0u) {
				continue;
			}
			const float da_sq = (qa - cached.local_a[j]).length_sq();
			const float db_sq = (qb - cached.local_b[j]).length_sq();
			if (da_sq <= match_dist_sq && db_sq <= match_dist_sq) {
				const float dist_sum = da_sq + db_sq;
				if (dist_sum < best_dist_sum) {
					best_dist_sum = dist_sum;
					best_j = j;
				}
			}
		}
		if (best_j != kInvalidIndex) {
			match_point(i, best_j);
		} else {
			zero_point_impulses(io_manifold.points[i]);
		}
	}

	// Re-project the cached world-space tangent impulse onto the new tangent basis so 45-degree
	// perpendicular() flips and point-count drops (e.g. 4 -> 2) conserve total friction impulse.
	const uint32_t matched_count = static_cast<uint32_t>(std::popcount(static_cast<unsigned>(matched_mask)));
	if (matched_count > 0u) {
		const math::SimdVec3 new_n = io_manifold.normal.normalized_or(math::SimdVec3::unit_y());
		math::SimdVec3 new_t1 = math::SimdVec3::unit_x();
		math::SimdVec3 new_t2 = math::SimdVec3::unit_z();
		build_tangent_basis(new_n, new_t1, new_t2);

		const math::SimdVec3 old_n = cached.normal.normalized_or(math::SimdVec3::unit_y());
		math::SimdVec3 old_t1 = math::SimdVec3::unit_x();
		math::SimdVec3 old_t2 = math::SimdVec3::unit_z();
		build_tangent_basis(old_n, old_t1, old_t2);
		const math::SimdVec3 old_world_t1 = swapped ? -old_t1 : old_t1;
		constexpr float kBasisMatchCos = 1.0f - 1.0e-5f;
		const bool same_basis =
			math::SimdVec3::dot(old_world_t1, new_t1) > kBasisMatchCos &&
			math::SimdVec3::dot(old_t2, new_t2) > kBasisMatchCos;

		if (same_basis && matched_count == cached_count && matched_count == count) {
			for (uint32_t i = 0u; i < count; ++i) {
				const uint8_t old_j = matched_old[i];
				io_manifold.points[i].tangent1_impulse = cached.tangent1_impulse[old_j];
				io_manifold.points[i].tangent2_impulse = swapped
					? -cached.tangent2_impulse[old_j]
					: cached.tangent2_impulse[old_j];
			}
		} else {
			const math::SimdVec3 world_tangent =
				swapped ? -cached.total_tangent_impulse : cached.total_tangent_impulse;
			const float inv_matched = 1.0f / static_cast<float>(matched_count);
			const float share_t1 = math::SimdVec3::dot(world_tangent, new_t1) * inv_matched;
			const float share_t2 = math::SimdVec3::dot(world_tangent, new_t2) * inv_matched;
			for (uint32_t i = 0u; i < count; ++i) {
				if ((matched_mask & static_cast<uint8_t>(1u << i)) != 0u) {
					io_manifold.points[i].tangent1_impulse = share_t1;
					io_manifold.points[i].tangent2_impulse = share_t2;
				}
			}
		}
	}

	return ContactState::Persisted;
}

ErrorCode ManifoldCache::store_impulses(const ContactManifold &manifold) noexcept {
	if (manifold.slot_a == kInvalidIndex || manifold.slot_b == kInvalidIndex) {
		return ErrorCode::InvalidArgument;
	}

	const bool swapped = ManifoldKey::needs_swap(
		manifold.slot_a, manifold.slot_b, manifold.sub_a, manifold.sub_b);
	const ManifoldKey key = swapped
		? ManifoldKey{manifold.slot_b, manifold.slot_a, manifold.sub_b, manifold.sub_a}
		: ManifoldKey{manifold.slot_a, manifold.slot_b, manifold.sub_a, manifold.sub_b};
	const uint64_t hash = ManifoldKey::hash(key);
	const uint32_t s = shard_index(hash);

	const uint32_t count = std::min(manifold.point_count, ContactManifold::kMaxPoints);
	if (count == 0u) {
		Shard &write_shard = m_buffers[m_write_idx].shards[s];
		SpinLockGuard guard(write_shard.lock);
		erase_locked(write_shard, key, hash);
		return ErrorCode::Ok;
	}

	// Immutable read buffer lookup requires no lock and minimizes write spinlock hold time.
	const Shard &read_shard = m_buffers[m_read_idx].shards[s];
	const uint8_t persisted = (find_slot_const(read_shard, key, hash) != kInvalidIndex) ? 1u : 0u;
	const CachedManifold entry = build_cached_manifold(manifold, count, swapped, persisted);

	Shard &write_shard = m_buffers[m_write_idx].shards[s];
	SpinLockGuard guard(write_shard.lock);
	return upsert_locked(write_shard, key, hash, entry);
}

bool ManifoldCache::store_impulses_fast(const ContactManifold &manifold) noexcept {
	if (manifold.slot_a == kInvalidIndex || manifold.slot_b == kInvalidIndex) {
		return false;
	}

	const bool swapped = ManifoldKey::needs_swap(
		manifold.slot_a, manifold.slot_b, manifold.sub_a, manifold.sub_b);
	const ManifoldKey key = swapped
		? ManifoldKey{manifold.slot_b, manifold.slot_a, manifold.sub_b, manifold.sub_a}
		: ManifoldKey{manifold.slot_a, manifold.slot_b, manifold.sub_a, manifold.sub_b};
	const uint64_t hash = ManifoldKey::hash(key);
	const uint32_t s = shard_index(hash);

	const uint32_t count = std::min(manifold.point_count, ContactManifold::kMaxPoints);
	Shard &write_shard = m_buffers[m_write_idx].shards[s];
	if (count == 0u) {
		SpinLockGuard guard(write_shard.lock);
		erase_locked(write_shard, key, hash);
		return true;
	}

	const CachedManifold entry = build_cached_manifold(manifold, count, swapped, 0u);

	SpinLockGuard guard(write_shard.lock);
	return upsert_locked(write_shard, key, hash, entry) == ErrorCode::Ok;
}

void ManifoldCache::finalize_and_swap(core::AlignedBuffer<ManifoldKey> *out_removed) noexcept {
	Buffer &read_buf = m_buffers[m_read_idx];
	Buffer &write_buf = m_buffers[m_write_idx];

	if (out_removed != nullptr) {
		out_removed->clear();
		for (uint32_t s = 0u; s < kNumShards; ++s) {
			const Shard &r_shard = read_buf.shards[s];
			if (r_shard.count == 0u) {
				continue;
			}
			const Shard &w_shard = write_buf.shards[s];
			const SlotState *states = r_shard.states.data();
			const uint64_t *hashes = r_shard.hashes.data();
			const ManifoldKey *keys = r_shard.keys.data();
			for (uint32_t i = 0u; i < r_shard.capacity; ++i) {
				if (states[i] != SlotState::Occupied) {
					continue;
				}
				if (find_slot_const(w_shard, keys[i], hashes[i]) == kInvalidIndex) {
					(void)out_removed->try_push_back(keys[i]);
				}
			}
		}
	}

	for (uint32_t s = 0u; s < kNumShards; ++s) {
		clear_shard_fast(read_buf.shards[s]);
	}

	const uint32_t prev_read = m_read_idx;
	m_read_idx = m_write_idx;
	m_write_idx = prev_read;
}

void ManifoldCache::invalidate_slot(uint32_t body_slot) noexcept {
	if (body_slot == kInvalidIndex) {
		return;
	}
	for (uint32_t b = 0u; b < 2u; ++b) {
		for (uint32_t s = 0u; s < kNumShards; ++s) {
			Shard &shard = m_buffers[b].shards[s];
			if (shard.count == 0u) {
				continue;
			}
			SlotState *states = shard.states.data();
			const ManifoldKey *keys = shard.keys.data();
			for (uint32_t i = 0u; i < shard.capacity; ++i) {
				if (states[i] != SlotState::Occupied) {
					continue;
				}
				if (keys[i].slot_a == body_slot || keys[i].slot_b == body_slot) {
					states[i] = SlotState::Tombstone;
					--shard.count;
					++shard.tombstones;
				}
			}
		}
	}
}

ErrorCode ManifoldCache::remap_buffer(
	Buffer &buf, uint32_t old_slot, uint32_t new_slot) noexcept {
	core::AlignedBuffer<ManifoldKey, BOIL_SIMD_ALIGN> moved_keys;
	core::AlignedBuffer<CachedManifold, BOIL_SIMD_ALIGN> moved_values;

	for (uint32_t s = 0u; s < kNumShards; ++s) {
		Shard &shard = buf.shards[s];
		if (shard.count == 0u) {
			continue;
		}
		const SlotState *states = shard.states.data();
		const ManifoldKey *keys = shard.keys.data();
		const CachedManifold *values = shard.values.data();
		for (uint32_t i = 0u; i < shard.capacity; ++i) {
			if (states[i] != SlotState::Occupied) {
				continue;
			}
			const ManifoldKey &k = keys[i];
			if (k.slot_a != old_slot && k.slot_b != old_slot) {
				continue;
			}
			const uint32_t raw_a = (k.slot_a == old_slot) ? new_slot : k.slot_a;
			const uint32_t raw_b = (k.slot_b == old_slot) ? new_slot : k.slot_b;
			const bool swapped = ManifoldKey::needs_swap(raw_a, raw_b, k.sub_a, k.sub_b);
			const ManifoldKey new_key = swapped
				? ManifoldKey{raw_b, raw_a, k.sub_b, k.sub_a}
				: ManifoldKey{raw_a, raw_b, k.sub_a, k.sub_b};
			CachedManifold new_val = values[i];
			if (swapped) {
				const uint32_t pc = std::min(new_val.point_count, ContactManifold::kMaxPoints);
				for (uint32_t p = 0u; p < pc; ++p) {
					std::swap(new_val.local_a[p], new_val.local_b[p]);
					new_val.tangent2_impulse[p] = -new_val.tangent2_impulse[p];
				}
				new_val.normal = -new_val.normal;
				new_val.total_tangent_impulse = -new_val.total_tangent_impulse;
			}
			if (const ErrorCode err = moved_keys.try_push_back(new_key); err != ErrorCode::Ok) {
				return err;
			}
			if (const ErrorCode err = moved_values.try_push_back(new_val); err != ErrorCode::Ok) {
				moved_keys.pop_back();
				return err;
			}
		}
	}

	if (moved_keys.empty()) {
		return ErrorCode::Ok;
	}

	for (uint32_t s = 0u; s < kNumShards; ++s) {
		Shard &shard = buf.shards[s];
		if (shard.count == 0u) {
			continue;
		}
		SlotState *states = shard.states.data();
		const ManifoldKey *keys = shard.keys.data();
		for (uint32_t i = 0u; i < shard.capacity; ++i) {
			if (states[i] != SlotState::Occupied) {
				continue;
			}
			if (keys[i].slot_a == old_slot || keys[i].slot_b == old_slot) {
				states[i] = SlotState::Tombstone;
				--shard.count;
				++shard.tombstones;
			}
		}
	}

	ErrorCode first_err = ErrorCode::Ok;
	for (std::size_t i = 0u; i < moved_keys.size(); ++i) {
		const ManifoldKey &nk = moved_keys[i];
		const uint64_t nh = ManifoldKey::hash(nk);
		const ErrorCode err = upsert_locked(buf.shards[shard_index(nh)], nk, nh, moved_values[i]);
		if (err != ErrorCode::Ok && first_err == ErrorCode::Ok) {
			first_err = err;
		}
	}
	return first_err;
}

ErrorCode ManifoldCache::remap_slot(uint32_t old_slot, uint32_t new_slot) noexcept {
	if (old_slot == kInvalidIndex || new_slot == kInvalidIndex || old_slot == new_slot) {
		return ErrorCode::Ok;
	}
	const ErrorCode r_err = remap_buffer(m_buffers[m_read_idx], old_slot, new_slot);
	if (r_err != ErrorCode::Ok) {
		return r_err;
	}
	return remap_buffer(m_buffers[m_write_idx], old_slot, new_slot);
}

const CachedManifold *ManifoldCache::find_read(const ManifoldKey &key) const noexcept {
	const ManifoldKey canon = ManifoldKey::make_canonical(key.slot_a, key.slot_b, key.sub_a, key.sub_b);
	const uint64_t hash = ManifoldKey::hash(canon);
	const Shard &shard = m_buffers[m_read_idx].shards[shard_index(hash)];
	const uint32_t slot = find_slot_const(shard, canon, hash);
	return (slot == kInvalidIndex) ? nullptr : &shard.values[slot];
}

const CachedManifold *ManifoldCache::find_write(const ManifoldKey &key) const noexcept {
	const ManifoldKey canon = ManifoldKey::make_canonical(key.slot_a, key.slot_b, key.sub_a, key.sub_b);
	const uint64_t hash = ManifoldKey::hash(canon);
	const Shard &shard = m_buffers[m_write_idx].shards[shard_index(hash)];
	const uint32_t slot = find_slot_const(shard, canon, hash);
	return (slot == kInvalidIndex) ? nullptr : &shard.values[slot];
}

void ManifoldCache::export_read_entries(core::AlignedBuffer<SerializedManifoldEntry> &out) const noexcept {
	out.clear();
	const uint32_t expected = read_count();
	if (expected == 0u || out.try_reserve(expected) != ErrorCode::Ok) return;
	const Buffer &buf = m_buffers[m_read_idx];
	for (uint32_t s = 0u; s < kNumShards; ++s) {
		const Shard &shard = buf.shards[s];
		if (shard.count == 0u) continue;
		const SlotState *states = shard.states.data();
		const ManifoldKey *keys = shard.keys.data();
		const CachedManifold *values = shard.values.data();
		for (uint32_t i = 0u; i < shard.capacity; ++i) {
			if (states[i] == SlotState::Occupied) (void)out.try_push_back(SerializedManifoldEntry{keys[i], values[i]});
		}
	}
	if (out.size() > 1u) {
		std::sort(out.begin(), out.end(), [](const SerializedManifoldEntry &a, const SerializedManifoldEntry &b) noexcept {
			if (a.key.slot_a != b.key.slot_a) return a.key.slot_a < b.key.slot_a;
			if (a.key.slot_b != b.key.slot_b) return a.key.slot_b < b.key.slot_b;
			if (a.key.sub_a.bits != b.key.sub_a.bits) return a.key.sub_a.bits < b.key.sub_a.bits;
			return a.key.sub_b.bits < b.key.sub_b.bits;
		});
	}
}

ErrorCode ManifoldCache::reserve_for_entries(std::span<const SerializedManifoldEntry> entries) noexcept {
	if (entries.size() > std::numeric_limits<uint32_t>::max()) return ErrorCode::OutOfCapacity;
	uint32_t counts[kNumShards]{};
	for (const SerializedManifoldEntry &e : entries) ++counts[shard_index(ManifoldKey::hash(e.key))];
	Buffer &read_buf = m_buffers[m_read_idx];
	for (uint32_t s = 0u; s < kNumShards; ++s) {
		if (counts[s] == 0u) continue;
		const uint64_t need = std::max<uint64_t>(kMinShardCapacity, static_cast<uint64_t>(counts[s]) * 2u + 1u);
		if (need > (1ull << 30u)) return ErrorCode::OutOfCapacity;
		const uint32_t cap = std::bit_ceil(static_cast<uint32_t>(need));
		if (read_buf.shards[s].capacity < cap) {
			if (const ErrorCode err = rehash_shard(read_buf.shards[s], cap); err != ErrorCode::Ok) return err;
		}
	}
	return ErrorCode::Ok;
}

ErrorCode ManifoldCache::import_read_entries(std::span<const SerializedManifoldEntry> entries) noexcept {
	if (entries.size() > std::numeric_limits<uint32_t>::max()) return ErrorCode::OutOfCapacity;
	for (const SerializedManifoldEntry &e : entries) {
		if (e.key.slot_a == kInvalidIndex || e.key.slot_b == kInvalidIndex ||
		    e.value.point_count > ContactManifold::kMaxPoints ||
		    ManifoldKey::needs_swap(e.key.slot_a, e.key.slot_b, e.key.sub_a, e.key.sub_b)) return ErrorCode::InvalidArgument;
	}
	if (!entries.empty()) {
		if (const ErrorCode err = reserve_for_entries(entries); err != ErrorCode::Ok) return err;
	}
	clear();
	Buffer &read_buf = m_buffers[m_read_idx];
	for (const SerializedManifoldEntry &e : entries) {
		const uint64_t hash = ManifoldKey::hash(e.key);
		if (const ErrorCode err = upsert_locked(read_buf.shards[shard_index(hash)], e.key, hash, e.value); err != ErrorCode::Ok) return err;
	}
	return ErrorCode::Ok;
}

uint32_t ManifoldCache::read_count() const noexcept {
	uint32_t total = 0u;
	const Buffer &buf = m_buffers[m_read_idx];
	for (uint32_t s = 0u; s < kNumShards; ++s) total += buf.shards[s].count;
	return total;
}

uint32_t ManifoldCache::write_count() const noexcept {
	uint32_t total = 0u;
	const Buffer &buf = m_buffers[m_write_idx];
	for (uint32_t s = 0u; s < kNumShards; ++s) total += buf.shards[s].count;
	return total;
}

uint32_t ManifoldCache::shard_capacity(uint32_t buffer_idx, uint32_t shard_idx) const noexcept {
	return (buffer_idx < 2u && shard_idx < kNumShards) ? m_buffers[buffer_idx].shards[shard_idx].capacity : 0u;
}

uint32_t ManifoldCache::shard_read_count(uint32_t shard_idx) const noexcept {
	return (shard_idx < kNumShards) ? m_buffers[m_read_idx].shards[shard_idx].count : 0u;
}

uint32_t ManifoldCache::shard_write_count(uint32_t shard_idx) const noexcept {
	return (shard_idx < kNumShards) ? m_buffers[m_write_idx].shards[shard_idx].count : 0u;
}

} // namespace boil::spatial

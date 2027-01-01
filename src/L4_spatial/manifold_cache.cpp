// Boil Physics Engine — Layer 4 Double-Buffered Flat-Arena SwissTable Manifold Cache
// SPDX-License-Identifier: MIT

#include "L4_spatial/manifold_cache.hpp"

#include <algorithm>
#include <bit>
#include <limits>

namespace boil::spatial {

namespace {

struct UnfairLockGuard {
	os_unfair_lock &lock;
	explicit UnfairLockGuard(os_unfair_lock &l) noexcept : lock(l) {
		os_unfair_lock_lock(&lock);
	}
	~UnfairLockGuard() noexcept { os_unfair_lock_unlock(&lock); }
	UnfairLockGuard(const UnfairLockGuard &) = delete;
	UnfairLockGuard &operator=(const UnfairLockGuard &) = delete;
};

BOIL_FORCE_INLINE void zero_point_impulses(ContactPoint &pt) noexcept {
	pt.normal_impulse = 0.0f;
	pt.tangent1_impulse = 0.0f;
	pt.tangent2_impulse = 0.0f;
}

BOIL_FORCE_INLINE void zero_manifold_impulses(ContactManifold &manifold, uint32_t count) noexcept {
	for (uint32_t i = 0u; i < count; ++i) zero_point_impulses(manifold.points[i]);
}

} // namespace

ManifoldCache::ManifoldCache(uint32_t initial_capacity) noexcept {
	if (initial_capacity > 0u) (void)reserve(initial_capacity);
}

ManifoldCache::~ManifoldCache() noexcept { release(); }

ErrorCode ManifoldCache::reserve(uint32_t total_capacity) noexcept {
	if (total_capacity == 0u) return ErrorCode::Ok;
	flush_pending_to_write();
	const uint32_t target_cap = swiss::compute_flat_arena_capacity(total_capacity);
	for (uint32_t b = 0u; b < 2u; ++b) {
		swiss::SwissFlatArena &arena = m_buffers[b];
		if (arena.capacity >= target_cap) continue;
		swiss::SwissFlatArena grown{};
		if (const ErrorCode err = swiss::allocate(grown, target_cap); err != ErrorCode::Ok) return err;
		(void)swiss::rehash_into(arena, grown, m_write_gen, b == m_write_idx);
		swiss::release(arena);
		arena = grown;
	}
	const swiss::SwissFlatArena &read_buf = m_buffers[m_read_idx];
	swiss::SwissFlatArena &write_buf = m_buffers[m_write_idx];
	if (read_buf.capacity == write_buf.capacity && write_buf.count == 0u) {
		swiss::mirror_layout(read_buf, write_buf);
		m_added_slots.clear();
		m_removed_slots.clear();
		m_layout_synced = true;
		m_need_full_mirror = false;
	} else {
		m_layout_synced = false;
		m_need_full_mirror = true;
	}
	return ErrorCode::Ok;
}

void ManifoldCache::clear() noexcept {
	clear_pending();
	swiss::clear_fast(m_buffers[0]);
	swiss::clear_fast(m_buffers[1]);
	m_added_slots.clear();
	m_removed_slots.clear();
	advance_write_gen();
	m_layout_synced = (m_buffers[0].capacity == m_buffers[1].capacity);
	m_need_full_mirror = false;
}

void ManifoldCache::release() noexcept {
	clear_pending();
	for (uint32_t s = 0u; s < kNumShards; ++s) m_pending[s].ops.release();
	m_added_slots.release();
	m_removed_slots.release();
	m_sort_pending.release();
	swiss::release(m_buffers[0]);
	swiss::release(m_buffers[1]);
	m_read_idx = 0u;
	m_write_idx = 1u;
	m_write_gen = 1u;
	m_layout_synced = true;
	m_need_full_mirror = false;
}

void ManifoldCache::clear_pending() noexcept {
	for (uint32_t s = 0u; s < kNumShards; ++s) {
		m_pending[s].ops.clear();
		m_pending[s].next_seq = 0u;
	}
	m_sort_pending.clear();
}

void ManifoldCache::advance_write_gen() noexcept {
	if (BOIL_UNLIKELY(m_write_gen == std::numeric_limits<uint32_t>::max())) {
		for (uint32_t b = 0u; b < 2u; ++b) {
			swiss::SwissFlatArena &arena = m_buffers[b];
			for (uint32_t i = 0u; i < arena.capacity; ++i) arena.values[i].write_gen = 0u;
		}
		m_write_gen = 1u;
	} else {
		++m_write_gen;
	}
}

ErrorCode ManifoldCache::append_pending(
	uint32_t shard_idx, const ManifoldKey &key, uint64_t hash,
	bool is_erase, const CachedManifold &value) noexcept {
	PendingShard &shard = m_pending[shard_idx];
	UnfairLockGuard guard(shard.lock);
	PendingOp op{};
	op.key = key;
	op.hash = hash;
	op.seq = shard.next_seq++;
	op.is_erase = is_erase ? 1u : 0u;
	op.value = value;
	return shard.ops.try_push_back(op);
}

void ManifoldCache::collect_and_dedup_pending(
	core::AlignedBuffer<PendingOp, BOIL_SIMD_ALIGN> &out) noexcept {
	out.clear();
	std::size_t total = 0u;
	for (uint32_t s = 0u; s < kNumShards; ++s) total += m_pending[s].ops.size();
	if (total == 0u) return;
	(void)out.try_reserve(total);
	for (uint32_t s = 0u; s < kNumShards; ++s) {
		PendingShard &shard = m_pending[s];
		for (const PendingOp &op : shard.ops) (void)out.try_push_back(op);
		shard.ops.clear();
		shard.next_seq = 0u;
	}
	if (out.size() > 1u) {
		std::sort(out.begin(), out.end(), [](const PendingOp &a, const PendingOp &b) noexcept {
			if (swiss::key_less(a.key, b.key)) return true;
			if (swiss::key_less(b.key, a.key)) return false;
			return a.seq < b.seq;
		});
		std::size_t write = 0u;
		for (std::size_t i = 0u; i < out.size(); ++i) {
			if (i + 1u < out.size() && out[i].key == out[i + 1u].key) continue;
			if (write != i) out[write] = out[i];
			++write;
		}
		(void)out.try_resize(write);
	}
}

ErrorCode ManifoldCache::apply_pending_to_write(
	std::span<const PendingOp> ops, bool allow_compact_into_read, bool &out_compacted_into_read) noexcept {
	out_compacted_into_read = false;
	if (ops.empty()) return ErrorCode::Ok;
	swiss::SwissFlatArena &read_buf = m_buffers[m_read_idx];
	swiss::SwissFlatArena &write_buf = m_buffers[m_write_idx];

	uint32_t new_inserts = 0u;
	for (const PendingOp &op : ops) {
		if (op.is_erase == 0u && swiss::find_slot(write_buf, op.key, op.hash) == kInvalidIndex) ++new_inserts;
	}
	const uint64_t live_after = static_cast<uint64_t>(write_buf.count) + new_inserts;
	const uint64_t cap = write_buf.capacity;
	const bool must_grow = (cap == 0u) || (live_after * 4ull > cap * 3ull);
	const bool must_compact =
		!must_grow && ((static_cast<uint64_t>(write_buf.count) + write_buf.tombstones + new_inserts) * 4ull > cap * 3ull);

	if (must_grow) {
		const uint32_t next_cap = swiss::compute_flat_arena_capacity(
			static_cast<uint32_t>(std::min<uint64_t>(live_after, std::numeric_limits<uint32_t>::max())));
		swiss::SwissFlatArena grown{};
		if (const ErrorCode err = swiss::allocate(grown, next_cap); err != ErrorCode::Ok) return err;
		(void)swiss::rehash_into(write_buf, grown, m_write_gen, allow_compact_into_read);
		swiss::release(write_buf);
		write_buf = grown;
		m_layout_synced = false;
		m_need_full_mirror = true;
	} else if (must_compact) {
		if (allow_compact_into_read && read_buf.capacity == write_buf.capacity) {
			(void)swiss::rehash_into(write_buf, read_buf, m_write_gen, true);
			out_compacted_into_read = true;
		} else {
			swiss::SwissFlatArena compacted{};
			if (const ErrorCode err = swiss::allocate(compacted, write_buf.capacity); err != ErrorCode::Ok) return err;
			(void)swiss::rehash_into(write_buf, compacted, m_write_gen, allow_compact_into_read);
			swiss::release(write_buf);
			write_buf = compacted;
			m_layout_synced = false;
			m_need_full_mirror = true;
		}
	}

	swiss::SwissFlatArena &dst = out_compacted_into_read ? read_buf : write_buf;
	for (const PendingOp &op : ops) {
		if (op.is_erase != 0u) {
			const uint32_t idx = swiss::find_slot(dst, op.key, op.hash);
			if (idx != kInvalidIndex) {
				swiss::set_ctrl_mirrored(dst.ctrl, dst.mask, idx, swiss::kCtrlDeleted);
				dst.values[idx].write_gen = 0u;
				--dst.count;
				++dst.tombstones;
				if (m_layout_synced && !out_compacted_into_read) {
					if (m_removed_slots.try_push_back(idx) != ErrorCode::Ok) { m_need_full_mirror = true; m_layout_synced = false; }
				}
			}
			continue;
		}
		uint32_t dst_slot = kInvalidIndex;
		if (const ErrorCode err = swiss::upsert_entry(dst, op.key, op.hash, op.value, &dst_slot, nullptr); err != ErrorCode::Ok) return err;
		if (m_layout_synced && !out_compacted_into_read) {
			if (m_added_slots.try_push_back(dst_slot) != ErrorCode::Ok) { m_need_full_mirror = true; m_layout_synced = false; }
		}
	}
	return ErrorCode::Ok;
}

void ManifoldCache::flush_pending_to_write() noexcept {
	collect_and_dedup_pending(m_sort_pending);
	if (m_sort_pending.empty()) return;
	bool compacted = false;
	if (apply_pending_to_write(m_sort_pending.span(), false, compacted) != ErrorCode::Ok) {
		m_need_full_mirror = true;
		m_layout_synced = false;
	}
	m_sort_pending.clear();
}

void ManifoldCache::sync_write_mirror() noexcept {
	const swiss::SwissFlatArena &read_buf = m_buffers[m_read_idx];
	swiss::SwissFlatArena &write_buf = m_buffers[m_write_idx];
	if (read_buf.capacity == 0u) {
		swiss::clear_fast(write_buf);
		m_added_slots.clear();
		m_removed_slots.clear();
		m_layout_synced = (write_buf.capacity == 0u);
		m_need_full_mirror = false;
		return;
	}
	const bool use_full_mirror =
		m_need_full_mirror || write_buf.capacity != read_buf.capacity ||
		(m_added_slots.size() + m_removed_slots.size()) >= (read_buf.capacity / 8u);
	if (use_full_mirror) {
		if (write_buf.capacity < read_buf.capacity) {
			swiss::SwissFlatArena grown{};
			if (swiss::allocate(grown, read_buf.capacity) != ErrorCode::Ok) {
				m_layout_synced = false;
				m_added_slots.clear();
				m_removed_slots.clear();
				return;
			}
			swiss::release(write_buf);
			write_buf = grown;
		}
		if (write_buf.capacity == read_buf.capacity) {
			swiss::mirror_layout(read_buf, write_buf);
			m_layout_synced = true;
			m_need_full_mirror = false;
		} else {
			swiss::clear_fast(write_buf);
			m_layout_synced = false;
		}
	} else {
		for (const uint32_t s : m_removed_slots) {
			swiss::set_ctrl_mirrored(write_buf.ctrl, write_buf.mask, s, read_buf.ctrl[s]);
		}
		for (const uint32_t s : m_added_slots) {
			swiss::set_ctrl_mirrored(write_buf.ctrl, write_buf.mask, s, read_buf.ctrl[s]);
			write_buf.keys[s] = read_buf.keys[s];
		}
		write_buf.count = read_buf.count;
		write_buf.tombstones = read_buf.tombstones;
		m_layout_synced = true;
	}
	m_added_slots.clear();
	m_removed_slots.clear();
}

ContactState ManifoldCache::warm_start_manifold(
	ContactManifold &io_manifold, float match_dist_sq) const noexcept {
	io_manifold.cache_slot = kInvalidIndex;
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
	const swiss::SwissFlatArena &read_buf = m_buffers[m_read_idx];
	const uint32_t slot = swiss::find_slot(read_buf, key, ManifoldKey::hash(key));
	if (slot == kInvalidIndex) {
		zero_manifold_impulses(io_manifold, count);
		return ContactState::Added;
	}
	io_manifold.cache_slot = slot;
	const CachedManifold &cached = read_buf.values[slot];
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

	for (uint32_t i = 0u; i < count; ++i) {
		const ContactPoint &np = io_manifold.points[i];
		if (np.feature_id == 0u) continue;
		const math::SimdVec3 qa = swapped ? np.local_b : np.local_a;
		const math::SimdVec3 qb = swapped ? np.local_a : np.local_b;
		uint32_t best_j = kInvalidIndex;
		float best_dist_sum = std::numeric_limits<float>::infinity();
		for (uint32_t j = 0u; j < cached_count; ++j) {
			if ((used_mask & static_cast<uint8_t>(1u << j)) != 0u || cached.feature_ids[j] != np.feature_id) continue;
			const float dist_sum = (qa - cached.local_a[j]).length_sq() + (qb - cached.local_b[j]).length_sq();
			if (dist_sum < best_dist_sum) { best_dist_sum = dist_sum; best_j = j; }
		}
		if (best_j != kInvalidIndex) match_point(i, best_j);
	}
	for (uint32_t i = 0u; i < count; ++i) {
		if ((matched_mask & static_cast<uint8_t>(1u << i)) != 0u) continue;
		const ContactPoint &np = io_manifold.points[i];
		const math::SimdVec3 qa = swapped ? np.local_b : np.local_a;
		const math::SimdVec3 qb = swapped ? np.local_a : np.local_b;
		uint32_t best_j = kInvalidIndex;
		float best_dist_sum = std::numeric_limits<float>::infinity();
		for (uint32_t j = 0u; j < cached_count; ++j) {
			if ((used_mask & static_cast<uint8_t>(1u << j)) != 0u) continue;
			const float da_sq = (qa - cached.local_a[j]).length_sq();
			const float db_sq = (qb - cached.local_b[j]).length_sq();
			if (da_sq <= match_dist_sq && db_sq <= match_dist_sq && (da_sq + db_sq) < best_dist_sum) {
				best_dist_sum = da_sq + db_sq;
				best_j = j;
			}
		}
		if (best_j != kInvalidIndex) match_point(i, best_j);
		else zero_point_impulses(io_manifold.points[i]);
	}
	const uint32_t matched_count = static_cast<uint32_t>(std::popcount(static_cast<unsigned>(matched_mask)));
	if (matched_count > 0u) {
		swiss::warm_start_tangent_fast(
			cached, io_manifold, count, cached_count, swapped, matched_mask, matched_count, matched_old);
	}
	return ContactState::Persisted;
}

ErrorCode ManifoldCache::store_impl(
	const ContactManifold &manifold, const math::SimdVec3 &origin_shift, bool compute_persisted) noexcept {
	if (manifold.slot_a == kInvalidIndex || manifold.slot_b == kInvalidIndex) return ErrorCode::InvalidArgument;
	const bool swapped = ManifoldKey::needs_swap(
		manifold.slot_a, manifold.slot_b, manifold.sub_a, manifold.sub_b);
	const ManifoldKey key = swapped
		? ManifoldKey{manifold.slot_b, manifold.slot_a, manifold.sub_b, manifold.sub_a}
		: ManifoldKey{manifold.slot_a, manifold.slot_b, manifold.sub_a, manifold.sub_b};
	const uint32_t count = std::min(manifold.point_count, ContactManifold::kMaxPoints);

	if (BOIL_LIKELY(m_layout_synced)) {
		const swiss::SwissFlatArena &read_buf = m_buffers[m_read_idx];
		swiss::SwissFlatArena &write_buf = m_buffers[m_write_idx];
		const uint32_t hint = manifold.cache_slot;
		if (BOIL_LIKELY(hint < read_buf.capacity && swiss::is_ctrl_occupied(read_buf.ctrl[hint]) && read_buf.keys[hint] == key)) {
			if (BOIL_UNLIKELY(count == 0u)) write_buf.values[hint].write_gen = 0u;
			else write_buf.values[hint] = swiss::build_cached_manifold_fast(
				manifold, origin_shift, count, swapped, compute_persisted ? 1u : 0u, m_write_gen, &read_buf.values[hint]);
			return ErrorCode::Ok;
		}
		const uint64_t hash = ManifoldKey::hash(key);
		const uint32_t rslot = swiss::find_slot(read_buf, key, hash);
		if (rslot != kInvalidIndex) {
			if (BOIL_UNLIKELY(count == 0u)) write_buf.values[rslot].write_gen = 0u;
			else write_buf.values[rslot] = swiss::build_cached_manifold_fast(
				manifold, origin_shift, count, swapped, compute_persisted ? 1u : 0u, m_write_gen, &read_buf.values[rslot]);
			return ErrorCode::Ok;
		}
		if (count == 0u) return append_pending(shard_index(hash), key, hash, true, CachedManifold{});
		const CachedManifold entry = swiss::build_cached_manifold_fast(
			manifold, origin_shift, count, swapped, 0u, m_write_gen, nullptr);
		return append_pending(shard_index(hash), key, hash, false, entry);
	}

	const uint64_t hash = ManifoldKey::hash(key);
	if (count == 0u) return append_pending(shard_index(hash), key, hash, true, CachedManifold{});
	const uint32_t rslot = swiss::find_slot(m_buffers[m_read_idx], key, hash);
	const CachedManifold *prev = (rslot != kInvalidIndex) ? &m_buffers[m_read_idx].values[rslot] : nullptr;
	const CachedManifold entry = swiss::build_cached_manifold_fast(
		manifold, origin_shift, count, swapped, (compute_persisted && prev != nullptr) ? 1u : 0u, m_write_gen, prev);
	return append_pending(shard_index(hash), key, hash, false, entry);
}

ErrorCode ManifoldCache::store_impulses(const ContactManifold &manifold) noexcept {
	return store_impl(manifold, math::SimdVec3::zero(), true);
}

bool ManifoldCache::store_impulses_fast(const ContactManifold &manifold) noexcept {
	return store_impl(manifold, math::SimdVec3::zero(), false) == ErrorCode::Ok;
}

bool ManifoldCache::store_impulses_fast(
	const ContactManifold &manifold, const math::SimdVec3 &origin_shift) noexcept {
	return store_impl(manifold, origin_shift, false) == ErrorCode::Ok;
}

void ManifoldCache::finalize_and_swap(core::AlignedBuffer<ManifoldKey> *out_removed) noexcept {
	if (out_removed != nullptr) out_removed->clear();
	collect_and_dedup_pending(m_sort_pending);
	swiss::SwissFlatArena &read_buf = m_buffers[m_read_idx];
	swiss::SwissFlatArena &write_buf = m_buffers[m_write_idx];

	if (BOIL_LIKELY(m_layout_synced)) {
		if (read_buf.capacity > 0u && read_buf.count > 0u) {
			const uint8_t *BOIL_RESTRICT r_ctrl = read_buf.ctrl;
			const ManifoldKey *BOIL_RESTRICT r_keys = read_buf.keys;
			uint8_t *BOIL_RESTRICT w_ctrl = write_buf.ctrl;
			const CachedManifold *BOIL_RESTRICT w_vals = write_buf.values;
			const uint32_t w_mask = write_buf.mask;
			const uint32_t gen = m_write_gen;
			for (uint32_t base = 0u; base < read_buf.capacity; base += swiss::kGroupWidth) {
				uint64_t occ = swiss::match_occupied_ctrl_mask(vld1q_u8(r_ctrl + base));
				while (occ != 0ull) {
					const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(occ) >> 2u);
					occ &= occ - 1ull;
					const uint32_t s = base + lane;
					if (w_vals[s].write_gen != gen) {
						if (out_removed != nullptr) (void)out_removed->try_push_back(r_keys[s]);
						swiss::set_ctrl_mirrored(w_ctrl, w_mask, s, swiss::kCtrlDeleted);
						--write_buf.count;
						++write_buf.tombstones;
						if (m_removed_slots.try_push_back(s) != ErrorCode::Ok) {
							m_need_full_mirror = true;
							m_layout_synced = false;
						}
					}
				}
			}
		}
		bool compacted_into_read = false;
		if (apply_pending_to_write(m_sort_pending.span(), true, compacted_into_read) != ErrorCode::Ok) {
			m_need_full_mirror = true;
			m_layout_synced = false;
		}
		m_sort_pending.clear();
		if (compacted_into_read) {
			advance_write_gen();
			m_need_full_mirror = true;
			sync_write_mirror();
			return;
		}
	} else {
		bool compacted = false;
		(void)apply_pending_to_write(m_sort_pending.span(), false, compacted);
		m_sort_pending.clear();
		if (out_removed != nullptr && read_buf.capacity > 0u && read_buf.count > 0u) {
			for (uint32_t base = 0u; base < read_buf.capacity; base += swiss::kGroupWidth) {
				uint64_t occ = swiss::match_occupied_ctrl_mask(vld1q_u8(read_buf.ctrl + base));
				while (occ != 0ull) {
					const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(occ) >> 2u);
					occ &= occ - 1ull;
					const ManifoldKey &k = read_buf.keys[base + lane];
					const uint32_t dst = swiss::find_slot(write_buf, k, ManifoldKey::hash(k));
					if (dst == kInvalidIndex || write_buf.values[dst].write_gen != m_write_gen) {
						(void)out_removed->try_push_back(k);
					}
				}
			}
		}
		if (write_buf.capacity > 0u && write_buf.count > 0u) {
			for (uint32_t base = 0u; base < write_buf.capacity; base += swiss::kGroupWidth) {
				uint64_t occ = swiss::match_occupied_ctrl_mask(vld1q_u8(write_buf.ctrl + base));
				while (occ != 0ull) {
					const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(occ) >> 2u);
					occ &= occ - 1ull;
					const uint32_t idx = base + lane;
					if (write_buf.values[idx].write_gen != m_write_gen) {
						swiss::set_ctrl_mirrored(write_buf.ctrl, write_buf.mask, idx, swiss::kCtrlDeleted);
						--write_buf.count;
						++write_buf.tombstones;
					}
				}
			}
		}
		m_need_full_mirror = true;
	}

	const uint32_t prev_read = m_read_idx;
	m_read_idx = m_write_idx;
	m_write_idx = prev_read;
	advance_write_gen();
	sync_write_mirror();
}

void ManifoldCache::invalidate_slot(uint32_t body_slot) noexcept {
	if (body_slot == kInvalidIndex) return;
	flush_pending_to_write();
	swiss::invalidate_slot(m_buffers[m_read_idx], body_slot, false);
	swiss::invalidate_slot(m_buffers[m_write_idx], body_slot, true);
	m_layout_synced = false;
	m_need_full_mirror = true;
}

uint32_t ManifoldCache::invalidate_slot_in_bounds(
	uint32_t body_slot,
	const SpaceBounds &region,
	std::span<const matter::SpacePos> body_positions) noexcept {
	if (body_slot == kInvalidIndex || !region.is_valid()) return 0u;
	flush_pending_to_write();
	const uint32_t rm_r = swiss::invalidate_slot_in_bounds(m_buffers[m_read_idx], body_slot, region, body_positions, false);
	const uint32_t rm_w = swiss::invalidate_slot_in_bounds(m_buffers[m_write_idx], body_slot, region, body_positions, true);
	if (rm_r > 0u || rm_w > 0u) {
		m_layout_synced = false;
		m_need_full_mirror = true;
	}
	return rm_r;
}

ErrorCode ManifoldCache::remap_slot(uint32_t old_slot, uint32_t new_slot) noexcept {
	if (old_slot == kInvalidIndex || new_slot == kInvalidIndex || old_slot == new_slot) return ErrorCode::Ok;
	flush_pending_to_write();
	const ErrorCode r_err = swiss::remap_arena(m_buffers[m_read_idx], old_slot, new_slot, 0u, false);
	if (r_err != ErrorCode::Ok) return r_err;
	const ErrorCode w_err = swiss::remap_arena(m_buffers[m_write_idx], old_slot, new_slot, m_write_gen, true);
	m_layout_synced = false;
	m_need_full_mirror = true;
	return w_err;
}

const CachedManifold *ManifoldCache::find_read(const ManifoldKey &key) const noexcept {
	const ManifoldKey canon = ManifoldKey::make_canonical(key.slot_a, key.slot_b, key.sub_a, key.sub_b);
	const swiss::SwissFlatArena &read_buf = m_buffers[m_read_idx];
	const uint32_t slot = swiss::find_slot(read_buf, canon, ManifoldKey::hash(canon));
	return (slot == kInvalidIndex) ? nullptr : &read_buf.values[slot];
}

const CachedManifold *ManifoldCache::find_write(const ManifoldKey &key) const noexcept {
	const ManifoldKey canon = ManifoldKey::make_canonical(key.slot_a, key.slot_b, key.sub_a, key.sub_b);
	const uint64_t hash = ManifoldKey::hash(canon);
	const PendingShard &shard = m_pending[shard_index(hash)];
	for (std::size_t i = shard.ops.size(); i > 0u; --i) {
		if (shard.ops[i - 1u].key == canon) return (shard.ops[i - 1u].is_erase != 0u) ? nullptr : &shard.ops[i - 1u].value;
	}
	const swiss::SwissFlatArena &write_buf = m_buffers[m_write_idx];
	const uint32_t slot = swiss::find_slot(write_buf, canon, hash);
	if (slot == kInvalidIndex || write_buf.values[slot].write_gen != m_write_gen) return nullptr;
	return &write_buf.values[slot];
}

void ManifoldCache::export_read_entries(core::AlignedBuffer<SerializedManifoldEntry> &out) const noexcept {
	swiss::export_entries(m_buffers[m_read_idx], out);
}

ErrorCode ManifoldCache::reserve_for_entries(std::span<const SerializedManifoldEntry> entries) noexcept {
	if (entries.size() > std::numeric_limits<uint32_t>::max()) return ErrorCode::OutOfCapacity;
	const uint32_t target_cap = swiss::compute_flat_arena_capacity(static_cast<uint32_t>(entries.size()));
	swiss::SwissFlatArena &read_buf = m_buffers[m_read_idx];
	if (read_buf.capacity < target_cap) {
		swiss::SwissFlatArena grown{};
		if (const ErrorCode err = swiss::allocate(grown, target_cap); err != ErrorCode::Ok) return err;
		(void)swiss::rehash_into(read_buf, grown, 0u, false);
		swiss::release(read_buf);
		read_buf = grown;
		m_layout_synced = false;
		m_need_full_mirror = true;
	}
	return ErrorCode::Ok;
}

ErrorCode ManifoldCache::import_read_entries(std::span<const SerializedManifoldEntry> entries) noexcept {
	if (entries.size() > std::numeric_limits<uint32_t>::max()) return ErrorCode::OutOfCapacity;
	for (const SerializedManifoldEntry &e : entries) {
		if (e.key.slot_a == kInvalidIndex || e.key.slot_b == kInvalidIndex ||
		    e.value.point_count > ContactManifold::kMaxPoints ||
		    ManifoldKey::needs_swap(e.key.slot_a, e.key.slot_b, e.key.sub_a, e.key.sub_b)) {
			return ErrorCode::InvalidArgument;
		}
	}
	if (!entries.empty()) {
		if (const ErrorCode err = reserve_for_entries(entries); err != ErrorCode::Ok) return err;
	}
	clear();
	swiss::SwissFlatArena &read_buf = m_buffers[m_read_idx];
	for (const SerializedManifoldEntry &e : entries) {
		CachedManifold v = e.value;
		v.write_gen = 0u;
		if (const ErrorCode err = swiss::upsert_entry(read_buf, e.key, ManifoldKey::hash(e.key), v, nullptr, nullptr); err != ErrorCode::Ok) return err;
	}
	m_need_full_mirror = true;
	sync_write_mirror();
	return ErrorCode::Ok;
}

int64_t ManifoldCache::pending_delta_for_shard(uint32_t shard_idx) const noexcept {
	const auto &ops = m_pending[shard_idx].ops;
	if (ops.empty()) return 0;
	const swiss::SwissFlatArena &write_buf = m_buffers[m_write_idx];
	int64_t delta = 0;
	for (std::size_t i = 0u; i < ops.size(); ++i) {
		bool superseded = false;
		for (std::size_t j = i + 1u; j < ops.size(); ++j) {
			if (ops[j].key == ops[i].key) { superseded = true; break; }
		}
		if (superseded) continue;
		const uint32_t slot = swiss::find_slot(write_buf, ops[i].key, ops[i].hash);
		const bool in_write = (slot != kInvalidIndex && write_buf.values[slot].write_gen == m_write_gen);
		if (in_write && ops[i].is_erase != 0u) --delta;
		else if (!in_write && ops[i].is_erase == 0u) ++delta;
	}
	return delta;
}

uint32_t ManifoldCache::read_count() const noexcept { return m_buffers[m_read_idx].count; }

uint32_t ManifoldCache::write_count() const noexcept {
	int64_t total = static_cast<int64_t>(swiss::count_live(m_buffers[m_write_idx], m_write_gen, true));
	for (uint32_t s = 0u; s < kNumShards; ++s) total += pending_delta_for_shard(s);
	return static_cast<uint32_t>(std::max<int64_t>(0, total));
}

uint32_t ManifoldCache::arena_capacity(uint32_t buffer_idx) const noexcept {
	return (buffer_idx < 2u) ? m_buffers[buffer_idx].capacity : 0u;
}

uint32_t ManifoldCache::shard_capacity(uint32_t buffer_idx, uint32_t shard_idx) const noexcept {
	return (buffer_idx < 2u && shard_idx < kNumShards) ? (m_buffers[buffer_idx].capacity / kNumShards) : 0u;
}

uint32_t ManifoldCache::shard_read_count(uint32_t shard_idx) const noexcept {
	return (shard_idx < kNumShards) ? swiss::count_shard(m_buffers[m_read_idx], shard_idx, kShardShift, kShardMask, 0u, false) : 0u;
}

uint32_t ManifoldCache::shard_write_count(uint32_t shard_idx) const noexcept {
	if (shard_idx >= kNumShards) return 0u;
	const int64_t base = static_cast<int64_t>(swiss::count_shard(m_buffers[m_write_idx], shard_idx, kShardShift, kShardMask, m_write_gen, true));
	return static_cast<uint32_t>(std::max<int64_t>(0, base + pending_delta_for_shard(shard_idx)));
}

} // namespace boil::spatial

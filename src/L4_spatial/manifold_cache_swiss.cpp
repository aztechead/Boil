// Boil Physics Engine — Layer 4 Flat-Arena ARM64 NEON SwissTable & Tangent-Basis Helpers
// SPDX-License-Identifier: MIT

#include "L4_spatial/manifold_cache_swiss.hpp"
#include "L4_spatial/manifold_cache.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <type_traits>

namespace boil::spatial::swiss {

static_assert(std::is_trivially_destructible_v<ManifoldKey>);
static_assert(std::is_trivially_destructible_v<CachedManifold>);
static_assert(std::is_trivially_copyable_v<ManifoldKey>);
static_assert(std::is_trivially_copyable_v<CachedManifold>);
static_assert(sizeof(CachedManifold) == 2u * BOIL_CACHE_LINE_SIZE);

uint32_t compute_flat_arena_capacity(uint32_t total_capacity) noexcept {
	if (total_capacity == 0u) {
		return kMinTableCapacity;
	}
	// Maintain <= 75% max load factor so NEON 16-way probes stay near 1.0 group.
	const uint64_t needed_slots = (static_cast<uint64_t>(total_capacity) * 4ull + 2ull) / 3ull;
	if (needed_slots <= kMinTableCapacity) {
		return kMinTableCapacity;
	}
	if (needed_slots >= kMaxTableCapacity) {
		return kMaxTableCapacity;
	}
	return static_cast<uint32_t>(std::bit_ceil(needed_slots));
}

ErrorCode allocate(SwissFlatArena &arena, uint32_t capacity) noexcept {
	if (capacity < kMinTableCapacity || !std::has_single_bit(capacity)) {
		return ErrorCode::InvalidArgument;
	}
	if (capacity > kMaxTableCapacity) {
		return ErrorCode::OutOfCapacity;
	}

	const std::size_t max_bytes = std::numeric_limits<std::size_t>::max();
	const std::size_t ctrl_bytes = static_cast<std::size_t>(capacity) + kGroupWidth;
	const std::size_t keys_off = core::align_up(ctrl_bytes, BOIL_CACHE_LINE_SIZE);
	if (static_cast<std::size_t>(capacity) > (max_bytes / sizeof(ManifoldKey))) {
		return ErrorCode::OutOfCapacity;
	}
	const std::size_t keys_bytes = static_cast<std::size_t>(capacity) * sizeof(ManifoldKey);
	if (keys_off > max_bytes - keys_bytes) {
		return ErrorCode::OutOfCapacity;
	}
	const std::size_t vals_off = core::align_up(keys_off + keys_bytes, BOIL_CACHE_LINE_SIZE);
	if (static_cast<std::size_t>(capacity) > (max_bytes / sizeof(CachedManifold))) {
		return ErrorCode::OutOfCapacity;
	}
	const std::size_t vals_bytes = static_cast<std::size_t>(capacity) * sizeof(CachedManifold);
	if (vals_off > max_bytes - vals_bytes) {
		return ErrorCode::OutOfCapacity;
	}
	const std::size_t total_bytes = vals_off + vals_bytes;

	void *mem = core::aligned_alloc_bytes(total_bytes, BOIL_CACHE_LINE_SIZE);
	if (mem == nullptr) {
		return ErrorCode::OutOfMemory;
	}

	auto *base = static_cast<std::byte *>(mem);
	auto *ctrl_ptr = reinterpret_cast<uint8_t *>(base);
	auto *keys_ptr = reinterpret_cast<ManifoldKey *>(base + keys_off);
	auto *vals_ptr = reinterpret_cast<CachedManifold *>(base + vals_off);

	std::memset(ctrl_ptr, static_cast<int>(kCtrlEmpty), ctrl_bytes);
	std::memset(vals_ptr, 0, vals_bytes);

	arena.allocation = mem;
	arena.allocation_bytes = total_bytes;
	arena.ctrl = ctrl_ptr;
	arena.keys = keys_ptr;
	arena.values = vals_ptr;
	arena.capacity = capacity;
	arena.mask = capacity - 1u;
	arena.count = 0u;
	arena.tombstones = 0u;
	return ErrorCode::Ok;
}

void release(SwissFlatArena &arena) noexcept {
	core::aligned_free_bytes(arena.allocation);
	arena = SwissFlatArena{};
}

void clear_fast(SwissFlatArena &arena) noexcept {
	if (arena.capacity == 0u) {
		return;
	}
	if (arena.count != 0u || arena.tombstones != 0u) {
		std::memset(arena.ctrl, static_cast<int>(kCtrlEmpty), static_cast<std::size_t>(arena.capacity) + kGroupWidth);
		arena.count = 0u;
		arena.tombstones = 0u;
	}
}

void mirror_layout(const SwissFlatArena &src, SwissFlatArena &dst) noexcept {
	if (src.capacity == 0u || dst.capacity != src.capacity) {
		return;
	}
	std::memcpy(dst.ctrl, src.ctrl, static_cast<std::size_t>(src.capacity) + kGroupWidth);
	std::memcpy(dst.keys, src.keys, static_cast<std::size_t>(src.capacity) * sizeof(ManifoldKey));
	dst.count = src.count;
	dst.tombstones = src.tombstones;
}

uint32_t find_slot(const SwissFlatArena &arena, const ManifoldKey &key, uint64_t hash) noexcept {
	if (arena.capacity == 0u || arena.count == 0u) {
		return kInvalidIndex;
	}
	const uint8_t *BOIL_RESTRICT ctrl = arena.ctrl;
	const ManifoldKey *BOIL_RESTRICT keys = arena.keys;
	const uint32_t mask = arena.mask;
	const uint32_t cap = arena.capacity;
	const uint8_t h2 = h2_from_hash(hash);
	const uint8x16_t h2_vec = vdupq_n_u8(h2);

	uint32_t pos = static_cast<uint32_t>(hash) & mask;
	uint32_t step = 0u;
	for (;;) {
		const uint8x16_t group = vld1q_u8(ctrl + pos);
		uint64_t m = match_ctrl_byte_mask(group, h2_vec);
		while (m != 0ull) {
			const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(m) >> 2u);
			m &= m - 1ull;
			const uint32_t idx = (pos + lane) & mask;
			if (BOIL_LIKELY(keys[idx] == key)) {
				return idx;
			}
		}
		if (BOIL_LIKELY(has_empty_ctrl(group))) {
			return kInvalidIndex;
		}
		step += kGroupWidth;
		pos = (pos + step) & mask;
		if (BOIL_UNLIKELY(step >= cap)) {
			return kInvalidIndex;
		}
	}
}

uint32_t find_or_insert_slot(
	const SwissFlatArena &arena, const ManifoldKey &key, uint64_t hash, bool &out_exists) noexcept {
	const uint8_t *BOIL_RESTRICT ctrl = arena.ctrl;
	const ManifoldKey *BOIL_RESTRICT keys = arena.keys;
	const uint32_t mask = arena.mask;
	const uint32_t cap = arena.capacity;
	const uint8_t h2 = h2_from_hash(hash);
	const uint8x16_t h2_vec = vdupq_n_u8(h2);

	uint32_t pos = static_cast<uint32_t>(hash) & mask;
	uint32_t step = 0u;
	uint32_t first_free = kInvalidIndex;

	for (;;) {
		const uint8x16_t group = vld1q_u8(ctrl + pos);
		uint64_t m = match_ctrl_byte_mask(group, h2_vec);
		while (m != 0ull) {
			const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(m) >> 2u);
			m &= m - 1ull;
			const uint32_t idx = (pos + lane) & mask;
			if (BOIL_LIKELY(keys[idx] == key)) {
				out_exists = true;
				return idx;
			}
		}
		if (first_free == kInvalidIndex) {
			const uint64_t free_mask = match_free_ctrl_mask(group);
			if (free_mask != 0ull) {
				const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(free_mask) >> 2u);
				first_free = (pos + lane) & mask;
			}
		}
		if (BOIL_LIKELY(has_empty_ctrl(group))) {
			out_exists = false;
			return first_free;
		}
		step += kGroupWidth;
		pos = (pos + step) & mask;
		if (BOIL_UNLIKELY(step >= cap)) {
			out_exists = false;
			return first_free;
		}
	}
}

void insert_unique_unchecked(
	SwissFlatArena &arena, const ManifoldKey &key, uint64_t hash, const CachedManifold &value) noexcept {
	uint8_t *BOIL_RESTRICT ctrl = arena.ctrl;
	const uint32_t mask = arena.mask;
	const uint32_t cap = arena.capacity;
	const uint8_t h2 = h2_from_hash(hash);

	uint32_t pos = static_cast<uint32_t>(hash) & mask;
	uint32_t step = 0u;
	for (;;) {
		const uint8x16_t group = vld1q_u8(ctrl + pos);
		const uint64_t free_mask = match_free_ctrl_mask(group);
		if (BOIL_LIKELY(free_mask != 0ull)) {
			const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(free_mask) >> 2u);
			const uint32_t dst = (pos + lane) & mask;
			if (ctrl[dst] == kCtrlDeleted) {
				--arena.tombstones;
			}
			set_ctrl_mirrored(ctrl, mask, dst, h2);
			arena.keys[dst] = key;
			arena.values[dst] = value;
			++arena.count;
			return;
		}
		step += kGroupWidth;
		pos = (pos + step) & mask;
		if (BOIL_UNLIKELY(step >= cap)) {
			return;
		}
	}
}

ErrorCode rehash_into(
	const SwissFlatArena &src,
	SwissFlatArena &dst,
	uint32_t filter_gen,
	bool use_gen_filter) noexcept {
	if (dst.capacity < kMinTableCapacity) {
		return ErrorCode::InvalidArgument;
	}
	std::memset(dst.ctrl, static_cast<int>(kCtrlEmpty), static_cast<std::size_t>(dst.capacity) + kGroupWidth);
	dst.count = 0u;
	dst.tombstones = 0u;

	if (src.capacity == 0u || src.count == 0u) {
		return ErrorCode::Ok;
	}

	const uint8_t *BOIL_RESTRICT src_ctrl = src.ctrl;
	const ManifoldKey *BOIL_RESTRICT src_keys = src.keys;
	const CachedManifold *BOIL_RESTRICT src_vals = src.values;
	for (uint32_t base = 0u; base < src.capacity; base += kGroupWidth) {
		uint64_t occ = match_occupied_ctrl_mask(vld1q_u8(src_ctrl + base));
		while (occ != 0ull) {
			const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(occ) >> 2u);
			occ &= occ - 1ull;
			const uint32_t idx = base + lane;
			if (use_gen_filter && src_vals[idx].write_gen != filter_gen) {
				continue;
			}
			const ManifoldKey &k = src_keys[idx];
			insert_unique_unchecked(dst, k, ManifoldKey::hash(k), src_vals[idx]);
		}
	}
	return ErrorCode::Ok;
}

CachedManifold build_cached_manifold_fast(
	const ContactManifold &manifold,
	const math::SimdVec3 &origin_shift,
	uint32_t count,
	bool swapped,
	uint8_t persisted,
	uint32_t write_gen,
	const CachedManifold *prev) noexcept {
	CachedManifold entry{};
	entry.point_count = count;
	entry.normal = swapped ? -manifold.normal : manifold.normal;
	entry.persisted = persisted;
	entry.write_gen = write_gen;

	float sum_t1 = 0.0f;
	float sum_t2 = 0.0f;
	for (uint32_t i = 0u; i < count; ++i) {
		const ContactPoint &pt = manifold.points[i];
		const math::SimdVec3 la = pt.local_a + origin_shift;
		const math::SimdVec3 lb = pt.local_b + origin_shift;
		entry.local_a[i] = swapped ? lb : la;
		entry.local_b[i] = swapped ? la : lb;
		entry.normal_impulse[i] = pt.normal_impulse;
		// For -n, (-n).perpendicular() == -t1 and cross(-n, -t1) == +t2, so canonicalizing
		// per-point tangent components negates only tangent2_impulse.
		entry.tangent1_impulse[i] = pt.tangent1_impulse;
		entry.tangent2_impulse[i] = swapped ? -pt.tangent2_impulse : pt.tangent2_impulse;
		entry.feature_ids[i] = pt.feature_id;
		sum_t1 += pt.tangent1_impulse;
		sum_t2 += pt.tangent2_impulse;
	}

	const bool has_friction = (sum_t1 != 0.0f || sum_t2 != 0.0f);
	if (prev != nullptr && prev->has_tangent1 != 0u) {
		const math::SimdVec3 n_m = ensure_unit_normal(manifold.normal);
		const math::SimdVec3 prev_n = ensure_unit_normal(swapped ? -prev->normal : prev->normal);
		const math::SimdVec3 prev_t1 = swapped ? -prev->tangent1 : prev->tangent1;
		if (same_solver_basis_fast(prev_n, n_m) &&
		    math::SimdVec3::dot(prev_n, n_m) > kPersistNormalMatchCos &&
		    std::abs(math::SimdVec3::dot(n_m, prev_t1)) < kPersistOrthoTol) {
			// Steady-state resting contact: 0x build_tangent_basis, 0x sqrt, 0x div, zero drift.
			entry.tangent1 = prev->tangent1;
			entry.has_tangent1 = 1u;
			if (has_friction) {
				const math::SimdVec3 t2_m = math::SimdVec3::cross(n_m, prev_t1);
				const math::SimdVec3 mt = prev_t1 * sum_t1 + t2_m * sum_t2;
				entry.total_tangent_impulse = swapped ? -mt : mt;
			}
			return entry;
		}
	}

	if (!has_friction) {
		entry.has_tangent1 = 0u;
		return entry;
	}

	const math::SimdVec3 n_m = ensure_unit_normal(manifold.normal);
	math::SimdVec3 t1_m = math::SimdVec3::unit_x();
	math::SimdVec3 t2_m = math::SimdVec3::unit_z();
	build_tangent_basis_solver(n_m, t1_m, t2_m);
	entry.tangent1 = swapped ? -t1_m : t1_m;
	entry.has_tangent1 = 1u;
	const math::SimdVec3 mt = t1_m * sum_t1 + t2_m * sum_t2;
	entry.total_tangent_impulse = swapped ? -mt : mt;
	return entry;
}

void warm_start_tangent_fast(
	const CachedManifold &cached,
	ContactManifold &io_manifold,
	uint32_t count,
	uint32_t cached_count,
	bool swapped,
	uint8_t matched_mask,
	uint32_t matched_count,
	const uint8_t matched_old[ContactManifold::kMaxPoints]) noexcept {
	const math::SimdVec3 new_n = ensure_unit_normal(io_manifold.normal);
	const math::SimdVec3 old_n = ensure_unit_normal(swapped ? -cached.normal : cached.normal);
	const bool same_basis = same_solver_basis_fast(old_n, new_n);

	if (same_basis && matched_count == cached_count && matched_count == count) {
		// Steady-state fast path: 0x build_tangent_basis, 0x sqrt, 0x div.
		for (uint32_t i = 0u; i < count; ++i) {
			const uint8_t old_j = matched_old[i];
			io_manifold.points[i].tangent1_impulse = cached.tangent1_impulse[old_j];
			io_manifold.points[i].tangent2_impulse = swapped
				? -cached.tangent2_impulse[old_j]
				: cached.tangent2_impulse[old_j];
		}
		return;
	}

	const math::SimdVec3 world_tangent =
		swapped ? -cached.total_tangent_impulse : cached.total_tangent_impulse;
	if (world_tangent.length_sq() == 0.0f) {
		for (uint32_t i = 0u; i < count; ++i) {
			if ((matched_mask & static_cast<uint8_t>(1u << i)) != 0u) {
				io_manifold.points[i].tangent1_impulse = 0.0f;
				io_manifold.points[i].tangent2_impulse = 0.0f;
			}
		}
		return;
	}

	// Never rebuild old_t1/old_t2: cached.total_tangent_impulse is already a 3D world-space vector.
	math::SimdVec3 new_t1 = math::SimdVec3::unit_x();
	math::SimdVec3 new_t2 = math::SimdVec3::unit_z();
	if (same_basis && cached.has_tangent1 != 0u) {
		const math::SimdVec3 old_world_t1 = swapped ? -cached.tangent1 : cached.tangent1;
		if (std::abs(math::SimdVec3::dot(new_n, old_world_t1)) < kOrthoTol) {
			new_t1 = old_world_t1;
			new_t2 = math::SimdVec3::cross(new_n, new_t1);
		} else {
			build_tangent_basis_solver(new_n, new_t1, new_t2);
		}
	} else {
		build_tangent_basis_solver(new_n, new_t1, new_t2);
	}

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

bool key_less(const ManifoldKey &a, const ManifoldKey &b) noexcept {
	if (a.slot_a != b.slot_a) return a.slot_a < b.slot_a;
	if (a.slot_b != b.slot_b) return a.slot_b < b.slot_b;
	if (a.sub_a.bits != b.sub_a.bits) return a.sub_a.bits < b.sub_a.bits;
	return a.sub_b.bits < b.sub_b.bits;
}

uint32_t count_live(const SwissFlatArena &arena, uint32_t filter_gen, bool use_gen_filter) noexcept {
	if (arena.capacity == 0u || arena.count == 0u) return 0u;
	if (!use_gen_filter) return arena.count;
	uint32_t total = 0u;
	const uint8_t *BOIL_RESTRICT ctrl = arena.ctrl;
	const CachedManifold *BOIL_RESTRICT vals = arena.values;
	for (uint32_t base = 0u; base < arena.capacity; base += kGroupWidth) {
		uint64_t occ = match_occupied_ctrl_mask(vld1q_u8(ctrl + base));
		while (occ != 0ull) {
			const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(occ) >> 2u);
			occ &= occ - 1ull;
			if (vals[base + lane].write_gen == filter_gen) ++total;
		}
	}
	return total;
}

uint32_t count_shard(
	const SwissFlatArena &arena, uint32_t shard_idx, uint32_t shard_shift,
	uint32_t shard_mask, uint32_t filter_gen, bool use_gen_filter) noexcept {
	if (arena.capacity == 0u || arena.count == 0u) return 0u;
	uint32_t total = 0u;
	const uint8_t *BOIL_RESTRICT ctrl = arena.ctrl;
	const ManifoldKey *BOIL_RESTRICT keys = arena.keys;
	const CachedManifold *BOIL_RESTRICT vals = arena.values;
	for (uint32_t base = 0u; base < arena.capacity; base += kGroupWidth) {
		uint64_t occ = match_occupied_ctrl_mask(vld1q_u8(ctrl + base));
		while (occ != 0ull) {
			const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(occ) >> 2u);
			occ &= occ - 1ull;
			const uint32_t idx = base + lane;
			if (use_gen_filter && vals[idx].write_gen != filter_gen) continue;
			if (static_cast<uint32_t>((ManifoldKey::hash(keys[idx]) >> shard_shift) & shard_mask) == shard_idx) ++total;
		}
	}
	return total;
}

void invalidate_slot(SwissFlatArena &arena, uint32_t body_slot, bool clear_gen) noexcept {
	if (arena.capacity == 0u || arena.count == 0u) return;
	uint8_t *BOIL_RESTRICT ctrl = arena.ctrl;
	const ManifoldKey *BOIL_RESTRICT keys = arena.keys;
	CachedManifold *BOIL_RESTRICT vals = arena.values;
	const uint32_t mask = arena.mask;
	for (uint32_t base = 0u; base < arena.capacity; base += kGroupWidth) {
		uint64_t occ = match_occupied_ctrl_mask(vld1q_u8(ctrl + base));
		while (occ != 0ull) {
			const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(occ) >> 2u);
			occ &= occ - 1ull;
			const uint32_t idx = base + lane;
			if (keys[idx].slot_a == body_slot || keys[idx].slot_b == body_slot) {
				set_ctrl_mirrored(ctrl, mask, idx, kCtrlDeleted);
				if (clear_gen) vals[idx].write_gen = 0u;
				--arena.count;
				++arena.tombstones;
			}
		}
	}
}

uint32_t invalidate_slot_in_bounds(
	SwissFlatArena &arena,
	uint32_t body_slot,
	const SpaceBounds &region,
	std::span<const matter::SpacePos> body_positions,
	bool clear_gen) noexcept {
	if (arena.capacity == 0u || arena.count == 0u || !region.is_valid()) return 0u;
	uint8_t *BOIL_RESTRICT ctrl = arena.ctrl;
	const ManifoldKey *BOIL_RESTRICT keys = arena.keys;
	CachedManifold *BOIL_RESTRICT vals = arena.values;
	const uint32_t mask = arena.mask;
	const bool have_pos = !body_positions.empty();
	uint32_t removed = 0u;
	for (uint32_t base = 0u; base < arena.capacity; base += kGroupWidth) {
		uint64_t occ = match_occupied_ctrl_mask(vld1q_u8(ctrl + base));
		while (occ != 0ull) {
			const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(occ) >> 2u);
			occ &= occ - 1ull;
			const uint32_t idx = base + lane;
			const ManifoldKey &k = keys[idx];
			if (k.slot_a != body_slot && k.slot_b != body_slot) continue;
			const CachedManifold &v = vals[idx];
			const uint32_t pc = std::min(v.point_count, ContactManifold::kMaxPoints);
			bool hit = (pc == 0u);
			if (!hit) {
				if (have_pos && k.slot_a >= body_positions.size()) {
					hit = true;
				} else {
					const matter::SpacePos origin = have_pos ? body_positions[k.slot_a] : matter::SpacePos::origin();
					for (uint32_t p = 0u; p < pc; ++p) {
						const matter::SpacePos wa = origin.translated(math::SimdDVec3::from_vec3f(v.local_a[p]));
						const matter::SpacePos wb = origin.translated(math::SimdDVec3::from_vec3f(v.local_b[p]));
						if (region.contains_point(wa) || region.contains_point(wb)) {
							hit = true;
							break;
						}
					}
				}
			}
			if (hit) {
				set_ctrl_mirrored(ctrl, mask, idx, kCtrlDeleted);
				if (clear_gen) vals[idx].write_gen = 0u;
				--arena.count;
				++arena.tombstones;
				++removed;
			}
		}
	}
	return removed;
}

ErrorCode upsert_entry(
	SwissFlatArena &arena, const ManifoldKey &key, uint64_t hash,
	const CachedManifold &value, uint32_t *out_slot, bool *out_inserted) noexcept {
	bool exists = false;
	const uint32_t dst = find_or_insert_slot(arena, key, hash, exists);
	if (BOIL_UNLIKELY(dst == kInvalidIndex)) return ErrorCode::OutOfCapacity;
	if (!exists) {
		if (arena.ctrl[dst] == kCtrlDeleted) --arena.tombstones;
		set_ctrl_mirrored(arena.ctrl, arena.mask, dst, h2_from_hash(hash));
		arena.keys[dst] = key;
		++arena.count;
	}
	arena.values[dst] = value;
	if (out_slot != nullptr) *out_slot = dst;
	if (out_inserted != nullptr) *out_inserted = !exists;
	return ErrorCode::Ok;
}

ErrorCode remap_arena(
	SwissFlatArena &arena, uint32_t old_slot, uint32_t new_slot,
	uint32_t filter_gen, bool use_gen_filter) noexcept {
	if (arena.capacity == 0u || arena.count == 0u) return ErrorCode::Ok;
	core::AlignedBuffer<ManifoldKey, BOIL_SIMD_ALIGN> moved_keys;
	core::AlignedBuffer<CachedManifold, BOIL_SIMD_ALIGN> moved_values;
	const uint8_t *BOIL_RESTRICT ctrl = arena.ctrl;
	const ManifoldKey *BOIL_RESTRICT keys = arena.keys;
	const CachedManifold *BOIL_RESTRICT vals = arena.values;
	for (uint32_t base = 0u; base < arena.capacity; base += kGroupWidth) {
		uint64_t occ = match_occupied_ctrl_mask(vld1q_u8(ctrl + base));
		while (occ != 0ull) {
			const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(occ) >> 2u);
			occ &= occ - 1ull;
			const uint32_t idx = base + lane;
			if (use_gen_filter && vals[idx].write_gen != filter_gen) continue;
			const ManifoldKey &k = keys[idx];
			if (k.slot_a != old_slot && k.slot_b != old_slot) continue;
			const uint32_t raw_a = (k.slot_a == old_slot) ? new_slot : k.slot_a;
			const uint32_t raw_b = (k.slot_b == old_slot) ? new_slot : k.slot_b;
			const bool swapped = ManifoldKey::needs_swap(raw_a, raw_b, k.sub_a, k.sub_b);
			const ManifoldKey nk = swapped
				? ManifoldKey{raw_b, raw_a, k.sub_b, k.sub_a}
				: ManifoldKey{raw_a, raw_b, k.sub_a, k.sub_b};
			CachedManifold nv = vals[idx];
			if (swapped) {
				const uint32_t pc = std::min(nv.point_count, ContactManifold::kMaxPoints);
				for (uint32_t p = 0u; p < pc; ++p) {
					std::swap(nv.local_a[p], nv.local_b[p]);
					nv.tangent2_impulse[p] = -nv.tangent2_impulse[p];
				}
				nv.normal = -nv.normal;
				nv.tangent1 = -nv.tangent1;
				nv.total_tangent_impulse = -nv.total_tangent_impulse;
			}
			if (const ErrorCode err = moved_keys.try_push_back(nk); err != ErrorCode::Ok) return err;
			if (const ErrorCode err = moved_values.try_push_back(nv); err != ErrorCode::Ok) {
				moved_keys.pop_back();
				return err;
			}
		}
	}
	if (moved_keys.empty()) return ErrorCode::Ok;
	invalidate_slot(arena, old_slot, use_gen_filter);
	const uint64_t live_after = static_cast<uint64_t>(arena.count) + moved_keys.size();
	if (live_after * 4ull > static_cast<uint64_t>(arena.capacity) * 3ull ||
	    (static_cast<uint64_t>(arena.count) + arena.tombstones + moved_keys.size()) * 4ull >
	        static_cast<uint64_t>(arena.capacity) * 3ull) {
		SwissFlatArena next_arena{};
		if (const ErrorCode err = allocate(next_arena, compute_flat_arena_capacity(static_cast<uint32_t>(live_after))); err != ErrorCode::Ok) return err;
		(void)rehash_into(arena, next_arena, filter_gen, use_gen_filter);
		release(arena);
		arena = next_arena;
	}
	for (std::size_t i = 0u; i < moved_keys.size(); ++i) {
		const ErrorCode err = upsert_entry(arena, moved_keys[i], ManifoldKey::hash(moved_keys[i]), moved_values[i], nullptr, nullptr);
		if (err != ErrorCode::Ok) return err;
	}
	return ErrorCode::Ok;
}

void export_entries(
	const SwissFlatArena &arena, core::AlignedBuffer<SerializedManifoldEntry> &out) noexcept {
	out.clear();
	if (arena.count == 0u || out.try_reserve(arena.count) != ErrorCode::Ok) return;
	const uint8_t *BOIL_RESTRICT ctrl = arena.ctrl;
	const ManifoldKey *BOIL_RESTRICT keys = arena.keys;
	const CachedManifold *BOIL_RESTRICT vals = arena.values;
	for (uint32_t base = 0u; base < arena.capacity; base += kGroupWidth) {
		uint64_t occ = match_occupied_ctrl_mask(vld1q_u8(ctrl + base));
		while (occ != 0ull) {
			const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(occ) >> 2u);
			occ &= occ - 1ull;
			const uint32_t idx = base + lane;
			(void)out.try_push_back(SerializedManifoldEntry{keys[idx], vals[idx]});
		}
	}
	if (out.size() > 1u) {
		std::sort(out.begin(), out.end(), [](const SerializedManifoldEntry &a, const SerializedManifoldEntry &b) noexcept {
			return key_less(a.key, b.key);
		});
	}
}

} // namespace boil::spatial::swiss

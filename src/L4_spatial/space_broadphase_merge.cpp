// Boil Physics Engine — Layer 4 Broadphase Pair Merge & Dynamic Radix Sort Helpers
// SPDX-License-Identifier: MIT

#include "L4_spatial/space_broadphase_merge.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <utility>

namespace boil::spatial::bp_detail {

namespace {

[[nodiscard]] BOIL_FORCE_INLINE uint64_t pair_key(const BroadPhasePair &p) noexcept {
	return (static_cast<uint64_t>(p.slot_a) << 32u) | static_cast<uint64_t>(p.slot_b);
}

} // namespace

void loser_tree_merge_pairs(
	std::span<const core::AlignedBuffer<BroadPhasePair>> chunks,
	uint32_t non_empty,
	BroadPhasePair *dst) noexcept {
	constexpr uint32_t kMaxWays = 256u;
	constexpr uint64_t kSentinel = std::numeric_limits<uint64_t>::max();
	const uint32_t m = std::max(2u, static_cast<uint32_t>(std::bit_ceil(non_empty)));

	const BroadPhasePair *ptrs[kMaxWays] = {};
	uint32_t rem[kMaxWays] = {};
	uint64_t cur_key[kMaxWays] = {};
	uint32_t k = 0u;
	for (const auto &ch : chunks) {
		if (!ch.empty()) {
			ptrs[k] = ch.data();
			rem[k] = static_cast<uint32_t>(ch.size());
			cur_key[k] = pair_key(ptrs[k][0u]);
			++k;
		}
	}
	for (uint32_t i = k; i < m; ++i) {
		cur_key[i] = kSentinel;
	}

	uint64_t loser_key[kMaxWays];
	uint32_t loser_id[kMaxWays];
	uint32_t winner_of[kMaxWays * 2u];
	for (uint32_t i = 0u; i < m; ++i) {
		winner_of[m + i] = i;
	}
	for (uint32_t node = m - 1u; node > 0u; --node) {
		const uint32_t l = winner_of[node * 2u];
		const uint32_t r = winner_of[node * 2u + 1u];
		if (cur_key[l] <= cur_key[r]) {
			winner_of[node] = l;
			loser_key[node] = cur_key[r];
			loser_id[node] = r;
		} else {
			winner_of[node] = r;
			loser_key[node] = cur_key[l];
			loser_id[node] = l;
		}
	}
	uint32_t win_id = winner_of[1u];
	uint64_t win_key = cur_key[win_id];

	auto replay_loser = [&](uint32_t id, uint64_t key) noexcept {
		for (uint32_t node = (m + id) >> 1u; node > 0u; node >>= 1u) {
			const uint64_t lk = loser_key[node];
			if (key > lk) {
				loser_key[node] = key;
				const uint32_t lid = loser_id[node];
				loser_id[node] = id;
				key = lk;
				id = lid;
			}
		}
		win_key = key;
		win_id = id;
	};

	std::size_t w = 0u;
	while (win_key != kSentinel) {
		const BroadPhasePair *src = ptrs[win_id];
		dst[w++] = *src;
		if (--rem[win_id] > 0u) {
			++src;
			ptrs[win_id] = src;
			replay_loser(win_id, pair_key(*src));
		} else {
			replay_loser(win_id, kSentinel);
		}
	}
}

bool counting_sort_pairs_by_slot_a(
	std::span<const core::AlignedBuffer<BroadPhasePair>> chunks,
	uint32_t body_slot_count,
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> &counts_buf,
	BroadPhasePair *dst) noexcept {
	const uint32_t num_buckets = body_slot_count + 1u;
	if (counts_buf.try_resize(num_buckets) != ErrorCode::Ok) {
		return false;
	}
	uint32_t *counts = counts_buf.data();
	std::fill_n(counts, num_buckets, 0u);
	for (const auto &ch : chunks) {
		for (const BroadPhasePair &p : ch) {
			++counts[p.slot_a];
		}
	}
	uint32_t sum = 0u;
	for (uint32_t s = 0u; s < body_slot_count; ++s) {
		const uint32_t c = counts[s];
		counts[s] = sum;
		sum += c;
	}
	counts[body_slot_count] = sum;
	for (const auto &ch : chunks) {
		for (const BroadPhasePair &p : ch) {
			dst[counts[p.slot_a]++] = p;
		}
	}
	uint32_t start = 0u;
	for (uint32_t s = 0u; s < body_slot_count; ++s) {
		const uint32_t end = counts[s];
		const uint32_t len = end - start;
		if (len == 2u) {
			if (dst[start + 1u].slot_b < dst[start].slot_b) std::swap(dst[start], dst[start + 1u]);
		} else if (len > 2u && len <= 24u) {
			for (uint32_t i = start + 1u; i < end; ++i) {
				const BroadPhasePair key = dst[i];
				uint32_t j = i;
				while (j > start && key.slot_b < dst[j - 1u].slot_b) {
					dst[j] = dst[j - 1u];
					--j;
				}
				dst[j] = key;
			}
		} else if (len > 24u) {
			std::sort(dst + start, dst + end, [](const BroadPhasePair &a, const BroadPhasePair &b) noexcept {
				return a.slot_b < b.slot_b;
			});
		}
		start = end;
	}
	return true;
}

namespace {

void run_radix_u64_8bit(
	uint64_t *&src,
	uint64_t *&dst,
	std::size_t total,
	uint32_t num_passes,
	uint32_t (&hist)[8][256]) noexcept {
	for (uint32_t p = 0u; p < num_passes; ++p) {
		uint32_t *h = hist[p];
		uint32_t sum = 0u;
		bool skip = false;
		for (uint32_t b = 0u; b < 256u; ++b) {
			const uint32_t c = h[b];
			if (c == total) {
				skip = true;
				break;
			}
			h[b] = sum;
			sum += c;
		}
		if (skip) {
			continue;
		}
		const uint32_t shift = p * 8u;
		for (std::size_t i = 0u; i < total; ++i) {
			const uint64_t key = src[i];
			dst[h[(key >> shift) & 0xFFu]++] = key;
		}
		std::swap(src, dst);
	}
}

} // namespace

bool radix_sort_pairs_from_chunks(
	std::span<const core::AlignedBuffer<BroadPhasePair>> chunks,
	std::size_t total,
	uint32_t max_slot,
	core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> &scratch_a,
	core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> &scratch_b,
	BroadPhasePair *dst_pairs) noexcept {
	if (total == 0u) return true;
	const uint32_t w = std::max(1u, static_cast<uint32_t>(std::bit_width(max_slot)));
	if (w > 20u) return false;
	const uint32_t num_passes = (w * 2u + 7u) / 8u;
	if (scratch_a.try_resize(total) != ErrorCode::Ok ||
	    scratch_b.try_resize(total) != ErrorCode::Ok) {
		return false;
	}
	uint64_t *src = scratch_a.data();
	uint64_t *dst = scratch_b.data();
	uint32_t hist[8][256] = {};
	std::size_t idx = 0u;
	for (const auto &ch : chunks) {
		for (const BroadPhasePair &p : ch) {
			const uint64_t key = (static_cast<uint64_t>(p.slot_a) << w) | static_cast<uint64_t>(p.slot_b);
			src[idx++] = key;
			for (uint32_t pass = 0u; pass < num_passes; ++pass) {
				++hist[pass][(key >> (pass * 8u)) & 0xFFu];
			}
		}
	}
	run_radix_u64_8bit(src, dst, total, num_passes, hist);
	const uint64_t low_mask = (1ull << w) - 1ull;
	for (std::size_t i = 0u; i < total; ++i) {
		const uint64_t key = src[i];
		dst_pairs[i] = BroadPhasePair{
			static_cast<uint32_t>(key >> w),
			static_cast<uint32_t>(key & low_mask),
		};
	}
	return true;
}

bool radix_sort_pairs_dynamic(
	BroadPhasePair *io_pairs,
	std::size_t total,
	uint32_t max_slot,
	core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> &scratch_a,
	core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> &scratch_b) noexcept {
	if (total <= 1u) return true;
	if (total <= 256u) {
		std::sort(io_pairs, io_pairs + total, [](const BroadPhasePair &a, const BroadPhasePair &b) noexcept {
			return pair_key(a) < pair_key(b);
		});
		return true;
	}
	const uint32_t w = std::max(1u, static_cast<uint32_t>(std::bit_width(max_slot)));
	const uint32_t key_bits = w * 2u;
	if (key_bits > 64u) return false;
	const uint32_t num_passes = (key_bits + 7u) / 8u;
	if (scratch_a.try_resize(total) != ErrorCode::Ok ||
	    scratch_b.try_resize(total) != ErrorCode::Ok) {
		return false;
	}
	uint64_t *src = scratch_a.data();
	uint64_t *dst = scratch_b.data();
	const uint64_t low_mask = (w >= 64u) ? ~0ull : ((1ull << w) - 1ull);
	uint32_t hist[8][256] = {};
	for (std::size_t i = 0u; i < total; ++i) {
		const uint64_t key = (static_cast<uint64_t>(io_pairs[i].slot_a) << w) | static_cast<uint64_t>(io_pairs[i].slot_b);
		src[i] = key;
		for (uint32_t p = 0u; p < num_passes; ++p) {
			++hist[p][(key >> (p * 8u)) & 0xFFu];
		}
	}
	run_radix_u64_8bit(src, dst, total, num_passes, hist);
	for (std::size_t i = 0u; i < total; ++i) {
		const uint64_t key = src[i];
		io_pairs[i] = BroadPhasePair{
			static_cast<uint32_t>(key >> w),
			static_cast<uint32_t>(key & low_mask),
		};
	}
	return true;
}

} // namespace boil::spatial::bp_detail

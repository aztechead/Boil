// Boil Physics Engine — Layer 2 Sparse SdfVolume Lossless S2 Checkpoint Codec
// SPDX-License-Identifier: MIT

#include "L2_geometry/sdf_checkpoint.hpp"
#include "L0_core/xxh3.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

namespace boil::geom {
namespace {

constexpr int32_t kSubShapeBias = 1 << 20;
constexpr uint32_t kSubShapeMask = (1u << 21u) - 1u;
constexpr uint32_t kBrickVoxels = SdfVolume::kBrickVoxels;
constexpr uint64_t kMaxMorton63 = (1ull << 63u) - 1ull;
constexpr uint32_t kClampMaskBreakEven = 32u;

// Strict tag separation (Proto B): uniform 0x00..0x02 vs mixed 0x10..0x11.
constexpr uint8_t kTagUniformEmpty = 0x00u;
constexpr uint8_t kTagUniformSolid = 0x01u;
constexpr uint8_t kTagUniformUnloaded = 0x02u;
constexpr uint8_t kTagMixedRawF32 = 0x10u;
constexpr uint8_t kTagMixedClampedMaskF32 = 0x11u;

constexpr uint8_t kFlagHasDomainBounds = 0x01u;
constexpr std::size_t kChecksumOffset = 8u;

[[nodiscard]] inline uint64_t split_by_3_21(uint32_t a) noexcept {
	uint64_t x = static_cast<uint64_t>(a & kSubShapeMask);
	x = (x | (x << 32u)) & 0x001F00000000FFFFull;
	x = (x | (x << 16u)) & 0x001F0000FF0000FFull;
	x = (x | (x << 8u))  & 0x100F00F00F00F00Full;
	x = (x | (x << 4u))  & 0x10C30C30C30C30C3ull;
	x = (x | (x << 2u))  & 0x1249249249249249ull;
	return x;
}

[[nodiscard]] inline uint32_t compact_by_3_21(uint64_t x) noexcept {
	x &= 0x1249249249249249ull;
	x = (x ^ (x >> 2u))  & 0x10C30C30C30C30C3ull;
	x = (x ^ (x >> 4u))  & 0x100F00F00F00F00Full;
	x = (x ^ (x >> 8u))  & 0x001F0000FF0000FFull;
	x = (x ^ (x >> 16u)) & 0x001F00000000FFFFull;
	x = (x ^ (x >> 32u)) & 0x00000000001FFFFFull;
	return static_cast<uint32_t>(x);
}

[[nodiscard]] inline bool coord_in_morton_range(const BrickCoord &c) noexcept {
	constexpr int32_t kMin = -kSubShapeBias;
	constexpr int32_t kMax = kSubShapeBias - 1;
	return c.x >= kMin && c.x <= kMax && c.y >= kMin && c.y <= kMax && c.z >= kMin && c.z <= kMax;
}

[[nodiscard]] inline uint64_t encode_morton63(const BrickCoord &c) noexcept {
	return split_by_3_21(static_cast<uint32_t>(c.x + kSubShapeBias)) |
	       (split_by_3_21(static_cast<uint32_t>(c.y + kSubShapeBias)) << 1u) |
	       (split_by_3_21(static_cast<uint32_t>(c.z + kSubShapeBias)) << 2u);
}

[[nodiscard]] inline BrickCoord decode_morton63(uint64_t k) noexcept {
	return BrickCoord{
		static_cast<int32_t>(compact_by_3_21(k)) - kSubShapeBias,
		static_cast<int32_t>(compact_by_3_21(k >> 1u)) - kSubShapeBias,
		static_cast<int32_t>(compact_by_3_21(k >> 2u)) - kSubShapeBias,
	};
}

[[nodiscard]] inline uint64_t hash_brick(const BrickCoord &c) noexcept {
	uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(c.x)) * 0x9E3779B97F4A7C15ull;
	h ^= static_cast<uint64_t>(static_cast<uint32_t>(c.y)) * 0xBF58476D1CE4E5B9ull;
	h ^= static_cast<uint64_t>(static_cast<uint32_t>(c.z)) * 0x94D049BB133111EBull;
	h ^= h >> 30u; h *= 0xBF58476D1CE4E5B9ull;
	h ^= h >> 27u; h *= 0x94D049BB133111EBull;
	return h ^ (h >> 31u);
}

[[nodiscard]] inline uint64_t uleb128_size(uint64_t v) noexcept {
	uint64_t n = 1u;
	while (v >= 0x80u) { v >>= 7u; ++n; }
	return n;
}

[[nodiscard]] inline bool compute_slot_capacity(uint64_t occ_count, std::size_t &out_cap) noexcept {
	if (occ_count > (std::numeric_limits<uint64_t>::max() / 5u)) return false;
	const uint64_t needed = occ_count * 5u;
	uint64_t cap = 64u;
	while (needed > cap * 3u) {
		if (cap > (std::numeric_limits<uint64_t>::max() / 2u)) return false;
		cap *= 2u;
	}
	if (cap > std::numeric_limits<std::size_t>::max()) return false;
	out_cap = static_cast<std::size_t>(cap);
	return true;
}

struct MortonEntry {
	uint64_t morton = 0u;
	uint32_t slot_index = 0u;
};

struct BufWriter {
	uint8_t *dst = nullptr;
	std::size_t cap = 0u;
	std::size_t pos = 0u;
	bool ok = true;

	void put(const void *src, std::size_t n) noexcept {
		if (!ok || n > cap - pos) { ok = false; return; }
		if (n > 0u) std::memcpy(dst + pos, src, n);
		pos += n;
	}
	void u8(uint8_t v) noexcept { put(&v, 1u); }
	void u16(uint16_t v) noexcept { put(&v, 2u); }
	void u32(uint32_t v) noexcept { put(&v, 4u); }
	void u64(uint64_t v) noexcept { put(&v, 8u); }
	void f32(float v) noexcept { put(&v, 4u); }
	void uleb(uint64_t v) noexcept {
		do {
			uint8_t b = static_cast<uint8_t>(v & 0x7Fu);
			v >>= 7u;
			if (v != 0u) b |= 0x80u;
			u8(b);
		} while (v != 0u && ok);
	}
};

struct BufReader {
	const uint8_t *src = nullptr;
	std::size_t size = 0u;
	std::size_t pos = 0u;

	[[nodiscard]] std::size_t remaining() const noexcept { return size - pos; }
	[[nodiscard]] bool get(void *dst, std::size_t n) noexcept {
		if (n > size - pos) return false;
		if (n > 0u) std::memcpy(dst, src + pos, n);
		pos += n;
		return true;
	}
	[[nodiscard]] bool u8(uint8_t &v) noexcept { return get(&v, 1u); }
	[[nodiscard]] bool u16(uint16_t &v) noexcept { return get(&v, 2u); }
	[[nodiscard]] bool u32(uint32_t &v) noexcept { return get(&v, 4u); }
	[[nodiscard]] bool u64(uint64_t &v) noexcept { return get(&v, 8u); }
	[[nodiscard]] bool f32(float &v) noexcept { return get(&v, 4u); }
	[[nodiscard]] bool uleb(uint64_t &out) noexcept {
		uint64_t res = 0u;
		uint32_t shift = 0u;
		for (uint32_t i = 0u; i < 10u; ++i) {
			uint8_t b = 0u;
			if (!u8(b)) return false;
			if (i == 9u && (b & 0xFEu) != 0u) return false;
			res |= static_cast<uint64_t>(b & 0x7Fu) << shift;
			if ((b & 0x80u) == 0u) { out = res; return true; }
			shift += 7u;
		}
		return false;
	}
};

// Exact uint32_t bit-pattern clamp mask scan using NEON (never float ==).
inline void compute_clamp_masks_neon(
	const uint32_t *vals, uint32_t neg_bits, uint32_t pos_bits,
	uint64_t out_neg[8], uint64_t out_pos[8], uint32_t &out_clamped_count) noexcept {
	const uint32x4_t vn = vdupq_n_u32(neg_bits);
	const uint32x4_t vp = vdupq_n_u32(pos_bits);
	static constexpr uint32_t kW[4] = {1u, 2u, 4u, 8u};
	const uint32x4_t wbits = vld1q_u32(kW);
	uint32_t count = 0u;
	for (uint32_t w = 0u; w < 8u; ++w) {
		uint64_t nm = 0u, pm = 0u;
		const uint32_t base = w * 64u;
		for (uint32_t g = 0u; g < 16u; ++g) {
			const uint32x4_t v = vld1q_u32(vals + base + g * 4u);
			nm |= static_cast<uint64_t>(vaddvq_u32(vandq_u32(vceqq_u32(v, vn), wbits))) << (g * 4u);
			pm |= static_cast<uint64_t>(vaddvq_u32(vandq_u32(vceqq_u32(v, vp), wbits))) << (g * 4u);
		}
		out_neg[w] = nm;
		out_pos[w] = pm;
		count += static_cast<uint32_t>(std::popcount(nm) + std::popcount(pm));
	}
	out_clamped_count = count;
}

[[nodiscard]] inline bool check_finite_in_band(const uint32_t *ptr, uint32_t n, float band) noexcept {
	for (uint32_t i = 0u; i < n; ++i) {
		const float f = std::bit_cast<float>(ptr[i]);
		if (!std::isfinite(f) || f < -band || f > band) return false;
	}
	return true;
}

inline void minmax_f32_neon(const float *vals, float &out_min, float &out_max) noexcept {
	float32x4_t vmin = vld1q_f32(vals);
	float32x4_t vmax = vmin;
	for (uint32_t i = 4u; i < kBrickVoxels; i += 4u) {
		const float32x4_t v = vld1q_f32(vals + i);
		vmin = vminq_f32(vmin, v);
		vmax = vmaxq_f32(vmax, v);
	}
	out_min = vminvq_f32(vmin);
	out_max = vmaxvq_f32(vmax);
}

inline void unpack_clamped_mask_neon(
	const uint64_t neg_m[8], const uint64_t pos_m[8], uint32_t neg_bits, uint32_t pos_bits,
	uint32_t neg_pop, uint32_t pos_pop, const uint32_t *interior, uint32_t *dst) noexcept {
	const bool fill_neg = (neg_pop >= pos_pop);
	const uint32x4_t fill_vec = vdupq_n_u32(fill_neg ? neg_bits : pos_bits);
	for (uint32_t i = 0u; i < kBrickVoxels; i += 4u) {
		vst1q_u32(dst + i, fill_vec);
	}
	const uint64_t *minor_m = fill_neg ? pos_m : neg_m;
	const uint32_t minor_bits = fill_neg ? pos_bits : neg_bits;
	for (uint32_t w = 0u; w < 8u; ++w) {
		uint64_t m = minor_m[w];
		const uint32_t base = w * 64u;
		while (m != 0u) {
			const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
			dst[base + bit] = minor_bits;
			m &= m - 1u;
		}
	}
	uint32_t cur = 0u;
	for (uint32_t w = 0u; w < 8u; ++w) {
		uint64_t keep = ~(neg_m[w] | pos_m[w]);
		const uint32_t base = w * 64u;
		while (keep != 0u) {
			const uint32_t bit = static_cast<uint32_t>(std::countr_zero(keep));
			dst[base + bit] = interior[cur++];
			keep &= keep - 1u;
		}
	}
}

[[nodiscard]] inline uint8_t uniform_tag_for(OccupancyState st) noexcept {
	if (st == OccupancyState::Empty) return kTagUniformEmpty;
	if (st == OccupancyState::Solid) return kTagUniformSolid;
	return kTagUniformUnloaded;
}

[[nodiscard]] inline OccupancyState uniform_state_for_tag(uint8_t tag) noexcept {
	if (tag == kTagUniformEmpty) return OccupancyState::Empty;
	if (tag == kTagUniformSolid) return OccupancyState::Solid;
	return OccupancyState::Unloaded;
}

} // namespace

uint32_t SdfCheckpointAccess::voxel_bits(const SdfVolume &vol, const BrickCoord &c, uint32_t vi) noexcept {
	const int64_t sidx = vol.find_slot(c);
	if (sidx < 0 || vi >= kBrickVoxels) return 0u;
	const auto &s = vol.m_slots[static_cast<std::size_t>(sidx)];
	if (s.occupancy != OccupancyState::Mixed) {
		return std::bit_cast<uint32_t>(vol.uniform_distance_for(s.occupancy));
	}
	return std::bit_cast<uint32_t>(vol.m_brick_pool[s.pool_index].values[vi]);
}

bool SdfCheckpointAccess::set_voxel_bits(SdfVolume &vol, const BrickCoord &c, uint32_t vi, uint32_t bits) noexcept {
	if (!vol.is_initialized() || vi >= kBrickVoxels) return false;
	const int64_t sidx = vol.find_slot(c);
	if (sidx < 0) return false;
	auto &s = vol.m_slots[static_cast<std::size_t>(sidx)];
	if (s.occupancy != OccupancyState::Mixed) return false;
	vol.m_brick_pool[s.pool_index].values[vi] = std::bit_cast<float>(bits);
	return true;
}

uint64_t SdfCheckpointAccess::canonical_hash(const SdfVolume &vol) noexcept {
	uint64_t h = 0xCBF2'9CE4'8422'2325ull;
	auto mix = [&](const void *p, std::size_t n) noexcept {
		const auto *b = static_cast<const uint8_t *>(p);
		for (std::size_t i = 0u; i < n; ++i) { h ^= b[i]; h *= 0x0000'0100'0000'01B3ull; }
	};
	const uint64_t rev = vol.revision();
	const uint8_t has_dom = vol.m_has_domain_bounds ? 1u : 0u;
	mix(&vol.m_voxel_size, 4u); mix(&vol.m_background_value, 4u); mix(&vol.m_band, 4u);
	mix(&vol.m_origin, sizeof(vol.m_origin)); mix(&vol.m_default_material, sizeof(vol.m_default_material));
	mix(&has_dom, 1u); mix(&vol.m_domain_bounds, sizeof(vol.m_domain_bounds));
	mix(&vol.m_active_bounds, sizeof(vol.m_active_bounds)); mix(&rev, 8u);
	mix(&vol.m_occupied_slots, sizeof(vol.m_occupied_slots));
	mix(&vol.m_mixed_brick_count, sizeof(vol.m_mixed_brick_count));
	mix(&vol.m_uniform_brick_count, sizeof(vol.m_uniform_brick_count));
	mix(&vol.m_unloaded_brick_count, sizeof(vol.m_unloaded_brick_count));
	core::AlignedBuffer<MortonEntry> sorted;
	if (sorted.try_reserve(vol.m_occupied_slots) != ErrorCode::Ok) return 0u;
	for (std::size_t i = 0u; i < vol.m_slots.size(); ++i) {
		if (vol.m_slots[i].slot_state == SdfVolume::kSlotOccupied) {
			(void)sorted.try_push_back(MortonEntry{encode_morton63(vol.m_slots[i].coord), static_cast<uint32_t>(i)});
		}
	}
	std::sort(sorted.begin(), sorted.end(), [](const MortonEntry &a, const MortonEntry &b) noexcept { return a.morton < b.morton; });
	for (const MortonEntry &e : sorted.span()) {
		const auto &s = vol.m_slots[e.slot_index];
		const uint8_t st = static_cast<uint8_t>(s.occupancy);
		mix(&e.morton, 8u); mix(&st, 1u);
		if (s.occupancy == OccupancyState::Mixed) {
			mix(vol.m_brick_pool[s.pool_index].values, kBrickVoxels * 4u);
		}
	}
	return h;
}

Result<uint64_t> compute_sdf_checkpoint_bytes(const SdfVolume &vol) noexcept {
	if (!vol.is_initialized()) return ErrorCode::InvalidState;
	constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
	if (vol.m_occupied_slots > kMaxU32 || vol.m_mixed_brick_count > kMaxU32) return ErrorCode::OutOfCapacity;
	if (vol.m_occupied_slots == 0u) return static_cast<uint64_t>(kSdfCheckpointHeaderBytes);

	core::AlignedBuffer<MortonEntry> sorted;
	if (const ErrorCode err = sorted.try_reserve(vol.m_occupied_slots); err != ErrorCode::Ok) return err;
	for (std::size_t i = 0u; i < vol.m_slots.size(); ++i) {
		const auto &s = vol.m_slots[i];
		if (s.slot_state != SdfVolume::kSlotOccupied) continue;
		if (!coord_in_morton_range(s.coord)) return ErrorCode::OutOfCapacity;
		(void)sorted.try_push_back(MortonEntry{encode_morton63(s.coord), static_cast<uint32_t>(i)});
	}
	std::sort(sorted.begin(), sorted.end(),
		[](const MortonEntry &a, const MortonEntry &b) noexcept { return a.morton < b.morton; });

	const uint32_t neg_bits = std::bit_cast<uint32_t>(-vol.m_band);
	const uint32_t pos_bits = std::bit_cast<uint32_t>(vol.m_band);
	uint64_t body = 0u;
	uint64_t prev_morton = 0u;
	bool has_prev = false;
	std::size_t idx = 0u;
	while (idx < sorted.size()) {
		const uint64_t m = sorted[idx].morton;
		const auto &s = vol.m_slots[sorted[idx].slot_index];
		const uint64_t delta = has_prev ? (m - prev_morton) : m;
		if (s.occupancy != OccupancyState::Mixed) {
			uint64_t run = 1u;
			while (idx + run < sorted.size() &&
			       sorted[idx + run].morton == m + run &&
			       vol.m_slots[sorted[idx + run].slot_index].occupancy == s.occupancy) {
				++run;
			}
			body += 1u + uleb128_size(delta) + uleb128_size(run);
			prev_morton = m + (run - 1u);
			has_prev = true;
			idx += static_cast<std::size_t>(run);
			continue;
		}
		const auto *vals = reinterpret_cast<const uint32_t *>(vol.m_brick_pool[s.pool_index].values);
		uint64_t neg_m[8]{}, pos_m[8]{};
		uint32_t clamped_n = 0u;
		compute_clamp_masks_neon(vals, neg_bits, pos_bits, neg_m, pos_m, clamped_n);
		body += 1u + uleb128_size(delta);
		body += (clamped_n > kClampMaskBreakEven)
			? (128u + static_cast<uint64_t>(kBrickVoxels - clamped_n) * 4u)
			: (static_cast<uint64_t>(kBrickVoxels) * 4u);
		prev_morton = m;
		has_prev = true;
		++idx;
	}
	return static_cast<uint64_t>(kSdfCheckpointHeaderBytes) + body;
}

Result<uint64_t> write_sdf_checkpoint(const SdfVolume &vol, std::span<uint8_t> out_bytes) noexcept {
	if (!vol.is_initialized()) return ErrorCode::InvalidState;
	constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
	if (vol.m_occupied_slots > kMaxU32 || vol.m_mixed_brick_count > kMaxU32) return ErrorCode::OutOfCapacity;
	if (out_bytes.size() < kSdfCheckpointHeaderBytes) return ErrorCode::OutOfCapacity;

	core::AlignedBuffer<MortonEntry> sorted;
	if (vol.m_occupied_slots > 0u) {
		if (const ErrorCode err = sorted.try_reserve(vol.m_occupied_slots); err != ErrorCode::Ok) return err;
		for (std::size_t i = 0u; i < vol.m_slots.size(); ++i) {
			const auto &s = vol.m_slots[i];
			if (s.slot_state != SdfVolume::kSlotOccupied) continue;
			if (!coord_in_morton_range(s.coord)) return ErrorCode::OutOfCapacity;
			(void)sorted.try_push_back(MortonEntry{encode_morton63(s.coord), static_cast<uint32_t>(i)});
		}
		std::sort(sorted.begin(), sorted.end(),
			[](const MortonEntry &a, const MortonEntry &b) noexcept { return a.morton < b.morton; });
	}

	BufWriter w{out_bytes.data(), out_bytes.size(), 0u, true};
	w.u32(kSdfCheckpointMagic);
	w.u8(kSdfCheckpointCodecS2);
	w.u8(vol.m_has_domain_bounds ? kFlagHasDomainBounds : 0u);
	w.u16(0u);
	w.u64(0u); // checksum placeholder
	w.u64(vol.revision());
	w.u64(0u); // body_bytes placeholder
	w.f32(vol.m_voxel_size);
	w.f32(vol.m_background_value);
	w.f32(vol.m_origin.x()); w.f32(vol.m_origin.y()); w.f32(vol.m_origin.z());
	w.u32(vol.m_default_material);
	w.f32(vol.m_domain_bounds.min.x()); w.f32(vol.m_domain_bounds.min.y()); w.f32(vol.m_domain_bounds.min.z());
	w.f32(vol.m_domain_bounds.max.x()); w.f32(vol.m_domain_bounds.max.y()); w.f32(vol.m_domain_bounds.max.z());
	w.u32(static_cast<uint32_t>(vol.m_occupied_slots));
	w.u32(static_cast<uint32_t>(vol.m_mixed_brick_count));
	if (!w.ok || w.pos != kSdfCheckpointHeaderBytes) return ErrorCode::OutOfCapacity;

	const uint32_t neg_bits = std::bit_cast<uint32_t>(-vol.m_band);
	const uint32_t pos_bits = std::bit_cast<uint32_t>(vol.m_band);
	alignas(16) uint32_t interior[kBrickVoxels];
	uint64_t prev_morton = 0u;
	bool has_prev = false;
	std::size_t idx = 0u;
	while (idx < sorted.size() && w.ok) {
		const uint64_t m = sorted[idx].morton;
		const auto &s = vol.m_slots[sorted[idx].slot_index];
		const uint64_t delta = has_prev ? (m - prev_morton) : m;
		if (s.occupancy != OccupancyState::Mixed) {
			uint64_t run = 1u;
			while (idx + run < sorted.size() &&
			       sorted[idx + run].morton == m + run &&
			       vol.m_slots[sorted[idx + run].slot_index].occupancy == s.occupancy) {
				++run;
			}
			w.u8(uniform_tag_for(s.occupancy));
			w.uleb(delta);
			w.uleb(run);
			prev_morton = m + (run - 1u);
			has_prev = true;
			idx += static_cast<std::size_t>(run);
			continue;
		}
		const auto *vals = reinterpret_cast<const uint32_t *>(vol.m_brick_pool[s.pool_index].values);
		uint64_t neg_m[8]{}, pos_m[8]{};
		uint32_t clamped_n = 0u;
		compute_clamp_masks_neon(vals, neg_bits, pos_bits, neg_m, pos_m, clamped_n);
		if (clamped_n > kClampMaskBreakEven) {
			uint32_t out_n = 0u;
			for (uint32_t wd = 0u; wd < 8u; ++wd) {
				uint64_t keep = ~(neg_m[wd] | pos_m[wd]);
				const uint32_t base = wd * 64u;
				while (keep != 0u) {
					const uint32_t bit = static_cast<uint32_t>(std::countr_zero(keep));
					interior[out_n++] = vals[base + bit];
					keep &= keep - 1u;
				}
			}
			w.u8(kTagMixedClampedMaskF32);
			w.uleb(delta);
			w.put(neg_m, 64u);
			w.put(pos_m, 64u);
			w.put(interior, static_cast<std::size_t>(out_n) * 4u);
		} else {
			w.u8(kTagMixedRawF32);
			w.uleb(delta);
			w.put(vals, kBrickVoxels * 4u);
		}
		prev_morton = m;
		has_prev = true;
		++idx;
	}
	if (!w.ok) return ErrorCode::OutOfCapacity;

	const uint64_t body_bytes = static_cast<uint64_t>(w.pos - kSdfCheckpointHeaderBytes);
	const uint64_t csum = core::xxh3_64(out_bytes.subspan(kSdfCheckpointHeaderBytes, static_cast<std::size_t>(body_bytes)));
	std::memcpy(out_bytes.data() + kChecksumOffset, &csum, 8u);
	std::memcpy(out_bytes.data() + 24u, &body_bytes, 8u);
	return static_cast<uint64_t>(w.pos);
}

ErrorCode validate_sdf_checkpoint(std::span<const uint8_t> in_bytes, SdfCheckpointPlan &out_plan) noexcept {
	out_plan = {};
	if (in_bytes.size() < kSdfCheckpointHeaderBytes) return ErrorCode::InvalidArgument;
	BufReader r{in_bytes.data(), in_bytes.size(), 0u};

	uint32_t magic = 0u; uint8_t codec = 0u, flags = 0u; uint16_t reserved = 0u;
	float ox = 0.0f, oy = 0.0f, oz = 0.0f;
	float dminx = 0.0f, dminy = 0.0f, dminz = 0.0f, dmaxx = 0.0f, dmaxy = 0.0f, dmaxz = 0.0f;
	if (!r.u32(magic) || !r.u8(codec) || !r.u8(flags) || !r.u16(reserved) ||
	    !r.u64(out_plan.checksum) || !r.u64(out_plan.revision) || !r.u64(out_plan.body_bytes) ||
	    !r.f32(out_plan.voxel_size) || !r.f32(out_plan.background_value) ||
	    !r.f32(ox) || !r.f32(oy) || !r.f32(oz) || !r.u32(out_plan.default_material) ||
	    !r.f32(dminx) || !r.f32(dminy) || !r.f32(dminz) ||
	    !r.f32(dmaxx) || !r.f32(dmaxy) || !r.f32(dmaxz) ||
	    !r.u32(out_plan.occ_count) || !r.u32(out_plan.mix_count)) {
		return ErrorCode::InvalidArgument;
	}
	if (magic != kSdfCheckpointMagic || codec != kSdfCheckpointCodecS2 ||
	    (flags & ~kFlagHasDomainBounds) != 0u || reserved != 0u) {
		return ErrorCode::InvalidArgument;
	}
	if (out_plan.body_bytes != static_cast<uint64_t>(in_bytes.size() - kSdfCheckpointHeaderBytes)) {
		return ErrorCode::InvalidArgument;
	}
	if (!std::isfinite(out_plan.voxel_size) || out_plan.voxel_size <= 0.0f ||
	    !std::isfinite(out_plan.background_value) || std::abs(out_plan.background_value) <= 1.0e-7f ||
	    !std::isfinite(ox) || !std::isfinite(oy) || !std::isfinite(oz) ||
	    out_plan.mix_count > out_plan.occ_count) {
		return ErrorCode::InvalidArgument;
	}
	out_plan.has_domain_bounds = (flags & kFlagHasDomainBounds) != 0u;
	out_plan.band = std::abs(out_plan.background_value);
	out_plan.origin = math::SimdVec3(ox, oy, oz);
	out_plan.domain_bounds = LocalBounds{math::SimdVec3(dminx, dminy, dminz), math::SimdVec3(dmaxx, dmaxy, dmaxz)};
	if (out_plan.has_domain_bounds && (!out_plan.domain_bounds.is_valid() ||
	    !out_plan.domain_bounds.min.is_finite() || !out_plan.domain_bounds.max.is_finite())) {
		return ErrorCode::InvalidArgument;
	}
	if (!compute_slot_capacity(out_plan.occ_count, out_plan.slot_capacity)) {
		return ErrorCode::OutOfCapacity;
	}

	const std::span<const uint8_t> body = in_bytes.subspan(kSdfCheckpointHeaderBytes);
	if (core::xxh3_64(body) != out_plan.checksum) return ErrorCode::InvalidArgument;

	const OccupancyState bg_st = (out_plan.background_value < 0.0f) ? OccupancyState::Solid : OccupancyState::Empty;
	uint64_t prev_morton = 0u;
	bool has_prev = false;
	uint32_t seen_occ = 0u, seen_mix = 0u;
	alignas(16) uint32_t tmp_vals[kBrickVoxels];

	while (seen_occ < out_plan.occ_count) {
		uint8_t tag = 0u;
		uint64_t delta = 0u;
		if (!r.u8(tag) || !r.uleb(delta)) return ErrorCode::InvalidArgument;
		if (has_prev && delta == 0u) return ErrorCode::InvalidArgument;
		if (has_prev && delta > kMaxMorton63 - prev_morton) return ErrorCode::InvalidArgument;
		const uint64_t m = has_prev ? (prev_morton + delta) : delta;
		if (m > kMaxMorton63) return ErrorCode::InvalidArgument;

		if (tag <= kTagUniformUnloaded) {
			if (uniform_state_for_tag(tag) == bg_st) return ErrorCode::InvalidState;
			uint64_t run = 0u;
			if (!r.uleb(run) || run == 0u || run > out_plan.occ_count - seen_occ) return ErrorCode::InvalidArgument;
			if (run - 1u > kMaxMorton63 - m) return ErrorCode::InvalidArgument;
			prev_morton = m + (run - 1u);
			seen_occ += static_cast<uint32_t>(run);
			has_prev = true;
			continue;
		}
		if (tag == kTagMixedRawF32 || tag == kTagMixedClampedMaskF32) {
			uint32_t interior_n = kBrickVoxels;
			if (tag == kTagMixedClampedMaskF32) {
				uint64_t neg_m[8]{}, pos_m[8]{};
				if (!r.get(neg_m, 64u) || !r.get(pos_m, 64u)) return ErrorCode::InvalidArgument;
				uint32_t clamped = 0u;
				for (uint32_t w = 0u; w < 8u; ++w) {
					if ((neg_m[w] & pos_m[w]) != 0u) return ErrorCode::InvalidArgument;
					clamped += static_cast<uint32_t>(std::popcount(neg_m[w]) + std::popcount(pos_m[w]));
				}
				interior_n = kBrickVoxels - clamped;
			}
			if (!r.get(tmp_vals, static_cast<std::size_t>(interior_n) * 4u)) return ErrorCode::InvalidArgument;
			if (!check_finite_in_band(tmp_vals, interior_n, out_plan.band)) return ErrorCode::InvalidArgument;
			prev_morton = m;
			has_prev = true;
			++seen_occ;
			++seen_mix;
			continue;
		}
		return ErrorCode::InvalidArgument;
	}
	if (seen_occ != out_plan.occ_count || seen_mix != out_plan.mix_count || r.remaining() != 0u) {
		return ErrorCode::InvalidArgument;
	}
	return ErrorCode::Ok;
}

ErrorCode reserve_sdf_checkpoint(SdfVolume &vol, const SdfCheckpointPlan &plan) noexcept {
	static_assert(std::is_trivially_copyable_v<SdfVolume::HashSlot> &&
	              std::is_trivially_destructible_v<SdfVolume::HashSlot>);
	static_assert(std::is_trivially_copyable_v<SdfVolume::BrickData> &&
	              std::is_trivially_destructible_v<SdfVolume::BrickData>);
	if (vol.m_oom_inject != 0u) return ErrorCode::OutOfMemory;
	if (plan.occ_count > 0u) {
		if (const ErrorCode err = vol.m_slots.try_reserve(plan.slot_capacity); err != ErrorCode::Ok) return err;
	}
	if (plan.mix_count > 0u) {
		if (const ErrorCode err = vol.m_brick_pool.try_reserve(plan.mix_count); err != ErrorCode::Ok) return err;
	}
	return ErrorCode::Ok;
}

void apply_sdf_checkpoint(
	SdfVolume &vol, std::span<const uint8_t> in_bytes, const SdfCheckpointPlan &plan) noexcept {
	vol.m_voxel_size = plan.voxel_size;
	vol.m_inv_voxel_size = 1.0f / plan.voxel_size;
	vol.m_background_value = plan.background_value;
	vol.m_band = plan.band;
	vol.m_origin = plan.origin;
	vol.m_default_material = plan.default_material;
	vol.m_has_domain_bounds = plan.has_domain_bounds;
	vol.m_domain_bounds = plan.has_domain_bounds ? plan.domain_bounds : LocalBounds::empty();
	vol.m_active_bounds = LocalBounds::empty();
	vol.m_active_bounds_dirty = false;
	vol.m_occupied_slots = 0u;
	vol.m_tombstone_slots = 0u;
	vol.m_mixed_brick_count = 0u;
	vol.m_uniform_brick_count = 0u;
	vol.m_unloaded_brick_count = 0u;
	vol.m_free_pool_indices.clear();
	vol.m_dirty_bricks.clear();
	vol.m_needs_full_dirty_resync = (plan.occ_count > 0u);
	vol.m_revision.store(plan.revision, std::memory_order_release);

	if (plan.occ_count == 0u) {
		if (vol.m_slots.size() > 0u) std::memset(vol.m_slots.data(), 0, vol.m_slots.size() * sizeof(SdfVolume::HashSlot));
		vol.m_brick_pool.clear();
		return;
	}

	// Zero-alloc resize: capacity was guaranteed by reserve_sdf_checkpoint().
	(void)vol.m_slots.try_resize_uninitialized(plan.slot_capacity);
	std::memset(vol.m_slots.data(), 0, plan.slot_capacity * sizeof(SdfVolume::HashSlot));
	(void)vol.m_brick_pool.try_resize_uninitialized(plan.mix_count);

	const std::size_t mask = plan.slot_capacity - 1u;
	auto insert_noexcept = [&](const BrickCoord &c, OccupancyState st, uint32_t pidx, float mn, float mx) noexcept {
		std::size_t idx = static_cast<std::size_t>(hash_brick(c)) & mask;
		while (vol.m_slots[idx].slot_state == SdfVolume::kSlotOccupied) idx = (idx + 1u) & mask;
		SdfVolume::HashSlot &s = vol.m_slots[idx];
		s.coord = c; s.pool_index = pidx; s.min_val = mn; s.max_val = mx;
		s.occupancy = st; s.slot_state = SdfVolume::kSlotOccupied; s.dirty = 0u; s.pad = 0u;
		++vol.m_occupied_slots;
		if (st == OccupancyState::Mixed) ++vol.m_mixed_brick_count;
		else if (st == OccupancyState::Unloaded) ++vol.m_unloaded_brick_count;
		else ++vol.m_uniform_brick_count;
		vol.m_active_bounds.expand(vol.brick_bounds(c));
	};

	BufReader r{in_bytes.data(), in_bytes.size(), kSdfCheckpointHeaderBytes};
	const uint32_t neg_bits = std::bit_cast<uint32_t>(-plan.band);
	const uint32_t pos_bits = std::bit_cast<uint32_t>(plan.band);
	alignas(16) uint32_t interior[kBrickVoxels];
	uint64_t prev_morton = 0u;
	bool has_prev = false;
	uint32_t done = 0u, pool_cursor = 0u;

	while (done < plan.occ_count) {
		uint8_t tag = 0u; uint64_t delta = 0u;
		(void)r.u8(tag); (void)r.uleb(delta);
		const uint64_t m = has_prev ? (prev_morton + delta) : delta;
		if (tag <= kTagUniformUnloaded) {
			uint64_t run = 0u; (void)r.uleb(run);
			const OccupancyState ost = uniform_state_for_tag(tag);
			const float mn = (ost == OccupancyState::Unloaded) ? plan.band : vol.uniform_distance_for(ost);
			const float mx = (ost == OccupancyState::Unloaded) ? -plan.band : mn;
			for (uint64_t k = 0u; k < run; ++k) {
				insert_noexcept(decode_morton63(m + k), ost, kInvalidIndex, mn, mx);
			}
			prev_morton = m + (run - 1u);
			done += static_cast<uint32_t>(run);
			has_prev = true;
			continue;
		}
		const uint32_t pidx = pool_cursor++;
		auto *dv = reinterpret_cast<uint32_t *>(vol.m_brick_pool[pidx].values);
		if (tag == kTagMixedRawF32) {
			(void)r.get(dv, kBrickVoxels * 4u);
		} else {
			uint64_t neg_m[8]{}, pos_m[8]{};
			(void)r.get(neg_m, 64u);
			(void)r.get(pos_m, 64u);
			uint32_t neg_pop = 0u, pos_pop = 0u;
			for (uint32_t w = 0u; w < 8u; ++w) {
				neg_pop += static_cast<uint32_t>(std::popcount(neg_m[w]));
				pos_pop += static_cast<uint32_t>(std::popcount(pos_m[w]));
			}
			const uint32_t interior_n = kBrickVoxels - (neg_pop + pos_pop);
			(void)r.get(interior, static_cast<std::size_t>(interior_n) * 4u);
			unpack_clamped_mask_neon(neg_m, pos_m, neg_bits, pos_bits, neg_pop, pos_pop, interior, dv);
		}
		float mn = 0.0f, mx = 0.0f;
		minmax_f32_neon(vol.m_brick_pool[pidx].values, mn, mx);
		insert_noexcept(decode_morton63(m), OccupancyState::Mixed, pidx, mn, mx);
		prev_morton = m;
		has_prev = true;
		++done;
	}
}

} // namespace boil::geom

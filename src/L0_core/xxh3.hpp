// Boil Physics Engine — Layer 0 Pure-C++20 / ARM64 NEON XXH3-64 Checksum
// SPDX-License-Identifier: MIT

#pragma once

#include <arm_neon.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace boil::core {

namespace xxh3_detail {

// Canonical 192-byte default secret from the XXH3 specification (xxHash v0.8.x).
alignas(64) inline constexpr std::array<uint8_t, 192> kDefaultSecret = {
	0xb8, 0xfe, 0x6c, 0x39, 0x23, 0xa4, 0x4b, 0xbe, 0x7c, 0x01, 0x81, 0x2c, 0xf7, 0x21, 0xad, 0x1c,
	0xde, 0xd4, 0x6d, 0xe9, 0x83, 0x90, 0x97, 0xdb, 0x72, 0x40, 0xa4, 0xa4, 0xb7, 0xb3, 0x67, 0x1f,
	0xcb, 0x79, 0xe6, 0x4e, 0xcc, 0xc0, 0xe5, 0x78, 0x82, 0x5a, 0xd0, 0x7d, 0xcc, 0xff, 0x72, 0x21,
	0xb8, 0x08, 0x46, 0x74, 0xf7, 0x43, 0x24, 0x8e, 0xe0, 0x35, 0x90, 0xe6, 0x81, 0x3a, 0x26, 0x4c,
	0x3c, 0x28, 0x52, 0xbb, 0x91, 0xc3, 0x00, 0xcb, 0x88, 0xd0, 0x65, 0x8b, 0x1b, 0x53, 0x2e, 0xa3,
	0x71, 0x64, 0x48, 0x97, 0xa2, 0x0d, 0xf9, 0x4e, 0x38, 0x19, 0xef, 0x46, 0xa9, 0xde, 0xac, 0xd8,
	0xa8, 0xfa, 0x76, 0x3f, 0xe3, 0x9c, 0x34, 0x3f, 0xf9, 0xdc, 0xbb, 0xc7, 0xc7, 0x0b, 0x4f, 0x1d,
	0x8a, 0x51, 0xe0, 0x4b, 0xcd, 0xb4, 0x59, 0x31, 0xc8, 0x9f, 0x7e, 0xc9, 0xd9, 0x78, 0x73, 0x64,
	0xea, 0xc5, 0xac, 0x83, 0x34, 0xd3, 0xeb, 0xc3, 0xc5, 0x81, 0xa0, 0xff, 0xfa, 0x13, 0x63, 0xeb,
	0x17, 0x0d, 0xdd, 0x51, 0xb7, 0xf0, 0xda, 0x49, 0xd3, 0x16, 0x55, 0x26, 0x29, 0xd4, 0x68, 0x9e,
	0x2b, 0x16, 0xbe, 0x58, 0x7d, 0x47, 0xa1, 0xfc, 0x8f, 0xf8, 0xb8, 0xd1, 0x7a, 0xd0, 0x31, 0xce,
	0x45, 0xcb, 0x3a, 0x8f, 0x95, 0x16, 0x04, 0x28, 0xaf, 0xd7, 0xfb, 0xca, 0xbb, 0x4b, 0x40, 0x7e,
};

inline constexpr uint64_t kPrime32_1 = 0x9E3779B1u;
inline constexpr uint64_t kPrime32_2 = 0x85EBCA77u;
inline constexpr uint64_t kPrime32_3 = 0xC2B2AE3Du;
inline constexpr uint64_t kPrime64_1 = 0x9E3779B185EBCA87ull;
inline constexpr uint64_t kPrime64_2 = 0xC2B2AE3D27D4EB4Full;
inline constexpr uint64_t kPrime64_3 = 0x165667B19E3779F9ull;
inline constexpr uint64_t kPrime64_4 = 0x85EBCA77C2B2AE63ull;
inline constexpr uint64_t kPrime64_5 = 0x27D4EB2F165667C5ull;
inline constexpr uint64_t kPrimeMX1 = 0x165667919E3779F9ull;
inline constexpr uint64_t kPrimeMX2 = 0x9FB21C651E98DF25ull;

inline constexpr std::array<uint64_t, 8> kInitAcc = {
	kPrime32_3, kPrime64_1, kPrime64_2, kPrime64_3,
	kPrime64_4, kPrime32_2, kPrime64_5, kPrime32_1,
};

[[nodiscard]] inline uint32_t read_le32(const uint8_t *p) noexcept {
	uint32_t v = 0u;
	std::memcpy(&v, p, 4u);
	return v;
}

[[nodiscard]] inline uint64_t read_le64(const uint8_t *p) noexcept {
	uint64_t v = 0u;
	std::memcpy(&v, p, 8u);
	return v;
}

inline void write_le64(uint8_t *p, uint64_t v) noexcept {
	std::memcpy(p, &v, 8u);
}

[[nodiscard]] inline uint64_t mul128_fold64(uint64_t lhs, uint64_t rhs) noexcept {
	__extension__ using u128 = unsigned __int128;
	const u128 prod = static_cast<u128>(lhs) * static_cast<u128>(rhs);
	return static_cast<uint64_t>(prod) ^ static_cast<uint64_t>(prod >> 64u);
}

[[nodiscard]] inline uint64_t xxh64_avalanche(uint64_t h) noexcept {
	h ^= h >> 33u;
	h *= kPrime64_2;
	h ^= h >> 29u;
	h *= kPrime64_3;
	return h ^ (h >> 32u);
}

[[nodiscard]] inline uint64_t xxh3_avalanche(uint64_t h) noexcept {
	h ^= h >> 37u;
	h *= kPrimeMX1;
	return h ^ (h >> 32u);
}

[[nodiscard]] inline uint64_t xxh3_rrmxmx(uint64_t h, uint64_t len) noexcept {
	h ^= std::rotl(h, 49) ^ std::rotl(h, 24);
	h *= kPrimeMX2;
	h ^= (h >> 35u) + len;
	h *= kPrimeMX2;
	return h ^ (h >> 28u);
}

[[nodiscard]] inline uint64_t mix16b(const uint8_t *input, const uint8_t *secret, uint64_t seed) noexcept {
	const uint64_t lo = read_le64(input) ^ (read_le64(secret) + seed);
	const uint64_t hi = read_le64(input + 8u) ^ (read_le64(secret + 8u) - seed);
	return mul128_fold64(lo, hi);
}

[[nodiscard]] inline uint64_t merge_accs(const uint64_t *acc, const uint8_t *secret, uint64_t start) noexcept {
	uint64_t r = start;
	for (std::size_t i = 0u; i < 4u; ++i) {
		r += mul128_fold64(
			acc[2u * i] ^ read_le64(secret + 16u * i),
			acc[2u * i + 1u] ^ read_le64(secret + 16u * i + 8u));
	}
	return xxh3_avalanche(r);
}

inline void init_custom_secret(uint8_t *dst, uint64_t seed) noexcept {
	for (std::size_t i = 0u; i < 12u; ++i) {
		write_le64(dst + 16u * i, read_le64(kDefaultSecret.data() + 16u * i) + seed);
		write_le64(dst + 16u * i + 8u, read_le64(kDefaultSecret.data() + 16u * i + 8u) - seed);
	}
}

inline void accumulate_512_scalar(uint64_t *acc, const uint8_t *input, const uint8_t *secret) noexcept {
	for (std::size_t i = 0u; i < 8u; ++i) {
		const uint64_t dv = read_le64(input + 8u * i);
		const uint64_t dk = dv ^ read_le64(secret + 8u * i);
		acc[i ^ 1u] += dv;
		acc[i] += static_cast<uint64_t>(static_cast<uint32_t>(dk)) * static_cast<uint64_t>(dk >> 32u);
	}
}

inline void scramble_acc_scalar(uint64_t *acc, const uint8_t *secret) noexcept {
	for (std::size_t i = 0u; i < 8u; ++i) {
		acc[i] ^= acc[i] >> 47u;
		acc[i] ^= read_le64(secret + 8u * i);
		acc[i] *= kPrime32_1;
	}
}

inline void accumulate_512_neon(uint64_t *acc, const uint8_t *input, const uint8_t *secret) noexcept {
	for (std::size_t i = 0u; i < 8u; i += 2u) {
		const uint64x2_t dv = vreinterpretq_u64_u8(vld1q_u8(input + 8u * i));
		const uint64x2_t sv = vreinterpretq_u64_u8(vld1q_u8(secret + 8u * i));
		const uint64x2_t av = vld1q_u64(acc + i);
		const uint64x2_t dk = veorq_u64(dv, sv);
		const uint32x2_t lo = vmovn_u64(dk);
		const uint32x2_t hi = vshrn_n_u64(dk, 32);
		const uint64x2_t dv_swap = vextq_u64(dv, dv, 1);
		vst1q_u64(acc + i, vmlal_u32(vaddq_u64(av, dv_swap), lo, hi));
	}
}

inline void scramble_acc_neon(uint64_t *acc, const uint8_t *secret) noexcept {
	const uint32x2_t p32 = vdup_n_u32(static_cast<uint32_t>(kPrime32_1));
	for (std::size_t i = 0u; i < 8u; i += 2u) {
		uint64x2_t av = vld1q_u64(acc + i);
		const uint64x2_t sv = vreinterpretq_u64_u8(vld1q_u8(secret + 8u * i));
		av = veorq_u64(av, vshrq_n_u64(av, 47));
		av = veorq_u64(av, sv);
		const uint32x2_t lo = vmovn_u64(av);
		const uint32x2_t hi = vshrn_n_u64(av, 32);
		vst1q_u64(acc + i, vaddq_u64(vmull_u32(lo, p32), vshlq_n_u64(vmull_u32(hi, p32), 32)));
	}
}

template <bool UseNeon>
[[nodiscard]] inline uint64_t hash_impl(std::span<const uint8_t> data, uint64_t seed) noexcept {
	const uint8_t *p = data.data();
	const std::size_t len = data.size();
	const uint8_t *sec = kDefaultSecret.data();
	if (len <= 16u) {
		if (len > 8u) {
			const uint64_t bf1 = (read_le64(sec + 24u) ^ read_le64(sec + 32u)) + seed;
			const uint64_t bf2 = (read_le64(sec + 40u) ^ read_le64(sec + 48u)) - seed;
			const uint64_t lo = read_le64(p) ^ bf1;
			const uint64_t hi = read_le64(p + len - 8u) ^ bf2;
			return xxh3_avalanche(len + __builtin_bswap64(lo) + hi + mul128_fold64(lo, hi));
		}
		if (len >= 4u) {
			const uint64_t s = seed ^ (static_cast<uint64_t>(__builtin_bswap32(static_cast<uint32_t>(seed))) << 32u);
			const uint32_t lo = read_le32(p);
			const uint32_t hi = read_le32(p + len - 4u);
			const uint64_t bf = (read_le64(sec + 8u) ^ read_le64(sec + 16u)) - s;
			return xxh3_rrmxmx((static_cast<uint64_t>(hi) + (static_cast<uint64_t>(lo) << 32u)) ^ bf, len);
		}
		if (len > 0u) {
			const uint32_t combined =
				static_cast<uint32_t>(p[len - 1u]) |
				(static_cast<uint32_t>(len) << 8u) |
				(static_cast<uint32_t>(p[0u]) << 16u) |
				(static_cast<uint32_t>(p[len >> 1u]) << 24u);
			const uint64_t bf = static_cast<uint64_t>(read_le32(sec) ^ read_le32(sec + 4u)) + seed;
			return xxh64_avalanche(static_cast<uint64_t>(combined) ^ bf);
		}
		return xxh64_avalanche(seed ^ (read_le64(sec + 56u) ^ read_le64(sec + 64u)));
	}
	if (len <= 128u) {
		uint64_t acc = static_cast<uint64_t>(len) * kPrime64_1;
		if (len > 32u) {
			if (len > 64u) {
				if (len > 96u) {
					acc += mix16b(p + 48u, sec + 96u, seed);
					acc += mix16b(p + len - 64u, sec + 112u, seed);
				}
				acc += mix16b(p + 32u, sec + 64u, seed);
				acc += mix16b(p + len - 48u, sec + 80u, seed);
			}
			acc += mix16b(p + 16u, sec + 32u, seed);
			acc += mix16b(p + len - 32u, sec + 48u, seed);
		}
		acc += mix16b(p, sec, seed);
		acc += mix16b(p + len - 16u, sec + 16u, seed);
		return xxh3_avalanche(acc);
	}
	if (len <= 240u) {
		uint64_t acc = static_cast<uint64_t>(len) * kPrime64_1;
		const std::size_t nb_rounds = len / 16u;
		for (std::size_t i = 0u; i < 8u; ++i) {
			acc += mix16b(p + 16u * i, sec + 16u * i, seed);
		}
		acc = xxh3_avalanche(acc);
		for (std::size_t i = 8u; i < nb_rounds; ++i) {
			acc += mix16b(p + 16u * i, sec + 16u * (i - 8u) + 3u, seed);
		}
		acc += mix16b(p + len - 16u, sec + 119u, seed);
		return xxh3_avalanche(acc);
	}

	alignas(64) uint8_t custom_sec[192];
	if (seed != 0u) {
		init_custom_secret(custom_sec, seed);
		sec = custom_sec;
	}
	alignas(64) uint64_t acc[8];
	std::memcpy(acc, kInitAcc.data(), sizeof(acc));
	constexpr std::size_t kStripe = 64u;
	constexpr std::size_t kSecretConsume = 8u;
	constexpr std::size_t kSecretLastOff = 192u - kStripe;
	constexpr std::size_t kStripesPerBlock = kSecretLastOff / kSecretConsume;
	constexpr std::size_t kBlockLen = kStripe * kStripesPerBlock;

	const std::size_t nb_blocks = (len - 1u) / kBlockLen;
	for (std::size_t b = 0u; b < nb_blocks; ++b) {
		const uint8_t *blk = p + b * kBlockLen;
		for (std::size_t s = 0u; s < kStripesPerBlock; ++s) {
			if constexpr (UseNeon) accumulate_512_neon(acc, blk + s * kStripe, sec + s * kSecretConsume);
			else accumulate_512_scalar(acc, blk + s * kStripe, sec + s * kSecretConsume);
		}
		if constexpr (UseNeon) scramble_acc_neon(acc, sec + kSecretLastOff);
		else scramble_acc_scalar(acc, sec + kSecretLastOff);
	}
	const std::size_t nb_stripes = ((len - 1u) - (kBlockLen * nb_blocks)) / kStripe;
	const uint8_t *tail = p + nb_blocks * kBlockLen;
	for (std::size_t s = 0u; s < nb_stripes; ++s) {
		if constexpr (UseNeon) accumulate_512_neon(acc, tail + s * kStripe, sec + s * kSecretConsume);
		else accumulate_512_scalar(acc, tail + s * kStripe, sec + s * kSecretConsume);
	}
	if constexpr (UseNeon) accumulate_512_neon(acc, p + len - kStripe, sec + 121u);
	else accumulate_512_scalar(acc, p + len - kStripe, sec + 121u);

	return merge_accs(acc, sec + 11u, static_cast<uint64_t>(len) * kPrime64_1);
}

} // namespace xxh3_detail

/// Canonical XXH3-64 hash (scalar reference path).
[[nodiscard]] inline uint64_t xxh3_64_scalar(std::span<const uint8_t> data, uint64_t seed = 0u) noexcept {
	return xxh3_detail::hash_impl<false>(data, seed);
}

/// Canonical XXH3-64 hash (ARM64 NEON-accelerated path, bit-identical to scalar).
[[nodiscard]] inline uint64_t xxh3_64_neon(std::span<const uint8_t> data, uint64_t seed = 0u) noexcept {
	return xxh3_detail::hash_impl<true>(data, seed);
}

/// Default canonical XXH3-64 entry point.
[[nodiscard]] inline uint64_t xxh3_64(std::span<const uint8_t> data, uint64_t seed = 0u) noexcept {
	return xxh3_64_neon(data, seed);
}

} // namespace boil::core

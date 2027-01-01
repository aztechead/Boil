// Boil Physics Engine — Layer 5 Metal 4 FP16 3D WaterSolver Lossless W2 Checkpoint Codec
// SPDX-License-Identifier: MIT

#include "L5_domains/fluid/water_checkpoint.hpp"
#include "L0_core/xxh3.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>

namespace boil::fluid {
namespace {

constexpr uint32_t kTileX = 8u;
constexpr uint32_t kTileY = 8u;
constexpr uint32_t kTileZ = 4u;
constexpr uint32_t kTileVoxels = kTileX * kTileY * kTileZ; // 256
constexpr std::size_t kChecksumOffset = 8u;
constexpr std::size_t kBodyBytesOffset = 24u;

constexpr uint8_t kTagZero = 0u;
constexpr uint8_t kTagUniform = 1u;
constexpr uint8_t kTagMaskPacked = 2u;
constexpr uint8_t kTagRaw = 3u;

[[nodiscard]] inline uint32_t voxel_idx(uint32_t x, uint32_t y, uint32_t z, uint32_t dx, uint32_t dy) noexcept {
	return (z * dy + y) * dx + x;
}

[[nodiscard]] inline bool is_fp16_finite_neon(const uint16_t *p, std::size_t n) noexcept {
	const uint16x8_t exp_mask = vdupq_n_u16(0x7C00u);
	std::size_t i = 0u;
	for (; i + 8u <= n; i += 8u) {
		const uint16x8_t v = vld1q_u16(p + i);
		if (vmaxvq_u16(vceqq_u16(vandq_u16(v, exp_mask), exp_mask)) != 0u) return false;
	}
	for (; i < n; ++i) {
		if ((p[i] & 0x7C00u) == 0x7C00u) return false;
	}
	return true;
}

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
};

struct WaterHeader {
	uint64_t checksum = 0u;
	uint64_t desc_hash = 0u;
	uint64_t body_bytes = 0u;
	uint32_t ax = 0u, ay = 0u, az = 0u;
	uint32_t dx = 0u, dy = 0u, dz = 0u;
	bool p_in_b = false;
	bool used_3d_gpu = false;
};

[[nodiscard]] inline bool tile_is_full(uint32_t tx, uint32_t ty, uint32_t tz, uint32_t dx, uint32_t dy, uint32_t dz) noexcept {
	return (tx * kTileX + kTileX <= dx) && (ty * kTileY + kTileY <= dy) && (tz * kTileZ + kTileZ <= dz);
}

inline void compute_valid_mask(uint32_t tx, uint32_t ty, uint32_t tz, uint32_t dx, uint32_t dy, uint32_t dz, uint64_t out_mask[4]) noexcept {
	if (tile_is_full(tx, ty, tz, dx, dy, dz)) {
		out_mask[0] = out_mask[1] = out_mask[2] = out_mask[3] = ~0ull;
		return;
	}
	out_mask[0] = out_mask[1] = out_mask[2] = out_mask[3] = 0ull;
	const uint32_t nx = std::min(kTileX, dx - tx * kTileX);
	const uint32_t ny = std::min(kTileY, dy - ty * kTileY);
	const uint32_t nz = std::min(kTileZ, dz - tz * kTileZ);
	for (uint32_t lz = 0u; lz < nz; ++lz) {
		for (uint32_t ly = 0u; ly < ny; ++ly) {
			const uint32_t row_base = (lz * kTileY + ly) * kTileX;
			for (uint32_t lx = 0u; lx < nx; ++lx) {
				const uint32_t idx = row_base + lx;
				out_mask[idx >> 6u] |= (1ull << (idx & 63u));
			}
		}
	}
}

template <typename T>
inline void gather_tile(const T *grid, uint32_t dx, uint32_t dy, uint32_t dz, uint32_t tx, uint32_t ty, uint32_t tz, T out_tile[kTileVoxels]) noexcept {
	const uint32_t x0 = tx * kTileX, y0 = ty * kTileY, z0 = tz * kTileZ;
	if (tile_is_full(tx, ty, tz, dx, dy, dz)) {
		uint32_t dst = 0u;
		for (uint32_t lz = 0u; lz < kTileZ; ++lz) {
			for (uint32_t ly = 0u; ly < kTileY; ++ly) {
				std::memcpy(out_tile + dst, grid + voxel_idx(x0, y0 + ly, z0 + lz, dx, dy), kTileX * sizeof(T));
				dst += kTileX;
			}
		}
		return;
	}
	std::memset(out_tile, 0, kTileVoxels * sizeof(T));
	const uint32_t nx = std::min(kTileX, dx - x0);
	const uint32_t ny = std::min(kTileY, dy - y0);
	const uint32_t nz = std::min(kTileZ, dz - z0);
	for (uint32_t lz = 0u; lz < nz; ++lz) {
		for (uint32_t ly = 0u; ly < ny; ++ly) {
			std::memcpy(out_tile + (lz * kTileY + ly) * kTileX, grid + voxel_idx(x0, y0 + ly, z0 + lz, dx, dy), nx * sizeof(T));
		}
	}
}

template <typename T>
inline void scatter_tile(T *grid, uint32_t dx, uint32_t dy, uint32_t dz, uint32_t tx, uint32_t ty, uint32_t tz, const T in_tile[kTileVoxels]) noexcept {
	const uint32_t x0 = tx * kTileX, y0 = ty * kTileY, z0 = tz * kTileZ;
	if (tile_is_full(tx, ty, tz, dx, dy, dz)) {
		uint32_t src = 0u;
		for (uint32_t lz = 0u; lz < kTileZ; ++lz) {
			for (uint32_t ly = 0u; ly < kTileY; ++ly) {
				std::memcpy(grid + voxel_idx(x0, y0 + ly, z0 + lz, dx, dy), in_tile + src, kTileX * sizeof(T));
				src += kTileX;
			}
		}
		return;
	}
	const uint32_t nx = std::min(kTileX, dx - x0);
	const uint32_t ny = std::min(kTileY, dy - y0);
	const uint32_t nz = std::min(kTileZ, dz - z0);
	for (uint32_t lz = 0u; lz < nz; ++lz) {
		for (uint32_t ly = 0u; ly < ny; ++ly) {
			std::memcpy(grid + voxel_idx(x0, y0 + ly, z0 + lz, dx, dy), in_tile + (lz * kTileY + ly) * kTileX, nx * sizeof(T));
		}
	}
}

// Strict zero-skip mask: only exact raw 0x0000u (0ull for half4) is skipped (-0.0h = 0x8000u kept).
template <typename T>
inline void analyze_tile(
	const T tile[kTileVoxels], const uint64_t valid_mask[4],
	uint64_t out_mask[4], uint32_t &out_nz, bool &out_uniform, T &out_first) noexcept {
	out_first = tile[0]; // (0,0,0) is always in bounds for non-empty grid
	uint32_t nz = 0u;
	bool unif = true;
	for (uint32_t w = 0u; w < 4u; ++w) {
		uint64_t m = 0u;
		const uint64_t vm = valid_mask[w];
		const uint32_t base = w * 64u;
		for (uint32_t b = 0u; b < 64u; ++b) {
			if ((vm & (1ull << b)) == 0u) continue;
			const T v = tile[base + b];
			if (v != static_cast<T>(0u)) m |= (1ull << b);
			if (v != out_first) unif = false;
		}
		out_mask[w] = m;
		nz += static_cast<uint32_t>(std::popcount(m));
	}
	out_nz = nz;
	out_uniform = unif;
}

template <typename T>
[[nodiscard]] uint64_t measure_field_w2(const T *grid, uint32_t dx, uint32_t dy, uint32_t dz) noexcept {
	const uint32_t ntx = (dx + kTileX - 1u) / kTileX;
	const uint32_t nty = (dy + kTileY - 1u) / kTileY;
	const uint32_t ntz = (dz + kTileZ - 1u) / kTileZ;
	const uint64_t ntiles = static_cast<uint64_t>(ntx) * nty * ntz;
	uint64_t bytes = (ntiles + 3u) / 4u;
	alignas(16) T tile[kTileVoxels];
	for (uint32_t tz = 0u; tz < ntz; ++tz) {
		for (uint32_t ty = 0u; ty < nty; ++ty) {
			for (uint32_t tx = 0u; tx < ntx; ++tx) {
				uint64_t vmask[4]{}, mask[4]{}; uint32_t nz = 0u; bool unif = false; T first = 0u;
				compute_valid_mask(tx, ty, tz, dx, dy, dz, vmask);
				gather_tile(grid, dx, dy, dz, tx, ty, tz, tile);
				analyze_tile(tile, vmask, mask, nz, unif, first);
				if (nz == 0u) continue;
				if (unif) bytes += sizeof(T);
				else if (32u + static_cast<uint64_t>(nz) * sizeof(T) < sizeof(tile)) bytes += 32u + static_cast<uint64_t>(nz) * sizeof(T);
				else bytes += sizeof(tile);
			}
		}
	}
	return bytes;
}

template <typename T>
inline void encode_field_w2(const T *grid, uint32_t dx, uint32_t dy, uint32_t dz, BufWriter &out) noexcept {
	const uint32_t ntx = (dx + kTileX - 1u) / kTileX;
	const uint32_t nty = (dy + kTileY - 1u) / kTileY;
	const uint32_t ntz = (dz + kTileZ - 1u) / kTileZ;
	const uint32_t ntiles = ntx * nty * ntz;
	const std::size_t tag_bytes = (static_cast<std::size_t>(ntiles) + 3u) / 4u;
	if (!out.ok || tag_bytes > out.cap - out.pos) { out.ok = false; return; }
	const std::size_t tag_off = out.pos;
	std::memset(out.dst + tag_off, 0, tag_bytes);
	out.pos += tag_bytes;
	auto set_tag = [&](uint32_t ti, uint8_t tag) noexcept {
		out.dst[tag_off + (ti >> 2u)] |= static_cast<uint8_t>((tag & 3u) << ((ti & 3u) * 2u));
	};

	alignas(16) T tile[kTileVoxels];
	uint32_t ti = 0u;
	for (uint32_t tz = 0u; tz < ntz; ++tz) {
		for (uint32_t ty = 0u; ty < nty; ++ty) {
			for (uint32_t tx = 0u; tx < ntx; ++tx, ++ti) {
				uint64_t vmask[4]{}, mask[4]{}; uint32_t nz = 0u; bool unif = false; T first = 0u;
				compute_valid_mask(tx, ty, tz, dx, dy, dz, vmask);
				gather_tile(grid, dx, dy, dz, tx, ty, tz, tile);
				analyze_tile(tile, vmask, mask, nz, unif, first);
				if (nz == 0u) { set_tag(ti, kTagZero); continue; }
				if (unif) { set_tag(ti, kTagUniform); out.put(&first, sizeof(T)); continue; }
				if (32u + static_cast<std::size_t>(nz) * sizeof(T) < sizeof(tile)) {
					set_tag(ti, kTagMaskPacked);
					out.put(mask, 32u);
					for (uint32_t w = 0u; w < 4u; ++w) {
						uint64_t m = mask[w];
						const uint32_t base = w * 64u;
						while (m != 0u) {
							const uint32_t b = static_cast<uint32_t>(std::countr_zero(m));
							out.put(&tile[base + b], sizeof(T));
							m &= m - 1u;
						}
					}
				} else {
					set_tag(ti, kTagRaw);
					out.put(tile, sizeof(tile));
				}
			}
		}
	}
}

template <typename T, bool Apply>
[[nodiscard]] ErrorCode process_field_w2(BufReader &r, T *dst, uint32_t dx, uint32_t dy, uint32_t dz) noexcept {
	constexpr std::size_t kH16PerElem = sizeof(T) / sizeof(uint16_t);
	const uint32_t ntx = (dx + kTileX - 1u) / kTileX;
	const uint32_t nty = (dy + kTileY - 1u) / kTileY;
	const uint32_t ntz = (dz + kTileZ - 1u) / kTileZ;
	const uint32_t ntiles = ntx * nty * ntz;
	const std::size_t tag_bytes = (static_cast<std::size_t>(ntiles) + 3u) / 4u;
	if (tag_bytes > r.remaining()) return ErrorCode::InvalidArgument;
	const uint8_t *tags = r.src + r.pos;
	r.pos += tag_bytes;
	if constexpr (!Apply) {
		const uint32_t rem = ntiles & 3u;
		if (rem != 0u && (tags[tag_bytes - 1u] >> (rem * 2u)) != 0u) return ErrorCode::InvalidArgument;
	}

	alignas(16) T tile[kTileVoxels];
	uint32_t ti = 0u;
	for (uint32_t tz = 0u; tz < ntz; ++tz) {
		for (uint32_t ty = 0u; ty < nty; ++ty) {
			for (uint32_t tx = 0u; tx < ntx; ++tx, ++ti) {
				const uint8_t tag = static_cast<uint8_t>((tags[ti >> 2u] >> ((ti & 3u) * 2u)) & 3u);
				if (tag == kTagZero) {
					if constexpr (Apply) {
						std::memset(tile, 0, sizeof(tile));
						scatter_tile(dst, dx, dy, dz, tx, ty, tz, tile);
					}
					continue;
				}
				if (tag == kTagUniform) {
					T val = 0u;
					if (!r.get(&val, sizeof(T))) return ErrorCode::InvalidArgument;
					if constexpr (!Apply) {
						if (val == static_cast<T>(0u)) return ErrorCode::InvalidArgument;
						if (!is_fp16_finite_neon(reinterpret_cast<const uint16_t *>(&val), kH16PerElem)) {
							return ErrorCode::InvalidArgument;
						}
					} else {
						for (uint32_t i = 0u; i < kTileVoxels; ++i) tile[i] = val;
						scatter_tile(dst, dx, dy, dz, tx, ty, tz, tile);
					}
					continue;
				}
				if (tag == kTagMaskPacked) {
					uint64_t mask[4]{};
					if (!r.get(mask, 32u)) return ErrorCode::InvalidArgument;
					uint64_t vmask[4]{};
					if constexpr (!Apply) {
						compute_valid_mask(tx, ty, tz, dx, dy, dz, vmask);
						for (uint32_t w = 0u; w < 4u; ++w) {
							if ((mask[w] & ~vmask[w]) != 0u) return ErrorCode::InvalidArgument;
						}
					}
					const uint32_t nz = static_cast<uint32_t>(
						std::popcount(mask[0]) + std::popcount(mask[1]) + std::popcount(mask[2]) + std::popcount(mask[3]));
					if (32u + static_cast<std::size_t>(nz) * sizeof(T) >= sizeof(tile)) return ErrorCode::InvalidArgument;
					if (!r.get(tile, static_cast<std::size_t>(nz) * sizeof(T))) return ErrorCode::InvalidArgument;
					if constexpr (!Apply) {
						for (uint32_t i = 0u; i < nz; ++i) {
							if (tile[i] == static_cast<T>(0u)) return ErrorCode::InvalidArgument;
						}
						if (!is_fp16_finite_neon(reinterpret_cast<const uint16_t *>(tile), static_cast<std::size_t>(nz) * kH16PerElem)) {
							return ErrorCode::InvalidArgument;
						}
					} else {
						alignas(16) T full[kTileVoxels]{};
						uint32_t cur = 0u;
						for (uint32_t w = 0u; w < 4u; ++w) {
							uint64_t m = mask[w];
							const uint32_t base = w * 64u;
							while (m != 0u) {
								const uint32_t b = static_cast<uint32_t>(std::countr_zero(m));
								full[base + b] = tile[cur++];
								m &= m - 1u;
							}
						}
						scatter_tile(dst, dx, dy, dz, tx, ty, tz, full);
					}
					continue;
				}
				// kTagRaw
				if (!r.get(tile, sizeof(tile))) return ErrorCode::InvalidArgument;
				if constexpr (!Apply) {
					if (!tile_is_full(tx, ty, tz, dx, dy, dz)) {
						uint64_t vmask[4]{};
						compute_valid_mask(tx, ty, tz, dx, dy, dz, vmask);
						for (uint32_t w = 0u; w < 4u; ++w) {
							uint64_t invalid = ~vmask[w];
							const uint32_t base = w * 64u;
							while (invalid != 0u) {
								const uint32_t b = static_cast<uint32_t>(std::countr_zero(invalid));
								if (tile[base + b] != static_cast<T>(0u)) return ErrorCode::InvalidArgument;
								invalid &= invalid - 1u;
							}
						}
					}
					if (!is_fp16_finite_neon(reinterpret_cast<const uint16_t *>(tile), static_cast<std::size_t>(kTileVoxels) * kH16PerElem)) {
						return ErrorCode::InvalidArgument;
					}
				} else {
					scatter_tile(dst, dx, dy, dz, tx, ty, tz, tile);
				}
			}
		}
	}
	return ErrorCode::Ok;
}

[[nodiscard]] ErrorCode parse_header(std::span<const uint8_t> in_bytes, WaterHeader &h) noexcept {
	h = {};
	if (in_bytes.size() < kWaterCheckpointHeaderBytes) return ErrorCode::InvalidArgument;
	BufReader r{in_bytes.data(), in_bytes.size(), 0u};
	uint32_t magic = 0u; uint8_t codec = 0u, p_in_b = 0u, used = 0u, rsv = 0u; uint64_t rsv2 = 0u;
	if (!r.u32(magic) || !r.u8(codec) || !r.u8(p_in_b) || !r.u8(used) || !r.u8(rsv) ||
	    !r.u64(h.checksum) || !r.u64(h.desc_hash) || !r.u64(h.body_bytes) ||
	    !r.u32(h.ax) || !r.u32(h.ay) || !r.u32(h.az) ||
	    !r.u32(h.dx) || !r.u32(h.dy) || !r.u32(h.dz) || !r.u64(rsv2)) {
		return ErrorCode::InvalidArgument;
	}
	if (magic != kWaterCheckpointMagic || codec != kWaterCheckpointCodecW2 ||
	    p_in_b > 1u || used > 1u || rsv != 0u || rsv2 != 0u) {
		return ErrorCode::InvalidArgument;
	}
	if (h.body_bytes != static_cast<uint64_t>(in_bytes.size() - kWaterCheckpointHeaderBytes)) {
		return ErrorCode::InvalidArgument;
	}
	if (h.ax == 0u || h.ay == 0u || h.az == 0u || h.ax > h.dx || h.ay > h.dy || h.az > h.dz) {
		return ErrorCode::InvalidArgument;
	}
	h.p_in_b = (p_in_b != 0u);
	h.used_3d_gpu = (used != 0u);
	return ErrorCode::Ok;
}

} // namespace

const uint16_t *WaterCheckpointAccess::vel_a(const WaterSolver &ws) noexcept {
	if (!ws.gpu_ready()) return nullptr;
	ws.sync_3d_gpu();
	return static_cast<const uint16_t *>(ws.m_runtime->buffer_contents(ws.m_buf_vel_a));
}
uint16_t *WaterCheckpointAccess::vel_a_mut(WaterSolver &ws) noexcept {
	if (!ws.gpu_ready()) return nullptr;
	ws.sync_3d_gpu();
	return static_cast<uint16_t *>(ws.m_runtime->buffer_contents(ws.m_buf_vel_a));
}
const uint16_t *WaterCheckpointAccess::active_p(const WaterSolver &ws) noexcept {
	if (!ws.gpu_ready()) return nullptr;
	ws.sync_3d_gpu();
	return static_cast<const uint16_t *>(ws.m_runtime->buffer_contents(ws.m_last_p_in_b ? ws.m_buf_p_b : ws.m_buf_p_a));
}
uint16_t *WaterCheckpointAccess::active_p_mut(WaterSolver &ws) noexcept {
	if (!ws.gpu_ready()) return nullptr;
	ws.sync_3d_gpu();
	return static_cast<uint16_t *>(ws.m_runtime->buffer_contents(ws.m_last_p_in_b ? ws.m_buf_p_b : ws.m_buf_p_a));
}
const uint16_t *WaterCheckpointAccess::div(const WaterSolver &ws) noexcept {
	if (!ws.gpu_ready()) return nullptr;
	ws.sync_3d_gpu();
	return static_cast<const uint16_t *>(ws.m_runtime->buffer_contents(ws.m_buf_div));
}
uint64_t WaterCheckpointAccess::state_hash_3d(const WaterSolver &ws) noexcept {
	if (!ws.gpu_ready()) return 0u;
	ws.sync_3d_gpu();
	const uint64_t av = static_cast<uint64_t>(ws.m_active_3d_x) * ws.m_active_3d_y * ws.m_active_3d_z;
	uint64_t h = core::xxh3_64(std::span<const uint8_t>(
		static_cast<const uint8_t *>(ws.m_runtime->buffer_contents(ws.m_buf_vel_a)), static_cast<std::size_t>(av * 8u)));
	h ^= core::xxh3_64(std::span<const uint8_t>(
		static_cast<const uint8_t *>(ws.m_runtime->buffer_contents(ws.m_last_p_in_b ? ws.m_buf_p_b : ws.m_buf_p_a)),
		static_cast<std::size_t>(av * 2u))) * 0x9E3779B97F4A7C15ull;
	h ^= static_cast<uint64_t>(ws.m_last_p_in_b ? 1u : 0u);
	return h;
}

uint64_t compute_water_desc_hash(const WaterVolumeDesc &desc) noexcept {
	uint32_t words[7] = {
		desc.dim_x,
		desc.dim_y,
		desc.dim_z,
		std::bit_cast<uint32_t>(desc.cell_size),
		std::bit_cast<uint32_t>(desc.rest_depth),
		std::bit_cast<uint32_t>(desc.viscosity),
		std::bit_cast<uint32_t>(desc.buoyancy_accel),
	};
	return core::xxh3_64(std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(words), sizeof(words)));
}

Result<uint64_t> compute_water_3d_checkpoint_bytes(const WaterSolver &ws) noexcept {
	if (!ws.has_3d_checkpoint_state()) return ErrorCode::InvalidState;
	ws.sync_3d_gpu();
	const auto *vel = static_cast<const uint64_t *>(ws.m_runtime->buffer_contents(ws.m_buf_vel_a));
	const auto *p = static_cast<const uint16_t *>(ws.m_runtime->buffer_contents(ws.m_last_p_in_b ? ws.m_buf_p_b : ws.m_buf_p_a));
	const uint64_t body = measure_field_w2(vel, ws.m_active_3d_x, ws.m_active_3d_y, ws.m_active_3d_z) +
	                      measure_field_w2(p, ws.m_active_3d_x, ws.m_active_3d_y, ws.m_active_3d_z);
	return static_cast<uint64_t>(kWaterCheckpointHeaderBytes) + body;
}

Result<uint64_t> write_water_3d_checkpoint(const WaterSolver &ws, std::span<uint8_t> out_bytes) noexcept {
	if (!ws.has_3d_checkpoint_state()) return ErrorCode::InvalidState;
	if (out_bytes.size() < kWaterCheckpointHeaderBytes) return ErrorCode::OutOfCapacity;
	ws.sync_3d_gpu();
	BufWriter w{out_bytes.data(), out_bytes.size(), 0u, true};
	w.u32(kWaterCheckpointMagic);
	w.u8(kWaterCheckpointCodecW2);
	w.u8(ws.m_last_p_in_b ? 1u : 0u);
	w.u8(ws.m_last_stats.used_3d_gpu ? 1u : 0u);
	w.u8(0u);
	w.u64(0u); // checksum placeholder
	w.u64(compute_water_desc_hash(ws.m_desc));
	w.u64(0u); // body_bytes placeholder
	w.u32(ws.m_active_3d_x); w.u32(ws.m_active_3d_y); w.u32(ws.m_active_3d_z);
	w.u32(ws.m_desc.dim_x); w.u32(ws.m_desc.dim_y); w.u32(ws.m_desc.dim_z);
	w.u64(0u);
	if (!w.ok || w.pos != kWaterCheckpointHeaderBytes) return ErrorCode::OutOfCapacity;

	const auto *vel = static_cast<const uint64_t *>(ws.m_runtime->buffer_contents(ws.m_buf_vel_a));
	const auto *p = static_cast<const uint16_t *>(ws.m_runtime->buffer_contents(ws.m_last_p_in_b ? ws.m_buf_p_b : ws.m_buf_p_a));
	encode_field_w2(vel, ws.m_active_3d_x, ws.m_active_3d_y, ws.m_active_3d_z, w);
	encode_field_w2(p, ws.m_active_3d_x, ws.m_active_3d_y, ws.m_active_3d_z, w);
	if (!w.ok) return ErrorCode::OutOfCapacity;

	const uint64_t body_bytes = static_cast<uint64_t>(w.pos - kWaterCheckpointHeaderBytes);
	const uint64_t csum = core::xxh3_64(out_bytes.subspan(kWaterCheckpointHeaderBytes, static_cast<std::size_t>(body_bytes)));
	std::memcpy(out_bytes.data() + kChecksumOffset, &csum, 8u);
	std::memcpy(out_bytes.data() + kBodyBytesOffset, &body_bytes, 8u);
	return static_cast<uint64_t>(w.pos);
}

ErrorCode validate_water_3d_checkpoint(const WaterSolver &ws, std::span<const uint8_t> in_bytes) noexcept {
	if (!ws.gpu_ready() || ws.m_runtime == nullptr) return ErrorCode::InvalidState;
	WaterHeader h{};
	if (const ErrorCode err = parse_header(in_bytes, h); err != ErrorCode::Ok) return err;
	if (h.dx != ws.m_desc.dim_x || h.dy != ws.m_desc.dim_y || h.dz != ws.m_desc.dim_z ||
	    h.desc_hash != compute_water_desc_hash(ws.m_desc)) {
		return ErrorCode::InvalidState;
	}
	const uint64_t active_vox = static_cast<uint64_t>(h.ax) * h.ay * h.az;
	if (active_vox == 0u || active_vox > ws.m_alloc_voxels) return ErrorCode::InvalidState;
	const std::span<const uint8_t> body = in_bytes.subspan(kWaterCheckpointHeaderBytes);
	if (core::xxh3_64(body) != h.checksum) return ErrorCode::InvalidArgument;

	BufReader r{body.data(), body.size(), 0u};
	if (const ErrorCode err = process_field_w2<uint64_t, false>(r, nullptr, h.ax, h.ay, h.az); err != ErrorCode::Ok) return err;
	if (const ErrorCode err = process_field_w2<uint16_t, false>(r, nullptr, h.ax, h.ay, h.az); err != ErrorCode::Ok) return err;
	return (r.remaining() == 0u) ? ErrorCode::Ok : ErrorCode::InvalidArgument;
}

void apply_water_3d_checkpoint(WaterSolver &ws, std::span<const uint8_t> in_bytes) noexcept {
	WaterHeader h{};
	(void)parse_header(in_bytes, h);
	ws.sync_3d_gpu();

	const uint64_t active_vox = static_cast<uint64_t>(h.ax) * h.ay * h.az;
	const uint64_t vb_alloc = static_cast<uint64_t>(ws.m_alloc_voxels) * 8u;
	const uint64_t sb_alloc = static_cast<uint64_t>(ws.m_alloc_voxels) * 2u;
	auto *vel_a = static_cast<uint64_t *>(ws.m_runtime->buffer_contents(ws.m_buf_vel_a));
	auto *vel_b = static_cast<uint8_t *>(ws.m_runtime->buffer_contents(ws.m_buf_vel_b));
	auto *div_b = static_cast<uint8_t *>(ws.m_runtime->buffer_contents(ws.m_buf_div));
	auto *p_active = static_cast<uint16_t *>(ws.m_runtime->buffer_contents(h.p_in_b ? ws.m_buf_p_b : ws.m_buf_p_a));
	auto *p_inactive = static_cast<uint8_t *>(ws.m_runtime->buffer_contents(h.p_in_b ? ws.m_buf_p_a : ws.m_buf_p_b));

	std::memset(vel_b, 0, static_cast<std::size_t>(vb_alloc));
	std::memset(div_b, 0, static_cast<std::size_t>(sb_alloc));
	std::memset(p_inactive, 0, static_cast<std::size_t>(sb_alloc));
	if (active_vox < ws.m_alloc_voxels) {
		std::memset(reinterpret_cast<uint8_t *>(vel_a) + active_vox * 8u, 0, static_cast<std::size_t>((ws.m_alloc_voxels - active_vox) * 8u));
		std::memset(reinterpret_cast<uint8_t *>(p_active) + active_vox * 2u, 0, static_cast<std::size_t>((ws.m_alloc_voxels - active_vox) * 2u));
	}

	BufReader r{in_bytes.data() + kWaterCheckpointHeaderBytes, in_bytes.size() - kWaterCheckpointHeaderBytes, 0u};
	(void)process_field_w2<uint64_t, true>(r, vel_a, h.ax, h.ay, h.az);
	(void)process_field_w2<uint16_t, true>(r, p_active, h.ax, h.ay, h.az);

	ws.m_active_3d_x = h.ax;
	ws.m_active_3d_y = h.ay;
	ws.m_active_3d_z = h.az;
	ws.m_last_p_in_b = h.p_in_b;
	ws.m_last_stats = WaterStepStats{0.0, h.ax, h.ay, h.az, 0u, h.used_3d_gpu};
}

void clear_water_3d_state(WaterSolver &ws) noexcept {
	if (!ws.gpu_ready() || ws.m_runtime == nullptr) return;
	ws.sync_3d_gpu();
	ws.clear_3d_buffers();
	ws.m_active_3d_x = ws.m_active_3d_y = ws.m_active_3d_z = 0u;
	ws.m_last_stats = {};
}

} // namespace boil::fluid

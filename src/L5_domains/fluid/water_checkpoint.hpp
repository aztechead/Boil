// Boil Physics Engine — Layer 5 Metal 4 FP16 3D WaterSolver Lossless W2 Checkpoint Codec
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/result.hpp>

#include "L5_domains/fluid/water_solver.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::fluid {

/// Locked Proto B codec identifier: 8x8x4 TileVoxelMask over minimal replay state (vel_a + active p),
/// strict raw uint16_t == 0x0000u zero-skipping (preserving -0.0h = 0x8000u and subnormals),
/// non-canonicalizing FP16 finiteness check, and XXH3-64 checksum.
inline constexpr uint32_t kWaterCheckpointMagic = 0x32544157u; // "WAT2"
inline constexpr uint8_t kWaterCheckpointCodecW2 = 0x02u;
inline constexpr std::size_t kWaterCheckpointHeaderBytes = 64u;

/// Internal friend helper exposing WaterSolver 3D UMA buffers exclusively to water_checkpoint.cpp & tests.
struct WaterCheckpointAccess {
	[[nodiscard]] static const uint16_t *vel_a(const WaterSolver &ws) noexcept;
	[[nodiscard]] static uint16_t *vel_a_mut(WaterSolver &ws) noexcept;
	[[nodiscard]] static const uint16_t *active_p(const WaterSolver &ws) noexcept;
	[[nodiscard]] static uint16_t *active_p_mut(WaterSolver &ws) noexcept;
	[[nodiscard]] static const uint16_t *div(const WaterSolver &ws) noexcept;
	[[nodiscard]] static uint64_t state_hash_3d(const WaterSolver &ws) noexcept;
};

/// Computes the deterministic grid/anisotropy/physics hash stored in the WAT2 header.
[[nodiscard]] uint64_t compute_water_desc_hash(const WaterVolumeDesc &desc) noexcept;

/// Computes exact serialized byte length of the W2 3D checkpoint for `ws`.
/// Synchronizes pending GPU deferred batches before inspecting state.
[[nodiscard]] Result<uint64_t> compute_water_3d_checkpoint_bytes(const WaterSolver &ws) noexcept;

/// Encodes `ws`'s active 3D FP16 state (vel_a + active p) into `out_bytes` using W2 TileVoxelMask.
[[nodiscard]] Result<uint64_t> write_water_3d_checkpoint(
	const WaterSolver &ws,
	std::span<uint8_t> out_bytes) noexcept;

/// Pass 1: validates WAT2 magic, codec, XXH3-64, desc anisotropy hash, p_in_b flag, active dims,
/// tile masks, finite FP16 values via (raw & 0x7C00u) == 0x7C00u, and exact byte consumption.
/// Mutates ZERO live state.
[[nodiscard]] ErrorCode validate_water_3d_checkpoint(
	const WaterSolver &ws,
	std::span<const uint8_t> in_bytes) noexcept;

/// Pass 2: zero-allocation commit of validated WAT2 bytes into `ws`.
/// Writes vel_a and active p, deterministically clears inactive p / vel_b / div, and restores
/// m_last_p_in_b, active_3d_{x,y,z}, and m_last_stats.used_3d_gpu.
void apply_water_3d_checkpoint(
	WaterSolver &ws,
	std::span<const uint8_t> in_bytes) noexcept;

/// Clears 3D GPU buffers and resets active_3d dims / m_last_p_in_b / used_3d_gpu deterministically.
void clear_water_3d_state(WaterSolver &ws) noexcept;

} // namespace boil::fluid

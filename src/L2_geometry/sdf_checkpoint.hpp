// Boil Physics Engine — Layer 2 Sparse SdfVolume Lossless S2 Checkpoint Codec
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/result.hpp>

#include "L2_geometry/sdf_volume.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::geom {

/// Locked Proto B codec identifier: 63-bit biased Morton-sorted delta-varint + uniform RLE +
/// ClampedMaskF32 (exact uint32_t bit-pattern match for +/-band) + XXH3-64.
inline constexpr uint32_t kSdfCheckpointMagic = 0x32464453u; // "SDF2"
inline constexpr uint8_t kSdfCheckpointCodecS2 = 0x02u;
inline constexpr std::size_t kSdfCheckpointHeaderBytes = 88u;

/// Validated metadata produced by Pass 1 for zero-allocation pre-reserve & noexcept Pass 2 commit.
struct SdfCheckpointPlan {
	uint64_t checksum = 0u;
	uint64_t revision = 0u;
	uint64_t body_bytes = 0u;
	float voxel_size = 0.0f;
	float background_value = 0.0f;
	float band = 0.0f;
	math::SimdVec3 origin = math::SimdVec3::zero();
	MaterialId default_material = kDefaultMaterialId;
	bool has_domain_bounds = false;
	LocalBounds domain_bounds = LocalBounds::empty();
	uint32_t occ_count = 0u;
	uint32_t mix_count = 0u;
	std::size_t slot_capacity = 0u;
};

/// Internal friend helper exposing SdfVolume storage exclusively to sdf_checkpoint.cpp & tests.
struct SdfCheckpointAccess {
	static void set_oom_inject(SdfVolume &vol, uint8_t mode) noexcept { vol.m_oom_inject = mode; }
	[[nodiscard]] static uint32_t voxel_bits(const SdfVolume &vol, const BrickCoord &c, uint32_t vi) noexcept;
	[[nodiscard]] static bool set_voxel_bits(SdfVolume &vol, const BrickCoord &c, uint32_t vi, uint32_t bits) noexcept;
	[[nodiscard]] static size_t occupied_slots(const SdfVolume &vol) noexcept { return vol.m_occupied_slots; }
	[[nodiscard]] static uint64_t canonical_hash(const SdfVolume &vol) noexcept;
};

/// Computes the exact byte length of an S2 checkpoint for `vol` (header + body).
[[nodiscard]] Result<uint64_t> compute_sdf_checkpoint_bytes(const SdfVolume &vol) noexcept;

/// Encodes `vol` in canonical S2 format into `out_bytes`.
/// Returns total bytes written (equals `compute_sdf_checkpoint_bytes(vol)`).
[[nodiscard]] Result<uint64_t> write_sdf_checkpoint(
	const SdfVolume &vol,
	std::span<uint8_t> out_bytes) noexcept;

/// Pass 1: validates magic, codec, XXH3-64, header invariants, strictly ascending 63-bit Morton keys,
/// non-overlapping clamp masks, finite in-band floats (without canonicalizing -0.0f/subnormals),
/// and exact byte consumption. Mutates ZERO live state.
[[nodiscard]] ErrorCode validate_sdf_checkpoint(
	std::span<const uint8_t> in_bytes,
	SdfCheckpointPlan &out_plan) noexcept;

/// Pre-reserve barrier: grows `vol`'s hash-slot table and brick pool without altering live contents.
/// On OutOfMemory, live `vol` state remains unmutated.
[[nodiscard]] ErrorCode reserve_sdf_checkpoint(
	SdfVolume &vol,
	const SdfCheckpointPlan &plan) noexcept;

/// Pass 2: noexcept zero-allocation commit of validated S2 checkpoint bytes into pre-reserved `vol`.
/// Uses NEON vdupq_n_u32 fill + sparse scatter for ClampedMaskF32 bricks and sets full-dirty resync.
void apply_sdf_checkpoint(
	SdfVolume &vol,
	std::span<const uint8_t> in_bytes,
	const SdfCheckpointPlan &plan) noexcept;

} // namespace boil::geom

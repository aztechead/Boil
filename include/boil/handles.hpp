// Boil Physics Engine — Layer 0 Strongly-Typed Handles & Identifiers
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>

#include <cstdint>

namespace boil {

inline constexpr uint32_t kInvalidIndex = 0xFFFF'FFFFu;
inline constexpr uint64_t kEmptySubShapeId = 0xFFFF'FFFF'FFFF'FFFFull;

template <typename Tag>
struct Handle {
	uint32_t index = kInvalidIndex;
	uint32_t generation = 0u;

	[[nodiscard]] constexpr bool is_valid() const noexcept { return index != kInvalidIndex; }
	[[nodiscard]] explicit constexpr operator bool() const noexcept { return is_valid(); }
	[[nodiscard]] constexpr bool operator==(const Handle &) const noexcept = default;

	[[nodiscard]] static constexpr Handle invalid() noexcept { return Handle{}; }
	[[nodiscard]] static constexpr Handle make(uint32_t idx, uint32_t gen) noexcept {
		return Handle{idx, gen};
	}
};

struct BodyTag {};
struct ShapeTag {};
struct ConstraintTag {};
struct FrameTag {};
struct TerrainTag {};
struct FemSolidTag {};
struct FluidTag {};
struct SoftBodyTag {};
struct HairTag {};
struct CharacterTag {};
struct VehicleTag {};
struct RagdollTag {};

using BodyHandle = Handle<BodyTag>;
using ShapeHandle = Handle<ShapeTag>;
using ConstraintHandle = Handle<ConstraintTag>;
using FrameHandle = Handle<FrameTag>;
using TerrainHandle = Handle<TerrainTag>;
using FemSolidHandle = Handle<FemSolidTag>;
using FluidHandle = Handle<FluidTag>;
using SoftBodyHandle = Handle<SoftBodyTag>;
using HairHandle = Handle<HairTag>;
using CharacterHandle = Handle<CharacterTag>;
using VehicleHandle = Handle<VehicleTag>;
using RagdollHandle = Handle<RagdollTag>;

/// 64-bit hierarchical sub-shape path (eliminates Jolt's 32-bit SubShapeID ceiling).
struct SubShapeId {
	uint64_t bits = kEmptySubShapeId;

	[[nodiscard]] constexpr bool is_empty() const noexcept { return bits == kEmptySubShapeId; }
	[[nodiscard]] constexpr bool operator==(const SubShapeId &) const noexcept = default;

	[[nodiscard]] static constexpr SubShapeId empty() noexcept { return SubShapeId{kEmptySubShapeId}; }
};

using MaterialId = uint32_t;
using CollisionLayer = uint16_t;
using CollisionMask = uint64_t;

inline constexpr MaterialId kDefaultMaterialId = 0u;
inline constexpr CollisionLayer kDefaultLayer = 0u;
inline constexpr CollisionMask kAllLayersMask = 0xFFFF'FFFF'FFFF'FFFFull;

} // namespace boil

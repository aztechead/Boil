// Boil Physics Engine — Layer 2 Pure Geometry Core Value Types
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/types.hpp>

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"

#include <cstdint>

namespace boil::geom {

enum class ShapeKind : uint8_t {
	Empty = 0,
	Sphere = 1,
	Box = 2,
	Capsule = 3,
	TaperedCapsule = 4,
	Cylinder = 5,
	TaperedCylinder = 6,
	Triangle = 7,
	Plane = 8,
	ConvexHull = 9,
	TriangleMesh = 10,
	Compound = 11,
	HeightField = 12,
	SdfVolume = 13,
	Scaled = 14,
	Transformed = 15,
	OffsetCom = 16,
	SphericalTerrain = 17,
};

struct alignas(16) LocalBounds {
	math::SimdVec3 min;
	math::SimdVec3 max;

	[[nodiscard]] static LocalBounds empty() noexcept {
		constexpr float kInf = 1.0e30f;
		return LocalBounds{
			math::SimdVec3::splat(kInf),
			math::SimdVec3::splat(-kInf),
		};
	}

	[[nodiscard]] bool is_valid() const noexcept {
		return min.x() <= max.x() && min.y() <= max.y() && min.z() <= max.z();
	}

	void expand(math::SimdVec3 p) noexcept {
		min = math::SimdVec3::min(min, p);
		max = math::SimdVec3::max(max, p);
	}

	void expand(const LocalBounds &other) noexcept {
		min = math::SimdVec3::min(min, other.min);
		max = math::SimdVec3::max(max, other.max);
	}

	[[nodiscard]] math::SimdVec3 center() const noexcept {
		return (min + max) * 0.5f;
	}

	[[nodiscard]] math::SimdVec3 half_extents() const noexcept {
		return (max - min) * 0.5f;
	}

	[[nodiscard]] bool overlaps(const LocalBounds &other) const noexcept {
		return min.x() <= other.max.x() && max.x() >= other.min.x() &&
		       min.y() <= other.max.y() && max.y() >= other.min.y() &&
		       min.z() <= other.max.z() && max.z() >= other.min.z();
	}

	[[nodiscard]] float surface_area() const noexcept {
		const math::SimdVec3 e = max - min;
		return 2.0f * (e.x() * e.y() + e.y() * e.z() + e.z() * e.x());
	}
};

/// Mass and central inertia tensor about `center_of_mass` (SI: kg, m, kg*m^2).
struct alignas(16) MassProperties {
	float mass = 0.0f;
	float volume = 0.0f;
	math::SimdVec3 center_of_mass = math::SimdVec3::zero();
	math::SimdMat44 inertia = math::SimdMat44::identity();
};

struct alignas(16) Ray3f {
	math::SimdVec3 origin = math::SimdVec3::zero();
	math::SimdVec3 direction = math::SimdVec3(0.0f, 0.0f, 1.0f);
	float max_t = 1.0e30f;
};

struct alignas(16) RayHit {
	bool hit = false;
	float t = 1.0e30f;
	math::SimdVec3 normal = math::SimdVec3::zero();
	SubShapeId sub_shape = SubShapeId::empty();
	MaterialId material_id = kDefaultMaterialId;
};

struct alignas(16) ClosestPointResult {
	math::SimdVec3 point = math::SimdVec3::zero();
	math::SimdVec3 normal = math::SimdVec3::zero();
	float signed_distance = 0.0f;
	SubShapeId sub_shape = SubShapeId::empty();
	MaterialId material_id = kDefaultMaterialId;
};

struct alignas(16) ContactPatch {
	static constexpr uint32_t kMaxPoints = 4u;

	math::SimdVec3 normal = math::SimdVec3::zero(); // A -> B
	float penetration = 0.0f;
	uint32_t count = 0u;
	math::SimdVec3 points_a[kMaxPoints] = {};
	math::SimdVec3 points_b[kMaxPoints] = {};
	uint32_t feature_ids[kMaxPoints] = {}; // 0 = unset (fallback to quantized hash)
};

/// 64-bit hierarchical SubShapeId encoder/decoder (LSB-first path encoding).
struct SubShapeIdBuilder {
	uint64_t bits = kEmptySubShapeId;
	uint32_t bit_offset = 0u;

	[[nodiscard]] bool push(uint32_t value, uint32_t num_bits) noexcept {
		if (num_bits == 0u) {
			return true;
		}
		if (num_bits > 32u || bit_offset + num_bits > 64u) {
			return false;
		}
		const uint64_t mask = (num_bits == 64u) ? ~0ull : ((1ull << num_bits) - 1ull);
		bits &= ~(mask << bit_offset);
		bits |= (static_cast<uint64_t>(value) & mask) << bit_offset;
		bit_offset += num_bits;
		return true;
	}

	[[nodiscard]] SubShapeId finish() const noexcept { return SubShapeId{bits}; }
};

struct SubShapeIdReader {
	uint64_t bits = kEmptySubShapeId;

	[[nodiscard]] uint32_t pop(uint32_t num_bits) noexcept {
		if (num_bits == 0u) {
			return 0u;
		}
		const uint64_t mask = (1ull << num_bits) - 1ull;
		const uint32_t val = static_cast<uint32_t>(bits & mask);
		bits = (bits >> num_bits) | (~0ull << (64u - num_bits));
		return val;
	}

	[[nodiscard]] bool is_empty() const noexcept { return bits == kEmptySubShapeId; }
};

} // namespace boil::geom

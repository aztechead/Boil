// Boil Physics Engine — Layer 4 Spatial Indexing, Contact & Query Value Types
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/types.hpp>

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_types.hpp"
#include "L3_matter/space_coord.hpp"

#include <cmath>
#include <cstdint>

namespace boil::spatial {

/// Interstellar-precision axis-aligned bounding box anchored at a SpacePos center.
/// Subtracting integer cells before comparing half-extents eliminates ULP collapse at 10^15 m+.
struct alignas(16) SpaceBounds {
	matter::SpacePos center = matter::SpacePos::origin();
	math::SimdDVec3 half_extents = math::SimdDVec3::splat(-1.0);

	[[nodiscard]] static SpaceBounds empty() noexcept { return SpaceBounds{}; }

	[[nodiscard]] static SpaceBounds from_center_extents(
		const matter::SpacePos &c, math::SimdDVec3 he) noexcept {
		return SpaceBounds{c, he};
	}

	[[nodiscard]] static SpaceBounds from_local_bounds(
		const matter::SpacePos &body_pos,
		const math::DQuat &body_rot,
		const geom::LocalBounds &lb) noexcept {
		if (!lb.is_valid()) {
			return empty();
		}
		const math::SimdDVec3 lc = math::SimdDVec3::from_vec3f(lb.center());
		const math::SimdDVec3 he = math::SimdDVec3::from_vec3f(lb.half_extents());
		const math::SimdDVec3 wc_off = body_rot.rotate(lc);
		const math::SimdDVec3 rx = body_rot.rotate(math::SimdDVec3(1.0, 0.0, 0.0));
		const math::SimdDVec3 ry = body_rot.rotate(math::SimdDVec3(0.0, 1.0, 0.0));
		const math::SimdDVec3 rz = body_rot.rotate(math::SimdDVec3(0.0, 0.0, 1.0));
		const double ex = std::abs(rx.x()) * he.x() + std::abs(ry.x()) * he.y() + std::abs(rz.x()) * he.z();
		const double ey = std::abs(rx.y()) * he.x() + std::abs(ry.y()) * he.y() + std::abs(rz.y()) * he.z();
		const double ez = std::abs(rx.z()) * he.x() + std::abs(ry.z()) * he.y() + std::abs(rz.z()) * he.z();
		return SpaceBounds{body_pos.translated(wc_off), math::SimdDVec3(ex, ey, ez)};
	}

	[[nodiscard]] bool is_valid() const noexcept {
		return half_extents.x() >= 0.0 && half_extents.y() >= 0.0 && half_extents.z() >= 0.0;
	}

	[[nodiscard]] bool overlaps(const SpaceBounds &other) const noexcept {
		if (!is_valid() || !other.is_valid()) {
			return false;
		}
		const math::SimdDVec3 d = (center - other.center).abs();
		const math::SimdDVec3 sum = half_extents + other.half_extents;
		return d.x() <= sum.x() && d.y() <= sum.y() && d.z() <= sum.z();
	}

	[[nodiscard]] bool contains_point(const matter::SpacePos &p) const noexcept {
		if (!is_valid()) {
			return false;
		}
		const math::SimdDVec3 d = (p - center).abs();
		return d.x() <= half_extents.x() && d.y() <= half_extents.y() && d.z() <= half_extents.z();
	}

	void expand_to_include(const SpaceBounds &other) noexcept {
		if (!other.is_valid()) {
			return;
		}
		if (!is_valid()) {
			*this = other;
			return;
		}
		const math::SimdDVec3 rel = other.center - center;
		const math::SimdDVec3 min_rel = math::SimdDVec3::min(-half_extents, rel - other.half_extents);
		const math::SimdDVec3 max_rel = math::SimdDVec3::max(half_extents, rel + other.half_extents);
		const math::SimdDVec3 mid = (min_rel + max_rel) * 0.5;
		center.advance(mid);
		half_extents = (max_rel - min_rel) * 0.5;
	}

	void pad(double margin) noexcept {
		if (is_valid()) {
			half_extents = half_extents + math::SimdDVec3::splat(margin);
		}
	}

	[[nodiscard]] geom::LocalBounds to_local_bounds(const matter::SpacePos &origin_ref) const noexcept {
		const math::SimdDVec3 rel = center - origin_ref;
		const math::SimdDVec3 lo = rel - half_extents;
		const math::SimdDVec3 hi = rel + half_extents;
		return geom::LocalBounds{lo.to_vec3f(), hi.to_vec3f()};
	}
};

struct BroadPhasePair {
	uint32_t slot_a = kInvalidIndex;
	uint32_t slot_b = kInvalidIndex;

	[[nodiscard]] constexpr bool operator==(const BroadPhasePair &) const noexcept = default;
};

struct alignas(16) ContactPoint {
	math::SimdVec3 local_a = math::SimdVec3::zero(); // relative to manifold base_origin
	math::SimdVec3 local_b = math::SimdVec3::zero(); // relative to manifold base_origin
	float penetration = 0.0f;
	float normal_impulse = 0.0f;
	float tangent1_impulse = 0.0f;
	float tangent2_impulse = 0.0f;
	uint32_t feature_id = 0u;
};

struct alignas(16) ContactManifold {
	static constexpr uint32_t kMaxPoints = 4u;

	uint32_t slot_a = kInvalidIndex;
	uint32_t slot_b = kInvalidIndex;
	SubShapeId sub_a = SubShapeId::empty();
	SubShapeId sub_b = SubShapeId::empty();
	matter::SpacePos base_origin = matter::SpacePos::origin();
	math::SimdVec3 normal = math::SimdVec3::zero(); // unit normal A -> B
	uint32_t point_count = 0u;
	ContactPoint points[kMaxPoints] = {};
	float friction_static = 0.5f;
	float friction_kinetic = 0.45f;
	float restitution = 0.0f;
	float friction_rolling = 0.0f;
	float friction_spin = 0.0f;
	uint32_t cache_slot = kInvalidIndex;
	MaterialId mat_a = kInvalidIndex;
	MaterialId mat_b = kInvalidIndex;
};

struct SpaceRay {
	matter::SpacePos origin = matter::SpacePos::origin();
	math::SimdDVec3 direction = math::SimdDVec3(0.0, 0.0, 1.0);
	double max_t = 1.0e30;
};

struct SpaceRayHit {
	bool hit = false;
	double t = 1.0e30;
	BodyHandle body = BodyHandle::invalid();
	uint32_t body_slot = kInvalidIndex;
	SubShapeId sub_shape = SubShapeId::empty();
	MaterialId material_id = kDefaultMaterialId;
	matter::SpacePos point = matter::SpacePos::origin();
	math::SimdVec3 normal = math::SimdVec3::zero();
};

struct QueryFilter {
	CollisionMask layer_mask = kAllLayersMask;
	BodyHandle ignore_body = BodyHandle::invalid();
	bool include_static = true;
	bool include_dynamic = true;
	bool include_kinematic = true;
	bool include_sensors = true;
	bool cull_backfaces = false;
};

struct CcdHit {
	bool hit = false;
	bool initial_overlap = false;
	float toi = 1.0f;
	uint32_t slot_a = kInvalidIndex;
	uint32_t slot_b = kInvalidIndex;
	SubShapeId sub_a = SubShapeId::empty();
	SubShapeId sub_b = SubShapeId::empty();
	matter::SpacePos contact_point = matter::SpacePos::origin();
	math::SimdVec3 normal = math::SimdVec3::zero();
	MaterialId material_id = kInvalidIndex;
};

} // namespace boil::spatial

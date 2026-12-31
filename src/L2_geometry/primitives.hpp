// Boil Physics Engine — Layer 2 Analytic Convex Primitives & Fast Collision Dispatch
// SPDX-License-Identifier: MIT

#pragma once

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_types.hpp"

#include <boil/platform.hpp>
#include <boil/units.hpp>

#include <cstdint>

namespace boil::geom {

struct SphereDesc {
	float radius = 0.5f;
};

struct alignas(16) BoxDesc {
	math::SimdVec3 half_extents = math::SimdVec3::splat(0.5f);
	float convex_radius = 0.0f;
};

/// Capsule aligned along the local Y axis (segment from -half_height to +half_height).
struct CapsuleDesc {
	float half_height = 0.5f;
	float radius = 0.25f;
};

/// Tapered capsule aligned along local Y (top sphere at +half_height, bottom at -half_height).
struct TaperedCapsuleDesc {
	float half_height = 0.5f;
	float top_radius = 0.25f;
	float bottom_radius = 0.5f;
};

/// Cylinder aligned along local Y (total height = 2 * half_height).
struct CylinderDesc {
	float half_height = 0.5f;
	float radius = 0.5f;
	float convex_radius = 0.0f;
};

/// Tapered cylinder / frustum aligned along local Y (total height = 2 * half_height).
struct TaperedCylinderDesc {
	float half_height = 0.5f;
	float top_radius = 0.25f;
	float bottom_radius = 0.5f;
	float convex_radius = 0.0f;
};

struct alignas(16) TriangleDesc {
	math::SimdVec3 v0 = math::SimdVec3::zero();
	math::SimdVec3 v1 = math::SimdVec3::unit_x();
	math::SimdVec3 v2 = math::SimdVec3::unit_y();
};

/// Half-space plane: dot(normal, x) + constant >= 0 is outside, < 0 is solid.
struct alignas(16) PlaneDesc {
	math::SimdVec3 normal = math::SimdVec3::unit_y();
	float constant = 0.0f;
};

/// Tagged union of pure analytic convex primitives (zero virtual dispatch, trivially copyable).
struct alignas(16) ConvexPrimitive {
	ShapeKind kind = ShapeKind::Empty;

	union Payload {
		SphereDesc sphere;
		BoxDesc box;
		CapsuleDesc capsule;
		TaperedCapsuleDesc tapered_capsule;
		CylinderDesc cylinder;
		TaperedCylinderDesc tapered_cylinder;
		TriangleDesc triangle;
		PlaneDesc plane;

		constexpr Payload() noexcept : sphere{} {}
	} data{};

	[[nodiscard]] static ConvexPrimitive make_sphere(float radius) noexcept {
		ConvexPrimitive p;
		p.kind = ShapeKind::Sphere;
		p.data.sphere = SphereDesc{radius};
		return p;
	}

	[[nodiscard]] static ConvexPrimitive make_box(math::SimdVec3 half_extents, float convex_radius = 0.0f) noexcept {
		ConvexPrimitive p;
		p.kind = ShapeKind::Box;
		p.data.box = BoxDesc{half_extents, convex_radius};
		return p;
	}

	[[nodiscard]] static ConvexPrimitive make_capsule(float half_height, float radius) noexcept {
		ConvexPrimitive p;
		p.kind = ShapeKind::Capsule;
		p.data.capsule = CapsuleDesc{half_height, radius};
		return p;
	}

	[[nodiscard]] static ConvexPrimitive make_tapered_capsule(
		float half_height, float top_radius, float bottom_radius) noexcept {
		ConvexPrimitive p;
		p.kind = ShapeKind::TaperedCapsule;
		p.data.tapered_capsule = TaperedCapsuleDesc{half_height, top_radius, bottom_radius};
		return p;
	}

	[[nodiscard]] static ConvexPrimitive make_cylinder(
		float half_height, float radius, float convex_radius = 0.0f) noexcept {
		ConvexPrimitive p;
		p.kind = ShapeKind::Cylinder;
		p.data.cylinder = CylinderDesc{half_height, radius, convex_radius};
		return p;
	}

	[[nodiscard]] static ConvexPrimitive make_tapered_cylinder(
		float half_height, float top_radius, float bottom_radius, float convex_radius = 0.0f) noexcept {
		ConvexPrimitive p;
		p.kind = ShapeKind::TaperedCylinder;
		p.data.tapered_cylinder = TaperedCylinderDesc{half_height, top_radius, bottom_radius, convex_radius};
		return p;
	}

	[[nodiscard]] static ConvexPrimitive make_triangle(
		math::SimdVec3 v0, math::SimdVec3 v1, math::SimdVec3 v2) noexcept {
		ConvexPrimitive p;
		p.kind = ShapeKind::Triangle;
		p.data.triangle = TriangleDesc{v0, v1, v2};
		return p;
	}

	[[nodiscard]] static ConvexPrimitive make_plane(math::SimdVec3 normal, float constant) noexcept {
		ConvexPrimitive p;
		p.kind = ShapeKind::Plane;
		p.data.plane = PlaneDesc{normal, constant};
		return p;
	}
};

// Pure geometric queries (local space).
[[nodiscard]] LocalBounds local_bounds(const ConvexPrimitive &prim) noexcept;
[[nodiscard]] math::SimdVec3 support_point(const ConvexPrimitive &prim, math::SimdVec3 dir) noexcept;
[[nodiscard]] math::SimdVec3 support_point_world(
	const ConvexPrimitive &prim, const math::SimdMat44 &tf, math::SimdVec3 world_dir) noexcept;
[[nodiscard]] MassProperties mass_properties(const ConvexPrimitive &prim, float density) noexcept;
[[nodiscard]] ClosestPointResult closest_point(const ConvexPrimitive &prim, math::SimdVec3 p) noexcept;
[[nodiscard]] RayHit ray_cast(const ConvexPrimitive &prim, const Ray3f &ray) noexcept;

// Fast analytic narrowphase paths (world space; normal always points A -> B).
[[nodiscard]] ContactPatch collide_sphere_sphere(
	const SphereDesc &a, const math::SimdMat44 &tf_a,
	const SphereDesc &b, const math::SimdMat44 &tf_b) noexcept;

[[nodiscard]] ContactPatch collide_sphere_box(
	const SphereDesc &a, const math::SimdMat44 &tf_a,
	const BoxDesc &b, const math::SimdMat44 &tf_b) noexcept;

[[nodiscard]] ContactPatch collide_sphere_capsule(
	const SphereDesc &a, const math::SimdMat44 &tf_a,
	const CapsuleDesc &b, const math::SimdMat44 &tf_b) noexcept;

[[nodiscard]] ContactPatch collide_capsule_capsule(
	const CapsuleDesc &a, const math::SimdMat44 &tf_a,
	const CapsuleDesc &b, const math::SimdMat44 &tf_b) noexcept;

[[nodiscard]] ContactPatch collide_box_box_sat(
	const BoxDesc &a, const math::SimdMat44 &tf_a,
	const BoxDesc &b, const math::SimdMat44 &tf_b,
	float contact_slop = 1.0e-3f) noexcept;

[[nodiscard]] ContactPatch collide_convex_plane(
	const ConvexPrimitive &convex, const math::SimdMat44 &tf_convex,
	const PlaneDesc &plane, const math::SimdMat44 &tf_plane,
	float contact_slop = 1.0e-3f) noexcept;

/// Closest points between two 3D line segments [a0, a1] and [b0, b1].
void closest_points_segment_segment(
	math::SimdVec3 a0, math::SimdVec3 a1,
	math::SimdVec3 b0, math::SimdVec3 b1,
	float &out_s, float &out_t,
	math::SimdVec3 &out_ca, math::SimdVec3 &out_cb) noexcept;

} // namespace boil::geom

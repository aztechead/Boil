// Boil Physics Engine — Layer 2 GJK, EPA, Linear Shape Cast & Polygon Clipping
// SPDX-License-Identifier: MIT

#pragma once

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/shape_types.hpp"

#include <boil/platform.hpp>

#include <cstdint>

namespace boil::geom {

/// Non-virtual generic convex support wrapper (function pointer + opaque context).
struct SupportFn {
	using Callback = math::SimdVec3 (*)(const void *ctx, math::SimdVec3 dir) noexcept;

	const void *ctx = nullptr;
	Callback fn = nullptr;

	[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 operator()(math::SimdVec3 dir) const noexcept {
		return fn(ctx, dir);
	}
};

struct alignas(16) GjkResult {
	bool intersecting = false;
	float distance = 0.0f;
	math::SimdVec3 point_a = math::SimdVec3::zero();
	math::SimdVec3 point_b = math::SimdVec3::zero();
	math::SimdVec3 separating_axis = math::SimdVec3::zero(); // A -> B
	uint32_t simplex_size = 0u;
	math::SimdVec3 simplex_a[4] = {};
	math::SimdVec3 simplex_b[4] = {};
};

struct alignas(16) EpaResult {
	bool valid = false;
	float penetration = 0.0f;
	math::SimdVec3 normal = math::SimdVec3::zero(); // A -> B
	math::SimdVec3 point_a = math::SimdVec3::zero();
	math::SimdVec3 point_b = math::SimdVec3::zero();
};

struct alignas(16) ShapeCastResult {
	bool hit = false;
	float t = 1.0e30f; // Fraction in [0, 1] when hit == true
	math::SimdVec3 point_a = math::SimdVec3::zero();
	math::SimdVec3 point_b = math::SimdVec3::zero();
	math::SimdVec3 normal = math::SimdVec3::zero(); // A -> B
};

/// World-space transformed primitive support adapter (stack-allocated, zero heap usage).
struct TransformedPrimitiveSupport {
	const ConvexPrimitive *prim = nullptr;
	const math::SimdMat44 *tf = nullptr;

	[[nodiscard]] static math::SimdVec3 eval(const void *ctx, math::SimdVec3 dir) noexcept {
		const auto *self = static_cast<const TransformedPrimitiveSupport *>(ctx);
		return support_point_world(*self->prim, *self->tf, dir);
	}

	[[nodiscard]] SupportFn as_support() const noexcept {
		return SupportFn{this, &TransformedPrimitiveSupport::eval};
	}
};

/// GJK closest points / intersection test with Johnson/Voronoi simplex solver and cycle guard.
[[nodiscard]] GjkResult gjk_closest_points(
	SupportFn a,
	SupportFn b,
	math::SimdVec3 initial_dir = math::SimdVec3::unit_x(),
	float tolerance = 1.0e-5f,
	uint32_t max_iterations = 64u) noexcept;

/// Expanding Polytope Algorithm initialized from a GJK intersecting simplex (handles 1..4 verts safely).
[[nodiscard]] EpaResult epa_penetration(
	SupportFn a,
	SupportFn b,
	const GjkResult &gjk,
	float tolerance = 2.0e-5f,
	uint32_t max_iterations = 64u) noexcept;

/// Conservative linear shape cast (TOI t in [0, max_t]) of convex A swept by `sweep_a_rel_b` against convex B.
/// Optional `radius_a`/`radius_b` enable Jolt-style split convex radius casting against core support functions.
/// When `skip_t0_overlap_check` is true (or `radius_a + radius_b > 0`), unresolved t=0 overlaps set
/// `*out_unresolved_t0 = true` instead of calling GJK+EPA on core supports.
[[nodiscard]] ShapeCastResult gjk_cast_shape(
	SupportFn a,
	SupportFn b,
	math::SimdDVec3 sweep_a_rel_b,
	float tolerance = 1.0e-4f,
	uint32_t max_iterations = 64u,
	double max_t = 1.0,
	bool skip_t0_overlap_check = false,
	float radius_a = 0.0f,
	float radius_b = 0.0f,
	bool *out_unresolved_t0 = nullptr,
	double *out_t_f64 = nullptr) noexcept;

[[nodiscard]] inline ShapeCastResult gjk_cast_shape(
	SupportFn a,
	SupportFn b,
	math::SimdVec3 sweep_a_rel_b,
	float tolerance = 1.0e-4f,
	uint32_t max_iterations = 64u,
	double max_t = 1.0,
	bool skip_t0_overlap_check = false,
	float radius_a = 0.0f,
	float radius_b = 0.0f,
	bool *out_unresolved_t0 = nullptr,
	double *out_t_f64 = nullptr) noexcept
{
	return gjk_cast_shape(
		a, b, math::SimdDVec3::from_vec3f(sweep_a_rel_b), tolerance, max_iterations,
		max_t, skip_t0_overlap_check, radius_a, radius_b, out_unresolved_t0, out_t_f64);
}

/// Exact analytic linear shape cast of a bounded convex primitive swept by `sweep` against a plane.
[[nodiscard]] ShapeCastResult cast_convex_plane(
	const ConvexPrimitive &convex,
	const math::SimdMat44 &tf_convex,
	math::SimdVec3 sweep,
	const PlaneDesc &plane,
	const math::SimdMat44 &tf_plane) noexcept;

/// Sutherland-Hodgman clip of `in_poly` against half-space `dot(x - plane_origin, inward_normal) >= 0`.
[[nodiscard]] uint32_t clip_polygon_against_plane(
	const math::SimdVec3 *in_poly,
	uint32_t in_count,
	math::SimdVec3 plane_origin,
	math::SimdVec3 inward_normal,
	math::SimdVec3 *out_poly,
	uint32_t max_out) noexcept;

/// Sutherland-Hodgman clip of `in_poly` against extruded side planes of `ref_face` along `face_normal`.
[[nodiscard]] uint32_t clip_polygon_against_face(
	const math::SimdVec3 *in_poly,
	uint32_t in_count,
	const math::SimdVec3 *ref_face,
	uint32_t ref_count,
	math::SimdVec3 face_normal,
	math::SimdVec3 *out_poly,
	uint32_t max_out) noexcept;

/// Reduces candidate contact points to <= 4 preserving deepest point + maximum-area support quad.
void reduce_manifold_to_4(
	const math::SimdVec3 *points_a,
	const math::SimdVec3 *points_b,
	const float *depths,
	uint32_t count,
	math::SimdVec3 normal,
	ContactPatch &out_patch) noexcept;

/// Unified convex narrowphase dispatch: routes fast analytic paths first, then GJK+EPA fallback.
[[nodiscard]] ContactPatch collide_convex_pair(
	const ConvexPrimitive &a, const math::SimdMat44 &tf_a,
	const ConvexPrimitive &b, const math::SimdMat44 &tf_b) noexcept;

} // namespace boil::geom

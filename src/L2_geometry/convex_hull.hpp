// Boil Physics Engine — Layer 2 Robust 3D QuickHull Convex Hull
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_types.hpp"

#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <cstdint>
#include <span>

namespace boil::geom {

/// Result of exact uniform surface pressure integration over a closed convex polyhedron.
struct alignas(16) SurfacePressureResult {
	math::SimdVec3 net_force = math::SimdVec3::zero();
	math::SimdVec3 net_torque = math::SimdVec3::zero();
};

/// Closed 3D convex polyhedron built via double-precision QuickHull with coplanar face merging.
class ConvexHull {
public:
	struct Face {
		math::SimdVec3 normal = math::SimdVec3::zero(); // outward unit normal
		float d = 0.0f;                                 // plane offset: dot(normal, p) + d <= 0 inside
		uint32_t first_index = 0u;                      // offset into face_vertices() and face_neighbors()
		uint32_t vertex_count = 0u;                     // >= 3, CCW when viewed from outside
	};

	ConvexHull() noexcept = default;
	~ConvexHull() noexcept = default;

	ConvexHull(const ConvexHull &) = delete;
	ConvexHull &operator=(const ConvexHull &) = delete;
	ConvexHull(ConvexHull &&) noexcept = default;
	ConvexHull &operator=(ConvexHull &&) noexcept = default;

	/// Builds a closed outward-wound convex hull from `points`.
	/// Deduplicates points, filters interior points, merges coplanar triangles into convex polygons,
	/// and returns `ErrorCode::DegenerateGeometry` for fewer than 4 points, collinear, or coplanar inputs.
	[[nodiscard]] static Result<ConvexHull> build(
		std::span<const math::SimdVec3> points,
		float convex_radius = 0.0f) noexcept;

	/// Exact support vertex along `dir` (expanded along normalized `dir` by `convex_radius` if > 0).
	[[nodiscard]] math::SimdVec3 support_point(math::SimdVec3 dir) const noexcept;

	/// Writes up to `max_verts` CCW vertices of the face whose outward normal best aligns with `dir`.
	/// Returns the number of vertices written.
	[[nodiscard]] uint32_t supporting_face(
		math::SimdVec3 dir,
		math::SimdVec3 *out_verts,
		uint32_t max_verts) const noexcept;

	/// Exact Cyrus-Beck ray cast against the convex polyhedron half-spaces.
	/// Works for arbitrary non-zero (not necessarily unit) ray directions.
	[[nodiscard]] RayHit ray_cast(const Ray3f &ray) const noexcept;

	/// True if `p` lies inside (or within `convex_radius + tolerance` of) every outward face plane.
	[[nodiscard]] bool contains_point(math::SimdVec3 p, float tolerance = 1.0e-5f) const noexcept;

	/// Exact signed distance from `p` to the hull surface (negative inside), minus `convex_radius`.
	[[nodiscard]] float signed_distance(math::SimdVec3 p) const noexcept;

	/// Exact closest surface point, outward normal, and signed distance (accounting for `convex_radius`).
	[[nodiscard]] ClosestPointResult closest_point(math::SimdVec3 p) const noexcept;

	/// Exact signed-tetrahedron volume (m^3) of the closed polyhedron core.
	[[nodiscard]] float volume() const noexcept { return m_volume; }

	/// Exact signed-tetrahedron centroid (m) of the closed polyhedron core.
	[[nodiscard]] math::SimdVec3 centroid() const noexcept { return m_centroid; }

	/// Exact mass, volume, center of mass, and central inertia tensor about `centroid()` for `density` (kg/m^3).
	[[nodiscard]] MassProperties mass_properties(float density = 1.0f) const noexcept;

	/// Exact uniform surface pressure quadrature `oint (-p * n) dA` and torque `oint ((r - pivot) x (-p * n)) dA`.
	/// On any closed outward-wound polyhedron both vanish to floating-point precision.
	[[nodiscard]] SurfacePressureResult compute_surface_pressure(
		float pressure = 1.0f,
		math::SimdVec3 pivot = math::SimdVec3::zero()) const noexcept;

	[[nodiscard]] bool valid() const noexcept { return m_vertices.size() >= 4u && m_faces.size() >= 4u; }
	[[nodiscard]] float convex_radius() const noexcept { return m_convex_radius; }
	[[nodiscard]] const LocalBounds &bounds() const noexcept { return m_bounds; }
	[[nodiscard]] uint32_t vertex_count() const noexcept { return static_cast<uint32_t>(m_vertices.size()); }
	[[nodiscard]] uint32_t face_count() const noexcept { return static_cast<uint32_t>(m_faces.size()); }
	[[nodiscard]] std::span<const math::SimdVec3> vertices() const noexcept { return m_vertices.span(); }
	[[nodiscard]] std::span<const Face> faces() const noexcept { return m_faces.span(); }
	[[nodiscard]] std::span<const uint32_t> face_vertices() const noexcept { return m_face_vertices.span(); }
	[[nodiscard]] std::span<const uint32_t> face_neighbors() const noexcept { return m_face_neighbors.span(); }
	[[nodiscard]] const Face &get_face(uint32_t index) const noexcept { return m_faces[index]; }

private:
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> m_vertices;
	core::AlignedBuffer<Face, BOIL_SIMD_ALIGN> m_faces;
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> m_face_vertices;
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> m_face_neighbors;
	LocalBounds m_bounds = LocalBounds::empty();
	math::SimdVec3 m_centroid = math::SimdVec3::zero();
	math::SimdMat44 m_unit_inertia = math::SimdMat44::identity();
	float m_volume = 0.0f;
	float m_convex_radius = 0.0f;
};

} // namespace boil::geom

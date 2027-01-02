// Boil Physics Engine — Layer 2 Triangle Mesh, Compound Layout & Decorator Transforms
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/bvh4.hpp"
#include "L2_geometry/shape_types.hpp"

#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <cstdint>
#include <span>

namespace boil::geom {

/// Indexed triangle with precomputed 3-bit active-edge mask to suppress ghost ridges.
/// Bit 0: edge (i0, i1), Bit 1: edge (i1, i2), Bit 2: edge (i2, i0).
/// Full packed front/back/boundary flags (bits 0..2 front, 3..5 back, 6 boundary) live in
/// `TriangleMesh::packed_active_edges()` with zero struct size growth on `IndexedTriangle`.
struct IndexedTriangle {
	uint32_t i0 = 0u;
	uint32_t i1 = 0u;
	uint32_t i2 = 0u;
	MaterialId material_id = kDefaultMaterialId;
	uint8_t active_edges = 0x07u;
};

/// Packed per-triangle edge classification flags returned by `TriangleMesh::packed_active_edges()`.
inline constexpr uint8_t kActiveEdgeFrontMask = 0x07u;   // bits 0..2: front-side active edges
inline constexpr uint8_t kActiveEdgeBackShift = 3u;      // bits 3..5: back-side active edges
inline constexpr uint8_t kActiveEdgeBackMask = 0x38u;
inline constexpr uint8_t kActiveEdgeBoundaryBit = 0x40u; // bit 6: triangle has >= 1 boundary edge

/// Transforms a local-space AABB by non-uniform scale, quaternion rotation, and translation (Arvo method).
[[nodiscard]] LocalBounds transform_bounds(
	const LocalBounds &local_bounds,
	math::SimdVec3 pos,
	math::SimdQuat rot,
	math::SimdVec3 scale = math::SimdVec3(1.0f, 1.0f, 1.0f)) noexcept;

/// Decorator transform helper for `ShapeKind::Scaled` (supports non-uniform and reflected scale).
struct alignas(16) ScaledTransform {
	math::SimdVec3 scale = math::SimdVec3(1.0f, 1.0f, 1.0f);

	[[nodiscard]] math::SimdVec3 to_parent_point(math::SimdVec3 child_p) const noexcept { return child_p * scale; }
	[[nodiscard]] math::SimdVec3 to_child_point(math::SimdVec3 parent_p) const noexcept { return parent_p / scale; }
	[[nodiscard]] math::SimdVec3 to_parent_normal(math::SimdVec3 child_n) const noexcept {
		return (child_n / scale).normalized_or(child_n);
	}
	[[nodiscard]] LocalBounds transform_bounds(const LocalBounds &child_bounds) const noexcept {
		return ::boil::geom::transform_bounds(child_bounds, math::SimdVec3::zero(), math::SimdQuat::identity(), scale);
	}
	/// Leaves direction unnormalized so parametric `t` matches identically in parent and child space.
	[[nodiscard]] Ray3f to_child_ray(const Ray3f &parent_ray) const noexcept {
		return Ray3f{parent_ray.origin / scale, parent_ray.direction / scale, parent_ray.max_t};
	}
	[[nodiscard]] RayHit to_parent_hit(const RayHit &child_hit) const noexcept {
		RayHit out = child_hit;
		if (out.hit) {
			out.normal = to_parent_normal(child_hit.normal);
		}
		return out;
	}
};

/// Decorator transform helper for `ShapeKind::Transformed` (rigid rotation + translation).
struct alignas(16) RigidTransform {
	math::SimdVec3 pos = math::SimdVec3::zero();
	math::SimdQuat rot = math::SimdQuat::identity();

	[[nodiscard]] math::SimdVec3 to_parent_point(math::SimdVec3 child_p) const noexcept {
		return rot.rotate(child_p) + pos;
	}
	[[nodiscard]] math::SimdVec3 to_child_point(math::SimdVec3 parent_p) const noexcept {
		return rot.inv_rotate(parent_p - pos);
	}
	[[nodiscard]] math::SimdVec3 to_parent_dir(math::SimdVec3 child_d) const noexcept { return rot.rotate(child_d); }
	[[nodiscard]] math::SimdVec3 to_child_dir(math::SimdVec3 parent_d) const noexcept { return rot.inv_rotate(parent_d); }
	[[nodiscard]] LocalBounds transform_bounds(const LocalBounds &child_bounds) const noexcept {
		return ::boil::geom::transform_bounds(child_bounds, pos, rot);
	}
	[[nodiscard]] Ray3f to_child_ray(const Ray3f &parent_ray) const noexcept {
		return Ray3f{to_child_point(parent_ray.origin), to_child_dir(parent_ray.direction), parent_ray.max_t};
	}
	[[nodiscard]] RayHit to_parent_hit(const RayHit &child_hit) const noexcept {
		RayHit out = child_hit;
		if (out.hit) {
			out.normal = to_parent_dir(child_hit.normal);
		}
		return out;
	}
	[[nodiscard]] RigidTransform compose(const RigidTransform &child) const noexcept {
		return RigidTransform{to_parent_point(child.pos), (rot * child.rot).normalized()};
	}
};

/// Decorator transform helper for `ShapeKind::OffsetCom`.
/// `com_offset` is the desired center-of-mass location expressed in child-local coordinates.
struct alignas(16) OffsetComTransform {
	math::SimdVec3 com_offset = math::SimdVec3::zero();

	[[nodiscard]] math::SimdVec3 to_parent_point(math::SimdVec3 child_p) const noexcept { return child_p - com_offset; }
	[[nodiscard]] math::SimdVec3 to_child_point(math::SimdVec3 parent_p) const noexcept { return parent_p + com_offset; }
	[[nodiscard]] LocalBounds transform_bounds(const LocalBounds &child_bounds) const noexcept {
		if (!child_bounds.is_valid()) {
			return LocalBounds::empty();
		}
		return LocalBounds{child_bounds.min - com_offset, child_bounds.max - com_offset};
	}
	[[nodiscard]] Ray3f to_child_ray(const Ray3f &parent_ray) const noexcept {
		return Ray3f{parent_ray.origin + com_offset, parent_ray.direction, parent_ray.max_t};
	}
	[[nodiscard]] RayHit to_parent_hit(const RayHit &child_hit) const noexcept { return child_hit; }
};

/// BVH4-accelerated static triangle mesh with 64-bit `SubShapeId` addressing and automatic active-edge classification.
class TriangleMesh {
public:
	/// Default cosine threshold (~5 degrees): coplanar shared edges with `dot(n0, n1) > cos(5 deg)` become inactive.
	static constexpr float kDefaultActiveEdgeCosThreshold = 0.9961947f;

	TriangleMesh() noexcept = default;
	~TriangleMesh() noexcept = default;

	TriangleMesh(const TriangleMesh &) = delete;
	TriangleMesh &operator=(const TriangleMesh &) = delete;
	TriangleMesh(TriangleMesh &&) noexcept = default;
	TriangleMesh &operator=(TriangleMesh &&) noexcept = default;

	/// Builds a BVH4-accelerated mesh and precomputes per-triangle normals and 3-bit `active_edges` masks.
	/// `SubShapeId` encodes triangle indices directly in 64 bits (eliminating the 32-bit SubShapeID ceiling).
	[[nodiscard]] static Result<TriangleMesh> build(
		std::span<const math::SimdVec3> vertices,
		std::span<const IndexedTriangle> triangles,
		float active_edge_cos_threshold = kDefaultActiveEdgeCosThreshold) noexcept;

	/// Exact Möller-Trumbore ray cast accelerated by 4-wide NEON BVH4 traversal.
	/// Supports arbitrary non-zero (not necessarily unit) ray directions.
	[[nodiscard]] RayHit ray_cast(const Ray3f &ray, bool cull_backfaces = false) const noexcept;

	/// Visits `SubShapeId` for every candidate triangle whose leaf bounds overlap `box` (100% recall).
	template <typename Visitor>
	void query_aabb(const LocalBounds &box, Visitor &&on_triangle) const noexcept {
		m_bvh.query_aabb(box, [&](uint32_t tri_idx) noexcept {
			return on_triangle(SubShapeId{static_cast<uint64_t>(tri_idx)});
		});
	}

	/// Visits `SubShapeId` for every candidate triangle whose leaf bounds overlap `swept_box` (100% recall).
	template <typename Visitor>
	void query_swept_aabb(const LocalBounds &swept_box, Visitor &&on_triangle) const noexcept {
		query_aabb(swept_box, on_triangle);
	}

	/// Visits `SubShapeId` for every candidate triangle whose leaf bounds overlap `(center, radius)` (100% recall).
	template <typename Visitor>
	void query_sphere(math::SimdVec3 center, float radius, Visitor &&on_triangle) const noexcept {
		m_bvh.query_sphere(center, radius, [&](uint32_t tri_idx) noexcept {
			return on_triangle(SubShapeId{static_cast<uint64_t>(tri_idx)});
		});
	}

	/// Exact closest point on the mesh within `max_distance`, projecting inactive-edge normals to the face normal
	/// so internal coplanar/concave seams never produce ghost ridges.
	[[nodiscard]] ClosestPointResult closest_point(
		math::SimdVec3 point,
		float max_distance = 1.0e30f) const noexcept;

	[[nodiscard]] bool valid() const noexcept { return !m_triangles.empty(); }
	[[nodiscard]] uint32_t vertex_count() const noexcept { return static_cast<uint32_t>(m_vertices.size()); }
	[[nodiscard]] uint32_t triangle_count() const noexcept { return static_cast<uint32_t>(m_triangles.size()); }

	[[nodiscard]] const IndexedTriangle &get_triangle(SubShapeId id) const noexcept {
		return m_triangles[static_cast<std::size_t>(id.bits)];
	}
	[[nodiscard]] bool try_get_triangle(SubShapeId id, IndexedTriangle &out_triangle) const noexcept {
		if (id.is_empty() || id.bits >= static_cast<uint64_t>(m_triangles.size())) {
			return false;
		}
		out_triangle = m_triangles[static_cast<std::size_t>(id.bits)];
		return true;
	}

	[[nodiscard]] math::SimdVec3 triangle_normal(uint32_t index) const noexcept { return m_tri_normals[index]; }
	[[nodiscard]] bool is_triangle_boundary(uint32_t index) const noexcept {
		return (m_active_edges_ext[index] & kActiveEdgeBoundaryBit) != 0u;
	}
	[[nodiscard]] std::span<const math::SimdVec3> vertices() const noexcept { return m_vertices.span(); }
	[[nodiscard]] std::span<const IndexedTriangle> triangles() const noexcept { return m_triangles.span(); }
	[[nodiscard]] std::span<const uint8_t> packed_active_edges() const noexcept { return m_active_edges_ext.span(); }
	[[nodiscard]] std::span<const math::SimdVec3> edge_pseudonormals() const noexcept { return m_edge_pseudonormals.span(); }
	[[nodiscard]] std::span<const math::SimdVec3> vertex_pseudonormals() const noexcept { return m_vert_pseudonormals.span(); }
	[[nodiscard]] std::span<const math::SimdVec3> triangle_e1() const noexcept { return m_tri_e1.span(); }
	[[nodiscard]] std::span<const math::SimdVec3> triangle_e2() const noexcept { return m_tri_e2.span(); }
	[[nodiscard]] std::span<const LocalBounds> triangle_bounds() const noexcept { return m_tri_bounds.span(); }
	[[nodiscard]] std::span<const float> triangle_max_radii() const noexcept { return m_tri_max_r.span(); }
	[[nodiscard]] const LocalBounds &bounds() const noexcept { return m_bvh.root_bounds(); }
	[[nodiscard]] const Bvh4Tree &bvh() const noexcept { return m_bvh; }

private:
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> m_vertices;
	core::AlignedBuffer<IndexedTriangle, BOIL_SIMD_ALIGN> m_triangles;
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> m_tri_normals;
	core::AlignedBuffer<uint8_t, 16> m_active_edges_ext;
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> m_edge_pseudonormals;
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> m_vert_pseudonormals;
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> m_tri_e1;
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> m_tri_e2;
	core::AlignedBuffer<LocalBounds, BOIL_SIMD_ALIGN> m_tri_bounds;
	core::AlignedBuffer<float, 16> m_tri_max_r;
	Bvh4Tree m_bvh;
};

/// Flat child entry for `CompoundLayout`.
struct alignas(16) CompoundChild {
	ShapeHandle shape = ShapeHandle::invalid();
	math::SimdVec3 pos = math::SimdVec3::zero();
	math::SimdQuat rot = math::SimdQuat::identity();
	math::SimdVec3 scale = math::SimdVec3(1.0f, 1.0f, 1.0f);
	LocalBounds child_bounds = LocalBounds::empty(); // in compound-local space
	MaterialId material_id = kInvalidIndex; // kInvalidIndex => inherit owning body's material
	uint32_t part_tag = 0u;
};

/// O(1) incremental FP64 parallel-axis mass, center-of-mass, and inertia accumulator about body origin.
struct IncrementalMassAccumulator {
	double total_mass = 0.0;
	double sx = 0.0;
	double sy = 0.0;
	double sz = 0.0;
	double j00 = 0.0;
	double j01 = 0.0;
	double j02 = 0.0;
	double j11 = 0.0;
	double j12 = 0.0;
	double j22 = 0.0;

	void reset() noexcept;
	void add_part(
		double mass,
		math::SimdDVec3 local_com,
		const math::SimdMat44 &inertia_about_part_com,
		const math::DQuat &local_rot = math::DQuat::identity()) noexcept;
	void remove_part(
		double mass,
		math::SimdDVec3 local_com,
		const math::SimdMat44 &inertia_about_part_com,
		const math::DQuat &local_rot = math::DQuat::identity()) noexcept;
	[[nodiscard]] MassProperties finalize() const noexcept;
};

/// BVH4-accelerated flat compound layout with 64-bit hierarchical `SubShapeId` child path encoding.
class CompoundLayout {
public:
	CompoundLayout() noexcept = default;
	~CompoundLayout() noexcept = default;

	CompoundLayout(const CompoundLayout &) = delete;
	CompoundLayout &operator=(const CompoundLayout &) = delete;
	CompoundLayout(CompoundLayout &&) noexcept = default;
	CompoundLayout &operator=(CompoundLayout &&) noexcept = default;

	[[nodiscard]] static Result<CompoundLayout> build(
		std::span<const CompoundChild> children,
		uint32_t max_leaf_items = Bvh4Tree::kDefaultMaxLeafItems) noexcept;

	/// Updates a child's transform and recomputes its compound-local AABB from `child_local_bounds`.
	/// Call `refit()` after updating one or more children.
	[[nodiscard]] Result<void> update_child_transform(
		uint32_t index,
		math::SimdVec3 pos,
		math::SimdQuat rot,
		math::SimdVec3 scale,
		const LocalBounds &child_local_bounds) noexcept;

	/// Returns whether child `index` is currently enabled in the packed active-child bitset.
	[[nodiscard]] bool is_child_enabled(uint32_t index) const noexcept {
		if (index >= static_cast<uint32_t>(m_children.size())) {
			return false;
		}
		return (m_enabled_words[index >> 6u] & (1ull << (index & 63u))) != 0ull;
	}

	/// Returns the number of currently enabled children in O(1).
	[[nodiscard]] uint32_t active_child_count() const noexcept { return m_active_child_count; }

	/// Enables or disables child `index` in O(1) bitset time and runs an O(log N) ancestor-only BVH4 refit.
	[[nodiscard]] Result<void> set_child_enabled(uint32_t index, bool enabled) noexcept;

	/// Refits the compound BVH4 over the current active child bounds.
	[[nodiscard]] Result<void> refit() noexcept;

	/// Encodes `child_index` into the lowest `child_id_bits()` bits above any nested `SubShapeIdBuilder`-encoded
	/// `leaf_sub_shape` (default `SubShapeId::empty()`).
	[[nodiscard]] SubShapeId encode_child_sub_shape(
		uint32_t child_index,
		SubShapeId leaf_sub_shape = SubShapeId::empty()) const noexcept;

	/// Decodes the child index from `id` (returns `kInvalidIndex` if empty or out of range) and writes
	/// the remaining parent-stripped `SubShapeId` into `out_leaf_sub_shape` when non-null.
	[[nodiscard]] uint32_t decode_child_sub_shape(
		SubShapeId id,
		SubShapeId *out_leaf_sub_shape = nullptr) const noexcept;

	/// Reverses `encode_child_sub_shape` using `m_child_id_bits`, returning false if empty or out of bounds.
	[[nodiscard]] bool decode_child_sub_shape(
		uint64_t sub_shape_id,
		uint32_t &out_child_index,
		uint64_t *out_remainder = nullptr) const noexcept;

	template <typename Visitor>
	void query_aabb(const LocalBounds &box, Visitor &&on_child) const noexcept {
		m_bvh.query_aabb(box, [&](uint32_t idx) noexcept {
			if (!is_child_enabled(idx) || !m_child_bounds[idx].overlaps(box)) {
				if constexpr (std::is_convertible_v<std::invoke_result_t<Visitor &, uint32_t>, bool>) {
					return true;
				} else {
					return;
				}
			}
			return on_child(idx);
		});
	}

	template <typename Visitor>
	void query_sphere(math::SimdVec3 center, float radius, Visitor &&on_child) const noexcept {
		const float r_sq = radius * radius;
		m_bvh.query_sphere(center, radius, [&](uint32_t idx) noexcept {
			if (!is_child_enabled(idx)) {
				if constexpr (std::is_convertible_v<std::invoke_result_t<Visitor &, uint32_t>, bool>) {
					return true;
				} else {
					return;
				}
			}
			const LocalBounds &b = m_child_bounds[idx];
			const math::SimdVec3 dx = math::SimdVec3::max(math::SimdVec3::max(b.min - center, math::SimdVec3::zero()), center - b.max);
			if (dx.length_sq() > r_sq) {
				if constexpr (std::is_convertible_v<std::invoke_result_t<Visitor &, uint32_t>, bool>) {
					return true;
				} else {
					return;
				}
			}
			return on_child(idx);
		});
	}

	template <typename RayChildFn>
	float query_ray(const Ray3f &ray, RayChildFn &&on_child) const noexcept {
		return m_bvh.query_ray(ray, [&](uint32_t idx, float &io_best_t) noexcept {
			if (!is_child_enabled(idx)) {
				return;
			}
			on_child(idx, io_best_t);
		});
	}

	[[nodiscard]] bool empty() const noexcept { return m_children.empty(); }
	[[nodiscard]] uint32_t child_count() const noexcept { return static_cast<uint32_t>(m_children.size()); }
	[[nodiscard]] uint32_t child_id_bits() const noexcept { return m_child_id_bits; }
	[[nodiscard]] const CompoundChild &child(uint32_t index) const noexcept { return m_children[index]; }
	[[nodiscard]] std::span<const CompoundChild> children() const noexcept { return m_children.span(); }
	[[nodiscard]] const LocalBounds &bounds() const noexcept { return m_local_bounds; }
	[[nodiscard]] const Bvh4Tree &bvh() const noexcept { return m_bvh; }

private:
	core::AlignedBuffer<CompoundChild, BOIL_SIMD_ALIGN> m_children;
	core::AlignedBuffer<LocalBounds, BOIL_SIMD_ALIGN> m_child_bounds;
	core::AlignedBuffer<LocalBounds, BOIL_SIMD_ALIGN> m_active_bounds;
	core::AlignedBuffer<uint64_t, 16> m_enabled_words;
	Bvh4Tree m_bvh;
	LocalBounds m_local_bounds = LocalBounds::empty();
	uint32_t m_active_child_count = 0u;
	uint32_t m_child_id_bits = 1u;
};

} // namespace boil::geom

// Boil Physics Engine — Layer 2 Triangle Mesh & Compound Layout Implementation
// SPDX-License-Identifier: MIT

#include "L2_geometry/triangle_mesh.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <vector>

namespace boil::geom {

namespace {

enum class TriFeature : uint8_t {
	Interior = 0,
	Edge0 = 1,
	Edge1 = 2,
	Edge2 = 3,
	Vert0 = 4,
	Vert1 = 5,
	Vert2 = 6,
};

struct EdgeRef {
	uint32_t v_min = 0u;
	uint32_t v_max = 0u;
	uint32_t tri_idx = 0u;
	uint8_t edge_idx = 0u;
	uint8_t reversed = 0u;
};

[[nodiscard]] inline uint32_t edge_opposite_vertex(const IndexedTriangle &tri, uint8_t edge_idx) noexcept {
	if (edge_idx == 0u) return tri.i2;
	if (edge_idx == 1u) return tri.i0;
	return tri.i1;
}

[[nodiscard]] inline uint8_t vertex_incident_edge_mask(TriFeature feat) noexcept {
	switch (feat) {
		case TriFeature::Vert0: return 0b101u; // edges (i0,i1) and (i2,i0)
		case TriFeature::Vert1: return 0b011u; // edges (i0,i1) and (i1,i2)
		case TriFeature::Vert2: return 0b110u; // edges (i1,i2) and (i2,i0)
		default: return 0u;
	}
}

/// Exact Moller-Trumbore ray-triangle intersection with small barycentric seam tolerance
/// so rays aimed directly at a shared internal mesh diagonal do not leak through.
[[nodiscard]] inline bool intersect_ray_triangle(
	const Ray3f &ray,
	math::SimdVec3 v0,
	math::SimdVec3 v1,
	math::SimdVec3 v2,
	float max_t,
	bool cull_backfaces,
	float &out_t,
	float &out_det) noexcept {
	constexpr float kDetEps = 1.0e-9f;
	constexpr float kBaryEps = 1.0e-6f;

	const math::SimdVec3 e1 = v1 - v0;
	const math::SimdVec3 e2 = v2 - v0;
	const math::SimdVec3 pvec = math::SimdVec3::cross(ray.direction, e2);
	const float det = math::SimdVec3::dot(e1, pvec);

	if (cull_backfaces) {
		if (det <= kDetEps) {
			return false;
		}
	} else {
		if (std::abs(det) <= kDetEps) {
			return false;
		}
	}

	const float inv_det = 1.0f / det;
	const math::SimdVec3 tvec = ray.origin - v0;
	const float u = math::SimdVec3::dot(tvec, pvec) * inv_det;
	if (u < -kBaryEps || u > 1.0f + kBaryEps) {
		return false;
	}

	const math::SimdVec3 qvec = math::SimdVec3::cross(tvec, e1);
	const float v = math::SimdVec3::dot(ray.direction, qvec) * inv_det;
	if (v < -kBaryEps || (u + v) > 1.0f + kBaryEps) {
		return false;
	}

	const float t = math::SimdVec3::dot(e2, qvec) * inv_det;
	if (t < 0.0f || t > max_t) {
		return false;
	}

	out_t = t;
	out_det = det;
	return true;
}

/// Ericson's Voronoi-region closest point on triangle `(a, b, c)` returning exact feature classification.
[[nodiscard]] inline math::SimdVec3 closest_point_on_triangle(
	math::SimdVec3 p,
	math::SimdVec3 a,
	math::SimdVec3 b,
	math::SimdVec3 c,
	TriFeature &out_feature) noexcept {
	const math::SimdVec3 ab = b - a;
	const math::SimdVec3 ac = c - a;
	const math::SimdVec3 ap = p - a;
	const float d1 = math::SimdVec3::dot(ab, ap);
	const float d2 = math::SimdVec3::dot(ac, ap);
	if (d1 <= 0.0f && d2 <= 0.0f) {
		out_feature = TriFeature::Vert0;
		return a;
	}

	const math::SimdVec3 bp = p - b;
	const float d3 = math::SimdVec3::dot(ab, bp);
	const float d4 = math::SimdVec3::dot(ac, bp);
	if (d3 >= 0.0f && d4 <= d3) {
		out_feature = TriFeature::Vert1;
		return b;
	}

	const float vc = d1 * d4 - d3 * d2;
	if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
		const float v = d1 / (d1 - d3);
		out_feature = TriFeature::Edge0;
		return a + ab * v;
	}

	const math::SimdVec3 cp = p - c;
	const float d5 = math::SimdVec3::dot(ab, cp);
	const float d6 = math::SimdVec3::dot(ac, cp);
	if (d6 >= 0.0f && d5 <= d6) {
		out_feature = TriFeature::Vert2;
		return c;
	}

	const float vb = d5 * d2 - d1 * d6;
	if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
		const float w = d2 / (d2 - d6);
		out_feature = TriFeature::Edge2;
		return a + ac * w;
	}

	const float va = d3 * d6 - d5 * d4;
	if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
		const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
		out_feature = TriFeature::Edge1;
		return b + (c - b) * w;
	}

	const float denom = va + vb + vc;
	if (denom <= 1.0e-20f) {
		out_feature = TriFeature::Vert0;
		return a;
	}
	const float inv_denom = 1.0f / denom;
	const float v = vb * inv_denom;
	const float w = vc * inv_denom;
	out_feature = TriFeature::Interior;
	return a + ab * v + ac * w;
}

} // namespace

LocalBounds transform_bounds(
	const LocalBounds &local_bounds,
	math::SimdVec3 pos,
	math::SimdQuat rot,
	math::SimdVec3 scale) noexcept {
	if (!local_bounds.is_valid()) {
		return LocalBounds::empty();
	}

	const math::SimdMat44 r = math::SimdMat44::from_quat(rot);
	const math::SimdVec3 c0 = math::SimdVec3(r.c[0]) * scale.x();
	const math::SimdVec3 c1 = math::SimdVec3(r.c[1]) * scale.y();
	const math::SimdVec3 c2 = math::SimdVec3(r.c[2]) * scale.z();

	const math::SimdVec3 local_center = local_bounds.center();
	const math::SimdVec3 local_ext = local_bounds.half_extents();

	const math::SimdVec3 world_center = pos + c0 * local_center.x() + c1 * local_center.y() + c2 * local_center.z();
	const math::SimdVec3 world_ext =
		c0.abs() * local_ext.x() + c1.abs() * local_ext.y() + c2.abs() * local_ext.z();

	return LocalBounds{world_center - world_ext, world_center + world_ext};
}

Result<TriangleMesh> TriangleMesh::build(
	std::span<const math::SimdVec3> vertices,
	std::span<const IndexedTriangle> triangles,
	float active_edge_cos_threshold) noexcept {
	if (vertices.empty() || triangles.empty()) {
		return ErrorCode::DegenerateGeometry;
	}
	if (!std::isfinite(active_edge_cos_threshold)) {
		return ErrorCode::InvalidArgument;
	}
	if (triangles.size() > static_cast<std::size_t>(kInvalidIndex - 1u)) {
		return ErrorCode::OutOfCapacity;
	}

	for (const math::SimdVec3 &v : vertices) {
		if (!v.is_finite()) {
			return ErrorCode::InvalidArgument;
		}
	}

	TriangleMesh mesh;
	if (mesh.m_vertices.try_resize(vertices.size()) != ErrorCode::Ok ||
	    mesh.m_triangles.try_resize(triangles.size()) != ErrorCode::Ok ||
	    mesh.m_tri_normals.try_resize(triangles.size()) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}

	for (std::size_t i = 0u; i < vertices.size(); ++i) {
		mesh.m_vertices[i] = vertices[i];
	}

	const uint32_t v_count = static_cast<uint32_t>(vertices.size());
	const uint32_t t_count = static_cast<uint32_t>(triangles.size());

	if (mesh.m_active_edges_ext.try_resize(t_count, 0x3Fu) != ErrorCode::Ok ||
	    mesh.m_edge_pseudonormals.try_resize(static_cast<std::size_t>(t_count) * 3u, math::SimdVec3::unit_y()) != ErrorCode::Ok ||
	    mesh.m_vert_pseudonormals.try_resize(v_count, math::SimdVec3::zero()) != ErrorCode::Ok ||
	    mesh.m_tri_e1.try_resize(t_count) != ErrorCode::Ok ||
	    mesh.m_tri_e2.try_resize(t_count) != ErrorCode::Ok ||
	    mesh.m_tri_bounds.try_resize(t_count) != ErrorCode::Ok ||
	    mesh.m_tri_max_r.try_resize(t_count, 0.0f) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}

	std::vector<EdgeRef> edges;
	edges.reserve(static_cast<std::size_t>(t_count) * 3u);

	auto accum_corner_pn = [&](uint32_t vi, math::SimdVec3 a, math::SimdVec3 b, math::SimdVec3 c, math::SimdVec3 nf) noexcept {
		const math::SimdVec3 u = (b - a).normalized_or(math::SimdVec3::zero(), 1.0e-12f);
		const math::SimdVec3 v = (c - a).normalized_or(math::SimdVec3::zero(), 1.0e-12f);
		mesh.m_vert_pseudonormals[vi] += nf * std::acos(std::clamp(math::SimdVec3::dot(u, v), -1.0f, 1.0f));
	};

	for (uint32_t ti = 0u; ti < t_count; ++ti) {
		const IndexedTriangle &src = triangles[ti];
		if (src.i0 >= v_count || src.i1 >= v_count || src.i2 >= v_count) {
			return ErrorCode::InvalidArgument;
		}
		IndexedTriangle dst = src;
		dst.active_edges = 0x07u; // Start with all front edges active; clear internal coplanar/concave seams below.
		mesh.m_triangles[ti] = dst;

		const math::SimdVec3 p0 = vertices[dst.i0];
		const math::SimdVec3 p1 = vertices[dst.i1];
		const math::SimdVec3 p2 = vertices[dst.i2];
		const math::SimdVec3 e1 = p1 - p0;
		const math::SimdVec3 e2 = p2 - p0;
		mesh.m_tri_e1[ti] = e1;
		mesh.m_tri_e2[ti] = e2;
		mesh.m_tri_bounds[ti] = LocalBounds{
			math::SimdVec3::min(math::SimdVec3::min(p0, p1), p2),
			math::SimdVec3::max(math::SimdVec3::max(p0, p1), p2)};
		mesh.m_tri_max_r[ti] = std::max({p0.length(), p1.length(), p2.length()});

		const math::SimdVec3 nf = math::SimdVec3::cross(e1, e2).normalized_or(math::SimdVec3::zero(), 1.0e-20f);
		mesh.m_tri_normals[ti] = nf;
		const std::size_t ep_base = static_cast<std::size_t>(ti) * 3u;
		mesh.m_edge_pseudonormals[ep_base + 0u] = nf;
		mesh.m_edge_pseudonormals[ep_base + 1u] = nf;
		mesh.m_edge_pseudonormals[ep_base + 2u] = nf;
		if (!nf.is_near_zero()) {
			accum_corner_pn(dst.i0, p0, p1, p2, nf);
			accum_corner_pn(dst.i1, p1, p2, p0, nf);
			accum_corner_pn(dst.i2, p2, p0, p1, nf);
		}

		const uint32_t edge_pairs[3][2] = {{dst.i0, dst.i1}, {dst.i1, dst.i2}, {dst.i2, dst.i0}};
		for (uint8_t e = 0u; e < 3u; ++e) {
			const uint32_t a = edge_pairs[e][0], c = edge_pairs[e][1];
			edges.push_back(EdgeRef{std::min(a, c), std::max(a, c), ti, e, static_cast<uint8_t>(a > c ? 1u : 0u)});
		}
	}

	for (uint32_t vi = 0u; vi < v_count; ++vi) {
		mesh.m_vert_pseudonormals[vi] = mesh.m_vert_pseudonormals[vi].normalized_or(math::SimdVec3::unit_y(), 1.0e-16f);
	}

	// Sort undirected edges deterministically to classify shared dihedral angles & Bærentzen–Aanæs pseudonormals.
	std::sort(edges.begin(), edges.end(), [](const EdgeRef &a, const EdgeRef &b) noexcept {
		if (a.v_min != b.v_min) return a.v_min < b.v_min;
		if (a.v_max != b.v_max) return a.v_max < b.v_max;
		if (a.tri_idx != b.tri_idx) return a.tri_idx < b.tri_idx;
		return a.edge_idx < b.edge_idx;
	});

	std::size_t idx = 0u;
	while (idx < edges.size()) {
		std::size_t end = idx + 1u;
		while (end < edges.size() && edges[end].v_min == edges[idx].v_min && edges[end].v_max == edges[idx].v_max) ++end;
		const std::size_t valence = end - idx;
		if (valence == 1u) {
			mesh.m_active_edges_ext[edges[idx].tri_idx] |= kActiveEdgeBoundaryBit;
		} else if (valence == 2u) {
			const EdgeRef &e0 = edges[idx];
			const EdgeRef &e1 = edges[idx + 1u];
			if (e0.tri_idx != e1.tri_idx && e0.reversed != e1.reversed) {
				const math::SimdVec3 n0 = mesh.m_tri_normals[e0.tri_idx];
				const math::SimdVec3 n1 = mesh.m_tri_normals[e1.tri_idx];
				if (!n0.is_near_zero() && !n1.is_near_zero()) {
					const math::SimdVec3 pn_e = (n0 + n1).normalized_or(n0, 1.0e-12f);
					mesh.m_edge_pseudonormals[static_cast<std::size_t>(e0.tri_idx) * 3u + e0.edge_idx] = pn_e;
					mesh.m_edge_pseudonormals[static_cast<std::size_t>(e1.tri_idx) * 3u + e1.edge_idx] = pn_e;
					const float cos_angle = std::clamp(math::SimdVec3::dot(n0, n1), -1.0f, 1.0f);
					const math::SimdVec3 shared_v = vertices[e0.v_min];
					const math::SimdVec3 opp0 = vertices[edge_opposite_vertex(mesh.m_triangles[e0.tri_idx], e0.edge_idx)];
					const math::SimdVec3 opp1 = vertices[edge_opposite_vertex(mesh.m_triangles[e1.tri_idx], e1.edge_idx)];
					const float side0 = math::SimdVec3::dot(n1, opp0 - shared_v);
					const float side1 = math::SimdVec3::dot(n0, opp1 - shared_v);
					if (cos_angle > active_edge_cos_threshold) {
						mesh.m_triangles[e0.tri_idx].active_edges &= static_cast<uint8_t>(~(1u << e0.edge_idx));
						mesh.m_triangles[e1.tri_idx].active_edges &= static_cast<uint8_t>(~(1u << e1.edge_idx));
						mesh.m_active_edges_ext[e0.tri_idx] &= static_cast<uint8_t>(~((1u << e0.edge_idx) | (1u << (e0.edge_idx + kActiveEdgeBackShift))));
						mesh.m_active_edges_ext[e1.tri_idx] &= static_cast<uint8_t>(~((1u << e1.edge_idx) | (1u << (e1.edge_idx + kActiveEdgeBackShift))));
					} else {
						if (side1 > 0.0f) {
							mesh.m_triangles[e0.tri_idx].active_edges &= static_cast<uint8_t>(~(1u << e0.edge_idx));
							mesh.m_active_edges_ext[e0.tri_idx] &= static_cast<uint8_t>(~(1u << e0.edge_idx));
						} else if (side1 < 0.0f) {
							mesh.m_active_edges_ext[e0.tri_idx] &= static_cast<uint8_t>(~(1u << (e0.edge_idx + kActiveEdgeBackShift)));
						}
						if (side0 > 0.0f) {
							mesh.m_triangles[e1.tri_idx].active_edges &= static_cast<uint8_t>(~(1u << e1.edge_idx));
							mesh.m_active_edges_ext[e1.tri_idx] &= static_cast<uint8_t>(~(1u << e1.edge_idx));
						} else if (side0 < 0.0f) {
							mesh.m_active_edges_ext[e1.tri_idx] &= static_cast<uint8_t>(~(1u << (e1.edge_idx + kActiveEdgeBackShift)));
						}
					}
				}
			}
		}
		idx = end;
	}

	const Result<void> bvh_res = mesh.m_bvh.build(mesh.m_tri_bounds.span());
	if (!bvh_res.ok()) {
		return bvh_res.error();
	}

	return mesh;
}

RayHit TriangleMesh::ray_cast(const Ray3f &ray, bool cull_backfaces) const noexcept {
	RayHit best;
	if (!valid() || ray.max_t < 0.0f) {
		return best;
	}

	uint32_t best_tri = kInvalidIndex;
	float best_det = 1.0f;

	(void)m_bvh.query_ray(ray, [&](uint32_t tri_idx, float &io_best_t) noexcept {
		const IndexedTriangle &tri = m_triangles[tri_idx];
		float t = 0.0f;
		float det = 0.0f;
		if (intersect_ray_triangle(
			    ray,
			    m_vertices[tri.i0],
			    m_vertices[tri.i1],
			    m_vertices[tri.i2],
			    io_best_t,
			    cull_backfaces,
			    t,
			    det)) {
			if (t < io_best_t) {
				io_best_t = t;
				best_tri = tri_idx;
				best_det = det;
				best.hit = true;
				best.t = t;
			}
		}
	});

	if (best.hit && best_tri != kInvalidIndex) {
		const IndexedTriangle &tri = m_triangles[best_tri];
		const math::SimdVec3 n = m_tri_normals[best_tri];
		best.normal = (!cull_backfaces && best_det < 0.0f) ? (-n) : n;
		best.sub_shape = SubShapeId{static_cast<uint64_t>(best_tri)};
		best.material_id = tri.material_id;
	}
	return best;
}

ClosestPointResult TriangleMesh::closest_point(math::SimdVec3 point, float max_distance) const noexcept {
	ClosestPointResult res;
	if (!valid() || max_distance < 0.0f) {
		return res;
	}

	const float initial_dist_sq = (max_distance >= 1.0e18f)
		? std::numeric_limits<float>::infinity()
		: (max_distance * max_distance);

	uint32_t best_tri = kInvalidIndex;
	TriFeature best_feat = TriFeature::Interior;
	math::SimdVec3 best_cp = math::SimdVec3::zero();
	float best_dist_sq = initial_dist_sq;

	(void)m_bvh.query_closest(point, initial_dist_sq, [&](uint32_t tri_idx, float &io_best_dist_sq) noexcept {
		const IndexedTriangle &tri = m_triangles[tri_idx];
		TriFeature feat = TriFeature::Interior;
		const math::SimdVec3 cp = closest_point_on_triangle(
			point,
			m_vertices[tri.i0],
			m_vertices[tri.i1],
			m_vertices[tri.i2],
			feat);
		const float dsq = (point - cp).length_sq();
		const bool strictly_closer = dsq < best_dist_sq;
		// Break exact distance ties along shared seams in favor of triangle interior normals.
		const bool seam_tie_upgrade =
			(best_tri != kInvalidIndex) &&
			(feat == TriFeature::Interior) &&
			(best_feat != TriFeature::Interior) &&
			(dsq <= best_dist_sq + 1.0e-10f);
		if (strictly_closer || seam_tie_upgrade) {
			best_dist_sq = std::min(best_dist_sq, dsq);
			io_best_dist_sq = best_dist_sq;
			best_tri = tri_idx;
			best_feat = feat;
			best_cp = cp;
		}
	});

	if (best_tri == kInvalidIndex) {
		return res;
	}

	const IndexedTriangle &tri = m_triangles[best_tri];
	const math::SimdVec3 n_face = m_tri_normals[best_tri];
	const math::SimdVec3 diff = point - best_cp;
	const float dist_sq = diff.length_sq();
	const math::SimdVec3 oriented_face =
		(math::SimdVec3::dot(diff, n_face) >= 0.0f || dist_sq <= 1.0e-12f) ? n_face : (-n_face);

	math::SimdVec3 normal = oriented_face;
	if (best_feat == TriFeature::Edge0 || best_feat == TriFeature::Edge1 || best_feat == TriFeature::Edge2) {
		const uint8_t edge_idx = static_cast<uint8_t>(static_cast<uint8_t>(best_feat) - static_cast<uint8_t>(TriFeature::Edge0));
		const bool is_active = (tri.active_edges & (1u << edge_idx)) != 0u;
		if (is_active && dist_sq > 1.0e-12f) {
			normal = diff / std::sqrt(dist_sq);
		} else {
			normal = oriented_face;
		}
	} else if (best_feat == TriFeature::Vert0 || best_feat == TriFeature::Vert1 || best_feat == TriFeature::Vert2) {
		const uint8_t incident_mask = vertex_incident_edge_mask(best_feat);
		const bool any_active = (tri.active_edges & incident_mask) != 0u;
		if (any_active && dist_sq > 1.0e-12f) {
			normal = diff / std::sqrt(dist_sq);
		} else {
			normal = oriented_face;
		}
	}

	res.point = best_cp;
	res.normal = normal;
	res.signed_distance = std::sqrt(dist_sq);
	res.sub_shape = SubShapeId{static_cast<uint64_t>(best_tri)};
	res.material_id = tri.material_id;
	return res;
}

namespace {

inline constexpr std::size_t kFastDynamicBuildThreshold = 2048u;

inline void accumulate_inertia_part(
	IncrementalMassAccumulator &acc,
	double sign,
	double mass,
	math::SimdDVec3 local_com,
	const math::SimdMat44 &inertia_about_part_com,
	const math::DQuat &local_rot) noexcept {
	if (!(mass > 0.0) || !std::isfinite(mass) || !local_com.is_finite()) {
		return;
	}

	const math::DQuat q = local_rot.normalized_or_identity();
	const math::SimdDMat44 rm = math::SimdDMat44::from_rotation_translation(q, math::SimdDVec3::zero());
	const double r[3][3] = {
		{rm.c[0].x(), rm.c[1].x(), rm.c[2].x()},
		{rm.c[0].y(), rm.c[1].y(), rm.c[2].y()},
		{rm.c[0].z(), rm.c[1].z(), rm.c[2].z()},
	};

	const double a00 = static_cast<double>(inertia_about_part_com.c[0].x());
	const double a11 = static_cast<double>(inertia_about_part_com.c[1].y());
	const double a22 = static_cast<double>(inertia_about_part_com.c[2].z());
	const double a01 = 0.5 * (static_cast<double>(inertia_about_part_com.c[1].x()) + static_cast<double>(inertia_about_part_com.c[0].y()));
	const double a02 = 0.5 * (static_cast<double>(inertia_about_part_com.c[2].x()) + static_cast<double>(inertia_about_part_com.c[0].z()));
	const double a12 = 0.5 * (static_cast<double>(inertia_about_part_com.c[2].y()) + static_cast<double>(inertia_about_part_com.c[1].z()));
	const double a[3][3] = {
		{a00, a01, a02},
		{a01, a11, a12},
		{a02, a12, a22},
	};

	double t[3][3] = {};
	for (uint32_t i = 0u; i < 3u; ++i) {
		for (uint32_t k = 0u; k < 3u; ++k) {
			t[i][k] = r[i][0] * a[0][k] + r[i][1] * a[1][k] + r[i][2] * a[2][k];
		}
	}

	const double ir00 = t[0][0] * r[0][0] + t[0][1] * r[0][1] + t[0][2] * r[0][2];
	const double ir01 = t[0][0] * r[1][0] + t[0][1] * r[1][1] + t[0][2] * r[1][2];
	const double ir02 = t[0][0] * r[2][0] + t[0][1] * r[2][1] + t[0][2] * r[2][2];
	const double ir11 = t[1][0] * r[1][0] + t[1][1] * r[1][1] + t[1][2] * r[1][2];
	const double ir12 = t[1][0] * r[2][0] + t[1][1] * r[2][1] + t[1][2] * r[2][2];
	const double ir22 = t[2][0] * r[2][0] + t[2][1] * r[2][1] + t[2][2] * r[2][2];

	const double cx = local_com.x();
	const double cy = local_com.y();
	const double cz = local_com.z();
	const double m = sign * mass;

	acc.total_mass += m;
	acc.sx += m * cx;
	acc.sy += m * cy;
	acc.sz += m * cz;

	acc.j00 += sign * ir00 + m * (cy * cy + cz * cz);
	acc.j01 += sign * ir01 - m * cx * cy;
	acc.j02 += sign * ir02 - m * cx * cz;
	acc.j11 += sign * ir11 + m * (cx * cx + cz * cz);
	acc.j12 += sign * ir12 - m * cy * cz;
	acc.j22 += sign * ir22 + m * (cx * cx + cy * cy);
}

} // namespace

void IncrementalMassAccumulator::reset() noexcept {
	total_mass = 0.0;
	sx = 0.0;
	sy = 0.0;
	sz = 0.0;
	j00 = 0.0;
	j01 = 0.0;
	j02 = 0.0;
	j11 = 0.0;
	j12 = 0.0;
	j22 = 0.0;
}

void IncrementalMassAccumulator::add_part(
	double mass,
	math::SimdDVec3 local_com,
	const math::SimdMat44 &inertia_about_part_com,
	const math::DQuat &local_rot) noexcept {
	accumulate_inertia_part(*this, 1.0, mass, local_com, inertia_about_part_com, local_rot);
}

void IncrementalMassAccumulator::remove_part(
	double mass,
	math::SimdDVec3 local_com,
	const math::SimdMat44 &inertia_about_part_com,
	const math::DQuat &local_rot) noexcept {
	accumulate_inertia_part(*this, -1.0, mass, local_com, inertia_about_part_com, local_rot);
}

MassProperties IncrementalMassAccumulator::finalize() const noexcept {
	MassProperties out;
	if (!(total_mass > 0.0) || !std::isfinite(total_mass)) {
		return out;
	}

	const double inv_m = 1.0 / total_mass;
	const double cx = sx * inv_m;
	const double cy = sy * inv_m;
	const double cz = sz * inv_m;

	double i00 = j00 - total_mass * (cy * cy + cz * cz);
	double i11 = j11 - total_mass * (cx * cx + cz * cz);
	double i22 = j22 - total_mass * (cx * cx + cy * cy);
	const double i01 = j01 + total_mass * cx * cy;
	const double i02 = j02 + total_mass * cx * cz;
	const double i12 = j12 + total_mass * cy * cz;

	if (i00 < 0.0) i00 = 0.0;
	if (i11 < 0.0) i11 = 0.0;
	if (i22 < 0.0) i22 = 0.0;

	out.mass = static_cast<float>(total_mass);
	out.volume = 0.0f;
	out.center_of_mass = math::SimdVec3(static_cast<float>(cx), static_cast<float>(cy), static_cast<float>(cz));
	out.inertia = math::SimdMat44(
		math::SimdVec4(static_cast<float>(i00), static_cast<float>(i01), static_cast<float>(i02), 0.0f),
		math::SimdVec4(static_cast<float>(i01), static_cast<float>(i11), static_cast<float>(i12), 0.0f),
		math::SimdVec4(static_cast<float>(i02), static_cast<float>(i12), static_cast<float>(i22), 0.0f),
		math::SimdVec4(0.0f, 0.0f, 0.0f, 1.0f));
	return out;
}

Result<CompoundLayout> CompoundLayout::build(
	std::span<const CompoundChild> children,
	uint32_t max_leaf_items) noexcept {
	if (children.size() > static_cast<std::size_t>(kInvalidIndex - 1u)) {
		return ErrorCode::OutOfCapacity;
	}

	CompoundLayout layout;
	if (children.empty()) {
		layout.m_child_id_bits = 1u;
		layout.m_local_bounds = LocalBounds::empty();
		return layout;
	}

	const std::size_t word_count = (children.size() + 63u) >> 6u;
	if (layout.m_children.try_resize(children.size()) != ErrorCode::Ok ||
	    layout.m_child_bounds.try_resize(children.size()) != ErrorCode::Ok ||
	    layout.m_active_bounds.try_resize(children.size()) != ErrorCode::Ok ||
	    layout.m_enabled_words.try_resize(word_count, ~0ull) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}

	const std::size_t tail_bits = children.size() & 63u;
	if (tail_bits != 0u) {
		layout.m_enabled_words[word_count - 1u] = (1ull << tail_bits) - 1ull;
	}

	for (std::size_t i = 0u; i < children.size(); ++i) {
		layout.m_children[i] = children[i];
		layout.m_child_bounds[i] = children[i].child_bounds;
		layout.m_active_bounds[i] = children[i].child_bounds;
	}
	layout.m_active_child_count = static_cast<uint32_t>(children.size());

	// Reserve at least one all-1s sentinel pattern so `child_index` never collides with `kEmptySubShapeId`.
	layout.m_child_id_bits = std::max(1u, static_cast<uint32_t>(std::bit_width(static_cast<uint32_t>(children.size()))));

	Result<void> bvh_res;
	if (children.size() >= kFastDynamicBuildThreshold) {
		Bvh4BuildScratch scratch;
		bvh_res = layout.m_bvh.build_fast_dynamic(layout.m_active_bounds.span(), scratch, max_leaf_items);
	} else {
		bvh_res = layout.m_bvh.build(layout.m_active_bounds.span(), max_leaf_items);
	}
	if (!bvh_res.ok()) {
		return bvh_res.error();
	}
	layout.m_local_bounds = layout.m_bvh.root_bounds();
	return layout;
}

Result<void> CompoundLayout::update_child_transform(
	uint32_t index,
	math::SimdVec3 pos,
	math::SimdQuat rot,
	math::SimdVec3 scale,
	const LocalBounds &child_local_bounds) noexcept {
	if (index >= static_cast<uint32_t>(m_children.size())) {
		return ErrorCode::InvalidArgument;
	}
	const LocalBounds world_b = transform_bounds(child_local_bounds, pos, rot, scale);
	CompoundChild &c = m_children[index];
	c.pos = pos;
	c.rot = rot;
	c.scale = scale;
	c.child_bounds = world_b;
	m_child_bounds[index] = world_b;
	if (is_child_enabled(index)) {
		m_active_bounds[index] = world_b;
	}
	return Result<void>::success();
}

Result<void> CompoundLayout::set_child_enabled(uint32_t index, bool enabled) noexcept {
	if (index >= static_cast<uint32_t>(m_children.size())) {
		return ErrorCode::InvalidArgument;
	}

	const uint32_t word_idx = index >> 6u;
	const uint64_t bit = 1ull << (index & 63u);
	const bool was_enabled = (m_enabled_words[word_idx] & bit) != 0ull;
	if (was_enabled == enabled) {
		return Result<void>::success();
	}

	const LocalBounds prev_active = m_active_bounds[index];
	if (enabled) {
		m_enabled_words[word_idx] |= bit;
		++m_active_child_count;
		m_active_bounds[index] = m_child_bounds[index];
	} else {
		m_enabled_words[word_idx] &= ~bit;
		--m_active_child_count;
		m_active_bounds[index] = LocalBounds::empty();
	}

	const Result<void> idx_res = m_bvh.ensure_incremental_index();
	if (!idx_res.ok() || !m_bvh.refit_item(index, m_active_bounds.span())) {
		if (enabled) {
			m_enabled_words[word_idx] &= ~bit;
			--m_active_child_count;
		} else {
			m_enabled_words[word_idx] |= bit;
			++m_active_child_count;
		}
		m_active_bounds[index] = prev_active;
		return idx_res.ok() ? Result<void>(ErrorCode::InvalidState) : idx_res;
	}

	m_local_bounds = m_bvh.root_bounds();
	return Result<void>::success();
}

Result<void> CompoundLayout::refit() noexcept {
	const Result<void> res = m_bvh.refit(m_active_bounds.span());
	if (res.ok()) {
		m_local_bounds = m_bvh.root_bounds();
	}
	return res;
}

SubShapeId CompoundLayout::encode_child_sub_shape(
	uint32_t child_index,
	SubShapeId leaf_sub_shape) const noexcept {
	if (child_index >= static_cast<uint32_t>(m_children.size())) {
		return SubShapeId::empty();
	}
	if (leaf_sub_shape.is_empty()) {
		SubShapeIdBuilder builder;
		(void)builder.push(child_index, m_child_id_bits);
		return builder.finish();
	}
	if (m_child_id_bits == 0u || m_child_id_bits >= 64u) {
		return SubShapeId::empty();
	}
	const uint64_t mask = (1ull << m_child_id_bits) - 1ull;
	const uint64_t top = leaf_sub_shape.bits >> (64u - m_child_id_bits);
	if (top != 0ull && top != mask) {
		return SubShapeId::empty();
	}
	return SubShapeId{(leaf_sub_shape.bits << m_child_id_bits) | (static_cast<uint64_t>(child_index) & mask)};
}

bool CompoundLayout::decode_child_sub_shape(
	uint64_t sub_shape_id,
	uint32_t &out_child_index,
	uint64_t *out_remainder) const noexcept {
	if (sub_shape_id == kEmptySubShapeId || m_children.empty() ||
	    m_child_id_bits == 0u || m_child_id_bits >= 64u) {
		out_child_index = kInvalidIndex;
		if (out_remainder != nullptr) {
			*out_remainder = kEmptySubShapeId;
		}
		return false;
	}
	const uint64_t mask = (1ull << m_child_id_bits) - 1ull;
	const uint32_t child_idx = static_cast<uint32_t>(sub_shape_id & mask);
	if (child_idx >= static_cast<uint32_t>(m_children.size())) {
		out_child_index = kInvalidIndex;
		if (out_remainder != nullptr) {
			*out_remainder = kEmptySubShapeId;
		}
		return false;
	}
	out_child_index = child_idx;
	if (out_remainder != nullptr) {
		const uint64_t sign_fill = ((sub_shape_id >> 63u) != 0ull) ? (~0ull << (64u - m_child_id_bits)) : 0ull;
		*out_remainder = (sub_shape_id >> m_child_id_bits) | sign_fill;
	}
	return true;
}

uint32_t CompoundLayout::decode_child_sub_shape(
	SubShapeId id,
	SubShapeId *out_leaf_sub_shape) const noexcept {
	uint32_t child_idx = kInvalidIndex;
	uint64_t remainder = kEmptySubShapeId;
	const bool ok = decode_child_sub_shape(id.bits, child_idx, out_leaf_sub_shape != nullptr ? &remainder : nullptr);
	if (out_leaf_sub_shape != nullptr) {
		*out_leaf_sub_shape = SubShapeId{remainder};
	}
	return ok ? child_idx : kInvalidIndex;
}

} // namespace boil::geom

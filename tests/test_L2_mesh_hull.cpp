// Boil Physics Engine — Layer 2 BVH4, ConvexHull, TriangleMesh & Compound Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/bvh4.hpp"
#include "L2_geometry/convex_hull.hpp"
#include "L2_geometry/triangle_mesh.hpp"

#include <boil/units.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using namespace boil;
using namespace boil::geom;
using namespace boil::math;

namespace {

// Deterministic xorshift64* PRNG for reproducible tests.
struct TestRng {
	uint64_t state = 0x9E3779B97F4A7C15ull;

	explicit TestRng(uint64_t seed) noexcept : state(seed) {}

	uint64_t next_u64() noexcept {
		uint64_t x = state;
		x ^= x >> 12;
		x ^= x << 25;
		x ^= x >> 27;
		state = x;
		return x * 0x2545F4914F6CDD1Dull;
	}

	float next_f32(float lo, float hi) noexcept {
		const float u = static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
		return lo + u * (hi - lo);
	}

	SimdVec3 next_vec3(float lo, float hi) noexcept {
		return SimdVec3(next_f32(lo, hi), next_f32(lo, hi), next_f32(lo, hi));
	}

	SimdVec3 next_unit_vec3() noexcept {
		for (;;) {
			const SimdVec3 v = next_vec3(-1.0f, 1.0f);
			const float lsq = v.length_sq();
			if (lsq > 1.0e-4f && lsq <= 1.0f) {
				return v / std::sqrt(lsq);
			}
		}
	}
};

bool brute_ray_aabb(const Ray3f &ray, const LocalBounds &b, float max_t, float &out_t) noexcept {
	float tmin = 0.0f;
	float tmax = max_t;
	for (uint32_t a = 0u; a < 3u; ++a) {
		const float o = ray.origin[a];
		const float d = ray.direction[a];
		const float lo = b.min[a];
		const float hi = b.max[a];
		if (d == 0.0f) {
			if (o < lo || o > hi) {
				return false;
			}
		} else {
			const float inv = 1.0f / d;
			float t0 = (lo - o) * inv;
			float t1 = (hi - o) * inv;
			if (t0 > t1) std::swap(t0, t1);
			tmin = std::max(tmin, t0);
			tmax = std::min(tmax, t1);
			if (tmin > tmax) {
				return false;
			}
		}
	}
	out_t = tmin;
	return true;
}

bool brute_sphere_aabb(SimdVec3 c, float r, const LocalBounds &b) noexcept {
	const float dx = std::max({b.min.x() - c.x(), 0.0f, c.x() - b.max.x()});
	const float dy = std::max({b.min.y() - c.y(), 0.0f, c.y() - b.max.y()});
	const float dz = std::max({b.min.z() - c.z(), 0.0f, c.z() - b.max.z()});
	return (dx * dx + dy * dy + dz * dz) <= (r * r);
}

bool brute_ray_triangle(
	const Ray3f &ray,
	SimdVec3 v0,
	SimdVec3 v1,
	SimdVec3 v2,
	float max_t,
	float &out_t) noexcept {
	constexpr float kDetEps = 1.0e-9f;
	constexpr float kBaryEps = 1.0e-6f;
	const SimdVec3 e1 = v1 - v0;
	const SimdVec3 e2 = v2 - v0;
	const SimdVec3 pvec = SimdVec3::cross(ray.direction, e2);
	const float det = SimdVec3::dot(e1, pvec);
	if (std::abs(det) <= kDetEps) return false;
	const float inv_det = 1.0f / det;
	const SimdVec3 tvec = ray.origin - v0;
	const float u = SimdVec3::dot(tvec, pvec) * inv_det;
	if (u < -kBaryEps || u > 1.0f + kBaryEps) return false;
	const SimdVec3 qvec = SimdVec3::cross(tvec, e1);
	const float v = SimdVec3::dot(ray.direction, qvec) * inv_det;
	if (v < -kBaryEps || (u + v) > 1.0f + kBaryEps) return false;
	const float t = SimdVec3::dot(e2, qvec) * inv_det;
	if (t < 0.0f || t > max_t) return false;
	out_t = t;
	return true;
}

SimdVec3 brute_closest_point_triangle(SimdVec3 p, SimdVec3 a, SimdVec3 b, SimdVec3 c) noexcept {
	const SimdVec3 ab = b - a;
	const SimdVec3 ac = c - a;
	const SimdVec3 ap = p - a;
	const float d1 = SimdVec3::dot(ab, ap);
	const float d2 = SimdVec3::dot(ac, ap);
	if (d1 <= 0.0f && d2 <= 0.0f) return a;
	const SimdVec3 bp = p - b;
	const float d3 = SimdVec3::dot(ab, bp);
	const float d4 = SimdVec3::dot(ac, bp);
	if (d3 >= 0.0f && d4 <= d3) return b;
	const float vc = d1 * d4 - d3 * d2;
	if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + ab * (d1 / (d1 - d3));
	const SimdVec3 cp = p - c;
	const float d5 = SimdVec3::dot(ab, cp);
	const float d6 = SimdVec3::dot(ac, cp);
	if (d6 >= 0.0f && d5 <= d6) return c;
	const float vb = d5 * d2 - d1 * d6;
	if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + ac * (d2 / (d2 - d6));
	const float va = d3 * d6 - d5 * d4;
	if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
		return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
	}
	const float denom = 1.0f / (va + vb + vc);
	return a + ab * (vb * denom) + ac * (vc * denom);
}

std::vector<LocalBounds> make_random_boxes(TestRng &rng, uint32_t count, float spread) {
	std::vector<LocalBounds> boxes;
	boxes.reserve(count);
	for (uint32_t i = 0u; i < count; ++i) {
		const SimdVec3 c = rng.next_vec3(-spread, spread);
		const SimdVec3 he = rng.next_vec3(0.05f, 1.5f);
		boxes.push_back(LocalBounds{c - he, c + he});
	}
	return boxes;
}

void verify_bvh4_vs_brute(const Bvh4Tree &tree, const std::vector<LocalBounds> &boxes, TestRng &rng) {
	// AABB queries (100% recall of conservative leaf candidates + exact match after leaf box test).
	for (uint32_t q = 0u; q < 64u; ++q) {
		const SimdVec3 c = rng.next_vec3(-35.0f, 35.0f);
		const SimdVec3 he = rng.next_vec3(0.2f, 8.0f);
		const LocalBounds qbox{c - he, c + he};

		std::vector<uint32_t> candidates;
		std::vector<uint32_t> got;
		tree.query_aabb(qbox, [&](uint32_t idx) noexcept {
			candidates.push_back(idx);
			if (boxes[idx].overlaps(qbox)) {
				got.push_back(idx);
			}
		});
		std::sort(candidates.begin(), candidates.end());
		std::sort(got.begin(), got.end());

		std::vector<uint32_t> expected;
		for (uint32_t i = 0u; i < static_cast<uint32_t>(boxes.size()); ++i) {
			if (boxes[i].overlaps(qbox)) {
				expected.push_back(i);
			}
		}
		REQUIRE(std::includes(candidates.begin(), candidates.end(), expected.begin(), expected.end()));
		REQUIRE(got == expected);
	}

	// Sphere queries (100% recall + exact match after leaf test).
	for (uint32_t q = 0u; q < 32u; ++q) {
		const SimdVec3 c = rng.next_vec3(-35.0f, 35.0f);
		const float r = rng.next_f32(0.5f, 10.0f);

		std::vector<uint32_t> candidates;
		std::vector<uint32_t> got;
		tree.query_sphere(c, r, [&](uint32_t idx) noexcept {
			candidates.push_back(idx);
			if (brute_sphere_aabb(c, r, boxes[idx])) {
				got.push_back(idx);
			}
		});
		std::sort(candidates.begin(), candidates.end());
		std::sort(got.begin(), got.end());

		std::vector<uint32_t> expected;
		for (uint32_t i = 0u; i < static_cast<uint32_t>(boxes.size()); ++i) {
			if (brute_sphere_aabb(c, r, boxes[i])) {
				expected.push_back(i);
			}
		}
		REQUIRE(std::includes(candidates.begin(), candidates.end(), expected.begin(), expected.end()));
		REQUIRE(got == expected);
	}

	// Ray queries (including axis-aligned zero-component rays).
	for (uint32_t q = 0u; q < 128u; ++q) {
		Ray3f ray;
		ray.origin = rng.next_vec3(-45.0f, 45.0f);
		if (q == 0u) {
			ray.direction = SimdVec3(1.0f, 0.0f, 0.0f);
		} else if (q == 1u) {
			ray.direction = SimdVec3(0.0f, 1.0f, 0.0f);
		} else if (q == 2u) {
			ray.direction = SimdVec3(0.0f, 0.0f, 1.0f);
		} else {
			ray.direction = rng.next_unit_vec3();
		}
		ray.max_t = rng.next_f32(10.0f, 120.0f);

		uint32_t got_idx = kInvalidIndex;
		const float got_t = tree.query_ray(ray, [&](uint32_t idx, float &io_best_t) noexcept {
			float t = 0.0f;
			if (brute_ray_aabb(ray, boxes[idx], io_best_t, t) && t < io_best_t) {
				io_best_t = t;
				got_idx = idx;
			}
		});

		uint32_t exp_idx = kInvalidIndex;
		float exp_t = ray.max_t;
		for (uint32_t i = 0u; i < static_cast<uint32_t>(boxes.size()); ++i) {
			float t = 0.0f;
			if (brute_ray_aabb(ray, boxes[i], exp_t, t) && t < exp_t) {
				exp_t = t;
				exp_idx = i;
			}
		}
		CHECK(got_idx == exp_idx);
		CHECK(got_t == doctest::Approx(exp_t).epsilon(1.0e-5f));
	}
}

void build_grid_mesh(
	uint32_t cells_x,
	uint32_t cells_z,
	float cell_size,
	float height_amp,
	std::vector<SimdVec3> &out_verts,
	std::vector<IndexedTriangle> &out_tris) {
	out_verts.clear();
	out_tris.clear();
	const uint32_t vx_count = cells_x + 1u;
	const uint32_t vz_count = cells_z + 1u;
	out_verts.reserve(static_cast<std::size_t>(vx_count) * vz_count);
	out_tris.reserve(static_cast<std::size_t>(cells_x) * cells_z * 2u);

	for (uint32_t z = 0u; z < vz_count; ++z) {
		for (uint32_t x = 0u; x < vx_count; ++x) {
			const float px = static_cast<float>(x) * cell_size;
			const float pz = static_cast<float>(z) * cell_size;
			const float py = height_amp * (std::sin(px * 0.25f) * std::cos(pz * 0.22f) + 0.35f * std::sin((px + pz) * 0.4f));
			out_verts.push_back(SimdVec3(px, py, pz));
		}
	}

	for (uint32_t z = 0u; z < cells_z; ++z) {
		for (uint32_t x = 0u; x < cells_x; ++x) {
			const uint32_t i00 = z * vx_count + x;
			const uint32_t i10 = i00 + 1u;
			const uint32_t i01 = i00 + vx_count;
			const uint32_t i11 = i01 + 1u;
			const MaterialId mat = (x + z) & 7u;
			// CCW when viewed from +Y.
			out_tris.push_back(IndexedTriangle{i00, i01, i11, mat, 0x07u});
			out_tris.push_back(IndexedTriangle{i00, i11, i10, mat, 0x07u});
		}
	}
}

} // namespace

TEST_SUITE("L2_MeshAndHull") {

	TEST_CASE("Bvh4Tree_QRY16_2000RandomBoxesAndRefit") {
		TestRng rng(0xB410'2026'0001ull);
		auto boxes = make_random_boxes(rng, 2000u, 30.0f);

		Bvh4Tree tree;
		CHECK_FALSE(tree.build(boxes, 0u).ok());
		REQUIRE(tree.build(boxes, 4u).ok());
		CHECK(tree.item_count() == 2000u);
		CHECK(tree.node_count() > 0u);
		CHECK(tree.max_depth() <= 16u);
		CHECK(sizeof(Bvh4Node) == 128u);

		verify_bvh4_vs_brute(tree, boxes, rng);

		// Move and resize all 2,000 boxes, refit in place, and re-verify 100% recall.
		for (uint32_t i = 0u; i < static_cast<uint32_t>(boxes.size()); ++i) {
			const SimdVec3 delta = rng.next_vec3(-12.0f, 12.0f);
			const SimdVec3 he = rng.next_vec3(0.1f, 2.0f);
			const SimdVec3 c = boxes[i].center() + delta;
			boxes[i] = LocalBounds{c - he, c + he};
		}

		// Mismatched refit count fails cleanly.
		CHECK(tree.refit(std::span<const LocalBounds>(boxes.data(), 10u)).error() == ErrorCode::InvalidArgument);
		REQUIRE(tree.refit(boxes).ok());
		verify_bvh4_vs_brute(tree, boxes, rng);

		// Edge cases: empty tree, single leaf, and 200 identical coincident boxes.
		Bvh4Tree empty_tree;
		REQUIRE(empty_tree.build({}).ok());
		CHECK(empty_tree.empty());
		uint32_t hits = 0u;
		empty_tree.query_aabb(LocalBounds{SimdVec3::splat(-10.0f), SimdVec3::splat(10.0f)}, [&](uint32_t) noexcept { ++hits; });
		CHECK(hits == 0u);

		std::vector<LocalBounds> same_boxes(200u, LocalBounds{SimdVec3::splat(-1.0f), SimdVec3::splat(1.0f)});
		Bvh4Tree deg_tree;
		REQUIRE(deg_tree.build(same_boxes, 4u).ok());
		hits = 0u;
		deg_tree.query_aabb(LocalBounds{SimdVec3::splat(-0.5f), SimdVec3::splat(0.5f)}, [&](uint32_t) noexcept { ++hits; });
		CHECK(hits == 200u);
	}

	TEST_CASE("ConvexHull_GEO09_CubeWithInteriorAndDuplicates") {
		TestRng rng(0xC07E'0009'2026ull);
		std::vector<SimdVec3> pts;

		// 8 corners of [-1, 1]^3 cube.
		for (int sx : {-1, 1}) {
			for (int sy : {-1, 1}) {
				for (int sz : {-1, 1}) {
					pts.push_back(SimdVec3(static_cast<float>(sx), static_cast<float>(sy), static_cast<float>(sz)));
				}
			}
		}
		// Exact duplicates of corners.
		for (uint32_t i = 0u; i < 8u; ++i) {
			pts.push_back(pts[i]);
		}
		// Face-center and edge-midpoint coplanar points.
		pts.push_back(SimdVec3(0.0f, 1.0f, 0.0f));
		pts.push_back(SimdVec3(0.0f, -1.0f, 0.0f));
		pts.push_back(SimdVec3(1.0f, 0.0f, 0.0f));
		pts.push_back(SimdVec3(-1.0f, 0.0f, 0.0f));
		pts.push_back(SimdVec3(0.0f, 0.0f, 1.0f));
		pts.push_back(SimdVec3(0.0f, 0.0f, -1.0f));
		pts.push_back(SimdVec3(1.0f, 1.0f, 0.0f));
		pts.push_back(SimdVec3(-1.0f, 0.0f, 1.0f));
		// 100 interior points strictly inside the cube.
		for (uint32_t i = 0u; i < 100u; ++i) {
			pts.push_back(rng.next_vec3(-0.95f, 0.95f));
		}

		const auto res = ConvexHull::build(pts);
		REQUIRE(res.ok());
		const ConvexHull &hull = res.value();

		CHECK(hull.vertex_count() == 8u);
		CHECK(hull.face_count() == 6u);
		CHECK(hull.volume() == doctest::Approx(8.0f).epsilon(1.0e-5f));
		CHECK(hull.centroid().length() < 1.0e-5f);

		const MassProperties mp = hull.mass_properties(2.5f);
		CHECK(mp.mass == doctest::Approx(20.0f).epsilon(1.0e-4f));
		// Solid cube side L=2, mass M=20: I_diag = M * (L^2 + L^2) / 12 = 20 * 8 / 12 = 40/3.
		CHECK(mp.inertia.c[0].x() == doctest::Approx(40.0f / 3.0f).epsilon(1.0e-4f));
		CHECK(mp.inertia.c[1].y() == doctest::Approx(40.0f / 3.0f).epsilon(1.0e-4f));
		CHECK(mp.inertia.c[2].z() == doctest::Approx(40.0f / 3.0f).epsilon(1.0e-4f));
		CHECK(std::abs(mp.inertia.c[0].y()) < 1.0e-4f);
		CHECK(std::abs(mp.inertia.c[0].z()) < 1.0e-4f);
		CHECK(std::abs(mp.inertia.c[1].z()) < 1.0e-4f);

		// Supporting face for +Y must be a 4-vertex quad at y = +1 with CCW outward winding.
		SimdVec3 face_verts[8];
		const uint32_t fv_count = hull.supporting_face(SimdVec3::unit_y(), face_verts, 8u);
		REQUIRE(fv_count == 4u);
		for (uint32_t i = 0u; i < fv_count; ++i) {
			CHECK(face_verts[i].y() == doctest::Approx(1.0f).epsilon(1.0e-5f));
		}
		const SimdVec3 ccw_n = SimdVec3::cross(face_verts[1] - face_verts[0], face_verts[2] - face_verts[0]).normalized();
		CHECK(SimdVec3::dot(ccw_n, SimdVec3::unit_y()) == doctest::Approx(1.0f).epsilon(1.0e-5f));

		// Support point, containment, and ray cast.
		const SimdVec3 sup = hull.support_point(SimdVec3(1.0f, 1.0f, 1.0f));
		CHECK(sup.is_close(SimdVec3(1.0f, 1.0f, 1.0f), 1.0e-8f));
		CHECK(hull.contains_point(SimdVec3(0.0f, 0.0f, 0.0f)));
		CHECK(hull.contains_point(SimdVec3(1.0f, -1.0f, 0.5f)));
		CHECK_FALSE(hull.contains_point(SimdVec3(1.01f, 0.0f, 0.0f)));

		const RayHit hit = hull.ray_cast(Ray3f{SimdVec3(-5.0f, 0.25f, -0.3f), SimdVec3(1.0f, 0.0f, 0.0f), 20.0f});
		REQUIRE(hit.hit);
		CHECK(hit.t == doctest::Approx(4.0f).epsilon(1.0e-5f));
		CHECK(SimdVec3::dot(hit.normal, SimdVec3(-1.0f, 0.0f, 0.0f)) == doctest::Approx(1.0f).epsilon(1.0e-5f));

		const RayHit miss = hull.ray_cast(Ray3f{SimdVec3(-5.0f, 2.0f, 0.0f), SimdVec3(1.0f, 0.0f, 0.0f), 20.0f});
		CHECK_FALSE(miss.hit);

		const RayHit inside = hull.ray_cast(Ray3f{SimdVec3(0.0f, 0.0f, 0.0f), SimdVec3(0.0f, 1.0f, 0.0f), 10.0f});
		REQUIRE(inside.hit);
		CHECK(inside.t == doctest::Approx(0.0f).epsilon(1.0e-6f));

		// Far-from-origin cube preserves exact volume & bounds.
		const SimdVec3 far_offset(10000.0f, -5000.0f, 2500.0f);
		std::vector<SimdVec3> far_pts;
		for (const SimdVec3 &p : pts) {
			far_pts.push_back(p + far_offset);
		}
		const auto far_res = ConvexHull::build(far_pts, 0.1f);
		REQUIRE(far_res.ok());
		CHECK(far_res.value().volume() == doctest::Approx(8.0f).epsilon(1.0e-3f));
		CHECK(far_res.value().centroid().is_close(far_offset, 1.0e-3f));
		CHECK(far_res.value().bounds().max.is_close(far_offset + SimdVec3::splat(1.1f), 1.0e-4f));
	}

	TEST_CASE("ConvexHull_DegenerateAndInvalidRejection") {
		CHECK(ConvexHull::build({}).error() == ErrorCode::DegenerateGeometry);

		const SimdVec3 tri[3] = {
			SimdVec3(0.0f, 0.0f, 0.0f),
			SimdVec3(1.0f, 0.0f, 0.0f),
			SimdVec3(0.0f, 1.0f, 0.0f),
		};
		CHECK(ConvexHull::build(tri).error() == ErrorCode::DegenerateGeometry);

		const SimdVec3 coplanar[5] = {
			SimdVec3(0.0f, 2.0f, 0.0f),
			SimdVec3(1.0f, 2.0f, 0.0f),
			SimdVec3(1.0f, 2.0f, 1.0f),
			SimdVec3(0.0f, 2.0f, 1.0f),
			SimdVec3(0.5f, 2.0f, 0.5f),
		};
		CHECK(ConvexHull::build(coplanar).error() == ErrorCode::DegenerateGeometry);

		const SimdVec3 collinear[4] = {
			SimdVec3(0.0f, 0.0f, 0.0f),
			SimdVec3(1.0f, 1.0f, 1.0f),
			SimdVec3(2.0f, 2.0f, 2.0f),
			SimdVec3(3.0f, 3.0f, 3.0f),
		};
		CHECK(ConvexHull::build(collinear).error() == ErrorCode::DegenerateGeometry);

		const SimdVec3 tet[4] = {
			SimdVec3(0.0f, 0.0f, 0.0f),
			SimdVec3(1.0f, 0.0f, 0.0f),
			SimdVec3(0.0f, 1.0f, 0.0f),
			SimdVec3(0.0f, 0.0f, 1.0f),
		};
		CHECK(ConvexHull::build(tet, -0.1f).error() == ErrorCode::InvalidArgument);

		const SimdVec3 bad_pts[4] = {
			SimdVec3(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f),
			SimdVec3(1.0f, 0.0f, 0.0f),
			SimdVec3(0.0f, 1.0f, 0.0f),
			SimdVec3(0.0f, 0.0f, 1.0f),
		};
		CHECK(ConvexHull::build(bad_pts).error() == ErrorCode::InvalidArgument);
	}

	TEST_CASE("ConvexHull_GEO17_UnitTetrahedronExactMassAndGEO21_SurfacePressure") {
		const SimdVec3 tet[4] = {
			SimdVec3(0.0f, 0.0f, 0.0f),
			SimdVec3(1.0f, 0.0f, 0.0f),
			SimdVec3(0.0f, 1.0f, 0.0f),
			SimdVec3(0.0f, 0.0f, 1.0f),
		};
		const auto tet_res = ConvexHull::build(tet);
		REQUIRE(tet_res.ok());
		const ConvexHull &h = tet_res.value();

		CHECK(h.vertex_count() == 4u);
		CHECK(h.face_count() == 4u);
		CHECK(h.volume() == doctest::Approx(1.0f / 6.0f).epsilon(1.0e-6f));
		CHECK(h.centroid().x() == doctest::Approx(0.25f).epsilon(1.0e-6f));
		CHECK(h.centroid().y() == doctest::Approx(0.25f).epsilon(1.0e-6f));
		CHECK(h.centroid().z() == doctest::Approx(0.25f).epsilon(1.0e-6f));

		const MassProperties mp = h.mass_properties(1.0f);
		CHECK(mp.inertia.c[0].x() == doctest::Approx(1.0f / 80.0f).epsilon(1.0e-5f));
		CHECK(mp.inertia.c[1].y() == doctest::Approx(1.0f / 80.0f).epsilon(1.0e-5f));
		CHECK(mp.inertia.c[2].z() == doctest::Approx(1.0f / 80.0f).epsilon(1.0e-5f));
		CHECK(mp.inertia.c[0].y() == doctest::Approx(1.0f / 480.0f).epsilon(1.0e-5f));
		CHECK(mp.inertia.c[0].z() == doctest::Approx(1.0f / 480.0f).epsilon(1.0e-5f));
		CHECK(mp.inertia.c[1].z() == doctest::Approx(1.0f / 480.0f).epsilon(1.0e-5f));

		// GEO-21: Uniform surface pressure produces zero net force and torque on closed polyhedra.
		const SurfacePressureResult p_tet = h.compute_surface_pressure(101325.0f, SimdVec3(3.0f, -2.0f, 5.0f));
		CHECK(p_tet.net_force.length() < 1.0e-2f);
		CHECK(p_tet.net_torque.length() < 1.0e-1f);

		// Build irregular 64-vertex convex polyhedron (Fibonacci sphere with slight anisotropic scaling).
		std::vector<SimdVec3> fib;
		fib.reserve(64u);
		const float golden = boil::units::kPiF * (3.0f - std::sqrt(5.0f));
		for (uint32_t i = 0u; i < 64u; ++i) {
			const float y = 1.0f - (static_cast<float>(i) / 63.0f) * 2.0f;
			const float r = std::sqrt(std::max(0.0f, 1.0f - y * y));
			const float theta = golden * static_cast<float>(i);
			fib.push_back(SimdVec3(std::cos(theta) * r * 1.4f, y * 0.9f, std::sin(theta) * r * 1.1f));
		}
		const auto fib_res = ConvexHull::build(fib);
		REQUIRE(fib_res.ok());
		const ConvexHull &fh = fib_res.value();
		CHECK(fh.vertex_count() == 64u);
		CHECK(fh.volume() > 0.0f);

		// Verify all faces are strictly outward CCW and watertight neighbor references exist.
		for (uint32_t fi = 0u; fi < fh.face_count(); ++fi) {
			const auto &f = fh.get_face(fi);
			CHECK(f.vertex_count >= 3u);
			for (uint32_t k = 0u; k < f.vertex_count; ++k) {
				CHECK(fh.face_neighbors()[f.first_index + k] != kInvalidIndex);
			}
			const SimdVec3 v0 = fh.vertices()[fh.face_vertices()[f.first_index]];
			CHECK((SimdVec3::dot(f.normal, fh.centroid() - v0)) < 0.0f);
		}

		const SurfacePressureResult p_fib = fh.compute_surface_pressure(1000.0f, SimdVec3(-1.5f, 4.0f, 2.2f));
		CHECK(p_fib.net_force.length() < 1.0e-2f);
		CHECK(p_fib.net_torque.length() < 5.0e-2f);

		// Verify support point matches brute force over input vertices along 32 random directions.
		TestRng rng(0xFEED'1234'5678ull);
		for (uint32_t d = 0u; d < 32u; ++d) {
			const SimdVec3 dir = rng.next_unit_vec3();
			const SimdVec3 got = fh.support_point(dir);
			float max_dot = -1.0e30f;
			for (const SimdVec3 &v : fib) {
				max_dot = std::max(max_dot, SimdVec3::dot(v, dir));
			}
			CHECK(SimdVec3::dot(got, dir) == doctest::Approx(max_dot).epsilon(1.0e-5f));
		}
	}

	TEST_CASE("TriangleMesh_GEO11_ActiveEdgeSeamInvariance") {
		const SimdVec3 quad_verts[4] = {
			SimdVec3(0.0f, 0.0f, 0.0f),
			SimdVec3(1.0f, 0.0f, 0.0f),
			SimdVec3(1.0f, 0.0f, 1.0f),
			SimdVec3(0.0f, 0.0f, 1.0f),
		};

		// Diagonal A: (0, 2)
		const IndexedTriangle tris_a[2] = {
			IndexedTriangle{0u, 2u, 1u, 1u, 0x07u},
			IndexedTriangle{0u, 3u, 2u, 1u, 0x07u},
		};
		// Diagonal B: (1, 3)
		const IndexedTriangle tris_b[2] = {
			IndexedTriangle{0u, 3u, 1u, 2u, 0x07u},
			IndexedTriangle{1u, 3u, 2u, 2u, 0x07u},
		};

		const auto mesh_a = TriangleMesh::build(quad_verts, tris_a);
		const auto mesh_b = TriangleMesh::build(quad_verts, tris_b);
		REQUIRE(mesh_a.ok());
		REQUIRE(mesh_b.ok());

		// Shared diagonals must be inactive; outer boundary edges must stay active.
		CHECK(mesh_a.value().triangles()[0].active_edges == 0b110u); // edge 0 (0,2) cleared
		CHECK(mesh_a.value().triangles()[1].active_edges == 0b011u); // edge 2 (2,0) cleared
		CHECK(mesh_b.value().triangles()[0].active_edges == 0b101u); // edge 1 (3,1) cleared
		CHECK(mesh_b.value().triangles()[1].active_edges == 0b110u); // edge 0 (1,3) cleared

		// Closest point across both diagonals yields identical distance and exact +Y normal.
		const SimdVec3 probes[3] = {
			SimdVec3(0.5f, 0.3f, 0.5f),
			SimdVec3(0.25f, 0.2f, 0.25f),
			SimdVec3(0.75f, 0.2f, 0.75f),
		};
		for (const SimdVec3 &p : probes) {
			const ClosestPointResult ca = mesh_a.value().closest_point(p);
			const ClosestPointResult cb = mesh_b.value().closest_point(p);
			CHECK(ca.signed_distance == doctest::Approx(cb.signed_distance).epsilon(1.0e-5f));
			CHECK(ca.point.is_close(cb.point, 1.0e-6f));
			CHECK(SimdVec3::dot(ca.normal, SimdVec3::unit_y()) == doctest::Approx(1.0f).epsilon(1.0e-5f));
			CHECK(SimdVec3::dot(cb.normal, SimdVec3::unit_y()) == doctest::Approx(1.0f).epsilon(1.0e-5f));
		}

		// Concave 90-degree valley seam must be inactive; convex 90-degree ridge must be active.
		const SimdVec3 valley_verts[4] = {
			SimdVec3(0.0f, 0.0f, 0.0f),
			SimdVec3(0.0f, 0.0f, 1.0f),
			SimdVec3(1.0f, 0.0f, 0.0f),
			SimdVec3(0.0f, 1.0f, 0.0f),
		};
		const IndexedTriangle valley_tris[2] = {
			IndexedTriangle{0u, 1u, 2u, 0u, 0x07u}, // normal (0, +1, 0)
			IndexedTriangle{1u, 0u, 3u, 0u, 0x07u}, // normal (+1, 0, 0)
		};
		const auto valley = TriangleMesh::build(valley_verts, valley_tris);
		REQUIRE(valley.ok());
		CHECK((valley.value().triangles()[0].active_edges & 0x01u) == 0u);
		CHECK((valley.value().triangles()[1].active_edges & 0x01u) == 0u);

		const SimdVec3 ridge_verts[4] = {
			SimdVec3(0.0f, 1.0f, 0.0f),
			SimdVec3(0.0f, 1.0f, 1.0f),
			SimdVec3(1.0f, 1.0f, 0.0f),
			SimdVec3(0.0f, 0.0f, 0.0f),
		};
		const IndexedTriangle ridge_tris[2] = {
			IndexedTriangle{0u, 1u, 2u, 0u, 0x07u}, // normal (0, +1, 0)
			IndexedTriangle{1u, 0u, 3u, 0u, 0x07u}, // normal (-1, 0, 0)
		};
		const auto ridge = TriangleMesh::build(ridge_verts, ridge_tris);
		REQUIRE(ridge.ok());
		CHECK((ridge.value().triangles()[0].active_edges & 0x01u) != 0u);
		CHECK((ridge.value().triangles()[1].active_edges & 0x01u) != 0u);
	}

	TEST_CASE("TriangleMesh_20kTriangleGridVsBruteForce") {
		std::vector<SimdVec3> verts;
		std::vector<IndexedTriangle> tris;
		build_grid_mesh(100u, 100u, 0.5f, 1.25f, verts, tris);
		REQUIRE(tris.size() == 20000u);

		const auto mesh_res = TriangleMesh::build(verts, tris);
		REQUIRE(mesh_res.ok());
		const TriangleMesh &mesh = mesh_res.value();
		CHECK(mesh.triangle_count() == 20000u);
		CHECK(mesh.vertex_count() == 10201u);

		// u64 SubShapeId round-trip and invalid checks.
		IndexedTriangle fetched;
		CHECK(mesh.try_get_triangle(SubShapeId{19999ull}, fetched));
		CHECK(fetched.i0 == tris[19999u].i0);
		CHECK(fetched.i1 == tris[19999u].i1);
		CHECK(fetched.i2 == tris[19999u].i2);
		CHECK_FALSE(mesh.try_get_triangle(SubShapeId::empty(), fetched));
		CHECK_FALSE(mesh.try_get_triangle(SubShapeId{20000ull}, fetched));

		TestRng rng(0x2000'0100'0100ull);

		// 64 rays vs brute-force scan across all 20,000 triangles.
		uint32_t hit_count = 0u;
		for (uint32_t r = 0u; r < 64u; ++r) {
			Ray3f ray;
			ray.origin = SimdVec3(rng.next_f32(-5.0f, 55.0f), rng.next_f32(3.0f, 12.0f), rng.next_f32(-5.0f, 55.0f));
			ray.direction = SimdVec3(rng.next_f32(-0.5f, 0.5f), -1.0f, rng.next_f32(-0.5f, 0.5f)).normalized();
			ray.max_t = 40.0f;

			const RayHit got = mesh.ray_cast(ray, false);
			float exp_t = ray.max_t;
			uint32_t exp_tri = kInvalidIndex;
			for (uint32_t ti = 0u; ti < static_cast<uint32_t>(tris.size()); ++ti) {
				float t = 0.0f;
				if (brute_ray_triangle(ray, verts[tris[ti].i0], verts[tris[ti].i1], verts[tris[ti].i2], exp_t, t) && t < exp_t) {
					exp_t = t;
					exp_tri = ti;
				}
			}

			CHECK(got.hit == (exp_tri != kInvalidIndex));
			if (got.hit) {
				++hit_count;
				CHECK(got.t == doctest::Approx(exp_t).epsilon(1.0e-4f));
				CHECK(got.sub_shape.bits == static_cast<uint64_t>(exp_tri));
				CHECK(got.material_id == tris[exp_tri].material_id);
				CHECK(SimdVec3::dot(got.normal, ray.direction) <= 1.0e-5f);
			}
		}
		CHECK(hit_count > 30u);

		// 32 closest-point queries vs brute-force scan across all 20,000 triangles.
		for (uint32_t q = 0u; q < 32u; ++q) {
			const SimdVec3 probe = SimdVec3(rng.next_f32(-2.0f, 52.0f), rng.next_f32(-2.0f, 6.0f), rng.next_f32(-2.0f, 52.0f));
			const ClosestPointResult got = mesh.closest_point(probe);

			float best_dsq = std::numeric_limits<float>::infinity();
			SimdVec3 best_cp = SimdVec3::zero();
			for (const IndexedTriangle &tri : tris) {
				const SimdVec3 cp = brute_closest_point_triangle(probe, verts[tri.i0], verts[tri.i1], verts[tri.i2]);
				const float dsq = (probe - cp).length_sq();
				if (dsq < best_dsq) {
					best_dsq = dsq;
					best_cp = cp;
				}
			}
			CHECK(got.signed_distance == doctest::Approx(std::sqrt(best_dsq)).epsilon(1.0e-4f));
			CHECK(got.point.is_close(best_cp, 1.0e-4f));
		}

		// Flat 100x100 grid has zero active diagonal edges across all 20,000 triangles.
		std::vector<SimdVec3> flat_verts;
		std::vector<IndexedTriangle> flat_tris;
		build_grid_mesh(100u, 100u, 0.5f, 0.0f, flat_verts, flat_tris);
		const auto flat_mesh = TriangleMesh::build(flat_verts, flat_tris);
		REQUIRE(flat_mesh.ok());
		for (uint32_t z = 0u; z < 100u; ++z) {
			for (uint32_t x = 0u; x < 100u; ++x) {
				const uint32_t t0 = (z * 100u + x) * 2u;
				const uint32_t t1 = t0 + 1u;
				// Shared diagonal (i00, i11) is edge 2 on t0 and edge 0 on t1; must be inactive everywhere.
				CHECK((flat_mesh.value().triangles()[t0].active_edges & 0x04u) == 0u);
				CHECK((flat_mesh.value().triangles()[t1].active_edges & 0x01u) == 0u);
				if (x > 0u && x < 99u && z > 0u && z < 99u) {
					CHECK(flat_mesh.value().triangles()[t0].active_edges == 0u);
					CHECK(flat_mesh.value().triangles()[t1].active_edges == 0u);
				}
			}
		}
	}

	TEST_CASE("CompoundLayout_Bvh4QueriesSubShapeAndDecorators") {
		TestRng rng(0xC049'00D1'2026ull);
		const LocalBounds unit_box{SimdVec3::splat(-0.5f), SimdVec3::splat(0.5f)};

		std::vector<CompoundChild> children;
		children.reserve(256u);
		for (uint32_t i = 0u; i < 256u; ++i) {
			const SimdVec3 pos = rng.next_vec3(-25.0f, 25.0f);
			const SimdQuat rot = SimdQuat::from_axis_angle(rng.next_unit_vec3(), rng.next_f32(0.0f, boil::units::kTwoPiF));
			const SimdVec3 scale(rng.next_f32(0.5f, 2.0f), rng.next_f32(0.5f, 2.0f), rng.next_f32(0.5f, 2.0f));
			children.push_back(CompoundChild{
				ShapeHandle::make(i, 1u),
				pos,
				rot,
				scale,
				transform_bounds(unit_box, pos, rot, scale),
			});
		}

		auto comp_res = CompoundLayout::build(children);
		REQUIRE(comp_res.ok());
		CompoundLayout &comp = comp_res.value();
		CHECK(comp.child_count() == 256u);
		CHECK(comp.child_id_bits() == 9u); // 9 bits avoids colliding index 255 with all-1s kEmptySubShapeId sentinel.

		// SubShapeId encode/decode round-trip (empty leaf and nested SubShapeIdBuilder leaf).
		for (uint32_t i = 0u; i < 256u; ++i) {
			const SubShapeId flat_id = comp.encode_child_sub_shape(i);
			SubShapeId leaf;
			CHECK(comp.decode_child_sub_shape(flat_id, &leaf) == i);
			CHECK(leaf.is_empty());

			SubShapeIdBuilder nested_builder;
			REQUIRE(nested_builder.push(0x12345u, 20u));
			const SubShapeId nested_leaf = nested_builder.finish();
			const SubShapeId full_id = comp.encode_child_sub_shape(i, nested_leaf);
			SubShapeId decoded_leaf;
			CHECK(comp.decode_child_sub_shape(full_id, &decoded_leaf) == i);
			CHECK(decoded_leaf == nested_leaf);
		}
		CHECK(comp.decode_child_sub_shape(SubShapeId::empty()) == kInvalidIndex);

		// Query AABB vs brute force.
		const LocalBounds qbox{SimdVec3(-6.0f, -6.0f, -6.0f), SimdVec3(6.0f, 6.0f, 6.0f)};
		std::vector<uint32_t> got, exp;
		comp.query_aabb(qbox, [&](uint32_t idx) noexcept { got.push_back(idx); });
		std::sort(got.begin(), got.end());
		for (uint32_t i = 0u; i < 256u; ++i) {
			if (comp.child(i).child_bounds.overlaps(qbox)) {
				exp.push_back(i);
			}
		}
		CHECK(got == exp);

		// Move child 42 far away, refit, and confirm it leaves the old region and appears in the new region.
		const SimdVec3 new_pos(100.0f, 100.0f, 100.0f);
		REQUIRE(comp.update_child_transform(42u, new_pos, SimdQuat::identity(), SimdVec3::splat(1.0f), unit_box).ok());
		REQUIRE(comp.refit().ok());
		uint32_t found_far = 0u;
		comp.query_sphere(new_pos, 1.0f, [&](uint32_t idx) noexcept {
			if (idx == 42u) ++found_far;
		});
		CHECK(found_far == 1u);

		// Decorator transform helpers: Scaled, Rigid, OffsetCom.
		const ScaledTransform st{SimdVec3(2.0f, 0.5f, 4.0f)};
		const SimdVec3 p_local(1.0f, 2.0f, 0.5f);
		CHECK(st.to_child_point(st.to_parent_point(p_local)).is_close(p_local, 1.0e-6f));
		const SimdVec3 n_diag = SimdVec3(1.0f, 1.0f, 0.0f).normalized();
		const SimdVec3 n_world = st.to_parent_normal(n_diag);
		// Tangent vector t = (1, -1, 0) satisfies dot(n_diag, t) == 0; scaled tangent (2, -0.5, 0) must stay orthogonal to n_world.
		CHECK(std::abs(SimdVec3::dot(n_world, st.to_parent_point(SimdVec3(1.0f, -1.0f, 0.0f)))) < 1.0e-5f);
		const Ray3f parent_ray{SimdVec3(4.0f, 1.0f, 8.0f), SimdVec3(-1.0f, 0.0f, 0.0f), 10.0f};
		const Ray3f child_ray = st.to_child_ray(parent_ray);
		CHECK((st.to_parent_point(child_ray.origin + child_ray.direction * 3.0f)).is_close(parent_ray.origin + parent_ray.direction * 3.0f, 1.0e-5f));

		const RigidTransform rt{SimdVec3(3.0f, -2.0f, 7.0f), SimdQuat::from_axis_angle(SimdVec3(0.0f, 1.0f, 0.0f), 0.7f)};
		CHECK(rt.to_child_point(rt.to_parent_point(p_local)).is_close(p_local, 1.0e-5f));
		const RigidTransform rt2{SimdVec3(-1.0f, 4.0f, 0.5f), SimdQuat::from_axis_angle(SimdVec3(1.0f, 0.0f, 0.0f), 1.1f)};
		const RigidTransform composed = rt.compose(rt2);
		CHECK(composed.to_parent_point(p_local).is_close(rt.to_parent_point(rt2.to_parent_point(p_local)), 1.0e-5f));

		const OffsetComTransform oct{SimdVec3(0.25f, -0.5f, 1.0f)};
		CHECK(oct.to_child_point(oct.to_parent_point(p_local)).is_close(p_local, 1.0e-6f));
		const LocalBounds shifted = oct.transform_bounds(unit_box);
		CHECK(shifted.min.is_close(unit_box.min - oct.com_offset, 1.0e-6f));
		CHECK(shifted.max.is_close(unit_box.max - oct.com_offset, 1.0e-6f));
	}

} // TEST_SUITE("L2_MeshAndHull")

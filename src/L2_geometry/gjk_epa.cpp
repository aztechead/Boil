// Boil Physics Engine — Layer 2 GJK, EPA, Linear Shape Cast & Polygon Clipping
// SPDX-License-Identifier: MIT

#include "L2_geometry/gjk_epa.hpp"

#include <algorithm>
#include <cmath>

namespace boil::geom {
namespace {

constexpr float kEpsSq = 1.0e-12f;
constexpr float kEps = 1.0e-6f;
constexpr uint32_t kEpaMaxVerts = 96u;
constexpr uint32_t kEpaMaxFaces = 192u;
constexpr uint32_t kEpaMaxEdges = 192u;

using math::SimdDVec3;
using math::SimdMat44;
using math::SimdVec3;

[[nodiscard]] BOIL_FORCE_INLINE float clampf(float v, float lo, float hi) noexcept { return std::max(lo, std::min(v, hi)); }
[[nodiscard]] BOIL_FORCE_INLINE double clampd(double v, double lo, double hi) noexcept { return std::max(lo, std::min(v, hi)); }

struct SimplexVert { SimdVec3 y = SimdVec3::zero(), a = SimdVec3::zero(), b = SimdVec3::zero(); };
struct SimplexVertD { SimdDVec3 y = SimdDVec3::zero(), a = SimdDVec3::zero(), b = SimdDVec3::zero(); };

SimdVec3 solve_simplex(SimplexVert s[4], uint32_t &io_count, float out_bary[4], SimdVec3 target) noexcept {
	auto set1 = [&](uint32_t i) noexcept { s[0] = s[i]; io_count = 1u; out_bary[0] = 1.0f; return s[0].y; };
	auto set2 = [&](uint32_t i0, uint32_t i1, float w0, float w1) noexcept {
		const SimplexVert v0 = s[i0], v1 = s[i1]; s[0] = v0; s[1] = v1; io_count = 2u; out_bary[0] = w0; out_bary[1] = w1;
		return v0.y * w0 + v1.y * w1;
	};
	auto set3 = [&](uint32_t i0, uint32_t i1, uint32_t i2, float w0, float w1, float w2) noexcept {
		const SimplexVert v0 = s[i0], v1 = s[i1], v2 = s[i2]; s[0] = v0; s[1] = v1; s[2] = v2;
		io_count = 3u; out_bary[0] = w0; out_bary[1] = w1; out_bary[2] = w2;
		return v0.y * w0 + v1.y * w1 + v2.y * w2;
	};
	if (io_count == 1u) { out_bary[0] = 1.0f; return s[0].y; }
	if (io_count == 2u) {
		const SimdVec3 ab = s[1].y - s[0].y; const float ab_sq = ab.length_sq();
		if (ab_sq <= kEpsSq) return set1(1u);
		const float t = clampf(SimdVec3::dot(target - s[0].y, ab) / ab_sq, 0.0f, 1.0f);
		return (t <= 0.0f) ? set1(0u) : ((t >= 1.0f) ? set1(1u) : set2(0u, 1u, 1.0f - t, t));
	}
	if (io_count == 3u) {
		const SimdVec3 a = s[0].y, b = s[1].y, c = s[2].y, ab = b - a, ac = c - a, ap = target - a;
		const float d1 = SimdVec3::dot(ab, ap), d2 = SimdVec3::dot(ac, ap);
		if (d1 <= 0.0f && d2 <= 0.0f) return set1(0u);
		const SimdVec3 bp = target - b; const float d3 = SimdVec3::dot(ab, bp), d4 = SimdVec3::dot(ac, bp);
		if (d3 >= 0.0f && d4 <= d3) return set1(1u);
		const float vc = d1 * d4 - d3 * d2;
		if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
			const float v = (d1 - d3 > kEpsSq) ? (d1 / (d1 - d3)) : 0.0f;
			return set2(0u, 1u, 1.0f - v, v);
		}
		const SimdVec3 cp = target - c; const float d5 = SimdVec3::dot(ab, cp), d6 = SimdVec3::dot(ac, cp);
		if (d6 >= 0.0f && d5 <= d6) return set1(2u);
		const float vb = d5 * d2 - d1 * d6;
		if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
			const float w = (d2 - d6 > kEpsSq) ? (d2 / (d2 - d6)) : 0.0f;
			return set2(0u, 2u, 1.0f - w, w);
		}
		const float va = d3 * d6 - d5 * d4;
		if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
			const float denom = (d4 - d3) + (d5 - d6), w = (denom > kEpsSq) ? ((d4 - d3) / denom) : 0.0f;
			return set2(1u, 2u, 1.0f - w, w);
		}
		const float sum = va + vb + vc;
		if (sum <= kEpsSq) return set1(2u);
		const float inv = 1.0f / sum, v = vb * inv, w = vc * inv;
		return set3(0u, 1u, 2u, 1.0f - v - w, v, w);
	}
	static constexpr uint32_t kFaces[4][4] = {{0u, 1u, 2u, 3u}, {0u, 2u, 3u, 1u}, {0u, 3u, 1u, 2u}, {1u, 3u, 2u, 0u}};
	bool found = false; bool any_degen = false; float best_d2 = 1.0e30f; SimdVec3 best_pt = target;
	SimplexVert best_s[4]; uint32_t best_n = 4u; float best_bary[4] = {0.25f, 0.25f, 0.25f, 0.25f};
	auto eval_face = [&](int f) noexcept {
		const uint32_t i0 = kFaces[f][0], i1 = kFaces[f][1], i2 = kFaces[f][2];
		SimplexVert tri[4] = {s[i0], s[i1], s[i2], {}}; uint32_t tri_n = 3u; float tri_b[4] = {};
		const SimdVec3 pt = solve_simplex(tri, tri_n, tri_b, target);
		const float d2 = (target - pt).length_sq();
		if (!found || d2 < best_d2) {
			found = true; best_d2 = d2; best_pt = pt; best_n = tri_n;
			for (uint32_t k = 0; k < tri_n; ++k) { best_s[k] = tri[k]; best_bary[k] = tri_b[k]; }
		}
	};
	for (int f = 0; f < 4; ++f) {
		const uint32_t i0 = kFaces[f][0], i1 = kFaces[f][1], i2 = kFaces[f][2], opp = kFaces[f][3];
		const SimdVec3 e1 = s[i1].y - s[i0].y, e2 = s[i2].y - s[i0].y, e3 = s[opp].y - s[i0].y;
		SimdVec3 n = SimdVec3::cross(e1, e2);
		const float d_opp = SimdVec3::dot(n, e3);
		if (d_opp > 0.0f) n = -n;
		const float n_len = n.length();
		const float e1_len = e1.length(), e2_len = e2.length(), e3_len = e3.length();
		const bool valid_face = n_len > 1.0e-6f * e1_len * e2_len && n_len > kEpsSq;
		if (!valid_face) any_degen = true;
		const float max_edge = std::max({e1_len, e2_len, e3_len, 1.0f});
		const bool coplanar = valid_face && std::abs(d_opp) <= 1.0e-5f * n_len * max_edge;
		if (SimdVec3::dot(n, target - s[i0].y) > 0.0f || coplanar) eval_face(f);
	}
	if (!found && any_degen) {
		for (int f = 0; f < 4; ++f) eval_face(f);
	}
	if (!found) { out_bary[0] = out_bary[1] = out_bary[2] = out_bary[3] = 0.25f; return target; }
	io_count = best_n;
	for (uint32_t k = 0; k < best_n; ++k) { s[k] = best_s[k]; out_bary[k] = best_bary[k]; }
	return best_pt;
}

// Double-precision Voronoi simplex solver prevents transverse FP32 cancellation on huge (>100 m) faces.
SimdDVec3 solve_simplex_d(SimplexVertD s[4], uint32_t &io_count, double out_bary[4], SimdDVec3 target) noexcept {
	constexpr double kEpsSqD = 1.0e-24;
	auto set1 = [&](uint32_t i) noexcept { s[0] = s[i]; io_count = 1u; out_bary[0] = 1.0; return s[0].y; };
	auto set2 = [&](uint32_t i0, uint32_t i1, double w0, double w1) noexcept {
		const SimplexVertD v0 = s[i0], v1 = s[i1]; s[0] = v0; s[1] = v1; io_count = 2u; out_bary[0] = w0; out_bary[1] = w1;
		return v0.y * w0 + v1.y * w1;
	};
	auto set3 = [&](uint32_t i0, uint32_t i1, uint32_t i2, double w0, double w1, double w2) noexcept {
		const SimplexVertD v0 = s[i0], v1 = s[i1], v2 = s[i2]; s[0] = v0; s[1] = v1; s[2] = v2;
		io_count = 3u; out_bary[0] = w0; out_bary[1] = w1; out_bary[2] = w2;
		return v0.y * w0 + v1.y * w1 + v2.y * w2;
	};
	if (io_count == 1u) { out_bary[0] = 1.0; return s[0].y; }
	if (io_count == 2u) {
		const SimdDVec3 ab = s[1].y - s[0].y; const double ab_sq = ab.length_sq();
		if (ab_sq <= kEpsSqD) return set1(1u);
		const double t = clampd(SimdDVec3::dot(target - s[0].y, ab) / ab_sq, 0.0, 1.0);
		return (t <= 0.0) ? set1(0u) : ((t >= 1.0) ? set1(1u) : set2(0u, 1u, 1.0 - t, t));
	}
	if (io_count == 3u) {
		const SimdDVec3 a = s[0].y, b = s[1].y, c = s[2].y, ab = b - a, ac = c - a, ap = target - a;
		const double d1 = SimdDVec3::dot(ab, ap), d2 = SimdDVec3::dot(ac, ap);
		if (d1 <= 0.0 && d2 <= 0.0) return set1(0u);
		const SimdDVec3 bp = target - b; const double d3 = SimdDVec3::dot(ab, bp), d4 = SimdDVec3::dot(ac, bp);
		if (d3 >= 0.0 && d4 <= d3) return set1(1u);
		const double vc = d1 * d4 - d3 * d2;
		if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
			const double v = (d1 - d3 > kEpsSqD) ? (d1 / (d1 - d3)) : 0.0;
			return set2(0u, 1u, 1.0 - v, v);
		}
		const SimdDVec3 cp = target - c; const double d5 = SimdDVec3::dot(ab, cp), d6 = SimdDVec3::dot(ac, cp);
		if (d6 >= 0.0 && d5 <= d6) return set1(2u);
		const double vb = d5 * d2 - d1 * d6;
		if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
			const double w = (d2 - d6 > kEpsSqD) ? (d2 / (d2 - d6)) : 0.0;
			return set2(0u, 2u, 1.0 - w, w);
		}
		const double va = d3 * d6 - d5 * d4;
		if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
			const double denom = (d4 - d3) + (d5 - d6), w = (denom > kEpsSqD) ? ((d4 - d3) / denom) : 0.0;
			return set2(1u, 2u, 1.0 - w, w);
		}
		const double sum = va + vb + vc;
		if (sum <= kEpsSqD) return set1(2u);
		const double inv = 1.0 / sum, v = vb * inv, w = vc * inv;
		return set3(0u, 1u, 2u, 1.0 - v - w, v, w);
	}
	static constexpr uint32_t kFaces[4][4] = {{0u, 1u, 2u, 3u}, {0u, 2u, 3u, 1u}, {0u, 3u, 1u, 2u}, {1u, 3u, 2u, 0u}};
	bool found = false; bool any_degen = false; double best_d2 = 1.0e300; SimdDVec3 best_pt = target;
	SimplexVertD best_s[4]; uint32_t best_n = 4u; double best_bary[4] = {0.25, 0.25, 0.25, 0.25};
	auto eval_face = [&](int f) noexcept {
		SimplexVertD tri[4] = {s[kFaces[f][0]], s[kFaces[f][1]], s[kFaces[f][2]], {}}; uint32_t tri_n = 3u; double tri_b[4] = {};
		const SimdDVec3 pt = solve_simplex_d(tri, tri_n, tri_b, target);
		const double d2 = (target - pt).length_sq();
		if (!found || d2 < best_d2) {
			found = true; best_d2 = d2; best_pt = pt; best_n = tri_n;
			for (uint32_t k = 0; k < tri_n; ++k) { best_s[k] = tri[k]; best_bary[k] = tri_b[k]; }
		}
	};
	for (int f = 0; f < 4; ++f) {
		const uint32_t i0 = kFaces[f][0], i1 = kFaces[f][1], i2 = kFaces[f][2], opp = kFaces[f][3];
		const SimdDVec3 e1 = s[i1].y - s[i0].y, e2 = s[i2].y - s[i0].y, e3 = s[opp].y - s[i0].y;
		SimdDVec3 n = SimdDVec3::cross(e1, e2);
		const double d_opp = SimdDVec3::dot(n, e3);
		if (d_opp > 0.0) n = -n;
		const double n_len = n.length();
		const double e1_len = e1.length(), e2_len = e2.length(), e3_len = e3.length();
		const bool valid_face = n_len > 1.0e-6 * e1_len * e2_len && n_len > 1.0e-12;
		if (!valid_face) any_degen = true;
		const double max_edge = std::max({e1_len, e2_len, e3_len, 1.0});
		const bool coplanar = valid_face && std::abs(d_opp) <= 1.0e-5 * n_len * max_edge;
		if (SimdDVec3::dot(n, target - s[i0].y) > 0.0 || coplanar) eval_face(f);
	}
	if (!found && any_degen) {
		for (int f = 0; f < 4; ++f) eval_face(f);
	}
	if (!found) { out_bary[0] = out_bary[1] = out_bary[2] = out_bary[3] = 0.25; return target; }
	io_count = best_n;
	for (uint32_t k = 0; k < best_n; ++k) { s[k] = best_s[k]; out_bary[k] = best_bary[k]; }
	return best_pt;
}

void eval_witness(const SimplexVert s[4], uint32_t count, SimdVec3 target, SimdVec3 &out_a, SimdVec3 &out_b) noexcept {
	SimplexVert tmp[4]; uint32_t tmp_n = count; float bary[4] = {};
	for (uint32_t i = 0; i < count; ++i) tmp[i] = s[i];
	(void)solve_simplex(tmp, tmp_n, bary, target);
	SimdVec3 pa = SimdVec3::zero(), pb = SimdVec3::zero();
	for (uint32_t i = 0; i < tmp_n; ++i) { pa += tmp[i].a * bary[i]; pb += tmp[i].b * bary[i]; }
	out_a = pa; out_b = pb;
}

struct EpaFace { uint32_t i0, i1, i2; float32x4_t normal; float distance; bool alive; };
struct EpaEdge { uint32_t u, v; };

struct EpaPolytope {
	float32x4_t y[kEpaMaxVerts], a[kEpaMaxVerts], b[kEpaMaxVerts];
	EpaFace faces[kEpaMaxFaces];
	uint32_t num_verts = 0u, num_faces = 0u;
	SimdVec3 ref_center = SimdVec3::zero();

	uint32_t add_vert(SupportFn sa, SupportFn sb, SimdVec3 dir) noexcept {
		const uint32_t idx = num_verts++;
		const SimdVec3 pa = sa(dir), pb = sb(-dir);
		a[idx] = pa.v; b[idx] = pb.v; y[idx] = (pa - pb).v;
		return idx;
	}
	bool add_face(uint32_t i0, uint32_t i1, uint32_t i2) noexcept {
		if (num_faces >= kEpaMaxFaces) return false;
		const SimdVec3 y0(y[i0]), y1(y[i1]), y2(y[i2]);
		SimdVec3 n = SimdVec3::cross(y1 - y0, y2 - y0);
		const float l2 = n.length_sq();
		if (l2 <= kEpsSq) return false;
		n /= std::sqrt(l2);
		if (SimdVec3::dot(n, y0 - ref_center) < 0.0f) { std::swap(i1, i2); n = -n; }
		faces[num_faces++] = EpaFace{i0, i1, i2, n.v, SimdVec3::dot(n, y0), true};
		return true;
	}
	void compute_face_result(const EpaFace &f, EpaResult &out) const noexcept {
		const SimdVec3 fn(f.normal);
		const SimdVec3 v0(y[f.i0]), e0 = SimdVec3(y[f.i1]) - v0, e1 = SimdVec3(y[f.i2]) - v0, ep = fn * f.distance - v0;
		const float d00 = SimdVec3::dot(e0, e0), d01 = SimdVec3::dot(e0, e1), d11 = SimdVec3::dot(e1, e1);
		const float d20 = SimdVec3::dot(ep, e0), d21 = SimdVec3::dot(ep, e1), denom = d00 * d11 - d01 * d01;
		float w0 = 1.0f / 3.0f, w1 = 1.0f / 3.0f, w2 = 1.0f / 3.0f;
		if (std::abs(denom) > kEpsSq) {
			w1 = (d11 * d20 - d01 * d21) / denom; w2 = (d00 * d21 - d01 * d20) / denom; w0 = 1.0f - w1 - w2;
			if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) {
				w0 = clampf(w0, 0.0f, 1.0f); w1 = clampf(w1, 0.0f, 1.0f); w2 = clampf(w2, 0.0f, 1.0f);
				const float sum = w0 + w1 + w2;
				if (sum > kEps) { w0 /= sum; w1 /= sum; w2 /= sum; } else { w0 = 1.0f; w1 = 0.0f; w2 = 0.0f; }
			}
		}
		out = EpaResult{true, std::max(0.0f, f.distance), fn,
		                SimdVec3(a[f.i0]) * w0 + SimdVec3(a[f.i1]) * w1 + SimdVec3(a[f.i2]) * w2,
		                SimdVec3(b[f.i0]) * w0 + SimdVec3(b[f.i1]) * w1 + SimdVec3(b[f.i2]) * w2};
	}
	bool expand_horizon(uint32_t new_idx) noexcept {
		const SimdVec3 w(y[new_idx]);
		EpaEdge edges[kEpaMaxEdges]; uint32_t edge_n = 0u;
		auto push_edge = [&](uint32_t u, uint32_t v) noexcept {
			for (uint32_t i = 0; i < edge_n; ++i) {
				if (edges[i].u == v && edges[i].v == u) { edges[i] = edges[--edge_n]; return true; }
			}
			if (edge_n >= kEpaMaxEdges) return false;
			edges[edge_n++] = EpaEdge{u, v}; return true;
		};
		bool removed = false;
		for (uint32_t i = 0; i < num_faces; ++i) {
			EpaFace &f = faces[i];
			if (f.alive && SimdVec3::dot(SimdVec3(f.normal), w - SimdVec3(y[f.i0])) > 1.0e-6f) {
				removed = true; f.alive = false;
				if (!push_edge(f.i0, f.i1) || !push_edge(f.i1, f.i2) || !push_edge(f.i2, f.i0)) return false;
			}
		}
		if (!removed || edge_n == 0u) return false;
		uint32_t wr = 0u;
		for (uint32_t i = 0; i < num_faces; ++i) if (faces[i].alive) faces[wr++] = faces[i];
		num_faces = wr;
		for (uint32_t i = 0; i < edge_n; ++i) if (!add_face(edges[i].u, edges[i].v, new_idx)) return false;
		return true;
	}
};

bool init_epa_polytope(EpaPolytope &poly, SupportFn sa, SupportFn sb, const GjkResult &gjk) noexcept {
	auto init_tet = [&](uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) noexcept {
		const SimdVec3 y0(poly.y[i0]), y1(poly.y[i1]), y2(poly.y[i2]), y3(poly.y[i3]);
		poly.ref_center = (y0 + y1 + y2 + y3) * 0.25f;
		const float det = SimdVec3::dot(y1 - y0, SimdVec3::cross(y2 - y0, y3 - y0));
		if (std::abs(det) <= 1.0e-9f) return false;
		poly.num_faces = 0u;
		return poly.add_face(i0, i1, i2) && poly.add_face(i0, i2, i3) && poly.add_face(i0, i3, i1) && poly.add_face(i1, i3, i2);
	};
	auto from_tri = [&](uint32_t i0, uint32_t i1, uint32_t i2) noexcept {
		const SimdVec3 y0(poly.y[i0]), y1(poly.y[i1]), y2(poly.y[i2]);
		const SimdVec3 n = SimdVec3::cross(y1 - y0, y2 - y0).normalized_or(SimdVec3::unit_y());
		if (poly.num_verts + 2u > kEpaMaxVerts) return false;
		const uint32_t pp = poly.add_vert(sa, sb, n), pn = poly.add_vert(sa, sb, -n);
		if (init_tet(i0, i1, i2, pp)) { (void)poly.expand_horizon(pn); return true; }
		if (init_tet(i0, i1, i2, pn)) { (void)poly.expand_horizon(pp); return true; }
		return false;
	};
	auto from_line = [&](uint32_t i0, uint32_t i1) noexcept {
		const SimdVec3 axis = (SimdVec3(poly.y[i1]) - SimdVec3(poly.y[i0])).normalized_or(SimdVec3::unit_y()), d0 = axis.perpendicular();
		if (poly.num_verts + 3u > kEpaMaxVerts) return false;
		const uint32_t p0 = poly.add_vert(sa, sb, d0);
		const uint32_t p1 = poly.add_vert(sa, sb, math::SimdQuat::from_axis_angle(axis, units::deg_to_rad(120.0f)).rotate(d0));
		const uint32_t p2 = poly.add_vert(sa, sb, math::SimdQuat::from_axis_angle(axis, units::deg_to_rad(240.0f)).rotate(d0));
		if (init_tet(i0, i1, p0, p1)) { (void)poly.expand_horizon(p2); return true; }
		return init_tet(i0, p0, p1, p2) || init_tet(i1, p0, p1, p2);
	};
	if (gjk.simplex_size == 0u) return false;
	poly.num_verts = std::min(gjk.simplex_size, 4u);
	for (uint32_t i = 0; i < poly.num_verts; ++i) {
		poly.a[i] = gjk.simplex_a[i].v; poly.b[i] = gjk.simplex_b[i].v;
		poly.y[i] = (gjk.simplex_a[i] - gjk.simplex_b[i]).v;
	}
	if (poly.num_verts == 4u) {
		if (init_tet(0u, 1u, 2u, 3u)) return true;
		float best_a = 0.0f; uint32_t b0 = 0u, b1 = 1u, b2 = 2u;
		for (uint32_t i = 0; i < 4u; ++i)
			for (uint32_t j = i + 1u; j < 4u; ++j)
				for (uint32_t k = j + 1u; k < 4u; ++k) {
					const SimdVec3 yi(poly.y[i]);
					const float a2 = SimdVec3::cross(SimdVec3(poly.y[j]) - yi, SimdVec3(poly.y[k]) - yi).length_sq();
					if (a2 > best_a) { best_a = a2; b0 = i; b1 = j; b2 = k; }
				}
		if (best_a > 1.0e-8f && from_tri(b0, b1, b2)) return true;
	}
	if (poly.num_verts >= 3u && SimdVec3::cross(SimdVec3(poly.y[1]) - SimdVec3(poly.y[0]), SimdVec3(poly.y[2]) - SimdVec3(poly.y[0])).length_sq() > 1.0e-8f && from_tri(0u, 1u, 2u)) return true;
	if (poly.num_verts >= 2u && (SimdVec3(poly.y[1]) - SimdVec3(poly.y[0])).length_sq() > 1.0e-8f && from_line(0u, 1u)) return true;
	poly.num_verts = 0u; poly.num_faces = 0u;
	const uint32_t p0 = poly.add_vert(sa, sb, SimdVec3(0.0f, 1.0f, 0.0f));
	const uint32_t p1 = poly.add_vert(sa, sb, SimdVec3(-1.0f, -1.0f, -1.0f));
	const uint32_t p2 = poly.add_vert(sa, sb, SimdVec3(1.0f, -1.0f, -1.0f));
	const uint32_t p3 = poly.add_vert(sa, sb, SimdVec3(0.0f, -1.0f, 1.0f));
	if (init_tet(p0, p1, p2, p3)) return true;
	return init_tet(p0, p1, poly.add_vert(sa, sb, SimdVec3::unit_x()), poly.add_vert(sa, sb, -SimdVec3::unit_x()));
}

ContactPatch swap_patch(ContactPatch p) noexcept {
	p.normal = -p.normal;
	for (uint32_t i = 0; i < p.count; ++i) std::swap(p.points_a[i], p.points_b[i]);
	return p;
}

} // namespace

GjkResult gjk_closest_points(SupportFn a, SupportFn b, SimdVec3 initial_dir, float tolerance, uint32_t max_iterations) noexcept {
	GjkResult res;
	const SimdVec3 dir = initial_dir.is_near_zero() ? SimdVec3::unit_x() : initial_dir;
	SimplexVert simplex[4]; float bary[4] = {};
	simplex[0].a = a(dir); simplex[0].b = b(-dir); simplex[0].y = simplex[0].a - simplex[0].b;
	uint32_t count = 1u;
	SimdVec3 v = simplex[0].y;
	const float tol_sq = tolerance * tolerance;
	for (uint32_t iter = 0; iter < max_iterations; ++iter) {
		const float v_sq = v.length_sq();
		if (v_sq <= tol_sq) { res.intersecting = true; res.distance = 0.0f; break; }
		const SimdVec3 sa = a(-v), sb = b(v), w = sa - sb;
		if (v_sq - SimdVec3::dot(v, w) <= std::max(tol_sq, 1.0e-6f * v_sq)) break;
		bool dup = false;
		for (uint32_t i = 0; i < count; ++i) if ((simplex[i].y - w).length_sq() <= kEpsSq) { dup = true; break; }
		if (dup || count >= 4u) break;
		simplex[count++] = SimplexVert{w, sa, sb};
		const SimdVec3 closest = solve_simplex(simplex, count, bary, SimdVec3::zero());
		const float new_sq = closest.length_sq();
		if (count == 4u || new_sq <= tol_sq) { v = closest; res.intersecting = true; res.distance = 0.0f; break; }
		if (new_sq >= v_sq - 1.0e-10f * v_sq) break;
		v = closest;
	}
	res.simplex_size = count;
	for (uint32_t i = 0; i < count; ++i) { res.simplex_a[i] = simplex[i].a; res.simplex_b[i] = simplex[i].b; }
	if (!res.intersecting) {
		const float dist = v.length();
		res.distance = dist;
		res.separating_axis = (dist > kEps) ? (-v / dist) : SimdVec3::zero();
		eval_witness(simplex, count, SimdVec3::zero(), res.point_a, res.point_b);
	} else if (count < 4u) {
		eval_witness(simplex, count, SimdVec3::zero(), res.point_a, res.point_b);
	}
	return res;
}

EpaResult epa_penetration(SupportFn a, SupportFn b, const GjkResult &gjk, float tolerance, uint32_t max_iterations) noexcept {
	EpaResult out;
	if (!gjk.intersecting) return out;
	EpaPolytope poly;
	if (!init_epa_polytope(poly, a, b, gjk) || poly.num_faces == 0u) {
		return EpaResult{true, 0.0f, SimdVec3::unit_y(), gjk.point_a, gjk.point_b};
	}
	auto find_closest = [&]() noexcept -> uint32_t {
		uint32_t idx = UINT32_MAX; float best_d = 1.0e30f;
		for (uint32_t i = 0; i < poly.num_faces; ++i) {
			if (poly.faces[i].alive && poly.faces[i].distance < best_d) { best_d = poly.faces[i].distance; idx = i; }
		}
		return idx;
	};
	for (uint32_t iter = 0; iter < max_iterations; ++iter) {
		const uint32_t best_idx = find_closest();
		if (best_idx == UINT32_MAX) break;
		const EpaFace best = poly.faces[best_idx];
		const SimdVec3 best_n(best.normal);
		const SimdVec3 sa = a(best_n), sb = b(-best_n), w = sa - sb;
		if (SimdVec3::dot(w, best_n) - best.distance <= tolerance * std::max(1.0e-2f, std::abs(best.distance))) {
			poly.compute_face_result(best, out); return out;
		}
		bool dup = false;
		for (uint32_t i = 0; i < poly.num_verts; ++i) if ((SimdVec3(poly.y[i]) - w).length_sq() <= kEpsSq) { dup = true; break; }
		if (dup || poly.num_verts >= kEpaMaxVerts) { poly.compute_face_result(best, out); return out; }
		const uint32_t new_idx = poly.num_verts++;
		poly.y[new_idx] = w.v; poly.a[new_idx] = sa.v; poly.b[new_idx] = sb.v;
		if (!poly.expand_horizon(new_idx)) { poly.compute_face_result(best, out); return out; }
	}
	const uint32_t final_idx = find_closest();
	if (final_idx != UINT32_MAX) poly.compute_face_result(poly.faces[final_idx], out);
	return out;
}

ShapeCastResult gjk_cast_shape(
	SupportFn a, SupportFn b, SimdDVec3 sweep_a_rel_b, float tolerance, uint32_t max_iterations,
	double max_t, bool skip_t0_overlap_check, float radius_a, float radius_b, bool *out_unresolved_t0,
	double *out_t_f64) noexcept {
	if (out_unresolved_t0 != nullptr) *out_unresolved_t0 = false;
	if (out_t_f64 != nullptr) *out_t_f64 = 1.0e30;
	ShapeCastResult res;
	if (max_t < 0.0) return res;
	const SimdDVec3 rd = sweep_a_rel_b;
	const SimdVec3 r = rd.to_vec3f();
	const double ra = std::max(0.0, static_cast<double>(radius_a));
	const double rb = std::max(0.0, static_cast<double>(radius_b));
	const double r_sum = ra + rb;
	const double tol = std::max(1.0e-7, static_cast<double>(tolerance));
	const double tol_sq = tol * tol;
	const double hit_tol = r_sum + tol;
	const double hit_tol_sq = hit_tol * hit_tol;
	double lambda = 0.0;
	SimdDVec3 x = SimdDVec3::zero(), n = SimdDVec3::zero();
	SimplexVertD simplex[4];
	uint32_t count = 0u;
	double bary[4] = {};
	const SimdDVec3 init_dir_d = (rd.length_sq() <= 1.0e-24) ? SimdDVec3::unit_x() : -rd;
	const SimdVec3 init_dir = init_dir_d.to_vec3f();
	SimdDVec3 v = x - SimdDVec3::from_vec3f(a(init_dir) - b(-init_dir));
	if (v.length_sq() <= tol_sq) v = init_dir_d;

	for (uint32_t iter = 0u; iter < max_iterations; ++iter) {
		const double v_sq_before = v.length_sq();
		if (v_sq_before <= 1.0e-24) break;
		const double v_len = std::sqrt(v_sq_before);
		const SimdDVec3 v_unit = v / v_len;
		const SimdVec3 vf = v_unit.to_vec3f();
		const SimdDVec3 sa = SimdDVec3::from_vec3f(a(vf));
		const SimdDVec3 sb = SimdDVec3::from_vec3f(b(-vf));
		const SimdDVec3 w = sa - sb;
		const double v_unit_xw = SimdDVec3::dot(v_unit, x - w);
		const double gap = v_unit_xw - r_sum;
		bool shifted = false;
		if (gap > 0.0) {
			const double v_unit_r = SimdDVec3::dot(v_unit, rd);
			if (v_unit_r <= 0.0) return res;
			lambda += gap / v_unit_r;
			if (lambda > max_t) return res;
			x = -rd * lambda;
			n = v_unit;
			shifted = true;
		} else if (v_len - v_unit_xw <= std::max(tol, 1.0e-6 * v_len)) {
			break;
		}
		const double dup_eps = 1.0e-12 * std::max(1.0, w.length_sq());
		bool dup = false;
		for (uint32_t i = 0u; i < count; ++i) {
			if ((simplex[i].y - w).length_sq() <= dup_eps) { dup = true; break; }
		}
		if (!shifted) {
			if (dup || count >= 4u) break;
		} else if (dup) {
			// van den Bergen (2004) simplex shift: re-project shifted query x onto retained simplex.
			v = x - solve_simplex_d(simplex, count, bary, x);
			if (v.length_sq() <= hit_tol_sq) break;
			if (count > 1u) {
				simplex[0] = SimplexVertD{w, sa, sb};
				count = 1u;
				bary[0] = 1.0;
				v = x - w;
			}
			continue;
		} else if (count >= 4u) {
			count = 0u;
		}
		simplex[count++] = SimplexVertD{w, sa, sb};
		v = x - solve_simplex_d(simplex, count, bary, x);
		if (count == 4u || v.length_sq() <= hit_tol_sq) break;
	}
	if (lambda <= 0.0 && n.length_sq() <= 1.0e-24) {
		if (skip_t0_overlap_check || r_sum > 0.0) {
			if (out_unresolved_t0 != nullptr) *out_unresolved_t0 = true;
			return res;
		}
		const double r_len = rd.length();
		GjkResult gjk;
		if (count == 4u && v.length_sq() <= tol_sq) {
			// Reuse the exact FP64 origin-enclosing simplex instead of re-running FP32 GJK,
			// which can falsely report separation on large faces (e.g. 64 m floors).
			gjk.intersecting = true;
			gjk.distance = 0.0f;
			gjk.simplex_size = 4u;
			for (uint32_t i = 0u; i < 4u; ++i) {
				gjk.simplex_a[i] = simplex[i].a.to_vec3f();
				gjk.simplex_b[i] = simplex[i].b.to_vec3f();
			}
		} else {
			gjk = gjk_closest_points(a, b, r.is_near_zero() ? SimdVec3::unit_x() : r, tolerance, max_iterations);
		}
		if (gjk.intersecting) {
			const EpaResult epa = epa_penetration(a, b, gjk, tolerance, max_iterations);
			const SimdVec3 cn = epa.valid ? epa.normal.normalized_or(SimdVec3::zero()) : SimdVec3::zero();
			if (cn.is_near_zero() || r_len <= static_cast<double>(kEps) || SimdDVec3::dot(rd, SimdDVec3::from_vec3f(cn)) <= 1.0e-4 * r_len) return res;
			if (out_t_f64 != nullptr) *out_t_f64 = 0.0;
			return ShapeCastResult{true, 0.0f, epa.point_a, epa.point_b, cn};
		}
		const SimdVec3 cn = gjk.separating_axis.normalized_or(SimdVec3::zero());
		if (gjk.distance > tolerance * 4.0f || cn.is_near_zero() || r_len <= static_cast<double>(kEps) || SimdDVec3::dot(rd, SimdDVec3::from_vec3f(cn)) <= 1.0e-4 * r_len) return res;
		if (out_t_f64 != nullptr) *out_t_f64 = 0.0;
		return ShapeCastResult{true, 0.0f, gjk.point_a, gjk.point_b, cn};
	}
	const SimdVec3 hit_n = n.normalized_or(SimdDVec3::zero(), 1.0e-24).to_vec3f();
	if (hit_n.is_near_zero()) return res;
	const double lam_clamped = clampd(lambda, 0.0, max_t);
	if (out_t_f64 != nullptr) *out_t_f64 = lam_clamped;
	res.hit = true;
	res.t = static_cast<float>(lam_clamped);
	res.normal = hit_n;
	if (count > 0u) {
		SimdDVec3 pa = SimdDVec3::zero(), pb = SimdDVec3::zero();
		for (uint32_t i = 0u; i < count; ++i) {
			pa += simplex[i].a * bary[i];
			pb += simplex[i].b * bary[i];
		}
		const SimdDVec3 nd = SimdDVec3::from_vec3f(hit_n);
		res.point_a = (pa + rd * lam_clamped + nd * ra).to_vec3f();
		res.point_b = (pb - nd * rb).to_vec3f();
	}
	return res;
}

ShapeCastResult cast_convex_plane(
	const ConvexPrimitive &convex, const SimdMat44 &tf_convex, SimdVec3 sweep,
	const PlaneDesc &plane, const SimdMat44 &tf_plane) noexcept {
	ShapeCastResult res;
	const SimdVec3 n_local = plane.normal.normalized_or(SimdVec3::unit_y());
	const SimdVec3 n_world = tf_plane.transform_dir(n_local).normalized_or(SimdVec3::unit_y());
	const SimdVec3 p0_world = tf_plane.transform_point(-n_local * plane.constant);
	const SimdVec3 pa_min = support_point_world(convex, tf_convex, -n_world);
	const float sd = SimdVec3::dot(n_world, pa_min - p0_world);
	if (sd <= 0.0f) {
		return ShapeCastResult{true, 0.0f, pa_min, pa_min - n_world * sd, -n_world};
	}
	const float denom = SimdVec3::dot(n_world, sweep);
	if (denom >= -1.0e-8f) return res;
	const float t = -sd / denom;
	if (t >= 0.0f && t <= 1.0f) {
		const SimdVec3 pt = pa_min + sweep * t;
		return ShapeCastResult{true, t, pt, pt, -n_world};
	}
	return res;
}

uint32_t clip_polygon_against_plane(
	const SimdVec3 *in_poly, uint32_t in_count, SimdVec3 plane_origin,
	SimdVec3 inward_normal, SimdVec3 *out_poly, uint32_t max_out) noexcept {
	if (in_count == 0u || max_out == 0u) return 0u;
	uint32_t out_n = 0u;
	SimdVec3 prev = in_poly[in_count - 1u];
	float prev_d = SimdVec3::dot(prev - plane_origin, inward_normal);
	bool prev_in = prev_d >= 0.0f;
	for (uint32_t i = 0; i < in_count; ++i) {
		const SimdVec3 curr = in_poly[i];
		const float curr_d = SimdVec3::dot(curr - plane_origin, inward_normal);
		const bool curr_in = curr_d >= 0.0f;
		if (curr_in != prev_in && std::abs(prev_d - curr_d) > 1.0e-12f && out_n < max_out) {
			out_poly[out_n++] = prev + (curr - prev) * clampf(prev_d / (prev_d - curr_d), 0.0f, 1.0f);
		}
		if (curr_in && out_n < max_out) out_poly[out_n++] = curr;
		prev = curr; prev_d = curr_d; prev_in = curr_in;
	}
	return out_n;
}

uint32_t clip_polygon_against_face(
	const SimdVec3 *in_poly, uint32_t in_count, const SimdVec3 *ref_face,
	uint32_t ref_count, SimdVec3 face_normal, SimdVec3 *out_poly, uint32_t max_out) noexcept {
	if (in_count < 2u || ref_count < 3u || max_out == 0u) return 0u;
	SimdVec3 center = SimdVec3::zero();
	for (uint32_t i = 0; i < ref_count; ++i) center += ref_face[i];
	center /= static_cast<float>(ref_count);
	SimdVec3 buf_a[32], buf_b[32];
	const uint32_t cap = std::min(32u, max_out);
	uint32_t count = std::min(in_count, cap);
	for (uint32_t i = 0; i < count; ++i) buf_a[i] = in_poly[i];
	SimdVec3 *src = buf_a, *dst = buf_b;
	for (uint32_t i = 0; i < ref_count; ++i) {
		const SimdVec3 e0 = ref_face[i], e1 = ref_face[(i + 1u) % ref_count];
		SimdVec3 inward = SimdVec3::cross(face_normal, e1 - e0);
		if (SimdVec3::dot(inward, center - e0) < 0.0f) inward = -inward;
		count = clip_polygon_against_plane(src, count, e0, inward, dst, cap);
		if (count == 0u) return 0u;
		std::swap(src, dst);
	}
	for (uint32_t i = 0; i < count; ++i) out_poly[i] = src[i];
	return count;
}

void reduce_manifold_to_4(
	const SimdVec3 *points_a, const SimdVec3 *points_b, const float *depths,
	uint32_t count, SimdVec3 normal, ContactPatch &out_patch) noexcept {
	out_patch = ContactPatch{};
	if (count == 0u) return;
	out_patch.normal = normal;
	float max_d = 0.0f;
	for (uint32_t i = 0; i < count; ++i) max_d = std::max(max_d, depths[i]);
	out_patch.penetration = max_d;
	if (count <= ContactPatch::kMaxPoints) {
		out_patch.count = count;
		for (uint32_t i = 0; i < count; ++i) { out_patch.points_a[i] = points_a[i]; out_patch.points_b[i] = points_b[i]; }
		return;
	}
	uint32_t i0 = 0u, i1 = 0u, i2 = 0u, i3 = 0u;
	for (uint32_t i = 1u; i < count; ++i) if (depths[i] > depths[i0]) i0 = i;
	float best = -1.0f;
	for (uint32_t i = 0; i < count; ++i) {
		const float d2 = (points_a[i] - points_a[i0]).length_sq();
		if (i != i0 && d2 > best) { best = d2; i1 = i; }
	}
	best = -1.0f;
	const SimdVec3 e01 = points_a[i1] - points_a[i0];
	for (uint32_t i = 0; i < count; ++i) {
		const float a2 = SimdVec3::cross(e01, points_a[i] - points_a[i0]).length_sq();
		if (i != i0 && i != i1 && a2 > best) { best = a2; i2 = i; }
	}
	const SimdVec3 tri_n = SimdVec3::cross(e01, points_a[i2] - points_a[i0]);
	auto abs_area = [&](uint32_t p, uint32_t q, uint32_t r) noexcept {
		return std::abs(SimdVec3::dot(SimdVec3::cross(points_a[q] - points_a[p], points_a[r] - points_a[p]), tri_n));
	};
	best = -1.0f;
	for (uint32_t i = 0; i < count; ++i) {
		if (i == i0 || i == i1 || i == i2) continue;
		const float area = abs_area(i0, i1, i) + abs_area(i1, i2, i) + abs_area(i2, i0, i);
		if (area > best) { best = area; i3 = i; }
	}
	const uint32_t pick[4] = {i0, i1, i2, i3};
	out_patch.count = 4u;
	for (uint32_t k = 0; k < 4u; ++k) { out_patch.points_a[k] = points_a[pick[k]]; out_patch.points_b[k] = points_b[pick[k]]; }
}

ContactPatch collide_convex_pair(const ConvexPrimitive &a, const SimdMat44 &tf_a, const ConvexPrimitive &b, const SimdMat44 &tf_b) noexcept {
	if (a.kind == ShapeKind::Empty || b.kind == ShapeKind::Empty) return ContactPatch{};
	if (a.kind == ShapeKind::Plane && b.kind == ShapeKind::Plane) return ContactPatch{};
	if (b.kind == ShapeKind::Plane) return collide_convex_plane(a, tf_a, b.data.plane, tf_b);
	if (a.kind == ShapeKind::Plane) return swap_patch(collide_convex_plane(b, tf_b, a.data.plane, tf_a));
	if (a.kind == ShapeKind::Sphere && b.kind == ShapeKind::Sphere) return collide_sphere_sphere(a.data.sphere, tf_a, b.data.sphere, tf_b);
	if (a.kind == ShapeKind::Sphere && b.kind == ShapeKind::Box) return collide_sphere_box(a.data.sphere, tf_a, b.data.box, tf_b);
	if (a.kind == ShapeKind::Box && b.kind == ShapeKind::Sphere) return swap_patch(collide_sphere_box(b.data.sphere, tf_b, a.data.box, tf_a));
	if (a.kind == ShapeKind::Sphere && b.kind == ShapeKind::Capsule) return collide_sphere_capsule(a.data.sphere, tf_a, b.data.capsule, tf_b);
	if (a.kind == ShapeKind::Capsule && b.kind == ShapeKind::Sphere) return swap_patch(collide_sphere_capsule(b.data.sphere, tf_b, a.data.capsule, tf_a));
	if (a.kind == ShapeKind::Capsule && b.kind == ShapeKind::Capsule) return collide_capsule_capsule(a.data.capsule, tf_a, b.data.capsule, tf_b);
	if (a.kind == ShapeKind::Box && b.kind == ShapeKind::Box && a.data.box.convex_radius == 0.0f && b.data.box.convex_radius == 0.0f) {
		return collide_box_box_sat(a.data.box, tf_a, b.data.box, tf_b);
	}
	const TransformedPrimitiveSupport sup_a{&a, &tf_a}, sup_b{&b, &tf_b};
	const GjkResult gjk = gjk_closest_points(sup_a.as_support(), sup_b.as_support(), (tf_b.translation() - tf_a.translation()).normalized_or(SimdVec3::unit_x()));
	if (!gjk.intersecting) return ContactPatch{};
	const EpaResult epa = epa_penetration(sup_a.as_support(), sup_b.as_support(), gjk);
	if (!epa.valid) return ContactPatch{};
	ContactPatch patch;
	patch.normal = epa.normal; patch.penetration = epa.penetration; patch.count = 1u;
	patch.points_a[0] = epa.point_a; patch.points_b[0] = epa.point_b;
	return patch;
}

} // namespace boil::geom

// Boil Physics Engine — Layer 2 Robust 3D QuickHull Implementation
// SPDX-License-Identifier: MIT

#include "L2_geometry/convex_hull.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace boil::geom {

namespace {

using DVec3 = math::SimdDVec3;

struct QhFace {
	uint32_t v[3] = {};
	uint32_t nbr[3] = {kInvalidIndex, kInvalidIndex, kInvalidIndex};
	uint8_t nbr_edge[3] = {};
	DVec3 normal = DVec3::zero();
	double d = 0.0;
	bool alive = true;
	std::vector<uint32_t> conflict;

	[[nodiscard]] double dist(const DVec3 &p) const noexcept { return DVec3::dot(normal, p) + d; }
};

struct HorizonEdge {
	uint32_t u = 0u, v = 0u, opp_face = kInvalidIndex;
	uint8_t opp_edge = 0u;
};

struct DirectedEdgeEntry {
	uint32_t u = 0u, v = 0u, face = 0u, slot = 0u;
};

[[nodiscard]] inline bool compute_tri_plane(
	const DVec3 &a, const DVec3 &b, const DVec3 &c,
	DVec3 &out_n, double &out_d, double min_area_sq) noexcept {
	const DVec3 cr = DVec3::cross(b - a, c - a);
	const double lsq = cr.length_sq();
	if (lsq <= min_area_sq) return false;
	out_n = cr / std::sqrt(lsq);
	out_d = -DVec3::dot(out_n, a);
	return true;
}

inline void collect_horizon(
	const std::vector<QhFace> &faces,
	const std::vector<uint8_t> &visible,
	std::vector<HorizonEdge> &out_h) {
	out_h.clear();
	for (uint32_t fi = 0u; fi < static_cast<uint32_t>(faces.size()); ++fi) {
		if (!visible[fi] || !faces[fi].alive) continue;
		const QhFace &f = faces[fi];
		for (uint32_t e = 0u; e < 3u; ++e) {
			const uint32_t nf = f.nbr[e];
			if (nf == kInvalidIndex || !faces[nf].alive || !visible[nf]) {
				out_h.push_back(HorizonEdge{f.v[e], f.v[(e + 1u) % 3u], nf, f.nbr_edge[e]});
			}
		}
	}
}

[[nodiscard]] inline bool order_horizon_loop(
	const std::vector<HorizonEdge> &raw,
	std::vector<HorizonEdge> &ordered,
	uint32_t &out_bad_v) {
	ordered.clear();
	out_bad_v = kInvalidIndex;
	const uint32_t n = static_cast<uint32_t>(raw.size());
	if (n < 3u) return false;

	std::vector<uint8_t> used(n, 0u);
	ordered.push_back(raw[0u]);
	used[0u] = 1u;
	while (ordered.size() < n) {
		const uint32_t cur = ordered.back().v;
		uint32_t found = kInvalidIndex, matches = 0u;
		for (uint32_t i = 0u; i < n; ++i) {
			if (!used[i] && raw[i].u == cur) {
				found = i;
				++matches;
			}
		}
		if (matches != 1u) {
			out_bad_v = cur;
			return false;
		}
		used[found] = 1u;
		ordered.push_back(raw[found]);
	}
	if (ordered.back().v != ordered.front().u) {
		out_bad_v = ordered.back().v;
		return false;
	}
	return true;
}

[[nodiscard]] inline uint32_t best_conflict_face(
	const std::vector<QhFace> &faces,
	const std::vector<uint32_t> &cands,
	const DVec3 &p, double eps) noexcept {
	uint32_t best_f = kInvalidIndex;
	double best_d = eps;
	for (uint32_t fi : cands) {
		if (!faces[fi].alive) continue;
		const double d = faces[fi].dist(p);
		if (d > best_d) {
			best_d = d;
			best_f = fi;
		}
	}
	return best_f;
}

[[nodiscard]] inline DVec3 newell_normal(const std::vector<DVec3> &pts, const std::vector<uint32_t> &poly) noexcept {
	DVec3 n = DVec3::zero();
	const uint32_t m = static_cast<uint32_t>(poly.size());
	for (uint32_t i = 0u; i < m; ++i) {
		const DVec3 &a = pts[poly[i]];
		const DVec3 &b = pts[poly[(i + 1u) % m]];
		n = DVec3(
			n.x() + (a.y() - b.y()) * (a.z() + b.z()),
			n.y() + (a.z() - b.z()) * (a.x() + b.x()),
			n.z() + (a.x() - b.x()) * (a.y() + b.y()));
	}
	return n;
}

[[nodiscard]] inline double cov_diag(double a, double b, double c) noexcept {
	return 2.0 * (a * a + b * b + c * c + a * b + b * c + c * a);
}

[[nodiscard]] inline double cov_off(double a0, double a1, double b0, double b1, double c0, double c1) noexcept {
	return 2.0 * (a0 * a1 + b0 * b1 + c0 * c1) + a0 * b1 + b0 * a1 + b0 * c1 + c0 * b1 + c0 * a1 + a0 * c1;
}

[[nodiscard]] inline math::SimdVec3 closest_pt_tri(math::SimdVec3 p, math::SimdVec3 a, math::SimdVec3 b, math::SimdVec3 c) noexcept {
	constexpr float kDenEps = 1.0e-20f;
	const math::SimdVec3 ab = b - a, ac = c - a, ap = p - a, bp = p - b, cp = p - c;
	const float d1 = math::SimdVec3::dot(ab, ap), d2 = math::SimdVec3::dot(ac, ap);
	if (d1 <= 0.0f && d2 <= 0.0f) return a;
	const float d3 = math::SimdVec3::dot(ab, bp), d4 = math::SimdVec3::dot(ac, bp);
	if (d3 >= 0.0f && d4 <= d3) return b;
	const float vc = d1 * d4 - d3 * d2;
	if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + ab * ((d1 - d3 > kDenEps) ? (d1 / (d1 - d3)) : 0.0f);
	const float d5 = math::SimdVec3::dot(ab, cp), d6 = math::SimdVec3::dot(ac, cp);
	if (d6 >= 0.0f && d5 <= d6) return c;
	const float vb = d5 * d2 - d1 * d6;
	if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + ac * ((d2 - d6 > kDenEps) ? (d2 / (d2 - d6)) : 0.0f);
	const float va = d3 * d6 - d5 * d4;
	if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
		const float den = (d4 - d3) + (d5 - d6);
		return b + (c - b) * ((den > kDenEps) ? ((d4 - d3) / den) : 0.0f);
	}
	const float sum = va + vb + vc;
	return (sum > kDenEps) ? (a + ab * (vb / sum) + ac * (vc / sum)) : a;
}

} // namespace

Result<ConvexHull> ConvexHull::build(std::span<const math::SimdVec3> points, float convex_radius) noexcept {
	if (!std::isfinite(convex_radius) || convex_radius < 0.0f) return ErrorCode::InvalidArgument;
	if (points.size() < 4u) return ErrorCode::DegenerateGeometry;

	DVec3 min_p = DVec3::from_vec3f(points[0u]);
	DVec3 max_p = min_p;
	for (const math::SimdVec3 &p : points) {
		if (!p.is_finite()) return ErrorCode::InvalidArgument;
		const DVec3 dp = DVec3::from_vec3f(p);
		min_p = DVec3::min(min_p, dp);
		max_p = DVec3::max(max_p, dp);
	}

	const DVec3 ext = max_p - min_p;
	const double scale = std::max({ext.x(), ext.y(), ext.z()});
	if (scale <= 1.0e-9) return ErrorCode::DegenerateGeometry;

	const DVec3 origin = (min_p + max_p) * 0.5;
	const double dedup_eps = scale * 1.0e-6;
	const double dedup_eps_sq = dedup_eps * dedup_eps;
	const double plane_eps = scale * 1.0e-6;
	const double min_area_sq = (scale * scale) * 1.0e-18;

	// Center points at bbox midpoint and lexicographically deduplicate.
	std::vector<DVec3> shifted;
	shifted.reserve(points.size());
	for (const math::SimdVec3 &p : points) shifted.push_back(DVec3::from_vec3f(p) - origin);

	std::vector<uint32_t> order(shifted.size());
	for (uint32_t i = 0u; i < static_cast<uint32_t>(order.size()); ++i) order[i] = i;
	std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) noexcept {
		const DVec3 &pa = shifted[a], &pb = shifted[b];
		if (pa.x() != pb.x()) return pa.x() < pb.x();
		if (pa.y() != pb.y()) return pa.y() < pb.y();
		return pa.z() < pb.z();
	});

	std::vector<DVec3> pts;
	pts.reserve(shifted.size());
	for (uint32_t idx : order) {
		const DVec3 &p = shifted[idx];
		bool dup = false;
		for (std::size_t k = pts.size(); k > 0u; --k) {
			const DVec3 &prev = pts[k - 1u];
			if ((p.x() - prev.x()) > dedup_eps) break;
			if ((p - prev).length_sq() <= dedup_eps_sq) {
				dup = true;
				break;
			}
		}
		if (!dup) pts.push_back(p);
	}
	if (pts.size() < 4u) return ErrorCode::DegenerateGeometry;

	// Initial non-degenerate tetrahedron from extremal points.
	uint32_t ext_idx[6] = {};
	for (uint32_t i = 1u; i < static_cast<uint32_t>(pts.size()); ++i) {
		for (uint32_t a = 0u; a < 3u; ++a) {
			if (pts[i][a] < pts[ext_idx[a * 2u]][a]) ext_idx[a * 2u] = i;
			if (pts[i][a] > pts[ext_idx[a * 2u + 1u]][a]) ext_idx[a * 2u + 1u] = i;
		}
	}

	uint32_t i0 = 0u, i1 = 1u;
	double best_dsq = -1.0;
	for (uint32_t a = 0u; a < 6u; ++a) {
		for (uint32_t b = a + 1u; b < 6u; ++b) {
			const double dsq = (pts[ext_idx[b]] - pts[ext_idx[a]]).length_sq();
			if (dsq > best_dsq) {
				best_dsq = dsq;
				i0 = ext_idx[a];
				i1 = ext_idx[b];
			}
		}
	}
	if (best_dsq <= dedup_eps_sq) return ErrorCode::DegenerateGeometry;

	const DVec3 e01 = pts[i1] - pts[i0];
	const double e01_len = e01.length();
	uint32_t i2 = kInvalidIndex;
	double best_line_dsq = plane_eps * plane_eps * e01_len * e01_len;
	for (uint32_t i = 0u; i < static_cast<uint32_t>(pts.size()); ++i) {
		if (i == i0 || i == i1) continue;
		const double dsq = DVec3::cross(pts[i] - pts[i0], e01).length_sq();
		if (dsq > best_line_dsq) {
			best_line_dsq = dsq;
			i2 = i;
		}
	}
	if (i2 == kInvalidIndex) return ErrorCode::DegenerateGeometry;

	const DVec3 base_n = DVec3::cross(pts[i1] - pts[i0], pts[i2] - pts[i0]).normalized();
	uint32_t i3 = kInvalidIndex;
	double best_plane_d = plane_eps;
	for (uint32_t i = 0u; i < static_cast<uint32_t>(pts.size()); ++i) {
		if (i == i0 || i == i1 || i == i2) continue;
		const double d = std::abs(DVec3::dot(pts[i] - pts[i0], base_n));
		if (d > best_plane_d) {
			best_plane_d = d;
			i3 = i;
		}
	}
	if (i3 == kInvalidIndex) return ErrorCode::DegenerateGeometry;
	if (DVec3::dot(pts[i3] - pts[i0], base_n) > 0.0) std::swap(i1, i2);

	const DVec3 interior_pt = (pts[i0] + pts[i1] + pts[i2] + pts[i3]) * 0.25;
	const uint32_t tv[4] = {i0, i1, i2, i3};
	static constexpr uint8_t kTetV[4][3] = {{0, 1, 2}, {0, 3, 1}, {1, 3, 2}, {2, 3, 0}};
	static constexpr uint32_t kTetNbr[4][3] = {{1, 2, 3}, {3, 2, 0}, {1, 3, 0}, {2, 1, 0}};
	static constexpr uint8_t kTetNbrE[4][3] = {{2, 2, 2}, {1, 0, 0}, {1, 0, 1}, {1, 0, 2}};

	std::vector<QhFace> faces(4u);
	for (uint32_t fi = 0u; fi < 4u; ++fi) {
		for (uint32_t e = 0u; e < 3u; ++e) {
			faces[fi].v[e] = tv[kTetV[fi][e]];
			faces[fi].nbr[e] = kTetNbr[fi][e];
			faces[fi].nbr_edge[e] = kTetNbrE[fi][e];
		}
		if (!compute_tri_plane(pts[faces[fi].v[0]], pts[faces[fi].v[1]], pts[faces[fi].v[2]],
		                       faces[fi].normal, faces[fi].d, min_area_sq) ||
		    faces[fi].dist(interior_pt) >= 0.0) {
			return ErrorCode::DegenerateGeometry;
		}
	}

	const std::vector<uint32_t> init_faces = {0u, 1u, 2u, 3u};
	for (uint32_t i = 0u; i < static_cast<uint32_t>(pts.size()); ++i) {
		if (i == i0 || i == i1 || i == i2 || i == i3) continue;
		if (const uint32_t bf = best_conflict_face(faces, init_faces, pts[i], plane_eps); bf != kInvalidIndex) {
			faces[bf].conflict.push_back(i);
		}
	}

	// QuickHull iterative expansion with horizon repair.
	std::vector<uint8_t> visible;
	std::vector<uint32_t> bfs, orphans, new_ids;
	std::vector<HorizonEdge> raw_h, ord_h;
	const std::size_t max_iters = pts.size() * 4u + 64u;

	for (std::size_t iter = 0u; iter < max_iters; ++iter) {
		uint32_t seed_f = kInvalidIndex, apex_i = kInvalidIndex;
		double max_d = plane_eps;
		for (uint32_t fi = 0u; fi < static_cast<uint32_t>(faces.size()); ++fi) {
			if (!faces[fi].alive) continue;
			for (uint32_t pi : faces[fi].conflict) {
				if (const double d = faces[fi].dist(pts[pi]); d > max_d) {
					max_d = d;
					seed_f = fi;
					apex_i = pi;
				}
			}
		}
		if (seed_f == kInvalidIndex) break;

		const DVec3 &apex = pts[apex_i];
		visible.assign(faces.size(), 0u);
		bfs.clear();
		visible[seed_f] = 1u;
		bfs.push_back(seed_f);
		for (std::size_t q = 0u; q < bfs.size(); ++q) {
			const QhFace &f = faces[bfs[q]];
			for (uint32_t e = 0u; e < 3u; ++e) {
				const uint32_t nf = f.nbr[e];
				if (nf != kInvalidIndex && faces[nf].alive && !visible[nf] && faces[nf].dist(apex) > 0.0) {
					visible[nf] = 1u;
					bfs.push_back(nf);
				}
			}
		}

		bool horizon_ok = false;
		for (uint32_t guard = static_cast<uint32_t>(faces.size()) + 1u; guard > 0u; --guard) {
			collect_horizon(faces, visible, raw_h);
			uint32_t bad_v = kInvalidIndex;
			if (!order_horizon_loop(raw_h, ord_h, bad_v)) {
				if (bad_v == kInvalidIndex) break;
				uint32_t exp_f = kInvalidIndex;
				double exp_d = -std::numeric_limits<double>::infinity();
				for (const HorizonEdge &he : raw_h) {
					if ((he.u == bad_v || he.v == bad_v) && he.opp_face != kInvalidIndex &&
					    faces[he.opp_face].alive && !visible[he.opp_face]) {
						if (const double d = faces[he.opp_face].dist(apex); d > exp_d) {
							exp_d = d;
							exp_f = he.opp_face;
						}
					}
				}
				if (exp_f == kInvalidIndex) break;
				visible[exp_f] = 1u;
				continue;
			}

			bool valid_cone = true, expanded = false;
			for (const HorizonEdge &he : ord_h) {
				DVec3 cn;
				double cd = 0.0;
				const bool ok_p = compute_tri_plane(pts[he.u], pts[he.v], apex, cn, cd, min_area_sq);
				if (!ok_p || (DVec3::dot(cn, interior_pt) + cd) >= -1.0e-12 * scale) {
					valid_cone = false;
					if (he.opp_face != kInvalidIndex && faces[he.opp_face].alive && !visible[he.opp_face]) {
						visible[he.opp_face] = 1u;
						expanded = true;
					}
					break;
				}
			}
			if (valid_cone) {
				horizon_ok = true;
				break;
			}
			if (!expanded) break;
		}

		if (!horizon_ok) {
			auto &cl = faces[seed_f].conflict;
			cl.erase(std::remove(cl.begin(), cl.end(), apex_i), cl.end());
			continue;
		}

		orphans.clear();
		for (uint32_t fi = 0u; fi < static_cast<uint32_t>(faces.size()); ++fi) {
			if (!visible[fi] || !faces[fi].alive) continue;
			for (uint32_t pi : faces[fi].conflict) {
				if (pi != apex_i) orphans.push_back(pi);
			}
			faces[fi].conflict.clear();
			faces[fi].alive = false;
		}

		const uint32_t hc = static_cast<uint32_t>(ord_h.size());
		new_ids.clear();
		new_ids.reserve(hc);
		for (uint32_t i = 0u; i < hc; ++i) {
			const HorizonEdge &he = ord_h[i];
			QhFace nf;
			nf.v[0] = he.u;
			nf.v[1] = he.v;
			nf.v[2] = apex_i;
			(void)compute_tri_plane(pts[he.u], pts[he.v], apex, nf.normal, nf.d, min_area_sq);
			new_ids.push_back(static_cast<uint32_t>(faces.size()));
			faces.push_back(std::move(nf));
		}
		for (uint32_t i = 0u; i < hc; ++i) {
			const HorizonEdge &he = ord_h[i];
			const uint32_t nfi = new_ids[i];
			QhFace &nf = faces[nfi];
			nf.nbr[0] = he.opp_face;
			nf.nbr_edge[0] = he.opp_edge;
			faces[he.opp_face].nbr[he.opp_edge] = nfi;
			faces[he.opp_face].nbr_edge[he.opp_edge] = 0u;
			nf.nbr[1] = new_ids[(i + 1u) % hc];
			nf.nbr_edge[1] = 2u;
			nf.nbr[2] = new_ids[(i + hc - 1u) % hc];
			nf.nbr_edge[2] = 1u;
		}
		for (uint32_t pi : orphans) {
			if (const uint32_t bf = best_conflict_face(faces, new_ids, pts[pi], plane_eps); bf != kInvalidIndex) {
				faces[bf].conflict.push_back(pi);
			}
		}
	}

	// Merge coplanar triangle groups into convex polygonal faces.
	constexpr double kCoplanarCos = 1.0 - 1.0e-6;
	std::vector<uint32_t> tri_group(faces.size(), kInvalidIndex);
	std::vector<std::vector<uint32_t>> groups;
	for (uint32_t fi = 0u; fi < static_cast<uint32_t>(faces.size()); ++fi) {
		if (!faces[fi].alive || tri_group[fi] != kInvalidIndex) continue;
		const uint32_t gid = static_cast<uint32_t>(groups.size());
		const DVec3 ref_n = faces[fi].normal;
		const double ref_d = faces[fi].d;
		std::vector<uint32_t> g = {fi};
		tri_group[fi] = gid;
		for (std::size_t q = 0u; q < g.size(); ++q) {
			const QhFace &cur = faces[g[q]];
			for (uint32_t e = 0u; e < 3u; ++e) {
				const uint32_t nf = cur.nbr[e];
				if (nf == kInvalidIndex || !faces[nf].alive || tri_group[nf] != kInvalidIndex) continue;
				const QhFace &cand = faces[nf];
				if (DVec3::dot(ref_n, cand.normal) <= kCoplanarCos) continue;
				bool coplanar = true;
				for (uint32_t k = 0u; k < 3u; ++k) {
					if (std::abs(DVec3::dot(ref_n, pts[cand.v[k]]) + ref_d) > plane_eps) coplanar = false;
				}
				if (coplanar) {
					tri_group[nf] = gid;
					g.push_back(nf);
				}
			}
		}
		groups.push_back(std::move(g));
	}
	if (groups.size() < 4u) return ErrorCode::DegenerateGeometry;

	struct RawPoly {
		std::vector<uint32_t> verts;
		DVec3 normal = DVec3::zero();
	};
	std::vector<RawPoly> polys;
	polys.reserve(groups.size());

	for (uint32_t gid = 0u; gid < static_cast<uint32_t>(groups.size()); ++gid) {
		struct BEdge { uint32_t u, v, ng; };
		std::vector<BEdge> be;
		for (uint32_t fi : groups[gid]) {
			const QhFace &f = faces[fi];
			for (uint32_t e = 0u; e < 3u; ++e) {
				const uint32_t nf = f.nbr[e];
				const uint32_t ng = (nf != kInvalidIndex && faces[nf].alive) ? tri_group[nf] : kInvalidIndex;
				if (ng != gid) be.push_back(BEdge{f.v[e], f.v[(e + 1u) % 3u], ng});
			}
		}
		if (be.size() < 3u) return ErrorCode::DegenerateGeometry;

		std::vector<uint8_t> used(be.size(), 0u);
		std::vector<uint32_t> lv, ln;
		lv.reserve(be.size());
		ln.reserve(be.size());
		used[0u] = 1u;
		lv.push_back(be[0u].u);
		ln.push_back(be[0u].ng);
		uint32_t cur = be[0u].v;
		while (lv.size() < be.size()) {
			uint32_t nxt = kInvalidIndex;
			for (uint32_t i = 0u; i < static_cast<uint32_t>(be.size()); ++i) {
				if (!used[i] && be[i].u == cur) {
					nxt = i;
					break;
				}
			}
			if (nxt == kInvalidIndex) return ErrorCode::DegenerateGeometry;
			used[nxt] = 1u;
			lv.push_back(be[nxt].u);
			ln.push_back(be[nxt].ng);
			cur = be[nxt].v;
		}

		// Drop collinear midpoint vertices bordering the same neighbor group on both sides.
		bool removed = true;
		while (removed && lv.size() > 3u) {
			removed = false;
			const uint32_t m = static_cast<uint32_t>(lv.size());
			for (uint32_t i = 0u; i < m; ++i) {
				const uint32_t pi = (i + m - 1u) % m, ni = (i + 1u) % m;
				if (ln[pi] != ln[i]) continue;
				const DVec3 ep = pts[lv[i]] - pts[lv[pi]];
				const DVec3 en = pts[lv[ni]] - pts[lv[i]];
				if (DVec3::cross(ep, en).length() <= plane_eps * std::max(ep.length(), en.length()) &&
				    DVec3::dot(ep, en) >= 0.0) {
					lv.erase(lv.begin() + static_cast<std::ptrdiff_t>(i));
					ln.erase(ln.begin() + static_cast<std::ptrdiff_t>(i));
					removed = true;
					break;
				}
			}
		}

		DVec3 n = newell_normal(pts, lv);
		const double n_len = n.length();
		if (n_len <= 1.0e-12 * scale * scale) return ErrorCode::DegenerateGeometry;
		n /= n_len;
		if (DVec3::dot(n, interior_pt - pts[lv[0u]]) > 0.0) {
			std::reverse(lv.begin(), lv.end());
			n = -n;
		}
		polys.push_back(RawPoly{std::move(lv), n});
	}

	// Compact vertices, restore world origin, and build face/adjacency arrays.
	std::vector<uint32_t> remap(pts.size(), kInvalidIndex);
	std::vector<DVec3> dverts;
	uint32_t total_idx = 0u;
	for (const RawPoly &p : polys) total_idx += static_cast<uint32_t>(p.verts.size());

	ConvexHull hull;
	hull.m_convex_radius = convex_radius;
	if (hull.m_faces.try_reserve(polys.size()) != ErrorCode::Ok ||
	    hull.m_face_vertices.try_reserve(total_idx) != ErrorCode::Ok ||
	    hull.m_face_neighbors.try_resize(total_idx, kInvalidIndex) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}

	std::vector<DirectedEdgeEntry> etable;
	etable.reserve(total_idx);
	for (uint32_t fi = 0u; fi < static_cast<uint32_t>(polys.size()); ++fi) {
		const RawPoly &pf = polys[fi];
		const uint32_t first = static_cast<uint32_t>(hull.m_face_vertices.size());
		const uint32_t vc = static_cast<uint32_t>(pf.verts.size());
		for (uint32_t k = 0u; k < vc; ++k) {
			const uint32_t old_vi = pf.verts[k];
			if (remap[old_vi] == kInvalidIndex) {
				remap[old_vi] = static_cast<uint32_t>(dverts.size());
				dverts.push_back(pts[old_vi] + origin);
			}
			if (!hull.m_face_vertices.push_back(remap[old_vi])) return ErrorCode::OutOfMemory;
		}
		const double d_world = -DVec3::dot(pf.normal, dverts[hull.m_face_vertices[first]]);
		if (!hull.m_faces.push_back(Face{pf.normal.to_vec3f(), static_cast<float>(d_world), first, vc})) {
			return ErrorCode::OutOfMemory;
		}
		for (uint32_t k = 0u; k < vc; ++k) {
			etable.push_back(DirectedEdgeEntry{
				hull.m_face_vertices[first + k],
				hull.m_face_vertices[first + ((k + 1u) % vc)],
				fi,
				first + k,
			});
		}
	}

	if (hull.m_vertices.try_reserve(dverts.size()) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	hull.m_bounds = LocalBounds::empty();
	for (const DVec3 &dv : dverts) {
		const math::SimdVec3 fv = dv.to_vec3f();
		if (!hull.m_vertices.push_back(fv)) return ErrorCode::OutOfMemory;
		hull.m_bounds.expand(fv);
	}
	if (convex_radius > 0.0f) {
		const math::SimdVec3 pad = math::SimdVec3::splat(convex_radius);
		hull.m_bounds.min -= pad;
		hull.m_bounds.max += pad;
	}

	auto edge_less = [](const DirectedEdgeEntry &a, const DirectedEdgeEntry &b) noexcept {
		return (a.u != b.u) ? (a.u < b.u) : (a.v < b.v);
	};
	std::sort(etable.begin(), etable.end(), edge_less);
	for (const DirectedEdgeEntry &e : etable) {
		const DirectedEdgeEntry key{e.v, e.u, 0u, 0u};
		const auto it = std::lower_bound(etable.begin(), etable.end(), key, edge_less);
		if (it != etable.end() && it->u == e.v && it->v == e.u) {
			hull.m_face_neighbors[e.slot] = it->face;
		}
	}

	// Exact signed-tetrahedron volume, centroid, and central inertia tensor in FP64.
	const DVec3 r0 = dverts[0u];
	double sum_vol6 = 0.0;
	DVec3 sum_com = DVec3::zero();
	for (const Face &f : hull.m_faces) {
		const DVec3 a = dverts[hull.m_face_vertices[f.first_index]] - r0;
		for (uint32_t k = 1u; k + 1u < f.vertex_count; ++k) {
			const DVec3 b = dverts[hull.m_face_vertices[f.first_index + k]] - r0;
			const DVec3 c = dverts[hull.m_face_vertices[f.first_index + k + 1u]] - r0;
			const double vol6 = DVec3::dot(a, DVec3::cross(b, c));
			sum_vol6 += vol6;
			sum_com += (a + b + c) * vol6;
		}
	}
	const double vol = sum_vol6 / 6.0;
	if (!(vol > 0.0) || !std::isfinite(vol)) return ErrorCode::DegenerateGeometry;
	const DVec3 com = r0 + sum_com / (4.0 * sum_vol6);

	double cxx = 0.0, cyy = 0.0, czz = 0.0, cxy = 0.0, cxz = 0.0, cyz = 0.0;
	for (const Face &f : hull.m_faces) {
		const DVec3 a = dverts[hull.m_face_vertices[f.first_index]] - com;
		for (uint32_t k = 1u; k + 1u < f.vertex_count; ++k) {
			const DVec3 b = dverts[hull.m_face_vertices[f.first_index + k]] - com;
			const DVec3 c = dverts[hull.m_face_vertices[f.first_index + k + 1u]] - com;
			const double w = DVec3::dot(a, DVec3::cross(b, c)) * (1.0 / 120.0);
			cxx += w * cov_diag(a.x(), b.x(), c.x());
			cyy += w * cov_diag(a.y(), b.y(), c.y());
			czz += w * cov_diag(a.z(), b.z(), c.z());
			cxy += w * cov_off(a.x(), a.y(), b.x(), b.y(), c.x(), c.y());
			cxz += w * cov_off(a.x(), a.z(), b.x(), b.z(), c.x(), c.z());
			cyz += w * cov_off(a.y(), a.z(), b.y(), b.z(), c.y(), c.z());
		}
	}

	const float ixx = static_cast<float>(cyy + czz);
	const float iyy = static_cast<float>(cxx + czz);
	const float izz = static_cast<float>(cxx + cyy);
	const float ixy = static_cast<float>(-cxy);
	const float ixz = static_cast<float>(-cxz);
	const float iyz = static_cast<float>(-cyz);
	hull.m_volume = static_cast<float>(vol);
	hull.m_centroid = com.to_vec3f();
	hull.m_unit_inertia = math::SimdMat44(
		math::SimdVec4(ixx, ixy, ixz, 0.0f),
		math::SimdVec4(ixy, iyy, iyz, 0.0f),
		math::SimdVec4(ixz, iyz, izz, 0.0f),
		math::SimdVec4(0.0f, 0.0f, 0.0f, 1.0f));
	return hull;
}

math::SimdVec3 ConvexHull::support_point(math::SimdVec3 dir) const noexcept {
	if (m_vertices.empty()) return math::SimdVec3::zero();
	uint32_t best_i = 0u;
	float best_d = math::SimdVec3::dot(m_vertices[0u], dir);
	for (uint32_t i = 1u; i < static_cast<uint32_t>(m_vertices.size()); ++i) {
		if (const float d = math::SimdVec3::dot(m_vertices[i], dir); d > best_d) {
			best_d = d;
			best_i = i;
		}
	}
	math::SimdVec3 p = m_vertices[best_i];
	if (m_convex_radius > 0.0f) p += dir.normalized_or(math::SimdVec3::zero()) * m_convex_radius;
	return p;
}

uint32_t ConvexHull::supporting_face(math::SimdVec3 dir, math::SimdVec3 *out_verts, uint32_t max_verts) const noexcept {
	if (m_faces.empty() || out_verts == nullptr || max_verts == 0u) return 0u;
	uint32_t best_f = 0u;
	float best_d = math::SimdVec3::dot(m_faces[0u].normal, dir);
	for (uint32_t i = 1u; i < static_cast<uint32_t>(m_faces.size()); ++i) {
		if (const float d = math::SimdVec3::dot(m_faces[i].normal, dir); d > best_d) {
			best_d = d;
			best_f = i;
		}
	}
	const Face &f = m_faces[best_f];
	const uint32_t count = std::min(f.vertex_count, max_verts);
	for (uint32_t k = 0u; k < count; ++k) out_verts[k] = m_vertices[m_face_vertices[f.first_index + k]];
	return count;
}

RayHit ConvexHull::ray_cast(const Ray3f &ray) const noexcept {
	RayHit result;
	if (!valid() || ray.max_t < 0.0f) return result;
	float t_enter = 0.0f, t_exit = ray.max_t;
	math::SimdVec3 enter_normal = math::SimdVec3::zero();
	bool hit_enter = false;
	for (const Face &f : m_faces) {
		const float num = math::SimdVec3::dot(f.normal, ray.origin) + f.d;
		const float den = math::SimdVec3::dot(f.normal, ray.direction);
		if (std::abs(den) <= 1.0e-12f) {
			if (num > 0.0f) return result;
			continue;
		}
		const float t = -num / den;
		if (den < 0.0f) {
			if (t > t_enter) {
				t_enter = t;
				enter_normal = f.normal;
				hit_enter = true;
			}
		} else if (t < t_exit) {
			t_exit = t;
		}
		if (t_enter > t_exit) return result;
	}
	if (t_enter <= t_exit && t_enter >= 0.0f && t_enter <= ray.max_t) {
		result.hit = true;
		result.t = t_enter;
		result.normal = hit_enter ? enter_normal : (-ray.direction.normalized_or(math::SimdVec3::unit_y()));
		result.sub_shape = SubShapeId{0u};
	}
	return result;
}

bool ConvexHull::contains_point(math::SimdVec3 p, float tolerance) const noexcept {
	if (!valid()) return false;
	const float limit = m_convex_radius + tolerance;
	for (const Face &f : m_faces) if ((math::SimdVec3::dot(f.normal, p) + f.d) > limit) return false;
	return true;
}

ClosestPointResult ConvexHull::closest_point(math::SimdVec3 p) const noexcept {
	ClosestPointResult res;
	if (!valid()) return res;
	float max_d = -std::numeric_limits<float>::infinity();
	uint32_t best_f = 0u;
	for (uint32_t fi = 0u; fi < static_cast<uint32_t>(m_faces.size()); ++fi) {
		if (const float d = math::SimdVec3::dot(m_faces[fi].normal, p) + m_faces[fi].d; d > max_d) { max_d = d; best_f = fi; }
	}
	res.sub_shape = SubShapeId{0u};
	if (max_d <= 0.0f) {
		const math::SimdVec3 n = m_faces[best_f].normal;
		res.normal = n; res.point = p + n * (m_convex_radius - max_d); res.signed_distance = max_d - m_convex_radius;
		return res;
	}
	float best_dsq = std::numeric_limits<float>::infinity();
	math::SimdVec3 best_pt = m_vertices[m_face_vertices[m_faces[best_f].first_index]];
	for (const Face &f : m_faces) {
		if ((math::SimdVec3::dot(f.normal, p) + f.d) < -1.0e-5f) continue;
		const math::SimdVec3 v0 = m_vertices[m_face_vertices[f.first_index]];
		for (uint32_t k = 1u; k + 1u < f.vertex_count; ++k) {
			const math::SimdVec3 q = closest_pt_tri(p, v0, m_vertices[m_face_vertices[f.first_index + k]], m_vertices[m_face_vertices[f.first_index + k + 1u]]);
			if (const float dsq = (p - q).length_sq(); dsq < best_dsq) { best_dsq = dsq; best_pt = q; }
		}
	}
	const float dist = std::sqrt(best_dsq);
	const math::SimdVec3 n = (dist > 1.0e-12f) ? ((p - best_pt) / dist) : m_faces[best_f].normal;
	res.normal = n; res.point = best_pt + n * m_convex_radius; res.signed_distance = dist - m_convex_radius;
	return res;
}

float ConvexHull::signed_distance(math::SimdVec3 p) const noexcept { return closest_point(p).signed_distance; }

MassProperties ConvexHull::mass_properties(float density) const noexcept {
	MassProperties mp; mp.volume = m_volume; mp.mass = m_volume * density; mp.center_of_mass = m_centroid;
	mp.inertia = math::SimdMat44((m_unit_inertia.c[0] * density).with_lane<3>(0.0f), (m_unit_inertia.c[1] * density).with_lane<3>(0.0f),
		(m_unit_inertia.c[2] * density).with_lane<3>(0.0f), math::SimdVec4(0.0f, 0.0f, 0.0f, 1.0f));
	return mp;
}

SurfacePressureResult ConvexHull::compute_surface_pressure(float pressure, math::SimdVec3 pivot) const noexcept {
	SurfacePressureResult res;
	if (!valid()) return res;
	const DVec3 dpivot = DVec3::from_vec3f(pivot);
	const double p = static_cast<double>(pressure);
	DVec3 net_force = DVec3::zero(), net_torque = DVec3::zero();
	for (const Face &f : m_faces) {
		const DVec3 v0 = DVec3::from_vec3f(m_vertices[m_face_vertices[f.first_index]]);
		for (uint32_t k = 1u; k + 1u < f.vertex_count; ++k) {
			const DVec3 v1 = DVec3::from_vec3f(m_vertices[m_face_vertices[f.first_index + k]]);
			const DVec3 v2 = DVec3::from_vec3f(m_vertices[m_face_vertices[f.first_index + k + 1u]]);
			const DVec3 df = DVec3::cross(v1 - v0, v2 - v0) * (-0.5 * p);
			net_force += df;
			net_torque += DVec3::cross((v0 + v1 + v2) * (1.0 / 3.0) - dpivot, df);
		}
	}
	res.net_force = net_force.to_vec3f();
	res.net_torque = net_torque.to_vec3f();
	return res;
}

} // namespace boil::geom

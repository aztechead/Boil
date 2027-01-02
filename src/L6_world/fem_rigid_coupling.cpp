// Boil Physics Engine — Layer 6 Exact Two-Way Convex Rigid <-> Tetrahedral FEM Coupling
// SPDX-License-Identifier: MIT

#include "L6_world/fem_rigid_coupling.hpp"
#include "L3_matter/relativity.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>

namespace boil::world {

struct FemSurfaceCacheStore {
	struct Slot {
		FemSolidHandle handle = FemSolidHandle::invalid();
		uint64_t last_use = 0u, im_hash = 0u;
		FemSurfaceCache cache{};
	};
	std::vector<Slot> slots;
	uint64_t clock = 0u;
};

namespace {

using geom::ClosestPointResult;
using geom::LocalBounds;
using geom::ShapeKind;
using geom::ShapeRecord;
using geom::ShapeStore;
using math::DQuat;
using math::SimdDVec3;
using math::SimdVec3;
using soft::FemBounds;
using soft::FemSolidConfig;
using soft::FemSolidSim;
using soft::FemTet;

constexpr double kPi = 3.14159265358979323846;
constexpr uint32_t kMaxShapeDepth = 16u, kMaxCacheEntries = 64u;
constexpr float kBroadPad = 0.01f;

[[nodiscard]] uint64_t hash_inv_masses(std::span<const float> im) noexcept {
	uint64_t h = 0xCBF2'9CE4'8422'2325ull;
	for (float v : im) { uint32_t b = 0u; std::memcpy(&b, &v, 4u); h = (h ^ b) * 0x0000'0100'0000'01B3ull; }
	return h;
}
[[nodiscard]] bool is_solid_rigid_kind(ShapeKind k) noexcept {
	return (k >= ShapeKind::Sphere && k <= ShapeKind::TaperedCylinder) || k == ShapeKind::ConvexHull ||
		k == ShapeKind::Compound || k == ShapeKind::Scaled || k == ShapeKind::Transformed || k == ShapeKind::OffsetCom;
}
[[nodiscard]] bool aabb_ov(const LocalBounds &a, const FemBounds &b, float pad) noexcept {
	return a.is_valid() && b.valid && a.max.x() + pad >= b.min_pt.x() && a.min.x() - pad <= b.max_pt.x() &&
		a.max.y() + pad >= b.min_pt.y() && a.min.y() - pad <= b.max_pt.y() &&
		a.max.z() + pad >= b.min_pt.z() && a.min.z() - pad <= b.max_pt.z();
}
[[nodiscard]] bool pt_in_fb(SimdDVec3 p, const FemBounds &fb, double pad) noexcept {
	return p.x() >= fb.min_pt.x() - pad && p.x() <= fb.max_pt.x() + pad &&
		p.y() >= fb.min_pt.y() - pad && p.y() <= fb.max_pt.y() + pad &&
		p.z() >= fb.min_pt.z() - pad && p.z() <= fb.max_pt.z() + pad;
}
[[nodiscard]] SimdDVec3 mul_v(SimdDVec3 a, SimdDVec3 b) noexcept { return {a.x() * b.x(), a.y() * b.y(), a.z() * b.z()}; }
void make_basis(SimdDVec3 n, SimdDVec3 &t1, SimdDVec3 &t2) noexcept {
	const SimdDVec3 ref = (std::abs(n.x()) < 0.70710678) ? SimdDVec3::unit_x() : SimdDVec3::unit_z();
	t1 = SimdDVec3::cross(ref, n).normalized_or(SimdDVec3::unit_x());
	t2 = SimdDVec3::cross(n, t1).normalized_or(SimdDVec3::unit_z());
}
void push_contact(std::vector<FemRigidContact> &out, uint32_t bi, uint8_t pass, uint32_t fkey,
	uint32_t v0, uint32_t v1, uint32_t v2, double b0, double b1, double b2,
	SimdDVec3 qf, SimdDVec3 n, double pen, double moll = 1.0) noexcept {
	FemRigidContact c{};
	c.body_idx = bi; c.pass = pass; c.feat_key = fkey;
	c.fem_v[0] = v0; c.fem_v[1] = v1; c.fem_v[2] = v2;
	c.b[0] = b0; c.b[1] = b1; c.b[2] = b2;
	c.q_f = qf; c.n = n; c.pen = pen; c.mollifier = moll;
	make_basis(c.n, c.t1, c.t2);
	out.push_back(c);
}

[[nodiscard]] SimdDVec3 closest_tri_feat(SimdDVec3 p, SimdDVec3 a, SimdDVec3 b, SimdDVec3 c, double &u, double &v, double &w, int &feat) noexcept {
	const SimdDVec3 ab = b - a, ac = c - a, ap = p - a;
	const double d1 = SimdDVec3::dot(ab, ap), d2 = SimdDVec3::dot(ac, ap);
	if (d1 <= 0.0 && d2 <= 0.0) { u = 1.0; v = w = 0.0; feat = 0; return a; }
	const SimdDVec3 bp = p - b; const double d3 = SimdDVec3::dot(ab, bp), d4 = SimdDVec3::dot(ac, bp);
	if (d3 >= 0.0 && d4 <= d3) { u = w = 0.0; v = 1.0; feat = 1; return b; }
	const double vc = d1 * d4 - d3 * d2;
	if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { const double t = (d1 - d3 > 1e-30) ? d1 / (d1 - d3) : 0.0; u = 1.0 - t; v = t; w = 0.0; feat = 3; return a + ab * t; }
	const SimdDVec3 cp = p - c; const double d5 = SimdDVec3::dot(ab, cp), d6 = SimdDVec3::dot(ac, cp);
	if (d6 >= 0.0 && d5 <= d6) { u = v = 0.0; w = 1.0; feat = 2; return c; }
	const double vb = d5 * d2 - d1 * d6;
	if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { const double t = (d2 - d6 > 1e-30) ? d2 / (d2 - d6) : 0.0; u = 1.0 - t; v = 0.0; w = t; feat = 5; return a + ac * t; }
	const double va = d3 * d6 - d5 * d4;
	if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0) { const double den = (d4 - d3) + (d5 - d6), t = (den > 1e-30) ? (d4 - d3) / den : 0.0; u = 0.0; v = 1.0 - t; w = t; feat = 4; return b + (c - b) * t; }
	const double sum = va + vb + vc;
	if (sum <= 1e-30) { u = 1.0; v = w = 0.0; feat = 0; return a; }
	v = vb / sum; w = vc / sum; u = 1.0 - v - w; feat = 6; return a + ab * v + ac * w;
}

void seg_seg_d(SimdDVec3 a0, SimdDVec3 a1, SimdDVec3 b0, SimdDVec3 b1, double &s, double &t, SimdDVec3 &ca, SimdDVec3 &cb) noexcept {
	const SimdDVec3 d1 = a1 - a0, d2 = b1 - b0, r = a0 - b0;
	const double a = SimdDVec3::dot(d1, d1), e = SimdDVec3::dot(d2, d2), f = SimdDVec3::dot(d2, r);
	s = t = 0.0;
	if (a <= 1e-24 && e > 1e-24) t = std::clamp(f / e, 0.0, 1.0);
	else if (a > 1e-24) {
		const double c = SimdDVec3::dot(d1, r);
		if (e <= 1e-24) s = std::clamp(-c / a, 0.0, 1.0);
		else {
			const double b = SimdDVec3::dot(d1, d2), den = a * e - b * b;
			s = (den > 1e-24) ? std::clamp((b * f - c * e) / den, 0.0, 1.0) : 0.0; t = (b * s + f) / e;
			if (t < 0.0) { t = 0.0; s = std::clamp(-c / a, 0.0, 1.0); }
			else if (t > 1.0) { t = 1.0; s = std::clamp((b - c) / a, 0.0, 1.0); }
		}
	}
	ca = a0 + d1 * s; cb = b0 + d2 * t;
}

[[nodiscard]] bool is_minkowski_face(SimdDVec3 A, SimdDVec3 B, SimdDVec3 C, SimdDVec3 D) noexcept {
	const SimdDVec3 BxA = SimdDVec3::cross(B, A), DxC = SimdDVec3::cross(D, C);
	if (BxA.length_sq() < 1e-12 || DxC.length_sq() < 1e-12) return false;
	const double cba = SimdDVec3::dot(C, BxA), dba = SimdDVec3::dot(D, BxA);
	const double adc = SimdDVec3::dot(A, DxC), bdc = SimdDVec3::dot(B, DxC);
	return (cba * dba < 0.0) && (adc * bdc < 0.0) && (cba * bdc > 0.0);
}

[[nodiscard]] bool point_in_tet_d(const FemTet &t, std::span<const float> px, std::span<const float> py, std::span<const float> pz, SimdDVec3 p, double tol) noexcept {
	const SimdDVec3 x0(px[t.v0], py[t.v0], pz[t.v0]), c0(px[t.v1] - x0.x(), py[t.v1] - x0.y(), pz[t.v1] - x0.z());
	const SimdDVec3 c1(px[t.v2] - x0.x(), py[t.v2] - x0.y(), pz[t.v2] - x0.z()), c2(px[t.v3] - x0.x(), py[t.v3] - x0.y(), pz[t.v3] - x0.z());
	const SimdDVec3 cof0 = SimdDVec3::cross(c1, c2); const double det = SimdDVec3::dot(c0, cof0);
	if (det <= 1e-18) return false;
	const SimdDVec3 d = p - x0; const double inv = 1.0 / det;
	const double b1 = SimdDVec3::dot(d, cof0) * inv, b2 = SimdDVec3::dot(d, SimdDVec3::cross(c2, c0)) * inv, b3 = SimdDVec3::dot(d, SimdDVec3::cross(c0, c1)) * inv;
	return (1.0 - b1 - b2 - b3 >= -tol && b1 >= -tol && b2 >= -tol && b3 >= -tol);
}

struct Xf {
	SimdDVec3 pos = SimdDVec3::zero(); DQuat rot = DQuat::identity();
	SimdDVec3 sc = {1, 1, 1}, isc = {1, 1, 1}; bool has_s = false, has_r = false;
};
struct XfStack {
	Xf f[kMaxShapeDepth + 2u]{}; uint32_t n = 0u;
	[[nodiscard]] SimdDVec3 pt_w(SimdDVec3 p) const noexcept {
		for (uint32_t i = n; i > 0u; --i) { const Xf &x = f[i - 1u]; if (x.has_s) p = mul_v(p, x.sc); if (x.has_r) p = x.rot.rotate(p); p += x.pos; }
		return p;
	}
	[[nodiscard]] SimdDVec3 dir_w(SimdDVec3 v) const noexcept {
		for (uint32_t i = n; i > 0u; --i) { const Xf &x = f[i - 1u]; if (x.has_s) v = mul_v(v, x.isc); if (x.has_r) v = x.rot.rotate(v); }
		return v.normalized_or(SimdDVec3::unit_y());
	}
	[[nodiscard]] SimdDVec3 pt_l(SimdDVec3 p) const noexcept {
		for (uint32_t i = 0u; i < n; ++i) { const Xf &x = f[i]; p -= x.pos; if (x.has_r) p = x.rot.inv_rotate(p); if (x.has_s) p = mul_v(p, x.isc); }
		return p;
	}
	[[nodiscard]] double min_sc() const noexcept {
		double s = 1.0; for (uint32_t i = 0u; i < n; ++i) if (f[i].has_s) s *= std::min({std::abs(f[i].sc.x()), std::abs(f[i].sc.y()), std::abs(f[i].sc.z())}); return s;
	}
	[[nodiscard]] bool unif_sc() const noexcept {
		for (uint32_t i = 0u; i < n; ++i) if (f[i].has_s) {
			const double ax = std::abs(f[i].sc.x());
			if (std::abs(std::abs(f[i].sc.y()) - ax) > 1e-5 * ax || std::abs(std::abs(f[i].sc.z()) - ax) > 1e-5 * ax) return false;
		}
		return true;
	}
};

[[nodiscard]] bool make_sf(SimdVec3 s, Xf &out) noexcept {
	const double x = s.x(), y = s.y(), z = s.z();
	if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || std::abs(x) <= 1e-6 || std::abs(y) <= 1e-6 || std::abs(z) <= 1e-6) return false;
	out = Xf{SimdDVec3::zero(), DQuat::identity(), {x, y, z}, {1.0 / x, 1.0 / y, 1.0 / z}, (x != 1.0 || y != 1.0 || z != 1.0), false};
	return true;
}

template <typename Fn>
void walk_shape_leaves(const ShapeStore &shapes, ShapeHandle h, XfStack &xf, uint32_t depth, Fn &&on_leaf) noexcept {
	if (depth > kMaxShapeDepth || xf.n >= kMaxShapeDepth + 2u) return;
	const ShapeRecord *rec = shapes.find(h); if (!rec) return;
	if (rec->kind == ShapeKind::OffsetCom) {
		xf.f[xf.n++] = Xf{-SimdDVec3::from_vec3f(rec->decorator.com_offset)};
		walk_shape_leaves(shapes, rec->decorator.child, xf, depth + 1u, on_leaf); --xf.n;
	} else if (rec->kind == ShapeKind::Transformed) {
		xf.f[xf.n++] = Xf{SimdDVec3::from_vec3f(rec->decorator.translation), DQuat::from_quat_f32(rec->decorator.rotation).normalized_or_identity(), {1,1,1}, {1,1,1}, false, true};
		walk_shape_leaves(shapes, rec->decorator.child, xf, depth + 1u, on_leaf); --xf.n;
	} else if (rec->kind == ShapeKind::Scaled) {
		Xf sf{}; if (!make_sf(rec->decorator.scale, sf)) return;
		xf.f[xf.n++] = sf; walk_shape_leaves(shapes, rec->decorator.child, xf, depth + 1u, on_leaf); --xf.n;
	} else if (rec->kind == ShapeKind::Compound) {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index); if (!comp) return;
		for (uint32_t ci = 0u; ci < comp->child_count(); ++ci) {
			if (!comp->is_child_enabled(ci)) continue;
			const geom::CompoundChild &ch = comp->child(ci); Xf sf{}; if (!make_sf(ch.scale, sf)) continue;
			sf.pos = SimdDVec3::from_vec3f(ch.pos); sf.rot = DQuat::from_quat_f32(ch.rot).normalized_or_identity(); sf.has_r = true;
			xf.f[xf.n++] = sf; walk_shape_leaves(shapes, ch.shape, xf, depth + 1u, on_leaf); --xf.n;
		}
	} else { on_leaf(*rec, xf); }
}

[[nodiscard]] bool eval_root_sdf(const ShapeStore &shapes, const FemRigidBodyState &body, SimdDVec3 pf, SimdDVec3 &out_q, SimdDVec3 &out_n, double &out_sd) noexcept {
	XfStack xf{}; xf.f[0] = Xf{body.pos, body.rot, {1,1,1}, {1,1,1}, false, true}; xf.n = 1u;
	bool found = false; double best = std::numeric_limits<double>::infinity();
	walk_shape_leaves(shapes, body.shape, xf, 0u, [&](const ShapeRecord &rec, const XfStack &lx) noexcept {
		ClosestPointResult cp{};
		if (rec.kind >= ShapeKind::Sphere && rec.kind <= ShapeKind::TaperedCylinder) cp = geom::closest_point(rec.primitive, lx.pt_l(pf).to_vec3f());
		else if (rec.kind == ShapeKind::ConvexHull) { const auto *h = shapes.hull(rec.payload_index); if (!h || !h->valid()) return; cp = h->closest_point(lx.pt_l(pf).to_vec3f()); }
		else return;
		const SimdDVec3 qw = lx.pt_w(SimdDVec3::from_vec3f(cp.point));
		const double d = (pf - qw).length(), sd = (cp.signed_distance < 0.0f) ? -d : d;
		if (!found || sd < best) { found = true; best = sd; out_q = qw; out_n = lx.dir_w(SimdDVec3::from_vec3f(cp.normal)); out_sd = sd; }
	});
	return found;
}

void push_feat(const FemSolidSim &fem, FemSurfaceCache &cache, const FemBounds &fb, uint32_t bi, uint32_t fk, SimdDVec3 pr, double r, std::vector<FemRigidContact> &out, uint32_t &p2) noexcept {
	if (!pt_in_fb(pr, fb, r + 0.01)) return;
	uint32_t tri = 0u; SimdDVec3 qf{}, pn{}; double b[3] = {}, dist = 0.0;
	if (!cache.query_closest_surface(fem, pr, static_cast<float>(std::max(0.25, r + 0.05)), tri, qf, b, pn, dist)) return;
	const double side = SimdDVec3::dot(pr - qf, pn); SimdDVec3 n = pn; double pen = 0.0;
	if (r > 0.0 && side >= -1e-5) { if (dist >= r) return; n = (dist > 1e-6) ? ((pr - qf) / dist) : pn; pen = r - dist; }
	else if (side < -1e-7 && cache.is_point_inside_tet_mesh(fem, pr, tri, 1e-4)) {
		if (dist > 1e-6) { const SimdDVec3 d = (qf - pr) / dist; n = (SimdDVec3::dot(d, pn) > 0.1) ? d : pn; }
		pen = r + dist;
	} else return;
	if (pen <= 0.0) return;
	const FemSurfTriInfo &tr = cache.tris[tri];
	push_contact(out, bi, 2u, fk, tr.v0, tr.v1, tr.v2, b[0], b[1], b[2], qf, n, pen); ++p2;
}

void push_ee(const FemSolidSim &fem, const FemSurfaceCache &cache, const ShapeStore &shapes, const FemRigidBodyState &body, uint32_t bi, uint32_t ek,
	SimdDVec3 ra, SimdDVec3 rb_pt, SimdDVec3 nR0, SimdDVec3 nR1, const FemBounds &fb, const FemRigidCouplingConfig &cfg, std::vector<FemRigidContact> &out, uint32_t &p3) noexcept {
	if (cache.sharp_edges.empty()) return;
	const SimdDVec3 dR = rb_pt - ra; const double lenR2 = dR.length_sq(); if (lenR2 < 1e-12) return;
	const LocalBounds eb{SimdVec3::min(ra.to_vec3f(), rb_pt.to_vec3f()) - SimdVec3::splat(kBroadPad), SimdVec3::max(ra.to_vec3f(), rb_pt.to_vec3f()) + SimdVec3::splat(kBroadPad)};
	if (!aabb_ov(eb, fb, 0.0f)) return;
	const auto px = fem.pos_x(), py = fem.pos_y(), pz = fem.pos_z();
	const SimdDVec3 nRa = (nR0 + nR1).normalized_or(nR0);
	std::vector<uint32_t> cands;
	if (cache.sharp_edges.size() <= 32u) cands = cache.sharp_edges;
	else {
		cache.bvh.query_aabb(eb, [&](uint32_t ti) noexcept { for (uint32_t ei : cache.tri_edges[ti]) if (ei < cache.edges.size() && cache.edges[ei].is_convex_sharp) cands.push_back(ei); });
		std::sort(cands.begin(), cands.end()); cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
	}
	for (uint32_t fei : cands) {
		const FemSurfEdgeInfo &fe = cache.edges[fei];
		if (!is_minkowski_face(nR0, nR1, -cache.tris[fe.tri0].n_face, -cache.tris[fe.tri1].n_face)) continue;
		const SimdDVec3 fa(px[fe.u], py[fe.u], pz[fe.u]), fb_pt(px[fe.v], py[fe.v], pz[fe.v]), dF = fb_pt - fa;
		const double lenF2 = dF.length_sq(); if (lenF2 < 1e-12) continue;
		const SimdDVec3 cr = SimdDVec3::cross(dR, dF); const double sin2 = cr.length_sq() / (lenR2 * lenF2);
		if (sin2 < 1e-6) continue;
		double moll = 1.0; if (sin2 < cfg.ipc_mollifier_eps_x) { const double r = sin2 / cfg.ipc_mollifier_eps_x; moll = r * (2.0 - r); if (moll < 0.05) continue; }
		double s = 0.0, t = 0.0; SimdDVec3 ca{}, cb{}; seg_seg_d(ra, rb_pt, fa, fb_pt, s, t, ca, cb);
		if (s <= 1e-3 || s >= 0.999 || t <= 1e-3 || t >= 0.999) continue;
		SimdDVec3 n_ee = cr / cr.length(); if (SimdDVec3::dot(n_ee, fe.n_edge) < 0.0) n_ee = -n_ee;
		if (SimdDVec3::dot(n_ee, nRa) > -1e-4) continue;
		const double sep = SimdDVec3::dot(ca - cb, n_ee); if (sep >= 0.0 || sep < -0.15) continue;
		SimdDVec3 rq{}, rn{}; double rsd = 0.0;
		if (!eval_root_sdf(shapes, body, cb, rq, rn, rsd) || rsd > 1e-4 || !cache.is_point_inside_tet_mesh(fem, ca, fe.tri0, 1e-4)) continue;
		push_contact(out, bi, 3u, (ek << 16u) | (fei & 0xFFFFu), fe.u, fe.v, 0u, 1.0 - t, t, 0.0, cb, n_ee, -sep, moll); ++p3;
	}
}

void emit_leaf_pass2_3(const FemSolidSim &fem, FemSurfaceCache &cache, const ShapeStore &shapes, const FemRigidBodyState &body,
	uint32_t bi, const ShapeRecord &rec, const XfStack &xf, const FemBounds &fb, const FemRigidCouplingConfig &cfg,
	uint32_t &io_fb, uint32_t &io_eb, std::vector<FemRigidContact> &out, uint32_t &p2, uint32_t &p3) noexcept {
	const bool unif = xf.unif_sc(); const double sc = xf.min_sc();
	const auto px = fem.pos_x(), py = fem.pos_y(), pz = fem.pos_z();
	if (rec.kind == ShapeKind::Sphere) {
		push_feat(fem, cache, fb, bi, io_fb++, xf.pt_w(SimdDVec3::zero()), unif ? rec.primitive.data.sphere.radius * sc : 0.0, out, p2);
	} else if (rec.kind == ShapeKind::Box) {
		const auto &b = rec.primitive.data.box;
		const float cr = std::clamp(b.convex_radius, 0.0f, std::max(0.0f, std::min({b.half_extents.x(), b.half_extents.y(), b.half_extents.z()})));
		const SimdVec3 core = SimdVec3::max(b.half_extents - SimdVec3::splat(cr), SimdVec3::zero()); const double rw = unif ? cr * sc : 0.0;
		SimdDVec3 cw[8];
		for (int i = 0; i < 8; ++i) {
			cw[i] = xf.pt_w({(i & 1) ? core.x() : -core.x(), (i & 2) ? core.y() : -core.y(), (i & 4) ? core.z() : -core.z()});
			push_feat(fem, cache, fb, bi, io_fb++, cw[i], rw, out, p2);
		}
		if (cfg.enable_pass3_ee && !cache.sharp_edges.empty() && cr <= 1e-5f) {
			static constexpr struct { uint8_t a, b; float n0[3], n1[3]; } kE[12] = {
				{0,1,{0,-1,0},{0,0,-1}},{2,3,{0,1,0},{0,0,-1}},{4,5,{0,-1,0},{0,0,1}},{6,7,{0,1,0},{0,0,1}},
				{0,2,{-1,0,0},{0,0,-1}},{1,3,{1,0,0},{0,0,-1}},{4,6,{-1,0,0},{0,0,1}},{5,7,{1,0,0},{0,0,1}},
				{0,4,{-1,0,0},{0,-1,0}},{1,5,{1,0,0},{0,-1,0}},{2,6,{-1,0,0},{0,1,0}},{3,7,{1,0,0},{0,1,0}}};
			for (const auto &e : kE) push_ee(fem, cache, shapes, body, bi, io_eb++, cw[e.a], cw[e.b], xf.dir_w({e.n0[0], e.n0[1], e.n0[2]}), xf.dir_w({e.n1[0], e.n1[1], e.n1[2]}), fb, cfg, out, p3);
		}
	} else if (rec.kind == ShapeKind::Capsule) {
		const auto &cp = rec.primitive.data.capsule; const double rw = unif ? cp.radius * sc : 0.0;
		const SimdDVec3 a = xf.pt_w({0.0, -cp.half_height, 0.0}), b = xf.pt_w({0.0, +cp.half_height, 0.0});
		const uint32_t base = io_fb; io_fb += 32u;
		push_feat(fem, cache, fb, bi, base, a, rw, out, p2); push_feat(fem, cache, fb, bi, base + 1u, b, rw, out, p2);
		if (cp.half_height <= 1e-6f || rw <= 0.0) return;
		const SimdVec3 pv = SimdVec3::splat(static_cast<float>(rw + kBroadPad));
		cache.bvh.query_aabb({SimdVec3::min(a.to_vec3f(), b.to_vec3f()) - pv, SimdVec3::max(a.to_vec3f(), b.to_vec3f()) + pv}, [&](uint32_t ti) noexcept {
			const FemSurfTriInfo &tr = cache.tris[ti];
			const SimdDVec3 v[3] = {{px[tr.v0], py[tr.v0], pz[tr.v0]}, {px[tr.v1], py[tr.v1], pz[tr.v1]}, {px[tr.v2], py[tr.v2], pz[tr.v2]}};
			double bd2 = rw * rw, bb[3] = {}; bool ok = false; SimdDVec3 bsp = a, bq = v[0];
			for (int ei = 0; ei < 3; ++ei) {
				double s = 0.0, t = 0.0; SimdDVec3 ca{}, cb{}; seg_seg_d(a, b, v[ei], v[(ei + 1) % 3], s, t, ca, cb);
				const double d2 = (ca - cb).length_sq();
				if (d2 < bd2) { bd2 = d2; ok = true; bsp = ca; bq = cb; bb[0] = bb[1] = bb[2] = 0.0; bb[ei] = 1.0 - t; bb[(ei + 1) % 3] = t; }
			}
			if (!ok) return;
			const double d = std::sqrt(bd2); const SimdDVec3 diff = bsp - bq;
			if (SimdDVec3::dot(diff, tr.n_face) >= -1e-5) { push_contact(out, bi, 2u, base + 2u + (ti & 0xFFFFu), tr.v0, tr.v1, tr.v2, bb[0], bb[1], bb[2], bq, (d > 1e-6) ? (diff / d) : tr.n_face, rw - d); ++p2; }
			else if (cache.is_point_inside_tet_mesh(fem, bsp, ti, 1e-4)) { push_contact(out, bi, 2u, base + 2u + (ti & 0xFFFFu), tr.v0, tr.v1, tr.v2, bb[0], bb[1], bb[2], bq, tr.n_face, rw + d); ++p2; }
		});
	} else if (rec.kind == ShapeKind::TaperedCapsule) {
		const auto &tc = rec.primitive.data.tapered_capsule;
		push_feat(fem, cache, fb, bi, io_fb++, xf.pt_w({0.0, +tc.half_height, 0.0}), unif ? tc.top_radius * sc : 0.0, out, p2);
		push_feat(fem, cache, fb, bi, io_fb++, xf.pt_w({0.0, -tc.half_height, 0.0}), unif ? tc.bottom_radius * sc : 0.0, out, p2);
	} else if (rec.kind == ShapeKind::Cylinder || rec.kind == ShapeKind::TaperedCylinder) {
		const bool tap = (rec.kind == ShapeKind::TaperedCylinder);
		const float hh = tap ? rec.primitive.data.tapered_cylinder.half_height : rec.primitive.data.cylinder.half_height;
		const float cr = tap ? rec.primitive.data.tapered_cylinder.convex_radius : rec.primitive.data.cylinder.convex_radius;
		const float rt = tap ? rec.primitive.data.tapered_cylinder.top_radius : rec.primitive.data.cylinder.radius;
		const float rb = tap ? rec.primitive.data.tapered_cylinder.bottom_radius : rec.primitive.data.cylinder.radius;
		const float re = std::clamp(cr, 0.0f, std::min(hh, std::min(rt, rb)));
		const double ch = std::max(0.0, double(hh - re)), crt = std::max(0.0, double(rt - re)), crb = std::max(0.0, double(rb - re)), rw = unif ? re * sc : 0.0;
		const uint32_t base = io_fb; io_fb += 128u;
		push_feat(fem, cache, fb, bi, base, xf.pt_w({0, +ch, 0}), rw, out, p2); push_feat(fem, cache, fb, bi, base + 1u, xf.pt_w({0, -ch, 0}), rw, out, p2);
		for (uint32_t k = 0u; k < 8u; ++k) {
			const double th = (2.0 * kPi * k) / 8.0, cs = std::cos(th), sn = std::sin(th);
			if (crt > 0.0) push_feat(fem, cache, fb, bi, base + 2u + k, xf.pt_w({crt * cs, +ch, crt * sn}), rw, out, p2);
			if (crb > 0.0) push_feat(fem, cache, fb, bi, base + 10u + k, xf.pt_w({crb * cs, -ch, crb * sn}), rw, out, p2);
		}
		LocalBounds qb = LocalBounds::empty(); const double rx = std::max(crt, crb) + re;
		for (int i = 0; i < 8; ++i) qb.expand(xf.pt_w({(i & 1) ? rx : -rx, (i & 2) ? hh : -hh, (i & 4) ? rx : -rx}).to_vec3f());
		uint32_t ri = 0u;
		cache.bvh.query_aabb(qb, [&](uint32_t ti) noexcept {
			const FemSurfTriInfo &tr = cache.tris[ti];
			const SimdDVec3 p0(px[tr.v0], py[tr.v0], pz[tr.v0]), p1(px[tr.v1], py[tr.v1], pz[tr.v1]), p2t(px[tr.v2], py[tr.v2], pz[tr.v2]);
			for (const SimdDVec3 &sw : {p0, p1, p2t, (p0 + p1 + p2t) * (1.0 / 3.0)}) {
				const SimdDVec3 sl = xf.pt_l(sw); const double rho = std::hypot(sl.x(), sl.z()); if (rho <= 1e-6) continue;
				const double ux = sl.x() / rho, uz = sl.z() / rho;
				if (crt > 0.0) push_feat(fem, cache, fb, bi, base + 18u + ri++, xf.pt_w({crt * ux, +ch, crt * uz}), rw, out, p2);
				if (crb > 0.0) push_feat(fem, cache, fb, bi, base + 18u + ri++, xf.pt_w({crb * ux, -ch, crb * uz}), rw, out, p2);
			}
		});
	} else if (rec.kind == ShapeKind::ConvexHull) {
		const geom::ConvexHull *hull = shapes.hull(rec.payload_index); if (!hull || !hull->valid()) return;
		const double rw = unif ? hull->convex_radius() * sc : 0.0; const auto verts = hull->vertices();
		for (const SimdVec3 &v : verts) push_feat(fem, cache, fb, bi, io_fb++, xf.pt_w(SimdDVec3::from_vec3f(v)), rw, out, p2);
		if (cfg.enable_pass3_ee && !cache.sharp_edges.empty() && hull->convex_radius() <= 1e-5f) {
			const auto faces = hull->faces(); const auto fv = hull->face_vertices(); const auto fn = hull->face_neighbors();
			for (uint32_t fi = 0u; fi < static_cast<uint32_t>(faces.size()); ++fi)
				for (uint32_t k = 0u; k < faces[fi].vertex_count; ++k) {
					const uint32_t nf = fn[faces[fi].first_index + k]; if (nf == kInvalidIndex || fi >= nf) continue;
					const uint32_t v0 = fv[faces[fi].first_index + k], v1 = fv[faces[fi].first_index + ((k + 1u) % faces[fi].vertex_count)];
					push_ee(fem, cache, shapes, body, bi, io_eb++, xf.pt_w(SimdDVec3::from_vec3f(verts[v0])), xf.pt_w(SimdDVec3::from_vec3f(verts[v1])),
						xf.dir_w(SimdDVec3::from_vec3f(faces[fi].normal)), xf.dir_w(SimdDVec3::from_vec3f(faces[nf].normal)), fb, cfg, out, p3);
				}
		}
	}
}

[[nodiscard]] float p_wave_speed(const soft::FemMaterialDesc &m) noexcept {
	const float E = std::max(0.0f, m.youngs_modulus_pa), nu = std::clamp(m.poissons_ratio, 0.0f, 0.48f), rho = std::max(1e-3f, m.density_kg_m3);
	return std::sqrt(((E * nu) / ((1.0f + nu) * (1.0f - 2.0f * nu)) + E / (1.0f + nu)) / rho);
}
[[nodiscard]] FemSurfaceCache checkout_cache(WorldCore &core, FemSolidHandle h, const FemSolidSim &fem, uint64_t &imh) noexcept {
	imh = hash_inv_masses(fem.inv_masses()); FemSurfaceCache out; bool hit = false;
	if (core.fem_cache == nullptr) core.fem_cache = new (std::nothrow) FemSurfaceCacheStore{};
	if (FemSurfaceCacheStore *st_store = core.fem_cache; st_store != nullptr) {
		const uint64_t st = ++st_store->clock;
		for (auto it = st_store->slots.begin(); it != st_store->slots.end();)
			it = !core.fem_solids.is_alive(it->handle) ? st_store->slots.erase(it) : ++it;
		for (auto &cs : st_store->slots) if (cs.handle == h && cs.im_hash == imh) { cs.last_use = st; out = std::move(cs.cache); hit = true; break; }
	}
	if (!hit || !out.matches_topology(fem)) out.build_topology(fem);
	return out;
}
void return_cache(WorldCore &core, FemSolidHandle h, uint64_t imh, FemSurfaceCache &&c) noexcept {
	FemSurfaceCacheStore *st_store = core.fem_cache;
	if (st_store == nullptr) return;
	const uint64_t st = ++st_store->clock;
	for (auto &cs : st_store->slots) if (cs.handle == h) { cs.last_use = st; cs.im_hash = imh; cs.cache = std::move(c); return; }
	if (st_store->slots.size() >= kMaxCacheEntries) {
		auto lru = std::min_element(st_store->slots.begin(), st_store->slots.end(), [](const auto &a, const auto &b) noexcept { return a.last_use < b.last_use; });
		*lru = FemSurfaceCacheStore::Slot{h, st, imh, std::move(c)}; return;
	}
	st_store->slots.push_back(FemSurfaceCacheStore::Slot{h, st, imh, std::move(c)});
}
} // namespace

SimdDVec3 FemRigidBodyState::apply_world_inv_inertia(SimdDVec3 v) const noexcept {
	if (!has_dyn_ang) return SimdDVec3::zero();
	const DQuat qe = eff_inertia_rot(); const SimdDVec3 l = qe.inv_rotate(v);
	return mask_ang(qe.rotate({l.x() * inv_inertia_diag.x(), l.y() * inv_inertia_diag.y(), l.z() * inv_inertia_diag.z()}));
}
SimdDVec3 FemRigidBodyState::world_angular_momentum_spin() const noexcept {
	if (!has_dyn_ang) return SimdDVec3::zero();
	const DQuat qe = eff_inertia_rot(); const SimdDVec3 wb = qe.inv_rotate(ang_vel);
	return qe.rotate({inv_inertia_diag.x() > 0.0 ? wb.x() / inv_inertia_diag.x() : 0.0, inv_inertia_diag.y() > 0.0 ? wb.y() / inv_inertia_diag.y() : 0.0, inv_inertia_diag.z() > 0.0 ? wb.z() / inv_inertia_diag.z() : 0.0});
}
LocalBounds FemRigidBodyState::world_bounds() const noexcept {
	if (!local_bounds.is_valid()) return LocalBounds::empty();
	LocalBounds b = LocalBounds::empty();
	for (int i = 0; i < 8; ++i) b.expand((pos + rot.rotate({(i & 1) ? local_bounds.max.x() : local_bounds.min.x(), (i & 2) ? local_bounds.max.y() : local_bounds.min.y(), (i & 4) ? local_bounds.max.z() : local_bounds.min.z()})).to_vec3f());
	return b;
}

bool FemSurfaceCache::matches_topology(const FemSolidSim &fem) const noexcept {
	if (vert_count != fem.vertex_count() || tet_count != fem.tet_count() || topology_rev != fem.topology_revision()) return false;
	const auto t = fem.tets(); if (t.empty()) return true;
	const FemTet &a = t.front(), &b = t.back();
	return sig_v0[0] == a.v0 && sig_v0[1] == a.v1 && sig_v0[2] == a.v2 && sig_v0[3] == a.v3 && sig_v1[0] == b.v0 && sig_v1[1] == b.v1 && sig_v1[2] == b.v2 && sig_v1[3] == b.v3;
}

void FemSurfaceCache::build_topology(const FemSolidSim &fem) noexcept {
	tris.clear(); edges.clear(); tri_edges.clear(); sharp_edges.clear(); surf_verts.clear();
	vert_tri_off.clear(); vert_tris.clear(); vert_tet_off.clear(); vert_tets.clear();
	const uint32_t nv = fem.vertex_count(); const auto tets = fem.tets(); const auto inv_m = fem.inv_masses();
	vert_count = nv; tet_count = static_cast<uint32_t>(tets.size()); topology_rev = fem.topology_revision();
	vert_to_surf.assign(nv, -1); vert_h_min.assign(nv, 0.0); fem_mass.assign(nv, 0.0); fem_inv_mass.assign(nv, 0.0); min_tet_h = 0.0f;
	for (uint32_t v = 0u; v < nv; ++v) if (inv_m[v] > 0.0f) { fem_inv_mass[v] = inv_m[v]; fem_mass[v] = 1.0 / fem_inv_mass[v]; }
	if (!tets.empty()) { const FemTet &a = tets.front(), &b = tets.back(); sig_v0[0] = a.v0; sig_v0[1] = a.v1; sig_v0[2] = a.v2; sig_v0[3] = a.v3; sig_v1[0] = b.v0; sig_v1[1] = b.v1; sig_v1[2] = b.v2; sig_v1[3] = b.v3; }

	std::vector<uint32_t> deg(nv, 0u);
	for (const FemTet &t : tets) {
		if (t.h_min > 1e-6f) min_tet_h = (min_tet_h == 0.0f) ? t.h_min : std::min(min_tet_h, t.h_min);
		for (uint32_t vv : {t.v0, t.v1, t.v2, t.v3}) { ++deg[vv]; if (t.h_min > 1e-6f) vert_h_min[vv] = (vert_h_min[vv] == 0.0) ? t.h_min : std::min(vert_h_min[vv], double(t.h_min)); }
	}
	vert_tet_off.assign(nv + 1u, 0u); for (uint32_t v = 0u; v < nv; ++v) vert_tet_off[v + 1u] = vert_tet_off[v] + deg[v];
	vert_tets.assign(vert_tet_off[nv], 0u); std::vector<uint32_t> cur = vert_tet_off;
	for (uint32_t ti = 0u; ti < tet_count; ++ti) for (uint32_t vv : {tets[ti].v0, tets[ti].v1, tets[ti].v2, tets[ti].v3}) vert_tets[cur[vv]++] = ti;

	struct FaceRec { uint32_t k0, k1, k2, v0, v1, v2, ti; };
	std::vector<FaceRec> faces; faces.reserve(tets.size() * 4u);
	auto pf = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t ti) { uint32_t s0 = a, s1 = b, s2 = c; if (s0 > s1) std::swap(s0, s1); if (s1 > s2) std::swap(s1, s2); if (s0 > s1) std::swap(s0, s1); faces.push_back({s0, s1, s2, a, b, c, ti}); };
	for (uint32_t ti = 0u; ti < tet_count; ++ti) { const FemTet &t = tets[ti]; pf(t.v1, t.v2, t.v3, ti); pf(t.v0, t.v3, t.v2, ti); pf(t.v0, t.v1, t.v3, ti); pf(t.v0, t.v2, t.v1, ti); }
	std::sort(faces.begin(), faces.end(), [](const FaceRec &l, const FaceRec &r) noexcept { return l.k0 != r.k0 ? l.k0 < r.k0 : (l.k1 != r.k1 ? l.k1 < r.k1 : l.k2 < r.k2); });
	for (std::size_t i = 0u, j = 0u; i < faces.size(); i = j) {
		for (j = i + 1u; j < faces.size() && faces[j].k0 == faces[i].k0 && faces[j].k1 == faces[i].k1 && faces[j].k2 == faces[i].k2; ++j) {}
		if (j - i == 1u) {
			tris.push_back({faces[i].v0, faces[i].v1, faces[i].v2, faces[i].ti, SimdDVec3::unit_y()});
			for (uint32_t vv : {faces[i].v0, faces[i].v1, faces[i].v2}) if (vert_to_surf[vv] < 0) { vert_to_surf[vv] = static_cast<int32_t>(surf_verts.size()); surf_verts.push_back(vv); }
		}
	}
	surf_tri_count = static_cast<uint32_t>(tris.size()); const uint32_t ns = static_cast<uint32_t>(surf_verts.size());
	vert_pn.assign(ns, SimdDVec3::unit_y()); vert_pn_gen.assign(ns, 0u); vert_pn_stamp = 0u;
	std::vector<uint32_t> sdeg(ns, 0u);
	for (const FemSurfTriInfo &tr : tris) for (uint32_t vv : {tr.v0, tr.v1, tr.v2}) ++sdeg[static_cast<std::size_t>(vert_to_surf[vv])];
	vert_tri_off.assign(ns + 1u, 0u); for (uint32_t i = 0u; i < ns; ++i) vert_tri_off[i + 1u] = vert_tri_off[i] + sdeg[i];
	vert_tris.assign(vert_tri_off[ns], 0u); std::vector<uint32_t> scur = vert_tri_off;
	for (uint32_t ti = 0u; ti < surf_tri_count; ++ti) for (uint32_t vv : {tris[ti].v0, tris[ti].v1, tris[ti].v2}) vert_tris[scur[static_cast<std::size_t>(vert_to_surf[vv])]++] = ti;

	tri_edges.assign(surf_tri_count, {0u, 0u, 0u});
	struct EdgeRec { uint32_t a, b, ti, slot, opp; };
	std::vector<EdgeRec> erecs; erecs.reserve(tris.size() * 3u);
	for (uint32_t ti = 0u; ti < surf_tri_count; ++ti) {
		const uint32_t vs[3] = {tris[ti].v0, tris[ti].v1, tris[ti].v2};
		for (uint32_t k = 0u; k < 3u; ++k) { uint32_t u = vs[k], v = vs[(k + 1u) % 3u]; if (u > v) std::swap(u, v); erecs.push_back({u, v, ti, k, vs[(k + 2u) % 3u]}); }
	}
	std::sort(erecs.begin(), erecs.end(), [](const EdgeRec &l, const EdgeRec &r) noexcept { return l.a != r.a ? l.a < r.a : (l.b != r.b ? l.b < r.b : l.ti < r.ti); });
	for (std::size_t i = 0u, j = 0u; i < erecs.size(); i = j) {
		for (j = i + 1u; j < erecs.size() && erecs[j].a == erecs[i].a && erecs[j].b == erecs[i].b; ++j) {}
		if (j - i == 2u) {
			const uint32_t ei = static_cast<uint32_t>(edges.size());
			edges.push_back({erecs[i].a, erecs[i].b, erecs[i].ti, erecs[i + 1u].ti, erecs[i].opp, erecs[i + 1u].opp, SimdDVec3::unit_y(), false});
			tri_edges[erecs[i].ti][erecs[i].slot] = ei; tri_edges[erecs[i + 1u].ti][erecs[i + 1u].slot] = ei;
		}
	}
	tri_bounds.resize(surf_tri_count); update_geometry(fem, FemRigidCouplingConfig{}.ee_min_sin_dihedral, true);
}

void FemSurfaceCache::update_geometry(const FemSolidSim &fem, double min_sin_dihedral, bool force_build) noexcept {
	const auto px = fem.pos_x(), py = fem.pos_y(), pz = fem.pos_z();
	if (++vert_pn_stamp == 0u) { std::fill(vert_pn_gen.begin(), vert_pn_gen.end(), 0u); vert_pn_stamp = 1u; }
	for (uint32_t ti = 0u; ti < surf_tri_count; ++ti) {
		FemSurfTriInfo &tr = tris[ti];
		const SimdDVec3 p0(px[tr.v0], py[tr.v0], pz[tr.v0]), p1(px[tr.v1], py[tr.v1], pz[tr.v1]), p2(px[tr.v2], py[tr.v2], pz[tr.v2]);
		const SimdDVec3 cr = SimdDVec3::cross(p1 - p0, p2 - p0); const double len = cr.length();
		tr.n_face = (len > 1e-18) ? (cr / len) : SimdDVec3::unit_y();
		LocalBounds tb = LocalBounds::empty();
		tb.expand({px[tr.v0], py[tr.v0], pz[tr.v0]}); tb.expand({px[tr.v1], py[tr.v1], pz[tr.v1]}); tb.expand({px[tr.v2], py[tr.v2], pz[tr.v2]});
		tri_bounds[ti] = tb;
	}
	sharp_edges.clear();
	for (uint32_t ei = 0u; ei < static_cast<uint32_t>(edges.size()); ++ei) {
		FemSurfEdgeInfo &e = edges[ei]; const SimdDVec3 &n0 = tris[e.tri0].n_face, &n1 = tris[e.tri1].n_face;
		e.n_edge = (n0 + n1).normalized_or(n0);
		const SimdDVec3 rel(px[e.opp1] - px[e.u], py[e.opp1] - py[e.u], pz[e.opp1] - pz[e.u]);
		e.is_convex_sharp = (SimdDVec3::cross(n0, n1).length() >= min_sin_dihedral) && (SimdDVec3::dot(rel, n0) < -1e-5 * std::max(1e-9, rel.length()));
		if (e.is_convex_sharp) sharp_edges.push_back(ei);
	}
	if (force_build || bvh.empty()) (void)bvh.build(tri_bounds); else (void)bvh.refit(tri_bounds);
}

SimdDVec3 FemSurfaceCache::vertex_pseudonormal(const FemSolidSim &fem, uint32_t v) noexcept {
	const int32_t si_i = vert_to_surf[v]; if (si_i < 0) return SimdDVec3::unit_y();
	const std::size_t si = static_cast<std::size_t>(si_i); if (vert_pn_gen[si] == vert_pn_stamp) return vert_pn[si];
	const auto px = fem.pos_x(), py = fem.pos_y(), pz = fem.pos_z();
	SimdDVec3 acc{}; const SimdDVec3 pv(px[v], py[v], pz[v]);
	for (uint32_t k = vert_tri_off[si]; k < vert_tri_off[si + 1u]; ++k) {
		const FemSurfTriInfo &tr = tris[vert_tris[k]]; uint32_t o0 = tr.v1, o1 = tr.v2;
		if (v == tr.v1) { o0 = tr.v2; o1 = tr.v0; } else if (v == tr.v2) { o0 = tr.v0; o1 = tr.v1; }
		const SimdDVec3 d0 = (SimdDVec3(px[o0], py[o0], pz[o0]) - pv).normalized_or(SimdDVec3::unit_x());
		const SimdDVec3 d1 = (SimdDVec3(px[o1], py[o1], pz[o1]) - pv).normalized_or(SimdDVec3::unit_x());
		acc += tr.n_face * std::atan2(SimdDVec3::cross(d0, d1).length(), std::clamp(SimdDVec3::dot(d0, d1), -1.0, 1.0));
	}
	vert_pn[si] = acc.normalized_or(SimdDVec3::unit_y()); vert_pn_gen[si] = vert_pn_stamp; return vert_pn[si];
}

bool FemSurfaceCache::is_point_inside_tet_mesh(const FemSolidSim &fem, SimdDVec3 p, uint32_t hint_tri, double tol) const noexcept {
	const auto tets = fem.tets(); const auto px = fem.pos_x(), py = fem.pos_y(), pz = fem.pos_z();
	if (hint_tri < surf_tri_count) {
		const FemSurfTriInfo &tr = tris[hint_tri];
		if (point_in_tet_d(tets[tr.tet_idx], px, py, pz, p, tol)) return true;
		for (uint32_t vv : {tr.v0, tr.v1, tr.v2}) for (uint32_t k = vert_tet_off[vv]; k < vert_tet_off[vv + 1u]; ++k)
			if (vert_tets[k] != tr.tet_idx && point_in_tet_d(tets[vert_tets[k]], px, py, pz, p, tol)) return true;
		return false;
	}
	for (uint32_t ti = 0u; ti < tet_count; ++ti) if (point_in_tet_d(tets[ti], px, py, pz, p, tol)) return true;
	return false;
}

bool FemSurfaceCache::query_closest_surface(const FemSolidSim &fem, SimdDVec3 p, float max_dist,
	uint32_t &out_tri, SimdDVec3 &out_q, double out_b[3], SimdDVec3 &out_pn, double &out_dist) noexcept {
	const auto px = fem.pos_x(), py = fem.pos_y(), pz = fem.pos_z();
	float best_dsq = max_dist * max_dist; const double max_d = best_dsq; bool found = false; int best_feat = 6;
	bvh.query_closest(p.to_vec3f(), best_dsq, [&](uint32_t ti, float &io_bd) noexcept {
		const FemSurfTriInfo &tr = tris[ti]; double u = 0.0, v = 0.0, w = 0.0; int feat = 0;
		const SimdDVec3 q = closest_tri_feat(p, {px[tr.v0], py[tr.v0], pz[tr.v0]}, {px[tr.v1], py[tr.v1], pz[tr.v1]}, {px[tr.v2], py[tr.v2], pz[tr.v2]}, u, v, w, feat);
		const double dsq = (p - q).length_sq();
		if (dsq <= max_d && (!found || dsq < double(best_dsq) - 1e-18 || (std::abs(dsq - double(best_dsq)) <= 1e-18 && ti < out_tri))) {
			found = true; best_dsq = io_bd = static_cast<float>(dsq); out_tri = ti; out_q = q;
			out_b[0] = u; out_b[1] = v; out_b[2] = w; out_dist = std::sqrt(dsq); best_feat = feat;
		}
	});
	if (!found) return false;
	const FemSurfTriInfo &tr = tris[out_tri];
	if (best_feat <= 2) out_pn = vertex_pseudonormal(fem, best_feat == 0 ? tr.v0 : (best_feat == 1 ? tr.v1 : tr.v2));
	else if (best_feat <= 5) { const uint32_t ei = tri_edges[out_tri][static_cast<std::size_t>(best_feat - 3)]; out_pn = (ei < edges.size()) ? edges[ei].n_edge : tr.n_face; }
	else out_pn = tr.n_face;
	return true;
}

void generate_fem_rigid_contacts(const FemSolidSim &fem, FemSurfaceCache &cache, const ShapeStore &shapes,
	std::span<const FemRigidBodyState> bodies, const FemRigidCouplingConfig &cfg,
	std::vector<FemRigidContact> &out_contacts, FemSolveDiagnostics *out_diag) noexcept {
	out_contacts.clear(); uint32_t p1 = 0u, p2 = 0u, p3 = 0u;
	const FemBounds fb = fem.bounds();
	if (!fb.valid || bodies.empty()) { if (out_diag) *out_diag = FemSolveDiagnostics{}; return; }
	const auto px = fem.pos_x(), py = fem.pos_y(), pz = fem.pos_z();
	for (uint32_t bi = 0u; bi < static_cast<uint32_t>(bodies.size()); ++bi) {
		const FemRigidBodyState &body = bodies[bi]; const LocalBounds rb = body.world_bounds();
		if (!aabb_ov(rb, fb, kBroadPad)) continue;
		for (uint32_t vi : cache.surf_verts) {
			const SimdDVec3 pf(px[vi], py[vi], pz[vi]);
			if (pf.x() < rb.min.x() - kBroadPad || pf.x() > rb.max.x() + kBroadPad || pf.y() < rb.min.y() - kBroadPad || pf.y() > rb.max.y() + kBroadPad || pf.z() < rb.min.z() - kBroadPad || pf.z() > rb.max.z() + kBroadPad) continue;
			SimdDVec3 rq{}, rn{}; double sd = 0.0;
			if (!eval_root_sdf(shapes, body, pf, rq, rn, sd) || sd >= 0.0) continue;
			push_contact(out_contacts, bi, 1u, vi, vi, 0u, 0u, 1.0, 0.0, 0.0, pf, (-rn).normalized_or(SimdDVec3::unit_y()), -sd); ++p1;
		}
		XfStack xf{}; xf.f[0] = Xf{body.pos, body.rot, {1,1,1}, {1,1,1}, false, true}; xf.n = 1u;
		uint32_t fb_key = 0u, eb_key = 0u;
		walk_shape_leaves(shapes, body.shape, xf, 0u, [&](const ShapeRecord &rec, const XfStack &lx) noexcept {
			emit_leaf_pass2_3(fem, cache, shapes, body, bi, rec, lx, fb, cfg, fb_key, eb_key, out_contacts, p2, p3);
		});
	}
	std::sort(out_contacts.begin(), out_contacts.end(), [](const FemRigidContact &a, const FemRigidContact &b) noexcept {
		return a.body_idx != b.body_idx ? a.body_idx < b.body_idx : (a.pass != b.pass ? a.pass < b.pass :
			(a.feat_key != b.feat_key ? a.feat_key < b.feat_key : (a.fem_v[0] != b.fem_v[0] ? a.fem_v[0] < b.fem_v[0] :
				(a.fem_v[1] != b.fem_v[1] ? a.fem_v[1] < b.fem_v[1] : a.fem_v[2] < b.fem_v[2]))));
	});
	std::vector<FemRigidContact> dedup; dedup.reserve(out_contacts.size());
	for (const FemRigidContact &cand : out_contacts) {
		bool merged = false;
		for (FemRigidContact &prev : dedup) if (prev.body_idx == cand.body_idx && (prev.q_f - cand.q_f).length_sq() < 1e-8 && SimdDVec3::dot(prev.n, cand.n) > 0.99) {
			if (cand.pen > prev.pen + 1e-9) prev = cand; merged = true; break;
		}
		if (!merged) dedup.push_back(cand);
	}
	out_contacts.swap(dedup);
	if (out_diag) { out_diag->pass1 = p1; out_diag->pass2 = p2; out_diag->pass3 = p3; out_diag->total_contacts = static_cast<uint32_t>(out_contacts.size()); }
}

void resolve_fem_rigid_contacts(FemSolidSim &fem, const FemSurfaceCache &cache, std::span<FemRigidBodyState> bodies,
	std::vector<FemRigidContact> &contacts, const FemRigidCouplingConfig &cfg, FemSolveDiagnostics *out_diag) noexcept {
	if (contacts.empty()) return;
	const uint32_t nv = fem.vertex_count(), nc = static_cast<uint32_t>(contacts.size());
	auto vx_m = fem.vel_x_mut(), vy_m = fem.vel_y_mut(), vz_m = fem.vel_z_mut();
	auto px_m = fem.pos_x_mut(), py_m = fem.pos_y_mut(), pz_m = fem.pos_z_mut();
	std::vector<SimdDVec3> vf(nv); for (uint32_t v = 0u; v < nv; ++v) vf[v] = {vx_m[v], vy_m[v], vz_m[v]};
	auto measure_pl = [&]() noexcept {
		SimdDVec3 P{}, L{};
		for (const FemRigidBodyState &rb : bodies) if (rb.is_dynamic && rb.inv_mass > 0.0) {
			const SimdDVec3 pr = rb.lin_vel * (1.0 / rb.inv_mass); P += pr; L += SimdDVec3::cross(rb.pos, pr) + rb.world_angular_momentum_spin();
		}
		for (uint32_t v = 0u; v < nv; ++v) if (cache.fem_mass[v] > 0.0) {
			const SimdDVec3 pv = vf[v] * cache.fem_mass[v]; P += pv; L += SimdDVec3::cross({px_m[v], py_m[v], pz_m[v]}, pv);
		}
		return std::pair<SimdDVec3, SimdDVec3>{P, L};
	};
	const auto pl0 = out_diag ? measure_pl() : std::pair<SimdDVec3, SimdDVec3>{};
	auto eval_fv = [&](const FemRigidContact &c) noexcept { SimdDVec3 v{}; for (int k = 0; k < 3; ++k) if (c.b[k] > 0.0) v += vf[c.fem_v[k]] * c.b[k]; return v; };
	auto eval_fw = [&](const FemRigidContact &c) noexcept { double w = 0.0; for (int k = 0; k < 3; ++k) if (c.b[k] > 0.0) w += c.b[k] * c.b[k] * cache.fem_inv_mass[c.fem_v[k]]; return w; };
	auto r_lw = [](const FemRigidBodyState &rb, SimdDVec3 u) noexcept { return rb.has_dyn_lin ? (rb.inv_mass * SimdDVec3::dot(u, rb.mask_lin(u))) : 0.0; };
	auto eval_K = [&](const FemRigidBodyState &rb, const FemRigidContact &c, SimdDVec3 u, double wf) noexcept {
		const SimdDVec3 rxu = rb.mask_ang(SimdDVec3::cross(c.q_f - rb.pos, u));
		return wf + r_lw(rb, u) + SimdDVec3::dot(rxu, rb.apply_world_inv_inertia(rxu));
	};
	auto apply_imp = [&](FemRigidBodyState &rb, const FemRigidContact &c, SimdDVec3 jr) noexcept {
		if (rb.is_dynamic) {
			if (rb.has_dyn_lin) rb.lin_vel += rb.mask_lin(jr) * rb.inv_mass;
			if (rb.has_dyn_ang) rb.ang_vel += rb.apply_world_inv_inertia(SimdDVec3::cross(c.q_f - rb.pos, jr));
			rb.changed_vel = true;
		}
		for (int k = 0; k < 3; ++k) if (c.b[k] > 0.0 && cache.fem_inv_mass[c.fem_v[k]] > 0.0) vf[c.fem_v[k]] -= jr * (c.b[k] * cache.fem_inv_mass[c.fem_v[k]]);
	};
	for (FemRigidContact &c : contacts) {
		const FemRigidBodyState &rb = bodies[c.body_idx];
		const double vn0 = SimdDVec3::dot((rb.lin_vel + SimdDVec3::cross(rb.ang_vel, c.q_f - rb.pos)) - eval_fv(c), c.n);
		c.bias_n = (vn0 < -cfg.rest_vel_threshold) ? (-rb.restitution * vn0) : 0.0; c.j_n = c.j_t1 = c.j_t2 = 0.0;
	}
	for (uint32_t iter = 0u; iter < cfg.pgs_iters; ++iter) {
		const bool fwd = ((iter & 1u) == 0u);
		for (uint32_t st = 0u; st < nc; ++st) {
			FemRigidContact &c = contacts[fwd ? st : (nc - 1u - st)]; FemRigidBodyState &rb = bodies[c.body_idx];
			const double wf = eval_fw(c), K_nn = eval_K(rb, c, c.n, wf); if (K_nn <= 1e-18) continue;
			const double comp = (c.mollifier < 1.0) ? ((1.0 - c.mollifier) / c.mollifier) * K_nn : 0.0;
			const SimdDVec3 r = c.q_f - rb.pos;
			const double vn = SimdDVec3::dot((rb.lin_vel + SimdDVec3::cross(rb.ang_vel, r)) - eval_fv(c), c.n);
			const double jn = std::max(0.0, c.j_n + (c.bias_n - vn) / (K_nn + comp)), djn = jn - c.j_n;
			c.j_n = jn; if (djn != 0.0) apply_imp(rb, c, c.n * djn);
			const double mu_jn = rb.friction * c.j_n;
			if (mu_jn <= 0.0) { if (c.j_t1 != 0.0 || c.j_t2 != 0.0) { apply_imp(rb, c, -(c.t1 * c.j_t1 + c.t2 * c.j_t2)); c.j_t1 = c.j_t2 = 0.0; } continue; }
			const SimdDVec3 vr = (rb.lin_vel + SimdDVec3::cross(rb.ang_vel, r)) - eval_fv(c);
			const double b1 = -SimdDVec3::dot(vr, c.t1), b2 = -SimdDVec3::dot(vr, c.t2);
			const SimdDVec3 rt1 = rb.mask_ang(SimdDVec3::cross(r, c.t1)), rt2 = rb.mask_ang(SimdDVec3::cross(r, c.t2));
			const SimdDVec3 ir1 = rb.apply_world_inv_inertia(rt1), ir2 = rb.apply_world_inv_inertia(rt2);
			const double k11 = wf + r_lw(rb, c.t1) + SimdDVec3::dot(rt1, ir1) + comp, k22 = wf + r_lw(rb, c.t2) + SimdDVec3::dot(rt2, ir2) + comp;
			const double k12 = (rb.has_dyn_lin ? rb.inv_mass * SimdDVec3::dot(rb.mask_lin(c.t1), rb.mask_lin(c.t2)) : 0.0) + SimdDVec3::dot(rt1, ir2);
			const double det = k11 * k22 - k12 * k12; double d1 = 0.0, d2 = 0.0;
			if (det > 1e-24) { d1 = (k22 * b1 - k12 * b2) / det; d2 = (k11 * b2 - k12 * b1) / det; }
			else if (k11 > 1e-18 && k22 > 1e-18) { d1 = b1 / k11; d2 = b2 / k22; }
			double nt1 = c.j_t1 + d1, nt2 = c.j_t2 + d2; const double tl = std::hypot(nt1, nt2);
			if (tl > mu_jn) { nt1 *= mu_jn / tl; nt2 *= mu_jn / tl; }
			const double dj1 = nt1 - c.j_t1, dj2 = nt2 - c.j_t2;
			c.j_t1 = nt1; c.j_t2 = nt2; if (dj1 != 0.0 || dj2 != 0.0) apply_imp(rb, c, c.t1 * dj1 + c.t2 * dj2);
		}
	}
	if (out_diag) {
		const auto pl1 = measure_pl();
		out_diag->isolated_dp_rel_f64 = (pl1.first - pl0.first).length() / std::max(1e-12, pl0.first.length());
		out_diag->isolated_dl_rel_f64 = (pl1.second - pl0.second).length() / std::max(1e-12, pl0.second.length());
	}
	for (uint32_t v = 0u; v < nv; ++v) { vx_m[v] = static_cast<float>(vf[v].x()); vy_m[v] = static_cast<float>(vf[v].y()); vz_m[v] = static_cast<float>(vf[v].z()); }
	if (cfg.ngs_iters == 0u || cfg.ngs_beta <= 0.0) return;
	std::vector<SimdDVec3> r_dp(bodies.size(), SimdDVec3::zero()), r_dt(bodies.size(), SimdDVec3::zero()), f_dp(nv, SimdDVec3::zero());
	for (uint32_t iter = 0u; iter < cfg.ngs_iters; ++iter) {
		const bool fwd = ((iter & 1u) == 0u);
		for (uint32_t st = 0u; st < nc; ++st) {
			const FemRigidContact &c = contacts[fwd ? st : (nc - 1u - st)]; FemRigidBodyState &rb = bodies[c.body_idx];
			const SimdDVec3 r = c.q_f - rb.pos; SimdDVec3 fp_c{}; for (int k = 0; k < 3; ++k) if (c.b[k] > 0.0) fp_c += f_dp[c.fem_v[k]] * c.b[k];
			const double excess = (c.pen - SimdDVec3::dot((r_dp[c.body_idx] + SimdDVec3::cross(r_dt[c.body_idx], r)) - fp_c, c.n)) - cfg.slop;
			if (excess <= 0.0) continue;
			const double K_nn = eval_K(rb, c, c.n, eval_fw(c)); if (K_nn <= 1e-18) continue;
			double dlam = (cfg.ngs_beta * c.mollifier * excess) / K_nn, sc = 1.0;
			for (int k = 0; k < 3; ++k) {
				const uint32_t vi = c.fem_v[k]; if (c.b[k] <= 0.0 || cache.fem_inv_mass[vi] <= 0.0) continue;
				const double md = cfg.fem_ngs_h_min_clamp * cache.vert_h_min[vi]; if (md <= 0.0) continue;
				const double step = dlam * c.b[k] * cache.fem_inv_mass[vi];
				if (f_dp[vi].length() + step > md) sc = std::min(sc, std::max(0.0, md - f_dp[vi].length()) / std::max(1e-18, step));
			}
			const SimdDVec3 imp = c.n * (dlam * sc);
			if (rb.has_dyn_lin) r_dp[c.body_idx] += rb.mask_lin(imp) * rb.inv_mass;
			if (rb.has_dyn_ang) r_dt[c.body_idx] += rb.apply_world_inv_inertia(SimdDVec3::cross(r, imp));
			for (int k = 0; k < 3; ++k) {
				const uint32_t vi = c.fem_v[k]; if (c.b[k] <= 0.0 || cache.fem_inv_mass[vi] <= 0.0) continue;
				f_dp[vi] -= imp * (c.b[k] * cache.fem_inv_mass[vi]);
			}
		}
	}
	for (std::size_t bi = 0u; bi < bodies.size(); ++bi) {
		FemRigidBodyState &rb = bodies[bi]; if (!rb.is_dynamic) continue;
		if (rb.has_dyn_lin && r_dp[bi].length_sq() > 0.0 && r_dp[bi].is_finite()) { rb.pos += r_dp[bi]; rb.changed_pos = true; }
		if (rb.has_dyn_ang && r_dt[bi].length_sq() > 0.0 && r_dt[bi].is_finite()) {
			const SimdDVec3 Ls = rb.world_angular_momentum_spin(); rb.rot = rb.rot.integrate_angular_velocity(r_dt[bi], 1.0);
			rb.ang_vel = rb.apply_world_inv_inertia(Ls); rb.changed_pos = true;
		}
	}
	for (uint32_t v = 0u; v < nv; ++v) if (cache.fem_inv_mass[v] > 0.0 && f_dp[v].length_sq() > 0.0 && f_dp[v].is_finite()) {
		px_m[v] += static_cast<float>(f_dp[v].x()); py_m[v] += static_cast<float>(f_dp[v].y()); pz_m[v] += static_cast<float>(f_dp[v].z());
	}
}

void step_and_couple_fem_solids(WorldCore &core, float dt_sub_f) noexcept {
	if (core.fem_solids.empty()) return;
	auto positions = core.bodies.positions(); const auto rotations = core.bodies.rotations();
	auto lin_vels = core.bodies.linear_velocities(); auto ang_vels = core.bodies.angular_velocities();
	const auto inv_masses = core.bodies.inv_masses();
	const auto inv_inertias = core.bodies.inv_inertia_diags(); const auto inertia_rots = core.bodies.inertia_rots();
	const auto internal_L = core.bodies.internal_ang_moms(); const auto mtypes = core.bodies.motion_types();
	const auto active_flags = core.bodies.active_flags(); const auto sensors = core.bodies.is_sensor_flags();
	const auto dofs = core.bodies.dof_masks(); const auto shapes = core.bodies.shapes();
	const auto materials = core.bodies.materials(); const auto frame_col = core.bodies.frames();
	const std::size_t body_count = core.bodies.size(); const uint8_t kDyn = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const spatial::QueryFilter all_filter{kAllLayersMask, BodyHandle::invalid(), true, true, true};
	const FemRigidCouplingConfig cfg{};
	bool built_c = false; std::vector<uint8_t> is_con;
	auto ensure_con = [&]() noexcept {
		if (built_c) return; built_c = true; is_con.assign(body_count, 0u);
		const auto hd = core.scratch_ccd_handled.span(); const auto sg = core.scratch_ccd_state_gen.span(); const auto pdf = core.scratch_has_pos_delta.span();
		for (uint32_t s = 0u; s < static_cast<uint32_t>(body_count); ++s)
			if (frame_col[s].is_valid() || (s < hd.size() && hd[s] != 0u && s < sg.size() && sg[s] == core.ccd_state_gen_cur) || (s < pdf.size() && pdf[s] == core.pos_delta_gen_cur)) is_con[s] = 1u;
		for (const auto &mf : core.scratch_manifolds.span()) { if (mf.slot_a < body_count) is_con[mf.slot_a] = 1u; if (mf.slot_b < body_count) is_con[mf.slot_b] = 1u; }
		for (const auto &ce : core.constraints.dense_span()) if (ce.desc.enabled && !ce.reaction.broken) {
			if (ce.desc.body_a < body_count) is_con[ce.desc.body_a] = 1u; if (ce.desc.body_b < body_count) is_con[ce.desc.body_b] = 1u;
		}
	};
	bool any_synced = false; std::vector<uint32_t> cands; std::vector<FemRigidBodyState> rbs; std::vector<FemRigidContact> contacts;
	auto fems = core.fem_solids.dense_span();
	for (std::size_t fi = 0u; fi < fems.size(); ++fi) {
		FemSolidSim &fem = fems[fi]; FemSolidConfig fcfg = fem.config(); const uint32_t orig_sub = std::max(1u, fcfg.substeps);
		fcfg.gravity = core.gravity.acceleration_at(fem.origin()).to_vec3f(); fem.set_config(fcfg);
		const FemBounds fb0 = fem.bounds(); cands.clear();
		if (fb0.valid) {
			const spatial::SpaceBounds q_wb{fem.origin().translated(SimdDVec3::from_vec3f((fb0.min_pt + fb0.max_pt) * 0.5f)), SimdDVec3::from_vec3f((fb0.max_pt - fb0.min_pt) * 0.5f) + SimdDVec3::splat(0.5)};
			core.broadphase.query_aabb(q_wb, all_filter, [&](uint32_t s) noexcept {
				if (s >= body_count || sensors[s] != 0u) return;
				const ShapeRecord *rec = core.shapes.find(shapes[s]);
				if (rec && is_solid_rigid_kind(rec->kind) && rec->local_bounds.is_valid()) cands.push_back(s);
			});
		}
		if (cands.empty()) { (void)fem.step(dt_sub_f); continue; }
		std::sort(cands.begin(), cands.end()); cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
		ensure_con(); rbs.clear(); rbs.reserve(cands.size());
		for (uint32_t s : cands) {
			const ShapeRecord *rec = core.shapes.find(shapes[s]); const bool is_dyn = (mtypes[s] == kDyn && inv_masses[s] > 0.0);
			const auto &mat = core.materials.get(materials[s]); FemRigidBodyState st{};
			st.slot = s; st.shape = shapes[s]; st.pos = positions[s] - fem.origin(); st.rot = rotations[s];
			st.lin_vel = lin_vels[s]; st.ang_vel = ang_vels[s]; st.init_pos = st.pos; st.init_rot = st.rot; st.init_lin_vel = st.lin_vel;
			st.inv_mass = is_dyn ? inv_masses[s] : 0.0; st.inv_inertia_diag = is_dyn ? SimdDVec3::from_vec3f(inv_inertias[s]) : SimdDVec3::zero();
			st.inertia_rot = DQuat::from_quat_f32(inertia_rots[s]).normalized_or_identity();
			st.friction = std::isfinite(mat.friction_kinetic) ? std::max(0.0, double(mat.friction_kinetic)) : 0.45;
			st.restitution = std::isfinite(mat.restitution) ? std::clamp(double(mat.restitution), 0.0, 1.0) : 0.0;
			st.dof_mask = dofs[s]; st.is_dynamic = is_dyn;
			st.has_dyn_lin = is_dyn && ((st.dof_mask & matter::kDofTranslationMask) != 0u);
			st.has_dyn_ang = is_dyn && ((st.dof_mask & matter::kDofRotationMask) != 0u) && st.inv_inertia_diag.length_sq() > 0.0;
			st.has_rotor = (internal_L[s].length_sq() > 0.0); st.was_active = (active_flags[s] != 0u);
			st.can_rewind = is_dyn && st.was_active && !core.enable_relativity && !st.has_rotor && is_con[s] == 0u;
			st.local_bounds = rec->local_bounds;
			if (st.can_rewind) {
				st.pos -= st.mask_lin(st.lin_vel) * double(dt_sub_f);
				if (st.has_dyn_ang && st.ang_vel.length_sq() > 0.0) st.rot = st.rot.integrate_angular_velocity(-st.mask_ang(st.ang_vel), double(dt_sub_f));
			}
			rbs.push_back(st);
		}
		const FemSolidHandle fh = core.fem_solids.handle_at(fi); uint64_t imh = 0u;
		FemSurfaceCache cache = checkout_cache(core, fh, fem, imh);
		const float pw = p_wave_speed(fem.material());
		const uint32_t cfl_sub = (cache.min_tet_h > 1e-6f && pw > 1e-6f && dt_sub_f > 0.0f) ? static_cast<uint32_t>(std::ceil((pw * dt_sub_f) / (0.45f * cache.min_tet_h))) : 1u;
		const uint32_t K = std::clamp(std::max(orig_sub, cfl_sub), 8u, 24u);
		const double dt_md = double(dt_sub_f) / double(K); const float dt_mf = static_cast<float>(dt_md);
		fcfg.substeps = 1u; fem.set_config(fcfg);
		for (uint32_t k = 0u; k < K; ++k) {
			for (FemRigidBodyState &rb : rbs) if (rb.can_rewind) {
				rb.pos += rb.mask_lin(rb.lin_vel) * dt_md;
				if (rb.has_dyn_ang && rb.ang_vel.length_sq() > 0.0) {
					const SimdDVec3 Ls = rb.world_angular_momentum_spin();
					rb.rot = rb.rot.integrate_angular_velocity(rb.mask_ang(rb.ang_vel), dt_md); rb.ang_vel = rb.apply_world_inv_inertia(Ls);
				}
			}
			(void)fem.step(dt_mf);
			const FemBounds fb = fem.bounds(); bool any_ov = false;
			for (const FemRigidBodyState &rb : rbs) if (aabb_ov(rb.world_bounds(), fb, kBroadPad)) { any_ov = true; break; }
			if (!any_ov) continue;
			cache.update_geometry(fem, cfg.ee_min_sin_dihedral, false);
			generate_fem_rigid_contacts(fem, cache, core.shapes, rbs, cfg, contacts, nullptr);
			if (!contacts.empty()) resolve_fem_rigid_contacts(fem, cache, rbs, contacts, cfg, nullptr);
		}
		fcfg.substeps = orig_sub; fem.set_config(fcfg); return_cache(core, fh, imh, std::move(cache));
		for (const FemRigidBodyState &rb : rbs) {
			if (!rb.is_dynamic || (!rb.changed_vel && !rb.changed_pos)) continue;
			const uint32_t s = rb.slot;
			positions[s] = fem.origin().translated(rb.pos); rotations[s] = rb.rot.normalized_or_identity();
			if (rb.changed_vel) {
				if (core.enable_relativity) {
					const double m = 1.0 / rb.inv_mass;
					lin_vels[s] = matter::relativity::apply_relativistic_impulse(lin_vels[s], rb.mask_lin((rb.lin_vel - rb.init_lin_vel) * m), m, core.speed_of_light);
				} else lin_vels[s] = rb.lin_vel;
				ang_vels[s] = rb.ang_vel;
			}
			if (!rb.was_active) (void)core.bodies.activate(core.bodies.handle_at_slot(s));
			sync_single_body_bounds(core, s); any_synced = true;
		}
	}
	if (any_synced) core.broadphase.optimize();
}

void destroy_fem_surface_cache(FemSurfaceCacheStore *&store) noexcept {
	delete store;
	store = nullptr;
}

} // namespace boil::world

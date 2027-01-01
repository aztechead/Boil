// Boil Physics Engine — Layer 2 Exact Polyhedral Submerged Volume & Center of Buoyancy
// SPDX-License-Identifier: MIT

#include "L2_geometry/submerged_volume.hpp"

#include <boil/units.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace boil::geom {

namespace {

inline constexpr uint32_t kMaxSubmergedDepth = 16u;
inline constexpr int kCylSegs = 16;
inline constexpr int kCapSegs = 12;

struct Mat3d {
	// Columns c0, c1, c2 of 3x3 linear transform M: x_world = M * u_local + t.
	math::SimdDVec3 c0 = math::SimdDVec3::unit_x();
	math::SimdDVec3 c1 = math::SimdDVec3::unit_y();
	math::SimdDVec3 c2 = math::SimdDVec3::unit_z();

	[[nodiscard]] math::SimdDVec3 mul(const math::SimdDVec3 &v) const noexcept {
		return c0 * v.x() + c1 * v.y() + c2 * v.z();
	}

	[[nodiscard]] math::SimdDVec3 mul_transpose(const math::SimdDVec3 &v) const noexcept {
		return math::SimdDVec3(
			math::SimdDVec3::dot(c0, v),
			math::SimdDVec3::dot(c1, v),
			math::SimdDVec3::dot(c2, v));
	}

	[[nodiscard]] double det() const noexcept {
		return math::SimdDVec3::dot(c0, math::SimdDVec3::cross(c1, c2));
	}

	[[nodiscard]] Mat3d compose_rot(const math::DQuat &q) const noexcept {
		const math::SimdDVec3 r0 = q.rotate(math::SimdDVec3::unit_x());
		const math::SimdDVec3 r1 = q.rotate(math::SimdDVec3::unit_y());
		const math::SimdDVec3 r2 = q.rotate(math::SimdDVec3::unit_z());
		return Mat3d{mul(r0), mul(r1), mul(r2)};
	}

	[[nodiscard]] Mat3d compose_scale(const math::SimdDVec3 &s) const noexcept {
		return Mat3d{c0 * s.x(), c1 * s.y(), c2 * s.z()};
	}

	[[nodiscard]] static Mat3d from_quat(const math::DQuat &q) noexcept {
		return Mat3d{
			q.rotate(math::SimdDVec3::unit_x()),
			q.rotate(math::SimdDVec3::unit_y()),
			q.rotate(math::SimdDVec3::unit_z())};
	}
};

struct SubAccum {
	double total_vol = 0.0;
	double sub_vol = 0.0;
	math::SimdDVec3 cob_times_vol = math::SimdDVec3::zero();
};

// Accumulates clipped tetrahedron volume & first moment around `u_cap` (which lies on the cut plane `s == 0`,
// so the flat water-plane cap polygon contributes exact zero volume and needs no cap triangulation).
void add_clipped_tri(
	const math::SimdDVec3 &u_cap,
	const math::SimdDVec3 &a, double sa,
	const math::SimdDVec3 &b, double sb,
	const math::SimdDVec3 &c, double sc,
	double &io_vol,
	math::SimdDVec3 &io_vc) noexcept {
	auto emit_tet = [&](const math::SimdDVec3 &p0, const math::SimdDVec3 &p1, const math::SimdDVec3 &p2) noexcept {
		const double v = math::SimdDVec3::dot(p0 - u_cap, math::SimdDVec3::cross(p1 - u_cap, p2 - u_cap)) / 6.0;
		io_vol += v;
		io_vc += (u_cap + p0 + p1 + p2) * (0.25 * v);
	};
	const bool ia = (sa <= 0.0), ib = (sb <= 0.0), ic = (sc <= 0.0);
	const int inside = (ia ? 1 : 0) + (ib ? 1 : 0) + (ic ? 1 : 0);
	if (inside == 0) return;
	if (inside == 3) {
		emit_tet(a, b, c);
		return;
	}
	auto lerp_cut = [](const math::SimdDVec3 &p, double sp, const math::SimdDVec3 &q, double sq) noexcept {
		const double denom = sp - sq;
		const double t = (std::abs(denom) > 1.0e-30) ? std::clamp(sp / denom, 0.0, 1.0) : 0.5;
		return p + (q - p) * t;
	};
	if (inside == 1) {
		// Rotate cyclic order so p0 is the sole submerged vertex.
		math::SimdDVec3 p0 = a, p1 = b, p2 = c;
		double s0 = sa, s1 = sb, s2 = sc;
		if (ib) { p0 = b; p1 = c; p2 = a; s0 = sb; s1 = sc; s2 = sa; }
		else if (ic) { p0 = c; p1 = a; p2 = b; s0 = sc; s1 = sa; s2 = sb; }
		const math::SimdDVec3 q01 = lerp_cut(p0, s0, p1, s1);
		const math::SimdDVec3 q02 = lerp_cut(p0, s0, p2, s2);
		emit_tet(p0, q01, q02);
		return;
	}
	// inside == 2: rotate cyclic order so p2 is the sole above-water vertex.
	math::SimdDVec3 p0 = a, p1 = b, p2 = c;
	double s0 = sa, s1 = sb, s2 = sc;
	if (!ia) { p0 = b; p1 = c; p2 = a; s0 = sb; s1 = sc; s2 = sa; }
	else if (!ib) { p0 = c; p1 = a; p2 = b; s0 = sc; s1 = sa; s2 = sb; }
	const math::SimdDVec3 q02 = lerp_cut(p0, s0, p2, s2);
	const math::SimdDVec3 q12 = lerp_cut(p1, s1, p2, s2);
	emit_tet(p0, p1, q12);
	emit_tet(p0, q12, q02);
}

// Local half-space pullback of world plane `dot(M*u + t, n_world) <= d_world`:
// returns normalized local plane `dot(u, n_hat) - d_hat <= 0`, or false if degenerate (zero-volume transform).
[[nodiscard]] bool pullback_plane(
	const Mat3d &m, const math::SimdDVec3 &t,
	const math::SimdDVec3 &n_world, double d_world,
	double &out_abs_det, math::SimdDVec3 &out_n_hat, double &out_d_hat) noexcept {
	out_abs_det = std::abs(m.det());
	if (!std::isfinite(out_abs_det) || out_abs_det <= 1.0e-24) return false;
	const math::SimdDVec3 n_loc = m.mul_transpose(n_world);
	const double n_len = n_loc.length();
	if (!std::isfinite(n_len) || n_len <= 1.0e-24) return false;
	out_n_hat = n_loc / n_len;
	out_d_hat = (d_world - math::SimdDVec3::dot(t, n_world)) / n_len;
	return std::isfinite(out_d_hat);
}

void eval_sphere_local(
	double radius, const math::SimdDVec3 &local_center,
	const Mat3d &m, const math::SimdDVec3 &t,
	const math::SimdDVec3 &n_world, double d_world, SubAccum &acc) noexcept {
	if (!std::isfinite(radius) || radius <= 0.0) return;
	const math::SimdDVec3 tc = t + m.mul(local_center);
	double abs_det = 0.0, d_hat = 0.0;
	math::SimdDVec3 n_hat = math::SimdDVec3::unit_y();
	if (!pullback_plane(m, tc, n_world, d_world, abs_det, n_hat, d_hat)) return;
	const double v_unit = (4.0 / 3.0) * units::kPi * radius * radius * radius;
	const double v_tot = abs_det * v_unit;
	acc.total_vol += v_tot;
	// Cap height h = d_hat + R in [0, 2R].
	const double h = d_hat + radius;
	if (h <= 0.0) return;
	if (h >= 2.0 * radius) {
		acc.sub_vol += v_tot;
		acc.cob_times_vol += tc * v_tot;
		return;
	}
	const double v_sub = abs_det * (units::kPi / 3.0) * h * h * (3.0 * radius - h);
	const double rem = 2.0 * radius - h;
	const double dist_below = (3.0 * rem * rem) / (4.0 * (3.0 * radius - h));
	const math::SimdDVec3 cob_u = n_hat * (-dist_below);
	const math::SimdDVec3 cob_w = m.mul(cob_u) + tc;
	acc.sub_vol += v_sub;
	acc.cob_times_vol += cob_w * v_sub;
}

template <typename TriEmitter>
void eval_closed_polyhedron_local(
	const math::SimdDVec3 *verts, int vert_count,
	double exact_local_vol, const math::SimdDVec3 &exact_local_centroid,
	TriEmitter &&emit_tris,
	const Mat3d &m, const math::SimdDVec3 &t,
	const math::SimdDVec3 &n_world, double d_world, SubAccum &acc) noexcept {
	if (vert_count < 4 || !std::isfinite(exact_local_vol) || exact_local_vol <= 0.0) return;
	double abs_det = 0.0, d_hat = 0.0;
	math::SimdDVec3 n_hat = math::SimdDVec3::unit_y();
	if (!pullback_plane(m, t, n_world, d_world, abs_det, n_hat, d_hat)) return;
	const double v_tot = abs_det * exact_local_vol;
	acc.total_vol += v_tot;

	double min_s = 1.0e300, max_s = -1.0e300;
	int deepest = 0;
	for (int i = 0; i < vert_count; ++i) {
		const double s = math::SimdDVec3::dot(verts[i], n_hat) - d_hat;
		if (s < min_s) { min_s = s; deepest = i; }
		if (s > max_s) { max_s = s; }
	}
	if (min_s >= 0.0) return;
	if (max_s <= 0.0) {
		acc.sub_vol += v_tot;
		acc.cob_times_vol += (m.mul(exact_local_centroid) + t) * v_tot;
		return;
	}
	// Orthogonal projection of deepest vertex onto the cut plane `s == 0` stays local and makes cap volume == 0.
	const math::SimdDVec3 u_cap = verts[deepest] - n_hat * min_s;
	double v_sub_loc = 0.0;
	math::SimdDVec3 vc_loc = math::SimdDVec3::zero();
	emit_tris([&](int i0, int i1, int i2) noexcept {
		const double s0 = math::SimdDVec3::dot(verts[i0], n_hat) - d_hat;
		const double s1 = math::SimdDVec3::dot(verts[i1], n_hat) - d_hat;
		const double s2 = math::SimdDVec3::dot(verts[i2], n_hat) - d_hat;
		add_clipped_tri(u_cap, verts[i0], s0, verts[i1], s1, verts[i2], s2, v_sub_loc, vc_loc);
	});
	if (v_sub_loc <= 0.0 || !std::isfinite(v_sub_loc)) return;
	const double v_clamped = std::min(v_sub_loc, exact_local_vol);
	const math::SimdDVec3 cob_u = vc_loc / v_sub_loc;
	const double v_sub_w = abs_det * v_clamped;
	acc.sub_vol += v_sub_w;
	acc.cob_times_vol += (m.mul(cob_u) + t) * v_sub_w;
}

void eval_box(
	const BoxDesc &b, const Mat3d &m, const math::SimdDVec3 &t,
	const math::SimdDVec3 &n_world, double d_world, SubAccum &acc) noexcept {
	const double hx = static_cast<double>(b.half_extents.x());
	const double hy = static_cast<double>(b.half_extents.y());
	const double hz = static_cast<double>(b.half_extents.z());
	if (!(hx > 0.0 && hy > 0.0 && hz > 0.0)) return;
	const math::SimdDVec3 v[8] = {
		{-hx, -hy, -hz}, {hx, -hy, -hz}, {hx, hy, -hz}, {-hx, hy, -hz},
		{-hx, -hy,  hz}, {hx, -hy,  hz}, {hx, hy,  hz}, {-hx, hy,  hz},
	};
	// Outward CCW triangles for [-hx,hx] x [-hy,hy] x [-hz,hz].
	static constexpr int kBoxTris[12][3] = {
		{0, 2, 1}, {0, 3, 2}, // -Z
		{4, 5, 6}, {4, 6, 7}, // +Z
		{0, 1, 5}, {0, 5, 4}, // -Y
		{3, 7, 6}, {3, 6, 2}, // +Y
		{0, 4, 7}, {0, 7, 3}, // -X
		{1, 2, 6}, {1, 6, 5}, // +X
	};
	eval_closed_polyhedron_local(
		v, 8, 8.0 * hx * hy * hz, math::SimdDVec3::zero(),
		[&](auto &&tri) noexcept {
			for (const auto &f : kBoxTris) tri(f[0], f[1], f[2]);
		},
		m, t, n_world, d_world, acc);
}

void eval_frustum_cylinder(
	double hh, double r_bot, double r_top,
	const Mat3d &m, const math::SimdDVec3 &t,
	const math::SimdDVec3 &n_world, double d_world, SubAccum &acc) noexcept {
	if (!(hh > 0.0) || r_bot < 0.0 || r_top < 0.0 || (r_bot == 0.0 && r_top == 0.0)) return;
	double abs_det = 0.0, d_hat = 0.0;
	math::SimdDVec3 n_hat = math::SimdDVec3::unit_y();
	if (!pullback_plane(m, t, n_world, d_world, abs_det, n_hat, d_hat)) return;
	const double denom_r = r_bot * r_bot + r_bot * r_top + r_top * r_top;
	const double exact_vol = (2.0 * units::kPi / 3.0) * hh * denom_r;
	const double y_c = (denom_r > 0.0) ? (0.5 * hh * (r_top * r_top - r_bot * r_bot) / denom_r) : 0.0;
	// Exact analytical support against smooth frustum prevents dry shapes from clipping expanded 16-gon corners.
	const double rho_h = std::hypot(n_hat.x(), n_hat.z());
	const double s_min = std::min(-hh * n_hat.y() - r_bot * rho_h, hh * n_hat.y() - r_top * rho_h) - d_hat;
	const double s_max = std::max(-hh * n_hat.y() + r_bot * rho_h, hh * n_hat.y() + r_top * rho_h) - d_hat;
	if (s_min >= 0.0) { acc.total_vol += abs_det * exact_vol; return; }
	if (s_max <= 0.0) {
		const double v_tot = abs_det * exact_vol;
		acc.total_vol += v_tot; acc.sub_vol += v_tot;
		acc.cob_times_vol += (m.mul(math::SimdDVec3(0.0, y_c, 0.0)) + t) * v_tot;
		return;
	}
	static const double kPolyScale = std::sqrt(
		(2.0 * units::kPi) / (static_cast<double>(kCylSegs) * std::sin(2.0 * units::kPi / static_cast<double>(kCylSegs))));
	const double rb = r_bot * kPolyScale, rt = r_top * kPolyScale;
	math::SimdDVec3 v[2 * kCylSegs];
	for (int i = 0; i < kCylSegs; ++i) {
		const double a = (2.0 * units::kPi * static_cast<double>(i)) / static_cast<double>(kCylSegs);
		const double ca = std::cos(a), sa = std::sin(a);
		v[i] = math::SimdDVec3(rb * ca, -hh, rb * sa);
		v[kCylSegs + i] = math::SimdDVec3(rt * ca, hh, rt * sa);
	}
	eval_closed_polyhedron_local(
		v, 2 * kCylSegs, exact_vol, math::SimdDVec3(0.0, y_c, 0.0),
		[&](auto &&tri) noexcept {
			for (int i = 0; i < kCylSegs; ++i) {
				const int j = (i + 1) % kCylSegs;
				tri(i, kCylSegs + i, kCylSegs + j);
				tri(i, kCylSegs + j, j);
				if (i > 0 && i < kCylSegs - 1) {
					tri(0, i, i + 1);
					tri(kCylSegs, kCylSegs + i + 1, kCylSegs + i);
				}
			}
		},
		m, t, n_world, d_world, acc);
}

void eval_tapered_capsule(
	double hh, double r_top, double r_bot,
	const Mat3d &m, const math::SimdDVec3 &t,
	const math::SimdDVec3 &n_world, double d_world, SubAccum &acc) noexcept {
	if (hh < 0.0 || r_top <= 0.0 || r_bot <= 0.0) return;
	const double span = 2.0 * hh;
	if (std::abs(r_top - r_bot) >= span) {
		if (r_top >= r_bot) eval_sphere_local(r_top, math::SimdDVec3(0.0, hh, 0.0), m, t, n_world, d_world, acc);
		else eval_sphere_local(r_bot, math::SimdDVec3(0.0, -hh, 0.0), m, t, n_world, d_world, acc);
		return;
	}
	double abs_det = 0.0, d_hat = 0.0;
	math::SimdDVec3 n_hat = math::SimdDVec3::unit_y();
	if (!pullback_plane(m, t, n_world, d_world, abs_det, n_hat, d_hat)) return;
	const double sin_a = (span > 1.0e-12) ? ((r_bot - r_top) / span) : 0.0;
	const double cos_a = std::sqrt(std::max(0.0, 1.0 - sin_a * sin_a));
	const double y_be = -hh + r_bot * sin_a, rho_be = r_bot * cos_a;
	const double y_te =  hh + r_top * sin_a, rho_te = r_top * cos_a;

	// Exact analytical volume & centroid = bottom cap + tangent frustum + top cap.
	const double h_b = r_bot * (1.0 + sin_a), h_t = r_top * (1.0 - sin_a);
	const double v_b = (units::kPi / 3.0) * h_b * h_b * (3.0 * r_bot - h_b);
	const double df_r = rho_be * rho_be + rho_be * rho_te + rho_te * rho_te;
	const double v_f = (units::kPi / 3.0) * (y_te - y_be) * df_r;
	const double v_t = (units::kPi / 3.0) * h_t * h_t * (3.0 * r_top - h_t);
	const double exact_vol = v_b + v_f + v_t;
	const double y_cb = -hh - (3.0 * (2.0 * r_bot - h_b) * (2.0 * r_bot - h_b)) / (4.0 * std::max(3.0 * r_bot - h_b, 1.0e-18));
	const double y_ct =  hh + (3.0 * (2.0 * r_top - h_t) * (2.0 * r_top - h_t)) / (4.0 * std::max(3.0 * r_top - h_t, 1.0e-18));
	const double y_cf = (df_r > 0.0) ? (y_be + 0.25 * (y_te - y_be) * (rho_be * rho_be + 2.0 * rho_be * rho_te + 3.0 * rho_te * rho_te) / df_r) : 0.0;
	const math::SimdDVec3 c_exact(0.0, (exact_vol > 0.0) ? ((v_b * y_cb + v_f * y_cf + v_t * y_ct) / exact_vol) : 0.0, 0.0);

	// Exact analytical support against smooth tapered capsule prevents dry shapes from clipping rescaled mesh.
	const double s_min = std::min(-hh * n_hat.y() - r_bot, hh * n_hat.y() - r_top) - d_hat;
	const double s_max = std::max(-hh * n_hat.y() + r_bot, hh * n_hat.y() + r_top) - d_hat;
	if (s_min >= 0.0) { acc.total_vol += abs_det * exact_vol; return; }
	if (s_max <= 0.0) {
		const double v_tot = abs_det * exact_vol;
		acc.total_vol += v_tot; acc.sub_vol += v_tot;
		acc.cob_times_vol += (m.mul(c_exact) + t) * v_tot;
		return;
	}

	const double phi_b = 0.5 * (-0.5 * units::kPi + std::asin(sin_a));
	const double phi_t = 0.5 * ( 0.5 * units::kPi + std::asin(sin_a));
	const double y_bm = -hh + r_bot * std::sin(phi_b), rho_bm = r_bot * std::cos(phi_b);
	const double y_tm =  hh + r_top * std::sin(phi_t), rho_tm = r_top * std::cos(phi_t);

	math::SimdDVec3 raw[4 * kCapSegs + 2];
	raw[0] = math::SimdDVec3(0.0, -hh - r_bot, 0.0);
	raw[4 * kCapSegs + 1] = math::SimdDVec3(0.0, hh + r_top, 0.0);
	for (int i = 0; i < kCapSegs; ++i) {
		const double a = (2.0 * units::kPi * static_cast<double>(i)) / static_cast<double>(kCapSegs);
		const double ca = std::cos(a), sa = std::sin(a);
		raw[1 + i] = math::SimdDVec3(rho_bm * ca, y_bm, rho_bm * sa);
		raw[1 + kCapSegs + i] = math::SimdDVec3(rho_be * ca, y_be, rho_be * sa);
		raw[1 + 2 * kCapSegs + i] = math::SimdDVec3(rho_te * ca, y_te, rho_te * sa);
		raw[1 + 3 * kCapSegs + i] = math::SimdDVec3(rho_tm * ca, y_tm, rho_tm * sa);
	}
	auto emit_cap_tris = [&](auto &&tri) noexcept {
		for (int i = 0; i < kCapSegs; ++i) {
			const int j = (i + 1) % kCapSegs;
			const int bm0 = 1 + i, bm1 = 1 + j;
			const int be0 = 1 + kCapSegs + i, be1 = 1 + kCapSegs + j;
			const int te0 = 1 + 2 * kCapSegs + i, te1 = 1 + 2 * kCapSegs + j;
			const int tm0 = 1 + 3 * kCapSegs + i, tm1 = 1 + 3 * kCapSegs + j;
			tri(0, bm0, bm1);
			tri(bm0, be0, be1); tri(bm0, be1, bm1);
			tri(be0, te0, te1); tri(be0, te1, be1);
			tri(te0, tm0, tm1); tri(te0, tm1, te1);
			tri(4 * kCapSegs + 1, tm1, tm0);
		}
	};

	double poly_vol = 0.0;
	math::SimdDVec3 poly_vc = math::SimdDVec3::zero();
	emit_cap_tris([&](int i0, int i1, int i2) noexcept {
		const double v = math::SimdDVec3::dot(raw[i0], math::SimdDVec3::cross(raw[i1], raw[i2])) / 6.0;
		poly_vol += v;
		poly_vc += (raw[i0] + raw[i1] + raw[i2]) * (0.25 * v);
	});
	if (poly_vol <= 0.0) return;
	const math::SimdDVec3 c_poly = poly_vc / poly_vol;
	const double k_scale = std::cbrt(exact_vol / poly_vol);
	for (auto &pt : raw) pt = c_exact + (pt - c_poly) * k_scale;

	eval_closed_polyhedron_local(raw, 4 * kCapSegs + 2, exact_vol, c_exact, emit_cap_tris, m, t, n_world, d_world, acc);
}

void eval_convex_hull(
	const ConvexHull &hull, const Mat3d &m, const math::SimdDVec3 &t,
	const math::SimdDVec3 &n_world, double d_world, SubAccum &acc) noexcept {
	if (!hull.valid()) return;
	const double exact_vol = static_cast<double>(hull.volume());
	if (!(exact_vol > 0.0)) return;
	double abs_det = 0.0, d_hat = 0.0;
	math::SimdDVec3 n_hat = math::SimdDVec3::unit_y();
	if (!pullback_plane(m, t, n_world, d_world, abs_det, n_hat, d_hat)) return;
	const double v_tot = abs_det * exact_vol;
	acc.total_vol += v_tot;

	const auto verts = hull.vertices();
	const auto faces = hull.faces();
	const auto fverts = hull.face_vertices();
	double min_s = 1.0e300, max_s = -1.0e300;
	uint32_t deepest = 0u;
	for (uint32_t i = 0u; i < static_cast<uint32_t>(verts.size()); ++i) {
		const double s = math::SimdDVec3::dot(math::SimdDVec3::from_vec3f(verts[i]), n_hat) - d_hat;
		if (s < min_s) { min_s = s; deepest = i; }
		if (s > max_s) { max_s = s; }
	}
	if (min_s >= 0.0) return;
	if (max_s <= 0.0) {
		acc.sub_vol += v_tot;
		acc.cob_times_vol += (m.mul(math::SimdDVec3::from_vec3f(hull.centroid())) + t) * v_tot;
		return;
	}
	const math::SimdDVec3 u_cap = math::SimdDVec3::from_vec3f(verts[deepest]) - n_hat * min_s;
	double v_sub_loc = 0.0;
	math::SimdDVec3 vc_loc = math::SimdDVec3::zero();
	for (const ConvexHull::Face &f : faces) {
		if (f.vertex_count < 3u || f.first_index + f.vertex_count > fverts.size()) continue;
		const math::SimdDVec3 p0 = math::SimdDVec3::from_vec3f(verts[fverts[f.first_index]]);
		const double s0 = math::SimdDVec3::dot(p0, n_hat) - d_hat;
		for (uint32_t k = 1u; k + 1u < f.vertex_count; ++k) {
			const math::SimdDVec3 p1 = math::SimdDVec3::from_vec3f(verts[fverts[f.first_index + k]]);
			const math::SimdDVec3 p2 = math::SimdDVec3::from_vec3f(verts[fverts[f.first_index + k + 1u]]);
			const double s1 = math::SimdDVec3::dot(p1, n_hat) - d_hat;
			const double s2 = math::SimdDVec3::dot(p2, n_hat) - d_hat;
			add_clipped_tri(u_cap, p0, s0, p1, s1, p2, s2, v_sub_loc, vc_loc);
		}
	}
	if (v_sub_loc <= 0.0 || !std::isfinite(v_sub_loc)) return;
	const double v_clamped = std::min(v_sub_loc, exact_vol);
	const math::SimdDVec3 cob_u = vc_loc / v_sub_loc;
	const double v_sub_w = abs_det * v_clamped;
	acc.sub_vol += v_sub_w;
	acc.cob_times_vol += (m.mul(cob_u) + t) * v_sub_w;
}

void eval_shape_recursive(
	const ShapeStore &shapes, ShapeHandle h,
	const Mat3d &m, const math::SimdDVec3 &t,
	const math::SimdDVec3 &n_world, double d_world,
	uint32_t depth, SubAccum &acc) noexcept {
	if (depth > kMaxSubmergedDepth) return;
	const ShapeRecord *rec = shapes.find(h);
	if (rec == nullptr) return;
	switch (rec->kind) {
	case ShapeKind::Sphere:
		eval_sphere_local(static_cast<double>(rec->primitive.data.sphere.radius), math::SimdDVec3::zero(), m, t, n_world, d_world, acc);
		return;
	case ShapeKind::Box:
		eval_box(rec->primitive.data.box, m, t, n_world, d_world, acc);
		return;
	case ShapeKind::Cylinder: {
		const CylinderDesc &c = rec->primitive.data.cylinder;
		eval_frustum_cylinder(static_cast<double>(c.half_height), static_cast<double>(c.radius), static_cast<double>(c.radius), m, t, n_world, d_world, acc);
		return;
	}
	case ShapeKind::TaperedCylinder: {
		const TaperedCylinderDesc &c = rec->primitive.data.tapered_cylinder;
		eval_frustum_cylinder(static_cast<double>(c.half_height), static_cast<double>(c.bottom_radius), static_cast<double>(c.top_radius), m, t, n_world, d_world, acc);
		return;
	}
	case ShapeKind::Capsule: {
		const CapsuleDesc &c = rec->primitive.data.capsule;
		eval_tapered_capsule(static_cast<double>(c.half_height), static_cast<double>(c.radius), static_cast<double>(c.radius), m, t, n_world, d_world, acc);
		return;
	}
	case ShapeKind::TaperedCapsule: {
		const TaperedCapsuleDesc &c = rec->primitive.data.tapered_capsule;
		eval_tapered_capsule(static_cast<double>(c.half_height), static_cast<double>(c.top_radius), static_cast<double>(c.bottom_radius), m, t, n_world, d_world, acc);
		return;
	}
	case ShapeKind::ConvexHull:
		if (const ConvexHull *hull = shapes.hull(rec->payload_index); hull != nullptr) {
			eval_convex_hull(*hull, m, t, n_world, d_world, acc);
		}
		return;
	case ShapeKind::Scaled: {
		const math::SimdDVec3 sc = math::SimdDVec3::from_vec3f(rec->decorator.scale);
		eval_shape_recursive(shapes, rec->decorator.child, m.compose_scale(sc), t, n_world, d_world, depth + 1u, acc);
		return;
	}
	case ShapeKind::Transformed: {
		const math::DQuat qr = math::DQuat::from_quat_f32(rec->decorator.rotation).normalized();
		const math::SimdDVec3 tr = math::SimdDVec3::from_vec3f(rec->decorator.translation);
		eval_shape_recursive(shapes, rec->decorator.child, m.compose_rot(qr), t + m.mul(tr), n_world, d_world, depth + 1u, acc);
		return;
	}
	case ShapeKind::OffsetCom: {
		const math::SimdDVec3 off = math::SimdDVec3::from_vec3f(rec->decorator.com_offset);
		eval_shape_recursive(shapes, rec->decorator.child, m, t - m.mul(off), n_world, d_world, depth + 1u, acc);
		return;
	}
	case ShapeKind::Compound: {
		const CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr) return;
		const auto children = comp->children();
		for (uint32_t i = 0u; i < static_cast<uint32_t>(children.size()); ++i) {
			if (!comp->is_child_enabled(i)) continue;
			const CompoundChild &ch = children[i];
			const math::DQuat qr = math::DQuat::from_quat_f32(ch.rot).normalized();
			const math::SimdDVec3 sc = math::SimdDVec3::from_vec3f(ch.scale);
			const math::SimdDVec3 pos = math::SimdDVec3::from_vec3f(ch.pos);
			eval_shape_recursive(shapes, ch.shape, m.compose_rot(qr).compose_scale(sc), t + m.mul(pos), n_world, d_world, depth + 1u, acc);
		}
		return;
	}
	default:
		return;
	}
}

} // namespace

SubmergedVolumeResult compute_shape_submerged_volume(
	const ShapeStore &shapes,
	ShapeHandle shape,
	const math::DQuat &shape_rotation,
	const math::SimdDVec3 &surface_point_rel,
	const math::SimdDVec3 &surface_normal_unit) noexcept {
	SubmergedVolumeResult out{};
	if (!shape.is_valid() || !surface_point_rel.is_finite() || !surface_normal_unit.is_finite()) return out;
	const double n_len = surface_normal_unit.length();
	if (!std::isfinite(n_len) || n_len <= 1.0e-12) return out;
	const math::SimdDVec3 n = surface_normal_unit / n_len;
	const double d_world = math::SimdDVec3::dot(surface_point_rel, n);
	if (!std::isfinite(d_world)) return out;
	const Mat3d m0 = Mat3d::from_quat(shape_rotation.normalized());
	SubAccum acc{};
	eval_shape_recursive(shapes, shape, m0, math::SimdDVec3::zero(), n, d_world, 0u, acc);
	out.total_volume_m3 = std::max(0.0, acc.total_vol);
	out.submerged_volume_m3 = std::clamp(acc.sub_vol, 0.0, out.total_volume_m3);
	out.cob_rel = (acc.sub_vol > 1.0e-18 && acc.cob_times_vol.is_finite())
		? (acc.cob_times_vol / acc.sub_vol) : math::SimdDVec3::zero();
	return out;
}

} // namespace boil::geom

// Boil Physics Engine — Layer 4 Analytic Swept CCD Fast Paths (OBB, Thin-Wall & Dispatch)
// SPDX-License-Identifier: MIT

#include "L4_spatial/swept_ccd_analytic.hpp"

#include <algorithm>
#include <cmath>

namespace boil::spatial::ccd_analytic {
namespace {

using geom::SupportFn;
using math::SimdDVec3;
using math::SimdVec3;

[[nodiscard]] inline bool is_uniform_tf_scale(const math::SimdMat44 &tf, float &out_scale) noexcept {
	const SimdVec3 c0(tf.c[0]), c1(tf.c[1]), c2(tf.c[2]);
	const float l0 = c0.length(), l1 = c1.length(), l2 = c2.length();
	const float mx = std::max(l0, std::max(l1, l2));
	if (mx <= 1.0e-9f || std::abs(l0 - l1) > 1.0e-4f * mx || std::abs(l0 - l2) > 1.0e-4f * mx) return false;
	if (std::abs(SimdVec3::dot(c0, c1)) > 1.0e-4f * l0 * l1 ||
	    std::abs(SimdVec3::dot(c0, c2)) > 1.0e-4f * l0 * l2 ||
	    std::abs(SimdVec3::dot(c1, c2)) > 1.0e-4f * l1 * l2) return false;
	out_scale = l0;
	return true;
}

[[nodiscard]] inline bool try_extract_core_radius(const AffineSupport &sup, float &out_world_r) noexcept {
	out_world_r = 0.0f;
	if (sup.prim == nullptr || sup.hull != nullptr) return false;
	float r_loc = 0.0f;
	SimdVec3 dummy;
	if (!support_point_core(*sup.prim, SimdVec3::unit_x(), dummy, r_loc) || r_loc <= 0.0f) return false;
	float sc = 1.0f;
	if (!is_uniform_tf_scale(sup.tf, sc)) return false;
	out_world_r = r_loc * sc;
	return true;
}

/// Exact 10-20 FLOP thin-wall / large-face separating-plane witness test.
/// Returns true when the test decided either a guaranteed MISS or an exact HIT (`out`).
[[nodiscard]] bool try_thin_wall_obb_f64(
	SimdDVec3 ca, const SimdDVec3 ua[3], SimdDVec3 ha, double rb_a, SimdDVec3 disp,
	SimdDVec3 box_c, const SimdDVec3 box_u[3], SimdDVec3 box_he, double rb_b,
	double max_t, LocalSweepHit &out) noexcept {
	const int k = thin_wall_axis(box_he);
	if (k < 0) return false;
	const double rel_k = SimdDVec3::dot(ca - box_c, box_u[k]);
	const double s = (rel_k >= 0.0) ? 1.0 : -1.0;
	const SimdDVec3 n_b = box_u[k] * s;
	const double d0 = SimdDVec3::dot(ua[0], n_b), d1 = SimdDVec3::dot(ua[1], n_b), d2 = SimdDVec3::dot(ua[2], n_b);
	const double r_sup = std::abs(d0) * ha.x() + std::abs(d1) * ha.y() + std::abs(d2) * ha.z() + rb_a;
	const double h_arr[3] = {box_he.x(), box_he.y(), box_he.z()};
	const double gap = s * rel_k - (h_arr[k] + rb_b) - r_sup;
	if (gap <= 0.0) return false;
	const double vn = SimdDVec3::dot(disp, n_b);
	if (vn >= -kDirEps) { out = {}; return true; }
	const double t_face = gap / (-vn);
	if (t_face > max_t) { out = {}; return true; }
	const SimdDVec3 sup_off = ua[0] * (d0 <= 0.0 ? ha.x() : -ha.x())
		+ ua[1] * (d1 <= 0.0 ? ha.y() : -ha.y())
		+ ua[2] * (d2 <= 0.0 ? ha.z() : -ha.z())
		- n_b * rb_a;
	const SimdDVec3 p_sup = ca + disp * t_face + sup_off;
	const SimdDVec3 dp = p_sup - box_c;
	const int u = (k + 1) % 3, v = (k + 2) % 3;
	if (std::abs(SimdDVec3::dot(dp, box_u[u])) <= h_arr[u] &&
	    std::abs(SimdDVec3::dot(dp, box_u[v])) <= h_arr[v]) {
		out = LocalSweepHit{true, false, t_face, SubShapeId::empty(), SubShapeId::empty(), p_sup, -n_b};
		return true;
	}
	return false;
}

[[nodiscard]] bool try_thin_wall_capsule_f64(
	SimdDVec3 c0, SimdDVec3 c1, double ra, SimdDVec3 disp,
	SimdDVec3 box_c, const SimdDVec3 box_u[3], SimdDVec3 box_he, double rb_b,
	double max_t, LocalSweepHit &out) noexcept {
	const int k = thin_wall_axis(box_he);
	if (k < 0) return false;
	const SimdDVec3 cm = (c0 + c1) * 0.5, hs = (c1 - c0) * 0.5;
	const double rel_k = SimdDVec3::dot(cm - box_c, box_u[k]);
	const double s = (rel_k >= 0.0) ? 1.0 : -1.0;
	const SimdDVec3 n_b = box_u[k] * s;
	const double ds = SimdDVec3::dot(hs, n_b);
	const double h_arr[3] = {box_he.x(), box_he.y(), box_he.z()};
	const double gap = s * rel_k - (h_arr[k] + rb_b) - (std::abs(ds) + ra);
	if (gap <= 0.0) return false;
	const double vn = SimdDVec3::dot(disp, n_b);
	if (vn >= -kDirEps) { out = {}; return true; }
	const double t_face = gap / (-vn);
	if (t_face > max_t) { out = {}; return true; }
	const SimdDVec3 ep = (ds <= 0.0) ? c1 : c0;
	const SimdDVec3 p_sup = ep + disp * t_face - n_b * ra;
	const SimdDVec3 dp = p_sup - box_c;
	const int u = (k + 1) % 3, v = (k + 2) % 3;
	if (std::abs(SimdDVec3::dot(dp, box_u[u])) <= h_arr[u] &&
	    std::abs(SimdDVec3::dot(dp, box_u[v])) <= h_arr[v]) {
		out = LocalSweepHit{true, false, t_face, SubShapeId::empty(), SubShapeId::empty(), p_sup, -n_b};
		return true;
	}
	return false;
}

/// Global separating-plane optimality certificate for a candidate rounded-box hit `(t_cand, n_cand)`.
/// Proves `t_cand` is the exact earliest TOI across all faces, edges, and corners of both rounded boxes.
[[nodiscard]] bool certify_rounded_obb_hit(
	SimdDVec3 ca, const SimdDVec3 ua[3], const double ha[3], double rb_a, SimdDVec3 disp,
	SimdDVec3 cb, const SimdDVec3 ub[3], const double hb[3], double rb_b,
	double max_t, const LocalSweepHit &cand) noexcept {
	if (!cand.hit || cand.initial_overlap || cand.toi <= 0.0 || cand.toi > max_t) return false;
	const SimdDVec3 n = cand.normal.normalized_or(SimdDVec3::zero());
	if (n.length_sq() <= 0.5) return false;
	const double vn = SimdDVec3::dot(disp, n);
	if (vn <= kDirEps) return false;
	const double ext_a = std::abs(SimdDVec3::dot(ua[0], n)) * ha[0]
		+ std::abs(SimdDVec3::dot(ua[1], n)) * ha[1]
		+ std::abs(SimdDVec3::dot(ua[2], n)) * ha[2] + rb_a;
	const double ext_b = std::abs(SimdDVec3::dot(ub[0], n)) * hb[0]
		+ std::abs(SimdDVec3::dot(ub[1], n)) * hb[1]
		+ std::abs(SimdDVec3::dot(ub[2], n)) * hb[2] + rb_b;
	const double gap0 = SimdDVec3::dot(cb - ca, n) - (ext_a + ext_b);
	if (gap0 < 0.0) return false;
	const double t_lb = gap0 / vn;
	return std::abs(cand.toi - t_lb) <= 1.0e-8 * std::max(1.0, cand.toi);
}

/// Fast local-frame SAT pre-reject for capsule segment `p0 -> p0 + s` against AABB `[-h, h]` inflated by `R`.
[[nodiscard]] bool capsule_aabb_sat_reject_local(
	const double p0[3], const double s[3], const double d[3], const double h[3],
	double R, double max_t, double &out_t_enter) noexcept {
	const double pm[3] = {p0[0] + 0.5 * s[0], p0[1] + 0.5 * s[1], p0[2] + 0.5 * s[2]};
	const double hs[3] = {0.5 * s[0], 0.5 * s[1], 0.5 * s[2]};
	double t_enter = 0.0, t_exit = max_t;
	const auto test = [&](double p, double v, double r_sum) noexcept -> bool {
		if (std::abs(v) <= kDirEps) return std::abs(p) <= r_sum;
		if ((p > r_sum && v >= 0.0) || (p < -r_sum && v <= 0.0)) return false;
		double t0 = (-r_sum - p) / v, t1 = (r_sum - p) / v;
		if (t0 > t1) std::swap(t0, t1);
		if (t0 > t_enter) t_enter = t0;
		if (t1 < t_exit) t_exit = t1;
		return t_enter <= t_exit;
	};
	for (int i = 0; i < 3; ++i) {
		if (!test(pm[i], d[i], h[i] + std::abs(hs[i]) + R)) return false;
	}
	const double s_sq = hs[0] * hs[0] + hs[1] * hs[1] + hs[2] * hs[2];
	if (s_sq > 1.0e-24) {
		const double s_len = std::sqrt(s_sq);
		if (!test(pm[0] * hs[0] + pm[1] * hs[1] + pm[2] * hs[2],
		          d[0] * hs[0] + d[1] * hs[1] + d[2] * hs[2],
		          h[0] * std::abs(hs[0]) + h[1] * std::abs(hs[1]) + h[2] * std::abs(hs[2]) + s_sq + R * s_len)) {
			return false;
		}
		for (int i = 0; i < 3; ++i) {
			const int u = (i + 1) % 3, v = (i + 2) % 3;
			const double l_sq = hs[u] * hs[u] + hs[v] * hs[v];
			if (l_sq < 1.0e-18) continue;
			const double p = pm[v] * hs[u] - pm[u] * hs[v];
			const double vel = d[v] * hs[u] - d[u] * hs[v];
			const double r_sum = h[u] * std::abs(hs[v]) + h[v] * std::abs(hs[u]) + R * std::sqrt(l_sq);
			if (!test(p, vel, r_sum)) return false;
		}
	}
	out_t_enter = t_enter;
	return true;
}

} // namespace

bool sweep_capsule_obb_f64(
	SimdDVec3 c0, SimdDVec3 c1, double ra, SimdDVec3 disp,
	SimdDVec3 box_c, const SimdDVec3 box_u[3], SimdDVec3 box_he, double rb_box,
	double max_t, LocalSweepHit &out) noexcept {
	out = {};
	if (try_thin_wall_capsule_f64(c0, c1, ra, disp, box_c, box_u, box_he, rb_box, max_t, out)) return true;
	const SimdDVec3 r0 = c0 - box_c, r1 = c1 - box_c;
	const double p0[3] = {SimdDVec3::dot(r0, box_u[0]), SimdDVec3::dot(r0, box_u[1]), SimdDVec3::dot(r0, box_u[2])};
	const double s[3] = {SimdDVec3::dot(r1, box_u[0]) - p0[0], SimdDVec3::dot(r1, box_u[1]) - p0[1], SimdDVec3::dot(r1, box_u[2]) - p0[2]};
	const double d[3] = {SimdDVec3::dot(disp, box_u[0]), SimdDVec3::dot(disp, box_u[1]), SimdDVec3::dot(disp, box_u[2])};
	const double h[3] = {box_he.x(), box_he.y(), box_he.z()};
	const double s_sq = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
	if (s_sq <= 1.0e-24) {
		out = sweep_sphere_aabb_local_f64(p0, d, h, ra, rb_box, max_t, box_c, box_u);
		return true;
	}
	const double R = ra + rb_box;
	double sat_t_enter = 0.0;
	if (!capsule_aabb_sat_reject_local(p0, s, d, h, R, max_t, sat_t_enter)) return true;
	const SimdDVec3 p0v(p0[0], p0[1], p0[2]), sv(s[0], s[1], s[2]);
	// Only run expensive piecewise t=0 overlap check when SAT could not prove strict t=0 separation.
	if (sat_t_enter <= 0.0) {
		const double r_pad = R + 1.0e-6, r_pad_sq = r_pad * r_pad;
		double te = 0.0, tx = 0.0;
		const SimdDVec3 pad = box_he + SimdDVec3::splat(r_pad);
		if (ray_slab_d(p0v, sv, -pad, pad, 1.0, te, tx)) {
			double bp[8] = {0.0, 1.0};
			int nb = 2;
			for (int k = 0; k < 3; ++k) {
				if (std::abs(s[k]) > kDirEps) {
					for (int sg = -1; sg <= 1; sg += 2) {
						const double u = (sg * h[k] - p0[k]) / s[k];
						if (u > 0.0 && u < 1.0) bp[nb++] = u;
					}
				}
			}
			std::sort(bp, bp + nb);
			for (int i = 0; i + 1 < nb; ++i) {
				if (bp[i + 1] <= bp[i]) continue;
				const double um = 0.5 * (bp[i] + bp[i + 1]);
				double qa = 0.0, qb = 0.0, d2 = 0.0;
				for (int k = 0; k < 3; ++k) {
					const double pm = p0[k] + s[k] * um;
					if (pm < -h[k] || pm > h[k]) {
						qa += s[k] * s[k];
						qb += (p0[k] - ((pm < -h[k]) ? -h[k] : h[k])) * s[k];
					}
				}
				const double u_opt = (qa > kDirEps) ? std::clamp(-qb / qa, bp[i], bp[i + 1]) : bp[i];
				for (int k = 0; k < 3; ++k) {
					const double pk = p0[k] + s[k] * u_opt, e = pk - std::clamp(pk, -h[k], h[k]);
					d2 += e * e;
				}
				if (d2 <= r_pad_sq) return false;
			}
		}
	}
	const auto to_w = [&](double x, double y, double z) noexcept {
		return (box_u[0] * x + box_u[1] * y + box_u[2] * z).normalized_or(SimdDVec3::unit_y());
	};
	const auto pt_w = [&](double x, double y, double z) noexcept {
		return box_c + box_u[0] * x + box_u[1] * y + box_u[2] * z;
	};
	const double p1[3] = {p0[0] + s[0], p0[1] + s[1], p0[2] + s[2]};
	LocalSweepHit dummy;
	double best_t = max_t;
	(void)consider_hit(out, dummy, best_t, sweep_sphere_aabb_local_f64(p0, d, h, ra, rb_box, best_t, box_c, box_u));
	(void)consider_hit(out, dummy, best_t, sweep_sphere_aabb_local_f64(p1, d, h, ra, rb_box, best_t, box_c, box_u));
	for (int k = 0; k < 3; ++k) {
		const int u = (k + 1) % 3, v = (k + 2) % 3;
		const double n_sq = s[u] * s[u] + s[v] * s[v];
		if (n_sq <= 1.0e-18) continue;
		const double inv_n = 1.0 / std::sqrt(n_sq), nu_u = s[v] * inv_n, nu_v = -s[u] * inv_n;
		const double vn = d[u] * nu_u + d[v] * nu_v;
		for (int su = -1; su <= 1; su += 2) {
			for (int sv_s = -1; sv_s <= 1; sv_s += 2) {
				const double eu = su * h[u], ev = sv_s * h[v];
				const double d0 = (p0[u] - eu) * nu_u + (p0[v] - ev) * nu_v, sgn = (d0 >= 0.0) ? 1.0 : -1.0;
				if (sgn * d0 <= R || sgn * vn >= -kDirEps) continue;
				const double t = (sgn * R - d0) / vn;
				if (t < 0.0 || (out.hit ? (t >= best_t) : (t > best_t))) continue;
				const double q0_u = p0[u] + d[u] * t - eu, q0_v = p0[v] + d[v] * t - ev;
				const double alpha = -(q0_u * s[u] + q0_v * s[v]) / n_sq;
				const double beta = p0[k] + d[k] * t + alpha * s[k];
				if (alpha < 0.0 || alpha > 1.0 || std::abs(beta) > h[k]) continue;
				double nl[3] = {0.0, 0.0, 0.0};
				nl[u] = -sgn * nu_u; nl[v] = -sgn * nu_v;
				best_t = t;
				out = LocalSweepHit{true, false, t, SubShapeId::empty(), SubShapeId::empty(),
					pt_w(p0[0] + d[0] * t + alpha * s[0] + nl[0] * ra,
					     p0[1] + d[1] * t + alpha * s[1] + nl[1] * ra,
					     p0[2] + d[2] * t + alpha * s[2] + nl[2] * ra),
					to_w(nl[0], nl[1], nl[2])};
			}
		}
	}
	if (R > 1.0e-12) {
		const SimdDVec3 dv(d[0], d[1], d[2]), s_hat = sv / std::sqrt(s_sq);
		const SimdDVec3 d_perp = dv - s_hat * SimdDVec3::dot(dv, s_hat);
		const double R2 = R * R, a_cyl = d_perp.length_sq();
		if (a_cyl > kDirEps) {
			for (int sx = -1; sx <= 1; sx += 2) {
				for (int sy = -1; sy <= 1; sy += 2) {
					for (int sz = -1; sz <= 1; sz += 2) {
						const SimdDVec3 corner(sx * h[0], sy * h[1], sz * h[2]), oc = p0v - corner;
						const SimdDVec3 oc_perp = oc - s_hat * SimdDVec3::dot(oc, s_hat);
						const double b_cyl = SimdDVec3::dot(oc_perp, d_perp), c_cyl = oc_perp.length_sq() - R2;
						if (b_cyl >= 0.0 || c_cyl <= 0.0) continue;
						double t = 0.0;
						if (!solve_quad_citardauq(a_cyl, b_cyl, c_cyl, best_t, t) || (out.hit && t >= best_t)) continue;
						const SimdDVec3 pt_t = p0v + dv * t;
						const double alpha = SimdDVec3::dot(corner - pt_t, sv) / s_sq;
						if (alpha < 0.0 || alpha > 1.0) continue;
						const SimdDVec3 n_loc = (corner - (pt_t + sv * alpha)) / R, cp_l = pt_t + sv * alpha + n_loc * ra;
						best_t = t;
						out = LocalSweepHit{true, false, t, SubShapeId::empty(), SubShapeId::empty(),
							pt_w(cp_l.x(), cp_l.y(), cp_l.z()), to_w(n_loc.x(), n_loc.y(), n_loc.z())};
					}
				}
			}
		}
	}
	return true;
}

bool obb_sat_sweep_f64(
	SimdDVec3 ca, const SimdDVec3 ua[3], SimdDVec3 ha_v, SimdDVec3 disp,
	SimdDVec3 cb, const SimdDVec3 ub[3], SimdDVec3 hb_v, double max_t, bool exact_hit,
	LocalSweepHit &out, double rb_a, double rb_b, bool *out_resolved, double *out_t_enter) noexcept {
	if (out_resolved != nullptr) *out_resolved = false;
	if (out_t_enter != nullptr) *out_t_enter = 0.0;
	const SimdDVec3 rel = ca - cb;
	const double ha[3] = {ha_v.x(), ha_v.y(), ha_v.z()}, hb[3] = {hb_v.x(), hb_v.y(), hb_v.z()};
	const double r_sph = rb_a + rb_b;
	double R[3][3], abs_r[3][3], ta[3], da[3];
	double t_enter = 0.0, t_exit = max_t, best_v = 1.0, min_pen = 1.0e30, raw_pen = 1.0e30;
	bool has_enter = false;
	int best_kind = -1, best_ei = -1, best_ej = -1, ov_kind = -1, ov_ei = -1, ov_ej = -1;
	const auto test = [&](double p, double v, double r_sum, double l_sq, double bias, int kind, int ei, int ej) noexcept -> bool {
		if (std::abs(v) <= kDirEps) {
			if (std::abs(p) > r_sum) return false;
		} else {
			if ((p > r_sum && v >= 0.0) || (p < -r_sum && v <= 0.0)) return false;
			double t0 = (-r_sum - p) / v, t1 = (r_sum - p) / v;
			if (t0 > t1) std::swap(t0, t1);
			if (t0 > t_enter) { t_enter = t0; has_enter = true; best_v = v; best_kind = kind; best_ei = ei; best_ej = ej; }
			if (t1 < t_exit) t_exit = t1;
			if (t_enter > t_exit) return false;
		}
		if (exact_hit && !has_enter) {
			const double rp = (r_sum - std::abs(p)) * ((l_sq == 1.0) ? 1.0 : (1.0 / std::sqrt(l_sq)));
			const double bp = rp * bias;
			if (bp < min_pen) { min_pen = bp; raw_pen = rp; ov_kind = kind; ov_ei = ei; ov_ej = ej; }
		}
		return true;
	};
	// Stage 1: evaluate A's 3 axes lazily before touching B's axes or cross axes.
	for (int i = 0; i < 3; ++i) {
		ta[i] = SimdDVec3::dot(rel, ua[i]);
		da[i] = SimdDVec3::dot(disp, ua[i]);
		for (int j = 0; j < 3; ++j) {
			R[i][j] = SimdDVec3::dot(ua[i], ub[j]);
			abs_r[i][j] = std::abs(R[i][j]);
		}
		if (!test(ta[i], da[i], ha[i] + hb[0] * abs_r[i][0] + hb[1] * abs_r[i][1] + hb[2] * abs_r[i][2] + r_sph, 1.0, 1.0, i, -1, -1)) {
			return false;
		}
	}
	// Stage 2: evaluate B's 3 axes algebraically via R (zero extra dot products against rel/disp).
	for (int j = 0; j < 3; ++j) {
		const double tb = ta[0] * R[0][j] + ta[1] * R[1][j] + ta[2] * R[2][j];
		const double db = da[0] * R[0][j] + da[1] * R[1][j] + da[2] * R[2][j];
		if (!test(tb, db, hb[j] + ha[0] * abs_r[0][j] + ha[1] * abs_r[1][j] + ha[2] * abs_r[2][j] + r_sph, 1.0, 1.0, 3 + j, -1, -1)) {
			return false;
		}
	}
	// Stage 3: RTCD §4.4.1 algebraic cross axes L_ij = ua[i] x ub[j] (zero cross() calls in loop).
	for (int i = 0; i < 3; ++i) {
		const int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
		for (int j = 0; j < 3; ++j) {
			const double l_sq = std::max(0.0, 1.0 - R[i][j] * R[i][j]);
			if (l_sq < 1.0e-12) continue;
			const int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
			const double p = ta[i2] * R[i1][j] - ta[i1] * R[i2][j];
			const double v = da[i2] * R[i1][j] - da[i1] * R[i2][j];
			const double r_sum = ha[i1] * abs_r[i2][j] + ha[i2] * abs_r[i1][j]
				+ hb[j1] * abs_r[i][j2] + hb[j2] * abs_r[i][j1]
				+ (r_sph > 0.0 ? r_sph * std::sqrt(l_sq) : 0.0);
			if (!test(p, v, r_sum, l_sq, 1.001, 6, i, j)) return false;
		}
	}
	const auto axis_vec = [&](int kind, int ei, int ej) noexcept -> SimdDVec3 {
		if (kind >= 0 && kind < 3) return ua[kind];
		if (kind >= 3 && kind < 6) return ub[kind - 3];
		if (kind == 6 && ei >= 0 && ej >= 0) return SimdDVec3::cross(ua[ei], ub[ej]);
		return SimdDVec3::unit_y();
	};
	if (!exact_hit) {
		if (out_t_enter != nullptr) *out_t_enter = has_enter ? std::max(0.0, t_enter) : 0.0;
		if (out_resolved != nullptr && has_enter && t_enter >= 0.0 && t_enter <= max_t && best_kind >= 0) {
			const SimdDVec3 n = ((best_v > 0.0) ? axis_vec(best_kind, best_ei, best_ej) : -axis_vec(best_kind, best_ei, best_ej)).normalized_or(SimdDVec3::unit_y());
			const SimdDVec3 ca_t = ca + disp * t_enter;
			if (best_kind >= 3 && best_kind < 6) {
				const int j = best_kind - 3, t1 = (j + 1) % 3, t2 = (j + 2) % 3;
				const SimdDVec3 pa = obb_support_f64(ca_t, ua, ha_v, n), dp = pa - cb;
				if (std::abs(SimdDVec3::dot(dp, ub[t1])) <= hb[t1] && std::abs(SimdDVec3::dot(dp, ub[t2])) <= hb[t2]) {
					out = LocalSweepHit{true, false, t_enter, SubShapeId::empty(), SubShapeId::empty(), pa + n * rb_a, n};
					*out_resolved = true;
					return true;
				}
			} else if (best_kind < 3) {
				const int i = best_kind, t1 = (i + 1) % 3, t2 = (i + 2) % 3;
				const SimdDVec3 pb = obb_support_f64(cb, ub, hb_v, -n), dp = pb - ca_t;
				if (std::abs(SimdDVec3::dot(dp, ua[t1])) <= ha[t1] && std::abs(SimdDVec3::dot(dp, ua[t2])) <= ha[t2]) {
					out = LocalSweepHit{true, false, t_enter, SubShapeId::empty(), SubShapeId::empty(), pb - n * rb_b, n};
					*out_resolved = true;
					return true;
				}
			} else if (best_kind == 6 && best_ei >= 0 && best_ej >= 0) {
				const int i1 = (best_ei + 1) % 3, i2 = (best_ei + 2) % 3;
				const int j1 = (best_ej + 1) % 3, j2 = (best_ej + 2) % 3;
				const SimdDVec3 mid_a = ca + ua[i1] * (SimdDVec3::dot(ua[i1], n) >= 0.0 ? ha[i1] : -ha[i1])
					+ ua[i2] * (SimdDVec3::dot(ua[i2], n) >= 0.0 ? ha[i2] : -ha[i2]);
				const SimdDVec3 mid_b = cb + ub[j1] * (SimdDVec3::dot(ub[j1], -n) >= 0.0 ? hb[j1] : -hb[j1])
					+ ub[j2] * (SimdDVec3::dot(ub[j2], -n) >= 0.0 ? hb[j2] : -hb[j2]);
				const SimdDVec3 delta = (mid_a + disp * t_enter) - mid_b;
				const double c_ij = R[best_ei][best_ej], l_sq = 1.0 - c_ij * c_ij;
				if (l_sq > 1.0e-12) {
					const double re = SimdDVec3::dot(delta, ua[best_ei]), rf = SimdDVec3::dot(delta, ub[best_ej]);
					const double ui = (-re + c_ij * rf) / l_sq, vi = (rf - c_ij * re) / l_sq;
					if (std::abs(ui) <= ha[best_ei] && std::abs(vi) <= hb[best_ej]) {
						const SimdDVec3 pa_core = mid_a + disp * t_enter + ua[best_ei] * ui;
						out = LocalSweepHit{true, false, t_enter, SubShapeId::empty(), SubShapeId::empty(), pa_core + n * rb_a, n};
						*out_resolved = true;
						return true;
					}
				}
				const LocalSweepHit ecand = sweep_capsule_capsule_f64(
					mid_a - ua[best_ei] * ha[best_ei], mid_a + ua[best_ei] * ha[best_ei], rb_a, disp,
					mid_b - ub[best_ej] * hb[best_ej], mid_b + ub[best_ej] * hb[best_ej], rb_b, max_t);
				if (certify_rounded_obb_hit(ca, ua, ha, rb_a, disp, cb, ub, hb, rb_b, max_t, ecand)) {
					out = ecand;
					*out_resolved = true;
					return true;
				}
			}
			const SimdDVec3 pa_near = obb_support_f64(ca_t, ua, ha_v, n) - disp * t_enter;
			const LocalSweepHit va = sweep_sphere_obb_f64(pa_near, rb_a, disp, cb, ub, hb_v, rb_b, max_t);
			if (certify_rounded_obb_hit(ca, ua, ha, rb_a, disp, cb, ub, hb, rb_b, max_t, va)) {
				out = va;
				*out_resolved = true;
				return true;
			}
			const SimdDVec3 pb_near = obb_support_f64(cb, ub, hb_v, -n);
			const LocalSweepHit vb = swap_local_hit(sweep_sphere_obb_f64(pb_near, rb_b, -disp, ca, ua, ha_v, rb_a, max_t), disp);
			if (certify_rounded_obb_hit(ca, ua, ha, rb_a, disp, cb, ub, hb, rb_b, max_t, vb)) {
				out = vb;
				*out_resolved = true;
				return true;
			}
		}
		return true;
	}
	const double sep_eps = 1.0e-4 * disp.length();
	if (!has_enter) {
		SimdDVec3 n = axis_vec(ov_kind, ov_ei, ov_ej).normalized_or(SimdDVec3::unit_y());
		if (SimdDVec3::dot(-rel, n) < 0.0) n = -n;
		const SimdDVec3 cp = (obb_support_f64(ca, ua, ha_v, n) + obb_support_f64(cb, ub, hb_v, -n)) * 0.5;
		out = eval_initial_dist(-raw_pen, n, disp, cp, sep_eps);
		return out.hit || out.initial_overlap;
	}
	if (t_enter < 0.0 || t_enter > max_t) return false;
	const SimdDVec3 raw_n = axis_vec(best_kind, best_ei, best_ej);
	const SimdDVec3 n = ((best_v > 0.0) ? raw_n : -raw_n).normalized_or(SimdDVec3::unit_y());
	out = LocalSweepHit{true, false, t_enter, SubShapeId::empty(), SubShapeId::empty(),
		(obb_support_f64(ca + disp * t_enter, ua, ha_v, n) + obb_support_f64(cb, ub, hb_v, -n)) * 0.5, n};
	return true;
}

LocalSweepHit sweep_affine_against_affine(
	const AffineSupport &sup_a, SimdDVec3 disp_a, const AffineSupport &sup_b, double max_t) noexcept {
	LocalSweepHit out;
	float ra = 0.0f, rb = 0.0f;
	const bool a_sph = is_pure_uniform_sphere(sup_a, ra), b_sph = is_pure_uniform_sphere(sup_b, rb);
	if (a_sph && b_sph) {
		return sweep_sphere_sphere_f64(
			SimdDVec3::from_vec3f(sup_a.tf.translation()), ra, disp_a,
			SimdDVec3::from_vec3f(sup_b.tf.translation()), rb, max_t);
	}
	SimdDVec3 box_c_a, box_u_a[3], core_he_a, box_c_b, box_u_b[3], core_he_b;
	double rb_box_a = 0.0, rb_box_b = 0.0;
	const bool a_box = !a_sph && try_decompose_obb_f64(sup_a, box_c_a, box_u_a, core_he_a, rb_box_a);
	const bool b_box = !b_sph && try_decompose_obb_f64(sup_b, box_c_b, box_u_b, core_he_b, rb_box_b);
	if (a_sph && b_box) {
		return sweep_sphere_obb_f64(
			SimdDVec3::from_vec3f(sup_a.tf.translation()), ra, disp_a,
			box_c_b, box_u_b, core_he_b, rb_box_b, max_t);
	}
	if (b_sph && a_box) {
		return swap_local_hit(sweep_sphere_obb_f64(
			SimdDVec3::from_vec3f(sup_b.tf.translation()), rb, -disp_a,
			box_c_a, box_u_a, core_he_a, rb_box_a, max_t), disp_a);
	}
	double sat_t_enter = -1.0;
	if (a_box && b_box) {
		if (try_thin_wall_obb_f64(box_c_a, box_u_a, core_he_a, rb_box_a, disp_a, box_c_b, box_u_b, core_he_b, rb_box_b, max_t, out)) return out;
		if (try_thin_wall_obb_f64(box_c_b, box_u_b, core_he_b, rb_box_b, -disp_a, box_c_a, box_u_a, core_he_a, rb_box_a, max_t, out)) {
			return swap_local_hit(out, disp_a);
		}
		const bool exact = (rb_box_a <= 1.0e-12 && rb_box_b <= 1.0e-12);
		bool resolved = false;
		double te = 0.0;
		const bool may_hit = obb_sat_sweep_f64(
			box_c_a, box_u_a, core_he_a, disp_a, box_c_b, box_u_b, core_he_b,
			max_t, exact, out, rb_box_a, rb_box_b, &resolved, &te);
		if (exact || resolved || !may_hit) return out;
		sat_t_enter = te;
	}
	SimdDVec3 cap_a0, cap_a1, cap_b0, cap_b1;
	double cap_ra = 0.0, cap_rb = 0.0;
	const bool a_cap = !a_sph && !a_box && try_decompose_capsule_f64(sup_a, cap_a0, cap_a1, cap_ra);
	const bool b_cap = !b_sph && !b_box && try_decompose_capsule_f64(sup_b, cap_b0, cap_b1, cap_rb);
	if (a_sph && b_cap) return sweep_sphere_capsule_f64(SimdDVec3::from_vec3f(sup_a.tf.translation()), ra, disp_a, cap_b0, cap_b1, cap_rb, max_t);
	if (b_sph && a_cap) return swap_local_hit(sweep_sphere_capsule_f64(SimdDVec3::from_vec3f(sup_b.tf.translation()), rb, -disp_a, cap_a0, cap_a1, cap_ra, max_t), disp_a);
	if (a_cap && b_cap) return sweep_capsule_capsule_f64(cap_a0, cap_a1, cap_ra, disp_a, cap_b0, cap_b1, cap_rb, max_t);
	if (a_cap && b_box && sweep_capsule_obb_f64(cap_a0, cap_a1, cap_ra, disp_a, box_c_b, box_u_b, core_he_b, rb_box_b, max_t, out)) return out;
	if (a_box && b_cap && sweep_capsule_obb_f64(cap_b0, cap_b1, cap_rb, -disp_a, box_c_a, box_u_a, core_he_a, rb_box_a, max_t, out)) return swap_local_hit(out, disp_a);

	AffineSupport core_a = sup_a, core_b = sup_b;
	float core_ra = 0.0f, core_rb = 0.0f;
	const bool split_a = try_extract_core_radius(sup_a, core_ra);
	const bool split_b = try_extract_core_radius(sup_b, core_rb);
	if (split_a) core_a.exclude_radius = true; else core_ra = 0.0f;
	if (split_b) core_b.exclude_radius = true; else core_rb = 0.0f;
	const bool skip_t0 = (sat_t_enter > 0.0);
	bool unresolved_t0 = false;
	const geom::ShapeCastResult res = geom::gjk_cast_shape(
		core_a.as_support(), core_b.as_support(), disp_a.to_vec3f(), 1.0e-5f, 64u,
		max_t, skip_t0, core_ra, core_rb, &unresolved_t0);
	if (res.hit && res.t >= 0.0f) {
		const double t_total = std::min(static_cast<double>(res.t), max_t);
		const SimdDVec3 n = SimdDVec3::from_vec3f(res.normal).normalized_or(SimdDVec3::zero());
		const double disp_len = disp_a.length(), sep_eps = 1.0e-4 * disp_len;
		if (n.length_sq() > 1.0e-12 && (t_total > 0.0 || (disp_len > kDirEps && SimdDVec3::dot(disp_a, n) > sep_eps))) {
			return LocalSweepHit{true, false, t_total, SubShapeId::empty(), SubShapeId::empty(),
				SimdDVec3::from_vec3f((res.point_a + res.point_b) * 0.5f), n};
		}
		return out;
	}
	if (unresolved_t0 && !skip_t0) {
		const SupportFn fn_a = sup_a.as_support(), fn_b = sup_b.as_support();
		const double disp_len = disp_a.length(), sep_eps = 1.0e-4 * disp_len;
		const SimdVec3 init_d = (sup_b.tf.translation() - sup_a.tf.translation()).normalized_or(SimdVec3::unit_x());
		const geom::GjkResult gjk = geom::gjk_closest_points(fn_a, fn_b, init_d, 1.0e-5f, 64u);
		if (gjk.intersecting) {
			const geom::EpaResult epa = geom::epa_penetration(fn_a, fn_b, gjk, 2.0e-5f, 64u);
			if (epa.valid && epa.penetration > kOverlapEps) {
				const SimdDVec3 n = SimdDVec3::from_vec3f(epa.normal).normalized_or(SimdDVec3::zero());
				if (n.length_sq() > 1.0e-12) {
					return LocalSweepHit{SimdDVec3::dot(disp_a, n) > sep_eps, true, 0.0, SubShapeId::empty(), SubShapeId::empty(),
						SimdDVec3::from_vec3f((epa.point_a + epa.point_b) * 0.5f), n};
				}
			}
		} else {
			const SimdDVec3 cn = SimdDVec3::from_vec3f(gjk.separating_axis).normalized_or(SimdDVec3::zero());
			if (gjk.distance <= 4.0e-5f && cn.length_sq() > 1.0e-12 && disp_len > kDirEps && SimdDVec3::dot(disp_a, cn) > sep_eps) {
				return LocalSweepHit{true, false, 0.0, SubShapeId::empty(), SubShapeId::empty(),
					SimdDVec3::from_vec3f((gjk.point_a + gjk.point_b) * 0.5f), cn};
			}
		}
	}
	return out;
}

} // namespace boil::spatial::ccd_analytic

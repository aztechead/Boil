// Boil Physics Engine — Layer 4 Analytic Swept CCD Fast Paths (Support, Sphere & Capsule)
// SPDX-License-Identifier: MIT

#include "L4_spatial/swept_ccd_analytic.hpp"

#include "L2_geometry/convex_hull.hpp"

#include <algorithm>
#include <cmath>

namespace boil::spatial::ccd_analytic {
namespace {

using geom::ConvexPrimitive;
using geom::ShapeKind;
using geom::SupportFn;
using math::SimdDVec3;
using math::SimdVec3;

[[nodiscard]] inline float clampf(float v, float lo, float hi) noexcept {
	return std::max(lo, std::min(v, hi));
}

} // namespace

/// RTCD §5.5.7 Voronoi / clipped-segment culled moving-sphere vs local AABB `[-h, h]` sweep.
LocalSweepHit sweep_sphere_aabb_local_f64(
	const double p0[3], const double d[3], const double h[3],
	double ra, double rb, double max_t,
	SimdDVec3 box_c, const SimdDVec3 box_u[3]) noexcept {
	const auto to_w = [&](SimdDVec3 v) noexcept {
		return (box_u[0] * v.x() + box_u[1] * v.y() + box_u[2] * v.z()).normalized_or(SimdDVec3::unit_y());
	};
	const auto make_hit = [&](double t, SimdDVec3 n_l) noexcept {
		const SimdDVec3 n_w = to_w(n_l);
		const SimdDVec3 p_t = box_c + box_u[0] * (p0[0] + d[0] * t) + box_u[1] * (p0[1] + d[1] * t) + box_u[2] * (p0[2] + d[2] * t);
		return LocalSweepHit{true, false, t, SubShapeId::empty(), SubShapeId::empty(), p_t + n_w * ra, n_w};
	};
	const double R = ra + rb;
	const double q0[3] = {std::clamp(p0[0], -h[0], h[0]), std::clamp(p0[1], -h[1], h[1]), std::clamp(p0[2], -h[2], h[2])};
	const double df[3] = {p0[0] - q0[0], p0[1] - q0[1], p0[2] - q0[2]};
	const double dist0_sq = df[0] * df[0] + df[1] * df[1] + df[2] * df[2];
	const SimdDVec3 disp_w = box_u[0] * d[0] + box_u[1] * d[1] + box_u[2] * d[2];
	if (dist0_sq <= 1.0e-24) {
		int ax = (h[1] - std::abs(p0[1]) < h[0] - std::abs(p0[0])) ? 1 : 0;
		if (h[2] - std::abs(p0[2]) < h[ax] - std::abs(p0[ax])) ax = 2;
		double nl[3] = {0.0, 0.0, 0.0};
		nl[ax] = (p0[ax] >= 0.0) ? -1.0 : 1.0;
		const SimdDVec3 n_w = to_w(SimdDVec3(nl[0], nl[1], nl[2]));
		const SimdDVec3 ca_w = box_c + box_u[0] * p0[0] + box_u[1] * p0[1] + box_u[2] * p0[2];
		return eval_initial_dist(-1.0, n_w, disp_w, ca_w + n_w * ra, 0.0);
	}
	const double dist0 = std::sqrt(dist0_sq), sd0 = dist0 - R;
	if (sd0 <= 0.0) {
		const SimdDVec3 n_w = to_w(SimdDVec3(-df[0] / dist0, -df[1] / dist0, -df[2] / dist0));
		const SimdDVec3 ca_w = box_c + box_u[0] * p0[0] + box_u[1] * p0[1] + box_u[2] * p0[2];
		return eval_initial_dist(sd0, n_w, disp_w, ca_w + n_w * ra, (sd0 < -static_cast<double>(kOverlapEps)) ? 0.0 : 1.0e-12);
	}
	double t0 = 0.0, t1 = max_t, hit_s = 1.0;
	int hit_ax = -1;
	for (int i = 0; i < 3; ++i) {
		const double ext = h[i] + R;
		if (std::abs(d[i]) <= kDirEps) { if (p0[i] < -ext || p0[i] > ext) return {}; continue; }
		if (p0[i] > ext && d[i] > 0.0) return {};
		if (p0[i] < -ext && d[i] < 0.0) return {};
		const double inv_d = 1.0 / d[i];
		double ta = (-ext - p0[i]) * inv_d, tb = (ext - p0[i]) * inv_d, sa = -1.0;
		if (ta > tb) { std::swap(ta, tb); sa = 1.0; }
		if (ta > t0) { t0 = ta; hit_ax = i; hit_s = sa; }
		t1 = std::min(t1, tb);
		if (t0 > t1) return {};
	}
	// Fast exit: outer AABB entry lies directly on the flat core face interior (~80% of real hits).
	if (hit_ax >= 0) {
		const int i1 = (hit_ax + 1) % 3, i2 = (hit_ax + 2) % 3;
		if (std::abs(p0[i1] + d[i1] * t0) <= h[i1] && std::abs(p0[i2] + d[i2] * t0) <= h[i2]) {
			double nl[3] = {0.0, 0.0, 0.0};
			nl[hit_ax] = -hit_s;
			return make_hit(t0, SimdDVec3(nl[0], nl[1], nl[2]));
		}
	}
	bool found = false;
	double best_t = max_t + 1.0;
	SimdDVec3 best_n_l = SimdDVec3::unit_y();
	// Test at most the 2 remaining approaching faces (never hit_ax, never back-facing).
	for (int ax = 0; ax < 3; ++ax) {
		if (ax == hit_ax || std::abs(d[ax]) <= kDirEps) continue;
		const double s = (d[ax] < 0.0) ? 1.0 : -1.0, ext = h[ax] + R;
		if (s * p0[ax] < ext - 1.0e-12) continue;
		const double t = (s * ext - p0[ax]) / d[ax];
		const int i1 = (ax + 1) % 3, i2 = (ax + 2) % 3;
		if (t >= 0.0 && t <= max_t && t < best_t &&
		    std::abs(p0[i1] + d[i1] * t) <= h[i1] && std::abs(p0[i2] + d[i2] * t) <= h[i2]) {
			double nl[3] = {0.0, 0.0, 0.0};
			nl[ax] = -s;
			found = true; best_t = t; best_n_l = SimdDVec3(nl[0], nl[1], nl[2]);
		}
	}
	if (R > 1.0e-12) {
		const double pad = 1.0e-9 * (1.0 + R + std::max(h[0], std::max(h[1], h[2])));
		const double smin[3] = {
			std::min(p0[0] + d[0] * t0, p0[0] + d[0] * t1) - R - pad,
			std::min(p0[1] + d[1] * t0, p0[1] + d[1] * t1) - R - pad,
			std::min(p0[2] + d[2] * t0, p0[2] + d[2] * t1) - R - pad,
		};
		const double smax[3] = {
			std::max(p0[0] + d[0] * t0, p0[0] + d[0] * t1) + R + pad,
			std::max(p0[1] + d[1] * t0, p0[1] + d[1] * t1) + R + pad,
			std::max(p0[2] + d[2] * t0, p0[2] + d[2] * t1) + R + pad,
		};
		const double R2 = R * R;
		const auto cur_max = [&]() noexcept { return found ? std::min(max_t, best_t) : max_t; };
		for (int ax = 0; ax < 3; ++ax) {
			const int i1 = (ax + 1) % 3, i2 = (ax + 2) % 3;
			const double a = d[i1] * d[i1] + d[i2] * d[i2];
			if (a <= kDirEps) continue;
			for (int s1 = -1; s1 <= 1; s1 += 2) {
				const double e1 = s1 * h[i1];
				if (e1 < smin[i1] || e1 > smax[i1] || (s1 * d[i1] >= 0.0 && s1 * p0[i1] >= h[i1] + R)) continue;
				const double o1 = p0[i1] - e1;
				for (int s2 = -1; s2 <= 1; s2 += 2) {
					const double e2 = s2 * h[i2];
					if (e2 < smin[i2] || e2 > smax[i2] || (s2 * d[i2] >= 0.0 && s2 * p0[i2] >= h[i2] + R)) continue;
					const double o2 = p0[i2] - e2, b = o1 * d[i1] + o2 * d[i2], c_cyl = o1 * o1 + o2 * o2 - R2;
					if (b >= 0.0 || c_cyl <= 0.0) continue;
					double t = 0.0;
					if (solve_quad_citardauq(a, b, c_cyl, cur_max(), t) && (!found || t < best_t) &&
					    std::abs(p0[ax] + d[ax] * t) <= h[ax]) {
						double nl[3] = {0.0, 0.0, 0.0};
						nl[i1] = -(o1 + d[i1] * t) / R;
						nl[i2] = -(o2 + d[i2] * t) / R;
						found = true; best_t = t; best_n_l = SimdDVec3(nl[0], nl[1], nl[2]);
					}
				}
			}
		}
		const double a_all = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
		if (a_all > kDirEps) {
			for (int sx = -1; sx <= 1; sx += 2) {
				const double cx = sx * h[0];
				if (cx < smin[0] || cx > smax[0]) continue;
				const double ox = p0[0] - cx;
				for (int sy = -1; sy <= 1; sy += 2) {
					const double cy = sy * h[1];
					if (cy < smin[1] || cy > smax[1]) continue;
					const double oy = p0[1] - cy;
					for (int sz = -1; sz <= 1; sz += 2) {
						const double cz = sz * h[2];
						if (cz < smin[2] || cz > smax[2]) continue;
						const double oz = p0[2] - cz;
						const double b = ox * d[0] + oy * d[1] + oz * d[2], c_sph = ox * ox + oy * oy + oz * oz - R2;
						if (b >= 0.0 || c_sph <= 0.0) continue;
						double t = 0.0;
						if (solve_quad_citardauq(a_all, b, c_sph, cur_max(), t) && (!found || t < best_t)) {
							found = true; best_t = t;
							best_n_l = SimdDVec3(-(ox + d[0] * t) / R, -(oy + d[1] * t) / R, -(oz + d[2] * t) / R);
						}
					}
				}
			}
		}
	}
	return found ? make_hit(best_t, best_n_l) : LocalSweepHit{};
}

SimdVec3 AffineSupport::eval(const void *ctx, SimdVec3 world_dir) noexcept {
	const auto *s = static_cast<const AffineSupport *>(ctx);
	const SimdVec3 ld = s->tf_t3.transform_dir(world_dir);
	if (s->hull != nullptr) return s->tf.transform_point(s->hull->support_point(ld));
	if (s->exclude_radius) {
		SimdVec3 core_pt;
		float dummy_r = 0.0f;
		(void)support_point_core(*s->prim, ld, core_pt, dummy_r);
		return s->tf.transform_point(core_pt);
	}
	return s->tf.transform_point(geom::support_point(*s->prim, ld));
}

bool support_point_core(const ConvexPrimitive &prim, SimdVec3 dir, SimdVec3 &out_pt, float &out_radius) noexcept {
	switch (prim.kind) {
	case ShapeKind::Sphere:
		out_pt = SimdVec3::zero();
		out_radius = std::max(0.0f, prim.data.sphere.radius);
		return true;
	case ShapeKind::Box: {
		const SimdVec3 &he = prim.data.box.half_extents;
		const float min_h = std::min(he.x(), std::min(he.y(), he.z()));
		const float r_eff = clampf(prim.data.box.convex_radius, 0.0f, std::max(0.0f, min_h));
		const SimdVec3 core = SimdVec3::max(he - SimdVec3::splat(r_eff), SimdVec3::zero());
		out_pt = SimdVec3(dir.x() >= 0.0f ? core.x() : -core.x(),
		                  dir.y() >= 0.0f ? core.y() : -core.y(),
		                  dir.z() >= 0.0f ? core.z() : -core.z());
		out_radius = r_eff;
		return true;
	}
	case ShapeKind::Capsule:
		out_pt = SimdVec3(0.0f, (dir.y() >= 0.0f) ? std::max(0.0f, prim.data.capsule.half_height)
		                                          : -std::max(0.0f, prim.data.capsule.half_height), 0.0f);
		out_radius = std::max(0.0f, prim.data.capsule.radius);
		return true;
	case ShapeKind::Cylinder: {
		const float hh = std::max(0.0f, prim.data.cylinder.half_height);
		const float rad = std::max(0.0f, prim.data.cylinder.radius);
		const float r_eff = clampf(prim.data.cylinder.convex_radius, 0.0f, std::min(hh, rad));
		const float ch = hh - r_eff, cr = rad - r_eff;
		const float lxz = std::sqrt(dir.x() * dir.x() + dir.z() * dir.z());
		out_pt = (lxz > 1.0e-6f) ? SimdVec3((dir.x() / lxz) * cr, dir.y() >= 0.0f ? ch : -ch, (dir.z() / lxz) * cr)
		                         : SimdVec3(0.0f, dir.y() >= 0.0f ? ch : -ch, 0.0f);
		out_radius = r_eff;
		return true;
	}
	case ShapeKind::TaperedCylinder: {
		const float hh = std::max(0.0f, prim.data.tapered_cylinder.half_height);
		const float rt = std::max(0.0f, prim.data.tapered_cylinder.top_radius);
		const float rb = std::max(0.0f, prim.data.tapered_cylinder.bottom_radius);
		const float r_eff = clampf(prim.data.tapered_cylinder.convex_radius, 0.0f, std::min(hh, std::min(rt, rb)));
		const float ch = hh - r_eff, lxz = std::sqrt(dir.x() * dir.x() + dir.z() * dir.z());
		const float ux = (lxz > 1.0e-6f) ? (dir.x() / lxz) : 0.0f, uz = (lxz > 1.0e-6f) ? (dir.z() / lxz) : 0.0f;
		const SimdVec3 p_top(ux * (rt - r_eff), ch, uz * (rt - r_eff));
		const SimdVec3 p_bot(ux * (rb - r_eff), -ch, uz * (rb - r_eff));
		out_pt = (SimdVec3::dot(p_top, dir) >= SimdVec3::dot(p_bot, dir)) ? p_top : p_bot;
		out_radius = r_eff;
		return true;
	}
	default:
		out_pt = SimdVec3::zero();
		out_radius = 0.0f;
		return false;
	}
}

void compute_support_aabb(SupportFn sup, SimdDVec3 &out_min, SimdDVec3 &out_max) noexcept {
	out_min = SimdDVec3(sup(-SimdVec3::unit_x()).x(), sup(-SimdVec3::unit_y()).y(), sup(-SimdVec3::unit_z()).z());
	out_max = SimdDVec3(sup(SimdVec3::unit_x()).x(), sup(SimdVec3::unit_y()).y(), sup(SimdVec3::unit_z()).z());
}

bool ray_slab_d(SimdDVec3 orig, SimdDVec3 dir, SimdDVec3 bmin, SimdDVec3 bmax, double max_t, double &out_enter, double &out_exit) noexcept {
	double t0 = 0.0, t1 = max_t;
	const double o[3] = {orig.x(), orig.y(), orig.z()}, d[3] = {dir.x(), dir.y(), dir.z()};
	const double lo[3] = {bmin.x(), bmin.y(), bmin.z()}, hi[3] = {bmax.x(), bmax.y(), bmax.z()};
	for (int i = 0; i < 3; ++i) {
		if (std::abs(d[i]) <= kDirEps) { if (o[i] < lo[i] || o[i] > hi[i]) return false; continue; }
		const double inv_d = 1.0 / d[i];
		double ta = (lo[i] - o[i]) * inv_d, tb = (hi[i] - o[i]) * inv_d;
		if (ta > tb) std::swap(ta, tb);
		t0 = std::max(t0, ta);
		t1 = std::min(t1, tb);
		if (t0 > t1) return false;
	}
	out_enter = t0; out_exit = t1;
	return true;
}

bool is_pure_uniform_sphere(const AffineSupport &sup, float &out_radius) noexcept {
	if (sup.prim == nullptr || sup.prim->kind != ShapeKind::Sphere) return false;
	const float l0 = SimdVec3(sup.tf.c[0]).length(), l1 = SimdVec3(sup.tf.c[1]).length(), l2 = SimdVec3(sup.tf.c[2]).length();
	if (std::abs(l0 - l1) > 1.0e-4f || std::abs(l0 - l2) > 1.0e-4f) return false;
	out_radius = sup.prim->data.sphere.radius * l0;
	return true;
}

bool try_decompose_capsule_f64(const AffineSupport &sup, SimdDVec3 &out_a0, SimdDVec3 &out_a1, double &out_r) noexcept {
	if (sup.prim == nullptr || sup.prim->kind != ShapeKind::Capsule) return false;
	const SimdDVec3 c0 = SimdDVec3::from_vec3f(SimdVec3(sup.tf.c[0]));
	const SimdDVec3 c1 = SimdDVec3::from_vec3f(SimdVec3(sup.tf.c[1]));
	const SimdDVec3 c2 = SimdDVec3::from_vec3f(SimdVec3(sup.tf.c[2]));
	const double sx = c0.length(), sy = c1.length(), sz = c2.length();
	if (sx <= 1.0e-9 || sy <= 1.0e-9 || sz <= 1.0e-9 ||
	    std::abs(sx - sy) > 1.0e-4 * std::max(sx, sy) ||
	    std::abs(sx - sz) > 1.0e-4 * std::max(sx, sz) ||
	    std::abs(SimdDVec3::dot(c0, c1)) > 1.0e-4 * sx * sy ||
	    std::abs(SimdDVec3::dot(c0, c2)) > 1.0e-4 * sx * sz ||
	    std::abs(SimdDVec3::dot(c1, c2)) > 1.0e-4 * sy * sz) return false;
	const SimdDVec3 u = c1 / sy, center = SimdDVec3::from_vec3f(sup.tf.translation());
	const double hh = static_cast<double>(sup.prim->data.capsule.half_height) * sy;
	out_a0 = center - u * hh;
	out_a1 = center + u * hh;
	out_r = static_cast<double>(sup.prim->data.capsule.radius) * sx;
	return true;
}

bool try_decompose_obb_f64(
	const AffineSupport &sup, SimdDVec3 &out_c, SimdDVec3 out_u[3], SimdDVec3 &out_core_he, double &out_rb) noexcept {
	if (sup.prim == nullptr || sup.prim->kind != ShapeKind::Box) return false;
	const SimdDVec3 c0 = SimdDVec3::from_vec3f(SimdVec3(sup.tf.c[0]));
	const SimdDVec3 c1 = SimdDVec3::from_vec3f(SimdVec3(sup.tf.c[1]));
	const SimdDVec3 c2 = SimdDVec3::from_vec3f(SimdVec3(sup.tf.c[2]));
	const double l0 = c0.length(), l1 = c1.length(), l2 = c2.length();
	if (l0 <= 1.0e-9 || l1 <= 1.0e-9 || l2 <= 1.0e-9) return false;
	out_u[0] = c0 / l0; out_u[1] = c1 / l1; out_u[2] = c2 / l2;
	if (std::abs(SimdDVec3::dot(out_u[0], out_u[1])) > 1.0e-5 ||
	    std::abs(SimdDVec3::dot(out_u[0], out_u[2])) > 1.0e-5 ||
	    std::abs(SimdDVec3::dot(out_u[1], out_u[2])) > 1.0e-5) return false;
	// Ensure right-handedness for RTCD §4.4.1 algebraic cross-axis identities (boxes are symmetric under axis flip).
	if (SimdDVec3::dot(out_u[0], SimdDVec3::cross(out_u[1], out_u[2])) < 0.0) out_u[2] = -out_u[2];
	const SimdDVec3 he_raw = SimdDVec3::from_vec3f(sup.prim->data.box.half_extents);
	const double cr = static_cast<double>(sup.prim->data.box.convex_radius);
	if (cr > 0.0) {
		if (std::abs(l0 - l1) > 1.0e-4 * std::max(l0, l1) || std::abs(l0 - l2) > 1.0e-4 * std::max(l0, l2)) return false;
		out_rb = std::clamp(cr, 0.0, std::max(0.0, std::min(he_raw.x(), std::min(he_raw.y(), he_raw.z())))) * l0;
		out_core_he = SimdDVec3::max(he_raw * l0 - SimdDVec3::splat(out_rb), SimdDVec3::zero());
	} else {
		out_rb = 0.0;
		out_core_he = SimdDVec3::max(SimdDVec3(he_raw.x() * l0, he_raw.y() * l1, he_raw.z() * l2), SimdDVec3::zero());
	}
	out_c = SimdDVec3::from_vec3f(sup.tf.translation());
	return true;
}

LocalSweepHit sweep_sphere_sphere_f64(
	SimdDVec3 ca, double ra, SimdDVec3 disp, SimdDVec3 cb, double rb, double max_t) noexcept {
	const SimdDVec3 oc = ca - cb;
	const double r_sum = ra + rb, oc_sq = oc.length_sq(), r_sum_sq = r_sum * r_sum;
	const double c_raw = oc_sq - r_sum_sq, ov_r = r_sum - 1.0e-5;
	if (ov_r > 0.0 && oc_sq < ov_r * ov_r) {
		const SimdDVec3 n = (cb - ca).normalized_or(SimdDVec3::unit_y());
		return eval_initial_dist(-1.0, n, disp, ca + n * ra, 0.0);
	}
	const double b = SimdDVec3::dot(oc, disp);
	if (c_raw <= 0.0) {
		const SimdDVec3 n = (cb - ca).normalized_or(SimdDVec3::unit_y());
		return (b < -1.0e-12) ? LocalSweepHit{true, false, 0.0, SubShapeId::empty(), SubShapeId::empty(), ca + n * ra, n} : LocalSweepHit{};
	}
	const double a = disp.length_sq();
	if (a <= kDirEps || b >= 0.0) return {};
	if (b <= -a * max_t && (oc + disp * max_t).length_sq() > r_sum_sq) return {};
	double disc = 0.0;
	if (oc_sq > 16.0 * r_sum_sq) {
		const SimdDVec3 m = oc + disp * (-b / a);
		const double d_perp_sq = r_sum_sq - m.length_sq();
		if (d_perp_sq < 0.0) return {};
		disc = a * d_perp_sq;
	} else {
		disc = b * b - a * c_raw;
		if (disc < 0.0) return {};
	}
	// Cancellation-free Citardauq root (b < 0 and c_raw > 0).
	const double t = c_raw / (-b + std::sqrt(disc));
	if (t < 0.0 || t > max_t) return {};
	const SimdDVec3 hit_ca = ca + disp * t, n = (cb - hit_ca).normalized_or(SimdDVec3::unit_y());
	return LocalSweepHit{true, false, t, SubShapeId::empty(), SubShapeId::empty(), hit_ca + n * ra, n};
}

LocalSweepHit sweep_sphere_obb_f64(
	SimdDVec3 ca, double ra, SimdDVec3 disp,
	SimdDVec3 box_c, const SimdDVec3 box_u[3], SimdDVec3 core_he, double rb, double max_t) noexcept {
	const SimdDVec3 rel = ca - box_c;
	const double p0[3] = {SimdDVec3::dot(rel, box_u[0]), SimdDVec3::dot(rel, box_u[1]), SimdDVec3::dot(rel, box_u[2])};
	const double d[3] = {SimdDVec3::dot(disp, box_u[0]), SimdDVec3::dot(disp, box_u[1]), SimdDVec3::dot(disp, box_u[2])};
	const double h[3] = {core_he.x(), core_he.y(), core_he.z()};
	return sweep_sphere_aabb_local_f64(p0, d, h, ra, rb, max_t, box_c, box_u);
}

LocalSweepHit sweep_sphere_capsule_f64(
	SimdDVec3 ca, double ra, SimdDVec3 disp, SimdDVec3 q0, SimdDVec3 q1, double rb, double max_t) noexcept {
	const SimdDVec3 eq = q1 - q0;
	const double eq_sq = eq.length_sq();
	if (eq_sq <= 1.0e-24) return sweep_sphere_sphere_f64(ca, ra, disp, q0, rb, max_t);
	const double R = ra + rb, R2 = R * R, s0 = std::clamp(SimdDVec3::dot(ca - q0, eq) / eq_sq, 0.0, 1.0);
	const SimdDVec3 diff = ca - (q0 + eq * s0);
	const double dist0_sq = diff.length_sq();
	if (dist0_sq <= 1.0e-24) {
		const SimdDVec3 n = perpendicular_d(eq.normalized_or(SimdDVec3::unit_y()));
		return eval_initial_dist(-1.0, n, disp, ca + n * ra, 0.0);
	}
	const double dist0 = std::sqrt(dist0_sq), sd0 = dist0 - R;
	if (sd0 <= 0.0) {
		const SimdDVec3 n = -diff / dist0;
		return eval_initial_dist(sd0, n, disp, ca + n * ra, (sd0 < -static_cast<double>(kOverlapEps)) ? 0.0 : 1.0e-12);
	}
	bool found = false;
	double best_t = max_t + 1.0;
	SimdDVec3 best_n = SimdDVec3::unit_y();
	const SimdDVec3 u = eq / std::sqrt(eq_sq), oc = ca - q0;
	const SimdDVec3 oc_p = oc - u * SimdDVec3::dot(oc, u), d_p = disp - u * SimdDVec3::dot(disp, u);
	const double a = d_p.length_sq(), b = SimdDVec3::dot(oc_p, d_p), c_cyl = oc_p.length_sq() - R2;
	if (a > kDirEps && b < 0.0 && c_cyl > 0.0) {
		double t = 0.0;
		if (solve_quad_citardauq(a, b, c_cyl, max_t, t)) {
			const SimdDVec3 hc = ca + disp * t;
			const double s = SimdDVec3::dot(hc - q0, eq) / eq_sq;
			if (s >= 0.0 && s <= 1.0) {
				found = true; best_t = t;
				best_n = ((q0 + eq * s) - hc).normalized_or(SimdDVec3::unit_y());
			}
		}
	}
	const double a_all = disp.length_sq();
	if (a_all > kDirEps) {
		const double cur_max = found ? std::min(max_t, best_t) : max_t;
		for (int i = 0; i < 2; ++i) {
			const SimdDVec3 ep = (i == 0) ? q0 : q1, ocv = ca - ep;
			const double bv = SimdDVec3::dot(ocv, disp), cv = ocv.length_sq() - R2;
			if (bv >= 0.0 || cv <= 0.0) continue;
			double t = 0.0;
			if (solve_quad_citardauq(a_all, bv, cv, cur_max, t) && (!found || t < best_t)) {
				found = true; best_t = t;
				best_n = (ep - (ca + disp * t)).normalized_or(SimdDVec3::unit_y());
			}
		}
	}
	return found ? LocalSweepHit{true, false, best_t, SubShapeId::empty(), SubShapeId::empty(), ca + disp * best_t + best_n * ra, best_n} : LocalSweepHit{};
}

LocalSweepHit sweep_capsule_capsule_f64(
	SimdDVec3 a0, SimdDVec3 a1, double ra, SimdDVec3 disp,
	SimdDVec3 b0, SimdDVec3 b1, double rb, double max_t) noexcept {
	const SimdDVec3 d1 = a1 - a0, d2 = b1 - b0, r0 = a0 - b0;
	const double a = d1.length_sq(), e = d2.length_sq(), ae = a * e;
	const double f = SimdDVec3::dot(d2, r0), b = SimdDVec3::dot(d1, d2);
	double s = 0.0, u = 0.0;
	if (a <= 0.0 && e > 0.0) u = std::clamp(f / e, 0.0, 1.0);
	else if (a > 0.0) {
		const double c = SimdDVec3::dot(d1, r0);
		if (e <= 0.0) s = std::clamp(-c / a, 0.0, 1.0);
		else {
			const double denom = ae - b * b;
			s = (ae > 0.0 && denom > 1.0e-12 * ae) ? std::clamp((b * f - c * e) / denom, 0.0, 1.0) : 0.0;
			u = (b * s + f) / e;
			if (u < 0.0) { u = 0.0; s = std::clamp(-c / a, 0.0, 1.0); }
			else if (u > 1.0) { u = 1.0; s = std::clamp((b - c) / a, 0.0, 1.0); }
		}
	}
	const SimdDVec3 pa0 = a0 + d1 * s, pb0 = b0 + d2 * u, diff = pa0 - pb0;
	const double R = ra + rb, dist0_sq = diff.length_sq();
	if (dist0_sq <= 1.0e-24) {
		const SimdDVec3 n = perpendicular_d(d1.normalized_or(d2.normalized_or(SimdDVec3::unit_y())));
		return eval_initial_dist(-1.0, n, disp, pa0 + n * ra, 0.0);
	}
	const double dist0 = std::sqrt(dist0_sq), sd0 = dist0 - R;
	if (sd0 <= 0.0) {
		const SimdDVec3 n = -diff / dist0;
		return eval_initial_dist(sd0, n, disp, pa0 + n * ra, (sd0 < -static_cast<double>(kOverlapEps)) ? 0.0 : 1.0e-12);
	}
	LocalSweepHit best, dummy;
	double best_t = max_t;
	(void)consider_hit(best, dummy, best_t, sweep_sphere_capsule_f64(a0, ra, disp, b0, b1, rb, best_t));
	(void)consider_hit(best, dummy, best_t, sweep_sphere_capsule_f64(a1, ra, disp, b0, b1, rb, best_t));
	(void)consider_hit(best, dummy, best_t, swap_local_hit(sweep_sphere_capsule_f64(b0, rb, -disp, a0, a1, ra, best_t), disp));
	(void)consider_hit(best, dummy, best_t, swap_local_hit(sweep_sphere_capsule_f64(b1, rb, -disp, a0, a1, ra, best_t), disp));
	const SimdDVec3 n_raw = SimdDVec3::cross(d1, d2);
	const double n_sq = n_raw.length_sq();
	if (ae > 0.0 && n_sq > 1.0e-12 * ae) {
		const SimdDVec3 nu = n_raw / std::sqrt(n_sq);
		const double d0 = SimdDVec3::dot(r0, nu), vn = SimdDVec3::dot(disp, nu), sgn = (d0 >= 0.0) ? 1.0 : -1.0;
		if (sgn * d0 > R && sgn * vn < -kDirEps) {
			const double t = (sgn * R - d0) / vn;
			if (t >= 0.0 && t <= best_t) {
				const SimdDVec3 rt = r0 + disp * t;
				const double re = SimdDVec3::dot(rt, d1), rf = SimdDVec3::dot(rt, d2);
				const double ui = (-re * e + b * rf) / n_sq, vi = (a * rf - b * re) / n_sq;
				if (ui >= 0.0 && ui <= 1.0 && vi >= 0.0 && vi <= 1.0) {
					const SimdDVec3 pt_a = a0 + disp * t + d1 * ui;
					const SimdDVec3 n = ((b0 + d2 * vi) - pt_a).normalized_or(-nu * sgn);
					best = LocalSweepHit{true, false, t, SubShapeId::empty(), SubShapeId::empty(), pt_a + n * ra, n};
				}
			}
		}
	}
	return best;
}

} // namespace boil::spatial::ccd_analytic

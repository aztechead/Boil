// Boil Physics Engine — Layer 4 Opt-In Per-Body Swept Continuous Collision Detection
// SPDX-License-Identifier: MIT

#include "L4_spatial/swept_ccd.hpp"

#include "L2_geometry/gjk_epa.hpp"
#include "L2_geometry/spherical_terrain.hpp"

#include <algorithm>
#include <cmath>

namespace boil::spatial {
namespace {

constexpr uint32_t kMaxShapeDepth = 16u;
constexpr float kOverlapEps = 1.0e-5f;
constexpr double kDirEps = 1.0e-30;

using geom::ConvexHull; using geom::ConvexPrimitive; using geom::LocalBounds; using geom::PlaneDesc;
using geom::ShapeKind; using geom::ShapeRecord; using geom::ShapeStore; using geom::SupportFn;
using math::DQuat; using math::SimdDVec3; using math::SimdMat44; using math::SimdVec3;
using matter::BodyStore; using matter::MotionQuality; using matter::MotionType; using matter::SpacePos;

struct LocalFrame64 {
	SimdDVec3 pos = SimdDVec3::zero(); DQuat rot = DQuat::identity(); SimdDVec3 scale = SimdDVec3(1.0, 1.0, 1.0);
	[[nodiscard]] SimdDVec3 to_child_dir(SimdDVec3 d) const noexcept { return rot.inv_rotate(d) / scale; }
	[[nodiscard]] SimdDVec3 to_parent_point(SimdDVec3 p) const noexcept { return rot.rotate(p * scale) + pos; }
	[[nodiscard]] SimdDVec3 to_parent_normal(SimdDVec3 n) const noexcept { return rot.rotate((n / scale).normalized_or(n)); }
};
struct AffineSupport {
	const ConvexPrimitive *prim = nullptr; const ConvexHull *hull = nullptr;
	SimdMat44 tf = SimdMat44::identity(), tf_t3 = SimdMat44::identity();
	[[nodiscard]] static SimdVec3 eval(const void *ctx, SimdVec3 world_dir) noexcept {
		const auto *s = static_cast<const AffineSupport *>(ctx); const SimdVec3 ld = s->tf_t3.transform_dir(world_dir);
		return s->tf.transform_point(s->hull ? s->hull->support_point(ld) : geom::support_point(*s->prim, ld));
	}
	[[nodiscard]] SupportFn as_support() const noexcept { return SupportFn{this, &AffineSupport::eval}; }
};
struct LocalSweepHit {
	bool hit = false, initial_overlap = false; double toi = 1.0;
	SubShapeId sub_a = SubShapeId::empty(), sub_b = SubShapeId::empty();
	SimdDVec3 contact_point = SimdDVec3::zero(), normal = SimdDVec3::zero(); // A -> B
};
[[nodiscard]] SimdDVec3 mask_dof(SimdDVec3 v, uint8_t dof, uint8_t shift) noexcept {
	return SimdDVec3((dof & (1u << shift)) ? v.x() : 0.0, (dof & (1u << (shift + 1u))) ? v.y() : 0.0, (dof & (1u << (shift + 2u))) ? v.z() : 0.0);
}

[[nodiscard]] bool has_valid_scale(SimdDVec3 s) noexcept { return std::abs(s.x()) > 1.0e-12 && std::abs(s.y()) > 1.0e-12 && std::abs(s.z()) > 1.0e-12; }
[[nodiscard]] bool is_unit_scale(SimdDVec3 s) noexcept { return std::abs(s.x() - 1.0) <= 1.0e-12 && std::abs(s.y() - 1.0) <= 1.0e-12 && std::abs(s.z() - 1.0) <= 1.0e-12; }
[[nodiscard]] bool is_solid_only_primitive(ShapeKind k) noexcept {
	return k == ShapeKind::Sphere || k == ShapeKind::Box || k == ShapeKind::Capsule || k == ShapeKind::TaperedCapsule ||
	       k == ShapeKind::Cylinder || k == ShapeKind::TaperedCylinder || k == ShapeKind::Triangle;
}
void compute_rotated_bounds(const DQuat &rot, const LocalBounds &lb, SimdDVec3 &out_c, SimdDVec3 &out_he) noexcept {
	const SimdDVec3 he = SimdDVec3::from_vec3f(lb.half_extents());
	out_c = rot.rotate(SimdDVec3::from_vec3f(lb.center()));
	const SimdDVec3 rx = rot.rotate(SimdDVec3::unit_x()), ry = rot.rotate(SimdDVec3::unit_y()), rz = rot.rotate(SimdDVec3::unit_z());
	out_he = SimdDVec3(std::abs(rx.x()) * he.x() + std::abs(ry.x()) * he.y() + std::abs(rz.x()) * he.z(),
	                   std::abs(rx.y()) * he.x() + std::abs(ry.y()) * he.y() + std::abs(rz.y()) * he.z(),
	                   std::abs(rx.z()) * he.x() + std::abs(ry.z()) * he.y() + std::abs(rz.z()) * he.z());
}
void compute_support_aabb(SupportFn sup, SimdDVec3 &out_min, SimdDVec3 &out_max) noexcept {
	out_min = SimdDVec3(sup(-SimdVec3::unit_x()).x(), sup(-SimdVec3::unit_y()).y(), sup(-SimdVec3::unit_z()).z());
	out_max = SimdDVec3(sup(SimdVec3::unit_x()).x(), sup(SimdVec3::unit_y()).y(), sup(SimdVec3::unit_z()).z());
}
[[nodiscard]] bool ray_slab_d(SimdDVec3 orig, SimdDVec3 dir, SimdDVec3 bmin, SimdDVec3 bmax, double max_t, double &out_enter, double &out_exit) noexcept {
	double t0 = 0.0, t1 = max_t;
	const double o[3] = {orig.x(), orig.y(), orig.z()}, d[3] = {dir.x(), dir.y(), dir.z()}, lo[3] = {bmin.x(), bmin.y(), bmin.z()}, hi[3] = {bmax.x(), bmax.y(), bmax.z()};
	for (int i = 0; i < 3; ++i) {
		if (std::abs(d[i]) <= kDirEps) { if (o[i] < lo[i] || o[i] > hi[i]) return false; continue; }
		const double inv_d = 1.0 / d[i]; double ta = (lo[i] - o[i]) * inv_d, tb = (hi[i] - o[i]) * inv_d;
		if (ta > tb) std::swap(ta, tb);
		t0 = std::max(t0, ta); t1 = std::min(t1, tb); if (t0 > t1) return false;
	}
	out_enter = t0; out_exit = t1; return true;
}
[[nodiscard]] bool is_pure_uniform_sphere(const AffineSupport &sup, float &out_radius) noexcept {
	if (sup.prim == nullptr || sup.prim->kind != ShapeKind::Sphere) return false;
	const float l0 = SimdVec3(sup.tf.c[0]).length(), l1 = SimdVec3(sup.tf.c[1]).length(), l2 = SimdVec3(sup.tf.c[2]).length();
	if (std::abs(l0 - l1) > 1.0e-4f || std::abs(l0 - l2) > 1.0e-4f) return false;
	out_radius = sup.prim->data.sphere.radius * l0; return true;
}
[[nodiscard]] bool try_decompose_capsule_f64(const AffineSupport &sup, SimdDVec3 &out_a0, SimdDVec3 &out_a1, double &out_r) noexcept {
	if (sup.prim == nullptr || sup.prim->kind != ShapeKind::Capsule) return false;
	const SimdDVec3 c0 = SimdDVec3::from_vec3f(SimdVec3(sup.tf.c[0])), c1 = SimdDVec3::from_vec3f(SimdVec3(sup.tf.c[1])), c2 = SimdDVec3::from_vec3f(SimdVec3(sup.tf.c[2]));
	const double sx = c0.length(), sy = c1.length(), sz = c2.length();
	if (sx <= 1.0e-9 || sy <= 1.0e-9 || sz <= 1.0e-9 || std::abs(sx - sy) > 1.0e-4 * std::max(sx, sy) || std::abs(sx - sz) > 1.0e-4 * std::max(sx, sz) ||
	    std::abs(SimdDVec3::dot(c0, c1)) > 1.0e-4 * sx * sy || std::abs(SimdDVec3::dot(c0, c2)) > 1.0e-4 * sx * sz || std::abs(SimdDVec3::dot(c1, c2)) > 1.0e-4 * sy * sz) return false;
	const SimdDVec3 u = c1 / sy, center = SimdDVec3::from_vec3f(sup.tf.translation());
	const double hh = static_cast<double>(sup.prim->data.capsule.half_height) * sy;
	out_a0 = center - u * hh; out_a1 = center + u * hh; out_r = static_cast<double>(sup.prim->data.capsule.radius) * sx; return true;
}
[[nodiscard]] bool is_unbounded_rec(const ShapeStore &shapes, const ShapeRecord *rec, uint32_t depth = 0u) noexcept {
	if (rec == nullptr || depth >= kMaxShapeDepth) return false;
	const ShapeKind k = rec->kind;
	if (k == ShapeKind::Plane) return true;
	if (k == ShapeKind::SdfVolume) { const geom::SdfVolume *sdf = shapes.sdf(rec->payload_index); return sdf && sdf->background_value() < 0.0f; }
	return (k == ShapeKind::Scaled || k == ShapeKind::Transformed || k == ShapeKind::OffsetCom) ? is_unbounded_rec(shapes, shapes.find(rec->decorator.child), depth + 1u) : false;
}
[[nodiscard]] bool is_convex_rec(const ShapeStore &shapes, const ShapeRecord *rec, uint32_t depth = 0u) noexcept {
	if (rec == nullptr || depth >= kMaxShapeDepth) return false;
	if (is_solid_only_primitive(rec->kind) || rec->kind == ShapeKind::ConvexHull) return true;
	if (rec->kind == ShapeKind::Compound) {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index); if (comp == nullptr || comp->empty()) return false;
		for (uint32_t i = 0u; i < comp->child_count(); ++i) if (!is_convex_rec(shapes, shapes.find(comp->child(i).shape), depth + 1u)) return false;
		return true;
	}
	return (rec->kind == ShapeKind::Scaled || rec->kind == ShapeKind::Transformed || rec->kind == ShapeKind::OffsetCom) ? is_convex_rec(shapes, shapes.find(rec->decorator.child), depth + 1u) : false;
}
[[nodiscard]] LocalSweepHit swap_local_hit(LocalSweepHit h, SimdDVec3 disp_ab) noexcept {
	if (h.hit || h.initial_overlap) { h.normal = -h.normal; h.contact_point = h.contact_point + disp_ab * h.toi; }
	return h;
}

[[nodiscard]] bool consider_hit(LocalSweepHit &best, LocalSweepHit &first_outward, double &io_max_t, const LocalSweepHit &cand) noexcept {
	if (cand.initial_overlap && !cand.hit) { if (!first_outward.initial_overlap) first_outward = cand; return false; }
	if (cand.hit && cand.toi >= 0.0 && cand.toi <= io_max_t && (!best.hit || cand.toi < best.toi)) { best = cand; io_max_t = cand.toi; return true; }
	return false;
}
[[nodiscard]] LocalSweepHit eval_initial_dist(double sd0, SimdDVec3 n, SimdDVec3 disp, SimdDVec3 cp, double sep_eps = 1.0e-12) noexcept {
	const double vn = SimdDVec3::dot(disp, n);
	if (sd0 < -static_cast<double>(kOverlapEps)) return LocalSweepHit{vn > sep_eps, true, 0.0, SubShapeId::empty(), SubShapeId::empty(), cp, n};
	return (vn > sep_eps) ? LocalSweepHit{true, false, 0.0, SubShapeId::empty(), SubShapeId::empty(), cp, n} : LocalSweepHit{};
}
[[nodiscard]] LocalSweepHit sweep_sphere_sphere_f64(SimdDVec3 ca, double ra, SimdDVec3 disp, SimdDVec3 cb, double rb, double max_t) noexcept {
	const SimdDVec3 oc = ca - cb; const double r_sum = ra + rb, c_raw = oc.length_sq() - r_sum * r_sum, ov_r = r_sum - 1.0e-5;
	if (ov_r > 0.0 && oc.length_sq() < ov_r * ov_r) { const SimdDVec3 n = (cb - ca).normalized_or(SimdDVec3::unit_y()); return eval_initial_dist(-1.0, n, disp, ca + n * ra, 0.0); }
	const double b = SimdDVec3::dot(oc, disp);
	if (c_raw <= 0.0) { const SimdDVec3 n = (cb - ca).normalized_or(SimdDVec3::unit_y()); return (b < -1.0e-12) ? LocalSweepHit{true, false, 0.0, SubShapeId::empty(), SubShapeId::empty(), ca + n * ra, n} : LocalSweepHit{}; }
	const double a = disp.length_sq(); if (a <= kDirEps || b >= 0.0) return {};
	const double disc = b * b - a * c_raw; if (disc < 0.0) return {};
	const double t = (-b - std::sqrt(disc)) / a; if (t < 0.0 || t > max_t) return {};
	const SimdDVec3 hit_ca = ca + disp * t, n = (cb - hit_ca).normalized_or(SimdDVec3::unit_y());
	return LocalSweepHit{true, false, t, SubShapeId::empty(), SubShapeId::empty(), hit_ca + n * ra, n};
}
[[nodiscard]] LocalSweepHit sweep_support_against_plane(SupportFn sup_a, SimdDVec3 disp_a, const PlaneDesc &plane, const LocalFrame64 &tf_plane, double max_t) noexcept {
	const SimdDVec3 n_loc = SimdDVec3::from_vec3f(plane.normal).normalized_or(SimdDVec3::unit_y());
	const SimdDVec3 n_w = tf_plane.to_parent_normal(n_loc), p0_w = tf_plane.to_parent_point(-n_loc * static_cast<double>(plane.constant));
	const SimdDVec3 pa_min = SimdDVec3::from_vec3f(sup_a((-n_w).to_vec3f()));
	const double sd = SimdDVec3::dot(n_w, pa_min - p0_w), denom = SimdDVec3::dot(n_w, disp_a);
	if (sd <= 0.0) return eval_initial_dist(sd, -n_w, disp_a, (sd < -static_cast<double>(kOverlapEps)) ? (pa_min - n_w * sd) : pa_min, (sd < -static_cast<double>(kOverlapEps)) ? 0.0 : 1.0e-12);
	if (denom >= -1.0e-12) return {};
	const double t = -sd / denom;
	return (t >= 0.0 && t <= max_t) ? LocalSweepHit{true, false, t, SubShapeId::empty(), SubShapeId::empty(), pa_min + disp_a * t, -n_w} : LocalSweepHit{};
}
[[nodiscard]] bool try_decompose_obb_f64(const AffineSupport &sup_b, SimdDVec3 &out_c, SimdDVec3 out_u[3], SimdDVec3 &out_core_he, double &out_rb) noexcept {
	if (sup_b.prim == nullptr || sup_b.prim->kind != ShapeKind::Box) return false;
	const SimdDVec3 c0 = SimdDVec3::from_vec3f(SimdVec3(sup_b.tf.c[0])), c1 = SimdDVec3::from_vec3f(SimdVec3(sup_b.tf.c[1])), c2 = SimdDVec3::from_vec3f(SimdVec3(sup_b.tf.c[2]));
	const double l0 = c0.length(), l1 = c1.length(), l2 = c2.length(); if (l0 <= 1.0e-9 || l1 <= 1.0e-9 || l2 <= 1.0e-9) return false;
	out_u[0] = c0 / l0; out_u[1] = c1 / l1; out_u[2] = c2 / l2;
	if (std::abs(SimdDVec3::dot(out_u[0], out_u[1])) > 1.0e-5 || std::abs(SimdDVec3::dot(out_u[0], out_u[2])) > 1.0e-5 || std::abs(SimdDVec3::dot(out_u[1], out_u[2])) > 1.0e-5) return false;
	const SimdDVec3 he_raw = SimdDVec3::from_vec3f(sup_b.prim->data.box.half_extents); const double cr = static_cast<double>(sup_b.prim->data.box.convex_radius);
	if (cr > 0.0) {
		if (std::abs(l0 - l1) > 1.0e-4 * std::max(l0, l1) || std::abs(l0 - l2) > 1.0e-4 * std::max(l0, l2)) return false;
		out_rb = std::clamp(cr, 0.0, std::max(0.0, std::min(he_raw.x(), std::min(he_raw.y(), he_raw.z())))) * l0; out_core_he = SimdDVec3::max(he_raw * l0 - SimdDVec3::splat(out_rb), SimdDVec3::zero());
	} else { out_rb = 0.0; out_core_he = SimdDVec3::max(SimdDVec3(he_raw.x() * l0, he_raw.y() * l1, he_raw.z() * l2), SimdDVec3::zero()); }
	out_c = SimdDVec3::from_vec3f(sup_b.tf.translation()); return true;
}
[[nodiscard]] LocalSweepHit sweep_sphere_obb_f64(SimdDVec3 ca, double ra, SimdDVec3 disp, SimdDVec3 box_c, const SimdDVec3 box_u[3], SimdDVec3 core_he, double rb, double max_t) noexcept {
	const auto to_w = [&](SimdDVec3 v) noexcept { return (box_u[0] * v.x() + box_u[1] * v.y() + box_u[2] * v.z()).normalized_or(SimdDVec3::unit_y()); };
	const SimdDVec3 rel = ca - box_c;
	const double p0[3] = {SimdDVec3::dot(rel, box_u[0]), SimdDVec3::dot(rel, box_u[1]), SimdDVec3::dot(rel, box_u[2])};
	const double d[3] = {SimdDVec3::dot(disp, box_u[0]), SimdDVec3::dot(disp, box_u[1]), SimdDVec3::dot(disp, box_u[2])};
	const double h[3] = {core_he.x(), core_he.y(), core_he.z()}, R = ra + rb;
	const double q0[3] = {std::clamp(p0[0], -h[0], h[0]), std::clamp(p0[1], -h[1], h[1]), std::clamp(p0[2], -h[2], h[2])};
	const double df[3] = {p0[0] - q0[0], p0[1] - q0[1], p0[2] - q0[2]}, dist0_sq = df[0] * df[0] + df[1] * df[1] + df[2] * df[2];
	if (dist0_sq <= 1.0e-24) {
		int ax = (h[1] - std::abs(p0[1]) < h[0] - std::abs(p0[0])) ? 1 : 0; if (h[2] - std::abs(p0[2]) < h[ax] - std::abs(p0[ax])) ax = 2;
		double nl[3] = {0.0, 0.0, 0.0}; nl[ax] = (p0[ax] >= 0.0) ? -1.0 : 1.0;
		const SimdDVec3 n_w = to_w(SimdDVec3(nl[0], nl[1], nl[2])); return eval_initial_dist(-1.0, n_w, disp, ca + n_w * ra, 0.0);
	}
	const double dist0 = std::sqrt(dist0_sq), sd0 = dist0 - R;
	if (sd0 <= 0.0) { const SimdDVec3 n_w = to_w(SimdDVec3(-df[0] / dist0, -df[1] / dist0, -df[2] / dist0)); return eval_initial_dist(sd0, n_w, disp, ca + n_w * ra, (sd0 < -static_cast<double>(kOverlapEps)) ? 0.0 : 1.0e-12); }
	double t0 = 0.0, t1 = max_t, hit_s = 1.0; int hit_ax = -1;
	for (int i = 0; i < 3; ++i) {
		const double ext = h[i] + R; if (std::abs(d[i]) <= kDirEps) { if (p0[i] < -ext || p0[i] > ext) return {}; continue; }
		const double inv_d = 1.0 / d[i]; double ta = (-ext - p0[i]) * inv_d, tb = (ext - p0[i]) * inv_d, sa = -1.0;
		if (ta > tb) { std::swap(ta, tb); sa = 1.0; } if (ta > t0) { t0 = ta; hit_ax = i; hit_s = sa; } t1 = std::min(t1, tb); if (t0 > t1) return {};
	}
	if (hit_ax >= 0) {
		const int i1 = (hit_ax + 1) % 3, i2 = (hit_ax + 2) % 3;
		if (std::abs(p0[i1] + d[i1] * t0) <= h[i1] && std::abs(p0[i2] + d[i2] * t0) <= h[i2]) {
			double nl[3] = {0.0, 0.0, 0.0}; nl[hit_ax] = -hit_s; const SimdDVec3 n_w = to_w(SimdDVec3(nl[0], nl[1], nl[2]));
			return LocalSweepHit{true, false, t0, SubShapeId::empty(), SubShapeId::empty(), ca + disp * t0 + n_w * ra, n_w};
		}
	}
	bool found = false; double best_t = max_t + 1.0; SimdDVec3 best_n_l = SimdDVec3::unit_y();
	for (int ax = 0; ax < 3; ++ax) {
		const int i1 = (ax + 1) % 3, i2 = (ax + 2) % 3;
		for (int si = -1; si <= 1; si += 2) {
			const double s = static_cast<double>(si), ext = h[ax] + R; if (s * d[ax] >= -kDirEps || s * p0[ax] < ext - 1.0e-12) continue;
			const double t = (s * ext - p0[ax]) / d[ax];
			if (t >= 0.0 && t <= max_t && t < best_t && std::abs(p0[i1] + d[i1] * t) <= h[i1] && std::abs(p0[i2] + d[i2] * t) <= h[i2]) {
				double nl[3] = {0.0, 0.0, 0.0}; nl[ax] = -s; found = true; best_t = t; best_n_l = SimdDVec3(nl[0], nl[1], nl[2]);
			}
		}
	}
	if (R > 1.0e-12) {
		const double R2 = R * R, a_all = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
		for (int ax = 0; ax < 3; ++ax) {
			const int i1 = (ax + 1) % 3, i2 = (ax + 2) % 3; const double a = d[i1] * d[i1] + d[i2] * d[i2]; if (a <= kDirEps) continue;
			for (int s1 = -1; s1 <= 1; s1 += 2) for (int s2 = -1; s2 <= 1; s2 += 2) {
				const double o1 = p0[i1] - s1 * h[i1], o2 = p0[i2] - s2 * h[i2], b = o1 * d[i1] + o2 * d[i2]; if (b >= 0.0) continue;
				const double disc = b * b - a * (o1 * o1 + o2 * o2 - R2); if (disc < 0.0) continue; const double t = (-b - std::sqrt(disc)) / a;
				if (t >= 0.0 && t <= max_t && t < best_t && std::abs(p0[ax] + d[ax] * t) <= h[ax]) {
					double nl[3] = {0.0, 0.0, 0.0}; nl[i1] = -(o1 + d[i1] * t) / R; nl[i2] = -(o2 + d[i2] * t) / R; found = true; best_t = t; best_n_l = SimdDVec3(nl[0], nl[1], nl[2]);
				}
			}
		}
		if (a_all > kDirEps) for (int sx = -1; sx <= 1; sx += 2) for (int sy = -1; sy <= 1; sy += 2) for (int sz = -1; sz <= 1; sz += 2) {
			const double ox = p0[0] - sx * h[0], oy = p0[1] - sy * h[1], oz = p0[2] - sz * h[2], b = ox * d[0] + oy * d[1] + oz * d[2]; if (b >= 0.0) continue;
			const double disc = b * b - a_all * (ox * ox + oy * oy + oz * oz - R2); if (disc < 0.0) continue; const double t = (-b - std::sqrt(disc)) / a_all;
			if (t >= 0.0 && t <= max_t && t < best_t) { found = true; best_t = t; best_n_l = SimdDVec3(-(ox + d[0] * t) / R, -(oy + d[1] * t) / R, -(oz + d[2] * t) / R); }
		}
	}
	if (!found) return {}; const SimdDVec3 n_w = to_w(best_n_l);
	return LocalSweepHit{true, false, best_t, SubShapeId::empty(), SubShapeId::empty(), ca + disp * best_t + n_w * ra, n_w};
}
[[nodiscard]] inline SimdDVec3 perpendicular_d(SimdDVec3 u) noexcept {
	const SimdDVec3 ref = (std::abs(u.x()) < 0.9) ? SimdDVec3::unit_x() : SimdDVec3::unit_y();
	return SimdDVec3::cross(u, ref).normalized_or(SimdDVec3::unit_z());
}
[[nodiscard]] LocalSweepHit sweep_sphere_capsule_f64(SimdDVec3 ca, double ra, SimdDVec3 disp, SimdDVec3 q0, SimdDVec3 q1, double rb, double max_t) noexcept {
	const SimdDVec3 eq = q1 - q0; const double eq_sq = eq.length_sq();
	if (eq_sq <= 1.0e-24) return sweep_sphere_sphere_f64(ca, ra, disp, q0, rb, max_t);
	const double R = ra + rb, R2 = R * R, s0 = std::clamp(SimdDVec3::dot(ca - q0, eq) / eq_sq, 0.0, 1.0);
	const SimdDVec3 diff = ca - (q0 + eq * s0); const double dist0_sq = diff.length_sq();
	if (dist0_sq <= 1.0e-24) { const SimdDVec3 n = perpendicular_d(eq.normalized_or(SimdDVec3::unit_y())); return eval_initial_dist(-1.0, n, disp, ca + n * ra, 0.0); }
	const double dist0 = std::sqrt(dist0_sq), sd0 = dist0 - R;
	if (sd0 <= 0.0) { const SimdDVec3 n = -diff / dist0; return eval_initial_dist(sd0, n, disp, ca + n * ra, (sd0 < -static_cast<double>(kOverlapEps)) ? 0.0 : 1.0e-12); }
	bool found = false; double best_t = max_t + 1.0; SimdDVec3 best_n = SimdDVec3::unit_y();
	const SimdDVec3 u = eq / std::sqrt(eq_sq), oc = ca - q0, oc_p = oc - u * SimdDVec3::dot(oc, u), d_p = disp - u * SimdDVec3::dot(disp, u);
	const double a = d_p.length_sq(), b = SimdDVec3::dot(oc_p, d_p);
	if (a > kDirEps && b < 0.0) {
		const double disc = b * b - a * (oc_p.length_sq() - R2);
		if (disc >= 0.0) {
			const double t = (-b - std::sqrt(disc)) / a; const SimdDVec3 hc = ca + disp * t; const double s = SimdDVec3::dot(hc - q0, eq) / eq_sq;
			if (t >= 0.0 && t <= max_t && t < best_t && s >= 0.0 && s <= 1.0) { found = true; best_t = t; best_n = ((q0 + eq * s) - hc).normalized_or(SimdDVec3::unit_y()); }
		}
	}
	const double a_all = disp.length_sq();
	if (a_all > kDirEps) for (int i = 0; i < 2; ++i) {
		const SimdDVec3 ep = (i == 0) ? q0 : q1, ocv = ca - ep; const double bv = SimdDVec3::dot(ocv, disp); if (bv >= 0.0) continue;
		const double disc = bv * bv - a_all * (ocv.length_sq() - R2); if (disc < 0.0) continue; const double t = (-bv - std::sqrt(disc)) / a_all;
		if (t >= 0.0 && t <= max_t && t < best_t) { found = true; best_t = t; best_n = (ep - (ca + disp * t)).normalized_or(SimdDVec3::unit_y()); }
	}
	return found ? LocalSweepHit{true, false, best_t, SubShapeId::empty(), SubShapeId::empty(), ca + disp * best_t + best_n * ra, best_n} : LocalSweepHit{};
}
[[nodiscard]] bool sweep_capsule_obb_f64(SimdDVec3 c0, SimdDVec3 c1, double ra, SimdDVec3 disp, SimdDVec3 box_c, const SimdDVec3 box_u[3], SimdDVec3 box_he, double rb_box, double max_t, LocalSweepHit &out) noexcept {
	out = {};
	const SimdDVec3 r0 = c0 - box_c, r1 = c1 - box_c;
	const double p0[3] = {SimdDVec3::dot(r0, box_u[0]), SimdDVec3::dot(r0, box_u[1]), SimdDVec3::dot(r0, box_u[2])};
	const double s[3] = {SimdDVec3::dot(r1, box_u[0]) - p0[0], SimdDVec3::dot(r1, box_u[1]) - p0[1], SimdDVec3::dot(r1, box_u[2]) - p0[2]};
	const double s_sq = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
	if (s_sq <= 1.0e-24) { out = sweep_sphere_obb_f64(c0, ra, disp, box_c, box_u, box_he, rb_box, max_t); return true; }
	const double d[3] = {SimdDVec3::dot(disp, box_u[0]), SimdDVec3::dot(disp, box_u[1]), SimdDVec3::dot(disp, box_u[2])};
	const double h[3] = {box_he.x(), box_he.y(), box_he.z()}, R = ra + rb_box, r_pad = R + 1.0e-6, r_pad_sq = r_pad * r_pad;
	const auto to_w = [&](double x, double y, double z) noexcept { return (box_u[0] * x + box_u[1] * y + box_u[2] * z).normalized_or(SimdDVec3::unit_y()); };
	const auto pt_w = [&](double x, double y, double z) noexcept { return box_c + box_u[0] * x + box_u[1] * y + box_u[2] * z; };
	double te = 0.0, tx = 0.0; const SimdDVec3 p0v(p0[0], p0[1], p0[2]), sv(s[0], s[1], s[2]), pad = box_he + SimdDVec3::splat(r_pad);
	if (ray_slab_d(p0v, sv, -pad, pad, 1.0, te, tx)) {
		double bp[8] = {0.0, 1.0}; int nb = 2;
		for (int k = 0; k < 3; ++k) if (std::abs(s[k]) > kDirEps) for (int sg = -1; sg <= 1; sg += 2) { const double u = (sg * h[k] - p0[k]) / s[k]; if (u > 0.0 && u < 1.0) bp[nb++] = u; }
		std::sort(bp, bp + nb);
		for (int i = 0; i + 1 < nb; ++i) {
			if (bp[i + 1] <= bp[i]) continue; const double um = 0.5 * (bp[i] + bp[i + 1]); double qa = 0.0, qb = 0.0, d2 = 0.0;
			for (int k = 0; k < 3; ++k) { const double pm = p0[k] + s[k] * um; if (pm < -h[k] || pm > h[k]) { qa += s[k] * s[k]; qb += (p0[k] - ((pm < -h[k]) ? -h[k] : h[k])) * s[k]; } }
			const double u_opt = (qa > kDirEps) ? std::clamp(-qb / qa, bp[i], bp[i + 1]) : bp[i];
			for (int k = 0; k < 3; ++k) { const double pk = p0[k] + s[k] * u_opt, e = pk - std::clamp(pk, -h[k], h[k]); d2 += e * e; }
			if (d2 <= r_pad_sq) return false; // Initial overlap/touching: fall back to exact GJK+EPA t=0 handler.
		}
	}
	LocalSweepHit dummy; double best_t = max_t;
	(void)consider_hit(out, dummy, best_t, sweep_sphere_obb_f64(c0, ra, disp, box_c, box_u, box_he, rb_box, best_t));
	(void)consider_hit(out, dummy, best_t, sweep_sphere_obb_f64(c1, ra, disp, box_c, box_u, box_he, rb_box, best_t));
	for (int k = 0; k < 3; ++k) {
		const int u = (k + 1) % 3, v = (k + 2) % 3; const double n_sq = s[u] * s[u] + s[v] * s[v]; if (n_sq <= 1.0e-18) continue;
		const double inv_n = 1.0 / std::sqrt(n_sq), nu_u = s[v] * inv_n, nu_v = -s[u] * inv_n, vn = d[u] * nu_u + d[v] * nu_v;
		for (int su = -1; su <= 1; su += 2) for (int sv_s = -1; sv_s <= 1; sv_s += 2) {
			const double eu = su * h[u], ev = sv_s * h[v], d0 = (p0[u] - eu) * nu_u + (p0[v] - ev) * nu_v, sgn = (d0 >= 0.0) ? 1.0 : -1.0;
			if (sgn * d0 <= R || sgn * vn >= -kDirEps) continue;
			const double t = (sgn * R - d0) / vn; if (t < 0.0 || (out.hit ? (t >= best_t) : (t > best_t))) continue;
			const double q0_u = p0[u] + d[u] * t - eu, q0_v = p0[v] + d[v] * t - ev, alpha = -(q0_u * s[u] + q0_v * s[v]) / n_sq, beta = p0[k] + d[k] * t + alpha * s[k];
			if (alpha < 0.0 || alpha > 1.0 || std::abs(beta) > h[k]) continue;
			double nl[3] = {0.0, 0.0, 0.0}; nl[u] = -sgn * nu_u; nl[v] = -sgn * nu_v;
			best_t = t; out = LocalSweepHit{true, false, t, SubShapeId::empty(), SubShapeId::empty(), pt_w(p0[0] + d[0] * t + alpha * s[0] + nl[0] * ra, p0[1] + d[1] * t + alpha * s[1] + nl[1] * ra, p0[2] + d[2] * t + alpha * s[2] + nl[2] * ra), to_w(nl[0], nl[1], nl[2])};
		}
	}
	if (R > 1.0e-12) {
		const SimdDVec3 dv(d[0], d[1], d[2]), s_hat = sv / std::sqrt(s_sq), d_perp = dv - s_hat * SimdDVec3::dot(dv, s_hat);
		const double R2 = R * R, a_cyl = d_perp.length_sq();
		if (a_cyl > kDirEps) for (int sx = -1; sx <= 1; sx += 2) for (int sy = -1; sy <= 1; sy += 2) for (int sz = -1; sz <= 1; sz += 2) {
			const SimdDVec3 corner(sx * h[0], sy * h[1], sz * h[2]), oc = p0v - corner, oc_perp = oc - s_hat * SimdDVec3::dot(oc, s_hat);
			const double b_cyl = SimdDVec3::dot(oc_perp, d_perp); if (b_cyl >= 0.0) continue;
			const double disc = b_cyl * b_cyl - a_cyl * (oc_perp.length_sq() - R2); if (disc < 0.0) continue;
			const double t = (-b_cyl - std::sqrt(disc)) / a_cyl; if (t < 0.0 || (out.hit ? (t >= best_t) : (t > best_t))) continue;
			const SimdDVec3 pt_t = p0v + dv * t; const double alpha = SimdDVec3::dot(corner - pt_t, sv) / s_sq; if (alpha < 0.0 || alpha > 1.0) continue;
			const SimdDVec3 n_loc = (corner - (pt_t + sv * alpha)) / R, cp_l = pt_t + sv * alpha + n_loc * ra;
			best_t = t; out = LocalSweepHit{true, false, t, SubShapeId::empty(), SubShapeId::empty(), pt_w(cp_l.x(), cp_l.y(), cp_l.z()), to_w(n_loc.x(), n_loc.y(), n_loc.z())};
		}
	}
	return true;
}
[[nodiscard]] LocalSweepHit sweep_capsule_capsule_f64(SimdDVec3 a0, SimdDVec3 a1, double ra, SimdDVec3 disp, SimdDVec3 b0, SimdDVec3 b1, double rb, double max_t) noexcept {
	const SimdDVec3 d1 = a1 - a0, d2 = b1 - b0, r0 = a0 - b0;
	const double a = d1.length_sq(), e = d2.length_sq(), ae = a * e, f = SimdDVec3::dot(d2, r0), b = SimdDVec3::dot(d1, d2);
	double s = 0.0, u = 0.0;
	if (a <= 0.0 && e > 0.0) u = std::clamp(f / e, 0.0, 1.0);
	else if (a > 0.0) {
		const double c = SimdDVec3::dot(d1, r0);
		if (e <= 0.0) s = std::clamp(-c / a, 0.0, 1.0);
		else {
			const double denom = ae - b * b; s = (ae > 0.0 && denom > 1.0e-12 * ae) ? std::clamp((b * f - c * e) / denom, 0.0, 1.0) : 0.0; u = (b * s + f) / e;
			if (u < 0.0) { u = 0.0; s = std::clamp(-c / a, 0.0, 1.0); } else if (u > 1.0) { u = 1.0; s = std::clamp((b - c) / a, 0.0, 1.0); }
		}
	}
	const SimdDVec3 pa0 = a0 + d1 * s, pb0 = b0 + d2 * u, diff = pa0 - pb0; const double R = ra + rb, dist0_sq = diff.length_sq();
	if (dist0_sq <= 1.0e-24) { const SimdDVec3 n = perpendicular_d(d1.normalized_or(d2.normalized_or(SimdDVec3::unit_y()))); return eval_initial_dist(-1.0, n, disp, pa0 + n * ra, 0.0); }
	const double dist0 = std::sqrt(dist0_sq), sd0 = dist0 - R;
	if (sd0 <= 0.0) { const SimdDVec3 n = -diff / dist0; return eval_initial_dist(sd0, n, disp, pa0 + n * ra, (sd0 < -static_cast<double>(kOverlapEps)) ? 0.0 : 1.0e-12); }
	LocalSweepHit best, dummy; double best_t = max_t;
	(void)consider_hit(best, dummy, best_t, sweep_sphere_capsule_f64(a0, ra, disp, b0, b1, rb, best_t));
	(void)consider_hit(best, dummy, best_t, sweep_sphere_capsule_f64(a1, ra, disp, b0, b1, rb, best_t));
	(void)consider_hit(best, dummy, best_t, swap_local_hit(sweep_sphere_capsule_f64(b0, rb, -disp, a0, a1, ra, best_t), disp));
	(void)consider_hit(best, dummy, best_t, swap_local_hit(sweep_sphere_capsule_f64(b1, rb, -disp, a0, a1, ra, best_t), disp));
	const SimdDVec3 n_raw = SimdDVec3::cross(d1, d2); const double n_sq = n_raw.length_sq();
	if (ae > 0.0 && n_sq > 1.0e-12 * ae) {
		const SimdDVec3 nu = n_raw / std::sqrt(n_sq); const double d0 = SimdDVec3::dot(r0, nu), vn = SimdDVec3::dot(disp, nu), sgn = (d0 >= 0.0) ? 1.0 : -1.0;
		if (sgn * d0 > R && sgn * vn < -kDirEps) {
			const double t = (sgn * R - d0) / vn;
			if (t >= 0.0 && t <= best_t) {
				const SimdDVec3 rt = r0 + disp * t; const double re = SimdDVec3::dot(rt, d1), rf = SimdDVec3::dot(rt, d2);
				const double ui = (-re * e + b * rf) / n_sq, vi = (a * rf - b * re) / n_sq;
				if (ui >= 0.0 && ui <= 1.0 && vi >= 0.0 && vi <= 1.0) {
					const SimdDVec3 pt_a = a0 + disp * t + d1 * ui, n = ((b0 + d2 * vi) - pt_a).normalized_or(-nu * sgn);
					best = LocalSweepHit{true, false, t, SubShapeId::empty(), SubShapeId::empty(), pt_a + n * ra, n};
				}
			}
		}
	}
	return best;
}
[[nodiscard]] SimdDVec3 obb_support_f64(SimdDVec3 c, const SimdDVec3 u[3], SimdDVec3 h, SimdDVec3 dir) noexcept {
	return c + u[0] * (SimdDVec3::dot(dir, u[0]) >= 0.0 ? h.x() : -h.x()) + u[1] * (SimdDVec3::dot(dir, u[1]) >= 0.0 ? h.y() : -h.y()) + u[2] * (SimdDVec3::dot(dir, u[2]) >= 0.0 ? h.z() : -h.z());
}
[[nodiscard]] bool obb_sat_sweep_f64(SimdDVec3 ca, const SimdDVec3 ua[3], SimdDVec3 ha_v, SimdDVec3 disp, SimdDVec3 cb, const SimdDVec3 ub[3], SimdDVec3 hb_v, double max_t, bool exact_hit, LocalSweepHit &out, double rb_a = 0.0, double rb_b = 0.0, bool *out_resolved = nullptr, double *out_t_enter = nullptr) noexcept {
	if (out_resolved != nullptr) *out_resolved = false;
	if (out_t_enter != nullptr) *out_t_enter = 0.0;
	const SimdDVec3 rel = ca - cb; const double ha[3] = {ha_v.x(), ha_v.y(), ha_v.z()}, hb[3] = {hb_v.x(), hb_v.y(), hb_v.z()}, r_sph = rb_a + rb_b;
	double abs_r[3][3], ta[3], da[3], tb[3], db[3];
	for (int i = 0; i < 3; ++i) { ta[i] = SimdDVec3::dot(rel, ua[i]); da[i] = SimdDVec3::dot(disp, ua[i]); tb[i] = SimdDVec3::dot(rel, ub[i]); db[i] = SimdDVec3::dot(disp, ub[i]); for (int j = 0; j < 3; ++j) abs_r[i][j] = std::abs(SimdDVec3::dot(ua[i], ub[j])); }
	double t_enter = 0.0, t_exit = max_t, best_v = 1.0, min_pen = 1.0e30, raw_pen = 1.0e30; bool has_enter = false; int best_kind = -1;
	SimdDVec3 best_axis = SimdDVec3::unit_y(), ov_axis = SimdDVec3::unit_y();
	const auto test = [&](double p, double v, double r_sum, SimdDVec3 axis, double l_sq, double bias, int kind) noexcept -> bool {
		if (std::abs(v) <= kDirEps) { if (std::abs(p) > r_sum) return false; }
		else { double t0 = (-r_sum - p) / v, t1 = (r_sum - p) / v; if (t0 > t1) std::swap(t0, t1); if (t0 > t_enter) { t_enter = t0; has_enter = true; best_axis = axis; best_v = v; best_kind = kind; } if (t1 < t_exit) t_exit = t1; if (t_enter > t_exit) return false; }
		if (exact_hit && !has_enter) { const double rp = (r_sum - std::abs(p)) * ((l_sq == 1.0) ? 1.0 : (1.0 / std::sqrt(l_sq))), bp = rp * bias; if (bp < min_pen) { min_pen = bp; raw_pen = rp; ov_axis = axis; } }
		return true;
	};
	for (int i = 0; i < 3; ++i) if (!test(ta[i], da[i], ha[i] + hb[0] * abs_r[i][0] + hb[1] * abs_r[i][1] + hb[2] * abs_r[i][2] + r_sph, ua[i], 1.0, 1.0, i)) return false;
	for (int j = 0; j < 3; ++j) if (!test(tb[j], db[j], hb[j] + ha[0] * abs_r[0][j] + ha[1] * abs_r[1][j] + ha[2] * abs_r[2][j] + r_sph, ub[j], 1.0, 1.0, 3 + j)) return false;
	for (int i = 0; i < 3; ++i) {
		const int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
		for (int j = 0; j < 3; ++j) {
			const SimdDVec3 L = SimdDVec3::cross(ua[i], ub[j]); const double l_sq = L.length_sq(); if (l_sq < 1.0e-12) continue;
			const int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
			if (!test(SimdDVec3::dot(rel, L), SimdDVec3::dot(disp, L), ha[i1] * abs_r[i2][j] + ha[i2] * abs_r[i1][j] + hb[j1] * abs_r[i][j2] + hb[j2] * abs_r[i][j1] + (r_sph > 0.0 ? r_sph * std::sqrt(l_sq) : 0.0), L, l_sq, 1.001, 6)) return false;
		}
	}
	if (!exact_hit) {
		if (out_t_enter != nullptr) *out_t_enter = has_enter ? std::max(0.0, t_enter) : 0.0;
		if (out_resolved != nullptr && has_enter && t_enter >= 0.0 && t_enter <= max_t && best_kind >= 0 && best_kind < 6) {
			const SimdDVec3 n = ((best_v > 0.0) ? best_axis : -best_axis).normalized_or(SimdDVec3::unit_y()), ca_t = ca + disp * t_enter;
			if (best_kind >= 3) {
				const int j = best_kind - 3, t1 = (j + 1) % 3, t2 = (j + 2) % 3;
				const SimdDVec3 pa = obb_support_f64(ca_t, ua, ha_v, n), dp = pa - cb;
				if (std::abs(SimdDVec3::dot(dp, ub[t1])) <= hb[t1] && std::abs(SimdDVec3::dot(dp, ub[t2])) <= hb[t2]) {
					out = LocalSweepHit{true, false, t_enter, SubShapeId::empty(), SubShapeId::empty(), pa + n * rb_a, n}; *out_resolved = true;
				}
			} else {
				const int i = best_kind, t1 = (i + 1) % 3, t2 = (i + 2) % 3;
				const SimdDVec3 pb = obb_support_f64(cb, ub, hb_v, -n), dp = pb - ca_t;
				if (std::abs(SimdDVec3::dot(dp, ua[t1])) <= ha[t1] && std::abs(SimdDVec3::dot(dp, ua[t2])) <= ha[t2]) {
					out = LocalSweepHit{true, false, t_enter, SubShapeId::empty(), SubShapeId::empty(), pb - n * rb_b, n}; *out_resolved = true;
				}
			}
		}
		return true;
	}
	const double sep_eps = 1.0e-4 * disp.length();
	if (!has_enter) {
		SimdDVec3 n = ov_axis.normalized_or(SimdDVec3::unit_y()); if (SimdDVec3::dot(-rel, n) < 0.0) n = -n;
		const SimdDVec3 cp = (obb_support_f64(ca, ua, ha_v, n) + obb_support_f64(cb, ub, hb_v, -n)) * 0.5;
		out = eval_initial_dist(-raw_pen, n, disp, cp, sep_eps);
		return out.hit || out.initial_overlap;
	}
	if (t_enter < 0.0 || t_enter > max_t) return false;
	const SimdDVec3 n = ((best_v > 0.0) ? best_axis : -best_axis).normalized_or(SimdDVec3::unit_y());
	out = LocalSweepHit{true, false, t_enter, SubShapeId::empty(), SubShapeId::empty(), (obb_support_f64(ca + disp * t_enter, ua, ha_v, n) + obb_support_f64(cb, ub, hb_v, -n)) * 0.5, n};
	return true;
}

[[nodiscard]] LocalSweepHit sweep_affine_against_affine(
	const AffineSupport &sup_a, SimdDVec3 disp_a, const AffineSupport &sup_b, double max_t) noexcept {
	LocalSweepHit out; float ra = 0.0f, rb = 0.0f;
	const bool a_sph = is_pure_uniform_sphere(sup_a, ra), b_sph = is_pure_uniform_sphere(sup_b, rb);
	if (a_sph && b_sph) return sweep_sphere_sphere_f64(SimdDVec3::from_vec3f(sup_a.tf.translation()), ra, disp_a, SimdDVec3::from_vec3f(sup_b.tf.translation()), rb, max_t);
	SimdDVec3 box_c_a, box_u_a[3], core_he_a, box_c_b, box_u_b[3], core_he_b; double rb_box_a = 0.0, rb_box_b = 0.0;
	const bool a_box = !a_sph && try_decompose_obb_f64(sup_a, box_c_a, box_u_a, core_he_a, rb_box_a), b_box = !b_sph && try_decompose_obb_f64(sup_b, box_c_b, box_u_b, core_he_b, rb_box_b);
	if (a_sph && b_box) return sweep_sphere_obb_f64(SimdDVec3::from_vec3f(sup_a.tf.translation()), ra, disp_a, box_c_b, box_u_b, core_he_b, rb_box_b, max_t);
	if (b_sph && a_box) return swap_local_hit(sweep_sphere_obb_f64(SimdDVec3::from_vec3f(sup_b.tf.translation()), rb, -disp_a, box_c_a, box_u_a, core_he_a, rb_box_a, max_t), disp_a);
	double sat_t_enter = -1.0;
	if (a_box && b_box) {
		const bool exact = (rb_box_a <= 1.0e-12 && rb_box_b <= 1.0e-12); bool resolved = false; double te = 0.0;
		const bool may_hit = obb_sat_sweep_f64(box_c_a, box_u_a, core_he_a, disp_a, box_c_b, box_u_b, core_he_b, max_t, exact, out, rb_box_a, rb_box_b, &resolved, &te);
		if (exact || resolved || !may_hit) return out;
		sat_t_enter = te;
	}
	SimdDVec3 cap_a0, cap_a1, cap_b0, cap_b1; double cap_ra = 0.0, cap_rb = 0.0;
	const bool a_cap = !a_sph && !a_box && try_decompose_capsule_f64(sup_a, cap_a0, cap_a1, cap_ra), b_cap = !b_sph && !b_box && try_decompose_capsule_f64(sup_b, cap_b0, cap_b1, cap_rb);
	if (a_sph && b_cap) return sweep_sphere_capsule_f64(SimdDVec3::from_vec3f(sup_a.tf.translation()), ra, disp_a, cap_b0, cap_b1, cap_rb, max_t);
	if (b_sph && a_cap) return swap_local_hit(sweep_sphere_capsule_f64(SimdDVec3::from_vec3f(sup_b.tf.translation()), rb, -disp_a, cap_a0, cap_a1, cap_ra, max_t), disp_a);
	if (a_cap && b_cap) return sweep_capsule_capsule_f64(cap_a0, cap_a1, cap_ra, disp_a, cap_b0, cap_b1, cap_rb, max_t);
	auto cap_vs_box_ok = [&](SimdDVec3 c0, SimdDVec3 c1, double cr, SimdDVec3 bc, const SimdDVec3 bu[3], SimdDVec3 bhe, double br, SimdDVec3 d) noexcept {
		const SimdDVec3 ax = (c1 - c0).normalized_or(SimdDVec3::unit_y()), px = perpendicular_d(ax), cu[3] = {px, ax, SimdDVec3::cross(px, ax).normalized_or(SimdDVec3::unit_z())};
		LocalSweepHit tmp; return obb_sat_sweep_f64((c0 + c1) * 0.5, cu, SimdDVec3(0.0, (c1 - c0).length() * 0.5, 0.0), d, bc, bu, bhe, max_t, false, tmp, cr, br);
	};
	if (a_cap && b_box && (!cap_vs_box_ok(cap_a0, cap_a1, cap_ra, box_c_b, box_u_b, core_he_b, rb_box_b, disp_a) || sweep_capsule_obb_f64(cap_a0, cap_a1, cap_ra, disp_a, box_c_b, box_u_b, core_he_b, rb_box_b, max_t, out))) return out;
	if (a_box && b_cap && (!cap_vs_box_ok(cap_b0, cap_b1, cap_rb, box_c_a, box_u_a, core_he_a, rb_box_a, -disp_a) || sweep_capsule_obb_f64(cap_b0, cap_b1, cap_rb, -disp_a, box_c_a, box_u_a, core_he_a, rb_box_a, max_t, out))) return swap_local_hit(out, disp_a);
	const SupportFn fn_a = sup_a.as_support(), fn_b = sup_b.as_support();
	double t_enter = sat_t_enter, t_exit = max_t;
	if (t_enter < 0.0) { SimdDVec3 a_min, a_max, b_min, b_max; compute_support_aabb(fn_a, a_min, a_max); compute_support_aabb(fn_b, b_min, b_max); if (!ray_slab_d(SimdDVec3::zero(), disp_a, b_min - a_max, b_max - a_min, max_t, t_enter, t_exit)) return out; }
	const double disp_len = disp_a.length(), sep_eps = 1.0e-4 * disp_len;
	if (t_enter <= 0.0) {
		const geom::GjkResult gjk = geom::gjk_closest_points(fn_a, fn_b, (sup_b.tf.translation() - sup_a.tf.translation()).normalized_or(SimdVec3::unit_x()), 1.0e-5f, 64u);
		if (gjk.intersecting) { const geom::EpaResult epa = geom::epa_penetration(fn_a, fn_b, gjk, 2.0e-5f, 64u); if (epa.valid && epa.penetration > kOverlapEps) { const SimdDVec3 n = SimdDVec3::from_vec3f(epa.normal).normalized_or(SimdDVec3::zero()); if (n.length_sq() > 1.0e-12) return LocalSweepHit{SimdDVec3::dot(disp_a, n) > sep_eps, true, 0.0, SubShapeId::empty(), SubShapeId::empty(), SimdDVec3::from_vec3f((epa.point_a + epa.point_b) * 0.5f), n}; } }
	}
	const double t_shift = (t_enter > 0.0) ? std::max(0.0, t_enter - ((disp_len > kDirEps) ? (0.01 / disp_len) : 0.0)) : 0.0, rem_t = max_t - t_shift; if (rem_t < 0.0) return out;
	AffineSupport shifted_a = sup_a; shifted_a.tf.c[3] = (sup_a.tf.translation() + (disp_a * t_shift).to_vec3f()).to_vec4(1.0f);
	const geom::ShapeCastResult res = geom::gjk_cast_shape(shifted_a.as_support(), fn_b, (disp_a * rem_t).to_vec3f(), 1.0e-5f, 64u); if (!res.hit || res.t < 0.0f || res.t > 1.0f) return out;
	const double t_total = t_shift + static_cast<double>(res.t) * rem_t; if (t_total > max_t) return out;
	const SimdDVec3 n = SimdDVec3::from_vec3f(res.normal).normalized_or(SimdDVec3::zero()); if (n.length_sq() <= 1.0e-12 || (t_total <= 0.0 && (disp_len <= kDirEps || SimdDVec3::dot(disp_a, n) <= sep_eps))) return out;
	return LocalSweepHit{true, false, t_total, SubShapeId::empty(), SubShapeId::empty(), SimdDVec3::from_vec3f((res.point_a + res.point_b) * 0.5f), n};
}
[[nodiscard]] LocalSweepHit sweep_sphere_triangle_f64(SimdDVec3 ca, double ra, SimdDVec3 disp, SimdDVec3 v0, SimdDVec3 v1, SimdDVec3 v2, double max_t) noexcept {
	const SimdDVec3 n_raw = SimdDVec3::cross(v1 - v0, v2 - v0); if (n_raw.length_sq() <= 1.0e-24) return {};
	const SimdDVec3 tri_n = n_raw.normalized(), face_n = (SimdDVec3::dot(ca - v0, tri_n) >= 0.0) ? tri_n : -tri_n;
	const SimdDVec3 e0 = v1 - v0, e1 = v2 - v0, ap = ca - v0;
	const double d1 = SimdDVec3::dot(e0, ap), d2 = SimdDVec3::dot(e1, ap), d3 = SimdDVec3::dot(e0, ca - v1), d4 = SimdDVec3::dot(e1, ca - v1);
	const double d5 = SimdDVec3::dot(e0, ca - v2), d6 = SimdDVec3::dot(e1, ca - v2), vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
	SimdDVec3 cp = v0;
	if (d1 <= 0.0 && d2 <= 0.0) cp = v0;
	else if (d3 >= 0.0 && d4 <= d3) cp = v1;
	else if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) cp = v0 + e0 * (d1 / (d1 - d3));
	else if (d6 >= 0.0 && d5 <= d6) cp = v2;
	else if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) cp = v0 + e1 * (d2 / (d2 - d6));
	else if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) cp = v1 + (v2 - v1) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
	else { const double inv = 1.0 / (va + vb + vc); cp = v0 + e0 * (vb * inv) + e1 * (vc * inv); }
	const SimdDVec3 diff = ca - cp; const double dist0_sq = diff.length_sq(), sep_eps = 1.0e-4 * disp.length();
	if (dist0_sq <= 1.0e-24) return eval_initial_dist(-1.0, -face_n, disp, ca, sep_eps);
	const double dist0 = std::sqrt(dist0_sq), sd0 = dist0 - ra;
	if (sd0 <= 0.0) return eval_initial_dist(sd0, -diff / dist0, disp, cp, sep_eps);
	bool found = false; double best_t = max_t + 1.0; SimdDVec3 best_n = -face_n, best_cp = cp;
	const double vn_p = SimdDVec3::dot(disp, -face_n), sd_p = SimdDVec3::dot(ca - v0, face_n);
	if (vn_p > kDirEps && sd_p >= ra) {
		const double t = (sd_p - ra) / vn_p;
		if (t >= 0.0 && t <= max_t && t < best_t) {
			const SimdDVec3 ph = ca + disp * t - face_n * ra;
			const auto side = [&](SimdDVec3 a, SimdDVec3 b) noexcept { const SimdDVec3 ed = b - a; return SimdDVec3::dot(SimdDVec3::cross(ed, ph - a), tri_n) >= -1.0e-9 * ed.length(); };
			if (side(v0, v1) && side(v1, v2) && side(v2, v0)) { found = true; best_t = t; best_n = -face_n; best_cp = ph; }
		}
	}
	const SimdDVec3 ev[3] = {v0, v1, v2}; const double r2 = ra * ra, a_all = disp.length_sq();
	for (int i = 0; i < 3; ++i) {
		const SimdDVec3 a_p = ev[i], b_p = ev[(i + 1) % 3], ab = b_p - a_p; const double ab_sq = ab.length_sq();
		if (ab_sq > 1.0e-24) {
			const SimdDVec3 u = ab / std::sqrt(ab_sq), oc = ca - a_p, ocp = oc - u * SimdDVec3::dot(oc, u), dp = disp - u * SimdDVec3::dot(disp, u);
			const double ae = dp.length_sq(), be = SimdDVec3::dot(ocp, dp);
			if (ae > kDirEps && be < 0.0) {
				const double disc = be * be - ae * (ocp.length_sq() - r2);
				if (disc >= 0.0) {
					const double t = (-be - std::sqrt(disc)) / ae; const SimdDVec3 ht = ca + disp * t; const double s = SimdDVec3::dot(ht - a_p, ab) / ab_sq;
					if (t >= 0.0 && t <= max_t && t < best_t && s >= 0.0 && s <= 1.0) { const SimdDVec3 ec = a_p + ab * s; found = true; best_t = t; best_cp = ec; best_n = (ec - ht).normalized_or(-face_n); }
				}
			}
		}
		const SimdDVec3 ocv = ca - a_p; const double bv = SimdDVec3::dot(ocv, disp);
		if (a_all > kDirEps && bv < 0.0) {
			const double disc = bv * bv - a_all * (ocv.length_sq() - r2); if (disc < 0.0) continue; const double t = (-bv - std::sqrt(disc)) / a_all;
			if (t >= 0.0 && t <= max_t && t < best_t) { found = true; best_t = t; best_cp = a_p; best_n = (a_p - (ca + disp * t)).normalized_or(-face_n); }
		}
	}
	return found ? LocalSweepHit{true, false, best_t, SubShapeId::empty(), SubShapeId::empty(), best_cp, best_n} : LocalSweepHit{};
}

[[nodiscard]] LocalSweepHit sweep_affine_against_sdf(const AffineSupport &sup_a, SimdDVec3 disp_a, const geom::SdfVolume &sdf, double max_t) noexcept {
	if (!sdf.is_initialized()) return {};
	SimdDVec3 a_min, a_max; compute_support_aabb(sup_a.as_support(), a_min, a_max);
	const SimdDVec3 a_origin = SimdDVec3::from_vec3f(sup_a.tf.translation()), a_ext = SimdDVec3::max((a_max - a_origin).abs(), (a_origin - a_min).abs());
	double t_start = 0.0, t_end = max_t;
	if (sdf.background_value() >= 0.0f) {
		const LocalBounds ab = sdf.active_bounds(); if (!ab.is_valid()) return {};
		const SimdDVec3 pad = a_ext + SimdDVec3::splat(static_cast<double>(sdf.voxel_size()));
		if (!ray_slab_d(a_origin, disp_a, SimdDVec3::from_vec3f(ab.min) - pad, SimdDVec3::from_vec3f(ab.max) + pad, max_t, t_start, t_end)) return {};
	}
	const double disp_len = disp_a.length(), sep_eps = 1.0e-4 * disp_len;
	const SimdVec3 lead_dir = (disp_len > kDirEps) ? (disp_a / disp_len).to_vec3f() : SimdVec3::unit_y();
	const auto eval_clearance = [&](double t, geom::SdfSample &out_s, SimdVec3 &out_p) noexcept -> float {
		const SimdVec3 c = (a_origin + disp_a * t).to_vec3f(); AffineSupport sh = sup_a; sh.tf.c[3] = c.to_vec4(1.0f);
		const SupportFn fn = sh.as_support(); float best_d = 1.0e30f; out_s = {}; out_p = c;
		auto test_sample = [&](SimdVec3 q, float r_off, SimdVec3 dir_hint) noexcept {
			const geom::SdfSample sc = sdf.sample_sdf(q); if (!sc.valid) return;
			if (sc.distance < best_d && (sc.distance <= 0.0f || r_off == 0.0f)) { best_d = sc.distance; out_s = sc; out_p = q; }
			const SimdVec3 pd = (sc.normal.length_sq() >= 1.0e-8f) ? -sc.normal : dir_hint;
			const SimdVec3 sp = (r_off >= 0.0f) ? (q + pd * r_off) : fn(pd); const geom::SdfSample ss = sdf.sample_sdf(sp);
			if (ss.valid && ss.distance < best_d) { best_d = ss.distance; out_s = ss; out_p = sp; }
		};
		const ShapeKind k = sup_a.prim ? sup_a.prim->kind : ShapeKind::Empty;
		if (k == ShapeKind::Capsule || k == ShapeKind::TaperedCapsule) {
			const bool tap = (k == ShapeKind::TaperedCapsule);
			const float hh = tap ? sup_a.prim->data.tapered_capsule.half_height : sup_a.prim->data.capsule.half_height;
			const float rt = tap ? sup_a.prim->data.tapered_capsule.top_radius : sup_a.prim->data.capsule.radius;
			const float rb = tap ? sup_a.prim->data.tapered_capsule.bottom_radius : sup_a.prim->data.capsule.radius;
			const auto sample_cap = [&](float y, float r) noexcept {
				const SimdVec3 q = sh.tf.transform_point(SimdVec3(0.0f, y, 0.0f)); const geom::SdfSample sc = sdf.sample_sdf(q); if (!sc.valid) return;
				const SimdVec3 pd = (sc.normal.length_sq() >= 1.0e-8f) ? -sc.normal : lead_dir, mtd = sh.tf_t3.transform_dir(pd); const float ml = mtd.length();
				const SimdVec3 sp = q + ((ml > 1.0e-8f) ? sh.tf.transform_dir(mtd / ml) : pd) * r; const geom::SdfSample ss = sdf.sample_sdf(sp);
				if (ss.valid && ss.distance < best_d) { best_d = ss.distance; out_s = ss; out_p = sp; }
				else if (sc.distance <= 0.0f && sc.distance < best_d) { best_d = sc.distance; out_s = sc; out_p = q; }
			};
			sample_cap(-hh, rb); sample_cap(hh, rt); test_sample(c, -1.0f, lead_dir);
		} else test_sample(c, -1.0f, lead_dir);
		return best_d;
	};
	geom::SdfSample s0{}; SimdVec3 p0{}; const float d0 = eval_clearance(t_start, s0, p0);
	if (s0.valid && d0 < -kOverlapEps && t_start <= 0.0) {
		if (s0.normal.length_sq() < 1.0e-8f) return {};
		const SimdDVec3 grad = SimdDVec3::from_vec3f(s0.normal).normalized();
		return LocalSweepHit{SimdDVec3::dot(disp_a, grad) < -sep_eps, true, 0.0, SubShapeId::empty(), geom::SdfVolume::encode_brick_sub_shape_id(sdf.world_to_brick(p0)), SimdDVec3::from_vec3f(p0 - s0.normal * s0.distance), -grad};
	}
	if (disp_len <= kDirEps) return {};
	const float voxel = sdf.voxel_size(), min_step = 0.2f * voxel, max_step = std::max(0.5f * voxel, static_cast<float>(0.15 * a_ext.length()));
	double t_curr = t_start, t_prev = t_start; float d_prev = d0; bool prev_valid = s0.valid;
	for (int step = 0; step < 4096 && t_curr <= t_end; ++step) {
		geom::SdfSample s{}; SimdVec3 p{}; const float d = eval_clearance(t_curr, s, p);
		if (s.valid && d <= 0.0f) {
			double lo = prev_valid ? t_prev : t_curr, hi = t_curr; geom::SdfSample s_hi = s; SimdVec3 p_hi = p;
			if (prev_valid && d_prev > 0.0f) for (int it = 0; it < 10; ++it) { const double mid = 0.5 * (lo + hi); geom::SdfSample sm{}; SimdVec3 pm{}; if (eval_clearance(mid, sm, pm) <= 0.0f && sm.valid) { hi = mid; s_hi = sm; p_hi = pm; } else lo = mid; }
			if (s_hi.normal.length_sq() < 1.0e-8f) return {};
			const SimdDVec3 n = -SimdDVec3::from_vec3f(s_hi.normal).normalized();
			if (hi <= 0.0 && SimdDVec3::dot(disp_a, n) <= sep_eps) return {};
			return LocalSweepHit{true, false, hi, SubShapeId::empty(), geom::SdfVolume::encode_brick_sub_shape_id(sdf.world_to_brick(p_hi)), SimdDVec3::from_vec3f(p_hi - s_hi.normal * s_hi.distance), n};
		}
		prev_valid = s.valid; t_prev = t_curr; d_prev = d;
		if (t_curr >= t_end) break;
		const double next_t = std::min(t_end, t_curr + static_cast<double>(s.valid ? std::clamp(d * 0.8f, min_step, max_step) : (0.5f * voxel)) / disp_len);
		if (next_t == t_curr) break; t_curr = next_t;
	}
	return {};
}
[[nodiscard]] LocalSweepHit sweep_affine_against_spherical_terrain(const AffineSupport &sup_a, SimdDVec3 a_origin, SimdDVec3 disp_a, const geom::SphericalHeightField &st, double max_t) noexcept {
	if (!st.is_initialized()) return {};
	AffineSupport sh = sup_a; sh.tf.c[3] = SimdVec3::zero().to_vec4(1.0f); const SupportFn fn = sh.as_support();
	SimdDVec3 a_min, a_max; compute_support_aabb(fn, a_min, a_max);
	const double a_rad = SimdDVec3::max(a_min.abs(), a_max.abs()).length(), disp_len = disp_a.length(), sep_eps = 1.0e-4 * disp_len;
	const double r_outer = st.max_radius_m() + a_rad + std::max(1.0e-3, st.max_radius_m() * 1.0e-9); double t_start = 0.0, t_end = max_t;
	if (disp_len > kDirEps) {
		const SimdDVec3 ud = disp_a / disp_len; const double b = SimdDVec3::dot(a_origin, ud), d2 = (a_origin - ud * b).length_sq(); if (d2 > r_outer * r_outer) return {};
		const double hc = std::sqrt(std::max(0.0, r_outer * r_outer - d2)); t_start = std::max(0.0, (-b - hc) / disp_len); t_end = std::min(max_t, (-b + hc) / disp_len); if (t_start > t_end) return {};
	}
	const auto eval_sdf = [&](double t, SimdDVec3 &out_dir) noexcept -> double {
		const SimdDVec3 c = a_origin + disp_a * t, rad = c.normalized_or(SimdDVec3::unit_y()), sp = c + SimdDVec3::from_vec3f(fn((-rad).to_vec3f()));
		const double r = sp.length(); out_dir = (r > 1.0e-12) ? (sp / r) : rad; return (r > 1.0e-12) ? (r - st.sample_radius(out_dir)) : -st.min_radius_m();
	};
	SimdDVec3 dir0; const double d0 = eval_sdf(t_start, dir0);
	if (d0 <= 0.0) {
		const SimdDVec3 n = -st.sample_normal(dir0), cp = dir0 * st.sample_radius(dir0);
		if (t_start <= 0.0 && d0 < -static_cast<double>(kOverlapEps)) return LocalSweepHit{SimdDVec3::dot(disp_a, n) > sep_eps, true, 0.0, SubShapeId::empty(), SubShapeId::empty(), cp, n};
		return (t_start > 0.0 || SimdDVec3::dot(disp_a, n) > sep_eps) ? LocalSweepHit{true, false, t_start, SubShapeId::empty(), SubShapeId::empty(), cp, n} : LocalSweepHit{};
	}
	if (disp_len <= kDirEps) return {};
	const double cell_arc = (0.5 * units::kPi / static_cast<double>(std::max(1u, st.face_resolution() - 1u))) * st.base_radius_m();
	const double min_step = std::max(1.0e-3, std::min(0.05 * cell_arc, st.base_radius_m() * 1.0e-6)), max_step = std::max(min_step, 0.25 * cell_arc);
	double t_curr = t_start, d_curr = d0;
	for (int step = 0; step < 4096 && t_curr < t_end; ++step) {
		const double t_next = std::min(t_end, t_curr + std::clamp(0.45 * d_curr, min_step, max_step) / disp_len); if (t_next == t_curr) break;
		SimdDVec3 d_dir; const double d = eval_sdf(t_next, d_dir);
		if (d <= 0.0) {
			double lo = t_curr, hi = t_next; SimdDVec3 dir_hi = d_dir;
			for (int it = 0; it < 24; ++it) { const double mid = 0.5 * (lo + hi); SimdDVec3 dm; if (eval_sdf(mid, dm) <= 0.0) { hi = mid; dir_hi = dm; } else lo = mid; }
			const SimdDVec3 n = -st.sample_normal(dir_hi);
			return (hi > 0.0 || SimdDVec3::dot(disp_a, n) > sep_eps) ? LocalSweepHit{true, false, hi, SubShapeId::empty(), SubShapeId::empty(), dir_hi * st.sample_radius(dir_hi), n} : LocalSweepHit{};
		}
		t_curr = t_next; d_curr = d;
	}
	return {};
}

[[nodiscard]] LocalSweepHit sweep_affine_against_shape(
	const AffineSupport &sup_a_parent, SimdDVec3 disp_a_parent,
	const ShapeRecord *rec_b, const ShapeStore &shapes, const LocalFrame64 &tf_b,
	double max_t, uint32_t depth = 0u) noexcept {
	LocalSweepHit out;
	if (rec_b == nullptr || rec_b->kind == ShapeKind::Empty || depth >= kMaxShapeDepth || !has_valid_scale(tf_b.scale)) return out;
	const bool unit_s = is_unit_scale(tf_b.scale);
	const auto make_b_tf = [&]() noexcept {
		const SimdMat44 rt = SimdMat44::from_rotation_translation(tf_b.rot.to_quat_f32(), tf_b.pos.to_vec3f());
		return unit_s ? rt : (rt * SimdMat44::scale(tf_b.scale.to_vec3f()));
	};
	if (rec_b->kind == ShapeKind::Plane) return sweep_support_against_plane(sup_a_parent.as_support(), disp_a_parent, rec_b->primitive.data.plane, tf_b, max_t);
	if (is_solid_only_primitive(rec_b->kind) || rec_b->kind == ShapeKind::ConvexHull) {
		AffineSupport sup_b{};
		if (rec_b->kind == ShapeKind::ConvexHull) { sup_b.hull = shapes.hull(rec_b->payload_index); if (!sup_b.hull || !sup_b.hull->valid()) return out; }
		else sup_b.prim = &rec_b->primitive;
		sup_b.tf = make_b_tf(); sup_b.tf_t3 = sup_b.tf.transposed_3x3();
		return sweep_affine_against_affine(sup_a_parent, disp_a_parent, sup_b, max_t);
	}
	if (rec_b->kind == ShapeKind::Scaled || rec_b->kind == ShapeKind::Transformed || rec_b->kind == ShapeKind::OffsetCom) {
		LocalFrame64 child = tf_b;
		if (rec_b->kind == ShapeKind::Scaled) child.scale = tf_b.scale * SimdDVec3::from_vec3f(rec_b->decorator.scale);
		else if (rec_b->kind == ShapeKind::Transformed) {
			child.pos = tf_b.to_parent_point(SimdDVec3::from_vec3f(rec_b->decorator.translation));
			child.rot = (tf_b.rot * DQuat::from_quat_f32(rec_b->decorator.rotation)).normalized();
		} else child.pos = tf_b.to_parent_point(-SimdDVec3::from_vec3f(rec_b->decorator.com_offset));
		return sweep_affine_against_shape(sup_a_parent, disp_a_parent, shapes.find(rec_b->decorator.child), shapes, child, max_t, depth + 1u);
	}
	const auto to_b_local = [&](const AffineSupport &src) noexcept {
		AffineSupport dst = src;
		const DQuat rq = tf_b.rot.conjugate();
		const SimdMat44 inv_rt = SimdMat44::from_rotation_translation(rq.to_quat_f32(), rq.rotate(-tf_b.pos).to_vec3f());
		dst.tf = unit_s ? (inv_rt * src.tf) : (SimdMat44::scale(SimdDVec3(1.0 / tf_b.scale.x(), 1.0 / tf_b.scale.y(), 1.0 / tf_b.scale.z()).to_vec3f()) * inv_rt * src.tf);
		dst.tf_t3 = dst.tf.transposed_3x3(); return dst;
	};
	const auto lift = [&](LocalSweepHit h) noexcept {
		if (h.hit || h.initial_overlap) { h.contact_point = tf_b.to_parent_point(h.contact_point); h.normal = tf_b.to_parent_normal(h.normal); }
		return h;
	};
	const auto swept_local_box = [&](const AffineSupport &sup, SimdDVec3 disp, double t_max) noexcept {
		SimdDVec3 mn, mx; compute_support_aabb(sup.as_support(), mn, mx);
		return LocalBounds{SimdDVec3::min(mn, mn + disp * t_max).to_vec3f(), SimdDVec3::max(mx, mx + disp * t_max).to_vec3f()};
	};
	const AffineSupport sup_a_b = to_b_local(sup_a_parent);
	const SimdDVec3 disp_b = unit_s ? tf_b.rot.inv_rotate(disp_a_parent) : tf_b.to_child_dir(disp_a_parent);
	LocalSweepHit best, first_outward; double best_t = max_t;
	float ra_b = 0.0f; const bool a_sph = is_pure_uniform_sphere(sup_a_b, ra_b);
	const auto test_tri = [&](SimdVec3 v0, SimdVec3 v1, SimdVec3 v2, SubShapeId sub_id) noexcept {
		LocalSweepHit cand;
		if (a_sph) cand = sweep_sphere_triangle_f64(SimdDVec3::from_vec3f(sup_a_b.tf.translation()), static_cast<double>(ra_b), disp_b,
			SimdDVec3::from_vec3f(v0), SimdDVec3::from_vec3f(v1), SimdDVec3::from_vec3f(v2), best_t);
		else { const ConvexPrimitive tri = ConvexPrimitive::make_triangle(v0, v1, v2); AffineSupport sup_t{}; sup_t.prim = &tri; cand = sweep_affine_against_affine(sup_a_b, disp_b, sup_t, best_t); }
		cand.sub_b = sub_id; (void)consider_hit(best, first_outward, best_t, cand);
	};
	if (rec_b->kind == ShapeKind::Compound) {
		const geom::CompoundLayout *comp = shapes.compound(rec_b->payload_index); if (comp == nullptr || comp->empty()) return out;
		const auto visit_child = [&](uint32_t c_idx) noexcept {
			const geom::CompoundChild &ch = comp->child(c_idx);
			LocalSweepHit cand = sweep_affine_against_shape(sup_a_b, disp_b, shapes.find(ch.shape), shapes, {SimdDVec3::from_vec3f(ch.pos), DQuat::from_quat_f32(ch.rot), SimdDVec3::from_vec3f(ch.scale)}, best_t, depth + 1u);
			if (cand.hit || cand.initial_overlap) cand.sub_b = comp->encode_child_sub_shape(c_idx, cand.sub_b);
			(void)consider_hit(best, first_outward, best_t, cand);
		};
		if (comp->child_count() <= 4u) { for (uint32_t i = 0u; i < comp->child_count(); ++i) if (comp->is_child_enabled(i)) visit_child(i); }
		else comp->query_aabb(swept_local_box(sup_a_b, disp_b, max_t), visit_child);
		return lift(best.hit ? best : first_outward);
	}
	if (rec_b->kind == ShapeKind::TriangleMesh) {
		const geom::TriangleMesh *mesh = shapes.mesh(rec_b->payload_index); if (mesh == nullptr || !mesh->valid()) return out;
		const auto verts = mesh->vertices();
		mesh->query_aabb(swept_local_box(sup_a_b, disp_b, max_t), [&](SubShapeId tri_id) noexcept { const auto &tri = mesh->get_triangle(tri_id); test_tri(verts[tri.i0], verts[tri.i1], verts[tri.i2], tri_id); });
		return lift(best.hit ? best : first_outward);
	}
	if (rec_b->kind == ShapeKind::HeightField) {
		const geom::HeightFieldGrid *hf = shapes.heightfield(rec_b->payload_index); if (hf == nullptr || !hf->is_initialized()) return out;
		hf->query_aabb_triangles(swept_local_box(sup_a_b, disp_b, max_t), [&](SimdVec3 v0, SimdVec3 v1, SimdVec3 v2, SubShapeId sub_id, MaterialId) noexcept { test_tri(v0, v1, v2, sub_id); });
		return lift(best.hit ? best : first_outward);
	}
	if (rec_b->kind == ShapeKind::SdfVolume) { const geom::SdfVolume *sdf = shapes.sdf(rec_b->payload_index); return (sdf != nullptr && sdf->is_initialized()) ? lift(sweep_affine_against_sdf(sup_a_b, disp_b, *sdf, max_t)) : out; }
	if (rec_b->kind == ShapeKind::SphericalTerrain) {
		const geom::SphericalHeightField *st = shapes.spherical_terrain(rec_b->payload_index);
		const SimdDVec3 a_orig_b = tf_b.rot.inv_rotate(SimdDVec3::from_vec3f(sup_a_parent.tf.translation()) - tf_b.pos) / tf_b.scale;
		return (st != nullptr && st->is_initialized()) ? lift(sweep_affine_against_spherical_terrain(sup_a_b, a_orig_b, disp_b, *st, max_t)) : out;
	}
	return out;
}
[[nodiscard]] LocalSweepHit sweep_shape_a_against_shape_b(
	const ShapeRecord *rec_a, const SimdMat44 &tf_a, SimdDVec3 disp_a_rel_b, const ShapeRecord *rec_b, const ShapeStore &shapes, const LocalFrame64 &tf_b, double max_t, uint32_t depth = 0u) noexcept {
	LocalSweepHit out; if (rec_a == nullptr || rec_a->kind == ShapeKind::Empty || depth >= kMaxShapeDepth) return out;
	if (is_solid_only_primitive(rec_a->kind) || rec_a->kind == ShapeKind::ConvexHull) {
		AffineSupport sup_a{}; if (rec_a->kind == ShapeKind::ConvexHull) { sup_a.hull = shapes.hull(rec_a->payload_index); if (!sup_a.hull || !sup_a.hull->valid()) return out; } else sup_a.prim = &rec_a->primitive;
		sup_a.tf = tf_a; sup_a.tf_t3 = tf_a.transposed_3x3(); return sweep_affine_against_shape(sup_a, disp_a_rel_b, rec_b, shapes, tf_b, max_t);
	}
	if (rec_a->kind == ShapeKind::Scaled || rec_a->kind == ShapeKind::Transformed || rec_a->kind == ShapeKind::OffsetCom) {
		const SimdMat44 delta = (rec_a->kind == ShapeKind::Scaled) ? SimdMat44::scale(rec_a->decorator.scale) : (rec_a->kind == ShapeKind::Transformed) ? SimdMat44::from_rotation_translation(rec_a->decorator.rotation, rec_a->decorator.translation) : SimdMat44::translation(-rec_a->decorator.com_offset);
		return sweep_shape_a_against_shape_b(shapes.find(rec_a->decorator.child), tf_a * delta, disp_a_rel_b, rec_b, shapes, tf_b, max_t, depth + 1u);
	}
	if (rec_a->kind == ShapeKind::Compound) {
		const geom::CompoundLayout *comp = shapes.compound(rec_a->payload_index); if (!comp || comp->empty()) return out;
		LocalSweepHit best, first_outward; double best_t = max_t;
		for (uint32_t i = 0u; i < comp->child_count(); ++i) {
			if (!comp->is_child_enabled(i)) continue; const geom::CompoundChild &ch = comp->child(i);
			const SimdMat44 cm = SimdMat44::from_rotation_translation(ch.rot, ch.pos);
			const SimdMat44 ctf = (ch.scale.x() == 1.0f && ch.scale.y() == 1.0f && ch.scale.z() == 1.0f) ? (tf_a * cm) : (tf_a * cm * SimdMat44::scale(ch.scale));
			LocalSweepHit cand = sweep_shape_a_against_shape_b(shapes.find(ch.shape), ctf, disp_a_rel_b, rec_b, shapes, tf_b, best_t, depth + 1u);
			if (cand.hit || cand.initial_overlap) cand.sub_a = comp->encode_child_sub_shape(i, cand.sub_a);
			(void)consider_hit(best, first_outward, best_t, cand);
		}
		return best.hit ? best : first_outward;
	}
	return out;
}
[[nodiscard]] bool bounds_sweep_overlap(const DQuat &rot_a, const LocalBounds &lb_a, SimdDVec3 rel_b, const DQuat &rot_b, const LocalBounds &lb_b, SimdDVec3 disp, double max_t) noexcept {
	SimdDVec3 ca, ha, cb, hb; compute_rotated_bounds(rot_a, lb_a, ca, ha); compute_rotated_bounds(rot_b, lb_b, cb, hb);
	const SimdDVec3 diff_c = (rel_b + cb) - ca, diff_he = ha + hb + SimdDVec3::splat(1.0e-4);
	double te = 0.0, tx = 0.0; return ray_slab_d(SimdDVec3::zero(), disp, diff_c - diff_he, diff_c + diff_he, max_t, te, tx);
}
} // namespace
SpaceBounds SweptCcd::compute_swept_bounds(const SpacePos &pos, const DQuat &rot, SimdDVec3 lin_vel, SimdDVec3 ang_vel, double dt, const LocalBounds &local_bounds) noexcept {
	if (!local_bounds.is_valid()) return SpaceBounds::empty();
	SpaceBounds b = SpaceBounds::from_local_bounds(pos, rot, local_bounds);
	if (dt <= 0.0) return b;
	const SimdDVec3 d = lin_vel * dt;
	if (ang_vel.length_sq() == 0.0) return SpaceBounds{b.center.translated(d * 0.5), b.half_extents + d.abs() * 0.5};
	const double r_orig = SimdDVec3::max(SimdDVec3::from_vec3f(local_bounds.min).abs(), SimdDVec3::from_vec3f(local_bounds.max).abs()).length();
	const double w_dt = ang_vel.length() * dt;
	if (w_dt >= 1.0) return SpaceBounds{pos.translated(d * 0.5), d.abs() * 0.5 + SimdDVec3::splat(r_orig)};
	b.expand_to_include(SpaceBounds::from_local_bounds(pos.translated(d), rot.integrate_angular_velocity(ang_vel, dt), local_bounds));
	b.pad(r_orig * w_dt);
	const SpaceBounds sph{pos.translated(d * 0.5), d.abs() * 0.5 + SimdDVec3::splat(r_orig)};
	const SimdDVec3 rel = sph.center - b.center, lo = SimdDVec3::max(-b.half_extents, rel - sph.half_extents), hi = SimdDVec3::min(b.half_extents, rel + sph.half_extents);
	return (lo.x() <= hi.x() && lo.y() <= hi.y() && lo.z() <= hi.z()) ? SpaceBounds{b.center.translated((lo + hi) * 0.5), (hi - lo) * 0.5} : sph;
}
bool SweptCcd::needs_ccd(const BodyStore &bodies, const ShapeStore &shapes, uint32_t slot, double dt) noexcept {
	if (slot >= bodies.size() || dt <= 0.0 || bodies.motion_types()[slot] == static_cast<uint8_t>(MotionType::Static) || bodies.motion_qualities()[slot] != static_cast<uint8_t>(MotionQuality::LinearCast)) return false;
	const ShapeRecord *rec = shapes.find(bodies.shapes()[slot]);
	return (rec != nullptr && rec->inner_radius > 0.0f) && (bodies.linear_velocities()[slot].length() * dt > 0.5 * static_cast<double>(rec->inner_radius));
}
CcdHit SweptCcd::sweep_convex_against_body(const ConvexPrimitive &shape_a, const SpacePos &start_a, const DQuat &rot_a, SimdDVec3 disp_a, uint32_t slot_b, const BodyStore &bodies, const ShapeStore &shapes, double max_t) noexcept {
	if (slot_b >= bodies.size() || max_t < 0.0 || !is_solid_only_primitive(shape_a.kind)) return {};
	const ShapeRecord *rec_b = shapes.find(bodies.shapes()[slot_b]);
	if (rec_b == nullptr || rec_b->kind == ShapeKind::Empty) return {};
	const SimdDVec3 rel_b = bodies.positions()[slot_b] - start_a; const DQuat rot_b = bodies.rotations()[slot_b];
	if (!is_unbounded_rec(shapes, rec_b) && !bounds_sweep_overlap(rot_a, geom::local_bounds(shape_a), rel_b, rot_b, rec_b->local_bounds, disp_a, max_t)) return {};
	AffineSupport sup_a{}; sup_a.prim = &shape_a; sup_a.tf = SimdMat44::from_quat(rot_a.to_quat_f32()); sup_a.tf_t3 = sup_a.tf.transposed_3x3();
	const LocalSweepHit local = sweep_affine_against_shape(sup_a, disp_a, rec_b, shapes, LocalFrame64{rel_b, rot_b, SimdDVec3(1.0, 1.0, 1.0)}, max_t);
	if (!local.hit && !local.initial_overlap) return {};
	return CcdHit{local.hit, local.initial_overlap, static_cast<float>(std::clamp(local.toi, 0.0, 1.0)), kInvalidIndex, slot_b, local.sub_a, local.sub_b, start_a.translated(local.contact_point), local.normal.normalized_or(SimdDVec3::unit_y()).to_vec3f()};
}
namespace {
[[nodiscard]] CcdHit sweep_body_pair_impl(uint32_t slot_a, uint32_t slot_b, const BodyStore &bodies, const ShapeStore &shapes, double dt, const SpaceBounds *bounds_a, const SpaceBounds *bounds_b, double max_t) noexcept {
	if (slot_a == slot_b || slot_a >= bodies.size() || slot_b >= bodies.size() || dt <= 0.0 || max_t < 0.0) return {};
	const ShapeRecord *rec_a = shapes.find(bodies.shapes()[slot_a]), *rec_b = shapes.find(bodies.shapes()[slot_b]);
	if (rec_a == nullptr || rec_b == nullptr || rec_a->kind == ShapeKind::Empty || rec_b->kind == ShapeKind::Empty) return {};
	const bool a_cvx = is_convex_rec(shapes, rec_a), b_cvx = is_convex_rec(shapes, rec_b); if (!a_cvx && !b_cvx) return {};
	const bool swapped = !a_cvx && b_cvx;
	const uint32_t sa = swapped ? slot_b : slot_a, sb = swapped ? slot_a : slot_b;
	const ShapeRecord *r_src = swapped ? rec_b : rec_a, *r_dst = swapped ? rec_a : rec_b;
	const SimdDVec3 rel_disp = (bodies.linear_velocities()[sa] - bodies.linear_velocities()[sb]) * dt;
	if (!is_unbounded_rec(shapes, r_dst)) {
		if (bounds_a != nullptr && bounds_b != nullptr) {
			if (!bounds_a->is_valid() || !bounds_b->is_valid()) return {};
			const SpaceBounds &b_src = swapped ? *bounds_b : *bounds_a, &b_dst = swapped ? *bounds_a : *bounds_b;
			const SimdDVec3 diff_c = b_dst.center - b_src.center, diff_he = b_src.half_extents + b_dst.half_extents + SimdDVec3::splat(1.0e-4);
			double te = 0.0, tx = 0.0; if (!ray_slab_d(SimdDVec3::zero(), rel_disp, diff_c - diff_he, diff_c + diff_he, max_t, te, tx)) return {};
		} else if (!bounds_sweep_overlap(bodies.rotations()[sa], r_src->local_bounds, bodies.positions()[sb] - bodies.positions()[sa], bodies.rotations()[sb], r_dst->local_bounds, rel_disp, max_t)) return {};
	}
	const SpacePos pos_src = bodies.positions()[sa];
	const LocalSweepHit local = sweep_shape_a_against_shape_b(r_src, SimdMat44::from_quat(bodies.rotations()[sa].to_quat_f32()), rel_disp, r_dst, shapes, LocalFrame64{bodies.positions()[sb] - pos_src, bodies.rotations()[sb], SimdDVec3(1.0, 1.0, 1.0)}, max_t);
	if (!local.hit && !local.initial_overlap) return {};
	return CcdHit{local.hit, local.initial_overlap, static_cast<float>(std::clamp(local.toi, 0.0, 1.0)), slot_a, slot_b, swapped ? local.sub_b : local.sub_a, swapped ? local.sub_a : local.sub_b, pos_src.translated(local.contact_point + bodies.linear_velocities()[sb] * (dt * local.toi)), (swapped ? -local.normal : local.normal).normalized_or(SimdDVec3::unit_y()).to_vec3f()};
}
} // namespace

CcdHit SweptCcd::sweep_body_pair(uint32_t slot_a, uint32_t slot_b, const BodyStore &bodies, const ShapeStore &shapes, double dt) noexcept { return sweep_body_pair_impl(slot_a, slot_b, bodies, shapes, dt, nullptr, nullptr, 1.0); }
CcdHit SweptCcd::sweep_body_pair(uint32_t slot_a, uint32_t slot_b, const BodyStore &bodies, const ShapeStore &shapes, double dt, const SpaceBounds &bounds_a, const SpaceBounds &bounds_b, double max_t) noexcept { return sweep_body_pair_impl(slot_a, slot_b, bodies, shapes, dt, &bounds_a, &bounds_b, max_t); }
bool SweptCcd::resolve_ccd_time_steal(
	uint32_t slot, const CcdHit &hit, BodyStore &bodies, double dt, float linear_slop_fraction,
	float restitution, const SimdDVec3 *swept_vel_override, const SimdDVec3 *other_swept_vel) noexcept {
	if (!hit.hit || slot >= bodies.size() || dt <= 0.0) return false;
	const uint8_t mtype = bodies.motion_types()[slot], kDyn = static_cast<uint8_t>(MotionType::Dynamic), kStat = static_cast<uint8_t>(MotionType::Static);
	if (mtype == kStat) return false;
	const uint32_t other = (slot == hit.slot_a) ? hit.slot_b : hit.slot_a; const bool a_dyn = (mtype == kDyn), b_valid = (other < bodies.size());
	const bool b_stat = !b_valid || (bodies.motion_types()[other] == kStat), b_dyn = b_valid && (bodies.motion_types()[other] == kDyn);
	const uint8_t dof_a = bodies.dof_masks()[slot], dof_b = b_valid ? bodies.dof_masks()[other] : 0u;
	SimdDVec3 n = SimdDVec3::from_vec3f(hit.normal); if (slot == hit.slot_b) n = -n; n = n.normalized_or(SimdDVec3::unit_y());
	const SimdDVec3 vel_a = bodies.linear_velocities()[slot], vel_b = b_stat ? SimdDVec3::zero() : bodies.linear_velocities()[other];
	const SimdDVec3 sweep_v = mask_dof((swept_vel_override != nullptr) ? *swept_vel_override : vel_a, dof_a, 0u);
	const SimdDVec3 other_sv = b_stat ? SimdDVec3::zero() : mask_dof((other_swept_vel != nullptr) ? *other_swept_vel : vel_b, dof_b, 0u);
	const double sweep_vn = SimdDVec3::dot(sweep_v - other_sv, n), slop_frac = std::clamp(static_cast<double>(linear_slop_fraction), 0.0, 1.0);
	double safe_toi = std::clamp(static_cast<double>(hit.toi), 0.0, 1.0);
	if (!hit.initial_overlap && sweep_vn > kDirEps) { const double travel = sweep_vn * dt; safe_toi = std::max(0.0, safe_toi - std::min(std::max(1.5e-3, 1.0e-3 * slop_frac), 0.05 * travel) / travel); }
	else if (hit.initial_overlap) safe_toi = 0.0;
	if (safe_toi > 0.0) bodies.positions()[slot].advance(mask_dof(sweep_v * (dt * safe_toi), dof_a, 0u));
	// LinearCast is translation-only; apply 2-body COM linear impulse to avoid spurious single-corner spin.
	const double v_n = SimdDVec3::dot(vel_a - vel_b, n), inv_eff = (a_dyn ? (static_cast<double>(bodies.inv_masses()[slot]) * mask_dof(n, dof_a, 0u).length_sq()) : 0.0) + (b_dyn ? (static_cast<double>(bodies.inv_masses()[other]) * mask_dof(n, dof_b, 0u).length_sq()) : 0.0);
	if (v_n > 0.0 && inv_eff > 1.0e-12) { const double j = (1.0 + std::clamp(static_cast<double>(restitution), 0.0, 1.0)) * v_n / inv_eff; if (a_dyn) (void)bodies.apply_impulse(bodies.handle_at_slot(slot), n * (-j), true); if (b_dyn) (void)bodies.apply_impulse(bodies.handle_at_slot(other), n * j, true); }
	return true;
}
} // namespace boil::spatial

// Boil Physics Engine — Layer 4 Opt-In Per-Body Swept Continuous Collision Detection
// SPDX-License-Identifier: MIT

#include "L4_spatial/swept_ccd.hpp"
#include "L3_matter/relativity.hpp"

#include "L2_geometry/spherical_terrain.hpp"
#include "L4_spatial/swept_ccd_analytic.hpp"

#include <algorithm>
#include <cmath>

namespace boil::spatial {
namespace {

constexpr uint32_t kMaxShapeDepth = 16u;

using ccd_analytic::AffineSupport;
using ccd_analytic::LocalSweepHit;
using ccd_analytic::compute_support_aabb;
using ccd_analytic::consider_hit;
using ccd_analytic::eval_initial_dist;
using ccd_analytic::is_pure_uniform_sphere;
using ccd_analytic::kDirEps;
using ccd_analytic::kOverlapEps;
using ccd_analytic::ray_slab_d;
using ccd_analytic::swap_local_hit;
using ccd_analytic::sweep_affine_against_affine;
using geom::ConvexPrimitive;
using geom::LocalBounds;
using geom::PlaneDesc;
using geom::ShapeKind;
using geom::ShapeRecord;
using geom::ShapeStore;
using geom::SupportFn;
using math::DQuat;
using math::SimdDVec3;
using math::SimdMat44;
using math::SimdVec3;
using matter::BodyStore;
using matter::MotionQuality;
using matter::MotionType;
using matter::SpacePos;

struct LocalFrame64 {
	SimdDVec3 pos = SimdDVec3::zero();
	DQuat rot = DQuat::identity();
	SimdDVec3 scale = SimdDVec3(1.0, 1.0, 1.0);
	[[nodiscard]] SimdDVec3 to_child_dir(SimdDVec3 d) const noexcept { return rot.inv_rotate(d) / scale; }
	[[nodiscard]] SimdDVec3 to_parent_point(SimdDVec3 p) const noexcept { return rot.rotate(p * scale) + pos; }
	[[nodiscard]] SimdDVec3 to_parent_normal(SimdDVec3 n) const noexcept { return rot.rotate((n / scale).normalized_or(n)); }
};

[[nodiscard]] SimdDVec3 mask_dof(SimdDVec3 v, uint8_t dof, uint8_t shift) noexcept {
	return SimdDVec3(
		(dof & (1u << shift)) ? v.x() : 0.0,
		(dof & (1u << (shift + 1u))) ? v.y() : 0.0,
		(dof & (1u << (shift + 2u))) ? v.z() : 0.0);
}

[[nodiscard]] bool has_valid_scale(SimdDVec3 s) noexcept {
	return std::abs(s.x()) > 1.0e-12 && std::abs(s.y()) > 1.0e-12 && std::abs(s.z()) > 1.0e-12;
}

[[nodiscard]] bool is_unit_scale(SimdDVec3 s) noexcept {
	return std::abs(s.x() - 1.0) <= 1.0e-12 && std::abs(s.y() - 1.0) <= 1.0e-12 && std::abs(s.z() - 1.0) <= 1.0e-12;
}

[[nodiscard]] bool is_solid_only_primitive(ShapeKind k) noexcept {
	return k == ShapeKind::Sphere || k == ShapeKind::Box || k == ShapeKind::Capsule || k == ShapeKind::TaperedCapsule ||
	       k == ShapeKind::Cylinder || k == ShapeKind::TaperedCylinder || k == ShapeKind::Triangle;
}

void compute_rotated_bounds(const DQuat &rot, const LocalBounds &lb, SimdDVec3 &out_c, SimdDVec3 &out_he) noexcept {
	const SimdDVec3 he = SimdDVec3::from_vec3f(lb.half_extents());
	out_c = rot.rotate(SimdDVec3::from_vec3f(lb.center()));
	const SimdDVec3 rx = rot.rotate(SimdDVec3::unit_x()), ry = rot.rotate(SimdDVec3::unit_y()), rz = rot.rotate(SimdDVec3::unit_z());
	out_he = SimdDVec3(
		std::abs(rx.x()) * he.x() + std::abs(ry.x()) * he.y() + std::abs(rz.x()) * he.z(),
		std::abs(rx.y()) * he.x() + std::abs(ry.y()) * he.y() + std::abs(rz.y()) * he.z(),
		std::abs(rx.z()) * he.x() + std::abs(ry.z()) * he.y() + std::abs(rz.z()) * he.z());
}

[[nodiscard]] bool is_unbounded_rec(const ShapeStore &shapes, const ShapeRecord *rec, uint32_t depth = 0u) noexcept {
	if (rec == nullptr || depth >= kMaxShapeDepth) return false;
	const ShapeKind k = rec->kind;
	if (k == ShapeKind::Plane) return true;
	if (k == ShapeKind::SdfVolume) {
		const geom::SdfVolume *sdf = shapes.sdf(rec->payload_index);
		return sdf && sdf->background_value() < 0.0f;
	}
	return (k == ShapeKind::Scaled || k == ShapeKind::Transformed || k == ShapeKind::OffsetCom)
		? is_unbounded_rec(shapes, shapes.find(rec->decorator.child), depth + 1u)
		: false;
}

[[nodiscard]] bool is_convex_rec(const ShapeStore &shapes, const ShapeRecord *rec, uint32_t depth = 0u) noexcept {
	if (rec == nullptr || depth >= kMaxShapeDepth) return false;
	if (is_solid_only_primitive(rec->kind) || rec->kind == ShapeKind::ConvexHull) return true;
	if (rec->kind == ShapeKind::Compound) {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr || comp->empty()) return false;
		for (uint32_t i = 0u; i < comp->child_count(); ++i) {
			if (!is_convex_rec(shapes, shapes.find(comp->child(i).shape), depth + 1u)) return false;
		}
		return true;
	}
	return (rec->kind == ShapeKind::Scaled || rec->kind == ShapeKind::Transformed || rec->kind == ShapeKind::OffsetCom)
		? is_convex_rec(shapes, shapes.find(rec->decorator.child), depth + 1u)
		: false;
}

[[nodiscard]] LocalSweepHit sweep_support_against_plane(
	SupportFn sup_a, SimdDVec3 disp_a, const PlaneDesc &plane, const LocalFrame64 &tf_plane, double max_t) noexcept {
	const SimdDVec3 n_loc = SimdDVec3::from_vec3f(plane.normal).normalized_or(SimdDVec3::unit_y());
	const SimdDVec3 n_w = tf_plane.to_parent_normal(n_loc);
	const SimdDVec3 p0_w = tf_plane.to_parent_point(-n_loc * static_cast<double>(plane.constant));
	const SimdDVec3 pa_min = SimdDVec3::from_vec3f(sup_a((-n_w).to_vec3f()));
	const double sd = SimdDVec3::dot(n_w, pa_min - p0_w), denom = SimdDVec3::dot(n_w, disp_a);
	if (sd <= 0.0) {
		return eval_initial_dist(
			sd, -n_w, disp_a,
			(sd < -static_cast<double>(kOverlapEps)) ? (pa_min - n_w * sd) : pa_min,
			(sd < -static_cast<double>(kOverlapEps)) ? 0.0 : 1.0e-12);
	}
	if (denom >= -1.0e-12) return {};
	const double t = -sd / denom;
	return (t >= 0.0 && t <= max_t)
		? LocalSweepHit{true, false, t, SubShapeId::empty(), SubShapeId::empty(), pa_min + disp_a * t, -n_w}
		: LocalSweepHit{};
}

[[nodiscard]] LocalSweepHit sweep_sphere_triangle_f64(
	SimdDVec3 ca, double ra, SimdDVec3 disp, SimdDVec3 v0, SimdDVec3 v1, SimdDVec3 v2, double max_t) noexcept {
	const SimdDVec3 n_raw = SimdDVec3::cross(v1 - v0, v2 - v0);
	if (n_raw.length_sq() <= 1.0e-24) return {};
	const SimdDVec3 tri_n = n_raw.normalized(), face_n = (SimdDVec3::dot(ca - v0, tri_n) >= 0.0) ? tri_n : -tri_n;
	const SimdDVec3 e0 = v1 - v0, e1 = v2 - v0, ap = ca - v0;
	const double d1 = SimdDVec3::dot(e0, ap), d2 = SimdDVec3::dot(e1, ap);
	const double d3 = SimdDVec3::dot(e0, ca - v1), d4 = SimdDVec3::dot(e1, ca - v1);
	const double d5 = SimdDVec3::dot(e0, ca - v2), d6 = SimdDVec3::dot(e1, ca - v2);
	const double vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
	SimdDVec3 cp = v0;
	if (d1 <= 0.0 && d2 <= 0.0) cp = v0;
	else if (d3 >= 0.0 && d4 <= d3) cp = v1;
	else if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) cp = v0 + e0 * (d1 / (d1 - d3));
	else if (d6 >= 0.0 && d5 <= d6) cp = v2;
	else if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) cp = v0 + e1 * (d2 / (d2 - d6));
	else if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) cp = v1 + (v2 - v1) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
	else { const double inv = 1.0 / (va + vb + vc); cp = v0 + e0 * (vb * inv) + e1 * (vc * inv); }
	const SimdDVec3 diff = ca - cp;
	const double dist0_sq = diff.length_sq(), sep_eps = 1.0e-4 * disp.length();
	if (dist0_sq <= 1.0e-24) return eval_initial_dist(-1.0, -face_n, disp, ca, sep_eps);
	const double dist0 = std::sqrt(dist0_sq), sd0 = dist0 - ra;
	if (sd0 <= 0.0) return eval_initial_dist(sd0, -diff / dist0, disp, cp, sep_eps);
	bool found = false;
	double best_t = max_t + 1.0;
	SimdDVec3 best_n = -face_n, best_cp = cp;
	const double vn_p = SimdDVec3::dot(disp, -face_n), sd_p = SimdDVec3::dot(ca - v0, face_n);
	if (vn_p > kDirEps && sd_p >= ra) {
		const double t = (sd_p - ra) / vn_p;
		if (t >= 0.0 && t <= max_t && t < best_t) {
			const SimdDVec3 ph = ca + disp * t - face_n * ra;
			const auto side = [&](SimdDVec3 a, SimdDVec3 b) noexcept {
				const SimdDVec3 ed = b - a;
				return SimdDVec3::dot(SimdDVec3::cross(ed, ph - a), tri_n) >= -1.0e-9 * ed.length();
			};
			if (side(v0, v1) && side(v1, v2) && side(v2, v0)) { found = true; best_t = t; best_n = -face_n; best_cp = ph; }
		}
	}
	const SimdDVec3 ev[3] = {v0, v1, v2};
	const double r2 = ra * ra, a_all = disp.length_sq();
	for (int i = 0; i < 3; ++i) {
		const SimdDVec3 a_p = ev[i], b_p = ev[(i + 1) % 3], ab = b_p - a_p;
		const double ab_sq = ab.length_sq();
		if (ab_sq > 1.0e-24) {
			const SimdDVec3 u = ab / std::sqrt(ab_sq), oc = ca - a_p;
			const SimdDVec3 ocp = oc - u * SimdDVec3::dot(oc, u), dp = disp - u * SimdDVec3::dot(disp, u);
			const double ae = dp.length_sq(), be = SimdDVec3::dot(ocp, dp), ce = ocp.length_sq() - r2;
			if (ae > kDirEps && be < 0.0 && ce > 0.0) {
				const double disc = be * be - ae * ce;
				if (disc >= 0.0) {
					const double t = ce / (-be + std::sqrt(disc)), s = SimdDVec3::dot((ca + disp * t) - a_p, ab) / ab_sq;
					if (t >= 0.0 && t <= max_t && t < best_t && s >= 0.0 && s <= 1.0) {
						const SimdDVec3 ec = a_p + ab * s;
						found = true; best_t = t; best_cp = ec; best_n = (ec - (ca + disp * t)).normalized_or(-face_n);
					}
				}
			}
		}
		const SimdDVec3 ocv = ca - a_p;
		const double bv = SimdDVec3::dot(ocv, disp), cv = ocv.length_sq() - r2;
		if (a_all > kDirEps && bv < 0.0 && cv > 0.0) {
			const double disc = bv * bv - a_all * cv;
			if (disc < 0.0) continue;
			const double t = cv / (-bv + std::sqrt(disc));
			if (t >= 0.0 && t <= max_t && t < best_t) {
				found = true; best_t = t; best_cp = a_p; best_n = (a_p - (ca + disp * t)).normalized_or(-face_n);
			}
		}
	}
	return found ? LocalSweepHit{true, false, best_t, SubShapeId::empty(), SubShapeId::empty(), best_cp, best_n} : LocalSweepHit{};
}

[[nodiscard]] LocalSweepHit sweep_affine_against_sdf(
	const AffineSupport &sup_a, SimdDVec3 disp_a, const geom::SdfVolume &sdf, double max_t) noexcept {
	if (!sdf.is_initialized()) return {};
	SimdDVec3 a_min, a_max;
	compute_support_aabb(sup_a.as_support(), a_min, a_max);
	const SimdDVec3 a_origin = SimdDVec3::from_vec3f(sup_a.tf.translation());
	const SimdDVec3 a_ext = SimdDVec3::max((a_max - a_origin).abs(), (a_origin - a_min).abs());
	double t_start = 0.0, t_end = max_t;
	if (sdf.background_value() >= 0.0f) {
		const LocalBounds ab = sdf.active_bounds();
		if (!ab.is_valid()) return {};
		const SimdDVec3 pad = a_ext + SimdDVec3::splat(static_cast<double>(sdf.voxel_size()));
		if (!ray_slab_d(a_origin, disp_a, SimdDVec3::from_vec3f(ab.min) - pad, SimdDVec3::from_vec3f(ab.max) + pad, max_t, t_start, t_end)) return {};
	}
	const double disp_len = disp_a.length(), sep_eps = 1.0e-4 * disp_len;
	const SimdVec3 lead_dir = (disp_len > kDirEps) ? (disp_a / disp_len).to_vec3f() : SimdVec3::unit_y();
	const auto eval_clearance = [&](double t, geom::SdfSample &out_s, SimdVec3 &out_p) noexcept -> float {
		const SimdVec3 c = (a_origin + disp_a * t).to_vec3f();
		AffineSupport sh = sup_a;
		sh.tf.c[3] = c.to_vec4(1.0f);
		const SupportFn fn = sh.as_support();
		float best_d = 1.0e30f;
		out_s = {}; out_p = c;
		auto test_sample = [&](SimdVec3 q, float r_off, SimdVec3 dir_hint) noexcept {
			const geom::SdfSample sc = sdf.sample_sdf(q);
			if (!sc.valid) return;
			if (sc.distance < best_d && (sc.distance <= 0.0f || r_off == 0.0f)) { best_d = sc.distance; out_s = sc; out_p = q; }
			const SimdVec3 pd = (sc.normal.length_sq() >= 1.0e-8f) ? -sc.normal : dir_hint;
			const SimdVec3 sp = (r_off >= 0.0f) ? (q + pd * r_off) : fn(pd);
			const geom::SdfSample ss = sdf.sample_sdf(sp);
			if (ss.valid && ss.distance < best_d) { best_d = ss.distance; out_s = ss; out_p = sp; }
		};
		const ShapeKind k = sup_a.prim ? sup_a.prim->kind : ShapeKind::Empty;
		if (k == ShapeKind::Capsule || k == ShapeKind::TaperedCapsule) {
			const bool tap = (k == ShapeKind::TaperedCapsule);
			const float hh = tap ? sup_a.prim->data.tapered_capsule.half_height : sup_a.prim->data.capsule.half_height;
			const float rt = tap ? sup_a.prim->data.tapered_capsule.top_radius : sup_a.prim->data.capsule.radius;
			const float rb = tap ? sup_a.prim->data.tapered_capsule.bottom_radius : sup_a.prim->data.capsule.radius;
			const auto sample_cap = [&](float y, float r) noexcept {
				const SimdVec3 q = sh.tf.transform_point(SimdVec3(0.0f, y, 0.0f));
				const geom::SdfSample sc = sdf.sample_sdf(q);
				if (!sc.valid) return;
				const SimdVec3 pd = (sc.normal.length_sq() >= 1.0e-8f) ? -sc.normal : lead_dir;
				const SimdVec3 mtd = sh.tf_t3.transform_dir(pd);
				const float ml = mtd.length();
				const SimdVec3 sp = q + ((ml > 1.0e-8f) ? sh.tf.transform_dir(mtd / ml) : pd) * r;
				const geom::SdfSample ss = sdf.sample_sdf(sp);
				if (ss.valid && ss.distance < best_d) { best_d = ss.distance; out_s = ss; out_p = sp; }
				else if (sc.distance <= 0.0f && sc.distance < best_d) { best_d = sc.distance; out_s = sc; out_p = q; }
			};
			sample_cap(-hh, rb); sample_cap(hh, rt); test_sample(c, -1.0f, lead_dir);
		} else test_sample(c, -1.0f, lead_dir);
		return best_d;
	};
	geom::SdfSample s0{}; SimdVec3 p0{};
	const float d0 = eval_clearance(t_start, s0, p0);
	if (s0.valid && d0 < -kOverlapEps && t_start <= 0.0) {
		if (s0.normal.length_sq() < 1.0e-8f) return {};
		const SimdDVec3 grad = SimdDVec3::from_vec3f(s0.normal).normalized();
		return LocalSweepHit{
			SimdDVec3::dot(disp_a, grad) < -sep_eps, true, 0.0, SubShapeId::empty(),
			geom::SdfVolume::encode_brick_sub_shape_id(sdf.world_to_brick(p0)),
			SimdDVec3::from_vec3f(p0 - s0.normal * s0.distance), -grad};
	}
	if (disp_len <= kDirEps) return {};
	const float voxel = sdf.voxel_size(), min_step = 0.2f * voxel;
	const float max_step = std::max(0.5f * voxel, static_cast<float>(0.15 * a_ext.length()));
	double t_curr = t_start, t_prev = t_start;
	float d_prev = d0;
	bool prev_valid = s0.valid;
	for (int step = 0; step < 4096 && t_curr <= t_end; ++step) {
		geom::SdfSample s{}; SimdVec3 p{};
		const float d = eval_clearance(t_curr, s, p);
		if (s.valid && d <= 0.0f) {
			double lo = prev_valid ? t_prev : t_curr, hi = t_curr;
			geom::SdfSample s_hi = s; SimdVec3 p_hi = p;
			if (prev_valid && d_prev > 0.0f) {
				for (int it = 0; it < 10; ++it) {
					const double mid = 0.5 * (lo + hi);
					geom::SdfSample sm{}; SimdVec3 pm{};
					if (eval_clearance(mid, sm, pm) <= 0.0f && sm.valid) { hi = mid; s_hi = sm; p_hi = pm; }
					else lo = mid;
				}
			}
			if (s_hi.normal.length_sq() < 1.0e-8f) return {};
			const SimdDVec3 n = -SimdDVec3::from_vec3f(s_hi.normal).normalized();
			if (hi <= 0.0 && SimdDVec3::dot(disp_a, n) <= sep_eps) return {};
			return LocalSweepHit{
				true, false, hi, SubShapeId::empty(),
				geom::SdfVolume::encode_brick_sub_shape_id(sdf.world_to_brick(p_hi)),
				SimdDVec3::from_vec3f(p_hi - s_hi.normal * s_hi.distance), n};
		}
		prev_valid = s.valid; t_prev = t_curr; d_prev = d;
		if (t_curr >= t_end) break;
		const double next_t = std::min(t_end, t_curr + static_cast<double>(s.valid ? std::clamp(d * 0.8f, min_step, max_step) : (0.5f * voxel)) / disp_len);
		if (next_t == t_curr) break;
		t_curr = next_t;
	}
	return {};
}

[[nodiscard]] LocalSweepHit sweep_affine_against_spherical_terrain(
	const AffineSupport &sup_a, SimdDVec3 a_origin, SimdDVec3 disp_a,
	const geom::SphericalHeightField &st, double max_t) noexcept {
	if (!st.is_initialized()) return {};
	AffineSupport sh = sup_a;
	sh.tf.c[3] = SimdVec3::zero().to_vec4(1.0f);
	const SupportFn fn = sh.as_support();
	SimdDVec3 a_min, a_max;
	compute_support_aabb(fn, a_min, a_max);
	const double a_rad = SimdDVec3::max(a_min.abs(), a_max.abs()).length();
	const double disp_len = disp_a.length(), sep_eps = 1.0e-4 * disp_len;
	const double r_outer = st.max_radius_m() + a_rad + std::max(1.0e-3, st.max_radius_m() * 1.0e-9);
	double t_start = 0.0, t_end = max_t;
	if (disp_len > kDirEps) {
		const SimdDVec3 ud = disp_a / disp_len;
		const double b = SimdDVec3::dot(a_origin, ud), d2 = (a_origin - ud * b).length_sq();
		if (d2 > r_outer * r_outer) return {};
		const double hc = std::sqrt(std::max(0.0, r_outer * r_outer - d2));
		t_start = std::max(0.0, (-b - hc) / disp_len);
		t_end = std::min(max_t, (-b + hc) / disp_len);
		if (t_start > t_end) return {};
	}
	const auto eval_sdf = [&](double t, SimdDVec3 &out_dir) noexcept -> double {
		const SimdDVec3 c = a_origin + disp_a * t, rad = c.normalized_or(SimdDVec3::unit_y());
		const SimdDVec3 sp = c + SimdDVec3::from_vec3f(fn((-rad).to_vec3f()));
		const double r = sp.length();
		out_dir = (r > 1.0e-12) ? (sp / r) : rad;
		return (r > 1.0e-12) ? (r - st.sample_radius(out_dir)) : -st.min_radius_m();
	};
	SimdDVec3 dir0;
	const double d0 = eval_sdf(t_start, dir0);
	if (d0 <= 0.0) {
		const SimdDVec3 n = -st.sample_normal(dir0), cp = dir0 * st.sample_radius(dir0);
		if (t_start <= 0.0 && d0 < -static_cast<double>(kOverlapEps)) {
			return LocalSweepHit{SimdDVec3::dot(disp_a, n) > sep_eps, true, 0.0, SubShapeId::empty(), SubShapeId::empty(), cp, n};
		}
		return (t_start > 0.0 || SimdDVec3::dot(disp_a, n) > sep_eps)
			? LocalSweepHit{true, false, t_start, SubShapeId::empty(), SubShapeId::empty(), cp, n}
			: LocalSweepHit{};
	}
	if (disp_len <= kDirEps) return {};
	const double cell_arc = (0.5 * units::kPi / static_cast<double>(std::max(1u, st.face_resolution() - 1u))) * st.base_radius_m();
	const double min_step = std::max(1.0e-3, std::min(0.05 * cell_arc, st.base_radius_m() * 1.0e-6));
	const double max_step = std::max(min_step, 0.25 * cell_arc);
	double t_curr = t_start, d_curr = d0;
	for (int step = 0; step < 4096 && t_curr < t_end; ++step) {
		const double t_next = std::min(t_end, t_curr + std::clamp(0.45 * d_curr, min_step, max_step) / disp_len);
		if (t_next == t_curr) break;
		SimdDVec3 d_dir;
		const double d = eval_sdf(t_next, d_dir);
		if (d <= 0.0) {
			double lo = t_curr, hi = t_next;
			SimdDVec3 dir_hi = d_dir;
			for (int it = 0; it < 24; ++it) {
				const double mid = 0.5 * (lo + hi);
				SimdDVec3 dm;
				if (eval_sdf(mid, dm) <= 0.0) { hi = mid; dir_hi = dm; }
				else lo = mid;
			}
			const SimdDVec3 n = -st.sample_normal(dir_hi);
			return (hi > 0.0 || SimdDVec3::dot(disp_a, n) > sep_eps)
				? LocalSweepHit{true, false, hi, SubShapeId::empty(), SubShapeId::empty(), dir_hi * st.sample_radius(dir_hi), n}
				: LocalSweepHit{};
		}
		t_curr = t_next; d_curr = d;
	}
	return {};
}

[[nodiscard]] LocalSweepHit sweep_affine_against_shape(
	const AffineSupport &sup_a_parent, SimdDVec3 disp_a_parent,
	const ShapeRecord *rec_b, const ShapeStore &shapes, const LocalFrame64 &tf_b,
	double max_t, uint32_t depth = 0u, MaterialId *out_mat_b = nullptr) noexcept {
	if (out_mat_b) *out_mat_b = kInvalidIndex;
	LocalSweepHit out;
	if (rec_b == nullptr || rec_b->kind == ShapeKind::Empty || depth >= kMaxShapeDepth || !has_valid_scale(tf_b.scale)) return out;
	const bool unit_s = is_unit_scale(tf_b.scale);
	const auto make_b_tf = [&]() noexcept {
		const SimdMat44 rt = SimdMat44::from_rotation_translation(tf_b.rot.to_quat_f32(), tf_b.pos.to_vec3f());
		return unit_s ? rt : (rt * SimdMat44::scale(tf_b.scale.to_vec3f()));
	};
	if (rec_b->kind == ShapeKind::Plane) {
		return sweep_support_against_plane(sup_a_parent.as_support(), disp_a_parent, rec_b->primitive.data.plane, tf_b, max_t);
	}
	if (is_solid_only_primitive(rec_b->kind) || rec_b->kind == ShapeKind::ConvexHull) {
		AffineSupport sup_b{};
		if (rec_b->kind == ShapeKind::ConvexHull) {
			sup_b.hull = shapes.hull(rec_b->payload_index);
			if (!sup_b.hull || !sup_b.hull->valid()) return out;
		} else sup_b.prim = &rec_b->primitive;
		sup_b.tf = make_b_tf();
		sup_b.tf_t3 = sup_b.tf.transposed_3x3();
		return sweep_affine_against_affine(sup_a_parent, disp_a_parent, sup_b, max_t);
	}
	if (rec_b->kind == ShapeKind::Scaled || rec_b->kind == ShapeKind::Transformed || rec_b->kind == ShapeKind::OffsetCom) {
		LocalFrame64 child = tf_b;
		if (rec_b->kind == ShapeKind::Scaled) child.scale = tf_b.scale * SimdDVec3::from_vec3f(rec_b->decorator.scale);
		else if (rec_b->kind == ShapeKind::Transformed) {
			child.pos = tf_b.to_parent_point(SimdDVec3::from_vec3f(rec_b->decorator.translation));
			child.rot = (tf_b.rot * DQuat::from_quat_f32(rec_b->decorator.rotation)).normalized();
		} else child.pos = tf_b.to_parent_point(-SimdDVec3::from_vec3f(rec_b->decorator.com_offset));
		return sweep_affine_against_shape(sup_a_parent, disp_a_parent, shapes.find(rec_b->decorator.child), shapes, child, max_t, depth + 1u, out_mat_b);
	}
	const auto to_b_local = [&](const AffineSupport &src) noexcept {
		AffineSupport dst = src;
		const DQuat rq = tf_b.rot.conjugate();
		const SimdMat44 inv_rt = SimdMat44::from_rotation_translation(rq.to_quat_f32(), rq.rotate(-tf_b.pos).to_vec3f());
		dst.tf = unit_s
			? (inv_rt * src.tf)
			: (SimdMat44::scale(SimdDVec3(1.0 / tf_b.scale.x(), 1.0 / tf_b.scale.y(), 1.0 / tf_b.scale.z()).to_vec3f()) * inv_rt * src.tf);
		dst.tf_t3 = dst.tf.transposed_3x3();
		return dst;
	};
	const auto lift = [&](LocalSweepHit h) noexcept {
		if (h.hit || h.initial_overlap) { h.contact_point = tf_b.to_parent_point(h.contact_point); h.normal = tf_b.to_parent_normal(h.normal); }
		return h;
	};
	const auto swept_local_box = [&](const AffineSupport &sup, SimdDVec3 disp, double t_max) noexcept {
		SimdDVec3 mn, mx;
		compute_support_aabb(sup.as_support(), mn, mx);
		return LocalBounds{SimdDVec3::min(mn, mn + disp * t_max).to_vec3f(), SimdDVec3::max(mx, mx + disp * t_max).to_vec3f()};
	};
	const AffineSupport sup_a_b = to_b_local(sup_a_parent);
	const SimdDVec3 disp_b = unit_s ? tf_b.rot.inv_rotate(disp_a_parent) : tf_b.to_child_dir(disp_a_parent);
	LocalSweepHit best, first_outward;
	MaterialId best_mat = kInvalidIndex, outward_mat = kInvalidIndex;
	double best_t = max_t;
	float ra_b = 0.0f;
	const bool a_sph = is_pure_uniform_sphere(sup_a_b, ra_b);
	const auto record_cand = [&](const LocalSweepHit &cand, MaterialId cand_mat) noexcept {
		const bool had_outward = first_outward.initial_overlap;
		if (consider_hit(best, first_outward, best_t, cand)) best_mat = cand_mat;
		else if (!had_outward && first_outward.initial_overlap) outward_mat = cand_mat;
	};
	const auto test_tri = [&](SimdVec3 v0, SimdVec3 v1, SimdVec3 v2, SubShapeId sub_id, MaterialId tri_mat) noexcept {
		LocalSweepHit cand;
		if (a_sph) {
			cand = sweep_sphere_triangle_f64(
				SimdDVec3::from_vec3f(sup_a_b.tf.translation()), static_cast<double>(ra_b), disp_b,
				SimdDVec3::from_vec3f(v0), SimdDVec3::from_vec3f(v1), SimdDVec3::from_vec3f(v2), best_t);
		} else {
			const ConvexPrimitive tri = ConvexPrimitive::make_triangle(v0, v1, v2);
			AffineSupport sup_t{};
			sup_t.prim = &tri;
			cand = sweep_affine_against_affine(sup_a_b, disp_b, sup_t, best_t);
		}
		cand.sub_b = sub_id;
		record_cand(cand, tri_mat);
	};
	if (rec_b->kind == ShapeKind::Compound) {
		const geom::CompoundLayout *comp = shapes.compound(rec_b->payload_index);
		if (comp == nullptr || comp->empty()) return out;
		const auto visit_child = [&](uint32_t c_idx) noexcept {
			const geom::CompoundChild &ch = comp->child(c_idx);
			MaterialId cand_mat = kInvalidIndex;
			LocalSweepHit cand = sweep_affine_against_shape(
				sup_a_b, disp_b, shapes.find(ch.shape), shapes,
				{SimdDVec3::from_vec3f(ch.pos), DQuat::from_quat_f32(ch.rot), SimdDVec3::from_vec3f(ch.scale)},
				best_t, depth + 1u, &cand_mat);
			if (cand.hit || cand.initial_overlap) {
				cand.sub_b = comp->encode_child_sub_shape(c_idx, cand.sub_b);
				if (cand_mat == kInvalidIndex && ch.material_id != kInvalidIndex) cand_mat = ch.material_id;
			}
			record_cand(cand, cand_mat);
		};
		if (comp->child_count() <= 4u) {
			for (uint32_t i = 0u; i < comp->child_count(); ++i) if (comp->is_child_enabled(i)) visit_child(i);
		} else comp->query_aabb(swept_local_box(sup_a_b, disp_b, max_t), visit_child);
		if (out_mat_b) *out_mat_b = best.hit ? best_mat : outward_mat;
		return lift(best.hit ? best : first_outward);
	}
	if (rec_b->kind == ShapeKind::TriangleMesh) {
		const geom::TriangleMesh *mesh = shapes.mesh(rec_b->payload_index);
		if (mesh == nullptr || !mesh->valid()) return out;
		const auto verts = mesh->vertices();
		mesh->query_aabb(swept_local_box(sup_a_b, disp_b, max_t), [&](SubShapeId tri_id) noexcept {
			const auto &tri = mesh->get_triangle(tri_id);
			test_tri(verts[tri.i0], verts[tri.i1], verts[tri.i2], tri_id, tri.material_id);
		});
		if (out_mat_b) *out_mat_b = best.hit ? best_mat : outward_mat;
		return lift(best.hit ? best : first_outward);
	}
	if (rec_b->kind == ShapeKind::HeightField) {
		const geom::HeightFieldGrid *hf = shapes.heightfield(rec_b->payload_index);
		if (hf == nullptr || !hf->is_initialized()) return out;
		hf->query_aabb_triangles(swept_local_box(sup_a_b, disp_b, max_t),
			[&](SimdVec3 v0, SimdVec3 v1, SimdVec3 v2, SubShapeId sub_id, MaterialId mat_id) noexcept {
				test_tri(v0, v1, v2, sub_id, mat_id);
			});
		if (out_mat_b) *out_mat_b = best.hit ? best_mat : outward_mat;
		return lift(best.hit ? best : first_outward);
	}
	if (rec_b->kind == ShapeKind::SdfVolume) {
		const geom::SdfVolume *sdf = shapes.sdf(rec_b->payload_index);
		if (sdf == nullptr || !sdf->is_initialized()) return out;
		const LocalSweepHit res = lift(sweep_affine_against_sdf(sup_a_b, disp_b, *sdf, max_t));
		if (out_mat_b && (res.hit || res.initial_overlap)) *out_mat_b = sdf->default_material();
		return res;
	}
	if (rec_b->kind == ShapeKind::SphericalTerrain) {
		const geom::SphericalHeightField *st = shapes.spherical_terrain(rec_b->payload_index);
		const SimdDVec3 a_orig_b = tf_b.rot.inv_rotate(SimdDVec3::from_vec3f(sup_a_parent.tf.translation()) - tf_b.pos) / tf_b.scale;
		return (st != nullptr && st->is_initialized()) ? lift(sweep_affine_against_spherical_terrain(sup_a_b, a_orig_b, disp_b, *st, max_t)) : out;
	}
	return out;
}

[[nodiscard]] LocalSweepHit sweep_shape_a_against_shape_b(
	const ShapeRecord *rec_a, const SimdMat44 &tf_a, SimdDVec3 disp_a_rel_b,
	const ShapeRecord *rec_b, const ShapeStore &shapes, const LocalFrame64 &tf_b,
	double max_t, uint32_t depth = 0u, MaterialId *out_mat_b = nullptr) noexcept {
	if (out_mat_b != nullptr) *out_mat_b = kInvalidIndex;
	LocalSweepHit out;
	if (rec_a == nullptr || rec_a->kind == ShapeKind::Empty || depth >= kMaxShapeDepth) return out;
	if (is_solid_only_primitive(rec_a->kind) || rec_a->kind == ShapeKind::ConvexHull) {
		AffineSupport sup_a{};
		if (rec_a->kind == ShapeKind::ConvexHull) {
			sup_a.hull = shapes.hull(rec_a->payload_index);
			if (!sup_a.hull || !sup_a.hull->valid()) return out;
		} else sup_a.prim = &rec_a->primitive;
		sup_a.tf = tf_a;
		sup_a.tf_t3 = tf_a.transposed_3x3();
		return sweep_affine_against_shape(sup_a, disp_a_rel_b, rec_b, shapes, tf_b, max_t, 0u, out_mat_b);
	}
	if (rec_a->kind == ShapeKind::Scaled || rec_a->kind == ShapeKind::Transformed || rec_a->kind == ShapeKind::OffsetCom) {
		const SimdMat44 delta = (rec_a->kind == ShapeKind::Scaled)
			? SimdMat44::scale(rec_a->decorator.scale)
			: (rec_a->kind == ShapeKind::Transformed)
				? SimdMat44::from_rotation_translation(rec_a->decorator.rotation, rec_a->decorator.translation)
				: SimdMat44::translation(-rec_a->decorator.com_offset);
		return sweep_shape_a_against_shape_b(shapes.find(rec_a->decorator.child), tf_a * delta, disp_a_rel_b, rec_b, shapes, tf_b, max_t, depth + 1u, out_mat_b);
	}
	if (rec_a->kind == ShapeKind::Compound) {
		const geom::CompoundLayout *comp = shapes.compound(rec_a->payload_index);
		if (!comp || comp->empty()) return out;
		LocalSweepHit best, first_outward;
		MaterialId best_mat = kInvalidIndex, outward_mat = kInvalidIndex;
		double best_t = max_t;
		for (uint32_t i = 0u; i < comp->child_count(); ++i) {
			if (!comp->is_child_enabled(i)) continue;
			const geom::CompoundChild &ch = comp->child(i);
			const SimdMat44 cm = SimdMat44::from_rotation_translation(ch.rot, ch.pos);
			const SimdMat44 ctf = (ch.scale.x() == 1.0f && ch.scale.y() == 1.0f && ch.scale.z() == 1.0f)
				? (tf_a * cm)
				: (tf_a * cm * SimdMat44::scale(ch.scale));
			MaterialId cand_mat = kInvalidIndex;
			LocalSweepHit cand = sweep_shape_a_against_shape_b(shapes.find(ch.shape), ctf, disp_a_rel_b, rec_b, shapes, tf_b, best_t, depth + 1u, &cand_mat);
			if (cand.hit || cand.initial_overlap) cand.sub_a = comp->encode_child_sub_shape(i, cand.sub_a);
			const bool had_out = first_outward.initial_overlap;
			if (consider_hit(best, first_outward, best_t, cand)) best_mat = cand_mat;
			else if (!had_out && first_outward.initial_overlap) outward_mat = cand_mat;
		}
		if (out_mat_b != nullptr) *out_mat_b = best.hit ? best_mat : outward_mat;
		return best.hit ? best : first_outward;
	}
	return out;
}

[[nodiscard]] bool bounds_sweep_overlap(
	const DQuat &rot_a, const LocalBounds &lb_a, SimdDVec3 rel_b,
	const DQuat &rot_b, const LocalBounds &lb_b, SimdDVec3 disp, double max_t) noexcept {
	SimdDVec3 ca, ha, cb, hb;
	compute_rotated_bounds(rot_a, lb_a, ca, ha);
	compute_rotated_bounds(rot_b, lb_b, cb, hb);
	const SimdDVec3 diff_c = (rel_b + cb) - ca, diff_he = ha + hb + SimdDVec3::splat(1.0e-4);
	double te = 0.0, tx = 0.0;
	return ray_slab_d(SimdDVec3::zero(), disp, diff_c - diff_he, diff_c + diff_he, max_t, te, tx);
}

[[nodiscard]] CcdHit sweep_body_pair_impl(
	uint32_t slot_a, uint32_t slot_b, const BodyStore &bodies, const ShapeStore &shapes,
	double dt, const SpaceBounds *bounds_a, const SpaceBounds *bounds_b, double max_t) noexcept {
	if (slot_a == slot_b || slot_a >= bodies.size() || slot_b >= bodies.size() || dt <= 0.0 || max_t < 0.0) return {};
	const ShapeRecord *rec_a = shapes.find(bodies.shapes()[slot_a]);
	const ShapeRecord *rec_b = shapes.find(bodies.shapes()[slot_b]);
	if (rec_a == nullptr || rec_b == nullptr || rec_a->kind == ShapeKind::Empty || rec_b->kind == ShapeKind::Empty) return {};
	const bool a_cvx = is_convex_rec(shapes, rec_a), b_cvx = is_convex_rec(shapes, rec_b);
	if (!a_cvx && !b_cvx) return {};
	const bool swapped = !a_cvx && b_cvx;
	const uint32_t sa = swapped ? slot_b : slot_a, sb = swapped ? slot_a : slot_b;
	const ShapeRecord *r_src = swapped ? rec_b : rec_a, *r_dst = swapped ? rec_a : rec_b;
	const SimdDVec3 rel_disp = (bodies.linear_velocities()[sa] - bodies.linear_velocities()[sb]) * dt;
	if (!is_unbounded_rec(shapes, r_dst)) {
		if (bounds_a != nullptr && bounds_b != nullptr) {
			if (!bounds_a->is_valid() || !bounds_b->is_valid()) return {};
			const SpaceBounds &b_src = swapped ? *bounds_b : *bounds_a, &b_dst = swapped ? *bounds_a : *bounds_b;
			const SimdDVec3 diff_c = b_dst.center - b_src.center;
			const SimdDVec3 diff_he = b_src.half_extents + b_dst.half_extents + SimdDVec3::splat(1.0e-4);
			double te = 0.0, tx = 0.0;
			if (!ray_slab_d(SimdDVec3::zero(), rel_disp, diff_c - diff_he, diff_c + diff_he, max_t, te, tx)) return {};
		} else if (!bounds_sweep_overlap(bodies.rotations()[sa], r_src->local_bounds, bodies.positions()[sb] - bodies.positions()[sa],
		                                 bodies.rotations()[sb], r_dst->local_bounds, rel_disp, max_t)) {
			return {};
		}
	}
	const SpacePos pos_src = bodies.positions()[sa];
	MaterialId mat_b = kInvalidIndex;
	const LocalSweepHit local = sweep_shape_a_against_shape_b(
		r_src, SimdMat44::from_quat(bodies.rotations()[sa].to_quat_f32()), rel_disp,
		r_dst, shapes, LocalFrame64{bodies.positions()[sb] - pos_src, bodies.rotations()[sb], SimdDVec3(1.0, 1.0, 1.0)}, max_t, 0u, &mat_b);
	if (!local.hit && !local.initial_overlap) return {};
	return CcdHit{
		local.hit, local.initial_overlap, static_cast<float>(std::clamp(local.toi, 0.0, 1.0)),
		slot_a, slot_b, swapped ? local.sub_b : local.sub_a, swapped ? local.sub_a : local.sub_b,
		pos_src.translated(local.contact_point + bodies.linear_velocities()[sb] * (dt * local.toi)),
		(swapped ? -local.normal : local.normal).normalized_or(SimdDVec3::unit_y()).to_vec3f(),
		swapped ? kInvalidIndex : mat_b};
}

} // namespace

SpaceBounds SweptCcd::compute_swept_bounds(
	const SpacePos &pos, const DQuat &rot, SimdDVec3 lin_vel, SimdDVec3 ang_vel,
	double dt, const LocalBounds &local_bounds) noexcept {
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
	const SimdDVec3 rel = sph.center - b.center;
	const SimdDVec3 lo = SimdDVec3::max(-b.half_extents, rel - sph.half_extents);
	const SimdDVec3 hi = SimdDVec3::min(b.half_extents, rel + sph.half_extents);
	return (lo.x() <= hi.x() && lo.y() <= hi.y() && lo.z() <= hi.z()) ? SpaceBounds{b.center.translated((lo + hi) * 0.5), (hi - lo) * 0.5} : sph;
}

bool SweptCcd::needs_ccd(const BodyStore &bodies, const ShapeStore &shapes, uint32_t slot, double dt) noexcept {
	if (slot >= bodies.size() || dt <= 0.0 ||
	    bodies.motion_types()[slot] == static_cast<uint8_t>(MotionType::Static) ||
	    bodies.motion_qualities()[slot] != static_cast<uint8_t>(MotionQuality::LinearCast)) {
		return false;
	}
	const ShapeRecord *rec = shapes.find(bodies.shapes()[slot]);
	return (rec != nullptr && rec->inner_radius > 0.0f) && (bodies.linear_velocities()[slot].length() * dt > 0.5 * static_cast<double>(rec->inner_radius));
}

CcdHit SweptCcd::sweep_convex_against_body(
	const ConvexPrimitive &shape_a, const SpacePos &start_a, const DQuat &rot_a, SimdDVec3 disp_a,
	uint32_t slot_b, const BodyStore &bodies, const ShapeStore &shapes, double max_t) noexcept {
	if (slot_b >= bodies.size() || max_t < 0.0 || !is_solid_only_primitive(shape_a.kind)) return {};
	const ShapeRecord *rec_b = shapes.find(bodies.shapes()[slot_b]);
	if (rec_b == nullptr || rec_b->kind == ShapeKind::Empty) return {};
	const SimdDVec3 rel_b = bodies.positions()[slot_b] - start_a;
	const DQuat rot_b = bodies.rotations()[slot_b];
	if (!is_unbounded_rec(shapes, rec_b) && !bounds_sweep_overlap(rot_a, geom::local_bounds(shape_a), rel_b, rot_b, rec_b->local_bounds, disp_a, max_t)) {
		return {};
	}
	AffineSupport sup_a{};
	sup_a.prim = &shape_a;
	sup_a.tf = SimdMat44::from_quat(rot_a.to_quat_f32());
	sup_a.tf_t3 = sup_a.tf.transposed_3x3();
	MaterialId mat_b = kInvalidIndex;
	const LocalSweepHit local = sweep_affine_against_shape(sup_a, disp_a, rec_b, shapes, LocalFrame64{rel_b, rot_b, SimdDVec3(1.0, 1.0, 1.0)}, max_t, 0u, &mat_b);
	if (!local.hit && !local.initial_overlap) return {};
	return CcdHit{
		local.hit, local.initial_overlap, static_cast<float>(std::clamp(local.toi, 0.0, 1.0)),
		kInvalidIndex, slot_b, local.sub_a, local.sub_b,
		start_a.translated(local.contact_point), local.normal.normalized_or(SimdDVec3::unit_y()).to_vec3f(),
		mat_b};
}

CcdHit SweptCcd::sweep_body_pair(
	uint32_t slot_a, uint32_t slot_b, const BodyStore &bodies, const ShapeStore &shapes, double dt) noexcept {
	return sweep_body_pair_impl(slot_a, slot_b, bodies, shapes, dt, nullptr, nullptr, 1.0);
}

CcdHit SweptCcd::sweep_body_pair(
	uint32_t slot_a, uint32_t slot_b, const BodyStore &bodies, const ShapeStore &shapes,
	double dt, const SpaceBounds &bounds_a, const SpaceBounds &bounds_b, double max_t) noexcept {
	return sweep_body_pair_impl(slot_a, slot_b, bodies, shapes, dt, &bounds_a, &bounds_b, max_t);
}

bool SweptCcd::resolve_ccd_time_steal(
	uint32_t slot, const CcdHit &hit, BodyStore &bodies, double dt, float linear_slop_fraction,
	float restitution, const SimdDVec3 *swept_vel_override, const SimdDVec3 *other_swept_vel,
	bool enable_relativity, double speed_of_light) noexcept {
	if (!hit.hit || slot >= bodies.size() || dt <= 0.0) return false;
	const uint8_t mtype = bodies.motion_types()[slot];
	const uint8_t kDyn = static_cast<uint8_t>(MotionType::Dynamic);
	const uint8_t kStat = static_cast<uint8_t>(MotionType::Static);
	if (mtype == kStat) return false;
	const uint32_t other = (slot == hit.slot_a) ? hit.slot_b : hit.slot_a;
	const bool a_dyn = (mtype == kDyn), b_valid = (other < bodies.size());
	const bool b_stat = !b_valid || (bodies.motion_types()[other] == kStat);
	const bool b_dyn = b_valid && (bodies.motion_types()[other] == kDyn);
	const uint8_t dof_a = bodies.dof_masks()[slot], dof_b = b_valid ? bodies.dof_masks()[other] : 0u;
	SimdDVec3 n = SimdDVec3::from_vec3f(hit.normal);
	if (slot == hit.slot_b) n = -n;
	n = n.normalized_or(SimdDVec3::unit_y());
	const SimdDVec3 vel_a = bodies.linear_velocities()[slot];
	const SimdDVec3 vel_b = b_stat ? SimdDVec3::zero() : bodies.linear_velocities()[other];
	const SimdDVec3 sweep_v = mask_dof((swept_vel_override != nullptr) ? *swept_vel_override : vel_a, dof_a, 0u);
	const SimdDVec3 other_sv = b_stat ? SimdDVec3::zero() : mask_dof((other_swept_vel != nullptr) ? *other_swept_vel : vel_b, dof_b, 0u);
	const double sweep_vn = SimdDVec3::dot(sweep_v - other_sv, n);
	const double slop_frac = std::clamp(static_cast<double>(linear_slop_fraction), 0.0, 1.0);
	double safe_toi = std::clamp(static_cast<double>(hit.toi), 0.0, 1.0);
	if (!hit.initial_overlap && sweep_vn > kDirEps) {
		const double travel = sweep_vn * dt;
		safe_toi = std::max(0.0, safe_toi - std::min(std::max(1.5e-3, 1.0e-3 * slop_frac), 0.05 * travel) / travel);
	} else if (hit.initial_overlap) safe_toi = 0.0;
	if (safe_toi > 0.0) bodies.positions()[slot].advance(mask_dof(sweep_v * (dt * safe_toi), dof_a, 0u));
	const double v_n = SimdDVec3::dot(vel_a - vel_b, n);
	const double inv_eff = (a_dyn ? (static_cast<double>(bodies.inv_masses()[slot]) * mask_dof(n, dof_a, 0u).length_sq()) : 0.0)
		+ (b_dyn ? (static_cast<double>(bodies.inv_masses()[other]) * mask_dof(n, dof_b, 0u).length_sq()) : 0.0);
	if (v_n > 0.0 && inv_eff > 1.0e-12) {
		const double j = (1.0 + std::clamp(static_cast<double>(restitution), 0.0, 1.0)) * v_n / inv_eff;
		if (enable_relativity && std::isfinite(speed_of_light) && speed_of_light > 0.0) {
			if (a_dyn && bodies.inv_masses()[slot] > 0.0f) {
				const double ma = 1.0 / static_cast<double>(bodies.inv_masses()[slot]);
				bodies.linear_velocities()[slot] = mask_dof(matter::relativity::apply_relativistic_impulse(vel_a, n * (-j), ma, speed_of_light), dof_a, 0u);
				(void)bodies.activate(bodies.handle_at_slot(slot));
			}
			if (b_dyn && bodies.inv_masses()[other] > 0.0f) {
				const double mb = 1.0 / static_cast<double>(bodies.inv_masses()[other]);
				bodies.linear_velocities()[other] = mask_dof(matter::relativity::apply_relativistic_impulse(vel_b, n * j, mb, speed_of_light), dof_b, 0u);
				(void)bodies.activate(bodies.handle_at_slot(other));
			}
		} else {
			if (a_dyn) (void)bodies.apply_impulse(bodies.handle_at_slot(slot), n * (-j), true);
			if (b_dyn) (void)bodies.apply_impulse(bodies.handle_at_slot(other), n * j, true);
		}
	}
	return true;
}

} // namespace boil::spatial

// Boil Physics Engine — Layer 4 Analytic Swept CCD Fast Paths
// SPDX-License-Identifier: MIT

#pragma once

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/gjk_epa.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/shape_types.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace boil::geom {
class ConvexHull;
} // namespace boil::geom

namespace boil::spatial::ccd_analytic {

inline constexpr float kOverlapEps = 1.0e-5f;
inline constexpr double kDirEps = 1.0e-30;

struct AffineSupport {
	const geom::ConvexPrimitive *prim = nullptr;
	const geom::ConvexHull *hull = nullptr;
	math::SimdMat44 tf = math::SimdMat44::identity();
	math::SimdMat44 tf_t3 = math::SimdMat44::identity();
	bool exclude_radius = false;

	[[nodiscard]] static math::SimdVec3 eval(const void *ctx, math::SimdVec3 world_dir) noexcept;
	[[nodiscard]] geom::SupportFn as_support() const noexcept { return geom::SupportFn{this, &AffineSupport::eval}; }
};

struct LocalSweepHit {
	bool hit = false;
	bool initial_overlap = false;
	double toi = 1.0;
	SubShapeId sub_a = SubShapeId::empty();
	SubShapeId sub_b = SubShapeId::empty();
	math::SimdDVec3 contact_point = math::SimdDVec3::zero();
	math::SimdDVec3 normal = math::SimdDVec3::zero(); // A -> B
};

[[nodiscard]] inline LocalSweepHit swap_local_hit(LocalSweepHit h, math::SimdDVec3 disp_ab) noexcept {
	if (h.hit || h.initial_overlap) {
		h.normal = -h.normal;
		h.contact_point = h.contact_point + disp_ab * h.toi;
	}
	return h;
}

[[nodiscard]] inline bool consider_hit(
	LocalSweepHit &best, LocalSweepHit &first_outward, double &io_max_t, const LocalSweepHit &cand) noexcept {
	if (cand.initial_overlap && !cand.hit) {
		if (!first_outward.initial_overlap) first_outward = cand;
		return false;
	}
	if (cand.hit && cand.toi >= 0.0 && cand.toi <= io_max_t && (!best.hit || cand.toi < best.toi)) {
		best = cand;
		io_max_t = cand.toi;
		return true;
	}
	return false;
}

[[nodiscard]] inline LocalSweepHit eval_initial_dist(
	double sd0, math::SimdDVec3 n, math::SimdDVec3 disp, math::SimdDVec3 cp, double sep_eps = 1.0e-12) noexcept {
	const double vn = math::SimdDVec3::dot(disp, n);
	if (sd0 < -static_cast<double>(kOverlapEps)) {
		return LocalSweepHit{vn > sep_eps, true, 0.0, SubShapeId::empty(), SubShapeId::empty(), cp, n};
	}
	return (vn > sep_eps) ? LocalSweepHit{true, false, 0.0, SubShapeId::empty(), SubShapeId::empty(), cp, n} : LocalSweepHit{};
}

[[nodiscard]] inline math::SimdDVec3 perpendicular_d(math::SimdDVec3 u) noexcept {
	const math::SimdDVec3 ref = (std::abs(u.x()) < 0.9) ? math::SimdDVec3::unit_x() : math::SimdDVec3::unit_y();
	return math::SimdDVec3::cross(u, ref).normalized_or(math::SimdDVec3::unit_z());
}

void compute_support_aabb(geom::SupportFn sup, math::SimdDVec3 &out_min, math::SimdDVec3 &out_max) noexcept;

[[nodiscard]] bool ray_slab_d(
	math::SimdDVec3 orig, math::SimdDVec3 dir, math::SimdDVec3 bmin, math::SimdDVec3 bmax,
	double max_t, double &out_enter, double &out_exit) noexcept;

[[nodiscard]] bool is_pure_uniform_sphere(const AffineSupport &sup, float &out_radius) noexcept;
[[nodiscard]] bool try_decompose_capsule_f64(
	const AffineSupport &sup, math::SimdDVec3 &out_a0, math::SimdDVec3 &out_a1, double &out_r) noexcept;
[[nodiscard]] bool try_decompose_obb_f64(
	const AffineSupport &sup, math::SimdDVec3 &out_c, math::SimdDVec3 out_u[3],
	math::SimdDVec3 &out_core_he, double &out_rb) noexcept;

/// Returns core support point (without convex radius) when the shape supports exact split-radius casting.
[[nodiscard]] bool support_point_core(
	const geom::ConvexPrimitive &prim, math::SimdVec3 dir, math::SimdVec3 &out_pt, float &out_radius) noexcept;

[[nodiscard]] LocalSweepHit sweep_sphere_sphere_f64(
	math::SimdDVec3 ca, double ra, math::SimdDVec3 disp,
	math::SimdDVec3 cb, double rb, double max_t) noexcept;

[[nodiscard]] LocalSweepHit sweep_sphere_obb_f64(
	math::SimdDVec3 ca, double ra, math::SimdDVec3 disp,
	math::SimdDVec3 box_c, const math::SimdDVec3 box_u[3], math::SimdDVec3 core_he,
	double rb, double max_t) noexcept;

[[nodiscard]] LocalSweepHit sweep_sphere_capsule_f64(
	math::SimdDVec3 ca, double ra, math::SimdDVec3 disp,
	math::SimdDVec3 q0, math::SimdDVec3 q1, double rb, double max_t) noexcept;

/// Cancellation-free Citardauq root for a*t^2 + 2*b*t + c = 0 in [0, max_t] with a > 0, b < 0, c > 0.
[[nodiscard]] inline bool solve_quad_citardauq(
	double a, double b, double c, double max_t, double &out_t) noexcept {
	if (b <= -a * max_t && (a * max_t * max_t + 2.0 * b * max_t + c) > 0.0) return false;
	const double disc = b * b - a * c;
	if (disc < 0.0) return false;
	const double t = c / (-b + std::sqrt(disc));
	if (t < 0.0 || t > max_t) return false;
	out_t = t;
	return true;
}

[[nodiscard]] inline math::SimdDVec3 obb_support_f64(
	math::SimdDVec3 c, const math::SimdDVec3 u[3], math::SimdDVec3 h, math::SimdDVec3 dir) noexcept {
	return c + u[0] * (math::SimdDVec3::dot(dir, u[0]) >= 0.0 ? h.x() : -h.x())
		+ u[1] * (math::SimdDVec3::dot(dir, u[1]) >= 0.0 ? h.y() : -h.y())
		+ u[2] * (math::SimdDVec3::dot(dir, u[2]) >= 0.0 ? h.z() : -h.z());
}

[[nodiscard]] inline int thin_wall_axis(math::SimdDVec3 he) noexcept {
	const double h[3] = {he.x(), he.y(), he.z()};
	int k = (h[1] < h[0]) ? 1 : 0;
	if (h[2] < h[k]) k = 2;
	const int u = (k + 1) % 3, v = (k + 2) % 3;
	const double min_span = std::min(h[u], h[v]);
	return (min_span > 1.0e-6 && h[k] < 0.25 * min_span) ? k : -1;
}

[[nodiscard]] LocalSweepHit sweep_sphere_aabb_local_f64(
	const double p0[3], const double d[3], const double h[3],
	double ra, double rb, double max_t,
	math::SimdDVec3 box_c, const math::SimdDVec3 box_u[3]) noexcept;

[[nodiscard]] bool sweep_capsule_obb_f64(
	math::SimdDVec3 c0, math::SimdDVec3 c1, double ra, math::SimdDVec3 disp,
	math::SimdDVec3 box_c, const math::SimdDVec3 box_u[3], math::SimdDVec3 box_he,
	double rb_box, double max_t, LocalSweepHit &out) noexcept;

[[nodiscard]] LocalSweepHit sweep_capsule_capsule_f64(
	math::SimdDVec3 a0, math::SimdDVec3 a1, double ra, math::SimdDVec3 disp,
	math::SimdDVec3 b0, math::SimdDVec3 b1, double rb, double max_t) noexcept;

[[nodiscard]] bool obb_sat_sweep_f64(
	math::SimdDVec3 ca, const math::SimdDVec3 ua[3], math::SimdDVec3 ha_v, math::SimdDVec3 disp,
	math::SimdDVec3 cb, const math::SimdDVec3 ub[3], math::SimdDVec3 hb_v,
	double max_t, bool exact_hit, LocalSweepHit &out,
	double rb_a = 0.0, double rb_b = 0.0,
	bool *out_resolved = nullptr, double *out_t_enter = nullptr) noexcept;

/// Unified analytic-first convex-vs-convex sweep with split-radius GJK-RayCast fallback.
[[nodiscard]] LocalSweepHit sweep_affine_against_affine(
	const AffineSupport &sup_a, math::SimdDVec3 disp_a, const AffineSupport &sup_b, double max_t) noexcept;

} // namespace boil::spatial::ccd_analytic

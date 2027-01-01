// Boil Physics Engine — Layer 5 Geometry-Derived Potential-Flow Water Added Mass
// SPDX-License-Identifier: MIT

#include "L5_domains/fluid/fluid_added_mass.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>

namespace boil::fluid {
namespace {

inline constexpr uint32_t kMaxShapeDepth = 16u;
inline constexpr double kFourThirdsPi = (4.0 / 3.0) * std::numbers::pi_v<double>;
inline constexpr double kMinAxisRatio = 1.0e-4;

// Carlson's symmetric elliptic integral R_D(x, y, z) = (3/2) * int_0^inf dt / sqrt((t+x)(t+y)(t+z)^3).
[[nodiscard]] double carlson_rd(double x, double y, double z) noexcept {
	constexpr double kErrTol = 1.0e-7;
	double sum = 0.0, fac = 1.0;
	for (int iter = 0; iter < 64; ++iter) {
		const double sx = std::sqrt(x), sy = std::sqrt(y), sz = std::sqrt(z);
		const double alamb = sx * (sy + sz) + sy * sz;
		sum += fac / (sz * (z + alamb));
		fac *= 0.25;
		x = 0.25 * (x + alamb);
		y = 0.25 * (y + alamb);
		z = 0.25 * (z + alamb);
		const double ave = 0.2 * (x + y + 3.0 * z);
		const double dx = (ave - x) / ave, dy = (ave - y) / ave, dz = (ave - z) / ave;
		if (std::max({std::abs(dx), std::abs(dy), std::abs(dz)}) < kErrTol) {
			const double ea = dx * dy, eb = dz * dz;
			const double ec = ea - eb, ed = ea - 6.0 * eb, ee = ed + 2.0 * ec;
			const double poly = 1.0 +
				ed * (-(3.0 / 14.0) + (9.0 / 88.0) * ed - (4.5 / 26.0) * dz * ee) +
				dz * ((1.0 / 6.0) * ee + dz * (-(9.0 / 22.0) * ec + dz * (3.0 / 26.0) * ea));
			return 3.0 * sum + (fac * poly) / (ave * std::sqrt(ave));
		}
	}
	const double ave = 0.2 * (x + y + 3.0 * z);
	return 3.0 * sum + fac / (ave * std::sqrt(ave));
}

// Lamb (1932) rotational added inertia about the axis orthogonal to semi-axes (b, c).
[[nodiscard]] double lamb_rot_added_inertia(
	double m_disp, double b, double c, double beta0, double gamma0) noexcept {
	const double max_bc = std::max(b, c);
	if (max_bc <= 0.0 || std::abs(b - c) <= 1.0e-5 * max_bc) return 0.0;
	if (b < c) { std::swap(b, c); std::swap(beta0, gamma0); }
	const double b2 = b * b, c2 = c * c, diff = b2 - c2, dg = gamma0 - beta0;
	const double denom = 2.0 * diff - (b2 + c2) * dg;
	return (denom <= 1.0e-15 * b2) ? 0.0 : (0.2 * m_disp * ((diff * diff * dg) / denom));
}

void lamb_ellipsoid(
	double raw_a, double raw_b, double raw_c, double volume_override, double rho_f,
	math::SimdVec3 &out_m, math::SimdVec3 &out_i) noexcept {
	const double max_axis = std::max({raw_a, raw_b, raw_c});
	if (!std::isfinite(max_axis) || max_axis <= 0.0 || rho_f <= 0.0) return;
	double a = std::max(raw_a, kMinAxisRatio * max_axis);
	double b = std::max(raw_b, kMinAxisRatio * max_axis);
	double c = std::max(raw_c, kMinAxisRatio * max_axis);
	double vol = kFourThirdsPi * a * b * c;
	if (volume_override > 0.0 && std::isfinite(volume_override)) {
		const double s = std::cbrt(volume_override / vol);
		a *= s; b *= s; c *= s;
		vol = volume_override;
	}
	const double m_disp = rho_f * vol;
	const double norm_s = std::max({a, b, c});
	const double na = a / norm_s, nb = b / norm_s, nc = c / norm_s;
	const double a2 = na * na, b2 = nb * nb, c2 = nc * nc;
	const double pref = (2.0 / 3.0) * na * nb * nc;
	const double a0 = std::clamp(pref * carlson_rd(b2, c2, a2), 0.0, 2.0 - 1.0e-9);
	const double b0 = std::clamp(pref * carlson_rd(c2, a2, b2), 0.0, 2.0 - 1.0e-9);
	const double g0 = std::clamp(pref * carlson_rd(a2, b2, c2), 0.0, 2.0 - 1.0e-9);
	out_m = math::SimdVec3(static_cast<float>(m_disp * (a0 / (2.0 - a0))),
		static_cast<float>(m_disp * (b0 / (2.0 - b0))), static_cast<float>(m_disp * (g0 / (2.0 - g0))));
	out_i = math::SimdVec3(static_cast<float>(lamb_rot_added_inertia(m_disp, b, c, b0, g0)),
		static_cast<float>(lamb_rot_added_inertia(m_disp, c, a, g0, a0)),
		static_cast<float>(lamb_rot_added_inertia(m_disp, a, b, a0, b0)));
}

[[nodiscard]] math::SimdVec3 rotate_diag_approx(const math::SimdQuat &q, math::SimdVec3 d) noexcept {
	const math::SimdMat44 r = math::SimdMat44::from_quat(q);
	auto sq = [](float v) noexcept { return v * v; };
	return math::SimdVec3(
		sq(r.c[0].x()) * d.x() + sq(r.c[1].x()) * d.y() + sq(r.c[2].x()) * d.z(),
		sq(r.c[0].y()) * d.x() + sq(r.c[1].y()) * d.y() + sq(r.c[2].y()) * d.z(),
		sq(r.c[0].z()) * d.x() + sq(r.c[1].z()) * d.y() + sq(r.c[2].z()) * d.z());
}

void estimate_impl(
	const geom::ShapeStore &shapes, ShapeHandle h, math::SimdVec3 scale, double rho_f,
	uint32_t depth, math::SimdVec3 &out_m, math::SimdVec3 &out_i) noexcept {
	if (depth >= kMaxShapeDepth) return;
	const geom::ShapeRecord *rec = shapes.find(h);
	if (rec == nullptr) return;
	const double sx = std::abs(double(scale.x())), sy = std::abs(double(scale.y())), sz = std::abs(double(scale.z())), vs = sx * sy * sz;
	const auto &d = rec->primitive.data;
	constexpr double kPi = std::numbers::pi_v<double>;
	switch (rec->kind) {
	case geom::ShapeKind::Sphere: {
		const double r = d.sphere.radius;
		if (r <= 0.0 || !std::isfinite(r)) return;
		if (std::abs(sx - sy) <= 1.0e-5 * sx && std::abs(sx - sz) <= 1.0e-5 * sx) {
			const double rs = r * sx;
			out_m = math::SimdVec3::splat(static_cast<float>(0.5 * rho_f * kFourThirdsPi * rs * rs * rs));
			out_i = math::SimdVec3::zero();
		} else { lamb_ellipsoid(r * sx, r * sy, r * sz, 0.0, rho_f, out_m, out_i); }
		return;
	}
	case geom::ShapeKind::Box: {
		const double cr = std::max(0.0, double(d.box.convex_radius));
		const double hx = (d.box.half_extents.x() + cr) * sx, hy = (d.box.half_extents.y() + cr) * sy, hz = (d.box.half_extents.z() + cr) * sz;
		lamb_ellipsoid(hx, hy, hz, 8.0 * hx * hy * hz, rho_f, out_m, out_i); return;
	}
	case geom::ShapeKind::Capsule: {
		const double hh = std::max(0.0, double(d.capsule.half_height)), r = std::max(0.0, double(d.capsule.radius));
		lamb_ellipsoid(r * sx, (hh + r) * sy, r * sz, (kPi * r * r * (2.0 * hh) + kFourThirdsPi * r * r * r) * vs, rho_f, out_m, out_i); return;
	}
	case geom::ShapeKind::TaperedCapsule: {
		const double hh = std::max(0.0, double(d.tapered_capsule.half_height));
		const double rt = std::max(0.0, double(d.tapered_capsule.top_radius)), rb = std::max(0.0, double(d.tapered_capsule.bottom_radius)), ra = 0.5 * (rt + rb);
		const double v = ((kPi * 2.0 * hh / 3.0) * (rt * rt + rt * rb + rb * rb) + 0.5 * kFourThirdsPi * (rt * rt * rt + rb * rb * rb)) * vs;
		lamb_ellipsoid(ra * sx, (hh + ra) * sy, ra * sz, v, rho_f, out_m, out_i); return;
	}
	case geom::ShapeKind::Cylinder: {
		const double hh = std::max(0.0, double(d.cylinder.half_height)), r = std::max(0.0, double(d.cylinder.radius));
		lamb_ellipsoid(r * sx, hh * sy, r * sz, kPi * r * r * (2.0 * hh) * vs, rho_f, out_m, out_i); return;
	}
	case geom::ShapeKind::TaperedCylinder: {
		const double hh = std::max(0.0, double(d.tapered_cylinder.half_height));
		const double rt = std::max(0.0, double(d.tapered_cylinder.top_radius)), rb = std::max(0.0, double(d.tapered_cylinder.bottom_radius));
		lamb_ellipsoid(0.5 * (rt + rb) * sx, hh * sy, 0.5 * (rt + rb) * sz, (kPi * 2.0 * hh / 3.0) * (rt * rt + rt * rb + rb * rb) * vs, rho_f, out_m, out_i); return;
	}
	case geom::ShapeKind::ConvexHull:
	case geom::ShapeKind::Compound:
		if (rec->local_bounds.is_valid()) {
			const math::SimdVec3 he = rec->local_bounds.half_extents();
			lamb_ellipsoid(he.x() * sx, he.y() * sy, he.z() * sz, 0.0, rho_f, out_m, out_i);
		}
		return;
	case geom::ShapeKind::Scaled:
		estimate_impl(shapes, rec->decorator.child, scale * rec->decorator.scale, rho_f, depth + 1u, out_m, out_i);
		return;
	case geom::ShapeKind::Transformed: {
		math::SimdVec3 cm = math::SimdVec3::zero(), ci = math::SimdVec3::zero();
		estimate_impl(shapes, rec->decorator.child, scale, rho_f, depth + 1u, cm, ci);
		out_m = rotate_diag_approx(rec->decorator.rotation, cm);
		out_i = rotate_diag_approx(rec->decorator.rotation, ci);
		return;
	}
	case geom::ShapeKind::OffsetCom:
		estimate_impl(shapes, rec->decorator.child, scale, rho_f, depth + 1u, out_m, out_i);
		return;
	default:
		return;
	}
}

} // namespace

void estimate_added_mass_and_inertia(
	const geom::ShapeStore &shapes, ShapeHandle shape, float fluid_density_kg_m3,
	math::SimdVec3 &out_added_mass_diag, math::SimdVec3 &out_added_inertia_diag) noexcept {
	out_added_mass_diag = math::SimdVec3::zero();
	out_added_inertia_diag = math::SimdVec3::zero();
	if (!shape.is_valid() || !std::isfinite(fluid_density_kg_m3) || fluid_density_kg_m3 <= 0.0f) return;
	estimate_impl(shapes, shape, math::SimdVec3::splat(1.0f), static_cast<double>(fluid_density_kg_m3),
		0u, out_added_mass_diag, out_added_inertia_diag);
}

} // namespace boil::fluid

// Boil Physics Engine — Layer 2 Analytic Convex Primitives & Fast Collision Dispatch
// SPDX-License-Identifier: MIT

#include "L2_geometry/primitives.hpp"
#include "L2_geometry/gjk_epa.hpp"

#include <algorithm>
#include <cmath>

namespace boil::geom {
namespace {

constexpr float kEps = 1.0e-6f;
constexpr float kEpsSq = 1.0e-12f;
constexpr float kContactSlop = 1.0e-6f;
constexpr float kPlaneBound = 1.0e15f;

using math::SimdMat44;
using math::SimdVec3;
using math::SimdVec4;

[[nodiscard]] BOIL_FORCE_INLINE float clampf(float v, float lo, float hi) noexcept { return std::max(lo, std::min(v, hi)); }
[[nodiscard]] BOIL_FORCE_INLINE float sign_nz(float v) noexcept { return (v >= 0.0f) ? 1.0f : -1.0f; }

[[nodiscard]] SimdVec3 box_core_half(const BoxDesc &b, float &out_r) noexcept {
	const float min_h = std::min(b.half_extents.x(), std::min(b.half_extents.y(), b.half_extents.z()));
	out_r = clampf(b.convex_radius, 0.0f, std::max(0.0f, min_h));
	return SimdVec3::max(b.half_extents - SimdVec3::splat(out_r), SimdVec3::zero());
}

[[nodiscard]] SimdVec3 closest_point_on_triangle(SimdVec3 p, SimdVec3 a, SimdVec3 b, SimdVec3 c) noexcept {
	// Ericson, Real-Time Collision Detection, §5.1.5
	const SimdVec3 ab = b - a, ac = c - a, ap = p - a;
	const float d1 = SimdVec3::dot(ab, ap), d2 = SimdVec3::dot(ac, ap);
	if (d1 <= 0.0f && d2 <= 0.0f) return a;
	const SimdVec3 bp = p - b;
	const float d3 = SimdVec3::dot(ab, bp), d4 = SimdVec3::dot(ac, bp);
	if (d3 >= 0.0f && d4 <= d3) return b;
	const float vc = d1 * d4 - d3 * d2;
	if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
		return a + ab * ((d1 - d3 > kEpsSq) ? (d1 / (d1 - d3)) : 0.0f);
	}
	const SimdVec3 cp = p - c;
	const float d5 = SimdVec3::dot(ab, cp), d6 = SimdVec3::dot(ac, cp);
	if (d6 >= 0.0f && d5 <= d6) return c;
	const float vb = d5 * d2 - d1 * d6;
	if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
		return a + ac * ((d2 - d6 > kEpsSq) ? (d2 / (d2 - d6)) : 0.0f);
	}
	const float va = d3 * d6 - d5 * d4;
	if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
		const float denom = (d4 - d3) + (d5 - d6);
		return b + (c - b) * ((denom > kEpsSq) ? ((d4 - d3) / denom) : 0.0f);
	}
	const float sum = va + vb + vc;
	return (sum > kEpsSq) ? (a + ab * (vb / sum) + ac * (vc / sum)) : a;
}

struct SolidIntegrals { double volume = 0.0, m1_y = 0.0, i_axial = 0.0, i_trans_org = 0.0; };

[[nodiscard]] SolidIntegrals frustum_integrals(double y_bot, double y_top, double r1, double r2) noexcept {
	const double h = y_top - y_bot;
	const double s2 = r1 * r1 + r1 * r2 + r2 * r2;
	if (h <= 0.0 || s2 <= 0.0) return {};
	const double v = (units::kPi * h / 3.0) * s2;
	const double z_bar = (h * 0.25) * (r1 * r1 + 2.0 * r1 * r2 + 3.0 * r2 * r2) / s2;
	const double y_com = y_bot + z_bar;
	const double s4 = r1 * r1 * r1 * r1 + r1 * r1 * r1 * r2 + r1 * r1 * r2 * r2 + r1 * r2 * r2 * r2 + r2 * r2 * r2 * r2;
	const double i_ax = (0.3 * v) * (s4 / s2);
	const double i_tr_com = 0.5 * i_ax + (v * h * h) * (r1 * r1 + 3.0 * r1 * r2 + 6.0 * r2 * r2) / (10.0 * s2) - v * z_bar * z_bar;
	return {v, v * y_com, i_ax, i_tr_com + v * y_com * y_com};
}

[[nodiscard]] SolidIntegrals spherical_cap_integrals(double r, double a, double center_y, double dir_sign) noexcept {
	if (r <= 0.0 || a >= r) return {};
	const double ac = std::max(-r, a);
	const double r2 = r * r, r3 = r2 * r, r4 = r2 * r2, r5 = r4 * r;
	const double a2 = ac * ac, a3 = a2 * ac, a4 = a2 * a2, a5 = a4 * ac;
	const double v = units::kPi * ((2.0 / 3.0) * r3 - (r2 * ac - a3 / 3.0));
	const double m1 = units::kPi * (0.25 * r4 - (0.5 * r2 * a2 - 0.25 * a4));
	const double i_ax = 0.5 * units::kPi * ((8.0 / 15.0) * r5 - (r4 * ac - (2.0 / 3.0) * r2 * a3 + a5 / 5.0));
	const double i_y2 = units::kPi * ((2.0 / 15.0) * r5 - (r2 * a3 / 3.0 - a5 / 5.0));
	return {v, dir_sign * (m1 + (dir_sign * center_y) * v), i_ax,
	        (0.5 * i_ax + i_y2) + 2.0 * (dir_sign * center_y) * m1 + center_y * center_y * v};
}

[[nodiscard]] MassProperties finalize_rev_mass(const SolidIntegrals &tot, float density) noexcept {
	MassProperties mp;
	if (tot.volume <= 0.0 || density <= 0.0f) return mp;
	const double com_y = tot.m1_y / tot.volume;
	const float i_ax = static_cast<float>(std::max(0.0, tot.i_axial) * static_cast<double>(density));
	const float i_tr = static_cast<float>(std::max(0.0, tot.i_trans_org - tot.volume * com_y * com_y) * static_cast<double>(density));
	mp.volume = static_cast<float>(tot.volume);
	mp.mass = static_cast<float>(tot.volume * static_cast<double>(density));
	mp.center_of_mass = SimdVec3(0.0f, static_cast<float>(com_y), 0.0f);
	mp.inertia = SimdMat44::scale(SimdVec3(i_tr, i_ax, i_tr));
	return mp;
}

[[nodiscard]] ClosestPointResult closest_point_tapered_cylinder_2d(
	float rho, float y, float hh, float r_top, float r_bot, float r_eff, SimdVec3 ur) noexcept {
	const float ch = std::max(0.0f, hh - r_eff);
	const float ct = std::max(0.0f, r_top - r_eff), cb = std::max(0.0f, r_bot - r_eff);
	auto seg_d2 = [](float px, float py, float ax, float ay, float bx, float by, float &ox, float &oy) noexcept {
		const float abx = bx - ax, aby = by - ay, l2 = abx * abx + aby * aby;
		const float t = (l2 > kEpsSq) ? clampf(((px - ax) * abx + (py - ay) * aby) / l2, 0.0f, 1.0f) : 0.0f;
		ox = ax + abx * t; oy = ay + aby * t;
		return (px - ox) * (px - ox) + (py - oy) * (py - oy);
	};
	float x0, y0, x1, y1, x2, y2;
	const float d0 = seg_d2(rho, y, 0.0f, ch, ct, ch, x0, y0);
	const float d1 = seg_d2(rho, y, cb, -ch, ct, ch, x1, y1);
	const float d2 = seg_d2(rho, y, 0.0f, -ch, cb, -ch, x2, y2);
	float bd2 = d0, bx = x0, by = y0; int seg = 0;
	if (d1 < bd2) { bd2 = d1; bx = x1; by = y1; seg = 1; }
	if (d2 < bd2) { bd2 = d2; bx = x2; by = y2; seg = 2; }
	const float frac = (ch > kEps) ? clampf((y + ch) / (2.0f * ch), 0.0f, 1.0f) : 0.5f;
	const bool inside = (std::abs(y) <= ch) && (rho <= cb + (ct - cb) * frac);
	const float dist = std::sqrt(bd2);
	float nx_r = 0.0f, ny = 1.0f;
	if (dist > kEps) {
		const float inv = (inside ? -1.0f : 1.0f) / dist;
		nx_r = (rho - bx) * inv; ny = (y - by) * inv;
	} else if (seg == 2) { ny = -1.0f; }
	else if (seg == 1) {
		const float sx = 2.0f * ch, sy = cb - ct, sl = std::sqrt(sx * sx + sy * sy);
		nx_r = (sl > kEps) ? (sx / sl) : 1.0f; ny = (sl > kEps) ? (sy / sl) : 0.0f;
	}
	ClosestPointResult res;
	res.normal = (ur * nx_r + SimdVec3::unit_y() * ny).normalized_or(SimdVec3::unit_y());
	res.point = ur * bx + SimdVec3::unit_y() * by + res.normal * r_eff;
	res.signed_distance = (inside ? -dist : dist) - r_eff;
	return res;
}

[[nodiscard]] RayHit ray_cast_sphere(SimdVec3 center, float radius, const Ray3f &ray) noexcept {
	RayHit hit;
	const float a = SimdVec3::dot(ray.direction, ray.direction);
	if (a <= kEpsSq) return hit;
	const SimdVec3 oc = ray.origin - center;
	const float b = SimdVec3::dot(oc, ray.direction);
	const float c = SimdVec3::dot(oc, oc) - radius * radius;
	if (c <= 0.0f) {
		return RayHit{true, 0.0f, (oc.length_sq() > kEpsSq) ? oc.normalized() : -ray.direction.normalized_or(SimdVec3::unit_y()),
		              SubShapeId::empty(), kDefaultMaterialId};
	}
	const float disc = b * b - a * c;
	if (disc < 0.0f) return hit;
	const float t = (-b - std::sqrt(disc)) / a;
	if (t >= 0.0f && t <= ray.max_t) {
		hit.hit = true; hit.t = t;
		hit.normal = (ray.origin + ray.direction * t - center).normalized_or(SimdVec3::unit_y());
	}
	return hit;
}

[[nodiscard]] RayHit ray_cast_box(const BoxDesc &b, const Ray3f &ray) noexcept {
	RayHit hit;
	const float o[3] = {ray.origin.x(), ray.origin.y(), ray.origin.z()};
	const float d[3] = {ray.direction.x(), ray.direction.y(), ray.direction.z()};
	const float h[3] = {b.half_extents.x(), b.half_extents.y(), b.half_extents.z()};
	float t_min = 0.0f, t_max = ray.max_t, hit_sign = 1.0f;
	int hit_axis = -1;
	for (int i = 0; i < 3; ++i) {
		if (std::abs(d[i]) <= 1.0e-8f) {
			if (o[i] < -h[i] || o[i] > h[i]) return hit;
		} else {
			const float inv_d = 1.0f / d[i];
			float t1 = (-h[i] - o[i]) * inv_d, t2 = (h[i] - o[i]) * inv_d, s1 = -1.0f;
			if (t1 > t2) { std::swap(t1, t2); s1 = 1.0f; }
			if (t1 > t_min) { t_min = t1; hit_axis = i; hit_sign = s1; }
			t_max = std::min(t_max, t2);
			if (t_min > t_max) return hit;
		}
	}
	hit.hit = true; hit.t = t_min;
	hit.normal = (hit_axis == 0) ? SimdVec3(hit_sign, 0.0f, 0.0f)
		: (hit_axis == 1) ? SimdVec3(0.0f, hit_sign, 0.0f)
		: (hit_axis == 2) ? SimdVec3(0.0f, 0.0f, hit_sign)
		: -ray.direction.normalized_or(SimdVec3::unit_y());
	return hit;
}

[[nodiscard]] RayHit ray_cast_cone_frustum(float hh, float r_top, float r_bot, const Ray3f &ray) noexcept {
	RayHit best;
	const float ox = ray.origin.x(), oy = ray.origin.y(), oz = ray.origin.z();
	const float dx = ray.direction.x(), dy = ray.direction.y(), dz = ray.direction.z();
	auto consider = [&](float t, SimdVec3 n) noexcept {
		if (t >= 0.0f && t <= ray.max_t && (!best.hit || t < best.t)) {
			best.hit = true; best.t = t; best.normal = n.normalized_or(SimdVec3::unit_y());
		}
	};
	if (std::abs(oy) <= hh) {
		const float r_y = r_bot + (r_top - r_bot) * ((hh > kEps) ? ((oy + hh) / (2.0f * hh)) : 0.5f);
		if (ox * ox + oz * oz <= r_y * r_y) {
			return RayHit{true, 0.0f, -ray.direction.normalized_or(SimdVec3::unit_y()), SubShapeId::empty(), kDefaultMaterialId};
		}
	}
	if (std::abs(dy) > 1.0e-8f) {
		const float tt = (hh - oy) / dy, tb = (-hh - oy) / dy;
		if (tt >= 0.0f && (ox + dx * tt) * (ox + dx * tt) + (oz + dz * tt) * (oz + dz * tt) <= r_top * r_top) consider(tt, SimdVec3::unit_y());
		if (tb >= 0.0f && (ox + dx * tb) * (ox + dx * tb) + (oz + dz * tb) * (oz + dz * tb) <= r_bot * r_bot) consider(tb, -SimdVec3::unit_y());
	}
	const float r_mid = 0.5f * (r_top + r_bot), k = (hh > kEps) ? ((r_top - r_bot) / (2.0f * hh)) : 0.0f;
	const float ro = r_mid + k * oy;
	const float a = dx * dx + dz * dz - k * k * dy * dy, b = ox * dx + oz * dz - k * ro * dy, c = ox * ox + oz * oz - ro * ro;
	auto check_side = [&](float t) noexcept {
		const float py = oy + dy * t;
		if (t >= 0.0f && py >= -hh - kEps && py <= hh + kEps) {
			consider(t, SimdVec3(ox + dx * t, -k * (r_mid + k * py), oz + dz * t));
		}
	};
	if (std::abs(a) > 1.0e-10f) {
		const float disc = b * b - a * c;
		if (disc >= 0.0f) { const float sq = std::sqrt(disc); check_side((-b - sq) / a); check_side((-b + sq) / a); }
	} else if (std::abs(b) > 1.0e-10f) { check_side(-c / (2.0f * b)); }
	return best;
}

[[nodiscard]] RayHit ray_cast_triangle(const TriangleDesc &tri, const Ray3f &ray) noexcept {
	RayHit hit;
	const SimdVec3 e1 = tri.v1 - tri.v0, e2 = tri.v2 - tri.v0, h = SimdVec3::cross(ray.direction, e2);
	const float a = SimdVec3::dot(e1, h);
	if (std::abs(a) < 1.0e-8f) return hit;
	const float f = 1.0f / a;
	const SimdVec3 s = ray.origin - tri.v0;
	const float u = f * SimdVec3::dot(s, h);
	if (u < 0.0f || u > 1.0f) return hit;
	const SimdVec3 q = SimdVec3::cross(s, e1);
	const float v = f * SimdVec3::dot(ray.direction, q);
	if (v < 0.0f || u + v > 1.0f) return hit;
	const float t = f * SimdVec3::dot(e2, q);
	if (t >= 0.0f && t <= ray.max_t) {
		SimdVec3 n = SimdVec3::cross(e1, e2).normalized_or(SimdVec3::unit_y());
		hit.hit = true; hit.t = t; hit.normal = (SimdVec3::dot(n, ray.direction) > 0.0f) ? -n : n;
	}
	return hit;
}

[[nodiscard]] RayHit ray_cast_plane(const PlaneDesc &pl, const Ray3f &ray) noexcept {
	const SimdVec3 n = pl.normal.normalized_or(SimdVec3::unit_y());
	const float sd = SimdVec3::dot(n, ray.origin) + pl.constant;
	if (sd <= 0.0f) return RayHit{true, 0.0f, n, SubShapeId::empty(), kDefaultMaterialId};
	const float denom = SimdVec3::dot(n, ray.direction);
	if (denom < -1.0e-8f) {
		const float t = -sd / denom;
		if (t >= 0.0f && t <= ray.max_t) return RayHit{true, t, n, SubShapeId::empty(), kDefaultMaterialId};
	}
	return RayHit{};
}

void build_box_face_verts(SimdVec3 center, const SimdVec3 axes[3], const float half[3], int axis, float sign, SimdVec3 out[4]) noexcept {
	const int i1 = (axis + 1) % 3, i2 = (axis + 2) % 3;
	const SimdVec3 t1 = (sign > 0.0f) ? axes[i1] : -axes[i1], t2 = axes[i2];
	const SimdVec3 fc = center + axes[axis] * (sign * half[axis]);
	const SimdVec3 e1 = t1 * half[i1], e2 = t2 * half[i2];
	out[0] = fc - e1 - e2; out[1] = fc + e1 - e2; out[2] = fc + e1 + e2; out[3] = fc - e1 + e2;
}

} // namespace

void closest_points_segment_segment(
	SimdVec3 a0, SimdVec3 a1, SimdVec3 b0, SimdVec3 b1,
	float &out_s, float &out_t, SimdVec3 &out_ca, SimdVec3 &out_cb) noexcept {
	const SimdVec3 d1 = a1 - a0, d2 = b1 - b0, r = a0 - b0;
	const float a = SimdVec3::dot(d1, d1), e = SimdVec3::dot(d2, d2), f = SimdVec3::dot(d2, r);
	float s = 0.0f, t = 0.0f;
	if (a <= kEpsSq && e > kEpsSq) { t = clampf(f / e, 0.0f, 1.0f); }
	else if (a > kEpsSq) {
		const float c = SimdVec3::dot(d1, r);
		if (e <= kEpsSq) { s = clampf(-c / a, 0.0f, 1.0f); }
		else {
			const float b = SimdVec3::dot(d1, d2), denom = a * e - b * b;
			s = (denom > kEpsSq) ? clampf((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
			t = (b * s + f) / e;
			if (t < 0.0f) { t = 0.0f; s = clampf(-c / a, 0.0f, 1.0f); }
			else if (t > 1.0f) { t = 1.0f; s = clampf((b - c) / a, 0.0f, 1.0f); }
		}
	}
	out_s = s; out_t = t;
	out_ca = a0 + d1 * s; out_cb = b0 + d2 * t;
}

LocalBounds local_bounds(const ConvexPrimitive &prim) noexcept {
	switch (prim.kind) {
	case ShapeKind::Sphere: {
		const SimdVec3 r = SimdVec3::splat(std::max(0.0f, prim.data.sphere.radius));
		return LocalBounds{-r, r};
	}
	case ShapeKind::Box: {
		const SimdVec3 h = SimdVec3::max(prim.data.box.half_extents, SimdVec3::zero());
		return LocalBounds{-h, h};
	}
	case ShapeKind::Capsule: {
		const float r = std::max(0.0f, prim.data.capsule.radius), h = std::max(0.0f, prim.data.capsule.half_height) + r;
		return LocalBounds{SimdVec3(-r, -h, -r), SimdVec3(r, h, r)};
	}
	case ShapeKind::TaperedCapsule: {
		const float hh = std::max(0.0f, prim.data.tapered_capsule.half_height);
		const float rt = std::max(0.0f, prim.data.tapered_capsule.top_radius), rb = std::max(0.0f, prim.data.tapered_capsule.bottom_radius);
		const float rxz = std::max(rt, rb);
		return LocalBounds{SimdVec3(-rxz, std::min(-hh - rb, hh - rt), -rxz), SimdVec3(rxz, std::max(hh + rt, -hh + rb), rxz)};
	}
	case ShapeKind::Cylinder: {
		const float r = std::max(0.0f, prim.data.cylinder.radius), h = std::max(0.0f, prim.data.cylinder.half_height);
		return LocalBounds{SimdVec3(-r, -h, -r), SimdVec3(r, h, r)};
	}
	case ShapeKind::TaperedCylinder: {
		const float r = std::max(std::max(0.0f, prim.data.tapered_cylinder.top_radius), std::max(0.0f, prim.data.tapered_cylinder.bottom_radius));
		const float h = std::max(0.0f, prim.data.tapered_cylinder.half_height);
		return LocalBounds{SimdVec3(-r, -h, -r), SimdVec3(r, h, r)};
	}
	case ShapeKind::Triangle: {
		LocalBounds b = LocalBounds::empty();
		b.expand(prim.data.triangle.v0); b.expand(prim.data.triangle.v1); b.expand(prim.data.triangle.v2);
		return b;
	}
	case ShapeKind::Plane: return LocalBounds{SimdVec3::splat(-kPlaneBound), SimdVec3::splat(kPlaneBound)};
	default: return LocalBounds::empty();
	}
}

SimdVec3 support_point(const ConvexPrimitive &prim, SimdVec3 dir) noexcept {
	switch (prim.kind) {
	case ShapeKind::Sphere:
		return dir.normalized_or(SimdVec3::unit_x()) * std::max(0.0f, prim.data.sphere.radius);
	case ShapeKind::Box: {
		float r_eff = 0.0f;
		const SimdVec3 core = box_core_half(prim.data.box, r_eff);
		const SimdVec3 v(dir.x() >= 0.0f ? core.x() : -core.x(), dir.y() >= 0.0f ? core.y() : -core.y(), dir.z() >= 0.0f ? core.z() : -core.z());
		return (r_eff > 0.0f) ? (v + dir.normalized_or(SimdVec3::unit_x()) * r_eff) : v;
	}
	case ShapeKind::Capsule: {
		const float hh = std::max(0.0f, prim.data.capsule.half_height), r = std::max(0.0f, prim.data.capsule.radius);
		return SimdVec3(0.0f, (dir.y() >= 0.0f) ? hh : -hh, 0.0f) + dir.normalized_or(SimdVec3::unit_y()) * r;
	}
	case ShapeKind::TaperedCapsule: {
		const float hh = std::max(0.0f, prim.data.tapered_capsule.half_height);
		const float rt = std::max(0.0f, prim.data.tapered_capsule.top_radius), rb = std::max(0.0f, prim.data.tapered_capsule.bottom_radius);
		const float d_len = dir.length();
		const SimdVec3 du = (d_len > kEps) ? (dir / d_len) : SimdVec3::unit_y();
		return (hh * dir.y() + rt * d_len >= -hh * dir.y() + rb * d_len)
			? (SimdVec3(0.0f, hh, 0.0f) + du * rt) : (SimdVec3(0.0f, -hh, 0.0f) + du * rb);
	}
	case ShapeKind::Cylinder: {
		const float hh = std::max(0.0f, prim.data.cylinder.half_height), rad = std::max(0.0f, prim.data.cylinder.radius);
		const float r_eff = clampf(prim.data.cylinder.convex_radius, 0.0f, std::min(hh, rad));
		const float ch = hh - r_eff, cr = rad - r_eff, lxz = std::sqrt(dir.x() * dir.x() + dir.z() * dir.z());
		SimdVec3 v = (lxz > kEps) ? SimdVec3((dir.x() / lxz) * cr, dir.y() >= 0.0f ? ch : -ch, (dir.z() / lxz) * cr)
		                          : SimdVec3(0.0f, dir.y() >= 0.0f ? ch : -ch, 0.0f);
		return (r_eff > 0.0f) ? (v + dir.normalized_or(SimdVec3::unit_y()) * r_eff) : v;
	}
	case ShapeKind::TaperedCylinder: {
		const float hh = std::max(0.0f, prim.data.tapered_cylinder.half_height);
		const float rt = std::max(0.0f, prim.data.tapered_cylinder.top_radius), rb = std::max(0.0f, prim.data.tapered_cylinder.bottom_radius);
		const float r_eff = clampf(prim.data.tapered_cylinder.convex_radius, 0.0f, std::min(hh, std::min(rt, rb)));
		const float ch = hh - r_eff, lxz = std::sqrt(dir.x() * dir.x() + dir.z() * dir.z());
		const float ux = (lxz > kEps) ? (dir.x() / lxz) : 0.0f, uz = (lxz > kEps) ? (dir.z() / lxz) : 0.0f;
		const SimdVec3 p_top(ux * (rt - r_eff), ch, uz * (rt - r_eff)), p_bot(ux * (rb - r_eff), -ch, uz * (rb - r_eff));
		SimdVec3 v = (SimdVec3::dot(p_top, dir) >= SimdVec3::dot(p_bot, dir)) ? p_top : p_bot;
		return (r_eff > 0.0f) ? (v + dir.normalized_or(SimdVec3::unit_y()) * r_eff) : v;
	}
	case ShapeKind::Triangle: {
		const float d0 = SimdVec3::dot(prim.data.triangle.v0, dir), d1 = SimdVec3::dot(prim.data.triangle.v1, dir), d2 = SimdVec3::dot(prim.data.triangle.v2, dir);
		return (d0 >= d1 && d0 >= d2) ? prim.data.triangle.v0 : ((d1 >= d2) ? prim.data.triangle.v1 : prim.data.triangle.v2);
	}
	case ShapeKind::Plane: return -prim.data.plane.normal.normalized_or(SimdVec3::unit_y()) * prim.data.plane.constant;
	default: return SimdVec3::zero();
	}
}

SimdVec3 support_point_world(const ConvexPrimitive &prim, const SimdMat44 &tf, SimdVec3 world_dir) noexcept {
	return tf.transform_point(support_point(prim, tf.transposed_3x3().transform_dir(world_dir)));
}

MassProperties mass_properties(const ConvexPrimitive &prim, float density) noexcept {
	MassProperties mp;
	if (density <= 0.0f) return mp;
	constexpr double kPi = units::kPi;
	switch (prim.kind) {
	case ShapeKind::Sphere: {
		const double r = std::max(0.0, static_cast<double>(prim.data.sphere.radius));
		const double v = (4.0 / 3.0) * kPi * r * r * r, m = static_cast<double>(density) * v;
		mp.volume = static_cast<float>(v); mp.mass = static_cast<float>(m);
		mp.inertia = SimdMat44::scale(SimdVec3::splat(static_cast<float>(0.4 * m * r * r)));
		return mp;
	}
	case ShapeKind::Box: {
		const double hx = std::max(0.0, static_cast<double>(prim.data.box.half_extents.x()));
		const double hy = std::max(0.0, static_cast<double>(prim.data.box.half_extents.y()));
		const double hz = std::max(0.0, static_cast<double>(prim.data.box.half_extents.z()));
		const double v = 8.0 * hx * hy * hz, m = static_cast<double>(density) * v;
		const double a = 2.0 * hx, b = 2.0 * hy, c = 2.0 * hz;
		mp.volume = static_cast<float>(v); mp.mass = static_cast<float>(m);
		mp.inertia = SimdMat44::scale(SimdVec3(static_cast<float>((m / 12.0) * (b * b + c * c)),
		                                       static_cast<float>((m / 12.0) * (a * a + c * c)),
		                                       static_cast<float>((m / 12.0) * (a * a + b * b))));
		return mp;
	}
	case ShapeKind::Cylinder: {
		const double hh = std::max(0.0, static_cast<double>(prim.data.cylinder.half_height));
		const double r = std::max(0.0, static_cast<double>(prim.data.cylinder.radius)), h = 2.0 * hh;
		const double v = kPi * r * r * h, m = static_cast<double>(density) * v;
		const float i_ax = static_cast<float>(0.5 * m * r * r), i_tr = static_cast<float>((m / 12.0) * (3.0 * r * r + h * h));
		mp.volume = static_cast<float>(v); mp.mass = static_cast<float>(m);
		mp.inertia = SimdMat44::scale(SimdVec3(i_tr, i_ax, i_tr));
		return mp;
	}
	case ShapeKind::Capsule: {
		const double hh = std::max(0.0, static_cast<double>(prim.data.capsule.half_height));
		const double r = std::max(0.0, static_cast<double>(prim.data.capsule.radius)), h = 2.0 * hh;
		const double vc = kPi * r * r * h, vs = (4.0 / 3.0) * kPi * r * r * r;
		const double mc = static_cast<double>(density) * vc, ms = static_cast<double>(density) * vs;
		const float i_ax = static_cast<float>(0.5 * mc * r * r + 0.4 * ms * r * r);
		const float i_tr = static_cast<float>((mc / 12.0) * (3.0 * r * r + h * h) + ms * (0.4 * r * r + hh * hh + 0.75 * hh * r));
		mp.volume = static_cast<float>(vc + vs); mp.mass = static_cast<float>(mc + ms);
		mp.inertia = SimdMat44::scale(SimdVec3(i_tr, i_ax, i_tr));
		return mp;
	}
	case ShapeKind::TaperedCylinder: {
		const double hh = std::max(0.0, static_cast<double>(prim.data.tapered_cylinder.half_height));
		return finalize_rev_mass(frustum_integrals(-hh, hh, std::max(0.0, static_cast<double>(prim.data.tapered_cylinder.bottom_radius)),
		                                           std::max(0.0, static_cast<double>(prim.data.tapered_cylinder.top_radius))), density);
	}
	case ShapeKind::TaperedCapsule: {
		const double hh = std::max(0.0, static_cast<double>(prim.data.tapered_capsule.half_height));
		const double rt = std::max(0.0, static_cast<double>(prim.data.tapered_capsule.top_radius));
		const double rb = std::max(0.0, static_cast<double>(prim.data.tapered_capsule.bottom_radius));
		if (2.0 * hh <= std::abs(rb - rt) + 1.0e-12) {
			const bool top_big = rt >= rb;
			MassProperties sp = mass_properties(ConvexPrimitive::make_sphere(static_cast<float>(top_big ? rt : rb)), density);
			sp.center_of_mass = SimdVec3(0.0f, static_cast<float>(top_big ? hh : -hh), 0.0f);
			return sp;
		}
		const double sin_a = (rb - rt) / (2.0 * hh), cos_a = std::sqrt(std::max(0.0, 1.0 - sin_a * sin_a));
		const SolidIntegrals f = frustum_integrals(-hh + rb * sin_a, hh + rt * sin_a, rb * cos_a, rt * cos_a);
		const SolidIntegrals ct = spherical_cap_integrals(rt, rt * sin_a, hh, 1.0);
		const SolidIntegrals cb = spherical_cap_integrals(rb, -rb * sin_a, -hh, -1.0);
		return finalize_rev_mass({f.volume + ct.volume + cb.volume, f.m1_y + ct.m1_y + cb.m1_y,
		                          f.i_axial + ct.i_axial + cb.i_axial, f.i_trans_org + ct.i_trans_org + cb.i_trans_org}, density);
	}
	case ShapeKind::Triangle:
		mp.center_of_mass = (prim.data.triangle.v0 + prim.data.triangle.v1 + prim.data.triangle.v2) * (1.0f / 3.0f);
		return mp;
	default: return mp;
	}
}

ClosestPointResult closest_point(const ConvexPrimitive &prim, SimdVec3 p) noexcept {
	ClosestPointResult res;
	switch (prim.kind) {
	case ShapeKind::Sphere: {
		const float r = std::max(0.0f, prim.data.sphere.radius), dist = p.length();
		res.normal = (dist > kEps) ? (p / dist) : SimdVec3::unit_y();
		res.point = res.normal * r; res.signed_distance = dist - r;
		return res;
	}
	case ShapeKind::Box: {
		float r_eff = 0.0f;
		const SimdVec3 c = box_core_half(prim.data.box, r_eff), q = p.abs() - c;
		const float out_dist = SimdVec3::max(q, SimdVec3::zero()).length();
		if (out_dist > kEps) {
			const SimdVec3 core = SimdVec3::clamp(p, -c, c);
			res.normal = (p - core) / out_dist; res.point = core + res.normal * r_eff; res.signed_distance = out_dist - r_eff;
		} else {
			int ax = (q.y() > q.x()) ? 1 : 0; if (q.z() > q[static_cast<uint32_t>(ax)]) ax = 2;
			float na[3] = {0.0f, 0.0f, 0.0f}, pa[3] = {p.x(), p.y(), p.z()};
			const float s = sign_nz(pa[ax]); na[ax] = s; pa[ax] = s * c[static_cast<uint32_t>(ax)];
			res.normal = SimdVec3(na[0], na[1], na[2]);
			res.point = SimdVec3(pa[0], pa[1], pa[2]) + res.normal * r_eff;
			res.signed_distance = q[static_cast<uint32_t>(ax)] - r_eff;
		}
		return res;
	}
	case ShapeKind::Capsule: {
		const float hh = std::max(0.0f, prim.data.capsule.half_height), r = std::max(0.0f, prim.data.capsule.radius);
		const SimdVec3 axis_pt(0.0f, clampf(p.y(), -hh, hh), 0.0f), d = p - axis_pt;
		const float dist = d.length();
		res.normal = (dist > kEps) ? (d / dist) : SimdVec3::unit_x();
		res.point = axis_pt + res.normal * r; res.signed_distance = dist - r;
		return res;
	}
	case ShapeKind::TaperedCapsule: {
		const float hh = std::max(0.0f, prim.data.tapered_capsule.half_height);
		const float rt = std::max(0.0f, prim.data.tapered_capsule.top_radius), rb = std::max(0.0f, prim.data.tapered_capsule.bottom_radius);
		if (2.0f * hh <= std::abs(rb - rt) + kEps) {
			const bool tb = rt >= rb; const SimdVec3 c(0.0f, tb ? hh : -hh, 0.0f), d = p - c;
			const float len = d.length(), r = tb ? rt : rb;
			res.normal = (len > kEps) ? (d / len) : SimdVec3::unit_y();
			res.point = c + res.normal * r; res.signed_distance = len - r;
			return res;
		}
		const float sin_a = (rb - rt) / (2.0f * hh), cos_a = std::sqrt(std::max(0.0f, 1.0f - sin_a * sin_a));
		const float rho = std::sqrt(p.x() * p.x() + p.z() * p.z());
		const SimdVec3 ur = (rho > kEps) ? SimdVec3(p.x() / rho, 0.0f, p.z() / rho) : SimdVec3::unit_x();
		const float s_top = (p.y() - hh) * cos_a - rho * sin_a, s_bot = (p.y() + hh) * cos_a - rho * sin_a;
		if (s_top >= 0.0f || s_bot <= 0.0f) {
			const bool top = s_top >= 0.0f; const SimdVec3 c(0.0f, top ? hh : -hh, 0.0f), d = p - c;
			const float len = d.length(), r = top ? rt : rb;
			res.normal = (len > kEps) ? (d / len) : (top ? SimdVec3::unit_y() : -SimdVec3::unit_y());
			res.point = c + res.normal * r; res.signed_distance = len - r;
		} else {
			const float sd = (rho - rb * cos_a) * cos_a + (p.y() - (-hh + rb * sin_a)) * sin_a;
			res.normal = ur * cos_a + SimdVec3::unit_y() * sin_a;
			res.point = p - res.normal * sd; res.signed_distance = sd;
		}
		return res;
	}
	case ShapeKind::Cylinder: {
		const float hh = std::max(0.0f, prim.data.cylinder.half_height), rad = std::max(0.0f, prim.data.cylinder.radius);
		const float r_eff = clampf(prim.data.cylinder.convex_radius, 0.0f, std::min(hh, rad));
		const float rho = std::sqrt(p.x() * p.x() + p.z() * p.z());
		const SimdVec3 ur = (rho > kEps) ? SimdVec3(p.x() / rho, 0.0f, p.z() / rho) : SimdVec3::unit_x();
		return closest_point_tapered_cylinder_2d(rho, p.y(), hh, rad, rad, r_eff, ur);
	}
	case ShapeKind::TaperedCylinder: {
		const float hh = std::max(0.0f, prim.data.tapered_cylinder.half_height);
		const float rt = std::max(0.0f, prim.data.tapered_cylinder.top_radius), rb = std::max(0.0f, prim.data.tapered_cylinder.bottom_radius);
		const float r_eff = clampf(prim.data.tapered_cylinder.convex_radius, 0.0f, std::min(hh, std::min(rt, rb)));
		const float rho = std::sqrt(p.x() * p.x() + p.z() * p.z());
		const SimdVec3 ur = (rho > kEps) ? SimdVec3(p.x() / rho, 0.0f, p.z() / rho) : SimdVec3::unit_x();
		return closest_point_tapered_cylinder_2d(rho, p.y(), hh, rt, rb, r_eff, ur);
	}
	case ShapeKind::Triangle: {
		const SimdVec3 cp = closest_point_on_triangle(p, prim.data.triangle.v0, prim.data.triangle.v1, prim.data.triangle.v2);
		const SimdVec3 diff = p - cp; const float dist = diff.length();
		const SimdVec3 fn = SimdVec3::cross(prim.data.triangle.v1 - prim.data.triangle.v0, prim.data.triangle.v2 - prim.data.triangle.v0).normalized_or(SimdVec3::unit_y());
		res.point = cp; res.signed_distance = dist; res.normal = (dist > kEps) ? (diff / dist) : fn;
		return res;
	}
	case ShapeKind::Plane: {
		const SimdVec3 n = prim.data.plane.normal.normalized_or(SimdVec3::unit_y());
		const float sd = SimdVec3::dot(n, p) + prim.data.plane.constant;
		res.normal = n; res.signed_distance = sd; res.point = p - n * sd;
		return res;
	}
	default: return res;
	}
}

RayHit ray_cast(const ConvexPrimitive &prim, const Ray3f &ray) noexcept {
	switch (prim.kind) {
	case ShapeKind::Sphere: return ray_cast_sphere(SimdVec3::zero(), std::max(0.0f, prim.data.sphere.radius), ray);
	case ShapeKind::Box: return ray_cast_box(prim.data.box, ray);
	case ShapeKind::Capsule: {
		const float hh = std::max(0.0f, prim.data.capsule.half_height), r = std::max(0.0f, prim.data.capsule.radius);
		if (closest_point(prim, ray.origin).signed_distance <= 0.0f) {
			return RayHit{true, 0.0f, -ray.direction.normalized_or(SimdVec3::unit_y()), SubShapeId::empty(), kDefaultMaterialId};
		}
		RayHit best = ray_cast_sphere(SimdVec3(0.0f, hh, 0.0f), r, ray);
		const RayHit hb = ray_cast_sphere(SimdVec3(0.0f, -hh, 0.0f), r, ray);
		if (hb.hit && (!best.hit || hb.t < best.t)) best = hb;
		const float ox = ray.origin.x(), oz = ray.origin.z(), dx = ray.direction.x(), dz = ray.direction.z();
		const float a = dx * dx + dz * dz;
		if (a > 1.0e-10f) {
			const float b = ox * dx + oz * dz, disc = b * b - a * (ox * ox + oz * oz - r * r);
			if (disc >= 0.0f) {
				const float t = (-b - std::sqrt(disc)) / a, py = ray.origin.y() + ray.direction.y() * t;
				if (t >= 0.0f && t <= ray.max_t && py >= -hh && py <= hh && (!best.hit || t < best.t)) {
					best.hit = true; best.t = t; best.normal = SimdVec3(ox + dx * t, 0.0f, oz + dz * t).normalized_or(SimdVec3::unit_x());
				}
			}
		}
		return best;
	}
	case ShapeKind::TaperedCapsule: {
		const float hh = std::max(0.0f, prim.data.tapered_capsule.half_height);
		const float rt = std::max(0.0f, prim.data.tapered_capsule.top_radius), rb = std::max(0.0f, prim.data.tapered_capsule.bottom_radius);
		if (closest_point(prim, ray.origin).signed_distance <= 0.0f) {
			return RayHit{true, 0.0f, -ray.direction.normalized_or(SimdVec3::unit_y()), SubShapeId::empty(), kDefaultMaterialId};
		}
		RayHit best = ray_cast_sphere(SimdVec3(0.0f, hh, 0.0f), rt, ray);
		const RayHit hb = ray_cast_sphere(SimdVec3(0.0f, -hh, 0.0f), rb, ray);
		if (hb.hit && (!best.hit || hb.t < best.t)) best = hb;
		if (2.0f * hh > std::abs(rb - rt) + kEps) {
			const float sin_a = (rb - rt) / (2.0f * hh), cos_a = std::sqrt(std::max(0.0f, 1.0f - sin_a * sin_a));
			const float yb = -hh + rb * sin_a, yt = hh + rt * sin_a;
			Ray3f sh = ray; sh.origin = ray.origin - SimdVec3(0.0f, 0.5f * (yb + yt), 0.0f);
			const RayHit hc = ray_cast_cone_frustum(0.5f * (yt - yb), rt * cos_a, rb * cos_a, sh);
			if (hc.hit && (!best.hit || hc.t < best.t)) best = hc;
		}
		return best;
	}
	case ShapeKind::Cylinder: return ray_cast_cone_frustum(prim.data.cylinder.half_height, prim.data.cylinder.radius, prim.data.cylinder.radius, ray);
	case ShapeKind::TaperedCylinder: return ray_cast_cone_frustum(prim.data.tapered_cylinder.half_height, prim.data.tapered_cylinder.top_radius, prim.data.tapered_cylinder.bottom_radius, ray);
	case ShapeKind::Triangle: return ray_cast_triangle(prim.data.triangle, ray);
	case ShapeKind::Plane: return ray_cast_plane(prim.data.plane, ray);
	default: return RayHit{};
	}
}

ContactPatch collide_sphere_sphere(const SphereDesc &a, const SimdMat44 &tf_a, const SphereDesc &b, const SimdMat44 &tf_b) noexcept {
	ContactPatch patch;
	const SimdVec3 ca = tf_a.translation(), cb = tf_b.translation(), d = cb - ca;
	const float dist_sq = d.length_sq(), r_sum = a.radius + b.radius;
	if (dist_sq > (r_sum + kContactSlop) * (r_sum + kContactSlop)) return patch;
	const float dist = std::sqrt(dist_sq);
	const SimdVec3 n = (dist > kEps) ? (d / dist) : SimdVec3::unit_y();
	patch.normal = n; patch.penetration = std::max(0.0f, r_sum - dist); patch.count = 1u;
	patch.points_a[0] = ca + n * a.radius; patch.points_b[0] = cb - n * b.radius;
	return patch;
}

ContactPatch collide_sphere_box(const SphereDesc &a, const SimdMat44 &tf_a, const BoxDesc &b, const SimdMat44 &tf_b) noexcept {
	ContactPatch patch;
	const ClosestPointResult cp = closest_point(ConvexPrimitive::make_box(b.half_extents, b.convex_radius),
	                                            tf_b.inversed_rigid().transform_point(tf_a.translation()));
	if (cp.signed_distance > a.radius + kContactSlop) return patch;
	const SimdVec3 n_world = -tf_b.transform_dir(cp.normal).normalized_or(SimdVec3::unit_y());
	patch.normal = n_world; patch.penetration = std::max(0.0f, a.radius - cp.signed_distance); patch.count = 1u;
	patch.points_a[0] = tf_a.translation() + n_world * a.radius;
	patch.points_b[0] = tf_b.transform_point(cp.point);
	return patch;
}

ContactPatch collide_sphere_capsule(const SphereDesc &a, const SimdMat44 &tf_a, const CapsuleDesc &b, const SimdMat44 &tf_b) noexcept {
	ContactPatch patch;
	const SimdVec3 ca = tf_a.translation(), b_dir(tf_b.c[1]), cb = tf_b.translation();
	const SimdVec3 b0 = cb - b_dir * b.half_height, seg = b_dir * (2.0f * b.half_height);
	const float seg_sq = seg.length_sq();
	const SimdVec3 axis_b = b0 + seg * ((seg_sq > kEpsSq) ? clampf(SimdVec3::dot(ca - b0, seg) / seg_sq, 0.0f, 1.0f) : 0.5f);
	const SimdVec3 d = axis_b - ca; const float dist_sq = d.length_sq(), r_sum = a.radius + b.radius;
	if (dist_sq > (r_sum + kContactSlop) * (r_sum + kContactSlop)) return patch;
	const float dist = std::sqrt(dist_sq);
	const SimdVec3 n = (dist > kEps) ? (d / dist) : SimdVec3::unit_y();
	patch.normal = n; patch.penetration = std::max(0.0f, r_sum - dist); patch.count = 1u;
	patch.points_a[0] = ca + n * a.radius; patch.points_b[0] = axis_b - n * b.radius;
	return patch;
}

ContactPatch collide_capsule_capsule(const CapsuleDesc &a, const SimdMat44 &tf_a, const CapsuleDesc &b, const SimdMat44 &tf_b) noexcept {
	ContactPatch patch;
	const SimdVec3 aa(tf_a.c[1]), ba(tf_b.c[1]), ca = tf_a.translation(), cb = tf_b.translation();
	float s = 0.0f, t = 0.0f; SimdVec3 pa, pb;
	closest_points_segment_segment(ca - aa * a.half_height, ca + aa * a.half_height, cb - ba * b.half_height, cb + ba * b.half_height, s, t, pa, pb);
	const SimdVec3 d = pb - pa; const float dist_sq = d.length_sq(), r_sum = a.radius + b.radius;
	if (dist_sq > (r_sum + kContactSlop) * (r_sum + kContactSlop)) return patch;
	const float dist = std::sqrt(dist_sq);
	const SimdVec3 n = (dist > kEps) ? (d / dist) : aa.perpendicular();
	patch.normal = n; patch.penetration = std::max(0.0f, r_sum - dist); patch.count = 1u;
	patch.points_a[0] = pa + n * a.radius; patch.points_b[0] = pb - n * b.radius;
	return patch;
}

ContactPatch collide_box_box_sat(const BoxDesc &a, const SimdMat44 &tf_a, const BoxDesc &b, const SimdMat44 &tf_b, float contact_slop) noexcept {
	ContactPatch patch;
	const float slop = std::max(kContactSlop, contact_slop);
	const SimdVec3 ua[3] = {SimdVec3(tf_a.c[0]).normalized_or(SimdVec3::unit_x()), SimdVec3(tf_a.c[1]).normalized_or(SimdVec3::unit_y()), SimdVec3(tf_a.c[2]).normalized_or(SimdVec3::unit_z())};
	const SimdVec3 ub[3] = {SimdVec3(tf_b.c[0]).normalized_or(SimdVec3::unit_x()), SimdVec3(tf_b.c[1]).normalized_or(SimdVec3::unit_y()), SimdVec3(tf_b.c[2]).normalized_or(SimdVec3::unit_z())};
	const float ha[3] = {a.half_extents.x(), a.half_extents.y(), a.half_extents.z()};
	const float hb[3] = {b.half_extents.x(), b.half_extents.y(), b.half_extents.z()};
	const SimdVec3 ca = tf_a.translation(), cb = tf_b.translation(), d = cb - ca;
	float abs_r[3][3];
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 3; ++j) abs_r[i][j] = std::abs(SimdVec3::dot(ua[i], ub[j]));

	float best_face_pen = 1.0e30f; int best_face_axis = -1; SimdVec3 best_face_n = SimdVec3::unit_y();
	for (int i = 0; i < 3; ++i) {
		const float rb = hb[0] * abs_r[i][0] + hb[1] * abs_r[i][1] + hb[2] * abs_r[i][2];
		const float dist = SimdVec3::dot(d, ua[i]), pen = ha[i] + rb - std::abs(dist);
		if (pen < -slop) return patch;
		if (pen < best_face_pen) { best_face_pen = pen; best_face_axis = i; best_face_n = (dist >= 0.0f) ? ua[i] : -ua[i]; }
	}
	for (int j = 0; j < 3; ++j) {
		const float ra = ha[0] * abs_r[0][j] + ha[1] * abs_r[1][j] + ha[2] * abs_r[2][j];
		const float dist = SimdVec3::dot(d, ub[j]), pen = ra + hb[j] - std::abs(dist);
		if (pen < -slop) return patch;
		if (pen < best_face_pen) { best_face_pen = pen; best_face_axis = 3 + j; best_face_n = (dist >= 0.0f) ? ub[j] : -ub[j]; }
	}

	float best_edge_pen = 1.0e30f; int best_ei = -1, best_ej = -1; SimdVec3 best_edge_n = SimdVec3::unit_y();
	for (int i = 0; i < 3; ++i) {
		for (int j = 0; j < 3; ++j) {
			const SimdVec3 cx = SimdVec3::cross(ua[i], ub[j]);
			const float l2 = cx.length_sq();
			if (l2 < 1.0e-6f) continue;
			const SimdVec3 n = cx / std::sqrt(l2);
			const float ra = ha[0] * std::abs(SimdVec3::dot(ua[0], n)) + ha[1] * std::abs(SimdVec3::dot(ua[1], n)) + ha[2] * std::abs(SimdVec3::dot(ua[2], n));
			const float rb = hb[0] * std::abs(SimdVec3::dot(ub[0], n)) + hb[1] * std::abs(SimdVec3::dot(ub[1], n)) + hb[2] * std::abs(SimdVec3::dot(ub[2], n));
			const float dist = SimdVec3::dot(d, n), pen = ra + rb - std::abs(dist);
			if (pen < -slop) return patch;
			if (pen < best_edge_pen) { best_edge_pen = pen; best_ei = i; best_ej = j; best_edge_n = (dist >= 0.0f) ? n : -n; }
		}
	}

	if (best_ei >= 0 && best_edge_pen < best_face_pen * 0.995f - 1.0e-4f) {
		SimdVec3 mid_a = ca, mid_b = cb;
		for (int k = 0; k < 3; ++k) {
			if (k != best_ei) mid_a += ua[k] * ((SimdVec3::dot(ua[k], best_edge_n) >= 0.0f) ? ha[k] : -ha[k]);
			if (k != best_ej) mid_b += ub[k] * ((SimdVec3::dot(ub[k], -best_edge_n) >= 0.0f) ? hb[k] : -hb[k]);
		}
		float s = 0.0f, t = 0.0f; SimdVec3 pa, pb;
		closest_points_segment_segment(mid_a - ua[best_ei] * ha[best_ei], mid_a + ua[best_ei] * ha[best_ei],
		                               mid_b - ub[best_ej] * hb[best_ej], mid_b + ub[best_ej] * hb[best_ej], s, t, pa, pb);
		patch.normal = best_edge_n; patch.penetration = std::max(0.0f, best_edge_pen); patch.count = 1u;
		patch.points_a[0] = pa; patch.points_b[0] = pb;
		return patch;
	}

	const bool ref_is_a = best_face_axis < 3;
	const int ref_idx = ref_is_a ? best_face_axis : (best_face_axis - 3);
	const SimdVec3 *ref_ax = ref_is_a ? ua : ub, *inc_ax = ref_is_a ? ub : ua;
	const float *ref_h = ref_is_a ? ha : hb, *inc_h = ref_is_a ? hb : ha;
	const SimdVec3 ref_c = ref_is_a ? ca : cb, inc_c = ref_is_a ? cb : ca;
	const SimdVec3 ref_n = ref_is_a ? best_face_n : -best_face_n;
	SimdVec3 ref_poly[4], inc_poly[4], clipped[16], cand_a[16], cand_b[16];
	float cand_d[16]; uint32_t cand_n = 0u;
	build_box_face_verts(ref_c, ref_ax, ref_h, ref_idx, (SimdVec3::dot(ref_ax[ref_idx], ref_n) >= 0.0f) ? 1.0f : -1.0f, ref_poly);
	int inc_idx = 0; float min_dp = 1.0e30f, inc_sign = 1.0f;
	for (int k = 0; k < 3; ++k) {
		const float dp = SimdVec3::dot(inc_ax[k], ref_n);
		if (dp < min_dp) { min_dp = dp; inc_idx = k; inc_sign = 1.0f; }
		if (-dp < min_dp) { min_dp = -dp; inc_idx = k; inc_sign = -1.0f; }
	}
	build_box_face_verts(inc_c, inc_ax, inc_h, inc_idx, inc_sign, inc_poly);
	const uint32_t clip_n = clip_polygon_against_face(inc_poly, 4u, ref_poly, 4u, ref_n, clipped, 16u);
	const SimdVec3 ref_pt = ref_c + ref_n * ref_h[ref_idx];
	for (uint32_t i = 0; i < clip_n && cand_n < 16u; ++i) {
		const float depth = SimdVec3::dot(ref_pt - clipped[i], ref_n);
		if (depth >= -slop) {
			const SimdVec3 on_ref = clipped[i] + ref_n * depth;
			cand_a[cand_n] = ref_is_a ? on_ref : clipped[i];
			cand_b[cand_n] = ref_is_a ? clipped[i] : on_ref;
			cand_d[cand_n++] = std::max(0.0f, depth);
		}
	}
	reduce_manifold_to_4(cand_a, cand_b, cand_d, cand_n, best_face_n, patch);
	return patch;
}

ContactPatch collide_convex_plane(
	const ConvexPrimitive &convex, const SimdMat44 &tf_convex,
	const PlaneDesc &plane, const SimdMat44 &tf_plane, float contact_slop) noexcept {
	ContactPatch patch;
	const float slop = std::max(kContactSlop, contact_slop);
	const SimdVec3 n_local = plane.normal.normalized_or(SimdVec3::unit_y());
	const SimdVec3 n_world = tf_plane.transform_dir(n_local).normalized_or(SimdVec3::unit_y());
	const SimdVec3 p0_world = tf_plane.transform_point(-n_local * plane.constant);
	const SimdVec3 patch_n = -n_world;
	SimdVec3 cand_a[16], cand_b[16]; float cand_d[16]; uint32_t cand_n = 0u;
	auto add_pt = [&](SimdVec3 pa) noexcept {
		if (cand_n >= 16u) return;
		const float sd = SimdVec3::dot(n_world, pa - p0_world);
		if (sd <= slop) {
			cand_a[cand_n] = pa; cand_b[cand_n] = pa - n_world * sd; cand_d[cand_n++] = std::max(0.0f, -sd);
		}
	};
	auto add_cap = [&](SimdVec3 cc, float rad) noexcept {
		const SimdVec3 ay = SimdVec3(tf_convex.c[1]).normalized_or(SimdVec3::unit_y());
		const SimdVec3 ax = SimdVec3(tf_convex.c[0]).normalized_or(SimdVec3::unit_x());
		const SimdVec3 az = SimdVec3(tf_convex.c[2]).normalized_or(SimdVec3::unit_z());
		const SimdVec3 rd = patch_n - ay * SimdVec3::dot(ay, patch_n);
		if (rd.length_sq() < 1.0e-4f) {
			add_pt(cc + ax * rad); add_pt(cc - ax * rad); add_pt(cc + az * rad); add_pt(cc - az * rad);
		} else { add_pt(cc + rd.normalized() * rad); }
	};
	switch (convex.kind) {
	case ShapeKind::Sphere: add_pt(tf_convex.translation() + patch_n * convex.data.sphere.radius); break;
	case ShapeKind::Box: {
		const SimdVec3 h = convex.data.box.half_extents;
		for (int i = 0; i < 8; ++i) {
			add_pt(tf_convex.transform_point(SimdVec3((i & 1) ? h.x() : -h.x(), (i & 2) ? h.y() : -h.y(), (i & 4) ? h.z() : -h.z())));
		}
		break;
	}
	case ShapeKind::Capsule:
		add_pt(tf_convex.transform_point(SimdVec3(0.0f, convex.data.capsule.half_height, 0.0f)) + patch_n * convex.data.capsule.radius);
		add_pt(tf_convex.transform_point(SimdVec3(0.0f, -convex.data.capsule.half_height, 0.0f)) + patch_n * convex.data.capsule.radius);
		break;
	case ShapeKind::TaperedCapsule:
		add_pt(tf_convex.transform_point(SimdVec3(0.0f, convex.data.tapered_capsule.half_height, 0.0f)) + patch_n * convex.data.tapered_capsule.top_radius);
		add_pt(tf_convex.transform_point(SimdVec3(0.0f, -convex.data.tapered_capsule.half_height, 0.0f)) + patch_n * convex.data.tapered_capsule.bottom_radius);
		break;
	case ShapeKind::Cylinder:
		add_cap(tf_convex.transform_point(SimdVec3(0.0f, convex.data.cylinder.half_height, 0.0f)), convex.data.cylinder.radius);
		add_cap(tf_convex.transform_point(SimdVec3(0.0f, -convex.data.cylinder.half_height, 0.0f)), convex.data.cylinder.radius);
		break;
	case ShapeKind::TaperedCylinder:
		add_cap(tf_convex.transform_point(SimdVec3(0.0f, convex.data.tapered_cylinder.half_height, 0.0f)), convex.data.tapered_cylinder.top_radius);
		add_cap(tf_convex.transform_point(SimdVec3(0.0f, -convex.data.tapered_cylinder.half_height, 0.0f)), convex.data.tapered_cylinder.bottom_radius);
		break;
	case ShapeKind::Triangle:
		add_pt(tf_convex.transform_point(convex.data.triangle.v0));
		add_pt(tf_convex.transform_point(convex.data.triangle.v1));
		add_pt(tf_convex.transform_point(convex.data.triangle.v2));
		break;
	default: return patch;
	}
	reduce_manifold_to_4(cand_a, cand_b, cand_d, cand_n, patch_n, patch);
	return patch;
}

} // namespace boil::geom

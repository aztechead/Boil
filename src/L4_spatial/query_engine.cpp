// Boil Physics Engine — Layer 4 Lock-Free f64 Interstellar Space Query Engine
// SPDX-License-Identifier: MIT

#include "L4_spatial/query_engine.hpp"
#include "L4_spatial/swept_ccd.hpp"

#include "L2_geometry/gjk_epa.hpp"

#include <algorithm>
#include <cmath>

namespace boil::spatial {
namespace {

constexpr uint32_t kMaxShapeDepth = 16u;
constexpr double kDirEps = 1.0e-30;

using geom::ClosestPointResult;
using geom::ConvexHull;
using geom::ConvexPrimitive;
using geom::LocalBounds;
using geom::Ray3f;
using geom::RayHit;
using geom::ShapeKind;
using geom::ShapeRecord;
using geom::ShapeStore;
using geom::SupportFn;
using math::DQuat;
using math::SimdDVec3;
using math::SimdVec3;
using matter::BodyStore;
using matter::MotionType;
using matter::SpacePos;

template <typename Fn>
void for_each_candidate(const BodyStore &bodies, std::span<const uint32_t> candidates, Fn &&fn) noexcept {
	if (candidates.data() == nullptr) {
		const uint32_t count = static_cast<uint32_t>(bodies.size());
		for (uint32_t slot = 0u; slot < count; ++slot) fn(slot);
	} else {
		for (const uint32_t slot : candidates) fn(slot);
	}
}

[[nodiscard]] bool has_valid_scale(SimdDVec3 s) noexcept {
	return std::abs(s.x()) > 1.0e-12 && std::abs(s.y()) > 1.0e-12 && std::abs(s.z()) > 1.0e-12;
}

[[nodiscard]] bool is_uniform_scale(SimdDVec3 s) noexcept {
	return std::abs(std::abs(s.x()) - std::abs(s.y())) <= 1.0e-6 && std::abs(std::abs(s.x()) - std::abs(s.z())) <= 1.0e-6;
}

[[nodiscard]] bool is_unbounded_solid_sdf(const ShapeStore &shapes, const ShapeRecord &rec) noexcept {
	if (rec.kind != ShapeKind::SdfVolume) return false;
	const geom::SdfVolume *sdf = shapes.sdf(rec.payload_index);
	return sdf != nullptr && sdf->background_value() < 0.0f;
}

[[nodiscard]] bool ray_slab_d(
	SimdDVec3 orig, SimdDVec3 dir, SimdDVec3 bmin, SimdDVec3 bmax,
	double max_t, double &out_enter, double &out_exit) noexcept {
	double t0 = 0.0, t1 = max_t;
	const double o[3] = {orig.x(), orig.y(), orig.z()};
	const double d[3] = {dir.x(), dir.y(), dir.z()};
	const double lo[3] = {bmin.x(), bmin.y(), bmin.z()};
	const double hi[3] = {bmax.x(), bmax.y(), bmax.z()};
	for (int i = 0; i < 3; ++i) {
		if (std::abs(d[i]) <= kDirEps) {
			if (o[i] < lo[i] || o[i] > hi[i]) return false;
			continue;
		}
		const double inv_d = 1.0 / d[i];
		double ta = (lo[i] - o[i]) * inv_d, tb = (hi[i] - o[i]) * inv_d;
		if (ta > tb) std::swap(ta, tb);
		t0 = std::max(t0, ta);
		t1 = std::min(t1, tb);
		if (t0 > t1) return false;
	}
	out_enter = t0;
	out_exit = t1;
	return true;
}

[[nodiscard]] double dist_sq_point_bounds_d(SimdDVec3 p, const LocalBounds &b) noexcept {
	if (!b.is_valid()) return 1.0e60;
	const SimdDVec3 d = SimdDVec3::max(
		SimdDVec3::max(SimdDVec3::from_vec3f(b.min) - p, SimdDVec3::zero()),
		p - SimdDVec3::from_vec3f(b.max));
	return d.length_sq();
}

struct LocalQueryHit {
	bool hit = false;
	double t = 1.0e30;
	SubShapeId sub_shape = SubShapeId::empty();
	MaterialId material_id = kDefaultMaterialId;
	SimdDVec3 point = SimdDVec3::zero();
	SimdDVec3 normal = SimdDVec3::zero();
};

[[nodiscard]] LocalQueryHit ray_cast_sphere_d(double radius, SimdDVec3 orig, SimdDVec3 dir, double max_t) noexcept {
	LocalQueryHit out;
	const double a = dir.length_sq();
	if (a <= kDirEps) return out;
	const double r = std::max(0.0, radius);
	const double orig_sq = orig.length_sq();
	if (orig_sq <= r * r) {
		return LocalQueryHit{true, 0.0, SubShapeId::empty(), kDefaultMaterialId, orig,
			(orig_sq > 1.0e-24) ? orig.normalized() : (-dir).normalized_or(SimdDVec3::unit_y())};
	}
	// Cancellation-free closest-approach formulation: exact even for 10^15 m+ interstellar rays.
	const double b = SimdDVec3::dot(orig, dir);
	if (b >= 0.0) return out;
	const double t_closest = -b / a;
	const SimdDVec3 closest = orig + dir * t_closest;
	const double perp_sq = closest.length_sq();
	if (perp_sq > r * r) return out;
	const double half_chord = std::sqrt(std::max(0.0, r * r - perp_sq) / a);
	const double t = t_closest - half_chord;
	if (t >= 0.0 && t <= max_t) {
		const SimdDVec3 pt = closest - dir * half_chord;
		return LocalQueryHit{true, t, SubShapeId::empty(), kDefaultMaterialId, pt, pt.normalized_or(SimdDVec3::unit_y())};
	}
	return out;
}

[[nodiscard]] LocalQueryHit ray_cast_box_d(SimdDVec3 he, SimdDVec3 orig, SimdDVec3 dir, double max_t) noexcept {
	LocalQueryHit out;
	const double o[3] = {orig.x(), orig.y(), orig.z()}, d[3] = {dir.x(), dir.y(), dir.z()};
	const double h[3] = {std::max(0.0, he.x()), std::max(0.0, he.y()), std::max(0.0, he.z())};
	double t_min = 0.0, t_max = max_t, hit_sign = 1.0;
	int hit_axis = -1;
	for (int i = 0; i < 3; ++i) {
		if (std::abs(d[i]) <= kDirEps) { if (o[i] < -h[i] || o[i] > h[i]) return out; continue; }
		const double inv_d = 1.0 / d[i];
		double t1 = (-h[i] - o[i]) * inv_d, t2 = (h[i] - o[i]) * inv_d, s1 = -1.0;
		if (t1 > t2) { std::swap(t1, t2); s1 = 1.0; }
		if (t1 > t_min) { t_min = t1; hit_axis = i; hit_sign = s1; }
		t_max = std::min(t_max, t2);
		if (t_min > t_max) return out;
	}
	const SimdDVec3 n = (hit_axis == 0) ? SimdDVec3(hit_sign, 0.0, 0.0)
		: (hit_axis == 1) ? SimdDVec3(0.0, hit_sign, 0.0)
		: (hit_axis == 2) ? SimdDVec3(0.0, 0.0, hit_sign)
		: (-dir).normalized_or(SimdDVec3::unit_y());
	return LocalQueryHit{true, t_min, SubShapeId::empty(), kDefaultMaterialId, orig + dir * t_min, n};
}

[[nodiscard]] LocalQueryHit ray_cast_plane_d(const geom::PlaneDesc &pl, SimdDVec3 orig, SimdDVec3 dir, double max_t) noexcept {
	const SimdDVec3 n = SimdDVec3::from_vec3f(pl.normal).normalized_or(SimdDVec3::unit_y());
	const double sd = SimdDVec3::dot(n, orig) + static_cast<double>(pl.constant);
	if (sd <= 0.0) return LocalQueryHit{true, 0.0, SubShapeId::empty(), kDefaultMaterialId, orig, n};
	const double denom = SimdDVec3::dot(n, dir);
	if (denom < -1.0e-12) {
		const double t = -sd / denom;
		if (t >= 0.0 && t <= max_t) return LocalQueryHit{true, t, SubShapeId::empty(), kDefaultMaterialId, orig + dir * t, n};
	}
	return LocalQueryHit{};
}

template <typename LeafRayFn>
[[nodiscard]] LocalQueryHit run_shifted_leaf_ray(
	const LocalBounds &lb, bool use_bounds_shift, SimdDVec3 orig, SimdDVec3 dir, double max_t, LeafRayFn &&fn) noexcept {
	LocalQueryHit out;
	const double dir_len = dir.length();
	if (dir_len <= kDirEps || max_t < 0.0) return out;
	const SimdDVec3 unit_dir = dir / dir_len;
	const double max_dist = max_t * dir_len;
	double d_shift = 0.0;
	if (use_bounds_shift) {
		if (!lb.is_valid()) return out;
		const SimdDVec3 bmin = SimdDVec3::from_vec3f(lb.min), bmax = SimdDVec3::from_vec3f(lb.max);
		const double pad = std::max(1.0e-3, 1.0e-4 * (bmax - bmin).length());
		double d_enter = 0.0, d_exit = 0.0;
		if (!ray_slab_d(orig, unit_dir, bmin - SimdDVec3::splat(pad), bmax + SimdDVec3::splat(pad), max_dist, d_enter, d_exit)) return out;
		d_shift = (d_enter > 0.0) ? std::max(0.0, d_enter - pad) : 0.0;
	}
	const Ray3f local_ray{(orig + unit_dir * d_shift).to_vec3f(), unit_dir.to_vec3f(), static_cast<float>(std::min(max_dist - d_shift, 1.0e28))};
	const RayHit h = fn(local_ray);
	if (!h.hit) return out;
	const double t_total = (d_shift + static_cast<double>(h.t)) / dir_len;
	if (t_total < 0.0 || t_total > max_t) return out;
	return LocalQueryHit{true, t_total, h.sub_shape, h.material_id, orig + dir * t_total, SimdDVec3::from_vec3f(h.normal).normalized_or(SimdDVec3::unit_y())};
}

[[nodiscard]] LocalQueryHit ray_cast_shape_d(
	ShapeHandle h, const ShapeStore &shapes, SimdDVec3 orig, SimdDVec3 dir, double max_t, uint32_t depth = 0u) noexcept {
	LocalQueryHit out;
	if (depth >= kMaxShapeDepth || max_t < 0.0) return out;
	const ShapeRecord *rec = shapes.find(h);
	if (rec == nullptr || rec->kind == ShapeKind::Empty) return out;

	switch (rec->kind) {
	case ShapeKind::Sphere: return ray_cast_sphere_d(static_cast<double>(rec->primitive.data.sphere.radius), orig, dir, max_t);
	case ShapeKind::Box: return ray_cast_box_d(SimdDVec3::from_vec3f(rec->primitive.data.box.half_extents), orig, dir, max_t);
	case ShapeKind::Plane: return ray_cast_plane_d(rec->primitive.data.plane, orig, dir, max_t);
	case ShapeKind::Capsule: case ShapeKind::TaperedCapsule: case ShapeKind::Cylinder: case ShapeKind::TaperedCylinder: case ShapeKind::Triangle:
		return run_shifted_leaf_ray(rec->local_bounds, true, orig, dir, max_t, [&](const Ray3f &r) noexcept { return geom::ray_cast(rec->primitive, r); });
	case ShapeKind::ConvexHull: {
		const ConvexHull *hull = shapes.hull(rec->payload_index);
		return (hull != nullptr && hull->valid()) ? run_shifted_leaf_ray(rec->local_bounds, true, orig, dir, max_t, [&](const Ray3f &r) noexcept { return hull->ray_cast(r); }) : out;
	}
	case ShapeKind::TriangleMesh: {
		const geom::TriangleMesh *mesh = shapes.mesh(rec->payload_index);
		return (mesh != nullptr && mesh->valid()) ? run_shifted_leaf_ray(rec->local_bounds, true, orig, dir, max_t, [&](const Ray3f &r) noexcept { return mesh->ray_cast(r); }) : out;
	}
	case ShapeKind::HeightField: {
		const geom::HeightFieldGrid *hf = shapes.heightfield(rec->payload_index);
		return (hf != nullptr && hf->is_initialized()) ? run_shifted_leaf_ray(rec->local_bounds, true, orig, dir, max_t, [&](const Ray3f &r) noexcept { return hf->ray_cast(r); }) : out;
	}
	case ShapeKind::SdfVolume: {
		const geom::SdfVolume *sdf = shapes.sdf(rec->payload_index);
		if (sdf == nullptr || !sdf->is_initialized()) return out;
		return run_shifted_leaf_ray(sdf->active_bounds(), !is_unbounded_solid_sdf(shapes, *rec), orig, dir, max_t, [&](const Ray3f &r) noexcept { return sdf->ray_cast(r); });
	}
	case ShapeKind::Scaled: {
		const SimdDVec3 s = SimdDVec3::from_vec3f(rec->decorator.scale);
		if (!has_valid_scale(s)) return out;
		LocalQueryHit c = ray_cast_shape_d(rec->decorator.child, shapes, orig / s, dir / s, max_t, depth + 1u);
		if (c.hit) { c.point = c.point * s; c.normal = (c.normal / s).normalized_or(c.normal); }
		return c;
	}
	case ShapeKind::Transformed: {
		const SimdDVec3 t = SimdDVec3::from_vec3f(rec->decorator.translation);
		const DQuat q = DQuat::from_quat_f32(rec->decorator.rotation);
		LocalQueryHit c = ray_cast_shape_d(rec->decorator.child, shapes, q.inv_rotate(orig - t), q.inv_rotate(dir), max_t, depth + 1u);
		if (c.hit) { c.point = q.rotate(c.point) + t; c.normal = q.rotate(c.normal); }
		return c;
	}
	case ShapeKind::OffsetCom: {
		const SimdDVec3 off = SimdDVec3::from_vec3f(rec->decorator.com_offset);
		LocalQueryHit c = ray_cast_shape_d(rec->decorator.child, shapes, orig + off, dir, max_t, depth + 1u);
		if (c.hit) c.point = c.point - off;
		return c;
	}
	case ShapeKind::Compound: {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr || comp->empty()) return out;
		const double dir_len = dir.length();
		if (dir_len <= kDirEps) return out;
		const SimdDVec3 unit_dir = dir / dir_len, bmin = SimdDVec3::from_vec3f(comp->bounds().min), bmax = SimdDVec3::from_vec3f(comp->bounds().max);
		const double max_dist = max_t * dir_len, pad = std::max(1.0e-3, 1.0e-4 * (bmax - bmin).length());
		double d_enter = 0.0, d_exit = 0.0;
		if (!ray_slab_d(orig, unit_dir, bmin - SimdDVec3::splat(pad), bmax + SimdDVec3::splat(pad), max_dist, d_enter, d_exit)) return out;
		const double d_shift = (d_enter > 0.0) ? std::max(0.0, d_enter - pad) : 0.0;
		const Ray3f ray_bvh{(orig + unit_dir * d_shift).to_vec3f(), unit_dir.to_vec3f(), static_cast<float>(std::min(max_dist - d_shift, 1.0e28))};
		double best_t = max_t;
		(void)comp->query_ray(ray_bvh, [&](uint32_t idx, float &io_best_dist) noexcept {
			const geom::CompoundChild &ch = comp->child(idx);
			const SimdDVec3 s = SimdDVec3::from_vec3f(ch.scale);
			if (!has_valid_scale(s)) return;
			const DQuat rot = DQuat::from_quat_f32(ch.rot);
			const LocalQueryHit ch_hit = ray_cast_shape_d(ch.shape, shapes, rot.inv_rotate(orig - SimdDVec3::from_vec3f(ch.pos)) / s, rot.inv_rotate(dir) / s, best_t, depth + 1u);
			if (ch_hit.hit && (!out.hit ? ch_hit.t <= best_t : ch_hit.t < best_t)) {
				best_t = ch_hit.t;
				io_best_dist = static_cast<float>(std::max(0.0, best_t * dir_len - d_shift));
				out = ch_hit;
				out.sub_shape = comp->encode_child_sub_shape(idx, ch_hit.sub_shape);
				out.point = orig + dir * best_t;
				out.normal = rot.rotate((ch_hit.normal / s).normalized_or(ch_hit.normal));
			}
		});
		return out;
	}
	default: return out;
	}
}

struct PointSupport {
	SimdVec3 p = SimdVec3::zero();
	[[nodiscard]] static SimdVec3 eval(const void *ctx, SimdVec3) noexcept { return static_cast<const PointSupport *>(ctx)->p; }
	[[nodiscard]] SupportFn as_support() const noexcept { return SupportFn{this, &PointSupport::eval}; }
};

struct HullLocalSupport {
	const ConvexHull *hull = nullptr;
	[[nodiscard]] static SimdVec3 eval(const void *ctx, SimdVec3 dir) noexcept { return static_cast<const HullLocalSupport *>(ctx)->hull->support_point(dir); }
	[[nodiscard]] SupportFn as_support() const noexcept { return SupportFn{this, &HullLocalSupport::eval}; }
};

[[nodiscard]] LocalQueryHit closest_point_hull_local(const ConvexHull &hull, SimdDVec3 p, double max_dist) noexcept {
	LocalQueryHit out;
	const SimdVec3 pf = p.to_vec3f();
	if (hull.contains_point(pf, 0.0f)) {
		float best_signed = -1.0e30f;
		SimdVec3 best_n = SimdVec3::unit_y();
		for (const auto &f : hull.faces()) {
			if (const float d = SimdVec3::dot(f.normal, pf) + f.d; d > best_signed) { best_signed = d; best_n = f.normal; }
		}
		const double surf_dist = static_cast<double>(std::max(0.0f, -best_signed + hull.convex_radius()));
		if (surf_dist <= max_dist) {
			const SimdDVec3 n = SimdDVec3::from_vec3f(best_n);
			return LocalQueryHit{true, surf_dist, SubShapeId{0u}, kDefaultMaterialId, p + n * surf_dist, n};
		}
		return out;
	}
	const HullLocalSupport hsup{&hull};
	const PointSupport psup{pf};
	const geom::GjkResult gjk = geom::gjk_closest_points(hsup.as_support(), psup.as_support(), (pf - hull.centroid()).normalized_or(SimdVec3::unit_x()));
	if (gjk.intersecting) return LocalQueryHit{true, 0.0, SubShapeId{0u}, kDefaultMaterialId, p, SimdDVec3::unit_y()};
	if (static_cast<double>(gjk.distance) <= max_dist) {
		const SimdDVec3 pt = SimdDVec3::from_vec3f(gjk.point_a);
		return LocalQueryHit{true, static_cast<double>(gjk.distance), SubShapeId{0u}, kDefaultMaterialId, pt, (p - pt).normalized_or(SimdDVec3::unit_y())};
	}
	return out;
}

[[nodiscard]] LocalQueryHit closest_point_shape_d(
	ShapeHandle h, const ShapeStore &shapes, SimdDVec3 p, double max_dist, uint32_t depth = 0u) noexcept {
	LocalQueryHit out;
	if (depth >= kMaxShapeDepth || max_dist < 0.0) return out;
	const ShapeRecord *rec = shapes.find(h);
	if (rec == nullptr || rec->kind == ShapeKind::Empty) return out;
	const bool is_deco = rec->kind == ShapeKind::Scaled || rec->kind == ShapeKind::Transformed || rec->kind == ShapeKind::OffsetCom;
	if (!is_deco && rec->kind != ShapeKind::Plane && !is_unbounded_solid_sdf(shapes, *rec)) {
		if (dist_sq_point_bounds_d(p, rec->local_bounds) > max_dist * max_dist) return out;
	}

	switch (rec->kind) {
	case ShapeKind::Sphere: {
		const double r = static_cast<double>(std::max(0.0f, rec->primitive.data.sphere.radius)), len = p.length(), dist = std::abs(len - r);
		if (dist > max_dist) return out;
		const SimdDVec3 n = (len > 1.0e-12) ? (p / len) : SimdDVec3::unit_y();
		return LocalQueryHit{true, dist, SubShapeId::empty(), kDefaultMaterialId, n * r, n};
	}
	case ShapeKind::Plane: {
		const SimdDVec3 n = SimdDVec3::from_vec3f(rec->primitive.data.plane.normal).normalized_or(SimdDVec3::unit_y());
		const double sd = SimdDVec3::dot(n, p) + static_cast<double>(rec->primitive.data.plane.constant);
		return (std::abs(sd) <= max_dist) ? LocalQueryHit{true, std::abs(sd), SubShapeId::empty(), kDefaultMaterialId, p - n * sd, n} : out;
	}
	case ShapeKind::Box: case ShapeKind::Capsule: case ShapeKind::TaperedCapsule: case ShapeKind::Cylinder: case ShapeKind::TaperedCylinder: case ShapeKind::Triangle: {
		const ClosestPointResult cp = geom::closest_point(rec->primitive, p.to_vec3f());
		const SimdDVec3 pt = SimdDVec3::from_vec3f(cp.point);
		const double dist = (p - pt).length();
		return (dist <= max_dist) ? LocalQueryHit{true, dist, cp.sub_shape, cp.material_id, pt, SimdDVec3::from_vec3f(cp.normal).normalized_or(SimdDVec3::unit_y())} : out;
	}
	case ShapeKind::ConvexHull: {
		const ConvexHull *hull = shapes.hull(rec->payload_index);
		return (hull != nullptr && hull->valid()) ? closest_point_hull_local(*hull, p, max_dist) : out;
	}
	case ShapeKind::TriangleMesh: {
		const geom::TriangleMesh *mesh = shapes.mesh(rec->payload_index);
		if (mesh == nullptr || !mesh->valid()) return out;
		const ClosestPointResult cp = mesh->closest_point(p.to_vec3f(), static_cast<float>(std::min(max_dist, 1.0e28)));
		if (cp.sub_shape.is_empty()) return out;
		const SimdDVec3 pt = SimdDVec3::from_vec3f(cp.point);
		const double dist = (p - pt).length();
		return (dist <= max_dist) ? LocalQueryHit{true, dist, cp.sub_shape, cp.material_id, pt, SimdDVec3::from_vec3f(cp.normal).normalized_or(SimdDVec3::unit_y())} : out;
	}
	case ShapeKind::HeightField: {
		const geom::HeightFieldGrid *hf = shapes.heightfield(rec->payload_index);
		if (hf == nullptr || !hf->is_initialized()) return out;
		const LocalBounds box{(p - SimdDVec3::splat(max_dist)).to_vec3f(), (p + SimdDVec3::splat(max_dist)).to_vec3f()};
		double best_d = max_dist;
		hf->query_aabb_triangles(box, [&](SimdVec3 v0, SimdVec3 v1, SimdVec3 v2, SubShapeId sub_id, MaterialId mat_id) noexcept {
			const ClosestPointResult cp = geom::closest_point(ConvexPrimitive::make_triangle(v0, v1, v2), p.to_vec3f());
			const SimdDVec3 pt = SimdDVec3::from_vec3f(cp.point);
			const double dist = (p - pt).length();
			if (dist <= best_d) { best_d = dist; out = LocalQueryHit{true, dist, sub_id, mat_id, pt, SimdDVec3::from_vec3f(cp.normal).normalized_or(SimdDVec3::unit_y())}; }
		});
		return out;
	}
	case ShapeKind::SdfVolume: {
		const geom::SdfVolume *sdf = shapes.sdf(rec->payload_index);
		if (sdf == nullptr || !sdf->is_initialized()) return out;
		const geom::SdfSample s = sdf->sample_sdf(p.to_vec3f());
		if (!s.valid || std::abs(static_cast<double>(s.distance)) > max_dist) return out;
		const SimdDVec3 n = SimdDVec3::from_vec3f(s.normal).normalized_or(SimdDVec3::unit_y());
		return LocalQueryHit{true, std::abs(static_cast<double>(s.distance)), geom::SdfVolume::encode_brick_sub_shape_id(sdf->world_to_brick(p.to_vec3f())), sdf->default_material(), p - n * static_cast<double>(s.distance), n};
	}
	case ShapeKind::Scaled: {
		const SimdDVec3 s = SimdDVec3::from_vec3f(rec->decorator.scale);
		if (!has_valid_scale(s)) return out;
		const double min_s = std::min(std::abs(s.x()), std::min(std::abs(s.y()), std::abs(s.z())));
		LocalQueryHit c = closest_point_shape_d(rec->decorator.child, shapes, p / s, max_dist / min_s, depth + 1u);
		if (c.hit) { c.point = c.point * s; c.t = (p - c.point).length(); c.normal = (c.normal / s).normalized_or(c.normal); c.hit = (c.t <= max_dist); }
		return c;
	}
	case ShapeKind::Transformed: {
		const SimdDVec3 t = SimdDVec3::from_vec3f(rec->decorator.translation);
		const DQuat q = DQuat::from_quat_f32(rec->decorator.rotation);
		LocalQueryHit c = closest_point_shape_d(rec->decorator.child, shapes, q.inv_rotate(p - t), max_dist, depth + 1u);
		if (c.hit) { c.point = q.rotate(c.point) + t; c.normal = q.rotate(c.normal); }
		return c;
	}
	case ShapeKind::OffsetCom: {
		const SimdDVec3 off = SimdDVec3::from_vec3f(rec->decorator.com_offset);
		LocalQueryHit c = closest_point_shape_d(rec->decorator.child, shapes, p + off, max_dist, depth + 1u);
		if (c.hit) c.point = c.point - off;
		return c;
	}
	case ShapeKind::Compound: {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr || comp->empty()) return out;
		double best_d = max_dist;
		(void)comp->bvh().query_closest(p.to_vec3f(), static_cast<float>(std::min(max_dist * max_dist, 1.0e30)), [&](uint32_t idx, float &io_dsq) noexcept {
			if (!comp->is_child_enabled(idx)) return;
			const geom::CompoundChild &ch = comp->child(idx);
			const SimdDVec3 s = SimdDVec3::from_vec3f(ch.scale);
			if (!has_valid_scale(s)) return;
			const SimdDVec3 pos = SimdDVec3::from_vec3f(ch.pos);
			const DQuat rot = DQuat::from_quat_f32(ch.rot);
			const double min_s = std::min(std::abs(s.x()), std::min(std::abs(s.y()), std::abs(s.z())));
			const LocalQueryHit c = closest_point_shape_d(ch.shape, shapes, rot.inv_rotate(p - pos) / s, best_d / min_s, depth + 1u);
			if (c.hit) {
				const SimdDVec3 pt_p = rot.rotate(c.point * s) + pos;
				const double d = (p - pt_p).length();
				if (d <= best_d) {
					best_d = d;
					io_dsq = static_cast<float>(std::min(best_d * best_d, 1.0e30));
					out = LocalQueryHit{true, d, comp->encode_child_sub_shape(idx, c.sub_shape), c.material_id, pt_p, rot.rotate((c.normal / s).normalized_or(c.normal))};
				}
			}
		});
		return out;
	}
	default: return out;
	}
}

[[nodiscard]] bool overlaps_sphere_shape_d(
	ShapeHandle h, const ShapeStore &shapes, SimdDVec3 center, double radius, uint32_t depth = 0u) noexcept {
	if (depth >= kMaxShapeDepth || radius < 0.0) return false;
	const ShapeRecord *rec = shapes.find(h);
	if (rec == nullptr || rec->kind == ShapeKind::Empty) return false;
	const bool is_deco = rec->kind == ShapeKind::Scaled || rec->kind == ShapeKind::Transformed || rec->kind == ShapeKind::OffsetCom;
	if (!is_deco && rec->kind != ShapeKind::Plane && !is_unbounded_solid_sdf(shapes, *rec)) {
		if (dist_sq_point_bounds_d(center, rec->local_bounds) > radius * radius) return false;
	}

	switch (rec->kind) {
	case ShapeKind::Sphere: {
		const double r_sum = radius + static_cast<double>(std::max(0.0f, rec->primitive.data.sphere.radius));
		return center.length_sq() <= r_sum * r_sum;
	}
	case ShapeKind::Plane: {
		const SimdDVec3 n = SimdDVec3::from_vec3f(rec->primitive.data.plane.normal).normalized_or(SimdDVec3::unit_y());
		return SimdDVec3::dot(n, center) + static_cast<double>(rec->primitive.data.plane.constant) <= radius;
	}
	case ShapeKind::Box: case ShapeKind::Capsule: case ShapeKind::TaperedCapsule: case ShapeKind::Cylinder: case ShapeKind::TaperedCylinder: case ShapeKind::Triangle:
		return static_cast<double>(geom::closest_point(rec->primitive, center.to_vec3f()).signed_distance) <= radius;
	case ShapeKind::ConvexHull: {
		const ConvexHull *hull = shapes.hull(rec->payload_index);
		return hull != nullptr && hull->valid() && (hull->contains_point(center.to_vec3f(), 0.0f) || closest_point_hull_local(*hull, center, radius).hit);
	}
	case ShapeKind::TriangleMesh: {
		const geom::TriangleMesh *mesh = shapes.mesh(rec->payload_index);
		if (mesh == nullptr || !mesh->valid()) return false;
		const ClosestPointResult cp = mesh->closest_point(center.to_vec3f(), static_cast<float>(std::min(radius, 1.0e28)));
		return !cp.sub_shape.is_empty() && static_cast<double>(cp.signed_distance) <= radius;
	}
	case ShapeKind::HeightField: {
		const geom::HeightFieldGrid *hf = shapes.heightfield(rec->payload_index);
		if (hf == nullptr || !hf->is_initialized()) return false;
		bool found = false;
		hf->query_aabb_triangles(LocalBounds{(center - SimdDVec3::splat(radius)).to_vec3f(), (center + SimdDVec3::splat(radius)).to_vec3f()},
			[&](SimdVec3 v0, SimdVec3 v1, SimdVec3 v2, SubShapeId, MaterialId) noexcept {
				if (!found && static_cast<double>(geom::closest_point(ConvexPrimitive::make_triangle(v0, v1, v2), center.to_vec3f()).signed_distance) <= radius) found = true;
			});
		return found;
	}
	case ShapeKind::SdfVolume: {
		const geom::SdfVolume *sdf = shapes.sdf(rec->payload_index);
		if (sdf == nullptr || !sdf->is_initialized()) return false;
		const geom::SdfSample s = sdf->sample_sdf(center.to_vec3f());
		return s.valid && static_cast<double>(s.distance) <= radius;
	}
	case ShapeKind::Scaled: {
		const SimdDVec3 s = SimdDVec3::from_vec3f(rec->decorator.scale);
		if (!has_valid_scale(s)) return false;
		if (is_uniform_scale(s)) return overlaps_sphere_shape_d(rec->decorator.child, shapes, center / s, radius / std::abs(s.x()), depth + 1u);
		if (overlaps_sphere_shape_d(rec->decorator.child, shapes, center / s, 0.0, depth + 1u)) return true;
		return closest_point_shape_d(h, shapes, center, radius, depth + 1u).hit;
	}
	case ShapeKind::Transformed: {
		const DQuat q = DQuat::from_quat_f32(rec->decorator.rotation);
		return overlaps_sphere_shape_d(rec->decorator.child, shapes, q.inv_rotate(center - SimdDVec3::from_vec3f(rec->decorator.translation)), radius, depth + 1u);
	}
	case ShapeKind::OffsetCom:
		return overlaps_sphere_shape_d(rec->decorator.child, shapes, center + SimdDVec3::from_vec3f(rec->decorator.com_offset), radius, depth + 1u);
	case ShapeKind::Compound: {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr || comp->empty()) return false;
		bool found = false;
		comp->query_sphere(center.to_vec3f(), static_cast<float>(std::min(radius, 1.0e28)), [&](uint32_t idx) noexcept {
			const geom::CompoundChild &ch = comp->child(idx);
			const SimdDVec3 s = SimdDVec3::from_vec3f(ch.scale);
			if (!has_valid_scale(s)) return true;
			const SimdDVec3 cc = DQuat::from_quat_f32(ch.rot).inv_rotate(center - SimdDVec3::from_vec3f(ch.pos));
			bool hit = false;
			if (is_uniform_scale(s)) hit = overlaps_sphere_shape_d(ch.shape, shapes, cc / s, radius / std::abs(s.x()), depth + 1u);
			else if (overlaps_sphere_shape_d(ch.shape, shapes, cc / s, 0.0, depth + 1u)) hit = true;
			else {
				const double min_s = std::min(std::abs(s.x()), std::min(std::abs(s.y()), std::abs(s.z())));
				const LocalQueryHit cp = closest_point_shape_d(ch.shape, shapes, cc / s, radius / min_s, depth + 1u);
				hit = cp.hit && (cc - cp.point * s).length_sq() <= radius * radius;
			}
			if (hit) { found = true; return false; }
			return true;
		});
		return found;
	}
	default: return false;
	}
}

[[nodiscard]] SpaceRayHit to_space_hit(
	uint32_t slot, const BodyStore &bodies, const SpacePos &ref_pos, const DQuat &body_rot, const LocalQueryHit &lh) noexcept {
	return SpaceRayHit{true, lh.t, bodies.handle_at_slot(slot), slot, lh.sub_shape,
		(lh.material_id != kDefaultMaterialId) ? lh.material_id : bodies.materials()[slot],
		ref_pos.translated(body_rot.rotate(lh.point)),
		body_rot.rotate(lh.normal).normalized_or(SimdDVec3::unit_y()).to_vec3f()};
}

} // namespace

bool QueryEngine::passes_filter(uint32_t slot, const QueryFilter &filter, const BodyStore &bodies) noexcept {
	if (slot >= bodies.size()) return false;
	if (filter.ignore_body.is_valid() && bodies.handle_at_slot(slot) == filter.ignore_body) return false;
	const uint16_t layer = bodies.layers()[slot];
	if (layer >= 64u || (filter.layer_mask & (uint64_t{1} << layer)) == 0ull) return false;
	const uint8_t mtype = bodies.motion_types()[slot];
	if (mtype == static_cast<uint8_t>(MotionType::Static)) return filter.include_static;
	if (mtype == static_cast<uint8_t>(MotionType::Dynamic)) return filter.include_dynamic;
	if (mtype == static_cast<uint8_t>(MotionType::Kinematic)) return filter.include_kinematic;
	return false;
}

SpaceRayHit QueryEngine::ray_cast_closest(
	const SpaceRay &ray, const QueryFilter &filter, const BodyStore &bodies,
	const ShapeStore &shapes, std::span<const uint32_t> candidates) noexcept {
	SpaceRayHit best;
	best.t = ray.max_t;
	if (ray.max_t < 0.0 || ray.direction.length_sq() <= kDirEps) return best;
	for_each_candidate(bodies, candidates, [&](uint32_t slot) noexcept {
		if (!passes_filter(slot, filter, bodies)) return;
		const SpacePos bpos = bodies.positions()[slot];
		const DQuat brot = bodies.rotations()[slot];
		const LocalQueryHit lh = ray_cast_shape_d(bodies.shapes()[slot], shapes, brot.inv_rotate(ray.origin - bpos), brot.inv_rotate(ray.direction), best.t);
		if (lh.hit && (!best.hit ? lh.t <= best.t : lh.t < best.t)) {
			best = to_space_hit(slot, bodies, bpos, brot, lh);
			best.point = ray.origin.translated(ray.direction * lh.t);
		}
	});
	return best;
}

void QueryEngine::ray_cast_all(
	const SpaceRay &ray, const QueryFilter &filter, const BodyStore &bodies,
	const ShapeStore &shapes, std::span<const uint32_t> candidates,
	core::AlignedBuffer<SpaceRayHit> &out_hits) noexcept {
	out_hits.clear();
	if (ray.max_t < 0.0 || ray.direction.length_sq() <= kDirEps) return;
	for_each_candidate(bodies, candidates, [&](uint32_t slot) noexcept {
		if (!passes_filter(slot, filter, bodies)) return;
		const SpacePos bpos = bodies.positions()[slot];
		const DQuat brot = bodies.rotations()[slot];
		const LocalQueryHit lh = ray_cast_shape_d(bodies.shapes()[slot], shapes, brot.inv_rotate(ray.origin - bpos), brot.inv_rotate(ray.direction), ray.max_t);
		if (lh.hit) {
			SpaceRayHit hit = to_space_hit(slot, bodies, bpos, brot, lh);
			hit.point = ray.origin.translated(ray.direction * lh.t);
			(void)out_hits.try_push_back(hit);
		}
	});
	std::sort(out_hits.begin(), out_hits.end(), [](const SpaceRayHit &a, const SpaceRayHit &b) noexcept {
		return (a.t != b.t) ? (a.t < b.t) : (a.body_slot < b.body_slot);
	});
}

CcdHit QueryEngine::shape_cast_closest(
	const ConvexPrimitive &shape, const SpacePos &start, const DQuat &rot, SimdDVec3 disp,
	const QueryFilter &filter, const BodyStore &bodies, const ShapeStore &shapes,
	std::span<const uint32_t> candidates) noexcept {
	CcdHit best, first_outward;
	double best_t = 1.0;
	for_each_candidate(bodies, candidates, [&](uint32_t slot) noexcept {
		if (!passes_filter(slot, filter, bodies)) return;
		const CcdHit cand = SweptCcd::sweep_convex_against_body(shape, start, rot, disp, slot, bodies, shapes, best_t);
		if (cand.initial_overlap && !cand.hit) {
			if (!first_outward.initial_overlap) first_outward = cand;
			return;
		}
		if (cand.hit && static_cast<double>(cand.toi) <= best_t && (!best.hit || cand.toi < best.toi)) {
			best = cand;
			best_t = static_cast<double>(cand.toi);
		}
	});
	return best.hit ? best : first_outward;
}

void QueryEngine::overlap_sphere(
	const SpacePos &center, double radius, const QueryFilter &filter, const BodyStore &bodies,
	const ShapeStore &shapes, std::span<const uint32_t> candidates,
	core::AlignedBuffer<uint32_t> &out_slots) noexcept {
	out_slots.clear();
	if (radius < 0.0) return;
	for_each_candidate(bodies, candidates, [&](uint32_t slot) noexcept {
		if (!passes_filter(slot, filter, bodies)) return;
		if (overlaps_sphere_shape_d(bodies.shapes()[slot], shapes, bodies.rotations()[slot].inv_rotate(center - bodies.positions()[slot]), radius)) {
			(void)out_slots.try_push_back(slot);
		}
	});
}

void QueryEngine::overlap_sphere(
	const SpacePos &center, double radius, const QueryFilter &filter, const BodyStore &bodies,
	const ShapeStore &shapes, const CandidateSource &broadphase,
	core::AlignedBuffer<uint32_t> &out_slots) noexcept {
	out_slots.clear();
	if (radius < 0.0) return;
	if (broadphase.for_each_in_bounds == nullptr) {
		overlap_sphere(center, radius, filter, bodies, shapes, std::span<const uint32_t>{}, out_slots);
		return;
	}
	struct Ctx { const SpacePos *center; double radius; const QueryFilter *filter; const BodyStore *bodies; const ShapeStore *shapes; core::AlignedBuffer<uint32_t> *out_slots; }
		ctx{&center, radius, &filter, &bodies, &shapes, &out_slots};
	broadphase.for_each_in_bounds(broadphase.ctx, SpaceBounds::from_center_extents(center, SimdDVec3::splat(radius)),
		[](void *user_ctx, uint32_t slot) noexcept {
			auto *c = static_cast<Ctx *>(user_ctx);
			if (!QueryEngine::passes_filter(slot, *c->filter, *c->bodies)) return;
			if (overlaps_sphere_shape_d(c->bodies->shapes()[slot], *c->shapes, c->bodies->rotations()[slot].inv_rotate(*c->center - c->bodies->positions()[slot]), c->radius)) {
				(void)c->out_slots->try_push_back(slot);
			}
		}, &ctx);
}

SpaceRayHit QueryEngine::closest_point(
	const SpacePos &point, double max_dist, const QueryFilter &filter, const BodyStore &bodies,
	const ShapeStore &shapes, std::span<const uint32_t> candidates) noexcept {
	SpaceRayHit best;
	best.t = max_dist;
	if (max_dist < 0.0) return best;
	for_each_candidate(bodies, candidates, [&](uint32_t slot) noexcept {
		if (!passes_filter(slot, filter, bodies)) return;
		const SpacePos bpos = bodies.positions()[slot];
		const DQuat brot = bodies.rotations()[slot];
		const LocalQueryHit lh = closest_point_shape_d(bodies.shapes()[slot], shapes, brot.inv_rotate(point - bpos), best.t);
		if (lh.hit && (!best.hit ? lh.t <= best.t : lh.t < best.t)) best = to_space_hit(slot, bodies, bpos, brot, lh);
	});
	return best;
}

SpaceRayHit QueryEngine::closest_point(
	const SpacePos &point, double max_dist, const QueryFilter &filter, const BodyStore &bodies,
	const ShapeStore &shapes, const CandidateSource &broadphase) noexcept {
	if (broadphase.for_each_in_bounds == nullptr) return closest_point(point, max_dist, filter, bodies, shapes, std::span<const uint32_t>{});
	SpaceRayHit best;
	best.t = max_dist;
	if (max_dist < 0.0) return best;
	struct Ctx { const SpacePos *point; const QueryFilter *filter; const BodyStore *bodies; const ShapeStore *shapes; SpaceRayHit *best; }
		ctx{&point, &filter, &bodies, &shapes, &best};
	broadphase.for_each_in_bounds(broadphase.ctx, SpaceBounds::from_center_extents(point, SimdDVec3::splat(max_dist)),
		[](void *user_ctx, uint32_t slot) noexcept {
			auto *c = static_cast<Ctx *>(user_ctx);
			if (!QueryEngine::passes_filter(slot, *c->filter, *c->bodies)) return;
			const SpacePos bpos = c->bodies->positions()[slot];
			const DQuat brot = c->bodies->rotations()[slot];
			const LocalQueryHit lh = closest_point_shape_d(c->bodies->shapes()[slot], *c->shapes, brot.inv_rotate(*c->point - bpos), c->best->t);
			if (lh.hit && (!c->best->hit ? lh.t <= c->best->t : lh.t < c->best->t)) *c->best = to_space_hit(slot, *c->bodies, bpos, brot, lh);
		}, &ctx);
	return best;
}

} // namespace boil::spatial

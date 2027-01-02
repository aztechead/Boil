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

template <typename Fn>
void for_each_target(
	const BodyStore &bodies, std::span<const uint32_t> cands, const CandidateSource *bp,
	const SpaceBounds &bounds, const QueryFilter &filter, Fn &&fn) noexcept {
	auto run = [&](uint32_t slot) noexcept { if (QueryEngine::passes_filter(slot, filter, bodies)) fn(slot); };
	if (bp == nullptr || bp->for_each_in_bounds == nullptr) for_each_candidate(bodies, cands, run);
	else {
		struct Ctx { decltype(run) *fn; } ctx{&run};
		bp->for_each_in_bounds(bp->ctx, bounds, [](void *u, uint32_t s) noexcept { (*static_cast<Ctx *>(u)->fn)(s); }, &ctx);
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
	MaterialId material_id = kInvalidIndex;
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
		return LocalQueryHit{true, 0.0, SubShapeId::empty(), kInvalidIndex, orig,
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
		return LocalQueryHit{true, t, SubShapeId::empty(), kInvalidIndex, pt, pt.normalized_or(SimdDVec3::unit_y())};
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
	return LocalQueryHit{true, t_min, SubShapeId::empty(), kInvalidIndex, orig + dir * t_min, n};
}

[[nodiscard]] LocalQueryHit ray_cast_plane_d(const geom::PlaneDesc &pl, SimdDVec3 orig, SimdDVec3 dir, double max_t) noexcept {
	const SimdDVec3 n = SimdDVec3::from_vec3f(pl.normal).normalized_or(SimdDVec3::unit_y());
	const double sd = SimdDVec3::dot(n, orig) + static_cast<double>(pl.constant);
	if (sd <= 0.0) return LocalQueryHit{true, 0.0, SubShapeId::empty(), kInvalidIndex, orig, n};
	const double denom = SimdDVec3::dot(n, dir);
	if (denom < -1.0e-12) {
		const double t = -sd / denom;
		if (t >= 0.0 && t <= max_t) return LocalQueryHit{true, t, SubShapeId::empty(), kInvalidIndex, orig + dir * t, n};
	}
	return LocalQueryHit{};
}

template <typename LeafRayFn>
[[nodiscard]] LocalQueryHit run_shifted_leaf_ray(
	const LocalBounds &lb, bool use_bounds_shift, SimdDVec3 orig, SimdDVec3 dir, double max_t, LeafRayFn &&fn, bool has_mat = false) noexcept {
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
	return LocalQueryHit{true, t_total, h.sub_shape, has_mat ? h.material_id : kInvalidIndex, orig + dir * t_total, SimdDVec3::from_vec3f(h.normal).normalized_or(SimdDVec3::unit_y())};
}

[[nodiscard]] LocalQueryHit ray_cast_shape_d(
	ShapeHandle h, const ShapeStore &shapes, SimdDVec3 orig, SimdDVec3 dir, double max_t, uint32_t depth = 0u, bool cull_backfaces = false) noexcept {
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
		return (mesh != nullptr && mesh->valid()) ? run_shifted_leaf_ray(rec->local_bounds, true, orig, dir, max_t, [&](const Ray3f &r) noexcept { return mesh->ray_cast(r, cull_backfaces); }, true) : out;
	}
	case ShapeKind::HeightField: {
		const geom::HeightFieldGrid *hf = shapes.heightfield(rec->payload_index);
		return (hf != nullptr && hf->is_initialized()) ? run_shifted_leaf_ray(rec->local_bounds, true, orig, dir, max_t, [&](const Ray3f &r) noexcept { return hf->ray_cast(r); }, true) : out;
	}
	case ShapeKind::SdfVolume: {
		const geom::SdfVolume *sdf = shapes.sdf(rec->payload_index);
		if (sdf == nullptr || !sdf->is_initialized()) return out;
		return run_shifted_leaf_ray(sdf->active_bounds(), !is_unbounded_solid_sdf(shapes, *rec), orig, dir, max_t, [&](const Ray3f &r) noexcept { return sdf->ray_cast(r); }, true);
	}
	case ShapeKind::SphericalTerrain: {
		const geom::SphericalHeightField *st = shapes.spherical_terrain(rec->payload_index);
		const double dir_len = dir.length();
		if (st == nullptr || !st->is_initialized() || dir_len <= kDirEps) return out;
		const geom::SphericalRayHit h = st->ray_cast(orig, dir / dir_len, max_t * dir_len);
		if (!h.hit) return out;
		const double t = h.distance / dir_len;
		return (t >= 0.0 && t <= max_t) ? LocalQueryHit{true, t, SubShapeId::empty(), kInvalidIndex, h.point, h.normal} : out;
	}
	case ShapeKind::Scaled: {
		const SimdDVec3 s = SimdDVec3::from_vec3f(rec->decorator.scale);
		if (!has_valid_scale(s)) return out;
		LocalQueryHit c = ray_cast_shape_d(rec->decorator.child, shapes, orig / s, dir / s, max_t, depth + 1u, cull_backfaces);
		if (c.hit) { c.point = c.point * s; c.normal = (c.normal / s).normalized_or(c.normal); }
		return c;
	}
	case ShapeKind::Transformed: {
		const SimdDVec3 t = SimdDVec3::from_vec3f(rec->decorator.translation);
		const DQuat q = DQuat::from_quat_f32(rec->decorator.rotation);
		LocalQueryHit c = ray_cast_shape_d(rec->decorator.child, shapes, q.inv_rotate(orig - t), q.inv_rotate(dir), max_t, depth + 1u, cull_backfaces);
		if (c.hit) { c.point = q.rotate(c.point) + t; c.normal = q.rotate(c.normal); }
		return c;
	}
	case ShapeKind::OffsetCom: {
		const SimdDVec3 off = SimdDVec3::from_vec3f(rec->decorator.com_offset);
		LocalQueryHit c = ray_cast_shape_d(rec->decorator.child, shapes, orig + off, dir, max_t, depth + 1u, cull_backfaces);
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
			const LocalQueryHit ch_hit = ray_cast_shape_d(ch.shape, shapes, rot.inv_rotate(orig - SimdDVec3::from_vec3f(ch.pos)) / s, rot.inv_rotate(dir) / s, best_t, depth + 1u, cull_backfaces);
			if (ch_hit.hit && (!out.hit ? ch_hit.t <= best_t : ch_hit.t < best_t)) {
				best_t = ch_hit.t;
				io_best_dist = static_cast<float>(std::max(0.0, best_t * dir_len - d_shift));
				out = ch_hit; if (out.material_id == kInvalidIndex && ch.material_id != kInvalidIndex) out.material_id = ch.material_id;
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

struct CapQuerySupport {
	SimdVec3 a = SimdVec3::zero(), b = SimdVec3::zero();
	float r = 0.0f;
	[[nodiscard]] static SimdVec3 eval(const void *ctx, SimdVec3 dir) noexcept {
		const auto *q = static_cast<const CapQuerySupport *>(ctx);
		const SimdVec3 p = (SimdVec3::dot(dir, q->b - q->a) >= 0.0f) ? q->b : q->a;
		return (q->r > 0.0f) ? (p + dir.normalized_or(SimdVec3::zero()) * q->r) : p;
	}
	[[nodiscard]] SupportFn as_support() const noexcept { return SupportFn{this, &CapQuerySupport::eval}; }
};

struct ScaledConvexSupport {
	const ConvexPrimitive *prim = nullptr;
	const ConvexHull *hull = nullptr;
	SimdVec3 scale = SimdVec3::splat(1.0f);
	[[nodiscard]] static SimdVec3 eval(const void *ctx, SimdVec3 dir) noexcept {
		const auto *s = static_cast<const ScaledConvexSupport *>(ctx);
		const SimdVec3 sd = dir * s->scale;
		return (s->hull ? s->hull->support_point(sd) : geom::support_point(*s->prim, sd)) * s->scale;
	}
	[[nodiscard]] SupportFn as_support() const noexcept { return SupportFn{this, &ScaledConvexSupport::eval}; }
};

[[nodiscard]] bool overlap_cap_support(
	SimdDVec3 la, SimdDVec3 lb, double radius, SupportFn shape_sup,
	SubShapeId sub_id, MaterialId mat_id, LocalQueryHit &out) noexcept {
	const CapQuerySupport cap{la.to_vec3f(), lb.to_vec3f(), static_cast<float>(radius)};
	const SimdVec3 init_dir = (-((la + lb) * 0.5)).normalized_or(SimdDVec3::unit_x()).to_vec3f();
	const geom::GjkResult gjk = geom::gjk_closest_points(cap.as_support(), shape_sup, init_dir);
	if (!gjk.intersecting) return false;
	const geom::EpaResult epa = geom::epa_penetration(cap.as_support(), shape_sup, gjk);
	if (!epa.valid) return false;
	out = LocalQueryHit{true, static_cast<double>(std::max(0.0f, epa.penetration)), sub_id, mat_id,
		SimdDVec3::from_vec3f(epa.point_b), -SimdDVec3::from_vec3f(epa.normal).normalized_or(SimdDVec3::unit_y())};
	return true;
}

[[nodiscard]] bool eval_point_sdf_shape_d(
	ShapeHandle h, const ShapeStore &shapes, SimdDVec3 p, double max_d,
	bool for_overlap, bool want_deepest, LocalQueryHit &out, uint32_t depth = 0u) noexcept;

[[nodiscard]] bool eval_point_sdf_scaled_d(
	ShapeHandle child, const ShapeStore &shapes, SimdDVec3 p, double max_d,
	SimdDVec3 s, bool for_overlap, bool want_deepest, LocalQueryHit &out, uint32_t depth) noexcept {
	if (!has_valid_scale(s)) return false;
	if (is_uniform_scale(s)) {
		const double abs_s = std::abs(s.x());
		if (!eval_point_sdf_shape_d(child, shapes, p / s, max_d / abs_s, for_overlap, want_deepest, out, depth)) return false;
		out.point = out.point * s; out.normal = (out.normal / s).normalized_or(out.normal); out.t *= abs_s;
		return true;
	}
	if (for_overlap) {
		if (eval_point_sdf_shape_d(child, shapes, p / s, 0.0, true, want_deepest, out, depth)) {
			LocalQueryHit cp;
			const bool has_cp = eval_point_sdf_shape_d(child, shapes, p / s, 1.0e28, false, true, cp, depth);
			const SimdDVec3 pt = (has_cp ? cp.point : out.point) * s;
			const SimdDVec3 n = has_cp ? cp.normal : out.normal;
			out = LocalQueryHit{true, max_d + (p - pt).length(), has_cp ? cp.sub_shape : out.sub_shape, has_cp ? cp.material_id : out.material_id, pt, (n / s).normalized_or(n)};
			return true;
		}
	}
	const double min_s = std::min(std::abs(s.x()), std::min(std::abs(s.y()), std::abs(s.z())));
	LocalQueryHit cp;
	if (!eval_point_sdf_shape_d(child, shapes, p / s, max_d / min_s, false, true, cp, depth)) return false;
	const SimdDVec3 pt = cp.point * s;
	const double dist = (p - pt).length();
	if (dist > max_d) return false;
	out = LocalQueryHit{true, for_overlap ? (max_d - dist) : dist, cp.sub_shape, cp.material_id, pt, (cp.normal / s).normalized_or(cp.normal)};
	return true;
}

[[nodiscard]] bool eval_point_sdf_shape_d(
	ShapeHandle h, const ShapeStore &shapes, SimdDVec3 p, double max_d,
	bool for_overlap, bool want_deepest, LocalQueryHit &out, uint32_t depth) noexcept {
	if (depth >= kMaxShapeDepth || max_d < 0.0) return false;
	const ShapeRecord *rec = shapes.find(h);
	if (rec == nullptr || rec->kind == ShapeKind::Empty) return false;
	const bool is_deco = rec->kind == ShapeKind::Scaled || rec->kind == ShapeKind::Transformed || rec->kind == ShapeKind::OffsetCom;
	if (!is_deco && rec->kind != ShapeKind::Plane && !is_unbounded_solid_sdf(shapes, *rec) && dist_sq_point_bounds_d(p, rec->local_bounds) > max_d * max_d) return false;
	auto accept_sd = [&](double sd, SimdDVec3 pt, SimdDVec3 n, SubShapeId sub, MaterialId mat) noexcept {
		const double metric = for_overlap ? (max_d - sd) : std::abs(sd);
		if (for_overlap ? (sd > max_d) : (metric > max_d)) return false;
		out = LocalQueryHit{true, metric, sub, mat, pt, n.normalized_or(SimdDVec3::unit_y())};
		return true;
	};
	switch (rec->kind) {
	case ShapeKind::Sphere: {
		const double r = static_cast<double>(std::max(0.0f, rec->primitive.data.sphere.radius)), len = p.length();
		const SimdDVec3 n = (len > 1.0e-12) ? (p / len) : SimdDVec3::unit_y();
		return accept_sd(len - r, n * r, n, SubShapeId::empty(), kInvalidIndex);
	}
	case ShapeKind::Plane: {
		const SimdDVec3 n = SimdDVec3::from_vec3f(rec->primitive.data.plane.normal).normalized_or(SimdDVec3::unit_y());
		const double sd = SimdDVec3::dot(n, p) + static_cast<double>(rec->primitive.data.plane.constant);
		return accept_sd(sd, p - n * sd, n, SubShapeId::empty(), kInvalidIndex);
	}
	case ShapeKind::Box: case ShapeKind::Capsule: case ShapeKind::TaperedCapsule: case ShapeKind::Cylinder: case ShapeKind::TaperedCylinder: case ShapeKind::Triangle: {
		const ClosestPointResult cp = geom::closest_point(rec->primitive, p.to_vec3f());
		return accept_sd(static_cast<double>(cp.signed_distance), SimdDVec3::from_vec3f(cp.point), SimdDVec3::from_vec3f(cp.normal), cp.sub_shape, kInvalidIndex);
	}
	case ShapeKind::ConvexHull: {
		const ConvexHull *hull = shapes.hull(rec->payload_index);
		if (hull == nullptr || !hull->valid()) return false;
		const ClosestPointResult cp = hull->closest_point(p.to_vec3f());
		return accept_sd(static_cast<double>(cp.signed_distance), SimdDVec3::from_vec3f(cp.point), SimdDVec3::from_vec3f(cp.normal), cp.sub_shape, kInvalidIndex);
	}
	case ShapeKind::TriangleMesh: {
		const geom::TriangleMesh *mesh = shapes.mesh(rec->payload_index);
		if (mesh == nullptr || !mesh->valid()) return false;
		const ClosestPointResult cp = mesh->closest_point(p.to_vec3f(), static_cast<float>(std::min(max_d, 1.0e28)));
		return !cp.sub_shape.is_empty() && accept_sd(static_cast<double>(cp.signed_distance), SimdDVec3::from_vec3f(cp.point), SimdDVec3::from_vec3f(cp.normal), cp.sub_shape, cp.material_id);
	}
	case ShapeKind::HeightField: {
		const geom::HeightFieldGrid *hf = shapes.heightfield(rec->payload_index);
		if (hf == nullptr || !hf->is_initialized()) return false;
		bool found = false;
		double best_d = max_d;
		const double r = std::min(max_d, 1.0e20);
		hf->query_aabb_triangles(LocalBounds{(p - SimdDVec3::splat(r)).to_vec3f(), (p + SimdDVec3::splat(r)).to_vec3f()},
			[&](SimdVec3 v0, SimdVec3 v1, SimdVec3 v2, SubShapeId sub_id, MaterialId mat_id) noexcept {
				if (found && for_overlap && !want_deepest) return;
				const ClosestPointResult cp = geom::closest_point(ConvexPrimitive::make_triangle(v0, v1, v2), p.to_vec3f());
				const SimdDVec3 pt = SimdDVec3::from_vec3f(cp.point);
				const double val = for_overlap ? (max_d - static_cast<double>(cp.signed_distance)) : (p - pt).length();
				if (for_overlap ? (val >= 0.0 && (!found || val > out.t)) : (val <= best_d)) {
					found = true; best_d = val;
					out = LocalQueryHit{true, val, sub_id, mat_id, pt, SimdDVec3::from_vec3f(cp.normal).normalized_or(SimdDVec3::unit_y())};
				}
			});
		return found;
	}
	case ShapeKind::SdfVolume: {
		const geom::SdfVolume *sdf = shapes.sdf(rec->payload_index);
		if (sdf == nullptr || !sdf->is_initialized()) return false;
		const geom::SdfSample s = sdf->sample_sdf(p.to_vec3f());
		if (!s.valid) return false;
		const SimdDVec3 n = SimdDVec3::from_vec3f(s.normal).normalized_or(SimdDVec3::unit_y());
		return accept_sd(static_cast<double>(s.distance), p - n * static_cast<double>(s.distance), n, geom::SdfVolume::encode_brick_sub_shape_id(sdf->world_to_brick(p.to_vec3f())), sdf->default_material());
	}
	case ShapeKind::SphericalTerrain: {
		const geom::SphericalHeightField *st = shapes.spherical_terrain(rec->payload_index);
		if (st == nullptr || !st->is_initialized()) return false;
		if (for_overlap) {
			const geom::SphericalContact c = st->collide_sphere(p, max_d);
			if (!c.hit) return false;
			out = LocalQueryHit{true, c.penetration, SubShapeId::empty(), kInvalidIndex, c.point, c.normal.normalized_or(SimdDVec3::unit_y())};
			return true;
		}
		const double len = p.length();
		const SimdDVec3 dir = (len > 1.0e-12) ? (p / len) : SimdDVec3::unit_y();
		const double r_surf = st->sample_radius(dir);
		return accept_sd(len - r_surf, dir * r_surf, st->sample_normal(dir), SubShapeId::empty(), kInvalidIndex);
	}
	case ShapeKind::Scaled: return eval_point_sdf_scaled_d(rec->decorator.child, shapes, p, max_d, SimdDVec3::from_vec3f(rec->decorator.scale), for_overlap, want_deepest, out, depth + 1u);
	case ShapeKind::Transformed: {
		const SimdDVec3 t = SimdDVec3::from_vec3f(rec->decorator.translation); const DQuat q = DQuat::from_quat_f32(rec->decorator.rotation);
		if (!eval_point_sdf_shape_d(rec->decorator.child, shapes, q.inv_rotate(p - t), max_d, for_overlap, want_deepest, out, depth + 1u)) return false;
		out.point = q.rotate(out.point) + t; out.normal = q.rotate(out.normal); return true;
	}
	case ShapeKind::OffsetCom: {
		const SimdDVec3 off = SimdDVec3::from_vec3f(rec->decorator.com_offset);
		if (!eval_point_sdf_shape_d(rec->decorator.child, shapes, p + off, max_d, for_overlap, want_deepest, out, depth + 1u)) return false;
		out.point = out.point - off; return true;
	}
	case ShapeKind::Compound: {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr || comp->empty()) return false;
		const double r = std::min(max_d, 1.0e20);
		bool found = false;
		double best_d = max_d;
		comp->query_aabb(LocalBounds{(p - SimdDVec3::splat(r)).to_vec3f(), (p + SimdDVec3::splat(r)).to_vec3f()}, [&](uint32_t idx) noexcept {
			if (!comp->is_child_enabled(idx)) return true;
			const geom::CompoundChild &ch = comp->child(idx);
			const SimdDVec3 pos = SimdDVec3::from_vec3f(ch.pos); const DQuat rot = DQuat::from_quat_f32(ch.rot);
			LocalQueryHit ch_hit;
			const double child_max = for_overlap ? max_d : best_d;
			if (!eval_point_sdf_scaled_d(ch.shape, shapes, rot.inv_rotate(p - pos), child_max, SimdDVec3::from_vec3f(ch.scale), for_overlap, want_deepest, ch_hit, depth + 1u)) return true;
			const SimdDVec3 pt_p = rot.rotate(ch_hit.point) + pos;
			const double metric = for_overlap ? ch_hit.t : (p - pt_p).length();
			if (for_overlap ? (!found || metric > out.t) : (metric <= best_d)) {
				found = true; best_d = metric;
				out = LocalQueryHit{true, metric, comp->encode_child_sub_shape(idx, ch_hit.sub_shape), (ch_hit.material_id != kInvalidIndex) ? ch_hit.material_id : ch.material_id, pt_p, rot.rotate(ch_hit.normal).normalized_or(SimdDVec3::unit_y())};
				if (for_overlap && !want_deepest) return false;
			}
			return true;
		});
		return found;
	}
	default: return false;
	}
}

[[nodiscard]] LocalQueryHit closest_point_shape_d(ShapeHandle h, const ShapeStore &shapes, SimdDVec3 p, double max_dist) noexcept {
	LocalQueryHit out;
	(void)eval_point_sdf_shape_d(h, shapes, p, max_dist, false, true, out);
	return out;
}

[[nodiscard]] bool sphere_overlap_shape_d(
	ShapeHandle h, const ShapeStore &shapes, SimdDVec3 center, double radius, LocalQueryHit &out, bool want_deepest) noexcept {
	return eval_point_sdf_shape_d(h, shapes, center, radius, true, want_deepest, out);
}

[[nodiscard]] bool capsule_overlap_shape_d(
	ShapeHandle h, const ShapeStore &shapes, SimdDVec3 la, SimdDVec3 lb, double radius,
	LocalQueryHit &out, uint32_t depth = 0u) noexcept;

[[nodiscard]] bool capsule_overlap_scaled_d(
	ShapeHandle child, const ShapeStore &shapes, SimdDVec3 la, SimdDVec3 lb, double radius,
	SimdDVec3 s, LocalQueryHit &out, uint32_t depth) noexcept {
	if (!has_valid_scale(s)) return false;
	if (is_uniform_scale(s)) {
		const double abs_s = std::abs(s.x());
		if (!capsule_overlap_shape_d(child, shapes, la / s, lb / s, radius / abs_s, out, depth)) return false;
		out.point = out.point * s; out.normal = (out.normal / s).normalized_or(out.normal); out.t *= abs_s;
		return true;
	}
	const ShapeRecord *cr = shapes.find(child);
	if (cr != nullptr && cr->kind >= ShapeKind::Sphere && cr->kind <= ShapeKind::ConvexHull && cr->kind != ShapeKind::Plane) {
		const ScaledConvexSupport sup{(cr->kind == ShapeKind::ConvexHull) ? nullptr : &cr->primitive,
			(cr->kind == ShapeKind::ConvexHull) ? shapes.hull(cr->payload_index) : nullptr, s.to_vec3f()};
		if (cr->kind == ShapeKind::ConvexHull && (sup.hull == nullptr || !sup.hull->valid())) return false;
		return overlap_cap_support(la, lb, radius, sup.as_support(), (cr->kind == ShapeKind::ConvexHull) ? SubShapeId{0u} : SubShapeId::empty(), kInvalidIndex, out);
	}
	const double min_s = std::min(std::abs(s.x()), std::min(std::abs(s.y()), std::abs(s.z())));
	if (!capsule_overlap_shape_d(child, shapes, la / s, lb / s, radius / min_s, out, depth)) return false;
	out.point = out.point * s; out.normal = (out.normal / s).normalized_or(out.normal); out.t *= min_s;
	return true;
}

[[nodiscard]] bool capsule_overlap_shape_d(
	ShapeHandle h, const ShapeStore &shapes, SimdDVec3 la, SimdDVec3 lb, double radius,
	LocalQueryHit &out, uint32_t depth) noexcept {
	if (depth >= kMaxShapeDepth || radius < 0.0) return false;
	const SimdDVec3 ab = lb - la;
	if (ab.length_sq() <= 1.0e-18) return eval_point_sdf_shape_d(h, shapes, (la + lb) * 0.5, radius, true, true, out, depth);
	const ShapeRecord *rec = shapes.find(h);
	if (rec == nullptr || rec->kind == ShapeKind::Empty) return false;
	const SimdDVec3 r_v = SimdDVec3::splat(radius);
	const LocalBounds cap_bounds{(SimdDVec3::min(la, lb) - r_v).to_vec3f(), (SimdDVec3::max(la, lb) + r_v).to_vec3f()};
	const bool is_deco = rec->kind == ShapeKind::Scaled || rec->kind == ShapeKind::Transformed || rec->kind == ShapeKind::OffsetCom;
	if (!is_deco && rec->kind != ShapeKind::Plane && !is_unbounded_solid_sdf(shapes, *rec) && !rec->local_bounds.overlaps(cap_bounds)) return false;

	switch (rec->kind) {
	case ShapeKind::Sphere: {
		const double t = std::clamp(-SimdDVec3::dot(la, ab) / ab.length_sq(), 0.0, 1.0);
		return eval_point_sdf_shape_d(h, shapes, la + ab * t, radius, true, true, out, depth);
	}
	case ShapeKind::Plane: {
		const SimdDVec3 n = SimdDVec3::from_vec3f(rec->primitive.data.plane.normal).normalized_or(SimdDVec3::unit_y());
		const double c = static_cast<double>(rec->primitive.data.plane.constant);
		const double sda = SimdDVec3::dot(n, la) + c, sdb = SimdDVec3::dot(n, lb) + c;
		const double sd = std::min(sda, sdb);
		if (sd > radius) return false;
		out = LocalQueryHit{true, radius - sd, SubShapeId::empty(), kInvalidIndex, ((sda <= sdb) ? la : lb) - n * sd, n};
		return true;
	}
	case ShapeKind::Capsule: {
		const float hh = std::max(0.0f, rec->primitive.data.capsule.half_height), rb = std::max(0.0f, rec->primitive.data.capsule.radius);
		float s = 0.0f, t = 0.0f; SimdVec3 ca, cb;
		geom::closest_points_segment_segment(la.to_vec3f(), lb.to_vec3f(), SimdVec3(0.0f, -hh, 0.0f), SimdVec3(0.0f, hh, 0.0f), s, t, ca, cb);
		const SimdVec3 diff = ca - cb; const float dist = diff.length(); const double sd = static_cast<double>(dist - rb);
		if (sd > radius) return false;
		const SimdVec3 n = (dist > 1.0e-6f) ? (diff / dist) : SimdVec3::unit_x();
		out = LocalQueryHit{true, radius - sd, SubShapeId::empty(), kInvalidIndex, SimdDVec3::from_vec3f(cb + n * rb), SimdDVec3::from_vec3f(n)};
		return true;
	}
	case ShapeKind::Box: case ShapeKind::TaperedCapsule: case ShapeKind::Cylinder: case ShapeKind::TaperedCylinder: case ShapeKind::Triangle: {
		const ScaledConvexSupport sup{&rec->primitive, nullptr, SimdVec3::splat(1.0f)};
		return overlap_cap_support(la, lb, radius, sup.as_support(), SubShapeId::empty(), kInvalidIndex, out);
	}
	case ShapeKind::ConvexHull: {
		const ConvexHull *hull = shapes.hull(rec->payload_index);
		if (hull == nullptr || !hull->valid()) return false;
		const ScaledConvexSupport sup{nullptr, hull, SimdVec3::splat(1.0f)};
		return overlap_cap_support(la, lb, radius, sup.as_support(), SubShapeId{0u}, kInvalidIndex, out);
	}
	case ShapeKind::TriangleMesh: case ShapeKind::HeightField: {
		bool found = false;
		auto test_tri = [&](SimdVec3 v0, SimdVec3 v1, SimdVec3 v2, SubShapeId sub_id, MaterialId mat_id) noexcept {
			const ConvexPrimitive tp = ConvexPrimitive::make_triangle(v0, v1, v2);
			const ScaledConvexSupport sup{&tp, nullptr, SimdVec3::splat(1.0f)};
			LocalQueryHit htri;
			if (overlap_cap_support(la, lb, radius, sup.as_support(), sub_id, mat_id, htri) && (!found || htri.t > out.t)) { found = true; out = htri; }
		};
		if (rec->kind == ShapeKind::TriangleMesh) {
			const geom::TriangleMesh *mesh = shapes.mesh(rec->payload_index);
			if (mesh == nullptr || !mesh->valid()) return false;
			const auto verts = mesh->vertices();
			mesh->query_aabb(cap_bounds, [&](SubShapeId id) noexcept { const auto &t = mesh->get_triangle(id); test_tri(verts[t.i0], verts[t.i1], verts[t.i2], id, t.material_id); });
		} else {
			const geom::HeightFieldGrid *hf = shapes.heightfield(rec->payload_index);
			if (hf == nullptr || !hf->is_initialized()) return false;
			hf->query_aabb_triangles(cap_bounds, test_tri);
		}
		return found;
	}
	case ShapeKind::SdfVolume: {
		const geom::SdfVolume *sdf = shapes.sdf(rec->payload_index);
		if (sdf == nullptr || !sdf->is_initialized()) return false;
		const int steps = std::clamp(static_cast<int>(std::ceil(ab.length() / std::max(0.5 * static_cast<double>(sdf->voxel_size()), 1.0e-4))), 1, 64);
		double best_sd = radius + 1.0;
		for (int i = 0; i <= steps; ++i) {
			const SimdDVec3 q = la + ab * (static_cast<double>(i) / static_cast<double>(steps));
			const geom::SdfSample s = sdf->sample_sdf(q.to_vec3f());
			if (s.valid && static_cast<double>(s.distance) <= radius && static_cast<double>(s.distance) < best_sd) {
				best_sd = static_cast<double>(s.distance);
				const SimdDVec3 n = SimdDVec3::from_vec3f(s.normal).normalized_or(SimdDVec3::unit_y());
				out = LocalQueryHit{true, radius - best_sd, geom::SdfVolume::encode_brick_sub_shape_id(sdf->world_to_brick(q.to_vec3f())), sdf->default_material(), q - n * best_sd, n};
			}
		}
		return best_sd <= radius;
	}
	case ShapeKind::SphericalTerrain: {
		const geom::SphericalHeightField *st = shapes.spherical_terrain(rec->payload_index);
		if (st == nullptr || !st->is_initialized()) return false;
		const double t_mid = std::clamp(-SimdDVec3::dot(la, ab) / ab.length_sq(), 0.0, 1.0);
		const SimdDVec3 pts[3] = {la, lb, la + ab * t_mid};
		bool found = false;
		for (const SimdDVec3 &p : pts) {
			if (const auto c = st->collide_sphere(p, radius); c.hit && (!found || c.penetration > out.t)) {
				found = true; out = LocalQueryHit{true, c.penetration, SubShapeId::empty(), kInvalidIndex, c.point, c.normal};
			}
		}
		return found;
	}
	case ShapeKind::Scaled: return capsule_overlap_scaled_d(rec->decorator.child, shapes, la, lb, radius, SimdDVec3::from_vec3f(rec->decorator.scale), out, depth + 1u);
	case ShapeKind::Transformed: {
		const SimdDVec3 t = SimdDVec3::from_vec3f(rec->decorator.translation); const DQuat q = DQuat::from_quat_f32(rec->decorator.rotation);
		if (!capsule_overlap_shape_d(rec->decorator.child, shapes, q.inv_rotate(la - t), q.inv_rotate(lb - t), radius, out, depth + 1u)) return false;
		out.point = q.rotate(out.point) + t; out.normal = q.rotate(out.normal); return true;
	}
	case ShapeKind::OffsetCom: {
		const SimdDVec3 off = SimdDVec3::from_vec3f(rec->decorator.com_offset);
		if (!capsule_overlap_shape_d(rec->decorator.child, shapes, la + off, lb + off, radius, out, depth + 1u)) return false;
		out.point = out.point - off; return true;
	}
	case ShapeKind::Compound: {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr || comp->empty()) return false;
		bool found = false;
		comp->query_aabb(cap_bounds, [&](uint32_t idx) noexcept {
			if (!comp->is_child_enabled(idx)) return;
			const geom::CompoundChild &ch = comp->child(idx);
			const SimdDVec3 pos = SimdDVec3::from_vec3f(ch.pos); const DQuat rot = DQuat::from_quat_f32(ch.rot); LocalQueryHit ch_hit;
			if (!capsule_overlap_scaled_d(ch.shape, shapes, rot.inv_rotate(la - pos), rot.inv_rotate(lb - pos), radius, SimdDVec3::from_vec3f(ch.scale), ch_hit, depth + 1u)) return;
			ch_hit.point = rot.rotate(ch_hit.point) + pos; ch_hit.normal = rot.rotate(ch_hit.normal).normalized_or(ch_hit.normal);
			ch_hit.sub_shape = comp->encode_child_sub_shape(idx, ch_hit.sub_shape); if (ch_hit.material_id == kInvalidIndex && ch.material_id != kInvalidIndex) ch_hit.material_id = ch.material_id;
			if (!found || ch_hit.t > out.t) { found = true; out = ch_hit; }
		});
		return found;
	}
	default: return false;
	}
}

[[nodiscard]] DetailedOverlapHit to_overlap_hit(
	uint32_t slot, const BodyStore &bodies, const SpacePos &ref_pos, const DQuat &body_rot, const LocalQueryHit &lh) noexcept {
	return DetailedOverlapHit{bodies.handle_at_slot(slot), lh.sub_shape,
		(lh.material_id != kInvalidIndex) ? lh.material_id : bodies.materials()[slot],
		ref_pos.translated(body_rot.rotate(lh.point)),
		body_rot.rotate(lh.normal).normalized_or(SimdDVec3::unit_y()).to_vec3f(),
		static_cast<float>(std::max(0.0, lh.t))};
}

[[nodiscard]] SpaceRayHit to_space_hit(
	uint32_t slot, const BodyStore &bodies, const SpacePos &ref_pos, const DQuat &body_rot, const LocalQueryHit &lh) noexcept {
	return SpaceRayHit{true, lh.t, bodies.handle_at_slot(slot), slot, lh.sub_shape,
		(lh.material_id != kInvalidIndex) ? lh.material_id : bodies.materials()[slot],
		ref_pos.translated(body_rot.rotate(lh.point)),
		body_rot.rotate(lh.normal).normalized_or(SimdDVec3::unit_y()).to_vec3f()};
}

} // namespace

bool QueryEngine::passes_filter(uint32_t slot, const QueryFilter &filter, const BodyStore &bodies) noexcept {
	if (slot >= bodies.size() || (filter.ignore_body.is_valid() && bodies.handle_at_slot(slot) == filter.ignore_body)) return false;
	if (!filter.include_sensors && bodies.is_sensor_flags()[slot] != 0u) return false;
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
	SpaceRayHit best; best.t = ray.max_t;
	if (ray.max_t < 0.0 || ray.direction.length_sq() <= kDirEps) return best;
	for_each_candidate(bodies, candidates, [&](uint32_t slot) noexcept {
		if (!passes_filter(slot, filter, bodies)) return;
		const SpacePos bpos = bodies.positions()[slot]; const DQuat brot = bodies.rotations()[slot];
		const LocalQueryHit lh = ray_cast_shape_d(bodies.shapes()[slot], shapes, brot.inv_rotate(ray.origin - bpos), brot.inv_rotate(ray.direction), best.t, 0u, filter.cull_backfaces);
		if (lh.hit && (!best.hit ? lh.t <= best.t : lh.t < best.t)) { best = to_space_hit(slot, bodies, bpos, brot, lh); best.point = ray.origin.translated(ray.direction * lh.t); }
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
		const SpacePos bpos = bodies.positions()[slot]; const DQuat brot = bodies.rotations()[slot];
		const LocalQueryHit lh = ray_cast_shape_d(bodies.shapes()[slot], shapes, brot.inv_rotate(ray.origin - bpos), brot.inv_rotate(ray.direction), ray.max_t, 0u, filter.cull_backfaces);
		if (lh.hit) { SpaceRayHit hit = to_space_hit(slot, bodies, bpos, brot, lh); hit.point = ray.origin.translated(ray.direction * lh.t); (void)out_hits.try_push_back(hit); }
	});
	std::sort(out_hits.begin(), out_hits.end(), [](const SpaceRayHit &a, const SpaceRayHit &b) noexcept { return (a.t != b.t) ? (a.t < b.t) : (a.body_slot < b.body_slot); });
}

SpaceRayHit QueryEngine::shape_ray_cast(
	ShapeHandle shape, const SpacePos &pos, const DQuat &rot,
	const SpaceRay &ray, bool cull_backfaces, const ShapeStore &shapes) noexcept {
	SpaceRayHit out; out.t = ray.max_t;
	if (!(ray.max_t >= 0.0) || ray.direction.length_sq() <= kDirEps || !pos.is_finite() || !rot.is_finite() || !ray.origin.is_finite() || !ray.direction.is_finite()) return out;
	const LocalQueryHit lh = ray_cast_shape_d(shape, shapes, rot.inv_rotate(ray.origin - pos), rot.inv_rotate(ray.direction), ray.max_t, 0u, cull_backfaces);
	if (!lh.hit) return out;
	return SpaceRayHit{true, lh.t, BodyHandle::invalid(), kInvalidIndex, lh.sub_shape,
		(lh.material_id != kInvalidIndex) ? lh.material_id : kDefaultMaterialId,
		pos.translated(rot.rotate(lh.point)), rot.rotate(lh.normal).normalized_or(SimdDVec3::unit_y()).to_vec3f()};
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

static void run_overlap_sphere(
	const SpacePos &center, double radius, const QueryFilter &filter, const BodyStore &bodies,
	const ShapeStore &shapes, std::span<const uint32_t> cands, const CandidateSource *bp,
	core::AlignedBuffer<uint32_t> *out_slots, core::AlignedBuffer<DetailedOverlapHit> *out_hits) noexcept {
	if (out_slots) out_slots->clear(); if (out_hits) out_hits->clear();
	if (radius < 0.0) return;
	for_each_target(bodies, cands, bp, SpaceBounds::from_center_extents(center, SimdDVec3::splat(radius)), filter, [&](uint32_t slot) noexcept {
		const SpacePos bpos = bodies.positions()[slot]; const DQuat brot = bodies.rotations()[slot]; LocalQueryHit lh;
		if (!sphere_overlap_shape_d(bodies.shapes()[slot], shapes, brot.inv_rotate(center - bpos), radius, lh, out_hits != nullptr)) return;
		if (out_slots) (void)out_slots->try_push_back(slot);
		if (out_hits) (void)out_hits->try_push_back(to_overlap_hit(slot, bodies, bpos, brot, lh));
	});
}
static void run_overlap_capsule(
	const SpacePos &a, const SpacePos &b, double radius, const QueryFilter &filter, const BodyStore &bodies,
	const ShapeStore &shapes, std::span<const uint32_t> cands, const CandidateSource *bp, core::AlignedBuffer<DetailedOverlapHit> &out_hits) noexcept {
	out_hits.clear();
	if (radius < 0.0) return;
	const SimdDVec3 half = (b - a) * 0.5;
	for_each_target(bodies, cands, bp, SpaceBounds::from_center_extents(a.translated(half), half.abs() + SimdDVec3::splat(radius)), filter, [&](uint32_t slot) noexcept {
		const SpacePos bpos = bodies.positions()[slot]; const DQuat brot = bodies.rotations()[slot]; LocalQueryHit lh;
		if (capsule_overlap_shape_d(bodies.shapes()[slot], shapes, brot.inv_rotate(a - bpos), brot.inv_rotate(b - bpos), radius, lh)) (void)out_hits.try_push_back(to_overlap_hit(slot, bodies, bpos, brot, lh));
	});
}
static SpaceRayHit run_closest_point(
	const SpacePos &point, double max_dist, const QueryFilter &filter, const BodyStore &bodies,
	const ShapeStore &shapes, std::span<const uint32_t> cands, const CandidateSource *bp) noexcept {
	SpaceRayHit best; best.t = max_dist;
	if (max_dist < 0.0) return best;
	for_each_target(bodies, cands, bp, SpaceBounds::from_center_extents(point, SimdDVec3::splat(max_dist)), filter, [&](uint32_t slot) noexcept {
		const SpacePos bpos = bodies.positions()[slot]; const DQuat brot = bodies.rotations()[slot];
		const LocalQueryHit lh = closest_point_shape_d(bodies.shapes()[slot], shapes, brot.inv_rotate(point - bpos), best.t);
		if (lh.hit && (!best.hit ? lh.t <= best.t : lh.t < best.t)) best = to_space_hit(slot, bodies, bpos, brot, lh);
	});
	return best;
}

void QueryEngine::overlap_sphere(const SpacePos &center, double radius, const QueryFilter &filter, const BodyStore &bodies, const ShapeStore &shapes, std::span<const uint32_t> candidates, core::AlignedBuffer<uint32_t> &out_slots) noexcept { run_overlap_sphere(center, radius, filter, bodies, shapes, candidates, nullptr, &out_slots, nullptr); }
void QueryEngine::overlap_sphere(const SpacePos &center, double radius, const QueryFilter &filter, const BodyStore &bodies, const ShapeStore &shapes, const CandidateSource &broadphase, core::AlignedBuffer<uint32_t> &out_slots) noexcept { run_overlap_sphere(center, radius, filter, bodies, shapes, {}, &broadphase, &out_slots, nullptr); }
void QueryEngine::overlap_sphere_detailed(const SpacePos &center, double radius, const QueryFilter &filter, const BodyStore &bodies, const ShapeStore &shapes, std::span<const uint32_t> candidates, core::AlignedBuffer<DetailedOverlapHit> &out_hits) noexcept { run_overlap_sphere(center, radius, filter, bodies, shapes, candidates, nullptr, nullptr, &out_hits); }
void QueryEngine::overlap_sphere_detailed(const SpacePos &center, double radius, const QueryFilter &filter, const BodyStore &bodies, const ShapeStore &shapes, const CandidateSource &broadphase, core::AlignedBuffer<DetailedOverlapHit> &out_hits) noexcept { run_overlap_sphere(center, radius, filter, bodies, shapes, {}, &broadphase, nullptr, &out_hits); }
void QueryEngine::overlap_capsule(const SpacePos &a, const SpacePos &b, double radius, const QueryFilter &filter, const BodyStore &bodies, const ShapeStore &shapes, std::span<const uint32_t> candidates, core::AlignedBuffer<DetailedOverlapHit> &out_hits) noexcept { run_overlap_capsule(a, b, radius, filter, bodies, shapes, candidates, nullptr, out_hits); }
void QueryEngine::overlap_capsule(const SpacePos &a, const SpacePos &b, double radius, const QueryFilter &filter, const BodyStore &bodies, const ShapeStore &shapes, const CandidateSource &broadphase, core::AlignedBuffer<DetailedOverlapHit> &out_hits) noexcept { run_overlap_capsule(a, b, radius, filter, bodies, shapes, {}, &broadphase, out_hits); }
SpaceRayHit QueryEngine::closest_point(const SpacePos &point, double max_dist, const QueryFilter &filter, const BodyStore &bodies, const ShapeStore &shapes, std::span<const uint32_t> candidates) noexcept { return run_closest_point(point, max_dist, filter, bodies, shapes, candidates, nullptr); }
SpaceRayHit QueryEngine::closest_point(const SpacePos &point, double max_dist, const QueryFilter &filter, const BodyStore &bodies, const ShapeStore &shapes, const CandidateSource &broadphase) noexcept { return run_closest_point(point, max_dist, filter, bodies, shapes, {}, &broadphase); }

ClosestPointHit QueryEngine::closest_point_closest(
	const SpacePos &probe, double max_radius, const QueryFilter &filter,
	const BodyStore &bodies, const ShapeStore &shapes, std::span<const uint32_t> candidates) noexcept {
	const SpaceRayHit rh = closest_point(probe, max_radius, filter, bodies, shapes, candidates);
	return rh.hit ? ClosestPointHit{true, rh.body, rh.sub_shape, rh.material_id, rh.point, rh.normal, rh.t} : ClosestPointHit{};
}

} // namespace boil::spatial

// Boil Physics Engine — Layer 4 Pairwise Shape Signed-Distance & Overlap Queries (GJK/EPA)
// SPDX-License-Identifier: MIT

#include "L4_spatial/query_engine.hpp"

#include "L2_geometry/gjk_epa.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace boil::spatial {
namespace {

constexpr uint32_t kMaxShapeDepth = 16u;
constexpr double kScaleEps = 1.0e-12;
constexpr double kDetEps = 1.0e-24;
constexpr double kFloatBoundClamp = 1.0e28;
constexpr double kMaxFiniteBoundCoord = 1.0e14;

using geom::ConvexHull;
using geom::ConvexPrimitive;
using geom::EpaResult;
using geom::GjkResult;
using geom::LocalBounds;
using geom::ShapeKind;
using geom::ShapeRecord;
using geom::ShapeStore;
using geom::SupportFn;
using geom::TriangleMesh;
using math::DQuat;
using math::SimdDVec3;
using math::SimdVec3;
using matter::SpacePos;

struct Affine3d {
	SimdDVec3 c[3] = {SimdDVec3::unit_x(), SimdDVec3::unit_y(), SimdDVec3::unit_z()};
	SimdDVec3 t = SimdDVec3::zero();

	[[nodiscard]] static Affine3d from_rot_pos(const DQuat &q, SimdDVec3 pos) noexcept {
		return Affine3d{
			{q.rotate(SimdDVec3::unit_x()), q.rotate(SimdDVec3::unit_y()), q.rotate(SimdDVec3::unit_z())},
			pos};
	}

	[[nodiscard]] static Affine3d from_translation(SimdDVec3 pos) noexcept {
		return Affine3d{{SimdDVec3::unit_x(), SimdDVec3::unit_y(), SimdDVec3::unit_z()}, pos};
	}

	[[nodiscard]] SimdDVec3 transform_dir(SimdDVec3 d) const noexcept {
		return c[0] * d.x() + c[1] * d.y() + c[2] * d.z();
	}

	[[nodiscard]] SimdDVec3 transform_point(SimdDVec3 p) const noexcept {
		return t + transform_dir(p);
	}

	[[nodiscard]] SimdDVec3 transform_dir_transpose(SimdDVec3 d) const noexcept {
		return SimdDVec3(SimdDVec3::dot(c[0], d), SimdDVec3::dot(c[1], d), SimdDVec3::dot(c[2], d));
	}

	[[nodiscard]] Affine3d compose_scale(SimdDVec3 s) const noexcept {
		return Affine3d{{c[0] * s.x(), c[1] * s.y(), c[2] * s.z()}, t};
	}

	[[nodiscard]] Affine3d compose_rigid(const DQuat &q, SimdDVec3 pos) const noexcept {
		return Affine3d{
			{transform_dir(q.rotate(SimdDVec3::unit_x())),
			 transform_dir(q.rotate(SimdDVec3::unit_y())),
			 transform_dir(q.rotate(SimdDVec3::unit_z()))},
			transform_point(pos)};
	}

	[[nodiscard]] Affine3d compose_offset(SimdDVec3 off) const noexcept {
		return Affine3d{{c[0], c[1], c[2]}, t - transform_dir(off)};
	}

	[[nodiscard]] Affine3d shifted(SimdDVec3 origin_offset) const noexcept {
		return Affine3d{{c[0], c[1], c[2]}, t - origin_offset};
	}

	[[nodiscard]] bool invert(Affine3d &out) const noexcept {
		const SimdDVec3 r0 = SimdDVec3::cross(c[1], c[2]);
		const SimdDVec3 r1 = SimdDVec3::cross(c[2], c[0]);
		const SimdDVec3 r2 = SimdDVec3::cross(c[0], c[1]);
		const double det = SimdDVec3::dot(c[0], r0);
		if (!std::isfinite(det) || std::abs(det) <= kDetEps) {
			return false;
		}
		const double inv_det = 1.0 / det;
		out.c[0] = SimdDVec3(r0.x(), r1.x(), r2.x()) * inv_det;
		out.c[1] = SimdDVec3(r0.y(), r1.y(), r2.y()) * inv_det;
		out.c[2] = SimdDVec3(r0.z(), r1.z(), r2.z()) * inv_det;
		out.t = -out.transform_dir(t);
		return out.c[0].is_finite() && out.c[1].is_finite() && out.c[2].is_finite() && out.t.is_finite();
	}

	[[nodiscard]] SimdDVec3 transform_normal(SimdDVec3 n_local) const noexcept {
		const SimdDVec3 r0 = SimdDVec3::cross(c[1], c[2]);
		const SimdDVec3 r1 = SimdDVec3::cross(c[2], c[0]);
		const SimdDVec3 r2 = SimdDVec3::cross(c[0], c[1]);
		const double det = SimdDVec3::dot(c[0], r0);
		if (!std::isfinite(det) || std::abs(det) <= kDetEps) {
			return SimdDVec3::unit_y();
		}
		const double sign = (det >= 0.0) ? 1.0 : -1.0;
		return ((r0 * n_local.x() + r1 * n_local.y() + r2 * n_local.z()) * sign).normalized_or(SimdDVec3::unit_y());
	}
};

struct WorldAabb {
	SimdDVec3 center = SimdDVec3::zero();
	SimdDVec3 half_extents = SimdDVec3::splat(-1.0);
	bool unbounded = false;

	[[nodiscard]] bool is_valid() const noexcept {
		return unbounded || (half_extents.x() >= 0.0 && half_extents.y() >= 0.0 && half_extents.z() >= 0.0);
	}
};

[[nodiscard]] bool is_valid_scale(SimdDVec3 s) noexcept {
	return s.is_finite() &&
	       std::abs(s.x()) > kScaleEps &&
	       std::abs(s.y()) > kScaleEps &&
	       std::abs(s.z()) > kScaleEps;
}

[[nodiscard]] bool is_convex_primitive_kind(ShapeKind k) noexcept {
	return k >= ShapeKind::Sphere && k <= ShapeKind::Triangle;
}

[[nodiscard]] bool is_convex_leaf_kind(ShapeKind k) noexcept {
	return is_convex_primitive_kind(k) || k == ShapeKind::ConvexHull;
}

[[nodiscard]] bool is_finite_local_bounds(const LocalBounds &lb) noexcept {
	if (!lb.is_valid()) {
		return false;
	}
	const SimdVec3 amax = SimdVec3::max(lb.min.abs(), lb.max.abs());
	return amax.is_finite() &&
	       static_cast<double>(amax.x()) < kMaxFiniteBoundCoord &&
	       static_cast<double>(amax.y()) < kMaxFiniteBoundCoord &&
	       static_cast<double>(amax.z()) < kMaxFiniteBoundCoord;
}

[[nodiscard]] bool shape_is_unbounded(ShapeHandle h, const ShapeStore &shapes, uint32_t depth = 0u) noexcept {
	if (depth >= kMaxShapeDepth) {
		return false;
	}
	const ShapeRecord *rec = shapes.find(h);
	if (rec == nullptr || rec->kind == ShapeKind::Empty) {
		return false;
	}
	if (rec->kind == ShapeKind::Plane) {
		return true;
	}
	if (rec->kind == ShapeKind::Scaled || rec->kind == ShapeKind::Transformed || rec->kind == ShapeKind::OffsetCom) {
		return shape_is_unbounded(rec->decorator.child, shapes, depth + 1u);
	}
	if (rec->kind == ShapeKind::Compound) {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr) {
			return false;
		}
		const uint32_t n = comp->child_count();
		for (uint32_t i = 0u; i < n; ++i) {
			if (comp->is_child_enabled(i) && shape_is_unbounded(comp->child(i).shape, shapes, depth + 1u)) {
				return true;
			}
		}
		return false;
	}
	return !is_finite_local_bounds(rec->local_bounds);
}

[[nodiscard]] WorldAabb make_world_aabb(const LocalBounds &lb, const Affine3d &xf, bool unbounded) noexcept {
	WorldAabb out;
	if (unbounded) {
		out.unbounded = true;
		return out;
	}
	if (!lb.is_valid()) {
		return out;
	}
	const SimdDVec3 lc = SimdDVec3::from_vec3f(lb.center());
	const SimdDVec3 he = SimdDVec3::from_vec3f(lb.half_extents());
	out.center = xf.transform_point(lc);
	out.half_extents = xf.c[0].abs() * he.x() + xf.c[1].abs() * he.y() + xf.c[2].abs() * he.z();
	return out;
}

[[nodiscard]] WorldAabb make_triangle_world_aabb(SimdDVec3 v0, SimdDVec3 v1, SimdDVec3 v2) noexcept {
	const SimdDVec3 lo = SimdDVec3::min(SimdDVec3::min(v0, v1), v2);
	const SimdDVec3 hi = SimdDVec3::max(SimdDVec3::max(v0, v1), v2);
	WorldAabb out;
	out.center = (lo + hi) * 0.5;
	out.half_extents = (hi - lo) * 0.5;
	return out;
}

[[nodiscard]] double aabb_gap_lower_bound(const WorldAabb &a, const WorldAabb &b) noexcept {
	if (a.unbounded || b.unbounded) {
		return 0.0;
	}
	if (!a.is_valid() || !b.is_valid()) {
		return 1.0e60;
	}
	const SimdDVec3 d = (a.center - b.center).abs() - (a.half_extents + b.half_extents);
	return SimdDVec3::max(d, SimdDVec3::zero()).length();
}

[[nodiscard]] LocalBounds world_aabb_to_local_bounds(const WorldAabb &wb, const Affine3d &inv_xf, double pad) noexcept {
	const double safe_pad = std::clamp(pad, 0.0, 1.0e24);
	const SimdDVec3 he_pad = wb.half_extents + SimdDVec3::splat(safe_pad);
	const SimdDVec3 lc = inv_xf.transform_point(wb.center);
	const SimdDVec3 lhe = inv_xf.c[0].abs() * he_pad.x() + inv_xf.c[1].abs() * he_pad.y() + inv_xf.c[2].abs() * he_pad.z();
	const SimdDVec3 max_abs = SimdDVec3::max(lc.abs(), lhe);
	const double eps = std::max(1.0e-5, 1.0e-5 * std::max({max_abs.x(), max_abs.y(), max_abs.z()}));
	const SimdDVec3 cap_lo = SimdDVec3::splat(-kFloatBoundClamp);
	const SimdDVec3 cap_hi = SimdDVec3::splat(kFloatBoundClamp);
	const SimdDVec3 lo = SimdDVec3::clamp(lc - lhe - SimdDVec3::splat(eps), cap_lo, cap_hi);
	const SimdDVec3 hi = SimdDVec3::clamp(lc + lhe + SimdDVec3::splat(eps), cap_lo, cap_hi);
	return LocalBounds{lo.to_vec3f(), hi.to_vec3f()};
}

struct CompoundPath {
	const geom::CompoundLayout *layouts[kMaxShapeDepth] = {};
	uint32_t indices[kMaxShapeDepth] = {};
	uint32_t depth = 0u;

	[[nodiscard]] SubShapeId encode(SubShapeId leaf) const noexcept {
		SubShapeId id = leaf;
		for (int i = static_cast<int>(depth) - 1; i >= 0; --i) {
			id = layouts[i]->encode_child_sub_shape(indices[i], id);
		}
		return id;
	}
};

struct ShapeNode {
	ShapeHandle handle = ShapeHandle::invalid();
	const ShapeRecord *rec = nullptr;
	Affine3d xf{};
	CompoundPath path{};
	MaterialId material = kInvalidIndex;
	uint32_t depth = 0u;
	bool unbounded = false;
};

struct AffineSupport {
	const ConvexPrimitive *prim = nullptr;
	const ConvexHull *hull = nullptr;
	Affine3d xf_shifted{};

	[[nodiscard]] static SimdVec3 eval(const void *ctx, SimdVec3 dir_f) noexcept {
		const auto *s = static_cast<const AffineSupport *>(ctx);
		const SimdDVec3 ld = s->xf_shifted.transform_dir_transpose(SimdDVec3::from_vec3f(dir_f));
		const SimdVec3 ld_f = ld.normalized_or(SimdDVec3::unit_x(), 1.0e-30).to_vec3f();
		const SimdVec3 lp_f = (s->hull != nullptr)
			? s->hull->support_point(ld_f)
			: geom::support_point(*s->prim, ld_f);
		return s->xf_shifted.transform_point(SimdDVec3::from_vec3f(lp_f)).to_vec3f();
	}

	[[nodiscard]] SupportFn as_support() const noexcept {
		return SupportFn{this, &AffineSupport::eval};
	}
};

struct DistanceContext {
	const ShapeStore *shapes = nullptr;
	SpacePos origin_a = SpacePos::origin();
	double max_distance = 0.0;
	ShapeDistanceHit best{};

	[[nodiscard]] double current_prune_limit() const noexcept {
		const double raw = best.valid ? std::max(0.0, std::min(max_distance, best.signed_distance)) : max_distance;
		return raw + 1.0e-6 * (1.0 + std::abs(raw));
	}

	void try_update(
		bool overlapping,
		double signed_distance,
		SimdDVec3 pt_a_rel,
		SimdDVec3 pt_b_rel,
		SimdVec3 normal_ab,
		SubShapeId sub_a,
		SubShapeId sub_b,
		MaterialId mat_a,
		MaterialId mat_b,
		bool swap_out) noexcept {
		if (!std::isfinite(signed_distance) || signed_distance > max_distance) {
			return;
		}
		const bool strictly_better = !best.valid ||
			signed_distance < best.signed_distance ||
			(signed_distance == best.signed_distance && overlapping && !best.overlapping);
		if (!strictly_better) {
			return;
		}
		best.valid = true;
		best.overlapping = overlapping;
		best.signed_distance = signed_distance;
		if (!swap_out) {
			best.point_a = origin_a.translated(pt_a_rel);
			best.point_b = origin_a.translated(pt_b_rel);
			best.normal = normal_ab.normalized_or(SimdVec3::unit_y());
			best.sub_shape_a = sub_a;
			best.sub_shape_b = sub_b;
			best.material_a = mat_a;
			best.material_b = mat_b;
		} else {
			best.point_a = origin_a.translated(pt_b_rel);
			best.point_b = origin_a.translated(pt_a_rel);
			best.normal = (-normal_ab).normalized_or(SimdVec3::unit_y());
			best.sub_shape_a = sub_b;
			best.sub_shape_b = sub_a;
			best.material_a = mat_b;
			best.material_b = mat_a;
		}
	}
};

[[nodiscard]] bool extract_convex_payload(
	const ShapeRecord *rec,
	const ShapeStore &shapes,
	const ConvexPrimitive *&out_prim,
	const ConvexHull *&out_hull) noexcept {
	out_prim = nullptr;
	out_hull = nullptr;
	if (is_convex_primitive_kind(rec->kind)) {
		out_prim = &rec->primitive;
		return true;
	}
	if (rec->kind == ShapeKind::ConvexHull) {
		const ConvexHull *hull = shapes.hull(rec->payload_index);
		if (hull == nullptr || !hull->valid()) {
			return false;
		}
		out_hull = hull;
		return true;
	}
	return false;
}

void eval_support_pair(
	DistanceContext &ctx,
	const SupportFn &sup_a,
	const SupportFn &sup_b,
	SimdDVec3 ref_origin,
	SimdDVec3 init_dir_d,
	SubShapeId sub_a,
	SubShapeId sub_b,
	MaterialId mat_a,
	MaterialId mat_b,
	bool swap_out) noexcept {
	const SimdVec3 init_dir = init_dir_d.normalized_or(SimdDVec3::unit_x()).to_vec3f();
	const GjkResult gjk = geom::gjk_closest_points(sup_a, sup_b, init_dir);
	if (!gjk.intersecting) {
		const double dist = static_cast<double>(std::max(0.0f, gjk.distance));
		if (dist > ctx.max_distance) {
			return;
		}
		const SimdDVec3 pa = ref_origin + SimdDVec3::from_vec3f(gjk.point_a);
		const SimdDVec3 pb = ref_origin + SimdDVec3::from_vec3f(gjk.point_b);
		const SimdVec3 sep = gjk.separating_axis.normalized_or(SimdVec3::unit_y());
		const SimdVec3 n = (gjk.point_b - gjk.point_a).normalized_or(sep);
		ctx.try_update(false, dist, pa, pb, n, sub_a, sub_b, mat_a, mat_b, swap_out);
		return;
	}

	const EpaResult epa = geom::epa_penetration(sup_a, sup_b, gjk);
	const float depth = epa.valid ? std::max(0.0f, epa.penetration) : 0.0f;
	const SimdVec3 n = epa.valid ? epa.normal.normalized_or(SimdVec3::unit_y()) : SimdVec3::unit_y();
	const SimdVec3 mid_f = (gjk.point_a + gjk.point_b) * 0.5f;
	const SimdDVec3 pa = ref_origin + SimdDVec3::from_vec3f(epa.valid ? epa.point_a : mid_f);
	const SimdDVec3 pb = ref_origin + SimdDVec3::from_vec3f(epa.valid ? epa.point_b : mid_f);
	ctx.try_update(true, -static_cast<double>(depth), pa, pb, n, sub_a, sub_b, mat_a, mat_b, swap_out);
}

void eval_convex_vs_convex(
	DistanceContext &ctx,
	const ShapeNode &a,
	const WorldAabb &ba,
	const ShapeNode &b,
	const WorldAabb &bb) noexcept {
	const ConvexPrimitive *prim_a = nullptr;
	const ConvexHull *hull_a = nullptr;
	const ConvexPrimitive *prim_b = nullptr;
	const ConvexHull *hull_b = nullptr;
	if (!extract_convex_payload(a.rec, *ctx.shapes, prim_a, hull_a) ||
	    !extract_convex_payload(b.rec, *ctx.shapes, prim_b, hull_b)) {
		return;
	}

	const SimdDVec3 ref_origin = (ba.center + bb.center) * 0.5;
	const AffineSupport sup_a{prim_a, hull_a, a.xf.shifted(ref_origin)};
	const AffineSupport sup_b{prim_b, hull_b, b.xf.shifted(ref_origin)};
	eval_support_pair(
		ctx,
		sup_a.as_support(),
		sup_b.as_support(),
		ref_origin,
		bb.center - ba.center,
		a.path.encode(SubShapeId::empty()),
		b.path.encode(SubShapeId::empty()),
		a.material,
		b.material,
		false);
}

void eval_convex_vs_plane(
	DistanceContext &ctx,
	const ShapeNode &convex,
	const ShapeNode &plane,
	bool swap_out) noexcept {
	const ConvexPrimitive *prim = nullptr;
	const ConvexHull *hull = nullptr;
	if (!extract_convex_payload(convex.rec, *ctx.shapes, prim, hull)) {
		return;
	}

	const SimdDVec3 raw_n = SimdDVec3::from_vec3f(plane.rec->primitive.data.plane.normal);
	const double n_len = raw_n.length();
	if (!std::isfinite(n_len) || n_len <= kScaleEps) {
		return;
	}
	const SimdDVec3 n_local = raw_n / n_len;
	const double c_local = static_cast<double>(plane.rec->primitive.data.plane.constant) / n_len;
	const SimdDVec3 p0_world = plane.xf.transform_point(-n_local * c_local);
	const SimdDVec3 n_world = plane.xf.transform_normal(n_local);

	const SimdDVec3 dir_local = convex.xf.transform_dir_transpose(-n_world);
	const SimdVec3 dir_f = dir_local.normalized_or(SimdDVec3::unit_x(), 1.0e-30).to_vec3f();
	const SimdVec3 pt_local_f = (hull != nullptr) ? hull->support_point(dir_f) : geom::support_point(*prim, dir_f);
	const SimdDVec3 pt_convex = convex.xf.transform_point(SimdDVec3::from_vec3f(pt_local_f));

	const double sd = SimdDVec3::dot(n_world, pt_convex - p0_world);
	if (!std::isfinite(sd) || sd > ctx.max_distance) {
		return;
	}
	const SimdDVec3 pt_plane = pt_convex - n_world * sd;
	// Outward plane normal is n_world, so convex -> plane direction is -n_world.
	ctx.try_update(
		sd < 0.0,
		sd,
		pt_convex,
		pt_plane,
		(-n_world).to_vec3f(),
		convex.path.encode(SubShapeId::empty()),
		plane.path.encode(SubShapeId::empty()),
		convex.material,
		plane.material,
		swap_out);
}

void eval_convex_vs_mesh(
	DistanceContext &ctx,
	const ShapeNode &convex,
	const WorldAabb &convex_wb,
	const ShapeNode &mesh_node,
	bool swap_out) noexcept {
	const ConvexPrimitive *prim = nullptr;
	const ConvexHull *hull = nullptr;
	const TriangleMesh *mesh = ctx.shapes->mesh(mesh_node.rec->payload_index);
	if (mesh == nullptr || !mesh->valid() || !extract_convex_payload(convex.rec, *ctx.shapes, prim, hull)) {
		return;
	}

	Affine3d inv_mesh{};
	if (!mesh_node.xf.invert(inv_mesh)) {
		return;
	}

	const LocalBounds query_box = world_aabb_to_local_bounds(convex_wb, inv_mesh, ctx.current_prune_limit());
	const auto verts = mesh->vertices();
	const SubShapeId convex_sub = convex.path.encode(SubShapeId::empty());
	mesh->query_aabb(query_box, [&](SubShapeId tri_sub) noexcept {
		geom::IndexedTriangle tri{};
		if (!mesh->try_get_triangle(tri_sub, tri)) {
			return;
		}
		const SimdDVec3 wv0 = mesh_node.xf.transform_point(SimdDVec3::from_vec3f(verts[tri.i0]));
		const SimdDVec3 wv1 = mesh_node.xf.transform_point(SimdDVec3::from_vec3f(verts[tri.i1]));
		const SimdDVec3 wv2 = mesh_node.xf.transform_point(SimdDVec3::from_vec3f(verts[tri.i2]));
		const WorldAabb tri_wb = make_triangle_world_aabb(wv0, wv1, wv2);
		if (aabb_gap_lower_bound(convex_wb, tri_wb) > ctx.current_prune_limit()) {
			return;
		}

		const SimdDVec3 ref_origin = (convex_wb.center + tri_wb.center) * 0.5;
		const ConvexPrimitive tri_prim = ConvexPrimitive::make_triangle(
			(wv0 - ref_origin).to_vec3f(),
			(wv1 - ref_origin).to_vec3f(),
			(wv2 - ref_origin).to_vec3f());
		const AffineSupport sup_convex{prim, hull, convex.xf.shifted(ref_origin)};
		const AffineSupport sup_tri{&tri_prim, nullptr, Affine3d{}};
		const MaterialId tri_mat = (tri.material_id != kInvalidIndex) ? tri.material_id : mesh_node.material;
		eval_support_pair(
			ctx,
			sup_convex.as_support(),
			sup_tri.as_support(),
			ref_origin,
			tri_wb.center - convex_wb.center,
			convex_sub,
			mesh_node.path.encode(tri_sub),
			convex.material,
			tri_mat,
			swap_out);
	});
}

[[nodiscard]] bool unwrap_decorators(ShapeNode &node, const ShapeStore &shapes) noexcept {
	while (node.depth < kMaxShapeDepth) {
		node.rec = shapes.find(node.handle);
		if (node.rec == nullptr || node.rec->kind == ShapeKind::Empty) {
			return false;
		}
		if (node.rec->kind == ShapeKind::Scaled) {
			const SimdDVec3 s = SimdDVec3::from_vec3f(node.rec->decorator.scale);
			if (!is_valid_scale(s)) {
				return false;
			}
			node.xf = node.xf.compose_scale(s);
		} else if (node.rec->kind == ShapeKind::Transformed) {
			const SimdDVec3 tr = SimdDVec3::from_vec3f(node.rec->decorator.translation);
			const DQuat rot = DQuat::from_quat_f32(node.rec->decorator.rotation);
			if (!tr.is_finite() || !rot.is_finite() || rot.length_sq() <= kDetEps) {
				return false;
			}
			node.xf = node.xf.compose_rigid(rot.normalized(), tr);
		} else if (node.rec->kind == ShapeKind::OffsetCom) {
			const SimdDVec3 off = SimdDVec3::from_vec3f(node.rec->decorator.com_offset);
			if (!off.is_finite()) {
				return false;
			}
			node.xf = node.xf.compose_offset(off);
		} else {
			node.unbounded = (node.rec->kind == ShapeKind::Plane) ||
				(node.rec->kind == ShapeKind::Compound
					? shape_is_unbounded(node.handle, shapes, node.depth)
					: !is_finite_local_bounds(node.rec->local_bounds));
			return true;
		}
		node.handle = node.rec->decorator.child;
		++node.depth;
	}
	return false;
}

void visit_pair(DistanceContext &ctx, ShapeNode a, ShapeNode b) noexcept;

void expand_compound(
	DistanceContext &ctx,
	const ShapeNode &comp_node,
	const ShapeNode &other_node,
	const WorldAabb &other_wb,
	bool compound_is_a) noexcept {
	const geom::CompoundLayout *comp = ctx.shapes->compound(comp_node.rec->payload_index);
	if (comp == nullptr || comp->empty() || comp_node.path.depth >= kMaxShapeDepth) {
		return;
	}

	auto visit_child = [&](uint32_t idx) noexcept {
		if (!comp->is_child_enabled(idx)) {
			return;
		}
		const geom::CompoundChild &ch = comp->child(idx);
		const SimdDVec3 s = SimdDVec3::from_vec3f(ch.scale);
		const SimdDVec3 p = SimdDVec3::from_vec3f(ch.pos);
		const DQuat q = DQuat::from_quat_f32(ch.rot);
		if (!is_valid_scale(s) || !p.is_finite() || !q.is_finite() || q.length_sq() <= kDetEps) {
			return;
		}
		const bool child_unbounded = shape_is_unbounded(ch.shape, *ctx.shapes, comp_node.depth + 1u);
		const WorldAabb child_wb = make_world_aabb(ch.child_bounds, comp_node.xf, child_unbounded);
		if (aabb_gap_lower_bound(child_wb, other_wb) > ctx.current_prune_limit()) {
			return;
		}
		ShapeNode child{};
		child.handle = ch.shape;
		child.xf = comp_node.xf.compose_rigid(q.normalized(), p).compose_scale(s);
		child.path = comp_node.path;
		child.path.layouts[child.path.depth] = comp;
		child.path.indices[child.path.depth] = idx;
		++child.path.depth;
		child.material = (ch.material_id != kInvalidIndex) ? ch.material_id : comp_node.material;
		child.depth = comp_node.depth + 1u;
		if (compound_is_a) {
			visit_pair(ctx, child, other_node);
		} else {
			visit_pair(ctx, other_node, child);
		}
	};

	Affine3d inv_comp{};
	if (!comp_node.unbounded && !other_wb.unbounded && comp_node.xf.invert(inv_comp)) {
		const LocalBounds local_query = world_aabb_to_local_bounds(other_wb, inv_comp, ctx.current_prune_limit());
		comp->query_aabb(local_query, visit_child);
	} else {
		const uint32_t count = comp->child_count();
		for (uint32_t i = 0u; i < count; ++i) {
			visit_child(i);
		}
	}
}

void visit_pair(DistanceContext &ctx, ShapeNode a, ShapeNode b) noexcept {
	if (!unwrap_decorators(a, *ctx.shapes) || !unwrap_decorators(b, *ctx.shapes)) {
		return;
	}

	const WorldAabb ba = make_world_aabb(a.rec->local_bounds, a.xf, a.unbounded);
	const WorldAabb bb = make_world_aabb(b.rec->local_bounds, b.xf, b.unbounded);
	if (aabb_gap_lower_bound(ba, bb) > ctx.current_prune_limit()) {
		return;
	}

	const ShapeKind ka = a.rec->kind;
	const ShapeKind kb = b.rec->kind;
	if (ka == ShapeKind::Compound) {
		expand_compound(ctx, a, b, bb, true);
		return;
	}
	if (kb == ShapeKind::Compound) {
		expand_compound(ctx, b, a, ba, false);
		return;
	}

	if (is_convex_leaf_kind(ka) && is_convex_leaf_kind(kb)) {
		eval_convex_vs_convex(ctx, a, ba, b, bb);
	} else if (is_convex_leaf_kind(ka) && kb == ShapeKind::Plane) {
		eval_convex_vs_plane(ctx, a, b, false);
	} else if (ka == ShapeKind::Plane && is_convex_leaf_kind(kb)) {
		eval_convex_vs_plane(ctx, b, a, true);
	} else if (is_convex_leaf_kind(ka) && kb == ShapeKind::TriangleMesh) {
		eval_convex_vs_mesh(ctx, a, ba, b, false);
	} else if (ka == ShapeKind::TriangleMesh && is_convex_leaf_kind(kb)) {
		eval_convex_vs_mesh(ctx, b, bb, a, true);
	}
}

} // namespace

ShapeDistanceHit QueryEngine::shapes_distance(
	ShapeHandle shape_a, const SpacePos &pos_a, const DQuat &rot_a,
	ShapeHandle shape_b, const SpacePos &pos_b, const DQuat &rot_b,
	double max_distance, const ShapeStore &shapes) noexcept {
	ShapeDistanceHit empty_hit{};
	if (!(max_distance >= 0.0) || !std::isfinite(max_distance) ||
	    !pos_a.is_finite() || !pos_b.is_finite() ||
	    !rot_a.is_finite() || !rot_b.is_finite() ||
	    rot_a.length_sq() <= kDetEps || rot_b.length_sq() <= kDetEps) {
		return empty_hit;
	}

	const SimdDVec3 rel_b = pos_b - pos_a;
	if (!rel_b.is_finite()) {
		return empty_hit;
	}

	DistanceContext ctx{};
	ctx.shapes = &shapes;
	ctx.origin_a = pos_a;
	ctx.max_distance = max_distance;

	ShapeNode node_a{};
	node_a.handle = shape_a;
	node_a.xf = Affine3d::from_rot_pos(rot_a.normalized(), SimdDVec3::zero());

	ShapeNode node_b{};
	node_b.handle = shape_b;
	node_b.xf = Affine3d::from_rot_pos(rot_b.normalized(), rel_b);

	visit_pair(ctx, node_a, node_b);
	return ctx.best;
}

} // namespace boil::spatial

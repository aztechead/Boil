// Boil Physics Engine — Layer 4 Non-Virtual Parallel Space Narrowphase
// SPDX-License-Identifier: MIT

#include "L4_spatial/narrowphase.hpp"

#include "L2_geometry/convex_hull.hpp"
#include "L2_geometry/gjk_epa.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/sdf_volume.hpp"
#include "L2_geometry/triangle_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace boil::spatial {
namespace {

using geom::ContactPatch; using geom::ConvexHull; using geom::ConvexPrimitive;
using geom::HeightFieldGrid; using geom::LocalBounds; using geom::SdfVolume;
using geom::ShapeKind; using geom::ShapeRecord; using geom::ShapeStore;
using geom::SupportFn; using geom::TriangleMesh;
using math::SimdMat44; using math::SimdQuat; using math::SimdVec3; using matter::SpacePos;

constexpr uint32_t kMaxPathDepth = 16u;
constexpr uint32_t kMaxFaceVerts = 24u;
constexpr uint32_t kMaxClusters = 16u;
constexpr uint32_t kMaxClusterPts = 32u;
constexpr uint32_t kMaxLeafItems = 64u;
constexpr float kEps = 1.0e-6f;
constexpr float kEpsSq = 1.0e-12f;

[[nodiscard]] BOIL_FORCE_INLINE float clampf(float v, float lo, float hi) noexcept { return std::max(lo, std::min(v, hi)); }
[[nodiscard]] BOIL_FORCE_INLINE bool is_unit_scale(SimdVec3 s) noexcept {
	return std::abs(s.x() - 1.0f) <= 1.0e-5f && std::abs(s.y() - 1.0f) <= 1.0e-5f && std::abs(s.z() - 1.0f) <= 1.0e-5f;
}
[[nodiscard]] BOIL_FORCE_INLINE bool is_convex_kind(ShapeKind k) noexcept { return k >= ShapeKind::Sphere && k <= ShapeKind::ConvexHull; }
[[nodiscard]] BOIL_FORCE_INLINE bool is_polyhedral_kind(ShapeKind k) noexcept { return k == ShapeKind::Box || k == ShapeKind::Triangle || k == ShapeKind::ConvexHull; }
[[nodiscard]] BOIL_FORCE_INLINE bool is_primitive_kind(ShapeKind k) noexcept { return k >= ShapeKind::Sphere && k <= ShapeKind::Plane; }
[[nodiscard]] BOIL_FORCE_INLINE bool is_non_convex_kind(ShapeKind k) noexcept { return k == ShapeKind::TriangleMesh || k == ShapeKind::HeightField || k == ShapeKind::SdfVolume; }
[[nodiscard]] BOIL_FORCE_INLINE bool is_unbounded_kind(ShapeKind k) noexcept { return k == ShapeKind::Plane || k == ShapeKind::SdfVolume; }

[[nodiscard]] uint32_t hash_feature(SubShapeId sub_a, SubShapeId sub_b, uint32_t pt_idx) noexcept {
	uint64_t h = sub_a.bits ^ (sub_b.bits * 0x9E3779B97F4A7C15ull);
	h ^= static_cast<uint64_t>(pt_idx + 1u) * 0xBF58476D1CE4E5B9ull;
	h = (h ^ (h >> 30u)) * 0xBF58476D1CE4E5B9ull;
	h = (h ^ (h >> 27u)) * 0x94D049BB133111EBull;
	return static_cast<uint32_t>(h ^ (h >> 31u));
}

struct PairCtx {
	uint32_t slot_a = kInvalidIndex, slot_b = kInvalidIndex;
	SpacePos base_origin = SpacePos::origin();
	MaterialId mat_a = kDefaultMaterialId, mat_b = kDefaultMaterialId;
	const ShapeStore *shapes = nullptr;
	const matter::MaterialTable *materials = nullptr;
	const NarrowphaseConfig *cfg = nullptr;
	core::AlignedBuffer<ContactManifold> *out = nullptr;
	[[nodiscard]] PairCtx swapped() const noexcept { return {slot_b, slot_a, base_origin, mat_b, mat_a, shapes, materials, cfg, out}; }
};

struct ShapeTransform {
	SimdMat44 mat = SimdMat44::identity(), rigid = SimdMat44::identity();
	SimdVec3 scale = SimdVec3::splat(1.0f);
	bool is_rigid = true, is_diag_scaled = true;
	[[nodiscard]] static ShapeTransform from_rigid(const SimdMat44 &r) noexcept { return {r, r, SimdVec3::splat(1.0f), true, true}; }
	[[nodiscard]] ShapeTransform apply_rigid(SimdVec3 pos, SimdQuat rot) const noexcept {
		ShapeTransform out = *this;
		out.mat = mat * SimdMat44::from_rotation_translation(rot, pos);
		if (is_rigid) out.rigid = out.mat; else out.is_diag_scaled = false;
		return out;
	}
	[[nodiscard]] ShapeTransform apply_offset(SimdVec3 offset) const noexcept {
		ShapeTransform out = *this;
		out.mat = mat * SimdMat44::translation(offset);
		if (is_rigid) out.rigid = out.mat; else if (is_diag_scaled) out.rigid = rigid * SimdMat44::translation(offset * scale);
		return out;
	}
	[[nodiscard]] ShapeTransform apply_scale(SimdVec3 s) const noexcept {
		ShapeTransform out = *this;
		out.mat = mat * SimdMat44::scale(s);
		if (is_diag_scaled) { out.scale = out.scale * s; out.is_rigid = is_unit_scale(out.scale); } else out.is_rigid = false;
		return out;
	}
	[[nodiscard]] SimdMat44 inv_mat() const noexcept { return is_rigid ? rigid.inversed_rigid() : mat.inversed_4x4(); }
	[[nodiscard]] SimdMat44 normal_mat() const noexcept { return is_rigid ? rigid : mat.inversed_3x3().transposed_3x3(); }
	[[nodiscard]] SimdVec3 transform_normal(SimdVec3 n, const SimdMat44 &inv_t) const noexcept { return inv_t.transform_dir(n).normalized_or(n); }
};

struct SubShapePath {
	const geom::CompoundLayout *layouts[kMaxPathDepth] = {};
	uint32_t children[kMaxPathDepth] = {}, depth = 0u;
	[[nodiscard]] SubShapeId encode(SubShapeId leaf = SubShapeId::empty()) const noexcept {
		SubShapeId id = leaf;
		for (int i = static_cast<int>(depth) - 1; i >= 0; --i) id = layouts[i]->encode_child_sub_shape(children[i], id);
		return id;
	}
};

struct LeafShape {
	const ShapeRecord *record = nullptr;
	ShapeTransform tf{};
	SubShapePath path{};
	LocalBounds world_bounds = LocalBounds::empty();
	ConvexPrimitive baked_prim{};
	SimdMat44 baked_tf = SimdMat44::identity();
	bool has_baked_prim = false;
};

[[nodiscard]] LocalBounds compute_world_bounds(const LocalBounds &lb, const SimdMat44 &m) noexcept {
	if (!lb.is_valid()) return LocalBounds::empty();
	LocalBounds out = LocalBounds::empty();
	for (int i = 0; i < 8; ++i)
		out.expand(m.transform_point(SimdVec3((i & 1) ? lb.max.x() : lb.min.x(), (i & 2) ? lb.max.y() : lb.min.y(), (i & 4) ? lb.max.z() : lb.min.z())));
	return out;
}
[[nodiscard]] BOIL_FORCE_INLINE LocalBounds pad_bounds(const LocalBounds &b, float m) noexcept { return {b.min - SimdVec3::splat(m), b.max + SimdVec3::splat(m)}; }

[[nodiscard]] bool try_bake_primitive(const ShapeRecord &rec, const ShapeTransform &tf, ConvexPrimitive &out_p, SimdMat44 &out_tf) noexcept {
	if (!is_primitive_kind(rec.kind)) return false;
	if (tf.is_rigid) { out_p = rec.primitive; out_tf = tf.rigid; return true; }
	if (!tf.is_diag_scaled) return false;
	const SimdVec3 sa = tf.scale.abs();
	if (sa.x() <= kEps || sa.y() <= kEps || sa.z() <= kEps) return false;
	const float tol = 1.0e-5f * std::max(1.0f, sa.x());
	const bool uniform = std::abs(sa.x() - sa.y()) <= tol && std::abs(sa.x() - sa.z()) <= tol;
	out_tf = tf.rigid;
	if (rec.kind == ShapeKind::Box) {
		out_p = ConvexPrimitive::make_box(rec.primitive.data.box.half_extents * sa, uniform ? rec.primitive.data.box.convex_radius * sa.x() : 0.0f);
		return true;
	}
	if (uniform) {
		const float s = sa.x();
		const auto &d = rec.primitive.data;
		switch (rec.kind) {
		case ShapeKind::Sphere: out_p = ConvexPrimitive::make_sphere(d.sphere.radius * s); return true;
		case ShapeKind::Capsule: out_p = ConvexPrimitive::make_capsule(d.capsule.half_height * s, d.capsule.radius * s); return true;
		case ShapeKind::TaperedCapsule: out_p = ConvexPrimitive::make_tapered_capsule(d.tapered_capsule.half_height * s, d.tapered_capsule.top_radius * s, d.tapered_capsule.bottom_radius * s); return true;
		case ShapeKind::Cylinder: out_p = ConvexPrimitive::make_cylinder(d.cylinder.half_height * s, d.cylinder.radius * s, d.cylinder.convex_radius * s); return true;
		case ShapeKind::TaperedCylinder: out_p = ConvexPrimitive::make_tapered_cylinder(d.tapered_cylinder.half_height * s, d.tapered_cylinder.top_radius * s, d.tapered_cylinder.bottom_radius * s, d.tapered_cylinder.convex_radius * s); return true;
		default: break;
		}
	}
	if (rec.kind == ShapeKind::Triangle) {
		const auto &t = rec.primitive.data.triangle;
		out_p = ConvexPrimitive::make_triangle(tf.mat.transform_point(t.v0), tf.mat.transform_point(t.v1), tf.mat.transform_point(t.v2));
		out_tf = SimdMat44::identity();
		return true;
	}
	return false;
}

void collect_leaves(
	ShapeHandle handle, const ShapeTransform &tf, const SubShapePath &path,
	const LocalBounds &filter_world, float slop, uint32_t max_depth,
	const ShapeStore &shapes, LeafShape *out_leaves, uint32_t &io_count, uint32_t max_out) noexcept {
	if (io_count >= max_out || path.depth > max_depth) return;
	const ShapeRecord *rec = shapes.find(handle);
	if (!rec || rec->kind == ShapeKind::Empty) return;
	const auto &dec = rec->decorator;
	if (rec->kind == ShapeKind::Transformed || rec->kind == ShapeKind::OffsetCom || rec->kind == ShapeKind::Scaled) {
		const ShapeTransform next_tf = (rec->kind == ShapeKind::Transformed) ? tf.apply_rigid(dec.translation, dec.rotation)
			: ((rec->kind == ShapeKind::OffsetCom) ? tf.apply_offset(-dec.com_offset) : tf.apply_scale(dec.scale));
		collect_leaves(dec.child, next_tf, path, filter_world, slop, max_depth, shapes, out_leaves, io_count, max_out);
		return;
	}
	if (rec->kind == ShapeKind::Compound) {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (!comp || comp->empty() || path.depth >= kMaxPathDepth || path.depth >= max_depth) return;
		const LocalBounds qlocal = pad_bounds(compute_world_bounds(filter_world, tf.inv_mat()), slop);
		comp->query_aabb(qlocal, [&](uint32_t child_idx) noexcept {
			if (io_count >= max_out) return false;
			const geom::CompoundChild &ch = comp->child(child_idx);
			SubShapePath cp = path; cp.layouts[cp.depth] = comp; cp.children[cp.depth++] = child_idx;
			ShapeTransform ctf = tf.apply_rigid(ch.pos, ch.rot);
			if (!is_unit_scale(ch.scale)) ctf = ctf.apply_scale(ch.scale);
			collect_leaves(ch.shape, ctf, cp, filter_world, slop, max_depth, shapes, out_leaves, io_count, max_out);
			return io_count < max_out;
		});
		return;
	}
	LeafShape leaf{rec, tf, path, compute_world_bounds(rec->local_bounds, tf.mat), {}, SimdMat44::identity(), false};
	leaf.has_baked_prim = try_bake_primitive(*rec, tf, leaf.baked_prim, leaf.baked_tf);
	if (!is_unbounded_kind(rec->kind) && leaf.world_bounds.is_valid() && !pad_bounds(leaf.world_bounds, slop).overlaps(filter_world)) return;
	out_leaves[io_count++] = leaf;
}

struct AffineConvexSupport {
	const LeafShape *leaf = nullptr;
	const ShapeStore *shapes = nullptr;
	[[nodiscard]] static SimdVec3 eval(const void *ctx, SimdVec3 world_dir) noexcept {
		const auto *self = static_cast<const AffineConvexSupport *>(ctx);
		const LeafShape &lf = *self->leaf;
		if (lf.has_baked_prim) return geom::support_point_world(lf.baked_prim, lf.baked_tf, world_dir);
		const SimdVec3 ld = lf.tf.mat.transposed_3x3().transform_dir(world_dir);
		if (lf.record->kind == ShapeKind::ConvexHull) {
			const ConvexHull *hull = self->shapes->hull(lf.record->payload_index);
			return lf.tf.mat.transform_point(hull ? hull->support_point(ld) : SimdVec3::zero());
		}
		return lf.tf.mat.transform_point(geom::support_point(lf.record->primitive, ld));
	}
	[[nodiscard]] SupportFn as_support() const noexcept { return SupportFn{this, &AffineConvexSupport::eval}; }
};

struct FacePoly { SimdVec3 verts[kMaxFaceVerts] = {}; SimdVec3 normal = SimdVec3::zero(); uint32_t count = 0u; };

[[nodiscard]] SimdVec3 poly_normal(const SimdVec3 *v, uint32_t n, SimdVec3 fallback) noexcept {
	SimdVec3 acc = SimdVec3::zero();
	for (uint32_t i = 0u; i < n; ++i) {
		const SimdVec3 &a = v[i], &b = v[(i + 1u) % n];
		acc += SimdVec3((a.y() - b.y()) * (a.z() + b.z()), (a.z() - b.z()) * (a.x() + b.x()), (a.x() - b.x()) * (a.y() + b.y()));
	}
	return acc.normalized_or(fallback);
}

[[nodiscard]] FacePoly extract_supporting_face(const LeafShape &lf, const ShapeStore &shapes, SimdVec3 world_dir) noexcept {
	FacePoly out;
	const SimdMat44 &mat = lf.has_baked_prim ? lf.baked_tf : lf.tf.mat;
	const bool is_rigid = lf.has_baked_prim || lf.tf.is_rigid;
	const ShapeKind kind = lf.record->kind;
	const SimdVec3 ld = mat.transposed_3x3().transform_dir(world_dir);

	if (kind == ShapeKind::Box) {
		const geom::BoxDesc &b = lf.has_baked_prim ? lf.baked_prim.data.box : lf.record->primitive.data.box;
		const float r_eff = std::max(0.0f, std::min(b.convex_radius, std::min(b.half_extents.x(), std::min(b.half_extents.y(), b.half_extents.z()))));
		const float h[3] = {b.half_extents.x() - r_eff, b.half_extents.y() - r_eff, b.half_extents.z() - r_eff};
		int axis = 0;
		float best = std::abs(ld.x());
		if (std::abs(ld.y()) > best) { best = std::abs(ld.y()); axis = 1; }
		if (std::abs(ld.z()) > best) axis = 2;
		const float sign = (((axis == 0) ? ld.x() : ((axis == 1) ? ld.y() : ld.z())) >= 0.0f) ? 1.0f : -1.0f;
		const int i1 = (axis + 1) % 3, i2 = (axis + 2) % 3;
		const SimdVec3 ax[3] = {SimdVec3::unit_x(), SimdVec3::unit_y(), SimdVec3::unit_z()};
		const SimdVec3 fc = ax[axis] * (sign * h[axis]), e1 = ((sign > 0.0f) ? ax[i1] : -ax[i1]) * h[i1], e2 = ax[i2] * h[i2];
		const SimdVec3 lv[4] = {fc - e1 - e2, fc + e1 - e2, fc + e1 + e2, fc - e1 + e2};
		for (uint32_t i = 0u; i < 4u; ++i) out.verts[i] = mat.transform_point(lv[i]);
		out.count = 4u;
		out.normal = poly_normal(out.verts, 4u, world_dir);
		if (SimdVec3::dot(out.normal, world_dir) < 0.0f) { out.normal = -out.normal; std::swap(out.verts[1], out.verts[3]); }
		if (is_rigid && r_eff > 0.0f) for (uint32_t i = 0u; i < 4u; ++i) out.verts[i] += out.normal * r_eff;
	} else if (kind == ShapeKind::Triangle) {
		const geom::TriangleDesc &t = lf.has_baked_prim ? lf.baked_prim.data.triangle : lf.record->primitive.data.triangle;
		out.verts[0] = mat.transform_point(t.v0); out.verts[1] = mat.transform_point(t.v1); out.verts[2] = mat.transform_point(t.v2);
		out.count = 3u;
		out.normal = SimdVec3::cross(out.verts[1] - out.verts[0], out.verts[2] - out.verts[0]).normalized_or(world_dir);
		if (SimdVec3::dot(out.normal, world_dir) < 0.0f) { out.normal = -out.normal; std::swap(out.verts[1], out.verts[2]); }
	} else if (kind == ShapeKind::ConvexHull) {
		const ConvexHull *hull = shapes.hull(lf.record->payload_index);
		SimdVec3 lv[kMaxFaceVerts];
		const uint32_t n = (hull && hull->valid()) ? hull->supporting_face(ld, lv, kMaxFaceVerts) : 0u;
		if (n >= 3u) {
			for (uint32_t i = 0u; i < n; ++i) out.verts[i] = mat.transform_point(lv[i]);
			out.count = n;
			out.normal = poly_normal(out.verts, n, world_dir);
			if (SimdVec3::dot(out.normal, world_dir) < 0.0f) { out.normal = -out.normal; std::reverse(out.verts, out.verts + n); }
			if (is_rigid && hull->convex_radius() > 0.0f) for (uint32_t i = 0u; i < n; ++i) out.verts[i] += out.normal * hull->convex_radius();
		}
	}
	return out;
}

[[nodiscard]] ContactPatch collide_convex_vs_plane(const LeafShape &convex, const ShapeStore &shapes, const LeafShape &plane_lf, float slop) noexcept {
	if (convex.has_baked_prim && plane_lf.tf.is_rigid) {
		return geom::collide_convex_plane(convex.baked_prim, convex.baked_tf, plane_lf.record->primitive.data.plane, plane_lf.tf.rigid);
	}
	const geom::PlaneDesc &pl = plane_lf.record->primitive.data.plane;
	const SimdVec3 n_local = pl.normal.normalized_or(SimdVec3::unit_y());
	const SimdVec3 n_world = plane_lf.tf.transform_normal(n_local, plane_lf.tf.normal_mat());
	const SimdVec3 p0 = plane_lf.tf.mat.transform_point(-n_local * pl.constant);
	const SimdVec3 patch_n = -n_world;
	SimdVec3 ca[kMaxClusterPts], cb[kMaxClusterPts]; float cd[kMaxClusterPts]; uint32_t cn = 0u;
	auto add_pt = [&](SimdVec3 pa) noexcept {
		if (cn >= kMaxClusterPts) return;
		const float sd = SimdVec3::dot(n_world, pa - p0);
		if (sd <= slop) { ca[cn] = pa; cb[cn] = pa - n_world * sd; cd[cn++] = std::max(0.0f, -sd); }
	};
	if (convex.record->kind == ShapeKind::ConvexHull) {
		const ConvexHull *hull = shapes.hull(convex.record->payload_index);
		if (!hull || !hull->valid()) return ContactPatch{};
		const float r = convex.tf.is_rigid ? hull->convex_radius() : 0.0f;
		const auto verts = hull->vertices();
		const std::size_t stride = std::max<std::size_t>(1u, (verts.size() + kMaxClusterPts - 1u) / kMaxClusterPts);
		for (std::size_t i = 0u; i < verts.size(); i += stride) add_pt(convex.tf.mat.transform_point(verts[i]) + patch_n * r);
	}
	if (cn == 0u) add_pt(AffineConvexSupport{&convex, &shapes}.as_support()(patch_n));
	ContactPatch patch;
	geom::reduce_manifold_to_4(ca, cb, cd, cn, patch_n, patch);
	return patch;
}

[[nodiscard]] ContactPatch collide_convex_leaves(const LeafShape &a, const LeafShape &b, const ShapeStore &shapes, float slop) noexcept {
	if (a.record->kind == ShapeKind::Plane && b.record->kind == ShapeKind::Plane) return ContactPatch{};
	if (b.record->kind == ShapeKind::Plane) return collide_convex_vs_plane(a, shapes, b, slop);
	if (a.record->kind == ShapeKind::Plane) {
		ContactPatch p = collide_convex_vs_plane(b, shapes, a, slop);
		p.normal = -p.normal;
		for (uint32_t i = 0u; i < p.count; ++i) std::swap(p.points_a[i], p.points_b[i]);
		return p;
	}
	if (a.has_baked_prim && b.has_baked_prim) {
		const ShapeKind ka = a.baked_prim.kind, kb = b.baked_prim.kind;
		const bool b_sharp = (kb == ShapeKind::Box && b.baked_prim.data.box.convex_radius == 0.0f);
		const bool a_sharp = (ka == ShapeKind::Box && a.baked_prim.data.box.convex_radius == 0.0f);
		const bool fast = (ka == ShapeKind::Sphere && (kb == ShapeKind::Sphere || b_sharp || kb == ShapeKind::Capsule)) ||
		                  (kb == ShapeKind::Sphere && (a_sharp || ka == ShapeKind::Capsule)) ||
		                  (ka == ShapeKind::Capsule && kb == ShapeKind::Capsule) || (a_sharp && b_sharp);
		if (fast) return geom::collide_convex_pair(a.baked_prim, a.baked_tf, b.baked_prim, b.baked_tf);
	}
	const AffineConvexSupport sa{&a, &shapes}, sb{&b, &shapes};
	const SimdVec3 init_dir = (b.world_bounds.center() - a.world_bounds.center()).normalized_or(SimdVec3::unit_x());
	const geom::GjkResult gjk = geom::gjk_closest_points(sa.as_support(), sb.as_support(), init_dir);
	if (!gjk.intersecting) {
		if (gjk.distance > slop) return ContactPatch{};
		ContactPatch t;
		t.normal = gjk.separating_axis.normalized_or(init_dir);
		t.count = 1u; t.points_a[0] = gjk.point_a; t.points_b[0] = gjk.point_b;
		return t;
	}
	const geom::EpaResult epa = geom::epa_penetration(sa.as_support(), sb.as_support(), gjk);
	if (!epa.valid) return ContactPatch{};
	ContactPatch patch;
	patch.normal = epa.normal; patch.penetration = epa.penetration; patch.count = 1u;
	patch.points_a[0] = epa.point_a; patch.points_b[0] = epa.point_b;

	if (is_polyhedral_kind(a.record->kind) && is_polyhedral_kind(b.record->kind)) {
		const FacePoly fa = extract_supporting_face(a, shapes, epa.normal);
		const FacePoly fb = extract_supporting_face(b, shapes, -epa.normal);
		const float align_a = (fa.count >= 3u) ? SimdVec3::dot(fa.normal, epa.normal) : -1.0f;
		const float align_b = (fb.count >= 3u) ? SimdVec3::dot(fb.normal, -epa.normal) : -1.0f;
		if (std::max(align_a, align_b) >= 0.85f && fa.count >= 3u && fb.count >= 3u) {
			const bool ref_is_a = (align_a >= align_b);
			const FacePoly &rf = ref_is_a ? fa : fb, &inc = ref_is_a ? fb : fa;
			SimdVec3 clipped[kMaxClusterPts], ca[kMaxClusterPts], cb[kMaxClusterPts]; float cd[kMaxClusterPts];
			const uint32_t clip_n = geom::clip_polygon_against_face(inc.verts, inc.count, rf.verts, rf.count, rf.normal, clipped, kMaxClusterPts);
			uint32_t cn = 0u; float max_d = 0.0f;
			for (uint32_t i = 0u; i < clip_n && cn < kMaxClusterPts; ++i) {
				const float depth = SimdVec3::dot(rf.verts[0] - clipped[i], rf.normal);
				if (depth < -slop) continue;
				const SimdVec3 on_ref = clipped[i] + rf.normal * depth;
				ca[cn] = ref_is_a ? on_ref : clipped[i];
				cb[cn] = ref_is_a ? clipped[i] : on_ref;
				cd[cn] = std::max(0.0f, depth);
				max_d = std::max(max_d, cd[cn++]);
			}
			if (cn > 0u && max_d <= epa.penetration * 1.15f + slop) {
				geom::reduce_manifold_to_4(ca, cb, cd, cn, ref_is_a ? rf.normal : -rf.normal, patch);
			}
		}
	}
	return patch;
}

void emit_manifold(
	const PairCtx &ctx, SubShapeId sub_a, SubShapeId sub_b, SimdVec3 normal,
	const SimdVec3 *pts_a, const SimdVec3 *pts_b, const float *pens, uint32_t count,
	const matter::CombinedMaterial &mat) noexcept {
	if (count == 0u) return;
	ContactManifold m;
	m.slot_a = ctx.slot_a; m.slot_b = ctx.slot_b; m.sub_a = sub_a; m.sub_b = sub_b;
	m.base_origin = ctx.base_origin; m.normal = normal;
	m.point_count = std::min(count, ContactManifold::kMaxPoints);
	for (uint32_t i = 0u; i < m.point_count; ++i) {
		m.points[i].local_a = pts_a[i]; m.points[i].local_b = pts_b[i];
		m.points[i].penetration = std::max(0.0f, pens[i]);
		m.points[i].feature_id = hash_feature(sub_a, sub_b, i);
	}
	m.friction_static = mat.friction_static; m.friction_kinetic = mat.friction_kinetic; m.restitution = mat.restitution;
	(void)ctx.out->try_push_back(m);
}

void emit_patch(const PairCtx &ctx, SubShapeId sub_a, SubShapeId sub_b, const ContactPatch &patch, const matter::CombinedMaterial &mat) noexcept {
	float pens[ContactManifold::kMaxPoints] = {};
	for (uint32_t i = 0u; i < patch.count && i < ContactManifold::kMaxPoints; ++i) {
		pens[i] = std::max(0.0f, SimdVec3::dot(patch.points_a[i] - patch.points_b[i], patch.normal));
	}
	emit_manifold(ctx, sub_a, sub_b, patch.normal, patch.points_a, patch.points_b, pens, patch.count, mat);
}

struct ContactCluster {
	SimdVec3 normal = SimdVec3::zero(), plane_ref = SimdVec3::zero();
	SubShapeId sub_b = SubShapeId::empty();
	MaterialId mat_b = kDefaultMaterialId;
	bool has_mat_override = false, single_deepest = false;
	SimdVec3 pts_a[kMaxClusterPts] = {}, pts_b[kMaxClusterPts] = {};
	float depths[kMaxClusterPts] = {}, max_depth = -1.0f;
	uint32_t count = 0u;
};

struct ClusterSet {
	ContactCluster clusters[kMaxClusters] = {};
	uint32_t count = 0u, max_clusters = kMaxClusters;
	void add(SimdVec3 n_ab, SimdVec3 pa, SimdVec3 pb, float depth, SubShapeId sub_b,
	         MaterialId mat_b, bool mat_ov, float cos_thr, float plane_tol, bool single_deepest) noexcept {
		for (uint32_t i = 0u; i < count; ++i) {
			ContactCluster &c = clusters[i];
			if (SimdVec3::dot(c.normal, n_ab) < cos_thr) continue;
			if (plane_tol >= 0.0f && std::abs(SimdVec3::dot(pb - c.plane_ref, c.normal)) > plane_tol) continue;
			if (sub_b.bits < c.sub_b.bits) c.sub_b = sub_b;
			if (single_deepest) {
				if (depth > c.max_depth) {
					c.max_depth = depth; c.normal = n_ab; c.plane_ref = pb; c.mat_b = mat_b; c.has_mat_override = mat_ov;
					c.pts_a[0] = pa; c.pts_b[0] = pb; c.depths[0] = depth; c.count = 1u;
				}
			} else if (c.count < kMaxClusterPts) {
				c.pts_a[c.count] = pa; c.pts_b[c.count] = pb; c.depths[c.count++] = depth;
				c.max_depth = std::max(c.max_depth, depth);
			}
			return;
		}
		if (count >= max_clusters) return;
		ContactCluster &c = clusters[count++];
		c.normal = n_ab; c.plane_ref = pb; c.sub_b = sub_b; c.mat_b = mat_b; c.has_mat_override = mat_ov;
		c.pts_a[0] = pa; c.pts_b[0] = pb; c.depths[0] = depth; c.count = 1u; c.max_depth = depth; c.single_deepest = single_deepest;
	}
	void flush(const PairCtx &ctx, SubShapeId sub_a, const SubShapePath &path_b) const noexcept {
		for (uint32_t i = 0u; i < count; ++i) {
			const ContactCluster &c = clusters[i];
			const MaterialId eff_mb = (c.has_mat_override && c.mat_b != kDefaultMaterialId && ctx.materials->is_valid(c.mat_b)) ? c.mat_b : ctx.mat_b;
			const matter::CombinedMaterial mat = ctx.materials->combine(ctx.mat_a, eff_mb);
			const SubShapeId full_sb = path_b.encode(c.sub_b);
			if (c.single_deepest || c.count == 1u) emit_manifold(ctx, sub_a, full_sb, c.normal, c.pts_a, c.pts_b, c.depths, 1u, mat);
			else { ContactPatch r; geom::reduce_manifold_to_4(c.pts_a, c.pts_b, c.depths, c.count, c.normal, r); emit_patch(ctx, sub_a, full_sb, r, mat); }
		}
	}
};

enum class TriFeat : uint8_t { Interior = 0, Edge0 = 1, Edge1 = 2, Edge2 = 3, Vert0 = 4, Vert1 = 5, Vert2 = 6 };

[[nodiscard]] SimdVec3 closest_point_tri(SimdVec3 p, SimdVec3 a, SimdVec3 b, SimdVec3 c, TriFeat &out_f) noexcept {
	const SimdVec3 ab = b - a, ac = c - a, ap = p - a;
	const float d1 = SimdVec3::dot(ab, ap), d2 = SimdVec3::dot(ac, ap);
	if (d1 <= 0.0f && d2 <= 0.0f) { out_f = TriFeat::Vert0; return a; }
	const SimdVec3 bp = p - b; const float d3 = SimdVec3::dot(ab, bp), d4 = SimdVec3::dot(ac, bp);
	if (d3 >= 0.0f && d4 <= d3) { out_f = TriFeat::Vert1; return b; }
	const float vc = d1 * d4 - d3 * d2;
	if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) { out_f = TriFeat::Edge0; return a + ab * (d1 / (d1 - d3)); }
	const SimdVec3 cp = p - c; const float d5 = SimdVec3::dot(ab, cp), d6 = SimdVec3::dot(ac, cp);
	if (d6 >= 0.0f && d5 <= d6) { out_f = TriFeat::Vert2; return c; }
	const float vb = d5 * d2 - d1 * d6;
	if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) { out_f = TriFeat::Edge2; return a + ac * (d2 / (d2 - d6)); }
	const float va = d3 * d6 - d5 * d4;
	if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) { out_f = TriFeat::Edge1; return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))); }
	const float inv = 1.0f / (va + vb + vc);
	out_f = TriFeat::Interior;
	return a + ab * (vb * inv) + ac * (vc * inv);
}

[[nodiscard]] BOIL_FORCE_INLINE uint8_t vert_edge_mask(TriFeat f) noexcept {
	return (f == TriFeat::Vert0) ? 0b101u : ((f == TriFeat::Vert1) ? 0b011u : ((f == TriFeat::Vert2) ? 0b110u : 0u));
}

[[nodiscard]] float dist_sq_point_seg(SimdVec3 p, SimdVec3 a, SimdVec3 b) noexcept {
	const SimdVec3 ab = b - a; const float lsq = ab.length_sq();
	return (lsq <= kEpsSq) ? (p - a).length_sq() : (p - (a + ab * clampf(SimdVec3::dot(p - a, ab) / lsq, 0.0f, 1.0f))).length_sq();
}

void collide_convex_with_triangle(
	const LeafShape &convex, const ShapeStore &shapes,
	SimdVec3 v0, SimdVec3 v1, SimdVec3 v2, uint8_t active_edges,
	SubShapeId tri_sub, MaterialId tri_mat, float slop, ClusterSet &clusters) noexcept {
	const SimdVec3 tri_n_raw = SimdVec3::cross(v1 - v0, v2 - v0);
	const float n_len_sq = tri_n_raw.length_sq();
	if (n_len_sq <= kEpsSq) return;
	const SimdVec3 tri_n = tri_n_raw / std::sqrt(n_len_sq);
	const SimdVec3 center_a = convex.world_bounds.center();
	const SimdVec3 oriented_face = (SimdVec3::dot(center_a - v0, tri_n) >= 0.0f) ? tri_n : -tri_n;
	const SimdVec3 face_ab = -oriented_face;

	if (convex.has_baked_prim && convex.baked_prim.kind == ShapeKind::Sphere) {
		const SimdVec3 sc = convex.baked_tf.translation();
		const float r = convex.baked_prim.data.sphere.radius, max_d = r + slop;
		TriFeat feat = TriFeat::Interior;
		const SimdVec3 cp = closest_point_tri(sc, v0, v1, v2, feat);
		const SimdVec3 diff = sc - cp;
		const float d2 = diff.length_sq();
		if (d2 > max_d * max_d) return;
		SimdVec3 n_out = oriented_face;
		bool snapped = (feat == TriFeat::Interior);
		if (feat >= TriFeat::Edge0 && feat <= TriFeat::Edge2) {
			if ((active_edges & (1u << (static_cast<uint8_t>(feat) - 1u))) != 0u && d2 > kEpsSq) n_out = diff / std::sqrt(d2);
			else snapped = true;
		} else if (feat >= TriFeat::Vert0) {
			if ((active_edges & vert_edge_mask(feat)) != 0u && d2 > kEpsSq) n_out = diff / std::sqrt(d2);
			else snapped = true;
		}
		const float dist = snapped ? SimdVec3::dot(diff, oriented_face) : std::sqrt(d2);
		if (dist > max_d) return;
		const SimdVec3 n_ab = -n_out;
		clusters.add(n_ab, sc + n_ab * r, cp, std::max(0.0f, r - dist), tri_sub, tri_mat, true, 0.999f, 1.0e-2f, true);
		return;
	}

	const ConvexPrimitive tri_prim = ConvexPrimitive::make_triangle(v0, v1, v2);
	const SimdMat44 id = SimdMat44::identity();
	const geom::TransformedPrimitiveSupport tri_sup{&tri_prim, &id};
	const AffineConvexSupport sa{&convex, &shapes};
	const geom::GjkResult gjk = geom::gjk_closest_points(sa.as_support(), tri_sup.as_support(), ((v0 + v1 + v2) * (1.0f / 3.0f) - center_a).normalized_or(face_ab));
	if (!gjk.intersecting) return;
	const geom::EpaResult epa = geom::epa_penetration(sa.as_support(), tri_sup.as_support(), gjk);
	if (!epa.valid) return;
	// Suppress ghost normals generated by internal coplanar/concave mesh seams (GEO-11).
	bool suppress = (active_edges == 0u);
	if (!suppress) {
		TriFeat feat = TriFeat::Interior;
		(void)closest_point_tri(epa.point_b, v0, v1, v2, feat);
		suppress = (feat == TriFeat::Interior) ? true
			: ((feat <= TriFeat::Edge2) ? ((active_edges & (1u << (static_cast<uint8_t>(feat) - 1u))) == 0u) : ((active_edges & vert_edge_mask(feat)) == 0u));
		if (!suppress && SimdVec3::dot(epa.normal, face_ab) < 0.995f) {
			const SimdVec3 ev[3][2] = {{v0, v1}, {v1, v2}, {v2, v0}};
			for (uint32_t e = 0u; e < 3u; ++e)
				if ((active_edges & (1u << e)) == 0u && dist_sq_point_seg(epa.point_b, ev[e][0], ev[e][1]) <= 4.0e-6f) { suppress = true; break; }
		}
	}
	if (!suppress) { clusters.add(epa.normal, epa.point_a, epa.point_b, std::max(0.0f, epa.penetration), tri_sub, tri_mat, true, 0.999f, 1.0e-2f, false); return; }
	if (is_polyhedral_kind(convex.record->kind)) {
		const FacePoly fa = extract_supporting_face(convex, shapes, face_ab);
		if (fa.count >= 3u) {
			SimdVec3 tri_poly[3] = {v0, v1, v2}, clipped[kMaxClusterPts];
			const uint32_t cn = geom::clip_polygon_against_face(fa.verts, fa.count, tri_poly, 3u, oriented_face, clipped, kMaxClusterPts);
			uint32_t added = 0u;
			for (uint32_t i = 0u; i < cn; ++i) {
				const float depth = SimdVec3::dot(clipped[i] - v0, face_ab);
				if (depth >= -slop) { clusters.add(face_ab, clipped[i], clipped[i] - face_ab * depth, std::max(0.0f, depth), tri_sub, tri_mat, true, 0.999f, 1.0e-2f, false); ++added; }
			}
			if (added > 0u) return;
		}
	}
	const SimdVec3 pa = sa.as_support()(face_ab);
	const float depth = SimdVec3::dot(pa - v0, face_ab);
	if (depth >= -slop) clusters.add(face_ab, pa, pa - face_ab * depth, std::max(0.0f, depth), tri_sub, tri_mat, true, 0.999f, 1.0e-2f, false);
}

[[nodiscard]] uint8_t compute_hf_active_edges(const HeightFieldGrid &hf, uint32_t gx, uint32_t gy, uint32_t tri_half, SimdVec3 n) noexcept {
	const uint32_t cx = hf.width() - 1u, cz = hf.height() - 1u;
	const SimdVec3 sc = hf.cell_scale();
	auto tri_n = [&](uint32_t ngx, uint32_t ngy, uint32_t half) noexcept {
		const SimdVec3 p00(0.0f, hf.height_at(ngx, ngy) * sc.y(), 0.0f), p10(sc.x(), hf.height_at(ngx + 1u, ngy) * sc.y(), 0.0f);
		const SimdVec3 p01(0.0f, hf.height_at(ngx, ngy + 1u) * sc.y(), sc.z()), p11(sc.x(), hf.height_at(ngx + 1u, ngy + 1u) * sc.y(), sc.z());
		return ((half == 0u) ? SimdVec3::cross(p01 - p00, p11 - p00) : SimdVec3::cross(p11 - p00, p10 - p00)).normalized_or(SimdVec3::unit_y());
	};
	auto active = [&](bool ok, uint32_t ngx, uint32_t ngy, uint32_t half) noexcept {
		return !ok || hf.is_hole_cell(ngx, ngy) || SimdVec3::dot(n, tri_n(ngx, ngy, half)) <= TriangleMesh::kDefaultActiveEdgeCosThreshold;
	};
	uint8_t m = 0u;
	if (tri_half == 0u) {
		m |= active(gx > 0u, gx - 1u, gy, 1u) ? 1u : 0u; m |= active(gy + 1u < cz, gx, gy + 1u, 1u) ? 2u : 0u; m |= active(true, gx, gy, 1u) ? 4u : 0u;
	} else {
		m |= active(true, gx, gy, 0u) ? 1u : 0u; m |= active(gx + 1u < cx, gx + 1u, gy, 0u) ? 2u : 0u; m |= active(gy > 0u, gx, gy - 1u, 0u) ? 4u : 0u;
	}
	return m;
}

void collide_convex_with_mesh(const LeafShape &convex, const LeafShape &mesh_lf, const PairCtx &ctx) noexcept {
	const TriangleMesh *mesh = ctx.shapes->mesh(mesh_lf.record->payload_index);
	if (!mesh || !mesh->valid()) return;
	const LocalBounds qbox = pad_bounds(compute_world_bounds(convex.world_bounds, mesh_lf.tf.inv_mat()), ctx.cfg->contact_slop);
	ClusterSet clusters;
	clusters.max_clusters = std::min(ctx.cfg->max_manifolds_per_pair, kMaxClusters);
	const auto verts = mesh->vertices();
	mesh->query_aabb(qbox, [&](SubShapeId tri_sub) noexcept {
		const geom::IndexedTriangle &tri = mesh->get_triangle(tri_sub);
		collide_convex_with_triangle(convex, *ctx.shapes,
			mesh_lf.tf.mat.transform_point(verts[tri.i0]),
			mesh_lf.tf.mat.transform_point(verts[tri.i1]),
			mesh_lf.tf.mat.transform_point(verts[tri.i2]),
			tri.active_edges, tri_sub, tri.material_id, ctx.cfg->contact_slop, clusters);
	});
	clusters.flush(ctx, convex.path.encode(), mesh_lf.path);
}

void collide_convex_with_heightfield(const LeafShape &convex, const LeafShape &hf_lf, const PairCtx &ctx) noexcept {
	const HeightFieldGrid *hf = ctx.shapes->heightfield(hf_lf.record->payload_index);
	if (!hf || !hf->is_initialized()) return;
	const LocalBounds qbox = pad_bounds(compute_world_bounds(convex.world_bounds, hf_lf.tf.inv_mat()), ctx.cfg->contact_slop);
	ClusterSet clusters;
	clusters.max_clusters = std::min(ctx.cfg->max_manifolds_per_pair, kMaxClusters);
	hf->query_aabb_triangles(qbox, [&](SimdVec3 lv0, SimdVec3 lv1, SimdVec3 lv2, SubShapeId sub, MaterialId tri_mat) noexcept {
		uint32_t gx = 0u, gy = 0u, tri_half = 0u;
		uint8_t active_edges = 0x07u;
		if (HeightFieldGrid::decode_sub_shape_id(sub, gx, gy, tri_half)) {
			active_edges = compute_hf_active_edges(*hf, gx, gy, tri_half, SimdVec3::cross(lv1 - lv0, lv2 - lv0).normalized_or(SimdVec3::unit_y()));
		}
		collide_convex_with_triangle(convex, *ctx.shapes,
			hf_lf.tf.mat.transform_point(lv0), hf_lf.tf.mat.transform_point(lv1), hf_lf.tf.mat.transform_point(lv2),
			active_edges, sub, tri_mat, ctx.cfg->contact_slop, clusters);
	});
	clusters.flush(ctx, convex.path.encode(), hf_lf.path);
}

void build_26_dirs(SimdVec3 out_dirs[26]) noexcept {
	uint32_t k = 0u;
	for (int x = -1; x <= 1; ++x) for (int y = -1; y <= 1; ++y) for (int z = -1; z <= 1; ++z)
		if (x || y || z) out_dirs[k++] = SimdVec3(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)).normalized();
}

void collide_convex_with_sdf(const LeafShape &convex, const LeafShape &sdf_lf, const PairCtx &ctx) noexcept {
	const SdfVolume *sdf = ctx.shapes->sdf(sdf_lf.record->payload_index);
	if (!sdf || !sdf->is_initialized()) return;
	const SimdMat44 inv_b = sdf_lf.tf.inv_mat(), inv_b_t = sdf_lf.tf.normal_mat();
	const float slop = ctx.cfg->contact_slop;
	ClusterSet clusters;
	clusters.max_clusters = std::min(ctx.cfg->max_manifolds_per_pair, kMaxClusters);
	auto add_sdf_hit = [&](SimdVec3 n_ab, SimdVec3 pa, SimdVec3 pz_s, SimdVec3 pz_w, float pen, bool is_sp) noexcept {
		clusters.add(n_ab, pa, pz_w, std::max(0.0f, pen), SdfVolume::encode_brick_sub_shape_id(sdf->world_to_brick(pz_s)), sdf->default_material(), false, 0.90f, -1.0f, is_sp);
	};
	auto eval_pt = [&](SimdVec3 pw, bool is_sp, SimdVec3 sc, float sr) noexcept -> bool {
		const SimdVec3 ps = inv_b.transform_point(pw);
		const geom::SdfSample s = sdf->sample_sdf(ps);
		if (!s.valid || s.distance > slop) return false;
		SimdVec3 pz_s = ps - s.normal * s.distance, grad_s = s.normal;
		if (const geom::SdfSample s2 = sdf->sample_sdf(pz_s); s2.valid && std::abs(s2.distance) < std::abs(s.distance)) {
			pz_s -= s2.normal * s2.distance; grad_s = s2.normal;
		}
		const SimdVec3 n_ab = -sdf_lf.tf.transform_normal(grad_s, inv_b_t), pz_w = sdf_lf.tf.mat.transform_point(pz_s);
		if (is_sp) add_sdf_hit(n_ab, sc + n_ab * sr, pz_s, pz_w, sr - SimdVec3::dot(pz_w - sc, n_ab), true);
		else add_sdf_hit(n_ab, pw, pz_s, pz_w, SimdVec3::dot(pw - pz_w, n_ab), false);
		return true;
	};
	if (convex.has_baked_prim && convex.baked_prim.kind == ShapeKind::Sphere) {
		const SimdVec3 sc = convex.baked_tf.translation();
		const float sr = convex.baked_prim.data.sphere.radius;
		SimdVec3 dirs[26]; build_26_dirs(dirs);
		bool hit = false;
		for (uint32_t i = 0u; i < 26u; ++i) hit |= eval_pt(sc + dirs[i] * sr, true, sc, sr);
		const SimdVec3 cs = inv_b.transform_point(sc);
		if (const geom::SdfSample s0 = sdf->sample_sdf(cs); s0.valid) {
			const SimdVec3 n_ab = -sdf_lf.tf.transform_normal(s0.normal, inv_b_t), pz_s = cs - s0.normal * s0.distance;
			const SimdVec3 pz_w = sdf_lf.tf.mat.transform_point(pz_s);
			const float dw = SimdVec3::dot(pz_w - sc, n_ab);
			if (s0.distance <= 0.0f || (!hit && dw <= sr + slop && !eval_pt(sc + n_ab * sr, true, sc, sr)))
				add_sdf_hit(n_ab, sc + n_ab * sr, pz_s, pz_w, sr - dw, true);
		}
		clusters.flush(ctx, convex.path.encode(), sdf_lf.path);
		return;
	}
	const ConvexPrimitive &prim = convex.has_baked_prim ? convex.baked_prim : convex.record->primitive;
	const SimdMat44 &am = convex.has_baked_prim ? convex.baked_tf : convex.tf.mat;
	const ShapeKind k = convex.record->kind;
	bool hit = false;
	auto test_local = [&](SimdVec3 lp) noexcept { hit |= eval_pt(am.transform_point(lp), false, SimdVec3::zero(), 0.0f); };
	if (k == ShapeKind::Box) {
		const SimdVec3 h = prim.data.box.half_extents;
		for (int x = -1; x <= 1; ++x) for (int y = -1; y <= 1; ++y) for (int z = -1; z <= 1; ++z)
			if (x || y || z) test_local(SimdVec3(h.x() * static_cast<float>(x), h.y() * static_cast<float>(y), h.z() * static_cast<float>(z)));
	} else if (k == ShapeKind::Capsule || k == ShapeKind::Cylinder || k == ShapeKind::TaperedCapsule || k == ShapeKind::TaperedCylinder) {
		const bool cap = (k == ShapeKind::Capsule || k == ShapeKind::TaperedCapsule);
		const float hh = (k == ShapeKind::Capsule) ? prim.data.capsule.half_height : ((k == ShapeKind::Cylinder) ? prim.data.cylinder.half_height : (cap ? prim.data.tapered_capsule.half_height : prim.data.tapered_cylinder.half_height));
		const float rt = (k == ShapeKind::Capsule) ? prim.data.capsule.radius : ((k == ShapeKind::Cylinder) ? prim.data.cylinder.radius : (cap ? prim.data.tapered_capsule.top_radius : prim.data.tapered_cylinder.top_radius));
		const float rb = (k == ShapeKind::Capsule) ? prim.data.capsule.radius : ((k == ShapeKind::Cylinder) ? prim.data.cylinder.radius : (cap ? prim.data.tapered_capsule.bottom_radius : prim.data.tapered_cylinder.bottom_radius));
		const float rm = 0.5f * (rt + rb);
		test_local(SimdVec3(0.0f, hh + (cap ? rt : 0.0f), 0.0f)); test_local(SimdVec3(0.0f, -hh - (cap ? rb : 0.0f), 0.0f));
		for (int i = 0; i < 8; ++i) {
			const float a = static_cast<float>(i) * (0.25f * static_cast<float>(units::kPi)), ca = std::cos(a), sa = std::sin(a);
			test_local(SimdVec3(ca * rt, hh, sa * rt)); test_local(SimdVec3(ca * rb, -hh, sa * rb)); test_local(SimdVec3(ca * rm, 0.0f, sa * rm));
		}
	} else if (k == ShapeKind::Triangle) {
		const auto &t = prim.data.triangle;
		test_local(t.v0); test_local(t.v1); test_local(t.v2);
		test_local((t.v0 + t.v1) * 0.5f); test_local((t.v1 + t.v2) * 0.5f); test_local((t.v2 + t.v0) * 0.5f); test_local((t.v0 + t.v1 + t.v2) * (1.0f / 3.0f));
	} else if (k == ShapeKind::ConvexHull) {
		if (const ConvexHull *hull = ctx.shapes->hull(convex.record->payload_index); hull && hull->valid()) {
			const auto verts = hull->vertices();
			for (std::size_t i = 0u, st = std::max<std::size_t>(1u, (verts.size() + 63u) / 64u); i < verts.size(); i += st) test_local(verts[i]);
		}
	} else {
		SimdVec3 dirs[26]; build_26_dirs(dirs);
		const AffineConvexSupport sup{&convex, ctx.shapes};
		for (uint32_t i = 0u; i < 26u; ++i) hit |= eval_pt(sup.as_support()(dirs[i]), false, SimdVec3::zero(), 0.0f);
	}
	if (!hit) (void)eval_pt(convex.world_bounds.center(), false, SimdVec3::zero(), 0.0f);
	clusters.flush(ctx, convex.path.encode(), sdf_lf.path);
}

void collide_leaf_pair(const LeafShape &a, const LeafShape &b, const PairCtx &ctx) noexcept {
	const ShapeKind ka = a.record->kind, kb = b.record->kind;
	if (is_convex_kind(ka) && is_convex_kind(kb)) {
		const ContactPatch patch = collide_convex_leaves(a, b, *ctx.shapes, ctx.cfg->contact_slop);
		if (patch.count > 0u) emit_patch(ctx, a.path.encode(), b.path.encode(), patch, ctx.materials->combine(ctx.mat_a, ctx.mat_b));
	} else if (is_convex_kind(ka) && is_non_convex_kind(kb)) {
		if (kb == ShapeKind::TriangleMesh) collide_convex_with_mesh(a, b, ctx);
		else if (kb == ShapeKind::HeightField) collide_convex_with_heightfield(a, b, ctx);
		else collide_convex_with_sdf(a, b, ctx);
	} else if (is_non_convex_kind(ka) && is_convex_kind(kb)) {
		const std::size_t start = ctx.out->size();
		collide_leaf_pair(b, a, ctx.swapped());
		for (std::size_t i = start; i < ctx.out->size(); ++i) {
			ContactManifold &m = (*ctx.out)[i];
			std::swap(m.slot_a, m.slot_b); std::swap(m.sub_a, m.sub_b); m.normal = -m.normal;
			for (uint32_t k = 0u; k < m.point_count; ++k) {
				std::swap(m.points[k].local_a, m.points[k].local_b);
				m.points[k].feature_id = hash_feature(m.sub_a, m.sub_b, k);
			}
		}
	}
}

[[nodiscard]] bool manifold_less(const ContactManifold &x, const ContactManifold &y) noexcept {
	if (x.slot_a != y.slot_a) return x.slot_a < y.slot_a;
	if (x.slot_b != y.slot_b) return x.slot_b < y.slot_b;
	if (x.sub_a.bits != y.sub_a.bits) return x.sub_a.bits < y.sub_a.bits;
	if (x.sub_b.bits != y.sub_b.bits) return x.sub_b.bits < y.sub_b.bits;
	if (x.normal.x() != y.normal.x()) return x.normal.x() < y.normal.x();
	if (x.normal.y() != y.normal.y()) return x.normal.y() < y.normal.y();
	if (x.normal.z() != y.normal.z()) return x.normal.z() < y.normal.z();
	return x.points[0].penetration < y.points[0].penetration;
}
struct alignas(BOIL_CACHE_LINE_SIZE) ChunkOutput { core::AlignedBuffer<ContactManifold> manifolds; };
} // namespace

void Narrowphase::collide_pair(
	const BroadPhasePair &pair, const matter::BodyStore &bodies, const ShapeStore &shapes,
	const matter::MaterialTable &materials, core::AlignedBuffer<ContactManifold> &out_manifolds) const noexcept {
	if (pair.slot_a >= bodies.size() || pair.slot_b >= bodies.size() || pair.slot_a == pair.slot_b) return;
	const ShapeHandle sh_a = bodies.shapes()[pair.slot_a], sh_b = bodies.shapes()[pair.slot_b];
	const ShapeRecord *rec_a = shapes.find(sh_a), *rec_b = shapes.find(sh_b);
	if (!rec_a || !rec_b || rec_a->kind == ShapeKind::Empty || rec_b->kind == ShapeKind::Empty) return;

	// Anchor local FP32 math at pos_a via exact integer-cell SpacePos subtraction (NUM-11).
	const SpacePos base_origin = bodies.positions()[pair.slot_a];
	const math::SimdDVec3 rel_pos = bodies.positions()[pair.slot_b] - base_origin;
	const SimdMat44 root_a = SimdMat44::from_rotation_translation(bodies.rotations()[pair.slot_a].to_quat_f32(), SimdVec3::zero());
	const SimdMat44 root_b = SimdMat44::from_rotation_translation(bodies.rotations()[pair.slot_b].to_quat_f32(), rel_pos.to_vec3f());
	const LocalBounds bounds_a = compute_world_bounds(rec_a->local_bounds, root_a);
	const LocalBounds bounds_b = compute_world_bounds(rec_b->local_bounds, root_b);
	const bool unb_a = is_unbounded_kind(rec_a->kind), unb_b = is_unbounded_kind(rec_b->kind);
	if (!unb_a && !unb_b && (!bounds_a.is_valid() || !bounds_b.is_valid() || !pad_bounds(bounds_a, m_config.contact_slop).overlaps(bounds_b))) return;

	const uint32_t max_depth = std::min(m_config.max_hierarchy_depth, kMaxPathDepth);
	const LocalBounds wide{SimdVec3::splat(-1.0e20f), SimdVec3::splat(1.0e20f)};
	LeafShape leaves_a[kMaxLeafItems], leaves_b[kMaxLeafItems];
	uint32_t count_a = 0u, count_b = 0u;
	SubShapePath empty_path;
	collect_leaves(sh_a, ShapeTransform::from_rigid(root_a), empty_path, unb_b ? wide : bounds_b, m_config.contact_slop, max_depth, shapes, leaves_a, count_a, kMaxLeafItems);
	collect_leaves(sh_b, ShapeTransform::from_rigid(root_b), empty_path, unb_a ? wide : bounds_a, m_config.contact_slop, max_depth, shapes, leaves_b, count_b, kMaxLeafItems);

	const PairCtx ctx{pair.slot_a, pair.slot_b, base_origin, bodies.materials()[pair.slot_a], bodies.materials()[pair.slot_b], &shapes, &materials, &m_config, &out_manifolds};
	const std::size_t pair_start = out_manifolds.size();
	for (uint32_t ia = 0u; ia < count_a; ++ia) {
		for (uint32_t ib = 0u; ib < count_b; ++ib) {
			if (out_manifolds.size() - pair_start >= m_config.max_manifolds_per_pair) return;
			if (!is_unbounded_kind(leaves_a[ia].record->kind) && !is_unbounded_kind(leaves_b[ib].record->kind) &&
			    !pad_bounds(leaves_a[ia].world_bounds, m_config.contact_slop).overlaps(leaves_b[ib].world_bounds)) continue;
			collide_leaf_pair(leaves_a[ia], leaves_b[ib], ctx);
		}
	}
}

void Narrowphase::collide_pairs(
	std::span<const BroadPhasePair> pairs, const matter::BodyStore &bodies, const ShapeStore &shapes,
	const matter::MaterialTable &materials, core::AlignedBuffer<ContactManifold> &out_manifolds,
	substrate::JobScheduler *scheduler) const noexcept {
	out_manifolds.clear();
	if (pairs.empty()) return;
	const uint32_t grain = std::max(1u, m_config.parallel_grain_size);
	const uint32_t pair_count = static_cast<uint32_t>(pairs.size());
	core::AlignedBuffer<ChunkOutput, BOIL_CACHE_LINE_SIZE> chunks;
	if (scheduler != nullptr && pair_count >= grain && chunks.try_resize((pair_count + grain - 1u) / grain) == ErrorCode::Ok) {
		const uint32_t num_chunks = static_cast<uint32_t>(chunks.size());
		scheduler->parallel_for(num_chunks, 1u, [&](uint32_t begin, uint32_t end) {
			for (uint32_t c = begin; c < end; ++c) {
				const uint32_t p0 = c * grain, p1 = std::min(p0 + grain, pair_count);
				for (uint32_t pi = p0; pi < p1; ++pi) collide_pair(pairs[pi], bodies, shapes, materials, chunks[c].manifolds);
			}
		});
		std::size_t total = 0u;
		for (uint32_t c = 0u; c < num_chunks; ++c) total += chunks[c].manifolds.size();
		(void)out_manifolds.try_reserve(total);
		for (uint32_t c = 0u; c < num_chunks; ++c) {
			for (const ContactManifold &m : chunks[c].manifolds) (void)out_manifolds.try_push_back(m);
		}
	} else {
		for (const BroadPhasePair &pair : pairs) collide_pair(pair, bodies, shapes, materials, out_manifolds);
	}
	std::sort(out_manifolds.begin(), out_manifolds.end(), manifold_less);
}

} // namespace boil::spatial

// Boil Physics Engine — Layer 4 Non-Virtual Parallel Space Narrowphase
// SPDX-License-Identifier: MIT

#include "L4_spatial/narrowphase.hpp"

#include "L2_geometry/box_box_sat_neon.hpp"
#include "L2_geometry/convex_hull.hpp"
#include "L2_geometry/gjk_epa.hpp"
#include "L2_geometry/primitives.hpp"
#include "L4_spatial/narrowphase_batch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace boil::spatial {
namespace np_detail {
uint32_t extract_supporting_face_raw(
	const geom::ShapeRecord &rec, const geom::ShapeStore &shapes, const math::SimdMat44 &mat, bool is_rigid,
	const geom::ConvexPrimitive *prim_override, math::SimdVec3 world_dir, math::SimdVec3 *out_verts,
	uint32_t max_verts, math::SimdVec3 &out_normal) noexcept;

void collide_convex_vs_nonconvex(
	uint32_t slot_a, uint32_t slot_b, matter::SpacePos base_origin, math::SimdDVec3 b_rel_origin, math::DQuat b_rot,
	MaterialId mat_a, MaterialId mat_b,
	const geom::ShapeStore &shapes, const matter::MaterialTable &materials, const NarrowphaseConfig &cfg,
	core::AlignedBuffer<ContactManifold> &out, const geom::ShapeRecord &rec_a, const math::SimdMat44 &tf_a_mat,
	bool tf_a_is_rigid, const geom::ConvexPrimitive &baked_a, const math::SimdMat44 &baked_tf_a, bool has_baked_a,
	const geom::LocalBounds &bounds_a, SubShapeId sub_a, const geom::ShapeRecord &rec_b, const math::SimdMat44 &tf_b_mat, bool tf_b_is_rigid,
	const math::SimdMat44 &tf_b_inv_mat, const math::SimdMat44 &tf_b_normal_mat,
	const geom::CompoundLayout *const *b_layouts, const uint32_t *b_children, uint32_t b_depth) noexcept;

void try_capsule_face_manifold(
	const geom::ShapeRecord &cap_rec, const math::SimdMat44 &cap_tf, const geom::ConvexPrimitive &cap_prim,
	const geom::ShapeRecord &face_rec, const math::SimdMat44 &face_tf, bool face_is_rigid,
	const geom::ConvexPrimitive *face_prim_override, const geom::ShapeStore &shapes,
	math::SimdVec3 epa_normal, bool cap_is_a, float slop, geom::ContactPatch &io_patch) noexcept;
} // namespace np_detail

namespace {
using geom::ContactPatch; using geom::ConvexHull; using geom::ConvexPrimitive; using geom::LocalBounds;
using geom::ShapeKind; using geom::ShapeRecord; using geom::ShapeStore; using geom::SupportFn;
using math::SimdMat44; using math::SimdQuat; using math::SimdVec3; using matter::SpacePos;

constexpr uint32_t kMaxPathDepth = 16u;
constexpr uint32_t kMaxFaceVerts = 24u;
constexpr uint32_t kMaxClusterPts = 32u;
constexpr uint32_t kMaxLeafItems = 64u;
constexpr float kEps = 1.0e-6f;

[[nodiscard]] BOIL_FORCE_INLINE float clampf(float v, float lo, float hi) noexcept { return std::max(lo, std::min(v, hi)); }
[[nodiscard]] BOIL_FORCE_INLINE bool is_unit_scale(SimdVec3 s) noexcept {
	return std::abs(s.x() - 1.0f) <= 1.0e-5f && std::abs(s.y() - 1.0f) <= 1.0e-5f && std::abs(s.z() - 1.0f) <= 1.0e-5f;
}
[[nodiscard]] BOIL_FORCE_INLINE bool is_convex_kind(ShapeKind k) noexcept { return k >= ShapeKind::Sphere && k <= ShapeKind::ConvexHull; }
[[nodiscard]] BOIL_FORCE_INLINE bool is_polyhedral_kind(ShapeKind k) noexcept {
	return k == ShapeKind::Box || k == ShapeKind::Triangle || k == ShapeKind::ConvexHull ||
	       k == ShapeKind::Cylinder || k == ShapeKind::TaperedCylinder;
}
[[nodiscard]] BOIL_FORCE_INLINE bool is_primitive_kind(ShapeKind k) noexcept { return k >= ShapeKind::Sphere && k <= ShapeKind::Plane; }
[[nodiscard]] BOIL_FORCE_INLINE bool is_simple_fast_kind(ShapeKind k) noexcept { return k == ShapeKind::Sphere || k == ShapeKind::Box || k == ShapeKind::Capsule; }
[[nodiscard]] BOIL_FORCE_INLINE bool is_non_convex_kind(ShapeKind k) noexcept { return k == ShapeKind::TriangleMesh || k == ShapeKind::HeightField || k == ShapeKind::SdfVolume || k == ShapeKind::SphericalTerrain; }
[[nodiscard]] BOIL_FORCE_INLINE bool is_unbounded_kind(ShapeKind k) noexcept { return k == ShapeKind::Plane || k == ShapeKind::SdfVolume; }
[[nodiscard]] bool is_unbounded_shape(const ShapeStore &shapes, ShapeHandle h, int depth = 0) noexcept {
	if (depth >= static_cast<int>(kMaxPathDepth)) return false;
	const ShapeRecord *rec = shapes.find(h);
	if (!rec || rec->kind == ShapeKind::Empty) return false;
	if (is_unbounded_kind(rec->kind)) return true;
	if (rec->kind == ShapeKind::Scaled || rec->kind == ShapeKind::Transformed || rec->kind == ShapeKind::OffsetCom) {
		return is_unbounded_shape(shapes, rec->decorator.child, depth + 1);
	}
	if (rec->kind == ShapeKind::Compound) {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (!comp) return false;
		for (uint32_t i = 0u; i < comp->child_count(); ++i) if (comp->is_child_enabled(i) && is_unbounded_shape(shapes, comp->child(i).shape, depth + 1)) return true;
	}
	return false;
}
[[nodiscard]] BOIL_FORCE_INLINE bool is_composite_kind(ShapeKind k) noexcept {
	return k == ShapeKind::Compound || k == ShapeKind::Transformed || k == ShapeKind::OffsetCom || k == ShapeKind::Scaled;
}
[[nodiscard]] BOIL_FORCE_INLINE ContactPatch swap_patch(ContactPatch p) noexcept {
	p.normal = -p.normal;
	for (uint32_t i = 0u; i < p.count; ++i) std::swap(p.points_a[i], p.points_b[i]);
	return p;
}
[[nodiscard]] BOIL_FORCE_INLINE LocalBounds pad_bounds(const LocalBounds &b, float m) noexcept { return {b.min - SimdVec3::splat(m), b.max + SimdVec3::splat(m)}; }

// Arvo's exact rotated AABB transform (3 basis abs-products instead of 8 corner transforms).
[[nodiscard]] BOIL_FORCE_INLINE LocalBounds compute_world_bounds(const LocalBounds &lb, const SimdMat44 &m) noexcept {
	if (!lb.is_valid()) return LocalBounds::empty();
	const SimdVec3 c = m.transform_point(lb.center());
	const SimdVec3 h = lb.half_extents();
	const SimdVec3 he = SimdVec3(m.c[0]).abs() * h.x() +
	                    SimdVec3(m.c[1]).abs() * h.y() +
	                    SimdVec3(m.c[2]).abs() * h.z();
	return {c - he, c + he};
}

[[nodiscard]] bool try_collide_fast_primitive(
	const ConvexPrimitive &pa, const SimdMat44 &tf_a, const ConvexPrimitive &pb, const SimdMat44 &tf_b,
	float slop, ContactPatch &out_patch) noexcept {
	const ShapeKind ka = pa.kind, kb = pb.kind;
	if (ka == ShapeKind::Sphere) {
		if (kb == ShapeKind::Sphere) { out_patch = geom::collide_sphere_sphere(pa.data.sphere, tf_a, pb.data.sphere, tf_b); return true; }
		if (kb == ShapeKind::Box) { out_patch = geom::collide_sphere_box(pa.data.sphere, tf_a, pb.data.box, tf_b); return true; }
		if (kb == ShapeKind::Capsule) { out_patch = geom::collide_sphere_capsule(pa.data.sphere, tf_a, pb.data.capsule, tf_b); return true; }
	} else if (kb == ShapeKind::Sphere) {
		if (ka == ShapeKind::Box) { out_patch = swap_patch(geom::collide_sphere_box(pb.data.sphere, tf_b, pa.data.box, tf_a)); return true; }
		if (ka == ShapeKind::Capsule) { out_patch = swap_patch(geom::collide_sphere_capsule(pb.data.sphere, tf_b, pa.data.capsule, tf_a)); return true; }
	} else if (ka == ShapeKind::Capsule && kb == ShapeKind::Capsule) {
		out_patch = geom::collide_capsule_capsule(pa.data.capsule, tf_a, pb.data.capsule, tf_b); return true;
	} else if (ka == ShapeKind::Box && kb == ShapeKind::Box) {
		return geom::collide_box_box_rounded_sat_neon(pa.data.box, tf_a, pb.data.box, tf_b, slop, out_patch);
	}
	return false;
}

struct PairCtx {
	uint32_t slot_a = kInvalidIndex, slot_b = kInvalidIndex;
	SpacePos base_origin = SpacePos::origin();
	math::SimdDVec3 rel_a = math::SimdDVec3::zero(), rel_b = math::SimdDVec3::zero();
	math::DQuat rot_a = math::DQuat::identity(), rot_b = math::DQuat::identity();
	MaterialId mat_a = kDefaultMaterialId, mat_b = kDefaultMaterialId;
	const ShapeStore *shapes = nullptr;
	const matter::MaterialTable *materials = nullptr;
	const NarrowphaseConfig *cfg = nullptr;
	core::AlignedBuffer<ContactManifold> *out = nullptr;
	[[nodiscard]] PairCtx swapped() const noexcept { return {slot_b, slot_a, base_origin, rel_b, rel_a, rot_b, rot_a, mat_b, mat_a, shapes, materials, cfg, out}; }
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
	MaterialId material_id = kInvalidIndex;
};

[[nodiscard]] bool try_bake_primitive(const ShapeRecord &rec, const ShapeTransform &tf, ConvexPrimitive &out_p, SimdMat44 &out_tf) noexcept {
	if (!is_primitive_kind(rec.kind)) return false;
	if (tf.is_rigid) { out_p = rec.primitive; out_tf = tf.rigid; return true; }
	if (!tf.is_diag_scaled) return false;
	const SimdVec3 sa = tf.scale.abs();
	if (sa.x() <= kEps || sa.y() <= kEps || sa.z() <= kEps) return false;
	const float max_s = std::max(sa.x(), std::max(sa.y(), sa.z()));
	const float tol = 1.0e-5f * std::max(1.0e-3f, max_s);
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
	ShapeHandle handle, const ShapeTransform &tf, const SubShapePath &path, MaterialId inherited_mat,
	const LocalBounds &filter_world, float slop, uint32_t max_depth,
	const ShapeStore &shapes, LeafShape *out_leaves, uint32_t &io_count, uint32_t max_out) noexcept {
	if (io_count >= max_out || path.depth > max_depth) return;
	const ShapeRecord *rec = shapes.find(handle);
	if (!rec || rec->kind == ShapeKind::Empty) return;
	const auto &dec = rec->decorator;
	if (rec->kind == ShapeKind::Transformed || rec->kind == ShapeKind::OffsetCom || rec->kind == ShapeKind::Scaled) {
		const ShapeTransform next_tf = (rec->kind == ShapeKind::Transformed) ? tf.apply_rigid(dec.translation, dec.rotation)
			: ((rec->kind == ShapeKind::OffsetCom) ? tf.apply_offset(-dec.com_offset) : tf.apply_scale(dec.scale));
		collect_leaves(dec.child, next_tf, path, inherited_mat, filter_world, slop, max_depth, shapes, out_leaves, io_count, max_out);
		return;
	}
	if (rec->kind == ShapeKind::Compound) {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (!comp || comp->empty() || path.depth >= kMaxPathDepth || path.depth >= max_depth) return;
		auto visit_child = [&](uint32_t child_idx) noexcept {
			if (io_count >= max_out) return false;
			const geom::CompoundChild &ch = comp->child(child_idx);
			SubShapePath cp = path;
			cp.layouts[cp.depth] = comp;
			cp.children[cp.depth++] = child_idx;
			ShapeTransform ctf = tf.apply_rigid(ch.pos, ch.rot);
			if (!is_unit_scale(ch.scale)) ctf = ctf.apply_scale(ch.scale);
			const MaterialId child_mat = (ch.material_id != kInvalidIndex) ? ch.material_id : inherited_mat;
			collect_leaves(ch.shape, ctf, cp, child_mat, filter_world, slop, max_depth, shapes, out_leaves, io_count, max_out);
			return io_count < max_out;
		};
		if (is_unbounded_shape(shapes, handle, static_cast<int>(path.depth)) ||
		    comp->child_count() <= 8u || comp->bvh().empty()) {
			for (uint32_t i = 0u; i < comp->child_count(); ++i) if (comp->is_child_enabled(i) && !visit_child(i)) break;
		} else {
			const LocalBounds qlocal = compute_world_bounds(pad_bounds(filter_world, slop), tf.inv_mat());
			comp->query_aabb(qlocal, visit_child);
		}
		return;
	}
	LeafShape leaf{rec, tf, path, compute_world_bounds(rec->local_bounds, tf.mat), {}, SimdMat44::identity(), false, inherited_mat};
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

[[nodiscard]] SimdVec3 poly_normal(const SimdVec3 *v, uint32_t n, SimdVec3 fallback) noexcept {
	SimdVec3 acc = SimdVec3::zero();
	for (uint32_t i = 0u; i < n; ++i) {
		const SimdVec3 &a = v[i], &b = v[(i + 1u) % n];
		acc += SimdVec3((a.y() - b.y()) * (a.z() + b.z()), (a.z() - b.z()) * (a.x() + b.x()), (a.x() - b.x()) * (a.y() + b.y()));
	}
	return acc.normalized_or(fallback);
}

[[nodiscard]] ContactPatch collide_convex_vs_plane(const LeafShape &convex, const ShapeStore &shapes, const LeafShape &plane_lf, float slop) noexcept {
	const geom::PlaneDesc &pl = plane_lf.record->primitive.data.plane;
	const SimdVec3 n_local = pl.normal.normalized_or(SimdVec3::unit_y());
	const SimdVec3 n_world = plane_lf.tf.transform_normal(n_local, plane_lf.tf.normal_mat());
	const SimdVec3 p0 = plane_lf.tf.mat.transform_point(-n_local * pl.constant), patch_n = -n_world;
	SimdVec3 ca[kMaxClusterPts], cb[kMaxClusterPts]; float cd[kMaxClusterPts]; uint32_t cn = 0u;
	auto add_pt = [&](SimdVec3 pa) noexcept {
		const float sd = SimdVec3::dot(n_world, pa - p0);
		if (sd > slop) return;
		const float d = std::max(0.0f, -sd);
		if (cn < kMaxClusterPts) { ca[cn] = pa; cb[cn] = pa - n_world * sd; cd[cn++] = d; return; }
		uint32_t mi = 0u; for (uint32_t k = 1u; k < cn; ++k) if (cd[k] < cd[mi]) mi = k;
		if (d > cd[mi] + 1.0e-4f) { ca[mi] = pa; cb[mi] = pa - n_world * sd; cd[mi] = d; }
	};
	const ShapeKind ck = convex.record->kind;
	if (ck == ShapeKind::Cylinder || ck == ShapeKind::TaperedCylinder) {
		SimdVec3 fv[8], fn = SimdVec3::zero();
		const uint32_t fc = np_detail::extract_supporting_face_raw(*convex.record, shapes,
			convex.has_baked_prim ? convex.baked_tf : convex.tf.mat, convex.has_baked_prim || convex.tf.is_rigid,
			convex.has_baked_prim ? &convex.baked_prim : nullptr, patch_n, fv, 8u, fn);
		for (uint32_t i = 0u; i < fc; ++i) add_pt(fv[i]);
		if (cn > 0u) { ContactPatch patch; geom::reduce_manifold_to_4(ca, cb, cd, cn, patch_n, patch); return patch; }
	}
	if (convex.has_baked_prim && plane_lf.tf.is_rigid) return geom::collide_convex_plane(convex.baked_prim, convex.baked_tf, pl, plane_lf.tf.rigid, slop);
	if (ck == ShapeKind::Capsule || ck == ShapeKind::TaperedCapsule) {
		const auto &d = convex.record->primitive.data;
		const float hh = (ck == ShapeKind::Capsule) ? d.capsule.half_height : d.tapered_capsule.half_height;
		const float rt = (ck == ShapeKind::Capsule) ? d.capsule.radius : d.tapered_capsule.top_radius;
		const float rb = (ck == ShapeKind::Capsule) ? d.capsule.radius : d.tapered_capsule.bottom_radius;
		const SimdVec3 mtd = convex.tf.mat.transposed_3x3().transform_dir(patch_n);
		const SimdVec3 rdir = (mtd.length() > 1.0e-8f) ? convex.tf.mat.transform_dir(mtd / mtd.length()) : patch_n;
		add_pt(convex.tf.mat.transform_point(SimdVec3(0.0f, hh, 0.0f)) + rdir * rt);
		add_pt(convex.tf.mat.transform_point(SimdVec3(0.0f, -hh, 0.0f)) + rdir * rb);
		if (cn > 0u) { ContactPatch patch; geom::reduce_manifold_to_4(ca, cb, cd, cn, patch_n, patch); return patch; }
	}
	const SimdVec3 deepest = AffineConvexSupport{&convex, &shapes}.as_support()(patch_n);
	if (SimdVec3::dot(n_world, deepest - p0) > slop) return ContactPatch{};
	add_pt(deepest);
	if (ck == ShapeKind::ConvexHull) {
		const ConvexHull *hull = shapes.hull(convex.record->payload_index);
		if (!hull || !hull->valid()) return ContactPatch{};
		const float r = convex.tf.is_rigid ? hull->convex_radius() : 0.0f;
		for (const SimdVec3 v : hull->vertices()) add_pt(convex.tf.mat.transform_point(v) + patch_n * r);
	}
	ContactPatch patch; geom::reduce_manifold_to_4(ca, cb, cd, cn, patch_n, patch); return patch;
}

[[nodiscard]] ContactPatch collide_convex_leaves(const LeafShape &a, const LeafShape &b, const ShapeStore &shapes, float slop) noexcept {
	if (a.record->kind == ShapeKind::Plane && b.record->kind == ShapeKind::Plane) return ContactPatch{};
	if (b.record->kind == ShapeKind::Plane) return collide_convex_vs_plane(a, shapes, b, slop);
	if (a.record->kind == ShapeKind::Plane) return swap_patch(collide_convex_vs_plane(b, shapes, a, slop));
	if (a.has_baked_prim && b.has_baked_prim) {
		ContactPatch fast_patch;
		if (try_collide_fast_primitive(a.baked_prim, a.baked_tf, b.baked_prim, b.baked_tf, slop, fast_patch)) return fast_patch;
	}
	const AffineConvexSupport sa{&a, &shapes}, sb{&b, &shapes};
	const SimdVec3 init_dir = (b.world_bounds.center() - a.world_bounds.center()).normalized_or(SimdVec3::unit_x());
	const geom::GjkResult gjk = geom::gjk_closest_points(sa.as_support(), sb.as_support(), init_dir);
	if (!gjk.intersecting) {
		if (gjk.distance > slop) return ContactPatch{};
		return ContactPatch{gjk.separating_axis.normalized_or(init_dir), 0.0f, 1u, {gjk.point_a}, {gjk.point_b}};
	}
	const geom::EpaResult epa = geom::epa_penetration(sa.as_support(), sb.as_support(), gjk);
	if (!epa.valid) return ContactPatch{};
	ContactPatch patch{epa.normal, epa.penetration, 1u, {epa.point_a}, {epa.point_b}};

	const bool a_cap = (a.record->kind == ShapeKind::Capsule || a.record->kind == ShapeKind::TaperedCapsule);
	const bool b_cap = (b.record->kind == ShapeKind::Capsule || b.record->kind == ShapeKind::TaperedCapsule);
	if ((a_cap && is_polyhedral_kind(b.record->kind)) || (b_cap && is_polyhedral_kind(a.record->kind))) {
		const LeafShape &cl = a_cap ? a : b, &fl = a_cap ? b : a;
		np_detail::try_capsule_face_manifold(
			*cl.record, cl.has_baked_prim ? cl.baked_tf : cl.tf.mat, cl.has_baked_prim ? cl.baked_prim : cl.record->primitive,
			*fl.record, fl.has_baked_prim ? fl.baked_tf : fl.tf.mat, fl.has_baked_prim || fl.tf.is_rigid,
			fl.has_baked_prim ? &fl.baked_prim : nullptr, shapes, epa.normal, a_cap, slop, patch);
	}
	if (is_polyhedral_kind(a.record->kind) && is_polyhedral_kind(b.record->kind)) {
		SimdVec3 fa_v[kMaxFaceVerts], fb_v[kMaxFaceVerts];
		SimdVec3 fa_n = SimdVec3::zero(), fb_n = SimdVec3::zero();
		const uint32_t fa_c = np_detail::extract_supporting_face_raw(
			*a.record, shapes, a.has_baked_prim ? a.baked_tf : a.tf.mat, a.has_baked_prim || a.tf.is_rigid,
			a.has_baked_prim ? &a.baked_prim : nullptr, epa.normal, fa_v, kMaxFaceVerts, fa_n);
		const uint32_t fb_c = np_detail::extract_supporting_face_raw(
			*b.record, shapes, b.has_baked_prim ? b.baked_tf : b.tf.mat, b.has_baked_prim || b.tf.is_rigid,
			b.has_baked_prim ? &b.baked_prim : nullptr, -epa.normal, fb_v, kMaxFaceVerts, fb_n);
		const float align_a = (fa_c >= 3u) ? SimdVec3::dot(fa_n, epa.normal) : -1.0f;
		const float align_b = (fb_c >= 3u) ? SimdVec3::dot(fb_n, -epa.normal) : -1.0f;
		if (std::max(align_a, align_b) >= 0.85f && fa_c >= 3u && fb_c >= 3u) {
			const bool ref_is_a = (align_a >= align_b);
			const SimdVec3 *rf_v = ref_is_a ? fa_v : fb_v, *inc_v = ref_is_a ? fb_v : fa_v;
			const uint32_t rf_c = ref_is_a ? fa_c : fb_c, inc_c = ref_is_a ? fb_c : fa_c;
			const SimdVec3 rf_n = ref_is_a ? fa_n : fb_n;
			SimdVec3 clipped[kMaxClusterPts], ca[kMaxClusterPts], cb[kMaxClusterPts];
			float cd[kMaxClusterPts];
			const uint32_t clip_n = geom::clip_polygon_against_face(inc_v, inc_c, rf_v, rf_c, rf_n, clipped, kMaxClusterPts);
			uint32_t cn = 0u;
			float max_d = 0.0f;
			for (uint32_t i = 0u; i < clip_n && cn < kMaxClusterPts; ++i) {
				const float depth = SimdVec3::dot(rf_v[0] - clipped[i], rf_n);
				if (depth < -slop) continue;
				const SimdVec3 on_ref = clipped[i] + rf_n * depth;
				ca[cn] = ref_is_a ? on_ref : clipped[i];
				cb[cn] = ref_is_a ? clipped[i] : on_ref;
				cd[cn] = std::max(0.0f, depth);
				max_d = std::max(max_d, cd[cn++]);
			}
			if (cn > 0u && max_d <= epa.penetration * 1.15f + slop) {
				geom::reduce_manifold_to_4(ca, cb, cd, cn, ref_is_a ? rf_n : -rf_n, patch);
			}
		}
	}
	return patch;
}

void emit_patch(
	const PairCtx &ctx, SubShapeId sub_a, SubShapeId sub_b,
	const ContactPatch &patch, const matter::CombinedMaterial &mat,
	MaterialId mat_a, MaterialId mat_b) noexcept {
	if (patch.count == 0u) return;
	ContactManifold m;
	m.slot_a = ctx.slot_a; m.slot_b = ctx.slot_b;
	m.sub_a = sub_a; m.sub_b = sub_b;
	m.base_origin = ctx.base_origin; m.normal = patch.normal;
	m.point_count = std::min(patch.count, ContactManifold::kMaxPoints);
	for (uint32_t i = 0u; i < m.point_count; ++i) {
		m.points[i].local_a = patch.points_a[i];
		m.points[i].local_b = patch.points_b[i];
		m.points[i].penetration = std::max(0.0f, SimdVec3::dot(patch.points_a[i] - patch.points_b[i], patch.normal));
		m.points[i].feature_id = (patch.feature_ids[i] != 0u)
			? patch.feature_ids[i]
			: np_batch::hash_feature_fast(sub_a, sub_b, m.points[i].local_a, m.points[i].local_b);
	}
	m.friction_static = mat.friction_static; m.friction_kinetic = mat.friction_kinetic; m.restitution = mat.restitution;
	m.friction_rolling = mat.friction_rolling; m.friction_spin = mat.friction_spin;
	m.mat_a = mat_a; m.mat_b = mat_b;
	(void)ctx.out->try_push_back(m);
}

void collide_leaf_pair(const LeafShape &a, const LeafShape &b, const PairCtx &ctx) noexcept {
	const MaterialId eff_mat_a = (a.material_id != kInvalidIndex) ? a.material_id : ctx.mat_a;
	const MaterialId eff_mat_b = (b.material_id != kInvalidIndex) ? b.material_id : ctx.mat_b;
	const ShapeKind ka = a.record->kind, kb = b.record->kind;
	if (is_convex_kind(ka) && is_convex_kind(kb)) {
		const ContactPatch patch = collide_convex_leaves(a, b, *ctx.shapes, ctx.cfg->contact_slop);
		if (patch.count > 0u) emit_patch(ctx, a.path.encode(), b.path.encode(), patch, ctx.materials->combine(eff_mat_a, eff_mat_b), eff_mat_a, eff_mat_b);
	} else if (is_convex_kind(ka) && ka != ShapeKind::Plane && is_non_convex_kind(kb)) {
		np_detail::collide_convex_vs_nonconvex(
			ctx.slot_a, ctx.slot_b, ctx.base_origin, ctx.rel_b, ctx.rot_b, eff_mat_a, eff_mat_b,
			*ctx.shapes, *ctx.materials, *ctx.cfg, *ctx.out,
			*a.record, a.tf.mat, a.tf.is_rigid, a.baked_prim, a.baked_tf, a.has_baked_prim,
			a.world_bounds, a.path.encode(),
			*b.record, b.tf.mat, b.tf.is_rigid, b.tf.inv_mat(), b.tf.normal_mat(),
			b.path.layouts, b.path.children, b.path.depth);
	} else if (is_non_convex_kind(ka) && is_convex_kind(kb) && kb != ShapeKind::Plane) {
		const std::size_t start = ctx.out->size();
		collide_leaf_pair(b, a, ctx.swapped());
		for (std::size_t i = start; i < ctx.out->size(); ++i) {
			ContactManifold &m = (*ctx.out)[i];
			std::swap(m.slot_a, m.slot_b); std::swap(m.sub_a, m.sub_b); std::swap(m.mat_a, m.mat_b); m.normal = -m.normal;
			for (uint32_t k = 0u; k < m.point_count; ++k) {
				std::swap(m.points[k].local_a, m.points[k].local_b);
				m.points[k].feature_id = np_batch::hash_feature_fast(m.sub_a, m.sub_b, m.points[k].local_a, m.points[k].local_b);
			}
		}
	}
}

[[nodiscard]] bool eval_sub_shape_support(
	ShapeHandle handle, SubShapeId sub, const ShapeTransform &tf,
	const ShapeStore &shapes, SimdVec3 world_dir, SimdVec3 &out_pt, uint32_t depth = 0u) noexcept {
	if (depth >= kMaxPathDepth) return false;
	const ShapeRecord *rec = shapes.find(handle);
	if (!rec || rec->kind == ShapeKind::Empty) return false;
	const auto &dec = rec->decorator;
	if (rec->kind == ShapeKind::Transformed) {
		return eval_sub_shape_support(dec.child, sub, tf.apply_rigid(dec.translation, dec.rotation), shapes, world_dir, out_pt, depth + 1u);
	}
	if (rec->kind == ShapeKind::OffsetCom) {
		return eval_sub_shape_support(dec.child, sub, tf.apply_offset(-dec.com_offset), shapes, world_dir, out_pt, depth + 1u);
	}
	if (rec->kind == ShapeKind::Scaled) {
		return eval_sub_shape_support(dec.child, sub, tf.apply_scale(dec.scale), shapes, world_dir, out_pt, depth + 1u);
	}
	if (rec->kind == ShapeKind::Compound) {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (!comp) return false;
		SubShapeId rest = SubShapeId::empty();
		const uint32_t child_idx = comp->decode_child_sub_shape(sub, &rest);
		if (child_idx >= comp->child_count()) return false;
		const geom::CompoundChild &ch = comp->child(child_idx);
		ShapeTransform ctf = tf.apply_rigid(ch.pos, ch.rot);
		if (!is_unit_scale(ch.scale)) ctf = ctf.apply_scale(ch.scale);
		return eval_sub_shape_support(ch.shape, rest, ctf, shapes, world_dir, out_pt, depth + 1u);
	}
	const SimdVec3 ld = tf.mat.transposed_3x3().transform_dir(world_dir);
	if (rec->kind == ShapeKind::ConvexHull) {
		const ConvexHull *hull = shapes.hull(rec->payload_index);
		if (!hull || !hull->valid()) return false;
		out_pt = tf.mat.transform_point(hull->support_point(ld));
		if (tf.is_rigid && hull->convex_radius() > 0.0f) out_pt += world_dir * hull->convex_radius();
		return true;
	}
	if (is_primitive_kind(rec->kind)) {
		ConvexPrimitive baked{}; SimdMat44 btf = SimdMat44::identity();
		out_pt = try_bake_primitive(*rec, tf, baked, btf)
			? geom::support_point_world(baked, btf, world_dir)
			: tf.mat.transform_point(geom::support_point(rec->primitive, ld));
		return true;
	}
	return false;
}

/// Guards discrete contacts between a dynamic body (including compounds / offset-COM shapes)
/// and a thin static box (he < 0.5 m, aspect > 2:1) so a child past the wall midplane cannot
/// flip the contact normal outward and blast the body out the back face.
void guard_thin_wall_manifolds(
	uint32_t slot_a, uint32_t slot_b, const matter::BodyStore &bodies, const ShapeStore &shapes,
	core::AlignedBuffer<ContactManifold> &out, std::size_t pair_start) noexcept {
	if (out.size() <= pair_start) return;
	const auto mtypes = bodies.motion_types();
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static);
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const bool a_stat = (mtypes[slot_a] == kStatic), b_stat = (mtypes[slot_b] == kStatic);
	const bool a_dyn = (mtypes[slot_a] == kDynamic), b_dyn = (mtypes[slot_b] == kDynamic);
	if (!((a_stat && b_dyn) || (b_stat && a_dyn))) return;
	const bool dyn_is_b = b_dyn;
	const uint32_t wall_slot = dyn_is_b ? slot_a : slot_b;
	const uint32_t dyn_slot = dyn_is_b ? slot_b : slot_a;
	const ShapeRecord *wall_rec = shapes.find(bodies.shapes()[wall_slot]);
	if (wall_rec == nullptr || wall_rec->kind != ShapeKind::Box) return;
	const SimdVec3 he = wall_rec->primitive.data.box.half_extents;
	const float h_arr[3] = {he.x(), he.y(), he.z()};
	int ax = (h_arr[1] < h_arr[0]) ? 1 : 0; if (h_arr[2] < h_arr[ax]) ax = 2;
	const int a1 = (ax + 1) % 3, a2 = (ax + 2) % 3;
	if (h_arr[ax] >= 0.5f || std::max(h_arr[a1], h_arr[a2]) <= 2.0f * h_arr[ax]) return;
	const math::DQuat wall_rot = bodies.rotations()[wall_slot];
	auto axis_vec = [](int i) noexcept -> math::SimdDVec3 {
		return (i == 0) ? math::SimdDVec3::unit_x() : (i == 1) ? math::SimdDVec3::unit_y() : math::SimdDVec3::unit_z();
	};
	const math::SimdDVec3 u_thin = wall_rot.rotate(axis_vec(ax)).normalized_or(math::SimdDVec3::unit_y());
	const math::SimdDVec3 rel_com = bodies.positions()[dyn_slot] - bodies.positions()[wall_slot];
	const double d_com = math::SimdDVec3::dot(rel_com, u_thin);
	if (std::abs(d_com) <= 1.0e-4) return;
	if (std::abs(math::SimdDVec3::dot(rel_com, wall_rot.rotate(axis_vec(a1)))) > static_cast<double>(h_arr[a1]) ||
	    std::abs(math::SimdDVec3::dot(rel_com, wall_rot.rotate(axis_vec(a2)))) > static_cast<double>(h_arr[a2])) return;
	const SimdVec3 n_inward = ((d_com > 0.0) ? u_thin : -u_thin).to_vec3f();
	const SimdVec3 desired_n = dyn_is_b ? n_inward : -n_inward;
	const SimdVec3 out_dir = -n_inward;
	std::size_t write = pair_start;
	for (std::size_t i = pair_start; i < out.size(); ++i) {
		ContactManifold m = out[i];
		bool rewrote = false;
		if (SimdVec3::dot(m.normal, desired_n) < -0.5f) {
			const SimdVec3 wall_rel = (bodies.positions()[wall_slot] - m.base_origin).to_vec3f();
			const SimdVec3 p_wall_inner = wall_rel + n_inward * h_arr[ax];
			const SimdVec3 dyn_rel = (bodies.positions()[dyn_slot] - m.base_origin).to_vec3f();
			const ShapeTransform root_tf = ShapeTransform::from_rigid(
				SimdMat44::from_rotation_translation(bodies.rotations()[dyn_slot].to_quat_f32(), dyn_rel));
			SimdVec3 p_out = dyn_rel;
			if (!eval_sub_shape_support(bodies.shapes()[dyn_slot], dyn_is_b ? m.sub_b : m.sub_a, root_tf, shapes, out_dir, p_out)) {
				continue;
			}
			const float pen_inward = SimdVec3::dot(p_out - p_wall_inner, out_dir);
			if (pen_inward <= 0.0f) continue;
			const SimdVec3 p_on_wall = p_out + n_inward * pen_inward;
			m.normal = desired_n;
			m.point_count = 1u;
			m.points[0].local_a = dyn_is_b ? p_on_wall : p_out;
			m.points[0].local_b = dyn_is_b ? p_out : p_on_wall;
			m.points[0].penetration = pen_inward;
			m.points[0].feature_id = np_batch::hash_feature_fast(m.sub_a, m.sub_b, m.points[0].local_a, m.points[0].local_b);
			rewrote = true;
		}
		if (rewrote || write != i) out[write] = m;
		++write;
	}
	if (write != out.size()) (void)out.try_resize(write);
}

[[nodiscard]] BOIL_FORCE_INLINE bool compound_has_child_material(const ShapeStore &shapes, const ShapeRecord &rec) noexcept {
	if (rec.kind != ShapeKind::Compound) return false;
	const geom::CompoundLayout *comp = shapes.compound(rec.payload_index);
	if (!comp || comp->child_count() > 4u) return false;
	for (uint32_t i = 0u; i < comp->child_count(); ++i) if (comp->child(i).material_id != kInvalidIndex) return true;
	return false;
}

// Isolated stack frame so the 71 KB LeafShape[64] arrays never bloat single-leaf collide_pair calls.
[[gnu::noinline]] void collide_pair_composite(
	ShapeHandle sh_a, ShapeHandle sh_b,
	const SimdMat44 &root_a, const SimdMat44 &root_b,
	const LocalBounds &bounds_a, const LocalBounds &bounds_b,
	bool unb_a, bool unb_b,
	const PairCtx &ctx) noexcept {
	const uint32_t max_depth = std::min(ctx.cfg->max_hierarchy_depth, kMaxPathDepth);
	const LocalBounds wide{SimdVec3::splat(-1.0e20f), SimdVec3::splat(1.0e20f)};
	LeafShape leaves_a[kMaxLeafItems], leaves_b[kMaxLeafItems];
	uint32_t count_a = 0u, count_b = 0u;
	SubShapePath empty_path;
	collect_leaves(sh_a, ShapeTransform::from_rigid(root_a), empty_path, ctx.mat_a, unb_b ? wide : bounds_b, ctx.cfg->contact_slop, max_depth, *ctx.shapes, leaves_a, count_a, kMaxLeafItems);
	collect_leaves(sh_b, ShapeTransform::from_rigid(root_b), empty_path, ctx.mat_b, unb_a ? wide : bounds_a, ctx.cfg->contact_slop, max_depth, *ctx.shapes, leaves_b, count_b, kMaxLeafItems);

	const std::size_t pair_start = ctx.out->size();
	for (uint32_t ia = 0u; ia < count_a; ++ia) {
		for (uint32_t ib = 0u; ib < count_b; ++ib) {
			if (ctx.out->size() - pair_start >= ctx.cfg->max_manifolds_per_pair) return;
			if (!is_unbounded_kind(leaves_a[ia].record->kind) && !is_unbounded_kind(leaves_b[ib].record->kind) &&
			    !pad_bounds(leaves_a[ia].world_bounds, ctx.cfg->contact_slop).overlaps(leaves_b[ib].world_bounds)) continue;
			collide_leaf_pair(leaves_a[ia], leaves_b[ib], ctx);
		}
	}
}

} // namespace

namespace np_detail {

uint32_t extract_supporting_face_raw(
	const ShapeRecord &rec, const ShapeStore &shapes,
	const SimdMat44 &mat, bool is_rigid, const ConvexPrimitive *prim_override,
	SimdVec3 world_dir, SimdVec3 *out_verts, uint32_t max_verts, SimdVec3 &out_normal) noexcept {
	if (max_verts < 3u) return 0u;
	const ShapeKind kind = rec.kind;
	const ConvexPrimitive &prim = (prim_override != nullptr) ? *prim_override : rec.primitive;
	const SimdVec3 ld = mat.transposed_3x3().transform_dir(world_dir);

	if (kind == ShapeKind::Box && max_verts >= 4u) {
		const geom::BoxDesc &b = prim.data.box;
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
		for (uint32_t i = 0u; i < 4u; ++i) out_verts[i] = mat.transform_point(lv[i]);
		out_normal = poly_normal(out_verts, 4u, world_dir);
		if (SimdVec3::dot(out_normal, world_dir) < 0.0f) { out_normal = -out_normal; std::swap(out_verts[1], out_verts[3]); }
		if (is_rigid && r_eff > 0.0f) for (uint32_t i = 0u; i < 4u; ++i) out_verts[i] += out_normal * r_eff;
		return 4u;
	}
	if (kind == ShapeKind::Triangle) {
		const geom::TriangleDesc &t = prim.data.triangle;
		out_verts[0] = mat.transform_point(t.v0); out_verts[1] = mat.transform_point(t.v1); out_verts[2] = mat.transform_point(t.v2);
		out_normal = SimdVec3::cross(out_verts[1] - out_verts[0], out_verts[2] - out_verts[0]).normalized_or(world_dir);
		if (SimdVec3::dot(out_normal, world_dir) < 0.0f) { out_normal = -out_normal; std::swap(out_verts[1], out_verts[2]); }
		return 3u;
	}
	if (kind == ShapeKind::ConvexHull) {
		const ConvexHull *hull = shapes.hull(rec.payload_index);
		const uint32_t cap = std::min(max_verts, kMaxFaceVerts);
		SimdVec3 lv[kMaxFaceVerts];
		const uint32_t n = (hull && hull->valid()) ? hull->supporting_face(ld, lv, cap) : 0u;
		if (n >= 3u) {
			for (uint32_t i = 0u; i < n; ++i) out_verts[i] = mat.transform_point(lv[i]);
			out_normal = poly_normal(out_verts, n, world_dir);
			if (SimdVec3::dot(out_normal, world_dir) < 0.0f) { out_normal = -out_normal; std::reverse(out_verts, out_verts + n); }
			if (is_rigid && hull->convex_radius() > 0.0f) for (uint32_t i = 0u; i < n; ++i) out_verts[i] += out_normal * hull->convex_radius();
			return n;
		}
	}
	if ((kind == ShapeKind::Cylinder || kind == ShapeKind::TaperedCylinder) && max_verts >= 4u) {
		const SimdVec3 axis_w = SimdVec3(mat.c[1]).normalized_or(SimdVec3::unit_y());
		const float dp = SimdVec3::dot(axis_w, world_dir);
		if (std::abs(dp) <= 0.94f) return 0u;
		const float ys = (dp >= 0.0f) ? 1.0f : -1.0f;
		const bool tap = (kind == ShapeKind::TaperedCylinder);
		const float hh = tap ? prim.data.tapered_cylinder.half_height : prim.data.cylinder.half_height;
		const float rad = tap ? ((ys > 0.0f) ? prim.data.tapered_cylinder.top_radius : prim.data.tapered_cylinder.bottom_radius) : prim.data.cylinder.radius;
		const float min_r = tap ? std::min(prim.data.tapered_cylinder.top_radius, prim.data.tapered_cylinder.bottom_radius) : rad;
		const float r_eff = is_rigid ? clampf(tap ? prim.data.tapered_cylinder.convex_radius : prim.data.cylinder.convex_radius, 0.0f, std::min(hh, min_r)) : 0.0f;
		const float core_r = rad - r_eff;
		if (core_r <= kEps) return 0u;
		const uint32_t n = std::min<uint32_t>(max_verts, 8u);
		const float y = ys * (hh - r_eff), d_ang = (2.0f * static_cast<float>(units::kPi)) / static_cast<float>(n);
		for (uint32_t i = 0u; i < n; ++i) {
			const float a = static_cast<float>(i) * d_ang;
			out_verts[i] = mat.transform_point(SimdVec3(std::cos(a) * core_r, y, -ys * std::sin(a) * core_r));
		}
		out_normal = poly_normal(out_verts, n, axis_w * ys);
		if (SimdVec3::dot(out_normal, world_dir) < 0.0f) { out_normal = -out_normal; std::reverse(out_verts, out_verts + n); }
		if (is_rigid && r_eff > 0.0f) for (uint32_t i = 0u; i < n; ++i) out_verts[i] += out_normal * r_eff;
		return n;
	}
	return 0u;
}

} // namespace np_detail

void Narrowphase::collide_pair(
	const BroadPhasePair &pair, const matter::BodyStore &bodies, const ShapeStore &shapes,
	const matter::MaterialTable &materials, core::AlignedBuffer<ContactManifold> &out_manifolds,
	bool skip_bp_bounds_recheck) const noexcept {
	if (pair.slot_a >= bodies.size() || pair.slot_b >= bodies.size() || pair.slot_a == pair.slot_b) return;
	const ShapeHandle sh_a = bodies.shapes()[pair.slot_a], sh_b = bodies.shapes()[pair.slot_b];
	const ShapeRecord *rec_a = shapes.find(sh_a), *rec_b = shapes.find(sh_b);
	if (!rec_a || !rec_b || rec_a->kind == ShapeKind::Empty || rec_b->kind == ShapeKind::Empty) return;

	// Single-leaf simple broadphase-filtered fast path: skips redundant Arvo world-bounds recomputation.
	const std::size_t pair_start = out_manifolds.size();
	const bool comp_a = is_composite_kind(rec_a->kind), comp_b = is_composite_kind(rec_b->kind);
	if (skip_bp_bounds_recheck && !comp_a && !comp_b && is_simple_fast_kind(rec_a->kind) && is_simple_fast_kind(rec_b->kind)) {
		const SpacePos base_origin = bodies.positions()[pair.slot_a];
		const math::SimdDVec3 rel_b = bodies.positions()[pair.slot_b] - base_origin;
		const math::DQuat q_a = bodies.rotations()[pair.slot_a], q_b = bodies.rotations()[pair.slot_b];
		const SimdMat44 root_a = SimdMat44::from_quat(q_a.to_quat_f32());
		const SimdMat44 root_b = SimdMat44::from_rotation_translation(q_b.to_quat_f32(), rel_b.to_vec3f());
		ContactPatch fast_patch;
		if (try_collide_fast_primitive(rec_a->primitive, root_a, rec_b->primitive, root_b, m_config.contact_slop, fast_patch)) {
			if (fast_patch.count > 0u) {
				const PairCtx ctx{pair.slot_a, pair.slot_b, base_origin, math::SimdDVec3::zero(), rel_b, q_a, q_b,
				                  bodies.materials()[pair.slot_a], bodies.materials()[pair.slot_b], &shapes, &materials, &m_config, &out_manifolds};
				emit_patch(ctx, SubShapeId::empty(), SubShapeId::empty(), fast_patch, materials.combine(ctx.mat_a, ctx.mat_b), ctx.mat_a, ctx.mat_b);
				guard_thin_wall_manifolds(pair.slot_a, pair.slot_b, bodies, shapes, out_manifolds, pair_start);
			}
			return;
		}
	}

	// Anchor local FP32 math at the non-SphericalTerrain body so Earth-radius planets keep exact FP64 residuals (NUM-11).
	const bool a_is_sph = (rec_a->kind == ShapeKind::SphericalTerrain && rec_b->kind != ShapeKind::SphericalTerrain);
	const SpacePos base_origin = a_is_sph ? bodies.positions()[pair.slot_b] : bodies.positions()[pair.slot_a];
	const math::SimdDVec3 rel_a = bodies.positions()[pair.slot_a] - base_origin;
	const math::SimdDVec3 rel_b = bodies.positions()[pair.slot_b] - base_origin;
	const math::DQuat q_a = bodies.rotations()[pair.slot_a], q_b = bodies.rotations()[pair.slot_b];
	const SimdMat44 root_a = SimdMat44::from_rotation_translation(q_a.to_quat_f32(), rel_a.to_vec3f());
	const SimdMat44 root_b = SimdMat44::from_rotation_translation(q_b.to_quat_f32(), rel_b.to_vec3f());
	const LocalBounds bounds_a = compute_world_bounds(rec_a->local_bounds, root_a);
	const LocalBounds bounds_b = compute_world_bounds(rec_b->local_bounds, root_b);
	const bool unb_a = comp_a ? is_unbounded_shape(shapes, sh_a) : is_unbounded_kind(rec_a->kind);
	const bool unb_b = comp_b ? is_unbounded_shape(shapes, sh_b) : is_unbounded_kind(rec_b->kind);
	const bool sph_pair = (rec_a->kind == ShapeKind::SphericalTerrain || rec_b->kind == ShapeKind::SphericalTerrain);
	if (!sph_pair && !unb_a && !unb_b && (!bounds_a.is_valid() || !bounds_b.is_valid() || !pad_bounds(bounds_a, m_config.contact_slop).overlaps(bounds_b))) return;

	const PairCtx ctx{pair.slot_a, pair.slot_b, base_origin, rel_a, rel_b, q_a, q_b, bodies.materials()[pair.slot_a], bodies.materials()[pair.slot_b], &shapes, &materials, &m_config, &out_manifolds};

	// Fast single-leaf dispatch bypassing the 71 KB LeafShape[64] composite stack frame.
	if (!comp_a && !comp_b) {
		if (is_simple_fast_kind(rec_a->kind) && is_simple_fast_kind(rec_b->kind)) {
			ContactPatch fast_patch;
			if (try_collide_fast_primitive(rec_a->primitive, root_a, rec_b->primitive, root_b, m_config.contact_slop, fast_patch)) {
				if (fast_patch.count > 0u) {
					emit_patch(ctx, SubShapeId::empty(), SubShapeId::empty(), fast_patch, materials.combine(ctx.mat_a, ctx.mat_b), ctx.mat_a, ctx.mat_b);
					guard_thin_wall_manifolds(pair.slot_a, pair.slot_b, bodies, shapes, out_manifolds, pair_start);
				}
				return;
			}
		}
		LeafShape lf_a{rec_a, ShapeTransform::from_rigid(root_a), {}, bounds_a, rec_a->primitive, root_a, is_primitive_kind(rec_a->kind), ctx.mat_a};
		LeafShape lf_b{rec_b, ShapeTransform::from_rigid(root_b), {}, bounds_b, rec_b->primitive, root_b, is_primitive_kind(rec_b->kind), ctx.mat_b};
		collide_leaf_pair(lf_a, lf_b, ctx);
		guard_thin_wall_manifolds(pair.slot_a, pair.slot_b, bodies, shapes, out_manifolds, pair_start);
		return;
	}
	if (!unb_a && !unb_b &&
	    !compound_has_child_material(shapes, *rec_a) && !compound_has_child_material(shapes, *rec_b) &&
	    np_batch::try_collide_small_compound_inline(
	        ctx.slot_a, ctx.slot_b, ctx.base_origin, ctx.mat_a, ctx.mat_b,
	        *rec_a, *rec_b, root_a, root_b, bounds_a, bounds_b, shapes, materials, m_config, out_manifolds)) {
		for (std::size_t i = pair_start; i < out_manifolds.size(); ++i) { out_manifolds[i].mat_a = ctx.mat_a; out_manifolds[i].mat_b = ctx.mat_b; }
		guard_thin_wall_manifolds(pair.slot_a, pair.slot_b, bodies, shapes, out_manifolds, pair_start);
		return;
	}
	collide_pair_composite(sh_a, sh_b, root_a, root_b, bounds_a, bounds_b, unb_a, unb_b, ctx);
	guard_thin_wall_manifolds(pair.slot_a, pair.slot_b, bodies, shapes, out_manifolds, pair_start);
}

void Narrowphase::collide_pairs(
	std::span<const BroadPhasePair> pairs, const matter::BodyStore &bodies, const ShapeStore &shapes,
	const matter::MaterialTable &materials, core::AlignedBuffer<ContactManifold> &out_manifolds,
	substrate::JobScheduler *scheduler, NarrowphaseScratch &scratch, substrate::JobTier tier,
	const ManifoldCache *warm_cache, bool skip_bp_bounds_recheck) const noexcept {
	np_batch::collide_pairs_batched(*this, pairs, bodies, shapes, materials, out_manifolds,
	                                scheduler, scratch, tier, warm_cache, skip_bp_bounds_recheck);
}

void Narrowphase::collide_pairs(
	std::span<const BroadPhasePair> pairs, const matter::BodyStore &bodies, const ShapeStore &shapes,
	const matter::MaterialTable &materials, core::AlignedBuffer<ContactManifold> &out_manifolds,
	substrate::JobScheduler *scheduler) const noexcept {
	NarrowphaseScratch local_scratch;
	collide_pairs(pairs, bodies, shapes, materials, out_manifolds, scheduler, local_scratch);
}

} // namespace boil::spatial

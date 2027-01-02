// Boil Physics Engine — Layer 4 Narrowphase Non-Convex (Mesh / HeightField / SDF) Dispatch
// SPDX-License-Identifier: MIT

#include "L4_spatial/narrowphase.hpp"
#include "L4_spatial/narrowphase_batch.hpp"

#include "L2_geometry/convex_hull.hpp"
#include "L2_geometry/gjk_epa.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/sdf_volume.hpp"
#include "L2_geometry/spherical_terrain.hpp"
#include "L2_geometry/triangle_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace boil::spatial {
namespace np_detail {
uint32_t extract_supporting_face_raw(
	const geom::ShapeRecord &rec, const geom::ShapeStore &shapes, const math::SimdMat44 &mat, bool is_rigid,
	const geom::ConvexPrimitive *prim_override, math::SimdVec3 world_dir, math::SimdVec3 *out_verts, uint32_t max_verts, math::SimdVec3 &out_normal) noexcept;
} // namespace np_detail

namespace {

using geom::ContactPatch; using geom::ConvexHull; using geom::ConvexPrimitive; using geom::HeightFieldGrid;
using geom::LocalBounds; using geom::SdfVolume; using geom::ShapeKind; using geom::ShapeRecord;
using geom::ShapeStore; using geom::SupportFn; using geom::TriangleMesh;
using math::SimdMat44; using math::SimdVec3; using matter::SpacePos;

constexpr uint32_t kMaxFaceVerts = 24u;
constexpr uint32_t kMaxClusters = 16u;
constexpr uint32_t kMaxClusterPts = 32u;
constexpr float kEpsSq = 1.0e-12f;

[[nodiscard]] BOIL_FORCE_INLINE float clampf(float v, float lo, float hi) noexcept { return std::max(lo, std::min(v, hi)); }
[[nodiscard]] BOIL_FORCE_INLINE bool is_polyhedral_kind(ShapeKind k) noexcept {
	return k == ShapeKind::Box || k == ShapeKind::Triangle || k == ShapeKind::ConvexHull ||
	       k == ShapeKind::Cylinder || k == ShapeKind::TaperedCylinder;
}
[[nodiscard]] BOIL_FORCE_INLINE LocalBounds pad_bounds(const LocalBounds &b, float m) noexcept { return {b.min - SimdVec3::splat(m), b.max + SimdVec3::splat(m)}; }
[[nodiscard]] BOIL_FORCE_INLINE LocalBounds compute_world_bounds_arvo(const LocalBounds &lb, const SimdMat44 &m) noexcept {
	if (!lb.is_valid()) return LocalBounds::empty();
	const SimdVec3 c = m.transform_point(lb.center()), h = lb.half_extents();
	const SimdVec3 he = SimdVec3(m.c[0]).abs() * h.x() + SimdVec3(m.c[1]).abs() * h.y() + SimdVec3(m.c[2]).abs() * h.z();
	return {c - he, c + he};
}

[[nodiscard]] BOIL_FORCE_INLINE uint32_t hash_feature(SubShapeId sub_a, SubShapeId sub_b, SimdVec3 la, SimdVec3 lb) noexcept {
	return np_batch::hash_feature_fast(sub_a, sub_b, la, lb);
}

[[nodiscard]] SubShapeId encode_sub_path(const geom::CompoundLayout *const *layouts, const uint32_t *children, uint32_t depth, SubShapeId leaf) noexcept {
	SubShapeId id = leaf;
	for (int i = static_cast<int>(depth) - 1; i >= 0; --i) id = layouts[i]->encode_child_sub_shape(children[i], id);
	return id;
}

struct NonConvexCtx {
	uint32_t slot_a, slot_b; SpacePos base_origin; math::SimdDVec3 b_rel_origin; math::DQuat b_rot; MaterialId mat_a, mat_b;
	const ShapeStore *shapes; const matter::MaterialTable *materials; const NarrowphaseConfig *cfg; core::AlignedBuffer<ContactManifold> *out;
	const ShapeRecord *rec_a; const SimdMat44 *tf_a_mat; bool tf_a_is_rigid;
	const ConvexPrimitive *baked_a; const SimdMat44 *baked_tf_a; bool has_baked_a; LocalBounds bounds_a; SubShapeId sub_a;
	const ShapeRecord *rec_b; const SimdMat44 *tf_b_mat; bool tf_b_is_rigid; const SimdMat44 *tf_b_inv_mat; const SimdMat44 *tf_b_normal_mat;
	const geom::CompoundLayout *const *b_layouts; const uint32_t *b_children; uint32_t b_depth;
};

struct ConvexSupportRef {
	const NonConvexCtx *ctx;
	[[nodiscard]] static SimdVec3 eval(const void *ptr, SimdVec3 world_dir) noexcept {
		const auto *self = static_cast<const ConvexSupportRef *>(ptr);
		const NonConvexCtx &c = *self->ctx;
		if (c.has_baked_a) return geom::support_point_world(*c.baked_a, *c.baked_tf_a, world_dir);
		const SimdVec3 ld = c.tf_a_mat->transposed_3x3().transform_dir(world_dir);
		if (c.rec_a->kind == ShapeKind::ConvexHull) {
			const ConvexHull *hull = c.shapes->hull(c.rec_a->payload_index);
			return c.tf_a_mat->transform_point(hull ? hull->support_point(ld) : SimdVec3::zero());
		}
		return c.tf_a_mat->transform_point(geom::support_point(c.rec_a->primitive, ld));
	}
	[[nodiscard]] SupportFn as_support() const noexcept { return SupportFn{this, &ConvexSupportRef::eval}; }
};

void emit_manifold_raw(
	const NonConvexCtx &ctx, SubShapeId sub_b, SimdVec3 normal, const float32x4_t *pts_a, const float32x4_t *pts_b,
	const float *pens, uint32_t count, const matter::CombinedMaterial &mat, MaterialId mat_b) noexcept {
	if (count == 0u) return;
	ContactManifold m;
	m.slot_a = ctx.slot_a; m.slot_b = ctx.slot_b; m.sub_a = ctx.sub_a; m.sub_b = sub_b;
	m.base_origin = ctx.base_origin; m.normal = normal; m.point_count = std::min(count, ContactManifold::kMaxPoints);
	for (uint32_t i = 0u; i < m.point_count; ++i) {
		m.points[i].local_a = SimdVec3(pts_a[i]); m.points[i].local_b = SimdVec3(pts_b[i]);
		m.points[i].penetration = std::max(0.0f, pens[i]);
		m.points[i].feature_id = hash_feature(ctx.sub_a, sub_b, m.points[i].local_a, m.points[i].local_b);
	}
	m.friction_static = mat.friction_static; m.friction_kinetic = mat.friction_kinetic; m.restitution = mat.restitution;
	m.friction_rolling = mat.friction_rolling; m.friction_spin = mat.friction_spin; m.mat_a = ctx.mat_a; m.mat_b = mat_b;
	(void)ctx.out->try_push_back(m);
}

void reduce_raw_to_4(
	const float32x4_t *pts_a, const float32x4_t *pts_b, const float *depths,
	uint32_t count, SimdVec3 normal, float32x4_t out_a[4], float32x4_t out_b[4],
	float out_pens[4], uint32_t &out_count) noexcept {
	if (count == 0u) { out_count = 0u; return; }
	if (count <= ContactPatch::kMaxPoints) {
		out_count = count;
		for (uint32_t i = 0u; i < count; ++i) {
			out_a[i] = pts_a[i]; out_b[i] = pts_b[i];
			out_pens[i] = std::max(0.0f, SimdVec3::dot(SimdVec3(pts_a[i]) - SimdVec3(pts_b[i]), normal));
		}
		return;
	}
	uint32_t i0 = 0u, i1 = 0u, i2 = 0u, i3 = 0u;
	for (uint32_t i = 1u; i < count; ++i) if (depths[i] > depths[i0]) i0 = i;
	const SimdVec3 p0(pts_a[i0]);
	float best = -1.0f;
	for (uint32_t i = 0u; i < count; ++i) if (const float d2 = (SimdVec3(pts_a[i]) - p0).length_sq(); i != i0 && d2 > best) { best = d2; i1 = i; }
	best = -1.0f;
	const SimdVec3 e01 = SimdVec3(pts_a[i1]) - p0;
	for (uint32_t i = 0u; i < count; ++i) if (const float a2 = SimdVec3::cross(e01, SimdVec3(pts_a[i]) - p0).length_sq(); i != i0 && i != i1 && a2 > best) { best = a2; i2 = i; }
	const SimdVec3 tri_n = SimdVec3::cross(e01, SimdVec3(pts_a[i2]) - p0);
	auto abs_area = [&](uint32_t p, uint32_t q, uint32_t r) noexcept {
		const SimdVec3 pp(pts_a[p]);
		return std::abs(SimdVec3::dot(SimdVec3::cross(SimdVec3(pts_a[q]) - pp, SimdVec3(pts_a[r]) - pp), tri_n));
	};
	best = -1.0f;
	for (uint32_t i = 0u; i < count; ++i) {
		if (i == i0 || i == i1 || i == i2) continue;
		if (const float area = abs_area(i0, i1, i) + abs_area(i1, i2, i) + abs_area(i2, i0, i); area > best) { best = area; i3 = i; }
	}
	const uint32_t pick[4] = {i0, i1, i2, i3};
	out_count = 4u;
	for (uint32_t k = 0u; k < 4u; ++k) {
		out_a[k] = pts_a[pick[k]]; out_b[k] = pts_b[pick[k]];
		out_pens[k] = std::max(0.0f, SimdVec3::dot(SimdVec3(out_a[k]) - SimdVec3(out_b[k]), normal));
	}
}

// Raw float32x4_t storage prevents clang from emitting a 19.5 KB memset for SimdVec3 defaults.
struct ContactCluster {
	float32x4_t normal, plane_ref;
	SubShapeId sub_b;
	MaterialId mat_b;
	bool has_mat_override, single_deepest;
	float32x4_t pts_a[kMaxClusterPts], pts_b[kMaxClusterPts];
	float depths[kMaxClusterPts];
	float max_depth;
	uint32_t count;
};

struct ClusterSet {
	ContactCluster clusters[kMaxClusters];
	uint32_t count = 0u;
	uint32_t max_clusters = kMaxClusters;

	void add(SimdVec3 n_ab, SimdVec3 pa, SimdVec3 pb, float depth, SubShapeId sub_b,
	         MaterialId mat_b, bool mat_ov, float cos_thr, float plane_tol, bool single_deepest) noexcept {
		for (uint32_t i = 0u; i < count; ++i) {
			ContactCluster &c = clusters[i];
			const SimdVec3 cn(c.normal);
			if (SimdVec3::dot(cn, n_ab) < cos_thr) continue;
			if (plane_tol >= 0.0f && std::abs(SimdVec3::dot(pb - SimdVec3(c.plane_ref), cn)) > plane_tol) continue;
			if (c.has_mat_override != mat_ov || c.mat_b != mat_b) continue;
			if (sub_b.bits < c.sub_b.bits) c.sub_b = sub_b;
			if (single_deepest) {
				if (depth > c.max_depth) {
					c.max_depth = depth; c.normal = n_ab.v; c.plane_ref = pb.v;
					c.mat_b = mat_b; c.has_mat_override = mat_ov;
					c.pts_a[0] = pa.v; c.pts_b[0] = pb.v; c.depths[0] = depth; c.count = 1u;
				}
			} else if (c.count < kMaxClusterPts) {
				c.pts_a[c.count] = pa.v; c.pts_b[c.count] = pb.v; c.depths[c.count++] = depth;
				c.max_depth = std::max(c.max_depth, depth);
			}
			return;
		}
		if (count >= max_clusters) return;
		ContactCluster &c = clusters[count++];
		c.normal = n_ab.v; c.plane_ref = pb.v; c.sub_b = sub_b;
		c.mat_b = mat_b; c.has_mat_override = mat_ov; c.single_deepest = single_deepest;
		c.pts_a[0] = pa.v; c.pts_b[0] = pb.v; c.depths[0] = depth;
		c.max_depth = depth; c.count = 1u;
	}

	void flush(const NonConvexCtx &ctx, const SimdMat44 *local_to_world = nullptr, bool tag_cluster = false) const noexcept {
		uint64_t used_sb[kMaxClusters] = {};
		for (uint32_t i = 0u; i < count; ++i) {
			const ContactCluster &c = clusters[i];
			const MaterialId eff_mb = (c.has_mat_override && c.mat_b != kInvalidIndex && ctx.materials->is_valid(c.mat_b)) ? c.mat_b : ctx.mat_b;
			const matter::CombinedMaterial mat = ctx.materials->combine(ctx.mat_a, eff_mb);
			SubShapeId leaf_sb = tag_cluster ? SubShapeId{((c.sub_b.is_empty() ? 0ull : c.sub_b.bits) << 4u) | (i & 0xFu)} : c.sub_b;
			SubShapeId full_sb = encode_sub_path(ctx.b_layouts, ctx.b_children, ctx.b_depth, leaf_sb);
			for (uint32_t j = 0u, salt = 0u; j < i && salt < 64u; ++j) if (used_sb[j] == full_sb.bits) {
				leaf_sb = SubShapeId{((leaf_sb.is_empty() ? 0ull : leaf_sb.bits) << 4u) | ((i + (++salt)) & 0xFu)};
				full_sb = encode_sub_path(ctx.b_layouts, ctx.b_children, ctx.b_depth, leaf_sb); j = UINT32_MAX;
			}
			used_sb[i] = full_sb.bits;
			const SimdVec3 cn_l(c.normal);
			float32x4_t ra[4], rb[4]; float rp[4]; uint32_t rn = 0u;
			if (c.single_deepest || c.count == 1u) { ra[0] = c.pts_a[0]; rb[0] = c.pts_b[0]; rp[0] = c.depths[0]; rn = 1u; }
			else reduce_raw_to_4(c.pts_a, c.pts_b, c.depths, c.count, cn_l, ra, rb, rp, rn);
			SimdVec3 cn = cn_l;
			if (local_to_world != nullptr) {
				cn = local_to_world->transform_dir(cn_l);
				for (uint32_t k = 0u; k < rn; ++k) {
					ra[k] = local_to_world->transform_point(SimdVec3(ra[k])).v;
					rb[k] = local_to_world->transform_point(SimdVec3(rb[k])).v;
				}
			}
			emit_manifold_raw(ctx, full_sb, cn, ra, rb, rp, rn, mat, eff_mb);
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
	const float inv = 1.0f / (va + vb + vc); out_f = TriFeat::Interior;
	return a + ab * (vb * inv) + ac * (vc * inv);
}

[[nodiscard]] BOIL_FORCE_INLINE uint8_t vert_edge_mask(TriFeat f) noexcept {
	return (f == TriFeat::Vert0) ? 0b101u : ((f == TriFeat::Vert1) ? 0b011u : ((f == TriFeat::Vert2) ? 0b110u : 0u));
}

[[nodiscard]] float dist_sq_point_seg(SimdVec3 p, SimdVec3 a, SimdVec3 b) noexcept {
	const SimdVec3 ab = b - a; const float lsq = ab.length_sq();
	return (lsq <= kEpsSq) ? (p - a).length_sq() : (p - (a + ab * clampf(SimdVec3::dot(p - a, ab) / lsq, 0.0f, 1.0f))).length_sq();
}

struct LocalSupportA {
	const ConvexPrimitive *prim; const ConvexHull *hull; const SimdMat44 *tf; const SimdMat44 *rot_T; bool is_hull;
	[[nodiscard]] static SimdVec3 eval(const void *ptr, SimdVec3 dir) noexcept {
		const auto *s = static_cast<const LocalSupportA *>(ptr);
		const SimdVec3 ld = s->rot_T->transform_dir(dir);
		return s->tf->transform_point(s->is_hull ? (s->hull ? s->hull->support_point(ld) : SimdVec3::zero()) : geom::support_point(*s->prim, ld));
	}
	[[nodiscard]] SupportFn as_support() const noexcept { return {this, &LocalSupportA::eval}; }
};

struct TriSupportLocal {
	SimdVec3 v0, v1, v2;
	[[nodiscard]] static SimdVec3 eval(const void *ptr, SimdVec3 d) noexcept {
		const auto *t = static_cast<const TriSupportLocal *>(ptr);
		const float d0 = SimdVec3::dot(t->v0, d), d1 = SimdVec3::dot(t->v1, d), d2 = SimdVec3::dot(t->v2, d);
		return (d0 >= d1 && d0 >= d2) ? t->v0 : ((d1 >= d2) ? t->v1 : t->v2);
	}
	[[nodiscard]] SupportFn as_support() const noexcept { return {this, &TriSupportLocal::eval}; }
};

struct TriColliderA {
	LocalSupportA sup_a;
	SimdVec3 center_a, he_a, cap_p0, cap_p1, box_t, box_he;
	float r, plane_slop, box_r;
	bool eff_is_rigid, is_sphere, is_capsule, is_box, is_poly_a;
	const ConvexPrimitive *prim_ov;
	[[nodiscard]] static TriColliderA make(const NonConvexCtx &ctx, const SimdMat44 &eff_tf, const SimdMat44 &rot_T,
	                                       const LocalBounds &bounds, float plane_slop) noexcept {
		const bool is_hull = !ctx.has_baked_a && ctx.rec_a->kind == ShapeKind::ConvexHull;
		const bool is_sp = ctx.has_baked_a && ctx.baked_a->kind == ShapeKind::Sphere;
		const bool is_cap = ctx.has_baked_a && ctx.baked_a->kind == ShapeKind::Capsule;
		const bool is_bx = ctx.has_baked_a && ctx.baked_a->kind == ShapeKind::Box;
		const float hh = is_cap ? ctx.baked_a->data.capsule.half_height : 0.0f;
		const float rad = is_sp ? ctx.baked_a->data.sphere.radius : (is_cap ? ctx.baked_a->data.capsule.radius : 0.0f);
		return {{ctx.has_baked_a ? ctx.baked_a : &ctx.rec_a->primitive, is_hull ? ctx.shapes->hull(ctx.rec_a->payload_index) : nullptr, &eff_tf, &rot_T, is_hull},
		        bounds.center(), bounds.half_extents(),
		        is_cap ? eff_tf.transform_point(SimdVec3(0.0f, -hh, 0.0f)) : SimdVec3::zero(), is_cap ? eff_tf.transform_point(SimdVec3(0.0f, hh, 0.0f)) : SimdVec3::zero(),
		        eff_tf.translation(), is_bx ? ctx.baked_a->data.box.half_extents : SimdVec3::zero(), rad, plane_slop, is_bx ? ctx.baked_a->data.box.convex_radius : 0.0f,
		        ctx.has_baked_a || ctx.tf_a_is_rigid, is_sp, is_cap, is_bx, is_polyhedral_kind(ctx.rec_a->kind), ctx.has_baked_a ? ctx.baked_a : nullptr};
	}
};

[[nodiscard]] BOIL_FORCE_INLINE bool box_tri_sat_overlap(const SimdMat44 &rot_T, SimdVec3 box_t, SimdVec3 box_he, float pad, bool is_sharp, SimdVec3 v0, SimdVec3 v1, SimdVec3 v2, SimdVec3 tri_n) noexcept {
	const SimdVec3 u0 = rot_T.transform_dir(v0 - box_t), u1 = rot_T.transform_dir(v1 - box_t), u2 = rot_T.transform_dir(v2 - box_t);
	const SimdVec3 tmin = SimdVec3::min(SimdVec3::min(u0, u1), u2), tmax = SimdVec3::max(SimdVec3::max(u0, u1), u2), amax = SimdVec3::max(tmin.abs(), tmax.abs());
	const float max_abs_u = std::max(amax.x(), std::max(amax.y(), amax.z()));
	const SimdVec3 h = box_he + SimdVec3::splat(is_sharp ? std::max(1.0e-5f, 1.0e-5f * max_abs_u) : pad);
	if (tmin.x() > h.x() || tmax.x() < -h.x() || tmin.y() > h.y() || tmax.y() < -h.y() || tmin.z() > h.z() || tmax.z() < -h.z()) return false;
	const SimdVec3 ln = rot_T.transform_dir(tri_n);
	if (std::abs(SimdVec3::dot(u0, ln)) > SimdVec3::dot(ln.abs(), h) + 1.0e-6f * max_abs_u) return false;
	auto sep_e = [&](SimdVec3 a, SimdVec3 b, SimdVec3 c) noexcept {
		const SimdVec3 f = b - a, af = f.abs();
		const float pxa = -a.y() * f.z() + a.z() * f.y(), pxc = -c.y() * f.z() + c.z() * f.y(), rx = h.y() * af.z() + h.z() * af.y(), ex = 1.0e-6f * (rx + max_abs_u * (af.y() + af.z()));
		if (std::max(pxa, pxc) < -rx - ex || std::min(pxa, pxc) > rx + ex) return true;
		const float pya = a.x() * f.z() - a.z() * f.x(), pyc = c.x() * f.z() - c.z() * f.x(), ry = h.x() * af.z() + h.z() * af.x(), ey = 1.0e-6f * (ry + max_abs_u * (af.x() + af.z()));
		if (std::max(pya, pyc) < -ry - ey || std::min(pya, pyc) > ry + ey) return true;
		const float pza = -a.x() * f.y() + a.y() * f.x(), pzc = -c.x() * f.y() + c.y() * f.x(), rz = h.x() * af.y() + h.y() * af.x(), ez = 1.0e-6f * (rz + max_abs_u * (af.x() + af.y()));
		return std::max(pza, pzc) < -rz - ez || std::min(pza, pzc) > rz + ez;
	};
	return !sep_e(u0, u1, u2) && !sep_e(u1, u2, u0) && !sep_e(u2, u0, u1);
}

[[nodiscard]] float closest_points_seg_tri(
	SimdVec3 p0, SimdVec3 p1, SimdVec3 v0, SimdVec3 v1, SimdVec3 v2, SimdVec3 tri_n,
	SimdVec3 &out_cs, SimdVec3 &out_ct, TriFeat &out_feat) noexcept {
	const float d0 = SimdVec3::dot(p0 - v0, tri_n), d1 = SimdVec3::dot(p1 - v0, tri_n);
	if ((d0 <= 0.0f && d1 >= 0.0f) || (d0 >= 0.0f && d1 <= 0.0f)) {
		using math::SimdDVec3;
		const SimdDVec3 p0d = SimdDVec3::from_vec3f(p0), p1d = SimdDVec3::from_vec3f(p1), v0d = SimdDVec3::from_vec3f(v0), v1d = SimdDVec3::from_vec3f(v1), v2d = SimdDVec3::from_vec3f(v2), nd = SimdDVec3::from_vec3f(tri_n);
		const double dd0 = SimdDVec3::dot(p0d - v0d, nd), dd1 = SimdDVec3::dot(p1d - v0d, nd), dden = dd0 - dd1;
		if (std::abs(dden) > 1.0e-12) {
			const SimdDVec3 pi = p0d + (p1d - p0d) * std::clamp(dd0 / dden, 0.0, 1.0);
			const double eps = 1.0e-9 * SimdDVec3::cross(v1d - v0d, v2d - v0d).length();
			if (SimdDVec3::dot(SimdDVec3::cross(v1d - v0d, pi - v0d), nd) >= -eps && SimdDVec3::dot(SimdDVec3::cross(v2d - v1d, pi - v1d), nd) >= -eps && SimdDVec3::dot(SimdDVec3::cross(v0d - v2d, pi - v2d), nd) >= -eps) { out_cs = out_ct = pi.to_vec3f(); out_feat = TriFeat::Interior; return 0.0f; }
		}
	}
	out_cs = p0; out_ct = closest_point_tri(p0, v0, v1, v2, out_feat);
	float best_d2 = (p0 - out_ct).length_sq();
	TriFeat f1 = TriFeat::Interior; const SimdVec3 q1 = closest_point_tri(p1, v0, v1, v2, f1);
	if (const float d2 = (p1 - q1).length_sq(); d2 < best_d2) { best_d2 = d2; out_cs = p1; out_ct = q1; out_feat = f1; }
	const SimdVec3 ev[3][2] = {{v0, v1}, {v1, v2}, {v2, v0}};
	const TriFeat vt[3][2] = {{TriFeat::Vert0, TriFeat::Vert1}, {TriFeat::Vert1, TriFeat::Vert2}, {TriFeat::Vert2, TriFeat::Vert0}};
	for (uint32_t e = 0u; e < 3u; ++e) {
		float s = 0.0f, t = 0.0f; SimdVec3 cs, ct;
		geom::closest_points_segment_segment(p0, p1, ev[e][0], ev[e][1], s, t, cs, ct);
		if (const float d2 = (cs - ct).length_sq(); d2 < best_d2) {
			best_d2 = d2; out_cs = cs; out_ct = ct;
			out_feat = (t <= 1.0e-5f) ? vt[e][0] : ((t >= 1.0f - 1.0e-5f) ? vt[e][1] : static_cast<TriFeat>(1u + e));
		}
	}
	return best_d2;
}

void collide_convex_with_triangle(
	const NonConvexCtx &ctx, const TriColliderA &ca, SimdVec3 v0, SimdVec3 v1, SimdVec3 v2, SimdVec3 tri_n,
	uint8_t active_edges, SubShapeId tri_sub, MaterialId tri_mat,
	bool single_sided_outward, bool solid_halfspace, ClusterSet &clusters) noexcept {
	if (tri_n.length_sq() < 0.5f) return;
	const float signed_d = SimdVec3::dot(ca.center_a - v0, tri_n), proj_r = SimdVec3::dot(tri_n.abs(), ca.he_a);
	if (!solid_halfspace && std::abs(signed_d) > proj_r + ca.plane_slop) return;
	const bool front_side = solid_halfspace || (signed_d >= 0.0f) || (single_sided_outward && signed_d >= -0.5f * proj_r);
	const SimdVec3 oriented_face = front_side ? tri_n : -tri_n, face_ab = -oriented_face;
	const float slop = ctx.cfg->contact_slop;
	auto resolve_feat_n = [&](TriFeat feat, SimdVec3 diff, float d2, bool snap_front, SimdVec3 &out_n, bool &out_snap) noexcept {
		out_n = oriented_face; out_snap = (feat == TriFeat::Interior);
		if (!out_snap && d2 > kEpsSq) {
			const uint8_t em = (feat <= TriFeat::Edge2) ? static_cast<uint8_t>(1u << (static_cast<uint8_t>(feat) - 1u)) : vert_edge_mask(feat);
			if ((active_edges & em) != 0u) out_n = diff / std::sqrt(d2); else out_snap = true;
		}
		if (snap_front && SimdVec3::dot(out_n, oriented_face) < 0.0f) { out_n = oriented_face; out_snap = true; }
	};
	if (ca.is_sphere) {
		const float max_d = ca.r + slop;
		if (!solid_halfspace && std::abs(signed_d) > max_d) return;
		const SimdVec3 sc = ca.sup_a.tf->translation(); TriFeat feat = TriFeat::Interior;
		const SimdVec3 cp = closest_point_tri(sc, v0, v1, v2, feat), diff = sc - cp;
		const float d2 = diff.length_sq();
		if (d2 > max_d * max_d) return;
		SimdVec3 n_out; bool snapped; resolve_feat_n(feat, diff, d2, solid_halfspace, n_out, snapped);
		const float dist = snapped ? SimdVec3::dot(diff, oriented_face) : std::sqrt(d2);
		if (dist > max_d) return;
		clusters.add(-n_out, sc - n_out * ca.r, cp, std::max(0.0f, ca.r - dist), tri_sub, tri_mat, true, 0.999f, 1.0e-2f, true); return;
	}
	if (ca.is_capsule) {
		const float max_d = ca.r + slop, d0 = SimdVec3::dot(ca.cap_p0 - v0, tri_n), d1 = SimdVec3::dot(ca.cap_p1 - v0, tri_n);
		if (!solid_halfspace && ((d0 > max_d && d1 > max_d) || (d0 < -max_d && d1 < -max_d))) return;
		SimdVec3 cs, ct; TriFeat feat = TriFeat::Interior;
		const float d2 = closest_points_seg_tri(ca.cap_p0, ca.cap_p1, v0, v1, v2, tri_n, cs, ct, feat);
		if (d2 > max_d * max_d) return;
		if (d2 > 1.0e-10f) {
			const SimdVec3 diff = cs - ct; SimdVec3 n_out; bool snapped;
			resolve_feat_n(feat, diff, d2, solid_halfspace || front_side, n_out, snapped);
			const float dist = snapped ? SimdVec3::dot(diff, oriented_face) : std::sqrt(d2);
			if (dist > max_d) return;
			clusters.add(-n_out, cs - n_out * ca.r, ct, std::max(0.0f, ca.r - dist), tri_sub, tri_mat, true, 0.999f, 1.0e-2f, false); return;
		}
	}

	const SupportFn sa_fn = ca.sup_a.as_support();
	bool skip_gjk = false;
	if (ca.is_box) {
		const bool is_sharp = (ca.box_r <= 1.0e-6f);
		if (!box_tri_sat_overlap(*ca.sup_a.rot_T, ca.box_t, ca.box_he, slop, is_sharp, v0, v1, v2, tri_n)) return;
		skip_gjk = is_sharp && (active_edges == 0u);
	}
	if (!skip_gjk) {
		const TriSupportLocal tri_sup{v0, v1, v2};
		const geom::GjkResult gjk = geom::gjk_closest_points(sa_fn, tri_sup.as_support(), ((v0 + v1 + v2) * (1.0f / 3.0f) - ca.center_a).normalized_or(face_ab));
		if (!gjk.intersecting) return;
		if (active_edges != 0u) {
			const geom::EpaResult epa = geom::epa_penetration(sa_fn, tri_sup.as_support(), gjk);
			if (!epa.valid) return;
			bool suppress = single_sided_outward && front_side && SimdVec3::dot(epa.normal, face_ab) < 0.0f;
			if (!suppress) {
				TriFeat feat = TriFeat::Interior; (void)closest_point_tri(epa.point_b, v0, v1, v2, feat);
				suppress = (feat == TriFeat::Interior) || ((active_edges & ((feat <= TriFeat::Edge2) ? static_cast<uint8_t>(1u << (static_cast<uint8_t>(feat) - 1u)) : vert_edge_mask(feat))) == 0u);
				if (!suppress && SimdVec3::dot(epa.normal, face_ab) < 0.995f) {
					const SimdVec3 ev[3][2] = {{v0, v1}, {v1, v2}, {v2, v0}};
					for (uint32_t e = 0u; e < 3u; ++e) if ((active_edges & (1u << e)) == 0u && dist_sq_point_seg(epa.point_b, ev[e][0], ev[e][1]) <= 4.0e-6f) { suppress = true; break; }
				}
			}
			if (!suppress) { clusters.add(epa.normal, epa.point_a, epa.point_b, std::max(0.0f, epa.penetration), tri_sub, tri_mat, true, 0.999f, 1.0e-2f, false); return; }
		}
	}
	if (ca.is_poly_a) {
		SimdVec3 fa_verts[kMaxFaceVerts], fa_normal = SimdVec3::zero();
		const uint32_t fa_count = np_detail::extract_supporting_face_raw(*ctx.rec_a, *ctx.shapes, *ca.sup_a.tf, ca.eff_is_rigid, ca.prim_ov, face_ab, fa_verts, kMaxFaceVerts, fa_normal);
		if (fa_count >= 3u) {
			SimdVec3 tri_poly[3] = {v0, v1, v2}, clipped[kMaxClusterPts];
			const uint32_t cn = geom::clip_polygon_against_face(fa_verts, fa_count, tri_poly, 3u, oriented_face, clipped, kMaxClusterPts);
			uint32_t added = 0u;
			for (uint32_t i = 0u; i < cn; ++i)
				if (const float d = SimdVec3::dot(clipped[i] - v0, face_ab); d >= -slop) { clusters.add(face_ab, clipped[i], clipped[i] - face_ab * d, std::max(0.0f, d), tri_sub, tri_mat, true, 0.999f, 1.0e-2f, false); ++added; }
			if (added > 0u) return;
		}
	}
	const SimdVec3 pa = sa_fn(face_ab);
	const float depth = SimdVec3::dot(pa - v0, face_ab);
	if (depth >= -slop) clusters.add(face_ab, pa, pa - face_ab * depth, std::max(0.0f, depth), tri_sub, tri_mat, true, 0.999f, 1.0e-2f, false);
}

[[nodiscard]] uint8_t compute_hf_active_edges(
	const HeightFieldGrid &hf, uint32_t gx, uint32_t gy, uint32_t tri_half, SimdVec3 n) noexcept {
	const uint32_t cx = hf.width() - 1u, cz = hf.height() - 1u;
	const SimdVec3 sc = hf.cell_scale();
	auto pt = [&](uint32_t ix, uint32_t iy) noexcept {
		return SimdVec3(static_cast<float>(ix) * sc.x(), hf.height_at(ix, iy) * sc.y(), static_cast<float>(iy) * sc.z());
	};
	auto active = [&](bool ok, uint32_t ngx, uint32_t ngy, uint32_t half,
	                  uint32_t opp_x, uint32_t opp_y, uint32_t sh_x, uint32_t sh_y) noexcept {
		if (!ok || hf.is_hole_cell(ngx, ngy)) return true;
		const SimdVec3 p00 = pt(ngx, ngy), p11 = pt(ngx + 1u, ngy + 1u);
		const SimdVec3 nn = ((half == 0u) ? SimdVec3::cross(pt(ngx, ngy + 1u) - p00, p11 - p00)
		                                  : SimdVec3::cross(p11 - p00, pt(ngx + 1u, ngy) - p00)).normalized_or(SimdVec3::unit_y());
		// Suppress coplanar and concave dihedral seams (neighbor opposite vertex lies above current triangle plane).
		if (SimdVec3::dot(n, nn) > TriangleMesh::kDefaultActiveEdgeCosThreshold) return false;
		return SimdVec3::dot(n, pt(opp_x, opp_y) - pt(sh_x, sh_y)) <= 1.0e-6f;
	};
	uint8_t m = 0u;
	if (tri_half == 0u) {
		m |= (gx > 0u ? active(true, gx - 1u, gy, 1u, gx - 1u, gy, gx, gy) : true) ? 1u : 0u;
		m |= active(gy + 1u < cz, gx, gy + 1u, 1u, gx + 1u, gy + 2u, gx, gy + 1u) ? 2u : 0u;
		m |= active(true, gx, gy, 1u, gx + 1u, gy, gx, gy) ? 4u : 0u;
	} else {
		m |= active(true, gx, gy, 0u, gx, gy + 1u, gx, gy) ? 1u : 0u;
		m |= active(gx + 1u < cx, gx + 1u, gy, 0u, gx + 2u, gy + 1u, gx + 1u, gy) ? 2u : 0u;
		m |= (gy > 0u ? active(true, gx, gy - 1u, 0u, gx, gy - 1u, gx, gy) : true) ? 4u : 0u;
	}
	return m;
}

void build_26_dirs(SimdVec3 out_dirs[26]) noexcept {
	uint32_t k = 0u;
	for (int x = -1; x <= 1; ++x)
		for (int y = -1; y <= 1; ++y)
			for (int z = -1; z <= 1; ++z)
				if (x || y || z) out_dirs[k++] = SimdVec3(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)).normalized();
}

void collide_convex_with_mesh(const NonConvexCtx &ctx) noexcept {
	const TriangleMesh *mesh = ctx.shapes->mesh(ctx.rec_b->payload_index);
	if (!mesh || !mesh->valid()) return;
	const float slop = ctx.cfg->contact_slop;
	const auto verts = mesh->vertices();
	if (ctx.tf_b_is_rigid) {
		const SimdMat44 a_in_mesh = (*ctx.tf_b_inv_mat) * (*ctx.tf_a_mat);
		const SimdMat44 baked_in_mesh = ctx.has_baked_a ? ((*ctx.tf_b_inv_mat) * (*ctx.baked_tf_a)) : a_in_mesh;
		const LocalBounds a_lb = ctx.tf_a_is_rigid
			? compute_world_bounds_arvo(ctx.rec_a->local_bounds, a_in_mesh)
			: compute_world_bounds_arvo(ctx.bounds_a, *ctx.tf_b_inv_mat);
		const LocalBounds qbox = pad_bounds(a_lb, slop);
		if (!qbox.is_valid() || !qbox.overlaps(mesh->bounds())) return;
		const SimdMat44 &eff_tf = ctx.has_baked_a ? baked_in_mesh : a_in_mesh;
		const SimdMat44 a_rot_T = eff_tf.transposed_3x3();
		const TriColliderA ca = TriColliderA::make(ctx, eff_tf, a_rot_T, qbox, 0.0f);
		ClusterSet clusters;
		clusters.max_clusters = std::min(ctx.cfg->max_manifolds_per_pair, kMaxClusters);
		mesh->query_aabb(qbox, [&](SubShapeId tri_sub) noexcept {
			const uint32_t ti = static_cast<uint32_t>(tri_sub.bits);
			const geom::IndexedTriangle &tri = mesh->get_triangle(tri_sub);
			const SimdVec3 v0 = verts[tri.i0], v1 = verts[tri.i1], v2 = verts[tri.i2];
			const LocalBounds tb{SimdVec3::min(SimdVec3::min(v0, v1), v2), SimdVec3::max(SimdVec3::max(v0, v1), v2)};
			if (!tb.overlaps(qbox)) return;
			collide_convex_with_triangle(ctx, ca, v0, v1, v2, mesh->triangle_normal(ti), tri.active_edges, tri_sub, tri.material_id, true, false, clusters);
		});
		if (clusters.count > 0u) clusters.flush(ctx, ctx.tf_b_mat);
		return;
	}
	const LocalBounds qbox = pad_bounds(compute_world_bounds_arvo(ctx.bounds_a, *ctx.tf_b_inv_mat), slop);
	if (!qbox.is_valid() || !qbox.overlaps(mesh->bounds())) return;
	const SimdMat44 &eff_tf = ctx.has_baked_a ? *ctx.baked_tf_a : *ctx.tf_a_mat;
	const SimdMat44 a_rot_T = eff_tf.transposed_3x3();
	const TriColliderA ca = TriColliderA::make(ctx, eff_tf, a_rot_T, ctx.bounds_a, slop);
	ClusterSet clusters;
	clusters.max_clusters = std::min(ctx.cfg->max_manifolds_per_pair, kMaxClusters);
	mesh->query_aabb(qbox, [&](SubShapeId tri_sub) noexcept {
		const geom::IndexedTriangle &tri = mesh->get_triangle(tri_sub);
		const SimdVec3 w0 = ctx.tf_b_mat->transform_point(verts[tri.i0]), w1 = ctx.tf_b_mat->transform_point(verts[tri.i1]), w2 = ctx.tf_b_mat->transform_point(verts[tri.i2]);
		collide_convex_with_triangle(ctx, ca, w0, w1, w2, SimdVec3::cross(w1 - w0, w2 - w0).normalized_or(SimdVec3::zero()), tri.active_edges, tri_sub, tri.material_id, true, false, clusters);
	});
	clusters.flush(ctx);
}

void collide_convex_with_heightfield(const NonConvexCtx &ctx) noexcept {
	const HeightFieldGrid *hf = ctx.shapes->heightfield(ctx.rec_b->payload_index);
	if (!hf || !hf->is_initialized()) return;
	const bool solid_halfspace = !hf->has_sdf_layer();
	const float slop = ctx.cfg->contact_slop;
	const LocalBounds qbox = pad_bounds(compute_world_bounds_arvo(ctx.bounds_a, *ctx.tf_b_inv_mat), slop);
	const SimdMat44 &eff_tf = ctx.has_baked_a ? *ctx.baked_tf_a : *ctx.tf_a_mat;
	const SimdMat44 a_rot_T = eff_tf.transposed_3x3();
	const TriColliderA ca = TriColliderA::make(ctx, eff_tf, a_rot_T, ctx.bounds_a, slop);
	ClusterSet clusters;
	clusters.max_clusters = std::min(ctx.cfg->max_manifolds_per_pair, kMaxClusters);
	hf->query_aabb_triangles(qbox, [&](SimdVec3 lv0, SimdVec3 lv1, SimdVec3 lv2, SubShapeId sub, MaterialId tri_mat) noexcept {
		uint32_t gx = 0u, gy = 0u, tri_half = 0u;
		uint8_t active_edges = 0x07u;
		if (HeightFieldGrid::decode_sub_shape_id(sub, gx, gy, tri_half)) {
			active_edges = compute_hf_active_edges(*hf, gx, gy, tri_half, SimdVec3::cross(lv1 - lv0, lv2 - lv0).normalized_or(SimdVec3::unit_y()));
		}
		const SimdVec3 w0 = ctx.tf_b_mat->transform_point(lv0), w1 = ctx.tf_b_mat->transform_point(lv1), w2 = ctx.tf_b_mat->transform_point(lv2);
		collide_convex_with_triangle(ctx, ca, w0, w1, w2, SimdVec3::cross(w1 - w0, w2 - w0).normalized_or(SimdVec3::zero()), active_edges, sub, tri_mat, true, solid_halfspace, clusters);
	});
	// Solid half-space restoring contact on non-SDF terrain: if crater rim uplift or fast discrete impact
	// leaves a body beneath the thin triangle shell, restore it upward regardless of burial depth.
	// Skipped when an SDF layer is attached so underground tunnels never eject bodies.
	if (clusters.count == 0u && solid_halfspace) {
		const SimdVec3 c_hf = qbox.center();
		const geom::HeightSample hs = hf->sample_height(c_hf.x(), c_hf.z());
		if (hs.valid && c_hf.y() < hs.height) {
			const SimdVec3 surf_n = ctx.tf_b_normal_mat->transform_dir(hs.normal).normalized_or(SimdVec3::unit_y());
			const SimdVec3 n_ab = -surf_n;
			const SimdVec3 surf_pt = ctx.tf_b_mat->transform_point(SimdVec3(c_hf.x(), hs.height, c_hf.z()));
			const ConvexSupportRef sa{&ctx};
			const SimdVec3 pa = sa.as_support()(n_ab);
			const float depth = SimdVec3::dot(pa - surf_pt, n_ab);
			if (depth > 0.0f) {
				clusters.add(n_ab, pa, pa - n_ab * depth, depth, SubShapeId::empty(), hs.material_id, true, 0.999f, 1.0e-2f, true);
			}
		}
	}
	clusters.flush(ctx);
}

void collide_convex_with_sdf(const NonConvexCtx &ctx) noexcept {
	const SdfVolume *sdf = ctx.shapes->sdf(ctx.rec_b->payload_index);
	if (!sdf || !sdf->is_initialized()) return;
	const SimdMat44 &inv_b = *ctx.tf_b_inv_mat;
	const SimdMat44 &inv_b_t = *ctx.tf_b_normal_mat;
	const float slop = ctx.cfg->contact_slop;
	ClusterSet clusters;
	clusters.max_clusters = std::min(ctx.cfg->max_manifolds_per_pair, kMaxClusters);
	auto add_sdf_hit = [&](SimdVec3 n_ab, SimdVec3 pa, SimdVec3 pz_s, SimdVec3 pz_w, float pen, bool is_sp) noexcept {
		clusters.add(n_ab, pa, pz_w, std::max(0.0f, pen),
			SdfVolume::encode_brick_sub_shape_id(sdf->world_to_brick(pz_s)),
			sdf->default_material(), false, 0.90f, -1.0f, is_sp);
	};
	auto eval_pt = [&](SimdVec3 pw, bool is_sp, SimdVec3 sc, float sr) noexcept -> bool {
		const SimdVec3 ps = inv_b.transform_point(pw);
		const geom::SdfSample s = sdf->sample_sdf(ps);
		if (!s.valid || s.distance > slop || s.normal.length_sq() < 1.0e-8f) return false;
		SimdVec3 pz_s = ps - s.normal * s.distance, grad_s = s.normal;
		if (const geom::SdfSample s2 = sdf->sample_sdf(pz_s); s2.valid && s2.normal.length_sq() >= 1.0e-8f && std::abs(s2.distance) < std::abs(s.distance)) {
			pz_s -= s2.normal * s2.distance; grad_s = s2.normal;
		}
		const SimdVec3 n_ab = -inv_b_t.transform_dir(grad_s).normalized_or(SimdVec3::zero());
		if (n_ab.length_sq() < 1.0e-8f) return false;
		const SimdVec3 pz_w = ctx.tf_b_mat->transform_point(pz_s);
		if (is_sp) add_sdf_hit(n_ab, sc + n_ab * sr, pz_s, pz_w, sr - SimdVec3::dot(pz_w - sc, n_ab), true);
		else add_sdf_hit(n_ab, pw, pz_s, pz_w, SimdVec3::dot(pw - pz_w, n_ab), false);
		return true;
	};
	if (ctx.has_baked_a && ctx.baked_a->kind == ShapeKind::Sphere) {
		const SimdVec3 sc = ctx.baked_tf_a->translation(); const float sr = ctx.baked_a->data.sphere.radius;
		SimdVec3 dirs[26]; build_26_dirs(dirs);
		bool hit = false;
		for (uint32_t i = 0u; i < 26u; ++i) hit |= eval_pt(sc + dirs[i] * sr, true, sc, sr);
		const SimdVec3 cs = inv_b.transform_point(sc);
		if (const geom::SdfSample s0 = sdf->sample_sdf(cs); s0.valid && s0.normal.length_sq() >= 1.0e-8f) {
			const SimdVec3 n_ab = -inv_b_t.transform_dir(s0.normal).normalized_or(SimdVec3::zero());
			if (n_ab.length_sq() >= 1.0e-8f) {
				const SimdVec3 pz_s = cs - s0.normal * s0.distance, pz_w = ctx.tf_b_mat->transform_point(pz_s);
				const float dw = SimdVec3::dot(pz_w - sc, n_ab);
				if (s0.distance <= 0.0f || (!hit && dw <= sr + slop && !eval_pt(sc + n_ab * sr, true, sc, sr))) add_sdf_hit(n_ab, sc + n_ab * sr, pz_s, pz_w, sr - dw, true);
			}
		}
		clusters.flush(ctx); return;
	}
	const ConvexPrimitive &prim = ctx.has_baked_a ? *ctx.baked_a : ctx.rec_a->primitive;
	const SimdMat44 &am = ctx.has_baked_a ? *ctx.baked_tf_a : *ctx.tf_a_mat;
	const ShapeKind k = ctx.rec_a->kind;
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
		if (const ConvexHull *hull = ctx.shapes->hull(ctx.rec_a->payload_index); hull && hull->valid()) {
			const auto verts = hull->vertices();
			for (std::size_t i = 0u, st = std::max<std::size_t>(1u, (verts.size() + 63u) / 64u); i < verts.size(); i += st) test_local(verts[i]);
		}
	} else {
		SimdVec3 dirs[26]; build_26_dirs(dirs);
		const ConvexSupportRef sup{&ctx};
		for (uint32_t i = 0u; i < 26u; ++i) hit |= eval_pt(sup.as_support()(dirs[i]), false, SimdVec3::zero(), 0.0f);
	}
	// Sample overlapping active SDF bricks projected onto shape A so large boxes/convexes detect interior SDF bumps.
	LocalBounds box_sdf = pad_bounds(compute_world_bounds_arvo(ctx.bounds_a, inv_b), slop);
	bool can_scan = box_sdf.is_valid();
	if (can_scan && sdf->background_value() >= 0.0f) {
		const LocalBounds ab = sdf->active_bounds();
		if (!ab.is_valid()) can_scan = false;
		else {
			box_sdf.min = SimdVec3::max(box_sdf.min, ab.min - SimdVec3::splat(slop));
			box_sdf.max = SimdVec3::min(box_sdf.max, ab.max + SimdVec3::splat(slop));
			can_scan = box_sdf.is_valid();
		}
	}
	if (can_scan) {
		const SimdMat44 inv_a = ctx.tf_a_is_rigid ? am.inversed_rigid() : am.inversed_4x4();
		const ConvexHull *hull = (k == ShapeKind::ConvexHull) ? ctx.shapes->hull(ctx.rec_a->payload_index) : nullptr;
		auto probe_sdf_pt = [&](SimdVec3 ps) noexcept {
			auto test_clamped = [&](SimdVec3 cand_s) noexcept {
				const SimdVec3 pw = ctx.tf_b_mat->transform_point(cand_s), pl = inv_a.transform_point(pw);
				if (k == ShapeKind::Box) test_local(SimdVec3::clamp(pl, -prim.data.box.half_extents, prim.data.box.half_extents));
				else if (k == ShapeKind::ConvexHull) { if (hull && hull->valid() && hull->contains_point(pl, slop)) hit |= eval_pt(pw, false, SimdVec3::zero(), 0.0f); }
				else test_local(geom::closest_point(prim, pl).point);
			};
			test_clamped(ps);
			if (const geom::SdfSample s = sdf->sample_sdf(ps); s.valid && s.distance > 0.0f && s.normal.length_sq() >= 1.0e-8f) test_clamped(ps - s.normal * s.distance);
		};
		const geom::BrickCoord bmin = sdf->world_to_brick(box_sdf.min), bmax = sdf->world_to_brick(box_sdf.max);
		const int64_t nx = static_cast<int64_t>(bmax.x) - bmin.x + 1, ny = static_cast<int64_t>(bmax.y) - bmin.y + 1, nz = static_cast<int64_t>(bmax.z) - bmin.z + 1;
		if (nx > 0 && ny > 0 && nz > 0 && nx * ny * nz <= 512) {
			const bool fine = (nx * ny * nz <= 64);
			for (int32_t bz = bmin.z; bz <= bmax.z; ++bz)
				for (int32_t by = bmin.y; by <= bmax.y; ++by)
					for (int32_t bx = bmin.x; bx <= bmax.x; ++bx) {
						const geom::BrickCoord bc{bx, by, bz};
						const geom::OccupancyState st = sdf->brick_state(bc);
						if (st == geom::OccupancyState::Empty || st == geom::OccupancyState::Unloaded) continue;
						const LocalBounds bb = sdf->brick_bounds(bc), ov{SimdVec3::max(bb.min, box_sdf.min), SimdVec3::min(bb.max, box_sdf.max)};
						if (!ov.is_valid()) continue;
						probe_sdf_pt(ov.center());
						if (fine && st == geom::OccupancyState::Mixed) {
							const SimdVec3 c = ov.center(), q = ov.half_extents() * 0.5f;
							for (int sx = -1; sx <= 1; sx += 2) for (int sy = -1; sy <= 1; sy += 2) for (int sz = -1; sz <= 1; sz += 2)
								probe_sdf_pt(c + SimdVec3(q.x() * static_cast<float>(sx), q.y() * static_cast<float>(sy), q.z() * static_cast<float>(sz)));
						}
					}
		} else if (k == ShapeKind::Box) {
			const SimdVec3 h = prim.data.box.half_extents;
			for (int u = -2; u <= 2; ++u) for (int v = -2; v <= 2; ++v) {
				const float fu = static_cast<float>(u) * (1.0f / 3.0f), fv = static_cast<float>(v) * (1.0f / 3.0f);
				test_local(SimdVec3(fu * h.x(), -h.y(), fv * h.z())); test_local(SimdVec3(fu * h.x(), h.y(), fv * h.z()));
				test_local(SimdVec3(-h.x(), fu * h.y(), fv * h.z())); test_local(SimdVec3(h.x(), fu * h.y(), fv * h.z()));
				test_local(SimdVec3(fu * h.x(), fv * h.y(), -h.z())); test_local(SimdVec3(fu * h.x(), fv * h.y(), h.z()));
			}
		}
	}
	if (!hit) (void)eval_pt(ctx.bounds_a.center(), false, SimdVec3::zero(), 0.0f);
	clusters.flush(ctx, nullptr, true);
}

void collide_convex_with_spherical_terrain(const NonConvexCtx &ctx) noexcept {
	const geom::SphericalHeightField *st = ctx.shapes->spherical_terrain(ctx.rec_b->payload_index);
	if (!st || !st->is_initialized()) return;
	const bool exact_d = (ctx.b_depth == 0u);
	auto to_p = [&](SimdVec3 pw) noexcept -> math::SimdDVec3 { return exact_d ? ctx.b_rot.inv_rotate(math::SimdDVec3::from_vec3f(pw) - ctx.b_rel_origin) : math::SimdDVec3::from_vec3f(ctx.tf_b_inv_mat->transform_point(pw)); };
	auto from_p = [&](math::SimdDVec3 ps) noexcept -> SimdVec3 { return exact_d ? (ctx.b_rot.rotate(ps) + ctx.b_rel_origin).to_vec3f() : ctx.tf_b_mat->transform_point(ps.to_vec3f()); };
	auto n_to_w = [&](math::SimdDVec3 nd) noexcept -> SimdVec3 { return exact_d ? ctx.b_rot.rotate(nd).to_vec3f() : ctx.tf_b_normal_mat->transform_dir(nd.to_vec3f()); };
	const float slop = ctx.cfg->contact_slop;
	const SimdVec3 rad_w = n_to_w(to_p(ctx.bounds_a.center()).normalized_or(math::SimdDVec3::unit_y())).normalized_or(SimdVec3::unit_y());
	ClusterSet clusters; clusters.max_clusters = std::min(ctx.cfg->max_manifolds_per_pair, kMaxClusters);
	if (ctx.has_baked_a && ctx.baked_a->kind == ShapeKind::Sphere) {
		const SimdVec3 sc = ctx.baked_tf_a->translation(); const float sr = ctx.baked_a->data.sphere.radius;
		if (const auto hit = st->collide_sphere(to_p(sc), static_cast<double>(sr)); hit.hit) {
			const SimdVec3 n_ab = (-n_to_w(hit.normal)).normalized_or(-rad_w);
			clusters.add(n_ab, sc + n_ab * sr, from_p(hit.point), static_cast<float>(hit.penetration), SubShapeId{0u}, ctx.mat_b, false, 0.90f, -1.0f, true);
		}
		clusters.flush(ctx, nullptr, true); return;
	}
	auto eval_pt = [&](SimdVec3 pw) noexcept {
		const math::SimdDVec3 ps = to_p(pw); const double r = ps.length();
		const math::SimdDVec3 dir = (r > 1.0e-12) ? (ps / r) : math::SimdDVec3::unit_y();
		const double sdf = (r > 1.0e-12) ? (r - st->sample_radius(dir)) : -st->min_radius_m();
		if (sdf > static_cast<double>(slop)) return;
		const SimdVec3 n_ab = (-n_to_w(st->sample_normal(dir))).normalized_or(-rad_w);
		clusters.add(n_ab, pw, pw - n_ab * static_cast<float>(-sdf), std::max(0.0f, static_cast<float>(-sdf)), SubShapeId{0u}, ctx.mat_b, false, 0.90f, -1.0f, false);
	};
	const ConvexPrimitive &prim = ctx.has_baked_a ? *ctx.baked_a : ctx.rec_a->primitive;
	const SimdMat44 &am = ctx.has_baked_a ? *ctx.baked_tf_a : *ctx.tf_a_mat;
	const ShapeKind k = ctx.rec_a->kind;
	eval_pt(ConvexSupportRef{&ctx}.as_support()(-rad_w));
	if (k == ShapeKind::Box) {
		const SimdVec3 h = prim.data.box.half_extents;
		for (int i = 0; i < 8; ++i) eval_pt(am.transform_point(SimdVec3((i & 1) ? h.x() : -h.x(), (i & 2) ? h.y() : -h.y(), (i & 4) ? h.z() : -h.z())));
	} else if (k == ShapeKind::Capsule || k == ShapeKind::TaperedCapsule) {
		const bool tap = (k == ShapeKind::TaperedCapsule);
		const float hh = tap ? prim.data.tapered_capsule.half_height : prim.data.capsule.half_height;
		eval_pt(am.transform_point(SimdVec3(0.0f, hh, 0.0f)) - rad_w * (tap ? prim.data.tapered_capsule.top_radius : prim.data.capsule.radius));
		eval_pt(am.transform_point(SimdVec3(0.0f, -hh, 0.0f)) - rad_w * (tap ? prim.data.tapered_capsule.bottom_radius : prim.data.capsule.radius));
	} else if (k == ShapeKind::Cylinder || k == ShapeKind::TaperedCylinder) {
		const bool tap = (k == ShapeKind::TaperedCylinder);
		const float hh = tap ? prim.data.tapered_cylinder.half_height : prim.data.cylinder.half_height;
		const float rt = tap ? prim.data.tapered_cylinder.top_radius : prim.data.cylinder.radius;
		const float rb = tap ? prim.data.tapered_cylinder.bottom_radius : prim.data.cylinder.radius;
		eval_pt(am.transform_point(SimdVec3(0.0f, hh, 0.0f))); eval_pt(am.transform_point(SimdVec3(0.0f, -hh, 0.0f)));
		for (int i = 0; i < 8; ++i) {
			const float a = static_cast<float>(i) * (0.25f * static_cast<float>(units::kPi)), ca = std::cos(a), sa = std::sin(a);
			eval_pt(am.transform_point(SimdVec3(ca * rt, hh, sa * rt))); eval_pt(am.transform_point(SimdVec3(ca * rb, -hh, sa * rb)));
		}
	} else if (k == ShapeKind::ConvexHull) {
		if (const ConvexHull *hull = ctx.shapes->hull(ctx.rec_a->payload_index); hull && hull->valid()) {
			const auto verts = hull->vertices();
			for (std::size_t i = 0u, st = std::max<std::size_t>(1u, (verts.size() + 63u) / 64u); i < verts.size(); i += st) eval_pt(am.transform_point(verts[i]));
		}
	}
	clusters.flush(ctx, nullptr, true);
}
} // namespace
namespace np_detail {
void try_capsule_face_manifold(
	const ShapeRecord &cap_rec, const SimdMat44 &cap_tf, const ConvexPrimitive &cap_prim,
	const ShapeRecord &face_rec, const SimdMat44 &face_tf, bool face_is_rigid, const ConvexPrimitive *face_prim_override,
	const ShapeStore &shapes, SimdVec3 epa_normal, bool cap_is_a, float slop, ContactPatch &io_patch) noexcept {
	const SimdVec3 face_dir = cap_is_a ? -epa_normal : epa_normal;
	SimdVec3 rf_v[kMaxFaceVerts], rf_n = SimdVec3::zero();
	const uint32_t rf_c = extract_supporting_face_raw(face_rec, shapes, face_tf, face_is_rigid, face_prim_override, face_dir, rf_v, kMaxFaceVerts, rf_n);
	if (rf_c < 3u || SimdVec3::dot(rf_n, face_dir) < 0.85f) return;
	const float hh = (cap_rec.kind == ShapeKind::Capsule) ? cap_prim.data.capsule.half_height : cap_prim.data.tapered_capsule.half_height;
	const float rt = (cap_rec.kind == ShapeKind::Capsule) ? cap_prim.data.capsule.radius : cap_prim.data.tapered_capsule.top_radius;
	const float rb = (cap_rec.kind == ShapeKind::Capsule) ? cap_prim.data.capsule.radius : cap_prim.data.tapered_capsule.bottom_radius;
	const SimdVec3 p0 = cap_tf.transform_point(SimdVec3(0.0f, -hh, 0.0f)), p1 = cap_tf.transform_point(SimdVec3(0.0f, hh, 0.0f)), seg = p1 - p0;
	if (seg.length_sq() <= 1.0e-8f || std::abs(SimdVec3::dot(seg.normalized(), rf_n)) >= 0.35f) return;
	const SimdVec3 mtd = cap_tf.transposed_3x3().transform_dir(-rf_n);
	const float mtd_len = mtd.length();
	const SimdVec3 radial_dir = (mtd_len > 1.0e-8f) ? cap_tf.transform_dir(mtd / mtd_len) : -rf_n;
	const SimdVec3 q0 = p0 + radial_dir * rb, q1 = p1 + radial_dir * rt;
	float t0 = 0.0f, t1 = 1.0f;
	for (uint32_t e = 0u; e < rf_c; ++e) {
		const SimdVec3 v0 = rf_v[e], v1 = rf_v[(e + 1u) % rf_c], en = SimdVec3::cross(v1 - v0, rf_n);
		const float d0 = SimdVec3::dot(q0 - v0, en), d1 = SimdVec3::dot(q1 - v0, en);
		if (d0 > 0.0f && d1 > 0.0f) return;
		if (d0 > 0.0f) t0 = std::max(t0, d0 / (d0 - d1)); else if (d1 > 0.0f) t1 = std::min(t1, d0 / (d0 - d1));
		if (t0 > t1) return;
	}
	const SimdVec3 pts[2] = {q0 + (q1 - q0) * t0, q0 + (q1 - q0) * t1};
	SimdVec3 ca[2], cb[2]; float cd[2]; uint32_t cn = 0u;
	for (uint32_t k = 0u; k < 2u; ++k) {
		if (k == 1u && (pts[1] - pts[0]).length_sq() < 1.0e-6f) continue;
		const float depth = SimdVec3::dot(rf_v[0] - pts[k], rf_n);
		if (depth < -slop) continue;
		const SimdVec3 on_ref = pts[k] + rf_n * depth;
		ca[cn] = cap_is_a ? pts[k] : on_ref; cb[cn] = cap_is_a ? on_ref : pts[k]; cd[cn++] = std::max(0.0f, depth);
	}
	if (cn == 2u) geom::reduce_manifold_to_4(ca, cb, cd, 2u, cap_is_a ? -rf_n : rf_n, io_patch);
}
void collide_convex_vs_nonconvex(
	uint32_t slot_a, uint32_t slot_b, SpacePos base_origin, math::SimdDVec3 b_rel_origin, math::DQuat b_rot, MaterialId mat_a, MaterialId mat_b,
	const ShapeStore &shapes, const matter::MaterialTable &materials, const NarrowphaseConfig &cfg, core::AlignedBuffer<ContactManifold> &out,
	const ShapeRecord &rec_a, const SimdMat44 &tf_a_mat, bool tf_a_is_rigid, const ConvexPrimitive &baked_a, const SimdMat44 &baked_tf_a, bool has_baked_a, const LocalBounds &bounds_a, SubShapeId sub_a,
	const ShapeRecord &rec_b, const SimdMat44 &tf_b_mat, bool tf_b_is_rigid, const SimdMat44 &tf_b_inv_mat, const SimdMat44 &tf_b_normal_mat,
	const geom::CompoundLayout *const *b_layouts, const uint32_t *b_children, uint32_t b_depth) noexcept {
	const NonConvexCtx ctx{slot_a, slot_b, base_origin, b_rel_origin, b_rot, mat_a, mat_b, &shapes, &materials, &cfg, &out,
		&rec_a, &tf_a_mat, tf_a_is_rigid, &baked_a, &baked_tf_a, has_baked_a, bounds_a, sub_a,
		&rec_b, &tf_b_mat, tf_b_is_rigid, &tf_b_inv_mat, &tf_b_normal_mat, b_layouts, b_children, b_depth};
	if (rec_b.kind == ShapeKind::TriangleMesh) collide_convex_with_mesh(ctx);
	else if (rec_b.kind == ShapeKind::HeightField) collide_convex_with_heightfield(ctx);
	else if (rec_b.kind == ShapeKind::SphericalTerrain) collide_convex_with_spherical_terrain(ctx);
	else collide_convex_with_sdf(ctx);
}
} // namespace np_detail
} // namespace boil::spatial

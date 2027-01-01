// Boil Physics Engine — Layer 5 Soft-Body vs. TriangleMesh Swept CCD & Concave-Corner Clamp
// SPDX-License-Identifier: MIT

#include "L5_domains/soft/soft_triangle_mesh.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace boil::soft::trimesh_detail {
namespace {

inline constexpr float kDetEps = 1.0e-10f;
inline constexpr float kBaryEps = 1.0e-5f;

[[nodiscard]] inline uint8_t vertex_incident_edge_mask(TriFeature feat) noexcept {
	switch (feat) {
	case TriFeature::Vert0: return 0b101u;
	case TriFeature::Vert1: return 0b011u;
	case TriFeature::Vert2: return 0b110u;
	default: return 0u;
	}
}

[[nodiscard]] inline bool is_edge_active_for_side(
	uint8_t mask_ext, uint8_t edge_idx, float side_sign) noexcept {
	const uint8_t shift = (side_sign >= 0.0f)
		? edge_idx
		: static_cast<uint8_t>(edge_idx + geom::kActiveEdgeBackShift);
	return (mask_ext & (1u << shift)) != 0u;
}

[[nodiscard]] inline bool intersect_segment_triangle(
	math::SimdVec3 p0, math::SimdVec3 p1,
	math::SimdVec3 v0, math::SimdVec3 e1, math::SimdVec3 e2,
	float max_t, float &out_t, float &out_det) noexcept {
	const math::SimdVec3 dir = p1 - p0;
	const math::SimdVec3 pvec = math::SimdVec3::cross(dir, e2);
	const float det = math::SimdVec3::dot(e1, pvec);
	if (std::abs(det) <= kDetEps) return false;
	const float inv_det = 1.0f / det;
	const math::SimdVec3 tvec = p0 - v0;
	const float u = math::SimdVec3::dot(tvec, pvec) * inv_det;
	if (u < -kBaryEps || u > 1.0f + kBaryEps) return false;
	const math::SimdVec3 qvec = math::SimdVec3::cross(tvec, e1);
	const float v = math::SimdVec3::dot(dir, qvec) * inv_det;
	if (v < -kBaryEps || (u + v) > 1.0f + kBaryEps) return false;
	const float t = math::SimdVec3::dot(e2, qvec) * inv_det;
	if (t < 0.0f || t > max_t) return false;
	out_t = t;
	out_det = det;
	return true;
}

[[nodiscard]] SweptHit swept_point_vs_strip_interval(
	const geom::TriangleMesh &mesh,
	TriStripSoA &strip,
	math::SimdVec3 p0_world,
	math::SimdVec3 p1_world,
	const PoseLocal64 &pose0,
	const PoseLocal64 &pose1,
	const MeshChildAffine &body_to_mesh,
	math::SimdVec3 x0_orig,
	math::SimdVec3 ref_n_orig,
	float child_max_scale,
	float child_offset_len,
	float dtheta_sub,
	float thickness_local,
	const SoftTriangleMeshConfig &cfg,
	core::AlignedBuffer<uint32_t, 64> &cand_scratch) noexcept {
	SweptHit best{};
	const auto verts = mesh.vertices();
	const auto tris = mesh.triangles();
	const auto tri_e1 = mesh.triangle_e1();
	const auto tri_e2 = mesh.triangle_e2();
	const auto tri_bounds = mesh.triangle_bounds();
	const auto tri_max_r = mesh.triangle_max_radii();

	const math::SimdVec3 x0 = pose0.world_to_mesh_point(body_to_mesh, p0_world);
	const math::SimdVec3 x1 = pose1.world_to_mesh_point(body_to_mesh, p1_world);
	const math::SimdVec3 dx_loc = x1 - x0;
	const float disp_loc = dx_loc.length();
	const float max_r_strip_body = child_offset_len + child_max_scale * strip.max_r_strip;
	const float curved_pad =
		0.25f * dtheta_sub * disp_loc + 0.125f * dtheta_sub * dtheta_sub * max_r_strip_body;

	const float pad = thickness_local + curved_pad;
	strip.visit_box_unique(
		std::min(x0.x(), x1.x()) - pad, std::min(x0.y(), x1.y()) - pad, std::min(x0.z(), x1.z()) - pad,
		std::max(x0.x(), x1.x()) + pad, std::max(x0.y(), x1.y()) + pad, std::max(x0.z(), x1.z()) + pad,
		cand_scratch);
	if (cand_scratch.empty()) return best;

	const bool use_accd =
		cfg.use_accd && (dtheta_sub > 1.0e-5f) && (curved_pad > cfg.accd_curved_pad_threshold);
	if (use_accd) {
		float max_r_loc = 0.0f;
		for (uint32_t ti : cand_scratch.span()) max_r_loc = std::max(max_r_loc, tri_max_r[ti]);
		const float max_r_body = child_offset_len + child_max_scale * max_r_loc;
		const float rel_lin =
			((p1_world - pose1.pos.to_vec3f()) - (p0_world - pose0.pos.to_vec3f())).length();
		const float r_p = std::max(
			pose0.world_to_local_point(p0_world).length(),
			pose1.world_to_local_point(p1_world).length());
		const float lip_bound = std::max(rel_lin + dtheta_sub * std::max(r_p, max_r_body), 1.0e-5f);
		const float d_stop = std::max(0.002f, 0.05f * thickness_local);

		float t = 0.0f;
		for (uint32_t it = 0u; it < cfg.accd_max_iters; ++it) {
			const PoseLocal64 pt_pose = pose0.interpolate(pose1, t);
			const math::SimdVec3 xt =
				pt_pose.world_to_mesh_point(body_to_mesh, p0_world + (p1_world - p0_world) * t);

			float best_d2 = 1.0e30f;
			uint32_t best_ti = kInvalidIndex;
			math::SimdVec3 best_cp = math::SimdVec3::zero();
			TriFeature best_feat = TriFeature::Interior;
			for (uint32_t ti : cand_scratch.span()) {
				const geom::LocalBounds &tb = tri_bounds[ti];
				const float qx = std::max({tb.min.x() - xt.x(), 0.0f, xt.x() - tb.max.x()});
				const float qy = std::max({tb.min.y() - xt.y(), 0.0f, xt.y() - tb.max.y()});
				const float qz = std::max({tb.min.z() - xt.z(), 0.0f, xt.z() - tb.max.z()});
				if (qx * qx + qy * qy + qz * qz > best_d2) continue;
				const geom::IndexedTriangle &tri = tris[ti];
				TriFeature feat = TriFeature::Interior;
				float u = 0.0f, v = 0.0f;
				const math::SimdVec3 cp = closest_point_on_triangle_e1e2(
					xt, verts[tri.i0], tri_e1[ti], tri_e2[ti], feat, u, v);
				const float d2 = (xt - cp).length_sq();
				if (d2 < best_d2) { best_d2 = d2; best_ti = ti; best_cp = cp; best_feat = feat; }
			}
			if (best_ti == kInvalidIndex) break;
			const float d = std::sqrt(best_d2);
			if (d <= thickness_local + d_stop) {
				const math::SimdVec3 diff = xt - best_cp;
				const math::SimdVec3 nf = mesh.triangle_normal(best_ti);
				const float d0_orig = math::SimdVec3::dot(x0_orig - verts[tris[best_ti].i0], nf);
				float side = (d0_orig >= 0.0f) ? 1.0f : -1.0f;
				if (std::abs(d0_orig) <= 1.0e-6f) {
					side = (math::SimdVec3::dot(diff, nf) >= 0.0f || best_d2 <= 1.0e-12f) ? 1.0f : -1.0f;
				}
				best.hit = true;
				best.t = t;
				best.tri_idx = best_ti;
				best.cp_local = best_cp;
				best.x_stop_local = xt;
				best.side_sign = side;
				best.n_local = eval_pseudonormal(mesh, best_ti, best_feat, diff, best_d2, side);
				best.ref_n_local = ref_n_orig;
				best.used_accd = true;
				return best;
			}
			t += std::max(0.9f * (d - thickness_local) / lip_bound, 1.0e-5f);
			if (t > 1.0f) break;
		}
		// Iteration cap or t > 1: fall through to exact chord crossing so nothing ever misses.
	}

	float best_t = 1.00001f;
	for (uint32_t ti : cand_scratch.span()) {
		const geom::IndexedTriangle &tri = tris[ti];
		const math::SimdVec3 v0 = verts[tri.i0];
		const math::SimdVec3 e1 = tri_e1[ti];
		const math::SimdVec3 e2 = tri_e2[ti];
		const math::SimdVec3 nf = mesh.triangle_normal(ti);

		// Lock sidedness strictly to original step-start position x0_orig.
		const float d0_orig = math::SimdVec3::dot(x0_orig - v0, nf);
		const float side = (d0_orig >= 0.0f) ? 1.0f : -1.0f;

		float t_hit = 0.0f, det = 0.0f;
		if (intersect_segment_triangle(x0, x1, v0, e1, e2, best_t, t_hit, det) && t_hit < best_t) {
			best_t = t_hit;
			best.hit = true;
			best.t = t_hit;
			best.tri_idx = ti;
			best.cp_local = x0 + dx_loc * t_hit;
			best.x_stop_local = best.cp_local;
			best.side_sign = side;
			best.n_local = nf * side;
			best.ref_n_local = ref_n_orig;
			best.used_accd = use_accd;
		}

		// Offset thickness-slab crossing when approaching the surface from outside.
		const float d0_s = math::SimdVec3::dot(x0 - v0, nf) * side;
		const float d1_s = math::SimdVec3::dot(x1 - v0, nf) * side;
		if (d0_s >= thickness_local && d1_s < thickness_local) {
			const float t_off = (d0_s - thickness_local) / std::max(d0_s - d1_s, 1.0e-12f);
			if (t_off >= 0.0f && t_off < best_t) {
				const math::SimdVec3 pt = x0 + dx_loc * t_off;
				TriFeature feat = TriFeature::Interior;
				float u = 0.0f, v = 0.0f;
				const math::SimdVec3 cp = closest_point_on_triangle_e1e2(pt, v0, e1, e2, feat, u, v);
				const math::SimdVec3 diff = pt - cp;
				const float d2 = diff.length_sq();
				const float lim = thickness_local + 1.0e-3f;
				if (d2 <= lim * lim) {
					best_t = t_off;
					best.hit = true;
					best.t = t_off;
					best.tri_idx = ti;
					best.cp_local = cp;
					best.x_stop_local = pt;
					best.side_sign = side;
					best.n_local = eval_pseudonormal(mesh, ti, feat, diff, d2, side);
					best.ref_n_local = ref_n_orig;
					best.used_accd = use_accd;
				}
			}
		}
	}
	return best;
}

} // namespace

math::SimdDVec3 PoseLocal64::delta_rotvec(const math::DQuat &q0, const math::DQuat &q1) noexcept {
	math::DQuat dq = q1 * q0.conjugate();
	if (dq.w() < 0.0) dq = math::DQuat(vnegq_f64(dq.lo), vnegq_f64(dq.hi));
	const double sh_sq = dq.imaginary().length_sq();
	if (sh_sq <= 1.0e-24) return dq.imaginary() * 2.0;
	const double sh = std::sqrt(sh_sq);
	return dq.imaginary() * ((2.0 * std::atan2(sh, dq.w())) / sh);
}

PoseLocal64 PoseLocal64::interpolate(const PoseLocal64 &end, float t) const noexcept {
	PoseLocal64 out = *this;
	const double td = static_cast<double>(t);
	out.pos = pos + (end.pos - pos) * td;
	const math::SimdDVec3 dtheta = delta_rotvec(rot, end.rot);
	out.rot = rot.integrate_angular_velocity(dtheta, td).normalized();
	return out;
}

math::SimdVec3 closest_point_on_triangle_e1e2(
	math::SimdVec3 p, math::SimdVec3 a, math::SimdVec3 ab, math::SimdVec3 ac,
	TriFeature &out_feature, float &out_u, float &out_v) noexcept {
	const math::SimdVec3 ap = p - a;
	const float d1 = math::SimdVec3::dot(ab, ap);
	const float d2 = math::SimdVec3::dot(ac, ap);
	if (d1 <= 0.0f && d2 <= 0.0f) {
		out_feature = TriFeature::Vert0; out_u = 0.0f; out_v = 0.0f; return a;
	}
	const math::SimdVec3 b = a + ab;
	const math::SimdVec3 bp = p - b;
	const float d3 = math::SimdVec3::dot(ab, bp);
	const float d4 = math::SimdVec3::dot(ac, bp);
	if (d3 >= 0.0f && d4 <= d3) {
		out_feature = TriFeature::Vert1; out_u = 1.0f; out_v = 0.0f; return b;
	}
	const float vc = d1 * d4 - d3 * d2;
	if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
		const float u = d1 / (d1 - d3);
		out_feature = TriFeature::Edge0; out_u = u; out_v = 0.0f;
		return a + ab * u;
	}
	const math::SimdVec3 c = a + ac;
	const math::SimdVec3 cp = p - c;
	const float d5 = math::SimdVec3::dot(ab, cp);
	const float d6 = math::SimdVec3::dot(ac, cp);
	if (d6 >= 0.0f && d5 <= d6) {
		out_feature = TriFeature::Vert2; out_u = 0.0f; out_v = 1.0f; return c;
	}
	const float vb = d5 * d2 - d1 * d6;
	if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
		const float v = d2 / (d2 - d6);
		out_feature = TriFeature::Edge2; out_u = 0.0f; out_v = v;
		return a + ac * v;
	}
	const float va = d3 * d6 - d5 * d4;
	if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
		const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
		out_feature = TriFeature::Edge1; out_u = 1.0f - w; out_v = w;
		return b + (c - b) * w;
	}
	const float denom = va + vb + vc;
	if (denom <= 1.0e-20f) {
		out_feature = TriFeature::Vert0; out_u = 0.0f; out_v = 0.0f; return a;
	}
	const float inv_denom = 1.0f / denom;
	const float u = vb * inv_denom;
	const float v = vc * inv_denom;
	out_feature = TriFeature::Interior; out_u = u; out_v = v;
	return a + ab * u + ac * v;
}

math::SimdVec3 eval_pseudonormal(
	const geom::TriangleMesh &mesh, uint32_t ti, TriFeature feat,
	math::SimdVec3 diff, float dist_sq, float side_sign) noexcept {
	const math::SimdVec3 n_face = mesh.triangle_normal(ti) * side_sign;
	const uint8_t mask_ext = mesh.packed_active_edges()[ti];
	const geom::IndexedTriangle &tri = mesh.triangles()[ti];

	if (feat == TriFeature::Edge0 || feat == TriFeature::Edge1 || feat == TriFeature::Edge2) {
		const uint8_t ei = static_cast<uint8_t>(static_cast<uint8_t>(feat) - static_cast<uint8_t>(TriFeature::Edge0));
		const math::SimdVec3 pn = mesh.edge_pseudonormals()[static_cast<std::size_t>(ti) * 3u + ei] * side_sign;
		if (is_edge_active_for_side(mask_ext, ei, side_sign) && dist_sq > 1.0e-12f) {
			const math::SimdVec3 radial = diff / std::sqrt(dist_sq);
			return (math::SimdVec3::dot(radial, pn) >= -0.25f) ? radial : pn;
		}
		return pn;
	}
	if (feat == TriFeature::Vert0 || feat == TriFeature::Vert1 || feat == TriFeature::Vert2) {
		const uint8_t im = vertex_incident_edge_mask(feat);
		const uint8_t side_bits = (side_sign >= 0.0f)
			? static_cast<uint8_t>(mask_ext & geom::kActiveEdgeFrontMask)
			: static_cast<uint8_t>((mask_ext >> geom::kActiveEdgeBackShift) & geom::kActiveEdgeFrontMask);
		const uint32_t vi = (feat == TriFeature::Vert0) ? tri.i0 : ((feat == TriFeature::Vert1) ? tri.i1 : tri.i2);
		const math::SimdVec3 pn = mesh.vertex_pseudonormals()[vi] * side_sign;
		if ((side_bits & im) != 0u && dist_sq > 1.0e-12f) {
			const math::SimdVec3 radial = diff / std::sqrt(dist_sq);
			return (math::SimdVec3::dot(radial, pn) >= -0.25f) ? radial : pn;
		}
		return pn;
	}
	return n_face;
}

bool query_strip_discrete(
	const geom::TriangleMesh &mesh, const TriStripSoA &strip, math::SimdVec3 p,
	float thickness, bool smooth_interp, TriContact &out_hit) noexcept {
	out_hit = TriContact{};
	const float qmin_x = p.x() - thickness, qmax_x = p.x() + thickness;
	const float qmin_y = p.y() - thickness, qmax_y = p.y() + thickness;
	const float qmin_z = p.z() - thickness, qmax_z = p.z() + thickness;
	const float thick_sq = thickness * thickness;
	const auto verts = mesh.vertices();
	const auto tris = mesh.triangles();
	const auto tri_e1 = mesh.triangle_e1();
	const auto tri_e2 = mesh.triangle_e2();
	const auto packed = mesh.packed_active_edges();
	const auto vert_pn = mesh.vertex_pseudonormals();

	float best_dist_sq = thick_sq;
	TriFeature best_feat = TriFeature::Interior;
	uint32_t best_ti = kInvalidIndex;
	math::SimdVec3 best_cp = math::SimdVec3::zero();
	float best_side = 1.0f;
	math::SimdVec3 blend_n_sum = math::SimdVec3::zero();
	float blend_w_sum = 0.0f;

	auto eval_tri = [&](uint32_t s) noexcept {
		if (strip.maxx[s] < qmin_x || strip.minx[s] > qmax_x ||
		    strip.maxy[s] < qmin_y || strip.miny[s] > qmax_y ||
		    strip.maxz[s] < qmin_z || strip.minz[s] > qmax_z) return;
		const uint32_t ti = strip.tri_ids[s];
		const geom::IndexedTriangle &tri = tris[ti];
		TriFeature feat = TriFeature::Interior;
		float u = 0.0f, v = 0.0f;
		const math::SimdVec3 cp = closest_point_on_triangle_e1e2(p, verts[tri.i0], tri_e1[ti], tri_e2[ti], feat, u, v);
		const math::SimdVec3 diff = p - cp;
		const float dsq = diff.length_sq();
		if (dsq >= thick_sq) return;

		const math::SimdVec3 nf = mesh.triangle_normal(ti);
		const float side = (math::SimdVec3::dot(diff, nf) >= 0.0f || dsq <= 1.0e-12f) ? 1.0f : -1.0f;

		if (smooth_interp) {
			const float d = std::sqrt(dsq);
			const float w = (thickness - d) * (thickness - d);
			const uint8_t mask_ext = packed[ti];
			const uint8_t side_bits = (side >= 0.0f)
				? static_cast<uint8_t>(mask_ext & geom::kActiveEdgeFrontMask)
				: static_cast<uint8_t>((mask_ext >> geom::kActiveEdgeBackShift) & geom::kActiveEdgeFrontMask);
			const bool is_boundary = (mask_ext & geom::kActiveEdgeBoundaryBit) != 0u;
			math::SimdVec3 tri_n;
			if (!is_boundary && side_bits == 0u) {
				tri_n = (vert_pn[tri.i0] * (1.0f - u - v) + vert_pn[tri.i1] * u + vert_pn[tri.i2] * v)
					        .normalized_or(nf, 1.0e-12f) * side;
			} else {
				tri_n = eval_pseudonormal(mesh, ti, feat, diff, dsq, side);
			}
			blend_n_sum += tri_n * w;
			blend_w_sum += w;
		}

		const bool strictly_closer = dsq < best_dist_sq;
		const bool seam_tie = (best_ti != kInvalidIndex) && (feat == TriFeature::Interior) &&
		                      (best_feat != TriFeature::Interior) && (dsq <= best_dist_sq + 1.0e-10f);
		if (strictly_closer || seam_tie) {
			best_dist_sq = std::min(best_dist_sq, dsq);
			best_ti = ti;
			best_feat = feat;
			best_cp = cp;
			best_side = side;
		}
	};

	if (strip.binned) {
		const uint32_t cid = strip.cell_index_for_point(p);
		const uint32_t beg = strip.cell_offsets[cid];
		const uint32_t end = strip.cell_offsets[cid + 1u];
		for (uint32_t k = beg; k < end; ++k) eval_tri(strip.cell_tris[k]);
	} else {
		static constexpr uint32_t kBits[4] = {1u, 2u, 4u, 8u};
		const uint32x4_t bits_v = vld1q_u32(kBits);
		for (uint32_t base = 0u; base < strip.padded_count; base += 4u) {
			const uint32x4_t hx = vandq_u32(vcleq_f32(vld1q_f32(strip.minx.data() + base), vdupq_n_f32(qmax_x)),
			                                vcgeq_f32(vld1q_f32(strip.maxx.data() + base), vdupq_n_f32(qmin_x)));
			const uint32x4_t hy = vandq_u32(vcleq_f32(vld1q_f32(strip.miny.data() + base), vdupq_n_f32(qmax_y)),
			                                vcgeq_f32(vld1q_f32(strip.maxy.data() + base), vdupq_n_f32(qmin_y)));
			const uint32x4_t hz = vandq_u32(vcleq_f32(vld1q_f32(strip.minz.data() + base), vdupq_n_f32(qmax_z)),
			                                vcgeq_f32(vld1q_f32(strip.maxz.data() + base), vdupq_n_f32(qmin_z)));
			uint32_t mask = vaddvq_u32(vandq_u32(vandq_u32(vandq_u32(hx, hy), hz), bits_v));
			while (mask != 0u) {
				const uint32_t lane = static_cast<uint32_t>(std::countr_zero(mask));
				mask &= (mask - 1u);
				eval_tri(base + lane);
			}
		}
	}

	if (best_ti == kInvalidIndex) return false;
	const math::SimdVec3 diff = p - best_cp;
	out_hit.hit = true;
	out_hit.tri_idx = best_ti;
	out_hit.feat = best_feat;
	out_hit.cp = best_cp;
	out_hit.dist = std::sqrt(best_dist_sq);
	out_hit.side_sign = best_side;
	if (smooth_interp && blend_w_sum > 1.0e-16f) {
		out_hit.normal = blend_n_sum.normalized_or(mesh.triangle_normal(best_ti) * best_side, 1.0e-16f);
		out_hit.signed_dist = math::SimdVec3::dot(diff, out_hit.normal);
	} else {
		out_hit.normal = eval_pseudonormal(mesh, best_ti, best_feat, diff, best_dist_sq, best_side);
		out_hit.signed_dist = out_hit.dist;
	}
	return true;
}

SweptHit swept_point_vs_strip_ccd(
	const geom::TriangleMesh &mesh,
	TriStripSoA &strip,
	math::SimdVec3 p0_world,
	math::SimdVec3 p1_world,
	const PoseLocal64 &pose0,
	const PoseLocal64 &pose1,
	const MeshChildAffine &mesh_to_body,
	const MeshChildAffine &body_to_mesh,
	float child_max_scale,
	float child_offset_len,
	float dtheta_mag,
	float thickness_local,
	const SoftTriangleMeshConfig &cfg,
	core::AlignedBuffer<uint32_t, 64> &cand_scratch) noexcept {
	(void)mesh_to_body;
	const math::SimdVec3 x0_orig = pose0.world_to_mesh_point(body_to_mesh, p0_world);
	const math::SimdVec3 x1_orig = pose1.world_to_mesh_point(body_to_mesh, p1_world);
	const math::SimdVec3 ref_n_orig = (x0_orig - x1_orig).normalized_or(math::SimdVec3::unit_y(), 1.0e-12f);

	// Proto C locked fast-spin guard: sub-sweep into ceil(dtheta / 0.15 rad) intervals.
	if (dtheta_mag > cfg.max_subsweep_dtheta_rad && cfg.max_subsweep_dtheta_rad > 1.0e-4f) {
		const uint32_t num_subs = std::min<uint32_t>(
			64u, static_cast<uint32_t>(std::ceil(dtheta_mag / cfg.max_subsweep_dtheta_rad)));
		const float sub_dtheta = dtheta_mag / static_cast<float>(num_subs);
		const float inv_n = 1.0f / static_cast<float>(num_subs);
		bool any_accd = false;
		for (uint32_t s = 0u; s < num_subs; ++s) {
			const float a = static_cast<float>(s) * inv_n;
			const float b = static_cast<float>(s + 1u) * inv_n;
			const math::SimdVec3 pa = p0_world + (p1_world - p0_world) * a;
			const math::SimdVec3 pb = p0_world + (p1_world - p0_world) * b;
			const PoseLocal64 ba = pose0.interpolate(pose1, a);
			const PoseLocal64 bb = pose0.interpolate(pose1, b);
			SweptHit h = swept_point_vs_strip_interval(
				mesh, strip, pa, pb, ba, bb, body_to_mesh, x0_orig, ref_n_orig,
				child_max_scale, child_offset_len, sub_dtheta, thickness_local, cfg, cand_scratch);
			any_accd = any_accd || h.used_accd;
			if (h.hit) {
				h.t = a + (b - a) * h.t;
				h.used_accd = any_accd;
				return h;
			}
		}
		TriContact tc{};
		if (query_strip_discrete(mesh, strip, x1_orig, thickness_local, cfg.smooth_pseudonormals, tc)) {
			const math::SimdVec3 nf = mesh.triangle_normal(tc.tri_idx);
			const float d0_orig = math::SimdVec3::dot(x0_orig - mesh.vertices()[mesh.triangles()[tc.tri_idx].i0], nf);
			const float side = (std::abs(d0_orig) > 1.0e-6f) ? ((d0_orig >= 0.0f) ? 1.0f : -1.0f) : tc.side_sign;
			const math::SimdVec3 diff = x1_orig - tc.cp;
			const math::SimdVec3 n_out = (side != tc.side_sign)
				? eval_pseudonormal(mesh, tc.tri_idx, tc.feat, diff, diff.length_sq(), side)
				: tc.normal;
			return SweptHit{true, 1.0f, tc.tri_idx, tc.cp, x1_orig, n_out, ref_n_orig, side, any_accd};
		}
		return SweptHit{};
	}

	SweptHit hit = swept_point_vs_strip_interval(
		mesh, strip, p0_world, p1_world, pose0, pose1, body_to_mesh, x0_orig, ref_n_orig,
		child_max_scale, child_offset_len, dtheta_mag, thickness_local, cfg, cand_scratch);
	if (hit.hit) return hit;

	// Discrete fallback preserves smooth barycentric vertex-PN interpolation on resting/draping cloth.
	TriContact tc{};
	if (query_strip_discrete(mesh, strip, x1_orig, thickness_local, cfg.smooth_pseudonormals, tc)) {
		const math::SimdVec3 nf = mesh.triangle_normal(tc.tri_idx);
		const float d0_orig = math::SimdVec3::dot(x0_orig - mesh.vertices()[mesh.triangles()[tc.tri_idx].i0], nf);
		const float side = (std::abs(d0_orig) > 1.0e-6f) ? ((d0_orig >= 0.0f) ? 1.0f : -1.0f) : tc.side_sign;
		const math::SimdVec3 diff = x1_orig - tc.cp;
		hit.hit = true;
		hit.t = 1.0f;
		hit.tri_idx = tc.tri_idx;
		hit.cp_local = tc.cp;
		hit.x_stop_local = x1_orig;
		hit.side_sign = side;
		hit.n_local = (side != tc.side_sign)
			? eval_pseudonormal(mesh, tc.tri_idx, tc.feat, diff, diff.length_sq(), side)
			: tc.normal;
		hit.ref_n_local = ref_n_orig;
	}
	return hit;
}

void resolve_concave_corner_local(
	const geom::TriangleMesh &mesh,
	TriStripSoA &strip,
	math::SimdVec3 &io_x,
	math::SimdVec3 x0_orig,
	math::SimdVec3 ref_n_local,
	float thickness_local,
	uint32_t max_passes,
	core::AlignedBuffer<uint32_t, 64> &cand_scratch) noexcept {
	const auto verts = mesh.vertices();
	const auto tris = mesh.triangles();
	const auto tri_e1 = mesh.triangle_e1();
	const auto tri_e2 = mesh.triangle_e2();
	const float thick_sq = thickness_local * thickness_local;

	for (uint32_t pass = 0u; pass < max_passes; ++pass) {
		strip.visit_box_unique(
			io_x.x() - thickness_local, io_x.y() - thickness_local, io_x.z() - thickness_local,
			io_x.x() + thickness_local, io_x.y() + thickness_local, io_x.z() + thickness_local,
			cand_scratch);
		bool pushed = false;
		for (uint32_t ti : cand_scratch.span()) {
			const geom::IndexedTriangle &tri = tris[ti];
			const math::SimdVec3 v0 = verts[tri.i0];
			TriFeature feat = TriFeature::Interior;
			float u = 0.0f, v = 0.0f;
			const math::SimdVec3 cp = closest_point_on_triangle_e1e2(io_x, v0, tri_e1[ti], tri_e2[ti], feat, u, v);
			const math::SimdVec3 diff = io_x - cp;
			const float d2 = diff.length_sq();
			if (d2 >= thick_sq) continue;
			const math::SimdVec3 nf = mesh.triangle_normal(ti);
			const float d0_orig = math::SimdVec3::dot(x0_orig - v0, nf);
			// Ignore opposite-sided backplate triangles relative to the vertex's locked entry side.
			if (d0_orig < 0.0f && math::SimdVec3::dot(nf, ref_n_local) < -0.5f) continue;
			float side = (d0_orig >= 0.0f) ? 1.0f : -1.0f;
			if (std::abs(d0_orig) <= 1.0e-6f) {
				side = (math::SimdVec3::dot(diff, nf) >= 0.0f || d2 <= 1.0e-12f) ? 1.0f : -1.0f;
			}
			const math::SimdVec3 n = eval_pseudonormal(mesh, ti, feat, diff, d2, side);
			const float pen = thickness_local - math::SimdVec3::dot(diff, n);
			if (pen > 1.0e-5f) {
				io_x += n * pen;
				pushed = true;
			}
		}
		if (!pushed) break;
	}
}

} // namespace boil::soft::trimesh_detail

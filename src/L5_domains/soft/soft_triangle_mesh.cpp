// Boil Physics Engine — Layer 5 Soft-Body vs. TriangleMesh Strip Assembly & Symmetric Jacobi Solver
// SPDX-License-Identifier: MIT

#include "L5_domains/soft/soft_triangle_mesh.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace boil::soft {

bool MeshChildAffine::invert(
	MeshChildAffine &out_inv, float &out_min_scale, float &out_max_scale, float &out_det_sign) const noexcept {
	const math::SimdVec3 r0 = math::SimdVec3::cross(c1, c2);
	const math::SimdVec3 r1 = math::SimdVec3::cross(c2, c0);
	const math::SimdVec3 r2 = math::SimdVec3::cross(c0, c1);
	const float det = math::SimdVec3::dot(c0, r0);
	if (!std::isfinite(det) || std::abs(det) < 1.0e-12f) return false;
	const float inv_det = 1.0f / det;
	const math::SimdVec3 i0 = r0 * inv_det, i1 = r1 * inv_det, i2 = r2 * inv_det;
	out_inv.c0 = math::SimdVec3(i0.x(), i1.x(), i2.x());
	out_inv.c1 = math::SimdVec3(i0.y(), i1.y(), i2.y());
	out_inv.c2 = math::SimdVec3(i0.z(), i1.z(), i2.z());
	out_inv.t = -(out_inv.c0 * t.x() + out_inv.c1 * t.y() + out_inv.c2 * t.z());
	const float inv_norm = std::max({out_inv.c0.length(), out_inv.c1.length(), out_inv.c2.length()});
	out_min_scale = (inv_norm > 1.0e-8f) ? (1.0f / inv_norm) : 1.0f;
	out_max_scale = std::max({c0.length(), c1.length(), c2.length()});
	out_det_sign = (det < 0.0f) ? -1.0f : 1.0f;
	return true;
}

math::SimdVec3 MeshChildAffine::transform_normal_from_inv(
	const MeshChildAffine &inv, float det_sign, math::SimdVec3 n_loc) const noexcept {
	const math::SimdVec3 nw(
		math::SimdVec3::dot(inv.c0, n_loc) * det_sign,
		math::SimdVec3::dot(inv.c1, n_loc) * det_sign,
		math::SimdVec3::dot(inv.c2, n_loc) * det_sign);
	return nw.normalized_or(math::SimdVec3::unit_y());
}

bool shape_contains_triangle_mesh(const geom::ShapeStore &shapes, ShapeHandle shape, uint32_t depth) noexcept {
	if (depth >= 16u) return false;
	const geom::ShapeRecord *rec = shapes.find(shape);
	if (rec == nullptr) return false;
	switch (rec->kind) {
	case geom::ShapeKind::TriangleMesh:
		return true;
	case geom::ShapeKind::Scaled:
	case geom::ShapeKind::Transformed:
	case geom::ShapeKind::OffsetCom:
		return shape_contains_triangle_mesh(shapes, rec->decorator.child, depth + 1u);
	case geom::ShapeKind::Compound: {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr) return false;
		for (uint32_t i = 0u; i < comp->child_count(); ++i) {
			if (comp->is_child_enabled(i) &&
			    shape_contains_triangle_mesh(shapes, comp->children()[i].shape, depth + 1u)) {
				return true;
			}
		}
		return false;
	}
	default:
		return false;
	}
}

namespace trimesh_detail {

bool TriStripSoA::build_from_aabb(
	const geom::TriangleMesh &mesh,
	const geom::LocalBounds &box,
	float pad,
	uint32_t bin_threshold) noexcept {
	sort_scratch.clear();
	mesh.query_swept_aabb(box, [&](SubShapeId id) noexcept {
		(void)sort_scratch.try_push_back(static_cast<uint32_t>(id.bits));
	});
	count = static_cast<uint32_t>(sort_scratch.size());
	if (count == 0u) {
		padded_count = 0u;
		binned = false;
		max_r_strip = 0.0f;
		return true;
	}

	padded_count = (count + 3u) & ~3u;
	if (minx.try_resize(padded_count) != ErrorCode::Ok ||
	    miny.try_resize(padded_count) != ErrorCode::Ok ||
	    minz.try_resize(padded_count) != ErrorCode::Ok ||
	    maxx.try_resize(padded_count) != ErrorCode::Ok ||
	    maxy.try_resize(padded_count) != ErrorCode::Ok ||
	    maxz.try_resize(padded_count) != ErrorCode::Ok ||
	    tri_ids.try_resize(padded_count) != ErrorCode::Ok) {
		count = 0u;
		padded_count = 0u;
		binned = false;
		return false;
	}

	const auto tri_bounds = mesh.triangle_bounds();
	const auto tri_max_r = mesh.triangle_max_radii();
	float mr = 0.0f;
	for (uint32_t s = 0u; s < count; ++s) {
		const uint32_t ti = sort_scratch[s];
		tri_ids[s] = ti;
		const geom::LocalBounds &b = tri_bounds[ti];
		minx[s] = b.min.x(); miny[s] = b.min.y(); minz[s] = b.min.z();
		maxx[s] = b.max.x(); maxy[s] = b.max.y(); maxz[s] = b.max.z();
		mr = std::max(mr, tri_max_r[ti]);
	}
	max_r_strip = mr;
	for (uint32_t s = count; s < padded_count; ++s) {
		minx[s] = miny[s] = minz[s] = 1.0e30f;
		maxx[s] = maxy[s] = maxz[s] = -1.0e30f;
		tri_ids[s] = 0u;
	}
	build_sub_bins(box, pad, bin_threshold);
	return true;
}

void TriStripSoA::build_sub_bins(const geom::LocalBounds &query_bounds, float pad, uint32_t threshold) noexcept {
	binned = false;
	if (count <= threshold || count == 0u) return;

	const math::SimdVec3 ext = query_bounds.max - query_bounds.min;
	if (ext.x() <= ext.y() && ext.x() <= ext.z()) { axis_u = 1u; axis_v = 2u; }
	else if (ext.y() <= ext.x() && ext.y() <= ext.z()) { axis_u = 0u; axis_v = 2u; }
	else { axis_u = 0u; axis_v = 1u; }

	auto comp = [](math::SimdVec3 v, uint32_t a) noexcept -> float {
		return (a == 0u) ? v.x() : ((a == 1u) ? v.y() : v.z());
	};
	const float min_u = comp(query_bounds.min, axis_u);
	const float max_u = comp(query_bounds.max, axis_u);
	const float min_v = comp(query_bounds.min, axis_v);
	const float max_v = comp(query_bounds.max, axis_v);
	const float span_u = std::max(max_u - min_u, 1.0e-3f);
	const float span_v = std::max(max_v - min_v, 1.0e-3f);

	grid_res = (count <= 256u) ? 8u : 16u;
	const uint32_t num_cells = grid_res * grid_res;
	origin_u = min_u;
	origin_v = min_v;
	inv_cell_u = static_cast<float>(grid_res) / span_u;
	inv_cell_v = static_cast<float>(grid_res) / span_v;

	if (cell_counts.try_resize(num_cells, 0u) != ErrorCode::Ok ||
	    cell_offsets.try_resize(num_cells + 1u, 0u) != ErrorCode::Ok) {
		return;
	}
	std::fill_n(cell_counts.data(), num_cells, 0u);

	const float *tmin_u = (axis_u == 0u) ? minx.data() : ((axis_u == 1u) ? miny.data() : minz.data());
	const float *tmax_u = (axis_u == 0u) ? maxx.data() : ((axis_u == 1u) ? maxy.data() : maxz.data());
	const float *tmin_v = (axis_v == 0u) ? minx.data() : ((axis_v == 1u) ? miny.data() : minz.data());
	const float *tmax_v = (axis_v == 0u) ? maxx.data() : ((axis_v == 1u) ? maxy.data() : maxz.data());

	auto to_cell = [this](float val, float orig, float inv_c) noexcept -> uint32_t {
		return static_cast<uint32_t>(std::clamp(
			static_cast<int>(std::floor((val - orig) * inv_c)), 0, static_cast<int>(grid_res) - 1));
	};

	for (uint32_t s = 0u; s < count; ++s) {
		if (tmax_u[s] + pad < min_u || tmin_u[s] - pad > max_u ||
		    tmax_v[s] + pad < min_v || tmin_v[s] - pad > max_v) continue;
		const uint32_t u0 = to_cell(tmin_u[s] - pad, origin_u, inv_cell_u);
		const uint32_t u1 = to_cell(tmax_u[s] + pad, origin_u, inv_cell_u);
		const uint32_t v0 = to_cell(tmin_v[s] - pad, origin_v, inv_cell_v);
		const uint32_t v1 = to_cell(tmax_v[s] + pad, origin_v, inv_cell_v);
		for (uint32_t cv = v0; cv <= v1; ++cv) {
			const uint32_t row = cv * grid_res;
			for (uint32_t cu = u0; cu <= u1; ++cu) ++cell_counts[row + cu];
		}
	}

	uint32_t total = 0u;
	for (uint32_t c = 0u; c < num_cells; ++c) {
		cell_offsets[c] = total;
		total += cell_counts[c];
		cell_counts[c] = 0u;
	}
	cell_offsets[num_cells] = total;
	if (cell_tris.try_resize(total) != ErrorCode::Ok ||
	    query_stamps.try_resize(count, 0u) != ErrorCode::Ok) {
		return;
	}

	for (uint32_t s = 0u; s < count; ++s) {
		if (tmax_u[s] + pad < min_u || tmin_u[s] - pad > max_u ||
		    tmax_v[s] + pad < min_v || tmin_v[s] - pad > max_v) continue;
		const uint32_t u0 = to_cell(tmin_u[s] - pad, origin_u, inv_cell_u);
		const uint32_t u1 = to_cell(tmax_u[s] + pad, origin_u, inv_cell_u);
		const uint32_t v0 = to_cell(tmin_v[s] - pad, origin_v, inv_cell_v);
		const uint32_t v1 = to_cell(tmax_v[s] + pad, origin_v, inv_cell_v);
		for (uint32_t cv = v0; cv <= v1; ++cv) {
			const uint32_t row = cv * grid_res;
			for (uint32_t cu = u0; cu <= u1; ++cu) {
				const uint32_t cid = row + cu;
				cell_tris[cell_offsets[cid] + cell_counts[cid]++] = s;
			}
		}
	}
	binned = true;
}

uint32_t TriStripSoA::cell_index_for_point(math::SimdVec3 p) const noexcept {
	const float pu = (axis_u == 0u) ? p.x() : ((axis_u == 1u) ? p.y() : p.z());
	const float pv = (axis_v == 0u) ? p.x() : ((axis_v == 1u) ? p.y() : p.z());
	const int cu = std::clamp(
		static_cast<int>(std::floor((pu - origin_u) * inv_cell_u)), 0, static_cast<int>(grid_res) - 1);
	const int cv = std::clamp(
		static_cast<int>(std::floor((pv - origin_v) * inv_cell_v)), 0, static_cast<int>(grid_res) - 1);
	return static_cast<uint32_t>(cv) * grid_res + static_cast<uint32_t>(cu);
}

void TriStripSoA::visit_box_unique(
	float bmin_x, float bmin_y, float bmin_z,
	float bmax_x, float bmax_y, float bmax_z,
	core::AlignedBuffer<uint32_t, 64> &out_tri_ids) noexcept {
	out_tri_ids.clear();
	if (!binned) {
		static constexpr uint32_t kBits[4] = {1u, 2u, 4u, 8u};
		const uint32x4_t bits_v = vld1q_u32(kBits);
		for (uint32_t base = 0u; base < padded_count; base += 4u) {
			const uint32x4_t hx = vandq_u32(vcleq_f32(vld1q_f32(minx.data() + base), vdupq_n_f32(bmax_x)),
			                                vcgeq_f32(vld1q_f32(maxx.data() + base), vdupq_n_f32(bmin_x)));
			const uint32x4_t hy = vandq_u32(vcleq_f32(vld1q_f32(miny.data() + base), vdupq_n_f32(bmax_y)),
			                                vcgeq_f32(vld1q_f32(maxy.data() + base), vdupq_n_f32(bmin_y)));
			const uint32x4_t hz = vandq_u32(vcleq_f32(vld1q_f32(minz.data() + base), vdupq_n_f32(bmax_z)),
			                                vcgeq_f32(vld1q_f32(maxz.data() + base), vdupq_n_f32(bmin_z)));
			uint32_t mask = vaddvq_u32(vandq_u32(vandq_u32(vandq_u32(hx, hy), hz), bits_v));
			while (mask != 0u) {
				const uint32_t lane = static_cast<uint32_t>(std::countr_zero(mask));
				mask &= (mask - 1u);
				(void)out_tri_ids.try_push_back(tri_ids[base + lane]);
			}
		}
		return;
	}
	auto comp3 = [](float x, float y, float z, uint32_t a) noexcept {
		return (a == 0u) ? x : ((a == 1u) ? y : z);
	};
	const float qmin_u = comp3(bmin_x, bmin_y, bmin_z, axis_u);
	const float qmax_u = comp3(bmax_x, bmax_y, bmax_z, axis_u);
	const float qmin_v = comp3(bmin_x, bmin_y, bmin_z, axis_v);
	const float qmax_v = comp3(bmax_x, bmax_y, bmax_z, axis_v);
	const uint32_t u0 = static_cast<uint32_t>(std::clamp(
		static_cast<int>(std::floor((qmin_u - origin_u) * inv_cell_u)), 0, static_cast<int>(grid_res) - 1));
	const uint32_t u1 = static_cast<uint32_t>(std::clamp(
		static_cast<int>(std::floor((qmax_u - origin_u) * inv_cell_u)), 0, static_cast<int>(grid_res) - 1));
	const uint32_t v0 = static_cast<uint32_t>(std::clamp(
		static_cast<int>(std::floor((qmin_v - origin_v) * inv_cell_v)), 0, static_cast<int>(grid_res) - 1));
	const uint32_t v1 = static_cast<uint32_t>(std::clamp(
		static_cast<int>(std::floor((qmax_v - origin_v) * inv_cell_v)), 0, static_cast<int>(grid_res) - 1));

	++cur_stamp;
	if (cur_stamp == 0u) {
		std::fill_n(query_stamps.data(), count, 0u);
		cur_stamp = 1u;
	}
	for (uint32_t cv = v0; cv <= v1; ++cv) {
		const uint32_t row = cv * grid_res;
		for (uint32_t cu = u0; cu <= u1; ++cu) {
			const uint32_t cid = row + cu;
			const uint32_t beg = cell_offsets[cid];
			const uint32_t end = cell_offsets[cid + 1u];
			for (uint32_t k = beg; k < end; ++k) {
				const uint32_t s = cell_tris[k];
				if (query_stamps[s] == cur_stamp) continue;
				query_stamps[s] = cur_stamp;
				if (maxx[s] < bmin_x || minx[s] > bmax_x ||
				    maxy[s] < bmin_y || miny[s] > bmax_y ||
				    maxz[s] < bmin_z || minz[s] > bmax_z) continue;
				(void)out_tri_ids.try_push_back(tri_ids[s]);
			}
		}
	}
}

} // namespace trimesh_detail

namespace {

[[nodiscard]] inline math::SimdDVec3 mask_lin_dof_d(math::SimdDVec3 v, uint8_t m) noexcept {
	return math::SimdDVec3(
		(m & matter::kDofTx) ? v.x() : 0.0,
		(m & matter::kDofTy) ? v.y() : 0.0,
		(m & matter::kDofTz) ? v.z() : 0.0);
}

[[nodiscard]] inline math::SimdDVec3 apply_world_inv_inertia_d(
	const math::DQuat &q_eff, const math::SimdVec3 &inv_i, math::SimdDVec3 v_w, uint8_t m) noexcept {
	const math::SimdDVec3 masked(
		(m & matter::kDofRx) ? v_w.x() : 0.0,
		(m & matter::kDofRy) ? v_w.y() : 0.0,
		(m & matter::kDofRz) ? v_w.z() : 0.0);
	if (masked.length_sq() <= 0.0) return math::SimdDVec3::zero();
	const math::SimdDVec3 loc = q_eff.inv_rotate(masked);
	const math::SimdDVec3 out = q_eff.rotate(math::SimdDVec3(
		loc.x() * static_cast<double>(inv_i.x()),
		loc.y() * static_cast<double>(inv_i.y()),
		loc.z() * static_cast<double>(inv_i.z())));
	return math::SimdDVec3(
		(m & matter::kDofRx) ? out.x() : 0.0,
		(m & matter::kDofRy) ? out.y() : 0.0,
		(m & matter::kDofRz) ? out.z() : 0.0);
}

[[nodiscard]] inline bool is_welded_to_body(
	std::span<const PinConstraint> pins, uint32_t v, uint32_t slot) noexcept {
	for (const PinConstraint &pin : pins) {
		if (pin.vertex == v && pin.body_slot == slot && pin.rest_length <= 0.0f) return true;
	}
	return false;
}

struct ContactRec {
	uint32_t v = 0u;
	uint32_t v1 = 0u;
	bool is_mid = false;
	math::SimdVec3 q_local = math::SimdVec3::zero();
	math::SimdVec3 n_local = math::SimdVec3::unit_z();
	math::SimdVec3 x0_local = math::SimdVec3::zero();
	math::SimdVec3 ref_n_local = math::SimdVec3::unit_z();
	math::SimdVec3 x_stop = math::SimdVec3::zero();
	float t_hit = 1.0f;
};

} // namespace

SoftTriangleMeshStats resolve_soft_vs_triangle_mesh(
	SoftBodySim &soft,
	const geom::TriangleMesh &mesh,
	const RigidPose64 &body_pose0,
	const RigidPose64 &body_pose1,
	math::SimdDVec3 body_vel,
	math::SimdDVec3 body_omega,
	const MeshChildAffine &mesh_to_body,
	matter::BodyStore *bodies,
	BodyHandle body_handle,
	uint32_t body_slot,
	const SoftTriangleMeshConfig &cfg,
	float dt) noexcept {
	(void)dt;
	SoftTriangleMeshStats stats{};
	const uint32_t nv = soft.vertex_count();
	if (!mesh.valid() || nv == 0u) return stats;

	MeshChildAffine body_to_mesh{};
	float min_scale = 1.0f, max_scale = 1.0f, det_sign = 1.0f;
	if (!mesh_to_body.invert(body_to_mesh, min_scale, max_scale, det_sign)) return stats;

	const trimesh_detail::PoseLocal64 pose0{body_pose0.pos - soft.origin(), body_pose0.rot};
	const trimesh_detail::PoseLocal64 pose1{body_pose1.pos - soft.origin(), body_pose1.rot};
	if (!pose0.pos.is_finite() || !pose1.pos.is_finite()) return stats;

	const float thickness_w = std::isfinite(cfg.contact_thickness) ? std::max(cfg.contact_thickness, 0.0f) : 0.03f;
	const float thickness_loc = thickness_w / std::max(min_scale, 1.0e-4f);
	const float stiffness = std::isfinite(cfg.stiffness) ? std::clamp(cfg.stiffness, 0.0f, 1.0f) : 0.90f;
	const float friction = std::isfinite(cfg.friction) ? std::clamp(cfg.friction, 0.0f, 1.0f) : 0.35f;
	if (stiffness <= 0.0f || thickness_loc <= 0.0f) return stats;

	const auto sx = soft.step_start_x(), sy = soft.step_start_y(), sz = soft.step_start_z();
	auto px = soft.pos_x_mut(), py = soft.pos_y_mut(), pz = soft.pos_z_mut();
	auto vx = soft.vel_x_mut(), vy = soft.vel_y_mut(), vz = soft.vel_z_mut();
	const auto inv_m = soft.inv_masses();
	const auto pins = soft.pins();
	const bool has_step_start = (sx.size() == nv && sy.size() == nv && sz.size() == nv);

	const float dtheta_mag = static_cast<float>(trimesh_detail::PoseLocal64::delta_rotvec(pose0.rot, pose1.rot).length());
	const float child_offset_len = mesh_to_body.t.length();
	const geom::LocalBounds &mb = mesh.bounds();
	const float max_mesh_r_body = child_offset_len + max_scale * std::max(mb.min.length(), mb.max.length());

	geom::LocalBounds swept_box = geom::LocalBounds::empty();
	float max_disp = 0.0f;
	for (uint32_t i = 0u; i < nv; ++i) {
		const math::SimdVec3 p0 = has_step_start ? math::SimdVec3(sx[i], sy[i], sz[i]) : math::SimdVec3(px[i], py[i], pz[i]);
		const math::SimdVec3 p1(px[i], py[i], pz[i]);
		const math::SimdVec3 x0 = pose0.world_to_mesh_point(body_to_mesh, p0);
		const math::SimdVec3 x1 = pose1.world_to_mesh_point(body_to_mesh, p1);
		swept_box.expand(x0);
		swept_box.expand(x1);
		max_disp = std::max(max_disp, (x1 - x0).length());
	}
	const float curved_pad =
		0.25f * dtheta_mag * max_disp + 0.125f * dtheta_mag * dtheta_mag * max_mesh_r_body;
	const float arc_pad = (dtheta_mag > cfg.max_subsweep_dtheta_rad)
		? (2.0f * std::sin(0.5f * std::min(dtheta_mag, 3.14159265f)) * max_mesh_r_body / std::max(min_scale, 1.0e-4f))
		: 0.0f;
	const float box_pad = thickness_loc + curved_pad + arc_pad + 0.05f;
	swept_box.min -= math::SimdVec3::splat(box_pad);
	swept_box.max += math::SimdVec3::splat(box_pad);
	if (!swept_box.overlaps(mb)) return stats;

	trimesh_detail::TriStripSoA strip;
	stats.bvh_queries = 1u;
	if (!strip.build_from_aabb(mesh, swept_box, thickness_loc + curved_pad, cfg.bin_threshold) || strip.count == 0u) {
		return stats;
	}
	stats.strip_tris = strip.count;
	stats.used_spatial_bins = strip.binned;

	core::AlignedBuffer<uint32_t, 64> cand_scratch;
	(void)cand_scratch.try_reserve(64u);
	core::AlignedBuffer<ContactRec, 64> contacts;
	(void)contacts.try_reserve(nv);

	for (uint32_t i = 0u; i < nv; ++i) {
		if (inv_m[i] <= 0.0f) continue;
		if (body_slot != kInvalidIndex && is_welded_to_body(pins, i, body_slot)) continue;
		const math::SimdVec3 p0 = has_step_start ? math::SimdVec3(sx[i], sy[i], sz[i]) : math::SimdVec3(px[i], py[i], pz[i]);
		const math::SimdVec3 p1(px[i], py[i], pz[i]);
		const math::SimdVec3 x0_loc = pose0.world_to_mesh_point(body_to_mesh, p0);
		const math::SimdVec3 x1_loc = pose1.world_to_mesh_point(body_to_mesh, p1);
		if (cfg.use_swept_ccd) {
			const trimesh_detail::SweptHit sh = trimesh_detail::swept_point_vs_strip_ccd(
				mesh, strip, p0, p1, pose0, pose1, mesh_to_body, body_to_mesh,
				max_scale, child_offset_len, dtheta_mag, thickness_loc, cfg, cand_scratch);
			if (!sh.hit) continue;
			if (sh.used_accd) ++stats.accd_triggers;
			const math::SimdVec3 q_w = pose1.mesh_to_world_point(mesh_to_body, sh.cp_local);
			const math::SimdVec3 n_w = pose1.mesh_to_world_dir(mesh_to_body, body_to_mesh, det_sign, sh.n_local);
			const float pen_w = thickness_w - math::SimdVec3::dot(p1 - q_w, n_w);
			if (pen_w <= 0.0f && sh.t >= 0.999f) continue;
			(void)contacts.try_push_back(ContactRec{i, 0u, false, sh.cp_local, sh.n_local, x0_loc, sh.ref_n_local, sh.x_stop_local, sh.t});
			stats.max_penetration = std::max(stats.max_penetration, std::max(0.0f, pen_w));
		} else {
			trimesh_detail::TriContact tc{};
			if (!trimesh_detail::query_strip_discrete(mesh, strip, x1_loc, thickness_loc, cfg.smooth_pseudonormals, tc)) continue;
			const math::SimdVec3 q_w = pose1.mesh_to_world_point(mesh_to_body, tc.cp);
			const math::SimdVec3 n_w = pose1.mesh_to_world_dir(mesh_to_body, body_to_mesh, det_sign, tc.normal);
			const float pen_w = thickness_w - math::SimdVec3::dot(p1 - q_w, n_w);
			if (pen_w <= 0.0f) continue;
			(void)contacts.try_push_back(ContactRec{i, 0u, false, tc.cp, tc.normal, x0_loc, tc.normal, x1_loc, 1.0f});
			stats.max_penetration = std::max(stats.max_penetration, pen_w);
		}
	}

	// Proto C locked: virtual edge-midpoint sampling is DEFAULT OFF (opt-in only).
	if (cfg.use_virtual_midpoints && cfg.use_swept_ccd) {
		for (const EdgeConstraint &e : soft.edges()) {
			if (e.torn || inv_m[e.v0] + inv_m[e.v1] <= 0.0f) continue;
			const math::SimdVec3 p0 = has_step_start
				? (math::SimdVec3(sx[e.v0], sy[e.v0], sz[e.v0]) + math::SimdVec3(sx[e.v1], sy[e.v1], sz[e.v1])) * 0.5f
				: (math::SimdVec3(px[e.v0], py[e.v0], pz[e.v0]) + math::SimdVec3(px[e.v1], py[e.v1], pz[e.v1])) * 0.5f;
			const math::SimdVec3 p1(0.5f * (px[e.v0] + px[e.v1]), 0.5f * (py[e.v0] + py[e.v1]), 0.5f * (pz[e.v0] + pz[e.v1]));
			const trimesh_detail::SweptHit sh = trimesh_detail::swept_point_vs_strip_ccd(
				mesh, strip, p0, p1, pose0, pose1, mesh_to_body, body_to_mesh,
				max_scale, child_offset_len, dtheta_mag, thickness_loc, cfg, cand_scratch);
			if (!sh.hit) continue;
			if (sh.used_accd) ++stats.accd_triggers;
			const math::SimdVec3 x0 = pose0.world_to_mesh_point(body_to_mesh, p0);
			(void)contacts.try_push_back(ContactRec{
				e.v0, e.v1, true, sh.cp_local, sh.n_local, x0, sh.ref_n_local, sh.x_stop_local, sh.t});
		}
	}

	stats.contact_pairs = static_cast<uint32_t>(contacts.size());
	if (contacts.empty()) return stats;

	const bool is_dyn = (bodies != nullptr) && (body_slot < bodies->size()) &&
	                    (static_cast<matter::MotionType>(bodies->motion_types()[body_slot]) == matter::MotionType::Dynamic) &&
	                    (bodies->inv_masses()[body_slot] > 0.0f);

	if (!is_dyn) {
		for (const ContactRec &c : contacts.span()) {
			const math::SimdVec3 n_w = pose1.mesh_to_world_dir(mesh_to_body, body_to_mesh, det_sign, c.n_local);
			if (!c.is_mid) {
				math::SimdVec3 xl = pose1.world_to_mesh_point(body_to_mesh, math::SimdVec3(px[c.v], py[c.v], pz[c.v]));
				if (cfg.use_swept_ccd) {
					if (c.t_hit < 0.999f) {
						const float d_stop = math::SimdVec3::dot(c.x_stop - c.q_local, c.n_local);
						xl = c.x_stop + c.n_local * std::max(0.0f, thickness_loc - d_stop);
					} else {
						const float pen_loc = thickness_loc - math::SimdVec3::dot(xl - c.q_local, c.n_local);
						if (pen_loc > 0.0f) xl += c.n_local * pen_loc;
					}
					trimesh_detail::resolve_concave_corner_local(
						mesh, strip, xl, c.x0_local, c.ref_n_local, thickness_loc, cfg.corner_clamp_passes, cand_scratch);
					const math::SimdVec3 pn = pose1.mesh_to_world_point(mesh_to_body, xl);
					px[c.v] = pn.x(); py[c.v] = pn.y(); pz[c.v] = pn.z();
					stats.modified_soft = true;
				} else {
					const math::SimdVec3 p_cur(px[c.v], py[c.v], pz[c.v]);
					const math::SimdVec3 q_w = pose1.mesh_to_world_point(mesh_to_body, c.q_local);
					const float pen_w = thickness_w - math::SimdVec3::dot(p_cur - q_w, n_w);
					if (pen_w > 0.0f) {
						const math::SimdVec3 pn = p_cur + n_w * (stiffness * pen_w);
						px[c.v] = pn.x(); py[c.v] = pn.y(); pz[c.v] = pn.z();
						stats.modified_soft = true;
					}
				}
				const math::SimdVec3 r_arm = (math::SimdDVec3::from_vec3f(math::SimdVec3(px[c.v], py[c.v], pz[c.v])) - pose1.pos).to_vec3f();
				const math::SimdVec3 v_pt = (body_vel + math::SimdDVec3::cross(body_omega, math::SimdDVec3::from_vec3f(r_arm))).to_vec3f();
				math::SimdVec3 vv(vx[c.v], vy[c.v], vz[c.v]);
				const math::SimdVec3 v_rel = vv - v_pt;
				const float vn = math::SimdVec3::dot(v_rel, n_w);
				if (vn < 0.0f) {
					const math::SimdVec3 vt = v_rel - n_w * vn;
					const float vt_len = vt.length();
					vv -= n_w * vn;
					if (friction > 0.0f && vt_len > 1.0e-6f) vv -= (vt / vt_len) * std::min(vt_len, friction * (-vn));
					vx[c.v] = vv.x(); vy[c.v] = vv.y(); vz[c.v] = vv.z();
					stats.modified_soft = true;
				}
			} else {
				const math::SimdVec3 pm(0.5f * (px[c.v] + px[c.v1]), 0.5f * (py[c.v] + py[c.v1]), 0.5f * (pz[c.v] + pz[c.v1]));
				const math::SimdVec3 q_w = pose1.mesh_to_world_point(mesh_to_body, c.q_local);
				const float pen_w = thickness_w - math::SimdVec3::dot(pm - q_w, n_w);
				if (pen_w <= 0.0f) continue;
				const float w0 = inv_m[c.v], w1 = inv_m[c.v1];
				const float scale = (pen_w * 2.0f) / (w0 + w1);
				px[c.v] += n_w.x() * (w0 * scale); py[c.v] += n_w.y() * (w0 * scale); pz[c.v] += n_w.z() * (w0 * scale);
				px[c.v1] += n_w.x() * (w1 * scale); py[c.v1] += n_w.y() * (w1 * scale); pz[c.v1] += n_w.z() * (w1 * scale);
				stats.modified_soft = true;
			}
		}
		if (stats.modified_soft) soft.mark_dirty_for_gpu();
		return stats;
	}

	// Dynamic two-way coupling: Proto C locked Scaled Symmetric Jacobi with FP64 accumulation + post-Jacobi s0 clamp.
	trimesh_detail::PoseLocal64 dyn_pose = pose1;
	math::SimdDVec3 dyn_vel = bodies->linear_velocities()[body_slot];
	math::SimdDVec3 dyn_omega = bodies->angular_velocities()[body_slot];
	const double wb_lin_raw = static_cast<double>(bodies->inv_masses()[body_slot]);
	const math::SimdVec3 inv_i = bodies->inv_inertia_diags()[body_slot];
	const math::DQuat q_inertia_off = math::DQuat::from_quat_f32(bodies->inertia_rots()[body_slot]);
	const uint8_t dof = bodies->dof_masks()[body_slot];
	const double n_eff = static_cast<double>(contacts.size());
	const uint32_t kIters = std::max(1u, cfg.jacobi_iterations);

	for (uint32_t it = 0u; it < kIters; ++it) {
		math::SimdDVec3 dp_b = math::SimdDVec3::zero();
		math::SimdDVec3 dth_b = math::SimdDVec3::zero();
		const math::DQuat q_eff = (dyn_pose.rot * q_inertia_off).normalized();
		for (const ContactRec &c : contacts.span()) {
			const math::SimdVec3 pw_cur = c.is_mid
				? math::SimdVec3(0.5f * (px[c.v] + px[c.v1]), 0.5f * (py[c.v] + py[c.v1]), 0.5f * (pz[c.v] + pz[c.v1]))
				: math::SimdVec3(px[c.v], py[c.v], pz[c.v]);
			const math::SimdVec3 q_w = dyn_pose.mesh_to_world_point(mesh_to_body, c.q_local);
			const math::SimdVec3 n_w = dyn_pose.mesh_to_world_dir(mesh_to_body, body_to_mesh, det_sign, c.n_local);
			const float pen = thickness_w - math::SimdVec3::dot(pw_cur - q_w, n_w);
			if (pen <= 0.0f) continue;
			const double wc = c.is_mid
				? 0.25 * static_cast<double>(inv_m[c.v] + inv_m[c.v1])
				: static_cast<double>(inv_m[c.v]);
			const math::SimdDVec3 n_d = math::SimdDVec3::from_vec3f(n_w);
			const math::SimdDVec3 r_d = math::SimdDVec3::from_vec3f(pw_cur) - dyn_pose.pos;
			const math::SimdDVec3 rxn = math::SimdDVec3::cross(r_d, n_d);
			const double wb_lin = wb_lin_raw * mask_lin_dof_d(n_d, dof).length_sq();
			const double wb_ang = math::SimdDVec3::dot(rxn, apply_world_inv_inertia_d(q_eff, inv_i, rxn, dof));
			const double k_pos = wc + n_eff * (wb_lin + wb_ang);
			if (k_pos <= 1.0e-12) continue;
			const double dl = (static_cast<double>(pen) * static_cast<double>(cfg.jacobi_pos_relax)) / k_pos;
			const math::SimdDVec3 dp_imp = n_d * dl;
			if (!c.is_mid) {
				const math::SimdVec3 dpv = (dp_imp * static_cast<double>(inv_m[c.v])).to_vec3f();
				px[c.v] += dpv.x(); py[c.v] += dpv.y(); pz[c.v] += dpv.z();
			} else {
				const math::SimdVec3 dp0 = (dp_imp * (0.5 * static_cast<double>(inv_m[c.v]))).to_vec3f();
				const math::SimdVec3 dp1 = (dp_imp * (0.5 * static_cast<double>(inv_m[c.v1]))).to_vec3f();
				px[c.v] += dp0.x(); py[c.v] += dp0.y(); pz[c.v] += dp0.z();
				px[c.v1] += dp1.x(); py[c.v1] += dp1.y(); pz[c.v1] += dp1.z();
			}
			dp_b -= mask_lin_dof_d(dp_imp, dof) * wb_lin_raw;
			dth_b -= apply_world_inv_inertia_d(q_eff, inv_i, math::SimdDVec3::cross(r_d, dp_imp), dof);
			stats.modified_soft = true;
			stats.modified_body = true;
		}
		dyn_pose.pos += dp_b;
		dyn_pose.rot = dyn_pose.rot.integrate_angular_velocity(dth_b, 1.0).normalized();
	}

	// Post-Jacobi per-contact + locked-s0 concave-corner clamp eliminates corner lag on light doors.
	if (cfg.use_swept_ccd) {
		for (const ContactRec &c : contacts.span()) {
			if (c.is_mid) continue;
			math::SimdVec3 xl = dyn_pose.world_to_mesh_point(body_to_mesh, math::SimdVec3(px[c.v], py[c.v], pz[c.v]));
			const math::SimdVec3 orig = xl;
			const float pen = thickness_loc - math::SimdVec3::dot(xl - c.q_local, c.n_local);
			if (pen > 0.0f) xl += c.n_local * pen;
			trimesh_detail::resolve_concave_corner_local(
				mesh, strip, xl, c.x0_local, c.ref_n_local, thickness_loc, cfg.corner_clamp_passes, cand_scratch);
			if ((xl - orig).length_sq() > 1.0e-12f) {
				const math::SimdVec3 pw = dyn_pose.mesh_to_world_point(mesh_to_body, xl);
				px[c.v] = pw.x(); py[c.v] = pw.y(); pz[c.v] = pw.z();
				stats.modified_soft = true;
			}
		}
	}

	// Velocity solve: FP64 Scaled Symmetric Jacobi impulse accumulation (exact linear momentum conservation).
	for (uint32_t it = 0u; it < kIters; ++it) {
		const math::SimdDVec3 vb_s = dyn_vel;
		const math::SimdDVec3 wb_s = dyn_omega;
		const math::DQuat q_eff = (dyn_pose.rot * q_inertia_off).normalized();
		math::SimdDVec3 jl = math::SimdDVec3::zero();
		math::SimdDVec3 ja = math::SimdDVec3::zero();
		for (const ContactRec &c : contacts.span()) {
			const math::SimdVec3 n_w = dyn_pose.mesh_to_world_dir(mesh_to_body, body_to_mesh, det_sign, c.n_local);
			const math::SimdDVec3 n_d = math::SimdDVec3::from_vec3f(n_w);
			const math::SimdVec3 pw_cur = c.is_mid
				? math::SimdVec3(0.5f * (px[c.v] + px[c.v1]), 0.5f * (py[c.v] + py[c.v1]), 0.5f * (pz[c.v] + pz[c.v1]))
				: math::SimdVec3(px[c.v], py[c.v], pz[c.v]);
			const math::SimdDVec3 r_d = math::SimdDVec3::from_vec3f(pw_cur) - dyn_pose.pos;
			const math::SimdDVec3 v_pt = vb_s + math::SimdDVec3::cross(wb_s, r_d);
			const math::SimdDVec3 vv = c.is_mid
				? math::SimdDVec3(0.5 * (vx[c.v] + vx[c.v1]), 0.5 * (vy[c.v] + vy[c.v1]), 0.5 * (vz[c.v] + vz[c.v1]))
				: math::SimdDVec3(vx[c.v], vy[c.v], vz[c.v]);
			const math::SimdDVec3 v_rel = vv - v_pt;
			const double vn = math::SimdDVec3::dot(v_rel, n_d);
			if (vn >= 0.0) continue;
			const double wc = c.is_mid
				? 0.25 * static_cast<double>(inv_m[c.v] + inv_m[c.v1])
				: static_cast<double>(inv_m[c.v]);
			const math::SimdDVec3 rxn = math::SimdDVec3::cross(r_d, n_d);
			const double wb_lin_n = wb_lin_raw * mask_lin_dof_d(n_d, dof).length_sq();
			const double wb_ang_n = math::SimdDVec3::dot(rxn, apply_world_inv_inertia_d(q_eff, inv_i, rxn, dof));
			const double k_n = wc + n_eff * (wb_lin_n + wb_ang_n);
			if (k_n <= 1.0e-12) continue;
			const double j_n = -vn / k_n;
			math::SimdDVec3 imp = n_d * j_n;

			const math::SimdDVec3 v_t = v_rel - n_d * vn;
			const double vt_len = v_t.length();
			if (friction > 0.0f && vt_len > 1.0e-7) {
				const math::SimdDVec3 t_hat = v_t / vt_len;
				const math::SimdDVec3 rxt = math::SimdDVec3::cross(r_d, t_hat);
				const double wb_lin_t = wb_lin_raw * mask_lin_dof_d(t_hat, dof).length_sq();
				const double wb_ang_t = math::SimdDVec3::dot(rxt, apply_world_inv_inertia_d(q_eff, inv_i, rxt, dof));
				const double k_t = wc + n_eff * (wb_lin_t + wb_ang_t);
				if (k_t > 1.0e-12) imp -= t_hat * std::min(vt_len / k_t, static_cast<double>(friction) * j_n);
			}

			if (!c.is_mid) {
				const double wi = static_cast<double>(inv_m[c.v]);
				vx[c.v] += static_cast<float>(imp.x() * wi);
				vy[c.v] += static_cast<float>(imp.y() * wi);
				vz[c.v] += static_cast<float>(imp.z() * wi);
			} else {
				const double w0 = 0.5 * static_cast<double>(inv_m[c.v]);
				const double w1 = 0.5 * static_cast<double>(inv_m[c.v1]);
				vx[c.v] += static_cast<float>(imp.x() * w0); vy[c.v] += static_cast<float>(imp.y() * w0); vz[c.v] += static_cast<float>(imp.z() * w0);
				vx[c.v1] += static_cast<float>(imp.x() * w1); vy[c.v1] += static_cast<float>(imp.y() * w1); vz[c.v1] += static_cast<float>(imp.z() * w1);
			}
			jl -= imp;
			ja -= math::SimdDVec3::cross(r_d, imp);
			stats.modified_soft = true;
			stats.modified_body = true;
		}
		dyn_vel += mask_lin_dof_d(jl, dof) * wb_lin_raw;
		dyn_omega += apply_world_inv_inertia_d(q_eff, inv_i, ja, dof);
	}

	if (stats.modified_body) {
		bodies->positions()[body_slot] = soft.origin().translated(dyn_pose.pos);
		bodies->rotations()[body_slot] = dyn_pose.rot;
		bodies->linear_velocities()[body_slot] = dyn_vel;
		bodies->angular_velocities()[body_slot] = dyn_omega;
		(void)bodies->activate(body_handle);
	}
	if (stats.modified_soft) soft.mark_dirty_for_gpu();
	return stats;
}

SoftTriangleMeshStats resolve_soft_vs_triangle_mesh_shape(
	SoftBodySim &soft,
	matter::BodyStore &bodies,
	const geom::ShapeStore &shapes,
	uint32_t body_slot,
	ShapeHandle shape,
	const MeshChildAffine &child_to_body,
	const SoftTriangleMeshConfig &cfg,
	float dt,
	const RigidPose64 *prev_pose_override,
	uint32_t depth) noexcept {
	SoftTriangleMeshStats stats{};
	if (depth >= 16u || body_slot >= bodies.size()) return stats;
	const geom::ShapeRecord *rec = shapes.find(shape);
	if (rec == nullptr) return stats;

	switch (rec->kind) {
	case geom::ShapeKind::TriangleMesh: {
		const geom::TriangleMesh *mesh = shapes.mesh(rec->payload_index);
		if (mesh == nullptr || !mesh->valid()) return stats;
		const BodyHandle bh = bodies.handle_at_slot(body_slot);
		const RigidPose64 pose1{bodies.positions()[body_slot], bodies.rotations()[body_slot]};
		const auto mt = static_cast<matter::MotionType>(bodies.motion_types()[body_slot]);
		const math::SimdDVec3 vel = (mt == matter::MotionType::Static)
			? math::SimdDVec3::zero() : bodies.linear_velocities()[body_slot];
		const math::SimdDVec3 omega = (mt == matter::MotionType::Static)
			? math::SimdDVec3::zero() : bodies.angular_velocities()[body_slot];
		RigidPose64 pose0 = pose1;
		if (prev_pose_override != nullptr) {
			pose0 = *prev_pose_override;
		} else if (mt != matter::MotionType::Static && std::isfinite(dt) && dt > 0.0f) {
			const double dt_d = static_cast<double>(dt);
			const uint8_t dof = (mt == matter::MotionType::Dynamic) ? bodies.dof_masks()[body_slot] : 0x3Fu;
			const math::SimdDVec3 v_eff = mask_lin_dof_d(vel, dof);
			const math::SimdDVec3 w_eff(
				(dof & matter::kDofRx) ? omega.x() : 0.0,
				(dof & matter::kDofRy) ? omega.y() : 0.0,
				(dof & matter::kDofRz) ? omega.z() : 0.0);
			pose0.pos = pose1.pos.translated(-v_eff * dt_d);
			pose0.rot = pose1.rot.integrate_angular_velocity(-w_eff, dt_d).normalized();
		}
		return resolve_soft_vs_triangle_mesh(
			soft, *mesh, pose0, pose1, vel, omega, child_to_body, &bodies, bh, body_slot, cfg, dt);
	}
	case geom::ShapeKind::Scaled:
		return resolve_soft_vs_triangle_mesh_shape(
			soft, bodies, shapes, body_slot, rec->decorator.child,
			child_to_body.compose(MeshChildAffine::from_trs(
				math::SimdVec3::zero(), math::SimdQuat::identity(), rec->decorator.scale)),
			cfg, dt, prev_pose_override, depth + 1u);
	case geom::ShapeKind::Transformed:
		return resolve_soft_vs_triangle_mesh_shape(
			soft, bodies, shapes, body_slot, rec->decorator.child,
			child_to_body.compose(MeshChildAffine::from_trs(
				rec->decorator.translation, rec->decorator.rotation, math::SimdVec3::splat(1.0f))),
			cfg, dt, prev_pose_override, depth + 1u);
	case geom::ShapeKind::OffsetCom:
		return resolve_soft_vs_triangle_mesh_shape(
			soft, bodies, shapes, body_slot, rec->decorator.child,
			child_to_body.compose(MeshChildAffine::from_trs(
				-rec->decorator.com_offset, math::SimdQuat::identity(), math::SimdVec3::splat(1.0f))),
			cfg, dt, prev_pose_override, depth + 1u);
	case geom::ShapeKind::Compound: {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr) return stats;
		for (uint32_t i = 0u; i < comp->child_count(); ++i) {
			if (!comp->is_child_enabled(i)) continue;
			const geom::CompoundChild &ch = comp->children()[i];
			const SoftTriangleMeshStats cs = resolve_soft_vs_triangle_mesh_shape(
				soft, bodies, shapes, body_slot, ch.shape,
				child_to_body.compose(MeshChildAffine::from_trs(ch.pos, ch.rot, ch.scale)),
				cfg, dt, prev_pose_override, depth + 1u);
			stats.contact_pairs += cs.contact_pairs;
			stats.bvh_queries += cs.bvh_queries;
			stats.strip_tris += cs.strip_tris;
			stats.accd_triggers += cs.accd_triggers;
			stats.max_penetration = std::max(stats.max_penetration, cs.max_penetration);
			stats.used_spatial_bins = stats.used_spatial_bins || cs.used_spatial_bins;
			stats.modified_soft = stats.modified_soft || cs.modified_soft;
			stats.modified_body = stats.modified_body || cs.modified_body;
		}
		return stats;
	}
	default:
		return stats;
	}
}

} // namespace boil::soft

// Boil Physics Engine — Layer 6 Multi-Pass Parallel Wave TOI Resolver
// SPDX-License-Identifier: MIT

#include "L6_world/ccd_wave_resolver.hpp"

#include "L5_domains/rigid/relativistic_contact.hpp"

#include <algorithm>
#include <cmath>

namespace boil::world {
namespace {

inline constexpr uint32_t kMaxCcdWaves = 8u;
inline constexpr uint8_t kMaxBouncesPerBody = 6u;
inline constexpr uint32_t kMaxShapeDepth = 16u;
inline constexpr uint32_t kWaveParallelThreshold = 16u;
inline constexpr uint32_t kResweepParallelThreshold = 16u;
inline constexpr double kDoneTimeEps = 1.0e-12;

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 apply_world_inv_inertia_f64(
	const math::DQuat &rot, const math::SimdVec3 &inv_i, math::SimdDVec3 w, uint8_t dof) noexcept {
	const math::SimdDVec3 loc = rot.inv_rotate(ccd_mask_angular_dof(w, dof));
	return ccd_mask_angular_dof(rot.rotate(math::SimdDVec3(
		loc.x() * static_cast<double>(inv_i.x()), loc.y() * static_cast<double>(inv_i.y()), loc.z() * static_cast<double>(inv_i.z()))), dof);
}
[[nodiscard]] bool can_rel_dyn(uint8_t dof, const math::SimdDVec3 &n) noexcept {
	const uint8_t lin = dof & matter::kDofTranslationMask;
	if (lin == matter::kDofTranslationMask) return true;
	if (lin == 0u) return false;
	const double free_sq = ccd_mask_linear_dof(n, lin).length_sq();
	return free_sq > 1.0e-12 && std::max(0.0, n.length_sq() - free_sq) <= 1.0e-10;
}
void compute_ccd_linear_response(
	const WorldCore &core, uint32_t slot_a, bool upd_a, uint32_t slot_b, bool upd_b,
	const math::SimdDVec3 &n_ab, double e, const math::SimdDVec3 &va, const math::SimdDVec3 &vb,
	math::SimdDVec3 &out_va, math::SimdDVec3 &out_vb) noexcept {
	const auto dofs = core.bodies.dof_masks(); const auto inv_masses = core.bodies.inv_masses();
	const uint8_t dof_a = dofs[slot_a], dof_b = upd_b ? dofs[slot_b] : uint8_t{0u};
	out_va = core.bodies.linear_velocities()[slot_a];
	out_vb = upd_b ? core.bodies.linear_velocities()[slot_b] : math::SimdDVec3::zero();
	if (core.enable_relativity) {
		const bool a_has = upd_a && inv_masses[slot_a] > 0.0f, b_has = upd_b && inv_masses[slot_b] > 0.0f;
		bool da = a_has && can_rel_dyn(dof_a, n_ab), db = b_has && can_rel_dyn(dof_b, n_ab);
		if (a_has && !b_has && !da && ccd_mask_linear_dof(n_ab, dof_a).length_sq() > 1.0e-12) da = true;
		else if (!a_has && b_has && !db && ccd_mask_linear_dof(n_ab, dof_b).length_sq() > 1.0e-12) db = true;
		const rigid::RelativisticCollisionResult rel = rigid::resolve_relativistic_pair_collision(
			va, da ? (1.0 / static_cast<double>(inv_masses[slot_a])) : 0.0, da,
			vb, db ? (1.0 / static_cast<double>(inv_masses[slot_b])) : 0.0, db, n_ab, e, core.speed_of_light);
		if (rel.resolved) { if (da) out_va = ccd_mask_linear_dof(rel.new_vel_a, dof_a); if (db) out_vb = ccd_mask_linear_dof(rel.new_vel_b, dof_b); }
		return;
	}
	const double vn = math::SimdDVec3::dot(va - vb, n_ab); if (vn <= 0.0) return;
	const double inv_a = upd_a ? (static_cast<double>(inv_masses[slot_a]) * ccd_mask_linear_dof(n_ab, dof_a).length_sq()) : 0.0;
	const double inv_b = upd_b ? (static_cast<double>(inv_masses[slot_b]) * ccd_mask_linear_dof(n_ab, dof_b).length_sq()) : 0.0;
	const double inv_sum = inv_a + inv_b;
	if (inv_sum > 1.0e-12) {
		const double j = (1.0 + e) * vn / inv_sum;
		if (upd_a) out_va = va - ccd_mask_linear_dof(n_ab * (j * static_cast<double>(inv_masses[slot_a])), dof_a);
		if (upd_b) out_vb = vb + ccd_mask_linear_dof(n_ab * (j * static_cast<double>(inv_masses[slot_b])), dof_b);
	}
}
[[nodiscard]] bool extract_thin_static_box(
	const WorldCore &core, uint32_t slot_b, bool b_valid, math::SimdVec3 &out_he, int &out_ax) noexcept {
	if (!b_valid || core.bodies.motion_types()[slot_b] != static_cast<uint8_t>(matter::MotionType::Static)) return false;
	const geom::ShapeRecord *rec_b = core.shapes.find(core.bodies.shapes()[slot_b]);
	if (rec_b == nullptr || rec_b->kind != geom::ShapeKind::Box) return false;
	const math::SimdVec3 he = rec_b->primitive.data.box.half_extents;
	const float h_arr[3] = {he.x(), he.y(), he.z()};
	int ax = (h_arr[1] < h_arr[0]) ? 1 : 0; if (h_arr[2] < h_arr[ax]) ax = 2;
	const int a1 = (ax + 1) % 3, a2 = (ax + 2) % 3;
	if (h_arr[ax] >= 0.5f || std::max(h_arr[a1], h_arr[a2]) <= 2.0f * h_arr[ax]) return false;
	out_he = he; out_ax = ax;
	return true;
}
/// Harmon et al. (2008) multi-normal half-space cone projection (up to 4 active normals per body).
void push_block_normal(WorldCore::CcdBlockNormals &bn, const math::SimdDVec3 &n_free) noexcept {
	const float nx = static_cast<float>(n_free.x()), ny = static_cast<float>(n_free.y()), nz = static_cast<float>(n_free.z());
	for (uint8_t k = 0u; k < bn.count; ++k) {
		if (bn.n[k][0] * nx + bn.n[k][1] * ny + bn.n[k][2] * nz > 0.999f) return;
	}
	const uint8_t dst = (bn.count < 4u) ? bn.count++ : static_cast<uint8_t>(bn.write_idx++ & 3u);
	bn.n[dst][0] = nx; bn.n[dst][1] = ny; bn.n[dst][2] = nz;
}
[[nodiscard]] math::SimdDVec3 project_velocity_to_cone(math::SimdDVec3 v, const WorldCore::CcdBlockNormals &bn, uint8_t dof) noexcept {
	for (uint32_t it = 0u; it < 4u; ++it) {
		for (uint8_t k = 0u; k < bn.count; ++k) {
			const math::SimdDVec3 nk(bn.n[k][0], bn.n[k][1], bn.n[k][2]);
			const double vn = math::SimdDVec3::dot(v, nk);
			if (vn < 0.0) v -= nk * vn;
		}
	}
	return ccd_mask_linear_dof(v, dof);
}
[[nodiscard]] bool build_ccd_impact_event(
	const WorldCore &core, uint32_t slot_a, uint32_t slot_b, const spatial::CcdHit &hit,
	const math::SimdDVec3 &va, const math::SimdDVec3 &vb, MaterialId mat_b, float restitution,
	matter::ImpactEvent &out_ev) noexcept {
	const std::size_t body_count = core.bodies.size(); if (slot_a >= body_count) return false;
	const geom::ShapeRecord *rec_a = core.shapes.find(core.bodies.shapes()[slot_a]); if (rec_a == nullptr) return false;
	const auto mtypes = core.bodies.motion_types(); const auto dofs = core.bodies.dof_masks();
	const auto inv_masses = core.bodies.inv_masses(); const auto inv_inertias = core.bodies.inv_inertia_diags();
	const auto positions = core.bodies.positions(); const auto rotations = core.bodies.rotations();
	const auto ang_vels = core.bodies.angular_velocities();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const bool b_valid = (slot_b < body_count), a_dyn = (mtypes[slot_a] == kDynamic), b_dyn = (b_valid && mtypes[slot_b] == kDynamic);
	const uint8_t dof_a = dofs[slot_a], dof_b = b_valid ? dofs[slot_b] : uint8_t{0u};
	const math::SimdDVec3 n = math::SimdDVec3::from_vec3f(hit.normal).normalized_or(math::SimdDVec3::unit_y());
	const math::SimdDVec3 ra = a_dyn ? (hit.contact_point - positions[slot_a]) : math::SimdDVec3::zero();
	const math::SimdDVec3 rb = b_dyn ? (hit.contact_point - positions[slot_b]) : math::SimdDVec3::zero();
	const math::SimdDVec3 va_pt = va + (a_dyn ? math::SimdDVec3::cross(ang_vels[slot_a], ra) : math::SimdDVec3::zero());
	const math::SimdDVec3 vb_pt = vb + (b_dyn ? math::SimdDVec3::cross(ang_vels[slot_b], rb) : math::SimdDVec3::zero());
	const double v_n = std::max(0.0, math::SimdDVec3::dot(va_pt - vb_pt, n)); if (v_n <= 0.0) return false;
	const math::SimdDVec3 rna = a_dyn ? ccd_mask_angular_dof(math::SimdDVec3::cross(ra, n), dof_a) : math::SimdDVec3::zero();
	const math::SimdDVec3 rnb = b_dyn ? ccd_mask_angular_dof(math::SimdDVec3::cross(rb, n), dof_b) : math::SimdDVec3::zero();
	const double inv_a = a_dyn ? (static_cast<double>(inv_masses[slot_a]) * ccd_mask_linear_dof(n, dof_a).length_sq() +
		math::SimdDVec3::dot(rna, apply_world_inv_inertia_f64(rotations[slot_a], inv_inertias[slot_a], rna, dof_a))) : 0.0;
	const double inv_b = b_dyn ? (static_cast<double>(inv_masses[slot_b]) * ccd_mask_linear_dof(n, dof_b).length_sq() +
		math::SimdDVec3::dot(rnb, apply_world_inv_inertia_f64(rotations[slot_b], inv_inertias[slot_b], rnb, dof_b))) : 0.0;
	const double inv_sum = inv_a + inv_b, m_eff = (inv_sum > 1.0e-12) ? (1.0 / inv_sum) : 0.0;
	const float ke = static_cast<float>(0.5 * m_eff * v_n * v_n); if (ke <= 0.0f) return false;
	out_ev = matter::ImpactEvent{hit.contact_point, -hit.normal, static_cast<float>(m_eff * (1.0 + static_cast<double>(restitution)) * v_n), ke, std::max(0.1f, rec_a->inner_radius), slot_a, slot_b, mat_b};
	return true;
}
[[nodiscard]] bool is_frame_attached_kin(const WorldCore &core, uint32_t s) noexcept {
	if (core.bodies.motion_types()[s] != static_cast<uint8_t>(matter::MotionType::Kinematic) || core.frame_attachments.empty()) return false;
	const BodyHandle h = core.bodies.handle_at_slot(s);
	for (const FrameBodyAttach &att : core.frame_attachments.span()) if (att.body == h && core.frames.is_alive(att.frame)) return true;
	return false;
}
[[nodiscard]] spatial::CcdHit sweep_shape_synced_rec(
	const WorldCore &core, const geom::ShapeRecord *rec_a, const matter::SpacePos &start_a, const math::DQuat &rot_a,
	const math::SimdDVec3 &disp_ab, uint32_t slot_b, double max_sub_t, uint32_t depth) noexcept {
	if (rec_a == nullptr || rec_a->kind == geom::ShapeKind::Empty || depth >= kMaxShapeDepth) return {};
	if (is_single_convex_primitive_ccd(rec_a->kind)) {
		return spatial::SweptCcd::sweep_convex_against_body(rec_a->primitive, start_a, rot_a, disp_ab, slot_b, core.bodies, core.shapes, max_sub_t);
	}
	if (rec_a->kind == geom::ShapeKind::Transformed) {
		return sweep_shape_synced_rec(core, core.shapes.find(rec_a->decorator.child),
			start_a.translated(rot_a.rotate(math::SimdDVec3::from_vec3f(rec_a->decorator.translation))),
			(rot_a * math::DQuat::from_quat_f32(rec_a->decorator.rotation)).normalized(), disp_ab, slot_b, max_sub_t, depth + 1u);
	}
	if (rec_a->kind == geom::ShapeKind::OffsetCom) {
		return sweep_shape_synced_rec(core, core.shapes.find(rec_a->decorator.child),
			start_a.translated(rot_a.rotate(-math::SimdDVec3::from_vec3f(rec_a->decorator.com_offset))), rot_a, disp_ab, slot_b, max_sub_t, depth + 1u);
	}
	if (rec_a->kind == geom::ShapeKind::Compound) {
		const geom::CompoundLayout *comp = core.shapes.compound(rec_a->payload_index);
		if (comp == nullptr || comp->empty()) return {};
		spatial::CcdHit best{}; double best_t = max_sub_t;
		for (uint32_t i = 0u; i < comp->child_count(); ++i) {
			if (!comp->is_child_enabled(i)) continue;
			const geom::CompoundChild &ch = comp->child(i);
			if (ch.scale.x() != 1.0f || ch.scale.y() != 1.0f || ch.scale.z() != 1.0f) return {};
			spatial::CcdHit cand = sweep_shape_synced_rec(core, core.shapes.find(ch.shape),
				start_a.translated(rot_a.rotate(math::SimdDVec3::from_vec3f(ch.pos))),
				(rot_a * math::DQuat::from_quat_f32(ch.rot)).normalized(), disp_ab, slot_b, best_t, depth + 1u);
			if (cand.hit && static_cast<double>(cand.toi) <= best_t && (!best.hit || cand.toi < best.toi)) {
				cand.sub_a = comp->encode_child_sub_shape(i, cand.sub_a); best = cand; best_t = static_cast<double>(cand.toi);
			}
		}
		return best;
	}
	return {};
}
[[nodiscard]] spatial::CcdHit sweep_pair_synced(
	const WorldCore &core, uint32_t slot_a, uint32_t slot_b, double dt_sub, double t_cur_a, double t_cur_b, bool b_stopped,
	const spatial::SpaceBounds &bounds_a, const spatial::SpaceBounds &bounds_b, double max_t_global,
	double &out_toi_global, double &out_t_start) noexcept {
	const double t_start = std::max(t_cur_a, t_cur_b); out_t_start = t_start;
	if (t_start >= max_t_global - kDoneTimeEps || t_start >= 1.0 - kDoneTimeEps) { out_toi_global = 1.0; return {}; }
	const double rem_frac = 1.0 - t_start, rem_dt = rem_frac * dt_sub;
	const double max_sub_t = std::clamp((max_t_global - t_start) / rem_frac, 0.0, 1.0);
	if (!b_stopped && std::abs(t_cur_a - t_cur_b) <= 1.0e-15) {
		double sub_toi = 1.0;
		const spatial::CcdHit hit = ccd_sweep_pair_high_prec(core, slot_a, slot_b, rem_dt, bounds_a, bounds_b, max_sub_t, sub_toi);
		out_toi_global = hit.hit ? std::clamp(t_start + sub_toi * rem_frac, t_start, 1.0) : 1.0;
		return hit;
	}
	const auto lin_vels = core.bodies.linear_velocities();
	const math::SimdDVec3 va = lin_vels[slot_a], vb = b_stopped ? math::SimdDVec3::zero() : lin_vels[slot_b];
	const math::SimdDVec3 shift_a = va * ((t_start - t_cur_a) * dt_sub), shift_b = vb * ((t_start - t_cur_b) * dt_sub);
	const math::SimdDVec3 rel_shift = shift_a - shift_b, disp_ab = (va - vb) * rem_dt;
	const geom::ShapeRecord *rec_a = core.shapes.find(core.bodies.shapes()[slot_a]);
	const geom::ShapeRecord *rec_b = core.shapes.find(core.bodies.shapes()[slot_b]);
	if (rec_a == nullptr || rec_b == nullptr) { out_toi_global = 1.0; return {}; }
	const bool a_can = is_single_convex_primitive_ccd(rec_a->kind) || rec_a->kind == geom::ShapeKind::Compound ||
	                   rec_a->kind == geom::ShapeKind::Transformed || rec_a->kind == geom::ShapeKind::OffsetCom;
	spatial::CcdHit sub{}; const bool swapped = !a_can;
	if (!swapped) sub = sweep_shape_synced_rec(core, rec_a, core.bodies.positions()[slot_a].translated(rel_shift), core.bodies.rotations()[slot_a], disp_ab, slot_b, max_sub_t, 0u);
	else sub = sweep_shape_synced_rec(core, rec_b, core.bodies.positions()[slot_b].translated(-rel_shift), core.bodies.rotations()[slot_b], -disp_ab, slot_a, max_sub_t, 0u);
	if (!sub.hit && !sub.initial_overlap) { out_toi_global = 1.0; return {}; }
	const double sub_toi = static_cast<double>(sub.toi);
	out_toi_global = std::clamp(t_start + sub_toi * rem_frac, t_start, 1.0);
	const math::SimdDVec3 cp_shift = swapped ? (shift_a + va * (sub_toi * rem_dt)) : (shift_b + vb * (sub_toi * rem_dt));
	return spatial::CcdHit{sub.hit, sub.initial_overlap, static_cast<float>(sub_toi), slot_a, slot_b,
		swapped ? sub.sub_b : sub.sub_a, swapped ? sub.sub_a : sub.sub_b, sub.contact_point.translated(cp_shift), swapped ? -sub.normal : sub.normal};
}
[[nodiscard]] WorldCore::CcdMovedEntry make_moved_entry(
	const WorldCore &core, uint32_t mb, double dt_sub, double t_cur_mb, uint32_t ver_mb,
	bool stopped_mb, const FastGridView *fg, spatial::SpaceBounds &out_b_live) noexcept {
	out_b_live = compute_body_space_bounds(core, mb);
	const geom::ShapeRecord *rec = core.shapes.find(core.bodies.shapes()[mb]);
	const math::SimdDVec3 v_eff = stopped_mb ? math::SimdDVec3::zero() : core.bodies.linear_velocities()[mb];
	const double rem_dt = stopped_mb ? 0.0 : ((1.0 - t_cur_mb) * dt_sub);
	spatial::SpaceBounds sw = spatial::SpaceBounds::empty();
	if (out_b_live.is_valid() && rec != nullptr) {
		const math::SimdDVec3 av = stopped_mb ? math::SimdDVec3::zero() : core.bodies.angular_velocities()[mb];
		if (rec->kind == geom::ShapeKind::Sphere || av.length_sq() == 0.0 || rem_dt <= 0.0) {
			const math::SimdDVec3 d = v_eff * rem_dt;
			sw = spatial::SpaceBounds{out_b_live.center.translated(d * 0.5), out_b_live.half_extents + d.abs() * 0.5};
		} else {
			sw = spatial::SweptCcd::compute_swept_bounds(core.bodies.positions()[mb], core.bodies.rotations()[mb], v_eff, av, rem_dt, rec->local_bounds);
		}
	}
	WorldCore::CcdMovedEntry me{}; me.slot = mb; me.ver = ver_mb; me.t_cur = static_cast<float>(t_cur_mb);
	me.vx_eff = static_cast<float>(v_eff.x()); me.vy_eff = static_cast<float>(v_eff.y()); me.vz_eff = static_cast<float>(v_eff.z());
	me.swept = sw;
	if (fg != nullptr && !ccd_is_rec_unbounded(core, mb, rec) && sw.is_valid()) {
		const math::SimdDVec3 rc = sw.center - fg->origin;
		const double mc = std::max({std::abs(rc.x()), std::abs(rc.y()), std::abs(rc.z())}), mh = std::max({sw.half_extents.x(), sw.half_extents.y(), sw.half_extents.z()});
		if (mc <= kCcdLocalRange && mh <= kCcdLocalRange) {
			const math::SimdDVec3 ext = sw.half_extents + math::SimdDVec3::splat(std::max(1.0e-3, (mc + mh) * 1.0e-5));
			me.lb = geom::LocalBounds{(rc - ext).to_vec3f(), (rc + ext).to_vec3f()};
			if (me.lb.is_valid() && rec != nullptr && rec->local_bounds.is_valid()) {
				const math::SimdDVec3 sc = out_b_live.center - fg->origin, dv = v_eff * dt_sub;
				me.cx = static_cast<float>(sc.x()); me.cy = static_cast<float>(sc.y()); me.cz = static_cast<float>(sc.z());
				me.dx = static_cast<float>(dv.x()); me.dy = static_cast<float>(dv.y()); me.dz = static_cast<float>(dv.z());
				me.r = static_cast<float>(ccd_body_bound_radius(*rec));
				me.mc = static_cast<float>(std::max({std::abs(sc.x()), std::abs(sc.y()), std::abs(sc.z()), std::abs(dv.x()), std::abs(dv.y()), std::abs(dv.z())}));
				me.has_hot = true;
			}
		}
	}
	return me;
}
void link_moved_entry(WorldCore &core, const WorldCore::CcdMovedEntry &me, const FastGridView *fg, std::span<uint8_t> handled) noexcept {
	const uint32_t ei = static_cast<uint32_t>(core.scratch_ccd_moved.size());
	if (core.scratch_ccd_moved.try_push_back(me) != ErrorCode::Ok || fg == nullptr || core.scratch_ccd_moved_head.empty()) return;
	const geom::LocalBounds &lb = me.lb;
	if (lb.is_valid() && lb.min.x() >= fg->gmin_x && lb.max.x() <= fg->gmax_x && lb.min.y() >= fg->gmin_y && lb.max.y() <= fg->gmax_y && lb.min.z() >= fg->gmin_z && lb.max.z() <= fg->gmax_z) {
		const int x0 = ccd_grid_cidx(lb.min.x(), fg->gmin_x, fg->inv_cell, fg->gx), x1 = ccd_grid_cidx(lb.max.x(), fg->gmin_x, fg->inv_cell, fg->gx);
		const int y0 = ccd_grid_cidx(lb.min.y(), fg->gmin_y, fg->inv_cell, fg->gy), y1 = ccd_grid_cidx(lb.max.y(), fg->gmin_y, fg->inv_cell, fg->gy);
		const int z0 = ccd_grid_cidx(lb.min.z(), fg->gmin_z, fg->inv_cell, fg->gz), z1 = ccd_grid_cidx(lb.max.z(), fg->gmin_z, fg->inv_cell, fg->gz);
		if ((x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) <= 64) {
			auto head = core.scratch_ccd_moved_head.span(); bool ok = true;
			for (int z = z0; ok && z <= z1; ++z) for (int y = y0; ok && y <= y1; ++y) {
				const uint32_t row = static_cast<uint32_t>(z) * fg->gxy + static_cast<uint32_t>(y * fg->gx);
				for (int x = x0; x <= x1; ++x) {
					const uint32_t ci = row + static_cast<uint32_t>(x), ni = static_cast<uint32_t>(core.scratch_ccd_moved_nodes.size());
					if (core.scratch_ccd_moved_nodes.try_push_back(WorldCore::CcdMovedNode{ei, head[ci]}) != ErrorCode::Ok) { ok = false; break; }
					head[ci] = ni;
				}
			}
			if (ok) { if (me.slot < handled.size()) handled[me.slot] = 3u; return; }
		}
	}
	if (core.scratch_ccd_moved_overflow.try_push_back(ei) == ErrorCode::Ok && me.slot < handled.size()) handled[me.slot] = 3u;
}
void ensure_slot_state(WorldCore &core, uint32_t s, uint32_t cur_gen) noexcept {
	if (core.scratch_ccd_state_gen[s] == cur_gen) return;
	core.scratch_ccd_state_gen[s] = cur_gen; core.scratch_ccd_t_cur[s] = 0.0; core.scratch_ccd_vel_ver[s] = 0u;
	core.scratch_ccd_bounce_cnt[s] = 0u; core.scratch_ccd_stuck_cnt[s] = 0u; core.scratch_ccd_stopped[s] = 0u;
	core.scratch_ccd_zero_dyn_slot[s] = kInvalidIndex; core.scratch_ccd_zero_dyn_ver[s] = 0u;
	core.scratch_ccd_block_normals[s] = WorldCore::CcdBlockNormals{};
	core.scratch_ccd_rot_scale[s] = 1.0f;
}

} // namespace

bool ccd_is_thin_static_box(const WorldCore &core, uint32_t slot_b, bool b_valid) noexcept {
	math::SimdVec3 he{}; int ax = 0;
	return extract_thin_static_box(core, slot_b, b_valid, he, ax);
}

math::SimdDVec3 ccd_guard_thin_wall_normal(
	const WorldCore &core, uint32_t slot_a, uint32_t slot_b, bool b_valid,
	bool initial_overlap, double toi_rel, const math::SimdDVec3 &raw_n_ab) noexcept {
	if (!b_valid || (!initial_overlap && toi_rel > 1.0e-5)) return raw_n_ab;
	math::SimdVec3 he{}; int ax = 0;
	if (!extract_thin_static_box(core, slot_b, b_valid, he, ax)) return raw_n_ab;
	const float h_arr[3] = {he.x(), he.y(), he.z()};
	const int a1 = (ax + 1) % 3, a2 = (ax + 2) % 3;
	const math::DQuat rot_b = core.bodies.rotations()[slot_b];
	auto axis_vec = [](int i) noexcept -> math::SimdDVec3 {
		return (i == 0) ? math::SimdDVec3::unit_x() : (i == 1) ? math::SimdDVec3::unit_y() : math::SimdDVec3::unit_z();
	};
	const math::SimdDVec3 u_thin = rot_b.rotate(axis_vec(ax)).normalized_or(math::SimdDVec3::unit_y());
	const math::SimdDVec3 rel = core.bodies.positions()[slot_a] - core.bodies.positions()[slot_b];
	const double d_com = math::SimdDVec3::dot(rel, u_thin);
	if (std::abs(d_com) <= 1.0e-4) return raw_n_ab;
	if (std::abs(math::SimdDVec3::dot(rel, rot_b.rotate(axis_vec(a1)))) > static_cast<double>(h_arr[a1]) ||
	    std::abs(math::SimdDVec3::dot(rel, rot_b.rotate(axis_vec(a2)))) > static_cast<double>(h_arr[a2])) return raw_n_ab;
	const double n_dot = math::SimdDVec3::dot(raw_n_ab, u_thin);
	if (std::abs(n_dot) <= 0.5) return raw_n_ab;
	return ((d_com > 0.0 && n_dot > 0.0) || (d_com < 0.0 && n_dot < 0.0)) ? -raw_n_ab : raw_n_ab;
}

bool ccd_promote_thin_wall_overlap(
	const WorldCore &core, uint32_t slot_a, uint32_t slot_b,
	const math::SimdDVec3 &disp_ab, spatial::CcdHit &io_hit, double &io_toi_f64) noexcept {
	if (!io_hit.initial_overlap || io_hit.hit || slot_b >= core.bodies.size()) return false;
	const math::SimdDVec3 raw_n = math::SimdDVec3::from_vec3f(io_hit.normal).normalized_or(math::SimdDVec3::zero());
	if (raw_n.length_sq() <= 0.5) return false;
	const math::SimdDVec3 guarded_n = ccd_guard_thin_wall_normal(core, slot_a, slot_b, true, true, 0.0, raw_n);
	if (math::SimdDVec3::dot(guarded_n, raw_n) >= 0.0) return false;
	const double sep_eps = 1.0e-4 * disp_ab.length();
	if (math::SimdDVec3::dot(disp_ab, guarded_n) <= sep_eps) return false;
	io_hit.hit = true;
	io_hit.toi = 0.0f;
	io_hit.normal = guarded_n.to_vec3f();
	io_toi_f64 = 0.0;
	return true;
}

void resolve_ccd_waves(CcdWaveContext &ctx) noexcept {
	WorldCore &core = ctx.core;
	const double dt_sub = ctx.dt_sub;
	const std::size_t body_count = core.bodies.size();
	uint32_t ccd_count = ctx.initial_ccd_count;
	const bool need_impacts = !core.terrains.empty();
	const auto all_tier = core.step_allow_all_cores ? substrate::JobTier::All : substrate::JobTier::Performance;

	if (core.scratch_ccd_swept_vels.try_resize(ccd_count) != ErrorCode::Ok ||
	    core.scratch_bounds.try_resize(body_count) != ErrorCode::Ok ||
	    core.scratch_ccd_candidates.try_resize(body_count, kInvalidIndex) != ErrorCode::Ok ||
	    core.scratch_ccd_hit_order.try_resize(ccd_count) != ErrorCode::Ok ||
	    core.scratch_ccd_t_cur.try_resize(body_count, 0.0) != ErrorCode::Ok ||
	    core.scratch_ccd_hit_t_start.try_resize(ccd_count, 0.0) != ErrorCode::Ok ||
	    core.scratch_ccd_state_gen.try_resize(body_count, 0u) != ErrorCode::Ok ||
	    core.scratch_ccd_vel_ver.try_resize(body_count, 0u) != ErrorCode::Ok ||
	    core.scratch_ccd_hit_ver_a.try_resize(ccd_count, 0u) != ErrorCode::Ok ||
	    core.scratch_ccd_hit_ver_b.try_resize(ccd_count, 0u) != ErrorCode::Ok ||
	    core.scratch_ccd_claimed.try_resize(body_count, 0u) != ErrorCode::Ok ||
	    core.scratch_ccd_bounce_cnt.try_resize(body_count, 0u) != ErrorCode::Ok ||
	    core.scratch_ccd_stuck_cnt.try_resize(body_count, 0u) != ErrorCode::Ok ||
	    core.scratch_ccd_stopped.try_resize(body_count, 0u) != ErrorCode::Ok ||
	    core.scratch_ccd_zero_dyn_slot.try_resize(body_count, kInvalidIndex) != ErrorCode::Ok ||
	    core.scratch_ccd_zero_dyn_ver.try_resize(body_count, 0u) != ErrorCode::Ok ||
	    core.scratch_ccd_block_normals.try_resize(body_count) != ErrorCode::Ok ||
	    core.scratch_ccd_dirty_flags.try_resize(ccd_count, 0u) != ErrorCode::Ok ||
	    core.scratch_ccd_rot_scale.try_resize(body_count, 1.0f) != ErrorCode::Ok) {
		ccd_commit_staged_positions(core, ctx.handled); return;
	}
	if (++core.ccd_state_gen_cur == 0u) { std::fill(core.scratch_ccd_state_gen.begin(), core.scratch_ccd_state_gen.end(), 0u); core.ccd_state_gen_cur = 1u; }
	const uint32_t state_gen = core.ccd_state_gen_cur;
	auto slot_to_ccd = core.scratch_ccd_candidates.span();
	std::fill(slot_to_ccd.begin(), slot_to_ccd.end(), kInvalidIndex);
	auto lin_vels = core.bodies.linear_velocities();
	const auto ang_vels = core.bodies.angular_velocities();
	const auto shapes = core.bodies.shapes();
	const auto layers = core.bodies.layers();
	const auto masks = core.bodies.masks();
	const auto materials = core.bodies.materials();
	const auto mtypes = core.bodies.motion_types();
	const auto dofs = core.bodies.dof_masks();
	auto positions = core.bodies.positions();
	const auto has_delta = core.scratch_has_pos_delta.span();
	const auto pos_deltas = core.scratch_pos_deltas.span();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const uint8_t kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);

	uint32_t hit_count = 0u;
	for (uint32_t idx = 0u; idx < ccd_count; ++idx) {
		const uint32_t slot = core.scratch_ccd_slots[idx];
		core.scratch_ccd_swept_vels[idx] = lin_vels[slot];
		slot_to_ccd[slot] = idx;
		ensure_slot_state(core, slot, state_gen);
		core.scratch_ccd_hit_t_start[idx] = 0.0;
		core.scratch_ccd_hit_ver_a[idx] = 0u;
		core.scratch_ccd_hit_ver_b[idx] = 0u;
		core.scratch_ccd_dirty_flags[idx] = 0u;
		if (core.scratch_ccd_hits[idx].hit) core.scratch_ccd_hit_order[hit_count++] = idx;
	}
	core.scratch_ccd_moved.clear(); core.scratch_ccd_moved_nodes.clear(); core.scratch_ccd_moved_overflow.clear();
	if (ctx.fg_ptr != nullptr && hit_count > 0u &&
	    core.scratch_ccd_moved_head.try_resize(ctx.fg_ptr->gxy * static_cast<uint32_t>(ctx.fg_ptr->gz), kInvalidIndex) == ErrorCode::Ok) {
		std::fill(core.scratch_ccd_moved_head.begin(), core.scratch_ccd_moved_head.end(), kInvalidIndex);
	} else core.scratch_ccd_moved_head.clear();

	const bool use_fg = (ctx.fg_ptr != nullptr);
	const auto get_wave_bounds = [&](uint32_t s) noexcept -> spatial::SpaceBounds {
		if (s < ctx.handled.size() && ctx.handled[s] >= 2u) return core.scratch_bounds[s];
		return ccd_get_body_bounds(core, s);
	};
	const auto resweep_one = [&](uint32_t idx) noexcept {
		const uint32_t slot_a = core.scratch_ccd_slots[idx];
		core.scratch_ccd_hits[idx] = spatial::CcdHit{}; core.scratch_ccd_hit_tois[idx] = 1.0; core.scratch_ccd_hit_t_start[idx] = 0.0;
		if (slot_a >= body_count || core.scratch_ccd_stopped[slot_a] != 0u) return;
		const double t_cur_a = core.scratch_ccd_t_cur[slot_a], rem_frac_a = 1.0 - t_cur_a, rem_dt_a = rem_frac_a * dt_sub;
		if (rem_dt_a <= 1.0e-6) return;
		const bool a_dyn = (mtypes[slot_a] == kDynamic), a_kin = (mtypes[slot_a] == kKinematic);
		if ((!a_dyn && !a_kin) || (a_kin && is_frame_attached_kin(core, slot_a))) return;
		const math::SimdDVec3 v_cur = ccd_mask_linear_dof(lin_vels[slot_a], dofs[slot_a]), disp = v_cur * rem_dt_a;
		if (disp.length() <= 1.0e-6) return;
		const geom::ShapeRecord *rec_a = core.shapes.find(shapes[slot_a]); if (rec_a == nullptr) return;
		const spatial::SpaceBounds bounds_a = get_wave_bounds(slot_a);
		if (!bounds_a.is_valid()) return;
		const bool has_ra = (rec_a->local_bounds.is_valid() && !ccd_is_rec_unbounded(core, slot_a, rec_a));
		const double r_a = has_ra ? ccd_body_bound_radius(*rec_a) : 0.0;
		const CollisionMask bit_a = (layers[slot_a] < 64u) ? (1ull << layers[slot_a]) : 0ull;
		spatial::QueryFilter filter{masks[slot_a], core.bodies.handle_at_slot(slot_a), !a_kin, !use_fg, !a_kin && !use_fg};
		spatial::CcdHit best{}; double best_t_global = 1.0, best_t_start = 0.0, q_max = 1.0; uint32_t best_ver_b = 0u;
		const uint32_t ver_a = core.scratch_ccd_vel_ver[slot_a];
		auto test_b = [&](uint32_t slot_b, double &io_max_t) noexcept {
			if (slot_b == slot_a || slot_b >= body_count || (a_kin && mtypes[slot_b] != kDynamic)) return;
			const bool b_has_state = (core.scratch_ccd_state_gen[slot_b] == state_gen);
			const uint32_t b_ver = b_has_state ? core.scratch_ccd_vel_ver[slot_b] : 0u;
			// Skip only repeated zero-step dynamic pairs whose partner hasn't changed velocity; NEVER skip static walls.
			if (mtypes[slot_b] != static_cast<uint8_t>(matter::MotionType::Static) &&
			    core.scratch_ccd_zero_dyn_slot[slot_a] == slot_b && core.scratch_ccd_zero_dyn_ver[slot_a] == b_ver) return;
			const CollisionMask bit_b = (layers[slot_b] < 64u) ? (1ull << layers[slot_b]) : 0ull;
			if ((masks[slot_a] & bit_b) == 0ull || (masks[slot_b] & bit_a) == 0ull) return;
			const double t_cur_b = b_has_state ? core.scratch_ccd_t_cur[slot_b] : 0.0;
			const bool b_stopped = b_has_state && (core.scratch_ccd_stopped[slot_b] != 0u);
			const double t_s = std::max(t_cur_a, t_cur_b);
			if (t_s >= best_t_global - kDoneTimeEps || t_s >= 1.0 - kDoneTimeEps) return;
			const math::SimdDVec3 vb = b_stopped ? math::SimdDVec3::zero() : lin_vels[slot_b];
			const geom::ShapeRecord *rec_b = core.shapes.find(shapes[slot_b]);
			if (!ccd_pair_needs_rel_vel(core, slot_b, rec_a, rec_b, v_cur, vb, (1.0 - t_s) * dt_sub)) return;
			const spatial::SpaceBounds bounds_b = get_wave_bounds(slot_b);
			if (has_ra && rec_b != nullptr && rec_b->local_bounds.is_valid() && bounds_b.is_valid() && !ccd_is_rec_unbounded(core, slot_b, rec_b)) {
				const math::SimdDVec3 dp = (bounds_a.center.to_dvec3() + v_cur * ((t_s - t_cur_a) * dt_sub)) - (bounds_b.center.to_dvec3() + vb * ((t_s - t_cur_b) * dt_sub));
				const math::SimdDVec3 dv = (v_cur - vb) * ((1.0 - t_s) * dt_sub);
				const double vv = dv.length_sq(), max_sub = std::clamp((best_t_global - t_s) / (1.0 - t_s), 0.0, 1.0);
				const double t_star = (vv > 1.0e-18) ? std::clamp(-math::SimdDVec3::dot(dp, dv) / vv, 0.0, max_sub) : 0.0;
				const double r_sum = r_a + ccd_body_bound_radius(*rec_b) + 0.05;
				if ((dp + dv * t_star).length_sq() > r_sum * r_sum) return;
			}
			double cand_global = 1.0, cand_start = t_s;
			spatial::CcdHit cand = sweep_pair_synced(core, slot_a, slot_b, dt_sub, t_cur_a, t_cur_b, b_stopped, bounds_a, bounds_b, best_t_global, cand_global, cand_start);
			if (cand.initial_overlap && !cand.hit) {
				double promo_toi = 0.0;
				if (ccd_promote_thin_wall_overlap(core, slot_a, slot_b, (v_cur - vb) * ((1.0 - cand_start) * dt_sub), cand, promo_toi)) {
					cand_global = cand_start;
				}
			}
			if (cand.hit && (!best.hit || cand_global < best_t_global || (cand_global == best_t_global && slot_b < best.slot_b))) {
				best = cand; best_t_global = cand_global; best_t_start = cand_start;
				best_ver_b = b_has_state ? core.scratch_ccd_vel_ver[slot_b] : 0u;
				io_max_t = std::min(io_max_t, std::clamp((best_t_global - t_cur_a) / rem_frac_a + 1.0e-12, 0.0, 1.0));
			}
		};
		if (filter.include_static || filter.include_dynamic || filter.include_kinematic) {
			core.broadphase.query_swept_aabb(bounds_a, disp, filter, q_max, [&](uint32_t slot_b, double &io_max_t) noexcept {
				if (use_fg && slot_b < ctx.in_fast.size() && ctx.in_fast[slot_b] != 0u) return;
				test_b(slot_b, io_max_t);
			});
		}
		bool checked_moved_in_grid = false;
		const spatial::SpaceBounds swept_a = (use_fg || !core.scratch_ccd_moved.empty()) ? ccd_fast_swept_bounds(core, slot_a, bounds_a, rec_a, rem_dt_a) : spatial::SpaceBounds::empty();
		if (use_fg && swept_a.is_valid()) {
			const math::SimdDVec3 rc = swept_a.center - ctx.fg_ptr->origin;
			const double mc = std::max({std::abs(rc.x()), std::abs(rc.y()), std::abs(rc.z())}), mh = std::max({swept_a.half_extents.x(), swept_a.half_extents.y(), swept_a.half_extents.z()});
			if (mc <= 2.0 * kCcdLocalRange && mh <= 2.0 * kCcdLocalRange) {
				const math::SimdDVec3 s_rc = bounds_a.center - ctx.fg_ptr->origin;
				const math::SimdDVec3 ext = ccd_compute_fast_query_ext(bounds_a, rec_a, has_ra, ang_vels[slot_a], disp, rem_dt_a, s_rc);
				checked_moved_in_grid = !core.scratch_ccd_moved_head.empty();
				ccd_query_fast_grid(*ctx.fg_ptr, slot_a, s_rc, disp, ext, has_ra, r_a, std::clamp((best_t_global - t_cur_a) / rem_frac_a, 0.0, 1.0),
					static_cast<float>(t_cur_a), static_cast<float>(rem_frac_a),
					[&](uint32_t fi) noexcept { test_b(ctx.fg_ptr->hot_fast[fi].slot, q_max); },
					checked_moved_in_grid ? &core : nullptr, ctx.handled, core.scratch_ccd_vel_ver.span(),
					[&](uint32_t mb) noexcept { test_b(mb, q_max); });
			} else if (mc - mh <= 2.0 * kCcdLocalRange) {
				for (const auto &fe : ctx.fg_ptr->local_fast) if (fe.slot != slot_a && (fe.unbounded || swept_a.overlaps(fe.swept))) test_b(fe.slot, q_max);
			}
			for (const auto &fe : ctx.fg_ptr->far_fast) if (fe.slot != slot_a && (fe.unbounded || swept_a.overlaps(fe.swept))) test_b(fe.slot, q_max);
		}
		if (!checked_moved_in_grid) {
			for (const auto &me : core.scratch_ccd_moved.span()) {
				if (me.slot == slot_a || (core.scratch_ccd_state_gen[me.slot] == state_gen && me.ver != core.scratch_ccd_vel_ver[me.slot])) continue;
				if (!me.swept.is_valid() || !swept_a.is_valid() || swept_a.overlaps(me.swept)) test_b(me.slot, q_max);
			}
		}
		core.scratch_ccd_hits[idx] = best; core.scratch_ccd_hit_tois[idx] = best_t_global;
		core.scratch_ccd_hit_t_start[idx] = best_t_start; core.scratch_ccd_hit_ver_a[idx] = ver_a; core.scratch_ccd_hit_ver_b[idx] = best_ver_b;
	};

	const auto sort_hits = [&](std::span<uint32_t> active_hits) noexcept {
		const auto hit_tois = core.scratch_ccd_hit_tois.span();
		std::sort(active_hits.begin(), active_hits.end(), [&](uint32_t ia, uint32_t ib) noexcept {
			if (hit_tois[ia] != hit_tois[ib]) return hit_tois[ia] < hit_tois[ib];
			const spatial::CcdHit &ha = core.scratch_ccd_hits[ia], &hb = core.scratch_ccd_hits[ib];
			const uint32_t sa = core.scratch_ccd_slots[ia], sb = core.scratch_ccd_slots[ib];
			const uint32_t min_a = std::min(sa, ha.slot_b), min_b = std::min(sb, hb.slot_b);
			if (min_a != min_b) return min_a < min_b;
			const uint32_t max_a = std::max(sa, ha.slot_b), max_b = std::max(sb, hb.slot_b);
			return (max_a != max_b) ? (max_a < max_b) : (sa < sb);
		});
	};

	for (uint32_t wave = 0u; wave < kMaxCcdWaves && hit_count > 0u; ++wave) {
		const bool is_last_wave = (wave + 1u == kMaxCcdWaves);
		const auto active_hits = core.scratch_ccd_hit_order.span().subspan(0u, hit_count);
		sort_hits(active_hits);
		if (++core.ccd_claim_gen_cur == 0u) { std::fill(core.scratch_ccd_claimed.begin(), core.scratch_ccd_claimed.end(), 0u); core.ccd_claim_gen_cur = 1u; }
		const uint32_t claim_gen = core.ccd_claim_gen_cur;
		auto claimed = core.scratch_ccd_claimed.span();
		core.scratch_ccd_wave_events.clear();

		// Deterministic MIS selection: static obstacles never conflict across dynamic bodies.
		for (const uint32_t idx : active_hits) {
			const uint32_t slot_a = core.scratch_ccd_slots[idx];
			if (slot_a >= body_count || core.scratch_ccd_stopped[slot_a] != 0u || core.scratch_ccd_t_cur[slot_a] >= 1.0 - kDoneTimeEps) continue;
			const spatial::CcdHit &best = core.scratch_ccd_hits[idx];
			if (!best.hit || core.shapes.find(shapes[slot_a]) == nullptr) continue;
			const uint32_t slot_b = best.slot_b;
			const bool b_valid = (slot_b < body_count), b_dyn = (b_valid && mtypes[slot_b] == kDynamic);
			const bool b_nonstat = (b_valid && mtypes[slot_b] != static_cast<uint8_t>(matter::MotionType::Static));
			if (b_valid) ensure_slot_state(core, slot_b, state_gen);
			const bool stale = (core.scratch_ccd_vel_ver[slot_a] != core.scratch_ccd_hit_ver_a[idx]) || (b_valid && core.scratch_ccd_vel_ver[slot_b] != core.scratch_ccd_hit_ver_b[idx]);
			const bool conflict_a = (claimed[slot_a] == claim_gen), conflict_b = (b_nonstat && claimed[slot_b] == claim_gen);
			if (stale || conflict_a || conflict_b) {
				if (!conflict_a) core.scratch_ccd_dirty_flags[idx] = 1u;
				continue;
			}
			claimed[slot_a] = claim_gen; if (b_nonstat) claimed[slot_b] = claim_gen;
			WorldCore::CcdWaveEvent ev{};
			ev.idx_a = idx; ev.slot_a = slot_a; ev.slot_b = slot_b;
			ev.t_global = core.scratch_ccd_hit_tois[idx];
			ev.t_start = std::max(core.scratch_ccd_t_cur[slot_a], b_valid ? core.scratch_ccd_t_cur[slot_b] : 0.0);
			ev.hit = best; ev.v_a = lin_vels[slot_a];
			const bool b_stopped = b_valid && core.scratch_ccd_stopped[slot_b] != 0u;
			ev.v_b = (!b_valid || b_stopped) ? math::SimdDVec3::zero() : lin_vels[slot_b];
			ev.b_dyn = b_dyn ? 1u : 0u; ev.b_valid = b_valid ? 1u : 0u; ev.a_frame_kin = is_frame_attached_kin(core, slot_a) ? 1u : 0u;
			(void)core.scratch_ccd_wave_events.try_push_back(ev);
		}
		const uint32_t event_count = static_cast<uint32_t>(core.scratch_ccd_wave_events.size());
		if (event_count == 0u) break;

		auto events = core.scratch_ccd_wave_events.span();
		const auto active_flags = core.bodies.active_flags();
		const auto exec_event = [&](uint32_t wi) noexcept {
			WorldCore::CcdWaveEvent &ev = events[wi];
			const uint32_t slot_a = ev.slot_a, slot_b = ev.slot_b;
			const bool a_dyn = (mtypes[slot_a] == kDynamic), a_kin = (mtypes[slot_a] == kKinematic);
			const bool b_dyn = (ev.b_dyn != 0u), b_valid = (ev.b_valid != 0u);
			const bool b_stopped = b_valid && (core.scratch_ccd_stopped[slot_b] != 0u);
			const uint8_t dof_a = dofs[slot_a], dof_b = b_valid ? dofs[slot_b] : uint8_t{0u};
			const double t_cur_a = core.scratch_ccd_t_cur[slot_a], t_cur_b = b_valid ? core.scratch_ccd_t_cur[slot_b] : 0.0;
			const double t_start = ev.t_start, rem_frac_pair = std::max(0.0, 1.0 - t_start), dt_rem_pair = rem_frac_pair * dt_sub;
			const double toi_rel = (rem_frac_pair > kDoneTimeEps) ? std::clamp((ev.t_global - t_start) / rem_frac_pair, 0.0, 1.0) : 0.0;
			math::SimdDVec3 n_ab = ccd_guard_thin_wall_normal(core, slot_a, slot_b, b_valid, ev.hit.initial_overlap, toi_rel,
				math::SimdDVec3::from_vec3f(ev.hit.normal).normalized_or(math::SimdDVec3::unit_y()));
			ev.hit.normal = n_ab.to_vec3f();
			const double safe_rel = ccd_compute_safe_toi_f64(ev.hit.initial_overlap, toi_rel, math::SimdDVec3::dot(ev.v_a - ev.v_b, n_ab), dt_rem_pair, 0.25f);
			const double safe_t_global = std::clamp(t_start + safe_rel * rem_frac_pair, t_start, 1.0);
			const double advance_dt_a = std::max(0.0, safe_t_global - t_cur_a) * dt_sub;
			const double advance_dt_b = std::max(0.0, safe_t_global - t_cur_b) * dt_sub;
			const MaterialId mat_b = b_valid ? materials[slot_b] : kDefaultMaterialId;
			const matter::CombinedMaterial mat = core.materials.combine(materials[slot_a], mat_b);
			const bool b_is_stat = (!b_valid || mtypes[slot_b] == static_cast<uint8_t>(matter::MotionType::Static));
			const bool a_final = is_last_wave || (b_is_stat && core.scratch_ccd_bounce_cnt[slot_a] >= kMaxBouncesPerBody);
			const bool b_final = b_dyn && (is_last_wave || b_stopped);
			const double e_use = (a_final || b_final) ? 0.0 : std::clamp(static_cast<double>(mat.restitution), 0.0, 1.0);
			if (need_impacts) ev.has_impact = build_ccd_impact_event(core, slot_a, slot_b, ev.hit, ev.v_a, ev.v_b, mat_b, static_cast<float>(e_use), ev.impact) ? 1u : 0u;
			if (ev.a_frame_kin == 0u && advance_dt_a > 0.0) positions[slot_a].advance(ccd_mask_linear_dof(ev.v_a * advance_dt_a, dof_a));
			if (b_dyn && !b_stopped && advance_dt_b > 0.0) positions[slot_b].advance(ccd_mask_linear_dof(ev.v_b * advance_dt_b, dof_b));
			if (a_dyn || b_dyn) {
				math::SimdDVec3 new_va = ev.v_a, new_vb = ev.v_b;
				compute_ccd_linear_response(core, slot_a, a_dyn, slot_b, b_dyn, n_ab, e_use, ev.v_a, ev.v_b, new_va, new_vb);
				if (a_dyn) lin_vels[slot_a] = new_va;
				if (b_dyn) { lin_vels[slot_b] = new_vb; if (slot_b < active_flags.size() && active_flags[slot_b] == 0u && new_vb.length_sq() > 0.0) ev.wake_b = 1u; }
			}
			const math::SimdDVec3 n_free_a = -n_ab;
			if (a_dyn) {
				if (b_is_stat) {
					push_block_normal(core.scratch_ccd_block_normals[slot_a], n_free_a);
					core.scratch_ccd_stuck_cnt[slot_a] = (safe_rel <= 1.0e-4) ? static_cast<uint8_t>(core.scratch_ccd_stuck_cnt[slot_a] + 1u) : uint8_t{0u};
					core.scratch_ccd_zero_dyn_slot[slot_a] = kInvalidIndex;
					if (safe_t_global < 1.0 && ccd_is_thin_static_box(core, slot_b, b_valid)) {
						const geom::ShapeRecord *rec_a = core.shapes.find(shapes[slot_a]);
						if (rec_a != nullptr && rec_a->kind != geom::ShapeKind::Sphere) {
							core.scratch_ccd_rot_scale[slot_a] = std::min(core.scratch_ccd_rot_scale[slot_a], static_cast<float>(std::clamp(safe_t_global, 0.0, 1.0)));
						}
					}
				} else if (safe_rel <= 1.0e-4 && b_dyn) {
					core.scratch_ccd_zero_dyn_slot[slot_a] = slot_b;
					core.scratch_ccd_zero_dyn_ver[slot_a] = core.scratch_ccd_vel_ver[slot_b] + 1u;
				} else if (safe_rel > 1.0e-4) {
					core.scratch_ccd_stuck_cnt[slot_a] = 0u;
					core.scratch_ccd_zero_dyn_slot[slot_a] = kInvalidIndex;
				}
				core.scratch_ccd_t_cur[slot_a] = safe_t_global;
				++core.scratch_ccd_bounce_cnt[slot_a]; ++core.scratch_ccd_vel_ver[slot_a];
				const bool still_pen = (safe_rel <= 1.0e-4 && b_is_stat && math::SimdDVec3::dot(lin_vels[slot_a] - ev.v_b, n_free_a) < -1.0e-6);
				if (still_pen) lin_vels[slot_a] = project_velocity_to_cone(lin_vels[slot_a], core.scratch_ccd_block_normals[slot_a], dof_a);
				if (a_final || core.scratch_ccd_stuck_cnt[slot_a] >= 2u) {
					if (core.scratch_ccd_block_normals[slot_a].count > 0u) {
						lin_vels[slot_a] = project_velocity_to_cone(lin_vels[slot_a], core.scratch_ccd_block_normals[slot_a], dof_a);
					}
					core.scratch_ccd_stopped[slot_a] = 1u; ev.a_stop = 1u;
				}
				spatial::SpaceBounds b_live{};
				ev.moved_a = make_moved_entry(core, slot_a, dt_sub, core.scratch_ccd_t_cur[slot_a], core.scratch_ccd_vel_ver[slot_a], ev.a_stop != 0u, ctx.fg_ptr, b_live);
				core.scratch_bounds[slot_a] = b_live;
				ev.a_moved = 1u;
			} else if (a_kin && ev.a_frame_kin == 0u) {
				core.scratch_ccd_t_cur[slot_a] = safe_t_global;
				++core.scratch_ccd_bounce_cnt[slot_a]; ++core.scratch_ccd_vel_ver[slot_a];
				if (a_final) { core.scratch_ccd_stopped[slot_a] = 1u; ev.a_stop = 1u; }
				spatial::SpaceBounds b_live{};
				ev.moved_a = make_moved_entry(core, slot_a, dt_sub, core.scratch_ccd_t_cur[slot_a], core.scratch_ccd_vel_ver[slot_a], ev.a_stop != 0u, ctx.fg_ptr, b_live);
				core.scratch_bounds[slot_a] = b_live;
				ev.a_moved = 1u;
			}
			if (b_dyn) {
				if (!b_stopped) core.scratch_ccd_t_cur[slot_b] = safe_t_global;
				++core.scratch_ccd_bounce_cnt[slot_b]; ++core.scratch_ccd_vel_ver[slot_b];
				if (!b_stopped && safe_rel <= 1.0e-4 && a_dyn) {
					core.scratch_ccd_zero_dyn_slot[slot_b] = slot_a;
					core.scratch_ccd_zero_dyn_ver[slot_b] = core.scratch_ccd_vel_ver[slot_a];
				} else {
					core.scratch_ccd_zero_dyn_slot[slot_b] = kInvalidIndex;
				}
				if (b_stopped || b_final || core.scratch_ccd_stuck_cnt[slot_b] >= 2u) {
					if (core.scratch_ccd_block_normals[slot_b].count > 0u) {
						lin_vels[slot_b] = project_velocity_to_cone(lin_vels[slot_b], core.scratch_ccd_block_normals[slot_b], dof_b);
					}
					core.scratch_ccd_stopped[slot_b] = 1u; ev.b_stop = 1u;
				} else if (slot_to_ccd[slot_b] == kInvalidIndex && lin_vels[slot_b].length() * (1.0 - safe_t_global) * dt_sub > 1.0e-4) {
					ev.promote_b_slot = slot_b;
				}
				spatial::SpaceBounds b_live{};
				ev.moved_b = make_moved_entry(core, slot_b, dt_sub, core.scratch_ccd_t_cur[slot_b], core.scratch_ccd_vel_ver[slot_b], ev.b_stop != 0u, ctx.fg_ptr, b_live);
				core.scratch_bounds[slot_b] = b_live;
				ev.b_moved = 1u;
			}
		};
		if (event_count >= kWaveParallelThreshold) {
			core.scheduler.parallel_for(event_count, 16u, [&](uint32_t b, uint32_t e) noexcept { for (uint32_t wi = b; wi < e; ++wi) exec_event(wi); },
				(event_count >= 128u) ? all_tier : substrate::JobTier::Performance);
		} else {
			for (uint32_t wi = 0u; wi < event_count; ++wi) exec_event(wi);
		}

		// Canonical serial post-pass: impacts, wakes, promotions, moved-grid links, bounced dirty flags.
		core.scratch_ccd_moved_slots.clear();
		for (uint32_t wi = 0u; wi < event_count; ++wi) {
			const WorldCore::CcdWaveEvent &ev = events[wi];
			if (need_impacts && ev.has_impact != 0u) (void)core.scratch_ccd_impacts.try_push_back(ev.impact);
			if (ev.wake_b != 0u) (void)core.bodies.activate(core.bodies.handle_at_slot(ev.slot_b));
			if (ev.a_moved != 0u) {
				const uint32_t m_idx = static_cast<uint32_t>(core.scratch_ccd_moved.size());
				if (ev.slot_a < ctx.handled.size()) ctx.handled[ev.slot_a] = 2u;
				link_moved_entry(core, ev.moved_a, ctx.fg_ptr, ctx.handled);
				if (m_idx < core.scratch_ccd_moved.size()) (void)core.scratch_ccd_moved_slots.try_push_back(m_idx);
				if (ev.a_stop == 0u && core.scratch_ccd_t_cur[ev.slot_a] < 1.0 - kDoneTimeEps) core.scratch_ccd_dirty_flags[ev.idx_a] = 1u;
			}
			if (ev.b_moved != 0u) {
				const uint32_t m_idx = static_cast<uint32_t>(core.scratch_ccd_moved.size());
				if (ev.slot_b < ctx.handled.size()) ctx.handled[ev.slot_b] = 2u;
				link_moved_entry(core, ev.moved_b, ctx.fg_ptr, ctx.handled);
				if (m_idx < core.scratch_ccd_moved.size()) (void)core.scratch_ccd_moved_slots.try_push_back(m_idx);
				uint32_t idx_b = slot_to_ccd[ev.slot_b];
				if (idx_b == kInvalidIndex && ev.promote_b_slot != kInvalidIndex) {
					const uint32_t new_idx = ccd_count;
					const std::size_t need = static_cast<std::size_t>(ccd_count) + 1u;
					if (core.scratch_ccd_slots.try_reserve(need) == ErrorCode::Ok &&
					    core.scratch_ccd_hits.try_reserve(need) == ErrorCode::Ok &&
					    core.scratch_ccd_hit_tois.try_reserve(need) == ErrorCode::Ok &&
					    core.scratch_ccd_hit_t_start.try_reserve(need) == ErrorCode::Ok &&
					    core.scratch_ccd_hit_ver_a.try_reserve(need) == ErrorCode::Ok &&
					    core.scratch_ccd_hit_ver_b.try_reserve(need) == ErrorCode::Ok &&
					    core.scratch_ccd_swept_vels.try_reserve(need) == ErrorCode::Ok &&
					    core.scratch_ccd_hit_order.try_reserve(need) == ErrorCode::Ok &&
					    core.scratch_ccd_dirty_flags.try_reserve(need) == ErrorCode::Ok) {
						(void)core.scratch_ccd_slots.try_push_back(ev.slot_b);
						(void)core.scratch_ccd_hits.try_push_back(spatial::CcdHit{});
						(void)core.scratch_ccd_hit_tois.try_push_back(1.0);
						(void)core.scratch_ccd_hit_t_start.try_push_back(0.0);
						(void)core.scratch_ccd_hit_ver_a.try_push_back(0u);
						(void)core.scratch_ccd_hit_ver_b.try_push_back(0u);
						(void)core.scratch_ccd_swept_vels.try_push_back(ev.v_b);
						(void)core.scratch_ccd_hit_order.try_push_back(0u);
						(void)core.scratch_ccd_dirty_flags.try_push_back(0u);
						slot_to_ccd[ev.slot_b] = new_idx; idx_b = new_idx; ++ccd_count;
					}
				}
				if (idx_b != kInvalidIndex && ev.b_stop == 0u && core.scratch_ccd_t_cur[ev.slot_b] < 1.0 - kDoneTimeEps) {
					core.scratch_ccd_dirty_flags[idx_b] = 1u;
				}
			}
		}
		if (is_last_wave) break;

		// Dirty-set expansion: flag any active CCD body whose swept AABB overlaps a newly-moved body.
		const uint32_t moved_wave_count = static_cast<uint32_t>(core.scratch_ccd_moved_slots.size());
		if (moved_wave_count > 0u) {
			const auto moved_span = core.scratch_ccd_moved.span();
			const auto moved_idxs = core.scratch_ccd_moved_slots.span();
			auto dirty_flags = core.scratch_ccd_dirty_flags.span();
			auto mark_slot_dirty = [&](uint32_t u) noexcept {
				if (u >= body_count || core.scratch_ccd_stopped[u] != 0u) return;
				const uint32_t ui = slot_to_ccd[u];
				if (ui == kInvalidIndex || core.scratch_ccd_t_cur[u] >= 1.0 - kDoneTimeEps) return;
				__atomic_store_n(&dirty_flags[ui], uint8_t{1u}, __ATOMIC_RELAXED);
			};
			const auto expand_one = [&](uint32_t mi) noexcept {
				const WorldCore::CcdMovedEntry &me = moved_span[moved_idxs[mi]];
				if (use_fg && me.lb.is_valid() && me.lb.min.x() >= ctx.fg_ptr->gmin_x && me.lb.max.x() <= ctx.fg_ptr->gmax_x &&
				    me.lb.min.y() >= ctx.fg_ptr->gmin_y && me.lb.max.y() <= ctx.fg_ptr->gmax_y &&
				    me.lb.min.z() >= ctx.fg_ptr->gmin_z && me.lb.max.z() <= ctx.fg_ptr->gmax_z) {
					const int x0 = ccd_grid_cidx(me.lb.min.x(), ctx.fg_ptr->gmin_x, ctx.fg_ptr->inv_cell, ctx.fg_ptr->gx);
					const int x1 = ccd_grid_cidx(me.lb.max.x(), ctx.fg_ptr->gmin_x, ctx.fg_ptr->inv_cell, ctx.fg_ptr->gx);
					const int y0 = ccd_grid_cidx(me.lb.min.y(), ctx.fg_ptr->gmin_y, ctx.fg_ptr->inv_cell, ctx.fg_ptr->gy);
					const int y1 = ccd_grid_cidx(me.lb.max.y(), ctx.fg_ptr->gmin_y, ctx.fg_ptr->inv_cell, ctx.fg_ptr->gy);
					const int z0 = ccd_grid_cidx(me.lb.min.z(), ctx.fg_ptr->gmin_z, ctx.fg_ptr->inv_cell, ctx.fg_ptr->gz);
					const int z1 = ccd_grid_cidx(me.lb.max.z(), ctx.fg_ptr->gmin_z, ctx.fg_ptr->inv_cell, ctx.fg_ptr->gz);
					if ((x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) <= 64) {
						const auto head = core.scratch_ccd_moved_head.span(); const auto nodes = core.scratch_ccd_moved_nodes.span();
						for (int z = z0; z <= z1; ++z) for (int y = y0; y <= y1; ++y) {
							const uint32_t row = static_cast<uint32_t>(z) * ctx.fg_ptr->gxy + static_cast<uint32_t>(y * ctx.fg_ptr->gx);
							for (int x = x0; x <= x1; ++x) {
								const uint32_t ci = row + static_cast<uint32_t>(x);
								for (uint32_t j = ctx.fg_ptr->offsets[ci], je = ctx.fg_ptr->offsets[ci + 1u]; j < je; ++j) {
									const uint32_t fi = ctx.fg_ptr->cell_hot[j].fi, u = ctx.fg_ptr->hot_fast[fi].slot;
									if (u != me.slot && (u >= ctx.handled.size() || ctx.handled[u] != 3u) && me.lb.overlaps(ctx.fg_ptr->bvh_bounds[fi])) mark_slot_dirty(u);
								}
								if (!head.empty()) for (uint32_t ni = head[ci]; ni != kInvalidIndex; ni = nodes[ni].next) {
									const auto &om = moved_span[nodes[ni].entry];
									if (om.slot != me.slot && om.ver == core.scratch_ccd_vel_ver[om.slot] && (!om.lb.is_valid() || me.lb.overlaps(om.lb))) mark_slot_dirty(om.slot);
								}
							}
						}
						for (const uint32_t fi : ctx.fg_ptr->overflow) {
							const uint32_t u = ctx.fg_ptr->hot_fast[fi].slot;
							if (u != me.slot && me.lb.overlaps(ctx.fg_ptr->bvh_bounds[fi])) mark_slot_dirty(u);
						}
						for (const uint32_t ei : core.scratch_ccd_moved_overflow.span()) {
							const auto &om = moved_span[ei];
							if (om.slot != me.slot && om.ver == core.scratch_ccd_vel_ver[om.slot] && (!om.swept.is_valid() || !me.swept.is_valid() || me.swept.overlaps(om.swept))) mark_slot_dirty(om.slot);
						}
						return;
					}
				}
				for (uint32_t ui = 0u; ui < ccd_count; ++ui) {
					const uint32_t u = core.scratch_ccd_slots[ui];
					if (u == me.slot || core.scratch_ccd_stopped[u] != 0u || core.scratch_ccd_t_cur[u] >= 1.0 - kDoneTimeEps) continue;
					const spatial::SpaceBounds bu = get_wave_bounds(u);
					const spatial::SpaceBounds su = ccd_fast_swept_bounds(core, u, bu, core.shapes.find(shapes[u]), (1.0 - core.scratch_ccd_t_cur[u]) * dt_sub);
					if (!me.swept.is_valid() || !su.is_valid() || me.swept.overlaps(su)) mark_slot_dirty(u);
				}
			};
			if (moved_wave_count >= 16u) {
				core.scheduler.parallel_for(moved_wave_count, 16u, [&](uint32_t b, uint32_t e) noexcept { for (uint32_t mi = b; mi < e; ++mi) expand_one(mi); },
					(moved_wave_count >= 128u) ? all_tier : substrate::JobTier::Performance);
			} else {
				for (uint32_t mi = 0u; mi < moved_wave_count; ++mi) expand_one(mi);
			}
		}

		core.scratch_ccd_dirty_list.clear();
		auto dirty_flags = core.scratch_ccd_dirty_flags.span();
		for (uint32_t ui = 0u; ui < ccd_count; ++ui) {
			if (dirty_flags[ui] != 0u) {
				dirty_flags[ui] = 0u;
				const uint32_t s = core.scratch_ccd_slots[ui];
				if (core.scratch_ccd_stopped[s] == 0u && core.scratch_ccd_t_cur[s] < 1.0 - kDoneTimeEps) (void)core.scratch_ccd_dirty_list.try_push_back(ui);
			}
		}
		const uint32_t dirty_count = static_cast<uint32_t>(core.scratch_ccd_dirty_list.size());
		if (dirty_count == 0u) break;
		const auto dirty_span = core.scratch_ccd_dirty_list.span();
		if (dirty_count >= kResweepParallelThreshold) {
			core.scheduler.parallel_for(dirty_count, 16u, [&](uint32_t b, uint32_t e) noexcept { for (uint32_t di = b; di < e; ++di) resweep_one(dirty_span[di]); },
				(dirty_count >= 128u) ? all_tier : substrate::JobTier::Performance);
		} else {
			for (uint32_t di = 0u; di < dirty_count; ++di) resweep_one(dirty_span[di]);
		}
		hit_count = 0u;
		for (uint32_t di = 0u; di < dirty_count; ++di) {
			const uint32_t ui = dirty_span[di];
			if (core.scratch_ccd_hits[ui].hit) core.scratch_ccd_hit_order[hit_count++] = ui;
		}
	}

	const auto advance_final = [&](uint32_t idx) noexcept {
		const uint32_t slot_a = core.scratch_ccd_slots[idx]; if (slot_a >= body_count) return;
		if (core.scratch_ccd_stopped[slot_a] == 0u && core.scratch_ccd_t_cur[slot_a] < 1.0 - kDoneTimeEps && !is_frame_attached_kin(core, slot_a)) {
			const double t_c = core.scratch_ccd_t_cur[slot_a];
			if (t_c == 0.0 && core.scratch_ccd_vel_ver[slot_a] == 0u) {
				positions[slot_a].advance((mtypes[slot_a] == kDynamic && slot_a < has_delta.size() && has_delta[slot_a] == core.pos_delta_gen_cur) ?
					pos_deltas[slot_a] : ccd_mask_linear_dof(core.scratch_ccd_swept_vels[idx] * dt_sub, dofs[slot_a]));
			} else {
				positions[slot_a].advance(ccd_mask_linear_dof(lin_vels[slot_a] * ((1.0 - t_c) * dt_sub), dofs[slot_a]));
			}
		}
		ctx.handled[slot_a] = 2u;
	};
	if (ccd_count >= 512u) {
		core.scheduler.parallel_for(ccd_count, 64u, [&](uint32_t b, uint32_t e) noexcept { for (uint32_t idx = b; idx < e; ++idx) advance_final(idx); }, all_tier);
	} else {
		for (uint32_t idx = 0u; idx < ccd_count; ++idx) advance_final(idx);
	}
	ccd_commit_staged_positions(core, ctx.handled);
}

} // namespace boil::world

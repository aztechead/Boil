// Boil Physics Engine — Layer 6 Post-Solve Swept CCD & Position Commit Stage
// SPDX-License-Identifier: MIT

#include "L6_world/ccd_stage.hpp"

#include "L4_spatial/swept_ccd.hpp"
#include "L5_domains/rigid/relativistic_contact.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace boil::world {

namespace {

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_linear_dof(math::SimdDVec3 v, uint8_t dof) noexcept { return math::SimdDVec3((dof & matter::kDofTx) ? v.x() : 0.0, (dof & matter::kDofTy) ? v.y() : 0.0, (dof & matter::kDofTz) ? v.z() : 0.0); }
[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_angular_dof(math::SimdDVec3 v, uint8_t dof) noexcept { return math::SimdDVec3((dof & matter::kDofRx) ? v.x() : 0.0, (dof & matter::kDofRy) ? v.y() : 0.0, (dof & matter::kDofRz) ? v.z() : 0.0); }
[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 apply_world_inv_inertia_f64(const math::DQuat &rot, const math::SimdVec3 &inv_i, math::SimdDVec3 w, uint8_t dof) noexcept {
	const math::SimdDVec3 loc = rot.inv_rotate(mask_angular_dof(w, dof));
	return mask_angular_dof(rot.rotate(math::SimdDVec3(loc.x() * static_cast<double>(inv_i.x()), loc.y() * static_cast<double>(inv_i.y()), loc.z() * static_cast<double>(inv_i.z()))), dof);
}
void commit_staged_positions(WorldCore &core, std::span<const uint8_t> skip_flags) noexcept {
	const auto active_slots = core.bodies.active_slots(); const auto mtypes = core.bodies.motion_types();
	const auto has_delta = core.scratch_has_pos_delta.span(); const auto pos_deltas = core.scratch_pos_deltas.span();
	auto positions = core.bodies.positions(); const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	for (const uint32_t slot : active_slots) {
		if (slot < skip_flags.size() && skip_flags[slot] != 0u) continue;
		if (slot < has_delta.size() && has_delta[slot] != 0u && mtypes[slot] == kDynamic) positions[slot].advance(pos_deltas[slot]);
	}
}
[[nodiscard]] BOIL_FORCE_INLINE double compute_safe_toi_f64(bool initial_overlap, double toi_f64, double sweep_vn, double dt, float linear_slop_fraction = 0.25f) noexcept {
	if (initial_overlap) return 0.0;
	double safe_toi = std::clamp(toi_f64, 0.0, 1.0);
	if (sweep_vn > 1.0e-12 && dt > 0.0) {
		const double travel = sweep_vn * dt, slop = std::max(1.5e-3, 1.0e-3 * std::clamp(static_cast<double>(linear_slop_fraction), 0.0, 1.0));
		safe_toi = std::max(0.0, safe_toi - std::min(slop, 0.05 * travel) / travel);
	}
	return safe_toi;
}
[[nodiscard]] bool is_single_convex_primitive(geom::ShapeKind k) noexcept {
	return k == geom::ShapeKind::Sphere || k == geom::ShapeKind::Box || k == geom::ShapeKind::Capsule || k == geom::ShapeKind::TaperedCapsule ||
	       k == geom::ShapeKind::Cylinder || k == geom::ShapeKind::TaperedCylinder || k == geom::ShapeKind::Triangle;
}
[[nodiscard]] bool ray_slab_f64_ccd(const math::SimdDVec3 &orig, const math::SimdDVec3 &dir, const math::SimdDVec3 &bmin, const math::SimdDVec3 &bmax, double max_t, double &out_enter, double &out_exit) noexcept {
	double t0 = 0.0, t1 = max_t;
	for (uint32_t i = 0u; i < 3u; ++i) {
		const double d = dir[i], o = orig[i];
		if (std::abs(d) <= 1.0e-30) { if (o < bmin[i] || o > bmax[i]) return false; continue; }
		double ta = (bmin[i] - o) / d, tb = (bmax[i] - o) / d; if (ta > tb) std::swap(ta, tb);
		t0 = std::max(t0, ta); t1 = std::min(t1, tb); if (t0 > t1) return false;
	}
	out_enter = t0; out_exit = t1; return true;
}

/// High-precision FP64-windowed swept CCD pair test: for extreme speeds (e.g. 0.99c ~= 5,000 km/frame)
/// narrows the relative displacement in FP64 down to a ~32 m local window before calling SweptCcd,
/// eliminating FP32 origin/TOI quantization loss across megameter frames at interstellar coordinates.
[[nodiscard]] spatial::CcdHit sweep_pair_high_prec(
	const WorldCore &core, uint32_t slot_a, uint32_t slot_b, double dt,
	const spatial::SpaceBounds &bounds_a, const spatial::SpaceBounds &bounds_b,
	double max_t, double &out_toi_f64) noexcept {
	const auto lin_vels = core.bodies.linear_velocities();
	const math::SimdDVec3 va = lin_vels[slot_a], vb = lin_vels[slot_b], rel_disp_ab = (va - vb) * dt;
	const double rel_len = rel_disp_ab.length();
	if (rel_len > 1.0e4 && bounds_a.is_valid() && bounds_b.is_valid() &&
	    !is_body_shape_unbounded(core, slot_a) && !is_body_shape_unbounded(core, slot_b)) {
		const geom::ShapeRecord *rec_a = core.shapes.find(core.bodies.shapes()[slot_a]);
		const geom::ShapeRecord *rec_b = core.shapes.find(core.bodies.shapes()[slot_b]);
		if (rec_a != nullptr && rec_b != nullptr) {
			const bool a_prim = is_single_convex_primitive(rec_a->kind), b_prim = is_single_convex_primitive(rec_b->kind);
			if (a_prim || b_prim) {
				const bool swapped = !a_prim;
				const uint32_t sa = swapped ? slot_b : slot_a, sb = swapped ? slot_a : slot_b;
				const geom::ShapeRecord *r_sa = swapped ? rec_b : rec_a;
				const spatial::SpaceBounds &b_sa = swapped ? bounds_b : bounds_a, &b_sb = swapped ? bounds_a : bounds_b;
				const math::SimdDVec3 disp_rel = swapped ? -rel_disp_ab : rel_disp_ab, diff_c = b_sb.center - b_sa.center;
				const math::SimdDVec3 diff_he = b_sa.half_extents + b_sb.half_extents + math::SimdDVec3::splat(0.1);
				double t_enter = 0.0, t_exit = 0.0;
				if (!ray_slab_f64_ccd(math::SimdDVec3::zero(), disp_rel, diff_c - diff_he, diff_c + diff_he, max_t, t_enter, t_exit)) {
					out_toi_f64 = 1.0; return spatial::CcdHit{};
				}
				const double pad_t = std::min(1.0, 16.0 / rel_len), t0 = std::max(0.0, t_enter - pad_t), t1 = std::min(max_t, t_exit + pad_t);
				if (t1 < t0) { out_toi_f64 = 1.0; return spatial::CcdHit{}; }
				const matter::SpacePos start_sa = core.bodies.positions()[sa].translated(disp_rel * t0);
				const spatial::CcdHit sub = spatial::SweptCcd::sweep_convex_against_body(
					r_sa->primitive, start_sa, core.bodies.rotations()[sa], disp_rel * (t1 - t0), sb, core.bodies, core.shapes, 1.0);
				if (!sub.hit && !sub.initial_overlap) { out_toi_f64 = 1.0; return spatial::CcdHit{}; }
				const double exact_toi = std::clamp(t0 + static_cast<double>(sub.toi) * (t1 - t0), 0.0, 1.0);
				out_toi_f64 = exact_toi;
				return spatial::CcdHit{sub.hit, sub.initial_overlap, static_cast<float>(exact_toi), slot_a, slot_b,
					swapped ? sub.sub_b : sub.sub_a, swapped ? sub.sub_a : sub.sub_b,
					sub.contact_point.translated((swapped ? va : vb) * (dt * exact_toi)), swapped ? -sub.normal : sub.normal};
			}
		}
	}
	const spatial::CcdHit hit = spatial::SweptCcd::sweep_body_pair(slot_a, slot_b, core.bodies, core.shapes, dt, bounds_a, bounds_b, max_t);
	out_toi_f64 = static_cast<double>(hit.toi);
	return hit;
}

[[nodiscard]] BOIL_FORCE_INLINE bool is_rec_unbounded(const WorldCore &core, uint32_t slot, const geom::ShapeRecord *rec) noexcept {
	if (rec == nullptr) return false;
	const geom::ShapeKind k = rec->kind;
	return k == geom::ShapeKind::Plane || ((k == geom::ShapeKind::SdfVolume || k == geom::ShapeKind::Scaled || k == geom::ShapeKind::Transformed || k == geom::ShapeKind::OffsetCom) && is_body_shape_unbounded(core, slot));
}

[[nodiscard]] BOIL_FORCE_INLINE double body_bound_radius(const geom::ShapeRecord &rec) noexcept {
	if (rec.kind == geom::ShapeKind::Sphere) return static_cast<double>(rec.primitive.data.sphere.radius);
	const math::SimdVec3 he = rec.local_bounds.half_extents();
	return std::sqrt(static_cast<double>(he.x()) * he.x() + static_cast<double>(he.y()) * he.y() + static_cast<double>(he.z()) * he.z());
}

[[nodiscard]] BOIL_FORCE_INLINE spatial::SpaceBounds fast_swept_bounds(
	const WorldCore &core, uint32_t s, const spatial::SpaceBounds &b0, const geom::ShapeRecord *rec, double dt) noexcept {
	if (!b0.is_valid() || rec == nullptr) return spatial::SpaceBounds::empty();
	const math::SimdDVec3 av = core.bodies.angular_velocities()[s], lv = core.bodies.linear_velocities()[s];
	if (rec->kind == geom::ShapeKind::Sphere || av.length_sq() == 0.0) {
		const math::SimdDVec3 d = lv * dt;
		return spatial::SpaceBounds{b0.center.translated(d * 0.5), b0.half_extents + d.abs() * 0.5};
	}
	return spatial::SweptCcd::compute_swept_bounds(core.bodies.positions()[s], core.bodies.rotations()[s], lv, av, dt, rec->local_bounds);
}

[[nodiscard]] BOIL_FORCE_INLINE bool pair_needs_ccd_rel_vel(const WorldCore &core, uint32_t slot_b, const geom::ShapeRecord *rec_a, const geom::ShapeRecord *rec_b, math::SimdDVec3 vel_a, math::SimdDVec3 vel_b, double dt) noexcept {
	if (core.bodies.motion_types()[slot_b] != static_cast<uint8_t>(matter::MotionType::Dynamic)) return true; // Static & Kinematic obstacles ALWAYS run full CCD.
	const float ra = (rec_a != nullptr && rec_a->inner_radius > 0.0f) ? rec_a->inner_radius : 0.25f;
	const float rb = (rec_b != nullptr && rec_b->inner_radius > 0.0f) ? rec_b->inner_radius : 0.25f;
	return (vel_a - vel_b).length() * dt > 0.35 * std::max(1.0e-4, static_cast<double>(std::min(ra, rb)));
}

void emit_ccd_impact_event(WorldCore &core, uint32_t slot_a, uint32_t slot_b, const spatial::CcdHit &hit, const math::SimdDVec3 &va, const math::SimdDVec3 &vb, MaterialId mat_b, float restitution) noexcept {
	const std::size_t body_count = core.bodies.size(); if (slot_a >= body_count) return;
	const geom::ShapeRecord *rec_a = core.shapes.find(core.bodies.shapes()[slot_a]); if (rec_a == nullptr) return;
	const auto mtypes = core.bodies.motion_types(), dofs = core.bodies.dof_masks();
	const auto inv_masses = core.bodies.inv_masses(); const auto inv_inertias = core.bodies.inv_inertia_diags();
	const auto positions = core.bodies.positions(); const auto rotations = core.bodies.rotations(); const auto ang_vels = core.bodies.angular_velocities();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const bool b_valid = (slot_b < body_count), a_dyn = (mtypes[slot_a] == kDynamic), b_dyn = (b_valid && mtypes[slot_b] == kDynamic);
	const uint8_t dof_a = dofs[slot_a], dof_b = b_valid ? dofs[slot_b] : uint8_t{0u};
	const math::SimdDVec3 n = math::SimdDVec3::from_vec3f(hit.normal).normalized_or(math::SimdDVec3::unit_y());
	const math::SimdDVec3 ra = a_dyn ? (hit.contact_point - positions[slot_a]) : math::SimdDVec3::zero();
	const math::SimdDVec3 rb = b_dyn ? (hit.contact_point - positions[slot_b]) : math::SimdDVec3::zero();
	const math::SimdDVec3 va_pt = va + (a_dyn ? math::SimdDVec3::cross(ang_vels[slot_a], ra) : math::SimdDVec3::zero());
	const math::SimdDVec3 vb_pt = vb + (b_dyn ? math::SimdDVec3::cross(ang_vels[slot_b], rb) : math::SimdDVec3::zero());
	const double v_n = std::max(0.0, math::SimdDVec3::dot(va_pt - vb_pt, n)); if (v_n <= 0.0) return;
	const math::SimdDVec3 rna = a_dyn ? mask_angular_dof(math::SimdDVec3::cross(ra, n), dof_a) : math::SimdDVec3::zero();
	const math::SimdDVec3 rnb = b_dyn ? mask_angular_dof(math::SimdDVec3::cross(rb, n), dof_b) : math::SimdDVec3::zero();
	const double inv_a = a_dyn ? (static_cast<double>(inv_masses[slot_a]) * mask_linear_dof(n, dof_a).length_sq() + math::SimdDVec3::dot(rna, apply_world_inv_inertia_f64(rotations[slot_a], inv_inertias[slot_a], rna, dof_a))) : 0.0;
	const double inv_b = b_dyn ? (static_cast<double>(inv_masses[slot_b]) * mask_linear_dof(n, dof_b).length_sq() + math::SimdDVec3::dot(rnb, apply_world_inv_inertia_f64(rotations[slot_b], inv_inertias[slot_b], rnb, dof_b))) : 0.0;
	const double inv_sum = inv_a + inv_b, m_eff = (inv_sum > 1.0e-12) ? (1.0 / inv_sum) : 0.0;
	const float ke = static_cast<float>(0.5 * m_eff * v_n * v_n);
	if (ke > 0.0f) (void)core.scratch_ccd_impacts.try_push_back(matter::ImpactEvent{hit.contact_point, -hit.normal, static_cast<float>(m_eff * (1.0 + static_cast<double>(restitution)) * v_n), ke, std::max(0.1f, rec_a->inner_radius), slot_a, slot_b, mat_b});
}

[[nodiscard]] bool can_rel_dyn(uint8_t dof, const math::SimdDVec3 &n) noexcept {
	const uint8_t lin = dof & matter::kDofTranslationMask;
	if (lin == matter::kDofTranslationMask) return true;
	if (lin == 0u) return false;
	const double free_sq = mask_linear_dof(n, lin).length_sq();
	return free_sq > 1.0e-12 && std::max(0.0, n.length_sq() - free_sq) <= 1.0e-10;
}

void apply_ccd_linear_response(WorldCore &core, uint32_t slot_a, bool upd_a, uint32_t slot_b, bool upd_b, const math::SimdDVec3 &n_ab, double e, const math::SimdDVec3 &va, const math::SimdDVec3 &vb) noexcept {
	const auto dofs = core.bodies.dof_masks(); const auto inv_masses = core.bodies.inv_masses(); auto lin_vels = core.bodies.linear_velocities();
	const uint8_t dof_a = dofs[slot_a], dof_b = upd_b ? dofs[slot_b] : uint8_t{0u};
	if (core.enable_relativity) {
		const bool a_has = upd_a && inv_masses[slot_a] > 0.0f, b_has = upd_b && inv_masses[slot_b] > 0.0f;
		bool da = a_has && can_rel_dyn(dof_a, n_ab), db = b_has && can_rel_dyn(dof_b, n_ab);
		if (a_has && !b_has && !da && mask_linear_dof(n_ab, dof_a).length_sq() > 1.0e-12) da = true;
		else if (!a_has && b_has && !db && mask_linear_dof(n_ab, dof_b).length_sq() > 1.0e-12) db = true;
		const rigid::RelativisticCollisionResult rel = rigid::resolve_relativistic_pair_collision(va, da ? (1.0 / static_cast<double>(inv_masses[slot_a])) : 0.0, da, vb, db ? (1.0 / static_cast<double>(inv_masses[slot_b])) : 0.0, db, n_ab, e, core.speed_of_light);
		if (rel.resolved) { if (da) lin_vels[slot_a] = mask_linear_dof(rel.new_vel_a, dof_a); if (db) lin_vels[slot_b] = mask_linear_dof(rel.new_vel_b, dof_b); }
		return;
	}
	const double vn = math::SimdDVec3::dot(va - vb, n_ab); if (vn <= 0.0) return;
	const double inv_a = upd_a ? (static_cast<double>(inv_masses[slot_a]) * mask_linear_dof(n_ab, dof_a).length_sq()) : 0.0;
	const double inv_b = upd_b ? (static_cast<double>(inv_masses[slot_b]) * mask_linear_dof(n_ab, dof_b).length_sq()) : 0.0;
	const double inv_sum = inv_a + inv_b;
	if (inv_sum > 1.0e-12) {
		const double j = (1.0 + e) * vn / inv_sum;
		if (upd_a) lin_vels[slot_a] -= mask_linear_dof(n_ab * (j * static_cast<double>(inv_masses[slot_a])), dof_a);
		if (upd_b) lin_vels[slot_b] += mask_linear_dof(n_ab * (j * static_cast<double>(inv_masses[slot_b])), dof_b);
	}
}

void resolve_ccd_pair_hit(WorldCore &core, uint32_t slot_a, uint32_t slot_b, const spatial::CcdHit &hit, double dt, float restitution, const math::SimdDVec3 &va, const math::SimdDVec3 &vb, double safe_t) noexcept {
	const std::size_t body_count = core.bodies.size();
	const auto mtypes = core.bodies.motion_types(), dofs = core.bodies.dof_masks(); auto positions = core.bodies.positions();
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static), kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic), kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);
	const bool b_valid = (slot_b < body_count), b_stat = (!b_valid || mtypes[slot_b] == kStatic);
	const bool a_dyn = (mtypes[slot_a] == kDynamic), a_kin = (mtypes[slot_a] == kKinematic), b_dyn = (b_valid && mtypes[slot_b] == kDynamic);
	const bool high_speed_exact = ((va - vb).length() * dt > 1.0e4);
	if ((b_stat && vb.length_sq() > 0.0) || a_kin || high_speed_exact || core.enable_relativity) {
		if (safe_t > 0.0) positions[slot_a].advance(mask_linear_dof(va * (dt * safe_t), dofs[slot_a]));
		const math::SimdDVec3 n = math::SimdDVec3::from_vec3f(hit.normal).normalized_or(math::SimdDVec3::unit_y());
		const bool upd_b = (high_speed_exact || core.enable_relativity) ? b_dyn : (!a_dyn && a_kin && b_dyn);
		if (a_dyn || upd_b) apply_ccd_linear_response(core, slot_a, a_dyn, slot_b, upd_b, (slot_a == hit.slot_b) ? -n : n, std::clamp(static_cast<double>(restitution), 0.0, 1.0), va, vb);
		return;
	}
	(void)spatial::SweptCcd::resolve_ccd_time_steal(slot_a, hit, core.bodies, dt, 0.25f, restitution, &va, b_stat ? nullptr : &vb);
}

constexpr double kCcdLocalRange = 1.0e6;
struct FastGridView {
	matter::SpacePos origin = matter::SpacePos::origin();
	float gmin_x = 0.0f, gmin_y = 0.0f, gmin_z = 0.0f, gmax_x = 0.0f, gmax_y = 0.0f, gmax_z = 0.0f, inv_cell = 0.0f;
	int gx = 0, gy = 0, gz = 0; uint32_t gxy = 0u;
	std::span<const uint32_t> offsets, items, overflow;
	std::span<const WorldCore::CcdFastEntry> local_fast, far_fast;
	std::span<const geom::LocalBounds> bvh_bounds;
	std::span<const WorldCore::CcdFastHot> hot_fast;
	std::span<const uint8_t> in_fast;
	bool all_nonstatic = false;
};
[[nodiscard]] BOIL_FORCE_INLINE int grid_cidx(float v, float mn, float ic, int g) noexcept { return std::clamp(static_cast<int>(std::floor((v - mn) * ic)), 0, g - 1); }

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 compute_fast_query_ext(
	const spatial::SpaceBounds &bounds_a, const geom::ShapeRecord *rec_a, bool has_ra,
	const math::SimdDVec3 &ang_vel, const math::SimdDVec3 &disp, double dt, const math::SimdDVec3 &s_rc) noexcept {
	math::SimdDVec3 s_he = bounds_a.half_extents;
	if (has_ra && rec_a->kind != geom::ShapeKind::Sphere && ang_vel.length_sq() > 1.0e-12) {
		const math::SimdDVec3 lb_min = math::SimdDVec3::from_vec3f(rec_a->local_bounds.min), lb_max = math::SimdDVec3::from_vec3f(rec_a->local_bounds.max);
		const double r_max = math::SimdDVec3::max(lb_min.abs(), lb_max.abs()).length(), r_cap = r_max + ((lb_min + lb_max) * 0.5).length();
		s_he = math::SimdDVec3::min(s_he + math::SimdDVec3::splat(r_max * std::min(2.0, ang_vel.length() * dt)), math::SimdDVec3::splat(r_cap));
	}
	const double s_mc = std::max({std::abs(s_rc.x()), std::abs(s_rc.y()), std::abs(s_rc.z())});
	const double s_mh = std::max({s_he.x(), s_he.y(), s_he.z()});
	const double s_md = std::max({std::abs(disp.x()), std::abs(disp.y()), std::abs(disp.z())});
	return s_he + math::SimdDVec3::splat(std::max(1.0e-3, (s_mc + s_mh + s_md) * 1.0e-5));
}

struct NoopMoved { void operator()(uint32_t) const noexcept {} };

template <typename Fn, typename MovedFn = NoopMoved>
BOIL_FORCE_INLINE void query_fast_grid(
	const FastGridView &g, uint32_t slot_a, const math::SimdDVec3 &s_rc, const math::SimdDVec3 &disp,
	const math::SimdDVec3 &ext, bool has_ra, double r_a, const double &best_t, float rem_frac, Fn &&on_fi,
	const WorldCore *moved_core = nullptr, std::span<const uint8_t> handled_flags = {}, MovedFn &&on_moved_slot = NoopMoved{}) noexcept {
	constexpr bool kWithMoved = !std::is_same_v<std::decay_t<MovedFn>, NoopMoved>;
	const math::SimdVec3 s_rc_f = s_rc.to_vec3f(), d_f = disp.to_vec3f(), e_f = ext.to_vec3f();
	const float ax = s_rc_f.x(), ay = s_rc_f.y(), az = s_rc_f.z(), adx = d_f.x(), ady = d_f.y(), adz = d_f.z();
	const float ex = e_f.x(), ey = e_f.y(), ez = e_f.z(), r_a_f = static_cast<float>(r_a);
	const float mc_a_f = std::max({std::abs(ax), std::abs(ay), std::abs(az), std::abs(adx), std::abs(ady), std::abs(adz)});
	const int steps = std::clamp(static_cast<int>(std::ceil(std::max({std::abs(adx), std::abs(ady), std::abs(adz)}) * g.inv_cell)), 1, 32);
	auto sphere_reject = [&](float cx, float cy, float cz, float dx, float dy, float dz, float rb, float mcb) noexcept -> bool {
		const float px = ax - cx, py = ay - cy, pz = az - cz, vx = adx - dx, vy = ady - dy, vz = adz - dz, vv = vx * vx + vy * vy + vz * vz;
		const float bt_f = std::min(1.0f, static_cast<float>(best_t) + 1.0e-6f);
		const float ts = (vv > 1.0e-12f) ? std::clamp(-(px * vx + py * vy + pz * vz) / vv, 0.0f, bt_f) : 0.0f;
		const float qx = px + vx * ts, qy = py + vy * ts, qz = pz + vz * ts, r_sum = r_a_f + rb + 0.06f + 2.5e-5f * (mc_a_f + mcb);
		return qx * qx + qy * qy + qz * qz > r_sum * r_sum;
	};
	auto reject_hot = [&](uint32_t fi, const geom::LocalBounds &box) noexcept {
		const WorldCore::CcdFastHot &h = g.hot_fast[fi];
		if (h.slot == slot_a) return true;
		if constexpr (kWithMoved) {
			const uint8_t hf = (h.slot < handled_flags.size()) ? handled_flags[h.slot] : uint8_t{0u};
			if (hf == 3u) return true; // Registered in scratch_ccd_moved at live position; skip stale cell.
			if (hf == 2u) return !box.overlaps(g.bvh_bounds[fi]);
			return has_ra && sphere_reject(h.cx, h.cy, h.cz, h.dx * rem_frac, h.dy * rem_frac, h.dz * rem_frac, h.r, h.mc);
		} else {
			return has_ra && sphere_reject(h.cx, h.cy, h.cz, h.dx, h.dy, h.dz, h.r, h.mc);
		}
	};
	uint32_t seen[64], n_seen = 0u;
	uint32_t seen_m[kWithMoved ? 64u : 1u], n_seen_m = 0u;
	const bool check_moved = kWithMoved && moved_core != nullptr && !moved_core->scratch_ccd_moved_head.empty() && !moved_core->scratch_ccd_moved.empty();
	auto emit_moved = [&](uint32_t ei, const geom::LocalBounds &box) noexcept {
		if constexpr (kWithMoved) {
			const auto &me = moved_core->scratch_ccd_moved[ei];
			if (me.slot == slot_a || (me.lb.is_valid() && !box.overlaps(me.lb))) return;
			if (has_ra && me.has_hot && sphere_reject(me.cx, me.cy, me.cz, me.dx * rem_frac, me.dy * rem_frac, me.dz * rem_frac, me.r, me.mc)) return;
			for (uint32_t k = 0u; k < n_seen_m; ++k) if (seen_m[k] == me.slot) return;
			if (n_seen_m < 64u) seen_m[n_seen_m++] = me.slot;
			on_moved_slot(me.slot);
		}
	};
	for (int st = 0; st < steps; ++st) {
		const double t0_d = static_cast<double>(st) / static_cast<double>(steps);
		if (t0_d > best_t) break;
		const float t0 = static_cast<float>(t0_d), t1 = static_cast<float>(st + 1) / static_cast<float>(steps);
		const float p0x = ax + adx * t0, p1x = ax + adx * t1, bx0 = std::min(p0x, p1x) - ex, bx1 = std::max(p0x, p1x) + ex;
		const float p0y = ay + ady * t0, p1y = ay + ady * t1, by0 = std::min(p0y, p1y) - ey, by1 = std::max(p0y, p1y) + ey;
		const float p0z = az + adz * t0, p1z = az + adz * t1, bz0 = std::min(p0z, p1z) - ez, bz1 = std::max(p0z, p1z) + ez;
		if (bx1 < g.gmin_x || bx0 > g.gmax_x || by1 < g.gmin_y || by0 > g.gmax_y || bz1 < g.gmin_z || bz0 > g.gmax_z) continue;
		const geom::LocalBounds sub_box{math::SimdVec3(bx0, by0, bz0), math::SimdVec3(bx1, by1, bz1)};
		const int ix0 = grid_cidx(bx0, g.gmin_x, g.inv_cell, g.gx), ix1 = grid_cidx(bx1, g.gmin_x, g.inv_cell, g.gx);
		const int iy0 = grid_cidx(by0, g.gmin_y, g.inv_cell, g.gy), iy1 = grid_cidx(by1, g.gmin_y, g.inv_cell, g.gy);
		const int iz0 = grid_cidx(bz0, g.gmin_z, g.inv_cell, g.gz), iz1 = grid_cidx(bz1, g.gmin_z, g.inv_cell, g.gz);
		for (int z = iz0; z <= iz1; ++z) for (int y = iy0; y <= iy1; ++y) {
			const uint32_t row = static_cast<uint32_t>(z) * g.gxy + static_cast<uint32_t>(y * g.gx);
			for (int x = ix0; x <= ix1; ++x) {
				const uint32_t ci = row + static_cast<uint32_t>(x);
				for (uint32_t j = g.offsets[ci], je = g.offsets[ci + 1u]; j < je; ++j) {
					const uint32_t fi = g.items[j];
					if (reject_hot(fi, sub_box)) continue;
					bool dup = false; for (uint32_t k = 0u; k < n_seen; ++k) if (seen[k] == fi) { dup = true; break; }
					if (dup) continue;
					if (n_seen < 64u) seen[n_seen++] = fi;
					on_fi(fi);
				}
				if constexpr (kWithMoved) if (check_moved) for (uint32_t ni = moved_core->scratch_ccd_moved_head[ci]; ni != kInvalidIndex; ni = moved_core->scratch_ccd_moved_nodes[ni].next) emit_moved(moved_core->scratch_ccd_moved_nodes[ni].entry, sub_box);
			}
		}
	}
	const geom::LocalBounds full_box{math::SimdVec3(std::min(ax, ax + adx) - ex, std::min(ay, ay + ady) - ey, std::min(az, az + adz) - ez), math::SimdVec3(std::max(ax, ax + adx) + ex, std::max(ay, ay + ady) + ey, std::max(az, az + adz) + ez)};
	for (const uint32_t fi : g.overflow) if (!reject_hot(fi, full_box)) on_fi(fi);
	if constexpr (kWithMoved) if (check_moved) for (const uint32_t ei : moved_core->scratch_ccd_moved_overflow.span()) emit_moved(ei, full_box);
}

void register_ccd_moved(WorldCore &core, uint32_t mb, double dt_sub, const FastGridView *fg, bool bounds_already_live = false) noexcept {
	if (mb >= core.bodies.size()) return;
	const spatial::SpaceBounds b_live = (bounds_already_live && mb < core.scratch_bounds.size()) ? core.scratch_bounds[mb] : compute_body_space_bounds(core, mb);
	if (!bounds_already_live && mb < core.scratch_bounds.size()) core.scratch_bounds[mb] = b_live;
	const geom::ShapeRecord *rec = core.shapes.find(core.bodies.shapes()[mb]);
	const spatial::SpaceBounds sw = fast_swept_bounds(core, mb, b_live, rec, dt_sub);
	WorldCore::CcdMovedEntry me{}; me.slot = mb; me.swept = sw;
	if (fg != nullptr && !is_rec_unbounded(core, mb, rec) && sw.is_valid()) {
		const math::SimdDVec3 rc = sw.center - fg->origin;
		const double mc = std::max({std::abs(rc.x()), std::abs(rc.y()), std::abs(rc.z())}), mh = std::max({sw.half_extents.x(), sw.half_extents.y(), sw.half_extents.z()});
		if (mc <= kCcdLocalRange && mh <= kCcdLocalRange) {
			const math::SimdDVec3 ext = sw.half_extents + math::SimdDVec3::splat(std::max(1.0e-3, (mc + mh) * 1.0e-5));
			me.lb = geom::LocalBounds{(rc - ext).to_vec3f(), (rc + ext).to_vec3f()};
			if (me.lb.is_valid() && rec != nullptr && rec->local_bounds.is_valid()) {
				const math::SimdDVec3 sc = b_live.center - fg->origin, dv = core.bodies.linear_velocities()[mb] * dt_sub;
				me.cx = static_cast<float>(sc.x()); me.cy = static_cast<float>(sc.y()); me.cz = static_cast<float>(sc.z());
				me.dx = static_cast<float>(dv.x()); me.dy = static_cast<float>(dv.y()); me.dz = static_cast<float>(dv.z());
				me.r = static_cast<float>(body_bound_radius(*rec));
				me.mc = static_cast<float>(std::max({std::abs(sc.x()), std::abs(sc.y()), std::abs(sc.z()), std::abs(dv.x()), std::abs(dv.y()), std::abs(dv.z())}));
				me.has_hot = true;
			}
		}
	}
	const uint32_t ei = static_cast<uint32_t>(core.scratch_ccd_moved.size());
	if (core.scratch_ccd_moved.try_push_back(me) != ErrorCode::Ok || fg == nullptr || core.scratch_ccd_moved_head.empty()) return;
	const geom::LocalBounds &lb = me.lb;
	if (lb.is_valid() && lb.min.x() >= fg->gmin_x && lb.max.x() <= fg->gmax_x && lb.min.y() >= fg->gmin_y && lb.max.y() <= fg->gmax_y && lb.min.z() >= fg->gmin_z && lb.max.z() <= fg->gmax_z) {
		const int x0 = grid_cidx(lb.min.x(), fg->gmin_x, fg->inv_cell, fg->gx), x1 = grid_cidx(lb.max.x(), fg->gmin_x, fg->inv_cell, fg->gx), y0 = grid_cidx(lb.min.y(), fg->gmin_y, fg->inv_cell, fg->gy), y1 = grid_cidx(lb.max.y(), fg->gmin_y, fg->inv_cell, fg->gy), z0 = grid_cidx(lb.min.z(), fg->gmin_z, fg->inv_cell, fg->gz), z1 = grid_cidx(lb.max.z(), fg->gmin_z, fg->inv_cell, fg->gz);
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
			if (ok) { if (mb < core.scratch_ccd_handled.size()) core.scratch_ccd_handled[mb] = 3u; return; }
		}
	}
	if (core.scratch_ccd_moved_overflow.try_push_back(ei) == ErrorCode::Ok && mb < core.scratch_ccd_handled.size()) core.scratch_ccd_handled[mb] = 3u;
}

void advance_remaining_continuous_ccd(
	WorldCore &core, uint32_t slot_a, double rem_dt, double dt_sub, uint32_t max_bounces,
	std::span<const spatial::SpaceBounds> cached_bounds, bool have_cached_bounds,
	std::span<uint8_t> ccd_handled, const FastGridView *fast_grid, uint32_t initial_ignore_slot = kInvalidIndex,
	bool *out_any_hit = nullptr) noexcept {
	const std::size_t body_count = core.bodies.size();
	if (slot_a >= body_count || rem_dt <= 1.0e-6) return;
	const auto mtypes = core.bodies.motion_types();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic), kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);
	const bool a_dyn = (mtypes[slot_a] == kDynamic), a_kin = (mtypes[slot_a] == kKinematic);
	if (!a_dyn && !a_kin) return;
	const auto layers = core.bodies.layers(); const auto masks = core.bodies.masks();
	const auto materials = core.bodies.materials(); const auto shapes = core.bodies.shapes(); const auto dofs = core.bodies.dof_masks();
	const auto ang_vels = core.bodies.angular_velocities();
	auto lin_vels = core.bodies.linear_velocities(); auto positions = core.bodies.positions();
	const uint8_t dof_a = dofs[slot_a];
	const geom::ShapeRecord *rec_a = core.shapes.find(shapes[slot_a]);
	const bool has_ra = (rec_a != nullptr && rec_a->local_bounds.is_valid() && !is_rec_unbounded(core, slot_a, rec_a));
	const double r_a = has_ra ? body_bound_radius(*rec_a) : 0.0;
	const CollisionMask bit_a = (layers[slot_a] < 64u) ? (1ull << layers[slot_a]) : 0ull;
	const bool use_fg = (fast_grid != nullptr && fast_grid->all_nonstatic);
	uint32_t skip_slot = initial_ignore_slot;
	for (uint32_t bounce = 0u; bounce <= max_bounces && rem_dt > 1.0e-6; ++bounce) {
		const math::SimdDVec3 v_cur = mask_linear_dof(lin_vels[slot_a], dof_a), disp = v_cur * rem_dt;
		if (disp.length() <= 1.0e-6) break;
		const spatial::SpaceBounds bounds_a = compute_body_space_bounds(core, slot_a);
		if (!bounds_a.is_valid()) { positions[slot_a].advance(disp); break; }
		spatial::QueryFilter filter{masks[slot_a], core.bodies.handle_at_slot(slot_a), !a_kin, !use_fg, !a_kin && !use_fg};
		spatial::CcdHit hit{}; double best_t = 1.0, q_max = 1.0, best_toi_f64 = 1.0;
		auto test_b = [&](uint32_t slot_b, double &io_max_t) noexcept {
			if (slot_b == slot_a || slot_b == skip_slot || slot_b >= body_count || (a_kin && mtypes[slot_b] != kDynamic)) return;
			const CollisionMask bit_b = (layers[slot_b] < 64u) ? (1ull << layers[slot_b]) : 0ull;
			if ((masks[slot_a] & bit_b) == 0ull || (masks[slot_b] & bit_a) == 0ull) return;
			const math::SimdDVec3 vb = lin_vels[slot_b]; const geom::ShapeRecord *rec_b = core.shapes.find(shapes[slot_b]);
			if (!pair_needs_ccd_rel_vel(core, slot_b, rec_a, rec_b, v_cur, vb, rem_dt)) return;
			const spatial::SpaceBounds bounds_b = have_cached_bounds ? cached_bounds[slot_b] : compute_body_space_bounds(core, slot_b);
			if (has_ra && rec_b != nullptr && rec_b->local_bounds.is_valid() && bounds_b.is_valid() && !is_rec_unbounded(core, slot_b, rec_b)) {
				const math::SimdDVec3 dp = bounds_a.center - bounds_b.center, dv = (v_cur - vb) * rem_dt;
				const double vv = dv.length_sq(), t_star = (vv > 1.0e-18) ? std::clamp(-math::SimdDVec3::dot(dp, dv) / vv, 0.0, best_t) : 0.0;
				const double r_sum = r_a + body_bound_radius(*rec_b) + 0.05;
				if ((dp + dv * t_star).length_sq() > r_sum * r_sum) return;
			}
			double cand_toi_f64 = 1.0;
			const spatial::CcdHit cand = sweep_pair_high_prec(core, slot_a, slot_b, rem_dt, bounds_a, bounds_b, best_t, cand_toi_f64);
			if (cand.hit && (!hit.hit || cand_toi_f64 < best_toi_f64 || (cand_toi_f64 == best_toi_f64 && slot_b < hit.slot_b))) {
				hit = cand; best_toi_f64 = cand_toi_f64; best_t = std::min(best_t, std::min(1.0, cand_toi_f64 + 1.0e-12)); io_max_t = std::min(io_max_t, best_t);
			}
		};
		if (filter.include_static || filter.include_dynamic || filter.include_kinematic) {
			core.broadphase.query_swept_aabb(bounds_a, disp, filter, q_max, [&](uint32_t slot_b, double &io_max_t) noexcept {
				if (use_fg && slot_b < fast_grid->in_fast.size() && fast_grid->in_fast[slot_b] != 0u) return;
				test_b(slot_b, io_max_t);
			});
		}
		bool checked_moved_in_grid = false;
		const spatial::SpaceBounds swept_a = (use_fg || !core.scratch_ccd_moved.empty()) ? fast_swept_bounds(core, slot_a, bounds_a, rec_a, rem_dt) : spatial::SpaceBounds::empty();
		if (use_fg && swept_a.is_valid()) {
			const math::SimdDVec3 rc = swept_a.center - fast_grid->origin;
			const double mc = std::max({std::abs(rc.x()), std::abs(rc.y()), std::abs(rc.z())}), mh = std::max({swept_a.half_extents.x(), swept_a.half_extents.y(), swept_a.half_extents.z()});
			if (mc <= 2.0 * kCcdLocalRange && mh <= 2.0 * kCcdLocalRange) {
				const math::SimdDVec3 s_rc = bounds_a.center - fast_grid->origin, ext = compute_fast_query_ext(bounds_a, rec_a, has_ra, ang_vels[slot_a], disp, rem_dt, s_rc);
				checked_moved_in_grid = !core.scratch_ccd_moved_head.empty();
				const float rem_frac = (dt_sub > 1.0e-12) ? static_cast<float>(rem_dt / dt_sub) : 1.0f;
				query_fast_grid(*fast_grid, slot_a, s_rc, disp, ext, has_ra, r_a, best_t, rem_frac, [&](uint32_t fi) noexcept { test_b(fast_grid->hot_fast[fi].slot, q_max); }, checked_moved_in_grid ? &core : nullptr, ccd_handled, [&](uint32_t mb) noexcept { test_b(mb, q_max); });
			} else if (mc - mh <= 2.0 * kCcdLocalRange) { for (const auto &fe : fast_grid->local_fast) if (fe.slot != slot_a && (fe.unbounded || swept_a.overlaps(fe.swept))) test_b(fe.slot, q_max); }
			for (const auto &fe : fast_grid->far_fast) if (fe.slot != slot_a && (fe.unbounded || swept_a.overlaps(fe.swept))) test_b(fe.slot, q_max);
		}
		if (!checked_moved_in_grid) for (const auto &me : core.scratch_ccd_moved.span()) if (me.slot != slot_a && me.slot != skip_slot && (!me.swept.is_valid() || !swept_a.is_valid() || swept_a.overlaps(me.swept))) test_b(me.slot, q_max);
		if (!hit.hit) { positions[slot_a].advance(disp); break; }
		if (out_any_hit != nullptr) *out_any_hit = true;
		const uint32_t slot_b = hit.slot_b; const bool b_dyn = (slot_b < body_count && mtypes[slot_b] == kDynamic);
		const math::SimdDVec3 vb = (slot_b < body_count) ? lin_vels[slot_b] : math::SimdDVec3::zero(), n = math::SimdDVec3::from_vec3f(hit.normal).normalized_or(math::SimdDVec3::unit_y());
		const double safe_t = compute_safe_toi_f64(hit.initial_overlap, best_toi_f64, math::SimdDVec3::dot(v_cur - vb, n), rem_dt);
		const MaterialId mat_b = (slot_b < body_count) ? materials[slot_b] : kDefaultMaterialId;
		const matter::CombinedMaterial mat = core.materials.combine(materials[slot_a], mat_b);
		if (bounce == max_bounces) {
			if (safe_t > 0.0) positions[slot_a].advance(mask_linear_dof(v_cur * (rem_dt * safe_t), dof_a));
			emit_ccd_impact_event(core, slot_a, slot_b, hit, v_cur, vb, mat_b, 0.0f);
			if (a_dyn) { apply_ccd_linear_response(core, slot_a, true, slot_b, b_dyn, (slot_a == hit.slot_b) ? -n : n, 0.0, v_cur, vb); if (b_dyn && slot_b < ccd_handled.size() && ccd_handled[slot_b] >= 2u) register_ccd_moved(core, slot_b, dt_sub, fast_grid, have_cached_bounds); }
			else if (a_kin) positions[slot_a].advance(mask_linear_dof(v_cur * (rem_dt * (1.0 - safe_t)), dof_a));
			break;
		}
		emit_ccd_impact_event(core, slot_a, slot_b, hit, v_cur, vb, mat_b, mat.restitution);
		resolve_ccd_pair_hit(core, slot_a, slot_b, hit, rem_dt, mat.restitution, v_cur, vb, safe_t);
		if (b_dyn && slot_b < ccd_handled.size()) {
			const bool was_unhandled = (ccd_handled[slot_b] < 2u);
			if (was_unhandled) { if (safe_t > 0.0) positions[slot_b].advance(mask_linear_dof(vb * (rem_dt * safe_t), dofs[slot_b])); ccd_handled[slot_b] = 2u; }
			register_ccd_moved(core, slot_b, dt_sub, fast_grid, !was_unhandled && have_cached_bounds);
		}
		if (safe_t <= 1.0e-4) {
			if (a_dyn) { const math::SimdDVec3 v_post = mask_linear_dof(lin_vels[slot_a], dof_a); const double vn_rem = math::SimdDVec3::dot(v_post - vb, n); if (vn_rem > 0.0) lin_vels[slot_a] = mask_linear_dof(v_post - n * vn_rem, dof_a); }
			skip_slot = slot_b; continue;
		}
		skip_slot = slot_b; rem_dt *= (1.0 - safe_t);
	}
	if (have_cached_bounds) core.scratch_bounds[slot_a] = compute_body_space_bounds(core, slot_a);
}

void refresh_cached_bounds(WorldCore &core) noexcept {
	const std::size_t body_count = core.bodies.size();
	if (core.scratch_bounds.try_resize(body_count) != ErrorCode::Ok) return;
	auto fill_range = [&](uint32_t begin, uint32_t end) noexcept { for (uint32_t s = begin; s < end; ++s) core.scratch_bounds[s] = compute_body_space_bounds(core, s); };
	if (body_count >= 512u) core.scheduler.parallel_for(static_cast<uint32_t>(body_count), 128u, fill_range, (core.step_allow_all_cores && body_count >= 1024u) ? substrate::JobTier::All : substrate::JobTier::Performance);
	else fill_range(0u, static_cast<uint32_t>(body_count));
}
} // namespace

void apply_ccd_and_positions(WorldCore &core, double dt_sub) noexcept {
	const std::size_t body_count = core.bodies.size();
	core.scratch_ccd_slots.clear(); core.scratch_ccd_impacts.clear();
	const auto active_slots = core.bodies.active_slots();
	for (const uint32_t slot : active_slots) if (spatial::SweptCcd::needs_ccd(core.bodies, core.shapes, slot, dt_sub)) (void)core.scratch_ccd_slots.try_push_back(slot);
	if (core.scratch_ccd_slots.empty()) { if (!core.scratch_ccd_handled.empty()) std::fill(core.scratch_ccd_handled.begin(), core.scratch_ccd_handled.end(), uint8_t{0u}); commit_staged_positions(core, {}); return; }
	const uint32_t ccd_count = static_cast<uint32_t>(core.scratch_ccd_slots.size());
	if (core.scratch_ccd_handled.try_resize(body_count, 0u) != ErrorCode::Ok || core.scratch_ccd_hits.try_resize(ccd_count) != ErrorCode::Ok ||
	    core.scratch_ccd_hit_tois.try_resize(ccd_count, 1.0) != ErrorCode::Ok || core.scratch_ccd_in_fast.try_resize(body_count, 0u) != ErrorCode::Ok) { commit_staged_positions(core, {}); return; }
	auto hit_tois_f64 = core.scratch_ccd_hit_tois.span(); auto in_fast = core.scratch_ccd_in_fast.span();
	std::fill(hit_tois_f64.begin(), hit_tois_f64.end(), 1.0); std::fill(in_fast.begin(), in_fast.end(), uint8_t{0u}); std::fill(core.scratch_ccd_handled.begin(), core.scratch_ccd_handled.end(), uint8_t{0u});
	for (const uint32_t slot_a : core.scratch_ccd_slots.span()) core.scratch_ccd_handled[slot_a] = 1u;
	refresh_cached_bounds(core);
	const auto cached_bounds = core.scratch_bounds.span(); const bool have_cached_bounds = (cached_bounds.size() == body_count);
	const auto lin_vels = core.bodies.linear_velocities(), ang_vels = core.bodies.angular_velocities();
	const auto shapes = core.bodies.shapes(); const auto layers = core.bodies.layers(); const auto masks = core.bodies.masks(); const auto materials = core.bodies.materials();
	const auto mtypes = core.bodies.motion_types(), dofs = core.bodies.dof_masks(); auto positions = core.bodies.positions();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic), kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic), kStatic = static_cast<uint8_t>(matter::MotionType::Static);
	core.scratch_ccd_local_fast.clear(); core.scratch_ccd_bvh_bounds.clear(); core.scratch_ccd_far_fast.clear(); core.scratch_ccd_hot.clear();
	matter::SpacePos fast_origin = matter::SpacePos::origin();
	const bool include_all_active_in_fast = (ccd_count >= 64u && active_slots.size() >= core.bodies.nonstatic_count());
	bool have_fast_origin = false; double max_slow_disp = 0.0; uint32_t nonstatic_in_fast = 0u;
	const auto pack_fast_entry = [&](uint32_t s, WorldCore::CcdFastEntry &fe, geom::LocalBounds &lb, WorldCore::CcdFastHot &fh) noexcept -> int {
		const spatial::SpaceBounds b0 = have_cached_bounds ? cached_bounds[s] : compute_body_space_bounds(core, s);
		const geom::ShapeRecord *rec = core.shapes.find(shapes[s]);
		const spatial::SpaceBounds sw = fast_swept_bounds(core, s, b0, rec, dt_sub); if (!sw.is_valid()) return 0;
		const math::SimdDVec3 dv = lin_vels[s] * dt_sub; const bool unb = is_rec_unbounded(core, s, rec);
		fe = WorldCore::CcdFastEntry{s, dv.x(), dv.y(), dv.z(), unb ? 0.0 : body_bound_radius(*rec), unb, sw};
		if (!unb) {
			if (!have_fast_origin) { fast_origin = sw.center; have_fast_origin = true; }
			const math::SimdDVec3 rc = sw.center - fast_origin;
			const double mc = std::max({std::abs(rc.x()), std::abs(rc.y()), std::abs(rc.z())}), mh = std::max({sw.half_extents.x(), sw.half_extents.y(), sw.half_extents.z()});
			if (mc <= kCcdLocalRange && mh <= kCcdLocalRange) {
				const math::SimdDVec3 ext = sw.half_extents + math::SimdDVec3::splat(std::max(1.0e-3, (mc + mh) * 1.0e-5));
				lb = geom::LocalBounds{(rc - ext).to_vec3f(), (rc + ext).to_vec3f()};
				if (lb.is_valid()) {
					const math::SimdDVec3 sc_rel = b0.center - fast_origin;
					const float mc_f = static_cast<float>(std::max({std::abs(sc_rel.x()), std::abs(sc_rel.y()), std::abs(sc_rel.z()), std::abs(dv.x()), std::abs(dv.y()), std::abs(dv.z())}));
					fh = WorldCore::CcdFastHot{static_cast<float>(sc_rel.x()), static_cast<float>(sc_rel.y()), static_cast<float>(sc_rel.z()), static_cast<float>(dv.x()), static_cast<float>(dv.y()), static_cast<float>(dv.z()), static_cast<float>(fe.bound_r), mc_f, s};
					return 1;
				}
			}
		}
		return 2;
	};
	const auto register_moving = [&](uint32_t s) noexcept {
		const double disp_len = lin_vels[s].length() * dt_sub;
		if (!include_all_active_in_fast || mtypes[s] == kStatic) { if (disp_len <= 0.0) return; if (disp_len <= 0.25) { if (disp_len > max_slow_disp) max_slow_disp = disp_len; return; } }
		WorldCore::CcdFastEntry fe{}; geom::LocalBounds lb{}; WorldCore::CcdFastHot fh{};
		const int kind = pack_fast_entry(s, fe, lb, fh);
		if (kind == 1 && core.scratch_ccd_local_fast.try_push_back(fe) == ErrorCode::Ok) {
			if (core.scratch_ccd_bvh_bounds.try_push_back(lb) == ErrorCode::Ok) {
				if (core.scratch_ccd_hot.try_push_back(fh) == ErrorCode::Ok) { in_fast[s] = 1u; if (mtypes[s] != kStatic) ++nonstatic_in_fast; return; }
				core.scratch_ccd_bvh_bounds.pop_back();
			}
			core.scratch_ccd_local_fast.pop_back();
		}
		if (kind != 0 && core.scratch_ccd_far_fast.try_push_back(fe) == ErrorCode::Ok) { in_fast[s] = 1u; if (mtypes[s] != kStatic) ++nonstatic_in_fast; }
	};
	double sx = 0.0, sy = 0.0, sz = 0.0, sx2 = 0.0, sy2 = 0.0, sz2 = 0.0, sum_ext = 0.0;
	float minx = 0.0f, miny = 0.0f, minz = 0.0f, maxx = 0.0f, maxy = 0.0f, maxz = 0.0f; bool have_stats = false;
	const auto acc_stat = [&](const geom::LocalBounds &lb, bool first) noexcept {
		const double cx = 0.5 * static_cast<double>(lb.min.x() + lb.max.x()), cy = 0.5 * static_cast<double>(lb.min.y() + lb.max.y()), cz = 0.5 * static_cast<double>(lb.min.z() + lb.max.z());
		sx += cx; sy += cy; sz += cz; sx2 += cx * cx; sy2 += cy * cy; sz2 += cz * cz;
		sum_ext += static_cast<double>((lb.max.x() - lb.min.x()) + (lb.max.y() - lb.min.y()) + (lb.max.z() - lb.min.z()));
		if (first) { minx = lb.min.x(); miny = lb.min.y(); minz = lb.min.z(); maxx = lb.max.x(); maxy = lb.max.y(); maxz = lb.max.z(); }
		else { minx = std::min(minx, lb.min.x()); miny = std::min(miny, lb.min.y()); minz = std::min(minz, lb.min.z()); maxx = std::max(maxx, lb.max.x()); maxy = std::max(maxy, lb.max.y()); maxz = std::max(maxz, lb.max.z()); }
	};
	const std::size_t ac = active_slots.size();
	if (include_all_active_in_fast && ac >= 512u && core.scratch_ccd_local_fast.try_resize(ac) == ErrorCode::Ok && core.scratch_ccd_bvh_bounds.try_resize(ac) == ErrorCode::Ok && core.scratch_ccd_hot.try_resize(ac) == ErrorCode::Ok) {
		for (const uint32_t s : active_slots) { const spatial::SpaceBounds b0 = have_cached_bounds ? cached_bounds[s] : compute_body_space_bounds(core, s); if (b0.is_valid()) { fast_origin = b0.center; have_fast_origin = true; break; } }
	}
	if (include_all_active_in_fast && ac >= 512u && have_fast_origin) {
		auto local_buf = core.scratch_ccd_local_fast.span(); auto bvh_buf = core.scratch_ccd_bvh_bounds.span(); auto hot_buf = core.scratch_ccd_hot.span();
		const auto all_tier = core.step_allow_all_cores ? substrate::JobTier::All : substrate::JobTier::Performance;
		core.scheduler.parallel_for(static_cast<uint32_t>(ac), 64u, [&](uint32_t begin, uint32_t end) noexcept {
			for (uint32_t i = begin; i < end; ++i) {
				const uint32_t s = active_slots[i];
				if (mtypes[s] == kStatic && lin_vels[s].length() * dt_sub <= 0.25) { local_buf[i].slot = kInvalidIndex; continue; }
				const int kind = pack_fast_entry(s, local_buf[i], bvh_buf[i], hot_buf[i]);
				if (kind == 0) local_buf[i].slot = kInvalidIndex;
				else if (kind == 2) hot_buf[i].slot = kInvalidIndex;
			}
		}, all_tier);
		std::size_t write = 0u;
		for (std::size_t i = 0u; i < ac; ++i) {
			const WorldCore::CcdFastEntry fe = local_buf[i];
			if (fe.slot == kInvalidIndex) {
				const uint32_t s = active_slots[i];
				if (mtypes[s] == kStatic) { const double dl = lin_vels[s].length() * dt_sub; if (dl <= 0.25 && dl > max_slow_disp) max_slow_disp = dl; }
				continue;
			}
			if (hot_buf[i].slot == kInvalidIndex) {
				if (core.scratch_ccd_far_fast.try_push_back(fe) == ErrorCode::Ok) { in_fast[fe.slot] = 1u; if (mtypes[fe.slot] != kStatic) ++nonstatic_in_fast; }
				continue;
			}
			const geom::LocalBounds lb = bvh_buf[i];
			if (write != i) { local_buf[write] = fe; bvh_buf[write] = lb; hot_buf[write] = hot_buf[i]; }
			in_fast[fe.slot] = 1u; if (mtypes[fe.slot] != kStatic) ++nonstatic_in_fast;
			acc_stat(lb, write == 0u); ++write;
		}
		(void)core.scratch_ccd_local_fast.try_resize(write); (void)core.scratch_ccd_bvh_bounds.try_resize(write); (void)core.scratch_ccd_hot.try_resize(write);
		have_stats = (write > 0u);
	} else {
		core.scratch_ccd_local_fast.clear(); core.scratch_ccd_bvh_bounds.clear(); core.scratch_ccd_hot.clear();
		for (const uint32_t s : active_slots) register_moving(s);
	}
	const std::size_t pre_att_local = core.scratch_ccd_bvh_bounds.size();
	for (const FrameBodyAttach &att : core.frame_attachments.span()) {
		const uint32_t s = core.bodies.slot_of(att.body);
		if (s != kInvalidIndex && mtypes[s] == kStatic && core.bodies.active_flags()[s] == 0u) register_moving(s);
	}
	if (core.scratch_ccd_bvh_bounds.size() != pre_att_local) have_stats = false;
	const auto local_fast = core.scratch_ccd_local_fast.span(), far_fast = core.scratch_ccd_far_fast.span();
	const auto bvh_bounds = core.scratch_ccd_bvh_bounds.span(); const auto hot_fast = core.scratch_ccd_hot.span();
	core.scratch_ccd_grid_overflow.clear(); bool use_fast_grid = false;
	float gmin_x = 0.0f, gmin_y = 0.0f, gmin_z = 0.0f, gmax_x = 0.0f, gmax_y = 0.0f, gmax_z = 0.0f, inv_cell = 0.0f;
	int gx = 0, gy = 0, gz = 0; uint32_t gxy = 0u;
	if (local_fast.size() >= 128u) {
		const double inv_n = 1.0 / static_cast<double>(bvh_bounds.size());
		if (!have_stats) {
			sx = sy = sz = sx2 = sy2 = sz2 = sum_ext = 0.0;
			for (std::size_t i = 0u; i < bvh_bounds.size(); ++i) acc_stat(bvh_bounds[i], i == 0u);
		}
		// Clamp grid domain to 3-sigma core so a few far-flying outliers never blow up cell size for the dense cluster.
		const double mx = sx * inv_n, my = sy * inv_n, mz = sz * inv_n;
		const float avg_he = std::max(0.25f, static_cast<float>(sum_ext / (6.0 * static_cast<double>(bvh_bounds.size()))));
		const float rx = std::max(avg_he * 4.0f, static_cast<float>(3.0 * std::sqrt(std::max(0.0, sx2 * inv_n - mx * mx))) + avg_he * 2.0f);
		const float ry = std::max(avg_he * 4.0f, static_cast<float>(3.0 * std::sqrt(std::max(0.0, sy2 * inv_n - my * my))) + avg_he * 2.0f);
		const float rz = std::max(avg_he * 4.0f, static_cast<float>(3.0 * std::sqrt(std::max(0.0, sz2 * inv_n - mz * mz))) + avg_he * 2.0f);
		minx = std::max(minx, static_cast<float>(mx) - rx); maxx = std::min(maxx, static_cast<float>(mx) + rx);
		miny = std::max(miny, static_cast<float>(my) - ry); maxy = std::min(maxy, static_cast<float>(my) + ry);
		minz = std::max(minz, static_cast<float>(mz) - rz); maxz = std::min(maxz, static_cast<float>(mz) + rz);
		const float span_x = maxx - minx, span_y = maxy - miny, span_z = maxz - minz, span_max = std::max({span_x, span_y, span_z});
		if (std::isfinite(span_max) && span_max > 1.0e-3f && span_max <= 2.0e6f) {
			const float cell = std::max(span_max / 24.0f, std::max(avg_he * 2.0f, 0.25f));
			inv_cell = 1.0f / cell; gmin_x = minx; gmin_y = miny; gmin_z = minz; gmax_x = maxx; gmax_y = maxy; gmax_z = maxz;
			gx = std::clamp(static_cast<int>(std::ceil(span_x * inv_cell)), 1, 24);
			gy = std::clamp(static_cast<int>(std::ceil(span_y * inv_cell)), 1, 24);
			gz = std::clamp(static_cast<int>(std::ceil(span_z * inv_cell)), 1, 24);
			gxy = static_cast<uint32_t>(gx * gy); const uint32_t total_cells = gxy * static_cast<uint32_t>(gz);
			if (total_cells <= 13824u && core.scratch_ccd_grid_counts.try_resize(total_cells, 0u) == ErrorCode::Ok &&
			    core.scratch_ccd_grid_offsets.try_resize(total_cells + 1u, 0u) == ErrorCode::Ok) {
				auto g_cnt = core.scratch_ccd_grid_counts.span(); auto g_off = core.scratch_ccd_grid_offsets.span();
				std::fill(g_cnt.begin(), g_cnt.end(), 0u); bool ok = true;
				auto for_each_lb_cell = [&](const geom::LocalBounds &lb, auto &&fn) noexcept {
					if (lb.min.x() < gmin_x || lb.max.x() > gmax_x || lb.min.y() < gmin_y || lb.max.y() > gmax_y || lb.min.z() < gmin_z || lb.max.z() > gmax_z) return false;
					const int x0 = grid_cidx(lb.min.x(), gmin_x, inv_cell, gx), x1 = grid_cidx(lb.max.x(), gmin_x, inv_cell, gx);
					const int y0 = grid_cidx(lb.min.y(), gmin_y, inv_cell, gy), y1 = grid_cidx(lb.max.y(), gmin_y, inv_cell, gy);
					const int z0 = grid_cidx(lb.min.z(), gmin_z, inv_cell, gz), z1 = grid_cidx(lb.max.z(), gmin_z, inv_cell, gz);
					if ((x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 64) return false;
					for (int z = z0; z <= z1; ++z) for (int y = y0; y <= y1; ++y) { const uint32_t row = static_cast<uint32_t>(z) * gxy + static_cast<uint32_t>(y * gx); for (int x = x0; x <= x1; ++x) fn(row + static_cast<uint32_t>(x)); }
					return true;
				};
				for (uint32_t fi = 0u; fi < static_cast<uint32_t>(bvh_bounds.size()); ++fi) {
					if (!for_each_lb_cell(bvh_bounds[fi], [&](uint32_t c) noexcept { ++g_cnt[c]; }) && core.scratch_ccd_grid_overflow.try_push_back(fi) != ErrorCode::Ok) { ok = false; break; }
				}
				uint64_t total_refs = 0ull; g_off[0] = 0u;
				for (uint32_t c = 0u; ok && c < total_cells; ++c) { const uint32_t cnt = g_cnt[c]; g_cnt[c] = static_cast<uint32_t>(total_refs); total_refs += cnt; g_off[c + 1u] = static_cast<uint32_t>(total_refs); }
				if (ok && total_refs <= 262144ull && core.scratch_ccd_grid_items.try_resize(static_cast<std::size_t>(total_refs)) == ErrorCode::Ok) {
					auto g_items = core.scratch_ccd_grid_items.span();
					for (uint32_t fi = 0u; fi < static_cast<uint32_t>(bvh_bounds.size()); ++fi) (void)for_each_lb_cell(bvh_bounds[fi], [&](uint32_t c) noexcept { g_items[g_cnt[c]++] = fi; });
					use_fast_grid = true;
				}
			}
		}
	}
	const bool have_fast_bvh = !use_fast_grid && (local_fast.size() >= 16u) && core.scratch_ccd_bvh.build_fast_dynamic(bvh_bounds, core.scratch_ccd_bvh_scratch).ok();
	const auto g_offsets = core.scratch_ccd_grid_offsets.span(), g_items = core.scratch_ccd_grid_items.span(), g_overflow = core.scratch_ccd_grid_overflow.span();
	const bool all_nonstatic_in_fast = (nonstatic_in_fast == core.broadphase.dynamic_body_count() && nonstatic_in_fast == core.bodies.nonstatic_count());
	const FastGridView fast_grid_view{fast_origin, gmin_x, gmin_y, gmin_z, gmax_x, gmax_y, gmax_z, inv_cell, gx, gy, gz, gxy, g_offsets, g_items, g_overflow, local_fast, far_fast, bvh_bounds, hot_fast, in_fast, all_nonstatic_in_fast};
	const FastGridView *fg_ptr = (all_nonstatic_in_fast && use_fast_grid) ? &fast_grid_view : nullptr;
	auto sweep_range = [&](uint32_t begin, uint32_t end) noexcept {
		for (uint32_t idx = begin; idx < end; ++idx) {
			const uint32_t slot_a = core.scratch_ccd_slots[idx];
			spatial::CcdHit best{};
			const spatial::SpaceBounds bounds_a = have_cached_bounds ? cached_bounds[slot_a] : compute_body_space_bounds(core, slot_a);
			if (!bounds_a.is_valid()) { core.scratch_ccd_hits[idx] = best; continue; }
			const bool a_kin = (mtypes[slot_a] == kKinematic), bp_dyn = !all_nonstatic_in_fast;
			const math::SimdDVec3 disp = lin_vels[slot_a] * dt_sub;
			const CollisionMask bit_a = (layers[slot_a] < 64u) ? (1ull << layers[slot_a]) : 0ull;
			spatial::QueryFilter filter{masks[slot_a], core.bodies.handle_at_slot(slot_a), !a_kin, bp_dyn, !a_kin && bp_dyn};
			const geom::ShapeRecord *rec_a = core.shapes.find(shapes[slot_a]);
			const bool has_ra = (rec_a != nullptr && rec_a->local_bounds.is_valid() && !is_rec_unbounded(core, slot_a, rec_a));
			const double r_a = has_ra ? body_bound_radius(*rec_a) : 0.0;
			double best_t = 1.0, query_max_t = 1.0, best_toi_f64 = 1.0;
			auto test_candidate = [&](uint32_t slot_b, double &io_max_t, bool sphere_ok) noexcept {
				if (slot_b == slot_a || slot_b >= body_count || (a_kin && mtypes[slot_b] != kDynamic)) return;
				const CollisionMask bit_b = (layers[slot_b] < 64u) ? (1ull << layers[slot_b]) : 0ull;
				if ((masks[slot_a] & bit_b) == 0ull || (masks[slot_b] & bit_a) == 0ull) return;
				const math::SimdDVec3 vb = lin_vels[slot_b];
				const geom::ShapeRecord *rec_b = core.shapes.find(shapes[slot_b]);
				if (!pair_needs_ccd_rel_vel(core, slot_b, rec_a, rec_b, lin_vels[slot_a], vb, dt_sub)) return;
				const spatial::SpaceBounds bounds_b = have_cached_bounds ? cached_bounds[slot_b] : compute_body_space_bounds(core, slot_b);
				if (!sphere_ok && has_ra && rec_b != nullptr && rec_b->local_bounds.is_valid() && bounds_b.is_valid() && !is_rec_unbounded(core, slot_b, rec_b)) {
					const math::SimdDVec3 dp = bounds_a.center - bounds_b.center, dv = (lin_vels[slot_a] - vb) * dt_sub;
					const double vv = dv.length_sq(), t_star = (vv > 1.0e-18) ? std::clamp(-math::SimdDVec3::dot(dp, dv) / vv, 0.0, best_t) : 0.0;
					const double r_sum = r_a + body_bound_radius(*rec_b) + 0.05;
					if ((dp + dv * t_star).length_sq() > r_sum * r_sum) return;
				}
				double cand_toi_f64 = 1.0;
				const spatial::CcdHit hit = sweep_pair_high_prec(core, slot_a, slot_b, dt_sub, bounds_a, bounds_b, best_t, cand_toi_f64);
				if (hit.hit && (!best.hit || cand_toi_f64 < best_toi_f64 || (cand_toi_f64 == best_toi_f64 && slot_b < best.slot_b))) {
					best = hit; best_toi_f64 = cand_toi_f64;
					best_t = std::min(best_t, std::min(1.0, cand_toi_f64 + 1.0e-12));
					io_max_t = std::min(io_max_t, best_t);
				}
			};
			if (filter.include_static || filter.include_dynamic || filter.include_kinematic) {
				spatial::SpaceBounds bp_start = bounds_a;
				if (max_slow_disp > 0.0) bp_start.half_extents += math::SimdDVec3::splat(max_slow_disp);
				core.broadphase.query_swept_aabb(bp_start, disp, filter, query_max_t,
					[&](uint32_t slot_b, double &io_max_t) noexcept {
						if (slot_b < body_count && in_fast[slot_b] != 0u) return;
						test_candidate(slot_b, io_max_t, false);
					});
			}
			if (!local_fast.empty() || !far_fast.empty()) {
				const spatial::SpaceBounds swept_a = fast_swept_bounds(core, slot_a, bounds_a, rec_a, dt_sub);
				if (swept_a.is_valid()) {
					const double da_x = disp.x(), da_y = disp.y(), da_z = disp.z();
					auto test_fast = [&](const WorldCore::CcdFastEntry &fe) noexcept {
						if (fe.slot == slot_a || (!fe.unbounded && !swept_a.overlaps(fe.swept))) return;
						if (has_ra && !fe.unbounded && have_cached_bounds) {
							const math::SimdDVec3 dp = bounds_a.center - cached_bounds[fe.slot].center;
							const double px = dp.x(), py = dp.y(), pz = dp.z();
							const double vx = da_x - fe.d_x, vy = da_y - fe.d_y, vz = da_z - fe.d_z, vv = vx * vx + vy * vy + vz * vz;
							const double t_star = (vv > 1.0e-18) ? std::clamp(-(px * vx + py * vy + pz * vz) / vv, 0.0, best_t) : 0.0;
							const double cx = px + vx * t_star, cy = py + vy * t_star, cz = pz + vz * t_star, r_sum = r_a + fe.bound_r + 0.05;
							if (cx * cx + cy * cy + cz * cz > r_sum * r_sum) return;
						}
						test_candidate(fe.slot, query_max_t, has_ra && !fe.unbounded && have_cached_bounds);
					};
					if (!local_fast.empty()) {
						const math::SimdDVec3 rc = swept_a.center - fast_origin;
						const double mc = std::max({std::abs(rc.x()), std::abs(rc.y()), std::abs(rc.z())});
						const double mh = std::max({swept_a.half_extents.x(), swept_a.half_extents.y(), swept_a.half_extents.z()});
						if ((use_fast_grid || have_fast_bvh) && mc <= 2.0 * kCcdLocalRange && mh <= 2.0 * kCcdLocalRange) {
							const math::SimdDVec3 s_rc = bounds_a.center - fast_origin;
							const math::SimdDVec3 ext = compute_fast_query_ext(bounds_a, rec_a, has_ra, ang_vels[slot_a], disp, dt_sub, s_rc);
							if (use_fast_grid) {
								query_fast_grid(fast_grid_view, slot_a, s_rc, disp, ext, has_ra, r_a, best_t, 1.0f, [&](uint32_t fi) noexcept {
									test_fast(local_fast[fi]);
								});
							} else {
								float local_max_t = static_cast<float>(best_t * (1.0 + 1.0e-5) + 1.0e-5);
								core.scratch_ccd_bvh.query_swept_aabb((s_rc - ext).to_vec3f(), (s_rc + ext).to_vec3f(), disp.to_vec3f(), local_max_t,
									[&](uint32_t fi, float &io_local_t) noexcept {
										const double prev_t = best_t; test_fast(local_fast[fi]);
										if (best_t < prev_t) io_local_t = std::min(io_local_t, static_cast<float>(best_t * (1.0 + 1.0e-5) + 1.0e-5));
									});
							}
						} else if (mc - mh <= 2.0 * kCcdLocalRange) {
							for (const WorldCore::CcdFastEntry &fe : local_fast) test_fast(fe);
						}
					}
					for (const WorldCore::CcdFastEntry &fe : far_fast) test_fast(fe);
				}
			}
			core.scratch_ccd_hits[idx] = best; hit_tois_f64[idx] = best_toi_f64;
		}
	};

	if (ccd_count >= 16u) core.scheduler.parallel_for(ccd_count, (core.step_allow_all_cores && ccd_count >= 512u) ? 32u : 16u, sweep_range, (core.step_allow_all_cores && ccd_count >= 128u) ? substrate::JobTier::All : substrate::JobTier::Performance);
	else sweep_range(0u, ccd_count);

	if (core.scratch_ccd_swept_vels.try_resize(ccd_count) != ErrorCode::Ok ||
	    core.scratch_ccd_candidates.try_resize(body_count, kInvalidIndex) != ErrorCode::Ok ||
	    core.scratch_ccd_hit_order.try_resize(ccd_count) != ErrorCode::Ok) { commit_staged_positions(core, core.scratch_ccd_handled.span()); return; }
	auto swept_vels = core.scratch_ccd_swept_vels.span(); auto slot_to_ccd = core.scratch_ccd_candidates.span();
	std::fill(slot_to_ccd.begin(), slot_to_ccd.end(), kInvalidIndex);
	auto hit_order = core.scratch_ccd_hit_order.span(); uint32_t hit_count = 0u;
	for (uint32_t idx = 0u; idx < ccd_count; ++idx) {
		const uint32_t slot = core.scratch_ccd_slots[idx]; swept_vels[idx] = lin_vels[slot]; slot_to_ccd[slot] = idx;
		if (core.scratch_ccd_hits[idx].hit) hit_order[hit_count++] = idx;
	}
	const auto active_hits = hit_order.subspan(0u, hit_count);
	// Deterministic earliest-TOI ordering, tie-broken canonically by (min(a,b), max(a,b), a).
	std::sort(active_hits.begin(), active_hits.end(), [&](uint32_t ia, uint32_t ib) noexcept {
		if (hit_tois_f64[ia] != hit_tois_f64[ib]) return hit_tois_f64[ia] < hit_tois_f64[ib];
		const spatial::CcdHit &ha = core.scratch_ccd_hits[ia], &hb = core.scratch_ccd_hits[ib];
		const uint32_t sa = core.scratch_ccd_slots[ia], sb = core.scratch_ccd_slots[ib];
		const uint32_t min_a = std::min(sa, ha.slot_b), min_b = std::min(sb, hb.slot_b);
		if (min_a != min_b) return min_a < min_b;
		const uint32_t max_a = std::max(sa, ha.slot_b), max_b = std::max(sb, hb.slot_b);
		return (max_a != max_b) ? (max_a < max_b) : (sa < sb);
	});
	auto handled = core.scratch_ccd_handled.span();
	const auto has_delta = core.scratch_has_pos_delta.span(); const auto pos_deltas = core.scratch_pos_deltas.span();
	auto is_frame_attached_kin = [&](uint32_t s) noexcept {
		if (mtypes[s] != kKinematic || core.frame_attachments.empty()) return false;
		const BodyHandle h = core.bodies.handle_at_slot(s);
		for (const FrameBodyAttach &att : core.frame_attachments.span()) if (att.body == h && core.frames.is_alive(att.frame)) return true;
		return false;
	};
	auto advance_unhit = [&](uint32_t idx, uint32_t slot_a) noexcept {
		if (!is_frame_attached_kin(slot_a)) {
			positions[slot_a].advance((mtypes[slot_a] == kDynamic && slot_a < has_delta.size() && has_delta[slot_a] != 0u)
				? pos_deltas[slot_a] : mask_linear_dof(swept_vels[idx] * dt_sub, dofs[slot_a]));
		}
		handled[slot_a] = 2u;
	};
	core.scratch_ccd_moved.clear(); core.scratch_ccd_moved_nodes.clear(); core.scratch_ccd_moved_overflow.clear();
	if (fg_ptr != nullptr && hit_count > 0u && core.scratch_ccd_moved_head.try_resize(fg_ptr->gxy * static_cast<uint32_t>(fg_ptr->gz), kInvalidIndex) == ErrorCode::Ok) std::fill(core.scratch_ccd_moved_head.begin(), core.scratch_ccd_moved_head.end(), kInvalidIndex);
	else core.scratch_ccd_moved_head.clear();
	for (const uint32_t idx : active_hits) {
		const uint32_t slot_a = core.scratch_ccd_slots[idx]; if (handled[slot_a] >= 2u) continue;
		const spatial::CcdHit &best = core.scratch_ccd_hits[idx];
		const bool a_dyn = (mtypes[slot_a] == kDynamic), a_kin = (mtypes[slot_a] == kKinematic), a_frame_kin = is_frame_attached_kin(slot_a);
		if (core.shapes.find(shapes[slot_a]) == nullptr) { advance_unhit(idx, slot_a); continue; }
		const uint32_t slot_b = best.slot_b; const bool b_valid = (slot_b < body_count);
		if (b_valid && handled[slot_b] >= 2u) {
			handled[slot_a] = 2u; bool resweep_hit = false;
			if (!a_frame_kin) advance_remaining_continuous_ccd(core, slot_a, dt_sub, dt_sub, 3u, cached_bounds, have_cached_bounds, handled, fg_ptr, kInvalidIndex, &resweep_hit);
			if (resweep_hit && (a_dyn || (a_kin && !a_frame_kin))) register_ccd_moved(core, slot_a, dt_sub, fg_ptr, have_cached_bounds);
			continue;
		}
		const bool b_dyn = (b_valid && mtypes[slot_b] == kDynamic);
		const uint32_t other_ccd = (b_valid && slot_b < slot_to_ccd.size()) ? slot_to_ccd[slot_b] : kInvalidIndex;
		const math::SimdDVec3 v_a = swept_vels[idx], v_b = b_valid ? ((other_ccd != kInvalidIndex) ? swept_vels[other_ccd] : lin_vels[slot_b]) : math::SimdDVec3::zero();
		const MaterialId mat_b = b_valid ? materials[slot_b] : kDefaultMaterialId;
		const matter::CombinedMaterial mat = core.materials.combine(materials[slot_a], mat_b);
		const math::SimdDVec3 n = math::SimdDVec3::from_vec3f(best.normal).normalized_or(math::SimdDVec3::unit_y());
		const double safe_toi_a = compute_safe_toi_f64(best.initial_overlap, hit_tois_f64[idx], math::SimdDVec3::dot(v_a - v_b, n), dt_sub, 0.25f);
		emit_ccd_impact_event(core, slot_a, slot_b, best, v_a, v_b, mat_b, mat.restitution);
		resolve_ccd_pair_hit(core, slot_a, slot_b, best, dt_sub, mat.restitution, v_a, v_b, safe_toi_a);
		const bool b_updated = (b_dyn && handled[slot_b] < 2u);
		if (b_updated) { if (safe_toi_a > 0.0) positions[slot_b].advance(mask_linear_dof(v_b * (dt_sub * safe_toi_a), dofs[slot_b])); handled[slot_b] = 2u; if (have_cached_bounds) core.scratch_bounds[slot_b] = compute_body_space_bounds(core, slot_b); }
		handled[slot_a] = 2u; if (have_cached_bounds) core.scratch_bounds[slot_a] = compute_body_space_bounds(core, slot_a);
		const double rem_dt = (1.0 - safe_toi_a) * dt_sub;
		if (b_updated) { if (rem_dt > 1.0e-6) advance_remaining_continuous_ccd(core, slot_b, rem_dt, dt_sub, (other_ccd != kInvalidIndex) ? 3u : 1u, cached_bounds, have_cached_bounds, handled, fg_ptr, slot_a); register_ccd_moved(core, slot_b, dt_sub, fg_ptr, have_cached_bounds); }
		if (a_dyn || (a_kin && !a_frame_kin)) { if (rem_dt > 1.0e-6) advance_remaining_continuous_ccd(core, slot_a, rem_dt, dt_sub, 3u, cached_bounds, have_cached_bounds, handled, fg_ptr, slot_b); register_ccd_moved(core, slot_a, dt_sub, fg_ptr, have_cached_bounds); }
	}
	for (uint32_t idx = 0u; idx < ccd_count; ++idx) { const uint32_t slot_a = core.scratch_ccd_slots[idx]; if (handled[slot_a] < 2u) advance_unhit(idx, slot_a); }
	commit_staged_positions(core, handled);
}

} // namespace boil::world

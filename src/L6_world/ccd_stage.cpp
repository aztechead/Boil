// Boil Physics Engine — Layer 6 Post-Solve Swept CCD & Position Commit Stage
// SPDX-License-Identifier: MIT

#include "L6_world/ccd_stage.hpp"

#include "L4_spatial/swept_ccd.hpp"
#include "L5_domains/rigid/relativistic_contact.hpp"

#include <algorithm>
#include <cmath>

namespace boil::world {

namespace {

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_linear_dof(math::SimdDVec3 v, uint8_t dof) noexcept {
	return math::SimdDVec3((dof & matter::kDofTx) ? v.x() : 0.0, (dof & matter::kDofTy) ? v.y() : 0.0, (dof & matter::kDofTz) ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_angular_dof(math::SimdDVec3 v, uint8_t dof) noexcept {
	return math::SimdDVec3((dof & matter::kDofRx) ? v.x() : 0.0, (dof & matter::kDofRy) ? v.y() : 0.0, (dof & matter::kDofRz) ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 apply_world_inv_inertia_f64(
	const math::DQuat &rot, const math::SimdVec3 &inv_i, math::SimdDVec3 w, uint8_t dof) noexcept {
	const math::SimdDVec3 loc = rot.inv_rotate(mask_angular_dof(w, dof));
	return mask_angular_dof(rot.rotate(math::SimdDVec3(
		loc.x() * static_cast<double>(inv_i.x()),
		loc.y() * static_cast<double>(inv_i.y()),
		loc.z() * static_cast<double>(inv_i.z()))), dof);
}

void commit_staged_positions(WorldCore &core, std::span<const uint8_t> skip_flags) noexcept {
	const auto active_slots = core.bodies.active_slots();
	const auto mtypes = core.bodies.motion_types();
	const auto has_delta = core.scratch_has_pos_delta.span();
	const auto pos_deltas = core.scratch_pos_deltas.span();
	auto positions = core.bodies.positions();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	for (const uint32_t slot : active_slots) {
		if (slot < skip_flags.size() && skip_flags[slot] != 0u) continue;
		if (slot < has_delta.size() && has_delta[slot] != 0u && mtypes[slot] == kDynamic) {
			positions[slot].advance(pos_deltas[slot]);
		}
	}
}

[[nodiscard]] BOIL_FORCE_INLINE double compute_safe_toi_f64(
	bool initial_overlap, double toi_f64, double sweep_vn, double dt, float linear_slop_fraction = 0.25f) noexcept {
	if (initial_overlap) return 0.0;
	double safe_toi = std::clamp(toi_f64, 0.0, 1.0);
	if (sweep_vn > 1.0e-12 && dt > 0.0) {
		const double travel = sweep_vn * dt;
		const double slop = std::max(1.5e-3, 1.0e-3 * std::clamp(static_cast<double>(linear_slop_fraction), 0.0, 1.0));
		safe_toi = std::max(0.0, safe_toi - std::min(slop, 0.05 * travel) / travel);
	}
	return safe_toi;
}

[[nodiscard]] bool is_single_convex_primitive(geom::ShapeKind k) noexcept {
	return k == geom::ShapeKind::Sphere || k == geom::ShapeKind::Box ||
	       k == geom::ShapeKind::Capsule || k == geom::ShapeKind::TaperedCapsule ||
	       k == geom::ShapeKind::Cylinder || k == geom::ShapeKind::TaperedCylinder ||
	       k == geom::ShapeKind::Triangle;
}

[[nodiscard]] bool ray_slab_f64_ccd(
	const math::SimdDVec3 &orig, const math::SimdDVec3 &dir,
	const math::SimdDVec3 &bmin, const math::SimdDVec3 &bmax,
	double max_t, double &out_enter, double &out_exit) noexcept {
	double t0 = 0.0, t1 = max_t;
	for (uint32_t i = 0u; i < 3u; ++i) {
		const double d = dir[i], o = orig[i], lo = bmin[i], hi = bmax[i];
		if (std::abs(d) <= 1.0e-30) {
			if (o < lo || o > hi) return false;
			continue;
		}
		double ta = (lo - o) / d, tb = (hi - o) / d;
		if (ta > tb) std::swap(ta, tb);
		t0 = std::max(t0, ta);
		t1 = std::min(t1, tb);
		if (t0 > t1) return false;
	}
	out_enter = t0;
	out_exit = t1;
	return true;
}

/// High-precision FP64-windowed swept CCD pair test: for extreme speeds (e.g. 0.99c ~= 5,000 km/frame)
/// narrows the relative displacement in FP64 down to a ~32 m local window before calling SweptCcd,
/// eliminating FP32 origin/TOI quantization loss across megameter frames at interstellar coordinates.
[[nodiscard]] spatial::CcdHit sweep_pair_high_prec(
	const WorldCore &core, uint32_t slot_a, uint32_t slot_b, double dt,
	const spatial::SpaceBounds &bounds_a, const spatial::SpaceBounds &bounds_b,
	double max_t, double &out_toi_f64) noexcept {
	const auto lin_vels = core.bodies.linear_velocities();
	const math::SimdDVec3 va = lin_vels[slot_a], vb = lin_vels[slot_b];
	const math::SimdDVec3 rel_disp_ab = (va - vb) * dt;
	const double rel_len = rel_disp_ab.length();
	if (rel_len > 1.0e4 && bounds_a.is_valid() && bounds_b.is_valid() &&
	    !is_body_shape_unbounded(core, slot_a) && !is_body_shape_unbounded(core, slot_b)) {
		const geom::ShapeRecord *rec_a = core.shapes.find(core.bodies.shapes()[slot_a]);
		const geom::ShapeRecord *rec_b = core.shapes.find(core.bodies.shapes()[slot_b]);
		if (rec_a != nullptr && rec_b != nullptr) {
			const bool a_prim = is_single_convex_primitive(rec_a->kind);
			const bool b_prim = is_single_convex_primitive(rec_b->kind);
			if (a_prim || b_prim) {
				const bool swapped = !a_prim;
				const uint32_t sa = swapped ? slot_b : slot_a;
				const uint32_t sb = swapped ? slot_a : slot_b;
				const geom::ShapeRecord *r_sa = swapped ? rec_b : rec_a;
				const spatial::SpaceBounds &b_sa = swapped ? bounds_b : bounds_a;
				const spatial::SpaceBounds &b_sb = swapped ? bounds_a : bounds_b;
				const math::SimdDVec3 disp_rel = swapped ? -rel_disp_ab : rel_disp_ab;
				const math::SimdDVec3 diff_c = b_sb.center - b_sa.center;
				const math::SimdDVec3 diff_he = b_sa.half_extents + b_sb.half_extents + math::SimdDVec3::splat(0.1);
				double t_enter = 0.0, t_exit = 0.0;
				if (!ray_slab_f64_ccd(math::SimdDVec3::zero(), disp_rel, diff_c - diff_he, diff_c + diff_he, max_t, t_enter, t_exit)) {
					out_toi_f64 = 1.0;
					return spatial::CcdHit{};
				}
				const double pad_t = std::min(1.0, 16.0 / rel_len);
				const double t0 = std::max(0.0, t_enter - pad_t);
				const double t1 = std::min(max_t, t_exit + pad_t);
				if (t1 < t0) {
					out_toi_f64 = 1.0;
					return spatial::CcdHit{};
				}
				const matter::SpacePos start_sa = core.bodies.positions()[sa].translated(disp_rel * t0);
				const spatial::CcdHit sub = spatial::SweptCcd::sweep_convex_against_body(
					r_sa->primitive, start_sa, core.bodies.rotations()[sa], disp_rel * (t1 - t0),
					sb, core.bodies, core.shapes, 1.0);
				if (!sub.hit && !sub.initial_overlap) {
					out_toi_f64 = 1.0;
					return spatial::CcdHit{};
				}
				const double exact_toi = std::clamp(t0 + static_cast<double>(sub.toi) * (t1 - t0), 0.0, 1.0);
				out_toi_f64 = exact_toi;
				const math::SimdDVec3 v_sb = swapped ? va : vb;
				return spatial::CcdHit{sub.hit, sub.initial_overlap, static_cast<float>(exact_toi),
					slot_a, slot_b, swapped ? sub.sub_b : sub.sub_a, swapped ? sub.sub_a : sub.sub_b,
					sub.contact_point.translated(v_sb * (dt * exact_toi)), swapped ? -sub.normal : sub.normal};
			}
		}
	}
	const spatial::CcdHit hit = spatial::SweptCcd::sweep_body_pair(
		slot_a, slot_b, core.bodies, core.shapes, dt, bounds_a, bounds_b, max_t);
	out_toi_f64 = static_cast<double>(hit.toi);
	return hit;
}

[[nodiscard]] BOIL_FORCE_INLINE bool pair_needs_ccd_rel_vel(
	const WorldCore &core, uint32_t slot_a, uint32_t slot_b,
	math::SimdDVec3 vel_a, math::SimdDVec3 vel_b, double dt) noexcept {
	const auto mtypes = core.bodies.motion_types();
	if (mtypes[slot_b] != static_cast<uint8_t>(matter::MotionType::Dynamic)) {
		return true; // Static & Kinematic obstacles ALWAYS run full CCD (zero wall/floor tunneling).
	}
	const geom::ShapeRecord *rec_a = core.shapes.find(core.bodies.shapes()[slot_a]);
	const geom::ShapeRecord *rec_b = core.shapes.find(core.bodies.shapes()[slot_b]);
	const float ra = (rec_a != nullptr && rec_a->inner_radius > 0.0f) ? rec_a->inner_radius : 0.25f;
	const float rb = (rec_b != nullptr && rec_b->inner_radius > 0.0f) ? rec_b->inner_radius : 0.25f;
	const double r_min = std::max(1.0e-4, static_cast<double>(std::min(ra, rb)));
	return (vel_a - vel_b).length() * dt > 0.35 * r_min;
}

void emit_ccd_impact_event(
	WorldCore &core,
	uint32_t slot_a,
	uint32_t slot_b,
	const spatial::CcdHit &hit,
	const math::SimdDVec3 &va,
	const math::SimdDVec3 &vb,
	MaterialId mat_b,
	float restitution) noexcept {
	const std::size_t body_count = core.bodies.size();
	if (slot_a >= body_count) return;
	const geom::ShapeRecord *rec_a = core.shapes.find(core.bodies.shapes()[slot_a]);
	if (rec_a == nullptr) return;

	const auto mtypes = core.bodies.motion_types();
	const auto dofs = core.bodies.dof_masks();
	const auto inv_masses = core.bodies.inv_masses();
	const auto inv_inertias = core.bodies.inv_inertia_diags();
	const auto positions = core.bodies.positions();
	const auto rotations = core.bodies.rotations();
	const auto ang_vels = core.bodies.angular_velocities();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	const bool b_valid = (slot_b < body_count);
	const bool a_dyn = (mtypes[slot_a] == kDynamic);
	const bool b_dyn = (b_valid && mtypes[slot_b] == kDynamic);
	const uint8_t dof_a = dofs[slot_a];
	const uint8_t dof_b = b_valid ? dofs[slot_b] : uint8_t{0u};
	const math::SimdDVec3 n = math::SimdDVec3::from_vec3f(hit.normal).normalized_or(math::SimdDVec3::unit_y());
	const math::SimdDVec3 ra = a_dyn ? (hit.contact_point - positions[slot_a]) : math::SimdDVec3::zero();
	const math::SimdDVec3 rb = b_dyn ? (hit.contact_point - positions[slot_b]) : math::SimdDVec3::zero();
	const math::SimdDVec3 va_pt = va + (a_dyn ? math::SimdDVec3::cross(ang_vels[slot_a], ra) : math::SimdDVec3::zero());
	const math::SimdDVec3 vb_pt = vb + (b_dyn ? math::SimdDVec3::cross(ang_vels[slot_b], rb) : math::SimdDVec3::zero());
	const double v_n = std::max(0.0, math::SimdDVec3::dot(va_pt - vb_pt, n));
	if (v_n <= 0.0) return;

	const math::SimdDVec3 rna = a_dyn ? mask_angular_dof(math::SimdDVec3::cross(ra, n), dof_a) : math::SimdDVec3::zero();
	const math::SimdDVec3 rnb = b_dyn ? mask_angular_dof(math::SimdDVec3::cross(rb, n), dof_b) : math::SimdDVec3::zero();
	const double inv_a = a_dyn ? (static_cast<double>(inv_masses[slot_a]) * mask_linear_dof(n, dof_a).length_sq() +
		math::SimdDVec3::dot(rna, apply_world_inv_inertia_f64(rotations[slot_a], inv_inertias[slot_a], rna, dof_a))) : 0.0;
	const double inv_b = b_dyn ? (static_cast<double>(inv_masses[slot_b]) * mask_linear_dof(n, dof_b).length_sq() +
		math::SimdDVec3::dot(rnb, apply_world_inv_inertia_f64(rotations[slot_b], inv_inertias[slot_b], rnb, dof_b))) : 0.0;
	const double inv_sum = inv_a + inv_b;
	const double m_eff = (inv_sum > 1.0e-12) ? (1.0 / inv_sum) : 0.0;
	const float ke = static_cast<float>(0.5 * m_eff * v_n * v_n);
	if (ke > 0.0f) {
		matter::ImpactEvent ev{hit.contact_point, -hit.normal,
			static_cast<float>(m_eff * (1.0 + static_cast<double>(restitution)) * v_n),
			ke, std::max(0.1f, rec_a->inner_radius), slot_a, slot_b, mat_b};
		(void)core.scratch_ccd_impacts.try_push_back(ev);
	}
}

[[nodiscard]] bool can_rel_dyn(uint8_t dof, const math::SimdDVec3 &n) noexcept {
	const uint8_t lin = dof & matter::kDofTranslationMask;
	if (lin == matter::kDofTranslationMask) return true;
	if (lin == 0u) return false;
	const double free_sq = mask_linear_dof(n, lin).length_sq();
	const double locked_sq = std::max(0.0, n.length_sq() - free_sq);
	return free_sq > 1.0e-12 && locked_sq <= 1.0e-10;
}

void apply_ccd_linear_response(
	WorldCore &core,
	uint32_t slot_a, bool upd_a,
	uint32_t slot_b, bool upd_b,
	const math::SimdDVec3 &n_ab,
	double e,
	const math::SimdDVec3 &va,
	const math::SimdDVec3 &vb) noexcept {
	const auto dofs = core.bodies.dof_masks();
	const auto inv_masses = core.bodies.inv_masses();
	auto lin_vels = core.bodies.linear_velocities();
	const uint8_t dof_a = dofs[slot_a];
	const uint8_t dof_b = upd_b ? dofs[slot_b] : uint8_t{0u};

	if (core.enable_relativity) {
		const bool a_has = upd_a && inv_masses[slot_a] > 0.0f;
		const bool b_has = upd_b && inv_masses[slot_b] > 0.0f;
		bool da = a_has && can_rel_dyn(dof_a, n_ab);
		bool db = b_has && can_rel_dyn(dof_b, n_ab);
		if (a_has && !b_has && !da && mask_linear_dof(n_ab, dof_a).length_sq() > 1.0e-12) da = true;
		else if (!a_has && b_has && !db && mask_linear_dof(n_ab, dof_b).length_sq() > 1.0e-12) db = true;
		const rigid::RelativisticCollisionResult rel = rigid::resolve_relativistic_pair_collision(
			va, da ? (1.0 / static_cast<double>(inv_masses[slot_a])) : 0.0, da,
			vb, db ? (1.0 / static_cast<double>(inv_masses[slot_b])) : 0.0, db,
			n_ab, e, core.speed_of_light);
		if (rel.resolved) {
			if (da) lin_vels[slot_a] = mask_linear_dof(rel.new_vel_a, dof_a);
			if (db) lin_vels[slot_b] = mask_linear_dof(rel.new_vel_b, dof_b);
		}
		return;
	}

	const double vn = math::SimdDVec3::dot(va - vb, n_ab);
	if (vn <= 0.0) return;
	const double inv_a = upd_a ? (static_cast<double>(inv_masses[slot_a]) * mask_linear_dof(n_ab, dof_a).length_sq()) : 0.0;
	const double inv_b = upd_b ? (static_cast<double>(inv_masses[slot_b]) * mask_linear_dof(n_ab, dof_b).length_sq()) : 0.0;
	const double inv_sum = inv_a + inv_b;
	if (inv_sum > 1.0e-12) {
		const double j = (1.0 + e) * vn / inv_sum;
		if (upd_a) lin_vels[slot_a] -= mask_linear_dof(n_ab * (j * static_cast<double>(inv_masses[slot_a])), dof_a);
		if (upd_b) lin_vels[slot_b] += mask_linear_dof(n_ab * (j * static_cast<double>(inv_masses[slot_b])), dof_b);
	}
}

void resolve_ccd_pair_hit(
	WorldCore &core,
	uint32_t slot_a,
	uint32_t slot_b,
	const spatial::CcdHit &hit,
	double dt,
	float restitution,
	const math::SimdDVec3 &va,
	const math::SimdDVec3 &vb,
	double safe_t) noexcept {
	const std::size_t body_count = core.bodies.size();
	const auto mtypes = core.bodies.motion_types();
	const auto dofs = core.bodies.dof_masks();
	auto positions = core.bodies.positions();
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static);
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const uint8_t kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);

	const bool b_valid = (slot_b < body_count);
	const bool b_stat = (!b_valid || mtypes[slot_b] == kStatic);
	const bool a_dyn = (mtypes[slot_a] == kDynamic);
	const bool a_kin = (mtypes[slot_a] == kKinematic);
	const bool b_dyn = (b_valid && mtypes[slot_b] == kDynamic);
	const uint8_t dof_a = dofs[slot_a];

	// Frame-attached moving Static walls, Kinematic pistons, extreme-speed FP64 sweeps, and
	// relativistic collisions advance using exact double safe_t.
	const bool high_speed_exact = ((va - vb).length() * dt > 1.0e4);
	if ((b_stat && vb.length_sq() > 0.0) || a_kin || high_speed_exact || core.enable_relativity) {
		if (safe_t > 0.0) {
			positions[slot_a].advance(mask_linear_dof(va * (dt * safe_t), dof_a));
		}
		const math::SimdDVec3 n = math::SimdDVec3::from_vec3f(hit.normal).normalized_or(math::SimdDVec3::unit_y());
		const math::SimdDVec3 n_ab = (slot_a == hit.slot_b) ? -n : n;
		const double e = std::clamp(static_cast<double>(restitution), 0.0, 1.0);
		const bool upd_a = a_dyn;
		const bool upd_b = (high_speed_exact || core.enable_relativity) ? b_dyn : (!a_dyn && a_kin && b_dyn);
		if (upd_a || upd_b) {
			apply_ccd_linear_response(core, slot_a, upd_a, slot_b, upd_b, n_ab, e, va, vb);
		}
		return;
	}

	(void)spatial::SweptCcd::resolve_ccd_time_steal(
		slot_a, hit, core.bodies, dt, 0.25f, restitution, &va, b_stat ? nullptr : &vb);
}

void advance_remaining_continuous_ccd(
	WorldCore &core,
	uint32_t slot_a,
	double rem_dt,
	uint32_t max_bounces,
	std::span<const spatial::SpaceBounds> cached_bounds,
	bool have_cached_bounds,
	std::span<uint8_t> ccd_handled,
	uint32_t initial_ignore_slot = kInvalidIndex) noexcept {
	const std::size_t body_count = core.bodies.size();
	if (slot_a >= body_count || rem_dt <= 1.0e-6) return;
	const auto mtypes = core.bodies.motion_types();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const uint8_t kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);
	const bool a_dyn = (mtypes[slot_a] == kDynamic);
	const bool a_kin = (mtypes[slot_a] == kKinematic);
	if (!a_dyn && !a_kin) return;

	const auto layers = core.bodies.layers();
	const auto masks = core.bodies.masks();
	const auto materials = core.bodies.materials();
	const auto dofs = core.bodies.dof_masks();
	auto lin_vels = core.bodies.linear_velocities();
	auto positions = core.bodies.positions();
	const uint8_t dof_a = dofs[slot_a];
	const CollisionMask bit_a = (layers[slot_a] < 64u) ? (1ull << layers[slot_a]) : 0ull;
	uint32_t skip_slot = initial_ignore_slot;

	for (uint32_t bounce = 0u; bounce <= max_bounces && rem_dt > 1.0e-6; ++bounce) {
		const math::SimdDVec3 v_cur = mask_linear_dof(lin_vels[slot_a], dof_a);
		const double disp_len = v_cur.length() * rem_dt;
		if (disp_len <= 1.0e-6) break;

		const spatial::SpaceBounds bounds_a = compute_body_space_bounds(core, slot_a);
		if (!bounds_a.is_valid()) {
			positions[slot_a].advance(v_cur * rem_dt);
			break;
		}
		spatial::QueryFilter filter{masks[slot_a], core.bodies.handle_at_slot(slot_a), !a_kin, true, !a_kin};
		spatial::CcdHit hit{};
		double best_t = 1.0, q_max = 1.0, best_toi_f64 = 1.0;

		core.broadphase.query_swept_aabb(
			bounds_a, v_cur * rem_dt, filter, q_max,
			[&](uint32_t slot_b, double &io_max_t) noexcept {
				if (slot_b == slot_a || slot_b == skip_slot || slot_b >= body_count) return;
				if (a_kin && mtypes[slot_b] != kDynamic) return;
				const CollisionMask bit_b = (layers[slot_b] < 64u) ? (1ull << layers[slot_b]) : 0ull;
				if ((masks[slot_a] & bit_b) == 0ull || (masks[slot_b] & bit_a) == 0ull) return;
				const math::SimdDVec3 vb = lin_vels[slot_b];
				if (!pair_needs_ccd_rel_vel(core, slot_a, slot_b, v_cur, vb, rem_dt)) return;
				const bool b_stat = (mtypes[slot_b] == static_cast<uint8_t>(matter::MotionType::Static));
				const spatial::SpaceBounds bounds_b = (b_stat && have_cached_bounds)
					? cached_bounds[slot_b] : compute_body_space_bounds(core, slot_b);
				double cand_toi_f64 = 1.0;
				const spatial::CcdHit cand = sweep_pair_high_prec(
					core, slot_a, slot_b, rem_dt, bounds_a, bounds_b, best_t, cand_toi_f64);
				if (cand.hit && (!hit.hit || cand_toi_f64 < best_toi_f64 || (cand_toi_f64 == best_toi_f64 && slot_b < hit.slot_b))) {
					hit = cand;
					best_toi_f64 = cand_toi_f64;
					best_t = std::min(best_t, std::min(1.0, cand_toi_f64 + 1.0e-12));
					io_max_t = std::min(io_max_t, best_t);
				}
			});

		if (!hit.hit) {
			positions[slot_a].advance(v_cur * rem_dt);
			break;
		}

		const uint32_t slot_b = hit.slot_b;
		const bool b_dyn = (slot_b < body_count && mtypes[slot_b] == kDynamic);
		const math::SimdDVec3 vb = (slot_b < body_count) ? lin_vels[slot_b] : math::SimdDVec3::zero();
		const math::SimdDVec3 n = math::SimdDVec3::from_vec3f(hit.normal).normalized_or(math::SimdDVec3::unit_y());
		const double safe_t = compute_safe_toi_f64(hit.initial_overlap, best_toi_f64, math::SimdDVec3::dot(v_cur - vb, n), rem_dt);
		const MaterialId mat_b = (slot_b < body_count) ? materials[slot_b] : kDefaultMaterialId;
		const matter::CombinedMaterial mat = core.materials.combine(materials[slot_a], mat_b);

		if (bounce == max_bounces) {
			if (safe_t > 0.0) positions[slot_a].advance(mask_linear_dof(v_cur * (rem_dt * safe_t), dof_a));
			emit_ccd_impact_event(core, slot_a, slot_b, hit, v_cur, vb, mat_b, 0.0f);
			if (a_dyn) {
				const math::SimdDVec3 n_ab = (slot_a == hit.slot_b) ? -n : n;
				apply_ccd_linear_response(core, slot_a, true, slot_b, b_dyn, n_ab, 0.0, v_cur, vb);
			} else if (a_kin) {
				// Scripted kinematic pistons always complete their full step displacement.
				positions[slot_a].advance(mask_linear_dof(v_cur * (rem_dt * (1.0 - safe_t)), dof_a));
			}
			break;
		}

		emit_ccd_impact_event(core, slot_a, slot_b, hit, v_cur, vb, mat_b, mat.restitution);
		resolve_ccd_pair_hit(core, slot_a, slot_b, hit, rem_dt, mat.restitution, v_cur, vb, safe_t);
		if (b_dyn && slot_b < ccd_handled.size() && ccd_handled[slot_b] < 2u) {
			if (safe_t > 0.0) positions[slot_b].advance(mask_linear_dof(vb * (rem_dt * safe_t), dofs[slot_b]));
			ccd_handled[slot_b] = 2u;
		}
		if (safe_t <= 1.0e-4) {
			// Grazing/touching contact: slide smoothly along tangent plane instead of dead-stopping.
			if (a_dyn) {
				const math::SimdDVec3 v_post = mask_linear_dof(lin_vels[slot_a], dof_a);
				const double vn_rem = math::SimdDVec3::dot(v_post - vb, n);
				if (vn_rem > 0.0) {
					lin_vels[slot_a] = mask_linear_dof(v_post - n * vn_rem, dof_a);
				}
			}
			skip_slot = slot_b;
			continue;
		}
		skip_slot = slot_b;
		rem_dt *= (1.0 - safe_t);
	}
}

struct FastOtherEntry {
	uint32_t slot = kInvalidIndex;
	double min_x = 0.0;
	double max_x = 0.0;
	double prefix_max_x = 0.0;
	double d_x = 0.0, d_y = 0.0, d_z = 0.0;
	double bound_r = 0.0;
	bool unbounded = false;
	spatial::SpaceBounds swept = spatial::SpaceBounds::empty();
};

[[nodiscard]] BOIL_FORCE_INLINE double local_bounding_radius(const geom::LocalBounds &lb) noexcept {
	const double rx = std::max(std::abs(static_cast<double>(lb.min.x())), std::abs(static_cast<double>(lb.max.x())));
	const double ry = std::max(std::abs(static_cast<double>(lb.min.y())), std::abs(static_cast<double>(lb.max.y())));
	const double rz = std::max(std::abs(static_cast<double>(lb.min.z())), std::abs(static_cast<double>(lb.max.z())));
	return std::sqrt(rx * rx + ry * ry + rz * rz);
}

void refresh_cached_bounds(WorldCore &core) noexcept {
	const std::size_t body_count = core.bodies.size();
	if (core.scratch_bounds.try_resize(body_count) != ErrorCode::Ok) return;
	auto fill_range = [&](uint32_t begin, uint32_t end) noexcept {
		for (uint32_t s = begin; s < end; ++s) core.scratch_bounds[s] = compute_body_space_bounds(core, s);
	};
	if (body_count >= 512u) {
		core.scheduler.parallel_for(static_cast<uint32_t>(body_count), 128u, fill_range, substrate::JobTier::Performance);
	} else {
		fill_range(0u, static_cast<uint32_t>(body_count));
	}
}

} // namespace

void apply_ccd_and_positions(WorldCore &core, double dt_sub) noexcept {
	const std::size_t body_count = core.bodies.size();
	core.scratch_ccd_slots.clear();
	core.scratch_ccd_impacts.clear();

	const auto active_slots = core.bodies.active_slots();
	for (const uint32_t slot : active_slots) {
		if (spatial::SweptCcd::needs_ccd(core.bodies, core.shapes, slot, dt_sub)) {
			(void)core.scratch_ccd_slots.try_push_back(slot);
		}
	}
	if (core.scratch_ccd_slots.empty()) {
		if (!core.scratch_ccd_handled.empty()) {
			std::fill(core.scratch_ccd_handled.begin(), core.scratch_ccd_handled.end(), uint8_t{0u});
		}
		commit_staged_positions(core, {});
		return;
	}

	const uint32_t ccd_count = static_cast<uint32_t>(core.scratch_ccd_slots.size());
	core::AlignedBuffer<double> hit_tois_f64;
	if (core.scratch_ccd_handled.try_resize(body_count, 0u) != ErrorCode::Ok ||
	    core.scratch_ccd_hits.try_resize(ccd_count) != ErrorCode::Ok ||
	    hit_tois_f64.try_resize(ccd_count, 1.0) != ErrorCode::Ok) {
		commit_staged_positions(core, {});
		return;
	}
	std::fill(core.scratch_ccd_handled.begin(), core.scratch_ccd_handled.end(), uint8_t{0u});
	for (const uint32_t slot_a : core.scratch_ccd_slots.span()) core.scratch_ccd_handled[slot_a] = 1u;

	refresh_cached_bounds(core);
	const auto cached_bounds = core.scratch_bounds.span();
	const bool have_cached_bounds = (cached_bounds.size() == body_count);

	const auto lin_vels = core.bodies.linear_velocities();
	const auto ang_vels = core.bodies.angular_velocities();
	const auto rotations = core.bodies.rotations();
	const auto shapes = core.bodies.shapes();
	const auto layers = core.bodies.layers();
	const auto masks = core.bodies.masks();
	const auto materials = core.bodies.materials();
	const auto mtypes = core.bodies.motion_types();
	const auto dofs = core.bodies.dof_masks();
	auto positions = core.bodies.positions();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const uint8_t kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);

	// Track top-2 moving speeds (including moving frame-attached Static walls) so swept rays
	// catch oncoming targets, and build an uncapped X-sorted sweep-and-prune list of all fast bodies
	// to catch arbitrary-angle crossing trajectories (e.g. perpendicular 90-deg hypervelocity hits).
	core::AlignedBuffer<FastOtherEntry> fast_others;
	matter::SpacePos fast_origin = matter::SpacePos::origin();
	bool have_fast_origin = false;
	double top1_speed = 0.0, top2_speed = 0.0;
	uint32_t top1_slot = kInvalidIndex;
	const auto register_moving = [&](uint32_t s) noexcept {
		const double spd = lin_vels[s].length();
		if (spd <= 0.0) return;
		if (spd > top1_speed) { top2_speed = top1_speed; top1_speed = spd; top1_slot = s; }
		else if (spd > top2_speed) { top2_speed = spd; }
		if (spd * dt_sub > 0.25) {
			const spatial::SpaceBounds b0 = have_cached_bounds
				? cached_bounds[s] : compute_body_space_bounds(core, s);
			const geom::ShapeRecord *rec = core.shapes.find(shapes[s]);
			const spatial::SpaceBounds sw = (b0.is_valid() && rec != nullptr)
				? spatial::SweptCcd::compute_swept_bounds(
					positions[s], rotations[s], lin_vels[s], ang_vels[s], dt_sub, rec->local_bounds)
				: spatial::SpaceBounds::empty();
			if (sw.is_valid()) {
				if (!have_fast_origin) { fast_origin = sw.center; have_fast_origin = true; }
				const double cx = (sw.center - fast_origin).x(), hx = sw.half_extents.x();
				const double pad_x = std::abs(cx) * 1.0e-12;
				const double min_x = cx - hx - pad_x, max_x = cx + hx + pad_x;
				if (std::isfinite(min_x) && std::isfinite(max_x)) {
					const math::SimdDVec3 dv = lin_vels[s] * dt_sub;
					const bool unb = is_body_shape_unbounded(core, s);
					(void)fast_others.try_push_back(FastOtherEntry{
						s, min_x, max_x, max_x, dv.x(), dv.y(), dv.z(),
						unb ? 0.0 : local_bounding_radius(rec->local_bounds), unb, sw});
				}
			}
		}
	};
	for (const uint32_t s : active_slots) register_moving(s);
	// Also include moving frame-attached Static bodies (which may be outside active_slots).
	for (const FrameBodyAttach &att : core.frame_attachments.span()) {
		const uint32_t s = core.bodies.slot_of(att.body);
		if (s != kInvalidIndex && mtypes[s] == static_cast<uint8_t>(matter::MotionType::Static) &&
		    core.bodies.active_flags()[s] == 0u) {
			register_moving(s);
		}
	}
	std::sort(fast_others.begin(), fast_others.end(), [](const FastOtherEntry &a, const FastOtherEntry &b) noexcept {
		if (a.min_x != b.min_x) return a.min_x < b.min_x;
		return a.slot < b.slot;
	});
	double run_max_x = -1.0e300;
	for (FastOtherEntry &fe : fast_others.span()) {
		if (fe.max_x > run_max_x) run_max_x = fe.max_x;
		fe.prefix_max_x = run_max_x;
	}
	const auto fast_span = fast_others.span();

	auto sweep_range = [&](uint32_t begin, uint32_t end) noexcept {
		for (uint32_t idx = begin; idx < end; ++idx) {
			const uint32_t slot_a = core.scratch_ccd_slots[idx];
			spatial::CcdHit best{};
			const spatial::SpaceBounds bounds_a = have_cached_bounds
				? cached_bounds[slot_a] : compute_body_space_bounds(core, slot_a);
			if (!bounds_a.is_valid()) { core.scratch_ccd_hits[idx] = best; continue; }

			const bool a_kin = (mtypes[slot_a] == kKinematic);
			const math::SimdDVec3 disp = lin_vels[slot_a] * dt_sub;
			const double speed_a = lin_vels[slot_a].length();
			const double max_other_speed = (slot_a == top1_slot) ? top2_speed : top1_speed;
			const double extend = (max_other_speed > 0.0)
				? std::min(1.0 + max_other_speed / std::max(speed_a, 1.0), 2.5) : 1.0;
			const CollisionMask bit_a = (layers[slot_a] < 64u) ? (1ull << layers[slot_a]) : 0ull;
			spatial::QueryFilter filter{masks[slot_a], core.bodies.handle_at_slot(slot_a), !a_kin, true, !a_kin};
			const geom::ShapeRecord *rec_a = core.shapes.find(shapes[slot_a]);
			const bool has_ra = (rec_a != nullptr && rec_a->local_bounds.is_valid() && !is_body_shape_unbounded(core, slot_a));
			const double r_a = has_ra ? local_bounding_radius(rec_a->local_bounds) : 0.0;
			double best_t = 1.0, query_max_t = 1.0, best_toi_f64 = 1.0;

			auto test_candidate = [&](uint32_t slot_b, double &io_max_t) noexcept {
				if (slot_b == slot_a || slot_b >= body_count) return;
				if (a_kin && mtypes[slot_b] != kDynamic) return;
				const CollisionMask bit_b = (layers[slot_b] < 64u) ? (1ull << layers[slot_b]) : 0ull;
				if ((masks[slot_a] & bit_b) == 0ull || (masks[slot_b] & bit_a) == 0ull) return;
				const math::SimdDVec3 vb = lin_vels[slot_b];
				if (!pair_needs_ccd_rel_vel(core, slot_a, slot_b, lin_vels[slot_a], vb, dt_sub)) return;
				if (has_ra && !is_body_shape_unbounded(core, slot_b)) {
					const geom::ShapeRecord *rec_b = core.shapes.find(shapes[slot_b]);
					if (rec_b != nullptr && rec_b->local_bounds.is_valid()) {
						const math::SimdDVec3 dp = positions[slot_a] - positions[slot_b];
						const math::SimdDVec3 dv = (lin_vels[slot_a] - vb) * dt_sub;
						const double vv = dv.length_sq();
						const double t_star = (vv > 1.0e-18) ? std::clamp(-math::SimdDVec3::dot(dp, dv) / vv, 0.0, best_t) : 0.0;
						const double r_sum = r_a + local_bounding_radius(rec_b->local_bounds) + 0.05;
						if ((dp + dv * t_star).length_sq() > r_sum * r_sum) return;
					}
				}
				const spatial::SpaceBounds bounds_b = have_cached_bounds
					? cached_bounds[slot_b] : compute_body_space_bounds(core, slot_b);
				double cand_toi_f64 = 1.0;
				const spatial::CcdHit hit = sweep_pair_high_prec(
					core, slot_a, slot_b, dt_sub, bounds_a, bounds_b, best_t, cand_toi_f64);
				if (hit.hit && (!best.hit || cand_toi_f64 < best_toi_f64 || (cand_toi_f64 == best_toi_f64 && slot_b < best.slot_b))) {
					best = hit;
					best_toi_f64 = cand_toi_f64;
					best_t = std::min(best_t, std::min(1.0, cand_toi_f64 + 1.0e-12));
					io_max_t = std::min(io_max_t, best_t);
				}
			};
			core.broadphase.query_swept_aabb(bounds_a, disp * extend, filter, query_max_t, test_candidate);
			if (fast_span.size() > 1u) {
				const spatial::SpaceBounds swept_a = (rec_a != nullptr)
					? spatial::SweptCcd::compute_swept_bounds(
						positions[slot_a], rotations[slot_a], lin_vels[slot_a], ang_vels[slot_a], dt_sub, rec_a->local_bounds)
					: spatial::SpaceBounds::empty();
				if (swept_a.is_valid() && have_fast_origin) {
					const double ax = (swept_a.center - fast_origin).x();
					const double pad_a = std::abs(ax) * 1.0e-12;
					const double a_min_x = ax - swept_a.half_extents.x() - pad_a;
					const double a_max_x = ax + swept_a.half_extents.x() + pad_a;
					const double da_x = disp.x(), da_y = disp.y(), da_z = disp.z();
					auto it = std::lower_bound(fast_span.begin(), fast_span.end(), a_min_x,
						[](const FastOtherEntry &e, double v) noexcept { return e.prefix_max_x < v; });
					for (; it != fast_span.end(); ++it) {
						const FastOtherEntry &fe = *it;
						if (fe.min_x > a_max_x) break;
						if (fe.max_x < a_min_x || fe.slot == slot_a) continue;
						if (has_ra && !fe.unbounded) {
							// Exact SpacePos pairwise subtraction (zero cancellation even at 2^54 m interstellar offsets).
							const math::SimdDVec3 dp = positions[slot_a] - positions[fe.slot];
							const double px = dp.x(), py = dp.y(), pz = dp.z();
							const double vx = da_x - fe.d_x, vy = da_y - fe.d_y, vz = da_z - fe.d_z;
							const double vv = vx * vx + vy * vy + vz * vz;
							const double t_star = (vv > 1.0e-18) ? std::clamp(-(px * vx + py * vy + pz * vz) / vv, 0.0, best_t) : 0.0;
							const double cx = px + vx * t_star, cy = py + vy * t_star, cz = pz + vz * t_star;
							const double r_sum = r_a + fe.bound_r + 0.05;
							if (cx * cx + cy * cy + cz * cz > r_sum * r_sum) continue;
						}
						if (swept_a.overlaps(fe.swept)) test_candidate(fe.slot, query_max_t);
					}
				}
			}
			core.scratch_ccd_hits[idx] = best;
			hit_tois_f64[idx] = best_toi_f64;
		}
	};

	if (ccd_count >= 16u) core.scheduler.parallel_for(ccd_count, 16u, sweep_range, substrate::JobTier::Performance);
	else sweep_range(0u, ccd_count);

	if (core.scratch_ccd_swept_vels.try_resize(ccd_count) != ErrorCode::Ok ||
	    core.scratch_ccd_candidates.try_resize(body_count, kInvalidIndex) != ErrorCode::Ok) {
		commit_staged_positions(core, core.scratch_ccd_handled.span());
		return;
	}
	auto swept_vels = core.scratch_ccd_swept_vels.span();
	auto slot_to_ccd = core.scratch_ccd_candidates.span();
	std::fill(slot_to_ccd.begin(), slot_to_ccd.end(), kInvalidIndex);
	core::AlignedBuffer<uint32_t> hit_order;
	if (hit_order.try_resize(ccd_count) != ErrorCode::Ok) {
		commit_staged_positions(core, core.scratch_ccd_handled.span());
		return;
	}
	for (uint32_t idx = 0u; idx < ccd_count; ++idx) {
		const uint32_t slot = core.scratch_ccd_slots[idx];
		swept_vels[idx] = lin_vels[slot];
		slot_to_ccd[slot] = idx;
		hit_order[idx] = idx;
	}

	// Deterministic earliest-TOI ordering, tie-broken canonically by (min(a,b), max(a,b), a).
	std::sort(hit_order.begin(), hit_order.end(), [&](uint32_t ia, uint32_t ib) noexcept {
		const spatial::CcdHit &ha = core.scratch_ccd_hits[ia];
		const spatial::CcdHit &hb = core.scratch_ccd_hits[ib];
		if (ha.hit != hb.hit) return ha.hit;
		if (!ha.hit) return core.scratch_ccd_slots[ia] < core.scratch_ccd_slots[ib];
		if (hit_tois_f64[ia] != hit_tois_f64[ib]) return hit_tois_f64[ia] < hit_tois_f64[ib];
		const uint32_t sa = core.scratch_ccd_slots[ia], sb = core.scratch_ccd_slots[ib];
		const uint32_t min_a = std::min(sa, ha.slot_b), min_b = std::min(sb, hb.slot_b);
		if (min_a != min_b) return min_a < min_b;
		const uint32_t max_a = std::max(sa, ha.slot_b), max_b = std::max(sb, hb.slot_b);
		if (max_a != max_b) return max_a < max_b;
		return sa < sb;
	});

	auto handled = core.scratch_ccd_handled.span();
	const auto has_delta = core.scratch_has_pos_delta.span();
	const auto pos_deltas = core.scratch_pos_deltas.span();

	auto is_frame_attached_kin = [&](uint32_t s) noexcept {
		if (mtypes[s] != kKinematic || core.frame_attachments.empty()) return false;
		const BodyHandle h = core.bodies.handle_at_slot(s);
		for (const FrameBodyAttach &att : core.frame_attachments.span()) {
			if (att.body == h && core.frames.is_alive(att.frame)) return true;
		}
		return false;
	};

	for (const uint32_t idx : hit_order.span()) {
		const uint32_t slot_a = core.scratch_ccd_slots[idx];
		if (handled[slot_a] == 2u) continue;
		const spatial::CcdHit &best = core.scratch_ccd_hits[idx];
		const bool a_dyn = (mtypes[slot_a] == kDynamic);
		const bool a_kin = (mtypes[slot_a] == kKinematic);
		const bool a_frame_kin = is_frame_attached_kin(slot_a);
		const uint8_t dof_a = dofs[slot_a];

		const geom::ShapeRecord *rec_a = best.hit ? core.shapes.find(shapes[slot_a]) : nullptr;
		if (!best.hit || rec_a == nullptr) {
			if (!a_frame_kin) {
				const math::SimdDVec3 adv = (a_dyn && slot_a < has_delta.size() && has_delta[slot_a] != 0u)
					? pos_deltas[slot_a] : mask_linear_dof(swept_vels[idx] * dt_sub, dof_a);
				positions[slot_a].advance(adv);
			}
			handled[slot_a] = 2u;
			continue;
		}

		const uint32_t slot_b = best.slot_b;
		const bool b_valid = (slot_b < body_count);
		// If slot_b already moved/bounced from an earlier TOI hit, re-sweep slot_a against live state.
		if (b_valid && handled[slot_b] == 2u) {
			handled[slot_a] = 2u;
			if (!a_frame_kin) {
				advance_remaining_continuous_ccd(
					core, slot_a, dt_sub, 3u, cached_bounds, have_cached_bounds, handled);
			}
			continue;
		}

		const bool b_dyn = (b_valid && mtypes[slot_b] == kDynamic);
		const uint32_t other_ccd = (b_valid && slot_b < slot_to_ccd.size()) ? slot_to_ccd[slot_b] : kInvalidIndex;
		const math::SimdDVec3 v_a = swept_vels[idx];
		const math::SimdDVec3 v_b = b_valid
			? ((other_ccd != kInvalidIndex) ? swept_vels[other_ccd] : lin_vels[slot_b])
			: math::SimdDVec3::zero();
		const MaterialId mat_b = b_valid ? materials[slot_b] : kDefaultMaterialId;
		const matter::CombinedMaterial mat = core.materials.combine(materials[slot_a], mat_b);
		const math::SimdDVec3 n = math::SimdDVec3::from_vec3f(best.normal).normalized_or(math::SimdDVec3::unit_y());
		const double safe_toi_a = compute_safe_toi_f64(
			best.initial_overlap, hit_tois_f64[idx], math::SimdDVec3::dot(v_a - v_b, n), dt_sub, 0.25f);

		emit_ccd_impact_event(core, slot_a, slot_b, best, v_a, v_b, mat_b, mat.restitution);
		resolve_ccd_pair_hit(core, slot_a, slot_b, best, dt_sub, mat.restitution, v_a, v_b, safe_toi_a);

		const bool b_updated = (b_dyn && handled[slot_b] < 2u);
		if (b_updated) {
			if (safe_toi_a > 0.0) {
				positions[slot_b].advance(mask_linear_dof(v_b * (dt_sub * safe_toi_a), dofs[slot_b]));
			}
			handled[slot_b] = 2u;
		}
		handled[slot_a] = 2u;

		const double rem_dt = (1.0 - safe_toi_a) * dt_sub;
		if (rem_dt > 1.0e-6) {
			if (b_updated) {
				advance_remaining_continuous_ccd(
					core, slot_b, rem_dt, (other_ccd != kInvalidIndex) ? 3u : 1u,
					cached_bounds, have_cached_bounds, handled, slot_a);
			}
			if (a_dyn) {
				advance_remaining_continuous_ccd(
					core, slot_a, rem_dt, 3u, cached_bounds, have_cached_bounds, handled, slot_b);
			} else if (a_kin && !a_frame_kin) {
				advance_remaining_continuous_ccd(
					core, slot_a, rem_dt, 3u, cached_bounds, have_cached_bounds, handled, slot_b);
			}
		}
	}

	commit_staged_positions(core, handled);
}

} // namespace boil::world

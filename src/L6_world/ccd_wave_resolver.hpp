// Boil Physics Engine — Layer 6 Multi-Pass Parallel Wave TOI Resolver
// SPDX-License-Identifier: MIT

#pragma once

#include "L4_spatial/swept_ccd.hpp"
#include "L6_world/ccd_grid.hpp"
#include "L6_world/world_impl.hpp"

#include <algorithm>
#include <cmath>
#include <span>

namespace boil::world {

struct CcdWaveContext {
	WorldCore &core;
	double dt_sub = 0.0;
	uint32_t initial_ccd_count = 0u;
	const FastGridView *fg_ptr = nullptr;
	const FastGridView &fast_grid_view;
	bool use_fast_grid = false;
	bool have_fast_bvh = false;
	bool all_nonstatic_in_fast = false;
	matter::SpacePos fast_origin = matter::SpacePos::origin();
	double max_slow_disp = 0.0;
	std::span<uint8_t> handled;
	std::span<uint8_t> in_fast;
};

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 ccd_mask_linear_dof(math::SimdDVec3 v, uint8_t dof) noexcept {
	return math::SimdDVec3(
		(dof & matter::kDofTx) ? v.x() : 0.0,
		(dof & matter::kDofTy) ? v.y() : 0.0,
		(dof & matter::kDofTz) ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 ccd_mask_angular_dof(math::SimdDVec3 v, uint8_t dof) noexcept {
	return math::SimdDVec3(
		(dof & matter::kDofRx) ? v.x() : 0.0,
		(dof & matter::kDofRy) ? v.y() : 0.0,
		(dof & matter::kDofRz) ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE bool ccd_is_rec_unbounded(const WorldCore &core, uint32_t slot, const geom::ShapeRecord *rec) noexcept {
	if (rec == nullptr) return false;
	const geom::ShapeKind k = rec->kind;
	return k == geom::ShapeKind::Plane ||
	       ((k == geom::ShapeKind::SdfVolume || k == geom::ShapeKind::Scaled ||
	         k == geom::ShapeKind::Transformed || k == geom::ShapeKind::OffsetCom) &&
	        is_body_shape_unbounded(core, slot));
}

[[nodiscard]] BOIL_FORCE_INLINE double ccd_body_bound_radius(const geom::ShapeRecord &rec) noexcept {
	if (rec.kind == geom::ShapeKind::Sphere) return static_cast<double>(rec.primitive.data.sphere.radius);
	const math::SimdVec3 he = rec.local_bounds.half_extents();
	return std::sqrt(static_cast<double>(he.x()) * he.x() + static_cast<double>(he.y()) * he.y() + static_cast<double>(he.z()) * he.z());
}

[[nodiscard]] BOIL_FORCE_INLINE spatial::SpaceBounds ccd_fast_swept_bounds(
	const WorldCore &core, uint32_t s, const spatial::SpaceBounds &b0, const geom::ShapeRecord *rec, double dt) noexcept {
	if (!b0.is_valid() || rec == nullptr) return spatial::SpaceBounds::empty();
	const math::SimdDVec3 av = core.bodies.angular_velocities()[s], lv = core.bodies.linear_velocities()[s];
	if (rec->kind == geom::ShapeKind::Sphere || av.length_sq() == 0.0) {
		const math::SimdDVec3 d = lv * dt;
		return spatial::SpaceBounds{b0.center.translated(d * 0.5), b0.half_extents + d.abs() * 0.5};
	}
	return spatial::SweptCcd::compute_swept_bounds(core.bodies.positions()[s], core.bodies.rotations()[s], lv, av, dt, rec->local_bounds);
}

[[nodiscard]] BOIL_FORCE_INLINE bool ccd_pair_needs_rel_vel(
	const WorldCore &core, uint32_t slot_b, const geom::ShapeRecord *rec_a, const geom::ShapeRecord *rec_b,
	math::SimdDVec3 vel_a, math::SimdDVec3 vel_b, double dt) noexcept {
	if (core.bodies.motion_types()[slot_b] != static_cast<uint8_t>(matter::MotionType::Dynamic)) return true;
	const float ra = (rec_a != nullptr && rec_a->inner_radius > 0.0f) ? rec_a->inner_radius : 0.25f;
	const float rb = (rec_b != nullptr && rec_b->inner_radius > 0.0f) ? rec_b->inner_radius : 0.25f;
	return (vel_a - vel_b).length() * dt > 0.35 * std::max(1.0e-4, static_cast<double>(std::min(ra, rb)));
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 ccd_compute_fast_query_ext(
	const spatial::SpaceBounds &bounds_a, const geom::ShapeRecord *rec_a, bool has_ra,
	const math::SimdDVec3 &ang_vel, const math::SimdDVec3 &disp, double dt, const math::SimdDVec3 &s_rc) noexcept {
	const WorldCore::CcdVoxelExt ve = ccd_compute_voxel_ext(bounds_a, rec_a, has_ra, ang_vel, disp, dt, s_rc);
	return math::SimdDVec3(ve.ex, ve.ey, ve.ez);
}

[[nodiscard]] BOIL_FORCE_INLINE double ccd_compute_safe_toi_f64(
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

[[nodiscard]] BOIL_FORCE_INLINE spatial::SpaceBounds ccd_get_body_bounds(const WorldCore &core, uint32_t slot) noexcept {
	if (const spatial::SpaceBounds *bp = core.broadphase.cached_body_bounds(slot)) return *bp;
	return compute_body_space_bounds(core, slot);
}

[[nodiscard]] BOIL_FORCE_INLINE bool is_single_convex_primitive_ccd(geom::ShapeKind k) noexcept {
	return k == geom::ShapeKind::Sphere || k == geom::ShapeKind::Box || k == geom::ShapeKind::Capsule ||
	       k == geom::ShapeKind::TaperedCapsule || k == geom::ShapeKind::Cylinder ||
	       k == geom::ShapeKind::TaperedCylinder || k == geom::ShapeKind::Triangle;
}

[[nodiscard]] BOIL_FORCE_INLINE bool ccd_pair_can_collide(const WorldCore &core, uint32_t slot_a, uint32_t slot_b) noexcept {
	const auto sensors = core.bodies.is_sensor_flags();
	if ((slot_a < sensors.size() && sensors[slot_a] != 0u) || (slot_b < sensors.size() && sensors[slot_b] != 0u)) {
		return false;
	}
	const auto groups = core.bodies.collision_groups();
	if (slot_a < groups.size() && slot_b < groups.size() && groups[slot_a] != 0u && groups[slot_a] == groups[slot_b]) {
		const auto subgroups = core.bodies.collision_subgroups();
		if (slot_a >= subgroups.size() || slot_b >= subgroups.size() ||
		    !core.collision_group_filter.can_collide_same_group(groups[slot_a], subgroups[slot_a], subgroups[slot_b])) {
			return false;
		}
	}
	if (!core.constraints.empty() && core.constraints.has_non_colliding_joint(slot_a, slot_b)) {
		return false;
	}
	return true;
}

void compute_ccd_point_response(
	const WorldCore &core, uint32_t slot_a, bool upd_a, uint32_t slot_b, bool upd_b,
	const matter::SpacePos &contact_point, const math::SimdDVec3 &n_ab, double e,
	const math::SimdDVec3 &va, const math::SimdDVec3 &vb,
	const math::SimdDVec3 &wa, const math::SimdDVec3 &wb,
	math::SimdDVec3 &out_va, math::SimdDVec3 &out_vb,
	math::SimdDVec3 &out_wa, math::SimdDVec3 &out_wb) noexcept;

void ccd_commit_staged_positions(WorldCore &core, std::span<const uint8_t> skip_flags) noexcept;

[[nodiscard]] spatial::CcdHit ccd_sweep_pair_high_prec(
	const WorldCore &core, uint32_t slot_a, uint32_t slot_b, double dt,
	const spatial::SpaceBounds &bounds_a, const spatial::SpaceBounds &bounds_b,
	double max_t, double &out_toi_f64) noexcept;

[[nodiscard]] bool ccd_is_thin_static_box(
	const WorldCore &core, uint32_t slot_b, bool b_valid) noexcept;

[[nodiscard]] math::SimdDVec3 ccd_guard_thin_wall_normal(
	const WorldCore &core, uint32_t slot_a, uint32_t slot_b, bool b_valid,
	bool initial_overlap, double toi_rel, const math::SimdDVec3 &raw_n_ab) noexcept;

[[nodiscard]] bool ccd_promote_thin_wall_overlap(
	const WorldCore &core, uint32_t slot_a, uint32_t slot_b,
	const math::SimdDVec3 &disp_ab, spatial::CcdHit &io_hit, double &io_toi_f64) noexcept;

/// Resolves all Pass-0 CCD hits via deterministic multi-pass Maximal Independent Set (MIS)
/// parallel waves, dirty-only parallel re-sweeps, dirty-set expansion, thin-wall normal guarding,
/// and Harmon et al. (2008) multi-normal corner projection, then advances remaining unhit bodies.
void resolve_ccd_waves(CcdWaveContext &ctx) noexcept;

} // namespace boil::world

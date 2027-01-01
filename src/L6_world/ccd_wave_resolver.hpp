// Boil Physics Engine — Layer 6 Multi-Pass Parallel Wave TOI Resolver
// SPDX-License-Identifier: MIT

#pragma once

#include "L4_spatial/swept_ccd.hpp"
#include "L6_world/world_impl.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <type_traits>

namespace boil::world {

inline constexpr double kCcdLocalRange = 1.0e6;

struct FastGridView {
	matter::SpacePos origin = matter::SpacePos::origin();
	float gmin_x = 0.0f, gmin_y = 0.0f, gmin_z = 0.0f, gmax_x = 0.0f, gmax_y = 0.0f, gmax_z = 0.0f, inv_cell = 0.0f;
	int gx = 0, gy = 0, gz = 0;
	uint32_t gxy = 0u;
	std::span<const uint32_t> offsets, items, overflow;
	std::span<const WorldCore::CcdFastEntry> local_fast, far_fast;
	std::span<const geom::LocalBounds> bvh_bounds;
	std::span<const WorldCore::CcdFastHot> hot_fast;
	std::span<const uint8_t> in_fast;
	bool all_nonstatic = false;
};

struct CcdWaveContext {
	WorldCore &core;
	double dt_sub = 0.0;
	uint32_t initial_ccd_count = 0u;
	const FastGridView *fg_ptr = nullptr;
	const FastGridView &fast_grid_view;
	bool use_fast_grid = false;
	bool have_fast_bvh = false;
	bool all_nonstatic_in_fast = false;
	bool have_cached_bounds = false;
	matter::SpacePos fast_origin = matter::SpacePos::origin();
	double max_slow_disp = 0.0;
	std::span<const spatial::SpaceBounds> cached_bounds;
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

[[nodiscard]] BOIL_FORCE_INLINE int ccd_grid_cidx(float v, float mn, float ic, int g) noexcept {
	return std::clamp(static_cast<int>(std::floor((v - mn) * ic)), 0, g - 1);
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
	math::SimdDVec3 s_he = bounds_a.half_extents;
	if (has_ra && rec_a->kind != geom::ShapeKind::Sphere && ang_vel.length_sq() > 1.0e-12) {
		const math::SimdDVec3 lb_min = math::SimdDVec3::from_vec3f(rec_a->local_bounds.min);
		const math::SimdDVec3 lb_max = math::SimdDVec3::from_vec3f(rec_a->local_bounds.max);
		const double r_max = math::SimdDVec3::max(lb_min.abs(), lb_max.abs()).length();
		const double r_cap = r_max + ((lb_min + lb_max) * 0.5).length();
		s_he = math::SimdDVec3::min(s_he + math::SimdDVec3::splat(r_max * std::min(2.0, ang_vel.length() * dt)), math::SimdDVec3::splat(r_cap));
	}
	const double s_mc = std::max({std::abs(s_rc.x()), std::abs(s_rc.y()), std::abs(s_rc.z())});
	const double s_mh = std::max({s_he.x(), s_he.y(), s_he.z()});
	const double s_md = std::max({std::abs(disp.x()), std::abs(disp.y()), std::abs(disp.z())});
	return s_he + math::SimdDVec3::splat(std::max(1.0e-3, (s_mc + s_mh + s_md) * 1.0e-5));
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

struct CcdNoopMoved {
	void operator()(uint32_t) const noexcept {}
};

template <typename Fn, typename MovedFn = CcdNoopMoved>
BOIL_FORCE_INLINE void ccd_query_fast_grid(
	const FastGridView &g, uint32_t slot_a, const math::SimdDVec3 &s_rc, const math::SimdDVec3 &disp,
	const math::SimdDVec3 &ext, bool has_ra, double r_a, const double &best_t, float t_cur_frac, float rem_frac,
	Fn &&on_fi, const WorldCore *moved_core = nullptr, std::span<const uint8_t> handled_flags = {},
	std::span<const uint32_t> vel_ver = {}, MovedFn &&on_moved_slot = CcdNoopMoved{}) noexcept {
	constexpr bool kWithMoved = !std::is_same_v<std::decay_t<MovedFn>, CcdNoopMoved>;
	const math::SimdVec3 s_rc_f = s_rc.to_vec3f(), d_f = disp.to_vec3f(), e_f = ext.to_vec3f();
	const float ax = s_rc_f.x(), ay = s_rc_f.y(), az = s_rc_f.z();
	const float adx = d_f.x(), ady = d_f.y(), adz = d_f.z();
	const float ex = e_f.x(), ey = e_f.y(), ez = e_f.z(), r_a_f = static_cast<float>(r_a);
	const float mc_a_f = std::max({std::abs(ax), std::abs(ay), std::abs(az), std::abs(adx), std::abs(ady), std::abs(adz)});
	const int steps = std::clamp(static_cast<int>(std::ceil(std::max({std::abs(adx), std::abs(ady), std::abs(adz)}) * g.inv_cell)), 1, 32);
	auto sphere_reject = [&](float cx, float cy, float cz, float dx, float dy, float dz, float rb, float mcb) noexcept -> bool {
		const float px = ax - cx, py = ay - cy, pz = az - cz;
		const float vx = adx - dx, vy = ady - dy, vz = adz - dz, vv = vx * vx + vy * vy + vz * vz;
		const float bt_f = std::min(1.0f, static_cast<float>(best_t) + 1.0e-6f);
		const float ts = (vv > 1.0e-12f) ? std::clamp(-(px * vx + py * vy + pz * vz) / vv, 0.0f, bt_f) : 0.0f;
		const float qx = px + vx * ts, qy = py + vy * ts, qz = pz + vz * ts;
		const float r_sum = r_a_f + rb + 0.06f + 2.5e-5f * (mc_a_f + mcb);
		return qx * qx + qy * qy + qz * qz > r_sum * r_sum;
	};
	auto reject_hot = [&](uint32_t fi, const geom::LocalBounds &box) noexcept {
		const WorldCore::CcdFastHot &h = g.hot_fast[fi];
		if (h.slot == slot_a) return true;
		if constexpr (kWithMoved) {
			const uint8_t hf = (h.slot < handled_flags.size()) ? handled_flags[h.slot] : uint8_t{0u};
			if (hf == 3u) return true; // Tracked at live position in scratch_ccd_moved; skip stale cell.
			if (hf == 2u) return !box.overlaps(g.bvh_bounds[fi]);
			return has_ra && sphere_reject(
				h.cx + h.dx * t_cur_frac, h.cy + h.dy * t_cur_frac, h.cz + h.dz * t_cur_frac,
				h.dx * rem_frac, h.dy * rem_frac, h.dz * rem_frac, h.r, h.mc);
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
			if (me.slot == slot_a || (me.slot < vel_ver.size() && me.ver != vel_ver[me.slot])) return;
			if (me.lb.is_valid() && !box.overlaps(me.lb)) return;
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
		const int ix0 = ccd_grid_cidx(bx0, g.gmin_x, g.inv_cell, g.gx), ix1 = ccd_grid_cidx(bx1, g.gmin_x, g.inv_cell, g.gx);
		const int iy0 = ccd_grid_cidx(by0, g.gmin_y, g.inv_cell, g.gy), iy1 = ccd_grid_cidx(by1, g.gmin_y, g.inv_cell, g.gy);
		const int iz0 = ccd_grid_cidx(bz0, g.gmin_z, g.inv_cell, g.gz), iz1 = ccd_grid_cidx(bz1, g.gmin_z, g.inv_cell, g.gz);
		for (int z = iz0; z <= iz1; ++z) for (int y = iy0; y <= iy1; ++y) {
			const uint32_t row = static_cast<uint32_t>(z) * g.gxy + static_cast<uint32_t>(y * g.gx);
			for (int x = ix0; x <= ix1; ++x) {
				const uint32_t ci = row + static_cast<uint32_t>(x);
				for (uint32_t j = g.offsets[ci], je = g.offsets[ci + 1u]; j < je; ++j) {
					const uint32_t fi = g.items[j];
					if (reject_hot(fi, sub_box)) continue;
					bool dup = false;
					for (uint32_t k = 0u; k < n_seen; ++k) if (seen[k] == fi) { dup = true; break; }
					if (dup) continue;
					if (n_seen < 64u) seen[n_seen++] = fi;
					on_fi(fi);
				}
				if constexpr (kWithMoved) {
					if (check_moved) {
						for (uint32_t ni = moved_core->scratch_ccd_moved_head[ci]; ni != kInvalidIndex; ni = moved_core->scratch_ccd_moved_nodes[ni].next) {
							emit_moved(moved_core->scratch_ccd_moved_nodes[ni].entry, sub_box);
						}
					}
				}
			}
		}
	}
	const geom::LocalBounds full_box{
		math::SimdVec3(std::min(ax, ax + adx) - ex, std::min(ay, ay + ady) - ey, std::min(az, az + adz) - ez),
		math::SimdVec3(std::max(ax, ax + adx) + ex, std::max(ay, ay + ady) + ey, std::max(az, az + adz) + ez)};
	for (const uint32_t fi : g.overflow) if (!reject_hot(fi, full_box)) on_fi(fi);
	if constexpr (kWithMoved) {
		if (check_moved) for (const uint32_t ei : moved_core->scratch_ccd_moved_overflow.span()) emit_moved(ei, full_box);
	}
}

[[nodiscard]] BOIL_FORCE_INLINE bool is_single_convex_primitive_ccd(geom::ShapeKind k) noexcept {
	return k == geom::ShapeKind::Sphere || k == geom::ShapeKind::Box || k == geom::ShapeKind::Capsule ||
	       k == geom::ShapeKind::TaperedCapsule || k == geom::ShapeKind::Cylinder ||
	       k == geom::ShapeKind::TaperedCylinder || k == geom::ShapeKind::Triangle;
}

void ccd_commit_staged_positions(WorldCore &core, std::span<const uint8_t> skip_flags) noexcept;

[[nodiscard]] spatial::CcdHit ccd_sweep_pair_high_prec(
	const WorldCore &core, uint32_t slot_a, uint32_t slot_b, double dt,
	const spatial::SpaceBounds &bounds_a, const spatial::SpaceBounds &bounds_b,
	double max_t, double &out_toi_f64) noexcept;

/// Resolves all Pass-0 CCD hits via deterministic multi-pass Maximal Independent Set (MIS)
/// parallel waves, dirty-only parallel re-sweeps, dirty-set expansion, thin-wall normal guarding,
/// and Harmon et al. (2008) multi-normal corner projection, then advances remaining unhit bodies.
void resolve_ccd_waves(CcdWaveContext &ctx) noexcept;

} // namespace boil::world

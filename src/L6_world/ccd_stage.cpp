// Boil Physics Engine — Layer 6 Post-Solve Swept CCD & Position Commit Stage
// SPDX-License-Identifier: MIT

#include "L6_world/ccd_stage.hpp"
#include "L6_world/ccd_wave_resolver.hpp"

#include <algorithm>
#include <cmath>

namespace boil::world {

namespace {

[[nodiscard]] bool ray_slab_f64_ccd(
	const math::SimdDVec3 &orig, const math::SimdDVec3 &dir, const math::SimdDVec3 &bmin,
	const math::SimdDVec3 &bmax, double max_t, double &out_enter, double &out_exit) noexcept {
	double t0 = 0.0, t1 = max_t;
	for (uint32_t i = 0u; i < 3u; ++i) {
		const double d = dir[i], o = orig[i];
		if (std::abs(d) <= 1.0e-30) { if (o < bmin[i] || o > bmax[i]) return false; continue; }
		double ta = (bmin[i] - o) / d, tb = (bmax[i] - o) / d; if (ta > tb) std::swap(ta, tb);
		t0 = std::max(t0, ta); t1 = std::min(t1, tb); if (t0 > t1) return false;
	}
	out_enter = t0; out_exit = t1; return true;
}

void refresh_cached_bounds(WorldCore &core) noexcept {
	const std::size_t body_count = core.bodies.size();
	if (core.scratch_bounds.try_resize(body_count) != ErrorCode::Ok) return;
	auto fill_range = [&](uint32_t begin, uint32_t end) noexcept {
		for (uint32_t s = begin; s < end; ++s) core.scratch_bounds[s] = compute_body_space_bounds(core, s);
	};
	if (body_count >= 512u) {
		core.scheduler.parallel_for(
			static_cast<uint32_t>(body_count), 128u, fill_range,
			(core.step_allow_all_cores && body_count >= 1024u) ? substrate::JobTier::All : substrate::JobTier::Performance);
	} else {
		fill_range(0u, static_cast<uint32_t>(body_count));
	}
}

} // namespace

void ccd_commit_staged_positions(WorldCore &core, std::span<const uint8_t> skip_flags) noexcept {
	const auto active_slots = core.bodies.active_slots(); const auto mtypes = core.bodies.motion_types();
	const auto has_delta = core.scratch_has_pos_delta.span(); const auto pos_deltas = core.scratch_pos_deltas.span();
	auto positions = core.bodies.positions(); const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	for (const uint32_t slot : active_slots) {
		if (slot < skip_flags.size() && skip_flags[slot] != 0u) continue;
		if (slot < has_delta.size() && has_delta[slot] != 0u && mtypes[slot] == kDynamic) positions[slot].advance(pos_deltas[slot]);
	}
}

spatial::CcdHit ccd_sweep_pair_high_prec(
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
			const bool a_prim = is_single_convex_primitive_ccd(rec_a->kind), b_prim = is_single_convex_primitive_ccd(rec_b->kind);
			if (a_prim || b_prim) {
				const bool swapped = !a_prim;
				const uint32_t sa = swapped ? slot_b : slot_a, sb = swapped ? slot_a : slot_b;
				const geom::ShapeRecord *r_sa = swapped ? rec_b : rec_a;
				const spatial::SpaceBounds &b_sa = swapped ? bounds_b : bounds_a, &b_sb = swapped ? bounds_a : bounds_b;
				const math::SimdDVec3 disp_rel = swapped ? -rel_disp_ab : rel_disp_ab, diff_c = b_sb.center - b_sa.center;
				const math::SimdDVec3 diff_he = b_sa.half_extents + b_sb.half_extents + math::SimdDVec3::splat(0.1);
				double t_enter = 0.0, t_exit = 0.0;
				if (!ray_slab_f64_ccd(math::SimdDVec3::zero(), disp_rel, diff_c - diff_he, diff_c + diff_he, max_t, t_enter, t_exit)) { out_toi_f64 = 1.0; return spatial::CcdHit{}; }
				const double pad_t = std::min(1.0, 16.0 / rel_len), t0 = std::max(0.0, t_enter - pad_t), t1 = std::min(max_t, t_exit + pad_t);
				if (t1 < t0) { out_toi_f64 = 1.0; return spatial::CcdHit{}; }
				const spatial::CcdHit sub = spatial::SweptCcd::sweep_convex_against_body(
					r_sa->primitive, core.bodies.positions()[sa].translated(disp_rel * t0), core.bodies.rotations()[sa], disp_rel * (t1 - t0), sb, core.bodies, core.shapes, 1.0);
				if (!sub.hit && !sub.initial_overlap) { out_toi_f64 = 1.0; return spatial::CcdHit{}; }
				const double exact_toi = std::clamp(t0 + static_cast<double>(sub.toi) * (t1 - t0), 0.0, 1.0);
				out_toi_f64 = exact_toi;
				return spatial::CcdHit{sub.hit, sub.initial_overlap, static_cast<float>(exact_toi), slot_a, slot_b,
					swapped ? sub.sub_b : sub.sub_a, swapped ? sub.sub_a : sub.sub_b, sub.contact_point.translated((swapped ? va : vb) * (dt * exact_toi)), swapped ? -sub.normal : sub.normal};
			}
		}
	}
	const spatial::CcdHit hit = spatial::SweptCcd::sweep_body_pair(slot_a, slot_b, core.bodies, core.shapes, dt, bounds_a, bounds_b, max_t);
	out_toi_f64 = static_cast<double>(hit.toi);
	return hit;
}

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
		ccd_commit_staged_positions(core, {});
		return;
	}
	const uint32_t ccd_count = static_cast<uint32_t>(core.scratch_ccd_slots.size());
	if (core.scratch_ccd_handled.try_resize(body_count, 0u) != ErrorCode::Ok ||
	    core.scratch_ccd_hits.try_resize(ccd_count) != ErrorCode::Ok ||
	    core.scratch_ccd_hit_tois.try_resize(ccd_count, 1.0) != ErrorCode::Ok ||
	    core.scratch_ccd_in_fast.try_resize(body_count, 0u) != ErrorCode::Ok) {
		ccd_commit_staged_positions(core, {});
		return;
	}
	auto hit_tois_f64 = core.scratch_ccd_hit_tois.span();
	auto in_fast = core.scratch_ccd_in_fast.span();
	std::fill(hit_tois_f64.begin(), hit_tois_f64.end(), 1.0);
	std::fill(in_fast.begin(), in_fast.end(), uint8_t{0u});
	std::fill(core.scratch_ccd_handled.begin(), core.scratch_ccd_handled.end(), uint8_t{0u});
	for (const uint32_t slot_a : core.scratch_ccd_slots.span()) core.scratch_ccd_handled[slot_a] = 1u;

	refresh_cached_bounds(core);
	const auto cached_bounds = core.scratch_bounds.span();
	const bool have_cached_bounds = (cached_bounds.size() == body_count);
	const auto lin_vels = core.bodies.linear_velocities(), ang_vels = core.bodies.angular_velocities();
	const auto shapes = core.bodies.shapes();
	const auto layers = core.bodies.layers();
	const auto masks = core.bodies.masks();
	const auto mtypes = core.bodies.motion_types();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const uint8_t kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static);

	core.scratch_ccd_local_fast.clear();
	core.scratch_ccd_bvh_bounds.clear();
	core.scratch_ccd_far_fast.clear();
	core.scratch_ccd_hot.clear();
	matter::SpacePos fast_origin = matter::SpacePos::origin();
	const bool include_all_active_in_fast = (ccd_count >= 64u && active_slots.size() >= core.bodies.nonstatic_count());
	bool have_fast_origin = false;
	double max_slow_disp = 0.0;
	uint32_t nonstatic_in_fast = 0u;

	const auto pack_fast_entry = [&](uint32_t s, WorldCore::CcdFastEntry &fe, geom::LocalBounds &lb, WorldCore::CcdFastHot &fh) noexcept -> int {
		const spatial::SpaceBounds b0 = have_cached_bounds ? cached_bounds[s] : compute_body_space_bounds(core, s);
		const geom::ShapeRecord *rec = core.shapes.find(shapes[s]);
		const spatial::SpaceBounds sw = ccd_fast_swept_bounds(core, s, b0, rec, dt_sub);
		if (!sw.is_valid()) return 0;
		const math::SimdDVec3 dv = lin_vels[s] * dt_sub;
		const bool unb = ccd_is_rec_unbounded(core, s, rec);
		fe = WorldCore::CcdFastEntry{s, dv.x(), dv.y(), dv.z(), unb ? 0.0 : ccd_body_bound_radius(*rec), unb, sw};
		if (!unb) {
			if (!have_fast_origin) { fast_origin = sw.center; have_fast_origin = true; }
			const math::SimdDVec3 rc = sw.center - fast_origin;
			const double mc = std::max({std::abs(rc.x()), std::abs(rc.y()), std::abs(rc.z())});
			const double mh = std::max({sw.half_extents.x(), sw.half_extents.y(), sw.half_extents.z()});
			if (mc <= kCcdLocalRange && mh <= kCcdLocalRange) {
				const math::SimdDVec3 ext = sw.half_extents + math::SimdDVec3::splat(std::max(1.0e-3, (mc + mh) * 1.0e-5));
				lb = geom::LocalBounds{(rc - ext).to_vec3f(), (rc + ext).to_vec3f()};
				if (lb.is_valid()) {
					const math::SimdDVec3 sc_rel = b0.center - fast_origin;
					const float mc_f = static_cast<float>(std::max({
						std::abs(sc_rel.x()), std::abs(sc_rel.y()), std::abs(sc_rel.z()),
						std::abs(dv.x()), std::abs(dv.y()), std::abs(dv.z())}));
					fh = WorldCore::CcdFastHot{
						static_cast<float>(sc_rel.x()), static_cast<float>(sc_rel.y()), static_cast<float>(sc_rel.z()),
						static_cast<float>(dv.x()), static_cast<float>(dv.y()), static_cast<float>(dv.z()),
						static_cast<float>(fe.bound_r), mc_f, s};
					return 1;
				}
			}
		}
		return 2;
	};
	const auto register_moving = [&](uint32_t s) noexcept {
		const double disp_len = lin_vels[s].length() * dt_sub;
		if (!include_all_active_in_fast || mtypes[s] == kStatic) {
			if (disp_len <= 0.0) return;
			if (disp_len <= 0.25) { if (disp_len > max_slow_disp) max_slow_disp = disp_len; return; }
		}
		WorldCore::CcdFastEntry fe{};
		geom::LocalBounds lb{};
		WorldCore::CcdFastHot fh{};
		const int kind = pack_fast_entry(s, fe, lb, fh);
		if (kind == 1 && core.scratch_ccd_local_fast.try_push_back(fe) == ErrorCode::Ok) {
			if (core.scratch_ccd_bvh_bounds.try_push_back(lb) == ErrorCode::Ok) {
				if (core.scratch_ccd_hot.try_push_back(fh) == ErrorCode::Ok) {
					in_fast[s] = 1u;
					if (mtypes[s] != kStatic) ++nonstatic_in_fast;
					return;
				}
				core.scratch_ccd_bvh_bounds.pop_back();
			}
			core.scratch_ccd_local_fast.pop_back();
		}
		if (kind != 0 && core.scratch_ccd_far_fast.try_push_back(fe) == ErrorCode::Ok) {
			in_fast[s] = 1u;
			if (mtypes[s] != kStatic) ++nonstatic_in_fast;
		}
	};

	double sx = 0.0, sy = 0.0, sz = 0.0, sx2 = 0.0, sy2 = 0.0, sz2 = 0.0, sum_ext = 0.0;
	float minx = 0.0f, miny = 0.0f, minz = 0.0f, maxx = 0.0f, maxy = 0.0f, maxz = 0.0f;
	bool have_stats = false;
	const auto acc_stat = [&](const geom::LocalBounds &lb, bool first) noexcept {
		const double cx = 0.5 * static_cast<double>(lb.min.x() + lb.max.x());
		const double cy = 0.5 * static_cast<double>(lb.min.y() + lb.max.y());
		const double cz = 0.5 * static_cast<double>(lb.min.z() + lb.max.z());
		sx += cx; sy += cy; sz += cz;
		sx2 += cx * cx; sy2 += cy * cy; sz2 += cz * cz;
		sum_ext += static_cast<double>((lb.max.x() - lb.min.x()) + (lb.max.y() - lb.min.y()) + (lb.max.z() - lb.min.z()));
		if (first) {
			minx = lb.min.x(); miny = lb.min.y(); minz = lb.min.z();
			maxx = lb.max.x(); maxy = lb.max.y(); maxz = lb.max.z();
		} else {
			minx = std::min(minx, lb.min.x()); miny = std::min(miny, lb.min.y()); minz = std::min(minz, lb.min.z());
			maxx = std::max(maxx, lb.max.x()); maxy = std::max(maxy, lb.max.y()); maxz = std::max(maxz, lb.max.z());
		}
	};

	const std::size_t ac = active_slots.size();
	if (include_all_active_in_fast && ac >= 512u &&
	    core.scratch_ccd_local_fast.try_resize(ac) == ErrorCode::Ok &&
	    core.scratch_ccd_bvh_bounds.try_resize(ac) == ErrorCode::Ok &&
	    core.scratch_ccd_hot.try_resize(ac) == ErrorCode::Ok) {
		for (const uint32_t s : active_slots) {
			const spatial::SpaceBounds b0 = have_cached_bounds ? cached_bounds[s] : compute_body_space_bounds(core, s);
			if (b0.is_valid()) { fast_origin = b0.center; have_fast_origin = true; break; }
		}
	}
	if (include_all_active_in_fast && ac >= 512u && have_fast_origin) {
		auto local_buf = core.scratch_ccd_local_fast.span();
		auto bvh_buf = core.scratch_ccd_bvh_bounds.span();
		auto hot_buf = core.scratch_ccd_hot.span();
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
				if (mtypes[s] == kStatic) {
					const double dl = lin_vels[s].length() * dt_sub;
					if (dl <= 0.25 && dl > max_slow_disp) max_slow_disp = dl;
				}
				continue;
			}
			if (hot_buf[i].slot == kInvalidIndex) {
				if (core.scratch_ccd_far_fast.try_push_back(fe) == ErrorCode::Ok) {
					in_fast[fe.slot] = 1u;
					if (mtypes[fe.slot] != kStatic) ++nonstatic_in_fast;
				}
				continue;
			}
			const geom::LocalBounds lb = bvh_buf[i];
			if (write != i) { local_buf[write] = fe; bvh_buf[write] = lb; hot_buf[write] = hot_buf[i]; }
			in_fast[fe.slot] = 1u;
			if (mtypes[fe.slot] != kStatic) ++nonstatic_in_fast;
			acc_stat(lb, write == 0u);
			++write;
		}
		(void)core.scratch_ccd_local_fast.try_resize(write);
		(void)core.scratch_ccd_bvh_bounds.try_resize(write);
		(void)core.scratch_ccd_hot.try_resize(write);
		have_stats = (write > 0u);
	} else {
		core.scratch_ccd_local_fast.clear();
		core.scratch_ccd_bvh_bounds.clear();
		core.scratch_ccd_hot.clear();
		for (const uint32_t s : active_slots) register_moving(s);
	}
	const std::size_t pre_att_local = core.scratch_ccd_bvh_bounds.size();
	for (const FrameBodyAttach &att : core.frame_attachments.span()) {
		const uint32_t s = core.bodies.slot_of(att.body);
		if (s != kInvalidIndex && mtypes[s] == kStatic && core.bodies.active_flags()[s] == 0u) register_moving(s);
	}
	if (core.scratch_ccd_bvh_bounds.size() != pre_att_local) have_stats = false;

	const auto local_fast = core.scratch_ccd_local_fast.span(), far_fast = core.scratch_ccd_far_fast.span();
	const auto bvh_bounds = core.scratch_ccd_bvh_bounds.span();
	const auto hot_fast = core.scratch_ccd_hot.span();
	core.scratch_ccd_grid_overflow.clear();
	bool use_fast_grid = false;
	float gmin_x = 0.0f, gmin_y = 0.0f, gmin_z = 0.0f, gmax_x = 0.0f, gmax_y = 0.0f, gmax_z = 0.0f, inv_cell = 0.0f;
	int gx = 0, gy = 0, gz = 0;
	uint32_t gxy = 0u;
	if (local_fast.size() >= 128u) {
		const double inv_n = 1.0 / static_cast<double>(bvh_bounds.size());
		if (!have_stats) {
			sx = sy = sz = sx2 = sy2 = sz2 = sum_ext = 0.0;
			for (std::size_t i = 0u; i < bvh_bounds.size(); ++i) acc_stat(bvh_bounds[i], i == 0u);
		}
		// Clamp grid domain to 3-sigma core so far-flying outliers never blow up cell size for the cluster.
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
			inv_cell = 1.0f / cell;
			gmin_x = minx; gmin_y = miny; gmin_z = minz;
			gmax_x = maxx; gmax_y = maxy; gmax_z = maxz;
			gx = std::clamp(static_cast<int>(std::ceil(span_x * inv_cell)), 1, 24);
			gy = std::clamp(static_cast<int>(std::ceil(span_y * inv_cell)), 1, 24);
			gz = std::clamp(static_cast<int>(std::ceil(span_z * inv_cell)), 1, 24);
			gxy = static_cast<uint32_t>(gx * gy);
			const uint32_t total_cells = gxy * static_cast<uint32_t>(gz);
			if (total_cells <= 13824u &&
			    core.scratch_ccd_grid_counts.try_resize(total_cells, 0u) == ErrorCode::Ok &&
			    core.scratch_ccd_grid_offsets.try_resize(total_cells + 1u, 0u) == ErrorCode::Ok) {
				auto g_cnt = core.scratch_ccd_grid_counts.span();
				auto g_off = core.scratch_ccd_grid_offsets.span();
				std::fill(g_cnt.begin(), g_cnt.end(), 0u);
				bool ok = true;
				auto for_each_lb_cell = [&](const geom::LocalBounds &lb, auto &&fn) noexcept {
					if (lb.min.x() < gmin_x || lb.max.x() > gmax_x || lb.min.y() < gmin_y || lb.max.y() > gmax_y || lb.min.z() < gmin_z || lb.max.z() > gmax_z) return false;
					const int x0 = ccd_grid_cidx(lb.min.x(), gmin_x, inv_cell, gx), x1 = ccd_grid_cidx(lb.max.x(), gmin_x, inv_cell, gx);
					const int y0 = ccd_grid_cidx(lb.min.y(), gmin_y, inv_cell, gy), y1 = ccd_grid_cidx(lb.max.y(), gmin_y, inv_cell, gy);
					const int z0 = ccd_grid_cidx(lb.min.z(), gmin_z, inv_cell, gz), z1 = ccd_grid_cidx(lb.max.z(), gmin_z, inv_cell, gz);
					if ((x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 64) return false;
					for (int z = z0; z <= z1; ++z) for (int y = y0; y <= y1; ++y) {
						const uint32_t row = static_cast<uint32_t>(z) * gxy + static_cast<uint32_t>(y * gx);
						for (int x = x0; x <= x1; ++x) fn(row + static_cast<uint32_t>(x));
					}
					return true;
				};
				for (uint32_t fi = 0u; fi < static_cast<uint32_t>(bvh_bounds.size()); ++fi) {
					if (!for_each_lb_cell(bvh_bounds[fi], [&](uint32_t c) noexcept { ++g_cnt[c]; }) &&
					    core.scratch_ccd_grid_overflow.try_push_back(fi) != ErrorCode::Ok) { ok = false; break; }
				}
				uint64_t total_refs = 0ull;
				g_off[0] = 0u;
				for (uint32_t c = 0u; ok && c < total_cells; ++c) {
					const uint32_t cnt = g_cnt[c];
					g_cnt[c] = static_cast<uint32_t>(total_refs);
					total_refs += cnt;
					g_off[c + 1u] = static_cast<uint32_t>(total_refs);
				}
				if (ok && total_refs <= 262144ull && core.scratch_ccd_grid_items.try_resize(static_cast<std::size_t>(total_refs)) == ErrorCode::Ok) {
					auto g_items = core.scratch_ccd_grid_items.span();
					for (uint32_t fi = 0u; fi < static_cast<uint32_t>(bvh_bounds.size()); ++fi) {
						(void)for_each_lb_cell(bvh_bounds[fi], [&](uint32_t c) noexcept { g_items[g_cnt[c]++] = fi; });
					}
					use_fast_grid = true;
				}
			}
		}
	}

	const bool have_fast_bvh = !use_fast_grid && (local_fast.size() >= 16u) &&
	                           core.scratch_ccd_bvh.build_fast_dynamic(bvh_bounds, core.scratch_ccd_bvh_scratch).ok();
	const auto g_offsets = core.scratch_ccd_grid_offsets.span();
	const auto g_items = core.scratch_ccd_grid_items.span();
	const auto g_overflow = core.scratch_ccd_grid_overflow.span();
	const bool all_nonstatic_in_fast = (nonstatic_in_fast == core.broadphase.dynamic_body_count() && nonstatic_in_fast == core.bodies.nonstatic_count());
	const FastGridView fast_grid_view{
		fast_origin, gmin_x, gmin_y, gmin_z, gmax_x, gmax_y, gmax_z, inv_cell,
		gx, gy, gz, gxy, g_offsets, g_items, g_overflow, local_fast, far_fast, bvh_bounds, hot_fast, in_fast, all_nonstatic_in_fast};
	const FastGridView *fg_ptr = (all_nonstatic_in_fast && use_fast_grid) ? &fast_grid_view : nullptr;

	// Pass 0: parallel earliest-TOI sweep per fast body against start-of-step positions.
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
			const bool has_ra = (rec_a != nullptr && rec_a->local_bounds.is_valid() && !ccd_is_rec_unbounded(core, slot_a, rec_a));
			const double r_a = has_ra ? ccd_body_bound_radius(*rec_a) : 0.0;
			double best_t = 1.0, query_max_t = 1.0, best_toi_f64 = 1.0;

			auto test_candidate = [&](uint32_t slot_b, double &io_max_t, bool sphere_ok) noexcept {
				if (slot_b == slot_a || slot_b >= body_count || (a_kin && mtypes[slot_b] != kDynamic)) return;
				const CollisionMask bit_b = (layers[slot_b] < 64u) ? (1ull << layers[slot_b]) : 0ull;
				if ((masks[slot_a] & bit_b) == 0ull || (masks[slot_b] & bit_a) == 0ull) return;
				const math::SimdDVec3 vb = lin_vels[slot_b];
				const geom::ShapeRecord *rec_b = core.shapes.find(shapes[slot_b]);
				if (!ccd_pair_needs_rel_vel(core, slot_b, rec_a, rec_b, lin_vels[slot_a], vb, dt_sub)) return;
				const spatial::SpaceBounds bounds_b = have_cached_bounds ? cached_bounds[slot_b] : compute_body_space_bounds(core, slot_b);
				if (!sphere_ok && has_ra && rec_b != nullptr && rec_b->local_bounds.is_valid() && bounds_b.is_valid() && !ccd_is_rec_unbounded(core, slot_b, rec_b)) {
					const math::SimdDVec3 dp = bounds_a.center - bounds_b.center, dv = (lin_vels[slot_a] - vb) * dt_sub;
					const double vv = dv.length_sq(), t_star = (vv > 1.0e-18) ? std::clamp(-math::SimdDVec3::dot(dp, dv) / vv, 0.0, best_t) : 0.0;
					const double r_sum = r_a + ccd_body_bound_radius(*rec_b) + 0.05;
					if ((dp + dv * t_star).length_sq() > r_sum * r_sum) return;
				}
				double cand_toi_f64 = 1.0;
				const spatial::CcdHit hit = ccd_sweep_pair_high_prec(core, slot_a, slot_b, dt_sub, bounds_a, bounds_b, best_t, cand_toi_f64);
				if (hit.hit && (!best.hit || cand_toi_f64 < best_toi_f64 || (cand_toi_f64 == best_toi_f64 && slot_b < best.slot_b))) {
					best = hit;
					best_toi_f64 = cand_toi_f64;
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
				const spatial::SpaceBounds swept_a = ccd_fast_swept_bounds(core, slot_a, bounds_a, rec_a, dt_sub);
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
							const math::SimdDVec3 ext = ccd_compute_fast_query_ext(bounds_a, rec_a, has_ra, ang_vels[slot_a], disp, dt_sub, s_rc);
							if (use_fast_grid) {
								ccd_query_fast_grid(fast_grid_view, slot_a, s_rc, disp, ext, has_ra, r_a, best_t, 0.0f, 1.0f, [&](uint32_t fi) noexcept {
									test_fast(local_fast[fi]);
								});
							} else {
								float local_max_t = static_cast<float>(best_t * (1.0 + 1.0e-5) + 1.0e-5);
								core.scratch_ccd_bvh.query_swept_aabb((s_rc - ext).to_vec3f(), (s_rc + ext).to_vec3f(), disp.to_vec3f(), local_max_t,
									[&](uint32_t fi, float &io_local_t) noexcept {
										const double prev_t = best_t;
										test_fast(local_fast[fi]);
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
			core.scratch_ccd_hits[idx] = best;
			hit_tois_f64[idx] = best_toi_f64;
		}
	};

	if (ccd_count >= 16u) {
		core.scheduler.parallel_for(
			ccd_count, (core.step_allow_all_cores && ccd_count >= 512u) ? 32u : 16u, sweep_range,
			(core.step_allow_all_cores && ccd_count >= 128u) ? substrate::JobTier::All : substrate::JobTier::Performance);
	} else {
		sweep_range(0u, ccd_count);
	}

	CcdWaveContext wave_ctx{
		core, dt_sub, ccd_count, fg_ptr, fast_grid_view, use_fast_grid, have_fast_bvh,
		all_nonstatic_in_fast, have_cached_bounds, fast_origin, max_slow_disp,
		cached_bounds, core.scratch_ccd_handled.span(), in_fast};
	resolve_ccd_waves(wave_ctx);
}

} // namespace boil::world

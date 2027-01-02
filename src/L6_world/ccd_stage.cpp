// Boil Physics Engine — Layer 6 Post-Solve Swept CCD & Position Commit Stage
// SPDX-License-Identifier: MIT

#include "L6_world/ccd_stage.hpp"
#include "L6_world/ccd_grid.hpp"
#include "L6_world/ccd_wave_resolver.hpp"
#include "L5_domains/rigid/relativistic_contact.hpp"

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

struct alignas(64) PackChunkStats {
	double sx = 0.0, sy = 0.0, sz = 0.0;
	double sx2 = 0.0, sy2 = 0.0, sz2 = 0.0;
	double sum_ext = 0.0, max_slow_disp = 0.0;
	float minx = 0.0f, miny = 0.0f, minz = 0.0f;
	float maxx = 0.0f, maxy = 0.0f, maxz = 0.0f;
	uint32_t count = 0u;
	uint32_t nonstatic_count = 0u;
	uint8_t all_kind1 = 1u;
};

BOIL_FORCE_INLINE void acc_pack_stat(PackChunkStats &st, const geom::LocalBounds &lb) noexcept {
	const double cx = 0.5 * static_cast<double>(lb.min.x() + lb.max.x());
	const double cy = 0.5 * static_cast<double>(lb.min.y() + lb.max.y());
	const double cz = 0.5 * static_cast<double>(lb.min.z() + lb.max.z());
	st.sx += cx; st.sy += cy; st.sz += cz;
	st.sx2 += cx * cx; st.sy2 += cy * cy; st.sz2 += cz * cz;
	st.sum_ext += static_cast<double>((lb.max.x() - lb.min.x()) + (lb.max.y() - lb.min.y()) + (lb.max.z() - lb.min.z()));
	if (st.count == 0u) {
		st.minx = lb.min.x(); st.miny = lb.min.y(); st.minz = lb.min.z();
		st.maxx = lb.max.x(); st.maxy = lb.max.y(); st.maxz = lb.max.z();
	} else {
		st.minx = std::min(st.minx, lb.min.x()); st.miny = std::min(st.miny, lb.min.y()); st.minz = std::min(st.minz, lb.min.z());
		st.maxx = std::max(st.maxx, lb.max.x()); st.maxy = std::max(st.maxy, lb.max.y()); st.maxz = std::max(st.maxz, lb.max.z());
	}
	++st.count;
}

BOIL_FORCE_INLINE void merge_pack_stat(CcdGridBuildParams &dst, bool &have_any, const PackChunkStats &st) noexcept {
	if (st.count == 0u) return;
	dst.sx += st.sx; dst.sy += st.sy; dst.sz += st.sz;
	dst.sx2 += st.sx2; dst.sy2 += st.sy2; dst.sz2 += st.sz2;
	dst.sum_ext += st.sum_ext;
	if (!have_any) {
		dst.minx = st.minx; dst.miny = st.miny; dst.minz = st.minz;
		dst.maxx = st.maxx; dst.maxy = st.maxy; dst.maxz = st.maxz;
		have_any = true;
	} else {
		dst.minx = std::min(dst.minx, st.minx); dst.miny = std::min(dst.miny, st.miny); dst.minz = std::min(dst.minz, st.minz);
		dst.maxx = std::max(dst.maxx, st.maxx); dst.maxy = std::max(dst.maxy, st.maxy); dst.maxz = std::max(dst.maxz, st.maxz);
	}
}

} // namespace

void ccd_commit_staged_positions(WorldCore &core, std::span<const uint8_t> skip_flags) noexcept {
	const auto active_slots = core.bodies.active_slots(); const auto mtypes = core.bodies.motion_types();
	const auto has_delta = core.scratch_has_pos_delta.span(); const auto pos_deltas = core.scratch_pos_deltas.span();
	auto positions = core.bodies.positions(); const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const uint8_t pd_gen = core.pos_delta_gen_cur;
	for (const uint32_t slot : active_slots) {
		if (slot < skip_flags.size() && skip_flags[slot] != 0u) continue;
		if (slot < has_delta.size() && has_delta[slot] == pd_gen && mtypes[slot] == kDynamic) positions[slot].advance(pos_deltas[slot]);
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
					swapped ? sub.sub_b : sub.sub_a, swapped ? sub.sub_a : sub.sub_b, sub.contact_point.translated((swapped ? va : vb) * (dt * exact_toi)), swapped ? -sub.normal : sub.normal, swapped ? kInvalidIndex : sub.material_id};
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
	core.scratch_ccd_vox_ext.clear();
	matter::SpacePos fast_origin = matter::SpacePos::origin();
	const bool include_all_active_in_fast = (ccd_count >= 64u && active_slots.size() >= core.bodies.nonstatic_count());
	bool have_fast_origin = false;
	double max_slow_disp = 0.0;
	uint32_t nonstatic_in_fast = 0u;

	// Reuse broadphase cached start-of-step bounds directly (eliminating redundant refresh_cached_bounds pass).
	const auto pack_fast_entry = [&](
		uint32_t s, WorldCore::CcdFastEntry &fe, geom::LocalBounds &lb,
		WorldCore::CcdFastHot &fh, WorldCore::CcdVoxelExt &ve) noexcept -> int {
		const spatial::SpaceBounds b0 = ccd_get_body_bounds(core, s);
		const geom::ShapeRecord *rec = core.shapes.find(shapes[s]);
		const math::SimdDVec3 lv = lin_vels[s], av = ang_vels[s];
		const spatial::SpaceBounds sw = (!b0.is_valid() || rec == nullptr) ? spatial::SpaceBounds::empty()
			: ((rec->kind == geom::ShapeKind::Sphere || av.length_sq() == 0.0)
				? spatial::SpaceBounds{b0.center.translated((lv * dt_sub) * 0.5), b0.half_extents + (lv * dt_sub).abs() * 0.5}
				: spatial::SweptCcd::compute_swept_bounds(core.bodies.positions()[s], core.bodies.rotations()[s], lv, av, dt_sub, rec->local_bounds));
		if (!sw.is_valid()) return 0;
		const math::SimdDVec3 dv = lv * dt_sub;
		const bool unb = ccd_is_rec_unbounded(core, s, rec);
		const double r_bound = unb ? 0.0 : ccd_body_bound_radius(*rec);
		fe = WorldCore::CcdFastEntry{s, dv.x(), dv.y(), dv.z(), r_bound, unb, sw};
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
						ccd_pack_effective_radius(static_cast<float>(r_bound), mc_f),
						static_cast<float>(dv.x()), static_cast<float>(dv.y()), static_cast<float>(dv.z()), s};
					const bool has_r = (rec != nullptr && rec->local_bounds.is_valid());
					ve = ccd_compute_voxel_ext(b0, rec, has_r, av, dv, dt_sub, sc_rel);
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
		WorldCore::CcdFastEntry fe{}; geom::LocalBounds lb{}; WorldCore::CcdFastHot fh{}; WorldCore::CcdVoxelExt ve{};
		const int kind = pack_fast_entry(s, fe, lb, fh, ve);
		if (kind == 1 && core.scratch_ccd_local_fast.try_push_back(fe) == ErrorCode::Ok) {
			if (core.scratch_ccd_bvh_bounds.try_push_back(lb) == ErrorCode::Ok) {
				if (core.scratch_ccd_hot.try_push_back(fh) == ErrorCode::Ok) {
					if (core.scratch_ccd_vox_ext.try_push_back(ve) == ErrorCode::Ok) {
						in_fast[s] = 1u;
						if (mtypes[s] != kStatic) ++nonstatic_in_fast;
						return;
					}
					core.scratch_ccd_hot.pop_back();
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

	CcdGridBuildParams grid_params{};
	bool have_stats = false;
	const std::size_t ac = active_slots.size();
	if (include_all_active_in_fast && ac >= 512u &&
	    core.scratch_ccd_local_fast.try_resize(ac) == ErrorCode::Ok &&
	    core.scratch_ccd_bvh_bounds.try_resize(ac) == ErrorCode::Ok &&
	    core.scratch_ccd_hot.try_resize(ac) == ErrorCode::Ok &&
	    core.scratch_ccd_vox_ext.try_resize(ac) == ErrorCode::Ok) {
		for (const uint32_t s : active_slots) {
			const spatial::SpaceBounds b0 = ccd_get_body_bounds(core, s);
			if (b0.is_valid()) { fast_origin = b0.center; have_fast_origin = true; break; }
		}
	}
	if (include_all_active_in_fast && ac >= 512u && have_fast_origin) {
		auto local_buf = core.scratch_ccd_local_fast.span();
		auto bvh_buf = core.scratch_ccd_bvh_bounds.span();
		auto hot_buf = core.scratch_ccd_hot.span();
		auto vox_buf = core.scratch_ccd_vox_ext.span();
		const uint32_t ac_u32 = static_cast<uint32_t>(ac);
		const uint32_t chunk_count = std::clamp<uint32_t>((ac_u32 + 127u) / 128u, 1u, WorldCore::kCcdGridMaxChunks);
		PackChunkStats chunk_stats[WorldCore::kCcdGridMaxChunks] = {};
		const substrate::JobTier pack_tier =
			(core.step_allow_all_cores && core.scheduler.should_use_all_cores(chunk_count, 2u))
				? substrate::JobTier::All : substrate::JobTier::Performance;

		// Fused parallel pack + per-chunk bounding/variance stats (eliminates serial stats pass and skips copy when all kind==1).
		core.scheduler.parallel_for(chunk_count, 1u, [&](uint32_t cb, uint32_t ce) noexcept {
			for (uint32_t ch = cb; ch < ce; ++ch) {
				const uint32_t begin = static_cast<uint32_t>((static_cast<uint64_t>(ch) * ac_u32) / chunk_count);
				const uint32_t end = static_cast<uint32_t>((static_cast<uint64_t>(ch + 1u) * ac_u32) / chunk_count);
				PackChunkStats st{};
				for (uint32_t i = begin; i < end; ++i) {
					const uint32_t s = active_slots[i];
					if (mtypes[s] == kStatic) {
						const double dl = lin_vels[s].length() * dt_sub;
						if (dl <= 0.25) {
							if (dl > st.max_slow_disp) st.max_slow_disp = dl;
							local_buf[i].slot = kInvalidIndex;
							st.all_kind1 = 0u;
							continue;
						}
					}
					const int kind = pack_fast_entry(s, local_buf[i], bvh_buf[i], hot_buf[i], vox_buf[i]);
					if (kind == 1) {
						in_fast[s] = 1u;
						if (mtypes[s] != kStatic) ++st.nonstatic_count;
						acc_pack_stat(st, bvh_buf[i]);
					} else if (kind == 0) {
						local_buf[i].slot = kInvalidIndex;
						st.all_kind1 = 0u;
					} else {
						hot_buf[i].slot = kInvalidIndex;
						st.all_kind1 = 0u;
					}
				}
				chunk_stats[ch] = st;
			}
		}, pack_tier);

		bool all_k1 = true;
		bool any_merged = false;
		for (uint32_t ch = 0u; ch < chunk_count; ++ch) {
			const PackChunkStats &st = chunk_stats[ch];
			max_slow_disp = std::max(max_slow_disp, st.max_slow_disp);
			nonstatic_in_fast += st.nonstatic_count;
			if (st.all_kind1 == 0u) all_k1 = false;
			merge_pack_stat(grid_params, any_merged, st);
		}
		if (!all_k1) {
			std::size_t write = 0u;
			for (std::size_t i = 0u; i < ac; ++i) {
				const WorldCore::CcdFastEntry fe = local_buf[i];
				if (fe.slot == kInvalidIndex) continue;
				if (hot_buf[i].slot == kInvalidIndex) {
					if (core.scratch_ccd_far_fast.try_push_back(fe) == ErrorCode::Ok) {
						in_fast[fe.slot] = 1u;
						if (mtypes[fe.slot] != kStatic) ++nonstatic_in_fast;
					}
					continue;
				}
				if (write != i) {
					local_buf[write] = fe;
					bvh_buf[write] = bvh_buf[i];
					hot_buf[write] = hot_buf[i];
					vox_buf[write] = vox_buf[i];
				}
				++write;
			}
			(void)core.scratch_ccd_local_fast.try_resize(write);
			(void)core.scratch_ccd_bvh_bounds.try_resize(write);
			(void)core.scratch_ccd_hot.try_resize(write);
			(void)core.scratch_ccd_vox_ext.try_resize(write);
			have_stats = (write > 0u) && any_merged;
		} else {
			have_stats = any_merged;
		}
	} else {
		core.scratch_ccd_local_fast.clear();
		core.scratch_ccd_bvh_bounds.clear();
		core.scratch_ccd_hot.clear();
		core.scratch_ccd_vox_ext.clear();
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
	if (!have_stats && bvh_bounds.size() >= 128u) {
		PackChunkStats st{};
		for (const geom::LocalBounds &lb : bvh_bounds) acc_pack_stat(st, lb);
		bool any_merged = false;
		grid_params = CcdGridBuildParams{};
		merge_pack_stat(grid_params, any_merged, st);
	}

	const bool all_nonstatic_in_fast = (nonstatic_in_fast == core.broadphase.dynamic_body_count() && nonstatic_in_fast == core.bodies.nonstatic_count());
	FastGridView fast_grid_view{};
	fast_grid_view.origin = fast_origin;
	fast_grid_view.all_nonstatic = all_nonstatic_in_fast;
	const bool use_fast_grid = (bvh_bounds.size() >= 128u) && build_ccd_fast_grid(core, grid_params, fast_grid_view);
	const bool have_fast_bvh = !use_fast_grid && (local_fast.size() >= 16u) &&
	                           core.scratch_ccd_bvh.build_fast_dynamic(bvh_bounds, core.scratch_ccd_bvh_scratch).ok();
	const FastGridView *fg_ptr = (all_nonstatic_in_fast && use_fast_grid) ? &fast_grid_view : nullptr;

	// Pass 0: parallel earliest-TOI sweep per fast body against start-of-step positions.
	auto sweep_range = [&](uint32_t begin, uint32_t end) noexcept {
		thread_local CcdVisitedBitset tl_sweep_seen;
		for (uint32_t idx = begin; idx < end; ++idx) {
			const uint32_t slot_a = core.scratch_ccd_slots[idx];
			spatial::CcdHit best{};
			const spatial::SpaceBounds bounds_a = ccd_get_body_bounds(core, slot_a);
			if (!bounds_a.is_valid()) { core.scratch_ccd_hits[idx] = best; continue; }
			const bool a_kin = (mtypes[slot_a] == kKinematic), bp_dyn = !all_nonstatic_in_fast;
			const math::SimdDVec3 disp = lin_vels[slot_a] * dt_sub;
			const CollisionMask bit_a = (layers[slot_a] < 64u) ? (1ull << layers[slot_a]) : 0ull;
			spatial::QueryFilter filter{masks[slot_a], core.bodies.handle_at_slot(slot_a), !a_kin, bp_dyn, !a_kin && bp_dyn};
			const geom::ShapeRecord *rec_a = core.shapes.find(shapes[slot_a]);
			const bool has_ra = (rec_a != nullptr && rec_a->local_bounds.is_valid() && !ccd_is_rec_unbounded(core, slot_a, rec_a));
			const double r_a = has_ra ? ccd_body_bound_radius(*rec_a) : 0.0;
			double best_t = 1.0, query_max_t = 1.0, best_toi_f64 = 1.0;

			auto test_candidate = [&](uint32_t slot_b, double &io_max_t, const spatial::SpaceBounds *pre_bounds_b) noexcept {
				if (slot_b == slot_a || slot_b >= body_count || (a_kin && mtypes[slot_b] != kDynamic)) return;
				const CollisionMask bit_b = (layers[slot_b] < 64u) ? (1ull << layers[slot_b]) : 0ull;
				if ((masks[slot_a] & bit_b) == 0ull || (masks[slot_b] & bit_a) == 0ull) return;
				if (!ccd_pair_can_collide(core, slot_a, slot_b)) return;
				const math::SimdDVec3 vb = lin_vels[slot_b];
				const geom::ShapeRecord *rec_b = core.shapes.find(shapes[slot_b]);
				if (!ccd_pair_needs_rel_vel(core, slot_b, rec_a, rec_b, lin_vels[slot_a], vb, dt_sub)) return;
				const spatial::SpaceBounds bounds_b = (pre_bounds_b != nullptr) ? *pre_bounds_b : ccd_get_body_bounds(core, slot_b);
				if (pre_bounds_b == nullptr && has_ra && rec_b != nullptr && rec_b->local_bounds.is_valid() && bounds_b.is_valid() && !ccd_is_rec_unbounded(core, slot_b, rec_b)) {
					const math::SimdDVec3 dp = bounds_a.center - bounds_b.center, dv = (lin_vels[slot_a] - vb) * dt_sub;
					const double vv = dv.length_sq(), t_star = (vv > 1.0e-18) ? std::clamp(-math::SimdDVec3::dot(dp, dv) / vv, 0.0, best_t) : 0.0;
					const double r_sum = r_a + ccd_body_bound_radius(*rec_b) + 0.05;
					if ((dp + dv * t_star).length_sq() > r_sum * r_sum) return;
				}
				double cand_toi_f64 = 1.0;
				spatial::CcdHit hit = ccd_sweep_pair_high_prec(core, slot_a, slot_b, dt_sub, bounds_a, bounds_b, best_t, cand_toi_f64);
				if (hit.initial_overlap && !hit.hit) {
					(void)ccd_promote_thin_wall_overlap(core, slot_a, slot_b, (lin_vels[slot_a] - vb) * dt_sub, hit, cand_toi_f64);
				}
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
						test_candidate(slot_b, io_max_t, nullptr);
					});
			}
			if (!local_fast.empty() || !far_fast.empty()) {
				const spatial::SpaceBounds swept_a = ccd_fast_swept_bounds(core, slot_a, bounds_a, rec_a, dt_sub);
				if (swept_a.is_valid()) {
					const double da_x = disp.x(), da_y = disp.y(), da_z = disp.z();
					auto test_fast = [&](const WorldCore::CcdFastEntry &fe) noexcept {
						if (fe.slot == slot_a || (!fe.unbounded && !swept_a.overlaps(fe.swept))) return;
						const spatial::SpaceBounds *pre_bb = nullptr;
						spatial::SpaceBounds bb_val{};
						if (has_ra && !fe.unbounded) {
							bb_val = ccd_get_body_bounds(core, fe.slot);
							const math::SimdDVec3 dp = bounds_a.center - bb_val.center;
							const double px = dp.x(), py = dp.y(), pz = dp.z();
							const double vx = da_x - fe.d_x, vy = da_y - fe.d_y, vz = da_z - fe.d_z, vv = vx * vx + vy * vy + vz * vz;
							const double t_star = (vv > 1.0e-18) ? std::clamp(-(px * vx + py * vy + pz * vz) / vv, 0.0, best_t) : 0.0;
							const double cx = px + vx * t_star, cy = py + vy * t_star, cz = pz + vz * t_star, r_sum = r_a + fe.bound_r + 0.05;
							if (cx * cx + cy * cy + cz * cz > r_sum * r_sum) return;
							pre_bb = &bb_val;
						}
						test_candidate(fe.slot, query_max_t, pre_bb);
					};
					if (!local_fast.empty()) {
						const math::SimdDVec3 rc = swept_a.center - fast_origin;
						const double mc = std::max({std::abs(rc.x()), std::abs(rc.y()), std::abs(rc.z())});
						const double mh = std::max({swept_a.half_extents.x(), swept_a.half_extents.y(), swept_a.half_extents.z()});
						if ((use_fast_grid || have_fast_bvh) && mc <= 2.0 * kCcdLocalRange && mh <= 2.0 * kCcdLocalRange) {
							const math::SimdDVec3 s_rc = bounds_a.center - fast_origin;
							const math::SimdDVec3 ext = ccd_compute_fast_query_ext(bounds_a, rec_a, has_ra, ang_vels[slot_a], disp, dt_sub, s_rc);
							if (use_fast_grid) {
								ccd_query_fast_grid_with_bitset(fast_grid_view, slot_a, s_rc, disp, ext, has_ra, r_a, best_t, 0.0f, 1.0f,
									tl_sweep_seen, nullptr, [&](uint32_t fi) noexcept { test_fast(local_fast[fi]); });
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
		all_nonstatic_in_fast, fast_origin, max_slow_disp,
		core.scratch_ccd_handled.span(), in_fast};
	resolve_ccd_waves(wave_ctx);
}

void compute_ccd_point_response(
	const WorldCore &core, uint32_t slot_a, bool upd_a, uint32_t slot_b, bool upd_b,
	const matter::SpacePos &contact_point, const math::SimdDVec3 &n_ab, double e,
	const math::SimdDVec3 &va, const math::SimdDVec3 &vb,
	const math::SimdDVec3 &wa, const math::SimdDVec3 &wb,
	math::SimdDVec3 &out_va, math::SimdDVec3 &out_vb,
	math::SimdDVec3 &out_wa, math::SimdDVec3 &out_wb) noexcept {
	const auto dofs = core.bodies.dof_masks();
	const auto inv_masses = core.bodies.inv_masses();
	const auto inv_inertias = core.bodies.inv_inertia_diags();
	const auto positions = core.bodies.positions();
	const auto rotations = core.bodies.rotations();
	const auto inertia_rots = core.bodies.inertia_rots();
	const uint8_t dof_a = dofs[slot_a], dof_b = upd_b ? dofs[slot_b] : uint8_t{0u};
	out_va = va; out_vb = vb; out_wa = wa; out_wb = wb;

	auto can_rel_dyn = [](uint8_t dof, const math::SimdDVec3 &n) noexcept -> bool {
		const uint8_t lin = dof & matter::kDofTranslationMask;
		if (lin == matter::kDofTranslationMask) return true;
		if (lin == 0u) return false;
		const double free_sq = ccd_mask_linear_dof(n, lin).length_sq();
		return free_sq > 1.0e-12 && std::max(0.0, n.length_sq() - free_sq) <= 1.0e-10;
	};
	if (core.enable_relativity) {
		const bool a_has = upd_a && inv_masses[slot_a] > 0.0f, b_has = upd_b && inv_masses[slot_b] > 0.0f;
		bool da = a_has && can_rel_dyn(dof_a, n_ab), db = b_has && can_rel_dyn(dof_b, n_ab);
		if (a_has && !b_has && !da && ccd_mask_linear_dof(n_ab, dof_a).length_sq() > 1.0e-12) da = true;
		else if (!a_has && b_has && !db && ccd_mask_linear_dof(n_ab, dof_b).length_sq() > 1.0e-12) db = true;
		const rigid::RelativisticCollisionResult rel = rigid::resolve_relativistic_pair_collision(
			va, da ? (1.0 / static_cast<double>(inv_masses[slot_a])) : 0.0, da,
			vb, db ? (1.0 / static_cast<double>(inv_masses[slot_b])) : 0.0, db, n_ab, e, core.speed_of_light);
		if (rel.resolved) {
			if (da) out_va = ccd_mask_linear_dof(rel.new_vel_a, dof_a);
			if (db) out_vb = ccd_mask_linear_dof(rel.new_vel_b, dof_b);
		}
		return;
	}

	auto apply_inv_i = [&](uint32_t s, const math::SimdDVec3 &tau, uint8_t dof) noexcept -> math::SimdDVec3 {
		const math::DQuat q_eff = (rotations[s] * math::DQuat::from_quat_f32(inertia_rots[s])).normalized();
		const math::SimdDVec3 loc = q_eff.inv_rotate(ccd_mask_angular_dof(tau, dof));
		const math::SimdVec3 ii = inv_inertias[s];
		return ccd_mask_angular_dof(q_eff.rotate(math::SimdDVec3(
			loc.x() * static_cast<double>(ii.x()),
			loc.y() * static_cast<double>(ii.y()),
			loc.z() * static_cast<double>(ii.z()))), dof);
	};
	// Single-point GJK TOI on flat/parallel faces picks an arbitrary support corner; project
	// tangential coordinates onto the centroid of the two TOI bounds' tangential overlap so
	// face-on hits do not get spurious corner spin while genuine off-center hits conserve L exactly.
	matter::SpacePos eff_cp = contact_point;
	const bool b_valid = (slot_b < core.bodies.size());
	const spatial::SpaceBounds ba = compute_body_space_bounds(core, slot_a);
	const spatial::SpaceBounds bb = b_valid ? compute_body_space_bounds(core, slot_b) : spatial::SpaceBounds::empty();
	const geom::ShapeRecord *rec_b = b_valid ? core.shapes.find(core.bodies.shapes()[slot_b]) : nullptr;
	const bool b_unbounded = !b_valid || !bb.is_valid() || ccd_is_rec_unbounded(core, slot_b, rec_b);
	if (ba.is_valid()) {
		const math::SimdDVec3 n = n_ab.normalized_or(math::SimdDVec3::unit_y());
		const math::SimdDVec3 ref_ax = (std::abs(n.y()) < 0.9) ? math::SimdDVec3::unit_y() : math::SimdDVec3::unit_x();
		const math::SimdDVec3 t1 = math::SimdDVec3::cross(n, ref_ax).normalized_or(math::SimdDVec3::unit_x());
		const math::SimdDVec3 t2 = math::SimdDVec3::cross(n, t1).normalized_or(math::SimdDVec3::unit_z());
		const math::SimdDVec3 ca = ba.center - contact_point;
		const double ra1 = math::SimdDVec3::dot(ba.half_extents, t1.abs());
		const double ra2 = math::SimdDVec3::dot(ba.half_extents, t2.abs());
		double lo1 = math::SimdDVec3::dot(ca, t1) - ra1, hi1 = math::SimdDVec3::dot(ca, t1) + ra1;
		double lo2 = math::SimdDVec3::dot(ca, t2) - ra2, hi2 = math::SimdDVec3::dot(ca, t2) + ra2;
		if (!b_unbounded) {
			const math::SimdDVec3 cb = bb.center - contact_point;
			const double rb1 = math::SimdDVec3::dot(bb.half_extents, t1.abs());
			const double rb2 = math::SimdDVec3::dot(bb.half_extents, t2.abs());
			const double blo1 = math::SimdDVec3::dot(cb, t1) - rb1, bhi1 = math::SimdDVec3::dot(cb, t1) + rb1;
			const double blo2 = math::SimdDVec3::dot(cb, t2) - rb2, bhi2 = math::SimdDVec3::dot(cb, t2) + rb2;
			if (std::max(lo1, blo1) <= std::min(hi1, bhi1)) { lo1 = std::max(lo1, blo1); hi1 = std::min(hi1, bhi1); }
			if (std::max(lo2, blo2) <= std::min(hi2, bhi2)) { lo2 = std::max(lo2, blo2); hi2 = std::min(hi2, bhi2); }
		}
		double u1 = 0.5 * (lo1 + hi1), u2 = 0.5 * (lo2 + hi2);
		if (!upd_b && upd_a) {
			// Against a static/kinematic surface, clamp the dynamic COM into the tangential
			// support footprint (exact center of pressure for flat/OffsetCom impacts).
			const math::SimdDVec3 pa = positions[slot_a] - contact_point;
			u1 = std::clamp(math::SimdDVec3::dot(pa, t1), lo1, hi1);
			u2 = std::clamp(math::SimdDVec3::dot(pa, t2), lo2, hi2);
		}
		eff_cp = contact_point.translated(t1 * u1 + t2 * u2);
	}
	const math::SimdDVec3 ra = upd_a ? (eff_cp - positions[slot_a]) : math::SimdDVec3::zero();
	const math::SimdDVec3 rb = upd_b ? (eff_cp - positions[slot_b]) : math::SimdDVec3::zero();
	const math::SimdDVec3 va_pt = va + (upd_a ? math::SimdDVec3::cross(wa, ra) : math::SimdDVec3::zero());
	const math::SimdDVec3 vb_pt = vb + (upd_b ? math::SimdDVec3::cross(wb, rb) : math::SimdDVec3::zero());
	const double vn = math::SimdDVec3::dot(va_pt - vb_pt, n_ab);
	if (vn <= 0.0) return;

	const math::SimdDVec3 rna = upd_a ? ccd_mask_angular_dof(math::SimdDVec3::cross(ra, n_ab), dof_a) : math::SimdDVec3::zero();
	const math::SimdDVec3 rnb = upd_b ? ccd_mask_angular_dof(math::SimdDVec3::cross(rb, n_ab), dof_b) : math::SimdDVec3::zero();
	const math::SimdDVec3 ia_rna = upd_a ? apply_inv_i(slot_a, rna, dof_a) : math::SimdDVec3::zero();
	const math::SimdDVec3 ib_rnb = upd_b ? apply_inv_i(slot_b, rnb, dof_b) : math::SimdDVec3::zero();
	const double inv_a = upd_a ? (static_cast<double>(inv_masses[slot_a]) * ccd_mask_linear_dof(n_ab, dof_a).length_sq() + math::SimdDVec3::dot(rna, ia_rna)) : 0.0;
	const double inv_b = upd_b ? (static_cast<double>(inv_masses[slot_b]) * ccd_mask_linear_dof(n_ab, dof_b).length_sq() + math::SimdDVec3::dot(rnb, ib_rnb)) : 0.0;
	const double inv_sum = inv_a + inv_b;
	if (inv_sum > 1.0e-12) {
		const double j = (1.0 + e) * vn / inv_sum;
		if (upd_a) {
			out_va = va - ccd_mask_linear_dof(n_ab * (j * static_cast<double>(inv_masses[slot_a])), dof_a);
			out_wa = wa - ia_rna * j;
		}
		if (upd_b) {
			out_vb = vb + ccd_mask_linear_dof(n_ab * (j * static_cast<double>(inv_masses[slot_b])), dof_b);
			out_wb = wb + ib_rnb * j;
		}
	}
}

} // namespace boil::world

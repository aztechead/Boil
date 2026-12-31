// Boil Physics Engine — Layer 5 Parallel Virtual Character Controller
// SPDX-License-Identifier: MIT

#include "L5_actors/character/character_controller.hpp"

#include "L2_geometry/primitives.hpp"
#include "L3_matter/gravity_field.hpp"
#include "L3_matter/reference_frame.hpp"
#include "L4_spatial/query_engine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace boil::actors {
namespace {

using geom::ConvexPrimitive;
using math::DQuat;
using math::SimdDVec3;
using math::SimdVec3;
using matter::BodyStore;
using matter::MotionType;
using matter::SpacePos;
using spatial::CcdHit;
using spatial::QueryEngine;
using spatial::SpaceBounds;
using spatial::SpaceBroadphase;

constexpr double kMinDispLen = 1.0e-6;
constexpr uint32_t kInlineCandidateCap = 256u;

struct CandidateScratch {
	uint32_t inline_slots[kInlineCandidateCap]{};
	uint32_t inline_count = 0u;
	bool overflowed = false;
	core::AlignedBuffer<uint32_t> heap_slots;

	void gather(const SpaceBounds &bounds, const spatial::QueryFilter &filter, const SpaceBroadphase &bp) noexcept {
		inline_count = 0u;
		overflowed = false;
		heap_slots.clear();
		bp.query_aabb(bounds, filter, [&](uint32_t slot) noexcept {
			if (!overflowed && inline_count < kInlineCandidateCap) {
				inline_slots[inline_count++] = slot;
				return;
			}
			if (!overflowed) {
				overflowed = true;
				(void)heap_slots.try_reserve(kInlineCandidateCap * 2u);
				for (uint32_t i = 0u; i < inline_count; ++i) (void)heap_slots.try_push_back(inline_slots[i]);
			}
			(void)heap_slots.try_push_back(slot);
		});
		if (overflowed) std::sort(heap_slots.begin(), heap_slots.end());
		else std::sort(inline_slots, inline_slots + inline_count);
	}

	[[nodiscard]] std::span<const uint32_t> span() const noexcept {
		return overflowed
			? std::span<const uint32_t>(heap_slots.data(), heap_slots.size())
			: std::span<const uint32_t>(inline_slots, inline_count);
	}
};

[[nodiscard]] SimdDVec3 capsule_half_extents(const CharacterConfig &cfg, const SimdDVec3 &up) noexcept {
	const SimdDVec3 abs_up = up.abs();
	const double hh = static_cast<double>(std::max(0.0f, cfg.half_height));
	const double r = static_cast<double>(std::max(0.0f, cfg.radius));
	return abs_up * hh + SimdDVec3::splat(r);
}

[[nodiscard]] SpaceBounds make_sweep_bounds(
	const SpacePos &start,
	const SimdDVec3 &disp,
	const SimdDVec3 &half_extents,
	double pad) noexcept {
	SpaceBounds b = SpaceBounds::from_center_extents(start, half_extents);
	b.expand_to_include(SpaceBounds::from_center_extents(start.translated(disp), half_extents));
	b.pad(pad);
	return b;
}

struct SupportKinematics {
	SimdDVec3 linear_vel = SimdDVec3::zero();
	SimdDVec3 angular_vel = SimdDVec3::zero();
	SpacePos pivot = SpacePos::origin();

	[[nodiscard]] SimdDVec3 point_velocity(const SpacePos &world_point) const noexcept {
		return linear_vel + SimdDVec3::cross(angular_vel, world_point - pivot);
	}
};

[[nodiscard]] SupportKinematics compute_body_kinematics(
	uint32_t slot,
	const BodyStore &bodies,
	const matter::ReferenceFrameTree *frames) noexcept {
	SupportKinematics out{};
	if (slot >= bodies.size()) return out;
	const uint8_t mt = bodies.motion_types()[slot];
	const bool is_static = (mt == static_cast<uint8_t>(MotionType::Static));
	if (!is_static) {
		out.pivot = bodies.positions()[slot];
		out.linear_vel = bodies.linear_velocities()[slot];
		out.angular_vel = bodies.angular_velocities()[slot];
	}
	if (frames != nullptr) {
		const FrameHandle fh = bodies.frames()[slot];
		const bool needs_frame_vel = is_static ||
			(mt == static_cast<uint8_t>(MotionType::Kinematic) &&
			 out.linear_vel.length_sq() == 0.0 && out.angular_vel.length_sq() == 0.0);
		if (fh.is_valid() && needs_frame_vel) {
			if (const Result<matter::FrameWorldState> ws = frames->world_state(fh); ws.ok()) {
				out.pivot = ws.value().origin;
				out.linear_vel = ws.value().vel;
				out.angular_vel = ws.value().orientation.rotate(ws.value().omega_local);
			}
		}
	}
	return out;
}

struct SweepContext {
	const CharacterConfig &cfg;
	ConvexPrimitive capsule;
	DQuat capsule_rot;
	SimdDVec3 up;
	SimdDVec3 half_extents;
	double skin;
	double cos_max_slope;
	const BodyStore &bodies;
	const geom::ShapeStore &shapes;
	const SpaceBroadphase &bp;
	CandidateScratch &scratch;
};

[[nodiscard]] bool refine_zero_toi_normal(const CcdHit &hit, const SpacePos &pos, const SweepContext &ctx, SimdDVec3 &io_surf_n) noexcept {
	if (hit.toi > 1.0e-4f || hit.slot_b >= ctx.bodies.size()) return false;
	const uint32_t single[1] = {hit.slot_b};
	const double hh = static_cast<double>(std::max(0.0f, ctx.cfg.half_height));
	const double max_d = static_cast<double>(ctx.cfg.radius) + static_cast<double>(ctx.cfg.skin_width) + 0.08;
	const SpacePos refs[3] = {pos.translated(-ctx.up * hh), pos, pos.translated(ctx.up * hh)};
	bool found = false;
	double best_d = 1.0e30;
	SimdDVec3 best_n = io_surf_n;
	for (const SpacePos &rp : refs) {
		const spatial::SpaceRayHit cp = QueryEngine::closest_point(
			rp, max_d, ctx.cfg.query_filter, ctx.bodies, ctx.shapes, std::span<const uint32_t>(single, 1u));
		if (cp.hit && cp.t < best_d) {
			best_d = cp.t;
			const SimdDVec3 diff = rp - cp.point;
			best_n = (diff.length_sq() > 1.0e-10) ? diff.normalized() : SimdDVec3::from_vec3f(cp.normal).normalized_or(io_surf_n);
			found = true;
		}
	}
	if (found) io_surf_n = best_n;
	return found;
}

[[nodiscard]] CcdHit sweep_capsule(const SweepContext &ctx, const SpacePos &start, const SimdDVec3 &disp) noexcept {
	const double disp_len = disp.length();
	if (disp_len <= kMinDispLen) return CcdHit{};
	const SpaceBounds bounds = make_sweep_bounds(start, disp, ctx.half_extents, ctx.skin + 0.05);
	ctx.scratch.gather(bounds, ctx.cfg.query_filter, ctx.bp);
	const std::span<const uint32_t> cands = ctx.scratch.span();
	if (cands.empty()) return CcdHit{};
	CcdHit hit = QueryEngine::shape_cast_closest(
		ctx.capsule, start, ctx.capsule_rot, disp, ctx.cfg.query_filter, ctx.bodies, ctx.shapes, cands);
	if (hit.hit && hit.toi <= 1.0e-4f && !hit.initial_overlap) {
		// Refine degenerate zero-TOI GJK fallback normals and drop separating/grazing false hits.
		SimdDVec3 surf_n = (-SimdDVec3::from_vec3f(hit.normal)).normalized_or(ctx.up);
		if (refine_zero_toi_normal(hit, start, ctx, surf_n)) {
			if (SimdDVec3::dot(disp / disp_len, surf_n) >= -1.0e-4) return CcdHit{};
			hit.normal = (-surf_n).to_vec3f();
		}
	}
	return hit;
}

[[nodiscard]] bool depenetrate_slot(
	const SweepContext &ctx, const SpacePos &pos, uint32_t slot, const spatial::QueryFilter &filter,
	double max_push, SimdDVec3 &out_normal, double &out_push) noexcept {
	if (slot >= ctx.bodies.size()) return false;
	const uint32_t single[1] = {slot};
	const double hh = static_cast<double>(std::max(0.0f, ctx.cfg.half_height));
	const double r = static_cast<double>(std::max(0.0f, ctx.cfg.radius));
	const double max_d = std::max(0.5, r * 3.0);
	const SpacePos refs[3] = {pos.translated(-ctx.up * hh), pos, pos.translated(ctx.up * hh)};
	bool found = false;
	double best_sd = r - 1.0e-4;
	SimdDVec3 best_n = ctx.up;
	for (const SpacePos &rp : refs) {
		const spatial::SpaceRayHit cp = QueryEngine::closest_point(
			rp, max_d, filter, ctx.bodies, ctx.shapes, std::span<const uint32_t>(single, 1u));
		if (!cp.hit) continue;
		const SimdDVec3 n = SimdDVec3::from_vec3f(cp.normal).normalized_or(ctx.up);
		const double sd = SimdDVec3::dot(rp - cp.point, n);
		if (sd < best_sd) {
			best_sd = sd;
			best_n = n;
			found = true;
		}
	}
	if (!found) return false;
	out_normal = best_n;
	out_push = std::clamp((r + ctx.skin) - best_sd, 0.0, max_push);
	return out_push > 1.0e-5;
}

[[nodiscard]] bool capsule_has_penetration(const SweepContext &ctx, const SpacePos &pos) noexcept {
	spatial::QueryFilter filter = ctx.cfg.query_filter;
	filter.include_dynamic = false;
	if (!filter.include_static && !filter.include_kinematic) return false;
	const SpaceBounds bounds = SpaceBounds::from_center_extents(pos, ctx.half_extents + SimdDVec3::splat(ctx.skin + 0.05));
	ctx.scratch.gather(bounds, filter, ctx.bp);
	SimdDVec3 n{};
	double push = 0.0;
	for (const uint32_t slot : ctx.scratch.span()) {
		if (depenetrate_slot(ctx, pos, slot, filter, 1.0, n, push) && push > ctx.skin + 2.0e-3) return true;
	}
	return false;
}

void depenetrate_capsule(const SweepContext &ctx, SpacePos &io_pos) noexcept {
	spatial::QueryFilter filter = ctx.cfg.query_filter;
	filter.include_dynamic = false;
	if (!filter.include_static && !filter.include_kinematic) return;
	const double r = static_cast<double>(std::max(0.0f, ctx.cfg.radius));
	const double pad = std::max(0.5, r * 2.0);
	const double max_push = std::max(0.5, r * 4.0) + ctx.skin;
	for (uint32_t pass = 0u; pass < 4u; ++pass) {
		ctx.scratch.gather(SpaceBounds::from_center_extents(io_pos, ctx.half_extents + SimdDVec3::splat(pad)), filter, ctx.bp);
		bool moved = false;
		for (const uint32_t slot : ctx.scratch.span()) {
			SimdDVec3 n{};
			double push = 0.0;
			if (depenetrate_slot(ctx, io_pos, slot, filter, max_push, n, push)) {
				io_pos.advance(n * push);
				moved = true;
			}
		}
		if (!moved) break;
	}
}

void push_plane_unique(SimdDVec3 *normals, uint32_t &io_count, const SimdDVec3 &n) noexcept {
	for (uint32_t i = 0u; i < io_count; ++i) {
		if (SimdDVec3::dot(normals[i], n) > 0.999) return;
	}
	if (io_count < 8u) normals[io_count++] = n;
}

struct GroundProbeResult {
	GroundState state = GroundState::InAir;
	BodyHandle body = BodyHandle::invalid();
	uint32_t slot = kInvalidIndex;
	SpacePos point = SpacePos::origin();
	SimdDVec3 normal = SimdDVec3::unit_y();
	double hit_dist = 0.0;
	bool hit = false;
	bool initial_overlap = false;
};

[[nodiscard]] GroundProbeResult probe_ground(const SweepContext &ctx, const SpacePos &pos, double probe_dist) noexcept {
	GroundProbeResult out{};
	out.normal = ctx.up;
	if (probe_dist <= kMinDispLen) return out;
	const CcdHit hit = sweep_capsule(ctx, pos, -ctx.up * probe_dist);
	if (!hit.hit) return out;
	// CcdHit::normal points A -> B (into obstacle); negate for outward surface normal.
	const SimdDVec3 surf_n = (-SimdDVec3::from_vec3f(hit.normal)).normalized_or(ctx.up);
	const double ndu = SimdDVec3::dot(surf_n, ctx.up);
	if (ndu <= 0.0) return out;
	out.hit = true;
	out.initial_overlap = hit.initial_overlap;
	out.slot = hit.slot_b;
	out.body = (hit.slot_b < ctx.bodies.size()) ? ctx.bodies.handle_at_slot(hit.slot_b) : BodyHandle::invalid();
	out.point = hit.contact_point;
	out.normal = surf_n;
	out.hit_dist = static_cast<double>(hit.toi) * probe_dist;
	out.state = (ndu >= ctx.cos_max_slope) ? GroundState::OnGround : GroundState::OnSteepGround;
	return out;
}

void set_ground_from_probe(
	CharacterVirtual &ch,
	const GroundProbeResult &g,
	const BodyStore &bodies,
	const matter::ReferenceFrameTree *frames,
	bool track_vel) noexcept {
	ch.ground_state = g.state;
	ch.support_body = g.body;
	ch.support_slot = g.slot;
	ch.ground_point = g.point;
	ch.ground_normal = g.normal.to_vec3f();
	ch.ground_velocity = track_vel ? compute_body_kinematics(g.slot, bodies, frames).point_velocity(g.point) : SimdDVec3::zero();
}

void set_air_state(CharacterVirtual &ch, const SimdDVec3 &up) noexcept {
	ch.ground_state = GroundState::InAir;
	ch.support_body = BodyHandle::invalid();
	ch.support_slot = kInvalidIndex;
	ch.ground_normal = up.to_vec3f();
	ch.ground_velocity = SimdDVec3::zero();
}

void record_push_impulse(
	uint32_t character_index, const CharacterConfig &cfg, double dt, const CcdHit &hit,
	const SimdDVec3 &surf_normal, const SimdDVec3 &move_vel, const BodyStore &bodies,
	CharacterPushImpulse *out_pushes, uint32_t max_pushes, uint32_t &io_push_count) noexcept {
	if (out_pushes == nullptr || hit.slot_b >= bodies.size() || dt <= 0.0) return;
	if (bodies.motion_types()[hit.slot_b] != static_cast<uint8_t>(MotionType::Dynamic)) return;
	const double inv_m = static_cast<double>(bodies.inv_masses()[hit.slot_b]);
	const double m_char = (std::isfinite(cfg.mass) && cfg.mass > 0.0f) ? static_cast<double>(cfg.mass) : 0.0;
	if (inv_m <= 1.0e-12 || m_char <= 0.0) return;
	const SimdDVec3 push_dir = -surf_normal;
	const double approach_speed = SimdDVec3::dot(move_vel, push_dir);
	if (approach_speed <= 1.0e-3) return;
	const SimdDVec3 r_off = hit.contact_point - bodies.positions()[hit.slot_b];
	const SimdDVec3 target_vel = bodies.linear_velocities()[hit.slot_b] +
		SimdDVec3::cross(bodies.angular_velocities()[hit.slot_b], r_off);
	const double rel_speed = SimdDVec3::dot(move_vel - target_vel, push_dir);
	if (rel_speed <= 1.0e-3) return;
	const double m_target = 1.0 / inv_m;
	const double m_reduced = (m_char * m_target) / (m_char + m_target);
	const double capped_speed = std::min({rel_speed, approach_speed, 4.0});
	const double j_push = static_cast<double>(cfg.push_strength) * (m_char / 75.0) * dt * capped_speed;
	const double j_cap = std::min(static_cast<double>(cfg.max_push_impulse), m_reduced * capped_speed);
	const double mag = std::clamp(std::min(j_push, j_cap), 0.0, j_cap);
	if (mag <= 1.0e-6) return;
	const BodyHandle target = bodies.handle_at_slot(hit.slot_b);
	for (uint32_t i = 0u; i < io_push_count; ++i) {
		if (out_pushes[i].target == target) {
			if (mag > out_pushes[i].impulse.length()) {
				out_pushes[i] = CharacterPushImpulse{target, push_dir * mag, r_off, character_index};
			}
			return;
		}
	}
	if (io_push_count < max_pushes) {
		out_pushes[io_push_count++] = CharacterPushImpulse{target, push_dir * mag, r_off, character_index};
	}
}

[[nodiscard]] SimdDVec3 slide_along_planes(
	const SimdDVec3 &rem_disp, const SimdDVec3 *normals, uint32_t plane_count,
	const SimdDVec3 &up, double cos_max_slope, bool allow_upward_slope_climb) noexcept {
	if (plane_count == 0u) return rem_disp;
	SimdDVec3 out = rem_disp;
	const SimdDVec3 &n_last = normals[plane_count - 1u];
	const double ndu = SimdDVec3::dot(n_last, up);
	const double orig_up = SimdDVec3::dot(rem_disp, up);
	const double max_up = allow_upward_slope_climb ? std::max(0.0, orig_up) : 0.0;
	const bool is_steep = (ndu > 0.0 && ndu < cos_max_slope);

	if (is_steep) {
		// Always block horizontal push into steep ramps so jumping never converts horizontal push into climbing.
		const SimdDVec3 n_horiz = (n_last - up * ndu).normalized_or(n_last);
		if (const double vn_h = SimdDVec3::dot(out, n_horiz); vn_h < 0.0) out -= n_horiz * vn_h;
		if (const double vu = SimdDVec3::dot(out, up); vu > max_up) out -= up * (vu - max_up);
		if (const double vn = SimdDVec3::dot(out, n_last); vn < 0.0) out -= n_last * vn;
		if (const double vu = SimdDVec3::dot(out, up); vu > max_up) out -= up * (vu - max_up);
	} else if (const double vn = SimdDVec3::dot(out, n_last); vn < 0.0) {
		out -= n_last * vn;
	}

	if (plane_count >= 2u) {
		const SimdDVec3 &n_prev = normals[plane_count - 2u];
		const double prev_ndu = SimdDVec3::dot(n_prev, up);
		const bool any_steep = is_steep || (prev_ndu > 0.0 && prev_ndu < cos_max_slope);
		const SimdDVec3 crease = SimdDVec3::cross(n_prev, n_last);
		if (const double c_sq = crease.length_sq(); c_sq > 1.0e-6) {
			const SimdDVec3 crease_dir = crease / std::sqrt(c_sq);
			if (SimdDVec3::dot(out, n_prev) < -1.0e-6) {
				out = crease_dir * SimdDVec3::dot(rem_disp, crease_dir);
				if (any_steep) {
					if (is_steep) {
						const SimdDVec3 nh = (n_last - up * ndu).normalized_or(n_last);
						if (const double vn_h = SimdDVec3::dot(out, nh); vn_h < 0.0) out -= nh * vn_h;
					}
					if (prev_ndu > 0.0 && prev_ndu < cos_max_slope) {
						const SimdDVec3 nh = (n_prev - up * prev_ndu).normalized_or(n_prev);
						if (const double vn_h = SimdDVec3::dot(out, nh); vn_h < 0.0) out -= nh * vn_h;
					}
					if (const double vu = SimdDVec3::dot(out, up); vu > max_up) out -= up * (vu - max_up);
				}
			}
		} else if (SimdDVec3::dot(n_prev, n_last) < -0.5) {
			return SimdDVec3::zero();
		}
	}
	if (plane_count >= 3u) {
		for (uint32_t i = 0u; i + 1u < plane_count; ++i) {
			if (SimdDVec3::dot(out, normals[i]) < -1.0e-5) return SimdDVec3::zero();
		}
	}
	return out;
}

[[nodiscard]] bool try_walk_stairs(
	const SweepContext &ctx, const SpacePos &step_base_pos, const SpacePos &pre_pos, const SimdDVec3 &horiz_rem,
	SpacePos &out_land_pos, GroundProbeResult &out_land_ground) noexcept {
	const double max_step = static_cast<double>(ctx.cfg.max_step_height);
	const double horiz_len = horiz_rem.length();
	if (max_step <= kMinDispLen || horiz_len <= kMinDispLen) return false;
	const SimdDVec3 horiz_dir = horiz_rem / horiz_len;

	// 1. Cast upward by max_step_height first so overhanging ceilings block stair climbing.
	const CcdHit up_hit = sweep_capsule(ctx, pre_pos, ctx.up * max_step);
	if (up_hit.hit && up_hit.initial_overlap) return false;
	const double step_up_dist = up_hit.hit ? std::max(0.0, static_cast<double>(up_hit.toi) * max_step - ctx.skin) : max_step;
	if (step_up_dist <= 1.0e-3) return false;
	const SpacePos raised_pos = pre_pos.translated(ctx.up * step_up_dist);

	// 2. Sweep horizontally over the obstacle.
	const CcdHit fwd_hit = sweep_capsule(ctx, raised_pos, horiz_rem);
	if (fwd_hit.hit && fwd_hit.initial_overlap) return false;
	const double fwd_dist = fwd_hit.hit ? std::max(0.0, static_cast<double>(fwd_hit.toi) * horiz_len - ctx.skin) : horiz_len;
	if (fwd_dist <= 1.0e-3) return false;
	const SpacePos fwd_pos = raised_pos.translated(horiz_dir * fwd_dist);

	// 3. Step back down and strictly enforce final step height <= max_step_height & ceiling clearance.
	const double down_dist = step_up_dist + static_cast<double>(ctx.cfg.stick_to_floor_dist) + ctx.skin;
	const GroundProbeResult land = probe_ground(ctx, fwd_pos, down_dist);
	if (!land.hit || land.initial_overlap) return false;
	const double land_backoff = ctx.skin / std::max(0.4, SimdDVec3::dot(land.normal, ctx.up));
	const SpacePos land_pos = fwd_pos.translated(-ctx.up * std::max(0.0, land.hit_dist - land_backoff));
	const double foot_offset = static_cast<double>(std::max(0.0f, ctx.cfg.half_height) + std::max(0.0f, ctx.cfg.radius));
	const double step_h_pre = SimdDVec3::dot(land_pos - pre_pos, ctx.up);
	const double step_h_base = SimdDVec3::dot(land_pos - step_base_pos, ctx.up);
	const double land_surf_h = SimdDVec3::dot(land.point - pre_pos, ctx.up) + foot_offset;
	if (step_h_pre > max_step + 1.0e-4 || step_h_base > max_step + 1.0e-4 ||
	    step_h_pre > step_up_dist + 1.0e-4 || land_surf_h > max_step + ctx.skin + 1.0e-3) {
		return false;
	}
	if (capsule_has_penetration(ctx, land_pos)) return false;

	if (land.state == GroundState::OnGround) {
		out_land_pos = land_pos;
		out_land_ground = land;
		return true;
	}

	// Probe ahead by capsule radius to distinguish a flat stair top from a steep ramp.
	const double test_fwd = std::max(horiz_len, static_cast<double>(ctx.cfg.radius) + ctx.skin);
	const CcdHit test_hit = sweep_capsule(ctx, raised_pos, horiz_dir * test_fwd);
	if (test_hit.hit && test_hit.initial_overlap) return false;
	const double test_dist = test_hit.hit ? std::max(0.0, static_cast<double>(test_hit.toi) * test_fwd - ctx.skin) : test_fwd;
	if (test_dist <= fwd_dist + 1.0e-3) return false;
	const SpacePos confirm_start = raised_pos.translated(horiz_dir * test_dist);
	const GroundProbeResult confirm = probe_ground(ctx, confirm_start, down_dist);
	if (!confirm.hit || confirm.initial_overlap || confirm.state != GroundState::OnGround) return false;
	const SpacePos confirm_pos = confirm_start.translated(-ctx.up * std::max(0.0, confirm.hit_dist - ctx.skin));
	const double c_h_pre = SimdDVec3::dot(confirm_pos - pre_pos, ctx.up);
	const double c_h_base = SimdDVec3::dot(confirm_pos - step_base_pos, ctx.up);
	const double confirm_surf_h = SimdDVec3::dot(confirm.point - pre_pos, ctx.up) + foot_offset;
	if (c_h_pre > max_step + 1.0e-4 || c_h_base > max_step + 1.0e-4 ||
	    c_h_pre > step_up_dist + 1.0e-4 || confirm_surf_h > max_step + ctx.skin + 1.0e-3) {
		return false;
	}

	out_land_pos = land_pos;
	out_land_ground = confirm;
	out_land_ground.state = GroundState::OnGround;
	return true;
}

} // namespace

void CharacterSystem::clear() noexcept {
	m_characters.clear();
	m_push_staging.clear();
	m_push_counts.clear();
	m_last_pushes.clear();
}

ErrorCode CharacterSystem::reserve(std::size_t capacity) noexcept {
	if (const ErrorCode e = m_characters.try_reserve(capacity); e != ErrorCode::Ok) return e;
	if (const ErrorCode e = m_push_staging.try_reserve(capacity * kMaxPushesPerCharacter); e != ErrorCode::Ok) return e;
	if (const ErrorCode e = m_push_counts.try_reserve(capacity); e != ErrorCode::Ok) return e;
	return m_last_pushes.try_reserve(capacity * kMaxPushesPerCharacter);
}

Result<CharacterHandle> CharacterSystem::create(
	const CharacterConfig &config,
	const SpacePos &initial_position) noexcept {
	if (!initial_position.is_finite() || config.radius <= 0.0f || config.half_height < 0.0f ||
	    !std::isfinite(config.mass) || config.mass < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	CharacterVirtual ch{};
	ch.config = config;
	ch.config.up = config.up.normalized_or(SimdVec3::unit_y());
	ch.position = initial_position;
	ch.ground_normal = ch.config.up;
	return m_characters.insert(ch);
}

bool CharacterSystem::destroy(CharacterHandle h) noexcept {
	return m_characters.erase(h);
}

Result<void> CharacterSystem::set_horizontal_velocity(CharacterHandle h, SimdDVec3 desired_horiz) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	if (!desired_horiz.is_finite()) {
		return ErrorCode::InvalidArgument;
	}
	const SimdDVec3 up = SimdDVec3::from_vec3f(ch->config.up).normalized_or(SimdDVec3::unit_y());
	const SimdDVec3 v_vert = up * SimdDVec3::dot(ch->velocity, up);
	const SimdDVec3 v_horiz = desired_horiz - up * SimdDVec3::dot(desired_horiz, up);
	ch->velocity = v_horiz + v_vert;
	return Result<void>::success();
}

Result<void> CharacterSystem::jump(CharacterHandle h, double jump_speed) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	if (!std::isfinite(jump_speed) || jump_speed < 0.0) {
		return ErrorCode::InvalidArgument;
	}
	if (!ch->is_supported()) {
		return ErrorCode::InvalidState;
	}
	const SimdDVec3 up = SimdDVec3::from_vec3f(ch->config.up).normalized_or(SimdDVec3::unit_y());
	const SimdDVec3 v_horiz = ch->velocity - up * SimdDVec3::dot(ch->velocity, up);
	ch->velocity = v_horiz + up * jump_speed;
	return Result<void>::success();
}

bool CharacterSystem::is_alive(CharacterHandle handle) const noexcept {
	return m_characters.is_alive(handle);
}

CharacterVirtual *CharacterSystem::get(CharacterHandle handle) noexcept {
	return m_characters.find(handle);
}

const CharacterVirtual *CharacterSystem::get(CharacterHandle handle) const noexcept {
	return m_characters.find(handle);
}

uint32_t CharacterSystem::update_one(
	CharacterVirtual &character,
	uint32_t character_index,
	double dt,
	const BodyStore &bodies,
	const geom::ShapeStore &shapes,
	const SpaceBroadphase &broadphase,
	CharacterPushImpulse *out_pushes,
	uint32_t max_pushes,
	const matter::GravityField *gravity,
	const matter::ReferenceFrameTree *frames) noexcept {
	character.walked_stairs_last_step = false;
	if (dt <= 0.0) return 0u;

	const bool use_gravity = character.config.apply_gravity && (gravity != nullptr);
	const SimdDVec3 prev_up = SimdDVec3::from_vec3f(character.config.up).normalized_or(SimdDVec3::unit_y());
	const SimdDVec3 g_accel = use_gravity ? gravity->acceleration_at(character.position) : SimdDVec3::zero();
	if (use_gravity && gravity->source_count() > 0u && g_accel.length_sq() > 1.0e-12) {
		const SimdDVec3 new_up = (-g_accel).normalized();
		// Parallel-transport grounded velocity onto the curved local tangent plane so spherical walking never hops InAir.
		if (character.ground_state == GroundState::OnGround && SimdDVec3::dot(prev_up, new_up) < 1.0 - 1.0e-12) {
			character.velocity = DQuat::from_to(prev_up, new_up).rotate(character.velocity);
		}
		character.config.up = new_up.to_vec3f();
	}

	const CharacterConfig &cfg = character.config;
	const SimdDVec3 up = SimdDVec3::from_vec3f(cfg.up).normalized_or(SimdDVec3::unit_y());
	const double skin = static_cast<double>(std::max(0.001f, cfg.skin_width));
	const double cos_max_slope = std::cos(static_cast<double>(std::clamp(cfg.max_slope_angle_rad, 0.0f, units::kPiF * 0.499f)));
	CandidateScratch scratch{};
	const SweepContext ctx{cfg, ConvexPrimitive::make_capsule(cfg.half_height, cfg.radius),
		DQuat::from_to(SimdDVec3::unit_y(), up), up, capsule_half_extents(cfg, up),
		skin, cos_max_slope, bodies, shapes, broadphase, scratch};
	uint32_t push_count = 0u;

	// 1. Pre-move ground probe & moving-platform velocity tracking (GRD-10).
	const bool prev_on_ground = (character.ground_state == GroundState::OnGround);
	const double prev_down_speed = prev_on_ground ? std::max(0.0, -SimdDVec3::dot(character.ground_velocity, up)) : 0.0;
	const double pre_probe_dist = (prev_on_ground && prev_down_speed > 0.1)
		? std::max(skin + 0.05, prev_down_speed * dt + skin + 0.15) : (skin + 0.05);
	const GroundProbeResult pre_ground = probe_ground(ctx, character.position, pre_probe_dist);
	const SupportKinematics pre_kin = (pre_ground.hit && pre_ground.slot != kInvalidIndex)
		? compute_body_kinematics(pre_ground.slot, bodies, frames) : SupportKinematics{};
	// Prevent double-inheriting ascending elevator velocity while already flying upward away from it.
	const double rel_up_pre = SimdDVec3::dot(character.velocity - pre_kin.point_velocity(pre_ground.point), up);
	const bool accept_pre_ground = pre_ground.hit && (prev_on_ground || rel_up_pre <= 0.1);
	const bool was_grounded = accept_pre_ground && (pre_ground.state == GroundState::OnGround);
	SupportKinematics active_kin{};
	SimdDVec3 active_ground_vel = SimdDVec3::zero();
	if (was_grounded) {
		set_ground_from_probe(character, pre_ground, bodies, frames, true);
		active_kin = pre_kin;
		active_ground_vel = character.ground_velocity;
		if (!prev_on_ground) {
			// Convert vertical landing speed back into platform-relative frame so ascending elevators never re-launch.
			character.velocity -= up * SimdDVec3::dot(active_ground_vel, up);
			if (const double vr = SimdDVec3::dot(character.velocity, up); vr <= 0.1) character.velocity -= up * vr;
		} else if (use_gravity) {
			if (const double vu = SimdDVec3::dot(character.velocity, up); vu < 0.0) character.velocity -= up * vu;
		}
	} else if (accept_pre_ground && pre_ground.state == GroundState::OnSteepGround) {
		set_ground_from_probe(character, pre_ground, bodies, frames, false);
		if (use_gravity) character.velocity += g_accel * dt;
	} else {
		active_ground_vel = prev_on_ground ? character.ground_velocity : SimdDVec3::zero();
		if (use_gravity) character.velocity += g_accel * dt;
	}

	const double vel_up = SimdDVec3::dot(character.velocity, up);
	const bool leaving_ground = prev_on_ground && was_grounded && (vel_up > 0.1);
	bool transferred_ground_vel = false;
	if (leaving_ground && cfg.inherit_ground_velocity_on_leave) {
		character.velocity += active_ground_vel;
		transferred_ground_vel = true;
		active_ground_vel = SimdDVec3::zero();
		active_kin = SupportKinematics{};
	}
	const SimdDVec3 move_vel = leaving_ground ? character.velocity : (character.velocity + active_ground_vel);
	const bool allow_upward_climb = (vel_up > 0.1);

	// 2. Depenetrate against static/kinematic bodies even when idle, then run collide-and-slide.
	SpacePos pos = character.position;
	depenetrate_capsule(ctx, pos);
	const SpacePos step_base_pos = pos;
	SimdDVec3 rem_disp = move_vel * dt;
	if (was_grounded && !leaving_ground && active_kin.angular_vel.length_sq() > 1.0e-12) {
		// Exact incremental quaternion transport around rotating platform pivot eliminates Euler radial drift (ORB-17).
		const DQuat dq = DQuat::from_rotation_vector(active_kin.angular_vel * dt);
		const SimdDVec3 r0 = pos - active_kin.pivot;
		rem_disp = character.velocity * dt + active_kin.linear_vel * dt + (dq.rotate(r0) - r0);
	}
	const uint32_t max_iters = std::clamp(cfg.max_slide_iterations, 1u, 8u);
	SimdDVec3 hit_normals[8]{};
	uint32_t plane_count = 0u;
	bool stepped_stairs = false;
	GroundProbeResult stair_ground{};

	for (uint32_t iter = 0u; iter < max_iters; ++iter) {
		const double rem_len = rem_disp.length();
		if (rem_len <= kMinDispLen) break;
		const CcdHit hit = sweep_capsule(ctx, pos, rem_disp);
		if (!hit.hit) { pos.advance(rem_disp); break; }
		const SimdDVec3 surf_n = (-SimdDVec3::from_vec3f(hit.normal)).normalized_or(up);
		const double ndu = SimdDVec3::dot(surf_n, up);
		record_push_impulse(character_index, cfg, dt, hit, surf_n, move_vel, bodies, out_pushes, max_pushes, push_count);

		if (hit.initial_overlap) {
			SimdDVec3 sep_n = surf_n;
			double sep_push = skin;
			(void)depenetrate_slot(ctx, pos, hit.slot_b, cfg.query_filter,
				static_cast<double>(std::max(0.0f, cfg.radius)) * 2.0 + skin, sep_n, sep_push);
			pos.advance(sep_n * std::max(skin, sep_push));
			const double sep_ndu = SimdDVec3::dot(sep_n, up);
			const bool can_step_ov = was_grounded || (accept_pre_ground && pre_ground.state == GroundState::OnSteepGround);
			if (!stepped_stairs && !leaving_ground && can_step_ov && cfg.max_step_height > 0.0f &&
			    sep_ndu < cos_max_slope && sep_ndu > -0.25) {
				SpacePos land_pos{};
				GroundProbeResult land_ground{};
				const SimdDVec3 step_h = rem_disp - up * SimdDVec3::dot(rem_disp, up);
				if (try_walk_stairs(ctx, step_base_pos, pos, step_h, land_pos, land_ground)) {
					pos = land_pos; stair_ground = land_ground; stepped_stairs = true; break;
				}
			}
			if (SimdDVec3::dot(rem_disp, sep_n) < 0.0 || (sep_ndu > 0.0 && sep_ndu < cos_max_slope && !allow_upward_climb)) {
				push_plane_unique(hit_normals, plane_count, sep_n);
			}
			if (plane_count > 0u) rem_disp = slide_along_planes(rem_disp, hit_normals, plane_count, up, cos_max_slope, allow_upward_climb);
			continue;
		}

		pos.advance((rem_disp / rem_len) * std::max(0.0, static_cast<double>(hit.toi) * rem_len - skin));
		const SimdDVec3 leftover = rem_disp * std::max(0.0, 1.0 - static_cast<double>(hit.toi));
		const bool can_step = was_grounded || (accept_pre_ground && pre_ground.state == GroundState::OnSteepGround);
		if (!stepped_stairs && !leaving_ground && can_step && cfg.max_step_height > 0.0f && ndu < cos_max_slope && ndu > -0.25) {
			SpacePos land_pos{};
			GroundProbeResult land_ground{};
			SimdDVec3 step_horiz = leftover - up * SimdDVec3::dot(leftover, up);
			if (step_horiz.length_sq() <= 1.0e-6) {
				const SimdDVec3 rh = rem_disp - up * SimdDVec3::dot(rem_disp, up);
				if (const double rhl = rh.length(); rhl > kMinDispLen) step_horiz = (rh / rhl) * std::min(rhl, 0.02);
			}
			if (try_walk_stairs(ctx, step_base_pos, pos, step_horiz, land_pos, land_ground)) {
				pos = land_pos; stair_ground = land_ground; stepped_stairs = true; break;
			}
		}
		push_plane_unique(hit_normals, plane_count, surf_n);
		rem_disp = slide_along_planes(leftover, hit_normals, plane_count, up, cos_max_slope, allow_upward_climb);
	}

	character.position = pos;
	character.walked_stairs_last_step = stepped_stairs;

	// 3. Post-move ground probe & stick-to-floor snap.
	if (stepped_stairs) {
		set_ground_from_probe(character, stair_ground, bodies, frames, true);
		if (use_gravity && SimdDVec3::dot(character.velocity, up) < 0.0) {
			character.velocity -= up * SimdDVec3::dot(character.velocity, up);
		}
		return push_count;
	}
	if (leaving_ground) { set_air_state(character, up); return push_count; }
	const double stick_base = (cfg.stick_to_floor_dist > 0.0f)
		? std::max(static_cast<double>(cfg.stick_to_floor_dist), static_cast<double>(std::max(0.0f, cfg.max_step_height))) : 0.0;
	const double stick_dist = was_grounded ? (stick_base + prev_down_speed * dt + skin) : (skin + 0.05);
	GroundProbeResult post_ground = probe_ground(ctx, character.position, stick_dist);
	if (post_ground.hit && !was_grounded && character.ground_state == GroundState::InAir) {
		const SimdDVec3 post_vel = compute_body_kinematics(post_ground.slot, bodies, frames).point_velocity(post_ground.point);
		if (SimdDVec3::dot(character.velocity - post_vel, up) > 0.1) { set_air_state(character, up); return push_count; }
		if (post_ground.state == GroundState::OnGround) {
			character.velocity -= up * SimdDVec3::dot(post_vel, up);
			if (const double vr = SimdDVec3::dot(character.velocity, up); vr <= 0.1) character.velocity -= up * vr;
		}
	}
	if (was_grounded && post_ground.state == GroundState::OnSteepGround && cfg.max_step_height > 0.0f) {
		// Step-down snap probe keeps stair descent grounded instead of bouncing off tread edges.
		const double hh_r = static_cast<double>(std::max(0.0f, cfg.half_height) + std::max(0.0f, cfg.radius));
		const double ray_len = hh_r + stick_dist;
		ctx.scratch.gather(SpaceBounds::from_center_extents(character.position, SimdDVec3::splat(ray_len + 0.05)), cfg.query_filter, broadphase);
		const spatial::SpaceRayHit rh = QueryEngine::ray_cast_closest(
			spatial::SpaceRay{character.position, -up, ray_len}, cfg.query_filter, bodies, shapes, ctx.scratch.span());
		const SimdDVec3 rn = SimdDVec3::from_vec3f(rh.normal).normalized_or(up);
		const double ray_gap = rh.t - hh_r;
		if (rh.hit && SimdDVec3::dot(rn, up) >= cos_max_slope && ray_gap >= -skin && ray_gap <= static_cast<double>(cfg.max_step_height) + skin) {
			post_ground.state = GroundState::OnGround;
			post_ground.body = rh.body; post_ground.slot = rh.body_slot; post_ground.point = rh.point; post_ground.normal = rn;
		}
	}
	if (post_ground.state == GroundState::OnGround) {
		if (was_grounded && post_ground.hit_dist > skin + 1.0e-4) character.position.advance(-up * (post_ground.hit_dist - skin));
		set_ground_from_probe(character, post_ground, bodies, frames, true);
		if (use_gravity && SimdDVec3::dot(character.velocity, up) < 0.0) {
			character.velocity -= up * SimdDVec3::dot(character.velocity, up);
		}
	} else if (post_ground.state == GroundState::OnSteepGround) {
		if (was_grounded && use_gravity) character.velocity += g_accel * dt;
		set_ground_from_probe(character, post_ground, bodies, frames, false);
	} else {
		if (was_grounded && !transferred_ground_vel && cfg.inherit_ground_velocity_on_leave) character.velocity += active_ground_vel;
		if (was_grounded && use_gravity) character.velocity += g_accel * dt;
		set_air_state(character, up);
	}
	return push_count;
}

void CharacterSystem::update_batch(
	double dt, BodyStore &bodies, const geom::ShapeStore &shapes, const SpaceBroadphase &broadphase,
	substrate::JobScheduler *scheduler, const matter::GravityField *gravity,
	const matter::ReferenceFrameTree *frames) noexcept {
	std::span<CharacterVirtual> chars = m_characters.dense_span();
	const uint32_t n = static_cast<uint32_t>(chars.size());
	m_last_pushes.clear();
	if (n == 0u || dt <= 0.0) return;

	const std::size_t needed_staging = static_cast<std::size_t>(n) * kMaxPushesPerCharacter;
	if (m_push_staging.size() < needed_staging && m_push_staging.try_resize(needed_staging) != ErrorCode::Ok) return;
	if (m_push_counts.size() < n && m_push_counts.try_resize(n, 0u) != ErrorCode::Ok) return;
	if (m_last_pushes.capacity() < needed_staging && m_last_pushes.try_reserve(needed_staging) != ErrorCode::Ok) return;

	auto run_range = [&](uint32_t begin, uint32_t end) noexcept {
		for (uint32_t i = begin; i < end; ++i) {
			CharacterPushImpulse *slot_pushes = m_push_staging.data() + static_cast<std::size_t>(i) * kMaxPushesPerCharacter;
			m_push_counts[i] = update_one(chars[i], i, dt, bodies, shapes, broadphase, slot_pushes, kMaxPushesPerCharacter, gravity, frames);
		}
	};
	if (scheduler != nullptr && n >= kParallelThreshold) scheduler->parallel_for(n, 0u, run_range, substrate::JobTier::Performance);
	else run_range(0u, n);

	// Deterministic reduction of staged dynamic-body push impulses in ascending character index order.
	for (uint32_t i = 0u; i < n; ++i) {
		const uint32_t pcount = m_push_counts[i];
		const CharacterPushImpulse *slot_pushes = m_push_staging.data() + static_cast<std::size_t>(i) * kMaxPushesPerCharacter;
		for (uint32_t j = 0u; j < pcount; ++j) {
			const CharacterPushImpulse &p = slot_pushes[j];
			(void)bodies.apply_impulse_at_offset(p.target, p.impulse, p.world_offset_from_com, true);
			(void)m_last_pushes.try_push_back(p);
		}
	}
}

} // namespace boil::actors

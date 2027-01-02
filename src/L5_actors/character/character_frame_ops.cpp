// Boil Physics Engine — Layer 5 Character Reference-Frame Operations
// SPDX-License-Identifier: MIT

#include "L5_actors/character/character_controller.hpp"

#include <algorithm>
#include <cmath>

namespace boil::actors {
namespace {

using math::DQuat;
using math::SimdDVec3;
using math::SimdVec3;
using matter::BodyStore;
using matter::SpacePos;

void apply_frame_attach(
	CharacterVirtual &ch, BodyHandle ref_body, bool seated, bool preserve_world_pose, const BodyStore &bodies) noexcept {
	// Reconstruct true world velocity BEFORE overwriting ch.frame (handles already-attached transfers and moving-platform ground velocity).
	SimdDVec3 world_vel = ch.total_velocity();
	if (preserve_world_pose && ch.frame.attached && bodies.is_alive(ch.frame.ref_body)) {
		const uint32_t old_slot = bodies.slot_of(ch.frame.ref_body);
		const SimdDVec3 old_r_w = ch.position - bodies.positions()[old_slot];
		const SimdDVec3 old_v_ref_pt = bodies.linear_velocities()[old_slot] + SimdDVec3::cross(bodies.angular_velocities()[old_slot], old_r_w);
		world_vel = ch.frame.seated ? old_v_ref_pt : (old_v_ref_pt + ch.total_velocity());
	}
	const uint32_t rslot = bodies.slot_of(ref_body);
	const SpacePos ref_pos = bodies.positions()[rslot];
	const DQuat ref_rot = bodies.rotations()[rslot];
	const SimdDVec3 ref_vel = bodies.linear_velocities()[rslot];
	const SimdDVec3 ref_omega = bodies.angular_velocities()[rslot];
	ch.frame.ref_body = ref_body;
	ch.frame.attached = true;
	ch.frame.seated = seated;
	ch.frame.zero_g = ch.zero_g;
	ch.last_ref_rot = ref_rot;
	ch.prev_ref_lin_vel = ref_vel;
	ch.prev_ref_ang_vel = ref_omega;
	ch.last_frame_fict_accel = SimdDVec3::zero();
	ch.has_prev_ref_vel = true;
	ch.ground_velocity = SimdDVec3::zero();
	if (preserve_world_pose) {
		const SimdDVec3 r_w = ch.position - ref_pos;
		ch.frame.local_pos = ref_rot.inv_rotate(r_w).to_vec3f();
		const DQuat char_q = DQuat::from_to(
			SimdDVec3::unit_y(), SimdDVec3::from_vec3f(ch.config.up).normalized_or(SimdDVec3::unit_y()));
		ch.frame.local_rot = (ref_rot.conjugate() * char_q).to_quat_f32();
		const SimdDVec3 v_ref_pt = ref_vel + SimdDVec3::cross(ref_omega, r_w);
		ch.frame.local_vel = seated ? SimdVec3::zero() : ref_rot.inv_rotate(world_vel - v_ref_pt).to_vec3f();
		ch.velocity = seated ? v_ref_pt : (world_vel - v_ref_pt);
	} else {
		const SimdDVec3 r_w = ref_rot.rotate(SimdDVec3::from_vec3f(ch.frame.local_pos));
		ch.position = ref_pos.translated(r_w);
		if (seated || !ch.up_override) {
			ch.config.up = (ref_rot * DQuat::from_quat_f32(ch.frame.local_rot)).rotate(SimdDVec3::unit_y()).to_vec3f();
		}
		if (seated) ch.frame.local_vel = SimdVec3::zero();
		ch.velocity = seated ? (ref_vel + SimdDVec3::cross(ref_omega, r_w)) : ref_rot.rotate(SimdDVec3::from_vec3f(ch.frame.local_vel));
	}
}

} // namespace

namespace detail {

SimdDVec3 framed_grounded_dv(const SimdDVec3 &g_eff, const SimdDVec3 &floor_n, double max_slope_rad, double dt) noexcept {
	const double gn = SimdDVec3::dot(g_eff, floor_n);
	if (gn > 0.0) {
		// Negative-G / inverted flight pulls character off the deck: apply full apparent acceleration.
		return g_eff * dt;
	}
	const SimdDVec3 g_t = g_eff - floor_n * gn;
	const double gt_len = g_t.length();
	const double mu_s = std::tan(std::clamp(max_slope_rad, 0.0, static_cast<double>(units::kPiF) * 0.499));
	const double max_t = mu_s * (-gn);
	if (gt_len > max_t + 1.0e-12) {
		return g_t * (((gt_len - max_t) / gt_len) * dt);
	}
	return SimdDVec3::zero();
}

} // namespace detail

Result<void> CharacterSystem::set_pose(
	CharacterHandle h, const SpacePos &world_pos, SimdDVec3 world_vel, const BodyStore *bodies) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr) return ErrorCode::InvalidHandle;
	if (!world_pos.is_finite() || !world_vel.is_finite()) return ErrorCode::InvalidArgument;
	ch->position = world_pos;
	ch->velocity = world_vel;
	ch->last_frame_fict_accel = SimdDVec3::zero();
	if (ch->frame.attached && bodies != nullptr) {
		if (!bodies->is_alive(ch->frame.ref_body)) {
			ch->frame = CharacterFrameAttachment{};
			ch->has_prev_ref_vel = false;
		} else {
			const uint32_t rslot = bodies->slot_of(ch->frame.ref_body);
			const SpacePos ref_pos = bodies->positions()[rslot];
			const DQuat ref_rot = bodies->rotations()[rslot];
			const SimdDVec3 ref_vel = bodies->linear_velocities()[rslot], ref_omega = bodies->angular_velocities()[rslot];
			const SimdDVec3 r_w = world_pos - ref_pos, v_ref_pt = ref_vel + SimdDVec3::cross(ref_omega, r_w);
			ch->frame.local_pos = ref_rot.inv_rotate(r_w).to_vec3f();
			if (ch->frame.seated) {
				ch->frame.local_vel = SimdVec3::zero();
				ch->velocity = v_ref_pt;
			} else {
				const SimdDVec3 v_rel = world_vel - v_ref_pt;
				ch->velocity = v_rel;
				ch->frame.local_vel = ref_rot.inv_rotate(v_rel).to_vec3f();
			}
			ch->last_ref_rot = ref_rot;
			ch->prev_ref_lin_vel = ref_vel;
			ch->prev_ref_ang_vel = ref_omega;
			ch->has_prev_ref_vel = true;
		}
	}
	return Result<void>::success();
}

Result<void> CharacterSystem::set_frame_attachment(
	CharacterHandle h, BodyHandle ref_body, bool seated, bool preserve_world_pose, const BodyStore &bodies) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr || !bodies.is_alive(ref_body)) return ErrorCode::InvalidHandle;
	apply_frame_attach(*ch, ref_body, seated, preserve_world_pose, bodies);
	return Result<void>::success();
}

Result<void> CharacterSystem::set_frame_ex(
	CharacterHandle h, BodyHandle ref_body, SimdVec3 local_pos, math::SimdQuat local_rot, SimdVec3 local_vel,
	bool seated, bool zero_g, bool preserve_world_pose, const BodyStore &bodies) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr || !bodies.is_alive(ref_body)) return ErrorCode::InvalidHandle;
	if (!local_pos.is_finite() || !local_rot.is_finite() || !local_vel.is_finite() || local_rot.length_sq() <= 1.0e-12f) {
		return ErrorCode::InvalidArgument;
	}
	ch->zero_g = zero_g;
	if (!preserve_world_pose) {
		ch->frame.local_pos = local_pos;
		ch->frame.local_rot = local_rot.normalized_or_identity();
		ch->frame.local_vel = seated ? SimdVec3::zero() : local_vel;
	}
	apply_frame_attach(*ch, ref_body, seated, preserve_world_pose, bodies);
	return Result<void>::success();
}

Result<void> CharacterSystem::detach_frame(CharacterHandle h, const BodyStore &bodies) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr) return ErrorCode::InvalidHandle;
	if (ch->frame.attached && bodies.is_alive(ch->frame.ref_body)) {
		const uint32_t rslot = bodies.slot_of(ch->frame.ref_body);
		const SpacePos ref_pos = bodies.positions()[rslot];
		const DQuat ref_rot = bodies.rotations()[rslot];
		const SimdDVec3 ref_vel = bodies.linear_velocities()[rslot], ref_omega = bodies.angular_velocities()[rslot];
		const SimdDVec3 r_w = ref_rot.rotate(SimdDVec3::from_vec3f(ch->frame.local_pos));
		ch->position = ref_pos.translated(r_w);
		const SimdDVec3 v_ref_pt = ref_vel + SimdDVec3::cross(ref_omega, r_w);
		ch->velocity = ch->frame.seated ? v_ref_pt : (v_ref_pt + ch->total_velocity());
		ch->ground_velocity = SimdDVec3::zero();
	}
	ch->frame = CharacterFrameAttachment{};
	ch->has_prev_ref_vel = false;
	ch->last_frame_fict_accel = SimdDVec3::zero();
	return Result<void>::success();
}

void CharacterSystem::sync_framed_characters(double dt, const BodyStore &bodies) noexcept {
	for (CharacterVirtual &ch : m_characters.dense_span()) {
		if (!ch.frame.attached) {
			ch.last_frame_fict_accel = SimdDVec3::zero();
			continue;
		}
		if (!bodies.is_alive(ch.frame.ref_body)) {
			ch.frame = CharacterFrameAttachment{};
			ch.has_prev_ref_vel = false;
			ch.last_frame_fict_accel = SimdDVec3::zero();
			continue;
		}
		const uint32_t rslot = bodies.slot_of(ch.frame.ref_body);
		const SpacePos ref_pos = bodies.positions()[rslot];
		const DQuat ref_rot = bodies.rotations()[rslot];
		const SimdDVec3 ref_vel = bodies.linear_velocities()[rslot];
		const SimdDVec3 ref_omega = bodies.angular_velocities()[rslot];
		const SimdDVec3 r_w = ref_rot.rotate(SimdDVec3::from_vec3f(ch.frame.local_pos));

		if (ch.frame.seated) {
			ch.position = ref_pos.translated(r_w);
			ch.velocity = ref_vel + SimdDVec3::cross(ref_omega, r_w);
			ch.frame.local_vel = SimdVec3::zero();
			ch.last_frame_fict_accel = SimdDVec3::zero();
			ch.config.up = (ref_rot * DQuat::from_quat_f32(ch.frame.local_rot)).rotate(SimdDVec3::unit_y()).to_vec3f();
		} else {
			const SimdDVec3 v_local = SimdDVec3::from_vec3f(ch.frame.local_vel);
			if (dt > 0.0) {
				const SimdDVec3 a_world = ch.has_prev_ref_vel ? ((ref_vel - ch.prev_ref_lin_vel) / dt) : SimdDVec3::zero();
				const SimdDVec3 alpha_world = ch.has_prev_ref_vel ? ((ref_omega - ch.prev_ref_ang_vel) / dt) : SimdDVec3::zero();
				const SimdDVec3 v_rel_w = ref_rot.rotate(v_local);
				// Exact non-inertial fictitious acceleration: -a - alpha x r - omega x (omega x r) - 2 omega x v_rel
				const SimdDVec3 a_fict_w = -a_world
					- SimdDVec3::cross(alpha_world, r_w)
					- SimdDVec3::cross(ref_omega, SimdDVec3::cross(ref_omega, r_w))
					- SimdDVec3::cross(ref_omega, v_rel_w) * 2.0;
				ch.last_frame_fict_accel = a_fict_w;
			} else {
				ch.last_frame_fict_accel = SimdDVec3::zero();
			}
			ch.position = ref_pos.translated(r_w);
			ch.velocity = ref_rot.rotate(v_local);
			if (!ch.up_override) {
				ch.config.up = (ref_rot * DQuat::from_quat_f32(ch.frame.local_rot)).rotate(SimdDVec3::unit_y()).to_vec3f();
			}
		}
		ch.last_ref_rot = ref_rot;
		ch.prev_ref_lin_vel = ref_vel;
		ch.prev_ref_ang_vel = ref_omega;
		ch.has_prev_ref_vel = true;
	}
}

} // namespace boil::actors

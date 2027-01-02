// Boil Physics Engine — Layer 5 Character Controller Extensions
// (Non-inertial frame attachments, bilateral push/weight transfer, resize, water, tether, EVA impulses)
// SPDX-License-Identifier: MIT

#include "L5_actors/character/character_controller.hpp"

#include "L2_geometry/primitives.hpp"
#include "L3_matter/gravity_field.hpp"
#include "L3_matter/reference_frame.hpp"
#include "L4_spatial/query_engine.hpp"

#include <algorithm>
#include <cmath>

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

constexpr double kDeckSlamWakeSpeed = 1.0;
constexpr double kMaxTetherBiasSpeed = 15.0;

[[nodiscard]] SimdDVec3 mask_lin_dof(const SimdDVec3 &v, uint8_t dof) noexcept {
	return SimdDVec3(
		(dof & matter::kDofTx) ? v.x() : 0.0,
		(dof & matter::kDofTy) ? v.y() : 0.0,
		(dof & matter::kDofTz) ? v.z() : 0.0);
}

[[nodiscard]] SimdDVec3 apply_world_inv_inertia(
	const DQuat &q,
	const SimdVec3 &inv_i,
	const SimdDVec3 &world_vec,
	uint8_t dof) noexcept {
	const SimdDVec3 masked(
		(dof & matter::kDofRx) ? world_vec.x() : 0.0,
		(dof & matter::kDofRy) ? world_vec.y() : 0.0,
		(dof & matter::kDofRz) ? world_vec.z() : 0.0);
	if (masked.length_sq() == 0.0) {
		return SimdDVec3::zero();
	}
	const SimdDVec3 loc = q.inv_rotate(masked);
	const SimdDVec3 scaled = q.rotate(SimdDVec3(
		loc.x() * static_cast<double>(inv_i.x()),
		loc.y() * static_cast<double>(inv_i.y()),
		loc.z() * static_cast<double>(inv_i.z())));
	return SimdDVec3(
		(dof & matter::kDofRx) ? scaled.x() : 0.0,
		(dof & matter::kDofRy) ? scaled.y() : 0.0,
		(dof & matter::kDofRz) ? scaled.z() : 0.0);
}

void apply_character_dv(CharacterVirtual &ch, const SimdDVec3 &dv) noexcept {
	ch.velocity += dv;
	if (ch.frame.attached && !ch.frame.seated) {
		const SimdDVec3 loc = SimdDVec3::from_vec3f(ch.frame.local_vel) + ch.last_ref_rot.inv_rotate(dv);
		ch.frame.local_vel = loc.to_vec3f();
	}
}

[[nodiscard]] bool is_ignored_body(const CharacterVirtual &ch, BodyHandle h) noexcept {
	if (!h.is_valid()) {
		return false;
	}
	for (uint32_t i = 0u; i < ch.ignored_count; ++i) {
		if (ch.ignored_bodies[i] == h) {
			return true;
		}
	}
	return false;
}

[[nodiscard]] SimdDVec3 body_point_velocity(
	uint32_t slot,
	const SpacePos &world_point,
	const BodyStore &bodies,
	const matter::ReferenceFrameTree *frames) noexcept {
	if (slot >= bodies.size()) {
		return SimdDVec3::zero();
	}
	const uint8_t mt = bodies.motion_types()[slot];
	SimdDVec3 lin = SimdDVec3::zero();
	SimdDVec3 ang = SimdDVec3::zero();
	SpacePos pivot = SpacePos::origin();
	if (mt != static_cast<uint8_t>(MotionType::Static)) {
		pivot = bodies.positions()[slot];
		lin = bodies.linear_velocities()[slot];
		ang = bodies.angular_velocities()[slot];
	}
	if (frames != nullptr) {
		const FrameHandle fh = bodies.frames()[slot];
		const bool needs_frame = (mt == static_cast<uint8_t>(MotionType::Static)) ||
			(mt == static_cast<uint8_t>(MotionType::Kinematic) && lin.length_sq() == 0.0 && ang.length_sq() == 0.0);
		if (fh.is_valid() && needs_frame) {
			if (const Result<matter::FrameWorldState> ws = frames->world_state(fh); ws.ok()) {
				pivot = ws.value().origin;
				lin = ws.value().vel;
				ang = ws.value().orientation.rotate(ws.value().omega_local);
			}
		}
	}
	return lin + SimdDVec3::cross(ang, world_point - pivot);
}

void gather_filtered_candidates(
	const SpaceBounds &bounds,
	const CharacterVirtual &ch,
	const BodyStore &bodies,
	const SpaceBroadphase &broadphase,
	core::AlignedBuffer<uint32_t> &out_slots) noexcept {
	out_slots.clear();
	broadphase.query_aabb(bounds, ch.config.query_filter, [&](uint32_t slot) noexcept {
		if (slot >= bodies.size()) {
			return;
		}
		if (ch.ignored_count > 0u && is_ignored_body(ch, bodies.handle_at_slot(slot))) {
			return;
		}
		(void)out_slots.try_push_back(slot);
	});
	std::sort(out_slots.begin(), out_slots.end());
}

} // namespace

namespace detail {

bool is_ignored_slot(
	const BodyStore &bodies,
	uint32_t slot,
	const BodyHandle *ignored,
	uint32_t count) noexcept {
	if (slot >= bodies.size() || ignored == nullptr || count == 0u) {
		return false;
	}
	const BodyHandle h = bodies.handle_at_slot(slot);
	for (uint32_t i = 0u; i < count; ++i) {
		if (ignored[i] == h) {
			return true;
		}
	}
	return false;
}

void prepare_character_step(
	CharacterVirtual &character,
	double dt,
	const matter::GravityField *gravity,
	const SimdDVec3 &prev_up,
	SimdDVec3 &out_g_accel,
	bool &out_use_gravity) noexcept {
	character.hardest_impact_speed = 0.0f;
	character.reaction_impulse = SimdVec3::zero();

	const double m_char = (std::isfinite(character.config.mass) && character.config.mass > 0.0f)
		? static_cast<double>(character.config.mass)
		: 0.0;
	if (m_char > 0.0 && !(character.frame.attached && character.frame.seated)) {
		if (character.pending_impulse.length_sq() > 0.0) {
			apply_character_dv(character, character.pending_impulse / m_char);
		}
		if (character.pending_force.length_sq() > 0.0) {
			apply_character_dv(character, (character.pending_force / m_char) * dt);
		}
	}
	character.pending_impulse = SimdDVec3::zero();
	character.pending_force = SimdDVec3::zero();

	out_use_gravity = character.config.apply_gravity && !character.zero_g && (gravity != nullptr);
	out_g_accel = out_use_gravity ? gravity->acceleration_at(character.position) : SimdDVec3::zero();
	if (out_use_gravity && !character.up_override && gravity->source_count() > 0u && out_g_accel.length_sq() > 1.0e-12) {
		const SimdDVec3 new_up = (-out_g_accel).normalized();
		if (character.ground_state == GroundState::OnGround && SimdDVec3::dot(prev_up, new_up) < 1.0 - 1.0e-12) {
			character.velocity = DQuat::from_to(prev_up, new_up).rotate(character.velocity);
		}
		character.config.up = new_up.to_vec3f();
	}
}

void record_bilateral_push(
	CharacterVirtual &character,
	uint32_t character_index,
	double dt,
	const CcdHit &hit,
	const SimdDVec3 &surf_normal,
	const SimdDVec3 &move_vel,
	const SimdDVec3 &up,
	const BodyStore &bodies,
	const matter::ReferenceFrameTree *frames,
	CharacterPushImpulse *out_pushes,
	uint32_t max_pushes,
	uint32_t &io_push_count) noexcept {
	if (hit.slot_b >= bodies.size() || dt <= 0.0) {
		return;
	}
	const SimdDVec3 push_dir = -surf_normal;
	const SimdDVec3 target_vel = body_point_velocity(hit.slot_b, hit.contact_point, bodies, frames);
	SimdDVec3 eff_move_vel = move_vel;
	if (character.frame.attached && !character.frame.seated && bodies.is_alive(character.frame.ref_body)) {
		const uint32_t rslot = bodies.slot_of(character.frame.ref_body);
		eff_move_vel += bodies.linear_velocities()[rslot] +
			SimdDVec3::cross(bodies.angular_velocities()[rslot], hit.contact_point - bodies.positions()[rslot]);
	}
	const double rel_speed = SimdDVec3::dot(eff_move_vel - target_vel, push_dir);
	if (rel_speed > 0.0) {
		character.hardest_impact_speed = std::max(character.hardest_impact_speed, static_cast<float>(rel_speed));
	}

	if (out_pushes == nullptr || bodies.motion_types()[hit.slot_b] != static_cast<uint8_t>(MotionType::Dynamic)) {
		return;
	}
	const CharacterConfig &cfg = character.config;
	const double inv_m = static_cast<double>(bodies.inv_masses()[hit.slot_b]);
	const double m_char = (std::isfinite(cfg.mass) && cfg.mass > 0.0f) ? static_cast<double>(cfg.mass) : 0.0;
	if (inv_m <= 1.0e-12 || m_char <= 0.0) {
		return;
	}

	// Do not wake or silently inject velocity into resting dynamic decks below slam threshold.
	const double ndu = SimdDVec3::dot(surf_normal, up);
	const bool is_active = (bodies.active_flags()[hit.slot_b] != 0u);
	if (!is_active && ndu >= 0.5 && rel_speed < kDeckSlamWakeSpeed) {
		return;
	}

	const double approach_speed = SimdDVec3::dot(move_vel, push_dir);
	if (approach_speed <= 1.0e-3 || rel_speed <= 1.0e-3) {
		return;
	}

	const SimdDVec3 r_off = hit.contact_point - bodies.positions()[hit.slot_b];
	const double m_target = 1.0 / inv_m;
	const double m_reduced = (m_char * m_target) / (m_char + m_target);
	const double capped_speed = std::min({rel_speed, approach_speed, 4.0});
	const double j_push = static_cast<double>(cfg.push_strength) * (m_char / 75.0) * dt * capped_speed;
	const double j_cap = std::min(static_cast<double>(cfg.max_push_impulse), m_reduced * capped_speed);
	const double mag = std::clamp(std::min(j_push, j_cap), 0.0, j_cap);
	if (mag <= 1.0e-6) {
		return;
	}

	const BodyHandle target = bodies.handle_at_slot(hit.slot_b);
	const SimdDVec3 new_imp = push_dir * mag;
	for (uint32_t i = 0u; i < io_push_count; ++i) {
		if (out_pushes[i].target == target) {
			if (mag > out_pushes[i].impulse.length()) {
				const SimdDVec3 delta_imp = new_imp - out_pushes[i].impulse;
				apply_character_dv(character, -delta_imp / m_char);
				character.reaction_impulse -= delta_imp.to_vec3f();
				out_pushes[i] = CharacterPushImpulse{target, new_imp, r_off, character_index, true};
			}
			return;
		}
	}
	if (io_push_count < max_pushes) {
		apply_character_dv(character, -new_imp / m_char);
		character.reaction_impulse -= new_imp.to_vec3f();
		out_pushes[io_push_count++] = CharacterPushImpulse{target, new_imp, r_off, character_index, true};
	}
}

void finalize_character_step(
	CharacterVirtual &character,
	uint32_t character_index,
	bool was_grounded,
	const SimdDVec3 &g_accel,
	bool use_gravity,
	double dt,
	const BodyStore &bodies,
	CharacterPushImpulse *out_pushes,
	uint32_t max_pushes,
	uint32_t &io_push_count) noexcept {
	(void)was_grounded;
	// Normal weight transfer onto active (or slammed) dynamic decks without waking resting decks.
	if (out_pushes != nullptr && use_gravity && dt > 0.0 &&
	    character.ground_state == GroundState::OnGround &&
	    character.support_slot < bodies.size() &&
	    bodies.motion_types()[character.support_slot] == static_cast<uint8_t>(MotionType::Dynamic)) {
		const uint32_t slot = character.support_slot;
		const double m_char = (std::isfinite(character.config.mass) && character.config.mass > 0.0f)
			? static_cast<double>(character.config.mass)
			: 0.0;
		const bool is_active = (bodies.active_flags()[slot] != 0u);
		const bool slammed = (static_cast<double>(character.hardest_impact_speed) >= kDeckSlamWakeSpeed);
		if (m_char > 0.0 && bodies.inv_masses()[slot] > 1.0e-12f && (is_active || slammed)) {
			const SimdDVec3 n = SimdDVec3::from_vec3f(character.ground_normal).normalized_or(SimdDVec3::unit_y());
			const double gn = SimdDVec3::dot(g_accel, n);
			if (gn < 0.0) {
				const SimdDVec3 weight_imp = n * (m_char * gn * dt);
				const SimdDVec3 r_off = character.ground_point - bodies.positions()[slot];
				const BodyHandle target = bodies.handle_at_slot(slot);
				bool merged = false;
				for (uint32_t i = 0u; i < io_push_count; ++i) {
					if (out_pushes[i].target == target) {
						out_pushes[i].impulse += weight_imp;
						out_pushes[i].wake = out_pushes[i].wake || slammed;
						character.reaction_impulse -= weight_imp.to_vec3f();
						merged = true;
						break;
					}
				}
				if (!merged && io_push_count < max_pushes) {
					out_pushes[io_push_count++] = CharacterPushImpulse{target, weight_imp, r_off, character_index, is_active || slammed};
					character.reaction_impulse -= weight_imp.to_vec3f();
				}
			}
		}
	}

	if (character.frame.attached && !character.frame.seated && bodies.is_alive(character.frame.ref_body)) {
		const uint32_t rslot = bodies.slot_of(character.frame.ref_body);
		const DQuat ref_rot = bodies.rotations()[rslot];
		character.frame.local_pos = ref_rot.inv_rotate(character.position - bodies.positions()[rslot]).to_vec3f();
		character.frame.local_vel = ref_rot.inv_rotate(character.velocity).to_vec3f();
		character.last_ref_rot = ref_rot;
	}
}

} // namespace detail

Result<void> CharacterSystem::apply_impulse(CharacterHandle h, SimdDVec3 impulse) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	if (!impulse.is_finite()) {
		return ErrorCode::InvalidArgument;
	}
	if (!std::isfinite(ch->config.mass) || ch->config.mass <= 0.0f) {
		return ErrorCode::InvalidState;
	}
	if (ch->frame.attached && ch->frame.seated) {
		return Result<void>::success();
	}
	apply_character_dv(*ch, impulse / static_cast<double>(ch->config.mass));
	return Result<void>::success();
}

Result<void> CharacterSystem::apply_force(CharacterHandle h, SimdDVec3 force) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	if (!force.is_finite()) {
		return ErrorCode::InvalidArgument;
	}
	if (!std::isfinite(ch->config.mass) || ch->config.mass <= 0.0f) {
		return ErrorCode::InvalidState;
	}
	ch->pending_force += force;
	return Result<void>::success();
}

Result<void> CharacterSystem::set_mass(CharacterHandle h, float mass_kg) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	if (!std::isfinite(mass_kg) || mass_kg <= 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	ch->config.mass = mass_kg;
	return Result<void>::success();
}

Result<void> CharacterSystem::set_up(CharacterHandle h, SimdVec3 up_unit, bool use_override) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	if (!up_unit.is_finite() || up_unit.length_sq() <= 1.0e-12f) {
		return ErrorCode::InvalidArgument;
	}
	ch->config.up = up_unit.normalized();
	ch->up_override = use_override;
	if (ch->ground_state == GroundState::InAir) {
		ch->ground_normal = ch->config.up;
	}
	return Result<void>::success();
}

Result<void> CharacterSystem::set_zero_g(CharacterHandle h, bool zero_g) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr) return ErrorCode::InvalidHandle;
	ch->zero_g = zero_g;
	ch->frame.zero_g = zero_g;
	return Result<void>::success();
}

namespace {

void apply_frame_attach(
	CharacterVirtual &ch, BodyHandle ref_body, bool seated, bool preserve_world_pose, const BodyStore &bodies) noexcept {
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
	ch.has_prev_ref_vel = true;
	if (preserve_world_pose) {
		const SimdDVec3 r_w = ch.position - ref_pos;
		ch.frame.local_pos = ref_rot.inv_rotate(r_w).to_vec3f();
		const DQuat char_q = DQuat::from_to(
			SimdDVec3::unit_y(), SimdDVec3::from_vec3f(ch.config.up).normalized_or(SimdDVec3::unit_y()));
		ch.frame.local_rot = (ref_rot.conjugate() * char_q).to_quat_f32();
		const SimdDVec3 v_ref_pt = ref_vel + SimdDVec3::cross(ref_omega, r_w);
		ch.frame.local_vel = seated ? SimdVec3::zero() : ref_rot.inv_rotate(ch.velocity - v_ref_pt).to_vec3f();
		ch.velocity = seated ? v_ref_pt : (ch.velocity - v_ref_pt);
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

Result<void> CharacterSystem::set_pose(
	CharacterHandle h, const SpacePos &world_pos, SimdDVec3 world_vel, const BodyStore *bodies) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr) return ErrorCode::InvalidHandle;
	if (!world_pos.is_finite() || !world_vel.is_finite()) return ErrorCode::InvalidArgument;
	ch->position = world_pos;
	ch->velocity = world_vel;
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
			ch->last_ref_rot = ref_rot; ch->prev_ref_lin_vel = ref_vel; ch->prev_ref_ang_vel = ref_omega; ch->has_prev_ref_vel = true;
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
		ch->velocity = ch->frame.seated ? v_ref_pt : (v_ref_pt + ref_rot.rotate(SimdDVec3::from_vec3f(ch->frame.local_vel)));
	}
	ch->frame = CharacterFrameAttachment{};
	ch->has_prev_ref_vel = false;
	return Result<void>::success();
}

void CharacterSystem::sync_framed_characters(double dt, const BodyStore &bodies) noexcept {
	for (CharacterVirtual &ch : m_characters.dense_span()) {
		if (!ch.frame.attached) {
			continue;
		}
		if (!bodies.is_alive(ch.frame.ref_body)) {
			ch.frame = CharacterFrameAttachment{};
			ch.has_prev_ref_vel = false;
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
			ch.config.up = (ref_rot * DQuat::from_quat_f32(ch.frame.local_rot)).rotate(SimdDVec3::unit_y()).to_vec3f();
		} else {
			SimdDVec3 v_local = SimdDVec3::from_vec3f(ch.frame.local_vel);
			if (dt > 0.0) {
				const SimdDVec3 a_world = ch.has_prev_ref_vel ? ((ref_vel - ch.prev_ref_lin_vel) / dt) : SimdDVec3::zero();
				const SimdDVec3 alpha_world = ch.has_prev_ref_vel ? ((ref_omega - ch.prev_ref_ang_vel) / dt) : SimdDVec3::zero();
				const SimdDVec3 v_rel_w = ref_rot.rotate(v_local);
				// Exact non-inertial fictitious acceleration: -a - alpha x r - omega x (omega x r) - 2 omega x v_rel
				const SimdDVec3 a_fict_w = -a_world
					- SimdDVec3::cross(alpha_world, r_w)
					- SimdDVec3::cross(ref_omega, SimdDVec3::cross(ref_omega, r_w))
					- SimdDVec3::cross(ref_omega, v_rel_w) * 2.0;
				v_local += ref_rot.inv_rotate(a_fict_w) * dt;
				ch.frame.local_vel = v_local.to_vec3f();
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

bool CharacterSystem::set_shape(
	CharacterHandle h,
	float half_height,
	float radius,
	const BodyStore &bodies,
	const geom::ShapeStore &shapes,
	const SpaceBroadphase &broadphase) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr || !std::isfinite(half_height) || half_height < 0.0f ||
	    !std::isfinite(radius) || radius <= 0.0f) {
		return false;
	}

	const SimdDVec3 up = SimdDVec3::from_vec3f(ch->config.up).normalized_or(SimdDVec3::unit_y());
	const double old_hh = static_cast<double>(std::max(0.0f, ch->config.half_height));
	const double old_r = static_cast<double>(std::max(0.0f, ch->config.radius));
	const double new_hh = static_cast<double>(half_height);
	const double new_r = static_cast<double>(radius);
	const double delta_h = (new_hh + new_r) - (old_hh + old_r);
	const SpacePos new_center = ch->position.translated(up * delta_h);

	// Growing upward or wider requires clear headroom / ceiling overlap rejection.
	if (delta_h > 1.0e-6 || radius > ch->config.radius + 1.0e-6f) {
		const float margin = std::clamp(ch->config.skin_width * 0.5f, 0.001f, 0.005f);
		const float test_r = std::max(0.001f, radius - margin);
		const DQuat cap_rot = DQuat::from_to(SimdDVec3::unit_y(), up);
		const SpacePos old_top = ch->position.translated(up * old_hh);
		const SpacePos new_top = new_center.translated(up * new_hh);
		const SimdDVec3 top_disp = new_top - old_top;

		SpaceBounds query_b = SpaceBounds::from_center_extents(
			new_center, up.abs() * new_hh + SimdDVec3::splat(new_r + 0.05));
		query_b.expand_to_include(SpaceBounds::from_center_extents(old_top, SimdDVec3::splat(new_r + 0.05)));
		core::AlignedBuffer<uint32_t> cands;
		gather_filtered_candidates(query_b, *ch, bodies, broadphase, cands);

		if (!cands.empty()) {
			if (top_disp.length_sq() > 1.0e-10) {
				const CcdHit up_hit = QueryEngine::shape_cast_closest(
					ConvexPrimitive::make_sphere(test_r), old_top, DQuat::identity(), top_disp,
					ch->config.query_filter, bodies, shapes, cands.span());
				if (up_hit.hit || up_hit.initial_overlap) {
					return false;
				}
			}
			const CcdHit cap_hit = QueryEngine::shape_cast_closest(
				ConvexPrimitive::make_capsule(half_height, test_r), new_center, cap_rot, up * 1.0e-3,
				ch->config.query_filter, bodies, shapes, cands.span());
			if (cap_hit.initial_overlap) {
				return false;
			}
		}
	}

	if (ch->frame.attached && !ch->frame.seated) {
		ch->frame.local_pos = (SimdDVec3::from_vec3f(ch->frame.local_pos) + ch->last_ref_rot.inv_rotate(new_center - ch->position)).to_vec3f();
	}
	ch->config.half_height = half_height;
	ch->config.radius = radius;
	ch->position = new_center;
	return true;
}

Result<void> CharacterSystem::set_ignored_bodies(
	CharacterHandle h,
	std::span<const BodyHandle> bodies) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	BodyHandle unique[CharacterVirtual::kMaxIgnoredBodies]{};
	uint32_t count = 0u;
	for (const BodyHandle b : bodies) {
		if (!b.is_valid()) {
			continue;
		}
		bool dup = false;
		for (uint32_t i = 0u; i < count; ++i) {
			if (unique[i] == b) {
				dup = true;
				break;
			}
		}
		if (dup) {
			continue;
		}
		if (count >= CharacterVirtual::kMaxIgnoredBodies) {
			return ErrorCode::OutOfCapacity;
		}
		unique[count++] = b;
	}
	ch->ignored_count = count;
	for (uint32_t i = 0u; i < count; ++i) {
		ch->ignored_bodies[i] = unique[i];
	}
	for (uint32_t i = count; i < CharacterVirtual::kMaxIgnoredBodies; ++i) {
		ch->ignored_bodies[i] = BodyHandle::invalid();
	}
	return Result<void>::success();
}

Result<void> CharacterSystem::apply_water_submersion(
	CharacterHandle h,
	float submerged_fraction,
	float water_density,
	SimdVec3 water_vel,
	SimdVec3 gravity,
	double dt) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	if (!std::isfinite(submerged_fraction) || !std::isfinite(water_density) || water_density < 0.0f ||
	    !water_vel.is_finite() || !gravity.is_finite() || !std::isfinite(dt) || dt <= 0.0) {
		return ErrorCode::InvalidArgument;
	}
	const double f = std::clamp(static_cast<double>(submerged_fraction), 0.0, 1.0);
	if (f <= 0.0 || water_density <= 0.0f || ch->config.mass <= 0.0f || (ch->frame.attached && ch->frame.seated)) {
		return Result<void>::success();
	}

	const double r = static_cast<double>(std::max(0.01f, ch->config.radius));
	const double cyl_h = 2.0 * static_cast<double>(std::max(0.0f, ch->config.half_height));
	const double cap_vol = units::kPi * r * r * cyl_h + (4.0 / 3.0) * units::kPi * r * r * r;
	const double sub_vol = cap_vol * f;
	const double rho = static_cast<double>(water_density);
	const double mass = static_cast<double>(ch->config.mass);
	const SimdDVec3 g = SimdDVec3::from_vec3f(gravity);

	const SimdDVec3 v_before = ch->velocity;
	const SimdDVec3 dv_buoy = -g * ((rho * sub_vol / mass) * dt);
	const SimdDVec3 v_buoy = v_before + dv_buoy;

	const SimdDVec3 wv = SimdDVec3::from_vec3f(water_vel);
	const SimdDVec3 v_rel = v_buoy - wv;
	const double area = (2.0 * r * cyl_h + units::kPi * r * r) * f;
	constexpr double kCd = 0.85;
	const double drag_rate = (0.5 * rho * kCd * area * v_rel.length() + rho * sub_vol * (g.length() > 0.0 ? 0.5 : 0.25)) / mass;
	const SimdDVec3 v_after = wv + v_rel * std::exp(-std::clamp(drag_rate * dt, 0.0, 50.0));
	apply_character_dv(*ch, v_after - v_before);
	return Result<void>::success();
}

Result<void> CharacterSystem::solve_character_tether(
	CharacterHandle h,
	BodyHandle anchor_body,
	SimdVec3 local_anchor,
	float max_length,
	float compliance,
	double dt,
	BodyStore &bodies) noexcept {
	CharacterVirtual *ch = m_characters.find(h);
	if (ch == nullptr || !bodies.is_alive(anchor_body)) {
		return ErrorCode::InvalidHandle;
	}
	if (!local_anchor.is_finite() || !std::isfinite(max_length) || max_length < 0.0f ||
	    !std::isfinite(compliance) || compliance < 0.0f || !std::isfinite(dt) || dt <= 0.0) {
		return ErrorCode::InvalidArgument;
	}
	if (ch->frame.attached && ch->frame.seated) {
		return Result<void>::success();
	}

	const uint32_t slot = bodies.slot_of(anchor_body);
	const SpacePos bpos = bodies.positions()[slot];
	const DQuat brot = bodies.rotations()[slot];
	const SimdDVec3 r_b = brot.rotate(SimdDVec3::from_vec3f(local_anchor));
	const SpacePos anchor_pos = bpos.translated(r_b);
	const SimdDVec3 d_vec = ch->position - anchor_pos;
	const double dist = d_vec.length();
	const double max_len = static_cast<double>(max_length);
	// Unilateral tension-only cable: zero force when slack.
	if (dist <= max_len || dist <= 1.0e-12) {
		return Result<void>::success();
	}

	const SimdDVec3 n = d_vec / dist;
	const uint8_t mt = bodies.motion_types()[slot];
	const bool is_dyn = (mt == static_cast<uint8_t>(MotionType::Dynamic)) && (bodies.inv_masses()[slot] > 0.0f);
	const uint8_t dof = bodies.dof_masks()[slot];
	const double inv_m_b = is_dyn ? static_cast<double>(bodies.inv_masses()[slot]) : 0.0;
	const SimdVec3 inv_i_b = is_dyn ? bodies.inv_inertia_diags()[slot] : SimdVec3::zero();
	const double w_c = (ch->config.mass > 0.0f) ? (1.0 / static_cast<double>(ch->config.mass)) : 0.0;

	const DQuat eff_brot = is_dyn
		? (brot * DQuat::from_quat_f32(bodies.inertia_rots()[slot]).normalized_or_identity()).normalized_or_identity()
		: brot;
	const SimdDVec3 rxn = SimdDVec3::cross(r_b, n);
	const double w_b_lin = is_dyn ? inv_m_b * mask_lin_dof(n, dof).length_sq() : 0.0;
	const double w_b_ang = is_dyn ? SimdDVec3::dot(rxn, apply_world_inv_inertia(eff_brot, inv_i_b, rxn, dof)) : 0.0;
	const double alpha = static_cast<double>(compliance) / (dt * dt);
	const double denom = w_c + w_b_lin + w_b_ang + alpha;
	if (denom <= 1.0e-16) {
		return Result<void>::success();
	}

	const SimdDVec3 v_anchor = (mt == static_cast<uint8_t>(MotionType::Static))
		? SimdDVec3::zero()
		: (bodies.linear_velocities()[slot] + SimdDVec3::cross(bodies.angular_velocities()[slot], r_b));
	const bool char_rel_to_anchor = ch->frame.attached && !ch->frame.seated && (ch->frame.ref_body == anchor_body);
	const SimdDVec3 v_rel = char_rel_to_anchor ? ch->velocity : (ch->velocity - v_anchor);
	const double vn = SimdDVec3::dot(v_rel, n);
	const double c_err = dist - max_len;
	const double v_bias = std::min(c_err / dt, kMaxTetherBiasSpeed);
	const double j_mag = (std::max(0.0, vn) + v_bias) / denom;

	// Exact equal-and-opposite two-way impulse between character and anchor body.
	const SimdDVec3 j_body = n * j_mag;
	const SimdDVec3 j_char = -j_body;
	if (w_c > 0.0) {
		apply_character_dv(*ch, j_char * w_c);
	}
	ch->reaction_impulse += j_char.to_vec3f();
	if (is_dyn) {
		(void)bodies.apply_impulse_at_offset(anchor_body, j_body, r_b, true);
	}

	// Compliant XPBD position projection pulls tether back to rest length.
	const double dl_pos = c_err / denom;
	if (w_c > 0.0) {
		const SimdDVec3 dp = -n * (dl_pos * w_c);
		ch->position.advance(dp);
		if (ch->frame.attached && !ch->frame.seated) {
			ch->frame.local_pos = (SimdDVec3::from_vec3f(ch->frame.local_pos) + ch->last_ref_rot.inv_rotate(dp)).to_vec3f();
		}
	}
	if (is_dyn) {
		bodies.positions()[slot].advance(mask_lin_dof(n * (dl_pos * inv_m_b), dof));
		const SimdDVec3 dtheta = apply_world_inv_inertia(eff_brot, inv_i_b, SimdDVec3::cross(r_b, n * dl_pos), dof);
		if (dtheta.length_sq() > 0.0) {
			bodies.rotations()[slot] = bodies.rotations()[slot].integrate_angular_velocity(dtheta, 1.0);
		}
	}
	return Result<void>::success();
}

} // namespace boil::actors

// Boil Physics Engine — Layer 7 Stable C11 ABI v2 Extended Surface Implementation
// SPDX-License-Identifier: MIT

#include "boil_c_internal.hpp"

#include <algorithm>
#include <cstring>
#include <type_traits>

using namespace boil::c_api;

namespace {

constexpr uint32_t kMaxCheckpointBytes = 256u * 1024u * 1024u;
constexpr uint32_t kMaxContactDrain = 1u << 20u;
constexpr uint32_t kMaxCompoundChildren = 1u << 16u;
constexpr uint32_t kMaxWheels = 1024u;

constexpr bool valid_world(const BoilWorld *world) noexcept {
	return world && world->world;
}

template <typename EnumT, typename FieldT>
[[nodiscard]] bool read_c_enum(const FieldT *src, uint32_t max_valid, EnumT &out) noexcept {
	using RawT = std::conditional_t<sizeof(FieldT) == 1u, uint8_t,
		std::conditional_t<sizeof(FieldT) == 2u, uint16_t,
			std::conditional_t<sizeof(FieldT) == 4u, uint32_t, uint64_t>>>;
	RawT raw = 0u;
	std::memcpy(&raw, src, sizeof(raw));
	if (static_cast<uint64_t>(raw) > max_valid) return false;
	out = static_cast<EnumT>(static_cast<uint8_t>(raw));
	return true;
}

constexpr void write_crater_report(const boil::CraterReport &r, BoilCraterReport *out) noexcept {
	out->deformed = r.deformed;
	out->radius = r.radius;
	out->depth = r.depth;
	out->excavated_volume = r.excavated_volume;
	out->rim_volume = r.rim_volume;
	out->dirty_tiles = r.dirty_tiles;
	out->new_revision = r.new_revision;
}

constexpr void write_ray_hit(const boil::RayHitReport &r, BoilRayHit *out) noexcept {
	out->hit = r.hit;
	out->distance = r.distance;
	out->body = to_c_handle(r.body);
	out->sub_shape_id = r.sub_shape.bits;
	out->material_id = r.material;
	out->point = to_c_pos(r.point);
	out->normal = to_c_vec3f(r.normal);
}

} // namespace

extern "C" {

/* NOTE: boil_world_state_hash is already defined in boil_c_api.cpp. */

/* World Determinism, Checkpoints & Contact Drain */
BoilStatus boil_world_export_checkpoint(
	const BoilWorld *world, uint8_t *out_bytes, uint32_t max_bytes, uint32_t *out_size) {
	if (out_size) *out_size = 0u;
	if (!valid_world(world) || !out_size || (!out_bytes && max_bytes > 0u)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const std::span<uint8_t> buf = (out_bytes && max_bytes > 0u)
		? std::span<uint8_t>(out_bytes, max_bytes)
		: std::span<uint8_t>{};
	return finish_value(world->world->export_checkpoint(buf), out_size);
}

BoilStatus boil_world_import_checkpoint(
	BoilWorld *world, const uint8_t *in_bytes, uint32_t byte_count) {
	if (!valid_world(world) || !in_bytes || byte_count == 0u || byte_count > kMaxCheckpointBytes) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	return to_status(world->world->import_checkpoint(std::span<const uint8_t>(in_bytes, byte_count)));
}

BoilStatus boil_world_drain_contacts(
	BoilWorld *world, BoilContactEvent *out_events, uint32_t max_events, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count || (!out_events && max_events > 0u)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	if (max_events == 0u) {
		*out_count = world->world->drain_contact_events(std::span<boil::ContactEventReport>{});
		return BOIL_OK;
	}
	const uint32_t alloc_cap = std::min(max_events, kMaxContactDrain);
	TempBuffer<boil::ContactEventReport, 64u> buf;
	if (!buf.init(alloc_cap)) return BOIL_ERR_OUT_OF_MEMORY;
	const uint32_t count = std::min(world->world->drain_contact_events(buf.span()), alloc_cap);
	for (uint32_t i = 0u; i < count; ++i) {
		const boil::ContactEventReport &e = buf.data()[i];
		BoilContactEvent out{};
		out.body_a = to_c_handle(e.body_a);
		out.body_b = to_c_handle(e.body_b);
		out.sub_shape_a = e.sub_shape_a.bits;
		out.sub_shape_b = e.sub_shape_b.bits;
		out.material_a = e.material_a;
		out.material_b = e.material_b;
		out.world_point = to_c_pos(e.world_point);
		out.world_normal = to_c_vec3f(e.world_normal);
		out.normal_impulse = e.normal_impulse;
		out.tangent_impulse = e.tangent_impulse;
		out.dissipated_energy_j = e.dissipated_energy_j;
		out.penetration_depth = e.penetration_depth;
		out.closing_speed = e.closing_speed;
		out.is_sensor = e.is_sensor;
		out.is_new = e.is_new;
		out_events[i] = out;
	}
	*out_count = count;
	return BOIL_OK;
}

void boil_world_optimize_broadphase(BoilWorld *world) {
	if (valid_world(world)) world->world->optimize_broadphase();
}

/* Compounds, Decorators & Body Mutations / Fracture / Thermal */
BoilStatus boil_shape_create_compound(
	BoilWorld *world, const BoilCompoundChildDesc *children, uint32_t child_count, BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!valid_world(world) || !children || child_count == 0u ||
	    child_count > kMaxCompoundChildren || !out_shape) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	TempBuffer<boil::CompoundChildDesc, 32u> buf;
	if (!buf.init(child_count)) return BOIL_ERR_OUT_OF_MEMORY;
	for (uint32_t i = 0u; i < child_count; ++i) {
		const BoilCompoundChildDesc &src = children[i];
		boil::CompoundChildDesc dst{};
		dst.shape = from_c_handle<boil::ShapeTag>(src.shape);
		dst.local_pos = from_c_vec3f(src.local_pos);
		dst.local_rot = from_c_quatf(src.local_rot);
		dst.local_scale = from_c_vec3f(src.local_scale);
		buf.data()[i] = dst;
	}
	return finish_handle(world->world->create_compound_shape(buf.span()), out_shape);
}

BoilStatus boil_shape_set_compound_child_enabled(
	BoilWorld *world, BoilHandle compound, uint32_t child_index, bool enabled) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_compound_child_enabled(
		from_c_handle<boil::ShapeTag>(compound), child_index, enabled));
}

BoilStatus boil_shape_create_offset_com(
	BoilWorld *world, BoilHandle child, BoilVec3f com_offset, BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!valid_world(world) || !out_shape) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_handle(
		world->world->create_offset_com_shape(from_c_handle<boil::ShapeTag>(child), from_c_vec3f(com_offset)),
		out_shape);
}

BoilStatus boil_body_set_motion_type(
	BoilWorld *world, BoilHandle body, BoilMotionType motion_type, float mass_if_dynamic, BoilVec3f inertia_if_dynamic) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	boil::MotionType mt = boil::MotionType::Dynamic;
	if (!read_c_enum(&motion_type, static_cast<uint32_t>(boil::MotionType::Dynamic), mt)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	return to_status(world->world->set_body_motion_type(
		from_c_handle<boil::BodyTag>(body), mt, mass_if_dynamic, from_c_vec3f(inertia_if_dynamic)));
}

BoilStatus boil_body_set_shape(BoilWorld *world, BoilHandle body, BoilHandle shape) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_shape(
		from_c_handle<boil::BodyTag>(body), from_c_handle<boil::ShapeTag>(shape)));
}

BoilStatus boil_body_set_active(BoilWorld *world, BoilHandle body, bool active) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_active(from_c_handle<boil::BodyTag>(body), active));
}

bool boil_body_is_active(const BoilWorld *world, BoilHandle body) {
	return valid_world(world) && world->world->is_body_active(from_c_handle<boil::BodyTag>(body));
}

BoilStatus boil_body_set_can_sleep(BoilWorld *world, BoilHandle body, bool can_sleep) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_can_sleep(from_c_handle<boil::BodyTag>(body), can_sleep));
}

BoilStatus boil_body_set_dof_mask(BoilWorld *world, BoilHandle body, uint8_t dof_mask) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_dof_mask(from_c_handle<boil::BodyTag>(body), dof_mask));
}

BoilStatus boil_body_set_solver_overrides(
	BoilWorld *world, BoilHandle body, uint8_t min_vel_iters, uint8_t min_pos_iters, uint8_t min_substeps) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_solver_overrides(
		from_c_handle<boil::BodyTag>(body), min_vel_iters, min_pos_iters, min_substeps));
}

BoilStatus boil_body_set_mass_props_conserving(
	BoilWorld *world, BoilHandle body, float new_mass, BoilVec3f new_inertia_diag, BoilVec3d com_shift_local) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_mass_properties_conserving_momentum(
		from_c_handle<boil::BodyTag>(body), new_mass, from_c_vec3f(new_inertia_diag), from_c_vec3d(com_shift_local)));
}

BoilStatus boil_body_set_inertia_tensor_3x3(
	BoilWorld *world, BoilHandle body, float ixx, float iyy, float izz, float ixy, float ixz, float iyz) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_inertia_tensor_3x3(
		from_c_handle<boil::BodyTag>(body), ixx, iyy, izz, ixy, ixz, iyz));
}

BoilStatus boil_body_set_internal_angular_momentum(BoilWorld *world, BoilHandle body, BoilVec3d local_L) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_internal_angular_momentum(
		from_c_handle<boil::BodyTag>(body), from_c_vec3d(local_L)));
}

BoilStatus boil_body_get_internal_angular_momentum(
	const BoilWorld *world, BoilHandle body, BoilVec3d *out_local_L) {
	if (out_local_L) *out_local_L = BoilVec3d{0.0, 0.0, 0.0};
	if (!valid_world(world) || !out_local_L) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_body_internal_angular_momentum(from_c_handle<boil::BodyTag>(body));
	if (!res.ok()) return to_status(res.error());
	*out_local_L = to_c_vec3d(res.value());
	return BOIL_OK;
}

BoilStatus boil_body_set_thermal_ablation(
	BoilWorld *world, BoilHandle body, bool enabled, float nose_radius_m, float area_m2, float ablation_temp_k,
	float heat_of_ablation, float specific_heat, float emissivity, float min_dry_mass_kg) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_thermal_ablation(
		from_c_handle<boil::BodyTag>(body), enabled, nose_radius_m, area_m2, ablation_temp_k,
		heat_of_ablation, specific_heat, emissivity, min_dry_mass_kg));
}

BoilStatus boil_body_get_thermal_state(
	const BoilWorld *world, BoilHandle body, BoilBodyThermalState *out_state) {
	if (out_state) *out_state = BoilBodyThermalState{};
	if (!valid_world(world) || !out_state) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_body_thermal_state(from_c_handle<boil::BodyTag>(body));
	if (!res.ok()) return to_status(res.error());
	const boil::BodyThermalStateReport &s = res.value();
	out_state->surface_temp_k = s.surface_temp_k;
	out_state->dynamic_pressure_pa = s.dynamic_pressure_pa;
	out_state->heat_dose_j_m2 = s.heat_dose_j_m2;
	out_state->total_ablated_kg = s.total_ablated_kg;
	return BOIL_OK;
}

BoilStatus boil_body_eject_mass(
	BoilWorld *world, BoilHandle body, double mass_kg, BoilVec3d local_offset, BoilVec3d exhaust_vel_world) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->eject_body_mass(
		from_c_handle<boil::BodyTag>(body), mass_kg, from_c_vec3d(local_offset), from_c_vec3d(exhaust_vel_world)));
}

BoilStatus boil_body_split_conserving(
	BoilWorld *world, BoilHandle parent, double mass_fraction_a, BoilVec3d local_offset_a,
	BoilVec3d separation_impulse_world, BoilHandle shape_a, BoilHandle shape_b,
	BoilHandle *out_child_a, BoilHandle *out_child_b) {
	if (out_child_a) *out_child_a = invalid_c_handle();
	if (out_child_b) *out_child_b = invalid_c_handle();
	if (!valid_world(world) || !out_child_a || !out_child_b) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->split_body_conserving_momentum(
		from_c_handle<boil::BodyTag>(parent), mass_fraction_a, from_c_vec3d(local_offset_a),
		from_c_vec3d(separation_impulse_world), from_c_handle<boil::ShapeTag>(shape_a),
		from_c_handle<boil::ShapeTag>(shape_b));
	if (!res.ok()) return to_status(res.error());
	*out_child_a = to_c_handle(res.value().child_a);
	*out_child_b = to_c_handle(res.value().child_b);
	return BOIL_OK;
}

BoilStatus boil_body_weld_conserving(
	BoilWorld *world, BoilHandle body_a, BoilHandle body_b, BoilHandle welded_shape) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->weld_bodies_conserving_momentum(
		from_c_handle<boil::BodyTag>(body_a), from_c_handle<boil::BodyTag>(body_b),
		from_c_handle<boil::ShapeTag>(welded_shape)));
}

/* Joint Runtime Mutators, Rebind & Full Reaction */
BoilStatus boil_joint_get_reaction_ex(
	const BoilWorld *world, BoilHandle joint, BoilJointReactionEx *out_reaction) {
	if (out_reaction) *out_reaction = BoilJointReactionEx{};
	if (!valid_world(world) || !out_reaction) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_joint_reaction(from_c_handle<boil::ConstraintTag>(joint));
	if (!res.ok()) return to_status(res.error());
	const boil::JointReactionReport &r = res.value();
	out_reaction->linear_impulse = r.linear_impulse;
	out_reaction->angular_impulse = r.angular_impulse;
	out_reaction->broken = r.broken;
	out_reaction->motor_work_joules = r.motor_work_joules;
	out_reaction->positive_motor_work_joules = r.positive_motor_work_joules;
	out_reaction->linear_impulse_vec = to_c_vec3f(r.linear_impulse_vec);
	out_reaction->angular_impulse_vec = to_c_vec3f(r.angular_impulse_vec);
	out_reaction->peak_substep_impulse = r.peak_substep_impulse;
	out_reaction->overload_fraction = r.overload_fraction;
	out_reaction->yield_work_joules = r.yield_work_joules;
	out_reaction->solved = r.solved;
	return BOIL_OK;
}

BoilStatus boil_joint_set_enabled(BoilWorld *world, BoilHandle joint, bool enabled) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_joint_enabled(from_c_handle<boil::ConstraintTag>(joint), enabled));
}

bool boil_joint_is_enabled(const BoilWorld *world, BoilHandle joint) {
	return valid_world(world) && world->world->is_joint_enabled(from_c_handle<boil::ConstraintTag>(joint));
}

BoilStatus boil_joint_set_motor(
	BoilWorld *world, BoilHandle joint, uint8_t mode, float target, float max_effort) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	boil::JointMotorMode mm = boil::JointMotorMode::Off;
	if (!read_c_enum(&mode, static_cast<uint32_t>(boil::JointMotorMode::Position), mm)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	return to_status(world->world->set_joint_motor(
		from_c_handle<boil::ConstraintTag>(joint), mm, target, max_effort));
}

BoilStatus boil_joint_set_dof_motor(
	BoilWorld *world, BoilHandle joint, uint32_t dof_index, uint8_t mode,
	float target, float max_effort, float kp, float kd) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	boil::JointMotorMode mm = boil::JointMotorMode::Off;
	if (!read_c_enum(&mode, static_cast<uint32_t>(boil::JointMotorMode::Position), mm)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	return to_status(world->world->set_joint_dof_motor(
		from_c_handle<boil::ConstraintTag>(joint), dof_index, mm, target, max_effort, kp, kd));
}

BoilStatus boil_joint_set_limits(
	BoilWorld *world, BoilHandle joint, bool has_limits, float min_limit, float max_limit) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_joint_limits(
		from_c_handle<boil::ConstraintTag>(joint), has_limits, min_limit, max_limit));
}

BoilStatus boil_joint_rebind(
	BoilWorld *world, BoilHandle joint, BoilHandle new_a, BoilVec3f new_local_pos_a,
	BoilHandle new_b, BoilVec3f new_local_pos_b, bool preserve_warm_start) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->rebind_joint(
		from_c_handle<boil::ConstraintTag>(joint),
		from_c_handle<boil::BodyTag>(new_a), from_c_vec3f(new_local_pos_a),
		from_c_handle<boil::BodyTag>(new_b), from_c_vec3f(new_local_pos_b),
		preserve_warm_start));
}

/* Soft Body Cables, Detach & Tether Remap */
BoilStatus boil_soft_create_cable(
	BoilWorld *world, BoilWorldPos origin, uint32_t num_verts, BoilVec3f start_local, BoilVec3f end_local,
	float total_mass, float stretch_compliance, float bend_compliance, bool tension_only, BoilHandle *out_sb) {
	if (out_sb) *out_sb = invalid_c_handle();
	if (!valid_world(world) || !out_sb) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_handle(
		world->world->create_cable_soft_body(
			from_c_pos(origin), num_verts, from_c_vec3f(start_local), from_c_vec3f(end_local),
			total_mass, stretch_compliance, bend_compliance, tension_only),
		out_sb);
}

BoilStatus boil_soft_detach_pins(
	BoilWorld *world, BoilHandle sb, BoilHandle body, uint32_t *out_removed) {
	if (out_removed) *out_removed = 0u;
	if (!valid_world(world) || !out_removed) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_value(
		world->world->detach_soft_body_pins(
			from_c_handle<boil::SoftBodyTag>(sb), from_c_handle<boil::BodyTag>(body)),
		out_removed);
}

BoilStatus boil_soft_set_tether_length(
	BoilWorld *world, BoilHandle sb, uint32_t pin_index, float new_rest_len) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_soft_tether_rest_length(
		from_c_handle<boil::SoftBodyTag>(sb), pin_index, new_rest_len));
}

/* Character Frame, EVA, Resize, Tether & Extended Readout */
BoilStatus boil_character_get_state_ex(
	const BoilWorld *world, BoilHandle ch, BoilCharacterStateEx *out_state) {
	if (out_state) {
		*out_state = BoilCharacterStateEx{};
		out_state->support_body = invalid_c_handle();
	}
	if (!valid_world(world) || !out_state) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_character_state(from_c_handle<boil::CharacterTag>(ch));
	if (!res.ok()) return to_status(res.error());
	const boil::CharacterStateReport &s = res.value();
	out_state->position = to_c_pos(s.position);
	out_state->velocity = to_c_vec3d(s.velocity);
	out_state->ground_normal = to_c_vec3f(s.ground_normal);
	out_state->ground_state = static_cast<uint8_t>(s.ground_state);
	out_state->support_body = to_c_handle(s.support_body);
	out_state->walked_stairs = s.walked_stairs;
	out_state->ground_point = to_c_pos(s.ground_point);
	out_state->ground_velocity = to_c_vec3d(s.ground_velocity);
	out_state->ground_material = s.ground_material;
	out_state->hardest_impact_speed = s.hardest_impact_speed;
	out_state->reaction_impulse = to_c_vec3f(s.reaction_impulse);
	out_state->zero_g = s.zero_g;
	out_state->seated = s.seated;
	return BOIL_OK;
}

BoilStatus boil_character_apply_impulse(BoilWorld *world, BoilHandle ch, BoilVec3d impulse) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->apply_character_impulse(
		from_c_handle<boil::CharacterTag>(ch), from_c_vec3d(impulse)));
}

BoilStatus boil_character_set_up(BoilWorld *world, BoilHandle ch, BoilVec3f up_unit, bool use_override) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_character_up(
		from_c_handle<boil::CharacterTag>(ch), from_c_vec3f(up_unit), use_override));
}

BoilStatus boil_character_set_zero_g(BoilWorld *world, BoilHandle ch, bool zero_g) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_character_zero_g(from_c_handle<boil::CharacterTag>(ch), zero_g));
}

BoilStatus boil_character_set_frame(
	BoilWorld *world, BoilHandle ch, BoilHandle ref_body, bool seated, bool preserve_world_pose) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_character_frame(
		from_c_handle<boil::CharacterTag>(ch), from_c_handle<boil::BodyTag>(ref_body), seated, preserve_world_pose));
}

BoilStatus boil_character_detach_frame(BoilWorld *world, BoilHandle ch) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->detach_character_frame(from_c_handle<boil::CharacterTag>(ch)));
}

BoilStatus boil_character_set_shape(
	BoilWorld *world, BoilHandle ch, float half_height, float radius, bool *out_resized) {
	if (out_resized) *out_resized = false;
	if (!valid_world(world) || !out_resized) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_value(
		world->world->set_character_shape(from_c_handle<boil::CharacterTag>(ch), half_height, radius),
		out_resized);
}

BoilStatus boil_character_solve_tether(
	BoilWorld *world, BoilHandle ch, BoilHandle anchor_body, BoilVec3f local_anchor,
	float max_length, float compliance, double dt) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->solve_character_tether(
		from_c_handle<boil::CharacterTag>(ch), from_c_handle<boil::BodyTag>(anchor_body),
		from_c_vec3f(local_anchor), max_length, compliance, dt));
}

/* Ackermann / Contact-Width / ABS / Bekker Vehicle Creation */
BoilStatus boil_vehicle_create_ex(
	BoilWorld *world, uint8_t kind, BoilHandle chassis, const BoilWheelDesc *wheels,
	const float *contact_widths, const bool *is_handbraked, const float *steer_scales,
	uint32_t wheel_count, float max_drive_torque, bool enable_ackermann, bool enable_abs,
	float bekker_compaction_resistance, BoilHandle *out_vehicle) {
	if (out_vehicle) *out_vehicle = invalid_c_handle();
	if (!valid_world(world) || !wheels || wheel_count == 0u || wheel_count > kMaxWheels || !out_vehicle) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	boil::VehicleKind vk = boil::VehicleKind::Wheeled;
	if (!read_c_enum(&kind, static_cast<uint32_t>(boil::VehicleKind::Motorcycle), vk)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	TempBuffer<boil::WheelDesc, 16u> buf;
	if (!buf.init(wheel_count)) return BOIL_ERR_OUT_OF_MEMORY;
	for (uint32_t i = 0u; i < wheel_count; ++i) {
		const BoilWheelDesc &s = wheels[i];
		boil::WheelDesc d{};
		d.local_attach = from_c_vec3f(s.local_attach);
		d.suspension_dir = from_c_vec3f(s.suspension_dir);
		d.min_len = s.min_len;
		d.max_len = s.max_len;
		d.spring_k = s.spring_k;
		d.damper_c = s.damper_c;
		d.bump_stop_k = s.bump_stop_k;
		d.wheel_radius = s.wheel_radius;
		d.wheel_inertia = s.wheel_inertia;
		d.max_steer_rad = s.max_steer_rad;
		d.max_brake_torque = s.max_brake_torque;
		d.grip_long = s.grip_long;
		d.grip_lat = s.grip_lat;
		d.is_driven = s.is_driven;
		d.is_steerable = s.is_steerable;
		d.contact_width = contact_widths ? contact_widths[i] : 0.0f;
		d.is_handbraked = is_handbraked ? is_handbraked[i] : true;
		d.steer_scale = steer_scales ? steer_scales[i] : 1.0f;
		buf.data()[i] = d;
	}
	boil::VehicleDesc vdesc{};
	vdesc.kind = vk;
	vdesc.chassis = from_c_handle<boil::BodyTag>(chassis);
	vdesc.max_drive_torque = max_drive_torque;
	vdesc.enable_ackermann = enable_ackermann;
	vdesc.enable_abs = enable_abs;
	vdesc.bekker_compaction_resistance = bekker_compaction_resistance;
	return finish_handle(world->world->create_vehicle(vdesc, buf.span()), out_vehicle);
}

/* Terrain Soil, Scour, LevelPad, Talus & Spherical Planets */
BoilStatus boil_terrain_relax_talus(
	BoilWorld *world, BoilHandle terrain, BoilWorldPos center, float radius_m, uint32_t iterations, uint32_t *out_cells) {
	if (out_cells) *out_cells = 0u;
	if (!valid_world(world) || !out_cells) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_value(
		world->world->relax_terrain_talus(
			from_c_handle<boil::TerrainTag>(terrain), from_c_pos(center), radius_m, iterations),
		out_cells);
}

BoilStatus boil_terrain_apply_level_pad(
	BoilWorld *world, BoilHandle terrain, BoilWorldPos center, float radius_m, float blend_width_m,
	float target_height_m, bool harden_pad, uint32_t *out_cells) {
	if (out_cells) *out_cells = 0u;
	if (!valid_world(world) || !out_cells) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_value(
		world->world->apply_terrain_level_pad(
			from_c_handle<boil::TerrainTag>(terrain), from_c_pos(center), radius_m, blend_width_m,
			target_height_m, harden_pad),
		out_cells);
}

BoilStatus boil_terrain_carve_rut(
	BoilWorld *world, BoilHandle terrain, BoilWorldPos contact_world, float wheel_width_m, float sinkage_m) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->carve_terrain_rut(
		from_c_handle<boil::TerrainTag>(terrain), from_c_pos(contact_world), wheel_width_m, sinkage_m));
}

BoilStatus boil_terrain_evaluate_plume_scour(
	BoilWorld *world, BoilHandle terrain, BoilWorldPos nozzle_world, BoilVec3f plume_dir_unit,
	float thrust_n, float nozzle_exit_radius, float dt, bool carve_terrain, BoilPlumeScourReport *out_report) {
	if (out_report) *out_report = BoilPlumeScourReport{};
	if (!valid_world(world) || !out_report) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->evaluate_plume_scour(
		from_c_handle<boil::TerrainTag>(terrain), from_c_pos(nozzle_world), from_c_vec3f(plume_dir_unit),
		thrust_n, nozzle_exit_radius, dt, carve_terrain);
	if (!res.ok()) return to_status(res.error());
	const boil::PlumeScourReport &r = res.value();
	out_report->hit = r.hit;
	out_report->hit_water = r.hit_water;
	out_report->impact_point = to_c_pos(r.impact_point);
	out_report->impact_distance_m = r.impact_distance_m;
	out_report->impingement_pressure_pa = r.impingement_pressure_pa;
	out_report->submerged_depth_m = r.submerged_depth_m;
	out_report->spray_flux_kg_s = r.spray_flux_kg_s;
	out_report->eroded_volume_m3 = r.eroded_volume_m3;
	return BOIL_OK;
}

BoilStatus boil_spherical_terrain_create(
	BoilWorld *world, BoilWorldPos center, double radius_m, uint32_t face_res, uint32_t material_id, BoilHandle *out_terrain) {
	if (out_terrain) *out_terrain = invalid_c_handle();
	if (!valid_world(world) || !out_terrain) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_handle(
		world->world->create_spherical_terrain(from_c_pos(center), radius_m, face_res, material_id),
		out_terrain);
}

BoilStatus boil_spherical_terrain_sample_altitude(
	const BoilWorld *world, BoilHandle terrain, BoilWorldPos world_pos, double *out_altitude) {
	if (out_altitude) *out_altitude = 0.0;
	if (!valid_world(world) || !out_altitude) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_value(
		world->world->sample_spherical_terrain_altitude(
			from_c_handle<boil::TerrainTag>(terrain), from_c_pos(world_pos)),
		out_altitude);
}

BoilStatus boil_spherical_terrain_apply_crater(
	BoilWorld *world, BoilHandle terrain, BoilWorldPos world_point, float kinetic_energy_j, float footprint_radius,
	BoilCraterReport *out_report) {
	if (out_report) *out_report = BoilCraterReport{};
	if (!valid_world(world) || !out_report) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->apply_spherical_terrain_crater(
		from_c_handle<boil::TerrainTag>(terrain), from_c_pos(world_point), kinetic_energy_j, footprint_radius);
	if (!res.ok()) return to_status(res.error());
	write_crater_report(res.value(), out_report);
	return BOIL_OK;
}

/* Wake Occlusion, Orbital Rails & Rich Queries */
float boil_aero_evaluate_wake_occlusion(const BoilWorld *world, BoilHandle target, BoilVec3f flow_dir_world) {
	if (!valid_world(world)) return 1.0f;
	return world->world->evaluate_wake_occlusion(
		from_c_handle<boil::BodyTag>(target), from_c_vec3f(flow_dir_world));
}

BoilStatus boil_orbital_freeze_to_rails(
	const BoilWorld *world, BoilHandle body, BoilWorldPos primary_pos, BoilVec3d primary_vel,
	BoilFrozenCoastState *out_state) {
	if (out_state) *out_state = BoilFrozenCoastState{};
	if (!valid_world(world) || !out_state) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->freeze_body_to_rails(
		from_c_handle<boil::BodyTag>(body), from_c_pos(primary_pos), from_c_vec3d(primary_vel));
	if (!res.ok()) return to_status(res.error());
	const boil::FrozenCoastReport &s = res.value();
	out_state->primary_pos = to_c_pos(s.primary_pos);
	out_state->primary_vel = to_c_vec3d(s.primary_vel);
	out_state->rel_pos = to_c_vec3d(s.rel_pos);
	out_state->rel_vel = to_c_vec3d(s.rel_vel);
	out_state->rotation = to_c_quatd(s.rotation);
	out_state->angular_velocity = to_c_vec3d(s.angular_velocity);
	return BOIL_OK;
}

BoilStatus boil_orbital_thaw_from_rails(
	BoilWorld *world, BoilHandle body, const BoilFrozenCoastState *state, double dt, double mu_gm,
	BoilWorldPos primary_pos_end, BoilVec3d primary_vel_end) {
	if (!valid_world(world) || !state) return BOIL_ERR_INVALID_ARGUMENT;
	boil::FrozenCoastReport cpp{};
	cpp.primary_pos = from_c_pos(state->primary_pos);
	cpp.primary_vel = from_c_vec3d(state->primary_vel);
	cpp.rel_pos = from_c_vec3d(state->rel_pos);
	cpp.rel_vel = from_c_vec3d(state->rel_vel);
	cpp.rotation = from_c_quatd(state->rotation);
	cpp.angular_velocity = from_c_vec3d(state->angular_velocity);
	return to_status(world->world->thaw_body_from_rails(
		from_c_handle<boil::BodyTag>(body), cpp, dt, mu_gm,
		from_c_pos(primary_pos_end), from_c_vec3d(primary_vel_end)));
}

BoilStatus boil_query_shape_cast_capsule(
	const BoilWorld *world, BoilWorldPos origin, BoilQuatd rotation, float half_height, float radius,
	BoilVec3d displacement, BoilHandle ignore_body, BoilRayHit *out_hit) {
	if (out_hit) {
		*out_hit = BoilRayHit{};
		out_hit->body = invalid_c_handle();
		out_hit->sub_shape_id = boil::kEmptySubShapeId;
	}
	if (!valid_world(world) || !out_hit) return BOIL_ERR_INVALID_ARGUMENT;
	boil::QueryFilterDesc filter{};
	filter.ignore_body = from_c_handle<boil::BodyTag>(ignore_body);
	const boil::RayHitReport r = world->world->shape_cast_capsule(
		from_c_pos(origin), from_c_quatd(rotation), half_height, radius, from_c_vec3d(displacement), filter);
	write_ray_hit(r, out_hit);
	return BOIL_OK;
}

BoilStatus boil_query_closest_point(
	const BoilWorld *world, BoilWorldPos probe, double max_radius, BoilHandle ignore_body,
	BoilOverlapHit *out_hit, bool *out_found) {
	if (out_found) *out_found = false;
	if (out_hit) {
		*out_hit = BoilOverlapHit{};
		out_hit->body = invalid_c_handle();
		out_hit->sub_shape = boil::kEmptySubShapeId;
	}
	if (!valid_world(world) || !out_hit || !out_found) return BOIL_ERR_INVALID_ARGUMENT;
	boil::QueryFilterDesc filter{};
	filter.ignore_body = from_c_handle<boil::BodyTag>(ignore_body);
	const boil::ClosestPointReport r = world->world->closest_point(from_c_pos(probe), max_radius, filter);
	*out_found = r.hit;
	if (r.hit) {
		out_hit->body = to_c_handle(r.body);
		out_hit->sub_shape = r.sub_shape.bits;
		out_hit->material_id = r.material;
		out_hit->point = to_c_pos(r.point);
		out_hit->normal = to_c_vec3f(r.normal);
		out_hit->penetration = static_cast<float>(r.distance);
	}
	return BOIL_OK;
}

/* Relativity & Metal GPU Status */
BoilStatus boil_world_set_relativity(BoilWorld *world, bool enabled, double speed_of_light_mps) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_relativity(enabled, speed_of_light_mps));
}

BoilStatus boil_body_get_proper_time(const BoilWorld *world, BoilHandle body, double *out_proper_time_s) {
	if (out_proper_time_s) *out_proper_time_s = 0.0;
	if (!valid_world(world) || !out_proper_time_s) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_value(
		world->world->get_body_proper_time(from_c_handle<boil::BodyTag>(body)),
		out_proper_time_s);
}

BoilStatus boil_world_get_gpu_status(
	const BoilWorld *world, bool *out_metal_ready, bool *out_library_loaded) {
	if (out_metal_ready) *out_metal_ready = false;
	if (out_library_loaded) *out_library_loaded = false;
	if (!valid_world(world) || !out_metal_ready || !out_library_loaded) return BOIL_ERR_INVALID_ARGUMENT;
	world->world->get_gpu_status(*out_metal_ready, *out_library_loaded);
	return BOIL_OK;
}

} // extern "C"

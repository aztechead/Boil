// Boil Physics Engine — Layer 7 Stable C11 ABI v2 Extensions Implementation
// SPDX-License-Identifier: MIT

#include "boil_c_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

using namespace boil::c_api;

namespace {

constexpr size_t kMaxBatchCount = 1u << 22u;
constexpr uint32_t kMaxWheels = 1024u;
constexpr uint32_t kMaxRagdollBones = 256u;
constexpr uint32_t kMaxVertQuery = 1u << 20u;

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

[[nodiscard]] bool parse_body_desc_safe(const BoilBodyDesc &src, boil::BodyDesc &out) noexcept {
	boil::MotionType mt = boil::MotionType::Dynamic;
	boil::MotionQuality mq = boil::MotionQuality::Discrete;
	if (!read_c_enum(&src.motion_type, static_cast<uint32_t>(boil::MotionType::Dynamic), mt)) return false;
	if (!read_c_enum(&src.motion_quality, static_cast<uint32_t>(boil::MotionQuality::LinearCast), mq)) return false;
	out.position = from_c_pos(src.position);
	out.rotation = from_c_quatd(src.rotation);
	out.linear_velocity = from_c_vec3d(src.linear_velocity);
	out.angular_velocity = from_c_vec3d(src.angular_velocity);
	out.shape = from_c_handle<boil::ShapeTag>(src.shape);
	out.frame = from_c_handle<boil::FrameTag>(src.frame);
	out.material = src.material_id;
	out.layer = src.layer;
	out.collision_mask = src.collision_mask;
	out.motion_type = mt;
	out.motion_quality = mq;
	out.dof_mask = src.dof_mask;
	out.mass = src.mass;
	out.inertia_diag = from_c_vec3f(src.inertia_diag);
	out.linear_damping = src.linear_damping;
	out.angular_damping = src.angular_damping;
	out.start_active = src.start_active;
	out.user_data = src.user_data;
	return true;
}

constexpr boil::WheelDesc from_c_wheel_desc(const BoilWheelDesc &d) noexcept {
	return boil::WheelDesc{
		from_c_vec3f(d.local_attach), from_c_vec3f(d.suspension_dir),
		d.min_len, d.max_len, d.spring_k, d.damper_c, d.bump_stop_k,
		d.wheel_radius, d.wheel_inertia, d.max_steer_rad, d.max_brake_torque,
		d.grip_long, d.grip_lat, d.is_driven, d.is_steerable, 0.0f,
	};
}

constexpr bool valid_world(const BoilWorld *world) noexcept {
	return world && world->world;
}

} // namespace

extern "C" {

/* Interstellar Spatial Query Extension */
uint32_t boil_query_overlap_sphere(
	const BoilWorld *world, BoilWorldPos center, double radius, BoilHandle *out_bodies, uint32_t max_bodies) {
	if (!valid_world(world) || !out_bodies || max_bodies == 0u || !std::isfinite(radius) || radius < 0.0) return 0u;
	const uint32_t alloc_cap = std::min(max_bodies, std::min(world->world->body_count(), static_cast<uint32_t>(kMaxBatchCount)));
	if (alloc_cap == 0u) return 0u;
	TempBuffer<boil::BodyHandle, 128u> buf;
	if (!buf.init(alloc_cap)) return 0u;
	const uint32_t count = std::min(
		world->world->overlap_sphere(from_c_pos(center), radius, boil::QueryFilterDesc{}, buf.span()), alloc_cap);
	for (uint32_t i = 0u; i < count; ++i) out_bodies[i] = to_c_handle(buf.data()[i]);
	return count;
}

/* World, Gravity, Frames & Materials */
void boil_world_set_uniform_gravity(BoilWorld *world, BoilVec3d gravity) {
	if (valid_world(world)) world->world->set_uniform_gravity(from_c_vec3d(gravity));
}

BoilStatus boil_gravity_add_source(
	BoilWorld *world, BoilWorldPos center, double mu_gm, double surface_radius, double softening, uint32_t *out_id) {
	if (out_id) *out_id = boil::kInvalidIndex;
	if (!valid_world(world) || !out_id) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::GravitySourceDesc src{from_c_pos(center), mu_gm, surface_radius, softening, true};
	return finish_value(world->world->add_gravity_source(src), out_id);
}

void boil_gravity_clear_sources(BoilWorld *world) {
	if (valid_world(world)) world->world->clear_gravity_sources();
}

BoilVec3d boil_gravity_sample(const BoilWorld *world, BoilWorldPos pos) {
	if (!valid_world(world)) return BoilVec3d{0.0, 0.0, 0.0};
	return to_c_vec3d(world->world->sample_gravity(from_c_pos(pos)));
}

BoilStatus boil_material_register(BoilWorld *world, const BoilMaterialDesc *desc, uint32_t *out_id) {
	if (out_id) *out_id = boil::kInvalidIndex;
	if (!valid_world(world) || !desc || !out_id) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::MaterialDesc cpp_desc{
		desc->friction_static, desc->friction_kinetic, desc->restitution, desc->density,
		desc->hardness, desc->compaction, desc->angle_of_repose_rad, desc->drag_coeff,
	};
	return finish_value(world->world->register_material(cpp_desc), out_id);
}

BoilStatus boil_frame_create(
	BoilWorld *world, BoilHandle parent, BoilWorldPos local_origin, BoilVec3d local_vel,
	BoilVec3d local_acc, BoilQuatd local_rot, BoilVec3d local_omega, BoilVec3d local_alpha, BoilHandle *out_frame) {
	if (out_frame) *out_frame = invalid_c_handle();
	if (!valid_world(world) || !out_frame) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::FrameDesc desc{
		from_c_handle<boil::FrameTag>(parent), from_c_pos(local_origin), from_c_vec3d(local_vel),
		from_c_vec3d(local_acc), from_c_quatd(local_rot), from_c_vec3d(local_omega), from_c_vec3d(local_alpha),
	};
	return finish_handle(world->world->create_frame(desc), out_frame);
}

BoilStatus boil_frame_destroy(BoilWorld *world, BoilHandle frame) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->destroy_frame(from_c_handle<boil::FrameTag>(frame)));
}

/* Extra Shapes & Body Controls */
BoilStatus boil_shape_create_cylinder(
	BoilWorld *world, float half_height, float radius, float convex_radius, BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!valid_world(world) || !out_shape) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_handle(world->world->create_cylinder_shape(half_height, radius, convex_radius), out_shape);
}

BoilStatus boil_shape_create_tapered_capsule(
	BoilWorld *world, float half_height, float top_radius, float bottom_radius, BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!valid_world(world) || !out_shape) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_handle(world->world->create_tapered_capsule_shape(half_height, top_radius, bottom_radius), out_shape);
}

BoilStatus boil_shape_create_tapered_cylinder(
	BoilWorld *world, float half_height, float top_radius, float bottom_radius, float convex_radius, BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!valid_world(world) || !out_shape) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_handle(
		world->world->create_tapered_cylinder_shape(half_height, top_radius, bottom_radius, convex_radius), out_shape);
}

BoilStatus boil_shape_create_convex_hull(
	BoilWorld *world, const BoilVec3f *points, size_t point_count, float convex_radius, BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!valid_world(world) || !points || point_count < 4u || point_count > kMaxBatchCount || !out_shape) return BOIL_ERR_INVALID_ARGUMENT;
	TempBuffer<boil::Vec3f, 128u> buf;
	if (!buf.init(point_count)) return BOIL_ERR_OUT_OF_MEMORY;
	for (size_t i = 0u; i < point_count; ++i) buf.data()[i] = from_c_vec3f(points[i]);
	return finish_handle(world->world->create_convex_hull_shape(buf.span(), convex_radius), out_shape);
}

BoilStatus boil_body_create_batch(
	BoilWorld *world, const BoilBodyDesc *descs, size_t count, BoilHandle *out_bodies) {
	if (!valid_world(world) || !descs || !out_bodies || count == 0u || count > kMaxBatchCount) return BOIL_ERR_INVALID_ARGUMENT;
	for (size_t i = 0u; i < count; ++i) out_bodies[i] = invalid_c_handle();
	TempBuffer<boil::BodyDesc, 64u> cpp_descs;
	TempBuffer<boil::BodyHandle, 64u> cpp_handles;
	if (!cpp_descs.init(count) || !cpp_handles.init(count)) return BOIL_ERR_OUT_OF_MEMORY;
	for (size_t i = 0u; i < count; ++i) {
		if (!parse_body_desc_safe(descs[i], cpp_descs.data()[i])) return BOIL_ERR_INVALID_ARGUMENT;
	}
	const auto res = world->world->create_bodies_batch(cpp_descs.span(), cpp_handles.span());
	if (!res.ok()) return to_status(res.error());
	for (size_t i = 0u; i < count; ++i) out_bodies[i] = to_c_handle(cpp_handles.data()[i]);
	return BOIL_OK;
}

BoilStatus boil_body_set_pose(BoilWorld *world, BoilHandle body, BoilWorldPose pose, bool activate) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_pose(from_c_handle<boil::BodyTag>(body), from_c_pose(pose), activate));
}

BoilStatus boil_body_apply_force(BoilWorld *world, BoilHandle body, BoilVec3d force) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->apply_force(from_c_handle<boil::BodyTag>(body), from_c_vec3d(force)));
}

BoilStatus boil_body_apply_torque(BoilWorld *world, BoilHandle body, BoilVec3d torque) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->apply_torque(from_c_handle<boil::BodyTag>(body), from_c_vec3d(torque)));
}

BoilStatus boil_body_apply_impulse_at_offset(
	BoilWorld *world, BoilHandle body, BoilVec3d impulse, BoilVec3d local_offset) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->apply_impulse_at_offset(
		from_c_handle<boil::BodyTag>(body), from_c_vec3d(impulse), from_c_vec3d(local_offset)));
}

/* Joints */
BoilJointDesc boil_joint_desc_default(void) {
	const boil::JointDesc d{};
	return BoilJointDesc{
		static_cast<uint8_t>(d.kind), to_c_handle(d.body_a), to_c_handle(d.body_b),
		to_c_vec3f(d.local_pos_a), to_c_vec3f(d.local_pos_b),
		to_c_vec3f(d.local_axis_a), to_c_vec3f(d.local_axis_b),
		to_c_vec3f(d.local_normal_a), to_c_vec3f(d.local_normal_b), to_c_quatf(d.ref_rel_rot),
		d.min_limit, d.max_limit, d.twist_min, d.twist_max, d.ratio, d.frequency_hz, d.damping_ratio,
		static_cast<uint8_t>(d.motor_mode), d.motor_target, d.motor_kp, d.motor_kd, d.motor_max_effort,
		d.break_force, d.break_torque, d.dof_locked_mask, d.has_limits,
		to_c_pos(d.world_anchor), d.has_world_anchor,
		to_c_pos(d.fixed_point_a), to_c_pos(d.fixed_point_b), d.has_fixed_points,
		to_c_vec3f(d.path_p0), to_c_vec3f(d.path_p1), d.path_is_arc,
	};
}

BoilStatus boil_joint_create(BoilWorld *world, const BoilJointDesc *desc, BoilHandle *out_joint) {
	if (out_joint) *out_joint = invalid_c_handle();
	if (!valid_world(world) || !desc || !out_joint) return BOIL_ERR_INVALID_ARGUMENT;
	boil::JointKind kind = boil::JointKind::Fixed;
	boil::JointMotorMode motor_mode = boil::JointMotorMode::Off;
	if (!read_c_enum(&desc->kind, static_cast<uint32_t>(boil::JointKind::Path), kind) ||
	    !read_c_enum(&desc->motor_mode, static_cast<uint32_t>(boil::JointMotorMode::Position), motor_mode)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	boil::JointDesc cpp{};
	cpp.kind = kind;
	cpp.body_a = from_c_handle<boil::BodyTag>(desc->body_a);
	cpp.body_b = from_c_handle<boil::BodyTag>(desc->body_b);
	cpp.local_pos_a = from_c_vec3f(desc->local_pos_a);
	cpp.local_pos_b = from_c_vec3f(desc->local_pos_b);
	cpp.local_axis_a = from_c_vec3f(desc->local_axis_a);
	cpp.local_axis_b = from_c_vec3f(desc->local_axis_b);
	cpp.local_normal_a = from_c_vec3f(desc->local_normal_a);
	cpp.local_normal_b = from_c_vec3f(desc->local_normal_b);
	cpp.ref_rel_rot = from_c_quatf(desc->ref_rel_rot);
	cpp.min_limit = desc->min_limit;
	cpp.max_limit = desc->max_limit;
	cpp.twist_min = desc->twist_min;
	cpp.twist_max = desc->twist_max;
	cpp.ratio = desc->ratio;
	cpp.frequency_hz = desc->frequency_hz;
	cpp.damping_ratio = desc->damping_ratio;
	cpp.motor_mode = motor_mode;
	cpp.motor_target = desc->motor_target;
	cpp.motor_kp = desc->motor_kp;
	cpp.motor_kd = desc->motor_kd;
	cpp.motor_max_effort = desc->motor_max_effort;
	cpp.break_force = desc->break_force;
	cpp.break_torque = desc->break_torque;
	cpp.dof_locked_mask = desc->dof_locked_mask;
	cpp.has_limits = desc->has_limits;
	cpp.world_anchor = from_c_pos(desc->world_anchor);
	cpp.has_world_anchor = desc->has_world_anchor;
	cpp.fixed_point_a = from_c_pos(desc->fixed_point_a);
	cpp.fixed_point_b = from_c_pos(desc->fixed_point_b);
	cpp.has_fixed_points = desc->has_fixed_points;
	cpp.path_p0 = from_c_vec3f(desc->path_p0);
	cpp.path_p1 = from_c_vec3f(desc->path_p1);
	cpp.path_is_arc = desc->path_is_arc;
	return finish_handle(world->world->create_joint(cpp), out_joint);
}

bool boil_joint_destroy(BoilWorld *world, BoilHandle joint) {
	return valid_world(world) && world->world->destroy_joint(from_c_handle<boil::ConstraintTag>(joint));
}

uint32_t boil_world_joint_count(const BoilWorld *world) {
	return valid_world(world) ? world->world->joint_count() : 0u;
}

bool boil_joint_is_broken(const BoilWorld *world, BoilHandle joint) {
	return valid_world(world) && world->world->is_joint_broken(from_c_handle<boil::ConstraintTag>(joint));
}

BoilStatus boil_joint_get_reaction(
	const BoilWorld *world, BoilHandle joint, float *out_lin_impulse, float *out_ang_impulse) {
	if (out_lin_impulse) *out_lin_impulse = 0.0f;
	if (out_ang_impulse) *out_ang_impulse = 0.0f;
	if (!valid_world(world) || (!out_lin_impulse && !out_ang_impulse)) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_joint_reaction(from_c_handle<boil::ConstraintTag>(joint));
	if (!res.ok()) return to_status(res.error());
	if (out_lin_impulse) *out_lin_impulse = res.value().linear_impulse;
	if (out_ang_impulse) *out_ang_impulse = res.value().angular_impulse;
	return BOIL_OK;
}

/* Terrain SDF & Height Sampling */
BoilStatus boil_terrain_create_ex(BoilWorld *world, const BoilTerrainDesc *desc, BoilHandle *out_terrain) {
	if (out_terrain) *out_terrain = invalid_c_handle();
	if (!valid_world(world) || !desc || !out_terrain) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::TerrainDesc cpp{
		from_c_pos(desc->origin), desc->width, desc->height, from_c_vec3f(desc->cell_scale),
		desc->initial_heights, desc->material_id, desc->deformable, desc->attach_sdf_layer,
		desc->sdf_voxel_size, desc->crater_energy_threshold_j,
	};
	return finish_handle(world->world->create_terrain(cpp), out_terrain);
}

BoilStatus boil_terrain_carve_tunnel(
	BoilWorld *world, BoilHandle terrain, BoilWorldPos start, BoilWorldPos end, float radius, double *out_excavated_vol) {
	if (out_excavated_vol) *out_excavated_vol = 0.0;
	if (!valid_world(world) || !out_excavated_vol) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_value(
		world->world->carve_terrain_tunnel(
			from_c_handle<boil::TerrainTag>(terrain), from_c_pos(start), from_c_pos(end), radius),
		out_excavated_vol);
}

BoilStatus boil_terrain_sample_height(
	const BoilWorld *world, BoilHandle terrain, BoilWorldPos world_pos, double *out_height) {
	if (out_height) *out_height = 0.0;
	if (!valid_world(world) || !out_height) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_value(
		world->world->sample_terrain_height(from_c_handle<boil::TerrainTag>(terrain), from_c_pos(world_pos)),
		out_height);
}

uint64_t boil_terrain_revision(const BoilWorld *world, BoilHandle terrain) {
	return valid_world(world) ? world->world->terrain_revision(from_c_handle<boil::TerrainTag>(terrain)) : 0u;
}

/* Atmosphere & Aerodynamics */
BoilStatus boil_atmosphere_set_ex(BoilWorld *world, const BoilAtmosphereDesc *desc) {
	if (!valid_world(world) || !desc) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::AtmosphereDesc cpp{
		desc->spherical, from_c_pos(desc->planet_center), desc->planet_radius, desc->sea_level_y,
		desc->sea_level_density, desc->scale_height, desc->vacuum_cutoff_altitude,
		from_c_vec3f(desc->ambient_wind), desc->enable_3d_wake_grid, from_c_pos(desc->wake_origin),
		desc->wake_cell_size, desc->wake_dim,
	};
	return to_status(world->world->set_atmosphere(cpp));
}

BoilStatus boil_atmosphere_set_wind(BoilWorld *world, BoilVec3f ambient_wind) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_ambient_wind(from_c_vec3f(ambient_wind)));
}

BoilStatus boil_aero_add_surface(
	BoilWorld *world, BoilHandle body, BoilVec3f local_cp, BoilVec3f local_normal, BoilVec3f local_chord,
	float area, float cl_slope, float stall_angle_rad, float cd0, float aspect_ratio) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	boil::AeroSurfaceDesc surf{};
	surf.body = from_c_handle<boil::BodyTag>(body);
	surf.local_cp = from_c_vec3f(local_cp);
	surf.local_normal = from_c_vec3f(local_normal);
	surf.local_chord = from_c_vec3f(local_chord);
	surf.area = area;
	surf.cl_slope = cl_slope;
	surf.stall_angle_rad = stall_angle_rad;
	surf.cd0 = cd0;
	surf.aspect_ratio = aspect_ratio;
	return to_status(world->world->add_aero_surface(surf));
}

/* Characters */
BoilCharacterDesc boil_character_desc_default(void) {
	const boil::CharacterDesc d{};
	return BoilCharacterDesc{
		to_c_pos(d.position), d.half_height, d.radius, d.mass, d.max_slope_rad,
		d.max_step_height, d.push_strength, d.collision_mask, to_c_vec3f(d.up), d.apply_gravity,
	};
}

BoilStatus boil_character_create(BoilWorld *world, const BoilCharacterDesc *desc, BoilHandle *out_ch) {
	if (out_ch) *out_ch = invalid_c_handle();
	if (!valid_world(world) || !desc || !out_ch) return BOIL_ERR_INVALID_ARGUMENT;
	boil::CharacterDesc cpp{};
	cpp.position = from_c_pos(desc->position);
	cpp.half_height = desc->half_height;
	cpp.radius = desc->radius;
	cpp.mass = desc->mass;
	cpp.max_slope_rad = desc->max_slope_rad;
	cpp.max_step_height = desc->max_step_height;
	cpp.push_strength = desc->push_strength;
	cpp.collision_mask = desc->collision_mask;
	cpp.up = from_c_vec3f(desc->up);
	cpp.apply_gravity = desc->apply_gravity;
	return finish_handle(world->world->create_character(cpp), out_ch);
}

BoilStatus boil_character_set_velocity(BoilWorld *world, BoilHandle ch, BoilVec3d vel, bool preserve_vertical) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	const auto h = from_c_handle<boil::CharacterTag>(ch);
	return to_status(preserve_vertical
		? world->world->set_character_horizontal_velocity(h, from_c_vec3d(vel))
		: world->world->set_character_desired_velocity(h, from_c_vec3d(vel)));
}

BoilStatus boil_character_jump(BoilWorld *world, BoilHandle ch, double jump_speed) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->jump_character(from_c_handle<boil::CharacterTag>(ch), jump_speed));
}

BoilStatus boil_character_get_state(const BoilWorld *world, BoilHandle ch, BoilCharacterState *out_state) {
	if (out_state) {
		*out_state = BoilCharacterState{};
		out_state->support_body = invalid_c_handle();
	}
	if (!valid_world(world) || !out_state) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_character_state(from_c_handle<boil::CharacterTag>(ch));
	if (!res.ok()) return to_status(res.error());
	const boil::CharacterStateReport &s = res.value();
	*out_state = BoilCharacterState{
		to_c_pos(s.position), to_c_vec3d(s.velocity), to_c_vec3f(s.ground_normal),
		static_cast<uint8_t>(s.ground_state), to_c_handle(s.support_body), s.walked_stairs,
	};
	return BOIL_OK;
}

bool boil_character_destroy(BoilWorld *world, BoilHandle ch) {
	return valid_world(world) && world->world->destroy_character(from_c_handle<boil::CharacterTag>(ch));
}

/* Vehicles */
BoilWheelDesc boil_wheel_desc_default(void) {
	const boil::WheelDesc d{};
	return BoilWheelDesc{
		to_c_vec3f(d.local_attach), to_c_vec3f(d.suspension_dir),
		d.min_len, d.max_len, d.spring_k, d.damper_c, d.bump_stop_k,
		d.wheel_radius, d.wheel_inertia, d.max_steer_rad, d.max_brake_torque,
		d.grip_long, d.grip_lat, d.is_driven, d.is_steerable,
	};
}

BoilStatus boil_vehicle_create(
	BoilWorld *world, uint8_t kind, BoilHandle chassis, const BoilWheelDesc *wheels,
	uint32_t wheel_count, float max_drive_torque, BoilHandle *out_vehicle) {
	if (out_vehicle) *out_vehicle = invalid_c_handle();
	if (!valid_world(world) || !wheels || wheel_count == 0u || wheel_count > kMaxWheels || !out_vehicle) return BOIL_ERR_INVALID_ARGUMENT;
	boil::VehicleKind vk = boil::VehicleKind::Wheeled;
	if (!read_c_enum(&kind, static_cast<uint32_t>(boil::VehicleKind::Motorcycle), vk)) return BOIL_ERR_INVALID_ARGUMENT;
	TempBuffer<boil::WheelDesc, 16u> buf;
	if (!buf.init(wheel_count)) return BOIL_ERR_OUT_OF_MEMORY;
	for (uint32_t i = 0u; i < wheel_count; ++i) buf.data()[i] = from_c_wheel_desc(wheels[i]);
	boil::VehicleDesc desc{};
	desc.kind = vk;
	desc.chassis = from_c_handle<boil::BodyTag>(chassis);
	desc.max_drive_torque = max_drive_torque;
	return finish_handle(world->world->create_vehicle(desc, buf.span()), out_vehicle);
}

BoilStatus boil_vehicle_set_input(BoilWorld *world, BoilHandle vehicle, BoilVehicleInput input) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::VehicleInputDesc desc{input.throttle, input.brake, input.steer, input.handbrake};
	return to_status(world->world->set_vehicle_input(from_c_handle<boil::VehicleTag>(vehicle), desc));
}

BoilStatus boil_vehicle_get_wheels(
	const BoilWorld *world, BoilHandle vehicle, BoilWheelState *out_states, uint32_t max_wheels, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count || (!out_states && max_wheels > 0u)) return BOIL_ERR_INVALID_ARGUMENT;
	const uint32_t alloc_cap = std::min(max_wheels, kMaxWheels);
	TempBuffer<boil::WheelStateReport, 16u> buf;
	if (!buf.init(alloc_cap)) return BOIL_ERR_OUT_OF_MEMORY;
	const auto res = world->world->get_vehicle_wheels(from_c_handle<boil::VehicleTag>(vehicle), buf.span());
	if (!res.ok()) return to_status(res.error());
	const uint32_t written = std::min(res.value(), alloc_cap);
	for (uint32_t i = 0u; i < written; ++i) {
		const boil::WheelStateReport &s = buf.data()[i];
		out_states[i] = BoilWheelState{
			s.grounded, s.suspension_len, s.steer_angle_rad, s.spin_angle_rad,
			s.suspension_force, s.force_long, s.force_lat,
		};
	}
	*out_count = res.value();
	return BOIL_OK;
}

bool boil_vehicle_destroy(BoilWorld *world, BoilHandle vehicle) {
	return valid_world(world) && world->world->destroy_vehicle(from_c_handle<boil::VehicleTag>(vehicle));
}

/* Ragdolls */
BoilStatus boil_ragdoll_create_humanoid_16(
	BoilWorld *world, BoilWorldPose root_pose, uint16_t layer, uint64_t mask, bool self_collide, BoilHandle *out_ragdoll) {
	if (out_ragdoll) *out_ragdoll = invalid_c_handle();
	if (!valid_world(world) || !out_ragdoll) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::RagdollDesc desc{from_c_pose(root_pose), layer, mask, self_collide};
	return finish_handle(world->world->create_ragdoll_humanoid_16(desc), out_ragdoll);
}

BoilStatus boil_ragdoll_get_bones(
	const BoilWorld *world, BoilHandle ragdoll, BoilHandle *out_bodies, uint32_t max_bones, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count || (!out_bodies && max_bones > 0u)) return BOIL_ERR_INVALID_ARGUMENT;
	const uint32_t alloc_cap = std::min(max_bones, kMaxRagdollBones);
	TempBuffer<boil::BodyHandle, 32u> buf;
	if (!buf.init(alloc_cap)) return BOIL_ERR_OUT_OF_MEMORY;
	const auto res = world->world->get_ragdoll_bones(from_c_handle<boil::RagdollTag>(ragdoll), buf.span());
	if (!res.ok()) return to_status(res.error());
	const uint32_t written = std::min(res.value(), alloc_cap);
	for (uint32_t i = 0u; i < written; ++i) out_bodies[i] = to_c_handle(buf.data()[i]);
	*out_count = res.value();
	return BOIL_OK;
}

bool boil_ragdoll_destroy(BoilWorld *world, BoilHandle ragdoll) {
	return valid_world(world) && world->world->destroy_ragdoll(from_c_handle<boil::RagdollTag>(ragdoll));
}

/* Soft Bodies & Strand Hair */
BoilStatus boil_soft_create_cloth(
	BoilWorld *world, BoilWorldPos origin, uint32_t nx, uint32_t nz, float spacing, float total_mass,
	bool pin_top_corners, bool horizontal_xz, BoilHandle *out_sb) {
	if (out_sb) *out_sb = invalid_c_handle();
	if (!valid_world(world) || !out_sb) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_handle(
		world->world->create_cloth_grid(from_c_pos(origin), nx, nz, spacing, total_mass, pin_top_corners, horizontal_xz),
		out_sb);
}

BoilStatus boil_soft_set_floor(BoilWorld *world, BoilHandle sb, bool enabled, float floor_y) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_soft_body_floor(from_c_handle<boil::SoftBodyTag>(sb), enabled, floor_y));
}

BoilStatus boil_soft_pin_vertex(
	BoilWorld *world, BoilHandle sb, uint32_t vertex, BoilHandle body, BoilVec3f local_anchor, float compliance) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->pin_soft_body_vertex(
		from_c_handle<boil::SoftBodyTag>(sb), vertex, from_c_handle<boil::BodyTag>(body),
		from_c_vec3f(local_anchor), compliance));
}

BoilStatus boil_soft_tether_vertex(
	BoilWorld *world, BoilHandle sb, uint32_t vertex, BoilHandle body, BoilVec3f local_anchor,
	float rest_length, float compliance, bool tension_only) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->tether_soft_body_vertex(
		from_c_handle<boil::SoftBodyTag>(sb), vertex, from_c_handle<boil::BodyTag>(body),
		from_c_vec3f(local_anchor), rest_length, compliance, tension_only));
}

BoilStatus boil_soft_set_params(
	BoilWorld *world, BoilHandle sb, float bend_compliance, float stretch_compliance,
	float drag_coeff, float linear_damping, uint32_t substeps, uint32_t iterations) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_soft_body_params(
		from_c_handle<boil::SoftBodyTag>(sb), bend_compliance, stretch_compliance,
		drag_coeff, linear_damping, substeps, iterations));
}

BoilStatus boil_soft_set_velocity(BoilWorld *world, BoilHandle sb, BoilVec3f velocity) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_soft_body_velocity(
		from_c_handle<boil::SoftBodyTag>(sb), from_c_vec3f(velocity)));
}

BoilStatus boil_soft_get_origin(const BoilWorld *world, BoilHandle sb, BoilWorldPos *out_origin) {
	if (out_origin) *out_origin = BoilWorldPos{};
	if (!valid_world(world) || !out_origin) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_soft_body_origin(from_c_handle<boil::SoftBodyTag>(sb));
	if (!res.ok()) return to_status(res.error());
	*out_origin = to_c_pos(res.value());
	return BOIL_OK;
}

BoilStatus boil_soft_get_vertices(
	const BoilWorld *world, BoilHandle sb, BoilVec3f *out_local_pos, uint32_t max_verts, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count || (!out_local_pos && max_verts > 0u)) return BOIL_ERR_INVALID_ARGUMENT;
	const auto sb_h = from_c_handle<boil::SoftBodyTag>(sb);
	const auto vcnt = world->world->soft_body_vertex_count(sb_h);
	if (!vcnt.ok()) return to_status(vcnt.error());
	const uint32_t alloc_cap = std::min(max_verts, std::min(vcnt.value(), kMaxVertQuery));
	TempBuffer<boil::Vec3f, 256u> buf;
	if (!buf.init(alloc_cap)) return BOIL_ERR_OUT_OF_MEMORY;
	const auto res = world->world->get_soft_body_vertices(sb_h, buf.span());
	if (!res.ok()) return to_status(res.error());
	const uint32_t written = std::min(res.value(), alloc_cap);
	for (uint32_t i = 0u; i < written; ++i) out_local_pos[i] = to_c_vec3f(buf.data()[i]);
	*out_count = res.value();
	return BOIL_OK;
}

BoilStatus boil_soft_apply_impulse(BoilWorld *world, BoilHandle sb, uint32_t vertex, BoilVec3f impulse) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->apply_soft_body_impulse(
		from_c_handle<boil::SoftBodyTag>(sb), vertex, from_c_vec3f(impulse)));
}

bool boil_soft_destroy(BoilWorld *world, BoilHandle sb) {
	return valid_world(world) && world->world->destroy_soft_body(from_c_handle<boil::SoftBodyTag>(sb));
}

BoilStatus boil_hair_create_grid(
	BoilWorld *world, BoilWorldPos origin, uint32_t strand_count, uint32_t verts_per_strand,
	float seg_len, float mass_per_vert, BoilHandle *out_hair) {
	if (out_hair) *out_hair = invalid_c_handle();
	if (!valid_world(world) || !out_hair) return BOIL_ERR_INVALID_ARGUMENT;
	boil::HairDesc desc{};
	desc.origin = from_c_pos(origin);
	desc.strand_count = strand_count;
	desc.verts_per_strand = verts_per_strand;
	desc.segment_length = seg_len;
	desc.mass_per_vertex = mass_per_vert;
	return finish_handle(world->world->create_hair(desc), out_hair);
}

BoilStatus boil_hair_set_head_collider(BoilWorld *world, BoilHandle hair, BoilVec3f local_center, float radius) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_hair_head_collider(
		from_c_handle<boil::HairTag>(hair), from_c_vec3f(local_center), radius));
}

BoilStatus boil_hair_get_vertices(
	const BoilWorld *world, BoilHandle hair, BoilVec3f *out_local_pos, uint32_t max_verts, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count || (!out_local_pos && max_verts > 0u)) return BOIL_ERR_INVALID_ARGUMENT;
	const uint32_t alloc_cap = std::min(max_verts, kMaxVertQuery);
	TempBuffer<boil::Vec3f, 256u> buf;
	if (!buf.init(alloc_cap)) return BOIL_ERR_OUT_OF_MEMORY;
	const auto res = world->world->get_hair_vertices(from_c_handle<boil::HairTag>(hair), buf.span());
	if (!res.ok()) return to_status(res.error());
	const uint32_t written = std::min(res.value(), alloc_cap);
	for (uint32_t i = 0u; i < written; ++i) out_local_pos[i] = to_c_vec3f(buf.data()[i]);
	*out_count = res.value();
	return BOIL_OK;
}

bool boil_hair_destroy(BoilWorld *world, BoilHandle hair) {
	return valid_world(world) && world->world->destroy_hair(from_c_handle<boil::HairTag>(hair));
}

} // extern "C"

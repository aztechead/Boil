// Boil Physics Engine — Layer 7 Stable C11 ABI v2 Wave 2A Parity & Metal 4 Interop
// SPDX-License-Identifier: MIT

#include "boil_c_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

using namespace boil::c_api;

namespace {

constexpr uint32_t kMaxBatchDestroy = 1u << 22u;
constexpr uint32_t kMaxIgnoredBodies = 1u << 16u;
constexpr uint32_t kMaxQueryHits = 1u << 20u;

constexpr bool valid_world(const BoilWorld *world) noexcept {
	return world && world->world;
}

constexpr boil::QueryFilterDesc from_c_query_filter(const BoilQueryFilter *filter) noexcept {
	boil::QueryFilterDesc out{};
	if (filter == nullptr) return out;
	out.layer_mask = filter->layer_mask;
	out.ignore_body = from_c_handle<boil::BodyTag>(filter->ignore_body);
	out.include_static = filter->include_static;
	out.include_kinematic = filter->include_kinematic;
	out.include_dynamic = filter->include_dynamic;
	out.include_sensors = filter->include_sensors;
	return out;
}

constexpr boil::AeroSurfaceDesc from_c_hydro_surface(const BoilAeroSurfaceExDesc &s) noexcept {
	boil::AeroSurfaceDesc out{};
	out.body = from_c_handle<boil::BodyTag>(s.body);
	out.local_cp = from_c_vec3f(s.local_cp);
	out.local_normal = from_c_vec3f(s.local_normal);
	out.local_chord = from_c_vec3f(s.local_chord);
	out.area = s.area;
	out.cl_slope = s.cl_slope;
	out.stall_angle_rad = s.stall_angle_rad;
	out.cd0 = s.cd0;
	out.aspect_ratio = s.aspect_ratio;
	out.oswald_efficiency = s.oswald_efficiency;
	out.control_deflection_rad = s.control_deflection_rad;
	out.control_effectiveness = s.control_effectiveness;
	out.cm0 = s.cm0;
	out.chord_len = s.chord_len;
	out.cd_flat_plate = s.cd_flat_plate;
	out.alpha0_rad = s.alpha0_rad;
	out.cmq = s.cmq;
	out.cl_slope_is_section_2d = s.cl_slope_is_section_2d;
	out.downwash_source_surface = s.downwash_source_surface;
	out.downwash_factor = s.downwash_factor;
	return out;
}

constexpr void write_ray_hit_v4(const boil::RayHitReport &r, BoilRayHit *out) noexcept {
	out->hit = r.hit;
	out->distance = r.distance;
	out->body = to_c_handle(r.body);
	out->sub_shape_id = r.sub_shape.bits;
	out->material_id = r.material;
	out->point = to_c_pos(r.point);
	out->normal = to_c_vec3f(r.normal);
}

constexpr void write_overlap_hit_v4(const boil::OverlapHitReport &r, BoilOverlapHit *out) noexcept {
	out->body = to_c_handle(r.body);
	out->sub_shape = r.sub_shape.bits;
	out->material_id = r.material;
	out->point = to_c_pos(r.point);
	out->normal = to_c_vec3f(r.normal);
	out->penetration = r.penetration;
}

constexpr bool valid_ray_args(BoilWorldPos origin, BoilVec3d direction, double max_distance) noexcept {
	const double l2 = direction.x * direction.x + direction.y * direction.y + direction.z * direction.z;
	return std::isfinite(origin.local_x) && std::isfinite(origin.local_y) && std::isfinite(origin.local_z) &&
	       std::isfinite(direction.x) && std::isfinite(direction.y) && std::isfinite(direction.z) &&
	       std::isfinite(l2) && l2 > 1.0e-24 && std::isfinite(max_distance) && max_distance >= 0.0;
}

} // namespace

extern "C" {

/* Defaults & Simulation Counters */
BOIL_C_API BoilQueryFilter boil_query_filter_default(void) {
	return BoilQueryFilter{
		boil::kAllLayersMask,
		invalid_c_handle(),
		true,
		true,
		true,
		true,
	};
}

BOIL_C_API uint64_t boil_world_step_count(const BoilWorld *world) {
	return valid_world(world) ? world->world->step_count() : 0u;
}

/* Shape Decorators */
BOIL_C_API BoilStatus boil_shape_create_scaled(
	BoilWorld *world, BoilHandle child, BoilVec3f scale, BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!valid_world(world) || !out_shape) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_handle(
		world->world->create_scaled_shape(from_c_handle<boil::ShapeTag>(child), from_c_vec3f(scale)),
		out_shape);
}

BOIL_C_API BoilStatus boil_shape_create_transformed(
	BoilWorld *world, BoilHandle child, BoilVec3f local_pos, BoilQuatf local_rot, BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!valid_world(world) || !out_shape) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_handle(
		world->world->create_transformed_shape(
			from_c_handle<boil::ShapeTag>(child), from_c_vec3f(local_pos), from_c_quatf(local_rot)),
		out_shape);
}

/* Rigid Body Parity Controls */
BOIL_C_API bool boil_body_is_alive(const BoilWorld *world, BoilHandle body) {
	return valid_world(world) && world->world->is_body_alive(from_c_handle<boil::BodyTag>(body));
}

BOIL_C_API BoilStatus boil_body_capture_mass(
	BoilWorld *world, BoilHandle body, double mass_kg, BoilVec3d local_offset, BoilVec3d packet_vel_world) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->capture_body_mass(
		from_c_handle<boil::BodyTag>(body), mass_kg, from_c_vec3d(local_offset), from_c_vec3d(packet_vel_world)));
}

BOIL_C_API BoilStatus boil_body_destroy_batch(
	BoilWorld *world, const BoilHandle *bodies, uint32_t count, bool quiet_no_wake, uint32_t *out_destroyed) {
	if (out_destroyed) *out_destroyed = 0u;
	if (!valid_world(world) || !out_destroyed || (!bodies && count > 0u) || count > kMaxBatchDestroy) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	if (count == 0u) return BOIL_OK;
	TempBuffer<boil::BodyHandle, 64u> buf;
	if (!buf.init(count)) return BOIL_ERR_OUT_OF_MEMORY;
	for (uint32_t i = 0u; i < count; ++i) buf.data()[i] = from_c_handle<boil::BodyTag>(bodies[i]);
	*out_destroyed = world->world->destroy_bodies_batch(buf.span(), quiet_no_wake);
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_body_set_is_sensor(BoilWorld *world, BoilHandle body, bool is_sensor) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_is_sensor(from_c_handle<boil::BodyTag>(body), is_sensor));
}

BOIL_C_API BoilStatus boil_body_set_collision_group(
	BoilWorld *world, BoilHandle body, uint32_t group, uint32_t subgroup) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_collision_group(
		from_c_handle<boil::BodyTag>(body), group, subgroup));
}

/* Reference Frames & Gravity Field Controls */
BOIL_C_API BoilStatus boil_frame_reparent(BoilWorld *world, BoilHandle child, BoilHandle new_parent) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->reparent_frame(
		from_c_handle<boil::FrameTag>(child), from_c_handle<boil::FrameTag>(new_parent)));
}

BOIL_C_API BoilStatus boil_frame_get_world_state(
	const BoilWorld *world, BoilHandle frame, BoilFrameWorldState *out_state) {
	if (out_state) *out_state = BoilFrameWorldState{};
	if (!valid_world(world) || !out_state) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_frame_world_state(from_c_handle<boil::FrameTag>(frame));
	if (!res.ok()) return to_status(res.error());
	const boil::FrameWorldStateReport &s = res.value();
	*out_state = BoilFrameWorldState{
		to_c_pos(s.origin),
		to_c_vec3d(s.velocity),
		to_c_vec3d(s.acceleration),
		to_c_quatd(s.orientation),
		to_c_vec3d(s.angular_velocity_local),
		to_c_vec3d(s.angular_acceleration_local),
	};
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_frame_set_kinematics(
	BoilWorld *world, BoilHandle frame,
	BoilVec3d linear_velocity, BoilVec3d linear_acceleration,
	BoilVec3d angular_velocity, BoilVec3d angular_acceleration) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_frame_kinematics(
		from_c_handle<boil::FrameTag>(frame),
		from_c_vec3d(linear_velocity), from_c_vec3d(linear_acceleration),
		from_c_vec3d(angular_velocity), from_c_vec3d(angular_acceleration)));
}

BOIL_C_API BoilStatus boil_gravity_set_source_active(BoilWorld *world, uint32_t source_id, bool active) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_gravity_source_active(source_id, active));
}

BOIL_C_API BoilStatus boil_gravity_set_source_center(
	BoilWorld *world, uint32_t source_id, BoilWorldPos center) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_gravity_source_center(source_id, from_c_pos(center)));
}

/* Joint Fatigue, Yield, Collision & Per-Axis SixDof Limits */
BOIL_C_API BoilStatus boil_joint_set_fatigue_yield(
	BoilWorld *world, BoilHandle joint,
	float fatigue_threshold_n, float fatigue_decay_rate, float yield_force_n) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_joint_fatigue_yield(
		from_c_handle<boil::ConstraintTag>(joint),
		fatigue_threshold_n, fatigue_decay_rate, yield_force_n));
}

BOIL_C_API BoilStatus boil_joint_set_collide_connected(
	BoilWorld *world, BoilHandle joint, bool collide_connected) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_joint_collide_connected(
		from_c_handle<boil::ConstraintTag>(joint), collide_connected));
}

BOIL_C_API BoilStatus boil_joint_set_six_dof_limits(
	BoilWorld *world, BoilHandle joint,
	uint8_t dof_limited_mask, const float dof_min[6], const float dof_max[6]) {
	if (!valid_world(world) || !dof_min || !dof_max) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_joint_six_dof_limits(
		from_c_handle<boil::ConstraintTag>(joint), dof_limited_mask, dof_min, dof_max));
}

/* Terrain Deterministic Edit Log */
BOIL_C_API BoilStatus boil_terrain_export_edit_log(
	const BoilWorld *world, BoilHandle terrain, uint8_t *out_bytes, uint32_t max_bytes, uint32_t *out_size) {
	if (out_size) *out_size = 0u;
	if (!valid_world(world) || !out_size || (!out_bytes && max_bytes > 0u)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const std::span<uint8_t> buf = (out_bytes && max_bytes > 0u)
		? std::span<uint8_t>(out_bytes, max_bytes)
		: std::span<uint8_t>{};
	return finish_value(
		world->world->export_terrain_edit_log(from_c_handle<boil::TerrainTag>(terrain), buf),
		out_size);
}

BOIL_C_API BoilStatus boil_terrain_replay_edit_log(
	BoilWorld *world, BoilHandle terrain, const uint8_t *in_bytes, uint32_t byte_count) {
	if (!valid_world(world) || !in_bytes || byte_count == 0u) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->replay_terrain_edit_log(
		from_c_handle<boil::TerrainTag>(terrain), std::span<const uint8_t>(in_bytes, byte_count)));
}

/* Hydrodynamic Surfaces & Per-Body Buoyancy */
BOIL_C_API BoilStatus boil_water_add_hydro_surface(
	BoilWorld *world, BoilHandle water, const BoilAeroSurfaceExDesc *surface, uint32_t *out_surface_index) {
	if (out_surface_index) *out_surface_index = boil::kInvalidIndex;
	if (!valid_world(world) || !surface || !out_surface_index) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_value(
		world->world->add_hydro_surface(from_c_handle<boil::FluidTag>(water), from_c_hydro_surface(*surface)),
		out_surface_index);
}

BOIL_C_API BoilStatus boil_water_set_hydro_surface_deflection(
	BoilWorld *world, BoilHandle water, uint32_t surface_index, float deflection_rad) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_hydro_surface_deflection(
		from_c_handle<boil::FluidTag>(water), surface_index, deflection_rad));
}

BOIL_C_API BoilStatus boil_water_set_body_buoyancy_params(
	BoilWorld *world, BoilHandle water, BoilHandle body,
	float displaced_volume_m3, float ballast_mass_kg,
	BoilVec3f cob_offset_local, BoilVec3f added_mass_diag) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_buoyancy_params(
		from_c_handle<boil::FluidTag>(water), from_c_handle<boil::BodyTag>(body),
		displaced_volume_m3, ballast_mass_kg,
		from_c_vec3f(cob_offset_local), from_c_vec3f(added_mass_diag)));
}

/* Soft Body & Character Parity Controls */
BOIL_C_API BoilStatus boil_soft_vertex_count(const BoilWorld *world, BoilHandle sb, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_value(
		world->world->soft_body_vertex_count(from_c_handle<boil::SoftBodyTag>(sb)),
		out_count);
}

BOIL_C_API BoilStatus boil_soft_set_sleeping(BoilWorld *world, BoilHandle sb, bool sleeping) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_soft_body_sleeping(from_c_handle<boil::SoftBodyTag>(sb), sleeping));
}

BOIL_C_API bool boil_soft_is_sleeping(const BoilWorld *world, BoilHandle sb) {
	return valid_world(world) && world->world->is_soft_body_sleeping(from_c_handle<boil::SoftBodyTag>(sb));
}

BOIL_C_API BoilStatus boil_soft_add_ignored_body(BoilWorld *world, BoilHandle sb, BoilHandle body) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->add_soft_body_ignored_body(
		from_c_handle<boil::SoftBodyTag>(sb), from_c_handle<boil::BodyTag>(body)));
}

BOIL_C_API BoilStatus boil_character_apply_force(BoilWorld *world, BoilHandle ch, BoilVec3d force) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->apply_character_force(
		from_c_handle<boil::CharacterTag>(ch), from_c_vec3d(force)));
}

BOIL_C_API BoilStatus boil_character_set_mass(BoilWorld *world, BoilHandle ch, float mass_kg) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_character_mass(from_c_handle<boil::CharacterTag>(ch), mass_kg));
}

BOIL_C_API BoilStatus boil_character_set_ignored_bodies(
	BoilWorld *world, BoilHandle ch, const BoilHandle *bodies, uint32_t count) {
	if (!valid_world(world) || (!bodies && count > 0u) || count > kMaxIgnoredBodies) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	if (count == 0u) {
		return to_status(world->world->set_character_ignored_bodies(
			from_c_handle<boil::CharacterTag>(ch), std::span<const boil::BodyHandle>{}));
	}
	TempBuffer<boil::BodyHandle, 32u> buf;
	if (!buf.init(count)) return BOIL_ERR_OUT_OF_MEMORY;
	for (uint32_t i = 0u; i < count; ++i) buf.data()[i] = from_c_handle<boil::BodyTag>(bodies[i]);
	return to_status(world->world->set_character_ignored_bodies(
		from_c_handle<boil::CharacterTag>(ch), buf.span()));
}

/* Filtered & Multi-Hit Spatial Queries */
BOIL_C_API BoilStatus boil_query_ray_filtered(
	const BoilWorld *world, BoilWorldPos origin, BoilVec3d direction, double max_distance,
	const BoilQueryFilter *filter, BoilRayHit *out_hit) {
	if (out_hit) {
		*out_hit = BoilRayHit{};
		out_hit->body = invalid_c_handle();
		out_hit->sub_shape_id = boil::kEmptySubShapeId;
	}
	if (!valid_world(world) || !out_hit || !valid_ray_args(origin, direction, max_distance)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const boil::QueryFilterDesc qf = from_c_query_filter(filter);
	const boil::RayHitReport r = world->world->ray_cast(
		from_c_pos(origin), from_c_vec3d(direction), max_distance, qf);
	write_ray_hit_v4(r, out_hit);
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_query_ray_all(
	const BoilWorld *world, BoilWorldPos origin, BoilVec3d direction, double max_distance,
	const BoilQueryFilter *filter, BoilRayHit *out_hits, uint32_t max_hits, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count || (!out_hits && max_hits > 0u) ||
	    !valid_ray_args(origin, direction, max_distance)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const boil::QueryFilterDesc qf = from_c_query_filter(filter);
	if (max_hits == 0u) {
		*out_count = world->world->ray_cast_all(
			from_c_pos(origin), from_c_vec3d(direction), max_distance, qf,
			std::span<boil::RayHitReport>{});
		return BOIL_OK;
	}
	const uint32_t alloc_cap = std::min(max_hits, kMaxQueryHits);
	TempBuffer<boil::RayHitReport, 32u> buf;
	if (!buf.init(alloc_cap)) return BOIL_ERR_OUT_OF_MEMORY;
	const uint32_t n = std::min(
		world->world->ray_cast_all(from_c_pos(origin), from_c_vec3d(direction), max_distance, qf, buf.span()),
		alloc_cap);
	for (uint32_t i = 0u; i < n; ++i) write_ray_hit_v4(buf.data()[i], &out_hits[i]);
	*out_count = n;
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_query_overlap_sphere_detailed(
	const BoilWorld *world, BoilWorldPos center, double radius,
	const BoilQueryFilter *filter, BoilOverlapHit *out_hits, uint32_t max_hits, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count || (!out_hits && max_hits > 0u) ||
	    !std::isfinite(radius) || radius < 0.0) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const boil::QueryFilterDesc qf = from_c_query_filter(filter);
	if (max_hits == 0u) {
		*out_count = world->world->overlap_sphere_detailed(
			from_c_pos(center), radius, qf, std::span<boil::OverlapHitReport>{});
		return BOIL_OK;
	}
	const uint32_t alloc_cap = std::min(max_hits, kMaxQueryHits);
	TempBuffer<boil::OverlapHitReport, 32u> buf;
	if (!buf.init(alloc_cap)) return BOIL_ERR_OUT_OF_MEMORY;
	const uint32_t n = std::min(
		world->world->overlap_sphere_detailed(from_c_pos(center), radius, qf, buf.span()),
		alloc_cap);
	for (uint32_t i = 0u; i < n; ++i) write_overlap_hit_v4(buf.data()[i], &out_hits[i]);
	*out_count = n;
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_query_overlap_capsule(
	const BoilWorld *world, BoilWorldPos point_a, BoilWorldPos point_b, double radius,
	const BoilQueryFilter *filter, BoilOverlapHit *out_hits, uint32_t max_hits, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count || (!out_hits && max_hits > 0u) ||
	    !std::isfinite(radius) || radius < 0.0) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const boil::QueryFilterDesc qf = from_c_query_filter(filter);
	if (max_hits == 0u) {
		*out_count = world->world->overlap_capsule(
			from_c_pos(point_a), from_c_pos(point_b), radius, qf, std::span<boil::OverlapHitReport>{});
		return BOIL_OK;
	}
	const uint32_t alloc_cap = std::min(max_hits, kMaxQueryHits);
	TempBuffer<boil::OverlapHitReport, 32u> buf;
	if (!buf.init(alloc_cap)) return BOIL_ERR_OUT_OF_MEMORY;
	const uint32_t n = std::min(
		world->world->overlap_capsule(from_c_pos(point_a), from_c_pos(point_b), radius, qf, buf.span()),
		alloc_cap);
	for (uint32_t i = 0u; i < n; ++i) write_overlap_hit_v4(buf.data()[i], &out_hits[i]);
	*out_count = n;
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_query_shape_cast_capsule_filtered(
	const BoilWorld *world, BoilWorldPos origin, BoilQuatd rotation, float half_height, float radius,
	BoilVec3d displacement, const BoilQueryFilter *filter, BoilRayHit *out_hit) {
	if (out_hit) {
		*out_hit = BoilRayHit{};
		out_hit->body = invalid_c_handle();
		out_hit->sub_shape_id = boil::kEmptySubShapeId;
	}
	if (!valid_world(world) || !out_hit) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::QueryFilterDesc qf = from_c_query_filter(filter);
	const boil::RayHitReport r = world->world->shape_cast_capsule(
		from_c_pos(origin), from_c_quatd(rotation), half_height, radius, from_c_vec3d(displacement), qf);
	write_ray_hit_v4(r, out_hit);
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_query_closest_point_filtered(
	const BoilWorld *world, BoilWorldPos probe, double max_radius,
	const BoilQueryFilter *filter, BoilOverlapHit *out_hit, bool *out_found) {
	if (out_found) *out_found = false;
	if (out_hit) {
		*out_hit = BoilOverlapHit{};
		out_hit->body = invalid_c_handle();
		out_hit->sub_shape = boil::kEmptySubShapeId;
	}
	if (!valid_world(world) || !out_hit || !out_found) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::QueryFilterDesc qf = from_c_query_filter(filter);
	const boil::ClosestPointReport r = world->world->closest_point(from_c_pos(probe), max_radius, qf);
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

/* Atmosphere Gas Constants, Gusts & Extended Air/Water/Orbital Parity */
BOIL_C_API BoilStatus boil_atmosphere_set_gas_and_gusts(
	BoilWorld *world, double sea_level_pressure_pa, double gas_constant_r, double temperature_k,
	double adiabatic_index, float gust_strength, float gust_frequency_hz,
	uint32_t wake_jacobi_iterations, float default_magnus_coeff) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_atmosphere_gas_and_gusts(
		sea_level_pressure_pa, gas_constant_r, temperature_k, adiabatic_index,
		gust_strength, gust_frequency_hz, wake_jacobi_iterations, default_magnus_coeff));
}

BOIL_C_API BoilStatus boil_air_sample_ex(const BoilWorld *world, BoilWorldPos pos, BoilAirSampleEx *out_sample) {
	if (out_sample) *out_sample = BoilAirSampleEx{};
	if (!valid_world(world) || !out_sample) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::AirSampleReport r = world->world->sample_air(from_c_pos(pos));
	*out_sample = BoilAirSampleEx{
		r.altitude,
		r.density,
		r.pressure,
		r.speed_of_sound,
		r.temperature_k,
		to_c_vec3f(r.wind_velocity),
	};
	return BOIL_OK;
}

BOIL_C_API BoilWaterDescEx boil_water_desc_ex_default(void) {
	const boil::WaterDesc d{};
	return BoilWaterDescEx{
		to_c_pos(d.origin),
		d.cell_size,
		d.dim_x,
		d.dim_y,
		d.dim_z,
		d.surface_y,
		d.rest_depth,
		d.density,
		d.viscosity,
		d.enable_3d_gpu,
		d.auto_added_mass,
	};
}

BOIL_C_API BoilStatus boil_water_create_ex(BoilWorld *world, const BoilWaterDescEx *desc, BoilHandle *out_water) {
	if (out_water) *out_water = invalid_c_handle();
	if (!valid_world(world) || !desc || !out_water) return BOIL_ERR_INVALID_ARGUMENT;
	boil::WaterDesc wd{};
	wd.origin = from_c_pos(desc->origin);
	wd.cell_size = desc->cell_size;
	wd.dim_x = desc->dim_x;
	wd.dim_y = desc->dim_y;
	wd.dim_z = desc->dim_z;
	wd.surface_y = desc->surface_y;
	wd.rest_depth = desc->rest_depth;
	wd.density = desc->density;
	wd.viscosity = desc->viscosity;
	wd.enable_3d_gpu = desc->enable_3d_gpu;
	wd.auto_added_mass = desc->auto_added_mass;
	return finish_handle(world->world->create_water_volume(wd), out_water);
}

BOIL_C_API BoilStatus boil_water_sample_ex(
	const BoilWorld *world, BoilHandle water, BoilWorldPos pos, BoilWaterSampleEx *out_sample) {
	if (out_sample) *out_sample = BoilWaterSampleEx{};
	if (!valid_world(world) || !out_sample) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->sample_water(from_c_handle<boil::FluidTag>(water), from_c_pos(pos));
	if (!res.ok()) return to_status(res.error());
	const boil::WaterSampleReport &r = res.value();
	*out_sample = BoilWaterSampleEx{
		r.surface_y,
		r.depth,
		to_c_vec3f(r.velocity),
		r.pressure,
		r.pressure_pa,
		r.submerged,
	};
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_orbital_compute_elements(
	const BoilWorld *world, BoilHandle body, BoilWorldPos primary_pos, BoilVec3d primary_vel,
	double mu_gm, BoilKeplerElements *out_elements) {
	if (out_elements) *out_elements = BoilKeplerElements{};
	if (!valid_world(world) || !out_elements) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->compute_orbital_elements(
		from_c_handle<boil::BodyTag>(body), from_c_pos(primary_pos), from_c_vec3d(primary_vel), mu_gm);
	if (!res.ok()) return to_status(res.error());
	const boil::KeplerElementsReport &e = res.value();
	*out_elements = BoilKeplerElements{
		e.semi_major_axis,
		e.eccentricity,
		e.inclination_rad,
		e.periapsis_r,
		e.apoapsis_r,
		e.period_s,
		e.specific_energy,
	};
	return BOIL_OK;
}

/* Metal 4 Async Stepping & Native Zero-Copy GPU Interop */
BOIL_C_API void *boil_world_get_metal_device(const BoilWorld *world) {
	return valid_world(world) ? world->world->get_metal_device_unretained() : nullptr;
}

BOIL_C_API BoilStatus boil_world_set_async_gpu_step(BoilWorld *world, bool enabled) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	world->world->set_async_gpu_step(enabled);
	return BOIL_OK;
}

BOIL_C_API bool boil_world_get_async_gpu_step(const BoilWorld *world) {
	return valid_world(world) && world->world->async_gpu_step();
}

BOIL_C_API BoilStatus boil_world_wait_gpu_idle(BoilWorld *world) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->wait_gpu_idle());
}

BOIL_C_API BoilStatus boil_world_get_gpu_sync_event(
	const BoilWorld *world, void **out_mtl_shared_event_unretained, uint64_t *out_last_value) {
	if (out_mtl_shared_event_unretained) *out_mtl_shared_event_unretained = nullptr;
	if (out_last_value) *out_last_value = 0u;
	if (!valid_world(world) || !out_mtl_shared_event_unretained || !out_last_value) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	return to_status(world->world->get_gpu_sync_event(*out_mtl_shared_event_unretained, *out_last_value));
}

BOIL_C_API BoilStatus boil_world_set_gpu_read_fence(
	BoilWorld *world, void *mtl_shared_event_unretained, uint64_t value) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_gpu_read_fence(mtl_shared_event_unretained, value));
}

BOIL_C_API BoilStatus boil_world_get_domain_gpu_buffer(
	const BoilWorld *world, uint32_t domain_kind, BoilHandle domain_handle,
	uint32_t channel, BoilDomainGpuBufferInfo *out_info) {
	if (out_info) *out_info = BoilDomainGpuBufferInfo{};
	if (!valid_world(world) || !out_info) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_domain_gpu_buffer(
		domain_kind, domain_handle.index, domain_handle.generation, channel);
	if (!res.ok()) return to_status(res.error());
	const boil::DomainGpuBufferReport &r = res.value();
	*out_info = BoilDomainGpuBufferInfo{
		r.mtl_buffer_retained,
		r.gpu_address,
		r.byte_length,
		r.allocation_id,
		r.active_dim_x,
		r.active_dim_y,
		r.active_dim_z,
		r.alloc_dim_x,
		r.alloc_dim_y,
		r.alloc_dim_z,
		r.element_format,
		r.channel,
		r.gpu_ready,
	};
	return BOIL_OK;
}

BOIL_C_API void boil_gpu_release_native_object(void *cf_obj) {
	boil::World::release_native_gpu_object(cf_obj);
}

/* Atmospheric Flight, Open-Duct Propulsion & 3D Wake-Grid Controls */
BOIL_C_API BoilStatus boil_body_apply_force_at_offset(
	BoilWorld *world, BoilHandle body, BoilVec3d force_world, BoilVec3d local_offset) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->apply_force_at_offset(
		from_c_handle<boil::BodyTag>(body), from_c_vec3d(force_world), from_c_vec3d(local_offset)));
}

BOIL_C_API BoilStatus boil_air_set_wake_origin(BoilWorld *world, BoilWorldPos origin) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_air_wake_origin(from_c_pos(origin)));
}

BOIL_C_API BoilStatus boil_air_inject_wake_impulse(
	BoilWorld *world, BoilWorldPos world_pos, BoilVec3f delta_velocity, float radius_m) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->inject_air_wake_impulse(
		from_c_pos(world_pos), from_c_vec3f(delta_velocity), radius_m));
}

BOIL_C_API BoilStatus boil_air_inject_wake_momentum(
	BoilWorld *world, BoilWorldPos world_pos, BoilVec3f impulse_ns, float rho_kg_m3, float radius_m) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->inject_air_wake_momentum(
		from_c_pos(world_pos), from_c_vec3f(impulse_ns), rho_kg_m3, radius_m));
}

BOIL_C_API BoilStatus boil_aero_set_surface(
	BoilWorld *world, uint32_t surface_index, const BoilAeroSurfaceExDesc *surface) {
	if (!valid_world(world) || !surface) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_aero_surface(surface_index, from_c_hydro_surface(*surface)));
}

BOIL_C_API BoilStatus boil_aero_deactivate_surface(BoilWorld *world, uint32_t surface_index) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->deactivate_aero_surface(surface_index));
}

/* Extended Mass Properties & Per-Group Collision Subgroup Filtering */
BOIL_C_API BoilStatus boil_body_set_mass_props_ex(
	BoilWorld *world, BoilHandle body, float new_mass, BoilVec3d com_shift_local,
	float ixx, float iyy, float izz, float ixy, float ixz, float iyz, uint8_t mode) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_mass_properties_ex(
		from_c_handle<boil::BodyTag>(body), new_mass, from_c_vec3d(com_shift_local),
		ixx, iyy, izz, ixy, ixz, iyz, mode));
}

BOIL_C_API BoilStatus boil_collision_group_configure(BoilWorld *world, uint32_t group, bool enable_subgroups) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->configure_collision_group(group, enable_subgroups));
}

BOIL_C_API BoilStatus boil_collision_group_set_pair(
	BoilWorld *world, uint32_t group, uint32_t subgroup_a, uint32_t subgroup_b, bool collide) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_collision_group_pair(group, subgroup_a, subgroup_b, collide));
}

BOIL_C_API BoilStatus boil_collision_group_ignore_subgroup(
	BoilWorld *world, uint32_t group, uint32_t subgroup, bool ignored) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->ignore_collision_subgroup(group, subgroup, ignored));
}

BOIL_C_API BoilStatus boil_collision_group_release(BoilWorld *world, uint32_t group) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->release_collision_group(group));
}

} // extern "C"

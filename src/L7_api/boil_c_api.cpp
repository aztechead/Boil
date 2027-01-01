// Boil Physics Engine — Layer 7 Stable C11 ABI Implementation
// SPDX-License-Identifier: MIT

#include "boil_c_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>

using namespace boil::c_api;

namespace {

constexpr size_t kMaxMeshVerts = 1u << 22u;
constexpr size_t kMaxMeshIndices = 1u << 24u;

std::mutex g_live_c_worlds_mutex;
std::vector<BoilWorld *> g_live_c_worlds;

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

} // namespace

extern "C" {

uint32_t boil_c_abi_version(void) {
	return BOIL_C_ABI_VERSION;
}

BoilWorldDesc boil_world_desc_default(void) {
	const boil::WorldDesc d{};
	BoilWorldDesc out{};
	out.max_bodies = d.max_bodies;
	out.max_contacts = d.max_contacts;
	out.worker_threads = d.worker_threads;
	out.power_profile = to_c_power_profile(d.power_profile);
	out.enable_metal_gpu = d.enable_metal_gpu;
	out.gpu_render_active = d.gpu_render_active;
	out.metallib_path = d.metallib_path;
	out.uniform_gravity = to_c_vec3d(d.uniform_gravity);
	return out;
}

BoilBodyDesc boil_body_desc_default(void) {
	const boil::BodyDesc d{};
	BoilBodyDesc out{};
	out.position = to_c_pos(d.position);
	out.rotation = to_c_quatd(d.rotation);
	out.linear_velocity = to_c_vec3d(d.linear_velocity);
	out.angular_velocity = to_c_vec3d(d.angular_velocity);
	out.shape = to_c_handle(d.shape);
	out.frame = to_c_handle(d.frame);
	out.material_id = d.material;
	out.layer = d.layer;
	out.collision_mask = d.collision_mask;
	out.motion_type = to_c_motion_type(d.motion_type);
	out.motion_quality = to_c_motion_quality(d.motion_quality);
	out.dof_mask = d.dof_mask;
	out.mass = d.mass;
	out.inertia_diag = to_c_vec3f(d.inertia_diag);
	out.linear_damping = d.linear_damping;
	out.angular_damping = d.angular_damping;
	out.start_active = d.start_active;
	out.user_data = d.user_data;
	return out;
}

BoilStatus boil_world_create(const BoilWorldDesc *desc, BoilWorld **out_world) {
	if (!out_world) return BOIL_ERR_INVALID_ARGUMENT;
	*out_world = nullptr;

	boil::WorldDesc cpp_desc{};
	if (desc) {
		boil::PowerProfile profile = boil::PowerProfile::Balanced;
		if (!read_c_enum(&desc->power_profile, static_cast<uint32_t>(boil::PowerProfile::CpuOnly), profile)) return BOIL_ERR_INVALID_ARGUMENT;
		cpp_desc.max_bodies = desc->max_bodies;
		cpp_desc.max_contacts = desc->max_contacts;
		cpp_desc.worker_threads = desc->worker_threads;
		cpp_desc.power_profile = profile;
		cpp_desc.enable_metal_gpu = desc->enable_metal_gpu;
		cpp_desc.gpu_render_active = desc->gpu_render_active;
		cpp_desc.metallib_path = desc->metallib_path;
		cpp_desc.uniform_gravity = from_c_vec3d(desc->uniform_gravity);
	}

	const auto res = boil::World::create(cpp_desc);
	if (!res.ok()) return to_status(res.error());

	BoilWorld *wrapper = new (std::nothrow) BoilWorld{res.value()};
	if (!wrapper) {
		boil::World::destroy(res.value());
		return BOIL_ERR_OUT_OF_MEMORY;
	}
	{
		std::lock_guard<std::mutex> lock(g_live_c_worlds_mutex);
		g_live_c_worlds.push_back(wrapper);
	}
	*out_world = wrapper;
	return BOIL_OK;
}

void boil_world_destroy(BoilWorld *world) {
	if (!world) return;
	{
		std::lock_guard<std::mutex> lock(g_live_c_worlds_mutex);
		auto it = std::find(g_live_c_worlds.begin(), g_live_c_worlds.end(), world);
		if (it == g_live_c_worlds.end()) return;
		*it = g_live_c_worlds.back();
		g_live_c_worlds.pop_back();
	}
	if (world->world) boil::World::destroy(world->world);
	delete world;
}

BoilStatus boil_world_step(BoilWorld *world, double dt, uint32_t substeps) {
	if (!world || !world->world) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->step(dt, substeps));
}

void boil_world_set_power_profile(BoilWorld *world, BoilPowerProfile profile) {
	if (!world || !world->world) return;
	boil::PowerProfile cpp_profile = boil::PowerProfile::Balanced;
	if (!read_c_enum(&profile, static_cast<uint32_t>(boil::PowerProfile::CpuOnly), cpp_profile)) return;
	world->world->set_power_profile(cpp_profile);
}

void boil_world_set_gpu_render_active(BoilWorld *world, bool active) {
	if (!world || !world->world) return;
	world->world->set_gpu_render_active(active);
}

BoilStatus boil_world_telemetry(const BoilWorld *world, BoilTelemetry *out_telemetry) {
	if (!world || !world->world || !out_telemetry) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::TelemetrySnapshot t = world->world->telemetry();
	out_telemetry->step_time_us = t.step_time_us;
	out_telemetry->broadphase_us = t.broadphase_us;
	out_telemetry->narrowphase_us = t.narrowphase_us;
	out_telemetry->solver_us = t.solver_us;
	out_telemetry->soft_us = t.soft_us;
	out_telemetry->fluid_us = t.fluid_us;
	out_telemetry->terrain_us = t.terrain_us;
	out_telemetry->active_bodies = t.active_bodies;
	out_telemetry->active_islands = t.active_islands;
	out_telemetry->contacts = t.contacts;
	out_telemetry->gpu_dispatches = t.gpu_dispatches;
	out_telemetry->thermal_state = static_cast<uint8_t>(t.thermal_state);
	out_telemetry->low_power_mode = t.low_power_mode;
	return BOIL_OK;
}

BoilStatus boil_shape_create_sphere(BoilWorld *world, float radius, BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!world || !world->world || !out_shape) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->create_sphere_shape(radius);
	if (!res.ok()) return to_status(res.error());
	*out_shape = to_c_handle(res.value());
	return BOIL_OK;
}

BoilStatus boil_shape_create_box(BoilWorld *world, BoilVec3f half_extents, float convex_radius, BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!world || !world->world || !out_shape) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->create_box_shape(from_c_vec3f(half_extents), convex_radius);
	if (!res.ok()) return to_status(res.error());
	*out_shape = to_c_handle(res.value());
	return BOIL_OK;
}

BoilStatus boil_shape_create_capsule(BoilWorld *world, float half_height, float radius, BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!world || !world->world || !out_shape) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->create_capsule_shape(half_height, radius);
	if (!res.ok()) return to_status(res.error());
	*out_shape = to_c_handle(res.value());
	return BOIL_OK;
}

BoilStatus boil_shape_create_plane(BoilWorld *world, BoilVec3f normal, float constant, BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!world || !world->world || !out_shape) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->create_plane_shape(from_c_vec3f(normal), constant);
	if (!res.ok()) return to_status(res.error());
	*out_shape = to_c_handle(res.value());
	return BOIL_OK;
}

BoilStatus boil_shape_create_mesh(
	BoilWorld *world, const BoilVec3f *vertices, size_t vertex_count,
	const uint32_t *indices, size_t index_count, uint32_t material_id, BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!world || !world->world || !vertices || !indices || !out_shape) return BOIL_ERR_INVALID_ARGUMENT;
	if (vertex_count == 0u || index_count == 0u || vertex_count > kMaxMeshVerts || index_count > kMaxMeshIndices || (index_count % 3u) != 0u) return BOIL_ERR_INVALID_ARGUMENT;

	const auto *cpp_verts = reinterpret_cast<const boil::Vec3f *>(vertices);
	const auto res = world->world->create_triangle_mesh_shape(
		std::span<const boil::Vec3f>(cpp_verts, vertex_count),
		std::span<const uint32_t>(indices, index_count),
		material_id);
	if (!res.ok()) return to_status(res.error());
	*out_shape = to_c_handle(res.value());
	return BOIL_OK;
}

bool boil_shape_destroy(BoilWorld *world, BoilHandle shape) {
	if (!world || !world->world) return false;
	return world->world->destroy_shape(from_c_handle<boil::ShapeTag>(shape));
}

BoilStatus boil_body_create(BoilWorld *world, const BoilBodyDesc *desc, BoilHandle *out_body) {
	if (out_body) *out_body = invalid_c_handle();
	if (!world || !world->world || !desc || !out_body) return BOIL_ERR_INVALID_ARGUMENT;

	boil::BodyDesc cpp_desc{};
	if (!parse_body_desc_safe(*desc, cpp_desc)) return BOIL_ERR_INVALID_ARGUMENT;

	const auto res = world->world->create_body(cpp_desc);
	if (!res.ok()) return to_status(res.error());
	*out_body = to_c_handle(res.value());
	return BOIL_OK;
}

bool boil_body_destroy(BoilWorld *world, BoilHandle body) {
	if (!world || !world->world) return false;
	return world->world->destroy_body(from_c_handle<boil::BodyTag>(body));
}

BoilStatus boil_body_get_pose(const BoilWorld *world, BoilHandle body, BoilWorldPose *out_pose) {
	if (!world || !world->world || !out_pose) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_body_pose(from_c_handle<boil::BodyTag>(body));
	if (!res.ok()) return to_status(res.error());
	*out_pose = to_c_pose(res.value());
	return BOIL_OK;
}

BoilStatus boil_body_get_velocity(
	const BoilWorld *world, BoilHandle body, BoilVec3d *out_linear, BoilVec3d *out_angular) {
	if (!world || !world->world || (!out_linear && !out_angular)) return BOIL_ERR_INVALID_ARGUMENT;
	const auto handle = from_c_handle<boil::BodyTag>(body);
	boil::Vec3d lin{};
	boil::Vec3d ang{};
	if (out_linear) {
		const auto res = world->world->get_body_linear_velocity(handle);
		if (!res.ok()) return to_status(res.error());
		lin = res.value();
	}
	if (out_angular) {
		const auto res = world->world->get_body_angular_velocity(handle);
		if (!res.ok()) return to_status(res.error());
		ang = res.value();
	}
	if (out_linear) *out_linear = to_c_vec3d(lin);
	if (out_angular) *out_angular = to_c_vec3d(ang);
	return BOIL_OK;
}

BoilStatus boil_body_set_velocity(
	BoilWorld *world, BoilHandle body, BoilVec3d linear, BoilVec3d angular, bool activate) {
	if (!world || !world->world) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_velocity(
		from_c_handle<boil::BodyTag>(body), from_c_vec3d(linear), from_c_vec3d(angular), activate));
}

BoilStatus boil_body_apply_impulse(BoilWorld *world, BoilHandle body, BoilVec3d impulse) {
	if (!world || !world->world) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->apply_impulse(from_c_handle<boil::BodyTag>(body), from_c_vec3d(impulse)));
}

uint32_t boil_world_body_count(const BoilWorld *world) {
	if (!world || !world->world) return 0u;
	return world->world->body_count();
}

uint32_t boil_world_active_body_count(const BoilWorld *world) {
	if (!world || !world->world) return 0u;
	return world->world->active_body_count();
}

uint64_t boil_world_state_hash(const BoilWorld *world) {
	if (!world || !world->world) return 0u;
	return world->world->state_hash();
}

BoilStatus boil_terrain_create(
	BoilWorld *world, BoilWorldPos origin, uint32_t width, uint32_t height,
	BoilVec3f cell_scale, const float *initial_heights, bool deformable, BoilHandle *out_terrain) {
	if (out_terrain) *out_terrain = invalid_c_handle();
	if (!world || !world->world || !out_terrain) return BOIL_ERR_INVALID_ARGUMENT;
	boil::TerrainDesc desc{};
	desc.origin = from_c_pos(origin);
	desc.width = width;
	desc.height = height;
	desc.cell_scale = from_c_vec3f(cell_scale);
	desc.initial_heights = initial_heights;
	desc.deformable = deformable;
	const auto res = world->world->create_terrain(desc);
	if (!res.ok()) return to_status(res.error());
	*out_terrain = to_c_handle(res.value());
	return BOIL_OK;
}

BoilStatus boil_terrain_apply_crater(
	BoilWorld *world, BoilHandle terrain, BoilWorldPos world_point,
	float kinetic_energy_j, float footprint_radius, BoilCraterReport *out_report) {
	if (out_report) *out_report = BoilCraterReport{};
	if (!world || !world->world || !out_report) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->apply_terrain_crater(
		from_c_handle<boil::TerrainTag>(terrain), from_c_pos(world_point), kinetic_energy_j, footprint_radius);
	if (!res.ok()) return to_status(res.error());
	const boil::CraterReport r = res.value();
	out_report->deformed = r.deformed;
	out_report->radius = r.radius;
	out_report->depth = r.depth;
	out_report->excavated_volume = r.excavated_volume;
	out_report->rim_volume = r.rim_volume;
	out_report->dirty_tiles = r.dirty_tiles;
	out_report->new_revision = r.new_revision;
	return BOIL_OK;
}

BoilStatus boil_water_create(
	BoilWorld *world, BoilWorldPos origin, float cell_size, uint32_t dim_x, uint32_t dim_y, uint32_t dim_z,
	float surface_y, float density, bool enable_3d_gpu, BoilHandle *out_water) {
	if (out_water) *out_water = invalid_c_handle();
	if (!world || !world->world || !out_water) return BOIL_ERR_INVALID_ARGUMENT;
	boil::WaterDesc desc{};
	desc.origin = from_c_pos(origin);
	desc.cell_size = cell_size;
	desc.dim_x = dim_x;
	desc.dim_y = dim_y;
	desc.dim_z = dim_z;
	desc.surface_y = surface_y;
	desc.density = density;
	desc.enable_3d_gpu = enable_3d_gpu;
	const auto res = world->world->create_water_volume(desc);
	if (!res.ok()) return to_status(res.error());
	*out_water = to_c_handle(res.value());
	return BOIL_OK;
}

BoilStatus boil_water_sample(const BoilWorld *world, BoilHandle water, BoilWorldPos pos, BoilWaterSample *out_sample) {
	if (out_sample) *out_sample = BoilWaterSample{};
	if (!world || !world->world || !out_sample) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->sample_water(from_c_handle<boil::FluidTag>(water), from_c_pos(pos));
	if (!res.ok()) return to_status(res.error());
	const boil::WaterSampleReport r = res.value();
	out_sample->surface_y = r.surface_y;
	out_sample->depth = r.depth;
	out_sample->velocity = to_c_vec3f(r.velocity);
	out_sample->pressure = r.pressure;
	out_sample->submerged = r.submerged;
	return BOIL_OK;
}

BoilStatus boil_atmosphere_set_planetary(
	BoilWorld *world, BoilWorldPos planet_center, double planet_radius,
	double sea_level_density, double scale_height, double vacuum_cutoff_m) {
	if (!world || !world->world) return BOIL_ERR_INVALID_ARGUMENT;
	boil::AtmosphereDesc desc{};
	desc.spherical = true;
	desc.planet_center = from_c_pos(planet_center);
	desc.planet_radius = planet_radius;
	desc.sea_level_density = sea_level_density;
	desc.scale_height = scale_height;
	desc.vacuum_cutoff_altitude = vacuum_cutoff_m;
	return to_status(world->world->set_atmosphere(desc));
}

BoilStatus boil_air_sample(const BoilWorld *world, BoilWorldPos pos, BoilAirSample *out_sample) {
	if (out_sample) *out_sample = BoilAirSample{};
	if (!world || !world->world || !out_sample) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::AirSampleReport r = world->world->sample_air(from_c_pos(pos));
	out_sample->altitude = r.altitude;
	out_sample->density = r.density;
	out_sample->pressure = r.pressure;
	out_sample->speed_of_sound = r.speed_of_sound;
	out_sample->wind_velocity = to_c_vec3f(r.wind_velocity);
	return BOIL_OK;
}

BoilStatus boil_query_ray(
	const BoilWorld *world, BoilWorldPos origin, BoilVec3d direction, double max_distance, BoilRayHit *out_hit) {
	if (out_hit) {
		*out_hit = BoilRayHit{};
		out_hit->body = invalid_c_handle();
		out_hit->sub_shape_id = boil::kEmptySubShapeId;
	}
	if (!world || !world->world || !out_hit) return BOIL_ERR_INVALID_ARGUMENT;
	const double dir_l2 = direction.x * direction.x + direction.y * direction.y + direction.z * direction.z;
	if (!std::isfinite(origin.local_x) || !std::isfinite(origin.local_y) || !std::isfinite(origin.local_z) ||
	    !std::isfinite(direction.x) || !std::isfinite(direction.y) || !std::isfinite(direction.z) ||
	    !std::isfinite(dir_l2) || dir_l2 <= 1.0e-24 ||
	    !std::isfinite(max_distance) || max_distance < 0.0) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const boil::RayHitReport r = world->world->ray_cast(from_c_pos(origin), from_c_vec3d(direction), max_distance);
	out_hit->hit = r.hit;
	out_hit->distance = r.distance;
	out_hit->body = to_c_handle(r.body);
	out_hit->sub_shape_id = r.sub_shape.bits;
	out_hit->material_id = r.material;
	out_hit->point = to_c_pos(r.point);
	out_hit->normal = to_c_vec3f(r.normal);
	return BOIL_OK;
}

} // extern "C"

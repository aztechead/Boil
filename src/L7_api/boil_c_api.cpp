// Boil Physics Engine — Layer 7 Stable C11 ABI Implementation
// SPDX-License-Identifier: MIT

#include <boil/boil_c.h>
#include <boil/boil.hpp>

#include <cstddef>
#include <new>
#include <span>
#include <type_traits>

struct BoilWorld {
	boil::World *world = nullptr;
};

namespace {

static_assert(std::is_standard_layout_v<BoilVec3f>);
static_assert(std::is_standard_layout_v<boil::Vec3f>);
static_assert(sizeof(BoilVec3f) == sizeof(boil::Vec3f));
static_assert(alignof(BoilVec3f) == alignof(boil::Vec3f));
static_assert(offsetof(BoilVec3f, x) == offsetof(boil::Vec3f, x));
static_assert(offsetof(BoilVec3f, y) == offsetof(boil::Vec3f, y));
static_assert(offsetof(BoilVec3f, z) == offsetof(boil::Vec3f, z));

constexpr BoilStatus to_status(boil::ErrorCode err) noexcept {
	switch (err) {
	case boil::ErrorCode::Ok: return BOIL_OK;
	case boil::ErrorCode::InvalidArgument: return BOIL_ERR_INVALID_ARGUMENT;
	case boil::ErrorCode::InvalidHandle: return BOIL_ERR_INVALID_HANDLE;
	case boil::ErrorCode::OutOfCapacity: return BOIL_ERR_OUT_OF_CAPACITY;
	case boil::ErrorCode::OutOfMemory: return BOIL_ERR_OUT_OF_MEMORY;
	case boil::ErrorCode::DegenerateGeometry: return BOIL_ERR_DEGENERATE_GEOMETRY;
	case boil::ErrorCode::UnsupportedOperation: return BOIL_ERR_UNSUPPORTED;
	case boil::ErrorCode::MetalUnavailable: return BOIL_ERR_METAL_UNAVAILABLE;
	case boil::ErrorCode::ShaderCompileFailed: return BOIL_ERR_SHADER_COMPILE;
	case boil::ErrorCode::InvalidState: return BOIL_ERR_INVALID_STATE;
	case boil::ErrorCode::NotFound: return BOIL_ERR_NOT_FOUND;
	}
	return BOIL_ERR_INVALID_STATE;
}

constexpr BoilStatus to_status(boil::Result<void> res) noexcept {
	return res.ok() ? BOIL_OK : to_status(res.error());
}

constexpr bool parse_power_profile(BoilPowerProfile profile, boil::PowerProfile &out) noexcept {
	switch (profile) {
	case BOIL_POWER_PERFORMANCE: out = boil::PowerProfile::Performance; return true;
	case BOIL_POWER_BALANCED: out = boil::PowerProfile::Balanced; return true;
	case BOIL_POWER_BATTERY_SAVER: out = boil::PowerProfile::BatterySaver; return true;
	case BOIL_POWER_CPU_ONLY: out = boil::PowerProfile::CpuOnly; return true;
	}
	return false;
}

constexpr BoilPowerProfile to_c_power_profile(boil::PowerProfile profile) noexcept {
	switch (profile) {
	case boil::PowerProfile::Performance: return BOIL_POWER_PERFORMANCE;
	case boil::PowerProfile::Balanced: return BOIL_POWER_BALANCED;
	case boil::PowerProfile::BatterySaver: return BOIL_POWER_BATTERY_SAVER;
	case boil::PowerProfile::CpuOnly: return BOIL_POWER_CPU_ONLY;
	}
	return BOIL_POWER_BALANCED;
}

constexpr bool parse_motion_type(BoilMotionType type, boil::MotionType &out) noexcept {
	switch (type) {
	case BOIL_MOTION_STATIC: out = boil::MotionType::Static; return true;
	case BOIL_MOTION_KINEMATIC: out = boil::MotionType::Kinematic; return true;
	case BOIL_MOTION_DYNAMIC: out = boil::MotionType::Dynamic; return true;
	}
	return false;
}

constexpr BoilMotionType to_c_motion_type(boil::MotionType type) noexcept {
	switch (type) {
	case boil::MotionType::Static: return BOIL_MOTION_STATIC;
	case boil::MotionType::Kinematic: return BOIL_MOTION_KINEMATIC;
	case boil::MotionType::Dynamic: return BOIL_MOTION_DYNAMIC;
	}
	return BOIL_MOTION_DYNAMIC;
}

constexpr bool parse_motion_quality(BoilMotionQuality quality, boil::MotionQuality &out) noexcept {
	switch (quality) {
	case BOIL_QUALITY_DISCRETE: out = boil::MotionQuality::Discrete; return true;
	case BOIL_QUALITY_LINEAR_CAST: out = boil::MotionQuality::LinearCast; return true;
	}
	return false;
}

constexpr BoilMotionQuality to_c_motion_quality(boil::MotionQuality quality) noexcept {
	switch (quality) {
	case boil::MotionQuality::Discrete: return BOIL_QUALITY_DISCRETE;
	case boil::MotionQuality::LinearCast: return BOIL_QUALITY_LINEAR_CAST;
	}
	return BOIL_QUALITY_DISCRETE;
}

template <typename Tag>
constexpr BoilHandle to_c_handle(boil::Handle<Tag> h) noexcept {
	return BoilHandle{h.index, h.generation};
}

template <typename Tag>
constexpr boil::Handle<Tag> from_c_handle(BoilHandle h) noexcept {
	return boil::Handle<Tag>::make(h.index, h.generation);
}

constexpr BoilHandle invalid_c_handle() noexcept {
	return BoilHandle{boil::kInvalidIndex, 0u};
}

constexpr BoilVec3f to_c_vec3f(boil::Vec3f v) noexcept { return BoilVec3f{v.x, v.y, v.z}; }
constexpr boil::Vec3f from_c_vec3f(BoilVec3f v) noexcept { return boil::Vec3f{v.x, v.y, v.z}; }

constexpr BoilVec3d to_c_vec3d(boil::Vec3d v) noexcept { return BoilVec3d{v.x, v.y, v.z}; }
constexpr boil::Vec3d from_c_vec3d(BoilVec3d v) noexcept { return boil::Vec3d{v.x, v.y, v.z}; }

constexpr BoilQuatd to_c_quatd(boil::Quatd q) noexcept { return BoilQuatd{q.x, q.y, q.z, q.w}; }
constexpr boil::Quatd from_c_quatd(BoilQuatd q) noexcept { return boil::Quatd{q.x, q.y, q.z, q.w}; }

constexpr BoilWorldPos to_c_pos(boil::WorldPos p) noexcept {
	return BoilWorldPos{p.cell_x, p.cell_y, p.cell_z, p.local_x, p.local_y, p.local_z};
}

constexpr boil::WorldPos from_c_pos(BoilWorldPos p) noexcept {
	return boil::WorldPos{p.cell_x, p.cell_y, p.cell_z, p.local_x, p.local_y, p.local_z};
}

constexpr BoilWorldPose to_c_pose(boil::WorldPose p) noexcept {
	return BoilWorldPose{to_c_pos(p.position), to_c_quatd(p.rotation)};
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
		if (!parse_power_profile(desc->power_profile, profile)) return BOIL_ERR_INVALID_ARGUMENT;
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
	*out_world = wrapper;
	return BOIL_OK;
}

void boil_world_destroy(BoilWorld *world) {
	if (!world) return;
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
	if (!parse_power_profile(profile, cpp_profile)) return;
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
	if (vertex_count == 0u || index_count == 0u) return BOIL_ERR_INVALID_ARGUMENT;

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

	boil::MotionType motion_type = boil::MotionType::Dynamic;
	boil::MotionQuality motion_quality = boil::MotionQuality::Discrete;
	if (!parse_motion_type(desc->motion_type, motion_type)) return BOIL_ERR_INVALID_ARGUMENT;
	if (!parse_motion_quality(desc->motion_quality, motion_quality)) return BOIL_ERR_INVALID_ARGUMENT;

	boil::BodyDesc cpp_desc{};
	cpp_desc.position = from_c_pos(desc->position);
	cpp_desc.rotation = from_c_quatd(desc->rotation);
	cpp_desc.linear_velocity = from_c_vec3d(desc->linear_velocity);
	cpp_desc.angular_velocity = from_c_vec3d(desc->angular_velocity);
	cpp_desc.shape = from_c_handle<boil::ShapeTag>(desc->shape);
	cpp_desc.frame = from_c_handle<boil::FrameTag>(desc->frame);
	cpp_desc.material = desc->material_id;
	cpp_desc.layer = desc->layer;
	cpp_desc.collision_mask = desc->collision_mask;
	cpp_desc.motion_type = motion_type;
	cpp_desc.motion_quality = motion_quality;
	cpp_desc.dof_mask = desc->dof_mask;
	cpp_desc.mass = desc->mass;
	cpp_desc.inertia_diag = from_c_vec3f(desc->inertia_diag);
	cpp_desc.linear_damping = desc->linear_damping;
	cpp_desc.angular_damping = desc->angular_damping;
	cpp_desc.start_active = desc->start_active;
	cpp_desc.user_data = desc->user_data;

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

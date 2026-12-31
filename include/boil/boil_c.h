/* Boil Physics Engine — Stable C11 ABI (Swift / Blood / Rust / Zig / C Interop)
 * SPDX-License-Identifier: MIT
 */

#ifndef BOIL_C_API_H
#define BOIL_C_API_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BOIL_C_ABI_VERSION 1u

typedef struct BoilWorld BoilWorld;

typedef struct BoilHandle {
	uint32_t index;
	uint32_t generation;
} BoilHandle;

typedef struct BoilVec3f {
	float x, y, z;
} BoilVec3f;

typedef struct BoilVec3d {
	double x, y, z;
} BoilVec3d;

typedef struct BoilQuatd {
	double x, y, z, w;
} BoilQuatd;

typedef struct BoilWorldPos {
	int64_t cell_x, cell_y, cell_z;
	double local_x, local_y, local_z;
} BoilWorldPos;

typedef struct BoilWorldPose {
	BoilWorldPos position;
	BoilQuatd rotation;
} BoilWorldPose;

typedef enum BoilStatus {
	BOIL_OK = 0,
	BOIL_ERR_INVALID_ARGUMENT = 1,
	BOIL_ERR_INVALID_HANDLE = 2,
	BOIL_ERR_OUT_OF_CAPACITY = 3,
	BOIL_ERR_OUT_OF_MEMORY = 4,
	BOIL_ERR_DEGENERATE_GEOMETRY = 5,
	BOIL_ERR_UNSUPPORTED = 6,
	BOIL_ERR_METAL_UNAVAILABLE = 7,
	BOIL_ERR_SHADER_COMPILE = 8,
	BOIL_ERR_INVALID_STATE = 9,
	BOIL_ERR_NOT_FOUND = 10
} BoilStatus;

typedef enum BoilPowerProfile {
	BOIL_POWER_PERFORMANCE = 0,
	BOIL_POWER_BALANCED = 1,
	BOIL_POWER_BATTERY_SAVER = 2,
	BOIL_POWER_CPU_ONLY = 3
} BoilPowerProfile;

typedef enum BoilMotionType {
	BOIL_MOTION_STATIC = 0,
	BOIL_MOTION_KINEMATIC = 1,
	BOIL_MOTION_DYNAMIC = 2
} BoilMotionType;

typedef enum BoilMotionQuality {
	BOIL_QUALITY_DISCRETE = 0,
	BOIL_QUALITY_LINEAR_CAST = 1
} BoilMotionQuality;

typedef struct BoilWorldDesc {
	uint32_t max_bodies;
	uint32_t max_contacts;
	uint32_t worker_threads;
	BoilPowerProfile power_profile;
	bool enable_metal_gpu;
	bool gpu_render_active;
	const char *metallib_path;
	BoilVec3d uniform_gravity;
} BoilWorldDesc;

typedef struct BoilBodyDesc {
	BoilWorldPos position;
	BoilQuatd rotation;
	BoilVec3d linear_velocity;
	BoilVec3d angular_velocity;
	BoilHandle shape;
	BoilHandle frame;
	uint32_t material_id;
	uint16_t layer;
	uint64_t collision_mask;
	BoilMotionType motion_type;
	BoilMotionQuality motion_quality;
	uint8_t dof_mask;
	float mass;
	BoilVec3f inertia_diag;
	float linear_damping;
	float angular_damping;
	bool start_active;
	uint64_t user_data;
} BoilBodyDesc;

typedef struct BoilRayHit {
	bool hit;
	double distance;
	BoilHandle body;
	uint64_t sub_shape_id;
	uint32_t material_id;
	BoilWorldPos point;
	BoilVec3f normal;
} BoilRayHit;

typedef struct BoilTelemetry {
	double step_time_us;
	double broadphase_us;
	double narrowphase_us;
	double solver_us;
	double soft_us;
	double fluid_us;
	double terrain_us;
	uint32_t active_bodies;
	uint32_t active_islands;
	uint32_t contacts;
	uint32_t gpu_dispatches;
	uint8_t thermal_state;
	bool low_power_mode;
} BoilTelemetry;

typedef struct BoilCraterReport {
	bool deformed;
	float radius;
	float depth;
	double excavated_volume;
	double rim_volume;
	uint32_t dirty_tiles;
	uint64_t new_revision;
} BoilCraterReport;

typedef struct BoilAirSample {
	double altitude;
	float density;
	float pressure;
	float speed_of_sound;
	BoilVec3f wind_velocity;
} BoilAirSample;

typedef struct BoilWaterSample {
	float surface_y;
	float depth;
	BoilVec3f velocity;
	float pressure;
	bool submerged;
} BoilWaterSample;

/* Lifecycle */
uint32_t boil_c_abi_version(void);
BoilWorldDesc boil_world_desc_default(void);
BoilBodyDesc boil_body_desc_default(void);

BoilStatus boil_world_create(const BoilWorldDesc *desc, BoilWorld **out_world);
void boil_world_destroy(BoilWorld *world);
BoilStatus boil_world_step(BoilWorld *world, double dt, uint32_t substeps);
void boil_world_set_power_profile(BoilWorld *world, BoilPowerProfile profile);
void boil_world_set_gpu_render_active(BoilWorld *world, bool active);
BoilStatus boil_world_telemetry(const BoilWorld *world, BoilTelemetry *out_telemetry);

/* Shapes */
BoilStatus boil_shape_create_sphere(BoilWorld *world, float radius, BoilHandle *out_shape);
BoilStatus boil_shape_create_box(BoilWorld *world, BoilVec3f half_extents, float convex_radius, BoilHandle *out_shape);
BoilStatus boil_shape_create_capsule(BoilWorld *world, float half_height, float radius, BoilHandle *out_shape);
BoilStatus boil_shape_create_plane(BoilWorld *world, BoilVec3f normal, float constant, BoilHandle *out_shape);
BoilStatus boil_shape_create_mesh(
	BoilWorld *world, const BoilVec3f *vertices, size_t vertex_count,
	const uint32_t *indices, size_t index_count, uint32_t material_id, BoilHandle *out_shape);
bool boil_shape_destroy(BoilWorld *world, BoilHandle shape);

/* Bodies */
BoilStatus boil_body_create(BoilWorld *world, const BoilBodyDesc *desc, BoilHandle *out_body);
bool boil_body_destroy(BoilWorld *world, BoilHandle body);
BoilStatus boil_body_get_pose(const BoilWorld *world, BoilHandle body, BoilWorldPose *out_pose);
BoilStatus boil_body_get_velocity(const BoilWorld *world, BoilHandle body, BoilVec3d *out_linear, BoilVec3d *out_angular);
BoilStatus boil_body_set_velocity(BoilWorld *world, BoilHandle body, BoilVec3d linear, BoilVec3d angular, bool activate);
BoilStatus boil_body_apply_impulse(BoilWorld *world, BoilHandle body, BoilVec3d impulse);
uint32_t boil_world_body_count(const BoilWorld *world);
uint32_t boil_world_active_body_count(const BoilWorld *world);

/* Terrain & Fluids */
BoilStatus boil_terrain_create(
	BoilWorld *world, BoilWorldPos origin, uint32_t width, uint32_t height,
	BoilVec3f cell_scale, const float *initial_heights, bool deformable, BoilHandle *out_terrain);
BoilStatus boil_terrain_apply_crater(
	BoilWorld *world, BoilHandle terrain, BoilWorldPos world_point,
	float kinetic_energy_j, float footprint_radius, BoilCraterReport *out_report);
BoilStatus boil_water_create(
	BoilWorld *world, BoilWorldPos origin, float cell_size, uint32_t dim_x, uint32_t dim_y, uint32_t dim_z,
	float surface_y, float density, bool enable_3d_gpu, BoilHandle *out_water);
BoilStatus boil_water_sample(const BoilWorld *world, BoilHandle water, BoilWorldPos pos, BoilWaterSample *out_sample);
BoilStatus boil_atmosphere_set_planetary(
	BoilWorld *world, BoilWorldPos planet_center, double planet_radius,
	double sea_level_density, double scale_height, double vacuum_cutoff_m);
BoilStatus boil_air_sample(const BoilWorld *world, BoilWorldPos pos, BoilAirSample *out_sample);

/* Interstellar Spatial Queries */
BoilStatus boil_query_ray(
	const BoilWorld *world, BoilWorldPos origin, BoilVec3d direction, double max_distance, BoilRayHit *out_hit);

#ifdef __cplusplus
}
#endif

#endif /* BOIL_C_API_H */

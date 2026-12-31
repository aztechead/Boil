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

#define BOIL_C_ABI_VERSION 2u

#ifndef BOIL_C_API
#if defined(__clang__)
#define BOIL_C_API __attribute__((visibility("default")))
#else
#define BOIL_C_API
#endif
#endif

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
BOIL_C_API uint64_t boil_world_state_hash(const BoilWorld *world);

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
uint32_t boil_query_overlap_sphere(
	const BoilWorld *world, BoilWorldPos center, double radius, BoilHandle *out_bodies, uint32_t max_bodies);

/* ---- ABI v2 Additive Extensions: Gravity, Frames, Materials, Shapes, Joints, Terrain SDF, Fluids, Actors, Soft/Hair ---- */

typedef struct BoilQuatf {
	float x, y, z, w;
} BoilQuatf;

typedef struct BoilMaterialDesc {
	float friction_static;
	float friction_kinetic;
	float restitution;
	float density;
	float hardness;
	float compaction;
	float angle_of_repose_rad;
	float drag_coeff;
} BoilMaterialDesc;

typedef struct BoilJointDesc {
	uint8_t kind;
	BoilHandle body_a;
	BoilHandle body_b;
	BoilVec3f local_pos_a;
	BoilVec3f local_pos_b;
	BoilVec3f local_axis_a;
	BoilVec3f local_axis_b;
	BoilVec3f local_normal_a;
	BoilVec3f local_normal_b;
	BoilQuatf ref_rel_rot;
	float min_limit;
	float max_limit;
	float twist_min;
	float twist_max;
	float ratio;
	float frequency_hz;
	float damping_ratio;
	uint8_t motor_mode;
	float motor_target;
	float motor_kp;
	float motor_kd;
	float motor_max_effort;
	float break_force;
	float break_torque;
	uint8_t dof_locked_mask;
	bool has_limits;
	BoilWorldPos world_anchor;
	bool has_world_anchor;
	BoilWorldPos fixed_point_a;
	BoilWorldPos fixed_point_b;
	bool has_fixed_points;
	BoilVec3f path_p0;
	BoilVec3f path_p1;
	bool path_is_arc;
} BoilJointDesc;

typedef struct BoilTerrainDesc {
	BoilWorldPos origin;
	uint32_t width;
	uint32_t height;
	BoilVec3f cell_scale;
	const float *initial_heights;
	uint32_t material_id;
	bool deformable;
	bool attach_sdf_layer;
	float sdf_voxel_size;
	float crater_energy_threshold_j;
} BoilTerrainDesc;

typedef struct BoilAtmosphereDesc {
	bool spherical;
	BoilWorldPos planet_center;
	double planet_radius;
	double sea_level_y;
	double sea_level_density;
	double scale_height;
	double vacuum_cutoff_altitude;
	BoilVec3f ambient_wind;
	bool enable_3d_wake_grid;
	BoilWorldPos wake_origin;
	float wake_cell_size;
	uint32_t wake_dim;
} BoilAtmosphereDesc;

typedef struct BoilCharacterDesc {
	BoilWorldPos position;
	float half_height;
	float radius;
	float mass;
	float max_slope_rad;
	float max_step_height;
	float push_strength;
	uint64_t collision_mask;
	BoilVec3f up;
	bool apply_gravity;
} BoilCharacterDesc;

typedef struct BoilCharacterState {
	BoilWorldPos position;
	BoilVec3d velocity;
	BoilVec3f ground_normal;
	uint8_t ground_state;
	BoilHandle support_body;
	bool walked_stairs;
} BoilCharacterState;

typedef struct BoilWheelDesc {
	BoilVec3f local_attach;
	BoilVec3f suspension_dir;
	float min_len;
	float max_len;
	float spring_k;
	float damper_c;
	float bump_stop_k;
	float wheel_radius;
	float wheel_inertia;
	float max_steer_rad;
	float max_brake_torque;
	float grip_long;
	float grip_lat;
	bool is_driven;
	bool is_steerable;
} BoilWheelDesc;

typedef struct BoilWheelState {
	bool grounded;
	float suspension_len;
	float steer_angle_rad;
	float spin_angle_rad;
	float suspension_force;
	float force_long;
	float force_lat;
} BoilWheelState;

typedef struct BoilVehicleInput {
	float throttle;
	float brake;
	float steer;
	float handbrake;
} BoilVehicleInput;

/* World, Gravity, Frames & Materials */
void boil_world_set_uniform_gravity(BoilWorld *world, BoilVec3d gravity);
BoilStatus boil_gravity_add_source(
	BoilWorld *world, BoilWorldPos center, double mu_gm, double surface_radius, double softening, uint32_t *out_id);
void boil_gravity_clear_sources(BoilWorld *world);
BoilVec3d boil_gravity_sample(const BoilWorld *world, BoilWorldPos pos);
BoilStatus boil_material_register(BoilWorld *world, const BoilMaterialDesc *desc, uint32_t *out_id);
BoilStatus boil_frame_create(
	BoilWorld *world, BoilHandle parent, BoilWorldPos local_origin, BoilVec3d local_vel,
	BoilVec3d local_acc, BoilQuatd local_rot, BoilVec3d local_omega, BoilVec3d local_alpha, BoilHandle *out_frame);
BoilStatus boil_frame_destroy(BoilWorld *world, BoilHandle frame);

/* Extra Shapes & Body Controls */
BoilStatus boil_shape_create_cylinder(
	BoilWorld *world, float half_height, float radius, float convex_radius, BoilHandle *out_shape);
BoilStatus boil_shape_create_tapered_capsule(
	BoilWorld *world, float half_height, float top_radius, float bottom_radius, BoilHandle *out_shape);
BoilStatus boil_shape_create_tapered_cylinder(
	BoilWorld *world, float half_height, float top_radius, float bottom_radius, float convex_radius, BoilHandle *out_shape);
BoilStatus boil_shape_create_convex_hull(
	BoilWorld *world, const BoilVec3f *points, size_t point_count, float convex_radius, BoilHandle *out_shape);
BoilStatus boil_body_create_batch(
	BoilWorld *world, const BoilBodyDesc *descs, size_t count, BoilHandle *out_bodies);
BoilStatus boil_body_set_pose(BoilWorld *world, BoilHandle body, BoilWorldPose pose, bool activate);
BoilStatus boil_body_apply_force(BoilWorld *world, BoilHandle body, BoilVec3d force);
BoilStatus boil_body_apply_torque(BoilWorld *world, BoilHandle body, BoilVec3d torque);
BoilStatus boil_body_apply_impulse_at_offset(
	BoilWorld *world, BoilHandle body, BoilVec3d impulse, BoilVec3d local_offset);

/* Joints */
BoilJointDesc boil_joint_desc_default(void);
BoilStatus boil_joint_create(BoilWorld *world, const BoilJointDesc *desc, BoilHandle *out_joint);
bool boil_joint_destroy(BoilWorld *world, BoilHandle joint);
uint32_t boil_world_joint_count(const BoilWorld *world);
bool boil_joint_is_broken(const BoilWorld *world, BoilHandle joint);
BoilStatus boil_joint_get_reaction(
	const BoilWorld *world, BoilHandle joint, float *out_lin_impulse, float *out_ang_impulse);

/* Terrain SDF & Height Sampling */
BoilStatus boil_terrain_create_ex(BoilWorld *world, const BoilTerrainDesc *desc, BoilHandle *out_terrain);
BoilStatus boil_terrain_carve_tunnel(
	BoilWorld *world, BoilHandle terrain, BoilWorldPos start, BoilWorldPos end, float radius, double *out_excavated_vol);
BoilStatus boil_terrain_sample_height(
	const BoilWorld *world, BoilHandle terrain, BoilWorldPos world_pos, double *out_height);
uint64_t boil_terrain_revision(const BoilWorld *world, BoilHandle terrain);

/* Atmosphere & Aerodynamics */
BoilStatus boil_atmosphere_set_ex(BoilWorld *world, const BoilAtmosphereDesc *desc);
BoilStatus boil_atmosphere_set_wind(BoilWorld *world, BoilVec3f ambient_wind);
BoilStatus boil_aero_add_surface(
	BoilWorld *world, BoilHandle body, BoilVec3f local_cp, BoilVec3f local_normal, BoilVec3f local_chord,
	float area, float cl_slope, float stall_angle_rad, float cd0, float aspect_ratio);

/* Characters */
BoilCharacterDesc boil_character_desc_default(void);
BoilStatus boil_character_create(BoilWorld *world, const BoilCharacterDesc *desc, BoilHandle *out_ch);
BoilStatus boil_character_set_velocity(BoilWorld *world, BoilHandle ch, BoilVec3d vel, bool preserve_vertical);
BoilStatus boil_character_jump(BoilWorld *world, BoilHandle ch, double jump_speed);
BoilStatus boil_character_get_state(const BoilWorld *world, BoilHandle ch, BoilCharacterState *out_state);
bool boil_character_destroy(BoilWorld *world, BoilHandle ch);

/* Vehicles */
BoilWheelDesc boil_wheel_desc_default(void);
BoilStatus boil_vehicle_create(
	BoilWorld *world, uint8_t kind, BoilHandle chassis, const BoilWheelDesc *wheels,
	uint32_t wheel_count, float max_drive_torque, BoilHandle *out_vehicle);
BoilStatus boil_vehicle_set_input(BoilWorld *world, BoilHandle vehicle, BoilVehicleInput input);
BoilStatus boil_vehicle_get_wheels(
	const BoilWorld *world, BoilHandle vehicle, BoilWheelState *out_states, uint32_t max_wheels, uint32_t *out_count);
bool boil_vehicle_destroy(BoilWorld *world, BoilHandle vehicle);

/* Ragdolls */
BoilStatus boil_ragdoll_create_humanoid_16(
	BoilWorld *world, BoilWorldPose root_pose, uint16_t layer, uint64_t mask, bool self_collide, BoilHandle *out_ragdoll);
BoilStatus boil_ragdoll_get_bones(
	const BoilWorld *world, BoilHandle ragdoll, BoilHandle *out_bodies, uint32_t max_bones, uint32_t *out_count);
bool boil_ragdoll_destroy(BoilWorld *world, BoilHandle ragdoll);

/* Soft Bodies & Strand Hair */
BoilStatus boil_soft_create_cloth(
	BoilWorld *world, BoilWorldPos origin, uint32_t nx, uint32_t nz, float spacing, float total_mass,
	bool pin_top_corners, bool horizontal_xz, BoilHandle *out_sb);
BoilStatus boil_soft_set_floor(BoilWorld *world, BoilHandle sb, bool enabled, float floor_y);
BoilStatus boil_soft_pin_vertex(
	BoilWorld *world, BoilHandle sb, uint32_t vertex, BoilHandle body, BoilVec3f local_anchor, float compliance);
BoilStatus boil_soft_tether_vertex(
	BoilWorld *world, BoilHandle sb, uint32_t vertex, BoilHandle body, BoilVec3f local_anchor,
	float rest_length, float compliance, bool tension_only);
BoilStatus boil_soft_set_params(
	BoilWorld *world, BoilHandle sb, float bend_compliance, float stretch_compliance,
	float drag_coeff, float linear_damping, uint32_t substeps, uint32_t iterations);
BoilStatus boil_soft_set_velocity(BoilWorld *world, BoilHandle sb, BoilVec3f velocity);
BoilStatus boil_soft_get_origin(const BoilWorld *world, BoilHandle sb, BoilWorldPos *out_origin);
BoilStatus boil_soft_get_vertices(
	const BoilWorld *world, BoilHandle sb, BoilVec3f *out_local_pos, uint32_t max_verts, uint32_t *out_count);
BoilStatus boil_soft_apply_impulse(BoilWorld *world, BoilHandle sb, uint32_t vertex, BoilVec3f impulse);
bool boil_soft_destroy(BoilWorld *world, BoilHandle sb);

BoilStatus boil_hair_create_grid(
	BoilWorld *world, BoilWorldPos origin, uint32_t strand_count, uint32_t verts_per_strand,
	float seg_len, float mass_per_vert, BoilHandle *out_hair);
BoilStatus boil_hair_set_head_collider(BoilWorld *world, BoilHandle hair, BoilVec3f local_center, float radius);
BoilStatus boil_hair_get_vertices(
	const BoilWorld *world, BoilHandle hair, BoilVec3f *out_local_pos, uint32_t max_verts, uint32_t *out_count);
bool boil_hair_destroy(BoilWorld *world, BoilHandle hair);

#ifdef __cplusplus
}
#endif

#endif /* BOIL_C_API_H */

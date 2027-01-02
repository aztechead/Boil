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
BOIL_C_API uint32_t boil_c_abi_version(void);
BOIL_C_API BoilWorldDesc boil_world_desc_default(void);
BOIL_C_API BoilBodyDesc boil_body_desc_default(void);

BOIL_C_API BoilStatus boil_world_create(const BoilWorldDesc *desc, BoilWorld **out_world);
BOIL_C_API void boil_world_destroy(BoilWorld *world);
BOIL_C_API BoilStatus boil_world_step(BoilWorld *world, double dt, uint32_t substeps);
BOIL_C_API void boil_world_set_power_profile(BoilWorld *world, BoilPowerProfile profile);
BOIL_C_API void boil_world_set_gpu_render_active(BoilWorld *world, bool active);
BOIL_C_API BoilStatus boil_world_telemetry(const BoilWorld *world, BoilTelemetry *out_telemetry);

/* Shapes */
BOIL_C_API BoilStatus boil_shape_create_sphere(BoilWorld *world, float radius, BoilHandle *out_shape);
BOIL_C_API BoilStatus boil_shape_create_box(BoilWorld *world, BoilVec3f half_extents, float convex_radius, BoilHandle *out_shape);
BOIL_C_API BoilStatus boil_shape_create_capsule(BoilWorld *world, float half_height, float radius, BoilHandle *out_shape);
BOIL_C_API BoilStatus boil_shape_create_plane(BoilWorld *world, BoilVec3f normal, float constant, BoilHandle *out_shape);
BOIL_C_API BoilStatus boil_shape_create_mesh(BoilWorld *world, const BoilVec3f *vertices, size_t vertex_count, const uint32_t *indices, size_t index_count, uint32_t material_id, BoilHandle *out_shape);
BOIL_C_API bool boil_shape_destroy(BoilWorld *world, BoilHandle shape);

/* Bodies */
BOIL_C_API BoilStatus boil_body_create(BoilWorld *world, const BoilBodyDesc *desc, BoilHandle *out_body);
BOIL_C_API bool boil_body_destroy(BoilWorld *world, BoilHandle body);
BOIL_C_API BoilStatus boil_body_get_pose(const BoilWorld *world, BoilHandle body, BoilWorldPose *out_pose);
BOIL_C_API BoilStatus boil_body_get_velocity(const BoilWorld *world, BoilHandle body, BoilVec3d *out_linear, BoilVec3d *out_angular);
BOIL_C_API BoilStatus boil_body_set_velocity(BoilWorld *world, BoilHandle body, BoilVec3d linear, BoilVec3d angular, bool activate);
BOIL_C_API BoilStatus boil_body_apply_impulse(BoilWorld *world, BoilHandle body, BoilVec3d impulse);
BOIL_C_API uint32_t boil_world_body_count(const BoilWorld *world);
BOIL_C_API uint32_t boil_world_active_body_count(const BoilWorld *world);
BOIL_C_API uint64_t boil_world_state_hash(const BoilWorld *world);

/* Terrain & Fluids */
BOIL_C_API BoilStatus boil_terrain_create(BoilWorld *world, BoilWorldPos origin, uint32_t width, uint32_t height, BoilVec3f cell_scale, const float *initial_heights, bool deformable, BoilHandle *out_terrain);
BOIL_C_API BoilStatus boil_terrain_apply_crater(BoilWorld *world, BoilHandle terrain, BoilWorldPos world_point, float kinetic_energy_j, float footprint_radius, BoilCraterReport *out_report);
BOIL_C_API BoilStatus boil_water_create(BoilWorld *world, BoilWorldPos origin, float cell_size, uint32_t dim_x, uint32_t dim_y, uint32_t dim_z, float surface_y, float density, bool enable_3d_gpu, BoilHandle *out_water);
BOIL_C_API BoilStatus boil_water_sample(const BoilWorld *world, BoilHandle water, BoilWorldPos pos, BoilWaterSample *out_sample);
BOIL_C_API BoilStatus boil_atmosphere_set_planetary(BoilWorld *world, BoilWorldPos planet_center, double planet_radius, double sea_level_density, double scale_height, double vacuum_cutoff_m);
BOIL_C_API BoilStatus boil_air_sample(const BoilWorld *world, BoilWorldPos pos, BoilAirSample *out_sample);

/* Interstellar Spatial Queries */
BOIL_C_API BoilStatus boil_query_ray(const BoilWorld *world, BoilWorldPos origin, BoilVec3d direction, double max_distance, BoilRayHit *out_hit);
BOIL_C_API uint32_t boil_query_overlap_sphere(const BoilWorld *world, BoilWorldPos center, double radius, BoilHandle *out_bodies, uint32_t max_bodies);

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
BOIL_C_API void boil_world_set_uniform_gravity(BoilWorld *world, BoilVec3d gravity);
BOIL_C_API BoilStatus boil_gravity_add_source(BoilWorld *world, BoilWorldPos center, double mu_gm, double surface_radius, double softening, uint32_t *out_id);
BOIL_C_API void boil_gravity_clear_sources(BoilWorld *world);
BOIL_C_API BoilVec3d boil_gravity_sample(const BoilWorld *world, BoilWorldPos pos);
BOIL_C_API BoilStatus boil_material_register(BoilWorld *world, const BoilMaterialDesc *desc, uint32_t *out_id);
BOIL_C_API BoilStatus boil_frame_create(BoilWorld *world, BoilHandle parent, BoilWorldPos local_origin, BoilVec3d local_vel, BoilVec3d local_acc, BoilQuatd local_rot, BoilVec3d local_omega, BoilVec3d local_alpha, BoilHandle *out_frame);
BOIL_C_API BoilStatus boil_frame_destroy(BoilWorld *world, BoilHandle frame);

/* Extra Shapes & Body Controls */
BOIL_C_API BoilStatus boil_shape_create_cylinder(BoilWorld *world, float half_height, float radius, float convex_radius, BoilHandle *out_shape);
BOIL_C_API BoilStatus boil_shape_create_tapered_capsule(BoilWorld *world, float half_height, float top_radius, float bottom_radius, BoilHandle *out_shape);
BOIL_C_API BoilStatus boil_shape_create_tapered_cylinder(BoilWorld *world, float half_height, float top_radius, float bottom_radius, float convex_radius, BoilHandle *out_shape);
BOIL_C_API BoilStatus boil_shape_create_convex_hull(BoilWorld *world, const BoilVec3f *points, size_t point_count, float convex_radius, BoilHandle *out_shape);
BOIL_C_API BoilStatus boil_body_create_batch(BoilWorld *world, const BoilBodyDesc *descs, size_t count, BoilHandle *out_bodies);
BOIL_C_API BoilStatus boil_body_set_pose(BoilWorld *world, BoilHandle body, BoilWorldPose pose, bool activate);
BOIL_C_API BoilStatus boil_body_apply_force(BoilWorld *world, BoilHandle body, BoilVec3d force);
BOIL_C_API BoilStatus boil_body_apply_torque(BoilWorld *world, BoilHandle body, BoilVec3d torque);
BOIL_C_API BoilStatus boil_body_apply_impulse_at_offset(BoilWorld *world, BoilHandle body, BoilVec3d impulse, BoilVec3d local_offset);

/* Joints */
BOIL_C_API BoilJointDesc boil_joint_desc_default(void);
BOIL_C_API BoilStatus boil_joint_create(BoilWorld *world, const BoilJointDesc *desc, BoilHandle *out_joint);
BOIL_C_API bool boil_joint_destroy(BoilWorld *world, BoilHandle joint);
BOIL_C_API uint32_t boil_world_joint_count(const BoilWorld *world);
BOIL_C_API bool boil_joint_is_broken(const BoilWorld *world, BoilHandle joint);
BOIL_C_API BoilStatus boil_joint_get_reaction(const BoilWorld *world, BoilHandle joint, float *out_lin_impulse, float *out_ang_impulse);

/* Terrain SDF & Height Sampling */
BOIL_C_API BoilStatus boil_terrain_create_ex(BoilWorld *world, const BoilTerrainDesc *desc, BoilHandle *out_terrain);
BOIL_C_API BoilStatus boil_terrain_carve_tunnel(BoilWorld *world, BoilHandle terrain, BoilWorldPos start, BoilWorldPos end, float radius, double *out_excavated_vol);
BOIL_C_API BoilStatus boil_terrain_sample_height(const BoilWorld *world, BoilHandle terrain, BoilWorldPos world_pos, double *out_height);
BOIL_C_API uint64_t boil_terrain_revision(const BoilWorld *world, BoilHandle terrain);

/* Atmosphere & Aerodynamics */
BOIL_C_API BoilStatus boil_atmosphere_set_ex(BoilWorld *world, const BoilAtmosphereDesc *desc);
BOIL_C_API BoilStatus boil_atmosphere_set_wind(BoilWorld *world, BoilVec3f ambient_wind);
BOIL_C_API BoilStatus boil_aero_add_surface(BoilWorld *world, BoilHandle body, BoilVec3f local_cp, BoilVec3f local_normal, BoilVec3f local_chord, float area, float cl_slope, float stall_angle_rad, float cd0, float aspect_ratio);

/* Characters */
BOIL_C_API BoilCharacterDesc boil_character_desc_default(void);
BOIL_C_API BoilStatus boil_character_create(BoilWorld *world, const BoilCharacterDesc *desc, BoilHandle *out_ch);
BOIL_C_API BoilStatus boil_character_set_velocity(BoilWorld *world, BoilHandle ch, BoilVec3d vel, bool preserve_vertical);
BOIL_C_API BoilStatus boil_character_jump(BoilWorld *world, BoilHandle ch, double jump_speed);
BOIL_C_API BoilStatus boil_character_get_state(const BoilWorld *world, BoilHandle ch, BoilCharacterState *out_state);
BOIL_C_API bool boil_character_destroy(BoilWorld *world, BoilHandle ch);

/* Vehicles */
BOIL_C_API BoilWheelDesc boil_wheel_desc_default(void);
BOIL_C_API BoilStatus boil_vehicle_create(BoilWorld *world, uint8_t kind, BoilHandle chassis, const BoilWheelDesc *wheels, uint32_t wheel_count, float max_drive_torque, BoilHandle *out_vehicle);
BOIL_C_API BoilStatus boil_vehicle_set_input(BoilWorld *world, BoilHandle vehicle, BoilVehicleInput input);
BOIL_C_API BoilStatus boil_vehicle_get_wheels(const BoilWorld *world, BoilHandle vehicle, BoilWheelState *out_states, uint32_t max_wheels, uint32_t *out_count);
BOIL_C_API bool boil_vehicle_destroy(BoilWorld *world, BoilHandle vehicle);

/* Ragdolls */
BOIL_C_API BoilStatus boil_ragdoll_create_humanoid_16(BoilWorld *world, BoilWorldPose root_pose, uint16_t layer, uint64_t mask, bool self_collide, BoilHandle *out_ragdoll);
BOIL_C_API BoilStatus boil_ragdoll_get_bones(const BoilWorld *world, BoilHandle ragdoll, BoilHandle *out_bodies, uint32_t max_bones, uint32_t *out_count);
BOIL_C_API bool boil_ragdoll_destroy(BoilWorld *world, BoilHandle ragdoll);

/* Soft Bodies & Strand Hair */
BOIL_C_API BoilStatus boil_soft_create_cloth(BoilWorld *world, BoilWorldPos origin, uint32_t nx, uint32_t nz, float spacing, float total_mass, bool pin_top_corners, bool horizontal_xz, BoilHandle *out_sb);
BOIL_C_API BoilStatus boil_soft_set_floor(BoilWorld *world, BoilHandle sb, bool enabled, float floor_y);
BOIL_C_API BoilStatus boil_soft_pin_vertex(BoilWorld *world, BoilHandle sb, uint32_t vertex, BoilHandle body, BoilVec3f local_anchor, float compliance);
BOIL_C_API BoilStatus boil_soft_tether_vertex(BoilWorld *world, BoilHandle sb, uint32_t vertex, BoilHandle body, BoilVec3f local_anchor, float rest_length, float compliance, bool tension_only);
BOIL_C_API BoilStatus boil_soft_set_params(BoilWorld *world, BoilHandle sb, float bend_compliance, float stretch_compliance, float drag_coeff, float linear_damping, uint32_t substeps, uint32_t iterations);
BOIL_C_API BoilStatus boil_soft_set_velocity(BoilWorld *world, BoilHandle sb, BoilVec3f velocity);
BOIL_C_API BoilStatus boil_soft_get_origin(const BoilWorld *world, BoilHandle sb, BoilWorldPos *out_origin);
BOIL_C_API BoilStatus boil_soft_get_vertices(const BoilWorld *world, BoilHandle sb, BoilVec3f *out_local_pos, uint32_t max_verts, uint32_t *out_count);
BOIL_C_API BoilStatus boil_soft_apply_impulse(BoilWorld *world, BoilHandle sb, uint32_t vertex, BoilVec3f impulse);
BOIL_C_API bool boil_soft_destroy(BoilWorld *world, BoilHandle sb);

BOIL_C_API BoilStatus boil_hair_create_grid(BoilWorld *world, BoilWorldPos origin, uint32_t strand_count, uint32_t verts_per_strand, float seg_len, float mass_per_vert, BoilHandle *out_hair);
BOIL_C_API BoilStatus boil_hair_set_head_collider(BoilWorld *world, BoilHandle hair, BoilVec3f local_center, float radius);
BOIL_C_API BoilStatus boil_hair_get_vertices(const BoilWorld *world, BoilHandle hair, BoilVec3f *out_local_pos, uint32_t max_verts, uint32_t *out_count);
BOIL_C_API bool boil_hair_destroy(BoilWorld *world, BoilHandle hair);

/* ---- Additive ABI v2 Extensions (Contacts, Checkpoints, Compounds, Soil/Scour, EVA, Ackermann, Rails) ---- */

typedef struct BoilContactEvent {
	BoilHandle body_a;
	BoilHandle body_b;
	uint64_t sub_shape_a;
	uint64_t sub_shape_b;
	uint32_t material_a;
	uint32_t material_b;
	BoilWorldPos world_point;
	BoilVec3f world_normal;
	float normal_impulse;
	float tangent_impulse;
	float dissipated_energy_j;
	float penetration_depth;
	float closing_speed;
	bool is_sensor;
	bool is_new;
} BoilContactEvent;

typedef struct BoilJointReactionEx {
	float linear_impulse;
	float angular_impulse;
	bool broken;
	float motor_work_joules;
	float positive_motor_work_joules;
	BoilVec3f linear_impulse_vec;
	BoilVec3f angular_impulse_vec;
	float peak_substep_impulse;
	float overload_fraction;
	float yield_work_joules;
	bool solved;
} BoilJointReactionEx;

typedef struct BoilBodyThermalState {
	float surface_temp_k;
	float dynamic_pressure_pa;
	float heat_dose_j_m2;
	float total_ablated_kg;
} BoilBodyThermalState;

typedef struct BoilPlumeScourReport {
	bool hit;
	bool hit_water;
	BoilWorldPos impact_point;
	float impact_distance_m;
	float impingement_pressure_pa;
	float submerged_depth_m;
	float spray_flux_kg_s;
	float eroded_volume_m3;
} BoilPlumeScourReport;

typedef struct BoilOverlapHit {
	BoilHandle body;
	uint64_t sub_shape;
	uint32_t material_id;
	BoilWorldPos point;
	BoilVec3f normal;
	float penetration;
} BoilOverlapHit;

typedef struct BoilCompoundChildDesc {
	BoilHandle shape;
	BoilVec3f local_pos;
	BoilQuatf local_rot;
	BoilVec3f local_scale;
} BoilCompoundChildDesc;

typedef struct BoilFrozenCoastState {
	BoilWorldPos primary_pos;
	BoilVec3d primary_vel;
	BoilVec3d rel_pos;
	BoilVec3d rel_vel;
	BoilQuatd rotation;
	BoilVec3d angular_velocity;
} BoilFrozenCoastState;

typedef struct BoilCharacterStateEx {
	BoilWorldPos position;
	BoilVec3d velocity;
	BoilVec3f ground_normal;
	uint8_t ground_state;
	BoilHandle support_body;
	bool walked_stairs;
	BoilWorldPos ground_point;
	BoilVec3d ground_velocity;
	uint32_t ground_material;
	float hardest_impact_speed;
	BoilVec3f reaction_impulse;
	bool zero_g;
	bool seated;
} BoilCharacterStateEx;

/* World Determinism, Checkpoints & Contact Drain */
BOIL_C_API BoilStatus boil_world_export_checkpoint(const BoilWorld *world, uint8_t *out_bytes, uint32_t max_bytes, uint32_t *out_size);
BOIL_C_API BoilStatus boil_world_import_checkpoint(BoilWorld *world, const uint8_t *in_bytes, uint32_t byte_count);
BOIL_C_API BoilStatus boil_world_drain_contacts(BoilWorld *world, BoilContactEvent *out_events, uint32_t max_events, uint32_t *out_count);
BOIL_C_API void boil_world_optimize_broadphase(BoilWorld *world);

/* Compounds, Decorators & Body Mutations / Fracture / Thermal */
BOIL_C_API BoilStatus boil_shape_create_compound(BoilWorld *world, const BoilCompoundChildDesc *children, uint32_t child_count, BoilHandle *out_shape);
BOIL_C_API BoilStatus boil_shape_set_compound_child_enabled(BoilWorld *world, BoilHandle compound, uint32_t child_index, bool enabled);
BOIL_C_API BoilStatus boil_shape_create_offset_com(BoilWorld *world, BoilHandle child, BoilVec3f com_offset, BoilHandle *out_shape);
BOIL_C_API BoilStatus boil_body_set_motion_type(BoilWorld *world, BoilHandle body, BoilMotionType motion_type, float mass_if_dynamic, BoilVec3f inertia_if_dynamic);
BOIL_C_API BoilStatus boil_body_set_shape(BoilWorld *world, BoilHandle body, BoilHandle shape);
BOIL_C_API BoilStatus boil_body_set_active(BoilWorld *world, BoilHandle body, bool active);
BOIL_C_API bool boil_body_is_active(const BoilWorld *world, BoilHandle body);
BOIL_C_API BoilStatus boil_body_set_can_sleep(BoilWorld *world, BoilHandle body, bool can_sleep);
BOIL_C_API BoilStatus boil_body_set_dof_mask(BoilWorld *world, BoilHandle body, uint8_t dof_mask);
BOIL_C_API BoilStatus boil_body_set_solver_overrides(BoilWorld *world, BoilHandle body, uint8_t min_vel_iters, uint8_t min_pos_iters, uint8_t min_substeps);
BOIL_C_API BoilStatus boil_body_set_mass_props_conserving(BoilWorld *world, BoilHandle body, float new_mass, BoilVec3f new_inertia_diag, BoilVec3d com_shift_local);
BOIL_C_API BoilStatus boil_body_set_inertia_tensor_3x3(BoilWorld *world, BoilHandle body, float ixx, float iyy, float izz, float ixy, float ixz, float iyz);
BOIL_C_API BoilStatus boil_body_set_internal_angular_momentum(BoilWorld *world, BoilHandle body, BoilVec3d local_L);
BOIL_C_API BoilStatus boil_body_get_internal_angular_momentum(const BoilWorld *world, BoilHandle body, BoilVec3d *out_local_L);
BOIL_C_API BoilStatus boil_body_set_thermal_ablation(BoilWorld *world, BoilHandle body, bool enabled, float nose_radius_m, float area_m2, float ablation_temp_k, float heat_of_ablation, float specific_heat, float emissivity, float min_dry_mass_kg);
BOIL_C_API BoilStatus boil_body_get_thermal_state(const BoilWorld *world, BoilHandle body, BoilBodyThermalState *out_state);
BOIL_C_API BoilStatus boil_body_eject_mass(BoilWorld *world, BoilHandle body, double mass_kg, BoilVec3d local_offset, BoilVec3d exhaust_vel_world);
BOIL_C_API BoilStatus boil_body_split_conserving(BoilWorld *world, BoilHandle parent, double mass_fraction_a, BoilVec3d local_offset_a, BoilVec3d separation_impulse_world, BoilHandle shape_a, BoilHandle shape_b, BoilHandle *out_child_a, BoilHandle *out_child_b);
BOIL_C_API BoilStatus boil_body_weld_conserving(BoilWorld *world, BoilHandle body_a, BoilHandle body_b, BoilHandle welded_shape);

/* Joint Runtime Mutators, Rebind & Full Reaction */
BOIL_C_API BoilStatus boil_joint_get_reaction_ex(const BoilWorld *world, BoilHandle joint, BoilJointReactionEx *out_reaction);
BOIL_C_API BoilStatus boil_joint_set_enabled(BoilWorld *world, BoilHandle joint, bool enabled);
BOIL_C_API bool boil_joint_is_enabled(const BoilWorld *world, BoilHandle joint);
BOIL_C_API BoilStatus boil_joint_set_motor(BoilWorld *world, BoilHandle joint, uint8_t mode, float target, float max_effort);
BOIL_C_API BoilStatus boil_joint_set_dof_motor(BoilWorld *world, BoilHandle joint, uint32_t dof_index, uint8_t mode, float target, float max_effort, float kp, float kd);
BOIL_C_API BoilStatus boil_joint_set_limits(BoilWorld *world, BoilHandle joint, bool has_limits, float min_limit, float max_limit);
BOIL_C_API BoilStatus boil_joint_rebind(BoilWorld *world, BoilHandle joint, BoilHandle new_a, BoilVec3f new_local_pos_a, BoilHandle new_b, BoilVec3f new_local_pos_b, bool preserve_warm_start);

/* Soft Body Cables, Detach & Tether Remap */
BOIL_C_API BoilStatus boil_soft_create_cable(BoilWorld *world, BoilWorldPos origin, uint32_t num_verts, BoilVec3f start_local, BoilVec3f end_local, float total_mass, float stretch_compliance, float bend_compliance, bool tension_only, BoilHandle *out_sb);
BOIL_C_API BoilStatus boil_soft_detach_pins(BoilWorld *world, BoilHandle sb, BoilHandle body, uint32_t *out_removed);
BOIL_C_API BoilStatus boil_soft_set_tether_length(BoilWorld *world, BoilHandle sb, uint32_t pin_index, float new_rest_len);

/* Character Frame, EVA, Resize, Tether & Extended Readout */
BOIL_C_API BoilStatus boil_character_get_state_ex(const BoilWorld *world, BoilHandle ch, BoilCharacterStateEx *out_state);
BOIL_C_API BoilStatus boil_character_apply_impulse(BoilWorld *world, BoilHandle ch, BoilVec3d impulse);
BOIL_C_API BoilStatus boil_character_set_up(BoilWorld *world, BoilHandle ch, BoilVec3f up_unit, bool use_override);
BOIL_C_API BoilStatus boil_character_set_zero_g(BoilWorld *world, BoilHandle ch, bool zero_g);
BOIL_C_API BoilStatus boil_character_set_frame(BoilWorld *world, BoilHandle ch, BoilHandle ref_body, bool seated, bool preserve_world_pose);
BOIL_C_API BoilStatus boil_character_detach_frame(BoilWorld *world, BoilHandle ch);
BOIL_C_API BoilStatus boil_character_set_shape(BoilWorld *world, BoilHandle ch, float half_height, float radius, bool *out_resized);
BOIL_C_API BoilStatus boil_character_solve_tether(BoilWorld *world, BoilHandle ch, BoilHandle anchor_body, BoilVec3f local_anchor, float max_length, float compliance, double dt);

/* Ackermann / Contact-Width / ABS / Bekker Vehicle Creation */
BOIL_C_API BoilStatus boil_vehicle_create_ex(BoilWorld *world, uint8_t kind, BoilHandle chassis, const BoilWheelDesc *wheels, const float *contact_widths, const bool *is_handbraked, const float *steer_scales, uint32_t wheel_count, float max_drive_torque, bool enable_ackermann, bool enable_abs, float bekker_compaction_resistance, BoilHandle *out_vehicle);

/* Terrain Soil, Scour, LevelPad, Talus, EditLog & Spherical Planets */
BOIL_C_API BoilStatus boil_terrain_relax_talus(BoilWorld *world, BoilHandle terrain, BoilWorldPos center, float radius_m, uint32_t iterations, uint32_t *out_cells);
BOIL_C_API BoilStatus boil_terrain_apply_level_pad(BoilWorld *world, BoilHandle terrain, BoilWorldPos center, float radius_m, float blend_width_m, float target_height_m, bool harden_pad, uint32_t *out_cells);
BOIL_C_API BoilStatus boil_terrain_carve_rut(BoilWorld *world, BoilHandle terrain, BoilWorldPos contact_world, float wheel_width_m, float sinkage_m);
BOIL_C_API BoilStatus boil_terrain_evaluate_plume_scour(BoilWorld *world, BoilHandle terrain, BoilWorldPos nozzle_world, BoilVec3f plume_dir_unit, float thrust_n, float nozzle_exit_radius, float dt, bool carve_terrain, BoilPlumeScourReport *out_report);
BOIL_C_API BoilStatus boil_spherical_terrain_create(BoilWorld *world, BoilWorldPos center, double radius_m, uint32_t face_res, uint32_t material_id, BoilHandle *out_terrain);
BOIL_C_API BoilStatus boil_spherical_terrain_sample_altitude(const BoilWorld *world, BoilHandle terrain, BoilWorldPos world_pos, double *out_altitude);
BOIL_C_API BoilStatus boil_spherical_terrain_apply_crater(BoilWorld *world, BoilHandle terrain, BoilWorldPos world_point, float kinetic_energy_j, float footprint_radius, BoilCraterReport *out_report);

/* Wake Occlusion, Orbital Rails & Rich Queries */
BOIL_C_API float boil_aero_evaluate_wake_occlusion(const BoilWorld *world, BoilHandle target, BoilVec3f flow_dir_world);
BOIL_C_API BoilStatus boil_orbital_freeze_to_rails(const BoilWorld *world, BoilHandle body, BoilWorldPos primary_pos, BoilVec3d primary_vel, BoilFrozenCoastState *out_state);
BOIL_C_API BoilStatus boil_orbital_thaw_from_rails(BoilWorld *world, BoilHandle body, const BoilFrozenCoastState *state, double dt, double mu_gm, BoilWorldPos primary_pos_end, BoilVec3d primary_vel_end);
BOIL_C_API BoilStatus boil_query_shape_cast_capsule(const BoilWorld *world, BoilWorldPos origin, BoilQuatd rotation, float half_height, float radius, BoilVec3d displacement, BoilHandle ignore_body, BoilRayHit *out_hit);
BOIL_C_API BoilStatus boil_query_closest_point(const BoilWorld *world, BoilWorldPos probe, double max_radius, BoilHandle ignore_body, BoilOverlapHit *out_hit, bool *out_found);

/* Relativity & Metal GPU Status */
BOIL_C_API BoilStatus boil_world_set_relativity(BoilWorld *world, bool enabled, double speed_of_light_mps);
BOIL_C_API BoilStatus boil_body_get_proper_time(const BoilWorld *world, BoilHandle body, double *out_proper_time_s);
BOIL_C_API BoilStatus boil_world_get_gpu_status(const BoilWorld *world, bool *out_metal_ready, bool *out_library_loaded);

/* ---- Additive ABI v2: Universal Physics (Aero, Hydro, Soft, FEM, Terrain, EM, Thermal) ---- */
typedef struct BoilAeroSurfaceExDesc {
	BoilHandle body;
	BoilVec3f local_cp, local_normal, local_chord;
	float area, cl_slope, stall_angle_rad, cd0, aspect_ratio, oswald_efficiency;
	float control_deflection_rad, control_effectiveness, cm0, chord_len;
	float cd_flat_plate, alpha0_rad, cmq;
	bool cl_slope_is_section_2d;
	uint32_t downwash_source_surface;
	float downwash_factor;
} BoilAeroSurfaceExDesc;

typedef struct BoilAeroSurfaceDiag {
	BoilVec3d force_world, lift_world, drag_world;
	float cl, cd, aoa_rad, q_dyn;
	bool valid;
} BoilAeroSurfaceDiag;

typedef struct BoilFemSolidDesc {
	float youngs_modulus_pa, poissons_ratio, density_kg_m3, yield_stress_pa;
	float hardening_modulus, damping, max_plastic_strain;
	uint32_t substeps;
	bool has_floor;
	float floor_y;
	bool pin_min_x;
} BoilFemSolidDesc;

typedef struct BoilFemSolidStats {
	uint32_t vertex_count, tet_count;
	float max_plastic_strain, mean_plastic_strain;
	double elastic_energy_j;
} BoilFemSolidStats;

typedef struct BoilEmBodyDesc {
	BoilHandle body;
	double charge_c;
	BoilVec3f magnetic_dipole_local;
	double eddy_conductivity;
} BoilEmBodyDesc;

typedef struct BoilThermalBodyDesc {
	BoilHandle body;
	double heat_capacity_j_k, emissivity, absorptivity, reflectivity, radiative_area_m2;
	double sail_area_m2;
	BoilVec3f sail_normal_local;
	double conductivity_w_k, temperature_k, skid_heating_fraction;
} BoilThermalBodyDesc;

BOIL_C_API BoilAeroSurfaceExDesc boil_aero_surface_ex_desc_default(void);
BOIL_C_API BoilFemSolidDesc boil_fem_solid_desc_default(void);
BOIL_C_API BoilThermalBodyDesc boil_thermal_body_desc_default(void);
BOIL_C_API BoilStatus boil_material_set_rolling_spin(BoilWorld *world, uint32_t material_id, float friction_rolling, float friction_spin);
BOIL_C_API BoilStatus boil_gravity_add_source_ex(BoilWorld *world, BoilWorldPos center, double mu_gm, double surface_radius, double softening, double j2, double equatorial_radius, BoilVec3d spin_axis, BoilHandle owner_body, uint32_t *out_id);
BOIL_C_API BoilStatus boil_aero_add_surface_ex(BoilWorld *world, const BoilAeroSurfaceExDesc *surface, uint32_t *out_surface_index);
BOIL_C_API BoilStatus boil_aero_set_surface_deflection(BoilWorld *world, uint32_t surface_index, float deflection_rad);
BOIL_C_API BoilStatus boil_aero_get_surface_diag(const BoilWorld *world, uint32_t surface_index, BoilAeroSurfaceDiag *out_diag);
BOIL_C_API BoilStatus boil_aero_set_body_params(BoilWorld *world, BoilHandle body, float fuselage_bluff_drag_scale, float magnus_coeff, float buoyancy_volume_m3, bool use_compressible_drag);
BOIL_C_API BoilStatus boil_air_configure_physics(BoilWorld *world, uint8_t model, double lapse_rate, double tropopause_m, double surface_g, bool wake_proj, bool comp_drag, bool two_way_wake, bool air_buoyancy);
BOIL_C_API BoilStatus boil_air_measure_wake_divergence(const BoilWorld *world, float *out_pre_rms, float *out_post_rms);
BOIL_C_API BoilStatus boil_water_set_auto_added_mass(BoilWorld *world, BoilHandle water, bool enabled);
BOIL_C_API BoilStatus boil_water_set_body_added_inertia(BoilWorld *world, BoilHandle water, BoilHandle body, BoilVec3f added_inertia_diag, bool use_auto);
BOIL_C_API BoilStatus boil_soft_set_adiabatic_gas(BoilWorld *world, BoilHandle sb, bool enabled, float gamma, float base_pressure_pa, float ambient_pa);
BOIL_C_API BoilStatus boil_soft_set_tear_strain(BoilWorld *world, BoilHandle sb, float break_strain);
BOIL_C_API uint32_t boil_soft_get_torn_edge_count(const BoilWorld *world, BoilHandle sb);
BOIL_C_API BoilStatus boil_soft_set_water_buoyancy(BoilWorld *world, BoilHandle sb, float vol_per_kg, float water_drag);
BOIL_C_API BoilStatus boil_fem_create_box(BoilWorld *world, BoilWorldPos origin, uint32_t nx, uint32_t ny, uint32_t nz, BoilVec3f half_extents, const BoilFemSolidDesc *desc, BoilHandle *out_fem);
BOIL_C_API BoilStatus boil_fem_apply_impulse_sphere(BoilWorld *world, BoilHandle fem, BoilVec3f local_center, float radius, BoilVec3f impulse);
BOIL_C_API BoilStatus boil_fem_get_vertices(const BoilWorld *world, BoilHandle fem, BoilVec3f *out_local_pos, uint32_t max_verts, uint32_t *out_count);
BOIL_C_API BoilStatus boil_fem_get_stats(const BoilWorld *world, BoilHandle fem, BoilFemSolidStats *out_stats);
BOIL_C_API bool boil_fem_destroy(BoilWorld *world, BoilHandle fem);
BOIL_C_API BoilStatus boil_terrain_set_crater_threshold(BoilWorld *world, BoilHandle terrain, float energy_threshold_j);
BOIL_C_API BoilStatus boil_terrain_set_auto_ablation(BoilWorld *world, BoilHandle terrain, bool enabled, float threshold_j, float efficiency);
BOIL_C_API uint32_t boil_world_get_auto_ejecta_count(const BoilWorld *world);
BOIL_C_API BoilStatus boil_em_set_body(BoilWorld *world, const BoilEmBodyDesc *desc);
BOIL_C_API BoilStatus boil_em_add_field_region(BoilWorld *world, BoilWorldPos center, double radius_m, BoilVec3d electric_e, BoilVec3d magnetic_b, bool active, uint32_t *out_id);
BOIL_C_API BoilStatus boil_em_sample_field(const BoilWorld *world, BoilWorldPos pos, BoilVec3d *out_e, BoilVec3d *out_b);
BOIL_C_API BoilStatus boil_thermal_set_body(BoilWorld *world, const BoilThermalBodyDesc *desc);
BOIL_C_API BoilStatus boil_thermal_add_star(BoilWorld *world, BoilWorldPos position, double luminosity_w, bool is_directional, BoilVec3d direction_unit, double directional_irradiance_w_m2, uint32_t *out_id);
BOIL_C_API BoilStatus boil_thermal_add_occluder(BoilWorld *world, BoilWorldPos center, double radius_m, BoilHandle owner, uint32_t *out_id);
BOIL_C_API BoilStatus boil_thermal_add_link(BoilWorld *world, BoilHandle body_a, BoilHandle body_b, double conductance_w_k);
typedef struct BoilSubmergedVolumeReport {
	double total_volume_m3;
	double submerged_volume_m3;
	BoilVec3d center_of_buoyancy_rel;
} BoilSubmergedVolumeReport;

BOIL_C_API double boil_thermal_get_temperature(const BoilWorld *world, BoilHandle body);
BOIL_C_API bool boil_thermal_is_in_eclipse(const BoilWorld *world, BoilWorldPos pos);
BOIL_C_API BoilStatus boil_shape_submerged_volume(const BoilWorld *world, BoilHandle shape, BoilWorldPose pose, BoilWorldPos surface_point, BoilVec3d surface_normal, BoilSubmergedVolumeReport *out_report);
BOIL_C_API BoilStatus boil_body_submerged_volume(const BoilWorld *world, BoilHandle body, BoilWorldPos surface_point, BoilVec3d surface_normal, BoilSubmergedVolumeReport *out_report);

/* ---- Additive ABI v2: Zero-Copy Swift + Metal 4 GPU Rendering Interop ---- */
typedef struct BoilGpuDeviceInfo {
	char device_name[128];
	uint64_t recommended_max_working_set_bytes;
	uint32_t max_threads_per_threadgroup;
	bool unified_memory;
	bool supports_metal4;
	bool using_metal4_path;
	bool supports_apple9;
	bool library_loaded;
} BoilGpuDeviceInfo;

typedef struct BoilBodyRenderInstance {
	BoilVec3f position_rel;
	float param0;
	BoilQuatf rotation;
	BoilVec3f half_extents;
	float param1;
	BoilHandle body;
	uint32_t shape_kind;
	uint32_t material_id;
	uint64_t user_data;
	uint8_t motion_type;
	uint8_t active;
	uint16_t flags;
	uint32_t reserved;
} BoilBodyRenderInstance;

typedef struct BoilTerrainGridInfo {
	BoilWorldPos origin;
	BoilVec3f cell_scale;
	uint32_t width;
	uint32_t height;
	uint64_t revision;
	bool has_sdf_layer;
} BoilTerrainGridInfo;

typedef struct BoilWaterGridInfo {
	BoilWorldPos origin;
	float surface_y;
	float shallow_origin_x;
	float shallow_origin_z;
	float cell_size;
	uint32_t dim_x;
	uint32_t dim_z;
	uint32_t active_3d_dim_x;
	uint32_t active_3d_dim_y;
	uint32_t active_3d_dim_z;
	bool gpu_3d_ready;
} BoilWaterGridInfo;

BOIL_C_API BoilStatus boil_world_get_gpu_info(const BoilWorld *world, BoilGpuDeviceInfo *out_info);
BOIL_C_API BoilStatus boil_world_snapshot_render_instances(const BoilWorld *world, BoilWorldPos camera_origin, bool active_only, BoilBodyRenderInstance *out_instances, uint32_t max_instances, uint32_t *out_count);
BOIL_C_API BoilStatus boil_terrain_get_grid_info(const BoilWorld *world, BoilHandle terrain, BoilTerrainGridInfo *out_info);
BOIL_C_API BoilStatus boil_terrain_copy_heights(const BoilWorld *world, BoilHandle terrain, float *out_heights, uint32_t max_samples, uint32_t *out_count);
BOIL_C_API BoilStatus boil_water_get_grid_info(const BoilWorld *world, BoilHandle water, BoilWaterGridInfo *out_info);
BOIL_C_API BoilStatus boil_water_copy_surface(const BoilWorld *world, BoilHandle water, float *out_eta, uint32_t max_samples, uint32_t *out_count);
BOIL_C_API BoilStatus boil_soft_get_triangles(const BoilWorld *world, BoilHandle sb, uint32_t *out_indices, uint32_t max_indices, uint32_t *out_index_count);
BOIL_C_API BoilStatus boil_soft_get_edges(const BoilWorld *world, BoilHandle sb, uint32_t *out_indices, uint32_t max_indices, uint32_t *out_index_count);
BOIL_C_API BoilStatus boil_fem_get_origin(const BoilWorld *world, BoilHandle fem, BoilWorldPos *out_origin);
BOIL_C_API BoilStatus boil_fem_get_surface_triangles(const BoilWorld *world, BoilHandle fem, uint32_t *out_indices, uint32_t max_indices, uint32_t *out_index_count);
BOIL_C_API BoilStatus boil_hair_get_origin(const BoilWorld *world, BoilHandle hair, BoilWorldPos *out_origin);
BOIL_C_API BoilStatus boil_hair_get_strand_offsets(const BoilWorld *world, BoilHandle hair, uint32_t *out_offsets, uint32_t max_offsets, uint32_t *out_count);

#ifdef __cplusplus
}
#endif

#include "boil_c_ext.h"
#include "boil_c_gpu.h"

#endif /* BOIL_C_API_H */

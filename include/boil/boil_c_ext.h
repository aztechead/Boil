/* Boil Physics Engine — Stable C11 ABI Extended World Parity Surface
 * SPDX-License-Identifier: MIT
 */

#ifndef BOIL_C_EXT_H
#define BOIL_C_EXT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BoilFrameWorldState {
	BoilWorldPos origin;
	BoilVec3d linear_velocity;
	BoilVec3d linear_acceleration;
	BoilQuatd rotation;
	BoilVec3d angular_velocity;
	BoilVec3d angular_acceleration;
} BoilFrameWorldState;

typedef struct BoilQueryFilter {
	uint64_t layer_mask;
	BoilHandle ignore_body;
	bool include_static;
	bool include_kinematic;
	bool include_dynamic;
	bool include_sensors;
} BoilQueryFilter;

/* Defaults & Simulation Counters */
BOIL_C_API BoilQueryFilter boil_query_filter_default(void);
BOIL_C_API uint64_t boil_world_step_count(const BoilWorld *world);

/* Shape Decorators */
BOIL_C_API BoilStatus boil_shape_create_scaled(BoilWorld *world, BoilHandle child, BoilVec3f scale, BoilHandle *out_shape);
BOIL_C_API BoilStatus boil_shape_create_transformed(BoilWorld *world, BoilHandle child, BoilVec3f local_pos, BoilQuatf local_rot, BoilHandle *out_shape);

/* Rigid Body Parity Controls */
BOIL_C_API bool boil_body_is_alive(const BoilWorld *world, BoilHandle body);
BOIL_C_API BoilStatus boil_body_capture_mass(BoilWorld *world, BoilHandle body, double mass_kg, BoilVec3d local_offset, BoilVec3d packet_vel_world);
BOIL_C_API BoilStatus boil_body_destroy_batch(BoilWorld *world, const BoilHandle *bodies, uint32_t count, bool quiet_no_wake, uint32_t *out_destroyed);
BOIL_C_API BoilStatus boil_body_set_is_sensor(BoilWorld *world, BoilHandle body, bool is_sensor);
BOIL_C_API BoilStatus boil_body_set_collision_group(BoilWorld *world, BoilHandle body, uint32_t group, uint32_t subgroup);

/* Reference Frames & Gravity Field Controls */
BOIL_C_API BoilStatus boil_frame_reparent(BoilWorld *world, BoilHandle child, BoilHandle new_parent);
BOIL_C_API BoilStatus boil_frame_get_world_state(const BoilWorld *world, BoilHandle frame, BoilFrameWorldState *out_state);
BOIL_C_API BoilStatus boil_frame_set_kinematics(BoilWorld *world, BoilHandle frame, BoilVec3d linear_velocity, BoilVec3d linear_acceleration, BoilVec3d angular_velocity, BoilVec3d angular_acceleration);
BOIL_C_API BoilStatus boil_gravity_set_source_active(BoilWorld *world, uint32_t source_id, bool active);
BOIL_C_API BoilStatus boil_gravity_set_source_center(BoilWorld *world, uint32_t source_id, BoilWorldPos center);

/* Joint Fatigue, Yield, Collision & Per-Axis SixDof Limits */
BOIL_C_API BoilStatus boil_joint_set_fatigue_yield(BoilWorld *world, BoilHandle joint, float fatigue_threshold_n, float fatigue_decay_rate, float yield_force_n);
BOIL_C_API BoilStatus boil_joint_set_collide_connected(BoilWorld *world, BoilHandle joint, bool collide_connected);
BOIL_C_API BoilStatus boil_joint_set_six_dof_limits(BoilWorld *world, BoilHandle joint, uint8_t dof_limited_mask, const float dof_min[6], const float dof_max[6]);

/* Terrain Deterministic Edit Log */
BOIL_C_API BoilStatus boil_terrain_export_edit_log(const BoilWorld *world, BoilHandle terrain, uint8_t *out_bytes, uint32_t max_bytes, uint32_t *out_size);
BOIL_C_API BoilStatus boil_terrain_replay_edit_log(BoilWorld *world, BoilHandle terrain, const uint8_t *in_bytes, uint32_t byte_count);

/* Hydrodynamic Surfaces & Per-Body Buoyancy */
BOIL_C_API BoilStatus boil_water_add_hydro_surface(BoilWorld *world, BoilHandle water, const BoilAeroSurfaceExDesc *surface, uint32_t *out_surface_index);
BOIL_C_API BoilStatus boil_water_set_hydro_surface_deflection(BoilWorld *world, BoilHandle water, uint32_t surface_index, float deflection_rad);
BOIL_C_API BoilStatus boil_water_set_body_buoyancy_params(BoilWorld *world, BoilHandle water, BoilHandle body, float displaced_volume_m3, float ballast_mass_kg, BoilVec3f cob_offset_local, BoilVec3f added_mass_diag);

/* Soft Body & Character Parity Controls */
BOIL_C_API BoilStatus boil_soft_vertex_count(const BoilWorld *world, BoilHandle sb, uint32_t *out_count);
BOIL_C_API BoilStatus boil_soft_set_sleeping(BoilWorld *world, BoilHandle sb, bool sleeping);
BOIL_C_API bool boil_soft_is_sleeping(const BoilWorld *world, BoilHandle sb);
BOIL_C_API BoilStatus boil_soft_add_ignored_body(BoilWorld *world, BoilHandle sb, BoilHandle body);

BOIL_C_API BoilStatus boil_character_apply_force(BoilWorld *world, BoilHandle ch, BoilVec3d force);
BOIL_C_API BoilStatus boil_character_set_mass(BoilWorld *world, BoilHandle ch, float mass_kg);
BOIL_C_API BoilStatus boil_character_set_ignored_bodies(BoilWorld *world, BoilHandle ch, const BoilHandle *bodies, uint32_t count);

/* Filtered & Multi-Hit Spatial Queries (supports NULL, 0 sizing probe) */
BOIL_C_API BoilStatus boil_query_ray_filtered(const BoilWorld *world, BoilWorldPos origin, BoilVec3d direction, double max_distance, const BoilQueryFilter *filter, BoilRayHit *out_hit);
BOIL_C_API BoilStatus boil_query_ray_all(const BoilWorld *world, BoilWorldPos origin, BoilVec3d direction, double max_distance, const BoilQueryFilter *filter, BoilRayHit *out_hits, uint32_t max_hits, uint32_t *out_count);
BOIL_C_API BoilStatus boil_query_overlap_sphere_detailed(const BoilWorld *world, BoilWorldPos center, double radius, const BoilQueryFilter *filter, BoilOverlapHit *out_hits, uint32_t max_hits, uint32_t *out_count);
BOIL_C_API BoilStatus boil_query_overlap_capsule(const BoilWorld *world, BoilWorldPos point_a, BoilWorldPos point_b, double radius, const BoilQueryFilter *filter, BoilOverlapHit *out_hits, uint32_t max_hits, uint32_t *out_count);
BOIL_C_API BoilStatus boil_query_shape_cast_capsule_filtered(const BoilWorld *world, BoilWorldPos origin, BoilQuatd rotation, float half_height, float radius, BoilVec3d displacement, const BoilQueryFilter *filter, BoilRayHit *out_hit);
BOIL_C_API BoilStatus boil_query_closest_point_filtered(const BoilWorld *world, BoilWorldPos probe, double max_radius, const BoilQueryFilter *filter, BoilOverlapHit *out_hit, bool *out_found);

/* Atmosphere Gas Constants, Gusts & Extended Air/Water/Orbital Parity */
typedef struct BoilAirSampleEx {
	double altitude;
	float density;
	float pressure;
	float speed_of_sound;
	float temperature_k;
	BoilVec3f wind_velocity;
} BoilAirSampleEx;

typedef struct BoilWaterDescEx {
	BoilWorldPos origin;
	float cell_size;
	uint32_t dim_x;
	uint32_t dim_y;
	uint32_t dim_z;
	float surface_y;
	float rest_depth;
	float density;
	float viscosity;
	bool enable_3d_gpu;
	bool auto_added_mass;
} BoilWaterDescEx;

typedef struct BoilWaterSampleEx {
	float surface_y;
	float depth;
	BoilVec3f velocity;
	float pressure;
	float pressure_pa;
	bool submerged;
} BoilWaterSampleEx;

typedef struct BoilKeplerElements {
	double semi_major_axis;
	double eccentricity;
	double inclination_rad;
	double periapsis_r;
	double apoapsis_r;
	double period_s;
	double specific_energy;
} BoilKeplerElements;

BOIL_C_API BoilStatus boil_atmosphere_set_gas_and_gusts(BoilWorld *world, double sea_level_pressure_pa, double gas_constant_r, double temperature_k, double adiabatic_index, float gust_strength, float gust_frequency_hz, uint32_t wake_jacobi_iterations, float default_magnus_coeff);
BOIL_C_API BoilStatus boil_air_sample_ex(const BoilWorld *world, BoilWorldPos pos, BoilAirSampleEx *out_sample);
BOIL_C_API BoilWaterDescEx boil_water_desc_ex_default(void);
BOIL_C_API BoilStatus boil_water_create_ex(BoilWorld *world, const BoilWaterDescEx *desc, BoilHandle *out_water);
BOIL_C_API BoilStatus boil_water_sample_ex(const BoilWorld *world, BoilHandle water, BoilWorldPos pos, BoilWaterSampleEx *out_sample);
BOIL_C_API BoilStatus boil_orbital_compute_elements(const BoilWorld *world, BoilHandle body, BoilWorldPos primary_pos, BoilVec3d primary_vel, double mu_gm, BoilKeplerElements *out_elements);

/* Atmospheric Flight, Open-Duct Propulsion & 3D Wake-Grid Controls */
BOIL_C_API BoilStatus boil_body_apply_force_at_offset(BoilWorld *world, BoilHandle body, BoilVec3d force_world, BoilVec3d local_offset);
BOIL_C_API BoilStatus boil_air_set_wake_origin(BoilWorld *world, BoilWorldPos origin);
BOIL_C_API BoilStatus boil_air_inject_wake_impulse(BoilWorld *world, BoilWorldPos world_pos, BoilVec3f delta_velocity, float radius_m);
BOIL_C_API BoilStatus boil_air_inject_wake_momentum(BoilWorld *world, BoilWorldPos world_pos, BoilVec3f impulse_ns, float rho_kg_m3, float radius_m);
BOIL_C_API BoilStatus boil_aero_set_surface(BoilWorld *world, uint32_t surface_index, const BoilAeroSurfaceExDesc *surface);
BOIL_C_API BoilStatus boil_aero_deactivate_surface(BoilWorld *world, uint32_t surface_index);

/* Extended Mass Properties & Per-Group Collision Subgroup Filtering */
typedef enum BoilMassUpdateMode {
	BOIL_MASS_UPDATE_GALILEAN_FUEL_BURN = 0,
	BOIL_MASS_UPDATE_GALILEAN_CONSERVE_ANGULAR = 1,
	BOIL_MASS_UPDATE_CONSERVE_LINEAR_AND_ANGULAR = 2
} BoilMassUpdateMode;

BOIL_C_API BoilStatus boil_body_set_mass_props_ex(
	BoilWorld *world, BoilHandle body, float new_mass, BoilVec3d com_shift_local,
	float ixx, float iyy, float izz, float ixy, float ixz, float iyz, uint8_t mode);

BOIL_C_API BoilStatus boil_collision_group_configure(BoilWorld *world, uint32_t group, bool enable_subgroups);
BOIL_C_API BoilStatus boil_collision_group_set_pair(BoilWorld *world, uint32_t group, uint32_t subgroup_a, uint32_t subgroup_b, bool collide);
BOIL_C_API BoilStatus boil_collision_group_ignore_subgroup(BoilWorld *world, uint32_t group, uint32_t subgroup, bool ignored);
BOIL_C_API BoilStatus boil_collision_group_release(BoilWorld *world, uint32_t group);

/* PR11 Character Frame, Sub-Shape Materials, Joint Rebind & Custom Soft Mesh Surface */
typedef struct BoilCharacterFrameDesc {
	BoilHandle ref_body;
	BoilVec3f local_pos;
	BoilQuatf local_rot;
	BoilVec3f local_vel;
	bool attached;
	bool seated;
	bool zero_g;
} BoilCharacterFrameDesc;

typedef struct BoilCompoundChildExDesc {
	BoilHandle shape;
	BoilVec3f local_pos;
	BoilQuatf local_rot;
	BoilVec3f local_scale;
	uint32_t material_id;
	uint32_t part_tag;
} BoilCompoundChildExDesc;

BOIL_C_API BoilStatus boil_character_set_pose(BoilWorld *world, BoilHandle ch, BoilWorldPos position, BoilVec3d velocity);
BOIL_C_API BoilStatus boil_character_set_frame_ex(BoilWorld *world, BoilHandle ch, const BoilCharacterFrameDesc *frame, bool preserve_world_pose);
BOIL_C_API BoilStatus boil_character_get_frame(const BoilWorld *world, BoilHandle ch, BoilCharacterFrameDesc *out_frame);
BOIL_C_API BoilStatus boil_shape_create_compound_ex(BoilWorld *world, const BoilCompoundChildExDesc *children, uint32_t child_count, BoilHandle *out_shape);
BOIL_C_API BoilStatus boil_shape_decode_sub_shape(const BoilWorld *world, BoilHandle shape, uint64_t sub_shape_id, uint32_t *out_child_index, uint32_t *out_part_tag, uint32_t *out_material_id);
BOIL_C_API BoilStatus boil_shape_create_mesh_ex(BoilWorld *world, const BoilVec3f *vertices, size_t vertex_count, const uint32_t *indices, size_t index_count, const uint32_t *triangle_materials, BoilHandle *out_shape);
BOIL_C_API BoilStatus boil_joint_rebind_ex(BoilWorld *world, BoilHandle joint, BoilHandle new_a, BoilVec3f new_local_pos_a, BoilVec3f new_local_axis_a, BoilVec3f new_local_normal_a, BoilHandle new_b, BoilVec3f new_local_pos_b, BoilVec3f new_local_axis_b, BoilVec3f new_local_normal_b, BoilQuatf new_ref_rel_rot, bool preserve_warm_start);
BOIL_C_API BoilStatus boil_soft_create_mesh(BoilWorld *world, BoilWorldPos origin, const BoilVec3f *vertices, const float *inv_masses, uint32_t vertex_count, const uint32_t *edge_indices, const float *edge_compliances, uint32_t edge_count, const uint32_t *tri_indices, uint32_t tri_count, BoilHandle *out_sb);
BOIL_C_API BoilStatus boil_soft_clear_ignored_bodies(BoilWorld *world, BoilHandle sb);
BOIL_C_API BoilStatus boil_soft_set_vertex_inv_mass(BoilWorld *world, BoilHandle sb, uint32_t vertex, float inv_mass);
BOIL_C_API BoilStatus boil_soft_get_velocities(const BoilWorld *world, BoilHandle sb, BoilVec3f *out_vel, uint32_t max_verts, uint32_t *out_count);
BOIL_C_API BoilStatus boil_soft_set_velocities(BoilWorld *world, BoilHandle sb, const BoilVec3f *in_vel, uint32_t count);

/* PR14 Extended Soft Mesh, In-Place Edge Rest Lengths & Pin Reaction Readout */
typedef struct BoilSoftMeshDesc {
	float bend_compliance;      /* < 0 disables auto dihedral bends; >= 0 auto-generates interior triangle bends */
	float drag_coeff;           /* aerodynamic face drag coefficient (>= 0, default 1.0) */
	float linear_damping;       /* linear velocity damping (1/s, >= 0, default 0.05) */
	uint32_t substeps;          /* XPBD substeps (0 = default 2, max 16) */
	uint32_t iterations;        /* XPBD iterations (0 = default 4, max 32) */
	bool default_tension_only;  /* fallback when edge_tension_only == NULL */
} BoilSoftMeshDesc;

typedef struct BoilSoftPinReaction {
	BoilVec3d force_n;
	BoilVec3d torque_nm;
	BoilVec3d impulse_ns;
	BoilVec3d angular_impulse_nms;
	float max_pin_force_n;
	uint32_t active_pin_count;
	uint32_t taut_pin_count;
} BoilSoftPinReaction;

BOIL_C_API BoilStatus boil_soft_create_mesh_ex(BoilWorld *world, BoilWorldPos origin, const BoilVec3f *vertices, const float *inv_masses, uint32_t vertex_count, const uint32_t *edge_indices, const float *edge_compliances, const uint8_t *edge_tension_only, uint32_t edge_count, const uint32_t *tri_indices, uint32_t tri_count, const BoilSoftMeshDesc *desc, BoilHandle *out_sb);
BOIL_C_API BoilStatus boil_soft_set_edge_rest_lengths(BoilWorld *world, BoilHandle sb, const uint32_t *edge_indices, const float *rest_lengths, uint32_t count);
BOIL_C_API BoilStatus boil_soft_get_pin_reaction(const BoilWorld *world, BoilHandle sb, BoilHandle body_filter, BoilSoftPinReaction *out_reaction);

/* PR17 Pairwise Geometry Queries, Backface-Culled Rays, Mass/Bounds Readbacks, Contact Impulse Vec & Per-DOF Motor Telemetry */
typedef struct BoilShapeDistanceHit {
	bool valid;               /* true when pair is within max_distance (or overlapping) */
	bool overlapping;         /* true when signed_distance < 0 (EPA penetration) */
	double signed_distance;   /* < 0: -penetration_depth; >= 0: closest separation distance */
	BoilWorldPos point_a;     /* witness point on shape A in world space */
	BoilWorldPos point_b;     /* witness point on shape B in world space */
	BoilVec3f normal;         /* unit vector pointing from shape A toward shape B */
	uint64_t sub_shape_a;
	uint64_t sub_shape_b;
	uint32_t material_a;
	uint32_t material_b;
} BoilShapeDistanceHit;

typedef struct BoilBodyMassPropsReport {
	double mass;
	double inv_mass;
	BoilVec3f inertia_diag;       /* local principal moments (kg*m^2) */
	BoilQuatf inertia_rot;        /* principal-axes rotation relative to body frame */
	float world_inertia_sym6[6];  /* world symmetric 3x3 inertia: [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] */
} BoilBodyMassPropsReport;

typedef struct BoilShapeMassPropsReport {
	float mass;
	BoilVec3f center_of_mass;
	float inertia_sym6[6];        /* shape-local symmetric 3x3 inertia about CoM: [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] */
} BoilShapeMassPropsReport;

typedef struct BoilWorldBounds {
	BoilWorldPos min;
	BoilWorldPos max;
	bool valid;
} BoilWorldBounds;

typedef struct BoilContactEventEx {
	BoilContactEvent base;
	BoilVec3f impulse_vec;        /* signed 3D total impulse on body B: normal*Jn + t1*Jt1 + t2*Jt2 (N*s) */
	float post_closing_speed;     /* post-solve relative normal velocity along world_normal (m/s) */
} BoilContactEventEx;

typedef struct BoilJointDofMotorTelemetry {
	float impulse[6];             /* signed motor impulse per DOF [Tx,Ty,Tz,Rx,Ry,Rz] (N*s or N*m*s) */
	float work_joules[6];         /* signed mechanical work per DOF across all substeps (J) */
	float positive_work_joules[6];/* positive mechanical work per DOF across all substeps (J) */
	float impulse_sq_over_dt[6];  /* sum(lambda_k^2 / dt_k) per DOF for quadratic effort accounting */
	bool solved;
} BoilJointDofMotorTelemetry;

BOIL_C_API BoilStatus boil_query_shapes_distance(const BoilWorld *world, BoilHandle shape_a, BoilWorldPose pose_a, BoilHandle shape_b, BoilWorldPose pose_b, double max_distance, BoilShapeDistanceHit *out_hit);
BOIL_C_API BoilStatus boil_query_bodies_distance(const BoilWorld *world, BoilHandle body_a, BoilHandle body_b, double max_distance, BoilShapeDistanceHit *out_hit);
BOIL_C_API BoilStatus boil_query_shape_ray(const BoilWorld *world, BoilHandle shape, BoilWorldPose pose, BoilWorldPos origin, BoilVec3d direction, double max_distance, bool cull_backfaces, BoilRayHit *out_hit);
BOIL_C_API BoilStatus boil_query_ray_ex(const BoilWorld *world, BoilWorldPos origin, BoilVec3d direction, double max_distance, const BoilQueryFilter *filter, bool cull_backfaces, BoilRayHit *out_hit);
BOIL_C_API BoilStatus boil_query_ray_all_ex(const BoilWorld *world, BoilWorldPos origin, BoilVec3d direction, double max_distance, const BoilQueryFilter *filter, bool cull_backfaces, BoilRayHit *out_hits, uint32_t max_hits, uint32_t *out_count);
BOIL_C_API BoilStatus boil_body_get_mass_props(const BoilWorld *world, BoilHandle body, BoilBodyMassPropsReport *out_props);
BOIL_C_API BoilStatus boil_body_get_bounds(const BoilWorld *world, BoilHandle body, BoilWorldBounds *out_bounds);
BOIL_C_API BoilStatus boil_shape_compute_mass_props(const BoilWorld *world, BoilHandle shape, float density_kg_m3, BoilShapeMassPropsReport *out_props);
BOIL_C_API BoilStatus boil_world_drain_contacts_ex(BoilWorld *world, BoilContactEventEx *out_events, uint32_t max_events, uint32_t *out_count);
BOIL_C_API BoilStatus boil_joint_get_dof_motor_telemetry(const BoilWorld *world, BoilHandle joint, BoilJointDofMotorTelemetry *out_telemetry);

/* PR18 Co-Rotating / Non-Destructive Planetary Atmosphere & In-Place Soft Body Rigid Transform */
BOIL_C_API BoilStatus boil_atmosphere_update_planetary(BoilWorld *world, BoilWorldPos planet_center, double planet_radius, double sea_level_density, double scale_height, double vacuum_cutoff_m, BoilVec3d planet_velocity, BoilVec3d planet_angular_velocity);
BOIL_C_API BoilStatus boil_atmosphere_bind_frame(BoilWorld *world, BoilHandle frame);
BOIL_C_API BoilStatus boil_soft_transform(BoilWorld *world, BoilHandle sb, BoilWorldPos old_pivot, BoilWorldPos new_pivot, BoilQuatd turn_quat, BoilVec3d old_vel, BoilVec3d new_vel, BoilVec3d spin_delta);
BOIL_C_API BoilStatus boil_soft_set_vertices(BoilWorld *world, BoilHandle sb, BoilWorldPos new_origin, const BoilVec3f *local_pos, uint32_t count);

#ifdef __cplusplus
}
#endif

#endif /* BOIL_C_EXT_H */

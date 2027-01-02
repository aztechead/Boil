// Boil Physics Engine — Hermetic Standalone Public World Facade (Layer 7)
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/desc.hpp>
#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>

#include <cstdint>
#include <span>

namespace boil {

struct ShapeDistanceHitReport {
	bool valid = false;
	bool overlapping = false;
	double signed_distance = 0.0;
	WorldPos point_a{};
	WorldPos point_b{};
	Vec3f normal{};
	SubShapeId sub_shape_a = SubShapeId::empty();
	SubShapeId sub_shape_b = SubShapeId::empty();
	MaterialId material_a = kDefaultMaterialId;
	MaterialId material_b = kDefaultMaterialId;
};

struct BodyMassPropsReport {
	double mass = 0.0;
	double inv_mass = 0.0;
	Vec3f inertia_diag{};
	Quatf inertia_rot = Quatf::identity();
	float world_inertia_sym6[6] = {};
};

struct ShapeMassPropsReport {
	float mass = 0.0f;
	Vec3f center_of_mass{};
	float inertia_sym6[6] = {};
};

struct WorldBoundsReport {
	WorldPos min{};
	WorldPos max{};
	bool valid = false;
};

struct ContactEventExReport {
	ContactEventReport base{};
	Vec3f impulse_vec{};
	float post_closing_speed = 0.0f;
};

struct JointDofMotorTelemetryReport {
	float impulse[6] = {};
	float work_joules[6] = {};
	float positive_work_joules[6] = {};
	float impulse_sq_over_dt[6] = {};
	bool solved = false;
};

/// Standalone single-writer physics universe with zero internal/platform header leakage.
class BOIL_EXPORT World {
public:
	[[nodiscard]] static Result<World *> create(const WorldDesc &desc = WorldDesc{}) noexcept;
	static void destroy(World *world) noexcept;

	World(const World &) = delete;
	World &operator=(const World &) = delete;
	World(World &&) = delete;
	World &operator=(World &&) = delete;

	// ---- Simulation & Power Governance ----

	Result<void> step(double dt, uint32_t substeps = 1u) noexcept;
	void set_power_profile(PowerProfile profile) noexcept;
	void set_gpu_render_active(bool active) noexcept;
	void set_uniform_gravity(Vec3d gravity) noexcept;
	[[nodiscard]] Result<void> set_relativity(bool enabled, double speed_of_light = units::kSpeedOfLight) noexcept;
	void get_gpu_status(bool &out_metal_ready, bool &out_library_loaded) const noexcept;
	[[nodiscard]] TelemetrySnapshot telemetry() const noexcept;
	[[nodiscard]] uint64_t step_count() const noexcept;

	// ---- Cosmic Reference Frames & Gravity Fields ----

	[[nodiscard]] Result<FrameHandle> create_frame(const FrameDesc &desc) noexcept;
	Result<void> reparent_frame(FrameHandle child, FrameHandle new_parent) noexcept;
	Result<void> destroy_frame(FrameHandle frame) noexcept;
	[[nodiscard]] Result<FrameWorldStateReport> get_frame_world_state(FrameHandle frame) const noexcept;
	Result<void> set_frame_kinematics(
		FrameHandle frame, Vec3d velocity, Vec3d acceleration, Vec3d angular_velocity, Vec3d angular_acceleration) noexcept;
	[[nodiscard]] Result<uint32_t> add_gravity_source(const GravitySourceDesc &src) noexcept;
	Result<void> set_gravity_source_active(uint32_t id, bool active) noexcept;
	Result<void> set_gravity_source_center(uint32_t id, const WorldPos &center) noexcept;
	void clear_gravity_sources() noexcept;
	[[nodiscard]] Vec3d sample_gravity(const WorldPos &pos) const noexcept;

	// ---- Materials & Immutable Geometry Shapes ----

	[[nodiscard]] Result<MaterialId> register_material(const MaterialDesc &desc) noexcept;
	Result<void> set_material_rolling_spin(MaterialId mat, float friction_rolling, float friction_spin) noexcept;

	[[nodiscard]] Result<ShapeHandle> create_sphere_shape(float radius) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_box_shape(Vec3f half_extents, float convex_radius = 0.02f) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_capsule_shape(float half_height, float radius) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_tapered_capsule_shape(float half_height, float top_radius, float bottom_radius) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_cylinder_shape(float half_height, float radius, float convex_radius = 0.02f) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_tapered_cylinder_shape(
		float half_height, float top_radius, float bottom_radius, float convex_radius = 0.02f) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_plane_shape(Vec3f normal, float constant) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_convex_hull_shape(std::span<const Vec3f> points, float convex_radius = 0.02f) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_triangle_mesh_shape(
		std::span<const Vec3f> vertices, std::span<const uint32_t> indices, MaterialId material = kDefaultMaterialId) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_triangle_mesh_shape_ex(
		std::span<const Vec3f> vertices, std::span<const uint32_t> indices,
		std::span<const MaterialId> triangle_materials) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_compound_shape(std::span<const CompoundChildDesc> children) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_compound_shape_ex(std::span<const CompoundChildExDesc> children) noexcept;
	[[nodiscard]] Result<SubShapeDecodeReport> decode_shape_sub_shape(
		ShapeHandle shape, uint64_t sub_shape_id) const noexcept;
	[[nodiscard]] Result<ShapeHandle> create_scaled_shape(ShapeHandle child, Vec3f scale) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_transformed_shape(ShapeHandle child, Vec3f local_pos, Quatf local_rot) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_offset_com_shape(ShapeHandle child, Vec3f com_offset) noexcept;
	[[nodiscard]] Result<void> set_compound_child_enabled(ShapeHandle compound, uint32_t child_index, bool enabled) noexcept;
	bool destroy_shape(ShapeHandle shape) noexcept;

	// ---- Rigid Bodies (Single & SoA Batch) ----

	[[nodiscard]] Result<BodyHandle> create_body(const BodyDesc &desc) noexcept;
	Result<void> create_bodies_batch(std::span<const BodyDesc> descs, std::span<BodyHandle> out_handles) noexcept;
	bool destroy_body(BodyHandle body) noexcept;
	[[nodiscard]] bool is_body_alive(BodyHandle body) const noexcept;
	[[nodiscard]] uint32_t body_count() const noexcept;
	[[nodiscard]] uint32_t active_body_count() const noexcept;

	[[nodiscard]] Result<WorldPose> get_body_pose(BodyHandle body) const noexcept;
	[[nodiscard]] Result<Vec3d> get_body_linear_velocity(BodyHandle body) const noexcept;
	[[nodiscard]] Result<Vec3d> get_body_angular_velocity(BodyHandle body) const noexcept;
	Result<void> set_body_pose(BodyHandle body, const WorldPose &pose, bool activate = true) noexcept;
	Result<void> set_body_velocity(BodyHandle body, Vec3d linear, Vec3d angular, bool activate = true) noexcept;
	Result<void> apply_force(BodyHandle body, Vec3d force) noexcept;
	Result<void> apply_torque(BodyHandle body, Vec3d torque) noexcept;
	Result<void> apply_impulse(BodyHandle body, Vec3d impulse) noexcept;
	Result<void> apply_impulse_at_offset(BodyHandle body, Vec3d impulse, Vec3d local_offset) noexcept;
	Result<void> apply_force_at_offset(BodyHandle body, Vec3d force_world, Vec3d local_offset) noexcept;
	[[nodiscard]] Result<void> set_body_solver_overrides(
		BodyHandle body, uint8_t min_vel_iters, uint8_t min_pos_iters, uint8_t min_substeps = 0u) noexcept;
	[[nodiscard]] Result<void> set_body_internal_angular_momentum(BodyHandle body, Vec3d local_L) noexcept;
	[[nodiscard]] Result<void> set_body_mass_properties_conserving_momentum(
		BodyHandle body, float new_mass, Vec3f new_inertia_diag, Vec3d com_shift_local = Vec3d::zero()) noexcept;
	[[nodiscard]] Result<double> get_body_proper_time(BodyHandle body) const noexcept;
	[[nodiscard]] Result<float> get_body_surface_temp_k(BodyHandle body) const noexcept;
	[[nodiscard]] Result<BodyThermalStateReport> get_body_thermal_state(BodyHandle body) const noexcept;
	[[nodiscard]] Result<Vec3d> get_body_internal_angular_momentum(BodyHandle body) const noexcept;
	Result<void> set_body_motion_type(
		BodyHandle body, MotionType motion_type, float mass_if_dynamic = 1.0f, Vec3f inertia_if_dynamic = Vec3f{1.0f, 1.0f, 1.0f}) noexcept;
	Result<void> set_body_shape(BodyHandle body, ShapeHandle shape) noexcept;
	Result<void> set_body_active(BodyHandle body, bool active) noexcept;
	[[nodiscard]] bool is_body_active(BodyHandle body) const noexcept;
	Result<void> set_body_can_sleep(BodyHandle body, bool can_sleep) noexcept;
	Result<void> set_body_is_sensor(BodyHandle body, bool is_sensor) noexcept;
	Result<void> set_body_collision_group(BodyHandle body, uint32_t group, uint32_t subgroup) noexcept;
	Result<void> configure_collision_group(uint32_t group, bool enable_subgroups) noexcept;
	Result<void> set_collision_group_pair(uint32_t group, uint32_t subgroup_a, uint32_t subgroup_b, bool collide) noexcept;
	Result<void> ignore_collision_subgroup(uint32_t group, uint32_t subgroup, bool ignored) noexcept;
	Result<void> release_collision_group(uint32_t group) noexcept;
	Result<void> set_body_dof_mask(BodyHandle body, uint8_t dof_mask) noexcept;
	Result<void> set_body_inertia_tensor_3x3(
		BodyHandle body, float ixx, float iyy, float izz, float ixy, float ixz, float iyz) noexcept;
	Result<void> set_body_mass_properties_ex(
		BodyHandle body, float new_mass, Vec3d com_shift_local,
		float ixx, float iyy, float izz, float ixy, float ixz, float iyz, uint8_t mode = 0u) noexcept;
	Result<void> set_body_thermal_ablation(
		BodyHandle body, bool enabled, float nose_radius_m, float area_m2, float ablation_temp_k,
		float heat_of_ablation, float specific_heat = 900.0f, float emissivity = 0.85f, float min_dry_mass_kg = 1.0f) noexcept;
	Result<void> eject_body_mass(
		BodyHandle body, double mass_kg, Vec3d local_offset, Vec3d exhaust_vel_world) noexcept;
	Result<void> capture_body_mass(
		BodyHandle body, double mass_kg, Vec3d local_offset, Vec3d packet_vel_world) noexcept;
	[[nodiscard]] Result<SplitBodyReport> split_body_conserving_momentum(
		BodyHandle parent, double mass_fraction_a, Vec3d local_offset_a,
		Vec3d separation_impulse_world = Vec3d::zero(),
		ShapeHandle shape_a = ShapeHandle::invalid(), ShapeHandle shape_b = ShapeHandle::invalid()) noexcept;
	Result<void> weld_bodies_conserving_momentum(
		BodyHandle body_a, BodyHandle body_b, ShapeHandle welded_shape = ShapeHandle::invalid()) noexcept;
	uint32_t destroy_bodies_batch(std::span<const BodyHandle> bodies, bool quiet_no_wake = false) noexcept;
	void optimize_broadphase() noexcept;
	[[nodiscard]] uint32_t drain_contact_events(std::span<ContactEventReport> out_events) noexcept;
	[[nodiscard]] uint32_t drain_contact_events_ex(std::span<ContactEventExReport> out_events) noexcept;
	[[nodiscard]] Result<BodyMassPropsReport> get_body_mass_props(BodyHandle body) const noexcept;
	[[nodiscard]] Result<WorldBoundsReport> get_body_bounds(BodyHandle body) const noexcept;
	[[nodiscard]] Result<ShapeMassPropsReport> compute_shape_mass_props(
		ShapeHandle shape, float density_kg_m3) const noexcept;
	[[nodiscard]] uint64_t state_hash() const noexcept;
	[[nodiscard]] Result<uint32_t> export_checkpoint(std::span<uint8_t> out_bytes) const noexcept;
	Result<void> import_checkpoint(std::span<const uint8_t> in_bytes) noexcept;

	// ---- Constraints (All 12 Joint Types) ----

	[[nodiscard]] Result<ConstraintHandle> create_joint(const JointDesc &desc) noexcept;
	bool destroy_joint(ConstraintHandle joint) noexcept;
	[[nodiscard]] uint32_t joint_count() const noexcept;
	[[nodiscard]] bool is_joint_broken(ConstraintHandle joint) const noexcept;
	[[nodiscard]] Result<JointReactionReport> get_joint_reaction(ConstraintHandle joint) const noexcept;
	[[nodiscard]] Result<JointDofMotorTelemetryReport> get_joint_dof_motor_telemetry(
		ConstraintHandle joint) const noexcept;
	Result<void> set_joint_enabled(ConstraintHandle joint, bool enabled) noexcept;
	[[nodiscard]] bool is_joint_enabled(ConstraintHandle joint) const noexcept;
	Result<void> set_joint_motor(ConstraintHandle joint, JointMotorMode mode, float target, float max_effort) noexcept;
	Result<void> set_joint_dof_motor(
		ConstraintHandle joint, uint32_t dof_index, JointMotorMode mode,
		float target, float max_effort, float kp = 200.0f, float kd = 25.0f) noexcept;
	Result<void> set_joint_limits(ConstraintHandle joint, bool has_limits, float min_limit, float max_limit) noexcept;
	Result<void> set_joint_fatigue_yield(
		ConstraintHandle joint, float fatigue_threshold_n, float fatigue_decay_rate, float yield_force_n) noexcept;
	Result<void> set_joint_collide_connected(ConstraintHandle joint, bool collide_connected) noexcept;
	Result<void> set_joint_six_dof_limits(
		ConstraintHandle joint, uint8_t dof_limited_mask, const float dof_min[6], const float dof_max[6]) noexcept;
	Result<void> rebind_joint(
		ConstraintHandle joint, BodyHandle new_a, Vec3f new_local_pos_a,
		BodyHandle new_b, Vec3f new_local_pos_b, bool preserve_warm_start = true) noexcept;
	Result<void> rebind_joint_ex(
		ConstraintHandle joint, BodyHandle new_a, Vec3f new_local_pos_a,
		Vec3f new_local_axis_a, Vec3f new_local_normal_a,
		BodyHandle new_b, Vec3f new_local_pos_b,
		Vec3f new_local_axis_b, Vec3f new_local_normal_b,
		Quatf new_ref_rel_rot, bool preserve_warm_start = true) noexcept;

	// ---- Deformable Terrain (HeightField + Optional Volumetric SDF) ----

	[[nodiscard]] Result<TerrainHandle> create_terrain(const TerrainDesc &desc) noexcept;
	[[nodiscard]] Result<CraterReport> apply_terrain_crater(
		TerrainHandle terrain, const WorldPos &world_point, float kinetic_energy_j, float footprint_radius) noexcept;
	[[nodiscard]] Result<double> carve_terrain_tunnel(
		TerrainHandle terrain, const WorldPos &start, const WorldPos &end, float radius) noexcept;
	[[nodiscard]] Result<float> sample_terrain_height(TerrainHandle terrain, double world_x, double world_z) const noexcept;
	[[nodiscard]] Result<double> sample_terrain_height(TerrainHandle terrain, const WorldPos &world_pos) const noexcept;
	[[nodiscard]] uint64_t terrain_revision(TerrainHandle terrain) const noexcept;
	[[nodiscard]] Result<uint32_t> relax_terrain_talus(
		TerrainHandle terrain, const WorldPos &center, float radius_m, uint32_t iterations = 4u) noexcept;
	[[nodiscard]] Result<uint32_t> apply_terrain_level_pad(
		TerrainHandle terrain, const WorldPos &center, float radius_m, float blend_width_m,
		float target_height_m, bool harden_pad = true) noexcept;
	Result<void> carve_terrain_rut(
		TerrainHandle terrain, const WorldPos &contact_world, float wheel_width_m, float sinkage_m) noexcept;
	[[nodiscard]] Result<PlumeScourReport> evaluate_plume_scour(
		TerrainHandle terrain, const WorldPos &nozzle_world, Vec3f plume_dir_unit,
		float thrust_n, float nozzle_exit_radius, float dt, bool carve_terrain = true) noexcept;
	[[nodiscard]] Result<uint32_t> export_terrain_edit_log(TerrainHandle terrain, std::span<uint8_t> out_bytes) const noexcept;
	Result<void> replay_terrain_edit_log(TerrainHandle terrain, std::span<const uint8_t> in_bytes) noexcept;
	[[nodiscard]] Result<TerrainHandle> create_spherical_terrain(
		const WorldPos &center, double radius_m, uint32_t face_res, MaterialId material = kDefaultMaterialId) noexcept;
	[[nodiscard]] Result<double> sample_spherical_terrain_altitude(
		TerrainHandle terrain, const WorldPos &world_pos) const noexcept;
	[[nodiscard]] Result<CraterReport> apply_spherical_terrain_crater(
		TerrainHandle terrain, const WorldPos &world_point, float kinetic_energy_j, float footprint_radius) noexcept;
	Result<void> set_terrain_crater_threshold(TerrainHandle terrain, float energy_threshold_j) noexcept;
	Result<void> set_terrain_auto_ablation(
		TerrainHandle terrain, bool enabled, float threshold_j = 1.0e4f, float efficiency = 0.15f) noexcept;
	[[nodiscard]] uint32_t terrain_auto_ejecta_count() const noexcept;
	[[nodiscard]] float evaluate_wake_occlusion(BodyHandle target, Vec3f flow_dir_world) const noexcept;
	[[nodiscard]] Result<FrozenCoastReport> freeze_body_to_rails(
		BodyHandle body, const WorldPos &primary_pos, Vec3d primary_vel) const noexcept;
	[[nodiscard]] Result<KeplerElementsReport> compute_orbital_elements(
		BodyHandle body, const WorldPos &primary_pos, Vec3d primary_vel, double mu_gm) const noexcept;
	Result<void> thaw_body_from_rails(
		BodyHandle body, const FrozenCoastReport &state, double dt, double mu_gm,
		const WorldPos &primary_pos_end, Vec3d primary_vel_end) noexcept;

	// ---- 2-Way Air & Water Fluid Media ----

	[[nodiscard]] Result<FluidHandle> create_water_volume(const WaterDesc &desc) noexcept;
	[[nodiscard]] Result<WaterSampleReport> sample_water(FluidHandle water, const WorldPos &pos) const noexcept;
	Result<void> set_atmosphere(const AtmosphereDesc &desc) noexcept;
	Result<void> set_atmosphere_gas_and_gusts(
		double sea_level_pressure_pa, double gas_constant_r, double temperature_k, double adiabatic_index,
		float gust_strength, float gust_frequency_hz, uint32_t wake_jacobi_iterations = 8u,
		float default_magnus_coeff = 0.25f) noexcept;
	[[nodiscard]] Result<void> update_planetary_atmosphere(
		const WorldPos &planet_center, double planet_radius, double sea_level_density,
		double scale_height, double vacuum_cutoff_m,
		Vec3d planet_velocity = Vec3d::zero(), Vec3d planet_angular_velocity = Vec3d::zero()) noexcept;
	[[nodiscard]] Result<void> bind_atmosphere_frame(FrameHandle frame) noexcept;
	Result<void> set_ambient_wind(Vec3f ambient_wind) noexcept;
	Result<void> add_aero_surface(const AeroSurfaceDesc &surface) noexcept;
	[[nodiscard]] Result<uint32_t> add_aero_surface_ex(const AeroSurfaceDesc &surface) noexcept;
	Result<void> set_aero_surface(uint32_t surface_index, const AeroSurfaceDesc &surface) noexcept;
	Result<void> deactivate_aero_surface(uint32_t surface_index) noexcept;
	[[nodiscard]] Result<void> set_aero_surface_deflection(uint32_t surface_index, float deflection_rad) noexcept;
	[[nodiscard]] AeroSurfaceDiagReport get_aero_surface_diag(uint32_t surface_index) const noexcept;
	Result<void> set_air_wake_origin(const WorldPos &origin) noexcept;
	Result<void> inject_air_wake_impulse(const WorldPos &world_pos, Vec3f delta_velocity, float radius_m) noexcept;
	Result<void> inject_air_wake_momentum(
		const WorldPos &world_pos, Vec3f impulse_ns, float rho_kg_m3, float radius_m) noexcept;
	Result<void> set_body_air_params(BodyHandle body, const AirBodyParamsDesc &params) noexcept;
	Result<void> configure_air_physics(
		uint8_t model, double lapse_rate, double tropopause_m, double surface_g,
		bool wake_proj, bool comp_drag, bool two_way_wake, bool air_buoyancy) noexcept;
	[[nodiscard]] Result<void> measure_air_wake_divergence(float &out_pre_rms, float &out_post_rms) const noexcept;
	Result<void> set_water_auto_added_mass(FluidHandle water, bool enabled) noexcept;
	Result<void> set_body_added_inertia(
		FluidHandle water, BodyHandle body, Vec3f added_inertia_diag, bool use_auto) noexcept;
	[[nodiscard]] Result<uint32_t> add_hydro_surface(FluidHandle water, const AeroSurfaceDesc &surface) noexcept;
	[[nodiscard]] Result<void> set_hydro_surface_deflection(
		FluidHandle water, uint32_t surface_index, float deflection_rad) noexcept;
	[[nodiscard]] Result<void> set_body_buoyancy_params(
		FluidHandle water, BodyHandle body, float displaced_volume_m3, float ballast_mass_kg,
		Vec3f cob_offset_local = Vec3f::zero(), Vec3f added_mass_diag = Vec3f::zero()) noexcept;
	[[nodiscard]] AirSampleReport sample_air(const WorldPos &pos) const noexcept;

	// ---- Soft Matter, Strand Hair & Actors (Characters, Vehicles, Ragdolls) ----

	[[nodiscard]] Result<SoftBodyHandle> create_cloth_grid(
		const WorldPos &origin, uint32_t nx, uint32_t nz, float spacing, float total_mass,
		bool pin_top_corners = true, bool horizontal_xz = false) noexcept;
	[[nodiscard]] Result<SoftBodyHandle> create_cable_soft_body(
		const WorldPos &origin, uint32_t num_verts, Vec3f start_local, Vec3f end_local,
		float total_mass, float stretch_compliance = 0.0f, float bend_compliance = 0.05f, bool tension_only = true) noexcept;
	[[nodiscard]] Result<SoftBodyHandle> create_soft_mesh(
		const WorldPos &origin, std::span<const Vec3f> vertices, std::span<const float> inv_masses,
		std::span<const uint32_t> edge_indices, std::span<const float> edge_compliances,
		std::span<const uint32_t> tri_indices) noexcept;
	[[nodiscard]] Result<SoftBodyHandle> create_soft_mesh_ex(
		const WorldPos &origin, std::span<const Vec3f> vertices, std::span<const float> inv_masses,
		std::span<const uint32_t> edge_indices, std::span<const float> edge_compliances,
		std::span<const uint8_t> edge_tension_only, std::span<const uint32_t> tri_indices,
		const SoftMeshDesc &desc = SoftMeshDesc{}) noexcept;
	Result<void> set_soft_body_edge_rest_lengths(
		SoftBodyHandle sb, std::span<const uint32_t> edge_indices, std::span<const float> rest_lengths) noexcept;
	[[nodiscard]] Result<SoftPinReaction> get_soft_body_pin_reaction(
		SoftBodyHandle sb, BodyHandle body_filter = BodyHandle::invalid()) const noexcept;
	[[nodiscard]] Result<uint32_t> soft_body_vertex_count(SoftBodyHandle sb) const noexcept;
	Result<void> set_soft_body_floor(SoftBodyHandle sb, bool enabled, float floor_y) noexcept;
	Result<void> pin_soft_body_vertex(
		SoftBodyHandle sb, uint32_t vertex, BodyHandle body, Vec3f local_anchor, float compliance = 0.0f) noexcept;
	Result<void> tether_soft_body_vertex(
		SoftBodyHandle sb, uint32_t vertex, BodyHandle body, Vec3f local_anchor,
		float rest_length, float compliance = 0.0f, bool tension_only = true) noexcept;
	Result<void> set_soft_body_params(
		SoftBodyHandle sb, float bend_compliance, float stretch_compliance,
		float drag_coeff, float linear_damping, uint32_t substeps = 0u, uint32_t iterations = 0u) noexcept;
	Result<void> set_soft_body_adiabatic_gas(
		SoftBodyHandle sb, bool enabled, float gamma, float base_pressure_pa, float ambient_pa = 101325.0f) noexcept;
	Result<void> set_soft_body_tear_strain(SoftBodyHandle sb, float break_strain) noexcept;
	[[nodiscard]] uint32_t soft_body_torn_edge_count(SoftBodyHandle sb) const noexcept;
	Result<void> set_soft_body_water_buoyancy(SoftBodyHandle sb, float vol_per_kg, float water_drag) noexcept;
	Result<void> set_soft_body_velocity(SoftBodyHandle sb, Vec3f velocity) noexcept;
	Result<void> set_soft_body_sleeping(SoftBodyHandle sb, bool sleeping) noexcept;
	[[nodiscard]] bool is_soft_body_sleeping(SoftBodyHandle sb) const noexcept;
	Result<void> add_soft_body_ignored_body(SoftBodyHandle sb, BodyHandle body) noexcept;
	Result<void> clear_soft_body_ignored_bodies(SoftBodyHandle sb) noexcept;
	Result<void> set_soft_body_vertex_inv_mass(SoftBodyHandle sb, uint32_t vertex, float inv_mass) noexcept;
	[[nodiscard]] Result<uint32_t> get_soft_body_velocities(SoftBodyHandle sb, std::span<Vec3f> out_vel) const noexcept;
	Result<void> set_soft_body_velocities(SoftBodyHandle sb, std::span<const Vec3f> in_vel) noexcept;
	[[nodiscard]] Result<void> transform_soft_body(
		SoftBodyHandle sb, const WorldPos &old_pivot, const WorldPos &new_pivot,
		Quatd turn_quat, Vec3d old_vel, Vec3d new_vel, Vec3d spin_delta) noexcept;
	[[nodiscard]] Result<void> set_soft_body_vertices(
		SoftBodyHandle sb, const WorldPos &new_origin, std::span<const Vec3f> local_pos) noexcept;
	[[nodiscard]] Result<uint32_t> detach_soft_body_pins(SoftBodyHandle sb, BodyHandle body) noexcept;
	Result<void> set_soft_tether_rest_length(SoftBodyHandle sb, uint32_t pin_index, float new_rest_len) noexcept;
	[[nodiscard]] Result<WorldPos> get_soft_body_origin(SoftBodyHandle sb) const noexcept;
	[[nodiscard]] Result<uint32_t> get_soft_body_vertices(SoftBodyHandle sb, std::span<Vec3f> out_local_pos) const noexcept;
	Result<void> apply_soft_body_impulse(SoftBodyHandle sb, uint32_t vertex, Vec3f impulse) noexcept;
	bool destroy_soft_body(SoftBodyHandle sb) noexcept;

	[[nodiscard]] Result<HairHandle> create_hair(const HairDesc &desc) noexcept;
	Result<void> set_hair_head_collider(HairHandle hair, Vec3f local_center, float radius) noexcept;
	[[nodiscard]] Result<uint32_t> get_hair_vertices(HairHandle hair, std::span<Vec3f> out_local_pos) const noexcept;
	bool destroy_hair(HairHandle hair) noexcept;

	[[nodiscard]] Result<CharacterHandle> create_character(const CharacterDesc &desc) noexcept;
	Result<void> set_character_desired_velocity(CharacterHandle ch, Vec3d velocity) noexcept;
	Result<void> set_character_horizontal_velocity(CharacterHandle ch, Vec3d velocity) noexcept;
	Result<void> jump_character(CharacterHandle ch, double jump_speed) noexcept;
	[[nodiscard]] Result<WorldPos> get_character_position(CharacterHandle ch) const noexcept;
	[[nodiscard]] Result<CharacterStateReport> get_character_state(CharacterHandle ch) const noexcept;
	Result<void> apply_character_impulse(CharacterHandle ch, Vec3d impulse) noexcept;
	Result<void> apply_character_force(CharacterHandle ch, Vec3d force) noexcept;
	Result<void> set_character_mass(CharacterHandle ch, float mass_kg) noexcept;
	Result<void> set_character_up(CharacterHandle ch, Vec3f up_unit, bool use_override) noexcept;
	Result<void> set_character_zero_g(CharacterHandle ch, bool zero_g) noexcept;
	Result<void> set_character_frame(CharacterHandle ch, BodyHandle ref_body, bool seated, bool preserve_world_pose = true) noexcept;
	Result<void> set_character_pose(CharacterHandle ch, const WorldPos &position, Vec3d velocity) noexcept;
	Result<void> set_character_frame_ex(
		CharacterHandle ch, const CharacterFrameDesc &frame, bool preserve_world_pose = true) noexcept;
	[[nodiscard]] Result<CharacterFrameDesc> get_character_frame(CharacterHandle ch) const noexcept;
	Result<void> detach_character_frame(CharacterHandle ch) noexcept;
	[[nodiscard]] Result<bool> set_character_shape(CharacterHandle ch, float half_height, float radius) noexcept;
	Result<void> set_character_ignored_bodies(CharacterHandle ch, std::span<const BodyHandle> bodies) noexcept;
	Result<void> solve_character_tether(
		CharacterHandle ch, BodyHandle anchor_body, Vec3f local_anchor, float max_length, float compliance, double dt) noexcept;
	bool destroy_character(CharacterHandle ch) noexcept;

	[[nodiscard]] Result<VehicleHandle> create_vehicle(const VehicleDesc &desc, std::span<const WheelDesc> wheels) noexcept;
	Result<void> set_vehicle_input(VehicleHandle vehicle, const VehicleInputDesc &input) noexcept;
	[[nodiscard]] Result<uint32_t> get_vehicle_wheels(VehicleHandle vehicle, std::span<WheelStateReport> out_states) const noexcept;
	bool destroy_vehicle(VehicleHandle vehicle) noexcept;

	[[nodiscard]] Result<RagdollHandle> create_ragdoll_humanoid_16(const RagdollDesc &desc) noexcept;
	[[nodiscard]] Result<uint32_t> get_ragdoll_bones(RagdollHandle ragdoll, std::span<BodyHandle> out_bodies) const noexcept;
	bool destroy_ragdoll(RagdollHandle ragdoll) noexcept;

	// ---- Universal Physics: FEM Solids, Electromagnetism & Thermal Radiation ----

	[[nodiscard]] Result<FemSolidHandle> create_fem_box(
		const WorldPos &origin, uint32_t nx, uint32_t ny, uint32_t nz, Vec3f half_extents, const FemSolidDesc &desc) noexcept;
	Result<void> fem_apply_impulse_sphere(FemSolidHandle fem, Vec3f local_center, float radius, Vec3f impulse) noexcept;
	[[nodiscard]] Result<uint32_t> fem_get_vertices(FemSolidHandle fem, std::span<Vec3f> out_local_pos) const noexcept;
	[[nodiscard]] Result<FemSolidStatsReport> fem_get_stats(FemSolidHandle fem) const noexcept;
	bool destroy_fem_solid(FemSolidHandle fem) noexcept;

	Result<void> em_set_body(const EmBodyDesc &desc) noexcept;
	[[nodiscard]] Result<uint32_t> em_add_field_region(const EmFieldRegionDesc &region) noexcept;
	void em_sample_field(const WorldPos &pos, Vec3d &out_e, Vec3d &out_b) const noexcept;

	Result<void> thermal_set_body(const ThermalBodyDesc &desc) noexcept;
	[[nodiscard]] Result<uint32_t> thermal_add_star(const RadiationStarDesc &star) noexcept;
	[[nodiscard]] Result<uint32_t> thermal_add_occluder(
		const WorldPos &center, double radius_m, BodyHandle owner = BodyHandle::invalid()) noexcept;
	Result<void> thermal_add_link(BodyHandle body_a, BodyHandle body_b, double conductance_w_k) noexcept;
	[[nodiscard]] double thermal_get_temperature(BodyHandle body) const noexcept;
	[[nodiscard]] bool thermal_is_in_eclipse(const WorldPos &pos) const noexcept;

	// ---- Lock-Free Interstellar Spatial Queries ----

	[[nodiscard]] RayHitReport ray_cast(
		const WorldPos &origin, Vec3d direction, double max_distance, const QueryFilterDesc &filter = QueryFilterDesc{}) const noexcept;
	[[nodiscard]] RayHitReport ray_cast_ex(
		const WorldPos &origin, Vec3d direction, double max_distance,
		const QueryFilterDesc &filter = QueryFilterDesc{}, bool cull_backfaces = false) const noexcept;
	[[nodiscard]] uint32_t ray_cast_all(
		const WorldPos &origin, Vec3d direction, double max_distance, const QueryFilterDesc &filter,
		std::span<RayHitReport> out_hits) const noexcept;
	[[nodiscard]] uint32_t ray_cast_all_ex(
		const WorldPos &origin, Vec3d direction, double max_distance, const QueryFilterDesc &filter,
		bool cull_backfaces, std::span<RayHitReport> out_hits) const noexcept;
	[[nodiscard]] Result<ShapeDistanceHitReport> query_shapes_distance(
		ShapeHandle shape_a, const WorldPose &pose_a, ShapeHandle shape_b, const WorldPose &pose_b,
		double max_distance) const noexcept;
	[[nodiscard]] Result<ShapeDistanceHitReport> query_bodies_distance(
		BodyHandle body_a, BodyHandle body_b, double max_distance) const noexcept;
	[[nodiscard]] Result<RayHitReport> query_shape_ray(
		ShapeHandle shape, const WorldPose &pose, const WorldPos &origin, Vec3d direction,
		double max_distance, bool cull_backfaces = false) const noexcept;
	[[nodiscard]] RayHitReport shape_cast_capsule(
		const WorldPos &origin, Quatd rotation, float half_height, float radius, Vec3d displacement,
		const QueryFilterDesc &filter = QueryFilterDesc{}) const noexcept;
	[[nodiscard]] uint32_t overlap_sphere(
		const WorldPos &center, double radius, const QueryFilterDesc &filter, std::span<BodyHandle> out_bodies) const noexcept;
	[[nodiscard]] uint32_t overlap_sphere_detailed(
		const WorldPos &center, double radius, const QueryFilterDesc &filter, std::span<OverlapHitReport> out_hits) const noexcept;
	[[nodiscard]] uint32_t overlap_capsule(
		const WorldPos &a, const WorldPos &b, double radius, const QueryFilterDesc &filter,
		std::span<OverlapHitReport> out_hits) const noexcept;
	[[nodiscard]] ClosestPointReport closest_point(
		const WorldPos &probe, double max_radius, const QueryFilterDesc &filter = QueryFilterDesc{}) const noexcept;
	[[nodiscard]] Result<SubmergedVolumeReport> compute_shape_submerged_volume(
		ShapeHandle shape, const WorldPose &pose, const WorldPos &surface_point, Vec3d surface_normal) const noexcept;
	[[nodiscard]] Result<SubmergedVolumeReport> compute_body_submerged_volume(
		BodyHandle body, const WorldPos &surface_point, Vec3d surface_normal) const noexcept;

	// ---- Zero-Copy GPU Rendering Interop ----

	Result<void> get_gpu_device_info(GpuDeviceInfoReport &out_info) const noexcept;
	[[nodiscard]] Result<uint32_t> snapshot_render_instances(
		const WorldPos &camera_origin, bool active_only, std::span<BodyRenderInstance> out_instances) const noexcept;
	[[nodiscard]] Result<TerrainGridInfoReport> get_terrain_grid_info(TerrainHandle terrain) const noexcept;
	[[nodiscard]] Result<uint32_t> copy_terrain_heights(
		TerrainHandle terrain, std::span<float> out_heights) const noexcept;
	[[nodiscard]] Result<WaterGridInfoReport> get_water_grid_info(FluidHandle water) const noexcept;
	[[nodiscard]] Result<uint32_t> copy_water_surface(
		FluidHandle water, std::span<float> out_eta) const noexcept;
	[[nodiscard]] Result<uint32_t> get_soft_body_triangles(
		SoftBodyHandle sb, std::span<uint32_t> out_indices) const noexcept;
	[[nodiscard]] Result<uint32_t> get_soft_body_edges(
		SoftBodyHandle sb, std::span<uint32_t> out_indices) const noexcept;
	[[nodiscard]] Result<WorldPos> get_fem_origin(FemSolidHandle fem) const noexcept;
	[[nodiscard]] Result<uint32_t> get_fem_surface_triangles(
		FemSolidHandle fem, std::span<uint32_t> out_indices) const noexcept;
	[[nodiscard]] Result<WorldPos> get_hair_origin(HairHandle hair) const noexcept;
	[[nodiscard]] Result<uint32_t> get_hair_strand_offsets(
		HairHandle hair, std::span<uint32_t> out_offsets) const noexcept;

	// ---- Metal 4 Async Stepping & Native Zero-Copy GPU Interop ----

	void set_async_gpu_step(bool enabled) noexcept;
	[[nodiscard]] bool async_gpu_step() const noexcept;
	Result<void> wait_gpu_idle() noexcept;
	[[nodiscard]] void *get_metal_device_unretained() const noexcept;
	Result<void> get_gpu_sync_event(
		void *&out_mtl_shared_event_unretained, uint64_t &out_last_value) const noexcept;
	Result<void> set_gpu_read_fence(void *mtl_shared_event_unretained, uint64_t value) noexcept;
	[[nodiscard]] Result<DomainGpuBufferReport> get_domain_gpu_buffer(
		uint32_t domain_kind, uint32_t handle_index, uint32_t handle_gen, uint32_t channel = 0u) const noexcept;
	static void release_native_gpu_object(void *obj) noexcept;

	// ---- Internal Implementation Handle (opaque to public callers) ----
	struct Impl;

private:
	explicit World(Impl *impl) noexcept;
	~World() noexcept;

	Impl *m_impl = nullptr;
};

} // namespace boil

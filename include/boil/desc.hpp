// Boil Physics Engine — Hermetic Public Ontological Descriptors & Query Types
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/types.hpp>
#include <boil/units.hpp>

#include <cstdint>

namespace boil {

/// Exact interstellar coordinate: 4096 m integer coarse cell + local residual in [-2048, 2048) m.
struct WorldPos {
	int64_t cell_x = 0;
	int64_t cell_y = 0;
	int64_t cell_z = 0;
	double local_x = 0.0;
	double local_y = 0.0;
	double local_z = 0.0;

	[[nodiscard]] static constexpr WorldPos from_meters(double x, double y, double z) noexcept {
		return WorldPos{0, 0, 0, x, y, z};
	}

	[[nodiscard]] static constexpr WorldPos from_vec3d(Vec3d p) noexcept {
		return WorldPos{0, 0, 0, p.x, p.y, p.z};
	}

	[[nodiscard]] static constexpr WorldPos from_cell_local(
		int64_t cx, int64_t cy, int64_t cz, double lx, double ly, double lz) noexcept {
		return WorldPos{cx, cy, cz, lx, ly, lz};
	}
};

struct WorldPose {
	WorldPos position{};
	Quatd rotation = Quatd::identity();
};

struct WorldDesc {
	uint32_t max_bodies = 65536u;
	uint32_t max_contacts = 131072u;
	uint32_t worker_threads = 0u; // 0 = auto Apple Silicon P+E topology
	PowerProfile power_profile = PowerProfile::Balanced;
	bool enable_metal_gpu = true;
	bool gpu_render_active = false;
	const char *metallib_path = nullptr; // optional explicit path to boil.metallib
	Vec3d uniform_gravity = Vec3d{0.0, -units::kGravityEarth, 0.0};
	bool enable_relativity = false;
	double speed_of_light = 299792458.0;
};

struct FrameDesc {
	FrameHandle parent = FrameHandle::invalid();
	WorldPos local_origin{};
	Vec3d local_velocity{};
	Vec3d local_acceleration{};
	Quatd local_orientation = Quatd::identity();
	Vec3d local_angular_velocity{};
	Vec3d local_angular_acceleration{};
};

struct FrameWorldStateReport {
	WorldPos origin{};
	Vec3d velocity{};
	Vec3d acceleration{};
	Quatd orientation = Quatd::identity();
	Vec3d angular_velocity_local{};
	Vec3d angular_acceleration_local{};
};

struct GravitySourceDesc {
	WorldPos center{};
	double mu_gm = 0.0;
	double surface_radius = 0.0;
	double softening = 0.0;
	bool active = true;
	double j2 = 0.0;
	double equatorial_radius = 0.0;
	Vec3d spin_axis = Vec3d{0.0, 1.0, 0.0};
	BodyHandle owner_body = BodyHandle::invalid();
};

struct MaterialDesc {
	float friction_static = 0.5f;
	float friction_kinetic = 0.45f;
	float restitution = 0.0f;
	float density = 1000.0f;
	float hardness = 1.0e5f;
	float compaction = 0.2f;
	float angle_of_repose_rad = 0.55f;
	float drag_coeff = 0.47f;
	float friction_rolling = 0.0f;
	float friction_spin = 0.0f;
};

enum class MotionType : uint8_t {
	Static = 0,
	Kinematic = 1,
	Dynamic = 2,
};

enum class MotionQuality : uint8_t {
	Discrete = 0,
	LinearCast = 1,
};

enum DofMask : uint8_t {
	kDofTx = 1u << 0u,
	kDofTy = 1u << 1u,
	kDofTz = 1u << 2u,
	kDofRx = 1u << 3u,
	kDofRy = 1u << 4u,
	kDofRz = 1u << 5u,
	kDofAll = 0x3Fu,
	kDofPlane2D = kDofTx | kDofTy | kDofRz,
};

struct BodyDesc {
	WorldPos position{};
	Quatd rotation = Quatd::identity();
	Vec3d linear_velocity{};
	Vec3d angular_velocity{};
	ShapeHandle shape = ShapeHandle::invalid();
	FrameHandle frame = FrameHandle::invalid();
	MaterialId material = kDefaultMaterialId;
	CollisionLayer layer = kDefaultLayer;
	CollisionMask collision_mask = kAllLayersMask;
	MotionType motion_type = MotionType::Dynamic;
	MotionQuality motion_quality = MotionQuality::Discrete;
	uint8_t dof_mask = kDofAll;
	float mass = 0.0f; // 0 = auto from shape & material density
	Vec3f inertia_diag = Vec3f{0.0f, 0.0f, 0.0f}; // 0 = auto from shape
	float linear_damping = 0.05f;
	float angular_damping = 0.05f;
	bool start_active = true;
	uint64_t user_data = 0u;
	uint8_t min_velocity_iters = 0u;
	uint8_t min_position_iters = 0u;
	uint8_t min_substeps = 0u;
	Vec3d internal_angular_momentum = Vec3d::zero();
	float initial_surface_temp_k = 293.15f;
	bool can_sleep = true;
	bool is_sensor = false;
	uint32_t collision_group = 0u;
	uint32_t collision_subgroup = 0u;
	uint32_t solid_id = 0u;
	uint32_t part_tag = 0u;
};

enum class JointKind : uint8_t {
	Fixed = 0,
	Point = 1,
	Distance = 2,
	Hinge = 3,
	Slider = 4,
	Cone = 5,
	SwingTwist = 6,
	SixDof = 7,
	Gear = 8,
	RackAndPinion = 9,
	Pulley = 10,
	Path = 11,
};

enum class JointMotorMode : uint8_t {
	Off = 0,
	Velocity = 1,
	Position = 2,
};

struct JointDesc {
	JointKind kind = JointKind::Fixed;
	BodyHandle body_a = BodyHandle::invalid();
	BodyHandle body_b = BodyHandle::invalid(); // invalid() = world anchor
	Vec3f local_pos_a{};
	Vec3f local_pos_b{};
	Vec3f local_axis_a = Vec3f{1.0f, 0.0f, 0.0f};
	Vec3f local_axis_b = Vec3f{1.0f, 0.0f, 0.0f};
	Vec3f local_normal_a = Vec3f{0.0f, 1.0f, 0.0f};
	Vec3f local_normal_b = Vec3f{0.0f, 1.0f, 0.0f};
	Quatf ref_rel_rot = Quatf::identity();
	float min_limit = 0.0f;
	float max_limit = 0.0f;
	float twist_min = -units::kPiF;
	float twist_max = units::kPiF;
	float ratio = 1.0f;
	float frequency_hz = 0.0f;
	float damping_ratio = 0.0f;
	JointMotorMode motor_mode = JointMotorMode::Off;
	float motor_target = 0.0f;
	float motor_kp = 0.0f;
	float motor_kd = 0.0f;
	float motor_max_effort = 1.0e20f;
	float break_force = 1.0e30f;
	float break_torque = 1.0e30f;
	uint8_t dof_locked_mask = 0x3Fu;
	bool has_limits = false;
	// World-space anchor for ground-anchored joints (body_a or body_b invalid)
	WorldPos world_anchor{};
	bool has_world_anchor = false;
	// World-space pulley sheaves (Pulley joint)
	WorldPos fixed_point_a{};
	WorldPos fixed_point_b{};
	bool has_fixed_points = false;
	// Path joint local segment / arc endpoints
	Vec3f path_p0{};
	Vec3f path_p1{};
	bool path_is_arc = false;
	// Optional per-axis SixDof limits (when dof_limited_mask != 0)
	uint8_t dof_limited_mask = 0u;
	float dof_min[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
	float dof_max[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
	// Optional secondary motor (SwingTwist swing / SixDof angular)
	JointMotorMode secondary_motor_mode = JointMotorMode::Off;
	float secondary_motor_target = 0.0f;
	float secondary_motor_kp = 0.0f;
	float secondary_motor_kd = 0.0f;
	float secondary_motor_max_effort = 1.0e20f;
	float fatigue_threshold_n = 0.0f;
	float fatigue_decay_rate = 0.25f;
	float yield_force_n = 0.0f;
	bool collide_connected = false;
};

struct JointReactionReport {
	float linear_impulse = 0.0f;
	float angular_impulse = 0.0f;
	bool broken = false;
	float motor_work_joules = 0.0f;
	float positive_motor_work_joules = 0.0f;
	Vec3f linear_impulse_vec{};
	Vec3f angular_impulse_vec{};
	float peak_substep_impulse = 0.0f;
	float overload_fraction = 0.0f;
	float yield_work_joules = 0.0f;
	bool solved = false;
};

struct CompoundChildDesc {
	ShapeHandle shape = ShapeHandle::invalid();
	Vec3f local_pos{};
	Quatf local_rot = Quatf::identity();
	Vec3f local_scale = Vec3f{1.0f, 1.0f, 1.0f};
};

struct CompoundChildExDesc {
	ShapeHandle shape = ShapeHandle::invalid();
	Vec3f local_pos{};
	Quatf local_rot = Quatf::identity();
	Vec3f local_scale = Vec3f{1.0f, 1.0f, 1.0f};
	MaterialId material_id = kInvalidIndex;
	uint32_t part_tag = 0u;
};

struct SubShapeDecodeReport {
	uint32_t child_index = kInvalidIndex;
	uint32_t part_tag = 0u;
	MaterialId material_id = kInvalidIndex;
};

struct TerrainDesc {
	WorldPos origin{};
	uint32_t width = 0u;
	uint32_t height = 0u;
	Vec3f cell_scale = Vec3f{1.0f, 1.0f, 1.0f};
	const float *initial_heights = nullptr; // width * height, optional (nullptr = flat 0)
	MaterialId material = kDefaultMaterialId;
	bool deformable = true;
	bool attach_sdf_layer = false;
	float sdf_voxel_size = 0.25f;
	float crater_energy_threshold_j = 50.0f;
};

struct CraterReport {
	bool deformed = false;
	float radius = 0.0f;
	float depth = 0.0f;
	double excavated_volume = 0.0;
	double rim_volume = 0.0;
	uint32_t dirty_tiles = 0u;
	uint64_t new_revision = 0u;
};

struct WaterDesc {
	WorldPos origin{};
	float cell_size = 0.5f;
	uint32_t dim_x = 64u;
	uint32_t dim_y = 64u;
	uint32_t dim_z = 64u;
	float surface_y = 0.0f;
	float rest_depth = 8.0f;
	float density = static_cast<float>(units::kWaterDensity);
	float viscosity = 0.01f;
	bool enable_3d_gpu = true;
	bool auto_added_mass = false;
};

struct AtmosphereDesc {
	bool spherical = false;
	WorldPos planet_center{};
	double planet_radius = units::kEarthRadiusMeters;
	double sea_level_y = 0.0;
	double sea_level_density = units::kSeaLevelAirDensity;
	double scale_height = units::kEarthScaleHeight;
	double vacuum_cutoff_altitude = 120'000.0;
	Vec3f ambient_wind{};
	bool enable_3d_wake_grid = false;
	WorldPos wake_origin{};
	float wake_cell_size = 2.0f;
	uint32_t wake_dim = 64u;
	float gust_strength = 0.0f;
	float gust_frequency_hz = 0.15f;
	double gas_constant_r = 287.058;
	double temperature_k = 288.15;
	double adiabatic_index = 1.4;
	double sea_level_pressure = 101325.0;
	uint8_t model = 0u;
	double lapse_rate_k_per_m = 0.0065;
	double tropopause_altitude_m = 11000.0;
	double surface_gravity_m_s2 = units::kGravityEarth;
	bool enable_wake_pressure_projection = false;
	uint32_t wake_jacobi_iterations = 8u;
	bool enable_compressible_bluff_drag = false;
	bool enable_two_way_wake_reaction = false;
	bool enable_air_buoyancy = false;
	float default_magnus_coeff = 0.0f;
};

struct AeroSurfaceDesc {
	BodyHandle body = BodyHandle::invalid();
	Vec3f local_cp{};
	Vec3f local_normal = Vec3f{0.0f, 1.0f, 0.0f};
	Vec3f local_chord = Vec3f{1.0f, 0.0f, 0.0f};
	float area = 1.0f;
	float cl_slope = 6.2831853f;
	float stall_angle_rad = 0.2617994f; // 15 deg
	float cd0 = 0.02f;
	float aspect_ratio = 6.0f;
	float oswald_efficiency = 0.85f;
	float control_deflection_rad = 0.0f;
	float control_effectiveness = 0.6f;
	float cm0 = 0.0f;
	float chord_len = 1.0f;
	float cd_flat_plate = 1.28f;
	float alpha0_rad = 0.0f;
	float cmq = 0.0f;
	bool cl_slope_is_section_2d = false;
	uint32_t downwash_source_surface = kInvalidIndex;
	float downwash_factor = 0.5f;
};

struct CharacterDesc {
	WorldPos position{};
	float half_height = 0.6f;
	float radius = 0.35f;
	float mass = 75.0f;
	float max_slope_rad = 0.8726646f; // 50 deg
	float max_step_height = 0.35f;
	float push_strength = 100.0f;
	CollisionLayer layer = kDefaultLayer;
	CollisionMask collision_mask = kAllLayersMask;
	Vec3f up = Vec3f{0.0f, 1.0f, 0.0f};
	bool apply_gravity = true;
};

enum class CharacterGroundState : uint8_t {
	OnGround = 0,
	OnSteepGround = 1,
	NotSupported = 2,
	InAir = 3,
};

struct CharacterStateReport {
	WorldPos position{};
	Vec3d velocity{};
	Vec3f ground_normal = Vec3f{0.0f, 1.0f, 0.0f};
	CharacterGroundState ground_state = CharacterGroundState::InAir;
	BodyHandle support_body = BodyHandle::invalid();
	bool walked_stairs = false;
	WorldPos ground_point{};
	Vec3d ground_velocity{};
	MaterialId ground_material = kDefaultMaterialId;
	float hardest_impact_speed = 0.0f;
	Vec3f reaction_impulse{};
	bool zero_g = false;
	bool seated = false;
};

struct CharacterFrameDesc {
	BodyHandle ref_body = BodyHandle::invalid();
	Vec3f local_pos{};
	Quatf local_rot = Quatf::identity();
	Vec3f local_vel{};
	bool attached = false;
	bool seated = false;
	bool zero_g = false;
};

enum class VehicleKind : uint8_t {
	Wheeled = 0,
	Tracked = 1,
	Motorcycle = 2,
};

struct WheelDesc {
	Vec3f local_attach{};
	Vec3f suspension_dir = Vec3f{0.0f, -1.0f, 0.0f};
	float min_len = 0.15f;
	float max_len = 0.55f;
	float spring_k = 35000.0f;
	float damper_c = 4500.0f;
	float bump_stop_k = 120000.0f;
	float wheel_radius = 0.35f;
	float wheel_inertia = 1.2f;
	float max_steer_rad = 0.55f;
	float max_brake_torque = 2500.0f;
	float grip_long = 1.2f;
	float grip_lat = 1.2f;
	bool is_driven = true;
	bool is_steerable = false;
	float contact_width = 0.0f;
	bool is_handbraked = true;
	float steer_scale = 1.0f;
};

struct VehicleDesc {
	VehicleKind kind = VehicleKind::Wheeled;
	BodyHandle chassis = BodyHandle::invalid();
	float max_drive_torque = 1800.0f;
	CollisionMask suspension_mask = kAllLayersMask;
	bool enable_ackermann = true;
	float fixed_axle_z_ref = 0.0f;
	bool auto_fixed_axle = true;
	bool enable_abs = false;
	float abs_slip_threshold = 0.22f;
	float bekker_compaction_resistance = 0.0f;
};

struct VehicleInputDesc {
	float throttle = 0.0f;
	float brake = 0.0f;
	float steer = 0.0f;
	float handbrake = 0.0f;
};

struct WheelStateReport {
	bool grounded = false;
	float suspension_len = 0.0f;
	float steer_angle_rad = 0.0f;
	float spin_angle_rad = 0.0f;
	float suspension_force = 0.0f;
	float force_long = 0.0f;
	float force_lat = 0.0f;
};

struct HairDesc {
	WorldPos origin{};
	uint32_t strand_count = 16u;
	uint32_t verts_per_strand = 10u;
	float segment_length = 0.08f;
	float mass_per_vertex = 0.01f;
	float bend_stiffness = 0.25f;
	float damping = 0.04f;
	float spacing = 0.05f;
};

struct SoftMeshDesc {
	float bend_compliance = 1.0e-4f;
	float drag_coeff = 1.0f;
	float linear_damping = 0.05f;
	uint32_t substeps = 2u;
	uint32_t iterations = 4u;
	bool default_tension_only = false;
};

struct SoftPinReaction {
	Vec3d force_n{};
	Vec3d torque_nm{};
	Vec3d impulse_ns{};
	Vec3d angular_impulse_nms{};
	float max_pin_force_n = 0.0f;
	uint32_t active_pin_count = 0u;
	uint32_t taut_pin_count = 0u;
};

struct RagdollDesc {
	WorldPose root_pose{};
	CollisionLayer layer = kDefaultLayer;
	CollisionMask collision_mask = kAllLayersMask;
	bool self_collide = false;
};

struct QueryFilterDesc {
	CollisionMask layer_mask = kAllLayersMask;
	BodyHandle ignore_body = BodyHandle::invalid();
	bool include_static = true;
	bool include_dynamic = true;
	bool include_kinematic = true;
	bool include_sensors = true;
};

struct RayHitReport {
	bool hit = false;
	double distance = 0.0;
	BodyHandle body = BodyHandle::invalid();
	SubShapeId sub_shape = SubShapeId::empty();
	MaterialId material = kDefaultMaterialId;
	WorldPos point{};
	Vec3f normal{};
};

struct WaterSampleReport {
	float surface_y = 0.0f;
	float depth = 0.0f;
	Vec3f velocity{};
	float pressure = 0.0f;
	bool submerged = false;
	float pressure_pa = 101325.0f;
};

struct AirSampleReport {
	double altitude = 0.0;
	float density = 0.0f;
	float pressure = 0.0f;
	float speed_of_sound = 0.0f;
	Vec3f wind_velocity{};
	float temperature_k = 288.15f;
};

struct ContactEventReport {
	BodyHandle body_a = BodyHandle::invalid();
	BodyHandle body_b = BodyHandle::invalid();
	SubShapeId sub_shape_a = SubShapeId::empty();
	SubShapeId sub_shape_b = SubShapeId::empty();
	MaterialId material_a = kDefaultMaterialId;
	MaterialId material_b = kDefaultMaterialId;
	WorldPos world_point{};
	Vec3f world_normal{};
	float normal_impulse = 0.0f;
	float tangent_impulse = 0.0f;
	float dissipated_energy_j = 0.0f;
	float penetration_depth = 0.0f;
	float closing_speed = 0.0f;
	bool is_sensor = false;
	bool is_new = false;
};

struct OverlapHitReport {
	BodyHandle body = BodyHandle::invalid();
	SubShapeId sub_shape = SubShapeId::empty();
	MaterialId material = kDefaultMaterialId;
	WorldPos point{};
	Vec3f normal{};
	float penetration = 0.0f;
};

struct ClosestPointReport {
	bool hit = false;
	double distance = 0.0;
	BodyHandle body = BodyHandle::invalid();
	SubShapeId sub_shape = SubShapeId::empty();
	MaterialId material = kDefaultMaterialId;
	WorldPos point{};
	Vec3f normal{};
};

struct BodyThermalStateReport {
	float surface_temp_k = 293.15f;
	float dynamic_pressure_pa = 0.0f;
	float heat_dose_j_m2 = 0.0f;
	float total_ablated_kg = 0.0f;
};

struct SplitBodyReport {
	BodyHandle child_a = BodyHandle::invalid();
	BodyHandle child_b = BodyHandle::invalid();
};

struct PlumeScourReport {
	bool hit = false;
	bool hit_water = false;
	WorldPos impact_point{};
	float impact_distance_m = 0.0f;
	float impingement_pressure_pa = 0.0f;
	float submerged_depth_m = 0.0f;
	float spray_flux_kg_s = 0.0f;
	float eroded_volume_m3 = 0.0f;
};

struct KeplerElementsReport {
	double semi_major_axis = 0.0;
	double eccentricity = 0.0;
	double inclination_rad = 0.0;
	double periapsis_r = 0.0;
	double apoapsis_r = 0.0;
	double period_s = 0.0;
	double specific_energy = 0.0;
};

struct FrozenCoastReport {
	WorldPos primary_pos{};
	Vec3d primary_vel{};
	Vec3d rel_pos{};
	Vec3d rel_vel{};
	Quatd rotation = Quatd::identity();
	Vec3d angular_velocity{};
};

struct AirBodyParamsDesc {
	float fuselage_bluff_drag_scale = 0.0f;
	float magnus_coeff = 0.0f;
	float buoyancy_volume_m3 = 0.0f;
	bool use_compressible_drag = false;
};

struct AeroSurfaceDiagReport {
	Vec3d force_world{};
	Vec3d lift_world{};
	Vec3d drag_world{};
	float cl = 0.0f;
	float cd = 0.0f;
	float aoa_rad = 0.0f;
	float q_dyn = 0.0f;
	bool valid = false;
};

struct FemSolidDesc {
	float youngs_modulus_pa = 2.0e6f;
	float poissons_ratio = 0.30f;
	float density_kg_m3 = 2700.0f;
	float yield_stress_pa = 0.0f;
	float hardening_modulus = 0.1f;
	float damping = 0.04f;
	float max_plastic_strain = 0.45f;
	uint32_t substeps = 8u;
	bool has_floor = false;
	float floor_y = 0.0f;
	bool pin_min_x = false;
};

struct FemSolidStatsReport {
	uint32_t vertex_count = 0u;
	uint32_t tet_count = 0u;
	float max_plastic_strain = 0.0f;
	float mean_plastic_strain = 0.0f;
	double elastic_energy_j = 0.0;
};

struct EmBodyDesc {
	BodyHandle body = BodyHandle::invalid();
	double charge_c = 0.0;
	Vec3f magnetic_dipole_local{};
	double eddy_conductivity = 0.0;
};

struct EmFieldRegionDesc {
	WorldPos center{};
	double radius_m = 0.0;
	Vec3d electric_e{};
	Vec3d magnetic_b{};
	bool active = true;
};

struct ThermalBodyDesc {
	BodyHandle body = BodyHandle::invalid();
	double heat_capacity_j_k = 5000.0;
	double emissivity = 0.85;
	double absorptivity = 0.85;
	double reflectivity = 0.0;
	double radiative_area_m2 = 1.0;
	double sail_area_m2 = 0.0;
	Vec3f sail_normal_local = Vec3f{0.0f, 1.0f, 0.0f};
	double conductivity_w_k = 0.0;
	double temperature_k = 293.15;
	double skid_heating_fraction = 0.5;
};

struct RadiationStarDesc {
	WorldPos position{};
	double luminosity_w = 3.828e26;
	bool is_directional = false;
	Vec3d direction_unit = Vec3d{1.0, 0.0, 0.0};
	double directional_irradiance_w_m2 = 1361.0;
};

struct SubmergedVolumeReport {
	double total_volume_m3 = 0.0;
	double submerged_volume_m3 = 0.0;
	Vec3d center_of_buoyancy_rel{}; // World-axis offset from shape/body origin (COM)
};

// ---- Zero-Copy GPU Rendering Interop ----

struct GpuDeviceInfoReport {
	char device_name[128] = {};
	uint64_t recommended_max_working_set_bytes = 0u;
	uint32_t max_threads_per_threadgroup = 0u;
	bool unified_memory = false;
	bool supports_metal4 = false;
	bool using_metal4_path = false;
	bool supports_apple9 = false;
	bool library_loaded = false;
};

struct BodyRenderInstance {
	Vec3f position_rel{};
	float param0 = 0.0f;
	Quatf rotation = Quatf::identity();
	Vec3f half_extents{};
	float param1 = 0.0f;
	BodyHandle body = BodyHandle::invalid();
	uint32_t shape_kind = 0u;
	uint32_t material_id = 0u;
	uint64_t user_data = 0u;
	uint8_t motion_type = 0u;
	uint8_t active = 0u;
	uint16_t flags = 0u;
	uint32_t reserved = 0u;
};

struct TerrainGridInfoReport {
	WorldPos origin{};
	Vec3f cell_scale{};
	uint32_t width = 0u;
	uint32_t height = 0u;
	uint64_t revision = 0u;
	bool has_sdf_layer = false;
};

struct WaterGridInfoReport {
	WorldPos origin{};
	float surface_y = 0.0f;
	float shallow_origin_x = 0.0f;
	float shallow_origin_z = 0.0f;
	float cell_size = 0.0f;
	uint32_t dim_x = 0u;
	uint32_t dim_z = 0u;
	uint32_t active_3d_dim_x = 0u;
	uint32_t active_3d_dim_y = 0u;
	uint32_t active_3d_dim_z = 0u;
	bool gpu_3d_ready = false;
};

struct DomainGpuBufferReport {
	void *mtl_buffer_retained = nullptr;
	uint64_t gpu_address = 0u;
	uint64_t byte_length = 0u;
	uint64_t allocation_id = 0u;
	uint32_t active_dim_x = 0u;
	uint32_t active_dim_y = 0u;
	uint32_t active_dim_z = 0u;
	uint32_t alloc_dim_x = 0u;
	uint32_t alloc_dim_y = 0u;
	uint32_t alloc_dim_z = 0u;
	uint32_t element_format = 0u;
	uint32_t channel = 0u;
	bool gpu_ready = false;
};

} // namespace boil

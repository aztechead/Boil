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
	[[nodiscard]] Result<ShapeHandle> create_compound_shape(std::span<const CompoundChildDesc> children) noexcept;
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
	[[nodiscard]] Result<void> set_body_solver_overrides(
		BodyHandle body, uint8_t min_vel_iters, uint8_t min_pos_iters, uint8_t min_substeps = 0u) noexcept;
	[[nodiscard]] Result<void> set_body_internal_angular_momentum(BodyHandle body, Vec3d local_L) noexcept;
	[[nodiscard]] Result<void> set_body_mass_properties_conserving_momentum(
		BodyHandle body, float new_mass, Vec3f new_inertia_diag, Vec3d com_shift_local = Vec3d::zero()) noexcept;
	[[nodiscard]] Result<double> get_body_proper_time(BodyHandle body) const noexcept;
	[[nodiscard]] Result<float> get_body_surface_temp_k(BodyHandle body) const noexcept;
	[[nodiscard]] uint64_t state_hash() const noexcept;

	// ---- Constraints (All 12 Joint Types) ----

	[[nodiscard]] Result<ConstraintHandle> create_joint(const JointDesc &desc) noexcept;
	bool destroy_joint(ConstraintHandle joint) noexcept;
	[[nodiscard]] uint32_t joint_count() const noexcept;
	[[nodiscard]] bool is_joint_broken(ConstraintHandle joint) const noexcept;
	[[nodiscard]] Result<JointReactionReport> get_joint_reaction(ConstraintHandle joint) const noexcept;

	// ---- Deformable Terrain (HeightField + Optional Volumetric SDF) ----

	[[nodiscard]] Result<TerrainHandle> create_terrain(const TerrainDesc &desc) noexcept;
	[[nodiscard]] Result<CraterReport> apply_terrain_crater(
		TerrainHandle terrain, const WorldPos &world_point, float kinetic_energy_j, float footprint_radius) noexcept;
	[[nodiscard]] Result<double> carve_terrain_tunnel(
		TerrainHandle terrain, const WorldPos &start, const WorldPos &end, float radius) noexcept;
	[[nodiscard]] Result<float> sample_terrain_height(TerrainHandle terrain, double world_x, double world_z) const noexcept;
	[[nodiscard]] Result<double> sample_terrain_height(TerrainHandle terrain, const WorldPos &world_pos) const noexcept;
	[[nodiscard]] uint64_t terrain_revision(TerrainHandle terrain) const noexcept;

	// ---- 2-Way Air & Water Fluid Media ----

	[[nodiscard]] Result<FluidHandle> create_water_volume(const WaterDesc &desc) noexcept;
	[[nodiscard]] Result<WaterSampleReport> sample_water(FluidHandle water, const WorldPos &pos) const noexcept;
	Result<void> set_atmosphere(const AtmosphereDesc &desc) noexcept;
	Result<void> set_ambient_wind(Vec3f ambient_wind) noexcept;
	Result<void> add_aero_surface(const AeroSurfaceDesc &surface) noexcept;
	[[nodiscard]] Result<void> set_aero_surface_deflection(uint32_t surface_index, float deflection_rad) noexcept;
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
	Result<void> set_soft_body_velocity(SoftBodyHandle sb, Vec3f velocity) noexcept;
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
	bool destroy_character(CharacterHandle ch) noexcept;

	[[nodiscard]] Result<VehicleHandle> create_vehicle(const VehicleDesc &desc, std::span<const WheelDesc> wheels) noexcept;
	Result<void> set_vehicle_input(VehicleHandle vehicle, const VehicleInputDesc &input) noexcept;
	[[nodiscard]] Result<uint32_t> get_vehicle_wheels(VehicleHandle vehicle, std::span<WheelStateReport> out_states) const noexcept;
	bool destroy_vehicle(VehicleHandle vehicle) noexcept;

	[[nodiscard]] Result<RagdollHandle> create_ragdoll_humanoid_16(const RagdollDesc &desc) noexcept;
	[[nodiscard]] Result<uint32_t> get_ragdoll_bones(RagdollHandle ragdoll, std::span<BodyHandle> out_bodies) const noexcept;
	bool destroy_ragdoll(RagdollHandle ragdoll) noexcept;

	// ---- Lock-Free Interstellar Spatial Queries ----

	[[nodiscard]] RayHitReport ray_cast(
		const WorldPos &origin, Vec3d direction, double max_distance, const QueryFilterDesc &filter = QueryFilterDesc{}) const noexcept;
	[[nodiscard]] uint32_t overlap_sphere(
		const WorldPos &center, double radius, const QueryFilterDesc &filter, std::span<BodyHandle> out_bodies) const noexcept;

	// ---- Internal Implementation Handle (opaque to public callers) ----
	struct Impl;

private:
	explicit World(Impl *impl) noexcept;
	~World() noexcept;

	Impl *m_impl = nullptr;
};

} // namespace boil

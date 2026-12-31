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
	[[nodiscard]] Result<uint32_t> add_gravity_source(const GravitySourceDesc &src) noexcept;
	void clear_gravity_sources() noexcept;
	[[nodiscard]] Vec3d sample_gravity(const WorldPos &pos) const noexcept;

	// ---- Materials & Immutable Geometry Shapes ----

	[[nodiscard]] Result<MaterialId> register_material(const MaterialDesc &desc) noexcept;

	[[nodiscard]] Result<ShapeHandle> create_sphere_shape(float radius) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_box_shape(Vec3f half_extents, float convex_radius = 0.02f) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_capsule_shape(float half_height, float radius) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_cylinder_shape(float half_height, float radius, float convex_radius = 0.02f) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_plane_shape(Vec3f normal, float constant) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_convex_hull_shape(std::span<const Vec3f> points, float convex_radius = 0.02f) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_triangle_mesh_shape(
		std::span<const Vec3f> vertices, std::span<const uint32_t> indices, MaterialId material = kDefaultMaterialId) noexcept;
	[[nodiscard]] Result<ShapeHandle> create_compound_shape(std::span<const CompoundChildDesc> children) noexcept;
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

	// ---- Constraints (All 12 Joint Types) ----

	[[nodiscard]] Result<ConstraintHandle> create_joint(const JointDesc &desc) noexcept;
	bool destroy_joint(ConstraintHandle joint) noexcept;
	[[nodiscard]] uint32_t joint_count() const noexcept;

	// ---- Deformable Terrain (HeightField + Optional Volumetric SDF) ----

	[[nodiscard]] Result<TerrainHandle> create_terrain(const TerrainDesc &desc) noexcept;
	[[nodiscard]] Result<CraterReport> apply_terrain_crater(
		TerrainHandle terrain, const WorldPos &world_point, float kinetic_energy_j, float footprint_radius) noexcept;
	[[nodiscard]] Result<double> carve_terrain_tunnel(
		TerrainHandle terrain, const WorldPos &start, const WorldPos &end, float radius) noexcept;
	[[nodiscard]] Result<float> sample_terrain_height(TerrainHandle terrain, double world_x, double world_z) const noexcept;
	[[nodiscard]] uint64_t terrain_revision(TerrainHandle terrain) const noexcept;

	// ---- 2-Way Air & Water Fluid Media ----

	[[nodiscard]] Result<FluidHandle> create_water_volume(const WaterDesc &desc) noexcept;
	[[nodiscard]] Result<WaterSampleReport> sample_water(FluidHandle water, const WorldPos &pos) const noexcept;
	Result<void> set_atmosphere(const AtmosphereDesc &desc) noexcept;
	Result<void> add_aero_surface(const AeroSurfaceDesc &surface) noexcept;
	[[nodiscard]] AirSampleReport sample_air(const WorldPos &pos) const noexcept;

	// ---- Soft Matter & Parallel Characters ----

	[[nodiscard]] Result<SoftBodyHandle> create_cloth_grid(
		const WorldPos &origin, uint32_t nx, uint32_t nz, float spacing, float total_mass, bool pin_top_corners = true) noexcept;
	[[nodiscard]] Result<uint32_t> soft_body_vertex_count(SoftBodyHandle sb) const noexcept;
	[[nodiscard]] Result<CharacterHandle> create_character(const CharacterDesc &desc) noexcept;
	Result<void> set_character_desired_velocity(CharacterHandle ch, Vec3d velocity) noexcept;
	[[nodiscard]] Result<WorldPos> get_character_position(CharacterHandle ch) const noexcept;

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

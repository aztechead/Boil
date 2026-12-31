// Boil Physics Engine — Layer 6 Internal World Core Aggregate
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/slot_map.hpp"
#include "L0_core/soa_buffer.hpp"
#include "L0_core/telemetry.hpp"
#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L1_substrate/metal_runtime.hpp"
#include "L1_substrate/thermal_governor.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L3_matter/gravity_field.hpp"
#include "L3_matter/material_table.hpp"
#include "L3_matter/reference_frame.hpp"
#include "L3_matter/space_coord.hpp"
#include "L4_spatial/manifold_cache.hpp"
#include "L4_spatial/narrowphase.hpp"
#include "L4_spatial/space_broadphase.hpp"
#include "L4_spatial/spatial_types.hpp"
#include "L5_actors/character/character_controller.hpp"
#include "L5_actors/ragdoll/ragdoll_rig.hpp"
#include "L5_actors/vehicle/vehicle_controller.hpp"
#include "L5_domains/fluid/air_solver.hpp"
#include "L5_domains/fluid/water_solver.hpp"
#include "L5_domains/rigid/constraint_solver.hpp"
#include "L5_domains/rigid/contact_solver.hpp"
#include "L5_domains/rigid/large_island_splitter.hpp"
#include "L5_domains/soft/hair_sim.hpp"
#include "L5_domains/soft/soft_body.hpp"
#include "L5_domains/terrain/deformable_terrain.hpp"
#include "L6_world/persistent_islands.hpp"

#include <boil/desc.hpp>
#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>
#include <boil/units.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace boil::world {

struct TerrainEntry {
	ShapeHandle shape = ShapeHandle::invalid();
	ShapeHandle sdf_shape = ShapeHandle::invalid();
	BodyHandle body = BodyHandle::invalid();
	BodyHandle sdf_body = BodyHandle::invalid();
	uint32_t hf_payload = kInvalidIndex;
	uint32_t sdf_payload = kInvalidIndex;
	matter::SpacePos origin = matter::SpacePos::origin();
	MaterialId material = kDefaultMaterialId;
	bool deformable = true;
	terrain::CraterParams params{};
	terrain::DeformableTerrain terrain{};
};

struct JointMeta {
	ConstraintHandle handle = ConstraintHandle::invalid();
	BodyHandle body_a = BodyHandle::invalid();
	BodyHandle body_b = BodyHandle::invalid();
	matter::SpacePos world_anchor = matter::SpacePos::origin();
	bool has_world_anchor = false;
	matter::SpacePos fixed_point_a = matter::SpacePos::origin();
	matter::SpacePos fixed_point_b = matter::SpacePos::origin();
	bool has_fixed_points = false;
};

struct AeroSurfaceMeta {
	uint32_t index = kInvalidIndex;
	BodyHandle body = BodyHandle::invalid();
};

struct FrameBodyAttach {
	BodyHandle body = BodyHandle::invalid();
	FrameHandle frame = FrameHandle::invalid();
	matter::SpacePos local_pos = matter::SpacePos::origin();
	math::DQuat local_rot = math::DQuat::identity();
};

struct RagdollEntry {
	actors::RagdollRig rig{};
	core::AlignedBuffer<ConstraintHandle> joints;
};

struct IslandScratch {
	std::vector<matter::LocalSolverBody> local_bodies;
	std::vector<math::SimdVec3> init_pos;
	std::vector<math::SimdQuat> init_rot;
	std::vector<math::SimdVec3> pos_deltas;
	std::vector<spatial::ContactManifold> local_manifolds;
	std::vector<rigid::CompiledContactConstraint> compiled_contacts;
	std::vector<rigid::ConstraintEntry> local_constraints;
	std::vector<uint32_t> global_constraint_idx;
	std::vector<uint32_t> slot_hash_keys;
	std::vector<uint32_t> slot_hash_vals;
	uint32_t slot_hash_mask = 0u;
	std::vector<matter::ImpactEvent> impacts;
	rigid::ContactSolver solver;
	rigid::LargeIslandSplitter splitter;
};

struct WorldCore {
	explicit WorldCore(const substrate::JobSchedulerConfig &sched_cfg) noexcept
		: scheduler(sched_cfg) {}

	WorldCore(const WorldCore &) = delete;
	WorldCore &operator=(const WorldCore &) = delete;
	WorldCore(WorldCore &&) = delete;
	WorldCore &operator=(WorldCore &&) = delete;

	substrate::ThermalGovernor thermal;
	substrate::JobScheduler scheduler;
	gpu::MetalRuntime *metal = nullptr;
	char metallib_path[512] = {};
	bool has_metallib_path = false;
	PowerProfile power_profile = PowerProfile::Balanced;
	bool enable_metal_gpu = true;
	bool gpu_render_active = false;
	bool enable_relativity = false;
	double speed_of_light = units::kSpeedOfLight;

	geom::ShapeStore shapes;
	matter::MaterialTable materials;
	matter::ReferenceFrameTree frames;
	matter::GravityField gravity;
	matter::BodyStore bodies;

	spatial::SpaceBroadphase broadphase;
	spatial::ManifoldCache manifold_cache;
	spatial::Narrowphase narrowphase;

	rigid::ConstraintBank constraints;
	core::AlignedBuffer<JointMeta> joint_meta;

	core::SlotMap<TerrainHandle, TerrainEntry> terrains;
	core::SlotMap<FluidHandle, fluid::WaterSolver> waters;
	fluid::AirSolver air;
	bool has_atmosphere = false;
	bool user_wrenches_snapshotted = false;
	core::AlignedBuffer<AeroSurfaceMeta> aero_meta;
	core::SlotMap<SoftBodyHandle, soft::SoftBodySim> soft_bodies;
	core::SlotMap<HairHandle, soft::HairSim> hairs;
	actors::CharacterSystem characters;
	core::SlotMap<VehicleHandle, actors::VehicleController> vehicles;
	core::SlotMap<RagdollHandle, RagdollEntry> ragdolls;
	core::AlignedBuffer<FrameBodyAttach> frame_attachments;

	IslandBuilder islands;
	IslandBuildConfig island_config{};

	// Reusable per-step scratch buffers (zero steady-state allocations)
	core::AlignedBuffer<spatial::SpaceBounds> scratch_bounds;
	core::AlignedBuffer<spatial::BroadPhasePair> scratch_pairs;
	core::AlignedBuffer<spatial::ContactManifold> scratch_manifolds;
	spatial::NarrowphaseScratch scratch_np;
	core::AlignedBuffer<matter::ConstraintEdge> scratch_edges;
	core::AlignedBuffer<uint32_t> scratch_ground_joints;
	core::AlignedBuffer<uint32_t> scratch_large_islands;
	core::AlignedBuffer<uint32_t> scratch_small_islands;
	core::AlignedBuffer<math::SimdDVec3> scratch_pos_deltas;
	core::AlignedBuffer<uint8_t> scratch_has_pos_delta;
	core::AlignedBuffer<uint8_t> scratch_ccd_handled;
	core::AlignedBuffer<uint32_t> scratch_ccd_slots;
	core::AlignedBuffer<uint32_t> scratch_ccd_candidates;
	core::AlignedBuffer<spatial::CcdHit> scratch_ccd_hits;
	core::AlignedBuffer<math::SimdDVec3> scratch_ccd_swept_vels;
	core::AlignedBuffer<matter::ImpactEvent> scratch_ccd_impacts;
	core::AlignedBuffer<matter::FluidWrench, 16> scratch_wrenches;
	core::AlignedBuffer<matter::DirtyTerrainRegion> scratch_dirty_terrain;
	core::AlignedBuffer<ConstraintHandle> scratch_broken_joints;
	core::AlignedBuffer<math::SimdDVec3> scratch_user_forces;
	core::AlignedBuffer<math::SimdDVec3> scratch_user_torques;
	core::AlignedBuffer<math::SimdDVec3> scratch_verlet_grav;
	core::AlignedBuffer<math::DQuat> scratch_prev_rot;
	core::AlignedBuffer<float> scratch_submerged;
	core::AlignedBuffer<uint32_t> scratch_wake_queue;
	core::AlignedBuffer<uint8_t> scratch_free_body_flags;
	core::AlignedBuffer<uint8_t> scratch_ground_joint_flags;
	std::vector<matter::ImpactEvent> scratch_impacts;
	std::vector<IslandScratch> scratch_island_work;

	core::StepTelemetryRecorder telemetry;
	uint64_t step_count = 0u;
};

// ---- Pure Value Conversions ----

[[nodiscard]] inline matter::SpacePos to_space_pos(const WorldPos &p) noexcept {
	return matter::SpacePos::from_cell_and_local(
		p.cell_x, p.cell_y, p.cell_z, p.local_x, p.local_y, p.local_z);
}

[[nodiscard]] inline WorldPos to_world_pos(const matter::SpacePos &p) noexcept {
	return WorldPos::from_cell_local(p.cx, p.cy, p.cz, p.lx, p.ly, p.lz);
}

[[nodiscard]] inline math::SimdVec3 to_vec3(Vec3f v) noexcept {
	return math::SimdVec3(v.x, v.y, v.z);
}

[[nodiscard]] inline Vec3f to_vec3f(math::SimdVec3 v) noexcept {
	return Vec3f{v.x(), v.y(), v.z()};
}

[[nodiscard]] inline math::SimdDVec3 to_dvec3(Vec3d v) noexcept {
	return math::SimdDVec3(v.x, v.y, v.z);
}

[[nodiscard]] inline Vec3d to_vec3d(math::SimdDVec3 v) noexcept {
	return Vec3d{v.x(), v.y(), v.z()};
}

[[nodiscard]] inline math::SimdQuat to_quat(Quatf q) noexcept {
	return math::SimdQuat(q.x, q.y, q.z, q.w);
}

[[nodiscard]] inline math::DQuat to_dquat(Quatd q) noexcept {
	return math::DQuat(q.x, q.y, q.z, q.w);
}

[[nodiscard]] inline Quatd to_quatd(const math::DQuat &q) noexcept {
	return Quatd{q.x(), q.y(), q.z(), q.w()};
}

[[nodiscard]] inline substrate::PowerMode to_power_mode(PowerProfile p) noexcept {
	return static_cast<substrate::PowerMode>(static_cast<uint8_t>(p));
}

[[nodiscard]] inline ThermalState to_thermal_state(substrate::ThermalLevel l) noexcept {
	return static_cast<ThermalState>(static_cast<uint8_t>(l));
}

[[nodiscard]] inline spatial::QueryFilter to_query_filter(const QueryFilterDesc &f) noexcept {
	return spatial::QueryFilter{
		f.layer_mask, f.ignore_body, f.include_static, f.include_dynamic, f.include_kinematic};
}

// ---- WorldCore Lifecycle & Domain Operations ----

[[nodiscard]] Result<WorldCore *> create_world_core(const WorldDesc &desc) noexcept;
void destroy_world_core(WorldCore *core) noexcept;

[[nodiscard]] bool is_body_shape_unbounded(const WorldCore &core, uint32_t slot) noexcept;
void wake_dynamic_in_bounds(WorldCore &core, const spatial::SpaceBounds &bounds, double pad = 0.05) noexcept;
void rebind_terrain_entry(WorldCore &core, TerrainHandle handle, TerrainEntry &entry) noexcept;
[[nodiscard]] spatial::SpaceBounds compute_body_space_bounds(const WorldCore &core, uint32_t slot) noexcept;
void sync_single_body_bounds(WorldCore &core, uint32_t slot) noexcept;
void sync_active_body_bounds(WorldCore &core) noexcept;
void sync_all_body_bounds(WorldCore &core) noexcept;

[[nodiscard]] Result<FrameHandle> core_create_frame(WorldCore &core, const FrameDesc &desc) noexcept;
Result<void> core_destroy_frame(WorldCore &core, FrameHandle frame) noexcept;
[[nodiscard]] Result<FrameWorldStateReport> core_get_frame_world_state(const WorldCore &core, FrameHandle frame) noexcept;
Result<void> core_set_frame_kinematics(
	WorldCore &core, FrameHandle frame, Vec3d vel, Vec3d acc, Vec3d omega, Vec3d alpha) noexcept;
[[nodiscard]] Result<uint32_t> core_add_gravity_source(WorldCore &core, const GravitySourceDesc &src) noexcept;
[[nodiscard]] Result<MaterialId> core_register_material(WorldCore &core, const MaterialDesc &desc) noexcept;

[[nodiscard]] Result<ShapeHandle> core_create_tapered_capsule(
	WorldCore &core, float half_height, float top_radius, float bottom_radius) noexcept;
[[nodiscard]] Result<ShapeHandle> core_create_tapered_cylinder(
	WorldCore &core, float half_height, float top_radius, float bottom_radius, float convex_radius) noexcept;
[[nodiscard]] Result<ShapeHandle> core_create_convex_hull(
	WorldCore &core, std::span<const Vec3f> points, float convex_radius) noexcept;
[[nodiscard]] Result<ShapeHandle> core_create_triangle_mesh(
	WorldCore &core, std::span<const Vec3f> vertices, std::span<const uint32_t> indices, MaterialId material) noexcept;
[[nodiscard]] Result<ShapeHandle> core_create_compound(
	WorldCore &core, std::span<const CompoundChildDesc> children) noexcept;
[[nodiscard]] Result<ShapeHandle> core_create_scaled_shape(WorldCore &core, ShapeHandle child, Vec3f scale) noexcept;
[[nodiscard]] Result<ShapeHandle> core_create_transformed_shape(
	WorldCore &core, ShapeHandle child, Vec3f local_pos, Quatf local_rot) noexcept;
[[nodiscard]] Result<ShapeHandle> core_create_offset_com_shape(
	WorldCore &core, ShapeHandle child, Vec3f com_offset) noexcept;
bool core_destroy_shape(WorldCore &core, ShapeHandle shape) noexcept;

[[nodiscard]] Result<BodyHandle> core_create_body(WorldCore &core, const BodyDesc &desc) noexcept;
[[nodiscard]] Result<void> core_create_bodies_batch(
	WorldCore &core, std::span<const BodyDesc> descs, std::span<BodyHandle> out_handles) noexcept;
bool core_destroy_body(WorldCore &core, BodyHandle handle) noexcept;
[[nodiscard]] Result<void> core_set_body_pose(
	WorldCore &core, BodyHandle body, const WorldPose &pose, bool activate) noexcept;
[[nodiscard]] Result<void> core_set_body_velocity(
	WorldCore &core, BodyHandle body, Vec3d linear, Vec3d angular, bool activate) noexcept;

[[nodiscard]] Result<ConstraintHandle> core_create_joint(WorldCore &core, const JointDesc &desc) noexcept;
bool core_destroy_joint(WorldCore &core, ConstraintHandle joint) noexcept;
[[nodiscard]] bool core_is_joint_broken(const WorldCore &core, ConstraintHandle joint) noexcept;
[[nodiscard]] Result<JointReactionReport> core_get_joint_reaction(const WorldCore &core, ConstraintHandle joint) noexcept;

[[nodiscard]] Result<TerrainHandle> core_create_terrain(WorldCore &core, const TerrainDesc &desc) noexcept;
[[nodiscard]] Result<CraterReport> core_apply_terrain_crater(
	WorldCore &core, TerrainHandle terrain, const WorldPos &world_point, float kinetic_energy_j, float footprint_radius) noexcept;
[[nodiscard]] Result<double> core_carve_terrain_tunnel(
	WorldCore &core, TerrainHandle terrain, const WorldPos &start, const WorldPos &end, float radius) noexcept;
[[nodiscard]] Result<float> core_sample_terrain_height(
	const WorldCore &core, TerrainHandle terrain, double world_x, double world_z) noexcept;
[[nodiscard]] Result<double> core_sample_terrain_height_pos(
	const WorldCore &core, TerrainHandle terrain, const WorldPos &world_pos) noexcept;

[[nodiscard]] Result<FluidHandle> core_create_water_volume(WorldCore &core, const WaterDesc &desc) noexcept;
[[nodiscard]] Result<void> core_set_atmosphere(WorldCore &core, const AtmosphereDesc &desc) noexcept;
[[nodiscard]] Result<void> core_set_ambient_wind(WorldCore &core, Vec3f ambient_wind) noexcept;
[[nodiscard]] Result<void> core_add_aero_surface(WorldCore &core, const AeroSurfaceDesc &surface) noexcept;

[[nodiscard]] Result<SoftBodyHandle> core_create_cloth_grid(
	WorldCore &core, const WorldPos &origin, uint32_t nx, uint32_t nz, float spacing, float total_mass,
	bool pin_top_corners, bool horizontal_xz = false) noexcept;
[[nodiscard]] Result<void> core_set_soft_body_floor(WorldCore &core, SoftBodyHandle sb, bool enabled, float floor_y) noexcept;
[[nodiscard]] Result<void> core_pin_soft_body_vertex(
	WorldCore &core, SoftBodyHandle sb, uint32_t vertex, BodyHandle body, Vec3f local_anchor, float compliance) noexcept;
[[nodiscard]] Result<void> core_tether_soft_body_vertex(
	WorldCore &core, SoftBodyHandle sb, uint32_t vertex, BodyHandle body, Vec3f local_anchor,
	float rest_length, float compliance, bool tension_only) noexcept;
[[nodiscard]] Result<void> core_set_soft_body_params(
	WorldCore &core, SoftBodyHandle sb, float bend_compliance, float stretch_compliance,
	float drag_coeff, float linear_damping, uint32_t substeps, uint32_t iterations) noexcept;
[[nodiscard]] Result<void> core_set_soft_body_velocity(WorldCore &core, SoftBodyHandle sb, Vec3f velocity) noexcept;
[[nodiscard]] Result<WorldPos> core_get_soft_body_origin(const WorldCore &core, SoftBodyHandle sb) noexcept;
[[nodiscard]] Result<uint32_t> core_get_soft_body_vertices(
	const WorldCore &core, SoftBodyHandle sb, std::span<Vec3f> out_local_pos) noexcept;
[[nodiscard]] Result<void> core_apply_soft_body_impulse(
	WorldCore &core, SoftBodyHandle sb, uint32_t vertex, Vec3f impulse) noexcept;
bool core_destroy_soft_body(WorldCore &core, SoftBodyHandle sb) noexcept;

[[nodiscard]] Result<HairHandle> core_create_hair(WorldCore &core, const HairDesc &desc) noexcept;
[[nodiscard]] Result<void> core_set_hair_head_collider(
	WorldCore &core, HairHandle hair, Vec3f local_center, float radius) noexcept;
[[nodiscard]] Result<uint32_t> core_get_hair_vertices(
	const WorldCore &core, HairHandle hair, std::span<Vec3f> out_local_pos) noexcept;
bool core_destroy_hair(WorldCore &core, HairHandle hair) noexcept;

[[nodiscard]] Result<CharacterHandle> core_create_character(WorldCore &core, const CharacterDesc &desc) noexcept;
[[nodiscard]] Result<void> core_set_character_horizontal_velocity(
	WorldCore &core, CharacterHandle ch, Vec3d velocity) noexcept;
[[nodiscard]] Result<void> core_jump_character(WorldCore &core, CharacterHandle ch, double jump_speed) noexcept;
[[nodiscard]] Result<CharacterStateReport> core_get_character_state(const WorldCore &core, CharacterHandle ch) noexcept;
bool core_destroy_character(WorldCore &core, CharacterHandle ch) noexcept;

[[nodiscard]] Result<VehicleHandle> core_create_vehicle(
	WorldCore &core, const VehicleDesc &desc, std::span<const WheelDesc> wheels) noexcept;
[[nodiscard]] Result<void> core_set_vehicle_input(
	WorldCore &core, VehicleHandle vehicle, const VehicleInputDesc &input) noexcept;
[[nodiscard]] Result<uint32_t> core_get_vehicle_wheels(
	const WorldCore &core, VehicleHandle vehicle, std::span<WheelStateReport> out_states) noexcept;
bool core_destroy_vehicle(WorldCore &core, VehicleHandle vehicle) noexcept;

[[nodiscard]] Result<RagdollHandle> core_create_ragdoll_humanoid_16(
	WorldCore &core, const RagdollDesc &desc) noexcept;
[[nodiscard]] Result<uint32_t> core_get_ragdoll_bones(
	const WorldCore &core, RagdollHandle ragdoll, std::span<BodyHandle> out_bodies) noexcept;
bool core_destroy_ragdoll(WorldCore &core, RagdollHandle ragdoll) noexcept;

[[nodiscard]] RayHitReport core_ray_cast(
	const WorldCore &core, const WorldPos &origin, Vec3d direction, double max_distance, const QueryFilterDesc &filter) noexcept;
[[nodiscard]] uint32_t core_overlap_sphere(
	const WorldCore &core, const WorldPos &center, double radius, const QueryFilterDesc &filter, std::span<BodyHandle> out_bodies) noexcept;

// ---- Generational Primitive World Extensions (world_ext_ops.cpp) ----

void integrate_rotation_with_rotor(
	math::DQuat &io_rot,
	math::SimdDVec3 &io_omega,
	const math::SimdVec3 &inv_inertia_diag,
	uint8_t dof_mask,
	double dt_sub,
	const math::SimdDVec3 &internal_ang_mom_local) noexcept;

[[nodiscard]] Result<void> core_set_compound_child_enabled(
	WorldCore &core, ShapeHandle compound, uint32_t child_index, bool enabled) noexcept;
[[nodiscard]] Result<void> core_set_body_solver_overrides(
	WorldCore &core, BodyHandle body, uint8_t min_vel_iters, uint8_t min_pos_iters, uint8_t min_substeps) noexcept;
[[nodiscard]] Result<void> core_set_body_internal_angular_momentum(
	WorldCore &core, BodyHandle body, Vec3d local_L) noexcept;
[[nodiscard]] Result<void> core_set_body_mass_properties_conserving_momentum(
	WorldCore &core, BodyHandle body, float new_mass, Vec3f new_inertia_diag, Vec3d com_shift_local) noexcept;
[[nodiscard]] Result<double> core_get_body_proper_time(const WorldCore &core, BodyHandle body) noexcept;
[[nodiscard]] Result<float> core_get_body_surface_temp_k(const WorldCore &core, BodyHandle body) noexcept;
[[nodiscard]] Result<void> core_set_aero_surface_deflection(
	WorldCore &core, uint32_t surface_index, float deflection_rad) noexcept;
[[nodiscard]] Result<uint32_t> core_add_hydro_surface(
	WorldCore &core, FluidHandle water, const AeroSurfaceDesc &surface) noexcept;
[[nodiscard]] Result<void> core_set_hydro_surface_deflection(
	WorldCore &core, FluidHandle water, uint32_t surface_index, float deflection_rad) noexcept;
[[nodiscard]] Result<void> core_set_body_buoyancy_params(
	WorldCore &core, FluidHandle water, BodyHandle body, float displaced_volume_m3, float ballast_mass_kg,
	Vec3f cob_offset_local, Vec3f added_mass_diag) noexcept;
[[nodiscard]] uint64_t core_world_state_hash(const WorldCore &core) noexcept;

} // namespace boil::world

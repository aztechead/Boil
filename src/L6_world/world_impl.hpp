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
#include "L3_matter/collision_group_filter.hpp"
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
#include "L5_domains/fields/em_solver.hpp"
#include "L5_domains/fields/thermal_radiation.hpp"
#include "L5_domains/fluid/air_solver.hpp"
#include "L5_domains/fluid/water_solver.hpp"
#include "L5_domains/rigid/constraint_solver.hpp"
#include "L5_domains/rigid/contact_solver.hpp"
#include "L5_domains/rigid/large_island_splitter.hpp"
#include "L5_domains/soft/fem_solid.hpp"
#include "L5_domains/soft/hair_sim.hpp"
#include "L5_domains/soft/soft_body.hpp"
#include "L2_geometry/spherical_terrain.hpp"
#include "L5_domains/terrain/crater_batch.hpp"
#include "L5_domains/terrain/deformable_terrain.hpp"
#include "L5_domains/terrain/soil_and_scour.hpp"
#include "L6_world/ejecta_pool.hpp"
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

struct FemSurfaceCacheStore;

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
	terrain::TerrainEditLog edit_log{};
};

struct SphericalTerrainEntry {
	ShapeHandle shape = ShapeHandle::invalid();
	BodyHandle body = BodyHandle::invalid();
	uint32_t payload_index = kInvalidIndex;
	matter::SpacePos center = matter::SpacePos::origin();
	double radius_m = units::kEarthRadiusMeters;
	MaterialId material = kDefaultMaterialId;
	uint64_t revision = 0u;
};

inline constexpr uint32_t kSphericalTerrainGenBit = 0x8000'0000u;

[[nodiscard]] inline TerrainHandle tag_spherical_terrain(TerrainHandle raw) noexcept {
	return raw.is_valid() ? TerrainHandle{raw.index, raw.generation | kSphericalTerrainGenBit} : raw;
}
[[nodiscard]] inline TerrainHandle untag_spherical_terrain(TerrainHandle tagged) noexcept {
	if (!tagged.is_valid() || (tagged.generation & kSphericalTerrainGenBit) == 0u) return TerrainHandle::invalid();
	return TerrainHandle{tagged.index, tagged.generation & ~kSphericalTerrainGenBit};
}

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
	std::vector<uint32_t> slot_to_local;
	std::vector<uint32_t> slot_to_local_gen;
	uint32_t slot_gen_cur = 0u;
	bool use_direct_slot_map = false;
	std::vector<matter::ImpactEvent> impacts;
	core::AlignedBuffer<rigid::SolvedContactRecord> solved_contacts;
	matter::SpacePos island_origin = matter::SpacePos::origin();
	bool contacts_from_solver_scratch = false;
	rigid::ContactSolver solver;
	rigid::LargeIslandSplitter splitter;
};

struct WorldCore {
	explicit WorldCore(const substrate::JobSchedulerConfig &sched_cfg) noexcept
		: scheduler(sched_cfg) {
		broadphase.set_collision_group_filter(&collision_group_filter);
	}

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
	bool async_gpu_step = false;
	uint64_t last_gpu_sync_value = 0u;
	bool gpu_render_active = false;
	bool step_allow_all_cores = false;
	bool enable_relativity = false;
	double speed_of_light = units::kSpeedOfLight;

	geom::ShapeStore shapes;
	matter::MaterialTable materials;
	matter::ReferenceFrameTree frames;
	matter::GravityField gravity;
	matter::BodyStore bodies;
	matter::CollisionGroupFilter collision_group_filter;

	spatial::SpaceBroadphase broadphase;
	spatial::ManifoldCache manifold_cache;
	spatial::Narrowphase narrowphase;

	rigid::ConstraintBank constraints;
	core::AlignedBuffer<JointMeta> joint_meta;

	core::SlotMap<TerrainHandle, TerrainEntry> terrains;
	core::SlotMap<TerrainHandle, SphericalTerrainEntry> spherical_terrains;
	core::AlignedBuffer<matter::ContactEvent> contact_events;
	core::AlignedBuffer<uint32_t> scratch_contact_prefix;
	bool deferred_contact_events_pending = false;
	uint32_t deferred_island_count = 0u;
	core::SlotMap<FluidHandle, fluid::WaterSolver> waters;
	fluid::AirSolver air;
	bool has_atmosphere = false;
	bool user_wrenches_snapshotted = false;
	core::AlignedBuffer<AeroSurfaceMeta> aero_meta;
	core::SlotMap<SoftBodyHandle, soft::SoftBodySim> soft_bodies;
	core::SlotMap<FemSolidHandle, soft::FemSolidSim> fem_solids;
	core::SlotMap<HairHandle, soft::HairSim> hairs;
	actors::CharacterSystem characters;
	core::SlotMap<VehicleHandle, actors::VehicleController> vehicles;
	core::SlotMap<RagdollHandle, RagdollEntry> ragdolls;
	uint32_t next_ragdoll_collision_group = actors::RagdollRig::kReservedRagdollGroupBase;
	FemSurfaceCacheStore *fem_cache = nullptr;
	core::AlignedBuffer<FrameBodyAttach> frame_attachments;
	fields::EmSolver em;
	fields::ThermalRadiationSolver thermal_rad;
	core::AlignedBuffer<fields::RadiationStarDesc, BOIL_SIMD_ALIGN> thermal_stars;
	EjectaRingPool ejecta_pool;
	terrain::CraterBatchScratch scratch_crater_batch;
	core::AlignedBuffer<terrain::PreparedCraterOp> pending_crater_ops;
	uint32_t auto_ejecta_count = 0u;

	IslandBuilder islands;
	IslandBuildConfig island_config{};

	// Reusable per-step scratch buffers (zero steady-state allocations)
	core::AlignedBuffer<spatial::SpaceBounds> scratch_bounds;
	core::AlignedBuffer<spatial::BroadPhasePair> scratch_pairs;
	core::AlignedBuffer<spatial::ContactManifold> scratch_manifolds;
	core::AlignedBuffer<IslandContactKey, 64u> scratch_contact_keys;
	spatial::NarrowphaseScratch scratch_np;
	core::AlignedBuffer<matter::ConstraintEdge> scratch_edges;
	core::AlignedBuffer<uint32_t> scratch_ground_joints;
	core::AlignedBuffer<uint32_t> scratch_large_islands;
	core::AlignedBuffer<uint32_t> scratch_small_islands;
	core::AlignedBuffer<math::SimdDVec3> scratch_pos_deltas;
	core::AlignedBuffer<uint8_t> scratch_has_pos_delta;
	core::AlignedBuffer<uint8_t> scratch_rot_dirty;
	uint8_t pos_delta_gen_cur = 0u;
	core::AlignedBuffer<uint8_t> scratch_ccd_handled;
	core::AlignedBuffer<uint32_t> scratch_ccd_slots;
	core::AlignedBuffer<uint32_t> scratch_ccd_candidates;
	core::AlignedBuffer<spatial::CcdHit> scratch_ccd_hits;
	core::AlignedBuffer<math::SimdDVec3> scratch_ccd_swept_vels;
	core::AlignedBuffer<matter::ImpactEvent> scratch_ccd_impacts;
	struct CcdFastEntry {
		uint32_t slot = kInvalidIndex;
		double d_x = 0.0, d_y = 0.0, d_z = 0.0;
		double bound_r = 0.0;
		bool unbounded = false;
		spatial::SpaceBounds swept = spatial::SpaceBounds::empty();
	};
	struct alignas(32) CcdFastHot {
		float cx = 0.0f, cy = 0.0f, cz = 0.0f, r_eff = 0.0f;
		float dx = 0.0f, dy = 0.0f, dz = 0.0f;
		uint32_t slot = kInvalidIndex;
	};
	static_assert(sizeof(CcdFastHot) == 32u, "CcdFastHot must be exactly 32 bytes");
	struct alignas(32) CellFastHot {
		float cx = 0.0f, cy = 0.0f, cz = 0.0f, r_eff = 0.0f;
		float dx = 0.0f, dy = 0.0f, dz = 0.0f;
		uint32_t fi = kInvalidIndex;
	};
	static_assert(sizeof(CellFastHot) == 32u, "CellFastHot must be exactly 32 bytes (4 per 128B line)");
	struct CcdVoxelExt {
		float ex = 0.0f, ey = 0.0f, ez = 0.0f, pad = 0.0f;
	};
	struct CcdGridPair {
		uint32_t cell = 0u;
		uint32_t fi = 0u;
	};
	static constexpr uint32_t kCcdGridMaxChunks = 64u;
	static constexpr uint32_t kCcdGridMaxBuckets = 32u;
	struct alignas(128) CcdGridCoarseRow {
		uint32_t counts[kCcdGridMaxBuckets] = {};
	};
	geom::Bvh4Tree scratch_ccd_bvh;
	geom::Bvh4BuildScratch scratch_ccd_bvh_scratch;
	core::AlignedBuffer<geom::LocalBounds> scratch_ccd_bvh_bounds;
	core::AlignedBuffer<CcdFastEntry> scratch_ccd_local_fast;
	core::AlignedBuffer<CcdFastEntry> scratch_ccd_far_fast;
	core::AlignedBuffer<CcdFastHot, 32> scratch_ccd_hot;
	core::AlignedBuffer<CcdVoxelExt, 16> scratch_ccd_vox_ext;
	core::AlignedBuffer<uint32_t> scratch_ccd_grid_offsets;
	core::AlignedBuffer<CellFastHot, 128> scratch_ccd_grid_cell_hot;
	core::AlignedBuffer<uint32_t> scratch_ccd_grid_overflow;
	core::AlignedBuffer<CcdGridPair> scratch_ccd_grid_chunk_pairs[kCcdGridMaxChunks];
	core::AlignedBuffer<uint32_t> scratch_ccd_grid_chunk_overflow[kCcdGridMaxChunks];
	core::AlignedBuffer<CcdGridPair> scratch_ccd_grid_coarse_pairs;
	core::AlignedBuffer<uint32_t> scratch_ccd_grid_serial_cursor;
	core::AlignedBuffer<CcdGridCoarseRow, 128> scratch_ccd_grid_coarse_counts;
	core::AlignedBuffer<CcdGridCoarseRow, 128> scratch_ccd_grid_coarse_dst;
	core::AlignedBuffer<double> scratch_ccd_hit_tois;
	core::AlignedBuffer<uint32_t> scratch_ccd_hit_order;
	core::AlignedBuffer<uint8_t> scratch_ccd_in_fast;
	struct CcdMovedEntry {
		uint32_t slot = kInvalidIndex;
		uint32_t ver = 0u;
		float cx = 0.0f, cy = 0.0f, cz = 0.0f, dx = 0.0f, dy = 0.0f, dz = 0.0f, r = 0.0f, mc = 0.0f;
		float vx_eff = 0.0f, vy_eff = 0.0f, vz_eff = 0.0f, t_cur = 0.0f;
		bool has_hot = false;
		geom::LocalBounds lb = geom::LocalBounds::empty();
		spatial::SpaceBounds swept = spatial::SpaceBounds::empty();
	};
	struct CcdMovedNode { uint32_t entry = 0u, next = kInvalidIndex; };
	struct CcdBlockNormals { float n[4][3] = {}; uint8_t count = 0u; uint8_t write_idx = 0u; };
	struct CcdWaveEvent {
		uint32_t idx_a = kInvalidIndex, slot_a = kInvalidIndex, slot_b = kInvalidIndex;
		double t_global = 1.0, t_start = 0.0;
		spatial::CcdHit hit{};
		math::SimdDVec3 v_a = math::SimdDVec3::zero(), v_b = math::SimdDVec3::zero();
		uint8_t b_dyn = 0u, b_valid = 0u, wake_b = 0u, a_frame_kin = 0u;
		uint8_t a_moved = 0u, b_moved = 0u, a_stop = 0u, b_stop = 0u;
		uint32_t promote_b_slot = kInvalidIndex;
		CcdMovedEntry moved_a{}, moved_b{};
		matter::ImpactEvent impact{};
		uint8_t has_impact = 0u;
	};
	core::AlignedBuffer<CcdMovedEntry> scratch_ccd_moved;
	core::AlignedBuffer<uint32_t> scratch_ccd_moved_head;
	core::AlignedBuffer<CcdMovedNode> scratch_ccd_moved_nodes;
	core::AlignedBuffer<uint32_t> scratch_ccd_moved_overflow;
	core::AlignedBuffer<double> scratch_ccd_t_cur;
	core::AlignedBuffer<double> scratch_ccd_hit_t_start;
	core::AlignedBuffer<uint32_t> scratch_ccd_state_gen;
	core::AlignedBuffer<uint32_t> scratch_ccd_vel_ver;
	core::AlignedBuffer<uint32_t> scratch_ccd_hit_ver_a;
	core::AlignedBuffer<uint32_t> scratch_ccd_hit_ver_b;
	core::AlignedBuffer<uint32_t> scratch_ccd_claimed;
	core::AlignedBuffer<uint8_t> scratch_ccd_bounce_cnt;
	core::AlignedBuffer<uint8_t> scratch_ccd_stuck_cnt;
	core::AlignedBuffer<uint8_t> scratch_ccd_stopped;
	core::AlignedBuffer<uint32_t> scratch_ccd_zero_dyn_slot;
	core::AlignedBuffer<uint32_t> scratch_ccd_zero_dyn_ver;
	core::AlignedBuffer<CcdBlockNormals> scratch_ccd_block_normals;
	core::AlignedBuffer<uint8_t> scratch_ccd_dirty_flags;
	core::AlignedBuffer<uint32_t> scratch_ccd_dirty_list;
	core::AlignedBuffer<CcdWaveEvent> scratch_ccd_wave_events;
	core::AlignedBuffer<uint32_t> scratch_ccd_moved_slots;
	core::AlignedBuffer<float> scratch_ccd_rot_scale;
	uint32_t ccd_state_gen_cur = 0u;
	uint32_t ccd_claim_gen_cur = 0u;
	core::AlignedBuffer<uint32_t> scratch_rot_saved_slots;
	core::AlignedBuffer<matter::FluidWrench, 16> scratch_wrenches;
	core::AlignedBuffer<matter::DirtyTerrainRegion> scratch_dirty_terrain;
	core::AlignedBuffer<ConstraintHandle> scratch_broken_joints;
	core::AlignedBuffer<math::SimdDVec3> scratch_user_forces;
	core::AlignedBuffer<math::SimdDVec3> scratch_user_torques;
	core::AlignedBuffer<math::SimdDVec3, BOIL_SIMD_ALIGN> scratch_pre_kick_lin_vel;
	core::AlignedBuffer<math::SimdDVec3, BOIL_SIMD_ALIGN> scratch_pre_kick_ang_vel;
	bool has_pre_kick_vels = false;
	core::AlignedBuffer<math::SimdDVec3> scratch_verlet_grav;
	core::AlignedBuffer<math::DQuat> scratch_prev_rot;
	core::AlignedBuffer<float> scratch_submerged;
	core::AlignedBuffer<float> scratch_surf_exposures;
	core::AlignedBuffer<float> scratch_surf_clearances;
	core::AlignedBuffer<fluid::WakeReactionImpulse, 16> scratch_wake_reactions;
	core::AlignedBuffer<uint32_t> scratch_wake_queue;
	core::AlignedBuffer<uint8_t> scratch_free_body_flags;
	core::AlignedBuffer<uint8_t> scratch_ground_joint_flags;
	core::AlignedBuffer<uint64_t> scratch_thermal_pairs;
	core::AlignedBuffer<uint64_t> scratch_ablation_seen;
	core::AlignedBuffer<matter::ContactEvent> scratch_ablation_events;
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
		f.layer_mask, f.ignore_body, f.include_static, f.include_dynamic, f.include_kinematic, f.include_sensors};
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
void cleanup_body_universal_domains(WorldCore &core, BodyHandle body) noexcept;
bool core_destroy_body(WorldCore &core, BodyHandle handle) noexcept;
[[nodiscard]] Result<void> core_set_body_pose(
	WorldCore &core, BodyHandle body, const WorldPose &pose, bool activate) noexcept;
[[nodiscard]] Result<void> core_set_body_velocity(
	WorldCore &core, BodyHandle body, Vec3d linear, Vec3d angular, bool activate) noexcept;
Result<void> core_apply_impulse(WorldCore &core, BodyHandle body, Vec3d impulse) noexcept;
Result<void> core_apply_impulse_at_offset(
	WorldCore &core, BodyHandle body, Vec3d impulse, Vec3d local_offset) noexcept;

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

// ---- Wave 2 Extended World Operations (implemented in world_ext_ops.cpp & world_checkpoint.cpp) ----

[[nodiscard]] Result<BodyThermalStateReport> core_get_body_thermal_state(const WorldCore &core, BodyHandle body) noexcept;
[[nodiscard]] Result<Vec3d> core_get_body_internal_angular_momentum(const WorldCore &core, BodyHandle body) noexcept;
[[nodiscard]] Result<void> core_set_body_motion_type(
	WorldCore &core, BodyHandle body, MotionType mt, float mass_if_dyn, Vec3f inertia_if_dyn) noexcept;
[[nodiscard]] Result<void> core_set_body_shape(WorldCore &core, BodyHandle body, ShapeHandle shape) noexcept;
[[nodiscard]] Result<void> core_set_body_active(WorldCore &core, BodyHandle body, bool active) noexcept;
[[nodiscard]] bool core_is_body_active(const WorldCore &core, BodyHandle body) noexcept;
[[nodiscard]] Result<void> core_set_body_can_sleep(WorldCore &core, BodyHandle body, bool can_sleep) noexcept;
[[nodiscard]] Result<void> core_set_body_dof_mask(WorldCore &core, BodyHandle body, uint8_t dof_mask) noexcept;
[[nodiscard]] Result<void> core_set_body_inertia_tensor_3x3(
	WorldCore &core, BodyHandle body, float ixx, float iyy, float izz, float ixy, float ixz, float iyz) noexcept;
[[nodiscard]] Result<void> core_set_body_thermal_ablation(
	WorldCore &core, BodyHandle body, bool enabled, float nose_radius_m, float area_m2, float ablation_temp_k,
	float heat_of_ablation, float specific_heat, float emissivity, float min_dry_mass_kg) noexcept;
[[nodiscard]] Result<void> core_eject_body_mass(
	WorldCore &core, BodyHandle body, double mass_kg, Vec3d local_offset, Vec3d exhaust_vel_world) noexcept;
[[nodiscard]] Result<void> core_capture_body_mass(
	WorldCore &core, BodyHandle body, double mass_kg, Vec3d local_offset, Vec3d packet_vel_world) noexcept;
[[nodiscard]] Result<SplitBodyReport> core_split_body_conserving(
	WorldCore &core, BodyHandle parent, double mass_fraction_a, Vec3d local_offset_a,
	Vec3d separation_impulse_world, ShapeHandle shape_a, ShapeHandle shape_b) noexcept;
[[nodiscard]] Result<void> core_weld_bodies_conserving(
	WorldCore &core, BodyHandle body_a, BodyHandle body_b, ShapeHandle welded_shape) noexcept;
uint32_t core_destroy_bodies_batch(WorldCore &core, std::span<const BodyHandle> bodies, bool quiet_no_wake) noexcept;
uint32_t core_drain_contact_events(WorldCore &core, std::span<ContactEventReport> out_events) noexcept;
[[nodiscard]] Result<uint32_t> core_export_checkpoint(const WorldCore &core, std::span<uint8_t> out_bytes) noexcept;
[[nodiscard]] Result<void> core_import_checkpoint(WorldCore &core, std::span<const uint8_t> in_bytes) noexcept;

[[nodiscard]] Result<void> core_set_joint_enabled(WorldCore &core, ConstraintHandle joint, bool enabled) noexcept;
[[nodiscard]] bool core_is_joint_enabled(const WorldCore &core, ConstraintHandle joint) noexcept;
[[nodiscard]] Result<void> core_set_joint_motor(
	WorldCore &core, ConstraintHandle joint, JointMotorMode mode, float target, float max_effort) noexcept;
[[nodiscard]] Result<void> core_set_joint_dof_motor(
	WorldCore &core, ConstraintHandle joint, uint32_t dof_index, JointMotorMode mode,
	float target, float max_effort, float kp, float kd) noexcept;
[[nodiscard]] Result<void> core_set_joint_limits(
	WorldCore &core, ConstraintHandle joint, bool has_limits, float min_limit, float max_limit) noexcept;
[[nodiscard]] Result<void> core_rebind_joint(
	WorldCore &core, ConstraintHandle joint, BodyHandle new_a, Vec3f new_local_pos_a,
	BodyHandle new_b, Vec3f new_local_pos_b, bool preserve_warm_start) noexcept;

[[nodiscard]] Result<SoftBodyHandle> core_create_cable_soft_body(
	WorldCore &core, const WorldPos &origin, uint32_t num_verts, Vec3f start_local, Vec3f end_local,
	float total_mass, float stretch_compliance, float bend_compliance, bool tension_only) noexcept;
[[nodiscard]] Result<void> core_set_soft_body_sleeping(WorldCore &core, SoftBodyHandle sb, bool sleeping) noexcept;
[[nodiscard]] bool core_is_soft_body_sleeping(const WorldCore &core, SoftBodyHandle sb) noexcept;
[[nodiscard]] Result<void> core_add_soft_body_ignored_body(WorldCore &core, SoftBodyHandle sb, BodyHandle body) noexcept;
[[nodiscard]] Result<uint32_t> core_detach_soft_body_pins(WorldCore &core, SoftBodyHandle sb, BodyHandle body) noexcept;
[[nodiscard]] Result<void> core_set_soft_tether_rest_length(
	WorldCore &core, SoftBodyHandle sb, uint32_t pin_index, float new_rest_len) noexcept;

[[nodiscard]] Result<void> core_apply_character_impulse(WorldCore &core, CharacterHandle ch, Vec3d impulse) noexcept;
[[nodiscard]] Result<void> core_apply_character_force(WorldCore &core, CharacterHandle ch, Vec3d force) noexcept;
[[nodiscard]] Result<void> core_set_character_mass(WorldCore &core, CharacterHandle ch, float mass_kg) noexcept;
[[nodiscard]] Result<void> core_set_character_up(WorldCore &core, CharacterHandle ch, Vec3f up_unit, bool use_override) noexcept;
[[nodiscard]] Result<void> core_set_character_zero_g(WorldCore &core, CharacterHandle ch, bool zero_g) noexcept;
[[nodiscard]] Result<void> core_set_character_frame(
	WorldCore &core, CharacterHandle ch, BodyHandle ref_body, bool seated, bool preserve_world_pose) noexcept;
[[nodiscard]] Result<void> core_detach_character_frame(WorldCore &core, CharacterHandle ch) noexcept;
[[nodiscard]] Result<bool> core_set_character_shape(WorldCore &core, CharacterHandle ch, float half_height, float radius) noexcept;
[[nodiscard]] Result<void> core_set_character_ignored_bodies(
	WorldCore &core, CharacterHandle ch, std::span<const BodyHandle> bodies) noexcept;
[[nodiscard]] Result<void> core_solve_character_tether(
	WorldCore &core, CharacterHandle ch, BodyHandle anchor_body, Vec3f local_anchor,
	float max_length, float compliance, double dt) noexcept;

[[nodiscard]] Result<uint32_t> core_relax_terrain_talus(
	WorldCore &core, TerrainHandle terrain, const WorldPos &center, float radius_m, uint32_t iterations) noexcept;
[[nodiscard]] Result<uint32_t> core_apply_terrain_level_pad(
	WorldCore &core, TerrainHandle terrain, const WorldPos &center, float radius_m, float blend_width_m,
	float target_height_m, bool harden_pad) noexcept;
[[nodiscard]] Result<void> core_carve_terrain_rut(
	WorldCore &core, TerrainHandle terrain, const WorldPos &contact_world, float wheel_width_m, float sinkage_m) noexcept;
[[nodiscard]] Result<PlumeScourReport> core_evaluate_plume_scour(
	WorldCore &core, TerrainHandle terrain, const WorldPos &nozzle_world, Vec3f plume_dir_unit,
	float thrust_n, float nozzle_exit_radius, float dt, bool carve_terrain) noexcept;
[[nodiscard]] Result<uint32_t> core_export_terrain_edit_log(
	const WorldCore &core, TerrainHandle terrain, std::span<uint8_t> out_bytes) noexcept;
[[nodiscard]] Result<void> core_replay_terrain_edit_log(
	WorldCore &core, TerrainHandle terrain, std::span<const uint8_t> in_bytes) noexcept;
[[nodiscard]] Result<TerrainHandle> core_create_spherical_terrain(
	WorldCore &core, const WorldPos &center, double radius_m, uint32_t face_res, MaterialId material) noexcept;
[[nodiscard]] Result<double> core_sample_spherical_terrain_altitude(
	const WorldCore &core, TerrainHandle terrain, const WorldPos &world_pos) noexcept;
[[nodiscard]] Result<CraterReport> core_apply_spherical_terrain_crater(
	WorldCore &core, TerrainHandle terrain, const WorldPos &world_point, float kinetic_energy_j, float footprint_radius) noexcept;
[[nodiscard]] float core_evaluate_wake_occlusion(const WorldCore &core, BodyHandle target, Vec3f flow_dir_world) noexcept;
[[nodiscard]] Result<FrozenCoastReport> core_freeze_body_to_rails(
	const WorldCore &core, BodyHandle body, const WorldPos &primary_pos, Vec3d primary_vel) noexcept;
[[nodiscard]] Result<void> core_thaw_body_from_rails(
	WorldCore &core, BodyHandle body, const FrozenCoastReport &state, double dt, double mu_gm,
	const WorldPos &primary_pos_end, Vec3d primary_vel_end) noexcept;

[[nodiscard]] uint32_t core_ray_cast_all(
	const WorldCore &core, const WorldPos &origin, Vec3d direction, double max_distance,
	const QueryFilterDesc &filter, std::span<RayHitReport> out_hits) noexcept;
[[nodiscard]] RayHitReport core_shape_cast_capsule(
	const WorldCore &core, const WorldPos &origin, Quatd rotation, float half_height, float radius,
	Vec3d displacement, const QueryFilterDesc &filter) noexcept;
[[nodiscard]] uint32_t core_overlap_sphere_detailed(
	const WorldCore &core, const WorldPos &center, double radius, const QueryFilterDesc &filter,
	std::span<OverlapHitReport> out_hits) noexcept;
[[nodiscard]] uint32_t core_overlap_capsule(
	const WorldCore &core, const WorldPos &a, const WorldPos &b, double radius,
	const QueryFilterDesc &filter, std::span<OverlapHitReport> out_hits) noexcept;
[[nodiscard]] ClosestPointReport core_closest_point(
	const WorldCore &core, const WorldPos &probe, double max_radius, const QueryFilterDesc &filter) noexcept;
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
	const math::SimdDVec3 &internal_ang_mom_local,
	const math::SimdQuat &inertia_rot = math::SimdQuat::identity()) noexcept;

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

// ---- Universal Physics Operations (world_universal_ops.cpp) ----

[[nodiscard]] Result<void> core_set_material_rolling_spin(
	WorldCore &core, MaterialId mat, float friction_rolling, float friction_spin) noexcept;
[[nodiscard]] Result<uint32_t> core_add_aero_surface_ex(WorldCore &core, const AeroSurfaceDesc &surface) noexcept;
[[nodiscard]] AeroSurfaceDiagReport core_get_aero_surface_diag(const WorldCore &core, uint32_t surface_index) noexcept;
[[nodiscard]] Result<void> core_set_body_air_params(
	WorldCore &core, BodyHandle body, const AirBodyParamsDesc &params) noexcept;
[[nodiscard]] Result<void> core_configure_air_physics(
	WorldCore &core, uint8_t model, double lapse_rate, double tropopause_m, double surface_g,
	bool wake_proj, bool comp_drag, bool two_way_wake, bool air_buoyancy) noexcept;
[[nodiscard]] Result<void> core_measure_air_wake_divergence(
	const WorldCore &core, float &out_pre_rms, float &out_post_rms) noexcept;
[[nodiscard]] Result<void> core_set_water_auto_added_mass(WorldCore &core, FluidHandle water, bool enabled) noexcept;
[[nodiscard]] Result<void> core_set_body_added_inertia(
	WorldCore &core, FluidHandle water, BodyHandle body, Vec3f added_inertia_diag, bool use_auto) noexcept;
[[nodiscard]] Result<void> core_set_soft_body_adiabatic_gas(
	WorldCore &core, SoftBodyHandle sb, bool enabled, float gamma, float base_pressure_pa, float ambient_pa) noexcept;
[[nodiscard]] Result<void> core_set_soft_body_tear_strain(
	WorldCore &core, SoftBodyHandle sb, float break_strain) noexcept;
[[nodiscard]] uint32_t core_soft_body_torn_edge_count(const WorldCore &core, SoftBodyHandle sb) noexcept;
[[nodiscard]] Result<void> core_set_soft_body_water_buoyancy(
	WorldCore &core, SoftBodyHandle sb, float vol_per_kg, float water_drag) noexcept;
[[nodiscard]] Result<FemSolidHandle> core_create_fem_box(
	WorldCore &core, const WorldPos &origin, uint32_t nx, uint32_t ny, uint32_t nz,
	Vec3f half_extents, const FemSolidDesc &desc) noexcept;
[[nodiscard]] Result<void> core_fem_apply_impulse_sphere(
	WorldCore &core, FemSolidHandle fem, Vec3f local_center, float radius, Vec3f impulse) noexcept;
[[nodiscard]] Result<uint32_t> core_fem_get_vertices(
	const WorldCore &core, FemSolidHandle fem, std::span<Vec3f> out_local_pos) noexcept;
[[nodiscard]] Result<FemSolidStatsReport> core_fem_get_stats(const WorldCore &core, FemSolidHandle fem) noexcept;
bool core_destroy_fem_solid(WorldCore &core, FemSolidHandle fem) noexcept;
[[nodiscard]] Result<void> core_set_terrain_crater_threshold(
	WorldCore &core, TerrainHandle terrain, float energy_threshold_j) noexcept;
[[nodiscard]] Result<void> core_set_terrain_auto_ablation(
	WorldCore &core, TerrainHandle terrain, bool enabled, float threshold_j, float efficiency) noexcept;
[[nodiscard]] uint32_t core_terrain_auto_ejecta_count(const WorldCore &core) noexcept;
void process_auto_ablation(
	WorldCore &core,
	std::span<const matter::ContactEvent> events,
	std::span<const matter::ImpactEvent> ccd_impacts) noexcept;
[[nodiscard]] Result<void> core_em_set_body(WorldCore &core, const EmBodyDesc &desc) noexcept;
[[nodiscard]] Result<uint32_t> core_em_add_field_region(
	WorldCore &core, const EmFieldRegionDesc &region) noexcept;
void core_em_sample_field(const WorldCore &core, const WorldPos &pos, Vec3d &out_e, Vec3d &out_b) noexcept;
[[nodiscard]] Result<void> core_thermal_set_body(WorldCore &core, const ThermalBodyDesc &desc) noexcept;
[[nodiscard]] Result<uint32_t> core_thermal_add_star(
	WorldCore &core, const RadiationStarDesc &star) noexcept;
[[nodiscard]] Result<uint32_t> core_thermal_add_occluder(
	WorldCore &core, const WorldPos &center, double radius_m, BodyHandle owner) noexcept;
[[nodiscard]] Result<void> core_thermal_add_link(
	WorldCore &core, BodyHandle body_a, BodyHandle body_b, double conductance_w_k) noexcept;
[[nodiscard]] double core_thermal_get_temperature(const WorldCore &core, BodyHandle body) noexcept;
[[nodiscard]] bool core_thermal_is_in_eclipse(const WorldCore &core, const WorldPos &pos) noexcept;
[[nodiscard]] Result<SubmergedVolumeReport> core_compute_shape_submerged_volume(
	const WorldCore &core, ShapeHandle shape, const WorldPose &pose,
	const WorldPos &surface_point, Vec3d surface_normal) noexcept;
[[nodiscard]] Result<SubmergedVolumeReport> core_compute_body_submerged_volume(
	const WorldCore &core, BodyHandle body,
	const WorldPos &surface_point, Vec3d surface_normal) noexcept;

// ---- PR14 Extended Soft Mesh, Edge Rest Lengths & Pin Reaction Ops (world_parity_ops.cpp) ----

[[nodiscard]] Result<SoftBodyHandle> core_create_soft_mesh_ex(
	WorldCore &core, const WorldPos &origin,
	std::span<const Vec3f> vertices, std::span<const float> inv_masses,
	std::span<const uint32_t> edge_indices, std::span<const float> edge_compliances,
	std::span<const uint8_t> edge_tension_only, std::span<const uint32_t> tri_indices,
	const SoftMeshDesc &desc) noexcept;
[[nodiscard]] Result<void> core_set_soft_body_edge_rest_lengths(
	WorldCore &core, SoftBodyHandle sb,
	std::span<const uint32_t> edge_indices, std::span<const float> rest_lengths) noexcept;
[[nodiscard]] Result<SoftPinReaction> core_get_soft_body_pin_reaction(
	const WorldCore &core, SoftBodyHandle sb, BodyHandle body_filter) noexcept;

// ---- PR17 Query, Mass/Bounds & Telemetry Ops (world_query_and_telemetry.cpp) ----

struct CoreShapeDistanceHit { bool valid = false, overlapping = false; double signed_distance = 0.0; WorldPos point_a{}, point_b{}; Vec3f normal{}; SubShapeId sub_shape_a = SubShapeId::empty(), sub_shape_b = SubShapeId::empty(); MaterialId material_a = kDefaultMaterialId, material_b = kDefaultMaterialId; };
struct CoreBodyMassProps { double mass = 0.0, inv_mass = 0.0; Vec3f inertia_diag{}; Quatf inertia_rot = Quatf::identity(); float world_inertia_sym6[6] = {}; };
struct CoreShapeMassProps { float mass = 0.0f; Vec3f center_of_mass{}; float inertia_sym6[6] = {}; };
struct CoreWorldBounds { WorldPos min{}, max{}; bool valid = false; };
struct CoreContactEventEx { ContactEventReport base{}; Vec3f impulse_vec{}; float post_closing_speed = 0.0f; };
struct CoreJointDofMotorTelemetry { float impulse[6] = {}, work_joules[6] = {}, positive_work_joules[6] = {}, impulse_sq_over_dt[6] = {}; bool solved = false; };

[[nodiscard]] geom::MassProperties core_derive_shape_mass_props(const geom::ShapeStore &shapes, ShapeHandle h, float density, uint32_t depth = 0u) noexcept;
[[nodiscard]] Result<CoreShapeDistanceHit> core_query_shapes_distance(const WorldCore &core, ShapeHandle shape_a, const WorldPose &pose_a, ShapeHandle shape_b, const WorldPose &pose_b, double max_distance) noexcept;
[[nodiscard]] Result<CoreShapeDistanceHit> core_query_bodies_distance(const WorldCore &core, BodyHandle body_a, BodyHandle body_b, double max_distance) noexcept;
[[nodiscard]] Result<RayHitReport> core_query_shape_ray(const WorldCore &core, ShapeHandle shape, const WorldPose &pose, const WorldPos &origin, Vec3d direction, double max_distance, bool cull_backfaces) noexcept;
[[nodiscard]] RayHitReport core_ray_cast_ex(const WorldCore &core, const WorldPos &origin, Vec3d direction, double max_distance, const QueryFilterDesc &filter, bool cull_backfaces) noexcept;
[[nodiscard]] uint32_t core_ray_cast_all_ex(const WorldCore &core, const WorldPos &origin, Vec3d direction, double max_distance, const QueryFilterDesc &filter, bool cull_backfaces, std::span<RayHitReport> out_hits) noexcept;
[[nodiscard]] Result<CoreBodyMassProps> core_get_body_mass_props(const WorldCore &core, BodyHandle body) noexcept;
[[nodiscard]] Result<CoreWorldBounds> core_get_body_bounds(const WorldCore &core, BodyHandle body) noexcept;
[[nodiscard]] Result<CoreShapeMassProps> core_compute_shape_mass_props(const WorldCore &core, ShapeHandle shape, float density_kg_m3) noexcept;
[[nodiscard]] uint32_t core_drain_contact_events_ex(WorldCore &core, std::span<CoreContactEventEx> out_events) noexcept;
[[nodiscard]] Result<CoreJointDofMotorTelemetry> core_get_joint_dof_motor_telemetry(const WorldCore &core, ConstraintHandle joint) noexcept;

// ---- PR18 Planetary Atmosphere & Soft Body In-Place Transform Ops (world_query_and_telemetry.cpp) ----

[[nodiscard]] Result<void> core_update_planetary_atmosphere(WorldCore &core, const WorldPos &planet_center, double planet_radius, double sea_level_density, double scale_height, double vacuum_cutoff_m, Vec3d planet_velocity, Vec3d planet_angular_velocity) noexcept;
[[nodiscard]] Result<void> core_bind_atmosphere_frame(WorldCore &core, FrameHandle frame) noexcept;
[[nodiscard]] Result<void> core_transform_soft_body(WorldCore &core, SoftBodyHandle sb, const WorldPos &old_pivot, const WorldPos &new_pivot, Quatd turn_quat, Vec3d old_vel, Vec3d new_vel, Vec3d spin_delta) noexcept;
[[nodiscard]] Result<void> core_set_soft_body_vertices(WorldCore &core, SoftBodyHandle sb, const WorldPos &new_origin, std::span<const Vec3f> local_pos) noexcept;

} // namespace boil::world

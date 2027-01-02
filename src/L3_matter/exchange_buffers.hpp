// Boil Physics Engine — Layer 3 Cross-Domain Exchange Buffers & Local Solver Projection Types
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L3_matter/space_coord.hpp"

#include <cstdint>

namespace boil::matter {

/// Emitted by L5A RigidSolver and consumed by L5A DeformableTerrain via L6 World (zero sibling coupling).
struct alignas(16) ImpactEvent {
	SpacePos world_point = SpacePos::origin();
	math::SimdVec3 normal = math::SimdVec3::zero(); // points from terrain into impactor
	float normal_impulse = 0.0f;                    // N*s
	float kinetic_energy = 0.0f;                    // Joules (0.5 * m_eff * v_n^2)
	float footprint_radius = 0.1f;                  // meters
	uint32_t impactor_slot = kInvalidIndex;
	uint32_t terrain_slot = kInvalidIndex;
	MaterialId terrain_material = kDefaultMaterialId;
};

/// Emitted by L5A FluidMedia (Water/Air) and applied to BodyStore & SoftMatter via L6 World.
struct alignas(16) FluidWrench {
	uint32_t body_slot = kInvalidIndex;
	float submerged_fraction = 0.0f; // [0, 1]
	float dynamic_pressure = 0.0f;   // 0.5 * rho * v_rel^2 (Pa)
	uint32_t _pad = 0u;
	math::SimdDVec3 force = math::SimdDVec3::zero();  // N (world frame)
	math::SimdDVec3 torque = math::SimdDVec3::zero(); // N*m (world frame)
};

/// Dirty tile notification emitted by L5A DeformableTerrain -> L6 World -> L4 SpaceBroadphase refit.
struct DirtyTerrainRegion {
	TerrainHandle terrain = TerrainHandle::invalid();
	ShapeHandle shape = ShapeHandle::invalid();
	uint32_t tile_x = 0u;
	uint32_t tile_y = 0u;
	uint64_t revision = 0u;
};

/// Emitted by L5A DeformableTerrain/KineticAblationModel -> L6 World -> BodyStore (crust peel-off ejecta).
struct alignas(16) EjectaSpawn {
	SpacePos world_pos = SpacePos::origin();
	math::SimdDVec3 velocity = math::SimdDVec3::zero();
	math::SimdDVec3 angular_velocity = math::SimdDVec3::zero();
	float radius = 0.25f;
	float mass = 1.0f;
	MaterialId material = kDefaultMaterialId;
};

/// Emitted by L5A FluidMedia (Sutton-Graves atmospheric heating) -> L6 World -> BodyStore.
struct alignas(16) ThermalLoad {
	uint32_t body_slot = kInvalidIndex;
	float heat_flux_w_m2 = 0.0f;
	float mach_number = 0.0f;
	float ablated_mass_kg = 0.0f;
	float surface_temp_k = 293.15f;
};

/// Contact event emitted for rigid/sensor contact callbacks, audio, fracture, and telemetry.
struct alignas(16) ContactEvent {
	SpacePos world_point = SpacePos::origin();
	math::SimdVec3 world_normal = math::SimdVec3::zero();
	math::SimdVec3 impulse_vec = math::SimdVec3::zero(); // signed 3D total impulse applied to body B
	BodyHandle body_a = BodyHandle::invalid();
	BodyHandle body_b = BodyHandle::invalid();
	SubShapeId sub_shape_a = SubShapeId::empty();
	SubShapeId sub_shape_b = SubShapeId::empty();
	MaterialId material_a = kDefaultMaterialId;
	MaterialId material_b = kDefaultMaterialId;
	float normal_impulse = 0.0f;
	float tangent_impulse = 0.0f;
	float dissipated_energy_j = 0.0f;
	float penetration_depth = 0.0f;
	float closing_speed = 0.0f;
	float post_closing_speed = 0.0f; // post-solve relative normal speed dot(vb_after - va_after, world_normal)
	bool is_sensor = false;
	bool is_new = false;
	uint16_t _pad = 0u;
};

/// Island-local FP32 NEON solver body projected from BodyStore's FP64 SpacePos/DQuat/SimdDVec3.
/// Caches world-space inverse inertia tensor so both velocity and position solvers avoid recomputing it.
struct alignas(16) LocalSolverBody {
	math::SimdVec3 pos = math::SimdVec3::zero();              // meters relative to island origin_pos
	math::SimdVec3 vel = math::SimdVec3::zero();              // m/s relative to island origin_vel
	math::SimdVec3 omega = math::SimdVec3::zero();            // rad/s
	math::SimdVec3 grav_delta_v = math::SimdVec3::zero();     // pre-solve gravity velocity kick g * dt applied before contact compilation, used by ContactSolver so gravity never inflates restitution bounces
	math::SimdQuat rot = math::SimdQuat::identity();          // orientation
	math::SimdQuat inertia_rot = math::SimdQuat::identity();  // principal-axes rotation relative to body frame
	math::SimdMat44 world_inv_inertia = math::SimdMat44::zero(); // cached R_eff * diag(invI) * R_eff^T
	math::SimdVec3 inv_inertia_diag = math::SimdVec3::zero();
	float inv_mass = 0.0f;
	uint32_t body_slot = kInvalidIndex;
	uint8_t motion_type = 0u; // 0=Static, 1=Kinematic, 2=Dynamic
	uint8_t dof_mask = 63u;
	uint16_t _pad = 0u;

	[[nodiscard]] bool is_dynamic() const noexcept { return motion_type == 2u && inv_mass > 0.0f; }
};

/// Generic connectivity edge for island building (avoids L6_world depending on concrete joint structs).
struct ConstraintEdge {
	uint32_t slot_a = kInvalidIndex;
	uint32_t slot_b = kInvalidIndex;
	uint32_t constraint_index = 0u;
};

/// Contiguous slice metadata for a single projected mechanical island.
struct IslandSlice {
	uint32_t island_id = 0u;
	uint32_t body_offset = 0u;
	uint32_t body_count = 0u;
	uint32_t contact_offset = 0u;
	uint32_t contact_count = 0u;
	uint32_t constraint_offset = 0u;
	uint32_t constraint_count = 0u;
	bool sleeping = false;
	SpacePos origin_pos = SpacePos::origin();
	math::SimdDVec3 origin_vel = math::SimdDVec3::zero();
};

} // namespace boil::matter

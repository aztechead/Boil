// Boil Physics Engine — Layer 3 Data-Oriented SoA Body Store
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L3_matter/space_coord.hpp"

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>

#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::matter {

enum class MotionType : uint8_t {
	Static = 0,
	Kinematic = 1,
	Dynamic = 2,
};

enum class MotionQuality : uint8_t {
	Discrete = 0,
	LinearCast = 1,
};

enum DofFlags : uint8_t {
	kDofTx = 1,
	kDofTy = 2,
	kDofTz = 4,
	kDofRx = 8,
	kDofRy = 16,
	kDofRz = 32,
	kDofAll = 63,
	kDofPlane2D = kDofTx | kDofTy | kDofRz,
};

inline constexpr uint8_t kDofTranslationMask = kDofTx | kDofTy | kDofTz;
inline constexpr uint8_t kDofRotationMask = kDofRx | kDofRy | kDofRz;
inline constexpr std::size_t kBodyHotColumnAlign = 64u;

struct BodyCreateDesc {
	SpacePos position = SpacePos::origin();
	math::DQuat rotation = math::DQuat::identity();
	math::SimdDVec3 linear_velocity = math::SimdDVec3::zero();
	math::SimdDVec3 angular_velocity = math::SimdDVec3::zero();
	ShapeHandle shape = ShapeHandle::invalid();
	FrameHandle frame = FrameHandle::invalid();
	MaterialId material = kDefaultMaterialId;
	CollisionLayer layer = kDefaultLayer;
	CollisionMask mask = kAllLayersMask;
	uint32_t collision_group = 0u; ///< 0 = normal layer/mask filtering; identical non-zero groups skip broadphase collision.
	MotionType motion_type = MotionType::Dynamic;
	MotionQuality quality = MotionQuality::Discrete;
	uint8_t dof_mask = kDofAll;
	float mass = 1.0f;
	math::SimdVec3 inertia_diag = math::SimdVec3(1.0f, 1.0f, 1.0f);
	float linear_damping = 0.0f;
	float angular_damping = 0.0f;
	bool start_active = true;
	uint64_t user_data = 0u;
	uint8_t min_velocity_iters = 0u;
	uint8_t min_position_iters = 0u;
	uint8_t min_substeps = 0u;
	math::SimdDVec3 internal_angular_momentum = math::SimdDVec3::zero();
	float initial_surface_temp_k = 293.15f;
};

struct MassTransferResult {
	double new_mass = 0.0;
	math::SimdDVec3 delta_linear_velocity = math::SimdDVec3::zero();
	math::SimdDVec3 delta_angular_velocity = math::SimdDVec3::zero();
	double kinetic_energy_delta = 0.0;
};

/// Validates physical admissibility of mass and diagonal principal inertia (MSP-10).
/// For Dynamic bodies, rejects non-finite values, non-positive mass/inertia on unlocked DOFs,
/// and principal inertia triangle-inequality violations (Ix + Iy < Iz, etc.) when all 3 rotational DOFs are unlocked.
[[nodiscard]] Result<void> validate_mass_properties(
	MotionType motion_type,
	uint8_t dof_mask,
	float mass,
	math::SimdVec3 inertia_diag) noexcept;

/// Contiguous Structure-of-Arrays rigid body store with generational ABA-safe BodyHandles
/// and a dense active-slot list so static and sleeping bodies incur zero integration cost.
class BodyStore {
public:
	BodyStore() noexcept = default;

	[[nodiscard]] ErrorCode reserve(std::size_t new_capacity) noexcept;

	[[nodiscard]] Result<BodyHandle> create(const BodyCreateDesc &desc) noexcept;
	[[nodiscard]] Result<void> create_batch(
		std::span<const BodyCreateDesc> descs,
		std::span<BodyHandle> out_handles) noexcept;
	bool destroy(BodyHandle handle) noexcept;
	void clear() noexcept;

	[[nodiscard]] bool is_alive(BodyHandle handle) const noexcept;
	[[nodiscard]] uint32_t slot_of(BodyHandle handle) const noexcept;
	[[nodiscard]] BodyHandle handle_at_slot(uint32_t slot) const noexcept;

	[[nodiscard]] std::size_t size() const noexcept { return m_pos.size(); }
	[[nodiscard]] std::size_t capacity() const noexcept { return m_pos.capacity(); }
	[[nodiscard]] bool empty() const noexcept { return m_pos.empty(); }

	bool activate(BodyHandle handle) noexcept;
	bool deactivate(BodyHandle handle) noexcept;
	[[nodiscard]] bool is_active(BodyHandle handle) const noexcept;
	[[nodiscard]] std::span<const uint32_t> active_slots() const noexcept { return m_active_slots.span(); }
	[[nodiscard]] std::size_t active_count() const noexcept { return m_active_slots.size(); }

	/// Accumulates world-space force (N) on a Dynamic body, respecting locked translation DOFs (DYN-16).
	bool apply_force(BodyHandle handle, math::SimdDVec3 force, bool wake = true) noexcept;
	/// Accumulates world-space torque (N*m) on a Dynamic body, respecting locked rotation DOFs (DYN-16).
	bool apply_torque(BodyHandle handle, math::SimdDVec3 torque, bool wake = true) noexcept;
	/// Applies instantaneous world-space linear impulse (N*s) at COM: dv = J / m (DYN-03, DYN-16).
	bool apply_impulse(BodyHandle handle, math::SimdDVec3 impulse, bool wake = true) noexcept;
	/// Applies instantaneous world-space impulse (N*s) at offset `r` from COM: dv = J / m, dw = I^-1 (r x J) (DYN-04, DYN-16).
	bool apply_impulse_at_offset(
		BodyHandle handle,
		math::SimdDVec3 impulse,
		math::SimdDVec3 world_offset_from_com,
		bool wake = true) noexcept;

	/// Integrates free motion over `active_slots()` only, using Strang-split exponential damping
	/// and symplectic kick-drift-kick velocity/position/orientation updates (DYN-01..07, DYN-16).
	void integrate_active_free_motion(double dt, math::SimdDVec3 uniform_gravity) noexcept;

	/// Inelastically captures a mass packet at `world_offset_from_com`, conserving linear and angular momentum (MSP-12).
	[[nodiscard]] Result<MassTransferResult> capture_mass_packet(
		BodyHandle handle,
		double packet_mass,
		math::SimdDVec3 packet_velocity,
		math::SimdDVec3 world_offset_from_com = math::SimdDVec3::zero()) noexcept;

	/// Ejects a mass packet at `world_offset_from_com` with world velocity `packet_velocity`, conserving linear and angular momentum (MSP-13).
	[[nodiscard]] Result<MassTransferResult> eject_mass_packet(
		BodyHandle handle,
		double packet_mass,
		math::SimdDVec3 packet_velocity,
		math::SimdDVec3 world_offset_from_com = math::SimdDVec3::zero()) noexcept;

	/// Mutates mass, principal inertia, and optional body-local COM shift while conserving linear momentum
	/// (or shifting COM velocity to v_old + omega x r_shift when com_shift_local is non-zero) and total angular
	/// momentum L_world = R * (I * omega_local + L_int) with internal rotor L_int held invariant.
	[[nodiscard]] Result<MassTransferResult> set_mass_properties_conserving_momentum(
		BodyHandle h,
		float new_mass,
		math::SimdVec3 new_inertia_diag,
		math::SimdDVec3 com_shift_local = math::SimdDVec3::zero()) noexcept;

	/// Packs per-body solver floor overrides: bits[0..7]=vel_iters, [8..15]=pos_iters, [16..23]=substeps; 0=world default.
	[[nodiscard]] static constexpr uint32_t pack_solver_overrides(
		uint8_t min_vel_iters, uint8_t min_pos_iters, uint8_t min_substeps = 0u) noexcept {
		return static_cast<uint32_t>(min_vel_iters) |
		       (static_cast<uint32_t>(min_pos_iters) << 8u) |
		       (static_cast<uint32_t>(min_substeps) << 16u);
	}

	/// Deterministic FNV-1a/SplitMix64 state hash over all live bodies sorted by (handle.index, handle.generation).
	[[nodiscard]] uint64_t compute_deterministic_state_hash() const noexcept;

	// Hot SoA columns (64-byte aligned)
	[[nodiscard]] std::span<SpacePos> positions() noexcept { return m_pos.span(); }
	[[nodiscard]] std::span<const SpacePos> positions() const noexcept { return m_pos.span(); }
	[[nodiscard]] std::span<math::DQuat> rotations() noexcept { return m_rot.span(); }
	[[nodiscard]] std::span<const math::DQuat> rotations() const noexcept { return m_rot.span(); }
	[[nodiscard]] std::span<math::SimdDVec3> linear_velocities() noexcept { return m_lin_vel.span(); }
	[[nodiscard]] std::span<const math::SimdDVec3> linear_velocities() const noexcept { return m_lin_vel.span(); }
	[[nodiscard]] std::span<math::SimdDVec3> angular_velocities() noexcept { return m_ang_vel.span(); }
	[[nodiscard]] std::span<const math::SimdDVec3> angular_velocities() const noexcept { return m_ang_vel.span(); }

	[[nodiscard]] std::span<math::SimdDVec3> forces() noexcept { return m_force.span(); }
	[[nodiscard]] std::span<const math::SimdDVec3> forces() const noexcept { return m_force.span(); }
	[[nodiscard]] std::span<math::SimdDVec3> torques() noexcept { return m_torque.span(); }
	[[nodiscard]] std::span<const math::SimdDVec3> torques() const noexcept { return m_torque.span(); }

	[[nodiscard]] std::span<float> inv_masses() noexcept { return m_inv_mass.span(); }
	[[nodiscard]] std::span<const float> inv_masses() const noexcept { return m_inv_mass.span(); }
	[[nodiscard]] std::span<math::SimdVec3> inv_inertia_diags() noexcept { return m_inv_inertia_diag.span(); }
	[[nodiscard]] std::span<const math::SimdVec3> inv_inertia_diags() const noexcept { return m_inv_inertia_diag.span(); }
	[[nodiscard]] std::span<float> linear_dampings() noexcept { return m_linear_damping.span(); }
	[[nodiscard]] std::span<const float> linear_dampings() const noexcept { return m_linear_damping.span(); }
	[[nodiscard]] std::span<float> angular_dampings() noexcept { return m_angular_damping.span(); }
	[[nodiscard]] std::span<const float> angular_dampings() const noexcept { return m_angular_damping.span(); }

	[[nodiscard]] std::span<uint8_t> motion_types() noexcept { return m_motion_type.span(); }
	[[nodiscard]] std::span<const uint8_t> motion_types() const noexcept { return m_motion_type.span(); }
	[[nodiscard]] std::span<uint8_t> motion_qualities() noexcept { return m_motion_quality.span(); }
	[[nodiscard]] std::span<const uint8_t> motion_qualities() const noexcept { return m_motion_quality.span(); }
	[[nodiscard]] std::span<uint8_t> dof_masks() noexcept { return m_dof_mask.span(); }
	[[nodiscard]] std::span<const uint8_t> dof_masks() const noexcept { return m_dof_mask.span(); }
	[[nodiscard]] std::span<const uint8_t> active_flags() const noexcept { return m_active.span(); }

	[[nodiscard]] std::span<AABB64> world_bounds() noexcept { return m_world_bounds.span(); }
	[[nodiscard]] std::span<const AABB64> world_bounds() const noexcept { return m_world_bounds.span(); }
	[[nodiscard]] std::span<ShapeHandle> shapes() noexcept { return m_shape.span(); }
	[[nodiscard]] std::span<const ShapeHandle> shapes() const noexcept { return m_shape.span(); }
	[[nodiscard]] std::span<FrameHandle> frames() noexcept { return m_frame.span(); }
	[[nodiscard]] std::span<const FrameHandle> frames() const noexcept { return m_frame.span(); }
	[[nodiscard]] std::span<MaterialId> materials() noexcept { return m_material.span(); }
	[[nodiscard]] std::span<const MaterialId> materials() const noexcept { return m_material.span(); }
	[[nodiscard]] std::span<CollisionLayer> layers() noexcept { return m_layer.span(); }
	[[nodiscard]] std::span<const CollisionLayer> layers() const noexcept { return m_layer.span(); }
	[[nodiscard]] std::span<CollisionMask> masks() noexcept { return m_mask.span(); }
	[[nodiscard]] std::span<const CollisionMask> masks() const noexcept { return m_mask.span(); }
	[[nodiscard]] std::span<const uint32_t> collision_groups() const noexcept { return m_collision_group.span(); }
	bool set_collision_group(BodyHandle handle, uint32_t group) noexcept;

	[[nodiscard]] std::span<math::SimdDVec3> internal_ang_moms() noexcept { return m_internal_ang_mom.span(); }
	[[nodiscard]] std::span<const math::SimdDVec3> internal_ang_moms() const noexcept { return m_internal_ang_mom.span(); }
	bool set_internal_angular_momentum(BodyHandle h, math::SimdDVec3 L_local) noexcept;

	[[nodiscard]] std::span<double> proper_times() noexcept { return m_proper_time.span(); }
	[[nodiscard]] std::span<const double> proper_times() const noexcept { return m_proper_time.span(); }

	[[nodiscard]] std::span<float> surface_temps_k() noexcept { return m_surface_temp_k.span(); }
	[[nodiscard]] std::span<const float> surface_temps_k() const noexcept { return m_surface_temp_k.span(); }
	bool set_surface_temp_k(BodyHandle h, float temp_k) noexcept;

	[[nodiscard]] std::span<const uint32_t> solver_overrides() const noexcept { return m_solver_overrides.span(); }
	bool set_solver_overrides(
		BodyHandle h,
		uint8_t min_vel_iters,
		uint8_t min_pos_iters,
		uint8_t min_substeps = 0u) noexcept;

	// Cold SoA columns (16-byte aligned)
	[[nodiscard]] std::span<uint64_t> user_data() noexcept { return m_user_data.span(); }
	[[nodiscard]] std::span<const uint64_t> user_data() const noexcept { return m_user_data.span(); }
	[[nodiscard]] std::span<float> sleep_timers() noexcept { return m_sleep_timer.span(); }
	[[nodiscard]] std::span<const float> sleep_timers() const noexcept { return m_sleep_timer.span(); }
	[[nodiscard]] std::span<uint32_t> island_ids() noexcept { return m_island_id.span(); }
	[[nodiscard]] std::span<const uint32_t> island_ids() const noexcept { return m_island_id.span(); }

private:
	struct SparseSlot {
		uint32_t dense = kInvalidIndex;
		uint32_t generation = 1u;
	};

	[[nodiscard]] static constexpr uint32_t next_generation(uint32_t gen) noexcept {
		const uint32_t next = gen + 1u;
		return (next == 0u) ? 1u : next;
	}

	template <typename Fn>
	void for_each_dense_column(Fn &&fn) noexcept {
		fn(m_pos);
		fn(m_rot);
		fn(m_lin_vel);
		fn(m_ang_vel);
		fn(m_force);
		fn(m_torque);
		fn(m_inv_mass);
		fn(m_inv_inertia_diag);
		fn(m_linear_damping);
		fn(m_angular_damping);
		fn(m_motion_type);
		fn(m_motion_quality);
		fn(m_dof_mask);
		fn(m_active);
		fn(m_world_bounds);
		fn(m_shape);
		fn(m_frame);
		fn(m_material);
		fn(m_layer);
		fn(m_mask);
		fn(m_collision_group);
		fn(m_internal_ang_mom);
		fn(m_proper_time);
		fn(m_surface_temp_k);
		fn(m_solver_overrides);
		fn(m_user_data);
		fn(m_sleep_timer);
		fn(m_island_id);
		fn(m_dense_to_sparse);
		fn(m_active_index_in_list);
	}

	[[nodiscard]] ErrorCode ensure_capacity(std::size_t needed) noexcept;
	[[nodiscard]] BodyHandle create_unchecked_reserved(const BodyCreateDesc &desc) noexcept;
	bool activate_slot(uint32_t slot) noexcept;
	void deactivate_slot(uint32_t slot) noexcept;

	// Hot SoA columns
	core::AlignedBuffer<SpacePos, kBodyHotColumnAlign> m_pos;
	core::AlignedBuffer<math::DQuat, kBodyHotColumnAlign> m_rot;
	core::AlignedBuffer<math::SimdDVec3, kBodyHotColumnAlign> m_lin_vel;
	core::AlignedBuffer<math::SimdDVec3, kBodyHotColumnAlign> m_ang_vel;
	core::AlignedBuffer<math::SimdDVec3, kBodyHotColumnAlign> m_force;
	core::AlignedBuffer<math::SimdDVec3, kBodyHotColumnAlign> m_torque;
	core::AlignedBuffer<float, kBodyHotColumnAlign> m_inv_mass;
	core::AlignedBuffer<math::SimdVec3, kBodyHotColumnAlign> m_inv_inertia_diag;
	core::AlignedBuffer<float, kBodyHotColumnAlign> m_linear_damping;
	core::AlignedBuffer<float, kBodyHotColumnAlign> m_angular_damping;
	core::AlignedBuffer<uint8_t, kBodyHotColumnAlign> m_motion_type;
	core::AlignedBuffer<uint8_t, kBodyHotColumnAlign> m_motion_quality;
	core::AlignedBuffer<uint8_t, kBodyHotColumnAlign> m_dof_mask;
	core::AlignedBuffer<uint8_t, kBodyHotColumnAlign> m_active;
	core::AlignedBuffer<AABB64, kBodyHotColumnAlign> m_world_bounds;
	core::AlignedBuffer<ShapeHandle, kBodyHotColumnAlign> m_shape;
	core::AlignedBuffer<FrameHandle, kBodyHotColumnAlign> m_frame;
	core::AlignedBuffer<MaterialId, kBodyHotColumnAlign> m_material;
	core::AlignedBuffer<CollisionLayer, kBodyHotColumnAlign> m_layer;
	core::AlignedBuffer<CollisionMask, kBodyHotColumnAlign> m_mask;
	core::AlignedBuffer<uint32_t, kBodyHotColumnAlign> m_collision_group;
	core::AlignedBuffer<math::SimdDVec3, kBodyHotColumnAlign> m_internal_ang_mom;
	core::AlignedBuffer<double, kBodyHotColumnAlign> m_proper_time;
	core::AlignedBuffer<float, kBodyHotColumnAlign> m_surface_temp_k;
	core::AlignedBuffer<uint32_t, kBodyHotColumnAlign> m_solver_overrides;

	// Cold SoA columns
	core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> m_user_data;
	core::AlignedBuffer<float, BOIL_SIMD_ALIGN> m_sleep_timer;
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> m_island_id;

	// Dense active list & generational sparse-to-dense table
	core::AlignedBuffer<uint32_t, kBodyHotColumnAlign> m_dense_to_sparse;
	core::AlignedBuffer<uint32_t, kBodyHotColumnAlign> m_active_index_in_list;
	core::AlignedBuffer<uint32_t, kBodyHotColumnAlign> m_active_slots;
	core::AlignedBuffer<SparseSlot, BOIL_CACHE_LINE_SIZE> m_sparse_slots;
	uint32_t m_free_head = kInvalidIndex;
};

} // namespace boil::matter

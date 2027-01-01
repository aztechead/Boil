// Boil Physics Engine — Layer 3 Hierarchical Cosmic Reference Frame Tree
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/slot_map.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L3_matter/space_coord.hpp"

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <cstddef>

namespace boil::matter {

/// Kinematics of a reference frame expressed relative to its parent frame
/// (`parent == FrameHandle::invalid()` denotes the root inertial frame).
/// Translation (`local_origin`, `local_velocity`, `local_accel`) is expressed in the parent basis.
/// Rotation rates (`local_angular_vel`, `local_angular_accel`) are expressed in this frame's local basis.
struct FrameDesc {
	FrameHandle parent = FrameHandle::invalid();
	SpacePos local_origin = SpacePos::origin();
	math::SimdDVec3 local_velocity = math::SimdDVec3::zero();
	math::SimdDVec3 local_accel = math::SimdDVec3::zero();
	math::DQuat local_orientation = math::DQuat::identity();
	math::SimdDVec3 local_angular_vel = math::SimdDVec3::zero();
	math::SimdDVec3 local_angular_accel = math::SimdDVec3::zero();
};

/// World-space (or ancestor-relative) kinematic state composed top-down through the frame tree.
/// `vel` and `accel` are in the world/ancestor basis; `omega_local` and `alpha_local` are in this frame's local basis.
struct FrameWorldState {
	SpacePos origin = SpacePos::origin();
	math::SimdDVec3 vel = math::SimdDVec3::zero();
	math::SimdDVec3 accel = math::SimdDVec3::zero();
	math::DQuat orientation = math::DQuat::identity();
	math::SimdDVec3 omega_local = math::SimdDVec3::zero();
	math::SimdDVec3 alpha_local = math::SimdDVec3::zero();
};

/// Body kinematic state expressed in a specific reference frame's basis (for inertial-conserving rebase).
struct RebasedState {
	math::SimdDVec3 local_pos = math::SimdDVec3::zero();
	math::SimdDVec3 local_vel = math::SimdDVec3::zero();
	math::DQuat local_rot = math::DQuat::identity();
	math::SimdDVec3 local_omega = math::SimdDVec3::zero();
};

/// Hierarchical tree of moving, accelerating, and rotating reference frames (FRM-01..15).
/// Supports arbitrary nesting using coarse-cell + local-residual `SpacePos` coordinates and full FP64 `DQuat`.
class ReferenceFrameTree {
public:
	ReferenceFrameTree() noexcept = default;

	[[nodiscard]] ErrorCode try_reserve(std::size_t capacity) noexcept;

	/// Creates a new reference frame; validates finite inputs and parent liveness.
	[[nodiscard]] Result<FrameHandle> create_frame(const FrameDesc &desc) noexcept;

	/// Atomically reparents `child` under `new_parent` (invalid = root inertial frame).
	/// Rejects cycles cleanly without mutating the tree (FRM-08).
	[[nodiscard]] Result<void> reparent_frame(FrameHandle child, FrameHandle new_parent) noexcept;

	/// Destroys `handle`. If `detach_children` is false and live children exist, returns `InvalidState`.
	/// If `detach_children` is true, direct children are reparented to the root inertial frame.
	[[nodiscard]] Result<void> destroy_frame(FrameHandle handle, bool detach_children = false) noexcept;

	/// Updates the local kinematics (excluding parent link) of an existing frame.
	[[nodiscard]] Result<void> set_local_kinematics(
		FrameHandle handle,
		const SpacePos &local_origin,
		math::SimdDVec3 local_velocity,
		math::SimdDVec3 local_accel,
		math::DQuat local_orientation,
		math::SimdDVec3 local_angular_vel,
		math::SimdDVec3 local_angular_accel) noexcept;

	/// Bit-exact checkpoint restore for validated kinematics (preserves already-unit quaternion bits).
	[[nodiscard]] Result<void> restore_local_kinematics_exact(
		FrameHandle handle,
		const SpacePos &local_origin,
		math::SimdDVec3 local_velocity,
		math::SimdDVec3 local_accel,
		math::DQuat local_orientation,
		math::SimdDVec3 local_angular_vel,
		math::SimdDVec3 local_angular_accel) noexcept;

	/// Updates linear and angular velocities and accelerations of an existing frame (preserving pose and parent).
	[[nodiscard]] Result<void> set_frame_kinematics(
		FrameHandle frame,
		const math::SimdDVec3 &vel,
		const math::SimdDVec3 &acc,
		const math::SimdDVec3 &omega,
		const math::SimdDVec3 &alpha) noexcept;

	/// Updates local origin and orientation of an existing frame (preserving velocities, accelerations, and parent).
	[[nodiscard]] Result<void> set_frame_local_pose(
		FrameHandle frame,
		const SpacePos &origin,
		const math::DQuat &orientation) noexcept;

	/// Advances all frames over `dt` (seconds) using exact quadratic translation and FP64 midpoint rotation.
	[[nodiscard]] Result<void> advance_frames(double dt) noexcept;

	/// Composes full world-space kinematics top-down (`FrameHandle::invalid()` returns identity inertial root).
	[[nodiscard]] Result<FrameWorldState> world_state(FrameHandle frame) const noexcept;

	/// Transforms a local point `local_r` in `frame` to world `SpacePos`: `x = R + Q r`.
	[[nodiscard]] SpacePos to_world_point(FrameHandle frame, math::SimdDVec3 local_r) const noexcept;

	/// Transforms a local direction `local_dir` in `frame` to world basis: `d_w = Q d`.
	[[nodiscard]] math::SimdDVec3 to_world_direction(FrameHandle frame, math::SimdDVec3 local_dir) const noexcept;

	/// Transforms a local point velocity `(local_r, local_u)` to world basis: `v = R_dot + Q (u + Omega x r)` (FRM-05, ORB-17).
	[[nodiscard]] math::SimdDVec3 to_world_velocity(
		FrameHandle frame, math::SimdDVec3 local_r, math::SimdDVec3 local_u) const noexcept;

	/// Exact non-inertial fictitious acceleration in `frame`'s local basis (FRM-10..13):
	/// `-Q^T R_ddot - 2 Omega x u - Omega_dot x r - Omega x (Omega x r)`.
	[[nodiscard]] math::SimdDVec3 fictitious_acceleration(
		FrameHandle frame, math::SimdDVec3 local_r, math::SimdDVec3 local_u) const noexcept;

	/// Inertial-conserving state rebase from `from` into `to` via their nearest common ancestor (FRM-15).
	/// `FrameHandle::invalid()` denotes the root inertial frame.
	[[nodiscard]] Result<RebasedState> rebase_state(
		FrameHandle from, FrameHandle to, const RebasedState &in) const noexcept;

	[[nodiscard]] Result<FrameDesc> get_desc(FrameHandle frame) const noexcept;
	[[nodiscard]] Result<FrameHandle> parent_of(FrameHandle frame) const noexcept;
	[[nodiscard]] bool is_alive(FrameHandle frame) const noexcept;
	[[nodiscard]] std::size_t frame_count() const noexcept { return m_frames.size(); }
	[[nodiscard]] FrameHandle handle_at(std::size_t dense_index) const noexcept { return m_frames.handle_at(dense_index); }
	void clear() noexcept { m_frames.clear(); }

private:
	struct FrameNode {
		FrameHandle parent = FrameHandle::invalid();
		SpacePos local_origin = SpacePos::origin();
		math::SimdDVec3 local_velocity = math::SimdDVec3::zero();
		math::SimdDVec3 local_accel = math::SimdDVec3::zero();
		math::DQuat local_orientation = math::DQuat::identity();
		math::SimdDVec3 local_angular_vel = math::SimdDVec3::zero();
		math::SimdDVec3 local_angular_accel = math::SimdDVec3::zero();
	};

	[[nodiscard]] static bool validate_kinematics(
		const SpacePos &origin,
		math::SimdDVec3 vel,
		math::SimdDVec3 accel,
		math::DQuat ori,
		math::SimdDVec3 omega,
		math::SimdDVec3 alpha) noexcept;

	[[nodiscard]] static FrameWorldState compose_child(
		const FrameWorldState &parent, const FrameNode &child) noexcept;

	[[nodiscard]] Result<FrameWorldState> compose_chain_up_to(
		FrameHandle leaf, FrameHandle stop_exclusive) const noexcept;

	core::SlotMap<FrameHandle, FrameNode> m_frames;
};

} // namespace boil::matter

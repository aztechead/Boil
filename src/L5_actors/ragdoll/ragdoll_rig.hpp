// Boil Physics Engine — Layer 5 Articulated Ragdoll & Skeleton Pose Controller
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>
#include <boil/units.hpp>

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/space_coord.hpp"

#include <cstdint>
#include <span>

namespace boil::actors {

struct BoneSpec {
	int32_t parent_index = -1; // -1 for root; otherwise strictly < bone index
	math::SimdVec3 local_offset = math::SimdVec3::zero();
	math::SimdQuat local_rotation = math::SimdQuat::identity();
	float bone_length = 0.25f; // Capsule segment length between hemisphere centers (m)
	float bone_radius = 0.06f; // Capsule radius (m)
	float mass = 3.0f;         // Bone mass (kg)
	float swing_limit_rad = units::deg_to_rad(45.0f);
	float twist_limit_rad = units::deg_to_rad(30.0f);
	uint64_t user_tag = 0u;
};

/// Joint anchor & swing-twist limit specification emitted for L6_world to wire into ConstraintSolver
/// without introducing any sibling dependency between L5_actors and L5_domains.
struct RagdollJointSpec {
	uint32_t parent_bone = kInvalidIndex;
	uint32_t child_bone = kInvalidIndex;
	BodyHandle parent_body = BodyHandle::invalid();
	BodyHandle child_body = BodyHandle::invalid();
	math::SimdVec3 parent_local_anchor = math::SimdVec3::zero();
	math::SimdVec3 child_local_anchor = math::SimdVec3::zero();
	math::SimdVec3 twist_axis_parent = math::SimdVec3::unit_y();
	math::SimdVec3 twist_axis_child = math::SimdVec3::unit_y();
	float swing_limit_rad = units::deg_to_rad(45.0f);
	float twist_limit_rad = units::deg_to_rad(30.0f);
};

struct RagdollBoneState {
	BodyHandle body = BodyHandle::invalid();
	ShapeHandle shape = ShapeHandle::invalid();
	int32_t parent_index = -1;
	uint32_t collision_group = 0u;
};

enum class RagdollDriveMode : uint8_t {
	SoftPD = 0,        // Critically damped implicit velocity PD tracking
	HardKinematic = 1, // Direct pose write with finite-difference velocity
};

/// Multi-body articulated ragdoll rig creating capsule bones directly in BodyStore + ShapeStore
/// and emitting clean RagdollJointSpec records for L6_world constraint wiring.
class BOIL_EXPORT RagdollRig {
public:
	/// Legacy default layer constant kept for source compatibility; `create()` no longer
	/// overrides caller layers and instead assigns a unique per-ragdoll `collision_group`.
	static constexpr CollisionLayer kDefaultRagdollLayer = 62u;
	/// Reserved high collision-group namespace preventing ragdoll self-collision groups
	/// from ever colliding with user-assigned collision groups (`1, 2, 3, ...`).
	static constexpr uint32_t kReservedRagdollGroupBase = 0x8000'0000u;

	RagdollRig() noexcept = default;

	/// Validates bone hierarchy (single root at index 0, parent_index < self, positive mass/radius).
	[[nodiscard]] static Result<void> validate_specs(std::span<const BoneSpec> specs) noexcept;

	/// Populates a symmetric 16-bone humanoid hierarchy (Pelvis root, torso, head, 2x3 arm, 2x3 leg).
	static void build_humanoid_16_specs(core::AlignedBuffer<BoneSpec> &out_specs) noexcept;

	[[nodiscard]] static Result<RagdollRig> create(
		std::span<const BoneSpec> specs,
		const matter::SpacePos &root_pos,
		const math::DQuat &root_rot,
		matter::BodyStore &bodies,
		geom::ShapeStore &shapes,
		CollisionLayer layer = kDefaultLayer,
		CollisionMask mask = kAllLayersMask,
		bool self_collide = false,
		uint32_t collision_group = 0u) noexcept;

	[[nodiscard]] static Result<RagdollRig> create_humanoid_16(
		const matter::SpacePos &root_pos,
		const math::DQuat &root_rot,
		matter::BodyStore &bodies,
		geom::ShapeStore &shapes,
		CollisionLayer layer = kDefaultLayer,
		CollisionMask mask = kAllLayersMask,
		bool self_collide = false,
		uint32_t collision_group = 0u) noexcept;

	/// Drives bones toward target world-space rotations and positions using implicit velocity PD
	/// (`SoftPD`) or direct kinematic pose assignment (`HardKinematic`).
	void drive_to_pose(
		std::span<const math::DQuat> target_rotations,
		std::span<const matter::SpacePos> target_positions,
		double dt,
		float stiffness,
		matter::BodyStore &bodies,
		float damping_ratio = 1.0f,
		RagdollDriveMode mode = RagdollDriveMode::SoftPD) noexcept;

	/// Destroys all bone bodies and capsule shapes owned by this rig and clears internal buffers.
	void destroy_ragdoll(matter::BodyStore &bodies, geom::ShapeStore &shapes) noexcept;

	[[nodiscard]] uint32_t bone_count() const noexcept { return static_cast<uint32_t>(m_bones.size()); }
	[[nodiscard]] uint32_t joint_count() const noexcept { return static_cast<uint32_t>(m_joints.size()); }
	[[nodiscard]] uint32_t collision_group() const noexcept { return m_collision_group; }
	[[nodiscard]] bool empty() const noexcept { return m_bones.empty(); }
	[[nodiscard]] BodyHandle root_body() const noexcept {
		return m_bones.empty() ? BodyHandle::invalid() : m_bones[0].body;
	}
	[[nodiscard]] BodyHandle bone_body(uint32_t index) const noexcept {
		return (index < m_bones.size()) ? m_bones[index].body : BodyHandle::invalid();
	}
	[[nodiscard]] std::span<const RagdollBoneState> bones() const noexcept { return m_bones.span(); }
	[[nodiscard]] std::span<const BodyHandle> bone_bodies() const noexcept { return m_bone_bodies.span(); }
	[[nodiscard]] std::span<const ShapeHandle> bone_shapes() const noexcept { return m_bone_shapes.span(); }
	[[nodiscard]] std::span<const BoneSpec> specs() const noexcept { return m_specs.span(); }
	[[nodiscard]] std::span<const RagdollJointSpec> joint_specs() const noexcept { return m_joints.span(); }

private:
	core::AlignedBuffer<RagdollBoneState> m_bones;
	core::AlignedBuffer<BodyHandle> m_bone_bodies;
	core::AlignedBuffer<ShapeHandle> m_bone_shapes;
	core::AlignedBuffer<BoneSpec> m_specs;
	core::AlignedBuffer<RagdollJointSpec> m_joints;
	uint32_t m_collision_group = 0u;
};

} // namespace boil::actors

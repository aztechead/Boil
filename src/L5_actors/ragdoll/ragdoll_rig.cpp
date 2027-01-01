// Boil Physics Engine — Layer 5 Articulated Ragdoll & Skeleton Pose Controller
// SPDX-License-Identifier: MIT

#include "L5_actors/ragdoll/ragdoll_rig.hpp"

#include "L2_geometry/primitives.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace boil::actors {
namespace {

using geom::ConvexPrimitive;
using math::DQuat;
using math::SimdDVec3;
using math::SimdQuat;
using math::SimdVec3;
using matter::BodyCreateDesc;
using matter::BodyStore;
using matter::MotionType;
using matter::SpacePos;

[[nodiscard]] uint32_t allocate_ragdoll_collision_group() noexcept {
	static std::atomic<uint32_t> s_next_ragdoll_group{1u};
	uint32_t group = s_next_ragdoll_group.fetch_add(1u, std::memory_order_relaxed);
	while (group == 0u) {
		group = s_next_ragdoll_group.fetch_add(1u, std::memory_order_relaxed);
	}
	return group;
}

[[nodiscard]] SimdVec3 compute_capsule_inertia(float half_height, float radius, float mass) noexcept {
	const ConvexPrimitive prim = ConvexPrimitive::make_capsule(half_height, radius);
	const geom::MassProperties mp = geom::mass_properties(prim, 1.0f);
	float ix = 0.02f, iy = 0.02f, iz = 0.02f;
	if (mp.mass > 1.0e-6f) {
		const float scale = mass / mp.mass;
		ix = mp.inertia.c[0].x() * scale;
		iy = mp.inertia.c[1].y() * scale;
		iz = mp.inertia.c[2].z() * scale;
	} else {
		const float rough = 0.4f * mass * radius * radius;
		ix = iy = iz = rough;
	}
	// Stabilize ragdoll chain inertia (matching Jolt's RagdollSettings::Stabilize):
	// avoid extreme 300:1 inertia ratios on light end-effectors (hands/feet) that cause PGS buzz.
	const float max_i = std::max(0.025f, std::max(ix, std::max(iy, iz)));
	const float floor_i = std::max(0.015f, 0.5f * max_i);
	return SimdVec3(std::max(ix, floor_i), std::max(iy, floor_i), std::max(iz, floor_i));
}

[[nodiscard]] SimdDVec3 quat_error_rotvec(const DQuat &current, const DQuat &target) noexcept {
	DQuat q_err = target * current.conjugate();
	if (q_err.w() < 0.0) {
		q_err = DQuat(-q_err.x(), -q_err.y(), -q_err.z(), -q_err.w());
	}
	const SimdDVec3 imag = q_err.imaginary();
	const double sin_half_sq = imag.length_sq();
	if (sin_half_sq < 1.0e-16) {
		return imag * 2.0;
	}
	const double sin_half = std::sqrt(sin_half_sq);
	const double angle = 2.0 * std::atan2(sin_half, std::clamp(q_err.w(), -1.0, 1.0));
	return imag * (angle / sin_half);
}

void push_bone(
	core::AlignedBuffer<BoneSpec> &out,
	int32_t parent,
	SimdVec3 offset,
	SimdQuat rot,
	float length,
	float radius,
	float mass,
	float swing_deg,
	float twist_deg,
	uint64_t tag) noexcept {
	BoneSpec b{};
	b.parent_index = parent;
	b.local_offset = offset;
	b.local_rotation = rot.normalized_or_identity();
	b.bone_length = length;
	b.bone_radius = radius;
	b.mass = mass;
	b.swing_limit_rad = units::deg_to_rad(swing_deg);
	b.twist_limit_rad = units::deg_to_rad(twist_deg);
	b.user_tag = tag;
	(void)out.try_push_back(b);
}

} // namespace

Result<void> RagdollRig::validate_specs(std::span<const BoneSpec> specs) noexcept {
	if (specs.empty()) {
		return ErrorCode::InvalidArgument;
	}
	if (specs[0].parent_index != -1) {
		return ErrorCode::InvalidArgument;
	}
	for (uint32_t i = 0u; i < specs.size(); ++i) {
		const BoneSpec &s = specs[i];
		if (i > 0u) {
			if (s.parent_index < 0 || static_cast<uint32_t>(s.parent_index) >= i) {
				return ErrorCode::InvalidArgument;
			}
		}
		if (!std::isfinite(s.mass) || s.mass <= 0.0f ||
		    !std::isfinite(s.bone_radius) || s.bone_radius <= 0.0f ||
		    !std::isfinite(s.bone_length) || s.bone_length < 0.0f ||
		    !std::isfinite(s.swing_limit_rad) || s.swing_limit_rad < 0.0f ||
		    !std::isfinite(s.twist_limit_rad) || s.twist_limit_rad < 0.0f ||
		    !s.local_offset.is_finite() || !s.local_rotation.is_finite()) {
			return ErrorCode::InvalidArgument;
		}
	}
	return Result<void>::success();
}

void RagdollRig::build_humanoid_16_specs(core::AlignedBuffer<BoneSpec> &out_specs) noexcept {
	out_specs.clear();
	(void)out_specs.try_reserve(16u);
	using math::SimdQuat;
	const SimdQuat id = SimdQuat::identity();
	const SimdQuat arm_l = SimdQuat::from_axis_angle(SimdVec3::unit_z(), units::deg_to_rad(90.0f));
	const SimdQuat arm_r = SimdQuat::from_axis_angle(SimdVec3::unit_z(), units::deg_to_rad(-90.0f));
	const SimdQuat foot = SimdQuat::from_axis_angle(SimdVec3::unit_x(), units::deg_to_rad(90.0f));

	// 0..3: Pelvis -> Spine -> Chest -> Head
	push_bone(out_specs, -1, SimdVec3(0.0f, 0.0f, 0.0f),   id, 0.14f, 0.13f, 11.0f,  0.0f,  0.0f, 0u);
	push_bone(out_specs,  0, SimdVec3(0.0f, 0.22f, 0.0f),  id, 0.18f, 0.12f, 10.0f, 35.0f, 25.0f, 1u);
	push_bone(out_specs,  1, SimdVec3(0.0f, 0.26f, 0.0f),  id, 0.22f, 0.14f, 14.0f, 35.0f, 30.0f, 2u);
	push_bone(out_specs,  2, SimdVec3(0.0f, 0.30f, 0.0f),  id, 0.10f, 0.10f,  5.0f, 50.0f, 45.0f, 3u);

	// 4..6: Left UpperArm -> Forearm -> Hand
	push_bone(out_specs,  2, SimdVec3(-0.30f, 0.10f, 0.0f), arm_l, 0.24f, 0.055f, 2.2f, 80.0f, 50.0f, 4u);
	push_bone(out_specs,  4, SimdVec3(0.0f, 0.28f, 0.0f),   id,    0.22f, 0.045f, 1.4f, 70.0f, 20.0f, 5u);
	push_bone(out_specs,  5, SimdVec3(0.0f, 0.22f, 0.0f),   id,    0.10f, 0.040f, 0.6f, 40.0f, 15.0f, 6u);

	// 7..9: Right UpperArm -> Forearm -> Hand
	push_bone(out_specs,  2, SimdVec3(0.30f, 0.10f, 0.0f),  arm_r, 0.24f, 0.055f, 2.2f, 80.0f, 50.0f, 7u);
	push_bone(out_specs,  7, SimdVec3(0.0f, 0.28f, 0.0f),   id,    0.22f, 0.045f, 1.4f, 70.0f, 20.0f, 8u);
	push_bone(out_specs,  8, SimdVec3(0.0f, 0.22f, 0.0f),   id,    0.10f, 0.040f, 0.6f, 40.0f, 15.0f, 9u);

	// 10..12: Left Thigh -> Shin -> Foot
	push_bone(out_specs,  0, SimdVec3(-0.11f, -0.32f, 0.0f), id,   0.34f, 0.075f, 7.0f, 65.0f, 30.0f, 10u);
	push_bone(out_specs, 10, SimdVec3(0.0f, -0.40f, 0.0f),   id,   0.34f, 0.060f, 3.8f, 65.0f, 10.0f, 11u);
	push_bone(out_specs, 11, SimdVec3(0.0f, -0.24f, 0.08f),  foot, 0.16f, 0.050f, 1.1f, 35.0f, 15.0f, 12u);

	// 13..15: Right Thigh -> Shin -> Foot
	push_bone(out_specs,  0, SimdVec3(0.11f, -0.32f, 0.0f),  id,   0.34f, 0.075f, 7.0f, 65.0f, 30.0f, 13u);
	push_bone(out_specs, 13, SimdVec3(0.0f, -0.40f, 0.0f),   id,   0.34f, 0.060f, 3.8f, 65.0f, 10.0f, 14u);
	push_bone(out_specs, 14, SimdVec3(0.0f, -0.24f, 0.08f),  foot, 0.16f, 0.050f, 1.1f, 35.0f, 15.0f, 15u);
}

Result<RagdollRig> RagdollRig::create(
	std::span<const BoneSpec> specs,
	const SpacePos &root_pos,
	const DQuat &root_rot,
	BodyStore &bodies,
	geom::ShapeStore &shapes,
	CollisionLayer layer,
	CollisionMask mask,
	bool self_collide) noexcept {
	if (const Result<void> v = validate_specs(specs); !v.ok()) {
		return v.error();
	}
	if (!root_pos.is_finite() || !root_rot.is_finite()) {
		return ErrorCode::InvalidArgument;
	}

	// Preserve caller layer/mask untouched; use a unique per-rig non-zero collision group so
	// bones within one ragdoll skip self-collision while distinct ragdolls always collide.
	const uint32_t collision_group = self_collide ? 0u : allocate_ragdoll_collision_group();

	RagdollRig rig;
	rig.m_collision_group = collision_group;
	if (const ErrorCode e = rig.m_bones.try_reserve(specs.size()); e != ErrorCode::Ok) return e;
	if (const ErrorCode e = rig.m_bone_bodies.try_reserve(specs.size()); e != ErrorCode::Ok) return e;
	if (const ErrorCode e = rig.m_bone_shapes.try_reserve(specs.size()); e != ErrorCode::Ok) return e;
	if (const ErrorCode e = rig.m_specs.try_reserve(specs.size()); e != ErrorCode::Ok) return e;
	if (const ErrorCode e = rig.m_joints.try_reserve(specs.size() - 1u); e != ErrorCode::Ok) return e;

	core::AlignedBuffer<SpacePos> world_pos;
	core::AlignedBuffer<DQuat> world_rot;
	if (const ErrorCode e = world_pos.try_reserve(specs.size()); e != ErrorCode::Ok) return e;
	if (const ErrorCode e = world_rot.try_reserve(specs.size()); e != ErrorCode::Ok) return e;

	const DQuat norm_root_rot = root_rot.normalized_or_identity();

	for (uint32_t i = 0u; i < specs.size(); ++i) {
		const BoneSpec &s = specs[i];
		const DQuat local_q = DQuat::from_quat_f32(s.local_rotation.normalized_or_identity());
		const SimdDVec3 local_off = SimdDVec3::from_vec3f(s.local_offset);

		SpacePos bone_p = root_pos;
		DQuat bone_q = norm_root_rot;
		if (i == 0u) {
			bone_p = root_pos.translated(norm_root_rot.rotate(local_off));
			bone_q = (norm_root_rot * local_q).normalized();
		} else {
			const uint32_t p_idx = static_cast<uint32_t>(s.parent_index);
			bone_p = world_pos[p_idx].translated(world_rot[p_idx].rotate(local_off));
			bone_q = (world_rot[p_idx] * local_q).normalized();
		}

		const float half_height = std::max(0.0f, 0.5f * s.bone_length);
		const Result<ShapeHandle> shape_res = shapes.add_primitive(ConvexPrimitive::make_capsule(half_height, s.bone_radius));
		if (!shape_res.ok()) {
			rig.destroy_ragdoll(bodies, shapes);
			return shape_res.error();
		}

		BodyCreateDesc bd{};
		bd.position = bone_p;
		bd.rotation = bone_q;
		bd.shape = shape_res.value();
		bd.layer = layer;
		bd.mask = mask;
		bd.collision_group = collision_group;
		bd.motion_type = MotionType::Dynamic;
		bd.mass = s.mass;
		bd.inertia_diag = compute_capsule_inertia(half_height, s.bone_radius, s.mass);
		bd.linear_damping = 0.12f;
		bd.angular_damping = 0.35f;
		bd.user_data = s.user_tag;

		const Result<BodyHandle> body_res = bodies.create(bd);
		if (!body_res.ok()) {
			(void)shapes.remove(shape_res.value());
			rig.destroy_ragdoll(bodies, shapes);
			return body_res.error();
		}

		(void)world_pos.try_push_back(bone_p);
		(void)world_rot.try_push_back(bone_q);
		(void)rig.m_bones.try_push_back(RagdollBoneState{body_res.value(), shape_res.value(), s.parent_index, collision_group});
		(void)rig.m_bone_bodies.try_push_back(body_res.value());
		(void)rig.m_bone_shapes.try_push_back(shape_res.value());
		(void)rig.m_specs.try_push_back(s);

		if (i > 0u) {
			const uint32_t p_idx = static_cast<uint32_t>(s.parent_index);
			const SimdVec3 half_off = s.local_offset * 0.5f;
			const SimdVec3 child_anchor = local_q.inv_rotate(SimdDVec3::from_vec3f(-half_off)).to_vec3f();
			const SimdVec3 twist_parent = local_q.rotate(SimdDVec3::unit_y()).to_vec3f();

			RagdollJointSpec js{};
			js.parent_bone = p_idx;
			js.child_bone = i;
			js.parent_body = rig.m_bones[p_idx].body;
			js.child_body = body_res.value();
			js.parent_local_anchor = half_off;
			js.child_local_anchor = child_anchor;
			js.twist_axis_parent = twist_parent;
			js.twist_axis_child = SimdVec3::unit_y();
			js.swing_limit_rad = s.swing_limit_rad;
			js.twist_limit_rad = s.twist_limit_rad;
			(void)rig.m_joints.try_push_back(js);
		}
	}

	return rig;
}

Result<RagdollRig> RagdollRig::create_humanoid_16(
	const SpacePos &root_pos,
	const DQuat &root_rot,
	BodyStore &bodies,
	geom::ShapeStore &shapes,
	CollisionLayer layer,
	CollisionMask mask,
	bool self_collide) noexcept {
	core::AlignedBuffer<BoneSpec> specs;
	build_humanoid_16_specs(specs);
	return create(specs.span(), root_pos, root_rot, bodies, shapes, layer, mask, self_collide);
}

void RagdollRig::drive_to_pose(
	std::span<const DQuat> target_rotations,
	std::span<const SpacePos> target_positions,
	double dt,
	float stiffness,
	BodyStore &bodies,
	float damping_ratio,
	RagdollDriveMode mode) noexcept {
	const std::size_t n = std::min({m_bones.size(), target_rotations.size(), target_positions.size()});
	if (n == 0u || dt <= 0.0) {
		return;
	}

	const double omega_n = static_cast<double>(std::max(0.0f, stiffness));
	const double zeta = static_cast<double>(std::max(0.0f, damping_ratio));
	const double kp = omega_n * omega_n;
	const double kd = 2.0 * zeta * omega_n;
	const double inv_denom = 1.0 / (1.0 + kd * dt + kp * dt * dt);

	for (std::size_t i = 0u; i < n; ++i) {
		const BodyHandle bh = m_bones[i].body;
		if (!bodies.is_alive(bh)) {
			continue;
		}
		const uint32_t slot = bodies.slot_of(bh);
		const uint8_t mtype = bodies.motion_types()[slot];
		if (mtype == static_cast<uint8_t>(MotionType::Static)) {
			continue;
		}

		const SpacePos cur_pos = bodies.positions()[slot];
		const DQuat cur_rot = bodies.rotations()[slot];
		SpacePos tgt_pos = target_positions[i];
		const DQuat raw_tgt_rot = target_rotations[i];
		if (!tgt_pos.is_finite() || !raw_tgt_rot.is_finite() || raw_tgt_rot.length_sq() <= 1.0e-24) {
			continue;
		}
		tgt_pos.canonicalize();
		const DQuat tgt_rot = raw_tgt_rot.normalized();
		const SimdDVec3 dp = tgt_pos - cur_pos;
		const SimdDVec3 rot_err = quat_error_rotvec(cur_rot, tgt_rot);
		if (!dp.is_finite() || !rot_err.is_finite()) {
			continue;
		}

		if (mode == RagdollDriveMode::HardKinematic) {
			bodies.linear_velocities()[slot] = dp / dt;
			bodies.angular_velocities()[slot] = rot_err / dt;
			bodies.positions()[slot] = tgt_pos;
			bodies.rotations()[slot] = tgt_rot;
			(void)bodies.activate(bh);
			continue;
		}

		if (omega_n <= 0.0) {
			continue;
		}
		const SimdDVec3 v_cur = bodies.linear_velocities()[slot];
		const SimdDVec3 w_cur = bodies.angular_velocities()[slot];
		bodies.linear_velocities()[slot] = (v_cur + dp * (kp * dt)) * inv_denom;
		bodies.angular_velocities()[slot] = (w_cur + rot_err * (kp * dt)) * inv_denom;
		(void)bodies.activate(bh);
	}
}

void RagdollRig::destroy_ragdoll(BodyStore &bodies, geom::ShapeStore &shapes) noexcept {
	for (const RagdollBoneState &bone : m_bones) {
		if (bone.body.is_valid()) {
			(void)bodies.destroy(bone.body);
		}
		if (bone.shape.is_valid()) {
			(void)shapes.remove(bone.shape);
		}
	}
	m_bones.clear();
	m_bone_bodies.clear();
	m_bone_shapes.clear();
	m_specs.clear();
	m_joints.clear();
	m_collision_group = 0u;
}

} // namespace boil::actors

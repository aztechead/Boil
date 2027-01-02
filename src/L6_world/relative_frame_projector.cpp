// Boil Physics Engine — Layer 6 Space-Physics Relative-Frame Projector Implementation
// SPDX-License-Identifier: MIT

#include "L6_world/relative_frame_projector.hpp"

#include <algorithm>
#include <cmath>

namespace boil::world {

namespace {

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_linear_dof(
	const math::SimdDVec3 &v, uint8_t dof_mask) noexcept {
	return math::SimdDVec3(
		(dof_mask & matter::kDofTx) != 0u ? v.x() : 0.0,
		(dof_mask & matter::kDofTy) != 0u ? v.y() : 0.0,
		(dof_mask & matter::kDofTz) != 0u ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_angular_dof(
	const math::SimdDVec3 &v, uint8_t dof_mask) noexcept {
	return math::SimdDVec3(
		(dof_mask & matter::kDofRx) != 0u ? v.x() : 0.0,
		(dof_mask & matter::kDofRy) != 0u ? v.y() : 0.0,
		(dof_mask & matter::kDofRz) != 0u ? v.z() : 0.0);
}

} // namespace

math::SimdMat44 RelativeFrameProjector::compute_world_inv_inertia(
	const math::SimdQuat &rot,
	const math::SimdVec3 &inv_inertia_diag) noexcept {
	const math::SimdMat44 r = math::SimdMat44::from_quat(rot);
	const math::SimdMat44 scaled(
		r.c[0] * inv_inertia_diag.x(),
		r.c[1] * inv_inertia_diag.y(),
		r.c[2] * inv_inertia_diag.z(),
		math::SimdVec4(0.0f, 0.0f, 0.0f, 1.0f));
	return scaled * r.transposed_3x3();
}

matter::LocalSolverBody RelativeFrameProjector::project_body(
	uint32_t body_slot,
	const matter::BodyStore &bodies,
	const matter::SpacePos &origin_pos,
	const math::SimdDVec3 &origin_vel,
	const math::SimdDVec3 &grav_delta_v) noexcept {
	matter::LocalSolverBody out{};
	if (body_slot >= bodies.size()) {
		return out;
	}

	const matter::SpacePos body_pos = bodies.positions()[body_slot];
	const math::DQuat body_rot = bodies.rotations()[body_slot];
	const math::SimdDVec3 body_vel = bodies.linear_velocities()[body_slot];
	const math::SimdDVec3 body_omega = bodies.angular_velocities()[body_slot];
	const uint8_t mtype = bodies.motion_types()[body_slot];
	const uint8_t dof = bodies.dof_masks()[body_slot];
	const math::SimdQuat rot_f32 = body_rot.to_quat_f32();

	out.pos = (body_pos - origin_pos).to_vec3f();
	out.vel = (body_vel - origin_vel).to_vec3f();
	out.omega = body_omega.to_vec3f();
	out.rot = rot_f32;
	out.body_slot = body_slot;
	out.motion_type = mtype;
	out.dof_mask = dof;

	if (mtype == static_cast<uint8_t>(matter::MotionType::Dynamic)) {
		const math::SimdVec3 inv_i = bodies.inv_inertia_diags()[body_slot];
		const math::SimdQuat i_rot = bodies.inertia_rots()[body_slot];
		const math::SimdQuat q_eff = (i_rot.x() == 0.0f && i_rot.y() == 0.0f && i_rot.z() == 0.0f)
			? rot_f32
			: (rot_f32 * i_rot).normalized();
		out.grav_delta_v = mask_linear_dof(grav_delta_v, dof).to_vec3f();
		out.inertia_rot = i_rot;
		out.inv_inertia_diag = inv_i;
		out.inv_mass = static_cast<float>(bodies.inv_masses()[body_slot]);
		out.world_inv_inertia = compute_world_inv_inertia(q_eff, inv_i);
	} else {
		out.grav_delta_v = math::SimdVec3::zero();
		out.inertia_rot = math::SimdQuat::identity();
		out.inv_inertia_diag = math::SimdVec3::zero();
		out.inv_mass = 0.0f;
		out.world_inv_inertia = math::SimdMat44::zero();
	}
	return out;
}

void RelativeFrameProjector::project_manifold_to_origin(
	spatial::ContactManifold &manifold,
	const matter::SpacePos &target_origin) noexcept {
	if (manifold.base_origin == target_origin) {
		return;
	}
	const math::SimdVec3 shift = (manifold.base_origin - target_origin).to_vec3f();
	const uint32_t count = std::min(manifold.point_count, spatial::ContactManifold::kMaxPoints);
	for (uint32_t p = 0u; p < count; ++p) {
		manifold.points[p].local_a += shift;
		manifold.points[p].local_b += shift;
	}
	manifold.base_origin = target_origin;
}

Result<void> RelativeFrameProjector::project_island_to_local(
	const matter::IslandSlice &island,
	std::span<const uint32_t> all_body_slots,
	const matter::BodyStore &bodies,
	std::span<const uint32_t> all_contact_indices,
	std::span<spatial::ContactManifold> manifolds,
	std::span<matter::LocalSolverBody> out_bodies,
	std::span<const math::SimdDVec3> grav_accels,
	double dt) noexcept {
	if (island.body_offset > all_body_slots.size() ||
	    island.body_count > all_body_slots.size() - island.body_offset) {
		return ErrorCode::InvalidArgument;
	}
	if (island.contact_offset > all_contact_indices.size() ||
	    island.contact_count > all_contact_indices.size() - island.contact_offset) {
		return ErrorCode::InvalidArgument;
	}
	if (out_bodies.size() < island.body_count) {
		return ErrorCode::InvalidArgument;
	}

	const bool use_grav = (!grav_accels.empty() && dt > 0.0);
	const std::size_t body_count = bodies.size();
	for (uint32_t i = 0u; i < island.body_count; ++i) {
		const uint32_t slot = all_body_slots[island.body_offset + i];
		if (slot >= body_count) {
			return ErrorCode::InvalidHandle;
		}
		const math::SimdDVec3 g_dv = (use_grav && slot < grav_accels.size())
			? (grav_accels[slot] * dt)
			: math::SimdDVec3::zero();
		out_bodies[i] = project_body(slot, bodies, island.origin_pos, island.origin_vel, g_dv);
	}

	for (uint32_t i = 0u; i < island.contact_count; ++i) {
		const uint32_t manifold_idx = all_contact_indices[island.contact_offset + i];
		if (manifold_idx >= manifolds.size()) {
			return ErrorCode::InvalidArgument;
		}
		project_manifold_to_origin(manifolds[manifold_idx], island.origin_pos);
	}

	return Result<void>::success();
}

Result<void> RelativeFrameProjector::integrate_and_writeback_island(
	const matter::IslandSlice &island,
	std::span<const matter::LocalSolverBody> local_bodies,
	std::span<const math::SimdVec3> local_pos_deltas,
	double dt,
	matter::BodyStore &bodies) noexcept {
	if (!std::isfinite(dt) || dt < 0.0 || !island.origin_vel.is_finite()) {
		return ErrorCode::InvalidArgument;
	}
	if (local_bodies.size() < island.body_count) {
		return ErrorCode::InvalidArgument;
	}
	if (!local_pos_deltas.empty() && local_pos_deltas.size() < island.body_count) {
		return ErrorCode::InvalidArgument;
	}

	const std::size_t store_size = bodies.size();
	const auto motion_types = bodies.motion_types();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	// Validate all entries before mutating BodyStore so errors leave state untouched.
	for (uint32_t i = 0u; i < island.body_count; ++i) {
		const matter::LocalSolverBody &local = local_bodies[i];
		if (local.body_slot >= store_size) {
			return ErrorCode::InvalidHandle;
		}
		if (motion_types[local.body_slot] != kDynamic) {
			continue;
		}
		if (!local.vel.is_finite() || !local.omega.is_finite()) {
			return ErrorCode::InvalidArgument;
		}
		if (!local_pos_deltas.empty() && !local_pos_deltas[i].is_finite()) {
			return ErrorCode::InvalidArgument;
		}
	}

	auto positions = bodies.positions();
	auto rotations = bodies.rotations();
	auto lin_vels = bodies.linear_velocities();
	auto ang_vels = bodies.angular_velocities();
	const auto dof_masks = bodies.dof_masks();

	const math::SimdDVec3 origin_disp = island.origin_vel * dt;

	for (uint32_t i = 0u; i < island.body_count; ++i) {
		const matter::LocalSolverBody &local = local_bodies[i];
		const uint32_t slot = local.body_slot;
		if (motion_types[slot] != kDynamic) {
			continue;
		}

		const uint8_t dof = dof_masks[slot];
		const math::SimdDVec3 local_vel_d = math::SimdDVec3::from_vec3f(local.vel);
		const math::SimdDVec3 body_vel_f64 = mask_linear_dof(island.origin_vel + local_vel_d, dof);
		const math::SimdDVec3 omega_f64 = mask_angular_dof(math::SimdDVec3::from_vec3f(local.omega), dof);
		const math::SimdDVec3 local_disp_d = local_pos_deltas.empty()
			? (local_vel_d * dt)
			: math::SimdDVec3::from_vec3f(local_pos_deltas[i]);
		const math::SimdDVec3 total_disp = mask_linear_dof(origin_disp + local_disp_d, dof);

		lin_vels[slot] = body_vel_f64;
		ang_vels[slot] = omega_f64;
		positions[slot].advance(total_disp);
		if (dt > 0.0 && omega_f64.length_sq() > 0.0) {
			rotations[slot] = rotations[slot].integrate_angular_velocity(omega_f64, dt);
		}
	}

	return Result<void>::success();
}

} // namespace boil::world

// Boil Physics Engine — Layer 6 Space-Physics Relative-Frame Projector
// SPDX-License-Identifier: MIT

#pragma once

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <cstdint>
#include <span>

namespace boil::world {

/// Projects FP64 interstellar BodyStore state and ContactManifolds into an island-local meter-scale
/// FP32 NEON solver frame (with cached world-space inverse inertia tensor), and integrates solved
/// FP32 deltas back into full FP64 SpacePos / DQuat / SimdDVec3 without catastrophic cancellation.
class RelativeFrameProjector {
public:
	/// Computes cached world-space inverse inertia tensor `R * diag(inv_I) * R^T` via NEON.
	[[nodiscard]] static math::SimdMat44 compute_world_inv_inertia(
		const math::SimdQuat &rot,
		const math::SimdVec3 &inv_inertia_diag) noexcept;

	/// Projects a single BodyStore slot into `LocalSolverBody` relative to `(origin_pos, origin_vel)`.
	[[nodiscard]] static matter::LocalSolverBody project_body(
		uint32_t body_slot,
		const matter::BodyStore &bodies,
		const matter::SpacePos &origin_pos,
		const math::SimdDVec3 &origin_vel,
		const math::SimdDVec3 &grav_delta_v = math::SimdDVec3::zero()) noexcept;

	/// Re-anchors a contact manifold's `local_a`/`local_b` points from `manifold.base_origin`
	/// into `target_origin` using exact `SpacePos` cell-first subtraction.
	static void project_manifold_to_origin(
		spatial::ContactManifold &manifold,
		const matter::SpacePos &target_origin) noexcept;

	/// Projects all bodies in `island` into `out_bodies` and re-anchors all island contact manifolds
	/// into `island.origin_pos`. `out_bodies` must contain at least `island.body_count` entries.
	/// When `grav_accels` is non-empty and `dt > 0`, populates each dynamic body's `grav_delta_v`.
	[[nodiscard]] static Result<void> project_island_to_local(
		const matter::IslandSlice &island,
		std::span<const uint32_t> all_body_slots,
		const matter::BodyStore &bodies,
		std::span<const uint32_t> all_contact_indices,
		std::span<spatial::ContactManifold> manifolds,
		std::span<matter::LocalSolverBody> out_bodies,
		std::span<const math::SimdDVec3> grav_accels = {},
		double dt = 0.0) noexcept;

	/// Integrates solved FP32 local velocities and optional local position deltas back into `BodyStore`
	/// FP64 state:
	///   vel_f64 = origin_vel + SimdDVec3::from_vec3f(local.vel)
	///   pos.advance(origin_vel * dt + SimdDVec3::from_vec3f(local_pos_delta))
	///   rot = DQuat::integrate_angular_velocity(rot, omega_f64, dt)
	/// If `local_pos_deltas` is empty, `SimdDVec3::from_vec3f(local.vel) * dt` is used per body.
	/// Strictly respects `dof_mask` and skips Static/Kinematic bodies cleanly.
	[[nodiscard]] static Result<void> integrate_and_writeback_island(
		const matter::IslandSlice &island,
		std::span<const matter::LocalSolverBody> local_bodies,
		std::span<const math::SimdVec3> local_pos_deltas,
		double dt,
		matter::BodyStore &bodies) noexcept;
};

} // namespace boil::world

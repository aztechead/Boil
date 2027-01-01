// Boil Physics Engine — Layer 4 Opt-In Per-Body Swept Continuous Collision Detection
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L2_geometry/shape_types.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/space_coord.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <cstdint>

namespace boil::spatial {

/// Opt-in per-body swept CCD (zero whole-world rollbacks, zero cost on discrete/slow bodies).
/// Subtracts coarse SpacePos coordinates before invoking local FP32 GJK/EPA/mesh/HF/SDF sweeps
/// so hypervelocity impacts preserve sub-millimeter precision at interstellar coordinates.
class SweptCcd {
public:
	/// Conservative swept SpaceBounds over [0, dt] including rotational arc inflation r_max * |omega| * dt.
	[[nodiscard]] static SpaceBounds compute_swept_bounds(
		const matter::SpacePos &pos,
		const math::DQuat &rot,
		math::SimdDVec3 lin_vel,
		math::SimdDVec3 ang_vel,
		double dt,
		const geom::LocalBounds &local_bounds) noexcept;

	/// Returns true ONLY for non-static MotionQuality::LinearCast bodies whose linear travel
	/// exceeds 0.5 * inner_radius over `dt` (and whose shape has inner_radius > 0).
	[[nodiscard]] static bool needs_ccd(
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		uint32_t slot,
		double dt) noexcept;

	/// Sweeps body `slot_a` against `slot_b` over [0, dt] using exact relative SpacePos coordinates.
	/// Normal always points from `slot_a` -> `slot_b`. Distinguishes outward `initial_overlap`
	/// (`initial_overlap == true, hit == false`) from true impacts (`hit == true`).
	[[nodiscard]] static CcdHit sweep_body_pair(
		uint32_t slot_a,
		uint32_t slot_b,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		double dt) noexcept;

	/// Fast overload reusing caller-cached `SpaceBounds` and early-out `max_t` tightening,
	/// eliminating per-pair quaternion rotations in the swept broadphase slab test.
	[[nodiscard]] static CcdHit sweep_body_pair(
		uint32_t slot_a,
		uint32_t slot_b,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		double dt,
		const SpaceBounds &bounds_a,
		const SpaceBounds &bounds_b,
		double max_t) noexcept;

	/// Sweeps a free convex primitive starting at `start_a` with orientation `rot_a` and displacement `disp_a`
	/// against body `slot_b` over fraction [0, max_t]. Normal points from `shape_a` -> `slot_b`.
	[[nodiscard]] static CcdHit sweep_convex_against_body(
		const geom::ConvexPrimitive &shape_a,
		const matter::SpacePos &start_a,
		const math::DQuat &rot_a,
		math::SimdDVec3 disp_a,
		uint32_t slot_b,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		double max_t = 1.0) noexcept;

	/// Advances a fast body safely to just before TOI (time-stealing) and applies a two-body normal
	/// impulse with `restitution` in [0, 1]. When `swept_vel_override` is non-null, positional advancement
	/// uses `*swept_vel_override` while impulse evaluation uses live velocities (preventing double impulses
	/// on mutual dynamic-dynamic LinearCast hits and preventing unswept teleportation).
	static bool resolve_ccd_time_steal(
		uint32_t slot,
		const CcdHit &hit,
		matter::BodyStore &bodies,
		double dt,
		float linear_slop_fraction = 0.25f,
		float restitution = 0.0f,
		const math::SimdDVec3 *swept_vel_override = nullptr,
		const math::SimdDVec3 *other_swept_vel = nullptr,
		bool enable_relativity = false,
		double speed_of_light = units::kSpeedOfLight) noexcept;
};

} // namespace boil::spatial

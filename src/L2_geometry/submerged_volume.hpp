// Boil Physics Engine — Layer 2 Exact Polyhedral Submerged Volume & Center of Buoyancy
// SPDX-License-Identifier: MIT

#pragma once

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_store.hpp"

#include <boil/handles.hpp>
#include <boil/platform.hpp>

namespace boil::geom {

/// Result of exact Archimedes half-space clipping against a water surface plane
/// defined by `dot(x - surface_point_rel, surface_normal) <= 0` in origin-relative world axes.
struct SubmergedVolumeResult {
	double total_volume_m3 = 0.0;
	double submerged_volume_m3 = 0.0;
	math::SimdDVec3 cob_rel = math::SimdDVec3::zero(); ///< World-axis offset from shape origin (COM).
};

/// Computes total volume, submerged volume, and center of buoyancy (relative to `shape` origin)
/// for any shape in `shapes` clipped against `dot(x - surface_point_rel, surface_normal_unit) <= 0`.
/// Exact for Sphere/Ellipsoid, Box, ConvexHull, and dry/fully-submerged curved primitives; uses
/// volume-matched polyhedra (16-gon frustum / 12-meridian capsule) for partially submerged curved shapes.
/// Zero heap allocations; exact FP64 affine transform composition (handles anisotropic and reflected scales).
[[nodiscard]] BOIL_EXPORT SubmergedVolumeResult compute_shape_submerged_volume(
	const ShapeStore &shapes,
	ShapeHandle shape,
	const math::DQuat &shape_rotation,
	const math::SimdDVec3 &surface_point_rel,
	const math::SimdDVec3 &surface_normal_unit) noexcept;

} // namespace boil::geom

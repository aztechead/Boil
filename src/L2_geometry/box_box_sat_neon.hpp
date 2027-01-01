// Boil Physics Engine — Layer 2 Algebraic 4-Wide NEON Box-Box SAT & 2D Face Clipping
// SPDX-License-Identifier: MIT

#pragma once

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/shape_types.hpp"

#include <boil/platform.hpp>

#include <cstdint>

namespace boil::geom {

/// Algebraic 4-wide NEON 15-axis sharp box-box SAT with 2D reference-face clipping,
/// 2D Gregorius 4-point reduction, and exact canonical 32-bit topological feature IDs.
/// Assumes `tf_a` and `tf_b` hold orthonormal upper-left 3x3 rotation columns.
[[nodiscard]] ContactPatch collide_box_box_sat_neon(
	const BoxDesc &a,
	const math::SimdMat44 &tf_a,
	const BoxDesc &b,
	const math::SimdMat44 &tf_b,
	float contact_slop = 1.0e-3f) noexcept;

/// Shared sharp/rounded algebraic 4-wide NEON 15-axis box-box SAT (`CoreBox ⊕ Sphere(r)`).
/// Returns false only when rounded corner/rim-only geometry requires GJK+EPA fallback.
/// For sharp boxes (`ra == 0 && rb == 0`), always returns true.
[[nodiscard]] bool collide_box_box_rounded_sat_neon(
	const BoxDesc &a,
	const math::SimdMat44 &tf_a,
	const BoxDesc &b,
	const math::SimdMat44 &tf_b,
	float contact_slop,
	ContactPatch &out_patch) noexcept;

} // namespace boil::geom

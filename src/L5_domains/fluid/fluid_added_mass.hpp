// Boil Physics Engine — Layer 5 Geometry-Derived Potential-Flow Water Added Mass
// SPDX-License-Identifier: MIT

#pragma once

#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_store.hpp"

#include <boil/platform.hpp>

namespace boil::fluid {

/// Estimates diagonal translational added mass (kg) and rotational added inertia (kg*m^2)
/// in body-local axes using Lamb (1932) potential-flow closed-form formulas:
///   - Sphere: exact m_a = 0.5 * rho_f * (4/3 * pi * R^3), I_a = 0.
///   - Box / Capsule / Cylinder / Hull / Compound: equivalent triaxial ellipsoid semi-axes
///     with Lamb's elliptic-integral factors (k_x, k_y, k_z) and (k'_xx, k'_yy, k'_zz).
BOIL_EXPORT void estimate_added_mass_and_inertia(
	const geom::ShapeStore &shapes,
	ShapeHandle shape,
	float fluid_density_kg_m3,
	math::SimdVec3 &out_added_mass_diag,
	math::SimdVec3 &out_added_inertia_diag) noexcept;

} // namespace boil::fluid

// Boil Physics Engine — Layer 0 SI Physical Units & Cosmic Constants
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>

namespace boil::units {

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr float kPiF = 3.14159265358979323846f;
inline constexpr double kTwoPi = 6.28318530717958647692;
inline constexpr float kTwoPiF = 6.28318530717958647692f;

/// Standard physical constants (SI: meters, kilograms, seconds, radians)
inline constexpr double kGravitationalConstant = 6.67430e-11;     // m^3 / (kg * s^2)
inline constexpr double kGravityEarth = 9.80665;                  // m / s^2
inline constexpr double kEarthRadiusMeters = 6'371'000.0;         // m
inline constexpr double kEarthMassKg = 5.97219e24;                // kg
inline constexpr double kAstronomicalUnitMeters = 1.495978707e11; // m
inline constexpr double kSpeedOfLight = 299'792'458.0;            // m / s

/// Fluid & atmosphere reference constants (SI)
inline constexpr double kSeaLevelAirDensity = 1.225;              // kg / m^3
inline constexpr double kEarthScaleHeight = 8'500.0;              // m
inline constexpr double kWaterDensity = 998.2;                    // kg / m^3
inline constexpr double kSeaWaterDensity = 1'025.0;               // kg / m^3

[[nodiscard]] constexpr float deg_to_rad(float deg) noexcept { return deg * (kPiF / 180.0f); }
[[nodiscard]] constexpr float rad_to_deg(float rad) noexcept { return rad * (180.0f / kPiF); }
[[nodiscard]] constexpr double deg_to_rad(double deg) noexcept { return deg * (kPi / 180.0); }
[[nodiscard]] constexpr double rad_to_deg(double rad) noexcept { return rad * (180.0 / kPi); }

} // namespace boil::units

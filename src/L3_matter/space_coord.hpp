// Boil Physics Engine — Layer 3 Interstellar-Scale Space Coordinates (Coarse Cell + Local Residual)
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>
#include <boil/types.hpp>

#include "L1_substrate/math_simd.hpp"

#include <cmath>
#include <cstdint>
#include <limits>

namespace boil::matter {

/// Canonical power-of-two cell size (4096 m): local residual stays in [-2048, 2048) m.
/// Supports +/- 3.7e22 m (~4 million light-years) with exact sub-millimeter local separation (NUM-10, NUM-11).
inline constexpr double kSpaceCellSize = 4096.0;
inline constexpr double kSpaceHalfCell = 2048.0;
inline constexpr double kSpaceInvCellSize = 1.0 / 4096.0;

/// Overflow-safe signed 64-bit addition (returns false on overflow without signed UB).
[[nodiscard]] inline bool checked_add_i64(int64_t a, int64_t b, int64_t &out) noexcept {
	return !__builtin_add_overflow(a, b, &out);
}

/// Saturating signed 64-bit addition (clamps to [INT64_MIN, INT64_MAX] without signed UB).
[[nodiscard]] inline int64_t saturating_add_i64(int64_t a, int64_t b) noexcept {
	int64_t out = 0;
	if (__builtin_add_overflow(a, b, &out)) {
		return (b >= 0) ? std::numeric_limits<int64_t>::max() : std::numeric_limits<int64_t>::min();
	}
	return out;
}

struct alignas(16) SpacePos {
	int64_t cx = 0;
	int64_t cy = 0;
	int64_t cz = 0;
	double lx = 0.0;
	double ly = 0.0;
	double lz = 0.0;

	[[nodiscard]] static constexpr SpacePos origin() noexcept { return SpacePos{}; }

	[[nodiscard]] static SpacePos from_dvec3(math::SimdDVec3 p) noexcept {
		SpacePos out{};
		out.lx = p.x();
		out.ly = p.y();
		out.lz = p.z();
		out.canonicalize();
		return out;
	}

	[[nodiscard]] static SpacePos from_cell_and_local(
		int64_t cell_x, int64_t cell_y, int64_t cell_z,
		double local_x, double local_y, double local_z) noexcept {
		SpacePos out{cell_x, cell_y, cell_z, local_x, local_y, local_z};
		out.canonicalize();
		return out;
	}

	void canonicalize() noexcept {
		auto norm_axis = [](int64_t &c, double &l) noexcept {
			if (!std::isfinite(l)) {
				return;
			}
			if (l >= kSpaceHalfCell || l < -kSpaceHalfCell) {
				const double shift = std::floor((l + kSpaceHalfCell) * kSpaceInvCellSize);
				if (!std::isfinite(shift) || std::abs(shift) >= 9.0e18) {
					return;
				}
				const int64_t dc = static_cast<int64_t>(shift);
				int64_t next_c = 0;
				if (!checked_add_i64(c, dc, next_c)) {
					return;
				}
				c = next_c;
				l -= static_cast<double>(dc) * kSpaceCellSize;
			}
		};
		norm_axis(cx, lx);
		norm_axis(cy, ly);
		norm_axis(cz, lz);
	}

	void advance(math::SimdDVec3 delta) noexcept {
		lx += delta.x();
		ly += delta.y();
		lz += delta.z();
		canonicalize();
	}

	[[nodiscard]] SpacePos translated(math::SimdDVec3 delta) const noexcept {
		SpacePos copy = *this;
		copy.advance(delta);
		return copy;
	}

	/// Overflow-safe widened cell difference converted to double (avoids signed int64_t UB at extreme coordinates).
	[[nodiscard]] static constexpr double diff_cells_to_double(int64_t a, int64_t b) noexcept {
		if ((b < 0 && a > std::numeric_limits<int64_t>::max() + b) ||
		    (b > 0 && a < std::numeric_limits<int64_t>::min() + b)) {
			return static_cast<double>(a) - static_cast<double>(b);
		}
		return static_cast<double>(a - b);
	}

	/// Exact relative vector (this - other): subtracts integer cells BEFORE multiplying by 4096 m,
	/// preserving sub-millimeter precision even at 10^15 m from the global origin (NUM-11).
	[[nodiscard]] math::SimdDVec3 operator-(const SpacePos &other) const noexcept {
		const double dx = diff_cells_to_double(cx, other.cx) * kSpaceCellSize + (lx - other.lx);
		const double dy = diff_cells_to_double(cy, other.cy) * kSpaceCellSize + (ly - other.ly);
		const double dz = diff_cells_to_double(cz, other.cz) * kSpaceCellSize + (lz - other.lz);
		return math::SimdDVec3(dx, dy, dz);
	}

	[[nodiscard]] math::SimdDVec3 to_dvec3() const noexcept {
		return math::SimdDVec3(
			static_cast<double>(cx) * kSpaceCellSize + lx,
			static_cast<double>(cy) * kSpaceCellSize + ly,
			static_cast<double>(cz) * kSpaceCellSize + lz);
	}

	[[nodiscard]] Vec3d to_vec3d() const noexcept {
		const auto v = to_dvec3();
		return Vec3d{v.x(), v.y(), v.z()};
	}

	[[nodiscard]] bool is_finite() const noexcept {
		return std::isfinite(lx) && std::isfinite(ly) && std::isfinite(lz);
	}

	[[nodiscard]] bool operator==(const SpacePos &other) const noexcept {
		return cx == other.cx && cy == other.cy && cz == other.cz &&
		       lx == other.lx && ly == other.ly && lz == other.lz;
	}
};

} // namespace boil::matter

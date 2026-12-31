// Boil Physics Engine — Layer 0 Hermetic Public Value Types
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>

#include <cstdint>
#include <limits>

namespace boil {

struct Vec3f {
	float x = 0.0f;
	float y = 0.0f;
	float z = 0.0f;

	[[nodiscard]] constexpr bool operator==(const Vec3f &) const noexcept = default;
	[[nodiscard]] static constexpr Vec3f zero() noexcept { return Vec3f{0.0f, 0.0f, 0.0f}; }
};

struct Vec4f {
	float x = 0.0f;
	float y = 0.0f;
	float z = 0.0f;
	float w = 0.0f;

	[[nodiscard]] constexpr bool operator==(const Vec4f &) const noexcept = default;
	[[nodiscard]] static constexpr Vec4f zero() noexcept { return Vec4f{0.0f, 0.0f, 0.0f, 0.0f}; }
};

struct Vec3d {
	double x = 0.0;
	double y = 0.0;
	double z = 0.0;

	[[nodiscard]] constexpr bool operator==(const Vec3d &) const noexcept = default;
	[[nodiscard]] static constexpr Vec3d zero() noexcept { return Vec3d{0.0, 0.0, 0.0}; }
};

struct Quatf {
	float x = 0.0f;
	float y = 0.0f;
	float z = 0.0f;
	float w = 1.0f;

	[[nodiscard]] constexpr bool operator==(const Quatf &) const noexcept = default;
	[[nodiscard]] static constexpr Quatf identity() noexcept { return Quatf{0.0f, 0.0f, 0.0f, 1.0f}; }
};

struct Quatd {
	double x = 0.0;
	double y = 0.0;
	double z = 0.0;
	double w = 1.0;

	[[nodiscard]] constexpr bool operator==(const Quatd &) const noexcept = default;
	[[nodiscard]] static constexpr Quatd identity() noexcept { return Quatd{0.0, 0.0, 0.0, 1.0}; }
};

struct AABBf {
	Vec3f min{
		std::numeric_limits<float>::infinity(),
		std::numeric_limits<float>::infinity(),
		std::numeric_limits<float>::infinity(),
	};
	Vec3f max{
		-std::numeric_limits<float>::infinity(),
		-std::numeric_limits<float>::infinity(),
		-std::numeric_limits<float>::infinity(),
	};

	[[nodiscard]] constexpr bool operator==(const AABBf &) const noexcept = default;

	[[nodiscard]] static constexpr AABBf empty() noexcept { return AABBf{}; }

	[[nodiscard]] constexpr bool is_valid() const noexcept {
		return min.x <= max.x && min.y <= max.y && min.z <= max.z;
	}

	constexpr void expand(const Vec3f &point) noexcept {
		if (point.x < min.x) min.x = point.x;
		if (point.y < min.y) min.y = point.y;
		if (point.z < min.z) min.z = point.z;
		if (point.x > max.x) max.x = point.x;
		if (point.y > max.y) max.y = point.y;
		if (point.z > max.z) max.z = point.z;
	}

	constexpr void expand(const AABBf &other) noexcept {
		if (!other.is_valid()) return;
		if (other.min.x < min.x) min.x = other.min.x;
		if (other.min.y < min.y) min.y = other.min.y;
		if (other.min.z < min.z) min.z = other.min.z;
		if (other.max.x > max.x) max.x = other.max.x;
		if (other.max.y > max.y) max.y = other.max.y;
		if (other.max.z > max.z) max.z = other.max.z;
	}

	[[nodiscard]] constexpr bool overlaps(const AABBf &other) const noexcept {
		return is_valid() && other.is_valid() &&
			min.x <= other.max.x && max.x >= other.min.x &&
			min.y <= other.max.y && max.y >= other.min.y &&
			min.z <= other.max.z && max.z >= other.min.z;
	}

	[[nodiscard]] constexpr Vec3f center() const noexcept {
		return Vec3f{
			min.x + 0.5f * (max.x - min.x),
			min.y + 0.5f * (max.y - min.y),
			min.z + 0.5f * (max.z - min.z),
		};
	}

	[[nodiscard]] constexpr Vec3f extents() const noexcept {
		return Vec3f{max.x - min.x, max.y - min.y, max.z - min.z};
	}
};

struct AABB64 {
	Vec3d min{
		std::numeric_limits<double>::infinity(),
		std::numeric_limits<double>::infinity(),
		std::numeric_limits<double>::infinity(),
	};
	Vec3d max{
		-std::numeric_limits<double>::infinity(),
		-std::numeric_limits<double>::infinity(),
		-std::numeric_limits<double>::infinity(),
	};

	[[nodiscard]] constexpr bool operator==(const AABB64 &) const noexcept = default;

	[[nodiscard]] static constexpr AABB64 empty() noexcept { return AABB64{}; }

	[[nodiscard]] constexpr bool is_valid() const noexcept {
		return min.x <= max.x && min.y <= max.y && min.z <= max.z;
	}

	constexpr void expand(const Vec3d &point) noexcept {
		if (point.x < min.x) min.x = point.x;
		if (point.y < min.y) min.y = point.y;
		if (point.z < min.z) min.z = point.z;
		if (point.x > max.x) max.x = point.x;
		if (point.y > max.y) max.y = point.y;
		if (point.z > max.z) max.z = point.z;
	}

	constexpr void expand(const AABB64 &other) noexcept {
		if (!other.is_valid()) return;
		if (other.min.x < min.x) min.x = other.min.x;
		if (other.min.y < min.y) min.y = other.min.y;
		if (other.min.z < min.z) min.z = other.min.z;
		if (other.max.x > max.x) max.x = other.max.x;
		if (other.max.y > max.y) max.y = other.max.y;
		if (other.max.z > max.z) max.z = other.max.z;
	}

	[[nodiscard]] constexpr bool overlaps(const AABB64 &other) const noexcept {
		return is_valid() && other.is_valid() &&
			min.x <= other.max.x && max.x >= other.min.x &&
			min.y <= other.max.y && max.y >= other.min.y &&
			min.z <= other.max.z && max.z >= other.min.z;
	}

	[[nodiscard]] constexpr Vec3d center() const noexcept {
		return Vec3d{
			min.x + 0.5 * (max.x - min.x),
			min.y + 0.5 * (max.y - min.y),
			min.z + 0.5 * (max.z - min.z),
		};
	}

	[[nodiscard]] constexpr Vec3d extents() const noexcept {
		return Vec3d{max.x - min.x, max.y - min.y, max.z - min.z};
	}
};

struct Transform64 {
	Vec3d position = Vec3d::zero();
	Quatd rotation = Quatd::identity();

	[[nodiscard]] constexpr bool operator==(const Transform64 &) const noexcept = default;
	[[nodiscard]] static constexpr Transform64 identity() noexcept { return Transform64{}; }
};

enum class PowerProfile : uint8_t {
	Performance = 0,
	Balanced = 1,
	BatterySaver = 2,
	CpuOnly = 3,
};

enum class ThermalState : uint8_t {
	Nominal = 0,
	Fair = 1,
	Serious = 2,
	Critical = 3,
};

struct TelemetrySnapshot {
	double step_time_us = 0.0;
	double broadphase_us = 0.0;
	double narrowphase_us = 0.0;
	double solver_us = 0.0;
	double soft_us = 0.0;
	double fluid_us = 0.0;
	double terrain_us = 0.0;
	uint32_t active_bodies = 0u;
	uint32_t active_islands = 0u;
	uint32_t contacts = 0u;
	uint32_t gpu_dispatches = 0u;
	ThermalState thermal_state = ThermalState::Nominal;
	bool low_power_mode = false;
	uint64_t heap_allocs_in_step = 0u;
};

} // namespace boil

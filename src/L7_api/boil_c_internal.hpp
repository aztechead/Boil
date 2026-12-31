// Boil Physics Engine — Layer 7 Internal C11 ABI Conversion Helpers
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/boil.hpp>
#include <boil/boil_c.h>

#include <cstddef>
#include <new>
#include <span>
#include <type_traits>

struct BoilWorld {
	boil::World *world = nullptr;
};

namespace boil::c_api {

static_assert(std::is_standard_layout_v<BoilVec3f>);
static_assert(std::is_standard_layout_v<boil::Vec3f>);
static_assert(sizeof(BoilVec3f) == sizeof(boil::Vec3f));
static_assert(alignof(BoilVec3f) == alignof(boil::Vec3f));
static_assert(offsetof(BoilVec3f, x) == offsetof(boil::Vec3f, x));
static_assert(offsetof(BoilVec3f, y) == offsetof(boil::Vec3f, y));
static_assert(offsetof(BoilVec3f, z) == offsetof(boil::Vec3f, z));

constexpr BoilStatus to_status(boil::ErrorCode err) noexcept {
	switch (err) {
	case boil::ErrorCode::Ok: return BOIL_OK;
	case boil::ErrorCode::InvalidArgument: return BOIL_ERR_INVALID_ARGUMENT;
	case boil::ErrorCode::InvalidHandle: return BOIL_ERR_INVALID_HANDLE;
	case boil::ErrorCode::OutOfCapacity: return BOIL_ERR_OUT_OF_CAPACITY;
	case boil::ErrorCode::OutOfMemory: return BOIL_ERR_OUT_OF_MEMORY;
	case boil::ErrorCode::DegenerateGeometry: return BOIL_ERR_DEGENERATE_GEOMETRY;
	case boil::ErrorCode::UnsupportedOperation: return BOIL_ERR_UNSUPPORTED;
	case boil::ErrorCode::MetalUnavailable: return BOIL_ERR_METAL_UNAVAILABLE;
	case boil::ErrorCode::ShaderCompileFailed: return BOIL_ERR_SHADER_COMPILE;
	case boil::ErrorCode::InvalidState: return BOIL_ERR_INVALID_STATE;
	case boil::ErrorCode::NotFound: return BOIL_ERR_NOT_FOUND;
	}
	return BOIL_ERR_INVALID_STATE;
}

constexpr BoilStatus to_status(boil::Result<void> res) noexcept {
	return res.ok() ? BOIL_OK : to_status(res.error());
}

constexpr bool parse_power_profile(BoilPowerProfile profile, boil::PowerProfile &out) noexcept {
	switch (profile) {
	case BOIL_POWER_PERFORMANCE: out = boil::PowerProfile::Performance; return true;
	case BOIL_POWER_BALANCED: out = boil::PowerProfile::Balanced; return true;
	case BOIL_POWER_BATTERY_SAVER: out = boil::PowerProfile::BatterySaver; return true;
	case BOIL_POWER_CPU_ONLY: out = boil::PowerProfile::CpuOnly; return true;
	}
	return false;
}

constexpr BoilPowerProfile to_c_power_profile(boil::PowerProfile profile) noexcept {
	switch (profile) {
	case boil::PowerProfile::Performance: return BOIL_POWER_PERFORMANCE;
	case boil::PowerProfile::Balanced: return BOIL_POWER_BALANCED;
	case boil::PowerProfile::BatterySaver: return BOIL_POWER_BATTERY_SAVER;
	case boil::PowerProfile::CpuOnly: return BOIL_POWER_CPU_ONLY;
	}
	return BOIL_POWER_BALANCED;
}

constexpr bool parse_motion_type(BoilMotionType type, boil::MotionType &out) noexcept {
	switch (type) {
	case BOIL_MOTION_STATIC: out = boil::MotionType::Static; return true;
	case BOIL_MOTION_KINEMATIC: out = boil::MotionType::Kinematic; return true;
	case BOIL_MOTION_DYNAMIC: out = boil::MotionType::Dynamic; return true;
	}
	return false;
}

constexpr BoilMotionType to_c_motion_type(boil::MotionType type) noexcept {
	switch (type) {
	case boil::MotionType::Static: return BOIL_MOTION_STATIC;
	case boil::MotionType::Kinematic: return BOIL_MOTION_KINEMATIC;
	case boil::MotionType::Dynamic: return BOIL_MOTION_DYNAMIC;
	}
	return BOIL_MOTION_DYNAMIC;
}

constexpr bool parse_motion_quality(BoilMotionQuality quality, boil::MotionQuality &out) noexcept {
	switch (quality) {
	case BOIL_QUALITY_DISCRETE: out = boil::MotionQuality::Discrete; return true;
	case BOIL_QUALITY_LINEAR_CAST: out = boil::MotionQuality::LinearCast; return true;
	}
	return false;
}

constexpr BoilMotionQuality to_c_motion_quality(boil::MotionQuality quality) noexcept {
	switch (quality) {
	case boil::MotionQuality::Discrete: return BOIL_QUALITY_DISCRETE;
	case boil::MotionQuality::LinearCast: return BOIL_QUALITY_LINEAR_CAST;
	}
	return BOIL_QUALITY_DISCRETE;
}

template <typename Tag>
constexpr BoilHandle to_c_handle(boil::Handle<Tag> h) noexcept {
	return BoilHandle{h.index, h.generation};
}

template <typename Tag>
constexpr boil::Handle<Tag> from_c_handle(BoilHandle h) noexcept {
	return boil::Handle<Tag>::make(h.index, h.generation);
}

constexpr BoilHandle invalid_c_handle() noexcept {
	return BoilHandle{boil::kInvalidIndex, 0u};
}

template <typename Tag>
constexpr BoilStatus finish_handle(boil::Result<boil::Handle<Tag>> res, BoilHandle *out_handle) noexcept {
	if (!res.ok()) return to_status(res.error());
	*out_handle = to_c_handle(res.value());
	return BOIL_OK;
}

template <typename T>
constexpr BoilStatus finish_value(boil::Result<T> res, T *out_value) noexcept {
	if (!res.ok()) return to_status(res.error());
	*out_value = res.value();
	return BOIL_OK;
}

constexpr BoilVec3f to_c_vec3f(boil::Vec3f v) noexcept { return BoilVec3f{v.x, v.y, v.z}; }
constexpr boil::Vec3f from_c_vec3f(BoilVec3f v) noexcept { return boil::Vec3f{v.x, v.y, v.z}; }

constexpr BoilVec3d to_c_vec3d(boil::Vec3d v) noexcept { return BoilVec3d{v.x, v.y, v.z}; }
constexpr boil::Vec3d from_c_vec3d(BoilVec3d v) noexcept { return boil::Vec3d{v.x, v.y, v.z}; }

constexpr BoilQuatf to_c_quatf(boil::Quatf q) noexcept { return BoilQuatf{q.x, q.y, q.z, q.w}; }
constexpr boil::Quatf from_c_quatf(BoilQuatf q) noexcept { return boil::Quatf{q.x, q.y, q.z, q.w}; }

constexpr BoilQuatd to_c_quatd(boil::Quatd q) noexcept { return BoilQuatd{q.x, q.y, q.z, q.w}; }
constexpr boil::Quatd from_c_quatd(BoilQuatd q) noexcept { return boil::Quatd{q.x, q.y, q.z, q.w}; }

constexpr BoilWorldPos to_c_pos(boil::WorldPos p) noexcept {
	return BoilWorldPos{p.cell_x, p.cell_y, p.cell_z, p.local_x, p.local_y, p.local_z};
}

constexpr boil::WorldPos from_c_pos(BoilWorldPos p) noexcept {
	return boil::WorldPos{p.cell_x, p.cell_y, p.cell_z, p.local_x, p.local_y, p.local_z};
}

constexpr BoilWorldPose to_c_pose(boil::WorldPose p) noexcept {
	return BoilWorldPose{to_c_pos(p.position), to_c_quatd(p.rotation)};
}

constexpr boil::WorldPose from_c_pose(BoilWorldPose p) noexcept {
	return boil::WorldPose{from_c_pos(p.position), from_c_quatd(p.rotation)};
}

inline bool parse_body_desc(const BoilBodyDesc &src, boil::BodyDesc &out) noexcept {
	boil::MotionType motion_type = boil::MotionType::Dynamic;
	boil::MotionQuality motion_quality = boil::MotionQuality::Discrete;
	if (!parse_motion_type(src.motion_type, motion_type)) return false;
	if (!parse_motion_quality(src.motion_quality, motion_quality)) return false;

	out.position = from_c_pos(src.position);
	out.rotation = from_c_quatd(src.rotation);
	out.linear_velocity = from_c_vec3d(src.linear_velocity);
	out.angular_velocity = from_c_vec3d(src.angular_velocity);
	out.shape = from_c_handle<boil::ShapeTag>(src.shape);
	out.frame = from_c_handle<boil::FrameTag>(src.frame);
	out.material = src.material_id;
	out.layer = src.layer;
	out.collision_mask = src.collision_mask;
	out.motion_type = motion_type;
	out.motion_quality = motion_quality;
	out.dof_mask = src.dof_mask;
	out.mass = src.mass;
	out.inertia_diag = from_c_vec3f(src.inertia_diag);
	out.linear_damping = src.linear_damping;
	out.angular_damping = src.angular_damping;
	out.start_active = src.start_active;
	out.user_data = src.user_data;
	return true;
}

/// Strict-aliasing-safe stack/heap scratch buffer with zero exceptions.
template <typename T, size_t StackCap = 64u>
class TempBuffer {
public:
	TempBuffer() noexcept = default;
	~TempBuffer() noexcept { delete[] m_heap; }

	TempBuffer(const TempBuffer &) = delete;
	TempBuffer &operator=(const TempBuffer &) = delete;

	[[nodiscard]] bool init(size_t count) noexcept {
		if (count <= StackCap) {
			m_ptr = m_stack;
			m_size = count;
			return true;
		}
		m_heap = new (std::nothrow) T[count];
		if (!m_heap) return false;
		m_ptr = m_heap;
		m_size = count;
		return true;
	}

	[[nodiscard]] T *data() noexcept { return m_ptr; }
	[[nodiscard]] std::span<T> span() noexcept { return std::span<T>(m_ptr, m_size); }

private:
	T m_stack[StackCap]{};
	T *m_heap = nullptr;
	T *m_ptr = m_stack;
	size_t m_size = 0u;
};

} // namespace boil::c_api

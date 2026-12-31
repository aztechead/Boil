// Boil Physics Engine — Layer 0 Zero-Exception Result & Error Codes
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>

#include <cstdint>
#include <type_traits>
#include <utility>

namespace boil {

enum class ErrorCode : uint32_t {
	Ok = 0,
	InvalidArgument = 1,
	InvalidHandle = 2,
	OutOfCapacity = 3,
	OutOfMemory = 4,
	DegenerateGeometry = 5,
	UnsupportedOperation = 6,
	MetalUnavailable = 7,
	ShaderCompileFailed = 8,
	InvalidState = 9,
	NotFound = 10,
};

template <typename T>
class Result {
public:
	constexpr Result(T value) noexcept(std::is_nothrow_move_constructible_v<T>)
		: m_error(ErrorCode::Ok), m_value(std::move(value)) {}

	constexpr Result(ErrorCode err) noexcept
		: m_error(err == ErrorCode::Ok ? ErrorCode::InvalidState : err) {}

	[[nodiscard]] constexpr bool ok() const noexcept { return m_error == ErrorCode::Ok; }
	[[nodiscard]] explicit constexpr operator bool() const noexcept { return ok(); }
	[[nodiscard]] constexpr ErrorCode error() const noexcept { return m_error; }

	[[nodiscard]] constexpr const T &value() const & noexcept { return m_value; }
	[[nodiscard]] constexpr T &value() & noexcept { return m_value; }
	[[nodiscard]] constexpr T &&value() && noexcept { return std::move(m_value); }

	[[nodiscard]] constexpr T value_or(T fallback) const noexcept(std::is_nothrow_copy_constructible_v<T>) {
		return ok() ? m_value : std::move(fallback);
	}

private:
	ErrorCode m_error = ErrorCode::InvalidState;
	T m_value{};
};

template <>
class Result<void> {
public:
	constexpr Result() noexcept : m_error(ErrorCode::Ok) {}
	constexpr Result(ErrorCode err) noexcept : m_error(err) {}

	[[nodiscard]] constexpr bool ok() const noexcept { return m_error == ErrorCode::Ok; }
	[[nodiscard]] explicit constexpr operator bool() const noexcept { return ok(); }
	[[nodiscard]] constexpr ErrorCode error() const noexcept { return m_error; }

	[[nodiscard]] static constexpr Result success() noexcept { return Result(); }

private:
	ErrorCode m_error = ErrorCode::Ok;
};

} // namespace boil

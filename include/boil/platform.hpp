// Boil Physics Engine — Apple Silicon Exclusive (M4 / M5 / A19 / A20)
// SPDX-License-Identifier: MIT

#pragma once

#if !defined(__APPLE__) || !defined(__aarch64__)
	#error "Boil targets Apple Silicon (ARM64 macOS / iOS: M4, M5, A19, A20) exclusively."
#endif

#include <cstddef>
#include <cstdint>

#define BOIL_VERSION_MAJOR 0
#define BOIL_VERSION_MINOR 1
#define BOIL_VERSION_PATCH 0

#define BOIL_CACHE_LINE_SIZE 128
#define BOIL_SIMD_ALIGN 16

#if defined(__clang__)
	#define BOIL_FORCE_INLINE __attribute__((always_inline)) inline
	#define BOIL_NO_INLINE __attribute__((noinline))
	#define BOIL_LIKELY(x) __builtin_expect(!!(x), 1)
	#define BOIL_UNLIKELY(x) __builtin_expect(!!(x), 0)
	#define BOIL_RESTRICT __restrict__
	#define BOIL_EXPORT __attribute__((visibility("default")))
#else
	#define BOIL_FORCE_INLINE inline
	#define BOIL_NO_INLINE
	#define BOIL_LIKELY(x) (x)
	#define BOIL_UNLIKELY(x) (x)
	#define BOIL_RESTRICT
	#define BOIL_EXPORT
#endif

namespace boil {

struct Version {
	uint32_t major;
	uint32_t minor;
	uint32_t patch;
};

[[nodiscard]] constexpr Version get_version() noexcept {
	return Version{BOIL_VERSION_MAJOR, BOIL_VERSION_MINOR, BOIL_VERSION_PATCH};
}

} // namespace boil

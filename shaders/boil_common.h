// Boil Physics Engine — Shared C++/MSL Shader ABI Definitions
// SPDX-License-Identifier: MIT

#pragma once

#ifdef __METAL_VERSION__
	#include <metal_stdlib>
	#define BOIL_SHADER_ALIGN(n) alignas(n)
	#define BOIL_STATIC_ASSERT(expr, msg) static_assert(expr, msg)
	using boil_u32 = uint32_t;
	using boil_f32 = float;
#else
	#include <cstdint>
	#define BOIL_SHADER_ALIGN(n) alignas(n)
	#define BOIL_STATIC_ASSERT(expr, msg) static_assert(expr, msg)
	using boil_u32 = std::uint32_t;
	using boil_f32 = float;
#endif

// Standard compute threadgroup width for Boil L1 smoke kernels (8 SIMD groups on Apple GPUs).
#define BOIL_SMOKE_GROUP_SIZE 256u

// 16-byte aligned 4-component float vector shared across CPU/GPU ABI boundary.
struct BOIL_SHADER_ALIGN(16) BoilVec4f {
	boil_f32 x;
	boil_f32 y;
	boil_f32 z;
	boil_f32 w;
};
BOIL_STATIC_ASSERT(sizeof(BoilVec4f) == 16, "BoilVec4f must be exactly 16 bytes");
BOIL_STATIC_ASSERT(alignof(BoilVec4f) == 16, "BoilVec4f must be 16-byte aligned");

// Dispatch constants for L1 smoke compute kernels.
struct BOIL_SHADER_ALIGN(16) BoilSmokeParams {
	boil_u32 count;
	boil_f32 dt;
	boil_f32 gravity;
	boil_u32 _pad;
};
BOIL_STATIC_ASSERT(sizeof(BoilSmokeParams) == 16, "BoilSmokeParams must be exactly 16 bytes");
BOIL_STATIC_ASSERT(alignof(BoilSmokeParams) == 16, "BoilSmokeParams must be 16-byte aligned");

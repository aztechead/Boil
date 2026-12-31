// Boil Physics Engine — Layer 1 SME2 FMOPA & Blocked NEON Dense Linear Algebra Kernels
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>

#include <cstdint>

namespace boil::sme2 {

/// Minimum matrix dimension (m, n, k) to dispatch to SME2 16x16 FMOPA ZA tiles.
inline constexpr uint32_t kSme2MinDim = 64u;

/// Returns true iff this Apple Silicon CPU reports `hw.optional.arm.FEAT_SME2 == 1`.
/// Probed once via `sysctlbyname` and cached.
[[nodiscard]] bool has_sme2() noexcept;

/// Returns SME streaming vector length in bytes (`hw.optional.arm.sme_max_svl_b`, 64 on M4/M5),
/// or 0 if SME2 is unavailable.
[[nodiscard]] uint32_t sme_svl_bytes() noexcept;

/// Row-major dense matrix multiply: `C[m x n] = A[m x k] * B[k x n]`.
/// Dispatches to `__arm_locally_streaming` SME2 `FMOPA` (32x32 register-blocked across za0..za3)
/// when `has_sme2() && m >= 64 && n >= 64 && k >= 64`; otherwise executes a blocked 4x4 NEON FMA kernel.
void gemm_f32(const float *a, const float *b, float *c, uint32_t m, uint32_t n, uint32_t k) noexcept;

/// Strided row-major GEMM: `C = alpha * (A * B) + beta * C`.
/// Leading dimensions `lda`, `ldb`, `ldc` are row strides in floats.
void gemm_f32_strided(
	const float *a, uint32_t lda,
	const float *b, uint32_t ldb,
	float *c, uint32_t ldc,
	uint32_t m, uint32_t n, uint32_t k,
	float alpha = 1.0f, float beta = 0.0f) noexcept;

/// Symmetric rank-k update: `C[n x n] = A[n x k] * A[n x k]^T` (row-major).
/// Uses SME2 `FMOPA` when `has_sme2() && n >= 64 && k >= 64`.
void syrk_f32(const float *a, float *c, uint32_t n, uint32_t k) noexcept;

/// Blocked in-place Cholesky SPD solver (`A = L * L^T`, solves `A * X = B`).
/// Row-major `a` (`n x n`, lower triangle overwritten with `L`) and `b` (`n x nrhs`, overwritten with `X`).
/// Uses `gemm_f32_strided` (SME2 `FMOPA` for trailing blocks >= 64) for Schur complement updates.
/// Returns `false` if `a` is not strictly symmetric positive definite (or contains non-finite pivots).
[[nodiscard]] bool spd_solve_blocked_f32(
	float *a, float *b, uint32_t n, uint32_t nrhs, uint32_t block_size = 64u) noexcept;

} // namespace boil::sme2

// Boil Physics Engine — Layer 1 SME2 FMOPA & Blocked NEON Dense Linear Algebra Kernels
// SPDX-License-Identifier: MIT

#include "sme2_kernels.hpp"

#include <arm_neon.h>
#include <arm_sme.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>

namespace boil::sme2 {
namespace {

struct Sme2Probe {
	bool available = false;
	uint32_t svl_bytes = 0u;

	Sme2Probe() noexcept {
		int feat = 0;
		size_t feat_sz = sizeof(feat);
		if (sysctlbyname("hw.optional.arm.FEAT_SME2", &feat, &feat_sz, nullptr, 0) == 0 && feat == 1) {
			uint64_t svl = 0;
			size_t svl_sz = sizeof(svl);
			if (sysctlbyname("hw.optional.arm.sme_max_svl_b", &svl, &svl_sz, nullptr, 0) == 0 && svl > 0) {
				available = true;
				svl_bytes = static_cast<uint32_t>(svl);
			}
		}
	}
};

const Sme2Probe &get_probe() noexcept {
	static const Sme2Probe kProbe;
	return kProbe;
}

constexpr uint32_t kKc = 64u;
constexpr uint32_t kSmeLane = 16u;     // 512-bit SVL / 32-bit FP32
constexpr uint32_t kSmeTileM = 32u;    // 2 x 16 rows (za0/za1 top, za2/za3 bottom)
constexpr uint32_t kSmeTileN = 32u;    // 2 x 16 cols (za0/za2 left, za1/za3 right)

/// Pack `rows x k_len` of `A` (row stride `lda`) into transposed panel `dst[k_len x 32]`.
void pack_panel_a_t32(const float *a, uint32_t lda, uint32_t rows, uint32_t k_len, float *dst) noexcept {
	for (uint32_t p = 0; p < k_len; ++p) {
		float *col = dst + p * kSmeTileM;
		uint32_t r = 0;
		for (; r < rows; ++r) col[r] = a[r * lda + p];
		for (; r < kSmeTileM; ++r) col[r] = 0.0f;
	}
}

/// Pack `k_len x cols` of `B` (row stride `ldb`) into panel `dst[k_len x 32]`.
void pack_panel_b32(const float *b, uint32_t ldb, uint32_t cols, uint32_t k_len, float *dst) noexcept {
	for (uint32_t p = 0; p < k_len; ++p) {
		float *dst_row = dst + p * kSmeTileN;
		std::memcpy(dst_row, b + p * ldb, cols * sizeof(float));
		if (cols < kSmeTileN) std::memset(dst_row + cols, 0, (kSmeTileN - cols) * sizeof(float));
	}
}

/// SME2 FMOPA 32x32 outer-product micro-kernel using all four 16x16 FP32 ZA tiles (za0..za3).
/// Computes `c_tile[m_len x n_len] = alpha * (pack_a^T * pack_b) + beta * c_tile` when `overwrite_zero_beta` is false,
/// or writes `alpha * (pack_a^T * pack_b)` directly when `overwrite_zero_beta` is true.
__arm_locally_streaming __arm_new("za")
__attribute__((target("sme2")))
void sme2_fmopa_32x32(
	const float *pack_a,
	const float *pack_b,
	float *c_tile,
	uint32_t ldc,
	uint32_t m_len,
	uint32_t n_len,
	uint32_t k_len,
	float alpha,
	bool overwrite_zero_beta,
	float beta) noexcept {
	const uint32_t m0 = std::min(m_len, kSmeLane);
	const uint32_t m1 = (m_len > kSmeLane) ? (m_len - kSmeLane) : 0u;
	const uint32_t n0 = std::min(n_len, kSmeLane);
	const uint32_t n1 = (n_len > kSmeLane) ? (n_len - kSmeLane) : 0u;

	const svbool_t pm0 = svwhilelt_b32(0u, m0);
	const svbool_t pm1 = svwhilelt_b32(0u, m1);
	const svbool_t pn0 = svwhilelt_b32(0u, n0);
	const svbool_t pn1 = svwhilelt_b32(0u, n1);

	svzero_za();

	const bool use_m1 = (m1 > 0u);
	const bool use_n1 = (n1 > 0u);

	for (uint32_t p = 0; p < k_len; ++p) {
		const svfloat32_t a0 = svld1_f32(pm0, pack_a + p * kSmeTileM);
		const svfloat32_t b0 = svld1_f32(pn0, pack_b + p * kSmeTileN);
		svmopa_za32_f32_m(0, pm0, pn0, a0, b0);

		if (use_n1) {
			const svfloat32_t b1 = svld1_f32(pn1, pack_b + p * kSmeTileN + kSmeLane);
			svmopa_za32_f32_m(1, pm0, pn1, a0, b1);
			if (use_m1) {
				const svfloat32_t a1 = svld1_f32(pm1, pack_a + p * kSmeTileM + kSmeLane);
				svmopa_za32_f32_m(2, pm1, pn0, a1, b0);
				svmopa_za32_f32_m(3, pm1, pn1, a1, b1);
			}
		} else if (use_m1) {
			const svfloat32_t a1 = svld1_f32(pm1, pack_a + p * kSmeTileM + kSmeLane);
			svmopa_za32_f32_m(2, pm1, pn0, a1, b0);
		}
	}

	const svfloat32_t alpha_v = svdup_f32(alpha);
	const svfloat32_t beta_v = svdup_f32(beta);

#define BOIL_STORE_ZA_TILE(TILE_ID, P_COL, ROWS, DST_BASE) do { \
	if (overwrite_zero_beta) { \
		for (uint32_t r = 0; r < (ROWS); ++r) { \
			const svfloat32_t acc = svread_hor_za32_f32_m(svundef_f32(), (P_COL), TILE_ID, r); \
			svst1_f32((P_COL), (DST_BASE) + r * ldc, svmul_f32_x((P_COL), acc, alpha_v)); \
		} \
	} else { \
		for (uint32_t r = 0; r < (ROWS); ++r) { \
			float *dst = (DST_BASE) + r * ldc; \
			const svfloat32_t acc = svread_hor_za32_f32_m(svundef_f32(), (P_COL), TILE_ID, r); \
			const svfloat32_t prev = svld1_f32((P_COL), dst); \
			svst1_f32((P_COL), dst, svmad_f32_x((P_COL), acc, alpha_v, svmul_f32_x((P_COL), prev, beta_v))); \
		} \
	} \
} while (false)

	BOIL_STORE_ZA_TILE(0, pn0, m0, c_tile);
	if (use_n1) BOIL_STORE_ZA_TILE(1, pn1, m0, c_tile + kSmeLane);
	if (use_m1) {
		BOIL_STORE_ZA_TILE(2, pn0, m1, c_tile + kSmeLane * ldc);
		if (use_n1) BOIL_STORE_ZA_TILE(3, pn1, m1, c_tile + kSmeLane * ldc + kSmeLane);
	}
#undef BOIL_STORE_ZA_TILE
}

void gemm_sme2_driver(
	const float *a, uint32_t lda,
	const float *b, uint32_t ldb,
	float *c, uint32_t ldc,
	uint32_t m, uint32_t n, uint32_t k,
	float alpha, float beta) noexcept {
	alignas(64) float pack_a[kKc * kSmeTileM];
	alignas(64) float pack_b[kKc * kSmeTileN];

	for (uint32_t i = 0; i < m; i += kSmeTileM) {
		const uint32_t m_len = std::min(kSmeTileM, m - i);
		for (uint32_t j = 0; j < n; j += kSmeTileN) {
			const uint32_t n_len = std::min(kSmeTileN, n - j);
			for (uint32_t p = 0; p < k; p += kKc) {
				const uint32_t k_len = std::min(kKc, k - p);
				pack_panel_a_t32(a + i * lda + p, lda, m_len, k_len, pack_a);
				pack_panel_b32(b + p * ldb + j, ldb, n_len, k_len, pack_b);
				const bool first_slice = (p == 0u);
				const bool overwrite = first_slice && (beta == 0.0f);
				const float eff_beta = first_slice ? beta : 1.0f;
				sme2_fmopa_32x32(
					pack_a, pack_b, c + i * ldc + j, ldc,
					m_len, n_len, k_len, alpha, overwrite, eff_beta);
			}
		}
	}
}

/// Blocked 4x4 NEON FMA micro-kernel fallback for matrices smaller than 64 or non-SME2 hardware.
void gemm_neon_4x4_fallback(
	const float *a, uint32_t lda,
	const float *b, uint32_t ldb,
	float *c, uint32_t ldc,
	uint32_t m, uint32_t n, uint32_t k,
	float alpha, float beta) noexcept {
	uint32_t i = 0;
	for (; i + 4u <= m; i += 4u) {
		uint32_t j = 0;
		for (; j + 4u <= n; j += 4u) {
			float32x4_t acc0 = vdupq_n_f32(0.0f);
			float32x4_t acc1 = vdupq_n_f32(0.0f);
			float32x4_t acc2 = vdupq_n_f32(0.0f);
			float32x4_t acc3 = vdupq_n_f32(0.0f);

			const float *a0 = a + (i + 0u) * lda;
			const float *a1 = a + (i + 1u) * lda;
			const float *a2 = a + (i + 2u) * lda;
			const float *a3 = a + (i + 3u) * lda;

			for (uint32_t p = 0; p < k; ++p) {
				const float32x4_t bv = vld1q_f32(b + p * ldb + j);
				acc0 = vfmaq_n_f32(acc0, bv, a0[p]);
				acc1 = vfmaq_n_f32(acc1, bv, a1[p]);
				acc2 = vfmaq_n_f32(acc2, bv, a2[p]);
				acc3 = vfmaq_n_f32(acc3, bv, a3[p]);
			}

			auto store4 = [&](uint32_t row, float32x4_t acc) {
				float *dst = c + row * ldc + j;
				if (beta == 0.0f) {
					vst1q_f32(dst, vmulq_n_f32(acc, alpha));
				} else {
					vst1q_f32(dst, vfmaq_n_f32(vmulq_n_f32(vld1q_f32(dst), beta), acc, alpha));
				}
			};
			store4(i + 0u, acc0);
			store4(i + 1u, acc1);
			store4(i + 2u, acc2);
			store4(i + 3u, acc3);
		}
		for (; j < n; ++j) {
			for (uint32_t r = i; r < i + 4u; ++r) {
				float sum = 0.0f;
				const float *ar = a + r * lda;
				for (uint32_t p = 0; p < k; ++p) {
					sum += ar[p] * b[p * ldb + j];
				}
				float &dst = c[r * ldc + j];
				dst = (beta == 0.0f) ? (alpha * sum) : (alpha * sum + beta * dst);
			}
		}
	}
	for (; i < m; ++i) {
		const float *ar = a + i * lda;
		for (uint32_t j = 0; j < n; ++j) {
			float sum = 0.0f;
			for (uint32_t p = 0; p < k; ++p) {
				sum += ar[p] * b[p * ldb + j];
			}
			float &dst = c[i * ldc + j];
			dst = (beta == 0.0f) ? (alpha * sum) : (alpha * sum + beta * dst);
		}
	}
}

void syrk_sme2_driver(const float *a, float *c, uint32_t n, uint32_t k) noexcept {
	alignas(64) float pack_a[kKc * kSmeTileM];
	alignas(64) float pack_b[kKc * kSmeTileN];

	for (uint32_t i = 0; i < n; i += kSmeTileM) {
		const uint32_t m_len = std::min(kSmeTileM, n - i);
		for (uint32_t j = 0; j < n; j += kSmeTileN) {
			const uint32_t n_len = std::min(kSmeTileN, n - j);
			for (uint32_t p = 0; p < k; p += kKc) {
				const uint32_t k_len = std::min(kKc, k - p);
				pack_panel_a_t32(a + i * k + p, k, m_len, k_len, pack_a);
				pack_panel_a_t32(a + j * k + p, k, n_len, k_len, pack_b);
				const bool first = (p == 0u);
				sme2_fmopa_32x32(
					pack_a, pack_b, c + i * n + j, n,
					m_len, n_len, k_len, 1.0f, first, first ? 0.0f : 1.0f);
			}
		}
	}
}

bool cholesky_panel_f32(float *a, uint32_t lda, uint32_t offset, uint32_t bs) noexcept {
	for (uint32_t j = 0; j < bs; ++j) {
		const uint32_t gj = offset + j;
		float diag = a[gj * lda + gj];
		for (uint32_t p = 0; p < j; ++p) {
			const float v = a[gj * lda + (offset + p)];
			diag -= v * v;
		}
		if (!std::isfinite(diag) || diag <= 0.0f) {
			return false;
		}
		const float ljj = std::sqrt(diag);
		a[gj * lda + gj] = ljj;
		const float inv_ljj = 1.0f / ljj;

		for (uint32_t i = j + 1u; i < bs; ++i) {
			const uint32_t gi = offset + i;
			float sum = a[gi * lda + gj];
			for (uint32_t p = 0; p < j; ++p) {
				sum -= a[gi * lda + (offset + p)] * a[gj * lda + (offset + p)];
			}
			a[gi * lda + gj] = sum * inv_ljj;
		}
	}
	return true;
}

} // namespace

bool has_sme2() noexcept { return get_probe().available; }
uint32_t sme_svl_bytes() noexcept { return get_probe().svl_bytes; }

void gemm_f32_strided(
	const float *a, uint32_t lda,
	const float *b, uint32_t ldb,
	float *c, uint32_t ldc,
	uint32_t m, uint32_t n, uint32_t k,
	float alpha, float beta) noexcept {
	if (m == 0u || n == 0u) return;
	if (k == 0u) {
		for (uint32_t i = 0; i < m; ++i) {
			float *row = c + i * ldc;
			if (beta == 0.0f) std::memset(row, 0, n * sizeof(float));
			else for (uint32_t j = 0; j < n; ++j) row[j] *= beta;
		}
		return;
	}

	const Sme2Probe &probe = get_probe();
	if (probe.available && probe.svl_bytes == 64u && m >= kSme2MinDim && n >= kSme2MinDim && k >= kSme2MinDim) {
		gemm_sme2_driver(a, lda, b, ldb, c, ldc, m, n, k, alpha, beta);
	} else {
		gemm_neon_4x4_fallback(a, lda, b, ldb, c, ldc, m, n, k, alpha, beta);
	}
}

void gemm_f32(const float *a, const float *b, float *c, uint32_t m, uint32_t n, uint32_t k) noexcept {
	gemm_f32_strided(a, k, b, n, c, n, m, n, k, 1.0f, 0.0f);
}

void syrk_f32(const float *a, float *c, uint32_t n, uint32_t k) noexcept {
	if (n == 0u) return;
	if (k == 0u) {
		for (uint32_t i = 0; i < n; ++i) std::memset(c + i * n, 0, n * sizeof(float));
		return;
	}
	const Sme2Probe &probe = get_probe();
	if (probe.available && probe.svl_bytes == 64u && n >= kSme2MinDim && k >= kSme2MinDim) {
		syrk_sme2_driver(a, c, n, k);
	} else {
		for (uint32_t i = 0; i < n; ++i) {
			const float *ai = a + i * k;
			for (uint32_t j = 0; j <= i; ++j) {
				const float *aj = a + j * k;
				float32x4_t acc = vdupq_n_f32(0.0f);
				uint32_t p = 0;
				for (; p + 4u <= k; p += 4u) {
					acc = vfmaq_f32(acc, vld1q_f32(ai + p), vld1q_f32(aj + p));
				}
				float sum = vaddvq_f32(acc);
				for (; p < k; ++p) {
					sum += ai[p] * aj[p];
				}
				c[i * n + j] = sum;
				c[j * n + i] = sum;
			}
		}
	}
}

bool spd_solve_blocked_f32(
	float *a, float *b, uint32_t n, uint32_t nrhs, uint32_t block_size) noexcept {
	if (n == 0u) {
		return true;
	}
	if (block_size == 0u) {
		block_size = 64u;
	}

	std::unique_ptr<float[]> l21_t;
	size_t l21_t_cap = 0u;

	for (uint32_t k0 = 0; k0 < n; k0 += block_size) {
		const uint32_t bs = std::min(block_size, n - k0);
		if (!cholesky_panel_f32(a, n, k0, bs)) {
			return false;
		}

		const uint32_t rem = n - (k0 + bs);
		if (rem == 0u) {
			continue;
		}

		// Panel solve: L21 = A21 * L11^{-T}
		const uint32_t r0 = k0 + bs;
		for (uint32_t i = 0; i < rem; ++i) {
			float *l21_row = a + (r0 + i) * n + k0;
			for (uint32_t j = 0; j < bs; ++j) {
				float sum = l21_row[j];
				const float *l11_row = a + (k0 + j) * n + k0;
				for (uint32_t p = 0; p < j; ++p) {
					sum -= l21_row[p] * l11_row[p];
				}
				l21_row[j] = sum / l11_row[j];
			}
		}

		// Schur complement update: A22 -= L21 * L21^T (uses SME2 FMOPA when rem >= 64 && bs >= 64)
		const size_t needed = static_cast<size_t>(bs) * rem;
		if (needed > l21_t_cap) {
			l21_t.reset(new (std::nothrow) float[needed]);
			if (!l21_t) {
				return false;
			}
			l21_t_cap = needed;
		}
		for (uint32_t i = 0; i < rem; ++i) {
			const float *src = a + (r0 + i) * n + k0;
			for (uint32_t p = 0; p < bs; ++p) {
				l21_t[p * rem + i] = src[p];
			}
		}
		gemm_f32_strided(
			a + r0 * n + k0, n,
			l21_t.get(), rem,
			a + r0 * n + r0, n,
			rem, rem, bs,
			-1.0f, 1.0f);
	}

	// Forward substitution: L * Y = B
	for (uint32_t i = 0; i < n; ++i) {
		const float inv_diag = 1.0f / a[i * n + i];
		for (uint32_t rhs = 0; rhs < nrhs; ++rhs) {
			float sum = b[i * nrhs + rhs];
			for (uint32_t j = 0; j < i; ++j) {
				sum -= a[i * n + j] * b[j * nrhs + rhs];
			}
			b[i * nrhs + rhs] = sum * inv_diag;
		}
	}

	// Backward substitution: L^T * X = Y
	for (uint32_t i = n; i-- > 0u;) {
		const float inv_diag = 1.0f / a[i * n + i];
		for (uint32_t rhs = 0; rhs < nrhs; ++rhs) {
			float sum = b[i * nrhs + rhs];
			for (uint32_t j = i + 1u; j < n; ++j) {
				sum -= a[j * n + i] * b[j * nrhs + rhs];
			}
			b[i * nrhs + rhs] = sum * inv_diag;
		}
	}
	return true;
}

} // namespace boil::sme2

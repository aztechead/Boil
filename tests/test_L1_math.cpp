// Boil Physics Engine — Layer 1 SIMD Math, DQuat & SME2 FMOPA Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L1_substrate/math_trig.hpp"
#include "L1_substrate/sme2_kernels.hpp"

#include <boil/units.hpp>

#include <cmath>
#include <cstdint>
#include <vector>

namespace {

float det_rand(uint32_t &state) noexcept {
	state ^= state << 13u;
	state ^= state >> 17u;
	state ^= state << 5u;
	return (static_cast<float>(state & 0x00FF'FFFFu) / static_cast<float>(0x0080'0000u)) - 1.0f;
}

void reference_gemm(const float *a, const float *b, float *c, uint32_t m, uint32_t n, uint32_t k) {
	for (uint32_t i = 0; i < m; ++i) {
		for (uint32_t j = 0; j < n; ++j) {
			double acc = 0.0;
			for (uint32_t p = 0; p < k; ++p) {
				acc += static_cast<double>(a[i * k + p]) * static_cast<double>(b[p * n + j]);
			}
			c[i * n + j] = static_cast<float>(acc);
		}
	}
}

} // namespace

TEST_SUITE("L1_Math") {
	using namespace boil::math;

	TEST_CASE("SimdVec3AndLoadStore") {
		alignas(16) float buf[3] = {1.0f, 2.0f, 3.0f};
		const SimdVec3 a = SimdVec3::load3(buf);
		const SimdVec3 b(4.0f, -5.0f, 6.0f);

		CHECK(SimdVec3::dot(a, b) == doctest::Approx(12.0f));
		// Ensure garbage in lane 3 does not affect dot or length.
		const SimdVec3 a_nan_w(vsetq_lane_f32(std::numeric_limits<float>::quiet_NaN(), a.v, 3));
		CHECK(SimdVec3::dot(a_nan_w, b) == doctest::Approx(12.0f));

		const SimdVec3 cr = SimdVec3::cross(SimdVec3::unit_x(), SimdVec3::unit_y());
		CHECK(cr.is_close(SimdVec3::unit_z()));
		const SimdVec3 cr2 = SimdVec3::cross(a, b);
		CHECK(cr2.x() == doctest::Approx(27.0f));
		CHECK(cr2.y() == doctest::Approx(6.0f));
		CHECK(cr2.z() == doctest::Approx(-13.0f));

		const SimdVec3 f = SimdVec3::fma(a, b, SimdVec3::splat(2.0f));
		CHECK(f.x() == doctest::Approx(6.0f));
		CHECK(f.y() == doctest::Approx(-8.0f));
		CHECK(f.z() == doctest::Approx(20.0f));

		const SimdVec3 n = SimdVec3(3.0f, 4.0f, 0.0f).normalized_or(SimdVec3::unit_x());
		CHECK(n.length() == doctest::Approx(1.0f));
		CHECK(SimdVec3::zero().normalized_or(SimdVec3::unit_z()).is_close(SimdVec3::unit_z()));

		float out[3] = {};
		cr2.store3(out);
		CHECK(out[0] == doctest::Approx(27.0f));
		CHECK(out[1] == doctest::Approx(6.0f));
		CHECK(out[2] == doctest::Approx(-13.0f));
	}

	TEST_CASE("SimdVec4GatherTransposeAndSort4True") {
		const float table[8] = {10.0f, 20.0f, 30.0f, 40.0f, 50.0f, 60.0f, 70.0f, 80.0f};
		const SimdVec4 g = SimdVec4::gather_f32x4(table, SimdUVec4(7u, 2u, 5u, 0u));
		CHECK(g.x() == doctest::Approx(80.0f));
		CHECK(g.y() == doctest::Approx(30.0f));
		CHECK(g.z() == doctest::Approx(60.0f));
		CHECK(g.w() == doctest::Approx(10.0f));

		const SimdVec4 v(4.0f, 9.0f, 16.0f, 25.0f);
		const SimdVec4 rsq = v.rsqrt_approx();
		CHECK(rsq.x() == doctest::Approx(0.5f).epsilon(1e-5));
		CHECK(rsq.y() == doctest::Approx(1.0f / 3.0f).epsilon(1e-5));
		CHECK(rsq.z() == doctest::Approx(0.25f).epsilon(1e-5));
		CHECK(rsq.w() == doctest::Approx(0.2f).epsilon(1e-5));

		SimdVec4 r0(1, 2, 3, 4), r1(5, 6, 7, 8), r2(9, 10, 11, 12), r3(13, 14, 15, 16);
		SimdVec4::transpose4x4(r0, r1, r2, r3);
		CHECK(r0.x() == doctest::Approx(1)); CHECK(r0.y() == doctest::Approx(5)); CHECK(r0.z() == doctest::Approx(9)); CHECK(r0.w() == doctest::Approx(13));
		CHECK(r3.x() == doctest::Approx(4)); CHECK(r3.y() == doctest::Approx(8)); CHECK(r3.z() == doctest::Approx(12)); CHECK(r3.w() == doctest::Approx(16));

		SimdUVec4 idx(10u, 20u, 30u, 40u);
		const SimdUVec4 mask = SimdVec4(5.0f, 1.0f, 9.0f, 2.0f).cmp_lt(SimdVec4::splat(3.0f));
		CHECK(mask.movemask() == 0b1010u);
		const uint32_t cnt = SimdUVec4::sort4_true(mask, idx);
		CHECK(cnt == 2u);
		CHECK(idx.x() == 20u);
		CHECK(idx.y() == 40u);

		SimdVec4 dist(12.0f, 7.0f, 3.0f, 2.5f);
		SimdUVec4 bvh_idx(100u, 101u, 102u, 103u);
		const SimdUVec4 hit(0xFFFF'FFFFu, 0u, 0xFFFF'FFFFu, 0xFFFF'FFFFu);
		const uint32_t n_hits = sort4_true_ascending(hit, dist, bvh_idx);
		CHECK(n_hits == 3u);
		CHECK(bvh_idx.x() == 103u);
		CHECK(bvh_idx.y() == 102u);
		CHECK(bvh_idx.z() == 100u);
		CHECK(dist.x() == doctest::Approx(2.5f));

		// Exhaustive 16-mask verification of movemask(), movemask_cmp(), and branchless sort4_true_ascending().
		const float pos_inf = std::numeric_limits<float>::infinity();
		const float sample_d[4] = {5.0f, -2.0f, pos_inf, 5.0f};
		for (uint32_t m = 0u; m < 16u; ++m) {
			const uint32_t c0 = (m & 1u) ? 0xFFFF'FFFFu : 0u;
			const uint32_t c1 = (m & 2u) ? 0xFFFF'FFFFu : 0u;
			const uint32_t c2 = (m & 4u) ? 0xFFFF'FFFFu : 0u;
			const uint32_t c3 = (m & 8u) ? 0xFFFF'FFFFu : 0u;
			const SimdUVec4 cmask(c0, c1, c2, c3);
			CHECK(cmask.movemask() == m);
			CHECK(cmask.movemask_cmp() == m);
			// Non-zero lower bits must not affect movemask() (tests bit 31 only).
			const SimdUVec4 mixed((c0 & 0x8000'0000u) | 0x123u, (c1 & 0x8000'0000u) | 0x456u,
				(c2 & 0x8000'0000u) | 0x789u, (c3 & 0x8000'0000u) | 0xABCu);
			CHECK(mixed.movemask() == m);

			SimdVec4 td(sample_d[0], sample_d[1], sample_d[2], sample_d[3]);
			SimdUVec4 ti(10u, 11u, 12u, 13u);
			const SimdUVec4 cond((m & 1u) ? 7u : 0u, (m & 2u) ? 1u : 0u, (m & 4u) ? 9u : 0u, (m & 8u) ? 3u : 0u);
			const uint32_t got_cnt = sort4_true_ascending(cond, td, ti);

			float ref_d[4];
			uint32_t ref_i[4];
			uint32_t write = 0u;
			for (uint32_t k = 0u; k < 4u; ++k) {
				if ((m & (1u << k)) != 0u) { ref_d[write] = sample_d[k]; ref_i[write] = 10u + k; ++write; }
			}
			uint32_t fw = write;
			for (uint32_t k = 0u; k < 4u; ++k) {
				if ((m & (1u << k)) == 0u) { ref_d[fw] = pos_inf; ref_i[fw] = 10u + k; ++fw; }
			}
			auto cswap = [&](uint32_t a, uint32_t b) {
				if (ref_d[b] < ref_d[a]) {
					std::swap(ref_d[a], ref_d[b]);
					std::swap(ref_i[a], ref_i[b]);
				}
			};
			cswap(0u, 1u); cswap(2u, 3u); cswap(0u, 2u); cswap(1u, 3u); cswap(1u, 2u);
			CHECK(got_cnt == write);
			for (uint32_t k = 0u; k < write; ++k) {
				CHECK(ti[k] == ref_i[k]);
				CHECK(td[k] == ref_d[k]);
			}
			for (uint32_t k = write; k < 4u; ++k) {
				CHECK(td[k] == pos_inf);
			}
		}
	}

	TEST_CASE("SimdDVec3AstronomicalPrecision") {
		const double au = boil::units::kAstronomicalUnitMeters;
		const SimdDVec3 p0(au, 0.0, 0.0);
		const SimdDVec3 offset(0.015625, -0.5, 1.25);
		const SimdDVec3 p1 = p0 + offset;
		const SimdDVec3 recovered = p1 - p0;
		CHECK(std::abs(recovered.x() - offset.x()) < 1e-4);
		CHECK(std::abs(recovered.y() - offset.y()) < 1e-9);
		CHECK(std::abs(recovered.z() - offset.z()) < 1e-9);

		const SimdDVec3 a(1.0, 2.0, 3.0);
		const SimdDVec3 b(-4.0, 5.0, -6.0);
		const SimdDVec3 c = SimdDVec3::cross(a, b);
		CHECK(c.x() == doctest::Approx(-27.0));
		CHECK(c.y() == doctest::Approx(-6.0));
		CHECK(c.z() == doctest::Approx(13.0));
		CHECK(SimdDVec3::dot(a, c) == doctest::Approx(0.0).epsilon(1e-12));
		CHECK(c.is_finite());
		CHECK(!c.is_nan());

		const SimdDVec3 nan_v(0.0, std::numeric_limits<double>::quiet_NaN(), 1.0);
		CHECK(nan_v.is_nan());
		CHECK(!nan_v.is_finite());
	}

	TEST_CASE("SimdQuatAndSimdMat44") {
		const SimdQuat q1 = SimdQuat::from_axis_angle(SimdVec3(1.0f, 2.0f, 3.0f), 1.1f);
		const SimdMat44 m = SimdMat44::from_quat(q1);
		const SimdVec3 p(-2.5f, 3.25f, 7.0f);
		CHECK(m.transform_dir(p).is_close(q1.rotate(p), 1e-5f));
		CHECK(q1.inv_rotate(q1.rotate(p)).is_close(p, 1e-5f));

		const SimdVec3 u(1.0f, 2.0f, -3.0f);
		const SimdVec3 w(-4.0f, 0.5f, 2.0f);
		CHECK(SimdMat44::cross_product_matrix(u).transform_dir(w).is_close(SimdVec3::cross(u, w), 1e-6f));

		// General invertible 4x4 matrix inverse proof: M * M^-1 == I.
		const SimdMat44 gen(
			SimdVec4(2.0f, 1.0f, 0.0f, 0.2f),
			SimdVec4(-1.0f, 3.0f, 0.5f, 0.0f),
			SimdVec4(0.4f, -0.7f, 2.5f, -0.1f),
			SimdVec4(5.0f, -3.0f, 8.0f, 1.0f));
		const SimdMat44 inv = gen.inversed_4x4();
		const SimdMat44 prod = gen * inv;
		const SimdMat44 id = SimdMat44::identity();
		for (int col = 0; col < 4; ++col) {
			for (int row = 0; row < 4; ++row) {
				CHECK(prod.c[col][row] == doctest::Approx(id.c[col][row]).epsilon(1e-5f));
			}
		}

		// Rigid inverse proof.
		const SimdMat44 rig = SimdMat44::from_rotation_translation(q1, SimdVec3(12.0f, -34.0f, 56.0f));
		const SimdMat44 rig_id = rig * rig.inversed_rigid();
		for (int col = 0; col < 4; ++col) {
			for (int row = 0; row < 4; ++row) {
				CHECK(rig_id.c[col][row] == doctest::Approx(id.c[col][row]).epsilon(1e-5f));
			}
		}
	}

	TEST_CASE("DQuatRotatingEarthSubMicrometerProof") {
		constexpr double kRadius = boil::units::kEarthRadiusMeters; // 6,371,000.0 m
		constexpr double kSiderealOmega = boil::units::kTwoPi / 86164.0905;
		constexpr double kDt = 1.0 / 60.0;
		constexpr int kSteps = 1000;

		const SimdDVec3 omega(0.0, kSiderealOmega, 0.0);
		const SimdDVec3 p_local(kRadius, 0.0, 0.0);

		DQuat q_d = DQuat::identity();
		SimdQuat q_f = SimdQuat::identity();
		const SimdVec3 omega_f = omega.to_vec3f();

		for (int step = 0; step < kSteps; ++step) {
			q_d = q_d.integrate_angular_velocity(omega, kDt);
			q_f = q_f.integrate_angular_velocity(omega_f, static_cast<float>(kDt));
		}

		const double total_angle = kSiderealOmega * (kDt * static_cast<double>(kSteps));
		const SimdDVec3 p_exact(kRadius * std::cos(total_angle), 0.0, -kRadius * std::sin(total_angle));
		const SimdDVec3 p_dquat = q_d.rotate(p_local);
		const SimdDVec3 p_fquat = SimdDVec3::from_vec3f(q_f.rotate(p_local.to_vec3f()));

		const double err_d = (p_dquat - p_exact).length();
		const double err_f = (p_fquat - p_exact).length();

		// Double-precision DQuat must remain far below 1 micrometer (1e-6 m),
		// whereas single-precision float drifts at meter scale on a 6,371 km planet!
		CHECK(err_d < 1e-6);
		CHECK(err_f > 0.1);

		// At 1 AU (1.496e11 m), 1 ULP of IEEE-754 double is ~3.3e-5 m; 10 um round-trip is < 1 ULP.
		const SimdDMat44 world = SimdDMat44::from_rotation_translation(q_d, SimdDVec3(boil::units::kAstronomicalUnitMeters, 0.0, 0.0));
		const SimdDMat44 back = world.inversed_rigid() * world;
		CHECK((back.transform_point(p_local) - p_local).length() < 1e-4);
	}

	TEST_CASE("MathTrigAndFP16RoundTrip") {
		float max_sin_err = 0.0f;
		float max_cos_err = 0.0f;
		constexpr int kSamples = 1024;
		for (int i = 0; i < kSamples; i += 4) {
			alignas(16) float xs[4];
			for (int j = 0; j < 4; ++j) {
				const float t = static_cast<float>(i + j) / static_cast<float>(kSamples - 1);
				xs[j] = (-4.0f * boil::units::kPiF) + t * (8.0f * boil::units::kPiF);
			}
			SimdVec4 s, c;
			sin_cos_f32x4(SimdVec4::load4(xs), s, c);
			for (int j = 0; j < 4; ++j) {
				max_sin_err = std::max(max_sin_err, std::abs(s[j] - std::sin(xs[j])));
				max_cos_err = std::max(max_cos_err, std::abs(c[j] - std::cos(xs[j])));
			}
		}
		CHECK(max_sin_err < 2e-6f);
		CHECK(max_cos_err < 2e-6f);

		for (int i = -100; i <= 100; ++i) {
			const float x = static_cast<float>(i) / 100.0f;
			CHECK(std::abs(acos_f32(x) - std::acos(x)) < 5e-5f);
		}
		for (int y = -4; y <= 4; ++y) {
			for (int x = -4; x <= 4; ++x) {
				if (x == 0 && y == 0) {
					continue;
				}
				const float fy = static_cast<float>(y);
				const float fx = static_cast<float>(x);
				CHECK(std::abs(atan2_f32(fy, fx) - std::atan2(fy, fx)) < 5e-6f);
			}
		}

		// Native Apple Silicon FP16 hardware round-trip.
		const SimdVec4 orig(1.5f, -3.25f, 0.125f, 42.0f);
		const SimdVec4 rt = f16x4_to_f32x4(f32x4_to_f16x4(orig));
		CHECK(rt.x() == doctest::Approx(1.5f));
		CHECK(rt.y() == doctest::Approx(-3.25f));
		CHECK(rt.z() == doctest::Approx(0.125f));
		CHECK(rt.w() == doctest::Approx(42.0f));
		CHECK(f16_to_f32(f32_to_f16(-7.5f)) == doctest::Approx(-7.5f));
	}

	TEST_CASE("Sme2GemmAndBlockedCholesky") {
		uint32_t rng = 0x1234'5678u;
		if (boil::sme2::has_sme2()) {
			CHECK(boil::sme2::sme_svl_bytes() >= 64u);
		} else {
			CHECK(boil::sme2::sme_svl_bytes() == 0u);
		}

		// Small 16x16 matrix (NEON 4x4 fallback path).
		{
			constexpr uint32_t M = 16, N = 16, K = 16;
			std::vector<float> a(M * K), b(K * N), c(M * N), ref(M * N);
			for (float &v : a) v = det_rand(rng);
			for (float &v : b) v = det_rand(rng);
			boil::sme2::gemm_f32(a.data(), b.data(), c.data(), M, N, K);
			reference_gemm(a.data(), b.data(), ref.data(), M, N, K);
			float max_err = 0.0f;
			for (size_t i = 0; i < c.size(); ++i) {
				max_err = std::max(max_err, std::abs(c[i] - ref[i]));
			}
			CHECK(max_err < 1e-4f);
		}

		// Large 128x128 matrix (SME2 FMOPA path on M4/M5).
		{
			constexpr uint32_t M = 128, N = 128, K = 128;
			std::vector<float> a(M * K), b(K * N), c(M * N), ref(M * N);
			for (float &v : a) v = det_rand(rng);
			for (float &v : b) v = det_rand(rng);
			boil::sme2::gemm_f32(a.data(), b.data(), c.data(), M, N, K);
			reference_gemm(a.data(), b.data(), ref.data(), M, N, K);
			float max_err = 0.0f;
			for (size_t i = 0; i < c.size(); ++i) {
				max_err = std::max(max_err, std::abs(c[i] - ref[i]));
			}
			CHECK(max_err < 1e-4f);
		}

		// Odd non-multiple-of-32 matrix (131x129x73) exercising SME2 tail predicates.
		{
			constexpr uint32_t M = 131, N = 129, K = 73;
			std::vector<float> a(M * K), b(K * N), c(M * N), ref(M * N);
			for (float &v : a) v = det_rand(rng);
			for (float &v : b) v = det_rand(rng);
			boil::sme2::gemm_f32(a.data(), b.data(), c.data(), M, N, K);
			reference_gemm(a.data(), b.data(), ref.data(), M, N, K);
			float max_err = 0.0f;
			for (size_t i = 0; i < c.size(); ++i) {
				max_err = std::max(max_err, std::abs(c[i] - ref[i]));
			}
			CHECK(max_err < 1e-4f);
		}

		// Blocked Cholesky SPD solve (n = 160 -> exercises SME2 Schur complement update).
		{
			constexpr uint32_t N = 160;
			std::vector<float> m(N * N), a(N * N), a_copy(N * N), x_true(N), b(N);
			for (float &v : m) v = det_rand(rng) * 0.1f;
			boil::sme2::syrk_f32(m.data(), a.data(), N, N);
			for (uint32_t i = 0; i < N; ++i) {
				a[i * N + i] += 8.0f;
				x_true[i] = det_rand(rng);
			}
			a_copy = a;
			for (uint32_t i = 0; i < N; ++i) {
				double sum = 0.0;
				for (uint32_t j = 0; j < N; ++j) {
					sum += static_cast<double>(a[i * N + j]) * static_cast<double>(x_true[j]);
				}
				b[i] = static_cast<float>(sum);
			}
			REQUIRE(boil::sme2::spd_solve_blocked_f32(a.data(), b.data(), N, 1u, 64u));
			float max_err = 0.0f;
			for (uint32_t i = 0; i < N; ++i) {
				max_err = std::max(max_err, std::abs(b[i] - x_true[i]));
			}
			CHECK(max_err < 1e-4f);
			(void)a_copy;
		}
	}
}

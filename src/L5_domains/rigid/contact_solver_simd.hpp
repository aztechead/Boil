// Boil Physics Engine — Layer 5A 4-Wide NEON AoSoA Contact Velocity Solver
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>

#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L5_domains/rigid/large_island_splitter.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace boil::rigid {

struct CompiledContactConstraint;

/// Compact 32-byte velocity state packed once before solve_velocity() and unpacked right after.
/// 1,240 bodies * 32 B = 38.75 KB, fitting comfortably inside 64 KB L1D on iPhone A-series and M5 Max P-cores.
struct alignas(32) HotVelBody {
	float vx = 0.0f;
	float vy = 0.0f;
	float vz = 0.0f;
	float inv_m = 0.0f;
	float wx = 0.0f;
	float wy = 0.0f;
	float wz = 0.0f;
	uint32_t dof_mask = 0u;
};
static_assert(sizeof(HotVelBody) == 32u);
static_assert(alignof(HotVelBody) == 32u);

/// Compact read-write impulse block per 4-manifold bundle (112 B < 128 B cache line).
/// Kept strictly separate from read-only prestep data so 12 velocity iterations never dirty RO lines.
struct alignas(16) ImpulseBlock4 {
	float lambda_n[4][4]; ///< Normal impulses [point_idx][lane]
	float t1_imp[4];      ///< Tangent 1 impulse [lane] (negated for flipped OneBodyCore4)
	float t2_imp[4];      ///< Tangent 2 impulse [lane]
	float twist_imp[4];   ///< Normal twist impulse [lane]
};
static_assert(sizeof(ImpulseBlock4) == 112u);

/// Read-only 4-manifold AoSoA prestep data for dynamic-dynamic contacts with full linear DOF.
/// Phase 1 fields come first, followed by Phase 2 friction/twist fields for streaming L1D locality.
struct alignas(16) TwoBodyPrestep4 {
	uint32_t body_a[4];
	uint32_t body_b[4];

	float nx[4], ny[4], nz[4];
	float t1x[4], t1y[4], t1z[4];
	float t2x[4], t2y[4], t2z[4];

	float alpha1[4][4];
	float alpha2[4][4];
	float beta1[4][4];
	float beta2[4][4];

	float inv_k_n[4][4];
	float scaled_bias[4][4]; ///< +inv_k_n * restitution_bias (0 for unused points)
	float k01[4], k02[4], k03[4], k12[4], k13[4], k23[4];

	float ua1x[4], ua1y[4], ua1z[4];
	float ua2x[4], ua2y[4], ua2z[4];
	float ub1x[4], ub1y[4], ub1z[4];
	float ub2x[4], ub2y[4], ub2z[4];

	float uanx[4], uany[4], uanz[4];
	float ubnx[4], ubny[4], ubnz[4];

	float kt00[4], kt01[4], kt11[4];
	float s_a1[4], s_a2[4], s_an[4];
	float s_b1[4], s_b2[4], s_bn[4];
	float fric_s[4], fric_k[4];
	float inv_k_twist[4], twist_radius[4];
};

/// Read-only 4-manifold AoSoA prestep data for dynamic-static/kinematic contacts.
/// Dynamic body is normalized to lane A so gather/scatter/angular ALU are cut in half
/// with zero concurrent writes to shared static body slots.
struct alignas(16) OneBodyPrestep4 {
	uint32_t body_a[4];

	float nx[4], ny[4], nz[4];
	float t1x[4], t1y[4], t1z[4];
	float t2x[4], t2y[4], t2z[4];

	float alpha1[4][4];
	float alpha2[4][4];

	float inv_k_n[4][4];
	float scaled_bias[4][4]; ///< +(restitution_bias - b_vn) * inv_k_n (0 for unused points)
	float k01[4], k02[4], k03[4], k12[4], k13[4], k23[4];

	float ua1x[4], ua1y[4], ua1z[4];
	float ua2x[4], ua2y[4], ua2z[4];
	float uanx[4], uany[4], uanz[4];

	float kt00[4], kt01[4], kt11[4];
	float s_a1[4], s_a2[4], s_an[4];
	float b_vt1[4], b_vt2[4], b_omega_n[4];
	float fric_s[4], fric_k[4];
	float inv_k_twist[4], twist_radius[4];
};

struct BundleMeta4 {
	uint32_t compiled_idx[4] = {};
	uint8_t point_count[4] = {};
	uint8_t flipped[4] = {};
};

/// Hoisted per-manifold invariants for tail leftovers and exotic DOF/rolling/spin manifolds.
struct FallbackHot {
	uint32_t compiled_idx = 0u;
	float m_a11 = 0.0f, m_a12 = 0.0f, m_a22 = 0.0f;
	float m_b11 = 0.0f, m_b12 = 0.0f, m_b22 = 0.0f;
	float s_a1 = 0.0f, s_a2 = 0.0f, s_b1 = 0.0f, s_b2 = 0.0f;
	float inv_m_sum = 0.0f;
	float scaled_bias[4] = {};
};

struct ColorSimdSlice {
	uint32_t two_start = 0u, two_count = 0u;
	uint32_t one_start = 0u, one_count = 0u;
	uint32_t fb_start = 0u, fb_count = 0u;
	uint32_t raw_count = 0u;
};

/// Reusable scratch storage for the 4-wide NEON AoSoA velocity solver.
struct SimdVelPlan {
	std::vector<HotVelBody> hot_bodies;
	std::vector<TwoBodyPrestep4> two_ro;
	std::vector<ImpulseBlock4> two_rw;
	std::vector<BundleMeta4> two_meta;
	std::vector<OneBodyPrestep4> one_ro;
	std::vector<ImpulseBlock4> one_rw;
	std::vector<BundleMeta4> one_meta;
	std::vector<FallbackHot> fallback;

	std::vector<uint32_t> part_two;
	std::vector<uint32_t> part_one;
	std::vector<uint32_t> part_fb;

	ColorSimdSlice colors[LargeIslandSplitter::kMaxColorBatches]{};
	ColorSimdSlice serial{};
	uint32_t active_colors = 0u;
	uint32_t max_raw_batch = 0u;
	uint32_t max_work_batch = 0u;
};

/// Packs HotVelBody, partitions color batches into homogeneous TwoBodyCore4/OneBodyCore4/FallbackScalar,
/// runs warm-start (when fused_warm_start is true) and velocity iterations in a single team launch,
/// and unpacks impulses + body velocities back into `compiled` and `bodies`.
void solve_velocity_simd(
	std::span<matter::LocalSolverBody> bodies,
	std::span<CompiledContactConstraint> compiled,
	uint32_t iterations,
	std::span<const LargeIslandSplitter::BatchRange> color_batches,
	const LargeIslandSplitter::BatchRange &serial_batch,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier,
	bool fused_warm_start,
	SimdVelPlan &plan) noexcept;

namespace simd_detail {

void pack_hot_bodies(
	std::span<const matter::LocalSolverBody> src,
	std::vector<HotVelBody> &dst) noexcept;

void unpack_hot_bodies(
	std::span<const HotVelBody> src,
	std::span<matter::LocalSolverBody> dst) noexcept;

void build_simd_plan(
	std::span<const CompiledContactConstraint> compiled,
	std::span<const LargeIslandSplitter::BatchRange> color_batches,
	const LargeIslandSplitter::BatchRange &serial_batch,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier,
	SimdVelPlan &plan) noexcept;

void unpack_impulses(
	const SimdVelPlan &plan,
	std::span<CompiledContactConstraint> compiled,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier) noexcept;

void warm_start_fallback_hot(
	HotVelBody *bodies,
	const FallbackHot &fb,
	const CompiledContactConstraint &c) noexcept;

void solve_fallback_hot(
	HotVelBody *bodies,
	const FallbackHot &fb,
	CompiledContactConstraint &c) noexcept;

} // namespace simd_detail

} // namespace boil::rigid

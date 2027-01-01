// Boil Physics Engine — Layer 6 Parallel 2-Level 3D CCD Spatial Grid & NEON Query
// SPDX-License-Identifier: MIT

#pragma once

#include "L6_world/world_impl.hpp"

#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <type_traits>

namespace boil::world {

inline constexpr double kCcdLocalRange = 1.0e6;
inline constexpr int kCcdGridMaxAxis = 40;
inline constexpr uint32_t kCcdGridMaxCells = 64000u;
inline constexpr uint32_t kCcdGridMaxBucketSize = 4096u;
inline constexpr uint32_t kCcdGridMaxCellsPerBody = 96u;
inline constexpr uint64_t kCcdGridMaxTotalRefs = 524288ull;
inline constexpr uint32_t kCcdCellHotTailPad = 3u;

inline constexpr float kCcdSpherePadBase = 0.0601f;
inline constexpr float kCcdSpherePadCoord = 2.5e-5f;

/// Single-rounding IEEE-754 ARM64 FMLA (acc + a * b), deterministic across all Apple Silicon chips.
[[nodiscard]] BOIL_FORCE_INLINE float32x4_t ccd_fmaq_f32(float32x4_t acc, float32x4_t a, float32x4_t b) noexcept {
	return vfmaq_f32(acc, a, b);
}

/// Single-rounding IEEE-754 ARM64 FMLS (acc - a * b), deterministic across all Apple Silicon chips.
[[nodiscard]] BOIL_FORCE_INLINE float32x4_t ccd_fmsq_f32(float32x4_t acc, float32x4_t a, float32x4_t b) noexcept {
	return vfmsq_f32(acc, a, b);
}

/// Fast non-negative clamped cell index without std::floor (safe for NaN, -inf, +inf).
[[nodiscard]] BOIL_FORCE_INLINE int ccd_grid_cidx(float v, float mn, float ic, int g) noexcept {
	const float t = (v - mn) * ic;
	if (!(t > 0.0f)) return 0;
	const float gf = static_cast<float>(g);
	if (t >= gf) return g - 1;
	return static_cast<int>(t);
}

/// Computes effective sphere-reject radius term baking in the per-body coordinate FP pad.
[[nodiscard]] BOIL_FORCE_INLINE float ccd_pack_effective_radius(float r_bound, float mc_b) noexcept {
	return r_bound + kCcdSpherePadBase + kCcdSpherePadCoord * mc_b;
}

/// Exact conservative per-axis half-extents bounding a body's swept shape around (b0.center + t * disp).
[[nodiscard]] BOIL_FORCE_INLINE WorldCore::CcdVoxelExt ccd_compute_voxel_ext(
	const spatial::SpaceBounds &b0, const geom::ShapeRecord *rec, bool has_ra,
	const math::SimdDVec3 &ang_vel, const math::SimdDVec3 &disp, double dt, const math::SimdDVec3 &s_rc) noexcept {
	math::SimdDVec3 s_he = b0.half_extents;
	if (has_ra && rec->kind != geom::ShapeKind::Sphere && ang_vel.length_sq() > 1.0e-12) {
		const math::SimdDVec3 lb_min = math::SimdDVec3::from_vec3f(rec->local_bounds.min);
		const math::SimdDVec3 lb_max = math::SimdDVec3::from_vec3f(rec->local_bounds.max);
		const double r_max = math::SimdDVec3::max(lb_min.abs(), lb_max.abs()).length();
		const double r_cap = r_max + ((lb_min + lb_max) * 0.5).length();
		s_he = math::SimdDVec3::min(
			s_he + math::SimdDVec3::splat(r_max * std::min(2.0, ang_vel.length() * dt)),
			math::SimdDVec3::splat(r_cap));
	}
	const double s_mc = std::max({std::abs(s_rc.x()), std::abs(s_rc.y()), std::abs(s_rc.z())});
	const double s_mh = std::max({s_he.x(), s_he.y(), s_he.z()});
	const double s_md = std::max({std::abs(disp.x()), std::abs(disp.y()), std::abs(disp.z())});
	const double pad = std::max(1.0e-3, (s_mc + s_mh + s_md) * 1.0e-5);
	return WorldCore::CcdVoxelExt{
		static_cast<float>(s_he.x() + pad),
		static_cast<float>(s_he.y() + pad),
		static_cast<float>(s_he.z() + pad),
		0.0f};
}

struct FastGridView {
	matter::SpacePos origin = matter::SpacePos::origin();
	float gmin_x = 0.0f, gmin_y = 0.0f, gmin_z = 0.0f;
	float gmax_x = 0.0f, gmax_y = 0.0f, gmax_z = 0.0f;
	float cell = 0.0f, inv_cell = 0.0f;
	int gx = 0, gy = 0, gz = 0;
	uint32_t gxy = 0u;
	std::span<const uint32_t> offsets;
	std::span<const WorldCore::CellFastHot> cell_hot;
	std::span<const uint32_t> overflow;
	std::span<const WorldCore::CcdFastEntry> local_fast, far_fast;
	std::span<const geom::LocalBounds> bvh_bounds;
	std::span<const WorldCore::CcdFastHot> hot_fast;
	std::span<const WorldCore::CcdVoxelExt> vox_ext;
	std::span<const uint8_t> in_fast;
	bool all_nonstatic = false;
};

struct CcdGridBuildParams {
	float minx = 0.0f, miny = 0.0f, minz = 0.0f;
	float maxx = 0.0f, maxy = 0.0f, maxz = 0.0f;
	double sx = 0.0, sy = 0.0, sz = 0.0;
	double sx2 = 0.0, sy2 = 0.0, sz2 = 0.0;
	double sum_ext = 0.0;
	int max_axis = kCcdGridMaxAxis;
	uint32_t max_cells = kCcdGridMaxCells;
};

/// Builds a deterministic, atomic-free 2-level coarse-bucketed CSR grid with cell-contiguous
/// 32-byte CellFastHot records using slab-tightened swept-capsule voxelization.
[[nodiscard]] bool build_ccd_fast_grid(
	WorldCore &core,
	const CcdGridBuildParams &params,
	FastGridView &out_view) noexcept;

/// 632 B (for N <= 5000) L1D-resident thread-local word-undo bitset for O(1) dedup with zero overflow.
struct alignas(64) CcdVisitedBitset {
	static constexpr uint32_t kInlineWords = 128u; // 1024 B inline covers up to 8192 entries with zero heap access.
	static constexpr uint32_t kMaxTouched = 256u;

	uint64_t inline_words[kInlineWords] = {};
	uint32_t touched[kMaxTouched] = {};
	core::AlignedBuffer<uint64_t> heap_words;
	uint64_t *words = inline_words;
	uint32_t word_count = kInlineWords;
	uint32_t n_touched = 0u;
	bool overflow_touched = false;

	BOIL_FORCE_INLINE void prepare(uint32_t max_items) noexcept {
		const uint32_t needed = (max_items + 63u) >> 6u;
		if (needed <= kInlineWords) {
			words = inline_words;
			word_count = needed;
		} else {
			if (heap_words.size() < needed) (void)heap_words.try_resize(needed, 0ull);
			words = heap_words.data();
			word_count = static_cast<uint32_t>(std::min<std::size_t>(needed, heap_words.size()));
		}
		n_touched = 0u;
		overflow_touched = false;
	}

	[[nodiscard]] BOIL_FORCE_INLINE bool try_mark(uint32_t idx) noexcept {
		const uint32_t widx = idx >> 6u;
		if (widx >= word_count) return true;
		const uint64_t mask = 1ull << (idx & 63u);
		uint64_t &w = words[widx];
		if ((w & mask) != 0ull) return false;
		if (w == 0ull) {
			if (n_touched < kMaxTouched) touched[n_touched++] = widx;
			else overflow_touched = true;
		}
		w |= mask;
		return true;
	}

	BOIL_FORCE_INLINE void clear() noexcept {
		if (overflow_touched) {
			std::fill_n(words, word_count, 0ull);
			overflow_touched = false;
		} else {
			for (uint32_t k = 0u; k < n_touched; ++k) words[touched[k]] = 0ull;
		}
		n_touched = 0u;
	}
};

struct CcdNoopMoved {
	void operator()(uint32_t) const noexcept {}
};

/// Conservative slab-tightened swept-capsule cell voxelizer.
/// Visits every grid cell overlapping segment(p0, p0 + d) + [-ex,ex]x[-ey,ey]x[-ez,ez] AT MOST ONCE,
/// strictly in canonical ascending (z, y, x) order.
/// Returns false (without finishing) if `reject_outside` is true and the capsule extends outside
/// [gmin, gmax] or exceeds `max_cells_budget`.
template <typename CellFn>
BOIL_FORCE_INLINE bool ccd_for_each_capsule_cell(
	float p0x, float p0y, float p0z,
	float dx, float dy, float dz,
	float ex, float ey, float ez,
	float gmin_x, float gmin_y, float gmin_z,
	float gmax_x, float gmax_y, float gmax_z,
	float cell, float inv_cell, int gx, int gy, int gz, uint32_t gxy,
	float t_end_limit,
	bool reject_outside,
	uint32_t max_cells_budget,
	CellFn &&on_cell) noexcept {
	const float p1x = p0x + dx, p1y = p0y + dy, p1z = p0z + dz;
	const float max_coord = std::max({
		std::abs(p0x), std::abs(p0y), std::abs(p0z),
		std::abs(p1x), std::abs(p1y), std::abs(p1z),
		std::max({ex, ey, ez}), cell});
	const float eps = std::max(1.0e-3f, 2.0e-5f * max_coord);
	const float px_e = ex + eps, py_e = ey + eps, pz_e = ez + eps;

	const float full_x0 = std::min(p0x, p1x) - px_e, full_x1 = std::max(p0x, p1x) + px_e;
	const float full_y0 = std::min(p0y, p1y) - py_e, full_y1 = std::max(p0y, p1y) + py_e;
	const float full_z0 = std::min(p0z, p1z) - pz_e, full_z1 = std::max(p0z, p1z) + pz_e;

	if (reject_outside) {
		if (full_x0 < gmin_x || full_x1 > gmax_x ||
		    full_y0 < gmin_y || full_y1 > gmax_y ||
		    full_z0 < gmin_z || full_z1 > gmax_z) return false;
	} else {
		if (full_x1 < gmin_x || full_x0 > gmax_x ||
		    full_y1 < gmin_y || full_y0 > gmax_y ||
		    full_z1 < gmin_z || full_z0 > gmax_z) return true;
	}

	const float t_max = std::clamp(t_end_limit, 0.0f, 1.0f);
	const float e1y = p0y + dy * t_max, e1z = p0z + dz * t_max;
	const int iz0 = ccd_grid_cidx(std::min(p0z, e1z) - pz_e, gmin_z, inv_cell, gz);
	const int iz1 = ccd_grid_cidx(std::max(p0z, e1z) + pz_e, gmin_z, inv_cell, gz);
	const float y_min_all = std::min(p0y, e1y) - py_e, y_max_all = std::max(p0y, e1y) + py_e;
	const int iy_all0 = ccd_grid_cidx(y_min_all, gmin_y, inv_cell, gy);
	const int iy_all1 = ccd_grid_cidx(y_max_all, gmin_y, inv_cell, gy);

	// Fast path: single Z-slab and single Y-row requires zero divisions and zero slab clips.
	if (iz0 == iz1 && iy_all0 == iy_all1) {
		const float e1x = p0x + dx * t_max;
		const float xmin = std::min(p0x, e1x) - px_e, xmax = std::max(p0x, e1x) + px_e;
		if (xmax < gmin_x || xmin > gmax_x) return true;
		const int ix0 = ccd_grid_cidx(xmin, gmin_x, inv_cell, gx);
		const int ix1 = ccd_grid_cidx(xmax, gmin_x, inv_cell, gx);
		if (reject_outside && static_cast<uint32_t>(ix1 - ix0 + 1) > max_cells_budget) return false;
		const uint32_t row = static_cast<uint32_t>(iz0) * gxy + static_cast<uint32_t>(iy_all0 * gx);
		for (int x = ix0; x <= ix1; ++x) {
			if (!on_cell(row + static_cast<uint32_t>(x), 0.0f)) return true;
		}
		return true;
	}

	const bool use_z_clip = (iz0 != iz1) && (std::abs(dz) > 1.0e-7f);
	const bool use_y_clip = (iy_all0 != iy_all1) && (std::abs(dy) > 1.0e-7f);
	const float inv_dz = use_z_clip ? (1.0f / dz) : 0.0f;
	const float inv_dy = use_y_clip ? (1.0f / dy) : 0.0f;
	const float z_lo_bias = gmin_z - pz_e, z_hi_bias = gmin_z + cell + pz_e;
	const float y_lo_bias = gmin_y - py_e, y_hi_bias = gmin_y + cell + py_e;
	uint32_t visited = 0u;

	for (int z = iz0; z <= iz1; ++z) {
		float tz0 = 0.0f, tz1 = t_max;
		if (use_z_clip) {
			const float z_slab = static_cast<float>(z) * cell;
			const float z_lo = z_lo_bias + z_slab, z_hi = z_hi_bias + z_slab;
			float ta = (z_lo - p0z) * inv_dz, tb = (z_hi - p0z) * inv_dz;
			if (ta > tb) { const float tmp = ta; ta = tb; tb = tmp; }
			tz0 = std::max(tz0, ta);
			tz1 = std::min(tz1, tb);
			if (tz0 > tz1) continue;
		}
		int iy0 = iy_all0, iy1 = iy_all1;
		if (use_z_clip) {
			const float sy0 = p0y + dy * tz0, sy1 = p0y + dy * tz1;
			const float ymin = std::min(sy0, sy1) - py_e, ymax = std::max(sy0, sy1) + py_e;
			if (ymax < gmin_y || ymin > gmax_y) continue;
			iy0 = ccd_grid_cidx(ymin, gmin_y, inv_cell, gy);
			iy1 = ccd_grid_cidx(ymax, gmin_y, inv_cell, gy);
		}
		const uint32_t z_base = static_cast<uint32_t>(z) * gxy;
		for (int y = iy0; y <= iy1; ++y) {
			float ty0 = tz0, ty1 = tz1;
			if (use_y_clip) {
				const float y_slab = static_cast<float>(y) * cell;
				const float y_lo = y_lo_bias + y_slab, y_hi = y_hi_bias + y_slab;
				float ta = (y_lo - p0y) * inv_dy, tb = (y_hi - p0y) * inv_dy;
				if (ta > tb) { const float tmp = ta; ta = tb; tb = tmp; }
				ty0 = std::max(ty0, ta);
				ty1 = std::min(ty1, tb);
				if (ty0 > ty1) continue;
			}
			const float sx0 = p0x + dx * ty0, sx1 = p0x + dx * ty1;
			const float xmin = std::min(sx0, sx1) - px_e, xmax = std::max(sx0, sx1) + px_e;
			if (xmax < gmin_x || xmin > gmax_x) continue;
			const int ix0 = ccd_grid_cidx(xmin, gmin_x, inv_cell, gx);
			const int ix1 = ccd_grid_cidx(xmax, gmin_x, inv_cell, gx);
			if (reject_outside) {
				const uint32_t row_len = static_cast<uint32_t>(ix1 - ix0 + 1);
				if (visited + row_len > max_cells_budget) return false;
				visited += row_len;
			}
			const uint32_t row = z_base + static_cast<uint32_t>(y * gx);
			for (int x = ix0; x <= ix1; ++x) {
				if (!on_cell(row + static_cast<uint32_t>(x), tz0)) return true;
			}
		}
	}
	return true;
}

/// Division-free scalar swept bounding-sphere test returning true iff strictly disjoint on [0, bt_f].
[[nodiscard]] BOIL_FORCE_INLINE bool ccd_sphere_reject_scalar(
	float ax, float ay, float az, float adx, float ady, float adz, float r_a_eff,
	float cx, float cy, float cz, float bdx, float bdy, float bdz, float r_b_eff,
	float bt_f, float bt_sq) noexcept {
	const float px = ax - cx, py = ay - cy, pz = az - cz;
	const float vx = adx - bdx, vy = ady - bdy, vz = adz - bdz;
	const float pp = __builtin_fmaf(pz, pz, __builtin_fmaf(py, py, px * px));
	const float r_sum = r_a_eff + r_b_eff;
	const float c = __builtin_fmaf(-r_sum, r_sum, pp);
	const float b = __builtin_fmaf(pz, vz, __builtin_fmaf(py, vy, px * vx));
	const float vv = __builtin_fmaf(vz, vz, __builtin_fmaf(vy, vy, vx * vx));
	if (b >= 0.0f) return c > 1.0e-5f * pp;
	const float neg_vt = -(vv * bt_f);
	if (b <= neg_vt) {
		const float end_d = __builtin_fmaf(bt_f, __builtin_fmaf(bt_f, vv, b + b), c);
		return end_d > 1.0e-5f * __builtin_fmaf(bt_sq, vv, pp);
	}
	const float disc = __builtin_fmaf(vv, c, -(b * b));
	return disc > 1.0e-5f * (vv * pp);
}

/// 4-wide NEON division-free swept bounding-sphere rejection across 4 contiguous 32B CellFastHot items.
/// Returns a 4-bit mask where bit k == 1 means lane k PASSED (cannot be rejected).
[[nodiscard]] BOIL_FORCE_INLINE uint32_t ccd_sphere_pass4_neon(
	const WorldCore::CellFastHot *p,
	float32x4_t ax, float32x4_t ay, float32x4_t az,
	float32x4_t adx, float32x4_t ady, float32x4_t adz,
	float32x4_t r_a_eff, float32x4_t bt_f, float32x4_t bt_sq,
	float32x4_t t_cur_v, float32x4_t rem_v, bool apply_time_shift) noexcept {
	const float32x4_t a0 = vld1q_f32(&p[0].cx);
	const float32x4_t a1 = vld1q_f32(&p[1].cx);
	const float32x4_t a2 = vld1q_f32(&p[2].cx);
	const float32x4_t a3 = vld1q_f32(&p[3].cx);
	const float32x4_t t0 = vtrn1q_f32(a0, a1);
	const float32x4_t t1 = vtrn2q_f32(a0, a1);
	const float32x4_t t2 = vtrn1q_f32(a2, a3);
	const float32x4_t t3 = vtrn2q_f32(a2, a3);
	float32x4_t cx = vreinterpretq_f32_u64(vtrn1q_u64(vreinterpretq_u64_f32(t0), vreinterpretq_u64_f32(t2)));
	float32x4_t cz = vreinterpretq_f32_u64(vtrn2q_u64(vreinterpretq_u64_f32(t0), vreinterpretq_u64_f32(t2)));
	float32x4_t cy = vreinterpretq_f32_u64(vtrn1q_u64(vreinterpretq_u64_f32(t1), vreinterpretq_u64_f32(t3)));
	const float32x4_t rb = vreinterpretq_f32_u64(vtrn2q_u64(vreinterpretq_u64_f32(t1), vreinterpretq_u64_f32(t3)));

	const float32x4_t b0 = vld1q_f32(&p[0].dx);
	const float32x4_t b1 = vld1q_f32(&p[1].dx);
	const float32x4_t b2 = vld1q_f32(&p[2].dx);
	const float32x4_t b3 = vld1q_f32(&p[3].dx);
	const float32x4_t u0 = vtrn1q_f32(b0, b1);
	const float32x4_t u1 = vtrn2q_f32(b0, b1);
	const float32x4_t u2 = vtrn1q_f32(b2, b3);
	const float32x4_t u3 = vtrn2q_f32(b2, b3);
	float32x4_t bdx = vreinterpretq_f32_u64(vtrn1q_u64(vreinterpretq_u64_f32(u0), vreinterpretq_u64_f32(u2)));
	float32x4_t bdz = vreinterpretq_f32_u64(vtrn2q_u64(vreinterpretq_u64_f32(u0), vreinterpretq_u64_f32(u2)));
	float32x4_t bdy = vreinterpretq_f32_u64(vtrn1q_u64(vreinterpretq_u64_f32(u1), vreinterpretq_u64_f32(u3)));

	if (apply_time_shift) {
		cx = ccd_fmaq_f32(cx, bdx, t_cur_v);
		cy = ccd_fmaq_f32(cy, bdy, t_cur_v);
		cz = ccd_fmaq_f32(cz, bdz, t_cur_v);
		bdx = vmulq_f32(bdx, rem_v);
		bdy = vmulq_f32(bdy, rem_v);
		bdz = vmulq_f32(bdz, rem_v);
	}

	const float32x4_t px = vsubq_f32(ax, cx), py = vsubq_f32(ay, cy), pz = vsubq_f32(az, cz);
	const float32x4_t vx = vsubq_f32(adx, bdx), vy = vsubq_f32(ady, bdy), vz = vsubq_f32(adz, bdz);
	const float32x4_t pp = ccd_fmaq_f32(ccd_fmaq_f32(vmulq_f32(px, px), py, py), pz, pz);
	const float32x4_t r_sum = vaddq_f32(r_a_eff, rb);
	const float32x4_t c = ccd_fmsq_f32(pp, r_sum, r_sum);
	const float32x4_t b = ccd_fmaq_f32(ccd_fmaq_f32(vmulq_f32(px, vx), py, vy), pz, vz);
	const float32x4_t vv = ccd_fmaq_f32(ccd_fmaq_f32(vmulq_f32(vx, vx), vy, vy), vz, vz);

	const float32x4_t zero = vdupq_n_f32(0.0f);
	const float32x4_t eps_k = vdupq_n_f32(1.0e-5f);
	const float32x4_t neg_vt = vnegq_f32(vmulq_f32(vv, bt_f));
	const float32x4_t end_d = ccd_fmaq_f32(c, bt_f, ccd_fmaq_f32(vaddq_f32(b, b), bt_f, vv));
	const float32x4_t end_eps = vmulq_f32(eps_k, ccd_fmaq_f32(pp, bt_sq, vv));
	const float32x4_t disc = ccd_fmsq_f32(vmulq_f32(vv, c), b, b);
	const float32x4_t disc_eps = vmulq_f32(eps_k, vmulq_f32(vv, pp));

	const uint32x4_t b_ge_0 = vcgeq_f32(b, zero);
	const uint32x4_t b_le_nvt = vcleq_f32(b, neg_vt);
	const uint32x4_t rej1 = vandq_u32(b_ge_0, vcgtq_f32(c, vmulq_f32(eps_k, pp)));
	const uint32x4_t rej2 = vandq_u32(vandq_u32(vmvnq_u32(b_ge_0), b_le_nvt), vcgtq_f32(end_d, end_eps));
	const uint32x4_t rej3 = vandq_u32(vmvnq_u32(vorrq_u32(b_ge_0, b_le_nvt)), vcgtq_f32(disc, disc_eps));
	const uint32x4_t pass = vmvnq_u32(vorrq_u32(rej1, vorrq_u32(rej2, rej3)));
	static constexpr uint32_t kLaneBits[4] = {1u, 2u, 4u, 8u};
	return vaddvq_u32(vandq_u32(pass, vld1q_u32(kLaneBits)));
}

/// Queries the cell-contiguous 32B CCD spatial grid with slab-tightened capsule traversal,
/// 4-wide NEON division-free sphere rejection, and O(1) L1D word-undo bitset deduplication.
/// Note: g.cell_hot must have kCcdCellHotTailPad (3) readable sentinel entries past the last cell.
template <typename Fn, typename MovedFn = CcdNoopMoved>
BOIL_FORCE_INLINE void ccd_query_fast_grid_with_bitset(
	const FastGridView &g, uint32_t slot_a, const math::SimdDVec3 &s_rc, const math::SimdDVec3 &disp,
	const math::SimdDVec3 &ext, bool has_ra, double r_a, const double &best_t, float t_cur_frac, float rem_frac,
	CcdVisitedBitset &seen, CcdVisitedBitset *seen_moved,
	Fn &&on_fi, const WorldCore *moved_core = nullptr, std::span<const uint8_t> handled_flags = {},
	std::span<const uint32_t> vel_ver = {}, MovedFn &&on_moved_slot = CcdNoopMoved{}) noexcept {
	constexpr bool kWithMoved = !std::is_same_v<std::decay_t<MovedFn>, CcdNoopMoved>;

	const math::SimdVec3 s_rc_f = s_rc.to_vec3f(), d_f = disp.to_vec3f(), e_f = ext.to_vec3f();
	const float ax = s_rc_f.x(), ay = s_rc_f.y(), az = s_rc_f.z();
	const float adx = d_f.x(), ady = d_f.y(), adz = d_f.z();
	const float ex = e_f.x(), ey = e_f.y(), ez = e_f.z();
	const float mc_a_f = std::max({std::abs(ax), std::abs(ay), std::abs(az), std::abs(adx), std::abs(ady), std::abs(adz)});
	const float r_a_eff = static_cast<float>(r_a) + kCcdSpherePadCoord * mc_a_f;

	const float32x4_t ax4 = vdupq_n_f32(ax), ay4 = vdupq_n_f32(ay), az4 = vdupq_n_f32(az);
	const float32x4_t adx4 = vdupq_n_f32(adx), ady4 = vdupq_n_f32(ady), adz4 = vdupq_n_f32(adz);
	const float32x4_t ra4 = vdupq_n_f32(r_a_eff);
	const float32x4_t t_cur4 = vdupq_n_f32(t_cur_frac), rem4 = vdupq_n_f32(rem_frac);

	const uint32_t n_local = static_cast<uint32_t>(g.hot_fast.size());
	seen.prepare(n_local);
	const bool check_moved = kWithMoved && moved_core != nullptr && seen_moved != nullptr &&
	                         !moved_core->scratch_ccd_moved_head.empty() && !moved_core->scratch_ccd_moved.empty();
	if constexpr (kWithMoved) {
		if (check_moved) seen_moved->prepare(static_cast<uint32_t>(handled_flags.size()));
	}

	const WorldCore::CellFastHot *cell_hot_ptr = g.cell_hot.data();
	const uint32_t *offsets_ptr = g.offsets.data();
	const WorldCore::CcdFastHot *hot_ptr = g.hot_fast.data();
	const geom::LocalBounds *bvh_ptr = g.bvh_bounds.data();
	const geom::LocalBounds full_box{
		math::SimdVec3(std::min(ax, ax + adx) - ex, std::min(ay, ay + ady) - ey, std::min(az, az + adz) - ez),
		math::SimdVec3(std::max(ax, ax + adx) + ex, std::max(ay, ay + ady) + ey, std::max(az, az + adz) + ez)};

	auto emit_moved = [&](uint32_t ei) noexcept {
		if constexpr (kWithMoved) {
			const auto &me = moved_core->scratch_ccd_moved[ei];
			if (me.slot == slot_a || (me.slot < vel_ver.size() && me.ver != vel_ver[me.slot])) return;
			if (me.lb.is_valid() && !full_box.overlaps(me.lb)) return;
			if (!seen_moved->try_mark(me.slot)) return;
			on_moved_slot(me.slot);
		}
	};

	auto process_survivor = [&](uint32_t fi) noexcept {
		if constexpr (kWithMoved) {
			const uint32_t slot_b = hot_ptr[fi].slot;
			if (slot_b == slot_a) return;
			const uint8_t hf = (slot_b < handled_flags.size()) ? handled_flags[slot_b] : uint8_t{0u};
			if (hf == 3u) return;
			if (hf == 2u && !full_box.overlaps(bvh_ptr[fi])) return;
		}
		if (!seen.try_mark(fi)) return;
		on_fi(fi);
	};

	auto scan_cell = [&](uint32_t ci, float tz0) noexcept -> bool {
		if (static_cast<double>(tz0) > best_t + 1.0e-5) return true;
		uint32_t j = offsets_ptr[ci];
		const uint32_t je = offsets_ptr[ci + 1u];
		if (j < je) {
			if (has_ra) {
				const float bt_f = std::min(1.0f, static_cast<float>(best_t) + 1.0e-6f);
				const float bt_sq = bt_f * bt_f;
				const float32x4_t bt4 = vdupq_n_f32(bt_f), bt_sq4 = vdupq_n_f32(bt_sq);
				if constexpr (!kWithMoved) {
					while (j < je) {
						const uint32_t rem = je - j;
						if (rem >= 2u) {
							const WorldCore::CellFastHot *p = cell_hot_ptr + j;
							uint32_t mask = ccd_sphere_pass4_neon(p, ax4, ay4, az4, adx4, ady4, adz4, ra4, bt4, bt_sq4, t_cur4, rem4, false);
							if (rem < 4u) mask &= (1u << rem) - 1u;
							while (mask != 0u) {
								const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(mask));
								mask &= mask - 1u;
								const uint32_t fi = p[lane].fi;
								if (seen.try_mark(fi)) on_fi(fi);
							}
							j += (rem < 4u) ? rem : 4u;
						} else {
							const WorldCore::CellFastHot &h = cell_hot_ptr[j];
							if (!ccd_sphere_reject_scalar(ax, ay, az, adx, ady, adz, r_a_eff, h.cx, h.cy, h.cz, h.dx, h.dy, h.dz, h.r_eff, bt_f, bt_sq) &&
							    seen.try_mark(h.fi)) {
								on_fi(h.fi);
							}
							++j;
						}
					}
				} else {
					while (j < je) {
						const uint32_t rem = je - j;
						if (rem >= 2u) {
							const uint32_t lim = (rem < 4u) ? rem : 4u;
							const WorldCore::CellFastHot *p = cell_hot_ptr + j;
							uint32_t mask = ccd_sphere_pass4_neon(p, ax4, ay4, az4, adx4, ady4, adz4, ra4, bt4, bt_sq4, t_cur4, rem4, true);
							mask &= (rem < 4u) ? ((1u << rem) - 1u) : 0xFu;
							for (uint32_t lane = 0u; lane < lim; ++lane) {
								const uint32_t fi = p[lane].fi;
								const uint32_t slot_b = hot_ptr[fi].slot;
								const uint8_t hf = (slot_b < handled_flags.size()) ? handled_flags[slot_b] : uint8_t{0u};
								if (hf == 2u) mask |= (1u << lane);
							}
							while (mask != 0u) {
								const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(mask));
								mask &= mask - 1u;
								process_survivor(p[lane].fi);
							}
							j += lim;
						} else {
							const WorldCore::CellFastHot &h = cell_hot_ptr[j];
							const uint32_t slot_b = hot_ptr[h.fi].slot;
							if (slot_b != slot_a) {
								const uint8_t hf = (slot_b < handled_flags.size()) ? handled_flags[slot_b] : uint8_t{0u};
								const bool ok = (hf == 2u)
									? full_box.overlaps(bvh_ptr[h.fi])
									: ((hf != 3u) && !ccd_sphere_reject_scalar(
										ax, ay, az, adx, ady, adz, r_a_eff,
										h.cx + h.dx * t_cur_frac, h.cy + h.dy * t_cur_frac, h.cz + h.dz * t_cur_frac,
										h.dx * rem_frac, h.dy * rem_frac, h.dz * rem_frac, h.r_eff, bt_f, bt_sq));
								if (ok && seen.try_mark(h.fi)) on_fi(h.fi);
							}
							++j;
						}
					}
				}
			} else {
				for (; j < je; ++j) process_survivor(cell_hot_ptr[j].fi);
			}
		}
		if constexpr (kWithMoved) {
			if (check_moved) {
				for (uint32_t ni = moved_core->scratch_ccd_moved_head[ci]; ni != kInvalidIndex; ni = moved_core->scratch_ccd_moved_nodes[ni].next) {
					emit_moved(moved_core->scratch_ccd_moved_nodes[ni].entry);
				}
			}
		}
		return true;
	};

	const float t_init = std::min(1.0f, static_cast<float>(best_t) + 1.0e-5f);
	(void)ccd_for_each_capsule_cell(
		ax, ay, az, adx, ady, adz, ex, ey, ez,
		g.gmin_x, g.gmin_y, g.gmin_z, g.gmax_x, g.gmax_y, g.gmax_z,
		g.cell, g.inv_cell, g.gx, g.gy, g.gz, g.gxy,
		t_init, false, 0u, scan_cell);

	const float bt_f = std::min(1.0f, static_cast<float>(best_t) + 1.0e-6f);
	const float bt_sq = bt_f * bt_f;
	for (const uint32_t fi : g.overflow) {
		if constexpr (kWithMoved) {
			const WorldCore::CcdFastHot &h = hot_ptr[fi];
			if (h.slot == slot_a) continue;
			const uint8_t hf = (h.slot < handled_flags.size()) ? handled_flags[h.slot] : uint8_t{0u};
			if (hf == 3u) continue;
			if (hf == 2u) {
				if (!full_box.overlaps(bvh_ptr[fi])) continue;
			} else if (has_ra && ccd_sphere_reject_scalar(
				ax, ay, az, adx, ady, adz, r_a_eff,
				h.cx + h.dx * t_cur_frac, h.cy + h.dy * t_cur_frac, h.cz + h.dz * t_cur_frac,
				h.dx * rem_frac, h.dy * rem_frac, h.dz * rem_frac, h.r_eff, bt_f, bt_sq)) {
				continue;
			}
		} else {
			const WorldCore::CcdFastHot &h = hot_ptr[fi];
			if (has_ra && ccd_sphere_reject_scalar(ax, ay, az, adx, ady, adz, r_a_eff, h.cx, h.cy, h.cz, h.dx, h.dy, h.dz, h.r_eff, bt_f, bt_sq)) continue;
		}
		if (seen.try_mark(fi)) on_fi(fi);
	}
	if constexpr (kWithMoved) {
		if (check_moved) {
			for (const uint32_t ei : moved_core->scratch_ccd_moved_overflow.span()) emit_moved(ei);
			seen_moved->clear();
		}
	}
	seen.clear();
}

template <typename Fn, typename MovedFn = CcdNoopMoved>
BOIL_FORCE_INLINE void ccd_query_fast_grid(
	const FastGridView &g, uint32_t slot_a, const math::SimdDVec3 &s_rc, const math::SimdDVec3 &disp,
	const math::SimdDVec3 &ext, bool has_ra, double r_a, const double &best_t, float t_cur_frac, float rem_frac,
	Fn &&on_fi, const WorldCore *moved_core = nullptr, std::span<const uint8_t> handled_flags = {},
	std::span<const uint32_t> vel_ver = {}, MovedFn &&on_moved_slot = CcdNoopMoved{}) noexcept {
	constexpr bool kWithMoved = !std::is_same_v<std::decay_t<MovedFn>, CcdNoopMoved>;
	thread_local CcdVisitedBitset tl_seen;
	thread_local CcdVisitedBitset tl_seen_moved;
	ccd_query_fast_grid_with_bitset(
		g, slot_a, s_rc, disp, ext, has_ra, r_a, best_t, t_cur_frac, rem_frac,
		tl_seen, kWithMoved ? &tl_seen_moved : nullptr,
		std::forward<Fn>(on_fi), moved_core, handled_flags, vel_ver, std::forward<MovedFn>(on_moved_slot));
}

} // namespace boil::world
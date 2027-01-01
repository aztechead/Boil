// Boil Physics Engine — Layer 6 Parallel 2-Level 3D CCD Spatial Grid Build
// SPDX-License-Identifier: MIT

#include "L6_world/ccd_grid.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace boil::world {

namespace {

inline constexpr uint32_t kParallelGridThreshold = 256u;
inline constexpr uint32_t kTargetBodiesPerChunk = 128u;
inline constexpr uint32_t kMinBucketShift = 8u; // 256 cells = 1 KB L1D histogram (keeps all cores fed!)

[[nodiscard]] BOIL_FORCE_INLINE WorldCore::CellFastHot make_cell_hot(const WorldCore::CcdFastHot &h, uint32_t fi) noexcept {
	return WorldCore::CellFastHot{h.cx, h.cy, h.cz, h.r_eff, h.dx, h.dy, h.dz, fi};
}

} // namespace

bool build_ccd_fast_grid(
	WorldCore &core,
	const CcdGridBuildParams &params,
	FastGridView &out_view) noexcept {
	const auto local_fast = core.scratch_ccd_local_fast.span();
	const auto far_fast = core.scratch_ccd_far_fast.span();
	const auto bvh_bounds = core.scratch_ccd_bvh_bounds.span();
	const auto hot_fast = core.scratch_ccd_hot.span();
	const auto vox_ext = core.scratch_ccd_vox_ext.span();
	const auto in_fast = core.scratch_ccd_in_fast.span();
	core.scratch_ccd_grid_overflow.clear();

	const uint32_t n = static_cast<uint32_t>(hot_fast.size());
	if (n < 128u || vox_ext.size() != n) return false;

	// Clamp grid domain to 3-sigma core so far-flying outliers never inflate cell size.
	const double inv_n = 1.0 / static_cast<double>(n);
	const double mx = params.sx * inv_n, my = params.sy * inv_n, mz = params.sz * inv_n;
	const float avg_he = std::max(0.25f, static_cast<float>(params.sum_ext / (6.0 * static_cast<double>(n))));
	const float rx = std::max(avg_he * 4.0f, static_cast<float>(3.0 * std::sqrt(std::max(0.0, params.sx2 * inv_n - mx * mx))) + avg_he * 2.0f);
	const float ry = std::max(avg_he * 4.0f, static_cast<float>(3.0 * std::sqrt(std::max(0.0, params.sy2 * inv_n - my * my))) + avg_he * 2.0f);
	const float rz = std::max(avg_he * 4.0f, static_cast<float>(3.0 * std::sqrt(std::max(0.0, params.sz2 * inv_n - mz * mz))) + avg_he * 2.0f);

	const float gmin_x = std::max(params.minx, static_cast<float>(mx) - rx);
	const float gmax_x = std::min(params.maxx, static_cast<float>(mx) + rx);
	const float gmin_y = std::max(params.miny, static_cast<float>(my) - ry);
	const float gmax_y = std::min(params.maxy, static_cast<float>(my) + ry);
	const float gmin_z = std::max(params.minz, static_cast<float>(mz) - rz);
	const float gmax_z = std::min(params.maxz, static_cast<float>(mz) + rz);

	const float span_x = gmax_x - gmin_x, span_y = gmax_y - gmin_y, span_z = gmax_z - gmin_z;
	const float span_max = std::max({span_x, span_y, span_z});
	if (!std::isfinite(span_max) || span_max <= 1.0e-3f || span_max > 2.0e6f) return false;

	// Size cell from body count (targeting ~1.5-2.5 32B entries per cell so each non-empty cell fits 1x 128B line!)
	// and never finer than the average swept extent diameter.
	const float target_axis_f = std::clamp(std::ceil(std::cbrt(1.4 * static_cast<double>(n))), 8.0, static_cast<double>(std::max(8, params.max_axis)));
	const float cell = std::max(span_max / static_cast<float>(target_axis_f), std::max(avg_he * 2.0f, 0.25f));
	const float inv_cell = 1.0f / cell;
	const int gx = std::clamp(static_cast<int>(std::ceil(span_x * inv_cell)), 1, params.max_axis);
	const int gy = std::clamp(static_cast<int>(std::ceil(span_y * inv_cell)), 1, params.max_axis);
	const int gz = std::clamp(static_cast<int>(std::ceil(span_z * inv_cell)), 1, params.max_axis);
	const uint32_t gxy = static_cast<uint32_t>(gx * gy);
	const uint32_t total_cells = gxy * static_cast<uint32_t>(gz);
	if (total_cells == 0u || total_cells > params.max_cells) return false;
	if (core.scratch_ccd_grid_offsets.try_resize(static_cast<std::size_t>(total_cells) + 1u, 0u) != ErrorCode::Ok) return false;

	// Choose power-of-2 bucket size keeping num_buckets <= 32 and fine_hist <= 4096 entries (16 KB L1D).
	uint32_t bucket_shift = kMinBucketShift;
	uint32_t num_buckets = (total_cells + ((1u << bucket_shift) - 1u)) >> bucket_shift;
	while (num_buckets > WorldCore::kCcdGridMaxBuckets) {
		++bucket_shift;
		num_buckets = (total_cells + ((1u << bucket_shift) - 1u)) >> bucket_shift;
	}
	const uint32_t bucket_size = 1u << bucket_shift;
	if (bucket_size > kCcdGridMaxBucketSize) return false;

	// Deterministic chunk count derived solely from n (independent of thread/core count).
	const uint32_t chunk_count = (n >= kParallelGridThreshold)
		? std::clamp<uint32_t>((n + kTargetBodiesPerChunk - 1u) / kTargetBodiesPerChunk, 1u, WorldCore::kCcdGridMaxChunks)
		: 1u;
	if (core.scratch_ccd_grid_coarse_counts.try_resize(chunk_count) != ErrorCode::Ok ||
	    core.scratch_ccd_grid_coarse_dst.try_resize(chunk_count) != ErrorCode::Ok) return false;

	auto coarse_counts = core.scratch_ccd_grid_coarse_counts.span();
	auto coarse_dst = core.scratch_ccd_grid_coarse_dst.span();
	const bool use_par = (chunk_count >= 2u);
	const substrate::JobTier chunk_tier =
		(core.step_allow_all_cores && core.scheduler.should_use_all_cores(chunk_count, 2u))
			? substrate::JobTier::All : substrate::JobTier::Performance;

	// Pass 1: Voxelize each body ONCE (slab-tightened capsule, zero std::floor) into chunk-local pairs.
	// Track live pair counts separately to avoid AlignedBuffer::try_resize zero-initializing per body.
	uint8_t chunk_ok[WorldCore::kCcdGridMaxChunks] = {};
	uint32_t chunk_pair_count[WorldCore::kCcdGridMaxChunks] = {};
	auto pass1_chunk = [&](uint32_t ch) noexcept {
		const uint32_t begin = static_cast<uint32_t>((static_cast<uint64_t>(ch) * n) / chunk_count);
		const uint32_t end = static_cast<uint32_t>((static_cast<uint64_t>(ch + 1u) * n) / chunk_count);
		auto &pairs = core.scratch_ccd_grid_chunk_pairs[ch];
		auto &ovf = core.scratch_ccd_grid_chunk_overflow[ch];
		pairs.clear();
		ovf.clear();
		const std::size_t min_cap = std::max<std::size_t>(kCcdGridMaxCellsPerBody, static_cast<std::size_t>(end - begin) * 8u);
		if (pairs.capacity() < min_cap) {
			if (pairs.try_reserve(std::max<std::size_t>(min_cap, static_cast<std::size_t>(end - begin) * 16u)) != ErrorCode::Ok) {
				chunk_ok[ch] = 0u;
				return;
			}
		}
		uint32_t *hist = coarse_counts[ch].counts;
		std::fill_n(hist, num_buckets, 0u);
		std::size_t write_sz = 0u;
		bool ok = true;
		for (uint32_t fi = begin; fi < end; ++fi) {
			const WorldCore::CcdFastHot &h = hot_fast[fi];
			const WorldCore::CcdVoxelExt &ve = vox_ext[fi];
			if (write_sz + kCcdGridMaxCellsPerBody > pairs.capacity()) {
				const std::size_t next_cap = std::max(pairs.capacity() * 2u, write_sz + kCcdGridMaxCellsPerBody);
				// Ensure live bytes are preserved across reallocation by updating size only before reserve.
				const std::size_t prev_live = pairs.size();
				if (write_sz > prev_live) {
					core::AlignedBuffer<WorldCore::CcdGridPair> grown;
					if (grown.try_reserve(next_cap) != ErrorCode::Ok) { ok = false; break; }
					for (std::size_t i = 0u; i < write_sz; ++i) (void)grown.try_push_back(pairs[i]);
					pairs = std::move(grown);
				} else if (pairs.try_reserve(next_cap) != ErrorCode::Ok) { ok = false; break; }
			}
			WorldCore::CcdGridPair *out = pairs.data() + write_sz;
			uint32_t cell_cnt = 0u;
			const bool fits = ccd_for_each_capsule_cell(
				h.cx, h.cy, h.cz, h.dx, h.dy, h.dz, ve.ex, ve.ey, ve.ez,
				gmin_x, gmin_y, gmin_z, gmax_x, gmax_y, gmax_z,
				cell, inv_cell, gx, gy, gz, gxy,
				1.0f, true, kCcdGridMaxCellsPerBody,
				[&](uint32_t c, float) noexcept -> bool {
					if (cell_cnt >= kCcdGridMaxCellsPerBody) return false;
					out[cell_cnt++] = WorldCore::CcdGridPair{c, fi};
					++hist[c >> bucket_shift];
					return true;
				});
			if (!fits) {
				for (uint32_t k = 0u; k < cell_cnt; ++k) --hist[out[k].cell >> bucket_shift];
				if (ovf.try_push_back(fi) != ErrorCode::Ok) { ok = false; break; }
				continue;
			}
			write_sz += cell_cnt;
		}
		chunk_pair_count[ch] = static_cast<uint32_t>(write_sz);
		chunk_ok[ch] = ok ? 1u : 0u;
	};

	if (use_par) {
		core.scheduler.parallel_for(chunk_count, 1u, [&](uint32_t b, uint32_t e) noexcept {
			for (uint32_t ch = b; ch < e; ++ch) pass1_chunk(ch);
		}, chunk_tier);
	} else {
		pass1_chunk(0u);
	}

	for (uint32_t ch = 0u; ch < chunk_count; ++ch) {
		if (chunk_ok[ch] == 0u) return false;
	}

	// Merge overflow lists in canonical ascending chunk/fi order.
	for (uint32_t ch = 0u; ch < chunk_count; ++ch) {
		for (const uint32_t fi : core.scratch_ccd_grid_chunk_overflow[ch].span()) {
			if (core.scratch_ccd_grid_overflow.try_push_back(fi) != ErrorCode::Ok) return false;
		}
	}

	// Serial prefix sum over [num_buckets x chunk_count] (<= 32 x 64 = 2048 ops, < 1 us).
	// Preserves exact canonical ascending fi order within every bucket and cell!
	uint32_t bucket_off[WorldCore::kCcdGridMaxBuckets + 1u] = {};
	uint64_t total_refs = 0ull;
	for (uint32_t b = 0u; b < num_buckets; ++b) {
		bucket_off[b] = static_cast<uint32_t>(total_refs);
		for (uint32_t ch = 0u; ch < chunk_count; ++ch) {
			coarse_dst[ch].counts[b] = static_cast<uint32_t>(total_refs);
			total_refs += coarse_counts[ch].counts[b];
		}
	}
	bucket_off[num_buckets] = static_cast<uint32_t>(total_refs);
	if (total_refs > kCcdGridMaxTotalRefs) return false;

	const std::size_t refs_sz = static_cast<std::size_t>(total_refs);
	if (core.scratch_ccd_grid_coarse_pairs.try_resize(refs_sz) != ErrorCode::Ok ||
	    core.scratch_ccd_grid_cell_hot.try_resize(refs_sz + kCcdCellHotTailPad) != ErrorCode::Ok) return false;
	for (uint32_t p = 0u; p < kCcdCellHotTailPad; ++p) {
		core.scratch_ccd_grid_cell_hot[refs_sz + p] = WorldCore::CellFastHot{1.0e20f, 1.0e20f, 1.0e20f, -1.0e10f, 0.0f, 0.0f, 0.0f, kInvalidIndex};
	}

	auto g_off = core.scratch_ccd_grid_offsets.span();
	auto coarse_pairs = core.scratch_ccd_grid_coarse_pairs.span();
	auto cell_hot = core.scratch_ccd_grid_cell_hot.span();

	// Single-chunk fast path skips Pass 2 copy entirely and sorts directly from chunk_pairs[0].
	std::span<const WorldCore::CcdGridPair> bucket_src = coarse_pairs;
	if (use_par) {
		// Pass 2: Parallel scatter from chunk-local pairs into coarse-bucket slices (zero atomics!).
		auto pass2_chunk = [&](uint32_t ch) noexcept {
			uint32_t *dst = coarse_dst[ch].counts;
			const WorldCore::CcdGridPair *src = core.scratch_ccd_grid_chunk_pairs[ch].data();
			const uint32_t cnt = chunk_pair_count[ch];
			for (uint32_t i = 0u; i < cnt; ++i) {
				const WorldCore::CcdGridPair p = src[i];
				coarse_pairs[dst[p.cell >> bucket_shift]++] = p;
			}
		};
		core.scheduler.parallel_for(chunk_count, 1u, [&](uint32_t b, uint32_t e) noexcept {
			for (uint32_t ch = b; ch < e; ++ch) pass2_chunk(ch);
		}, chunk_tier);
	} else {
		bucket_src = std::span<const WorldCore::CcdGridPair>(core.scratch_ccd_grid_chunk_pairs[0u].data(), chunk_pair_count[0u]);
	}

	// Pass 3: Parallel fine counting sort & cell-contiguous 32B CellFastHot scatter per disjoint bucket.
	// Each bucket touches ONLY [cell_lo, cell_hi) (<= 16 KB L1D hist) and [p_begin, p_end) (zero atomics!).
	auto pass3_bucket = [&](uint32_t b) noexcept {
		const uint32_t cell_lo = b << bucket_shift;
		const uint32_t cell_hi = std::min(total_cells, cell_lo + bucket_size);
		const uint32_t b_len = cell_hi - cell_lo;
		const uint32_t p_begin = bucket_off[b];
		const uint32_t p_end = bucket_off[b + 1u];
		if (p_begin == p_end) {
			std::fill_n(g_off.data() + cell_lo, b_len, p_begin);
			return;
		}
		if (!use_par) {
			// Single-chunk fast path has all pairs in chunk 0 (not bucket-grouped); skip via single pass below.
			return;
		}
		alignas(128) uint32_t local_cnt[kCcdGridMaxBucketSize];
		std::fill_n(local_cnt, b_len, 0u);
		const WorldCore::CcdGridPair *src_ptr = bucket_src.data();
		for (uint32_t i = p_begin; i < p_end; ++i) {
			++local_cnt[src_ptr[i].cell - cell_lo];
		}
		uint32_t cur = p_begin;
		for (uint32_t k = 0u; k < b_len; ++k) {
			const uint32_t cnt = local_cnt[k];
			g_off[cell_lo + k] = cur;
			local_cnt[k] = cur;
			cur += cnt;
		}
		const WorldCore::CcdFastHot *hot_ptr = hot_fast.data();
		WorldCore::CellFastHot *out_ptr = cell_hot.data();
		for (uint32_t i = p_begin; i < p_end; ++i) {
			const WorldCore::CcdGridPair p = src_ptr[i];
			const uint32_t dst = local_cnt[p.cell - cell_lo]++;
			out_ptr[dst] = make_cell_hot(hot_ptr[p.fi], p.fi);
		}
	};

	if (use_par) {
		const substrate::JobTier bucket_tier =
			(core.step_allow_all_cores && core.scheduler.should_use_all_cores(num_buckets, 2u))
				? substrate::JobTier::All : substrate::JobTier::Performance;
		core.scheduler.parallel_for(num_buckets, 1u, [&](uint32_t b, uint32_t e) noexcept {
			for (uint32_t bi = b; bi < e; ++bi) pass3_bucket(bi);
		}, bucket_tier);
	} else {
		// Serial path (n < 256): single contiguous fine count + scatter straight from chunk 0.
		std::fill_n(g_off.data(), static_cast<std::size_t>(total_cells) + 1u, 0u);
		const std::span<const WorldCore::CcdGridPair> pairs(core.scratch_ccd_grid_chunk_pairs[0u].data(), chunk_pair_count[0u]);
		for (const WorldCore::CcdGridPair &p : pairs) ++g_off[p.cell + 1u];
		uint32_t cur = 0u;
		for (uint32_t c = 0u; c < total_cells; ++c) {
			const uint32_t cnt = g_off[c + 1u];
			g_off[c] = cur;
			cur += cnt;
		}
		g_off[total_cells] = cur;
		const std::size_t min_pairs = (static_cast<std::size_t>(total_cells) + 1u) / 2u;
		if (core.scratch_ccd_grid_coarse_pairs.size() < min_pairs &&
		    core.scratch_ccd_grid_coarse_pairs.try_resize(min_pairs) != ErrorCode::Ok) return false;
		uint32_t *cursor = reinterpret_cast<uint32_t *>(core.scratch_ccd_grid_coarse_pairs.data());
		std::memcpy(cursor, g_off.data(), static_cast<std::size_t>(total_cells) * sizeof(uint32_t));
		for (const WorldCore::CcdGridPair &p : pairs) {
			cell_hot[cursor[p.cell]++] = make_cell_hot(hot_fast[p.fi], p.fi);
		}
	}
	g_off[total_cells] = static_cast<uint32_t>(total_refs);

	out_view = FastGridView{
		out_view.origin, gmin_x, gmin_y, gmin_z, gmax_x, gmax_y, gmax_z, cell, inv_cell,
		gx, gy, gz, gxy, g_off, cell_hot.subspan(0u, refs_sz), core.scratch_ccd_grid_overflow.span(),
		local_fast, far_fast, bvh_bounds, hot_fast, vox_ext, in_fast, out_view.all_nonstatic};
	return true;
}

} // namespace boil::world

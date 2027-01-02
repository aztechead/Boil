// Boil Physics Engine — Layer 4 Single-Sector High-Velocity Uniform-Grid Broadphase
// SPDX-License-Identifier: MIT

#include "L4_spatial/space_broadphase.hpp"
#include "L4_spatial/space_broadphase_merge.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <new>
#include <utility>

namespace boil::spatial {

namespace {

inline constexpr uint32_t kGridDim = 8u;
inline constexpr uint32_t kGridShift = 3u;
inline constexpr uint32_t kGridMask = kGridDim - 1u;
inline constexpr uint32_t kGridCells = kGridDim * kGridDim * kGridDim; // 512 cells -> 2 KB/chunk hist (fits 64 KB L1D)
inline constexpr uint32_t kMaxStaticFlat = 32u;
inline constexpr uint32_t kMaxCellRefsPerBody = 8u;
inline constexpr uint32_t kGridQueryGrain = 16u;
inline constexpr uint32_t kMaxGridItems = 16384u;
inline constexpr uint32_t kMaxBuildChunks = 64u;

struct alignas(32) GridEntry {
	float min_x, min_y, min_z;
	float max_x, max_y, max_z;
	uint32_t item_idx;
	uint32_t packed_box; // bits [0..3]=x0, [4..7]=y0, [8..11]=z0, [12..15]=x1, [16..19]=y1, [20..23]=z1, [24]=active
};
static_assert(sizeof(GridEntry) == 32u);

struct StaticFlat {
	const bp_detail::ItemEntry *entry;
	geom::LocalBounds local_box;
	bool use_local;
};

[[nodiscard]] BOIL_FORCE_INLINE uint32_t pack_cell_box(
	uint32_t x0, uint32_t y0, uint32_t z0, uint32_t x1, uint32_t y1, uint32_t z1, uint32_t active) noexcept {
	return x0 | (y0 << 4u) | (z0 << 8u) | (x1 << 12u) | (y1 << 16u) | (z1 << 20u) | (active << 24u);
}

[[nodiscard]] BOIL_FORCE_INLINE uint32_t cell_index(uint32_t x, uint32_t y, uint32_t z) noexcept {
	return (z << (kGridShift * 2u)) | (y << kGridShift) | x;
}

[[nodiscard]] BOIL_FORCE_INLINE uint32_t clamp_cell(float v) noexcept {
	const int c = static_cast<int>(v);
	if (c < 0) return 0u;
	if (c >= static_cast<int>(kGridDim)) return kGridDim - 1u;
	return static_cast<uint32_t>(c);
}

[[nodiscard]] BOIL_FORCE_INLINE bool overlaps_f64_fast(const SpaceBounds &a, const SpaceBounds &b) noexcept {
	const bool same_cell = (a.center.cx == b.center.cx) && (a.center.cy == b.center.cy) && (a.center.cz == b.center.cz);
	const double dx = same_cell
		? std::abs(a.center.lx - b.center.lx)
		: std::abs(matter::SpacePos::diff_cells_to_double(a.center.cx, b.center.cx) * matter::kSpaceCellSize + (a.center.lx - b.center.lx));
	if (dx > a.half_extents.x() + b.half_extents.x()) return false;
	const double dy = same_cell
		? std::abs(a.center.ly - b.center.ly)
		: std::abs(matter::SpacePos::diff_cells_to_double(a.center.cy, b.center.cy) * matter::kSpaceCellSize + (a.center.ly - b.center.ly));
	if (dy > a.half_extents.y() + b.half_extents.y()) return false;
	const double dz = same_cell
		? std::abs(a.center.lz - b.center.lz)
		: std::abs(matter::SpacePos::diff_cells_to_double(a.center.cz, b.center.cz) * matter::kSpaceCellSize + (a.center.lz - b.center.lz));
	return dz <= a.half_extents.z() + b.half_extents.z();
}

[[nodiscard]] BOIL_FORCE_INLINE bool box_overlaps_local(const GridEntry &a, const GridEntry &b) noexcept {
	return a.min_x <= b.max_x && a.max_x >= b.min_x &&
	       a.min_y <= b.max_y && a.max_y >= b.min_y &&
	       a.min_z <= b.max_z && a.max_z >= b.min_z;
}

[[nodiscard]] BOIL_FORCE_INLINE bool box_overlaps_static(const GridEntry &a, const geom::LocalBounds &s) noexcept {
	return a.min_x <= s.max.x() && a.max_x >= s.min.x() &&
	       a.min_y <= s.max.y() && a.max_y >= s.min.y() &&
	       a.min_z <= s.max.z() && a.max_z >= s.min.z();
}

[[nodiscard]] BOIL_FORCE_INLINE bool can_collide_entries(
	const bp_detail::ItemMeta &ma, const bp_detail::ItemEntry &ea,
	const bp_detail::ItemMeta &mb, const bp_detail::ItemEntry &eb,
	const matter::CollisionGroupFilter *gf,
	std::span<const uint32_t> subgroups) noexcept {
	if ((ma.mask & bp_detail::layer_bit(mb.layer)) == 0ull || (mb.mask & bp_detail::layer_bit(ma.layer)) == 0ull) {
		return false;
	}
	if (ea.collision_group != 0u && ea.collision_group == eb.collision_group) {
		return gf != nullptr && !gf->empty() &&
		       ea.slot < subgroups.size() && eb.slot < subgroups.size() &&
		       gf->can_collide_same_group(ea.collision_group, subgroups[ea.slot], subgroups[eb.slot]);
	}
	return true;
}

[[nodiscard]] BOIL_FORCE_INLINE bool can_collide_dyn_static(
	const bp_detail::ItemMeta &md, const bp_detail::ItemEntry &ed,
	const bp_detail::ItemEntry &es,
	const matter::CollisionGroupFilter *gf,
	std::span<const uint32_t> subgroups) noexcept {
	if ((md.mask & bp_detail::layer_bit(es.layer)) == 0ull || (es.mask & bp_detail::layer_bit(md.layer)) == 0ull) {
		return false;
	}
	if (ed.collision_group != 0u && ed.collision_group == es.collision_group) {
		return gf != nullptr && !gf->empty() &&
		       ed.slot < subgroups.size() && es.slot < subgroups.size() &&
		       gf->can_collide_same_group(ed.collision_group, subgroups[ed.slot], subgroups[es.slot]);
	}
	return true;
}

} // namespace

struct SpaceBroadphase::GridScratch {
	core::AlignedBuffer<uint32_t, BOIL_CACHE_LINE_SIZE> chunk_hist;
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> cell_offsets;
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> packed_boxes;
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> oversize;
	core::AlignedBuffer<GridEntry, BOIL_CACHE_LINE_SIZE> grid_entries;
};

void SpaceBroadphase::delete_grid_scratch(GridScratch *ptr) noexcept {
	delete ptr;
}

bool SpaceBroadphase::find_pairs_single_sector_grid(
	const matter::BodyStore &bodies,
	core::AlignedBuffer<BroadPhasePair> &out_pairs,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier) noexcept {
	if (m_dynamic == nullptr || m_static == nullptr) return false;
	if (m_dynamic->sectors.size() != 1u || !m_dynamic->overflow.empty() || !m_dynamic->last_high_breakout) return false;
	if (!m_static->overflow.empty()) return false;

	const bp_detail::Sector &sec = m_dynamic->sectors[0u];
	const uint32_t dyn_n = static_cast<uint32_t>(sec.entries.size());
	if (dyn_n < 512u || dyn_n > kMaxGridItems || sec.bvh.empty() || !sec.bvh.root_bounds().is_valid()) {
		return false;
	}

	uint32_t static_count = 0u;
	StaticFlat static_items[kMaxStaticFlat];
	for (const bp_detail::Sector &ssec : m_static->sectors) {
		static_count += static_cast<uint32_t>(ssec.entries.size());
		if (static_count > kMaxStaticFlat) return false;
	}
	{
		uint32_t w = 0u;
		for (const bp_detail::Sector &ssec : m_static->sectors) {
			for (uint32_t i = 0u; i < static_cast<uint32_t>(ssec.entries.size()); ++i) {
				const bp_detail::ItemEntry &se = ssec.entries[i];
				const math::SimdDVec3 rel = se.bounds.center - sec.origin;
				const bool use_local = (se.is_unbounded == 0u) &&
					bp_detail::max_abs3(rel) <= bp_detail::kMaxLocalQueryRange &&
					bp_detail::max_abs3(se.bounds.half_extents) <= bp_detail::kMaxLocalQueryRange;
				const geom::LocalBounds lb = use_local
					? bp_detail::pad_local_box((rel - se.bounds.half_extents).to_vec3f(), (rel + se.bounds.half_extents).to_vec3f())
					: geom::LocalBounds::empty();
				static_items[w++] = StaticFlat{&se, lb, use_local};
			}
		}
	}

	if (m_grid_scratch == nullptr) {
		m_grid_scratch = new (std::nothrow) GridScratch();
		if (m_grid_scratch == nullptr) return false;
	}
	GridScratch &gs = *m_grid_scratch;

	const uint32_t workers = (scheduler != nullptr) ? (1u + scheduler->active_worker_count(tier)) : 1u;
	const uint32_t build_chunks = std::clamp(
		std::min(workers, std::max(1u, dyn_n / 256u)), 1u, kMaxBuildChunks);
	const uint32_t build_grain = (dyn_n + build_chunks - 1u) / build_chunks;
	const uint32_t actual_chunks = (dyn_n + build_grain - 1u) / build_grain;

	if (gs.chunk_hist.try_resize(static_cast<std::size_t>(actual_chunks) * kGridCells) != ErrorCode::Ok ||
	    gs.cell_offsets.try_resize(kGridCells + 1u) != ErrorCode::Ok ||
	    gs.packed_boxes.try_resize(dyn_n) != ErrorCode::Ok) {
		return false;
	}
	gs.oversize.clear();

	const geom::LocalBounds rb = sec.bvh.root_bounds();
	const math::SimdVec3 gmin = rb.min - math::SimdVec3::splat(1.0e-3f);
	const math::SimdVec3 ext = (rb.max + math::SimdVec3::splat(1.0e-3f)) - gmin;
	const float inv_x = (ext.x() > 1.0e-5f) ? (static_cast<float>(kGridDim) / ext.x()) : 0.0f;
	const float inv_y = (ext.y() > 1.0e-5f) ? (static_cast<float>(kGridDim) / ext.y()) : 0.0f;
	const float inv_z = (ext.z() > 1.0e-5f) ? (static_cast<float>(kGridDim) / ext.z()) : 0.0f;

	const auto active_flags = bodies.active_flags();
	const uint32_t active_flag_n = static_cast<uint32_t>(active_flags.size());
	const uint8_t *active_ptr = active_flags.data();
	const matter::CollisionGroupFilter *gf = m_group_filter;
	const std::span<const uint32_t> subgroups = bodies.collision_subgroups();
	const geom::LocalBounds *lbounds = sec.local_bounds.data();
	const bp_detail::ItemMeta *metas = sec.metas.data();
	const bp_detail::ItemEntry *entries = sec.entries.data();

	uint32_t *chunk_hist = gs.chunk_hist.data();
	uint32_t *pboxes = gs.packed_boxes.data();
	std::atomic<bool> any_oversize{false};

	auto count_chunk_range = [&](uint32_t cb, uint32_t ce) noexcept {
		for (uint32_t c = cb; c < ce; ++c) {
			uint32_t *h = chunk_hist + static_cast<std::size_t>(c) * kGridCells;
			std::fill_n(h, kGridCells, 0u);
			const uint32_t lo = c * build_grain;
			const uint32_t hi = std::min(lo + build_grain, dyn_n);
			bool local_ovf = false;
			for (uint32_t i = lo; i < hi; ++i) {
				const geom::LocalBounds &b = lbounds[i];
				const uint32_t slot = metas[i].slot;
				const uint32_t act = (slot < active_flag_n && active_ptr[slot] != 0u) ? 1u : 0u;
				if (!b.is_valid()) {
					pboxes[i] = 0x8000'0000u | (act << 24u);
					continue;
				}
				const uint32_t x0 = clamp_cell((b.min.x() - gmin.x()) * inv_x);
				const uint32_t y0 = clamp_cell((b.min.y() - gmin.y()) * inv_y);
				const uint32_t z0 = clamp_cell((b.min.z() - gmin.z()) * inv_z);
				const uint32_t x1 = clamp_cell((b.max.x() - gmin.x()) * inv_x);
				const uint32_t y1 = clamp_cell((b.max.y() - gmin.y()) * inv_y);
				const uint32_t z1 = clamp_cell((b.max.z() - gmin.z()) * inv_z);
				const uint32_t span = (x1 - x0 + 1u) * (y1 - y0 + 1u) * (z1 - z0 + 1u);
				if (span > kMaxCellRefsPerBody) {
					pboxes[i] = 0xC000'0000u | (act << 24u);
					local_ovf = true;
					continue;
				}
				pboxes[i] = pack_cell_box(x0, y0, z0, x1, y1, z1, act);
				for (uint32_t z = z0; z <= z1; ++z) {
					for (uint32_t y = y0; y <= y1; ++y) {
						for (uint32_t x = x0; x <= x1; ++x) {
							++h[cell_index(x, y, z)];
						}
					}
				}
			}
			if (local_ovf) any_oversize.store(true, std::memory_order_relaxed);
		}
	};

	if (scheduler != nullptr && actual_chunks > 1u) {
		scheduler->parallel_for(actual_chunks, 1u, count_chunk_range, tier);
	} else {
		count_chunk_range(0u, actual_chunks);
	}

	uint32_t *offsets = gs.cell_offsets.data();
	uint32_t total_refs = 0u;
	uint32_t max_cell_len = 0u;
	for (uint32_t cell = 0u; cell < kGridCells; ++cell) {
		offsets[cell] = total_refs;
		uint32_t cell_sum = 0u;
		for (uint32_t c = 0u; c < actual_chunks; ++c) {
			uint32_t &entry = chunk_hist[static_cast<std::size_t>(c) * kGridCells + cell];
			const uint32_t cnt = entry;
			entry = total_refs + cell_sum;
			cell_sum += cnt;
		}
		if (cell_sum > max_cell_len) max_cell_len = cell_sum;
		total_refs += cell_sum;
	}
	offsets[kGridCells] = total_refs;

	// Abort to BVH4 if a skewed distribution packs too many bodies into one cell.
	if (max_cell_len > 256u) return false;
	if (gs.grid_entries.try_resize(total_refs) != ErrorCode::Ok) return false;
	GridEntry *gents = gs.grid_entries.data();

	auto scatter_chunk_range = [&](uint32_t cb, uint32_t ce) noexcept {
		for (uint32_t c = cb; c < ce; ++c) {
			uint32_t *h = chunk_hist + static_cast<std::size_t>(c) * kGridCells;
			const uint32_t lo = c * build_grain;
			const uint32_t hi = std::min(lo + build_grain, dyn_n);
			for (uint32_t i = lo; i < hi; ++i) {
				const uint32_t pb = pboxes[i];
				if ((pb & 0x8000'0000u) != 0u) continue;
				const geom::LocalBounds &b = lbounds[i];
				const GridEntry ge{b.min.x(), b.min.y(), b.min.z(), b.max.x(), b.max.y(), b.max.z(), i, pb};
				const uint32_t x0 = pb & 0xFu, y0 = (pb >> 4u) & 0xFu, z0 = (pb >> 8u) & 0xFu;
				const uint32_t x1 = (pb >> 12u) & 0xFu, y1 = (pb >> 16u) & 0xFu, z1 = (pb >> 20u) & 0xFu;
				for (uint32_t z = z0; z <= z1; ++z) {
					for (uint32_t y = y0; y <= y1; ++y) {
						for (uint32_t x = x0; x <= x1; ++x) {
							gents[h[cell_index(x, y, z)]++] = ge;
						}
					}
				}
			}
		}
	};

	if (scheduler != nullptr && actual_chunks > 1u) {
		scheduler->parallel_for(actual_chunks, 1u, scatter_chunk_range, tier);
	} else {
		scatter_chunk_range(0u, actual_chunks);
	}

	const uint32_t q_chunks = (kGridCells + kGridQueryGrain - 1u) / kGridQueryGrain;
	if (m_pair_chunks.size() < q_chunks && m_pair_chunks.try_resize(q_chunks) != ErrorCode::Ok) return false;
	for (uint32_t c = 0u; c < q_chunks; ++c) m_pair_chunks[c].clear();

	std::atomic<bool> oom{false};
	auto process_cell_range = [&](uint32_t ch_b, uint32_t ch_e) noexcept {
		for (uint32_t ch = ch_b; ch < ch_e; ++ch) {
			if (oom.load(std::memory_order_relaxed)) return;
			auto &out = m_pair_chunks[ch];
			const uint32_t c_lo = ch * kGridQueryGrain;
			const uint32_t c_hi = std::min(c_lo + kGridQueryGrain, kGridCells);
			for (uint32_t c = c_lo; c < c_hi; ++c) {
				const uint32_t begin = offsets[c];
				const uint32_t end = offsets[c + 1u];
				if (begin == end) continue;
				const uint32_t cx = c & kGridMask;
				const uint32_t cy = (c >> kGridShift) & kGridMask;
				const uint32_t cz = c >> (kGridShift * 2u);
				for (uint32_t i = begin; i < end; ++i) {
					const GridEntry &a = gents[i];
					const uint32_t pba = a.packed_box;
					const uint32_t ax0 = pba & 0xFu, ay0 = (pba >> 4u) & 0xFu, az0 = (pba >> 8u) & 0xFu;
					const bool a_act = (pba & (1u << 24u)) != 0u;
					if (a_act && ax0 == cx && ay0 == cy && az0 == cz) {
						const bp_detail::ItemMeta &ma = metas[a.item_idx];
						const bp_detail::ItemEntry &ea = entries[a.item_idx];
						for (uint32_t s = 0u; s < static_count; ++s) {
							const StaticFlat &sf = static_items[s];
							if (sf.use_local && !box_overlaps_static(a, sf.local_box)) continue;
							if (!can_collide_dyn_static(ma, ea, *sf.entry, gf, subgroups)) continue;
							if (sf.entry->is_unbounded != 0u || overlaps_f64_fast(ea.bounds, sf.entry->bounds)) {
								if (out.try_push_back(BroadPhasePair{
									std::min(ma.slot, sf.entry->slot), std::max(ma.slot, sf.entry->slot)}) != ErrorCode::Ok) {
									oom.store(true, std::memory_order_relaxed);
									return;
								}
							}
						}
					}
					for (uint32_t j = i + 1u; j < end; ++j) {
						const GridEntry &b = gents[j];
						const uint32_t pbb = b.packed_box;
						if (!a_act && (pbb & (1u << 24u)) == 0u) continue;
						if (std::max(ax0, pbb & 0xFu) != cx ||
						    std::max(ay0, (pbb >> 4u) & 0xFu) != cy ||
						    std::max(az0, (pbb >> 8u) & 0xFu) != cz) {
							continue;
						}
						if (!box_overlaps_local(a, b)) continue;
						const bp_detail::ItemMeta &ma = metas[a.item_idx];
						const bp_detail::ItemMeta &mb = metas[b.item_idx];
						const bp_detail::ItemEntry &ea = entries[a.item_idx];
						const bp_detail::ItemEntry &eb = entries[b.item_idx];
						if (!can_collide_entries(ma, ea, mb, eb, gf, subgroups)) continue;
						if (overlaps_f64_fast(ea.bounds, eb.bounds)) {
							if (out.try_push_back(BroadPhasePair{std::min(ma.slot, mb.slot), std::max(ma.slot, mb.slot)}) != ErrorCode::Ok) {
								oom.store(true, std::memory_order_relaxed);
								return;
							}
						}
					}
				}
			}
		}
	};

	if (scheduler != nullptr) {
		scheduler->parallel_for(q_chunks, 1u, process_cell_range, tier);
	} else {
		process_cell_range(0u, q_chunks);
	}
	if (oom.load(std::memory_order_relaxed)) return false;

	if (any_oversize.load(std::memory_order_relaxed)) {
		auto &out0 = m_pair_chunks[0u];
		for (uint32_t oi = 0u; oi < dyn_n; ++oi) {
			const uint32_t pba = pboxes[oi];
			if ((pba & 0xC000'0000u) != 0xC000'0000u) continue;
			const bool a_act = (pba & (1u << 24u)) != 0u;
			const bp_detail::ItemMeta &ma = metas[oi];
			const bp_detail::ItemEntry &ea = entries[oi];
			if (a_act) {
				for (uint32_t s = 0u; s < static_count; ++s) {
					const StaticFlat &sf = static_items[s];
					if (!can_collide_dyn_static(ma, ea, *sf.entry, gf, subgroups)) continue;
					if (sf.entry->is_unbounded != 0u || overlaps_f64_fast(ea.bounds, sf.entry->bounds)) {
						if (out0.try_push_back(BroadPhasePair{
							std::min(ma.slot, sf.entry->slot), std::max(ma.slot, sf.entry->slot)}) != ErrorCode::Ok) {
							return false;
						}
					}
				}
			}
			for (uint32_t j = 0u; j < dyn_n; ++j) {
				if (j == oi) continue;
				const uint32_t pbb = pboxes[j];
				if ((pbb & 0xC000'0000u) == 0xC000'0000u && j < oi) continue;
				if (!a_act && (pbb & (1u << 24u)) == 0u) continue;
				const bp_detail::ItemMeta &mb = metas[j];
				const bp_detail::ItemEntry &eb = entries[j];
				if (!can_collide_entries(ma, ea, mb, eb, gf, subgroups)) continue;
				if (overlaps_f64_fast(ea.bounds, eb.bounds)) {
					if (out0.try_push_back(BroadPhasePair{std::min(ma.slot, mb.slot), std::max(ma.slot, mb.slot)}) != ErrorCode::Ok) {
						return false;
					}
				}
			}
		}
	}

	std::size_t total = 0u;
	for (uint32_t c = 0u; c < q_chunks; ++c) total += m_pair_chunks[c].size();
	if (total == 0u) return true;
	if (out_pairs.try_resize(total) != ErrorCode::Ok) return false;
	BroadPhasePair *dst = out_pairs.data();
	const uint32_t max_slot = bodies.empty() ? 0u : static_cast<uint32_t>(bodies.size() - 1u);
	if (total > 512u &&
	    bp_detail::radix_sort_pairs_from_chunks(
	        m_pair_chunks.span().subspan(0u, q_chunks), total, max_slot,
	        m_radix_scratch_a, m_radix_scratch_b, dst)) {
		return true;
	}
	std::size_t off = 0u;
	for (uint32_t c = 0u; c < q_chunks; ++c) {
		const auto &ch = m_pair_chunks[c];
		if (!ch.empty()) {
			std::copy_n(ch.data(), ch.size(), dst + off);
			off += ch.size();
		}
	}
	if (total > 1u) {
		std::sort(dst, dst + total, [](const BroadPhasePair &a, const BroadPhasePair &b) noexcept {
			return ((static_cast<uint64_t>(a.slot_a) << 32u) | a.slot_b) <
			       ((static_cast<uint64_t>(b.slot_a) << 32u) | b.slot_b);
		});
	}
	return true;
}

// Single-sector parallel dynamic bounds sync (feeds breakout_count for S2 bloat-skip & high-vel grid).
void SpaceBroadphase::update_active_bounds_batch(
	const matter::BodyStore &bodies,
	std::span<const uint32_t> slots,
	std::span<const SpaceBounds> bounds,
	std::span<const uint8_t> unbounded,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier,
	bool slots_guaranteed_unique) noexcept {
	const std::size_t n = bodies.size(), count = std::min(slots.size(), bounds.size());
	const bool have_unb = (unbounded.size() >= count);
	const auto mts = bodies.motion_types();
	const auto layers = bodies.layers();
	const auto masks = bodies.masks();
	const auto groups = bodies.collision_groups();
	const auto lin_vels = bodies.linear_velocities();
	const std::size_t grp_n = groups.size();
	const std::size_t vel_n = lin_vels.size();
	const float dt_s = m_step_dt_s;
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static);
	const uint8_t kKin = static_cast<uint8_t>(matter::MotionType::Kinematic);
	if (slots_guaranteed_unique && scheduler != nullptr && count >= 512u &&
	    m_dynamic != nullptr && m_dynamic->sectors.size() == 1u && m_dynamic->overflow.empty() &&
	    m_slow_flags_scratch.try_resize(count) == ErrorCode::Ok) {
		bp_detail::Sector &sec = m_dynamic->sectors[0u];
		const SectorKey sk{sec.sx, sec.sy, sec.sz};
		const std::size_t rec_n = m_records.size();
		uint8_t *slow_flags = m_slow_flags_scratch.data();
		std::atomic<bool> any_slow{false};
		std::atomic<bool> any_changed{false};
		std::atomic<uint32_t> breakout_sum{0u};
		scheduler->parallel_for(static_cast<uint32_t>(count), 128u, [&](uint32_t b, uint32_t e) noexcept {
			bool local_slow = false, local_changed = false;
			uint32_t local_breakouts = 0u;
			for (uint32_t i = b; i < e; ++i) {
				slow_flags[i] = 0u;
				const uint32_t s = slots[i];
				if (s >= n) continue;
				const bool unb = have_unb && unbounded[i] != 0u;
				SpaceBounds cb = bounds[i];
				if (s >= rec_n || mts[s] == kStatic || unb || !bp_detail::is_valid_finite_bounds(cb) ||
				    bp_detail::is_overflow_bounds(cb, kOverflowHalfExtent)) {
					slow_flags[i] = 1u;
					local_slow = true;
					continue;
				}
				if (std::abs(cb.center.lx) >= matter::kSpaceHalfCell ||
				    std::abs(cb.center.ly) >= matter::kSpaceHalfCell ||
				    std::abs(cb.center.lz) >= matter::kSpaceHalfCell) {
					cb.center.canonicalize();
				}
				const BodyRecord &rec = m_records[s];
				const uint8_t kin = static_cast<uint8_t>(mts[s] == kKin);
				const BodyHandle h = bodies.handle_at_slot(s);
				const uint32_t grp = (s < grp_n) ? groups[s] : 0u;
				if (rec.in_use == 0u || rec.is_static != 0u || rec.in_overflow != 0u || rec.is_unbounded != 0u ||
				    rec.is_kinematic != kin || rec.layer != layers[s] || rec.mask != masks[s] ||
				    rec.sector_key != sk || cb.center.cx != sk.sx || cb.center.cy != sk.sy || cb.center.cz != sk.sz) {
					slow_flags[i] = 1u;
					local_slow = true;
					continue;
				}
				if (bp_detail::same_bounds(rec.bounds, cb) && rec.handle_index == h.index &&
				    rec.handle_generation == h.generation && rec.collision_group == grp) {
					continue;
				}
				const uint32_t li = rec.local_index;
				bp_detail::ItemEntry &en = sec.entries[li];
				en.bounds = cb;
				en.handle_index = h.index;
				en.handle_generation = h.generation;
				en.collision_group = grp;
				const math::SimdDVec3 rel(cb.center.lx, cb.center.ly, cb.center.lz);
				const math::SimdVec3 raw_lo = (rel - cb.half_extents).to_vec3f();
				const math::SimdVec3 raw_hi = (rel + cb.half_extents).to_vec3f();
				if (bp_detail::local_box_broke_out(sec.local_bounds[li], raw_lo, raw_hi)) {
					++local_breakouts;
					const float spd = (s < vel_n) ? lin_vels[s].to_vec3f().length() : 0.0f;
					sec.local_bounds[li] = bp_detail::pad_local_box_adaptive(raw_lo, raw_hi, spd, dt_s);
					local_changed = true;
				}
				BodyRecord &rw = m_records[s];
				rw.bounds = cb;
				rw.handle_index = h.index;
				rw.handle_generation = h.generation;
				rw.collision_group = grp;
			}
			if (local_slow) any_slow.store(true, std::memory_order_relaxed);
			if (local_changed) any_changed.store(true, std::memory_order_relaxed);
			if (local_breakouts > 0u) breakout_sum.fetch_add(local_breakouts, std::memory_order_relaxed);
		}, tier);
		if (any_changed.load(std::memory_order_relaxed)) {
			sec.bounds_dirty = true;
			sec.breakout_count += breakout_sum.load(std::memory_order_relaxed);
			if (!sec.needs_rebuild) sec.needs_refit = true;
			if (!m_dynamic->tlas_needs_rebuild) m_dynamic->tlas_needs_refit = true;
		}
		if (any_slow.load(std::memory_order_relaxed)) {
			for (std::size_t i = 0u; i < count; ++i) {
				if (slow_flags[i] == 0u) continue;
				const uint32_t s = slots[i];
				if (s >= n) continue;
				const uint8_t mt = mts[s];
				const BodyHandle h = bodies.handle_at_slot(s);
				const float spd = (s < vel_n) ? lin_vels[s].to_vec3f().length() : 0.0f;
				update_body_impl(s, bounds[i], mt == kStatic, layers[s], masks[s], mt == kKin,
					h.index, h.generation, (s < grp_n) ? groups[s] : 0u, have_unb && unbounded[i] != 0u, spd);
			}
		}
		return;
	}
	for (std::size_t i = 0u; i < count; ++i) {
		const uint32_t s = slots[i];
		if (s >= n) continue;
		const uint8_t mt = mts[s];
		const BodyHandle h = bodies.handle_at_slot(s);
		const float spd = (s < vel_n) ? lin_vels[s].to_vec3f().length() : 0.0f;
		update_body_impl(s, bounds[i], mt == kStatic, layers[s], masks[s], mt == kKin,
			h.index, h.generation, (s < grp_n) ? groups[s] : 0u, have_unb && unbounded[i] != 0u, spd);
	}
}

void SpaceBroadphase::sync_active_bounds_fused(
	const matter::BodyStore &bodies,
	std::span<const uint32_t> unique_slots,
	ComputeBoundsFn compute_fn,
	void *ctx,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier) noexcept {
	if (compute_fn == nullptr || unique_slots.empty()) return;
	const std::size_t n = bodies.size(), count = unique_slots.size();
	const auto mts = bodies.motion_types();
	const auto layers = bodies.layers();
	const auto masks = bodies.masks();
	const auto groups = bodies.collision_groups();
	const auto lin_vels = bodies.linear_velocities();
	const std::size_t grp_n = groups.size();
	const std::size_t vel_n = lin_vels.size();
	const float dt_s = m_step_dt_s;
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static);
	const uint8_t kKin = static_cast<uint8_t>(matter::MotionType::Kinematic);
	if (scheduler != nullptr && count >= 512u &&
	    m_dynamic != nullptr && m_dynamic->sectors.size() == 1u && m_dynamic->overflow.empty() &&
	    m_slow_flags_scratch.try_resize(count) == ErrorCode::Ok) {
		bp_detail::Sector &sec = m_dynamic->sectors[0u];
		const SectorKey sk{sec.sx, sec.sy, sec.sz};
		const std::size_t rec_n = m_records.size();
		uint8_t *slow_flags = m_slow_flags_scratch.data();
		std::atomic<bool> any_slow{false};
		std::atomic<bool> any_changed{false};
		std::atomic<uint32_t> breakout_sum{0u};
		scheduler->parallel_for(static_cast<uint32_t>(count), 128u, [&](uint32_t b, uint32_t e) noexcept {
			bool local_slow = false, local_changed = false;
			uint32_t local_breakouts = 0u;
			for (uint32_t i = b; i < e; ++i) {
				slow_flags[i] = 0u;
				const uint32_t s = unique_slots[i];
				if (s >= n) continue;
				uint8_t unb = 0u;
				SpaceBounds cb = compute_fn(ctx, s, unb);
				if (s >= rec_n || mts[s] == kStatic || unb != 0u || !bp_detail::is_valid_finite_bounds(cb) ||
				    bp_detail::is_overflow_bounds(cb, kOverflowHalfExtent)) {
					slow_flags[i] = 1u;
					local_slow = true;
					continue;
				}
				if (std::abs(cb.center.lx) >= matter::kSpaceHalfCell ||
				    std::abs(cb.center.ly) >= matter::kSpaceHalfCell ||
				    std::abs(cb.center.lz) >= matter::kSpaceHalfCell) {
					cb.center.canonicalize();
				}
				const BodyRecord &rec = m_records[s];
				const uint8_t kin = static_cast<uint8_t>(mts[s] == kKin);
				const BodyHandle h = bodies.handle_at_slot(s);
				const uint32_t grp = (s < grp_n) ? groups[s] : 0u;
				if (rec.in_use == 0u || rec.is_static != 0u || rec.in_overflow != 0u || rec.is_unbounded != 0u ||
				    rec.is_kinematic != kin || rec.layer != layers[s] || rec.mask != masks[s] ||
				    rec.sector_key != sk || cb.center.cx != sk.sx || cb.center.cy != sk.sy || cb.center.cz != sk.sz) {
					slow_flags[i] = 1u;
					local_slow = true;
					continue;
				}
				if (bp_detail::same_bounds(rec.bounds, cb) && rec.handle_index == h.index &&
				    rec.handle_generation == h.generation && rec.collision_group == grp) {
					continue;
				}
				const uint32_t li = rec.local_index;
				bp_detail::ItemEntry &en = sec.entries[li];
				en.bounds = cb;
				en.handle_index = h.index;
				en.handle_generation = h.generation;
				en.collision_group = grp;
				const math::SimdDVec3 rel(cb.center.lx, cb.center.ly, cb.center.lz);
				const math::SimdVec3 raw_lo = (rel - cb.half_extents).to_vec3f();
				const math::SimdVec3 raw_hi = (rel + cb.half_extents).to_vec3f();
				if (bp_detail::local_box_broke_out(sec.local_bounds[li], raw_lo, raw_hi)) {
					++local_breakouts;
					const float spd = (s < vel_n) ? lin_vels[s].to_vec3f().length() : 0.0f;
					sec.local_bounds[li] = bp_detail::pad_local_box_adaptive(raw_lo, raw_hi, spd, dt_s);
					local_changed = true;
				}
				BodyRecord &rw = m_records[s];
				rw.bounds = cb;
				rw.handle_index = h.index;
				rw.handle_generation = h.generation;
				rw.collision_group = grp;
			}
			if (local_slow) any_slow.store(true, std::memory_order_relaxed);
			if (local_changed) any_changed.store(true, std::memory_order_relaxed);
			if (local_breakouts > 0u) breakout_sum.fetch_add(local_breakouts, std::memory_order_relaxed);
		}, tier);
		if (any_changed.load(std::memory_order_relaxed)) {
			sec.bounds_dirty = true;
			sec.breakout_count += breakout_sum.load(std::memory_order_relaxed);
			if (!sec.needs_rebuild) sec.needs_refit = true;
			if (!m_dynamic->tlas_needs_rebuild) m_dynamic->tlas_needs_refit = true;
		}
		if (any_slow.load(std::memory_order_relaxed)) {
			for (std::size_t i = 0u; i < count; ++i) {
				if (slow_flags[i] == 0u) continue;
				const uint32_t s = unique_slots[i];
				if (s >= n) continue;
				uint8_t unb = 0u;
				const SpaceBounds cb = compute_fn(ctx, s, unb);
				const uint8_t mt = mts[s];
				const BodyHandle h = bodies.handle_at_slot(s);
				const float spd = (s < vel_n) ? lin_vels[s].to_vec3f().length() : 0.0f;
				update_body_impl(s, cb, mt == kStatic, layers[s], masks[s], mt == kKin,
					h.index, h.generation, (s < grp_n) ? groups[s] : 0u, unb != 0u, spd);
			}
		}
		return;
	}
	for (const uint32_t s : unique_slots) {
		if (s >= n) continue;
		uint8_t unb = 0u;
		const SpaceBounds cb = compute_fn(ctx, s, unb);
		const uint8_t mt = mts[s];
		const BodyHandle h = bodies.handle_at_slot(s);
		const float spd = (s < vel_n) ? lin_vels[s].to_vec3f().length() : 0.0f;
		update_body_impl(s, cb, mt == kStatic, layers[s], masks[s], mt == kKin,
			h.index, h.generation, (s < grp_n) ? groups[s] : 0u, unb != 0u, spd);
	}
}

} // namespace boil::spatial

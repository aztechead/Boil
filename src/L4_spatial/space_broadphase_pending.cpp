// Boil Physics Engine — Layer 4 Broadphase Secondary Dynamic Insertion Buffer
// SPDX-License-Identifier: MIT

#include "L4_spatial/space_broadphase.hpp"

namespace boil::spatial {

using bp_detail::ItemEntry;
using bp_detail::ItemMeta;
using bp_detail::Sector;
using bp_detail::kPendingDynamicDrainThreshold;
using bp_detail::kPendingDynamicMaxCapacity;
using bp_detail::layer_bit;
using bp_detail::to_padded_local_bounds_same_cell;

bool SpaceBroadphase::TreeLayer::try_buffer_pending_dynamic(
	const ItemEntry &entry,
	const SectorKey &key,
	uint32_t &out_local_index) noexcept {
	if (is_static || pending_count >= kPendingDynamicMaxCapacity) {
		return false;
	}
	const uint32_t si = sector_map.find(key.sx, key.sy, key.sz);
	if (si == kInvalidIndex || sectors[si].bvh.empty()) {
		return false;
	}
	ItemEntry buffered = entry;
	buffered.is_pending = 1u;
	const uint32_t li = static_cast<uint32_t>(overflow.size());
	if (overflow.try_push_back(buffered) != ErrorCode::Ok) {
		return false;
	}
	out_local_index = li;
	++pending_count;
	overflow_dirty = true;
	pending_added_this_flush = true;
	return true;
}

void SpaceBroadphase::TreeLayer::update_pending_dynamic(
	uint32_t local_index,
	const ItemEntry &entry) noexcept {
	if (local_index >= overflow.size()) {
		return;
	}
	ItemEntry updated = entry;
	updated.is_pending = 1u;
	overflow[local_index] = updated;
	overflow_dirty = true;
}

void SpaceBroadphase::TreeLayer::remove_pending_dynamic(
	uint32_t local_index,
	std::span<BodyRecord> records) noexcept {
	if (local_index >= overflow.size()) {
		return;
	}
	const uint32_t last = static_cast<uint32_t>(overflow.size() - 1u);
	if (local_index != last) {
		overflow[local_index] = overflow[last];
		const uint32_t swapped_slot = overflow[local_index].slot;
		if (swapped_slot < records.size()) {
			records[swapped_slot].local_index = local_index;
		}
	}
	overflow.pop_back();
	if (pending_count > 0u) {
		--pending_count;
	}
	overflow_dirty = true;
}

void SpaceBroadphase::TreeLayer::drain_pending_dynamic(
	std::span<BodyRecord> records,
	bool force_all,
	bool high_breakout) noexcept {
	if (is_static || pending_count == 0u || overflow.empty()) {
		return;
	}
	const bool drain_all =
		force_all || (!pending_added_this_flush && !high_breakout && pending_count >= kPendingDynamicDrainThreshold);

	for (std::size_t i = overflow.size(); i > 0u; ) {
		--i;
		const ItemEntry &cand = overflow[i];
		if (cand.is_pending == 0u) {
			continue;
		}
		const SectorKey key{cand.bounds.center.cx, cand.bounds.center.cy, cand.bounds.center.cz};
		const uint32_t existing_si = sector_map.find(key.sx, key.sy, key.sz);
		const bool piggyback = (existing_si != kInvalidIndex && sectors[existing_si].needs_rebuild);
		if (!drain_all && !piggyback) {
			continue;
		}
		const uint32_t si = (existing_si != kInvalidIndex) ? existing_si : get_or_create_sector(key.sx, key.sy, key.sz);
		if (si == kInvalidIndex) {
			continue;
		}
		Sector &sec = sectors[si];
		ItemEntry moved = cand;
		moved.is_pending = 0u;
		const uint32_t new_li = static_cast<uint32_t>(sec.entries.size());
		const ItemMeta meta{moved.mask, moved.slot, moved.layer, moved.is_kinematic, 0u};
		const geom::LocalBounds lb = to_padded_local_bounds_same_cell(moved.bounds);
		if (sec.entries.try_push_back(moved) != ErrorCode::Ok) {
			continue;
		}
		if (sec.metas.try_push_back(meta) != ErrorCode::Ok) {
			sec.entries.pop_back();
			continue;
		}
		if (sec.local_bounds.try_push_back(lb) != ErrorCode::Ok) {
			sec.entries.pop_back();
			sec.metas.pop_back();
			continue;
		}
		sec.bounds.expand_to_include(moved.bounds);
		sec.layer_bits_or |= layer_bit(moved.layer);
		sec.needs_rebuild = sec.bounds_dirty = sec.layer_dirty = true;
		if (!tlas_needs_rebuild) {
			tlas_needs_refit = true;
		}
		if (moved.slot < records.size()) {
			BodyRecord &rec = records[moved.slot];
			rec.sector_key = key;
			rec.local_index = new_li;
			rec.in_overflow = 0u;
			rec.is_pending = 0u;
		}
		remove_pending_dynamic(static_cast<uint32_t>(i), records);
	}
}

} // namespace boil::spatial

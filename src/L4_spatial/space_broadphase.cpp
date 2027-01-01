// Boil Physics Engine — Layer 4 Two-Level Interstellar Space Broadphase Maintenance
// SPDX-License-Identifier: MIT

#include "L4_spatial/space_broadphase.hpp"

#include <algorithm>
#include <atomic>
#include <new>
#include <utility>

namespace boil::spatial {

namespace {

using bp_detail::ItemEntry;
using bp_detail::ItemMeta;
using bp_detail::MapSlot;
using bp_detail::Sector;
using bp_detail::SectorMap;
using bp_detail::TlasNode;
using bp_detail::is_unbounded_bounds;
using bp_detail::is_valid_finite_bounds;
using bp_detail::kDynamicSahBloatThreshold;
using bp_detail::layer_bit;
using bp_detail::to_padded_local_bounds_same_cell;

[[nodiscard]] inline bool bounds_contains_same_cell(const SpaceBounds &outer, const SpaceBounds &inner) noexcept {
	return outer.is_valid() &&
	       outer.center.cx == inner.center.cx &&
	       outer.center.cy == inner.center.cy &&
	       outer.center.cz == inner.center.cz &&
	       std::abs(inner.center.lx - outer.center.lx) + inner.half_extents.x() <= outer.half_extents.x() &&
	       std::abs(inner.center.ly - outer.center.ly) + inner.half_extents.y() <= outer.half_extents.y() &&
	       std::abs(inner.center.lz - outer.center.lz) + inner.half_extents.z() <= outer.half_extents.z();
}

[[nodiscard]] inline bool is_overflow_bounds(const SpaceBounds &b) noexcept {
	constexpr double kLim = SpaceBroadphase::kOverflowHalfExtent;
	return b.half_extents.x() > kLim || b.half_extents.y() > kLim || b.half_extents.z() > kLim;
}

[[nodiscard]] inline bool same_bounds(const SpaceBounds &a, const SpaceBounds &b) noexcept {
	return a.center == b.center && a.half_extents.x() == b.half_extents.x() &&
	       a.half_extents.y() == b.half_extents.y() && a.half_extents.z() == b.half_extents.z();
}

[[nodiscard]] inline uint64_t splitmix64(uint64_t x) noexcept {
	x += 0x9E3779B97F4A7C15ull;
	x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
	x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
	return x ^ (x >> 31u);
}

[[nodiscard]] inline uint64_t hash_sector_key(int64_t sx, int64_t sy, int64_t sz) noexcept {
	uint64_t h = splitmix64(static_cast<uint64_t>(sx));
	h ^= splitmix64(static_cast<uint64_t>(sy) + 0x517CC1B727220A95ull + (h << 6u) + (h >> 2u));
	return h ^ splitmix64(static_cast<uint64_t>(sz) + 0x9E3779B97F4A7C15ull + (h << 6u) + (h >> 2u));
}

void recompute_summary(
	std::span<const ItemEntry> items, SpaceBounds &out_bounds, CollisionMask &out_mask,
	bool *out_has_unbounded = nullptr) noexcept {
	SpaceBounds exact = SpaceBounds::empty();
	CollisionMask mask_or = 0ull;
	bool has_unb = false;
	for (const ItemEntry &e : items) {
		if (e.is_unbounded != 0u) has_unb = true;
		else exact.expand_to_include(e.bounds);
		mask_or |= layer_bit(e.layer);
	}
	out_bounds = exact;
	out_mask = mask_or;
	if (out_has_unbounded != nullptr) *out_has_unbounded = has_unb;
}

[[nodiscard]] inline int64_t sector_coord(const Sector &s, uint32_t axis) noexcept {
	return (axis == 0u) ? s.sx : ((axis == 1u) ? s.sy : s.sz);
}

} // namespace

namespace bp_detail {

void SectorMap::clear() noexcept {
	slots.clear();
	count = 0u;
	tombstones = 0u;
}

std::size_t SectorMap::probe(int64_t sx, int64_t sy, int64_t sz, bool &out_found) const noexcept {
	out_found = false;
	if (slots.empty()) return 0u;
	const std::size_t mask = slots.size() - 1u;
	std::size_t idx = static_cast<std::size_t>(hash_sector_key(sx, sy, sz)) & mask;
	std::size_t first_tomb = slots.size();
	for (std::size_t step = 0u; step < slots.size(); ++step) {
		const MapSlot &s = slots[idx];
		if (s.state == 0u) return (first_tomb < slots.size()) ? first_tomb : idx;
		if (s.state == 1u && s.sx == sx && s.sy == sy && s.sz == sz) {
			out_found = true;
			return idx;
		}
		if (s.state == 2u && first_tomb == slots.size()) first_tomb = idx;
		idx = (idx + 1u) & mask;
	}
	return first_tomb;
}

uint32_t SectorMap::find(int64_t sx, int64_t sy, int64_t sz) const noexcept {
	bool found = false;
	const std::size_t idx = (count == 0u) ? 0u : probe(sx, sy, sz, found);
	return found ? slots[idx].value : kInvalidIndex;
}

void SectorMap::rehash(std::size_t new_cap) noexcept {
	core::AlignedBuffer<MapSlot, BOIL_SIMD_ALIGN> next;
	if (next.try_resize(new_cap, MapSlot{}) != ErrorCode::Ok) return;
	const std::size_t mask = new_cap - 1u;
	for (const MapSlot &s : slots) {
		if (s.state != 1u) continue;
		std::size_t idx = static_cast<std::size_t>(hash_sector_key(s.sx, s.sy, s.sz)) & mask;
		while (next[idx].state == 1u) idx = (idx + 1u) & mask;
		next[idx] = s;
	}
	slots = std::move(next);
	tombstones = 0u;
}

void SectorMap::set(int64_t sx, int64_t sy, int64_t sz, uint32_t value) noexcept {
	if (slots.empty() || (count + tombstones + 1u) * 10u >= slots.size() * 7u) {
		rehash(slots.empty() ? 32u : ((count * 2u >= slots.size()) ? slots.size() * 2u : slots.size()));
	}
	if (slots.empty()) return;
	bool found = false;
	const std::size_t idx = probe(sx, sy, sz, found);
	if (idx >= slots.size()) return;
	if (!found) {
		if (slots[idx].state == 2u) --tombstones;
		++count;
	}
	slots[idx] = MapSlot{sx, sy, sz, value, 1u};
}

void SectorMap::erase(int64_t sx, int64_t sy, int64_t sz) noexcept {
	bool found = false;
	const std::size_t idx = (count == 0u) ? 0u : probe(sx, sy, sz, found);
	if (!found) return;
	slots[idx].state = 2u;
	slots[idx].value = kInvalidIndex;
	--count;
	++tombstones;
}

} // namespace bp_detail

void SpaceBroadphase::TreeLayer::clear() noexcept {
	sectors.clear();
	sector_map.clear();
	tlas_nodes.clear();
	overflow.clear();
	overflow_bounds = SpaceBounds::empty();
	overflow_layer_bits_or = 0ull;
	overflow_has_unbounded = false;
	tlas_needs_rebuild = tlas_needs_refit = overflow_dirty = false;
}

void SpaceBroadphase::TreeLayer::refit_tlas_nodes() noexcept {
	for (std::size_t n = tlas_nodes.size(); n > 0u; --n) {
		TlasNode &node = tlas_nodes[n - 1u];
		if (node.is_leaf != 0u) {
			node.bounds = sectors[node.left_or_sector].bounds;
			node.layer_bits_or = sectors[node.left_or_sector].layer_bits_or;
		} else {
			const TlasNode &lc = tlas_nodes[node.left_or_sector];
			const TlasNode &rc = tlas_nodes[node.right];
			node.bounds = lc.bounds;
			node.bounds.expand_to_include(rc.bounds);
			node.layer_bits_or = lc.layer_bits_or | rc.layer_bits_or;
		}
	}
	tlas_needs_refit = false;
}

void SpaceBroadphase::TreeLayer::build_tlas() noexcept {
	tlas_nodes.clear();
	if (sectors.empty()) {
		tlas_needs_rebuild = tlas_needs_refit = false;
		return;
	}
	const uint32_t count = static_cast<uint32_t>(sectors.size());
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> indices;
	if (indices.try_resize(count) != ErrorCode::Ok ||
	    tlas_nodes.try_reserve(static_cast<std::size_t>(count) * 2u) != ErrorCode::Ok) {
		return;
	}
	for (uint32_t i = 0u; i < count; ++i) indices[i] = i;
	(void)tlas_nodes.try_push_back(TlasNode{});
	struct Work { uint32_t node_idx, start, len; };
	core::AlignedBuffer<Work, BOIL_SIMD_ALIGN> stack;
	if (stack.try_push_back(Work{0u, 0u, count}) != ErrorCode::Ok) {
		tlas_nodes.clear();
		return;
	}

	while (!stack.empty()) {
		const Work w = stack.back();
		stack.pop_back();
		if (w.len == 1u) {
			tlas_nodes[w.node_idx] = TlasNode{SpaceBounds::empty(), 0ull, indices[w.start], kInvalidIndex, 1u};
			continue;
		}
		int64_t min_s[3] = {sectors[indices[w.start]].sx, sectors[indices[w.start]].sy, sectors[indices[w.start]].sz};
		int64_t max_s[3] = {min_s[0], min_s[1], min_s[2]};
		for (uint32_t i = 1u; i < w.len; ++i) {
			const Sector &s = sectors[indices[w.start + i]];
			for (uint32_t a = 0u; a < 3u; ++a) {
				const int64_t v = sector_coord(s, a);
				min_s[a] = std::min(min_s[a], v);
				max_s[a] = std::max(max_s[a], v);
			}
		}
		uint32_t axis = 0u;
		__int128 best_span = -1;
		for (uint32_t a = 0u; a < 3u; ++a) {
			const __int128 span = static_cast<__int128>(max_s[a]) - static_cast<__int128>(min_s[a]);
			if (span > best_span) {
				best_span = span;
				axis = a;
			}
		}
		const uint32_t mid = w.start + (w.len / 2u);
		std::nth_element(indices.data() + w.start, indices.data() + mid, indices.data() + w.start + w.len,
			[&](uint32_t ia, uint32_t ib) noexcept {
				const Sector &a = sectors[ia], &b = sectors[ib];
				const int64_t ca = sector_coord(a, axis), cb = sector_coord(b, axis);
				if (ca != cb) return ca < cb;
				if (a.sx != b.sx) return a.sx < b.sx;
				if (a.sy != b.sy) return a.sy < b.sy;
				return (a.sz != b.sz) ? (a.sz < b.sz) : (ia < ib);
			});
		const uint32_t li = static_cast<uint32_t>(tlas_nodes.size()), ri = li + 1u;
		if (tlas_nodes.try_push_back(TlasNode{}) != ErrorCode::Ok ||
		    tlas_nodes.try_push_back(TlasNode{}) != ErrorCode::Ok) {
			tlas_nodes.clear();
			return;
		}
		tlas_nodes[w.node_idx] = TlasNode{SpaceBounds::empty(), 0ull, li, ri, 0u};
		if (stack.try_push_back(Work{ri, mid, w.len - (mid - w.start)}) != ErrorCode::Ok ||
		    stack.try_push_back(Work{li, w.start, mid - w.start}) != ErrorCode::Ok) {
			tlas_nodes.clear();
			return;
		}
	}
	refit_tlas_nodes();
	tlas_needs_rebuild = false;
}

bool SpaceBroadphase::TreeLayer::flush() noexcept {
	bool did_rebuild = false;
	if (overflow_dirty) {
		recompute_summary(overflow.span(), overflow_bounds, overflow_layer_bits_or, &overflow_has_unbounded);
		overflow_dirty = false;
		did_rebuild = true;
	}
	for (Sector &sec : sectors) {
		if (sec.needs_rebuild || sec.bvh.item_count() != sec.entries.size()) {
			if (sec.local_bounds.empty()) {
				sec.bvh.clear();
			} else if (is_static) {
				if (!sec.bvh.build(sec.local_bounds.span())) sec.bvh.clear();
			} else {
				if (!sec.bvh.build_fast_dynamic(sec.local_bounds.span(), build_scratch, 8u)) sec.bvh.clear();
			}
			if (sec.bvh.empty()) {
				recompute_summary(sec.entries.span(), sec.bounds, sec.layer_bits_or);
			} else {
				const geom::LocalBounds rb = sec.bvh.root_bounds();
				sec.bounds = rb.is_valid()
					? SpaceBounds{sec.origin.translated(math::SimdDVec3::from_vec3f(rb.center())), math::SimdDVec3::from_vec3f(rb.half_extents())}
					: SpaceBounds::empty();
				CollisionMask mask_or = 0ull;
				for (const ItemMeta &m : sec.metas.span()) mask_or |= layer_bit(m.layer);
				sec.layer_bits_or = mask_or;
			}
			sec.bounds_dirty = sec.layer_dirty = false;
			sec.needs_rebuild = sec.needs_refit = false;
			did_rebuild = true;
		} else {
			if (sec.needs_refit) {
				if (!sec.bvh.empty() && !sec.bvh.refit(sec.local_bounds.span())) {
					sec.bvh.clear();
				} else if (!is_static && sec.bvh.sah_bloat_ratio() > kDynamicSahBloatThreshold) {
					if (sec.local_bounds.empty() || !sec.bvh.build_fast_dynamic(sec.local_bounds.span(), build_scratch, 8u)) {
						sec.bvh.clear();
					} else {
						did_rebuild = true;
					}
				}
				sec.needs_refit = false;
			}
			if (sec.layer_dirty || (sec.bounds_dirty && sec.bvh.empty())) {
				recompute_summary(sec.entries.span(), sec.bounds, sec.layer_bits_or);
				sec.bounds_dirty = sec.layer_dirty = false;
			} else if (sec.bounds_dirty) {
				const geom::LocalBounds rb = sec.bvh.root_bounds();
				sec.bounds = rb.is_valid()
					? SpaceBounds{sec.origin.translated(math::SimdDVec3::from_vec3f(rb.center())), math::SimdDVec3::from_vec3f(rb.half_extents())}
					: SpaceBounds::empty();
				sec.bounds_dirty = false;
			}
		}
	}
	if (tlas_needs_rebuild) {
		build_tlas();
		did_rebuild = true;
	} else if (tlas_needs_refit) {
		(tlas_nodes.empty() && !sectors.empty()) ? build_tlas() : refit_tlas_nodes();
	}
	return did_rebuild;
}

uint32_t SpaceBroadphase::TreeLayer::get_or_create_sector(int64_t sx, int64_t sy, int64_t sz) noexcept {
	if (const uint32_t existing = sector_map.find(sx, sy, sz); existing != kInvalidIndex) return existing;
	const uint32_t idx = static_cast<uint32_t>(sectors.size());
	Sector sec{};
	sec.sx = sx;
	sec.sy = sy;
	sec.sz = sz;
	sec.origin = matter::SpacePos::from_cell_and_local(sx, sy, sz, 0.0, 0.0, 0.0);
	sec.needs_rebuild = true;
	if (sectors.try_push_back(std::move(sec)) != ErrorCode::Ok) return kInvalidIndex;
	sector_map.set(sx, sy, sz, idx);
	tlas_needs_rebuild = true;
	return idx;
}

void SpaceBroadphase::TreeLayer::erase_sector_if_empty(uint32_t sec_idx) noexcept {
	if (!sectors[sec_idx].entries.empty()) return;
	sector_map.erase(sectors[sec_idx].sx, sectors[sec_idx].sy, sectors[sec_idx].sz);
	const uint32_t last = static_cast<uint32_t>(sectors.size() - 1u);
	if (sec_idx != last) {
		sectors[sec_idx] = std::move(sectors[last]);
		sector_map.set(sectors[sec_idx].sx, sectors[sec_idx].sy, sectors[sec_idx].sz, sec_idx);
	}
	sectors.pop_back();
	tlas_needs_rebuild = true;
}

SpaceBroadphase::SpaceBroadphase() noexcept
	: m_static(new (std::nothrow) TreeLayer(true)), m_dynamic(new (std::nothrow) TreeLayer(false)) {}

SpaceBroadphase::~SpaceBroadphase() noexcept {
	delete m_static;
	delete m_dynamic;
}

SpaceBroadphase::SpaceBroadphase(SpaceBroadphase &&other) noexcept
	: m_static(std::exchange(other.m_static, nullptr)),
	  m_dynamic(std::exchange(other.m_dynamic, nullptr)),
	  m_records(std::move(other.m_records)),
	  m_pair_chunks(std::move(other.m_pair_chunks)),
	  m_unbounded_scratch(std::move(other.m_unbounded_scratch)),
	  m_slow_flags_scratch(std::move(other.m_slow_flags_scratch)),
	  m_static_rebuild_count(std::exchange(other.m_static_rebuild_count, 0u)),
	  m_body_count(std::exchange(other.m_body_count, 0u)),
	  m_dynamic_body_count(std::exchange(other.m_dynamic_body_count, 0u)) {}

SpaceBroadphase &SpaceBroadphase::operator=(SpaceBroadphase &&other) noexcept {
	if (this != &other) {
		delete m_static;
		delete m_dynamic;
		m_static = std::exchange(other.m_static, nullptr);
		m_dynamic = std::exchange(other.m_dynamic, nullptr);
		m_records = std::move(other.m_records);
		m_pair_chunks = std::move(other.m_pair_chunks);
		m_unbounded_scratch = std::move(other.m_unbounded_scratch);
		m_slow_flags_scratch = std::move(other.m_slow_flags_scratch);
		m_static_rebuild_count = std::exchange(other.m_static_rebuild_count, 0u);
		m_body_count = std::exchange(other.m_body_count, 0u);
		m_dynamic_body_count = std::exchange(other.m_dynamic_body_count, 0u);
	}
	return *this;
}

void SpaceBroadphase::clear() noexcept {
	if (m_static != nullptr) m_static->clear();
	if (m_dynamic != nullptr) m_dynamic->clear();
	m_records.clear();
	m_pair_chunks.clear();
	m_unbounded_scratch.clear();
	m_slow_flags_scratch.clear();
	m_static_rebuild_count = 0u;
	m_body_count = 0u;
	m_dynamic_body_count = 0u;
}

void SpaceBroadphase::reserve(std::size_t body_capacity) noexcept {
	(void)m_records.try_reserve(body_capacity);
}

void SpaceBroadphase::remove_body(uint32_t slot) noexcept {
	if (slot >= m_records.size() || m_records[slot].in_use == 0u) return;
	BodyRecord &rec = m_records[slot];
	TreeLayer *tl = (rec.is_static != 0u) ? m_static : m_dynamic;
	if (tl != nullptr) {
		if (rec.in_overflow != 0u) {
			const uint32_t last = static_cast<uint32_t>(tl->overflow.size() - 1u);
			if (rec.local_index != last) {
				tl->overflow[rec.local_index] = tl->overflow[last];
				m_records[tl->overflow[rec.local_index].slot].local_index = rec.local_index;
			}
			tl->overflow.pop_back();
			tl->overflow_dirty = true;
		} else if (const uint32_t si = tl->sector_map.find(rec.sector_key.sx, rec.sector_key.sy, rec.sector_key.sz);
		           si != kInvalidIndex) {
			Sector &sec = tl->sectors[si];
			const uint32_t last = static_cast<uint32_t>(sec.entries.size() - 1u);
			if (rec.local_index != last) {
				sec.entries[rec.local_index] = sec.entries[last];
				sec.metas[rec.local_index] = sec.metas[last];
				sec.local_bounds[rec.local_index] = sec.local_bounds[last];
				m_records[sec.metas[rec.local_index].slot].local_index = rec.local_index;
			}
			sec.entries.pop_back();
			sec.metas.pop_back();
			sec.local_bounds.pop_back();
			sec.needs_rebuild = sec.bounds_dirty = sec.layer_dirty = true;
			tl->erase_sector_if_empty(si);
		}
	}
	const bool was_dyn = (rec.is_static == 0u);
	rec = BodyRecord{};
	--m_body_count;
	if (was_dyn && m_dynamic_body_count > 0u) --m_dynamic_body_count;
}

void SpaceBroadphase::update_body(
	uint32_t slot, const SpaceBounds &bounds, bool is_static,
	CollisionLayer layer, CollisionMask mask, bool is_kinematic,
	bool is_unbounded, uint32_t handle_index, uint32_t collision_group) noexcept {
	uint32_t h_idx = (handle_index != kInvalidIndex) ? handle_index : slot;
	uint32_t h_gen = 0u;
	uint32_t c_grp = collision_group;
	if (slot < m_records.size() && m_records[slot].in_use != 0u) {
		const BodyRecord &rec = m_records[slot];
		if (handle_index == kInvalidIndex) {
			h_idx = rec.handle_index;
			h_gen = rec.handle_generation;
		} else if (handle_index == rec.handle_index) {
			h_gen = rec.handle_generation;
		}
		if (collision_group == 0u) {
			c_grp = rec.collision_group;
		}
	}
	update_body_impl(slot, bounds, is_static, layer, mask, is_kinematic, h_idx, h_gen, c_grp, is_unbounded);
}

void SpaceBroadphase::update_body_impl(
	uint32_t slot, const SpaceBounds &bounds, bool is_static, CollisionLayer layer,
	CollisionMask mask, bool is_kinematic, uint32_t handle_index, uint32_t gen,
	uint32_t collision_group, bool is_unbounded) noexcept {
	const bool unbounded = is_unbounded || is_unbounded_bounds(bounds);
	if (!unbounded && !is_valid_finite_bounds(bounds)) {
		remove_body(slot);
		return;
	}
	if (m_static == nullptr || m_dynamic == nullptr) return;
	SpaceBounds cb = (unbounded && !bounds.center.is_finite()) ? SpaceBounds::empty() : bounds;
	if (std::abs(cb.center.lx) >= matter::kSpaceHalfCell ||
	    std::abs(cb.center.ly) >= matter::kSpaceHalfCell ||
	    std::abs(cb.center.lz) >= matter::kSpaceHalfCell) {
		cb.center.canonicalize();
	}
	const bool kin = !is_static && is_kinematic;
	if (slot >= m_records.size() &&
	    m_records.try_resize(static_cast<std::size_t>(slot) + 1u, BodyRecord{}) != ErrorCode::Ok) {
		return;
	}

	auto write_entry = [&](ItemEntry &e) noexcept {
		e.bounds = cb; e.layer = layer; e.mask = mask;
		e.handle_index = handle_index; e.handle_generation = gen; e.collision_group = collision_group;
		e.is_kinematic = static_cast<uint8_t>(kin); e.is_unbounded = static_cast<uint8_t>(unbounded);
	};
	auto write_record = [&](BodyRecord &r, const SectorKey &k, uint32_t li, bool ovf) noexcept {
		r.bounds = cb; r.sector_key = k; r.mask = mask; r.local_index = li;
		r.handle_index = handle_index; r.handle_generation = gen; r.collision_group = collision_group;
		r.layer = layer; r.in_use = 1u; r.is_static = static_cast<uint8_t>(is_static);
		r.is_kinematic = static_cast<uint8_t>(kin); r.in_overflow = static_cast<uint8_t>(ovf);
		r.is_unbounded = static_cast<uint8_t>(unbounded);
	};

	BodyRecord &rec = m_records[slot];
	TreeLayer *dst = is_static ? m_static : m_dynamic;
	if (rec.in_use != 0u && rec.is_static == static_cast<uint8_t>(is_static) &&
	    rec.is_kinematic == static_cast<uint8_t>(kin) && rec.is_unbounded == static_cast<uint8_t>(unbounded) &&
	    rec.layer == layer && rec.mask == mask && same_bounds(rec.bounds, cb)) {
		if (rec.handle_index != handle_index || rec.handle_generation != gen ||
		    rec.collision_group != collision_group) {
			rec.handle_index = handle_index;
			rec.handle_generation = gen;
			rec.collision_group = collision_group;
			ItemEntry *ep = nullptr;
			if (rec.in_overflow != 0u) {
				ep = &dst->overflow[rec.local_index];
			} else if (const uint32_t si = dst->sector_map.find(rec.sector_key.sx, rec.sector_key.sy, rec.sector_key.sz);
			           si != kInvalidIndex) {
				ep = &dst->sectors[si].entries[rec.local_index];
			}
			if (ep != nullptr) {
				ep->handle_index = handle_index;
				ep->handle_generation = gen;
				ep->collision_group = collision_group;
			}
		}
		return;
	}

	const bool want_ovf = unbounded || is_overflow_bounds(cb);
	const SectorKey key{cb.center.cx, cb.center.cy, cb.center.cz};
	if (rec.in_use != 0u && rec.is_static == static_cast<uint8_t>(is_static)) {
		if (rec.in_overflow != 0u && want_ovf) {
			write_entry(dst->overflow[rec.local_index]);
			dst->overflow_dirty = true;
			write_record(rec, key, rec.local_index, true);
			return;
		}
		if (rec.in_overflow == 0u && !want_ovf && rec.sector_key == key) {
			uint32_t si = kInvalidIndex;
			if (dst->sectors.size() == 1u && dst->sectors[0u].sx == key.sx &&
			    dst->sectors[0u].sy == key.sy && dst->sectors[0u].sz == key.sz) {
				si = 0u;
			} else {
				si = dst->sector_map.find(key.sx, key.sy, key.sz);
			}
			if (si != kInvalidIndex) {
				Sector &sec = dst->sectors[si];
				ItemEntry &e = sec.entries[rec.local_index];
				const bool layer_changed = (e.layer != layer);
				write_entry(e);
				sec.metas[rec.local_index] = ItemMeta{mask, slot, layer, static_cast<uint8_t>(kin), 0u};
				sec.local_bounds[rec.local_index] = to_padded_local_bounds_same_cell(cb);
				if (!bounds_contains_same_cell(sec.bounds, cb)) sec.bounds.expand_to_include(cb);
				sec.bounds_dirty = true;
				sec.layer_bits_or |= layer_bit(layer);
				if (layer_changed) sec.layer_dirty = true;
				if (!sec.needs_rebuild) sec.needs_refit = true;
				if (!dst->tlas_needs_rebuild) dst->tlas_needs_refit = true;
				write_record(rec, key, rec.local_index, false);
				return;
			}
		}
	}

	if (rec.in_use != 0u) remove_body(slot);
	ItemEntry entry{cb, mask, slot, handle_index, gen, collision_group, layer,
		static_cast<uint8_t>(kin), static_cast<uint8_t>(unbounded)};
	uint32_t local_idx = kInvalidIndex;
	if (want_ovf) {
		local_idx = static_cast<uint32_t>(dst->overflow.size());
		if (dst->overflow.try_push_back(entry) != ErrorCode::Ok) return;
		dst->overflow_dirty = true;
	} else {
		const uint32_t si = dst->get_or_create_sector(key.sx, key.sy, key.sz);
		if (si == kInvalidIndex) return;
		Sector &sec = dst->sectors[si];
		local_idx = static_cast<uint32_t>(sec.entries.size());
		const ItemMeta meta{mask, slot, layer, static_cast<uint8_t>(kin), 0u};
		const geom::LocalBounds lb = to_padded_local_bounds_same_cell(cb);
		if (sec.entries.try_push_back(entry) != ErrorCode::Ok) return;
		if (sec.metas.try_push_back(meta) != ErrorCode::Ok) {
			sec.entries.pop_back();
			return;
		}
		if (sec.local_bounds.try_push_back(lb) != ErrorCode::Ok) {
			sec.entries.pop_back();
			sec.metas.pop_back();
			return;
		}
		if (!bounds_contains_same_cell(sec.bounds, cb)) sec.bounds.expand_to_include(cb);
		sec.layer_bits_or |= layer_bit(layer);
		sec.needs_rebuild = sec.bounds_dirty = sec.layer_dirty = true;
		if (!dst->tlas_needs_rebuild) dst->tlas_needs_refit = true;
	}
	write_record(m_records[slot], key, local_idx, want_ovf);
	++m_body_count;
	if (!is_static) ++m_dynamic_body_count;
}

void SpaceBroadphase::sync_from_body_store(const matter::BodyStore &bodies, std::span<const SpaceBounds> bounds) noexcept {
	const std::size_t count = std::min(bodies.size(), bounds.size());
	const auto mts = bodies.motion_types();
	const auto layers = bodies.layers();
	const auto masks = bodies.masks();
	const auto groups = bodies.collision_groups();
	for (std::size_t i = 0u; i < count; ++i) {
		const uint32_t slot = static_cast<uint32_t>(i);
		const BodyHandle h = bodies.handle_at_slot(slot);
		const uint32_t grp = (i < groups.size()) ? groups[i] : 0u;
		update_body_impl(slot, bounds[i], mts[i] == static_cast<uint8_t>(matter::MotionType::Static),
			layers[i], masks[i], mts[i] == static_cast<uint8_t>(matter::MotionType::Kinematic),
			h.index, h.generation, grp, false);
	}
	for (std::size_t i = count; i < m_records.size(); ++i) {
		if (m_records[i].in_use != 0u) remove_body(static_cast<uint32_t>(i));
	}
}

std::span<uint8_t> SpaceBroadphase::acquire_unbounded_scratch(std::size_t count) noexcept {
	if (count == 0u) return {};
	if (m_unbounded_scratch.try_resize(count) != ErrorCode::Ok) return {};
	return m_unbounded_scratch.span();
}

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
	if (slots_guaranteed_unique && scheduler != nullptr && count >= 512u &&
	    m_dynamic != nullptr && m_dynamic->sectors.size() == 1u && m_dynamic->overflow.empty()) {
		const auto mts = bodies.motion_types(); const auto layers = bodies.layers();
		const auto masks = bodies.masks(); const auto groups = bodies.collision_groups();
		const std::size_t grp_n = groups.size(), rec_n = m_records.size();
		const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static);
		const uint8_t kKin = static_cast<uint8_t>(matter::MotionType::Kinematic);
		Sector &sec = m_dynamic->sectors[0u];
		const SectorKey sk{sec.sx, sec.sy, sec.sz};
		if (m_slow_flags_scratch.try_resize(count) == ErrorCode::Ok) {
			uint8_t *slow_flags = m_slow_flags_scratch.data();
			std::atomic<bool> any_slow{false}, any_changed{false};
			scheduler->parallel_for(static_cast<uint32_t>(count), 128u, [&](uint32_t b, uint32_t e) noexcept {
				bool ls = false, lc = false;
				for (uint32_t i = b; i < e; ++i) {
					slow_flags[i] = 0u;
					const uint32_t s = slots[i]; if (s >= n) continue;
					const bool unb = have_unb && unbounded[i] != 0u;
					SpaceBounds cb = bounds[i];
					if (s >= rec_n || mts[s] == kStatic || unb || !is_valid_finite_bounds(cb) || is_overflow_bounds(cb)) { slow_flags[i] = 1u; ls = true; continue; }
					if (std::abs(cb.center.lx) >= matter::kSpaceHalfCell || std::abs(cb.center.ly) >= matter::kSpaceHalfCell || std::abs(cb.center.lz) >= matter::kSpaceHalfCell) cb.center.canonicalize();
					const BodyRecord &rec = m_records[s]; const uint8_t kin = static_cast<uint8_t>(mts[s] == kKin);
					const BodyHandle h = bodies.handle_at_slot(s); const uint32_t grp = (s < grp_n) ? groups[s] : 0u;
					if (rec.in_use == 0u || rec.is_static != 0u || rec.in_overflow != 0u || rec.is_unbounded != 0u || rec.is_kinematic != kin || rec.layer != layers[s] || rec.mask != masks[s] || rec.sector_key != sk || cb.center.cx != sk.sx || cb.center.cy != sk.sy || cb.center.cz != sk.sz) { slow_flags[i] = 1u; ls = true; continue; }
					if (same_bounds(rec.bounds, cb) && rec.handle_index == h.index && rec.handle_generation == h.generation && rec.collision_group == grp) continue;
					const uint32_t li = rec.local_index; ItemEntry &en = sec.entries[li];
					en.bounds = cb; en.handle_index = h.index; en.handle_generation = h.generation; en.collision_group = grp;
					sec.local_bounds[li] = to_padded_local_bounds_same_cell(cb);
					BodyRecord &rw = m_records[s]; rw.bounds = cb; rw.handle_index = h.index; rw.handle_generation = h.generation; rw.collision_group = grp;
					lc = true;
				}
				if (ls) any_slow.store(true, std::memory_order_relaxed);
				if (lc) any_changed.store(true, std::memory_order_relaxed);
			}, tier);
			if (any_changed.load(std::memory_order_relaxed)) { sec.bounds_dirty = true; if (!sec.needs_rebuild) sec.needs_refit = true; if (!m_dynamic->tlas_needs_rebuild) m_dynamic->tlas_needs_refit = true; }
			if (any_slow.load(std::memory_order_relaxed)) for (std::size_t i = 0u; i < count; ++i) if (slow_flags[i] != 0u && slots[i] < n) {
				const uint32_t s = slots[i]; const uint8_t mt = mts[s]; const BodyHandle h = bodies.handle_at_slot(s);
				update_body_impl(s, bounds[i], mt == kStatic, layers[s], masks[s], mt == kKin, h.index, h.generation, (s < grp_n) ? groups[s] : 0u, have_unb && unbounded[i] != 0u);
			}
			return;
		}
	}
	const auto mts = bodies.motion_types(); const auto layers = bodies.layers(); const auto masks = bodies.masks(); const auto groups = bodies.collision_groups(); const std::size_t grp_n = groups.size();
	for (std::size_t i = 0u; i < count; ++i) {
		const uint32_t s = slots[i]; if (s >= n) continue; const uint8_t mt = mts[s]; const BodyHandle h = bodies.handle_at_slot(s);
		update_body_impl(s, bounds[i], mt == static_cast<uint8_t>(matter::MotionType::Static), layers[s], masks[s], mt == static_cast<uint8_t>(matter::MotionType::Kinematic), h.index, h.generation, (s < grp_n) ? groups[s] : 0u, have_unb && unbounded[i] != 0u);
	}
}

void SpaceBroadphase::sync_active_bounds_fused(
	const matter::BodyStore &bodies, std::span<const uint32_t> unique_slots, ComputeBoundsFn compute_fn,
	void *ctx, substrate::JobScheduler *scheduler, substrate::JobTier tier) noexcept {
	if (compute_fn == nullptr || unique_slots.empty()) return;
	const std::size_t n = bodies.size(), count = unique_slots.size();
	const auto mts = bodies.motion_types(); const auto layers = bodies.layers(); const auto masks = bodies.masks(); const auto groups = bodies.collision_groups();
	const std::size_t grp_n = groups.size();
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static), kKin = static_cast<uint8_t>(matter::MotionType::Kinematic);
	if (scheduler != nullptr && count >= 512u && m_dynamic != nullptr && m_dynamic->sectors.size() == 1u && m_dynamic->overflow.empty() && m_slow_flags_scratch.try_resize(count) == ErrorCode::Ok) {
		Sector &sec = m_dynamic->sectors[0u]; const SectorKey sk{sec.sx, sec.sy, sec.sz}; const std::size_t rec_n = m_records.size();
		uint8_t *slow_flags = m_slow_flags_scratch.data(); std::atomic<bool> any_slow{false}, any_changed{false};
		scheduler->parallel_for(static_cast<uint32_t>(count), 128u, [&](uint32_t b, uint32_t e) noexcept {
			bool ls = false, lc = false;
			for (uint32_t i = b; i < e; ++i) {
				slow_flags[i] = 0u; const uint32_t s = unique_slots[i]; if (s >= n) continue;
				uint8_t unb = 0u; SpaceBounds cb = compute_fn(ctx, s, unb);
				if (s >= rec_n || mts[s] == kStatic || unb != 0u || !is_valid_finite_bounds(cb) || is_overflow_bounds(cb)) { slow_flags[i] = 1u; ls = true; continue; }
				if (std::abs(cb.center.lx) >= matter::kSpaceHalfCell || std::abs(cb.center.ly) >= matter::kSpaceHalfCell || std::abs(cb.center.lz) >= matter::kSpaceHalfCell) cb.center.canonicalize();
				const BodyRecord &rec = m_records[s]; const uint8_t kin = static_cast<uint8_t>(mts[s] == kKin);
				const BodyHandle h = bodies.handle_at_slot(s); const uint32_t grp = (s < grp_n) ? groups[s] : 0u;
				if (rec.in_use == 0u || rec.is_static != 0u || rec.in_overflow != 0u || rec.is_unbounded != 0u || rec.is_kinematic != kin || rec.layer != layers[s] || rec.mask != masks[s] || rec.sector_key != sk || cb.center.cx != sk.sx || cb.center.cy != sk.sy || cb.center.cz != sk.sz) { slow_flags[i] = 1u; ls = true; continue; }
				if (same_bounds(rec.bounds, cb) && rec.handle_index == h.index && rec.handle_generation == h.generation && rec.collision_group == grp) continue;
				const uint32_t li = rec.local_index; ItemEntry &en = sec.entries[li];
				en.bounds = cb; en.handle_index = h.index; en.handle_generation = h.generation; en.collision_group = grp;
				sec.local_bounds[li] = to_padded_local_bounds_same_cell(cb);
				BodyRecord &rw = m_records[s]; rw.bounds = cb; rw.handle_index = h.index; rw.handle_generation = h.generation; rw.collision_group = grp;
				lc = true;
			}
			if (ls) any_slow.store(true, std::memory_order_relaxed);
			if (lc) any_changed.store(true, std::memory_order_relaxed);
		}, tier);
		if (any_changed.load(std::memory_order_relaxed)) { sec.bounds_dirty = true; if (!sec.needs_rebuild) sec.needs_refit = true; if (!m_dynamic->tlas_needs_rebuild) m_dynamic->tlas_needs_refit = true; }
		if (any_slow.load(std::memory_order_relaxed)) for (std::size_t i = 0u; i < count; ++i) if (slow_flags[i] != 0u && unique_slots[i] < n) {
			const uint32_t s = unique_slots[i]; uint8_t unb = 0u; const SpaceBounds cb = compute_fn(ctx, s, unb);
			const uint8_t mt = mts[s]; const BodyHandle h = bodies.handle_at_slot(s);
			update_body_impl(s, cb, mt == kStatic, layers[s], masks[s], mt == kKin, h.index, h.generation, (s < grp_n) ? groups[s] : 0u, unb != 0u);
		}
		return;
	}
	for (const uint32_t s : unique_slots) {
		if (s >= n) continue; uint8_t unb = 0u; const SpaceBounds cb = compute_fn(ctx, s, unb);
		const uint8_t mt = mts[s]; const BodyHandle h = bodies.handle_at_slot(s);
		update_body_impl(s, cb, mt == kStatic, layers[s], masks[s], mt == kKin, h.index, h.generation, (s < grp_n) ? groups[s] : 0u, unb != 0u);
	}
}

void SpaceBroadphase::flush_dirty() noexcept {
	if (m_static != nullptr && m_static->flush()) ++m_static_rebuild_count;
	if (m_dynamic != nullptr) (void)m_dynamic->flush();
}

void SpaceBroadphase::optimize() noexcept { flush_dirty(); }

uint32_t SpaceBroadphase::dynamic_sector_count() const noexcept {
	return (m_dynamic != nullptr) ? static_cast<uint32_t>(m_dynamic->sectors.size()) : 0u;
}

uint32_t SpaceBroadphase::static_sector_count() const noexcept {
	return (m_static != nullptr) ? static_cast<uint32_t>(m_static->sectors.size()) : 0u;
}

uint32_t SpaceBroadphase::overflow_body_count() const noexcept {
	return static_cast<uint32_t>(
		((m_static != nullptr) ? m_static->overflow.size() : 0u) +
		((m_dynamic != nullptr) ? m_dynamic->overflow.size() : 0u));
}

} // namespace boil::spatial

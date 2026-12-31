// Boil Physics Engine — Layer 4 Two-Level Interstellar Space Broadphase Implementation
// SPDX-License-Identifier: MIT

#include "L4_spatial/space_broadphase.hpp"

#include "L2_geometry/bvh4.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <utility>

namespace boil::spatial {

namespace {

inline constexpr float kBvhLocalMinPad = 0.02f;
inline constexpr float kBvhLocalRelPad = 1.0e-5f;
inline constexpr double kMaxLocalQueryRange = 1.0e5;
inline constexpr double kMaxRayShiftDistance = 1.0e9;
inline constexpr uint32_t kParallelGrainSize = 64u;
inline constexpr uint32_t kTlasMaxStack = 128u;

[[nodiscard]] inline CollisionMask layer_bit(CollisionLayer layer) noexcept { return (layer < 64u) ? (1ull << layer) : 0ull; }
[[nodiscard]] inline bool is_valid_finite_bounds(const SpaceBounds &b) noexcept { return b.is_valid() && b.center.is_finite() && b.half_extents.is_finite(); }
[[nodiscard]] inline bool is_overflow_bounds(const SpaceBounds &b) noexcept {
	constexpr double kLim = SpaceBroadphase::kOverflowHalfExtent;
	return b.half_extents.x() > kLim || b.half_extents.y() > kLim || b.half_extents.z() > kLim;
}
[[nodiscard]] inline bool same_bounds(const SpaceBounds &a, const SpaceBounds &b) noexcept {
	return a.center == b.center && a.half_extents.x() == b.half_extents.x() &&
	       a.half_extents.y() == b.half_extents.y() && a.half_extents.z() == b.half_extents.z();
}
[[nodiscard]] inline double max_abs3(const math::SimdDVec3 &v) noexcept {
	const math::SimdDVec3 a = v.abs();
	return std::max({a.x(), a.y(), a.z()});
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

[[nodiscard]] inline geom::LocalBounds to_padded_local_bounds(const SpaceBounds &b, const matter::SpacePos &origin_ref) noexcept {
	const math::SimdDVec3 rel = b.center - origin_ref;
	const math::SimdDVec3 lo = rel - b.half_extents;
	const math::SimdDVec3 hi = rel + b.half_extents;
	const float pad = std::max(kBvhLocalMinPad, static_cast<float>(std::max(max_abs3(lo), max_abs3(hi))) * kBvhLocalRelPad);
	constexpr float kInf = std::numeric_limits<float>::infinity();
	const auto pad_lo = [pad](double e) noexcept {
		float v = static_cast<float>(e);
		return (static_cast<double>(v) > e ? std::nextafter(v, -kInf) : v) - pad;
	};
	const auto pad_hi = [pad](double e) noexcept {
		float v = static_cast<float>(e);
		return (static_cast<double>(v) < e ? std::nextafter(v, kInf) : v) + pad;
	};
	return geom::LocalBounds{
		math::SimdVec3(pad_lo(lo.x()), pad_lo(lo.y()), pad_lo(lo.z())),
		math::SimdVec3(pad_hi(hi.x()), pad_hi(hi.y()), pad_hi(hi.z())),
	};
}

[[nodiscard]] inline bool sphere_overlaps_bounds_f64(const matter::SpacePos &center, double radius, const SpaceBounds &b, double pad = 0.0) noexcept {
	if (!b.is_valid() || radius < 0.0) return false;
	const math::SimdDVec3 ex = math::SimdDVec3::max((center - b.center).abs() - b.half_extents, math::SimdDVec3::zero());
	const double r = radius + pad;
	return ex.length_sq() <= r * r;
}

[[nodiscard]] inline bool intersect_ray_bounds_f64(const SpaceRay &ray, const SpaceBounds &b, double &out_t0, double &out_t1, bool pad) noexcept {
	if (!b.is_valid() || ray.max_t < 0.0) return false;
	const math::SimdDVec3 rel_c = b.center - ray.origin;
	math::SimdDVec3 he = b.half_extents;
	if (pad) {
		he = he + math::SimdDVec3::splat(std::max(1.0e-9, std::max(max_abs3(rel_c), max_abs3(he)) * 1.0e-12));
	}
	const math::SimdDVec3 rmin = rel_c - he;
	const math::SimdDVec3 rmax = rel_c + he;
	double tmin = 0.0, tmax = ray.max_t;
	for (uint32_t a = 0u; a < 3u; ++a) {
		const double d = ray.direction[a];
		if (d == 0.0) {
			if (0.0 < rmin[a] || 0.0 > rmax[a]) return false;
		} else {
			double t0 = rmin[a] / d, t1 = rmax[a] / d;
			if (t0 > t1) std::swap(t0, t1);
			tmin = std::max(tmin, t0);
			tmax = std::min(tmax, t1);
			if (tmin > tmax) return false;
		}
	}
	out_t0 = tmin;
	out_t1 = tmax;
	return true;
}

[[nodiscard]] inline bool bounds_overlap_conservative(const SpaceBounds &a, const SpaceBounds &b) noexcept {
	if (!a.is_valid() || !b.is_valid()) return false;
	const math::SimdDVec3 d = (a.center - b.center).abs();
	const math::SimdDVec3 sum = a.half_extents + b.half_extents;
	const double eps = std::max(1.0e-9, std::max(max_abs3(d), max_abs3(sum)) * 1.0e-12);
	return d.x() <= sum.x() + eps && d.y() <= sum.y() + eps && d.z() <= sum.z() + eps;
}

[[nodiscard]] inline bool layers_allow_pair(CollisionLayer la, CollisionMask ma, CollisionLayer lb, CollisionMask mb) noexcept {
	return (ma & layer_bit(lb)) != 0ull && (mb & layer_bit(la)) != 0ull;
}

struct ItemEntry {
	SpaceBounds bounds = SpaceBounds::empty();
	CollisionMask mask = 0ull;
	uint32_t slot = kInvalidIndex;
	uint32_t handle_generation = 0u;
	CollisionLayer layer = 0u;
	uint8_t is_kinematic = 0u;
};

[[nodiscard]] inline bool entry_matches_filter(const ItemEntry &e, const QueryFilter &f, bool is_static_layer) noexcept {
	if ((f.layer_mask & layer_bit(e.layer)) == 0ull) return false;
	if (!is_static_layer && !(e.is_kinematic != 0u ? f.include_kinematic : f.include_dynamic)) return false;
	if (f.ignore_body.is_valid() && e.slot == f.ignore_body.index &&
	    (f.ignore_body.generation == 0u || e.handle_generation == f.ignore_body.generation)) {
		return false;
	}
	return true;
}

struct Sector {
	int64_t sx = 0, sy = 0, sz = 0;
	matter::SpacePos origin = matter::SpacePos::origin();
	SpaceBounds bounds = SpaceBounds::empty();
	CollisionMask layer_bits_or = 0ull;
	core::AlignedBuffer<ItemEntry, BOIL_SIMD_ALIGN> entries;
	core::AlignedBuffer<geom::LocalBounds, BOIL_SIMD_ALIGN> local_bounds;
	geom::Bvh4Tree bvh;
	bool needs_rebuild = false, needs_refit = false, layer_dirty = false, bounds_dirty = false;
};

struct TlasNode {
	SpaceBounds bounds = SpaceBounds::empty();
	CollisionMask layer_bits_or = 0ull;
	uint32_t left_or_sector = kInvalidIndex;
	uint32_t right = kInvalidIndex;
	uint8_t is_leaf = 0u;
};

struct MapSlot {
	int64_t sx = 0, sy = 0, sz = 0;
	uint32_t value = kInvalidIndex;
	uint8_t state = 0u; // 0=empty, 1=occupied, 2=tombstone
};

struct SectorMap {
	core::AlignedBuffer<MapSlot, BOIL_SIMD_ALIGN> slots;
	uint32_t count = 0u, tombstones = 0u;

	void clear() noexcept { slots.clear(); count = 0u; tombstones = 0u; }

	[[nodiscard]] std::size_t probe(int64_t sx, int64_t sy, int64_t sz, bool &out_found) const noexcept {
		out_found = false;
		if (slots.empty()) return 0u;
		const std::size_t mask = slots.size() - 1u;
		std::size_t idx = static_cast<std::size_t>(hash_sector_key(sx, sy, sz)) & mask;
		std::size_t first_tomb = slots.size();
		for (std::size_t step = 0u; step < slots.size(); ++step) {
			const MapSlot &s = slots[idx];
			if (s.state == 0u) return (first_tomb < slots.size()) ? first_tomb : idx;
			if (s.state == 1u && s.sx == sx && s.sy == sy && s.sz == sz) { out_found = true; return idx; }
			if (s.state == 2u && first_tomb == slots.size()) first_tomb = idx;
			idx = (idx + 1u) & mask;
		}
		return first_tomb;
	}

	[[nodiscard]] uint32_t find(int64_t sx, int64_t sy, int64_t sz) const noexcept {
		bool found = false;
		const std::size_t idx = (count == 0u) ? 0u : probe(sx, sy, sz, found);
		return found ? slots[idx].value : kInvalidIndex;
	}

	void rehash(std::size_t new_cap) noexcept {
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

	void set(int64_t sx, int64_t sy, int64_t sz, uint32_t value) noexcept {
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

	void erase(int64_t sx, int64_t sy, int64_t sz) noexcept {
		bool found = false;
		const std::size_t idx = (count == 0u) ? 0u : probe(sx, sy, sz, found);
		if (!found) return;
		slots[idx].state = 2u;
		slots[idx].value = kInvalidIndex;
		--count;
		++tombstones;
	}
};

void recompute_summary(std::span<const ItemEntry> items, SpaceBounds &out_bounds, CollisionMask &out_mask) noexcept {
	SpaceBounds exact = SpaceBounds::empty();
	CollisionMask mask_or = 0ull;
	for (const ItemEntry &e : items) {
		exact.expand_to_include(e.bounds);
		mask_or |= layer_bit(e.layer);
	}
	out_bounds = exact;
	out_mask = mask_or;
}

[[nodiscard]] inline int64_t sector_coord(const Sector &s, uint32_t axis) noexcept {
	return (axis == 0u) ? s.sx : ((axis == 1u) ? s.sy : s.sz);
}

} // namespace

struct SpaceBroadphase::TreeLayer {
	bool is_static = false;
	core::AlignedBuffer<Sector, BOIL_SIMD_ALIGN> sectors;
	SectorMap sector_map;
	core::AlignedBuffer<TlasNode, BOIL_SIMD_ALIGN> tlas_nodes;
	core::AlignedBuffer<ItemEntry, BOIL_SIMD_ALIGN> overflow;
	SpaceBounds overflow_bounds = SpaceBounds::empty();
	CollisionMask overflow_layer_bits_or = 0ull;
	bool tlas_needs_rebuild = false, tlas_needs_refit = false, overflow_dirty = false;

	explicit TreeLayer(bool static_layer) noexcept : is_static(static_layer) {}

	void clear() noexcept {
		sectors.clear(); sector_map.clear(); tlas_nodes.clear(); overflow.clear();
		overflow_bounds = SpaceBounds::empty(); overflow_layer_bits_or = 0ull;
		tlas_needs_rebuild = tlas_needs_refit = overflow_dirty = false;
	}

	void refit_tlas_nodes() noexcept {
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

	void build_tlas() noexcept {
		tlas_nodes.clear();
		if (sectors.empty()) { tlas_needs_rebuild = tlas_needs_refit = false; return; }
		const uint32_t count = static_cast<uint32_t>(sectors.size());
		core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> indices;
		if (indices.try_resize(count) != ErrorCode::Ok || tlas_nodes.try_reserve(static_cast<std::size_t>(count) * 2u) != ErrorCode::Ok) return;
		for (uint32_t i = 0u; i < count; ++i) indices[i] = i;
		(void)tlas_nodes.try_push_back(TlasNode{});
		struct Work { uint32_t node_idx, start, len; };
		core::AlignedBuffer<Work, BOIL_SIMD_ALIGN> stack;
		if (stack.try_push_back(Work{0u, 0u, count}) != ErrorCode::Ok) { tlas_nodes.clear(); return; }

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
				if (span > best_span) { best_span = span; axis = a; }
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
			if (tlas_nodes.try_push_back(TlasNode{}) != ErrorCode::Ok || tlas_nodes.try_push_back(TlasNode{}) != ErrorCode::Ok) {
				tlas_nodes.clear(); return;
			}
			tlas_nodes[w.node_idx] = TlasNode{SpaceBounds::empty(), 0ull, li, ri, 0u};
			if (stack.try_push_back(Work{ri, mid, w.len - (mid - w.start)}) != ErrorCode::Ok ||
			    stack.try_push_back(Work{li, w.start, mid - w.start}) != ErrorCode::Ok) {
				tlas_nodes.clear(); return;
			}
		}
		refit_tlas_nodes();
		tlas_needs_rebuild = false;
	}

	bool flush() noexcept {
		bool did_rebuild = false;
		if (overflow_dirty) {
			recompute_summary(overflow.span(), overflow_bounds, overflow_layer_bits_or);
			overflow_dirty = false;
			did_rebuild = true;
		}
		for (Sector &sec : sectors) {
			if (sec.needs_rebuild || sec.bvh.item_count() != sec.entries.size()) {
				recompute_summary(sec.entries.span(), sec.bounds, sec.layer_bits_or);
				sec.bounds_dirty = sec.layer_dirty = false;
				(void)sec.local_bounds.try_resize(sec.entries.size());
				for (std::size_t i = 0u; i < sec.entries.size(); ++i) {
					sec.local_bounds[i] = to_padded_local_bounds(sec.entries[i].bounds, sec.origin);
				}
				if (sec.local_bounds.empty() || !sec.bvh.build(sec.local_bounds.span())) sec.bvh.clear();
				sec.needs_rebuild = sec.needs_refit = false;
				did_rebuild = true;
			} else {
				if (sec.bounds_dirty || sec.layer_dirty) {
					recompute_summary(sec.entries.span(), sec.bounds, sec.layer_bits_or);
					sec.bounds_dirty = sec.layer_dirty = false;
				}
				if (sec.needs_refit) {
					if (!sec.bvh.empty() && !sec.bvh.refit(sec.local_bounds.span())) sec.bvh.clear();
					sec.needs_refit = false;
				}
			}
		}
		if (tlas_needs_rebuild) { build_tlas(); did_rebuild = true; }
		else if (tlas_needs_refit) { (tlas_nodes.empty() && !sectors.empty()) ? build_tlas() : refit_tlas_nodes(); }
		return did_rebuild;
	}

	uint32_t get_or_create_sector(int64_t sx, int64_t sy, int64_t sz) noexcept {
		if (const uint32_t existing = sector_map.find(sx, sy, sz); existing != kInvalidIndex) return existing;
		const uint32_t idx = static_cast<uint32_t>(sectors.size());
		Sector sec{};
		sec.sx = sx; sec.sy = sy; sec.sz = sz;
		sec.origin = matter::SpacePos::from_cell_and_local(sx, sy, sz, 0.0, 0.0, 0.0);
		sec.needs_rebuild = true;
		if (sectors.try_push_back(std::move(sec)) != ErrorCode::Ok) return kInvalidIndex;
		sector_map.set(sx, sy, sz, idx);
		tlas_needs_rebuild = true;
		return idx;
	}

	void erase_sector_if_empty(uint32_t sec_idx) noexcept {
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

	template <typename BoundsPred, typename LeafFn>
	void visit_sectors(CollisionMask mask, BoundsPred &&pred, LeafFn &&on_leaf) const noexcept {
		if (!tlas_needs_rebuild && !tlas_needs_refit && !tlas_nodes.empty()) {
			uint32_t stack[kTlasMaxStack];
			uint32_t sp = 0u;
			stack[sp++] = 0u;
			while (sp > 0u) {
				const TlasNode &n = tlas_nodes[stack[--sp]];
				double t0 = 0.0, t1 = 0.0;
				if ((n.layer_bits_or & mask) == 0ull || !pred(n.bounds, t0, t1)) continue;
				if (n.is_leaf != 0u) on_leaf(sectors[n.left_or_sector], t0, t1);
				else if (sp + 2u <= kTlasMaxStack) { stack[sp++] = n.right; stack[sp++] = n.left_or_sector; }
			}
			return;
		}
		for (const Sector &sec : sectors) {
			double t0 = 0.0, t1 = 0.0;
			if ((sec.layer_bits_or & mask) != 0ull && pred(sec.bounds, t0, t1)) on_leaf(sec, t0, t1);
		}
	}

	template <typename EntryFn>
	void query_sector_aabb(const Sector &sec, const SpaceBounds &box, EntryFn &&on_entry) const noexcept {
		const bool use_bvh = !sec.bvh.empty() && !sec.needs_rebuild && !sec.needs_refit &&
		                     max_abs3(box.center - sec.origin) <= kMaxLocalQueryRange && max_abs3(box.half_extents) <= kMaxLocalQueryRange;
		if (use_bvh) {
			sec.bvh.query_aabb(to_padded_local_bounds(box, sec.origin), [&](uint32_t idx) noexcept {
				if (box.overlaps(sec.entries[idx].bounds)) on_entry(sec.entries[idx]);
			});
			return;
		}
		for (const ItemEntry &e : sec.entries) {
			if (box.overlaps(e.bounds)) on_entry(e);
		}
	}

	void query_aabb_cb(const SpaceBounds &box, const QueryFilter &f, void (*on_slot)(void *, uint32_t), void *user) const noexcept {
		auto emit = [&](const ItemEntry &e) noexcept { if (entry_matches_filter(e, f, is_static)) on_slot(user, e.slot); };
		if (overflow_dirty || ((overflow_layer_bits_or & f.layer_mask) != 0ull && bounds_overlap_conservative(overflow_bounds, box))) {
			for (const ItemEntry &e : overflow) if (box.overlaps(e.bounds)) emit(e);
		}
		visit_sectors(f.layer_mask,
			[&](const SpaceBounds &b, double &, double &) noexcept { return bounds_overlap_conservative(b, box); },
			[&](const Sector &sec, double, double) noexcept { query_sector_aabb(sec, box, emit); });
	}

	void query_sphere_cb(const matter::SpacePos &c, double r, const QueryFilter &f, void (*on_slot)(void *, uint32_t), void *user) const noexcept {
		const double pad = std::max(1.0e-9, r * 1.0e-12);
		auto check = [&](const ItemEntry &e) noexcept {
			if (entry_matches_filter(e, f, is_static) && sphere_overlaps_bounds_f64(c, r, e.bounds)) on_slot(user, e.slot);
		};
		if (overflow_dirty || ((overflow_layer_bits_or & f.layer_mask) != 0ull && sphere_overlaps_bounds_f64(c, r, overflow_bounds, pad))) {
			for (const ItemEntry &e : overflow) check(e);
		}
		visit_sectors(f.layer_mask,
			[&](const SpaceBounds &b, double &, double &) noexcept { return sphere_overlaps_bounds_f64(c, r, b, pad); },
			[&](const Sector &sec, double, double) noexcept {
				const math::SimdDVec3 rel_c = c - sec.origin;
				const double mc = std::max(max_abs3(rel_c), r);
				if (!sec.bvh.empty() && !sec.needs_rebuild && !sec.needs_refit && mc <= kMaxLocalQueryRange) {
					const float lr = static_cast<float>(r) + static_cast<float>(mc) * kBvhLocalRelPad + kBvhLocalMinPad;
					sec.bvh.query_sphere(rel_c.to_vec3f(), lr, [&](uint32_t idx) noexcept { check(sec.entries[idx]); });
					return;
				}
				for (const ItemEntry &e : sec.entries) check(e);
			});
	}

	void query_ray_cb(const SpaceRay &orig_ray, const SpaceRay &unit_ray, const QueryFilter &f, void (*on_slot)(void *, uint32_t), void *user) const noexcept {
		double t0 = 0.0, t1 = 0.0;
		auto check = [&](const ItemEntry &e) noexcept {
			double ht0 = 0.0, ht1 = 0.0;
			if (entry_matches_filter(e, f, is_static) && intersect_ray_bounds_f64(orig_ray, e.bounds, ht0, ht1, false)) on_slot(user, e.slot);
		};
		if (overflow_dirty || ((overflow_layer_bits_or & f.layer_mask) != 0ull && intersect_ray_bounds_f64(unit_ray, overflow_bounds, t0, t1, true))) {
			for (const ItemEntry &e : overflow) check(e);
		}
		visit_sectors(f.layer_mask,
			[&](const SpaceBounds &b, double &a, double &z) noexcept { return intersect_ray_bounds_f64(unit_ray, b, a, z, true); },
			[&](const Sector &sec, double t_enter, double t_exit) noexcept {
				const double span = t_exit - t_enter;
				if (!sec.bvh.empty() && !sec.needs_rebuild && !sec.needs_refit && t_enter <= kMaxRayShiftDistance && span <= kMaxLocalQueryRange) {
					const matter::SpacePos shifted = (t_enter > 0.0) ? unit_ray.origin.translated(unit_ray.direction * t_enter) : unit_ray.origin;
					const math::SimdDVec3 local_o = shifted - sec.origin;
					if (max_abs3(local_o) <= kMaxLocalQueryRange) {
						const float lmax = static_cast<float>(span * (1.0 + 1.0e-5) + kBvhLocalMinPad);
						sec.bvh.query_ray(geom::Ray3f{local_o.to_vec3f(), unit_ray.direction.to_vec3f(), lmax},
							[&](uint32_t idx, float &) noexcept { check(sec.entries[idx]); });
						return;
					}
				}
				for (const ItemEntry &e : sec.entries) check(e);
			});
	}
};

SpaceBroadphase::SpaceBroadphase() noexcept
	: m_static(new (std::nothrow) TreeLayer(true)), m_dynamic(new (std::nothrow) TreeLayer(false)) {}

SpaceBroadphase::~SpaceBroadphase() noexcept { delete m_static; delete m_dynamic; }

SpaceBroadphase::SpaceBroadphase(SpaceBroadphase &&other) noexcept
	: m_static(std::exchange(other.m_static, nullptr)), m_dynamic(std::exchange(other.m_dynamic, nullptr)),
	  m_records(std::move(other.m_records)), m_static_rebuild_count(std::exchange(other.m_static_rebuild_count, 0u)),
	  m_body_count(std::exchange(other.m_body_count, 0u)) {}

SpaceBroadphase &SpaceBroadphase::operator=(SpaceBroadphase &&other) noexcept {
	if (this != &other) {
		delete m_static;
		delete m_dynamic;
		m_static = std::exchange(other.m_static, nullptr);
		m_dynamic = std::exchange(other.m_dynamic, nullptr);
		m_records = std::move(other.m_records);
		m_static_rebuild_count = std::exchange(other.m_static_rebuild_count, 0u);
		m_body_count = std::exchange(other.m_body_count, 0u);
	}
	return *this;
}

void SpaceBroadphase::clear() noexcept {
	if (m_static != nullptr) m_static->clear();
	if (m_dynamic != nullptr) m_dynamic->clear();
	m_records.clear(); m_static_rebuild_count = 0u; m_body_count = 0u;
}

void SpaceBroadphase::reserve(std::size_t body_capacity) noexcept { (void)m_records.try_reserve(body_capacity); }

void SpaceBroadphase::remove_body(uint32_t slot) noexcept {
	if (slot >= m_records.size() || m_records[slot].in_use == 0u) return;
	BodyRecord &rec = m_records[slot];
	TreeLayer *tl = (rec.is_static != 0u) ? m_static : m_dynamic;
	if (tl != nullptr) {
		auto swap_pop = [&](auto &vec) noexcept {
			const uint32_t last = static_cast<uint32_t>(vec.size() - 1u);
			if (rec.local_index != last) {
				vec[rec.local_index] = vec[last];
				m_records[vec[rec.local_index].slot].local_index = rec.local_index;
			}
			vec.pop_back();
		};
		if (rec.in_overflow != 0u) { swap_pop(tl->overflow); tl->overflow_dirty = true; }
		else if (const uint32_t si = tl->sector_map.find(rec.sector_key.sx, rec.sector_key.sy, rec.sector_key.sz); si != kInvalidIndex) {
			Sector &sec = tl->sectors[si];
			swap_pop(sec.entries);
			sec.needs_rebuild = sec.bounds_dirty = sec.layer_dirty = true;
			tl->erase_sector_if_empty(si);
		}
	}
	rec = BodyRecord{};
	--m_body_count;
}

void SpaceBroadphase::update_body(uint32_t slot, const SpaceBounds &bounds, bool is_static, CollisionLayer layer, CollisionMask mask, bool is_kinematic) noexcept {
	update_body_impl(slot, bounds, is_static, layer, mask, is_kinematic, 0u);
}

void SpaceBroadphase::update_body_impl(
	uint32_t slot, const SpaceBounds &bounds, bool is_static, CollisionLayer layer,
	CollisionMask mask, bool is_kinematic, uint32_t gen) noexcept {
	if (!is_valid_finite_bounds(bounds)) { remove_body(slot); return; }
	if (m_static == nullptr || m_dynamic == nullptr) return;
	SpaceBounds cb = bounds;
	cb.center.canonicalize();
	const bool kin = !is_static && is_kinematic;
	if (slot >= m_records.size() && m_records.try_resize(static_cast<std::size_t>(slot) + 1u, BodyRecord{}) != ErrorCode::Ok) return;

	auto write_entry_meta = [&](ItemEntry &e) noexcept {
		e.bounds = cb; e.layer = layer; e.mask = mask; e.handle_generation = gen; e.is_kinematic = static_cast<uint8_t>(kin);
	};
	auto write_record_meta = [&](BodyRecord &r, const SectorKey &k, uint32_t li, bool ovf) noexcept {
		r.bounds = cb; r.sector_key = k; r.mask = mask; r.local_index = li; r.handle_generation = gen;
		r.layer = layer; r.in_use = 1u; r.is_static = static_cast<uint8_t>(is_static);
		r.is_kinematic = static_cast<uint8_t>(kin); r.in_overflow = static_cast<uint8_t>(ovf);
	};

	BodyRecord &rec = m_records[slot];
	TreeLayer *dst = is_static ? m_static : m_dynamic;
	if (rec.in_use != 0u && rec.is_static == static_cast<uint8_t>(is_static) && rec.is_kinematic == static_cast<uint8_t>(kin) &&
	    rec.layer == layer && rec.mask == mask && same_bounds(rec.bounds, cb)) {
		if (gen != 0u && rec.handle_generation != gen) {
			rec.handle_generation = gen;
			if (rec.in_overflow != 0u) dst->overflow[rec.local_index].handle_generation = gen;
			else if (const uint32_t si = dst->sector_map.find(rec.sector_key.sx, rec.sector_key.sy, rec.sector_key.sz); si != kInvalidIndex) {
				dst->sectors[si].entries[rec.local_index].handle_generation = gen;
			}
		}
		return;
	}

	const bool want_ovf = is_overflow_bounds(cb);
	const SectorKey key{cb.center.cx, cb.center.cy, cb.center.cz};
	if (rec.in_use != 0u && rec.is_static == static_cast<uint8_t>(is_static)) {
		if (rec.in_overflow != 0u && want_ovf) {
			write_entry_meta(dst->overflow[rec.local_index]);
			dst->overflow_dirty = true;
			write_record_meta(rec, key, rec.local_index, true);
			return;
		}
		if (rec.in_overflow == 0u && !want_ovf && rec.sector_key == key) {
			if (const uint32_t si = dst->sector_map.find(key.sx, key.sy, key.sz); si != kInvalidIndex) {
				Sector &sec = dst->sectors[si];
				ItemEntry &e = sec.entries[rec.local_index];
				const bool layer_changed = (e.layer != layer);
				write_entry_meta(e);
				if (rec.local_index < sec.local_bounds.size()) sec.local_bounds[rec.local_index] = to_padded_local_bounds(cb, sec.origin);
				sec.bounds.expand_to_include(cb);
				sec.bounds_dirty = true;
				sec.layer_bits_or |= layer_bit(layer);
				if (layer_changed) sec.layer_dirty = true;
				if (!sec.needs_rebuild) sec.needs_refit = true;
				if (!dst->tlas_needs_rebuild) dst->tlas_needs_refit = true;
				write_record_meta(rec, key, rec.local_index, false);
				return;
			}
		}
	}

	if (rec.in_use != 0u) remove_body(slot);
	ItemEntry entry{cb, mask, slot, gen, layer, static_cast<uint8_t>(kin)};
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
		if (sec.entries.try_push_back(entry) != ErrorCode::Ok) return;
		sec.bounds.expand_to_include(cb);
		sec.layer_bits_or |= layer_bit(layer);
		sec.needs_rebuild = sec.bounds_dirty = sec.layer_dirty = true;
		if (!dst->tlas_needs_rebuild) dst->tlas_needs_refit = true;
	}
	write_record_meta(m_records[slot], key, local_idx, want_ovf);
	++m_body_count;
}

void SpaceBroadphase::sync_from_body_store(const matter::BodyStore &bodies, std::span<const SpaceBounds> bounds) noexcept {
	const std::size_t count = std::min(bodies.size(), bounds.size());
	const auto mts = bodies.motion_types();
	const auto layers = bodies.layers();
	const auto masks = bodies.masks();
	for (std::size_t i = 0u; i < count; ++i) {
		const uint32_t slot = static_cast<uint32_t>(i);
		update_body_impl(slot, bounds[i], mts[i] == static_cast<uint8_t>(matter::MotionType::Static),
			layers[i], masks[i], mts[i] == static_cast<uint8_t>(matter::MotionType::Kinematic), bodies.handle_at_slot(slot).generation);
	}
	for (std::size_t i = count; i < m_records.size(); ++i) {
		if (m_records[i].in_use != 0u) remove_body(static_cast<uint32_t>(i));
	}
}

void SpaceBroadphase::flush_dirty() noexcept {
	if (m_static != nullptr && m_static->flush()) ++m_static_rebuild_count;
	if (m_dynamic != nullptr) (void)m_dynamic->flush();
}

void SpaceBroadphase::optimize() noexcept { flush_dirty(); }

void SpaceBroadphase::collect_pairs_for_slot(
	uint32_t slot_a, const matter::BodyStore &bodies, core::AlignedBuffer<BroadPhasePair> &out_pairs) const noexcept {
	if (slot_a >= m_records.size()) return;
	const BodyRecord &rec_a = m_records[slot_a];
	if (rec_a.in_use == 0u || rec_a.is_static != 0u) return;
	const SpaceBounds &ba = rec_a.bounds;
	const auto active_flags = bodies.active_flags();

	auto scan_layer = [&](const TreeLayer *tl, bool dynamic_target) noexcept {
		if (tl == nullptr) return;
		auto emit = [&](const ItemEntry &b) noexcept {
			if (dynamic_target && b.slot == slot_a) return;
			if (!layers_allow_pair(rec_a.layer, rec_a.mask, b.layer, b.mask)) return;
			const bool b_active = dynamic_target && (b.slot < active_flags.size() && active_flags[b.slot] != 0u);
			if (b_active && slot_a >= b.slot) return;
			(void)out_pairs.try_push_back(BroadPhasePair{b_active ? slot_a : std::min(slot_a, b.slot), b_active ? b.slot : std::max(slot_a, b.slot)});
		};
		if (tl->overflow_dirty || ((tl->overflow_layer_bits_or & rec_a.mask) != 0ull && bounds_overlap_conservative(tl->overflow_bounds, ba))) {
			for (const ItemEntry &b : tl->overflow) if (ba.overlaps(b.bounds)) emit(b);
		}
		tl->visit_sectors(rec_a.mask,
			[&](const SpaceBounds &b, double &, double &) noexcept { return bounds_overlap_conservative(b, ba); },
			[&](const Sector &sec, double, double) noexcept { tl->query_sector_aabb(sec, ba, emit); });
	};
	scan_layer(m_dynamic, true);
	scan_layer(m_static, false);
}

void SpaceBroadphase::find_overlapping_pairs(
	const matter::BodyStore &bodies, core::AlignedBuffer<BroadPhasePair> &out_pairs, substrate::JobScheduler *scheduler) noexcept {
	out_pairs.clear();
	flush_dirty();
	const auto active_slots = bodies.active_slots();
	if (active_slots.empty()) return;
	const uint32_t active_count = static_cast<uint32_t>(active_slots.size());
	core::AlignedBuffer<core::AlignedBuffer<BroadPhasePair>, BOIL_SIMD_ALIGN> chunks;
	if (scheduler != nullptr && active_count >= kParallelActiveThreshold &&
	    chunks.try_resize((active_count + kParallelGrainSize - 1u) / kParallelGrainSize) == ErrorCode::Ok) {
		scheduler->parallel_for(static_cast<uint32_t>(chunks.size()), 1u, [&](uint32_t begin, uint32_t end) {
			for (uint32_t c = begin; c < end; ++c) {
				const uint32_t lo = c * kParallelGrainSize, hi = std::min(lo + kParallelGrainSize, active_count);
				for (uint32_t i = lo; i < hi; ++i) collect_pairs_for_slot(active_slots[i], bodies, chunks[c]);
			}
		});
		std::size_t total = 0u;
		for (const auto &local : chunks) total += local.size();
		(void)out_pairs.try_reserve(total);
		for (const auto &local : chunks) for (const BroadPhasePair &p : local) (void)out_pairs.try_push_back(p);
	} else {
		for (uint32_t slot_a : active_slots) collect_pairs_for_slot(slot_a, bodies, out_pairs);
	}
	std::sort(out_pairs.begin(), out_pairs.end(), [](const BroadPhasePair &a, const BroadPhasePair &b) noexcept {
		return (a.slot_a != b.slot_a) ? (a.slot_a < b.slot_a) : (a.slot_b < b.slot_b);
	});
}

void SpaceBroadphase::query_aabb(const SpaceBounds &box, const QueryFilter &filter, void (*on_slot)(void *, uint32_t), void *user) const noexcept {
	if (on_slot == nullptr || !is_valid_finite_bounds(box) || filter.layer_mask == 0ull) return;
	if (filter.include_static && m_static != nullptr) m_static->query_aabb_cb(box, filter, on_slot, user);
	if ((filter.include_dynamic || filter.include_kinematic) && m_dynamic != nullptr) m_dynamic->query_aabb_cb(box, filter, on_slot, user);
}

void SpaceBroadphase::query_ray(const SpaceRay &ray, const QueryFilter &filter, void (*on_slot)(void *, uint32_t), void *user) const noexcept {
	if (on_slot == nullptr || filter.layer_mask == 0ull || ray.max_t < 0.0 || !ray.origin.is_finite()) return;
	const double dir_len_sq = ray.direction.length_sq();
	if (dir_len_sq <= 0.0 || !std::isfinite(dir_len_sq)) return;
	const double dir_len = std::sqrt(dir_len_sq);
	const SpaceRay unit_ray{ray.origin, ray.direction / dir_len, ray.max_t * dir_len};
	if (filter.include_static && m_static != nullptr) m_static->query_ray_cb(ray, unit_ray, filter, on_slot, user);
	if ((filter.include_dynamic || filter.include_kinematic) && m_dynamic != nullptr) m_dynamic->query_ray_cb(ray, unit_ray, filter, on_slot, user);
}

void SpaceBroadphase::query_sphere(const matter::SpacePos &center, double radius, const QueryFilter &filter, void (*on_slot)(void *, uint32_t), void *user) const noexcept {
	if (on_slot == nullptr || filter.layer_mask == 0ull || radius < 0.0 || !std::isfinite(radius) || !center.is_finite()) return;
	if (filter.include_static && m_static != nullptr) m_static->query_sphere_cb(center, radius, filter, on_slot, user);
	if ((filter.include_dynamic || filter.include_kinematic) && m_dynamic != nullptr) m_dynamic->query_sphere_cb(center, radius, filter, on_slot, user);
}

uint32_t SpaceBroadphase::dynamic_sector_count() const noexcept { return (m_dynamic != nullptr) ? static_cast<uint32_t>(m_dynamic->sectors.size()) : 0u; }
uint32_t SpaceBroadphase::static_sector_count() const noexcept { return (m_static != nullptr) ? static_cast<uint32_t>(m_static->sectors.size()) : 0u; }
uint32_t SpaceBroadphase::overflow_body_count() const noexcept {
	return static_cast<uint32_t>(((m_static != nullptr) ? m_static->overflow.size() : 0u) + ((m_dynamic != nullptr) ? m_dynamic->overflow.size() : 0u));
}

} // namespace boil::spatial

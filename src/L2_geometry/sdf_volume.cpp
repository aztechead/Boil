// Boil Physics Engine — Layer 2 Sparse Brick-Based Signed Distance Field Volume
// SPDX-License-Identifier: MIT

#include "L2_geometry/sdf_volume.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace boil::geom {

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kDirEps = 1.0e-30f;
constexpr float kMaxCoord = 1.0e6f;
constexpr int32_t kSubShapeBias = 1 << 20;
constexpr uint32_t kSubShapeMask = (1u << 21u) - 1u;

[[nodiscard]] BOIL_FORCE_INLINE uint64_t hash_brick(const BrickCoord &c) noexcept {
	uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(c.x)) * 0x9E3779B97F4A7C15ull;
	h ^= static_cast<uint64_t>(static_cast<uint32_t>(c.y)) * 0xBF58476D1CE4E5B9ull;
	h ^= static_cast<uint64_t>(static_cast<uint32_t>(c.z)) * 0x94D049BB133111EBull;
	h ^= h >> 30u; h *= 0xBF58476D1CE4E5B9ull;
	h ^= h >> 27u; h *= 0x94D049BB133111EBull;
	return h ^ (h >> 31u);
}

[[nodiscard]] BOIL_FORCE_INLINE bool in_coord_range(math::SimdVec3 p) noexcept {
	return p.is_finite() && std::abs(p.x()) <= kMaxCoord && std::abs(p.y()) <= kMaxCoord && std::abs(p.z()) <= kMaxCoord;
}
[[nodiscard]] BOIL_FORCE_INLINE int32_t floor_to_i32(float v) noexcept {
	return std::isfinite(v) ? static_cast<int32_t>(std::floor(std::clamp(v, -kMaxCoord, kMaxCoord))) : 0;
}
[[nodiscard]] BOIL_FORCE_INLINE bool point_in_bounds(math::SimdVec3 p, const LocalBounds &b) noexcept {
	return p.x() >= b.min.x() && p.x() <= b.max.x() && p.y() >= b.min.y() && p.y() <= b.max.y() && p.z() >= b.min.z() && p.z() <= b.max.z();
}

[[nodiscard]] BOIL_FORCE_INLINE float trilinear(
	float c000, float c100, float c010, float c110,
	float c001, float c101, float c011, float c111,
	float fx, float fy, float fz) noexcept {
	const float c00 = c000 + (c100 - c000) * fx;
	const float c10 = c010 + (c110 - c010) * fx;
	const float c01 = c001 + (c101 - c001) * fx;
	const float c11 = c011 + (c111 - c011) * fx;
	const float c0 = c00 + (c10 - c00) * fy;
	return c0 + ((c01 + (c11 - c01) * fy) - c0) * fz;
}

[[nodiscard]] BOIL_FORCE_INLINE float sdf_capsule(
	math::SimdVec3 p, math::SimdVec3 a, math::SimdVec3 ab, float inv_ab_len_sq, float radius) noexcept {
	const float t = (inv_ab_len_sq > 0.0f) ? std::clamp(math::SimdVec3::dot(p - a, ab) * inv_ab_len_sq, 0.0f, 1.0f) : 0.0f;
	return (p - math::SimdVec3::fma(ab, math::SimdVec3::splat(t), a)).length() - radius;
}

[[nodiscard]] BOIL_FORCE_INLINE float sdf_box(
	math::SimdVec3 p, math::SimdVec3 center, math::SimdVec3 half_extents) noexcept {
	const math::SimdVec3 q = (p - center).abs() - half_extents;
	return math::SimdVec3::max(q, math::SimdVec3::zero()).length() +
	       std::min(std::max(q.x(), std::max(q.y(), q.z())), 0.0f);
}

[[nodiscard]] bool intersect_ray_bounds(
	const Ray3f &ray, math::SimdVec3 inv_dir, const LocalBounds &bounds,
	float &out_t0, float &out_t1, float &out_raw_t1) noexcept {
	float t0 = 0.0f, t1 = kInf;
	const float ox[3] = {ray.origin.x(), ray.origin.y(), ray.origin.z()};
	const float d[3] = {ray.direction.x(), ray.direction.y(), ray.direction.z()};
	const float id[3] = {inv_dir.x(), inv_dir.y(), inv_dir.z()};
	const float bmin[3] = {bounds.min.x(), bounds.min.y(), bounds.min.z()};
	const float bmax[3] = {bounds.max.x(), bounds.max.y(), bounds.max.z()};
	for (uint32_t a = 0u; a < 3u; ++a) {
		if (std::abs(d[a]) <= kDirEps) {
			if (ox[a] < bmin[a] || ox[a] > bmax[a]) return false;
			continue;
		}
		float ta = (bmin[a] - ox[a]) * id[a], tb = (bmax[a] - ox[a]) * id[a];
		if (ta > tb) std::swap(ta, tb);
		t0 = std::max(t0, ta); t1 = std::min(t1, tb);
		if (t0 > t1) return false;
	}
	if (t0 > ray.max_t) return false;
	out_t0 = t0; out_raw_t1 = t1; out_t1 = std::min(t1, ray.max_t);
	return true;
}

} // namespace

SdfVolume::SdfVolume(SdfVolume &&other) noexcept { *this = std::move(other); }

SdfVolume &SdfVolume::operator=(SdfVolume &&other) noexcept {
	if (this != &other) {
		m_voxel_size = std::exchange(other.m_voxel_size, 0.0f);
		m_inv_voxel_size = std::exchange(other.m_inv_voxel_size, 0.0f);
		m_background_value = std::exchange(other.m_background_value, 1.0f);
		m_band = std::exchange(other.m_band, 0.0f);
		m_origin = other.m_origin;
		m_default_material = other.m_default_material;
		m_slots = std::move(other.m_slots);
		m_brick_pool = std::move(other.m_brick_pool);
		m_free_pool_indices = std::move(other.m_free_pool_indices);
		m_dirty_bricks = std::move(other.m_dirty_bricks);
		m_occupied_slots = std::exchange(other.m_occupied_slots, 0u);
		m_tombstone_slots = std::exchange(other.m_tombstone_slots, 0u);
		m_mixed_brick_count = std::exchange(other.m_mixed_brick_count, 0u);
		m_uniform_brick_count = std::exchange(other.m_uniform_brick_count, 0u);
		m_unloaded_brick_count = std::exchange(other.m_unloaded_brick_count, 0u);
		m_active_bounds = std::exchange(other.m_active_bounds, LocalBounds::empty());
		m_domain_bounds = std::exchange(other.m_domain_bounds, LocalBounds::empty());
		m_active_bounds_dirty = std::exchange(other.m_active_bounds_dirty, false);
		m_has_domain_bounds = std::exchange(other.m_has_domain_bounds, false);
		m_needs_full_dirty_resync = std::exchange(other.m_needs_full_dirty_resync, false);
		m_oom_inject = std::exchange(other.m_oom_inject, 0u);
		m_revision.store(other.m_revision.exchange(0u, std::memory_order_relaxed), std::memory_order_relaxed);
	}
	return *this;
}

Result<void> SdfVolume::init(
	float voxel_size, float background_value, math::SimdVec3 origin, MaterialId default_material) noexcept {
	if (!std::isfinite(voxel_size) || voxel_size <= 0.0f ||
	    !std::isfinite(background_value) || std::abs(background_value) <= 1.0e-7f || !origin.is_finite()) {
		return ErrorCode::InvalidArgument;
	}
	release();
	m_voxel_size = voxel_size; m_inv_voxel_size = 1.0f / voxel_size;
	m_background_value = background_value; m_band = std::abs(background_value);
	m_origin = origin; m_default_material = default_material;
	m_revision.store(1u, std::memory_order_release);
	return Result<void>::success();
}
Result<SdfVolume> SdfVolume::create(
	float voxel_size, float background_value, math::SimdVec3 origin, MaterialId default_material) noexcept {
	SdfVolume vol;
	if (const Result<void> res = vol.init(voxel_size, background_value, origin, default_material); !res) return res.error();
	return vol;
}
void SdfVolume::release() noexcept {
	m_voxel_size = m_inv_voxel_size = m_band = 0.0f; m_background_value = 1.0f;
	m_slots.release(); m_brick_pool.release(); m_free_pool_indices.release(); m_dirty_bricks.release();
	m_occupied_slots = m_tombstone_slots = m_mixed_brick_count = m_uniform_brick_count = m_unloaded_brick_count = 0u;
	m_active_bounds = m_domain_bounds = LocalBounds::empty();
	m_active_bounds_dirty = m_has_domain_bounds = m_needs_full_dirty_resync = false; m_oom_inject = 0u;
	m_revision.store(0u, std::memory_order_release);
}
void SdfVolume::set_domain_bounds(const LocalBounds &bounds) noexcept {
	if (bounds.is_valid() && bounds.min.is_finite() && bounds.max.is_finite()) {
		m_domain_bounds = bounds; m_has_domain_bounds = true;
	} else { clear_domain_bounds(); }
}

int64_t SdfVolume::find_slot(const BrickCoord &coord) const noexcept {
	const size_t cap = m_slots.size();
	if (cap == 0u || m_occupied_slots == 0u) return -1;
	const size_t mask = cap - 1u;
	for (size_t probe = 0u, idx = static_cast<size_t>(hash_brick(coord)) & mask; probe < cap; ++probe, idx = (idx + 1u) & mask) {
		const HashSlot &slot = m_slots[idx];
		if (slot.slot_state == kSlotEmpty) return -1;
		if (slot.slot_state == kSlotOccupied && slot.coord == coord) return static_cast<int64_t>(idx);
	}
	return -1;
}

bool SdfVolume::ensure_table_capacity(size_t extra) noexcept {
	const size_t cap = m_slots.size();
	if (cap > 0u && (m_occupied_slots + m_tombstone_slots + extra) * 5u <= cap * 3u) return true;
	size_t new_cap = (cap == 0u) ? 64u : cap;
	while ((m_occupied_slots + extra) * 5u > new_cap * 3u) new_cap *= 2u;

	core::AlignedBuffer<HashSlot> new_slots;
	if (new_slots.try_resize(new_cap) != ErrorCode::Ok) return false;
	const size_t mask = new_cap - 1u;
	for (size_t i = 0u; i < cap; ++i) {
		if (m_slots[i].slot_state != kSlotOccupied) continue;
		size_t idx = static_cast<size_t>(hash_brick(m_slots[i].coord)) & mask;
		while (new_slots[idx].slot_state == kSlotOccupied) idx = (idx + 1u) & mask;
		new_slots[idx] = m_slots[i];
	}
	m_slots = std::move(new_slots);
	m_tombstone_slots = 0u;
	return true;
}

int64_t SdfVolume::find_or_insert_slot(const BrickCoord &coord, bool &out_inserted) noexcept {
	out_inserted = false;
	if (const int64_t existing = find_slot(coord); existing >= 0) return existing;
	if (m_oom_inject == 1u || !ensure_table_capacity(1u)) return -1;
	const size_t cap = m_slots.size(), mask = cap - 1u;
	size_t idx = static_cast<size_t>(hash_brick(coord)) & mask;
	int64_t first_tomb = -1;
	for (size_t probe = 0u; probe < cap; ++probe) {
		const HashSlot &slot = m_slots[idx];
		if (slot.slot_state == kSlotEmpty) {
			const size_t target = (first_tomb >= 0) ? static_cast<size_t>(first_tomb) : idx;
			if (first_tomb >= 0) --m_tombstone_slots;
			HashSlot &dst = m_slots[target];
			dst = HashSlot{};
			dst.coord = coord;
			dst.slot_state = kSlotOccupied;
			dst.occupancy = background_state();
			dst.min_val = dst.max_val = uniform_distance_for(dst.occupancy);
			++m_occupied_slots;
			out_inserted = true;
			return static_cast<int64_t>(target);
		}
		if (slot.slot_state == kSlotTombstone && first_tomb < 0) first_tomb = static_cast<int64_t>(idx);
		idx = (idx + 1u) & mask;
	}
	return -1;
}

uint32_t SdfVolume::allocate_brick_data(float fill_value) noexcept {
	if (m_oom_inject == 2u) return kInvalidIndex;
	uint32_t idx = kInvalidIndex;
	if (!m_free_pool_indices.empty()) {
		idx = m_free_pool_indices.back();
		m_free_pool_indices.pop_back();
	} else {
		if (m_brick_pool.try_resize(m_brick_pool.size() + 1u) != ErrorCode::Ok) return kInvalidIndex;
		idx = static_cast<uint32_t>(m_brick_pool.size() - 1u);
	}
	float *dst = m_brick_pool[idx].values;
	const math::SimdVec4 fill4 = math::SimdVec4::splat(fill_value);
	for (uint32_t i = 0u; i < kBrickVoxels; i += 4u) fill4.store4(dst + i);
	return idx;
}

void SdfVolume::free_brick_data(uint32_t pool_index) noexcept {
	if (pool_index != kInvalidIndex) (void)m_free_pool_indices.try_push_back(pool_index);
}

void SdfVolume::release_slot_payload(HashSlot &slot) noexcept {
	if (slot.occupancy == OccupancyState::Mixed) {
		free_brick_data(slot.pool_index);
		slot.pool_index = kInvalidIndex;
		--m_mixed_brick_count;
	} else if (slot.occupancy == OccupancyState::Unloaded) {
		--m_unloaded_brick_count;
	} else if (slot.occupancy != background_state()) {
		--m_uniform_brick_count;
	}
}

void SdfVolume::erase_slot(int64_t slot_idx) noexcept {
	HashSlot &slot = m_slots[static_cast<size_t>(slot_idx)];
	if (slot.slot_state != kSlotOccupied) return;
	release_slot_payload(slot);
	slot = HashSlot{};
	slot.slot_state = kSlotTombstone;
	--m_occupied_slots;
	++m_tombstone_slots;
	m_active_bounds_dirty = true;
}

bool SdfVolume::commit_uniform_brick(const BrickCoord &coord, int64_t existing, OccupancyState state) noexcept {
	if (state == background_state()) {
		if (existing >= 0) erase_slot(existing);
		record_dirty(coord, nullptr);
		return true;
	}
	bool inserted = false;
	const int64_t sidx = find_or_insert_slot(coord, inserted);
	if (sidx < 0) return false;
	HashSlot &slot = m_slots[static_cast<size_t>(sidx)];
	if (!inserted) release_slot_payload(slot);
	slot.pool_index = kInvalidIndex;
	slot.occupancy = state;
	if (state == OccupancyState::Unloaded) {
		slot.min_val = m_band; slot.max_val = -m_band;
		++m_unloaded_brick_count;
	} else {
		slot.min_val = slot.max_val = uniform_distance_for(state);
		++m_uniform_brick_count;
	}
	if (!m_active_bounds_dirty) expand_active_bounds(coord);
	record_dirty(coord, &slot);
	return true;
}

void SdfVolume::record_dirty(const BrickCoord &coord, HashSlot *slot_or_null) noexcept {
	if (slot_or_null != nullptr) {
		if (m_needs_full_dirty_resync || slot_or_null->dirty != 0u) return;
		slot_or_null->dirty = 1u;
	}
	(void)m_dirty_bricks.try_push_back(coord);
}

void SdfVolume::expand_active_bounds(const BrickCoord &coord) noexcept { m_active_bounds.expand(brick_bounds(coord)); }

void SdfVolume::recompute_active_bounds() noexcept {
	LocalBounds b = LocalBounds::empty();
	for (size_t i = 0u; i < m_slots.size(); ++i) {
		if (m_slots[i].slot_state == kSlotOccupied) b.expand(brick_bounds(m_slots[i].coord));
	}
	m_active_bounds = b;
	m_active_bounds_dirty = false;
}

BrickCoord SdfVolume::world_to_brick(math::SimdVec3 world_pos) const noexcept {
	const math::SimdVec3 rel = (world_pos - m_origin) * m_inv_voxel_size;
	return BrickCoord{floor_div8(floor_to_i32(rel.x())), floor_div8(floor_to_i32(rel.y())), floor_div8(floor_to_i32(rel.z()))};
}

LocalBounds SdfVolume::brick_bounds(const BrickCoord &coord) const noexcept {
	const float bw = static_cast<float>(kBrickSize) * m_voxel_size;
	const math::SimdVec3 bmin = math::SimdVec3::fma(
		math::SimdVec3(static_cast<float>(coord.x), static_cast<float>(coord.y), static_cast<float>(coord.z)),
		math::SimdVec3::splat(bw), m_origin);
	return LocalBounds{bmin, bmin + math::SimdVec3::splat(bw)};
}

SubShapeId SdfVolume::encode_brick_sub_shape_id(const BrickCoord &coord) noexcept {
	SubShapeIdBuilder b;
	(void)b.push(static_cast<uint32_t>(coord.x + kSubShapeBias) & kSubShapeMask, 21u);
	(void)b.push(static_cast<uint32_t>(coord.y + kSubShapeBias) & kSubShapeMask, 21u);
	(void)b.push(static_cast<uint32_t>(coord.z + kSubShapeBias) & kSubShapeMask, 21u);
	return b.finish();
}

bool SdfVolume::decode_brick_sub_shape_id(SubShapeId id, BrickCoord &out_coord) noexcept {
	if (id.is_empty()) return false;
	SubShapeIdReader r{id.bits};
	out_coord.x = static_cast<int32_t>(r.pop(21u)) - kSubShapeBias;
	out_coord.y = static_cast<int32_t>(r.pop(21u)) - kSubShapeBias;
	out_coord.z = static_cast<int32_t>(r.pop(21u)) - kSubShapeBias;
	return true;
}

OccupancyState SdfVolume::brick_state(const BrickCoord &coord) const noexcept {
	const int64_t idx = find_slot(coord);
	return (idx < 0) ? background_state() : m_slots[static_cast<size_t>(idx)].occupancy;
}

OccupancyState SdfVolume::brick_state_at_point(math::SimdVec3 world_pos) const noexcept {
	if (!is_initialized() || !in_coord_range(world_pos)) return OccupancyState::Empty;
	if (m_has_domain_bounds && !point_in_bounds(world_pos, m_domain_bounds)) return OccupancyState::Empty;
	return brick_state(world_to_brick(world_pos));
}

Result<void> SdfVolume::set_brick_state(const BrickCoord &coord, OccupancyState state) noexcept {
	if (!is_initialized()) return ErrorCode::InvalidState;
	const int64_t existing = find_slot(coord);
	const OccupancyState cur = (existing >= 0) ? m_slots[static_cast<size_t>(existing)].occupancy : background_state();
	if (cur == state) return Result<void>::success();

	if (state != OccupancyState::Mixed) {
		if (!commit_uniform_brick(coord, existing, state)) return ErrorCode::OutOfMemory;
		if (m_active_bounds_dirty) recompute_active_bounds();
		(void)m_revision.fetch_add(1u, std::memory_order_release);
		return Result<void>::success();
	}

	bool inserted = false;
	const int64_t sidx = find_or_insert_slot(coord, inserted);
	if (sidx < 0) return ErrorCode::OutOfMemory;
	const float fill = uniform_distance_for(background_state());
	const uint32_t pool_idx = allocate_brick_data(fill);
	if (pool_idx == kInvalidIndex) {
		if (inserted) { erase_slot(sidx); if (m_active_bounds_dirty) recompute_active_bounds(); }
		return ErrorCode::OutOfMemory;
	}
	HashSlot &slot = m_slots[static_cast<size_t>(sidx)];
	if (!inserted) release_slot_payload(slot);
	slot.pool_index = pool_idx;
	slot.occupancy = OccupancyState::Mixed;
	slot.min_val = slot.max_val = fill;
	++m_mixed_brick_count;
	if (!m_active_bounds_dirty) expand_active_bounds(coord);
	record_dirty(coord, &slot);
	(void)m_revision.fetch_add(1u, std::memory_order_release);
	return Result<void>::success();
}

template <bool IsSubtract, typename SdfFn>
double SdfVolume::apply_csg_op(const LocalBounds &primitive_bounds, SdfFn &&eval_sdf) noexcept {
	if (!is_initialized() || !primitive_bounds.is_valid()) return 0.0;
	const math::SimdVec3 pad = math::SimdVec3::splat(m_band + m_voxel_size);
	const BrickCoord bmin = world_to_brick(primitive_bounds.min - pad);
	const BrickCoord bmax = world_to_brick(primitive_bounds.max + pad);
	const OccupancyState bg = background_state();
	const OccupancyState target_uniform = IsSubtract ? OccupancyState::Empty : OccupancyState::Solid;
	const float bw = static_cast<float>(kBrickSize) * m_voxel_size;
	const float brick_half_diag = 0.5f * std::sqrt(3.0f) * bw;
	const double h_d = static_cast<double>(m_voxel_size);
	const double voxel_vol = h_d * h_d * h_d;
	const float band = m_band;

	double volume_delta = 0.0;
	bool any_changed = false;

	for (int32_t bz = bmin.z; bz <= bmax.z; ++bz) {
		for (int32_t by = bmin.y; by <= bmax.y; ++by) {
			for (int32_t bx = bmin.x; bx <= bmax.x; ++bx) {
				const BrickCoord coord{bx, by, bz};
				const math::SimdVec3 b_origin = math::SimdVec3::fma(
					math::SimdVec3(static_cast<float>(bx), static_cast<float>(by), static_cast<float>(bz)),
					math::SimdVec3::splat(bw), m_origin);
				const float d_center = eval_sdf(b_origin + math::SimdVec3::splat(0.5f * bw));
				if (d_center - brick_half_diag > band) continue;

				const int64_t existing = find_slot(coord);
				const OccupancyState old_state = (existing >= 0) ? m_slots[static_cast<size_t>(existing)].occupancy : bg;
				if (old_state == OccupancyState::Unloaded || old_state == target_uniform) continue;

				// Whole brick strictly inside tool: collapse directly to uniform with zero voxel allocation.
				if (d_center + brick_half_diag <= -band) {
					double changed_voxels = static_cast<double>(kBrickVoxels);
					if (old_state == OccupancyState::Mixed) {
						const float *vals = m_brick_pool[m_slots[static_cast<size_t>(existing)].pool_index].values;
						double old_solid = 0.0;
						for (uint32_t i = 0u; i < kBrickVoxels; ++i) old_solid += static_cast<double>(solid_fraction(vals[i]));
						changed_voxels = IsSubtract ? old_solid : (static_cast<double>(kBrickVoxels) - old_solid);
					}
					if (commit_uniform_brick(coord, existing, target_uniform)) {
						volume_delta += changed_voxels * voxel_vol;
						any_changed = true;
					}
					continue;
				}

				const bool temp_buf = (old_state != OccupancyState::Mixed);
				const float old_fill = temp_buf ? uniform_distance_for(old_state) : 0.0f;
				alignas(BOIL_SIMD_ALIGN) float scratch[kBrickVoxels];
				float *vals = temp_buf ? scratch : m_brick_pool[m_slots[static_cast<size_t>(existing)].pool_index].values;

				float new_min = kInf, new_max = -kInf;
				bool changed = false;
				double brick_delta = 0.0;
				for (int32_t lz = 0; lz < kBrickSize; ++lz) {
					const float pz = b_origin.z() + (static_cast<float>(lz) + 0.5f) * m_voxel_size;
					for (int32_t ly = 0; ly < kBrickSize; ++ly) {
						const float py = b_origin.y() + (static_cast<float>(ly) + 0.5f) * m_voxel_size;
						for (int32_t lx = 0; lx < kBrickSize; ++lx) {
							const float px = b_origin.x() + (static_cast<float>(lx) + 0.5f) * m_voxel_size;
							const uint32_t vi = voxel_index(lx, ly, lz);
							const float old_d = temp_buf ? old_fill : vals[vi];
							const float d_tool = eval_sdf(math::SimdVec3(px, py, pz));
							const float new_d = std::clamp(IsSubtract ? std::max(old_d, -d_tool) : std::min(old_d, d_tool), -band, band);
							vals[vi] = new_d;
							new_min = std::min(new_min, new_d);
							new_max = std::max(new_max, new_d);
							if (new_d != old_d) {
								changed = true;
								const double fo = static_cast<double>(solid_fraction(old_d));
								const double fn = static_cast<double>(solid_fraction(new_d));
								brick_delta += IsSubtract ? (fo - fn) : (fn - fo);
							}
						}
					}
				}
				if (!changed) continue;
				if (new_min >= band || new_max <= -band) {
					if (commit_uniform_brick(coord, existing, (new_max <= -band) ? OccupancyState::Solid : OccupancyState::Empty)) {
						volume_delta += brick_delta * voxel_vol; any_changed = true;
					}
					continue;
				}
				if (temp_buf) {
					bool inserted = false;
					const int64_t sidx = find_or_insert_slot(coord, inserted);
					if (sidx < 0) continue;
					const uint32_t pool_idx = allocate_brick_data(old_fill);
					if (pool_idx == kInvalidIndex) { if (inserted) erase_slot(sidx); continue; }
					float *dst = m_brick_pool[pool_idx].values;
					for (uint32_t i = 0u; i < kBrickVoxels; i += 4u) math::SimdVec4::load4(scratch + i).store4(dst + i);
					HashSlot &slot = m_slots[static_cast<size_t>(sidx)];
					if (!inserted) release_slot_payload(slot);
					slot.pool_index = pool_idx; slot.occupancy = OccupancyState::Mixed;
					slot.min_val = new_min; slot.max_val = new_max; ++m_mixed_brick_count;
					if (!m_active_bounds_dirty) expand_active_bounds(coord);
					record_dirty(coord, &slot); volume_delta += brick_delta * voxel_vol; any_changed = true;
				} else {
					HashSlot &slot = m_slots[static_cast<size_t>(existing)];
					slot.min_val = new_min; slot.max_val = new_max;
					record_dirty(coord, &slot); volume_delta += brick_delta * voxel_vol; any_changed = true;
				}
			}
		}
	}

	if (any_changed) {
		if (m_active_bounds_dirty) recompute_active_bounds();
		(void)m_revision.fetch_add(1u, std::memory_order_release);
	}
	return volume_delta;
}

double SdfVolume::csg_union_sphere(math::SimdVec3 center, float radius) noexcept {
	if (!center.is_finite() || !std::isfinite(radius) || radius <= 0.0f) return 0.0;
	const math::SimdVec3 r = math::SimdVec3::splat(radius);
	return apply_csg_op<false>(LocalBounds{center - r, center + r},
		[center, radius](math::SimdVec3 p) noexcept { return (p - center).length() - radius; });
}

double SdfVolume::csg_subtract_sphere(math::SimdVec3 center, float radius) noexcept {
	if (!center.is_finite() || !std::isfinite(radius) || radius <= 0.0f) return 0.0;
	const math::SimdVec3 r = math::SimdVec3::splat(radius);
	return apply_csg_op<true>(LocalBounds{center - r, center + r},
		[center, radius](math::SimdVec3 p) noexcept { return (p - center).length() - radius; });
}

double SdfVolume::csg_subtract_capsule(math::SimdVec3 a, math::SimdVec3 b, float radius) noexcept {
	if (!a.is_finite() || !b.is_finite() || !std::isfinite(radius) || radius <= 0.0f) return 0.0;
	const math::SimdVec3 ab = b - a;
	const float ab_lsq = ab.length_sq();
	const float inv_ab_lsq = (ab_lsq > 1.0e-12f) ? (1.0f / ab_lsq) : 0.0f;
	const math::SimdVec3 r = math::SimdVec3::splat(radius);
	return apply_csg_op<true>(LocalBounds{math::SimdVec3::min(a, b) - r, math::SimdVec3::max(a, b) + r},
		[a, ab, inv_ab_lsq, radius](math::SimdVec3 p) noexcept { return sdf_capsule(p, a, ab, inv_ab_lsq, radius); });
}

double SdfVolume::csg_union_box(math::SimdVec3 center, math::SimdVec3 half_extents) noexcept {
	if (!center.is_finite() || !half_extents.is_finite() ||
	    half_extents.x() <= 0.0f || half_extents.y() <= 0.0f || half_extents.z() <= 0.0f) return 0.0;
	return apply_csg_op<false>(LocalBounds{center - half_extents, center + half_extents},
		[center, half_extents](math::SimdVec3 p) noexcept { return sdf_box(p, center, half_extents); });
}

double SdfVolume::csg_subtract_box(math::SimdVec3 center, math::SimdVec3 half_extents) noexcept {
	if (!center.is_finite() || !half_extents.is_finite() ||
	    half_extents.x() <= 0.0f || half_extents.y() <= 0.0f || half_extents.z() <= 0.0f) return 0.0;
	return apply_csg_op<true>(LocalBounds{center - half_extents, center + half_extents},
		[center, half_extents](math::SimdVec3 p) noexcept { return sdf_box(p, center, half_extents); });
}

float SdfVolume::read_voxel(int32_t vx, int32_t vy, int32_t vz, bool &io_valid) const noexcept {
	const BrickCoord bc{floor_div8(vx), floor_div8(vy), floor_div8(vz)};
	const int64_t idx = find_slot(bc);
	if (idx < 0) return uniform_distance_for(background_state());
	const HashSlot &slot = m_slots[static_cast<size_t>(idx)];
	if (slot.occupancy == OccupancyState::Unloaded) { io_valid = false; return m_background_value; }
	if (slot.occupancy != OccupancyState::Mixed) return uniform_distance_for(slot.occupancy);
	return m_brick_pool[slot.pool_index].values[voxel_index(
		vx - (bc.x << kBrickShift), vy - (bc.y << kBrickShift), vz - (bc.z << kBrickShift))];
}

float SdfVolume::sample_distance_in_brick(
	const HashSlot &slot, int32_t lx, int32_t ly, int32_t lz, float fx, float fy, float fz) const noexcept {
	const float *v = m_brick_pool[slot.pool_index].values;
	const uint32_t i = voxel_index(lx, ly, lz);
	return trilinear(v[i], v[i + 1u], v[i + 8u], v[i + 9u], v[i + 64u], v[i + 65u], v[i + 72u], v[i + 73u], fx, fy, fz);
}

float SdfVolume::sample_distance(math::SimdVec3 p, bool *out_valid) const noexcept {
	bool valid = true;
	if (!is_initialized() || !in_coord_range(p)) {
		if (out_valid != nullptr) *out_valid = false;
		return m_has_domain_bounds ? m_band : m_background_value;
	}
	if (m_has_domain_bounds && !point_in_bounds(p, m_domain_bounds)) {
		if (out_valid != nullptr) *out_valid = true;
		return std::max((p - math::SimdVec3::clamp(p, m_domain_bounds.min, m_domain_bounds.max)).length(), 1.0e-4f);
	}
	const math::SimdVec3 u = (p - m_origin) * m_inv_voxel_size - math::SimdVec3::splat(0.5f);
	if (!in_coord_range(u)) {
		if (out_valid != nullptr) *out_valid = false;
		return m_has_domain_bounds ? m_band : m_background_value;
	}
	const int32_t vx = floor_to_i32(u.x()), vy = floor_to_i32(u.y()), vz = floor_to_i32(u.z());
	const float fx = u.x() - static_cast<float>(vx);
	const float fy = u.y() - static_cast<float>(vy);
	const float fz = u.z() - static_cast<float>(vz);
	const BrickCoord bc{floor_div8(vx), floor_div8(vy), floor_div8(vz)};
	const int32_t lx = vx - (bc.x << kBrickShift), ly = vy - (bc.y << kBrickShift), lz = vz - (bc.z << kBrickShift);

	if (lx < 7 && ly < 7 && lz < 7) {
		const int64_t sidx = find_slot(bc);
		if (sidx < 0) { if (out_valid) *out_valid = true; return uniform_distance_for(background_state()); }
		const HashSlot &slot = m_slots[static_cast<size_t>(sidx)];
		if (slot.occupancy == OccupancyState::Unloaded) { if (out_valid) *out_valid = false; return m_background_value; }
		if (out_valid) *out_valid = true;
		return (slot.occupancy == OccupancyState::Mixed)
			? sample_distance_in_brick(slot, lx, ly, lz, fx, fy, fz)
			: uniform_distance_for(slot.occupancy);
	}

	const float d = trilinear(
		read_voxel(vx, vy, vz, valid), read_voxel(vx + 1, vy, vz, valid),
		read_voxel(vx, vy + 1, vz, valid), read_voxel(vx + 1, vy + 1, vz, valid),
		read_voxel(vx, vy, vz + 1, valid), read_voxel(vx + 1, vy, vz + 1, valid),
		read_voxel(vx, vy + 1, vz + 1, valid), read_voxel(vx + 1, vy + 1, vz + 1, valid), fx, fy, fz);
	if (out_valid) *out_valid = valid;
	return d;
}

math::SimdVec3 SdfVolume::compute_gradient_normal(math::SimdVec3 p) const noexcept {
	const float e = 0.5f * m_voxel_size;
	const float gx = sample_distance(p + math::SimdVec3(e, 0.0f, 0.0f)) - sample_distance(p - math::SimdVec3(e, 0.0f, 0.0f));
	const float gy = sample_distance(p + math::SimdVec3(0.0f, e, 0.0f)) - sample_distance(p - math::SimdVec3(0.0f, e, 0.0f));
	const float gz = sample_distance(p + math::SimdVec3(0.0f, 0.0f, e)) - sample_distance(p - math::SimdVec3(0.0f, 0.0f, e));
	const math::SimdVec3 g(gx, gy, gz);
	const float l2 = g.length_sq();
	return (l2 >= 1.0e-10f) ? (g / std::sqrt(l2)) : math::SimdVec3::zero();
}

SdfSample SdfVolume::sample_sdf(math::SimdVec3 p) const noexcept {
	SdfSample out{};
	if (!is_initialized() || !in_coord_range(p)) { out.valid = false; out.normal = math::SimdVec3::zero(); return out; }
	bool valid = true;
	out.distance = sample_distance(p, &valid);
	if (m_has_domain_bounds && !point_in_bounds(p, m_domain_bounds)) {
		out.state = OccupancyState::Empty; out.valid = valid;
		out.normal = (p - math::SimdVec3::clamp(p, m_domain_bounds.min, m_domain_bounds.max)).normalized_or(math::SimdVec3::zero());
		return out;
	}
	out.state = brick_state_at_point(p);
	out.valid = valid && (out.state != OccupancyState::Unloaded);
	out.normal = out.valid ? compute_gradient_normal(p) : math::SimdVec3::zero();
	return out;
}

RayHit SdfVolume::ray_cast(const Ray3f &ray) const noexcept {
	RayHit hit{};
	if (!is_initialized() || !in_coord_range(ray.origin) || !ray.direction.is_finite() || ray.max_t < 0.0f) return hit;
	const float dir_len = ray.direction.length();
	if (dir_len <= 1.0e-12f) return hit;
	const math::SimdVec3 dir = ray.direction / dir_len;
	const float max_t = ray.max_t * dir_len, inv_dir_len = 1.0f / dir_len;

	const math::SimdVec3 inv_dir(
		(std::abs(dir.x()) > kDirEps) ? (1.0f / dir.x()) : 0.0f,
		(std::abs(dir.y()) > kDirEps) ? (1.0f / dir.y()) : 0.0f,
		(std::abs(dir.z()) > kDirEps) ? (1.0f / dir.z()) : 0.0f);
	const bool solid_bg = (m_background_value < 0.0f);
	float dom_enter = 0.0f, dom_exit = max_t, dom_raw_exit = kInf;
	if (m_has_domain_bounds && !intersect_ray_bounds(Ray3f{ray.origin, dir, max_t}, inv_dir, m_domain_bounds, dom_enter, dom_exit, dom_raw_exit)) return hit;
	auto dom_normal = [&](float t_h) noexcept -> math::SimdVec3 {
		const math::SimdVec3 hp = math::SimdVec3::fma(dir, math::SimdVec3::splat(t_h), ray.origin);
		const float d[6] = {std::abs(hp.x() - m_domain_bounds.min.x()), std::abs(m_domain_bounds.max.x() - hp.x()),
		                    std::abs(hp.y() - m_domain_bounds.min.y()), std::abs(m_domain_bounds.max.y() - hp.y()),
		                    std::abs(hp.z() - m_domain_bounds.min.z()), std::abs(m_domain_bounds.max.z() - hp.z())};
		static constexpr float kN[6][3] = {{-1.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, -1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, -1.0f}, {0.0f, 0.0f, 1.0f}};
		int bi = 0; for (int i = 1; i < 6; ++i) if (d[i] < d[bi]) bi = i;
		return math::SimdVec3(kN[bi][0], kN[bi][1], kN[bi][2]);
	};
	auto hit_dom = [&](float th) noexcept {
		return RayHit{true, th * inv_dir_len, dom_normal(th), encode_brick_sub_shape_id(world_to_brick(math::SimdVec3::fma(dir, math::SimdVec3::splat(th), ray.origin))), m_default_material};
	};
	if (!m_active_bounds.is_valid()) return solid_bg ? hit_dom(m_has_domain_bounds ? dom_enter : 0.0f) : hit;
	bool start_valid = true;
	if (sample_distance(ray.origin, &start_valid) <= 0.0f && start_valid) {
		const math::SimdVec3 gn = compute_gradient_normal(ray.origin);
		return RayHit{true, 0.0f, gn.is_near_zero() ? -dir : gn, encode_brick_sub_shape_id(world_to_brick(ray.origin)), m_default_material};
	}
	float t_enter = 0.0f, t_exit = 0.0f, t_raw_exit = 0.0f;
	if (!intersect_ray_bounds(Ray3f{ray.origin, dir, max_t}, inv_dir, m_active_bounds, t_enter, t_exit, t_raw_exit)) {
		return (solid_bg && m_has_domain_bounds) ? hit_dom(dom_enter) : hit;
	}
	if (m_has_domain_bounds) {
		if (solid_bg && dom_enter < t_enter - 1.0e-4f * m_voxel_size) return hit_dom(dom_enter);
		t_enter = std::max(t_enter, dom_enter); t_exit = std::min(t_exit, dom_exit);
		if (t_enter > t_exit) return hit;
	}

	const float bw = static_cast<float>(kBrickSize) * m_voxel_size;
	const BrickCoord min_bc = world_to_brick(m_active_bounds.min + math::SimdVec3::splat(1.0e-5f * m_voxel_size));
	const BrickCoord max_bc = world_to_brick(m_active_bounds.max - math::SimdVec3::splat(1.0e-5f * m_voxel_size));
	BrickCoord bc = world_to_brick(math::SimdVec3::fma(dir, math::SimdVec3::splat(t_enter), ray.origin));
	bc.x = std::clamp(bc.x, min_bc.x, max_bc.x);
	bc.y = std::clamp(bc.y, min_bc.y, max_bc.y);
	bc.z = std::clamp(bc.z, min_bc.z, max_bc.z);

	const int32_t sx = (std::abs(dir.x()) <= kDirEps) ? 0 : (dir.x() > 0.0f ? 1 : -1);
	const int32_t sy = (std::abs(dir.y()) <= kDirEps) ? 0 : (dir.y() > 0.0f ? 1 : -1);
	const int32_t sz = (std::abs(dir.z()) <= kDirEps) ? 0 : (dir.z() > 0.0f ? 1 : -1);
	auto next_t = [&](int32_t c, int32_t s, float o, float id, float oa) noexcept {
		return (s == 0) ? kInf : ((oa + static_cast<float>(c + (s > 0 ? 1 : 0)) * bw - o) * id);
	};
	float tmx = next_t(bc.x, sx, ray.origin.x(), inv_dir.x(), m_origin.x());
	float tmy = next_t(bc.y, sy, ray.origin.y(), inv_dir.y(), m_origin.y());
	float tmz = next_t(bc.z, sz, ray.origin.z(), inv_dir.z(), m_origin.z());
	const float tdx = (sx != 0) ? (static_cast<float>(sx) * bw * inv_dir.x()) : kInf;
	const float tdy = (sy != 0) ? (static_cast<float>(sy) * bw * inv_dir.y()) : kInf;
	const float tdz = (sz != 0) ? (static_cast<float>(sz) * bw * inv_dir.z()) : kInf;

	float t_curr = t_enter;
	math::SimdVec3 last_n = -dir;
	const int32_t max_steps = (max_bc.x - min_bc.x + 1) + (max_bc.y - min_bc.y + 1) + (max_bc.z - min_bc.z + 1) + 4;
	const float min_step = 0.25f * m_voxel_size, max_step = 0.5f * m_voxel_size;

	for (int32_t step = 0; step < max_steps && t_curr <= t_exit; ++step) {
		const float t_next = std::min(std::min(tmx, std::min(tmy, tmz)), t_exit);
		const int64_t sidx = find_slot(bc);
		const OccupancyState st = (sidx >= 0) ? m_slots[static_cast<size_t>(sidx)].occupancy : background_state();
		if (st == OccupancyState::Solid) {
			return RayHit{true, t_curr * inv_dir_len, last_n, encode_brick_sub_shape_id(bc), m_default_material};
		}
		if (st == OccupancyState::Mixed && m_slots[static_cast<size_t>(sidx)].min_val <= 0.0f) {
			float t = t_curr, prev_t = t_curr, prev_d = 1.0f;
			bool prev_valid = false;
			while (t <= t_next) {
				bool valid = true;
				const float d = sample_distance(math::SimdVec3::fma(dir, math::SimdVec3::splat(t), ray.origin), &valid);
				if (valid && d <= 0.0f) {
					float lo = prev_valid ? prev_t : t, hi = t;
					if (prev_valid && prev_d > 0.0f) {
						for (uint32_t it = 0u; it < 8u; ++it) {
							const float mid = 0.5f * (lo + hi);
							if (sample_distance(math::SimdVec3::fma(dir, math::SimdVec3::splat(mid), ray.origin)) <= 0.0f) hi = mid;
							else lo = mid;
						}
					}
					const math::SimdVec3 p_hit = math::SimdVec3::fma(dir, math::SimdVec3::splat(hi), ray.origin);
					const math::SimdVec3 gn = compute_gradient_normal(p_hit);
					return RayHit{true, hi * inv_dir_len, gn.is_near_zero() ? last_n : gn, encode_brick_sub_shape_id(bc), m_default_material};
				}
				prev_valid = valid; prev_t = t; prev_d = d;
				if (t >= t_next) break;
				t = std::min(t + (valid ? std::clamp(d * 0.9f, min_step, max_step) : max_step), t_next);
				if (t == prev_t) break;
			}
		}
		if (t_next >= t_exit) break;
		if (tmx <= tmy && tmx <= tmz) { t_curr = tmx; tmx += tdx; bc.x += sx; last_n = math::SimdVec3(sx > 0 ? -1.0f : 1.0f, 0.0f, 0.0f); }
		else if (tmy <= tmz) { t_curr = tmy; tmy += tdy; bc.y += sy; last_n = math::SimdVec3(0.0f, sy > 0 ? -1.0f : 1.0f, 0.0f); }
		else { t_curr = tmz; tmz += tdz; bc.z += sz; last_n = math::SimdVec3(0.0f, 0.0f, sz > 0 ? -1.0f : 1.0f); }
	}
	if (solid_bg && t_raw_exit <= max_t && (!m_has_domain_bounds || t_raw_exit < dom_raw_exit)) {
		return RayHit{true, t_raw_exit * inv_dir_len, last_n, encode_brick_sub_shape_id(bc), m_default_material};
	}
	return hit;
}

double SdfVolume::compute_solid_volume(const LocalBounds &region_in) const noexcept {
	if (!is_initialized() || !region_in.is_valid()) return 0.0;
	LocalBounds region = region_in;
	if (m_has_domain_bounds) {
		region.min = math::SimdVec3::max(region.min, m_domain_bounds.min);
		region.max = math::SimdVec3::min(region.max, m_domain_bounds.max);
		if (!region.is_valid()) return 0.0;
	}
	const double h = static_cast<double>(m_voxel_size), bw = static_cast<double>(kBrickSize) * h;
	const math::SimdVec3 rmin_rel = (region.min - m_origin) * m_inv_voxel_size;
	const math::SimdVec3 rmax_rel = (region.max - m_origin) * m_inv_voxel_size;
	const int32_t vx0 = floor_to_i32(rmin_rel.x()), vy0 = floor_to_i32(rmin_rel.y()), vz0 = floor_to_i32(rmin_rel.z());
	const int32_t vx1 = floor_to_i32(rmax_rel.x()), vy1 = floor_to_i32(rmax_rel.y()), vz1 = floor_to_i32(rmax_rel.z());
	const double ox = static_cast<double>(m_origin.x()), oy = static_cast<double>(m_origin.y()), oz = static_cast<double>(m_origin.z());
	auto ovl = [](double a0, double a1, double b0, double b1) noexcept { return std::max(0.0, std::min(a1, b1) - std::max(a0, b0)); };

	double total = 0.0;
	for (int32_t bz = floor_div8(vz0); bz <= floor_div8(vz1); ++bz) {
		const double bz0 = oz + static_cast<double>(bz) * bw;
		const double oz_len = ovl(bz0, bz0 + bw, static_cast<double>(region.min.z()), static_cast<double>(region.max.z()));
		if (oz_len <= 0.0) continue;
		for (int32_t by = floor_div8(vy0); by <= floor_div8(vy1); ++by) {
			const double by0 = oy + static_cast<double>(by) * bw;
			const double oy_len = ovl(by0, by0 + bw, static_cast<double>(region.min.y()), static_cast<double>(region.max.y()));
			if (oy_len <= 0.0) continue;
			for (int32_t bx = floor_div8(vx0); bx <= floor_div8(vx1); ++bx) {
				const double bx0 = ox + static_cast<double>(bx) * bw;
				const double ox_len = ovl(bx0, bx0 + bw, static_cast<double>(region.min.x()), static_cast<double>(region.max.x()));
				if (ox_len <= 0.0) continue;
				const int64_t sidx = find_slot(BrickCoord{bx, by, bz});
				const OccupancyState st = (sidx >= 0) ? m_slots[static_cast<size_t>(sidx)].occupancy : background_state();
				if (st == OccupancyState::Empty || st == OccupancyState::Unloaded) continue;
				if (st == OccupancyState::Solid) { total += ox_len * oy_len * oz_len; continue; }

				const float *vals = m_brick_pool[m_slots[static_cast<size_t>(sidx)].pool_index].values;
				for (int32_t lz = std::max(0, vz0 - (bz << 3)); lz <= std::min(7, vz1 - (bz << 3)); ++lz) {
					const double wz = ovl(bz0 + lz * h, bz0 + (lz + 1) * h, region.min.z(), region.max.z());
					for (int32_t ly = std::max(0, vy0 - (by << 3)); ly <= std::min(7, vy1 - (by << 3)); ++ly) {
						const double wy = ovl(by0 + ly * h, by0 + (ly + 1) * h, region.min.y(), region.max.y());
						for (int32_t lx = std::max(0, vx0 - (bx << 3)); lx <= std::min(7, vx1 - (bx << 3)); ++lx) {
							const double wx = ovl(bx0 + lx * h, bx0 + (lx + 1) * h, region.min.x(), region.max.x());
							total += static_cast<double>(solid_fraction(vals[voxel_index(lx, ly, lz)])) * (wx * wy * wz);
						}
					}
				}
			}
		}
	}
	return total;
}

size_t SdfVolume::consume_dirty_bricks(core::AlignedBuffer<BrickCoord> &out_dirty) noexcept {
	out_dirty.clear();
	if (m_needs_full_dirty_resync) {
		(void)out_dirty.try_reserve(m_occupied_slots + m_dirty_bricks.size());
		for (size_t i = 0u; i < m_slots.size(); ++i) {
			if (m_slots[i].slot_state == kSlotOccupied) { m_slots[i].dirty = 0u; (void)out_dirty.try_push_back(m_slots[i].coord); }
		}
		for (size_t i = 0u; i < m_dirty_bricks.size(); ++i) if (find_slot(m_dirty_bricks[i]) < 0) (void)out_dirty.try_push_back(m_dirty_bricks[i]);
		m_dirty_bricks.clear(); m_needs_full_dirty_resync = false;
		return out_dirty.size();
	}
	const size_t n = m_dirty_bricks.size();
	if (n == 0u) return 0u;
	(void)out_dirty.try_reserve(n);
	for (size_t i = 0u; i < n; ++i) {
		const BrickCoord c = m_dirty_bricks[i]; (void)out_dirty.try_push_back(c);
		if (const int64_t sidx = find_slot(c); sidx >= 0) m_slots[static_cast<size_t>(sidx)].dirty = 0u;
	}
	m_dirty_bricks.clear();
	return out_dirty.size();
}

} // namespace boil::geom

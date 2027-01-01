// Boil Physics Engine — Layer 2 Sparse Brick-Based Signed Distance Field Volume
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_types.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::geom {

struct BrickCoord {
	int32_t x = 0;
	int32_t y = 0;
	int32_t z = 0;

	[[nodiscard]] constexpr bool operator==(const BrickCoord &) const noexcept = default;
};

enum class OccupancyState : uint8_t {
	Empty = 0,
	Solid = 1,
	Mixed = 2,
	Unloaded = 3,
};

struct alignas(BOIL_SIMD_ALIGN) SdfSample {
	float distance = 0.0f;
	math::SimdVec3 normal = math::SimdVec3::unit_y();
	OccupancyState state = OccupancyState::Empty;
	bool valid = true; // false when sampling inside an Unloaded brick
};

/// Sparse 8x8x8 brick-based volumetric SDF (OpenVDB-inspired: empty/uniform space allocates ZERO
/// voxel arrays).
///
/// Signed distance convention (GEO-15):
/// - Positive `d` = outside / air (`background_value > 0` models empty space around solids).
/// - Negative `d` = inside / solid (`background_value < 0` models infinite rock for carving tunnels).
/// - Zero crossing = surface; outward normal is the unit gradient `+grad(d)`.
///
/// Voxel `(vx, vy, vz)` center is `origin + (vx + 0.5, vy + 0.5, vz + 0.5) * voxel_size`.
/// `csg_subtract_*` uses clamped `max(d_old, -d_tool)`, strictly commutative & associative (VOL-07).
class SdfVolume {
public:
	static constexpr int32_t kBrickSize = 8;
	static constexpr int32_t kBrickShift = 3;
	static constexpr int32_t kBrickMask = kBrickSize - 1;
	static constexpr uint32_t kBrickVoxels = 512u; // 8 * 8 * 8

	SdfVolume() noexcept = default;
	~SdfVolume() noexcept = default;

	SdfVolume(const SdfVolume &) = delete;
	SdfVolume &operator=(const SdfVolume &) = delete;

	SdfVolume(SdfVolume &&other) noexcept;
	SdfVolume &operator=(SdfVolume &&other) noexcept;

	/// Initializes a sparse SDF volume. `voxel_size` must be > 0 and `background_value` must be
	/// finite and non-zero (positive = empty air background, negative = solid background).
	[[nodiscard]] Result<void> init(
		float voxel_size,
		float background_value,
		math::SimdVec3 origin = math::SimdVec3::zero(),
		MaterialId default_material = kDefaultMaterialId) noexcept;

	[[nodiscard]] static Result<SdfVolume> create(
		float voxel_size,
		float background_value,
		math::SimdVec3 origin = math::SimdVec3::zero(),
		MaterialId default_material = kDefaultMaterialId) noexcept;

	void release() noexcept;

	// ---- Brick occupancy & revision API (VOL-01, VOL-10, VOL-11) ----

	[[nodiscard]] OccupancyState brick_state(const BrickCoord &coord) const noexcept;
	[[nodiscard]] OccupancyState brick_state_at_point(math::SimdVec3 world_pos) const noexcept;
	[[nodiscard]] Result<void> set_brick_state(const BrickCoord &coord, OccupancyState state) noexcept;

	[[nodiscard]] BrickCoord world_to_brick(math::SimdVec3 world_pos) const noexcept;
	[[nodiscard]] LocalBounds brick_bounds(const BrickCoord &coord) const noexcept;

	[[nodiscard]] static SubShapeId encode_brick_sub_shape_id(const BrickCoord &coord) noexcept;
	[[nodiscard]] static bool decode_brick_sub_shape_id(SubShapeId id, BrickCoord &out_coord) noexcept;

	// ---- CSG / volumetric deformation operations (GEO-16, VOL-03, VOL-04, VOL-07) ----
	// Union returns added solid volume (>= 0, m^3); Subtract returns excavated solid volume (>= 0, m^3).

	double csg_union_sphere(math::SimdVec3 center, float radius) noexcept;
	double csg_subtract_sphere(math::SimdVec3 center, float radius) noexcept;
	double csg_subtract_capsule(math::SimdVec3 a, math::SimdVec3 b, float radius) noexcept;
	double csg_union_box(math::SimdVec3 center, math::SimdVec3 half_extents) noexcept;
	double csg_subtract_box(math::SimdVec3 center, math::SimdVec3 half_extents) noexcept;

	// ---- Queries ----

	/// Fast trilinear interpolated signed distance only (no gradient).
	[[nodiscard]] float sample_distance(math::SimdVec3 p, bool *out_valid = nullptr) const noexcept;

	/// Trilinear interpolated signed distance + central-difference unit gradient normal (GEO-15).
	[[nodiscard]] SdfSample sample_sdf(math::SimdVec3 p) const noexcept;

	/// Brick-accelerated sphere-tracing raycast with binary bisection zero-crossing refinement.
	[[nodiscard]] RayHit ray_cast(const Ray3f &ray) const noexcept;

	/// Smooth sub-voxel integrated solid volume inside `region` (m^3).
	[[nodiscard]] double compute_solid_volume(const LocalBounds &region) const noexcept;

	// ---- Dirty brick tracking & inspection ----

	size_t consume_dirty_bricks(core::AlignedBuffer<BrickCoord> &out_dirty) noexcept;
	[[nodiscard]] size_t dirty_brick_count() const noexcept {
		return m_needs_full_dirty_resync ? (m_occupied_slots + m_dirty_bricks.size()) : m_dirty_bricks.size();
	}
	[[nodiscard]] bool needs_full_dirty_resync() const noexcept { return m_needs_full_dirty_resync; }

	[[nodiscard]] bool is_initialized() const noexcept { return m_voxel_size > 0.0f && m_band > 0.0f; }
	[[nodiscard]] uint64_t revision() const noexcept { return m_revision.load(std::memory_order_acquire); }
	[[nodiscard]] float voxel_size() const noexcept { return m_voxel_size; }
	[[nodiscard]] float background_value() const noexcept { return m_background_value; }
	[[nodiscard]] math::SimdVec3 origin() const noexcept { return m_origin; }
	[[nodiscard]] MaterialId default_material() const noexcept { return m_default_material; }
	void set_domain_bounds(const LocalBounds &bounds) noexcept;
	void clear_domain_bounds() noexcept { m_has_domain_bounds = false; m_domain_bounds = LocalBounds::empty(); }
	[[nodiscard]] bool has_domain_bounds() const noexcept { return m_has_domain_bounds; }
	[[nodiscard]] LocalBounds domain_bounds() const noexcept { return m_domain_bounds; }

	[[nodiscard]] LocalBounds active_bounds() const noexcept {
		return m_active_bounds;
	}

	[[nodiscard]] size_t mixed_brick_count() const noexcept { return m_mixed_brick_count; }
	[[nodiscard]] size_t uniform_brick_count() const noexcept { return m_uniform_brick_count; }
	[[nodiscard]] size_t unloaded_brick_count() const noexcept { return m_unloaded_brick_count; }
	[[nodiscard]] size_t voxel_memory_bytes() const noexcept { return m_mixed_brick_count * sizeof(BrickData); }

private:
	friend struct SdfCheckpointAccess;
	friend Result<uint64_t> compute_sdf_checkpoint_bytes(const SdfVolume &) noexcept;
	friend Result<uint64_t> write_sdf_checkpoint(const SdfVolume &, std::span<uint8_t>) noexcept;
	friend ErrorCode reserve_sdf_checkpoint(SdfVolume &, const struct SdfCheckpointPlan &) noexcept;
	friend void apply_sdf_checkpoint(SdfVolume &, std::span<const uint8_t>, const struct SdfCheckpointPlan &) noexcept;

	struct alignas(BOIL_SIMD_ALIGN) BrickData {
		float values[kBrickVoxels]; // indexed [lz * 64 + ly * 8 + lx]
	};

	static constexpr uint8_t kSlotEmpty = 0u;
	static constexpr uint8_t kSlotOccupied = 1u;
	static constexpr uint8_t kSlotTombstone = 2u;

	struct HashSlot {
		BrickCoord coord{};
		uint32_t pool_index = kInvalidIndex;
		float min_val = 0.0f;
		float max_val = 0.0f;
		OccupancyState occupancy = OccupancyState::Empty;
		uint8_t slot_state = kSlotEmpty;
		uint8_t dirty = 0u;
		uint8_t pad = 0u;
	};

	[[nodiscard]] BOIL_FORCE_INLINE static int32_t floor_div8(int32_t v) noexcept {
		const int64_t v64 = static_cast<int64_t>(v);
		return static_cast<int32_t>((v64 >= 0) ? (v64 >> kBrickShift) : -(((-v64) + kBrickMask) >> kBrickShift));
	}
	[[nodiscard]] BOIL_FORCE_INLINE static uint32_t voxel_index(int32_t lx, int32_t ly, int32_t lz) noexcept {
		return static_cast<uint32_t>((lz << 6) | (ly << 3) | lx);
	}
	[[nodiscard]] BOIL_FORCE_INLINE float solid_fraction(float d) const noexcept {
		const float w = (0.5f * m_voxel_size < m_band) ? (0.5f * m_voxel_size) : m_band;
		if (d <= -w) {
			return 1.0f;
		}
		if (d >= w) {
			return 0.0f;
		}
		return 0.5f - d / (2.0f * w);
	}
	[[nodiscard]] BOIL_FORCE_INLINE OccupancyState background_state() const noexcept {
		return (m_background_value < 0.0f) ? OccupancyState::Solid : OccupancyState::Empty;
	}
	[[nodiscard]] BOIL_FORCE_INLINE float uniform_distance_for(OccupancyState st) const noexcept {
		return (st == OccupancyState::Solid) ? -m_band : m_band;
	}

	[[nodiscard]] int64_t find_slot(const BrickCoord &coord) const noexcept;
	[[nodiscard]] int64_t find_or_insert_slot(const BrickCoord &coord, bool &out_inserted) noexcept;
	[[nodiscard]] bool ensure_table_capacity(size_t extra) noexcept;
	[[nodiscard]] uint32_t allocate_brick_data(float fill_value) noexcept;
	void free_brick_data(uint32_t pool_index) noexcept;
	void release_slot_payload(HashSlot &slot) noexcept;
	void erase_slot(int64_t slot_idx) noexcept;
	bool commit_uniform_brick(const BrickCoord &coord, int64_t existing, OccupancyState state) noexcept;
	void record_dirty(const BrickCoord &coord, HashSlot *slot_or_null) noexcept;
	void recompute_active_bounds() noexcept;
	void expand_active_bounds(const BrickCoord &coord) noexcept;

	[[nodiscard]] float read_voxel(int32_t vx, int32_t vy, int32_t vz, bool &io_valid) const noexcept;
	[[nodiscard]] float sample_distance_in_brick(
		const HashSlot &slot, int32_t lx, int32_t ly, int32_t lz, float fx, float fy, float fz) const noexcept;
	[[nodiscard]] math::SimdVec3 compute_gradient_normal(math::SimdVec3 p) const noexcept;

	template <bool IsSubtract, typename SdfFn>
	double apply_csg_op(const LocalBounds &primitive_bounds, SdfFn &&eval_sdf) noexcept;

	float m_voxel_size = 0.0f;
	float m_inv_voxel_size = 0.0f;
	float m_background_value = 1.0f;
	float m_band = 0.0f;
	math::SimdVec3 m_origin = math::SimdVec3::zero();
	MaterialId m_default_material = kDefaultMaterialId;

	core::AlignedBuffer<HashSlot> m_slots;
	core::AlignedBuffer<BrickData> m_brick_pool;
	core::AlignedBuffer<uint32_t> m_free_pool_indices;
	core::AlignedBuffer<BrickCoord> m_dirty_bricks;

	size_t m_occupied_slots = 0u;
	size_t m_tombstone_slots = 0u;
	size_t m_mixed_brick_count = 0u;
	size_t m_uniform_brick_count = 0u;
	size_t m_unloaded_brick_count = 0u;
	LocalBounds m_active_bounds = LocalBounds::empty();
	LocalBounds m_domain_bounds = LocalBounds::empty();
	bool m_active_bounds_dirty = false;
	bool m_has_domain_bounds = false;
	bool m_needs_full_dirty_resync = false;
	uint8_t m_oom_inject = 0u; // test-only seam accessed solely via SdfCheckpointAccess (0=off, 1=slot, 2=pool)
	std::atomic<uint64_t> m_revision{0u};
};

} // namespace boil::geom

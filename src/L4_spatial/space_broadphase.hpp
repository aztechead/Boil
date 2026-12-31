// Boil Physics Engine — Layer 4 Two-Level Interstellar Space Broadphase
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/job_scheduler.hpp"
#include "L3_matter/body_store.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/types.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>

namespace boil::spatial {

/// Two-level interstellar-precision broadphase eliminating Jolt's float QuadTree 1e15f ceiling.
///
/// Architecture:
///   - Strict separation between static (`m_static`) and dynamic/kinematic (`m_dynamic`) trees:
///     dynamic motion never dirties or rebuilds the static tree.
///   - Sector-level TLAS (`SpaceTLAS`) keyed by integer 4096 m cell coordinates `(sx, sy, sz)` with
///     exact `SpaceBounds` and combined `CollisionMask` (`layer_bits_or`) for internal-node pruning.
///   - Per-sector local-origin `f32` 4-wide NEON `Bvh4Tree` BLAS with conservative outward padding
///     and exact `f64` `SpaceBounds` verification at leaves (sub-mm precision at 10^15 m+).
///   - Oversized-body overflow list for planets/stations/giant hulls spanning more than one sector.
class BOIL_EXPORT SpaceBroadphase {
public:
	static constexpr double kSectorSize = matter::kSpaceCellSize;
	static constexpr double kOverflowHalfExtent = 1024.0;
	static constexpr uint32_t kParallelActiveThreshold = 256u;

	SpaceBroadphase() noexcept;
	~SpaceBroadphase() noexcept;

	SpaceBroadphase(const SpaceBroadphase &) = delete;
	SpaceBroadphase &operator=(const SpaceBroadphase &) = delete;
	SpaceBroadphase(SpaceBroadphase &&other) noexcept;
	SpaceBroadphase &operator=(SpaceBroadphase &&other) noexcept;

	void clear() noexcept;
	void reserve(std::size_t body_capacity) noexcept;

	/// Inserts or incrementally updates a body slot in the static or dynamic tree layer.
	/// Passing invalid bounds removes the slot. Unchanged state is a no-op so static trees stay clean.
	void update_body(
		uint32_t slot,
		const SpaceBounds &bounds,
		bool is_static,
		CollisionLayer layer,
		CollisionMask mask,
		bool is_kinematic = false) noexcept;

	/// Removes a body slot if present.
	void remove_body(uint32_t slot) noexcept;

	/// Synchronizes all slots and handle generations from a `BodyStore` and parallel `SpaceBounds` array.
	/// Static bodies whose bounds/layer/mask/motion type did not change leave the static tree untouched.
	void sync_from_body_store(
		const matter::BodyStore &bodies,
		std::span<const SpaceBounds> bounds) noexcept;

	/// Flushes dirty dynamic sectors/TLAS (refit or rebuild) and dirty static sectors/TLAS (if any).
	/// Calling `optimize()` when nothing is dirty performs zero rebuilds.
	void optimize() noexcept;

	/// Finds all canonical deduplicated overlapping pairs (`slot_a < slot_b`) involving at least one
	/// active body from `bodies.active_slots()`, respecting mutual layer/mask filtering and exact
	/// `SpaceBounds::overlaps` verification. Output is canonically sorted for determinism.
	void find_overlapping_pairs(
		const matter::BodyStore &bodies,
		core::AlignedBuffer<BroadPhasePair> &out_pairs,
		substrate::JobScheduler *scheduler = nullptr) noexcept;

	void query_aabb(
		const SpaceBounds &box,
		const QueryFilter &filter,
		void (*on_slot)(void *, uint32_t),
		void *user) const noexcept;

	template <typename Fn>
	void query_aabb(const SpaceBounds &box, const QueryFilter &filter, Fn &&fn) const noexcept {
		using FnRef = std::remove_reference_t<Fn>;
		auto thunk = [](void *ctx, uint32_t slot) {
			(*static_cast<FnRef *>(ctx))(slot);
		};
		query_aabb(box, filter, thunk, static_cast<void *>(std::addressof(fn)));
	}

	void query_ray(
		const SpaceRay &ray,
		const QueryFilter &filter,
		void (*on_slot)(void *, uint32_t),
		void *user) const noexcept;

	template <typename Fn>
	void query_ray(const SpaceRay &ray, const QueryFilter &filter, Fn &&fn) const noexcept {
		using FnRef = std::remove_reference_t<Fn>;
		auto thunk = [](void *ctx, uint32_t slot) {
			(*static_cast<FnRef *>(ctx))(slot);
		};
		query_ray(ray, filter, thunk, static_cast<void *>(std::addressof(fn)));
	}

	void query_sphere(
		const matter::SpacePos &center,
		double radius,
		const QueryFilter &filter,
		void (*on_slot)(void *, uint32_t),
		void *user) const noexcept;

	template <typename Fn>
	void query_sphere(
		const matter::SpacePos &center,
		double radius,
		const QueryFilter &filter,
		Fn &&fn) const noexcept {
		using FnRef = std::remove_reference_t<Fn>;
		auto thunk = [](void *ctx, uint32_t slot) {
			(*static_cast<FnRef *>(ctx))(slot);
		};
		query_sphere(center, radius, filter, thunk, static_cast<void *>(std::addressof(fn)));
	}

	// Diagnostics
	[[nodiscard]] uint64_t static_rebuild_count() const noexcept { return m_static_rebuild_count; }
	[[nodiscard]] uint32_t dynamic_sector_count() const noexcept;
	[[nodiscard]] uint32_t static_sector_count() const noexcept;
	[[nodiscard]] uint32_t overflow_body_count() const noexcept;
	[[nodiscard]] uint32_t body_count() const noexcept { return m_body_count; }

private:
	struct SectorKey {
		int64_t sx = 0;
		int64_t sy = 0;
		int64_t sz = 0;

		[[nodiscard]] constexpr bool operator==(const SectorKey &) const noexcept = default;
	};

	struct BodyRecord {
		SpaceBounds bounds = SpaceBounds::empty();
		SectorKey sector_key{};
		CollisionMask mask = 0ull;
		uint32_t local_index = kInvalidIndex;
		uint32_t handle_generation = 0u;
		CollisionLayer layer = 0u;
		uint8_t in_use = 0u;
		uint8_t is_static = 0u;
		uint8_t is_kinematic = 0u;
		uint8_t in_overflow = 0u;
	};

	struct TreeLayer;

	void update_body_impl(
		uint32_t slot,
		const SpaceBounds &bounds,
		bool is_static,
		CollisionLayer layer,
		CollisionMask mask,
		bool is_kinematic,
		uint32_t handle_generation) noexcept;

	void collect_pairs_for_slot(
		uint32_t slot_a,
		const matter::BodyStore &bodies,
		core::AlignedBuffer<BroadPhasePair> &out_pairs) const noexcept;

	void flush_dirty() noexcept;

	TreeLayer *m_static = nullptr;
	TreeLayer *m_dynamic = nullptr;
	core::AlignedBuffer<BodyRecord, BOIL_SIMD_ALIGN> m_records;
	uint64_t m_static_rebuild_count = 0u;
	uint32_t m_body_count = 0u;
};

} // namespace boil::spatial

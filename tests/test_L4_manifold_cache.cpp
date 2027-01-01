// Boil Physics Engine — Layer 4 Persistent Contact Manifold Cache Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/job_scheduler.hpp"
#include "L4_spatial/manifold_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using boil::ErrorCode;
using boil::SubShapeId;
using boil::core::AlignedBuffer;
using boil::math::SimdVec3;
using boil::spatial::CachedManifold;
using boil::spatial::ContactManifold;
using boil::spatial::ContactPoint;
using boil::spatial::ContactState;
using boil::spatial::ManifoldCache;
using boil::spatial::ManifoldKey;
using boil::substrate::JobScheduler;
using boil::substrate::JobSchedulerConfig;

[[nodiscard]] ContactManifold make_four_point_manifold(
	uint32_t slot_a, uint32_t slot_b, SubShapeId sub_a = SubShapeId{1u},
	SubShapeId sub_b = SubShapeId{2u}, float impulse_base = 10.0f, float offset_m = 0.0f) noexcept {
	ContactManifold m{};
	m.slot_a = slot_a;
	m.slot_b = slot_b;
	m.sub_a = sub_a;
	m.sub_b = sub_b;
	m.normal = SimdVec3(0.0f, 1.0f, 0.0f);
	m.point_count = 4u;
	const SimdVec3 corners[4] = {
		{-0.5f, 0.0f, -0.5f}, {0.5f, 0.0f, -0.5f}, {0.5f, 0.0f, 0.5f}, {-0.5f, 0.0f, 0.5f},
	};
	for (uint32_t i = 0u; i < 4u; ++i) {
		ContactPoint &pt = m.points[i];
		pt.local_a = corners[i] + SimdVec3(offset_m, 0.0f, -offset_m * 0.5f);
		pt.local_b = corners[i] + SimdVec3(-offset_m * 0.5f, 0.05f, offset_m);
		pt.penetration = 0.002f;
		pt.normal_impulse = impulse_base + static_cast<float>(i);
		pt.tangent1_impulse = impulse_base * 0.25f + static_cast<float>(i) * 0.5f;
		pt.tangent2_impulse = -impulse_base * 0.125f - static_cast<float>(i) * 0.25f;
		pt.feature_id = 100u + i;
	}
	return m;
}

void dirty_impulses(ContactManifold &m, float sentinel = 999.0f) noexcept {
	for (uint32_t i = 0u; i < m.point_count; ++i) {
		m.points[i].normal_impulse = sentinel;
		m.points[i].tangent1_impulse = -sentinel;
		m.points[i].tangent2_impulse = sentinel * 0.5f;
	}
}

void check_all_zero_impulses(const ContactManifold &m) {
	for (uint32_t i = 0u; i < m.point_count; ++i) {
		CHECK(m.points[i].normal_impulse == 0.0f);
		CHECK(m.points[i].tangent1_impulse == 0.0f);
		CHECK(m.points[i].tangent2_impulse == 0.0f);
	}
}

} // namespace

TEST_SUITE("L4_ManifoldCache") {
	TEST_CASE("QRY18_ContactPersistenceLifecycle") {
		ManifoldCache cache(64u);
		AlignedBuffer<ManifoldKey> removed;
		const ManifoldKey key = ManifoldKey::make_canonical(3u, 7u, SubShapeId{1u}, SubShapeId{2u});

		// Frame 1: first contact -> Added with zeroed impulses even if caller passed dirty values.
		ContactManifold f1 = make_four_point_manifold(3u, 7u, SubShapeId{1u}, SubShapeId{2u}, 12.0f);
		dirty_impulses(f1, 777.0f);
		CHECK(cache.warm_start_manifold(f1) == ContactState::Added);
		check_all_zero_impulses(f1);
		f1 = make_four_point_manifold(3u, 7u, SubShapeId{1u}, SubShapeId{2u}, 12.0f);
		CHECK(cache.store_impulses(f1) == ErrorCode::Ok);
		cache.finalize_and_swap(&removed);
		CHECK(removed.empty());
		CHECK(cache.read_count() == 1u);
		CHECK(cache.write_count() == 0u);
		const CachedManifold *after_f1 = cache.find_read(key);
		CHECK(after_f1 != nullptr);
		if (after_f1 != nullptr) {
			CHECK(after_f1->point_count == 4u);
			CHECK(after_f1->persisted == 0u);
		}
		std::array<uint32_t, ManifoldCache::kNumShards> read_caps{}, write_caps{};
		for (uint32_t s = 0u; s < ManifoldCache::kNumShards; ++s) {
			read_caps[s] = cache.shard_capacity(cache.read_buffer_index(), s);
			write_caps[s] = cache.shard_capacity(cache.write_buffer_index(), s);
		}
		// Frame 2: points shifted by 0.7 mm (< 1 mm) with zeroed feature_ids (spatial match).
		ContactManifold f2 = make_four_point_manifold(3u, 7u, SubShapeId{1u}, SubShapeId{2u}, 0.0f, 0.0007f);
		for (uint32_t i = 0u; i < 4u; ++i) f2.points[i].feature_id = 0u;
		dirty_impulses(f2, -555.0f);
		CHECK(cache.warm_start_manifold(f2) == ContactState::Persisted);
		for (uint32_t i = 0u; i < 4u; ++i) {
			CHECK(f2.points[i].normal_impulse == doctest::Approx(12.0f + static_cast<float>(i)));
			CHECK(f2.points[i].tangent1_impulse == doctest::Approx(3.0f + static_cast<float>(i) * 0.5f));
			CHECK(f2.points[i].tangent2_impulse == doctest::Approx(-1.5f - static_cast<float>(i) * 0.25f));
			f2.points[i].normal_impulse += 2.0f;
			f2.points[i].feature_id = 100u + i;
		}
		CHECK(cache.store_impulses(f2) == ErrorCode::Ok);
		cache.finalize_and_swap(&removed);
		CHECK(removed.empty());
		CHECK(cache.read_count() == 1u);
		const CachedManifold *after_f2 = cache.find_read(key);
		CHECK(after_f2 != nullptr);
		if (after_f2 != nullptr) CHECK(after_f2->persisted == 1u);
		for (uint32_t s = 0u; s < ManifoldCache::kNumShards; ++s) {
			CHECK(cache.shard_capacity(cache.read_buffer_index(), s) == write_caps[s]);
			CHECK(cache.shard_capacity(cache.write_buffer_index(), s) == read_caps[s]);
		}
		// Frame 3: separated -> emitted exactly once in removed.
		cache.finalize_and_swap(&removed);
		CHECK(removed.size() == 1u);
		if (removed.size() == 1u) CHECK(removed[0u] == key);
		CHECK(cache.read_count() == 0u);
		// Frame 4: re-contact -> Added with zero stale impulse latch (QRY-18).
		ContactManifold f4 = make_four_point_manifold(3u, 7u, SubShapeId{1u}, SubShapeId{2u}, 99.0f);
		CHECK(cache.warm_start_manifold(f4) == ContactState::Added);
		check_all_zero_impulses(f4);
		cache.finalize_and_swap(&removed);
		CHECK(removed.empty());
	}

	TEST_CASE("FeatureIdSpatialFallbackCanonicalOrderAndErase") {
		ManifoldCache cache;

		// Store reversed (non-canonical) pair (12, 4).
		ContactManifold stored = make_four_point_manifold(12u, 4u, SubShapeId{9u}, SubShapeId{3u}, 20.0f);
		CHECK(cache.store_impulses(stored) == ErrorCode::Ok);
		cache.finalize_and_swap();

		const CachedManifold *entry = cache.find_read(ManifoldKey{4u, 12u, SubShapeId{3u}, SubShapeId{9u}});
		CHECK(entry != nullptr);
		if (entry != nullptr) {
			CHECK(entry->normal.is_close(SimdVec3(0.0f, -1.0f, 0.0f)));
			CHECK(entry->local_a[0u].is_close(stored.points[0u].local_b));
			CHECK(entry->local_b[0u].is_close(stored.points[0u].local_a));
		}

		// Warm-start with permuted feature IDs shifted far (> match_dist_sq): Pass 1 matches by feature_id.
		ContactManifold query = stored;
		query.slot_a = 4u; query.slot_b = 12u;
		query.sub_a = SubShapeId{3u}; query.sub_b = SubShapeId{9u};
		query.point_count = 3u;
		query.points[0u].local_a = stored.points[2u].local_b + SimdVec3(0.5f, 0.0f, 0.0f);
		query.points[0u].local_b = stored.points[2u].local_a + SimdVec3(0.5f, 0.0f, 0.0f);
		query.points[0u].feature_id = 102u;
		// Point 1 uses spatial fallback within 1 mm with feature_id == 0.
		query.points[1u].local_a = stored.points[0u].local_b + SimdVec3(0.0005f, 0.0f, 0.0f);
		query.points[1u].local_b = stored.points[0u].local_a;
		query.points[1u].feature_id = 0u;
		// Point 2 also sits near cached point 0 (already claimed!) -> must NOT double-match point 0.
		query.points[2u].local_a = stored.points[0u].local_b + SimdVec3(0.0008f, 0.0f, 0.0f);
		query.points[2u].local_b = stored.points[0u].local_a;
		query.points[2u].feature_id = 0u;
		dirty_impulses(query, 321.0f);

		CHECK(cache.warm_start_manifold(query, 1.0e-4f) == ContactState::Persisted);
		CHECK(query.points[0u].normal_impulse == doctest::Approx(22.0f));
		CHECK(query.points[1u].normal_impulse == doctest::Approx(20.0f));
		CHECK(query.points[2u].normal_impulse == 0.0f);
		CHECK(query.points[2u].tangent1_impulse == 0.0f);
		CHECK(query.points[2u].tangent2_impulse == 0.0f);

		// Point outside match_dist_sq with feature_id == 0 gets zero impulses.
		ContactManifold far_query = query;
		far_query.point_count = 1u;
		far_query.points[0u].feature_id = 0u;
		far_query.points[0u].local_a = stored.points[1u].local_b + SimdVec3(0.02f, 0.0f, 0.0f);
		far_query.points[0u].local_b = stored.points[1u].local_a;
		dirty_impulses(far_query, 111.0f);
		CHECK(cache.warm_start_manifold(far_query, 1.0e-4f) == ContactState::Persisted);
		check_all_zero_impulses(far_query);

		// Different sub-shape IDs produce a distinct manifold key.
		ContactManifold other_sub = stored;
		other_sub.sub_a = SubShapeId{77u};
		CHECK(cache.warm_start_manifold(other_sub) == ContactState::Added);
		check_all_zero_impulses(other_sub);

		// Storing point_count == 0 removes an entry already written in the current frame.
		CHECK(cache.store_impulses(stored) == ErrorCode::Ok);
		CHECK(cache.write_count() == 1u);
		ContactManifold empty_m = stored;
		empty_m.point_count = 0u;
		CHECK(cache.store_impulses(empty_m) == ErrorCode::Ok);
		CHECK(cache.write_count() == 0u);

		// Invalid slot indices are rejected cleanly.
		ContactManifold bad{};
		bad.slot_a = boil::kInvalidIndex;
		bad.slot_b = 1u;
		CHECK(cache.store_impulses(bad) == ErrorCode::InvalidArgument);
		CHECK(cache.warm_start_manifold(bad) == ContactState::Added);

		AlignedBuffer<ManifoldKey> removed;
		cache.finalize_and_swap(&removed);
		CHECK(removed.size() == 1u);
		CHECK(cache.read_count() == 0u);
	}

	TEST_CASE("SwapRemoveInvalidateAndRemapConsistency") {
		ManifoldCache cache(128u);

		// Populate read buffer with manifolds touching destroyed slot 5, moved slot 20, and unrelated slots.
		const uint32_t pairs[][2] = {
			{2u, 5u}, {5u, 14u}, {10u, 20u}, {1u, 20u}, {20u, 20u}, {8u, 12u},
		};
		for (uint32_t i = 0u; i < 6u; ++i) {
			ContactManifold m = make_four_point_manifold(
				pairs[i][0], pairs[i][1], SubShapeId{10u + i}, SubShapeId{30u + i}, 10.0f + static_cast<float>(i));
			CHECK(cache.store_impulses(m) == ErrorCode::Ok);
		}
		cache.finalize_and_swap();
		CHECK(cache.read_count() == 6u);

		// Also place write-buffer entries referencing both 5 and 20 to verify both buffers update cleanly.
		ContactManifold w_dead = make_four_point_manifold(5u, 18u, SubShapeId{1u}, SubShapeId{2u}, 50.0f);
		ContactManifold w_move = make_four_point_manifold(11u, 20u, SubShapeId{3u}, SubShapeId{4u}, 60.0f);
		CHECK(cache.store_impulses(w_dead) == ErrorCode::Ok);
		CHECK(cache.store_impulses(w_move) == ErrorCode::Ok);
		CHECK(cache.write_count() == 2u);

		// Step 1 of BodyStore swap-remove: invalidate destroyed slot 5.
		cache.invalidate_slot(5u);
		CHECK(cache.read_count() == 4u);
		CHECK(cache.write_count() == 1u);
		CHECK(cache.find_read(ManifoldKey{2u, 5u, SubShapeId{10u}, SubShapeId{30u}}) == nullptr);
		CHECK(cache.find_read(ManifoldKey{5u, 14u, SubShapeId{11u}, SubShapeId{31u}}) == nullptr);
		CHECK(cache.find_write(ManifoldKey{5u, 18u, SubShapeId{1u}, SubShapeId{2u}}) == nullptr);

		// Step 2 of BodyStore swap-remove: remap last slot 20 -> 5 (no-op when old == new).
		CHECK(cache.remap_slot(5u, 5u) == ErrorCode::Ok);
		CHECK(cache.remap_slot(20u, 5u) == ErrorCode::Ok);
		CHECK(cache.read_count() == 4u);
		CHECK(cache.write_count() == 1u);

		// Old slot 20 must be completely gone.
		CHECK(cache.find_read(ManifoldKey{10u, 20u, SubShapeId{12u}, SubShapeId{32u}}) == nullptr);
		CHECK(cache.find_read(ManifoldKey{1u, 20u, SubShapeId{13u}, SubShapeId{33u}}) == nullptr);
		CHECK(cache.find_read(ManifoldKey{20u, 20u, SubShapeId{14u}, SubShapeId{34u}}) == nullptr);
		CHECK(cache.find_write(ManifoldKey{11u, 20u, SubShapeId{3u}, SubShapeId{4u}}) == nullptr);

		// Pair (10, 20) flipped to canonical (5, 10) with swapped sub-shapes, anchors, and negated normal.
		const CachedManifold *flipped = cache.find_read(ManifoldKey{5u, 10u, SubShapeId{32u}, SubShapeId{12u}});
		CHECK(flipped != nullptr);
		const ContactManifold orig_10_20 = make_four_point_manifold(10u, 20u, SubShapeId{12u}, SubShapeId{32u}, 12.0f);
		if (flipped != nullptr) {
			CHECK(flipped->normal.is_close(SimdVec3(0.0f, -1.0f, 0.0f)));
			CHECK(flipped->normal_impulse[0u] == doctest::Approx(12.0f));
			CHECK(flipped->local_a[0u].is_close(orig_10_20.points[0u].local_b));
			CHECK(flipped->local_b[0u].is_close(orig_10_20.points[0u].local_a));
		}

		// Warm-start using the new canonical pair (5, 10) succeeds with exact impulses.
		ContactManifold q_5_10 = orig_10_20;
		q_5_10.slot_a = 5u; q_5_10.slot_b = 10u;
		q_5_10.sub_a = SubShapeId{32u}; q_5_10.sub_b = SubShapeId{12u};
		for (uint32_t p = 0u; p < 4u; ++p) std::swap(q_5_10.points[p].local_a, q_5_10.points[p].local_b);
		dirty_impulses(q_5_10, 888.0f);
		CHECK(cache.warm_start_manifold(q_5_10) == ContactState::Persisted);
		CHECK(q_5_10.points[0u].normal_impulse == doctest::Approx(12.0f));

		// Non-flipped (1, 5), self-pair (5, 5), untouched (8, 12), and write entry (5, 11) all survived.
		CHECK(cache.find_read(ManifoldKey{1u, 5u, SubShapeId{13u}, SubShapeId{33u}}) != nullptr);
		CHECK(cache.find_read(ManifoldKey{5u, 5u, SubShapeId{14u}, SubShapeId{34u}}) != nullptr);
		CHECK(cache.find_read(ManifoldKey{8u, 12u, SubShapeId{15u}, SubShapeId{35u}}) != nullptr);
		CHECK(cache.find_write(ManifoldKey{5u, 11u, SubShapeId{4u}, SubShapeId{3u}}) != nullptr);

		// Repeated invalidate + insert cycles exercise tombstone reuse without leaking capacity.
		for (uint32_t iter = 0u; iter < 64u; ++iter) {
			ContactManifold m = make_four_point_manifold(100u + (iter % 8u), 200u, SubShapeId{1u}, SubShapeId{2u}, 5.0f);
			CHECK(cache.store_impulses(m) == ErrorCode::Ok);
			cache.invalidate_slot(200u);
		}
		CHECK(cache.write_count() == 1u);

		// Finalize emits only the 4 read entries not refreshed in write (zero phantom removals for slot 5's old pairs).
		AlignedBuffer<ManifoldKey> removed;
		cache.finalize_and_swap(&removed);
		CHECK(removed.size() == 4u);
		CHECK(cache.read_count() == 1u);
	}

	TEST_CASE("ShardedParallelStressTest_18Cores") {
		constexpr uint32_t kTotal = 10'000u;
		constexpr uint32_t kSurviving = 7'500u;
		constexpr uint32_t kRemovedExpected = kTotal - kSurviving;

		ManifoldCache cache(kTotal);
		JobSchedulerConfig cfg{};
		cfg.perf_workers = 17u; // 17 background workers + calling thread = 18 threads.
		JobScheduler scheduler(cfg);

		auto make_pair_manifold = [](uint32_t idx, float impulse_bias) noexcept -> ContactManifold {
			const uint32_t a = idx * 2u;
			const uint32_t b = a + 1u;
			return make_four_point_manifold(
				a, b, SubShapeId{idx + 1u}, SubShapeId{idx + 100'001u}, impulse_bias + static_cast<float>(idx % 97u));
		};

		// Round 1: parallel store of 10,000 manifolds across all 64 shards.
		std::atomic<uint32_t> store_errors{0u};
		scheduler.parallel_for(kTotal, 64u, [&](uint32_t begin, uint32_t end) {
			for (uint32_t i = begin; i < end; ++i) {
				if (cache.store_impulses(make_pair_manifold(i, 10.0f)) != ErrorCode::Ok) {
					store_errors.fetch_add(1u, std::memory_order_relaxed);
				}
			}
		});
		CHECK(store_errors.load() == 0u);
		CHECK(cache.write_count() == kTotal);

		AlignedBuffer<ManifoldKey> removed;
		cache.finalize_and_swap(&removed);
		CHECK(removed.empty());
		CHECK(cache.read_count() == kTotal);

		// Confirm every single one of the 64 shards received entries.
		uint32_t non_empty_shards = 0u;
		std::array<uint32_t, ManifoldCache::kNumShards> read_caps{};
		std::array<uint32_t, ManifoldCache::kNumShards> write_caps{};
		for (uint32_t s = 0u; s < ManifoldCache::kNumShards; ++s) {
			if (cache.shard_read_count(s) > 0u) {
				++non_empty_shards;
			}
			read_caps[s] = cache.shard_capacity(cache.read_buffer_index(), s);
			write_caps[s] = cache.shard_capacity(cache.write_buffer_index(), s);
		}
		CHECK(non_empty_shards == ManifoldCache::kNumShards);

		// Round 2: concurrent warm-start of all 10,000 + parallel store of [0, 7500).
		std::atomic<uint32_t> warm_failures{0u};
		scheduler.parallel_for(kTotal, 64u, [&](uint32_t begin, uint32_t end) {
			for (uint32_t i = begin; i < end; ++i) {
				ContactManifold m = make_pair_manifold(i, 0.0f);
				dirty_impulses(m, -42.0f);
				const ContactState st = cache.warm_start_manifold(m);
				const float expected_n = 10.0f + static_cast<float>(i % 97u);
				const float expected_t1 = expected_n * 0.25f;
				const float expected_t2 = -expected_n * 0.125f;
				if (st != ContactState::Persisted ||
					std::abs(m.points[0u].normal_impulse - expected_n) > 1.0e-4f ||
					std::abs(m.points[0u].tangent1_impulse - expected_t1) > 1.0e-4f ||
					std::abs(m.points[0u].tangent2_impulse - expected_t2) > 1.0e-4f) {
					warm_failures.fetch_add(1u, std::memory_order_relaxed);
				}
				if (i < kSurviving) {
					ContactManifold updated = make_pair_manifold(i, 50.0f);
					if (cache.store_impulses(updated) != ErrorCode::Ok) {
						store_errors.fetch_add(1u, std::memory_order_relaxed);
					}
				}
			}
		});
		CHECK(warm_failures.load() == 0u);
		CHECK(store_errors.load() == 0u);

		// Finalize emits exact 2,500 removed keys with zero duplicates and zero capacity growth.
		cache.finalize_and_swap(&removed);
		CHECK(cache.read_count() == kSurviving);
		CHECK(removed.size() == kRemovedExpected);
		for (uint32_t s = 0u; s < ManifoldCache::kNumShards; ++s) {
			CHECK(cache.shard_capacity(cache.read_buffer_index(), s) == write_caps[s]);
			CHECK(cache.shard_capacity(cache.write_buffer_index(), s) == read_caps[s]);
		}
		if (removed.size() == kRemovedExpected) {
			std::vector<uint32_t> removed_ids;
			removed_ids.reserve(removed.size());
			for (const ManifoldKey &rk : removed) {
				CHECK(rk.slot_b == rk.slot_a + 1u);
				removed_ids.push_back(rk.slot_a / 2u);
			}
			std::sort(removed_ids.begin(), removed_ids.end());
			for (uint32_t k = 0u; k < kRemovedExpected; ++k) CHECK(removed_ids[k] == kSurviving + k);
		}

		// Round 3: surviving pairs return Persisted with Round 2 impulses; removed pairs return Added with 0.0f.
		std::atomic<uint32_t> round3_failures{0u};
		scheduler.parallel_for(kTotal, 64u, [&](uint32_t begin, uint32_t end) {
			for (uint32_t i = begin; i < end; ++i) {
				ContactManifold m = make_pair_manifold(i, 0.0f);
				dirty_impulses(m, 123.0f);
				const ContactState st = cache.warm_start_manifold(m);
				if (i < kSurviving) {
					const float expected_n = 50.0f + static_cast<float>(i % 97u);
					if (st != ContactState::Persisted ||
						std::abs(m.points[0u].normal_impulse - expected_n) > 1.0e-4f) {
						round3_failures.fetch_add(1u, std::memory_order_relaxed);
					}
				} else {
					if (st != ContactState::Added ||
						m.points[0u].normal_impulse != 0.0f ||
						m.points[0u].tangent1_impulse != 0.0f ||
						m.points[0u].tangent2_impulse != 0.0f) {
						round3_failures.fetch_add(1u, std::memory_order_relaxed);
					}
				}
			}
		});
		CHECK(round3_failures.load() == 0u);
	}

	TEST_CASE("SwissTableWrapAroundCollisionsGrowthAndCompaction") {
		using namespace boil::spatial::swiss;

		// 1. Direct NEON SwissTable probe across wrap-around slots (0..15 and cap-15..cap-1) and forced collisions.
		SwissFlatArena arena{};
		CHECK(allocate(arena, kMinTableCapacity) == ErrorCode::Ok);
		const uint32_t cap = arena.capacity;
		const uint32_t mask = arena.mask;

		// Place keys starting at slot cap-3 so 16-byte NEON loads wrap past the end into the mirror tail.
		ManifoldKey wrap_keys[20]{};
		uint64_t wrap_hashes[20]{};
		for (uint32_t i = 0u; i < 20u; ++i) {
			wrap_keys[i] = ManifoldKey{i, i + 100u, SubShapeId{1u}, SubShapeId{2u}};
			wrap_hashes[i] = ((0x12ull) << 57u) | static_cast<uint64_t>(cap - 3u); // forced identical H1 & H2!
			CachedManifold val{};
			val.point_count = 1u;
			val.normal_impulse[0u] = static_cast<float>(i + 1u);
			bool exists = false;
			const uint32_t dst = find_or_insert_slot(arena, wrap_keys[i], wrap_hashes[i], exists);
			CHECK(!exists);
			CHECK(dst != boil::kInvalidIndex);
			set_ctrl_mirrored(arena.ctrl, mask, dst, h2_from_hash(wrap_hashes[i]));
			arena.keys[dst] = wrap_keys[i];
			arena.values[dst] = val;
			++arena.count;
		}
		for (uint32_t i = 0u; i < 20u; ++i) {
			const uint32_t found = find_slot(arena, wrap_keys[i], wrap_hashes[i]);
			CHECK(found != boil::kInvalidIndex);
			if (found != boil::kInvalidIndex) {
				CHECK(arena.values[found].normal_impulse[0u] == doctest::Approx(static_cast<float>(i + 1u)));
			}
		}
		// Delete first 16 colliding entries so lookup MUST probe across tombstones and wrap boundary.
		for (uint32_t i = 0u; i < 16u; ++i) {
			const uint32_t found = find_slot(arena, wrap_keys[i], wrap_hashes[i]);
			CHECK(found != boil::kInvalidIndex);
			set_ctrl_mirrored(arena.ctrl, mask, found, kCtrlDeleted);
			--arena.count;
			++arena.tombstones;
		}
		for (uint32_t i = 16u; i < 20u; ++i) {
			const uint32_t found = find_slot(arena, wrap_keys[i], wrap_hashes[i]);
			CHECK(found != boil::kInvalidIndex);
		}
		// Missing key sharing exact H1 & H2 must still miss cleanly.
		const ManifoldKey missing{999u, 1000u, SubShapeId{1u}, SubShapeId{2u}};
		CHECK(find_slot(arena, missing, wrap_hashes[0]) == boil::kInvalidIndex);
		release(arena);

		// 2. Unreserved ManifoldCache dynamic growth + repeated churn triggering zero-allocation compaction.
		ManifoldCache cache(0u);
		AlignedBuffer<ManifoldKey> removed;
		constexpr uint32_t kGrowCount = 2000u;
		for (uint32_t i = 0u; i < kGrowCount; ++i) {
			CHECK(cache.store_impulses_fast(make_four_point_manifold(i * 2u, i * 2u + 1u, SubShapeId{1u}, SubShapeId{2u}, 5.0f)) == true);
		}
		cache.finalize_and_swap(&removed);
		CHECK(removed.empty());
		CHECK(cache.read_count() == kGrowCount);
		const uint32_t steady_cap = cache.arena_capacity(cache.read_buffer_index());
		CHECK(steady_cap >= kGrowCount);

		// Churn disjoint batches to accumulate tombstones past 75% and force same-capacity compaction.
		for (uint32_t round = 0u; round < 12u; ++round) {
			const uint32_t base = (round + 1u) * 500u;
			for (uint32_t i = 0u; i < 500u; ++i) {
				const uint32_t id = base + i;
				CHECK(cache.store_impulses_fast(make_four_point_manifold(id * 2u, id * 2u + 1u, SubShapeId{1u}, SubShapeId{2u}, 7.0f + static_cast<float>(round))) == true);
			}
			cache.finalize_and_swap(&removed);
			CHECK(cache.read_count() == 500u);
			CHECK(cache.arena_capacity(cache.read_buffer_index()) == steady_cap);
			// Verify every surviving entry is intact after compaction.
			for (uint32_t i = 0u; i < 500u; ++i) {
				const uint32_t id = base + i;
				const CachedManifold *cm = cache.find_read(ManifoldKey{id * 2u, id * 2u + 1u, SubShapeId{1u}, SubShapeId{2u}});
				CHECK(cm != nullptr);
				if (cm != nullptr) {
					CHECK(cm->normal_impulse[0u] == doctest::Approx(7.0f + static_cast<float>(round)));
				}
			}
		}
	}

	TEST_CASE("DirectSlotLockFreeWritebackOriginShiftAndDeterminism") {
		constexpr uint32_t kTotal = 4096u;
		constexpr uint32_t kSurvive = 3072u;
		constexpr uint32_t kNewCount = 256u;

		auto run_scenario = [&](uint32_t workers,
		                        std::vector<ManifoldKey> &out_removed,
		                        std::vector<boil::spatial::SerializedManifoldEntry> &out_entries) {
			ManifoldCache cache(kTotal + kNewCount);
			JobSchedulerConfig cfg{};
			cfg.perf_workers = workers;
			JobScheduler scheduler(cfg);

			// Seed frame 0.
			std::vector<ContactManifold> batch(kTotal);
			for (uint32_t i = 0u; i < kTotal; ++i) {
				batch[i] = make_four_point_manifold(i * 2u, i * 2u + 1u, SubShapeId{1u}, SubShapeId{2u}, 10.0f + static_cast<float>(i % 53u));
			}
			scheduler.parallel_for(kTotal, 64u, [&](uint32_t begin, uint32_t end) {
				for (uint32_t i = begin; i < end; ++i) {
					CHECK(cache.store_impulses_fast(batch[i]));
				}
			});
			AlignedBuffer<ManifoldKey> removed;
			cache.finalize_and_swap(&removed);
			CHECK(removed.empty());

			// Frame 1: warm-start records cache_slot; writeback uses direct-slot fast overload with origin_shift
			// alongside genuinely new entries and removed entries [kSurvive, kTotal).
			const SimdVec3 shift(1.25f, -0.5f, 2.75f);
			scheduler.parallel_for(kTotal, 64u, [&](uint32_t begin, uint32_t end) {
				for (uint32_t i = begin; i < end; ++i) {
					dirty_impulses(batch[i], -77.0f);
					const ContactState st = cache.warm_start_manifold(batch[i]);
					CHECK(st == ContactState::Persisted);
					CHECK(batch[i].cache_slot != boil::kInvalidIndex);
					if (i < kSurvive) {
						// Undo shift on input anchors so shifted writeback restores canonical anchors exactly.
						for (uint32_t p = 0u; p < batch[i].point_count; ++p) {
							batch[i].points[p].local_a -= shift;
							batch[i].points[p].local_b -= shift;
							batch[i].points[p].normal_impulse += 3.0f;
						}
						CHECK(cache.store_impulses_fast(batch[i], shift));
					}
				}
			});
			scheduler.parallel_for(kNewCount, 32u, [&](uint32_t begin, uint32_t end) {
				for (uint32_t i = begin; i < end; ++i) {
					const uint32_t id = kTotal + i;
					ContactManifold nm = make_four_point_manifold(id * 2u, id * 2u + 1u, SubShapeId{5u}, SubShapeId{6u}, 42.0f + static_cast<float>(i));
					CHECK(cache.store_impulses_fast(nm, SimdVec3::zero()));
				}
			});

			cache.finalize_and_swap(&removed);
			CHECK(removed.size() == (kTotal - kSurvive));
			CHECK(cache.read_count() == (kSurvive + kNewCount));

			// Verify origin-shifted direct-slot writeback preserved exact anchors and impulses.
			const ContactManifold ref = make_four_point_manifold(0u, 1u, SubShapeId{1u}, SubShapeId{2u}, 13.0f);
			const CachedManifold *c0 = cache.find_read(ManifoldKey{0u, 1u, SubShapeId{1u}, SubShapeId{2u}});
			CHECK(c0 != nullptr);
			if (c0 != nullptr) {
				CHECK(c0->normal_impulse[0u] == doctest::Approx(13.0f));
				CHECK(c0->local_a[0u].is_close(ref.points[0u].local_a, 1.0e-5f));
				CHECK(c0->local_b[0u].is_close(ref.points[0u].local_b, 1.0e-5f));
				CHECK(c0->has_tangent1 == 1u);
			}

			out_removed.assign(removed.begin(), removed.end());
			AlignedBuffer<boil::spatial::SerializedManifoldEntry> exported;
			cache.export_read_entries(exported);
			out_entries.assign(exported.begin(), exported.end());
		};

		std::vector<ManifoldKey> rem_1, rem_18;
		std::vector<boil::spatial::SerializedManifoldEntry> ent_1, ent_18;
		run_scenario(0u, rem_1, ent_1);
		run_scenario(17u, rem_18, ent_18);

		REQUIRE(rem_1.size() == rem_18.size());
		for (std::size_t i = 0u; i < rem_1.size(); ++i) {
			CHECK(rem_1[i] == rem_18[i]);
		}
		REQUIRE(ent_1.size() == ent_18.size());
		for (std::size_t i = 0u; i < ent_1.size(); ++i) {
			CHECK(ent_1[i].key == ent_18[i].key);
			CHECK(ent_1[i].value.normal_impulse[0u] == ent_18[i].value.normal_impulse[0u]);
			CHECK(ent_1[i].value.tangent1_impulse[0u] == ent_18[i].value.tangent1_impulse[0u]);
			CHECK(ent_1[i].value.tangent2_impulse[0u] == ent_18[i].value.tangent2_impulse[0u]);
			CHECK(ent_1[i].value.total_tangent_impulse.is_close(ent_18[i].value.total_tangent_impulse, 0.0f));
		}
	}

	TEST_CASE("BranchlessONBAndTangentPersistenceParity") {
		using boil::spatial::swiss::branchless_onb;
		using boil::spatial::swiss::build_tangent_basis_solver;

		// 1. Validate Pixar Duff et al. (2017) branchlessONB across all octants and degenerate z=-1 pole.
		const SimdVec3 normals[] = {
			{0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, -1.0f, 0.0f},
			{1.0f, 0.0f, 0.0f}, {-1.0f, 0.0f, 0.0f},
			SimdVec3(1.0f, 1.0f, 1.0f).normalized_or(SimdVec3::unit_y()),
			SimdVec3(-1.0f, 1.0f, -1.0f).normalized_or(SimdVec3::unit_y()),
			SimdVec3(1.0f, -2.0f, -0.0001f).normalized_or(SimdVec3::unit_y()),
			SimdVec3(-0.3f, -0.4f, -0.8660254f).normalized_or(SimdVec3::unit_y()),
		};
		for (const SimdVec3 &n : normals) {
			SimdVec3 b1{}, b2{};
			branchless_onb(n, b1, b2);
			CHECK(std::abs(b1.length() - 1.0f) < 1.0e-5f);
			CHECK(std::abs(b2.length() - 1.0f) < 1.0e-5f);
			CHECK(std::abs(SimdVec3::dot(n, b1)) < 1.0e-5f);
			CHECK(std::abs(SimdVec3::dot(n, b2)) < 1.0e-5f);
			CHECK(std::abs(SimdVec3::dot(b1, b2)) < 1.0e-5f);
			CHECK(SimdVec3::dot(SimdVec3::cross(b1, b2), n) > 0.99999f);
		}

		// 2. Verify tangent1 persistence across point-count drop (4 -> 2), tilted normal (45-deg flip),
		// and imported entry with has_tangent1 == 0.
		ManifoldCache cache(32u);
		ContactManifold f0 = make_four_point_manifold(2u, 9u, SubShapeId{1u}, SubShapeId{2u}, 16.0f);
		f0.normal = SimdVec3(0.4f, 0.41f, 0.82f).normalized_or(SimdVec3::unit_y());
		SimdVec3 old_t1{}, old_t2{};
		build_tangent_basis_solver(f0.normal, old_t1, old_t2);
		SimdVec3 expected_world_f = SimdVec3::zero();
		for (uint32_t p = 0u; p < 4u; ++p) {
			expected_world_f += old_t1 * f0.points[p].tangent1_impulse + old_t2 * f0.points[p].tangent2_impulse;
		}
		CHECK(cache.store_impulses_fast(f0));
		cache.finalize_and_swap();

		const CachedManifold *saved = cache.find_read(ManifoldKey{2u, 9u, SubShapeId{1u}, SubShapeId{2u}});
		REQUIRE(saved != nullptr);
		CHECK(saved->has_tangent1 == 1u);
		CHECK(saved->total_tangent_impulse.is_close(expected_world_f, 1.0e-4f));

		// Drop 4 points -> 2 points with identical normal (reuses cached tangent1 without ONB rebuild).
		ContactManifold f_drop = f0;
		f_drop.point_count = 2u;
		dirty_impulses(f_drop, -50.0f);
		CHECK(cache.warm_start_manifold(f_drop) == ContactState::Persisted);
		const SimdVec3 drop_world_f =
			old_t1 * (f_drop.points[0u].tangent1_impulse + f_drop.points[1u].tangent1_impulse) +
			old_t2 * (f_drop.points[0u].tangent2_impulse + f_drop.points[1u].tangent2_impulse);
		CHECK(drop_world_f.is_close(expected_world_f, 1.0e-4f));

		// Flip normal across perpendicular()'s |x| == |y| boundary: world friction vector must be conserved.
		ContactManifold f_flip = f0;
		f_flip.normal = SimdVec3(0.41f, 0.4f, 0.82f).normalized_or(SimdVec3::unit_y());
		SimdVec3 flip_t1{}, flip_t2{};
		build_tangent_basis_solver(f_flip.normal, flip_t1, flip_t2);
		dirty_impulses(f_flip, -50.0f);
		CHECK(cache.warm_start_manifold(f_flip) == ContactState::Persisted);
		SimdVec3 flip_world_f = SimdVec3::zero();
		for (uint32_t p = 0u; p < 4u; ++p) {
			flip_world_f += flip_t1 * f_flip.points[p].tangent1_impulse + flip_t2 * f_flip.points[p].tangent2_impulse;
		}
		const SimdVec3 expected_proj = flip_t1 * SimdVec3::dot(expected_world_f, flip_t1) + flip_t2 * SimdVec3::dot(expected_world_f, flip_t2);
		CHECK(flip_world_f.is_close(expected_proj, 1.0e-4f));

		// Simulate checkpoint import where has_tangent1 == 0: warm-start must still succeed identically.
		boil::spatial::SerializedManifoldEntry imp{};
		imp.key = ManifoldKey{2u, 9u, SubShapeId{1u}, SubShapeId{2u}};
		imp.value = *saved;
		imp.value.tangent1 = SimdVec3::zero();
		imp.value.has_tangent1 = 0u;
		CHECK(cache.import_read_entries(std::span<const boil::spatial::SerializedManifoldEntry>(&imp, 1u)) == ErrorCode::Ok);
		ContactManifold f_imp = f0;
		dirty_impulses(f_imp, 99.0f);
		CHECK(cache.warm_start_manifold(f_imp) == ContactState::Persisted);
		for (uint32_t p = 0u; p < 4u; ++p) {
			CHECK(f_imp.points[p].tangent1_impulse == doctest::Approx(f0.points[p].tangent1_impulse));
			CHECK(f_imp.points[p].tangent2_impulse == doctest::Approx(f0.points[p].tangent2_impulse));
		}
	}
}

// Boil Physics Engine — Layer 4 SpaceBroadphase Unit Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L4_spatial/space_broadphase.hpp"
#include "L4_spatial/space_broadphase_merge.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using boil::BodyHandle;
using boil::CollisionLayer;
using boil::CollisionMask;
using boil::kAllLayersMask;
using boil::core::AlignedBuffer;
using boil::math::SimdDVec3;
using boil::matter::BodyCreateDesc;
using boil::matter::BodyStore;
using boil::matter::MotionType;
using boil::matter::SpacePos;
using boil::spatial::BroadPhasePair;
using boil::spatial::QueryFilter;
using boil::spatial::SpaceBounds;
using boil::spatial::SpaceBroadphase;
using boil::spatial::SpaceRay;
using boil::substrate::JobScheduler;
using boil::substrate::JobSchedulerConfig;

struct SplitMix64 {
	uint64_t state;
	explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
	uint64_t next_u64() noexcept {
		uint64_t z = (state += 0x9E3779B97F4A7C15ull);
		z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
		z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
		return z ^ (z >> 31u);
	}
	double next_double(double lo, double hi) noexcept {
		const double u = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
		return lo + (hi - lo) * u;
	}
};

bool layers_compatible(CollisionLayer la, CollisionMask ma, CollisionLayer lb, CollisionMask mb) noexcept {
	const CollisionMask ba = (la < 64u) ? (1ull << la) : 0ull;
	const CollisionMask bb = (lb < 64u) ? (1ull << lb) : 0ull;
	return (ma & bb) != 0ull && (mb & ba) != 0ull;
}

std::vector<BroadPhasePair> brute_force_pairs(
	const BodyStore &bodies,
	const std::vector<SpaceBounds> &bounds) {
	std::vector<BroadPhasePair> out;
	const auto motion_types = bodies.motion_types();
	const auto active_flags = bodies.active_flags();
	const auto layers = bodies.layers();
	const auto masks = bodies.masks();
	const uint32_t n = static_cast<uint32_t>(bodies.size());

	for (uint32_t a = 0u; a < n; ++a) {
		for (uint32_t b = a + 1u; b < n; ++b) {
			const bool a_static = (motion_types[a] == static_cast<uint8_t>(MotionType::Static));
			const bool b_static = (motion_types[b] == static_cast<uint8_t>(MotionType::Static));
			if (a_static && b_static) {
				continue;
			}
			const bool a_active = (active_flags[a] != 0u);
			const bool b_active = (active_flags[b] != 0u);
			if (!a_active && !b_active) {
				continue;
			}
			if (!layers_compatible(layers[a], masks[a], layers[b], masks[b])) {
				continue;
			}
			if (bounds[a].overlaps(bounds[b])) {
				out.push_back(BroadPhasePair{a, b});
			}
		}
	}
	return out;
}

bool sphere_hits_bounds(const SpacePos &c, double r, const SpaceBounds &b) noexcept {
	const SimdDVec3 d = (c - b.center).abs();
	const SimdDVec3 ex = SimdDVec3::max(d - b.half_extents, SimdDVec3::zero());
	return ex.length_sq() <= r * r;
}

void assert_pairs_match(
	const AlignedBuffer<BroadPhasePair> &actual,
	const std::vector<BroadPhasePair> &expected) {
	REQUIRE(actual.size() == expected.size());
	for (std::size_t i = 0u; i < actual.size(); ++i) {
		CHECK(actual[i].slot_a < actual[i].slot_b);
		CHECK(actual[i] == expected[i]);
		if (i > 0u) {
			const bool strictly_sorted =
				(actual[i - 1u].slot_a < actual[i].slot_a) ||
				(actual[i - 1u].slot_a == actual[i].slot_a && actual[i - 1u].slot_b < actual[i].slot_b);
			CHECK(strictly_sorted);
		}
	}
}

} // namespace

TEST_SUITE("L4_Broadphase") {
	TEST_CASE("QRY01_OracleRecallSerialAndParallelWithMovingBodies") {
		SplitMix64 rng(0xB011'C0DE'1234'5678ull);
		BodyStore bodies;
		std::vector<SpaceBounds> bounds;
		std::vector<BodyHandle> dynamic_handles;
		std::vector<SimdDVec3> dynamic_vels;

		constexpr uint32_t kStaticCount = 500u;
		constexpr uint32_t kDynamicCount = 1000u;
		const int64_t sector_coords[2] = {-1, 0};
		auto add_cluster_body = [&](MotionType mt, bool active, CollisionMask mask) {
			const int64_t sx = sector_coords[rng.next_u64() % 2u];
			const int64_t sy = sector_coords[rng.next_u64() % 2u];
			const double spread = 60.0;
			const double min_h = (mt == MotionType::Static) ? 1.5 : 1.0;
			const double max_h = (mt == MotionType::Static) ? 6.0 : 5.0;
			BodyCreateDesc desc{};
			desc.motion_type = mt;
			desc.start_active = active;
			desc.position = SpacePos::from_cell_and_local(sx, sy, 0, rng.next_double(-spread, spread), rng.next_double(-spread, spread), rng.next_double(-spread, spread));
			desc.layer = static_cast<CollisionLayer>(rng.next_u64() % 8u);
			desc.mask = mask;
			const auto res = bodies.create(desc);
			REQUIRE(res.ok());
			bounds.push_back(SpaceBounds::from_center_extents(desc.position, SimdDVec3(rng.next_double(min_h, max_h), rng.next_double(min_h, max_h), rng.next_double(min_h, max_h))));
			return res.value();
		};
		for (uint32_t i = 0u; i < kStaticCount; ++i) (void)add_cluster_body(MotionType::Static, false, kAllLayersMask);
		for (uint32_t i = 0u; i < kDynamicCount; ++i) {
			const MotionType mt = (i % 10u == 0u) ? MotionType::Kinematic : MotionType::Dynamic;
			dynamic_handles.push_back(add_cluster_body(mt, (i % 13u != 0u), (i % 5u == 0u) ? 0b0000'1111ull : kAllLayersMask));
			dynamic_vels.push_back(SimdDVec3(rng.next_double(-12.0, 12.0), rng.next_double(-12.0, 12.0), rng.next_double(-12.0, 12.0)));
		}

		// Ensure some bodies cross the x = 2048 m sector seam.
		for (uint32_t i = 0u; i < 40u; ++i) {
			const uint32_t slot = bodies.slot_of(dynamic_handles[i]);
			const double offset = (i % 2u == 0u) ? 2047.5 : 2048.5;
			bounds[slot].center = SpacePos::from_cell_and_local(0, 0, 0, offset, static_cast<double>(i % 5u) * 3.0, 0.0);
			bounds[slot].half_extents = SimdDVec3(2.0, 2.0, 2.0);
		}

		SpaceBroadphase bp;
		bp.reserve(bodies.size());
		bp.sync_from_body_store(bodies, bounds);
		bp.optimize();

		CHECK(bp.body_count() == kStaticCount + kDynamicCount);
		CHECK(bp.static_rebuild_count() == 1u);
		CHECK(bp.static_sector_count() >= 1u);
		CHECK(bp.dynamic_sector_count() >= 1u);

		JobSchedulerConfig cfg{};
		cfg.perf_workers = 3u;
		cfg.eff_workers = 1u;
		JobScheduler scheduler(cfg);

		AlignedBuffer<BroadPhasePair> serial_pairs;
		AlignedBuffer<BroadPhasePair> parallel_pairs;

		for (uint32_t tick = 0u; tick < 8u; ++tick) {
			if (tick > 0u) {
				for (uint32_t i = 0u; i < kDynamicCount; ++i) {
					const uint32_t slot = bodies.slot_of(dynamic_handles[i]);
					bounds[slot].center.advance(dynamic_vels[i]);
				}
				bp.sync_from_body_store(bodies, bounds);
			}

			const auto oracle = brute_force_pairs(bodies, bounds);
			REQUIRE(!oracle.empty());

			bp.find_overlapping_pairs(bodies, serial_pairs, nullptr);
			bp.find_overlapping_pairs(bodies, parallel_pairs, &scheduler);

			assert_pairs_match(serial_pairs, oracle);
			assert_pairs_match(parallel_pairs, oracle);
			CHECK(bp.static_rebuild_count() == 1u);
		}

		// Verify query_aabb and query_sphere recall against brute-force oracle.
		const SpaceBounds qbox = SpaceBounds::from_center_extents(
			SpacePos::from_cell_and_local(0, 0, 0, 5.0, -5.0, 2.0),
			SimdDVec3(25.0, 20.0, 18.0));
		const QueryFilter qfilter{};
		std::vector<uint32_t> aabb_hits;
		bp.query_aabb(qbox, qfilter, [&](uint32_t slot) { aabb_hits.push_back(slot); });
		std::sort(aabb_hits.begin(), aabb_hits.end());

		std::vector<uint32_t> aabb_expected;
		for (uint32_t s = 0u; s < bounds.size(); ++s) {
			if (qbox.overlaps(bounds[s])) {
				aabb_expected.push_back(s);
			}
		}
		CHECK(aabb_hits == aabb_expected);

		const SpacePos qcenter = SpacePos::from_cell_and_local(0, 0, 0, 0.0, 0.0, 0.0);
		constexpr double qradius = 30.0;
		std::vector<uint32_t> sphere_hits;
		bp.query_sphere(qcenter, qradius, qfilter, [&](uint32_t slot) { sphere_hits.push_back(slot); });
		std::sort(sphere_hits.begin(), sphere_hits.end());

		std::vector<uint32_t> sphere_expected;
		for (uint32_t s = 0u; s < bounds.size(); ++s) {
			if (sphere_hits_bounds(qcenter, qradius, bounds[s])) {
				sphere_expected.push_back(s);
			}
		}
		CHECK(sphere_hits == sphere_expected);
	}

	TEST_CASE("Interstellar1e15mSubMillimeterPrecision") {
		constexpr int64_t kCellX = 244140625000LL; // 244140625000 * 4096 = 1.0e15 m
		const SpacePos anchor = SpacePos::from_cell_and_local(kCellX, 0, 0, 0.0, 0.0, 0.0);
		const SimdDVec3 half(0.5, 0.5, 0.5);

		BodyStore bodies;
		BodyCreateDesc d0{};
		d0.position = anchor;
		d0.motion_type = MotionType::Static;
		d0.start_active = false;
		const auto h0 = bodies.create(d0).value();
		const uint32_t s0 = bodies.slot_of(h0);

		BodyCreateDesc d1{};
		d1.position = anchor.translated(SimdDVec3(1.001, 0.0, 0.0)); // 1 mm gap
		d1.motion_type = MotionType::Dynamic;
		d1.start_active = true;
		const auto h1 = bodies.create(d1).value();
		const uint32_t s1 = bodies.slot_of(h1);

		std::vector<SpaceBounds> bounds(2u);
		bounds[s0] = SpaceBounds::from_center_extents(d0.position, half);
		bounds[s1] = SpaceBounds::from_center_extents(d1.position, half);

		SpaceBroadphase bp;
		bp.sync_from_body_store(bodies, bounds);

		AlignedBuffer<BroadPhasePair> pairs;
		bp.find_overlapping_pairs(bodies, pairs);
		CHECK(pairs.empty());
		CHECK(bp.static_rebuild_count() == 1u);

		// Move dynamic box to 0.999 m separation (1 mm overlap).
		bounds[s1].center = anchor.translated(SimdDVec3(0.999, 0.0, 0.0));
		bp.sync_from_body_store(bodies, bounds);
		bp.find_overlapping_pairs(bodies, pairs);
		REQUIRE(pairs.size() == 1u);
		CHECK(pairs[0] == BroadPhasePair{std::min(s0, s1), std::max(s0, s1)});
		CHECK(bp.static_rebuild_count() == 1u);

		// Ray query at 10^15 m: exact hit, 1 mm miss, 1 mm short max_t, and 1 mm past front face.
		QueryFilter filter{};
		auto count_ray = [&](const SpaceRay &r) {
			std::vector<uint32_t> hits;
			bp.query_ray(r, filter, [&](uint32_t slot) { hits.push_back(slot); });
			return hits;
		};

		const SpaceRay hit_ray{
			anchor.translated(SimdDVec3(-5.0, 0.0, 0.0)),
			SimdDVec3(1.0, 0.0, 0.0),
			10.0,
		};
		const auto hit_slots = count_ray(hit_ray);
		CHECK(hit_slots.size() == 2u);

		const SpaceRay miss_ray{
			anchor.translated(SimdDVec3(-5.0, 0.501, 0.0)), // 1 mm above top face
			SimdDVec3(1.0, 0.0, 0.0),
			10.0,
		};
		CHECK(count_ray(miss_ray).empty());

		const SpaceRay short_ray{
			anchor.translated(SimdDVec3(-5.0, 0.0, 0.0)),
			SimdDVec3(1.0, 0.0, 0.0),
			4.499, // 1 mm short of s0 front face at x = -0.5
		};
		CHECK(count_ray(short_ray).empty());

		const SpaceRay reach_ray{
			anchor.translated(SimdDVec3(-5.0, 0.0, 0.0)),
			SimdDVec3(1.0, 0.0, 0.0),
			4.501, // 1 mm past s0 front face
		};
		const auto reach_slots = count_ray(reach_ray);
		REQUIRE(reach_slots.size() == 1u);
		CHECK(reach_slots[0] == s0);

		// AABB and sphere precision at 10^15 m.
		std::vector<uint32_t> aabb_miss;
		bp.query_aabb(
			SpaceBounds::from_center_extents(anchor.translated(SimdDVec3(-1.001, 0.0, 0.0)), half),
			filter,
			[&](uint32_t slot) { aabb_miss.push_back(slot); });
		CHECK(aabb_miss.empty());

		std::vector<uint32_t> sphere_hit;
		bp.query_sphere(anchor.translated(SimdDVec3(-0.999, 0.0, 0.0)), 0.5, filter,
			[&](uint32_t slot) { sphere_hit.push_back(slot); });
		REQUIRE(sphere_hit.size() == 1u);
		CHECK(sphere_hit[0] == s0);
	}

	TEST_CASE("ZeroStaticRebuildsAcrossDynamicMotion") {
		BodyStore bodies;
		std::vector<SpaceBounds> bounds;
		std::vector<uint32_t> dyn_slots;

		for (uint32_t i = 0u; i < 100u; ++i) {
			BodyCreateDesc desc{};
			desc.motion_type = MotionType::Static;
			desc.start_active = false;
			desc.position = SpacePos::from_cell_and_local(static_cast<int64_t>(i % 4u), 0, 0,
				static_cast<double>(i) * 3.0, 0.0, 0.0);
			REQUIRE(bodies.create(desc).ok());
			bounds.push_back(SpaceBounds::from_center_extents(desc.position, SimdDVec3(1.0, 1.0, 1.0)));
		}
		for (uint32_t i = 0u; i < 200u; ++i) {
			BodyCreateDesc desc{};
			desc.motion_type = MotionType::Dynamic;
			desc.start_active = true;
			desc.position = SpacePos::from_cell_and_local(static_cast<int64_t>(i % 4u), 0, 0,
				static_cast<double>(i) * 2.0, 1.0, 0.0);
			const auto h = bodies.create(desc).value();
			dyn_slots.push_back(bodies.slot_of(h));
			bounds.push_back(SpaceBounds::from_center_extents(desc.position, SimdDVec3(0.8, 0.8, 0.8)));
		}

		SpaceBroadphase bp;
		bp.sync_from_body_store(bodies, bounds);
		bp.optimize();
		REQUIRE(bp.static_rebuild_count() == 1u);

		// Calling optimize() when clean must not rebuild static tree.
		bp.optimize();
		CHECK(bp.static_rebuild_count() == 1u);

		AlignedBuffer<BroadPhasePair> pairs;
		for (uint32_t tick = 0u; tick < 50u; ++tick) {
			for (uint32_t slot : dyn_slots) {
				// Push bodies across sector boundaries over the 50 ticks.
				bounds[slot].center.advance(SimdDVec3(100.0, 1.5, -0.5));
				bp.update_body(slot, bounds[slot], false, bodies.layers()[slot], bodies.masks()[slot]);
			}
			bp.find_overlapping_pairs(bodies, pairs);
			CHECK(bp.static_rebuild_count() == 1u);
		}
	}

	TEST_CASE("QRY05_LayerMaskFilteringAndIgnoreBody") {
		BodyStore bodies;
		std::vector<SpaceBounds> bounds;
		const SpacePos origin = SpacePos::origin();
		const SpaceBounds unit = SpaceBounds::from_center_extents(origin, SimdDVec3(2.0, 2.0, 2.0));

		// Layer 63 exercises the top bit of the 64-bit CollisionMask.
		auto add_body = [&](MotionType mt, CollisionLayer layer, CollisionMask mask) {
			BodyCreateDesc desc{};
			desc.motion_type = mt;
			desc.start_active = (mt != MotionType::Static);
			desc.position = origin;
			desc.layer = layer;
			desc.mask = mask;
			const auto h = bodies.create(desc).value();
			bounds.push_back(unit);
			return h;
		};

		const BodyHandle h_dyn_high = add_body(MotionType::Dynamic, 63u, (1ull << 62u) | (1ull << 63u));
		const BodyHandle h_sta_62 = add_body(MotionType::Static, 62u, (1ull << 63u));
		const BodyHandle h_sta_1 = add_body(MotionType::Static, 1u, kAllLayersMask);
		const BodyHandle h_kin_2 = add_body(MotionType::Kinematic, 2u, (1ull << 2u));

		SpaceBroadphase bp;
		bp.sync_from_body_store(bodies, bounds);

		AlignedBuffer<BroadPhasePair> pairs;
		bp.find_overlapping_pairs(bodies, pairs);
		REQUIRE(pairs.size() == 1u);
		const uint32_t s_high = bodies.slot_of(h_dyn_high);
		const uint32_t s_62 = bodies.slot_of(h_sta_62);
		CHECK(pairs[0] == BroadPhasePair{std::min(s_high, s_62), std::max(s_high, s_62)});

		QueryFilter f_layer63{};
		f_layer63.layer_mask = (1ull << 63u);
		std::vector<uint32_t> hits;
		bp.query_aabb(unit, f_layer63, [&](uint32_t s) { hits.push_back(s); });
		REQUIRE(hits.size() == 1u);
		CHECK(hits[0] == s_high);

		// Ignore handle and motion-type flags.
		QueryFilter f_ignore{};
		f_ignore.ignore_body = h_dyn_high;
		f_ignore.include_static = false;
		f_ignore.include_dynamic = true;
		f_ignore.include_kinematic = false;
		hits.clear();
		bp.query_aabb(unit, f_ignore, [&](uint32_t s) { hits.push_back(s); });
		CHECK(hits.empty());

		QueryFilter f_kin{};
		f_kin.include_static = false;
		f_kin.include_dynamic = false;
		f_kin.include_kinematic = true;
		hits.clear();
		bp.query_aabb(unit, f_kin, [&](uint32_t s) { hits.push_back(s); });
		REQUIRE(hits.size() == 1u);
		CHECK(hits[0] == bodies.slot_of(h_kin_2));
		(void)h_sta_1;
	}

	TEST_CASE("CrossSectorGiantOverflowBody") {
		BodyStore bodies;
		std::vector<SpaceBounds> bounds;

		// Giant 10 km asteroid (half-extent = 5000 m > kOverflowHalfExtent) spanning sectors -1, 0, +1.
		BodyCreateDesc giant_desc{};
		giant_desc.motion_type = MotionType::Static;
		giant_desc.start_active = false;
		giant_desc.position = SpacePos::origin();
		const auto h_giant = bodies.create(giant_desc).value();
		const uint32_t s_giant = bodies.slot_of(h_giant);
		bounds.push_back(SpaceBounds::from_center_extents(giant_desc.position, SimdDVec3(5000.0, 5000.0, 5000.0)));

		// Place small dynamic bodies in sectors -1, 0, +1 (overlapping) and sector +3 (outside).
		const int64_t xs[4] = {-1, 0, 1, 3};
		uint32_t small_slots[4] = {};
		for (uint32_t i = 0u; i < 4u; ++i) {
			BodyCreateDesc d{};
			d.motion_type = MotionType::Dynamic;
			d.start_active = true;
			d.position = SpacePos::from_cell_and_local(xs[i], 0, 0, 0.0, 0.0, 0.0);
			const auto h = bodies.create(d).value();
			small_slots[i] = bodies.slot_of(h);
			bounds.push_back(SpaceBounds::from_center_extents(d.position, SimdDVec3(2.0, 2.0, 2.0)));
		}

		SpaceBroadphase bp;
		bp.sync_from_body_store(bodies, bounds);
		bp.optimize();
		CHECK(bp.overflow_body_count() == 1u);

		AlignedBuffer<BroadPhasePair> pairs;
		bp.find_overlapping_pairs(bodies, pairs);
		REQUIRE(pairs.size() == 3u);
		for (uint32_t i = 0u; i < 3u; ++i) {
			const BroadPhasePair exp{std::min(s_giant, small_slots[i]), std::max(s_giant, small_slots[i])};
			CHECK(std::find(pairs.begin(), pairs.end(), exp) != pairs.end());
		}

		// Ray piercing through sector +1 hits both the giant asteroid and small_slots[2].
		const SpaceRay r{
			SpacePos::from_cell_and_local(1, 0, 0, -10.0, 0.0, 0.0),
			SimdDVec3(1.0, 0.0, 0.0),
			20.0,
		};
		std::vector<uint32_t> ray_hits;
		bp.query_ray(r, QueryFilter{}, [&](uint32_t s) { ray_hits.push_back(s); });
		std::sort(ray_hits.begin(), ray_hits.end());
		REQUIRE(ray_hits.size() == 2u);
		CHECK(ray_hits[0] == std::min(s_giant, small_slots[2]));
		CHECK(ray_hits[1] == std::max(s_giant, small_slots[2]));

		// Removing the giant body clears overflow.
		bp.remove_body(s_giant);
		CHECK(bp.overflow_body_count() == 0u);
		CHECK(bp.body_count() == 4u);
	}

	TEST_CASE("S2_ParallelBvh4AndSubtreeRefitDeterminism") {
		using boil::geom::Bvh4BuildScratch;
		using boil::geom::Bvh4Tree;
		using boil::geom::LocalBounds;
		using boil::math::SimdVec3;
		using boil::substrate::JobTier;

		SplitMix64 rng(0x52'B744'2027'0001ull);
		constexpr uint32_t kCount = 2000u;
		std::vector<LocalBounds> boxes(kCount);
		for (uint32_t i = 0u; i < kCount; ++i) {
			if (i < 16u) {
				boxes[i] = LocalBounds{SimdVec3::splat(-0.5f), SimdVec3::splat(0.5f)};
			} else if (i == 16u) {
				boxes[i] = LocalBounds::empty();
			} else {
				const SimdVec3 c(
					static_cast<float>(rng.next_double(-40.0, 40.0)),
					static_cast<float>(rng.next_double(-40.0, 40.0)),
					static_cast<float>(rng.next_double(-40.0, 40.0)));
				const SimdVec3 he(
					static_cast<float>(rng.next_double(0.2, 1.8)),
					static_cast<float>(rng.next_double(0.2, 1.8)),
					static_cast<float>(rng.next_double(0.2, 1.8)));
				boxes[i] = LocalBounds{c - he, c + he};
			}
		}

		JobSchedulerConfig cfg_2p4e{};
		cfg_2p4e.perf_workers = 1u;
		cfg_2p4e.eff_workers = 4u;
		JobScheduler sched_2p4e(cfg_2p4e);

		JobSchedulerConfig cfg_6p12e{};
		cfg_6p12e.perf_workers = 5u;
		cfg_6p12e.eff_workers = 12u;
		JobScheduler sched_6p12e(cfg_6p12e);

		Bvh4Tree t_ser, t_2p4e, t_6p12e, t_sah;
		Bvh4BuildScratch sc_ser, sc_2p4e, sc_6p12e;
		REQUIRE(t_ser.build_fast_dynamic(boxes, sc_ser, 8u, nullptr).ok());
		REQUIRE(t_2p4e.build_fast_dynamic(boxes, sc_2p4e, 8u, &sched_2p4e, JobTier::All).ok());
		REQUIRE(t_6p12e.build_fast_dynamic(boxes, sc_6p12e, 8u, &sched_6p12e, JobTier::All).ok());
		REQUIRE(t_sah.build(boxes, 8u).ok());

		// Cross-thread determinism between 2P+4E and 6P+12E parallel MSD builds.
		REQUIRE(t_2p4e.node_count() == t_6p12e.node_count());
		REQUIRE(t_2p4e.item_indices().size() == t_6p12e.item_indices().size());
		for (std::size_t i = 0u; i < t_2p4e.item_indices().size(); ++i) {
			CHECK(t_2p4e.item_indices()[i] == t_6p12e.item_indices()[i]);
		}
		CHECK(t_2p4e.max_depth() == t_6p12e.max_depth());

		auto check_queries = [&](const Bvh4Tree &tree) {
			const LocalBounds qboxes[3] = {
				LocalBounds{SimdVec3(-10.0f, -10.0f, -10.0f), SimdVec3(12.0f, 8.0f, 15.0f)},
				LocalBounds{SimdVec3(-1.0f, -1.0f, -1.0f), SimdVec3(1.0f, 1.0f, 1.0f)},
				LocalBounds{SimdVec3::splat(-std::numeric_limits<float>::infinity()),
					SimdVec3::splat(std::numeric_limits<float>::infinity())},
			};
			for (const LocalBounds &qb : qboxes) {
				std::vector<uint32_t> got, exp;
				tree.query_aabb(qb, [&](uint32_t idx) noexcept {
					if (boxes[idx].is_valid() && qb.overlaps(boxes[idx])) got.push_back(idx);
				});
				for (uint32_t i = 0u; i < kCount; ++i) {
					if (boxes[i].is_valid() && qb.overlaps(boxes[i])) exp.push_back(i);
				}
				std::sort(got.begin(), got.end());
				got.erase(std::unique(got.begin(), got.end()), got.end());
				REQUIRE(got.size() == exp.size());
				for (std::size_t i = 0u; i < exp.size(); ++i) CHECK(got[i] == exp[i]);
			}
		};

		check_queries(t_ser);
		check_queries(t_2p4e);
		check_queries(t_6p12e);
		check_queries(t_sah);

		// Move all boxes and verify parallel zero-atomic subtree refit matches serial + cross-thread determinism.
		for (uint32_t i = 0u; i < kCount; ++i) {
			if (!boxes[i].is_valid()) continue;
			const SimdVec3 d(
				static_cast<float>(rng.next_double(-8.0, 8.0)),
				static_cast<float>(rng.next_double(-8.0, 8.0)),
				static_cast<float>(rng.next_double(-8.0, 8.0)));
			boxes[i] = LocalBounds{boxes[i].min + d, boxes[i].max + d};
		}
		REQUIRE(t_ser.refit(boxes, nullptr).ok());
		REQUIRE(t_2p4e.refit(boxes, &sched_2p4e, JobTier::All).ok());
		REQUIRE(t_6p12e.refit(boxes, &sched_6p12e, JobTier::All).ok());
		REQUIRE(t_sah.refit(boxes, &sched_6p12e, JobTier::All).ok());
		CHECK(t_2p4e.sah_bloat_ratio() == t_6p12e.sah_bloat_ratio());
		CHECK(t_2p4e.root_bounds().min.is_close(t_6p12e.root_bounds().min, 0.0f));
		CHECK(t_2p4e.root_bounds().max.is_close(t_6p12e.root_bounds().max, 0.0f));
		check_queries(t_ser);
		check_queries(t_2p4e);
		check_queries(t_6p12e);
		check_queries(t_sah);

		// Incremental empty sentinel (+inf/-inf) must never trigger finite 6-compare NEON query_aabb.
		{
			std::vector<LocalBounds> tiny(4u, LocalBounds{SimdVec3::splat(-1.0f), SimdVec3::splat(1.0f)});
			Bvh4Tree tiny_tree;
			REQUIRE(tiny_tree.build(tiny, 4u).ok());
			for (uint32_t i = 0u; i < 4u; ++i) {
				tiny[i] = LocalBounds::empty();
				REQUIRE(tiny_tree.refit_item(i, tiny));
			}
			const auto &n0 = tiny_tree.nodes()[0u];
			CHECK((std::isinf(n0.min_x[0u]) && n0.min_x[0u] > 0.0f));
			CHECK((std::isinf(n0.max_x[0u]) && n0.max_x[0u] < 0.0f));
			std::vector<uint32_t> hits;
			tiny_tree.query_aabb(LocalBounds{SimdVec3::splat(-1.0e35f), SimdVec3::splat(1.0e35f)},
				[&](uint32_t idx) noexcept { hits.push_back(idx); });
			CHECK(hits.empty());
		}
	}

	TEST_CASE("S2_PairMergeAlgorithmsExactCanonicalEquality") {
		SplitMix64 rng(0x52'7E46'0000'1234ull);
		const uint32_t chunk_counts[] = {2u, 3u, 5u, 17u, 39u, 127u, 128u, 129u, 157u, 256u};
		for (uint32_t k : chunk_counts) {
			const uint32_t num_slots = (k == 157u) ? 5006u : 1241u;
			const uint32_t total = (k == 157u) ? 264u : 2200u;
			AlignedBuffer<AlignedBuffer<BroadPhasePair>> raw_chunks, sorted_chunks;
			REQUIRE(raw_chunks.try_resize(k) == boil::ErrorCode::Ok);
			REQUIRE(sorted_chunks.try_resize(k) == boil::ErrorCode::Ok);
			std::vector<BroadPhasePair> expected;
			expected.reserve(total);
			for (uint32_t i = 0u; i < total; ++i) {
				const uint32_t a = (i % 7u == 0u) ? 0u : static_cast<uint32_t>(rng.next_u64() % (num_slots - 1u));
				const uint32_t span = std::min<uint32_t>(64u, num_slots - 1u - a);
				const uint32_t b = a + 1u + static_cast<uint32_t>(rng.next_u64() % span);
				const BroadPhasePair p{a, b};
				expected.push_back(p);
				REQUIRE(raw_chunks[i % k].try_push_back(p) == boil::ErrorCode::Ok);
			}
			auto cmp = [](const BroadPhasePair &x, const BroadPhasePair &y) noexcept {
				return ((static_cast<uint64_t>(x.slot_a) << 32u) | x.slot_b) <
				       ((static_cast<uint64_t>(y.slot_a) << 32u) | y.slot_b);
			};
			std::sort(expected.begin(), expected.end(), cmp);
			uint32_t non_empty = 0u;
			for (uint32_t c = 0u; c < k; ++c) {
				if (!raw_chunks[c].empty()) ++non_empty;
				REQUIRE(sorted_chunks[c].try_resize(raw_chunks[c].size()) == boil::ErrorCode::Ok);
				std::copy_n(raw_chunks[c].data(), raw_chunks[c].size(), sorted_chunks[c].data());
				std::sort(sorted_chunks[c].begin(), sorted_chunks[c].end(), cmp);
			}

			std::vector<BroadPhasePair> out_loser(total), out_count(total), out_radix_ch(total), out_radix(total);
			AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> counts;
			AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> ra, rb;

			boil::spatial::bp_detail::loser_tree_merge_pairs(sorted_chunks.span(), non_empty, out_loser.data());
			REQUIRE(boil::spatial::bp_detail::counting_sort_pairs_by_slot_a(raw_chunks.span(), num_slots, counts, out_count.data()));
			REQUIRE(boil::spatial::bp_detail::radix_sort_pairs_from_chunks(raw_chunks.span(), total, num_slots - 1u, ra, rb, out_radix_ch.data()));
			std::copy_n(expected.data(), total, out_radix.data());
			std::reverse(out_radix.begin(), out_radix.end());
			REQUIRE(boil::spatial::bp_detail::radix_sort_pairs_dynamic(out_radix.data(), total, num_slots - 1u, ra, rb));

			CHECK(out_loser == expected);
			CHECK(out_count == expected);
			CHECK(out_radix_ch == expected);
			CHECK(out_radix == expected);
		}
	}

	TEST_CASE("S2_SingleSectorHighVelGridParityAndCrossThreadDeterminism") {
		using boil::substrate::JobTier;

		SplitMix64 rng(0x52'F00D'DEAD'BEEFull);
		BodyStore bodies;
		std::vector<SpaceBounds> bounds;
		std::vector<SimdDVec3> vels;

		// 6 thin static walls forming a 100m cube (HighSpeed geometry).
		constexpr double kHalf = 50.0, kThick = 0.2;
		const struct { double x, y, z, hx, hy, hz; } walls[6] = {
			{0, -kHalf, 0, kHalf, kThick, kHalf}, {0, kHalf, 0, kHalf, kThick, kHalf},
			{0, 0, -kHalf, kHalf, kHalf, kThick}, {0, 0, kHalf, kHalf, kHalf, kThick},
			{-kHalf, 0, 0, kThick, kHalf, kHalf}, {kHalf, 0, 0, kThick, kHalf, kHalf},
		};
		for (const auto &w : walls) {
			BodyCreateDesc d{};
			d.motion_type = MotionType::Static;
			d.start_active = false;
			d.position = SpacePos::from_cell_and_local(0, 0, 0, w.x, w.y, w.z);
			d.layer = 0u;
			d.mask = kAllLayersMask;
			REQUIRE(bodies.create(d).ok());
			bounds.push_back(SpaceBounds::from_center_extents(d.position, SimdDVec3(w.hx, w.hy, w.hz)));
			vels.push_back(SimdDVec3::zero());
		}

		// 1,200 fast dynamic bodies (incl. 40 sleeping, 1 oversized, mixed layers & collision groups).
		constexpr uint32_t kDyn = 1200u;
		std::vector<uint32_t> active_slots;
		std::vector<SpaceBounds> active_bounds;
		for (uint32_t i = 0u; i < kDyn; ++i) {
			const bool sleeping = (i < 40u);
			BodyCreateDesc d{};
			d.motion_type = (i % 25u == 0u) ? MotionType::Kinematic : MotionType::Dynamic;
			d.start_active = !sleeping;
			d.position = SpacePos::from_cell_and_local(0, 0, 0,
				rng.next_double(-46.0, 46.0), rng.next_double(-46.0, 46.0), rng.next_double(-46.0, 46.0));
			d.layer = static_cast<CollisionLayer>(i % 4u);
			d.mask = (i % 7u == 0u) ? 0b0011ull : kAllLayersMask;
			d.collision_group = (i % 19u == 0u) ? 7u : 0u;
			const auto h = bodies.create(d).value();
			const uint32_t slot = bodies.slot_of(h);
			const double he = (i == 100u) ? 20.0 : rng.next_double(0.5, 2.2);
			bounds.push_back(SpaceBounds::from_center_extents(d.position, SimdDVec3(he, he, he)));
			SimdDVec3 v(rng.next_double(-1.0, 1.0), rng.next_double(-1.0, 1.0), rng.next_double(-1.0, 1.0));
			v = v.normalized() * 250.0;
			vels.push_back(sleeping ? SimdDVec3::zero() : v);
			if (!sleeping) {
				active_slots.push_back(slot);
				active_bounds.push_back(bounds.back());
			}
		}

		auto brute_with_groups = [&]() {
			std::vector<BroadPhasePair> out;
			const auto mts = bodies.motion_types();
			const auto act = bodies.active_flags();
			const auto lyr = bodies.layers();
			const auto msk = bodies.masks();
			const auto grp = bodies.collision_groups();
			const uint32_t n = static_cast<uint32_t>(bodies.size());
			for (uint32_t a = 0u; a < n; ++a) {
				for (uint32_t b = a + 1u; b < n; ++b) {
					if (mts[a] == static_cast<uint8_t>(MotionType::Static) &&
					    mts[b] == static_cast<uint8_t>(MotionType::Static)) continue;
					if (act[a] == 0u && act[b] == 0u) continue;
					if (grp[a] != 0u && grp[a] == grp[b]) continue;
					if (!layers_compatible(lyr[a], msk[a], lyr[b], msk[b])) continue;
					if (bounds[a].overlaps(bounds[b])) out.push_back(BroadPhasePair{a, b});
				}
			}
			return out;
		};

		JobSchedulerConfig c_2p4e{}; c_2p4e.perf_workers = 1u; c_2p4e.eff_workers = 4u;
		JobSchedulerConfig c_6p12e{}; c_6p12e.perf_workers = 5u; c_6p12e.eff_workers = 12u;
		JobScheduler s_2p4e(c_2p4e), s_6p12e(c_6p12e);

		SpaceBroadphase bp;
		bp.sync_from_body_store(bodies, bounds);
		bp.optimize(&s_6p12e, JobTier::All);

		AlignedBuffer<BroadPhasePair> p_1t, p_2p4e, p_6p12e;
		for (uint32_t tick = 0u; tick < 5u; ++tick) {
			for (uint32_t i = 0u; i < active_slots.size(); ++i) {
				const uint32_t s = active_slots[i];
				bounds[s].center.advance(vels[s] * (1.0 / 60.0));
				if (std::abs(bounds[s].center.lx) > 46.0) vels[s] = SimdDVec3(-vels[s].x(), vels[s].y(), vels[s].z());
				if (std::abs(bounds[s].center.ly) > 46.0) vels[s] = SimdDVec3(vels[s].x(), -vels[s].y(), vels[s].z());
				if (std::abs(bounds[s].center.lz) > 46.0) vels[s] = SimdDVec3(vels[s].x(), vels[s].y(), -vels[s].z());
				active_bounds[i] = bounds[s];
			}
			bp.update_active_bounds_batch(bodies, active_slots, active_bounds, {}, &s_6p12e, JobTier::All, true);
			bp.optimize(&s_6p12e, JobTier::All);

			const auto oracle = brute_with_groups();
			REQUIRE(!oracle.empty());
			bp.find_overlapping_pairs(bodies, p_1t, nullptr);
			bp.find_overlapping_pairs(bodies, p_2p4e, &s_2p4e, JobTier::All);
			bp.find_overlapping_pairs(bodies, p_6p12e, &s_6p12e, JobTier::All);

			assert_pairs_match(p_1t, oracle);
			assert_pairs_match(p_2p4e, oracle);
			assert_pairs_match(p_6p12e, oracle);
		}
		CHECK(bp.static_rebuild_count() == 1u);
		CHECK(bp.dynamic_sector_count() == 1u);
	}
}

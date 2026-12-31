// Boil Physics Engine — Layer 4 SpaceBroadphase Unit Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L4_spatial/space_broadphase.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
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
}

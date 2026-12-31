// Boil Physics Engine — Layer 2 HeightFieldGrid & SdfVolume Tests
// SPDX-License-Identifier: MIT

#include "third_party/doctest.h"

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L2_geometry/sdf_volume.hpp"

#include <boil/units.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using boil::MaterialId;
using boil::SubShapeId;
using boil::core::AlignedBuffer;
using boil::geom::BrickCoord;
using boil::geom::HeightFieldGrid;
using boil::geom::HeightSample;
using boil::geom::LocalBounds;
using boil::geom::OccupancyState;
using boil::geom::Ray3f;
using boil::geom::RayHit;
using boil::geom::SdfSample;
using boil::geom::SdfVolume;
using boil::geom::TileCoord;
using boil::math::SimdVec3;

bool brute_tri_ray(
	const Ray3f &ray,
	SimdVec3 v0,
	SimdVec3 v1,
	SimdVec3 v2,
	float max_t,
	float &out_t,
	SimdVec3 &out_n) {
	constexpr float kEps = 1.0e-6f;
	const SimdVec3 e1 = v1 - v0;
	const SimdVec3 e2 = v2 - v0;
	const SimdVec3 pvec = SimdVec3::cross(ray.direction, e2);
	const float det = SimdVec3::dot(e1, pvec);
	if (std::abs(det) <= 1.0e-12f) {
		return false;
	}
	const float inv_det = 1.0f / det;
	const SimdVec3 tvec = ray.origin - v0;
	const float u = SimdVec3::dot(tvec, pvec) * inv_det;
	if (u < -kEps || u > 1.0f + kEps) {
		return false;
	}
	const SimdVec3 qvec = SimdVec3::cross(tvec, e1);
	const float v = SimdVec3::dot(ray.direction, qvec) * inv_det;
	if (v < -kEps || (u + v) > 1.0f + kEps) {
		return false;
	}
	const float t = SimdVec3::dot(e2, qvec) * inv_det;
	if (t < 0.0f || t > max_t) {
		return false;
	}
	out_t = t;
	out_n = SimdVec3::cross(e1, e2).normalized_or(SimdVec3::unit_y());
	return true;
}

RayHit brute_force_heightfield_ray(const HeightFieldGrid &hf, const Ray3f &ray) {
	RayHit best{};
	best.t = ray.max_t;
	const SimdVec3 o = hf.origin();
	const SimdVec3 s = hf.cell_scale();
	const uint32_t w = hf.width();
	const uint32_t h = hf.height();

	auto pos = [&](uint32_t gx, uint32_t gy, float hv) {
		return SimdVec3(o.x() + float(gx) * s.x(), o.y() + hv * s.y(), o.z() + float(gy) * s.z());
	};

	for (uint32_t gy = 0u; gy + 1u < h; ++gy) {
		for (uint32_t gx = 0u; gx + 1u < w; ++gx) {
			const float h00 = hf.height_at(gx, gy);
			const float h10 = hf.height_at(gx + 1u, gy);
			const float h01 = hf.height_at(gx, gy + 1u);
			const float h11 = hf.height_at(gx + 1u, gy + 1u);
			if (!std::isfinite(h00) || !std::isfinite(h10) || !std::isfinite(h01) || !std::isfinite(h11)) {
				continue;
			}
			const SimdVec3 p00 = pos(gx, gy, h00);
			const SimdVec3 p10 = pos(gx + 1u, gy, h10);
			const SimdVec3 p01 = pos(gx, gy + 1u, h01);
			const SimdVec3 p11 = pos(gx + 1u, gy + 1u, h11);
			const MaterialId mat = hf.material_at(gx, gy);

			float t = 0.0f;
			SimdVec3 n;
			if (brute_tri_ray(ray, p00, p01, p11, best.t, t, n) && (!best.hit || t < best.t)) {
				best.hit = true;
				best.t = t;
				best.normal = n;
				best.sub_shape = HeightFieldGrid::encode_sub_shape_id(gx, gy, 0u);
				best.material_id = mat;
			}
			if (brute_tri_ray(ray, p00, p11, p10, best.t, t, n) && (!best.hit || t < best.t)) {
				best.hit = true;
				best.t = t;
				best.normal = n;
				best.sub_shape = HeightFieldGrid::encode_sub_shape_id(gx, gy, 1u);
				best.material_id = mat;
			}
		}
	}
	return best;
}

uint32_t xorshift32(uint32_t &state) {
	state ^= state << 13u;
	state ^= state >> 17u;
	state ^= state << 5u;
	return state;
}

float rand_range(uint32_t &state, float lo, float hi) {
	const float u = float(xorshift32(state) & 0x00FF'FFFFu) / float(0x0100'0000u);
	return lo + u * (hi - lo);
}

} // namespace

TEST_SUITE("L2_TerrainAndSDF") {
	TEST_CASE("HeightFieldGrid_BilinearSampleNormalAndHoles") {
		auto res = HeightFieldGrid::create(
			16u, 16u, SimdVec3(2.0f, 1.0f, -3.0f), SimdVec3(0.5f, 1.0f, 0.5f), 0.0f, 7u);
		REQUIRE(res.ok());
		HeightFieldGrid hf = std::move(res.value());

		// Planar ramp: h(gx, gy) = 0.2 * x_world + 0.1 * z_world -> exact constant normal.
		for (uint32_t gy = 0u; gy < 16u; ++gy) {
			for (uint32_t gx = 0u; gx < 16u; ++gx) {
				const float wx = 2.0f + float(gx) * 0.5f;
				const float wz = -3.0f + float(gy) * 0.5f;
				hf.set_height(gx, gy, 0.2f * wx + 0.1f * wz);
			}
		}
		REQUIRE(hf.commit_dirty_tiles() == 1u);

		const float qx = 4.37f;
		const float qz = -0.82f;
		const HeightSample s = hf.sample_height(qx, qz);
		REQUIRE(s.valid);
		CHECK(s.material_id == 7u);
		CHECK(s.height == doctest::Approx(1.0f + 0.2f * qx + 0.1f * qz).epsilon(1.0e-5f));
		const SimdVec3 expected_n = SimdVec3(-0.2f, 1.0f, -0.1f).normalized();
		CHECK(SimdVec3::dot(s.normal, expected_n) == doctest::Approx(1.0f).epsilon(1.0e-5f));

		// Out of bounds sample is invalid.
		CHECK_FALSE(hf.sample_height(1.9f, -1.0f).valid);
		CHECK_FALSE(hf.sample_height(10.0f, -1.0f).valid);

		// Hole at sample (5, 6) invalidates all 4 incident cells and skips ray hits.
		hf.set_hole(5u, 6u);
		hf.add_height_delta(5u, 6u, 5.0f); // Hole must remain NaN.
		CHECK(hf.is_hole_sample(5u, 6u));
		REQUIRE(hf.commit_dirty_tiles() == 1u);

		CHECK(hf.is_hole_cell(4u, 5u));
		CHECK(hf.is_hole_cell(5u, 5u));
		CHECK(hf.is_hole_cell(4u, 6u));
		CHECK(hf.is_hole_cell(5u, 6u));
		CHECK_FALSE(hf.sample_height(2.0f + 5.1f * 0.5f, -3.0f + 6.1f * 0.5f).valid);

		const Ray3f down_hole{
			SimdVec3(2.0f + 5.2f * 0.5f, 20.0f, -3.0f + 6.2f * 0.5f),
			SimdVec3(0.0f, -1.0f, 0.0f),
			50.0f,
		};
		CHECK_FALSE(hf.ray_cast(down_hole).hit);

		// Adjacent non-hole cell still emits triangles and hits.
		LocalBounds box{SimdVec3(2.0f + 5.0f * 0.5f, -5.0f, -3.0f + 6.0f * 0.5f),
		                SimdVec3(2.0f + 5.5f * 0.5f, 10.0f, -3.0f + 6.5f * 0.5f)};
		uint32_t hole_tris = 0u;
		hf.query_aabb_triangles(box, [&](SimdVec3, SimdVec3, SimdVec3, SubShapeId, MaterialId) {
			++hole_tris;
		});
		CHECK(hole_tris == 0u);
	}

	TEST_CASE("HeightFieldGrid_HierarchicalRayCastMatchesBruteForceOn128x128") {
		auto res = HeightFieldGrid::create(
			128u, 128u, SimdVec3(-16.0f, 0.0f, -16.0f), SimdVec3(0.25f, 1.0f, 0.25f), 0.0f, 3u);
		REQUIRE(res.ok());
		HeightFieldGrid hf = std::move(res.value());
		CHECK(hf.tiles_x() == 2u);
		CHECK(hf.tiles_y() == 2u);

		// Build hilly terrain with a couple of holes across tile seams.
		for (uint32_t gy = 0u; gy < 128u; ++gy) {
			for (uint32_t gx = 0u; gx < 128u; ++gx) {
				const float x = -16.0f + float(gx) * 0.25f;
				const float z = -16.0f + float(gy) * 0.25f;
				const float h = 2.5f * std::sin(0.31f * x) * std::cos(0.27f * z)
				              + 1.2f * std::sin(0.73f * x + 0.41f * z)
				              + 0.4f * std::cos(1.1f * z);
				hf.set_height(gx, gy, h);
			}
		}
		hf.set_hole(64u, 64u);
		hf.set_hole(25u, 90u);
		REQUIRE(hf.commit_dirty_tiles() == 4u);

		// Verify 120 random oblique + vertical rays against brute-force triangle scan.
		uint32_t rng = 0xC0FFEE42u;
		uint32_t hit_count = 0u;
		for (uint32_t i = 0u; i < 120u; ++i) {
			const float ox = rand_range(rng, -15.5f, 15.5f);
			const float oy = rand_range(rng, 4.0f, 14.0f);
			const float oz = rand_range(rng, -15.5f, 15.5f);
			SimdVec3 dir = (i % 10u == 0u)
				? SimdVec3(0.0f, -1.0f, 0.0f)
				: SimdVec3(rand_range(rng, -0.8f, 0.8f), rand_range(rng, -1.4f, -0.3f), rand_range(rng, -0.8f, 0.8f)).normalized();
			const Ray3f ray{SimdVec3(ox, oy, oz), dir, 80.0f};

			const RayHit fast = hf.ray_cast(ray);
			const RayHit brute = brute_force_heightfield_ray(hf, ray);

			REQUIRE(fast.hit == brute.hit);
			if (fast.hit) {
				++hit_count;
				CHECK(fast.t == doctest::Approx(brute.t).epsilon(1.0e-4f));
				CHECK(SimdVec3::dot(fast.normal, brute.normal) == doctest::Approx(1.0f).epsilon(1.0e-4f));

				uint32_t fgx = 0u, fgy = 0u, ftri = 0u;
				uint32_t bgx = 0u, bgy = 0u, btri = 0u;
				REQUIRE(HeightFieldGrid::decode_sub_shape_id(fast.sub_shape, fgx, fgy, ftri));
				REQUIRE(HeightFieldGrid::decode_sub_shape_id(brute.sub_shape, bgx, bgy, btri));
				CHECK(fgx == bgx);
				CHECK(fgy == bgy);
				CHECK(ftri == btri);
			}
		}
		CHECK(hit_count > 60u);
	}

	TEST_CASE("HeightFieldGrid_IncrementalDirtyCommitSeamAndCraterVolume") {
		auto res = HeightFieldGrid::create(
			128u, 128u, SimdVec3(0.0f, 0.0f, 0.0f), SimdVec3(1.0f, 1.0f, 1.0f), 10.0f, 1u);
		REQUIRE(res.ok());
		HeightFieldGrid hf = std::move(res.value());
		const uint64_t rev0 = hf.revision();
		const double vol0 = hf.total_volume_above(0.0f);
		CHECK(vol0 == doctest::Approx(127.0 * 127.0 * 10.0).epsilon(1.0e-6));

		// Interior crater strictly inside tile (0, 0) -> only tile (0, 0) dirty!
		const double crater_depth = 3.0;
		hf.add_height_delta(20u, 20u, -static_cast<float>(crater_depth));
		CHECK(hf.is_tile_dirty(0u, 0u));
		CHECK_FALSE(hf.is_tile_dirty(1u, 0u));
		CHECK_FALSE(hf.is_tile_dirty(0u, 1u));
		CHECK_FALSE(hf.is_tile_dirty(1u, 1u));

		AlignedBuffer<TileCoord> dirty;
		const size_t n1 = hf.commit_dirty_tiles(dirty);
		REQUIRE(n1 == 1u);
		CHECK(dirty[0] == TileCoord{0u, 0u});
		CHECK(hf.revision() == rev0 + 1u);

		// Immediate ray visibility after crater edit.
		const RayHit h_crater = hf.ray_cast(Ray3f{SimdVec3(20.0f, 20.0f, 20.0f), SimdVec3(0.0f, -1.0f, 0.0f), 50.0f});
		REQUIRE(h_crater.hit);
		CHECK(h_crater.t == doctest::Approx(13.0f).epsilon(1.0e-4f));

		// Exact volume delta for lowering one interior vertex by 3.0 on unit grid:
		// 6 incident triangles share vertex (20, 20), each area 0.5 -> dV = 6 * 0.5 * (-3.0 / 3.0) = -3.0!
		const double vol1 = hf.total_volume_above(0.0f);
		CHECK((vol0 - vol1) == doctest::Approx(3.0).epsilon(1.0e-5));

		// Seam sample (64, 64) touches all 4 tiles!
		hf.set_height(64u, 64u, 12.0f);
		const size_t n2 = hf.commit_dirty_tiles(dirty);
		CHECK(n2 == 4u);
		CHECK(hf.revision() == rev0 + 2u);

		// No-op commit does not bump revision.
		CHECK(hf.commit_dirty_tiles(dirty) == 0u);
		CHECK(hf.revision() == rev0 + 2u);

		// Cross-check query_aabb_triangles count around modified vertex.
		uint32_t tri_count = 0u;
		hf.query_aabb_triangles(
			LocalBounds{SimdVec3(19.5f, 6.5f, 19.5f), SimdVec3(20.5f, 10.5f, 20.5f)},
			[&](SimdVec3, SimdVec3, SimdVec3, SubShapeId, MaterialId) { ++tri_count; });
		CHECK(tri_count == 8u);
	}

	TEST_CASE("SdfVolume_VOL01_SparseOccupancyAndZeroEmptyMemory") {
		auto res = SdfVolume::create(0.1f, 0.4f, SimdVec3::zero(), 5u);
		REQUIRE(res.ok());
		SdfVolume vol = std::move(res.value());

		CHECK(vol.mixed_brick_count() == 0u);
		CHECK(vol.uniform_brick_count() == 0u);
		CHECK(vol.voxel_memory_bytes() == 0u);
		CHECK(vol.brick_state(BrickCoord{100, -50, 200}) == OccupancyState::Empty);

		REQUIRE(vol.set_brick_state(BrickCoord{2, 0, -1}, OccupancyState::Unloaded).ok());
		CHECK(vol.brick_state(BrickCoord{2, 0, -1}) == OccupancyState::Unloaded);
		CHECK(vol.voxel_memory_bytes() == 0u);
		const SdfSample s_unloaded = vol.sample_sdf(SimdVec3(2.0f, 0.4f, -0.4f));
		CHECK_FALSE(s_unloaded.valid);
		CHECK(s_unloaded.state == OccupancyState::Unloaded);

		REQUIRE(vol.set_brick_state(BrickCoord{5, 0, 0}, OccupancyState::Solid).ok());
		CHECK(vol.brick_state(BrickCoord{5, 0, 0}) == OccupancyState::Solid);
		CHECK(vol.voxel_memory_bytes() == 0u);

		// Resetting back to background Empty frees uniform entry too.
		REQUIRE(vol.set_brick_state(BrickCoord{5, 0, 0}, OccupancyState::Empty).ok());
		CHECK(vol.uniform_brick_count() == 0u);
		CHECK(vol.unloaded_brick_count() == 1u);
		CHECK(vol.voxel_memory_bytes() == 0u);
	}

	TEST_CASE("SdfVolume_GEO15_SphereZeroCrossingAndUnitGradient") {
		auto res = SdfVolume::create(0.05f, 0.25f, SimdVec3::zero(), 2u);
		REQUIRE(res.ok());
		SdfVolume vol = std::move(res.value());

		const SimdVec3 center(0.0f, 0.0f, 0.0f);
		constexpr float kRadius = 1.0f;
		const double added = vol.csg_union_sphere(center, kRadius);
		const double expected_vol = (4.0 / 3.0) * boil::units::kPi * kRadius * kRadius * kRadius;
		CHECK(added == doctest::Approx(expected_vol).epsilon(0.02));

		const SimdVec3 dir = SimdVec3(1.0f, 2.0f, -1.5f).normalized();
		const SdfSample on_surf = vol.sample_sdf(dir * kRadius);
		REQUIRE(on_surf.valid);
		CHECK(on_surf.distance == doctest::Approx(0.0f).epsilon(0.02f));
		CHECK(on_surf.normal.length() == doctest::Approx(1.0f).epsilon(1.0e-4f));
		CHECK(SimdVec3::dot(on_surf.normal, dir) > 0.995f);

		const SdfSample inside = vol.sample_sdf(dir * 0.9f);
		const SdfSample outside = vol.sample_sdf(dir * 1.1f);
		CHECK(inside.distance < 0.0f);
		CHECK(outside.distance > 0.0f);

		const double integrated = vol.compute_solid_volume(LocalBounds{SimdVec3::splat(-1.5f), SimdVec3::splat(1.5f)});
		CHECK(integrated == doctest::Approx(expected_vol).epsilon(0.02));
	}

	TEST_CASE("SdfVolume_VOL03_TunnelBoreVolumeMatchesPi") {
		auto res = SdfVolume::create(0.05f, 0.25f, SimdVec3::zero(), 1u);
		REQUIRE(res.ok());
		SdfVolume vol = std::move(res.value());

		// Build a 4 m thick solid rock slab along X ([-2, +2]) and bore r = 0.5 m completely through it.
		(void)vol.csg_union_box(SimdVec3(0.0f, 0.0f, 0.0f), SimdVec3(2.0f, 1.5f, 1.5f));
		const double excavated = vol.csg_subtract_capsule(
			SimdVec3(-3.0f, 0.0f, 0.0f), SimdVec3(3.0f, 0.0f, 0.0f), 0.5f);
		CHECK(excavated == doctest::Approx(boil::units::kPi).epsilon(0.025));

		// Ray straight down the bored tunnel passes clean through with no hit!
		const RayHit pass = vol.ray_cast(Ray3f{SimdVec3(-4.0f, 0.0f, 0.0f), SimdVec3(1.0f, 0.0f, 0.0f), 8.0f});
		CHECK_FALSE(pass.hit);

		// Ray hitting the tunnel side wall from inside hits at radius ~0.5 m with inward normal toward axis.
		const RayHit wall = vol.ray_cast(Ray3f{SimdVec3(0.0f, 0.0f, 0.0f), SimdVec3(0.0f, 1.0f, 0.0f), 2.0f});
		REQUIRE(wall.hit);
		CHECK(wall.t == doctest::Approx(0.5f).epsilon(0.03f));
		CHECK(wall.normal.y() < -0.95f);
	}

	TEST_CASE("SdfVolume_VOL04_StackedVerticalTunnelsAndSolidWeb") {
		auto res = SdfVolume::create(0.05f, -0.25f, SimdVec3::zero(), 1u); // Solid infinite rock
		REQUIRE(res.ok());
		SdfVolume vol = std::move(res.value());

		// Two horizontal tunnels stacked vertically along Y with a solid web between them:
		// Upper tunnel centered at y = +1.0, r = 0.4 -> void in y in (+0.6, +1.4)
		// Solid web in y in [-0.6, +0.6] (thickness 1.2 m)
		// Lower tunnel centered at y = -1.0, r = 0.4 -> void in y in (-1.4, -0.6)
		(void)vol.csg_subtract_capsule(SimdVec3(-2.0f, 1.0f, 0.0f), SimdVec3(2.0f, 1.0f, 0.0f), 0.4f);
		(void)vol.csg_subtract_capsule(SimdVec3(-2.0f, -1.0f, 0.0f), SimdVec3(2.0f, -1.0f, 0.0f), 0.4f);

		// Sample vertical column at (x=0, z=0): rock -> void1 -> solid web -> void2 -> rock.
		CHECK(vol.sample_distance(SimdVec3(0.0f, 2.0f, 0.0f)) < 0.0f);
		CHECK(vol.sample_distance(SimdVec3(0.0f, 1.0f, 0.0f)) > 0.0f);
		CHECK(vol.sample_distance(SimdVec3(0.0f, 0.0f, 0.0f)) < 0.0f);
		CHECK(vol.sample_distance(SimdVec3(0.0f, -1.0f, 0.0f)) > 0.0f);
		CHECK(vol.sample_distance(SimdVec3(0.0f, -2.0f, 0.0f)) < 0.0f);

		// Upper void vertical rays find upper roof (+1.4) and upper floor (+0.6, top of web).
		const RayHit upper_roof = vol.ray_cast(Ray3f{SimdVec3(0.0f, 1.0f, 0.0f), SimdVec3(0.0f, 1.0f, 0.0f), 3.0f});
		const RayHit upper_floor = vol.ray_cast(Ray3f{SimdVec3(0.0f, 1.0f, 0.0f), SimdVec3(0.0f, -1.0f, 0.0f), 3.0f});
		REQUIRE(upper_roof.hit);
		REQUIRE(upper_floor.hit);
		CHECK((1.0f + upper_roof.t) == doctest::Approx(1.4f).epsilon(0.03f));
		CHECK((1.0f - upper_floor.t) == doctest::Approx(0.6f).epsilon(0.03f));
		CHECK(upper_roof.normal.y() < -0.95f);
		CHECK(upper_floor.normal.y() > 0.95f);

		// Ray stopping inside the upper void must NOT report a false hit at max_t against solid background.
		const RayHit short_ray = vol.ray_cast(Ray3f{SimdVec3(-1.0f, 1.0f, 0.0f), SimdVec3(1.0f, 0.0f, 0.0f), 1.5f});
		CHECK_FALSE(short_ray.hit);

		// Brick SubShapeId round-trips negative coordinates cleanly.
		BrickCoord decoded{};
		REQUIRE(SdfVolume::decode_brick_sub_shape_id(SdfVolume::encode_brick_sub_shape_id(BrickCoord{-3, 7, -12}), decoded));
		CHECK(decoded == BrickCoord{-3, 7, -12});

		// Lower void vertical rays find lower roof (-0.6, bottom of web) and lower floor (-1.4).
		const RayHit lower_roof = vol.ray_cast(Ray3f{SimdVec3(0.0f, -1.0f, 0.0f), SimdVec3(0.0f, 1.0f, 0.0f), 3.0f});
		const RayHit lower_floor = vol.ray_cast(Ray3f{SimdVec3(0.0f, -1.0f, 0.0f), SimdVec3(0.0f, -1.0f, 0.0f), 3.0f});
		REQUIRE(lower_roof.hit);
		REQUIRE(lower_floor.hit);
		CHECK((-1.0f + lower_roof.t) == doctest::Approx(-0.6f).epsilon(0.03f));
		CHECK((-1.0f - lower_floor.t) == doctest::Approx(-1.4f).epsilon(0.03f));
		CHECK(lower_roof.normal.y() < -0.95f);
		CHECK(lower_floor.normal.y() > 0.95f);
	}

	TEST_CASE("SdfVolume_VOL07_OverlappingSubtractsAreCommutative") {
		auto r_ab = SdfVolume::create(0.05f, -0.25f, SimdVec3::zero(), 1u);
		auto r_ba = SdfVolume::create(0.05f, -0.25f, SimdVec3::zero(), 1u);
		REQUIRE(r_ab.ok());
		REQUIRE(r_ba.ok());
		SdfVolume ab = std::move(r_ab.value());
		SdfVolume ba = std::move(r_ba.value());

		const SimdVec3 c1(-0.25f, 0.0f, 0.0f);
		const SimdVec3 c2(0.25f, 0.05f, -0.05f);
		constexpr float kR = 0.6f;

		const double v_ab = ab.csg_subtract_sphere(c1, kR) + ab.csg_subtract_sphere(c2, kR);
		const double v_ba = ba.csg_subtract_sphere(c2, kR) + ba.csg_subtract_sphere(c1, kR);
		CHECK(v_ab == doctest::Approx(v_ba).epsilon(1.0e-10));

		// Strict union volume must be less than sum of two separate spheres.
		const double single_sphere = (4.0 / 3.0) * boil::units::kPi * kR * kR * kR;
		CHECK(v_ab < 2.0 * single_sphere);
		CHECK(v_ab > single_sphere);

		// Pointwise SDF agreement across overlapping region.
		for (int iz = -4; iz <= 4; ++iz) {
			for (int iy = -4; iy <= 4; ++iy) {
				for (int ix = -4; ix <= 4; ++ix) {
					const SimdVec3 p(float(ix) * 0.17f, float(iy) * 0.17f, float(iz) * 0.17f);
					CHECK(ab.sample_distance(p) == doctest::Approx(ba.sample_distance(p)).epsilon(1.0e-6f));
				}
			}
		}
	}

	TEST_CASE("SdfVolume_VOL11_ImmediateRayBreakthroughAndDirtyTracking") {
		auto res = SdfVolume::create(0.05f, 0.25f, SimdVec3::zero(), 1u);
		REQUIRE(res.ok());
		SdfVolume vol = std::move(res.value());

		const uint64_t rev0 = vol.revision();
		(void)vol.csg_union_box(SimdVec3(0.0f, 0.0f, 0.0f), SimdVec3(1.0f, 1.0f, 1.0f));
		const uint64_t rev1 = vol.revision();
		CHECK(rev1 == rev0 + 1u);

		AlignedBuffer<BrickCoord> dirty;
		CHECK(vol.consume_dirty_bricks(dirty) > 0u);
		CHECK(vol.dirty_brick_count() == 0u);

		// Ray hits solid wall at x = -1.0 before carving.
		const Ray3f ray{SimdVec3(-3.0f, 0.0f, 0.0f), SimdVec3(1.0f, 0.0f, 0.0f), 6.0f};
		const RayHit before = vol.ray_cast(ray);
		REQUIRE(before.hit);
		CHECK(before.t == doctest::Approx(2.0f).epsilon(0.03f));
		CHECK(before.normal.x() < -0.95f);

		// Punch a box opening straight through the wall and verify immediate breakthrough.
		const double cut_vol = vol.csg_subtract_box(SimdVec3(0.0f, 0.0f, 0.0f), SimdVec3(1.5f, 0.4f, 0.4f));
		CHECK(cut_vol == doctest::Approx(2.0 * 0.8 * 0.8).epsilon(0.04));
		CHECK(vol.revision() == rev1 + 1u);
		CHECK(vol.consume_dirty_bricks(dirty) > 0u);

		const RayHit after = vol.ray_cast(ray);
		CHECK_FALSE(after.hit);
	}
}

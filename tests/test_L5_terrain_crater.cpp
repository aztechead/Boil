// Boil Physics Engine — Layer 5 DeformableTerrain Cratering & Excavation Tests
// SPDX-License-Identifier: MIT

#include "third_party/doctest.h"

#include "L0_core/soa_buffer.hpp"
#include "L0_core/telemetry.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L2_geometry/sdf_volume.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L3_matter/material_table.hpp"
#include "L3_matter/space_coord.hpp"
#include "L5_domains/terrain/deformable_terrain.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

using boil::MaterialId;
using boil::ShapeHandle;
using boil::TerrainHandle;
using boil::core::AlignedBuffer;
using boil::core::StepPhase;
using boil::core::StepTelemetryRecorder;
using boil::geom::HeightFieldGrid;
using boil::geom::Ray3f;
using boil::geom::RayHit;
using boil::geom::SdfVolume;
using boil::math::SimdVec3;
using boil::matter::DirtyTerrainRegion;
using boil::matter::ImpactEvent;
using boil::matter::MaterialTable;
using boil::matter::PhysicsMaterial;
using boil::matter::SpacePos;
using boil::terrain::CraterParams;
using boil::terrain::CraterResult;
using boil::terrain::DeformableTerrain;
using boil::terrain::SdfCarveResult;

PhysicsMaterial make_soil(float hardness_pa, float compaction, float angle_of_repose_rad) {
	PhysicsMaterial mat{};
	mat.hardness = hardness_pa;
	mat.compaction = compaction;
	mat.angle_of_repose_rad = angle_of_repose_rad;
	return mat;
}

ImpactEvent make_impact(
	double x,
	double y,
	double z,
	float kinetic_energy_j,
	float footprint_radius_m,
	MaterialId material_id = boil::kDefaultMaterialId,
	SpacePos origin = SpacePos::origin()) {
	ImpactEvent ev{};
	ev.world_point = origin.translated(boil::math::SimdDVec3(x, y, z));
	ev.normal = SimdVec3::unit_y();
	ev.kinetic_energy = kinetic_energy_j;
	ev.footprint_radius = footprint_radius_m;
	ev.terrain_material = material_id;
	return ev;
}

float max_patch_slope(const HeightFieldGrid &hf, uint32_t gx0, uint32_t gx1, uint32_t gy0, uint32_t gy1) {
	const SimdVec3 s = hf.cell_scale();
	const float dist_diag = std::hypot(s.x(), s.z());
	float worst = 0.0f;
	for (uint32_t gy = gy0; gy <= gy1; ++gy) {
		for (uint32_t gx = gx0; gx <= gx1; ++gx) {
			const float h = hf.height_at(gx, gy);
			if (gx + 1u <= gx1) {
				worst = std::max(worst, std::abs(hf.height_at(gx + 1u, gy) - h) * s.y() / s.x());
			}
			if (gy + 1u <= gy1) {
				worst = std::max(worst, std::abs(hf.height_at(gx, gy + 1u) - h) * s.y() / s.z());
			}
			if (gx + 1u <= gx1 && gy + 1u <= gy1) {
				worst = std::max(worst, std::abs(hf.height_at(gx + 1u, gy + 1u) - h) * s.y() / dist_diag);
				worst = std::max(worst, std::abs(hf.height_at(gx + 1u, gy) - hf.height_at(gx, gy + 1u)) * s.y() / dist_diag);
			}
		}
	}
	return worst;
}

} // namespace

TEST_SUITE("L5_DeformableTerrain") {
	TEST_CASE("SubThresholdImpactNoDeformation") {
		auto hf_res = HeightFieldGrid::create(65u, 65u, SimdVec3::zero(), SimdVec3(1.0f, 1.0f, 1.0f), 10.0f);
		REQUIRE(hf_res.ok());
		HeightFieldGrid hf = std::move(hf_res.value());

		MaterialTable mats;
		const auto soil_res = mats.register_material(make_soil(2.0e4f, 0.2f, 0.6f));
		REQUIRE(soil_res.ok());

		CraterParams params{};
		params.energy_threshold_j = 100.0f;
		DeformableTerrain terrain(hf, mats, SpacePos::origin(), nullptr, params);

		const uint64_t rev_before = hf.revision();
		const double vol_before = hf.total_volume_above(0.0f);

		AlignedBuffer<DirtyTerrainRegion> dirty;
		const CraterResult cr = terrain.apply_impact(make_impact(32.0, 10.0, 32.0, 99.5f, 0.8f, soil_res.value()), &dirty);
		CHECK_FALSE(cr.deformed);
		CHECK(cr.dirty_tiles == 0u);
		CHECK(cr.excavated_volume == 0.0);
		CHECK(cr.rim_deposited_volume == 0.0);
		CHECK(cr.new_revision == rev_before);
		CHECK(hf.revision() == rev_before);
		CHECK(dirty.empty());
		CHECK(hf.height_at(32u, 32u) == doctest::Approx(10.0f));
		CHECK(hf.total_volume_above(0.0f) == doctest::Approx(vol_before).epsilon(1.0e-6));
	}

	TEST_CASE("SizeAndSpeedScaling") {
		MaterialTable mats;
		const auto soil_res = mats.register_material(make_soil(5.0e3f, 0.15f, 0.7f));
		const auto rock_res = mats.register_material(make_soil(5.0e5f, 0.15f, 0.7f));
		REQUIRE(soil_res.ok());
		REQUIRE(rock_res.ok());

		CraterParams params{};
		params.energy_threshold_j = 20.0f;
		params.radius_scale = 0.6f;
		params.depth_ratio = 0.35f;
		params.max_crater_radius = 20.0f;
		params.max_crater_depth = 8.0f;
		params.talus_relax_iters = 2u;

		auto run_case = [&](float mass_kg, float speed_ms, float footprint_r, MaterialId mat_id, float &out_center_drop) {
			auto hf_res = HeightFieldGrid::create(129u, 129u, SimdVec3::zero(), SimdVec3(0.5f, 1.0f, 0.5f), 20.0f);
			REQUIRE(hf_res.ok());
			HeightFieldGrid hf = std::move(hf_res.value());
			DeformableTerrain terrain(hf, mats, SpacePos::origin(), nullptr, params);
			const float ke = 0.5f * mass_kg * speed_ms * speed_ms;
			const CraterResult res = terrain.apply_impact(make_impact(32.0, 20.0, 32.0, ke, footprint_r, mat_id));
			REQUIRE(res.deformed);
			out_center_drop = 20.0f - hf.height_at(64u, 64u);
			return res;
		};

		float drop_small_slow = 0.0f;
		float drop_small_fast = 0.0f;
		float drop_large_fast = 0.0f;
		float drop_rock_fast = 0.0f;

		const CraterResult small_slow = run_case(10.0f, 15.0f, 0.4f, soil_res.value(), drop_small_slow);
		const CraterResult small_fast = run_case(10.0f, 60.0f, 0.4f, soil_res.value(), drop_small_fast);
		const CraterResult large_fast = run_case(80.0f, 60.0f, 1.5f, soil_res.value(), drop_large_fast);
		const CraterResult rock_fast = run_case(80.0f, 60.0f, 1.5f, rock_res.value(), drop_rock_fast);

		CHECK(small_fast.radius > small_slow.radius);
		CHECK(small_fast.depth > small_slow.depth);
		CHECK(drop_small_fast > drop_small_slow);

		CHECK(large_fast.radius > small_fast.radius);
		CHECK(large_fast.depth > small_fast.depth);
		CHECK(drop_large_fast > drop_small_fast);

		CHECK(large_fast.radius > rock_fast.radius);
		CHECK(large_fast.depth > rock_fast.depth);
		CHECK(drop_large_fast > drop_rock_fast);
	}

	TEST_CASE("VolumeConservationAndCompaction") {
		MaterialTable mats;
		const auto unconsolidated_res = mats.register_material(make_soil(1.0e4f, 0.0f, 0.8f));
		const auto compacted_res = mats.register_material(make_soil(1.0e4f, 0.25f, 0.8f));
		REQUIRE(unconsolidated_res.ok());
		REQUIRE(compacted_res.ok());

		CraterParams params{};
		params.energy_threshold_j = 50.0f;
		params.radius_scale = 1.0f;
		params.depth_ratio = 0.35f;
		params.rim_outer_factor = 1.6f;
		params.max_crater_radius = 16.0f;
		params.max_crater_depth = 6.0f;
		params.talus_relax_iters = 4u;

		SUBCASE("ZeroCompactionExactConservationNonUniformScale") {
			auto hf_res = HeightFieldGrid::create(129u, 129u, SimdVec3(-10.0f, 2.0f, -10.0f), SimdVec3(0.75f, 1.25f, 0.5f), 20.0f);
			REQUIRE(hf_res.ok());
			HeightFieldGrid hf = std::move(hf_res.value());
			DeformableTerrain terrain(hf, mats, SpacePos::origin(), nullptr, params);

			const double vol_before = hf.total_volume_above(0.0f);
			const CraterResult res = terrain.apply_impact(make_impact(25.0, 27.0, 20.0, 5.0e5f, 0.5f, unconsolidated_res.value()));
			const double vol_after = hf.total_volume_above(0.0f);

			REQUIRE(res.deformed);
			CHECK(res.excavated_volume > 10.0);
			CHECK(res.rim_deposited_volume == doctest::Approx(res.excavated_volume).epsilon(1.0e-4));
			CHECK(std::abs(vol_after - vol_before) < 1.0e-3);
		}

		SUBCASE("QuarterCompactionVolumeLoss") {
			auto hf_res = HeightFieldGrid::create(129u, 129u, SimdVec3::zero(), SimdVec3(1.0f, 1.0f, 1.0f), 20.0f);
			REQUIRE(hf_res.ok());
			HeightFieldGrid hf = std::move(hf_res.value());
			DeformableTerrain terrain(hf, mats, SpacePos::origin(), nullptr, params);

			const double vol_before = hf.total_volume_above(0.0f);
			const CraterResult res = terrain.apply_impact(make_impact(64.0, 20.0, 64.0, 8.0e5f, 0.5f, compacted_res.value()));
			const double vol_after = hf.total_volume_above(0.0f);

			REQUIRE(res.deformed);
			REQUIRE(res.excavated_volume > 20.0);
			const double expected_loss = 0.25 * res.excavated_volume;
			CHECK(res.rim_deposited_volume == doctest::Approx(0.75 * res.excavated_volume).epsilon(1.0e-4));
			CHECK(std::abs((vol_before - vol_after) - expected_loss) < 1.0e-3);
		}
	}

	TEST_CASE("OneSpatialTruthImmediateRayVisibility") {
		auto hf_res = HeightFieldGrid::create(129u, 129u, SimdVec3::zero(), SimdVec3(1.0f, 1.0f, 1.0f), 20.0f);
		REQUIRE(hf_res.ok());
		HeightFieldGrid hf = std::move(hf_res.value());

		// Build a raised ridge plateau (y = 24.0) spanning x in [30, 38], sloping to 20.0 outside.
		for (uint32_t gz = 16u; gz <= 48u; ++gz) {
			for (uint32_t gx = 24u; gx <= 44u; ++gx) {
				float fx = 1.0f;
				if (gx < 30u) {
					fx = static_cast<float>(gx - 24u) / 6.0f;
				} else if (gx > 38u) {
					fx = static_cast<float>(44u - gx) / 6.0f;
				}
				const float dz = std::abs(static_cast<float>(gz) - 32.0f) / 16.0f;
				const float fz = std::clamp(1.0f - dz * dz, 0.0f, 1.0f);
				hf.set_height(gx, gz, 20.0f + 4.0f * fx * fz);
			}
		}
		REQUIRE(hf.commit_dirty_tiles() > 0u);

		MaterialTable mats;
		const auto soil_res = mats.register_material(make_soil(1.0e4f, 0.45f, 0.9f));
		REQUIRE(soil_res.ok());

		CraterParams params{};
		params.energy_threshold_j = 50.0f;
		params.radius_scale = 0.8f;
		params.depth_ratio = 0.65f;
		params.rim_outer_factor = 1.65f;
		params.max_crater_radius = 10.0f;
		params.max_crater_depth = 6.0f;
		params.talus_relax_iters = 0u;

		DeformableTerrain terrain(hf, mats, SpacePos::origin(), nullptr, params);
		const uint64_t rev_before = hf.revision();

		// Horizontal ray right below the ridge crest (y = 23.0 < 24.0).
		const Ray3f horiz_ray{SimdVec3(12.0f, 23.0f, 32.0f), SimdVec3(1.0f, 0.0f, 0.0f), 100.0f};
		const RayHit hit_before = hf.ray_cast(horiz_ray);
		REQUIRE(hit_before.hit);
		const float hit_x_before = horiz_ray.origin.x() + hit_before.t;
		CHECK(hit_x_before < 29.0f);

		// Blast a crater breaching the front half of the ridge (centered at x = 30, z = 32).
		AlignedBuffer<DirtyTerrainRegion> dirty;
		const CraterResult cr = terrain.apply_impact(make_impact(30.0, 24.0, 32.0, 5.0e6f, 1.0f, soil_res.value()), &dirty);
		REQUIRE(cr.deformed);
		CHECK(cr.dirty_tiles > 0u);
		CHECK(cr.new_revision > rev_before);
		CHECK(hf.revision() == cr.new_revision);
		CHECK(dirty.size() == cr.dirty_tiles);

		// Re-cast identical ray immediately: passes through the newly carved crater bowl and hits opposite wall.
		const RayHit hit_after = hf.ray_cast(horiz_ray);
		REQUIRE(hit_after.hit);
		const float hit_x_after = horiz_ray.origin.x() + hit_after.t;
		CHECK(hit_x_after > 32.0f);
		CHECK(hit_x_after > hit_x_before + 4.0f);
		CHECK(hit_after.normal.x() < 0.0f);

		// Downward ray at crater center reflects the excavated bowl floor immediately.
		const RayHit down_hit = hf.ray_cast(Ray3f{SimdVec3(30.0f, 40.0f, 32.0f), SimdVec3(0.0f, -1.0f, 0.0f), 100.0f});
		REQUIRE(down_hit.hit);
		CHECK((40.0f - down_hit.t) < 20.5f);
	}

	TEST_CASE("TalusAngleOfRepose") {
		auto hf_res = HeightFieldGrid::create(65u, 65u, SimdVec3::zero(), SimdVec3(1.0f, 1.0f, 1.0f), 10.0f);
		REQUIRE(hf_res.ok());
		HeightFieldGrid hf = std::move(hf_res.value());

		// Steep vertical plateau tower in the middle.
		for (uint32_t gy = 28u; gy <= 36u; ++gy) {
			for (uint32_t gx = 28u; gx <= 36u; ++gx) {
				hf.set_height(gx, gy, 20.0f);
			}
		}
		REQUIRE(hf.commit_dirty_tiles() > 0u);

		MaterialTable mats;
		DeformableTerrain terrain(hf, mats);

		const float angle_rad = 0.5235988f; // 30 degrees
		const float max_slope = std::tan(angle_rad);
		const float slope_before = max_patch_slope(hf, 12u, 52u, 12u, 52u);
		const double vol_before = hf.total_volume_above(0.0f);
		REQUIRE(slope_before > 5.0f);

		const size_t dirty = terrain.relax_talus_patch(8, 56, 8, 56, max_slope, 80u);
		CHECK(dirty > 0u);
		const float slope_after = max_patch_slope(hf, 8u, 56u, 8u, 56u);
		const double vol_after = hf.total_volume_above(0.0f);

		CHECK(slope_after < slope_before * 0.2f);
		CHECK(slope_after <= max_slope + 0.05f);
		CHECK(std::abs(vol_after - vol_before) < 1.0e-3);
	}

	TEST_CASE("SdfTunnelAndCraterCarving") {
		auto hf_res = HeightFieldGrid::create(32u, 32u, SimdVec3::zero(), SimdVec3(1.0f, 1.0f, 1.0f), 0.0f);
		REQUIRE(hf_res.ok());
		HeightFieldGrid hf = std::move(hf_res.value());
		MaterialTable mats;

		DeformableTerrain unattached(hf, mats);
		const SdfCarveResult none = unattached.carve_tunnel_sdf(SimdVec3::zero(), SimdVec3(4.0f, 0.0f, 0.0f), 1.5f);
		CHECK_FALSE(none.carved);
		CHECK(none.excavated_volume == 0.0);
		CHECK(none.new_revision == 0u);

		// Infinite solid rock volume (negative background value).
		auto sdf_res = SdfVolume::create(0.5f, -2.0f, SimdVec3(-16.0f, -16.0f, -16.0f));
		REQUIRE(sdf_res.ok());
		SdfVolume sdf = std::move(sdf_res.value());

		const uint64_t rev0 = sdf.revision();
		unattached.attach_sdf(&sdf);

		// Carve horizontal capsule tunnel along +X.
		const float r_tunnel = 2.0f;
		const float len = 8.0f;
		const SdfCarveResult tunnel = unattached.carve_tunnel_sdf(
			SimdVec3(-4.0f, 0.0f, 0.0f), SimdVec3(4.0f, 0.0f, 0.0f), r_tunnel);
		REQUIRE(tunnel.carved);
		CHECK(tunnel.new_revision > rev0);
		const double pi = 3.14159265358979323846;
		const double expected_tunnel_vol = pi * r_tunnel * r_tunnel * len + (4.0 / 3.0) * pi * r_tunnel * r_tunnel * r_tunnel;
		CHECK(tunnel.excavated_volume == doctest::Approx(expected_tunnel_vol).epsilon(0.12));

		// Ray along tunnel centerline exits at the far hemispherical cap (x = +6.0).
		const RayHit tunnel_ray = sdf.ray_cast(Ray3f{SimdVec3(-3.0f, 0.0f, 0.0f), SimdVec3(1.0f, 0.0f, 0.0f), 20.0f});
		REQUIRE(tunnel_ray.hit);
		CHECK(tunnel_ray.t == doctest::Approx(9.0f).epsilon(0.08));

		// Carve spherical cavern offset away from the tunnel.
		const float r_cavern = 2.5f;
		const SdfCarveResult cavern = unattached.carve_crater_sdf(SimdVec3(0.0f, 8.0f, 0.0f), r_cavern);
		REQUIRE(cavern.carved);
		CHECK(cavern.new_revision > tunnel.new_revision);
		const double expected_sphere_vol = (4.0 / 3.0) * pi * r_cavern * r_cavern * r_cavern;
		CHECK(cavern.excavated_volume == doctest::Approx(expected_sphere_vol).epsilon(0.12));
		CHECK(sdf.sample_distance(SimdVec3(0.0f, 8.0f, 0.0f)) > 1.0f);
		CHECK(sdf.sample_distance(SimdVec3(0.0f, 4.0f, 0.0f)) < 0.0f);
	}

	TEST_CASE("ProcessImpactsBatchAndInterstellarOrigin") {
		auto hf_res = HeightFieldGrid::create(129u, 129u, SimdVec3::zero(), SimdVec3(1.0f, 1.0f, 1.0f), 15.0f);
		REQUIRE(hf_res.ok());
		HeightFieldGrid hf = std::move(hf_res.value());
		MaterialTable mats;
		const auto soil_res = mats.register_material(make_soil(1.0e4f, 0.2f, 0.65f));
		REQUIRE(soil_res.ok());

		const SpacePos far_origin = SpacePos::from_cell_and_local(1000, 0, -500, 12.5, 0.0, -7.25);
		StepTelemetryRecorder telemetry;
		telemetry.begin_step();
		const TerrainHandle th = TerrainHandle::make(3u, 1u);
		const ShapeHandle sh = ShapeHandle::make(7u, 2u);
		DeformableTerrain terrain(hf, mats, far_origin, nullptr, CraterParams{}, th, sh);
		terrain.set_telemetry(&telemetry);

		const ImpactEvent events[3] = {
			make_impact(64.0, 15.0, 64.0, 10.0f, 0.5f, soil_res.value(), far_origin),
			make_impact(40.0, 15.0, 40.0, 2.0e5f, 0.6f, soil_res.value(), far_origin),
			make_impact(90.0, 15.0, 90.0, 4.0e5f, 0.8f, soil_res.value(), far_origin),
		};
		AlignedBuffer<DirtyTerrainRegion> dirty;
		AlignedBuffer<CraterResult> results;
		const size_t deformed = terrain.process_impacts(events, &dirty, &results);
		telemetry.end_step();

		CHECK(deformed == 2u);
		REQUIRE(results.size() == 3u);
		CHECK_FALSE(results[0].deformed);
		CHECK(results[1].deformed);
		CHECK(results[2].deformed);
		CHECK(results[2].new_revision > results[1].new_revision);
		CHECK(hf.height_at(40u, 40u) < 15.0f);
		CHECK(hf.height_at(90u, 90u) < 15.0f);
		CHECK(hf.height_at(64u, 64u) == doctest::Approx(15.0f));
		CHECK_FALSE(dirty.empty());
		for (const DirtyTerrainRegion &reg : dirty) {
			CHECK(reg.terrain == th);
			CHECK(reg.shape == sh);
		}
		CHECK(telemetry.phase_ns(StepPhase::Terrain) > 0u);
	}

	TEST_CASE("LocalCraterLatencyBenchmark256x256") {
		auto hf_res = HeightFieldGrid::create(256u, 256u, SimdVec3::zero(), SimdVec3(1.0f, 1.0f, 1.0f), 20.0f);
		REQUIRE(hf_res.ok());
		HeightFieldGrid hf = std::move(hf_res.value());

		MaterialTable mats;
		const auto soil_res = mats.register_material(make_soil(1.0e4f, 0.2f, 0.6f));
		REQUIRE(soil_res.ok());

		CraterParams params{};
		params.energy_threshold_j = 50.0f;
		params.radius_scale = 0.6f;
		params.depth_ratio = 0.35f;
		params.rim_outer_factor = 1.45f;
		params.max_crater_radius = 16.0f;
		params.max_crater_depth = 6.0f;
		params.talus_relax_iters = 3u;

		DeformableTerrain terrain(hf, mats, SpacePos::origin(), nullptr, params);
		AlignedBuffer<DirtyTerrainRegion> dirty;
		(void)dirty.try_reserve(16u);

		// Warm up reusable scratch buffers.
		const CraterResult warm = terrain.apply_impact(make_impact(32.0, 20.0, 32.0, 3.0e5f, 0.8f, soil_res.value()), &dirty);
		REQUIRE(warm.deformed);

		constexpr uint32_t kIters = 20u;
		uint64_t total_ns = 0u, max_ns = 0u;
		for (uint32_t i = 0u; i < kIters; ++i) {
			dirty.clear();
			// Mix interior and tile-seam (64, 128, 192) impacts across the 4x4 tile grid.
			const double px = (i % 2u == 0u) ? (64.0 * static_cast<double>(1u + (i / 2u) % 3u)) : (32.0 + static_cast<double>((i % 4u) * 56u));
			const double pz = (i % 2u == 0u) ? (64.0 * static_cast<double>(1u + (i / 6u) % 3u)) : (32.0 + static_cast<double>(((i / 4u) % 4u) * 56u));
			const ImpactEvent ev = make_impact(px, 20.0, pz, 5.0e5f, 0.8f, soil_res.value());
			const uint64_t t0 = boil::core::now_ns();
			const CraterResult res = terrain.apply_impact(ev, &dirty);
			const uint64_t dt = boil::core::now_ns() - t0;
			REQUIRE(res.deformed);
			total_ns += dt;
			max_ns = std::max(max_ns, dt);
		}
		const double avg_ms = static_cast<double>(total_ns) / (static_cast<double>(kIters) * 1.0e6);
		const double max_ms = static_cast<double>(max_ns) / 1.0e6;
		std::printf("  [BENCH] 256x256 crater latency: avg=%.4f ms, max=%.4f ms (%u craters)\n", avg_ms, max_ms, kIters);
		CHECK(avg_ms < 1.0);
		CHECK(max_ms < 1.0);
	}
}

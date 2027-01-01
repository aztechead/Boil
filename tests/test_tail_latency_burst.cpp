// Boil Physics Engine — Track 1 Tail-Latency, Crater Salvo & Broadphase Regression Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/job_scheduler_hetero.hpp"
#include "L1_substrate/thermal_governor.hpp"
#include "L2_geometry/bvh4.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L3_matter/material_table.hpp"
#include "L3_matter/space_coord.hpp"
#include "L4_spatial/manifold_cache.hpp"
#include "L4_spatial/space_broadphase.hpp"
#include "L4_spatial/spatial_types.hpp"
#include "L5_domains/rigid/constraint_solver.hpp"
#include "L5_domains/terrain/crater_batch.hpp"
#include "L5_domains/terrain/deformable_terrain.hpp"
#include "L6_world/crater_stage.hpp"
#include "L6_world/ejecta_pool.hpp"
#include "L6_world/world_impl.hpp"

#include <boil/boil.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using namespace boil;

struct SplitMix {
	uint64_t s = 0xD1B54A32D192ED03ull;
	uint32_t next_u32() noexcept {
		uint64_t z = (s += 0x9E3779B97F4A7C15ull);
		z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
		z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
		return static_cast<uint32_t>((z ^ (z >> 31u)) & 0xFFFFFFFFull);
	}
	float uniform(float lo, float hi) noexcept {
		return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f);
	}
};

constexpr uint64_t kFnvOffset = 14695981039346656037ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

[[nodiscard]] uint64_t hash_hf(const geom::HeightFieldGrid &hf) noexcept {
	uint64_t h = kFnvOffset;
	const float *data = hf.heights_data();
	const std::size_t n = hf.sample_count();
	for (std::size_t i = 0u; i < n; ++i) {
		const uint32_t bits = std::bit_cast<uint32_t>(data[i]);
		for (uint32_t b = 0u; b < 4u; ++b) {
			h ^= (bits >> (b * 8u)) & 0xFFu;
			h *= kFnvPrime;
		}
	}
	return h;
}

[[nodiscard]] bool all_hf_finite(const geom::HeightFieldGrid &hf) noexcept {
	const float *data = hf.heights_data();
	for (std::size_t i = 0u; i < hf.sample_count(); ++i) {
		if (!std::isfinite(data[i])) return false;
	}
	return true;
}

[[nodiscard]] spatial::ContactManifold make_manifold_at(
	uint32_t slot_a, uint32_t slot_b, SubShapeId sub_a, SubShapeId sub_b,
	math::SimdVec3 rel_pt, float impulse) noexcept {
	spatial::ContactManifold m{};
	m.slot_a = slot_a;
	m.slot_b = slot_b;
	m.sub_a = sub_a;
	m.sub_b = sub_b;
	m.normal = math::SimdVec3::unit_y();
	m.point_count = 1u;
	m.points[0].local_a = rel_pt;
	m.points[0].local_b = rel_pt;
	m.points[0].normal_impulse = impulse;
	m.points[0].feature_id = 42u;
	return m;
}

[[nodiscard]] uint64_t run_salvo_scenario(uint32_t width, uint32_t perf_workers, uint32_t eff_workers, uint32_t tile_budget) {
	substrate::JobSchedulerConfig cfg{};
	cfg.perf_workers = perf_workers;
	cfg.eff_workers = eff_workers;
	substrate::JobScheduler sched(cfg);

	const float scale = 2.0f;
	auto hf_res = geom::HeightFieldGrid::create(width, width, math::SimdVec3::zero(), math::SimdVec3(scale, 1.0f, scale), 10.0f);
	REQUIRE(hf_res.ok());
	geom::HeightFieldGrid hf = std::move(hf_res.value());

	matter::MaterialTable mats;
	matter::PhysicsMaterial soil{};
	soil.hardness = 1.5e4f;
	soil.compaction = 0.2f;
	soil.angle_of_repose_rad = 0.6f;
	const MaterialId mat_id = mats.register_material(soil).value();

	terrain::CraterParams params{};
	params.energy_threshold_j = 50.0f;
	params.radius_scale = 0.25f;
	params.depth_ratio = 0.35f;
	params.rim_outer_factor = 1.45f;
	params.max_crater_radius = 12.0f;
	params.max_crater_depth = 6.0f;
	params.talus_relax_iters = 3u;

	const float extent = static_cast<float>(width - 1u) * scale;
	SplitMix rng;
	rng.s = 0x123456789ABCDEF0ull;
	std::vector<matter::ImpactEvent> impacts(64u);
	for (uint32_t i = 0u; i < 64u; ++i) {
		float wx = 0.0f, wz = 0.0f;
		if (i < 16u) {
			wx = 20.0f + static_cast<float>(i % 4u) * 5.0f;
			wz = 20.0f + static_cast<float>(i / 4u) * 5.0f;
		} else {
			wx = rng.uniform(16.0f, extent - 16.0f);
			wz = rng.uniform(16.0f, extent - 16.0f);
		}
		matter::ImpactEvent ev{};
		ev.world_point = matter::SpacePos::from_dvec3(math::SimdDVec3(wx, 10.0, wz));
		ev.normal = math::SimdVec3::unit_y();
		ev.kinetic_energy = rng.uniform(5.0e5f, 8.0e6f);
		ev.normal_impulse = 1000.0f;
		ev.footprint_radius = rng.uniform(0.5f, 2.0f);
		ev.impactor_slot = 100u + i;
		ev.terrain_slot = 0u;
		ev.terrain_material = mat_id;
		impacts[i] = ev;
	}

	terrain::CraterBatchScratch scratch;
	scratch.ops.clear();
	for (const auto &ev : impacts) {
		terrain::PreparedCraterOp op{};
		if (terrain::prepare_crater_op(hf, mats, matter::SpacePos::origin(), params, ev, true, op)) {
			REQUIRE(scratch.ops.try_push_back(op) == ErrorCode::Ok);
		}
	}
	terrain::build_crater_clusters(scratch.ops, scratch);
	REQUIRE(!scratch.clusters.empty());

	const uint32_t rescans_init = hf.global_bounds_rescan_count();
	const double vol_before = hf.total_volume_above(-100.0f);
	double total_exc = 0.0, total_rim = 0.0;
	for (const auto &cl : scratch.clusters.span()) {
		const auto ops_span = scratch.ops.span().subspan(cl.op_begin, cl.op_count);
		const auto cres = terrain::apply_crater_cluster_deferred(hf, params, ops_span, cl, scratch);
		if (cres.deformed) {
			total_exc += cres.excavated_volume;
			total_rim += cres.rim_deposited_volume;
		}
	}
	core::AlignedBuffer<geom::TileCoord> dirty;
	while (hf.dirty_tile_count() > 0u) {
		(void)terrain::commit_crater_batch_tiles(hf, &sched, tile_budget, dirty);
	}
	CHECK(hf.dirty_tile_count() == 0u);
	// Monotonically expanding craters (lowering min_y, raising max_y) trigger 0 full global rescans!
	CHECK(hf.global_bounds_rescan_count() == rescans_init);
	CHECK(all_hf_finite(hf));
	const double vol_after = hf.total_volume_above(-100.0f);
	CHECK(std::abs((vol_after - vol_before) - (total_rim - total_exc)) < 1.0e-2);
	return hash_hf(hf);
}

} // namespace

TEST_SUITE("Track1_TailLatencyBurst") {
	TEST_CASE("ThermalGovernorNotificationNoDeadlockAndPerfTierProbe") {
		substrate::ThermalGovernor gov{};
		CHECK(substrate::test_thermal_observer_notification_roundtrip());
		// Ensure repeated notifications never deadlock the serial observer queue.
		CHECK(substrate::test_thermal_observer_notification_roundtrip());
		const auto budget = gov.evaluate_budget(substrate::PowerMode::Balanced, true);
		CHECK(budget.velocity_solver_iters == 12u);
		CHECK(budget.position_solver_iters == 3u);
		CHECK_FALSE(budget.allow_all_core_fanout);

		const auto &names = substrate::probe_perf_tier_names();
		CHECK(names.level0[0] != '\0');
		// Refcounted NSActivity acquire/release roundtrip.
		substrate::acquire_latency_activity();
		substrate::acquire_latency_activity();
		substrate::release_latency_activity();
		substrate::release_latency_activity();

		// Frame-active spin window + selective os_sync wakeup correctness across repeated frames.
		substrate::JobScheduler sched{};
		for (uint32_t frame = 0u; frame < 8u; ++frame) {
			substrate::FrameActiveWindowGuard guard(sched);
			std::atomic<uint64_t> sum{0u};
			sched.parallel_for(256u, 8u, [&](uint32_t b, uint32_t e) {
				uint64_t s = 0u;
				for (uint32_t i = b; i < e; ++i) s += i + 1u;
				sum.fetch_add(s, std::memory_order_relaxed);
			}, substrate::JobTier::Performance);
			CHECK(sum.load() == (256ull * 257ull) / 2ull);
		}
	}

	TEST_CASE("ConstraintSolverFinalizeReactionsPreventsIter0OvershootBreak") {
		auto run_case = [](bool finalize_each_iter) -> std::pair<float, bool> {
			matter::LocalSolverBody bodies[2]{};
			bodies[0].pos = math::SimdVec3::zero();
			bodies[0].motion_type = 0u; // static
			bodies[1].pos = math::SimdVec3(0.0f, 1.0f, 0.0f);
			bodies[1].vel = math::SimdVec3(0.0f, -10.0f, 0.0f);
			bodies[1].inv_mass = 1.0f;
			bodies[1].inv_inertia_diag = math::SimdVec3::splat(1.0f);
			bodies[1].world_inv_inertia = math::SimdMat44::identity();
			bodies[1].motion_type = 2u; // dynamic

			rigid::ConstraintEntry entry{};
			entry.desc.kind = rigid::ConstraintKind::Point;
			entry.desc.enabled = true;
			entry.desc.body_a = 0u;
			entry.desc.body_b = 1u;
			entry.desc.local_pos_a = math::SimdVec3(0.0f, 1.0f, 0.0f);
			entry.desc.local_pos_b = math::SimdVec3::zero();
			// Break threshold sits below the synthetic iter-0 overshoot (12 N*s / dt) but above settled load (5 N*s / dt).
			constexpr float kDt = 1.0f / 60.0f;
			entry.desc.break_force = 8.0f / kDt;
			entry.desc.break_torque = 1.0e20f;

			std::span<matter::LocalSolverBody> lb(bodies, 2u);
			std::span<rigid::ConstraintEntry> lc(&entry, 1u);
			rigid::ConstraintSolver::begin_step_reactions(lc);
			rigid::ConstraintSolver::setup_velocity_constraints(lb, lc, kDt);

			// Inject an unconverged iter-0 spike, then relax to steady state before finalizing.
			entry.point.total_lambda = math::SimdVec3(0.0f, 12.0f, 0.0f);
			rigid::ConstraintSolver::solve_velocity(lb, lc, 0u, finalize_each_iter);
			// Settled converged reaction drops to 5 N*s (< 8 N*s threshold).
			entry.point.total_lambda = math::SimdVec3(0.0f, 5.0f, 0.0f);
			rigid::ConstraintSolver::solve_velocity(lb, lc, 0u, finalize_each_iter);
			if (!finalize_each_iter) {
				rigid::ConstraintSolver::finalize_reactions(lb, lc);
			}
			core::AlignedBuffer<ConstraintHandle> broken;
			(void)rigid::ConstraintSolver::check_breakage(lc, kDt, broken);
			return {entry.reaction.peak_substep_impulse, entry.reaction.broken};
		};

		const auto [buggy_peak, buggy_broken] = run_case(true);
		const auto [fixed_peak, fixed_broken] = run_case(false);
		CHECK(buggy_peak == doctest::Approx(12.0f));
		CHECK(buggy_broken);
		CHECK(fixed_peak == doctest::Approx(5.0f));
		CHECK_FALSE(fixed_broken);
	}

	TEST_CASE("SubCellCraterBowlRimVolumeConservation") {
		auto hf_res = geom::HeightFieldGrid::create(65u, 65u, math::SimdVec3::zero(), math::SimdVec3(2.0f, 1.0f, 2.0f), 10.0f);
		REQUIRE(hf_res.ok());
		geom::HeightFieldGrid hf = std::move(hf_res.value());

		matter::MaterialTable mats;
		matter::PhysicsMaterial soil{};
		soil.hardness = 1.0e5f;
		soil.compaction = 0.2f;
		soil.angle_of_repose_rad = 0.7f;
		const MaterialId mat_id = mats.register_material(soil).value();

		terrain::CraterParams params{};
		params.energy_threshold_j = 10.0f;
		params.radius_scale = 0.1f;
		params.depth_ratio = 0.4f;
		params.rim_outer_factor = 1.45f;
		params.max_crater_radius = 10.0f;
		params.max_crater_depth = 5.0f;
		params.talus_relax_iters = 0u;

		terrain::DeformableTerrain dt(hf, mats, matter::SpacePos::origin(), nullptr, params);
		const double vol0 = hf.total_volume_above(-100.0f);

		// Sub-cell impact strictly inside cell (16, 16) with radius < cell_scale (2.0 m).
		matter::ImpactEvent ev{};
		ev.world_point = matter::SpacePos::from_dvec3(math::SimdDVec3(33.0, 10.0, 33.0));
		ev.normal = math::SimdVec3::unit_y();
		ev.kinetic_energy = 5000.0f;
		ev.normal_impulse = 100.0f;
		ev.footprint_radius = 0.4f;
		ev.terrain_material = mat_id;
		const terrain::CraterResult res = dt.apply_impact(ev, nullptr, true);
		REQUIRE(res.deformed);
		REQUIRE(res.radius < 2.0f);
		const double vol1 = hf.total_volume_above(-100.0f);
		const double err = std::abs((vol1 - vol0) - (res.rim_deposited_volume - res.excavated_volume));
		CHECK(err < 1.0e-3);
	}

	TEST_CASE("Salvo64DeterminismManifoldPreservationAndEjectaPool") {
		// 1) Determinism across 1T / 6T / 18T and across B_tile=8 vs B_tile=0 (all) on 192x192.
		const uint64_t h1 = run_salvo_scenario(192u, 0u, 0u, 8u);
		const uint64_t h6 = run_salvo_scenario(192u, 5u, 0u, 8u);
		const uint64_t h18 = run_salvo_scenario(192u, 5u, 12u, 8u);
		const uint64_t hall = run_salvo_scenario(192u, 5u, 0u, 0u);
		const uint64_t hrep = run_salvo_scenario(192u, 5u, 0u, 8u);
		CHECK(h1 == h6);
		CHECK(h6 == h18);
		CHECK(h6 == hall);
		CHECK(h6 == hrep);

		// 2) Region-scoped manifold preservation for distant resting craft.
		spatial::ManifoldCache cache(64u);
		const spatial::ContactManifold m_near = make_manifold_at(0u, 1u, SubShapeId{1u}, SubShapeId{1u}, math::SimdVec3(20.0f, 0.0f, 20.0f), 15.0f);
		const spatial::ContactManifold m_far = make_manifold_at(0u, 2u, SubShapeId{2u}, SubShapeId{1u}, math::SimdVec3(320.0f, 0.0f, 320.0f), 25.0f);
		CHECK(cache.store_impulses(m_near) == ErrorCode::Ok);
		CHECK(cache.store_impulses(m_far) == ErrorCode::Ok);
		cache.finalize_and_swap();
		REQUIRE(cache.read_count() == 2u);

		const spatial::SpaceBounds crater_region{
			matter::SpacePos::from_dvec3(math::SimdDVec3(20.0, 0.0, 20.0)),
			math::SimdDVec3(18.0, 10.0, 18.0)};
		const matter::SpacePos origins[3] = {matter::SpacePos::origin(), matter::SpacePos::origin(), matter::SpacePos::origin()};
		const uint32_t removed = cache.invalidate_slot_in_bounds(0u, crater_region, origins);
		CHECK(removed == 1u);
		CHECK(cache.find_read(spatial::ManifoldKey::make_canonical(0u, 1u, SubShapeId{1u}, SubShapeId{1u})) == nullptr);
		const auto *kept = cache.find_read(spatial::ManifoldKey::make_canonical(0u, 2u, SubShapeId{2u}, SubShapeId{1u}));
		REQUIRE(kept != nullptr);
		CHECK(kept->normal_impulse[0] == doctest::Approx(25.0f));

		// 3) EjectaRingPool: K=17 palette, <= 6.71% radius err, B_ejecta_tick=24, B_ejecta_live=192, 0 ShapeStore leaks!
		WorldDesc wd{};
		wd.max_bodies = 1024u;
		wd.enable_metal_gpu = false;
		auto core_res = world::create_world_core(wd);
		REQUIRE(core_res.ok());
		world::WorldCore *core = core_res.value();

		const std::size_t shapes_before_palette = core->shapes.count();
		REQUIRE(core->ejecta_pool.ensure_palette(*core));
		const std::size_t shapes_after_palette = core->shapes.count();
		CHECK(shapes_after_palette - shapes_before_palette == world::EjectaRingPool::kPaletteCount);

		// Worst-case logarithmic quantization error across [0.25, 2.0] m is <= 6.75%.
		float max_rel_err = 0.0f;
		for (uint32_t i = 0u; i <= 1000u; ++i) {
			const float r = 0.25f + (1.75f * static_cast<float>(i)) / 1000.0f;
			const uint32_t pk = world::EjectaRingPool::quantize_radius(r);
			const float qr = core->ejecta_pool.palette_radius(pk);
			max_rel_err = std::max(max_rel_err, std::abs(qr - r) / r);
		}
		CHECK(max_rel_err <= 0.068f);

		std::vector<matter::EjectaSpawn> batch(32u);
		SplitMix rng;
		for (uint32_t i = 0u; i < 32u; ++i) {
			batch[i].world_pos = matter::SpacePos::from_dvec3(math::SimdDVec3(i * 1.5, 5.0, 0.0));
			batch[i].velocity = math::SimdDVec3(0.0, 10.0, 0.0);
			batch[i].radius = rng.uniform(0.25f, 2.0f);
			batch[i].mass = 123.45f;
			batch[i].material = kDefaultMaterialId;
		}
		// Run 12 consecutive capped ticks (12 * 24 = 288 spawns > 192 cap -> triggers eviction!).
		for (uint32_t t = 0u; t < 12u; ++t) {
			core->ejecta_pool.begin_step();
			math::SimdDVec3 p_tot = math::SimdDVec3::zero();
			const uint32_t spawned = core->ejecta_pool.spawn_batch(*core, batch, kDefaultMaterialId, true, p_tot);
			CHECK(spawned == world::EjectaRingPool::kMaxSpawnPerTick);
			CHECK(p_tot.y() == doctest::Approx(24.0 * 123.45 * 10.0).epsilon(1.0e-5));
		}
		CHECK(core->ejecta_pool.live_count() == world::EjectaRingPool::kMaxLive);
		CHECK(core->ejecta_pool.evicted_count() == (12u * 24u - 192u));
		// Zero ShapeStore leaks after 288 spawns!
		CHECK(core->shapes.count() == shapes_after_palette);
		// Debris-vs-Debris layer suppression verified on spawned body.
		const BodyHandle bh0 = core->ejecta_pool.live_body(0u);
		REQUIRE(core->bodies.is_alive(bh0));
		const uint32_t s0 = core->bodies.slot_of(bh0);
		CHECK(core->bodies.layers()[s0] == world::EjectaRingPool::kDebrisLayer);
		CHECK((core->bodies.masks()[s0] & (CollisionMask{1} << world::EjectaRingPool::kDebrisLayer)) == 0ull);
		world::destroy_world_core(core);
	}

	TEST_CASE("BroadphaseBurst256PendingParityAndKoptaRotations") {
		constexpr uint32_t kBase = 512u;
		constexpr uint32_t kBurst = 256u;
		constexpr uint32_t kTotal = kBase + kBurst;
		matter::BodyStore bodies;
		std::vector<spatial::SpaceBounds> bounds(kTotal);
		SplitMix rng;
		rng.s = 0xFEEDFACECAFEBABEull;

		for (uint32_t i = 0u; i < kBase; ++i) {
			matter::BodyCreateDesc d{};
			d.motion_type = matter::MotionType::Dynamic;
			d.start_active = true;
			d.position = matter::SpacePos::from_cell_and_local(
				0, 0, 0, rng.uniform(-80.0f, 80.0f), rng.uniform(-10.0f, 20.0f), rng.uniform(-80.0f, 80.0f));
			d.layer = 1u;
			d.mask = kAllLayersMask;
			REQUIRE(bodies.create(d).ok());
			bounds[i] = spatial::SpaceBounds::from_center_extents(d.position, math::SimdDVec3::splat(rng.uniform(0.4f, 1.2f)));
		}

		spatial::SpaceBroadphase bp;
		bp.reserve(kTotal);
		for (uint32_t i = 0u; i < kBase; ++i) {
			bp.update_body(i, bounds[i], false, 1u, kAllLayersMask, false, false, i, 0u);
		}
		bp.optimize();
		const uint64_t rebuilds_before_burst = bp.dynamic_rebuild_count();

		// Burst insert 256 fast ejecta into the already-built sector.
		for (uint32_t i = kBase; i < kTotal; ++i) {
			matter::BodyCreateDesc d{};
			d.motion_type = matter::MotionType::Dynamic;
			d.start_active = true;
			d.position = matter::SpacePos::from_cell_and_local(
				0, 0, 0, rng.uniform(-12.0f, 12.0f), rng.uniform(0.0f, 8.0f), rng.uniform(-12.0f, 12.0f));
			d.layer = 1u;
			d.mask = kAllLayersMask;
			REQUIRE(bodies.create(d).ok());
			bounds[i] = spatial::SpaceBounds::from_center_extents(d.position, math::SimdDVec3::splat(rng.uniform(0.3f, 1.0f)));
			bp.update_body(i, bounds[i], false, 1u, kAllLayersMask, false, false, i, 0u);
		}
		bp.optimize();
		CHECK(bp.dynamic_rebuild_count() == rebuilds_before_burst);
		CHECK(bp.pending_dynamic_count() == kBurst);

		// Exact AABB query parity against brute force including all 256 pending items.
		const spatial::SpaceBounds qbox{
			matter::SpacePos::from_dvec3(math::SimdDVec3(0.0, 4.0, 0.0)),
			math::SimdDVec3(15.0, 10.0, 15.0)};
		std::vector<uint32_t> got, expected;
		bp.query_aabb(qbox, spatial::QueryFilter{}, [&](uint32_t s) { got.push_back(s); });
		for (uint32_t i = 0u; i < kTotal; ++i) {
			if (qbox.overlaps(bounds[i])) expected.push_back(i);
		}
		std::sort(got.begin(), got.end());
		got.erase(std::unique(got.begin(), got.end()), got.end());
		CHECK(got == expected);

		// Quiet tick drains pending buffer cleanly back into the primary sector.
		bp.optimize();
		CHECK(bp.pending_dynamic_count() == 0u);
		got.clear();
		bp.query_aabb(qbox, spatial::QueryFilter{}, [&](uint32_t s) { got.push_back(s); });
		std::sort(got.begin(), got.end());
		got.erase(std::unique(got.begin(), got.end()), got.end());
		CHECK(got == expected);

		// Kopta 12+16 BVH4 treelet rotations strictly improve degraded SAH and stay deterministic.
		constexpr uint32_t kN = 256u;
		std::vector<geom::LocalBounds> boxes(kN);
		for (uint32_t i = 0u; i < kN; ++i) {
			const math::SimdVec3 c(rng.uniform(-40.0f, 40.0f), rng.uniform(-40.0f, 40.0f), rng.uniform(-40.0f, 40.0f));
			const math::SimdVec3 h = math::SimdVec3::splat(rng.uniform(0.5f, 1.5f));
			boxes[i] = geom::LocalBounds{c - h, c + h};
		}
		geom::Bvh4Tree tree_a, tree_b;
		geom::Bvh4BuildScratch sc;
		REQUIRE(tree_a.build_fast_dynamic(boxes, sc, 4u).ok());
		REQUIRE(tree_b.build_fast_dynamic(boxes, sc, 4u).ok());
		// Scramble positions so refitted tree has bloated SAH.
		for (uint32_t i = 0u; i < kN; ++i) {
			const uint32_t j = (i * 131u + 17u) % kN;
			if (i < j) std::swap(boxes[i], boxes[j]);
		}
		REQUIRE(tree_a.refit(boxes).ok());
		REQUIRE(tree_b.refit(boxes).ok());
		const float bloat_before = tree_a.sah_bloat_ratio();
		uint32_t opath_a = 0u, opath_b = 0u;
		const uint32_t rots_a = tree_a.optimize_incremental_rotations(64u, opath_a);
		const uint32_t rots_b = tree_b.optimize_incremental_rotations(64u, opath_b);
		CHECK(rots_a > 0u);
		CHECK(rots_a == rots_b);
		CHECK(opath_a == opath_b);
		CHECK(tree_a.sah_bloat_ratio() < bloat_before);
		CHECK(tree_a.sah_bloat_ratio() == tree_b.sah_bloat_ratio());

		// Refit after rotations stays exact (sentinel forces BFS post-order).
		REQUIRE(tree_a.refit(boxes).ok());
		const geom::LocalBounds qb{math::SimdVec3(-12.0f, -12.0f, -12.0f), math::SimdVec3(12.0f, 12.0f, 12.0f)};
		std::vector<uint32_t> t_hits, bf_hits;
		tree_a.query_aabb(qb, [&](uint32_t idx) { if (qb.overlaps(boxes[idx])) t_hits.push_back(idx); });
		for (uint32_t i = 0u; i < kN; ++i) {
			if (qb.overlaps(boxes[i])) bf_hits.push_back(i);
		}
		std::sort(t_hits.begin(), t_hits.end());
		t_hits.erase(std::unique(t_hits.begin(), t_hits.end()), t_hits.end());
		CHECK(t_hits == bf_hits);
	}
}

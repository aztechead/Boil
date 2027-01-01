// Boil Physics Engine — Layer 5A Rigid Solver, Island Splitter & Metal 4 Batch Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/metal_runtime.hpp"
#include "L3_matter/body_store.hpp"
#include "L5_domains/rigid/contact_solver.hpp"
#include "L5_domains/rigid/large_island_splitter.hpp"
#include "L5_domains/rigid/rigid_metal4.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using boil::gpu::MetalRuntime;
using boil::math::SimdMat44;
using boil::math::SimdQuat;
using boil::math::SimdVec3;
using boil::matter::ImpactEvent;
using boil::matter::LocalSolverBody;
using boil::rigid::CompiledContactConstraint;
using boil::rigid::ContactSolver;
using boil::rigid::LargeIslandSplitter;
using boil::rigid::MetalRigidBatchSolver;
using boil::rigid::RigidBatchConfig;
using boil::spatial::ContactManifold;
using boil::spatial::ContactPoint;
using boil::substrate::JobScheduler;

std::string resolve_repo_path(const char *rel_path) {
	const std::string rel(rel_path);
	if (std::ifstream(rel).is_open()) { return rel; }
	const std::string parent = "../" + rel;
	if (std::ifstream(parent).is_open()) { return parent; }
	const std::string this_file = __FILE__;
	const std::size_t slash = this_file.find_last_of('/');
	if (slash != std::string::npos) {
		const std::string cand = this_file.substr(0, slash) + "/../" + rel;
		if (std::ifstream(cand).is_open()) { return cand; }
	}
	return rel;
}

LocalSolverBody make_static_body(uint32_t slot, SimdVec3 pos = SimdVec3::zero()) {
	LocalSolverBody b{};
	b.pos = pos;
	b.body_slot = slot;
	b.motion_type = 0u;
	return b;
}

LocalSolverBody make_box_body(uint32_t slot, SimdVec3 pos, float mass, SimdVec3 he, bool lock_rot = false) {
	LocalSolverBody b{};
	b.pos = pos;
	b.rot = SimdQuat::identity();
	b.body_slot = slot;
	b.motion_type = 2u;
	b.inv_mass = 1.0f / mass;
	if (!lock_rot) {
		const float sx = 2.0f * he.x(), sy = 2.0f * he.y(), sz = 2.0f * he.z();
		b.inv_inertia_diag = SimdVec3(
			12.0f / (mass * (sy * sy + sz * sz)),
			12.0f / (mass * (sx * sx + sz * sz)),
			12.0f / (mass * (sx * sx + sy * sy)));
		ContactSolver::update_world_inv_inertia(b);
	}
	return b;
}

ContactManifold make_contact(
	uint32_t a, uint32_t b, SimdVec3 pa, SimdVec3 pb, SimdVec3 n,
	float pen, float e, float mu_s, float mu_k)
{
	ContactManifold m{};
	m.slot_a = a;
	m.slot_b = b;
	m.normal = n;
	m.point_count = 1u;
	m.points[0].local_a = pa;
	m.points[0].local_b = pb;
	m.points[0].penetration = pen;
	m.restitution = e;
	m.friction_static = mu_s;
	m.friction_kinetic = mu_k;
	return m;
}

bool build_box_manifold(
	uint32_t idx_a, uint32_t idx_b, const LocalSolverBody &b,
	float top_a_y, float half_h, float half_xz, const ContactManifold *prev, ContactManifold &out)
{
	out = ContactManifold{};
	out.slot_a = idx_a;
	out.slot_b = idx_b;
	out.normal = SimdVec3::unit_y();
	out.friction_static = 0.6f;
	out.friction_kinetic = 0.5f;
	const float d = half_xz * 0.9f;
	const SimdVec3 corners[4] = {{-d, -half_h, -d}, {d, -half_h, -d}, {d, -half_h, d}, {-d, -half_h, d}};
	uint32_t count = 0u;
	for (uint32_t i = 0u; i < 4u; ++i) {
		const SimdVec3 pb = b.pos + b.rot.rotate(corners[i]);
		const float pen = top_a_y - pb.y();
		if (pen >= -0.02f) {
			ContactPoint &pt = out.points[count++];
			pt.local_a = SimdVec3(pb.x(), top_a_y, pb.z());
			pt.local_b = pb;
			pt.penetration = std::max(0.0f, pen);
			pt.feature_id = i;
			if (prev != nullptr && prev->point_count == 4u) {
				pt.normal_impulse = prev->points[i].normal_impulse;
				pt.tangent1_impulse = prev->points[i].tangent1_impulse;
				pt.tangent2_impulse = prev->points[i].tangent2_impulse;
			}
		}
	}
	out.point_count = count;
	return count > 0u;
}

} // namespace

TEST_SUITE("L5_RigidSolver") {
	TEST_CASE("CNT04_CNT05_HeadOnElasticAndInelastic") {
		ContactSolver solver;
		std::vector<CompiledContactConstraint> compiled;
		auto run_pair = [&](float restitution) {
			LocalSolverBody bodies[2] = {
				make_box_body(0u, SimdVec3(-0.5f, 0.0f, 0.0f), 1.0f, SimdVec3::splat(0.5f)),
				make_box_body(1u, SimdVec3( 0.5f, 0.0f, 0.0f), 1.0f, SimdVec3::splat(0.5f)),
			};
			bodies[0].vel = SimdVec3(2.0f, 0.0f, 0.0f);
			ContactManifold m = make_contact(0u, 1u, SimdVec3::zero(), SimdVec3::zero(), SimdVec3::unit_x(), 0.0f, restitution, 0.0f, 0.0f);
			solver.compile(bodies, std::span(&m, 1u), compiled);
			solver.solve_velocity(bodies, compiled, 8u);
			return std::pair<float, float>{bodies[0].vel.x(), bodies[1].vel.x()};
		};

		// CNT-04: elastic (e = 1.0) -> speeds exchange, KE = 2 J.
		const auto [va_el, vb_el] = run_pair(1.0f);
		CHECK(va_el == doctest::Approx(0.0f).epsilon(1e-4f));
		CHECK(vb_el == doctest::Approx(2.0f).epsilon(1e-4f));
		CHECK(0.5f * (va_el * va_el + vb_el * vb_el) == doctest::Approx(2.0f).epsilon(1e-4f));

		// CNT-05: inelastic (e = 0.0) -> both exit at 1 m/s.
		const auto [va_in, vb_in] = run_pair(0.0f);
		CHECK(va_in == doctest::Approx(1.0f).epsilon(1e-4f));
		CHECK(vb_in == doctest::Approx(1.0f).epsilon(1e-4f));
	}

	TEST_CASE("CNT06_BounceRestitutionHeight") {
		constexpr float kG = -10.0f, kDt = 1.0f / 240.0f, kR = 0.5f;
		ContactSolver solver;
		std::vector<CompiledContactConstraint> compiled;
		LocalSolverBody bodies[2] = {make_static_body(0u), make_box_body(1u, SimdVec3(0.0f, 4.0f + kR, 0.0f), 1.0f, SimdVec3::splat(kR))};
		bool bounced = false;
		float peak = 0.0f;
		for (int step = 0; step < 600; ++step) {
			bodies[1].vel += SimdVec3(0.0f, kG * kDt, 0.0f);
			bodies[1].pos += bodies[1].vel * kDt;
			const float pen = kR - bodies[1].pos.y();
			if (pen >= 0.0f) {
				ContactManifold m = make_contact(0u, 1u, SimdVec3::zero(), SimdVec3(0.0f, -pen, 0.0f), SimdVec3::unit_y(), pen, 0.5f, 0.0f, 0.0f);
				solver.compile(bodies, std::span(&m, 1u), compiled);
				solver.solve_velocity(bodies, compiled, 8u);
				bodies[1].pos = SimdVec3(0.0f, kR, 0.0f);
				bounced = true;
			}
			if (bounced) { peak = std::max(peak, bodies[1].pos.y() - kR); }
		}
		REQUIRE(bounced);
		CHECK(peak == doctest::Approx(1.0f).epsilon(0.06f));
	}

	TEST_CASE("CNT08_CNT09_CNT10_SupportAndCoulombFriction") {
		constexpr float kDt = 1.0f / 60.0f;
		ContactSolver solver;
		std::vector<CompiledContactConstraint> compiled;
		std::vector<ImpactEvent> impacts;

		// CNT-08: 2 kg resting under g = 10 -> normal force = 20 N, zero ImpactEvent.
		{
			LocalSolverBody bodies[2] = {make_static_body(0u), make_box_body(1u, SimdVec3(0.0f, 0.5f, 0.0f), 2.0f, SimdVec3::splat(0.5f))};
			bodies[1].vel = SimdVec3(0.0f, -10.0f * kDt, 0.0f);
			ContactManifold m = make_contact(0u, 1u, SimdVec3::zero(), SimdVec3::zero(), SimdVec3::unit_y(), 0.0f, 0.5f, 0.5f, 0.45f);
			solver.compile(bodies, std::span(&m, 1u), compiled);
			solver.solve_velocity(bodies, compiled, 10u);
			solver.write_back_impulses_and_impacts(bodies, std::span(&m, 1u), compiled, 1.0f, impacts);
			CHECK(bodies[1].vel.y() == doctest::Approx(0.0f).epsilon(1e-4f));
			CHECK((m.points[0].normal_impulse / kDt) == doctest::Approx(20.0f).epsilon(1e-3f));
			CHECK(impacts.empty());
		}

		// Translational sled (rotation locked) for pure Coulomb static/kinetic thresholds (CNT-09/10).
		auto push_sled = [&](float mu_s, float mu_k, float push_n, float init_vx) -> float {
			LocalSolverBody bodies[2] = {make_static_body(0u), make_box_body(1u, SimdVec3(0.0f, 0.5f, 0.0f), 1.0f, SimdVec3::splat(0.5f), true)};
			bodies[1].vel = SimdVec3(init_vx + push_n * kDt, -10.0f * kDt, 0.0f);
			ContactManifold m = make_contact(0u, 1u, SimdVec3::zero(), SimdVec3::zero(), SimdVec3::unit_y(), 0.0f, 0.0f, mu_s, mu_k);
			solver.compile(bodies, std::span(&m, 1u), compiled);
			solver.solve_velocity(bodies, compiled, 12u);
			return bodies[1].vel.x();
		};
		CHECK(push_sled(0.5f, 0.5f, 4.0f, 0.0f) == doctest::Approx(0.0f).epsilon(1e-4f));          // CNT-09: 4 N sticks
		CHECK(push_sled(0.5f, 0.5f, 6.0f, 0.0f) == doctest::Approx(1.0f * kDt).epsilon(1e-4f));   // CNT-09: 6 N slides (a = 1)
		CHECK(push_sled(0.3f, 0.3f, 6.0f, 0.0f) == doctest::Approx(3.0f * kDt).epsilon(1e-4f));   // CNT-10: mu=0.3 -> 3 N drag
		CHECK(push_sled(0.5f, 0.3f, 0.0f, 1.0f) == doctest::Approx(1.0f - 3.0f * kDt).epsilon(1e-4f)); // kinetic drag = 3 N

		// Free-rotating block under static friction stops the bottom contact point dead (v_pt_x == 0).
		LocalSolverBody tip[2] = {make_static_body(0u), make_box_body(1u, SimdVec3(0.0f, 0.5f, 0.0f), 1.0f, SimdVec3::splat(0.5f), false)};
		tip[1].vel = SimdVec3(4.0f * kDt, -10.0f * kDt, 0.0f);
		ContactManifold tm = make_contact(0u, 1u, SimdVec3::zero(), SimdVec3::zero(), SimdVec3::unit_y(), 0.0f, 0.0f, 0.5f, 0.5f);
		solver.compile(tip, std::span(&tm, 1u), compiled);
		solver.solve_velocity(tip, compiled, 12u);
		const SimdVec3 v_contact = tip[1].vel + SimdVec3::cross(tip[1].omega, SimdVec3(0.0f, -0.5f, 0.0f));
		CHECK(v_contact.x() == doctest::Approx(0.0f).epsilon(1e-4f));
	}

	TEST_CASE("CNT16_RestingPenetrationZeroRebound") {
		ContactSolver solver;
		std::vector<CompiledContactConstraint> compiled;
		LocalSolverBody bodies[2] = {make_static_body(0u), make_box_body(1u, SimdVec3(0.0f, 0.42f, 0.0f), 1.0f, SimdVec3::splat(0.5f))};
		ContactManifold m = make_contact(0u, 1u, SimdVec3::zero(), SimdVec3(0.0f, -0.08f, 0.0f), SimdVec3::unit_y(), 0.08f, 0.8f, 0.5f, 0.45f);
		solver.compile(bodies, std::span(&m, 1u), compiled);
		solver.solve_velocity(bodies, compiled, 8u);
		solver.solve_position(bodies, compiled, 8u, 0.01f, 0.25f, 0.2f);
		CHECK(bodies[1].pos.y() > 0.48f);
		CHECK(bodies[1].vel.y() == doctest::Approx(0.0f).epsilon(1e-6f));
		CHECK(bodies[1].omega.length() == doctest::Approx(0.0f).epsilon(1e-6f));
	}

	TEST_CASE("FiveBoxVerticalStackAndImpactEvents") {
		constexpr int kBoxes = 5, kSteps = 120;
		constexpr float kDt = 1.0f / 60.0f, kHalf = 0.5f;
		ContactSolver solver;
		std::vector<LocalSolverBody> bodies;
		bodies.push_back(make_static_body(100u));
		for (int i = 0; i < kBoxes; ++i) {
			bodies.push_back(make_box_body(static_cast<uint32_t>(i), SimdVec3(0.0f, kHalf + float(i), 0.0f), 1.0f, SimdVec3::splat(kHalf)));
		}

		std::vector<ContactManifold> prev(kBoxes), manifolds;
		std::vector<bool> prev_valid(kBoxes, false);
		std::vector<CompiledContactConstraint> compiled;
		std::vector<ImpactEvent> impacts;

		for (int step = 0; step < kSteps; ++step) {
			for (int i = 1; i <= kBoxes; ++i) { bodies[i].vel += SimdVec3(0.0f, -9.81f * kDt, 0.0f); }
			manifolds.clear();
			std::vector<int> pair_ids;
			for (int i = 0; i < kBoxes; ++i) {
				const float top_a = (i == 0) ? 0.0f : (bodies[i].pos.y() + kHalf);
				ContactManifold m{};
				if (build_box_manifold(uint32_t(i), uint32_t(i + 1), bodies[i + 1], top_a, kHalf, kHalf, prev_valid[i] ? &prev[i] : nullptr, m)) {
					manifolds.push_back(m);
					pair_ids.push_back(i);
				}
			}
			solver.compile(bodies, manifolds, compiled);
			solver.warm_start(bodies, compiled);
			solver.solve_velocity(bodies, compiled, 16u);
			solver.solve_position(bodies, compiled, 4u, 0.005f, 0.3f, 0.1f);
			solver.write_back_impulses_and_impacts(bodies, manifolds, compiled, 1.0f, impacts);
			std::fill(prev_valid.begin(), prev_valid.end(), false);
			for (size_t k = 0; k < manifolds.size(); ++k) { prev[pair_ids[k]] = manifolds[k]; prev_valid[pair_ids[k]] = true; }
			for (int i = 1; i <= kBoxes; ++i) {
				bodies[i].pos += bodies[i].vel * kDt;
				bodies[i].rot = bodies[i].rot.integrate_angular_velocity(bodies[i].omega, kDt);
				ContactSolver::update_world_inv_inertia(bodies[i]);
			}
		}

		for (int i = 0; i < kBoxes; ++i) {
			const LocalSolverBody &b = bodies[i + 1];
			CHECK(b.pos.y() == doctest::Approx(kHalf + float(i)).epsilon(0.05f));
			CHECK(std::fabs(b.pos.x()) < 0.05f);
			CHECK(std::fabs(b.pos.z()) < 0.05f);
			CHECK(b.vel.length() < 0.1f);
		}
		CHECK(impacts.empty());

		LocalSolverBody hit[2] = {make_static_body(77u), make_box_body(42u, SimdVec3(0.0f, 0.5f, 0.0f), 1.0f, SimdVec3::splat(0.5f))};
		hit[1].vel = SimdVec3(0.0f, -10.0f, 0.0f);
		ContactManifold hm = make_contact(0u, 1u, SimdVec3::zero(), SimdVec3::zero(), SimdVec3::unit_y(), 0.02f, 0.25f, 0.5f, 0.45f);
		solver.compile(hit, std::span(&hm, 1u), compiled);
		solver.solve_velocity(hit, compiled, 8u);
		solver.write_back_impulses_and_impacts(hit, std::span(&hm, 1u), compiled, 1.0f, impacts);
		REQUIRE(impacts.size() == 1u);
		CHECK(impacts[0].impactor_slot == 42u);
		CHECK(impacts[0].terrain_slot == 77u);
		CHECK(impacts[0].kinetic_energy == doctest::Approx(50.0f).epsilon(1e-2f));
	}

	TEST_CASE("LargeIslandSplitter1000ContactsAndParallelDeterminism") {
		constexpr uint32_t kCols = 20u, kRows = 20u, kDyn = kCols * kRows;
		std::vector<LocalSolverBody> base;
		base.reserve(kDyn + 1u);
		for (uint32_t r = 0u; r < kRows; ++r) {
			for (uint32_t c = 0u; c < kCols; ++c) {
				LocalSolverBody b = make_box_body(r * kCols + c, SimdVec3(float(c), float(r) + 0.5f, 0.0f), 1.0f, SimdVec3::splat(0.5f));
				b.vel = SimdVec3(0.0f, -0.5f, 0.0f);
				base.push_back(b);
			}
		}
		base.push_back(make_static_body(9999u));

		std::vector<ContactManifold> manifolds;
		manifolds.reserve(1000u);
		for (uint32_t r = 0u; r < kRows && manifolds.size() < 1000u; ++r) {
			for (uint32_t c = 0u; c + 1u < kCols && manifolds.size() < 1000u; ++c) {
				const uint32_t a = r * kCols + c, b = a + 1u;
				manifolds.push_back(make_contact(a, b, base[a].pos + SimdVec3(0.5f, 0.0f, 0.0f), base[b].pos - SimdVec3(0.5f, 0.0f, 0.0f), SimdVec3::unit_x(), 0.005f, 0.0f, 0.4f, 0.35f));
			}
		}
		for (uint32_t r = 0u; r + 1u < kRows && manifolds.size() < 1000u; ++r) {
			for (uint32_t c = 0u; c < kCols && manifolds.size() < 1000u; ++c) {
				const uint32_t a = r * kCols + c, b = a + kCols;
				manifolds.push_back(make_contact(a, b, base[a].pos + SimdVec3(0.0f, 0.5f, 0.0f), base[b].pos - SimdVec3(0.0f, 0.5f, 0.0f), SimdVec3::unit_y(), 0.005f, 0.0f, 0.4f, 0.35f));
			}
		}
		for (uint32_t idx = 0u; manifolds.size() < 1000u; ++idx) {
			const uint32_t b = idx % kDyn;
			const SimdVec3 pt = base[b].pos - SimdVec3(0.0f, 0.5f, 0.0f);
			manifolds.push_back(make_contact(kDyn, b, pt, pt, SimdVec3::unit_y(), 0.005f, 0.0f, 0.4f, 0.35f));
		}
		REQUIRE(manifolds.size() == 1000u);

		std::vector<LargeIslandSplitter::EdgeRef> edges;
		edges.reserve(manifolds.size());
		for (const auto &m : manifolds) { edges.push_back({m.slot_a, m.slot_b}); }
		LargeIslandSplitter splitter;
		splitter.split(base, edges);
		CHECK(splitter.edge_count() == 1000u);
		CHECK(splitter.color_batch_count() >= 2u);
		CHECK(splitter.color_batch_count() <= LargeIslandSplitter::kMaxColorBatches);
		CHECK(splitter.verify_no_conflicts(base, edges));

		ContactSolver solver;
		std::vector<LocalSolverBody> s_bodies = base, p_bodies = base;
		std::vector<CompiledContactConstraint> s_comp, p_comp;
		solver.compile(s_bodies, manifolds, s_comp);
		solver.compile(p_bodies, manifolds, p_comp);

		const auto order = splitter.reordered_indices();
		std::vector<CompiledContactConstraint> s_ordered(s_comp.size());
		for (size_t i = 0; i < order.size(); ++i) { s_ordered[i] = s_comp[order[i]]; }
		solver.solve_velocity(s_bodies, s_ordered, 10u, nullptr, nullptr, 128u);

		JobScheduler scheduler;
		solver.solve_velocity(p_bodies, p_comp, 10u, &splitter, &scheduler, 128u);

		float max_diff = 0.0f;
		for (size_t i = 0; i < kDyn; ++i) { max_diff = std::max(max_diff, (s_bodies[i].vel - p_bodies[i].vel).length()); }
		CHECK(max_diff <= 1e-5f);
	}

	TEST_CASE("HeightRadixSortAndBalancedU32ColorFirstDeterminism") {
		using boil::rigid::HeightOrderKey;
		using boil::rigid::float_to_sortable_u32;
		using boil::rigid::radix_sort_height_keys;

		// 1. Float key monotonicity including negative values, -0.0f/+0.0f normalization, and non-finite.
		CHECK(float_to_sortable_u32(-100.0f) < float_to_sortable_u32(-0.001f));
		CHECK(float_to_sortable_u32(-0.001f) < float_to_sortable_u32(0.0f));
		CHECK(float_to_sortable_u32(-0.0f) == float_to_sortable_u32(+0.0f));
		CHECK(float_to_sortable_u32(0.0f) < float_to_sortable_u32(0.001f));
		CHECK(float_to_sortable_u32(0.001f) < float_to_sortable_u32(1000.0f));
		CHECK(float_to_sortable_u32(std::numeric_limits<float>::quiet_NaN()) == float_to_sortable_u32(0.0f));

		// 2. Radix sort matches exact deterministic (h_key, local_a, local_b, manifold_idx) order
		//    for both body_count <= 2048 (fast 5-pass path) and > 2048 (general path).
		for (uint32_t body_span : {500u, 5000u}) {
			std::vector<HeightOrderKey> keys, scratch, ref;
			uint32_t or_b = 0u, and_b = ~0u, or_a = 0u, and_a = ~0u, or_h = 0u, and_h = ~0u;
			const uint32_t n = 300u;
			for (uint32_t i = 0u; i < n; ++i) {
				const float h = (i % 7u == 0u) ? 0.0f : (static_cast<float>((i * 37u) % 91u) - 45.0f) * 0.25f;
				const uint32_t hk = float_to_sortable_u32((i % 14u == 0u) ? -0.0f : h);
				const uint32_t la = (i * 53u) % body_span;
				const uint32_t lb = (i * 97u) % body_span;
				keys.push_back(HeightOrderKey{hk, la, lb, i});
				or_b |= lb; and_b &= lb; or_a |= la; and_a &= la; or_h |= hk; and_h &= hk;
			}
			ref = keys;
			std::sort(ref.begin(), ref.end(), [](const HeightOrderKey &l, const HeightOrderKey &r) noexcept {
				if (l.h_key != r.h_key) { return l.h_key < r.h_key; }
				if (l.local_a != r.local_a) { return l.local_a < r.local_a; }
				if (l.local_b != r.local_b) { return l.local_b < r.local_b; }
				return l.manifold_idx < r.manifold_idx;
			});
			radix_sort_height_keys(keys, scratch, or_b ^ and_b, or_a ^ and_a, or_h ^ and_h);
			REQUIRE(keys.size() == ref.size());
			for (uint32_t i = 0u; i < n; ++i) {
				CHECK(keys[i].h_key == ref[i].h_key);
				CHECK(keys[i].local_a == ref[i].local_a);
				CHECK(keys[i].local_b == ref[i].local_b);
				CHECK(keys[i].manifold_idx == ref[i].manifold_idx);
			}
		}

		// 3. u32 coloring supports degree > 16 with zero serial overflow and zero conflicts,
		//    and tucks static-dynamic edges into existing open color holes.
		{
			constexpr uint32_t kStarLeaves = 22u;
			std::vector<LargeIslandSplitter::EdgeRef> edges;
			std::vector<uint8_t> is_dyn(kStarLeaves + 2u, 1u);
			is_dyn[kStarLeaves + 1u] = 0u; // static floor
			for (uint32_t i = 1u; i <= kStarLeaves; ++i) {
				edges.push_back({0u, i}); // star center 0 has degree 22 (> 16!)
			}
			for (uint32_t i = 1u; i <= kStarLeaves; ++i) {
				edges.push_back({kStarLeaves + 1u, i}); // static floor contacts tuck into holes
			}
			LargeIslandSplitter splitter;
			splitter.split(static_cast<uint32_t>(is_dyn.size()), is_dyn, edges);
			CHECK(splitter.serial_count() == 0u);
			CHECK(splitter.color_batch_count() == kStarLeaves);
			CHECK(splitter.edge_count() == edges.size());
			std::vector<LocalSolverBody> dyn_bodies(is_dyn.size());
			for (uint32_t i = 0u; i < is_dyn.size(); ++i) {
				dyn_bodies[i] = is_dyn[i] ? make_box_body(i, SimdVec3::zero(), 1.0f, SimdVec3::splat(0.5f))
				                          : make_static_body(i);
			}
			CHECK(splitter.verify_no_conflicts(dyn_bodies, edges));
		}

		// 4. Direct color-first parallel compile + solve_velocity + solve_position matches across runs.
		{
			constexpr uint32_t kLayers = 6u, kPerLayer = 6u, kDyn = kLayers * kPerLayer;
			std::vector<LocalSolverBody> base;
			base.push_back(make_static_body(999u));
			for (uint32_t y = 0u; y < kLayers; ++y) {
				for (uint32_t x = 0u; x < kPerLayer; ++x) {
					LocalSolverBody b = make_box_body(1u + y * kPerLayer + x,
						SimdVec3(static_cast<float>(x) * 1.0f, 0.5f + static_cast<float>(y) * 1.0f, 0.0f),
						1.0f, SimdVec3::splat(0.5f));
					b.grav_delta_v = SimdVec3(0.0f, -9.81f / 60.0f, 0.0f);
					b.vel = b.grav_delta_v;
					base.push_back(b);
				}
			}
			std::vector<ContactManifold> manifolds;
			for (uint32_t x = 0u; x < kPerLayer; ++x) {
				const uint32_t b = 1u + x;
				const SimdVec3 pt(static_cast<float>(x), 0.0f, 0.0f);
				manifolds.push_back(make_contact(0u, b, pt, pt, SimdVec3::unit_y(), 0.02f, 0.0f, 0.5f, 0.45f));
			}
			for (uint32_t y = 0u; y + 1u < kLayers; ++y) {
				for (uint32_t x = 0u; x < kPerLayer; ++x) {
					const uint32_t a = 1u + y * kPerLayer + x, b = a + kPerLayer;
					const SimdVec3 pt(static_cast<float>(x), 1.0f + static_cast<float>(y), 0.0f);
					manifolds.push_back(make_contact(a, b, pt, pt, SimdVec3::unit_y(), 0.02f, 0.0f, 0.5f, 0.45f));
				}
			}
			for (uint32_t y = 0u; y < kLayers; ++y) {
				for (uint32_t x = 0u; x + 1u < kPerLayer; ++x) {
					const uint32_t a = 1u + y * kPerLayer + x, b = a + 1u;
					const SimdVec3 pt(static_cast<float>(x) + 0.5f, 0.5f + static_cast<float>(y), 0.0f);
					manifolds.push_back(make_contact(a, b, pt, pt, SimdVec3::unit_x(), 0.01f, 0.0f, 0.4f, 0.35f));
				}
			}
			// Reverse input order so bottom-up radix sort must reorder everything properly.
			std::reverse(manifolds.begin(), manifolds.end());

			auto run_once = [&](uint32_t workers) {
				boil::substrate::JobSchedulerConfig cfg{};
				cfg.perf_workers = workers;
				cfg.eff_workers = 0u;
				JobScheduler sched(cfg);
				LargeIslandSplitter sp;
				ContactSolver solver;
				std::vector<LocalSolverBody> bodies = base;
				std::vector<CompiledContactConstraint> compiled;
				boil::rigid::ContactSolverConfig ccfg{};
				ccfg.parallel_threshold = 16u;
				solver.compile(bodies, manifolds, compiled, boil::matter::SpacePos::origin(), ccfg, &sched, ccfg.parallel_threshold, &sp);
				solver.solve_velocity(bodies, compiled, 12u, &sp, &sched, ccfg.parallel_threshold);
				solver.solve_position(bodies, compiled, 3u, ccfg.penetration_slop, ccfg.position_baumgarte,
					ccfg.max_position_correction, &sp, &sched, ccfg.parallel_threshold);
				return bodies;
			};

			const auto ref_b = run_once(1u);
			const auto par_b = run_once(4u);
			for (uint32_t i = 0u; i <= kDyn; ++i) {
				CHECK((ref_b[i].vel - par_b[i].vel).length() == 0.0f);
				CHECK((ref_b[i].pos - par_b[i].pos).length() == 0.0f);
			}
		}
	}

	TEST_CASE("Metal4MassiveRigidBatch16384AndCpuFallback") {
		constexpr uint32_t kCount = 16'384u, kSteps = 10u;
		constexpr float kR = 0.25f, kFloorY = 0.0f, kDt = 1.0f / 60.0f, kG = -9.80665f;

		std::vector<BoilVec4f> init_pos(kCount), init_vel(kCount);
		uint32_t idx = 0u;
		for (uint32_t y = 0u; y < 16u; ++y) {
			for (uint32_t z = 0u; z < 32u; ++z) {
				for (uint32_t x = 0u; x < 32u; ++x) {
					init_pos[idx] = BoilVec4f{(float(x) - 15.5f) * 0.56f, 0.30f + float(y) * 0.56f, (float(z) - 15.5f) * 0.56f, kR};
					init_vel[idx] = BoilVec4f{0.0f, 0.0f, 0.0f, 1.0f};
					++idx;
				}
			}
		}

		// CPU fallback verification when MetalRuntime is null.
		{
			MetalRigidBatchSolver cpu;
			RigidBatchConfig cfg{};
			cfg.max_bodies = 256u; cfg.hash_table_size = 1024u; cfg.cell_size = 0.6f;
			REQUIRE(cpu.init(nullptr, cfg).ok());
			CHECK(!cpu.using_gpu());
			REQUIRE(cpu.upload_bodies(std::span<const BoilVec4f>(init_pos.data(), 256u), std::span<const BoilVec4f>(init_vel.data(), 256u)).ok());
			REQUIRE(cpu.step_gpu(256u, kDt, kG, kFloorY, 2u).ok());
			CHECK(cpu.positions()[0].y >= kFloorY + kR - 1e-4f);
		}

		auto rt_res = MetalRuntime::create();
		REQUIRE(rt_res.ok());
		MetalRuntime *rt = rt_res.value();
		const std::string shader_path = resolve_repo_path("shaders/boil_rigid_batch.metal");
		RigidBatchConfig cfg{};
		cfg.max_bodies = kCount; cfg.hash_table_size = 65'536u; cfg.cell_size = 0.6f;
		cfg.bound_xz = 24.0f; cfg.jacobi_iters = 4u; cfg.msl_source_path = shader_path.c_str();

		MetalRigidBatchSolver gpu;
		REQUIRE_MESSAGE(gpu.init(rt, cfg).ok(), gpu.last_error());
		CHECK(gpu.using_gpu());
		REQUIRE(gpu.upload_bodies(init_pos, init_vel).ok());

		double total_gpu_ms = 0.0;
		for (uint32_t s = 0u; s < kSteps; ++s) {
			double step_ms = 0.0;
			REQUIRE_MESSAGE(gpu.step_gpu(kCount, kDt, kG, kFloorY, 2u, &step_ms).ok(), gpu.last_error());
			total_gpu_ms += step_ms;
		}
		const double avg_gpu_ms = total_gpu_ms / double(kSteps);

		struct CellKey {
			int32_t x, y, z;
			bool operator==(const CellKey &o) const noexcept { return x == o.x && y == o.y && z == o.z; }
		};
		struct CellHash {
			size_t operator()(const CellKey &k) const noexcept {
				return (size_t(uint32_t(k.x)) * 73856093u) ^ (size_t(uint32_t(k.y)) * 19349663u) ^ (size_t(uint32_t(k.z)) * 83492791u);
			}
		};

		const auto pos = gpu.positions(), vel = gpu.velocities();
		uint32_t nans = 0u, floor_bad = 0u, bound_bad = 0u;
		std::unordered_map<CellKey, std::vector<uint32_t>, CellHash> grid;
		grid.reserve(kCount);
		for (uint32_t i = 0u; i < kCount; ++i) {
			const BoilVec4f &p = pos[i], &v = vel[i];
			if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)
				|| !std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) { ++nans; continue; }
			if (p.y < kFloorY + p.w - 1e-4f) { ++floor_bad; }
			if (std::fabs(p.x) > cfg.bound_xz - p.w + 1e-4f || std::fabs(p.z) > cfg.bound_xz - p.w + 1e-4f) { ++bound_bad; }
			grid[CellKey{int32_t(std::floor(p.x / cfg.cell_size)), int32_t(std::floor(p.y / cfg.cell_size)), int32_t(std::floor(p.z / cfg.cell_size))}].push_back(i);
		}
		float max_pen = 0.0f;
		for (uint32_t i = 0u; i < kCount; ++i) {
			const BoilVec4f &pi = pos[i];
			const int32_t bx = int32_t(std::floor(pi.x / cfg.cell_size)), by = int32_t(std::floor(pi.y / cfg.cell_size)), bz = int32_t(std::floor(pi.z / cfg.cell_size));
			for (int32_t dz = -1; dz <= 1; ++dz) {
				for (int32_t dy = -1; dy <= 1; ++dy) {
					for (int32_t dx = -1; dx <= 1; ++dx) {
						auto it = grid.find(CellKey{bx + dx, by + dy, bz + dz});
						if (it == grid.end()) { continue; }
						for (uint32_t j : it->second) {
							if (j <= i) { continue; }
							const BoilVec4f &pj = pos[j];
							const float dxp = pi.x - pj.x, dyp = pi.y - pj.y, dzp = pi.z - pj.z;
							max_pen = std::max(max_pen, (pi.w + pj.w) - std::sqrt(dxp * dxp + dyp * dyp + dzp * dzp));
						}
					}
				}
			}
		}
		std::printf("[Boil L5_RigidSolver] GPU='%s' | backend=%s | N=%u | steps=%u | avg_gpu=%.4f ms/step | max_pen=%.5f m\n",
			rt->device_info().name, rt->using_metal4_path() ? "Metal4" : "Metal3.2", kCount, kSteps, avg_gpu_ms, max_pen);
		CHECK(nans == 0u);
		CHECK(floor_bad == 0u);
		CHECK(bound_bad == 0u);
		CHECK(max_pen < 0.05f);
		CHECK(avg_gpu_ms > 0.0);
		gpu.release();
		MetalRuntime::destroy(rt);
	}

	TEST_CASE("GpuRigidBatchSymmetricMomentumConservation") {
		constexpr uint32_t kCount = 7u;
		constexpr float kR = 0.5f, kDt = 1.0f / 60.0f;
		// 1 projectile hits body 1 (oblique, unequal mass), while body 1 simultaneously overlaps bodies 2..6 (unequal degrees: 1 vs 6).
		const std::vector<BoilVec4f> init_pos = {
			BoilVec4f{-0.90f, 0.0f, 0.0f, kR},
			BoilVec4f{ 0.00f, 0.0f, 0.0f, kR},
			BoilVec4f{ 0.85f, 0.0f, 0.0f, kR},
			BoilVec4f{ 0.00f, 0.85f, 0.0f, kR},
			BoilVec4f{ 0.00f, -0.85f, 0.0f, kR},
			BoilVec4f{ 0.00f, 0.0f, 0.85f, kR},
			BoilVec4f{ 0.00f, 0.0f, -0.85f, kR},
		};
		const std::vector<BoilVec4f> init_vel = {
			BoilVec4f{ 6.0f, 1.5f, -0.8f, 0.5f},
			BoilVec4f{ 0.0f, 0.0f,  0.0f, 1.0f},
			BoilVec4f{ 0.0f, 0.0f,  0.0f, 0.75f},
			BoilVec4f{ 0.0f, 0.0f,  0.0f, 1.25f},
			BoilVec4f{ 0.0f, 0.0f,  0.0f, 0.8f},
			BoilVec4f{ 0.0f, 0.0f,  0.0f, 1.1f},
			BoilVec4f{ 0.0f, 0.0f,  0.0f, 0.9f},
		};
		auto total_momentum = [](std::span<const BoilVec4f> vel) {
			double px = 0.0, py = 0.0, pz = 0.0;
			for (uint32_t i = 0u; i < kCount; ++i) {
				const double m = 1.0 / double(vel[i].w);
				px += m * double(vel[i].x);
				py += m * double(vel[i].y);
				pz += m * double(vel[i].z);
			}
			return std::array<double, 3>{px, py, pz};
		};
		const auto p_before = total_momentum(init_vel);

		auto rt_res = MetalRuntime::create();
		REQUIRE(rt_res.ok());
		MetalRuntime *rt = rt_res.value();
		const std::string shader_path = resolve_repo_path("shaders/boil_rigid_batch.metal");
		RigidBatchConfig cfg{};
		cfg.max_bodies = 64u; cfg.hash_table_size = 256u; cfg.cell_size = 1.2f;
		cfg.bound_xz = 100.0f; cfg.restitution = 0.4f; cfg.friction = 0.35f;
		cfg.damping = 0.0f; cfg.jacobi_iters = 4u; cfg.msl_source_path = shader_path.c_str();

		MetalRigidBatchSolver gpu;
		REQUIRE_MESSAGE(gpu.init(rt, cfg).ok(), gpu.last_error());
		REQUIRE(gpu.upload_bodies(init_pos, init_vel).ok());
		for (uint32_t s = 0u; s < 5u; ++s) {
			REQUIRE_MESSAGE(gpu.step_gpu(kCount, kDt, 0.0f, -100.0f, 2u).ok(), gpu.last_error());
		}
		const auto p_after = total_momentum(gpu.velocities());
		const double dp = std::sqrt(
			(p_after[0] - p_before[0]) * (p_after[0] - p_before[0])
			+ (p_after[1] - p_before[1]) * (p_after[1] - p_before[1])
			+ (p_after[2] - p_before[2]) * (p_after[2] - p_before[2]));
		CHECK(gpu.velocities()[0].x < init_vel[0].x - 0.1f);
		CHECK(dp < 1e-2);
		gpu.release();
		MetalRuntime::destroy(rt);
	}

	TEST_CASE("SimdAoSoAVelocitySolverParityAndDeterminism") {
		using boil::rigid::SimdVelPlan;
		using boil::rigid::solve_velocity_simd;
		using boil::substrate::JobSchedulerConfig;
		using boil::substrate::JobTier;

		auto make_multi_pt = [](
			uint32_t a, uint32_t b, SimdVec3 pa_center, SimdVec3 pb_center, SimdVec3 n,
			uint32_t pt_count, float e, float mu_s, float mu_k,
			float warm_n, float warm_t1, float warm_t2, float roll = 0.0f, float spin = 0.0f)
		{
			ContactManifold m{};
			m.slot_a = a;
			m.slot_b = b;
			m.normal = n.normalized();
			m.point_count = pt_count;
			m.restitution = e;
			m.friction_static = mu_s;
			m.friction_kinetic = mu_k;
			m.friction_rolling = roll;
			m.friction_spin = spin;
			const SimdVec3 t1 = m.normal.perpendicular();
			const SimdVec3 t2 = SimdVec3::cross(m.normal, t1).normalized();
			static constexpr float kOff[4][2] = {{-0.35f, -0.30f}, {0.35f, -0.28f}, {0.32f, 0.34f}, {-0.30f, 0.31f}};
			for (uint32_t p = 0u; p < pt_count; ++p) {
				const SimdVec3 off = (pt_count == 1u) ? SimdVec3::zero() : (t1 * kOff[p][0] + t2 * kOff[p][1]);
				m.points[p].local_a = pa_center + off;
				m.points[p].local_b = pb_center + off;
				m.points[p].penetration = 0.01f;
				m.points[p].normal_impulse = warm_n * (0.6f + 0.15f * static_cast<float>(p));
				m.points[p].tangent1_impulse = warm_t1;
				m.points[p].tangent2_impulse = warm_t2;
			}
			return m;
		};

		// Build a conflict-free color-0 set covering:
		//  - 8 dynamic-dynamic manifolds (2 TwoBodyCore4 bundles): mixed 1/2/3/4 pts, stick/slip, e=0/0.6, warm-start
		//  - 8 dynamic-static/kinematic manifolds (2 OneBodyCore4 bundles): both flipped & unflipped, static & moving kinematic
		//  - 2 tail TwoBody + 1 tail OneBody + 1 partial-DOF + 1 rolling/spin (FallbackScalar)
		std::vector<LocalSolverBody> base;
		std::vector<ContactManifold> manifolds;
		const uint32_t static_floor = 0u;
		const uint32_t kin_mover = 1u;
		base.push_back(make_static_body(static_floor));
		LocalSolverBody km{};
		km.pos = SimdVec3(0.0f, 0.0f, 0.0f);
		km.vel = SimdVec3(1.2f, 0.4f, -0.7f);
		km.omega = SimdVec3(0.15f, -0.35f, 0.2f);
		km.body_slot = kin_mover;
		km.motion_type = 1u;
		base.push_back(km);

		auto add_dyn = [&](SimdVec3 pos, SimdVec3 vel, SimdVec3 omg, float mass, SimdVec3 he, uint8_t dof = 63u) -> uint32_t {
			const uint32_t idx = static_cast<uint32_t>(base.size());
			LocalSolverBody b = make_box_body(idx, pos, mass, he);
			b.vel = vel;
			b.omega = omg;
			b.dof_mask = dof;
			base.push_back(b);
			return idx;
		};

		// 8 dynamic-dynamic pairs (16 distinct dynamic bodies).
		for (uint32_t k = 0u; k < 8u; ++k) {
			const uint32_t pts = (k % 4u) + 1u;
			const bool slip = (k & 1u) != 0u;
			const float rest = (k & 2u) != 0u ? 0.6f : 0.0f;
			const SimdVec3 n = (k % 3u == 0u) ? SimdVec3::unit_y()
				: (k % 3u == 1u) ? SimdVec3(0.3f, 0.9f, -0.2f).normalized()
				: SimdVec3(0.8f, 0.4f, 0.45f).normalized();
			const SimdVec3 center(static_cast<float>(k) * 4.0f, 2.0f, 0.0f);
			const uint32_t a = add_dyn(center - n * 0.5f, SimdVec3(slip ? 4.5f : 0.2f, 2.5f, -0.3f), SimdVec3(0.4f, -0.7f, 0.2f), 1.5f + 0.25f * float(k), SimdVec3(0.5f, 0.5f, 0.5f));
			const uint32_t b = add_dyn(center + n * 0.5f, SimdVec3(slip ? -4.0f : -0.1f, -3.0f, 0.25f), SimdVec3(-0.3f, 0.5f, -0.4f), 2.0f, SimdVec3(0.6f, 0.45f, 0.55f));
			manifolds.push_back(make_multi_pt(a, b, center, center, n, pts, rest,
				slip ? 0.2f : 1.2f, slip ? 0.15f : 1.0f,
				(k == 4u) ? 0.0f : 0.8f, (k == 4u) ? 0.0f : 0.12f, (k == 4u) ? 0.0f : -0.09f));
		}

		// 8 dynamic-static/kinematic pairs (8 distinct dynamic bodies; alternate flipped/unflipped & static/kinematic).
		for (uint32_t k = 0u; k < 8u; ++k) {
			const uint32_t pts = (k % 4u) + 1u;
			const bool slip = (k & 1u) != 0u;
			const bool flipped = (k & 2u) != 0u;
			const bool use_kin = (k >= 4u);
			const uint32_t stat = use_kin ? kin_mover : static_floor;
			const float rest = (k % 3u == 0u) ? 0.55f : 0.0f;
			const SimdVec3 n = SimdVec3(0.15f * float(k % 3u), 1.0f, -0.1f * float(k % 2u)).normalized();
			const SimdVec3 center(static_cast<float>(k) * 4.0f, 0.0f, 6.0f);
			const uint32_t d = add_dyn(center + n * 0.5f, SimdVec3(slip ? 5.0f : 0.15f, -4.0f, slip ? -3.0f : 0.1f), SimdVec3(0.5f, 0.8f, -0.6f), 1.8f, SimdVec3(0.5f, 0.5f, 0.5f));
			const uint32_t a = flipped ? stat : d;
			const uint32_t b = flipped ? d : stat;
			manifolds.push_back(make_multi_pt(a, b, center, center, flipped ? n : -n, pts, rest,
				slip ? 0.25f : 1.5f, slip ? 0.2f : 1.2f,
				(k == 7u) ? 0.0f : 0.5f, 0.07f, -0.05f));
		}

		// Tail & exotic FallbackScalar manifolds (distinct dynamic bodies in the same color).
		for (uint32_t k = 0u; k < 2u; ++k) {
			const SimdVec3 c(static_cast<float>(k) * 4.0f, 2.0f, 12.0f);
			const uint32_t a = add_dyn(c - SimdVec3(0.0f, 0.5f, 0.0f), SimdVec3(0.3f, 1.5f, 0.0f), SimdVec3(0.1f, 0.0f, 0.2f), 1.0f, SimdVec3::splat(0.5f));
			const uint32_t b = add_dyn(c + SimdVec3(0.0f, 0.5f, 0.0f), SimdVec3(-0.2f, -1.5f, 0.1f), SimdVec3(-0.1f, 0.2f, 0.0f), 1.2f, SimdVec3::splat(0.5f));
			manifolds.push_back(make_multi_pt(a, b, c, c, SimdVec3::unit_y(), 3u, 0.2f, 0.6f, 0.4f, 0.4f, 0.05f, -0.03f));
		}
		{
			const uint32_t d = add_dyn(SimdVec3(12.0f, 0.5f, 12.0f), SimdVec3(0.4f, -2.0f, 0.2f), SimdVec3::zero(), 1.0f, SimdVec3::splat(0.5f));
			manifolds.push_back(make_multi_pt(static_floor, d, SimdVec3(12.0f, 0.0f, 12.0f), SimdVec3(12.0f, 0.0f, 12.0f), SimdVec3::unit_y(), 2u, 0.0f, 0.5f, 0.4f, 0.3f, 0.02f, 0.01f));
		}
		{
			const uint32_t d = add_dyn(SimdVec3(16.0f, 0.5f, 12.0f), SimdVec3(2.0f, -2.0f, 0.0f), SimdVec3::zero(), 1.0f, SimdVec3::splat(0.5f),
				static_cast<uint8_t>(boil::matter::kDofTx | boil::matter::kDofTy));
			manifolds.push_back(make_multi_pt(static_floor, d, SimdVec3(16.0f, 0.0f, 12.0f), SimdVec3(16.0f, 0.0f, 12.0f), SimdVec3::unit_y(), 4u, 0.0f, 0.5f, 0.4f, 0.5f, 0.03f, -0.02f));
		}
		{
			const uint32_t d = add_dyn(SimdVec3(20.0f, 0.5f, 12.0f), SimdVec3(0.5f, -2.0f, 0.0f), SimdVec3(1.5f, 2.0f, -1.0f), 1.0f, SimdVec3::splat(0.5f));
			manifolds.push_back(make_multi_pt(static_floor, d, SimdVec3(20.0f, 0.0f, 12.0f), SimdVec3(20.0f, 0.0f, 12.0f), SimdVec3::unit_y(), 4u, 0.0f, 0.5f, 0.4f, 0.5f, 0.04f, 0.02f, 0.1f, 0.15f));
		}

		// Reference: scalar warm_start + solve_velocity (both with default twist and twist=0).
		for (float twist_scale : {1.0f, 0.0f}) {
			boil::rigid::ContactSolverConfig ccfg{};
			ccfg.twist_friction_scale = twist_scale;
			ccfg.restitution_velocity_threshold = 0.5f;

			ContactSolver ref_solver;
			std::vector<LocalSolverBody> ref_bodies = base;
			std::vector<CompiledContactConstraint> ref_compiled;
			ref_solver.compile(ref_bodies, manifolds, ref_compiled, boil::matter::SpacePos::origin(), ccfg);
			ref_solver.warm_start(ref_bodies, ref_compiled);
			ref_solver.solve_velocity(ref_bodies, ref_compiled, 12u, nullptr, nullptr, UINT32_MAX);

			// Single conflict-free batch for direct 4-wide NEON SIMD execution.
			const LargeIslandSplitter::BatchRange one_batch{0u, static_cast<uint32_t>(ref_compiled.size())};
			const LargeIslandSplitter::BatchRange no_serial{};

			auto run_simd = [&](uint32_t p_workers, uint32_t e_workers, bool fused_ws) {
				std::vector<LocalSolverBody> bodies = base;
				std::vector<CompiledContactConstraint> compiled;
				ContactSolver solver;
				solver.compile(bodies, manifolds, compiled, boil::matter::SpacePos::origin(), ccfg);
				JobSchedulerConfig scfg{};
				scfg.perf_workers = p_workers;
				scfg.eff_workers = e_workers;
				JobScheduler sched(scfg);
				sched.set_all_core_burst(e_workers > 0u);
				if (!fused_ws) {
					solver.warm_start(bodies, compiled);
				}
				SimdVelPlan plan;
				solve_velocity_simd(bodies, compiled, 12u, std::span(&one_batch, 1u), no_serial,
					&sched, (e_workers > 0u) ? JobTier::All : JobTier::Performance, fused_ws, plan);
				return std::pair{bodies, compiled};
			};

			const auto [b_1, c_1] = run_simd(0u, 0u, true);
			const auto [b_2p4e, c_2p4e] = run_simd(1u, 4u, true);
			const auto [b_6p, c_6p] = run_simd(5u, 0u, true);
			const auto [b_6p12e, c_6p12e] = run_simd(5u, 12u, true);
			const auto [b_unfused, c_unfused] = run_simd(5u, 0u, false);

			float max_vel_err = 0.0f, max_imp_err = 0.0f, max_unfused_err = 0.0f;
			for (size_t i = 0u; i < ref_bodies.size(); ++i) {
				max_vel_err = std::max(max_vel_err, (ref_bodies[i].vel - b_1[i].vel).length());
				max_vel_err = std::max(max_vel_err, (ref_bodies[i].omega - b_1[i].omega).length());
				max_unfused_err = std::max(max_unfused_err, (b_1[i].vel - b_unfused[i].vel).length());
				max_unfused_err = std::max(max_unfused_err, (b_1[i].omega - b_unfused[i].omega).length());
				CHECK(std::memcmp(&b_1[i].vel, &b_2p4e[i].vel, sizeof(SimdVec3)) == 0);
				CHECK(std::memcmp(&b_1[i].omega, &b_2p4e[i].omega, sizeof(SimdVec3)) == 0);
				CHECK(std::memcmp(&b_1[i].vel, &b_6p[i].vel, sizeof(SimdVec3)) == 0);
				CHECK(std::memcmp(&b_1[i].omega, &b_6p[i].omega, sizeof(SimdVec3)) == 0);
				CHECK(std::memcmp(&b_1[i].vel, &b_6p12e[i].vel, sizeof(SimdVec3)) == 0);
				CHECK(std::memcmp(&b_1[i].omega, &b_6p12e[i].omega, sizeof(SimdVec3)) == 0);
			}
			for (size_t k = 0u; k < ref_compiled.size(); ++k) {
				for (uint32_t p = 0u; p < ref_compiled[k].point_count; ++p) {
					max_imp_err = std::max(max_imp_err, std::fabs(ref_compiled[k].normal_impulse[p] - c_1[k].normal_impulse[p]));
					CHECK(std::memcmp(&c_1[k].normal_impulse[p], &c_6p12e[k].normal_impulse[p], sizeof(float)) == 0);
				}
				max_imp_err = std::max(max_imp_err, std::fabs(ref_compiled[k].tangent1_impulse - c_1[k].tangent1_impulse));
				max_imp_err = std::max(max_imp_err, std::fabs(ref_compiled[k].tangent2_impulse - c_1[k].tangent2_impulse));
				max_imp_err = std::max(max_imp_err, std::fabs(ref_compiled[k].twist_impulse - c_1[k].twist_impulse));
				CHECK(std::memcmp(&c_1[k].tangent1_impulse, &c_2p4e[k].tangent1_impulse, sizeof(float)) == 0);
				CHECK(std::memcmp(&c_1[k].tangent2_impulse, &c_6p[k].tangent2_impulse, sizeof(float)) == 0);
				CHECK(std::memcmp(&c_1[k].twist_impulse, &c_6p12e[k].twist_impulse, sizeof(float)) == 0);
			}
			CHECK(max_vel_err < 1e-5f);
			CHECK(max_imp_err < 1e-5f);
			CHECK(max_unfused_err < 1e-5f);
		}
	}
}

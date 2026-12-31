// Boil Physics Engine — Layer 6 Persistent Islands & Relative-Frame Projector Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L6_world/persistent_islands.hpp"
#include "L6_world/relative_frame_projector.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using boil::BodyHandle;
using boil::matter::BodyCreateDesc;
using boil::matter::BodyStore;
using boil::matter::ConstraintEdge;
using boil::matter::IslandSlice;
using boil::matter::LocalSolverBody;
using boil::matter::MotionType;
using boil::matter::SpacePos;
using boil::math::DQuat;
using boil::math::SimdDVec3;
using boil::math::SimdMat44;
using boil::math::SimdQuat;
using boil::math::SimdVec3;
using boil::spatial::ContactManifold;
using boil::world::IslandBuildConfig;
using boil::world::IslandBuilder;
using boil::world::RelativeFrameProjector;

ContactManifold make_contact(
	uint32_t slot_a, uint32_t slot_b, const SpacePos &base_origin,
	const SimdVec3 &normal, const SimdVec3 &local_pt) {
	ContactManifold m{};
	m.slot_a = slot_a;
	m.slot_b = slot_b;
	m.base_origin = base_origin;
	m.normal = normal;
	m.point_count = 1u;
	m.points[0].local_a = local_pt;
	m.points[0].local_b = local_pt + normal * 0.01f;
	m.points[0].penetration = 0.01f;
	return m;
}

SimdMat44 reference_world_inv_inertia(const DQuat &q, const SimdVec3 &inv_i) {
	const SimdDVec3 c0 = q.rotate(SimdDVec3::unit_x());
	const SimdDVec3 c1 = q.rotate(SimdDVec3::unit_y());
	const SimdDVec3 c2 = q.rotate(SimdDVec3::unit_z());
	const double r[3][3] = {
		{c0.x(), c1.x(), c2.x()},
		{c0.y(), c1.y(), c2.y()},
		{c0.z(), c1.z(), c2.z()},
	};
	const double d[3] = {inv_i.x(), inv_i.y(), inv_i.z()};
	SimdMat44 out = SimdMat44::zero();
	for (int col = 0; col < 3; ++col) {
		float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
		for (int row = 0; row < 3; ++row) {
			double acc = 0.0;
			for (int k = 0; k < 3; ++k) {
				acc += r[row][k] * d[k] * r[col][k];
			}
			vals[row] = static_cast<float>(acc);
		}
		out.c[col] = boil::math::SimdVec4(vals[0], vals[1], vals[2], 0.0f);
	}
	out.c[3] = boil::math::SimdVec4(0.0f, 0.0f, 0.0f, 1.0f);
	return out;
}

float max_vec3_diff(const SimdVec3 &a, const SimdVec3 &b) {
	return std::max({std::abs(a.x() - b.x()), std::abs(a.y() - b.y()), std::abs(a.z() - b.z())});
}

double max_dvec3_diff(const SimdDVec3 &a, const SimdDVec3 &b) {
	return std::max({std::abs(a.x() - b.x()), std::abs(a.y() - b.y()), std::abs(a.z() - b.z())});
}

float max_mat3x3_diff(const SimdMat44 &a, const SimdMat44 &b) {
	float worst = 0.0f;
	for (int col = 0; col < 3; ++col) {
		worst = std::max(worst, max_vec3_diff(SimdVec3(a.c[col]), SimdVec3(b.c[col])));
	}
	return worst;
}

struct ClusterFixture {
	BodyStore bodies;
	std::vector<BodyHandle> handles;
	std::vector<ContactManifold> contacts;
	std::vector<ConstraintEdge> constraints;
	SpacePos base_pos = SpacePos::origin();
	SimdDVec3 base_vel = SimdDVec3::zero();
};

ClusterFixture build_cluster(const SpacePos &base_pos, const SimdDVec3 &base_vel) {
	constexpr uint32_t kCount = 12u;
	ClusterFixture fx{};
	fx.base_pos = base_pos;
	fx.base_vel = base_vel;
	REQUIRE(fx.bodies.reserve(kCount) == boil::ErrorCode::Ok);
	fx.handles.reserve(kCount);

	for (uint32_t i = 0u; i < kCount; ++i) {
		const double angle = 0.27 * static_cast<double>(i);
		const double ring_x = std::cos(angle) * (1.2 + 0.15 * static_cast<double>(i % 4u));
		const double ring_y = 0.45 * static_cast<double>(static_cast<int>(i % 3u) - 1);
		const double ring_z = std::sin(angle) * (1.2 + 0.15 * static_cast<double>(i % 4u));

		BodyCreateDesc desc{};
		desc.position = base_pos.translated(SimdDVec3(ring_x, ring_y, ring_z));
		desc.rotation = DQuat::from_axis_angle(
			SimdDVec3(0.3 + 0.1 * i, 0.7, -0.2 + 0.05 * i), 0.18 * static_cast<double>(i + 1u));
		desc.linear_velocity = base_vel + SimdDVec3(
			0.25 * std::sin(angle), -0.18 * std::cos(angle), 0.12 * std::sin(2.0 * angle));
		desc.angular_velocity = SimdDVec3(
			0.08 * static_cast<double>(i % 3u), -0.11, 0.06 * static_cast<double>((i + 1u) % 4u));
		desc.motion_type = MotionType::Dynamic;
		desc.mass = 1.5f + 0.4f * static_cast<float>(i % 5u);
		desc.inertia_diag = SimdVec3(0.6f + 0.1f * (i % 3u), 0.8f + 0.08f * (i % 4u), 0.95f + 0.05f * (i % 5u));
		desc.start_active = true;

		const auto res = fx.bodies.create(desc);
		REQUIRE(res.ok());
		fx.handles.push_back(res.value());
	}

	// Connected chain + cross-links with contact base_origins offset across a 4096 m cell boundary.
	for (uint32_t i = 0u; i + 1u < kCount; ++i) {
		const uint32_t sa = fx.bodies.slot_of(fx.handles[i]);
		const uint32_t sb = fx.bodies.slot_of(fx.handles[i + 1u]);
		const SimdDVec3 origin_shift(
			(i % 2u == 0u) ? 2060.0 : -2060.0,
			0.25 * static_cast<double>(i),
			-0.5 * static_cast<double>(i));
		const SpacePos contact_origin = base_pos.translated(origin_shift);
		const SimdDVec3 world_off_a = fx.bodies.positions()[sa] - contact_origin;
		const SimdVec3 local_pt = world_off_a.to_vec3f();
		fx.contacts.push_back(make_contact(sa, sb, contact_origin, SimdVec3::unit_y(), local_pt));
	}
	fx.constraints.push_back(ConstraintEdge{
		fx.bodies.slot_of(fx.handles[0]), fx.bodies.slot_of(fx.handles[6]), 0u});
	fx.constraints.push_back(ConstraintEdge{
		fx.bodies.slot_of(fx.handles[3]), fx.bodies.slot_of(fx.handles[9]), 1u});
	return fx;
}

void compute_com(const BodyStore &bodies, SpacePos &out_pos, SimdDVec3 &out_vel) {
	const auto positions = bodies.positions();
	const auto lin_vels = bodies.linear_velocities();
	const auto inv_masses = bodies.inv_masses();
	const SpacePos anchor = positions[0];
	SimdDVec3 weighted_rel = SimdDVec3::zero();
	SimdDVec3 momentum = SimdDVec3::zero();
	double total_mass = 0.0;
	for (std::size_t i = 0u; i < bodies.size(); ++i) {
		const double m = 1.0 / static_cast<double>(inv_masses[i]);
		weighted_rel += (positions[i] - anchor) * m;
		momentum += lin_vels[i] * m;
		total_mass += m;
	}
	out_pos = anchor.translated(weighted_rel / total_mass);
	out_vel = momentum / total_mass;
}

} // namespace

TEST_SUITE("L6_IslandsAndFrames") {
	TEST_CASE("StaticBodyNeverBridgesIslandsAndLPTSorting") {
		BodyStore bodies;
		BodyCreateDesc floor_desc{};
		floor_desc.motion_type = MotionType::Static;
		floor_desc.start_active = false;
		const auto floor_res = bodies.create(floor_desc);
		REQUIRE(floor_res.ok());
		const uint32_t floor_slot = bodies.slot_of(floor_res.value());

		std::vector<uint32_t> box_slots;
		std::vector<ContactManifold> contacts;
		for (uint32_t i = 0u; i < 10u; ++i) {
			BodyCreateDesc box{};
			box.position = SpacePos::from_dvec3(SimdDVec3(static_cast<double>(i) * 4.0, 1.0, 0.0));
			box.motion_type = MotionType::Dynamic;
			box.start_active = true;
			const auto res = bodies.create(box);
			REQUIRE(res.ok());
			const uint32_t slot = bodies.slot_of(res.value());
			box_slots.push_back(slot);
			contacts.push_back(make_contact(slot, floor_slot, SpacePos::origin(), SimdVec3::unit_y(), SimdVec3(0.0f, 0.5f, 0.0f)));
		}

		IslandBuilder builder;
		REQUIRE(builder.build(bodies, contacts, {}) == boil::ErrorCode::Ok);
		CHECK(builder.active_island_count() == 10u);
		CHECK(builder.islands().size() == 10u);
		for (uint32_t i = 0u; i < 10u; ++i) {
			const IslandSlice &isl = builder.islands()[i];
			CHECK(isl.island_id == i);
			CHECK(builder.dynamic_body_count(i) == 1u);
			CHECK(isl.body_count == 2u); // 1 dynamic box + 1 shared static floor
			CHECK(isl.contact_count == 1u);
			CHECK(isl.constraint_count == 0u);
		}

		// Adding a constraint between boxes 7 and 8 merges only those two islands and puts it first (LPT).
		const std::array<ConstraintEdge, 2> edges = {
			ConstraintEdge{box_slots[0], floor_slot, 10u},
			ConstraintEdge{box_slots[7], box_slots[8], 11u},
		};
		REQUIRE(builder.build(bodies, contacts, edges) == boil::ErrorCode::Ok);
		CHECK(builder.active_island_count() == 9u);
		CHECK(builder.dynamic_body_count(0u) == 2u);
		CHECK(builder.islands()[0].body_count == 3u);
		CHECK(builder.islands()[0].contact_count == 2u);
		CHECK(builder.islands()[0].constraint_count == 1u);
		CHECK(builder.constraint_indices()[builder.islands()[0].constraint_offset] == 11u);
	}

	TEST_CASE("WakeOnContactAndTransitiveWake") {
		BodyStore bodies;
		BodyCreateDesc a_desc{}; a_desc.linear_velocity = SimdDVec3(2.0, 0.0, 0.0);
		BodyCreateDesc b_desc{}; b_desc.position = SpacePos::from_dvec3(SimdDVec3(1.0, 0.0, 0.0)); b_desc.start_active = false;
		BodyCreateDesc c_desc{}; c_desc.position = SpacePos::from_dvec3(SimdDVec3(2.0, 0.0, 0.0)); c_desc.start_active = false;
		const BodyHandle ha = bodies.create(a_desc).value();
		const BodyHandle hb = bodies.create(b_desc).value();
		const BodyHandle hc = bodies.create(c_desc).value();
		CHECK(bodies.is_active(ha)); CHECK(!bodies.is_active(hb)); CHECK(!bodies.is_active(hc));
		// Sleeping-sleeping edge precedes active-sleeping edge to prove transitive wake.
		const std::array<ContactManifold, 2> contacts = {
			make_contact(bodies.slot_of(hb), bodies.slot_of(hc), SpacePos::origin(), SimdVec3::unit_x(), SimdVec3(1.5f, 0.0f, 0.0f)),
			make_contact(bodies.slot_of(ha), bodies.slot_of(hb), SpacePos::origin(), SimdVec3::unit_x(), SimdVec3(0.5f, 0.0f, 0.0f)),
		};
		IslandBuilder builder;
		REQUIRE(builder.build(bodies, contacts, {}) == boil::ErrorCode::Ok);
		CHECK(bodies.is_active(ha)); CHECK(bodies.is_active(hb)); CHECK(bodies.is_active(hc));
		CHECK(builder.active_island_count() == 1u);
		CHECK(builder.dynamic_body_count(0u) == 3u);
		CHECK(builder.woken_slots().size() == 2u);
	}

	TEST_CASE("SleepingExcludedFreeBodyCoastsAndMovingStarshipStackSleeps") {
		// 1. Static + sleeping clusters produce zero active islands.
		BodyStore bodies;
		BodyCreateDesc static_desc{};
		static_desc.motion_type = MotionType::Static;
		static_desc.start_active = false;
		const BodyHandle h_static = bodies.create(static_desc).value();

		BodyCreateDesc sleep_desc{};
		sleep_desc.motion_type = MotionType::Dynamic;
		sleep_desc.start_active = false;
		const BodyHandle h_sleep_a = bodies.create(sleep_desc).value();
		const BodyHandle h_sleep_b = bodies.create(sleep_desc).value();

		const std::array<ContactManifold, 2> sleep_contacts = {
			make_contact(bodies.slot_of(h_sleep_a), bodies.slot_of(h_static), SpacePos::origin(), SimdVec3::unit_y(), SimdVec3::zero()),
			make_contact(bodies.slot_of(h_sleep_a), bodies.slot_of(h_sleep_b), SpacePos::origin(), SimdVec3::unit_y(), SimdVec3::zero()),
		};

		IslandBuilder builder;
		REQUIRE(builder.build(bodies, sleep_contacts, {}) == boil::ErrorCode::Ok);
		CHECK(builder.active_island_count() == 0u);
		CHECK(builder.islands().empty());
		CHECK(builder.body_slots().empty());
		CHECK(builder.contact_indices().empty());
		CHECK(builder.constraint_indices().empty());

		// 2. Resting stack inside a 30,000 m/s kinematic starship frame sleeps cleanly.
		BodyStore ship_bodies;
		const SimdDVec3 ship_vel(30000.0, -15000.0, 7500.0);
		BodyCreateDesc deck_desc{};
		deck_desc.motion_type = MotionType::Kinematic;
		deck_desc.linear_velocity = ship_vel;
		deck_desc.start_active = false;
		const BodyHandle h_deck = ship_bodies.create(deck_desc).value();

		BodyCreateDesc crate_desc{};
		crate_desc.motion_type = MotionType::Dynamic;
		crate_desc.linear_velocity = ship_vel + SimdDVec3(0.005, 0.0, -0.004);
		crate_desc.angular_velocity = SimdDVec3(0.002, 0.0, 0.0);
		crate_desc.start_active = true;
		const BodyHandle h_crate = ship_bodies.create(crate_desc).value();

		// 3. Free-coasting orbital body with no contacts must NOT falsely freeze.
		BodyCreateDesc orb_desc{};
		orb_desc.motion_type = MotionType::Dynamic;
		orb_desc.linear_velocity = ship_vel;
		orb_desc.start_active = true;
		const BodyHandle h_orb = ship_bodies.create(orb_desc).value();

		// 4. Sliding body on a static floor must NOT falsely freeze.
		BodyCreateDesc ground_desc{};
		ground_desc.motion_type = MotionType::Static;
		ground_desc.start_active = false;
		const BodyHandle h_ground = ship_bodies.create(ground_desc).value();

		BodyCreateDesc slider_desc{};
		slider_desc.motion_type = MotionType::Dynamic;
		slider_desc.linear_velocity = SimdDVec3(4.0, 0.0, 0.0);
		slider_desc.start_active = true;
		const BodyHandle h_slider = ship_bodies.create(slider_desc).value();

		const std::array<ContactManifold, 2> contacts = {
			make_contact(ship_bodies.slot_of(h_crate), ship_bodies.slot_of(h_deck), SpacePos::origin(), SimdVec3::unit_y(), SimdVec3::zero()),
			make_contact(ship_bodies.slot_of(h_slider), ship_bodies.slot_of(h_ground), SpacePos::origin(), SimdVec3::unit_y(), SimdVec3::zero()),
		};

		IslandBuildConfig cfg{};
		cfg.sleep_linear_threshold = 0.03f;
		cfg.sleep_angular_threshold = 0.03f;
		cfg.time_before_sleep = 0.5f;
		REQUIRE(builder.build(ship_bodies, contacts, {}, cfg) == boil::ErrorCode::Ok);
		CHECK(builder.active_island_count() == 3u);

		CHECK(builder.update_island_sleep(ship_bodies, 0.3f, cfg) == 0u);
		CHECK(ship_bodies.is_active(h_crate));
		CHECK(builder.update_island_sleep(ship_bodies, 0.25f, cfg) == 1u);
		CHECK(!ship_bodies.is_active(h_crate));
		CHECK(ship_bodies.is_active(h_orb));
		CHECK(ship_bodies.is_active(h_slider));
		CHECK(max_dvec3_diff(ship_bodies.linear_velocities()[ship_bodies.slot_of(h_crate)], crate_desc.linear_velocity) == 0.0);

		// Long coast leaves free orbital body and slider awake; rebuilding drops the slept crate.
		CHECK(builder.update_island_sleep(ship_bodies, 10.0f, cfg) == 0u);
		REQUIRE(builder.build(ship_bodies, contacts, {}, cfg) == boil::ErrorCode::Ok);
		CHECK(builder.active_island_count() == 2u);
	}

	TEST_CASE("Interstellar1e15mAnd30kmsOrbitalRelativeFrameProjectionAndWriteback") {
		const SpacePos origin_b = SpacePos::from_cell_and_local(244140625000LL, 0, 0, 0.0, 0.0, 0.0);
		const SimdDVec3 vel_b(30000.0, -15000.0, 7500.0);
		ClusterFixture fx_a = build_cluster(SpacePos::origin(), SimdDVec3::zero());
		ClusterFixture fx_b = build_cluster(origin_b, vel_b);

		SpacePos start_com_a{}, start_com_b{};
		SimdDVec3 start_vel_a{}, start_vel_b{};
		compute_com(fx_a.bodies, start_com_a, start_vel_a);
		compute_com(fx_b.bodies, start_com_b, start_vel_b);

		IslandBuilder builder_a, builder_b;
		IslandBuildConfig cfg{};
		cfg.allow_sleep = false;

		constexpr double kDt = 1.0 / 60.0;
		constexpr uint32_t kSteps = 60u;
		std::vector<LocalSolverBody> locals_a(12u), locals_b(12u);
		std::vector<SimdVec3> deltas_a(12u), deltas_b(12u);

		for (uint32_t step = 0u; step < kSteps; ++step) {
			REQUIRE(builder_a.build(fx_a.bodies, fx_a.contacts, fx_a.constraints, cfg) == boil::ErrorCode::Ok);
			REQUIRE(builder_b.build(fx_b.bodies, fx_b.contacts, fx_b.constraints, cfg) == boil::ErrorCode::Ok);
			REQUIRE(builder_a.active_island_count() == 1u);
			REQUIRE(builder_b.active_island_count() == 1u);

			const IslandSlice &isl_a = builder_a.islands()[0];
			const IslandSlice &isl_b = builder_b.islands()[0];
			REQUIRE(isl_a.body_count == 12u);
			REQUIRE(isl_b.body_count == 12u);

			REQUIRE(RelativeFrameProjector::project_island_to_local(
				isl_a, builder_a.body_slots(), fx_a.bodies, builder_a.contact_indices(), fx_a.contacts, locals_a).ok());
			REQUIRE(RelativeFrameProjector::project_island_to_local(
				isl_b, builder_b.body_slots(), fx_b.bodies, builder_b.contact_indices(), fx_b.contacts, locals_b).ok());

			if (step == 0u) {
				for (uint32_t i = 0u; i < 12u; ++i) {
					CHECK(max_vec3_diff(locals_a[i].pos, locals_b[i].pos) < 1e-6f);
					CHECK(max_vec3_diff(locals_a[i].vel, locals_b[i].vel) < 1e-6f);
					CHECK(max_vec3_diff(locals_a[i].omega, locals_b[i].omega) < 1e-6f);
					CHECK(max_mat3x3_diff(locals_a[i].world_inv_inertia, locals_b[i].world_inv_inertia) < 1e-6f);
					const SimdMat44 ref_inv_i = reference_world_inv_inertia(
						fx_b.bodies.rotations()[locals_b[i].body_slot], locals_b[i].inv_inertia_diag);
					CHECK(max_mat3x3_diff(locals_b[i].world_inv_inertia, ref_inv_i) < 1e-6f);
				}
				for (std::size_t c = 0u; c < fx_a.contacts.size(); ++c) {
					CHECK(fx_b.contacts[c].base_origin == isl_b.origin_pos);
					CHECK(max_vec3_diff(fx_a.contacts[c].points[0].local_a, fx_b.contacts[c].points[0].local_a) < 1e-6f);
					CHECK(max_vec3_diff(fx_a.contacts[c].points[0].local_b, fx_b.contacts[c].points[0].local_b) < 1e-6f);
				}
			}

			auto apply_solver = [&](std::vector<LocalSolverBody> &locals, std::vector<SimdVec3> &deltas) {
				for (uint32_t i = 0u; i < 12u; ++i) {
					const float sign = (i % 2u == 0u) ? 1.0f : -1.0f;
					locals[i].vel += SimdVec3(0.015f * sign, 0.008f * sign, -0.01f * sign) * locals[i].inv_mass;
					locals[i].omega += locals[i].world_inv_inertia.transform_dir(
						SimdVec3(0.003f * sign, -0.002f * sign, 0.004f * sign));
					deltas[i] = locals[i].vel * static_cast<float>(kDt) + SimdVec3(0.0005f * sign, 0.0f, -0.0003f * sign);
				}
			};
			apply_solver(locals_a, deltas_a);
			apply_solver(locals_b, deltas_b);

			REQUIRE(RelativeFrameProjector::integrate_and_writeback_island(isl_a, locals_a, deltas_a, kDt, fx_a.bodies).ok());
			REQUIRE(RelativeFrameProjector::integrate_and_writeback_island(isl_b, locals_b, deltas_b, kDt, fx_b.bodies).ok());
		}

		for (uint32_t i = 0u; i < 12u; ++i) {
			for (uint32_t j = i + 1u; j < 12u; ++j) {
				const uint32_t sa_a = fx_a.bodies.slot_of(fx_a.handles[i]);
				const uint32_t sb_a = fx_a.bodies.slot_of(fx_a.handles[j]);
				const uint32_t sa_b = fx_b.bodies.slot_of(fx_b.handles[i]);
				const uint32_t sb_b = fx_b.bodies.slot_of(fx_b.handles[j]);
				CHECK(max_dvec3_diff(
					fx_a.bodies.positions()[sb_a] - fx_a.bodies.positions()[sa_a],
					fx_b.bodies.positions()[sb_b] - fx_b.bodies.positions()[sa_b]) < 1e-5);
				CHECK(max_dvec3_diff(
					fx_a.bodies.linear_velocities()[sb_a] - fx_a.bodies.linear_velocities()[sa_a],
					fx_b.bodies.linear_velocities()[sb_b] - fx_b.bodies.linear_velocities()[sa_b]) < 1e-5);
			}
		}

		SpacePos end_com_a{}, end_com_b{};
		SimdDVec3 end_vel_a{}, end_vel_b{};
		compute_com(fx_a.bodies, end_com_a, end_vel_a);
		compute_com(fx_b.bodies, end_com_b, end_vel_b);
		const SimdDVec3 expected_shift = vel_b * (static_cast<double>(kSteps) * kDt) + (end_com_a - start_com_a);
		CHECK(max_dvec3_diff(end_com_b - start_com_b, expected_shift) < 1e-5);
		CHECK(max_dvec3_diff(end_vel_b, vel_b + end_vel_a) < 1e-5);
		CHECK(end_com_b.cx > origin_b.cx);
	}

	TEST_CASE("WritebackRespectsDofMaskAndSkipsStaticKinematic") {
		BodyStore bodies;
		BodyCreateDesc s_desc{}; s_desc.motion_type = MotionType::Static; s_desc.start_active = false;
		BodyCreateDesc k_desc{}; k_desc.motion_type = MotionType::Kinematic; k_desc.linear_velocity = SimdDVec3(3.0, 0.0, 0.0);
		BodyCreateDesc p_desc{}; p_desc.motion_type = MotionType::Dynamic; p_desc.dof_mask = boil::matter::kDofPlane2D;
		BodyCreateDesc z_desc{}; z_desc.motion_type = MotionType::Dynamic; z_desc.dof_mask = 0u;
		const std::array<uint32_t, 4> slots = {
			bodies.slot_of(bodies.create(s_desc).value()),
			bodies.slot_of(bodies.create(k_desc).value()),
			bodies.slot_of(bodies.create(p_desc).value()),
			bodies.slot_of(bodies.create(z_desc).value()),
		};

		IslandSlice isl{};
		isl.body_count = 4u;
		isl.origin_pos = SpacePos::origin();
		isl.origin_vel = SimdDVec3(10.0, 20.0, 30.0);
		std::array<LocalSolverBody, 4> locals{};
		for (std::size_t i = 0u; i < 4u; ++i) {
			locals[i].body_slot = slots[i];
			locals[i].vel = SimdVec3(1.0f, 2.0f, 3.0f);
			locals[i].omega = SimdVec3(0.5f, 0.6f, 0.7f);
		}
		const std::array<SimdVec3, 4> deltas = {
			SimdVec3(1.0f, 1.0f, 1.0f), SimdVec3(1.0f, 1.0f, 1.0f),
			SimdVec3(0.1f, 0.2f, 0.3f), SimdVec3(0.4f, 0.5f, 0.6f),
		};

		REQUIRE(RelativeFrameProjector::integrate_and_writeback_island(isl, locals, deltas, 0.1, bodies).ok());
		CHECK(bodies.positions()[slots[0]] == SpacePos::origin());
		CHECK(max_dvec3_diff(bodies.linear_velocities()[slots[0]], SimdDVec3::zero()) == 0.0);
		CHECK(bodies.positions()[slots[1]] == SpacePos::origin());
		CHECK(max_dvec3_diff(bodies.linear_velocities()[slots[1]], SimdDVec3(3.0, 0.0, 0.0)) == 0.0);
		CHECK(max_dvec3_diff(bodies.linear_velocities()[slots[2]], SimdDVec3(11.0, 22.0, 0.0)) < 1e-6);
		CHECK(max_dvec3_diff(bodies.angular_velocities()[slots[2]], SimdDVec3(0.0, 0.0, 0.7)) < 1e-6);
		CHECK(max_dvec3_diff(bodies.positions()[slots[2]].to_dvec3(), SimdDVec3(1.1, 2.2, 0.0)) < 1e-6);
		CHECK(std::abs(bodies.rotations()[slots[2]].z()) > 0.01);
		CHECK(std::abs(bodies.rotations()[slots[2]].x()) < 1e-12);
		CHECK(std::abs(bodies.rotations()[slots[2]].y()) < 1e-12);
		CHECK(bodies.positions()[slots[3]] == SpacePos::origin());
		CHECK(max_dvec3_diff(bodies.linear_velocities()[slots[3]], SimdDVec3::zero()) == 0.0);
		CHECK(max_dvec3_diff(bodies.angular_velocities()[slots[3]], SimdDVec3::zero()) == 0.0);
	}
}

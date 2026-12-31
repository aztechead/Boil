// Boil Physics Engine — Permanent First-Principles End-to-End Proof Suite
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include <boil/boil.hpp>
#include <boil/boil_c.h>
#include "L3_matter/space_coord.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr double kCellMeters = 4096.0;
constexpr int64_t kCell1e15 = 244140625000LL; // 1.0e15 m exactly
constexpr double kDt = 1.0 / 60.0;

[[nodiscard]] boil::WorldDesc make_world_desc(boil::Vec3d gravity = boil::Vec3d{0.0, -boil::units::kGravityEarth, 0.0}) noexcept {
	boil::WorldDesc desc{};
	desc.enable_metal_gpu = false;
	desc.power_profile = boil::PowerProfile::CpuOnly;
	desc.worker_threads = 2u;
	desc.uniform_gravity = gravity;
	return desc;
}

[[nodiscard]] bool is_finite3d(boil::Vec3d v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] bool is_finite3f(boil::Vec3f v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] boil::Vec3d world_diff(const boil::WorldPos &a, const boil::WorldPos &b) noexcept {
	return boil::Vec3d{
		static_cast<double>(a.cell_x - b.cell_x) * kCellMeters + (a.local_x - b.local_x),
		static_cast<double>(a.cell_y - b.cell_y) * kCellMeters + (a.local_y - b.local_y),
		static_cast<double>(a.cell_z - b.cell_z) * kCellMeters + (a.local_z - b.local_z),
	};
}

[[nodiscard]] double vec_len(boil::Vec3d v) noexcept {
	return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

[[nodiscard]] boil::Vec3d rotate_vec(boil::Quatd q, boil::Vec3d v) noexcept {
	const boil::Vec3d u{q.x, q.y, q.z};
	const double uv = u.x * v.x + u.y * v.y + u.z * v.z;
	const boil::Vec3d cx{
		u.y * v.z - u.z * v.y,
		u.z * v.x - u.x * v.z,
		u.x * v.y - u.y * v.x,
	};
	const double s = 2.0 * q.w;
	const double uu = u.x * u.x + u.y * u.y + u.z * u.z;
	return boil::Vec3d{
		v.x * (q.w * q.w - uu) + u.x * (2.0 * uv) + cx.x * s,
		v.y * (q.w * q.w - uu) + u.y * (2.0 * uv) + cx.y * s,
		v.z * (q.w * q.w - uu) + u.z * (2.0 * uv) + cx.z * s,
	};
}

[[nodiscard]] boil::Vec3d inv_rotate_vec(boil::Quatd q, boil::Vec3d v) noexcept {
	return rotate_vec(boil::Quatd{-q.x, -q.y, -q.z, q.w}, v);
}

[[nodiscard]] boil::Quatd quat_axis_angle_d(boil::Vec3d axis, double angle_rad) noexcept {
	const double len = vec_len(axis);
	const double s = std::sin(0.5 * angle_rad) / len;
	return boil::Quatd{axis.x * s, axis.y * s, axis.z * s, std::cos(0.5 * angle_rad)};
}

[[nodiscard]] boil::BodyHandle make_static_floor(boil::World &w, double top_y = 0.0) noexcept {
	auto sh = w.create_box_shape(boil::Vec3f{30.0f, 0.5f, 30.0f}, 0.0f);
	REQUIRE(sh.ok());
	boil::BodyDesc bd{};
	bd.shape = sh.value();
	bd.motion_type = boil::MotionType::Static;
	bd.position = boil::WorldPos::from_meters(0.0, top_y - 0.5, 0.0);
	bd.start_active = false;
	auto bh = w.create_body(bd);
	REQUIRE(bh.ok());
	return bh.value();
}

void wait_until_sleep(boil::World &w, int max_steps = 360) noexcept {
	for (int i = 0; i < max_steps; ++i) {
		REQUIRE(w.step(kDt).ok());
		if (w.active_body_count() == 0u) {
			return;
		}
	}
	CHECK(w.active_body_count() == 0u);
}

} // namespace

TEST_SUITE("FirstPrinciplesE2E") {

	TEST_CASE("SubstepsForceAndTorqueInvariance") {
		const std::array<uint32_t, 3> substeps_list = {{1u, 4u, 8u}};
		std::array<double, 3> vx_single{};
		std::array<double, 3> wy_single{};
		std::array<double, 3> vx_ten{};
		std::array<double, 3> wy_ten{};

		for (std::size_t idx = 0u; idx < substeps_list.size(); ++idx) {
			auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			auto box = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.0f);
			REQUIRE(box.ok());
			boil::BodyDesc bd{};
			bd.shape = box.value();
			bd.mass = 2.0f;
			bd.inertia_diag = boil::Vec3f{1.0f, 2.0f, 3.0f};
			bd.linear_damping = 0.0f;
			bd.angular_damping = 0.0f;
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());

			REQUIRE(w->apply_force(bh.value(), boil::Vec3d{12.0, 0.0, 0.0}).ok());
			REQUIRE(w->apply_torque(bh.value(), boil::Vec3d{0.0, 6.0, 0.0}).ok());
			REQUIRE(w->step(kDt, substeps_list[idx]).ok());
			vx_single[idx] = w->get_body_linear_velocity(bh.value()).value().x;
			wy_single[idx] = w->get_body_angular_velocity(bh.value()).value().y;

			for (int s = 1; s < 10; ++s) {
				REQUIRE(w->apply_force(bh.value(), boil::Vec3d{12.0, 0.0, 0.0}).ok());
				REQUIRE(w->apply_torque(bh.value(), boil::Vec3d{0.0, 6.0, 0.0}).ok());
				REQUIRE(w->step(kDt, substeps_list[idx]).ok());
			}
			vx_ten[idx] = w->get_body_linear_velocity(bh.value()).value().x;
			wy_ten[idx] = w->get_body_angular_velocity(bh.value()).value().y;
			boil::World::destroy(w);
		}

		for (std::size_t i = 0u; i < 3u; ++i) {
			CHECK(vx_single[i] == doctest::Approx(0.1).epsilon(1.0e-4));
			CHECK(wy_single[i] == doctest::Approx(0.05).epsilon(1.0e-4));
			CHECK(vx_single[i] == doctest::Approx(vx_single[0]).epsilon(1.0e-4));
			CHECK(wy_single[i] == doctest::Approx(wy_single[0]).epsilon(1.0e-4));
			CHECK(vx_ten[i] == doctest::Approx(1.0).epsilon(1.0e-4));
			CHECK(wy_ten[i] == doctest::Approx(0.5).epsilon(1.0e-4));
		}
	}

	TEST_CASE("GRD14_SupportLossWakingAllTriggers") {
		// (a) destroy_body(floor)
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			const boil::BodyHandle floor = make_static_floor(*w);
			auto box = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.02f);
			REQUIRE(box.ok());
			boil::BodyDesc bd{};
			bd.shape = box.value();
			bd.position = boil::WorldPos::from_meters(0.0, 0.52, 0.0);
			auto crate = w->create_body(bd);
			REQUIRE(crate.ok());
			wait_until_sleep(*w);
			const double y0 = w->get_body_pose(crate.value()).value().position.local_y;
			REQUIRE(w->destroy_body(floor));
			for (int i = 0; i < 30; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->get_body_pose(crate.value()).value().position.local_y < y0 - 0.1);
			boil::World::destroy(w);
		}

		// (b) set_body_pose(floor, y=-100)
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			const boil::BodyHandle floor = make_static_floor(*w);
			auto box = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.02f);
			REQUIRE(box.ok());
			boil::BodyDesc bd{};
			bd.shape = box.value();
			bd.position = boil::WorldPos::from_meters(0.0, 0.52, 0.0);
			auto crate = w->create_body(bd);
			REQUIRE(crate.ok());
			wait_until_sleep(*w);
			const double y0 = w->get_body_pose(crate.value()).value().position.local_y;
			REQUIRE(w->set_body_pose(floor, boil::WorldPose{boil::WorldPos::from_meters(0.0, -100.0, 0.0), boil::Quatd::identity()}).ok());
			for (int i = 0; i < 30; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->get_body_pose(crate.value()).value().position.local_y < y0 - 0.1);
			boil::World::destroy(w);
		}

		// (c) apply_terrain_crater under sleeping crate
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			boil::TerrainDesc td{};
			td.origin = boil::WorldPos::from_meters(-16.0, 0.0, -16.0);
			td.width = 33u;
			td.height = 33u;
			td.cell_scale = boil::Vec3f{1.0f, 1.0f, 1.0f};
			td.deformable = true;
			auto th = w->create_terrain(td);
			REQUIRE(th.ok());
			auto box = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.02f);
			REQUIRE(box.ok());
			boil::BodyDesc bd{};
			bd.shape = box.value();
			bd.position = boil::WorldPos::from_meters(0.0, 0.52, 0.0);
			auto crate = w->create_body(bd);
			REQUIRE(crate.ok());
			wait_until_sleep(*w);
			const double y0 = w->get_body_pose(crate.value()).value().position.local_y;
			auto cr = w->apply_terrain_crater(th.value(), boil::WorldPos::from_meters(0.0, 0.0, 0.0), 50000.0f, 2.5f);
			REQUIRE(cr.ok());
			REQUIRE(cr.value().deformed);
			for (int i = 0; i < 30; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->get_body_pose(crate.value()).value().position.local_y < y0 - 0.05);
			boil::World::destroy(w);
		}

		// (d) destroy_body(lower_box) in sleeping stack
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			(void)make_static_floor(*w);
			auto box = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.02f);
			REQUIRE(box.ok());
			boil::BodyDesc b0{};
			b0.shape = box.value();
			b0.position = boil::WorldPos::from_meters(0.0, 0.52, 0.0);
			boil::BodyDesc b1 = b0;
			b1.position = boil::WorldPos::from_meters(0.0, 1.54, 0.0);
			auto h0 = w->create_body(b0);
			auto h1 = w->create_body(b1);
			REQUIRE(h0.ok());
			REQUIRE(h1.ok());
			wait_until_sleep(*w);
			const double y0 = w->get_body_pose(h1.value()).value().position.local_y;
			REQUIRE(w->destroy_body(h0.value()));
			for (int i = 0; i < 30; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->get_body_pose(h1.value()).value().position.local_y < y0 - 0.1);
			boil::World::destroy(w);
		}

		// (e) destroy_joint suspending sleeping body
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			auto sph = w->create_sphere_shape(0.3f);
			REQUIRE(sph.ok());
			boil::BodyDesc bd{};
			bd.shape = sph.value();
			bd.mass = 5.0f;
			bd.linear_damping = 0.2f;
			bd.angular_damping = 0.2f;
			bd.position = boil::WorldPos::from_meters(0.0, 3.0, 0.0);
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());
			boil::JointDesc jd{};
			jd.kind = boil::JointKind::Distance;
			jd.body_a = bh.value();
			jd.body_b = boil::BodyHandle::invalid();
			jd.has_world_anchor = true;
			jd.world_anchor = boil::WorldPos::from_meters(0.0, 5.0, 0.0);
			jd.min_limit = 2.0f;
			jd.max_limit = 2.0f;
			auto jh = w->create_joint(jd);
			REQUIRE(jh.ok());
			wait_until_sleep(*w);
			const double y0 = w->get_body_pose(bh.value()).value().position.local_y;
			REQUIRE(w->destroy_joint(jh.value()));
			for (int i = 0; i < 30; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->get_body_pose(bh.value()).value().position.local_y < y0 - 0.1);
			boil::World::destroy(w);
		}
	}

	TEST_CASE("GroundAnchoredPulleyPathSwingTwistAndBreakageJoints") {
		auto wr = boil::World::create(make_world_desc());
		REQUIRE(wr.ok());
		boil::World *w = wr.value();

		auto sph = w->create_sphere_shape(0.3f);
		auto box = w->create_box_shape(boil::Vec3f{0.3f, 0.3f, 0.3f}, 0.02f);
		REQUIRE(sph.ok());
		REQUIRE(box.ok());

		// Ground-anchored Fixed, Point, Distance hold at world anchor without skyward explosion.
		{
			auto mk_dyn = [&](double x, double y) -> boil::BodyHandle {
				boil::BodyDesc bd{};
				bd.shape = sph.value();
				bd.mass = 5.0f;
				bd.position = boil::WorldPos::from_meters(x, y, 0.0);
				auto bh = w->create_body(bd);
				REQUIRE(bh.ok());
				return bh.value();
			};
			const boil::BodyHandle bf = mk_dyn(-10.0, 5.0);
			const boil::BodyHandle bp = mk_dyn(-6.0, 4.0);
			const boil::BodyHandle bd_body = mk_dyn(-2.0, 3.0);

			boil::JointDesc jf{};
			jf.kind = boil::JointKind::Fixed;
			jf.body_a = bf;
			jf.has_world_anchor = true;
			jf.world_anchor = boil::WorldPos::from_meters(-10.0, 5.0, 0.0);
			auto hf = w->create_joint(jf);
			REQUIRE(hf.ok());

			boil::JointDesc jp{};
			jp.kind = boil::JointKind::Point;
			jp.body_a = bp;
			jp.local_pos_a = boil::Vec3f{0.0f, 1.0f, 0.0f};
			jp.has_world_anchor = true;
			jp.world_anchor = boil::WorldPos::from_meters(-6.0, 5.0, 0.0);
			auto hp = w->create_joint(jp);
			REQUIRE(hp.ok());

			boil::JointDesc jdist{};
			jdist.kind = boil::JointKind::Distance;
			jdist.body_a = bd_body;
			jdist.has_world_anchor = true;
			jdist.world_anchor = boil::WorldPos::from_meters(-2.0, 5.0, 0.0);
			jdist.min_limit = 2.0f;
			jdist.max_limit = 2.0f;
			auto hd = w->create_joint(jdist);
			REQUIRE(hd.ok());

			// Sleeping body with ground-anchored Fixed joint must not wake/mutate.
			boil::BodyDesc sleep_bd{};
			sleep_bd.shape = box.value();
			sleep_bd.mass = 5.0f;
			sleep_bd.start_active = false;
			sleep_bd.position = boil::WorldPos::from_meters(-14.0, 5.0, 0.0);
			auto bsleep = w->create_body(sleep_bd);
			REQUIRE(bsleep.ok());
			boil::JointDesc jsleep{};
			jsleep.kind = boil::JointKind::Fixed;
			jsleep.body_a = bsleep.value();
			jsleep.has_world_anchor = true;
			jsleep.world_anchor = boil::WorldPos::from_meters(-14.0, 5.0, 0.0);
			auto hsleep = w->create_joint(jsleep);
			REQUIRE(hsleep.ok());

			for (int i = 0; i < 120; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			const auto pf = w->get_body_pose(bf).value().position;
			const auto pp = w->get_body_pose(bp).value().position;
			const auto pd = w->get_body_pose(bd_body).value().position;
			const auto ps = w->get_body_pose(bsleep.value()).value().position;
			CHECK(vec_len(world_diff(pf, jf.world_anchor)) < 0.15);
			CHECK(vec_len(world_diff(pp, boil::WorldPos::from_meters(-6.0, 4.0, 0.0))) < 0.15);
			CHECK(vec_len(world_diff(pd, jdist.world_anchor)) == doctest::Approx(2.0).epsilon(0.15));
			CHECK(pf.local_y < 6.0);
			CHECK(pp.local_y < 6.0);
			CHECK(pd.local_y < 6.0);
			CHECK(vec_len(world_diff(ps, sleep_bd.position)) < 1.0e-9);

			// Cleanup attached joints when destroying bodies.
			REQUIRE(w->destroy_body(bf));
			REQUIRE(w->destroy_body(bp));
			REQUIRE(w->destroy_body(bd_body));
			REQUIRE(w->destroy_body(bsleep.value()));
			CHECK(w->joint_count() == 0u);
		}

		// Pulley: equal masses stay balanced; unequal masses translate cleanly.
		{
			auto run_pulley = [&](float ma, float mb, double &out_ya, double &out_yb) {
				boil::BodyDesc a{};
				a.shape = box.value();
				a.mass = ma;
				a.linear_damping = 0.0f;
				a.angular_damping = 0.0f;
				a.position = boil::WorldPos::from_meters(2.0, 2.0, 0.0);
				boil::BodyDesc b = a;
				b.mass = mb;
				b.position = boil::WorldPos::from_meters(6.0, 2.0, 0.0);
				auto ha = w->create_body(a);
				auto hb = w->create_body(b);
				REQUIRE(ha.ok());
				REQUIRE(hb.ok());

				boil::JointDesc jp{};
				jp.kind = boil::JointKind::Pulley;
				jp.body_a = ha.value();
				jp.body_b = hb.value();
				jp.ratio = 1.0f;
				jp.has_fixed_points = true;
				jp.fixed_point_a = boil::WorldPos::from_meters(2.0, 5.0, 0.0);
				jp.fixed_point_b = boil::WorldPos::from_meters(6.0, 5.0, 0.0);
				auto jh = w->create_joint(jp);
				REQUIRE(jh.ok());
				for (int i = 0; i < 60; ++i) {
					REQUIRE(w->step(kDt).ok());
				}
				out_ya = w->get_body_pose(ha.value()).value().position.local_y;
				out_yb = w->get_body_pose(hb.value()).value().position.local_y;
				REQUIRE(w->destroy_body(ha.value()));
				REQUIRE(w->destroy_body(hb.value()));
				CHECK(w->joint_count() == 0u);
			};

			double ya = 0.0, yb = 0.0;
			run_pulley(5.0f, 5.0f, ya, yb);
			CHECK(ya == doctest::Approx(2.0).epsilon(0.05));
			CHECK(yb == doctest::Approx(2.0).epsilon(0.05));

			run_pulley(10.0f, 5.0f, ya, yb);
			CHECK(ya < 1.5);
			CHECK(yb > 2.5);
			CHECK(std::abs((ya - 2.0) + (yb - 2.0)) < 0.15);
		}

		// Path joint constrains body along path_p0 -> path_p1 segment.
		{
			boil::BodyDesc anc{};
			anc.shape = box.value();
			anc.motion_type = boil::MotionType::Static;
			anc.start_active = false;
			anc.position = boil::WorldPos::from_meters(12.0, 0.0, 0.0);
			auto ha = w->create_body(anc);
			REQUIRE(ha.ok());

			boil::BodyDesc car{};
			car.shape = sph.value();
			car.mass = 2.0f;
			car.linear_damping = 0.0f;
			car.position = boil::WorldPos::from_meters(12.5, 2.0, 0.0);
			car.linear_velocity = boil::Vec3d{3.0, 0.0, 0.0};
			auto hb = w->create_body(car);
			REQUIRE(hb.ok());

			boil::JointDesc jp{};
			jp.kind = boil::JointKind::Path;
			jp.body_a = ha.value();
			jp.body_b = hb.value();
			jp.path_p0 = boil::Vec3f{0.0f, 2.0f, 0.0f};
			jp.path_p1 = boil::Vec3f{4.0f, 2.0f, 0.0f};
			jp.has_limits = true;
			jp.min_limit = 0.0f;
			jp.max_limit = 4.0f;
			REQUIRE(w->create_joint(jp).ok());

			for (int i = 0; i < 60; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			const auto p = w->get_body_pose(hb.value()).value().position;
			CHECK(p.local_y == doctest::Approx(2.0).epsilon(0.1));
			CHECK(std::abs(p.local_z) < 0.1);
			CHECK(p.local_x >= 11.9);
			CHECK(p.local_x <= 16.1);
			REQUIRE(w->destroy_body(ha.value()));
			REQUIRE(w->destroy_body(hb.value()));
			CHECK(w->joint_count() == 0u);
		}

		// SwingTwist 1D cone (min_limit = 0, max_limit = 0.5) clamps swing angle <= 0.55 rad.
		{
			boil::BodyDesc anc{};
			anc.shape = sph.value();
			anc.motion_type = boil::MotionType::Static;
			anc.start_active = false;
			anc.position = boil::WorldPos::from_meters(20.0, 5.0, 0.0);
			auto ha = w->create_body(anc);
			REQUIRE(ha.ok());

			boil::BodyDesc bob{};
			bob.shape = box.value();
			bob.mass = 2.0f;
			bob.linear_damping = 0.05f;
			bob.angular_damping = 0.05f;
			bob.position = boil::WorldPos::from_meters(20.0, 4.0, 0.0);
			auto hb = w->create_body(bob);
			REQUIRE(hb.ok());

			boil::JointDesc jst{};
			jst.kind = boil::JointKind::SwingTwist;
			jst.body_a = ha.value();
			jst.body_b = hb.value();
			jst.local_pos_a = boil::Vec3f{0.0f, 0.0f, 0.0f};
			jst.local_pos_b = boil::Vec3f{0.0f, 1.0f, 0.0f};
			jst.local_axis_a = boil::Vec3f{0.0f, -1.0f, 0.0f};
			jst.local_axis_b = boil::Vec3f{0.0f, -1.0f, 0.0f};
			jst.local_normal_a = boil::Vec3f{1.0f, 0.0f, 0.0f};
			jst.has_limits = true;
			jst.min_limit = 0.0f;
			jst.max_limit = 0.5f;
			jst.twist_min = -0.1f;
			jst.twist_max = 0.1f;
			REQUIRE(w->create_joint(jst).ok());
			REQUIRE(w->apply_impulse(hb.value(), boil::Vec3d{25.0, 0.0, 0.0}).ok());

			double max_angle = 0.0;
			double last_angle = 0.0;
			for (int i = 0; i < 120; ++i) {
				REQUIRE(w->step(kDt).ok());
				const auto q = w->get_body_pose(hb.value()).value().rotation;
				const boil::Vec3d down = rotate_vec(q, boil::Vec3d{0.0, -1.0, 0.0});
				const double c = std::max(-1.0, std::min(1.0, -down.y));
				const double ang = std::acos(c);
				last_angle = ang;
				if (ang > max_angle) {
					max_angle = ang;
				}
			}
			CHECK(max_angle <= 0.65);
			CHECK(last_angle <= 0.52);
			REQUIRE(w->destroy_body(ha.value()));
			REQUIRE(w->destroy_body(hb.value()));
			CHECK(w->joint_count() == 0u);
		}

		// Breakable joint reports is_joint_broken() == true and non-zero reaction.
		{
			boil::BodyDesc heavy{};
			heavy.shape = box.value();
			heavy.mass = 100.0f;
			heavy.position = boil::WorldPos::from_meters(28.0, 5.0, 0.0);
			auto bh = w->create_body(heavy);
			REQUIRE(bh.ok());

			boil::JointDesc jb{};
			jb.kind = boil::JointKind::Fixed;
			jb.body_a = bh.value();
			jb.has_world_anchor = true;
			jb.world_anchor = boil::WorldPos::from_meters(28.0, 5.0, 0.0);
			jb.break_force = 50.0f;
			jb.break_torque = 50.0f;
			auto jh = w->create_joint(jb);
			REQUIRE(jh.ok());

			for (int i = 0; i < 10; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->is_joint_broken(jh.value()));
			const auto rx = w->get_joint_reaction(jh.value());
			REQUIRE(rx.ok());
			CHECK(rx.value().broken);
			CHECK(rx.value().linear_impulse > 0.0f);
		}

		boil::World::destroy(w);
	}

	TEST_CASE("DYN08_DzhanibekovGyroscopeAndF64AngularPrecision") {
		auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
		REQUIRE(wr.ok());
		boil::World *w = wr.value();

		auto box = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.0f);
		REQUIRE(box.ok());

		// Torque-free asymmetric body I=(1,2,3), omega=(0.1, 5.0, 0.0).
		boil::BodyDesc bd{};
		bd.shape = box.value();
		bd.mass = 1.0f;
		bd.inertia_diag = boil::Vec3f{1.0f, 2.0f, 3.0f};
		bd.linear_damping = 0.0f;
		bd.angular_damping = 0.0f;
		bd.angular_velocity = boil::Vec3d{0.1, 5.0, 0.0};
		auto bh = w->create_body(bd);
		REQUIRE(bh.ok());

		const boil::Vec3d inertia{1.0, 2.0, 3.0};
		auto ang_mom_world = [&](boil::BodyHandle h) -> boil::Vec3d {
			const boil::Quatd q = w->get_body_pose(h).value().rotation;
			const boil::Vec3d ww = w->get_body_angular_velocity(h).value();
			const boil::Vec3d wl = inv_rotate_vec(q, ww);
			const boil::Vec3d ll{inertia.x * wl.x, inertia.y * wl.y, inertia.z * wl.z};
			return rotate_vec(q, ll);
		};

		const boil::Vec3d l0 = ang_mom_world(bh.value());
		const double l0_mag = vec_len(l0);
		double max_rel_dl = 0.0;
		bool flipped = false;

		for (int i = 0; i < 600; ++i) {
			REQUIRE(w->step(kDt).ok());
			const boil::Vec3d l = ang_mom_world(bh.value());
			const double rel = vec_len(boil::Vec3d{l.x - l0.x, l.y - l0.y, l.z - l0.z}) / l0_mag;
			if (rel > max_rel_dl) {
				max_rel_dl = rel;
			}
			const boil::Quatd q = w->get_body_pose(bh.value()).value().rotation;
			const boil::Vec3d wl = inv_rotate_vec(q, w->get_body_angular_velocity(bh.value()).value());
			if (wl.y < -3.0) {
				flipped = true;
			}
		}
		CHECK(max_rel_dl < 1.0e-4);
		CHECK(flipped);

		// F64 angular velocity precision retention (no f32 truncation).
		constexpr double kExactWx = 0.123456789012345;
		boil::BodyDesc bd2{};
		bd2.shape = box.value();
		bd2.mass = 1.0f;
		bd2.inertia_diag = boil::Vec3f{1.0f, 1.0f, 1.0f};
		bd2.linear_damping = 0.0f;
		bd2.angular_damping = 0.0f;
		bd2.position = boil::WorldPos::from_meters(10.0, 0.0, 0.0);
		bd2.angular_velocity = boil::Vec3d{kExactWx, 0.0, 0.0};
		auto bh2 = w->create_body(bd2);
		REQUIRE(bh2.ok());
		for (int i = 0; i < 60; ++i) {
			REQUIRE(w->step(kDt).ok());
		}
		const double got_wx = w->get_body_angular_velocity(bh2.value()).value().x;
		CHECK(std::abs(got_wx - kExactWx) < 1.0e-12);

		boil::World::destroy(w);
	}

	TEST_CASE("VelocityVerletOrbitAndReferenceFramesE2E") {
		auto run_orbit = [](int64_t cell_x) {
			auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			constexpr double kR0 = 100.0;
			constexpr double kMu = 1.0e4;
			constexpr double kVc = 10.0;
			const boil::WorldPos center = boil::WorldPos::from_cell_local(cell_x, 0, 0, 0.0, 0.0, 0.0);
			boil::GravitySourceDesc gs{};
			gs.center = center;
			gs.mu_gm = kMu;
			gs.surface_radius = 1.0;
			REQUIRE(w->add_gravity_source(gs).ok());

			auto sph = w->create_sphere_shape(0.5f);
			REQUIRE(sph.ok());
			boil::BodyDesc bd{};
			bd.shape = sph.value();
			bd.mass = 1.0f;
			bd.linear_damping = 0.0f;
			bd.angular_damping = 0.0f;
			bd.position = boil::WorldPos::from_cell_local(cell_x, 0, 0, kR0, 0.0, 0.0);
			bd.linear_velocity = boil::Vec3d{0.0, kVc, 0.0};
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());

			const double e0 = 0.5 * kVc * kVc - kMu / kR0;
			double max_rel_de = 0.0;
			double max_rel_dr = 0.0;
			for (int i = 0; i < 2000; ++i) {
				REQUIRE(w->step(kDt).ok());
				const boil::WorldPos p = w->get_body_pose(bh.value()).value().position;
				const boil::Vec3d v = w->get_body_linear_velocity(bh.value()).value();
				const double r = vec_len(world_diff(p, center));
				const double v2 = v.x * v.x + v.y * v.y + v.z * v.z;
				const double e = 0.5 * v2 - kMu / r;
				const double rel_de = std::abs(e - e0) / std::abs(e0);
				const double rel_dr = std::abs(r - kR0) / kR0;
				if (rel_de > max_rel_de) max_rel_de = rel_de;
				if (rel_dr > max_rel_dr) max_rel_dr = rel_dr;
			}
			CHECK(max_rel_de < 1.0e-9);
			CHECK(max_rel_dr < 1.0e-4);
			boil::World::destroy(w);
		};

		run_orbit(0);
		run_orbit(kCell1e15);

		// Decision #3A: unified frame-local creation parity + true inertial dynamics (no fictitious Coriolis/centrifugal kicks).
		{
			auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			boil::FrameDesc fd{};
			fd.local_origin = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
			fd.local_velocity = boil::Vec3d{0.0, 0.0, 0.0};
			fd.local_acceleration = boil::Vec3d{2.0, 0.0, 0.0};
			fd.local_angular_velocity = boil::Vec3d{0.0, 0.0, 1.0};
			fd.local_angular_acceleration = boil::Vec3d{0.0, 0.0, 0.5};
			auto fh = w->create_frame(fd);
			REQUIRE(fh.ok());

			auto sph = w->create_sphere_shape(0.25f);
			REQUIRE(sph.ok());
			boil::BodyDesc bd{};
			bd.shape = sph.value();
			bd.frame = fh.value();
			bd.mass = 1.0f;
			bd.linear_damping = 0.0f;
			bd.angular_damping = 0.0f;
			bd.position = boil::WorldPos::from_meters(3.0, 0.0, 0.0);
			bd.linear_velocity = boil::Vec3d{0.0, 2.0, 0.0};
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());

			// Creation converts frame-local (p=(3,0,0), v=(0,2,0)) into world inertial state:
			// v_w = V_f + Omega x r_w + R * v_local = (0,0,0) + (0,0,1) x (3,0,0) + (0,2,0) = (0,5,0).
			const boil::WorldPos p0 = w->get_body_pose(bh.value()).value().position;
			const boil::Vec3d v0 = w->get_body_linear_velocity(bh.value()).value();
			const boil::Vec3d w0 = w->get_body_angular_velocity(bh.value()).value();
			CHECK(p0.local_x == doctest::Approx(3.0).epsilon(1e-9));
			CHECK(p0.local_y == doctest::Approx(0.0).epsilon(1e-9));
			CHECK(v0.x == doctest::Approx(0.0).epsilon(1e-9));
			CHECK(v0.y == doctest::Approx(5.0).epsilon(1e-9));
			CHECK(w0.z == doctest::Approx(1.0).epsilon(1e-9));

			// In zero-g, the Dynamic body travels along an exact inertial straight line (no phantom accelerations).
			for (int i = 0; i < 60; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			const boil::WorldPos p1 = w->get_body_pose(bh.value()).value().position;
			const boil::Vec3d v1 = w->get_body_linear_velocity(bh.value()).value();
			const boil::Vec3d w1 = w->get_body_angular_velocity(bh.value()).value();
			CHECK(v1.x == doctest::Approx(0.0).epsilon(1e-9));
			CHECK(v1.y == doctest::Approx(5.0).epsilon(1e-9));
			CHECK(v1.z == doctest::Approx(0.0).epsilon(1e-9));
			CHECK(w1.z == doctest::Approx(1.0).epsilon(1e-9));
			CHECK(p1.local_x == doctest::Approx(3.0).epsilon(1e-6));
			CHECK(p1.local_y == doctest::Approx(5.0).epsilon(1e-6));
			CHECK(p1.local_z == doctest::Approx(0.0).epsilon(1e-6));
			boil::World::destroy(w);
		}

		// Frame-attached Dynamic body resting on a rotating + translating Static platform stays co-moving with the frame.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			boil::FrameDesc fd{};
			fd.local_velocity = boil::Vec3d{1.0, 0.0, 0.0};
			fd.local_angular_velocity = boil::Vec3d{0.0, 2.0, 0.0};
			auto fh = w->create_frame(fd);
			REQUIRE(fh.ok());

			auto slab = w->create_box_shape(boil::Vec3f{10.0f, 0.5f, 10.0f}, 0.0f);
			auto box = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.0f);
			REQUIRE(slab.ok());
			REQUIRE(box.ok());
			boil::BodyDesc pd{};
			pd.shape = slab.value();
			pd.frame = fh.value();
			pd.motion_type = boil::MotionType::Static;
			pd.position = boil::WorldPos::from_meters(0.0, -0.5, 0.0);
			pd.start_active = false;
			REQUIRE(w->create_body(pd).ok());

			boil::BodyDesc bd{};
			bd.shape = box.value();
			bd.frame = fh.value();
			bd.mass = 2.0f;
			bd.position = boil::WorldPos::from_meters(0.0, 0.5, 0.0);
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());

			for (int i = 0; i < 60; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			const auto pose = w->get_body_pose(bh.value()).value();
			const boil::Vec3d v = w->get_body_linear_velocity(bh.value()).value();
			const boil::Vec3d omega = w->get_body_angular_velocity(bh.value()).value();
			CHECK(pose.position.local_x == doctest::Approx(1.0).epsilon(0.02));
			CHECK(pose.position.local_y == doctest::Approx(0.5).epsilon(0.02));
			CHECK(v.x == doctest::Approx(1.0).epsilon(0.01));
			CHECK(v.y == doctest::Approx(0.0).epsilon(0.01));
			CHECK(omega.y == doctest::Approx(2.0).epsilon(0.01));
			boil::World::destroy(w);
		}

		// Rotating + translating static platform carries CharacterVirtual with V + Omega x r (ORB-17).
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			boil::FrameDesc fd{};
			fd.local_velocity = boil::Vec3d{1.0, 0.0, 0.0};
			fd.local_angular_velocity = boil::Vec3d{0.0, 2.0, 0.0};
			auto fh = w->create_frame(fd);
			REQUIRE(fh.ok());

			auto slab = w->create_box_shape(boil::Vec3f{10.0f, 0.5f, 10.0f}, 0.0f);
			REQUIRE(slab.ok());
			boil::BodyDesc pd{};
			pd.shape = slab.value();
			pd.frame = fh.value();
			pd.motion_type = boil::MotionType::Static;
			pd.position = boil::WorldPos::from_meters(0.0, -0.5, 0.0);
			pd.start_active = false;
			auto ph = w->create_body(pd);
			REQUIRE(ph.ok());

			boil::CharacterDesc cd{};
			cd.position = boil::WorldPos::from_meters(3.0, 0.96, 0.0);
			cd.half_height = 0.6f;
			cd.radius = 0.35f;
			auto ch = w->create_character(cd);
			REQUIRE(ch.ok());

			// Step once to seat character, then verify exact transport over 10 ticks.
			REQUIRE(w->step(kDt).ok());
			const boil::WorldPos c0 = w->get_character_position(ch.value()).value();
			const auto fs0 = w->get_frame_world_state(fh.value()).value();
			const boil::Vec3d r_local = inv_rotate_vec(fs0.orientation, world_diff(c0, fs0.origin));
			for (int i = 0; i < 10; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			const boil::WorldPos c1 = w->get_character_position(ch.value()).value();
			const auto fs1 = w->get_frame_world_state(fh.value()).value();
			const boil::Vec3d expected_rel = rotate_vec(fs1.orientation, r_local);
			const boil::Vec3d actual_rel = world_diff(c1, fs1.origin);
			CHECK(vec_len(boil::Vec3d{actual_rel.x - expected_rel.x, actual_rel.y - expected_rel.y, actual_rel.z - expected_rel.z}) < 0.08);
			CHECK(c1.local_z < -0.5); // moved along -Z via (0,2,0) x (3,0,0) = (0,0,-6)
			boil::World::destroy(w);
		}

		// sample_terrain_height(terrain, WorldPos) preserves sub-millimeter precision at 10^15 m.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			std::array<float, 17u * 17u> heights{};
			for (uint32_t gz = 0u; gz < 17u; ++gz) {
				for (uint32_t gx = 0u; gx < 17u; ++gx) {
					heights[gz * 17u + gx] = 0.01f * static_cast<float>(gx);
				}
			}
			boil::TerrainDesc td{};
			td.origin = boil::WorldPos::from_cell_local(kCell1e15, 0, 0, -8.0, 0.0, -8.0);
			td.width = 17u;
			td.height = 17u;
			td.cell_scale = boil::Vec3f{1.0f, 1.0f, 1.0f};
			td.initial_heights = heights.data();
			td.deformable = false;
			auto th = w->create_terrain(td);
			REQUIRE(th.ok());

			const auto h0 = w->sample_terrain_height(th.value(), boil::WorldPos::from_cell_local(kCell1e15, 0, 0, 0.0, 0.0, 0.0));
			const auto h1 = w->sample_terrain_height(th.value(), boil::WorldPos::from_cell_local(kCell1e15, 0, 0, 0.05, 0.0, 0.0));
			REQUIRE(h0.ok());
			REQUIRE(h1.ok());
			CHECK((h1.value() - h0.value()) == doctest::Approx(0.0005).epsilon(1.0e-3));
			boil::World::destroy(w);
		}
	}

	TEST_CASE("FluidAndAeroFirstPrinciplesE2E") {
		// WaterSolver under Moon gravity: hydrostatic pressure & buoyancy without 6x Earth overshoot.
		{
			auto wr = boil::World::create(make_world_desc(boil::Vec3d{0.0, -1.62, 0.0}));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			boil::WaterDesc wd{};
			wd.origin = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
			wd.dim_x = 16u;
			wd.dim_y = 8u;
			wd.dim_z = 16u;
			wd.cell_size = 1.0f;
			wd.surface_y = 0.0f;
			wd.rest_depth = 8.0f;
			wd.density = 1000.0f;
			wd.enable_3d_gpu = false;
			auto wh = w->create_water_volume(wd);
			REQUIRE(wh.ok());

			const auto ws = w->sample_water(wh.value(), boil::WorldPos::from_meters(0.0, -1.0, 0.0));
			REQUIRE(ws.ok());
			CHECK(ws.value().submerged);
			CHECK(ws.value().pressure == doctest::Approx(1620.0).epsilon(0.05));

			auto cube = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.0f);
			REQUIRE(cube.ok());
			boil::BodyDesc bd{};
			bd.shape = cube.value();
			bd.mass = 500.0f;
			bd.linear_damping = 0.5f;
			bd.position = boil::WorldPos::from_meters(0.0, -0.35, 0.0);
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());

			double max_y = -10.0;
			for (int i = 0; i < 300; ++i) {
				REQUIRE(w->step(kDt).ok());
				const double y = w->get_body_pose(bh.value()).value().position.local_y;
				if (y > max_y) max_y = y;
			}
			const double final_y = w->get_body_pose(bh.value()).value().position.local_y;
			CHECK(max_y < 0.6);
			CHECK(final_y > -0.25);
			CHECK(final_y < 0.25);
			boil::World::destroy(w);
		}

		// Switching WaterSolver from Balanced -> CpuOnly does not leak stale 3D velocity.
		{
			boil::WorldDesc wd_cfg = make_world_desc();
			wd_cfg.enable_metal_gpu = true;
			wd_cfg.power_profile = boil::PowerProfile::Balanced;
			auto wr = boil::World::create(wd_cfg);
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			boil::WaterDesc wd{};
			wd.origin = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
			wd.dim_x = 16u;
			wd.dim_y = 16u;
			wd.dim_z = 16u;
			wd.cell_size = 1.0f;
			wd.surface_y = 0.0f;
			wd.rest_depth = 8.0f;
			wd.density = 1000.0f;
			wd.enable_3d_gpu = true;
			auto wh = w->create_water_volume(wd);
			REQUIRE(wh.ok());

			auto sph = w->create_sphere_shape(0.6f);
			REQUIRE(sph.ok());
			boil::BodyDesc boat{};
			boat.shape = sph.value();
			boat.mass = 200.0f;
			boat.position = boil::WorldPos::from_meters(0.0, -0.5, 0.0);
			boat.linear_velocity = boil::Vec3d{15.0, 0.0, 0.0};
			auto bh = w->create_body(boat);
			REQUIRE(bh.ok());
			for (int i = 0; i < 10; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			REQUIRE(w->destroy_body(bh.value()));
			w->set_power_profile(boil::PowerProfile::CpuOnly);
			for (int i = 0; i < 120; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			const auto ws = w->sample_water(wh.value(), boil::WorldPos::from_meters(2.0, -0.5, 0.0));
			REQUIRE(ws.ok());
			CHECK(is_finite3f(ws.value().velocity));
			CHECK(std::abs(ws.value().velocity.x) < 10.0f);
			boil::World::destroy(w);
		}

		// AeroSurface boundedness, body destruction safety, set_atmosphere clearing, and wind/wave waking.
		{
			auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			boil::AtmosphereDesc atmo{};
			atmo.spherical = false;
			atmo.sea_level_y = 0.0;
			atmo.sea_level_density = boil::units::kSeaLevelAirDensity;
			REQUIRE(w->set_atmosphere(atmo).ok());

			auto wing_box = w->create_box_shape(boil::Vec3f{0.5f, 0.1f, 0.5f}, 0.0f);
			REQUIRE(wing_box.ok());
			boil::BodyDesc bd{};
			bd.shape = wing_box.value();
			bd.mass = 1.0f;
			bd.linear_damping = 0.0f;
			bd.angular_damping = 0.0f;
			bd.linear_velocity = boil::Vec3d{100.0, 0.0, 0.0};
			auto flyer = w->create_body(bd);
			REQUIRE(flyer.ok());

			boil::AeroSurfaceDesc wing{};
			wing.body = flyer.value();
			wing.area = 5.0f;
			wing.local_normal = boil::Vec3f{0.0f, 1.0f, 0.0f};
			wing.local_chord = boil::Vec3f{1.0f, 0.0f, 0.0f};
			REQUIRE(w->add_aero_surface(wing).ok());

			for (int i = 0; i < 120; ++i) {
				REQUIRE(w->step(kDt).ok());
				const auto v = w->get_body_linear_velocity(flyer.value()).value();
				REQUIRE(is_finite3d(v));
				CHECK(vec_len(v) < 500.0);
			}

			// Destroying winged body must not hijack wing onto newly created body.
			REQUIRE(w->destroy_body(flyer.value()));
			boil::BodyDesc b2 = bd;
			b2.position = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
			b2.linear_velocity = boil::Vec3d::zero();
			auto replacement = w->create_body(b2);
			REQUIRE(replacement.ok());
			REQUIRE(w->set_ambient_wind(boil::Vec3f{20.0f, 0.0f, 0.0f}).ok());
			for (int i = 0; i < 20; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(std::abs(w->get_body_linear_velocity(replacement.value()).value().y) < 1.0e-3);

			// Re-calling set_atmosphere clears old aero surfaces.
			boil::BodyDesc b3 = bd;
			b3.position = boil::WorldPos::from_meters(20.0, 0.0, 0.0);
			b3.linear_velocity = boil::Vec3d{50.0, 0.0, 0.0};
			auto cleared_body = w->create_body(b3);
			REQUIRE(cleared_body.ok());
			boil::AeroSurfaceDesc w3 = wing;
			w3.body = cleared_body.value();
			w3.local_normal = boil::Vec3f{-0.2f, 0.98f, 0.0f};
			REQUIRE(w->add_aero_surface(w3).ok());
			REQUIRE(w->set_atmosphere(atmo).ok()); // clears aero surfaces
			REQUIRE(w->step(kDt).ok());
			CHECK(std::abs(w->get_body_linear_velocity(cleared_body.value()).value().y) < 1.0e-3);

			// Strong wind wakes sleeping body.
			boil::BodyDesc sleeper{};
			sleeper.shape = wing_box.value();
			sleeper.mass = 1.0f;
			sleeper.start_active = false;
			sleeper.position = boil::WorldPos::from_meters(-20.0, 0.0, 0.0);
			auto sh = w->create_body(sleeper);
			REQUIRE(sh.ok());
			REQUIRE(w->set_ambient_wind(boil::Vec3f{40.0f, 0.0f, 0.0f}).ok());
			for (int i = 0; i < 10; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->get_body_linear_velocity(sh.value()).value().x > 0.5);
			boil::World::destroy(w);
		}

		// Passing water wave wakes sleeping floating body.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			boil::WaterDesc wd{};
			wd.origin = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
			wd.dim_x = 32u;
			wd.dim_y = 8u;
			wd.dim_z = 32u;
			wd.cell_size = 1.0f;
			wd.surface_y = 0.0f;
			wd.rest_depth = 8.0f;
			wd.density = 1000.0f;
			wd.enable_3d_gpu = false;
			REQUIRE(w->create_water_volume(wd).ok());

			auto cube = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.0f);
			REQUIRE(cube.ok());
			boil::BodyDesc buoy{};
			buoy.shape = cube.value();
			buoy.mass = 500.0f;
			buoy.start_active = false;
			buoy.position = boil::WorldPos::from_meters(3.0, 0.0, 0.0);
			auto bh = w->create_body(buoy);
			REQUIRE(bh.ok());
			CHECK(w->active_body_count() == 0u);

			boil::BodyDesc splash{};
			splash.shape = cube.value();
			splash.mass = 2000.0f;
			splash.position = boil::WorldPos::from_meters(0.0, 2.0, 0.0);
			splash.linear_velocity = boil::Vec3d{0.0, -15.0, 0.0};
			REQUIRE(w->create_body(splash).ok());

			for (int i = 0; i < 60; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			const auto p = w->get_body_pose(bh.value()).value().position;
			CHECK((std::abs(p.local_y) + std::abs(p.local_x - 3.0)) > 1.0e-3);
			boil::World::destroy(w);
		}
	}

	TEST_CASE("SoftBodyHairCharacterVehicleRagdollE2E") {
		// SoftBody cloth wind billowing vs vacuum + pin survival across swap-remove.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			boil::AtmosphereDesc atmo{};
			atmo.sea_level_density = boil::units::kSeaLevelAirDensity;
			atmo.ambient_wind = boil::Vec3f{0.0f, 0.0f, 15.0f};
			REQUIRE(w->set_atmosphere(atmo).ok());

			auto cloth_v = w->create_cloth_grid(boil::WorldPos::from_meters(0.0, 5.0, 0.0), 6u, 6u, 0.2f, 1.5f, true, false);
			auto cloth_h = w->create_cloth_grid(boil::WorldPos::from_meters(4.0, 5.0, 0.0), 6u, 6u, 0.2f, 1.5f, true, true);
			REQUIRE(cloth_v.ok());
			REQUIRE(cloth_h.ok());
			for (int i = 0; i < 60; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			std::vector<boil::Vec3f> vv(36u), vh(36u);
			REQUIRE(w->get_soft_body_vertices(cloth_v.value(), vv).value() == 36u);
			REQUIRE(w->get_soft_body_vertices(cloth_h.value(), vh).value() == 36u);
			float mean_z = 0.0f;
			for (const auto &p : vv) {
				CHECK(is_finite3f(p));
				mean_z += p.z;
			}
			for (const auto &p : vh) {
				CHECK(is_finite3f(p));
			}
			CHECK((mean_z / 36.0f) > 0.05f);

			// Pin survival across unrelated destroy_body swap-remove.
			auto box = w->create_box_shape(boil::Vec3f{0.25f, 0.25f, 0.25f}, 0.0f);
			REQUIRE(box.ok());
			boil::BodyDesc u_desc{};
			u_desc.shape = box.value();
			u_desc.motion_type = boil::MotionType::Static;
			u_desc.start_active = false;
			u_desc.position = boil::WorldPos::from_meters(-20.0, 0.0, 0.0);
			auto unrelated = w->create_body(u_desc);
			boil::BodyDesc a_desc = u_desc;
			a_desc.position = boil::WorldPos::from_meters(10.0, 6.0, 0.0);
			auto anchor = w->create_body(a_desc);
			REQUIRE(unrelated.ok());
			REQUIRE(anchor.ok());
			auto cloth_p = w->create_cloth_grid(boil::WorldPos::from_meters(10.0, 6.0, 0.0), 4u, 4u, 0.2f, 1.0f, false, false);
			REQUIRE(cloth_p.ok());
			REQUIRE(w->pin_soft_body_vertex(cloth_p.value(), 0u, anchor.value(), boil::Vec3f{0.0f, 0.0f, 0.0f}, 0.0f).ok());
			REQUIRE(w->destroy_body(unrelated.value()));
			REQUIRE(w->set_body_pose(anchor.value(), boil::WorldPose{boil::WorldPos::from_meters(11.0, 6.5, 0.0), boil::Quatd::identity()}).ok());
			for (int i = 0; i < 30; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			std::vector<boil::Vec3f> vp(16u);
			REQUIRE(w->get_soft_body_vertices(cloth_p.value(), vp).value() == 16u);
			CHECK(vp[0].x == doctest::Approx(1.0f).epsilon(0.15f));
			CHECK(vp[0].y == doctest::Approx(0.5f).epsilon(0.15f));

			CHECK(w->destroy_soft_body(cloth_v.value()));
			CHECK(w->destroy_soft_body(cloth_h.value()));
			CHECK(w->destroy_soft_body(cloth_p.value()));
			boil::World::destroy(w);
		}

		// Vacuum cloth hangs straight down without lateral billowing.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			boil::AtmosphereDesc vac{};
			vac.sea_level_density = 0.0;
			REQUIRE(w->set_atmosphere(vac).ok());
			auto cloth = w->create_cloth_grid(boil::WorldPos::from_meters(0.0, 5.0, 0.0), 6u, 6u, 0.2f, 1.5f, true, false);
			REQUIRE(cloth.ok());
			for (int i = 0; i < 60; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			std::vector<boil::Vec3f> vv(36u);
			REQUIRE(w->get_soft_body_vertices(cloth.value(), vv).value() == 36u);
			float mean_z = 0.0f;
			for (const auto &p : vv) mean_z += p.z;
			CHECK(std::abs(mean_z / 36.0f) < 1.0e-3f);
			boil::World::destroy(w);
		}

		// HairSim flows downwind in AirSolver wind with finite vertices.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			boil::AtmosphereDesc atmo{};
			atmo.sea_level_density = boil::units::kSeaLevelAirDensity;
			atmo.ambient_wind = boil::Vec3f{15.0f, 0.0f, 0.0f};
			REQUIRE(w->set_atmosphere(atmo).ok());

			boil::HairDesc hd{};
			hd.origin = boil::WorldPos::from_meters(0.0, 2.0, 0.0);
			hd.strand_count = 8u;
			hd.verts_per_strand = 6u;
			hd.segment_length = 0.1f;
			hd.mass_per_vertex = 0.01f;
			auto hh = w->create_hair(hd);
			REQUIRE(hh.ok());
			for (int i = 0; i < 60; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			std::vector<boil::Vec3f> hv(48u);
			REQUIRE(w->get_hair_vertices(hh.value(), hv).value() == 48u);
			float root_x = 0.0f, tip_x = 0.0f;
			for (uint32_t s = 0u; s < 8u; ++s) {
				root_x += hv[s * 6u].x;
				tip_x += hv[s * 6u + 5u].x;
			}
			for (const auto &p : hv) {
				CHECK(is_finite3f(p));
			}
			CHECK((tip_x / 8.0f) > (root_x / 8.0f) + 0.05f);
			CHECK(w->destroy_hair(hh.value()));
			CHECK_FALSE(w->destroy_hair(hh.value()));
			boil::World::destroy(w);
		}

		// Character: gravity fall, landing, jump, stairs, steep ramp blocking, dynamic crate push, cleanup.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			(void)make_static_floor(*w, 0.0);

			// 3 climbable steps along +Z (0.25 m rise < 0.35 m max_step_height).
			for (int s = 0; s < 3; ++s) {
				const float h = 0.25f * static_cast<float>(s + 1);
				auto step_sh = w->create_box_shape(boil::Vec3f{2.0f, 0.5f * h, 0.5f}, 0.0f);
				REQUIRE(step_sh.ok());
				boil::BodyDesc sd{};
				sd.shape = step_sh.value();
				sd.motion_type = boil::MotionType::Static;
				sd.start_active = false;
				sd.position = boil::WorldPos::from_meters(0.0, 0.5 * h, 3.0 + static_cast<double>(s) * 1.0);
				REQUIRE(w->create_body(sd).ok());
			}

			// Steep ramp (65 deg > 50 deg max_slope_rad) at x = 8.
			auto ramp_sh = w->create_box_shape(boil::Vec3f{2.0f, 0.2f, 2.5f}, 0.0f);
			REQUIRE(ramp_sh.ok());
			boil::BodyDesc rd{};
			rd.shape = ramp_sh.value();
			rd.motion_type = boil::MotionType::Static;
			rd.start_active = false;
			rd.position = boil::WorldPos::from_meters(8.0, 1.5, 3.0);
			rd.rotation = quat_axis_angle_d(boil::Vec3d{1.0, 0.0, 0.0}, -boil::units::deg_to_rad(65.0));
			REQUIRE(w->create_body(rd).ok());

			// Light dynamic crate at x = -8.
			auto crate_sh = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.02f);
			REQUIRE(crate_sh.ok());
			boil::BodyDesc crd{};
			crd.shape = crate_sh.value();
			crd.mass = 5.0f;
			crd.position = boil::WorldPos::from_meters(-8.0, 0.5, 1.5);
			auto crate = w->create_body(crd);
			REQUIRE(crate.ok());

			boil::CharacterDesc cd{};
			cd.position = boil::WorldPos::from_meters(0.0, 3.0, 0.0);
			cd.apply_gravity = true;
			auto ch = w->create_character(cd);
			REQUIRE(ch.ok());
			for (int i = 0; i < 60; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			const auto landed = w->get_character_state(ch.value()).value();
			CHECK(landed.ground_state == boil::CharacterGroundState::OnGround);
			CHECK(landed.position.local_y == doctest::Approx(0.95).epsilon(0.1));

			REQUIRE(w->jump_character(ch.value(), 6.0).ok());
			for (int i = 0; i < 10; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->get_character_state(ch.value()).value().position.local_y > landed.position.local_y + 0.3);
			for (int i = 0; i < 90; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->get_character_state(ch.value()).value().ground_state == boil::CharacterGroundState::OnGround);

			// Walk up stairs.
			REQUIRE(w->set_character_horizontal_velocity(ch.value(), boil::Vec3d{0.0, 0.0, 3.5}).ok());
			for (int i = 0; i < 110; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->get_character_state(ch.value()).value().position.local_y > landed.position.local_y + 0.5);

			// Blocked by steep ramp.
			boil::CharacterDesc cd_ramp = cd;
			cd_ramp.position = boil::WorldPos::from_meters(8.0, 1.0, 0.0);
			auto ch_ramp = w->create_character(cd_ramp);
			REQUIRE(ch_ramp.ok());
			REQUIRE(w->set_character_horizontal_velocity(ch_ramp.value(), boil::Vec3d{0.0, 0.0, 3.5}).ok());
			for (int i = 0; i < 90; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->get_character_state(ch_ramp.value()).value().position.local_y < 2.2);

			// Push dynamic crate.
			boil::CharacterDesc cd_push = cd;
			cd_push.position = boil::WorldPos::from_meters(-8.0, 1.0, 0.0);
			auto ch_push = w->create_character(cd_push);
			REQUIRE(ch_push.ok());
			REQUIRE(w->set_character_horizontal_velocity(ch_push.value(), boil::Vec3d{0.0, 0.0, 3.0}).ok());
			for (int i = 0; i < 90; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->get_body_pose(crate.value()).value().position.local_z > 1.7);

			CHECK(w->destroy_character(ch.value()));
			CHECK_FALSE(w->destroy_character(ch.value()));
			CHECK(w->destroy_character(ch_ramp.value()));
			CHECK(w->destroy_character(ch_push.value()));
			boil::World::destroy(w);
		}

		// Vehicle drives forward, compresses suspension, spins wheels.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			(void)make_static_floor(*w, 0.0);

			auto ch_sh = w->create_box_shape(boil::Vec3f{0.9f, 0.3f, 2.0f}, 0.02f);
			REQUIRE(ch_sh.ok());
			boil::BodyDesc cbd{};
			cbd.shape = ch_sh.value();
			cbd.mass = 1200.0f;
			cbd.linear_damping = 0.05f;
			cbd.angular_damping = 0.1f;
			cbd.position = boil::WorldPos::from_meters(0.0, 0.85, 0.0);
			auto chassis = w->create_body(cbd);
			REQUIRE(chassis.ok());

			std::array<boil::WheelDesc, 4> wheels{};
			const float wx[4] = {-0.85f, 0.85f, -0.85f, 0.85f};
			const float wz[4] = {1.4f, 1.4f, -1.4f, -1.4f};
			for (std::size_t i = 0u; i < 4u; ++i) {
				wheels[i].local_attach = boil::Vec3f{wx[i], -0.1f, wz[i]};
				wheels[i].is_driven = true;
				wheels[i].is_steerable = (i < 2u);
			}
			boil::VehicleDesc vd{};
			vd.kind = boil::VehicleKind::Wheeled;
			vd.chassis = chassis.value();
			auto vh = w->create_vehicle(vd, wheels);
			REQUIRE(vh.ok());
			boil::VehicleInputDesc inp{};
			inp.throttle = 1.0f;
			REQUIRE(w->set_vehicle_input(vh.value(), inp).ok());

			for (int i = 0; i < 120; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			const auto cp = w->get_body_pose(chassis.value()).value().position;
			CHECK(cp.local_z > 1.0);
			std::array<boil::WheelStateReport, 4> ws{};
			REQUIRE(w->get_vehicle_wheels(vh.value(), ws).value() == 4u);
			uint32_t grounded_cnt = 0u;
			for (const auto &st : ws) {
				if (st.grounded) {
					++grounded_cnt;
					CHECK(st.suspension_force > 0.0f);
					CHECK(st.suspension_len < wheels[0].max_len);
				}
				CHECK(std::abs(st.spin_angle_rad) > 1.0f);
			}
			CHECK(grounded_cnt >= 2u);
			CHECK(w->destroy_vehicle(vh.value()));
			CHECK_FALSE(w->destroy_vehicle(vh.value()));
			boil::World::destroy(w);
		}

		// Ragdoll 16-bone humanoid tumbles cleanly onto floor without bone explosion and cleans up.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			(void)make_static_floor(*w, 0.0);

			boil::RagdollDesc rd{};
			rd.root_pose = boil::WorldPose{boil::WorldPos::from_meters(0.0, 2.0, 0.0), boil::Quatd::identity()};
			auto rh = w->create_ragdoll_humanoid_16(rd);
			REQUIRE(rh.ok());
			std::array<boil::BodyHandle, 16> bones{};
			REQUIRE(w->get_ragdoll_bones(rh.value(), bones).value() == 16u);
			for (const auto b : bones) {
				CHECK(w->is_body_alive(b));
			}

			for (int i = 0; i < 120; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			const boil::WorldPos root_p = w->get_body_pose(bones[0]).value().position;
			CHECK(root_p.local_y < 1.8);
			for (const auto b : bones) {
				const boil::WorldPos bp = w->get_body_pose(b).value().position;
				CHECK(std::isfinite(bp.local_y));
				CHECK(bp.local_y > -0.5);
				CHECK(vec_len(world_diff(bp, root_p)) < 3.0);
			}
			CHECK(w->destroy_ragdoll(rh.value()));
			CHECK_FALSE(w->destroy_ragdoll(rh.value()));
			for (const auto b : bones) {
				CHECK_FALSE(w->is_body_alive(b));
			}
			boil::World::destroy(w);
		}
	}

	TEST_CASE("C11AbiV2SmokeProof") {
		CHECK(boil_c_abi_version() == 2u);
		BoilWorldDesc wdesc = boil_world_desc_default();
		wdesc.enable_metal_gpu = false;
		wdesc.power_profile = BOIL_POWER_CPU_ONLY;
		BoilWorld *world = nullptr;
		REQUIRE(boil_world_create(&wdesc, &world) == BOIL_OK);
		REQUIRE(world != nullptr);

		// Gravity
		uint32_t gid = 0u;
		REQUIRE(boil_gravity_add_source(world, BoilWorldPos{0, 0, 0, 0.0, -1000.0, 0.0}, 1.0e8, 10.0, 0.0, &gid) == BOIL_OK);
		const BoilVec3d g = boil_gravity_sample(world, BoilWorldPos{0, 0, 0, 0.0, 0.0, 0.0});
		CHECK(g.y < -1.0);
		boil_gravity_clear_sources(world);

		// Floor & shapes
		BoilHandle floor_sh{}, box_sh{}, sph_sh{}, floor_b{}, box_b{};
		REQUIRE(boil_shape_create_box(world, BoilVec3f{20.0f, 0.5f, 20.0f}, 0.0f, &floor_sh) == BOIL_OK);
		REQUIRE(boil_shape_create_box(world, BoilVec3f{0.5f, 0.5f, 0.5f}, 0.02f, &box_sh) == BOIL_OK);
		REQUIRE(boil_shape_create_sphere(world, 0.4f, &sph_sh) == BOIL_OK);
		BoilBodyDesc fbd = boil_body_desc_default();
		fbd.shape = floor_sh;
		fbd.motion_type = BOIL_MOTION_STATIC;
		fbd.position = BoilWorldPos{0, 0, 0, 0.0, -0.5, 0.0};
		REQUIRE(boil_body_create(world, &fbd, &floor_b) == BOIL_OK);

		BoilBodyDesc dbd = boil_body_desc_default();
		dbd.shape = box_sh;
		dbd.mass = 10.0f;
		dbd.position = BoilWorldPos{0, 0, 0, 0.0, 3.0, 0.0};
		REQUIRE(boil_body_create(world, &dbd, &box_b) == BOIL_OK);

		// Joint
		BoilJointDesc jd = boil_joint_desc_default();
		jd.kind = static_cast<uint8_t>(boil::JointKind::Fixed);
		jd.body_a = box_b;
		jd.has_world_anchor = true;
		jd.world_anchor = BoilWorldPos{0, 0, 0, 0.0, 3.0, 0.0};
		BoilHandle jh{};
		REQUIRE(boil_joint_create(world, &jd, &jh) == BOIL_OK);
		CHECK(boil_world_joint_count(world) == 1u);
		CHECK_FALSE(boil_joint_is_broken(world, jh));
		REQUIRE(boil_world_step(world, kDt, 1u) == BOIL_OK);
		float lin_imp = 0.0f, ang_imp = 0.0f;
		REQUIRE(boil_joint_get_reaction(world, jh, &lin_imp, &ang_imp) == BOIL_OK);
		CHECK(lin_imp > 0.0f);
		CHECK(boil_joint_destroy(world, jh));
		CHECK(boil_world_joint_count(world) == 0u);

		// Terrain SDF + carve_tunnel + sample_height
		BoilTerrainDesc td{};
		td.origin = BoilWorldPos{0, 0, 0, -16.0, 0.0, -16.0};
		td.width = 33u;
		td.height = 33u;
		td.cell_scale = BoilVec3f{1.0f, 1.0f, 1.0f};
		td.deformable = true;
		td.attach_sdf_layer = true;
		td.sdf_voxel_size = 0.5f;
		BoilHandle th{};
		REQUIRE(boil_terrain_create_ex(world, &td, &th) == BOIL_OK);
		double exc_vol = 0.0;
		REQUIRE(boil_terrain_carve_tunnel(
			world, th, BoilWorldPos{0, 0, 0, -3.0, 4.0, 0.0}, BoilWorldPos{0, 0, 0, 3.0, 4.0, 0.0}, 1.2f, &exc_vol) == BOIL_OK);
		CHECK(exc_vol > 0.0);
		double th_y = -1.0;
		REQUIRE(boil_terrain_sample_height(world, th, BoilWorldPos{0, 0, 0, 0.0, 0.0, 0.0}, &th_y) == BOIL_OK);
		CHECK(th_y == doctest::Approx(0.0).epsilon(1.0e-3));
		CHECK(boil_terrain_revision(world, th) < UINT64_MAX);

		// Atmosphere, wind, aero surface
		BoilAtmosphereDesc ad{};
		ad.sea_level_density = 1.225;
		ad.scale_height = 8500.0;
		ad.vacuum_cutoff_altitude = 120000.0;
		ad.ambient_wind = BoilVec3f{5.0f, 0.0f, 0.0f};
		REQUIRE(boil_atmosphere_set_ex(world, &ad) == BOIL_OK);
		REQUIRE(boil_atmosphere_set_wind(world, BoilVec3f{10.0f, 0.0f, 0.0f}) == BOIL_OK);
		REQUIRE(boil_aero_add_surface(
			world, box_b, BoilVec3f{0.0f, 0.0f, 0.0f}, BoilVec3f{0.0f, 1.0f, 0.0f},
			BoilVec3f{1.0f, 0.0f, 0.0f}, 1.0f, 6.28f, 0.26f, 0.02f, 6.0f) == BOIL_OK);
		BoilAirSample air{};
		REQUIRE(boil_air_sample(world, BoilWorldPos{0, 0, 0, 0.0, 0.0, 0.0}, &air) == BOIL_OK);
		CHECK(air.density == doctest::Approx(1.225).epsilon(0.02));
		CHECK(air.wind_velocity.x == doctest::Approx(10.0).epsilon(0.1));

		// Character
		BoilCharacterDesc cd = boil_character_desc_default();
		cd.position = BoilWorldPos{0, 0, 0, 5.0, 0.96, 0.0};
		BoilHandle ch{};
		REQUIRE(boil_character_create(world, &cd, &ch) == BOIL_OK);
		REQUIRE(boil_character_set_velocity(world, ch, BoilVec3d{1.0, 0.0, 0.0}, true) == BOIL_OK);
		REQUIRE(boil_world_step(world, kDt, 1u) == BOIL_OK);
		REQUIRE(boil_character_jump(world, ch, 4.0) == BOIL_OK);
		BoilCharacterState cst{};
		REQUIRE(boil_character_get_state(world, ch, &cst) == BOIL_OK);
		CHECK(std::isfinite(cst.position.local_y));
		CHECK(boil_character_destroy(world, ch));

		// Vehicle
		BoilHandle chassis{};
		BoilBodyDesc cbd = boil_body_desc_default();
		cbd.shape = box_sh;
		cbd.mass = 800.0f;
		cbd.position = BoilWorldPos{0, 0, 0, -5.0, 1.0, 0.0};
		REQUIRE(boil_body_create(world, &cbd, &chassis) == BOIL_OK);
		BoilWheelDesc wd = boil_wheel_desc_default();
		wd.local_attach = BoilVec3f{0.0f, -0.2f, 0.0f};
		BoilHandle veh{};
		REQUIRE(boil_vehicle_create(world, 0u, chassis, &wd, 1u, 1500.0f, &veh) == BOIL_OK);
		REQUIRE(boil_vehicle_set_input(world, veh, BoilVehicleInput{0.5f, 0.0f, 0.0f, 0.0f}) == BOIL_OK);
		BoilWheelState wst{};
		uint32_t wcnt = 0u;
		REQUIRE(boil_vehicle_get_wheels(world, veh, &wst, 1u, &wcnt) == BOIL_OK);
		CHECK(wcnt == 1u);
		CHECK(boil_vehicle_destroy(world, veh));

		// Ragdoll
		BoilHandle rag{};
		REQUIRE(boil_ragdoll_create_humanoid_16(
			world, BoilWorldPose{BoilWorldPos{0, 0, 0, 10.0, 2.0, 0.0}, BoilQuatd{0.0, 0.0, 0.0, 1.0}},
			0u, UINT64_MAX, false, &rag) == BOIL_OK);
		std::array<BoilHandle, 16> rbones{};
		uint32_t bcnt = 0u;
		REQUIRE(boil_ragdoll_get_bones(world, rag, rbones.data(), 16u, &bcnt) == BOIL_OK);
		CHECK(bcnt == 16u);
		CHECK(boil_ragdoll_destroy(world, rag));

		// Soft body
		BoilHandle sb{};
		REQUIRE(boil_soft_create_cloth(world, BoilWorldPos{0, 0, 0, -10.0, 3.0, 0.0}, 4u, 4u, 0.2f, 1.0f, true, false, &sb) == BOIL_OK);
		REQUIRE(boil_soft_set_floor(world, sb, true, 0.0f) == BOIL_OK);
		REQUIRE(boil_soft_pin_vertex(world, sb, 0u, floor_b, BoilVec3f{-10.0f, 3.5f, 0.0f}, 0.0f) == BOIL_OK);
		REQUIRE(boil_soft_apply_impulse(world, sb, 5u, BoilVec3f{0.0f, 0.0f, 0.2f}) == BOIL_OK);
		std::array<BoilVec3f, 16> sverts{};
		uint32_t scnt = 0u;
		REQUIRE(boil_soft_get_vertices(world, sb, sverts.data(), 16u, &scnt) == BOIL_OK);
		CHECK(scnt == 16u);
		CHECK(boil_soft_destroy(world, sb));

		// Hair
		BoilHandle hr{};
		REQUIRE(boil_hair_create_grid(world, BoilWorldPos{0, 0, 0, -12.0, 2.0, 0.0}, 4u, 4u, 0.1f, 0.01f, &hr) == BOIL_OK);
		REQUIRE(boil_hair_set_head_collider(world, hr, BoilVec3f{0.0f, 0.0f, 0.0f}, 0.1f) == BOIL_OK);
		std::array<BoilVec3f, 16> hverts{};
		uint32_t hcnt = 0u;
		REQUIRE(boil_hair_get_vertices(world, hr, hverts.data(), 16u, &hcnt) == BOIL_OK);
		CHECK(hcnt == 16u);
		CHECK(boil_hair_destroy(world, hr));

		// Overlap sphere query
		std::array<BoilHandle, 8> hits{};
		const uint32_t nh = boil_query_overlap_sphere(world, BoilWorldPos{0, 0, 0, 0.0, 0.0, 0.0}, 0.5, hits.data(), 8u);
		CHECK(nh >= 1u);

		boil_world_destroy(world);
	}

	TEST_CASE("AstraAuditRegressionProofs") {
		// 1. SpacePos INT64_MAX - (-1) overflow-free positive separation (no signed wrap UB).
		{
			const boil::matter::SpacePos p_hi = boil::matter::SpacePos::from_cell_and_local(INT64_MAX, 0, 0, 0.0, 0.0, 0.0);
			const boil::matter::SpacePos p_lo = boil::matter::SpacePos::from_cell_and_local(-1, 0, 0, 0.0, 0.0, 0.0);
			const boil::math::SimdDVec3 diff = p_hi - p_lo;
			CHECK(std::isfinite(diff.x()));
			CHECK(diff.x() > 0.0);
			const boil::math::SimdDVec3 diff_rev = p_lo - p_hi;
			CHECK(std::isfinite(diff_rev.x()));
			CHECK(diff_rev.x() < 0.0);
		}

		// 2. Two perpendicular crossing LinearCast spheres (100 m/s along +X and +Y, r=0.5) collide & deflect.
		{
			auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			auto sph = w->create_sphere_shape(0.5f);
			REQUIRE(sph.ok());
			boil::BodyDesc ba{};
			ba.shape = sph.value();
			ba.mass = 1.0f;
			ba.motion_quality = boil::MotionQuality::LinearCast;
			ba.linear_damping = 0.0f;
			ba.angular_damping = 0.0f;
			ba.position = boil::WorldPos::from_meters(0.0, -2.0, 0.0);
			ba.linear_velocity = boil::Vec3d{0.0, 100.0, 0.0};
			boil::BodyDesc bb = ba;
			bb.position = boil::WorldPos::from_meters(-2.0, 0.0, 0.0);
			bb.linear_velocity = boil::Vec3d{100.0, 0.0, 0.0};
			auto ha = w->create_body(ba);
			auto hb = w->create_body(bb);
			REQUIRE(ha.ok());
			REQUIRE(hb.ok());
			for (int i = 0; i < 3; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			const auto va = w->get_body_linear_velocity(ha.value()).value();
			const auto vb = w->get_body_linear_velocity(hb.value()).value();
			CHECK(va.x > 10.0);
			CHECK(vb.y > 10.0);
			CHECK(va.x == doctest::Approx(vb.y).epsilon(0.1));
			boil::World::destroy(w);
		}

		// 3. LinearCast kinematic at 100 m/s moves exactly 10.0 m in 0.1 s (no double integration).
		{
			auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			auto sph = w->create_sphere_shape(0.5f);
			REQUIRE(sph.ok());
			boil::BodyDesc kd{};
			kd.shape = sph.value();
			kd.motion_type = boil::MotionType::Kinematic;
			kd.motion_quality = boil::MotionQuality::LinearCast;
			kd.position = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
			kd.linear_velocity = boil::Vec3d{100.0, 0.0, 0.0};
			auto kh = w->create_body(kd);
			REQUIRE(kh.ok());
			for (int i = 0; i < 6; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->get_body_pose(kh.value()).value().position.local_x == doctest::Approx(10.0).epsilon(1.0e-3));
			boil::World::destroy(w);
		}

		// 4. Off-center water drag is passive: 1 kg box (0.2, 1, 0.2) at y=0.9, g=0, vx=10 => KE <= 50.01 J.
		{
			auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			boil::WaterDesc wd{};
			wd.origin = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
			wd.dim_x = 16u;
			wd.dim_y = 8u;
			wd.dim_z = 16u;
			wd.cell_size = 1.0f;
			wd.surface_y = 0.0f;
			wd.rest_depth = 8.0f;
			wd.density = 1000.0f;
			wd.enable_3d_gpu = false;
			REQUIRE(w->create_water_volume(wd).ok());

			auto box = w->create_box_shape(boil::Vec3f{0.2f, 1.0f, 0.2f}, 0.0f);
			REQUIRE(box.ok());
			constexpr float kIx = (1.0f / 3.0f) * (1.0f * 1.0f + 0.2f * 0.2f);
			constexpr float kIy = (1.0f / 3.0f) * (0.2f * 0.2f + 0.2f * 0.2f);
			constexpr float kIz = kIx;
			boil::BodyDesc bd{};
			bd.shape = box.value();
			bd.mass = 1.0f;
			bd.inertia_diag = boil::Vec3f{kIx, kIy, kIz};
			bd.linear_damping = 0.0f;
			bd.angular_damping = 0.0f;
			bd.position = boil::WorldPos::from_meters(0.0, 0.9, 0.0);
			bd.linear_velocity = boil::Vec3d{10.0, 0.0, 0.0};
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());
			REQUIRE(w->step(kDt).ok());
			const boil::Vec3d v = w->get_body_linear_velocity(bh.value()).value();
			const boil::Quatd q = w->get_body_pose(bh.value()).value().rotation;
			const boil::Vec3d wl = inv_rotate_vec(q, w->get_body_angular_velocity(bh.value()).value());
			const double ke = 0.5 * (v.x * v.x + v.y * v.y + v.z * v.z) +
			                  0.5 * (kIx * wl.x * wl.x + kIy * wl.y * wl.y + kIz * wl.z * wl.z);
			CHECK(std::isfinite(ke));
			CHECK(ke <= 50.01);
			boil::World::destroy(w);
		}

		// 5. Discrete sphere at 10 m/s hitting equal-mass X-locked (kDofTy|kDofTz) sphere (e=0).
		{
			auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			boil::MaterialDesc md{};
			md.restitution = 0.0f;
			md.friction_static = 0.0f;
			md.friction_kinetic = 0.0f;
			auto mat = w->register_material(md);
			REQUIRE(mat.ok());
			auto sph = w->create_sphere_shape(0.5f);
			REQUIRE(sph.ok());
			boil::BodyDesc hitter{};
			hitter.shape = sph.value();
			hitter.material = mat.value();
			hitter.mass = 1.0f;
			hitter.motion_quality = boil::MotionQuality::Discrete;
			hitter.linear_damping = 0.0f;
			hitter.angular_damping = 0.0f;
			hitter.position = boil::WorldPos::from_meters(-1.05, 0.0, 0.0);
			hitter.linear_velocity = boil::Vec3d{10.0, 0.0, 0.0};
			boil::BodyDesc locked = hitter;
			locked.dof_mask = static_cast<uint8_t>(boil::kDofTy | boil::kDofTz);
			locked.position = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
			locked.linear_velocity = boil::Vec3d::zero();
			auto hh = w->create_body(hitter);
			auto hl = w->create_body(locked);
			REQUIRE(hh.ok());
			REQUIRE(hl.ok());
			for (int i = 0; i < 4; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->get_body_linear_velocity(hl.value()).value().x == doctest::Approx(0.0).epsilon(1.0e-6));
			CHECK(std::abs(w->get_body_linear_velocity(hh.value()).value().x) < 0.2);
			boil::World::destroy(w);
		}

		// 6. Ground-anchored Fixed joint under 10 m/s^2 point-source gravity holds |vy| < 1e-3 after 0.1 s.
		{
			auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			boil::GravitySourceDesc gs{};
			gs.center = boil::WorldPos::from_meters(0.0, -1000.0, 0.0);
			gs.mu_gm = 1.0e7; // g = 10.0 m/s^2 at origin
			gs.surface_radius = 10.0;
			REQUIRE(w->add_gravity_source(gs).ok());
			auto box = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.0f);
			REQUIRE(box.ok());
			boil::BodyDesc bd{};
			bd.shape = box.value();
			bd.mass = 2.0f;
			bd.linear_damping = 0.0f;
			bd.angular_damping = 0.0f;
			bd.position = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());
			boil::JointDesc jd{};
			jd.kind = boil::JointKind::Fixed;
			jd.body_a = bh.value();
			jd.has_world_anchor = true;
			jd.world_anchor = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
			REQUIRE(w->create_joint(jd).ok());
			for (int i = 0; i < 6; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(std::abs(w->get_body_linear_velocity(bh.value()).value().y) < 1.0e-3);
			boil::World::destroy(w);
		}

		// 7. Sleeping sphere wakes & falls when its frame-attached static platform drops 5 m.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			boil::FrameDesc fd{};
			auto fh = w->create_frame(fd);
			REQUIRE(fh.ok());
			auto plat_sh = w->create_box_shape(boil::Vec3f{10.0f, 0.5f, 10.0f}, 0.0f);
			auto sph = w->create_sphere_shape(0.5f);
			REQUIRE(plat_sh.ok());
			REQUIRE(sph.ok());
			boil::BodyDesc pd{};
			pd.shape = plat_sh.value();
			pd.frame = fh.value();
			pd.motion_type = boil::MotionType::Static;
			pd.position = boil::WorldPos::from_meters(0.0, -0.5, 0.0);
			pd.start_active = false;
			REQUIRE(w->create_body(pd).ok());
			boil::BodyDesc sd{};
			sd.shape = sph.value();
			sd.mass = 1.0f;
			sd.position = boil::WorldPos::from_meters(0.0, 0.5, 0.0);
			auto ball = w->create_body(sd);
			REQUIRE(ball.ok());
			wait_until_sleep(*w);
			const double y0 = w->get_body_pose(ball.value()).value().position.local_y;
			REQUIRE(w->set_frame_kinematics(fh.value(), boil::Vec3d{0.0, -50.0, 0.0}, boil::Vec3d::zero(), boil::Vec3d::zero(), boil::Vec3d::zero()).ok());
			for (int i = 0; i < 6; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			REQUIRE(w->set_frame_kinematics(fh.value(), boil::Vec3d::zero(), boil::Vec3d::zero(), boil::Vec3d::zero(), boil::Vec3d::zero()).ok());
			for (int i = 0; i < 20; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->get_body_pose(ball.value()).value().position.local_y < y0 - 0.15);
			boil::World::destroy(w);
		}

		// 8. Zero-compliance cloth pin on kinematic anchor moving 0.1 m ends at ~0.1 m (not 0.2 m).
		{
			auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			auto sph = w->create_sphere_shape(0.1f);
			REQUIRE(sph.ok());
			boil::BodyDesc ad{};
			ad.shape = sph.value();
			ad.motion_type = boil::MotionType::Kinematic;
			ad.position = boil::WorldPos::from_meters(0.0, 5.0, 0.0);
			ad.linear_velocity = boil::Vec3d{6.0, 0.0, 0.0}; // 0.1 m per 1/60 s tick
			auto anchor = w->create_body(ad);
			REQUIRE(anchor.ok());
			auto cloth = w->create_cloth_grid(boil::WorldPos::from_meters(0.0, 5.0, 0.0), 3u, 3u, 0.2f, 1.0f, false, false);
			REQUIRE(cloth.ok());
			REQUIRE(w->pin_soft_body_vertex(cloth.value(), 0u, anchor.value(), boil::Vec3f{0.0f, 0.0f, 0.0f}, 0.0f).ok());
			REQUIRE(w->step(kDt).ok());
			std::vector<boil::Vec3f> verts(9u);
			REQUIRE(w->get_soft_body_vertices(cloth.value(), verts).value() == 9u);
			CHECK(verts[0].x == doctest::Approx(0.1f).epsilon(0.01f));
			boil::World::destroy(w);
		}

		// 9. destroy_shape returns false while referenced by a live body (or wrapper) and true after destroy_body.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			auto sph = w->create_sphere_shape(0.5f);
			REQUIRE(sph.ok());
			boil::BodyDesc bd{};
			bd.shape = sph.value();
			bd.position = boil::WorldPos::from_meters(0.0, 2.0, 0.0);
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());
			CHECK_FALSE(w->destroy_shape(sph.value()));
			REQUIRE(w->destroy_body(bh.value()));
			CHECK(w->destroy_shape(sph.value()));
			CHECK_FALSE(w->destroy_shape(sph.value()));

			auto child = w->create_box_shape(boil::Vec3f{0.25f, 0.25f, 0.25f}, 0.0f);
			REQUIRE(child.ok());
			auto scaled = w->create_scaled_shape(child.value(), boil::Vec3f{2.0f, 2.0f, 2.0f});
			REQUIRE(scaled.ok());
			boil::BodyDesc bd2{};
			bd2.shape = scaled.value();
			bd2.position = boil::WorldPos::from_meters(4.0, 2.0, 0.0);
			auto bh2 = w->create_body(bd2);
			REQUIRE(bh2.ok());
			CHECK_FALSE(w->destroy_shape(child.value()));
			CHECK_FALSE(w->destroy_shape(scaled.value()));
			REQUIRE(w->destroy_body(bh2.value()));
			CHECK(w->destroy_shape(scaled.value()));
			CHECK(w->destroy_shape(child.value()));
			boil::World::destroy(w);
		}
	}

	TEST_CASE("CannonballPyramidZeroStutterAndRagdollSettlingProofs") {
		// 1. Cannonball plowing through 6-row pyramid: zero time-stealing CCD stutter.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			auto plane = w->create_plane_shape(boil::Vec3f{0.0f, 1.0f, 0.0f}, 0.0f);
			auto box = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.02f);
			auto ball_sh = w->create_sphere_shape(0.7f);
			REQUIRE(plane.ok());
			REQUIRE(box.ok());
			REQUIRE(ball_sh.ok());
			boil::BodyDesc pd{};
			pd.shape = plane.value();
			pd.motion_type = boil::MotionType::Static;
			pd.start_active = false;
			REQUIRE(w->create_body(pd).ok());

			std::vector<boil::BodyHandle> boxes;
			std::vector<double> init_x, init_y;
			for (int row = 0; row < 6; ++row) {
				const int count = 6 - row;
				for (int col = 0; col < count; ++col) {
					const double x = (static_cast<double>(col) - static_cast<double>(count - 1) * 0.5) * 1.04;
					const double y = 0.5 + static_cast<double>(row) * 1.01;
					boil::BodyDesc bd{};
					bd.shape = box.value();
					bd.mass = 2.0f;
					bd.linear_damping = 0.04f;
					bd.angular_damping = 0.04f;
					bd.position = boil::WorldPos::from_meters(x, y, 0.0);
					auto bh = w->create_body(bd);
					REQUIRE(bh.ok());
					boxes.push_back(bh.value());
					init_x.push_back(x);
					init_y.push_back(y);
				}
			}
			for (int i = 0; i < 10; ++i) {
				REQUIRE(w->step(kDt, 2u).ok());
			}
			boil::BodyDesc cb{};
			cb.shape = ball_sh.value();
			cb.motion_quality = boil::MotionQuality::LinearCast;
			cb.mass = 45.0f;
			cb.position = boil::WorldPos::from_meters(-10.5, 2.3, 0.0);
			cb.linear_velocity = boil::Vec3d{55.0, 1.2, 0.0};
			auto ch = w->create_body(cb);
			REQUIRE(ch.ok());

			double prev_x = -10.5;
			double min_dx_during_impact = 1.0e9;
			for (int f = 0; f < 30; ++f) {
				REQUIRE(w->step(kDt, 2u).ok());
				const double cx = w->get_body_pose(ch.value()).value().position.local_x;
				const double dx = cx - prev_x;
				// Impact spans roughly x in [-3.5, +4.0]; cannonball must NEVER time-steal freeze (< 0.25 m/frame).
				if (prev_x >= -3.5 && prev_x <= 4.0) {
					min_dx_during_impact = std::min(min_dx_during_impact, dx);
				}
				prev_x = cx;
			}
			double max_disp = 0.0;
			for (std::size_t i = 0u; i < boxes.size(); ++i) {
				const auto p = w->get_body_pose(boxes[i]).value().position;
				const double d = std::hypot(p.local_x - init_x[i], p.local_y - init_y[i]);
				max_disp = std::max(max_disp, d);
			}
			CHECK(min_dx_during_impact > 0.25);
			CHECK(prev_x > 8.0);
			CHECK(max_disp > 8.0);
			boil::World::destroy(w);
		}

		// 2. 16-bone humanoid ragdoll on static staircase settles quietly without stationary jitter or floor clipping.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			auto plane = w->create_plane_shape(boil::Vec3f{0.0f, 1.0f, 0.0f}, 0.0f);
			REQUIRE(plane.ok());
			boil::BodyDesc pd{};
			pd.shape = plane.value();
			pd.motion_type = boil::MotionType::Static;
			pd.start_active = false;
			REQUIRE(w->create_body(pd).ok());

			for (int st = 0; st < 6; ++st) {
				const double step_h = static_cast<double>(6 - st) * 0.55;
				const double sx = -6.0 + static_cast<double>(st) * 1.6;
				auto step_sh = w->create_box_shape(boil::Vec3f{0.85f, static_cast<float>(step_h * 0.5), 2.8f}, 0.02f);
				REQUIRE(step_sh.ok());
				boil::BodyDesc sd{};
				sd.shape = step_sh.value();
				sd.motion_type = boil::MotionType::Static;
				sd.position = boil::WorldPos::from_meters(sx, step_h * 0.5, 0.0);
				sd.start_active = false;
				REQUIRE(w->create_body(sd).ok());
			}

			boil::RagdollDesc rd{};
			rd.root_pose = boil::WorldPose{boil::WorldPos::from_meters(-5.2, 5.2, 0.0), boil::Quatd::identity()};
			auto rh = w->create_ragdoll_humanoid_16(rd);
			REQUIRE(rh.ok());
			std::array<boil::BodyHandle, 16> bones{};
			REQUIRE(w->get_ragdoll_bones(rh.value(), bones).value() == 16u);
			for (boil::BodyHandle bh : bones) {
				REQUIRE(w->set_body_velocity(bh, boil::Vec3d{2.5, 0.0, 0.0}, boil::Vec3d{0.0, 0.0, -1.0}).ok());
			}

			for (int f = 0; f < 360; ++f) {
				REQUIRE(w->step(kDt, 2u).ok());
			}
			double max_speed = 0.0;
			double max_omega = 0.0;
			double min_y = 1.0e9;
			for (boil::BodyHandle bh : bones) {
				const auto p = w->get_body_pose(bh).value().position;
				const auto v = w->get_body_linear_velocity(bh).value();
				const auto o = w->get_body_angular_velocity(bh).value();
				min_y = std::min(min_y, p.local_y);
				max_speed = std::max(max_speed, std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z));
				max_omega = std::max(max_omega, std::sqrt(o.x * o.x + o.y * o.y + o.z * o.z));
			}
			CHECK(min_y >= 0.0);
			CHECK(max_speed < 0.20);
			CHECK(max_omega < 0.50);
			CHECK(w->active_body_count() == 0u);
			boil::World::destroy(w);
		}

		// 3. Character on a steep 65 deg ramp slides down under gravity (never glues floating mid-ramp) and cannot climb back up.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();
			auto plane = w->create_plane_shape(boil::Vec3f{0.0f, 1.0f, 0.0f}, 0.0f);
			auto ramp_sh = w->create_box_shape(boil::Vec3f{2.6f, 0.2f, 1.4f}, 0.02f);
			REQUIRE(plane.ok());
			REQUIRE(ramp_sh.ok());
			boil::BodyDesc pd{};
			pd.shape = plane.value();
			pd.motion_type = boil::MotionType::Static;
			pd.start_active = false;
			REQUIRE(w->create_body(pd).ok());
			boil::BodyDesc rd{};
			rd.shape = ramp_sh.value();
			rd.motion_type = boil::MotionType::Static;
			rd.position = boil::WorldPos::from_meters(2.2, 1.9, 0.0);
			rd.rotation = boil::Quatd{0.0, 0.0, std::sin(0.567232), std::cos(0.567232)}; // +65 deg around Z
			rd.start_active = false;
			REQUIRE(w->create_body(rd).ok());

			boil::CharacterDesc cd{};
			cd.position = boil::WorldPos::from_meters(1.4, 3.2, 0.0);
			cd.apply_gravity = true;
			cd.max_slope_rad = 0.8726646f;
			auto ch = w->create_character(cd);
			REQUIRE(ch.ok());
			bool saw_steep = false;
			for (int i = 0; i < 90; ++i) {
				REQUIRE(w->set_character_horizontal_velocity(ch.value(), boil::Vec3d{3.2, 0.0, 0.0}).ok());
				REQUIRE(w->step(kDt).ok());
				const auto st = w->get_character_state(ch.value()).value();
				if (st.ground_state == boil::CharacterGroundState::OnSteepGround) saw_steep = true;
			}
			const auto final_st = w->get_character_state(ch.value()).value();
			CHECK(saw_steep);
			// Must slide all the way down to the floor (y ~ 0.95) and remain blocked from climbing past the ramp base.
			CHECK(final_st.position.local_y < 1.25);
			CHECK(final_st.position.local_x < 1.8);
			boil::World::destroy(w);
		}
	}

} // TEST_SUITE("FirstPrinciplesE2E")

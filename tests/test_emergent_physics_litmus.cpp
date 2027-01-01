// Boil Physics Engine — Emergent Physics Litmus Test Suite (Terra 1-5)
// SPDX-License-Identifier: MIT

#if !defined(__cpp_exceptions) && !defined(__EXCEPTIONS)
#define DOCTEST_CONFIG_NO_EXCEPTIONS_BUT_WITH_ALL_ASSERTS
#endif
#include "doctest.h"

#include <boil/boil.hpp>
#include "L5_domains/fluid/thermal_heating.hpp"
#include "L5_domains/soft/soft_body.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr double kPi = boil::units::kPi;
constexpr double kTwoPi = boil::units::kTwoPi;
constexpr double kC = boil::units::kSpeedOfLight;
constexpr double kG = boil::units::kGravityEarth;
constexpr double kCell = 4096.0;
constexpr double kHalfCell = 2048.0;

struct ScopedWorld {
	boil::World *w = nullptr;
	explicit ScopedWorld(boil::Vec3d g = {0.0, -kG, 0.0}, bool rel = false, double c = kC) noexcept {
		boil::WorldDesc d{};
		d.enable_metal_gpu = false; d.power_profile = boil::PowerProfile::CpuOnly;
		d.worker_threads = 2u; d.uniform_gravity = g;
		d.enable_relativity = rel; d.speed_of_light = c;
		auto r = boil::World::create(d); REQUIRE(r.ok()); w = r.value();
	}
	~ScopedWorld() noexcept { boil::World::destroy(w); }
	ScopedWorld(const ScopedWorld &) = delete;
	ScopedWorld &operator=(const ScopedWorld &) = delete;
	boil::World *operator->() const noexcept { return w; }
	boil::World &operator*() const noexcept { return *w; }
};

[[nodiscard]] double dot_d(boil::Vec3d a, boil::Vec3d b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] boil::Vec3d cross_d(boil::Vec3d a, boil::Vec3d b) noexcept {
	return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] double len_d(boil::Vec3d v) noexcept { return std::sqrt(dot_d(v, v)); }
[[nodiscard]] boil::Vec3d vadd(boil::Vec3d a, boil::Vec3d b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
[[nodiscard]] boil::Vec3d vsub(boil::Vec3d a, boil::Vec3d b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
[[nodiscard]] boil::Vec3d vscale(boil::Vec3d v, double s) noexcept { return {v.x * s, v.y * s, v.z * s}; }
[[nodiscard]] boil::Vec3d vnorm(boil::Vec3d v) noexcept { return vscale(v, 1.0 / len_d(v)); }
[[nodiscard]] bool finite_v(boil::Vec3d v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
[[nodiscard]] boil::Vec3d rot_v(boil::Quatd q, boil::Vec3d v) noexcept {
	const boil::Vec3d u{q.x, q.y, q.z}, cx = cross_d(u, v);
	const double uv = dot_d(u, v), s = 2.0 * q.w, w2uu = q.w * q.w - dot_d(u, u);
	return {v.x * w2uu + u.x * (2.0 * uv) + cx.x * s,
		v.y * w2uu + u.y * (2.0 * uv) + cx.y * s,
		v.z * w2uu + u.z * (2.0 * uv) + cx.z * s};
}
[[nodiscard]] boil::Vec3d rot_inv(boil::Quatd q, boil::Vec3d v) noexcept { return rot_v({-q.x, -q.y, -q.z, q.w}, v); }
[[nodiscard]] boil::Quatd q_axis(boil::Vec3d a, double rad) noexcept {
	const double s = std::sin(0.5 * rad) / len_d(a);
	return {a.x * s, a.y * s, a.z * s, std::cos(0.5 * rad)};
}
[[nodiscard]] boil::Vec3d wdiff(const boil::WorldPos &a, const boil::WorldPos &b) noexcept {
	return {static_cast<double>(a.cell_x - b.cell_x) * kCell + (a.local_x - b.local_x),
		static_cast<double>(a.cell_y - b.cell_y) * kCell + (a.local_y - b.local_y),
		static_cast<double>(a.cell_z - b.cell_z) * kCell + (a.local_z - b.local_z)};
}
[[nodiscard]] boil::WorldPos woffset(const boil::WorldPos &base, boil::Vec3d d) noexcept {
	boil::WorldPos p = base;
	auto norm = [](int64_t &c, double &l, double delta) noexcept {
		l += delta;
		if (l >= kHalfCell || l < -kHalfCell) {
			const auto dc = static_cast<int64_t>(std::floor((l + kHalfCell) / kCell));
			c += dc; l -= static_cast<double>(dc) * kCell;
		}
	};
	norm(p.cell_x, p.local_x, d.x); norm(p.cell_y, p.local_y, d.y); norm(p.cell_z, p.local_z, d.z);
	return p;
}
void step_n(boil::World &w, int n, double dt, uint32_t sub = 1u) noexcept {
	for (int i = 0; i < n; ++i) REQUIRE(w.step(dt, sub).ok());
}
[[nodiscard]] boil::MaterialId make_mat(boil::World &w, float mu, float e) noexcept {
	boil::MaterialDesc md{}; md.friction_static = mu; md.friction_kinetic = mu; md.restitution = e;
	auto r = w.register_material(md); REQUIRE(r.ok()); return r.value();
}
[[nodiscard]] boil::BodyHandle add_body(
	boil::World &w, boil::ShapeHandle sh, const boil::WorldPos &pos,
	boil::MotionType mt = boil::MotionType::Dynamic, float mass = 1.0f,
	boil::Vec3f inertia = boil::Vec3f::zero(), boil::Quatd rot = boil::Quatd::identity(),
	boil::MaterialId mat = boil::kDefaultMaterialId, float damp = 0.0f,
	boil::CollisionMask mask = boil::kAllLayersMask) noexcept {
	boil::BodyDesc bd{}; bd.shape = sh; bd.position = pos; bd.rotation = rot;
	bd.motion_type = mt; bd.mass = mass; bd.inertia_diag = inertia; bd.material = mat;
	bd.linear_damping = damp; bd.angular_damping = damp; bd.collision_mask = mask;
	bd.start_active = (mt != boil::MotionType::Static);
	auto r = w.create_body(bd); REQUIRE(r.ok()); return r.value();
}
[[nodiscard]] boil::Vec3d body_pos_d(boil::World &w, boil::BodyHandle h, const boil::WorldPos &ref = {}) noexcept {
	return wdiff(w.get_body_pose(h).value().position, ref);
}
[[nodiscard]] boil::Vec3d body_ang_mom(boil::World &w, boil::BodyHandle h, boil::Vec3d diag_i) noexcept {
	const auto q = w.get_body_pose(h).value().rotation;
	const auto wl = rot_inv(q, w.get_body_angular_velocity(h).value());
	return rot_v(q, {diag_i.x * wl.x, diag_i.y * wl.y, diag_i.z * wl.z});
}
[[nodiscard]] double body_rot_ke(boil::World &w, boil::BodyHandle h, boil::Vec3d diag_i) noexcept {
	const auto q = w.get_body_pose(h).value().rotation;
	const auto wl = rot_inv(q, w.get_body_angular_velocity(h).value());
	return 0.5 * (diag_i.x * wl.x * wl.x + diag_i.y * wl.y * wl.y + diag_i.z * wl.z * wl.z);
}
[[nodiscard]] boil::ShapeHandle make_lander_compound(boil::World &w) noexcept {
	const auto core = w.create_box_shape({1.6f, 0.9f, 1.6f}, 0.02f).value();
	const auto dome = w.create_sphere_shape(0.8f).value();
	const auto bell = w.create_cylinder_shape(0.55f, 0.65f, 0.02f).value();
	const auto pod = w.create_box_shape({0.55f, 0.45f, 0.55f}, 0.02f).value();
	const auto foot = w.create_box_shape({0.45f, 0.15f, 0.45f}, 0.01f).value();
	std::vector<boil::CompoundChildDesc> ch; ch.reserve(11u);
	ch.push_back({core, {0.0f, 0.0f, 0.0f}, boil::Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({dome, {0.0f, 1.15f, 0.0f}, boil::Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	ch.push_back({bell, {0.0f, -1.15f, 0.0f}, boil::Quatf::identity(), {1.0f, 1.0f, 1.0f}});
	for (float sx : {-1.0f, 1.0f}) {
		for (float sz : {-1.0f, 1.0f}) {
			ch.push_back({pod, {sx * 1.9f, -0.25f, sz * 1.9f}, boil::Quatf::identity(), {1.0f, 1.0f, 1.0f}});
			ch.push_back({foot, {sx * 2.2f, -1.35f, sz * 2.2f}, boil::Quatf::identity(), {1.0f, 1.0f, 1.0f}});
		}
	}
	auto r = w.create_compound_shape(ch); REQUIRE(r.ok()); return r.value();
}

} // namespace

TEST_SUITE("EmergentPhysicsLitmus") {

TEST_CASE("Terra1_FeynmanWobblingDisc2To1Ratio") {
	ScopedWorld w(boil::Vec3d::zero());
	const boil::Vec3d diag_i{0.25, 0.25, 0.5};
	const auto h = add_body(*w, w->create_cylinder_shape(0.05f, 1.0f, 0.01f).value(),
		boil::WorldPos::from_meters(0.0, 0.0, 0.0), boil::MotionType::Dynamic, 1.0f, {0.25f, 0.25f, 0.5f});
	REQUIRE(w->set_body_velocity(h, boil::Vec3d::zero(), {0.1, 0.0, 10.0}).ok());

	const boil::Vec3d l0 = body_ang_mom(*w, h, diag_i);
	const double l0_mag = len_d(l0), ke0 = body_rot_ke(*w, h, diag_i);
	const double omega_prec_exact = l0_mag / diag_i.x; // ~20.00025 rad/s (2:1 wobble-to-spin)
	const double t_period = kTwoPi / omega_prec_exact;
	constexpr int kSteps = 60;
	const double dt = t_period / static_cast<double>(kSteps);

	const boil::Vec3d l_hat = vnorm(l0);
	const boil::Vec3d ref_u = vnorm(cross_d(l_hat, {1.0, 0.0, 0.0})), ref_v = cross_d(l_hat, ref_u);
	auto az_of = [&](boil::Vec3d e3) noexcept { return std::atan2(dot_d(e3, ref_v), dot_d(e3, ref_u)); };

	double prev_az = az_of(rot_v(w->get_body_pose(h).value().rotation, {0.0, 0.0, 1.0})), total_az = 0.0;
	for (int i = 0; i < kSteps; ++i) {
		REQUIRE(w->step(dt, 1u).ok());
		const auto q = w->get_body_pose(h).value().rotation;
		const double cur_az = az_of(rot_v(q, {0.0, 0.0, 1.0}));
		total_az += std::remainder(cur_az - prev_az, kTwoPi); prev_az = cur_az;
		CHECK(len_d(vsub(body_ang_mom(*w, h, diag_i), l0)) / l0_mag < 1.0e-5);
		CHECK(std::abs(body_rot_ke(*w, h, diag_i) - ke0) / ke0 < 1.0e-5);
		CHECK(rot_inv(q, w->get_body_angular_velocity(h).value()).z == doctest::Approx(10.0).epsilon(1.0e-4));
	}
	const double measured_omega_prec = std::abs(total_az) / t_period;
	CHECK(measured_omega_prec == doctest::Approx(omega_prec_exact).epsilon(0.01));
	CHECK((measured_omega_prec / 10.0) == doctest::Approx(2.0).epsilon(0.01));
}

TEST_CASE("Terra1_ExactSlowBranchGravitationalGyroscope") {
	ScopedWorld w({0.0, -1.0, 0.0});
	constexpr double kLen = 1.0, kTheta0 = kPi / 3.0, kOmega3 = 10.0;
	const double omega_prec = 0.5 * (kOmega3 - std::sqrt(96.0)); // ~0.101020514 rad/s
	const double omega_spin = kOmega3 - omega_prec * std::cos(kTheta0);

	// Local +Y is the symmetry axis from pivot (0, -l, 0) to COM.
	const boil::Quatd q0 = q_axis({0.0, 0.0, 1.0}, -kTheta0);
	const boil::Vec3d e3 = rot_v(q0, {0.0, 1.0, 0.0}), r0 = vscale(e3, kLen);
	const boil::Vec3d w0 = vadd({0.0, omega_prec, 0.0}, vscale(e3, omega_spin));
	const auto h = add_body(*w, w->create_sphere_shape(0.2f).value(),
		boil::WorldPos::from_vec3d(r0), boil::MotionType::Dynamic, 1.0f, {1.0f, 1.0f, 1.0f}, q0);
	REQUIRE(w->set_body_velocity(h, cross_d(w0, r0), w0).ok());

	boil::JointDesc jd{}; jd.kind = boil::JointKind::Point; jd.body_a = h;
	jd.local_pos_a = {0.0f, -1.0f, 0.0f}; jd.has_world_anchor = true;
	jd.world_anchor = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
	REQUIRE(w->create_joint(jd).ok());

	constexpr double kDt = 1.0 / 120.0;
	constexpr int kSteps = 1200; // 10 s
	auto az_of = [](boil::Vec3d axis) noexcept { return std::atan2(-axis.z, axis.x); };
	double prev_az = az_of(e3), total_az = 0.0;
	for (int i = 0; i < kSteps; ++i) {
		REQUIRE(w->step(kDt, 1u).ok());
		const boil::Vec3d axis = rot_v(w->get_body_pose(h).value().rotation, {0.0, 1.0, 0.0});
		const double tilt_deg = boil::units::rad_to_deg(std::acos(std::clamp(axis.y, -1.0, 1.0)));
		CHECK(std::abs(tilt_deg - 60.0) <= 1.5);
		const double cur_az = az_of(axis);
		total_az += std::remainder(cur_az - prev_az, kTwoPi); prev_az = cur_az;
	}
	CHECK((std::abs(total_az) / (static_cast<double>(kSteps) * kDt)) == doctest::Approx(omega_prec).epsilon(0.03));
}

TEST_CASE("Terra1_RollingInclineRaceAndBilliardTransition") {
	{ // Subtest A: 30 deg incline race (sphere > solid cylinder > hollow cylinder)
		ScopedWorld w({0.0, -9.8, 0.0});
		const auto mat = make_mat(*w, 1.0f, 0.0f);
		constexpr double kAngle = kPi / 6.0, kR = 0.5;
		const boil::Vec3d n_inc{std::sin(kAngle), std::cos(kAngle), 0.0};
		const boil::Vec3d d_inc{std::cos(kAngle), -std::sin(kAngle), 0.0};
		(void)add_body(*w, w->create_box_shape({30.0f, 0.5f, 15.0f}, 0.0f).value(),
			boil::WorldPos::from_vec3d(vscale(n_inc, -0.5)), boil::MotionType::Static, 0.0f, {},
			q_axis({0.0, 0.0, 1.0}, -kAngle), mat);

		const boil::Quatd cyl_q = q_axis({1.0, 0.0, 0.0}, 0.5 * kPi);
		const auto cyl_sh = w->create_cylinder_shape(0.5f, static_cast<float>(kR), 0.0f).value();
		const auto sph = add_body(*w, w->create_sphere_shape(static_cast<float>(kR)).value(),
			boil::WorldPos::from_vec3d(vadd(vscale(n_inc, kR), {0.0, 0.0, -4.0})),
			boil::MotionType::Dynamic, 1.0f, {0.1f, 0.1f, 0.1f}, boil::Quatd::identity(), mat);
		const auto solid_c = add_body(*w, cyl_sh,
			boil::WorldPos::from_vec3d(vscale(n_inc, kR)),
			boil::MotionType::Dynamic, 1.0f, {0.145833f, 0.125f, 0.145833f}, cyl_q, mat);
		const auto hollow_c = add_body(*w, cyl_sh,
			boil::WorldPos::from_vec3d(vadd(vscale(n_inc, kR), {0.0, 0.0, 4.0})),
			boil::MotionType::Dynamic, 1.0f, {0.25f, 0.25f, 0.25f}, cyl_q, mat);

		step_n(*w, 120, 1.0 / 120.0); // 1.0 s
		const double a_sph = dot_d(w->get_body_linear_velocity(sph).value(), d_inc);
		const double a_sol = dot_d(w->get_body_linear_velocity(solid_c).value(), d_inc);
		const double a_hol = dot_d(w->get_body_linear_velocity(hollow_c).value(), d_inc);
		CHECK(a_sph > a_sol); CHECK(a_sol > a_hol);
		CHECK(a_sph == doctest::Approx(3.5).epsilon(0.03));
		CHECK(a_sol == doctest::Approx(9.8 * 0.5 / 1.5).epsilon(0.03));
		CHECK(a_hol == doctest::Approx(2.45).epsilon(0.03));
	}
	{ // Subtest B: Sliding-to-rolling billiard ball transition (+Y up: slip = vx + R * wz)
		ScopedWorld w({0.0, -10.0, 0.0});
		const auto mat = make_mat(*w, 0.2f, 0.0f);
		(void)add_body(*w, w->create_box_shape({40.0f, 0.5f, 10.0f}, 0.0f).value(),
			boil::WorldPos::from_meters(0.0, -0.5, 0.0), boil::MotionType::Static, 0.0f, {},
			boil::Quatd::identity(), mat);
		const auto ball = add_body(*w, w->create_sphere_shape(1.0f).value(),
			boil::WorldPos::from_meters(0.0, 1.0, 0.0), boil::MotionType::Dynamic, 1.0f, {0.4f, 0.4f, 0.4f},
			boil::Quatd::identity(), mat);
		REQUIRE(w->set_body_velocity(ball, {7.0, 0.0, 0.0}, boil::Vec3d::zero()).ok());

		constexpr double kDt = 1.0 / 200.0;
		step_n(*w, 100, kDt); // t = 0.5 s
		CHECK(w->get_body_linear_velocity(ball).value().x == doctest::Approx(6.0).epsilon(0.03));
		CHECK(w->get_body_angular_velocity(ball).value().z == doctest::Approx(-2.5).epsilon(0.04));
		step_n(*w, 100, kDt); // t = 1.0 s
		const double vx1 = w->get_body_linear_velocity(ball).value().x;
		const double wz1 = w->get_body_angular_velocity(ball).value().z;
		CHECK(vx1 == doctest::Approx(5.0).epsilon(0.03));
		CHECK(wz1 == doctest::Approx(-5.0).epsilon(0.03));
		CHECK(std::abs(vx1 + 1.0 * wz1) < 0.1);
	}
}

TEST_CASE("Terra1_Glancing90DegElasticScatteringAndPhysicalPendulum") {
	{ // Subtest A: Equal-mass glancing elastic scattering with exact 90 deg separation
		ScopedWorld w(boil::Vec3d::zero());
		const auto mat = make_mat(*w, 0.0f, 1.0f);
		const double s3h = 0.5 * std::sqrt(3.0);
		const boil::Vec3d n{s3h, 0.5, 0.0};
		const auto sph = w->create_sphere_shape(0.5f).value();
		const auto a = add_body(*w, sph, boil::WorldPos::from_meters(-0.008, 0.0, 0.0),
			boil::MotionType::Dynamic, 1.0f, {0.1f, 0.1f, 0.1f}, boil::Quatd::identity(), mat);
		const auto b = add_body(*w, sph, boil::WorldPos::from_vec3d(n),
			boil::MotionType::Dynamic, 1.0f, {0.1f, 0.1f, 0.1f}, boil::Quatd::identity(), mat);
		REQUIRE(w->set_body_velocity(a, {2.0, 0.0, 0.0}, boil::Vec3d::zero()).ok());
		step_n(*w, 6, 1.0 / 240.0);

		const boil::Vec3d va = w->get_body_linear_velocity(a).value();
		const boil::Vec3d vb = w->get_body_linear_velocity(b).value();
		CHECK(va.x == doctest::Approx(0.5).epsilon(0.02));
		CHECK(va.y == doctest::Approx(-s3h).epsilon(0.02));
		CHECK(vb.x == doctest::Approx(1.5).epsilon(0.02));
		CHECK(vb.y == doctest::Approx(s3h).epsilon(0.02));
		CHECK(std::abs(dot_d(va, vb)) < 0.05);
	}
	{ // Subtest B: Pinned physical pendulum period via parallel-axis theorem
		ScopedWorld w({0.0, -10.0, 0.0});
		constexpr double kTheta0 = 0.05, kExpectedT = kTwoPi * 0.4472135954999579; // 2*pi*sqrt(0.2)
		const auto h = add_body(*w, w->create_sphere_shape(0.2f).value(),
			boil::WorldPos::from_meters(std::sin(kTheta0), -std::cos(kTheta0), 0.0),
			boil::MotionType::Dynamic, 1.0f, {1.0f, 1.0f, 1.0f}, q_axis({0.0, 0.0, 1.0}, kTheta0));
		boil::JointDesc jd{}; jd.kind = boil::JointKind::Hinge; jd.body_a = h;
		jd.local_pos_a = {0.0f, 1.0f, 0.0f}; jd.local_axis_a = {0.0f, 0.0f, 1.0f};
		jd.local_axis_b = {0.0f, 0.0f, 1.0f}; jd.has_world_anchor = true;
		jd.world_anchor = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
		REQUIRE(w->create_joint(jd).ok());

		constexpr double kDt = 1.0 / 120.0;
		double prev_th = kTheta0;
		std::vector<double> crossings;
		for (int i = 1; i <= 780; ++i) { // 6.5 s (~2.3 periods)
			REQUIRE(w->step(kDt, 1u).ok());
			const boil::Vec3d p = body_pos_d(*w, h);
			const double th = std::atan2(p.x, -p.y);
			if (prev_th < 0.0 && th >= 0.0) {
				crossings.push_back((static_cast<double>(i - 1) - prev_th / (th - prev_th)) * kDt);
			}
			prev_th = th;
		}
		REQUIRE(crossings.size() >= 2u);
		CHECK(((crossings.back() - crossings.front()) / static_cast<double>(crossings.size() - 1u))
			== doctest::Approx(kExpectedT).epsilon(0.015));
	}
}

TEST_CASE("Terra2_ClohessyWiltshirePhasingParadox") {
	ScopedWorld w(boil::Vec3d::zero());
	boil::GravitySourceDesc gs{}; gs.mu_gm = 1.0; REQUIRE(w->add_gravity_source(gs).ok());
	const auto sph = w->create_sphere_shape(0.05f).value();
	const auto chief = add_body(*w, sph, boil::WorldPos::from_meters(1.0, 0.0, 0.0),
		boil::MotionType::Dynamic, 1.0f, {0.1f, 0.1f, 0.1f}, boil::Quatd::identity(),
		boil::kDefaultMaterialId, 0.0f, 0u);
	const auto chaser = add_body(*w, sph, boil::WorldPos::from_meters(1.0, 0.0, 0.0),
		boil::MotionType::Dynamic, 1.0f, {0.1f, 0.1f, 0.1f}, boil::Quatd::identity(),
		boil::kDefaultMaterialId, 0.0f, 0u);
	constexpr double kDelta = 1.0e-4;
	REQUIRE(w->set_body_velocity(chief, {0.0, 1.0, 0.0}, boil::Vec3d::zero()).ok());
	REQUIRE(w->set_body_velocity(chaser, {0.0, 1.0 + kDelta, 0.0}, boil::Vec3d::zero()).ok());

	step_n(*w, 2000, kTwoPi / 2000.0);
	const boil::Vec3d rc = body_pos_d(*w, chief), rs = body_pos_d(*w, chaser);
	const boil::Vec3d t_hat = vnorm(w->get_body_linear_velocity(chief).value());
	const double along_track = dot_d(vsub(rs, rc), t_hat);
	CHECK(std::abs(len_d(rs) - len_d(rc)) < 5.0e-5);
	CHECK(along_track < 0.0); // prograde burn causes chaser to fall BEHIND chief
	CHECK(along_track == doctest::Approx(-6.0 * kPi * kDelta).epsilon(0.02));
}

TEST_CASE("Terra2_OberthEffectAndReactionWheelSlew") {
	{ // Subtest A: Oberth effect at periapsis vs apoapsis of e = 0.5, a = 1 ellipse
		auto run_burn = [](double r0, double v0) {
			ScopedWorld w(boil::Vec3d::zero());
			boil::GravitySourceDesc gs{}; gs.mu_gm = 1.0; REQUIRE(w->add_gravity_source(gs).ok());
			const auto h = add_body(*w, w->create_sphere_shape(0.05f).value(),
				boil::WorldPos::from_meters(r0, 0.0, 0.0), boil::MotionType::Dynamic, 1.0f);
			REQUIRE(w->set_body_velocity(h, {0.0, v0, 0.0}, boil::Vec3d::zero()).ok());
			REQUIRE(w->apply_impulse(h, {0.0, 0.1, 0.0}).ok());
			auto energy = [&]() noexcept {
				const double r = len_d(body_pos_d(*w, h)), v = len_d(w->get_body_linear_velocity(h).value());
				return 0.5 * v * v - 1.0 / r;
			};
			const double eps_post = energy();
			step_n(*w, 400, 0.005);
			CHECK(energy() == doctest::Approx(eps_post).epsilon(1.0e-3));
			return eps_post + 0.5;
		};
		const double de_peri = run_burn(0.5, std::sqrt(3.0)), de_apo = run_burn(1.5, 1.0 / std::sqrt(3.0));
		CHECK(de_peri == doctest::Approx(0.178205).epsilon(1.0e-4));
		CHECK(de_apo == doctest::Approx(0.062735).epsilon(1.0e-4));
		CHECK(de_peri > 2.5 * de_apo);
	}
	{ // Subtest B: Internal reaction-wheel slew conserves L_total == 0
		ScopedWorld w(boil::Vec3d::zero());
		const auto bus = add_body(*w, w->create_box_shape({1.0f, 1.0f, 1.0f}, 0.01f).value(),
			boil::WorldPos::from_meters(0.0, 0.0, 0.0), boil::MotionType::Dynamic, 2.0f, {2.0f, 2.0f, 2.0f},
			boil::Quatd::identity(), boil::kDefaultMaterialId, 0.0f, 0u);
		const auto wheel = add_body(*w, w->create_cylinder_shape(0.2f, 0.6f, 0.01f).value(),
			boil::WorldPos::from_meters(0.0, 0.0, 0.0), boil::MotionType::Dynamic, 1.0f, {1.0f, 1.0f, 1.0f},
			boil::Quatd::identity(), boil::kDefaultMaterialId, 0.0f, 0u);
		boil::JointDesc jd{}; jd.kind = boil::JointKind::Hinge; jd.body_a = bus; jd.body_b = wheel;
		jd.local_axis_a = {0.0f, 1.0f, 0.0f}; jd.local_axis_b = {0.0f, 1.0f, 0.0f};
		jd.motor_mode = boil::JointMotorMode::Velocity; jd.motor_target = 3.0f;
		jd.motor_kp = 50.0f; jd.motor_max_effort = 100.0f;
		REQUIRE(w->create_joint(jd).ok());

		step_n(*w, 60, 1.0 / 60.0);
		const double wb = w->get_body_angular_velocity(bus).value().y;
		const double ww = w->get_body_angular_velocity(wheel).value().y;
		CHECK(std::abs(2.0 * wb + 1.0 * ww) < 1.0e-3);
		CHECK(wb == doctest::Approx(-1.0).epsilon(0.02));
		CHECK(ww == doctest::Approx(2.0).epsilon(0.02));
	}
}

TEST_CASE("Terra2_RotatingHabitatCoriolisInvoluteAndTsiolkovsky") {
	{ // Subtest A: Rotating habitat release produces exact Coriolis involute in frame coordinates
		ScopedWorld w(boil::Vec3d::zero());
		boil::FrameDesc fd{}; fd.local_angular_velocity = {0.0, 0.0, 1.0};
		const auto frame = w->create_frame(fd).value();
		constexpr double kR = 10.0, kDt = 1.0 / 120.0;
		const auto h = add_body(*w, w->create_sphere_shape(0.25f).value(),
			boil::WorldPos::from_meters(kR, 0.0, 0.0), boil::MotionType::Dynamic, 1.0f);
		REQUIRE(w->set_body_velocity(h, {0.0, kR, 0.0}, boil::Vec3d::zero()).ok()); // frame-local v = 0

		for (int i = 1; i <= 240; ++i) {
			REQUIRE(w->step(kDt, 1u).ok());
			if (i == 120 || i == 240) {
				const double t = static_cast<double>(i) * kDt;
				const auto fs = w->get_frame_world_state(frame).value();
				const boil::Vec3d rf = rot_inv(fs.orientation, wdiff(w->get_body_pose(h).value().position, fs.origin));
				CHECK(rf.x == doctest::Approx(kR * (std::cos(t) + t * std::sin(t))).epsilon(1.0e-4));
				CHECK(rf.y == doctest::Approx(kR * (t * std::cos(t) - std::sin(t))).epsilon(1.0e-4));
				CHECK(std::abs(rf.z) < 1.0e-6);
			}
		}
	}
	{ // Subtest B: Tsiolkovsky continuous rocket equation (m0 = 2 -> m1 = 1, F = 1, v_e = 1)
		ScopedWorld w(boil::Vec3d::zero());
		constexpr int kSteps = 200;
		constexpr double kDt = 1.0 / static_cast<double>(kSteps), kDm = kDt;
		double m = 2.0, p_exhaust = 0.0;
		const auto rocket = add_body(*w, w->create_cylinder_shape(0.5f, 0.25f, 0.01f).value(),
			boil::WorldPos::from_meters(0.0, 0.0, 0.0), boil::MotionType::Dynamic, static_cast<float>(m), {1.0f, 1.0f, 1.0f});
		for (int i = 0; i < kSteps; ++i) {
			const double v_cur = w->get_body_linear_velocity(rocket).value().x, m_next = m - kDm;
			const float s = static_cast<float>(m_next / m);
			REQUIRE(w->set_body_mass_properties_conserving_momentum(rocket, static_cast<float>(m_next), {s, s, s}).ok());
			// Exhaust carries inertial momentum dm * (v_cur - v_e) with v_e = 1.0, F = v_e * dm/dt = 1.0.
			REQUIRE(w->apply_impulse(rocket, {(1.0 - v_cur) * kDm, 0.0, 0.0}).ok());
			p_exhaust += kDm * (v_cur - 1.0);
			REQUIRE(w->step(kDt, 1u).ok());
			m = m_next;
		}
		const double v_final = w->get_body_linear_velocity(rocket).value().x;
		CHECK(v_final == doctest::Approx(std::log(2.0)).epsilon(0.01));
		CHECK(std::abs(m * v_final + p_exhaust) < 1.0e-4);
	}
}

TEST_CASE("Terra3_KeplerLRLAnd1e20TranslationInvariance") {
	{ // Subtest A: e = 0.90 Kepler orbit keeps h and Laplace-Runge-Lenz vector constant over 5 orbits
		ScopedWorld w(boil::Vec3d::zero());
		boil::GravitySourceDesc gs{}; gs.mu_gm = 1.0; REQUIRE(w->add_gravity_source(gs).ok());
		constexpr double kE = 0.90, kRp = 1.0 - kE, kVp = 4.358898943540674; // sqrt((1+e)/(1-e))
		const auto h = add_body(*w, w->create_sphere_shape(0.02f).value(),
			boil::WorldPos::from_meters(kRp, 0.0, 0.0), boil::MotionType::Dynamic, 1.0f);
		REQUIRE(w->set_body_velocity(h, {0.0, kVp, 0.0}, boil::Vec3d::zero()).ok());
		const boil::Vec3d h0{0.0, 0.0, kRp * kVp}, e0{kE, 0.0, 0.0};
		constexpr int kStepsPerOrbit = 2000;
		const double dt = kTwoPi / static_cast<double>(kStepsPerOrbit);
		for (int orb = 0; orb < 5; ++orb) {
			step_n(*w, kStepsPerOrbit, dt, 4u);
			const boil::Vec3d r = body_pos_d(*w, h), v = w->get_body_linear_velocity(h).value();
			const boil::Vec3d hv = cross_d(r, v), ev = vsub(cross_d(v, hv), vnorm(r));
			CHECK(len_d(vsub(hv, h0)) < 1.0e-3);
			CHECK(len_d(vsub(ev, e0)) < 1.0e-3);
		}
	}
	{ // Subtest B: Translation invariance at cell_x = 24,414,062,500,000,000 (~1.0e20 m)
		constexpr double kA = 1.0e6, kMu = 1.0e12, kV = 1000.0;
		const boil::WorldPos far_origin = boil::WorldPos::from_cell_local(24414062500000000LL, 0, 0, 0.0, 0.0, 0.0);
		auto run_orb = [&](const boil::WorldPos &origin) {
			ScopedWorld w(boil::Vec3d::zero());
			boil::GravitySourceDesc gs{}; gs.center = origin; gs.mu_gm = kMu;
			REQUIRE(w->add_gravity_source(gs).ok());
			const auto h = add_body(*w, w->create_sphere_shape(10.0f).value(), woffset(origin, {kA, 0.0, 0.0}));
			REQUIRE(w->set_body_velocity(h, {0.0, kV, 0.0}, boil::Vec3d::zero()).ok());
			step_n(*w, 628, 5.0, 2u);
			return body_pos_d(*w, h, origin);
		};
		const boil::Vec3d r_near = run_orb(boil::WorldPos::from_meters(0.0, 0.0, 0.0));
		const boil::Vec3d r_far = run_orb(far_origin);
		CHECK(len_d(vsub(r_far, r_near)) < 1.0e-4);
		CHECK(std::abs(len_d(r_far) - kA) < 10.0);
	}
}

TEST_CASE("Terra3_Restricted3BodyJacobiAndRouthL4Stability") {
	auto run_l4 = [](double mu, double &out_jacobi_drift, double &out_max_disp, double &out_final_disp) {
		ScopedWorld w(boil::Vec3d::zero());
		boil::GravitySourceDesc g1{}, g2{}; g1.mu_gm = 1.0 - mu; g2.mu_gm = mu;
		g1.center = boil::WorldPos::from_meters(-mu, 0.0, 0.0);
		g2.center = boil::WorldPos::from_meters(1.0 - mu, 0.0, 0.0);
		const uint32_t s1 = w->add_gravity_source(g1).value(), s2 = w->add_gravity_source(g2).value();
		const double xl4 = 0.5 - mu, yl4 = 0.5 * std::sqrt(3.0), x0 = xl4 + 1.0e-3, y0 = yl4;
		const auto p = add_body(*w, w->create_sphere_shape(0.01f).value(),
			boil::WorldPos::from_meters(x0, y0, 0.0), boil::MotionType::Dynamic, 1.0f);
		REQUIRE(w->set_body_velocity(p, {-y0, x0, 0.0}, boil::Vec3d::zero()).ok());
		auto jacobi_at = [&](double t) noexcept {
			const double c = std::cos(t), s = std::sin(t);
			const boil::Vec3d ri = body_pos_d(*w, p), vi = w->get_body_linear_velocity(p).value();
			const double xr = c * ri.x + s * ri.y, yr = -s * ri.x + c * ri.y;
			const double vxr = c * vi.x + s * vi.y + yr, vyr = -s * vi.x + c * vi.y - xr;
			return xr * xr + yr * yr + 2.0 * (1.0 - mu) / std::hypot(xr + mu, yr)
				+ 2.0 * mu / std::hypot(xr - (1.0 - mu), yr) - (vxr * vxr + vyr * vyr);
		};
		const double c0 = jacobi_at(0.0);
		constexpr double kDt = 0.02;
		constexpr int kSteps = 2000; // t = 40 s (~6.37 orbits)
		out_max_disp = out_jacobi_drift = out_final_disp = 0.0;
		for (int i = 0; i < kSteps; ++i) {
			const double tm = (static_cast<double>(i) + 0.5) * kDt, cm = std::cos(tm), sm = std::sin(tm);
			REQUIRE(w->set_gravity_source_center(s1, boil::WorldPos::from_meters(-mu * cm, -mu * sm, 0.0)).ok());
			REQUIRE(w->set_gravity_source_center(s2, boil::WorldPos::from_meters((1.0 - mu) * cm, (1.0 - mu) * sm, 0.0)).ok());
			REQUIRE(w->step(kDt, 1u).ok());
			const double t = static_cast<double>(i + 1) * kDt, ct = std::cos(t), st = std::sin(t);
			const boil::Vec3d ri = body_pos_d(*w, p);
			const double disp = std::hypot((ct * ri.x + st * ri.y) - xl4, (-st * ri.x + ct * ri.y) - yl4);
			out_max_disp = std::max(out_max_disp, disp); out_final_disp = disp;
			out_jacobi_drift = std::max(out_jacobi_drift, std::abs(jacobi_at(t) - c0));
		}
	};
	double j_stab = 0.0, max_stab = 0.0, end_stab = 0.0, j_unst = 0.0, max_unst = 0.0, end_unst = 0.0;
	run_l4(0.01, j_stab, max_stab, end_stab);
	run_l4(0.05, j_unst, max_unst, end_unst);
	CHECK(max_stab < 0.02); CHECK(j_stab < 2.0e-3);
	CHECK(end_unst > 0.2); CHECK(max_unst > 10.0 * max_stab);
	(void)j_unst;
}

TEST_CASE("Terra3_RelativisticConstantProperAcceleration") {
	ScopedWorld w(boil::Vec3d::zero(), true, kC);
	constexpr double kAccel = 0.5 * kC, kDt = 0.01;
	constexpr int kSteps = 1000; // t = 10.0 s -> u = a*t/c = 5.0
	const auto h = add_body(*w, w->create_sphere_shape(1.0f).value(),
		boil::WorldPos::from_meters(0.0, 0.0, 0.0), boil::MotionType::Dynamic, 1.0f);
	for (int i = 0; i < kSteps; ++i) {
		REQUIRE(w->apply_force(h, {kAccel, 0.0, 0.0}).ok());
		REQUIRE(w->step(kDt, 1u).ok());
	}
	const double t = static_cast<double>(kSteps) * kDt, u = kAccel * t / kC;
	const boil::Vec3d pos = body_pos_d(*w, h), vel = w->get_body_linear_velocity(h).value();
	CHECK(vel.x < kC);
	CHECK(vel.x == doctest::Approx(kC * u / std::sqrt(1.0 + u * u)).epsilon(0.01));
	CHECK(pos.x == doctest::Approx((kC * kC / kAccel) * (std::sqrt(1.0 + u * u) - 1.0)).epsilon(0.01));
	CHECK(w->get_body_proper_time(h).value() == doctest::Approx((kC / kAccel) * std::asinh(u)).epsilon(0.01));
}

TEST_CASE("Terra4_AllenEggersPeakDecelAndPeakHeatingSeparation") {
	constexpr double kVe = 10'000.0, kH0 = 140'000.0, kScaleH = 7'000.0, kRho0 = 1.2, kDt = 0.01;
	struct EntryPeak { double a_max = 0.0, h_decel = 0.0, h_heat = 0.0, v_ratio_heat = 0.0; };
	auto run_entry = [&](double beta) {
		ScopedWorld w(boil::Vec3d::zero());
		boil::AtmosphereDesc ad{}; ad.sea_level_density = kRho0; ad.scale_height = kScaleH;
		ad.vacuum_cutoff_altitude = 300'000.0; // avoid upper vacuum taper over 140 -> 0 km
		REQUIRE(w->set_atmosphere(ad).ok());
		// AirSolver default bluff-body Cd = 0.47, sphere radius = 1 m -> A = pi.
		const auto h = add_body(*w, w->create_sphere_shape(1.0f).value(),
			boil::WorldPos::from_meters(0.0, kH0, 0.0), boil::MotionType::Dynamic, static_cast<float>(beta * 0.47 * kPi));
		REQUIRE(w->set_body_velocity(h, {0.0, -kVe, 0.0}, boil::Vec3d::zero()).ok());
		boil::fluid::ThermalHeatingConfig tcfg{}; tcfg.nose_radius_m = 1.0f; tcfg.enable_ablation = false;

		EntryPeak pk{};
		double max_q = 0.0, prev_vy = -kVe;
		for (int i = 0; i < 1800; ++i) {
			const double alt_prev = body_pos_d(*w, h).y;
			REQUIRE(w->step(kDt, 1u).ok());
			const double alt = body_pos_d(*w, h).y;
			if (alt < 0.0) break;
			const double vy = w->get_body_linear_velocity(h).value().y, decel = (vy - prev_vy) / kDt;
			prev_vy = vy;
			if (decel > pk.a_max) { pk.a_max = decel; pk.h_decel = 0.5 * (alt_prev + alt); }
			const auto air = w->sample_air(w->get_body_pose(h).value().position);
			// Pass 0.5 * |vy| <= 5000 m/s to isolate pure Sutton-Graves convective flux (homogeneous deg 3 in V).
			const double speed = std::abs(vy);
			const double q_sg = 8.0 * static_cast<double>(boil::fluid::evaluate_atmospheric_heating(
				tcfg, air.density, 0.5 * speed, air.speed_of_sound, 220.0f, kDt, 0u).heat_flux_w_m2);
			if (q_sg > max_q) { max_q = q_sg; pk.h_heat = alt; pk.v_ratio_heat = speed / kVe; }
		}
		return pk;
	};
	const EntryPeak p100 = run_entry(100.0), p200 = run_entry(200.0);
	const double a_exact = (kVe * kVe) / (2.0 * std::exp(1.0) * kScaleH); // 2627.7 m/s^2
	CHECK(p100.a_max == doctest::Approx(a_exact).epsilon(0.03));
	CHECK(p200.a_max == doctest::Approx(a_exact).epsilon(0.03));
	CHECK((p100.h_decel - p200.h_decel) == doctest::Approx(kScaleH * std::log(2.0)).epsilon(0.03));
	CHECK(p100.v_ratio_heat == doctest::Approx(std::exp(-1.0 / 6.0)).epsilon(0.03));
	CHECK((p100.h_heat - p100.h_decel) == doctest::Approx(kScaleH * std::log(3.0)).epsilon(0.03));
	CHECK((p200.h_heat - p200.h_decel) == doctest::Approx(kScaleH * std::log(3.0)).epsilon(0.03));
}

TEST_CASE("Terra4_FloatingMetacentricStability") {
	auto run_heel = [](float cob_offset_y) {
		ScopedWorld w({0.0, -kG, 0.0});
		boil::WaterDesc wd{}; wd.dim_x = 32u; wd.dim_y = 16u; wd.dim_z = 32u; wd.cell_size = 1.0f;
		wd.surface_y = 0.0f; wd.rest_depth = 8.0f; wd.density = 1000.0f; wd.viscosity = 0.01f; wd.enable_3d_gpu = false;
		const auto water = w->create_water_volume(wd).value();
		const auto hull = add_body(*w, w->create_box_shape({2.0f, 0.5f, 1.0f}, 0.0f).value(),
			boil::WorldPos::from_meters(0.0, 0.0, 0.0), boil::MotionType::Dynamic, 4000.0f,
			{4000.0f, 8000.0f, 8000.0f}, q_axis({1.0, 0.0, 0.0}, boil::units::deg_to_rad(3.0)));
		REQUIRE(w->set_body_buoyancy_params(water, hull, 4.0f, 0.0f, {0.0f, cob_offset_y, 0.0f}).ok());

		double max_abs_deg = 0.0, end_abs_deg = 0.0;
		for (int i = 0; i < 180; ++i) { // 3.0 s
			REQUIRE(w->step(1.0 / 60.0, 1u).ok());
			const boil::Vec3d up = rot_v(w->get_body_pose(hull).value().rotation, {0.0, 1.0, 0.0});
			end_abs_deg = boil::units::rad_to_deg(std::abs(std::atan2(up.z, up.y)));
			max_abs_deg = std::max(max_abs_deg, end_abs_deg);
		}
		return std::pair<double, double>{max_abs_deg, end_abs_deg};
	};
	const auto [pos_max, pos_end] = run_heel(0.25f);
	const auto [neg_max, neg_end] = run_heel(-0.75f);
	CHECK(pos_max <= 3.15); CHECK(pos_end < 2.2);
	CHECK(neg_end > 5.0); CHECK(neg_max > 2.0 * pos_end);
}

TEST_CASE("Terra5_GalileanCannonAndCatenaryEquilibrium") {
	{ // Subtest A: Galilean cannon sequential elastic bounce (M = 100, m = 1)
		ScopedWorld w(boil::Vec3d::zero());
		const auto mat = make_mat(*w, 0.0f, 1.0f);
		(void)add_body(*w, w->create_box_shape({10.0f, 0.5f, 10.0f}, 0.0f).value(),
			boil::WorldPos::from_meters(0.0, -0.5, 0.0), boil::MotionType::Static, 0.0f, {}, boil::Quatd::identity(), mat);
		const auto big = add_body(*w, w->create_sphere_shape(1.0f).value(),
			boil::WorldPos::from_meters(0.0, 1.05, 0.0), boil::MotionType::Dynamic, 100.0f, {40.0f, 40.0f, 40.0f},
			boil::Quatd::identity(), mat);
		const auto small = add_body(*w, w->create_sphere_shape(0.25f).value(),
			boil::WorldPos::from_meters(0.0, 2.40, 0.0), boil::MotionType::Dynamic, 1.0f, {0.025f, 0.025f, 0.025f},
			boil::Quatd::identity(), mat);
		// M starts slightly above ContactSolverConfig::restitution_velocity_threshold (1.0 m/s).
		REQUIRE(w->set_body_velocity(big, {0.0, -1.002, 0.0}, boil::Vec3d::zero()).ok());
		REQUIRE(w->set_body_velocity(small, {0.0, -1.0, 0.0}, boil::Vec3d::zero()).ok());
		step_n(*w, 80, 1.0 / 240.0);
		CHECK(w->get_body_linear_velocity(small).value().y == doctest::Approx(299.0 / 101.0).epsilon(0.02));
	}
	{ // Subtest B: 64-segment hanging catenary equilibrium y(x) = cosh(x), L = 2*sinh(1)
		constexpr uint32_t kSegs = 64u;
		const float seg_len = static_cast<float>(2.0 * std::sinh(1.0)) / static_cast<float>(kSegs);
		const float end_y = static_cast<float>(std::cosh(1.0));
		boil::soft::SoftBodySim rope;
		boil::soft::SoftBodyConfig cfg{}; cfg.substeps = 8u; cfg.iterations = 12u;
		cfg.linear_damping = 1.4f; cfg.has_floor = false;
		rope.set_config(cfg);
		for (uint32_t i = 0u; i <= kSegs; ++i) {
			const float x = -1.0f + 2.0f * (static_cast<float>(i) / static_cast<float>(kSegs));
			REQUIRE(rope.add_vertex({x, end_y, 0.0f}, (i == 0u || i == kSegs) ? 0.0f : (1.0f / static_cast<float>(kSegs))).ok());
		}
		for (uint32_t i = 0u; i < kSegs; ++i) REQUIRE(rope.add_edge({i, i + 1u, seg_len, 0.0f, false}).ok());
		const boil::soft::SoftStepParams sp{1.0f / 60.0f, {0.0f, -9.81f, 0.0f}};
		for (int step = 0; step < 240; ++step) REQUIRE(rope.step(sp).ok());
		REQUIRE(rope.all_finite());
		double max_err = 0.0;
		for (uint32_t i = 0u; i <= kSegs; ++i) {
			const auto p = rope.vertex_pos(i);
			max_err = std::max(max_err, std::abs(static_cast<double>(p.y()) - std::cosh(static_cast<double>(p.x()))));
		}
		CHECK(std::abs(rope.vertex_pos(kSegs / 2u).y() - 1.0f) < 0.04f); // < 2% of 2.0 m span
		CHECK(max_err < 0.04);
	}
}

TEST_CASE("Terra5_CollidingMassiveParachutesAndHeavyComplexCraft") {
	auto canopy_center = [&](boil::World &w, boil::SoftBodyHandle sb, const boil::WorldPos &orig,
		std::vector<boil::Vec3f> &buf, float &out_min_y) {
		const uint32_t n = w.get_soft_body_vertices(sb, buf).value();
		double sx = 0.0, sy = 0.0, sz = 0.0; out_min_y = 1.0e9f;
		for (uint32_t i = 0u; i < n; ++i) {
			REQUIRE(std::isfinite(buf[i].x)); REQUIRE(std::isfinite(buf[i].y)); REQUIRE(std::isfinite(buf[i].z));
			sx += orig.local_x + buf[i].x; sy += orig.local_y + buf[i].y; sz += orig.local_z + buf[i].z;
			out_min_y = std::min(out_min_y, static_cast<float>(orig.local_y) + buf[i].y);
		}
		const double inv = 1.0 / static_cast<double>(n);
		return boil::Vec3d{sx * inv, sy * inv, sz * inv};
	};
	auto run_lander = [&](bool with_chutes, double &out_land_speed, double &out_sep_init,
		double &out_sep_mid, float &out_min_vy) {
		ScopedWorld w({0.0, -kG, 0.0});
		boil::AtmosphereDesc ad{}; ad.sea_level_density = 1.225; ad.scale_height = 8500.0;
		REQUIRE(w->set_atmosphere(ad).ok());
		(void)add_body(*w, w->create_box_shape({50.0f, 0.5f, 50.0f}, 0.0f).value(),
			boil::WorldPos::from_meters(0.0, -0.5, 0.0), boil::MotionType::Static, 0.0f);
		const auto lander = add_body(*w, make_lander_compound(*w),
			boil::WorldPos::from_meters(0.0, 18.0, 0.0), boil::MotionType::Dynamic, 5000.0f,
			{9000.0f, 11000.0f, 9000.0f}, boil::Quatd::identity(), boil::kDefaultMaterialId, 0.0f);

		boil::SoftBodyHandle ch_a{}, ch_b{};
		const boil::WorldPos orig_a = boil::WorldPos::from_meters(-3.4, 21.0, -3.0);
		const boil::WorldPos orig_b = boil::WorldPos::from_meters(-2.6, 21.05, -3.0);
		if (with_chutes) {
			ch_a = w->create_cloth_grid(orig_a, 7u, 7u, 1.0f, 120.0f, false, true).value();
			ch_b = w->create_cloth_grid(orig_b, 7u, 7u, 1.0f, 120.0f, false, true).value();
			REQUIRE(w->set_soft_body_floor(ch_a, true, -static_cast<float>(orig_a.local_y)).ok());
			REQUIRE(w->set_soft_body_floor(ch_b, true, -static_cast<float>(orig_b.local_y)).ok());
			for (uint32_t c : {0u, 6u, 42u, 48u}) {
				const float gx = static_cast<float>(c % 7u), gz = static_cast<float>(c / 7u);
				REQUIRE(w->pin_soft_body_vertex(ch_a, c, lander, {static_cast<float>(orig_a.local_x) + gx, 3.0f, -3.0f + gz}, 0.002f).ok());
				REQUIRE(w->pin_soft_body_vertex(ch_b, c, lander, {static_cast<float>(orig_b.local_x) + gx, 3.05f, -3.0f + gz}, 0.002f).ok());
			}
		}
		std::vector<boil::Vec3f> va(49u), vb(49u);
		float min_a = 0.0f, min_b = 0.0f;
		out_sep_init = out_sep_mid = out_land_speed = 0.0; out_min_vy = 0.0f;
		if (with_chutes) {
			const auto ca0 = canopy_center(*w, ch_a, orig_a, va, min_a), cb0 = canopy_center(*w, ch_b, orig_b, vb, min_b);
			out_sep_init = std::hypot(cb0.x - ca0.x, cb0.z - ca0.z);
		}
		bool touched = false;
		for (int i = 0; i < 240; ++i) { // 4.0 s: full descent & touchdown
			REQUIRE(w->step(1.0 / 60.0, 1u).ok());
			const boil::Vec3d lv = w->get_body_linear_velocity(lander).value();
			REQUIRE(finite_v(lv));
			if (!touched && body_pos_d(*w, lander).y <= 1.75) { touched = true; out_land_speed = std::abs(lv.y); }
			if (with_chutes && i == 60) {
				const auto ca = canopy_center(*w, ch_a, orig_a, va, min_a), cb = canopy_center(*w, ch_b, orig_b, vb, min_b);
				out_sep_mid = std::hypot(cb.x - ca.x, cb.z - ca.z);
			}
		}
		if (with_chutes) {
			(void)canopy_center(*w, ch_a, orig_a, va, min_a); (void)canopy_center(*w, ch_b, orig_b, vb, min_b);
			out_min_vy = std::min(min_a, min_b);
		}
		CHECK(touched);
	};
	double v_free = 0.0, v_chute = 0.0, sep0 = 0.0, sep_mid = 0.0, unused0 = 0.0, unused1 = 0.0;
	float min_y_free = 0.0f, min_y_chute = 0.0f;
	run_lander(false, v_free, unused0, unused1, min_y_free);
	run_lander(true, v_chute, sep0, sep_mid, min_y_chute);
	CHECK(sep_mid > sep0 + 0.05); CHECK(v_chute < v_free); CHECK(min_y_chute >= -0.05f);
}

} // TEST_SUITE("EmergentPhysicsLitmus")

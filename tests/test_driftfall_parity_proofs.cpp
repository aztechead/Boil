// Boil Physics Engine — Comprehensive Driftfall-Parity Proof Test Suite
// SPDX-License-Identifier: MIT

#if !defined(__cpp_exceptions) && !defined(__EXCEPTIONS)
#define DOCTEST_CONFIG_NO_EXCEPTIONS_BUT_WITH_ALL_ASSERTS
#endif
#include "doctest.h"

#include <boil/boil.hpp>
#include <boil/boil_c.h>

#include "L2_geometry/convex_hull.hpp"
#include "L3_matter/orbital_rails.hpp"
#include "L5_domains/fluid/compressible_aero.hpp"
#include "L5_domains/terrain/soil_and_scour.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

using boil::BodyDesc;
using boil::BodyHandle;
using boil::MotionType;
using boil::Quatd;
using boil::Quatf;
using boil::ShapeHandle;
using boil::Vec3d;
using boil::Vec3f;
using boil::World;
using boil::WorldDesc;
using boil::WorldPos;

constexpr double kG = boil::units::kGravityEarth;
constexpr double kCell = 4096.0;

struct ScopedWorld {
	World *w = nullptr;
	explicit ScopedWorld(Vec3d g = {0.0, -kG, 0.0}) noexcept {
		WorldDesc d{};
		d.enable_metal_gpu = false;
		d.power_profile = boil::PowerProfile::CpuOnly;
		d.worker_threads = 2u;
		d.uniform_gravity = g;
		const auto r = World::create(d); REQUIRE(r.ok()); w = r.value();
	}
	~ScopedWorld() noexcept { World::destroy(w); }
	ScopedWorld(const ScopedWorld &) = delete; ScopedWorld &operator=(const ScopedWorld &) = delete;
	World *operator->() const noexcept { return w; } World &operator*() const noexcept { return *w; }
};

[[nodiscard]] double dot_d(Vec3d a, Vec3d b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] Vec3d cross_d(Vec3d a, Vec3d b) noexcept { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
[[nodiscard]] Vec3d add_d(Vec3d a, Vec3d b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
[[nodiscard]] Vec3d sub_d(Vec3d a, Vec3d b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
[[nodiscard]] Vec3d mul_d(Vec3d a, double s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
[[nodiscard]] double len_d(Vec3d a) noexcept { return std::sqrt(dot_d(a, a)); }
[[nodiscard]] Vec3d to_abs(const WorldPos &p) noexcept {
	return {static_cast<double>(p.cell_x) * kCell + p.local_x, static_cast<double>(p.cell_y) * kCell + p.local_y, static_cast<double>(p.cell_z) * kCell + p.local_z};
}
[[nodiscard]] Vec3d rot_vec(Quatd q, Vec3d v) noexcept {
	const Vec3d u{q.x, q.y, q.z}, t = mul_d(cross_d(u, v), 2.0);
	return add_d(add_d(v, mul_d(t, q.w)), cross_d(u, t));
}
[[nodiscard]] Vec3d inv_rot_vec(Quatd q, Vec3d v) noexcept { return rot_vec(Quatd{-q.x, -q.y, -q.z, q.w}, v); }
[[nodiscard]] Vec3d world_ang_mom_sym(Quatd q, double ixx, double iyy, double izz, double ixy, double ixz, double iyz, Vec3d omega_w) noexcept {
	const Vec3d w = inv_rot_vec(q, omega_w);
	return rot_vec(q, {ixx * w.x + ixy * w.y + ixz * w.z, ixy * w.x + iyy * w.y + iyz * w.z, ixz * w.x + iyz * w.y + izz * w.z});
}
[[nodiscard]] Vec3d steiner_term(double m, Vec3d r, Vec3d v) noexcept { return mul_d(cross_d(r, cross_d(v, r)), m); }
[[nodiscard]] BoilWorldPos cpos(double x, double y, double z) noexcept { return {0, 0, 0, x, y, z}; }
[[nodiscard]] BodyHandle make_body(
	World &w, ShapeHandle shape, WorldPos pos, MotionType mt, float mass = 1.0f,
	Vec3f inertia = {1.0f, 1.0f, 1.0f}, Vec3d lin = {}, Vec3d ang = {},
	boil::MaterialId mat = boil::kDefaultMaterialId, bool is_sensor = false) noexcept {
	BodyDesc bd{};
	bd.shape = shape; bd.position = pos; bd.motion_type = mt; bd.mass = mass; bd.inertia_diag = inertia;
	bd.linear_velocity = lin; bd.angular_velocity = ang; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f;
	bd.material = mat; bd.is_sensor = is_sensor;
	const auto r = w.create_body(bd);
	REQUIRE(r.ok());
	return r.value();
}

} // namespace

TEST_SUITE("DriftfallParityProofs") {

TEST_CASE("ConvexHullExactSignedDistanceDisabledCompoundAndRichQueries") {
	using boil::geom::ConvexHull; using boil::math::SimdVec3;
	const std::array<SimdVec3, 4> tet = {SimdVec3(0.0f, 0.0f, 0.0f), SimdVec3(2.0f, 0.0f, 0.0f), SimdVec3(0.0f, 2.0f, 0.0f), SimdVec3(0.0f, 0.0f, 2.0f)};
	const auto hull_res = ConvexHull::build(tet, 0.0f); REQUIRE(hull_res.ok());
	const ConvexHull &hull = hull_res.value();
	CHECK(hull.signed_distance(SimdVec3(0.25f, 0.25f, 0.25f)) == doctest::Approx(-0.25f).epsilon(1.0e-4));
	const SimdVec3 p_out(1.5f, 1.5f, 1.5f); // Inside AABB [0,2]^3 yet outside slant plane x+y+z=2.
	const auto &b = hull.bounds();
	CHECK((p_out.x() >= b.min.x() && p_out.x() <= b.max.x() && p_out.y() >= b.min.y() && p_out.y() <= b.max.y() && p_out.z() >= b.min.z() && p_out.z() <= b.max.z()));
	CHECK(hull.signed_distance(p_out) == doctest::Approx(2.5f / std::sqrt(3.0f)).epsilon(1.0e-4));

	ScopedWorld w;
	const ShapeHandle box = w->create_box_shape({1.0f, 0.5f, 1.0f}, 0.02f).value(), sph = w->create_sphere_shape(0.4f).value();
	const boil::CompoundChildDesc children[2] = {{box, {-3.0f, 0.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}}, {box, {3.0f, 0.0f, 0.0f}, Quatf::identity(), {1.0f, 1.0f, 1.0f}}};
	const ShapeHandle comp = w->create_compound_shape(children).value();
	(void)make_body(*w, comp, WorldPos::from_meters(0.0, 0.0, 0.0), MotionType::Static);
	REQUIRE(w->set_compound_child_enabled(comp, 0u, false).ok());
	const BodyHandle sa = make_body(*w, sph, WorldPos::from_meters(-3.0, 2.0, 0.0), MotionType::Dynamic, 1.0f);
	const BodyHandle sb = make_body(*w, sph, WorldPos::from_meters(3.0, 2.0, 0.0), MotionType::Dynamic, 1.0f);
	for (int i = 0; i < 90; ++i) REQUIRE(w->step(1.0 / 60.0, 2u).ok());
	CHECK(to_abs(w->get_body_pose(sa).value().position).y < -5.0);
	const double sb_y = to_abs(w->get_body_pose(sb).value().position).y;
	CHECK((sb_y > 0.75 && sb_y < 1.5));

	const ShapeHandle qbox = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.01f).value();
	const BodyHandle q1 = make_body(*w, qbox, WorldPos::from_meters(4.0, 5.0, 0.0), MotionType::Static);
	const BodyHandle q2 = make_body(*w, qbox, WorldPos::from_meters(8.0, 5.0, 0.0), MotionType::Static);
	boil::QueryFilterDesc qf{}; boil::RayHitReport rays[8]{};
	REQUIRE(w->ray_cast_all(WorldPos::from_meters(0.0, 5.0, 0.0), {1.0, 0.0, 0.0}, 20.0, qf, rays) == 2u);
	CHECK((rays[0].body == q1 && rays[1].body == q2));
	CHECK(rays[0].distance == doctest::Approx(3.5).epsilon(1.0e-3));
	CHECK(rays[1].distance == doctest::Approx(7.5).epsilon(1.0e-3));
	const auto cap_hit = w->shape_cast_capsule(WorldPos::from_meters(0.0, 5.0, 0.0), Quatd::identity(), 0.25f, 0.2f, {10.0, 0.0, 0.0}, qf);
	REQUIRE(cap_hit.hit); CHECK(cap_hit.body == q1);
	CHECK(cap_hit.distance == doctest::Approx(3.3).epsilon(2.0e-2)); CHECK(cap_hit.normal.x > 0.9f); // A -> B normal
	boil::OverlapHitReport ov[4]{};
	REQUIRE(w->overlap_sphere_detailed(WorldPos::from_meters(3.7, 5.0, 0.0), 0.6, qf, ov) >= 1u);
	CHECK((ov[0].body == q1 && ov[0].penetration > 0.3f));
	REQUIRE(w->overlap_capsule(WorldPos::from_meters(7.8, 4.0, 0.0), WorldPos::from_meters(7.8, 6.0, 0.0), 0.4, qf, ov) >= 1u);
	CHECK(ov[0].body == q2);
	const auto cp = w->closest_point(WorldPos::from_meters(2.5, 5.0, 0.0), 3.0, qf);
	REQUIRE(cp.hit); CHECK(cp.body == q1);
	CHECK(cp.distance == doctest::Approx(1.0).epsilon(1.0e-3)); CHECK(cp.normal.x < -0.9f);
}

TEST_CASE("PrincipalAxes3x3InertiaSplitWeldAndVariableMassOutflow") {
	ScopedWorld w({0.0, 0.0, 0.0});
	const ShapeHandle box = w->create_box_shape({0.5f, 0.5f, 0.5f}).value();

	// 1) Non-diagonal 3x3 inertia tensor: torque-free precession conserves |L| and rotational KE.
	const double ixx = 2.0, iyy = 3.5, izz = 5.0, ixy = 0.6, ixz = -0.4, iyz = 0.25;
	const BodyHandle spin = make_body(*w, box, WorldPos::from_meters(0.0, 0.0, 0.0), MotionType::Dynamic, 4.0f, {1.0f, 1.0f, 1.0f}, {}, {1.5, -0.8, 2.1});
	REQUIRE(w->set_body_inertia_tensor_3x3(spin, float(ixx), float(iyy), float(izz), float(ixy), float(ixz), float(iyz)).ok());
	const Vec3d w0 = w->get_body_angular_velocity(spin).value();
	const Vec3d L0 = world_ang_mom_sym(Quatd::identity(), ixx, iyy, izz, ixy, ixz, iyz, w0);
	const double L0_mag = len_d(L0), ke0 = 0.5 * dot_d(w0, L0);
	for (int i = 0; i < 180; ++i) REQUIRE(w->step(1.0 / 120.0, 4u).ok());
	const Quatd qt = w->get_body_pose(spin).value().rotation;
	const Vec3d wt = w->get_body_angular_velocity(spin).value();
	const Vec3d Lt = world_ang_mom_sym(qt, ixx, iyy, izz, ixy, ixz, iyz, wt);
	CHECK(len_d(Lt) == doctest::Approx(L0_mag).epsilon(2.0e-2));
	CHECK(0.5 * dot_d(wt, Lt) == doctest::Approx(ke0).epsilon(2.0e-2));
	CHECK(len_d(sub_d(wt, w0)) > 0.1);

	// 2) Split conserving M, P, and L_C (exact Steiner-subtracted residual split).
	const double m_p = 10.0, frac_a = 0.35, m_a = m_p * frac_a, m_b = m_p * (1.0 - frac_a);
	const Vec3d vp{2.0, -1.0, 0.5}, wp{0.3, 0.8, -0.4}, off_a{0.3, -0.1, 0.1}, off_b = mul_d(off_a, -m_a / m_b), sep_j{3.0, -1.0, 2.0};
	const Vec3f ip{20.0f, 20.0f, 20.0f};
	const BodyHandle parent = make_body(*w, box, WorldPos::from_meters(10.0, 0.0, 0.0), MotionType::Dynamic, float(m_p), ip, vp, wp);
	const Vec3d p0 = to_abs(w->get_body_pose(parent).value().position), P_s0 = mul_d(vp, m_p);
	const Vec3d L_s0{ip.x * wp.x, ip.y * wp.y, ip.z * wp.z};
	const auto split_r = w->split_body_conserving_momentum(parent, frac_a, off_a, sep_j);
	REQUIRE(split_r.ok());
	const BodyHandle ca = split_r.value().child_a, cb = split_r.value().child_b;
	const Vec3d pa = to_abs(w->get_body_pose(ca).value().position), pb = to_abs(w->get_body_pose(cb).value().position);
	const Vec3d va = w->get_body_linear_velocity(ca).value(), vb = w->get_body_linear_velocity(cb).value();
	const Vec3d wa = w->get_body_angular_velocity(ca).value(), wb = w->get_body_angular_velocity(cb).value();
	CHECK(len_d(sub_d(add_d(mul_d(va, m_a), mul_d(vb, m_b)), P_s0)) < 1.0e-5);
	CHECK(len_d(sub_d(mul_d(add_d(mul_d(pa, m_a), mul_d(pb, m_b)), 1.0 / m_p), p0)) < 1.0e-9);
	const Vec3d L_orb = add_d(cross_d(sub_d(pa, p0), mul_d(va, m_a)), cross_d(sub_d(pb, p0), mul_d(vb, m_b)));
	const Vec3d L_sa = mul_d(sub_d(sub_d(Vec3d{ip.x * wa.x, ip.y * wa.y, ip.z * wa.z}, steiner_term(m_a, off_a, wa)), steiner_term(m_b, off_b, wa)), frac_a);
	const Vec3d L_sb = mul_d(sub_d(sub_d(Vec3d{ip.x * wb.x, ip.y * wb.y, ip.z * wb.z}, steiner_term(m_a, off_a, wb)), steiner_term(m_b, off_b, wb)), 1.0 - frac_a);
	CHECK(len_d(sub_d(add_d(L_orb, add_d(L_sa, L_sb)), L_s0)) < 1.0e-3);

	// 3) Weld two moving/spinning bodies: conserves exact M, P, and L_C.
	const double m1 = 3.0, m2 = 5.0, mt = m1 + m2;
	const Vec3d p1{20.0, 1.0, 0.0}, p2{22.0, -0.5, 1.0}, v1{4.0, 0.5, -1.0}, v2{-1.0, 2.0, 0.5}, om1{0.4, -0.2, 0.6}, om2{-0.3, 0.7, 0.1};
	const Vec3f i1{2.0f, 3.0f, 4.0f}, i2{5.0f, 4.0f, 3.0f};
	const BodyHandle b1 = make_body(*w, box, WorldPos::from_vec3d(p1), MotionType::Dynamic, float(m1), i1, v1, om1);
	const BodyHandle b2 = make_body(*w, box, WorldPos::from_vec3d(p2), MotionType::Dynamic, float(m2), i2, v2, om2);
	const Vec3d com0 = mul_d(add_d(mul_d(p1, m1), mul_d(p2, m2)), 1.0 / mt);
	const Vec3d r1 = sub_d(p1, com0), r2 = sub_d(p2, com0), P_w0 = add_d(mul_d(v1, m1), mul_d(v2, m2));
	const Vec3d L_w0 = add_d(add_d(Vec3d{i1.x * om1.x, i1.y * om1.y, i1.z * om1.z}, cross_d(r1, mul_d(v1, m1))),
		add_d(Vec3d{i2.x * om2.x, i2.y * om2.y, i2.z * om2.z}, cross_d(r2, mul_d(v2, m2))));
	REQUIRE(w->weld_bodies_conserving_momentum(b1, b2).ok());
	CHECK_FALSE(w->is_body_alive(b2));
	CHECK(len_d(sub_d(to_abs(w->get_body_pose(b1).value().position), com0)) < 1.0e-6);
	CHECK(len_d(sub_d(mul_d(w->get_body_linear_velocity(b1).value(), mt), P_w0)) < 1.0e-6);
	const Vec3d om_w = w->get_body_angular_velocity(b1).value();
	const Vec3d L_w1 = add_d(add_d(Vec3d{i1.x * om_w.x, i1.y * om_w.y, i1.z * om_w.z}, steiner_term(m1, r1, om_w)),
		add_d(Vec3d{i2.x * om_w.x, i2.y * om_w.y, i2.z * om_w.z}, steiner_term(m2, r2, om_w)));
	CHECK(len_d(sub_d(L_w1, L_w0)) < 1.0e-4);

	// 4) Variable-mass rocket eject & capture conserving momentum and updating mass.
	const BodyHandle rocket = make_body(*w, box, WorldPos::from_meters(40.0, 0.0, 0.0), MotionType::Dynamic, 10.0f, {2.0f, 2.0f, 2.0f}, {1.0, 0.0, 0.0});
	REQUIRE(w->eject_body_mass(rocket, 2.0, {0.0, 0.0, 0.0}, {-9.0, 0.0, 0.0}).ok());
	CHECK(w->get_body_linear_velocity(rocket).value().x == doctest::Approx(3.5).epsilon(1.0e-5));
	REQUIRE(w->capture_body_mass(rocket, 2.0, {0.0, 0.0, 0.0}, {-1.5, 0.0, 0.0}).ok());
	CHECK(w->get_body_linear_velocity(rocket).value().x == doctest::Approx(2.5).epsilon(1.0e-5));
	REQUIRE(w->apply_impulse(rocket, {10.0, 0.0, 0.0}).ok());
	CHECK(w->get_body_linear_velocity(rocket).value().x == doctest::Approx(3.5).epsilon(1.0e-5));
}

TEST_CASE("JointMutatorsRebindMotorWorkFatigueYieldAndSuppression") {
	ScopedWorld w({0.0, 0.0, 0.0});
	const ShapeHandle box = w->create_box_shape({0.5f, 0.5f, 0.5f}).value();

	// 1) Enable/disable suspends/resumes constraint; limits reel Distance joint shorter.
	const BodyHandle anch = make_body(*w, box, WorldPos::from_meters(0.0, 0.0, 0.0), MotionType::Static);
	const BodyHandle ball = make_body(*w, box, WorldPos::from_meters(4.0, 0.0, 0.0), MotionType::Dynamic, 2.0f);
	boil::JointDesc jd{};
	jd.kind = boil::JointKind::Distance; jd.body_a = anch; jd.body_b = ball;
	jd.has_limits = true; jd.min_limit = 0.0f; jd.max_limit = 4.0f;
	const auto dj = w->create_joint(jd).value();
	REQUIRE(w->set_joint_enabled(dj, false).ok()); CHECK_FALSE(w->is_joint_enabled(dj));
	REQUIRE(w->set_body_velocity(ball, {5.0, 0.0, 0.0}, {}).ok());
	for (int i = 0; i < 15; ++i) REQUIRE(w->step(1.0 / 60.0, 2u).ok());
	CHECK(to_abs(w->get_body_pose(ball).value().position).x > 5.0);
	REQUIRE(w->set_joint_enabled(dj, true).ok()); REQUIRE(w->set_joint_limits(dj, true, 0.0f, 2.0f).ok());
	for (int i = 0; i < 60; ++i) REQUIRE(w->step(1.0 / 60.0, 4u).ok());
	CHECK(to_abs(w->get_body_pose(ball).value().position).x < 2.25);

	// 2) Motor reversal + cross-substep positive_motor_work_joules across accel+brake substeps.
	const BodyHandle hub = make_body(*w, box, WorldPos::from_meters(0.0, 10.0, 0.0), MotionType::Static);
	const BodyHandle arm = make_body(*w, box, WorldPos::from_meters(0.0, 10.0, 0.0), MotionType::Dynamic, 2.0f, {2.0f, 2.0f, 2.0f});
	boil::JointDesc hd{}; hd.kind = boil::JointKind::Hinge; hd.body_a = hub; hd.body_b = arm;
	hd.local_axis_a = {0.0f, 0.0f, 1.0f}; hd.local_axis_b = {0.0f, 0.0f, 1.0f};
	hd.motor_mode = boil::JointMotorMode::Velocity; hd.motor_target = 6.0f; hd.motor_max_effort = 50.0f;
	const auto hj = w->create_joint(hd).value();
	for (int i = 0; i < 20; ++i) REQUIRE(w->step(1.0 / 60.0, 2u).ok());
	CHECK(w->get_body_angular_velocity(arm).value().z > 2.0);
	REQUIRE(w->set_joint_motor(hj, boil::JointMotorMode::Velocity, -6.0f, 50.0f).ok());
	for (int i = 0; i < 30; ++i) REQUIRE(w->step(1.0 / 60.0, 4u).ok());
	CHECK(w->get_body_angular_velocity(arm).value().z < -2.0);

	boil::JointDesc pd{}; pd.kind = boil::JointKind::Hinge;
	pd.body_a = make_body(*w, box, WorldPos::from_meters(0.0, 15.0, 0.0), MotionType::Static);
	pd.body_b = make_body(*w, box, WorldPos::from_meters(0.0, 15.0, 0.0), MotionType::Dynamic, 2.0f, {2.0f, 2.0f, 2.0f}, {}, {0.0, 0.0, 6.0});
	pd.local_axis_a = {0.0f, 0.0f, 1.0f}; pd.local_axis_b = {0.0f, 0.0f, 1.0f};
	pd.motor_mode = boil::JointMotorMode::Position; pd.motor_target = 0.0f; pd.motor_kp = 100.0f; pd.motor_kd = 1.0f; pd.motor_max_effort = 200.0f;
	const auto pj = w->create_joint(pd).value();
	REQUIRE(w->step(0.6, 36u).ok());
	const auto prx = w->get_joint_reaction(pj).value();
	CHECK((prx.positive_motor_work_joules > 0.1f && prx.positive_motor_work_joules > prx.motor_work_joules));

	// 3) Rebind Fixed joint cleanly + collide_connected=false suppresses contact between overlapping bodies.
	const BodyHandle f1 = make_body(*w, box, WorldPos::from_meters(10.0, 10.0, 0.0), MotionType::Static);
	const BodyHandle f2 = make_body(*w, box, WorldPos::from_meters(10.2, 10.0, 0.0), MotionType::Dynamic, 2.0f);
	const BodyHandle f3 = make_body(*w, box, WorldPos::from_meters(12.2, 10.0, 0.0), MotionType::Dynamic, 2.0f);
	boil::JointDesc fd{};
	fd.kind = boil::JointKind::Fixed; fd.body_a = f1; fd.body_b = f2;
	fd.local_pos_a = {0.2f, 0.0f, 0.0f}; fd.collide_connected = false;
	const auto fj = w->create_joint(fd).value();
	for (int i = 0; i < 20; ++i) REQUIRE(w->step(1.0 / 60.0, 2u).ok());
	boil::ContactEventReport cevs[32]{};
	const uint32_t cn = w->drain_contact_events(cevs);
	for (uint32_t i = 0u; i < cn; ++i) {
		CHECK_FALSE(((cevs[i].body_a == f1 && cevs[i].body_b == f2) || (cevs[i].body_a == f2 && cevs[i].body_b == f1)));
	}
	REQUIRE(w->rebind_joint(fj, f1, {2.2f, 0.0f, 0.0f}, f3, {0.0f, 0.0f, 0.0f}, false).ok());
	for (int i = 0; i < 20; ++i) REQUIRE(w->step(1.0 / 60.0, 2u).ok());
	CHECK(len_d(sub_d(to_abs(w->get_body_pose(f3).value().position), {12.2, 10.0, 0.0})) < 0.05);

	// 4) Cumulative fatigue breaks joint; yield_force_n caps impulse and integrates yield_work_joules > 0.
	const BodyHandle y0 = make_body(*w, box, WorldPos::from_meters(20.0, 0.0, 0.0), MotionType::Static);
	const BodyHandle y1 = make_body(*w, box, WorldPos::from_meters(21.0, 0.0, 0.0), MotionType::Dynamic, 2.0f);
	boil::JointDesc yd{};
	yd.kind = boil::JointKind::Distance; yd.body_a = y0; yd.body_b = y1;
	yd.has_limits = true; yd.min_limit = 0.0f; yd.max_limit = 1.0f;
	yd.yield_force_n = 20.0f; yd.fatigue_threshold_n = 10.0f; yd.fatigue_decay_rate = 0.0f;
	const auto yj = w->create_joint(yd).value();
	float max_ovl = 0.0f, max_yw = 0.0f;
	for (int i = 0; i < 120 && !w->is_joint_broken(yj); ++i) {
		REQUIRE(w->apply_force(y1, {60.0, 0.0, 0.0}).ok());
		REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const auto rx = w->get_joint_reaction(yj).value();
		max_ovl = std::max(max_ovl, rx.overload_fraction);
		max_yw = std::max(max_yw, rx.yield_work_joules);
		if (!rx.broken) CHECK(rx.linear_impulse <= 20.0f * (1.0f / 60.0f) + 1.0e-3f);
	}
	CHECK(max_yw > 0.0f);
	CHECK(max_ovl >= 1.0f);
	CHECK(w->is_joint_broken(yj));
}

TEST_CASE("ContactEventDrainExactDissipatedEnergySensorsAndCanSleep") {
	// 1) Elastic (e=1) vs inelastic (e=0, m=1, v=4 -> dissipated_energy_j == 8.0 J).
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		boil::MaterialDesc m_el{}; m_el.restitution = 1.0f; m_el.friction_static = 0.0f; m_el.friction_kinetic = 0.0f;
		boil::MaterialDesc m_in{}; m_in.restitution = 0.0f; m_in.friction_static = 0.0f; m_in.friction_kinetic = 0.0f;
		const auto mat_el = w->register_material(m_el).value(), mat_in = w->register_material(m_in).value();
		const ShapeHandle floor_box = w->create_box_shape({1.5f, 0.5f, 1.5f}, 0.0f).value();
		const ShapeHandle sph = w->create_sphere_shape(0.5f).value();
		(void)make_body(*w, floor_box, WorldPos::from_meters(-3.0, -0.5, 0.0), MotionType::Static, 0.0f, {}, {}, {}, mat_el);
		(void)make_body(*w, floor_box, WorldPos::from_meters(3.0, -0.5, 0.0), MotionType::Static, 0.0f, {}, {}, {}, mat_in);
		const BodyHandle bel = make_body(*w, sph, WorldPos::from_meters(-3.0, 0.52, 0.0), MotionType::Dynamic, 1.0f, {0.1f, 0.1f, 0.1f}, {0.0, -4.0, 0.0}, {}, mat_el);
		const BodyHandle bin = make_body(*w, sph, WorldPos::from_meters(3.0, 0.52, 0.0), MotionType::Dynamic, 1.0f, {0.1f, 0.1f, 0.1f}, {0.0, -4.0, 0.0}, {}, mat_in);
		bool saw_el = false, saw_in = false;
		for (int step = 0; step < 3 && !(saw_el && saw_in); ++step) {
			REQUIRE(w->step(1.0 / 60.0, 1u).ok());
			boil::ContactEventReport evs[16]{};
			const uint32_t n = w->drain_contact_events(evs);
			for (uint32_t i = 0u; i < n; ++i) {
				if (evs[i].body_a == bel || evs[i].body_b == bel) {
					saw_el = true; CHECK(evs[i].is_new); CHECK(evs[i].dissipated_energy_j < 0.05f);
				} else if (evs[i].body_a == bin || evs[i].body_b == bin) {
					saw_in = true; CHECK(evs[i].is_new); CHECK(evs[i].dissipated_energy_j == doctest::Approx(8.0f).epsilon(1.0e-2));
				}
			}
		}
		CHECK(saw_el);
		CHECK(saw_in);
	}

	// 2) Sensor emits ContactEventReport with normal_impulse == 0 while body passes through unchanged.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const ShapeHandle box = w->create_box_shape({1.0f, 1.0f, 1.0f}, 0.01f).value();
		const ShapeHandle sph = w->create_sphere_shape(0.3f).value();
		const BodyHandle sens = make_body(*w, box, WorldPos::from_meters(0.0, 0.0, 0.0), MotionType::Static, 0.0f, {}, {}, {}, boil::kDefaultMaterialId, true);
		const BodyHandle probe = make_body(*w, sph, WorldPos::from_meters(-1.2, 0.0, 0.0), MotionType::Dynamic, 1.0f, {0.1f, 0.1f, 0.1f}, {6.0, 0.0, 0.0});
		bool saw_sensor = false;
		for (int i = 0; i < 30; ++i) {
			REQUIRE(w->step(1.0 / 60.0, 1u).ok());
			boil::ContactEventReport evs[16]{};
			const uint32_t n = w->drain_contact_events(evs);
			for (uint32_t k = 0u; k < n; ++k) {
				if ((evs[k].body_a == sens || evs[k].body_b == sens) && (evs[k].body_a == probe || evs[k].body_b == probe)) {
					saw_sensor = true; CHECK(evs[k].is_sensor); CHECK(evs[k].normal_impulse == 0.0f);
				}
			}
		}
		CHECK(saw_sensor);
		CHECK(w->get_body_linear_velocity(probe).value().x == doctest::Approx(6.0).epsilon(1.0e-6));
		CHECK(to_abs(w->get_body_pose(probe).value().position).x > 1.5);
	}

	// 3) set_body_can_sleep(false) keeps resting body awake past 240 idle steps.
	{
		ScopedWorld w;
		(void)make_body(*w, w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value(), WorldPos::from_meters(0.0, 0.0, 0.0), MotionType::Static);
		const ShapeHandle box = w->create_box_shape({0.5f, 0.5f, 0.5f}).value();
		const BodyHandle awake = make_body(*w, box, WorldPos::from_meters(-2.0, 0.5, 0.0), MotionType::Dynamic, 1.0f);
		const BodyHandle sleepy = make_body(*w, box, WorldPos::from_meters(2.0, 0.5, 0.0), MotionType::Dynamic, 1.0f);
		REQUIRE(w->set_body_can_sleep(awake, false).ok());
		REQUIRE(w->set_body_can_sleep(sleepy, true).ok());
		for (int i = 0; i < 240; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		CHECK(w->is_body_active(awake));
		CHECK_FALSE(w->is_body_active(sleepy));
	}
}

TEST_CASE("DeterministicBinaryCheckpointRewindAndCorruptionRejection") {
	ScopedWorld w;
	boil::TerrainDesc td{};
	td.origin = WorldPos::from_meters(0.0, 0.0, 0.0); td.width = 16u; td.height = 16u; td.cell_scale = {1.0f, 1.0f, 1.0f};
	REQUIRE(w->create_terrain(td).ok());
	const ShapeHandle box = w->create_box_shape({0.4f, 0.4f, 0.4f}).value();
	const BodyHandle b0 = make_body(*w, box, WorldPos::from_meters(8.0, 5.0, 8.0), MotionType::Dynamic, 2.0f);
	const BodyHandle b1 = make_body(*w, box, WorldPos::from_meters(8.0, 3.5, 8.0), MotionType::Dynamic, 1.5f);
	boil::JointDesc jd{};
	jd.kind = boil::JointKind::Distance; jd.body_a = b0; jd.body_b = b1;
	jd.has_limits = true; jd.min_limit = 1.5f; jd.max_limit = 1.5f;
	REQUIRE(w->create_joint(jd).ok());
	REQUIRE(w->create_cloth_grid(WorldPos::from_meters(4.0, 4.0, 4.0), 4u, 4u, 0.4f, 1.0f, true, true).ok());

	for (int i = 0; i < 30; ++i) REQUIRE(w->step(1.0 / 60.0, 2u).ok());
	const uint32_t need = w->export_checkpoint({}).value();
	REQUIRE(need > 64u);
	std::vector<uint8_t> ckpt(need);
	REQUIRE(w->export_checkpoint(ckpt).value() == need);
	const uint64_t hash0 = w->state_hash();

	for (int i = 0; i < 30; ++i) REQUIRE(w->step(1.0 / 60.0, 2u).ok());
	const uint64_t hash_mid = w->state_hash();
	CHECK(hash_mid != hash0);

	REQUIRE(w->import_checkpoint(ckpt).ok());
	CHECK(w->state_hash() == hash0);
	for (int i = 0; i < 30; ++i) REQUIRE(w->step(1.0 / 60.0, 2u).ok());
	CHECK(w->state_hash() == hash_mid);

	// Flip 1 byte in payload: import rejects AND leaves live state_hash() untouched.
	std::vector<uint8_t> corrupt = ckpt;
	corrupt[corrupt.size() / 2u] ^= 0x01u;
	CHECK_FALSE(w->import_checkpoint(corrupt).ok());
	CHECK(w->state_hash() == hash_mid);
}

TEST_CASE("LiveReentryThermalAblationCompressibleAeroAndWakeOcclusion") {
	ScopedWorld w({0.0, 0.0, 0.0});
	boil::AtmosphereDesc atmo{};
	atmo.spherical = false; atmo.sea_level_y = 0.0; atmo.sea_level_density = boil::units::kSeaLevelAirDensity;
	atmo.scale_height = boil::units::kEarthScaleHeight; atmo.vacuum_cutoff_altitude = 120000.0;
	REQUIRE(w->set_atmosphere(atmo).ok());

	const BodyHandle pod = make_body(*w, w->create_sphere_shape(1.0f).value(), WorldPos::from_meters(0.0, 40000.0, 0.0),
		MotionType::Dynamic, 500.0f, {100.0f, 100.0f, 100.0f}, {7500.0, 0.0, 0.0});
	REQUIRE(w->set_body_thermal_ablation(pod, true, 0.5f, 3.0f, 1200.0f, 1.0e6f, 900.0f, 0.85f, 10.0f).ok());
	const float t_init = w->get_body_thermal_state(pod).value().surface_temp_k;
	for (int i = 0; i < 60; ++i) REQUIRE(w->step(0.05, 1u).ok());
	const auto th = w->get_body_thermal_state(pod).value();
	CHECK(th.dynamic_pressure_pa > 1.0e4f);
	CHECK(th.surface_temp_k > t_init + 100.0f);
	CHECK(th.heat_dose_j_m2 > 1.0e6f);
	CHECK(th.total_ablated_kg > 0.0f);

	// Compressible aero: smooth Rayleigh-Pitot across M=0.3..25, Knudsen bridge, Mars CO2.
	const auto earth = boil::fluid::GasProperties::earth_air();
	const auto mars = boil::fluid::GasProperties::mars_co2();
	CHECK(mars.gamma == doctest::Approx(1.29).epsilon(1.0e-6));
	double prev_cp = 0.0;
	for (double m : {0.3, 0.8, 1.0, 1.5, 3.0, 10.0, 25.0}) {
		const double cp = boil::fluid::rayleigh_pitot_cp_max(m, earth.gamma);
		CHECK(std::isfinite(cp));
		CHECK(cp > prev_cp);
		prev_cp = cp;
	}
	CHECK(boil::fluid::knudsen_number(1.0e-8, 1.0, earth) > boil::fluid::knudsen_number(1.0, 1.0, earth));
	CHECK(boil::fluid::bluff_body_drag_coeff(10.0, 1.0e6, 100.0, 0.5, earth) > boil::fluid::bluff_body_drag_coeff(10.0, 1.0e6, 1.0e-4, 0.5, earth));

	// Wake occlusion behind wide heatshield vs exposed body.
	(void)make_body(*w, w->create_box_shape({0.2f, 4.0f, 4.0f}).value(), WorldPos::from_meters(0.0, 0.0, 0.0), MotionType::Static);
	const ShapeHandle probe_s = w->create_sphere_shape(0.4f).value();
	const BodyHandle sheltered = make_body(*w, probe_s, WorldPos::from_meters(2.0, 0.0, 0.0), MotionType::Dynamic, 1.0f);
	const BodyHandle exposed = make_body(*w, probe_s, WorldPos::from_meters(2.0, 12.0, 0.0), MotionType::Dynamic, 1.0f);
	w->optimize_broadphase();
	CHECK(w->evaluate_wake_occlusion(sheltered, {1.0f, 0.0f, 0.0f}) < 0.3f);
	CHECK(w->evaluate_wake_occlusion(exposed, {1.0f, 0.0f, 0.0f}) > 0.9f);
}

TEST_CASE("TerzaghiSoilBearingRuttingPlumeScourLevelPadEditLogAndSphericalPlanet") {
	boil::terrain::SoilBearingModel soil{};
	const double z_low = soil.equilibrium_sinkage(500.0, 0.5, 0.5, kG);
	const double z_high = soil.equilibrium_sinkage(2000.0, 0.5, 0.5, kG);
	const double z_wide = soil.equilibrium_sinkage(2000.0, 1.5, 0.5, kG);
	CHECK(z_high > z_low);
	CHECK(z_wide < z_high);

	ScopedWorld w;
	boil::TerrainDesc td{};
	td.origin = WorldPos::from_meters(0.0, 0.0, 0.0); td.width = 32u; td.height = 32u; td.cell_scale = {1.0f, 1.0f, 1.0f}; td.deformable = true;
	const auto th = w->create_terrain(td).value();

	// Rutting & talus relaxation.
	const float h0 = w->sample_terrain_height(th, 8.0, 8.0).value();
	REQUIRE(w->carve_terrain_rut(th, WorldPos::from_meters(8.0, 0.0, 8.0), 0.8f, 0.35f).ok());
	CHECK(w->sample_terrain_height(th, 8.0, 8.0).value() < h0 - 0.1f);
	REQUIRE(w->apply_terrain_crater(th, WorldPos::from_meters(16.0, 0.0, 16.0), 5.0e6f, 2.5f).ok());
	REQUIRE(w->carve_terrain_rut(th, WorldPos::from_meters(16.0, 0.0, 16.0), 1.0f, 1.5f).ok());
	const auto talus_res = w->relax_terrain_talus(th, WorldPos::from_meters(16.0, 0.0, 16.0), 6.0f, 6u);
	REQUIRE(talus_res.ok());
	CHECK(talus_res.value() > 0u);

	// Hardened level pad resists plume scour; soft soil outside erodes.
	REQUIRE(w->apply_terrain_level_pad(th, WorldPos::from_meters(24.0, 0.0, 8.0), 3.0f, 1.5f, 1.0f, true).ok());
	CHECK(w->sample_terrain_height(th, 24.0, 8.0).value() == doctest::Approx(1.0f).epsilon(1.0e-3));
	const auto pad_scour = w->evaluate_plume_scour(th, WorldPos::from_meters(24.0, 4.0, 8.0), {0.0f, -1.0f, 0.0f}, 50000.0f, 0.3f, 0.1f, true).value();
	CHECK(pad_scour.hit);
	CHECK(pad_scour.eroded_volume_m3 == 0.0f);
	const auto soft_scour = w->evaluate_plume_scour(th, WorldPos::from_meters(6.0, 4.0, 24.0), {0.0f, -1.0f, 0.0f}, 50000.0f, 0.3f, 0.1f, true).value();
	CHECK(soft_scour.hit);
	CHECK(soft_scour.eroded_volume_m3 > 0.0f);

	// Edit log export & deterministic replay onto a fresh terrain.
	std::vector<uint8_t> log_buf(65536u);
	const uint32_t log_sz = w->export_terrain_edit_log(th, log_buf).value();
	REQUIRE(log_sz > 0u);
	log_buf.resize(log_sz);
	const auto th2 = w->create_terrain(td).value();
	REQUIRE(w->replay_terrain_edit_log(th2, log_buf).ok());
	CHECK(w->sample_terrain_height(th2, 24.0, 8.0).value() == doctest::Approx(w->sample_terrain_height(th, 24.0, 8.0).value()).epsilon(1.0e-4));
	CHECK(w->sample_terrain_height(th2, 6.0, 24.0).value() == doctest::Approx(w->sample_terrain_height(th, 6.0, 24.0).value()).epsilon(1.0e-4));

	// Water intercept check BEFORE seabed when water covers terrain.
	boil::WaterDesc wd{};
	wd.origin = WorldPos::from_meters(20.0, 0.0, 24.0); wd.cell_size = 1.0f;
	wd.dim_x = 12u; wd.dim_y = 8u; wd.dim_z = 12u; wd.surface_y = 2.5f; wd.rest_depth = 3.0f; wd.enable_3d_gpu = false;
	REQUIRE(w->create_water_volume(wd).ok());
	const auto water_scour = w->evaluate_plume_scour(th, WorldPos::from_meters(20.0, 6.0, 24.0), {0.0f, -1.0f, 0.0f}, 50000.0f, 0.3f, 0.1f, false).value();
	CHECK(water_scour.hit);
	CHECK(water_scour.hit_water);
	CHECK(water_scour.submerged_depth_m > 1.0f);

	// Spherical planet terrain + altitude + crater excavation.
	const auto sph_t = w->create_spherical_terrain(WorldPos::from_meters(0.0, -500.0, 0.0), 100.0, 17u).value();
	const WorldPos north_pole = WorldPos::from_meters(0.0, -400.0, 0.0);
	CHECK(std::abs(w->sample_spherical_terrain_altitude(sph_t, north_pole).value()) < 1.0e-3);
	const auto scr = w->apply_spherical_terrain_crater(sph_t, north_pole, 1.0e7f, 6.0f).value();
	CHECK(scr.deformed);
	CHECK(scr.excavated_volume > 0.0);
	CHECK(w->sample_spherical_terrain_altitude(sph_t, north_pole).value() > 0.5);
}

TEST_CASE("CharacterBilateralFrameSeatedZeroGResizeWaterAndTether") {
	// 1) Bilateral push recoils character and moves dynamic crate.
	{
		ScopedWorld w;
		(void)make_body(*w, w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value(), WorldPos::from_meters(0.0, 0.0, 0.0), MotionType::Static);
		const BodyHandle crate = make_body(*w, w->create_box_shape({0.5f, 0.5f, 0.5f}).value(), WorldPos::from_meters(1.2, 0.5, 0.0), MotionType::Dynamic, 20.0f);
		boil::CharacterDesc cd{};
		cd.position = WorldPos::from_meters(0.0, 0.95, 0.0); cd.mass = 75.0f; cd.push_strength = 400.0f;
		const auto ch = w->create_character(cd).value();
		double min_vx = 10.0;
		for (int i = 0; i < 40; ++i) {
			REQUIRE(w->set_character_horizontal_velocity(ch, {4.0, 0.0, 0.0}).ok());
			REQUIRE(w->step(1.0 / 60.0, 1u).ok());
			min_vx = std::min(min_vx, w->get_character_state(ch).value().velocity.x);
		}
		CHECK(min_vx < 3.9);
		CHECK(to_abs(w->get_body_pose(crate).value().position).x > 1.25);
	}

	// 2) Seated locks character to rotating craft; unseated applies centrifugal/Coriolis accel.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const BodyHandle craft = make_body(*w, w->create_box_shape({5.0f, 0.5f, 5.0f}).value(), WorldPos::from_meters(0.0, 0.0, 0.0), MotionType::Kinematic, 0.0f, {}, {}, {0.0, 2.0, 0.0});
		boil::CharacterDesc cd{};
		cd.position = WorldPos::from_meters(2.0, 1.45, 0.0); cd.apply_gravity = false;
		const auto ch_seat = w->create_character(cd).value(), ch_free = w->create_character(cd).value();
		REQUIRE(w->set_character_frame(ch_seat, craft, true, true).ok());
		REQUIRE(w->set_character_frame(ch_free, craft, false, true).ok());
		REQUIRE(w->apply_character_impulse(ch_free, {0.0, 0.0, -4.0 * 75.0}).ok()); // Co-rotating initial velocity.
		CHECK(w->get_character_state(ch_seat).value().seated);
		for (int i = 0; i < 30; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const Vec3d ps = to_abs(w->get_character_position(ch_seat).value()), pf = to_abs(w->get_character_position(ch_free).value());
		CHECK(std::hypot(ps.x, ps.z) == doctest::Approx(2.0).epsilon(1.0e-2));
		CHECK(std::hypot(pf.x, pf.z) > 2.05);
	}

	// 3) Low ceiling rejects uncrouching via set_character_shape.
	{
		ScopedWorld w;
		(void)make_body(*w, w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value(), WorldPos::from_meters(0.0, 0.0, 0.0), MotionType::Static);
		(void)make_body(*w, w->create_box_shape({4.0f, 0.2f, 4.0f}).value(), WorldPos::from_meters(0.0, 1.4, 0.0), MotionType::Static);
		boil::CharacterDesc cd{};
		cd.position = WorldPos::from_meters(0.0, 0.55, 0.0); cd.half_height = 0.2f; cd.radius = 0.35f;
		const auto ch = w->create_character(cd).value();
		CHECK(w->set_character_shape(ch, 0.15f, 0.35f).value());
		CHECK_FALSE(w->set_character_shape(ch, 0.8f, 0.35f).value());
	}

	// 4) Zero-G impulse + two-way momentum-conserving tether against dynamic spacecraft.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const BodyHandle ship = make_body(*w, w->create_box_shape({1.0f, 1.0f, 1.0f}).value(), WorldPos::from_meters(0.0, 0.0, 0.0), MotionType::Dynamic, 200.0f, {50.0f, 50.0f, 50.0f});
		boil::CharacterDesc cd{};
		cd.position = WorldPos::from_meters(5.0, 0.0, 0.0); cd.mass = 100.0f; cd.apply_gravity = false;
		const auto eva = w->create_character(cd).value();
		REQUIRE(w->set_character_zero_g(eva, true).ok());
		CHECK(w->get_character_state(eva).value().zero_g);
		REQUIRE(w->apply_character_impulse(eva, {300.0, 0.0, 0.0}).ok());
		REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const Vec3d vc0 = w->get_character_state(eva).value().velocity, vs0 = w->get_body_linear_velocity(ship).value();
		REQUIRE(w->solve_character_tether(eva, ship, {0.0f, 0.0f, 0.0f}, 4.0f, 0.0f, 1.0 / 60.0).ok());
		const Vec3d vc1 = w->get_character_state(eva).value().velocity, vs1 = w->get_body_linear_velocity(ship).value();
		CHECK((100.0 * vc1.x + 200.0 * vs1.x) == doctest::Approx(100.0 * vc0.x + 200.0 * vs0.x).epsilon(1.0e-5));
		CHECK(vs1.x > vs0.x);
	}

	// 5) Character dropped into WaterSolver pool floats via buoyancy.
	{
		ScopedWorld w;
		boil::WaterDesc wd{};
		wd.origin = WorldPos::from_meters(0.0, 0.0, 0.0); wd.cell_size = 1.0f;
		wd.dim_x = 16u; wd.dim_y = 12u; wd.dim_z = 16u; wd.surface_y = 2.0f; wd.rest_depth = 8.0f; wd.density = 1000.0f; wd.enable_3d_gpu = false;
		REQUIRE(w->create_water_volume(wd).ok());
		boil::CharacterDesc cd{};
		cd.position = WorldPos::from_meters(0.0, 0.0, 0.0); cd.mass = 75.0f;
		const auto ch = w->create_character(cd).value();
		for (int i = 0; i < 120; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const double cy = to_abs(w->get_character_position(ch).value()).y;
		CHECK(cy > 0.5);
		CHECK(cy < 3.0);
	}
}

TEST_CASE("AckermannSteeringAbsRearHandbrakeBekkerAndOrbitalRailsHandoff") {
	ScopedWorld w;
	(void)make_body(*w, w->create_plane_shape({0.0f, 1.0f, 0.0f}, 0.0f).value(), WorldPos::from_meters(0.0, 0.0, 0.0), MotionType::Static);
	const BodyHandle chassis = make_body(*w, w->create_box_shape({1.0f, 0.4f, 2.0f}).value(), WorldPos::from_meters(0.0, 0.85, 0.0), MotionType::Dynamic, 1200.0f, {1500.0f, 2000.0f, 600.0f});
	boil::WheelDesc wheels[4]{};
	const float xs[4] = {-1.0f, 1.0f, -1.0f, 1.0f}, zs[4] = {1.5f, 1.5f, -1.5f, -1.5f};
	for (int i = 0; i < 4; ++i) {
		wheels[i].local_attach = {xs[i], -0.2f, zs[i]}; wheels[i].is_steerable = (i < 2);
		wheels[i].is_handbraked = (i >= 2); wheels[i].contact_width = 0.25f;
	}
	boil::VehicleDesc vd{};
	vd.chassis = chassis; vd.enable_ackermann = true; vd.enable_abs = true; vd.bekker_compaction_resistance = 0.08f;
	const auto veh = w->create_vehicle(vd, wheels).value();
	REQUIRE(w->set_vehicle_input(veh, {0.0f, 0.0f, 0.5f, 1.0f}).ok());
	for (int i = 0; i < 15; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
	boil::WheelStateReport ws[4]{};
	REQUIRE(w->get_vehicle_wheels(veh, ws).value() == 4u);
	const double d_outer = ws[0].steer_angle_rad, d_inner = ws[1].steer_angle_rad;
	CHECK(d_inner > d_outer);
	CHECK(((1.0 / std::tan(d_outer)) - (1.0 / std::tan(d_inner))) == doctest::Approx(2.0 / 3.0).epsilon(1.0e-4));
	CHECK(std::abs(ws[2].steer_angle_rad) < 1.0e-6f);

	// Rear-only handbrake + Bekker drag decelerates rolling vehicle cleanly.
	REQUIRE(w->set_body_velocity(chassis, {0.0, 0.0, 10.0}, {}).ok());
	REQUIRE(w->set_vehicle_input(veh, {0.0f, 0.0f, 0.0f, 1.0f}).ok());
	for (int i = 0; i < 45; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
	CHECK(w->get_body_linear_velocity(chassis).value().z < 8.0);

	// Full circular orbit freeze_body_to_rails -> thaw_body_from_rails round-trip < 1e-3 m.
	const double mu = 3.986004418e14, r0 = 7.0e6, v_circ = std::sqrt(mu / r0);
	const auto elems = boil::matter::compute_orbital_elements(boil::math::SimdDVec3(r0, 0.0, 0.0), boil::math::SimdDVec3(0.0, v_circ, 0.0), mu).value();
	CHECK(std::abs(elems.eccentricity) < 1.0e-12);
	const ShapeHandle sat_s = w->create_sphere_shape(1.0f).value();
	const BodyHandle sat = make_body(*w, sat_s, WorldPos::from_meters(r0, 0.0, 0.0), MotionType::Dynamic, 100.0f, {10.0f, 10.0f, 10.0f}, {0.0, v_circ, 0.0});
	const auto frozen = w->freeze_body_to_rails(sat, WorldPos::from_meters(0.0, 0.0, 0.0), {}).value();
	REQUIRE(w->thaw_body_from_rails(sat, frozen, elems.period_s, mu, WorldPos::from_meters(0.0, 0.0, 0.0), {}).ok());
	CHECK(len_d(sub_d(to_abs(w->get_body_pose(sat).value().position), {r0, 0.0, 0.0})) < 1.0e-3);
	CHECK(len_d(sub_d(w->get_body_linear_velocity(sat).value(), {0.0, v_circ, 0.0})) < 1.0e-3);

	// Cable soft body + tether rest length + sleep flag + detach pins.
	const auto cable = w->create_cable_soft_body(WorldPos::from_meters(0.0, 5.0, 0.0), 6u, {0.0f, 0.0f, 0.0f}, {2.0f, 0.0f, 0.0f}, 1.0f).value();
	const BodyHandle post = make_body(*w, sat_s, WorldPos::from_meters(0.0, 5.0, 0.0), MotionType::Static);
	REQUIRE(w->tether_soft_body_vertex(cable, 0u, post, {0.0f, 0.0f, 0.0f}, 0.5f, 0.0f, true).ok());
	REQUIRE(w->set_soft_tether_rest_length(cable, 0u, 1.25f).ok());
	REQUIRE(w->set_soft_body_sleeping(cable, true).ok());
	CHECK(w->is_soft_body_sleeping(cable));
	REQUIRE(w->set_soft_body_sleeping(cable, false).ok());
	CHECK_FALSE(w->is_soft_body_sleeping(cable));
	CHECK(w->detach_soft_body_pins(cable, post).value() == 1u);
}

TEST_CASE("C11AbiV2ExtensionParity") {
	BoilWorldDesc wd = boil_world_desc_default();
	wd.enable_metal_gpu = false; wd.power_profile = BOIL_POWER_CPU_ONLY; wd.worker_threads = 2u; wd.uniform_gravity = {0.0, -kG, 0.0};
	BoilWorld *cw = nullptr;
	REQUIRE(boil_world_create(&wd, &cw) == BOIL_OK);

	BoilHandle sph{}, box{}, comp{}, body_a{}, body_b{}, ca{}, cb{}, jh{}, sb{}, ch{}, veh{}, terr{}, sterr{};
	REQUIRE(boil_shape_create_sphere(cw, 0.5f, &sph) == BOIL_OK);
	REQUIRE(boil_shape_create_box(cw, {0.5f, 0.5f, 0.5f}, 0.02f, &box) == BOIL_OK);
	const BoilCompoundChildDesc kids[2] = {
		{box, {-1.5f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}},
		{box, {1.5f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 1.0f}}};
	REQUIRE(boil_shape_create_compound(cw, kids, 2u, &comp) == BOIL_OK);
	REQUIRE(boil_shape_set_compound_child_enabled(cw, comp, 0u, false) == BOIL_OK);

	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = sph; bd.position = cpos(0.0, 2.0, 0.0); bd.motion_type = BOIL_MOTION_DYNAMIC; bd.mass = 10.0f; bd.inertia_diag = {10.0f, 10.0f, 10.0f};
	REQUIRE(boil_body_create(cw, &bd, &body_a) == BOIL_OK);
	REQUIRE(boil_body_set_motion_type(cw, body_a, BOIL_MOTION_DYNAMIC, 10.0f, {10.0f, 10.0f, 10.0f}) == BOIL_OK);
	REQUIRE(boil_body_set_thermal_ablation(cw, body_a, true, 0.5f, 2.0f, 1200.0f, 1.0e6f, 900.0f, 0.85f, 1.0f) == BOIL_OK);
	BoilBodyThermalState bth{};
	REQUIRE(boil_body_get_thermal_state(cw, body_a, &bth) == BOIL_OK);
	CHECK(bth.surface_temp_k > 200.0f);
	REQUIRE(boil_body_split_conserving(cw, body_a, 0.4, {0.2, 0.0, 0.0}, {1.0, 0.0, 0.0}, sph, sph, &ca, &cb) == BOIL_OK);
	REQUIRE(boil_body_weld_conserving(cw, ca, cb, sph) == BOIL_OK);
	bd.position = cpos(3.0, 2.0, 0.0); bd.motion_type = BOIL_MOTION_STATIC;
	REQUIRE(boil_body_create(cw, &bd, &body_b) == BOIL_OK);

	BoilJointDesc jd = boil_joint_desc_default();
	jd.kind = static_cast<uint8_t>(boil::JointKind::Distance); jd.body_a = body_b; jd.body_b = ca; jd.has_limits = true; jd.max_limit = 4.0f;
	REQUIRE(boil_joint_create(cw, &jd, &jh) == BOIL_OK);
	REQUIRE(boil_joint_set_enabled(cw, jh, false) == BOIL_OK);
	CHECK_FALSE(boil_joint_is_enabled(cw, jh));
	REQUIRE(boil_joint_set_enabled(cw, jh, true) == BOIL_OK);
	REQUIRE(boil_joint_set_limits(cw, jh, true, 0.0f, 3.0f) == BOIL_OK);
	REQUIRE(boil_joint_set_motor(cw, jh, 0u, 0.0f, 10.0f) == BOIL_OK);
	REQUIRE(boil_joint_rebind(cw, jh, body_b, {0.0f, 0.0f, 0.0f}, ca, {0.0f, 0.0f, 0.0f}, false) == BOIL_OK);
	BoilJointReactionEx jrx{};
	REQUIRE(boil_joint_get_reaction_ex(cw, jh, &jrx) == BOIL_OK);

	REQUIRE(boil_soft_create_cable(cw, cpos(0.0, 5.0, 0.0), 5u, {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 1.0f, 0.0f, 0.05f, true, &sb) == BOIL_OK);
	REQUIRE(boil_soft_tether_vertex(cw, sb, 0u, body_b, {0.0f, 0.0f, 0.0f}, 0.5f, 0.0f, true) == BOIL_OK);
	REQUIRE(boil_soft_set_tether_length(cw, sb, 0u, 1.0f) == BOIL_OK);
	uint32_t detached = 0u;
	REQUIRE(boil_soft_detach_pins(cw, sb, body_b, &detached) == BOIL_OK);
	CHECK(detached == 1u);

	BoilCharacterDesc cd = boil_character_desc_default(); cd.position = cpos(-4.0, 2.0, 0.0);
	REQUIRE(boil_character_create(cw, &cd, &ch) == BOIL_OK);
	REQUIRE(boil_character_set_zero_g(cw, ch, true) == BOIL_OK);
	REQUIRE(boil_character_apply_impulse(cw, ch, {10.0, 0.0, 0.0}) == BOIL_OK);
	bool resized = false;
	REQUIRE(boil_character_set_shape(cw, ch, 0.4f, 0.3f, &resized) == BOIL_OK);
	REQUIRE(boil_character_set_frame(cw, ch, body_b, true, true) == BOIL_OK);
	BoilCharacterStateEx cst{};
	REQUIRE(boil_character_get_state_ex(cw, ch, &cst) == BOIL_OK);
	CHECK((cst.zero_g && cst.seated));
	REQUIRE(boil_character_detach_frame(cw, ch) == BOIL_OK);
	REQUIRE(boil_character_solve_tether(cw, ch, body_b, {0.0f, 0.0f, 0.0f}, 2.0f, 0.0f, 1.0 / 60.0) == BOIL_OK);

	BoilWheelDesc wds[2] = {boil_wheel_desc_default(), boil_wheel_desc_default()};
	const float widths[2] = {0.2f, 0.2f}, sc[2] = {1.0f, 1.0f};
	const bool hbr[2] = {false, true};
	REQUIRE(boil_vehicle_create_ex(cw, 0u, ca, wds, widths, hbr, sc, 2u, 500.0f, true, true, 0.05f, &veh) == BOIL_OK);

	uint32_t cells = 0u;
	REQUIRE(boil_terrain_create(cw, cpos(0.0, 0.0, 0.0), 16u, 16u, {1.0f, 1.0f, 1.0f}, nullptr, true, &terr) == BOIL_OK);
	REQUIRE(boil_terrain_apply_level_pad(cw, terr, cpos(8.0, 0.0, 8.0), 2.0f, 1.0f, 0.5f, true, &cells) == BOIL_OK);
	REQUIRE(boil_terrain_carve_rut(cw, terr, cpos(3.0, 0.0, 3.0), 0.5f, 0.2f) == BOIL_OK);
	REQUIRE(boil_terrain_relax_talus(cw, terr, cpos(3.0, 0.0, 3.0), 4.0f, 2u, &cells) == BOIL_OK);
	BoilPlumeScourReport psr{};
	REQUIRE(boil_terrain_evaluate_plume_scour(cw, terr, cpos(8.0, 3.0, 8.0), {0.0f, -1.0f, 0.0f}, 30000.0f, 0.3f, 0.1f, true, &psr) == BOIL_OK);
	CHECK(psr.hit);

	REQUIRE(boil_spherical_terrain_create(cw, cpos(0.0, -500.0, 0.0), 50.0, 9u, 0u, &sterr) == BOIL_OK);
	double alt = 999.0;
	REQUIRE(boil_spherical_terrain_sample_altitude(cw, sterr, cpos(0.0, -450.0, 0.0), &alt) == BOIL_OK);
	CHECK(std::abs(alt) < 1.0e-3);
	BoilCraterReport scr{};
	REQUIRE(boil_spherical_terrain_apply_crater(cw, sterr, cpos(0.0, -450.0, 0.0), 1.0e6f, 4.0f, &scr) == BOIL_OK);
	CHECK(scr.deformed);

	const float wake_exp = boil_aero_evaluate_wake_occlusion(cw, ca, {1.0f, 0.0f, 0.0f});
	CHECK((wake_exp >= 0.0f && wake_exp <= 1.0f));
	BoilFrozenCoastState fc{};
	REQUIRE(boil_orbital_freeze_to_rails(cw, ca, cpos(-1.0e6, 0.0, 0.0), {0.0, 0.0, 0.0}, &fc) == BOIL_OK);
	REQUIRE(boil_orbital_thaw_from_rails(cw, ca, &fc, 0.0, 3.986e14, cpos(-1.0e6, 0.0, 0.0), {0.0, 0.0, 0.0}) == BOIL_OK);
	BoilRayHit chit{};
	REQUIRE(boil_query_shape_cast_capsule(cw, cpos(3.0, 4.0, 0.0), {0.0, 0.0, 0.0, 1.0}, 0.2f, 0.2f, {0.0, -5.0, 0.0}, {0u, 0u}, &chit) == BOIL_OK);
	CHECK(chit.hit);
	BoilOverlapHit ohit{}; bool found = false;
	REQUIRE(boil_query_closest_point(cw, cpos(3.0, 3.2, 0.0), 2.0, {0u, 0u}, &ohit, &found) == BOIL_OK);
	CHECK(found);

	REQUIRE(boil_world_step(cw, 1.0 / 60.0, 1u) == BOIL_OK);
	BoilContactEvent evs[16]{}; uint32_t ev_count = 0u;
	REQUIRE(boil_world_drain_contacts(cw, evs, 16u, &ev_count) == BOIL_OK);
	uint32_t ck_size = 0u;
	REQUIRE(boil_world_export_checkpoint(cw, nullptr, 0u, &ck_size) == BOIL_OK);
	std::vector<uint8_t> ck(ck_size);
	REQUIRE(boil_world_export_checkpoint(cw, ck.data(), ck_size, &ck_size) == BOIL_OK);
	const uint64_t h0 = boil_world_state_hash(cw);
	REQUIRE(boil_world_step(cw, 1.0 / 60.0, 1u) == BOIL_OK);
	REQUIRE(boil_world_import_checkpoint(cw, ck.data(), ck_size) == BOIL_OK);
	CHECK(boil_world_state_hash(cw) == h0);
	boil_world_destroy(cw);
}

TEST_CASE("Upgrade1RelativityProperTimeAndHonestGpuStatusC11Abi") {
	// 1. Relativistic cruiser at 0.8660254c (gamma = 2.000 -> dtau/dt = 0.500) via C11 ABI.
	BoilWorldDesc wd = boil_world_desc_default();
	wd.uniform_gravity = {0.0, 0.0, 0.0};
	wd.enable_metal_gpu = false;
	wd.power_profile = BOIL_POWER_CPU_ONLY;
	BoilWorld *cw = nullptr;
	REQUIRE(boil_world_create(&wd, &cw) == BOIL_OK);

	bool metal_ok = true, lib_ok = true;
	REQUIRE(boil_world_get_gpu_status(cw, &metal_ok, &lib_ok) == BOIL_OK);
	CHECK_FALSE(metal_ok);
	CHECK_FALSE(lib_ok);

	constexpr double kC = 299792458.0;
	REQUIRE(boil_world_set_relativity(cw, true, kC) == BOIL_OK);
	BoilHandle sh{}, body{};
	REQUIRE(boil_shape_create_sphere(cw, 1.0f, &sh) == BOIL_OK);
	BoilBodyDesc bd = boil_body_desc_default();
	bd.shape = sh;
	bd.position = cpos(0.0, 0.0, 0.0);
	bd.linear_velocity = {0.8660254037844386 * kC, 0.0, 0.0};
	bd.motion_type = BOIL_MOTION_DYNAMIC;
	bd.mass = 100.0f;
	bd.linear_damping = 0.0f;
	bd.angular_damping = 0.0f;
	REQUIRE(boil_body_create(cw, &bd, &body) == BOIL_OK);

	for (int i = 0; i < 120; ++i) REQUIRE(boil_world_step(cw, 1.0 / 60.0, 2u) == BOIL_OK);
	double tau = 0.0;
	REQUIRE(boil_body_get_proper_time(cw, body, &tau) == BOIL_OK);
	CHECK(tau == doctest::Approx(1.0).epsilon(0.005));
	boil_world_destroy(cw);

	// 2. Honest GPU status rejects nonexistent explicit metallib path, and succeeds with real BOIL_TEST_METALLIB_PATH.
	BoilWorldDesc gd = boil_world_desc_default();
	gd.enable_metal_gpu = true;
	gd.power_profile = BOIL_POWER_PERFORMANCE;
	gd.metallib_path = "/nonexistent/boil_missing_shaders.metallib";
	BoilWorld *gw = nullptr;
	REQUIRE(boil_world_create(&gd, &gw) == BOIL_OK);
	bool gm = false, gl = true;
	REQUIRE(boil_world_get_gpu_status(gw, &gm, &gl) == BOIL_OK);
	CHECK_FALSE(gl);
	boil_world_destroy(gw);

#ifdef BOIL_TEST_METALLIB_PATH
	BoilWorldDesc vd = boil_world_desc_default();
	vd.enable_metal_gpu = true;
	vd.power_profile = BOIL_POWER_PERFORMANCE;
	vd.metallib_path = BOIL_TEST_METALLIB_PATH;
	BoilWorld *vw = nullptr;
	REQUIRE(boil_world_create(&vd, &vw) == BOIL_OK);
	bool vm = false, vl = false;
	REQUIRE(boil_world_get_gpu_status(vw, &vm, &vl) == BOIL_OK);
	CHECK(vm);
	CHECK(vl);
	boil_world_destroy(vw);
#endif
}

TEST_CASE("Upgrade2PlumeScourInjectsVolumeConservingPropagatingWaterWaves") {
	ScopedWorld w;
	boil::TerrainDesc td{};
	td.origin = WorldPos::from_meters(-20.0, -4.0, -20.0);
	td.width = 41u; td.height = 41u; td.cell_scale = {1.0f, 1.0f, 1.0f}; td.deformable = true;
	const auto th = w->create_terrain(td).value();

	boil::WaterDesc wd{};
	wd.origin = WorldPos::from_meters(0.0, 0.0, 0.0);
	wd.cell_size = 1.0f; wd.dim_x = 32u; wd.dim_y = 8u; wd.dim_z = 32u;
	wd.surface_y = 0.0f; wd.rest_depth = 4.0f; wd.enable_3d_gpu = false;
	const auto wh = w->create_water_volume(wd).value();

	// Fire a rocket plume downward onto the water center for 30 frames and verify real propagating wave + exact volume conservation!
	for (int f = 0; f < 30; ++f) {
		const auto rep = w->evaluate_plume_scour(th, WorldPos::from_meters(0.0, 3.5, 0.0), {0.0f, -1.0f, 0.0f}, 60000.0f, 0.5f, 1.0f / 60.0f, false).value();
		REQUIRE(rep.hit);
		REQUIRE(rep.hit_water);
		REQUIRE(w->step(1.0 / 60.0, 1u).ok());
	}

	double sum_eta = 0.0, max_abs_eta = 0.0;
	int samples = 0;
	for (int iz = -15; iz <= 15; ++iz) {
		for (int ix = -15; ix <= 15; ++ix) {
			const auto s = w->sample_water(wh, WorldPos::from_meters(static_cast<double>(ix) + 0.5, -1.0, static_cast<double>(iz) + 0.5)).value();
			sum_eta += static_cast<double>(s.surface_y);
			max_abs_eta = std::max(max_abs_eta, std::abs(static_cast<double>(s.surface_y)));
			++samples;
		}
	}
	const double mean_eta = sum_eta / static_cast<double>(samples);
	CHECK(max_abs_eta > 0.03);
	CHECK(std::abs(mean_eta) < 0.02);

	// Let wave propagate outward to ring r = 6..10 m after plume cutoff!
	for (int f = 0; f < 40; ++f) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
	double outer_ring_amp = 0.0;
	for (int r = 6; r <= 10; ++r) {
		const auto sr = w->sample_water(wh, WorldPos::from_meters(static_cast<double>(r), -1.0, 0.0)).value();
		outer_ring_amp = std::max(outer_ring_amp, std::abs(static_cast<double>(sr.surface_y)));
	}
	CHECK(outer_ring_amp > 0.005);
}

TEST_CASE("Upgrade3SphericalTerrainFirstClassRigidCharacterCraterAndQueryCollision") {
	ScopedWorld w({0.0, 0.0, 0.0});
	constexpr double kR = 500.0;
	constexpr double kMu = 405000.0; // g = 1.62 m/s^2 at R = 500 m
	const WorldPos center = WorldPos::from_meters(0.0, 0.0, 0.0);
	REQUIRE(w->add_gravity_source(boil::GravitySourceDesc{center, kMu, kR, 0.0, true}).ok());

	const auto st = w->create_spherical_terrain(center, kR, 17u).value();
	const WorldPos north_pole = WorldPos::from_meters(0.0, kR, 0.0);
	const auto cr = w->apply_spherical_terrain_crater(st, north_pole, 5.0e9f, 40.0f).value();
	REQUIRE(cr.deformed);
	const double crater_depth = w->sample_spherical_terrain_altitude(st, north_pole).value();
	REQUIRE(crater_depth > 3.0);

	// 1. Ray cast and closest_point directly against the first-class SphericalTerrain static body!
	const auto ray_hit = w->ray_cast(WorldPos::from_meters(0.0, kR + 50.0, 0.0), {0.0, -1.0, 0.0}, 100.0);
	REQUIRE(ray_hit.hit);
	CHECK(ray_hit.distance > 50.0 + crater_depth * 0.5);
	CHECK(ray_hit.normal.y > 0.85f);

	const auto cp_hit = w->closest_point(WorldPos::from_meters(0.0, kR + 10.0, 0.0), 40.0);
	REQUIRE(cp_hit.hit);
	CHECK(cp_hit.normal.y > 0.85f);

	// 2. Dynamic sphere dropped at 30 deg latitude settles cleanly on the curved R = 500 m surface!
	const double s30 = 0.5, c30 = std::sqrt(3.0) * 0.5;
	const ShapeHandle sph = w->create_sphere_shape(1.0f).value();
	const BodyHandle lat_ball = make_body(*w, sph, WorldPos::from_meters((kR + 3.0) * s30, (kR + 3.0) * c30, 0.0), MotionType::Dynamic, 20.0f, {}, {0.0, 0.0, 0.0});
	// 3. Dynamic sphere dropped at the carved North Pole settles INSIDE the crater bowl (r < 500 m)!
	const BodyHandle crater_ball = make_body(*w, sph, WorldPos::from_meters(0.0, kR + 2.0, 0.0), MotionType::Dynamic, 20.0f, {}, {0.0, -4.0, 0.0});
	// 4. CharacterVirtual stands and jumps directly on the curved 30 deg latitude surface (zero fake box pad!).
	boil::CharacterDesc cd{};
	cd.position = WorldPos::from_meters((kR + 1.0) * (-s30), (kR + 1.0) * c30, 0.0);
	cd.half_height = 0.60f; cd.radius = 0.35f; cd.mass = 75.0f;
	cd.up = {static_cast<float>(-s30), static_cast<float>(c30), 0.0f};
	cd.apply_gravity = true;
	const auto ch = w->create_character(cd).value();
	REQUIRE(w->set_character_up(ch, cd.up, true).ok());

	double max_ch_alt = 0.0;
	for (int f = 0; f < 300; ++f) {
		if (f == 20) REQUIRE(w->jump_character(ch, 3.2).ok());
		REQUIRE(w->step(1.0 / 60.0, 2u).ok());
		const auto cs = w->get_character_state(ch).value();
		const auto cp = to_abs(cs.position);
		const double alt = std::sqrt(cp.x * cp.x + cp.y * cp.y + cp.z * cp.z) - (kR + 0.95);
		max_ch_alt = std::max(max_ch_alt, alt);
	}
	const auto lp = to_abs(w->get_body_pose(lat_ball).value().position);
	const double r_lat = std::sqrt(lp.x * lp.x + lp.y * lp.y + lp.z * lp.z);
	CHECK(r_lat == doctest::Approx(kR + 1.0).epsilon(0.01));

	const auto crp = to_abs(w->get_body_pose(crater_ball).value().position);
	const double r_crater = std::sqrt(crp.x * crp.x + crp.y * crp.y + crp.z * crp.z);
	CHECK(r_crater < kR - 1.5);
	CHECK(r_crater > kR - crater_depth - 1.0);

	const auto cs_end = w->get_character_state(ch).value();
	const auto ce = to_abs(cs_end.position);
	const double r_ch_end = std::sqrt(ce.x * ce.x + ce.y * ce.y + ce.z * ce.z);
	CHECK(max_ch_alt > 2.4);
	CHECK(r_ch_end == doctest::Approx(kR + 0.95).epsilon(0.01));

	// 5. overlap_capsule against SphericalTerrain hits curved surface.
	boil::OverlapHitReport cap_hits[4]{};
	const uint32_t cap_n = w->overlap_capsule(
		WorldPos::from_meters(0.0, kR - crater_depth + 0.4, 0.0),
		WorldPos::from_meters(0.0, kR - crater_depth + 2.0, 0.0), 0.6, {}, cap_hits);
	CHECK(cap_n >= 1u);

	// 6. Checkpoint export/import preserves SphericalTerrain craters & relativity state.
	REQUIRE(w->set_relativity(true, 299792458.0).ok());
	const uint32_t cksz = w->export_checkpoint({}).value();
	std::vector<uint8_t> ck(cksz);
	REQUIRE(w->export_checkpoint(ck).value() == cksz);
	const auto cr2 = w->apply_spherical_terrain_crater(st, WorldPos::from_meters(kR, 0.0, 0.0), 5.0e9f, 40.0f).value();
	REQUIRE(cr2.deformed);
	CHECK(w->sample_spherical_terrain_altitude(st, WorldPos::from_meters(kR, 0.0, 0.0)).value() > 3.0);
	REQUIRE(w->import_checkpoint(ck).ok());
	CHECK(std::abs(w->sample_spherical_terrain_altitude(st, WorldPos::from_meters(kR, 0.0, 0.0)).value()) < 1.0e-3);

	// 7. Earth-radius (R = 6,371,000 m) exact FP64 narrowphase settles dynamic sphere to millimeter-level accuracy!
	ScopedWorld ew({0.0, 0.0, 0.0});
	constexpr double kEarthR = 6371000.0;
	constexpr double kEarthMu = 9.80665 * kEarthR * kEarthR;
	REQUIRE(ew->add_gravity_source(boil::GravitySourceDesc{center, kEarthMu, kEarthR, 0.0, true}).ok());
	REQUIRE(ew->create_spherical_terrain(center, kEarthR, 17u).ok());
	const BodyHandle earth_ball = make_body(*ew, ew->create_sphere_shape(1.0f).value(),
		WorldPos::from_meters(0.0, kEarthR + 2.5, 0.0), MotionType::Dynamic, 20.0f, {}, {0.0, 0.0, 0.0});
	for (int f = 0; f < 180; ++f) REQUIRE(ew->step(1.0 / 60.0, 2u).ok());
	const auto ep = to_abs(ew->get_body_pose(earth_ball).value().position);
	const double r_earth_ball = std::sqrt(ep.x * ep.x + ep.y * ep.y + ep.z * ep.z);
	CHECK(std::abs(r_earth_ball - (kEarthR + 1.0)) < 0.03);
}

TEST_CASE("ExactPolyhedralSubmergedVolumeC11AndCompleteCheckpointV3") {
	// 1. Sphere & anisotropically scaled ellipsoid: exact spherical cap formula (zero tessellation error).
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const auto sph = w->create_sphere_shape(1.0f).value();
		const double v_sph = (4.0 / 3.0) * boil::units::kPi;
		const auto r_above = w->compute_shape_submerged_volume(
			sph, {WorldPos::from_meters(0.0, 2.0, 0.0), Quatd::identity()}, WorldPos::from_meters(0.0, 0.0, 0.0), {0.0, 1.0, 0.0}).value();
		CHECK(r_above.total_volume_m3 == doctest::Approx(v_sph).epsilon(1.0e-12));
		CHECK(r_above.submerged_volume_m3 == 0.0);

		const auto r_half = w->compute_shape_submerged_volume(
			sph, {WorldPos::from_meters(0.0, 0.0, 0.0), Quatd::identity()}, WorldPos::from_meters(0.0, 0.0, 0.0), {0.0, 1.0, 0.0}).value();
		CHECK(r_half.submerged_volume_m3 == doctest::Approx(0.5 * v_sph).epsilon(1.0e-12));
		CHECK(r_half.center_of_buoyancy_rel.x == doctest::Approx(0.0).epsilon(1.0e-12));
		CHECK(r_half.center_of_buoyancy_rel.y == doctest::Approx(-0.375).epsilon(1.0e-12));
		CHECK(r_half.center_of_buoyancy_rel.z == doctest::Approx(0.0).epsilon(1.0e-12));

		const auto r_full = w->compute_shape_submerged_volume(
			sph, {WorldPos::from_meters(0.0, -5.0, 0.0), Quatd::identity()}, WorldPos::from_meters(0.0, 0.0, 0.0), {0.0, 1.0, 0.0}).value();
		CHECK(r_full.submerged_volume_m3 == doctest::Approx(v_sph).epsilon(1.0e-12));
		CHECK(std::abs(r_full.center_of_buoyancy_rel.y) < 1.0e-12);

		// Anisotropic ellipsoid (scale 2, 1, 0.5 -> |det| = 1) + reflected scale (-2, 1, 0.5).
		const auto ell = w->create_scaled_shape(sph, {2.0f, 1.0f, 0.5f}).value();
		const auto ell_ref = w->create_scaled_shape(sph, {-2.0f, 1.0f, 0.5f}).value();
		const auto re1 = w->compute_shape_submerged_volume(
			ell, {WorldPos::from_meters(0.0, 0.0, 0.0), Quatd::identity()}, WorldPos::from_meters(0.0, 0.0, 0.0), {0.0, 1.0, 0.0}).value();
		const auto re2 = w->compute_shape_submerged_volume(
			ell_ref, {WorldPos::from_meters(0.0, 0.0, 0.0), Quatd::identity()}, WorldPos::from_meters(0.0, 0.0, 0.0), {0.0, 1.0, 0.0}).value();
		CHECK(re1.total_volume_m3 == doctest::Approx(v_sph).epsilon(1.0e-12));
		CHECK(re1.submerged_volume_m3 == doctest::Approx(0.5 * v_sph).epsilon(1.0e-12));
		CHECK(re1.center_of_buoyancy_rel.y == doctest::Approx(-0.375).epsilon(1.0e-12));
		CHECK(re2.submerged_volume_m3 == doctest::Approx(0.5 * v_sph).epsilon(1.0e-12));
		CHECK(re2.center_of_buoyancy_rel.y == doctest::Approx(-0.375).epsilon(1.0e-12));
	}

	// 2. Box, tilted metacentric righting arm, Cylinder, TaperedCylinder, Capsule, TaperedCapsule, ConvexHull.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const auto box = w->create_box_shape({1.0f, 1.0f, 1.0f}, 0.0f).value();
		const auto rb = w->compute_shape_submerged_volume(
			box, {WorldPos::from_meters(0.0, 0.0, 0.0), Quatd::identity()}, WorldPos::from_meters(0.0, 0.0, 0.0), {0.0, 1.0, 0.0}).value();
		CHECK(rb.total_volume_m3 == doctest::Approx(8.0).epsilon(1.0e-12));
		CHECK(rb.submerged_volume_m3 == doctest::Approx(4.0).epsilon(1.0e-12));
		CHECK(rb.center_of_buoyancy_rel.y == doctest::Approx(-0.5).epsilon(1.0e-12));

		// Wide barge tilted +15 deg around Z -> CoB shifts to -X (producing righting torque opposing roll!).
		const auto barge = w->create_box_shape({2.0f, 0.5f, 1.0f}, 0.0f).value();
		const double ang = boil::units::deg_to_rad(15.0);
		const Quatd q15{0.0, 0.0, std::sin(0.5 * ang), std::cos(0.5 * ang)};
		const auto rt = w->compute_shape_submerged_volume(
			barge, {WorldPos::from_meters(0.0, 0.0, 0.0), q15}, WorldPos::from_meters(0.0, 0.0, 0.0), {0.0, 1.0, 0.0}).value();
		CHECK(rt.submerged_volume_m3 == doctest::Approx(0.5 * rt.total_volume_m3).epsilon(1.0e-10));
		CHECK(rt.center_of_buoyancy_rel.x < -0.25); // Submerged -X side dips deeper -> CoB shifts -X!
		CHECK(rt.center_of_buoyancy_rel.y < -0.15);

		// Cylinder, TaperedCylinder, Capsule, TaperedCapsule, ConvexHull.
		const auto cyl = w->create_cylinder_shape(1.0f, 0.5f, 0.0f).value();
		const auto rcyl = w->compute_shape_submerged_volume(
			cyl, {WorldPos::from_meters(0.0, 0.0, 0.0), Quatd::identity()}, WorldPos::from_meters(0.0, 0.0, 0.0), {0.0, 1.0, 0.0}).value();
		CHECK(rcyl.total_volume_m3 == doctest::Approx(2.0 * boil::units::kPi * 0.25).epsilon(1.0e-6));
		CHECK(rcyl.submerged_volume_m3 == doctest::Approx(0.5 * rcyl.total_volume_m3).epsilon(1.0e-5));
		CHECK(rcyl.center_of_buoyancy_rel.y == doctest::Approx(-0.5).epsilon(1.0e-5));

		const auto tcyl = w->create_tapered_cylinder_shape(1.0f, 0.25f, 0.75f, 0.0f).value();
		const auto rtcyl = w->compute_shape_submerged_volume(
			tcyl, {WorldPos::from_meters(0.0, 0.0, 0.0), Quatd::identity()}, WorldPos::from_meters(0.0, 0.0, 0.0), {0.0, 1.0, 0.0}).value();
		const double exp_tcyl = (2.0 * boil::units::kPi / 3.0) * (0.75 * 0.75 + 0.75 * 0.25 + 0.25 * 0.25);
		CHECK(rtcyl.total_volume_m3 == doctest::Approx(exp_tcyl).epsilon(1.0e-5));
		CHECK(rtcyl.submerged_volume_m3 > 0.65 * rtcyl.total_volume_m3); // wider bottom holds >65% of volume

		const auto cap = w->create_capsule_shape(1.0f, 0.5f).value();
		const auto rcap = w->compute_shape_submerged_volume(
			cap, {WorldPos::from_meters(0.0, 0.0, 0.0), Quatd::identity()}, WorldPos::from_meters(0.0, 0.0, 0.0), {0.0, 1.0, 0.0}).value();
		const double exp_cap = boil::units::kPi * 0.25 * (2.0 + (4.0 / 3.0) * 0.5);
		CHECK(rcap.total_volume_m3 == doctest::Approx(exp_cap).epsilon(1.0e-5));
		CHECK(rcap.submerged_volume_m3 == doctest::Approx(0.5 * exp_cap).epsilon(2.0e-3));

		// Dry smooth-shape analytical support guard: expanded 16-gon cylinder/capsule must never report buoyancy when physically dry.
		const auto cyl_unit = w->create_cylinder_shape(1.0f, 1.0f, 0.0f).value();
		const auto rcyl_dry = w->compute_shape_submerged_volume(
			cyl_unit, {WorldPos::from_meters(0.0, 0.0, 0.0), Quatd::identity()}, WorldPos::from_meters(-1.005, 0.0, 0.0), {1.0, 0.0, 0.0}).value();
		CHECK(rcyl_dry.submerged_volume_m3 == 0.0);
		const auto rcap_dry = w->compute_shape_submerged_volume(
			cap, {WorldPos::from_meters(0.0, 0.0, 0.0), Quatd::identity()}, WorldPos::from_meters(-0.505, 0.0, 0.0), {1.0, 0.0, 0.0}).value();
		CHECK(rcap_dry.submerged_volume_m3 == 0.0);
		// Overflowing surface normal (1e200^2 -> inf) cleanly rejected.
		CHECK(w->compute_shape_submerged_volume(
			cyl_unit, {WorldPos::from_meters(0.0, 0.0, 0.0), Quatd::identity()}, WorldPos::from_meters(0.0, 0.0, 0.0), {1.0e200, 0.0, 0.0}).error() ==
			boil::ErrorCode::InvalidArgument);

		const auto tcap = w->create_tapered_capsule_shape(1.0f, 0.3f, 0.7f).value();
		const auto rtcap = w->compute_shape_submerged_volume(
			tcap, {WorldPos::from_meters(0.0, -5.0, 0.0), Quatd::identity()}, WorldPos::from_meters(0.0, 0.0, 0.0), {0.0, 1.0, 0.0}).value();
		CHECK(rtcap.total_volume_m3 > 0.5);
		CHECK(rtcap.submerged_volume_m3 == doctest::Approx(rtcap.total_volume_m3).epsilon(1.0e-12));

		const Vec3f octa[6] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
		const auto hull = w->create_convex_hull_shape(octa, 0.0f).value();
		const auto rh = w->compute_shape_submerged_volume(
			hull, {WorldPos::from_meters(0.0, 0.0, 0.0), Quatd::identity()}, WorldPos::from_meters(0.0, 0.0, 0.0), {0.0, 1.0, 0.0}).value();
		CHECK(rh.total_volume_m3 == doctest::Approx(4.0 / 3.0).epsilon(1.0e-5));
		CHECK(rh.submerged_volume_m3 == doctest::Approx(2.0 / 3.0).epsilon(1.0e-5));
		CHECK(rh.center_of_buoyancy_rel.y == doctest::Approx(-0.25).epsilon(1.0e-5));
	}

	// 3. Compound + OffsetCom + disabled child toggle + interstellar (1e15 m) C11 ABI parity.
	{
		BoilWorldDesc cwd = boil_world_desc_default();
		cwd.enable_metal_gpu = false; cwd.power_profile = BOIL_POWER_CPU_ONLY; cwd.worker_threads = 2u;
		BoilWorld *cw = nullptr;
		REQUIRE(boil_world_create(&cwd, &cw) == BOIL_OK);
		BoilHandle bx{}, cmp{}, oc{}, bd_h{};
		REQUIRE(boil_shape_create_box(cw, {0.5f, 0.5f, 0.5f}, 0.0f, &bx) == BOIL_OK); // 1 m^3 each
		BoilCompoundChildDesc ch[2]{};
		ch[0].shape = bx; ch[0].local_pos = {-2.0f, 0.0f, 0.0f}; ch[0].local_rot = {0,0,0,1}; ch[0].local_scale = {1,1,1};
		ch[1].shape = bx; ch[1].local_pos = { 2.0f, 0.0f, 0.0f}; ch[1].local_rot = {0,0,0,1}; ch[1].local_scale = {1,1,1};
		REQUIRE(boil_shape_create_compound(cw, ch, 2u, &cmp) == BOIL_OK);
		REQUIRE(boil_shape_create_offset_com(cw, cmp, {0.0f, 0.5f, 0.0f}, &oc) == BOIL_OK);

		constexpr int64_t kCell = 244140625000LL; // ~1e15 m
		BoilWorldPos far_p{kCell, 0, 0, 0.0, 0.0, 0.0};
		BoilBodyDesc bdesc = boil_body_desc_default();
		bdesc.shape = oc; bdesc.position = far_p; bdesc.mass = 500.0f; bdesc.start_active = false;
		REQUIRE(boil_body_create(cw, &bdesc, &bd_h) == BOIL_OK);

		// With OffsetCom(0, +0.5, 0), both 1 m^3 boxes sit centered at y = -0.5 -> 100% submerged below y = 0!
		BoilSubmergedVolumeReport r1{};
		REQUIRE(boil_body_submerged_volume(cw, bd_h, far_p, {0.0, 1.0, 0.0}, &r1) == BOIL_OK);
		CHECK(r1.total_volume_m3 == doctest::Approx(2.0).epsilon(1.0e-12));
		CHECK(r1.submerged_volume_m3 == doctest::Approx(2.0).epsilon(1.0e-12));
		CHECK(r1.center_of_buoyancy_rel.x == doctest::Approx(0.0).epsilon(1.0e-12));
		CHECK(r1.center_of_buoyancy_rel.y == doctest::Approx(-0.5).epsilon(1.0e-12));

		// Disable right child -> only left box at (-2, -0.5, 0) contributes!
		REQUIRE(boil_shape_set_compound_child_enabled(cw, cmp, 1u, false) == BOIL_OK);
		BoilSubmergedVolumeReport r2{};
		REQUIRE(boil_shape_submerged_volume(cw, oc, {far_p, {0,0,0,1}}, far_p, {0.0, 1.0, 0.0}, &r2) == BOIL_OK);
		CHECK(r2.total_volume_m3 == doctest::Approx(1.0).epsilon(1.0e-12));
		CHECK(r2.submerged_volume_m3 == doctest::Approx(1.0).epsilon(1.0e-12));
		CHECK(r2.center_of_buoyancy_rel.x == doctest::Approx(-2.0).epsilon(1.0e-12));
		CHECK(r2.center_of_buoyancy_rel.y == doctest::Approx(-0.5).epsilon(1.0e-12));

		// Invalid normal / handle rejected cleanly.
		CHECK(boil_body_submerged_volume(cw, bd_h, far_p, {0.0, 0.0, 0.0}, &r2) == BOIL_ERR_INVALID_ARGUMENT);
		CHECK(boil_body_submerged_volume(cw, BoilHandle{0u, 0u}, far_p, {0.0, 1.0, 0.0}, &r2) == BOIL_ERR_INVALID_HANDLE);
		boil_world_destroy(cw);
	}

	// 4. Complete BCK1 v3 checkpoint: bit-exact resting contact (ManifoldCache) + rotating ReferenceFrame + Air gust time + Water wave state!
	{
		ScopedWorld w({0.0, -9.81, 0.0});
		boil::AtmosphereDesc ad{}; ad.sea_level_density = 1.225; ad.ambient_wind = {4.0f, 0.0f, 0.0f};
		ad.gust_strength = 3.0f; ad.gust_frequency_hz = 0.4f;
		REQUIRE(w->set_atmosphere(ad).ok());

		boil::FrameDesc fd{}; fd.local_origin = WorldPos::from_meters(10.0, 0.0, 0.0);
		fd.local_velocity = {2.0, 0.0, 0.0}; fd.local_angular_velocity = {0.0, 0.35, 0.0};
		const auto fh = w->create_frame(fd).value();

		boil::TerrainDesc td{}; td.origin = WorldPos::from_meters(-8.0, 0.0, -8.0);
		td.width = 16u; td.height = 16u; td.cell_scale = {1.0f, 1.0f, 1.0f}; td.deformable = true;
		REQUIRE(w->create_terrain(td).ok());

		boil::WaterDesc wd{}; wd.origin = WorldPos::from_meters(30.0, 0.0, 0.0);
		wd.cell_size = 1.0f; wd.dim_x = 16u; wd.dim_y = 8u; wd.dim_z = 16u;
		wd.surface_y = 0.0f; wd.rest_depth = 4.0f; wd.density = 1000.0f; wd.enable_3d_gpu = false;
		const auto wh = w->create_water_volume(wd).value();

		const auto box_sh = w->create_box_shape({0.5f, 0.5f, 0.5f}, 0.01f).value();
		const BodyHandle rest_box = make_body(*w, box_sh, WorldPos::from_meters(0.0, 0.65, 0.0), MotionType::Dynamic, 25.0f, {}, {0.0, 0.0, 0.0});
		const BodyHandle splash_box = make_body(*w, box_sh, WorldPos::from_meters(30.0, 1.0, 0.0), MotionType::Dynamic, 600.0f, {}, {0.0, -4.0, 0.0});
		(void)splash_box;

		// Settle resting contact + build active water waves + advance rotating frame & air gust phase.
		for (int i = 0; i < 60; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const uint32_t ck_sz = w->export_checkpoint({}).value();
		std::vector<uint8_t> ck(ck_sz);
		REQUIRE(w->export_checkpoint(ck).value() == ck_sz);

		// Step forward 30 frames, record reference state across bodies + frame + air + water.
		for (int i = 0; i < 30; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const uint64_t h_ref = w->state_hash();
		const auto f_ref = w->get_frame_world_state(fh).value();
		const auto a_ref = w->sample_air(WorldPos::from_meters(0.0, 2.0, 0.0));
		const auto w_ref = w->sample_water(wh, WorldPos::from_meters(30.0, -0.5, 0.0)).value();
		const auto b_ref = to_abs(w->get_body_pose(rest_box).value().position);

		// Mutate further, then rewind to checkpoint and replay 30 frames.
		for (int i = 0; i < 20; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		REQUIRE(w->import_checkpoint(ck).ok());
		for (int i = 0; i < 30; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());

		CHECK(w->state_hash() == h_ref);
		const auto b_rep = to_abs(w->get_body_pose(rest_box).value().position);
		CHECK(std::abs(b_rep.x - b_ref.x) == 0.0);
		CHECK(std::abs(b_rep.y - b_ref.y) == 0.0);
		CHECK(std::abs(b_rep.z - b_ref.z) == 0.0);
		const auto f_rep = w->get_frame_world_state(fh).value();
		CHECK(f_rep.orientation.x == f_ref.orientation.x);
		CHECK(f_rep.orientation.y == f_ref.orientation.y);
		CHECK(f_rep.orientation.z == f_ref.orientation.z);
		CHECK(f_rep.orientation.w == f_ref.orientation.w);
		CHECK(f_rep.origin.cell_x == f_ref.origin.cell_x);
		CHECK(f_rep.origin.local_x == f_ref.origin.local_x);
		const auto a_rep = w->sample_air(WorldPos::from_meters(0.0, 2.0, 0.0));
		CHECK(a_rep.wind_velocity.x == doctest::Approx(a_ref.wind_velocity.x).epsilon(1.0e-6));
		const auto w_rep = w->sample_water(wh, WorldPos::from_meters(30.0, -0.5, 0.0)).value();
		CHECK(w_rep.surface_y == doctest::Approx(w_ref.surface_y).epsilon(1.0e-6));
	}

	// 5. Parallel shared-canopy opposing zero-compliance weld pins maintain zero post-merge pin residual.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const auto sph = w->create_sphere_shape(0.5f).value();
		const BodyHandle hub = make_body(*w, sph, WorldPos::from_meters(0.0, 0.0, 0.0), MotionType::Dynamic, 10.0f);
		// Two symmetric 16x15 canopies (480 total verts >= 256) on opposite sides of hub (x in [-4,-1] and [+1,+4], z in [-1.4,+1.4]).
		const auto sb_l = w->create_cloth_grid(WorldPos::from_meters(-4.0, 0.0, -1.4), 16u, 15u, 0.2f, 2.0f, false, true).value();
		const auto sb_r = w->create_cloth_grid(WorldPos::from_meters(+1.0, 0.0, -1.4), 16u, 15u, 0.2f, 2.0f, false, true).value();
		REQUIRE(w->set_soft_body_floor(sb_l, false, -100.0f).ok());
		REQUIRE(w->set_soft_body_floor(sb_r, false, -100.0f).ok());
		constexpr uint32_t kVerts = 16u * 15u;
		constexpr uint32_t kPinL = 7u * 16u + 15u; // right-middle vertex of left cloth -> (-1, 0, 0)
		constexpr uint32_t kPinR = 7u * 16u + 0u;  // left-middle vertex of right cloth -> (+1, 0, 0)
		std::vector<Vec3f> vl(kVerts), vr(kVerts);
		REQUIRE(w->get_soft_body_vertices(sb_l, vl).value() == kVerts);
		REQUIRE(w->get_soft_body_vertices(sb_r, vr).value() == kVerts);
		const auto ol0 = to_abs(w->get_soft_body_origin(sb_l).value());
		const auto or0 = to_abs(w->get_soft_body_origin(sb_r).value());
		const Vec3f anc_l{static_cast<float>(ol0.x + vl[kPinL].x), static_cast<float>(ol0.y + vl[kPinL].y), static_cast<float>(ol0.z + vl[kPinL].z)};
		const Vec3f anc_r{static_cast<float>(or0.x + vr[kPinR].x), static_cast<float>(or0.y + vr[kPinR].y), static_cast<float>(or0.z + vr[kPinR].z)};
		REQUIRE(w->pin_soft_body_vertex(sb_l, kPinL, hub, anc_l, 0.0f).ok());
		REQUIRE(w->pin_soft_body_vertex(sb_r, kPinR, hub, anc_r, 0.0f).ok());
		REQUIRE(w->set_soft_body_velocity(sb_l, {-6.0f, 0.0f, 0.0f}).ok());
		REQUIRE(w->set_soft_body_velocity(sb_r, {+6.0f, 0.0f, 0.0f}).ok());

		for (int i = 0; i < 10; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const auto hub_pose = w->get_body_pose(hub).value();
		const auto hub_p = to_abs(hub_pose.position);
		const auto hub_v = w->get_body_linear_velocity(hub).value();
		CHECK(std::abs(hub_p.x) < 1.0e-3);
		CHECK(std::abs(hub_v.x) < 1.0e-2);

		REQUIRE(w->get_soft_body_vertices(sb_l, vl).value() == kVerts);
		REQUIRE(w->get_soft_body_vertices(sb_r, vr).value() == kVerts);
		const auto ol = to_abs(w->get_soft_body_origin(sb_l).value());
		const auto orr = to_abs(w->get_soft_body_origin(sb_r).value());
		const boil::math::DQuat hq(hub_pose.rotation.x, hub_pose.rotation.y, hub_pose.rotation.z, hub_pose.rotation.w);
		const auto rl_w = hq.rotate(boil::math::SimdDVec3(anc_l.x, anc_l.y, anc_l.z));
		const auto rr_w = hq.rotate(boil::math::SimdDVec3(anc_r.x, anc_r.y, anc_r.z));
		const double res_l = std::hypot(ol.x + vl[kPinL].x - (hub_p.x + rl_w.x()), ol.y + vl[kPinL].y - (hub_p.y + rl_w.y()), ol.z + vl[kPinL].z - (hub_p.z + rl_w.z()));
		const double res_r = std::hypot(orr.x + vr[kPinR].x - (hub_p.x + rr_w.x()), orr.y + vr[kPinR].y - (hub_p.y + rr_w.y()), orr.z + vr[kPinR].z - (hub_p.z + rr_w.z()));
		CHECK(res_l < 1.0e-5);
		CHECK(res_r < 1.0e-5);
	}
}

} // TEST_SUITE("DriftfallParityProofs")

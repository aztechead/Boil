// Boil Physics Engine — Layer 2 Analytic Primitives, GJK, EPA & Clipping Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/gjk_epa.hpp"
#include "L2_geometry/primitives.hpp"

#include <boil/units.hpp>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

using boil::geom::BoxDesc;
using boil::geom::CapsuleDesc;
using boil::geom::ClosestPointResult;
using boil::geom::ContactPatch;
using boil::geom::ConvexPrimitive;
using boil::geom::EpaResult;
using boil::geom::GjkResult;
using boil::geom::LocalBounds;
using boil::geom::MassProperties;
using boil::geom::PlaneDesc;
using boil::geom::Ray3f;
using boil::geom::RayHit;
using boil::geom::ShapeCastResult;
using boil::geom::SphereDesc;
using boil::geom::TransformedPrimitiveSupport;
using boil::math::SimdMat44;
using boil::math::SimdQuat;
using boil::math::SimdVec3;

void check_vec_close(SimdVec3 a, SimdVec3 b, float eps = 1.0e-4f) {
	CHECK(a.x() == doctest::Approx(b.x()).epsilon(eps).scale(1.0));
	CHECK(a.y() == doctest::Approx(b.y()).epsilon(eps).scale(1.0));
	CHECK(a.z() == doctest::Approx(b.z()).epsilon(eps).scale(1.0));
}

void check_patch_valid(const ContactPatch &p, float eps = 2.0e-3f) {
	REQUIRE(p.count >= 1u);
	REQUIRE(p.count <= ContactPatch::kMaxPoints);
	CHECK(p.normal.is_finite());
	CHECK(p.normal.length() == doctest::Approx(1.0f).epsilon(1.0e-3));
	CHECK(std::isfinite(p.penetration));
	CHECK(p.penetration >= 0.0f);
	for (uint32_t i = 0; i < p.count; ++i) {
		CHECK(p.points_a[i].is_finite());
		CHECK(p.points_b[i].is_finite());
		const float sep = SimdVec3::dot(p.points_a[i] - p.points_b[i], p.normal);
		CHECK(sep >= -eps);
		CHECK(sep <= p.penetration + eps);
	}
}

} // namespace

TEST_SUITE("L2_PrimitivesAndGJK") {
	TEST_CASE("GEO_01_To_08_ClosestPointsAndSignedDistances") {
		// GEO-01: Sphere
		const ConvexPrimitive sph = ConvexPrimitive::make_sphere(2.0f);
		const ClosestPointResult sp_out = boil::geom::closest_point(sph, SimdVec3(5.0f, 0.0f, 0.0f));
		CHECK(sp_out.signed_distance == doctest::Approx(3.0f));
		check_vec_close(sp_out.point, SimdVec3(2.0f, 0.0f, 0.0f));
		check_vec_close(sp_out.normal, SimdVec3::unit_x());

		const ClosestPointResult sp_in = boil::geom::closest_point(sph, SimdVec3(0.0f, 0.5f, 0.0f));
		CHECK(sp_in.signed_distance == doctest::Approx(-1.5f));
		check_vec_close(sp_in.point, SimdVec3(0.0f, 2.0f, 0.0f));
		check_vec_close(sp_in.normal, SimdVec3::unit_y());

		// GEO-02: Box (outside corner + inside face)
		const ConvexPrimitive box = ConvexPrimitive::make_box(SimdVec3(1.0f, 2.0f, 3.0f));
		const ClosestPointResult bx_corner = boil::geom::closest_point(box, SimdVec3(4.0f, 6.0f, 3.0f));
		CHECK(bx_corner.signed_distance == doctest::Approx(5.0f));
		check_vec_close(bx_corner.point, SimdVec3(1.0f, 2.0f, 3.0f));
		check_vec_close(bx_corner.normal, SimdVec3(0.6f, 0.8f, 0.0f));

		const ClosestPointResult bx_in = boil::geom::closest_point(box, SimdVec3(0.8f, 0.0f, 0.0f));
		CHECK(bx_in.signed_distance == doctest::Approx(-0.2f));
		check_vec_close(bx_in.point, SimdVec3(1.0f, 0.0f, 0.0f));
		check_vec_close(bx_in.normal, SimdVec3::unit_x());

		// Rounded box outer surface matches half_extents on axis.
		const ConvexPrimitive rbox = ConvexPrimitive::make_box(SimdVec3(1.0f, 2.0f, 3.0f), 0.2f);
		const ClosestPointResult rbx_axis = boil::geom::closest_point(rbox, SimdVec3(2.0f, 0.0f, 0.0f));
		CHECK(rbx_axis.signed_distance == doctest::Approx(1.0f));
		check_vec_close(rbx_axis.point, SimdVec3(1.0f, 0.0f, 0.0f));

		// GEO-03: Capsule
		const ConvexPrimitive cap = ConvexPrimitive::make_capsule(2.0f, 0.5f);
		const ClosestPointResult cp_side = boil::geom::closest_point(cap, SimdVec3(1.5f, 0.5f, 0.0f));
		CHECK(cp_side.signed_distance == doctest::Approx(1.0f));
		check_vec_close(cp_side.point, SimdVec3(0.5f, 0.5f, 0.0f));
		const ClosestPointResult cp_top = boil::geom::closest_point(cap, SimdVec3(0.0f, 4.0f, 0.0f));
		CHECK(cp_top.signed_distance == doctest::Approx(1.5f));
		check_vec_close(cp_top.point, SimdVec3(0.0f, 2.5f, 0.0f));

		// GEO-04: TaperedCapsule
		const ConvexPrimitive tcap = ConvexPrimitive::make_tapered_capsule(1.5f, 0.5f, 1.0f);
		const ClosestPointResult tcp_top = boil::geom::closest_point(tcap, SimdVec3(0.0f, 3.0f, 0.0f));
		CHECK(tcp_top.signed_distance == doctest::Approx(1.0f));
		check_vec_close(tcp_top.point, SimdVec3(0.0f, 2.0f, 0.0f));
		const ClosestPointResult tcp_bot = boil::geom::closest_point(tcap, SimdVec3(0.0f, -3.5f, 0.0f));
		CHECK(tcp_bot.signed_distance == doctest::Approx(1.0f));
		check_vec_close(tcp_bot.point, SimdVec3(0.0f, -2.5f, 0.0f));
		const ClosestPointResult tcp_in = boil::geom::closest_point(tcap, SimdVec3::zero());
		CHECK(tcp_in.signed_distance < 0.0f);
		CHECK(tcp_in.normal.length() == doctest::Approx(1.0f));

		// GEO-05: Cylinder
		const ConvexPrimitive cyl = ConvexPrimitive::make_cylinder(2.0f, 1.0f);
		const ClosestPointResult cy_side = boil::geom::closest_point(cyl, SimdVec3(3.0f, 0.0f, 0.0f));
		CHECK(cy_side.signed_distance == doctest::Approx(2.0f));
		check_vec_close(cy_side.point, SimdVec3(1.0f, 0.0f, 0.0f));
		const ClosestPointResult cy_in = boil::geom::closest_point(cyl, SimdVec3(0.0f, 1.7f, 0.0f));
		CHECK(cy_in.signed_distance == doctest::Approx(-0.3f));
		check_vec_close(cy_in.normal, SimdVec3::unit_y());

		// GEO-06: Triangle
		const ConvexPrimitive tri = ConvexPrimitive::make_triangle(
			SimdVec3(0.0f, 0.0f, 0.0f), SimdVec3(2.0f, 0.0f, 0.0f), SimdVec3(0.0f, 2.0f, 0.0f));
		const ClosestPointResult tr_face = boil::geom::closest_point(tri, SimdVec3(0.5f, 0.5f, 3.0f));
		CHECK(tr_face.signed_distance == doctest::Approx(3.0f));
		check_vec_close(tr_face.point, SimdVec3(0.5f, 0.5f, 0.0f));
		check_vec_close(tr_face.normal, SimdVec3::unit_z());
		const ClosestPointResult tr_edge = boil::geom::closest_point(tri, SimdVec3(2.0f, 2.0f, 0.0f));
		CHECK(tr_edge.signed_distance == doctest::Approx(std::sqrt(2.0f)));
		check_vec_close(tr_edge.point, SimdVec3(1.0f, 1.0f, 0.0f));

		// GEO-07: TaperedCylinder / Frustum volume = 7 * pi (h = 3, r1 = 2, r2 = 1)
		const ConvexPrimitive frustum = ConvexPrimitive::make_tapered_cylinder(1.5f, 1.0f, 2.0f);
		const MassProperties fmp = boil::geom::mass_properties(frustum, 1.0f);
		CHECK(fmp.volume == doctest::Approx(7.0f * boil::units::kPiF).epsilon(1.0e-5));
		const ClosestPointResult fr_top = boil::geom::closest_point(frustum, SimdVec3(0.0f, 2.5f, 0.0f));
		CHECK(fr_top.signed_distance == doctest::Approx(1.0f));
		check_vec_close(fr_top.normal, SimdVec3::unit_y());
		const ClosestPointResult fr_bot = boil::geom::closest_point(frustum, SimdVec3(0.0f, -2.5f, 0.0f));
		CHECK(fr_bot.signed_distance == doctest::Approx(1.0f));
		check_vec_close(fr_bot.normal, -SimdVec3::unit_y());
		const ClosestPointResult fr_in = boil::geom::closest_point(frustum, SimdVec3(0.0f, 0.0f, 0.0f));
		CHECK(fr_in.signed_distance < 0.0f);

		// GEO-08: Plane (dot(n, x) + constant >= 0 outside)
		const ConvexPrimitive plane = ConvexPrimitive::make_plane(SimdVec3::unit_y(), -2.0f);
		const ClosestPointResult pl_out = boil::geom::closest_point(plane, SimdVec3(3.0f, 5.0f, -1.0f));
		CHECK(pl_out.signed_distance == doctest::Approx(3.0f));
		check_vec_close(pl_out.point, SimdVec3(3.0f, 2.0f, -1.0f));
		const ClosestPointResult pl_in = boil::geom::closest_point(plane, SimdVec3(3.0f, 1.0f, -1.0f));
		CHECK(pl_in.signed_distance == doctest::Approx(-1.0f));
		check_vec_close(pl_in.normal, SimdVec3::unit_y());
	}

	TEST_CASE("GEO_10_SupportFunctionAndBounds") {
		const ConvexPrimitive box = ConvexPrimitive::make_box(SimdVec3(1.0f, 2.0f, 3.0f));
		const LocalBounds lb = boil::geom::local_bounds(box);
		check_vec_close(lb.min, SimdVec3(-1.0f, -2.0f, -3.0f));
		check_vec_close(lb.max, SimdVec3(1.0f, 2.0f, 3.0f));

		// Rotate box 90 deg about Z and translate to (10, 0, 0).
		const SimdMat44 tf = SimdMat44::from_rotation_translation(
			SimdQuat::from_axis_angle(SimdVec3::unit_z(), boil::units::deg_to_rad(90.0f)),
			SimdVec3(10.0f, 0.0f, 0.0f));
		const SimdVec3 sup_px = boil::geom::support_point_world(box, tf, SimdVec3::unit_x());
		CHECK(sup_px.x() == doctest::Approx(12.0f)); // rotated Y half-extent 2 -> +X
		const SimdVec3 sup_py = boil::geom::support_point_world(box, tf, SimdVec3::unit_y());
		CHECK(sup_py.y() == doctest::Approx(1.0f));  // rotated X half-extent 1 -> +Y
		const SimdVec3 sup_pz = boil::geom::support_point_world(box, tf, SimdVec3::unit_z());
		CHECK(sup_pz.z() == doctest::Approx(3.0f));

		// Verify support extremality on a rounded box and tapered cylinder.
		const ConvexPrimitive rbox = ConvexPrimitive::make_box(SimdVec3(1.0f, 2.0f, 3.0f), 0.1f);
		CHECK(boil::geom::support_point(rbox, SimdVec3::unit_x()).x() == doctest::Approx(1.0f));
		const ConvexPrimitive tcyl = ConvexPrimitive::make_tapered_cylinder(1.5f, 1.0f, 2.0f);
		const SimdVec3 tc_bot = boil::geom::support_point(tcyl, SimdVec3(1.0f, -0.1f, 0.0f));
		check_vec_close(tc_bot, SimdVec3(2.0f, -1.5f, 0.0f));
		const SimdVec3 tc_top = boil::geom::support_point(tcyl, SimdVec3(1.0f, 1.0f, 0.0f));
		check_vec_close(tc_top, SimdVec3(1.0f, 1.5f, 0.0f));

		// Zero virtual dispatch / trivial copy sanity.
		CHECK(std::is_trivially_copyable_v<SphereDesc>);
		CHECK(std::is_trivially_copyable_v<BoxDesc>);
		CHECK(std::is_trivially_copyable_v<CapsuleDesc>);
	}

	TEST_CASE("MSP_01_To_06_ExactAnalyticInertiaTensors") {
		// MSP-01: Box (half extents 2, 3, 4 -> full sides 4, 6, 8, V = 192), m = 3 -> I = (25, 20, 13)
		const ConvexPrimitive box = ConvexPrimitive::make_box(SimdVec3(2.0f, 3.0f, 4.0f));
		const MassProperties bmp = boil::geom::mass_properties(box, 3.0f / 192.0f);
		CHECK(bmp.mass == doctest::Approx(3.0f));
		CHECK(bmp.inertia.c[0].x() == doctest::Approx(25.0f));
		CHECK(bmp.inertia.c[1].y() == doctest::Approx(20.0f));
		CHECK(bmp.inertia.c[2].z() == doctest::Approx(13.0f));
		check_vec_close(bmp.center_of_mass, SimdVec3::zero());

		// MSP-02: Sphere (r = 1, m = 20 -> I = 2/5 * 20 * 1 = 8)
		const float sp_v = (4.0f / 3.0f) * boil::units::kPiF;
		const MassProperties smp = boil::geom::mass_properties(ConvexPrimitive::make_sphere(1.0f), 20.0f / sp_v);
		CHECK(smp.mass == doctest::Approx(20.0f));
		CHECK(smp.inertia.c[0].x() == doctest::Approx(8.0f));
		CHECK(smp.inertia.c[1].y() == doctest::Approx(8.0f));
		CHECK(smp.inertia.c[2].z() == doctest::Approx(8.0f));

		// MSP-03: Cylinder (r = 1, half_height = 1 -> h = 2, m = 12 -> I_axial = 6, I_trans = 7)
		const float cy_v = boil::units::kPiF * 2.0f;
		const MassProperties cmp = boil::geom::mass_properties(ConvexPrimitive::make_cylinder(1.0f, 1.0f), 12.0f / cy_v);
		CHECK(cmp.mass == doctest::Approx(12.0f));
		CHECK(cmp.inertia.c[1].y() == doctest::Approx(6.0f));
		CHECK(cmp.inertia.c[0].x() == doctest::Approx(7.0f));
		CHECK(cmp.inertia.c[2].z() == doctest::Approx(7.0f));

		// MSP-04: Capsule degenerates to sphere when half_height == 0.
		const MassProperties cap0 = boil::geom::mass_properties(ConvexPrimitive::make_capsule(0.0f, 1.0f), 20.0f / sp_v);
		CHECK(cap0.mass == doctest::Approx(20.0f));
		CHECK(cap0.inertia.c[0].x() == doctest::Approx(8.0f));
		CHECK(cap0.inertia.c[1].y() == doctest::Approx(8.0f));

		// MSP-05: TaperedCylinder cone limit (r2 = 0, r1 = 2, h = 4)
		const float h = 4.0f, r1 = 2.0f;
		const MassProperties cone = boil::geom::mass_properties(ConvexPrimitive::make_tapered_cylinder(2.0f, 0.0f, r1), 1.0f);
		const double cone_v = (boil::units::kPi * r1 * r1 * h) / 3.0;
		CHECK(cone.volume == doctest::Approx(static_cast<float>(cone_v)).epsilon(1.0e-5));
		CHECK(cone.center_of_mass.y() == doctest::Approx(-1.0f).epsilon(1.0e-5)); // h/4 above base (-2)
		CHECK(cone.inertia.c[1].y() == doctest::Approx(static_cast<float>(0.3 * cone_v * r1 * r1)).epsilon(1.0e-5));
		CHECK(cone.inertia.c[0].x() == doctest::Approx(static_cast<float>(0.15 * cone_v * r1 * r1 + 0.0375 * cone_v * h * h)).epsilon(1.0e-5));

		// MSP-06: TaperedCapsule reduces to exact Capsule when top_radius == bottom_radius.
		const MassProperties cap = boil::geom::mass_properties(ConvexPrimitive::make_capsule(1.5f, 0.6f), 2.0f);
		const MassProperties tcap_eq = boil::geom::mass_properties(ConvexPrimitive::make_tapered_capsule(1.5f, 0.6f, 0.6f), 2.0f);
		CHECK(tcap_eq.mass == doctest::Approx(cap.mass).epsilon(1.0e-5));
		CHECK(tcap_eq.inertia.c[0].x() == doctest::Approx(cap.inertia.c[0].x()).epsilon(1.0e-5));
		CHECK(tcap_eq.inertia.c[1].y() == doctest::Approx(cap.inertia.c[1].y()).epsilon(1.0e-5));
		// Asymmetric tapered capsule has COM shifted toward larger bottom sphere.
		const MassProperties tcap_asym = boil::geom::mass_properties(ConvexPrimitive::make_tapered_capsule(1.5f, 0.3f, 0.9f), 1.0f);
		CHECK(tcap_asym.center_of_mass.y() < 0.0f);
		CHECK(tcap_asym.inertia.c[0].x() > 0.0f);
		CHECK(tcap_asym.inertia.c[1].y() > 0.0f);
	}

	TEST_CASE("QRY_06_RayCasts") {
		// QRY-06: ray-sphere hitting at t = 2
		const ConvexPrimitive sph = ConvexPrimitive::make_sphere(1.0f);
		const RayHit rh = boil::geom::ray_cast(sph, Ray3f{SimdVec3(0.0f, 0.0f, 3.0f), SimdVec3(0.0f, 0.0f, -1.0f), 100.0f});
		REQUIRE(rh.hit);
		CHECK(rh.t == doctest::Approx(2.0f));
		check_vec_close(rh.normal, SimdVec3::unit_z());

		const RayHit miss = boil::geom::ray_cast(sph, Ray3f{SimdVec3(5.0f, 0.0f, 3.0f), SimdVec3(0.0f, 0.0f, -1.0f), 100.0f});
		CHECK_FALSE(miss.hit);

		// Box, cylinder, frustum, capsule, triangle, plane rays
		const RayHit bh = boil::geom::ray_cast(ConvexPrimitive::make_box(SimdVec3(1.0f, 1.0f, 1.0f)),
		                                       Ray3f{SimdVec3(4.0f, 0.0f, 0.0f), SimdVec3(-1.0f, 0.0f, 0.0f), 10.0f});
		REQUIRE(bh.hit);
		CHECK(bh.t == doctest::Approx(3.0f));
		check_vec_close(bh.normal, SimdVec3::unit_x());

		const RayHit cyh = boil::geom::ray_cast(ConvexPrimitive::make_cylinder(2.0f, 1.0f),
		                                        Ray3f{SimdVec3(0.0f, 5.0f, 0.0f), SimdVec3(0.0f, -1.0f, 0.0f), 20.0f});
		REQUIRE(cyh.hit);
		CHECK(cyh.t == doctest::Approx(3.0f));
		check_vec_close(cyh.normal, SimdVec3::unit_y());

		const RayHit caph = boil::geom::ray_cast(ConvexPrimitive::make_capsule(1.0f, 0.5f),
		                                         Ray3f{SimdVec3(3.0f, 0.5f, 0.0f), SimdVec3(-1.0f, 0.0f, 0.0f), 10.0f});
		REQUIRE(caph.hit);
		CHECK(caph.t == doctest::Approx(2.5f));
		check_vec_close(caph.normal, SimdVec3::unit_x());

		const RayHit frh = boil::geom::ray_cast(ConvexPrimitive::make_tapered_cylinder(1.5f, 1.0f, 2.0f),
		                                        Ray3f{SimdVec3(4.0f, 0.0f, 0.0f), SimdVec3(-1.0f, 0.0f, 0.0f), 10.0f});
		REQUIRE(frh.hit);
		CHECK(frh.t == doctest::Approx(2.5f)); // radius at y = 0 is 1.5

		const RayHit trh = boil::geom::ray_cast(
			ConvexPrimitive::make_triangle(SimdVec3(-1, -1, 0), SimdVec3(2, -1, 0), SimdVec3(0, 2, 0)),
			Ray3f{SimdVec3(0.0f, 0.0f, 5.0f), SimdVec3(0.0f, 0.0f, -1.0f), 10.0f});
		REQUIRE(trh.hit);
		CHECK(trh.t == doctest::Approx(5.0f));
		check_vec_close(trh.normal, SimdVec3::unit_z());

		const RayHit plh = boil::geom::ray_cast(ConvexPrimitive::make_plane(SimdVec3::unit_y(), 0.0f),
		                                        Ray3f{SimdVec3(0.0f, 4.0f, 0.0f), SimdVec3(0.0f, -1.0f, 0.0f), 10.0f});
		REQUIRE(plh.hit);
		CHECK(plh.t == doctest::Approx(4.0f));
	}

	TEST_CASE("QRY_07_08_09_ShapeCastsSymmetryAndPenetration") {
		// QRY-07: sphere-plane shape cast = 4.5 m
		const ConvexPrimitive sph = ConvexPrimitive::make_sphere(0.5f);
		const PlaneDesc floor{SimdVec3::unit_y(), 0.0f};
		const ShapeCastResult cp = boil::geom::cast_convex_plane(
			sph, SimdMat44::translation(SimdVec3(0.0f, 5.0f, 0.0f)),
			SimdVec3(0.0f, -10.0f, 0.0f), floor, SimdMat44::identity());
		REQUIRE(cp.hit);
		CHECK(cp.t == doctest::Approx(0.45f).epsilon(1.0e-4));
		CHECK((cp.t * 10.0f) == doctest::Approx(4.5f).epsilon(1.0e-3));
		check_vec_close(cp.normal, -SimdVec3::unit_y());

		// Also verify gjk_cast_shape against a wide flat floor box gives 4.5 m.
		const ConvexPrimitive floor_box = ConvexPrimitive::make_box(SimdVec3(50.0f, 1.0f, 50.0f));
		const SimdMat44 tf_s = SimdMat44::translation(SimdVec3(0.0f, 5.0f, 0.0f));
		const SimdMat44 tf_f = SimdMat44::translation(SimdVec3(0.0f, -1.0f, 0.0f));
		const TransformedPrimitiveSupport sa_s{&sph, &tf_s};
		const TransformedPrimitiveSupport sb_f{&floor_box, &tf_f};
		const ShapeCastResult gc = boil::geom::gjk_cast_shape(sa_s.as_support(), sb_f.as_support(), SimdVec3(0.0f, -10.0f, 0.0f));
		REQUIRE(gc.hit);
		CHECK((gc.t * 10.0f) == doctest::Approx(4.5f).epsilon(2.0e-3));
		check_vec_close(gc.normal, -SimdVec3::unit_y(), 2.0e-3f);

		// Swept miss (moving away)
		const ShapeCastResult gc_miss = boil::geom::gjk_cast_shape(sa_s.as_support(), sb_f.as_support(), SimdVec3(0.0f, 10.0f, 0.0f));
		CHECK_FALSE(gc_miss.hit);

		// QRY-08: Closest witness symmetry
		const ConvexPrimitive box = ConvexPrimitive::make_box(SimdVec3(1.0f, 1.0f, 1.0f));
		const ConvexPrimitive cyl = ConvexPrimitive::make_cylinder(1.2f, 0.6f);
		const SimdMat44 tf_a = SimdMat44::from_rotation_translation(
			SimdQuat::from_axis_angle(SimdVec3(1.0f, 2.0f, 0.0f), 0.7f), SimdVec3(-2.5f, 0.5f, 0.3f));
		const SimdMat44 tf_b = SimdMat44::from_rotation_translation(
			SimdQuat::from_axis_angle(SimdVec3(0.0f, 1.0f, 1.0f), -0.4f), SimdVec3(2.0f, -0.2f, -0.1f));
		const TransformedPrimitiveSupport sa{&box, &tf_a};
		const TransformedPrimitiveSupport sb{&cyl, &tf_b};
		const GjkResult g_ab = boil::geom::gjk_closest_points(sa.as_support(), sb.as_support(), SimdVec3::unit_x());
		const GjkResult g_ba = boil::geom::gjk_closest_points(sb.as_support(), sa.as_support(), -SimdVec3::unit_x());
		REQUIRE_FALSE(g_ab.intersecting);
		REQUIRE_FALSE(g_ba.intersecting);
		CHECK(g_ab.distance == doctest::Approx(g_ba.distance).epsilon(1.0e-4));
		check_vec_close(g_ab.point_a, g_ba.point_b, 1.0e-3f);
		check_vec_close(g_ab.point_b, g_ba.point_a, 1.0e-3f);
		check_vec_close(g_ab.separating_axis, -g_ba.separating_axis, 1.0e-3f);

		// QRY-09: 0.5 m penetration depth
		const ContactPatch ss = boil::geom::collide_sphere_sphere(
			SphereDesc{1.0f}, SimdMat44::identity(),
			SphereDesc{1.0f}, SimdMat44::translation(SimdVec3(1.5f, 0.0f, 0.0f)));
		check_patch_valid(ss);
		CHECK(ss.penetration == doctest::Approx(0.5f));
		check_vec_close(ss.normal, SimdVec3::unit_x());

		const ContactPatch sb_hit = boil::geom::collide_sphere_box(
			SphereDesc{1.0f}, SimdMat44::translation(SimdVec3(1.5f, 0.0f, 0.0f)),
			BoxDesc{SimdVec3(1.0f, 1.0f, 1.0f), 0.0f}, SimdMat44::identity());
		check_patch_valid(sb_hit);
		CHECK(sb_hit.penetration == doctest::Approx(0.5f));
		check_vec_close(sb_hit.normal, -SimdVec3::unit_x());

		const ContactPatch sc_hit = boil::geom::collide_sphere_capsule(
			SphereDesc{1.0f}, SimdMat44::translation(SimdVec3(1.0f, 0.0f, 0.0f)),
			CapsuleDesc{1.5f, 0.5f}, SimdMat44::identity());
		check_patch_valid(sc_hit);
		CHECK(sc_hit.penetration == doctest::Approx(0.5f));
		check_vec_close(sc_hit.normal, -SimdVec3::unit_x());

		const ContactPatch cc_hit = boil::geom::collide_capsule_capsule(
			CapsuleDesc{1.5f, 0.5f}, SimdMat44::identity(),
			CapsuleDesc{1.5f, 0.5f}, SimdMat44::translation(SimdVec3(0.5f, 0.0f, 0.0f)));
		check_patch_valid(cc_hit);
		CHECK(cc_hit.penetration == doctest::Approx(0.5f));
		check_vec_close(cc_hit.normal, SimdVec3::unit_x());
	}

	TEST_CASE("QRY_17_FlatBox4PointZeroTorqueAndSatVsGjkEpa") {
		// Flat box sitting on plane -> 4 contact points, zero net torque about COM.
		const ConvexPrimitive box = ConvexPrimitive::make_box(SimdVec3(1.0f, 0.5f, 2.0f));
		const SimdMat44 tf_box = SimdMat44::translation(SimdVec3(3.0f, 0.45f, -1.0f));
		const ContactPatch bp = boil::geom::collide_convex_plane(
			box, tf_box, PlaneDesc{SimdVec3::unit_y(), 0.0f}, SimdMat44::identity());
		check_patch_valid(bp);
		REQUIRE(bp.count == 4u);
		CHECK(bp.penetration == doctest::Approx(0.05f));
		check_vec_close(bp.normal, -SimdVec3::unit_y());
		SimdVec3 torque = SimdVec3::zero();
		for (uint32_t i = 0; i < bp.count; ++i) {
			torque += SimdVec3::cross(bp.points_a[i] - tf_box.translation(), -bp.normal);
		}
		CHECK(torque.length() < 1.0e-4f);

		// Box-Box SAT: flat stacked boxes -> 4-point zero-torque manifold matching GJK+EPA depth & normal.
		const BoxDesc bdesc{SimdVec3(1.0f, 0.5f, 1.0f), 0.0f};
		const SimdMat44 tf_top = SimdMat44::from_rotation_translation(
			SimdQuat::from_axis_angle(SimdVec3::unit_y(), boil::units::deg_to_rad(45.0f)),
			SimdVec3(0.0f, 0.8f, 0.0f));
		const SimdMat44 tf_bot = SimdMat44::identity();
		const ContactPatch sat_rot = boil::geom::collide_box_box_sat(bdesc, tf_top, bdesc, tf_bot);
		check_patch_valid(sat_rot);
		REQUIRE(sat_rot.count == 4u);
		CHECK(sat_rot.penetration == doctest::Approx(0.2f).epsilon(1.0e-3));
		check_vec_close(sat_rot.normal, -SimdVec3::unit_y(), 1.0e-3f);
		SimdVec3 rot_torque = SimdVec3::zero();
		for (uint32_t i = 0; i < sat_rot.count; ++i) {
			rot_torque += SimdVec3::cross(sat_rot.points_a[i] - tf_top.translation(), -sat_rot.normal);
		}
		CHECK(rot_torque.length() < 1.0e-3f);

		// Box-Box SAT vs general GJK+EPA agreement on axis-offset and edge-edge cases.
		const ConvexPrimitive prim_box = ConvexPrimitive::make_box(SimdVec3(1.0f, 1.0f, 1.0f));
		const SimdMat44 tf_b1 = SimdMat44::translation(SimdVec3(0.0f, 0.0f, 0.0f));
		const SimdMat44 tf_b2 = SimdMat44::translation(SimdVec3(1.5f, 0.1f, 0.0f));
		const ContactPatch sat_face = boil::geom::collide_box_box_sat(prim_box.data.box, tf_b1, prim_box.data.box, tf_b2);
		const TransformedPrimitiveSupport sa{&prim_box, &tf_b1};
		const TransformedPrimitiveSupport sb{&prim_box, &tf_b2};
		const GjkResult gjk_f = boil::geom::gjk_closest_points(sa.as_support(), sb.as_support());
		REQUIRE(gjk_f.intersecting);
		const EpaResult epa_f = boil::geom::epa_penetration(sa.as_support(), sb.as_support(), gjk_f);
		REQUIRE(epa_f.valid);
		CHECK(sat_face.penetration == doctest::Approx(0.5f).epsilon(1.0e-3));
		CHECK(epa_f.penetration == doctest::Approx(sat_face.penetration).epsilon(2.0e-3));
		check_vec_close(epa_f.normal, sat_face.normal, 2.0e-3f);

		// Edge-edge rotated box-box SAT vs GJK+EPA.
		const SimdMat44 tf_e1 = SimdMat44::from_rotation_translation(
			SimdQuat::from_axis_angle(SimdVec3::unit_z(), boil::units::deg_to_rad(45.0f)),
			SimdVec3::zero());
		const SimdMat44 tf_e2 = SimdMat44::from_rotation_translation(
			SimdQuat::from_axis_angle(SimdVec3::unit_x(), boil::units::deg_to_rad(45.0f)),
			SimdVec3(2.3f, 0.0f, 0.0f));
		const ContactPatch sat_edge = boil::geom::collide_box_box_sat(prim_box.data.box, tf_e1, prim_box.data.box, tf_e2);
		const TransformedPrimitiveSupport se1{&prim_box, &tf_e1};
		const TransformedPrimitiveSupport se2{&prim_box, &tf_e2};
		const GjkResult gjk_e = boil::geom::gjk_closest_points(se1.as_support(), se2.as_support());
		REQUIRE(gjk_e.intersecting);
		const EpaResult epa_e = boil::geom::epa_penetration(se1.as_support(), se2.as_support(), gjk_e);
		REQUIRE(epa_e.valid);
		check_patch_valid(sat_edge);
		CHECK(epa_e.penetration == doctest::Approx(sat_edge.penetration).epsilon(5.0e-3));
		CHECK(std::abs(SimdVec3::dot(epa_e.normal, sat_edge.normal)) == doctest::Approx(1.0f).epsilon(5.0e-3));
	}

	TEST_CASE("CapsuleCylinderGjkEpaAndDegenerateSimplexes") {
		const ConvexPrimitive cap = ConvexPrimitive::make_capsule(1.0f, 0.5f);
		const ConvexPrimitive cyl = ConvexPrimitive::make_cylinder(1.0f, 0.75f);
		const SimdMat44 tf_cap = SimdMat44::translation(SimdVec3(0.0f, 0.0f, 0.0f));
		const SimdMat44 tf_cyl = SimdMat44::translation(SimdVec3(1.0f, 0.0f, 0.0f));

		// Unified collide_convex_pair routes Capsule-Cylinder to GJK+EPA.
		const ContactPatch patch = boil::geom::collide_convex_pair(cap, tf_cap, cyl, tf_cyl);
		check_patch_valid(patch);
		CHECK(patch.penetration == doctest::Approx(0.25f).epsilon(5.0e-3));
		check_vec_close(patch.normal, SimdVec3::unit_x(), 5.0e-3f);

		// Swept Capsule -> Cylinder cast.
		const SimdMat44 tf_cap_far = SimdMat44::translation(SimdVec3(-4.0f, 0.0f, 0.0f));
		const TransformedPrimitiveSupport sc{&cap, &tf_cap_far};
		const TransformedPrimitiveSupport sy{&cyl, &tf_cyl};
		const ShapeCastResult cast = boil::geom::gjk_cast_shape(sc.as_support(), sy.as_support(), SimdVec3(10.0f, 0.0f, 0.0f));
		REQUIRE(cast.hit);
		// Gap = 1.0 - (-4.0) - (0.5 + 0.75) = 3.75 m -> t = 0.375
		CHECK(cast.t == doctest::Approx(0.375f).epsilon(5.0e-3));
		check_vec_close(cast.normal, SimdVec3::unit_x(), 5.0e-3f);

		// Degenerate EPA simplex sizes: 1, 2, 3 vertices (coincident spheres).
		const ConvexPrimitive sph = ConvexPrimitive::make_sphere(1.0f);
		const SimdMat44 id = SimdMat44::identity();
		const TransformedPrimitiveSupport s0{&sph, &id};
		for (uint32_t sz = 1u; sz <= 3u; ++sz) {
			GjkResult fake;
			fake.intersecting = true;
			fake.simplex_size = sz;
			if (sz >= 1u) { fake.simplex_a[0] = SimdVec3(0, 0, 0); fake.simplex_b[0] = SimdVec3(0, 0, 0); }
			if (sz >= 2u) { fake.simplex_a[1] = SimdVec3(1, 0, 0); fake.simplex_b[1] = SimdVec3(-1, 0, 0); }
			if (sz >= 3u) { fake.simplex_a[2] = SimdVec3(0, 1, 0); fake.simplex_b[2] = SimdVec3(0, -1, 0); }
			const EpaResult er = boil::geom::epa_penetration(s0.as_support(), s0.as_support(), fake);
			REQUIRE(er.valid);
			CHECK(std::isfinite(er.penetration));
			CHECK(er.penetration == doctest::Approx(2.0f).epsilon(0.05));
			CHECK(er.normal.is_finite());
			CHECK(er.normal.length() == doctest::Approx(1.0f).epsilon(1.0e-3));
		}
	}
}

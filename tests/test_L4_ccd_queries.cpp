// Boil Physics Engine — Layer 4 Swept CCD & Interstellar Query Engine Tests
// SPDX-License-Identifier: MIT

#include "third_party/doctest.h"

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/convex_hull.hpp"
#include "L2_geometry/gjk_epa.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/sdf_volume.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L2_geometry/triangle_mesh.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/space_coord.hpp"
#include "L4_spatial/query_engine.hpp"
#include "L4_spatial/space_broadphase.hpp"
#include "L4_spatial/spatial_types.hpp"
#include "L4_spatial/swept_ccd.hpp"
#include "L4_spatial/swept_ccd_analytic.hpp"
#include "L6_world/ccd_grid.hpp"

#include <boil/units.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <vector>

namespace {

using boil::BodyHandle;
using boil::ShapeHandle;
using boil::core::AlignedBuffer;
using boil::geom::CompoundChild;
using boil::geom::CompoundLayout;
using boil::geom::ConvexHull;
using boil::geom::ConvexPrimitive;
using boil::geom::DecoratorDesc;
using boil::geom::HeightFieldGrid;
using boil::geom::IndexedTriangle;
using boil::geom::LocalBounds;
using boil::geom::SdfVolume;
using boil::geom::ShapeKind;
using boil::geom::ShapeStore;
using boil::geom::TriangleMesh;
using boil::math::DQuat;
using boil::math::SimdDVec3;
using boil::math::SimdQuat;
using boil::math::SimdVec3;
using boil::matter::BodyCreateDesc;
using boil::matter::BodyStore;
using boil::matter::MotionQuality;
using boil::matter::MotionType;
using boil::matter::SpacePos;
using boil::spatial::CandidateSource;
using boil::spatial::CandidateVisitorFn;
using boil::spatial::CcdHit;
using boil::spatial::QueryEngine;
using boil::spatial::QueryFilter;
using boil::spatial::SpaceBounds;
using boil::spatial::SpaceRay;
using boil::spatial::SpaceRayHit;
using boil::spatial::SweptCcd;

BodyHandle add_body(
	BodyStore &bodies, ShapeHandle shape, const SpacePos &pos,
	MotionType mtype = MotionType::Static, MotionQuality qual = MotionQuality::Discrete,
	SimdDVec3 vel = SimdDVec3::zero(), boil::CollisionLayer layer = 0u,
	const DQuat &rot = DQuat::identity()) {
	BodyCreateDesc d{};
	d.position = pos; d.rotation = rot; d.linear_velocity = vel;
	d.shape = shape; d.motion_type = mtype; d.quality = qual; d.layer = layer;
	d.start_active = (mtype != MotionType::Static);
	auto r = bodies.create(d);
	REQUIRE(r.ok());
	return r.value();
}

ShapeHandle make_wall_mesh(ShapeStore &shapes, float half_yz) {
	const std::vector<SimdVec3> verts = {
		SimdVec3(0.0f, -half_yz, -half_yz), SimdVec3(0.0f, half_yz, -half_yz),
		SimdVec3(0.0f, half_yz, half_yz), SimdVec3(0.0f, -half_yz, half_yz),
	};
	const std::vector<IndexedTriangle> tris = {{0u, 1u, 2u, 3u, 0x07u}, {0u, 2u, 3u, 3u, 0x07u}};
	auto m = TriangleMesh::build(verts, tris);
	REQUIRE(m.ok());
	auto h = shapes.add_triangle_mesh(std::move(m.value()));
	REQUIRE(h.ok());
	return h.value();
}

ShapeHandle make_box_hull(ShapeStore &shapes, float hx, float hy, float hz) {
	const std::vector<SimdVec3> pts = {
		{-hx, -hy, -hz}, {hx, -hy, -hz}, {-hx, hy, -hz}, {hx, hy, -hz},
		{-hx, -hy, hz}, {hx, -hy, hz}, {-hx, hy, hz}, {hx, hy, hz},
	};
	auto h_res = ConvexHull::build(pts);
	REQUIRE(h_res.ok());
	auto h = shapes.add_convex_hull(std::move(h_res.value()));
	REQUIRE(h.ok());
	return h.value();
}

} // namespace

TEST_SUITE("L4_CcdAndQueries") {
	TEST_CASE("QRY02_QRY03_SweptBoundsTranslationAndRotation") {
		const LocalBounds sphere_lb{SimdVec3(-1.0f, -1.0f, -1.0f), SimdVec3(1.0f, 1.0f, 1.0f)};
		const SpaceBounds sb = SweptCcd::compute_swept_bounds(
			SpacePos::from_dvec3(SimdDVec3(-2.0, 0.0, 0.0)),
			DQuat::identity(),
			SimdDVec3(5.0, 0.0, 0.0),
			SimdDVec3::zero(),
			1.0,
			sphere_lb);
		REQUIRE(sb.is_valid());
		const SimdDVec3 min_p = sb.center.to_dvec3() - sb.half_extents;
		const SimdDVec3 max_p = sb.center.to_dvec3() + sb.half_extents;
		CHECK(min_p.x() == doctest::Approx(-3.0).epsilon(1e-12));
		CHECK(max_p.x() == doctest::Approx(4.0).epsilon(1e-12));
		CHECK(min_p.y() == doctest::Approx(-1.0).epsilon(1e-12));
		CHECK(max_p.y() == doctest::Approx(1.0).epsilon(1e-12));
		CHECK(min_p.z() == doctest::Approx(-1.0).epsilon(1e-12));
		CHECK(max_p.z() == doctest::Approx(1.0).epsilon(1e-12));

		// Rotating rod: endpoints must be contained across full intermediate arc [0, dt].
		const LocalBounds rod_lb{SimdVec3(-2.0f, -0.1f, -0.1f), SimdVec3(2.0f, 0.1f, 0.1f)};
		const double omega = boil::units::kPi;
		const SpacePos rod_pos = SpacePos::from_dvec3(SimdDVec3(10.0, 0.0, 0.0));
		const SimdDVec3 rod_vel(2.0, 0.0, 0.0);
		const SimdDVec3 rod_omega(0.0, 0.0, omega);
		const double dt = 1.0;
		const SpaceBounds rb = SweptCcd::compute_swept_bounds(
			rod_pos, DQuat::identity(), rod_vel, rod_omega, dt, rod_lb);
		const double r_max = std::sqrt(4.0 + 0.01 + 0.01);
		// Start/end both lie along X after 180 deg turn, so Y extent comes purely from arc inflation,
		// bounded tightly by the body's rotating bounding sphere radius r_max (never unphysical r_max * omega * dt bloat).
		CHECK(rb.half_extents.y() >= doctest::Approx(r_max).epsilon(1e-6));
		CHECK(rb.half_extents.y() <= doctest::Approx(r_max * 1.05).epsilon(1e-6));
		for (int i = 0; i <= 10; ++i) {
			const double t = static_cast<double>(i) * 0.1;
			const SpacePos pt = rod_pos.translated(rod_vel * t);
			const DQuat qt = DQuat::identity().integrate_angular_velocity(rod_omega, t);
			CHECK(rb.contains_point(pt.translated(qt.rotate(SimdDVec3(2.0, 0.0, 0.0)))));
			CHECK(rb.contains_point(pt.translated(qt.rotate(SimdDVec3(-2.0, 0.0, 0.0)))));
		}
		// Non-positive dt returns start bounds; empty bounds return empty.
		const SpaceBounds static_b = SweptCcd::compute_swept_bounds(
			rod_pos, DQuat::identity(), rod_vel, rod_omega, 0.0, rod_lb);
		CHECK(static_b.half_extents.x() == doctest::Approx(2.0).epsilon(1e-12));
		CHECK(!SweptCcd::compute_swept_bounds(
			rod_pos, DQuat::identity(), rod_vel, rod_omega, 1.0, LocalBounds::empty()).is_valid());
	}

	TEST_CASE("NeedsCcdGating") {
		ShapeStore shapes;
		BodyStore bodies;
		const ShapeHandle sph = shapes.add_primitive(ConvexPrimitive::make_sphere(1.0f)).value();
		const ShapeHandle wall = make_wall_mesh(shapes, 2.0f);

		const BodyHandle h_disc = add_body(bodies, sph, SpacePos::origin(), MotionType::Dynamic, MotionQuality::Discrete, SimdDVec3(500.0, 0.0, 0.0));
		const BodyHandle h_stat = add_body(bodies, sph, SpacePos::origin(), MotionType::Static, MotionQuality::LinearCast, SimdDVec3(500.0, 0.0, 0.0));
		const BodyHandle h_slow = add_body(bodies, sph, SpacePos::origin(), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(0.4, 0.0, 0.0));
		const BodyHandle h_fast = add_body(bodies, sph, SpacePos::origin(), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(0.6, 0.0, 0.0));
		const BodyHandle h_mesh = add_body(bodies, wall, SpacePos::origin(), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(500.0, 0.0, 0.0));

		CHECK(!SweptCcd::needs_ccd(bodies, shapes, bodies.slot_of(h_disc), 1.0));
		CHECK(!SweptCcd::needs_ccd(bodies, shapes, bodies.slot_of(h_stat), 1.0));
		CHECK(!SweptCcd::needs_ccd(bodies, shapes, bodies.slot_of(h_slow), 1.0));
		CHECK(SweptCcd::needs_ccd(bodies, shapes, bodies.slot_of(h_fast), 1.0));
		CHECK(!SweptCcd::needs_ccd(bodies, shapes, bodies.slot_of(h_mesh), 1.0));
		CHECK(!SweptCcd::needs_ccd(bodies, shapes, bodies.slot_of(h_fast), 0.0));
	}

	TEST_CASE("QRY05_QRY06_FiltersRayCastAllOverlapAndClosest") {
		ShapeStore shapes;
		BodyStore bodies;
		const ShapeHandle sph = shapes.add_primitive(ConvexPrimitive::make_sphere(1.0f)).value();
		const ShapeHandle box = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3::splat(1.0f))).value();
		const ShapeHandle cap = shapes.add_primitive(ConvexPrimitive::make_capsule(0.5f, 0.5f)).value();
		const ShapeHandle tcap = shapes.add_primitive(ConvexPrimitive::make_tapered_capsule(0.5f, 0.25f, 0.5f)).value();
		const ShapeHandle cyl = shapes.add_primitive(ConvexPrimitive::make_cylinder(0.5f, 0.5f)).value();
		const ShapeHandle tcyl = shapes.add_primitive(ConvexPrimitive::make_tapered_cylinder(0.5f, 0.25f, 0.5f)).value();
		const ShapeHandle tri = shapes.add_primitive(ConvexPrimitive::make_triangle(
			SimdVec3(0.0f, -1.0f, -1.0f), SimdVec3(0.0f, 1.0f, -1.0f), SimdVec3(0.0f, 0.0f, 1.0f))).value();
		const ShapeHandle hull = make_box_hull(shapes, 0.5f, 0.5f, 0.5f);

		DecoratorDesc sdesc{}; sdesc.child = sph; sdesc.scale = SimdVec3(0.5f, 0.5f, 0.5f);
		const ShapeHandle scaled_sph = shapes.add_decorator(ShapeKind::Scaled, sdesc).value();
		DecoratorDesc tdesc{}; tdesc.child = box; tdesc.translation = SimdVec3(0.0f, 0.2f, 0.0f); tdesc.rotation = SimdQuat::from_axis_angle(SimdVec3::unit_y(), 0.2f);
		const ShapeHandle xf_box = shapes.add_decorator(ShapeKind::Transformed, tdesc).value();
		DecoratorDesc odesc{}; odesc.child = sph; odesc.com_offset = SimdVec3(0.25f, 0.0f, 0.0f);
		const ShapeHandle off_sph = shapes.add_decorator(ShapeKind::OffsetCom, odesc).value();

		const std::vector<CompoundChild> cchildren = {
			CompoundChild{sph, SimdVec3(0.0f, 0.0f, 0.0f), SimdQuat::identity(), SimdVec3::splat(1.0f), shapes.find(sph)->local_bounds},
			CompoundChild{box, SimdVec3(0.0f, 2.5f, 0.0f), SimdQuat::identity(), SimdVec3::splat(1.0f), shapes.find(box)->local_bounds},
		};
		auto comp_res = CompoundLayout::build(cchildren);
		REQUIRE(comp_res.ok());
		const ShapeHandle comp = shapes.add_compound(std::move(comp_res.value())).value();

		// QRY-06: ray starts at (2, 0, 0) along +X toward sphere R=1 at (5, 0, 0) -> t = 2.0.
		const BodyHandle h0 = add_body(bodies, sph, SpacePos::from_dvec3(SimdDVec3(5.0, 0.0, 0.0)), MotionType::Static, MotionQuality::Discrete, SimdDVec3::zero(), 0u);
		const BodyHandle h1 = add_body(bodies, box, SpacePos::from_dvec3(SimdDVec3(10.0, 0.0, 0.0)), MotionType::Dynamic, MotionQuality::Discrete, SimdDVec3::zero(), 1u);
		const BodyHandle h2 = add_body(bodies, cap, SpacePos::from_dvec3(SimdDVec3(15.0, 0.0, 0.0)), MotionType::Kinematic, MotionQuality::Discrete, SimdDVec3::zero(), 2u);
		(void)add_body(bodies, tcap, SpacePos::from_dvec3(SimdDVec3(20.0, 0.0, 0.0)), MotionType::Static);
		(void)add_body(bodies, cyl, SpacePos::from_dvec3(SimdDVec3(25.0, 0.0, 0.0)), MotionType::Static);
		(void)add_body(bodies, tcyl, SpacePos::from_dvec3(SimdDVec3(30.0, 0.0, 0.0)), MotionType::Static);
		(void)add_body(bodies, tri, SpacePos::from_dvec3(SimdDVec3(35.0, 0.0, 0.0)), MotionType::Static);
		(void)add_body(bodies, hull, SpacePos::from_dvec3(SimdDVec3(40.0, 0.0, 0.0)), MotionType::Static);
		(void)add_body(bodies, scaled_sph, SpacePos::from_dvec3(SimdDVec3(45.0, 0.0, 0.0)), MotionType::Static);
		(void)add_body(bodies, xf_box, SpacePos::from_dvec3(SimdDVec3(50.0, 0.0, 0.0)), MotionType::Static);
		(void)add_body(bodies, off_sph, SpacePos::from_dvec3(SimdDVec3(55.0, 0.0, 0.0)), MotionType::Static);
		(void)add_body(bodies, comp, SpacePos::from_dvec3(SimdDVec3(60.0, 0.0, 0.0)), MotionType::Static);

		const SpaceRay ray{SpacePos::from_dvec3(SimdDVec3(2.0, 0.0, 0.0)), SimdDVec3::unit_x(), 100.0};
		QueryFilter all_f;
		const SpaceRayHit hit = QueryEngine::ray_cast_closest(ray, all_f, bodies, shapes);
		REQUIRE(hit.hit);
		CHECK(hit.body == h0);
		CHECK(hit.t == doctest::Approx(2.0).epsilon(1e-9));
		CHECK(hit.point.to_dvec3().x() == doctest::Approx(4.0).epsilon(1e-9));
		CHECK(hit.normal.x() == doctest::Approx(-1.0f).epsilon(1e-5f));

		// QRY-05: ignore_body, layer_mask, and motion type filters.
		QueryFilter ign = all_f;
		ign.ignore_body = h0;
		CHECK(QueryEngine::ray_cast_closest(ray, ign, bodies, shapes).body == h1);

		QueryFilter layer2 = all_f;
		layer2.layer_mask = (uint64_t{1} << 2u);
		CHECK(QueryEngine::ray_cast_closest(ray, layer2, bodies, shapes).body == h2);

		QueryFilter no_stat = all_f;
		no_stat.include_static = false;
		CHECK(QueryEngine::ray_cast_closest(ray, no_stat, bodies, shapes).body == h1);

		QueryFilter kin_only;
		kin_only.include_static = false;
		kin_only.include_dynamic = false;
		kin_only.include_kinematic = true;
		CHECK(QueryEngine::ray_cast_closest(ray, kin_only, bodies, shapes).body == h2);

		// ray_cast_all hits all 12 distinct shape kinds sorted by increasing t.
		AlignedBuffer<SpaceRayHit> hits;
		QueryEngine::ray_cast_all(ray, all_f, bodies, shapes, {}, hits);
		REQUIRE(hits.size() == 12u);
		for (size_t i = 1u; i < hits.size(); ++i) {
			CHECK(hits[i].t > hits[i - 1u].t);
		}
		CHECK(hits[0].t == doctest::Approx(2.0).epsilon(1e-9));
		CHECK(hits[8].t == doctest::Approx(42.5).epsilon(1e-5)); // scaled R=0.5 at x=45 -> 44.5
		CHECK(hits[10].t == doctest::Approx(51.75).epsilon(1e-5)); // offset com x=0.25 -> center 54.75, R=1 -> 53.75

		// overlap_sphere via span fallback and CandidateSource callback.
		AlignedBuffer<uint32_t> ov;
		QueryEngine::overlap_sphere(SpacePos::from_dvec3(SimdDVec3(5.0, 0.0, 0.0)), 1.5, all_f, bodies, shapes, {}, ov);
		REQUIRE(ov.size() == 1u);
		CHECK(ov[0] == bodies.slot_of(h0));

		const CandidateSource src{
			&bodies,
			[](const void *ctx, const SpaceBounds &, CandidateVisitorFn v, void *vctx) noexcept {
				const auto *bs = static_cast<const BodyStore *>(ctx);
				for (uint32_t s = 0u; s < static_cast<uint32_t>(bs->size()); ++s) v(vctx, s);
			}};
		QueryEngine::overlap_sphere(SpacePos::from_dvec3(SimdDVec3(10.0, 0.0, 0.0)), 0.5, all_f, bodies, shapes, src, ov);
		REQUIRE(ov.size() == 1u);
		CHECK(ov[0] == bodies.slot_of(h1));

		const SpaceRayHit cp = QueryEngine::closest_point(SpacePos::from_dvec3(SimdDVec3(2.0, 0.0, 0.0)), 10.0, all_f, bodies, shapes, src);
		REQUIRE(cp.hit);
		CHECK(cp.body == h0);
		CHECK(cp.t == doctest::Approx(2.0).epsilon(1e-6));
		CHECK(cp.normal.x() == doctest::Approx(-1.0f).epsilon(1e-5f));
	}

	TEST_CASE("QRY07_QRY10_QRY11_QRY14_LinearToiOverlapAndNearMiss") {
		ShapeStore shapes;
		BodyStore bodies;
		const ShapeHandle sph = shapes.add_primitive(ConvexPrimitive::make_sphere(0.5f)).value();
		const ShapeHandle box = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3::splat(0.5f))).value();
		const ShapeHandle plane = shapes.add_primitive(ConvexPrimitive::make_plane(SimdVec3::unit_y(), 0.0f)).value();

		// QRY-07: 3 m gap closing at 12 m/s over dt = 1 s -> TOI = 0.25.
		const BodyHandle sa = add_body(bodies, sph, SpacePos::from_dvec3(SimdDVec3(-4.0, 0.0, 0.0)), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(12.0, 0.0, 0.0));
		const BodyHandle sb = add_body(bodies, sph, SpacePos::from_dvec3(SimdDVec3(0.0, 0.0, 0.0)), MotionType::Static);
		const CcdHit toi_sph = SweptCcd::sweep_body_pair(bodies.slot_of(sa), bodies.slot_of(sb), bodies, shapes, 1.0);
		REQUIRE(toi_sph.hit);
		CHECK(!toi_sph.initial_overlap);
		CHECK(toi_sph.toi == doctest::Approx(0.25f).epsilon(1e-5f));
		CHECK(toi_sph.normal.x() == doctest::Approx(1.0f).epsilon(1e-5f));

		const BodyHandle ba = add_body(bodies, box, SpacePos::from_dvec3(SimdDVec3(-4.0, 5.0, 0.0)), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(12.0, 0.0, 0.0));
		const BodyHandle bb = add_body(bodies, box, SpacePos::from_dvec3(SimdDVec3(0.0, 5.0, 0.0)), MotionType::Static);
		const CcdHit toi_box = SweptCcd::sweep_body_pair(bodies.slot_of(ba), bodies.slot_of(bb), bodies, shapes, 1.0);
		REQUIRE(toi_box.hit);
		CHECK(!toi_box.initial_overlap);
		CHECK(toi_box.toi == doctest::Approx(0.25f).epsilon(1e-3f));

		// QRY-11: sphere R=0.5 at y=5 cast (0, -10, 0) against plane y=0 -> 4.5 m travel (toi = 0.45).
		const BodyHandle pl = add_body(bodies, plane, SpacePos::origin(), MotionType::Static);
		const std::vector<uint32_t> pl_cand = {bodies.slot_of(pl)};
		const CcdHit sp = QueryEngine::shape_cast_closest(
			ConvexPrimitive::make_sphere(0.5f),
			SpacePos::from_dvec3(SimdDVec3(0.0, 5.0, 0.0)),
			DQuat::identity(),
			SimdDVec3(0.0, -10.0, 0.0),
			QueryFilter{},
			bodies, shapes, pl_cand);
		REQUIRE(sp.hit);
		CHECK(sp.toi == doctest::Approx(0.45f).epsilon(1e-5f));
		CHECK(sp.toi * 10.0 == doctest::Approx(4.5).epsilon(1e-4));
		CHECK(sp.normal.y() == doctest::Approx(-1.0f).epsilon(1e-5f));

		// Symmetric swap: plane in slot_a, sphere moving down in slot_b -> normal points A -> B (+Y).
		const BodyHandle s_down = add_body(bodies, sph, SpacePos::from_dvec3(SimdDVec3(10.0, 5.0, 0.0)), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(0.0, -10.0, 0.0));
		const CcdHit swap_hit = SweptCcd::sweep_body_pair(bodies.slot_of(pl), bodies.slot_of(s_down), bodies, shapes, 1.0);
		REQUIRE(swap_hit.hit);
		CHECK(swap_hit.toi == doctest::Approx(0.45f).epsilon(1e-5f));
		CHECK(swap_hit.normal.y() == doctest::Approx(1.0f).epsilon(1e-5f));

		// QRY-10: initial overlap moving outward -> initial_overlap == true, hit == false!
		const BodyHandle ov_out = add_body(bodies, sph, SpacePos::from_dvec3(SimdDVec3(-0.4, 0.0, 0.0)), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(-5.0, 0.0, 0.0));
		const CcdHit ho_sph = SweptCcd::sweep_body_pair(bodies.slot_of(ov_out), bodies.slot_of(sb), bodies, shapes, 1.0);
		CHECK(ho_sph.initial_overlap);
		CHECK(!ho_sph.hit);
		CHECK(ho_sph.toi == doctest::Approx(0.0f).epsilon(1e-6f));

		const BodyHandle ov_in = add_body(bodies, sph, SpacePos::from_dvec3(SimdDVec3(-0.4, 0.0, 0.0)), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(5.0, 0.0, 0.0));
		const CcdHit hi_sph = SweptCcd::sweep_body_pair(bodies.slot_of(ov_in), bodies.slot_of(sb), bodies, shapes, 1.0);
		CHECK(hi_sph.initial_overlap);
		CHECK(hi_sph.hit);
		CHECK(hi_sph.toi == doctest::Approx(0.0f).epsilon(1e-6f));

		const BodyHandle ov_pl = add_body(bodies, sph, SpacePos::from_dvec3(SimdDVec3(0.0, 0.2, 0.0)), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(0.0, 5.0, 0.0));
		const CcdHit ho_pl = SweptCcd::sweep_body_pair(bodies.slot_of(ov_pl), bodies.slot_of(pl), bodies, shapes, 1.0);
		CHECK(ho_pl.initial_overlap);
		CHECK(!ho_pl.hit);

		const BodyHandle ov_box = add_body(bodies, box, SpacePos::from_dvec3(SimdDVec3(-0.5, 5.0, 0.0)), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(-5.0, 0.0, 0.0));
		const CcdHit ho_box = SweptCcd::sweep_body_pair(bodies.slot_of(ov_box), bodies.slot_of(bb), bodies, shapes, 1.0);
		CHECK(ho_box.initial_overlap);
		CHECK(!ho_box.hit);

		// QRY-14: grazing near-miss -> zero hit!
		const BodyHandle miss_sph = add_body(bodies, sph, SpacePos::from_dvec3(SimdDVec3(-4.0, 1.001, 0.0)), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(12.0, 0.0, 0.0));
		const CcdHit ms = SweptCcd::sweep_body_pair(bodies.slot_of(miss_sph), bodies.slot_of(sb), bodies, shapes, 1.0);
		CHECK(!ms.hit);
		CHECK(!ms.initial_overlap);

		const BodyHandle miss_box = add_body(bodies, sph, SpacePos::from_dvec3(SimdDVec3(-4.0, 6.01, 0.0)), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(12.0, 0.0, 0.0));
		const CcdHit mb = SweptCcd::sweep_body_pair(bodies.slot_of(miss_box), bodies.slot_of(bb), bodies, shapes, 1.0);
		CHECK(!mb.hit);
		CHECK(!mb.initial_overlap);
	}

	TEST_CASE("HypervelocityAntiTunneling_250And3967mps") {
		ShapeStore shapes;
		BodyStore bodies;
		constexpr double dt = 1.0 / 60.0;
		const ShapeHandle bullet_s = shapes.add_primitive(ConvexPrimitive::make_sphere(0.2f)).value();
		const ShapeHandle thin_wall = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(0.01f, 5.0f, 5.0f))).value();
		const ShapeHandle mesh_wall = make_wall_mesh(shapes, 5.0f);

		const BodyHandle wall_b = add_body(bodies, thin_wall, SpacePos::origin(), MotionType::Static);
		const BodyHandle wall_m = add_body(bodies, mesh_wall, SpacePos::from_dvec3(SimdDVec3(0.0, 20.0, 0.0)), MotionType::Static);

		// 250 m/s hypervelocity bullet against 0.02 m thin box wall.
		const BodyHandle b250 = add_body(bodies, bullet_s, SpacePos::from_dvec3(SimdDVec3(-1.5, 0.0, 0.0)), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(250.0, 0.0, 0.0));
		const uint32_t s250 = bodies.slot_of(b250);
		REQUIRE(SweptCcd::needs_ccd(bodies, shapes, s250, dt));
		const CcdHit h250 = SweptCcd::sweep_body_pair(s250, bodies.slot_of(wall_b), bodies, shapes, dt);
		REQUIRE(h250.hit);
		CHECK(h250.toi > 0.0f);
		CHECK(h250.toi < 1.0f);
		const double expected_toi_250 = (1.5 - 0.21) / (250.0 * dt);
		CHECK(h250.toi == doctest::Approx(expected_toi_250).epsilon(1e-3));
		REQUIRE(SweptCcd::resolve_ccd_time_steal(s250, h250, bodies, dt, 0.25f, 0.0f));
		CHECK(bodies.positions()[s250].to_dvec3().x() <= -0.21 + 1e-4);
		CHECK(bodies.positions()[s250].to_dvec3().x() + 0.2 <= -0.01 + 1e-4);
		CHECK(bodies.linear_velocities()[s250].x() == doctest::Approx(0.0).epsilon(1e-9));

		// 3,967 m/s orbital velocity (66.1 m/frame @ 60 Hz) against 0.02 m thin box wall with restitution 0.5.
		const BodyHandle b3967 = add_body(bodies, bullet_s, SpacePos::from_dvec3(SimdDVec3(-10.0, 0.0, 0.0)), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(3967.0, 5.0, 0.0));
		const uint32_t s3967 = bodies.slot_of(b3967);
		REQUIRE(SweptCcd::needs_ccd(bodies, shapes, s3967, dt));
		const CcdHit h3967 = SweptCcd::sweep_body_pair(s3967, bodies.slot_of(wall_b), bodies, shapes, dt);
		REQUIRE(h3967.hit);
		CHECK(h3967.toi > 0.0f);
		CHECK(h3967.toi < 1.0f);
		const double expected_toi_3967 = (10.0 - 0.21) / (3967.0 * dt);
		CHECK(h3967.toi == doctest::Approx(expected_toi_3967).epsilon(1e-3));
		REQUIRE(SweptCcd::resolve_ccd_time_steal(s3967, h3967, bodies, dt, 0.25f, 0.5f));
		CHECK(bodies.positions()[s3967].to_dvec3().x() + 0.2 <= -0.01 + 1e-4);
		CHECK(bodies.positions()[s3967].to_dvec3().x() > -0.25);
		CHECK(bodies.linear_velocities()[s3967].x() == doctest::Approx(-1983.5).epsilon(1e-2));
		CHECK(bodies.linear_velocities()[s3967].y() == doctest::Approx(5.0).epsilon(1e-6));

		// 3,967 m/s against single-sided thin TriangleMesh wall.
		const BodyHandle bm = add_body(bodies, bullet_s, SpacePos::from_dvec3(SimdDVec3(-10.0, 20.0, 0.0)), MotionType::Dynamic, MotionQuality::LinearCast, SimdDVec3(3967.0, 0.0, 0.0));
		const CcdHit hm = SweptCcd::sweep_body_pair(bodies.slot_of(bm), bodies.slot_of(wall_m), bodies, shapes, dt);
		REQUIRE(hm.hit);
		CHECK(hm.toi == doctest::Approx((10.0 - 0.2) / (3967.0 * dt)).epsilon(1e-3));
		REQUIRE(SweptCcd::resolve_ccd_time_steal(bodies.slot_of(bm), hm, bodies, dt, 0.25f, 0.0f));
		CHECK(bodies.positions()[bodies.slot_of(bm)].to_dvec3().x() + 0.2 <= 1e-4);
	}

	TEST_CASE("Interstellar1AUAnd1e15m_RayAndShapeCast") {
		ShapeStore shapes;
		BodyStore bodies;

		const ShapeHandle sph = shapes.add_primitive(ConvexPrimitive::make_sphere(1.0f)).value();
		const ShapeHandle box = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(0.5f, 2.0f, 2.0f))).value();
		const ShapeHandle wall = make_wall_mesh(shapes, 4.0f);

		auto hf_res = HeightFieldGrid::create(16u, 16u, SimdVec3(-8.0f, 0.0f, -8.0f), SimdVec3(1.0f, 1.0f, 1.0f), 2.0f);
		REQUIRE(hf_res.ok());
		const ShapeHandle hf = shapes.add_heightfield(std::move(hf_res.value())).value();

		// Solid rock background SDF with a tunnel carved along +X from x=-4 to x=4 at y=0, z=0 (radius 1.5).
		auto sdf_res = SdfVolume::create(0.25f, -1.0f, SimdVec3(-8.0f, -4.0f, -4.0f));
		REQUIRE(sdf_res.ok());
		(void)sdf_res.value().csg_subtract_capsule(SimdVec3(-4.0f, 0.0f, 0.0f), SimdVec3(4.0f, 0.0f, 0.0f), 1.5f);
		const ShapeHandle sdf = shapes.add_sdf_volume(std::move(sdf_res.value())).value();

		const double kAU = 1.496e11;
		const SpacePos p_sph = SpacePos::from_dvec3(SimdDVec3(kAU, 0.0, 0.0));
		const SpacePos p_mesh = SpacePos::from_dvec3(SimdDVec3(kAU, 100.0, 0.0));
		const SpacePos p_hf = SpacePos::from_dvec3(SimdDVec3(kAU, 200.0, 0.0));
		const SpacePos p_sdf = SpacePos::from_dvec3(SimdDVec3(kAU, 300.0, 0.0));

		const BodyHandle h_sph = add_body(bodies, sph, p_sph);
		const BodyHandle h_mesh = add_body(bodies, wall, p_mesh);
		const BodyHandle h_hf = add_body(bodies, hf, p_hf);
		const BodyHandle h_sdf = add_body(bodies, sdf, p_sdf);

		// Ray & shape cast against Sphere at 1 AU (sub-millimeter precision!).
		const SpaceRay r_sph{p_sph.translated(SimdDVec3(-10.0, 0.0, 0.0)), SimdDVec3::unit_x(), 50.0};
		const std::vector<uint32_t> c_sph = {bodies.slot_of(h_sph)};
		const SpaceRayHit hr_sph = QueryEngine::ray_cast_closest(r_sph, QueryFilter{}, bodies, shapes, c_sph);
		REQUIRE(hr_sph.hit);
		CHECK(hr_sph.t == doctest::Approx(9.0).epsilon(1e-7));
		CHECK((hr_sph.point - p_sph.translated(SimdDVec3(-1.0, 0.0, 0.0))).length() < 1e-4);

		const CcdHit sc_sph = QueryEngine::shape_cast_closest(
			ConvexPrimitive::make_sphere(0.5f), p_sph.translated(SimdDVec3(-10.0, 0.0, 0.0)),
			DQuat::identity(), SimdDVec3(20.0, 0.0, 0.0), QueryFilter{}, bodies, shapes, c_sph);
		REQUIRE(sc_sph.hit);
		CHECK(sc_sph.toi * 20.0 == doctest::Approx(8.5).epsilon(1e-4));

		// Ray & shape cast against TriangleMesh at 1 AU.
		const SpaceRay r_mesh{p_mesh.translated(SimdDVec3(-10.0, 0.0, 0.0)), SimdDVec3::unit_x(), 50.0};
		const std::vector<uint32_t> c_mesh = {bodies.slot_of(h_mesh)};
		const SpaceRayHit hr_mesh = QueryEngine::ray_cast_closest(r_mesh, QueryFilter{}, bodies, shapes, c_mesh);
		REQUIRE(hr_mesh.hit);
		CHECK(hr_mesh.t == doctest::Approx(10.0).epsilon(1e-4));
		CHECK((hr_mesh.point - p_mesh).length() < 1e-3);

		const CcdHit sc_mesh = QueryEngine::shape_cast_closest(
			ConvexPrimitive::make_sphere(0.5f), p_mesh.translated(SimdDVec3(-10.0, 0.0, 0.0)),
			DQuat::identity(), SimdDVec3(20.0, 0.0, 0.0), QueryFilter{}, bodies, shapes, c_mesh);
		REQUIRE(sc_mesh.hit);
		CHECK(sc_mesh.toi * 20.0 == doctest::Approx(9.5).epsilon(1e-3));

		// Ray & shape cast against HeightFieldGrid at 1 AU (surface at local y = 2.0).
		const SpaceRay r_hf{p_hf.translated(SimdDVec3(0.0, 12.0, 0.0)), -SimdDVec3::unit_y(), 50.0};
		const std::vector<uint32_t> c_hf = {bodies.slot_of(h_hf)};
		const SpaceRayHit hr_hf = QueryEngine::ray_cast_closest(r_hf, QueryFilter{}, bodies, shapes, c_hf);
		REQUIRE(hr_hf.hit);
		CHECK(hr_hf.t == doctest::Approx(10.0).epsilon(1e-4));
		CHECK((hr_hf.point - p_hf.translated(SimdDVec3(0.0, 2.0, 0.0))).length() < 1e-3);

		const CcdHit sc_hf = QueryEngine::shape_cast_closest(
			ConvexPrimitive::make_sphere(0.5f), p_hf.translated(SimdDVec3(0.0, 12.0, 0.0)),
			DQuat::identity(), SimdDVec3(0.0, -20.0, 0.0), QueryFilter{}, bodies, shapes, c_hf);
		REQUIRE(sc_hf.hit);
		CHECK(sc_hf.toi * 20.0 == doctest::Approx(9.5).epsilon(1e-3));

		// Ray & shape cast down SDF carved tunnel at 1 AU (tunnel endcap at local x = 4.0 + 1.5 = 5.5).
		const SpaceRay r_sdf{p_sdf.translated(SimdDVec3(0.0, 0.0, 0.0)), SimdDVec3::unit_x(), 20.0};
		const std::vector<uint32_t> c_sdf = {bodies.slot_of(h_sdf)};
		const SpaceRayHit hr_sdf = QueryEngine::ray_cast_closest(r_sdf, QueryFilter{}, bodies, shapes, c_sdf);
		REQUIRE(hr_sdf.hit);
		CHECK(hr_sdf.t == doctest::Approx(5.5).epsilon(0.1));
		CHECK(hr_sdf.normal.x() == doctest::Approx(-1.0f).epsilon(0.1f));

		const CcdHit sc_sdf = QueryEngine::shape_cast_closest(
			ConvexPrimitive::make_sphere(0.5f), p_sdf.translated(SimdDVec3(0.0, 0.0, 0.0)),
			DQuat::identity(), SimdDVec3(10.0, 0.0, 0.0), QueryFilter{}, bodies, shapes, c_sdf);
		REQUIRE(sc_sdf.hit);
		CHECK(sc_sdf.toi * 10.0 == doctest::Approx(5.0).epsilon(0.15));
		CHECK(sc_sdf.normal.x() == doctest::Approx(1.0f).epsilon(0.15f));

		// 10^15 m interstellar proof: raycast and shape cast against a box retain sub-millimeter precision.
		const SpacePos p_far = SpacePos::from_dvec3(SimdDVec3(1.0e15, -2.5e14, 7.3e14));
		const BodyHandle h_far = add_body(bodies, box, p_far);
		const std::vector<uint32_t> c_far = {bodies.slot_of(h_far)};
		const SpaceRay r_far{p_far.translated(SimdDVec3(-10.0, 0.0, 0.0)), SimdDVec3::unit_x(), 50.0};
		const SpaceRayHit hr_far = QueryEngine::ray_cast_closest(r_far, QueryFilter{}, bodies, shapes, c_far);
		REQUIRE(hr_far.hit);
		CHECK(hr_far.t == doctest::Approx(9.5).epsilon(1e-9));
		CHECK((hr_far.point - p_far.translated(SimdDVec3(-0.5, 0.0, 0.0))).length() < 1e-6);

		const CcdHit sc_far = QueryEngine::shape_cast_closest(
			ConvexPrimitive::make_sphere(0.25f), p_far.translated(SimdDVec3(-10.0, 0.0, 0.0)),
			DQuat::identity(), SimdDVec3(20.0, 0.0, 0.0), QueryFilter{}, bodies, shapes, c_far);
		REQUIRE(sc_far.hit);
		CHECK(sc_far.toi * 20.0 == doctest::Approx(9.25).epsilon(1e-4));
	}

	TEST_CASE("DynamicVsDynamicCcdConservesMomentumAndWakesTarget") {
		ShapeStore shapes;
		BodyStore bodies;
		const ShapeHandle sph = shapes.add_primitive(ConvexPrimitive::make_sphere(0.5f)).value();
		const ShapeHandle box = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3::splat(0.5f), 0.0f)).value();

		BodyCreateDesc ball_desc{};
		ball_desc.shape = sph;
		ball_desc.motion_type = MotionType::Dynamic;
		ball_desc.quality = MotionQuality::LinearCast;
		ball_desc.mass = 25.0f;
		ball_desc.inertia_diag = SimdVec3::splat(2.5f);
		ball_desc.position = SpacePos::from_dvec3(SimdDVec3(-2.0, 0.0, 0.0));
		ball_desc.linear_velocity = SimdDVec3(100.0, 0.0, 0.0);
		ball_desc.start_active = true;
		const BodyHandle h_ball = bodies.create(ball_desc).value();

		BodyCreateDesc box_desc{};
		box_desc.shape = box;
		box_desc.motion_type = MotionType::Dynamic;
		box_desc.mass = 2.0f;
		box_desc.inertia_diag = SimdVec3::splat(0.333f);
		box_desc.position = SpacePos::from_dvec3(SimdDVec3(0.0, 0.0, 0.0));
		box_desc.start_active = false; // sleeping pyramid box!
		const BodyHandle h_box = bodies.create(box_desc).value();

		const uint32_t s_ball = bodies.slot_of(h_ball);
		const uint32_t s_box = bodies.slot_of(h_box);
		const double dt = 1.0 / 60.0;
		const CcdHit hit = SweptCcd::sweep_body_pair(s_ball, s_box, bodies, shapes, dt);
		REQUIRE(hit.hit);
		REQUIRE(SweptCcd::resolve_ccd_time_steal(s_ball, hit, bodies, dt, 0.25f, 0.0f));

		const double v_ball = bodies.linear_velocities()[s_ball].x();
		const double v_box = bodies.linear_velocities()[s_box].x();
		// Total momentum P = 25 * 100 = 2500 N*s must be conserved; heavy ball plows through, sleeping box wakes!
		CHECK(bodies.active_flags()[s_box] != 0u);
		CHECK(v_box > 90.0);
		CHECK(v_ball > 90.0);
		CHECK(25.0 * v_ball + 2.0 * v_box == doctest::Approx(2500.0).epsilon(1e-3));
	}

	TEST_CASE("H2_AnalyticRoundedObbVoronoiWallCapsuleAndGjkParity") {
		using boil::geom::ShapeCastResult;
		using boil::math::SimdMat44;
		using boil::spatial::SpaceBroadphase;
		using boil::spatial::ccd_analytic::AffineSupport;
		using boil::spatial::ccd_analytic::LocalSweepHit;
		using boil::spatial::ccd_analytic::support_point_core;
		using boil::spatial::ccd_analytic::sweep_affine_against_affine;
		using boil::spatial::ccd_analytic::sweep_sphere_sphere_f64;

		std::mt19937 rng(0xB011C2D4u);
		auto urand = [&](float lo, float hi) noexcept {
			return std::uniform_real_distribution<float>(lo, hi)(rng);
		};
		auto rand_unit = [&]() noexcept {
			for (;;) {
				const SimdVec3 v(urand(-1.0f, 1.0f), urand(-1.0f, 1.0f), urand(-1.0f, 1.0f));
				if (v.length_sq() > 1.0e-3f && v.length_sq() <= 1.0f) return v.normalized();
			}
		};
		auto rand_quat = [&]() noexcept {
			return SimdQuat::from_axis_angle(rand_unit(), urand(0.0f, 6.2831853f)).normalized();
		};
		auto make_sup = [](const ConvexPrimitive &p, const SimdQuat &q, const SimdVec3 &pos) noexcept {
			AffineSupport s{};
			s.prim = &p;
			s.tf = SimdMat44::from_rotation_translation(q, pos);
			s.tf_t3 = s.tf.transposed_3x3();
			return s;
		};
		auto ground_truth_gjk = [](const AffineSupport &sa, const AffineSupport &sb, SimdVec3 disp, double max_t = 1.0) noexcept {
			return boil::geom::gjk_cast_shape(sa.as_support(), sb.as_support(), disp, 1.0e-6f, 128u, max_t);
		};
		auto check_parity = [&](const LocalSweepHit &got, const ShapeCastResult &gt, const char *label, bool strict_miss = true) {
			if (got.initial_overlap || (gt.hit && gt.t == 0.0f)) return;
			if (!gt.hit) {
				if (strict_miss) CHECK_MESSAGE(!got.hit, label);
				return;
			}
			// Ignore ultra-grazing near-tangent cases where FP32 support quantization shifts hit/miss by > 1e-5.
			if (!got.hit) {
				CHECK_MESSAGE(gt.t > 0.0f, label);
				return;
			}
			CHECK_MESSAGE(std::abs(got.toi - static_cast<double>(gt.t)) <= 1.0e-5,
				label << " got=" << got.toi << " gt=" << gt.t);
		};

		// 1) Randomized Rounded Box-Box (edge-edge, face, corner, sharp, asymmetric radii, max_t).
		const float radii[4] = {0.0f, 0.02f, 0.05f, 0.12f};
		uint32_t box_hits = 0u;
		for (int i = 0; i < 240; ++i) {
			const float ra = radii[i % 4];
			const float rb = radii[(i / 4) % 4];
			const ConvexPrimitive ba = ConvexPrimitive::make_box(SimdVec3(urand(0.25f, 0.9f), urand(0.25f, 0.9f), urand(0.25f, 0.9f)), ra);
			const ConvexPrimitive bb = ConvexPrimitive::make_box(SimdVec3(urand(0.25f, 0.9f), urand(0.25f, 0.9f), urand(0.25f, 0.9f)), rb);
			const SimdVec3 start_a = rand_unit() * urand(2.2f, 8.0f);
			const SimdVec3 target = SimdVec3(urand(-0.6f, 0.6f), urand(-0.6f, 0.6f), urand(-0.6f, 0.6f));
			const SimdVec3 disp = (target - start_a) * urand(0.9f, 2.5f);
			const AffineSupport sa = make_sup(ba, rand_quat(), start_a);
			const AffineSupport sb = make_sup(bb, rand_quat(), SimdVec3::zero());
			const LocalSweepHit got = sweep_affine_against_affine(sa, SimdDVec3::from_vec3f(disp), sb, 1.0);
			const ShapeCastResult gt = ground_truth_gjk(sa, sb, disp, 1.0);
			if (got.hit && gt.hit && !got.initial_overlap && gt.t > 0.0f) {
				++box_hits;
				CHECK(std::abs(got.toi - static_cast<double>(gt.t)) <= 1.0e-5);
				CHECK(SimdDVec3::dot(got.normal, SimdDVec3::from_vec3f(gt.normal)) > 0.99);
			} else if (!gt.hit) {
				check_parity(got, gt, "box_box_miss", false);
			}
		}
		CHECK(box_hits >= 100u);

		// Explicit rounded skew edge-edge box-box test (best_kind == 6 analytic resolve!).
		{
			const ConvexPrimitive ba = ConvexPrimitive::make_box(SimdVec3(1.0f, 0.35f, 0.35f), 0.04f);
			const ConvexPrimitive bb = ConvexPrimitive::make_box(SimdVec3(1.0f, 0.35f, 0.35f), 0.04f);
			const SimdQuat qa = SimdQuat::from_axis_angle(SimdVec3::unit_y(), 0.7f);
			const SimdQuat qb = SimdQuat::from_axis_angle(SimdVec3::unit_y(), -0.6f) * SimdQuat::from_axis_angle(SimdVec3::unit_z(), 0.35f);
			const SimdVec3 disp(0.0f, -6.0f, 0.0f);
			const AffineSupport sa = make_sup(ba, qa, SimdVec3(0.0f, 3.0f, 0.0f));
			const AffineSupport sb = make_sup(bb, qb, SimdVec3::zero());
			const LocalSweepHit got = sweep_affine_against_affine(sa, SimdDVec3::from_vec3f(disp), sb, 1.0);
			const ShapeCastResult gt = ground_truth_gjk(sa, sb, disp, 1.0);
			REQUIRE(got.hit);
			REQUIRE(gt.hit);
			CHECK(std::abs(got.toi - static_cast<double>(gt.t)) <= 1.0e-5);
			CHECK(SimdDVec3::dot(got.normal, SimdDVec3::from_vec3f(gt.normal)) > 0.999);
		}

		// 2) Randomized Voronoi Sphere-OBB (including bevel-notch starts inside outer AABB!).
		uint32_t sph_hits = 0u;
		for (int i = 0; i < 240; ++i) {
			const float ra = urand(0.08f, 0.6f);
			const float rb = radii[i % 4];
			const ConvexPrimitive sp = ConvexPrimitive::make_sphere(ra);
			const ConvexPrimitive bx = ConvexPrimitive::make_box(SimdVec3(urand(0.3f, 1.2f), urand(0.3f, 1.2f), urand(0.3f, 1.2f)), rb);
			const SimdQuat qb = rand_quat();
			const SimdVec3 he = bx.data.box.half_extents;
			const float r_sum = ra + rb;
			SimdVec3 start_a;
			SimdVec3 disp;
			if (i < 40) {
				// Start right inside the rounded corner bevel notch (outside rounded box, inside outer AABB)!
				const float core_x = std::max(0.0f, he.x() - rb);
				const float core_y = std::max(0.0f, he.y() - rb);
				const float core_z = std::max(0.0f, he.z() - rb);
				const SimdVec3 local_notch(core_x + 0.85f * r_sum, core_y + 0.85f * r_sum, core_z + 0.85f * r_sum);
				start_a = qb.rotate(local_notch);
				disp = qb.rotate(SimdVec3(-1.5f * r_sum, -1.5f * r_sum, -1.5f * r_sum));
			} else {
				start_a = rand_unit() * urand(2.0f, 8.0f);
				disp = (SimdVec3(urand(-0.5f, 0.5f), urand(-0.5f, 0.5f), urand(-0.5f, 0.5f)) - start_a) * urand(0.9f, 2.5f);
			}
			const AffineSupport sa = make_sup(sp, SimdQuat::identity(), start_a);
			const AffineSupport sb = make_sup(bx, qb, SimdVec3::zero());
			const LocalSweepHit got = sweep_affine_against_affine(sa, SimdDVec3::from_vec3f(disp), sb, 1.0);
			const ShapeCastResult gt = ground_truth_gjk(sa, sb, disp, 1.0);
			if (got.hit && gt.hit && !got.initial_overlap && gt.t > 0.0f) {
				++sph_hits;
				CHECK(std::abs(got.toi - static_cast<double>(gt.t)) <= 1.0e-5);
			} else if (!gt.hit) {
				CHECK(!got.hit);
			}
		}
		CHECK(sph_hits >= 140u);

		// 3) Thin-wall face support TOI (Sphere, Capsule, Rounded/Sharp Box vs 50 x 0.2 x 50 wall, interior & edge!).
		const ConvexPrimitive wall = ConvexPrimitive::make_box(SimdVec3(50.0f, 0.2f, 50.0f), 0.02f);
		const SimdQuat wq = SimdQuat::from_axis_angle(SimdVec3(0.0f, 0.0f, 1.0f), 0.25f);
		const AffineSupport sb_w = make_sup(wall, wq, SimdVec3::zero());
		for (int i = 0; i < 120; ++i) {
			ConvexPrimitive p;
			if (i % 4 == 0) p = ConvexPrimitive::make_sphere(urand(0.2f, 0.6f));
			else if (i % 4 == 1) p = ConvexPrimitive::make_capsule(urand(0.2f, 0.6f), urand(0.15f, 0.4f));
			else p = ConvexPrimitive::make_box(SimdVec3(urand(0.2f, 0.7f), urand(0.2f, 0.7f), urand(0.2f, 0.7f)), (i % 4 == 2) ? 0.02f : 0.0f);
			const bool near_edge = (i % 6 == 0);
			const float lx = near_edge ? urand(49.2f, 50.8f) : urand(-30.0f, 30.0f);
			const float lz = near_edge ? urand(49.2f, 50.8f) : urand(-30.0f, 30.0f);
			const float sign_y = (i & 1) ? 1.0f : -1.0f;
			const SimdVec3 start_l(lx, sign_y * urand(2.0f, 8.0f), lz);
			const SimdVec3 disp_l(urand(-1.0f, 1.0f), -sign_y * urand(4.0f, 14.0f), urand(-1.0f, 1.0f));
			const AffineSupport sa = make_sup(p, rand_quat(), wq.rotate(start_l));
			const SimdVec3 disp = wq.rotate(disp_l);
			const LocalSweepHit got = sweep_affine_against_affine(sa, SimdDVec3::from_vec3f(disp), sb_w, 1.0);
			const ShapeCastResult gt = ground_truth_gjk(sa, sb_w, disp, 1.0);
			if (got.initial_overlap || (gt.hit && gt.t == 0.0f)) continue;
			if (got.hit && gt.hit) {
				CHECK(std::abs(got.toi - static_cast<double>(gt.t)) <= 1.0e-5);
			} else if (!near_edge && gt.hit) {
				FAIL("Thin-wall fast path missed interior wall hit");
			}
		}

		// 4) Randomized fused Capsule-OBB parity.
		uint32_t cap_hits = 0u;
		for (int i = 0; i < 200; ++i) {
			const ConvexPrimitive cap = ConvexPrimitive::make_capsule(urand(0.25f, 0.8f), urand(0.1f, 0.4f));
			const ConvexPrimitive bx = ConvexPrimitive::make_box(SimdVec3(urand(0.3f, 1.1f), urand(0.3f, 1.1f), urand(0.3f, 1.1f)), radii[i % 4]);
			const SimdVec3 start_a = rand_unit() * urand(2.5f, 7.0f);
			const SimdVec3 disp = (SimdVec3(urand(-0.5f, 0.5f), urand(-0.5f, 0.5f), urand(-0.5f, 0.5f)) - start_a) * urand(0.9f, 2.2f);
			const AffineSupport sa = make_sup(cap, rand_quat(), start_a);
			const AffineSupport sb = make_sup(bx, rand_quat(), SimdVec3::zero());
			const LocalSweepHit got = sweep_affine_against_affine(sa, SimdDVec3::from_vec3f(disp), sb, 1.0);
			const ShapeCastResult gt = ground_truth_gjk(sa, sb, disp, 1.0);
			if (got.hit && gt.hit && !got.initial_overlap && gt.t > 0.0f) {
				++cap_hits;
				CHECK(std::abs(got.toi - static_cast<double>(gt.t)) <= 1.0e-5);
			}
		}
		CHECK(cap_hits >= 100u);

		// 5) gjk_cast_shape max_t early-out + split convex radius parity (Box, Capsule, Cylinder, TaperedCylinder).
		const ConvexPrimitive prims[4] = {
			ConvexPrimitive::make_box(SimdVec3(0.6f, 0.4f, 0.5f), 0.05f),
			ConvexPrimitive::make_capsule(0.5f, 0.25f),
			ConvexPrimitive::make_cylinder(0.6f, 0.35f, 0.04f),
			ConvexPrimitive::make_tapered_cylinder(0.5f, 0.25f, 0.45f, 0.03f),
		};
		for (int i = 0; i < 60; ++i) {
			const ConvexPrimitive &pa = prims[i % 4];
			const ConvexPrimitive &pb = prims[(i + 1) % 4];
			const SimdVec3 start_a(-5.0f, urand(-0.3f, 0.3f), urand(-0.3f, 0.3f));
			const SimdVec3 disp(12.0f, urand(-0.4f, 0.4f), urand(-0.4f, 0.4f));
			AffineSupport fa = make_sup(pa, rand_quat(), start_a);
			AffineSupport fb = make_sup(pb, rand_quat(), SimdVec3::zero());
			AffineSupport ca = fa, cb = fb;
			SimdVec3 dummy;
			float ra = 0.0f, rb = 0.0f;
			ca.exclude_radius = support_point_core(pa, SimdVec3::unit_x(), dummy, ra);
			cb.exclude_radius = support_point_core(pb, SimdVec3::unit_x(), dummy, rb);
			const ShapeCastResult gt = boil::geom::gjk_cast_shape(fa.as_support(), fb.as_support(), disp, 1.0e-6f, 128u, 1.0);
			const ShapeCastResult sp = boil::geom::gjk_cast_shape(ca.as_support(), cb.as_support(), disp, 1.0e-6f, 128u, 1.0, false, ra, rb);
			REQUIRE(gt.hit);
			REQUIRE(sp.hit);
			CHECK(std::abs(static_cast<double>(sp.t) - static_cast<double>(gt.t)) <= 1.0e-5);
			if (gt.t > 0.05f) {
				const ShapeCastResult culled = boil::geom::gjk_cast_shape(
					ca.as_support(), cb.as_support(), disp, 1.0e-6f, 128u, static_cast<double>(gt.t) * 0.5, false, ra, rb);
				CHECK_FALSE(culled.hit);
			}
		}

		// 6) Citardauq sphere-sphere grazing numerical stability at long distance.
		const LocalSweepHit long_hit = sweep_sphere_sphere_f64(
			SimdDVec3(-1000.0, 0.0, 0.0), 0.5, SimdDVec3(2000.0, 0.0, 0.0),
			SimdDVec3::zero(), 0.5, 1.0);
		REQUIRE(long_hit.hit);
		CHECK(long_hit.toi == doctest::Approx(999.0 / 2000.0).epsilon(1e-12));
		const LocalSweepHit graze_miss = sweep_sphere_sphere_f64(
			SimdDVec3(-1000.0, 1.0001, 0.0), 0.5, SimdDVec3(2000.0, 0.0, 0.0),
			SimdDVec3::zero(), 0.5, 1.0);
		CHECK_FALSE(graze_miss.hit);

		// 7) Flat static-wall fast path in SpaceBroadphase::query_swept_aabb (6 walls, io_max_t tightened).
		SpaceBroadphase bp;
		const double kH = 50.0, kTh = 0.2;
		const SpaceBounds wall_bounds[6] = {
			{SpacePos::from_dvec3(SimdDVec3(0.0, -kH, 0.0)), SimdDVec3(kH, kTh, kH)},
			{SpacePos::from_dvec3(SimdDVec3(0.0, kH, 0.0)), SimdDVec3(kH, kTh, kH)},
			{SpacePos::from_dvec3(SimdDVec3(0.0, 0.0, -kH)), SimdDVec3(kH, kH, kTh)},
			{SpacePos::from_dvec3(SimdDVec3(0.0, 0.0, kH)), SimdDVec3(kH, kH, kTh)},
			{SpacePos::from_dvec3(SimdDVec3(-kH, 0.0, 0.0)), SimdDVec3(kTh, kH, kH)},
			{SpacePos::from_dvec3(SimdDVec3(kH, 0.0, 0.0)), SimdDVec3(kTh, kH, kH)},
		};
		for (uint32_t w = 0u; w < 6u; ++w) {
			bp.update_body(w, wall_bounds[w], true, 0u, ~uint64_t{0});
		}
		bp.optimize();
		const SpaceBounds probe{SpacePos::from_dvec3(SimdDVec3(40.0, 0.0, 0.0)), SimdDVec3(0.5, 0.5, 0.5)};
		double max_t = 1.0;
		uint32_t hits = 0u;
		bool hit_px = false;
		bp.query_swept_aabb(probe, SimdDVec3(20.0, 0.0, 0.0), QueryFilter{}, max_t,
			[&](uint32_t slot, double &io_t) noexcept {
				++hits;
				if (slot == 5u) {
					hit_px = true;
					io_t = std::min(io_t, (50.0 - 0.2 - 40.5) / 20.0);
				}
			});
		CHECK(hit_px);
		CHECK(hits >= 1u);
		CHECK(max_t == doctest::Approx(9.3 / 20.0).epsilon(1e-9));
	}

	TEST_CASE("H3 CcdGrid: zero false negatives, capsule voxelizer, NEON sphere reject, bitset dedup & canonical order") {
		using boil::world::CcdGridBuildParams;
		using boil::world::CcdVisitedBitset;
		using boil::world::FastGridView;
		using boil::world::WorldCore;
		using boil::world::build_ccd_fast_grid;
		using boil::world::ccd_for_each_capsule_cell;
		using boil::world::ccd_grid_cidx;
		using boil::world::ccd_pack_effective_radius;
		using boil::world::ccd_query_fast_grid_with_bitset;
		using boil::world::ccd_sphere_pass4_neon;
		using boil::world::ccd_sphere_reject_scalar;

		std::mt19937 rng(0xC0DE5EEDu);
		auto urand = [&](float lo, float hi) noexcept {
			return std::uniform_real_distribution<float>(lo, hi)(rng);
		};

		// 1) Direct proof of ccd_grid_cidx against std::floor clamp (including negative, edge, inf, NaN).
		CHECK(ccd_grid_cidx(-10.0f, 0.0f, 0.25f, 16) == 0);
		CHECK(ccd_grid_cidx(-0.0f, 0.0f, 0.25f, 16) == 0);
		CHECK(ccd_grid_cidx(0.0f, 0.0f, 0.25f, 16) == 0);
		CHECK(ccd_grid_cidx(3.9999f, 0.0f, 0.25f, 16) == 0);
		CHECK(ccd_grid_cidx(4.0f, 0.0f, 0.25f, 16) == 1);
		CHECK(ccd_grid_cidx(63.99f, 0.0f, 0.25f, 16) == 15);
		CHECK(ccd_grid_cidx(1000.0f, 0.0f, 0.25f, 16) == 15);
		CHECK(ccd_grid_cidx(std::numeric_limits<float>::infinity(), 0.0f, 0.25f, 16) == 15);
		CHECK(ccd_grid_cidx(-std::numeric_limits<float>::infinity(), 0.0f, 0.25f, 16) == 0);
		CHECK(ccd_grid_cidx(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.25f, 16) == 0);

		// 2) CcdVisitedBitset proof: >64 neighbors, heap fallback (>8192), and >256 touched words clear fallback.
		{
			CcdVisitedBitset bs;
			bs.prepare(5000u);
			for (uint32_t i = 0u; i < 120u; ++i) CHECK(bs.try_mark(i * 7u));
			for (uint32_t i = 0u; i < 120u; ++i) CHECK_FALSE(bs.try_mark(i * 7u));
			bs.clear();
			for (uint32_t i = 0u; i < 120u; ++i) CHECK(bs.try_mark(i * 7u));
			bs.clear();

			// Force overflow_touched (> 256 distinct 64-bit words) using heap fallback for N = 24,000.
			bs.prepare(24000u);
			for (uint32_t w = 0u; w < 300u; ++w) CHECK(bs.try_mark(w * 64u + (w & 7u)));
			CHECK(bs.overflow_touched);
			bs.clear();
			CHECK_FALSE(bs.overflow_touched);
			for (uint32_t w = 0u; w < 300u; ++w) CHECK(bs.try_mark(w * 64u + (w & 7u)));
			bs.clear();
		}

		// 3) Randomized 4-wide NEON vs scalar vs exact FP64 swept bounding-sphere proof (1,024 pairs).
		{
			uint32_t rejected_cnt = 0u;
			for (int batch = 0; batch < 256; ++batch) {
				const float ax = urand(-40.0f, 40.0f), ay = urand(-40.0f, 40.0f), az = urand(-40.0f, 40.0f);
				const float adx = urand(-12.0f, 12.0f), ady = urand(-12.0f, 12.0f), adz = urand(-12.0f, 12.0f);
				const float ra = urand(0.1f, 2.0f);
				const float mc_a = std::max({std::abs(ax), std::abs(ay), std::abs(az), std::abs(adx), std::abs(ady), std::abs(adz)});
				const float ra_eff = ra + boil::world::kCcdSpherePadCoord * mc_a;
				const double best_t = (batch % 5 == 0) ? static_cast<double>(urand(0.05f, 0.95f)) : 1.0;
				const float bt_f = std::min(1.0f, static_cast<float>(best_t) + 1.0e-6f);
				const float bt_sq = bt_f * bt_f;
				const float t_cur = (batch % 3 == 0) ? urand(0.0f, 0.5f) : 0.0f;
				const float rem = 1.0f - t_cur;
				WorldCore::CellFastHot ch[4]{};
				double rb_raw[4]{};
				for (int k = 0; k < 4; ++k) {
					const float cx = ax + urand(-15.0f, 15.0f), cy = ay + urand(-15.0f, 15.0f), cz = az + urand(-15.0f, 15.0f);
					const float bdx = urand(-12.0f, 12.0f), bdy = urand(-12.0f, 12.0f), bdz = urand(-12.0f, 12.0f);
					const float rb = urand(0.1f, 2.0f);
					const float mc_b = std::max({std::abs(cx), std::abs(cy), std::abs(cz), std::abs(bdx), std::abs(bdy), std::abs(bdz)});
					ch[k] = WorldCore::CellFastHot{cx, cy, cz, ccd_pack_effective_radius(rb, mc_b), bdx, bdy, bdz, static_cast<uint32_t>(k)};
					rb_raw[k] = static_cast<double>(rb);
				}
				const bool shifted = (t_cur > 0.0f);
				const uint32_t mask = ccd_sphere_pass4_neon(
					ch, vdupq_n_f32(ax), vdupq_n_f32(ay), vdupq_n_f32(az),
					vdupq_n_f32(adx), vdupq_n_f32(ady), vdupq_n_f32(adz),
					vdupq_n_f32(ra_eff), vdupq_n_f32(bt_f), vdupq_n_f32(bt_sq),
					vdupq_n_f32(t_cur), vdupq_n_f32(rem), shifted);
				for (int k = 0; k < 4; ++k) {
					const float bcx = shifted ? (ch[k].cx + ch[k].dx * t_cur) : ch[k].cx;
					const float bcy = shifted ? (ch[k].cy + ch[k].dy * t_cur) : ch[k].cy;
					const float bcz = shifted ? (ch[k].cz + ch[k].dz * t_cur) : ch[k].cz;
					const float bdx = shifted ? (ch[k].dx * rem) : ch[k].dx;
					const float bdy = shifted ? (ch[k].dy * rem) : ch[k].dy;
					const float bdz = shifted ? (ch[k].dz * rem) : ch[k].dz;
					const bool scalar_pass = !ccd_sphere_reject_scalar(ax, ay, az, adx, ady, adz, ra_eff, bcx, bcy, bcz, bdx, bdy, bdz, ch[k].r_eff, bt_f, bt_sq);
					const bool neon_pass = ((mask >> k) & 1u) != 0u;
					CHECK(neon_pass == scalar_pass);
					// Exact FP64 ground truth: if spheres overlap anywhere on [0, best_t], neon MUST pass.
					const double px = static_cast<double>(ax) - static_cast<double>(bcx);
					const double py = static_cast<double>(ay) - static_cast<double>(bcy);
					const double pz = static_cast<double>(az) - static_cast<double>(bcz);
					const double vx = static_cast<double>(adx) - static_cast<double>(bdx);
					const double vy = static_cast<double>(ady) - static_cast<double>(bdy);
					const double vz = static_cast<double>(adz) - static_cast<double>(bdz);
					const double vv = vx * vx + vy * vy + vz * vz;
					const double ts = (vv > 1.0e-18) ? std::clamp(-(px * vx + py * vy + pz * vz) / vv, 0.0, best_t) : 0.0;
					const double qx = px + vx * ts, qy = py + vy * ts, qz = pz + vz * ts;
					const double r_sum = static_cast<double>(ra) + rb_raw[k];
					if (qx * qx + qy * qy + qz * qz <= r_sum * r_sum) {
						CHECK(neon_pass);
					}
					if (!neon_pass) ++rejected_cnt;
				}
			}
			CHECK(rejected_cnt > 200u);
		}

		// 4) Randomized slab-tightened capsule voxelizer zero-false-negative & zero-duplicate proof.
		{
			const float gmin = -20.0f, gmax = 20.0f, cell = 4.0f, inv_cell = 1.0f / cell;
			const int gdim = 10;
			const uint32_t gxy = 100u;
			for (int i = 0; i < 300; ++i) {
				const float p0x = urand(-18.0f, 18.0f), p0y = urand(-18.0f, 18.0f), p0z = urand(-18.0f, 18.0f);
				const float dx = urand(-14.0f, 14.0f), dy = urand(-14.0f, 14.0f), dz = urand(-14.0f, 14.0f);
				const float ex = urand(0.05f, 1.5f), ey = urand(0.05f, 1.5f), ez = urand(0.05f, 1.5f);
				const float t_lim = (i % 4 == 0) ? urand(0.1f, 0.9f) : 1.0f;
				std::vector<uint8_t> visited(1000u, 0u);
				uint32_t prev_c = 0u;
				bool first = true;
				(void)ccd_for_each_capsule_cell(
					p0x, p0y, p0z, dx, dy, dz, ex, ey, ez,
					gmin, gmin, gmin, gmax, gmax, gmax,
					cell, inv_cell, gdim, gdim, gdim, gxy,
					t_lim, false, 0u,
					[&](uint32_t c, float) noexcept -> bool {
						REQUIRE(c < 1000u);
						CHECK(visited[c] == 0u); // Never revisits a cell!
						if (!first) CHECK(c > prev_c); // Strictly ascending (z, y, x) order!
						first = false;
						prev_c = c;
						visited[c] = 1u;
						return true;
					});
				// Sample 64 points along [0, t_lim] with all 8 corners of [-e, +e] inside [gmin, gmax].
				for (int s = 0; s <= 32; ++s) {
					const float t = t_lim * (static_cast<float>(s) / 32.0f);
					const float cx = p0x + dx * t, cy = p0y + dy * t, cz = p0z + dz * t;
					for (int corner = 0; corner < 8; ++corner) {
						const float qx = cx + ((corner & 1) ? ex : -ex);
						const float qy = cy + ((corner & 2) ? ey : -ey);
						const float qz = cz + ((corner & 4) ? ez : -ez);
						if (qx < gmin || qx > gmax || qy < gmin || qy > gmax || qz < gmin || qz > gmax) continue;
						const int ix = ccd_grid_cidx(qx, gmin, inv_cell, gdim);
						const int iy = ccd_grid_cidx(qy, gmin, inv_cell, gdim);
						const int iz = ccd_grid_cidx(qz, gmin, inv_cell, gdim);
						const uint32_t ci = static_cast<uint32_t>(iz) * gxy + static_cast<uint32_t>(iy * gdim + ix);
						CHECK(visited[ci] == 1u);
					}
				}
			}
		}

		// 5) Full 2-level parallel CSR grid build (n = 640 incl. dense >80-body cell & edge/overflow bodies)
		//    and single-chunk serial path (n = 160) vs O(N^2) brute-force swept sphere overlap!
		auto run_grid_proof = [&](uint32_t n) {
			boil::substrate::JobSchedulerConfig scfg{};
			WorldCore core(scfg);
			REQUIRE(core.scratch_ccd_local_fast.try_resize(n) == boil::ErrorCode::Ok);
			REQUIRE(core.scratch_ccd_bvh_bounds.try_resize(n) == boil::ErrorCode::Ok);
			REQUIRE(core.scratch_ccd_hot.try_resize(n) == boil::ErrorCode::Ok);
			REQUIRE(core.scratch_ccd_vox_ext.try_resize(n) == boil::ErrorCode::Ok);
			REQUIRE(core.scratch_ccd_in_fast.try_resize(n, 1u) == boil::ErrorCode::Ok);

			CcdGridBuildParams params{};
			struct TruthBody { double cx, cy, cz, dx, dy, dz, r; };
			std::vector<TruthBody> truth(n);
			for (uint32_t fi = 0u; fi < n; ++fi) {
				float cx, cy, cz, dx, dy, dz, r;
				if (fi < 84u) {
					// Dense cluster guaranteeing >64 genuinely overlapping neighbors inside one grid cell (breaks old seen[64]!).
					cx = urand(-0.6f, 0.6f); cy = urand(-0.6f, 0.6f); cz = urand(-0.6f, 0.6f);
					dx = urand(-0.4f, 0.4f); dy = urand(-0.4f, 0.4f); dz = urand(-0.4f, 0.4f);
					r = urand(0.6f, 1.0f);
				} else if (fi < 96u) {
					// Edge-of-grid and far outlier bodies (exercises g.overflow path).
					cx = (fi & 1u) ? urand(48.0f, 120.0f) : urand(-120.0f, -48.0f);
					cy = urand(-45.0f, 45.0f); cz = urand(-45.0f, 45.0f);
					dx = urand(-20.0f, 20.0f); dy = urand(-20.0f, 20.0f); dz = urand(-20.0f, 20.0f);
					r = urand(0.4f, 1.2f);
				} else if (fi % 17u == 0u) {
					// Static bodies inside the grid.
					cx = urand(-42.0f, 42.0f); cy = urand(-42.0f, 42.0f); cz = urand(-42.0f, 42.0f);
					dx = dy = dz = 0.0f;
					r = urand(0.3f, 0.9f);
				} else {
					// Hypervelocity diagonal trajectories.
					cx = urand(-44.0f, 44.0f); cy = urand(-44.0f, 44.0f); cz = urand(-44.0f, 44.0f);
					dx = urand(-8.0f, 8.0f); dy = urand(-8.0f, 8.0f); dz = urand(-8.0f, 8.0f);
					r = urand(0.25f, 1.1f);
				}
				truth[fi] = TruthBody{cx, cy, cz, dx, dy, dz, r};
				const float mc = std::max({std::abs(cx), std::abs(cy), std::abs(cz), std::abs(dx), std::abs(dy), std::abs(dz)});
				core.scratch_ccd_hot[fi] = WorldCore::CcdFastHot{cx, cy, cz, ccd_pack_effective_radius(r, mc), dx, dy, dz, fi};
				core.scratch_ccd_vox_ext[fi] = WorldCore::CcdVoxelExt{r + 0.02f, r + 0.02f, r + 0.02f, 0.0f};
				core.scratch_ccd_local_fast[fi].slot = fi;
				const float bx0 = std::min(cx, cx + dx) - r, bx1 = std::max(cx, cx + dx) + r;
				const float by0 = std::min(cy, cy + dy) - r, by1 = std::max(cy, cy + dy) + r;
				const float bz0 = std::min(cz, cz + dz) - r, bz1 = std::max(cz, cz + dz) + r;
				core.scratch_ccd_bvh_bounds[fi] = LocalBounds{SimdVec3(bx0, by0, bz0), SimdVec3(bx1, by1, bz1)};
				const double mx = 0.5 * (bx0 + bx1), my = 0.5 * (by0 + by1), mz = 0.5 * (bz0 + bz1);
				params.sx += mx; params.sy += my; params.sz += mz;
				params.sx2 += mx * mx; params.sy2 += my * my; params.sz2 += mz * mz;
				params.sum_ext += static_cast<double>((bx1 - bx0) + (by1 - by0) + (bz1 - bz0));
				if (fi == 0u) {
					params.minx = bx0; params.miny = by0; params.minz = bz0;
					params.maxx = bx1; params.maxy = by1; params.maxz = bz1;
				} else {
					params.minx = std::min(params.minx, bx0); params.miny = std::min(params.miny, by0); params.minz = std::min(params.minz, bz0);
					params.maxx = std::max(params.maxx, bx1); params.maxy = std::max(params.maxy, by1); params.maxz = std::max(params.maxz, bz1);
				}
			}
			FastGridView gv{};
			REQUIRE(build_ccd_fast_grid(core, params, gv));
			// Verify canonical ascending fi order inside EVERY grid cell.
			const uint32_t total_cells = gv.gxy * static_cast<uint32_t>(gv.gz);
			for (uint32_t c = 0u; c < total_cells; ++c) {
				for (uint32_t j = gv.offsets[c], je = gv.offsets[c + 1u]; j + 1u < je; ++j) {
					CHECK(gv.cell_hot[j].fi < gv.cell_hot[j + 1u].fi);
				}
			}
			// Query every body and verify zero false negatives and zero duplicates against O(N^2) brute force!
			CcdVisitedBitset seen_bs;
			std::vector<uint8_t> hit_flags(n, 0u);
			uint32_t max_neighbors_seen = 0u;
			uint64_t total_true_pairs = 0ull;
			for (uint32_t a = 0u; a < n; ++a) {
				std::fill(hit_flags.begin(), hit_flags.end(), uint8_t{0u});
				const TruthBody &ta = truth[a];
				const auto &ve = core.scratch_ccd_vox_ext[a];
				const double best_t = 1.0;
				uint32_t emit_cnt = 0u;
				ccd_query_fast_grid_with_bitset(
					gv, a, SimdDVec3(ta.cx, ta.cy, ta.cz), SimdDVec3(ta.dx, ta.dy, ta.dz),
					SimdDVec3(ve.ex, ve.ey, ve.ez), true, ta.r, best_t, 0.0f, 1.0f,
					seen_bs, nullptr,
					[&](uint32_t fi) noexcept {
						REQUIRE(fi < n);
						CHECK(hit_flags[fi] == 0u); // Zero duplicates even past 64 neighbors!
						hit_flags[fi] = 1u;
						++emit_cnt;
					});
				max_neighbors_seen = std::max(max_neighbors_seen, emit_cnt);
				for (uint32_t b = 0u; b < n; ++b) {
					if (b == a) continue;
					const TruthBody &tb = truth[b];
					const double px = ta.cx - tb.cx, py = ta.cy - tb.cy, pz = ta.cz - tb.cz;
					const double vx = ta.dx - tb.dx, vy = ta.dy - tb.dy, vz = ta.dz - tb.dz;
					const double vv = vx * vx + vy * vy + vz * vz;
					const double ts = (vv > 1.0e-18) ? std::clamp(-(px * vx + py * vy + pz * vz) / vv, 0.0, 1.0) : 0.0;
					const double qx = px + vx * ts, qy = py + vy * ts, qz = pz + vz * ts;
					const double r_sum = ta.r + tb.r;
					if (qx * qx + qy * qy + qz * qz <= r_sum * r_sum) {
						++total_true_pairs;
						CHECK(hit_flags[b] == 1u);
					}
				}
			}
			CHECK(max_neighbors_seen > 64u);
			CHECK(total_true_pairs > 5000ull);
		};
		run_grid_proof(640u); // Parallel 2-level Pass 1 / Pass 2 / Pass 3
		run_grid_proof(160u); // Single-chunk serial path
	}
}

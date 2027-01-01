// Boil Physics Engine — Layer 4 Swept CCD & Interstellar Query Engine Tests
// SPDX-License-Identifier: MIT

#include "third_party/doctest.h"

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/convex_hull.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/sdf_volume.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L2_geometry/triangle_mesh.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/space_coord.hpp"
#include "L4_spatial/query_engine.hpp"
#include "L4_spatial/spatial_types.hpp"
#include "L4_spatial/swept_ccd.hpp"

#include <boil/units.hpp>

#include <cmath>
#include <cstdint>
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
}

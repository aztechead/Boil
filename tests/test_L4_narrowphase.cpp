// Boil Physics Engine — Layer 4 Narrowphase Unit Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/convex_hull.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/sdf_volume.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L2_geometry/triangle_mesh.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/material_table.hpp"
#include "L4_spatial/narrowphase.hpp"

#include <boil/units.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <vector>

using namespace boil;
using namespace boil::geom;
using namespace boil::math;
using namespace boil::matter;
using namespace boil::spatial;
using namespace boil::substrate;

namespace {

BodyHandle make_body(
	BodyStore &bodies,
	ShapeHandle shape,
	SpacePos pos,
	DQuat rot = DQuat::identity(),
	MotionType motion = MotionType::Dynamic,
	MaterialId mat = kDefaultMaterialId) {
	BodyCreateDesc d{};
	d.shape = shape;
	d.position = pos;
	d.rotation = rot;
	d.motion_type = motion;
	d.material = mat;
	d.mass = (motion == MotionType::Dynamic) ? 1.0f : 0.0f;
	d.inertia_diag = SimdVec3::splat(1.0f);
	auto res = bodies.create(d);
	REQUIRE(res.ok());
	return res.value();
}

std::vector<SimdVec3> box_vertices(SimdVec3 he) {
	std::vector<SimdVec3> v;
	v.reserve(8u);
	for (int i = 0; i < 8; ++i) {
		v.emplace_back(
			(i & 1) ? he.x() : -he.x(),
			(i & 2) ? he.y() : -he.y(),
			(i & 4) ? he.z() : -he.z());
	}
	return v;
}

TriangleMesh build_planar_grid_mesh(uint32_t quads_x, uint32_t quads_z, float cell_size, float y = 0.0f) {
	const uint32_t vx = quads_x + 1u;
	const uint32_t vz = quads_z + 1u;
	const float ox = -0.5f * static_cast<float>(quads_x) * cell_size;
	const float oz = -0.5f * static_cast<float>(quads_z) * cell_size;
	std::vector<SimdVec3> verts;
	verts.reserve(static_cast<std::size_t>(vx) * vz);
	for (uint32_t z = 0u; z < vz; ++z) {
		for (uint32_t x = 0u; x < vx; ++x) {
			verts.emplace_back(ox + static_cast<float>(x) * cell_size, y, oz + static_cast<float>(z) * cell_size);
		}
	}
	std::vector<IndexedTriangle> tris;
	tris.reserve(static_cast<std::size_t>(quads_x) * quads_z * 2u);
	for (uint32_t z = 0u; z < quads_z; ++z) {
		for (uint32_t x = 0u; x < quads_x; ++x) {
			const uint32_t i00 = z * vx + x;
			const uint32_t i10 = i00 + 1u;
			const uint32_t i01 = i00 + vx;
			const uint32_t i11 = i01 + 1u;
			tris.push_back(IndexedTriangle{i00, i01, i11, kDefaultMaterialId, 0x07u});
			tris.push_back(IndexedTriangle{i00, i11, i10, kDefaultMaterialId, 0x07u});
		}
	}
	auto res = TriangleMesh::build(verts, tris);
	REQUIRE(res.ok());
	return std::move(res.value());
}

void check_vec3_near(SimdVec3 a, SimdVec3 b, float eps) {
	CHECK(std::abs(a.x() - b.x()) <= eps);
	CHECK(std::abs(a.y() - b.y()) <= eps);
	CHECK(std::abs(a.z() - b.z()) <= eps);
}

struct TestRng {
	uint64_t s = 0xC0FFEE123456789Bull;
	uint64_t next() noexcept {
		uint64_t x = s;
		x ^= x >> 12;
		x ^= x << 25;
		x ^= x >> 27;
		s = x;
		return x * 0x2545F4914F6CDD1Dull;
	}
	float range(float lo, float hi) noexcept {
		const float u = static_cast<float>(next() >> 40) * (1.0f / 16777216.0f);
		return lo + u * (hi - lo);
	}
};

} // namespace

TEST_SUITE("L4_Narrowphase") {

TEST_CASE("PrimitivesAndMaterialsSymmetry") {
	ShapeStore shapes;
	BodyStore bodies;
	MaterialTable mats;
	Narrowphase np;

	auto m0 = mats.register_material(PhysicsMaterial{0.8f, 0.6f, 0.2f});
	auto m1 = mats.register_material(PhysicsMaterial{0.2f, 0.1f, 0.7f});
	REQUIRE(m0.ok());
	REQUIRE(m1.ok());
	const CombinedMaterial expected_mat = mats.combine(m0.value(), m1.value());
	CHECK(expected_mat == mats.combine(m1.value(), m0.value()));

	auto s_sh = shapes.add_primitive(ConvexPrimitive::make_sphere(0.5f));
	auto b_sh = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(0.5f, 0.5f, 0.5f)));
	auto c_sh = shapes.add_primitive(ConvexPrimitive::make_capsule(0.5f, 0.25f));
	REQUIRE(s_sh.ok());
	REQUIRE(b_sh.ok());
	REQUIRE(c_sh.ok());

	// Sphere-Sphere
	BodyHandle s0 = make_body(bodies, s_sh.value(), SpacePos::origin(), DQuat::identity(), MotionType::Dynamic, m0.value());
	BodyHandle s1 = make_body(bodies, s_sh.value(), SpacePos::from_dvec3(SimdDVec3(0.8, 0.0, 0.0)), DQuat::identity(), MotionType::Dynamic, m1.value());
	core::AlignedBuffer<ContactManifold> out;
	np.collide_pair({bodies.slot_of(s0), bodies.slot_of(s1)}, bodies, shapes, mats, out);
	REQUIRE(out.size() == 1u);
	CHECK(out[0].point_count == 1u);
	check_vec3_near(out[0].normal, SimdVec3::unit_x(), 1e-5f);
	CHECK(std::abs(out[0].points[0].penetration - 0.2f) <= 1e-5f);
	CHECK(out[0].friction_static == doctest::Approx(expected_mat.friction_static));
	CHECK(out[0].friction_kinetic == doctest::Approx(expected_mat.friction_kinetic));
	CHECK(out[0].restitution == doctest::Approx(expected_mat.restitution));

	// Box-Box flat 4-pt manifold
	BodyHandle b0 = make_body(bodies, b_sh.value(), SpacePos::origin(), DQuat::identity(), MotionType::Dynamic, m1.value());
	BodyHandle b1 = make_body(bodies, b_sh.value(), SpacePos::from_dvec3(SimdDVec3(0.0, 0.9, 0.0)), DQuat::identity(), MotionType::Dynamic, m0.value());
	out.clear();
	np.collide_pair({bodies.slot_of(b0), bodies.slot_of(b1)}, bodies, shapes, mats, out);
	REQUIRE(out.size() == 1u);
	CHECK(out[0].point_count == 4u);
	check_vec3_near(out[0].normal, SimdVec3::unit_y(), 1e-5f);
	for (uint32_t i = 0u; i < 4u; ++i) {
		CHECK(std::abs(out[0].points[i].penetration - 0.1f) <= 1e-4f);
	}
	CHECK(out[0].friction_static == doctest::Approx(expected_mat.friction_static));
	CHECK(out[0].restitution == doctest::Approx(expected_mat.restitution));

	// Capsule-Box
	BodyHandle c0 = make_body(bodies, c_sh.value(), SpacePos::from_dvec3(SimdDVec3(0.0, 1.15, 0.0)), DQuat::identity(), MotionType::Dynamic, m0.value());
	out.clear();
	np.collide_pair({bodies.slot_of(c0), bodies.slot_of(b0)}, bodies, shapes, mats, out);
	REQUIRE(out.size() == 1u);
	CHECK(out[0].point_count >= 1u);
	check_vec3_near(out[0].normal, -SimdVec3::unit_y(), 1e-3f);
	CHECK(std::abs(out[0].points[0].penetration - 0.1f) <= 2e-3f);
}

TEST_CASE("ConvexHullVsConvexHullFourPointManifold") {
	ShapeStore shapes;
	BodyStore bodies;
	MaterialTable mats;
	Narrowphase np;

	auto h0_res = ConvexHull::build(box_vertices(SimdVec3(0.6f, 0.5f, 0.6f)));
	auto h1_res = ConvexHull::build(box_vertices(SimdVec3(0.4f, 0.5f, 0.4f)));
	REQUIRE(h0_res.ok());
	REQUIRE(h1_res.ok());
	auto sh0 = shapes.add_convex_hull(std::move(h0_res.value()));
	auto sh1 = shapes.add_convex_hull(std::move(h1_res.value()));
	REQUIRE(sh0.ok());
	REQUIRE(sh1.ok());

	BodyHandle a = make_body(bodies, sh0.value(), SpacePos::origin());
	BodyHandle b = make_body(bodies, sh1.value(), SpacePos::from_dvec3(SimdDVec3(0.0, 0.92, 0.0)));
	core::AlignedBuffer<ContactManifold> out;
	np.collide_pair({bodies.slot_of(a), bodies.slot_of(b)}, bodies, shapes, mats, out);
	REQUIRE(out.size() == 1u);
	CHECK(out[0].point_count == 4u);
	check_vec3_near(out[0].normal, SimdVec3::unit_y(), 1e-4f);
	for (uint32_t i = 0u; i < 4u; ++i) {
		CHECK(std::abs(out[0].points[i].penetration - 0.08f) <= 1e-3f);
	}
}

TEST_CASE("BoxOn20x20PlanarTriangleMeshZeroSeamTilt") {
	ShapeStore shapes;
	BodyStore bodies;
	MaterialTable mats;
	Narrowphase np;

	auto mesh_sh = shapes.add_triangle_mesh(build_planar_grid_mesh(20u, 20u, 1.0f, 0.0f));
	auto box_sh = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(0.75f, 0.5f, 0.75f)));
	REQUIRE(mesh_sh.ok());
	REQUIRE(box_sh.ok());

	BodyHandle floor = make_body(bodies, mesh_sh.value(), SpacePos::origin(), DQuat::identity(), MotionType::Static);
	// Straddles 4+ internal seams across origin, sinking 0.05 m.
	BodyHandle box = make_body(bodies, box_sh.value(), SpacePos::from_dvec3(SimdDVec3(0.1, 0.45, -0.05)));

	core::AlignedBuffer<ContactManifold> out;
	np.collide_pair({bodies.slot_of(box), bodies.slot_of(floor)}, bodies, shapes, mats, out);
	REQUIRE(out.size() == 1u);
	CHECK(out[0].point_count == 4u);
	check_vec3_near(out[0].normal, -SimdVec3::unit_y(), 1e-4f);
	for (uint32_t i = 0u; i < 4u; ++i) {
		CHECK(std::abs(out[0].points[i].penetration - 0.05f) <= 1e-3f);
	}

	// Verify reversed pair order (mesh, box) flips normal cleanly.
	out.clear();
	np.collide_pair({bodies.slot_of(floor), bodies.slot_of(box)}, bodies, shapes, mats, out);
	REQUIRE(out.size() == 1u);
	CHECK(out[0].point_count == 4u);
	check_vec3_near(out[0].normal, SimdVec3::unit_y(), 1e-4f);
	CHECK(out[0].slot_a == bodies.slot_of(floor));
	CHECK(out[0].slot_b == bodies.slot_of(box));

	// Verify zero seam tilt while sliding a box across an interior edge with shallow corner overlap.
	for (int k = 0; k < 10; ++k) {
		const double x = -2.0 + 0.37 * static_cast<double>(k);
		bodies.positions()[bodies.slot_of(box)] = SpacePos::from_dvec3(SimdDVec3(x, 0.46, 0.02));
		out.clear();
		np.collide_pair({bodies.slot_of(box), bodies.slot_of(floor)}, bodies, shapes, mats, out);
		REQUIRE(out.size() == 1u);
		check_vec3_near(out[0].normal, -SimdVec3::unit_y(), 1e-4f);
	}
}

TEST_CASE("SphereOnHeightFieldGridIncludingHoles") {
	ShapeStore shapes;
	BodyStore bodies;
	MaterialTable mats;
	Narrowphase np;

	auto hf_res = HeightFieldGrid::create(16u, 16u, SimdVec3(-8.0f, 0.0f, -8.0f), SimdVec3(1.0f, 1.0f, 1.0f), 0.0f);
	REQUIRE(hf_res.ok());
	HeightFieldGrid hf = std::move(hf_res.value());
	// Carve a hole at sample (8, 8) (affects cells (7..8, 7..8), i.e., world x,z in [-1, 1]).
	hf.set_hole(8u, 8u);
	(void)hf.commit_dirty_tiles();

	auto hf_sh = shapes.add_heightfield(std::move(hf));
	auto sp_sh = shapes.add_primitive(ConvexPrimitive::make_sphere(0.5f));
	REQUIRE(hf_sh.ok());
	REQUIRE(sp_sh.ok());

	BodyHandle terrain = make_body(bodies, hf_sh.value(), SpacePos::origin(), DQuat::identity(), MotionType::Static);
	// Over solid terrain away from hole.
	BodyHandle sp_solid = make_body(bodies, sp_sh.value(), SpacePos::from_dvec3(SimdDVec3(-4.0, 0.35, -4.0)));
	// Centered directly inside hole region.
	BodyHandle sp_hole = make_body(bodies, sp_sh.value(), SpacePos::from_dvec3(SimdDVec3(0.0, 0.35, 0.0)));

	core::AlignedBuffer<ContactManifold> out;
	np.collide_pair({bodies.slot_of(sp_solid), bodies.slot_of(terrain)}, bodies, shapes, mats, out);
	REQUIRE(out.size() == 1u);
	CHECK(out[0].point_count == 1u);
	check_vec3_near(out[0].normal, -SimdVec3::unit_y(), 1e-4f);
	CHECK(std::abs(out[0].points[0].penetration - 0.15f) <= 1e-3f);
	CHECK(!out[0].sub_b.is_empty());

	out.clear();
	np.collide_pair({bodies.slot_of(sp_hole), bodies.slot_of(terrain)}, bodies, shapes, mats, out);
	CHECK(out.empty());
}

TEST_CASE("SphereInsideCarvedSdfTunnelHitsRoofAndWalls") {
	ShapeStore shapes;
	BodyStore bodies;
	MaterialTable mats;
	Narrowphase np;

	// Infinite solid rock background (-1.0) with a carved horizontal box tunnel x,y in [-3, 3], z in [-10, 10].
	auto sdf_res = SdfVolume::create(0.5f, -1.0f, SimdVec3(-8.0f, -8.0f, -12.0f));
	REQUIRE(sdf_res.ok());
	SdfVolume sdf = std::move(sdf_res.value());
	(void)sdf.csg_subtract_box(SimdVec3(0.0f, 0.0f, 0.0f), SimdVec3(3.0f, 3.0f, 10.0f));

	auto sdf_sh = shapes.add_sdf_volume(std::move(sdf));
	auto sp_sh = shapes.add_primitive(ConvexPrimitive::make_sphere(0.5f));
	REQUIRE(sdf_sh.ok());
	REQUIRE(sp_sh.ok());

	BodyHandle cave = make_body(bodies, sdf_sh.value(), SpacePos::origin(), DQuat::identity(), MotionType::Static);
	BodyHandle sp = make_body(bodies, sp_sh.value(), SpacePos::origin());

	// Center of tunnel: clear air, zero contacts.
	core::AlignedBuffer<ContactManifold> out;
	np.collide_pair({bodies.slot_of(sp), bodies.slot_of(cave)}, bodies, shapes, mats, out);
	CHECK(out.empty());

	// Touching tunnel roof at y = +3.0.
	bodies.positions()[bodies.slot_of(sp)] = SpacePos::from_dvec3(SimdDVec3(0.0, 2.75, 0.0));
	out.clear();
	np.collide_pair({bodies.slot_of(sp), bodies.slot_of(cave)}, bodies, shapes, mats, out);
	REQUIRE(!out.empty());
	CHECK(SimdVec3::dot(out[0].normal, SimdVec3::unit_y()) > 0.9f);
	CHECK(out[0].points[0].penetration > 0.05f);
	CHECK(!out[0].sub_b.is_empty());

	// Touching both roof (+Y) and right wall (+X) simultaneously inside corner.
	bodies.positions()[bodies.slot_of(sp)] = SpacePos::from_dvec3(SimdDVec3(2.75, 2.75, 0.0));
	out.clear();
	np.collide_pair({bodies.slot_of(sp), bodies.slot_of(cave)}, bodies, shapes, mats, out);
	REQUIRE(out.size() >= 2u);
	bool hit_roof = false, hit_wall = false;
	for (const ContactManifold &m : out) {
		if (SimdVec3::dot(m.normal, SimdVec3::unit_y()) > 0.8f) hit_roof = true;
		if (SimdVec3::dot(m.normal, SimdVec3::unit_x()) > 0.8f) hit_wall = true;
		CHECK(!m.sub_b.is_empty());
	}
	CHECK(hit_roof);
	CHECK(hit_wall);
}

TEST_CASE("CompoundSubShapeIdsAndDecorators") {
	ShapeStore shapes;
	BodyStore bodies;
	MaterialTable mats;
	Narrowphase np;

	auto small_box = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(0.5f, 0.5f, 0.5f)));
	auto wide_box = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(2.0f, 0.5f, 2.0f)));
	REQUIRE(small_box.ok());
	REQUIRE(wide_box.ok());

	CompoundChild ch[2];
	ch[0] = CompoundChild{small_box.value(), SimdVec3(-1.0f, 0.0f, 0.0f), SimdQuat::identity(), SimdVec3::splat(1.0f),
	                      LocalBounds{SimdVec3(-1.5f, -0.5f, -0.5f), SimdVec3(-0.5f, 0.5f, 0.5f)}};
	ch[1] = CompoundChild{small_box.value(), SimdVec3(1.0f, 0.0f, 0.0f), SimdQuat::identity(), SimdVec3::splat(1.0f),
	                      LocalBounds{SimdVec3(0.5f, -0.5f, -0.5f), SimdVec3(1.5f, 0.5f, 0.5f)}};
	auto comp_res = CompoundLayout::build(ch);
	REQUIRE(comp_res.ok());
	auto comp_sh = shapes.add_compound(std::move(comp_res.value()));
	REQUIRE(comp_sh.ok());

	BodyHandle comp_body = make_body(bodies, comp_sh.value(), SpacePos::origin());
	BodyHandle plate = make_body(bodies, wide_box.value(), SpacePos::from_dvec3(SimdDVec3(0.0, 0.9, 0.0)));
	core::AlignedBuffer<ContactManifold> out;
	np.collide_pair({bodies.slot_of(comp_body), bodies.slot_of(plate)}, bodies, shapes, mats, out);
	REQUIRE(out.size() == 2u);
	CHECK(!out[0].sub_a.is_empty());
	CHECK(!out[1].sub_a.is_empty());
	CHECK(out[0].sub_a != out[1].sub_a);
	for (const ContactManifold &m : out) {
		CHECK(m.point_count == 4u);
		check_vec3_near(m.normal, SimdVec3::unit_y(), 1e-4f);
	}

	// Scaled + Transformed decorators
	DecoratorDesc sdesc{};
	sdesc.child = small_box.value();
	sdesc.scale = SimdVec3(2.0f, 1.0f, 3.0f);
	auto scaled_sh = shapes.add_decorator(ShapeKind::Scaled, sdesc);
	REQUIRE(scaled_sh.ok());

	DecoratorDesc tdesc{};
	tdesc.child = scaled_sh.value();
	tdesc.translation = SimdVec3(0.0f, 0.5f, 0.0f);
	tdesc.rotation = SimdQuat::identity();
	auto trans_sh = shapes.add_decorator(ShapeKind::Transformed, tdesc);
	REQUIRE(trans_sh.ok());

	// Transformed(Scaled(Box(0.5))) spans y in [0.0, 1.0], x in [-1, 1], z in [-1.5, 1.5].
	BodyHandle dec_body = make_body(bodies, trans_sh.value(), SpacePos::origin());
	BodyHandle top_box = make_body(bodies, small_box.value(), SpacePos::from_dvec3(SimdDVec3(0.8, 1.4, 1.1)));
	out.clear();
	np.collide_pair({bodies.slot_of(dec_body), bodies.slot_of(top_box)}, bodies, shapes, mats, out);
	REQUIRE(out.size() == 1u);
	CHECK(out[0].point_count == 4u);
	check_vec3_near(out[0].normal, SimdVec3::unit_y(), 1e-4f);
	CHECK(std::abs(out[0].points[0].penetration - 0.1f) <= 1e-3f);
}

TEST_CASE("Interstellar10e15mNarrowphaseInvariance") {
	ShapeStore shapes;
	BodyStore bodies;
	MaterialTable mats;
	Narrowphase np;

	auto box_a_sh = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(0.8f, 0.6f, 0.5f)));
	auto box_b_sh = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(0.7f, 0.4f, 0.9f)));
	REQUIRE(box_a_sh.ok());
	REQUIRE(box_b_sh.ok());

	const DQuat rot_a = DQuat::from_axis_angle(SimdDVec3(0.3, 1.0, -0.2).normalized(), 0.42);
	const DQuat rot_b = DQuat::from_axis_angle(SimdDVec3(0.3, 1.0, -0.2).normalized(), 0.42);
	const SimdDVec3 rel_offset = rot_a.rotate(SimdDVec3(0.05, 0.88, -0.03));

	const SpacePos origin_a = SpacePos::origin();
	const SpacePos origin_b = origin_a.translated(rel_offset);
	const SpacePos deep_a = SpacePos::from_cell_and_local(
		244140625000LL, -123456789LL, 987654321LL, 100.0, -50.0, 25.0);
	const SpacePos deep_b = deep_a.translated(rel_offset);

	BodyHandle a0 = make_body(bodies, box_a_sh.value(), origin_a, rot_a);
	BodyHandle b0 = make_body(bodies, box_b_sh.value(), origin_b, rot_b);
	BodyHandle a1 = make_body(bodies, box_a_sh.value(), deep_a, rot_a);
	BodyHandle b1 = make_body(bodies, box_b_sh.value(), deep_b, rot_b);

	core::AlignedBuffer<ContactManifold> m_local, m_deep;
	np.collide_pair({bodies.slot_of(a0), bodies.slot_of(b0)}, bodies, shapes, mats, m_local);
	np.collide_pair({bodies.slot_of(a1), bodies.slot_of(b1)}, bodies, shapes, mats, m_deep);

	REQUIRE(m_local.size() == 1u);
	REQUIRE(m_deep.size() == 1u);
	REQUIRE(m_local[0].point_count == 4u);
	REQUIRE(m_deep[0].point_count == 4u);
	check_vec3_near(m_local[0].normal, m_deep[0].normal, 1e-5f);
	for (uint32_t i = 0u; i < 4u; ++i) {
		CHECK(std::abs(m_local[0].points[i].penetration - m_deep[0].points[i].penetration) <= 1e-5f);
		check_vec3_near(m_local[0].points[i].local_a, m_deep[0].points[i].local_a, 1e-5f);
		check_vec3_near(m_local[0].points[i].local_b, m_deep[0].points[i].local_b, 1e-5f);
	}
}

TEST_CASE("ParallelVsSerialDeterminism500Pairs") {
	ShapeStore shapes;
	BodyStore bodies;
	MaterialTable mats;
	NarrowphaseConfig cfg;
	cfg.parallel_grain_size = 16u;
	Narrowphase np(cfg);

	auto sp_sh = shapes.add_primitive(ConvexPrimitive::make_sphere(0.6f));
	auto bx_sh = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(0.55f, 0.5f, 0.55f)));
	auto cp_sh = shapes.add_primitive(ConvexPrimitive::make_capsule(0.4f, 0.35f));
	REQUIRE(sp_sh.ok());
	REQUIRE(bx_sh.ok());
	REQUIRE(cp_sh.ok());
	const ShapeHandle pool[3] = {sp_sh.value(), bx_sh.value(), cp_sh.value()};

	TestRng rng;
	std::vector<BroadPhasePair> pairs;
	pairs.reserve(500u);
	for (uint32_t i = 0u; i < 500u; ++i) {
		const SpacePos pa = SpacePos::from_cell_and_local(
			static_cast<int64_t>(i * 100u), -static_cast<int64_t>(i * 37u), 1000000LL,
			rng.range(-5.0f, 5.0f), rng.range(-5.0f, 5.0f), rng.range(-5.0f, 5.0f));
		const SpacePos pb = pa.translated(SimdDVec3(
			rng.range(-0.6f, 0.6f), rng.range(-0.6f, 0.6f), rng.range(-0.6f, 0.6f)));
		const DQuat qa = DQuat::from_axis_angle(
			SimdDVec3(rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f)).normalized_or(SimdDVec3::unit_y()),
			rng.range(0.0f, 3.14f));
		const DQuat qb = DQuat::from_axis_angle(
			SimdDVec3(rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f)).normalized_or(SimdDVec3::unit_x()),
			rng.range(0.0f, 3.14f));
		BodyHandle ha = make_body(bodies, pool[i % 3u], pa, qa);
		BodyHandle hb = make_body(bodies, pool[(i + 1u) % 3u], pb, qb);
		pairs.push_back(BroadPhasePair{bodies.slot_of(ha), bodies.slot_of(hb)});
	}
	// Shuffle input pairs to stress canonical sort.
	for (std::size_t i = pairs.size() - 1u; i > 0u; --i) {
		const std::size_t j = rng.next() % (i + 1u);
		std::swap(pairs[i], pairs[j]);
	}

	core::AlignedBuffer<ContactManifold> serial_out, parallel_out;
	np.collide_pairs(pairs, bodies, shapes, mats, serial_out, nullptr);

	JobScheduler scheduler;
	np.collide_pairs(pairs, bodies, shapes, mats, parallel_out, &scheduler);

	REQUIRE(!serial_out.empty());
	REQUIRE(serial_out.size() == parallel_out.size());
	for (std::size_t i = 0u; i < serial_out.size(); ++i) {
		const ContactManifold &a = serial_out[i];
		const ContactManifold &b = parallel_out[i];
		CHECK(a.slot_a == b.slot_a);
		CHECK(a.slot_b == b.slot_b);
		CHECK(a.sub_a == b.sub_a);
		CHECK(a.sub_b == b.sub_b);
		CHECK(a.point_count == b.point_count);
		CHECK(std::memcmp(&a.normal, &b.normal, sizeof(SimdVec3)) == 0);
		for (uint32_t k = 0u; k < a.point_count; ++k) {
			CHECK(std::memcmp(&a.points[k].penetration, &b.points[k].penetration, sizeof(float)) == 0);
			CHECK(std::memcmp(&a.points[k].local_a, &b.points[k].local_a, sizeof(SimdVec3)) == 0);
			CHECK(std::memcmp(&a.points[k].local_b, &b.points[k].local_b, sizeof(SimdVec3)) == 0);
		}
	}
}

} // TEST_SUITE

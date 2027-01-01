// Boil Physics Engine — Layer 4 Narrowphase Unit Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/box_box_sat_neon.hpp"
#include "L2_geometry/convex_hull.hpp"
#include "L2_geometry/gjk_epa.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/sdf_volume.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L2_geometry/triangle_mesh.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/material_table.hpp"
#include "L4_spatial/manifold_cache.hpp"
#include "L4_spatial/narrowphase.hpp"
#include "L4_spatial/narrowphase_batch.hpp"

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
			CHECK(a.points[k].feature_id == b.points[k].feature_id);
			CHECK(std::memcmp(&a.points[k].penetration, &b.points[k].penetration, sizeof(float)) == 0);
			CHECK(std::memcmp(&a.points[k].local_a, &b.points[k].local_a, sizeof(SimdVec3)) == 0);
			CHECK(std::memcmp(&a.points[k].local_b, &b.points[k].local_b, sizeof(SimdVec3)) == 0);
		}
	}
}

namespace {

void ref_build_box_face(
	SimdVec3 center, const SimdVec3 axes[3], const float half[3], int axis, float sign, SimdVec3 out[4]) noexcept {
	const int i1 = (axis + 1) % 3, i2 = (axis + 2) % 3;
	const SimdVec3 t1 = (sign > 0.0f) ? axes[i1] : -axes[i1];
	const SimdVec3 fc = center + axes[axis] * (sign * half[axis]);
	const SimdVec3 e1 = t1 * half[i1], e2 = axes[i2] * half[i2];
	out[0] = fc - e1 - e2; out[1] = fc + e1 - e2; out[2] = fc + e1 + e2; out[3] = fc - e1 + e2;
}

ContactPatch legacy_box_box_sat_ref(
	const BoxDesc &a, const SimdMat44 &tf_a, const BoxDesc &b, const SimdMat44 &tf_b, float contact_slop) noexcept {
	ContactPatch patch;
	const float slop = std::max(1.0e-6f, contact_slop);
	const SimdVec3 ua[3] = {
		SimdVec3(tf_a.c[0]).normalized_or(SimdVec3::unit_x()),
		SimdVec3(tf_a.c[1]).normalized_or(SimdVec3::unit_y()),
		SimdVec3(tf_a.c[2]).normalized_or(SimdVec3::unit_z()),
	};
	const SimdVec3 ub[3] = {
		SimdVec3(tf_b.c[0]).normalized_or(SimdVec3::unit_x()),
		SimdVec3(tf_b.c[1]).normalized_or(SimdVec3::unit_y()),
		SimdVec3(tf_b.c[2]).normalized_or(SimdVec3::unit_z()),
	};
	const float ha[3] = {a.half_extents.x(), a.half_extents.y(), a.half_extents.z()};
	const float hb[3] = {b.half_extents.x(), b.half_extents.y(), b.half_extents.z()};
	const SimdVec3 ca = tf_a.translation(), cb = tf_b.translation(), d = cb - ca;
	float abs_r[3][3];
	for (int i = 0; i < 3; ++i)
		for (int j = 0; j < 3; ++j)
			abs_r[i][j] = std::abs(SimdVec3::dot(ua[i], ub[j]));

	float best_face_pen = 1.0e30f; int best_face_axis = -1; SimdVec3 best_face_n = SimdVec3::unit_y();
	for (int i = 0; i < 3; ++i) {
		const float rb = hb[0] * abs_r[i][0] + hb[1] * abs_r[i][1] + hb[2] * abs_r[i][2];
		const float dist = SimdVec3::dot(d, ua[i]), pen = ha[i] + rb - std::abs(dist);
		if (pen < -slop) return patch;
		if (pen < best_face_pen) { best_face_pen = pen; best_face_axis = i; best_face_n = (dist >= 0.0f) ? ua[i] : -ua[i]; }
	}
	for (int j = 0; j < 3; ++j) {
		const float ra = ha[0] * abs_r[0][j] + ha[1] * abs_r[1][j] + ha[2] * abs_r[2][j];
		const float dist = SimdVec3::dot(d, ub[j]), pen = ra + hb[j] - std::abs(dist);
		if (pen < -slop) return patch;
		if (pen < best_face_pen) { best_face_pen = pen; best_face_axis = 3 + j; best_face_n = (dist >= 0.0f) ? ub[j] : -ub[j]; }
	}
	float best_edge_pen = 1.0e30f; int best_ei = -1, best_ej = -1; SimdVec3 best_edge_n = SimdVec3::unit_y();
	for (int i = 0; i < 3; ++i) {
		for (int j = 0; j < 3; ++j) {
			const SimdVec3 cx = SimdVec3::cross(ua[i], ub[j]);
			const float l2 = cx.length_sq();
			if (l2 < 1.0e-6f) continue;
			const SimdVec3 n = cx / std::sqrt(l2);
			const float ra = ha[0] * std::abs(SimdVec3::dot(ua[0], n)) + ha[1] * std::abs(SimdVec3::dot(ua[1], n)) + ha[2] * std::abs(SimdVec3::dot(ua[2], n));
			const float rb = hb[0] * std::abs(SimdVec3::dot(ub[0], n)) + hb[1] * std::abs(SimdVec3::dot(ub[1], n)) + hb[2] * std::abs(SimdVec3::dot(ub[2], n));
			const float dist = SimdVec3::dot(d, n), pen = ra + rb - std::abs(dist);
			if (pen < -slop) return patch;
			if (pen < best_edge_pen) { best_edge_pen = pen; best_ei = i; best_ej = j; best_edge_n = (dist >= 0.0f) ? n : -n; }
		}
	}
	const float min_dim = std::min(std::min(ha[0], std::min(ha[1], ha[2])), std::min(hb[0], std::min(hb[1], hb[2])));
	const float face_abs_tol = std::min(0.005f, 0.02f * min_dim);
	if (best_ei >= 0 && best_edge_pen < best_face_pen * 0.95f - face_abs_tol) {
		SimdVec3 mid_a = ca, mid_b = cb;
		for (int k = 0; k < 3; ++k) {
			if (k != best_ei) mid_a += ua[k] * ((SimdVec3::dot(ua[k], best_edge_n) >= 0.0f) ? ha[k] : -ha[k]);
			if (k != best_ej) mid_b += ub[k] * ((SimdVec3::dot(ub[k], -best_edge_n) >= 0.0f) ? hb[k] : -hb[k]);
		}
		float s = 0.0f, t = 0.0f; SimdVec3 pa, pb;
		closest_points_segment_segment(mid_a - ua[best_ei] * ha[best_ei], mid_a + ua[best_ei] * ha[best_ei],
		                               mid_b - ub[best_ej] * hb[best_ej], mid_b + ub[best_ej] * hb[best_ej], s, t, pa, pb);
		patch.normal = best_edge_n; patch.penetration = std::max(0.0f, best_edge_pen); patch.count = 1u;
		patch.points_a[0] = pa; patch.points_b[0] = pb;
		return patch;
	}
	const bool ref_is_a = best_face_axis < 3;
	const int ref_idx = ref_is_a ? best_face_axis : (best_face_axis - 3);
	const SimdVec3 *ref_ax = ref_is_a ? ua : ub, *inc_ax = ref_is_a ? ub : ua;
	const float *ref_h = ref_is_a ? ha : hb, *inc_h = ref_is_a ? hb : ha;
	const SimdVec3 ref_c = ref_is_a ? ca : cb, inc_c = ref_is_a ? cb : ca;
	const SimdVec3 ref_n = ref_is_a ? best_face_n : -best_face_n;
	SimdVec3 ref_poly[4], inc_poly[4], clipped[16], cand_a[16], cand_b[16];
	float cand_d[16]; uint32_t cand_n = 0u;
	ref_build_box_face(ref_c, ref_ax, ref_h, ref_idx, (SimdVec3::dot(ref_ax[ref_idx], ref_n) >= 0.0f) ? 1.0f : -1.0f, ref_poly);
	int inc_idx = 0; float min_dp = 1.0e30f, inc_sign = 1.0f;
	for (int k = 0; k < 3; ++k) {
		const float dp = SimdVec3::dot(inc_ax[k], ref_n);
		if (dp < min_dp) { min_dp = dp; inc_idx = k; inc_sign = 1.0f; }
		if (-dp < min_dp) { min_dp = -dp; inc_idx = k; inc_sign = -1.0f; }
	}
	ref_build_box_face(inc_c, inc_ax, inc_h, inc_idx, inc_sign, inc_poly);
	const uint32_t clip_n = clip_polygon_against_face(inc_poly, 4u, ref_poly, 4u, ref_n, clipped, 16u);
	const SimdVec3 ref_pt = ref_c + ref_n * ref_h[ref_idx];
	for (uint32_t i = 0u; i < clip_n && cand_n < 16u; ++i) {
		const float depth = SimdVec3::dot(ref_pt - clipped[i], ref_n);
		if (depth >= -slop) {
			const SimdVec3 on_ref = clipped[i] + ref_n * depth;
			cand_a[cand_n] = ref_is_a ? on_ref : clipped[i];
			cand_b[cand_n] = ref_is_a ? clipped[i] : on_ref;
			cand_d[cand_n++] = std::max(0.0f, depth);
		}
	}
	reduce_manifold_to_4(cand_a, cand_b, cand_d, cand_n, best_face_n, patch);
	return patch;
}

uint32_t legacy_hash_feature_ref(SubShapeId sub_a, SubShapeId sub_b, SimdVec3 la, SimdVec3 lb) noexcept {
	auto q = [](float v) noexcept -> uint64_t {
		return static_cast<uint64_t>(std::llround(std::clamp(static_cast<double>(v) * 100.0, -1.0e9, 1.0e9)));
	};
	uint64_t h = sub_a.bits ^ (sub_b.bits * 0x9E3779B97F4A7C15ull);
	h ^= (q(la.x()) * 0xBF58476D1CE4E5B9ull) ^ (q(la.y()) * 0x94D049BB133111EBull) ^ (q(la.z()) * 0xD6E8FEB86659FD93ull);
	h ^= (q(lb.x()) * 0xA0761D6478BD642Full) ^ (q(lb.y()) * 0xE7037ED1A0B428DBull) ^ (q(lb.z()) * 0x8EBC6AF09C88C6E3ull);
	h = (h ^ (h >> 30u)) * 0xBF58476D1CE4E5B9ull;
	h = (h ^ (h >> 27u)) * 0x94D049BB133111EBull;
	const uint32_t res = static_cast<uint32_t>(h ^ (h >> 31u));
	return res ? res : 1u;
}

} // namespace

TEST_CASE("NeonBoxBoxSat2DClipGregoriusAndFeatureIds600Pairs") {
	TestRng rng;
	rng.s = 0x5EEDBEEF99112233ull;
	constexpr float kSlop = 1.0e-3f;
	uint32_t face_hits = 0u, edge_hits = 0u, separated = 0u, rounded_hits = 0u;

	for (uint32_t i = 0u; i < 600u; ++i) {
		const BoxDesc a{SimdVec3(rng.range(0.15f, 1.2f), rng.range(0.15f, 1.2f), rng.range(0.15f, 1.2f)), 0.0f};
		const BoxDesc b{SimdVec3(rng.range(0.15f, 1.2f), rng.range(0.15f, 1.2f), rng.range(0.15f, 1.2f)), 0.0f};
		SimdQuat qa = SimdQuat::identity(), qb = SimdQuat::identity();
		SimdVec3 pa = SimdVec3::zero(), pb = SimdVec3::zero();

		if (i < 100u) {
			// Flush & slightly rotated stacked face contacts (exercises all-inside and >4-pt 2D Gregorius).
			qa = SimdQuat::from_axis_angle(SimdVec3::unit_y(), rng.range(0.0f, 3.14159f));
			qb = SimdQuat::from_axis_angle(SimdVec3::unit_y(), rng.range(0.0f, 3.14159f));
			pb = SimdVec3(rng.range(-0.15f, 0.15f), a.half_extents.y() + b.half_extents.y() - rng.range(0.01f, 0.08f), rng.range(-0.15f, 0.15f));
		} else if (i < 180u) {
			// Crossed edge-edge contacts.
			qa = SimdQuat::from_axis_angle(SimdVec3::unit_x(), 0.785398f);
			qb = SimdQuat::from_axis_angle(SimdVec3::unit_y(), 0.785398f) * SimdQuat::from_axis_angle(SimdVec3::unit_z(), 0.785398f);
			pb = SimdVec3(rng.range(-0.3f, 0.3f), rng.range(0.3f, 1.2f), rng.range(-0.3f, 0.3f));
		} else if (i < 260u) {
			// Clearly separated boxes (exercises early-out paths).
			qa = SimdQuat::from_axis_angle(SimdVec3(rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f)).normalized_or(SimdVec3::unit_y()), rng.range(0.0f, 3.14159f));
			qb = SimdQuat::from_axis_angle(SimdVec3(rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f)).normalized_or(SimdVec3::unit_x()), rng.range(0.0f, 3.14159f));
			pb = SimdVec3(rng.range(2.5f, 4.0f), rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f));
		} else {
			// Fully random poses & overlaps.
			qa = SimdQuat::from_axis_angle(SimdVec3(rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f)).normalized_or(SimdVec3::unit_y()), rng.range(0.0f, 3.14159f));
			qb = SimdQuat::from_axis_angle(SimdVec3(rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f)).normalized_or(SimdVec3::unit_x()), rng.range(0.0f, 3.14159f));
			pb = SimdVec3(rng.range(-1.5f, 1.5f), rng.range(-1.5f, 1.5f), rng.range(-1.5f, 1.5f));
		}
		const SimdMat44 tf_a = SimdMat44::from_rotation_translation(qa, pa);
		const SimdMat44 tf_b = SimdMat44::from_rotation_translation(qb, pb);

		const ContactPatch ref = legacy_box_box_sat_ref(a, tf_a, b, tf_b, kSlop);
		const ContactPatch neon = collide_box_box_sat_neon(a, tf_a, b, tf_b, kSlop);

		CHECK((ref.count > 0u) == (neon.count > 0u));
		if (neon.count == 0u) {
			++separated;
			continue;
		}
		REQUIRE(neon.count <= ContactPatch::kMaxPoints);
		CHECK(neon.normal.is_finite());
		CHECK(neon.normal.length() == doctest::Approx(1.0f).epsilon(1.0e-4f));
		CHECK(std::abs(SimdVec3::dot(neon.normal, ref.normal)) > 0.999f);
		CHECK(SimdVec3::dot(neon.normal, ref.normal) > 0.0f);
		CHECK(std::abs(neon.penetration - ref.penetration) <= 2.0e-3f);

		std::set<uint32_t> uniq_feats;
		for (uint32_t k = 0u; k < neon.count; ++k) {
			CHECK(neon.feature_ids[k] != 0u);
			uniq_feats.insert(neon.feature_ids[k]);
			CHECK(neon.points_a[k].is_finite());
			CHECK(neon.points_b[k].is_finite());
			const float d = SimdVec3::dot(neon.points_a[k] - neon.points_b[k], neon.normal);
			CHECK(d >= -1.0e-4f);
			CHECK(d <= neon.penetration + 2.0e-3f);
		}
		CHECK(uniq_feats.size() == neon.count);
		if ((neon.feature_ids[0] & 0x8000'0000u) != 0u) {
			++edge_hits;
		} else {
			++face_hits;
		}

		// Verify rounded box variant stays consistent and finite (returning false only for corner fallback).
		const float r_a = std::min(0.05f, 0.25f * std::min(a.half_extents.x(), std::min(a.half_extents.y(), a.half_extents.z())));
		const float r_b = std::min(0.05f, 0.25f * std::min(b.half_extents.x(), std::min(b.half_extents.y(), b.half_extents.z())));
		const BoxDesc ra{a.half_extents, r_a}, rb{b.half_extents, r_b};
		ContactPatch rpatch;
		if (collide_box_box_rounded_sat_neon(ra, tf_a, rb, tf_b, kSlop, rpatch) && rpatch.count > 0u) {
			++rounded_hits;
			CHECK(rpatch.normal.is_finite());
			CHECK(rpatch.normal.length() == doctest::Approx(1.0f).epsilon(1.0e-3f));
			for (uint32_t k = 0u; k < rpatch.count; ++k) {
				CHECK(rpatch.feature_ids[k] != 0u);
			}
		}
	}
	CHECK(face_hits > 100u);
	CHECK(edge_hits > 10u);
	CHECK(separated > 60u);
	CHECK(rounded_hits > 100u);

	// Exact 45-degree overlapping box (8 clipped vertices -> 4 CCW contacts via 2D Gregorius).
	const BoxDesc unit{SimdVec3(1.0f, 1.0f, 1.0f), 0.0f};
	const SimdMat44 tf0 = SimdMat44::identity();
	const SimdMat44 tf45 = SimdMat44::from_rotation_translation(
		SimdQuat::from_axis_angle(SimdVec3::unit_y(), 0.78539816f), SimdVec3(0.0f, 1.9f, 0.0f));
	const ContactPatch oct = collide_box_box_sat_neon(unit, tf0, unit, tf45, kSlop);
	REQUIRE(oct.count == 4u);
	CHECK(std::abs(oct.penetration - 0.1f) <= 1.0e-4f);
	// All 4 surviving points should be distinct extreme corners (area > 0) with unique topological IDs.
	const float dx01 = oct.points_a[1].x() - oct.points_a[0].x();
	const float dz01 = oct.points_a[1].z() - oct.points_a[0].z();
	const float dx02 = oct.points_a[2].x() - oct.points_a[0].x();
	const float dz02 = oct.points_a[2].z() - oct.points_a[0].z();
	CHECK(std::abs(dx01 * dz02 - dz01 * dx02) > 0.5f);
	CHECK(oct.feature_ids[0] != oct.feature_ids[1]);
	CHECK(oct.feature_ids[1] != oct.feature_ids[2]);
	CHECK(oct.feature_ids[2] != oct.feature_ids[3]);
}

TEST_CASE("TopologicalFeatureIdPersistsAcrossSlipAndFusedWarmStart") {
	ShapeStore shapes;
	BodyStore bodies;
	MaterialTable mats;
	Narrowphase np;
	ManifoldCache cache(64u);

	auto base_sh = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(1.5f, 0.5f, 1.5f)));
	auto top_sh = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(0.4f, 0.4f, 0.4f)));
	REQUIRE(base_sh.ok());
	REQUIRE(top_sh.ok());

	BodyHandle base = make_body(bodies, base_sh.value(), SpacePos::origin(), DQuat::identity(), MotionType::Static);
	BodyHandle top = make_body(bodies, top_sh.value(), SpacePos::from_dvec3(SimdDVec3(0.0, 0.85, 0.0)));
	const BroadPhasePair pairs[1] = {{bodies.slot_of(base), bodies.slot_of(top)}};

	core::AlignedBuffer<ContactManifold> out0, out1;
	NarrowphaseScratch scratch;
	np.collide_pairs(pairs, bodies, shapes, mats, out0, nullptr, scratch, JobTier::Performance, &cache, true);
	REQUIRE(out0.size() == 1u);
	REQUIRE(out0[0].point_count == 4u);

	uint32_t orig_feats[4] = {};
	for (uint32_t k = 0u; k < 4u; ++k) {
		orig_feats[k] = out0[0].points[k].feature_id;
		CHECK(orig_feats[k] != 0u);
		out0[0].points[k].normal_impulse = 1.0f + static_cast<float>(k) * 0.5f;
	}
	REQUIRE(cache.store_impulses_fast(out0[0]));
	cache.finalize_and_swap();

	// Slide laterally by 0.037 m (> 3x old 1 cm quantization bin) and confirm exact Pass-1 topological match!
	bodies.positions()[bodies.slot_of(top)] = SpacePos::from_dvec3(SimdDVec3(0.037, 0.85, -0.029));
	np.collide_pairs(pairs, bodies, shapes, mats, out1, nullptr, scratch, JobTier::Performance, &cache, true);
	REQUIRE(out1.size() == 1u);
	REQUIRE(out1[0].point_count == 4u);
	for (uint32_t k = 0u; k < 4u; ++k) {
		CHECK(out1[0].points[k].feature_id == orig_feats[k]);
		CHECK(out1[0].points[k].normal_impulse == doctest::Approx(1.0f + static_cast<float>(k) * 0.5f));
	}

	// Verify hash_feature_fast matches legacy FP64 llround reference on diverse inputs.
	const SimdVec3 samples[] = {
		SimdVec3(0.0f, 0.0f, 0.0f),
		SimdVec3(1.234f, -5.678f, 0.004f),
		SimdVec3(-123.456f, 999.999f, -0.006f),
		SimdVec3(1.0e8f, -1.0e8f, 42.42f),
	};
	for (std::size_t i = 0u; i < 4u; ++i) {
		for (std::size_t j = 0u; j < 4u; ++j) {
			const SubShapeId sa{static_cast<uint64_t>(i + 1u)};
			const SubShapeId sb{static_cast<uint64_t>(j + 7u)};
			CHECK(np_batch::hash_feature_fast(sa, sb, samples[i], samples[j]) ==
			      legacy_hash_feature_ref(sa, sb, samples[i], samples[j]));
		}
	}

	// Verify 2-child compound inline unwrap + fused warm-start + parallel prefix-sum compaction determinism.
	auto sp_sh = shapes.add_primitive(ConvexPrimitive::make_sphere(0.3f));
	REQUIRE(sp_sh.ok());
	CompoundChild ch[2];
	ch[0] = CompoundChild{sp_sh.value(), SimdVec3(-0.3f, 0.0f, 0.0f), SimdQuat::identity(), SimdVec3::splat(1.0f),
	                      LocalBounds{SimdVec3(-0.6f, -0.3f, -0.3f), SimdVec3(0.0f, 0.3f, 0.3f)}};
	ch[1] = CompoundChild{top_sh.value(), SimdVec3(0.4f, 0.0f, 0.0f), SimdQuat::identity(), SimdVec3::splat(1.0f),
	                      LocalBounds{SimdVec3(0.0f, -0.4f, -0.4f), SimdVec3(0.8f, 0.4f, 0.4f)}};
	auto comp_res = CompoundLayout::build(ch);
	REQUIRE(comp_res.ok());
	auto comp_sh = shapes.add_compound(std::move(comp_res.value()));
	REQUIRE(comp_sh.ok());

	std::vector<BroadPhasePair> batch_pairs;
	for (uint32_t i = 0u; i < 120u; ++i) {
		const SpacePos pa = SpacePos::from_dvec3(SimdDVec3(static_cast<double>(i) * 4.0, 0.0, 0.0));
		const SpacePos pb = pa.translated(SimdDVec3(0.1, 0.65, 0.0));
		BodyHandle ha = make_body(bodies, (i & 1u) ? comp_sh.value() : top_sh.value(), pa);
		BodyHandle hb = make_body(bodies, (i & 2u) ? comp_sh.value() : base_sh.value(), pb);
		batch_pairs.push_back(BroadPhasePair{bodies.slot_of(ha), bodies.slot_of(hb)});
	}
	NarrowphaseConfig cfg;
	cfg.parallel_grain_size = 16u;
	Narrowphase bnp(cfg);
	JobScheduler sched;
	core::AlignedBuffer<ContactManifold> ser, par;
	bnp.collide_pairs(batch_pairs, bodies, shapes, mats, ser, nullptr, scratch, JobTier::Performance, &cache, true);
	bnp.collide_pairs(batch_pairs, bodies, shapes, mats, par, &sched, scratch, JobTier::All, &cache, true);
	REQUIRE(ser.size() == par.size());
	REQUIRE(ser.size() > 100u);
	for (std::size_t i = 0u; i < ser.size(); ++i) {
		CHECK(std::memcmp(&ser[i].slot_a, &par[i].slot_a, sizeof(uint32_t)) == 0);
		CHECK(std::memcmp(&ser[i].slot_b, &par[i].slot_b, sizeof(uint32_t)) == 0);
		CHECK(ser[i].sub_a == par[i].sub_a);
		CHECK(ser[i].sub_b == par[i].sub_b);
		CHECK(ser[i].point_count == par[i].point_count);
		CHECK(std::memcmp(&ser[i].normal, &par[i].normal, sizeof(SimdVec3)) == 0);
		for (uint32_t k = 0u; k < ser[i].point_count; ++k) {
			CHECK(ser[i].points[k].feature_id == par[i].points[k].feature_id);
			CHECK(std::memcmp(&ser[i].points[k].normal_impulse, &par[i].points[k].normal_impulse, sizeof(float)) == 0);
		}
	}
}

} // TEST_SUITE

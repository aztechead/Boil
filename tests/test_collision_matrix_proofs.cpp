// Boil Physics Engine — Permanent Exhaustive Collision-Matrix Proof Suite
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include <boil/boil.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr double kCellMeters = 4096.0;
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

[[nodiscard]] bool is_finite_pos(const boil::WorldPos &p) noexcept {
	return std::isfinite(p.local_x) && std::isfinite(p.local_y) && std::isfinite(p.local_z);
}

[[nodiscard]] bool is_finite_pose(const boil::WorldPose &p) noexcept {
	return is_finite_pos(p.position) &&
		std::isfinite(p.rotation.x) && std::isfinite(p.rotation.y) &&
		std::isfinite(p.rotation.z) && std::isfinite(p.rotation.w);
}

[[nodiscard]] boil::Vec3d world_pos_to_dvec(const boil::WorldPos &p) noexcept {
	return boil::Vec3d{
		static_cast<double>(p.cell_x) * kCellMeters + p.local_x,
		static_cast<double>(p.cell_y) * kCellMeters + p.local_y,
		static_cast<double>(p.cell_z) * kCellMeters + p.local_z,
	};
}

[[nodiscard]] double vec_len(boil::Vec3d v) noexcept {
	return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

[[nodiscard]] boil::Quatf quat_axis_angle_f(boil::Vec3f axis, float angle_rad) noexcept {
	const float len = std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
	const float s = std::sin(0.5f * angle_rad) / len;
	return boil::Quatf{axis.x * s, axis.y * s, axis.z * s, std::cos(0.5f * angle_rad)};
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

[[nodiscard]] boil::ShapeHandle make_unit_cube_hull(boil::World &w, float convex_radius = 0.02f) noexcept {
	const std::array<boil::Vec3f, 8> pts = {{
		{-0.5f, -0.5f, -0.5f}, {0.5f, -0.5f, -0.5f},
		{0.5f,  0.5f, -0.5f}, {-0.5f,  0.5f, -0.5f},
		{-0.5f, -0.5f,  0.5f}, {0.5f, -0.5f,  0.5f},
		{0.5f,  0.5f,  0.5f}, {-0.5f,  0.5f,  0.5f},
	}};
	auto r = w.create_convex_hull_shape(pts, convex_radius);
	REQUIRE(r.ok());
	return r.value();
}

[[nodiscard]] boil::ShapeHandle make_slab_hull(boil::World &w, float hx, float hy, float hz) noexcept {
	const std::array<boil::Vec3f, 8> pts = {{
		{-hx, -hy, -hz}, {hx, -hy, -hz},
		{hx,  0.0f, -hz}, {-hx, 0.0f, -hz},
		{-hx, -hy,  hz}, {hx, -hy,  hz},
		{hx,  0.0f,  hz}, {-hx, 0.0f,  hz},
	}};
	auto r = w.create_convex_hull_shape(pts, 0.02f);
	REQUIRE(r.ok());
	return r.value();
}

[[nodiscard]] boil::ShapeHandle make_flat_quad_mesh(boil::World &w, float hx, float hz) noexcept {
	// Upward (+Y) winding matching HeightFieldGrid convention.
	const std::array<boil::Vec3f, 4> verts = {{
		{-hx, 0.0f, -hz}, {-hx, 0.0f, hz},
		{ hx, 0.0f,  hz}, { hx, 0.0f, -hz},
	}};
	const std::array<uint32_t, 6> idx = {{0u, 1u, 2u, 0u, 2u, 3u}};
	auto r = w.create_triangle_mesh_shape(verts, idx);
	REQUIRE(r.ok());
	return r.value();
}

[[nodiscard]] boil::ShapeHandle make_box_mesh(boil::World &w, float x0, float x1, float hy, float hz) noexcept {
	const std::array<boil::Vec3f, 8> verts = {{
		{x0, -hy, -hz}, {x1, -hy, -hz}, {x1,  hy, -hz}, {x0,  hy, -hz},
		{x0, -hy,  hz}, {x1, -hy,  hz}, {x1,  hy,  hz}, {x0,  hy,  hz},
	}};
	// Outward-wound closed box mesh (12 triangles).
	const std::array<uint32_t, 36> idx = {{
		0u, 4u, 7u, 0u, 7u, 3u, // -X
		1u, 2u, 6u, 1u, 6u, 5u, // +X
		0u, 1u, 5u, 0u, 5u, 4u, // -Y
		3u, 7u, 6u, 3u, 6u, 2u, // +Y
		0u, 3u, 2u, 0u, 2u, 1u, // -Z
		4u, 5u, 6u, 4u, 6u, 7u, // +Z
	}};
	auto r = w.create_triangle_mesh_shape(verts, idx);
	REQUIRE(r.ok());
	return r.value();
}

[[nodiscard]] boil::ShapeHandle make_compound_two_box(boil::World &w) noexcept {
	auto half_box = w.create_box_shape(boil::Vec3f{0.5f, 0.25f, 0.5f}, 0.02f);
	REQUIRE(half_box.ok());
	const std::array<boil::CompoundChildDesc, 2> children = {{
		boil::CompoundChildDesc{half_box.value(), boil::Vec3f{0.0f, -0.25f, 0.0f}, boil::Quatf::identity(), boil::Vec3f{1.0f, 1.0f, 1.0f}},
		boil::CompoundChildDesc{half_box.value(), boil::Vec3f{0.0f,  0.25f, 0.0f}, boil::Quatf::identity(), boil::Vec3f{1.0f, 1.0f, 1.0f}},
	}};
	auto r = w.create_compound_shape(children);
	REQUIRE(r.ok());
	return r.value();
}

struct DynShapeEntry {
	const char *name = "";
	boil::ShapeHandle shape{};
	double half_x = 0.5;
	double bottom_offset_y = 0.5; // local distance from shape center down to bottom face
	boil::Vec3d center_offset{};  // shape center in body-local space (non-zero for Transformed / OffsetCom)
	bool flat_bottom = false;
	bool check_upright = false;
	bool is_offset_com = false;
};

[[nodiscard]] std::array<DynShapeEntry, 14> make_drop_shapes(boil::World &w) noexcept {
	auto sphere = w.create_sphere_shape(0.5f);
	auto box0 = w.create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.0f);
	auto boxr = w.create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.02f);
	auto cap = w.create_capsule_shape(0.35f, 0.25f);
	auto tcap = w.create_tapered_capsule_shape(0.35f, 0.20f, 0.30f);
	auto cyl0 = w.create_cylinder_shape(0.5f, 0.4f, 0.0f);
	auto cylr = w.create_cylinder_shape(0.5f, 0.4f, 0.02f);
	auto tcyl = w.create_tapered_cylinder_shape(0.5f, 0.30f, 0.45f, 0.02f);
	auto scaled_base = w.create_box_shape(boil::Vec3f{0.4f, 0.5f, 0.4f}, 0.02f);
	auto xform_base = w.create_box_shape(boil::Vec3f{0.5f, 0.3f, 0.5f}, 0.02f);
	REQUIRE(sphere.ok());
	REQUIRE(box0.ok());
	REQUIRE(boxr.ok());
	REQUIRE(cap.ok());
	REQUIRE(tcap.ok());
	REQUIRE(cyl0.ok());
	REQUIRE(cylr.ok());
	REQUIRE(tcyl.ok());
	REQUIRE(scaled_base.ok());
	REQUIRE(xform_base.ok());

	auto hull = make_unit_cube_hull(w, 0.02f);
	auto comp = make_compound_two_box(w);
	auto scaled_nu = w.create_scaled_shape(scaled_base.value(), boil::Vec3f{2.0f, 0.5f, 1.0f});
	auto scaled_neg = w.create_scaled_shape(boxr.value(), boil::Vec3f{-1.0f, 1.0f, 1.0f});
	auto xformed = w.create_transformed_shape(xform_base.value(), boil::Vec3f{0.0f, 0.1f, 0.0f}, boil::Quatf::identity());
	auto offset_com = w.create_offset_com_shape(sphere.value(), boil::Vec3f{3.0f, 0.0f, 0.0f});
	REQUIRE(scaled_nu.ok());
	REQUIRE(scaled_neg.ok());
	REQUIRE(xformed.ok());
	REQUIRE(offset_com.ok());

	return {{
		{"Sphere", sphere.value(), 0.5, 0.5, {0.0, 0.0, 0.0}, false, false, false},
		{"Box(r=0)", box0.value(), 0.5, 0.5, {0.0, 0.0, 0.0}, true, true, false},
		{"Box(r=0.02)", boxr.value(), 0.5, 0.5, {0.0, 0.0, 0.0}, true, true, false},
		{"Capsule", cap.value(), 0.25, 0.60, {0.0, 0.0, 0.0}, false, false, false},
		{"TaperedCapsule", tcap.value(), 0.30, 0.65, {0.0, 0.0, 0.0}, false, false, false},
		{"Cylinder(r=0)", cyl0.value(), 0.4, 0.5, {0.0, 0.0, 0.0}, true, true, false},
		{"Cylinder(r=0.02)", cylr.value(), 0.4, 0.5, {0.0, 0.0, 0.0}, true, true, false},
		{"TaperedCylinder", tcyl.value(), 0.45, 0.5, {0.0, 0.0, 0.0}, true, true, false},
		{"ConvexHull", hull, 0.5, 0.5, {0.0, 0.0, 0.0}, true, true, false},
		{"Compound(2Box)", comp, 0.5, 0.5, {0.0, 0.0, 0.0}, true, true, false},
		{"Scaled(NU)", scaled_nu.value(), 0.8, 0.25, {0.0, 0.0, 0.0}, true, true, false},
		{"Scaled(NegX)", scaled_neg.value(), 0.5, 0.5, {0.0, 0.0, 0.0}, true, true, false},
		{"Transformed(Box)", xformed.value(), 0.5, 0.3, {0.0, 0.1, 0.0}, true, true, false},
		{"OffsetCom(Sphere)", offset_com.value(), 0.5, 0.5, {-3.0, 0.0, 0.0}, false, false, true},
	}};
}

[[nodiscard]] std::array<DynShapeEntry, 10> make_core_shapes(boil::World &w) noexcept {
	auto sphere = w.create_sphere_shape(0.5f);
	auto box = w.create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.02f);
	auto cap = w.create_capsule_shape(0.30f, 0.25f);
	auto tcap = w.create_tapered_capsule_shape(0.30f, 0.20f, 0.28f);
	auto cyl = w.create_cylinder_shape(0.5f, 0.4f, 0.02f);
	auto tcyl = w.create_tapered_cylinder_shape(0.5f, 0.30f, 0.45f, 0.02f);
	auto scaled_base = w.create_box_shape(boil::Vec3f{0.4f, 0.5f, 0.4f}, 0.02f);
	REQUIRE(sphere.ok());
	REQUIRE(box.ok());
	REQUIRE(cap.ok());
	REQUIRE(tcap.ok());
	REQUIRE(cyl.ok());
	REQUIRE(tcyl.ok());
	REQUIRE(scaled_base.ok());

	auto hull = make_unit_cube_hull(w, 0.02f);
	auto comp = make_compound_two_box(w);
	auto scaled_nu = w.create_scaled_shape(scaled_base.value(), boil::Vec3f{2.0f, 0.5f, 1.0f});
	auto offset_com = w.create_offset_com_shape(sphere.value(), boil::Vec3f{3.0f, 0.0f, 0.0f});
	REQUIRE(scaled_nu.ok());
	REQUIRE(offset_com.ok());

	return {{
		{"Sphere", sphere.value(), 0.5, 0.5, {0.0, 0.0, 0.0}, false, false, false},
		{"Box", box.value(), 0.5, 0.5, {0.0, 0.0, 0.0}, true, true, false},
		{"Capsule", cap.value(), 0.25, 0.55, {0.0, 0.0, 0.0}, false, false, false},
		{"TaperedCapsule", tcap.value(), 0.28, 0.58, {0.0, 0.0, 0.0}, false, false, false},
		{"Cylinder", cyl.value(), 0.4, 0.5, {0.0, 0.0, 0.0}, true, true, false},
		{"TaperedCylinder", tcyl.value(), 0.45, 0.5, {0.0, 0.0, 0.0}, true, true, false},
		{"ConvexHull", hull, 0.5, 0.5, {0.0, 0.0, 0.0}, true, true, false},
		{"Compound(2Box)", comp, 0.5, 0.5, {0.0, 0.0, 0.0}, true, true, false},
		{"Scaled(NU)", scaled_nu.value(), 0.8, 0.25, {0.0, 0.0, 0.0}, true, true, false},
		{"OffsetCom(Sphere)", offset_com.value(), 0.5, 0.5, {-3.0, 0.0, 0.0}, false, false, true},
	}};
}

[[nodiscard]] boil::Vec3d shape_center_world(const boil::WorldPose &pose, const DynShapeEntry &entry) noexcept {
	const boil::Vec3d p = world_pos_to_dvec(pose.position);
	const boil::Vec3d off = rotate_vec(pose.rotation, entry.center_offset);
	return boil::Vec3d{p.x + off.x, p.y + off.y, p.z + off.z};
}

} // namespace

TEST_SUITE("CollisionMatrixProofs") {

	TEST_CASE("AllShapesDiscreteDropMatrix") {
		enum class TargetKind : uint8_t {
			Plane = 0,
			Box,
			Cylinder,
			ConvexHull,
			TriangleMesh,
			FlatHeightField,
			CrateredHeightField,
			CompoundBox,
			ScaledBox,
		};

		const std::array<TargetKind, 9> targets = {{
			TargetKind::Plane,
			TargetKind::Box,
			TargetKind::Cylinder,
			TargetKind::ConvexHull,
			TargetKind::TriangleMesh,
			TargetKind::FlatHeightField,
			TargetKind::CrateredHeightField,
			TargetKind::CompoundBox,
			TargetKind::ScaledBox,
		}};

		for (const TargetKind tk : targets) {
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			bool is_cratered = (tk == TargetKind::CrateredHeightField);
			double crater_floor_y = 0.0;

			if (tk == TargetKind::FlatHeightField || tk == TargetKind::CrateredHeightField) {
				boil::TerrainDesc td{};
				td.origin = boil::WorldPos::from_meters(-16.0, 0.0, -16.0);
				td.width = 33u;
				td.height = 33u;
				td.cell_scale = boil::Vec3f{1.0f, 1.0f, 1.0f};
				td.deformable = is_cratered;
				auto th = w->create_terrain(td);
				REQUIRE(th.ok());
				if (is_cratered) {
					auto cr = w->apply_terrain_crater(th.value(), boil::WorldPos::from_meters(0.0, 0.0, 0.0), 40000.0f, 2.5f);
					REQUIRE(cr.ok());
					REQUIRE(cr.value().deformed);
					auto hs = w->sample_terrain_height(th.value(), 0.0, 0.0);
					REQUIRE(hs.ok());
					crater_floor_y = static_cast<double>(hs.value());
				}
			} else {
				boil::ShapeHandle st{};
				boil::WorldPos spos = boil::WorldPos::from_meters(0.0, -0.5, 0.0);
				switch (tk) {
				case TargetKind::Plane: {
					auto r = w->create_plane_shape(boil::Vec3f{0.0f, 1.0f, 0.0f}, 0.0f);
					REQUIRE(r.ok());
					st = r.value();
					spos = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
					break;
				}
				case TargetKind::Box: {
					auto r = w->create_box_shape(boil::Vec3f{10.0f, 0.5f, 10.0f}, 0.0f);
					REQUIRE(r.ok());
					st = r.value();
					break;
				}
				case TargetKind::Cylinder: {
					auto r = w->create_cylinder_shape(0.5f, 4.0f, 0.02f);
					REQUIRE(r.ok());
					st = r.value();
					break;
				}
				case TargetKind::ConvexHull:
					st = make_slab_hull(*w, 6.0f, 1.0f, 6.0f);
					spos = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
					break;
				case TargetKind::TriangleMesh:
					st = make_flat_quad_mesh(*w, 8.0f, 8.0f);
					spos = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
					break;
				case TargetKind::CompoundBox: {
					auto b = w->create_box_shape(boil::Vec3f{10.0f, 0.5f, 10.0f}, 0.0f);
					REQUIRE(b.ok());
					const std::array<boil::CompoundChildDesc, 1> ch = {{
						boil::CompoundChildDesc{b.value(), boil::Vec3f{0.0f, 0.0f, 0.0f}, boil::Quatf::identity(), boil::Vec3f{1.0f, 1.0f, 1.0f}},
					}};
					auto r = w->create_compound_shape(ch);
					REQUIRE(r.ok());
					st = r.value();
					break;
				}
				case TargetKind::ScaledBox: {
					auto b = w->create_box_shape(boil::Vec3f{5.0f, 1.0f, 5.0f}, 0.0f);
					REQUIRE(b.ok());
					auto r = w->create_scaled_shape(b.value(), boil::Vec3f{2.0f, 0.5f, 1.0f});
					REQUIRE(r.ok());
					st = r.value();
					break;
				}
				default:
					break;
				}
				boil::BodyDesc sd{};
				sd.shape = st;
				sd.motion_type = boil::MotionType::Static;
				sd.position = spos;
				sd.start_active = false;
				REQUIRE(w->create_body(sd).ok());
			}

			const auto dyn_shapes = make_drop_shapes(*w);
			for (std::size_t si = 0u; si < dyn_shapes.size(); ++si) {
				const DynShapeEntry &ds = dyn_shapes[si];
				INFO("target=", static_cast<int>(tk), " shape_idx=", si);
				boil::BodyDesc bd{};
				bd.shape = ds.shape;
				bd.motion_type = boil::MotionType::Dynamic;
				bd.mass = 5.0f;
				bd.linear_damping = 0.08f;
				bd.angular_damping = 0.12f;
				const double spawn_center_y = ds.bottom_offset_y + 0.35;
				bd.position = boil::WorldPos::from_meters(
					-ds.center_offset.x, spawn_center_y - ds.center_offset.y, -ds.center_offset.z);
				auto bh = w->create_body(bd);
				REQUIRE(bh.ok());

				for (int i = 0; i < 120; ++i) {
					REQUIRE(w->step(kDt).ok());
				}

				const auto pose = w->get_body_pose(bh.value()).value();
				REQUIRE(is_finite_pose(pose));
				const boil::Vec3d center = shape_center_world(pose, ds);
				REQUIRE(is_finite3d(center));

				if (is_cratered) {
					CHECK(center.y >= crater_floor_y + ds.bottom_offset_y - 0.35);
					CHECK(center.y <= ds.bottom_offset_y + 0.35);
				} else {
					const double expected_center_y = ds.bottom_offset_y;
					const double min_center_y = ds.flat_bottom ? (expected_center_y - 0.08) : 0.16;
					CHECK(center.y >= min_center_y);
					CHECK(center.y <= expected_center_y + 0.10);
					if (ds.check_upright && ds.flat_bottom) {
						const boil::Vec3d up = rotate_vec(pose.rotation, boil::Vec3d{0.0, 1.0, 0.0});
						CHECK(up.y > 0.98);
						CHECK(std::abs(center.x) < 0.08);
						CHECK(std::abs(center.z) < 0.08);
					}
				}
				REQUIRE(w->destroy_body(bh.value()));
			}

			// Specifically verify Compound(local_scale={2, 0.5, 1}) -> StaticCylinder.
			if (tk == TargetKind::Cylinder) {
				auto inner = w->create_box_shape(boil::Vec3f{0.4f, 0.5f, 0.4f}, 0.02f);
				REQUIRE(inner.ok());
				const std::array<boil::CompoundChildDesc, 1> ch = {{
					boil::CompoundChildDesc{inner.value(), boil::Vec3f{0.0f, 0.0f, 0.0f}, boil::Quatf::identity(), boil::Vec3f{2.0f, 0.5f, 1.0f}},
				}};
				auto cs = w->create_compound_shape(ch);
				REQUIRE(cs.ok());
				boil::BodyDesc bd{};
				bd.shape = cs.value();
				bd.motion_type = boil::MotionType::Dynamic;
				bd.mass = 5.0f;
				bd.position = boil::WorldPos::from_meters(0.0, 0.60, 0.0);
				auto bh = w->create_body(bd);
				REQUIRE(bh.ok());
				for (int i = 0; i < 120; ++i) {
					REQUIRE(w->step(kDt).ok());
				}
				const auto pose = w->get_body_pose(bh.value()).value();
				REQUIRE(is_finite_pose(pose));
				const boil::Vec3d up = rotate_vec(pose.rotation, boil::Vec3d{0.0, 1.0, 0.0});
				CHECK(pose.position.local_y == doctest::Approx(0.25).epsilon(0.08));
				CHECK(up.y > 0.98);
				CHECK(std::abs(pose.position.local_x) < 0.08);
				CHECK(std::abs(pose.position.local_z) < 0.08);
			}

			boil::World::destroy(w);
		}
	}

	TEST_CASE("AllShapesDynamicDynamicBounceMatrix") {
		auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
		REQUIRE(wr.ok());
		boil::World *w = wr.value();

		boil::MaterialDesc mat{};
		mat.friction_static = 0.0f;
		mat.friction_kinetic = 0.0f;
		mat.restitution = 0.8f;
		mat.density = 1000.0f;
		auto mat_id = w->register_material(mat);
		REQUIRE(mat_id.ok());

		const auto shapes = make_core_shapes(*w);
		constexpr double kMass = 10.0;
		constexpr double kSpeed = 5.0;

		for (std::size_t i = 0u; i < shapes.size(); ++i) {
			for (std::size_t j = i; j < shapes.size(); ++j) {
				const DynShapeEntry &sa = shapes[i];
				const DynShapeEntry &sb = shapes[j];
				INFO("pair_i=", i, " pair_j=", j);

				boil::BodyDesc ba{};
				ba.shape = sa.shape;
				ba.material = mat_id.value();
				ba.motion_type = boil::MotionType::Dynamic;
				ba.mass = static_cast<float>(kMass);
				ba.linear_damping = 0.0f;
				ba.angular_damping = 0.0f;
				ba.position = boil::WorldPos::from_meters(-1.5 - sa.center_offset.x, -sa.center_offset.y, -sa.center_offset.z);
				ba.linear_velocity = boil::Vec3d{kSpeed, 0.0, 0.0};

				boil::BodyDesc bb = ba;
				bb.shape = sb.shape;
				bb.position = boil::WorldPos::from_meters(1.5 - sb.center_offset.x, -sb.center_offset.y, -sb.center_offset.z);
				bb.linear_velocity = boil::Vec3d{-kSpeed, 0.0, 0.0};

				auto ha = w->create_body(ba);
				auto hb = w->create_body(bb);
				REQUIRE(ha.ok());
				REQUIRE(hb.ok());

				for (int step = 0; step < 60; ++step) {
					REQUIRE(w->step(kDt).ok());
				}

				const auto pose_a = w->get_body_pose(ha.value()).value();
				const auto pose_b = w->get_body_pose(hb.value()).value();
				const auto va = w->get_body_linear_velocity(ha.value()).value();
				const auto vb = w->get_body_linear_velocity(hb.value()).value();
				REQUIRE(is_finite_pose(pose_a));
				REQUIRE(is_finite_pose(pose_b));
				REQUIRE(is_finite3d(va));
				REQUIRE(is_finite3d(vb));

				const boil::Vec3d ca = shape_center_world(pose_a, sa);
				const boil::Vec3d cb = shape_center_world(pose_b, sb);
				const double min_bounce = (sa.is_offset_com || sb.is_offset_com) ? 0.1 : 1.0;
				CHECK(ca.x < cb.x);
				CHECK(va.x < -min_bounce);
				CHECK(vb.x > min_bounce);

				const boil::Vec3d p_tot{
					kMass * (va.x + vb.x),
					kMass * (va.y + vb.y),
					kMass * (va.z + vb.z),
				};
				CHECK(vec_len(p_tot) < 2.0e-2);

				REQUIRE(w->destroy_body(ha.value()));
				REQUIRE(w->destroy_body(hb.value()));
			}
		}

		boil::World::destroy(w);
	}

	TEST_CASE("AllShapesLinearCastCcdMatrix") {
		enum class WallKind : uint8_t {
			ThinBox = 0,
			Plane,
			TriangleMesh,
			HeightField,
			CompoundMesh,
			Cylinder,
			Sphere,
		};

		const std::array<WallKind, 7> walls = {{
			WallKind::ThinBox,
			WallKind::Plane,
			WallKind::TriangleMesh,
			WallKind::HeightField,
			WallKind::CompoundMesh,
			WallKind::Cylinder,
			WallKind::Sphere,
		}};

		for (const WallKind wk : walls) {
			auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			boil::MaterialDesc mat{};
			mat.friction_static = 0.0f;
			mat.friction_kinetic = 0.0f;
			mat.restitution = 0.8f;
			auto mat_id = w->register_material(mat);
			REQUIRE(mat_id.ok());

			const bool vertical_hf = (wk == WallKind::HeightField);
			if (vertical_hf) {
				boil::TerrainDesc td{};
				td.origin = boil::WorldPos::from_meters(-16.0, 0.0, -16.0);
				td.width = 33u;
				td.height = 33u;
				td.cell_scale = boil::Vec3f{1.0f, 1.0f, 1.0f};
				td.material = mat_id.value();
				td.deformable = false;
				REQUIRE(w->create_terrain(td).ok());
			} else {
				boil::ShapeHandle ws{};
				boil::WorldPos wp = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
				switch (wk) {
				case WallKind::ThinBox: {
					auto r = w->create_box_shape(boil::Vec3f{0.05f, 5.0f, 5.0f}, 0.0f);
					REQUIRE(r.ok());
					ws = r.value();
					break;
				}
				case WallKind::Plane: {
					auto r = w->create_plane_shape(boil::Vec3f{-1.0f, 0.0f, 0.0f}, 0.0f);
					REQUIRE(r.ok());
					ws = r.value();
					break;
				}
				case WallKind::TriangleMesh:
					ws = make_box_mesh(*w, 0.0f, 0.05f, 5.0f, 5.0f);
					break;
				case WallKind::CompoundMesh: {
					const boil::ShapeHandle m = make_box_mesh(*w, 0.0f, 0.05f, 5.0f, 5.0f);
					const std::array<boil::CompoundChildDesc, 1> ch = {{
						boil::CompoundChildDesc{m, boil::Vec3f{0.0f, 0.0f, 0.0f}, boil::Quatf::identity(), boil::Vec3f{1.0f, 1.0f, 1.0f}},
					}};
					auto r = w->create_compound_shape(ch);
					REQUIRE(r.ok());
					ws = r.value();
					break;
				}
				case WallKind::Cylinder: {
					auto r = w->create_cylinder_shape(5.0f, 1.0f, 0.02f);
					REQUIRE(r.ok());
					ws = r.value();
					wp = boil::WorldPos::from_meters(1.0, 0.0, 0.0);
					break;
				}
				case WallKind::Sphere: {
					auto r = w->create_sphere_shape(1.0f);
					REQUIRE(r.ok());
					ws = r.value();
					wp = boil::WorldPos::from_meters(1.0, 0.0, 0.0);
					break;
				}
				default:
					break;
				}
				boil::BodyDesc wd{};
				wd.shape = ws;
				wd.material = mat_id.value();
				wd.motion_type = boil::MotionType::Static;
				wd.position = wp;
				wd.start_active = false;
				REQUIRE(w->create_body(wd).ok());
			}

			const auto proj_shapes = make_core_shapes(*w);
			for (std::size_t pi = 0u; pi < proj_shapes.size(); ++pi) {
				const DynShapeEntry &ps = proj_shapes[pi];
				INFO("wall=", static_cast<int>(wk), " proj_idx=", pi);
				boil::BodyDesc pd{};
				pd.shape = ps.shape;
				pd.material = mat_id.value();
				pd.motion_type = boil::MotionType::Dynamic;
				pd.motion_quality = boil::MotionQuality::LinearCast;
				pd.mass = 10.0f;
				pd.linear_damping = 0.0f;
				pd.angular_damping = 0.0f;
				if (vertical_hf) {
					pd.position = boil::WorldPos::from_meters(-ps.center_offset.x, 2.5 - ps.center_offset.y, -ps.center_offset.z);
					pd.linear_velocity = boil::Vec3d{0.0, -300.0, 0.0};
				} else {
					pd.position = boil::WorldPos::from_meters(-2.5 - ps.center_offset.x, -ps.center_offset.y, -ps.center_offset.z);
					pd.linear_velocity = boil::Vec3d{300.0, 0.0, 0.0};
				}
				auto ph = w->create_body(pd);
				REQUIRE(ph.ok());

				for (int step = 0; step < 3; ++step) {
					REQUIRE(w->step(kDt).ok());
				}

				const auto pose = w->get_body_pose(ph.value()).value();
				const auto vel = w->get_body_linear_velocity(ph.value()).value();
				REQUIRE(is_finite_pose(pose));
				REQUIRE(is_finite3d(vel));
				const boil::Vec3d c = shape_center_world(pose, ps);
				if (vertical_hf) {
					CHECK(c.y > 0.0);
					CHECK(vel.y > 0.0);
				} else {
					CHECK(c.x < 0.05);
					CHECK(vel.x < 0.0);
				}
				REQUIRE(w->destroy_body(ph.value()));
			}
			boil::World::destroy(w);
		}

		// LinearCast projectile hitting a resting sleeping dynamic Box (momentum transfer + wake).
		{
			auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			boil::MaterialDesc mat{};
			mat.friction_static = 0.0f;
			mat.friction_kinetic = 0.0f;
			mat.restitution = 0.8f;
			auto mat_id = w->register_material(mat);
			REQUIRE(mat_id.ok());

			auto target_box = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.02f);
			REQUIRE(target_box.ok());
			const auto proj_shapes = make_core_shapes(*w);
			for (const DynShapeEntry &ps : proj_shapes) {
				INFO("dyn_target projectile=", ps.name);
				boil::BodyDesc td{};
				td.shape = target_box.value();
				td.material = mat_id.value();
				td.motion_type = boil::MotionType::Dynamic;
				td.mass = 10.0f;
				td.linear_damping = 0.0f;
				td.angular_damping = 0.0f;
				td.start_active = false;
				td.position = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
				auto th = w->create_body(td);
				REQUIRE(th.ok());

				boil::BodyDesc pd{};
				pd.shape = ps.shape;
				pd.material = mat_id.value();
				pd.motion_type = boil::MotionType::Dynamic;
				pd.motion_quality = boil::MotionQuality::LinearCast;
				pd.mass = 10.0f;
				pd.linear_damping = 0.0f;
				pd.angular_damping = 0.0f;
				pd.position = boil::WorldPos::from_meters(-2.5 - ps.center_offset.x, -ps.center_offset.y, -ps.center_offset.z);
				pd.linear_velocity = boil::Vec3d{300.0, 0.0, 0.0};
				auto ph = w->create_body(pd);
				REQUIRE(ph.ok());

				for (int step = 0; step < 3; ++step) {
					REQUIRE(w->step(kDt).ok());
				}

				const auto pp = w->get_body_pose(ph.value()).value();
				const auto tp = w->get_body_pose(th.value()).value();
				const auto pv = w->get_body_linear_velocity(ph.value()).value();
				const auto tv = w->get_body_linear_velocity(th.value()).value();
				const boil::Vec3d pc = shape_center_world(pp, ps);
				CHECK(pc.x < tp.position.local_x);
				CHECK(tv.x > 50.0);
				CHECK(tp.position.local_x > 0.0);
				const boil::Vec3d p_err{
					10.0 * (pv.x + tv.x) - 3000.0,
					10.0 * (pv.y + tv.y),
					10.0 * (pv.z + tv.z),
				};
				CHECK(vec_len(p_err) < 0.5);

				REQUIRE(w->destroy_body(ph.value()));
				REQUIRE(w->destroy_body(th.value()));
			}
			boil::World::destroy(w);
		}

		// Head-on LinearCast (+100 m/s) vs Discrete (-100 m/s), gap 2.0 m (Auditor 1 P1-1).
		{
			auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			boil::MaterialDesc mat{};
			mat.friction_static = 0.0f;
			mat.friction_kinetic = 0.0f;
			mat.restitution = 1.0f;
			auto mat_id = w->register_material(mat);
			REQUIRE(mat_id.ok());

			auto sph = w->create_sphere_shape(0.5f);
			REQUIRE(sph.ok());

			boil::BodyDesc a{};
			a.shape = sph.value();
			a.material = mat_id.value();
			a.motion_quality = boil::MotionQuality::LinearCast;
			a.mass = 10.0f;
			a.linear_damping = 0.0f;
			a.angular_damping = 0.0f;
			a.position = boil::WorldPos::from_meters(-1.0, 0.0, 0.0);
			a.linear_velocity = boil::Vec3d{100.0, 0.0, 0.0};

			boil::BodyDesc b = a;
			b.motion_quality = boil::MotionQuality::Discrete;
			b.position = boil::WorldPos::from_meters(1.0, 0.0, 0.0);
			b.linear_velocity = boil::Vec3d{-100.0, 0.0, 0.0};

			auto ha = w->create_body(a);
			auto hb = w->create_body(b);
			REQUIRE(ha.ok());
			REQUIRE(hb.ok());

			REQUIRE(w->step(kDt).ok());
			REQUIRE(w->step(kDt).ok());

			const auto pa = w->get_body_pose(ha.value()).value().position;
			const auto pb = w->get_body_pose(hb.value()).value().position;
			const auto va = w->get_body_linear_velocity(ha.value()).value();
			const auto vb = w->get_body_linear_velocity(hb.value()).value();
			CHECK(pa.local_x < pb.local_x);
			CHECK(va.x < -50.0);
			CHECK(vb.x > 50.0);
			CHECK(std::abs(va.x + vb.x) < 1.0e-2);
			boil::World::destroy(w);
		}

		// kDofTx-only LinearCast sphere hitting 45 deg wall with e=1 (Auditor 1 P1-2).
		{
			auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			boil::MaterialDesc mat{};
			mat.friction_static = 0.0f;
			mat.friction_kinetic = 0.0f;
			mat.restitution = 1.0f;
			auto mat_id = w->register_material(mat);
			REQUIRE(mat_id.ok());

			const float s = 0.70710678f;
			auto wall = w->create_plane_shape(boil::Vec3f{-s, s, 0.0f}, 0.0f);
			auto sph = w->create_sphere_shape(0.5f);
			REQUIRE(wall.ok());
			REQUIRE(sph.ok());

			boil::BodyDesc wd{};
			wd.shape = wall.value();
			wd.material = mat_id.value();
			wd.motion_type = boil::MotionType::Static;
			wd.start_active = false;
			REQUIRE(w->create_body(wd).ok());

			boil::BodyDesc sd{};
			sd.shape = sph.value();
			sd.material = mat_id.value();
			sd.motion_quality = boil::MotionQuality::LinearCast;
			sd.dof_mask = boil::kDofTx;
			sd.mass = 5.0f;
			sd.linear_damping = 0.0f;
			sd.angular_damping = 0.0f;
			sd.position = boil::WorldPos::from_meters(-2.0, 0.0, 0.0);
			sd.linear_velocity = boil::Vec3d{300.0, 0.0, 0.0};
			auto sh = w->create_body(sd);
			REQUIRE(sh.ok());

			for (int step = 0; step < 3; ++step) {
				REQUIRE(w->step(kDt).ok());
			}
			const auto p = w->get_body_pose(sh.value()).value().position;
			const auto v = w->get_body_linear_velocity(sh.value()).value();
			CHECK(p.local_x < 0.0);
			CHECK(v.x < -100.0);
			CHECK(std::abs(p.local_y) < 1.0e-5);
			CHECK(std::abs(p.local_z) < 1.0e-5);
			boil::World::destroy(w);
		}
	}

	TEST_CASE("AllShapesSpatialQueriesAndSdfTunnelMatrix") {
		auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
		REQUIRE(wr.ok());
		boil::World *w = wr.value();

		int q_idx = 0;
		auto verify_shape_query = [&](const char *label, boil::ShapeHandle shape, boil::WorldPos body_pos,
		                              boil::Vec3d center, boil::Vec3d ray_origin, boil::Vec3d ray_dir,
		                              double expected_dist, boil::Vec3d graze_pt, boil::Vec3d miss_pt,
		                              bool solid_interior = true) {
			(void)label;
			INFO("query_idx=", q_idx++);
			boil::BodyDesc bd{};
			bd.shape = shape;
			bd.motion_type = boil::MotionType::Static;
			bd.position = body_pos;
			bd.start_active = false;
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());

			const boil::RayHitReport hit = w->ray_cast(boil::WorldPos::from_vec3d(ray_origin), ray_dir, 20.0);
			REQUIRE(hit.hit);
			CHECK(hit.body == bh.value());
			CHECK(hit.distance == doctest::Approx(expected_dist).epsilon(0.05));

			std::array<boil::BodyHandle, 8> out{};
			const boil::QueryFilterDesc qf{};
			// Strictly inside at shape center (solid shapes report 1; hollow surface shells report 0).
			const uint32_t n_in = w->overlap_sphere(boil::WorldPos::from_vec3d(center), 0.05, qf, out);
			CHECK(n_in == (solid_interior ? 1u : 0u));
			// Grazing outside surface.
			const uint32_t n_gr = w->overlap_sphere(boil::WorldPos::from_vec3d(graze_pt), 0.15, qf, out);
			CHECK(n_gr == 1u);
			// Clearly outside.
			const uint32_t n_miss = w->overlap_sphere(boil::WorldPos::from_vec3d(miss_pt), 0.10, qf, out);
			CHECK(n_miss == 0u);

			REQUIRE(w->destroy_body(bh.value()));
		};

		const boil::WorldPos origin = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
		auto sph = w->create_sphere_shape(0.5f);
		auto box0 = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.0f);
		auto boxr = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.02f);
		auto cap = w->create_capsule_shape(0.3f, 0.25f);
		auto tcap = w->create_tapered_capsule_shape(0.3f, 0.2f, 0.3f);
		auto cyl = w->create_cylinder_shape(0.5f, 0.4f, 0.02f);
		auto tcyl = w->create_tapered_cylinder_shape(0.5f, 0.3f, 0.45f, 0.02f);
		auto plane = w->create_plane_shape(boil::Vec3f{0.0f, 1.0f, 0.0f}, 0.0f);
		REQUIRE(sph.ok());
		REQUIRE(box0.ok());
		REQUIRE(boxr.ok());
		REQUIRE(cap.ok());
		REQUIRE(tcap.ok());
		REQUIRE(cyl.ok());
		REQUIRE(tcyl.ok());
		REQUIRE(plane.ok());

		const boil::ShapeHandle hull = make_unit_cube_hull(*w, 0.02f);
		const boil::ShapeHandle mesh = make_box_mesh(*w, -0.5f, 0.5f, 0.5f, 0.5f);
		const boil::ShapeHandle comp = make_compound_two_box(*w);
		auto scaled_nu = w->create_scaled_shape(box0.value(), boil::Vec3f{2.0f, 0.5f, 1.0f});
		REQUIRE(scaled_nu.ok());
		const std::array<boil::CompoundChildDesc, 1> sc_ch = {{
			boil::CompoundChildDesc{box0.value(), boil::Vec3f{0.0f, 0.0f, 0.0f}, boil::Quatf::identity(), boil::Vec3f{2.0f, 0.5f, 1.0f}},
		}};
		auto comp_scaled = w->create_compound_shape(sc_ch);
		auto xformed = w->create_transformed_shape(box0.value(), boil::Vec3f{2.0f, 0.0f, 0.0f}, boil::Quatf::identity());
		auto offcom = w->create_offset_com_shape(sph.value(), boil::Vec3f{3.0f, 0.0f, 0.0f});
		REQUIRE(comp_scaled.ok());
		REQUIRE(xformed.ok());
		REQUIRE(offcom.ok());

		verify_shape_query("Sphere", sph.value(), origin, {0, 0, 0}, {3, 0, 0}, {-1, 0, 0}, 2.5, {0.55, 0, 0}, {1.2, 0, 0});
		verify_shape_query("Box(0)", box0.value(), origin, {0, 0, 0}, {3, 0, 0}, {-1, 0, 0}, 2.5, {0.55, 0, 0}, {1.2, 0, 0});
		verify_shape_query("Box(r)", boxr.value(), origin, {0, 0, 0}, {3, 0, 0}, {-1, 0, 0}, 2.5, {0.55, 0, 0}, {1.2, 0, 0});
		verify_shape_query("Capsule", cap.value(), origin, {0, 0, 0}, {0, 3, 0}, {0, -1, 0}, 2.45, {0, 0.60, 0}, {0, 1.2, 0});
		verify_shape_query("TaperedCapsule", tcap.value(), origin, {0, 0, 0}, {0, 3, 0}, {0, -1, 0}, 2.50, {0, 0.55, 0}, {0, 1.2, 0});
		verify_shape_query("Cylinder", cyl.value(), origin, {0, 0, 0}, {0, 3, 0}, {0, -1, 0}, 2.50, {0, 0.55, 0}, {0, 1.2, 0});
		verify_shape_query("TaperedCylinder", tcyl.value(), origin, {0, 0, 0}, {0, 3, 0}, {0, -1, 0}, 2.50, {0, 0.55, 0}, {0, 1.2, 0});
		verify_shape_query("ConvexHull", hull, origin, {0, 0, 0}, {3, 0, 0}, {-1, 0, 0}, 2.5, {0.55, 0, 0}, {1.2, 0, 0});
		verify_shape_query("TriangleMesh", mesh, origin, {0, 0, 0}, {3, 0, 0}, {-1, 0, 0}, 2.5, {0.55, 0, 0}, {1.2, 0, 0}, false);
		verify_shape_query("Plane", plane.value(), origin, {0, -0.5, 0}, {0, 3, 0}, {0, -1, 0}, 3.0, {0, 0.05, 0}, {0, 0.5, 0});
		verify_shape_query("Compound(2Box)", comp, origin, {0, 0, 0}, {3, 0, 0}, {-1, 0, 0}, 2.5, {0.55, 0, 0}, {1.2, 0, 0});
		// Scaled(2, 0.5, 1) and Compound(scale=2, 0.5, 1): pins Auditor 5 Bug #3!
		verify_shape_query("Scaled(NU)", scaled_nu.value(), origin, {0, 0, 0}, {3, 0, 0}, {-1, 0, 0}, 2.0, {1.08, 0, 0}, {0, 0.55, 0});
		verify_shape_query("Compound(NU)", comp_scaled.value(), origin, {0, 0, 0}, {3, 0, 0}, {-1, 0, 0}, 2.0, {1.08, 0, 0}, {0, 0.55, 0});
		verify_shape_query("Transformed(Box)", xformed.value(), origin, {2, 0, 0}, {5, 0, 0}, {-1, 0, 0}, 2.5, {2.55, 0, 0}, {0, 0, 0});
		// OffsetCom(Sphere, {3,0,0}) -> sphere center is at (-3,0,0): pins Auditor 5 Bug #2!
		verify_shape_query("OffsetCom(Sphere)", offcom.value(), origin, {-3, 0, 0}, {0, 0, 0}, {-1, 0, 0}, 2.5, {-2.45, 0, 0}, {0, 0, 0});

		// HeightField ray & overlap check.
		{
			boil::TerrainDesc td{};
			td.origin = boil::WorldPos::from_meters(-16.0, 0.0, -16.0);
			td.width = 33u;
			td.height = 33u;
			td.cell_scale = boil::Vec3f{1.0f, 1.0f, 1.0f};
			td.deformable = false;
			auto th = w->create_terrain(td);
			REQUIRE(th.ok());
			const boil::RayHitReport hf_hit = w->ray_cast(boil::WorldPos::from_meters(0.0, 5.0, 0.0), boil::Vec3d{0.0, -1.0, 0.0}, 10.0);
			REQUIRE(hf_hit.hit);
			CHECK(hf_hit.distance == doctest::Approx(5.0).epsilon(0.05));
			std::array<boil::BodyHandle, 8> out{};
			CHECK(w->overlap_sphere(boil::WorldPos::from_meters(0.0, 0.05, 0.0), 0.15, boil::QueryFilterDesc{}, out) == 1u);
			CHECK(w->overlap_sphere(boil::WorldPos::from_meters(0.0, 1.0, 0.0), 0.10, boil::QueryFilterDesc{}, out) == 0u);
		}
		boil::World::destroy(w);

		// SDF tunnel layer: carve_terrain_tunnel + ray_cast + overlap_sphere + dynamic wall bounce (Auditor 3 P0-1 & Auditor 5 Bug #1).
		{
			auto wr2 = boil::World::create(make_world_desc(boil::Vec3d::zero()));
			REQUIRE(wr2.ok());
			boil::World *w2 = wr2.value();

			boil::TerrainDesc td{};
			td.origin = boil::WorldPos::from_meters(-16.0, 0.0, -16.0);
			td.width = 33u;
			td.height = 33u;
			td.cell_scale = boil::Vec3f{1.0f, 1.0f, 1.0f};
			td.attach_sdf_layer = true;
			td.sdf_voxel_size = 0.25f;
			auto th = w2->create_terrain(td);
			REQUIRE(th.ok());

			auto carved = w2->carve_terrain_tunnel(
				th.value(),
				boil::WorldPos::from_meters(-4.0, 4.0, 0.0),
				boil::WorldPos::from_meters(4.0, 4.0, 0.0),
				1.5f);
			REQUIRE(carved.ok());
			CHECK(carved.value() > 0.0);

			// Ray from tunnel axis upward hits tunnel rock ceiling near y = 5.5 (dist ~ 1.5).
			const boil::RayHitReport t_hit = w2->ray_cast(
				boil::WorldPos::from_meters(0.0, 4.0, 0.0), boil::Vec3d{0.0, 1.0, 0.0}, 10.0);
			REQUIRE(t_hit.hit);
			CHECK(t_hit.distance >= 1.1);
			CHECK(t_hit.distance <= 1.9);

			std::array<boil::BodyHandle, 8> out{};
			CHECK(w2->overlap_sphere(boil::WorldPos::from_meters(0.0, 4.0, 1.4), 0.3, boil::QueryFilterDesc{}, out) >= 1u);
			CHECK(w2->overlap_sphere(boil::WorldPos::from_meters(0.0, 4.0, 0.0), 0.5, boil::QueryFilterDesc{}, out) == 0u);

			// Dynamic sphere launched horizontally inside tunnel bounces off the rock wall in World::step().
			boil::MaterialDesc bmat{};
			bmat.restitution = 0.8f;
			bmat.friction_static = 0.0f;
			bmat.friction_kinetic = 0.0f;
			auto mid = w2->register_material(bmat);
			REQUIRE(mid.ok());
			auto sph2 = w2->create_sphere_shape(0.3f);
			REQUIRE(sph2.ok());
			boil::BodyDesc bd{};
			bd.shape = sph2.value();
			bd.material = mid.value();
			bd.mass = 2.0f;
			bd.linear_damping = 0.0f;
			bd.angular_damping = 0.0f;
			bd.position = boil::WorldPos::from_meters(0.0, 4.0, 0.0);
			bd.linear_velocity = boil::Vec3d{0.0, 0.0, 5.0};
			auto bh = w2->create_body(bd);
			REQUIRE(bh.ok());

			bool bounced = false;
			for (int step = 0; step < 60; ++step) {
				REQUIRE(w2->step(kDt).ok());
				const auto p = w2->get_body_pose(bh.value()).value().position;
				const auto v = w2->get_body_linear_velocity(bh.value()).value();
				REQUIRE(is_finite_pos(p));
				REQUIRE(is_finite3d(v));
				CHECK(p.local_z < 1.6);
				if (v.z < -0.5) {
					bounced = true;
					break;
				}
			}
			CHECK(bounced);
			boil::World::destroy(w2);
		}
	}

	TEST_CASE("AutoMassInertiaAndValidationProofs") {
		auto wr = boil::World::create(make_world_desc(boil::Vec3d::zero()));
		REQUIRE(wr.ok());
		boil::World *w = wr.value();

		boil::MaterialDesc mat{};
		mat.density = 1.0f;
		auto mid = w->register_material(mat);
		REQUIRE(mid.ok());

		auto unit_box = w->create_box_shape(boil::Vec3f{0.5f, 0.5f, 0.5f}, 0.0f);
		auto bar = w->create_box_shape(boil::Vec3f{2.0f, 0.2f, 0.2f}, 0.0f);
		REQUIRE(unit_box.ok());
		REQUIRE(bar.ok());

		// Compound(scale=2): mass = 8x unit cube = 8.0 kg.
		{
			const std::array<boil::CompoundChildDesc, 1> ch = {{
				boil::CompoundChildDesc{unit_box.value(), boil::Vec3f{0.0f, 0.0f, 0.0f}, boil::Quatf::identity(), boil::Vec3f{2.0f, 2.0f, 2.0f}},
			}};
			auto cs = w->create_compound_shape(ch);
			REQUIRE(cs.ok());
			boil::BodyDesc bd{};
			bd.shape = cs.value();
			bd.material = mid.value();
			bd.mass = 0.0f;
			bd.linear_damping = 0.0f;
			bd.angular_damping = 0.0f;
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());
			REQUIRE(w->apply_impulse(bh.value(), boil::Vec3d{8.0, 0.0, 0.0}).ok());
			CHECK(w->get_body_linear_velocity(bh.value()).value().x == doctest::Approx(1.0).epsilon(1.0e-3));
			REQUIRE(w->destroy_body(bh.value()));
		}

		// Compound(rot=90 deg Z bar): rotated long axis along Y -> I_y small, I_x large.
		{
			const boil::Quatf rot90z = quat_axis_angle_f(boil::Vec3f{0.0f, 0.0f, 1.0f}, boil::units::kPiF * 0.5f);
			const std::array<boil::CompoundChildDesc, 1> ch = {{
				boil::CompoundChildDesc{bar.value(), boil::Vec3f{0.0f, 0.0f, 0.0f}, rot90z, boil::Vec3f{1.0f, 1.0f, 1.0f}},
			}};
			auto cs = w->create_compound_shape(ch);
			REQUIRE(cs.ok());
			boil::BodyDesc bd{};
			bd.shape = cs.value();
			bd.material = mid.value();
			bd.mass = 0.0f;
			bd.linear_damping = 0.0f;
			bd.angular_damping = 0.0f;
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());
			REQUIRE(w->apply_torque(bh.value(), boil::Vec3d{1.0, 1.0, 0.0}).ok());
			REQUIRE(w->step(kDt).ok());
			const auto omega = w->get_body_angular_velocity(bh.value()).value();
			CHECK(omega.y > omega.x * 20.0);
			REQUIRE(w->destroy_body(bh.value()));
		}

		// Compound(offset=10 single box): inertia about COM (1/6), not ~600x origin inertia (100.17).
		{
			const std::array<boil::CompoundChildDesc, 1> ch = {{
				boil::CompoundChildDesc{unit_box.value(), boil::Vec3f{10.0f, 0.0f, 0.0f}, boil::Quatf::identity(), boil::Vec3f{1.0f, 1.0f, 1.0f}},
			}};
			auto cs = w->create_compound_shape(ch);
			REQUIRE(cs.ok());
			boil::BodyDesc bd{};
			bd.shape = cs.value();
			bd.material = mid.value();
			bd.mass = 0.0f;
			bd.linear_damping = 0.0f;
			bd.angular_damping = 0.0f;
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());
			REQUIRE(w->apply_torque(bh.value(), boil::Vec3d{0.0, 1.0, 0.0}).ok());
			REQUIRE(w->step(kDt).ok());
			const auto omega = w->get_body_angular_velocity(bh.value()).value();
			// Exact: wy = dt / (1/6) = 6 * dt = 0.1 rad/s (vs 0.000166 rad/s if shifted to origin).
			CHECK(omega.y == doctest::Approx(0.1).epsilon(0.05));
			REQUIRE(w->destroy_body(bh.value()));
		}

		// Scaled(Box, 2, 0.5, 1): m = 1.0, I_x = 1.25/12, I_y = 5/12.
		{
			auto ss = w->create_scaled_shape(unit_box.value(), boil::Vec3f{2.0f, 0.5f, 1.0f});
			REQUIRE(ss.ok());
			boil::BodyDesc bd{};
			bd.shape = ss.value();
			bd.material = mid.value();
			bd.mass = 0.0f;
			bd.linear_damping = 0.0f;
			bd.angular_damping = 0.0f;
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());
			REQUIRE(w->apply_impulse(bh.value(), boil::Vec3d{1.0, 0.0, 0.0}).ok());
			CHECK(w->get_body_linear_velocity(bh.value()).value().x == doctest::Approx(1.0).epsilon(1.0e-3));
			REQUIRE(w->apply_torque(bh.value(), boil::Vec3d{1.0, 1.0, 0.0}).ok());
			REQUIRE(w->step(kDt).ok());
			const auto omega = w->get_body_angular_velocity(bh.value()).value();
			CHECK(omega.x == doctest::Approx(kDt / (1.25 / 12.0)).epsilon(0.05));
			CHECK(omega.y == doctest::Approx(kDt / (5.0 / 12.0)).epsilon(0.05));
			REQUIRE(w->destroy_body(bh.value()));
		}

		// Transformed(Box, rot=90 deg Z bar): rotated inertia axes.
		{
			const boil::Quatf rot90z = quat_axis_angle_f(boil::Vec3f{0.0f, 0.0f, 1.0f}, boil::units::kPiF * 0.5f);
			auto ts = w->create_transformed_shape(bar.value(), boil::Vec3f{0.0f, 0.0f, 0.0f}, rot90z);
			REQUIRE(ts.ok());
			boil::BodyDesc bd{};
			bd.shape = ts.value();
			bd.material = mid.value();
			bd.mass = 0.0f;
			bd.linear_damping = 0.0f;
			bd.angular_damping = 0.0f;
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());
			REQUIRE(w->apply_torque(bh.value(), boil::Vec3d{1.0, 1.0, 0.0}).ok());
			REQUIRE(w->step(kDt).ok());
			const auto omega = w->get_body_angular_velocity(bh.value()).value();
			CHECK(omega.y > omega.x * 20.0);
			REQUIRE(w->destroy_body(bh.value()));
		}

		// Validation: reject zero and non-finite scales.
		const float nan_f = std::numeric_limits<float>::quiet_NaN();
		const float inf_f = std::numeric_limits<float>::infinity();
		CHECK_FALSE(w->create_scaled_shape(unit_box.value(), boil::Vec3f{0.0f, 1.0f, 1.0f}).ok());
		CHECK_FALSE(w->create_scaled_shape(unit_box.value(), boil::Vec3f{nan_f, 1.0f, 1.0f}).ok());
		CHECK_FALSE(w->create_scaled_shape(unit_box.value(), boil::Vec3f{1.0f, inf_f, 1.0f}).ok());

		const std::array<boil::CompoundChildDesc, 1> bad_zero = {{
			boil::CompoundChildDesc{unit_box.value(), boil::Vec3f{0.0f, 0.0f, 0.0f}, boil::Quatf::identity(), boil::Vec3f{1.0f, 0.0f, 1.0f}},
		}};
		const std::array<boil::CompoundChildDesc, 1> bad_nan = {{
			boil::CompoundChildDesc{unit_box.value(), boil::Vec3f{0.0f, 0.0f, 0.0f}, boil::Quatf::identity(), boil::Vec3f{1.0f, nan_f, 1.0f}},
		}};
		const std::array<boil::CompoundChildDesc, 1> bad_inf = {{
			boil::CompoundChildDesc{unit_box.value(), boil::Vec3f{0.0f, 0.0f, 0.0f}, boil::Quatf::identity(), boil::Vec3f{inf_f, 1.0f, 1.0f}},
		}};
		CHECK_FALSE(w->create_compound_shape(bad_zero).ok());
		CHECK_FALSE(w->create_compound_shape(bad_nan).ok());
		CHECK_FALSE(w->create_compound_shape(bad_inf).ok());

		boil::World::destroy(w);
	}

	TEST_CASE("ConcaveHeightFieldCraterAndSdfInteriorBumpProofs") {
		// ConvexHull settles in cratered HeightField without ghost horizontal ejection (Auditor 5 Bug #7).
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
			auto cr = w->apply_terrain_crater(th.value(), boil::WorldPos::from_meters(0.0, 0.0, 0.0), 50000.0f, 2.5f);
			REQUIRE(cr.ok());
			REQUIRE(cr.value().deformed);
			const double floor_y = static_cast<double>(w->sample_terrain_height(th.value(), 0.0, 0.0).value());

			const boil::ShapeHandle hull = make_unit_cube_hull(*w, 0.02f);
			boil::BodyDesc bd{};
			bd.shape = hull;
			bd.mass = 5.0f;
			bd.position = boil::WorldPos::from_meters(0.0, 2.0, 0.0);
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());
			for (int i = 0; i < 180; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			const auto pose = w->get_body_pose(bh.value()).value();
			REQUIRE(is_finite_pose(pose));
			CHECK(std::abs(pose.position.local_x) < 1.5);
			CHECK(std::abs(pose.position.local_z) < 1.5);
			CHECK(pose.position.local_y >= floor_y - 0.1);
			CHECK(pose.position.local_y <= floor_y + 1.2);
			boil::World::destroy(w);
		}

		// Plane vs TriangleMesh / HeightField emits 0 spurious contacts (Auditor 5 Bug #10).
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

			const boil::ShapeHandle mesh = make_flat_quad_mesh(*w, 6.0f, 6.0f);
			boil::BodyDesc md{};
			md.shape = mesh;
			md.motion_type = boil::MotionType::Static;
			md.start_active = false;
			REQUIRE(w->create_body(md).ok());

			boil::TerrainDesc td{};
			td.origin = boil::WorldPos::from_meters(-8.0, 0.0, -8.0);
			td.width = 17u;
			td.height = 17u;
			td.cell_scale = boil::Vec3f{1.0f, 1.0f, 1.0f};
			td.deformable = false;
			REQUIRE(w->create_terrain(td).ok());

			for (int i = 0; i < 30; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			CHECK(w->telemetry().contacts == 0u);
			boil::World::destroy(w);
		}

		// BigBox (4 x 0.5 x 4 m) dropped onto small interior SDF rock ridge bump collides cleanly.
		{
			auto wr = boil::World::create(make_world_desc());
			REQUIRE(wr.ok());
			boil::World *w = wr.value();

			boil::TerrainDesc td{};
			td.origin = boil::WorldPos::from_meters(-16.0, 0.0, -16.0);
			td.width = 33u;
			td.height = 33u;
			td.cell_scale = boil::Vec3f{1.0f, 1.0f, 1.0f};
			td.attach_sdf_layer = true;
			td.sdf_voxel_size = 0.5f;
			auto th = w->create_terrain(td);
			REQUIRE(th.ok());

			// Two parallel tunnels leave a narrow solid interior ridge bump down z=0 (top ~ y=2.265).
			auto c1 = w->carve_terrain_tunnel(
				th.value(), boil::WorldPos::from_meters(-5.0, 4.0, -1.8), boil::WorldPos::from_meters(5.0, 4.0, -1.8), 2.5f);
			auto c2 = w->carve_terrain_tunnel(
				th.value(), boil::WorldPos::from_meters(-5.0, 4.0,  1.8), boil::WorldPos::from_meters(5.0, 4.0,  1.8), 2.5f);
			REQUIRE(c1.ok());
			REQUIRE(c2.ok());
			CHECK(c1.value() > 0.0);
			CHECK(c2.value() > 0.0);

			auto big_box = w->create_box_shape(boil::Vec3f{2.0f, 0.25f, 2.0f}, 0.02f);
			REQUIRE(big_box.ok());
			boil::BodyDesc bd{};
			bd.shape = big_box.value();
			bd.mass = 20.0f;
			bd.position = boil::WorldPos::from_meters(0.0, 4.0, 0.0);
			auto bh = w->create_body(bd);
			REQUIRE(bh.ok());

			for (int i = 0; i < 120; ++i) {
				REQUIRE(w->step(kDt).ok());
			}
			const auto pose = w->get_body_pose(bh.value()).value();
			REQUIRE(is_finite_pose(pose));
			CHECK(pose.position.local_y > 1.8);
			CHECK(pose.position.local_y < 3.6);
			boil::World::destroy(w);
		}
	}

} // TEST_SUITE("CollisionMatrixProofs")

// Boil Physics Engine — Layer 5 Soft Body XPBD & Strand Hair Tests (CPU + Metal 4 GPU)
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/metal_runtime.hpp"
#include "L3_matter/body_store.hpp"
#include "L5_domains/soft/hair_sim.hpp"
#include "L5_domains/soft/soft_body.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using boil::gpu::MetalRuntime;
using boil::math::SimdDVec3;
using boil::math::SimdVec3;
using boil::matter::BodyCreateDesc;
using boil::matter::BodyStore;
using boil::matter::MotionType;
using boil::matter::SpacePos;
using boil::soft::ClothGridDesc;
using boil::soft::EdgeConstraint;
using boil::soft::HairConfig;
using boil::soft::HairSim;
using boil::soft::HairStepParams;
using boil::soft::PinConstraint;
using boil::soft::SoftBodyConfig;
using boil::soft::SoftBodySim;
using boil::soft::SoftStepParams;
using boil::substrate::JobScheduler;

std::string resolve_repo_path(const char *rel_path) {
	const std::string rel(rel_path);
	if (std::ifstream(rel).is_open()) return rel;
	if (std::ifstream("../" + rel).is_open()) return "../" + rel;
#ifdef BOIL_SOURCE_DIR
	const std::string d = std::string(BOIL_SOURCE_DIR) + "/" + rel;
	if (std::ifstream(d).is_open()) return d;
#endif
	const std::string tf = __FILE__;
	const std::size_t slash = tf.find_last_of('/');
	return (slash != std::string::npos) ? (tf.substr(0, slash) + "/../" + rel) : rel;
}

struct ScopedMetallib {
	std::string air_path, lib_path;
	bool valid = false;
	ScopedMetallib() {
		const std::string pid = std::to_string(static_cast<long>(::getpid()));
		air_path = "/tmp/boil_xpbd_hair_test_" + pid + ".air";
		lib_path = "/tmp/boil_xpbd_hair_test_" + pid + ".metallib";
		const std::string src = resolve_repo_path("shaders/boil_xpbd_hair.metal");
		const std::size_t slash = src.find_last_of('/');
		const std::string dir = (slash != std::string::npos) ? src.substr(0, slash) : "shaders";
		const std::string c1 = "xcrun -sdk macosx metal -std=metal3.2 -O2 -Wall -Wextra -Werror -I \"" + dir + "\" -c \"" + src + "\" -o \"" + air_path + "\"";
		const std::string c2 = "xcrun -sdk macosx metallib \"" + air_path + "\" -o \"" + lib_path + "\"";
		valid = (std::system(c1.c_str()) == 0) && (std::system(c2.c_str()) == 0);
	}
	~ScopedMetallib() { std::remove(air_path.c_str()); std::remove(lib_path.c_str()); }
};

} // namespace

TEST_SUITE("L5_SoftAndHair") {
	TEST_CASE("FLX01_PointMassImpulseAndBallistics") {
		SoftBodySim sim;
		SoftBodyConfig cfg{}; cfg.substeps = 1u; cfg.iterations = 1u; cfg.linear_damping = 0.0f;
		sim.set_config(cfg);
		CHECK(sim.bytes_per_vertex() <= 64u);
		const auto v = sim.add_vertex(SimdVec3(0.0f, 10.0f, 0.0f), 2.0f);
		REQUIRE(v.ok());
		REQUIRE(sim.apply_impulse(v.value(), SimdVec3(6.0f, -4.0f, 2.0f)));
		CHECK(sim.vertex_vel(v.value()).x() == doctest::Approx(3.0f).epsilon(1e-5f));
		CHECK(sim.vertex_vel(v.value()).y() == doctest::Approx(-2.0f).epsilon(1e-5f));
		CHECK(sim.vertex_vel(v.value()).z() == doctest::Approx(1.0f).epsilon(1e-5f));
		const SoftStepParams sp{1.0f / 60.0f, SimdVec3(0.0f, -9.80665f, 0.0f)};
		for (int i = 0; i < 60; ++i) REQUIRE(sim.step(sp).ok());
		const SimdVec3 p = sim.vertex_pos(v.value()), vel = sim.vertex_vel(v.value());
		CHECK(p.x() == doctest::Approx(3.0f).epsilon(1e-4f));
		CHECK(p.z() == doctest::Approx(1.0f).epsilon(1e-4f));
		CHECK(vel.y() == doctest::Approx(-2.0f - 9.80665f).epsilon(1e-4f));
		CHECK(p.y() < 3.1f); CHECK(p.y() > 2.9f);
	}

	TEST_CASE("FLX02_AxialLinkTension") {
		SoftBodySim sim;
		SoftBodyConfig cfg{}; cfg.substeps = 4u; cfg.iterations = 8u; cfg.linear_damping = 0.0f;
		sim.set_config(cfg);
		const auto v0 = sim.add_vertex(SimdVec3(-0.7f, 0.0f, 0.0f), 1.0f);
		const auto v1 = sim.add_vertex(SimdVec3(0.7f, 0.0f, 0.0f), 3.0f);
		REQUIRE((v0.ok() && v1.ok()));
		REQUIRE(sim.add_edge(EdgeConstraint{v0.value(), v1.value(), 1.0f, 0.0f, false}).ok());
		REQUIRE(sim.step(SoftStepParams{1.0f / 60.0f, SimdVec3::zero()}).ok());
		CHECK((sim.vertex_pos(1u) - sim.vertex_pos(0u)).length() == doctest::Approx(1.0f).epsilon(1e-4f));
		CHECK((sim.vertex_vel(0u) * 1.0f + sim.vertex_vel(1u) * 3.0f).length() <= 1e-4f);
	}

	TEST_CASE("FLX03_SlackCableZeroCompressionAndTensionCatch") {
		SoftBodySim sim;
		SoftBodyConfig cfg{}; cfg.substeps = 4u; cfg.iterations = 8u; cfg.linear_damping = 0.0f;
		sim.set_config(cfg);
		REQUIRE(sim.add_vertex(SimdVec3(-0.5f, 0.0f, 0.0f), 1.0f, SimdVec3(1.0f, 0.0f, 0.0f)).ok());
		REQUIRE(sim.add_vertex(SimdVec3(0.5f, 0.0f, 0.0f), 1.0f, SimdVec3(-1.0f, 0.0f, 0.0f)).ok());
		REQUIRE(sim.add_edge(EdgeConstraint{0u, 1u, 2.0f, 0.0f, true}).ok());

		const float dt = 1.0f / 60.0f;
		REQUIRE(sim.step(SoftStepParams{dt, SimdVec3::zero()}).ok());
		CHECK(sim.vertex_vel(0u).x() == doctest::Approx(1.0f).epsilon(1e-5f));
		CHECK(sim.vertex_vel(1u).x() == doctest::Approx(-1.0f).epsilon(1e-5f));
		CHECK(sim.vertex_pos(0u).x() == doctest::Approx(-0.5f + dt).epsilon(1e-5f));
		CHECK(sim.vertex_pos(1u).x() == doctest::Approx(0.5f - dt).epsilon(1e-5f));

		sim.set_vertex_position(0u, SimdVec3(-1.0f, 0.0f, 0.0f)); sim.set_vertex_position(1u, SimdVec3(1.0f, 0.0f, 0.0f));
		sim.set_vertex_velocity(0u, SimdVec3(-2.0f, 0.0f, 0.0f)); sim.set_vertex_velocity(1u, SimdVec3(2.0f, 0.0f, 0.0f));
		for (int i = 0; i < 10; ++i) REQUIRE(sim.step(SoftStepParams{dt, SimdVec3::zero()}).ok());
		CHECK((sim.vertex_pos(1u) - sim.vertex_pos(0u)).length() <= 2.001f);
	}

	TEST_CASE("FLX05_DynamicPinReciprocalImpulseAndTorque") {
		BodyStore bodies;
		BodyCreateDesc desc{};
		desc.motion_type = MotionType::Dynamic; desc.position = SpacePos::origin();
		desc.mass = 4.0f; desc.inertia_diag = SimdVec3(2.0f, 2.0f, 2.0f);
		const auto bh = bodies.create(desc);
		REQUIRE(bh.ok());
		const uint32_t slot = bodies.slot_of(bh.value());

		SoftBodySim sim;
		SoftBodyConfig cfg{}; cfg.substeps = 8u; cfg.iterations = 8u; cfg.linear_damping = 0.0f;
		sim.set_config(cfg);
		const float dt = 1.0f / 60.0f;
		const SimdVec3 r(0.0f, 1.0f, 0.0f);
		REQUIRE(sim.add_vertex(r, 1.0f, SimdVec3(10.0f, 0.0f, 0.0f)).ok());
		REQUIRE(sim.add_pin(PinConstraint{0u, slot, r, 0.0f}).ok());
		REQUIRE(sim.step(SoftStepParams{dt, SimdVec3::zero()}, nullptr, nullptr, &bodies).ok());

		const SimdDVec3 pv = SimdDVec3::from_vec3f(sim.vertex_pos(0u));
		const SimdDVec3 vv = SimdDVec3::from_vec3f(sim.vertex_vel(0u));
		const SimdDVec3 vb = bodies.linear_velocities()[slot], wb = bodies.angular_velocities()[slot];
		CHECK(vv.x() == doctest::Approx(30.0 / 7.0).epsilon(1e-3));
		CHECK(vb.x() == doctest::Approx(10.0 / 7.0).epsilon(1e-3));
		CHECK(wb.z() == doctest::Approx(-20.0 / 7.0).epsilon(1e-3));
		// Measure kinematic match and total angular momentum using the rotated end-of-step lever arm.
		const boil::math::DQuat q_end = boil::math::DQuat::from_rotation_vector(wb * static_cast<double>(dt));
		const SimdDVec3 r_end = q_end.rotate(SimdDVec3::from_vec3f(r));
		const SimdDVec3 pb = pv - r_end;
		const SimdDVec3 va = vb + SimdDVec3::cross(wb, r_end);
		CHECK(va.x() == doctest::Approx(vv.x()).epsilon(1e-3));
		CHECK((vv.x() + 4.0 * vb.x()) == doctest::Approx(10.0).epsilon(1e-4));
		CHECK((vv.y() + 4.0 * vb.y()) == doctest::Approx(0.0).epsilon(1e-4));
		const double lz = SimdDVec3::cross(pv, vv).z() + 4.0 * SimdDVec3::cross(pb, vb).z() + 2.0 * wb.z();
		CHECK(lz == doctest::Approx(-10.0).epsilon(1e-4));
	}

	TEST_CASE("FLX11_DihedralBendingRestoration") {
		SoftBodySim sim;
		SoftBodyConfig cfg{}; cfg.substeps = 4u; cfg.iterations = 4u; cfg.linear_damping = 0.2f; cfg.has_floor = false;
		sim.set_config(cfg);
		REQUIRE(sim.add_vertex(SimdVec3(0.0f, 0.0f, 0.0f), 1.0f).ok());
		REQUIRE(sim.add_vertex(SimdVec3(0.0f, 0.0f, 1.0f), 1.0f).ok());
		REQUIRE(sim.add_vertex(SimdVec3(1.0f, 1.0f, 0.5f), 1.0f).ok());
		REQUIRE(sim.add_vertex(SimdVec3(-1.0f, 1.0f, 0.5f), 1.0f).ok());
		for (auto [a, b] : {std::pair{0u,1u},{0u,2u},{1u,2u},{0u,3u},{1u,3u}}) REQUIRE(sim.add_edge_auto_len(a, b, 0.0f).ok());
		REQUIRE(sim.add_bend(boil::soft::BendConstraint{0u, 1u, 2u, 3u, 0.0f, 1e-3f}).ok());
		CHECK(std::fabs(sim.compute_dihedral_angle(0u, 1u, 2u, 3u)) > 1.0f);
		for (int i = 0; i < 60; ++i) REQUIRE(sim.step(SoftStepParams{1.0f / 60.0f, SimdVec3::zero()}).ok());
		CHECK(sim.all_finite());
		CHECK(std::fabs(sim.compute_dihedral_angle(0u, 1u, 2u, 3u)) < 0.15f);
		CHECK((sim.vertex_vel(0u) + sim.vertex_vel(1u) + sim.vertex_vel(2u) + sim.vertex_vel(3u)).length() <= 5e-3f);
	}

	TEST_CASE("FLX12_TetrahedronVolumePreservation") {
		SoftBodySim sim;
		SoftBodyConfig cfg{}; cfg.substeps = 4u; cfg.iterations = 6u; cfg.linear_damping = 0.0f;
		sim.set_config(cfg);
		for (SimdVec3 p : {SimdVec3(0,0,0), SimdVec3(1,0,0), SimdVec3(0,1,0), SimdVec3(0,0,1)}) REQUIRE(sim.add_vertex(p, 1.0f).ok());
		const float rv = sim.compute_tet_signed_volume(0u, 1u, 2u, 3u);
		CHECK(rv == doctest::Approx(1.0f / 6.0f).epsilon(1e-5f));
		REQUIRE(sim.add_volume(boil::soft::VolumeConstraint{0u, 1u, 2u, 3u, rv, 0.0f}).ok());
		sim.set_vertex_position(3u, SimdVec3(0.0f, 0.0f, 0.5f));
		REQUIRE(sim.step(SoftStepParams{1.0f / 60.0f, SimdVec3::zero()}).ok());
		CHECK(sim.all_finite());
		CHECK(sim.compute_tet_signed_volume(0u, 1u, 2u, 3u) == doctest::Approx(rv).epsilon(1e-4f));
		CHECK((sim.vertex_vel(0u) + sim.vertex_vel(1u) + sim.vertex_vel(2u) + sim.vertex_vel(3u)).length() <= 1e-4f);
	}

	TEST_CASE("FLX14_MembranePressureAndWindLoad") {
		const float dt = 1.0f / 60.0f;
		auto make_quad = [](const SoftBodyConfig &c) {
			SoftBodySim s; s.set_config(c);
			for (SimdVec3 p : {SimdVec3(0,0,0), SimdVec3(0,0,1), SimdVec3(1,0,1), SimdVec3(1,0,0)}) REQUIRE(s.add_vertex(p, 1.0f).ok());
			REQUIRE(s.add_triangle(0u, 1u, 2u).ok()); REQUIRE(s.add_triangle(0u, 2u, 3u).ok());
			return s;
		};
		SoftBodyConfig pc{}; pc.substeps = 1u; pc.iterations = 1u; pc.linear_damping = 0.0f; pc.pressure_pa = 100.0f;
		SoftBodySim ps = make_quad(pc);
		REQUIRE(ps.step(SoftStepParams{dt, SimdVec3::zero()}).ok());
		float sum_py = 0.0f; for (uint32_t i = 0u; i < 4u; ++i) sum_py += ps.vertex_vel(i).y();
		CHECK(sum_py == doctest::Approx(100.0f * dt).epsilon(1e-4f));

		SoftBodyConfig wc{}; wc.substeps = 1u; wc.iterations = 1u; wc.linear_damping = 0.0f;
		wc.air_density = 1.225f; wc.drag_coeff = 1.0f; wc.wind_vel = SimdVec3(0.0f, 10.0f, 0.0f);
		SoftBodySim ws = make_quad(wc);
		REQUIRE(ws.step(SoftStepParams{dt, SimdVec3::zero()}).ok());
		float wind_py = 0.0f; for (uint32_t i = 0u; i < 4u; ++i) wind_py += ws.vertex_vel(i).y();
		// Matches semi-implicit wind drag scaling 1 / (1 + dk[v] * inv_mass[v] * dt) in accumulate_face_forces_cpu.
		// Shared diagonal vertices (0, 2) accumulate 2 triangles; corner vertices (1, 3) accumulate 1 triangle.
		const float c3 = (0.25f * wc.air_density * wc.drag_coeff * 10.0f) * (1.0f / 3.0f);
		const float expected_wind_py =
			2.0f * ((2.0f * c3 * 10.0f) / (1.0f + 2.0f * c3 * dt)) * dt +
			2.0f * ((c3 * 10.0f) / (1.0f + c3 * dt)) * dt;
		CHECK(wind_py == doctest::Approx(expected_wind_py).epsilon(1e-4f));
	}

	TEST_CASE("Cloth20x20CpuSettlingAndBigWorldInvariance") {
		JobScheduler scheduler;
		ClothGridDesc desc{};
		desc.width = 20u; desc.height = 20u; desc.spacing = 0.1f;
		desc.top_left = SimdVec3(-1.0f, 2.0f, 0.0f); desc.vertex_mass = 0.05f;
		desc.stretch_compliance = 1e-5f; desc.bend_compliance = 5e-4f;
		SoftBodyConfig cfg{}; cfg.substeps = 4u; cfg.iterations = 4u; cfg.linear_damping = 0.25f;

		SoftBodySim near_sim, far_sim;
		near_sim.set_config(cfg); far_sim.set_config(cfg);
		far_sim.set_origin(SpacePos::from_dvec3(SimdDVec3(1.0e15, -2.0e14, 5.0e14)));
		REQUIRE(near_sim.build_cloth_grid(desc).ok());
		REQUIRE(far_sim.build_cloth_grid(desc).ok());
		CHECK(near_sim.vertex_count() == 400u);
		CHECK(near_sim.color_count() > 0u); CHECK(near_sim.color_count() <= 16u);

		const SoftStepParams sp{1.0f / 60.0f, SimdVec3(0.0f, -9.80665f, 0.0f)};
		const auto t0 = std::chrono::steady_clock::now();
		for (int i = 0; i < 60; ++i) REQUIRE(near_sim.step(sp, &scheduler).ok());
		const double avg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 60.0;
		std::printf("[Boil L5_Soft] 20x20 cloth CPU NEON | colors=%u | avg=%.4f ms/step\n", near_sim.color_count(), avg_ms);
		CHECK(avg_ms < 1.0); CHECK(!near_sim.last_used_gpu()); CHECK(near_sim.all_finite());

		for (int i = 0; i < 60; ++i) REQUIRE(far_sim.step(sp, &scheduler).ok());
		for (uint32_t v = 0u; v < near_sim.vertex_count(); ++v) CHECK((near_sim.vertex_pos(v) - far_sim.vertex_pos(v)).length() <= 1e-6f);
		CHECK(near_sim.aggregate_bounds().is_valid());
	}

	TEST_CASE("LiveMetal4GpuCloth16kAndHair65k") {
		ScopedMetallib lib;
		REQUIRE_MESSAGE(lib.valid, "Failed to compile shaders/boil_xpbd_hair.metal");
		auto created = MetalRuntime::create();
		REQUIRE(created.ok());
		MetalRuntime *metal = created.value();
		REQUIRE_MESSAGE(metal->load_library_from_file(lib.lib_path.c_str()).ok(), metal->last_error());

		// 1) 128x128 = 16,384 vertex cloth grid on live M5 Max Metal 4 GPU
		{
			SoftBodySim cloth;
			SoftBodyConfig cfg{};
			cfg.gpu_vertex_threshold = 5000u; cfg.substeps = 2u; cfg.iterations = 4u; cfg.linear_damping = 0.15f;
			cfg.has_floor = true; cfg.floor_y = -20.0f; cfg.wind_vel = SimdVec3(0.5f, 0.0f, 1.5f); cfg.air_density = 1.225f;
			cloth.set_config(cfg);
			ClothGridDesc desc{};
			desc.width = 128u; desc.height = 128u; desc.spacing = 0.05f;
			desc.top_left = SimdVec3(-3.2f, 4.0f, 0.0f); desc.vertex_mass = 0.01f;
			desc.stretch_compliance = 1e-4f; desc.add_shear_edges = true; desc.add_dihedral_bends = false;
			REQUIRE(cloth.build_cloth_grid(desc).ok());
			CHECK(cloth.vertex_count() == 16384u);

			const SoftStepParams sp{1.0f / 60.0f, SimdVec3(0.0f, -9.80665f, 0.0f)};
			REQUIRE(cloth.step(sp, nullptr, metal).ok());
			CHECK(cloth.last_used_gpu());
			double sum_ms = 0.0;
			for (int i = 0; i < 20; ++i) { REQUIRE(cloth.step(sp, nullptr, metal).ok()); sum_ms += cloth.last_gpu_ms(); }
			std::printf("[Boil L5_Soft] 128x128 cloth (%u verts, %u edges, %u colors) | backend=%s | GPU=%.4f ms/step\n",
			            cloth.vertex_count(), cloth.edge_count(), cloth.color_count(),
			            metal->using_metal4_path() ? "Metal4" : "Metal3.2", sum_ms / 20.0);
			CHECK(cloth.all_finite());
			const auto b = cloth.aggregate_bounds();
			CHECK(b.is_valid()); CHECK(b.half_extents.x() < 20.0); CHECK(b.half_extents.y() < 20.0); CHECK(b.half_extents.z() < 20.0);
			CHECK((cloth.vertex_pos(0u) - desc.top_left).length() <= 1e-5f);
			CHECK(cloth.vertex_pos(64u + 64u * 128u).y() < (desc.top_left.y() - 3.2f));
			cloth.detach_metal();
		}

		// 2) 4,096 strands x 16 vertices = 65,536 vertex Hair simulation on live M5 Max Metal 4 GPU
		{
			HairSim hair;
			HairConfig hc{};
			hc.gpu_vertex_threshold = 4096u; hc.substeps = 2u; hc.iterations = 4u; hc.linear_damping = 0.1f;
			hc.stretch_compliance = 0.0f; hc.bend_compliance = 1e-3f; hc.lra_slack = 0.02f; hc.hair_radius = 0.002f;
			hair.set_config(hc);
			const SimdVec3 head_c(0.0f, 0.0f, 0.0f);
			const float head_r = 0.10f;
			REQUIRE(hair.add_sphere_collider(head_c, head_r).ok());

			constexpr uint32_t kStrands = 4096u, kVerts = 16u;
			REQUIRE(hair.reserve(kStrands, static_cast<std::size_t>(kStrands) * kVerts).ok());
			std::vector<SimdVec3> pts(kVerts);
			for (uint32_t s = 0u; s < kStrands; ++s) {
				const float t = (static_cast<float>(s) + 0.5f) / static_cast<float>(kStrands);
				const float y = 0.15f + 0.85f * t, rr = std::sqrt(std::max(0.0f, 1.0f - y * y)), phi = static_cast<float>(s) * 2.39996323f;
				const SimdVec3 dir(rr * std::cos(phi), y, rr * std::sin(phi));
				const SimdVec3 root = head_c + dir * (head_r + hc.hair_radius + 0.001f);
				for (uint32_t v = 0u; v < kVerts; ++v) pts[v] = root + dir * (static_cast<float>(v) * 0.02f);
				REQUIRE(hair.add_strand(pts, 0.0005f, true).ok());
			}
			CHECK(hair.vertex_count() == kStrands * kVerts);
			const HairStepParams hp{1.0f / 60.0f, SimdVec3(0.0f, -9.80665f, 0.0f)};
			REQUIRE(hair.step(hp, nullptr, metal).ok());
			CHECK(hair.last_used_gpu());
			double sum_ms = 0.0;
			for (int i = 0; i < 20; ++i) { REQUIRE(hair.step(hp, nullptr, metal).ok()); sum_ms += hair.last_gpu_ms(); }
			std::printf("[Boil L5_Hair] %u strands x %u (%u verts) | backend=%s | GPU=%.4f ms/step\n",
			            kStrands, kVerts, hair.vertex_count(), metal->using_metal4_path() ? "Metal4" : "Metal3.2", sum_ms / 20.0);
			CHECK(hair.all_finite());
			const auto b = hair.aggregate_bounds();
			CHECK(b.is_valid()); CHECK(b.half_extents.x() < 2.0); CHECK(b.half_extents.y() < 2.0); CHECK(b.half_extents.z() < 2.0);

			float min_dist = 1e9f, max_lra = 0.0f;
			for (uint32_t s = 0u; s < kStrands; ++s) {
				const uint32_t base = hair.strand_offset(s);
				const SimdVec3 root = hair.vertex_pos(base);
				for (uint32_t v = 1u; v < kVerts; ++v) {
					const SimdVec3 p = hair.vertex_pos(base + v);
					min_dist = std::min(min_dist, (p - head_c).length());
					max_lra = std::max(max_lra, (p - root).length() / hair.lra_rest_length(base + v));
				}
			}
			// Head-sphere non-penetration has higher priority than straight-line chord LRA on curved wrap.
			CHECK(min_dist >= (head_r + hc.hair_radius - 1e-4f));
			CHECK(max_lra <= (1.0f + hc.lra_slack + 0.01f));
			hair.detach_metal();
		}
		MetalRuntime::destroy(metal);
	}
}

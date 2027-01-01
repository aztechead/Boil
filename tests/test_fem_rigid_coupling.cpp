// Boil Physics Engine — Track 4 Exact Two-Way Convex-vs-FEM Coupling, Uniform CFL & Bonus Bug Proofs
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include <boil/boil.hpp>

#include "L2_geometry/convex_hull.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L3_matter/orbital_rails.hpp"
#include "L3_matter/space_coord.hpp"
#include "L5_actors/vehicle/vehicle_controller.hpp"
#include "L5_domains/soft/fem_solid.hpp"
#include "L6_world/fem_rigid_coupling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using boil::BodyDesc;
using boil::FemSolidDesc;
using boil::MotionType;
using boil::WorldPos;
using boil::geom::ConvexHull;
using boil::geom::ConvexPrimitive;
using boil::geom::ShapeStore;
using boil::math::DQuat;
using boil::math::SimdDVec3;
using boil::math::SimdVec3;
using boil::matter::SpacePos;
using boil::soft::FemMaterialDesc;
using boil::soft::FemSolidConfig;
using boil::soft::FemSolidSim;
using boil::soft::FemTet;
using boil::world::FemRigidBodyState;
using boil::world::FemRigidContact;
using boil::world::FemRigidCouplingConfig;
using boil::world::FemSolveDiagnostics;
using boil::world::FemSurfaceCache;

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr double kG = 9.80665;
constexpr double kDt60 = 1.0 / 60.0;

struct ScopedWorld {
	boil::World *w = nullptr;
	explicit ScopedWorld(boil::Vec3d g = {0.0, -kG, 0.0}, uint32_t max_b = 128u) {
		boil::WorldDesc d{};
		d.max_bodies = max_b;
		d.enable_metal_gpu = false;
		d.power_profile = boil::PowerProfile::CpuOnly;
		d.uniform_gravity = g;
		auto r = boil::World::create(d);
		REQUIRE(r.ok());
		w = r.value();
	}
	~ScopedWorld() { if (w) boil::World::destroy(w); }
	boil::World *operator->() noexcept { return w; }
};

[[nodiscard]] DQuat euler_xyz_deg(double rx, double ry, double rz) noexcept {
	const DQuat qx = DQuat::from_axis_angle(SimdDVec3::unit_x(), rx * kDeg);
	const DQuat qy = DQuat::from_axis_angle(SimdDVec3::unit_y(), ry * kDeg);
	const DQuat qz = DQuat::from_axis_angle(SimdDVec3::unit_z(), rz * kDeg);
	return (qz * qy * qx).normalized();
}

[[nodiscard]] double abs_coord(int64_t cell, float local) noexcept {
	return static_cast<double>(cell) * boil::matter::kSpaceCellSize + static_cast<double>(local);
}

[[nodiscard]] SimdDVec3 world_pos_d(const WorldPos &p) noexcept {
	return SimdDVec3(abs_coord(p.cell_x, p.local_x), abs_coord(p.cell_y, p.local_y), abs_coord(p.cell_z, p.local_z));
}

[[nodiscard]] uint32_t count_inverted_tets(const FemSolidSim &fem) noexcept {
	const auto px = fem.pos_x(), py = fem.pos_y(), pz = fem.pos_z();
	uint32_t inv = 0u;
	for (const FemTet &t : fem.tets()) {
		const SimdDVec3 x0(px[t.v0], py[t.v0], pz[t.v0]);
		const SimdDVec3 c0(px[t.v1] - x0.x(), py[t.v1] - x0.y(), pz[t.v1] - x0.z());
		const SimdDVec3 c1(px[t.v2] - x0.x(), py[t.v2] - x0.y(), pz[t.v2] - x0.z());
		const SimdDVec3 c2(px[t.v3] - x0.x(), py[t.v3] - x0.y(), pz[t.v3] - x0.z());
		if (SimdDVec3::dot(c0, SimdDVec3::cross(c1, c2)) <= 0.0) ++inv;
	}
	return inv;
}

void hash_f64(uint64_t &h, double v) noexcept {
	const double n = (v == 0.0) ? 0.0 : v;
	uint64_t b = 0u;
	std::memcpy(&b, &n, sizeof(b));
	h ^= (std::isnan(n) ? 0x7FF8'0000'0000'0000ull : b) + 0x9E37'79B9'7F4A'7C15ull + (h << 6u) + (h >> 2u);
}

[[nodiscard]] uint64_t hash_sim(const FemSolidSim &fem, const FemRigidBodyState &rb) noexcept {
	uint64_t h = 0xCBF2'9CE4'8422'2325ull;
	hash_f64(h, rb.pos.x()); hash_f64(h, rb.pos.y()); hash_f64(h, rb.pos.z());
	hash_f64(h, rb.rot.x()); hash_f64(h, rb.rot.y()); hash_f64(h, rb.rot.z()); hash_f64(h, rb.rot.w());
	hash_f64(h, rb.lin_vel.x()); hash_f64(h, rb.lin_vel.y()); hash_f64(h, rb.lin_vel.z());
	hash_f64(h, rb.ang_vel.x()); hash_f64(h, rb.ang_vel.y()); hash_f64(h, rb.ang_vel.z());
	const auto px = fem.pos_x(), py = fem.pos_y(), pz = fem.pos_z();
	for (uint32_t v = 0u; v < fem.vertex_count(); ++v) { hash_f64(h, px[v]); hash_f64(h, py[v]); hash_f64(h, pz[v]); }
	return h;
}

void pin_bottom_layer(FemSolidSim &fem, float y_bot) noexcept {
	const auto py = fem.pos_y();
	for (uint32_t v = 0u; v < fem.vertex_count(); ++v) {
		if (py[v] <= y_bot + 1.0e-4f) CHECK(fem.pin_vertex(v));
	}
}

[[nodiscard]] std::vector<SimdVec3> make_asymmetric_hex_prism_verts() noexcept {
	std::vector<SimdVec3> raw;
	raw.reserve(12u);
	for (int i = 0; i < 6; ++i) {
		const double th = (2.0 * kPi * static_cast<double>(i)) / 6.0 + 0.05 * std::sin(2.0 * static_cast<double>(i));
		const double r = 0.25 * (1.0 + 0.09 * std::cos(th) - 0.06 * std::sin(2.0 * th));
		raw.emplace_back(static_cast<float>(r * std::cos(th)), -0.10f, static_cast<float>(r * std::sin(th)));
	}
	for (int i = 0; i < 6; ++i) {
		const double th = (2.0 * kPi * static_cast<double>(i)) / 6.0 + 0.12;
		const double r = 0.19 * (1.0 - 0.08 * std::cos(th) + 0.07 * std::sin(th));
		raw.emplace_back(static_cast<float>(r * std::cos(th) + 0.012), +0.10f, static_cast<float>(r * std::sin(th) - 0.008));
	}
	auto h0 = ConvexHull::build(raw, 0.0f);
	if (!h0.ok()) return {};
	const SimdVec3 com = h0.value().centroid();
	for (SimdVec3 &v : raw) v = v - com;
	return raw;
}

[[nodiscard]] FemRigidBodyState make_box_proxy(
	ShapeStore &shapes, SimdVec3 he, double mass_kg, SimdDVec3 pos, DQuat rot, SimdDVec3 lv, double mu = 0.5) {
	const auto sh = shapes.add_primitive(ConvexPrimitive::make_box(he, 0.0f));
	REQUIRE(sh.ok());
	FemRigidBodyState rb{};
	rb.slot = 0u; rb.shape = sh.value(); rb.pos = pos; rb.rot = rot; rb.lin_vel = lv;
	rb.inv_mass = 1.0 / mass_kg; rb.friction = mu; rb.restitution = 0.0;
	rb.is_dynamic = rb.has_dyn_lin = rb.has_dyn_ang = true;
	const double sx = 2.0 * he.x(), sy = 2.0 * he.y(), sz = 2.0 * he.z();
	rb.inv_inertia_diag = SimdDVec3(
		12.0 / (mass_kg * (sy * sy + sz * sz)),
		12.0 / (mass_kg * (sx * sx + sz * sz)),
		12.0 / (mass_kg * (sx * sx + sy * sy)));
	rb.local_bounds = shapes.find(sh.value())->local_bounds;
	return rb;
}

[[nodiscard]] double total_fem_mass(const FemSolidSim &fem) noexcept {
	double m = 0.0;
	for (float im : fem.inv_masses()) if (im > 0.0f) m += 1.0 / static_cast<double>(im);
	return m;
}

[[nodiscard]] std::pair<SimdDVec3, SimdDVec3> measure_total_pl(const FemSolidSim &fem, const FemRigidBodyState &rb) noexcept {
	const SimdDVec3 pr = rb.lin_vel * (1.0 / rb.inv_mass);
	SimdDVec3 P = pr, L = SimdDVec3::cross(rb.pos, pr) + rb.world_angular_momentum_spin();
	const auto px = fem.pos_x(), py = fem.pos_y(), pz = fem.pos_z();
	const auto vx = fem.vel_x(), vy = fem.vel_y(), vz = fem.vel_z();
	const auto im = fem.inv_masses();
	for (uint32_t v = 0u; v < fem.vertex_count(); ++v) {
		if (im[v] <= 0.0f) continue;
		const SimdDVec3 pv = SimdDVec3(vx[v], vy[v], vz[v]) * (1.0 / static_cast<double>(im[v]));
		P += pv;
		L += SimdDVec3::cross(SimdDVec3(px[v], py[v], pz[v]), pv);
	}
	return {P, L};
}

} // namespace

TEST_SUITE("FemRigidCoupling") {

TEST_CASE("ZeroGSharpBoxCornerConservationPlasticityAndDeterminism") {
	auto run_scene = [](bool with_ngs, SimdDVec3 euler_deg, double &out_iso_dp, double &out_iso_dl,
	                    double &out_60_dp, double &out_60_dl, float &out_max_ps, uint32_t &out_inv,
	                    SimdDVec3 &out_init_omega, SimdDVec3 &out_final_omega, bool &out_finite) -> uint64_t {
		ShapeStore shapes;
		FemMaterialDesc mat{};
		mat.youngs_modulus_pa = 2.0e6f; mat.poissons_ratio = 0.30f; mat.density_kg_m3 = 2700.0f;
		mat.yield_stress_pa = 8.0e4f; mat.hardening_modulus = 0.1f; mat.damping = 0.04f; mat.max_plastic_strain = 0.45f;
		FemSolidSim fem;
		REQUIRE(fem.build_box_grid(SpacePos::origin(), 8u, 2u, 8u, {0.4f, 0.04f, 0.4f}, mat, false).ok());
		fem.ensure_surface_tris();
		CHECK(fem.surface_tris().size() == 384u);
		FemSolidConfig fcfg{}; fcfg.substeps = 1u; fcfg.has_floor = false; fcfg.gravity = SimdVec3::zero();
		fem.set_config(fcfg);
		FemSurfaceCache cache;
		cache.build_topology(fem);

		const SimdVec3 he(0.15f, 0.15f, 0.15f);
		const DQuat rot = euler_xyz_deg(euler_deg.x(), euler_deg.y(), euler_deg.z());
		double min_y = 1.0e9;
		for (int i = 0; i < 8; ++i) {
			const SimdDVec3 c((i & 1) ? he.x() : -he.x(), (i & 2) ? he.y() : -he.y(), (i & 4) ? he.z() : -he.z());
			min_y = std::min(min_y, rot.rotate(c).y());
		}
		FemRigidBodyState rb = make_box_proxy(shapes, he, 10.0 * total_fem_mass(fem),
			{0.0, 0.04 + 0.005 - min_y, 0.0}, rot, {0.3, -4.0, 0.0}, 0.5);
		const auto pl0 = measure_total_pl(fem, rb);
		const double p0 = pl0.first.length();
		const double l0 = std::max(1.0e-12, pl0.second.length());

		FemRigidCouplingConfig cfg{};
		if (!with_ngs) { cfg.ngs_iters = 0u; cfg.ngs_beta = 0.0; }
		constexpr uint32_t kK = 24u;
		const double dt_m = kDt60 / static_cast<double>(kK);
		const float dt_mf = static_cast<float>(dt_m);
		std::vector<FemRigidContact> contacts;
		bool got_iso = false;
		out_iso_dp = out_iso_dl = 0.0;
		out_init_omega = SimdDVec3::zero();

		for (int frame = 0; frame < 60; ++frame) {
			for (uint32_t k = 0u; k < kK; ++k) {
				rb.pos += rb.lin_vel * dt_m;
				if (rb.ang_vel.length_sq() > 0.0) {
					const SimdDVec3 Ls = rb.world_angular_momentum_spin();
					rb.rot = rb.rot.integrate_angular_velocity(rb.ang_vel, dt_m);
					rb.ang_vel = rb.apply_world_inv_inertia(Ls);
				}
				REQUIRE(fem.step(dt_mf).ok());
				cache.update_geometry(fem, cfg.ee_min_sin_dihedral, false);
				FemRigidBodyState arr[1] = {rb};
				FemSolveDiagnostics np_d{};
				boil::world::generate_fem_rigid_contacts(fem, cache, shapes, arr, cfg, contacts, &np_d);
				if (!contacts.empty()) {
					FemSolveDiagnostics sd{};
					boil::world::resolve_fem_rigid_contacts(fem, cache, arr, contacts, cfg, &sd);
					rb = arr[0];
					if (!got_iso) {
						got_iso = true;
						out_iso_dp = sd.isolated_dp_rel_f64;
						out_iso_dl = sd.isolated_dl_rel_f64;
						out_init_omega = rb.ang_vel;
					}
				}
			}
		}
		REQUIRE(got_iso);
		const auto pl1 = measure_total_pl(fem, rb);
		out_60_dp = (pl1.first - pl0.first).length() / p0;
		out_60_dl = (pl1.second - pl0.second).length() / l0;
		out_max_ps = fem.max_plastic_strain();
		out_inv = count_inverted_tets(fem);
		out_final_omega = rb.ang_vel;
		out_finite = fem.all_finite() && rb.pos.is_finite() && rb.lin_vel.is_finite() && rb.ang_vel.is_finite();
		return hash_sim(fem, rb);
	};

	double iso_dp = 0.0, iso_dl = 0.0, dp60 = 0.0, dl60 = 0.0;
	float max_ps = 0.0f; uint32_t inv = 99u; bool finite = false;
	SimdDVec3 w_init{}, w_final{};
	const uint64_t h1 = run_scene(true, {35.0, 45.0, 35.0}, iso_dp, iso_dl, dp60, dl60, max_ps, inv, w_init, w_final, finite);
	CHECK(finite);
	CHECK(iso_dp < 1.0e-11);
	CHECK(iso_dl < 1.0e-11);
	CHECK(dp60 < 1.0e-6);
	CHECK(dl60 < 1.0e-3);
	CHECK(w_init.x() < 0.0); // Matches r x +Y torque sign on leading corner!
	CHECK(w_final.length() > 0.05);
	CHECK(max_ps > 0.05f);
	CHECK(inv == 0u);

	// Bit-exact determinism check.
	double iso_dp2 = 0.0, iso_dl2 = 0.0, dp60_2 = 0.0, dl60_2 = 0.0;
	float max_ps2 = 0.0f; uint32_t inv2 = 99u; bool finite2 = false;
	SimdDVec3 w_init2{}, w_final2{};
	const uint64_t h2 = run_scene(true, {35.0, 45.0, 35.0}, iso_dp2, iso_dl2, dp60_2, dl60_2, max_ps2, inv2, w_init2, w_final2, finite2);
	CHECK(h1 == h2);

	// Diagonal edge-first drop (45, 0, 0) verifying Pass-3 EE stability & zero tet inversions.
	double edp_iso = 0.0, edl_iso = 0.0, edp60 = 0.0, edl60 = 0.0;
	float eps_max = 0.0f; uint32_t einv = 99u; bool efin = false;
	SimdDVec3 ewi{}, ewf{};
	(void)run_scene(true, {45.0, 0.0, 0.0}, edp_iso, edl_iso, edp60, edl60, eps_max, einv, ewi, ewf, efin);
	CHECK(efin);
	CHECK(edp_iso < 1.0e-11);
	CHECK(edl_iso < 1.0e-11);
	CHECK(edp60 < 1.0e-6);
	CHECK(edl60 < 1.0e-3);
	CHECK(eps_max > 0.05f);
	CHECK(einv == 0u);

	// World-level 0g sharp Box corner end-to-end proof (exercises step_and_couple_fem_solids rewind + K micro-steps).
	auto run_world_d1 = []() {
		ScopedWorld w({0.0, 0.0, 0.0});
		FemSolidDesc fd{};
		fd.youngs_modulus_pa = 2.0e6f; fd.poissons_ratio = 0.30f; fd.density_kg_m3 = 2700.0f;
		fd.yield_stress_pa = 8.0e4f; fd.hardening_modulus = 0.1f; fd.damping = 0.04f;
		fd.max_plastic_strain = 0.45f; fd.substeps = 8u; fd.has_floor = false;
		const auto fem = w->create_fem_box(WorldPos::from_meters(0.0, 0.0, 0.0), 8u, 2u, 8u, {0.4f, 0.04f, 0.4f}, fd).value();
		const auto bsh = w->create_box_shape({0.15f, 0.15f, 0.15f}, 0.0f).value();
		const DQuat rot = euler_xyz_deg(35.0, 45.0, 35.0);
		double min_y = 1.0e9;
		for (int i = 0; i < 8; ++i)
			min_y = std::min(min_y, rot.rotate({(i & 1) ? 0.15 : -0.15, (i & 2) ? 0.15 : -0.15, (i & 4) ? 0.15 : -0.15}).y());
		BodyDesc bd{};
		bd.position = WorldPos::from_meters(0.0, 0.04 + 0.005 - min_y, 0.0);
		bd.rotation = {rot.x(), rot.y(), rot.z(), rot.w()};
		bd.linear_velocity = {0.3, -4.0, 0.0};
		bd.shape = bsh; bd.mass = 1382.4f; bd.linear_damping = 0.0f; bd.angular_damping = 0.0f; bd.can_sleep = false;
		const auto box = w->create_body(bd).value();
		for (int i = 0; i < 60; ++i) REQUIRE(w->step(kDt60, 1u).ok());
		const auto st = w->fem_get_stats(fem).value();
		const auto omg = w->get_body_angular_velocity(box).value();
		CHECK(st.max_plastic_strain > 0.05f);
		CHECK(std::hypot(omg.x, std::hypot(omg.y, omg.z)) > 0.05);
		return w->state_hash();
	};
	CHECK(run_world_d1() == run_world_d1());
}

TEST_CASE("FlatBoxAndAsymmetricConvexHullRestOnHyperelasticPad") {
	const auto hull_verts = make_asymmetric_hex_prism_verts();
	REQUIRE(hull_verts.size() == 12u);

	for (uint32_t nx : {4u, 8u, 12u}) {
		for (bool use_hull : {false, true}) {
			ShapeStore shapes;
			FemMaterialDesc mat{};
			mat.youngs_modulus_pa = 5.0e5f; mat.poissons_ratio = 0.35f; mat.density_kg_m3 = 900.0f;
			mat.yield_stress_pa = 0.0f; mat.damping = 0.30f;
			FemSolidSim fem;
			REQUIRE(fem.build_box_grid(SpacePos::origin(), nx, 3u, nx, {0.6f, 0.15f, 0.6f}, mat, false).ok());
			pin_bottom_layer(fem, -0.15f);
			FemSolidConfig fcfg{}; fcfg.substeps = 1u; fcfg.has_floor = false; fcfg.gravity = {0.0f, -static_cast<float>(kG), 0.0f};
			fem.set_config(fcfg);
			FemSurfaceCache cache; cache.build_topology(fem);
			// Flat pad interior triangulation diagonals (dihedral 0 deg < 25 deg) must NEVER be flagged sharp!
			for (uint32_t ei : cache.sharp_edges) {
				const auto &e = cache.edges[ei];
				const auto px = fem.pos_x(), py = fem.pos_y(), pz = fem.pos_z();
				const bool on_edge_u = ((std::abs(px[e.u]) > 0.59f) + (std::abs(py[e.u]) > 0.14f) + (std::abs(pz[e.u]) > 0.59f)) >= 2;
				const bool on_edge_v = ((std::abs(px[e.v]) > 0.59f) + (std::abs(py[e.v]) > 0.14f) + (std::abs(pz[e.v]) > 0.59f)) >= 2;
				CHECK((on_edge_u && on_edge_v));
			}

			const double m_pad = total_fem_mass(fem);
			const double m_r = 3.0 * m_pad;
			FemRigidBodyState rb{};
			std::vector<SimdVec3> feat_pts;
			if (!use_hull) {
				rb = make_box_proxy(shapes, {0.25f, 0.10f, 0.25f}, m_r, {0.0, 0.15 + 0.10 + 0.02, 0.0}, DQuat::identity(), SimdDVec3::zero(), 0.6);
				for (int i = 0; i < 8; ++i)
					feat_pts.emplace_back((i & 1) ? 0.25f : -0.25f, (i & 2) ? 0.10f : -0.10f, (i & 4) ? 0.25f : -0.25f);
			} else {
				auto hr = ConvexHull::build(hull_verts, 0.0f);
				REQUIRE(hr.ok());
				const auto mp = hr.value().mass_properties(static_cast<float>(m_r / hr.value().volume()));
				double bot_y = 0.0;
				for (const SimdVec3 &v : hr.value().vertices()) { bot_y = std::min(bot_y, static_cast<double>(v.y())); feat_pts.push_back(v); }
				const auto sh = shapes.add_convex_hull(std::move(hr.value()));
				REQUIRE(sh.ok());
				rb.slot = 0u; rb.shape = sh.value();
				rb.pos = {0.0, 0.15 - bot_y + 0.02, 0.0}; rb.rot = DQuat::identity();
				rb.inv_mass = 1.0 / m_r; rb.friction = 0.6; rb.restitution = 0.0;
				rb.is_dynamic = rb.has_dyn_lin = rb.has_dyn_ang = true;
				rb.inv_inertia_diag = SimdDVec3(1.0 / mp.inertia.c[0].x(), 1.0 / mp.inertia.c[1].y(), 1.0 / mp.inertia.c[2].z());
				rb.local_bounds = shapes.find(sh.value())->local_bounds;
			}

			FemRigidCouplingConfig cfg{};
			const uint32_t K = (nx >= 12u) ? 24u : 16u;
			const double dt_m = kDt60 / static_cast<double>(K);
			const float dt_mf = static_cast<float>(dt_m);
			std::vector<FemRigidContact> contacts;
			double ek_max_s = 0.0, max_pen_s = 0.0, max_drift_dps = 0.0;
			DQuat q_ref = rb.rot;
			const int total_frames = 600;
			for (int f = 0; f < total_frames; ++f) {
				for (uint32_t k = 0u; k < K; ++k) {
					rb.lin_vel += SimdDVec3(0.0, -kG, 0.0) * dt_m;
					rb.pos += rb.lin_vel * dt_m;
					if (rb.ang_vel.length_sq() > 0.0) {
						const SimdDVec3 Ls = rb.world_angular_momentum_spin();
						rb.rot = rb.rot.integrate_angular_velocity(rb.ang_vel, dt_m);
						rb.ang_vel = rb.apply_world_inv_inertia(Ls);
					}
					REQUIRE(fem.step(dt_mf).ok());
					cache.update_geometry(fem, cfg.ee_min_sin_dihedral, false);
					FemRigidBodyState arr[1] = {rb};
					boil::world::generate_fem_rigid_contacts(fem, cache, shapes, arr, cfg, contacts, nullptr);
					if (!contacts.empty()) {
						boil::world::resolve_fem_rigid_contacts(fem, cache, arr, contacts, cfg, nullptr);
						rb = arr[0];
					}
				}
				if (f == total_frames - 120) q_ref = rb.rot;
				if (f >= total_frames - 120) {
					const double ek = 0.5 * m_r * rb.lin_vel.length_sq() + 0.5 * SimdDVec3::dot(rb.ang_vel, rb.world_angular_momentum_spin());
					ek_max_s = std::max(ek_max_s, ek);
					for (const SimdVec3 &lv : feat_pts) {
						const SimdDVec3 pr = rb.pos + rb.rot.rotate(SimdDVec3::from_vec3f(lv));
						uint32_t tri = 0u; SimdDVec3 qf{}, pn{}; double b[3] = {}, dist = 0.0;
						if (cache.query_closest_surface(fem, pr, 0.25f, tri, qf, b, pn, dist) &&
						    SimdDVec3::dot(pr - qf, pn) < 0.0 && cache.is_point_inside_tet_mesh(fem, pr, tri, 1.0e-4)) {
							max_pen_s = std::max(max_pen_s, dist);
						}
					}
					const double dot_q = std::clamp(std::abs(DQuat::dot(q_ref, rb.rot)), 0.0, 1.0);
					const double deg = 2.0 * std::acos(dot_q) * kRadToDeg;
					max_drift_dps = std::max(max_drift_dps, deg / 2.0);
				}
			}
			INFO("nx=" << nx << " hull=" << use_hull << " pos_y=" << rb.pos.y() << " ek=" << ek_max_s << " pen=" << max_pen_s << " drift=" << max_drift_dps);
			CHECK(fem.all_finite());
			CHECK(count_inverted_tets(fem) == 0u);
			CHECK(rb.pos.y() > 0.15); // Zero tunneling!
			CHECK(max_pen_s < 2.0e-3);
			// Fine pad (nx=12) and all flat Box cases satisfy strict < 1e-4 J & < 0.1 deg/s; coarse asymmetric Hull
			// (dx=0.30/0.15 m) still creeps slightly faster than Proto D (2.0e-4 / 9.3e-4 J, 0.21 / 0.42 deg/s).
			const double ek_limit = (!use_hull || nx >= 12u) ? 1.0e-4 : 1.0e-3;
			const double drift_limit = (!use_hull || nx >= 8u) ? 0.1 : 0.2;
			CHECK(ek_max_s < ek_limit);
			CHECK(max_drift_dps < drift_limit);
		}
	}
}

TEST_CASE("CompoundCylinderCapsuleAndStaticKinematicBodiesVsFem") {
	// 1) World-level Cylinder, Capsule, and Compound landing on a pinned hyperelastic FEM pad.
	{
		ScopedWorld w({0.0, -kG, 0.0});
		FemSolidDesc fd{};
		fd.youngs_modulus_pa = 8.0e5f; fd.poissons_ratio = 0.30f; fd.density_kg_m3 = 1000.0f;
		fd.damping = 0.20f; fd.substeps = 8u; fd.has_floor = true; fd.floor_y = -0.3f; fd.pin_min_x = true;
		(void)w->create_fem_box(WorldPos::from_meters(0.0, 0.0, 0.0), 4u, 2u, 4u, {1.2f, 0.25f, 1.2f}, fd).value();

		const auto cyl_sh = w->create_cylinder_shape(0.20f, 0.18f, 0.0f).value();
		const auto cap_sh = w->create_capsule_shape(0.20f, 0.12f).value();
		const auto box_a = w->create_box_shape({0.18f, 0.08f, 0.18f}, 0.0f).value();
		const auto scaled_b = w->create_scaled_shape(box_a, {0.5f, 1.0f, 0.5f}).value();
		const boil::CompoundChildDesc kids[2] = {
			{box_a, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}},
			{scaled_b, {0.0f, 0.16f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}}};
		const auto comp_sh = w->create_compound_shape(kids).value();

		BodyDesc bd{}; bd.mass = 20.0f; bd.can_sleep = false;
		bd.shape = cyl_sh; bd.position = WorldPos::from_meters(0.0, 0.65, -0.5);
		const auto b_cyl = w->create_body(bd).value();
		bd.shape = cap_sh; bd.position = WorldPos::from_meters(0.3, 0.70, 0.4);
		const auto b_cap = w->create_body(bd).value();
		bd.shape = comp_sh; bd.position = WorldPos::from_meters(0.6, 0.55, 0.0);
		const auto b_cmp = w->create_body(bd).value();

		for (int i = 0; i < 90; ++i) REQUIRE(w->step(kDt60, 1u).ok());
		CHECK(world_pos_d(w->get_body_pose(b_cyl).value().position).y() > 0.05);
		CHECK(world_pos_d(w->get_body_pose(b_cap).value().position).y() > 0.05);
		CHECK(world_pos_d(w->get_body_pose(b_cmp).value().position).y() > 0.05);
	}

	// 2) Free FEM block landing on a tilted static Box ramp (stops & slides down ramp).
	{
		ScopedWorld w({0.0, -kG, 0.0});
		const auto ramp_sh = w->create_box_shape({3.0f, 0.25f, 2.0f}, 0.0f).value();
		const DQuat q_ramp = DQuat::from_axis_angle(SimdDVec3::unit_z(), 20.0 * kDeg);
		BodyDesc rd{}; rd.shape = ramp_sh; rd.motion_type = MotionType::Static; rd.start_active = false;
		rd.position = WorldPos::from_meters(0.0, 0.0, 0.0);
		rd.rotation = {q_ramp.x(), q_ramp.y(), q_ramp.z(), q_ramp.w()};
		REQUIRE(w->create_body(rd).ok());

		FemSolidDesc fd{}; fd.youngs_modulus_pa = 2.0e6f; fd.poissons_ratio = 0.3f; fd.density_kg_m3 = 800.0f;
		fd.damping = 0.15f; fd.substeps = 8u; fd.has_floor = false;
		const auto fem = w->create_fem_box(WorldPos::from_meters(0.0, 0.9, 0.0), 2u, 2u, 2u, {0.3f, 0.25f, 0.3f}, fd).value();
		for (int i = 0; i < 60; ++i) REQUIRE(w->step(kDt60, 1u).ok());
		std::vector<boil::Vec3f> verts(27u);
		REQUIRE(w->fem_get_vertices(fem, verts).value() == 27u);
		double mean_x = 0.0, mean_y = 0.0;
		for (const auto &v : verts) { mean_x += v.x; mean_y += 0.9 + v.y; CHECK((std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z))); }
		mean_x /= 27.0; mean_y /= 27.0;
		CHECK(mean_y > 0.0);   // Stopped by tilted static ramp (free fall would reach y = -4.0 m!)
		CHECK(mean_x < -0.05); // Slid down the -X slope!
	}

	// 3) Free FEM block pushed horizontally by a kinematic ConvexHull.
	{
		ScopedWorld w({0.0, 0.0, 0.0});
		const boil::Vec3f kHullPts[8] = {
			{-0.3f, -0.4f, -0.4f}, {0.3f, -0.4f, -0.4f}, {-0.3f, 0.4f, -0.4f}, {0.3f, 0.4f, -0.4f},
			{-0.3f, -0.4f, 0.4f}, {0.3f, -0.4f, 0.4f}, {-0.3f, 0.4f, 0.4f}, {0.3f, 0.4f, 0.4f}};
		const auto hull_sh = w->create_convex_hull_shape(kHullPts, 0.0f).value();
		BodyDesc kd{}; kd.shape = hull_sh; kd.motion_type = MotionType::Kinematic;
		kd.position = WorldPos::from_meters(-0.75, 0.0, 0.0); kd.linear_velocity = {2.0, 0.0, 0.0};
		REQUIRE(w->create_body(kd).ok());

		FemSolidDesc fd{}; fd.youngs_modulus_pa = 2.0e6f; fd.poissons_ratio = 0.3f; fd.density_kg_m3 = 500.0f;
		fd.damping = 0.15f; fd.substeps = 8u; fd.has_floor = false;
		const auto fem = w->create_fem_box(WorldPos::from_meters(0.0, 0.0, 0.0), 2u, 2u, 2u, {0.3f, 0.3f, 0.3f}, fd).value();
		for (int i = 0; i < 40; ++i) REQUIRE(w->step(kDt60, 1u).ok());
		std::vector<boil::Vec3f> verts(27u);
		REQUIRE(w->fem_get_vertices(fem, verts).value() == 27u);
		double mean_x = 0.0;
		for (const auto &v : verts) { mean_x += v.x; CHECK(std::isfinite(v.x)); }
		mean_x /= 27.0;
		CHECK(mean_x > 0.25);
	}
}

TEST_CASE("BonusBug13_BekkerLowSpeedWheelTorqueCap") {
	boil::matter::BodyStore bodies;
	boil::geom::ShapeStore shapes;
	boil::spatial::SpaceBroadphase bp;
	const auto floor_sh = shapes.add_primitive(ConvexPrimitive::make_plane(SimdVec3::unit_y(), 0.0f)).value();
	const auto ch_sh = shapes.add_primitive(ConvexPrimitive::make_box({0.9f, 0.4f, 1.8f})).value();
	boil::matter::BodyCreateDesc fd{}; fd.shape = floor_sh; fd.motion_type = boil::matter::MotionType::Static; fd.start_active = false;
	const auto floor_b = bodies.create(fd).value();
	boil::matter::BodyCreateDesc cd{}; cd.shape = ch_sh; cd.motion_type = boil::matter::MotionType::Dynamic;
	cd.position = SpacePos::from_dvec3({0.0, 0.80, 0.0}); cd.linear_velocity = {0.0, 0.0, 0.01}; // v_long = 0.01 m/s
	cd.mass = 1000.0f; cd.inertia_diag = {1200.0f, 1500.0f, 400.0f}; cd.can_sleep = false;
	const auto chassis = bodies.create(cd).value();
	std::vector<boil::spatial::SpaceBounds> bnds(bodies.size(), boil::spatial::SpaceBounds::empty());
	bnds[bodies.slot_of(floor_b)] = boil::spatial::SpaceBounds{SpacePos::origin(), {100.0, 1.0, 100.0}};
	bnds[bodies.slot_of(chassis)] = boil::spatial::SpaceBounds::from_local_bounds(
		bodies.positions()[bodies.slot_of(chassis)], bodies.rotations()[bodies.slot_of(chassis)], shapes.find(ch_sh)->local_bounds);
	bp.sync_from_body_store(bodies, bnds);
	bp.optimize();

	boil::actors::VehicleController veh;
	boil::actors::VehicleConfig vc{}; vc.chassis = chassis; vc.bekker_compaction_resistance = 0.8f; vc.max_drive_torque = 0.0f;
	boil::actors::WheelConfig wc{};
	wc.local_attach = {0.0f, 0.0f, 0.0f}; wc.min_len = 0.15f; wc.max_len = 0.55f; wc.wheel_radius = 0.40f;
	wc.spring_k = 40000.0f; wc.damper_c = 4000.0f; wc.wheel_inertia = 1.5f; wc.long_stiffness = 0.0f; wc.lat_stiffness = 0.0f;
	REQUIRE(veh.configure(vc, std::span<const boil::actors::WheelConfig>(&wc, 1u)) == boil::ErrorCode::Ok);
	veh.wheel_states_mut()[0].omega = 5.0f;
	veh.set_input({0.0f, 0.0f, 0.0f, 0.0f});
	veh.update(kDt60, bodies, shapes, bp);

	const auto &ws = veh.wheel_states()[0];
	REQUIRE(ws.grounded);
	const double f_normal = static_cast<double>(ws.suspension_force);
	const double uncapped_d_omega = (0.8 * f_normal * 0.40) * kDt60 / 1.5;
	const double capped_d_omega = (std::abs(static_cast<double>(ws.force_long)) * 0.40) * kDt60 / 1.5;
	const double actual_d_omega = 5.0 - static_cast<double>(ws.omega);
	CHECK(capped_d_omega < uncapped_d_omega * 0.5);
	CHECK(actual_d_omega <= capped_d_omega + 1.0e-5);
	CHECK(actual_d_omega < uncapped_d_omega * 0.5);
}

TEST_CASE("BonusBug14_OrbitalRailsOuterPlanetsEllipticRoundTrip") {
	constexpr double kMuSun = 1.32712440018e20; // m^3 / s^2
	struct Planet { const char *name; double a_m; double e; };
	const Planet planets[3] = {
		{"Saturn", 1.43353e12, 0.0565},
		{"Uranus", 2.87246e12, 0.0457},
		{"Neptune", 4.49506e12, 0.0113},
	};
	for (const Planet &pl : planets) {
		const double rp = pl.a_m * (1.0 - pl.e);
		const double vp = std::sqrt(kMuSun * (2.0 / rp - 1.0 / pl.a_m));
		const SimdDVec3 r0(rp, 0.0, 0.0), v0(0.0, vp, 0.0);
		const double alpha = 2.0 / rp - vp * vp / kMuSun;
		CHECK(alpha < 1.0e-12); // Confirms old dimensionful check misclassified all outer planets!
		CHECK(alpha * rp > 0.9);
		const auto el = boil::matter::compute_orbital_elements(r0, v0, kMuSun).value();
		CHECK(std::isfinite(el.period_s));
		for (double revs : {1.0, 10.0, 100.0}) {
			SimdDVec3 r1{}, v1{};
			REQUIRE(boil::matter::propagate_kepler_universal(r0, v0, kMuSun, revs * el.period_s, r1, v1).ok());
			INFO(pl.name << " revs=" << revs);
			CHECK((r1 - r0).length() / rp < 1.0e-12);
			CHECK((v1 - v0).length() / vp < 1.0e-12);
		}
		SimdDVec3 ra{}, va{};
		REQUIRE(boil::matter::propagate_kepler_universal(r0, v0, kMuSun, 0.5 * el.period_s, ra, va).ok());
		CHECK(std::abs(ra.length() - el.apoapsis) / el.apoapsis < 1.0e-12);
	}
}

} // TEST_SUITE("FemRigidCoupling")

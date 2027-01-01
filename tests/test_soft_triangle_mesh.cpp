// Boil Physics Engine — Track 3 Proof Tests: Soft-vs-TriangleMesh CCD, Pseudonormals & Seam/GPU Fixes
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L1_substrate/metal_runtime.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L2_geometry/spherical_terrain.hpp"
#include "L2_geometry/triangle_mesh.hpp"
#include "L3_matter/body_store.hpp"
#include "L4_spatial/space_broadphase.hpp"
#include "L5_domains/soft/soft_body.hpp"
#include "L5_domains/soft/soft_collision.hpp"
#include "L5_domains/soft/soft_triangle_mesh.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace {

using boil::BodyHandle;
using boil::ShapeHandle;
using boil::geom::CompoundChild;
using boil::geom::CompoundLayout;
using boil::geom::ConvexPrimitive;
using boil::geom::DecoratorDesc;
using boil::geom::IndexedTriangle;
using boil::geom::ShapeKind;
using boil::geom::ShapeStore;
using boil::geom::SphericalHeightField;
using boil::geom::SphericalTerrainConfig;
using boil::geom::TriangleMesh;
using boil::geom::kActiveEdgeBackMask;
using boil::geom::kActiveEdgeBackShift;
using boil::geom::kActiveEdgeBoundaryBit;
using boil::geom::kActiveEdgeFrontMask;
using boil::gpu::MetalRuntime;
using boil::math::DQuat;
using boil::math::SimdDVec3;
using boil::math::SimdQuat;
using boil::math::SimdVec3;
using boil::matter::BodyCreateDesc;
using boil::matter::BodyStore;
using boil::matter::MotionType;
using boil::matter::SpacePos;
using boil::soft::ClothGridDesc;
using boil::soft::MeshChildAffine;
using boil::soft::RigidPose64;
using boil::soft::SoftBodyConfig;
using boil::soft::SoftBodySim;
using boil::soft::SoftCollisionStats;
using boil::soft::SoftRigidCollisionConfig;
using boil::soft::SoftStepParams;
using boil::soft::SoftTriangleMeshConfig;
using boil::soft::SoftTriangleMeshStats;
using boil::soft::resolve_soft_body_rigid_collisions;
using boil::soft::resolve_soft_vs_triangle_mesh;
using boil::spatial::SpaceBroadphase;

[[nodiscard]] TriangleMesh build_flat_deck(uint32_t nx = 20u, uint32_t nz = 20u, float half_x = 4.0f, float half_z = 4.0f) {
	std::vector<SimdVec3> verts;
	std::vector<IndexedTriangle> tris;
	verts.reserve(static_cast<std::size_t>(nx + 1u) * (nz + 1u));
	tris.reserve(static_cast<std::size_t>(nx) * nz * 2u);
	for (uint32_t j = 0u; j <= nz; ++j) {
		const float z = -half_z + (2.0f * half_z) * (static_cast<float>(j) / static_cast<float>(nz));
		for (uint32_t i = 0u; i <= nx; ++i) {
			const float x = -half_x + (2.0f * half_x) * (static_cast<float>(i) / static_cast<float>(nx));
			verts.emplace_back(x, 0.0f, z);
		}
	}
	auto vid = [nx](uint32_t i, uint32_t j) noexcept { return j * (nx + 1u) + i; };
	for (uint32_t j = 0u; j < nz; ++j) {
		for (uint32_t i = 0u; i < nx; ++i) {
			const uint32_t v00 = vid(i, j), v10 = vid(i + 1u, j), v01 = vid(i, j + 1u), v11 = vid(i + 1u, j + 1u);
			if (((i + j) & 1u) == 0u) {
				tris.push_back(IndexedTriangle{v00, v01, v10});
				tris.push_back(IndexedTriangle{v10, v01, v11});
			} else {
				tris.push_back(IndexedTriangle{v00, v01, v11});
				tris.push_back(IndexedTriangle{v00, v11, v10});
			}
		}
	}
	auto res = TriangleMesh::build(verts, tris);
	REQUIRE(res.ok());
	return std::move(res.value());
}

[[nodiscard]] inline float crater_height_at(float x, float z, float depth = 0.8f) noexcept {
	const float r2 = x * x + z * z;
	return -depth + 0.16f * r2 + 0.025f * r2 * r2;
}

[[nodiscard]] TriangleMesh build_concave_crater(uint32_t grid = 28u, float depth = 0.8f, float half_extent = 2.2f) {
	std::vector<SimdVec3> verts;
	std::vector<IndexedTriangle> tris;
	verts.reserve(static_cast<std::size_t>(grid + 1u) * (grid + 1u));
	tris.reserve(static_cast<std::size_t>(grid) * grid * 2u);
	for (uint32_t j = 0u; j <= grid; ++j) {
		const float z = -half_extent + (2.0f * half_extent) * (static_cast<float>(j) / static_cast<float>(grid));
		for (uint32_t i = 0u; i <= grid; ++i) {
			const float x = -half_extent + (2.0f * half_extent) * (static_cast<float>(i) / static_cast<float>(grid));
			verts.emplace_back(x, crater_height_at(x, z, depth), z);
		}
	}
	auto vid = [grid](uint32_t i, uint32_t j) noexcept { return j * (grid + 1u) + i; };
	for (uint32_t j = 0u; j < grid; ++j) {
		for (uint32_t i = 0u; i < grid; ++i) {
			const uint32_t v00 = vid(i, j), v10 = vid(i + 1u, j), v01 = vid(i, j + 1u), v11 = vid(i + 1u, j + 1u);
			if (((i + j) & 1u) == 0u) {
				tris.push_back(IndexedTriangle{v00, v01, v10});
				tris.push_back(IndexedTriangle{v10, v01, v11});
			} else {
				tris.push_back(IndexedTriangle{v00, v01, v11});
				tris.push_back(IndexedTriangle{v00, v11, v10});
			}
		}
	}
	auto res = TriangleMesh::build(verts, tris);
	REQUIRE(res.ok());
	return std::move(res.value());
}

struct BulkheadMeta {
	float half_size = 1.2f;
	float z_front = 0.01f;
	float z_back = -0.01f;
	float hatch_min_x = 0.18f;
	float hatch_max_x = 0.54f;
	float hatch_min_y = -0.18f;
	float hatch_max_y = 0.18f;
	float rib_min_x = -0.42f;
	float rib_max_x = -0.30f;
	float rib_min_y = -0.90f;
	float rib_max_y = 0.90f;
	float rib_z = 0.08f;

	[[nodiscard]] bool in_hatch_xy(float x, float y, float eps = 0.0f) const noexcept {
		return x > (hatch_min_x + eps) && x < (hatch_max_x - eps) &&
		       y > (hatch_min_y + eps) && y < (hatch_max_y - eps);
	}
};

[[nodiscard]] TriangleMesh build_bulkhead(const BulkheadMeta &bm) {
	constexpr uint32_t kN = 40u;
	constexpr uint32_t stride = kN + 1u;
	const float dx = (2.0f * bm.half_size) / static_cast<float>(kN);
	auto cell_in_hatch = [&](uint32_t i, uint32_t j) noexcept {
		return bm.in_hatch_xy(-bm.half_size + (static_cast<float>(i) + 0.5f) * dx,
		                      -bm.half_size + (static_cast<float>(j) + 0.5f) * dx);
	};
	auto cell_in_rib = [&](uint32_t i, uint32_t j) noexcept {
		const float cx = -bm.half_size + (static_cast<float>(i) + 0.5f) * dx;
		const float cy = -bm.half_size + (static_cast<float>(j) + 0.5f) * dx;
		return cx > bm.rib_min_x && cx < bm.rib_max_x && cy > bm.rib_min_y && cy < bm.rib_max_y;
	};
	std::vector<SimdVec3> verts;
	std::vector<IndexedTriangle> tris;
	auto f_idx = [](uint32_t i, uint32_t j) noexcept { return j * stride + i; };
	auto b_idx = [](uint32_t i, uint32_t j) noexcept { return stride * stride + j * stride + i; };
	for (uint32_t j = 0u; j <= kN; ++j)
		for (uint32_t i = 0u; i <= kN; ++i)
			verts.emplace_back(-bm.half_size + static_cast<float>(i) * dx, -bm.half_size + static_cast<float>(j) * dx, bm.z_front);
	for (uint32_t j = 0u; j <= kN; ++j)
		for (uint32_t i = 0u; i <= kN; ++i)
			verts.emplace_back(-bm.half_size + static_cast<float>(i) * dx, -bm.half_size + static_cast<float>(j) * dx, bm.z_back);
	std::vector<uint32_t> rib_top(stride * stride, boil::kInvalidIndex);
	for (uint32_t j = 0u; j <= kN; ++j) {
		const float y = -bm.half_size + static_cast<float>(j) * dx;
		for (uint32_t i = 0u; i <= kN; ++i) {
			const float x = -bm.half_size + static_cast<float>(i) * dx;
			if (x >= bm.rib_min_x - 1e-4f && x <= bm.rib_max_x + 1e-4f && y >= bm.rib_min_y - 1e-4f && y <= bm.rib_max_y + 1e-4f) {
				rib_top[j * stride + i] = static_cast<uint32_t>(verts.size());
				verts.emplace_back(x, y, bm.rib_z);
			}
		}
	}
	auto emit_quad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d, bool flip) noexcept {
		if (!flip) { tris.push_back({a, b, c}); tris.push_back({a, c, d}); }
		else { tris.push_back({a, c, b}); tris.push_back({a, d, c}); }
	};
	for (uint32_t j = 0u; j < kN; ++j) {
		for (uint32_t i = 0u; i < kN; ++i) {
			if (cell_in_hatch(i, j)) continue;
			emit_quad(b_idx(i, j), b_idx(i + 1u, j), b_idx(i + 1u, j + 1u), b_idx(i, j + 1u), true);
			if (!cell_in_rib(i, j)) {
				emit_quad(f_idx(i, j), f_idx(i + 1u, j), f_idx(i + 1u, j + 1u), f_idx(i, j + 1u), false);
			} else {
				emit_quad(rib_top[f_idx(i, j)], rib_top[f_idx(i + 1u, j)], rib_top[f_idx(i + 1u, j + 1u)], rib_top[f_idx(i, j + 1u)], false);
				if (i == 0u || !cell_in_rib(i - 1u, j)) emit_quad(f_idx(i, j + 1u), f_idx(i, j), rib_top[f_idx(i, j)], rib_top[f_idx(i, j + 1u)], false);
				if (i + 1u == kN || !cell_in_rib(i + 1u, j)) emit_quad(f_idx(i + 1u, j), f_idx(i + 1u, j + 1u), rib_top[f_idx(i + 1u, j + 1u)], rib_top[f_idx(i + 1u, j)], false);
				if (j == 0u || !cell_in_rib(i, j - 1u)) emit_quad(f_idx(i, j), f_idx(i + 1u, j), rib_top[f_idx(i + 1u, j)], rib_top[f_idx(i, j)], false);
				if (j + 1u == kN || !cell_in_rib(i, j + 1u)) emit_quad(f_idx(i + 1u, j + 1u), f_idx(i, j + 1u), rib_top[f_idx(i, j + 1u)], rib_top[f_idx(i + 1u, j + 1u)], false);
			}
		}
	}
	auto res = TriangleMesh::build(verts, tris);
	REQUIRE(res.ok());
	return std::move(res.value());
}

enum class BulkheadMode : uint8_t { Static = 0, Kinematic = 1, KinematicFastSpin = 2, Dynamic25kg = 3, Dynamic4kg = 4 };

struct BulkheadResult {
	uint32_t tunneled = 0u;
	uint32_t backside_inv = 0u;
	double max_unres_pen = 0.0;
	double max_mom_rel_err = 0.0;
	double max_omega = 0.0;
	double omega_bound = 0.0;
	uint32_t accd_triggers = 0u;
	uint64_t state_hash = 0u;
};

void hash_mix(uint64_t &h, uint64_t v) noexcept {
	h ^= v + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
}

[[nodiscard]] BulkheadResult run_bulkhead_case(
	const TriangleMesh &bulkhead, const BulkheadMeta &bm, BulkheadMode mode, float speed) {
	constexpr uint32_t kW = 24u, kH = 24u, kNV = kW * kH;
	constexpr float kSpacing = 0.06f, kTotalMass = 12.0f, kVertMass = kTotalMass / static_cast<float>(kNV);
	constexpr float kDt = 1.0f / 60.0f;
	constexpr uint32_t kFrames = 24u;
	const float half = 0.5f * static_cast<float>(kW - 1u) * kSpacing;

	ClothGridDesc cd{};
	cd.width = kW; cd.height = kH; cd.spacing = kSpacing;
	cd.top_left = SimdVec3(-half, half, 0.25f);
	cd.vertex_mass = kVertMass; cd.stretch_compliance = 0.0f; cd.bend_compliance = 1.0e-4f;
	cd.pin_top_corners = false; cd.add_shear_edges = true; cd.add_dihedral_bends = true; cd.horizontal_xz = false;
	SoftBodySim cloth;
	REQUIRE(cloth.build_cloth_grid(cd).ok());
	cloth.set_all_dynamic_velocity(SimdVec3(0.0f, 0.0f, -speed));
	SoftBodyConfig scfg{}; scfg.substeps = 4u; scfg.iterations = 4u; scfg.linear_damping = 0.02f;
	cloth.set_config(scfg);
	const SoftStepParams sp{kDt, SimdVec3::zero()};

	BodyStore bodies;
	BodyCreateDesc bd{};
	bd.motion_type = (mode == BulkheadMode::Static) ? MotionType::Static
		: ((mode == BulkheadMode::Kinematic || mode == BulkheadMode::KinematicFastSpin) ? MotionType::Kinematic : MotionType::Dynamic);
	bd.position = SpacePos::origin();
	bd.rotation = DQuat::identity();
	bd.linear_damping = 0.0f;
	bd.angular_damping = 0.0f;
	if (mode == BulkheadMode::Kinematic) {
		bd.linear_velocity = SimdDVec3(10.0, 0.0, 0.0);
		bd.angular_velocity = SimdDVec3(0.0, 2.0, 0.0);
	} else if (mode == BulkheadMode::KinematicFastSpin) {
		bd.linear_velocity = SimdDVec3(10.0, 0.0, 0.0);
		bd.angular_velocity = SimdDVec3(0.0, 40.0, 0.0); // dtheta = 0.667 rad/step > 0.15 rad!
	} else if (mode == BulkheadMode::Dynamic25kg || mode == BulkheadMode::Dynamic4kg) {
		const float mass = (mode == BulkheadMode::Dynamic25kg) ? 25.0f : 4.0f;
		constexpr float s = 2.4f, t = 0.02f;
		const float ix = (1.0f / 12.0f) * mass * (s * s + t * t);
		const float iz = (1.0f / 12.0f) * mass * (s * s + s * s);
		bd.mass = mass;
		bd.inertia_diag = SimdVec3(ix, ix, iz);
	}
	const auto bh_res = bodies.create(bd);
	REQUIRE(bh_res.ok());
	const BodyHandle bh = bh_res.value();
	const uint32_t slot = bodies.slot_of(bh);
	const bool is_dyn = (bd.motion_type == MotionType::Dynamic);
	const double mass_b = static_cast<double>(bd.mass);

	BulkheadResult out{};
	if (is_dyn) {
		const double iy = static_cast<double>(bd.inertia_diag.y());
		const double m_c = static_cast<double>(kTotalMass);
		const double r_eff = 0.42;
		const double w_hinged = (m_c * static_cast<double>(speed) * r_eff) / (iy + m_c * r_eff * r_eff);
		const double j_est = static_cast<double>(speed) / ((1.0 / m_c) + (1.0 / mass_b) + (r_eff * r_eff / iy));
		out.omega_bound = std::max(w_hinged, (j_est * r_eff) / iy);
	}

	SoftTriangleMeshConfig cfg{};
	cfg.contact_thickness = 0.03f;
	cfg.friction = 0.35f;

	std::vector<uint8_t> hatch_flag(kNV, 0u), tunnel_flag(kNV, 0u), inv_flag(kNV, 0u);
	std::vector<int8_t> side_lock(kNV, 0);
	std::vector<SimdVec3> start_pos(kNV);

	for (uint32_t f = 0u; f < kFrames; ++f) {
		const RigidPose64 pose0{bodies.positions()[slot], bodies.rotations()[slot]};
		if (bd.motion_type != MotionType::Static) {
			bodies.positions()[slot] = pose0.pos.translated(bodies.linear_velocities()[slot] * static_cast<double>(kDt));
			bodies.rotations()[slot] = pose0.rot.integrate_angular_velocity(bodies.angular_velocities()[slot], static_cast<double>(kDt)).normalized();
		}
		const RigidPose64 pose1{bodies.positions()[slot], bodies.rotations()[slot]};
		{
			const auto px = cloth.pos_x(), py = cloth.pos_y(), pz = cloth.pos_z();
			for (uint32_t i = 0u; i < kNV; ++i) {
				start_pos[i] = SimdVec3(px[i], py[i], pz[i]);
				const SimdVec3 x0 = pose0.rot.inv_rotate(SpacePos::from_dvec3(SimdDVec3::from_vec3f(start_pos[i])) - pose0.pos).to_vec3f();
				if (side_lock[i] == 0 && hatch_flag[i] == 0u && x0.z() > bm.z_front) side_lock[i] = 1;
			}
		}

		REQUIRE(cloth.step(sp).ok());

		SimdDVec3 p_before = SimdDVec3::zero();
		{
			const auto vx = cloth.vel_x(), vy = cloth.vel_y(), vz = cloth.vel_z();
			for (uint32_t i = 0u; i < kNV; ++i) p_before += SimdDVec3(vx[i], vy[i], vz[i]) * static_cast<double>(kVertMass);
			if (is_dyn) p_before += bodies.linear_velocities()[slot] * mass_b;
		}
		const double p0_mag = std::max(p_before.length(), 1.0);

		const SoftTriangleMeshStats st = resolve_soft_vs_triangle_mesh(
			cloth, bulkhead, pose0, pose1,
			bodies.linear_velocities()[slot], bodies.angular_velocities()[slot],
			MeshChildAffine::identity(), &bodies, bh, slot, cfg, kDt);
		if (st.contact_pairs > 0u) CHECK(st.bvh_queries == 1u);
		out.accd_triggers += st.accd_triggers;

		if (is_dyn && st.contact_pairs > 0u) {
			SimdDVec3 p_after = SimdDVec3::zero();
			const auto vx = cloth.vel_x(), vy = cloth.vel_y(), vz = cloth.vel_z();
			for (uint32_t i = 0u; i < kNV; ++i) p_after += SimdDVec3(vx[i], vy[i], vz[i]) * static_cast<double>(kVertMass);
			p_after += bodies.linear_velocities()[slot] * mass_b;
			out.max_mom_rel_err = std::max(out.max_mom_rel_err, (p_after - p_before).length() / p0_mag);
			out.max_omega = std::max(out.max_omega, bodies.angular_velocities()[slot].length());
		}

		const RigidPose64 pose_end{bodies.positions()[slot], bodies.rotations()[slot]};
		const auto px = cloth.pos_x(), py = cloth.pos_y(), pz = cloth.pos_z();
		for (uint32_t i = 0u; i < kNV; ++i) {
			const SimdVec3 p0 = start_pos[i];
			const SimdVec3 p1(px[i], py[i], pz[i]);
			const SimdVec3 x0 = pose0.rot.inv_rotate(SpacePos::from_dvec3(SimdDVec3::from_vec3f(p0)) - pose0.pos).to_vec3f();
			const SimdVec3 x1 = pose_end.rot.inv_rotate(SpacePos::from_dvec3(SimdDVec3::from_vec3f(p1)) - pose_end.pos).to_vec3f();
			const bool within = std::abs(x1.x()) <= bm.half_size && std::abs(x1.y()) <= bm.half_size;
			const bool in_hatch_now = bm.in_hatch_xy(x1.x(), x1.y(), -0.01f);
			bool crossed_through_hatch = bm.in_hatch_xy(x0.x(), x0.y(), -0.01f);
			if (!crossed_through_hatch && within && x0.z() >= bm.z_back && x1.z() < bm.z_back) {
				const SimdDVec3 dtheta = boil::soft::trimesh_detail::PoseLocal64::delta_rotvec(pose0.rot, pose_end.rot);
				for (uint32_t k = 1u; k < 64u; ++k) {
					const float tk = static_cast<float>(k) / 64.0f;
					const SpacePos pt_b = pose0.pos.translated((pose_end.pos - pose0.pos) * static_cast<double>(tk));
					const DQuat qt_b = pose0.rot.integrate_angular_velocity(dtheta, static_cast<double>(tk)).normalized();
					const SimdVec3 pk = p0 + (p1 - p0) * tk;
					const SimdVec3 xk = qt_b.inv_rotate(SpacePos::from_dvec3(SimdDVec3::from_vec3f(pk)) - pt_b).to_vec3f();
					if (xk.z() >= bm.z_back - 0.005f && xk.z() <= bm.z_front + 0.005f && bm.in_hatch_xy(xk.x(), xk.y(), -0.01f)) {
						crossed_through_hatch = true;
						break;
					}
				}
			}
			if (hatch_flag[i] == 0u && within && x1.z() < bm.z_back && (in_hatch_now || crossed_through_hatch)) hatch_flag[i] = 1u;
			if (hatch_flag[i] == 0u && within && !in_hatch_now && x1.z() < bm.z_back) {
				tunnel_flag[i] = 1u;
				inv_flag[i] = 1u;
			}
			if (hatch_flag[i] == 0u && within && !in_hatch_now && x1.z() < bm.z_front - 0.001f) {
				out.max_unres_pen = std::max(out.max_unres_pen, static_cast<double>(bm.z_front - x1.z()));
			}
			if (hatch_flag[i] == 0u && side_lock[i] > 0 && within && !in_hatch_now && x1.z() < 0.0f) {
				inv_flag[i] = 1u;
			}
		}
	}

	uint64_t h = 0xCBF29CE484222325ull;
	const auto px = cloth.pos_x(), py = cloth.pos_y(), pz = cloth.pos_z();
	const auto vx = cloth.vel_x(), vy = cloth.vel_y(), vz = cloth.vel_z();
	for (uint32_t i = 0u; i < kNV; ++i) {
		out.tunneled += tunnel_flag[i];
		out.backside_inv += inv_flag[i];
		hash_mix(h, std::bit_cast<uint32_t>(px[i]));
		hash_mix(h, std::bit_cast<uint32_t>(py[i]));
		hash_mix(h, std::bit_cast<uint32_t>(pz[i]));
		hash_mix(h, std::bit_cast<uint32_t>(vx[i]));
		hash_mix(h, std::bit_cast<uint32_t>(vy[i]));
		hash_mix(h, std::bit_cast<uint32_t>(vz[i]));
	}
	const SimdDVec3 bp = bodies.positions()[slot] - SpacePos::origin();
	hash_mix(h, std::bit_cast<uint64_t>(bp.x()));
	hash_mix(h, std::bit_cast<uint64_t>(bp.y()));
	hash_mix(h, std::bit_cast<uint64_t>(bp.z()));
	hash_mix(h, std::bit_cast<uint64_t>(bodies.rotations()[slot].w()));
	out.state_hash = h;
	return out;
}

} // namespace

TEST_SUITE("Track3_SoftTriangleMesh") {

TEST_CASE("TriangleMesh_PackedActiveEdgesAndPseudonormals") {
	// Flat quad (coplanar interior diagonal = (0,0), outer boundary = (1,1) + bit 6).
	const SimdVec3 flat_v[4] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}};
	const IndexedTriangle flat_t[2] = {{0u, 1u, 2u}, {0u, 2u, 3u}};
	const auto flat = TriangleMesh::build(flat_v, flat_t);
	REQUIRE(flat.ok());
	REQUIRE(sizeof(IndexedTriangle) == 20u); // zero struct bloat (3*4 + 4 + 1 + 3 pad)
	const auto fp = flat.value().packed_active_edges();
	// Diagonal is edge 2 on tri 0 and edge 0 on tri 1 => both front & back cleared!
	CHECK(((fp[0] & kActiveEdgeFrontMask) == 0b011u));
	CHECK((((fp[0] & kActiveEdgeBackMask) >> kActiveEdgeBackShift) == 0b011u));
	CHECK(((fp[0] & kActiveEdgeBoundaryBit) != 0u));
	CHECK(((fp[1] & kActiveEdgeFrontMask) == 0b110u));
	CHECK((((fp[1] & kActiveEdgeBackMask) >> kActiveEdgeBackShift) == 0b110u));
	CHECK(((fp[1] & kActiveEdgeBoundaryBit) != 0u));
	for (uint32_t v = 0u; v < flat.value().vertex_count(); ++v) {
		CHECK(flat.value().vertex_pseudonormals()[v].is_close(SimdVec3::unit_y(), 1.0e-5f));
	}

	// Concave 90-degree valley => shared edge (0,1) is (front=0, back=1).
	const SimdVec3 val_v[4] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
	const IndexedTriangle val_t[2] = {{0u, 1u, 2u}, {1u, 0u, 3u}};
	const auto val = TriangleMesh::build(val_v, val_t);
	REQUIRE(val.ok());
	CHECK((val.value().packed_active_edges()[0] & 0x01u) == 0u);
	CHECK((val.value().packed_active_edges()[0] & (1u << kActiveEdgeBackShift)) != 0u);
	CHECK((val.value().edge_pseudonormals()[0] - SimdVec3(1.0f, 1.0f, 0.0f).normalized()).length() < 1.0e-5f);

	// Convex 90-degree ridge => shared edge (0,1) is (front=1, back=0).
	const SimdVec3 rdg_v[4] = {{0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
	const IndexedTriangle rdg_t[2] = {{0u, 1u, 2u}, {1u, 0u, 3u}};
	const auto rdg = TriangleMesh::build(rdg_v, rdg_t);
	REQUIRE(rdg.ok());
	CHECK((rdg.value().packed_active_edges()[0] & 0x01u) != 0u);
	CHECK((rdg.value().packed_active_edges()[0] & (1u << kActiveEdgeBackShift)) == 0u);
}

TEST_CASE("SoftVsTriangleMesh_FlatDeckAndConcaveCraterDrapeAndDrag") {
	auto run_drape = [](const TriangleMesh &mesh, bool is_crater) {
		constexpr uint32_t kW = 32u, kH = 32u, kNV = kW * kH;
		constexpr float kSpacing = 0.08f, kMass = 0.05f, kDt = 1.0f / 60.0f;
		constexpr uint32_t kSubsteps = 4u;
		constexpr float kDtSub = kDt / static_cast<float>(kSubsteps);
		constexpr float kDragSpeed = 2.0f;
		const float half = 0.5f * static_cast<float>(kW - 1u) * kSpacing;

		ClothGridDesc cd{};
		cd.width = kW; cd.height = kH; cd.spacing = kSpacing;
		cd.top_left = SimdVec3(-half, is_crater ? 0.25f : 0.30f, -half);
		cd.vertex_mass = kMass; cd.stretch_compliance = 0.0f; cd.bend_compliance = 1.0e-4f;
		cd.pin_top_corners = false; cd.add_shear_edges = true; cd.add_dihedral_bends = true; cd.horizontal_xz = true;
		SoftBodySim cloth;
		REQUIRE(cloth.build_cloth_grid(cd).ok());
		SoftBodyConfig scfg{}; scfg.substeps = 1u; scfg.iterations = 4u; scfg.linear_damping = 0.08f;
		cloth.set_config(scfg);
		const SoftStepParams sp{kDtSub, SimdVec3(0.0f, -9.80665f, 0.0f)};

		SoftTriangleMeshConfig tm_cfg{};
		tm_cfg.contact_thickness = 0.05f;
		tm_cfg.stiffness = 0.90f;
		tm_cfg.friction = 0.25f;
		tm_cfg.use_swept_ccd = false; // pure discrete drape/drag smooth pseudonormal path
		tm_cfg.smooth_pseudonormals = true;
		tm_cfg.use_virtual_midpoints = false;

		uint32_t max_bvh_q = 0u;
		bool saw_binned = false;
		for (uint32_t f = 0u; f < 180u; ++f) {
			for (uint32_t s = 0u; s < kSubsteps; ++s) {
				REQUIRE(cloth.step(sp).ok());
				const SoftTriangleMeshStats st = resolve_soft_vs_triangle_mesh(
					cloth, mesh, RigidPose64{}, RigidPose64{}, SimdDVec3::zero(), SimdDVec3::zero(),
					MeshChildAffine::identity(), nullptr, BodyHandle::invalid(), boil::kInvalidIndex, tm_cfg, kDtSub);
				max_bvh_q = std::max(max_bvh_q, st.bvh_queries);
				saw_binned = saw_binned || st.used_spatial_bins;
			}
		}

		double settle_ke = 0.0, max_pen = 0.0;
		{
			const auto px = cloth.pos_x(), py = cloth.pos_y(), pz = cloth.pos_z();
			const auto vx = cloth.vel_x(), vy = cloth.vel_y(), vz = cloth.vel_z();
			for (uint32_t i = 0u; i < kNV; ++i) {
				const double v2 = static_cast<double>(vx[i]) * vx[i] + static_cast<double>(vy[i]) * vy[i] + static_cast<double>(vz[i]) * vz[i];
				settle_ke += 0.5 * kMass * v2;
				const auto cp = mesh.closest_point(SimdVec3(px[i], py[i], pz[i]), 0.25f);
				if (!cp.sub_shape.is_empty()) {
					const float sd = SimdVec3::dot(SimdVec3(px[i], py[i], pz[i]) - cp.point, mesh.triangle_normal(static_cast<uint32_t>(cp.sub_shape.bits)));
					if (sd < 0.0f) max_pen = std::max(max_pen, static_cast<double>(-sd));
				}
			}
		}

		if (is_crater) {
			auto px = cloth.pos_x_mut(), py = cloth.pos_y_mut(), pz = cloth.pos_z_mut();
			auto vx = cloth.vel_x_mut(), vy = cloth.vel_y_mut(), vz = cloth.vel_z_mut();
			for (uint32_t i = 0u; i < kNV; ++i) {
				px[i] -= 0.70f;
				py[i] = std::max(py[i], crater_height_at(px[i], pz[i], 0.8f) + 0.06f);
				vx[i] = kDragSpeed; vy[i] = 0.0f; vz[i] = 0.0f;
			}
			REQUIRE(cloth.prepare_cpu_step().ok());
		}
		for (uint32_t y = 0u; y < kH; ++y) cloth.set_vertex_inv_mass(y * kW + (kW - 1u), 0.0f);
		{
			auto vx = cloth.vel_x_mut();
			for (uint32_t i = 0u; i < kNV; ++i) vx[i] = kDragSpeed;
			REQUIRE(cloth.prepare_cpu_step().ok());
		}

		double vy_sq_sum = 0.0;
		uint64_t vy_cnt = 0u;
		uint32_t flat_snags = 0u;
		double vy_max = 0.0; uint32_t vy_max_v = 0u, vy_max_f = 0u;
		for (uint32_t f = 0u; f < 90u; ++f) {
			for (uint32_t s = 0u; s < kSubsteps; ++s) {
				{
					auto px = cloth.pos_x_mut(), py = cloth.pos_y_mut(), pz = cloth.pos_z_mut(), vx = cloth.vel_x_mut();
					for (uint32_t y = 0u; y < kH; ++y) {
						const uint32_t li = y * kW + (kW - 1u);
						px[li] += kDragSpeed * kDtSub;
						const float min_y = is_crater ? (crater_height_at(px[li], pz[li], 0.8f) + 0.06f) : 0.05f;
						if (py[li] < min_y) py[li] = min_y;
						vx[li] = kDragSpeed;
					}
				}
				REQUIRE(cloth.step(sp).ok());
				(void)resolve_soft_vs_triangle_mesh(
					cloth, mesh, RigidPose64{}, RigidPose64{}, SimdDVec3::zero(), SimdDVec3::zero(),
					MeshChildAffine::identity(), nullptr, BodyHandle::invalid(), boil::kInvalidIndex, tm_cfg, kDtSub);
				if (f >= 8u) {
					const auto vy = cloth.vel_y(), vx = cloth.vel_x(), inv_m = cloth.inv_masses();
					for (uint32_t i = 0u; i < kNV; ++i) {
						if (inv_m[i] <= 0.0f) continue;
						vy_sq_sum += static_cast<double>(vy[i]) * vy[i];
						++vy_cnt;
						if (std::abs(vy[i]) > vy_max) { vy_max = std::abs(vy[i]); vy_max_v = i; vy_max_f = f; }
						if (!is_crater && std::abs(vy[i]) > 0.25f && vx[i] < 1.0f) ++flat_snags;
					}
				}
			}
		}

		const double rms_vy = (vy_cnt > 0u) ? std::sqrt(vy_sq_sum / static_cast<double>(vy_cnt)) : 0.0;
		std::printf("[Track3 Drape] is_crater=%d max_bvh_q=%u binned=%d settle_ke=%.6f max_pen=%.6f rms_vy=%.6f max_vy=%.6f(f=%u,v=%u) snags=%u\n",
		            is_crater ? 1 : 0, max_bvh_q, saw_binned ? 1 : 0, settle_ke, max_pen, rms_vy, vy_max, vy_max_f, vy_max_v, flat_snags);
		CHECK(max_bvh_q == 1u);
		CHECK(saw_binned);
		CHECK(max_pen <= 1.0e-4);
		CHECK(settle_ke < 1.0e-3);
		if (!is_crater) {
			CHECK(rms_vy < 1.0e-3);
			CHECK(flat_snags == 0u);
		}
	};

	run_drape(build_flat_deck(25u, 20u, 5.0f, 4.0f), false);
	run_drape(build_concave_crater(), true);
}

TEST_CASE("SoftVsTriangleMesh_BulkheadSweptCCD_ZeroTunneling_AndDeterminism") {
	const BulkheadMeta bm{};
	const TriangleMesh bulkhead = build_bulkhead(bm);
	const float speeds[4] = {5.0f, 15.0f, 40.0f, 100.0f};
	const BulkheadMode modes[5] = {
		BulkheadMode::Static,
		BulkheadMode::Kinematic,
		BulkheadMode::KinematicFastSpin,
		BulkheadMode::Dynamic25kg,
		BulkheadMode::Dynamic4kg,
	};

	for (BulkheadMode mode : modes) {
		for (float speed : speeds) {
			if (mode == BulkheadMode::KinematicFastSpin && speed < 40.0f) continue;
			const BulkheadResult r0 = run_bulkhead_case(bulkhead, bm, mode, speed);
			const BulkheadResult r1 = run_bulkhead_case(bulkhead, bm, mode, speed);
			std::printf("[Track3 Bulkhead] mode=%u v=%.0f tunneled=%u inv=%u pen=%.5f mom_err=%.2e w=%.3f/%.3f accd=%u det=%d\n",
			            static_cast<unsigned>(mode), speed, r0.tunneled, r0.backside_inv, r0.max_unres_pen,
			            r0.max_mom_rel_err, r0.max_omega, r0.omega_bound, r0.accd_triggers,
			            (r0.state_hash == r1.state_hash) ? 1 : 0);
			CHECK(r0.tunneled == 0u);
			CHECK(r0.backside_inv == 0u);
			CHECK(r0.max_unres_pen <= 0.002);
			CHECK(r0.state_hash == r1.state_hash); // Bit-exact determinism across runs
			if (mode == BulkheadMode::Dynamic25kg || mode == BulkheadMode::Dynamic4kg) {
				CHECK(r0.max_mom_rel_err < 1.0e-4);
				CHECK(r0.max_omega < 2.0 * r0.omega_bound + 1.0e-3);
			}
			if (mode == BulkheadMode::KinematicFastSpin && speed >= 100.0f) {
				CHECK(r0.accd_triggers > 0u);
			}
		}
	}
}

TEST_CASE("SoftVsTriangleMesh_DecoratorsAndCompoundWrapperDispatch") {
	const TriangleMesh deck = build_flat_deck(10u, 10u, 2.0f, 2.0f);
	ShapeStore shapes;
	const auto base_res = shapes.add_triangle_mesh(TriangleMesh::build(deck.vertices(), deck.triangles()).value());
	REQUIRE(base_res.ok());
	const ShapeHandle mesh_h = base_res.value();

	// Scaled + Transformed + OffsetCom chain
	DecoratorDesc sdesc{}; sdesc.child = mesh_h; sdesc.scale = SimdVec3(1.5f, 1.0f, 1.5f);
	const ShapeHandle scaled_h = shapes.add_decorator(ShapeKind::Scaled, sdesc).value();
	DecoratorDesc tdesc{}; tdesc.child = scaled_h; tdesc.translation = SimdVec3(0.0f, 0.25f, 0.0f);
	const ShapeHandle xform_h = shapes.add_decorator(ShapeKind::Transformed, tdesc).value();
	DecoratorDesc odesc{}; odesc.child = xform_h; odesc.com_offset = SimdVec3(0.0f, 0.25f, 0.0f);
	const ShapeHandle offset_h = shapes.add_decorator(ShapeKind::OffsetCom, odesc).value();
	CHECK(boil::soft::shape_contains_triangle_mesh(shapes, offset_h));

	// Mixed Compound containing both a Convex Box and a TriangleMesh child.
	const ShapeHandle box_h = shapes.add_primitive(ConvexPrimitive::make_box(SimdVec3(0.4f, 0.4f, 0.4f), 0.0f)).value();
	CompoundChild children[2]{};
	children[0].shape = mesh_h;
	children[0].pos = SimdVec3::zero();
	children[0].child_bounds = shapes.find(mesh_h)->local_bounds;
	children[1].shape = box_h;
	children[1].pos = SimdVec3(2.2f, 0.4f, 0.0f);
	children[1].child_bounds = boil::geom::transform_bounds(shapes.find(box_h)->local_bounds, children[1].pos, SimdQuat::identity());
	const ShapeHandle comp_h = shapes.add_compound(CompoundLayout::build(children).value()).value();
	CHECK(boil::soft::shape_contains_triangle_mesh(shapes, comp_h));

	auto test_body = [&](ShapeHandle sh, float expected_min_y) {
		BodyStore bodies;
		BodyCreateDesc bd{}; bd.motion_type = MotionType::Static; bd.shape = sh; bd.position = SpacePos::origin();
		const BodyHandle bh = bodies.create(bd).value();
		const uint32_t slot = bodies.slot_of(bh);
		const boil::spatial::SpaceBounds wb = boil::spatial::SpaceBounds::from_center_extents(
			SpacePos::origin(), SimdDVec3(6.0, 2.0, 6.0));
		bodies.world_bounds()[slot] = boil::AABB64{{-6.0, -2.0, -6.0}, {6.0, 2.0, 6.0}};
		SpaceBroadphase bp;
		bp.update_body(slot, wb, true, 0u, ~0ull, false, false, bh.index, 0u);
		bp.optimize();

		SoftBodySim cloth;
		ClothGridDesc cd{}; cd.width = 6u; cd.height = 6u; cd.spacing = 0.25f;
		cd.top_left = SimdVec3(-0.6f, 0.15f, -0.6f); cd.vertex_mass = 0.1f;
		cd.pin_top_corners = false; cd.horizontal_xz = true;
		REQUIRE(cloth.build_cloth_grid(cd).ok());
		cloth.set_all_dynamic_velocity(SimdVec3(0.0f, -15.0f, 0.0f));
		REQUIRE(cloth.step(SoftStepParams{1.0f / 60.0f, SimdVec3::zero()}).ok());

		SoftRigidCollisionConfig rcfg{}; rcfg.contact_thickness = 0.05f;
		const SoftCollisionStats cs = resolve_soft_body_rigid_collisions(cloth, bodies, shapes, bp, rcfg, 1.0f / 60.0f);
		CHECK(cs.contact_pairs > 0u);
		const auto py = cloth.pos_y();
		for (uint32_t i = 0u; i < cloth.vertex_count(); ++i) {
			CHECK(py[i] >= expected_min_y - 1.0e-3f);
		}
	};

	test_body(offset_h, 0.05f); // y=0 + t=0.25 - com=0.25 + thickness=0.05
	test_body(comp_h, 0.05f);
}

TEST_CASE("BonusBug11_SoftBodyGpuReadbackUpdatesPrevAndStepStart") {
#ifdef BOIL_TEST_METALLIB_PATH
	auto rt_res = MetalRuntime::create();
	if (!rt_res.ok() || rt_res.value() == nullptr) {
		return;
	}
	MetalRuntime *metal_ptr = rt_res.value();
	if (!metal_ptr->load_library_from_file(BOIL_TEST_METALLIB_PATH).ok()) {
		MetalRuntime::destroy(metal_ptr);
		return;
	}
	MetalRuntime &metal = *metal_ptr;
	SoftBodySim cloth;
	ClothGridDesc cd{};
	cd.width = 32u; cd.height = 32u; // 1024 vertices => triggers Metal 4 GPU path
	cd.spacing = 0.05f; cd.top_left = SimdVec3(-0.75f, 2.0f, -0.75f);
	cd.vertex_mass = 0.05f; cd.pin_top_corners = false; cd.horizontal_xz = true;
	REQUIRE(cloth.build_cloth_grid(cd).ok());
	SoftBodyConfig cfg{}; cfg.gpu_vertex_threshold = 1024u; cfg.substeps = 1u; cfg.iterations = 2u; cfg.linear_damping = 0.0f;
	cloth.set_config(cfg);

	const SoftStepParams sp{1.0f / 60.0f, SimdVec3(0.0f, -9.80665f, 0.0f)};
	REQUIRE(cloth.step(sp, nullptr, &metal).ok());
	REQUIRE(cloth.last_used_gpu());
	const float y_after_1 = cloth.pos_y()[0];
	const float prev_after_1 = cloth.prev_y()[0];
	const float start_after_1 = cloth.step_start_y()[0];
	CHECK(start_after_1 == doctest::Approx(2.0f).epsilon(1.0e-5f));
	CHECK(prev_after_1 == doctest::Approx(2.0f).epsilon(1.0e-5f));
	CHECK(y_after_1 < 2.0f);

	REQUIRE(cloth.step(sp, nullptr, &metal).ok());
	REQUIRE(cloth.last_used_gpu());
	const float y_after_2 = cloth.pos_y()[0];
	const float prev_after_2 = cloth.prev_y()[0];
	const float start_after_2 = cloth.step_start_y()[0];
	CHECK(start_after_2 == doctest::Approx(y_after_1).epsilon(1.0e-5f));
	CHECK(prev_after_2 == doctest::Approx(y_after_1).epsilon(1.0e-5f));
	CHECK(y_after_2 < y_after_1);
	CHECK(prev_after_2 != prev_after_1);
	cloth.detach_metal();
	MetalRuntime::destroy(metal_ptr);
#endif
}

TEST_CASE("BonusBug12_SphericalTerrainCubeSeamAndCornerBitExact") {
	SphericalHeightField field;
	SphericalTerrainConfig cfg{};
	cfg.base_radius_m = 100.0;
	cfg.max_relief_m = 20.0f;
	cfg.face_resolution = 17u;
	REQUIRE(field.init(cfg).ok());

	// Carve directly across a cube-face seam (+X, +Y) and a cube corner (+X, +Y, +Z), plus near-corner sub-cell.
	const auto r_seam = field.carve_crater(SimdDVec3(1.0, 1.0, 0.0).normalized(), 25.0, 6.0, 0.3, 0.1);
	CHECK(r_seam.modified_vertices > 0u);
	const auto r_corner = field.carve_crater(SimdDVec3(1.0, 1.0, 1.0).normalized(), 30.0, 8.0, 0.3, 0.1);
	CHECK(r_corner.modified_vertices > 0u);
	const auto r_sub = field.carve_crater(SimdDVec3(1.0, 1.0, 0.999999).normalized(), 0.2, 1.5, 0.0, 0.0);
	CHECK(r_sub.modified_vertices > 0u);

	const uint32_t res = cfg.face_resolution;
	const uint32_t r = res - 1u;
	auto check_eq = [&](uint32_t f0, uint32_t x0, uint32_t y0, uint32_t f1, uint32_t x1, uint32_t y1) {
		const float e0 = field.face_vertex_elevation(f0, x0, y0);
		const float e1 = field.face_vertex_elevation(f1, x1, y1);
		CHECK(std::bit_cast<uint32_t>(e0) == std::bit_cast<uint32_t>(e1));
	};

	// Verify corner (+X, +Y, +Z) was actually carved and is bit-identical across all 3 faces.
	CHECK(field.face_vertex_elevation(0u, 0u, r) < -5.0f);
	// All 8 cube corners (3 faces each).
	struct CRef { uint32_t f, x, y; };
	const CRef corners[8][3] = {
		{{0u, 0u, r}, {2u, r, 0u}, {4u, r, r}},
		{{0u, r, r}, {2u, r, r}, {5u, 0u, r}},
		{{0u, 0u, 0u}, {3u, r, r}, {4u, r, 0u}},
		{{0u, r, 0u}, {3u, r, 0u}, {5u, 0u, 0u}},
		{{1u, r, r}, {2u, 0u, 0u}, {4u, 0u, r}},
		{{1u, 0u, r}, {2u, 0u, r}, {5u, r, r}},
		{{1u, r, 0u}, {3u, 0u, r}, {4u, 0u, 0u}},
		{{1u, 0u, 0u}, {3u, 0u, 0u}, {5u, r, 0u}},
	};
	for (const auto &c : corners) {
		check_eq(c[0].f, c[0].x, c[0].y, c[1].f, c[1].x, c[1].y);
		check_eq(c[0].f, c[0].x, c[0].y, c[2].f, c[2].x, c[2].y);
	}
	// All 12 cube edges (2 faces each).
	for (uint32_t i = 1u; i < r; ++i) {
		const uint32_t ri = r - i;
		check_eq(0u, i, r, 2u, r, i);
		check_eq(0u, i, 0u, 3u, r, ri);
		check_eq(0u, 0u, i, 4u, r, i);
		check_eq(0u, r, i, 5u, 0u, i);
		check_eq(1u, i, r, 2u, 0u, ri);
		check_eq(1u, i, 0u, 3u, 0u, i);
		check_eq(1u, r, i, 4u, 0u, i);
		check_eq(1u, 0u, i, 5u, r, i);
		check_eq(2u, i, 0u, 4u, i, r);
		check_eq(2u, i, r, 5u, ri, r);
		check_eq(3u, i, r, 4u, i, 0u);
		check_eq(3u, i, 0u, 5u, ri, 0u);
	}
}

} // namespace boil_test

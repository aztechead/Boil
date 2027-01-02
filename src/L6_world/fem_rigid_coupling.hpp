// Boil Physics Engine — Layer 6 Exact Two-Way Convex Rigid <-> Tetrahedral FEM Coupling
// SPDX-License-Identifier: MIT

#pragma once

#include "L2_geometry/bvh4.hpp"
#include "L6_world/world_impl.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace boil::world {

/// Locked empirical solver & narrowphase parameters (Proto D, M5 Max).
struct FemRigidCouplingConfig {
	uint32_t pgs_iters = 12u;
	uint32_t ngs_iters = 3u;
	double ngs_beta = 0.50;
	double slop = 5.0e-4;
	double fem_ngs_h_min_clamp = 0.15;
	double ee_min_sin_dihedral = 0.42261826174069945;  // sin(25 deg)
	double ipc_mollifier_eps_x = 0.007596123493895971; // sin^2(5 deg)
	double rest_vel_threshold = 0.25;
	bool enable_pass3_ee = true;
};

struct FemSurfTriInfo {
	uint32_t v0 = 0u, v1 = 0u, v2 = 0u;
	uint32_t tet_idx = 0u;
	math::SimdDVec3 n_face = math::SimdDVec3::unit_y();
};

struct FemSurfEdgeInfo {
	uint32_t u = 0u, v = 0u;
	uint32_t tri0 = 0u, tri1 = 0u;
	uint32_t opp0 = 0u, opp1 = 0u;
	math::SimdDVec3 n_edge = math::SimdDVec3::unit_y();
	bool is_convex_sharp = false;
};

/// Self-contained FEM exterior surface cache with lazy Baerentzen-Aanaes vertex pseudonormals,
/// CSR 1-ring tet/tri adjacency (zero tet-BVH refit), sharp-edge list, and refit-on-overlap BVH4.
struct FemSurfaceCache {
	std::vector<FemSurfTriInfo> tris;
	std::vector<FemSurfEdgeInfo> edges;
	std::vector<std::array<uint32_t, 3>> tri_edges;
	std::vector<uint32_t> sharp_edges;
	std::vector<uint32_t> surf_verts;
	std::vector<int32_t> vert_to_surf;
	std::vector<uint32_t> vert_tri_off;
	std::vector<uint32_t> vert_tris;
	std::vector<math::SimdDVec3> vert_pn;
	std::vector<uint32_t> vert_pn_gen;
	uint32_t vert_pn_stamp = 0u;
	std::vector<uint32_t> vert_tet_off;
	std::vector<uint32_t> vert_tets;
	std::vector<double> vert_h_min;
	std::vector<double> fem_mass;
	std::vector<double> fem_inv_mass;
	std::vector<geom::LocalBounds> tri_bounds;
	geom::Bvh4Tree bvh;
	float min_tet_h = 0.0f;
	uint64_t topology_rev = 0u;
	uint32_t vert_count = 0u;
	uint32_t tet_count = 0u;
	uint32_t surf_tri_count = 0u;
	uint32_t sig_v0[4] = {};
	uint32_t sig_v1[4] = {};

	[[nodiscard]] bool matches_topology(const soft::FemSolidSim &fem) const noexcept;
	void build_topology(const soft::FemSolidSim &fem) noexcept;
	void update_geometry(const soft::FemSolidSim &fem, double min_sin_dihedral, bool force_build) noexcept;
	[[nodiscard]] math::SimdDVec3 vertex_pseudonormal(const soft::FemSolidSim &fem, uint32_t v) noexcept;
	[[nodiscard]] bool is_point_inside_tet_mesh(
		const soft::FemSolidSim &fem, math::SimdDVec3 p, uint32_t hint_tri, double tol = 1.0e-4) const noexcept;
	[[nodiscard]] bool query_closest_surface(
		const soft::FemSolidSim &fem, math::SimdDVec3 p, float max_dist,
		uint32_t &out_tri, math::SimdDVec3 &out_q, double out_b[3],
		math::SimdDVec3 &out_pn, double &out_dist) noexcept;
};

/// FP64 rigid body proxy expressed in the coupled FEM solid's origin-local frame.
struct FemRigidBodyState {
	uint32_t slot = kInvalidIndex;
	ShapeHandle shape = ShapeHandle::invalid();
	math::SimdDVec3 pos = math::SimdDVec3::zero();
	math::DQuat rot = math::DQuat::identity();
	math::SimdDVec3 lin_vel = math::SimdDVec3::zero();
	math::SimdDVec3 ang_vel = math::SimdDVec3::zero();
	double inv_mass = 0.0;
	math::SimdDVec3 inv_inertia_diag = math::SimdDVec3::zero();
	math::DQuat inertia_rot = math::DQuat::identity();
	double friction = 0.45;
	double restitution = 0.0;
	uint8_t dof_mask = matter::kDofAll;
	bool is_dynamic = false;
	bool has_dyn_lin = false;
	bool has_dyn_ang = false;
	bool has_rotor = false;
	bool was_active = false;
	bool can_rewind = false;
	bool changed_vel = false;
	bool changed_pos = false;
	math::SimdDVec3 init_lin_vel = math::SimdDVec3::zero();
	math::SimdDVec3 init_pos = math::SimdDVec3::zero();
	math::DQuat init_rot = math::DQuat::identity();
	geom::LocalBounds local_bounds = geom::LocalBounds::empty();

	[[nodiscard]] math::DQuat eff_inertia_rot() const noexcept {
		return (rot * inertia_rot).normalized_or_identity();
	}
	[[nodiscard]] math::SimdDVec3 mask_lin(math::SimdDVec3 v) const noexcept {
		return math::SimdDVec3(
			(dof_mask & matter::kDofTx) ? v.x() : 0.0,
			(dof_mask & matter::kDofTy) ? v.y() : 0.0,
			(dof_mask & matter::kDofTz) ? v.z() : 0.0);
	}
	[[nodiscard]] math::SimdDVec3 mask_ang(math::SimdDVec3 v) const noexcept {
		return math::SimdDVec3(
			(dof_mask & matter::kDofRx) ? v.x() : 0.0,
			(dof_mask & matter::kDofRy) ? v.y() : 0.0,
			(dof_mask & matter::kDofRz) ? v.z() : 0.0);
	}
	[[nodiscard]] math::SimdDVec3 apply_world_inv_inertia(math::SimdDVec3 v) const noexcept;
	[[nodiscard]] math::SimdDVec3 world_angular_momentum_spin() const noexcept;
	[[nodiscard]] geom::LocalBounds world_bounds() const noexcept;
};

struct FemRigidContact {
	uint32_t body_idx = 0u;
	uint8_t pass = 0u;
	uint32_t feat_key = 0u;
	uint32_t fem_v[3] = {0u, 0u, 0u};
	double b[3] = {0.0, 0.0, 0.0};
	math::SimdDVec3 q_f = math::SimdDVec3::zero();
	math::SimdDVec3 n = math::SimdDVec3::unit_y(); // FEM -> Rigid
	math::SimdDVec3 t1 = math::SimdDVec3::unit_x();
	math::SimdDVec3 t2 = math::SimdDVec3::unit_z();
	double pen = 0.0;
	double mollifier = 1.0;
	double j_n = 0.0, j_t1 = 0.0, j_t2 = 0.0;
	double bias_n = 0.0;
};

struct FemSolveDiagnostics {
	double isolated_dp_rel_f64 = 0.0;
	double isolated_dl_rel_f64 = 0.0;
	uint32_t pass1 = 0u;
	uint32_t pass2 = 0u;
	uint32_t pass3 = 0u;
	uint32_t total_contacts = 0u;
};

/// Generates deduplicated, canonically sorted 3-pass contacts between a FEM solid and rigid proxies.
void generate_fem_rigid_contacts(
	const soft::FemSolidSim &fem,
	FemSurfaceCache &cache,
	const geom::ShapeStore &shapes,
	std::span<const FemRigidBodyState> bodies,
	const FemRigidCouplingConfig &cfg,
	std::vector<FemRigidContact> &out_contacts,
	FemSolveDiagnostics *out_diag = nullptr) noexcept;

/// Solves coupled contacts via Symmetric PGS (FP64 velocity shadow, shared lever arm, 2x2 Coulomb disk)
/// followed by clamped decoupled NGS Split Impulse position projection.
void resolve_fem_rigid_contacts(
	soft::FemSolidSim &fem,
	const FemSurfaceCache &cache,
	std::span<FemRigidBodyState> bodies,
	std::vector<FemRigidContact> &contacts,
	const FemRigidCouplingConfig &cfg,
	FemSolveDiagnostics *out_diag = nullptr) noexcept;

/// Steps all FEM solids in `core` with zero-overhead isolated fast path and interleaved
/// exact two-way convex-vs-FEM coupling whenever rigid bodies overlap a FEM solid's bounds.
void step_and_couple_fem_solids(WorldCore &core, float dt_sub_f) noexcept;

/// Releases the per-world FEM surface cache owned by `WorldCore`.
void destroy_fem_surface_cache(FemSurfaceCacheStore *&store) noexcept;

} // namespace boil::world

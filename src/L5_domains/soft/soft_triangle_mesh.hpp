// Boil Physics Engine — Layer 5 Soft-Body vs. TriangleMesh Thin-Shell Swept CCD
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L2_geometry/triangle_mesh.hpp"
#include "L3_matter/body_store.hpp"
#include "L5_domains/soft/soft_body.hpp"

#include <boil/platform.hpp>

#include <cstdint>

namespace boil::soft {

/// Locked Proto C empirical parameters for soft-body vs. TriangleMesh collision & thin-shell CCD.
struct SoftTriangleMeshConfig {
	float contact_thickness = 0.03f;         // surface offset thickness (m)
	float stiffness = 0.90f;                 // positional projection relaxation (static/kinematic)
	float friction = 0.35f;                  // Coulomb friction coefficient in [0, 1]
	uint32_t bin_threshold = 64u;            // Proto C locked T_bin = 64 (NEON4 flat <= 64, 2D CSR > 64)
	float accd_curved_pad_threshold = 0.005f;// Proto C locked ACCD trigger (m)
	float max_subsweep_dtheta_rad = 0.15f;   // Proto C locked sub-sweep interval (~8.6 deg/step)
	uint32_t accd_max_iters = 48u;           // ACCD iteration cap before exact chord fallback
	uint32_t jacobi_iterations = 8u;         // Scaled Symmetric Jacobi iterations for dynamic 2-way feedback
	float jacobi_pos_relax = 0.90f;          // Jacobi positional relaxation factor
	uint32_t corner_clamp_passes = 3u;       // 3-pass local multi-plane concave-corner clamp
	bool use_swept_ccd = true;               // relative-frame swept segment-triangle CCD
	bool use_accd = true;                    // additive CCD guard for rotating meshes
	bool smooth_pseudonormals = true;        // barycentric vertex-PN interpolation on smooth interior faces
	bool use_virtual_midpoints = false;      // Proto C locked DEFAULT OFF (opt-in only)
};

struct RigidPose64 {
	matter::SpacePos pos = matter::SpacePos::origin();
	math::DQuat rot = math::DQuat::identity();
};

/// Child-mesh-to-body affine transform (for Scaled, Transformed, OffsetCom, Compound wrappers).
struct MeshChildAffine {
	math::SimdVec3 c0 = math::SimdVec3::unit_x();
	math::SimdVec3 c1 = math::SimdVec3::unit_y();
	math::SimdVec3 c2 = math::SimdVec3::unit_z();
	math::SimdVec3 t = math::SimdVec3::zero();

	[[nodiscard]] static MeshChildAffine identity() noexcept { return MeshChildAffine{}; }
	[[nodiscard]] static MeshChildAffine from_trs(
		math::SimdVec3 pos, math::SimdQuat rot, math::SimdVec3 scale) noexcept {
		const math::SimdMat44 r = math::SimdMat44::from_quat(rot);
		return MeshChildAffine{
			math::SimdVec3(r.c[0]) * scale.x(),
			math::SimdVec3(r.c[1]) * scale.y(),
			math::SimdVec3(r.c[2]) * scale.z(),
			pos};
	}
	[[nodiscard]] math::SimdVec3 apply_point(math::SimdVec3 v) const noexcept {
		return c0 * v.x() + c1 * v.y() + c2 * v.z() + t;
	}
	[[nodiscard]] math::SimdVec3 apply_dir(math::SimdVec3 v) const noexcept {
		return c0 * v.x() + c1 * v.y() + c2 * v.z();
	}
	[[nodiscard]] MeshChildAffine compose(const MeshChildAffine &child) const noexcept {
		return MeshChildAffine{
			apply_dir(child.c0), apply_dir(child.c1), apply_dir(child.c2), apply_point(child.t)};
	}
	[[nodiscard]] bool invert(
		MeshChildAffine &out_inv, float &out_min_scale, float &out_max_scale, float &out_det_sign) const noexcept;
	[[nodiscard]] math::SimdVec3 transform_normal_from_inv(
		const MeshChildAffine &inv, float det_sign, math::SimdVec3 n_loc) const noexcept;
};

struct SoftTriangleMeshStats {
	uint32_t contact_pairs = 0u;
	uint32_t bvh_queries = 0u;
	uint32_t strip_tris = 0u;
	uint32_t accd_triggers = 0u;
	float max_penetration = 0.0f;
	bool used_spatial_bins = false;
	bool modified_soft = false;
	bool modified_body = false;
};

/// Returns true if `shape` is a TriangleMesh or a decorator/compound containing >= 1 TriangleMesh.
[[nodiscard]] BOIL_EXPORT bool shape_contains_triangle_mesh(
	const geom::ShapeStore &shapes, ShapeHandle shape, uint32_t depth = 0u) noexcept;

/// Direct single-mesh entry point with explicit start/end rigid poses, optional child affine wrapper,
/// and optional dynamic two-way Scaled Symmetric Jacobi coupling back into `bodies`.
[[nodiscard]] BOIL_EXPORT SoftTriangleMeshStats resolve_soft_vs_triangle_mesh(
	SoftBodySim &soft,
	const geom::TriangleMesh &mesh,
	const RigidPose64 &body_pose0,
	const RigidPose64 &body_pose1,
	math::SimdDVec3 body_vel,
	math::SimdDVec3 body_omega,
	const MeshChildAffine &mesh_to_body,
	matter::BodyStore *bodies,
	BodyHandle body_handle,
	uint32_t body_slot,
	const SoftTriangleMeshConfig &cfg = {},
	float dt = 1.0f / 60.0f) noexcept;

/// Recursive shape wrapper entry point handling TriangleMesh, Scaled, Transformed, OffsetCom, and Compound.
/// Reconstructs `body_pose0` from `(pos, rot, lin_vel, ang_vel, dt)` when `prev_pose_override` is null.
[[nodiscard]] BOIL_EXPORT SoftTriangleMeshStats resolve_soft_vs_triangle_mesh_shape(
	SoftBodySim &soft,
	matter::BodyStore &bodies,
	const geom::ShapeStore &shapes,
	uint32_t body_slot,
	ShapeHandle shape,
	const MeshChildAffine &child_to_body,
	const SoftTriangleMeshConfig &cfg,
	float dt,
	const RigidPose64 *prev_pose_override = nullptr,
	uint32_t depth = 0u) noexcept;

namespace trimesh_detail {

enum class TriFeature : uint8_t {
	Interior = 0,
	Edge0 = 1,
	Edge1 = 2,
	Edge2 = 3,
	Vert0 = 4,
	Vert1 = 5,
	Vert2 = 6,
};

struct TriContact {
	bool hit = false;
	uint32_t tri_idx = 0u;
	TriFeature feat = TriFeature::Interior;
	math::SimdVec3 cp = math::SimdVec3::zero();
	math::SimdVec3 normal = math::SimdVec3::unit_y();
	float signed_dist = 1.0e30f;
	float dist = 1.0e30f;
	float side_sign = 1.0f;
};

struct SweptHit {
	bool hit = false;
	float t = 1.0f;
	uint32_t tri_idx = 0u;
	math::SimdVec3 cp_local = math::SimdVec3::zero();
	math::SimdVec3 x_stop_local = math::SimdVec3::zero();
	math::SimdVec3 n_local = math::SimdVec3::unit_z();
	math::SimdVec3 ref_n_local = math::SimdVec3::unit_z();
	float side_sign = 1.0f;
	bool used_accd = false;
};

struct PoseLocal64 {
	math::SimdDVec3 pos = math::SimdDVec3::zero();
	math::DQuat rot = math::DQuat::identity();

	[[nodiscard]] math::SimdVec3 world_to_local_point(math::SimdVec3 p_w) const noexcept {
		return rot.inv_rotate(math::SimdDVec3::from_vec3f(p_w) - pos).to_vec3f();
	}
	[[nodiscard]] math::SimdVec3 local_to_world_point(math::SimdVec3 p_l) const noexcept {
		return (pos + rot.rotate(math::SimdDVec3::from_vec3f(p_l))).to_vec3f();
	}
	[[nodiscard]] math::SimdVec3 local_to_world_dir(math::SimdVec3 d_l) const noexcept {
		return rot.rotate(math::SimdDVec3::from_vec3f(d_l)).to_vec3f();
	}
	[[nodiscard]] math::SimdVec3 mesh_to_world_point(
		const MeshChildAffine &m2b, math::SimdVec3 x_l) const noexcept {
		return local_to_world_point(m2b.apply_point(x_l));
	}
	[[nodiscard]] math::SimdVec3 world_to_mesh_point(
		const MeshChildAffine &b2m, math::SimdVec3 p_w) const noexcept {
		return b2m.apply_point(world_to_local_point(p_w));
	}
	[[nodiscard]] math::SimdVec3 mesh_to_world_dir(
		const MeshChildAffine &m2b, const MeshChildAffine &b2m, float det_sign, math::SimdVec3 n_l) const noexcept {
		return local_to_world_dir(m2b.transform_normal_from_inv(b2m, det_sign, n_l));
	}
	[[nodiscard]] static math::SimdDVec3 delta_rotvec(const math::DQuat &q0, const math::DQuat &q1) noexcept;
	[[nodiscard]] PoseLocal64 interpolate(const PoseLocal64 &end, float t) const noexcept;
};

/// Single-pass L1-resident SoA triangle strip with optional 2D CSR spatial sub-binning (`T_bin = 64`).
struct TriStripSoA {
	core::AlignedBuffer<float, 64> minx, miny, minz;
	core::AlignedBuffer<float, 64> maxx, maxy, maxz;
	core::AlignedBuffer<uint32_t, 64> tri_ids;
	core::AlignedBuffer<uint32_t, 64> sort_scratch;
	uint32_t count = 0u;
	uint32_t padded_count = 0u;

	bool binned = false;
	uint32_t axis_u = 0u;
	uint32_t axis_v = 2u;
	uint32_t grid_res = 8u;
	float origin_u = 0.0f;
	float origin_v = 0.0f;
	float inv_cell_u = 1.0f;
	float inv_cell_v = 1.0f;
	core::AlignedBuffer<uint32_t, 64> cell_counts;
	core::AlignedBuffer<uint32_t, 64> cell_offsets;
	core::AlignedBuffer<uint32_t, 64> cell_tris;
	core::AlignedBuffer<uint32_t, 64> query_stamps;
	uint32_t cur_stamp = 1u;
	float max_r_strip = 0.0f;

	[[nodiscard]] bool build_from_aabb(
		const geom::TriangleMesh &mesh,
		const geom::LocalBounds &box,
		float pad,
		uint32_t bin_threshold) noexcept;
	void build_sub_bins(const geom::LocalBounds &query_bounds, float pad, uint32_t threshold) noexcept;
	[[nodiscard]] uint32_t cell_index_for_point(math::SimdVec3 p) const noexcept;
	void visit_box_unique(
		float bmin_x, float bmin_y, float bmin_z,
		float bmax_x, float bmax_y, float bmax_z,
		core::AlignedBuffer<uint32_t, 64> &out_tri_ids) noexcept;
};

[[nodiscard]] math::SimdVec3 closest_point_on_triangle_e1e2(
	math::SimdVec3 p, math::SimdVec3 a, math::SimdVec3 ab, math::SimdVec3 ac,
	TriFeature &out_feature, float &out_u, float &out_v) noexcept;

[[nodiscard]] math::SimdVec3 eval_pseudonormal(
	const geom::TriangleMesh &mesh, uint32_t ti, TriFeature feat,
	math::SimdVec3 diff, float dist_sq, float side_sign) noexcept;

[[nodiscard]] bool query_strip_discrete(
	const geom::TriangleMesh &mesh, const TriStripSoA &strip, math::SimdVec3 p,
	float thickness, bool smooth_interp, TriContact &out_hit) noexcept;

[[nodiscard]] SweptHit swept_point_vs_strip_ccd(
	const geom::TriangleMesh &mesh,
	TriStripSoA &strip,
	math::SimdVec3 p0_world,
	math::SimdVec3 p1_world,
	const PoseLocal64 &pose0,
	const PoseLocal64 &pose1,
	const MeshChildAffine &mesh_to_body,
	const MeshChildAffine &body_to_mesh,
	float child_max_scale,
	float child_offset_len,
	float dtheta_mag,
	float thickness_local,
	const SoftTriangleMeshConfig &cfg,
	core::AlignedBuffer<uint32_t, 64> &cand_scratch) noexcept;

void resolve_concave_corner_local(
	const geom::TriangleMesh &mesh,
	TriStripSoA &strip,
	math::SimdVec3 &io_x,
	math::SimdVec3 x0_orig,
	math::SimdVec3 ref_n_local,
	float thickness_local,
	uint32_t max_passes,
	core::AlignedBuffer<uint32_t, 64> &cand_scratch) noexcept;

} // namespace trimesh_detail

} // namespace boil::soft

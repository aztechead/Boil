// Boil Physics Engine — Layer 5 Dual-Tier Power-Aware Water Hydrodynamics Solver
// SPDX-License-Identifier: MIT

#include "L5_domains/fluid/water_solver.hpp"
#include "L5_domains/fluid/fluid_added_mass.hpp"
#include "L1_substrate/math_trig.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

namespace boil::fluid {
namespace {

using math::f16_to_f32; using math::f32_to_f16;
using math::SimdDVec3; using math::SimdMat44; using math::SimdQuat; using math::SimdVec3;
constexpr uint32_t kGroupX = 8u, kGroupY = 8u, kGroupZ = 4u, kMaxCouplingDepth = 4u, kMaxClipVerts = 16u;

struct alignas(16) WaterGpuParams {
	uint32_t dim_x = 0u, dim_y = 0u, dim_z = 0u;
	float dt = 0.0f, inv_cell_x = 1.0f, inv_cell_y = 1.0f, inv_cell_z = 1.0f, damping = 1.0f;
	float buoyancy_accel = 0.0f, scale_x = 1.0f, scale_y = 1.0f, scale_z = 1.0f;
};
static_assert(sizeof(WaterGpuParams) == 48u && alignof(WaterGpuParams) == 16u);

[[nodiscard]] inline float fast_exp_neg(float x) noexcept { return 1.0f / (1.0f + x + 0.5f * x * x); }
[[nodiscard]] inline uint32_t voxel_idx(uint32_t x, uint32_t y, uint32_t z, uint32_t dx, uint32_t dy) noexcept { return (z * dy + y) * dx + x; }
[[nodiscard]] inline bool ends_with_metallib(const char *p) noexcept { const std::size_t n = (p != nullptr) ? std::strlen(p) : 0u; return n >= 9u && std::strcmp(p + n - 9u, ".metallib") == 0; }
[[nodiscard]] bool read_file_text(const char *p, std::string &out) noexcept {
	if (p == nullptr || p[0] == '\0') return false;
	std::ifstream f(p); if (!f.is_open()) return false;
	std::ostringstream ss; ss << f.rdbuf(); out = ss.str(); return !out.empty();
}

// Clips a convex polygon against half-space dot(plane_n, p) <= plane_d (submerged side).
uint32_t clip_poly_below_plane(const SimdVec3 *in_v, uint32_t in_n, SimdVec3 plane_n, float plane_d, SimdVec3 *out_v) noexcept {
	if (in_n == 0u) return 0u;
	uint32_t out_n = 0u;
	SimdVec3 prev = in_v[in_n - 1u];
	float prev_sd = SimdVec3::dot(plane_n, prev) - plane_d;
	bool prev_in = prev_sd <= 0.0f;
	for (uint32_t i = 0u; i < in_n; ++i) {
		const SimdVec3 curr = in_v[i];
		const float curr_sd = SimdVec3::dot(plane_n, curr) - plane_d;
		const bool curr_in = curr_sd <= 0.0f;
		if (curr_in != prev_in && out_n < kMaxClipVerts) {
			const float denom = prev_sd - curr_sd;
			out_v[out_n++] = prev + (curr - prev) * ((std::fabs(denom) > 1.0e-12f) ? std::clamp(prev_sd / denom, 0.0f, 1.0f) : 0.0f);
		}
		if (curr_in && out_n < kMaxClipVerts) out_v[out_n++] = curr;
		prev = curr; prev_sd = curr_sd; prev_in = curr_in;
	}
	return out_n;
}
struct SubmersionResult { float volume_sub = 0.0f, volume_total = 0.0f, area_ref = 0.0f, radius_eff = 0.0f; SimdVec3 cob_weighted = SimdVec3::zero(); };
// Exact submerged volume & centroid via Divergence Theorem (`plane_origin` lies on water plane).
void accumulate_clipped_face(const SimdVec3 *poly, uint32_t count, SimdVec3 plane_n, float plane_d, SimdVec3 plane_origin, float &io_vol, SimdVec3 &io_moment) noexcept {
	SimdVec3 clipped[kMaxClipVerts];
	const uint32_t cn = clip_poly_below_plane(poly, count, plane_n, plane_d, clipped);
	if (cn < 3u) return;
	const SimdVec3 a = clipped[0u] - plane_origin;
	for (uint32_t i = 1u; i + 1u < cn; ++i) {
		const float dv = SimdVec3::dot(a, SimdVec3::cross(clipped[i] - plane_origin, clipped[i + 1u] - plane_origin)) * (1.0f / 6.0f);
		io_vol += dv; io_moment += (plane_origin + clipped[0u] + clipped[i] + clipped[i + 1u]) * (0.25f * dv);
	}
}
void eval_box_submersion(const geom::BoxDesc &box, SimdVec3 pos, SimdQuat rot, SimdVec3 scale, SimdVec3 plane_n, float plane_d, SubmersionResult &out) noexcept {
	const SimdVec3 he = box.half_extents * scale.abs();
	const float hx = he.x(), hy = he.y(), hz = he.z();
	if (hx <= 0.0f || hy <= 0.0f || hz <= 0.0f) return;
	const float v_total = 8.0f * hx * hy * hz;
	out.volume_total += v_total; out.area_ref += 4.0f * std::max({hx * hy, hy * hz, hz * hx}); out.radius_eff = std::max(out.radius_eff, std::max(hx, hz));
	const SimdMat44 m = SimdMat44::from_quat(rot);
	const SimdVec3 ax(m.c[0]), ay(m.c[1]), az(m.c[2]);
	const float r_proj = hx * std::fabs(SimdVec3::dot(ax, plane_n)) + hy * std::fabs(SimdVec3::dot(ay, plane_n)) + hz * std::fabs(SimdVec3::dot(az, plane_n));
	const float c_sd = SimdVec3::dot(plane_n, pos) - plane_d;
	if (c_sd >= r_proj) return;
	if (c_sd <= -r_proj) { out.volume_sub += v_total; out.cob_weighted += pos * v_total; return; }
	const SimdVec3 ex = ax * hx, ey = ay * hy, ez = az * hz;
	const SimdVec3 c[8] = {pos - ex - ey - ez, pos + ex - ey - ez, pos + ex + ey - ez, pos - ex + ey - ez, pos - ex - ey + ez, pos + ex - ey + ez, pos + ex + ey + ez, pos - ex + ey + ez};
	static constexpr uint8_t kFaces[6][4] = {{0u, 3u, 2u, 1u}, {4u, 5u, 6u, 7u}, {0u, 1u, 5u, 4u}, {3u, 7u, 6u, 2u}, {0u, 4u, 7u, 3u}, {1u, 2u, 6u, 5u}};
	const SimdVec3 po = pos - plane_n * c_sd;
	float v_sub = 0.0f; SimdVec3 moment = SimdVec3::zero();
	for (uint32_t f = 0u; f < 6u; ++f) {
		const SimdVec3 quad[4] = {c[kFaces[f][0]], c[kFaces[f][1]], c[kFaces[f][2]], c[kFaces[f][3]]};
		accumulate_clipped_face(quad, 4u, plane_n, plane_d, po, v_sub, moment);
	}
	v_sub = std::clamp(v_sub, 0.0f, v_total);
	if (v_sub > 0.0f) { out.volume_sub += v_sub; out.cob_weighted += moment; }
}
void eval_sphere_submersion(float radius, SimdVec3 pos, SimdVec3 plane_n, float plane_d, SubmersionResult &out) noexcept {
	if (radius <= 0.0f) return;
	const float v_total = (4.0f / 3.0f) * units::kPiF * radius * radius * radius;
	out.volume_total += v_total; out.area_ref += units::kPiF * radius * radius; out.radius_eff = std::max(out.radius_eff, radius);
	const float depth_c = plane_d - SimdVec3::dot(plane_n, pos);
	if (depth_c <= -radius) return;
	if (depth_c >= radius) { out.volume_sub += v_total; out.cob_weighted += pos * v_total; return; }
	const float h = depth_c + radius, v_sub = (units::kPiF * h * h / 3.0f) * (3.0f * radius - h);
	const float y_bar = -0.75f * (2.0f * radius - h) * (2.0f * radius - h) / (3.0f * radius - h);
	out.volume_sub += v_sub; out.cob_weighted += (pos + plane_n * y_bar) * v_sub;
}
void eval_hull_submersion(const geom::ConvexHull &hull, SimdVec3 pos, SimdQuat rot, SimdVec3 scale, SimdVec3 plane_n, float plane_d, SubmersionResult &out) noexcept {
	if (!hull.valid()) return;
	const float v_total = hull.volume() * std::fabs(scale.x() * scale.y() * scale.z());
	if (v_total <= 0.0f) return;
	const SimdVec3 he = hull.bounds().half_extents() * scale.abs();
	out.volume_total += v_total; out.area_ref += 4.0f * std::max({he.x() * he.y(), he.y() * he.z(), he.z() * he.x()}); out.radius_eff = std::max(out.radius_eff, std::max(he.x(), he.z()));
	const SimdVec3 po = pos - plane_n * (SimdVec3::dot(plane_n, pos) - plane_d);
	const auto verts = hull.vertices(); const auto fverts = hull.face_vertices();
	float v_sub = 0.0f; SimdVec3 moment = SimdVec3::zero(), poly[kMaxClipVerts];
	for (const auto &face : hull.faces()) {
		const uint32_t vn = std::min(face.vertex_count, kMaxClipVerts);
		if (vn < 3u) continue;
		for (uint32_t i = 0u; i < vn; ++i) poly[i] = pos + rot.rotate(verts[fverts[face.first_index + i]] * scale);
		accumulate_clipped_face(poly, vn, plane_n, plane_d, po, v_sub, moment);
	}
	v_sub = std::clamp(v_sub, 0.0f, v_total);
	if (v_sub > 0.0f) { out.volume_sub += v_sub; out.cob_weighted += moment; }
}

void eval_axial_submersion(float half_h, float r_top, float r_bot, bool caps, SimdVec3 pos, SimdQuat rot, SimdVec3 plane_n, float plane_d, SubmersionResult &out) noexcept {
	constexpr uint32_t kSlices = 16u;
	const SimdVec3 up = rot.rotate(SimdVec3::unit_y());
	const float total_len = 2.0f * half_h + (caps ? (r_top + r_bot) : 0.0f);
	if (total_len <= 0.0f) return;
	const float y_min = -half_h - (caps ? r_bot : 0.0f), dy = total_len / static_cast<float>(kSlices), r_max = std::max(r_top, r_bot);
	out.area_ref += std::max(units::kPiF * r_max * r_max, 2.0f * r_max * total_len); out.radius_eff = std::max(out.radius_eff, r_max);
	for (uint32_t i = 0u; i < kSlices; ++i) {
		const float yl = y_min + (static_cast<float>(i) + 0.5f) * dy;
		const float r = (yl < -half_h) ? std::sqrt(std::max(0.0f, r_bot * r_bot - (-half_h - yl) * (-half_h - yl)))
			: (yl > half_h) ? std::sqrt(std::max(0.0f, r_top * r_top - (yl - half_h) * (yl - half_h)))
			: (r_bot + (r_top - r_bot) * ((half_h > 0.0f) ? ((yl + half_h) / (2.0f * half_h)) : 0.5f));
		const float v_slice = units::kPiF * r * r * dy;
		out.volume_total += v_slice;
		const SimdVec3 ps = pos + up * yl;
		const float sf = std::clamp(0.5f + (plane_d - SimdVec3::dot(plane_n, ps)) / std::max(2.0f * r, 0.01f), 0.0f, 1.0f);
		if (sf > 0.0f) { out.volume_sub += v_slice * sf; out.cob_weighted += ps * (v_slice * sf); }
	}
}

void eval_shape_submersion(const geom::ShapeStore &shapes, ShapeHandle h, SimdVec3 pos, SimdQuat rot, SimdVec3 scale,
	SimdVec3 plane_n, float plane_d, uint32_t depth, SubmersionResult &out) noexcept {
	if (depth >= kMaxCouplingDepth) return;
	const geom::ShapeRecord *rec = shapes.find(h); if (rec == nullptr) return;
	const float sr = std::max(std::fabs(scale.x()), std::fabs(scale.z())), sy = std::fabs(scale.y());
	switch (rec->kind) {
	case geom::ShapeKind::Sphere: eval_sphere_submersion(rec->primitive.data.sphere.radius * std::max(sr, sy), pos, plane_n, plane_d, out); break;
	case geom::ShapeKind::Box: eval_box_submersion(rec->primitive.data.box, pos, rot, scale, plane_n, plane_d, out); break;
	case geom::ShapeKind::Capsule: { const auto &c = rec->primitive.data.capsule; eval_axial_submersion(c.half_height * sy, c.radius * sr, c.radius * sr, true, pos, rot, plane_n, plane_d, out); break; }
	case geom::ShapeKind::TaperedCapsule: { const auto &c = rec->primitive.data.tapered_capsule; eval_axial_submersion(c.half_height * sy, c.top_radius * sr, c.bottom_radius * sr, true, pos, rot, plane_n, plane_d, out); break; }
	case geom::ShapeKind::Cylinder: { const auto &c = rec->primitive.data.cylinder; eval_axial_submersion(c.half_height * sy, c.radius * sr, c.radius * sr, false, pos, rot, plane_n, plane_d, out); break; }
	case geom::ShapeKind::TaperedCylinder: { const auto &c = rec->primitive.data.tapered_cylinder; eval_axial_submersion(c.half_height * sy, c.top_radius * sr, c.bottom_radius * sr, false, pos, rot, plane_n, plane_d, out); break; }
	case geom::ShapeKind::ConvexHull: if (const auto *hull = shapes.hull(rec->payload_index)) eval_hull_submersion(*hull, pos, rot, scale, plane_n, plane_d, out); break;
	case geom::ShapeKind::Compound:
		if (const auto *comp = shapes.compound(rec->payload_index)) {
			const auto children = comp->children();
			for (uint32_t ci = 0u; ci < children.size(); ++ci)
				if (comp->is_child_enabled(ci)) eval_shape_submersion(shapes, children[ci].shape, pos + rot.rotate(children[ci].pos * scale), (rot * children[ci].rot).normalized_or_identity(), scale * children[ci].scale, plane_n, plane_d, depth + 1u, out);
		} break;
	case geom::ShapeKind::Scaled: eval_shape_submersion(shapes, rec->decorator.child, pos, rot, scale * rec->decorator.scale, plane_n, plane_d, depth + 1u, out); break;
	case geom::ShapeKind::Transformed: eval_shape_submersion(shapes, rec->decorator.child, pos + rot.rotate(rec->decorator.translation * scale), (rot * rec->decorator.rotation).normalized_or_identity(), scale, plane_n, plane_d, depth + 1u, out); break;
	case geom::ShapeKind::OffsetCom: eval_shape_submersion(shapes, rec->decorator.child, pos - rot.rotate(rec->decorator.com_offset * scale), rot, scale, plane_n, plane_d, depth + 1u, out); break;
	default: break;
	}
}

[[nodiscard]] inline double shape_bound_pad(const geom::ShapeRecord *rec) noexcept {
	double r = 0.0;
	if (rec->local_bounds.is_valid()) {
		const float mx = std::max(std::fabs(rec->local_bounds.min.x()), std::fabs(rec->local_bounds.max.x()));
		const float my = std::max(std::fabs(rec->local_bounds.min.y()), std::fabs(rec->local_bounds.max.y()));
		const float mz = std::max(std::fabs(rec->local_bounds.min.z()), std::fabs(rec->local_bounds.max.z()));
		r = static_cast<double>(std::sqrt(mx * mx + my * my + mz * mz));
	}
	return (rec->kind == geom::ShapeKind::OffsetCom) ? (r + static_cast<double>(rec->decorator.com_offset.length())) : r;
}

[[nodiscard]] inline float combine_vel_axis(float a, float b) noexcept { return (a * b > 0.0f) ? ((a >= 0.0f) ? std::max(a, b) : std::min(a, b)) : (a + b); }
[[nodiscard]] inline float sample_g_mag(const matter::GravityField *gravity, const matter::SpacePos &p, float fallback_g, BodyHandle self = BodyHandle::invalid()) noexcept {
	return (gravity != nullptr) ? static_cast<float>(gravity->acceleration_at_for_body(p, self).length()) : fallback_g;
}

[[nodiscard]] inline bool validate_water_desc(const WaterVolumeDesc &d) noexcept {
	if (!d.origin.is_finite() || !std::isfinite(d.cell_size) || d.cell_size <= 0.0f ||
	    d.dim_x == 0u || d.dim_y == 0u || d.dim_z == 0u || !std::isfinite(d.surface_y) ||
	    !std::isfinite(d.density_kg_m3) || d.density_kg_m3 <= 0.0f || !std::isfinite(d.viscosity) || d.viscosity < 0.0f ||
	    !std::isfinite(d.gravity) || d.gravity <= 0.0f || !std::isfinite(d.rest_depth) || d.rest_depth <= 0.0f ||
	    !std::isfinite(d.shallow_cell_size) || d.shallow_cell_size < 0.0f ||
	    !std::isfinite(d.drag_coefficient) || d.drag_coefficient < 0.0f ||
	    !std::isfinite(d.angular_drag) || d.angular_drag < 0.0f || !std::isfinite(d.buoyancy_accel)) return false;
	const uint64_t nx = (d.shallow_dim_x > 0u) ? d.shallow_dim_x : d.dim_x;
	const uint64_t nz = (d.shallow_dim_z > 0u) ? d.shallow_dim_z : d.dim_z;
	return nx < 0x10000ull && nz < 0x10000ull && (nx + 1u) * (nz + 1u) <= 0x0FFFFFFFull;
}

void write_3d_impulse_fp16(uint16_t *buf, uint32_t dx, uint32_t dy, uint32_t dz, int32_t cx, int32_t cy, int32_t cz, float r_cells, float falloff, const SimdVec3 &vel, float dye) noexcept {
	const int32_t r = std::max(1, static_cast<int32_t>(std::ceil(r_cells)));
	const float r2_max = std::max(1.0f, r_cells * r_cells);
	if (cx < -r || cy < -r || cz < -r || cx >= static_cast<int32_t>(dx) + r || cy >= static_cast<int32_t>(dy) + r || cz >= static_cast<int32_t>(dz) + r) return;
	const int32_t x0 = std::max(1, cx - r), x1 = std::min(static_cast<int32_t>(dx) - 2, cx + r), y0 = std::max(1, cy - r), y1 = std::min(static_cast<int32_t>(dy) - 2, cy + r), z0 = std::max(1, cz - r), z1 = std::min(static_cast<int32_t>(dz) - 2, cz + r);
	for (int32_t z = z0; z <= z1; ++z) for (int32_t y = y0; y <= y1; ++y) for (int32_t x = x0; x <= x1; ++x) {
		const float d2 = static_cast<float>((x - cx) * (x - cx) + (y - cy) * (y - cy) + (z - cz) * (z - cz));
		if (d2 > r2_max) continue;
		const float w = fast_exp_neg(falloff * d2 / r2_max);
		const uint32_t o = voxel_idx(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z), dx, dy) * 4u;
		buf[o + 0u] = f32_to_f16(std::clamp(f16_to_f32(buf[o + 0u]) + vel.x() * w, -64.0f, 64.0f));
		buf[o + 1u] = f32_to_f16(std::clamp(f16_to_f32(buf[o + 1u]) + vel.y() * w, -64.0f, 64.0f));
		buf[o + 2u] = f32_to_f16(std::clamp(f16_to_f32(buf[o + 2u]) + vel.z() * w, -64.0f, 64.0f));
		if (dye != 0.0f) buf[o + 3u] = f32_to_f16(f16_to_f32(buf[o + 3u]) + dye * w);
	}
}

} // namespace
WaterSolver::~WaterSolver() noexcept { shutdown(); }
WaterSolver::WaterSolver(WaterSolver &&o) noexcept
	: m_desc(o.m_desc), m_last_stats(o.m_last_stats), m_hydro_surfaces(std::move(o.m_hydro_surfaces)), m_buoyancy_params(std::move(o.m_buoyancy_params)),
	  m_sw_nx(o.m_sw_nx), m_sw_nz(o.m_sw_nz), m_sw_dx(o.m_sw_dx), m_sw_origin_x(o.m_sw_origin_x), m_sw_origin_z(o.m_sw_origin_z),
	  m_eta(std::move(o.m_eta)), m_vx(std::move(o.m_vx)), m_vz(std::move(o.m_vz)), m_runtime(o.m_runtime), m_owns_runtime(o.m_owns_runtime),
	  m_gpu_ready(o.m_gpu_ready), m_initialized(o.m_initialized), m_pso_advect(o.m_pso_advect), m_pso_divergence(o.m_pso_divergence),
	  m_pso_jacobi(o.m_pso_jacobi), m_pso_project(o.m_pso_project), m_buf_vel_a(o.m_buf_vel_a), m_buf_vel_b(o.m_buf_vel_b),
	  m_buf_div(o.m_buf_div), m_buf_p_a(o.m_buf_p_a), m_buf_p_b(o.m_buf_p_b), m_gpu_total_bytes(o.m_gpu_total_bytes),
	  m_alloc_voxels(o.m_alloc_voxels), m_active_3d_x(o.m_active_3d_x), m_active_3d_y(o.m_active_3d_y), m_active_3d_z(o.m_active_3d_z),
	  m_last_p_in_b(o.m_last_p_in_b), m_dispatch_scratch(std::move(o.m_dispatch_scratch)), m_binding_scratch(std::move(o.m_binding_scratch))
{ o.m_runtime = nullptr; o.m_owns_runtime = o.m_gpu_ready = o.m_initialized = false; o.m_gpu_total_bytes = 0u; }
WaterSolver &WaterSolver::operator=(WaterSolver &&o) noexcept { if (this != &o) { shutdown(); new (this) WaterSolver(std::move(o)); } return *this; }

Result<void> WaterSolver::init(const WaterVolumeDesc &desc, gpu::MetalRuntime *external_runtime, const char *shader_path) noexcept {
	shutdown();
	if (!validate_water_desc(desc)) return ErrorCode::InvalidArgument;
	m_desc = desc;
	m_sw_nx = (desc.shallow_dim_x > 0u) ? desc.shallow_dim_x : desc.dim_x;
	m_sw_nz = (desc.shallow_dim_z > 0u) ? desc.shallow_dim_z : desc.dim_z;
	m_sw_dx = (desc.shallow_cell_size > 0.0f) ? desc.shallow_cell_size : desc.cell_size;
	m_sw_origin_x = -0.5f * static_cast<float>(m_sw_nx) * m_sw_dx;
	m_sw_origin_z = -0.5f * static_cast<float>(m_sw_nz) * m_sw_dx;
	if (!std::isfinite(m_sw_origin_x) || !std::isfinite(m_sw_origin_z)) { shutdown(); return ErrorCode::InvalidArgument; }
	if (!m_eta.resize(static_cast<std::size_t>(m_sw_nx) * m_sw_nz, 0.0f) ||
	    !m_vx.resize(static_cast<std::size_t>(m_sw_nx + 1u) * m_sw_nz, 0.0f) ||
	    !m_vz.resize(static_cast<std::size_t>(m_sw_nx) * (m_sw_nz + 1u), 0.0f)) { shutdown(); return ErrorCode::OutOfMemory; }
	if (desc.enable_3d_gpu) if (const Result<void> r = init_gpu(external_runtime, shader_path); !r) { shutdown(); return r.error(); }
	m_initialized = true; reset(); return Result<void>::success();
}

Result<void> WaterSolver::init_gpu(gpu::MetalRuntime *external_runtime, const char *shader_path) noexcept {
	if (external_runtime != nullptr) { m_runtime = external_runtime; m_owns_runtime = false; }
	else { auto c = gpu::MetalRuntime::create(); if (!c) return c.error(); m_runtime = c.value(); m_owns_runtime = true; }
	Result<void> lib_res = ErrorCode::NotFound; std::string src;
	if (shader_path != nullptr && shader_path[0] != '\0')
		lib_res = ends_with_metallib(shader_path) ? m_runtime->load_library_from_file(shader_path)
			: (read_file_text(shader_path, src) ? m_runtime->load_library_from_source(src.c_str()) : Result<void>(ErrorCode::NotFound));
	else if (m_runtime->create_pipeline("boil_water3d_advect_fp16").ok() || m_runtime->load_library_from_file("boil.metallib").ok())
		lib_res = Result<void>::success();
	else for (const char *cand : {"shaders/boil_water_metal4.metal", "../shaders/boil_water_metal4.metal", "../../shaders/boil_water_metal4.metal"})
		if (read_file_text(cand, src)) { lib_res = m_runtime->load_library_from_source(src.c_str()); break; }
	if (!lib_res) return lib_res.error();
	auto p0 = m_runtime->create_pipeline("boil_water3d_advect_fp16"); auto p1 = m_runtime->create_pipeline("boil_water3d_divergence_fp16");
	auto p2 = m_runtime->create_pipeline("boil_water3d_jacobi_pressure_fp16"); auto p3 = m_runtime->create_pipeline("boil_water3d_project_fp16");
	if (!p0 || !p1 || !p2 || !p3) return ErrorCode::ShaderCompileFailed;
	m_pso_advect = p0.value(); m_pso_divergence = p1.value(); m_pso_jacobi = p2.value(); m_pso_project = p3.value();
	const uint64_t voxels64 = static_cast<uint64_t>(m_desc.dim_x) * m_desc.dim_y * m_desc.dim_z;
	if (voxels64 == 0u || voxels64 > 0x0FFFFFFFull) return ErrorCode::OutOfCapacity;
	m_alloc_voxels = static_cast<uint32_t>(voxels64);
	const uint64_t vb = voxels64 * 8u, sb = voxels64 * 2u;
	auto bva = m_runtime->create_shared_buffer(vb), bvb = m_runtime->create_shared_buffer(vb);
	auto bd = m_runtime->create_shared_buffer(sb), bpa = m_runtime->create_shared_buffer(sb), bpb = m_runtime->create_shared_buffer(sb);
	if (!bva || !bvb || !bd || !bpa || !bpb) return ErrorCode::OutOfMemory;
	m_buf_vel_a = bva.value(); m_buf_vel_b = bvb.value(); m_buf_div = bd.value(); m_buf_p_a = bpa.value(); m_buf_p_b = bpb.value();
	m_gpu_total_bytes = 2u * vb + 3u * sb; m_gpu_ready = true; return Result<void>::success();
}

void WaterSolver::release_gpu() noexcept {
	if (m_runtime != nullptr) {
		for (auto b : {m_buf_vel_a, m_buf_vel_b, m_buf_div, m_buf_p_a, m_buf_p_b}) if (b) m_runtime->destroy_buffer(b);
		if (m_owns_runtime) gpu::MetalRuntime::destroy(m_runtime);
	}
	m_buf_vel_a = m_buf_vel_b = m_buf_div = m_buf_p_a = m_buf_p_b = {};
	m_pso_advect = m_pso_divergence = m_pso_jacobi = m_pso_project = {};
	m_runtime = nullptr; m_owns_runtime = m_gpu_ready = false; m_gpu_total_bytes = 0u; m_alloc_voxels = 0u;
	m_active_3d_x = m_active_3d_y = m_active_3d_z = 0u; m_last_p_in_b = false;
}
void WaterSolver::shutdown() noexcept {
	release_gpu(); m_eta.release(); m_vx.release(); m_vz.release(); m_dispatch_scratch.release(); m_binding_scratch.release();
	m_hydro_surfaces.release(); m_buoyancy_params.release(); m_sw_nx = m_sw_nz = 0u; m_last_stats = {}; m_initialized = false;
}
Result<uint32_t> WaterSolver::add_hydro_surface(const HydroSurface &s) noexcept {
	if (!s.body.is_valid() || !std::isfinite(s.spec.area) || s.spec.area < 0.0f || !s.spec.local_cp.is_finite() ||
	    !s.spec.local_normal.is_finite() || !s.spec.local_chord.is_finite() || !std::isfinite(s.spec.control_deflection_rad)) return ErrorCode::InvalidArgument;
	const uint32_t idx = static_cast<uint32_t>(m_hydro_surfaces.size());
	const ErrorCode err = m_hydro_surfaces.try_push_back(s);
	return (err == ErrorCode::Ok) ? Result<uint32_t>(idx) : Result<uint32_t>(err);
}
bool WaterSolver::set_hydro_surface_deflection(uint32_t idx, float rad) noexcept {
	if (idx >= m_hydro_surfaces.size() || !std::isfinite(rad)) return false;
	m_hydro_surfaces[idx].spec.control_deflection_rad = rad; return true;
}
Result<void> WaterSolver::set_body_buoyancy_params(BodyHandle body, const BuoyancyBodyParams &p) noexcept {
	if (!body.is_valid()) return ErrorCode::InvalidHandle;
	if (!std::isfinite(p.displaced_volume_m3) || p.displaced_volume_m3 < 0.0f || !std::isfinite(p.ballast_mass_kg) || p.ballast_mass_kg < 0.0f ||
	    !p.cob_offset_local.is_finite() || !p.added_mass_diag.is_finite() ||
	    p.added_mass_diag.x() < 0.0f || p.added_mass_diag.y() < 0.0f || p.added_mass_diag.z() < 0.0f) return ErrorCode::InvalidArgument;
	for (BuoyancyBodyEntry &e : m_buoyancy_params.span()) if (e.body == body) { e.params = p; return Result<void>::success(); }
	const ErrorCode err = m_buoyancy_params.try_push_back(BuoyancyBodyEntry{body, p});
	return (err == ErrorCode::Ok) ? Result<void>::success() : Result<void>(err);
}
const BuoyancyBodyParams *WaterSolver::find_buoyancy_params(BodyHandle body) const noexcept {
	for (const BuoyancyBodyEntry &e : m_buoyancy_params.span()) if (e.body == body) return &e.params;
	return nullptr;
}
void WaterSolver::clear_3d_buffers() noexcept {
	if (!m_gpu_ready || m_runtime == nullptr) return;
	const uint64_t vb = static_cast<uint64_t>(m_alloc_voxels) * 8u, sb = static_cast<uint64_t>(m_alloc_voxels) * 2u;
	for (auto h : {m_buf_vel_a, m_buf_vel_b}) std::memset(m_runtime->buffer_contents(h), 0, vb);
	for (auto h : {m_buf_div, m_buf_p_a, m_buf_p_b}) std::memset(m_runtime->buffer_contents(h), 0, sb);
	m_last_p_in_b = false;
}

void WaterSolver::resample_3d_buffers(uint32_t ox, uint32_t oy, uint32_t oz, uint32_t nx, uint32_t ny, uint32_t nz) noexcept {
	if (!m_gpu_ready || m_runtime == nullptr) return;
	if (m_runtime->is_deferred_batch_active()) (void)m_runtime->flush_deferred_batch();
	const uint64_t vb = static_cast<uint64_t>(m_alloc_voxels) * 8u, sb = static_cast<uint64_t>(m_alloc_voxels) * 2u;
	const auto *src = static_cast<const uint16_t *>(m_runtime->buffer_contents(m_buf_vel_a));
	auto *tmp = static_cast<uint16_t *>(m_runtime->buffer_contents(m_buf_vel_b));
	if (ox > 0u && oy > 0u && oz > 0u && nx > 0u && ny > 0u && nz > 0u) {
		const float sx = (nx > 1u) ? (static_cast<float>(ox - 1u) / static_cast<float>(nx - 1u)) : 0.0f;
		const float sy = (ny > 1u) ? (static_cast<float>(oy - 1u) / static_cast<float>(ny - 1u)) : 0.0f;
		const float sz = (nz > 1u) ? (static_cast<float>(oz - 1u) / static_cast<float>(nz - 1u)) : 0.0f;
		for (uint32_t z = 0u; z < nz; ++z) {
			const float fz = z * sz, tz = fz - std::floor(fz); const uint32_t z0 = static_cast<uint32_t>(fz), z1 = std::min(z0 + 1u, oz - 1u);
			for (uint32_t y = 0u; y < ny; ++y) {
				const float fy = y * sy, ty = fy - std::floor(fy); const uint32_t y0 = static_cast<uint32_t>(fy), y1 = std::min(y0 + 1u, oy - 1u);
				for (uint32_t x = 0u; x < nx; ++x) {
					const float fx = x * sx, tx = fx - std::floor(fx); const uint32_t x0 = static_cast<uint32_t>(fx), x1 = std::min(x0 + 1u, ox - 1u);
					const uint32_t o = voxel_idx(x, y, z, nx, ny) * 4u;
					for (uint32_t c = 0u; c < 4u; ++c) {
						auto ld = [&](uint32_t ix, uint32_t iy, uint32_t iz) noexcept { return f16_to_f32(src[voxel_idx(ix, iy, iz, ox, oy) * 4u + c]); };
						const float c00 = ld(x0, y0, z0) + (ld(x1, y0, z0) - ld(x0, y0, z0)) * tx, c10 = ld(x0, y1, z0) + (ld(x1, y1, z0) - ld(x0, y1, z0)) * tx;
						const float c01 = ld(x0, y0, z1) + (ld(x1, y0, z1) - ld(x0, y0, z1)) * tx, c11 = ld(x0, y1, z1) + (ld(x1, y1, z1) - ld(x0, y1, z1)) * tx;
						const float y_0 = c00 + (c10 - c00) * ty, y_1 = c01 + (c11 - c01) * ty;
						tmp[o + c] = f32_to_f16(y_0 + (y_1 - y_0) * tz);
					}
				}
			}
		}
		const uint64_t used = static_cast<uint64_t>(nx) * ny * nz * 8u;
		auto *dst = static_cast<uint8_t *>(m_runtime->buffer_contents(m_buf_vel_a));
		std::memcpy(dst, tmp, static_cast<std::size_t>(used));
		if (used < vb) std::memset(dst + used, 0, static_cast<std::size_t>(vb - used));
	} else std::memset(m_runtime->buffer_contents(m_buf_vel_a), 0, static_cast<std::size_t>(vb));
	std::memset(tmp, 0, static_cast<std::size_t>(vb));
	for (auto h : {m_buf_div, m_buf_p_a, m_buf_p_b}) std::memset(m_runtime->buffer_contents(h), 0, static_cast<std::size_t>(sb));
	m_last_p_in_b = false;
}

void WaterSolver::reset() noexcept {
	if (!m_eta.empty()) std::memset(m_eta.data(), 0, m_eta.size() * sizeof(float));
	if (!m_vx.empty()) std::memset(m_vx.data(), 0, m_vx.size() * sizeof(float));
	if (!m_vz.empty()) std::memset(m_vz.data(), 0, m_vz.size() * sizeof(float));
	clear_3d_buffers(); m_last_stats = {};
}
void WaterSolver::step_shallow_water(float dt) noexcept {
	if (!m_initialized || !std::isfinite(dt) || dt <= 0.0f || m_sw_nx < 2u || m_sw_nz < 2u) return;
	const float h0 = m_desc.rest_depth, dx = m_sw_dx, inv_dx = 1.0f / dx, c_wave = std::max(std::sqrt(m_desc.gravity * h0), 1.0e-3f);
	const float dt_cfl = 0.45f * dx / c_wave, ratio = dt / dt_cfl;
	const uint32_t substeps = (std::isfinite(ratio) && ratio >= 1.0f) ? static_cast<uint32_t>(std::min(std::ceil(ratio), 64.0f)) : 1u;
	const float sub_dt = std::min(dt / static_cast<float>(substeps), dt_cfl), g_k = m_desc.gravity * sub_dt * inv_dx, h_k = h0 * sub_dt * inv_dx;
	const float v_max = 0.45f * c_wave, v_damp = std::exp(-std::max(0.0f, m_desc.viscosity) * sub_dt), eta_max = 0.85f * h0;
	const uint32_t nx = m_sw_nx, nz = m_sw_nz, vxs = nx + 1u;
	float *eta = m_eta.data(), *vx = m_vx.data(), *vz = m_vz.data();
	auto sp_face = [&](uint32_t bd) noexcept -> float { return (bd < 3u) ? std::exp(-(6.0f - 2.0f * static_cast<float>(bd)) * sub_dt) : 1.0f; };
	for (uint32_t s = 0u; s < substeps; ++s) {
		for (uint32_t z = 0u; z < nz; ++z) {
			const uint32_t re = z * nx, rv = z * vxs; vx[rv] = vx[rv + nx] = 0.0f;
			for (uint32_t x = 1u; x < nx; ++x) vx[rv + x] = std::clamp((vx[rv + x] - g_k * (eta[re + x] - eta[re + x - 1u])) * v_damp * sp_face(std::min({x, nx - x, z, nz - 1u - z})), -v_max, v_max);
		}
		for (uint32_t x = 0u; x < nx; ++x) vz[x] = vz[nz * nx + x] = 0.0f;
		for (uint32_t z = 1u; z < nz; ++z) for (uint32_t x = 0u; x < nx; ++x) { const uint32_t i = z * nx + x; vz[i] = std::clamp((vz[i] - g_k * (eta[i] - eta[i - nx])) * v_damp * sp_face(std::min({x, nx - 1u - x, z, nz - z})), -v_max, v_max); }
		double clip_res = 0.0; uint32_t unsat = 0u;
		for (uint32_t z = 0u; z < nz; ++z) for (uint32_t x = 0u; x < nx; ++x) {
			const uint32_t i = z * nx + x, rv = z * vxs + x;
			const float raw = eta[i] - h_k * ((vx[rv + 1u] - vx[rv]) + (vz[i + nx] - vz[i])), cl = std::clamp(raw, -eta_max, eta_max);
			eta[i] = cl; clip_res += static_cast<double>(raw - cl); if (std::abs(cl) < eta_max * 0.99f) ++unsat;
		}
		if (std::abs(clip_res) > 1e-9 && unsat > 0u) {
			const float corr = static_cast<float>(clip_res / static_cast<double>(unsat));
			for (uint32_t i = 0u; i < nx * nz; ++i) if (std::abs(eta[i]) < eta_max * 0.99f) eta[i] = std::clamp(eta[i] + corr, -eta_max, eta_max);
		}
	}
}

void WaterSolver::inject_body_displacement(const matter::SpacePos &world_p, const SimdVec3 &body_vel, float radius, float strength) noexcept {
	if (!m_initialized || radius <= 0.0f || strength <= 0.0f) return;
	const SimdDVec3 lp = world_p - m_desc.origin;
	const float lx = static_cast<float>(lp.x()), lz = static_cast<float>(lp.z()), r_eff = std::max(radius, m_sw_dx * 1.1f), inv_r = 1.0f / r_eff, inv_r2 = inv_r * inv_r;
	const float vhx = body_vel.x(), vhz = body_vel.z(), vy = body_vel.y(), h_spd = std::sqrt(vhx * vhx + vhz * vhz);
	const float dir_x = (h_spd > 1.0e-4f) ? (vhx / h_spd) : 0.0f, dir_z = (h_spd > 1.0e-4f) ? (vhz / h_spd) : 0.0f;
	const int32_t x0 = std::max(1, static_cast<int32_t>(std::floor((lx - 2.2f * r_eff - m_sw_origin_x) / m_sw_dx)));
	const int32_t x1 = std::min(static_cast<int32_t>(m_sw_nx) - 2, static_cast<int32_t>(std::ceil((lx + 2.2f * r_eff - m_sw_origin_x) / m_sw_dx)));
	const int32_t z0 = std::max(1, static_cast<int32_t>(std::floor((lz - 2.2f * r_eff - m_sw_origin_z) / m_sw_dx)));
	const int32_t z1 = std::min(static_cast<int32_t>(m_sw_nz) - 2, static_cast<int32_t>(std::ceil((lz + 2.2f * r_eff - m_sw_origin_z) / m_sw_dx)));
	if (x0 > x1 || z0 > z1) return;
	const float eta_max = 0.85f * m_desc.rest_depth, v_max = 0.45f * std::max(std::sqrt(m_desc.gravity * m_desc.rest_depth), 1.0e-3f);
	const float bow_amp = strength * 0.25f * std::min(h_spd, 12.0f), splash_amp = strength * 0.14f * std::clamp(-vy, -8.0f, 8.0f);
	float sum_d = 0.0f, sum_w = 0.0f;
	for (int32_t z = z0; z <= z1; ++z) {
		const float dz = m_sw_origin_z + (static_cast<float>(z) + 0.5f) * m_sw_dx - lz;
		for (int32_t x = x0; x <= x1; ++x) {
			const float dx = m_sw_origin_x + (static_cast<float>(x) + 0.5f) * m_sw_dx - lx, r2 = dx * dx + dz * dz;
			if (r2 > 4.84f * r_eff * r_eff) continue;
			const float u = r2 * inv_r2, w = fast_exp_neg(u), proj = (dx * dir_x + dz * dir_z) * inv_r;
			sum_d += (bow_amp * proj + splash_amp * (u - 1.0f)) * w; sum_w += w;
		}
	}
	if (sum_w <= 1.0e-6f) return;
	const float c_shift = sum_d / sum_w;
	const uint32_t vxs = m_sw_nx + 1u;
	for (int32_t z = z0; z <= z1; ++z) {
		const float dz = m_sw_origin_z + (static_cast<float>(z) + 0.5f) * m_sw_dx - lz;
		for (int32_t x = x0; x <= x1; ++x) {
			const float dx = m_sw_origin_x + (static_cast<float>(x) + 0.5f) * m_sw_dx - lx, r2 = dx * dx + dz * dz;
			if (r2 > 4.84f * r_eff * r_eff) continue;
			const float u = r2 * inv_r2, w = fast_exp_neg(u), proj = (dx * dir_x + dz * dir_z) * inv_r, rad = strength * 0.16f * std::max(0.0f, -vy) * inv_r * w;
			const uint32_t ux = static_cast<uint32_t>(x), uz = static_cast<uint32_t>(z), idx = uz * m_sw_nx + ux, ivx = uz * vxs + ux;
			m_eta[idx] = std::clamp(m_eta[idx] + (bow_amp * proj + splash_amp * (u - 1.0f) - c_shift) * w, -eta_max, eta_max);
			const float dvx = 0.5f * (strength * 0.35f * vhx * w + rad * dx), dvz = 0.5f * (strength * 0.35f * vhz * w + rad * dz);
			m_vx[ivx] = std::clamp(m_vx[ivx] + dvx, -v_max, v_max); m_vx[ivx + 1u] = std::clamp(m_vx[ivx + 1u] + dvx, -v_max, v_max);
			m_vz[idx] = std::clamp(m_vz[idx] + dvz, -v_max, v_max); m_vz[idx + m_sw_nx] = std::clamp(m_vz[idx + m_sw_nx] + dvz, -v_max, v_max);
		}
	}
}
void WaterSolver::inject_surface_pressure(const matter::SpacePos &world_p, float radius_m, float pressure_pa, float dt) noexcept {
	if (!m_initialized || m_sw_nx < 2u || m_sw_nz < 2u || m_sw_dx <= 1.0e-6f || !world_p.is_finite() || !std::isfinite(radius_m) || radius_m <= 0.0f ||
	    !std::isfinite(pressure_pa) || pressure_pa <= 0.0f || !std::isfinite(dt) || dt <= 0.0f) return;
	const SimdDVec3 lp = world_p - m_desc.origin;
	const double x_min = m_sw_origin_x, x_max = x_min + static_cast<double>(m_sw_nx) * m_sw_dx, z_min = m_sw_origin_z, z_max = z_min + static_cast<double>(m_sw_nz) * m_sw_dx;
	if (!lp.is_finite() || lp.x() < x_min || lp.x() > x_max || lp.z() < z_min || lp.z() > z_max) return;
	const float lx = static_cast<float>(lp.x()), lz = static_cast<float>(lp.z()), cdx = m_sw_dx;
	const double inv_dx_d = 1.0 / static_cast<double>(cdx);
	const float r_core = std::max(radius_m, cdx * 1.25f), r_outer = std::max(radius_m * 1.85f, cdx * 2.5f);
	if (!std::isfinite(r_outer) || r_outer <= r_core) return;
	auto clamp_i = [](double v, int32_t lo, int32_t hi) noexcept -> int32_t {
		return static_cast<int32_t>(std::clamp(v, static_cast<double>(lo), static_cast<double>(hi)));
	};
	const int32_t x0 = clamp_i(std::floor((lp.x() - r_outer - x_min) * inv_dx_d), 1, static_cast<int32_t>(m_sw_nx) - 2);
	const int32_t x1 = clamp_i(std::ceil((lp.x() + r_outer - x_min) * inv_dx_d), 1, static_cast<int32_t>(m_sw_nx) - 2);
	const int32_t z0 = clamp_i(std::floor((lp.z() - r_outer - z_min) * inv_dx_d), 1, static_cast<int32_t>(m_sw_nz) - 2);
	const int32_t z1 = clamp_i(std::ceil((lp.z() + r_outer - z_min) * inv_dx_d), 1, static_cast<int32_t>(m_sw_nz) - 2);
	const float inv_core = 1.0f / r_core, inv_ring = 1.0f / (r_outer - r_core), two_pi = 2.0f * units::kPiF, eta_max = 0.85f * m_desc.rest_depth;
	const float eq_dep = std::min(pressure_pa / std::max(1.0f, m_desc.density_kg_m3 * m_desc.gravity), 0.30f * m_desc.rest_depth);
	float deficit_ratio = 1.0f;
	auto kernel_w = [&](float r) noexcept -> float {
		if (r < r_core) { const float u = r * inv_core; return -(1.0f - u * u); }
		return (r < r_outer) ? (0.5f * (1.0f - std::cos(two_pi * (r - r_core) * inv_ring))) : 0.0f;
	};
	if (x0 <= x1 && z0 <= z1) {
		double sum_neg = 0.0, sum_pos = 0.0, sum_core_eta = 0.0;
		for (int32_t z = z0; z <= z1; ++z) {
			const float dz = m_sw_origin_z + (static_cast<float>(z) + 0.5f) * cdx - lz;
			for (int32_t x = x0; x <= x1; ++x) {
				const float dx = m_sw_origin_x + (static_cast<float>(x) + 0.5f) * cdx - lx, w = kernel_w(std::sqrt(dx * dx + dz * dz));
				if (w < 0.0f) { sum_neg += static_cast<double>(w); sum_core_eta += static_cast<double>(w) * static_cast<double>(m_eta[static_cast<uint32_t>(z) * m_sw_nx + static_cast<uint32_t>(x)]); }
				else if (w > 0.0f) sum_pos += static_cast<double>(w);
			}
		}
		if (sum_neg < -1.0e-12 && sum_pos > 1.0e-12) {
			const float core_eta = static_cast<float>(sum_core_eta / sum_neg);
			const float deficit = std::clamp(eq_dep + core_eta, 0.0f, eq_dep);
			deficit_ratio = (eq_dep > 1.0e-5f) ? (deficit / eq_dep) : 0.0f;
			const float dep_amp = deficit * std::clamp(dt * 2.5f, 0.0f, 0.25f), pos_scale = static_cast<float>(-sum_neg / sum_pos);
			if (dep_amp > 1.0e-6f) {
				for (int32_t z = z0; z <= z1; ++z) {
					const float dz = m_sw_origin_z + (static_cast<float>(z) + 0.5f) * cdx - lz;
					for (int32_t x = x0; x <= x1; ++x) {
						const float dx = m_sw_origin_x + (static_cast<float>(x) + 0.5f) * cdx - lx, w = kernel_w(std::sqrt(dx * dx + dz * dz));
						if (w == 0.0f) continue;
						const uint32_t idx = static_cast<uint32_t>(z) * m_sw_nx + static_cast<uint32_t>(x);
						m_eta[idx] = std::clamp(m_eta[idx] + dep_amp * ((w < 0.0f) ? w : (w * pos_scale)), -eta_max, eta_max);
					}
				}
			}
		}
	}
	const float v_cap = 0.40f * std::max(std::sqrt(m_desc.gravity * m_desc.rest_depth), 1.0e-3f), v_gain = std::clamp(dt * 0.22f, 0.0f, 0.06f) * (0.18f + 0.82f * deficit_ratio), inv_outer = 1.0f / r_outer;
	const float v_imp = (v_gain > 0.0f) ? std::min(std::sqrt(2.0f * (pressure_pa / std::max(m_desc.density_kg_m3, 1.0f))) * v_gain, v_cap) : 0.0f;
	const uint32_t vxs = m_sw_nx + 1u;
	const int32_t vx0 = clamp_i(std::floor((lp.x() - r_outer - x_min) * inv_dx_d), 1, static_cast<int32_t>(m_sw_nx) - 1), vx1 = clamp_i(std::ceil((lp.x() + r_outer - x_min) * inv_dx_d), 1, static_cast<int32_t>(m_sw_nx) - 1);
	const int32_t vz0 = clamp_i(std::floor((lp.z() - r_outer - z_min) * inv_dx_d), 1, static_cast<int32_t>(m_sw_nz) - 1), vz1 = clamp_i(std::ceil((lp.z() + r_outer - z_min) * inv_dx_d), 1, static_cast<int32_t>(m_sw_nz) - 1);
	for (int32_t z = z0; z <= z1; ++z) {
		const float dz = m_sw_origin_z + (static_cast<float>(z) + 0.5f) * cdx - lz;
		for (int32_t x = vx0; x <= vx1; ++x) {
			const float dx = m_sw_origin_x + static_cast<float>(x) * cdx - lx, r = std::sqrt(dx * dx + dz * dz);
			if (r > 1.0e-5f && r < r_outer) { const uint32_t iv = static_cast<uint32_t>(z) * vxs + static_cast<uint32_t>(x); m_vx[iv] = std::clamp(m_vx[iv] + v_imp * 4.0f * (dx * inv_outer) * (1.0f - r * inv_outer), -v_cap, v_cap); }
		}
	}
	for (int32_t z = vz0; z <= vz1; ++z) {
		const float dz = m_sw_origin_z + static_cast<float>(z) * cdx - lz;
		for (int32_t x = x0; x <= x1; ++x) {
			const float dx = m_sw_origin_x + (static_cast<float>(x) + 0.5f) * cdx - lx, r = std::sqrt(dx * dx + dz * dz);
			if (r > 1.0e-5f && r < r_outer) { const uint32_t iv = static_cast<uint32_t>(z) * m_sw_nx + static_cast<uint32_t>(x); m_vz[iv] = std::clamp(m_vz[iv] + v_imp * 4.0f * (dz * inv_outer) * (1.0f - r * inv_outer), -v_cap, v_cap); }
		}
	}
}
Result<void> WaterSolver::step_3d_gpu(float dt, const substrate::AdaptiveBudget &budget) noexcept {
	m_last_stats = {};
	if (!m_initialized || !m_gpu_ready || !m_desc.enable_3d_gpu || !budget.allow_gpu_offload || budget.fluid_grid_max_dim == 0u || !std::isfinite(dt) || dt <= 0.0f) return Result<void>::success();
	const uint32_t cap = budget.fluid_grid_max_dim, ex = std::min(m_desc.dim_x, cap), ey = std::min(m_desc.dim_y, cap), ez = std::min(m_desc.dim_z, cap);
	if (ex != m_active_3d_x || ey != m_active_3d_y || ez != m_active_3d_z) {
		if (m_active_3d_x > 0u && m_active_3d_y > 0u && m_active_3d_z > 0u) resample_3d_buffers(m_active_3d_x, m_active_3d_y, m_active_3d_z, ex, ey, ez);
		m_active_3d_x = ex; m_active_3d_y = ey; m_active_3d_z = ez;
	}
	const uint32_t jacobi_iters = std::max(1u, m_desc.jacobi_iterations), total = 3u + jacobi_iters;
	if (!m_dispatch_scratch.resize(total) || !m_binding_scratch.resize(static_cast<std::size_t>(total) * 3u)) return ErrorCode::OutOfMemory;
	const float ec_x = (static_cast<float>(m_desc.dim_x) * m_desc.cell_size) / static_cast<float>(ex), ec_y = m_desc.rest_depth / static_cast<float>(ey), ec_z = (static_cast<float>(m_desc.dim_z) * m_desc.cell_size) / static_cast<float>(ez);
	const float h_ref = std::min({ec_x, ec_y, ec_z});
	const WaterGpuParams params{ex, ey, ez, dt, 1.0f / ec_x, 1.0f / ec_y, 1.0f / ec_z, std::exp(-std::max(0.0f, m_desc.viscosity) * dt), m_desc.buoyancy_accel, h_ref / ec_x, h_ref / ec_y, h_ref / ec_z};
	gpu::DispatchDesc *descs = m_dispatch_scratch.data(); gpu::BufferBinding *binds = m_binding_scratch.data(); uint32_t d = 0u, b = 0u;
	auto push2 = [&](gpu::PipelineHandle pso, gpu::BufferHandle b0, gpu::BufferHandle b1) noexcept { binds[b] = {0u, b0, 0u}; binds[b + 1u] = {1u, b1, 0u}; descs[d++] = {pso, ex, ey, ez, kGroupX, kGroupY, kGroupZ, &binds[b], 2u, &params, sizeof(params), 2u}; b += 2u; };
	auto push3 = [&](gpu::PipelineHandle pso, gpu::BufferHandle b0, gpu::BufferHandle b1, gpu::BufferHandle b2) noexcept { binds[b] = {0u, b0, 0u}; binds[b + 1u] = {1u, b1, 0u}; binds[b + 2u] = {2u, b2, 0u}; descs[d++] = {pso, ex, ey, ez, kGroupX, kGroupY, kGroupZ, &binds[b], 3u, &params, sizeof(params), 3u}; b += 3u; };
	push2(m_pso_advect, m_buf_vel_a, m_buf_vel_b); push2(m_pso_divergence, m_buf_vel_b, m_buf_div);
	bool p_in_b = m_last_p_in_b;
	for (uint32_t i = 0u; i < jacobi_iters; ++i) { push3(m_pso_jacobi, p_in_b ? m_buf_p_b : m_buf_p_a, m_buf_div, p_in_b ? m_buf_p_a : m_buf_p_b); p_in_b = !p_in_b; }
	m_last_p_in_b = p_in_b; push3(m_pso_project, m_buf_vel_b, p_in_b ? m_buf_p_b : m_buf_p_a, m_buf_vel_a);
	double gpu_ms = 0.0;
	if (const Result<void> res = m_runtime->dispatch_batch_sync(descs, d, &gpu_ms); !res) return res.error();
	m_last_stats = {gpu_ms, ex, ey, ez, d, true}; return Result<void>::success();
}
Result<void> WaterSolver::step(float dt, const substrate::AdaptiveBudget &budget) noexcept { step_shallow_water(dt); return step_3d_gpu(dt, budget); }
void WaterSolver::sample_surface_and_grad(float local_x, float local_z, float &out_eta, float &out_dx, float &out_dz, float &out_vx, float &out_vz) const noexcept {
	out_eta = out_dx = out_dz = out_vx = out_vz = 0.0f;
	if (m_sw_nx < 2u || m_sw_nz < 2u) return;
	const float inv_dx = 1.0f / m_sw_dx, gx = (local_x - m_sw_origin_x) * inv_dx, gz = (local_z - m_sw_origin_z) * inv_dx;
	if (gx < 0.0f || gz < 0.0f || gx > static_cast<float>(m_sw_nx) || gz > static_cast<float>(m_sw_nz)) return;
	auto bilerp = [](const float *f, uint32_t w, uint32_t h, float fx, float fz) noexcept {
		const float cx = std::clamp(fx, 0.0f, static_cast<float>(w - 1u)), cz = std::clamp(fz, 0.0f, static_cast<float>(h - 1u));
		const uint32_t x0 = static_cast<uint32_t>(cx), z0 = static_cast<uint32_t>(cz), x1 = std::min(x0 + 1u, w - 1u), z1 = std::min(z0 + 1u, h - 1u);
		const float tx = cx - static_cast<float>(x0), tz = cz - static_cast<float>(z0);
		const float a = f[z0 * w + x0] + (f[z0 * w + x1] - f[z0 * w + x0]) * tx, b = f[z1 * w + x0] + (f[z1 * w + x1] - f[z1 * w + x0]) * tx;
		return a + (b - a) * tz;
	};
	const float ex = gx - 0.5f, ez = gz - 0.5f;
	out_eta = bilerp(m_eta.data(), m_sw_nx, m_sw_nz, ex, ez);
	out_dx = 0.5f * inv_dx * (bilerp(m_eta.data(), m_sw_nx, m_sw_nz, ex + 1.0f, ez) - bilerp(m_eta.data(), m_sw_nx, m_sw_nz, ex - 1.0f, ez));
	out_dz = 0.5f * inv_dx * (bilerp(m_eta.data(), m_sw_nx, m_sw_nz, ex, ez + 1.0f) - bilerp(m_eta.data(), m_sw_nx, m_sw_nz, ex, ez - 1.0f));
	out_vx = bilerp(m_vx.data(), m_sw_nx + 1u, m_sw_nz, gx, ez); out_vz = bilerp(m_vz.data(), m_sw_nx, m_sw_nz + 1u, ex, gz);
}
void WaterSolver::world_to_3d_coords(float lx, float ly, float lz, float &out_gx, float &out_gy, float &out_gz, float &out_ec_x, float &out_ec_y, float &out_ec_z) const noexcept {
	const float span_x = static_cast<float>(m_desc.dim_x) * m_desc.cell_size, span_z = static_cast<float>(m_desc.dim_z) * m_desc.cell_size;
	out_ec_x = span_x / static_cast<float>(m_active_3d_x); out_ec_y = m_desc.rest_depth / static_cast<float>(m_active_3d_y); out_ec_z = span_z / static_cast<float>(m_active_3d_z);
	out_gx = (lx + 0.5f * span_x) / out_ec_x - 0.5f; out_gy = (ly - (m_desc.surface_y - m_desc.rest_depth)) / out_ec_y - 0.5f; out_gz = (lz + 0.5f * span_z) / out_ec_z - 0.5f;
}
SimdVec3 WaterSolver::combine_water_vel(float vx, float vz, const SimdVec3 &v3) const noexcept { return (!m_last_stats.used_3d_gpu || m_active_3d_x == 0u) ? SimdVec3(vx, 0.0f, vz) : SimdVec3(combine_vel_axis(vx, v3.x()), v3.y(), combine_vel_axis(vz, v3.z())); }
SimdVec3 WaterSolver::sample_3d_vel_pressure(float lx, float ly, float lz, float *out_p) const noexcept {
	if (out_p != nullptr) *out_p = 0.0f;
	if (!m_gpu_ready || !m_last_stats.used_3d_gpu || m_active_3d_x == 0u) return SimdVec3::zero();
	float gx = 0.0f, gy = 0.0f, gz = 0.0f, ecx = 0.0f, ecy = 0.0f, ecz = 0.0f;
	world_to_3d_coords(lx, ly, lz, gx, gy, gz, ecx, ecy, ecz);
	const int32_t ix = static_cast<int32_t>(std::floor(gx + 0.5f)), iy = static_cast<int32_t>(std::floor(gy + 0.5f)), iz = static_cast<int32_t>(std::floor(gz + 0.5f));
	if (ix < 0 || iy < 0 || iz < 0 || ix >= static_cast<int32_t>(m_active_3d_x) || iy >= static_cast<int32_t>(m_active_3d_y) || iz >= static_cast<int32_t>(m_active_3d_z)) return SimdVec3::zero();
	const uint32_t idx = voxel_idx(static_cast<uint32_t>(ix), static_cast<uint32_t>(iy), static_cast<uint32_t>(iz), m_active_3d_x, m_active_3d_y);
	const auto *vel = static_cast<const uint16_t *>(m_runtime->buffer_contents(m_buf_vel_a));
	if (out_p != nullptr) *out_p = f16_to_f32(static_cast<const uint16_t *>(m_runtime->buffer_contents(m_last_p_in_b ? m_buf_p_b : m_buf_p_a))[idx]);
	return SimdVec3(f16_to_f32(vel[idx * 4u + 0u]), f16_to_f32(vel[idx * 4u + 1u]), f16_to_f32(vel[idx * 4u + 2u]));
}

WaterSample WaterSolver::sample_water(const matter::SpacePos &world_p, const matter::GravityField *gravity) const noexcept {
	WaterSample out{};
	if (!m_initialized) return out;
	const SimdDVec3 lp = world_p - m_desc.origin;
	const double min_x = m_sw_origin_x, max_x = min_x + static_cast<double>(m_sw_nx) * m_sw_dx, min_z = m_sw_origin_z, max_z = min_z + static_cast<double>(m_sw_nz) * m_sw_dx;
	if (!lp.is_finite() || lp.x() < min_x || lp.x() > max_x || lp.z() < min_z || lp.z() > max_z) { out.surface_y = m_desc.surface_y; return out; }
	const float lx = static_cast<float>(lp.x()), ly = static_cast<float>(lp.y()), lz = static_cast<float>(lp.z());
	float eta = 0.0f, dx = 0.0f, dz = 0.0f, vx = 0.0f, vz = 0.0f, p3 = 0.0f;
	sample_surface_and_grad(lx, lz, eta, dx, dz, vx, vz);
	const SimdVec3 v3 = sample_3d_vel_pressure(lx, ly, lz, &p3);
	out.surface_y = m_desc.surface_y + eta; out.depth = out.surface_y - ly; out.submerged = (out.depth > 0.0f);
	if (out.submerged) {
		const float g_mag = sample_g_mag(gravity, world_p, m_desc.gravity);
		out.velocity = combine_water_vel(vx, vz, v3);
		out.pressure = m_desc.density_kg_m3 * (g_mag * out.depth + std::fabs(p3));
		out.pressure_pa = 101325.0f + m_desc.density_kg_m3 * g_mag * std::max(0.0f, out.depth);
	} else out.pressure_pa = 101325.0f;
	return out;
}

void WaterSolver::inject_3d_world_nudge(const SimdDVec3 &lp, const SimdVec3 &vel, float radius, float weight) noexcept {
	if (!m_gpu_ready || !m_last_stats.used_3d_gpu || m_active_3d_x == 0u) return;
	float gx = 0.0f, gy = 0.0f, gz = 0.0f, ecx = 0.0f, ecy = 0.0f, ecz = 0.0f;
	world_to_3d_coords(static_cast<float>(lp.x()), static_cast<float>(lp.y()), static_cast<float>(lp.z()), gx, gy, gz, ecx, ecy, ecz);
	const int32_t ix = std::clamp(static_cast<int32_t>(std::floor(gx + 0.5f)), 0, static_cast<int32_t>(m_active_3d_x) - 1);
	const int32_t iy = std::clamp(static_cast<int32_t>(std::floor(gy + 0.5f)), 0, static_cast<int32_t>(m_active_3d_y) - 1);
	const int32_t iz = std::clamp(static_cast<int32_t>(std::floor(gz + 0.5f)), 0, static_cast<int32_t>(m_active_3d_z) - 1);
	write_3d_impulse_fp16(static_cast<uint16_t *>(m_runtime->buffer_contents(m_buf_vel_a)), m_active_3d_x, m_active_3d_y, m_active_3d_z, ix, iy, iz, std::clamp(radius / std::max(0.5f * (ecx + ecz), 1.0e-4f), 1.0f, 8.0f), 1.0f, vel * weight, 0.0f);
}

[[nodiscard]] inline bool in_tank_aabb(const SimdDVec3 &lp, double r, double x0, double x1, double z0, double z1, double y0, double y1) noexcept { return std::isfinite(r) && lp.x() >= x0 - r && lp.x() <= x1 + r && lp.z() >= z0 - r && lp.z() <= z1 + r && lp.y() >= y0 - r && lp.y() <= y1 + r; }

uint32_t WaterSolver::wake_sleeping_in_waves(matter::BodyStore &bodies, const geom::ShapeStore &shapes, const matter::GravityField *gravity) const noexcept {
	if (!m_initialized) return 0u;
	const auto pos_col = bodies.positions(); const auto rot_col = bodies.rotations();
	const auto invm_col = bodies.inv_masses(); const auto mt_col = bodies.motion_types();
	const auto act_col = bodies.active_flags(); const auto sh_col = bodies.shapes();
	const uint8_t dyn_tag = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const double x0 = m_sw_origin_x, x1 = x0 + static_cast<double>(m_sw_nx) * m_sw_dx;
	const double z0 = m_sw_origin_z, z1 = z0 + static_cast<double>(m_sw_nz) * m_sw_dx;
	const double y0 = m_desc.surface_y - m_desc.rest_depth, y1 = m_desc.surface_y + std::max(4.0, 0.85 * m_desc.rest_depth);
	uint32_t woken = 0u;
	for (uint32_t s = 0u; s < static_cast<uint32_t>(bodies.size()); ++s) {
		if (act_col[s] != 0u || mt_col[s] != dyn_tag || invm_col[s] <= 0.0f) continue;
		const BuoyancyBodyParams *bp = !m_buoyancy_params.empty() ? find_buoyancy_params(bodies.handle_at_slot(s)) : nullptr;
		const SimdDVec3 lpd = pos_col[s] - m_desc.origin;
		const geom::ShapeRecord *rec = lpd.is_finite() ? shapes.find(sh_col[s]) : nullptr;
		if (rec == nullptr || rec->kind == geom::ShapeKind::Empty || rec->kind == geom::ShapeKind::Plane) continue;
		const double r_pad = shape_bound_pad(rec);
		if (!in_tank_aabb(lpd, r_pad, x0, x1, z0, z1, y0, y1)) continue;
		const SimdVec3 lp = lpd.to_vec3f();
		float eta = 0.0f, dx = 0.0f, dz = 0.0f, wx = 0.0f, wz = 0.0f;
		sample_surface_and_grad(lp.x(), lp.z(), eta, dx, dz, wx, wz);
		if (lpd.y() - r_pad > static_cast<double>(m_desc.surface_y + eta)) continue;
		const SimdVec3 pn = SimdVec3(-std::clamp(dx, -0.75f, 0.75f), 1.0f, -std::clamp(dz, -0.75f, 0.75f)).normalized();
		SubmersionResult sub{};
		eval_shape_submersion(shapes, sh_col[s], lp, rot_col[s].to_quat_f32(), SimdVec3::splat(1.0f), pn, SimdVec3::dot(pn, SimdVec3(lp.x(), m_desc.surface_y + eta, lp.z())), 0u, sub);
		float vol_sub = sub.volume_sub;
		if (bp != nullptr && bp->displaced_volume_m3 > 0.0f && sub.volume_total > 0.0f) vol_sub = bp->displaced_volume_m3 * std::clamp(sub.volume_sub / sub.volume_total, 0.0f, 1.0f);
		if (vol_sub <= 1.0e-7f) continue;
		const SimdVec3 v_w = combine_water_vel(wx, wz, sample_3d_vel_pressure(lp.x(), lp.y(), lp.z(), nullptr));
		const float g_mag = sample_g_mag(gravity, pos_col[s], m_desc.gravity, bodies.handle_at_slot(s));
		const float eff_m = (1.0f / invm_col[s]) + ((bp != nullptr) ? bp->ballast_mass_kg : 0.0f);
		if (std::fabs(eta) > 0.005f || v_w.length_sq() > 0.01f || (g_mag > 1.0e-4f && m_desc.density_kg_m3 * vol_sub > eff_m * 1.05f))
			if (bodies.activate(bodies.handle_at_slot(s))) ++woken;
	}
	return woken;
}

void WaterSolver::couple_bodies(const matter::BodyStore &bodies, const geom::ShapeStore &shapes, float dt, core::AlignedBuffer<matter::FluidWrench> &out_wrenches, const matter::GravityField *gravity) noexcept {
	out_wrenches.clear();
	if (!m_initialized || dt <= 0.0f) return;
	const auto pos_col = bodies.positions(); const auto rot_col = bodies.rotations();
	const auto vel_col = bodies.linear_velocities(), ang_col = bodies.angular_velocities(), force_col = bodies.forces(), torque_col = bodies.torques();
	const auto invm_col = bodies.inv_masses(); const auto invi_col = bodies.inv_inertia_diags(); const auto irot_col = bodies.inertia_rots();
	const auto mt_col = bodies.motion_types(); const auto sh_col = bodies.shapes();
	const float rho = m_desc.density_kg_m3, safe_dt = std::max(dt, 1.0e-5f);
	const uint8_t dyn_tag = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const double x0 = m_sw_origin_x, x1 = x0 + static_cast<double>(m_sw_nx) * m_sw_dx;
	const double z0 = m_sw_origin_z, z1 = z0 + static_cast<double>(m_sw_nz) * m_sw_dx;
	const double y0 = m_desc.surface_y - m_desc.rest_depth, y1 = m_desc.surface_y + std::max(4.0, 0.85 * m_desc.rest_depth);
	const bool has_hydro = !m_hydro_surfaces.empty(), has_buoy_ov = !m_buoyancy_params.empty();
	struct PendingDisp { SimdVec3 cob, v_rel; float r, inj; bool nudge3d; };
	core::AlignedBuffer<PendingDisp, 16> pending_disps;
	core::AlignedBuffer<uint32_t, 64> slot_to_wrench;
	if (has_hydro && slot_to_wrench.try_resize(bodies.size(), kInvalidIndex) != ErrorCode::Ok) return;
	for (const uint32_t slot : bodies.active_slots()) {
		const uint8_t mt = mt_col[slot];
		if (mt == static_cast<uint8_t>(matter::MotionType::Static)) continue;
		const BuoyancyBodyParams *bp = has_buoy_ov ? find_buoyancy_params(bodies.handle_at_slot(slot)) : nullptr;
		const SimdDVec3 lpd = pos_col[slot] - m_desc.origin;
		const geom::ShapeRecord *rec = lpd.is_finite() ? shapes.find(sh_col[slot]) : nullptr;
		const bool has_shape = (rec != nullptr && rec->kind != geom::ShapeKind::Empty && rec->kind != geom::ShapeKind::Plane);
		if (!lpd.is_finite() || (!has_shape && bp == nullptr)) continue;
		const SimdDVec3 g_vec = (gravity != nullptr) ? gravity->acceleration_at_for_body(pos_col[slot], bodies.handle_at_slot(slot)) : SimdDVec3(0.0, -static_cast<double>(m_desc.gravity), 0.0);
		const double r_pad = has_shape ? shape_bound_pad(rec) : 0.0;
		const bool in_tank = in_tank_aabb(lpd, r_pad, x0, x1, z0, z1, y0, y1);
		if (!in_tank && (bp == nullptr || bp->ballast_mass_kg <= 0.0f || mt != dyn_tag)) continue;
		const SimdVec3 lp = lpd.to_vec3f(), bv = vel_col[slot].to_vec3f(), bw = ang_col[slot].to_vec3f();
		const SimdQuat rot = rot_col[slot].to_quat_f32();
		float eta = 0.0f, dx = 0.0f, dz = 0.0f, wx = 0.0f, wz = 0.0f;
		if (in_tank) sample_surface_and_grad(lp.x(), lp.z(), eta, dx, dz, wx, wz);
		const SimdVec3 pn = SimdVec3(-std::clamp(dx, -0.75f, 0.75f), 1.0f, -std::clamp(dz, -0.75f, 0.75f)).normalized();
		const float pd = SimdVec3::dot(pn, SimdVec3(lp.x(), m_desc.surface_y + eta, lp.z()));
		SubmersionResult sub{};
		if (in_tank && has_shape) eval_shape_submersion(shapes, sh_col[slot], lp, rot, SimdVec3::splat(1.0f), pn, pd, 0u, sub);
		if (bp != nullptr && bp->displaced_volume_m3 > 0.0f) {
			const float old_sub = sub.volume_sub;
			const float g_frac = (sub.volume_total > 0.0f) ? std::clamp(old_sub / sub.volume_total, 0.0f, 1.0f) : ((in_tank && lp.y() < m_desc.surface_y + eta) ? 1.0f : 0.0f);
			sub.volume_total = bp->displaced_volume_m3; sub.volume_sub = bp->displaced_volume_m3 * g_frac;
			if (sub.area_ref <= 0.0f) { sub.area_ref = std::pow(sub.volume_total, 2.0f / 3.0f); sub.radius_eff = std::pow(sub.volume_total, 1.0f / 3.0f); }
			if (old_sub > 1.0e-7f) sub.cob_weighted = sub.cob_weighted * (sub.volume_sub / old_sub);
			else if (sub.volume_sub > 0.0f) sub.cob_weighted = lp * sub.volume_sub;
		}
		const bool has_ballast = (bp != nullptr && bp->ballast_mass_kg > 0.0f && mt == dyn_tag);
		if ((sub.volume_total <= 0.0f || sub.volume_sub <= 1.0e-7f) && !has_ballast) continue;
		const float frac = (sub.volume_total > 0.0f) ? std::clamp(sub.volume_sub / sub.volume_total, 0.0f, 1.0f) : 0.0f;
		const SimdVec3 cob_geom = (sub.volume_sub > 1.0e-7f) ? (sub.cob_weighted / sub.volume_sub) : lp;
		const SimdVec3 r_cb = (cob_geom - lp) + ((bp != nullptr) ? rot.rotate(bp->cob_offset_local) : SimdVec3::zero());
		float ec = 0.0f, dxc = 0.0f, dzc = 0.0f, wxc = 0.0f, wzc = 0.0f;
		if (frac > 0.0f) sample_surface_and_grad(cob_geom.x(), cob_geom.z(), ec, dxc, dzc, wxc, wzc);
		const SimdVec3 v_water = (frac > 0.0f) ? combine_water_vel(wxc, wzc, sample_3d_vel_pressure(cob_geom.x(), cob_geom.y(), cob_geom.z(), nullptr)) : SimdVec3::zero();
		const SimdVec3 v_rel_cm = bv - v_water;
		if (frac > 0.0f && v_rel_cm.length_sq() > 1.0e-4f) {
			const float area_scale = std::clamp((sub.radius_eff * sub.radius_eff) / std::max(m_sw_dx * m_sw_dx, 1.0e-4f), 0.0f, 1.0f);
			const float hull_r = std::max(sub.radius_eff, 0.5f * m_sw_dx), inj = std::clamp(dt * 3.0f * (0.25f + 0.75f * frac) * area_scale, 0.0f, 0.35f);
			if (inj > 1.0e-5f) (void)pending_disps.try_push_back(PendingDisp{cob_geom, v_rel_cm, hull_r, inj, m_gpu_ready && m_last_stats.used_3d_gpu && m_active_3d_x != 0u && v_rel_cm.length_sq() > 1.0e-2f});
		}
		if (mt != dyn_tag) continue;
		const SimdVec3 v_rel = (bv + SimdVec3::cross(bw, r_cb)) - v_water; const float v_len = v_rel.length();
		SimdDVec3 f_diss_d = SimdDVec3::zero(), t_diss_d = SimdDVec3::zero(), f_buoy_d = SimdDVec3::zero();
		if (frac > 0.0f) {
			const float fb = rho * sub.volume_sub * static_cast<float>(g_vec.length());
			const float area = std::max(sub.area_ref * std::pow(frac, 2.0f / 3.0f), 1.0e-4f);
			SimdVec3 f_drag = -v_rel * (0.5f * rho * m_desc.drag_coefficient * area * v_len + rho * m_desc.viscosity * area * 4.0f);
			const SimdVec3 ii = invi_col[slot]; const math::DQuat eff_rot = bodies.effective_inertia_rotation(slot); const math::SimdQuat irot = irot_col[slot];
			if (invm_col[slot] > 0.0f && v_len > 1.0e-6f) {
				const SimdDVec3 rxu_l = eff_rot.inv_rotate(SimdDVec3::from_vec3f(SimdVec3::cross(r_cb, v_rel / v_len)));
				const double k_eff = static_cast<double>(invm_col[slot]) + rxu_l.x() * rxu_l.x() * ii.x() + rxu_l.y() * rxu_l.y() * ii.y() + rxu_l.z() * rxu_l.z() * ii.z();
				const float max_d = (k_eff > 1.0e-12) ? static_cast<float>(0.85 * static_cast<double>(v_len) / (k_eff * safe_dt)) : 0.0f, fl = f_drag.length();
				if (!std::isfinite(fl) || fl > max_d) f_drag = (std::isfinite(fl) && fl > 0.0f) ? (f_drag * (max_d / fl)) : SimdVec3::zero();
			}
			SimdVec3 td = SimdVec3::zero();
			if (const float wl = bw.length(); wl > 1.0e-6f) {
				const float r3 = std::max(sub.radius_eff * sub.radius_eff * sub.radius_eff, 0.01f);
				td = -bw * (rho * m_desc.angular_drag * area * r3 * (0.5f * wl + 0.5f));
				const SimdDVec3 wh_l = eff_rot.inv_rotate(SimdDVec3::from_vec3f(bw / wl));
				const double k_w = wh_l.x() * wh_l.x() * ii.x() + wh_l.y() * wh_l.y() * ii.y() + wh_l.z() * wh_l.z() * ii.z();
				const float max_t = (k_w > 1.0e-12) ? static_cast<float>(0.85 * static_cast<double>(wl) / (k_w * safe_dt)) : 0.0f, tl = td.length();
				if (!std::isfinite(tl) || tl > max_t) td = (std::isfinite(tl) && tl > 0.0f) ? (td * (max_t / tl)) : SimdVec3::zero();
			}
			f_diss_d = SimdDVec3::from_vec3f(f_drag); t_diss_d = SimdDVec3::from_vec3f(SimdVec3::cross(r_cb, f_drag) + td);
			clamp_passive_wrench_6dof(SimdDVec3::from_vec3f(bv - v_water), rot_col[slot], ang_col[slot], invm_col[slot], ii, safe_dt, f_diss_d, t_diss_d, irot);
			f_buoy_d = SimdDVec3::from_vec3f(pn * fb);
		}
		const SimdDVec3 f_bal_d = has_ballast ? (g_vec * static_cast<double>(bp->ballast_mass_kg)) : SimdDVec3::zero();
		const uint32_t out_idx = static_cast<uint32_t>(out_wrenches.size());
		if (out_wrenches.try_push_back(matter::FluidWrench{slot, frac, 0.5f * rho * v_len * v_len, 0u, f_buoy_d + f_bal_d + f_diss_d, SimdDVec3::cross(SimdDVec3::from_vec3f(r_cb), f_buoy_d) + t_diss_d}) == ErrorCode::Ok && has_hydro)
			slot_to_wrench[slot] = out_idx;
	}
	if (has_hydro) {
		const auto active_flags = bodies.active_flags();
		for (const HydroSurface &hs : m_hydro_surfaces.span()) {
			const uint32_t slot = bodies.slot_of(hs.body);
			if (slot == kInvalidIndex || active_flags[slot] == 0u || mt_col[slot] != dyn_tag || invm_col[slot] <= 0.0f || hs.spec.area <= 0.0f) continue;
			const SimdDVec3 r_cp_d = rot_col[slot].rotate(SimdDVec3(hs.spec.local_cp));
			const WaterSample ws = sample_water(pos_col[slot].translated(r_cp_d), gravity);
			if (!ws.submerged) continue;
			uint32_t w_idx = slot_to_wrench[slot]; const double eff_rho = static_cast<double>(rho);
			const FluidSurfaceEval ev = evaluate_fluid_surface(hs.spec, rot_col[slot], vel_col[slot], ang_col[slot], SimdDVec3(ws.velocity), eff_rho, 1480.0, invm_col[slot], invi_col[slot], safe_dt, irot_col[slot]);
			const float q_cp = static_cast<float>(std::min(0.5 * eff_rho * (SimdDVec3(ws.velocity) - (vel_col[slot] + SimdDVec3::cross(ang_col[slot], r_cp_d))).length_sq(), 1.0e30));
			if (w_idx == kInvalidIndex) { if (out_wrenches.try_push_back(matter::FluidWrench{slot, 1.0f, q_cp, 0u, ev.force_world, ev.torque_world}) == ErrorCode::Ok) slot_to_wrench[slot] = static_cast<uint32_t>(out_wrenches.size()) - 1u; }
			else { out_wrenches[w_idx].force += ev.force_world; out_wrenches[w_idx].torque += ev.torque_world; out_wrenches[w_idx].dynamic_pressure = std::max(out_wrenches[w_idx].dynamic_pressure, q_cp); }
		}
	}
	if (has_buoy_ov || m_desc.auto_added_mass) {
		for (matter::FluidWrench &w : out_wrenches.span()) {
			const uint32_t slot = w.body_slot; if (w.submerged_fraction <= 0.0f || invm_col[slot] <= 0.0f) continue;
			const BuoyancyBodyParams *bp = has_buoy_ov ? find_buoyancy_params(bodies.handle_at_slot(slot)) : nullptr;
			SimdVec3 ma = SimdVec3::zero(), ia = SimdVec3::zero();
			const bool has_ma = bp != nullptr && (bp->added_mass_diag.x() != 0.0f || bp->added_mass_diag.y() != 0.0f || bp->added_mass_diag.z() != 0.0f);
			const bool has_ia = bp != nullptr && (bp->added_inertia_diag.x() != 0.0f || bp->added_inertia_diag.y() != 0.0f || bp->added_inertia_diag.z() != 0.0f);
			const bool want_auto = (bp == nullptr || bp->auto_added_mass_mode == 0u) ? m_desc.auto_added_mass : (bp->auto_added_mass_mode == 2u);
			if (want_auto) estimate_added_mass_and_inertia(shapes, sh_col[slot], rho, ma, ia);
			if (has_ma) ma = bp->added_mass_diag; if (has_ia) ia = bp->added_inertia_diag;
			if (!want_auto && !has_ma && !has_ia) continue;
			const double frac = w.submerged_fraction;
			if (ma.x() > 0.0f || ma.y() > 0.0f || ma.z() > 0.0f) {
				const double m = 1.0 / static_cast<double>(invm_col[slot]);
				const SimdDVec3 g_vec = (gravity != nullptr) ? gravity->acceleration_at_for_body(pos_col[slot], bodies.handle_at_slot(slot)) : SimdDVec3(0.0, -static_cast<double>(m_desc.gravity), 0.0);
				const SimdDVec3 fl = rot_col[slot].inv_rotate(w.force), fe = rot_col[slot].inv_rotate(force_col[slot]), gl = rot_col[slot].inv_rotate(g_vec);
				auto sf = [m, frac](double f_old, double f_ext, double g, float a) noexcept { if (!(a > 0.0f)) return f_old; const double mg = m * g; return (f_old + f_ext + mg) * (m / (m + static_cast<double>(a) * frac)) - mg - f_ext; };
				w.force = rot_col[slot].rotate(SimdDVec3(sf(fl.x(), fe.x(), gl.x(), ma.x()), sf(fl.y(), fe.y(), gl.y(), ma.y()), sf(fl.z(), fe.z(), gl.z(), ma.z())));
			}
			if (ia.x() > 0.0f || ia.y() > 0.0f || ia.z() > 0.0f) {
				const math::DQuat q_eff = bodies.effective_inertia_rotation(slot);
				const SimdDVec3 tl = q_eff.inv_rotate(w.torque), te = q_eff.inv_rotate(torque_col[slot]); const SimdVec3 ii = invi_col[slot];
				auto sc = [frac](double t_old, double t_ext, float a, float iv) noexcept { if (!(a > 0.0f) || !(iv > 0.0f)) return t_old; const double I = 1.0 / static_cast<double>(iv); return (t_old + t_ext) * (I / (I + static_cast<double>(a) * frac)) - t_ext; };
				w.torque = q_eff.rotate(SimdDVec3(sc(tl.x(), te.x(), ia.x(), ii.x()), sc(tl.y(), te.y(), ia.y(), ii.y()), sc(tl.z(), te.z(), ia.z(), ii.z())));
			}
		}
	}
	for (const PendingDisp &pd : pending_disps.span()) { inject_body_displacement(m_desc.origin.translated(SimdDVec3::from_vec3f(pd.cob)), pd.v_rel, pd.r, pd.inj); if (pd.nudge3d) inject_3d_world_nudge(SimdDVec3::from_vec3f(pd.cob), pd.v_rel, pd.r, pd.inj * 0.5f); }
}
Result<void> WaterSolver::inject_3d_velocity_impulse(uint32_t cx, uint32_t cy, uint32_t cz, float radius_cells, const SimdVec3 &vel, float dye) noexcept {
	if (!m_gpu_ready || m_runtime == nullptr) return ErrorCode::InvalidState;
	const uint32_t dx = m_active_3d_x = (m_active_3d_x > 0u) ? m_active_3d_x : m_desc.dim_x, dy = m_active_3d_y = (m_active_3d_y > 0u) ? m_active_3d_y : m_desc.dim_y, dz = m_active_3d_z = (m_active_3d_z > 0u) ? m_active_3d_z : m_desc.dim_z;
	write_3d_impulse_fp16(static_cast<uint16_t *>(m_runtime->buffer_contents(m_buf_vel_a)), dx, dy, dz, static_cast<int32_t>(cx), static_cast<int32_t>(cy), static_cast<int32_t>(cz), radius_cells, 2.0f, vel, dye); return Result<void>::success();
}
Result<void> WaterSolver::measure_3d_divergence(float &out_pre_rms_div, float &out_post_rms_div, float &out_post_max_div, uint32_t &out_nonfinite_count) const noexcept {
	out_pre_rms_div = out_post_rms_div = out_post_max_div = 0.0f; out_nonfinite_count = 0u;
	if (!m_gpu_ready || m_runtime == nullptr || m_active_3d_x < 3u || m_active_3d_y < 3u || m_active_3d_z < 3u) return ErrorCode::InvalidState;
	const uint32_t dx = m_active_3d_x, dy = m_active_3d_y, dz = m_active_3d_z; const uint64_t count = static_cast<uint64_t>(dx) * dy * dz;
	const auto *vel = static_cast<const uint16_t *>(m_runtime->buffer_contents(m_buf_vel_a)), *div_buf = static_cast<const uint16_t *>(m_runtime->buffer_contents(m_buf_div)), *p_buf = static_cast<const uint16_t *>(m_runtime->buffer_contents(m_last_p_in_b ? m_buf_p_b : m_buf_p_a));
	double pre_sq = 0.0, post_sq = 0.0; float max_post = 0.0f; uint32_t bad = 0u;
	for (uint64_t i = 0u; i < count; ++i) {
		const float pre = f16_to_f32(div_buf[i]), p = f16_to_f32(p_buf[i]), vx = f16_to_f32(vel[i * 4u + 0u]), vy = f16_to_f32(vel[i * 4u + 1u]), vz = f16_to_f32(vel[i * 4u + 2u]), vw = f16_to_f32(vel[i * 4u + 3u]);
		if (!std::isfinite(pre) || !std::isfinite(p) || !std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz) || !std::isfinite(vw)) { ++bad; continue; }
		pre_sq += static_cast<double>(pre) * static_cast<double>(pre);
	}
	uint64_t interior = 0u;
	const float ec_x = (static_cast<float>(m_desc.dim_x) * m_desc.cell_size) / static_cast<float>(dx), ec_y = m_desc.rest_depth / static_cast<float>(dy), ec_z = (static_cast<float>(m_desc.dim_z) * m_desc.cell_size) / static_cast<float>(dz);
	const float h_ref = std::min({ec_x, ec_y, ec_z}), sx = h_ref / ec_x, sy = h_ref / ec_y, sz = h_ref / ec_z;
	for (uint32_t z = 1u; z + 1u < dz; ++z) for (uint32_t y = 1u; y + 1u < dy; ++y) for (uint32_t x = 1u; x + 1u < dx; ++x) {
		const uint32_t c_i = voxel_idx(x, y, z, dx, dy) * 4u;
		const float d = sx * (f16_to_f32(vel[voxel_idx(x + 1u, y, z, dx, dy) * 4u + 0u]) - f16_to_f32(vel[c_i + 0u])) + sy * (f16_to_f32(vel[voxel_idx(x, y + 1u, z, dx, dy) * 4u + 1u]) - f16_to_f32(vel[c_i + 1u])) + sz * (f16_to_f32(vel[voxel_idx(x, y, z + 1u, dx, dy) * 4u + 2u]) - f16_to_f32(vel[c_i + 2u]));
		if (std::isfinite(d)) { post_sq += static_cast<double>(d) * d; max_post = std::max(max_post, std::fabs(d)); ++interior; }
	}
	out_pre_rms_div = static_cast<float>(std::sqrt(pre_sq / static_cast<double>(std::max<uint64_t>(count, 1u)))); out_post_rms_div = static_cast<float>(std::sqrt(post_sq / static_cast<double>(std::max<uint64_t>(interior, 1u))));
	out_post_max_div = max_post; out_nonfinite_count = bad; return Result<void>::success();
}
} // namespace boil::fluid

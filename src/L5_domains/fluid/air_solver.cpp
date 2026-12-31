// Boil Physics Engine — Layer 5D Stratified Atmosphere, Wind/Vorticity & Aerodynamics Engine
// SPDX-License-Identifier: MIT

#include "L5_domains/fluid/air_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace boil::fluid {

namespace {

// Must stay bit-for-bit identical to BoilAirParams in shaders/boil_air_metal4.metal.
struct alignas(16) BoilAirParams {
	uint32_t nx, ny, nz, _pad0;
	float dt, inv_dx, vorticity_eps, damping;
	float viscosity, max_speed, time_sec, gust_strength;
	float ambient_vx, ambient_vy, ambient_vz, gust_freq;
};
static_assert(sizeof(BoilAirParams) == 64u, "BoilAirParams must be exactly 64 bytes");
static_assert(alignof(BoilAirParams) == 16u, "BoilAirParams must be 16-byte aligned");

constexpr uint64_t kMaxWakeCells = 256ull * 256ull * 256ull;
constexpr double kVacuumTaperFraction = 0.90;
constexpr float kMinFlowSpeed = 1.0e-4f;

[[nodiscard]] inline uint64_t cell_index(uint32_t x, uint32_t y, uint32_t z, uint32_t nx, uint32_t ny) noexcept {
	return (static_cast<uint64_t>(z) * ny + y) * nx + x;
}

[[nodiscard]] inline math::SimdVec3 cell_to_vec3(const AirWakeCell &c) noexcept {
	const float x = static_cast<float>(c.x);
	const float y = static_cast<float>(c.y);
	const float z = static_cast<float>(c.z);
	return (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) ? math::SimdVec3(x, y, z) : math::SimdVec3::zero();
}

[[nodiscard]] inline AirWakeCell vec3_to_cell(math::SimdVec3 v, float omega_mag) noexcept {
	if (!v.is_finite()) return AirWakeCell{};
	const float wx = std::isfinite(omega_mag) ? std::clamp(omega_mag, 0.0f, 60'000.0f) : 0.0f;
	return AirWakeCell{static_cast<_Float16>(v.x()), static_cast<_Float16>(v.y()), static_cast<_Float16>(v.z()), static_cast<_Float16>(wx)};
}

[[nodiscard]] inline math::SimdVec3 load_clamped(const AirWakeCell *f, int32_t x, int32_t y, int32_t z, uint32_t nx, uint32_t ny, uint32_t nz) noexcept {
	const uint32_t cx = static_cast<uint32_t>(std::clamp(x, 0, static_cast<int32_t>(nx) - 1));
	const uint32_t cy = static_cast<uint32_t>(std::clamp(y, 0, static_cast<int32_t>(ny) - 1));
	const uint32_t cz = static_cast<uint32_t>(std::clamp(z, 0, static_cast<int32_t>(nz) - 1));
	return cell_to_vec3(f[cell_index(cx, cy, cz, nx, ny)]);
}

[[nodiscard]] inline math::SimdVec3 sample_trilinear_raw(const AirWakeCell *f, float fx, float fy, float fz, uint32_t nx, uint32_t ny, uint32_t nz) noexcept {
	const float px = std::clamp(fx, 0.0f, static_cast<float>(nx - 1u));
	const float py = std::clamp(fy, 0.0f, static_cast<float>(ny - 1u));
	const float pz = std::clamp(fz, 0.0f, static_cast<float>(nz - 1u));
	const int32_t x0 = static_cast<int32_t>(std::floor(px));
	const int32_t y0 = static_cast<int32_t>(std::floor(py));
	const int32_t z0 = static_cast<int32_t>(std::floor(pz));
	const int32_t x1 = std::min(x0 + 1, static_cast<int32_t>(nx) - 1);
	const int32_t y1 = std::min(y0 + 1, static_cast<int32_t>(ny) - 1);
	const int32_t z1 = std::min(z0 + 1, static_cast<int32_t>(nz) - 1);
	const float tx = px - static_cast<float>(x0);
	const float ty = py - static_cast<float>(y0);
	const float tz = pz - static_cast<float>(z0);

	auto lerp = [](math::SimdVec3 a, math::SimdVec3 b, float t) noexcept { return a + (b - a) * t; };
	const math::SimdVec3 y0v = lerp(
		lerp(load_clamped(f, x0, y0, z0, nx, ny, nz), load_clamped(f, x1, y0, z0, nx, ny, nz), tx),
		lerp(load_clamped(f, x0, y1, z0, nx, ny, nz), load_clamped(f, x1, y1, z0, nx, ny, nz), tx), ty);
	const math::SimdVec3 y1v = lerp(
		lerp(load_clamped(f, x0, y0, z1, nx, ny, nz), load_clamped(f, x1, y0, z1, nx, ny, nz), tx),
		lerp(load_clamped(f, x0, y1, z1, nx, ny, nz), load_clamped(f, x1, y1, z1, nx, ny, nz), tx), ty);
	return lerp(y0v, y1v, tz);
}

[[nodiscard]] inline math::SimdVec3 compute_curl_raw(const AirWakeCell *f, int32_t x, int32_t y, int32_t z, uint32_t nx, uint32_t ny, uint32_t nz, float half_inv_dx) noexcept {
	const math::SimdVec3 vx_p = load_clamped(f, x + 1, y, z, nx, ny, nz);
	const math::SimdVec3 vx_m = load_clamped(f, x - 1, y, z, nx, ny, nz);
	const math::SimdVec3 vy_p = load_clamped(f, x, y + 1, z, nx, ny, nz);
	const math::SimdVec3 vy_m = load_clamped(f, x, y - 1, z, nx, ny, nz);
	const math::SimdVec3 vz_p = load_clamped(f, x, y, z + 1, nx, ny, nz);
	const math::SimdVec3 vz_m = load_clamped(f, x, y, z - 1, nx, ny, nz);
	return math::SimdVec3(
		(vy_p.z() - vy_m.z()) - (vz_p.y() - vz_m.y()),
		(vz_p.x() - vz_m.x()) - (vx_p.z() - vx_m.z()),
		(vx_p.y() - vx_m.y()) - (vy_p.x() - vy_m.x())) * half_inv_dx;
}

[[nodiscard]] inline float projected_box_area(math::SimdVec3 he, math::SimdVec3 dir_local) noexcept {
	const math::SimdVec3 d = dir_local.abs();
	const float sx = std::max(he.x() * 2.0f, 0.0f);
	const float sy = std::max(he.y() * 2.0f, 0.0f);
	const float sz = std::max(he.z() * 2.0f, 0.0f);
	return d.x() * (sy * sz) + d.y() * (sx * sz) + d.z() * (sx * sy);
}

[[nodiscard]] inline float projected_axial_area(float r, float h, float abs_dy, bool rounded_caps) noexcept {
	const float cos_t = std::min(abs_dy, 1.0f);
	const float sin_t = std::sqrt(std::max(0.0f, 1.0f - cos_t * cos_t));
	const float cap = units::kPiF * r * r * (rounded_caps ? 1.0f : cos_t);
	return cap + (2.0f * r) * h * sin_t;
}

inline void estimate_shape_drag_geometry(const geom::ShapeStore &shapes, ShapeHandle handle, math::SimdVec3 dir_local, float &out_area, float &out_rad, uint32_t depth) noexcept {
	out_area = out_rad = 0.0f;
	if (!handle.is_valid() || depth > 8u) return;
	const geom::ShapeRecord *rec = shapes.find(handle);
	if (rec == nullptr) return;
	switch (rec->kind) {
	case geom::ShapeKind::Empty: case geom::ShapeKind::Plane: return;
	case geom::ShapeKind::Sphere: {
		const float r = std::max(rec->primitive.data.sphere.radius, 0.0f);
		out_area = units::kPiF * r * r; out_rad = r; return;
	}
	case geom::ShapeKind::Box: {
		const math::SimdVec3 he = rec->primitive.data.box.half_extents + math::SimdVec3::splat(std::max(rec->primitive.data.box.convex_radius, 0.0f));
		out_area = projected_box_area(he, dir_local); out_rad = std::max(he.x(), std::max(he.y(), he.z())); return;
	}
	case geom::ShapeKind::Capsule: {
		const auto &cap = rec->primitive.data.capsule; const float r = std::max(cap.radius, 0.0f);
		out_area = projected_axial_area(r, std::max(cap.half_height * 2.0f, 0.0f), std::abs(dir_local.y()), true); out_rad = cap.half_height + r; return;
	}
	case geom::ShapeKind::TaperedCapsule: {
		const auto &tc = rec->primitive.data.tapered_capsule; const float r = 0.5f * std::max(tc.top_radius + tc.bottom_radius, 0.0f);
		out_area = projected_axial_area(r, std::max(tc.half_height * 2.0f, 0.0f), std::abs(dir_local.y()), true); out_rad = tc.half_height + r; return;
	}
	case geom::ShapeKind::Cylinder: {
		const auto &cyl = rec->primitive.data.cylinder; const float cr = std::max(cyl.convex_radius, 0.0f);
		const float r = std::max(cyl.radius + cr, 0.0f), hh = std::max(cyl.half_height + cr, 0.0f);
		out_area = projected_axial_area(r, 2.0f * hh, std::abs(dir_local.y()), false); out_rad = std::max(r, hh); return;
	}
	case geom::ShapeKind::TaperedCylinder: {
		const auto &tc = rec->primitive.data.tapered_cylinder; const float cr = std::max(tc.convex_radius, 0.0f);
		const float r = 0.5f * std::max(tc.top_radius + tc.bottom_radius, 0.0f) + cr, hh = std::max(tc.half_height + cr, 0.0f);
		out_area = projected_axial_area(r, 2.0f * hh, std::abs(dir_local.y()), false); out_rad = std::max(r, hh); return;
	}
	case geom::ShapeKind::Scaled: {
		const math::SimdVec3 s = rec->decorator.scale.abs();
		estimate_shape_drag_geometry(shapes, rec->decorator.child, (dir_local * s).normalized_or(dir_local), out_area, out_rad, depth + 1u);
		const float s_avg = (s.x() + s.y() + s.z()) * (1.0f / 3.0f);
		out_area *= s_avg * s_avg; out_rad *= std::max(s.x(), std::max(s.y(), s.z())); return;
	}
	case geom::ShapeKind::Transformed:
		estimate_shape_drag_geometry(shapes, rec->decorator.child, rec->decorator.rotation.inv_rotate(dir_local), out_area, out_rad, depth + 1u); return;
	case geom::ShapeKind::OffsetCom:
		estimate_shape_drag_geometry(shapes, rec->decorator.child, dir_local, out_area, out_rad, depth + 1u); return;
	default:
		if (!rec->local_bounds.is_valid()) return;
		const math::SimdVec3 he = rec->local_bounds.half_extents();
		out_area = projected_box_area(he, dir_local); out_rad = std::max(he.x(), std::max(he.y(), he.z())); return;
	}
}

[[nodiscard]] inline bool validate_desc(const AtmosphereDesc &d) noexcept {
	if (!std::isfinite(d.sea_level_y) || std::abs(d.sea_level_y) > 1.0e15 || !d.planet_center.is_finite()) return false;
	if (d.spherical && (!std::isfinite(d.planet_radius) || d.planet_radius <= 0.0)) return false;
	if (!std::isfinite(d.sea_level_density) || d.sea_level_density < 0.0 ||
	    !std::isfinite(d.scale_height) || d.scale_height <= 0.0 ||
	    !std::isfinite(d.vacuum_cutoff_altitude) || d.vacuum_cutoff_altitude <= 0.0 ||
	    !std::isfinite(d.sea_level_pressure) || d.sea_level_pressure < 0.0 ||
	    !std::isfinite(d.gas_constant_r) || d.gas_constant_r <= 0.0 ||
	    !std::isfinite(d.temperature_k) || d.temperature_k < 0.0 ||
	    !std::isfinite(d.adiabatic_index) || d.adiabatic_index <= 0.0 ||
	    !d.ambient_wind.is_finite() || !std::isfinite(d.gust_strength) || !std::isfinite(d.gust_frequency) ||
	    !d.grid_origin.is_finite() || !std::isfinite(d.cell_size) || d.cell_size <= 0.0f ||
	    !std::isfinite(d.vorticity_confinement) || !std::isfinite(d.wake_damping) ||
	    !std::isfinite(d.wake_viscosity) || !std::isfinite(d.wake_max_speed)) return false;
	if (d.grid_nx > 0u || d.grid_ny > 0u || d.grid_nz > 0u) {
		if (d.grid_nx < 3u || d.grid_ny < 3u || d.grid_nz < 3u) return false;
		if (static_cast<uint64_t>(d.grid_nx) * d.grid_ny * d.grid_nz > kMaxWakeCells) return false;
	}
	return true;
}

inline void clamp_passive_wrench_6dof(
	math::SimdDVec3 v0, const math::DQuat &rot, math::SimdDVec3 w_world, double inv_m, math::SimdVec3 inv_i,
	double dt, math::SimdDVec3 &io_f, math::SimdDVec3 &io_tau) noexcept {
	const math::SimdDVec3 w0 = rot.inv_rotate(w_world), tl = rot.inv_rotate(io_tau), ii(inv_i);
	const double a = dt * dt * (inv_m * io_f.length_sq() + ii.x() * tl.x() * tl.x() + ii.y() * tl.y() * tl.y() + ii.z() * tl.z() * tl.z());
	if (!std::isfinite(a) || a <= 0.0) { if (!std::isfinite(a)) { io_f = io_tau = math::SimdDVec3::zero(); } return; }
	const double b = dt * (math::SimdDVec3::dot(v0, io_f) + math::SimdDVec3::dot(w0, tl));
	if (!std::isfinite(b) || b >= 0.0) { io_f = io_tau = math::SimdDVec3::zero(); return; }
	if (2.0 * b + a > 0.0) { const double alpha = std::clamp(-b / a, 0.0, 1.0); io_f *= alpha; io_tau *= alpha; }
}

} // namespace

AirSolver::~AirSolver() noexcept { shutdown(); }

Result<void> AirSolver::init(const AtmosphereDesc &desc, gpu::MetalRuntime *metal_runtime, const char *metallib_path) noexcept {
	if (!validate_desc(desc)) return ErrorCode::InvalidArgument;
	shutdown();
	m_desc = desc;
	m_active_nx = desc.grid_nx; m_active_ny = desc.grid_ny; m_active_nz = desc.grid_nz;
	m_time_sec = 0.0;
	m_active_buf = 0u;
	m_last_step_used_gpu = false;

	const uint64_t count = wake_cell_count();
	if (count == 0u) return Result<void>::success();
	const uint64_t bytes = count * sizeof(AirWakeCell);

	if (metal_runtime != nullptr) {
		auto pso = metal_runtime->create_pipeline("boil_air3d_vorticity_advect_fp16");
		if (!pso.ok() && metallib_path != nullptr && metal_runtime->load_library_from_file(metallib_path).ok()) {
			pso = metal_runtime->create_pipeline("boil_air3d_vorticity_advect_fp16");
		}
		if (pso.ok()) {
			auto b0 = metal_runtime->create_shared_buffer(bytes);
			auto b1 = metal_runtime->create_shared_buffer(bytes);
			if (b0.ok() && b1.ok()) {
				m_metal = metal_runtime;
				m_pipeline = pso.value();
				m_gpu_vel[0] = b0.value();
				m_gpu_vel[1] = b1.value();
				m_gpu_ptr[0] = static_cast<AirWakeCell *>(metal_runtime->buffer_contents(m_gpu_vel[0]));
				m_gpu_ptr[1] = static_cast<AirWakeCell *>(metal_runtime->buffer_contents(m_gpu_vel[1]));
				if (m_gpu_ptr[0] != nullptr && m_gpu_ptr[1] != nullptr) {
					std::memset(m_gpu_ptr[0], 0, static_cast<std::size_t>(bytes));
					std::memset(m_gpu_ptr[1], 0, static_cast<std::size_t>(bytes));
					m_gpu_ready = true;
					return Result<void>::success();
				}
			}
			if (b0.ok()) metal_runtime->destroy_buffer(b0.value());
			if (b1.ok()) metal_runtime->destroy_buffer(b1.value());
		}
	}

	const ErrorCode e0 = m_cpu_vel[0].try_resize(static_cast<std::size_t>(count), AirWakeCell{});
	const ErrorCode e1 = m_cpu_vel[1].try_resize(static_cast<std::size_t>(count), AirWakeCell{});
	if (e0 != ErrorCode::Ok || e1 != ErrorCode::Ok) {
		shutdown();
		return (e0 != ErrorCode::Ok) ? e0 : e1;
	}
	return Result<void>::success();
}

void AirSolver::shutdown() noexcept {
	if (m_metal != nullptr) {
		for (uint32_t i = 0u; i < 2u; ++i) {
			if (m_gpu_vel[i].is_valid()) {
				m_metal->destroy_buffer(m_gpu_vel[i]);
				m_gpu_vel[i] = gpu::BufferHandle{};
			}
			m_gpu_ptr[i] = nullptr;
		}
		m_metal = nullptr;
	}
	m_pipeline = gpu::PipelineHandle{};
	m_gpu_ready = false;
	m_last_step_used_gpu = false;
	m_cpu_vel[0].release();
	m_cpu_vel[1].release();
	m_aero_surfaces.clear();
	m_active_buf = 0u;
	m_desc.grid_nx = m_desc.grid_ny = m_desc.grid_nz = 0u;
	m_active_nx = m_active_ny = m_active_nz = 0u;
}

void AirSolver::set_atmosphere(const AtmosphereDesc &desc) noexcept {
	if (!validate_desc(desc)) return;
	const uint32_t nx = m_desc.grid_nx, ny = m_desc.grid_ny, nz = m_desc.grid_nz;
	m_desc = desc;
	m_desc.grid_nx = nx; m_desc.grid_ny = ny; m_desc.grid_nz = nz;
}

void AirSolver::set_ambient_wind(math::SimdVec3 wind) noexcept {
	if (wind.is_finite()) m_desc.ambient_wind = wind;
}

Result<uint32_t> AirSolver::add_aero_surface(const AeroSurface &surface) noexcept {
	if (surface.body_slot == kInvalidIndex || !std::isfinite(surface.area) || surface.area < 0.0f ||
	    !surface.local_cp.is_finite() || !surface.local_normal.is_finite() || !surface.local_chord_axis.is_finite()) return ErrorCode::InvalidArgument;
	const uint32_t idx = static_cast<uint32_t>(m_aero_surfaces.size());
	const ErrorCode err = m_aero_surfaces.try_push_back(surface);
	return (err == ErrorCode::Ok) ? Result<uint32_t>(idx) : Result<uint32_t>(err);
}

Result<void> AirSolver::set_aero_surface(uint32_t index, const AeroSurface &surface) noexcept {
	if (index >= m_aero_surfaces.size()) return ErrorCode::OutOfCapacity;
	if (!std::isfinite(surface.area) || surface.area < 0.0f || !surface.local_cp.is_finite() ||
	    !surface.local_normal.is_finite() || !surface.local_chord_axis.is_finite()) return ErrorCode::InvalidArgument;
	m_aero_surfaces[index] = surface;
	if (surface.body_slot == kInvalidIndex) m_aero_surfaces[index].area = 0.0f;
	return Result<void>::success();
}

void AirSolver::deactivate_aero_surface(uint32_t index) noexcept {
	if (index >= m_aero_surfaces.size()) return;
	m_aero_surfaces[index].body_slot = kInvalidIndex;
	m_aero_surfaces[index].area = 0.0f;
}

void AirSolver::evaluate_surface_coefficients(const AeroSurface &surface, float alpha_rad, float &out_cl, float &out_cd) noexcept {
	const float sin_a = std::sin(alpha_rad);
	const float cos_a = std::cos(alpha_rad);
	const float abs_sin_a = std::abs(sin_a);
	const float alpha_abs = std::atan2(abs_sin_a, std::abs(cos_a));
	const float sign = (sin_a >= 0.0f) ? 1.0f : -1.0f;

	const float stall = std::clamp(surface.stall_angle_rad, units::deg_to_rad(2.0f), units::deg_to_rad(45.0f));
	const float cl_slope = std::max(surface.cl_slope, 0.0f);
	const float cl_peak = cl_slope * std::sin(stall);

	float cl_abs = 0.0f;
	float stall_blend = 0.0f;
	if (alpha_abs <= stall) {
		// Exact thin-airfoil linear-sine region below stall.
		cl_abs = cl_slope * abs_sin_a;
	} else {
		// Smooth Hermite rollover from peak lift at stall to flat-plate sin(2*alpha) post-stall.
		constexpr float kRolloverSpan = units::deg_to_rad(15.0f);
		const float t = std::clamp((alpha_abs - stall) / kRolloverSpan, 0.0f, 1.0f);
		stall_blend = t * t * (3.0f - 2.0f * t);
		const float cl_sep = std::min(std::sin(2.0f * alpha_abs), cl_peak);
		cl_abs = (1.0f - stall_blend) * cl_peak + stall_blend * std::max(cl_sep, 0.0f);
	}

	out_cl = sign * cl_abs;
	const float ar = std::max(surface.aspect_ratio, 0.1f);
	const float oswald = std::clamp(surface.oswald_efficiency, 0.05f, 1.0f);
	const float cd_induced = (out_cl * out_cl) / (units::kPiF * ar * oswald);
	const float cd_plate = std::max(surface.cd_flat_plate, 0.0f) * (abs_sin_a * abs_sin_a) * stall_blend;
	out_cd = std::max(surface.cd0, 0.0f) + cd_induced + cd_plate;
}

const AirWakeCell *AirSolver::active_wake_cells() const noexcept {
	if (m_gpu_ready) return m_gpu_ptr[m_active_buf];
	return m_cpu_vel[m_active_buf].empty() ? nullptr : m_cpu_vel[m_active_buf].data();
}

AirWakeCell *AirSolver::active_wake_cells_mut() noexcept {
	if (m_gpu_ready) return m_gpu_ptr[m_active_buf];
	return m_cpu_vel[m_active_buf].empty() ? nullptr : m_cpu_vel[m_active_buf].data();
}

AirWakeCell *AirSolver::scratch_wake_cells_mut() noexcept {
	const uint32_t next_idx = m_active_buf ^ 1u;
	if (m_gpu_ready) return m_gpu_ptr[next_idx];
	return m_cpu_vel[next_idx].empty() ? nullptr : m_cpu_vel[next_idx].data();
}

float AirSolver::active_cell_size() const noexcept {
	return (m_active_nx > 0u) ? (m_desc.cell_size * (static_cast<float>(m_desc.grid_nx) / static_cast<float>(m_active_nx))) : m_desc.cell_size;
}

void AirSolver::resample_wake_grid(uint32_t nx, uint32_t ny, uint32_t nz) noexcept {
	if (m_metal != nullptr && m_metal->is_deferred_batch_active()) (void)m_metal->flush_deferred_batch();
	const AirWakeCell *src = active_wake_cells();
	AirWakeCell *dst = scratch_wake_cells_mut();
	if (src == nullptr || dst == nullptr || m_active_nx == 0u || m_active_ny == 0u || m_active_nz == 0u) {
		m_active_nx = nx; m_active_ny = ny; m_active_nz = nz; return;
	}
	const float sx = static_cast<float>(m_active_nx - 1u) / static_cast<float>(nx - 1u);
	const float sy = static_cast<float>(m_active_ny - 1u) / static_cast<float>(ny - 1u);
	const float sz = static_cast<float>(m_active_nz - 1u) / static_cast<float>(nz - 1u);
	for (uint32_t z = 0u; z < nz; ++z)
		for (uint32_t y = 0u; y < ny; ++y)
			for (uint32_t x = 0u; x < nx; ++x)
				dst[cell_index(x, y, z, nx, ny)] = vec3_to_cell(sample_trilinear_raw(src, x * sx, y * sy, z * sz, m_active_nx, m_active_ny, m_active_nz), 0.0f);
	m_active_buf ^= 1u; m_active_nx = nx; m_active_ny = ny; m_active_nz = nz;
}

math::SimdVec3 AirSolver::sample_gust(const matter::SpacePos &world_pos) const noexcept {
	if (m_desc.gust_strength <= 0.0f || m_desc.gust_frequency <= 0.0f) return math::SimdVec3::zero();
	const float t = static_cast<float>(m_time_sec) * m_desc.gust_frequency * units::kTwoPiF;
	auto phase = [&](int64_t cx, double lx, double k) noexcept -> float {
		constexpr double kTwoPi = 6.28318530717958647692;
		const double f = 0.08 * k;
		return static_cast<float>(std::fmod(static_cast<double>(cx) * (matter::kSpaceCellSize * f), kTwoPi) + std::fmod(lx * f, kTwoPi));
	};
	const float gx = std::sin(t + phase(world_pos.cy, world_pos.ly, 1.13) + phase(world_pos.cz, world_pos.lz, 0.71)) * 0.7f +
	                 std::cos(t * 1.73f + phase(world_pos.cz, world_pos.lz, 1.37)) * 0.3f;
	const float gy = std::sin(t * 0.87f + phase(world_pos.cz, world_pos.lz, 0.97) + phase(world_pos.cx, world_pos.lx, 0.61)) * 0.45f;
	const float gz = std::cos(t * 1.19f + phase(world_pos.cx, world_pos.lx, 1.07) - phase(world_pos.cy, world_pos.ly, 0.53)) * 0.7f +
	                 std::sin(t * 1.91f + phase(world_pos.cy, world_pos.ly, 1.29)) * 0.3f;
	return math::SimdVec3(gx, gy, gz) * m_desc.gust_strength;
}

math::SimdVec3 AirSolver::sample_wake_trilinear(const matter::SpacePos &world_pos) const noexcept {
	const AirWakeCell *field = active_wake_cells();
	const float dx = active_cell_size();
	if (field == nullptr || dx <= 0.0f || m_active_nx == 0u) return math::SimdVec3::zero();
	const math::SimdDVec3 rel = world_pos - m_desc.grid_origin;
	const double inv_dx = 1.0 / static_cast<double>(dx);
	const double gx = rel.x() * inv_dx, gy = rel.y() * inv_dx, gz = rel.z() * inv_dx;
	if (gx < 0.0 || gy < 0.0 || gz < 0.0 ||
	    gx > static_cast<double>(m_active_nx - 1u) || gy > static_cast<double>(m_active_ny - 1u) || gz > static_cast<double>(m_active_nz - 1u)) return math::SimdVec3::zero();
	return sample_trilinear_raw(field, static_cast<float>(gx), static_cast<float>(gy), static_cast<float>(gz), m_active_nx, m_active_ny, m_active_nz);
}

AirSample AirSolver::sample_air(const matter::SpacePos &world_pos) const noexcept {
	AirSample out{};
	if (!world_pos.is_finite()) return out;
	if (m_desc.spherical) {
		out.altitude = (world_pos - m_desc.planet_center).length() - m_desc.planet_radius;
	} else {
		const double sea_cell_d = std::floor((m_desc.sea_level_y + matter::kSpaceHalfCell) * matter::kSpaceInvCellSize);
		const double cy_d = static_cast<double>(world_pos.cy);
		if (!std::isfinite(sea_cell_d) || !std::isfinite(cy_d) || std::abs(m_desc.sea_level_y) > 1.0e18) return out;
		const double sea_local = m_desc.sea_level_y - sea_cell_d * matter::kSpaceCellSize;
		out.altitude = (cy_d - sea_cell_d) * matter::kSpaceCellSize + (world_pos.ly - sea_local);
	}

	if (!std::isfinite(out.altitude) || out.altitude >= m_desc.vacuum_cutoff_altitude ||
	    m_desc.sea_level_density <= 0.0 || m_desc.scale_height <= 0.0) {
		return out;
	}

	const double baro_ratio = std::exp(-std::max(out.altitude, -0.5 * m_desc.scale_height) / m_desc.scale_height);
	double taper = 1.0;
	const double taper_start = m_desc.vacuum_cutoff_altitude * kVacuumTaperFraction;
	if (out.altitude > taper_start) {
		const double t = std::clamp((out.altitude - taper_start) / std::max(m_desc.vacuum_cutoff_altitude - taper_start, 1.0), 0.0, 1.0);
		taper = 1.0 - (t * t * (3.0 - 2.0 * t));
	}

	out.density = static_cast<float>(m_desc.sea_level_density * baro_ratio * taper);
	out.pressure = static_cast<float>(m_desc.sea_level_pressure * baro_ratio * taper);
	if (out.density <= 0.0f) return AirSample{out.altitude, 0.0f, 0.0f, 0.0f, math::SimdVec3::zero()};

	out.speed_of_sound = static_cast<float>(std::sqrt(std::max(m_desc.adiabatic_index * m_desc.gas_constant_r * m_desc.temperature_k, 0.0)));
	out.wind_velocity = m_desc.ambient_wind + sample_gust(world_pos) + sample_wake_trilinear(world_pos);
	return out;
}

void AirSolver::inject_wake_impulse(const matter::SpacePos &world_pos, math::SimdVec3 delta_velocity, float radius_m) noexcept {
	AirWakeCell *field = active_wake_cells_mut();
	const float cell_sz = active_cell_size();
	if (field == nullptr || !delta_velocity.is_finite() || cell_sz <= 0.0f || m_active_nx == 0u) return;

	const math::SimdDVec3 rel = world_pos - m_desc.grid_origin;
	const float inv_dx = 1.0f / cell_sz;
	const float gx = static_cast<float>(rel.x()) * inv_dx;
	const float gy = static_cast<float>(rel.y()) * inv_dx;
	const float gz = static_cast<float>(rel.z()) * inv_dx;
	const float r_cells = std::max(radius_m, 0.5f * cell_sz) * inv_dx;
	const float r_sq = r_cells * r_cells;

	const int32_t x0 = std::max(0, static_cast<int32_t>(std::floor(gx - r_cells))), x1 = std::min(static_cast<int32_t>(m_active_nx) - 1, static_cast<int32_t>(std::ceil(gx + r_cells)));
	const int32_t y0 = std::max(0, static_cast<int32_t>(std::floor(gy - r_cells))), y1 = std::min(static_cast<int32_t>(m_active_ny) - 1, static_cast<int32_t>(std::ceil(gy + r_cells)));
	const int32_t z0 = std::max(0, static_cast<int32_t>(std::floor(gz - r_cells))), z1 = std::min(static_cast<int32_t>(m_active_nz) - 1, static_cast<int32_t>(std::ceil(gz + r_cells)));
	const float max_s = std::max(m_desc.wake_max_speed, 1.0f), max_s_sq = max_s * max_s;

	for (int32_t z = z0; z <= z1; ++z) {
		const float dz = static_cast<float>(z) - gz;
		for (int32_t y = y0; y <= y1; ++y) {
			const float dy = static_cast<float>(y) - gy;
			for (int32_t x = x0; x <= x1; ++x) {
				const float dx = static_cast<float>(x) - gx, d2 = dx * dx + dy * dy + dz * dz;
				if (d2 >= r_sq) continue;
				const float q = 1.0f - d2 / r_sq;
				const uint64_t idx = cell_index(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z), m_active_nx, m_active_ny);
				math::SimdVec3 v = cell_to_vec3(field[idx]) + delta_velocity * (q * q);
				if (const float v_sq = v.length_sq(); v_sq > max_s_sq) v *= (max_s / std::sqrt(v_sq));
				field[idx] = vec3_to_cell(v, static_cast<float>(field[idx].w));
			}
		}
	}
}

void AirSolver::clear_wake_grid() noexcept {
	const std::size_t bytes = static_cast<std::size_t>(wake_cell_count() * sizeof(AirWakeCell));
	if (bytes == 0u) return;
	if (m_gpu_ready) {
		if (m_gpu_ptr[0] != nullptr) std::memset(m_gpu_ptr[0], 0, bytes);
		if (m_gpu_ptr[1] != nullptr) std::memset(m_gpu_ptr[1], 0, bytes);
	} else {
		if (!m_cpu_vel[0].empty()) std::memset(m_cpu_vel[0].data(), 0, bytes);
		if (!m_cpu_vel[1].empty()) std::memset(m_cpu_vel[1].data(), 0, bytes);
	}
}

void AirSolver::step_wake_cpu(float dt) noexcept {
	const AirWakeCell *src = active_wake_cells();
	AirWakeCell *dst = scratch_wake_cells_mut();
	if (src == nullptr || dst == nullptr) return;

	const uint32_t nx = m_active_nx, ny = m_active_ny, nz = m_active_nz;
	const float inv_dx = 1.0f / std::max(active_cell_size(), 1.0e-5f);
	const float half_inv_dx = 0.5f * inv_dx;
	const float dx = 1.0f / inv_dx;
	const float lap_scale = (m_desc.wake_viscosity > 0.0f) ? std::clamp(m_desc.wake_viscosity * dt * inv_dx * inv_dx, 0.0f, 0.16f) : 0.0f;
	const float base_damp = std::exp(-std::max(m_desc.wake_damping, 0.0f) * dt);
	const float max_s = std::max(m_desc.wake_max_speed, 1.0f);
	const float max_s_sq = max_s * max_s;

	for (uint32_t z = 0u; z < nz; ++z) {
		const int32_t zi = static_cast<int32_t>(z);
		for (uint32_t y = 0u; y < ny; ++y) {
			const int32_t yi = static_cast<int32_t>(y);
			for (uint32_t x = 0u; x < nx; ++x) {
				const int32_t xi = static_cast<int32_t>(x);
				const uint64_t idx = cell_index(x, y, z, nx, ny);
				const math::SimdVec3 vc = cell_to_vec3(src[idx]);
				const math::SimdVec3 transport = m_desc.ambient_wind + vc;
				math::SimdVec3 v_next = sample_trilinear_raw(
					src, static_cast<float>(x) - transport.x() * dt * inv_dx,
					static_cast<float>(y) - transport.y() * dt * inv_dx,
					static_cast<float>(z) - transport.z() * dt * inv_dx, nx, ny, nz);

				const math::SimdVec3 vx_p = load_clamped(src, xi + 1, yi, zi, nx, ny, nz);
				const math::SimdVec3 vx_m = load_clamped(src, xi - 1, yi, zi, nx, ny, nz);
				const math::SimdVec3 vy_p = load_clamped(src, xi, yi + 1, zi, nx, ny, nz);
				const math::SimdVec3 vy_m = load_clamped(src, xi, yi - 1, zi, nx, ny, nz);
				const math::SimdVec3 vz_p = load_clamped(src, xi, yi, zi + 1, nx, ny, nz);
				const math::SimdVec3 vz_m = load_clamped(src, xi, yi, zi - 1, nx, ny, nz);
				if (lap_scale > 0.0f) v_next += ((vx_p + vx_m + vy_p + vy_m + vz_p + vz_m) - vc * 6.0f) * lap_scale;

				const math::SimdVec3 omega = math::SimdVec3(
					(vy_p.z() - vy_m.z()) - (vz_p.y() - vz_m.y()),
					(vz_p.x() - vz_m.x()) - (vx_p.z() - vx_m.z()),
					(vx_p.y() - vx_m.y()) - (vy_p.x() - vy_m.x())) * half_inv_dx;
				const float omega_mag = omega.length();
				if (m_desc.vorticity_confinement > 0.0f && omega_mag > 1.0e-4f) {
					const math::SimdVec3 grad(
						compute_curl_raw(src, xi + 1, yi, zi, nx, ny, nz, half_inv_dx).length() - compute_curl_raw(src, xi - 1, yi, zi, nx, ny, nz, half_inv_dx).length(),
						compute_curl_raw(src, xi, yi + 1, zi, nx, ny, nz, half_inv_dx).length() - compute_curl_raw(src, xi, yi - 1, zi, nx, ny, nz, half_inv_dx).length(),
						compute_curl_raw(src, xi, yi, zi + 1, nx, ny, nz, half_inv_dx).length() - compute_curl_raw(src, xi, yi, zi - 1, nx, ny, nz, half_inv_dx).length());
					const float grad_len = grad.length();
					if (grad_len > 1.0e-5f) v_next += math::SimdVec3::cross(grad / grad_len, omega) * (m_desc.vorticity_confinement * dx * dt);
				}

				const bool on_border = (x == 0u || x + 1u == nx || y == 0u || y + 1u == ny || z == 0u || z + 1u == nz);
				v_next *= on_border ? (base_damp * 0.5f) : base_damp;
				const float speed_sq = v_next.length_sq();
				if (!std::isfinite(speed_sq)) v_next = math::SimdVec3::zero();
				else if (speed_sq > max_s_sq) v_next *= (max_s / std::sqrt(speed_sq));
				dst[idx] = vec3_to_cell(v_next, omega_mag);
			}
		}
	}
	m_active_buf ^= 1u;
}

Result<void> AirSolver::step_wake_gpu(float dt, double *out_gpu_ms) noexcept {
	const BoilAirParams params{
		m_active_nx, m_active_ny, m_active_nz, 0u,
		dt, 1.0f / std::max(active_cell_size(), 1.0e-5f), std::max(m_desc.vorticity_confinement, 0.0f), std::max(m_desc.wake_damping, 0.0f),
		std::max(m_desc.wake_viscosity, 0.0f), std::max(m_desc.wake_max_speed, 1.0f), static_cast<float>(m_time_sec), std::max(m_desc.gust_strength, 0.0f),
		m_desc.ambient_wind.x(), m_desc.ambient_wind.y(), m_desc.ambient_wind.z(), std::max(m_desc.gust_frequency, 0.0f),
	};
	const uint32_t src_idx = m_active_buf, dst_idx = m_active_buf ^ 1u;
	const gpu::BufferBinding bindings[2] = {{0u, m_gpu_vel[src_idx], 0u}, {1u, m_gpu_vel[dst_idx], 0u}};
	const gpu::DispatchDesc dispatch{m_pipeline, m_active_nx, m_active_ny, m_active_nz, 8u, 8u, 4u, bindings, 2u, &params, sizeof(params), 2u};
	const Result<void> res = m_metal->dispatch_batch_sync(&dispatch, 1u, out_gpu_ms);
	if (res.ok()) m_active_buf = dst_idx;
	return res;
}

Result<void> AirSolver::step(double dt, const substrate::AdaptiveBudget &budget, double *out_gpu_ms) noexcept {
	if (!std::isfinite(dt) || dt < 0.0) return ErrorCode::InvalidArgument;
	if (out_gpu_ms != nullptr) *out_gpu_ms = 0.0;
	m_last_step_used_gpu = false;
	if (dt == 0.0) return Result<void>::success();
	m_time_sec += dt;
	if (!has_wake_grid() || budget.fluid_grid_max_dim < 3u) return Result<void>::success();
	const uint32_t max_dim = std::max(m_desc.grid_nx, std::max(m_desc.grid_ny, m_desc.grid_nz));
	uint32_t ex = m_desc.grid_nx, ey = m_desc.grid_ny, ez = m_desc.grid_nz;
	if (budget.fluid_grid_max_dim < max_dim) {
		const double sc = static_cast<double>(budget.fluid_grid_max_dim) / static_cast<double>(max_dim);
		ex = std::max(3u, std::min(m_desc.grid_nx, static_cast<uint32_t>(std::round(m_desc.grid_nx * sc))));
		ey = std::max(3u, std::min(m_desc.grid_ny, static_cast<uint32_t>(std::round(m_desc.grid_ny * sc))));
		ez = std::max(3u, std::min(m_desc.grid_nz, static_cast<uint32_t>(std::round(m_desc.grid_nz * sc))));
	}
	if (ex != m_active_nx || ey != m_active_ny || ez != m_active_nz) resample_wake_grid(ex, ey, ez);
	const float dt_f = static_cast<float>(dt);
	if (m_gpu_ready && budget.allow_gpu_offload) {
		const Result<void> res = step_wake_gpu(dt_f, out_gpu_ms);
		if (res.ok()) { m_last_step_used_gpu = true; return res; }
	}
	step_wake_cpu(dt_f);
	return Result<void>::success();
}

uint32_t AirSolver::wake_bodies_in_wind(matter::BodyStore &bodies, const geom::ShapeStore &shapes, float force_threshold_n) const noexcept {
	if (m_desc.ambient_wind.length_sq() <= 1.0f || !std::isfinite(force_threshold_n)) return 0u;
	const auto positions = bodies.positions(); const auto rotations = bodies.rotations();
	const auto inv_masses = bodies.inv_masses(); const auto motion_types = bodies.motion_types();
	const auto active_flags = bodies.active_flags(); const auto body_shapes = bodies.shapes();
	const uint8_t dynamic_tag = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const float thresh = std::max(force_threshold_n, 0.0f);
	const uint32_t n = static_cast<uint32_t>(bodies.size());
	uint32_t woken = 0u;
	if (m_default_drag_cd > 0.0f) {
		for (uint32_t slot = 0u; slot < n; ++slot) {
			if (active_flags[slot] != 0u || motion_types[slot] != dynamic_tag || inv_masses[slot] <= 0.0f) continue;
			const AirSample air = sample_air(positions[slot]);
			const float wind_sq = air.wind_velocity.length_sq();
			if (air.density <= 0.0f || wind_sq <= 1.0e-4f) continue;
			float area = 0.0f, char_rad = 0.0f;
			estimate_shape_drag_geometry(shapes, body_shapes[slot], rotations[slot].inv_rotate(math::SimdDVec3(air.wind_velocity / std::sqrt(wind_sq))).to_vec3f(), area, char_rad, 0u);
			if (0.5f * air.density * wind_sq * area * m_default_drag_cd > thresh && bodies.activate(bodies.handle_at_slot(slot))) ++woken;
		}
	}
	for (const AeroSurface &surf : m_aero_surfaces) {
		const uint32_t slot = surf.body_slot;
		if (slot >= n || surf.area <= 0.0f || active_flags[slot] != 0u || motion_types[slot] != dynamic_tag || inv_masses[slot] <= 0.0f) continue;
		const AirSample air = sample_air(positions[slot]);
		if (air.density > 0.0f && 0.5f * air.density * air.wind_velocity.length_sq() * surf.area * std::max(surf.cd0, 0.2f) > thresh && bodies.activate(bodies.handle_at_slot(slot))) ++woken;
	}
	return woken;
}

Result<void> AirSolver::compute_body_wrenches(
	const matter::BodyStore &bodies,
	const geom::ShapeStore &shapes,
	core::AlignedBuffer<matter::FluidWrench, 16> &out_wrenches,
	float dt) const noexcept
{
	out_wrenches.clear();
	const auto active_slots = bodies.active_slots();
	if (active_slots.empty()) return Result<void>::success();
	const double safe_dt = (std::isfinite(dt) && dt > 0.0f) ? std::max(static_cast<double>(dt), 1.0e-5) : (1.0 / 60.0);

	const auto positions = bodies.positions();
	const auto rotations = bodies.rotations();
	const auto lin_vels = bodies.linear_velocities();
	const auto ang_vels = bodies.angular_velocities();
	const auto inv_masses = bodies.inv_masses();
	const auto inv_inertias = bodies.inv_inertia_diags();
	const auto motion_types = bodies.motion_types();
	const auto body_shapes = bodies.shapes();
	const uint8_t dynamic_tag = static_cast<uint8_t>(matter::MotionType::Dynamic);

	core::AlignedBuffer<uint32_t, 64> slot_to_wrench;
	const bool has_surfaces = !m_aero_surfaces.empty();
	if (has_surfaces) {
		if (const ErrorCode err = slot_to_wrench.try_resize(bodies.size(), kInvalidIndex); err != ErrorCode::Ok) return err;
	}

	for (const uint32_t slot : active_slots) {
		if (slot >= bodies.size() || motion_types[slot] != dynamic_tag || inv_masses[slot] <= 0.0f) continue;
		const AirSample air = sample_air(positions[slot]);
		if (air.density <= 0.0f) continue;

		const math::SimdVec3 body_w = ang_vels[slot].to_vec3f();
		const math::SimdDVec3 v_rel_d = math::SimdDVec3(air.wind_velocity) - lin_vels[slot];
		const double speed_sq_d = v_rel_d.length_sq();
		const double speed_d = std::sqrt(speed_sq_d);
		const math::SimdDVec3 flow_dir_d = (speed_d > static_cast<double>(kMinFlowSpeed))
			? (v_rel_d / speed_d)
			: math::SimdDVec3::unit_x();

		float area = 0.0f, char_rad = 0.0f;
		estimate_shape_drag_geometry(shapes, body_shapes[slot], rotations[slot].inv_rotate(flow_dir_d).to_vec3f(), area, char_rad, 0u);
		const double q_dyn_d = 0.5 * static_cast<double>(air.density) * speed_sq_d;
		const float q_dyn = static_cast<float>(std::min(q_dyn_d, 1.0e30));
		const double mass = 1.0 / static_cast<double>(inv_masses[slot]);
		const double max_drag_d = 0.85 * mass * speed_d / safe_dt;
		math::SimdDVec3 force = math::SimdDVec3::zero();
		math::SimdDVec3 torque = math::SimdDVec3::zero();
		if (area > 0.0f && speed_d > static_cast<double>(kMinFlowSpeed) && m_default_drag_cd > 0.0f) {
			double f_mag = q_dyn_d * static_cast<double>(m_default_drag_cd) * static_cast<double>(area);
			if (!std::isfinite(f_mag) || f_mag > max_drag_d) f_mag = max_drag_d;
			force = flow_dir_d * f_mag;
		}
		if (area > 0.0f && char_rad > 0.0f && m_angular_drag_coeff > 0.0f) {
			const double w_len = static_cast<double>(body_w.length());
			if (w_len > static_cast<double>(kMinFlowSpeed)) {
				const double r3 = static_cast<double>(char_rad) * char_rad * char_rad;
				double t_mag = static_cast<double>(air.density) * m_angular_drag_coeff * area * r3 * w_len * w_len;
				const math::SimdDVec3 w_hat_l = rotations[slot].inv_rotate(math::SimdDVec3(body_w) / w_len), ii_d(inv_inertias[slot]);
				const double k_w = w_hat_l.x() * w_hat_l.x() * ii_d.x() + w_hat_l.y() * w_hat_l.y() * ii_d.y() + w_hat_l.z() * w_hat_l.z() * ii_d.z();
				const double max_t = (k_w > 1.0e-12) ? (0.85 * w_len / (k_w * safe_dt)) : 0.0;
				if (!std::isfinite(t_mag) || t_mag > max_t) t_mag = max_t;
				torque = math::SimdDVec3(body_w) * (-t_mag / w_len);
			}
		}

		if (speed_d > static_cast<double>(kMinFlowSpeed) || torque.length_sq() > 0.0) {
			const uint32_t out_idx = static_cast<uint32_t>(out_wrenches.size());
			const ErrorCode err = out_wrenches.try_push_back(matter::FluidWrench{slot, 0.0f, q_dyn, 0u, force, torque});
			if (err != ErrorCode::Ok) return err;
			if (has_surfaces) slot_to_wrench[slot] = out_idx;
		}
	}

	if (!has_surfaces) return Result<void>::success();
	const auto active_flags = bodies.active_flags();
	for (const AeroSurface &surf : m_aero_surfaces) {
		const uint32_t slot = surf.body_slot;
		if (slot >= bodies.size() || active_flags[slot] == 0u || motion_types[slot] != dynamic_tag || inv_masses[slot] <= 0.0f || surf.area <= 0.0f) continue;

		const math::DQuat rot = rotations[slot];
		const math::SimdDVec3 r_cp_d = rot.rotate(math::SimdDVec3(surf.local_cp));
		const AirSample air = sample_air(positions[slot].translated(r_cp_d));
		if (air.density <= 0.0f) continue;

		const math::SimdDVec3 v_rel_d = math::SimdDVec3(air.wind_velocity) - (lin_vels[slot] + math::SimdDVec3::cross(ang_vels[slot], r_cp_d));
		const double speed_sq_d = v_rel_d.length_sq();
		if (speed_sq_d <= static_cast<double>(kMinFlowSpeed) * static_cast<double>(kMinFlowSpeed)) continue;
		const double speed_d = std::sqrt(speed_sq_d);
		const math::SimdDVec3 flow_dir_d = v_rel_d / speed_d;
		const math::SimdVec3 flow_dir = flow_dir_d.to_vec3f();
		const math::SimdVec3 normal_w = rot.rotate(math::SimdDVec3(surf.local_normal)).to_vec3f().normalized_or(math::SimdVec3::unit_y());
		const math::SimdVec3 chord_raw = rot.rotate(math::SimdDVec3(surf.local_chord_axis)).to_vec3f();
		const math::SimdVec3 chord_w = (chord_raw - normal_w * math::SimdVec3::dot(chord_raw, normal_w)).normalized_or(normal_w.perpendicular());

		const float sin_a = math::SimdVec3::dot(flow_dir, normal_w);
		const float alpha_rad = std::atan2(sin_a, -math::SimdVec3::dot(flow_dir, chord_w));
		float cl = 0.0f, cd = 0.0f;
		evaluate_surface_coefficients(surf, alpha_rad, cl, cd);

		const math::SimdDVec3 ii_d(inv_inertias[slot]);
		auto eff_inv_mass = [&](const math::SimdDVec3 &dir) noexcept {
			const math::SimdDVec3 rxd_l = rot.inv_rotate(math::SimdDVec3::cross(r_cp_d, dir));
			return static_cast<double>(inv_masses[slot]) + rxd_l.x() * rxd_l.x() * ii_d.x() + rxd_l.y() * rxd_l.y() * ii_d.y() + rxd_l.z() * rxd_l.z() * ii_d.z();
		};
		const math::SimdDVec3 lift_dir_d((normal_w - flow_dir * sin_a).normalized_or(math::SimdVec3::zero()));
		const double k_drag = eff_inv_mass(flow_dir_d), k_lift = eff_inv_mass(lift_dir_d);
		const double max_drag_d = (k_drag > 1.0e-12) ? (0.85 * speed_d / (k_drag * safe_dt)) : 0.0;
		const double max_lift_d = (k_lift > 1.0e-12) ? (0.85 * speed_d / (k_lift * safe_dt)) : 0.0;
		const double q_dyn_d = 0.5 * static_cast<double>(air.density) * speed_sq_d;
		const float q_dyn = static_cast<float>(std::min(q_dyn_d, 1.0e30));
		double f_drag_mag = q_dyn_d * static_cast<double>(cd) * static_cast<double>(surf.area);
		if (!std::isfinite(f_drag_mag) || f_drag_mag > max_drag_d) f_drag_mag = max_drag_d;
		uint32_t w_idx = slot_to_wrench[slot];
		if (w_idx != kInvalidIndex) f_drag_mag = std::min(f_drag_mag, std::max(0.0, max_drag_d - std::max(0.0, math::SimdDVec3::dot(out_wrenches[w_idx].force, flow_dir_d))));
		double f_lift_mag = q_dyn_d * static_cast<double>(cl) * static_cast<double>(surf.area);
		f_lift_mag = std::isfinite(f_lift_mag) ? std::clamp(f_lift_mag, -max_lift_d, max_lift_d) : 0.0;
		math::SimdDVec3 f_d = flow_dir_d * f_drag_mag + lift_dir_d * f_lift_mag;
		math::SimdDVec3 tau_d = math::SimdDVec3::cross(r_cp_d, f_d);
		clamp_passive_wrench_6dof(lin_vels[slot] - math::SimdDVec3(air.wind_velocity), rot, ang_vels[slot], inv_masses[slot], inv_inertias[slot], safe_dt, f_d, tau_d);

		if (w_idx == kInvalidIndex) {
			w_idx = static_cast<uint32_t>(out_wrenches.size());
			const ErrorCode err = out_wrenches.try_push_back(matter::FluidWrench{slot, 0.0f, q_dyn, 0u, f_d, tau_d});
			if (err != ErrorCode::Ok) return err;
			slot_to_wrench[slot] = w_idx;
		} else {
			out_wrenches[w_idx].force += f_d;
			out_wrenches[w_idx].torque += tau_d;
			out_wrenches[w_idx].dynamic_pressure = std::max(out_wrenches[w_idx].dynamic_pressure, q_dyn);
		}
	}
	// Unified body-level 6-DOF passive energy guard (covers multi-surface + wake shear with zero cliffs).
	for (matter::FluidWrench &w : out_wrenches.span()) {
		const uint32_t slot = w.body_slot;
		const math::SimdVec3 air_com_w = sample_air(positions[slot]).wind_velocity;
		clamp_passive_wrench_6dof(lin_vels[slot] - math::SimdDVec3(air_com_w), rotations[slot], ang_vels[slot], inv_masses[slot], inv_inertias[slot], safe_dt, w.force, w.torque);
	}
	return Result<void>::success();
}

WakeGridStats AirSolver::wake_grid_stats() const noexcept {
	WakeGridStats stats{};
	const AirWakeCell *field = active_wake_cells();
	stats.cell_count = static_cast<uint64_t>(m_active_nx) * m_active_ny * m_active_nz;
	if (field == nullptr || stats.cell_count == 0u) return stats;

	float max_speed_sq = 0.0f;
	for (uint64_t i = 0u; i < stats.cell_count; ++i) {
		const float vx = static_cast<float>(field[i].x), vy = static_cast<float>(field[i].y);
		const float vz = static_cast<float>(field[i].z), wm = static_cast<float>(field[i].w);
		if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz) || !std::isfinite(wm)) {
			++stats.nonfinite_count;
			continue;
		}
		max_speed_sq = std::max(max_speed_sq, vx * vx + vy * vy + vz * vz);
		stats.max_vorticity = std::max(stats.max_vorticity, wm);
	}
	stats.max_speed = std::sqrt(max_speed_sq);
	return stats;
}

} // namespace boil::fluid

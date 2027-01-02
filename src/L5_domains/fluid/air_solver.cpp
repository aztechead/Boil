// Boil Physics Engine — Layer 5D Stratified Atmosphere, Wind/Vorticity & Aerodynamics Engine
// SPDX-License-Identifier: MIT

#include "L5_domains/fluid/air_solver.hpp"

#include "L3_matter/gravity_field.hpp"
#include "L5_domains/fluid/compressible_aero.hpp"

#include <algorithm>
#include <cmath>

namespace boil::fluid {
namespace {

constexpr double kVacuumTaperFraction = 0.90;
constexpr double kUniversalGasConstant = 8.314462618; // J / (mol * K)
constexpr float kMinFlowSpeed = 1.0e-4f;
constexpr uint32_t kInlineSurfaceCap = 16u;

[[nodiscard]] inline float projected_box_area(math::SimdVec3 he, math::SimdVec3 dir_local) noexcept {
	const math::SimdVec3 d = dir_local.abs();
	const float sx = std::max(he.x() * 2.0f, 0.0f), sy = std::max(he.y() * 2.0f, 0.0f), sz = std::max(he.z() * 2.0f, 0.0f);
	return d.x() * (sy * sz) + d.y() * (sx * sz) + d.z() * (sx * sy);
}

[[nodiscard]] inline float projected_axial_area(float r, float h, float abs_dy, bool rounded_caps) noexcept {
	const float cos_t = std::min(abs_dy, 1.0f), sin_t = std::sqrt(std::max(0.0f, 1.0f - cos_t * cos_t));
	return units::kPiF * r * r * (rounded_caps ? 1.0f : cos_t) + (2.0f * r) * h * sin_t;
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
		const math::SimdVec3 he = rec->primitive.data.box.half_extents;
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
		const auto &cyl = rec->primitive.data.cylinder;
		const float r = std::max(cyl.radius, 0.0f), hh = std::max(cyl.half_height, 0.0f);
		out_area = projected_axial_area(r, 2.0f * hh, std::abs(dir_local.y()), false); out_rad = std::max(r, hh); return;
	}
	case geom::ShapeKind::TaperedCylinder: {
		const auto &tc = rec->primitive.data.tapered_cylinder;
		const float r = 0.5f * std::max(tc.top_radius + tc.bottom_radius, 0.0f), hh = std::max(tc.half_height, 0.0f);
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
	if (static_cast<uint8_t>(d.model) > static_cast<uint8_t>(AtmosphereModel::HydrostaticLapse)) return false;
	if (!std::isfinite(d.sea_level_y) || std::abs(d.sea_level_y) > 1.0e15 || !d.planet_center.is_finite() ||
	    !d.planet_velocity.is_finite() || !d.planet_angular_velocity.is_finite()) return false;
	if (d.spherical && (!std::isfinite(d.planet_radius) || d.planet_radius <= 0.0)) return false;
	if (!std::isfinite(d.sea_level_density) || d.sea_level_density < 0.0 || !std::isfinite(d.scale_height) || d.scale_height <= 0.0 ||
	    !std::isfinite(d.vacuum_cutoff_altitude) || d.vacuum_cutoff_altitude <= 0.0 || !std::isfinite(d.sea_level_pressure) || d.sea_level_pressure < 0.0 ||
	    !std::isfinite(d.gas_constant_r) || d.gas_constant_r <= 0.0 || !std::isfinite(d.temperature_k) || d.temperature_k < 0.0 ||
	    !std::isfinite(d.adiabatic_index) || d.adiabatic_index <= 0.0 || !std::isfinite(d.lapse_rate_k_per_m) || d.lapse_rate_k_per_m < 0.0 ||
	    !std::isfinite(d.tropopause_altitude_m) || d.tropopause_altitude_m < 0.0 || !std::isfinite(d.surface_gravity_m_s2) || d.surface_gravity_m_s2 < 0.0 ||
	    !std::isfinite(d.default_magnus_coeff) || d.default_magnus_coeff < 0.0 || !d.ambient_wind.is_finite() ||
	    !std::isfinite(d.gust_strength) || !std::isfinite(d.gust_frequency) || !d.grid_origin.is_finite() ||
	    !std::isfinite(d.cell_size) || d.cell_size <= 0.0f || !std::isfinite(d.vorticity_confinement) ||
	    !std::isfinite(d.wake_damping) || !std::isfinite(d.wake_viscosity) || !std::isfinite(d.wake_max_speed)) return false;
	return (d.grid_nx == 0u && d.grid_ny == 0u && d.grid_nz == 0u) || (d.grid_nx >= 3u && d.grid_ny >= 3u && d.grid_nz >= 3u);
}

[[nodiscard]] inline math::DQuat eff_inertia_rot(const math::DQuat &body_rot, const math::SimdQuat &inertia_rot) noexcept {
	if (inertia_rot.x() == 0.0f && inertia_rot.y() == 0.0f && inertia_rot.z() == 0.0f) return body_rot;
	return (body_rot * math::DQuat::from_quat_f32(inertia_rot).normalized_or_identity()).normalized_or_identity();
}

[[nodiscard]] inline float lookup_exposure(uint32_t idx, std::span<const float> exposures) noexcept {
	return (idx < exposures.size() && std::isfinite(exposures[idx])) ? std::clamp(exposures[idx], 0.0f, 1.0f) : 1.0f;
}

[[nodiscard]] inline float lookup_clearance(uint32_t idx, std::span<const float> clearances) noexcept {
	return (idx < clearances.size() && std::isfinite(clearances[idx])) ? clearances[idx] : -1.0f;
}

[[nodiscard]] inline FluidSurfaceSpec make_surface_spec(const AeroSurface &s, float ground_clearance_m, float downwash_rad) noexcept {
	return FluidSurfaceSpec{s.local_cp, s.local_normal, s.local_chord_axis, s.area, s.cl_slope, s.stall_angle_rad, s.cd0,
		s.aspect_ratio, s.oswald_efficiency, s.control_deflection_rad, s.control_effectiveness, s.cm0, s.chord_len,
		s.cd_flat_plate, s.alpha0_rad, s.cmq, s.cl_slope_is_section_2d, ground_clearance_m, downwash_rad};
}

[[nodiscard]] inline GasProperties build_gas_properties(const AtmosphereDesc &d) noexcept {
	GasProperties gas = GasProperties::earth_air();
	gas.gas_constant_r = d.gas_constant_r; gas.gamma = d.adiabatic_index;
	gas.molar_mass_kg_mol = kUniversalGasConstant / d.gas_constant_r;
	return gas;
}

[[nodiscard]] inline math::SimdDVec3 apply_inv_inertia_world(
	const math::SimdDVec3 &tau, const math::DQuat &eff_rot, const math::SimdVec3 &inv_i, uint8_t dof_mask) noexcept {
	const math::SimdDVec3 tm((dof_mask & 8u) ? tau.x() : 0.0, (dof_mask & 16u) ? tau.y() : 0.0, (dof_mask & 32u) ? tau.z() : 0.0);
	const math::SimdDVec3 tl = eff_rot.inv_rotate(tm);
	const math::SimdDVec3 ww = eff_rot.rotate(math::SimdDVec3(tl.x() * inv_i.x(), tl.y() * inv_i.y(), tl.z() * inv_i.z()));
	return math::SimdDVec3((dof_mask & 8u) ? ww.x() : 0.0, (dof_mask & 16u) ? ww.y() : 0.0, (dof_mask & 32u) ? ww.z() : 0.0);
}

[[nodiscard]] inline bool is_explicit_step_passive(
	const math::SimdDVec3 &v0, const math::SimdDVec3 &w0, const math::SimdDVec3 &f_raw, const math::SimdDVec3 &tau_raw,
	const math::DQuat &eff_rot, double inv_m, const math::SimdVec3 &inv_i, uint8_t dof, double dt, bool has_bluff) noexcept {
	const math::SimdDVec3 dv((dof & 1u) ? dt * inv_m * f_raw.x() : 0.0, (dof & 2u) ? dt * inv_m * f_raw.y() : 0.0, (dof & 4u) ? dt * inv_m * f_raw.z() : 0.0);
	const math::SimdDVec3 dw = apply_inv_inertia_world(tau_raw, eff_rot, inv_i, dof) * dt;
	const double a = (math::SimdDVec3::dot(dv, f_raw) + math::SimdDVec3::dot(dw, tau_raw)) * dt;
	const double b = (((dof & 1u) ? v0.x() * f_raw.x() : 0.0) + ((dof & 2u) ? v0.y() * f_raw.y() : 0.0) + ((dof & 4u) ? v0.z() * f_raw.z() : 0.0) +
		((dof & 8u) ? w0.x() * tau_raw.x() : 0.0) + ((dof & 16u) ? w0.y() * tau_raw.y() : 0.0) + ((dof & 32u) ? w0.z() * tau_raw.z() : 0.0)) * dt;
	if (!std::isfinite(a) || !std::isfinite(b) || b >= 0.0 || 2.0 * b + a > 0.0) return false;
	return !has_bluff || (a <= -b);
}

[[nodiscard]] inline math::SimdDVec3 magnus_cayley_force(
	const math::SimdDVec3 &omega, const math::SimdDVec3 &v_body_rel_air, double coeff_rho_vol, double inv_m, double dt) noexcept {
	// Exact midpoint Cayley rotation for du/dt = (inv_m * c) * (omega x u): |u1| == |u0| for all spin rates.
	const math::SimdDVec3 s = omega * (0.5 * dt * inv_m * coeff_rho_vol);
	const double s_sq = s.length_sq();
	const double denom = (1.0 + s_sq) * inv_m * dt;
	if (!std::isfinite(s_sq) || !std::isfinite(denom) || denom <= 0.0) return math::SimdDVec3::zero();
	const math::SimdDVec3 sxu = math::SimdDVec3::cross(s, v_body_rel_air);
	return (sxu + math::SimdDVec3::cross(s, sxu)) * (2.0 / denom);
}

} // namespace

AirSolver::~AirSolver() noexcept { shutdown(); }

Result<void> AirSolver::init(const AtmosphereDesc &desc, gpu::MetalRuntime *metal_runtime, const char *metallib_path) noexcept {
	if (!validate_desc(desc)) return ErrorCode::InvalidArgument;
	shutdown();
	m_desc = desc; m_time_sec = 0.0;
	const AirWakeGridDesc wd{desc.grid_nx > 0u && desc.grid_ny > 0u && desc.grid_nz > 0u, desc.grid_origin,
		desc.grid_nx, desc.grid_ny, desc.grid_nz, desc.cell_size, desc.vorticity_confinement, desc.wake_damping,
		desc.wake_viscosity, desc.wake_max_speed, desc.enable_wake_pressure_projection, desc.wake_jacobi_iterations};
	if (const Result<void> wake_res = m_wake.init(wd, metal_runtime, metallib_path); !wake_res.ok()) {
		shutdown(); return wake_res.error();
	}
	m_desc.grid_origin = m_wake.origin();
	m_metal = metal_runtime;
	m_initialized = true;
	return Result<void>::success();
}

void AirSolver::shutdown() noexcept {
	m_wake.shutdown(); m_aero_surfaces.clear(); m_active_surface_count = 0u; m_last_surface_loads.clear(); m_body_air_params.clear();
	m_metal = nullptr; m_time_sec = 0.0; m_initialized = false; m_desc.grid_nx = m_desc.grid_ny = m_desc.grid_nz = 0u;
}

void AirSolver::reset() noexcept {
	m_time_sec = 0.0; m_wake.clear();
	for (AeroSurfaceDiagnostics &d : m_last_surface_loads.span()) d = AeroSurfaceDiagnostics{};
}

void AirSolver::set_atmosphere(const AtmosphereDesc &desc) noexcept {
	if (!validate_desc(desc)) return;
	const uint32_t nx = m_desc.grid_nx, ny = m_desc.grid_ny, nz = m_desc.grid_nz, jac = m_desc.wake_jacobi_iterations;
	const bool proj = m_desc.enable_wake_pressure_projection;
	m_desc = desc;
	m_desc.grid_nx = nx; m_desc.grid_ny = ny; m_desc.grid_nz = nz;
	m_desc.enable_wake_pressure_projection = proj; m_desc.wake_jacobi_iterations = jac;
	m_wake.set_tuning(desc.vorticity_confinement, desc.wake_damping, desc.wake_viscosity, desc.wake_max_speed);
	m_wake.set_origin(desc.grid_origin); m_desc.grid_origin = m_wake.origin();
}

void AirSolver::set_ambient_wind(math::SimdVec3 wind) noexcept { if (wind.is_finite()) m_desc.ambient_wind = wind; }

Result<void> AirSolver::update_planetary(const matter::SpacePos &c, double r, double rho, double h, double cut, math::SimdDVec3 v, math::SimdDVec3 w) noexcept {
	if (!c.is_finite() || !std::isfinite(r) || r <= 0.0 || !std::isfinite(rho) || rho < 0.0 || !std::isfinite(h) || h <= 0.0 ||
	    !std::isfinite(cut) || cut <= 0.0 || !v.is_finite() || !w.is_finite()) return ErrorCode::InvalidArgument;
	const double old_rho = m_desc.sea_level_density;
	m_desc.spherical = true; m_desc.planet_center = c; m_desc.planet_radius = r; m_desc.sea_level_density = rho;
	m_desc.scale_height = h; m_desc.vacuum_cutoff_altitude = cut; m_desc.planet_velocity = v; m_desc.planet_angular_velocity = w;
	if (old_rho > 0.0 && rho >= 0.0) m_desc.sea_level_pressure *= (rho / old_rho);
	else m_desc.sea_level_pressure = rho * m_desc.gas_constant_r * m_desc.temperature_k;
	return Result<void>::success();
}

void AirSolver::update_planet_kinematics(const matter::SpacePos &c, math::SimdDVec3 v, math::SimdDVec3 w) noexcept {
	if (c.is_finite() && v.is_finite() && w.is_finite()) { m_desc.planet_center = c; m_desc.planet_velocity = v; m_desc.planet_angular_velocity = w; }
}

void AirSolver::restore_desc_in_place(const AtmosphereDesc &d) noexcept {
	m_desc.spherical = d.spherical; m_desc.sea_level_y = d.sea_level_y; m_desc.planet_center = d.planet_center; m_desc.planet_radius = d.planet_radius;
	m_desc.planet_velocity = d.planet_velocity; m_desc.planet_angular_velocity = d.planet_angular_velocity; m_desc.planet_frame = d.planet_frame;
	m_desc.sea_level_density = d.sea_level_density; m_desc.scale_height = d.scale_height; m_desc.vacuum_cutoff_altitude = d.vacuum_cutoff_altitude;
	m_desc.sea_level_pressure = d.sea_level_pressure; m_desc.gas_constant_r = d.gas_constant_r; m_desc.temperature_k = d.temperature_k; m_desc.adiabatic_index = d.adiabatic_index;
	m_desc.ambient_wind = d.ambient_wind; m_desc.gust_strength = d.gust_strength; m_desc.gust_frequency = d.gust_frequency; m_desc.model = d.model;
	m_desc.lapse_rate_k_per_m = d.lapse_rate_k_per_m; m_desc.tropopause_altitude_m = d.tropopause_altitude_m; m_desc.surface_gravity_m_s2 = d.surface_gravity_m_s2;
	m_desc.enable_wake_pressure_projection = d.enable_wake_pressure_projection; m_desc.wake_jacobi_iterations = d.wake_jacobi_iterations;
	m_desc.enable_compressible_bluff_drag = d.enable_compressible_bluff_drag; m_desc.enable_two_way_wake_reaction = d.enable_two_way_wake_reaction;
	m_desc.enable_air_buoyancy = d.enable_air_buoyancy; m_desc.default_magnus_coeff = d.default_magnus_coeff;
	(void)m_wake.reconfigure_projection_preserving_cells(m_desc.enable_wake_pressure_projection, m_desc.wake_jacobi_iterations);
}

void AirSolver::set_wake_grid_origin(const matter::SpacePos &origin) noexcept {
	if (!origin.is_finite()) return;
	m_wake.set_origin(origin); m_desc.grid_origin = m_wake.origin();
}

Result<void> AirSolver::reconfigure_wake(bool enable_pressure_projection, uint32_t jacobi_iters) noexcept {
	const uint32_t clamped_iters = std::clamp(jacobi_iters, 1u, 128u);
	if (m_initialized && m_wake.has_grid()) {
		AirWakeGridDesc wd = m_wake.desc();
		if (wd.enable_pressure_projection != enable_pressure_projection || wd.jacobi_iterations != clamped_iters) {
			wd.enable_pressure_projection = enable_pressure_projection; wd.jacobi_iterations = clamped_iters;
			if (const Result<void> wake_res = m_wake.init(wd, m_metal, nullptr); !wake_res.ok()) {
				const AirWakeGridDesc cur = m_wake.desc();
				m_desc.enable_wake_pressure_projection = cur.enable_pressure_projection; m_desc.wake_jacobi_iterations = cur.jacobi_iterations;
				return wake_res.error();
			}
			m_desc.grid_origin = m_wake.origin();
		}
	}
	m_desc.enable_wake_pressure_projection = enable_pressure_projection; m_desc.wake_jacobi_iterations = clamped_iters;
	return Result<void>::success();
}

Result<void> AirSolver::set_body_air_params(BodyHandle body, const AirBodyParams &params) noexcept {
	if (!body.is_valid() || !std::isfinite(params.fuselage_bluff_drag_scale) || params.fuselage_bluff_drag_scale < 0.0f ||
	    !std::isfinite(params.magnus_coeff) || params.magnus_coeff < 0.0f ||
	    !std::isfinite(params.buoyancy_volume_m3) || params.buoyancy_volume_m3 < 0.0f) return ErrorCode::InvalidArgument;
	for (AirBodyEntry &e : m_body_air_params.span()) if (e.body == body) { e.params = params; return Result<void>::success(); }
	const ErrorCode err = m_body_air_params.try_push_back(AirBodyEntry{body, params});
	return (err == ErrorCode::Ok) ? Result<void>::success() : Result<void>(err);
}

void AirSolver::remove_body_air_params(BodyHandle body) noexcept {
	for (std::size_t i = 0u; i < m_body_air_params.size(); ++i) {
		if (m_body_air_params[i].body == body) {
			if (const std::size_t last = m_body_air_params.size() - 1u; i != last) m_body_air_params[i] = m_body_air_params[last];
			m_body_air_params.pop_back(); return;
		}
	}
}

const AirBodyParams *AirSolver::body_air_params(BodyHandle body) const noexcept {
	if (!body.is_valid() || m_body_air_params.empty()) return nullptr;
	for (const AirBodyEntry &e : m_body_air_params.span()) if (e.body == body) return &e.params;
	return nullptr;
}

Result<uint32_t> AirSolver::add_aero_surface(const AeroSurface &surface) noexcept {
	if (surface.body_slot == kInvalidIndex || !std::isfinite(surface.area) || surface.area < 0.0f ||
	    !surface.local_cp.is_finite() || !surface.local_normal.is_finite() || !surface.local_chord_axis.is_finite()) return ErrorCode::InvalidArgument;
	const uint32_t idx = static_cast<uint32_t>(m_aero_surfaces.size());
	const ErrorCode err = m_aero_surfaces.try_push_back(surface);
	if (err != ErrorCode::Ok) return err;
	if (surface.body_slot != kInvalidIndex && surface.area > 0.0f) ++m_active_surface_count;
	(void)m_last_surface_loads.try_push_back(AeroSurfaceDiagnostics{});
	return Result<uint32_t>(idx);
}

Result<void> AirSolver::set_aero_surface(uint32_t index, const AeroSurface &surface) noexcept {
	if (index >= m_aero_surfaces.size()) return ErrorCode::OutOfCapacity;
	if (!std::isfinite(surface.area) || surface.area < 0.0f || !surface.local_cp.is_finite() ||
	    !surface.local_normal.is_finite() || !surface.local_chord_axis.is_finite()) return ErrorCode::InvalidArgument;
	const bool was_active = (m_aero_surfaces[index].body_slot != kInvalidIndex && m_aero_surfaces[index].area > 0.0f);
	m_aero_surfaces[index] = surface;
	if (surface.body_slot == kInvalidIndex) {
		m_aero_surfaces[index].area = 0.0f;
		if (index < m_last_surface_loads.size()) m_last_surface_loads[index] = AeroSurfaceDiagnostics{};
	}
	const bool is_active = (m_aero_surfaces[index].body_slot != kInvalidIndex && m_aero_surfaces[index].area > 0.0f);
	if (was_active && !is_active && m_active_surface_count > 0u) --m_active_surface_count;
	else if (!was_active && is_active) ++m_active_surface_count;
	return Result<void>::success();
}

bool AirSolver::set_aero_surface_deflection(uint32_t idx, float deflection_rad) noexcept {
	if (idx >= m_aero_surfaces.size() || !std::isfinite(deflection_rad) || m_aero_surfaces[idx].body_slot == kInvalidIndex) return false;
	m_aero_surfaces[idx].control_deflection_rad = deflection_rad; return true;
}

void AirSolver::deactivate_aero_surface(uint32_t index) noexcept {
	if (index >= m_aero_surfaces.size()) return;
	if (m_aero_surfaces[index].body_slot != kInvalidIndex && m_aero_surfaces[index].area > 0.0f && m_active_surface_count > 0u) {
		--m_active_surface_count;
	}
	m_aero_surfaces[index].body_slot = kInvalidIndex; m_aero_surfaces[index].area = 0.0f;
	if (index < m_last_surface_loads.size()) m_last_surface_loads[index] = AeroSurfaceDiagnostics{};
}

void AirSolver::clear_aero_surfaces() noexcept { m_aero_surfaces.clear(); m_active_surface_count = 0u; m_last_surface_loads.clear(); }

AeroSurfaceDiagnostics AirSolver::surface_diagnostics(uint32_t idx) const noexcept {
	return (idx < m_last_surface_loads.size()) ? m_last_surface_loads[idx] : AeroSurfaceDiagnostics{};
}

void AirSolver::evaluate_surface_coefficients(const AeroSurface &surface, float alpha_rad, float &out_cl, float &out_cd) noexcept {
	float stall_blend = 0.0f;
	evaluate_polar_coefficients_ex(surface.cl_slope, surface.stall_angle_rad, surface.cd0, surface.aspect_ratio,
		surface.oswald_efficiency, surface.cd_flat_plate, alpha_rad, surface.alpha0_rad, 0.0f,
		surface.cl_slope_is_section_2d, surface.area, -1.0f, out_cl, out_cd, stall_blend);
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

AirSample AirSolver::sample_air(const matter::SpacePos &world_pos) const noexcept {
	AirSample out{0.0, 0.0f, 0.0f, 0.0f, 0.0f, math::SimdVec3::zero()};
	if (!world_pos.is_finite()) return out;
	if (m_desc.spherical) {
		out.altitude = (world_pos - m_desc.planet_center).length() - m_desc.planet_radius;
	} else {
		const double sea_cell_d = std::floor((m_desc.sea_level_y + matter::kSpaceHalfCell) * matter::kSpaceInvCellSize);
		const double cy_d = static_cast<double>(world_pos.cy);
		if (!std::isfinite(sea_cell_d) || !std::isfinite(cy_d) || std::abs(m_desc.sea_level_y) > 1.0e18) return out;
		out.altitude = (cy_d - sea_cell_d) * matter::kSpaceCellSize + (world_pos.ly - (m_desc.sea_level_y - sea_cell_d * matter::kSpaceCellSize));
	}
	if (!std::isfinite(out.altitude) || out.altitude >= m_desc.vacuum_cutoff_altitude ||
	    m_desc.sea_level_density <= 0.0 || m_desc.scale_height <= 0.0) return out;

	double taper = 1.0;
	const double taper_start = m_desc.vacuum_cutoff_altitude * kVacuumTaperFraction;
	if (out.altitude > taper_start) {
		const double t = std::clamp((out.altitude - taper_start) / std::max(m_desc.vacuum_cutoff_altitude - taper_start, 1.0), 0.0, 1.0);
		taper = 1.0 - (t * t * (3.0 - 2.0 * t));
	}

	double rho_d = 0.0, pressure_d = 0.0, temp_k = m_desc.temperature_k;
	const double h_eff = std::max(out.altitude, -0.5 * m_desc.scale_height), r_gas = m_desc.gas_constant_r;
	if (m_desc.model == AtmosphereModel::LegacyExponential) {
		const double baro_ratio = std::exp(-h_eff / m_desc.scale_height);
		rho_d = m_desc.sea_level_density * baro_ratio * taper;
		pressure_d = m_desc.sea_level_pressure * baro_ratio * taper;
		const double h_trop = std::clamp(out.altitude, 0.0, 11'000.0);
		temp_k = std::max(m_desc.temperature_k - 0.0065 * h_trop, std::min(m_desc.temperature_k, 216.65));
	} else if (m_desc.model == AtmosphereModel::ExponentialIdealGas) {
		const double lapse = std::max(m_desc.lapse_rate_k_per_m, 0.0), h_trop_cfg = std::max(m_desc.tropopause_altitude_m, 0.0);
		const double t_trop = std::max(50.0, m_desc.temperature_k - lapse * h_trop_cfg);
		temp_k = (m_desc.temperature_k >= 50.0) ? std::max(t_trop, m_desc.temperature_k - lapse * std::clamp(out.altitude, 0.0, h_trop_cfg)) : m_desc.temperature_k;
		rho_d = m_desc.sea_level_density * std::exp(-h_eff / m_desc.scale_height) * taper;
		pressure_d = rho_d * r_gas * temp_k;
	} else {
		const double t0 = m_desc.temperature_k, g = std::max(m_desc.surface_gravity_m_s2, 0.0);
		const double p0 = (m_desc.sea_level_pressure > 0.0) ? m_desc.sea_level_pressure : (m_desc.sea_level_density * r_gas * t0);
		const double lapse = std::max(m_desc.lapse_rate_k_per_m, 0.0), h_trop_cfg = std::max(m_desc.tropopause_altitude_m, 0.0);
		if (t0 > 0.0 && r_gas > 0.0 && p0 > 0.0) {
			const double t_floor = (t0 > 50.0) ? 50.0 : t0;
			const double h_trop_eff = (lapse > 1.0e-12 && t0 > 50.0) ? std::min(h_trop_cfg, (t0 - t_floor) / lapse) : 0.0;
			const double t_trop = std::max(t_floor, t0 - lapse * h_trop_eff);
			if (lapse > 1.0e-12 && h_eff <= h_trop_eff) {
				temp_k = std::max(t_floor, t0 - lapse * h_eff);
				pressure_d = p0 * std::pow(temp_k / t0, g / (r_gas * lapse));
			} else {
				const double p_trop = (lapse > 1.0e-12 && h_trop_eff > 0.0) ? (p0 * std::pow(t_trop / t0, g / (r_gas * lapse))) : p0;
				temp_k = t_trop;
				pressure_d = p_trop * std::exp(-g * (h_eff - h_trop_eff) / (r_gas * t_trop));
			}
			pressure_d *= taper;
			rho_d = pressure_d / (r_gas * temp_k);
		}
	}

	out.density = static_cast<float>(rho_d); out.pressure = static_cast<float>(pressure_d);
	if (!std::isfinite(out.density) || out.density <= 0.0f) return AirSample{out.altitude, 0.0f, 0.0f, 0.0f, 0.0f, math::SimdVec3::zero()};
	out.temperature_k = static_cast<float>(temp_k);
	out.speed_of_sound = static_cast<float>(std::sqrt(std::max(m_desc.adiabatic_index * r_gas * temp_k, 0.0)));
	math::SimdVec3 v_corot = math::SimdVec3::zero();
	if (m_desc.planet_velocity.length_sq() > 0.0 || m_desc.planet_angular_velocity.length_sq() > 0.0) {
		v_corot = (m_desc.planet_velocity + math::SimdDVec3::cross(m_desc.planet_angular_velocity, world_pos - m_desc.planet_center)).to_vec3f();
		if (!v_corot.is_finite()) v_corot = math::SimdVec3::zero();
	}
	out.wind_velocity = v_corot + m_desc.ambient_wind + sample_gust(world_pos) + m_wake.sample(world_pos);
	return out;
}

void AirSolver::inject_wake_impulse(const matter::SpacePos &world_pos, math::SimdVec3 delta_velocity, float radius_m) noexcept {
	m_wake.inject_velocity_impulse(world_pos, delta_velocity, radius_m);
}

void AirSolver::inject_wake_momentum(const matter::SpacePos &world_pos, math::SimdVec3 impulse_ns, float rho_kg_m3, float radius_m) noexcept {
	m_wake.inject_momentum_impulse(world_pos, impulse_ns, rho_kg_m3, radius_m);
}

void AirSolver::inject_wake_reactions(std::span<const WakeReactionImpulse> reactions) noexcept {
	for (const WakeReactionImpulse &r : reactions) m_wake.inject_momentum_impulse(r.world_pos, r.impulse_ns, r.rho_kg_m3, r.radius_m);
}

void AirSolver::clear_wake_grid() noexcept { m_wake.clear(); }

void AirSolver::measure_wake_divergence(float &out_pre_rms, float &out_post_rms) const noexcept {
	m_wake.measure_divergence(out_pre_rms, out_post_rms);
}

Result<void> AirSolver::step(double dt, const substrate::AdaptiveBudget &budget, double *out_gpu_ms) noexcept {
	if (!std::isfinite(dt) || dt < 0.0) return ErrorCode::InvalidArgument;
	if (out_gpu_ms != nullptr) *out_gpu_ms = 0.0;
	if (dt == 0.0) return Result<void>::success();
	m_time_sec += dt;
	return m_wake.step(dt, m_desc.ambient_wind, budget, out_gpu_ms);
}

WakeGridStats AirSolver::wake_grid_stats() const noexcept { return m_wake.stats(); }

float AirSolver::evaluate_downwash_rad(
	uint32_t surf_idx, const matter::BodyStore &bodies,
	std::span<const float> surface_exposures, std::span<const float> surface_ground_clearances) const noexcept {
	const AeroSurface &surf = m_aero_surfaces[surf_idx];
	const uint32_t up_idx = surf.downwash_source_surface;
	if (up_idx >= m_aero_surfaces.size() || up_idx == surf_idx || !std::isfinite(surf.downwash_factor)) return 0.0f;
	const AeroSurface &up = m_aero_surfaces[up_idx];
	const float exp_up = lookup_exposure(up_idx, surface_exposures);
	if (up.body_slot >= bodies.size() || up.area <= 0.0f || exp_up <= 0.0f) return 0.0f;
	const math::DQuat rot_up = bodies.rotations()[up.body_slot];
	const AirSample air_up = sample_air(bodies.positions()[up.body_slot].translated(rot_up.rotate(math::SimdDVec3(up.local_cp))));
	if (air_up.density <= 0.0f) return 0.0f;
	const FluidSurfaceRawEval raw_up = evaluate_fluid_surface_raw(
		make_surface_spec(up, lookup_clearance(up_idx, surface_ground_clearances), 0.0f),
		rot_up, bodies.linear_velocities()[up.body_slot], bodies.angular_velocities()[up.body_slot],
		math::SimdDVec3(air_up.wind_velocity), static_cast<double>(air_up.density) * exp_up, static_cast<double>(air_up.speed_of_sound));
	const float ar_up = std::max(std::isfinite(up.aspect_ratio) ? up.aspect_ratio : 6.0f, 0.1f);
	const float dw = surf.downwash_factor * (2.0f * raw_up.cl) / (units::kPiF * ar_up);
	return std::isfinite(dw) ? dw : 0.0f;
}

uint32_t AirSolver::wake_bodies_in_wind(
	matter::BodyStore &bodies, const geom::ShapeStore &shapes, float force_threshold_n, float min_accel_mps2,
	const matter::GravityField *gravity) const noexcept {
	if (!std::isfinite(force_threshold_n) || !std::isfinite(min_accel_mps2)) return 0u;
	if (m_desc.ambient_wind.length_sq() <= 1.0f && m_desc.gust_strength <= 1e-4f && m_desc.planet_velocity.length_sq() <= 1.0 &&
	    m_desc.planet_angular_velocity.length_sq() <= 1.0e-18 && !has_wake_grid() && m_body_air_params.empty()) return 0u;
	const auto positions = bodies.positions(); const auto rotations = bodies.rotations();
	const auto lin_vels = bodies.linear_velocities(); const auto ang_vels = bodies.angular_velocities();
	const auto inv_masses = bodies.inv_masses(); const auto motion_types = bodies.motion_types();
	const auto active_flags = bodies.active_flags(); const auto body_shapes = bodies.shapes();
	const uint8_t dynamic_tag = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const float thresh = std::max(force_threshold_n, 0.0f), min_a = std::max(min_accel_mps2, 0.0f);
	const uint32_t n = static_cast<uint32_t>(bodies.size());

	core::AlignedBuffer<float, 64> slot_force; core::AlignedBuffer<uint8_t, 64> has_surface;
	if (slot_force.try_resize(n, 0.0f) != ErrorCode::Ok) return 0u;
	if (!m_aero_surfaces.empty()) {
		if (has_surface.try_resize(n, uint8_t{0u}) != ErrorCode::Ok) return 0u;
		for (const AeroSurface &surf : m_aero_surfaces) if (surf.body_slot < n && surf.area > 0.0f) has_surface[surf.body_slot] = uint8_t{1u};
	}

	for (uint32_t slot = 0u; slot < n; ++slot) {
		if (active_flags[slot] != 0u || motion_types[slot] != dynamic_tag || inv_masses[slot] <= 0.0) continue;
		const AirBodyParams *bp = body_air_params(bodies.handle_at_slot(slot));
		const bool body_has_surf = !has_surface.empty() && has_surface[slot] != 0u;
		const float bluff_scale = body_has_surf ? (bp ? std::max(bp->fuselage_bluff_drag_scale, 0.0f) : 0.0f) : 1.0f;
		const bool has_buoy = (m_desc.enable_air_buoyancy && bp != nullptr && bp->buoyancy_volume_m3 > 0.0f);
		if ((bluff_scale <= 0.0f || m_default_drag_cd <= 0.0f) && !has_buoy) continue;
		const AirSample air = sample_air(positions[slot]);
		if (air.density <= 0.0f) continue;
		if (bluff_scale > 0.0f && m_default_drag_cd > 0.0f) {
			const math::SimdDVec3 v_rel = math::SimdDVec3(air.wind_velocity) - lin_vels[slot];
			if (const double v_sq = v_rel.length_sq(); v_sq > 1.0e-4) {
				float area = 0.0f, char_rad = 0.0f;
				estimate_shape_drag_geometry(shapes, body_shapes[slot], rotations[slot].inv_rotate(v_rel / std::sqrt(v_sq)).to_vec3f(), area, char_rad, 0u);
				slot_force[slot] += 0.5f * air.density * static_cast<float>(v_sq) * area * m_default_drag_cd * bluff_scale;
			}
		}
		if (has_buoy) {
			const double g_mag = (gravity != nullptr) ? gravity->acceleration_at_for_body(positions[slot], bodies.handle_at_slot(slot)).length() : m_desc.surface_gravity_m_s2;
			slot_force[slot] += static_cast<float>(static_cast<double>(air.density) * bp->buoyancy_volume_m3 * g_mag);
		}
	}
	for (const AeroSurface &surf : m_aero_surfaces) {
		const uint32_t slot = surf.body_slot;
		if (slot >= n || surf.area <= 0.0f || active_flags[slot] != 0u || motion_types[slot] != dynamic_tag || inv_masses[slot] <= 0.0) continue;
		const math::SimdDVec3 r_cp_w = rotations[slot].rotate(math::SimdDVec3(surf.local_cp));
		const AirSample air = sample_air(positions[slot].translated(r_cp_w));
		const double v_sq = (math::SimdDVec3(air.wind_velocity) - (lin_vels[slot] + math::SimdDVec3::cross(ang_vels[slot], r_cp_w))).length_sq();
		if (air.density <= 0.0f || v_sq <= 1.0e-4) continue;
		slot_force[slot] += 0.5f * air.density * static_cast<float>(v_sq) * surf.area * std::max({surf.cd0, 0.2f, std::abs(surf.cl_slope) * 0.25f});
	}
	uint32_t woken = 0u;
	for (uint32_t slot = 0u; slot < n; ++slot) {
		if (const float f = slot_force[slot]; f > thresh && static_cast<double>(f) * inv_masses[slot] >= static_cast<double>(min_a) && bodies.activate(bodies.handle_at_slot(slot))) ++woken;
	}
	return woken;
}

Result<void> AirSolver::compute_body_wrenches(
	const matter::BodyStore &bodies, const geom::ShapeStore &shapes,
	core::AlignedBuffer<matter::FluidWrench, 16> &out_wrenches, float dt) const noexcept {
	return compute_body_wrenches(bodies, shapes, out_wrenches, dt, nullptr, {}, {}, nullptr, {});
}

Result<void> AirSolver::compute_body_wrenches(
	const matter::BodyStore &bodies, const geom::ShapeStore &shapes,
	core::AlignedBuffer<matter::FluidWrench, 16> &out_wrenches, float dt,
	const matter::GravityField *gravity, std::span<const float> surface_exposures,
	std::span<const float> surface_ground_clearances,
	core::AlignedBuffer<WakeReactionImpulse, 16> *out_wake_reactions,
	std::span<const float> body_submerged) const noexcept {
	out_wrenches.clear();
	if (out_wake_reactions != nullptr) out_wake_reactions->clear();
	const auto active_slots = bodies.active_slots();
	const uint32_t n_bodies = static_cast<uint32_t>(bodies.size());
	const bool has_surfaces = (m_active_surface_count > 0u);
	if (has_surfaces && m_last_surface_loads.size() != m_aero_surfaces.size())
		(void)m_last_surface_loads.try_resize(m_aero_surfaces.size(), AeroSurfaceDiagnostics{});
	if (!m_last_surface_loads.empty()) {
		for (AeroSurfaceDiagnostics &d : m_last_surface_loads.span()) d = AeroSurfaceDiagnostics{};
	}
	if (active_slots.empty()) return Result<void>::success();

	const double safe_dt = (std::isfinite(dt) && dt > 0.0f) ? std::max(static_cast<double>(dt), 1.0e-5) : (1.0 / 60.0);
	const auto positions = bodies.positions(); const auto rotations = bodies.rotations();
	const auto inertia_rots = bodies.inertia_rots(); const auto lin_vels = bodies.linear_velocities();
	const auto ang_vels = bodies.angular_velocities(); const auto inv_masses = bodies.inv_masses();
	const auto inv_inertias = bodies.inv_inertia_diags(); const auto dof_masks = bodies.dof_masks();
	const auto lin_damps = bodies.linear_dampings(); const auto ang_damps = bodies.angular_dampings();
	const auto motion_types = bodies.motion_types(); const auto active_flags = bodies.active_flags();
	const auto body_shapes = bodies.shapes();
	const uint8_t dynamic_tag = static_cast<uint8_t>(matter::MotionType::Dynamic);

	core::AlignedBuffer<uint32_t, 64> slot_head, slot_tail, surf_next;
	core::AlignedBuffer<uint8_t, 64> slot_has_bluff;
	core::AlignedBuffer<math::SimdDVec3, 16> slot_bluff_f, slot_bluff_tau, slot_buoy_f;
	core::AlignedBuffer<double, 16> slot_magnus_k;
	core::AlignedBuffer<float, 16> slot_bluff_q;
	if (has_surfaces) {
		if (auto e = slot_head.try_resize(n_bodies, kInvalidIndex); e != ErrorCode::Ok) return e;
		if (auto e = slot_tail.try_resize(n_bodies, kInvalidIndex); e != ErrorCode::Ok) return e;
		if (auto e = surf_next.try_resize(m_aero_surfaces.size(), kInvalidIndex); e != ErrorCode::Ok) return e;
		if (auto e = slot_has_bluff.try_resize(n_bodies, uint8_t{0u}); e != ErrorCode::Ok) return e;
		if (auto e = slot_bluff_f.try_resize(n_bodies, math::SimdDVec3::zero()); e != ErrorCode::Ok) return e;
		if (auto e = slot_bluff_tau.try_resize(n_bodies, math::SimdDVec3::zero()); e != ErrorCode::Ok) return e;
		if (auto e = slot_buoy_f.try_resize(n_bodies, math::SimdDVec3::zero()); e != ErrorCode::Ok) return e;
		if (auto e = slot_magnus_k.try_resize(n_bodies, 0.0); e != ErrorCode::Ok) return e;
		if (auto e = slot_bluff_q.try_resize(n_bodies, 0.0f); e != ErrorCode::Ok) return e;
		for (uint32_t si = 0u; si < static_cast<uint32_t>(m_aero_surfaces.size()); ++si) {
			const uint32_t slot = m_aero_surfaces[si].body_slot;
			if (slot >= n_bodies || m_aero_surfaces[si].area <= 0.0f) continue;
			if (slot_head[slot] == kInvalidIndex) slot_head[slot] = si;
			else surf_next[slot_tail[slot]] = si;
			slot_tail[slot] = si;
		}
	}

	const auto mask_lin = [](const math::SimdDVec3 &v, uint8_t d) noexcept {
		return math::SimdDVec3((d & matter::kDofTx) ? v.x() : 0.0, (d & matter::kDofTy) ? v.y() : 0.0, (d & matter::kDofTz) ? v.z() : 0.0);
	};
	const auto mask_ang = [](const math::SimdDVec3 &v, uint8_t d) noexcept {
		return math::SimdDVec3((d & matter::kDofRx) ? v.x() : 0.0, (d & matter::kDofRy) ? v.y() : 0.0, (d & matter::kDofRz) ? v.z() : 0.0);
	};

	const GasProperties gas = build_gas_properties(m_desc);
	for (const uint32_t slot : active_slots) {
		if (slot >= n_bodies || motion_types[slot] != dynamic_tag) continue;
		const double inv_m = inv_masses[slot];
		const math::SimdVec3 inv_i_f = inv_inertias[slot];
		const bool has_lin = (inv_m > 0.0), has_rot = (inv_i_f.length_sq() > 0.0f);
		if (!has_lin && !has_rot) continue;

		const AirBodyParams *bp = body_air_params(bodies.handle_at_slot(slot));
		const bool body_has_surf = has_surfaces && slot_head[slot] != kInvalidIndex;
		const float bluff_scale = body_has_surf ? (bp ? std::max(bp->fuselage_bluff_drag_scale, 0.0f) : 0.0f) : 1.0f;
		const float eff_magnus = (bp && bp->magnus_coeff > 0.0f) ? bp->magnus_coeff : m_desc.default_magnus_coeff;
		const bool has_buoy = has_lin && m_desc.enable_air_buoyancy && bp != nullptr && bp->buoyancy_volume_m3 > 0.0f;
		if (bluff_scale <= 0.0f && eff_magnus <= 0.0f && !has_buoy) continue;

		const AirSample air = sample_air(positions[slot]);
		if (air.density <= 0.0f) continue;
		const math::SimdDVec3 v_rel_d = math::SimdDVec3(air.wind_velocity) - lin_vels[slot];
		const double speed_sq_d = v_rel_d.length_sq(), speed_d = std::sqrt(speed_sq_d);
		const math::SimdDVec3 flow_dir_d = (speed_d > kMinFlowSpeed) ? (v_rel_d / speed_d) : math::SimdDVec3::unit_x();
		const double q_dyn_d = 0.5 * static_cast<double>(air.density) * speed_sq_d;
		float area = 0.0f, char_rad = 0.0f;
		if (bluff_scale > 0.0f || eff_magnus > 0.0f)
			estimate_shape_drag_geometry(shapes, body_shapes[slot], rotations[slot].inv_rotate(flow_dir_d).to_vec3f(), area, char_rad, 0u);

		const double ld_f = static_cast<double>(lin_damps[slot]);
		const double l_damp = (ld_f > 0.0) ? std::exp(-ld_f * safe_dt) : 1.0;
		const double ad_f = static_cast<double>(ang_damps[slot]);
		const double a_damp = (ad_f > 0.0) ? std::exp(-ad_f * safe_dt) : 1.0;
		math::SimdDVec3 force = math::SimdDVec3::zero(), torque = math::SimdDVec3::zero(), buoy_f = math::SimdDVec3::zero();
		bool wrote_bluff = false;
		if (has_lin && bluff_scale > 0.0f && area > 0.0f && speed_d > kMinFlowSpeed && m_default_drag_cd > 0.0f) {
			double cd_eff = static_cast<double>(m_default_drag_cd);
			if (m_desc.enable_compressible_bluff_drag || (bp && bp->use_compressible_drag)) {
				const double mach = (air.speed_of_sound > 1.0f) ? (speed_d / static_cast<double>(air.speed_of_sound)) : 0.0;
				const double char_len = std::max(2.0 * static_cast<double>(char_rad), 1.0e-4);
				const double mu = sutherland_viscosity(static_cast<double>(air.temperature_k), gas);
				const double re = (mu > 1.0e-18) ? (static_cast<double>(air.density) * speed_d * char_len / mu) : 1.0e9;
				cd_eff = bluff_body_drag_coeff(mach, re, knudsen_number(static_cast<double>(air.density), char_len, gas), cd_eff, gas);
			}
			const double eff_spd = (math::SimdDVec3(air.wind_velocity).length_sq() <= 1.0e-12) ? (speed_d * l_damp) : speed_d;
			const double max_drag_d = 0.85 * (1.0 / inv_m) * eff_spd / safe_dt;
			double f_mag = q_dyn_d * cd_eff * static_cast<double>(area) * static_cast<double>(bluff_scale);
			if (!std::isfinite(f_mag) || f_mag > max_drag_d) f_mag = max_drag_d;
			force += flow_dir_d * f_mag; wrote_bluff = (f_mag > 0.0);
		}
		if (has_rot && bluff_scale > 0.0f && area > 0.0f && char_rad > 0.0f && m_angular_drag_coeff > 0.0f) {
			const math::SimdDVec3 body_w = ang_vels[slot];
			if (const double w_len = body_w.length(); w_len > static_cast<double>(kMinFlowSpeed)) {
				const math::SimdDVec3 w_hat_l = eff_inertia_rot(rotations[slot], inertia_rots[slot]).inv_rotate(body_w / w_len), ii_d(inv_i_f);
				const double k_w = w_hat_l.x() * w_hat_l.x() * ii_d.x() + w_hat_l.y() * w_hat_l.y() * ii_d.y() + w_hat_l.z() * w_hat_l.z() * ii_d.z();
				const double max_t = (k_w > 1.0e-12) ? (0.85 * (w_len * a_damp) / (k_w * safe_dt)) : 0.0;
				const double r3 = static_cast<double>(char_rad) * char_rad * char_rad;
				double t_mag = static_cast<double>(air.density) * m_angular_drag_coeff * bluff_scale * area * r3 * w_len * w_len;
				if (!std::isfinite(t_mag) || t_mag > max_t) t_mag = max_t;
				torque += body_w * (-t_mag / w_len); wrote_bluff = wrote_bluff || (t_mag > 0.0);
			}
		}
		double mag_k = 0.0;
		if (has_lin && eff_magnus > 0.0f && char_rad > 0.0f && speed_d > kMinFlowSpeed &&
		    ang_vels[slot].length_sq() > static_cast<double>(kMinFlowSpeed) * kMinFlowSpeed) {
			const double r_d = static_cast<double>(char_rad);
			mag_k = static_cast<double>(eff_magnus) * air.density * ((4.0 / 3.0) * units::kPi * r_d * r_d * r_d);
		}
		if (has_buoy) {
			const math::SimdDVec3 g_vec = (gravity != nullptr) ? gravity->acceleration_at_for_body(positions[slot], bodies.handle_at_slot(slot)) : math::SimdDVec3(0.0, -m_desc.surface_gravity_m_s2, 0.0);
			buoy_f = g_vec * (-static_cast<double>(air.density) * static_cast<double>(bp->buoyancy_volume_m3));
		}
		if (body_has_surf) {
			slot_bluff_f[slot] = force; slot_bluff_tau[slot] = torque; slot_buoy_f[slot] = buoy_f;
			slot_magnus_k[slot] = mag_k; slot_bluff_q[slot] = static_cast<float>(std::min(q_dyn_d, 1.0e30));
			slot_has_bluff[slot] = wrote_bluff ? uint8_t{1u} : uint8_t{0u};
			continue;
		}
		const double body_air_frac = (slot < body_submerged.size()) ? std::clamp(1.0 - static_cast<double>(body_submerged[slot]), 0.0, 1.0) : 1.0;
		if (body_air_frac <= 0.0) continue;
		force *= body_air_frac; torque *= body_air_frac; mag_k *= body_air_frac; buoy_f *= body_air_frac;
		if (mag_k > 0.0) {
			const math::SimdDVec3 v_post_drag = (lin_vels[slot] * l_damp - math::SimdDVec3(air.wind_velocity)) + mask_lin(force * (inv_m * safe_dt), dof_masks[slot]);
			force += magnus_cayley_force(ang_vels[slot], v_post_drag, mag_k, inv_m, safe_dt);
		}
		force += buoy_f;
		if (force.length_sq() > 0.0 || torque.length_sq() > 0.0) {
			if (auto err = out_wrenches.try_push_back(matter::FluidWrench{slot, 0.0f, static_cast<float>(std::min(q_dyn_d, 1.0e30)), 0u, force, torque}); err != ErrorCode::Ok) return err;
		}
	}

	if (!has_surfaces) return Result<void>::success();
	const bool emit_wake = (out_wake_reactions != nullptr && m_desc.enable_two_way_wake_reaction);
	const float min_wake_r = 0.5f * m_wake.active_cell_size();
	core::AlignedBuffer<CoupledAeroSurfaceInput, 16> heap_in;
	core::AlignedBuffer<CoupledAeroSurfaceReaction, 16> heap_rx;
	core::AlignedBuffer<uint32_t, 16> heap_idx;
	core::AlignedBuffer<double, 16> heap_rho;
	core::AlignedBuffer<math::SimdDVec3, 16> heap_flow;

	for (const uint32_t slot : active_slots) {
		if (slot >= n_bodies || active_flags[slot] == 0u || motion_types[slot] != dynamic_tag || slot_head[slot] == kInvalidIndex) continue;
		const double inv_m = inv_masses[slot];
		const math::SimdVec3 inv_i_f = inv_inertias[slot];
		if (inv_m <= 0.0 && inv_i_f.length_sq() <= 0.0f) continue;

		uint32_t s_count = 0u;
		for (uint32_t si = slot_head[slot]; si != kInvalidIndex; si = surf_next[si]) ++s_count;
		CoupledAeroSurfaceInput stack_in[kInlineSurfaceCap]{}; CoupledAeroSurfaceReaction stack_rx[kInlineSurfaceCap]{};
		uint32_t stack_idx[kInlineSurfaceCap]{}; double stack_rho[kInlineSurfaceCap]{}; math::SimdDVec3 stack_flow[kInlineSurfaceCap]{};
		CoupledAeroSurfaceInput *in_ptr = stack_in; CoupledAeroSurfaceReaction *rx_ptr = stack_rx;
		uint32_t *idx_ptr = stack_idx; double *rho_ptr = stack_rho; math::SimdDVec3 *flow_ptr = stack_flow;
		if (s_count > kInlineSurfaceCap) {
			if (heap_in.try_resize(s_count) != ErrorCode::Ok || heap_rx.try_resize(s_count) != ErrorCode::Ok ||
			    heap_idx.try_resize(s_count) != ErrorCode::Ok || heap_rho.try_resize(s_count) != ErrorCode::Ok ||
			    heap_flow.try_resize(s_count) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
			in_ptr = heap_in.data(); rx_ptr = heap_rx.data(); idx_ptr = heap_idx.data(); rho_ptr = heap_rho.data(); flow_ptr = heap_flow.data();
		}

		const math::DQuat rot = rotations[slot];
		const math::SimdDVec3 v_body = lin_vels[slot], w_body = ang_vels[slot];
		const uint8_t dof = dof_masks[slot];
		const double ld_f = static_cast<double>(lin_damps[slot]);
		const double l_damp = (ld_f > 0.0) ? std::exp(-ld_f * safe_dt) : 1.0;
		const double ad_f = static_cast<double>(ang_damps[slot]);
		const double a_damp = (ad_f > 0.0) ? std::exp(-ad_f * safe_dt) : 1.0;
		uint32_t k = 0u, total_surf = 0u; float exp_sum = 0.0f; bool has_wind_shear = false; float max_q_raw = 0.0f;
		math::SimdDVec3 ref_wind = math::SimdDVec3::zero(), f_raw_sum = math::SimdDVec3::zero(), tau_raw_sum = math::SimdDVec3::zero();
		for (uint32_t si = slot_head[slot]; si != kInvalidIndex; si = surf_next[si]) {
			const AeroSurface &surf = m_aero_surfaces[si];
			const float exp_i = lookup_exposure(si, surface_exposures);
			++total_surf; exp_sum += std::clamp(exp_i, 0.0f, 1.0f);
			if (exp_i <= 0.0f) continue;
			const AirSample air = sample_air(positions[slot].translated(rot.rotate(math::SimdDVec3(surf.local_cp))));
			if (air.density <= 0.0f) continue;
			const math::SimdDVec3 fvel(air.wind_velocity);
			if (k == 0u) ref_wind = fvel;
			else if ((fvel - ref_wind).length_sq() > 1.0e-8) has_wind_shear = true;
			const float dw_rad = (surf.downwash_source_surface != kInvalidIndex) ? evaluate_downwash_rad(si, bodies, surface_exposures, surface_ground_clearances) : 0.0f;
			in_ptr[k] = CoupledAeroSurfaceInput{make_surface_spec(surf, lookup_clearance(si, surface_ground_clearances), dw_rad), fvel, air.density, air.speed_of_sound, exp_i};
			idx_ptr[k] = si; rho_ptr[k] = static_cast<double>(air.density) * exp_i;
			const FluidSurfaceRawEval raw = evaluate_fluid_surface_raw(in_ptr[k].spec, rot, v_body, w_body, fvel, rho_ptr[k], in_ptr[k].speed_of_sound);
			const math::SimdDVec3 drag_i = raw.force_drag_cn + raw.force_drag_span, f_i = drag_i + raw.force_lift;
			f_raw_sum += f_i;
			tau_raw_sum += math::SimdDVec3::cross(raw.r_cp_world, f_i) + raw.torque_cm_static + raw.span_dir * (-raw.cmq_damp_coeff * math::SimdDVec3::dot(w_body, raw.span_dir));
			max_q_raw = std::max(max_q_raw, raw.q_dyn); flow_ptr[k] = raw.flow_dir_cn;
			rx_ptr[k] = CoupledAeroSurfaceReaction{math::SimdDVec3(surf.local_cp), f_i, raw.cl, raw.cd, raw.aoa_rad, raw.q_dyn};
			if (si < m_last_surface_loads.size()) m_last_surface_loads[si] = AeroSurfaceDiagnostics{f_i, raw.force_lift, drag_i, raw.cl, raw.cd, raw.aoa_rad, raw.q_dyn};
			++k;
		}
		const double surf_air_frac = (total_surf > 0u) ? std::clamp(static_cast<double>(exp_sum) / static_cast<double>(total_surf), 0.0, 1.0) : 1.0;
		const double body_air_frac = (slot < body_submerged.size()) ? std::clamp(1.0 - static_cast<double>(body_submerged[slot]), 0.0, 1.0) : surf_air_frac;
		if (k == 0u && body_air_frac <= 0.0) continue;

		math::SimdDVec3 eq_f = f_raw_sum, eq_tau = tau_raw_sum; float max_q = max_q_raw;
		if (k > 0u && (has_wind_shear || !is_explicit_step_passive(v_body - ref_wind, w_body, f_raw_sum, tau_raw_sum, eff_inertia_rot(rot, inertia_rots[slot]), inv_m, inv_i_f, dof, safe_dt, slot_has_bluff[slot] != 0u))) {
			const CoupledAeroBodyResult res = solve_coupled_aero_body_6dof(std::span<const CoupledAeroSurfaceInput>(in_ptr, k), rot, inertia_rots[slot], v_body, w_body, inv_m, inv_i_f, dof, safe_dt, std::span<CoupledAeroSurfaceReaction>(rx_ptr, k));
			eq_f = res.equiv_force_world; eq_tau = res.equiv_torque_world; max_q = res.max_q_dyn;
			for (uint32_t i = 0u; i < k; ++i) {
				if (const uint32_t si = idx_ptr[i]; si < m_last_surface_loads.size()) {
					const math::SimdDVec3 fi = rx_ptr[i].force_world, di = flow_ptr[i] * math::SimdDVec3::dot(fi, flow_ptr[i]);
					m_last_surface_loads[si] = AeroSurfaceDiagnostics{fi, fi - di, di, rx_ptr[i].cl, rx_ptr[i].cd, rx_ptr[i].aoa_rad, rx_ptr[i].q_dyn};
				}
			}
		}
		math::SimdDVec3 aero_f = slot_bluff_f[slot] * body_air_frac + eq_f, aero_tau = slot_bluff_tau[slot] * body_air_frac + eq_tau;
		const bool still_air = (ref_wind.length_sq() <= 1.0e-12);
		if (!has_wind_shear && (slot_has_bluff[slot] != 0u || (still_air && (l_damp < 1.0 || a_damp < 1.0)))) {
			const math::SimdDVec3 u0_m = mask_lin((still_air ? (v_body * l_damp) : (v_body - ref_wind)), dof);
			const math::SimdDVec3 w0_m = mask_ang(w_body * a_damp, dof);
			const math::SimdDVec3 dv = mask_lin(aero_f * (inv_m * safe_dt), dof);
			const math::DQuat q_i = eff_inertia_rot(rot, inertia_rots[slot]);
			const math::SimdDVec3 tl = q_i.inv_rotate(mask_ang(aero_tau, dof));
			const math::SimdDVec3 dw = mask_ang(q_i.rotate(math::SimdDVec3(tl.x() * inv_i_f.x(), tl.y() * inv_i_f.y(), tl.z() * inv_i_f.z())) * safe_dt, dof);
			const double a = math::SimdDVec3::dot(u0_m, aero_f) + math::SimdDVec3::dot(w0_m, aero_tau);
			const double b = (math::SimdDVec3::dot(dv, aero_f) + math::SimdDVec3::dot(dw, aero_tau)) / safe_dt;
			if (safe_dt * a + 0.5 * safe_dt * safe_dt * b > 0.0) {
				if (a < 0.0 && b > 1.0e-18) {
					const double s = std::clamp((-2.0 * a) / (safe_dt * b), 0.0, 1.0);
					aero_f *= s; aero_tau *= s;
					for (uint32_t i = 0u; i < k; ++i) {
						rx_ptr[i].force_world *= s;
						if (const uint32_t si = idx_ptr[i]; si < m_last_surface_loads.size()) {
							m_last_surface_loads[si].force_world *= s;
							m_last_surface_loads[si].lift_world *= s;
							m_last_surface_loads[si].drag_world *= s;
						}
					}
				} else {
					aero_f = eq_f; aero_tau = eq_tau;
				}
			}
		}
		if (const double eff_mag_k = slot_magnus_k[slot] * body_air_frac; eff_mag_k > 0.0 && inv_m > 0.0) {
			const math::SimdDVec3 v_post_aero = (v_body * l_damp - ref_wind) + mask_lin(aero_f * (inv_m * safe_dt), dof);
			aero_f += magnus_cayley_force(w_body, v_post_aero, eff_mag_k, inv_m, safe_dt);
		}
		if (emit_wake && k > 0u) {
			for (uint32_t i = 0u; i < k; ++i) {
				if (rx_ptr[i].force_world.length_sq() <= 0.0) continue;
				const float rad = std::max(std::sqrt(std::max(m_aero_surfaces[idx_ptr[i]].area, 0.0f)), min_wake_r);
				if (auto werr = out_wake_reactions->try_push_back(WakeReactionImpulse{positions[slot].translated(rot.rotate(rx_ptr[i].local_cp)), (rx_ptr[i].force_world * (-safe_dt)).to_vec3f(), static_cast<float>(rho_ptr[i]), rad}); werr != ErrorCode::Ok) return werr;
			}
		}
		const math::SimdDVec3 total_f = aero_f + slot_buoy_f[slot] * body_air_frac;
		if (total_f.length_sq() > 0.0 || aero_tau.length_sq() > 0.0) {
			if (auto err = out_wrenches.try_push_back(matter::FluidWrench{slot, 0.0f, std::max(max_q, slot_bluff_q[slot]), 0u, total_f, aero_tau}); err != ErrorCode::Ok) return err;
		}
	}
	return Result<void>::success();
}

} // namespace boil::fluid

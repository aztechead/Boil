// Boil Physics Engine — Layer 5D Stratified Atmosphere, Wind/Vorticity & Aerodynamics Engine
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L1_substrate/metal_runtime.hpp"
#include "L1_substrate/thermal_governor.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L3_matter/space_coord.hpp"

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>
#include <boil/units.hpp>

#include <cstddef>
#include <cstdint>

namespace boil::fluid {

/// Compact 8-byte FP16 cell matching Metal `half4` layout (64^3 = 2 MiB, SLC-resident).
struct alignas(8) AirWakeCell {
	_Float16 x = static_cast<_Float16>(0.0f);
	_Float16 y = static_cast<_Float16>(0.0f);
	_Float16 z = static_cast<_Float16>(0.0f);
	_Float16 w = static_cast<_Float16>(0.0f); // cached vorticity magnitude (1/s)
};
static_assert(sizeof(AirWakeCell) == 8u, "AirWakeCell must match Metal half4 size");
static_assert(alignof(AirWakeCell) == 8u, "AirWakeCell must match Metal half4 alignment");

/// Configuration for flat-world or planetary spherical stratified atmosphere plus 3D wake grid.
struct AtmosphereDesc {
	bool spherical = false;
	double sea_level_y = 0.0;
	matter::SpacePos planet_center = matter::SpacePos::origin();
	double planet_radius = units::kEarthRadiusMeters;

	double sea_level_density = units::kSeaLevelAirDensity;   // kg / m^3
	double scale_height = units::kEarthScaleHeight;           // m
	double vacuum_cutoff_altitude = 120'000.0;                // m -> exact 0.0 density in orbit
	double sea_level_pressure = 101'325.0;                    // Pa
	double gas_constant_r = 287.05;                           // J / (kg * K)
	double temperature_k = 288.15;                            // K
	double adiabatic_index = 1.4;                             // gamma for speed of sound

	math::SimdVec3 ambient_wind = math::SimdVec3::zero();     // m / s (world frame)
	float gust_strength = 0.0f;                               // m / s peak turbulent gust
	float gust_frequency = 0.35f;                             // Hz / spatial scale

	// Optional localized 3D wake/vorticity grid (world-space min corner = grid_origin).
	matter::SpacePos grid_origin = matter::SpacePos::origin();
	uint32_t grid_nx = 0u;
	uint32_t grid_ny = 0u;
	uint32_t grid_nz = 0u;
	float cell_size = 1.0f;                                   // m
	float vorticity_confinement = 1.5f;
	float wake_damping = 0.35f;                               // 1 / s
	float wake_viscosity = 0.05f;                             // m^2 / s
	float wake_max_speed = 120.0f;                            // m / s clamp
};

/// Local atmospheric state sampled at a world-space coordinate.
struct AirSample {
	double altitude = 0.0;                                    // m above sea level
	float density = 0.0f;                                     // kg / m^3 (0 in vacuum)
	float pressure = 0.0f;                                    // Pa (0 in vacuum)
	float speed_of_sound = 340.3f;                            // m / s (0 in vacuum)
	float temperature_k = 288.15f;                            // K (ISA sea level 288.15 K; 0 in vacuum)
	math::SimdVec3 wind_velocity = math::SimdVec3::zero();    // ambient + gust + local wake (m / s)
};

/// Lifting surface / wing / rotor blade / canopy primitive attached to a rigid body slot (AER).
struct AeroSurface {
	uint32_t body_slot = kInvalidIndex;
	math::SimdVec3 local_cp = math::SimdVec3::zero();         // center of pressure in body local frame (m)
	math::SimdVec3 local_normal = math::SimdVec3::unit_y();   // surface lift-up normal (local)
	math::SimdVec3 local_chord_axis = math::SimdVec3::unit_x(); // forward chord direction (local)
	float area = 1.0f;                                        // planform area (m^2)
	float cl_slope = units::kTwoPiF;                          // thin-airfoil slope dC_L / dalpha (1 / rad)
	float stall_angle_rad = units::deg_to_rad(15.0f);         // peak lift angle of attack (rad)
	float cd0 = 0.02f;                                        // zero-lift parasitic drag coefficient
	float aspect_ratio = 6.0f;                                // wing aspect ratio AR = b^2 / S
	float oswald_efficiency = 0.85f;                          // span efficiency e in (0, 1]
	float cd_flat_plate = 1.28f;                              // post-stall perpendicular drag coefficient
	float control_deflection_rad = 0.0f;                      // live aileron/elevator/rudder deflection (rad)
	float control_effectiveness = 0.6f;                       // effective zero-lift AoA shift per rad
	float cm0 = 0.0f;                                         // camber pitching moment coefficient
	float chord_len = 1.0f;                                   // reference chord length (m)
};
using AeroSurfaceDesc = AeroSurface;

/// Diagnostic snapshot of the 3D wake grid.
struct WakeGridStats {
	float max_speed = 0.0f;
	float max_vorticity = 0.0f;
	uint32_t nonfinite_count = 0u;
	uint64_t cell_count = 0u;
};

/// 3D stratified atmosphere, wind/vorticity advection (CPU or Metal 4 FP16), and aerodynamics solver.
/// Emits exclusive matter::FluidWrench entries without coupling to sibling L5 domains.
class BOIL_EXPORT AirSolver {
public:
	AirSolver() noexcept = default;
	~AirSolver() noexcept;

	AirSolver(const AirSolver &) = delete;
	AirSolver &operator=(const AirSolver &) = delete;
	AirSolver(AirSolver &&) = delete;
	AirSolver &operator=(AirSolver &&) = delete;

	/// Initializes atmosphere settings and optional 3D wake grid.
	/// If metal_runtime is provided and shader_path_or_null loads (or pipeline already exists),
	/// zero-copy UMA shared half4 buffers are allocated for native Metal 4 FP16 advection.
	[[nodiscard]] Result<void> init(
		const AtmosphereDesc &desc,
		gpu::MetalRuntime *metal_runtime = nullptr,
		const char *metallib_path = nullptr) noexcept;

	/// Releases wake buffers and detaches any GPU resources.
	void shutdown() noexcept;

	/// Updates atmospheric parameters (density, ambient wind, spherical center, wake tuning).
	/// Grid dimensions remain unchanged until re-initialized via init().
	void set_atmosphere(const AtmosphereDesc &desc) noexcept;
	[[nodiscard]] const AtmosphereDesc &atmosphere() const noexcept { return m_desc; }
	void set_ambient_wind(math::SimdVec3 wind) noexcept;
	void set_wake_grid_origin(const matter::SpacePos &origin) noexcept { m_desc.grid_origin = origin; }

	/// Default bluff-body drag coefficient (0.47 = standard smooth sphere) and rotational drag factor.
	void set_body_drag_coefficient(float cd) noexcept { m_default_drag_cd = (cd >= 0.0f) ? cd : 0.0f; }
	[[nodiscard]] float body_drag_coefficient() const noexcept { return m_default_drag_cd; }
	void set_body_angular_damping(float coeff) noexcept { m_angular_drag_coeff = (coeff >= 0.0f) ? coeff : 0.0f; }
	[[nodiscard]] float body_angular_damping() const noexcept { return m_angular_drag_coeff; }

	/// Registers or updates aerodynamic lifting surfaces attached to BodyStore slots.
	/// Passing body_slot == kInvalidIndex to set_aero_surface deactivates that surface cleanly.
	[[nodiscard]] Result<uint32_t> add_aero_surface(const AeroSurface &surface) noexcept;
	[[nodiscard]] Result<void> set_aero_surface(uint32_t index, const AeroSurface &surface) noexcept;
	bool set_aero_surface_deflection(uint32_t idx, float deflection_rad) noexcept;
	void deactivate_aero_surface(uint32_t index) noexcept;
	void clear_aero_surfaces() noexcept { m_aero_surfaces.clear(); }
	[[nodiscard]] std::size_t aero_surface_count() const noexcept { return m_aero_surfaces.size(); }
	[[nodiscard]] const core::AlignedBuffer<AeroSurface, 16> &aero_surfaces() const noexcept { return m_aero_surfaces; }

	/// Evaluates thin-airfoil lift (with smooth post-stall rollover) and induced+parasitic drag.
	static void evaluate_surface_coefficients(
		const AeroSurface &surface,
		float alpha_rad,
		float &out_cl,
		float &out_cd) noexcept;

	/// Samples stratified density, pressure, speed of sound, and wind+wake velocity at world_pos.
	[[nodiscard]] AirSample sample_air(const matter::SpacePos &world_pos) const noexcept;

	/// Injects localized rotor downwash or hull wake velocity impulse into the 3D wake grid.
	void inject_wake_impulse(
		const matter::SpacePos &world_pos,
		math::SimdVec3 delta_velocity,
		float radius_m) noexcept;

	/// Clears all wake grid velocities and vorticity magnitudes to zero.
	void clear_wake_grid() noexcept;

	/// Advances gust time and steps 3D wake advection/vorticity on Metal 4 GPU (gated by budget) or CPU fallback.
	[[nodiscard]] Result<void> step(
		double dt,
		const substrate::AdaptiveBudget &budget = substrate::AdaptiveBudget{},
		double *out_gpu_ms = nullptr) noexcept;

	/// Wakes sleeping Dynamic bodies when aggregate aerodynamic force exceeds `force_threshold_n`
	/// and resulting acceleration exceeds `min_accel_mps2` (default 0 for zero-g compatibility).
	uint32_t wake_bodies_in_wind(
		matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		float force_threshold_n = 1.0f,
		float min_accel_mps2 = 0.0f) const noexcept;

	/// Computes drag, rotational air damping, and AeroSurface wrenches for all active Dynamic bodies.
	/// Bodies in vacuum orbit (density == 0) emit zero wrenches.
	/// Aerodynamic drag is bounded to 0.85 * m * |v_rel| / dt to prevent explicit reversal/overflow.
	[[nodiscard]] Result<void> compute_body_wrenches(
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		core::AlignedBuffer<matter::FluidWrench, 16> &out_wrenches,
		float dt = 1.0f / 60.0f) const noexcept;

	/// Scans the active wake grid buffer for maximum speed, vorticity, and any non-finite values.
	[[nodiscard]] WakeGridStats wake_grid_stats() const noexcept;

	[[nodiscard]] bool has_wake_grid() const noexcept { return wake_cell_count() > 0u; }
	[[nodiscard]] uint64_t wake_cell_count() const noexcept {
		return static_cast<uint64_t>(m_desc.grid_nx) *
		       static_cast<uint64_t>(m_desc.grid_ny) *
		       static_cast<uint64_t>(m_desc.grid_nz);
	}
	[[nodiscard]] bool has_gpu_pipeline() const noexcept { return m_gpu_ready; }
	[[nodiscard]] bool using_gpu_path() const noexcept { return m_last_step_used_gpu; }
	[[nodiscard]] double simulation_time() const noexcept { return m_time_sec; }

private:
	[[nodiscard]] const AirWakeCell *active_wake_cells() const noexcept;
	[[nodiscard]] AirWakeCell *active_wake_cells_mut() noexcept;
	[[nodiscard]] AirWakeCell *scratch_wake_cells_mut() noexcept;
	[[nodiscard]] float active_cell_size() const noexcept;
	void resample_wake_grid(uint32_t nx, uint32_t ny, uint32_t nz) noexcept;
	[[nodiscard]] math::SimdVec3 sample_gust(const matter::SpacePos &world_pos) const noexcept;
	[[nodiscard]] math::SimdVec3 sample_wake_trilinear(const matter::SpacePos &world_pos) const noexcept;
	void step_wake_cpu(float dt) noexcept;
	[[nodiscard]] Result<void> step_wake_gpu(float dt, double *out_gpu_ms) noexcept;

	AtmosphereDesc m_desc{};
	uint32_t m_active_nx = 0u, m_active_ny = 0u, m_active_nz = 0u;
	double m_time_sec = 0.0;
	float m_default_drag_cd = 0.47f;
	float m_angular_drag_coeff = 0.15f;

	core::AlignedBuffer<AeroSurface, 16> m_aero_surfaces;
	core::AlignedBuffer<AirWakeCell, 64> m_cpu_vel[2];
	uint32_t m_active_buf = 0u;

	gpu::MetalRuntime *m_metal = nullptr;
	gpu::PipelineHandle m_pipeline{};
	gpu::BufferHandle m_gpu_vel[2]{};
	AirWakeCell *m_gpu_ptr[2]{nullptr, nullptr};
	bool m_gpu_ready = false;
	bool m_last_step_used_gpu = false;
};

} // namespace boil::fluid

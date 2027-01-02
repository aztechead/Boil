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
#include "L5_domains/fluid/air_wake_grid.hpp"
#include "L5_domains/fluid/fluid_surface.hpp"

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>
#include <boil/units.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::matter {
class GravityField;
} // namespace boil::matter

namespace boil::fluid {

/// Atmospheric density/pressure/temperature profile model.
enum class AtmosphereModel : uint8_t {
	LegacyExponential = 0,
	ExponentialIdealGas = 1,
	HydrostaticLapse = 2,
};

/// Configuration for flat-world or planetary spherical stratified atmosphere plus 3D wake grid.
struct AtmosphereDesc {
	bool spherical = false;
	double sea_level_y = 0.0;
	matter::SpacePos planet_center = matter::SpacePos::origin();
	double planet_radius = units::kEarthRadiusMeters;
	math::SimdDVec3 planet_velocity = math::SimdDVec3::zero();         // m / s (world frame)
	math::SimdDVec3 planet_angular_velocity = math::SimdDVec3::zero(); // rad / s (world frame)
	FrameHandle planet_frame = FrameHandle::invalid();                 // optional auto-synced ReferenceFrame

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

	// Extended Wave 1B-Air options (defaults preserve legacy behavior bit-for-bit).
	AtmosphereModel model = AtmosphereModel::LegacyExponential;
	double lapse_rate_k_per_m = 0.0065;
	double tropopause_altitude_m = 11000.0;
	double surface_gravity_m_s2 = units::kGravityEarth;
	bool enable_wake_pressure_projection = false;
	uint32_t wake_jacobi_iterations = 8u;
	bool enable_compressible_bluff_drag = false;
	bool enable_two_way_wake_reaction = false;
	bool enable_air_buoyancy = false;
	float default_magnus_coeff = 0.0f;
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
	float alpha0_rad = 0.0f;                                  // zero-lift AoA for cambered airfoils (rad)
	float cmq = 0.0f;                                         // pitch-rate damping coeff (<= 0 damps)
	bool cl_slope_is_section_2d = false;                      // true -> finite-AR lift-slope reduction
	uint32_t downwash_source_surface = kInvalidIndex;         // optional upstream wing surface index
	float downwash_factor = 0.5f;                             // epsilon = factor * 2 * cl_up / (pi * AR_up)
};
using AeroSurfaceDesc = AeroSurface;

/// Optional per-body aerodynamic parameters stored sparsely (zero cost when unused).
struct AirBodyParams {
	float fuselage_bluff_drag_scale = 0.0f; // > 0 adds scaled bluff drag alongside AeroSurfaces
	float magnus_coeff = 0.0f;              // Magnus coeff in C_M * rho * V * (omega x v_rel)
	float buoyancy_volume_m3 = 0.0f;        // > 0 applies Archimedes buoyancy -rho_air * V * g
	bool use_compressible_drag = false;     // opt-in compressible/rarefied bluff drag per body
};

/// Live per-surface aerodynamic load diagnostic snapshot.
struct AeroSurfaceDiagnostics {
	math::SimdDVec3 force_world = math::SimdDVec3::zero();
	math::SimdDVec3 lift_world = math::SimdDVec3::zero();
	math::SimdDVec3 drag_world = math::SimdDVec3::zero();
	float cl = 0.0f;
	float cd = 0.0f;
	float aoa_rad = 0.0f;
	float q_dyn = 0.0f;
};

/// Deferred Newton 3rd-law reaction impulse deposited into the wake grid after sampling.
struct WakeReactionImpulse {
	matter::SpacePos world_pos = matter::SpacePos::origin();
	math::SimdVec3 impulse_ns = math::SimdVec3::zero();
	float rho_kg_m3 = 0.0f;
	float radius_m = 1.0f;
};

/// 3D stratified atmosphere, delegated AirWakeGrid (CPU or Metal 4 FP16), and aerodynamics solver.
/// Emits exclusive matter::FluidWrench entries without coupling to sibling L5 domains.
class BOIL_EXPORT AirSolver {
public:
	AirSolver() noexcept = default;
	~AirSolver() noexcept;

	AirSolver(const AirSolver &) = delete;
	AirSolver &operator=(const AirSolver &) = delete;
	AirSolver(AirSolver &&) = delete;
	AirSolver &operator=(AirSolver &&) = delete;

	[[nodiscard]] Result<void> init(
		const AtmosphereDesc &desc,
		gpu::MetalRuntime *metal_runtime = nullptr,
		const char *metallib_path = nullptr) noexcept;
	void shutdown() noexcept;
	void reset() noexcept;

	void set_atmosphere(const AtmosphereDesc &desc) noexcept;
	[[nodiscard]] const AtmosphereDesc &atmosphere() const noexcept { return m_desc; }
	[[nodiscard]] const AtmosphereDesc &desc() const noexcept { return m_desc; }
	[[nodiscard]] Result<void> update_planetary(
		const matter::SpacePos &planet_center, double planet_radius, double sea_level_density,
		double scale_height, double vacuum_cutoff_m, math::SimdDVec3 planet_velocity,
		math::SimdDVec3 planet_angular_velocity) noexcept;
	void bind_frame(FrameHandle frame) noexcept { m_desc.planet_frame = frame; }
	void update_planet_kinematics(
		const matter::SpacePos &planet_center, math::SimdDVec3 planet_velocity,
		math::SimdDVec3 planet_angular_velocity) noexcept;
	void restore_desc_in_place(const AtmosphereDesc &d) noexcept;
	void set_ambient_wind(math::SimdVec3 wind) noexcept;
	void set_wake_grid_origin(const matter::SpacePos &origin) noexcept;
	[[nodiscard]] Result<void> reconfigure_wake(
		bool enable_pressure_projection,
		uint32_t jacobi_iters) noexcept;

	void set_body_drag_coefficient(float cd) noexcept { m_default_drag_cd = (cd >= 0.0f) ? cd : 0.0f; }
	[[nodiscard]] float body_drag_coefficient() const noexcept { return m_default_drag_cd; }
	void set_body_angular_damping(float coeff) noexcept { m_angular_drag_coeff = (coeff >= 0.0f) ? coeff : 0.0f; }
	[[nodiscard]] float body_angular_damping() const noexcept { return m_angular_drag_coeff; }

	struct AirBodyEntry {
		BodyHandle body{};
		AirBodyParams params{};
	};

	Result<void> set_body_air_params(BodyHandle body, const AirBodyParams &params) noexcept;
	void remove_body_air_params(BodyHandle body) noexcept;
	[[nodiscard]] const AirBodyParams *body_air_params(BodyHandle body) const noexcept;
	[[nodiscard]] std::span<const AirBodyEntry> body_air_params_entries() const noexcept { return m_body_air_params.span(); }
	void clear_body_air_params() noexcept { m_body_air_params.clear(); }

	[[nodiscard]] Result<uint32_t> add_aero_surface(const AeroSurface &surface) noexcept;
	[[nodiscard]] Result<void> set_aero_surface(uint32_t index, const AeroSurface &surface) noexcept;
	bool set_aero_surface_deflection(uint32_t idx, float deflection_rad) noexcept;
	void deactivate_aero_surface(uint32_t index) noexcept;
	void clear_aero_surfaces() noexcept;
	[[nodiscard]] std::size_t aero_surface_count() const noexcept { return m_aero_surfaces.size(); }
	[[nodiscard]] const core::AlignedBuffer<AeroSurface, 16> &aero_surfaces() const noexcept { return m_aero_surfaces; }
	[[nodiscard]] AeroSurfaceDiagnostics surface_diagnostics(uint32_t idx) const noexcept;
	[[nodiscard]] std::span<const AeroSurfaceDiagnostics> last_surface_loads() const noexcept { return m_last_surface_loads.span(); }

	static void evaluate_surface_coefficients(
		const AeroSurface &surface, float alpha_rad, float &out_cl, float &out_cd) noexcept;

	[[nodiscard]] AirSample sample_air(const matter::SpacePos &world_pos) const noexcept;

	void inject_wake_impulse(const matter::SpacePos &world_pos, math::SimdVec3 delta_velocity, float radius_m) noexcept;
	void inject_wake_momentum(const matter::SpacePos &world_pos, math::SimdVec3 impulse_ns, float rho_kg_m3, float radius_m) noexcept;
	void inject_wake_reactions(std::span<const WakeReactionImpulse> reactions) noexcept;
	void clear_wake_grid() noexcept;
	void measure_wake_divergence(float &out_pre_rms, float &out_post_rms) const noexcept;

	[[nodiscard]] Result<void> step(
		double dt,
		const substrate::AdaptiveBudget &budget = substrate::AdaptiveBudget{},
		double *out_gpu_ms = nullptr) noexcept;

	uint32_t wake_bodies_in_wind(
		matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		float force_threshold_n = 1.0f,
		float min_accel_mps2 = 0.0f,
		const matter::GravityField *gravity = nullptr) const noexcept;

	[[nodiscard]] Result<void> compute_body_wrenches(
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		core::AlignedBuffer<matter::FluidWrench, 16> &out_wrenches,
		float dt = 1.0f / 60.0f) const noexcept;

	[[nodiscard]] Result<void> compute_body_wrenches(
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		core::AlignedBuffer<matter::FluidWrench, 16> &out_wrenches,
		float dt,
		const matter::GravityField *gravity,
		std::span<const float> surface_exposures = {},
		std::span<const float> surface_ground_clearances = {},
		core::AlignedBuffer<WakeReactionImpulse, 16> *out_wake_reactions = nullptr,
		std::span<const float> body_submerged = {}) const noexcept;

	[[nodiscard]] WakeGridStats wake_grid_stats() const noexcept;
	[[nodiscard]] WakeGridStats last_stats() const noexcept { return m_wake.stats(); }

	[[nodiscard]] bool is_initialized() const noexcept { return m_initialized; }
	[[nodiscard]] bool has_wake_grid() const noexcept { return m_wake.has_grid(); }
	[[nodiscard]] uint64_t wake_cell_count() const noexcept { return m_wake.allocated_cell_count(); }
	[[nodiscard]] bool has_gpu_pipeline() const noexcept { return m_wake.has_gpu_pipeline(); }
	[[nodiscard]] bool gpu_ready() const noexcept { return m_wake.has_gpu_pipeline(); }
	[[nodiscard]] bool using_gpu_path() const noexcept { return m_wake.using_gpu_path(); }
	[[nodiscard]] double simulation_time() const noexcept { return m_time_sec; }
	void set_simulation_time(double t) noexcept { if (std::isfinite(t) && t >= 0.0) m_time_sec = t; }
	[[nodiscard]] const AirWakeGrid &wake_grid() const noexcept { return m_wake; }
	[[nodiscard]] AirWakeGrid &wake_grid_mut() noexcept { return m_wake; }

private:
	[[nodiscard]] math::SimdVec3 sample_gust(const matter::SpacePos &world_pos) const noexcept;
	[[nodiscard]] float evaluate_downwash_rad(
		uint32_t surf_idx,
		const matter::BodyStore &bodies,
		std::span<const float> surface_exposures,
		std::span<const float> surface_ground_clearances) const noexcept;

	AtmosphereDesc m_desc{};
	double m_time_sec = 0.0;
	float m_default_drag_cd = 0.47f;
	float m_angular_drag_coeff = 0.15f;
	bool m_initialized = false;

	AirWakeGrid m_wake{};
	gpu::MetalRuntime *m_metal = nullptr;
	core::AlignedBuffer<AeroSurface, 16> m_aero_surfaces;
	uint32_t m_active_surface_count = 0u;
	mutable core::AlignedBuffer<AeroSurfaceDiagnostics, 16> m_last_surface_loads;
	core::AlignedBuffer<AirBodyEntry, 16> m_body_air_params;
};

} // namespace boil::fluid

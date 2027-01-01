// Boil Physics Engine — Layer 5 Terzaghi Bearing Capacity, Plume Scour, LevelPad & Edit Log
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L3_matter/space_coord.hpp"
#include "L5_domains/terrain/deformable_terrain.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::terrain {

/// Reserved material tag marking sintered/hardened landing-pad cells immune to plume scour and rutting.
inline constexpr MaterialId kHardenedPadMaterialId = 0xFFFF'FF00u;

/// Geotechnical soil parameters for Terzaghi bearing capacity and Bekker compaction resistance.
struct SoilBearingParams {
	float cohesion_pa = 2000.0f;
	float friction_angle_rad = 0.56f;
	float bulk_density = 1650.0f;
	float mobilization_depth_m = 0.08f;
	float compaction_stiffness = 1.0f;
};

/// Exact Prandtl-Reissner / Vesic Terzaghi bearing-capacity factors.
struct TerzaghiFactors {
	double n_c = 0.0;
	double n_q = 0.0;
	double n_gamma = 0.0;
};

/// Closed-form soil bearing, sinkage, and Bekker compaction rolling resistance model.
class BOIL_EXPORT SoilBearingModel {
public:
	explicit SoilBearingModel(const SoilBearingParams &params = {}) noexcept : m_params(params) {}

	[[nodiscard]] const SoilBearingParams &params() const noexcept { return m_params; }
	void set_params(const SoilBearingParams &params) noexcept { m_params = params; }

	/// Computes exact bearing-capacity factors N_c, N_q, N_gamma for internal friction angle phi (rad).
	[[nodiscard]] static TerzaghiFactors terzaghi_factors(double friction_angle_rad) noexcept;

	/// Ultimate bearing pressure q_u(depth, width_b, gravity) in Pascals.
	[[nodiscard]] double ultimate_bearing_pressure(
		double depth_m,
		double width_b,
		double gravity_m_s2) const noexcept;

	/// Closed-form equilibrium sinkage (m) under vertical load_n on a width_b x length_l contact patch.
	[[nodiscard]] double equilibrium_sinkage(
		double load_n,
		double width_b,
		double length_l,
		double gravity_m_s2) const noexcept;

	/// Bekker compaction rolling resistance force (N) integrating pressure-sinkage work over [0, sinkage_m].
	[[nodiscard]] double compaction_resistance(
		double sinkage_m,
		double width_b,
		double gravity_m_s2) const noexcept;

private:
	SoilBearingParams m_params{};
};

/// Carves a bounded wheel rut (plus slight lateral displaced-soil berm) into a mutable HeightFieldGrid.
/// Returns true if any terrain tile was modified.
[[nodiscard]] BOIL_EXPORT bool carve_wheel_rut(
	geom::HeightFieldGrid &hf,
	const matter::SpacePos &terrain_origin,
	const matter::SpacePos &contact_world,
	float wheel_width,
	float sinkage_m,
	core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty = nullptr,
	TerrainHandle terrain_handle = TerrainHandle::invalid(),
	ShapeHandle shape_handle = ShapeHandle::invalid()) noexcept;

/// Diagnostic and excavation result from a directed rocket plume impingement evaluation.
struct PlumeScourResult {
	bool hit_terrain = false;
	bool hit_water = false;
	bool scoured = false;
	bool hit_hardened_pad = false;
	matter::SpacePos hit_world = matter::SpacePos::origin();
	math::SimdVec3 hit_normal = math::SimdVec3::unit_y();
	float standoff_distance_m = 0.0f;
	float submerged_depth_m = 0.0f;
	float impingement_pressure_pa = 0.0f;
	float wall_shear_stress_pa = 0.0f;
	float spray_flux_kg_s = 0.0f;
	double excavated_volume_m3 = 0.0;
	uint32_t dirty_tiles = 0u;
	uint64_t new_revision = 0u;
};

/// Evaluates directed rocket plume impingement against terrain and optional water surface,
/// checking water intercept before seabed, reporting spray flux, respecting hardened pad cells,
/// and optionally scouring erodible soil when shear stress exceeds threshold.
[[nodiscard]] BOIL_EXPORT PlumeScourResult evaluate_plume_scour(
	const matter::SpacePos &nozzle_world,
	math::SimdVec3 plume_dir_unit,
	float thrust_n,
	float nozzle_exit_radius,
	geom::HeightFieldGrid &hf,
	const matter::SpacePos &terrain_origin,
	bool has_water,
	float water_surface_y,
	float dt,
	bool carve_terrain,
	core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty = nullptr,
	TerrainHandle terrain_handle = TerrainHandle::invalid(),
	ShapeHandle shape_handle = ShapeHandle::invalid()) noexcept;

/// Read-only overload when inspecting plume impingement against a const HeightFieldGrid (never carves).
[[nodiscard]] BOIL_EXPORT PlumeScourResult evaluate_plume_scour(
	const matter::SpacePos &nozzle_world,
	math::SimdVec3 plume_dir_unit,
	float thrust_n,
	float nozzle_exit_radius,
	const geom::HeightFieldGrid &hf,
	const matter::SpacePos &terrain_origin,
	bool has_water,
	float water_surface_y,
	float dt,
	bool carve_terrain,
	core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty = nullptr,
	TerrainHandle terrain_handle = TerrainHandle::invalid(),
	ShapeHandle shape_handle = ShapeHandle::invalid()) noexcept;

/// Summary returned by site LevelPad grading.
struct LevelPadResult {
	bool modified = false;
	uint32_t graded_samples = 0u;
	uint32_t hardened_cells = 0u;
	uint32_t dirty_tiles = 0u;
	uint64_t new_revision = 0u;
};

/// Grades a circular flat landing pad at `target_height_m` with smoothstep outer skirt blending
/// and optionally sinters/hardens interior cells against rocket plume scour and wheel rutting.
[[nodiscard]] BOIL_EXPORT LevelPadResult apply_level_pad(
	geom::HeightFieldGrid &hf,
	const matter::SpacePos &terrain_origin,
	const matter::SpacePos &center_world,
	float radius_m,
	float blend_width_m,
	float target_height_m,
	bool harden_pad,
	core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty = nullptr,
	TerrainHandle terrain_handle = TerrainHandle::invalid(),
	ShapeHandle shape_handle = ShapeHandle::invalid()) noexcept;

enum class TerrainEditKind : uint8_t {
	Crater = 1,
	LevelPad = 2,
	Rut = 3,
	PlumeScour = 4,
};

/// Compact deterministic edit record stored in `TerrainEditLog`.
struct TerrainEditRecord {
	TerrainEditKind kind = TerrainEditKind::Crater;
	uint8_t flags = 0u; // bit 0: harden_pad (LevelPad) or has_water (PlumeScour)
	uint16_t reserved = 0u;
	uint32_t material_id = kDefaultMaterialId;
	matter::SpacePos pos = matter::SpacePos::origin();
	math::SimdVec3 dir_or_normal = math::SimdVec3::unit_y();
	float param0 = 0.0f; // Crater: normal_impulse | LevelPad: radius_m      | Rut: wheel_width | PlumeScour: thrust_n
	float param1 = 0.0f; // Crater: kinetic_energy | LevelPad: blend_width_m | Rut: sinkage_m   | PlumeScour: nozzle_exit_radius
	float param2 = 0.0f; // Crater: footprint_rad  | LevelPad: target_h_m    | Rut: 0           | PlumeScour: dt
	float param3 = 0.0f; // PlumeScour: water_surface_y

	[[nodiscard]] static TerrainEditRecord make_crater(
		const matter::ImpactEvent &ev) noexcept;
	[[nodiscard]] static TerrainEditRecord make_level_pad(
		const matter::SpacePos &center_world,
		float radius_m,
		float blend_width_m,
		float target_height_m,
		bool harden_pad) noexcept;
	[[nodiscard]] static TerrainEditRecord make_rut(
		const matter::SpacePos &contact_world,
		float wheel_width,
		float sinkage_m) noexcept;
	[[nodiscard]] static TerrainEditRecord make_plume_scour(
		const matter::SpacePos &nozzle_world,
		math::SimdVec3 plume_dir_unit,
		float thrust_n,
		float nozzle_exit_radius,
		bool has_water,
		float water_surface_y,
		float dt) noexcept;
};

/// Append-only deterministic terrain edit log supporting binary serialization and bit-exact replay.
class BOIL_EXPORT TerrainEditLog {
public:
	TerrainEditLog() noexcept = default;

	void clear() noexcept { m_records.clear(); }
	[[nodiscard]] std::size_t size() const noexcept { return m_records.size(); }
	[[nodiscard]] bool empty() const noexcept { return m_records.empty(); }
	[[nodiscard]] std::span<const TerrainEditRecord> records() const noexcept { return m_records.span(); }

	[[nodiscard]] bool append(const TerrainEditRecord &record) noexcept;
	[[nodiscard]] bool record_crater(const matter::ImpactEvent &ev) noexcept;
	[[nodiscard]] bool record_level_pad(
		const matter::SpacePos &center_world,
		float radius_m,
		float blend_width_m,
		float target_height_m,
		bool harden_pad) noexcept;
	[[nodiscard]] bool record_rut(
		const matter::SpacePos &contact_world,
		float wheel_width,
		float sinkage_m) noexcept;
	[[nodiscard]] bool record_plume_scour(
		const matter::SpacePos &nozzle_world,
		math::SimdVec3 plume_dir_unit,
		float thrust_n,
		float nozzle_exit_radius,
		bool has_water,
		float water_surface_y,
		float dt) noexcept;

	/// Encodes header, exact IEEE-754 little-endian record payload, and FNV-1a checksum.
	[[nodiscard]] bool serialize(core::AlignedBuffer<uint8_t> &out) const noexcept;

	/// Validates magic, version, byte length, checksum, and record validity; replaces log atomically.
	[[nodiscard]] bool deserialize(std::span<const uint8_t> bytes) noexcept;

	/// Replays all recorded edits sequentially against `hf` and `terrain` relative to `origin`.
	/// Returns the number of records replayed.
	size_t replay(
		geom::HeightFieldGrid &hf,
		DeformableTerrain &terrain,
		const matter::SpacePos &origin,
		core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty = nullptr) const noexcept;

private:
	core::AlignedBuffer<TerrainEditRecord, 16> m_records;
};

} // namespace boil::terrain

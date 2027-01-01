// Boil Physics Engine — Layer 5 Impact-Driven Deformable Terrain (One Spatial Truth)
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/types.hpp>

#include "L0_core/soa_buffer.hpp"
#include "L0_core/telemetry.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L2_geometry/sdf_volume.hpp"
#include "L3_matter/exchange_buffers.hpp"
#include "L3_matter/material_table.hpp"
#include "L3_matter/space_coord.hpp"
#include "L5_domains/terrain/terrain_ablation.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::terrain {

/// Tuning parameters governing impact-driven cratering and local talus relaxation.
struct CraterParams {
	float energy_threshold_j = 50.0f;
	float radius_scale = 0.25f;
	float depth_ratio = 0.35f;
	float rim_outer_factor = 1.45f;
	float max_crater_radius = 25.0f;
	float max_crater_depth = 8.0f;
	uint32_t talus_relax_iters = 3u;
};

/// Result metadata returned by a single impact cratering operation.
struct CraterResult {
	bool deformed = false;
	float radius = 0.0f;
	float depth = 0.0f;
	double excavated_volume = 0.0;
	double rim_deposited_volume = 0.0;
	uint32_t dirty_tiles = 0u;
	uint64_t new_revision = 0u;
};

/// Result metadata returned by volumetric SDF carving operations.
struct SdfCarveResult {
	bool carved = false;
	double excavated_volume = 0.0;
	uint64_t new_revision = 0u;
};

/// Impact-driven deformable terrain engine enforcing One Spatial Truth (VOL-11).
///
/// Directly mutates the bound `geom::HeightFieldGrid` (and optional `geom::SdfVolume` for
/// volumetric caves/tunnels), performs volume-conserving parabolic excavation + C1 ejecta rim
/// deposition + local angle-of-repose talus relaxation, refits only dirty tiles atomically,
/// and emits `matter::DirtyTerrainRegion` notifications for downstream broadphase sync.
class DeformableTerrain {
public:
	DeformableTerrain() noexcept = default;

	DeformableTerrain(
		geom::HeightFieldGrid &heightfield,
		const matter::MaterialTable &materials,
		matter::SpacePos terrain_origin = matter::SpacePos::origin(),
		geom::SdfVolume *sdf = nullptr,
		CraterParams params = {},
		TerrainHandle terrain_handle = TerrainHandle::invalid(),
		ShapeHandle shape_handle = ShapeHandle::invalid()) noexcept;

	DeformableTerrain(const DeformableTerrain &) = delete;
	DeformableTerrain &operator=(const DeformableTerrain &) = delete;
	DeformableTerrain(DeformableTerrain &&) noexcept = default;
	DeformableTerrain &operator=(DeformableTerrain &&) noexcept = default;

	void bind(
		geom::HeightFieldGrid &heightfield,
		const matter::MaterialTable &materials,
		matter::SpacePos terrain_origin = matter::SpacePos::origin(),
		geom::SdfVolume *sdf = nullptr,
		CraterParams params = {},
		TerrainHandle terrain_handle = TerrainHandle::invalid(),
		ShapeHandle shape_handle = ShapeHandle::invalid()) noexcept;

	void attach_sdf(geom::SdfVolume *sdf) noexcept { m_sdf = sdf; }
	void set_handles(TerrainHandle terrain_handle, ShapeHandle shape_handle) noexcept {
		m_terrain_handle = terrain_handle;
		m_shape_handle = shape_handle;
	}
	void set_params(const CraterParams &params) noexcept { m_params = params; }
	void set_terrain_origin(matter::SpacePos origin) noexcept { m_terrain_origin = origin; }
	void set_telemetry(core::StepTelemetryRecorder *telemetry) noexcept { m_telemetry = telemetry; }
	void set_auto_ablation(bool enabled, const AblationConfig &cfg = AblationConfig{}) noexcept {
		m_auto_ablation = enabled;
		m_ablation_cfg = cfg;
	}

	/// Applies a single impact event to the bound heightfield. Sub-threshold impacts leave
	/// terrain untouched (`deformed == false`, 0 dirty tiles, revision unchanged).
	[[nodiscard]] CraterResult apply_impact(
		const matter::ImpactEvent &event,
		core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty_regions = nullptr,
		bool bypass_threshold = false) noexcept;

	/// Processes a batch of impact events sequentially in input order (deterministic).
	/// Returns the number of impacts that deformed the terrain.
	size_t process_impacts(
		std::span<const matter::ImpactEvent> events,
		core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty_regions = nullptr,
		core::AlignedBuffer<CraterResult> *out_results = nullptr) noexcept;

	/// Evaluates opt-in kinetic impact ablation and crust peel-off ejecta.
	/// Returns an empty `AblationResult{}` immediately when auto-ablation is disabled.
	[[nodiscard]] AblationResult evaluate_impact_ablation(
		const matter::SpacePos &world_pos,
		const math::SimdDVec3 &surface_normal,
		const math::SimdDVec3 &impactor_vel,
		double impactor_mass_kg,
		double impactor_radius_m,
		MaterialId mat_id,
		uint64_t seed,
		std::span<matter::EjectaSpawn> out_ejecta) const noexcept;

	/// Performs volume-conserving 8-neighbor angle-of-repose talus relaxation on the inclusive
	/// sample patch `[gx_min, gx_max] x [gy_min, gy_max]` and commits dirty tiles atomically.
	/// Returns the number of refitted dirty tiles.
	size_t relax_talus_patch(
		int32_t gx_min,
		int32_t gx_max,
		int32_t gy_min,
		int32_t gy_max,
		float max_slope,
		uint32_t iterations,
		core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty_regions = nullptr) noexcept;

	/// Carves a capsule tunnel into the attached `SdfVolume` (VOL-03, VOL-07).
	/// Coordinates are in the SDF volume's frame.
	[[nodiscard]] SdfCarveResult carve_tunnel_sdf(
		math::SimdVec3 a,
		math::SimdVec3 b,
		float radius) noexcept;

	/// World-space overload converting interstellar `SpacePos` relative to `terrain_origin`.
	[[nodiscard]] SdfCarveResult carve_tunnel_sdf_world(
		const matter::SpacePos &a,
		const matter::SpacePos &b,
		float radius) noexcept;

	/// Carves a spherical crater/cavern into the attached `SdfVolume` (VOL-03, VOL-07).
	/// Coordinates are in the SDF volume's frame.
	[[nodiscard]] SdfCarveResult carve_crater_sdf(
		math::SimdVec3 center,
		float radius) noexcept;

	/// World-space overload converting interstellar `SpacePos` relative to `terrain_origin`.
	[[nodiscard]] SdfCarveResult carve_crater_sdf_world(
		const matter::SpacePos &center,
		float radius) noexcept;

	[[nodiscard]] bool is_bound() const noexcept { return m_heightfield != nullptr && m_materials != nullptr; }
	[[nodiscard]] const CraterParams &params() const noexcept { return m_params; }
	[[nodiscard]] bool auto_ablation_enabled() const noexcept { return m_auto_ablation; }
	[[nodiscard]] const AblationConfig &ablation_config() const noexcept { return m_ablation_cfg; }
	[[nodiscard]] matter::SpacePos terrain_origin() const noexcept { return m_terrain_origin; }
	[[nodiscard]] TerrainHandle terrain_handle() const noexcept { return m_terrain_handle; }
	[[nodiscard]] ShapeHandle shape_handle() const noexcept { return m_shape_handle; }
	[[nodiscard]] geom::HeightFieldGrid *heightfield() const noexcept { return m_heightfield; }
	[[nodiscard]] geom::SdfVolume *sdf() const noexcept { return m_sdf; }
	[[nodiscard]] uint64_t heightfield_revision() const noexcept {
		return (m_heightfield != nullptr) ? m_heightfield->revision() : 0u;
	}
	[[nodiscard]] uint64_t sdf_revision() const noexcept {
		return (m_sdf != nullptr) ? m_sdf->revision() : 0u;
	}

private:
	[[nodiscard]] bool prepare_patch_buffers(uint32_t patch_w, uint32_t patch_h) noexcept;
	void load_patch(int32_t gx0, int32_t gy0, uint32_t patch_w, uint32_t patch_h) noexcept;
	void relax_patch_buffer(
		uint32_t patch_w,
		uint32_t patch_h,
		double scale_x,
		double scale_y,
		double scale_z,
		double max_slope,
		uint32_t iterations) noexcept;
	uint32_t commit_patch(
		int32_t gx0,
		int32_t gy0,
		uint32_t patch_w,
		uint32_t patch_h,
		core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty_regions,
		uint64_t &out_revision) noexcept;
	void emit_dirty_regions(
		uint64_t revision,
		core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty_regions) const noexcept;

	geom::HeightFieldGrid *m_heightfield = nullptr;
	const matter::MaterialTable *m_materials = nullptr;
	geom::SdfVolume *m_sdf = nullptr;
	matter::SpacePos m_terrain_origin = matter::SpacePos::origin();
	CraterParams m_params{};
	TerrainHandle m_terrain_handle = TerrainHandle::invalid();
	ShapeHandle m_shape_handle = ShapeHandle::invalid();
	core::StepTelemetryRecorder *m_telemetry = nullptr;
	bool m_auto_ablation = false;
	AblationConfig m_ablation_cfg{};

	// Reusable per-instance scratch buffers (zero steady-state heap allocations).
	core::AlignedBuffer<double> m_patch_heights;
	core::AlignedBuffer<double> m_patch_orig_heights;
	core::AlignedBuffer<double> m_patch_weights;
	core::AlignedBuffer<double> m_patch_rim_shape;
	core::AlignedBuffer<double> m_patch_flux;
	core::AlignedBuffer<uint8_t> m_patch_flags;
	core::AlignedBuffer<geom::TileCoord> m_dirty_tile_scratch;
};

} // namespace boil::terrain

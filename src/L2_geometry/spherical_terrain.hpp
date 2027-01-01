// Boil Physics Engine — Layer 2 Curved/Spherical Cube-Mapped Planetary Terrain
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"

#include <atomic>
#include <cstdint>

namespace boil::geom {

struct SphericalTerrainConfig {
	double base_radius_m = 600000.0; // Works from 50 m asteroids up to 6.371e6 m Earth+
	uint32_t face_resolution = 64u;  // Vertices per edge per cube face (6 faces total)
	float max_relief_m = 10000.0f;   // Advisory relief envelope (bounds tracked dynamically)
};

struct SphericalCraterResult {
	double crater_radius_m = 0.0;
	double crater_depth_m = 0.0;
	double excavated_volume_m3 = 0.0;
	uint32_t modified_vertices = 0u;
	uint64_t revision = 0u;
};

struct SphericalRayHit {
	bool hit = false;
	double distance = 0.0;
	math::SimdDVec3 point = math::SimdDVec3::zero();
	math::SimdDVec3 normal = math::SimdDVec3::unit_y();
};

struct SphericalContact {
	bool hit = false;
	double penetration = 0.0;
	math::SimdDVec3 point = math::SimdDVec3::zero();
	math::SimdDVec3 normal = math::SimdDVec3::unit_y();
};

/// Curved planetary terrain stored as 6 equiangular cube-sphere elevation faces (`+X,-X,+Y,-Y,+Z,-Z`).
///
/// Elevations are stored in meters relative to `base_radius_m` (preserving millimeter precision
/// even on Earth-radius bodies). Equiangular `tan`/`atan` projection keeps solid-angle texel area
/// within a ~1.41x ratio across every face, and all 6 faces evaluate shared seam vertices at
/// identical 3D unit directions for crack-free continuity.
class SphericalHeightField {
public:
	static constexpr uint32_t kFaceCount = 6u;
	static constexpr uint32_t kMinFaceResolution = 2u;
	static constexpr uint32_t kMaxFaceResolution = 1024u;

	SphericalHeightField() noexcept = default;
	~SphericalHeightField() noexcept = default;

	SphericalHeightField(const SphericalHeightField &) = delete;
	SphericalHeightField &operator=(const SphericalHeightField &) = delete;

	SphericalHeightField(SphericalHeightField &&other) noexcept;
	SphericalHeightField &operator=(SphericalHeightField &&other) noexcept;

	/// Allocates and zeroes all 6 cube faces and initializes radial bounds to `base_radius_m`.
	[[nodiscard]] Result<void> init(const SphericalTerrainConfig &cfg) noexcept;

	/// Releases owned buffers and resets state to uninitialized.
	void release() noexcept;

	/// Maps a direction vector to owning cube face `[0..5]` (`+X,-X,+Y,-Y,+Z,-Z`) and equiangular `[0,1]^2` UV.
	static void dir_to_face_uv(math::SimdDVec3 unit_dir, uint32_t &out_face, double &out_u, double &out_v) noexcept;

	/// Maps cube face `[0..5]` and equiangular `[0,1]^2` UV to a normalized outward unit direction.
	[[nodiscard]] static math::SimdDVec3 face_uv_to_dir(uint32_t face, double u, double v) noexcept;

	/// Evaluates `fn(unit_dir, user)` at every vertex of all 6 faces and updates min/max radius bounds.
	void set_elevation_fn(float (*fn)(math::SimdDVec3 unit_dir, void *user), void *user) noexcept;

	/// Smooth bilinear elevation sample in meters relative to `base_radius_m`.
	[[nodiscard]] double sample_elevation(math::SimdDVec3 unit_dir) const noexcept;

	/// Radial surface distance from planet center in meters.
	[[nodiscard]] double sample_radius(math::SimdDVec3 unit_dir) const noexcept {
		return m_config.base_radius_m + sample_elevation(unit_dir);
	}

	/// Finite-difference outward unit surface normal on the curved sphere.
	[[nodiscard]] math::SimdDVec3 sample_normal(math::SimdDVec3 unit_dir) const noexcept;

	/// Analytic outer bounding-sphere entry + sphere-marching + bisection refinement (`< 1e-3 m` accuracy).
	[[nodiscard]] SphericalRayHit ray_cast(
		math::SimdDVec3 origin_rel_center,
		math::SimdDVec3 unit_dir,
		double max_dist) const noexcept;

	/// Curved-surface contact test against a sphere specified relative to the planet center.
	[[nodiscard]] SphericalContact collide_sphere(
		math::SimdDVec3 center_rel_planet,
		double sphere_radius) const noexcept;

	/// Carves a parabolic impact bowl (`r <= R`) and raised C1 ejecta rim (`R..outer_R`) across all
	/// intersecting cube faces with exact solid-angle-weighted volume conservation.
	/// When `ablated_fraction > 0`, rim uplift balances `excavated_volume * (1 - ablated_fraction)`.
	/// `rim_ratio <= 0` disables rim deposition; default `0.25` spans `R..1.35R`.
	[[nodiscard]] SphericalCraterResult carve_crater(
		math::SimdDVec3 impact_unit_dir,
		double radius_m,
		double depth_m,
		double rim_ratio = 0.25,
		double ablated_fraction = 0.0) noexcept;

	// ---- Inspection ----

	[[nodiscard]] bool is_initialized() const noexcept { return m_config.face_resolution >= kMinFaceResolution; }
	[[nodiscard]] const SphericalTerrainConfig &config() const noexcept { return m_config; }
	[[nodiscard]] uint32_t face_resolution() const noexcept { return m_config.face_resolution; }
	[[nodiscard]] double base_radius_m() const noexcept { return m_config.base_radius_m; }
	[[nodiscard]] double min_radius_m() const noexcept { return m_min_radius_m; }
	[[nodiscard]] double max_radius_m() const noexcept { return m_max_radius_m; }
	[[nodiscard]] uint64_t revision() const noexcept { return m_revision.load(std::memory_order_acquire); }
	[[nodiscard]] float face_vertex_elevation(uint32_t face, uint32_t ix, uint32_t iy) const noexcept;
	[[nodiscard]] size_t sample_count() const noexcept { return m_elevations.size(); }
	[[nodiscard]] const float *elevations_data() const noexcept { return m_elevations.data(); }
	[[nodiscard]] float *elevations_data_mut() noexcept { return m_elevations.data(); }
	void finish_elevation_restore(uint64_t revision) noexcept {
		recompute_radius_bounds();
		m_revision.store(revision, std::memory_order_release);
	}

private:
	struct PendingVertex {
		uint32_t index = 0u;
		double shape = 0.0;
		double h_orig = 0.0;
		double d_omega = 0.0;
	};

	[[nodiscard]] BOIL_FORCE_INLINE size_t face_stride() const noexcept {
		return static_cast<size_t>(m_config.face_resolution) * static_cast<size_t>(m_config.face_resolution);
	}
	[[nodiscard]] BOIL_FORCE_INLINE size_t vertex_index(uint32_t face, uint32_t ix, uint32_t iy) const noexcept {
		const size_t res = static_cast<size_t>(m_config.face_resolution);
		return static_cast<size_t>(face) * res * res + static_cast<size_t>(iy) * res + static_cast<size_t>(ix);
	}
	[[nodiscard]] double sample_radial_sdf(math::SimdDVec3 pos_rel_center) const noexcept;
	void recompute_radius_bounds() noexcept;

	SphericalTerrainConfig m_config{};
	core::AlignedBuffer<float> m_elevations;
	double m_min_radius_m = 0.0;
	double m_max_radius_m = 0.0;
	std::atomic<uint64_t> m_revision{0u};
};

} // namespace boil::geom

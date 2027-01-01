// Boil Physics Engine — Layer 5 Impact-Driven Deformable Terrain (One Spatial Truth)
// SPDX-License-Identifier: MIT

#include "L5_domains/terrain/deformable_terrain.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace boil::terrain {

namespace {

constexpr float kMaxReposeRad = 1.48f; // ~84.8 deg; prevents tan() singularity near pi/2
constexpr float kMinYieldPa = 1.0f;
constexpr double kWeightEps = 1.0e-18;

constexpr uint8_t kFlagValid = 1u << 0u;
constexpr uint8_t kFlagBowl = 1u << 1u;
constexpr uint8_t kFlagRim = 1u << 2u;

struct NeighborOffset {
	int32_t dx;
	int32_t dy;
	bool is_diag;
};

constexpr NeighborOffset kNeighbors[8] = {
	{-1, 0, false}, {1, 0, false}, {0, -1, false}, {0, 1, false},
	{-1, -1, true}, {1, -1, true}, {-1, 1, true}, {1, 1, true},
};

[[nodiscard]] bool is_valid_cell(const geom::HeightFieldGrid &hf, int32_t cx, int32_t cy) noexcept {
	if (cx < 0 || cy < 0 ||
	    cx >= static_cast<int32_t>(hf.width() - 1u) ||
	    cy >= static_cast<int32_t>(hf.height() - 1u)) {
		return false;
	}
	return !hf.is_hole_cell(static_cast<uint32_t>(cx), static_cast<uint32_t>(cy));
}

/// Exact volume weight matching `HeightFieldGrid::total_volume_above(base_y)`:
/// Each non-hole triangle incident on vertex `(gx, gy)` contributes `(sx * sz) / 6` m^2
/// per unit of world-Y displacement.
[[nodiscard]] double vertex_volume_weight(
	const geom::HeightFieldGrid &hf, int32_t gx, int32_t gy, double cell_area_over_6) noexcept {
	if (hf.is_hole_sample(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy))) return 0.0;
	uint32_t tri_hits = 0u;
	if (is_valid_cell(hf, gx, gy)) tri_hits += 2u;         // tri0 + tri1 touch (0,0)
	if (is_valid_cell(hf, gx - 1, gy)) tri_hits += 1u;     // tri1 touches (1,0)
	if (is_valid_cell(hf, gx, gy - 1)) tri_hits += 1u;     // tri0 touches (0,1)
	if (is_valid_cell(hf, gx - 1, gy - 1)) tri_hits += 2u; // tri0 + tri1 touch (1,1)
	return static_cast<double>(tri_hits) * cell_area_over_6;
}

/// Smooth C1 compact bump on `u in [0, 1]`, peaking at 1.0 when `u = 0.5`.
[[nodiscard]] BOIL_FORCE_INLINE double rim_bump_c1(double u) noexcept {
	const double s = u * (1.0 - u);
	return 16.0 * s * s;
}

[[nodiscard]] BOIL_FORCE_INLINE double quantize_f32(double v) noexcept {
	return static_cast<double>(static_cast<float>(v));
}

[[nodiscard]] bool is_finite_params(const CraterParams &p) noexcept {
	return std::isfinite(p.energy_threshold_j) && std::isfinite(p.radius_scale) &&
	       std::isfinite(p.depth_ratio) && std::isfinite(p.rim_outer_factor) &&
	       std::isfinite(p.max_crater_radius) && std::isfinite(p.max_crater_depth) &&
	       p.max_crater_radius > 0.0f && p.max_crater_depth > 0.0f &&
	       p.radius_scale >= 0.0f && p.depth_ratio > 0.0f;
}

class TerrainPhaseTimer {
public:
	explicit TerrainPhaseTimer(core::StepTelemetryRecorder *recorder) noexcept
		: m_recorder(recorder)
		, m_start_ns(recorder != nullptr ? core::now_ns() : 0u) {}

	~TerrainPhaseTimer() noexcept {
		if (m_recorder != nullptr) {
			const uint64_t end_ns = core::now_ns();
			const uint64_t delta_ns = (end_ns >= m_start_ns) ? (end_ns - m_start_ns) : 0u;
			m_recorder->add_phase_ns(core::StepPhase::Terrain, delta_ns);
		}
	}

	TerrainPhaseTimer(const TerrainPhaseTimer &) = delete;
	TerrainPhaseTimer &operator=(const TerrainPhaseTimer &) = delete;

private:
	core::StepTelemetryRecorder *m_recorder = nullptr;
	uint64_t m_start_ns = 0u;
};

} // namespace

DeformableTerrain::DeformableTerrain(
	geom::HeightFieldGrid &heightfield,
	const matter::MaterialTable &materials,
	matter::SpacePos terrain_origin,
	geom::SdfVolume *sdf,
	CraterParams params,
	TerrainHandle terrain_handle,
	ShapeHandle shape_handle) noexcept {
	bind(heightfield, materials, terrain_origin, sdf, params, terrain_handle, shape_handle);
}

void DeformableTerrain::bind(
	geom::HeightFieldGrid &heightfield,
	const matter::MaterialTable &materials,
	matter::SpacePos terrain_origin,
	geom::SdfVolume *sdf,
	CraterParams params,
	TerrainHandle terrain_handle,
	ShapeHandle shape_handle) noexcept {
	m_heightfield = &heightfield;
	m_materials = &materials;
	m_terrain_origin = terrain_origin;
	m_sdf = sdf;
	m_params = params;
	m_terrain_handle = terrain_handle;
	m_shape_handle = shape_handle;
}

bool DeformableTerrain::prepare_patch_buffers(uint32_t patch_w, uint32_t patch_h) noexcept {
	const size_t n = static_cast<size_t>(patch_w) * static_cast<size_t>(patch_h);
	return m_patch_heights.try_resize(n) == ErrorCode::Ok &&
	       m_patch_orig_heights.try_resize(n) == ErrorCode::Ok &&
	       m_patch_weights.try_resize(n) == ErrorCode::Ok &&
	       m_patch_rim_shape.try_resize(n) == ErrorCode::Ok &&
	       m_patch_flux.try_resize(n) == ErrorCode::Ok &&
	       m_patch_flags.try_resize(n) == ErrorCode::Ok;
}

void DeformableTerrain::load_patch(int32_t gx0, int32_t gy0, uint32_t patch_w, uint32_t patch_h) noexcept {
	const geom::HeightFieldGrid &hf = *m_heightfield;
	const math::SimdVec3 scale = hf.cell_scale();
	const double cell_area_over_6 = (static_cast<double>(scale.x()) * static_cast<double>(scale.z())) / 6.0;

	for (uint32_t py = 0u; py < patch_h; ++py) {
		const int32_t gy = gy0 + static_cast<int32_t>(py);
		const size_t row = static_cast<size_t>(py) * patch_w;
		for (uint32_t px = 0u; px < patch_w; ++px) {
			const int32_t gx = gx0 + static_cast<int32_t>(px);
			const size_t idx = row + px;
			const float h_f = hf.height_at(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy));
			const double w = std::isfinite(h_f) ? vertex_volume_weight(hf, gx, gy, cell_area_over_6) : 0.0;
			const bool valid = std::isfinite(h_f) && (w > kWeightEps);
			m_patch_heights[idx] = static_cast<double>(h_f);
			m_patch_orig_heights[idx] = static_cast<double>(h_f);
			m_patch_weights[idx] = w;
			m_patch_rim_shape[idx] = 0.0;
			m_patch_flux[idx] = 0.0;
			m_patch_flags[idx] = valid ? kFlagValid : 0u;
		}
	}
}

void DeformableTerrain::relax_patch_buffer(
	uint32_t patch_w,
	uint32_t patch_h,
	double scale_x,
	double scale_y,
	double scale_z,
	double max_slope,
	uint32_t iterations) noexcept {
	if (iterations == 0u || patch_w < 2u || patch_h < 2u || scale_y <= 0.0 || max_slope < 0.0) {
		return;
	}

	const size_t count = static_cast<size_t>(patch_w) * static_cast<size_t>(patch_h);
	const double dist_card_x = scale_x;
	const double dist_card_z = scale_z;
	const double dist_diag = std::hypot(scale_x, scale_z);
	const double max_diff_x = max_slope * dist_card_x;
	const double max_diff_z = max_slope * dist_card_z;
	const double max_diff_diag = max_slope * dist_diag;
	const double inv_scale_y = 1.0 / scale_y;
	constexpr double kRelaxFactor = 0.5;

	for (uint32_t iter = 0u; iter < iterations; ++iter) {
		std::fill_n(m_patch_flux.data(), count, 0.0);     // Pass 1: raw incoming volume per receiver.
		std::fill_n(m_patch_rim_shape.data(), count, 0.0); // Pass 1: safe inflow cap per receiver (scratch).
		bool any_flow = false;

		auto emit_vertex = [&](size_t idx, uint32_t px, uint32_t py, bool measure_only) noexcept {
			const double h_u = m_patch_heights[idx];
			const double w_u = m_patch_weights[idx];
			double excess[8] = {};
			size_t n_idx[8] = {};
			uint32_t n_count = 0u;
			double max_excess = 0.0;
			double sum_excess = 0.0;

			for (uint32_t k = 0u; k < 8u; ++k) {
				const int32_t nx = static_cast<int32_t>(px) + kNeighbors[k].dx;
				const int32_t ny = static_cast<int32_t>(py) + kNeighbors[k].dy;
				if (nx < 0 || ny < 0 ||
				    nx >= static_cast<int32_t>(patch_w) ||
				    ny >= static_cast<int32_t>(patch_h)) {
					continue;
				}
				const size_t ni = static_cast<size_t>(ny) * patch_w + static_cast<size_t>(nx);
				if ((m_patch_flags[ni] & kFlagValid) == 0u) {
					continue;
				}
				const double max_diff = kNeighbors[k].is_diag
					? max_diff_diag
					: ((kNeighbors[k].dx != 0) ? max_diff_x : max_diff_z);
				const double ex = (h_u - m_patch_heights[ni]) * scale_y - max_diff;
				if (ex > 0.0) {
					excess[n_count] = ex;
					n_idx[n_count] = ni;
					max_excess = std::max(max_excess, ex);
					sum_excess += ex;
					++n_count;
				}
			}

			if (n_count == 0u || sum_excess <= 0.0) {
				return;
			}

			// Symmetric FCT-limited pairwise flux: conserves sum(w_i * h_i * sy) identically and
			// prevents multi-neighbor Jacobi inflow overshoot (pit -> <= 0.5 * max_in_excess per step).
			const double total_dv = kRelaxFactor * max_excess * w_u;
			const double inv_sum = 1.0 / sum_excess;
			if (measure_only) {
				for (uint32_t i = 0u; i < n_count; ++i) {
					const size_t ni = n_idx[i];
					m_patch_flux[ni] += total_dv * (excess[i] * inv_sum);
					m_patch_rim_shape[ni] = std::max(m_patch_rim_shape[ni], kRelaxFactor * excess[i] * m_patch_weights[ni]);
				}
			} else {
				double emitted_dv = 0.0;
				for (uint32_t i = 0u; i < n_count; ++i) {
					const size_t ni = n_idx[i];
					const double dv = total_dv * (excess[i] * inv_sum) * m_patch_rim_shape[ni];
					m_patch_flux[ni] += dv;
					emitted_dv += dv;
				}
				m_patch_flux[idx] -= emitted_dv;
			}
			any_flow = true;
		};

		for (uint32_t py = 0u; py < patch_h; ++py) {
			const size_t row = static_cast<size_t>(py) * patch_w;
			for (uint32_t px = 0u; px < patch_w; ++px) {
				const size_t idx = row + px;
				if ((m_patch_flags[idx] & kFlagValid) != 0u) emit_vertex(idx, px, py, true);
			}
		}
		if (!any_flow) {
			break;
		}
		for (size_t i = 0u; i < count; ++i) {
			const double raw_in = m_patch_flux[i];
			const double in_cap = m_patch_rim_shape[i];
			m_patch_rim_shape[i] = (raw_in > in_cap && raw_in > 0.0) ? (in_cap / raw_in) : 1.0;
			m_patch_flux[i] = 0.0;
		}
		for (uint32_t py = 0u; py < patch_h; ++py) {
			const size_t row = static_cast<size_t>(py) * patch_w;
			for (uint32_t px = 0u; px < patch_w; ++px) {
				const size_t idx = row + px;
				if ((m_patch_flags[idx] & kFlagValid) != 0u) emit_vertex(idx, px, py, false);
			}
		}

		for (size_t i = 0u; i < count; ++i) {
			if ((m_patch_flags[i] & kFlagValid) != 0u) {
				m_patch_heights[i] += (m_patch_flux[i] / m_patch_weights[i]) * inv_scale_y;
			}
		}
	}
}

void DeformableTerrain::emit_dirty_regions(
	uint64_t revision,
	core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty_regions) const noexcept {
	if (out_dirty_regions == nullptr) {
		return;
	}
	for (size_t i = 0u; i < m_dirty_tile_scratch.size(); ++i) {
		const geom::TileCoord tc = m_dirty_tile_scratch[i];
		(void)out_dirty_regions->try_push_back(matter::DirtyTerrainRegion{
			m_terrain_handle,
			m_shape_handle,
			tc.tx,
			tc.ty,
			revision,
		});
	}
}

uint32_t DeformableTerrain::commit_patch(
	int32_t gx0,
	int32_t gy0,
	uint32_t patch_w,
	uint32_t patch_h,
	core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty_regions,
	uint64_t &out_revision) noexcept {
	geom::HeightFieldGrid &hf = *m_heightfield;
	bool any_modified = false;

	for (uint32_t py = 0u; py < patch_h; ++py) {
		const uint32_t gy = static_cast<uint32_t>(gy0 + static_cast<int32_t>(py));
		const size_t row = static_cast<size_t>(py) * patch_w;
		for (uint32_t px = 0u; px < patch_w; ++px) {
			const uint32_t gx = static_cast<uint32_t>(gx0 + static_cast<int32_t>(px));
			const size_t idx = row + px;
			if ((m_patch_flags[idx] & kFlagValid) == 0u) {
				continue;
			}
			const float h_old = static_cast<float>(m_patch_orig_heights[idx]);
			const float h_new = static_cast<float>(m_patch_heights[idx]);
			if (std::isfinite(h_new) &&
			    std::bit_cast<uint32_t>(h_old) != std::bit_cast<uint32_t>(h_new)) {
				hf.set_height(gx, gy, h_new);
				any_modified = true;
			}
		}
	}

	if (!any_modified) {
		out_revision = hf.revision();
		return 0u;
	}

	const size_t dirty_count = hf.commit_dirty_tiles(m_dirty_tile_scratch);
	out_revision = hf.revision();
	emit_dirty_regions(out_revision, out_dirty_regions);
	return static_cast<uint32_t>(dirty_count);
}

CraterResult DeformableTerrain::apply_impact(
	const matter::ImpactEvent &event,
	core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty_regions,
	bool bypass_threshold) noexcept {
	TerrainPhaseTimer timer(m_telemetry);
	CraterResult result{};
	if (!is_bound() || !m_heightfield->is_initialized()) {
		return result;
	}

	geom::HeightFieldGrid &hf = *m_heightfield;
	const uint64_t initial_rev = hf.revision();
	result.new_revision = initial_rev;

	constexpr float kMinImpactSpeedMs = 0.75f;
	if (!is_finite_params(m_params) ||
	    !event.world_point.is_finite() ||
	    !std::isfinite(event.kinetic_energy) ||
	    !std::isfinite(event.normal_impulse) ||
	    !std::isfinite(event.footprint_radius) ||
	    (!bypass_threshold && event.kinetic_energy < m_params.energy_threshold_j) ||
	    event.kinetic_energy <= 0.0f) {
		return result;
	}
	// Reject micro-settling jitter from heavy resting boulders (v_impact = 2 * KE / J < 0.75 m/s).
	if (!bypass_threshold && event.normal_impulse > 0.0f &&
	    (2.0f * event.kinetic_energy) < (kMinImpactSpeedMs * event.normal_impulse)) {
		return result;
	}

	const math::SimdDVec3 rel = event.world_point - m_terrain_origin;
	const math::SimdVec3 hf_origin = hf.origin();
	const math::SimdVec3 scale = hf.cell_scale();
	const double scale_x = static_cast<double>(scale.x());
	const double scale_y = static_cast<double>(scale.y());
	const double scale_z = static_cast<double>(scale.z());
	const double local_x = rel.x() - static_cast<double>(hf_origin.x());
	const double local_z = rel.z() - static_cast<double>(hf_origin.z());

	const int32_t max_gx = static_cast<int32_t>(hf.width() - 1u);
	const int32_t max_gy = static_cast<int32_t>(hf.height() - 1u);
	const double center_fx_d = local_x / scale_x;
	const double center_fz_d = local_z / scale_z;
	if (!std::isfinite(center_fx_d) || !std::isfinite(center_fz_d)) {
		return result;
	}

	// Resolve terrain soil material (explicit event material takes precedence over cell default).
	MaterialId mat_id = event.terrain_material;
	if (mat_id == kDefaultMaterialId && max_gx >= 1 && max_gy >= 1) {
		const int32_t cgx = static_cast<int32_t>(std::clamp(std::floor(center_fx_d), 0.0, static_cast<double>(max_gx - 1)));
		const int32_t cgy = static_cast<int32_t>(std::clamp(std::floor(center_fz_d), 0.0, static_cast<double>(max_gy - 1)));
		const MaterialId cell_mat = hf.material_at(static_cast<uint32_t>(cgx), static_cast<uint32_t>(cgy));
		if (m_materials->is_valid(cell_mat)) {
			mat_id = cell_mat;
		}
	}
	const matter::PhysicsMaterial &mat = m_materials->get(mat_id);

	const float yield_pa = std::max(mat.hardness, kMinYieldPa);
	const float compaction = std::clamp(mat.compaction, 0.0f, 1.0f);
	const float repose_rad = std::clamp(mat.angle_of_repose_rad, 0.0f, kMaxReposeRad);
	const double max_slope = static_cast<double>(std::tan(repose_rad));

	// Crater radius R = clamp(max(r_f, c_r * (E_k / sigma_yield)^(1/3)), r_f, R_max)
	// Depth blends radius and energy-scaled penetration so both size and speed strictly deepen craters.
	const float rf = std::clamp(std::max(event.footprint_radius, 0.0f), 0.0f, m_params.max_crater_radius);
	const float energy_r = m_params.radius_scale * std::cbrt(event.kinetic_energy / yield_pa);
	const float radius = std::clamp(std::max(rf, energy_r), rf, m_params.max_crater_radius);
	const float depth = std::clamp(0.5f * m_params.depth_ratio * (radius + energy_r), 0.0f, m_params.max_crater_depth);
	if (radius <= 0.0f || depth <= 0.0f) {
		return result;
	}

	const bool has_rim = (m_params.rim_outer_factor > 1.0f) && (compaction < 1.0f);
	const float rim_outer = has_rim ? (radius * m_params.rim_outer_factor) : radius;
	const float cell_diag = std::hypot(scale.x(), scale.z());
	const float reach = rim_outer + (has_rim ? cell_diag : 0.0f);
	const int32_t talus_pad = (m_params.talus_relax_iters > 0u)
		? static_cast<int32_t>(std::min<uint32_t>(m_params.talus_relax_iters + 1u, 16u))
		: 0;

	const double fx0 = std::floor((local_x - reach) / scale_x) - static_cast<double>(talus_pad);
	const double fx1 = std::ceil((local_x + reach) / scale_x) + static_cast<double>(talus_pad);
	const double fz0 = std::floor((local_z - reach) / scale_z) - static_cast<double>(talus_pad);
	const double fz1 = std::ceil((local_z + reach) / scale_z) + static_cast<double>(talus_pad);
	if (!std::isfinite(fx0) || !std::isfinite(fx1) || !std::isfinite(fz0) || !std::isfinite(fz1) ||
	    fx1 < 0.0 || fx0 > static_cast<double>(max_gx) || fz1 < 0.0 || fz0 > static_cast<double>(max_gy)) {
		return result;
	}
	const int32_t gx0 = static_cast<int32_t>(std::max(0.0, fx0));
	const int32_t gx1 = static_cast<int32_t>(std::min(static_cast<double>(max_gx), fx1));
	const int32_t gy0 = static_cast<int32_t>(std::max(0.0, fz0));
	const int32_t gy1 = static_cast<int32_t>(std::min(static_cast<double>(max_gy), fz1));
	if (gx0 > gx1 || gy0 > gy1) {
		return result;
	}

	const uint32_t patch_w = static_cast<uint32_t>(gx1 - gx0 + 1);
	const uint32_t patch_h = static_cast<uint32_t>(gy1 - gy0 + 1);
	if (!prepare_patch_buffers(patch_w, patch_h)) {
		return result;
	}
	load_patch(gx0, gy0, patch_w, patch_h);

	const float cx_f = static_cast<float>(local_x);
	const float cz_f = static_cast<float>(local_z);
	const float r_sq = radius * radius;
	const float inv_r_sq = 1.0f / r_sq;
	const float rim_outer_sq = rim_outer * rim_outer;
	const float rim_span = std::max(rim_outer - radius, 1.0e-6f);
	const double depth_in_h = static_cast<double>(depth) / scale_y;

	const math::SimdVec4 sx_v = math::SimdVec4::splat(scale.x());
	const math::SimdVec4 cx_v = math::SimdVec4::splat(cx_f);
	const math::SimdVec4 r_sq_v = math::SimdVec4::splat(r_sq);
	const math::SimdVec4 rim_sq_v = math::SimdVec4::splat(rim_outer_sq);
	const math::SimdVec4 lanes_0123(0.0f, 1.0f, 2.0f, 3.0f);

	double excavated_vol = 0.0;
	double rim_weighted_sum = 0.0;
	uint32_t bowl_vertices = 0u;
	uint32_t rim_vertices = 0u;

	auto apply_radial_vertex = [&](size_t idx, float dsq, bool is_bowl, bool is_rim) noexcept {
		if ((m_patch_flags[idx] & kFlagValid) == 0u) {
			return;
		}
		if (is_bowl) {
			const double dh = depth_in_h * (1.0 - static_cast<double>(dsq * inv_r_sq));
			const double h_orig = m_patch_orig_heights[idx];
			const double h_new = quantize_f32(h_orig - dh);
			if (h_new < h_orig) {
				m_patch_heights[idx] = h_new;
				m_patch_flags[idx] |= kFlagBowl;
				excavated_vol += (h_orig - h_new) * scale_y * m_patch_weights[idx];
				++bowl_vertices;
			}
		} else if (is_rim) {
			const double r = static_cast<double>(std::sqrt(dsq));
			const double u = std::clamp((r - static_cast<double>(radius)) / static_cast<double>(rim_span), 0.0, 1.0);
			const double shape = rim_bump_c1(u);
			if (shape > 0.0) {
				m_patch_rim_shape[idx] = shape;
				m_patch_flags[idx] |= kFlagRim;
				rim_weighted_sum += shape * scale_y * m_patch_weights[idx];
				++rim_vertices;
			}
		}
	};

	// Pass 1: NEON radial classification + exact quantized parabolic bowl excavation.
	for (uint32_t py = 0u; py < patch_h; ++py) {
		const float dz = static_cast<float>(gy0 + static_cast<int32_t>(py)) * scale.z() - cz_f;
		const math::SimdVec4 dz2_v = math::SimdVec4::splat(dz * dz);
		const size_t row = static_cast<size_t>(py) * patch_w;

		uint32_t px = 0u;
		for (; px + 4u <= patch_w; px += 4u) {
			const math::SimdVec4 gx_v = math::SimdVec4::splat(static_cast<float>(gx0 + static_cast<int32_t>(px))) + lanes_0123;
			const math::SimdVec4 dx_v = math::SimdVec4::fms(gx_v, sx_v, cx_v);
			const math::SimdVec4 dist_sq_v = math::SimdVec4::fma(dx_v, dx_v, dz2_v);
			const uint32_t bowl_mask = dist_sq_v.cmp_lt(r_sq_v).movemask_nz();
			const uint32_t rim_mask = has_rim
				? (dist_sq_v.cmp_ge(r_sq_v) & dist_sq_v.cmp_le(rim_sq_v)).movemask_nz()
				: 0u;
			if ((bowl_mask | rim_mask) == 0u) {
				continue;
			}
			alignas(16) float dsq4[4];
			dist_sq_v.store4(dsq4);
			for (uint32_t lane = 0u; lane < 4u; ++lane) {
				const uint32_t bit = 1u << lane;
				apply_radial_vertex(row + px + lane, dsq4[lane], (bowl_mask & bit) != 0u, (rim_mask & bit) != 0u);
			}
		}

		for (; px < patch_w; ++px) {
			const float dx = static_cast<float>(gx0 + static_cast<int32_t>(px)) * scale.x() - cx_f;
			const float dsq = dx * dx + dz * dz;
			apply_radial_vertex(row + px, dsq, dsq < r_sq, has_rim && dsq >= r_sq && dsq <= rim_outer_sq);
		}
	}

	// Sub-cell crater fallback: distribute bowl depth bilinearly to the containing cell corners.
	if (bowl_vertices == 0u && max_gx >= 1 && max_gy >= 1 &&
	    center_fx_d >= 0.0 && center_fz_d >= 0.0 &&
	    center_fx_d <= static_cast<double>(max_gx) && center_fz_d <= static_cast<double>(max_gy)) {
		const int32_t cgx = static_cast<int32_t>(std::clamp(std::floor(center_fx_d), 0.0, static_cast<double>(max_gx - 1)));
		const int32_t cgy = static_cast<int32_t>(std::clamp(std::floor(center_fz_d), 0.0, static_cast<double>(max_gy - 1)));
		const double u = std::clamp(center_fx_d - static_cast<double>(cgx), 0.0, 1.0);
		const double v = std::clamp(center_fz_d - static_cast<double>(cgy), 0.0, 1.0);
		const int32_t ox[4] = {cgx, cgx + 1, cgx, cgx + 1};
		const int32_t oy[4] = {cgy, cgy, cgy + 1, cgy + 1};
		const double bw[4] = {(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v};
		for (uint32_t k = 0u; k < 4u; ++k) {
			if (ox[k] < gx0 || ox[k] > gx1 || oy[k] < gy0 || oy[k] > gy1 || bw[k] <= 0.0) {
				continue;
			}
			const size_t idx = static_cast<size_t>(oy[k] - gy0) * patch_w + static_cast<size_t>(ox[k] - gx0);
			if ((m_patch_flags[idx] & kFlagValid) == 0u) {
				continue;
			}
			const double h_orig = m_patch_orig_heights[idx];
			const double h_new = quantize_f32(h_orig - depth_in_h * bw[k]);
			if (h_new < h_orig) {
				if ((m_patch_flags[idx] & kFlagRim) != 0u) {
					m_patch_flags[idx] &= static_cast<uint8_t>(~kFlagRim);
					rim_weighted_sum = std::max(0.0, rim_weighted_sum - m_patch_rim_shape[idx] * scale_y * m_patch_weights[idx]);
					m_patch_rim_shape[idx] = 0.0;
					if (rim_vertices > 0u) --rim_vertices;
				}
				m_patch_heights[idx] = h_new;
				m_patch_flags[idx] |= kFlagBowl;
				excavated_vol += (h_orig - h_new) * scale_y * m_patch_weights[idx];
				++bowl_vertices;
			}
		}
	}

	if (bowl_vertices == 0u || excavated_vol <= 0.0) {
		return result;
	}

	// Fallback rim ring when rim annulus falls completely between grid samples.
	const double target_rim_vol = (1.0 - static_cast<double>(compaction)) * excavated_vol;
	if (has_rim && target_rim_vol > 0.0 && rim_vertices == 0u) {
		const float fb_outer = rim_outer + cell_diag;
		const float fb_span = std::max(fb_outer - radius, 1.0e-6f);
		for (uint32_t py = 0u; py < patch_h; ++py) {
			const float dz = static_cast<float>(gy0 + static_cast<int32_t>(py)) * scale.z() - cz_f;
			const size_t row = static_cast<size_t>(py) * patch_w;
			for (uint32_t px = 0u; px < patch_w; ++px) {
				const size_t idx = row + px;
				if ((m_patch_flags[idx] & kFlagValid) == 0u || (m_patch_flags[idx] & kFlagBowl) != 0u) {
					continue;
				}
				const float dx = static_cast<float>(gx0 + static_cast<int32_t>(px)) * scale.x() - cx_f;
				const float r = std::hypot(dx, dz);
				if (r >= radius && r <= fb_outer) {
					const double shape = std::clamp(1.0 - static_cast<double>((r - radius) / fb_span), 0.0, 1.0);
					if (shape > 0.0) {
						m_patch_rim_shape[idx] = shape;
						m_patch_flags[idx] |= kFlagRim;
						rim_weighted_sum += shape * scale_y * m_patch_weights[idx];
						++rim_vertices;
					}
				}
			}
		}
	}

	// Pass 2: Deposit volume-conserving ejecta rim normalized by exact discrete cell sum.
	double rim_deposited_vol = 0.0;
	if (has_rim && target_rim_vol > 0.0 && rim_weighted_sum > kWeightEps) {
		const double rim_scale = target_rim_vol / rim_weighted_sum;
		const size_t count = static_cast<size_t>(patch_w) * static_cast<size_t>(patch_h);
		for (size_t i = 0u; i < count; ++i) {
			if ((m_patch_flags[i] & kFlagRim) == 0u || (m_patch_flags[i] & kFlagBowl) != 0u) {
				continue;
			}
			const double h_orig = m_patch_orig_heights[i];
			const double h_new = quantize_f32(h_orig + rim_scale * m_patch_rim_shape[i]);
			m_patch_heights[i] = h_new;
			rim_deposited_vol += (h_new - h_orig) * scale_y * m_patch_weights[i];
		}
	}

	// Pass 3: Local volume-conserving angle-of-repose talus relaxation.
	if (m_params.talus_relax_iters > 0u) {
		relax_patch_buffer(patch_w, patch_h, scale_x, scale_y, scale_z, max_slope, m_params.talus_relax_iters);
	}

	// Pass 4: Atomic commit of dirty tiles -> emits DirtyTerrainRegion notifications (VOL-11).
	uint64_t new_rev = initial_rev;
	const uint32_t dirty_tiles = commit_patch(gx0, gy0, patch_w, patch_h, out_dirty_regions, new_rev);

	result.deformed = (dirty_tiles > 0u);
	result.radius = radius;
	result.depth = depth;
	result.excavated_volume = excavated_vol;
	result.rim_deposited_volume = rim_deposited_vol;
	result.dirty_tiles = dirty_tiles;
	result.new_revision = new_rev;
	return result;
}

size_t DeformableTerrain::process_impacts(
	std::span<const matter::ImpactEvent> events,
	core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty_regions,
	core::AlignedBuffer<CraterResult> *out_results) noexcept {
	size_t deformed_count = 0u;
	if (out_results != nullptr) { out_results->clear(); (void)out_results->try_reserve(events.size()); }
	for (const matter::ImpactEvent &ev : events) {
		const CraterResult res = apply_impact(ev, out_dirty_regions);
		deformed_count += res.deformed ? 1u : 0u;
		if (out_results != nullptr) (void)out_results->try_push_back(res);
	}
	return deformed_count;
}

AblationResult DeformableTerrain::evaluate_impact_ablation(
	const matter::SpacePos &world_pos,
	const math::SimdDVec3 &surface_normal,
	const math::SimdDVec3 &impactor_vel,
	double impactor_mass_kg,
	double impactor_radius_m,
	MaterialId mat_id,
	uint64_t seed,
	std::span<matter::EjectaSpawn> out_ejecta) const noexcept {
	if (!m_auto_ablation) {
		return AblationResult{};
	}
	const AblationInput input{
		.impact_world_pos = world_pos,
		.surface_normal = surface_normal,
		.impactor_velocity = impactor_vel,
		.impactor_mass_kg = impactor_mass_kg,
		.impactor_radius_m = impactor_radius_m,
		.terrain_material = mat_id,
		.deterministic_seed = seed,
	};
	return KineticAblationModel::evaluate_impact(m_ablation_cfg, input, out_ejecta);
}

size_t DeformableTerrain::relax_talus_patch(
	int32_t gx_min, int32_t gx_max, int32_t gy_min, int32_t gy_max,
	float max_slope, uint32_t iterations,
	core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty_regions) noexcept {
	TerrainPhaseTimer timer(m_telemetry);
	if (!is_bound() || !m_heightfield->is_initialized() ||
	    !std::isfinite(max_slope) || max_slope < 0.0f || iterations == 0u) return 0u;
	const geom::HeightFieldGrid &hf = *m_heightfield;
	const int32_t max_gx = static_cast<int32_t>(hf.width() - 1u), max_gy = static_cast<int32_t>(hf.height() - 1u);
	const int32_t gx0 = std::clamp(gx_min, 0, max_gx), gx1 = std::clamp(gx_max, 0, max_gx);
	const int32_t gy0 = std::clamp(gy_min, 0, max_gy), gy1 = std::clamp(gy_max, 0, max_gy);
	if (gx0 >= gx1 && gy0 >= gy1) return 0u;
	const uint32_t patch_w = static_cast<uint32_t>(gx1 - gx0 + 1), patch_h = static_cast<uint32_t>(gy1 - gy0 + 1);
	if (!prepare_patch_buffers(patch_w, patch_h)) return 0u;
	load_patch(gx0, gy0, patch_w, patch_h);
	const math::SimdVec3 scale = hf.cell_scale();
	relax_patch_buffer(patch_w, patch_h, static_cast<double>(scale.x()), static_cast<double>(scale.y()),
		static_cast<double>(scale.z()), static_cast<double>(max_slope), iterations);
	uint64_t new_rev = hf.revision();
	return static_cast<size_t>(commit_patch(gx0, gy0, patch_w, patch_h, out_dirty_regions, new_rev));
}

SdfCarveResult DeformableTerrain::carve_tunnel_sdf(math::SimdVec3 a, math::SimdVec3 b, float radius) noexcept {
	TerrainPhaseTimer timer(m_telemetry);
	SdfCarveResult result{};
	if (m_sdf == nullptr || !m_sdf->is_initialized()) return result;
	result.new_revision = m_sdf->revision();
	if (!a.is_finite() || !b.is_finite() || !std::isfinite(radius) || radius <= 0.0f) return result;
	result.excavated_volume = m_sdf->csg_subtract_capsule(a, b, radius);
	result.carved = (result.excavated_volume > 0.0);
	result.new_revision = m_sdf->revision();
	return result;
}

SdfCarveResult DeformableTerrain::carve_tunnel_sdf_world(
	const matter::SpacePos &a, const matter::SpacePos &b, float radius) noexcept {
	if (!a.is_finite() || !b.is_finite()) return SdfCarveResult{false, 0.0, sdf_revision()};
	return carve_tunnel_sdf((a - m_terrain_origin).to_vec3f(), (b - m_terrain_origin).to_vec3f(), radius);
}

SdfCarveResult DeformableTerrain::carve_crater_sdf(math::SimdVec3 center, float radius) noexcept {
	TerrainPhaseTimer timer(m_telemetry);
	SdfCarveResult result{};
	if (m_sdf == nullptr || !m_sdf->is_initialized()) return result;
	result.new_revision = m_sdf->revision();
	if (!center.is_finite() || !std::isfinite(radius) || radius <= 0.0f) return result;
	result.excavated_volume = m_sdf->csg_subtract_sphere(center, radius);
	result.carved = (result.excavated_volume > 0.0);
	result.new_revision = m_sdf->revision();
	return result;
}

SdfCarveResult DeformableTerrain::carve_crater_sdf_world(const matter::SpacePos &center, float radius) noexcept {
	if (!center.is_finite()) return SdfCarveResult{false, 0.0, sdf_revision()};
	return carve_crater_sdf((center - m_terrain_origin).to_vec3f(), radius);
}

} // namespace boil::terrain

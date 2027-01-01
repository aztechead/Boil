// Boil Physics Engine — Layer 5 Terzaghi Bearing Capacity, Plume Scour, LevelPad & Edit Log
// SPDX-License-Identifier: MIT

#include "L5_domains/terrain/soil_and_scour.hpp"

#include <boil/units.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace boil::terrain {

namespace {

constexpr double kMaxFrictionAngleRad = 1.2; // ~68.7 deg; prevents tan(pi/2) blowup
constexpr float kMaxRutDepthM = 2.0f;
constexpr double kPlumeHalfAngleTan = 0.17632698070846498; // tan(10 deg)
constexpr double kPlumeWallFrictionCf = 0.025;
constexpr double kErosionThresholdShearPa = 25.0;
constexpr double kErodibilityMPerSPa = 2.0e-5;
constexpr double kMaxPlumeCarvePerStepM = 0.25;
constexpr double kSprayCoupling = 0.08;

constexpr uint8_t kLogMagic[4] = {'B', 'T', 'E', 'L'};
constexpr uint32_t kLogVersion = 1u;
constexpr uint32_t kLogHeaderBytes = 24u;
constexpr uint32_t kLogRecordBytes = 84u;

struct PatchRange {
	int32_t gx0 = 0, gx1 = 0, gy0 = 0, gy1 = 0;
	double hfo_x = 0.0, hfo_y = 0.0, hfo_z = 0.0;
	double sx = 1.0, sy = 1.0, sz = 1.0;
};

[[nodiscard]] inline PatchRange compute_patch_range(
	const geom::HeightFieldGrid &hf, double cx, double cz, double radius) noexcept {
	const math::SimdVec3 hfo = hf.origin(), sc = hf.cell_scale();
	PatchRange r{};
	r.hfo_x = static_cast<double>(hfo.x());
	r.hfo_y = static_cast<double>(hfo.y());
	r.hfo_z = static_cast<double>(hfo.z());
	r.sx = static_cast<double>(sc.x());
	r.sy = static_cast<double>(sc.y());
	r.sz = static_cast<double>(sc.z());
	const int32_t mx = static_cast<int32_t>(hf.width() - 1u);
	const int32_t my = static_cast<int32_t>(hf.height() - 1u);
	r.gx0 = std::clamp(static_cast<int32_t>(std::floor((cx - radius - r.hfo_x) / r.sx)), 0, mx);
	r.gx1 = std::clamp(static_cast<int32_t>(std::ceil((cx + radius - r.hfo_x) / r.sx)), 0, mx);
	r.gy0 = std::clamp(static_cast<int32_t>(std::floor((cz - radius - r.hfo_z) / r.sz)), 0, my);
	r.gy1 = std::clamp(static_cast<int32_t>(std::ceil((cz + radius - r.hfo_z) / r.sz)), 0, my);
	return r;
}

[[nodiscard]] inline double safe_nonneg(double v) noexcept {
	return (std::isfinite(v) && v > 0.0) ? v : 0.0;
}

struct SoilTerms {
	double q0 = 0.0;    // surface bearing pressure k_c * (c * Nc + 0.5 * gamma * B * Ngamma)
	double kz = 0.0;    // depth surcharge stiffness k_c * gamma * Nq
	double z_mob = 0.0; // mobilization depth (m)
};

[[nodiscard]] inline SoilTerms compute_soil_terms(
	const SoilBearingParams &p, double width_b, double gravity_m_s2) noexcept {
	const TerzaghiFactors f = SoilBearingModel::terzaghi_factors(static_cast<double>(p.friction_angle_rad));
	const double c = safe_nonneg(static_cast<double>(p.cohesion_pa));
	const double gamma = safe_nonneg(static_cast<double>(p.bulk_density)) * safe_nonneg(gravity_m_s2);
	const double k_comp = safe_nonneg(static_cast<double>(p.compaction_stiffness));
	return SoilTerms{
		k_comp * (c * f.n_c + 0.5 * gamma * safe_nonneg(width_b) * f.n_gamma),
		k_comp * gamma * f.n_q,
		safe_nonneg(static_cast<double>(p.mobilization_depth_m)),
	};
}

[[nodiscard]] inline bool is_sample_hardened(const geom::HeightFieldGrid &hf, uint32_t gx, uint32_t gy) noexcept {
	const uint32_t cx_n = hf.width() - 1u, cy_n = hf.height() - 1u;
	auto check = [&](int32_t cx, int32_t cy) noexcept -> bool {
		return cx >= 0 && cy >= 0 && static_cast<uint32_t>(cx) < cx_n && static_cast<uint32_t>(cy) < cy_n &&
		       hf.material_at(static_cast<uint32_t>(cx), static_cast<uint32_t>(cy)) == kHardenedPadMaterialId;
	};
	const int32_t x = static_cast<int32_t>(gx), y = static_cast<int32_t>(gy);
	return check(x, y) || check(x - 1, y) || check(x, y - 1) || check(x - 1, y - 1);
}

inline void emit_dirty_list(
	const core::AlignedBuffer<geom::TileCoord> &coords, uint64_t rev,
	TerrainHandle th, ShapeHandle sh, core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty) noexcept {
	if (out_dirty == nullptr) return;
	for (const geom::TileCoord &tc : coords) {
		(void)out_dirty->try_push_back(matter::DirtyTerrainRegion{th, sh, tc.tx, tc.ty, rev});
	}
}

[[nodiscard]] inline uint64_t fnv1a_bytes(const uint8_t *data, std::size_t n) noexcept {
	uint64_t h = 14695981039346656037ull;
	for (std::size_t i = 0u; i < n; ++i) { h ^= static_cast<uint64_t>(data[i]); h *= 1099511628211ull; }
	return h;
}

template <typename T> inline void put_le(uint8_t *p, T v) noexcept { std::memcpy(p, &v, sizeof(T)); }
template <typename T> inline void get_le(const uint8_t *p, T &v) noexcept { std::memcpy(&v, p, sizeof(T)); }

[[nodiscard]] PlumeScourResult eval_plume_impl(
	const matter::SpacePos &nozzle_world, math::SimdVec3 plume_dir_unit, float thrust_n, float nozzle_exit_radius,
	const geom::HeightFieldGrid &hf_ro, geom::HeightFieldGrid *hf_mut, const matter::SpacePos &terrain_origin,
	bool has_water, float water_surface_y, float dt, core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty,
	TerrainHandle th, ShapeHandle sh) noexcept {
	PlumeScourResult res{};
	res.new_revision = hf_ro.revision();
	if (!hf_ro.is_initialized() || !nozzle_world.is_finite() || !terrain_origin.is_finite() ||
	    !plume_dir_unit.is_finite() || !std::isfinite(thrust_n) || thrust_n <= 0.0f ||
	    !std::isfinite(nozzle_exit_radius) || nozzle_exit_radius <= 0.0f) {
		return res;
	}
	const float dir_len = plume_dir_unit.length();
	if (dir_len <= 1.0e-5f) return res;
	const math::SimdVec3 dir_u = plume_dir_unit / dir_len;
	const math::SimdDVec3 dir_d = math::SimdDVec3::from_vec3f(dir_u);
	const double r_e = static_cast<double>(nozzle_exit_radius);
	const double thrust = static_cast<double>(thrust_n);
	const float max_range = std::clamp(std::max(nozzle_exit_radius * 60.0f, 10.0f), 10.0f, 150.0f);

	const math::SimdDVec3 orig_d = nozzle_world - terrain_origin;
	const geom::RayHit t_hit = hf_ro.ray_cast(geom::Ray3f{orig_d.to_vec3f(), dir_u, max_range});

	bool water_first = false;
	double t_water = static_cast<double>(max_range) + 1.0;
	// Split SpacePos cell & local components to avoid double cancellation when terrain_origin.cy is large.
	const double water_rel_y = (static_cast<double>(water_surface_y) - terrain_origin.ly) - static_cast<double>(terrain_origin.cy) * matter::kSpaceCellSize;
	if (has_water && std::isfinite(water_surface_y)) {
		if (orig_d.y() <= water_rel_y) {
			t_water = 0.0;
			water_first = true;
		} else if (dir_d.y() < -1.0e-6) {
			const double tw = (water_rel_y - orig_d.y()) / dir_d.y();
			if (tw >= 0.0 && tw <= static_cast<double>(max_range)) {
				t_water = tw;
				water_first = (!t_hit.hit || tw < static_cast<double>(t_hit.t));
			}
		}
	}

	double water_atten = 1.0;
	if (water_first) {
		res.hit_water = true;
		res.standoff_distance_m = static_cast<float>(t_water);
		res.hit_world = nozzle_world.translated(dir_d * t_water);
		res.hit_normal = math::SimdVec3::unit_y();
		const double r_jw = r_e + kPlumeHalfAngleTan * t_water;
		const double area_w = units::kPi * r_jw * r_jw;
		const double p_water = thrust / std::max(area_w, 1.0e-6);
		res.impingement_pressure_pa = static_cast<float>(p_water);
		res.wall_shear_stress_pa = static_cast<float>(kPlumeWallFrictionCf * p_water);
		res.spray_flux_kg_s = static_cast<float>(kSprayCoupling * area_w * std::sqrt(units::kWaterDensity * p_water));
		if (t_hit.hit) {
			const double bed_y = orig_d.y() + dir_d.y() * static_cast<double>(t_hit.t);
			res.submerged_depth_m = static_cast<float>(std::max(0.0, water_rel_y - bed_y));
			water_atten = std::exp(-static_cast<double>(res.submerged_depth_m) / std::max(1.0, 2.0 * r_e));
		}
	}

	if (!t_hit.hit) return res;
	res.hit_terrain = true;
	const math::SimdDVec3 hit_local = orig_d + dir_d * static_cast<double>(t_hit.t);
	if (!water_first) {
		res.standoff_distance_m = t_hit.t;
		res.hit_world = terrain_origin.translated(hit_local);
		res.hit_normal = t_hit.normal;
	}
	uint32_t hgx = 0u, hgy = 0u, htri = 0u;
	if (geom::HeightFieldGrid::decode_sub_shape_id(t_hit.sub_shape, hgx, hgy, htri)) {
		res.hit_hardened_pad = (hf_ro.material_at(hgx, hgy) == kHardenedPadMaterialId);
	}

	const double r_j = r_e + kPlumeHalfAngleTan * static_cast<double>(t_hit.t);
	const double obliq = std::clamp(static_cast<double>(std::abs(math::SimdVec3::dot(dir_u, t_hit.normal))), 0.1, 1.0);
	const double p_bed = (thrust / std::max(units::kPi * r_j * r_j, 1.0e-6)) * obliq * water_atten;
	const double tau_bed = kPlumeWallFrictionCf * p_bed;
	if (!water_first) {
		res.impingement_pressure_pa = static_cast<float>(p_bed);
		res.wall_shear_stress_pa = static_cast<float>(tau_bed);
	}

	const double safe_dt = safe_nonneg(static_cast<double>(dt));
	if (hf_mut == nullptr || safe_dt <= 0.0 || tau_bed <= kErosionThresholdShearPa) return res;

	const double scour_r = std::min(2.5 * r_j, 20.0);
	const double inv_rj2 = 1.0 / std::max(r_j * r_j, 1.0e-6);
	const PatchRange pr = compute_patch_range(*hf_mut, hit_local.x(), hit_local.z(), scour_r);
	double vol = 0.0;
	for (int32_t gy = pr.gy0; gy <= pr.gy1; ++gy) {
		const double dz = pr.hfo_z + static_cast<double>(gy) * pr.sz - hit_local.z();
		for (int32_t gx = pr.gx0; gx <= pr.gx1; ++gx) {
			const uint32_t ugx = static_cast<uint32_t>(gx), ugy = static_cast<uint32_t>(gy);
			if (hf_mut->is_hole_sample(ugx, ugy) || is_sample_hardened(*hf_mut, ugx, ugy)) continue;
			const double dx = pr.hfo_x + static_cast<double>(gx) * pr.sx - hit_local.x();
			const double d2 = dx * dx + dz * dz;
			if (d2 > scour_r * scour_r) continue;
			const double tau_loc = tau_bed * std::exp(-2.0 * d2 * inv_rj2);
			if (tau_loc <= kErosionThresholdShearPa) continue;
			const double dh = std::min(kErodibilityMPerSPa * (tau_loc - kErosionThresholdShearPa) * safe_dt, kMaxPlumeCarvePerStepM);
			if (dh > 0.0) {
				hf_mut->add_height_delta(ugx, ugy, -static_cast<float>(dh / pr.sy));
				vol += dh * pr.sx * pr.sz;
			}
		}
	}
	core::AlignedBuffer<geom::TileCoord> dirty;
	res.dirty_tiles = static_cast<uint32_t>(hf_mut->commit_dirty_tiles(dirty));
	res.new_revision = hf_mut->revision();
	res.scoured = (res.dirty_tiles > 0u);
	res.excavated_volume_m3 = vol;
	emit_dirty_list(dirty, res.new_revision, th, sh, out_dirty);
	return res;
}

} // namespace

TerzaghiFactors SoilBearingModel::terzaghi_factors(double friction_angle_rad) noexcept {
	const double phi = std::isfinite(friction_angle_rad) ? std::clamp(friction_angle_rad, 0.0, kMaxFrictionAngleRad) : 0.0;
	if (phi < 1.0e-6) return TerzaghiFactors{units::kPi + 2.0, 1.0, 0.0};
	const double tan_phi = std::tan(phi);
	const double tan_p = std::tan(0.25 * units::kPi + 0.5 * phi);
	const double n_q = std::exp(units::kPi * tan_phi) * tan_p * tan_p;
	return TerzaghiFactors{(n_q - 1.0) / tan_phi, n_q, 2.0 * (n_q + 1.0) * tan_phi};
}

double SoilBearingModel::ultimate_bearing_pressure(double depth_m, double width_b, double gravity_m_s2) const noexcept {
	const SoilTerms t = compute_soil_terms(m_params, width_b, gravity_m_s2);
	return t.q0 + t.kz * safe_nonneg(depth_m);
}

double SoilBearingModel::equilibrium_sinkage(
	double load_n, double width_b, double length_l, double gravity_m_s2) const noexcept {
	const double w = safe_nonneg(load_n), b = safe_nonneg(width_b), l = safe_nonneg(length_l);
	if (w <= 0.0 || b <= 0.0 || l <= 0.0) return 0.0;
	const SoilTerms t = compute_soil_terms(m_params, b, gravity_m_s2);
	const double p = w / (b * l);
	if (t.z_mob > 0.0 && p <= t.q0 + t.kz * t.z_mob) {
		if (t.kz <= 1.0e-12) return (t.q0 > 1.0e-12) ? (p * t.z_mob / t.q0) : t.z_mob;
		const double disc = t.q0 * t.q0 + 4.0 * t.kz * p * t.z_mob;
		return std::max(0.0, (-t.q0 + std::sqrt(std::max(0.0, disc))) / (2.0 * t.kz));
	}
	if (p <= t.q0) return 0.0;
	return (t.kz <= 1.0e-12) ? std::max(t.z_mob, 10.0) : (p - t.q0) / t.kz;
}

double SoilBearingModel::compaction_resistance(double sinkage_m, double width_b, double gravity_m_s2) const noexcept {
	const double z = safe_nonneg(sinkage_m), b = safe_nonneg(width_b);
	if (z <= 0.0 || b <= 0.0) return 0.0;
	const SoilTerms t = compute_soil_terms(m_params, b, gravity_m_s2);
	if (t.z_mob > 0.0 && z <= t.z_mob) {
		return b * (0.5 * t.q0 * z * z + (t.kz * z * z * z) / 3.0) / t.z_mob;
	}
	const double work_mob = (t.z_mob > 0.0) ? (0.5 * t.q0 * t.z_mob + (t.kz * t.z_mob * t.z_mob) / 3.0) : 0.0;
	return b * (work_mob + t.q0 * (z - t.z_mob) + 0.5 * t.kz * (z * z - t.z_mob * t.z_mob));
}

bool carve_wheel_rut(
	geom::HeightFieldGrid &hf, const matter::SpacePos &terrain_origin, const matter::SpacePos &contact_world,
	float wheel_width, float sinkage_m, core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty,
	TerrainHandle th, ShapeHandle sh) noexcept {
	if (!hf.is_initialized() || !terrain_origin.is_finite() || !contact_world.is_finite() ||
	    !std::isfinite(wheel_width) || wheel_width <= 0.0f || !std::isfinite(sinkage_m) || sinkage_m <= 0.0f) {
		return false;
	}
	const math::SimdDVec3 rel = contact_world - terrain_origin;
	const double depth = static_cast<double>(std::min(sinkage_m, kMaxRutDepthM));
	const double hw = 0.5 * static_cast<double>(wheel_width), outer = 1.6 * hw;
	const PatchRange pr = compute_patch_range(hf, rel.x(), rel.z(), outer);

	for (int32_t gy = pr.gy0; gy <= pr.gy1; ++gy) {
		const double dz = pr.hfo_z + static_cast<double>(gy) * pr.sz - rel.z();
		for (int32_t gx = pr.gx0; gx <= pr.gx1; ++gx) {
			const uint32_t ugx = static_cast<uint32_t>(gx), ugy = static_cast<uint32_t>(gy);
			if (hf.is_hole_sample(ugx, ugy) || is_sample_hardened(hf, ugx, ugy)) continue;
			const double r = std::hypot(pr.hfo_x + static_cast<double>(gx) * pr.sx - rel.x(), dz);
			if (r >= outer) continue;
			double dh = 0.0;
			if (r <= hw) {
				const double u = r / hw;
				dh = -depth * (1.0 - u * u);
			} else {
				const double u = (r - hw) / (outer - hw), s = u * (1.0 - u);
				dh = 0.25 * depth * (16.0 * s * s);
			}
			hf.add_height_delta(ugx, ugy, static_cast<float>(dh / pr.sy));
		}
	}
	core::AlignedBuffer<geom::TileCoord> dirty;
	if (hf.commit_dirty_tiles(dirty) == 0u) return false;
	emit_dirty_list(dirty, hf.revision(), th, sh, out_dirty);
	return true;
}

PlumeScourResult evaluate_plume_scour(
	const matter::SpacePos &nozzle_world, math::SimdVec3 plume_dir_unit, float thrust_n, float nozzle_exit_radius,
	geom::HeightFieldGrid &hf, const matter::SpacePos &terrain_origin, bool has_water, float water_surface_y,
	float dt, bool carve_terrain, core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty,
	TerrainHandle th, ShapeHandle sh) noexcept {
	return eval_plume_impl(nozzle_world, plume_dir_unit, thrust_n, nozzle_exit_radius,
		hf, carve_terrain ? &hf : nullptr, terrain_origin, has_water, water_surface_y, dt, out_dirty, th, sh);
}

PlumeScourResult evaluate_plume_scour(
	const matter::SpacePos &nozzle_world, math::SimdVec3 plume_dir_unit, float thrust_n, float nozzle_exit_radius,
	const geom::HeightFieldGrid &hf, const matter::SpacePos &terrain_origin, bool has_water, float water_surface_y,
	float dt, bool carve_terrain, core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty,
	TerrainHandle th, ShapeHandle sh) noexcept {
	(void)carve_terrain;
	return eval_plume_impl(nozzle_world, plume_dir_unit, thrust_n, nozzle_exit_radius,
		hf, nullptr, terrain_origin, has_water, water_surface_y, dt, out_dirty, th, sh);
}

LevelPadResult apply_level_pad(
	geom::HeightFieldGrid &hf, const matter::SpacePos &terrain_origin, const matter::SpacePos &center_world,
	float radius_m, float blend_width_m, float target_height_m, bool harden_pad,
	core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty, TerrainHandle th, ShapeHandle sh) noexcept {
	LevelPadResult res{};
	res.new_revision = hf.revision();
	if (!hf.is_initialized() || !terrain_origin.is_finite() || !center_world.is_finite() ||
	    !std::isfinite(radius_m) || radius_m < 0.0f || !std::isfinite(blend_width_m) ||
	    blend_width_m < 0.0f || !std::isfinite(target_height_m)) {
		return res;
	}
	const math::SimdDVec3 rel = center_world - terrain_origin;
	const double r_in = static_cast<double>(radius_m), bw = static_cast<double>(blend_width_m), r_out = r_in + bw;
	const PatchRange pr = compute_patch_range(hf, rel.x(), rel.z(), r_out);
	const double h_target = (static_cast<double>(target_height_m) - pr.hfo_y) / pr.sy;

	for (int32_t gy = pr.gy0; gy <= pr.gy1; ++gy) {
		const double dz = pr.hfo_z + static_cast<double>(gy) * pr.sz - rel.z();
		for (int32_t gx = pr.gx0; gx <= pr.gx1; ++gx) {
			const uint32_t ugx = static_cast<uint32_t>(gx), ugy = static_cast<uint32_t>(gy);
			if (hf.is_hole_sample(ugx, ugy)) continue;
			const double dist = std::hypot(pr.hfo_x + static_cast<double>(gx) * pr.sx - rel.x(), dz);
			if (dist > r_out) continue;
			double blend = 1.0;
			if (dist > r_in) {
				if (bw <= 0.0) continue;
				const double u = std::clamp((dist - r_in) / bw, 0.0, 1.0);
				blend = 1.0 - u * u * (3.0 - 2.0 * u);
			}
			const double h_cur = static_cast<double>(hf.height_at(ugx, ugy));
			hf.set_height(ugx, ugy, static_cast<float>(h_cur + (h_target - h_cur) * blend));
			++res.graded_samples;
		}
	}
	if (harden_pad && r_in > 0.0) {
		const int32_t cx_m = static_cast<int32_t>(hf.width() - 2u), cy_m = static_cast<int32_t>(hf.height() - 2u);
		for (int32_t cy = std::clamp(pr.gy0, 0, cy_m), cy1 = std::clamp(pr.gy1, 0, cy_m); cy <= cy1; ++cy) {
			const double cz = pr.hfo_z + (static_cast<double>(cy) + 0.5) * pr.sz - rel.z();
			for (int32_t cx = std::clamp(pr.gx0, 0, cx_m), cx1 = std::clamp(pr.gx1, 0, cx_m); cx <= cx1; ++cx) {
				const double cx_rel = pr.hfo_x + (static_cast<double>(cx) + 0.5) * pr.sx - rel.x();
				if (std::hypot(cx_rel, cz) <= r_in && !hf.is_hole_cell(static_cast<uint32_t>(cx), static_cast<uint32_t>(cy))) {
					hf.set_material(static_cast<uint32_t>(cx), static_cast<uint32_t>(cy), kHardenedPadMaterialId);
					++res.hardened_cells;
				}
			}
		}
	}
	core::AlignedBuffer<geom::TileCoord> dirty;
	res.dirty_tiles = static_cast<uint32_t>(hf.commit_dirty_tiles(dirty));
	res.new_revision = hf.revision();
	res.modified = (res.dirty_tiles > 0u || res.hardened_cells > 0u);
	emit_dirty_list(dirty, res.new_revision, th, sh, out_dirty);
	return res;
}

TerrainEditRecord TerrainEditRecord::make_crater(const matter::ImpactEvent &ev) noexcept {
	return TerrainEditRecord{TerrainEditKind::Crater, 0u, 0u, ev.terrain_material, ev.world_point, ev.normal,
		ev.normal_impulse, ev.kinetic_energy, ev.footprint_radius, 0.0f};
}
TerrainEditRecord TerrainEditRecord::make_level_pad(
	const matter::SpacePos &c, float r, float bw, float h, bool harden) noexcept {
	return TerrainEditRecord{TerrainEditKind::LevelPad, harden ? uint8_t{1u} : uint8_t{0u}, 0u, kDefaultMaterialId, c,
		math::SimdVec3::unit_y(), r, bw, h, 0.0f};
}
TerrainEditRecord TerrainEditRecord::make_rut(const matter::SpacePos &c, float w, float s) noexcept {
	return TerrainEditRecord{TerrainEditKind::Rut, 0u, 0u, kDefaultMaterialId, c, math::SimdVec3::unit_y(), w, s, 0.0f, 0.0f};
}
TerrainEditRecord TerrainEditRecord::make_plume_scour(
	const matter::SpacePos &nozzle, math::SimdVec3 dir, float thrust, float r_exit, bool has_water, float wy, float dt) noexcept {
	return TerrainEditRecord{TerrainEditKind::PlumeScour, has_water ? uint8_t{1u} : uint8_t{0u}, 0u, kDefaultMaterialId,
		nozzle, dir, thrust, r_exit, dt, wy};
}

bool TerrainEditLog::append(const TerrainEditRecord &record) noexcept {
	return m_records.try_push_back(record) == ErrorCode::Ok;
}
bool TerrainEditLog::record_crater(const matter::ImpactEvent &ev) noexcept { return append(TerrainEditRecord::make_crater(ev)); }
bool TerrainEditLog::record_level_pad(const matter::SpacePos &c, float r, float bw, float h, bool harden) noexcept {
	return append(TerrainEditRecord::make_level_pad(c, r, bw, h, harden));
}
bool TerrainEditLog::record_rut(const matter::SpacePos &c, float w, float s) noexcept {
	return append(TerrainEditRecord::make_rut(c, w, s));
}
bool TerrainEditLog::record_plume_scour(
	const matter::SpacePos &nozzle, math::SimdVec3 dir, float thrust, float r_exit, bool has_water, float wy, float dt) noexcept {
	return append(TerrainEditRecord::make_plume_scour(nozzle, dir, thrust, r_exit, has_water, wy, dt));
}

bool TerrainEditLog::serialize(core::AlignedBuffer<uint8_t> &out) const noexcept {
	out.clear();
	if (m_records.size() > 0xFFFF'FFFFu) return false;
	const uint32_t count = static_cast<uint32_t>(m_records.size());
	const std::size_t payload = static_cast<std::size_t>(count) * kLogRecordBytes;
	if (out.try_resize(kLogHeaderBytes + payload) != ErrorCode::Ok) return false;

	uint8_t *p = out.data() + kLogHeaderBytes;
	for (const TerrainEditRecord &r : m_records) {
		p[0] = static_cast<uint8_t>(r.kind); p[1] = r.flags;
		put_le(p + 2u, r.reserved); put_le(p + 4u, r.material_id);
		put_le(p + 8u, r.pos.cx); put_le(p + 16u, r.pos.cy); put_le(p + 24u, r.pos.cz);
		put_le(p + 32u, r.pos.lx); put_le(p + 40u, r.pos.ly); put_le(p + 48u, r.pos.lz);
		put_le(p + 56u, r.dir_or_normal.x()); put_le(p + 60u, r.dir_or_normal.y()); put_le(p + 64u, r.dir_or_normal.z());
		put_le(p + 68u, r.param0); put_le(p + 72u, r.param1); put_le(p + 76u, r.param2); put_le(p + 80u, r.param3);
		p += kLogRecordBytes;
	}
	uint8_t *hdr = out.data();
	std::memcpy(hdr, kLogMagic, 4u);
	put_le(hdr + 4u, kLogVersion); put_le(hdr + 8u, count); put_le(hdr + 12u, kLogRecordBytes);
	put_le(hdr + 16u, fnv1a_bytes(out.data() + kLogHeaderBytes, payload));
	return true;
}

bool TerrainEditLog::deserialize(std::span<const uint8_t> bytes) noexcept {
	if (bytes.size() < kLogHeaderBytes || std::memcmp(bytes.data(), kLogMagic, 4u) != 0) return false;
	uint32_t ver = 0u, count = 0u, rec_sz = 0u;
	uint64_t hash = 0u;
	get_le(bytes.data() + 4u, ver); get_le(bytes.data() + 8u, count);
	get_le(bytes.data() + 12u, rec_sz); get_le(bytes.data() + 16u, hash);
	const std::size_t payload = static_cast<std::size_t>(count) * kLogRecordBytes;
	if (ver != kLogVersion || rec_sz != kLogRecordBytes || bytes.size() != kLogHeaderBytes + payload) return false;
	if (fnv1a_bytes(bytes.data() + kLogHeaderBytes, payload) != hash) return false;

	core::AlignedBuffer<TerrainEditRecord, 16> parsed;
	if (parsed.try_reserve(count) != ErrorCode::Ok) return false;
	const uint8_t *p = bytes.data() + kLogHeaderBytes;
	for (uint32_t i = 0u; i < count; ++i, p += kLogRecordBytes) {
		if (p[0] < 1u || p[0] > 4u) return false;
		TerrainEditRecord r{};
		float dx = 0.0f, dy = 0.0f, dz = 0.0f;
		r.kind = static_cast<TerrainEditKind>(p[0]); r.flags = p[1];
		get_le(p + 2u, r.reserved); get_le(p + 4u, r.material_id);
		get_le(p + 8u, r.pos.cx); get_le(p + 16u, r.pos.cy); get_le(p + 24u, r.pos.cz);
		get_le(p + 32u, r.pos.lx); get_le(p + 40u, r.pos.ly); get_le(p + 48u, r.pos.lz);
		get_le(p + 56u, dx); get_le(p + 60u, dy); get_le(p + 64u, dz);
		r.dir_or_normal = math::SimdVec3(dx, dy, dz);
		get_le(p + 68u, r.param0); get_le(p + 72u, r.param1); get_le(p + 76u, r.param2); get_le(p + 80u, r.param3);
		if (!r.pos.is_finite() || !r.dir_or_normal.is_finite() || !std::isfinite(r.param0) ||
		    !std::isfinite(r.param1) || !std::isfinite(r.param2) || !std::isfinite(r.param3) ||
		    parsed.try_push_back(r) != ErrorCode::Ok) {
			return false;
		}
	}
	m_records = std::move(parsed);
	return true;
}

size_t TerrainEditLog::replay(
	geom::HeightFieldGrid &hf, DeformableTerrain &terrain, const matter::SpacePos &origin,
	core::AlignedBuffer<matter::DirtyTerrainRegion> *out_dirty) const noexcept {
	const matter::SpacePos saved = terrain.terrain_origin();
	terrain.set_terrain_origin(origin);
	const TerrainHandle th = terrain.terrain_handle();
	const ShapeHandle sh = terrain.shape_handle();
	size_t applied = 0u;
	for (const TerrainEditRecord &r : m_records) {
		switch (r.kind) {
		case TerrainEditKind::Crater: {
			matter::ImpactEvent ev{};
			ev.world_point = r.pos; ev.normal = r.dir_or_normal;
			ev.normal_impulse = r.param0; ev.kinetic_energy = r.param1;
			ev.footprint_radius = r.param2; ev.terrain_material = r.material_id;
			(void)terrain.apply_impact(ev, out_dirty, true);
			break;
		}
		case TerrainEditKind::LevelPad:
			(void)apply_level_pad(hf, origin, r.pos, r.param0, r.param1, r.param2, (r.flags & 1u) != 0u, out_dirty, th, sh);
			break;
		case TerrainEditKind::Rut:
			(void)carve_wheel_rut(hf, origin, r.pos, r.param0, r.param1, out_dirty, th, sh);
			break;
		case TerrainEditKind::PlumeScour:
			(void)evaluate_plume_scour(r.pos, r.dir_or_normal, r.param0, r.param1, hf, origin,
				(r.flags & 1u) != 0u, r.param3, r.param2, true, out_dirty, th, sh);
			break;
		}
		++applied;
	}
	terrain.set_terrain_origin(saved);
	return applied;
}

} // namespace boil::terrain

// Boil Physics Engine — Layer 6 Extended Terrain, Soil, Spherical, Aero Wake, Rails & Query Ops
// SPDX-License-Identifier: MIT

#include "L6_world/world_impl.hpp"

#include "L2_geometry/submerged_volume.hpp"
#include "L3_matter/orbital_rails.hpp"
#include "L4_spatial/query_engine.hpp"
#include "L5_domains/fluid/compressible_aero.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace boil::world {

namespace {

inline constexpr float kMaxTalusReposeRad = 1.48f;
inline constexpr double kMaxQueryPhysicalMag = 1.0e100;

[[nodiscard]] inline bool is_finite3f(Vec3f v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline bool is_finite3d(Vec3d v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline bool is_safe_query_vec3d(Vec3d v) noexcept {
	return is_finite3d(v) && std::abs(v.x) <= kMaxQueryPhysicalMag &&
	       std::abs(v.y) <= kMaxQueryPhysicalMag && std::abs(v.z) <= kMaxQueryPhysicalMag;
}

[[nodiscard]] inline bool is_safe_space_pos(const matter::SpacePos &p) noexcept {
	return p.is_finite() && std::abs(p.lx) <= kMaxQueryPhysicalMag &&
	       std::abs(p.ly) <= kMaxQueryPhysicalMag && std::abs(p.lz) <= kMaxQueryPhysicalMag;
}

[[nodiscard]] bool try_normalize_dquat(const math::DQuat &q, math::DQuat &out) noexcept {
	if (!q.is_finite()) return false;
	const double m = std::max(std::max(std::abs(q.x()), std::abs(q.y())), std::max(std::abs(q.z()), std::abs(q.w())));
	if (!std::isfinite(m) || m <= 1.0e-12) return false;
	const math::DQuat s(q.x() / m, q.y() / m, q.z() / m, q.w() / m);
	const double l2 = s.length_sq();
	if (!std::isfinite(l2) || l2 <= 0.0) return false;
	const double inv = 1.0 / std::sqrt(l2);
	out = math::DQuat(s.x() * inv, s.y() * inv, s.z() * inv, s.w() * inv);
	return out.is_finite();
}

void refresh_terrain_after_edit(
	WorldCore &core, TerrainEntry &entry, const matter::SpacePos &center, double radius_xz, double pad_y) noexcept {
	const uint32_t t_slot = core.bodies.slot_of(entry.body);
	core.manifold_cache.invalidate_slot(t_slot);
	core.shapes.refresh_bounds(entry.shape);
	sync_single_body_bounds(core, t_slot);
	core.broadphase.optimize();
	if (radius_xz >= 0.0 && pad_y >= 0.0) {
		wake_dynamic_in_bounds(core, spatial::SpaceBounds{center, math::SimdDVec3(radius_xz, pad_y, radius_xz)}, 0.25);
	}
}

} // namespace

// ---- Terrain Soil, Grading, Rut, Plume Scour & Edit Log Ops ----

Result<uint32_t> core_relax_terrain_talus(
	WorldCore &core, TerrainHandle terrain, const WorldPos &center, float radius_m, uint32_t iterations) noexcept {
	TerrainEntry *entry = core.terrains.find(terrain);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	const matter::SpacePos wp = to_space_pos(center);
	if (!wp.is_finite() || !std::isfinite(radius_m) || radius_m < 0.0f) return ErrorCode::InvalidArgument;
	if (!entry->deformable || iterations == 0u) return 0u;
	rebind_terrain_entry(core, terrain, *entry);
	geom::HeightFieldGrid *hf = core.shapes.heightfield_mut(entry->hf_payload);
	if (hf == nullptr || !hf->is_initialized()) return ErrorCode::InvalidState;

	const math::SimdDVec3 rel = wp - entry->origin;
	const math::SimdVec3 hf_origin = hf->origin();
	const math::SimdVec3 scale = hf->cell_scale();
	const double sx = static_cast<double>(scale.x());
	const double sz = static_cast<double>(scale.z());
	const double lx = rel.x() - static_cast<double>(hf_origin.x());
	const double lz = rel.z() - static_cast<double>(hf_origin.z());
	const double r = static_cast<double>(radius_m);
	const int32_t max_gx = static_cast<int32_t>(hf->width() - 1u);
	const int32_t max_gy = static_cast<int32_t>(hf->height() - 1u);
	const int32_t gx_min = std::clamp<int32_t>(static_cast<int32_t>(std::floor((lx - r) / sx)), 0, max_gx);
	const int32_t gx_max = std::clamp<int32_t>(static_cast<int32_t>(std::ceil((lx + r) / sx)), 0, max_gx);
	const int32_t gy_min = std::clamp<int32_t>(static_cast<int32_t>(std::floor((lz - r) / sz)), 0, max_gy);
	const int32_t gy_max = std::clamp<int32_t>(static_cast<int32_t>(std::ceil((lz + r) / sz)), 0, max_gy);

	const float repose_rad = std::clamp(core.materials.get(entry->material).angle_of_repose_rad, 0.0f, kMaxTalusReposeRad);
	const float max_slope = std::tan(repose_rad);
	core.scratch_dirty_terrain.clear();
	const std::size_t dirty = entry->terrain.relax_talus_patch(
		gx_min, gx_max, gy_min, gy_max, max_slope, iterations, &core.scratch_dirty_terrain);
	if (dirty > 0u) {
		refresh_terrain_after_edit(core, *entry, wp, r + std::hypot(sx, sz), std::max(r, 2.0));
	}
	return static_cast<uint32_t>(dirty);
}

Result<uint32_t> core_apply_terrain_level_pad(
	WorldCore &core, TerrainHandle terrain, const WorldPos &center, float radius_m, float blend_width_m,
	float target_height_m, bool harden_pad) noexcept {
	TerrainEntry *entry = core.terrains.find(terrain);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	const matter::SpacePos wp = to_space_pos(center);
	if (!wp.is_finite() || !std::isfinite(radius_m) || radius_m < 0.0f ||
	    !std::isfinite(blend_width_m) || blend_width_m < 0.0f || !std::isfinite(target_height_m)) {
		return ErrorCode::InvalidArgument;
	}
	rebind_terrain_entry(core, terrain, *entry);
	geom::HeightFieldGrid *hf = core.shapes.heightfield_mut(entry->hf_payload);
	if (hf == nullptr || !hf->is_initialized()) return ErrorCode::InvalidState;

	core.scratch_dirty_terrain.clear();
	const terrain::LevelPadResult res = terrain::apply_level_pad(
		*hf, entry->origin, wp, radius_m, blend_width_m, target_height_m, harden_pad,
		&core.scratch_dirty_terrain, terrain, entry->shape);
	if (res.modified) {
		(void)entry->edit_log.record_level_pad(wp, radius_m, blend_width_m, target_height_m, harden_pad);
		const double reach = static_cast<double>(radius_m + blend_width_m);
		refresh_terrain_after_edit(core, *entry, wp, reach, std::max(reach, 4.0));
	}
	return res.dirty_tiles;
}

Result<void> core_carve_terrain_rut(
	WorldCore &core, TerrainHandle terrain, const WorldPos &contact_world, float wheel_width_m, float sinkage_m) noexcept {
	TerrainEntry *entry = core.terrains.find(terrain);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	const matter::SpacePos wp = to_space_pos(contact_world);
	if (!wp.is_finite() || !std::isfinite(wheel_width_m) || wheel_width_m <= 0.0f ||
	    !std::isfinite(sinkage_m) || sinkage_m <= 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	if (!entry->deformable) return Result<void>::success();
	rebind_terrain_entry(core, terrain, *entry);
	geom::HeightFieldGrid *hf = core.shapes.heightfield_mut(entry->hf_payload);
	if (hf == nullptr || !hf->is_initialized()) return ErrorCode::InvalidState;

	core.scratch_dirty_terrain.clear();
	if (terrain::carve_wheel_rut(
		    *hf, entry->origin, wp, wheel_width_m, sinkage_m,
		    &core.scratch_dirty_terrain, terrain, entry->shape)) {
		(void)entry->edit_log.record_rut(wp, wheel_width_m, sinkage_m);
		refresh_terrain_after_edit(core, *entry, wp, -1.0, -1.0);
	}
	return Result<void>::success();
}

Result<PlumeScourReport> core_evaluate_plume_scour(
	WorldCore &core, TerrainHandle terrain, const WorldPos &nozzle_world, Vec3f plume_dir_unit,
	float thrust_n, float nozzle_exit_radius, float dt, bool carve_terrain) noexcept {
	TerrainEntry *entry = core.terrains.find(terrain);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	const matter::SpacePos wp = to_space_pos(nozzle_world);
	if (!wp.is_finite() || !is_finite3f(plume_dir_unit) || !std::isfinite(thrust_n) || thrust_n < 0.0f ||
	    !std::isfinite(nozzle_exit_radius) || nozzle_exit_radius <= 0.0f || !std::isfinite(dt) || dt < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	const math::SimdVec3 dir = to_vec3(plume_dir_unit);
	const float dir_len_sq = dir.length_sq();
	if (dir_len_sq <= 1.0e-12f) return ErrorCode::InvalidArgument;
	const math::SimdVec3 dir_u = dir / std::sqrt(dir_len_sq);

	rebind_terrain_entry(core, terrain, *entry);
	geom::HeightFieldGrid *hf = core.shapes.heightfield_mut(entry->hf_payload);
	if (hf == nullptr || !hf->is_initialized()) return ErrorCode::InvalidState;

	bool has_water = false;
	float water_surface_y = 0.0f;
	fluid::WaterSolver *hit_ws = nullptr;
	for (fluid::WaterSolver &ws : core.waters.dense_span()) {
		if (!ws.is_initialized()) continue;
		const double hx = 0.5 * static_cast<double>(ws.shallow_dim_x()) * static_cast<double>(ws.shallow_cell_size());
		const double hz = 0.5 * static_cast<double>(ws.shallow_dim_z()) * static_cast<double>(ws.shallow_cell_size());
		const math::SimdDVec3 lp = wp - ws.desc().origin;
		if (!lp.is_finite()) continue;
		const double sy_est = static_cast<double>(ws.desc().surface_y);
		double ix = lp.x(), iz = lp.z();
		if (dir_u.y() < -1.0e-4f && lp.y() > sy_est) {
			const double t = (sy_est - lp.y()) / static_cast<double>(dir_u.y());
			ix += static_cast<double>(dir_u.x()) * t;
			iz += static_cast<double>(dir_u.z()) * t;
		}
		if (std::abs(ix) > hx || std::abs(iz) > hz) continue;
		const matter::SpacePos sample_p = ws.desc().origin.translated(math::SimdDVec3(ix, sy_est, iz));
		const fluid::WaterSample wsam = ws.sample_water(sample_p, &core.gravity);
		const double orig_y = static_cast<double>(ws.desc().origin.cy) * matter::kSpaceCellSize + ws.desc().origin.ly;
		const float wy = static_cast<float>(orig_y + static_cast<double>(wsam.surface_y));
		if (!has_water || wy > water_surface_y) {
			has_water = true;
			water_surface_y = wy;
			hit_ws = &ws;
		}
	}

	core.scratch_dirty_terrain.clear();
	const bool allow_carve = carve_terrain && entry->deformable;
	const terrain::PlumeScourResult res = terrain::evaluate_plume_scour(
		wp, dir_u, thrust_n, nozzle_exit_radius, *hf, entry->origin,
		has_water, water_surface_y, dt, allow_carve,
		&core.scratch_dirty_terrain, terrain, entry->shape);
	if (res.hit_water && hit_ws != nullptr && res.impingement_pressure_pa > 0.0f && dt > 0.0f) {
		hit_ws->inject_surface_pressure(
			res.hit_world, std::max(nozzle_exit_radius * 2.5f, 1.5f), res.impingement_pressure_pa, dt);
	}
	if (res.scoured) {
		(void)entry->edit_log.record_plume_scour(
			wp, dir_u, thrust_n, nozzle_exit_radius, has_water, water_surface_y, dt);
		const double reach = std::max(static_cast<double>(nozzle_exit_radius) * 4.0, 2.0);
		refresh_terrain_after_edit(core, *entry, res.hit_world, reach, reach);
	}
	return PlumeScourReport{
		res.hit_terrain || res.hit_water,
		res.hit_water,
		to_world_pos(res.hit_world),
		res.standoff_distance_m,
		res.impingement_pressure_pa,
		res.submerged_depth_m,
		res.spray_flux_kg_s,
		static_cast<float>(res.excavated_volume_m3)};
}

Result<uint32_t> core_export_terrain_edit_log(
	const WorldCore &core, TerrainHandle terrain, std::span<uint8_t> out_bytes) noexcept {
	const TerrainEntry *entry = core.terrains.find(terrain);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	core::AlignedBuffer<uint8_t> buf;
	if (!entry->edit_log.serialize(buf)) return ErrorCode::OutOfMemory;
	if (out_bytes.empty()) return static_cast<uint32_t>(buf.size());
	if (buf.size() > out_bytes.size()) return ErrorCode::OutOfCapacity;
	if (!buf.empty()) std::memcpy(out_bytes.data(), buf.data(), buf.size());
	return static_cast<uint32_t>(buf.size());
}

Result<void> core_replay_terrain_edit_log(
	WorldCore &core, TerrainHandle terrain, std::span<const uint8_t> in_bytes) noexcept {
	TerrainEntry *entry = core.terrains.find(terrain);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	if (!entry->edit_log.deserialize(in_bytes)) return ErrorCode::InvalidArgument;
	rebind_terrain_entry(core, terrain, *entry);
	geom::HeightFieldGrid *hf = core.shapes.heightfield_mut(entry->hf_payload);
	if (hf == nullptr || !hf->is_initialized()) return ErrorCode::InvalidState;
	core.scratch_dirty_terrain.clear();
	(void)entry->edit_log.replay(*hf, entry->terrain, entry->origin, &core.scratch_dirty_terrain);
	if (!core.scratch_dirty_terrain.empty()) {
		const uint32_t t_slot = core.bodies.slot_of(entry->body);
		core.manifold_cache.invalidate_slot(t_slot);
		core.shapes.refresh_bounds(entry->shape);
		sync_single_body_bounds(core, t_slot);
		core.broadphase.optimize();
		wake_dynamic_in_bounds(core, compute_body_space_bounds(core, t_slot), 0.25);
	}
	return Result<void>::success();
}

// ---- Spherical Planetary Terrain Ops ----

Result<TerrainHandle> core_create_spherical_terrain(
	WorldCore &core, const WorldPos &center, double radius_m, uint32_t face_res, MaterialId material) noexcept {
	const matter::SpacePos c = to_space_pos(center);
	if (!c.is_finite() || !std::isfinite(radius_m) || radius_m <= 0.0 ||
	    face_res < geom::SphericalHeightField::kMinFaceResolution ||
	    face_res > geom::SphericalHeightField::kMaxFaceResolution ||
	    !core.materials.is_valid(material)) {
		return ErrorCode::InvalidArgument;
	}
	geom::SphericalTerrainConfig cfg{radius_m, face_res, 10000.0f};
	geom::SphericalHeightField field;
	if (const Result<void> r = field.init(cfg); !r.ok()) return r.error();
	const uint64_t rev = field.revision();
	auto sh_res = core.shapes.add_spherical_terrain(std::move(field));
	if (!sh_res.ok()) return sh_res.error();
	const ShapeHandle shape = sh_res.value();
	const geom::ShapeRecord *srec = core.shapes.find(shape);
	const uint32_t payload_index = (srec != nullptr) ? srec->payload_index : kInvalidIndex;
	BodyDesc bd{};
	bd.position = center;
	bd.shape = shape;
	bd.material = material;
	bd.motion_type = MotionType::Static;
	bd.start_active = false;
	auto body_res = core_create_body(core, bd);
	if (!body_res.ok()) {
		(void)core.shapes.remove(shape);
		return body_res.error();
	}
	const BodyHandle body = body_res.value();
	SphericalTerrainEntry entry{shape, body, payload_index, c, radius_m, material, rev};
	auto th = core.spherical_terrains.insert(std::move(entry));
	if (!th.ok()) {
		(void)core_destroy_body(core, body);
		(void)core.shapes.remove(shape);
		return th.error();
	}
	core.broadphase.optimize();
	return tag_spherical_terrain(th.value());
}

Result<double> core_sample_spherical_terrain_altitude(
	const WorldCore &core, TerrainHandle terrain, const WorldPos &world_pos) noexcept {
	const SphericalTerrainEntry *entry = core.spherical_terrains.find(untag_spherical_terrain(terrain));
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	const matter::SpacePos wp = to_space_pos(world_pos);
	if (!wp.is_finite()) return ErrorCode::InvalidArgument;
	const math::SimdDVec3 rel = wp - entry->center;
	const double r = rel.length();
	if (!std::isfinite(r) || r <= 1.0e-12) return ErrorCode::InvalidArgument;
	const geom::SphericalHeightField *sf = core.shapes.spherical_terrain(entry->payload_index);
	if (sf == nullptr) return ErrorCode::InvalidState;
	return r - sf->sample_radius(rel / r);
}

Result<CraterReport> core_apply_spherical_terrain_crater(
	WorldCore &core, TerrainHandle terrain, const WorldPos &world_point, float kinetic_energy_j, float footprint_radius) noexcept {
	SphericalTerrainEntry *entry = core.spherical_terrains.find(untag_spherical_terrain(terrain));
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	const matter::SpacePos wp = to_space_pos(world_point);
	if (!wp.is_finite() || !std::isfinite(kinetic_energy_j) || kinetic_energy_j < 0.0f ||
	    !std::isfinite(footprint_radius) || footprint_radius < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	if (kinetic_energy_j <= 0.0f) return CraterReport{};
	const math::SimdDVec3 rel = wp - entry->center;
	const double dist = rel.length();
	if (!std::isfinite(dist) || dist <= 1.0e-12) return ErrorCode::InvalidArgument;
	geom::SphericalHeightField *sf = core.shapes.spherical_terrain_mut(entry->payload_index);
	if (sf == nullptr) return ErrorCode::InvalidState;

	const matter::PhysicsMaterial &mat = core.materials.get(entry->material);
	const float yield_pa = std::max(mat.hardness, 1.0f);
	const float energy_r = 0.25f * std::cbrt(kinetic_energy_j / yield_pa);
	const double rf = static_cast<double>(footprint_radius);
	const double max_r = std::max(1.0, entry->radius_m * 0.25);
	const double min_r = std::min(rf, max_r);
	const double radius = std::clamp(std::max(rf, static_cast<double>(energy_r)), min_r, max_r);
	const double depth = std::clamp(0.5 * 0.35 * (radius + static_cast<double>(energy_r)), 0.0, std::max(0.5, entry->radius_m * 0.1));
	if (radius <= 0.0 || depth <= 0.0) return CraterReport{};

	const geom::SphericalCraterResult cr = sf->carve_crater(rel / dist, radius, depth);
	entry->revision = cr.revision;
	const uint32_t t_slot = core.bodies.slot_of(entry->body);
	if (t_slot != kInvalidIndex) {
		core.manifold_cache.invalidate_slot(t_slot);
		core.shapes.refresh_bounds(entry->shape);
		sync_single_body_bounds(core, t_slot);
		core.broadphase.optimize();
	} else {
		core.shapes.refresh_bounds(entry->shape);
	}
	wake_dynamic_in_bounds(
		core, spatial::SpaceBounds{wp, math::SimdDVec3::splat(radius * 1.5 + 4.0)}, 0.5);
	return CraterReport{
		cr.modified_vertices > 0u,
		static_cast<float>(cr.crater_radius_m),
		static_cast<float>(cr.crater_depth_m),
		cr.excavated_volume_m3,
		0.0,
		cr.modified_vertices,
		cr.revision};
}

// ---- Aero Wake Occlusion & Analytic Orbital Rails ----

float core_evaluate_wake_occlusion(const WorldCore &core, BodyHandle target, Vec3f flow_dir_world) noexcept {
	const uint32_t slot = core.bodies.slot_of(target);
	if (slot == kInvalidIndex || !is_finite3f(flow_dir_world)) return 1.0f;
	return fluid::evaluate_body_wake_occlusion(slot, to_vec3(flow_dir_world), core.bodies, core.shapes, core.broadphase);
}

Result<FrozenCoastReport> core_freeze_body_to_rails(
	const WorldCore &core, BodyHandle body, const WorldPos &primary_pos, Vec3d primary_vel) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	const matter::SpacePos p_pos = to_space_pos(primary_pos);
	if (!is_safe_space_pos(p_pos) || !is_safe_query_vec3d(primary_vel)) return ErrorCode::InvalidArgument;
	const matter::FrozenCoastState st = matter::freeze_body_to_rails(
		core.bodies.positions()[slot], core.bodies.linear_velocities()[slot],
		core.bodies.rotations()[slot], core.bodies.angular_velocities()[slot],
		p_pos, to_dvec3(primary_vel));
	return FrozenCoastReport{
		primary_pos, primary_vel, to_vec3d(st.rel_pos), to_vec3d(st.rel_vel),
		to_quatd(st.rotation), to_vec3d(st.omega)};
}

Result<void> core_thaw_body_from_rails(
	WorldCore &core, BodyHandle body, const FrozenCoastReport &state, double dt, double mu_gm,
	const WorldPos &primary_pos_end, Vec3d primary_vel_end) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	const matter::SpacePos p_end = to_space_pos(primary_pos_end);
	math::DQuat rot_in = math::DQuat::identity();
	if (!std::isfinite(dt) || !std::isfinite(mu_gm) || !is_safe_space_pos(p_end) ||
	    !is_safe_query_vec3d(primary_vel_end) || !is_safe_query_vec3d(state.rel_pos) ||
	    !is_safe_query_vec3d(state.rel_vel) || !is_safe_query_vec3d(state.angular_velocity) ||
	    !try_normalize_dquat(to_dquat(state.rotation), rot_in)) {
		return ErrorCode::InvalidArgument;
	}
	const matter::FrozenCoastState st{
		to_dvec3(state.rel_pos), to_dvec3(state.rel_vel), rot_in, to_dvec3(state.angular_velocity)};
	matter::SpacePos out_pos{};
	math::SimdDVec3 out_vel{}, out_omega{};
	math::DQuat out_rot = math::DQuat::identity();
	const Result<void> res = matter::thaw_rails_to_body(
		st, dt, mu_gm, p_end, to_dvec3(primary_vel_end), out_pos, out_vel, out_rot, out_omega);
	if (!res.ok()) return res.error();

	const spatial::SpaceBounds old_bounds = compute_body_space_bounds(core, slot);
	core.bodies.positions()[slot] = out_pos;
	core.bodies.linear_velocities()[slot] = out_vel;
	core.bodies.rotations()[slot] = out_rot;
	core.bodies.angular_velocities()[slot] = out_omega;
	(void)core.bodies.activate(body);
	sync_single_body_bounds(core, slot);
	core.broadphase.optimize();
	wake_dynamic_in_bounds(core, old_bounds, 0.15);
	wake_dynamic_in_bounds(core, compute_body_space_bounds(core, slot), 0.15);
	return Result<void>::success();
}

// ---- Extended Spatial Query Ops ----

uint32_t core_ray_cast_all(
	const WorldCore &core, const WorldPos &origin, Vec3d direction, double max_distance,
	const QueryFilterDesc &filter, std::span<RayHitReport> out_hits) noexcept {
	if (!is_finite3d(direction) || !std::isfinite(max_distance) || max_distance <= 0.0) return 0u;
	const math::SimdDVec3 dir = to_dvec3(direction);
	if (dir.length_sq() <= 1.0e-24) return 0u;
	const spatial::SpaceRay ray{to_space_pos(origin), dir.normalized(), max_distance};
	const spatial::QueryFilter qf = to_query_filter(filter);
	const auto sensors = core.bodies.is_sensor_flags();
	core::AlignedBuffer<uint32_t> cands;
	core.broadphase.query_ray(ray, qf, [&](uint32_t slot) noexcept {
		if (!filter.include_sensors && slot < sensors.size() && sensors[slot] != 0u) return;
		(void)cands.try_push_back(slot);
	});
	if (cands.empty()) return 0u;
	core::AlignedBuffer<spatial::SpaceRayHit> hits;
	spatial::QueryEngine::ray_cast_all(ray, qf, core.bodies, core.shapes, cands.span(), hits);
	if (out_hits.empty()) return static_cast<uint32_t>(hits.size());
	const uint32_t n = static_cast<uint32_t>(std::min(hits.size(), out_hits.size()));
	for (uint32_t i = 0u; i < n; ++i) {
		const spatial::SpaceRayHit &h = hits[i];
		out_hits[i] = RayHitReport{true, h.t, h.body, h.sub_shape, h.material_id, to_world_pos(h.point), to_vec3f(h.normal)};
	}
	return n;
}

RayHitReport core_shape_cast_capsule(
	const WorldCore &core, const WorldPos &origin, Quatd rotation, float half_height, float radius,
	Vec3d displacement, const QueryFilterDesc &filter) noexcept {
	RayHitReport out{};
	math::DQuat rot = math::DQuat::identity();
	if (!try_normalize_dquat(to_dquat(rotation), rot) ||
	    !std::isfinite(half_height) || half_height < 0.0f ||
	    !std::isfinite(radius) || radius <= 0.0f || !is_finite3d(displacement)) {
		return out;
	}
	const matter::SpacePos start = to_space_pos(origin);
	const math::SimdDVec3 disp = to_dvec3(displacement);
	const geom::ConvexPrimitive cap = geom::ConvexPrimitive::make_capsule(half_height, radius);
	const spatial::SpaceBounds start_bounds = spatial::SpaceBounds::from_local_bounds(start, rot, geom::local_bounds(cap));
	const spatial::QueryFilter qf = to_query_filter(filter);
	double max_t = 1.0;
	core::AlignedBuffer<uint32_t> cands;
	core.broadphase.query_swept_aabb(start_bounds, disp, qf, max_t,
		[&](uint32_t slot, double &) noexcept { (void)cands.try_push_back(slot); });
	if (cands.empty()) return out;
	const spatial::CcdHit hit = spatial::QueryEngine::shape_cast_closest(
		cap, start, rot, disp, qf, core.bodies, core.shapes, cands.span());
	if (!hit.hit) return out;
	const BodyHandle bh = (hit.slot_b < core.bodies.size()) ? core.bodies.handle_at_slot(hit.slot_b) : BodyHandle::invalid();
	const MaterialId mat = (hit.material_id != kInvalidIndex)
		? hit.material_id
		: ((hit.slot_b < core.bodies.size()) ? core.bodies.materials()[hit.slot_b] : kDefaultMaterialId);
	return RayHitReport{
		true, static_cast<double>(hit.toi) * disp.length(), bh, hit.sub_b, mat,
		to_world_pos(hit.contact_point), to_vec3f(hit.normal)};
}

uint32_t core_overlap_sphere_detailed(
	const WorldCore &core, const WorldPos &center, double radius, const QueryFilterDesc &filter,
	std::span<OverlapHitReport> out_hits) noexcept {
	if (!std::isfinite(radius) || radius < 0.0) return 0u;
	const matter::SpacePos c = to_space_pos(center);
	const spatial::QueryFilter qf = to_query_filter(filter);
	const auto sensors = core.bodies.is_sensor_flags();
	core::AlignedBuffer<uint32_t> cands;
	core.broadphase.query_sphere(c, radius, qf, [&](uint32_t slot) noexcept {
		if (!filter.include_sensors && slot < sensors.size() && sensors[slot] != 0u) return;
		(void)cands.try_push_back(slot);
	});
	if (cands.empty()) return 0u;
	core::AlignedBuffer<spatial::DetailedOverlapHit> hits;
	spatial::QueryEngine::overlap_sphere_detailed(c, radius, qf, core.bodies, core.shapes, cands.span(), hits);
	if (out_hits.empty()) return static_cast<uint32_t>(hits.size());
	const uint32_t n = static_cast<uint32_t>(std::min(hits.size(), out_hits.size()));
	for (uint32_t i = 0u; i < n; ++i) {
		const spatial::DetailedOverlapHit &h = hits[i];
		out_hits[i] = OverlapHitReport{h.body, h.sub_shape, h.material_id, to_world_pos(h.point), to_vec3f(h.normal), h.penetration};
	}
	return n;
}

uint32_t core_overlap_capsule(
	const WorldCore &core, const WorldPos &a, const WorldPos &b, double radius,
	const QueryFilterDesc &filter, std::span<OverlapHitReport> out_hits) noexcept {
	if (!std::isfinite(radius) || radius < 0.0) return 0u;
	const matter::SpacePos ap = to_space_pos(a);
	const matter::SpacePos bp = to_space_pos(b);
	if (!ap.is_finite() || !bp.is_finite()) return 0u;
	const math::SimdDVec3 d = bp - ap;
	const spatial::SpaceBounds qb{ap.translated(d * 0.5), d.abs() * 0.5 + math::SimdDVec3::splat(radius)};
	const spatial::QueryFilter qf = to_query_filter(filter);
	const auto sensors = core.bodies.is_sensor_flags();
	core::AlignedBuffer<uint32_t> cands;
	core.broadphase.query_aabb(qb, qf, [&](uint32_t slot) noexcept {
		if (!filter.include_sensors && slot < sensors.size() && sensors[slot] != 0u) return;
		(void)cands.try_push_back(slot);
	});
	if (cands.empty()) return 0u;
	core::AlignedBuffer<spatial::DetailedOverlapHit> hits;
	spatial::QueryEngine::overlap_capsule(ap, bp, radius, qf, core.bodies, core.shapes, cands.span(), hits);
	if (out_hits.empty()) return static_cast<uint32_t>(hits.size());
	const uint32_t n = static_cast<uint32_t>(std::min(hits.size(), out_hits.size()));
	for (uint32_t i = 0u; i < n; ++i) {
		const spatial::DetailedOverlapHit &h = hits[i];
		out_hits[i] = OverlapHitReport{h.body, h.sub_shape, h.material_id, to_world_pos(h.point), to_vec3f(h.normal), h.penetration};
	}
	return n;
}

ClosestPointReport core_closest_point(
	const WorldCore &core, const WorldPos &probe, double max_radius, const QueryFilterDesc &filter) noexcept {
	ClosestPointReport out{};
	if (!std::isfinite(max_radius) || max_radius < 0.0) return out;
	const matter::SpacePos p = to_space_pos(probe);
	if (!p.is_finite()) return out;
	const spatial::QueryFilter qf = to_query_filter(filter);
	core::AlignedBuffer<uint32_t> cands;
	core.broadphase.query_sphere(p, max_radius, qf, [&](uint32_t slot) noexcept { (void)cands.try_push_back(slot); });
	if (cands.empty()) return out;
	const spatial::ClosestPointHit h = spatial::QueryEngine::closest_point_closest(
		p, max_radius, qf, core.bodies, core.shapes, cands.span());
	if (!h.hit) return out;
	return ClosestPointReport{true, h.distance, h.body, h.sub_shape, h.material_id, to_world_pos(h.point), to_vec3f(h.normal)};
}

Result<SubmergedVolumeReport> core_compute_shape_submerged_volume(
	const WorldCore &core, ShapeHandle shape, const WorldPose &pose,
	const WorldPos &surface_point, Vec3d surface_normal) noexcept {
	if (!core.shapes.is_alive(shape)) return ErrorCode::InvalidHandle;
	const matter::SpacePos pos = to_space_pos(pose.position);
	const matter::SpacePos sp = to_space_pos(surface_point);
	const math::DQuat rot = to_dquat(pose.rotation);
	const math::SimdDVec3 n = to_dvec3(surface_normal);
	const double rot_sq = rot.length_sq(), n_sq = n.length_sq();
	if (!pos.is_finite() || !sp.is_finite() || !rot.is_finite() || !std::isfinite(rot_sq) || rot_sq <= 0.0 ||
	    !n.is_finite() || !std::isfinite(n_sq) || n_sq <= 1.0e-24) {
		return ErrorCode::InvalidArgument;
	}
	const geom::SubmergedVolumeResult r = geom::compute_shape_submerged_volume(
		core.shapes, shape, rot, sp - pos, n);
	return SubmergedVolumeReport{r.total_volume_m3, r.submerged_volume_m3, to_vec3d(r.cob_rel)};
}

Result<SubmergedVolumeReport> core_compute_body_submerged_volume(
	const WorldCore &core, BodyHandle body,
	const WorldPos &surface_point, Vec3d surface_normal) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	const matter::SpacePos sp = to_space_pos(surface_point);
	const math::SimdDVec3 n = to_dvec3(surface_normal);
	const double n_sq = n.length_sq();
	if (!sp.is_finite() || !n.is_finite() || !std::isfinite(n_sq) || n_sq <= 1.0e-24) {
		return ErrorCode::InvalidArgument;
	}
	const ShapeHandle sh = core.bodies.shapes()[slot];
	const matter::SpacePos pos = core.bodies.positions()[slot];
	const math::DQuat rot = core.bodies.rotations()[slot];
	const geom::SubmergedVolumeResult r = geom::compute_shape_submerged_volume(
		core.shapes, sh, rot, sp - pos, n);
	return SubmergedVolumeReport{r.total_volume_m3, r.submerged_volume_m3, to_vec3d(r.cob_rel)};
}

} // namespace boil::world

// Boil Physics Engine — Layer 6 Universal Physics World Operations
// SPDX-License-Identifier: MIT

#include "L6_world/world_impl.hpp"
#include "L6_world/domain_stage.hpp"
#include "L3_matter/relativity.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace boil::world {

namespace {

[[nodiscard]] inline bool is_finite3f(Vec3f v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline bool is_finite3d(Vec3d v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] bool validate_aero_surface_desc(const AeroSurfaceDesc &s) noexcept {
	if (!is_finite3f(s.local_cp) || !is_finite3f(s.local_normal) || !is_finite3f(s.local_chord)) {
		return false;
	}
	const float vals[] = {
		s.area, s.cl_slope, s.stall_angle_rad, s.cd0, s.aspect_ratio,
		s.oswald_efficiency, s.control_deflection_rad, s.control_effectiveness,
		s.cm0, s.chord_len, s.cd_flat_plate, s.alpha0_rad, s.cmq, s.downwash_factor};
	for (const float v : vals) {
		if (!std::isfinite(v)) return false;
	}
	return s.area >= 0.0f && s.cd0 >= 0.0f && s.cd_flat_plate >= 0.0f;
}

[[nodiscard]] bool validate_fem_solid_desc(const FemSolidDesc &d) noexcept {
	const float vals[] = {
		d.youngs_modulus_pa, d.poissons_ratio, d.density_kg_m3, d.yield_stress_pa,
		d.hardening_modulus, d.damping, d.max_plastic_strain, d.floor_y};
	for (const float v : vals) {
		if (!std::isfinite(v)) return false;
	}
	return d.youngs_modulus_pa >= 0.0f && d.poissons_ratio >= 0.0f && d.poissons_ratio < 0.5f &&
	       d.density_kg_m3 > 0.0f && d.yield_stress_pa >= 0.0f && d.hardening_modulus >= 0.0f &&
	       d.damping >= 0.0f && d.max_plastic_strain >= 0.0f;
}

} // namespace

// ---- Material Rolling & Spin Friction ----

Result<void> core_set_material_rolling_spin(
	WorldCore &core, MaterialId mat, float friction_rolling, float friction_spin) noexcept {
	if (!std::isfinite(friction_rolling) || friction_rolling < 0.0f ||
	    !std::isfinite(friction_spin) || friction_spin < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	const matter::PhysicsMaterial *cur = core.materials.find(mat);
	if (cur == nullptr) return ErrorCode::NotFound;
	matter::PhysicsMaterial updated = *cur;
	updated.friction_rolling = friction_rolling;
	updated.friction_spin = friction_spin;
	return core.materials.update_material(mat, updated);
}

// ---- Extended Aerodynamics & Atmospheric Physics ----

Result<uint32_t> core_add_aero_surface_ex(WorldCore &core, const AeroSurfaceDesc &surface) noexcept {
	if (!core.has_atmosphere) return ErrorCode::InvalidState;
	const uint32_t slot = core.bodies.slot_of(surface.body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (!validate_aero_surface_desc(surface)) return ErrorCode::InvalidArgument;

	fluid::AeroSurface as{};
	as.body_slot = slot;
	as.local_cp = to_vec3(surface.local_cp);
	as.local_normal = to_vec3(surface.local_normal);
	as.local_chord_axis = to_vec3(surface.local_chord);
	as.area = surface.area;
	as.cl_slope = surface.cl_slope;
	as.stall_angle_rad = surface.stall_angle_rad;
	as.cd0 = surface.cd0;
	as.aspect_ratio = surface.aspect_ratio;
	as.oswald_efficiency = surface.oswald_efficiency;
	as.cd_flat_plate = surface.cd_flat_plate;
	as.control_deflection_rad = surface.control_deflection_rad;
	as.control_effectiveness = surface.control_effectiveness;
	as.cm0 = surface.cm0;
	as.chord_len = surface.chord_len;
	as.alpha0_rad = surface.alpha0_rad;
	as.cmq = surface.cmq;
	as.cl_slope_is_section_2d = surface.cl_slope_is_section_2d;
	as.downwash_source_surface = surface.downwash_source_surface;
	as.downwash_factor = surface.downwash_factor;

	auto res = core.air.add_aero_surface(as);
	if (!res.ok()) return res.error();
	if (const ErrorCode err = core.aero_meta.try_push_back(AeroSurfaceMeta{res.value(), surface.body});
	    err != ErrorCode::Ok) {
		as.body_slot = kInvalidIndex;
		as.area = 0.0f;
		(void)core.air.set_aero_surface(res.value(), as);
		return err;
	}
	return res.value();
}

AeroSurfaceDiagReport core_get_aero_surface_diag(const WorldCore &core, uint32_t surface_index) noexcept {
	AeroSurfaceDiagReport out{};
	if (!core.has_atmosphere || surface_index >= core.air.aero_surface_count()) return out;
	if (core.air.aero_surfaces()[surface_index].body_slot == kInvalidIndex) return out;
	const fluid::AeroSurfaceDiagnostics d = core.air.surface_diagnostics(surface_index);
	out.force_world = to_vec3d(d.force_world);
	out.lift_world = to_vec3d(d.lift_world);
	out.drag_world = to_vec3d(d.drag_world);
	out.cl = d.cl;
	out.cd = d.cd;
	out.aoa_rad = d.aoa_rad;
	out.q_dyn = d.q_dyn;
	out.valid = true;
	return out;
}

Result<void> core_set_body_air_params(
	WorldCore &core, BodyHandle body, const AirBodyParamsDesc &params) noexcept {
	if (!core.bodies.is_alive(body)) return ErrorCode::InvalidHandle;
	if (!std::isfinite(params.fuselage_bluff_drag_scale) || params.fuselage_bluff_drag_scale < 0.0f ||
	    !std::isfinite(params.magnus_coeff) || params.magnus_coeff < 0.0f ||
	    !std::isfinite(params.buoyancy_volume_m3) || params.buoyancy_volume_m3 < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	return core.air.set_body_air_params(
		body,
		fluid::AirBodyParams{
			params.fuselage_bluff_drag_scale,
			params.magnus_coeff,
			params.buoyancy_volume_m3,
			params.use_compressible_drag});
}

Result<void> core_configure_air_physics(
	WorldCore &core, uint8_t model, double lapse_rate, double tropopause_m, double surface_g,
	bool wake_proj, bool comp_drag, bool two_way_wake, bool air_buoyancy) noexcept {
	if (!core.has_atmosphere) return ErrorCode::InvalidState;
	if (model > static_cast<uint8_t>(fluid::AtmosphereModel::HydrostaticLapse) ||
	    !std::isfinite(lapse_rate) || lapse_rate < 0.0 ||
	    !std::isfinite(tropopause_m) || tropopause_m < 0.0 ||
	    !std::isfinite(surface_g) || surface_g < 0.0) {
		return ErrorCode::InvalidArgument;
	}
	fluid::AtmosphereDesc ad = core.air.atmosphere();
	const bool wake_proj_changed = (ad.enable_wake_pressure_projection != wake_proj);
	ad.model = static_cast<fluid::AtmosphereModel>(model);
	ad.lapse_rate_k_per_m = lapse_rate;
	ad.tropopause_altitude_m = tropopause_m;
	ad.surface_gravity_m_s2 = surface_g;
	ad.enable_wake_pressure_projection = wake_proj;
	ad.enable_compressible_bluff_drag = comp_drag;
	ad.enable_two_way_wake_reaction = two_way_wake;
	ad.enable_air_buoyancy = air_buoyancy;

	core.air.set_atmosphere(ad);
	if (wake_proj_changed && core.air.has_wake_grid()) {
		return core.air.reconfigure_wake(wake_proj, ad.wake_jacobi_iterations);
	}
	return Result<void>::success();
}

Result<void> core_measure_air_wake_divergence(
	const WorldCore &core, float &out_pre_rms, float &out_post_rms) noexcept {
	out_pre_rms = 0.0f;
	out_post_rms = 0.0f;
	if (!core.has_atmosphere) return ErrorCode::InvalidState;
	core.air.measure_wake_divergence(out_pre_rms, out_post_rms);
	return Result<void>::success();
}

// ---- Water Added Mass & Inertia ----

Result<void> core_set_water_auto_added_mass(WorldCore &core, FluidHandle water, bool enabled) noexcept {
	fluid::WaterSolver *ws = core.waters.find(water);
	if (ws == nullptr) return ErrorCode::InvalidHandle;
	ws->set_auto_added_mass(enabled);
	return Result<void>::success();
}

Result<void> core_set_body_added_inertia(
	WorldCore &core, FluidHandle water, BodyHandle body, Vec3f added_inertia_diag, bool use_auto) noexcept {
	fluid::WaterSolver *ws = core.waters.find(water);
	if (ws == nullptr) return ErrorCode::InvalidHandle;
	if (!core.bodies.is_alive(body)) return ErrorCode::InvalidHandle;
	if (!is_finite3f(added_inertia_diag) ||
	    added_inertia_diag.x < 0.0f || added_inertia_diag.y < 0.0f || added_inertia_diag.z < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	fluid::BuoyancyBodyParams p{};
	if (const fluid::BuoyancyBodyParams *prev = ws->body_buoyancy_params(body); prev != nullptr) {
		p = *prev;
	}
	p.added_inertia_diag = to_vec3(added_inertia_diag);
	p.auto_added_mass_mode = use_auto ? uint8_t{2u} : uint8_t{1u};
	return ws->set_body_buoyancy_params(body, p);
}

// ---- Soft Body Adiabatic Gas, Tearing & Water Buoyancy ----

Result<void> core_set_soft_body_adiabatic_gas(
	WorldCore &core, SoftBodyHandle sb, bool enabled, float gamma, float base_pressure_pa, float ambient_pa) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (!std::isfinite(gamma) || gamma <= 0.0f ||
	    !std::isfinite(base_pressure_pa) || base_pressure_pa < 0.0f ||
	    !std::isfinite(ambient_pa) || ambient_pa < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	soft::SoftBodyConfig cfg = sim->config();
	cfg.adiabatic_gas = enabled;
	cfg.gas_gamma = gamma;
	cfg.pressure_pa = base_pressure_pa;
	cfg.gas_ambient_pressure_pa = ambient_pa;
	sim->set_config(cfg);
	return Result<void>::success();
}

Result<void> core_set_soft_body_tear_strain(
	WorldCore &core, SoftBodyHandle sb, float break_strain) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (!std::isfinite(break_strain) || break_strain < 0.0f) return ErrorCode::InvalidArgument;
	sim->set_edge_tear_strain(break_strain);
	return Result<void>::success();
}

uint32_t core_soft_body_torn_edge_count(const WorldCore &core, SoftBodyHandle sb) noexcept {
	const soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	return (sim != nullptr) ? sim->torn_edge_count() : 0u;
}

Result<void> core_set_soft_body_water_buoyancy(
	WorldCore &core, SoftBodyHandle sb, float vol_per_kg, float water_drag) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (!std::isfinite(vol_per_kg) || vol_per_kg < 0.0f ||
	    !std::isfinite(water_drag) || water_drag < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	soft::SoftBodyConfig cfg = sim->config();
	cfg.buoyancy_volume_per_kg = vol_per_kg;
	cfg.water_drag = water_drag;
	sim->set_config(cfg);
	return Result<void>::success();
}

// ---- Continuum FEM Solids ----

Result<FemSolidHandle> core_create_fem_box(
	WorldCore &core, const WorldPos &origin, uint32_t nx, uint32_t ny, uint32_t nz,
	Vec3f half_extents, const FemSolidDesc &desc) noexcept {
	const matter::SpacePos orig = to_space_pos(origin);
	if (!orig.is_finite() || nx == 0u || ny == 0u || nz == 0u || nx > 64u || ny > 64u || nz > 64u || !is_finite3f(half_extents) ||
	    half_extents.x <= 0.0f || half_extents.y <= 0.0f || half_extents.z <= 0.0f ||
	    !validate_fem_solid_desc(desc)) {
		return ErrorCode::InvalidArgument;
	}
	soft::FemMaterialDesc mat{};
	mat.youngs_modulus_pa = desc.youngs_modulus_pa;
	mat.poissons_ratio = desc.poissons_ratio;
	mat.density_kg_m3 = desc.density_kg_m3;
	mat.yield_stress_pa = desc.yield_stress_pa;
	mat.hardening_modulus = desc.hardening_modulus;
	mat.damping = desc.damping;
	mat.max_plastic_strain = desc.max_plastic_strain;

	soft::FemSolidConfig cfg{};
	cfg.substeps = (desc.substeps > 0u) ? desc.substeps : 8u;
	cfg.has_floor = desc.has_floor;
	cfg.floor_y = desc.floor_y;
	cfg.gravity = core.gravity.acceleration_at(orig).to_vec3f();

	soft::FemSolidSim sim;
	sim.set_config(cfg);
	if (const Result<void> r = sim.build_box_grid(orig, nx, ny, nz, to_vec3(half_extents), mat, desc.pin_min_x);
	    !r.ok()) {
		return r.error();
	}
	return core.fem_solids.insert(std::move(sim));
}

Result<void> core_fem_apply_impulse_sphere(
	WorldCore &core, FemSolidHandle fem, Vec3f local_center, float radius, Vec3f impulse) noexcept {
	soft::FemSolidSim *sim = core.fem_solids.find(fem);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (!is_finite3f(local_center) || !is_finite3f(impulse) || !std::isfinite(radius) || radius <= 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	(void)sim->apply_impulse_sphere(to_vec3(local_center), radius, to_vec3(impulse));
	return Result<void>::success();
}

Result<uint32_t> core_fem_get_vertices(
	const WorldCore &core, FemSolidHandle fem, std::span<Vec3f> out_local_pos) noexcept {
	const soft::FemSolidSim *sim = core.fem_solids.find(fem);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	const auto px = sim->pos_x(), py = sim->pos_y(), pz = sim->pos_z();
	const uint32_t n = static_cast<uint32_t>(std::min<std::size_t>(px.size(), out_local_pos.size()));
	for (uint32_t i = 0u; i < n; ++i) {
		out_local_pos[i] = Vec3f{px[i], py[i], pz[i]};
	}
	return n;
}

Result<FemSolidStatsReport> core_fem_get_stats(const WorldCore &core, FemSolidHandle fem) noexcept {
	const soft::FemSolidSim *sim = core.fem_solids.find(fem);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	return FemSolidStatsReport{
		sim->vertex_count(),
		sim->tet_count(),
		sim->max_plastic_strain(),
		sim->mean_plastic_strain(),
		static_cast<double>(sim->elastic_energy_j())};
}

bool core_destroy_fem_solid(WorldCore &core, FemSolidHandle fem) noexcept {
	return core.fem_solids.erase(fem);
}

// ---- Terrain Kinetic Impact Ablation & Crater Threshold ----

Result<void> core_set_terrain_crater_threshold(
	WorldCore &core, TerrainHandle terrain, float energy_threshold_j) noexcept {
	TerrainEntry *entry = core.terrains.find(terrain);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	if (!std::isfinite(energy_threshold_j) || energy_threshold_j < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	entry->params.energy_threshold_j = energy_threshold_j;
	entry->terrain.set_params(entry->params);
	return Result<void>::success();
}

Result<void> core_set_terrain_auto_ablation(
	WorldCore &core, TerrainHandle terrain, bool enabled, float threshold_j, float efficiency) noexcept {
	TerrainEntry *entry = core.terrains.find(terrain);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	if (!std::isfinite(threshold_j) || threshold_j < 0.0f ||
	    !std::isfinite(efficiency) || efficiency < 0.0f || efficiency > 0.5f) {
		return ErrorCode::InvalidArgument;
	}
	terrain::AblationConfig cfg = entry->terrain.ablation_config();
	cfg.peel_energy_threshold_j = static_cast<double>(threshold_j);
	cfg.kinetic_coupling_efficiency = static_cast<double>(efficiency);
	entry->terrain.set_auto_ablation(enabled, cfg);
	return Result<void>::success();
}

uint32_t core_terrain_auto_ejecta_count(const WorldCore &core) noexcept {
	return core.auto_ejecta_count;
}

static void spawn_ablation_chunks(
	WorldCore &core, TerrainEntry &te, std::size_t ti, const matter::SpacePos &wp,
	const math::SimdDVec3 &surf_n, uint32_t imp_slot, double v_in, uint64_t seed, bool &spawned_any) noexcept {
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	if (imp_slot >= core.bodies.size() || core.bodies.motion_types()[imp_slot] != kDynamic || core.bodies.inv_masses()[imp_slot] <= 0.0f) return;
	const double imp_mass = 1.0 / static_cast<double>(core.bodies.inv_masses()[imp_slot]);
	const geom::ShapeRecord *rec = core.shapes.find(core.bodies.shapes()[imp_slot]);
	const double imp_r = (rec != nullptr && rec->local_bounds.is_valid())
		? static_cast<double>(std::max({0.1f, rec->local_bounds.half_extents().x(), rec->local_bounds.half_extents().y(), rec->local_bounds.half_extents().z()})) : 0.5;
	matter::EjectaSpawn spawns[12]{};
	rebind_terrain_entry(core, core.terrains.handle_at(ti), te);
	const terrain::AblationResult res = te.terrain.evaluate_impact_ablation(wp, surf_n, surf_n * (-v_in), imp_mass, imp_r, te.material, seed, spawns);
	const uint32_t t_slot = core.bodies.slot_of(te.body);
	if (te.deformable && t_slot != kInvalidIndex) {
		bool carved = false;
		for (const matter::ImpactEvent &prev : core.scratch_impacts) if (prev.terrain_slot == t_slot && prev.impactor_slot == imp_slot) { carved = true; break; }
		for (const matter::ImpactEvent &prev : core.scratch_ccd_impacts) if (prev.terrain_slot == t_slot && prev.impactor_slot == imp_slot) { carved = true; break; }
		if (!carved) {
			const matter::ImpactEvent cr_ev{wp, surf_n.to_vec3f(), static_cast<float>(imp_mass * v_in), static_cast<float>(0.5 * imp_mass * v_in * v_in), static_cast<float>(imp_r), imp_slot, t_slot, te.material};
			route_terrain_impacts(core, std::span<const matter::ImpactEvent>(&cr_ev, 1u));
		}
	}
	const double max_v_rel = core.enable_relativity ? (core.speed_of_light * std::sqrt(matter::relativity::kMaxBetaSq)) : 0.0;
	const uint32_t spawn_n = std::min(res.ejecta_count, 12u);
	math::SimdDVec3 total_ej_p = math::SimdDVec3::zero();
	for (uint32_t k = 0u; k < spawn_n && core.bodies.size() < core.bodies.capacity(); ++k) {
		const matter::EjectaSpawn &sp = spawns[k];
		if (!std::isfinite(sp.mass) || sp.mass <= 0.0f || !std::isfinite(sp.radius) || sp.radius <= 0.0f) continue;
		const auto sr = core.shapes.add_primitive(geom::ConvexPrimitive::make_sphere(sp.radius));
		if (!sr.ok()) break;
		math::SimdDVec3 ej_v = sp.velocity;
		if (core.enable_relativity && ej_v.length_sq() >= max_v_rel * max_v_rel) {
			ej_v = ej_v * (max_v_rel / ej_v.length());
		}
		matter::BodyCreateDesc bcd{};
		bcd.position = sp.world_pos; bcd.linear_velocity = ej_v; bcd.angular_velocity = sp.angular_velocity;
		bcd.shape = sr.value(); bcd.material = core.materials.is_valid(sp.material) ? sp.material : te.material;
		bcd.motion_type = matter::MotionType::Dynamic; bcd.mass = sp.mass;
		bcd.inertia_diag = math::SimdVec3::splat(std::max(0.4f * sp.mass * sp.radius * sp.radius, 1.0e-5f));
		const auto br = core.bodies.create(bcd);
		if (!br.ok()) { (void)core.shapes.remove(sr.value()); break; }
		sync_single_body_bounds(core, core.bodies.slot_of(br.value()));
		total_ej_p += ej_v * static_cast<double>(sp.mass);
		++core.auto_ejecta_count; spawned_any = true;
	}
	if (res.recoil_impulse_ns.is_finite() && res.recoil_impulse_ns.length_sq() > 0.0 && total_ej_p.length_sq() > 0.0) {
		const double rec_len = res.recoil_impulse_ns.length();
		const double cap = imp_mass * v_in * 0.25;
		const math::SimdDVec3 j_vec = (rec_len > cap) ? (res.recoil_impulse_ns * (cap / rec_len)) : res.recoil_impulse_ns;
		const uint8_t dof = core.bodies.dof_masks()[imp_slot];
		const math::SimdDVec3 j_m((dof & matter::kDofTx) ? j_vec.x() : 0.0, (dof & matter::kDofTy) ? j_vec.y() : 0.0, (dof & matter::kDofTz) ? j_vec.z() : 0.0);
		if (core.enable_relativity) {
			core.bodies.linear_velocities()[imp_slot] = matter::relativity::apply_relativistic_impulse(
				core.bodies.linear_velocities()[imp_slot], j_m, imp_mass, core.speed_of_light);
		} else {
			core.bodies.linear_velocities()[imp_slot] += j_m * (1.0 / imp_mass);
		}
	}
}

void process_auto_ablation(
	WorldCore &core, std::span<const matter::ContactEvent> events, std::span<const matter::ImpactEvent> ccd_impacts) noexcept {
	bool any_on = false;
	for (const TerrainEntry &te : core.terrains.dense_span()) if (te.terrain.auto_ablation_enabled()) { any_on = true; break; }
	if (!any_on || (events.empty() && ccd_impacts.empty())) return;
	bool spawned_any = false;
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	core.scratch_ablation_seen.clear();
	auto mark_pair_ablated = [&](uint32_t t_slot, uint32_t imp_slot) noexcept -> bool {
		if (t_slot == kInvalidIndex || imp_slot == kInvalidIndex) return false;
		const uint64_t key = (static_cast<uint64_t>(t_slot) << 32u) | static_cast<uint64_t>(imp_slot);
		for (const uint64_t prev : core.scratch_ablation_seen.span()) {
			if (prev == key) return false;
		}
		(void)core.scratch_ablation_seen.try_push_back(key);
		return true;
	};
	for (std::size_t ci = 0u; ci < ccd_impacts.size(); ++ci) {
		const matter::ImpactEvent &iv = ccd_impacts[ci];
		for (std::size_t ti = 0u; ti < core.terrains.size(); ++ti) {
			TerrainEntry &te = core.terrains.dense_span()[ti];
			if (!te.terrain.auto_ablation_enabled() || core.bodies.slot_of(te.body) != iv.terrain_slot) continue;
			if (iv.impactor_slot >= core.bodies.size() || core.bodies.motion_types()[iv.impactor_slot] != kDynamic || core.bodies.inv_masses()[iv.impactor_slot] <= 0.0f) continue;
			const double m = 1.0 / static_cast<double>(core.bodies.inv_masses()[iv.impactor_slot]);
			const double v_in = (iv.kinetic_energy > 0.0f) ? std::sqrt(2.0 * static_cast<double>(iv.kinetic_energy) / m) : 0.0;
			if (v_in <= 5.0 || !mark_pair_ablated(iv.terrain_slot, iv.impactor_slot)) continue;
			const uint64_t seed = core.step_count ^ (static_cast<uint64_t>(iv.impactor_slot) * 0x9E3779B97F4A7C15ull) ^ ((static_cast<uint64_t>(ci) + 1024u) << 32u);
			spawn_ablation_chunks(core, te, ti, iv.world_point, math::SimdDVec3::from_vec3f(iv.normal).normalized_or(math::SimdDVec3::unit_y()), iv.impactor_slot, v_in, seed, spawned_any);
		}
	}
	for (std::size_t ei = 0u; ei < events.size(); ++ei) {
		const matter::ContactEvent &ev = events[ei];
		if (ev.is_sensor || ev.closing_speed <= 5.0f) continue;
		for (std::size_t ti = 0u; ti < core.terrains.size(); ++ti) {
			TerrainEntry &te = core.terrains.dense_span()[ti];
			if (!te.terrain.auto_ablation_enabled()) continue;
			const bool is_a = (ev.body_a == te.body);
			if (!is_a && ev.body_b != te.body) continue;
			const uint32_t t_slot = core.bodies.slot_of(te.body);
			const uint32_t imp_slot = core.bodies.slot_of(is_a ? ev.body_b : ev.body_a);
			if (imp_slot >= core.bodies.size() || core.bodies.motion_types()[imp_slot] != kDynamic || core.bodies.inv_masses()[imp_slot] <= 0.0f) continue;
			if (!mark_pair_ablated(t_slot, imp_slot)) continue;
			const math::SimdDVec3 surf_n = math::SimdDVec3::from_vec3f(is_a ? ev.world_normal : -ev.world_normal);
			const uint64_t seed = core.step_count ^ (static_cast<uint64_t>(imp_slot) * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(ei) << 32u);
			spawn_ablation_chunks(core, te, ti, ev.world_point, surf_n, imp_slot, static_cast<double>(ev.closing_speed), seed, spawned_any);
		}
	}
	if (spawned_any) core.broadphase.optimize();
}

// ---- Electromagnetism ----

Result<void> core_em_set_body(WorldCore &core, const EmBodyDesc &desc) noexcept {
	if (!core.bodies.is_alive(desc.body)) return ErrorCode::InvalidHandle;
	if (!std::isfinite(desc.charge_c) || !is_finite3f(desc.magnetic_dipole_local) ||
	    !std::isfinite(desc.eddy_conductivity) || desc.eddy_conductivity < 0.0) {
		return ErrorCode::InvalidArgument;
	}
	if (!core.em.set_body(fields::EmBodyDesc{
		    desc.body, desc.charge_c, to_vec3(desc.magnetic_dipole_local), desc.eddy_conductivity})) {
		return ErrorCode::OutOfMemory;
	}
	return Result<void>::success();
}

Result<uint32_t> core_em_add_field_region(WorldCore &core, const EmFieldRegionDesc &region) noexcept {
	const matter::SpacePos center = to_space_pos(region.center);
	if (!center.is_finite() || !std::isfinite(region.radius_m) ||
	    !is_finite3d(region.electric_e) || !is_finite3d(region.magnetic_b)) {
		return ErrorCode::InvalidArgument;
	}
	const uint32_t idx = static_cast<uint32_t>(core.em.region_count());
	if (!core.em.add_field_region(fields::EmFieldRegion{
		    center, region.radius_m, to_dvec3(region.electric_e), to_dvec3(region.magnetic_b), region.active})) {
		return ErrorCode::OutOfMemory;
	}
	return idx;
}

void core_em_sample_field(const WorldCore &core, const WorldPos &pos, Vec3d &out_e, Vec3d &out_b) noexcept {
	math::SimdDVec3 e = math::SimdDVec3::zero();
	math::SimdDVec3 b = math::SimdDVec3::zero();
	core.em.sample_field(to_space_pos(pos), BodyHandle::invalid(), e, b, &core.bodies);
	out_e = to_vec3d(e);
	out_b = to_vec3d(b);
}

// ---- Thermal Conduction & Stellar Radiation ----

Result<void> core_thermal_set_body(WorldCore &core, const ThermalBodyDesc &desc) noexcept {
	if (!core.bodies.is_alive(desc.body)) return ErrorCode::InvalidHandle;
	const double vals[] = {
		desc.heat_capacity_j_k, desc.emissivity, desc.absorptivity, desc.reflectivity,
		desc.radiative_area_m2, desc.sail_area_m2, desc.conductivity_w_k,
		desc.temperature_k, desc.skid_heating_fraction};
	for (const double v : vals) {
		if (!std::isfinite(v)) return ErrorCode::InvalidArgument;
	}
	if (!is_finite3f(desc.sail_normal_local) || desc.heat_capacity_j_k <= 0.0 ||
	    desc.radiative_area_m2 < 0.0 || desc.sail_area_m2 < 0.0 || desc.conductivity_w_k < 0.0) {
		return ErrorCode::InvalidArgument;
	}
	if (!core.thermal_rad.set_body(fields::ThermalBodyDesc{
		    desc.body, desc.heat_capacity_j_k, desc.emissivity, desc.absorptivity, desc.reflectivity,
		    desc.radiative_area_m2, desc.sail_area_m2, to_vec3(desc.sail_normal_local),
		    desc.conductivity_w_k, desc.temperature_k, desc.skid_heating_fraction})) {
		return ErrorCode::OutOfMemory;
	}
	return Result<void>::success();
}

Result<uint32_t> core_thermal_add_star(WorldCore &core, const RadiationStarDesc &star) noexcept {
	const matter::SpacePos pos = to_space_pos(star.position);
	if (!pos.is_finite() || !std::isfinite(star.luminosity_w) || star.luminosity_w < 0.0 ||
	    !is_finite3d(star.direction_unit) ||
	    !std::isfinite(star.directional_irradiance_w_m2) || star.directional_irradiance_w_m2 < 0.0) {
		return ErrorCode::InvalidArgument;
	}
	fields::RadiationStarDesc desc{
		pos, star.luminosity_w, star.is_directional,
		to_dvec3(star.direction_unit).normalized_or(math::SimdDVec3::unit_x()),
		star.directional_irradiance_w_m2};
	desc.position.canonicalize();
	if (const ErrorCode err = core.thermal_stars.try_reserve(core.thermal_stars.size() + 1u); err != ErrorCode::Ok) {
		return err;
	}
	const uint32_t idx = static_cast<uint32_t>(core.thermal_rad.star_count());
	if (!core.thermal_rad.add_star(desc)) return ErrorCode::OutOfMemory;
	(void)core.thermal_stars.try_push_back(desc);
	return idx;
}

Result<uint32_t> core_thermal_add_occluder(
	WorldCore &core, const WorldPos &center, double radius_m, BodyHandle owner) noexcept {
	const matter::SpacePos c = to_space_pos(center);
	if (!c.is_finite() || !std::isfinite(radius_m) || radius_m < 0.0) return ErrorCode::InvalidArgument;
	if (owner.is_valid() && !core.bodies.is_alive(owner)) return ErrorCode::InvalidHandle;
	const uint32_t idx = static_cast<uint32_t>(core.thermal_rad.occluder_count());
	if (!core.thermal_rad.add_occluder(fields::EclipseOccluderDesc{c, radius_m, owner})) {
		return ErrorCode::OutOfMemory;
	}
	return idx;
}

Result<void> core_thermal_add_link(
	WorldCore &core, BodyHandle body_a, BodyHandle body_b, double conductance_w_k) noexcept {
	if (!core.bodies.is_alive(body_a) || !core.bodies.is_alive(body_b)) return ErrorCode::InvalidHandle;
	if (body_a == body_b || !std::isfinite(conductance_w_k) || conductance_w_k < 0.0) {
		return ErrorCode::InvalidArgument;
	}
	if (!core.thermal_rad.add_thermal_link(fields::ThermalLinkDesc{body_a, body_b, conductance_w_k})) {
		return ErrorCode::OutOfMemory;
	}
	return Result<void>::success();
}

double core_thermal_get_temperature(const WorldCore &core, BodyHandle body) noexcept {
	return core.thermal_rad.get_temperature(body);
}

bool core_thermal_is_in_eclipse(const WorldCore &core, const WorldPos &pos) noexcept {
	if (core.thermal_stars.empty()) return false;
	const matter::SpacePos wp = to_space_pos(pos);
	if (!wp.is_finite()) return false;
	for (const fields::RadiationStarDesc &star : core.thermal_stars.span()) {
		if (!core.thermal_rad.is_in_eclipse(wp, star, &core.bodies)) return false;
	}
	return true;
}

} // namespace boil::world

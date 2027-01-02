// Boil Physics Engine — Layer 7 Stable C11 ABI v2 Universal Physics Surface Implementation
// SPDX-License-Identifier: MIT

#include "boil_c_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>

using namespace boil::c_api;

namespace {

constexpr bool valid_world(const BoilWorld *world) noexcept {
	return world && world->world;
}

constexpr boil::AeroSurfaceDesc from_c_aero_surface_ex(const BoilAeroSurfaceExDesc &s) noexcept {
	boil::AeroSurfaceDesc out{};
	out.body = from_c_handle<boil::BodyTag>(s.body);
	out.local_cp = from_c_vec3f(s.local_cp);
	out.local_normal = from_c_vec3f(s.local_normal);
	out.local_chord = from_c_vec3f(s.local_chord);
	out.area = s.area;
	out.cl_slope = s.cl_slope;
	out.stall_angle_rad = s.stall_angle_rad;
	out.cd0 = s.cd0;
	out.aspect_ratio = s.aspect_ratio;
	out.oswald_efficiency = s.oswald_efficiency;
	out.control_deflection_rad = s.control_deflection_rad;
	out.control_effectiveness = s.control_effectiveness;
	out.cm0 = s.cm0;
	out.chord_len = s.chord_len;
	out.cd_flat_plate = s.cd_flat_plate;
	out.alpha0_rad = s.alpha0_rad;
	out.cmq = s.cmq;
	out.cl_slope_is_section_2d = s.cl_slope_is_section_2d;
	out.downwash_source_surface = s.downwash_source_surface;
	out.downwash_factor = s.downwash_factor;
	return out;
}

constexpr boil::FemSolidDesc from_c_fem_desc(const BoilFemSolidDesc &d) noexcept {
	boil::FemSolidDesc out{};
	out.youngs_modulus_pa = d.youngs_modulus_pa;
	out.poissons_ratio = d.poissons_ratio;
	out.density_kg_m3 = d.density_kg_m3;
	out.yield_stress_pa = d.yield_stress_pa;
	out.hardening_modulus = d.hardening_modulus;
	out.damping = d.damping;
	out.max_plastic_strain = d.max_plastic_strain;
	out.substeps = d.substeps;
	out.has_floor = d.has_floor;
	out.floor_y = d.floor_y;
	out.pin_min_x = d.pin_min_x;
	return out;
}

constexpr boil::ThermalBodyDesc from_c_thermal_body_desc(const BoilThermalBodyDesc &d) noexcept {
	boil::ThermalBodyDesc out{};
	out.body = from_c_handle<boil::BodyTag>(d.body);
	out.heat_capacity_j_k = d.heat_capacity_j_k;
	out.emissivity = d.emissivity;
	out.absorptivity = d.absorptivity;
	out.reflectivity = d.reflectivity;
	out.radiative_area_m2 = d.radiative_area_m2;
	out.sail_area_m2 = d.sail_area_m2;
	out.sail_normal_local = from_c_vec3f(d.sail_normal_local);
	out.conductivity_w_k = d.conductivity_w_k;
	out.temperature_k = d.temperature_k;
	out.skid_heating_fraction = d.skid_heating_fraction;
	return out;
}

} // namespace

extern "C" {

/* Default Descriptor Initializers */
BOIL_C_API BoilAeroSurfaceExDesc boil_aero_surface_ex_desc_default(void) {
	const boil::AeroSurfaceDesc d{};
	BoilAeroSurfaceExDesc out{};
	out.body = to_c_handle(d.body);
	out.local_cp = to_c_vec3f(d.local_cp);
	out.local_normal = to_c_vec3f(d.local_normal);
	out.local_chord = to_c_vec3f(d.local_chord);
	out.area = d.area;
	out.cl_slope = d.cl_slope;
	out.stall_angle_rad = d.stall_angle_rad;
	out.cd0 = d.cd0;
	out.aspect_ratio = d.aspect_ratio;
	out.oswald_efficiency = d.oswald_efficiency;
	out.control_deflection_rad = d.control_deflection_rad;
	out.control_effectiveness = d.control_effectiveness;
	out.cm0 = d.cm0;
	out.chord_len = d.chord_len;
	out.cd_flat_plate = d.cd_flat_plate;
	out.alpha0_rad = d.alpha0_rad;
	out.cmq = d.cmq;
	out.cl_slope_is_section_2d = d.cl_slope_is_section_2d;
	out.downwash_source_surface = d.downwash_source_surface;
	out.downwash_factor = d.downwash_factor;
	return out;
}

BOIL_C_API BoilFemSolidDesc boil_fem_solid_desc_default(void) {
	const boil::FemSolidDesc d{};
	BoilFemSolidDesc out{};
	out.youngs_modulus_pa = d.youngs_modulus_pa;
	out.poissons_ratio = d.poissons_ratio;
	out.density_kg_m3 = d.density_kg_m3;
	out.yield_stress_pa = d.yield_stress_pa;
	out.hardening_modulus = d.hardening_modulus;
	out.damping = d.damping;
	out.max_plastic_strain = d.max_plastic_strain;
	out.substeps = d.substeps;
	out.has_floor = d.has_floor;
	out.floor_y = d.floor_y;
	out.pin_min_x = d.pin_min_x;
	return out;
}

BOIL_C_API BoilThermalBodyDesc boil_thermal_body_desc_default(void) {
	const boil::ThermalBodyDesc d{};
	BoilThermalBodyDesc out{};
	out.body = to_c_handle(d.body);
	out.heat_capacity_j_k = d.heat_capacity_j_k;
	out.emissivity = d.emissivity;
	out.absorptivity = d.absorptivity;
	out.reflectivity = d.reflectivity;
	out.radiative_area_m2 = d.radiative_area_m2;
	out.sail_area_m2 = d.sail_area_m2;
	out.sail_normal_local = to_c_vec3f(d.sail_normal_local);
	out.conductivity_w_k = d.conductivity_w_k;
	out.temperature_k = d.temperature_k;
	out.skid_heating_fraction = d.skid_heating_fraction;
	return out;
}

/* Materials & Extended Gravity Sources */
BOIL_C_API BoilStatus boil_material_set_rolling_spin(
	BoilWorld *world, uint32_t material_id, float friction_rolling, float friction_spin) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_material_rolling_spin(material_id, friction_rolling, friction_spin));
}

BOIL_C_API BoilStatus boil_gravity_add_source_ex(
	BoilWorld *world, BoilWorldPos center, double mu_gm, double surface_radius, double softening,
	double j2, double equatorial_radius, BoilVec3d spin_axis, BoilHandle owner_body, uint32_t *out_id) {
	if (out_id) *out_id = boil::kInvalidIndex;
	if (!valid_world(world) || !out_id) return BOIL_ERR_INVALID_ARGUMENT;
	boil::GravitySourceDesc src{};
	src.center = from_c_pos(center);
	src.mu_gm = mu_gm;
	src.surface_radius = surface_radius;
	src.softening = softening;
	src.active = true;
	src.j2 = j2;
	src.equatorial_radius = equatorial_radius;
	src.spin_axis = from_c_vec3d(spin_axis);
	src.owner_body = from_c_handle<boil::BodyTag>(owner_body);
	return finish_value(world->world->add_gravity_source(src), out_id);
}

/* Aerodynamics & Atmospheric Fluid Physics */
BOIL_C_API BoilStatus boil_aero_add_surface_ex(
	BoilWorld *world, const BoilAeroSurfaceExDesc *surface, uint32_t *out_surface_index) {
	if (out_surface_index) *out_surface_index = boil::kInvalidIndex;
	if (!valid_world(world) || !surface || !out_surface_index) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_value(world->world->add_aero_surface_ex(from_c_aero_surface_ex(*surface)), out_surface_index);
}

BOIL_C_API BoilStatus boil_aero_set_surface_deflection(
	BoilWorld *world, uint32_t surface_index, float deflection_rad) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_aero_surface_deflection(surface_index, deflection_rad));
}

BOIL_C_API BoilStatus boil_aero_get_surface_diag(
	const BoilWorld *world, uint32_t surface_index, BoilAeroSurfaceDiag *out_diag) {
	if (out_diag) *out_diag = BoilAeroSurfaceDiag{};
	if (!valid_world(world) || !out_diag) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::AeroSurfaceDiagReport r = world->world->get_aero_surface_diag(surface_index);
	out_diag->force_world = to_c_vec3d(r.force_world);
	out_diag->lift_world = to_c_vec3d(r.lift_world);
	out_diag->drag_world = to_c_vec3d(r.drag_world);
	out_diag->cl = r.cl;
	out_diag->cd = r.cd;
	out_diag->aoa_rad = r.aoa_rad;
	out_diag->q_dyn = r.q_dyn;
	out_diag->valid = r.valid;
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_aero_set_body_params(
	BoilWorld *world, BoilHandle body, float fuselage_bluff_drag_scale, float magnus_coeff,
	float buoyancy_volume_m3, bool use_compressible_drag) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::AirBodyParamsDesc params{
		fuselage_bluff_drag_scale, magnus_coeff, buoyancy_volume_m3, use_compressible_drag};
	return to_status(world->world->set_body_air_params(from_c_handle<boil::BodyTag>(body), params));
}

BOIL_C_API BoilStatus boil_air_configure_physics(
	BoilWorld *world, uint8_t model, double lapse_rate, double tropopause_m, double surface_g,
	bool wake_proj, bool comp_drag, bool two_way_wake, bool air_buoyancy) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->configure_air_physics(
		model, lapse_rate, tropopause_m, surface_g, wake_proj, comp_drag, two_way_wake, air_buoyancy));
}

BOIL_C_API BoilStatus boil_air_measure_wake_divergence(
	const BoilWorld *world, float *out_pre_rms, float *out_post_rms) {
	if (out_pre_rms) *out_pre_rms = 0.0f;
	if (out_post_rms) *out_post_rms = 0.0f;
	if (!valid_world(world) || !out_pre_rms || !out_post_rms) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->measure_air_wake_divergence(*out_pre_rms, *out_post_rms));
}

/* Water Added Mass & Inertia */
BOIL_C_API BoilStatus boil_water_set_auto_added_mass(BoilWorld *world, BoilHandle water, bool enabled) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_water_auto_added_mass(from_c_handle<boil::FluidTag>(water), enabled));
}

BOIL_C_API BoilStatus boil_water_set_body_added_inertia(
	BoilWorld *world, BoilHandle water, BoilHandle body, BoilVec3f added_inertia_diag, bool use_auto) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_body_added_inertia(
		from_c_handle<boil::FluidTag>(water), from_c_handle<boil::BodyTag>(body),
		from_c_vec3f(added_inertia_diag), use_auto));
}

/* Soft Body Gas, Tearing & Buoyancy */
BOIL_C_API BoilStatus boil_soft_set_adiabatic_gas(
	BoilWorld *world, BoilHandle sb, bool enabled, float gamma, float base_pressure_pa, float ambient_pa) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_soft_body_adiabatic_gas(
		from_c_handle<boil::SoftBodyTag>(sb), enabled, gamma, base_pressure_pa, ambient_pa));
}

BOIL_C_API BoilStatus boil_soft_set_tear_strain(BoilWorld *world, BoilHandle sb, float break_strain) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_soft_body_tear_strain(
		from_c_handle<boil::SoftBodyTag>(sb), break_strain));
}

BOIL_C_API uint32_t boil_soft_get_torn_edge_count(const BoilWorld *world, BoilHandle sb) {
	if (!valid_world(world)) return 0u;
	return world->world->soft_body_torn_edge_count(from_c_handle<boil::SoftBodyTag>(sb));
}

BOIL_C_API BoilStatus boil_soft_set_water_buoyancy(
	BoilWorld *world, BoilHandle sb, float vol_per_kg, float water_drag) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_soft_body_water_buoyancy(
		from_c_handle<boil::SoftBodyTag>(sb), vol_per_kg, water_drag));
}

/* FEM Solids */
BOIL_C_API BoilStatus boil_fem_create_box(
	BoilWorld *world, BoilWorldPos origin, uint32_t nx, uint32_t ny, uint32_t nz,
	BoilVec3f half_extents, const BoilFemSolidDesc *desc, BoilHandle *out_fem) {
	if (out_fem) *out_fem = invalid_c_handle();
	if (!valid_world(world) || !desc || !out_fem) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_handle(
		world->world->create_fem_box(
			from_c_pos(origin), nx, ny, nz, from_c_vec3f(half_extents), from_c_fem_desc(*desc)),
		out_fem);
}

BOIL_C_API BoilStatus boil_fem_apply_impulse_sphere(
	BoilWorld *world, BoilHandle fem, BoilVec3f local_center, float radius, BoilVec3f impulse) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->fem_apply_impulse_sphere(
		from_c_handle<boil::FemSolidTag>(fem), from_c_vec3f(local_center), radius, from_c_vec3f(impulse)));
}

BOIL_C_API BoilStatus boil_fem_get_vertices(
	const BoilWorld *world, BoilHandle fem, BoilVec3f *out_local_pos, uint32_t max_verts, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count || (!out_local_pos && max_verts > 0u)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const std::span<boil::Vec3f> dst = (out_local_pos && max_verts > 0u)
		? std::span<boil::Vec3f>(reinterpret_cast<boil::Vec3f *>(out_local_pos), max_verts)
		: std::span<boil::Vec3f>{};
	const auto res = world->world->fem_get_vertices(from_c_handle<boil::FemSolidTag>(fem), dst);
	if (!res.ok()) return to_status(res.error());
	*out_count = res.value();
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_fem_get_stats(
	const BoilWorld *world, BoilHandle fem, BoilFemSolidStats *out_stats) {
	if (out_stats) *out_stats = BoilFemSolidStats{};
	if (!valid_world(world) || !out_stats) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->fem_get_stats(from_c_handle<boil::FemSolidTag>(fem));
	if (!res.ok()) return to_status(res.error());
	const boil::FemSolidStatsReport &s = res.value();
	out_stats->vertex_count = s.vertex_count;
	out_stats->tet_count = s.tet_count;
	out_stats->max_plastic_strain = s.max_plastic_strain;
	out_stats->mean_plastic_strain = s.mean_plastic_strain;
	out_stats->elastic_energy_j = s.elastic_energy_j;
	return BOIL_OK;
}

BOIL_C_API bool boil_fem_destroy(BoilWorld *world, BoilHandle fem) {
	if (!valid_world(world)) return false;
	return world->world->destroy_fem_solid(from_c_handle<boil::FemSolidTag>(fem));
}

/* Terrain Crater Threshold, Auto-Ablation & Ejecta */
BOIL_C_API BoilStatus boil_terrain_set_crater_threshold(
	BoilWorld *world, BoilHandle terrain, float energy_threshold_j) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_terrain_crater_threshold(
		from_c_handle<boil::TerrainTag>(terrain), energy_threshold_j));
}

BOIL_C_API BoilStatus boil_terrain_set_auto_ablation(
	BoilWorld *world, BoilHandle terrain, bool enabled, float threshold_j, float efficiency) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_terrain_auto_ablation(
		from_c_handle<boil::TerrainTag>(terrain), enabled, threshold_j, efficiency));
}

BOIL_C_API uint32_t boil_world_get_auto_ejecta_count(const BoilWorld *world) {
	if (!valid_world(world)) return 0u;
	return world->world->terrain_auto_ejecta_count();
}

/* Electromagnetism */
BOIL_C_API BoilStatus boil_em_set_body(BoilWorld *world, const BoilEmBodyDesc *desc) {
	if (!valid_world(world) || !desc) return BOIL_ERR_INVALID_ARGUMENT;
	boil::EmBodyDesc cpp{};
	cpp.body = from_c_handle<boil::BodyTag>(desc->body);
	cpp.charge_c = desc->charge_c;
	cpp.magnetic_dipole_local = from_c_vec3f(desc->magnetic_dipole_local);
	cpp.eddy_conductivity = desc->eddy_conductivity;
	return to_status(world->world->em_set_body(cpp));
}

BOIL_C_API BoilStatus boil_em_add_field_region(
	BoilWorld *world, BoilWorldPos center, double radius_m, BoilVec3d electric_e,
	BoilVec3d magnetic_b, bool active, uint32_t *out_id) {
	if (out_id) *out_id = boil::kInvalidIndex;
	if (!valid_world(world) || !out_id) return BOIL_ERR_INVALID_ARGUMENT;
	boil::EmFieldRegionDesc region{};
	region.center = from_c_pos(center);
	region.radius_m = radius_m;
	region.electric_e = from_c_vec3d(electric_e);
	region.magnetic_b = from_c_vec3d(magnetic_b);
	region.active = active;
	return finish_value(world->world->em_add_field_region(region), out_id);
}

BOIL_C_API BoilStatus boil_em_sample_field(
	const BoilWorld *world, BoilWorldPos pos, BoilVec3d *out_e, BoilVec3d *out_b) {
	if (out_e) *out_e = BoilVec3d{0.0, 0.0, 0.0};
	if (out_b) *out_b = BoilVec3d{0.0, 0.0, 0.0};
	if (!valid_world(world) || !out_e || !out_b) return BOIL_ERR_INVALID_ARGUMENT;
	boil::Vec3d e{};
	boil::Vec3d b{};
	world->world->em_sample_field(from_c_pos(pos), e, b);
	*out_e = to_c_vec3d(e);
	*out_b = to_c_vec3d(b);
	return BOIL_OK;
}

/* Thermal Radiation, Eclipse & Conduction Links */
BOIL_C_API BoilStatus boil_thermal_set_body(BoilWorld *world, const BoilThermalBodyDesc *desc) {
	if (!valid_world(world) || !desc) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->thermal_set_body(from_c_thermal_body_desc(*desc)));
}

BOIL_C_API BoilStatus boil_thermal_add_star(
	BoilWorld *world, BoilWorldPos position, double luminosity_w, bool is_directional,
	BoilVec3d direction_unit, double directional_irradiance_w_m2, uint32_t *out_id) {
	if (out_id) *out_id = boil::kInvalidIndex;
	if (!valid_world(world) || !out_id) return BOIL_ERR_INVALID_ARGUMENT;
	boil::RadiationStarDesc star{};
	star.position = from_c_pos(position);
	star.luminosity_w = luminosity_w;
	star.is_directional = is_directional;
	star.direction_unit = from_c_vec3d(direction_unit);
	star.directional_irradiance_w_m2 = directional_irradiance_w_m2;
	return finish_value(world->world->thermal_add_star(star), out_id);
}

BOIL_C_API BoilStatus boil_thermal_add_occluder(
	BoilWorld *world, BoilWorldPos center, double radius_m, BoilHandle owner, uint32_t *out_id) {
	if (out_id) *out_id = boil::kInvalidIndex;
	if (!valid_world(world) || !out_id) return BOIL_ERR_INVALID_ARGUMENT;
	return finish_value(
		world->world->thermal_add_occluder(
			from_c_pos(center), radius_m, from_c_handle<boil::BodyTag>(owner)),
		out_id);
}

BOIL_C_API BoilStatus boil_thermal_add_link(
	BoilWorld *world, BoilHandle body_a, BoilHandle body_b, double conductance_w_k) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->thermal_add_link(
		from_c_handle<boil::BodyTag>(body_a), from_c_handle<boil::BodyTag>(body_b), conductance_w_k));
}

BOIL_C_API double boil_thermal_get_temperature(const BoilWorld *world, BoilHandle body) {
	if (!valid_world(world)) return 0.0;
	return world->world->thermal_get_temperature(from_c_handle<boil::BodyTag>(body));
}

BOIL_C_API bool boil_thermal_is_in_eclipse(const BoilWorld *world, BoilWorldPos pos) {
	if (!valid_world(world)) return false;
	return world->world->thermal_is_in_eclipse(from_c_pos(pos));
}

/* Exact Polyhedral Submerged Volume & Center of Buoyancy */
BOIL_C_API BoilStatus boil_shape_submerged_volume(
	const BoilWorld *world, BoilHandle shape, BoilWorldPose pose,
	BoilWorldPos surface_point, BoilVec3d surface_normal, BoilSubmergedVolumeReport *out_report) {
	if (out_report) *out_report = BoilSubmergedVolumeReport{0.0, 0.0, {0.0, 0.0, 0.0}};
	if (!valid_world(world) || !out_report) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->compute_shape_submerged_volume(
		from_c_handle<boil::ShapeTag>(shape), from_c_pose(pose),
		from_c_pos(surface_point), from_c_vec3d(surface_normal));
	if (!res.ok()) return to_status(res.error());
	const boil::SubmergedVolumeReport &r = res.value();
	*out_report = BoilSubmergedVolumeReport{
		r.total_volume_m3, r.submerged_volume_m3, to_c_vec3d(r.center_of_buoyancy_rel)};
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_body_submerged_volume(
	const BoilWorld *world, BoilHandle body,
	BoilWorldPos surface_point, BoilVec3d surface_normal, BoilSubmergedVolumeReport *out_report) {
	if (out_report) *out_report = BoilSubmergedVolumeReport{0.0, 0.0, {0.0, 0.0, 0.0}};
	if (!valid_world(world) || !out_report) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->compute_body_submerged_volume(
		from_c_handle<boil::BodyTag>(body), from_c_pos(surface_point), from_c_vec3d(surface_normal));
	if (!res.ok()) return to_status(res.error());
	const boil::SubmergedVolumeReport &r = res.value();
	*out_report = BoilSubmergedVolumeReport{
		r.total_volume_m3, r.submerged_volume_m3, to_c_vec3d(r.center_of_buoyancy_rel)};
	return BOIL_OK;
}

static_assert(std::is_standard_layout_v<BoilQuatf> && std::is_standard_layout_v<boil::Quatf>);
static_assert(sizeof(BoilQuatf) == sizeof(boil::Quatf) && alignof(BoilQuatf) == alignof(boil::Quatf));
static_assert(offsetof(BoilQuatf, x) == offsetof(boil::Quatf, x) && offsetof(BoilQuatf, y) == offsetof(boil::Quatf, y));
static_assert(offsetof(BoilQuatf, z) == offsetof(boil::Quatf, z) && offsetof(BoilQuatf, w) == offsetof(boil::Quatf, w));
static_assert(std::is_standard_layout_v<BoilHandle> && std::is_standard_layout_v<boil::BodyHandle>);
static_assert(sizeof(BoilHandle) == sizeof(boil::BodyHandle) && alignof(BoilHandle) == alignof(boil::BodyHandle));
static_assert(offsetof(BoilHandle, index) == offsetof(boil::BodyHandle, index));
static_assert(offsetof(BoilHandle, generation) == offsetof(boil::BodyHandle, generation));
static_assert(std::is_standard_layout_v<BoilBodyRenderInstance> && std::is_standard_layout_v<boil::BodyRenderInstance>);
static_assert(sizeof(BoilBodyRenderInstance) == 80u, "BoilBodyRenderInstance must be exactly 80 bytes");
static_assert(sizeof(boil::BodyRenderInstance) == sizeof(BoilBodyRenderInstance));
static_assert(alignof(boil::BodyRenderInstance) == alignof(BoilBodyRenderInstance));
static_assert(offsetof(BoilBodyRenderInstance, position_rel) == 0u);
static_assert(offsetof(BoilBodyRenderInstance, param0) == 12u);
static_assert(offsetof(BoilBodyRenderInstance, rotation) == 16u);
static_assert(offsetof(BoilBodyRenderInstance, half_extents) == 32u);
static_assert(offsetof(BoilBodyRenderInstance, param1) == 44u);
static_assert(offsetof(BoilBodyRenderInstance, body) == 48u);
static_assert(offsetof(BoilBodyRenderInstance, shape_kind) == 56u);
static_assert(offsetof(BoilBodyRenderInstance, material_id) == 60u);
static_assert(offsetof(BoilBodyRenderInstance, user_data) == 64u);
static_assert(offsetof(BoilBodyRenderInstance, motion_type) == 72u);
static_assert(offsetof(BoilBodyRenderInstance, active) == 73u);
static_assert(offsetof(BoilBodyRenderInstance, flags) == 74u);
static_assert(offsetof(BoilBodyRenderInstance, reserved) == 76u);
static_assert(offsetof(boil::BodyRenderInstance, position_rel) == offsetof(BoilBodyRenderInstance, position_rel));
static_assert(offsetof(boil::BodyRenderInstance, param0) == offsetof(BoilBodyRenderInstance, param0));
static_assert(offsetof(boil::BodyRenderInstance, rotation) == offsetof(BoilBodyRenderInstance, rotation));
static_assert(offsetof(boil::BodyRenderInstance, half_extents) == offsetof(BoilBodyRenderInstance, half_extents));
static_assert(offsetof(boil::BodyRenderInstance, param1) == offsetof(BoilBodyRenderInstance, param1));
static_assert(offsetof(boil::BodyRenderInstance, body) == offsetof(BoilBodyRenderInstance, body));
static_assert(offsetof(boil::BodyRenderInstance, shape_kind) == offsetof(BoilBodyRenderInstance, shape_kind));
static_assert(offsetof(boil::BodyRenderInstance, material_id) == offsetof(BoilBodyRenderInstance, material_id));
static_assert(offsetof(boil::BodyRenderInstance, user_data) == offsetof(BoilBodyRenderInstance, user_data));
static_assert(offsetof(boil::BodyRenderInstance, motion_type) == offsetof(BoilBodyRenderInstance, motion_type));
static_assert(offsetof(boil::BodyRenderInstance, active) == offsetof(BoilBodyRenderInstance, active));
static_assert(offsetof(boil::BodyRenderInstance, flags) == offsetof(BoilBodyRenderInstance, flags));
static_assert(offsetof(boil::BodyRenderInstance, reserved) == offsetof(BoilBodyRenderInstance, reserved));

/* Zero-Copy Swift + Metal 4 GPU Rendering Interop */
BOIL_C_API BoilStatus boil_world_get_gpu_info(const BoilWorld *world, BoilGpuDeviceInfo *out_info) {
	if (out_info) *out_info = BoilGpuDeviceInfo{};
	if (!valid_world(world) || !out_info) return BOIL_ERR_INVALID_ARGUMENT;
	boil::GpuDeviceInfoReport info{};
	const auto res = world->world->get_gpu_device_info(info);
	if (!res.ok()) return to_status(res.error());
	std::memcpy(out_info->device_name, info.device_name, sizeof(out_info->device_name));
	out_info->recommended_max_working_set_bytes = info.recommended_max_working_set_bytes;
	out_info->max_threads_per_threadgroup = info.max_threads_per_threadgroup;
	out_info->unified_memory = info.unified_memory;
	out_info->supports_metal4 = info.supports_metal4;
	out_info->using_metal4_path = info.using_metal4_path;
	out_info->supports_apple9 = info.supports_apple9;
	out_info->library_loaded = info.library_loaded;
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_world_snapshot_render_instances(
	const BoilWorld *world, BoilWorldPos camera_origin, bool active_only,
	BoilBodyRenderInstance *out_instances, uint32_t max_instances, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count || (!out_instances && max_instances > 0u)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const std::span<boil::BodyRenderInstance> dst = (!out_instances && max_instances == 0u)
		? std::span<boil::BodyRenderInstance>{}
		: std::span<boil::BodyRenderInstance>(reinterpret_cast<boil::BodyRenderInstance *>(out_instances), max_instances);
	const auto res = world->world->snapshot_render_instances(from_c_pos(camera_origin), active_only, dst);
	if (!res.ok()) return to_status(res.error());
	*out_count = res.value();
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_terrain_get_grid_info(
	const BoilWorld *world, BoilHandle terrain, BoilTerrainGridInfo *out_info) {
	if (out_info) *out_info = BoilTerrainGridInfo{};
	if (!valid_world(world) || !out_info) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_terrain_grid_info(from_c_handle<boil::TerrainTag>(terrain));
	if (!res.ok()) return to_status(res.error());
	const boil::TerrainGridInfoReport &r = res.value();
	*out_info = BoilTerrainGridInfo{
		to_c_pos(r.origin), to_c_vec3f(r.cell_scale), r.width, r.height, r.revision, r.has_sdf_layer};
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_terrain_copy_heights(
	const BoilWorld *world, BoilHandle terrain, float *out_heights, uint32_t max_samples, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count || (!out_heights && max_samples > 0u)) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->copy_terrain_heights(
		from_c_handle<boil::TerrainTag>(terrain), std::span<float>(out_heights, max_samples));
	if (!res.ok()) return to_status(res.error());
	*out_count = res.value();
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_water_get_grid_info(
	const BoilWorld *world, BoilHandle water, BoilWaterGridInfo *out_info) {
	if (out_info) *out_info = BoilWaterGridInfo{};
	if (!valid_world(world) || !out_info) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_water_grid_info(from_c_handle<boil::FluidTag>(water));
	if (!res.ok()) return to_status(res.error());
	const boil::WaterGridInfoReport &r = res.value();
	*out_info = BoilWaterGridInfo{
		to_c_pos(r.origin), r.surface_y, r.shallow_origin_x, r.shallow_origin_z, r.cell_size,
		r.dim_x, r.dim_z, r.active_3d_dim_x, r.active_3d_dim_y, r.active_3d_dim_z, r.gpu_3d_ready};
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_water_copy_surface(
	const BoilWorld *world, BoilHandle water, float *out_eta, uint32_t max_samples, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count || (!out_eta && max_samples > 0u)) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->copy_water_surface(
		from_c_handle<boil::FluidTag>(water), std::span<float>(out_eta, max_samples));
	if (!res.ok()) return to_status(res.error());
	*out_count = res.value();
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_soft_get_triangles(
	const BoilWorld *world, BoilHandle sb, uint32_t *out_indices, uint32_t max_indices, uint32_t *out_index_count) {
	if (out_index_count) *out_index_count = 0u;
	if (!valid_world(world) || !out_index_count || (!out_indices && max_indices > 0u)) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_soft_body_triangles(
		from_c_handle<boil::SoftBodyTag>(sb), std::span<uint32_t>(out_indices, max_indices));
	if (!res.ok()) return to_status(res.error());
	*out_index_count = res.value();
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_soft_get_edges(
	const BoilWorld *world, BoilHandle sb, uint32_t *out_indices, uint32_t max_indices, uint32_t *out_index_count) {
	if (out_index_count) *out_index_count = 0u;
	if (!valid_world(world) || !out_index_count || (!out_indices && max_indices > 0u)) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_soft_body_edges(
		from_c_handle<boil::SoftBodyTag>(sb), std::span<uint32_t>(out_indices, max_indices));
	if (!res.ok()) return to_status(res.error());
	*out_index_count = res.value();
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_fem_get_origin(const BoilWorld *world, BoilHandle fem, BoilWorldPos *out_origin) {
	if (out_origin) *out_origin = BoilWorldPos{};
	if (!valid_world(world) || !out_origin) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_fem_origin(from_c_handle<boil::FemSolidTag>(fem));
	if (!res.ok()) return to_status(res.error());
	*out_origin = to_c_pos(res.value());
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_fem_get_surface_triangles(
	const BoilWorld *world, BoilHandle fem, uint32_t *out_indices, uint32_t max_indices, uint32_t *out_index_count) {
	if (out_index_count) *out_index_count = 0u;
	if (!valid_world(world) || !out_index_count || (!out_indices && max_indices > 0u)) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_fem_surface_triangles(
		from_c_handle<boil::FemSolidTag>(fem), std::span<uint32_t>(out_indices, max_indices));
	if (!res.ok()) return to_status(res.error());
	*out_index_count = res.value();
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_hair_get_origin(const BoilWorld *world, BoilHandle hair, BoilWorldPos *out_origin) {
	if (out_origin) *out_origin = BoilWorldPos{};
	if (!valid_world(world) || !out_origin) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_hair_origin(from_c_handle<boil::HairTag>(hair));
	if (!res.ok()) return to_status(res.error());
	*out_origin = to_c_pos(res.value());
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_hair_get_strand_offsets(
	const BoilWorld *world, BoilHandle hair, uint32_t *out_offsets, uint32_t max_offsets, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count || (!out_offsets && max_offsets > 0u)) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_hair_strand_offsets(
		from_c_handle<boil::HairTag>(hair), std::span<uint32_t>(out_offsets, max_offsets));
	if (!res.ok()) return to_status(res.error());
	*out_count = res.value();
	return BOIL_OK;
}

} // extern "C"

// Boil Physics Engine — Layer 7 Hermetic Public World Facade Extensions
// SPDX-License-Identifier: MIT

#include "world_impl_private.hpp"

#include <cmath>

namespace boil {

// ---- Relativity & Metal GPU Status ----

Result<void> World::set_relativity(bool enabled, double speed_of_light) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) {
		return ErrorCode::InvalidState;
	}
	if (enabled && (!std::isfinite(speed_of_light) || speed_of_light <= 0.0)) {
		return ErrorCode::InvalidArgument;
	}
	m_impl->core->enable_relativity = enabled;
	if (std::isfinite(speed_of_light) && speed_of_light > 0.0) {
		m_impl->core->speed_of_light = speed_of_light;
	}
	return Result<void>::success();
}

void World::get_gpu_status(bool &out_metal_ready, bool &out_library_loaded) const noexcept {
	out_metal_ready = (m_impl != nullptr && m_impl->core != nullptr && m_impl->core->metal != nullptr);
	out_library_loaded = (out_metal_ready && m_impl->core->metal->has_library());
}

// ---- Rigid Body Extensions, Batch Destruction, Broadphase, Contacts & Checkpoints ----

Result<BodyThermalStateReport> World::get_body_thermal_state(BodyHandle body) const noexcept {
	return world::core_get_body_thermal_state(*m_impl->core, body);
}

Result<Vec3d> World::get_body_internal_angular_momentum(BodyHandle body) const noexcept {
	return world::core_get_body_internal_angular_momentum(*m_impl->core, body);
}

Result<void> World::set_body_motion_type(
	BodyHandle body, MotionType motion_type, float mass_if_dynamic, Vec3f inertia_if_dynamic) noexcept {
	return world::core_set_body_motion_type(*m_impl->core, body, motion_type, mass_if_dynamic, inertia_if_dynamic);
}

Result<void> World::set_body_shape(BodyHandle body, ShapeHandle shape) noexcept {
	return world::core_set_body_shape(*m_impl->core, body, shape);
}

Result<void> World::set_body_active(BodyHandle body, bool active) noexcept {
	return world::core_set_body_active(*m_impl->core, body, active);
}

bool World::is_body_active(BodyHandle body) const noexcept {
	return world::core_is_body_active(*m_impl->core, body);
}

Result<void> World::set_body_can_sleep(BodyHandle body, bool can_sleep) noexcept {
	return world::core_set_body_can_sleep(*m_impl->core, body, can_sleep);
}

Result<void> World::set_body_dof_mask(BodyHandle body, uint8_t dof_mask) noexcept {
	return world::core_set_body_dof_mask(*m_impl->core, body, dof_mask);
}

Result<void> World::set_body_inertia_tensor_3x3(
	BodyHandle body, float ixx, float iyy, float izz, float ixy, float ixz, float iyz) noexcept {
	return world::core_set_body_inertia_tensor_3x3(*m_impl->core, body, ixx, iyy, izz, ixy, ixz, iyz);
}

Result<void> World::set_body_thermal_ablation(
	BodyHandle body, bool enabled, float nose_radius_m, float area_m2, float ablation_temp_k,
	float heat_of_ablation, float specific_heat, float emissivity, float min_dry_mass_kg) noexcept {
	return world::core_set_body_thermal_ablation(
		*m_impl->core, body, enabled, nose_radius_m, area_m2, ablation_temp_k,
		heat_of_ablation, specific_heat, emissivity, min_dry_mass_kg);
}

Result<void> World::eject_body_mass(
	BodyHandle body, double mass_kg, Vec3d local_offset, Vec3d exhaust_vel_world) noexcept {
	return world::core_eject_body_mass(*m_impl->core, body, mass_kg, local_offset, exhaust_vel_world);
}

Result<void> World::capture_body_mass(
	BodyHandle body, double mass_kg, Vec3d local_offset, Vec3d packet_vel_world) noexcept {
	return world::core_capture_body_mass(*m_impl->core, body, mass_kg, local_offset, packet_vel_world);
}

Result<SplitBodyReport> World::split_body_conserving_momentum(
	BodyHandle parent, double mass_fraction_a, Vec3d local_offset_a,
	Vec3d separation_impulse_world, ShapeHandle shape_a, ShapeHandle shape_b) noexcept {
	return world::core_split_body_conserving(
		*m_impl->core, parent, mass_fraction_a, local_offset_a, separation_impulse_world, shape_a, shape_b);
}

Result<void> World::weld_bodies_conserving_momentum(
	BodyHandle body_a, BodyHandle body_b, ShapeHandle welded_shape) noexcept {
	return world::core_weld_bodies_conserving(*m_impl->core, body_a, body_b, welded_shape);
}

uint32_t World::destroy_bodies_batch(std::span<const BodyHandle> bodies, bool quiet_no_wake) noexcept {
	return world::core_destroy_bodies_batch(*m_impl->core, bodies, quiet_no_wake);
}

void World::optimize_broadphase() noexcept {
	m_impl->core->broadphase.optimize();
}

uint32_t World::drain_contact_events(std::span<ContactEventReport> out_events) noexcept {
	return world::core_drain_contact_events(*m_impl->core, out_events);
}

Result<uint32_t> World::export_checkpoint(std::span<uint8_t> out_bytes) const noexcept {
	return world::core_export_checkpoint(*m_impl->core, out_bytes);
}

Result<void> World::import_checkpoint(std::span<const uint8_t> in_bytes) noexcept {
	return world::core_import_checkpoint(*m_impl->core, in_bytes);
}

// ---- Constraint Runtime Mutators ----

Result<void> World::set_joint_enabled(ConstraintHandle joint, bool enabled) noexcept {
	return world::core_set_joint_enabled(*m_impl->core, joint, enabled);
}

bool World::is_joint_enabled(ConstraintHandle joint) const noexcept {
	return world::core_is_joint_enabled(*m_impl->core, joint);
}

Result<void> World::set_joint_motor(
	ConstraintHandle joint, JointMotorMode mode, float target, float max_effort) noexcept {
	return world::core_set_joint_motor(*m_impl->core, joint, mode, target, max_effort);
}

Result<void> World::set_joint_dof_motor(
	ConstraintHandle joint, uint32_t dof_index, JointMotorMode mode,
	float target, float max_effort, float kp, float kd) noexcept {
	return world::core_set_joint_dof_motor(*m_impl->core, joint, dof_index, mode, target, max_effort, kp, kd);
}

Result<void> World::set_joint_limits(
	ConstraintHandle joint, bool has_limits, float min_limit, float max_limit) noexcept {
	return world::core_set_joint_limits(*m_impl->core, joint, has_limits, min_limit, max_limit);
}

Result<void> World::rebind_joint(
	ConstraintHandle joint, BodyHandle new_a, Vec3f new_local_pos_a,
	BodyHandle new_b, Vec3f new_local_pos_b, bool preserve_warm_start) noexcept {
	return world::core_rebind_joint(
		*m_impl->core, joint, new_a, new_local_pos_a, new_b, new_local_pos_b, preserve_warm_start);
}

// ---- Terrain Soil, Scour, Edit Log, Spherical Terrain, Wake Occlusion & Orbital Rails ----

Result<uint32_t> World::relax_terrain_talus(
	TerrainHandle terrain, const WorldPos &center, float radius_m, uint32_t iterations) noexcept {
	return world::core_relax_terrain_talus(*m_impl->core, terrain, center, radius_m, iterations);
}

Result<uint32_t> World::apply_terrain_level_pad(
	TerrainHandle terrain, const WorldPos &center, float radius_m, float blend_width_m,
	float target_height_m, bool harden_pad) noexcept {
	return world::core_apply_terrain_level_pad(
		*m_impl->core, terrain, center, radius_m, blend_width_m, target_height_m, harden_pad);
}

Result<void> World::carve_terrain_rut(
	TerrainHandle terrain, const WorldPos &contact_world, float wheel_width_m, float sinkage_m) noexcept {
	return world::core_carve_terrain_rut(*m_impl->core, terrain, contact_world, wheel_width_m, sinkage_m);
}

Result<PlumeScourReport> World::evaluate_plume_scour(
	TerrainHandle terrain, const WorldPos &nozzle_world, Vec3f plume_dir_unit,
	float thrust_n, float nozzle_exit_radius, float dt, bool carve_terrain) noexcept {
	return world::core_evaluate_plume_scour(
		*m_impl->core, terrain, nozzle_world, plume_dir_unit, thrust_n, nozzle_exit_radius, dt, carve_terrain);
}

Result<uint32_t> World::export_terrain_edit_log(
	TerrainHandle terrain, std::span<uint8_t> out_bytes) const noexcept {
	return world::core_export_terrain_edit_log(*m_impl->core, terrain, out_bytes);
}

Result<void> World::replay_terrain_edit_log(
	TerrainHandle terrain, std::span<const uint8_t> in_bytes) noexcept {
	return world::core_replay_terrain_edit_log(*m_impl->core, terrain, in_bytes);
}

Result<TerrainHandle> World::create_spherical_terrain(
	const WorldPos &center, double radius_m, uint32_t face_res, MaterialId material) noexcept {
	return world::core_create_spherical_terrain(*m_impl->core, center, radius_m, face_res, material);
}

Result<double> World::sample_spherical_terrain_altitude(
	TerrainHandle terrain, const WorldPos &world_pos) const noexcept {
	return world::core_sample_spherical_terrain_altitude(*m_impl->core, terrain, world_pos);
}

Result<CraterReport> World::apply_spherical_terrain_crater(
	TerrainHandle terrain, const WorldPos &world_point, float kinetic_energy_j, float footprint_radius) noexcept {
	return world::core_apply_spherical_terrain_crater(
		*m_impl->core, terrain, world_point, kinetic_energy_j, footprint_radius);
}

float World::evaluate_wake_occlusion(BodyHandle target, Vec3f flow_dir_world) const noexcept {
	return world::core_evaluate_wake_occlusion(*m_impl->core, target, flow_dir_world);
}

Result<FrozenCoastReport> World::freeze_body_to_rails(
	BodyHandle body, const WorldPos &primary_pos, Vec3d primary_vel) const noexcept {
	return world::core_freeze_body_to_rails(*m_impl->core, body, primary_pos, primary_vel);
}

Result<void> World::thaw_body_from_rails(
	BodyHandle body, const FrozenCoastReport &state, double dt, double mu_gm,
	const WorldPos &primary_pos_end, Vec3d primary_vel_end) noexcept {
	return world::core_thaw_body_from_rails(*m_impl->core, body, state, dt, mu_gm, primary_pos_end, primary_vel_end);
}

// ---- Soft Body Extensions ----

Result<SoftBodyHandle> World::create_cable_soft_body(
	const WorldPos &origin, uint32_t num_verts, Vec3f start_local, Vec3f end_local,
	float total_mass, float stretch_compliance, float bend_compliance, bool tension_only) noexcept {
	return world::core_create_cable_soft_body(
		*m_impl->core, origin, num_verts, start_local, end_local,
		total_mass, stretch_compliance, bend_compliance, tension_only);
}

Result<void> World::set_soft_body_sleeping(SoftBodyHandle sb, bool sleeping) noexcept {
	return world::core_set_soft_body_sleeping(*m_impl->core, sb, sleeping);
}

bool World::is_soft_body_sleeping(SoftBodyHandle sb) const noexcept {
	return world::core_is_soft_body_sleeping(*m_impl->core, sb);
}

Result<void> World::add_soft_body_ignored_body(SoftBodyHandle sb, BodyHandle body) noexcept {
	return world::core_add_soft_body_ignored_body(*m_impl->core, sb, body);
}

Result<uint32_t> World::detach_soft_body_pins(SoftBodyHandle sb, BodyHandle body) noexcept {
	return world::core_detach_soft_body_pins(*m_impl->core, sb, body);
}

Result<void> World::set_soft_tether_rest_length(
	SoftBodyHandle sb, uint32_t pin_index, float new_rest_len) noexcept {
	return world::core_set_soft_tether_rest_length(*m_impl->core, sb, pin_index, new_rest_len);
}

// ---- Character Extensions ----

Result<void> World::apply_character_impulse(CharacterHandle ch, Vec3d impulse) noexcept {
	return world::core_apply_character_impulse(*m_impl->core, ch, impulse);
}

Result<void> World::apply_character_force(CharacterHandle ch, Vec3d force) noexcept {
	return world::core_apply_character_force(*m_impl->core, ch, force);
}

Result<void> World::set_character_mass(CharacterHandle ch, float mass_kg) noexcept {
	return world::core_set_character_mass(*m_impl->core, ch, mass_kg);
}

Result<void> World::set_character_up(CharacterHandle ch, Vec3f up_unit, bool use_override) noexcept {
	return world::core_set_character_up(*m_impl->core, ch, up_unit, use_override);
}

Result<void> World::set_character_zero_g(CharacterHandle ch, bool zero_g) noexcept {
	return world::core_set_character_zero_g(*m_impl->core, ch, zero_g);
}

Result<void> World::set_character_frame(
	CharacterHandle ch, BodyHandle ref_body, bool seated, bool preserve_world_pose) noexcept {
	return world::core_set_character_frame(*m_impl->core, ch, ref_body, seated, preserve_world_pose);
}

Result<void> World::detach_character_frame(CharacterHandle ch) noexcept {
	return world::core_detach_character_frame(*m_impl->core, ch);
}

Result<bool> World::set_character_shape(CharacterHandle ch, float half_height, float radius) noexcept {
	return world::core_set_character_shape(*m_impl->core, ch, half_height, radius);
}

Result<void> World::set_character_ignored_bodies(
	CharacterHandle ch, std::span<const BodyHandle> bodies) noexcept {
	return world::core_set_character_ignored_bodies(*m_impl->core, ch, bodies);
}

Result<void> World::solve_character_tether(
	CharacterHandle ch, BodyHandle anchor_body, Vec3f local_anchor,
	float max_length, float compliance, double dt) noexcept {
	return world::core_solve_character_tether(
		*m_impl->core, ch, anchor_body, local_anchor, max_length, compliance, dt);
}

// ---- Extended Spatial Queries ----

uint32_t World::ray_cast_all(
	const WorldPos &origin, Vec3d direction, double max_distance, const QueryFilterDesc &filter,
	std::span<RayHitReport> out_hits) const noexcept {
	return world::core_ray_cast_all(*m_impl->core, origin, direction, max_distance, filter, out_hits);
}

RayHitReport World::shape_cast_capsule(
	const WorldPos &origin, Quatd rotation, float half_height, float radius, Vec3d displacement,
	const QueryFilterDesc &filter) const noexcept {
	return world::core_shape_cast_capsule(
		*m_impl->core, origin, rotation, half_height, radius, displacement, filter);
}

uint32_t World::overlap_sphere_detailed(
	const WorldPos &center, double radius, const QueryFilterDesc &filter,
	std::span<OverlapHitReport> out_hits) const noexcept {
	return world::core_overlap_sphere_detailed(*m_impl->core, center, radius, filter, out_hits);
}

uint32_t World::overlap_capsule(
	const WorldPos &a, const WorldPos &b, double radius, const QueryFilterDesc &filter,
	std::span<OverlapHitReport> out_hits) const noexcept {
	return world::core_overlap_capsule(*m_impl->core, a, b, radius, filter, out_hits);
}

ClosestPointReport World::closest_point(
	const WorldPos &probe, double max_radius, const QueryFilterDesc &filter) const noexcept {
	return world::core_closest_point(*m_impl->core, probe, max_radius, filter);
}

// ---- Universal Physics Extensions (Materials, Aero, Air, Water, Soft, FEM, Terrain, EM, Thermal) ----

Result<void> World::set_material_rolling_spin(
	MaterialId mat, float friction_rolling, float friction_spin) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_material_rolling_spin(*m_impl->core, mat, friction_rolling, friction_spin);
}

Result<uint32_t> World::add_aero_surface_ex(const AeroSurfaceDesc &surface) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_add_aero_surface_ex(*m_impl->core, surface);
}

AeroSurfaceDiagReport World::get_aero_surface_diag(uint32_t surface_index) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return AeroSurfaceDiagReport{};
	return world::core_get_aero_surface_diag(*m_impl->core, surface_index);
}

Result<void> World::set_body_air_params(BodyHandle body, const AirBodyParamsDesc &params) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_body_air_params(*m_impl->core, body, params);
}

Result<void> World::configure_air_physics(
	uint8_t model, double lapse_rate, double tropopause_m, double surface_g,
	bool wake_proj, bool comp_drag, bool two_way_wake, bool air_buoyancy) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_configure_air_physics(
		*m_impl->core, model, lapse_rate, tropopause_m, surface_g,
		wake_proj, comp_drag, two_way_wake, air_buoyancy);
}

Result<void> World::measure_air_wake_divergence(float &out_pre_rms, float &out_post_rms) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) {
		out_pre_rms = 0.0f;
		out_post_rms = 0.0f;
		return ErrorCode::InvalidState;
	}
	return world::core_measure_air_wake_divergence(*m_impl->core, out_pre_rms, out_post_rms);
}

Result<void> World::set_water_auto_added_mass(FluidHandle water, bool enabled) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_water_auto_added_mass(*m_impl->core, water, enabled);
}

Result<void> World::set_body_added_inertia(
	FluidHandle water, BodyHandle body, Vec3f added_inertia_diag, bool use_auto) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_body_added_inertia(*m_impl->core, water, body, added_inertia_diag, use_auto);
}

Result<void> World::set_soft_body_adiabatic_gas(
	SoftBodyHandle sb, bool enabled, float gamma, float base_pressure_pa, float ambient_pa) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_soft_body_adiabatic_gas(
		*m_impl->core, sb, enabled, gamma, base_pressure_pa, ambient_pa);
}

Result<void> World::set_soft_body_tear_strain(SoftBodyHandle sb, float break_strain) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_soft_body_tear_strain(*m_impl->core, sb, break_strain);
}

uint32_t World::soft_body_torn_edge_count(SoftBodyHandle sb) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return 0u;
	return world::core_soft_body_torn_edge_count(*m_impl->core, sb);
}

Result<void> World::set_soft_body_water_buoyancy(
	SoftBodyHandle sb, float vol_per_kg, float water_drag) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_soft_body_water_buoyancy(*m_impl->core, sb, vol_per_kg, water_drag);
}

Result<FemSolidHandle> World::create_fem_box(
	const WorldPos &origin, uint32_t nx, uint32_t ny, uint32_t nz,
	Vec3f half_extents, const FemSolidDesc &desc) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_create_fem_box(*m_impl->core, origin, nx, ny, nz, half_extents, desc);
}

Result<void> World::fem_apply_impulse_sphere(
	FemSolidHandle fem, Vec3f local_center, float radius, Vec3f impulse) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_fem_apply_impulse_sphere(*m_impl->core, fem, local_center, radius, impulse);
}

Result<uint32_t> World::fem_get_vertices(
	FemSolidHandle fem, std::span<Vec3f> out_local_pos) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_fem_get_vertices(*m_impl->core, fem, out_local_pos);
}

Result<FemSolidStatsReport> World::fem_get_stats(FemSolidHandle fem) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_fem_get_stats(*m_impl->core, fem);
}

bool World::destroy_fem_solid(FemSolidHandle fem) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return false;
	return world::core_destroy_fem_solid(*m_impl->core, fem);
}

Result<void> World::set_terrain_crater_threshold(TerrainHandle terrain, float energy_threshold_j) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_terrain_crater_threshold(*m_impl->core, terrain, energy_threshold_j);
}

Result<void> World::set_terrain_auto_ablation(
	TerrainHandle terrain, bool enabled, float threshold_j, float efficiency) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_terrain_auto_ablation(*m_impl->core, terrain, enabled, threshold_j, efficiency);
}

uint32_t World::terrain_auto_ejecta_count() const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return 0u;
	return world::core_terrain_auto_ejecta_count(*m_impl->core);
}

Result<void> World::em_set_body(const EmBodyDesc &desc) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_em_set_body(*m_impl->core, desc);
}

Result<uint32_t> World::em_add_field_region(const EmFieldRegionDesc &region) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_em_add_field_region(*m_impl->core, region);
}

void World::em_sample_field(const WorldPos &pos, Vec3d &out_e, Vec3d &out_b) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) {
		out_e = Vec3d::zero();
		out_b = Vec3d::zero();
		return;
	}
	world::core_em_sample_field(*m_impl->core, pos, out_e, out_b);
}

Result<void> World::thermal_set_body(const ThermalBodyDesc &desc) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_thermal_set_body(*m_impl->core, desc);
}

Result<uint32_t> World::thermal_add_star(const RadiationStarDesc &star) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_thermal_add_star(*m_impl->core, star);
}

Result<uint32_t> World::thermal_add_occluder(
	const WorldPos &center, double radius_m, BodyHandle owner) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_thermal_add_occluder(*m_impl->core, center, radius_m, owner);
}

Result<void> World::thermal_add_link(
	BodyHandle body_a, BodyHandle body_b, double conductance_w_k) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_thermal_add_link(*m_impl->core, body_a, body_b, conductance_w_k);
}

double World::thermal_get_temperature(BodyHandle body) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return 0.0;
	return world::core_thermal_get_temperature(*m_impl->core, body);
}

bool World::thermal_is_in_eclipse(const WorldPos &pos) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return false;
	return world::core_thermal_is_in_eclipse(*m_impl->core, pos);
}

Result<SubmergedVolumeReport> World::compute_shape_submerged_volume(
	ShapeHandle shape, const WorldPose &pose, const WorldPos &surface_point, Vec3d surface_normal) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_compute_shape_submerged_volume(*m_impl->core, shape, pose, surface_point, surface_normal);
}

Result<SubmergedVolumeReport> World::compute_body_submerged_volume(
	BodyHandle body, const WorldPos &surface_point, Vec3d surface_normal) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_compute_body_submerged_volume(*m_impl->core, body, surface_point, surface_normal);
}

} // namespace boil

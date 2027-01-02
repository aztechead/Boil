// Boil Physics Engine — Layer 7 Hermetic Public World Facade Extensions
// SPDX-License-Identifier: MIT

#include "L6_world/world_parity_ops.hpp"
#include "world_impl_private.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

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
	world::wait_if_pending_async_only(*m_impl->core);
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

// ---- Zero-Copy GPU Rendering Interop ----

namespace {

void fill_render_shape_params(
	const geom::ShapeStore &shapes, ShapeHandle shape,
	math::SimdDVec3 &out_local_pos, math::DQuat &out_local_rot, BodyRenderInstance &out_inst) noexcept {
	out_local_pos = math::SimdDVec3::zero();
	out_local_rot = math::DQuat::identity();
	out_inst.shape_kind = static_cast<uint32_t>(geom::ShapeKind::Empty);
	out_inst.half_extents = Vec3f{0.0f, 0.0f, 0.0f};
	out_inst.param0 = 0.0f;
	out_inst.param1 = 0.0f;
	const geom::ShapeRecord *rec = shapes.find(shape);
	if (rec == nullptr) return;
	math::SimdVec3 scale = math::SimdVec3::splat(1.0f);
	for (uint32_t depth = 0u; depth < 16u && rec != nullptr; ++depth) {
		if (rec->kind == geom::ShapeKind::Scaled) {
			scale = scale * rec->decorator.scale;
		} else if (rec->kind == geom::ShapeKind::Transformed) {
			out_local_pos += out_local_rot.rotate(math::SimdDVec3::from_vec3f(scale * rec->decorator.translation));
			out_local_rot = (out_local_rot * math::DQuat::from_quat_f32(rec->decorator.rotation)).normalized_or_identity();
		} else if (rec->kind == geom::ShapeKind::OffsetCom) {
			out_local_pos += out_local_rot.rotate(math::SimdDVec3::from_vec3f(scale * (-rec->decorator.com_offset)));
		} else {
			break;
		}
		const geom::ShapeRecord *child = shapes.find(rec->decorator.child);
		if (child == nullptr) break;
		rec = child;
	}
	const math::SimdVec3 abs_s = scale.abs();
	const float min_s = std::min(abs_s.x(), std::min(abs_s.y(), abs_s.z()));
	const float uniform_s = std::max(abs_s.x(), std::max(abs_s.y(), abs_s.z()));
	const float radial_s = std::max(abs_s.x(), abs_s.z());
	const float height_s = abs_s.y();
	const auto &p = rec->primitive.data;
	out_inst.shape_kind = static_cast<uint32_t>(rec->kind);
	switch (rec->kind) {
	case geom::ShapeKind::Sphere: { const float r = p.sphere.radius; out_inst.half_extents = {r * abs_s.x(), r * abs_s.y(), r * abs_s.z()}; out_inst.param0 = r * uniform_s; break; }
	case geom::ShapeKind::Box: out_inst.half_extents = world::to_vec3f(p.box.half_extents * abs_s); out_inst.param0 = p.box.convex_radius * min_s; break;
	case geom::ShapeKind::Capsule: { const float r = p.capsule.radius * radial_s, hh = p.capsule.half_height * height_s; out_inst.half_extents = {r, hh + r, r}; out_inst.param0 = r; out_inst.param1 = hh; break; }
	case geom::ShapeKind::TaperedCapsule: { const float tr = p.tapered_capsule.top_radius * radial_s, br = p.tapered_capsule.bottom_radius * radial_s, hh = p.tapered_capsule.half_height * height_s, mr = std::max(tr, br); out_inst.half_extents = {mr, hh + mr, mr}; out_inst.param0 = tr; out_inst.param1 = br; break; }
	case geom::ShapeKind::Cylinder: { const float r = p.cylinder.radius * radial_s, hh = p.cylinder.half_height * height_s; out_inst.half_extents = {r, hh, r}; out_inst.param0 = r; out_inst.param1 = hh; break; }
	case geom::ShapeKind::TaperedCylinder: { const float tr = p.tapered_cylinder.top_radius * radial_s, br = p.tapered_cylinder.bottom_radius * radial_s, hh = p.tapered_cylinder.half_height * height_s, mr = std::max(tr, br); out_inst.half_extents = {mr, hh, mr}; out_inst.param0 = tr; out_inst.param1 = br; break; }
	case geom::ShapeKind::Plane: out_inst.half_extents = world::to_vec3f(p.plane.normal); out_inst.param0 = p.plane.constant; break;
	case geom::ShapeKind::Empty: break;
	default:
		if (rec->local_bounds.is_valid()) {
			out_local_pos += out_local_rot.rotate(math::SimdDVec3::from_vec3f(scale * rec->local_bounds.center()));
			out_inst.half_extents = world::to_vec3f(rec->local_bounds.half_extents() * abs_s);
		}
		break;
	}
}

[[nodiscard]] const geom::HeightFieldGrid *find_planar_heightfield(
	const world::WorldCore &core, TerrainHandle terrain,
	const world::TerrainEntry *&out_entry, ErrorCode &out_err) noexcept {
	out_entry = core.terrains.find(terrain);
	if (out_entry == nullptr) {
		out_err = (core.spherical_terrains.find(world::untag_spherical_terrain(terrain)) != nullptr)
			? ErrorCode::UnsupportedOperation : ErrorCode::InvalidHandle;
		return nullptr;
	}
	const geom::HeightFieldGrid *hf = core.shapes.heightfield(out_entry->hf_payload);
	if (hf == nullptr) hf = out_entry->terrain.heightfield();
	if (hf == nullptr || !hf->is_initialized()) { out_err = ErrorCode::InvalidState; return nullptr; }
	out_err = ErrorCode::Ok;
	return hf;
}

template <typename TriT>
[[nodiscard]] Result<uint32_t> copy_triangles_u32(std::span<const TriT> tris, std::span<uint32_t> out_indices) noexcept {
	if (tris.size() > std::numeric_limits<uint32_t>::max() / 3u) return ErrorCode::OutOfCapacity;
	if (out_indices.data() == nullptr && out_indices.empty()) return static_cast<uint32_t>(tris.size() * 3u);
	const std::size_t n = std::min(tris.size(), out_indices.size() / 3u);
	for (std::size_t i = 0u; i < n; ++i) {
		out_indices[i * 3u + 0u] = tris[i].v0;
		out_indices[i * 3u + 1u] = tris[i].v1;
		out_indices[i * 3u + 2u] = tris[i].v2;
	}
	return static_cast<uint32_t>(n * 3u);
}

template <typename T>
[[nodiscard]] Result<uint32_t> copy_span_pod(std::span<const T> src, std::span<T> dst) noexcept {
	if (src.size() > std::numeric_limits<uint32_t>::max()) return ErrorCode::OutOfCapacity;
	if (dst.data() == nullptr && dst.empty()) return static_cast<uint32_t>(src.size());
	const std::size_t n = std::min(src.size(), dst.size());
	if (n > 0u) std::memcpy(dst.data(), src.data(), n * sizeof(T));
	return static_cast<uint32_t>(n);
}

} // namespace

Result<void> World::get_gpu_device_info(GpuDeviceInfoReport &out_info) const noexcept {
	out_info = GpuDeviceInfoReport{};
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	gpu::MetalRuntime *metal = m_impl->core->metal;
	if (metal == nullptr) return Result<void>::success();
	const gpu::DeviceInfo di = metal->device_info();
	std::memcpy(out_info.device_name, di.name, sizeof(out_info.device_name) - 1u);
	out_info.device_name[sizeof(out_info.device_name) - 1u] = '\0';
	out_info.recommended_max_working_set_bytes = di.recommended_max_working_set_bytes;
	out_info.max_threads_per_threadgroup = di.max_threads_per_threadgroup;
	out_info.unified_memory = di.unified_memory;
	out_info.supports_metal4 = di.supports_metal4;
	out_info.using_metal4_path = metal->using_metal4_path();
	out_info.supports_apple9 = di.supports_apple9;
	out_info.library_loaded = metal->has_library();
	return Result<void>::success();
}

Result<uint32_t> World::snapshot_render_instances(
	const WorldPos &camera_origin, bool active_only, std::span<BodyRenderInstance> out_instances) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const matter::SpacePos cam = world::to_space_pos(camera_origin);
	if (!cam.is_finite()) return ErrorCode::InvalidArgument;
	const world::WorldCore &core = *m_impl->core;
	const auto &bodies = core.bodies;
	const auto active_slots = bodies.active_slots();
	const uint32_t total = static_cast<uint32_t>(active_only ? active_slots.size() : bodies.size());
	if (out_instances.data() == nullptr && out_instances.empty()) return total;
	const uint32_t write_n = std::min(total, static_cast<uint32_t>(out_instances.size()));
	const auto positions = bodies.positions(); const auto rotations = bodies.rotations();
	const auto shapes = bodies.shapes(); const auto materials = bodies.materials();
	const auto user_data = bodies.user_data(); const auto motion_types = bodies.motion_types();
	const auto active_flags = bodies.active_flags(); const auto sensor_flags = bodies.is_sensor_flags();
	for (uint32_t i = 0u; i < write_n; ++i) {
		const uint32_t slot = active_only ? active_slots[i] : i;
		BodyRenderInstance inst{};
		math::SimdDVec3 local_pos = math::SimdDVec3::zero();
		math::DQuat local_rot = math::DQuat::identity();
		fill_render_shape_params(core.shapes, shapes[slot], local_pos, local_rot, inst);
		const math::DQuat body_rot = rotations[slot];
		const math::SimdDVec3 rel_d = (positions[slot] - cam) + body_rot.rotate(local_pos);
		const math::SimdQuat eff_q = (body_rot * local_rot).normalized_or_identity().to_quat_f32();
		inst.position_rel = world::to_vec3f(rel_d.to_vec3f());
		inst.rotation = Quatf{eff_q.x(), eff_q.y(), eff_q.z(), eff_q.w()};
		inst.body = bodies.handle_at_slot(slot);
		inst.material_id = materials[slot];
		inst.user_data = user_data[slot];
		inst.motion_type = motion_types[slot];
		inst.active = active_flags[slot];
		inst.flags = sensor_flags[slot] ? uint16_t{1u} : uint16_t{0u};
		inst.reserved = 0u;
		out_instances[i] = inst;
	}
	return write_n;
}

Result<TerrainGridInfoReport> World::get_terrain_grid_info(TerrainHandle terrain) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const world::TerrainEntry *entry = nullptr; ErrorCode err = ErrorCode::Ok;
	const geom::HeightFieldGrid *hf = find_planar_heightfield(*m_impl->core, terrain, entry, err);
	if (hf == nullptr) return err;
	return TerrainGridInfoReport{
		world::to_world_pos(entry->origin), world::to_vec3f(hf->cell_scale()),
		hf->width(), hf->height(), hf->revision(),
		hf->has_sdf_layer() || (entry->sdf_payload != kInvalidIndex)};
}

Result<uint32_t> World::copy_terrain_heights(TerrainHandle terrain, std::span<float> out_heights) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	// HeightFieldGrid heights are CPU-authoritative during step_pipeline (never mutated by async fluid/hair GPU batches).
	const world::TerrainEntry *entry = nullptr; ErrorCode err = ErrorCode::Ok;
	const geom::HeightFieldGrid *hf = find_planar_heightfield(*m_impl->core, terrain, entry, err);
	if (hf == nullptr) return err;
	return copy_span_pod(std::span<const float>(hf->heights_data(), hf->sample_count()), out_heights);
}

Result<WaterGridInfoReport> World::get_water_grid_info(FluidHandle water) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const fluid::WaterSolver *ws = m_impl->core->waters.find(water);
	if (ws == nullptr) return ErrorCode::InvalidHandle;
	return WaterGridInfoReport{
		world::to_world_pos(ws->desc().origin), ws->desc().surface_y,
		ws->shallow_origin_x(), ws->shallow_origin_z(), ws->shallow_cell_size(),
		ws->shallow_dim_x(), ws->shallow_dim_z(),
		ws->active_3d_dim_x(), ws->active_3d_dim_y(), ws->active_3d_dim_z(), ws->gpu_ready()};
}

Result<uint32_t> World::copy_water_surface(FluidHandle water, std::span<float> out_eta) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	// Tier-1 shallow_eta() is CPU-computed before step_3d_gpu() dispatches; skipping wait_if_pending_async avoids stalling async GPU-to-GPU overlap.
	const fluid::WaterSolver *ws = m_impl->core->waters.find(water);
	return (ws != nullptr) ? copy_span_pod(ws->shallow_eta(), out_eta) : Result<uint32_t>(ErrorCode::InvalidHandle);
}

Result<uint32_t> World::get_soft_body_triangles(SoftBodyHandle sb, std::span<uint32_t> out_indices) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const soft::SoftBodySim *sim = m_impl->core->soft_bodies.find(sb);
	return (sim != nullptr) ? copy_triangles_u32(sim->triangles(), out_indices) : Result<uint32_t>(ErrorCode::InvalidHandle);
}

Result<uint32_t> World::get_soft_body_edges(SoftBodyHandle sb, std::span<uint32_t> out_indices) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const soft::SoftBodySim *sim = m_impl->core->soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	const auto edges = sim->edges();
	if (out_indices.data() == nullptr && out_indices.empty()) {
		std::size_t live = 0u;
		for (const auto &e : edges) if (!e.torn) ++live;
		if (live > std::numeric_limits<uint32_t>::max() / 2u) return ErrorCode::OutOfCapacity;
		return static_cast<uint32_t>(live * 2u);
	}
	const std::size_t max_edges = out_indices.size() / 2u;
	std::size_t written = 0u;
	for (const auto &e : edges) {
		if (e.torn) continue;
		if (written >= max_edges) break;
		out_indices[written * 2u + 0u] = e.v0;
		out_indices[written * 2u + 1u] = e.v1;
		++written;
	}
	return static_cast<uint32_t>(written * 2u);
}

Result<WorldPos> World::get_fem_origin(FemSolidHandle fem) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const soft::FemSolidSim *sim = m_impl->core->fem_solids.find(fem);
	return (sim != nullptr) ? Result<WorldPos>(world::to_world_pos(sim->origin())) : Result<WorldPos>(ErrorCode::InvalidHandle);
}

Result<uint32_t> World::get_fem_surface_triangles(FemSolidHandle fem, std::span<uint32_t> out_indices) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const soft::FemSolidSim *sim = m_impl->core->fem_solids.find(fem);
	return (sim != nullptr) ? copy_triangles_u32(sim->surface_tris(), out_indices) : Result<uint32_t>(ErrorCode::InvalidHandle);
}

Result<WorldPos> World::get_hair_origin(HairHandle hair) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const soft::HairSim *sim = m_impl->core->hairs.find(hair);
	return (sim != nullptr) ? Result<WorldPos>(world::to_world_pos(sim->origin())) : Result<WorldPos>(ErrorCode::InvalidHandle);
}

Result<uint32_t> World::get_hair_strand_offsets(HairHandle hair, std::span<uint32_t> out_offsets) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const soft::HairSim *sim = m_impl->core->hairs.find(hair);
	return (sim != nullptr) ? copy_span_pod(sim->strand_offsets(), out_offsets) : Result<uint32_t>(ErrorCode::InvalidHandle);
}

} // namespace boil

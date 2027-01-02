// Boil Physics Engine — Layer 7 Hermetic Public World Facade (Wave 2A Parity & Metal 4 Interop)
// SPDX-License-Identifier: MIT

#include "L6_world/world_parity_ops.hpp"
#include "world_impl_private.hpp"

namespace boil {

Result<void> World::set_body_is_sensor(BodyHandle body, bool is_sensor) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_body_is_sensor(*m_impl->core, body, is_sensor);
}

Result<void> World::set_body_collision_group(BodyHandle body, uint32_t group, uint32_t subgroup) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_body_collision_group(*m_impl->core, body, group, subgroup);
}

Result<void> World::set_joint_fatigue_yield(
	ConstraintHandle joint, float fatigue_threshold_n, float fatigue_decay_rate, float yield_force_n) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_joint_fatigue_yield(
		*m_impl->core, joint, fatigue_threshold_n, fatigue_decay_rate, yield_force_n);
}

Result<void> World::set_joint_collide_connected(ConstraintHandle joint, bool collide_connected) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_joint_collide_connected(*m_impl->core, joint, collide_connected);
}

Result<void> World::set_joint_six_dof_limits(
	ConstraintHandle joint, uint8_t dof_limited_mask, const float dof_min[6], const float dof_max[6]) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_joint_six_dof_limits(*m_impl->core, joint, dof_limited_mask, dof_min, dof_max);
}

Result<void> World::set_atmosphere_gas_and_gusts(
	double sea_level_pressure_pa, double gas_constant_r, double temperature_k, double adiabatic_index,
	float gust_strength, float gust_frequency_hz, uint32_t wake_jacobi_iterations,
	float default_magnus_coeff) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_atmosphere_gas_and_gusts(
		*m_impl->core, sea_level_pressure_pa, gas_constant_r, temperature_k, adiabatic_index,
		gust_strength, gust_frequency_hz, wake_jacobi_iterations, default_magnus_coeff);
}

Result<KeplerElementsReport> World::compute_orbital_elements(
	BodyHandle body, const WorldPos &primary_pos, Vec3d primary_vel, double mu_gm) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_compute_orbital_elements(*m_impl->core, body, primary_pos, primary_vel, mu_gm);
}

void World::set_async_gpu_step(bool enabled) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return;
	m_impl->core->async_gpu_step = enabled;
	if (!enabled) {
		world::wait_if_pending_async(*m_impl->core);
	}
}

bool World::async_gpu_step() const noexcept {
	return (m_impl != nullptr && m_impl->core != nullptr) ? m_impl->core->async_gpu_step : false;
}

Result<void> World::wait_gpu_idle() noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	if (m_impl->core->metal == nullptr) return Result<void>::success();
	return m_impl->core->metal->wait_pending_async();
}

void *World::get_metal_device_unretained() const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr || m_impl->core->metal == nullptr) return nullptr;
	return m_impl->core->metal->native_device_unretained();
}

Result<void> World::get_gpu_sync_event(
	void *&out_mtl_shared_event_unretained, uint64_t &out_last_value) const noexcept {
	out_mtl_shared_event_unretained = nullptr;
	out_last_value = 0u;
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	gpu::MetalRuntime *metal = m_impl->core->metal;
	if (metal == nullptr) return ErrorCode::MetalUnavailable;
	void *ev = metal->native_sync_event_unretained();
	if (ev == nullptr) return ErrorCode::MetalUnavailable;
	out_mtl_shared_event_unretained = ev;
	out_last_value = metal->last_signaled_sync_value();
	return Result<void>::success();
}

Result<void> World::set_gpu_read_fence(void *mtl_shared_event_unretained, uint64_t value) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	if (m_impl->core->metal == nullptr) return ErrorCode::MetalUnavailable;
	m_impl->core->metal->set_external_read_fence(mtl_shared_event_unretained, value);
	return Result<void>::success();
}

Result<DomainGpuBufferReport> World::get_domain_gpu_buffer(
	uint32_t domain_kind, uint32_t handle_index, uint32_t handle_gen, uint32_t channel) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	DomainGpuBufferReport report{};
	const Result<void> res = world::core_get_domain_gpu_buffer(
		*m_impl->core, domain_kind, handle_index, handle_gen, channel, report);
	if (!res.ok()) return res.error();
	return report;
}

void World::release_native_gpu_object(void *obj) noexcept {
	gpu::MetalRuntime::release_native_object(obj);
}

Result<void> World::apply_force_at_offset(
	BodyHandle body, Vec3d force_world, Vec3d local_offset) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_apply_force_at_offset(*m_impl->core, body, force_world, local_offset);
}

Result<void> World::set_air_wake_origin(const WorldPos &origin) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_air_wake_origin(*m_impl->core, origin);
}

Result<void> World::inject_air_wake_impulse(
	const WorldPos &world_pos, Vec3f delta_velocity, float radius_m) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_inject_air_wake_impulse(*m_impl->core, world_pos, delta_velocity, radius_m);
}

Result<void> World::inject_air_wake_momentum(
	const WorldPos &world_pos, Vec3f impulse_ns, float rho_kg_m3, float radius_m) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_inject_air_wake_momentum(*m_impl->core, world_pos, impulse_ns, rho_kg_m3, radius_m);
}

Result<void> World::set_aero_surface(
	uint32_t surface_index, const AeroSurfaceDesc &surface) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_aero_surface(*m_impl->core, surface_index, surface);
}

Result<void> World::deactivate_aero_surface(uint32_t surface_index) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_deactivate_aero_surface(*m_impl->core, surface_index);
}

Result<void> World::set_body_mass_properties_ex(
	BodyHandle body, float new_mass, Vec3d com_shift_local,
	float ixx, float iyy, float izz, float ixy, float ixz, float iyz, uint8_t mode) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_body_mass_properties_ex(
		*m_impl->core, body, new_mass, com_shift_local, ixx, iyy, izz, ixy, ixz, iyz, mode);
}

Result<void> World::configure_collision_group(uint32_t group, bool enable_subgroups) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_configure_collision_group(*m_impl->core, group, enable_subgroups);
}

Result<void> World::set_collision_group_pair(
	uint32_t group, uint32_t subgroup_a, uint32_t subgroup_b, bool collide) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_collision_group_pair(*m_impl->core, group, subgroup_a, subgroup_b, collide);
}

Result<void> World::ignore_collision_subgroup(uint32_t group, uint32_t subgroup, bool ignored) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_ignore_collision_subgroup(*m_impl->core, group, subgroup, ignored);
}

Result<void> World::release_collision_group(uint32_t group) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_release_collision_group(*m_impl->core, group);
}

Result<void> World::set_character_pose(
	CharacterHandle ch, const WorldPos &position, Vec3d velocity) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_character_pose(*m_impl->core, ch, position, velocity);
}

Result<void> World::set_character_frame_ex(
	CharacterHandle ch, const CharacterFrameDesc &frame, bool preserve_world_pose) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_character_frame_ex(*m_impl->core, ch, frame, preserve_world_pose);
}

Result<CharacterFrameDesc> World::get_character_frame(CharacterHandle ch) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_get_character_frame(*m_impl->core, ch);
}

Result<ShapeHandle> World::create_compound_shape_ex(
	std::span<const CompoundChildExDesc> children) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_create_compound_shape_ex(*m_impl->core, children);
}

Result<SubShapeDecodeReport> World::decode_shape_sub_shape(
	ShapeHandle shape, uint64_t sub_shape_id) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_decode_shape_sub_shape(*m_impl->core, shape, sub_shape_id);
}

Result<ShapeHandle> World::create_triangle_mesh_shape_ex(
	std::span<const Vec3f> vertices, std::span<const uint32_t> indices,
	std::span<const MaterialId> triangle_materials) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_create_triangle_mesh_shape_ex(*m_impl->core, vertices, indices, triangle_materials);
}

Result<void> World::rebind_joint_ex(
	ConstraintHandle joint, BodyHandle new_a, Vec3f new_local_pos_a,
	Vec3f new_local_axis_a, Vec3f new_local_normal_a,
	BodyHandle new_b, Vec3f new_local_pos_b,
	Vec3f new_local_axis_b, Vec3f new_local_normal_b,
	Quatf new_ref_rel_rot, bool preserve_warm_start) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_rebind_joint_ex(
		*m_impl->core, joint, new_a, new_local_pos_a, new_local_axis_a, new_local_normal_a,
		new_b, new_local_pos_b, new_local_axis_b, new_local_normal_b,
		new_ref_rel_rot, preserve_warm_start);
}

Result<SoftBodyHandle> World::create_soft_mesh(
	const WorldPos &origin, std::span<const Vec3f> vertices, std::span<const float> inv_masses,
	std::span<const uint32_t> edge_indices, std::span<const float> edge_compliances,
	std::span<const uint32_t> tri_indices) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_create_soft_mesh(
		*m_impl->core, origin, vertices, inv_masses, edge_indices, edge_compliances, tri_indices);
}

Result<void> World::clear_soft_body_ignored_bodies(SoftBodyHandle sb) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_clear_soft_body_ignored_bodies(*m_impl->core, sb);
}

Result<void> World::set_soft_body_vertex_inv_mass(
	SoftBodyHandle sb, uint32_t vertex, float inv_mass) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_soft_body_vertex_inv_mass(*m_impl->core, sb, vertex, inv_mass);
}

Result<uint32_t> World::get_soft_body_velocities(
	SoftBodyHandle sb, std::span<Vec3f> out_vel) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_get_soft_body_velocities(*m_impl->core, sb, out_vel);
}

Result<void> World::set_soft_body_velocities(
	SoftBodyHandle sb, std::span<const Vec3f> in_vel) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_soft_body_velocities(*m_impl->core, sb, in_vel);
}

Result<SoftBodyHandle> World::create_soft_mesh_ex(
	const WorldPos &origin, std::span<const Vec3f> vertices, std::span<const float> inv_masses,
	std::span<const uint32_t> edge_indices, std::span<const float> edge_compliances,
	std::span<const uint8_t> edge_tension_only, std::span<const uint32_t> tri_indices,
	const SoftMeshDesc &desc) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_create_soft_mesh_ex(
		*m_impl->core, origin, vertices, inv_masses, edge_indices, edge_compliances,
		edge_tension_only, tri_indices, desc);
}

Result<void> World::set_soft_body_edge_rest_lengths(
	SoftBodyHandle sb, std::span<const uint32_t> edge_indices, std::span<const float> rest_lengths) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_soft_body_edge_rest_lengths(*m_impl->core, sb, edge_indices, rest_lengths);
}

Result<SoftPinReaction> World::get_soft_body_pin_reaction(
	SoftBodyHandle sb, BodyHandle body_filter) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_get_soft_body_pin_reaction(*m_impl->core, sb, body_filter);
}

namespace {

[[nodiscard]] ShapeDistanceHitReport from_core_dist(const world::CoreShapeDistanceHit &c) noexcept {
	return ShapeDistanceHitReport{
		c.valid, c.overlapping, c.signed_distance, c.point_a, c.point_b,
		c.normal, c.sub_shape_a, c.sub_shape_b, c.material_a, c.material_b};
}

} // namespace

Result<ShapeDistanceHitReport> World::query_shapes_distance(
	ShapeHandle shape_a, const WorldPose &pose_a, ShapeHandle shape_b, const WorldPose &pose_b,
	double max_distance) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const auto res = world::core_query_shapes_distance(*m_impl->core, shape_a, pose_a, shape_b, pose_b, max_distance);
	if (!res.ok()) return res.error();
	return from_core_dist(res.value());
}

Result<ShapeDistanceHitReport> World::query_bodies_distance(
	BodyHandle body_a, BodyHandle body_b, double max_distance) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const auto res = world::core_query_bodies_distance(*m_impl->core, body_a, body_b, max_distance);
	if (!res.ok()) return res.error();
	return from_core_dist(res.value());
}

Result<RayHitReport> World::query_shape_ray(
	ShapeHandle shape, const WorldPose &pose, const WorldPos &origin, Vec3d direction,
	double max_distance, bool cull_backfaces) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_query_shape_ray(*m_impl->core, shape, pose, origin, direction, max_distance, cull_backfaces);
}

RayHitReport World::ray_cast_ex(
	const WorldPos &origin, Vec3d direction, double max_distance,
	const QueryFilterDesc &filter, bool cull_backfaces) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return RayHitReport{};
	return world::core_ray_cast_ex(*m_impl->core, origin, direction, max_distance, filter, cull_backfaces);
}

uint32_t World::ray_cast_all_ex(
	const WorldPos &origin, Vec3d direction, double max_distance, const QueryFilterDesc &filter,
	bool cull_backfaces, std::span<RayHitReport> out_hits) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return 0u;
	return world::core_ray_cast_all_ex(*m_impl->core, origin, direction, max_distance, filter, cull_backfaces, out_hits);
}

Result<BodyMassPropsReport> World::get_body_mass_props(BodyHandle body) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const auto res = world::core_get_body_mass_props(*m_impl->core, body);
	if (!res.ok()) return res.error();
	const world::CoreBodyMassProps &c = res.value();
	BodyMassPropsReport out{c.mass, c.inv_mass, c.inertia_diag, c.inertia_rot, {}};
	for (uint32_t i = 0u; i < 6u; ++i) out.world_inertia_sym6[i] = c.world_inertia_sym6[i];
	return out;
}

Result<WorldBoundsReport> World::get_body_bounds(BodyHandle body) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const auto res = world::core_get_body_bounds(*m_impl->core, body);
	if (!res.ok()) return res.error();
	const world::CoreWorldBounds &c = res.value();
	return WorldBoundsReport{c.min, c.max, c.valid};
}

Result<ShapeMassPropsReport> World::compute_shape_mass_props(
	ShapeHandle shape, float density_kg_m3) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const auto res = world::core_compute_shape_mass_props(*m_impl->core, shape, density_kg_m3);
	if (!res.ok()) return res.error();
	const world::CoreShapeMassProps &c = res.value();
	ShapeMassPropsReport out{c.mass, c.center_of_mass, {}};
	for (uint32_t i = 0u; i < 6u; ++i) out.inertia_sym6[i] = c.inertia_sym6[i];
	return out;
}

uint32_t World::drain_contact_events_ex(std::span<ContactEventExReport> out_events) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return 0u;
	if (out_events.empty()) {
		return world::core_drain_contact_events_ex(*m_impl->core, std::span<world::CoreContactEventEx>{});
	}
	static_assert(sizeof(ContactEventExReport) == sizeof(world::CoreContactEventEx));
	static_assert(alignof(ContactEventExReport) == alignof(world::CoreContactEventEx));
	world::CoreContactEventEx stack_buf[64];
	core::AlignedBuffer<world::CoreContactEventEx> heap_buf;
	std::span<world::CoreContactEventEx> dst;
	if (out_events.size() <= 64u) {
		dst = std::span<world::CoreContactEventEx>(stack_buf, out_events.size());
	} else {
		if (heap_buf.try_resize(out_events.size()) != ErrorCode::Ok) return 0u;
		dst = heap_buf.span();
	}
	const uint32_t n = world::core_drain_contact_events_ex(*m_impl->core, dst);
	for (uint32_t i = 0u; i < n; ++i) {
		out_events[i] = ContactEventExReport{dst[i].base, dst[i].impulse_vec, dst[i].post_closing_speed};
	}
	return n;
}

Result<JointDofMotorTelemetryReport> World::get_joint_dof_motor_telemetry(
	ConstraintHandle joint) const noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	const auto res = world::core_get_joint_dof_motor_telemetry(*m_impl->core, joint);
	if (!res.ok()) return res.error();
	const world::CoreJointDofMotorTelemetry &c = res.value();
	JointDofMotorTelemetryReport out{};
	for (uint32_t k = 0u; k < 6u; ++k) {
		out.impulse[k] = c.impulse[k];
		out.work_joules[k] = c.work_joules[k];
		out.positive_work_joules[k] = c.positive_work_joules[k];
		out.impulse_sq_over_dt[k] = c.impulse_sq_over_dt[k];
	}
	out.solved = c.solved;
	return out;
}

Result<void> World::update_planetary_atmosphere(
	const WorldPos &planet_center, double planet_radius, double sea_level_density,
	double scale_height, double vacuum_cutoff_m,
	Vec3d planet_velocity, Vec3d planet_angular_velocity) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_update_planetary_atmosphere(
		*m_impl->core, planet_center, planet_radius, sea_level_density,
		scale_height, vacuum_cutoff_m, planet_velocity, planet_angular_velocity);
}

Result<void> World::bind_atmosphere_frame(FrameHandle frame) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_bind_atmosphere_frame(*m_impl->core, frame);
}

Result<void> World::transform_soft_body(
	SoftBodyHandle sb, const WorldPos &old_pivot, const WorldPos &new_pivot,
	Quatd turn_quat, Vec3d old_vel, Vec3d new_vel, Vec3d spin_delta) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_transform_soft_body(
		*m_impl->core, sb, old_pivot, new_pivot, turn_quat, old_vel, new_vel, spin_delta);
}

Result<void> World::set_soft_body_vertices(
	SoftBodyHandle sb, const WorldPos &new_origin, std::span<const Vec3f> local_pos) noexcept {
	if (m_impl == nullptr || m_impl->core == nullptr) return ErrorCode::InvalidState;
	return world::core_set_soft_body_vertices(*m_impl->core, sb, new_origin, local_pos);
}

} // namespace boil

// Boil Physics Engine — Layer 6 Wave 2A Parity & Domain GPU Interop Ops
// SPDX-License-Identifier: MIT

#pragma once

#include "L6_world/world_impl.hpp"

#include <boil/desc.hpp>
#include <boil/handles.hpp>
#include <boil/result.hpp>

#include <cstdint>

namespace boil::world {

inline void wait_if_pending_async(const WorldCore &core) noexcept {
	if (core.metal != nullptr && core.metal->has_pending_async()) {
		(void)core.metal->wait_pending_async();
	}
}

inline void wait_if_pending_async_only(const WorldCore &core) noexcept {
	if (core.metal != nullptr && core.metal->has_pending_async()) {
		(void)core.metal->wait_pending_async_only();
	}
}

[[nodiscard]] Result<void> core_set_body_is_sensor(
	WorldCore &core, BodyHandle body, bool is_sensor) noexcept;

[[nodiscard]] Result<void> core_set_body_collision_group(
	WorldCore &core, BodyHandle body, uint32_t group, uint32_t subgroup) noexcept;

[[nodiscard]] Result<void> core_set_joint_fatigue_yield(
	WorldCore &core, ConstraintHandle joint,
	float fatigue_threshold_n, float fatigue_decay_rate, float yield_force_n) noexcept;

[[nodiscard]] Result<void> core_set_joint_collide_connected(
	WorldCore &core, ConstraintHandle joint, bool collide_connected) noexcept;

[[nodiscard]] Result<void> core_set_joint_six_dof_limits(
	WorldCore &core, ConstraintHandle joint,
	uint8_t dof_limited_mask, const float dof_min[6], const float dof_max[6]) noexcept;

[[nodiscard]] Result<void> core_set_atmosphere_gas_and_gusts(
	WorldCore &core,
	double sea_level_pressure_pa, double gas_constant_r, double temperature_k, double adiabatic_index,
	float gust_strength, float gust_frequency_hz, uint32_t wake_jacobi_iterations,
	float default_magnus_coeff) noexcept;

[[nodiscard]] Result<KeplerElementsReport> core_compute_orbital_elements(
	const WorldCore &core, BodyHandle body, const WorldPos &primary_pos, Vec3d primary_vel,
	double mu_gm) noexcept;

[[nodiscard]] Result<void> core_get_domain_gpu_buffer(
	const WorldCore &core, uint32_t domain_kind,
	uint32_t handle_index, uint32_t handle_gen, uint32_t channel,
	DomainGpuBufferReport &out_report) noexcept;

[[nodiscard]] Result<void> core_apply_force_at_offset(
	WorldCore &core, BodyHandle body, Vec3d force_world, Vec3d local_offset) noexcept;

[[nodiscard]] Result<void> core_set_air_wake_origin(
	WorldCore &core, const WorldPos &origin) noexcept;

[[nodiscard]] Result<void> core_inject_air_wake_impulse(
	WorldCore &core, const WorldPos &world_pos, Vec3f delta_velocity, float radius_m) noexcept;

[[nodiscard]] Result<void> core_inject_air_wake_momentum(
	WorldCore &core, const WorldPos &world_pos, Vec3f impulse_ns, float rho_kg_m3, float radius_m) noexcept;

[[nodiscard]] Result<void> core_set_aero_surface(
	WorldCore &core, uint32_t surface_index, const AeroSurfaceDesc &surface) noexcept;

[[nodiscard]] Result<void> core_deactivate_aero_surface(
	WorldCore &core, uint32_t surface_index) noexcept;

[[nodiscard]] Result<void> core_set_body_mass_properties_ex(
	WorldCore &core, BodyHandle body, float new_mass, Vec3d com_shift_local,
	float ixx, float iyy, float izz, float ixy, float ixz, float iyz, uint8_t mode) noexcept;

[[nodiscard]] Result<void> core_configure_collision_group(
	WorldCore &core, uint32_t group, bool enable_subgroups) noexcept;

[[nodiscard]] Result<void> core_set_collision_group_pair(
	WorldCore &core, uint32_t group, uint32_t subgroup_a, uint32_t subgroup_b, bool collide) noexcept;

[[nodiscard]] Result<void> core_ignore_collision_subgroup(
	WorldCore &core, uint32_t group, uint32_t subgroup, bool ignored) noexcept;

[[nodiscard]] Result<void> core_release_collision_group(
	WorldCore &core, uint32_t group) noexcept;

[[nodiscard]] Result<void> core_set_character_pose(
	WorldCore &core, CharacterHandle ch, const WorldPos &position, Vec3d velocity) noexcept;

[[nodiscard]] Result<void> core_set_character_frame_ex(
	WorldCore &core, CharacterHandle ch, const CharacterFrameDesc &frame, bool preserve_world_pose) noexcept;

[[nodiscard]] Result<CharacterFrameDesc> core_get_character_frame(
	const WorldCore &core, CharacterHandle ch) noexcept;

[[nodiscard]] Result<ShapeHandle> core_create_compound_shape_ex(
	WorldCore &core, std::span<const CompoundChildExDesc> children) noexcept;

[[nodiscard]] Result<SubShapeDecodeReport> core_decode_shape_sub_shape(
	const WorldCore &core, ShapeHandle shape, uint64_t sub_shape_id) noexcept;

[[nodiscard]] Result<ShapeHandle> core_create_triangle_mesh_shape_ex(
	WorldCore &core, std::span<const Vec3f> vertices, std::span<const uint32_t> indices,
	std::span<const MaterialId> triangle_materials) noexcept;

[[nodiscard]] Result<void> core_rebind_joint_ex(
	WorldCore &core, ConstraintHandle joint,
	BodyHandle new_a, Vec3f new_local_pos_a, Vec3f new_local_axis_a, Vec3f new_local_normal_a,
	BodyHandle new_b, Vec3f new_local_pos_b, Vec3f new_local_axis_b, Vec3f new_local_normal_b,
	Quatf new_ref_rel_rot, bool preserve_warm_start) noexcept;

[[nodiscard]] Result<SoftBodyHandle> core_create_soft_mesh(
	WorldCore &core, const WorldPos &origin,
	std::span<const Vec3f> vertices, std::span<const float> inv_masses,
	std::span<const uint32_t> edge_indices, std::span<const float> edge_compliances,
	std::span<const uint32_t> tri_indices) noexcept;

[[nodiscard]] Result<void> core_clear_soft_body_ignored_bodies(
	WorldCore &core, SoftBodyHandle sb) noexcept;

[[nodiscard]] Result<void> core_set_soft_body_vertex_inv_mass(
	WorldCore &core, SoftBodyHandle sb, uint32_t vertex, float inv_mass) noexcept;

[[nodiscard]] Result<uint32_t> core_get_soft_body_velocities(
	const WorldCore &core, SoftBodyHandle sb, std::span<Vec3f> out_vel) noexcept;

[[nodiscard]] Result<void> core_set_soft_body_velocities(
	WorldCore &core, SoftBodyHandle sb, std::span<const Vec3f> in_vel) noexcept;

} // namespace boil::world

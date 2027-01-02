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

} // namespace boil::world

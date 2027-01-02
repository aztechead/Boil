// Boil Physics Engine — Layer 6 Wave 2A Parity & Domain GPU Interop Ops
// SPDX-License-Identifier: MIT

#include "L6_world/world_parity_ops.hpp"

#include "L3_matter/orbital_rails.hpp"

#include <algorithm>
#include <cmath>

namespace boil::world {

namespace {

inline constexpr uint32_t kGpuDomainWater3dVel = 0u;
inline constexpr uint32_t kGpuDomainWater3dPressure = 1u;
inline constexpr uint32_t kGpuDomainAir3dWakeVel = 2u;
inline constexpr uint32_t kGpuDomainHairPosSoa = 3u;

inline constexpr uint32_t kGpuFmtF32 = 0u;
inline constexpr uint32_t kGpuFmtF16x4 = 1u;
inline constexpr uint32_t kGpuFmtF16 = 2u;

} // namespace

Result<void> core_set_body_is_sensor(
	WorldCore &core, BodyHandle body, bool is_sensor) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (!core.bodies.set_is_sensor(body, is_sensor)) return ErrorCode::InvalidHandle;
	core.manifold_cache.invalidate_slot(slot);
	return Result<void>::success();
}

Result<void> core_set_body_collision_group(
	WorldCore &core, BodyHandle body, uint32_t group, uint32_t subgroup) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (!core.bodies.set_collision_group_subgroup(body, group, subgroup)) return ErrorCode::InvalidHandle;
	core.manifold_cache.invalidate_slot(slot);
	sync_single_body_bounds(core, slot);
	core.broadphase.optimize();
	return Result<void>::success();
}

Result<void> core_set_joint_fatigue_yield(
	WorldCore &core, ConstraintHandle joint,
	float fatigue_threshold_n, float fatigue_decay_rate, float yield_force_n) noexcept {
	if (!std::isfinite(fatigue_threshold_n) || fatigue_threshold_n < 0.0f ||
	    !std::isfinite(fatigue_decay_rate) || fatigue_decay_rate < 0.0f ||
	    !std::isfinite(yield_force_n) || yield_force_n < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	rigid::ConstraintEntry *e = core.constraints.find(joint);
	if (e == nullptr) return ErrorCode::InvalidHandle;
	if (e->reaction.broken) return ErrorCode::InvalidState;
	e->desc.fatigue_threshold_n = fatigue_threshold_n;
	e->desc.fatigue_decay_rate = fatigue_decay_rate;
	e->desc.yield_force_n = yield_force_n;
	return Result<void>::success();
}

Result<void> core_set_joint_collide_connected(
	WorldCore &core, ConstraintHandle joint, bool collide_connected) noexcept {
	rigid::ConstraintEntry *e = core.constraints.find(joint);
	if (e == nullptr) return ErrorCode::InvalidHandle;
	e->desc.collide_connected = collide_connected;
	if (!collide_connected) {
		const std::size_t bc = core.bodies.size();
		if (e->desc.body_a != kInvalidIndex && e->desc.body_a < bc) {
			core.manifold_cache.invalidate_slot(e->desc.body_a);
		}
		if (e->desc.body_b != kInvalidIndex && e->desc.body_b < bc) {
			core.manifold_cache.invalidate_slot(e->desc.body_b);
		}
	}
	return Result<void>::success();
}

Result<void> core_set_joint_six_dof_limits(
	WorldCore &core, ConstraintHandle joint,
	uint8_t dof_limited_mask, const float dof_min[6], const float dof_max[6]) noexcept {
	if (dof_min == nullptr || dof_max == nullptr) return ErrorCode::InvalidArgument;
	const uint8_t masked = static_cast<uint8_t>(dof_limited_mask & 0x3Fu);
	for (uint32_t i = 0u; i < 6u; ++i) {
		if (!std::isfinite(dof_min[i]) || !std::isfinite(dof_max[i])) {
			return ErrorCode::InvalidArgument;
		}
		if ((masked & static_cast<uint8_t>(1u << i)) != 0u && dof_min[i] > dof_max[i]) {
			return ErrorCode::InvalidArgument;
		}
	}
	rigid::ConstraintEntry *e = core.constraints.find(joint);
	if (e == nullptr) return ErrorCode::InvalidHandle;
	if (e->desc.kind != rigid::ConstraintKind::SixDof) return ErrorCode::InvalidArgument;
	if (e->reaction.broken) return ErrorCode::InvalidState;
	e->desc.dof_limited_mask = masked;
	e->desc.enable_limits = (masked != 0u);
	for (uint32_t i = 0u; i < 6u; ++i) {
		e->desc.dof_min[i] = dof_min[i];
		e->desc.dof_max[i] = dof_max[i];
	}
	for (uint32_t i = 0u; i < 3u; ++i) {
		if ((e->desc.dof_locked_mask & static_cast<uint8_t>(1u << i)) == 0u) e->linear[i].total_lambda = 0.0f;
		if ((e->desc.dof_locked_mask & static_cast<uint8_t>(1u << (i + 3u))) == 0u) e->angular[i].total_lambda = 0.0f;
	}
	return Result<void>::success();
}

Result<void> core_set_atmosphere_gas_and_gusts(
	WorldCore &core,
	double sea_level_pressure_pa, double gas_constant_r, double temperature_k, double adiabatic_index,
	float gust_strength, float gust_frequency_hz, uint32_t wake_jacobi_iterations,
	float default_magnus_coeff) noexcept {
	if (!core.has_atmosphere) return ErrorCode::InvalidState;
	if (!std::isfinite(sea_level_pressure_pa) || sea_level_pressure_pa <= 0.0 ||
	    !std::isfinite(gas_constant_r) || gas_constant_r <= 0.0 ||
	    !std::isfinite(temperature_k) || temperature_k <= 0.0 ||
	    !std::isfinite(adiabatic_index) || adiabatic_index <= 0.0 ||
	    !std::isfinite(gust_strength) || gust_strength < 0.0f ||
	    !std::isfinite(gust_frequency_hz) || gust_frequency_hz < 0.0f ||
	    wake_jacobi_iterations == 0u ||
	    !std::isfinite(default_magnus_coeff) || default_magnus_coeff < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	fluid::AtmosphereDesc ad = core.air.atmosphere();
	const uint32_t clamped_iters = std::clamp(wake_jacobi_iterations, 1u, 128u);
	const bool iters_changed = (ad.wake_jacobi_iterations != clamped_iters);
	ad.sea_level_pressure = sea_level_pressure_pa;
	ad.gas_constant_r = gas_constant_r;
	ad.temperature_k = temperature_k;
	ad.adiabatic_index = adiabatic_index;
	ad.gust_strength = gust_strength;
	ad.gust_frequency = gust_frequency_hz;
	ad.default_magnus_coeff = default_magnus_coeff;
	core.air.set_atmosphere(ad);
	if (iters_changed) {
		return core.air.reconfigure_wake(ad.enable_wake_pressure_projection, clamped_iters);
	}
	return Result<void>::success();
}

Result<KeplerElementsReport> core_compute_orbital_elements(
	const WorldCore &core, BodyHandle body, const WorldPos &primary_pos, Vec3d primary_vel,
	double mu_gm) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	const matter::SpacePos p_pos = to_space_pos(primary_pos);
	const math::SimdDVec3 p_vel = to_dvec3(primary_vel);
	if (!p_pos.is_finite() || !p_vel.is_finite() || !std::isfinite(mu_gm) || mu_gm <= 0.0) {
		return ErrorCode::InvalidArgument;
	}
	const math::SimdDVec3 r = core.bodies.positions()[slot] - p_pos;
	const math::SimdDVec3 v = core.bodies.linear_velocities()[slot] - p_vel;
	const Result<matter::OrbitalElements> el_res = matter::compute_orbital_elements(r, v, mu_gm);
	if (!el_res.ok()) return el_res.error();
	const matter::OrbitalElements &el = el_res.value();
	return KeplerElementsReport{
		el.semi_major_axis, el.eccentricity, el.inclination_rad,
		el.periapsis, el.apoapsis, el.period_s, el.specific_energy};
}

Result<void> core_get_domain_gpu_buffer(
	const WorldCore &core, uint32_t domain_kind,
	uint32_t handle_index, uint32_t handle_gen, uint32_t channel,
	DomainGpuBufferReport &out_report) noexcept {
	out_report = DomainGpuBufferReport{};
	gpu::BufferHandle buf{};
	uint32_t act_x = 0u, act_y = 0u, act_z = 0u;
	uint32_t alloc_x = 0u, alloc_y = 0u, alloc_z = 0u;
	uint32_t fmt = kGpuFmtF32;

	switch (domain_kind) {
	case kGpuDomainWater3dVel:
	case kGpuDomainWater3dPressure: {
		if (channel != 0u) return ErrorCode::InvalidArgument;
		const FluidHandle wh = FluidHandle::make(handle_index, handle_gen);
		const fluid::WaterSolver *ws = core.waters.find(wh);
		if (ws == nullptr) return ErrorCode::InvalidHandle;
		if (core.metal == nullptr || !ws->gpu_ready()) return ErrorCode::UnsupportedOperation;
		buf = (domain_kind == kGpuDomainWater3dVel) ? ws->gpu_vel_buffer() : ws->gpu_pressure_buffer();
		if (!buf.is_valid()) return ErrorCode::UnsupportedOperation;
		act_x = ws->active_3d_dim_x();
		act_y = ws->active_3d_dim_y();
		act_z = ws->active_3d_dim_z();
		alloc_x = ws->gpu_alloc_dim_x();
		alloc_y = ws->gpu_alloc_dim_y();
		alloc_z = ws->gpu_alloc_dim_z();
		fmt = (domain_kind == kGpuDomainWater3dVel) ? kGpuFmtF16x4 : kGpuFmtF16;
		break;
	}
	case kGpuDomainAir3dWakeVel: {
		if (channel != 0u) return ErrorCode::InvalidArgument;
		if (!core.has_atmosphere || core.metal == nullptr) return ErrorCode::UnsupportedOperation;
		const fluid::AirWakeGrid &wg = core.air.wake_grid();
		if (!wg.has_gpu_pipeline()) return ErrorCode::UnsupportedOperation;
		buf = wg.gpu_active_vel_buffer();
		if (!buf.is_valid()) return ErrorCode::UnsupportedOperation;
		act_x = wg.active_nx();
		act_y = wg.active_ny();
		act_z = wg.active_nz();
		alloc_x = wg.allocated_nx();
		alloc_y = wg.allocated_ny();
		alloc_z = wg.allocated_nz();
		fmt = kGpuFmtF16x4;
		break;
	}
	case kGpuDomainHairPosSoa: {
		if (channel >= 3u) return ErrorCode::InvalidArgument;
		const HairHandle hh = HairHandle::make(handle_index, handle_gen);
		const soft::HairSim *hair = core.hairs.find(hh);
		if (hair == nullptr) return ErrorCode::InvalidHandle;
		if (core.metal == nullptr) return ErrorCode::UnsupportedOperation;
		buf = hair->gpu_pos_buffer(channel);
		if (!buf.is_valid()) return ErrorCode::UnsupportedOperation;
		const uint32_t vc = hair->vertex_count();
		act_x = vc; act_y = 1u; act_z = 1u;
		alloc_x = vc; alloc_y = 1u; alloc_z = 1u;
		fmt = kGpuFmtF32;
		break;
	}
	default:
		return ErrorCode::InvalidArgument;
	}

	uint64_t gpu_addr = 0u, byte_len = 0u, alloc_id = 0u;
	void *retained = core.metal->retain_native_buffer(buf, &gpu_addr, &byte_len, &alloc_id);
	if (retained == nullptr) return ErrorCode::UnsupportedOperation;

	out_report.mtl_buffer_retained = retained;
	out_report.gpu_address = gpu_addr;
	out_report.byte_length = byte_len;
	out_report.allocation_id = alloc_id;
	out_report.active_dim_x = act_x;
	out_report.active_dim_y = act_y;
	out_report.active_dim_z = act_z;
	out_report.alloc_dim_x = alloc_x;
	out_report.alloc_dim_y = alloc_y;
	out_report.alloc_dim_z = alloc_z;
	out_report.element_format = fmt;
	out_report.channel = channel;
	out_report.gpu_ready = true;
	return Result<void>::success();
}

} // namespace boil::world

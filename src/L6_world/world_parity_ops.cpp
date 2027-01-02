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

inline constexpr double kMaxForceOffsetMag = 1.0e30;

[[nodiscard]] inline bool is_finite3f_parity(Vec3f v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline bool is_safe_force_vec3d(const math::SimdDVec3 &v) noexcept {
	return v.is_finite() &&
	       std::abs(v.x()) <= kMaxForceOffsetMag &&
	       std::abs(v.y()) <= kMaxForceOffsetMag &&
	       std::abs(v.z()) <= kMaxForceOffsetMag;
}

[[nodiscard]] bool validate_aero_surface_desc_parity(const AeroSurfaceDesc &s) noexcept {
	if (!is_finite3f_parity(s.local_cp) || !is_finite3f_parity(s.local_normal) || !is_finite3f_parity(s.local_chord)) {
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

Result<void> core_apply_force_at_offset(
	WorldCore &core, BodyHandle body, Vec3d force_world, Vec3d local_offset) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (core.bodies.motion_types()[slot] != static_cast<uint8_t>(matter::MotionType::Dynamic)) {
		return ErrorCode::InvalidState;
	}
	const math::SimdDVec3 f = to_dvec3(force_world);
	const math::SimdDVec3 lo = to_dvec3(local_offset);
	if (!is_safe_force_vec3d(f) || !is_safe_force_vec3d(lo)) {
		return ErrorCode::InvalidArgument;
	}
	const math::SimdDVec3 world_off = core.bodies.rotations()[slot].rotate(lo);
	return core.bodies.apply_force_at_offset(body, f, world_off, true)
		? Result<void>::success()
		: ErrorCode::InvalidArgument;
}

Result<void> core_set_air_wake_origin(WorldCore &core, const WorldPos &origin) noexcept {
	if (!core.has_atmosphere) return ErrorCode::InvalidState;
	const matter::SpacePos p = to_space_pos(origin);
	if (!p.is_finite()) return ErrorCode::InvalidArgument;
	core.air.set_wake_grid_origin(p);
	return Result<void>::success();
}

Result<void> core_inject_air_wake_impulse(
	WorldCore &core, const WorldPos &world_pos, Vec3f delta_velocity, float radius_m) noexcept {
	if (!core.has_atmosphere) return ErrorCode::InvalidState;
	const matter::SpacePos p = to_space_pos(world_pos);
	const math::SimdVec3 dv = to_vec3(delta_velocity);
	if (!p.is_finite() || !dv.is_finite() || !std::isfinite(radius_m) || radius_m <= 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	core.air.inject_wake_impulse(p, dv, radius_m);
	return Result<void>::success();
}

Result<void> core_inject_air_wake_momentum(
	WorldCore &core, const WorldPos &world_pos, Vec3f impulse_ns, float rho_kg_m3, float radius_m) noexcept {
	if (!core.has_atmosphere) return ErrorCode::InvalidState;
	const matter::SpacePos p = to_space_pos(world_pos);
	const math::SimdVec3 j = to_vec3(impulse_ns);
	if (!p.is_finite() || !j.is_finite() ||
	    !std::isfinite(rho_kg_m3) || rho_kg_m3 <= 0.0f ||
	    !std::isfinite(radius_m) || radius_m <= 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	core.air.inject_wake_momentum(p, j, rho_kg_m3, radius_m);
	return Result<void>::success();
}

Result<void> core_set_aero_surface(
	WorldCore &core, uint32_t surface_index, const AeroSurfaceDesc &surface) noexcept {
	if (!core.has_atmosphere) return ErrorCode::InvalidState;
	if (surface_index >= core.air.aero_surface_count()) return ErrorCode::OutOfCapacity;
	const uint32_t slot = core.bodies.slot_of(surface.body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (!validate_aero_surface_desc_parity(surface)) return ErrorCode::InvalidArgument;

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

	AeroSurfaceMeta *found_meta = nullptr;
	for (AeroSurfaceMeta &meta : core.aero_meta.span()) {
		if (meta.index == surface_index) {
			found_meta = &meta;
			break;
		}
	}
	if (found_meta == nullptr) {
		if (const ErrorCode err = core.aero_meta.try_reserve(core.aero_meta.size() + 1u); err != ErrorCode::Ok) {
			return err;
		}
	}
	const Result<void> res = core.air.set_aero_surface(surface_index, as);
	if (!res.ok()) return res;
	if (found_meta != nullptr) {
		found_meta->body = surface.body;
	} else {
		(void)core.aero_meta.try_push_back(AeroSurfaceMeta{surface_index, surface.body});
	}
	return Result<void>::success();
}

Result<void> core_deactivate_aero_surface(WorldCore &core, uint32_t surface_index) noexcept {
	if (!core.has_atmosphere) return ErrorCode::InvalidState;
	if (surface_index >= core.air.aero_surface_count()) return ErrorCode::OutOfCapacity;
	core.air.deactivate_aero_surface(surface_index);
	for (AeroSurfaceMeta &meta : core.aero_meta.span()) {
		if (meta.index == surface_index) {
			meta.body = BodyHandle::invalid();
			break;
		}
	}
	return Result<void>::success();
}

namespace {

void invalidate_group_manifolds(WorldCore &core, uint32_t group) noexcept {
	const auto groups = core.bodies.collision_groups();
	for (uint32_t s = 0u; s < static_cast<uint32_t>(groups.size()); ++s) {
		if (groups[s] == group) core.manifold_cache.invalidate_slot(s);
	}
}

} // namespace

Result<void> core_set_body_mass_properties_ex(
	WorldCore &core, BodyHandle body, float new_mass, Vec3d com_shift_local,
	float ixx, float iyy, float izz, float ixy, float ixz, float iyz, uint8_t mode) noexcept {
	if (mode > 2u) return ErrorCode::InvalidArgument;
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	const Result<matter::MassTransferResult> res = core.bodies.set_mass_properties_ex(
		body, new_mass, to_dvec3(com_shift_local), ixx, iyy, izz, ixy, ixz, iyz,
		static_cast<matter::MassUpdateMode>(mode));
	if (!res.ok()) return res.error();
	if (com_shift_local.x != 0.0 || com_shift_local.y != 0.0 || com_shift_local.z != 0.0) {
		sync_single_body_bounds(core, slot);
		core.broadphase.optimize();
	}
	return Result<void>::success();
}

Result<void> core_configure_collision_group(
	WorldCore &core, uint32_t group, bool enable_subgroups) noexcept {
	if (group == 0u) return ErrorCode::InvalidArgument;
	const Result<void> res = core.collision_group_filter.configure_group(group, enable_subgroups);
	if (!res.ok()) return res;
	invalidate_group_manifolds(core, group);
	return Result<void>::success();
}

Result<void> core_set_collision_group_pair(
	WorldCore &core, uint32_t group, uint32_t subgroup_a, uint32_t subgroup_b, bool collide) noexcept {
	if (group == 0u) return ErrorCode::InvalidArgument;
	const Result<void> res = core.collision_group_filter.set_pair(group, subgroup_a, subgroup_b, collide);
	if (!res.ok()) return res;
	invalidate_group_manifolds(core, group);
	return Result<void>::success();
}

Result<void> core_ignore_collision_subgroup(
	WorldCore &core, uint32_t group, uint32_t subgroup, bool ignored) noexcept {
	if (group == 0u) return ErrorCode::InvalidArgument;
	const Result<void> res = core.collision_group_filter.set_ignore_subgroup(group, subgroup, ignored);
	if (!res.ok()) return res;
	invalidate_group_manifolds(core, group);
	return Result<void>::success();
}

Result<void> core_release_collision_group(WorldCore &core, uint32_t group) noexcept {
	if (group == 0u) return ErrorCode::InvalidArgument;
	core.collision_group_filter.release_group(group);
	invalidate_group_manifolds(core, group);
	return Result<void>::success();
}

namespace {

[[nodiscard]] inline bool is_finite_quatf_parity(Quatf q) noexcept {
	return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w);
}

[[nodiscard]] inline bool is_finite3d_parity(Vec3d v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

} // namespace

Result<void> core_set_character_pose(
	WorldCore &core, CharacterHandle ch, const WorldPos &position, Vec3d velocity) noexcept {
	const matter::SpacePos pos = to_space_pos(position);
	if (!pos.is_finite() || !is_finite3d_parity(velocity)) return ErrorCode::InvalidArgument;
	return core.characters.set_pose(ch, pos, to_dvec3(velocity), &core.bodies);
}

Result<void> core_set_character_frame_ex(
	WorldCore &core, CharacterHandle ch, const CharacterFrameDesc &frame, bool preserve_world_pose) noexcept {
	if (!frame.attached) {
		if (const Result<void> r = core.characters.detach_frame(ch, core.bodies); !r.ok()) return r;
		return core.characters.set_zero_g(ch, frame.zero_g);
	}
	if (!is_finite3f_parity(frame.local_pos) || !is_finite_quatf_parity(frame.local_rot) ||
	    !is_finite3f_parity(frame.local_vel)) {
		return ErrorCode::InvalidArgument;
	}
	return core.characters.set_frame_ex(
		ch, frame.ref_body, to_vec3(frame.local_pos), to_quat(frame.local_rot), to_vec3(frame.local_vel),
		frame.seated, frame.zero_g, preserve_world_pose, core.bodies);
}

Result<CharacterFrameDesc> core_get_character_frame(
	const WorldCore &core, CharacterHandle ch) noexcept {
	bool zero_g = false;
	const Result<actors::CharacterFrameAttachment> res = core.characters.get_frame(ch, &zero_g);
	if (!res.ok()) return res.error();
	const actors::CharacterFrameAttachment &att = res.value();
	return CharacterFrameDesc{
		att.ref_body,
		to_vec3f(att.local_pos),
		Quatf{att.local_rot.x(), att.local_rot.y(), att.local_rot.z(), att.local_rot.w()},
		to_vec3f(att.local_vel),
		att.attached,
		att.seated,
		zero_g};
}

Result<ShapeHandle> core_create_compound_shape_ex(
	WorldCore &core, std::span<const CompoundChildExDesc> children) noexcept {
	if (children.empty()) return ErrorCode::InvalidArgument;
	core::AlignedBuffer<geom::CompoundChild, BOIL_SIMD_ALIGN> items;
	if (const ErrorCode err = items.try_reserve(children.size()); err != ErrorCode::Ok) return err;
	for (const CompoundChildExDesc &cd : children) {
		const geom::ShapeRecord *rec = core.shapes.find(cd.shape);
		if (rec == nullptr) return ErrorCode::InvalidHandle;
		if (!is_finite3f_parity(cd.local_pos) || !is_finite3f_parity(cd.local_scale) ||
		    !is_finite_quatf_parity(cd.local_rot) ||
		    std::abs(cd.local_scale.x) <= 1.0e-6f || std::abs(cd.local_scale.y) <= 1.0e-6f ||
		    std::abs(cd.local_scale.z) <= 1.0e-6f) {
			return ErrorCode::InvalidArgument;
		}
		const math::SimdQuat raw_q = to_quat(cd.local_rot);
		if (raw_q.length_sq() <= 1.0e-12f) return ErrorCode::InvalidArgument;
		if (cd.material_id != kInvalidIndex && !core.materials.is_valid(cd.material_id)) {
			return ErrorCode::InvalidArgument;
		}
		const math::SimdVec3 p = to_vec3(cd.local_pos), s = to_vec3(cd.local_scale);
		const math::SimdQuat q = raw_q.normalized();
		(void)items.try_push_back(geom::CompoundChild{
			cd.shape, p, q, s, geom::transform_bounds(rec->local_bounds, p, q, s),
			cd.material_id, cd.part_tag});
	}
	auto comp = geom::CompoundLayout::build(items.span());
	return comp.ok() ? core.shapes.add_compound(std::move(comp.value())) : Result<ShapeHandle>(comp.error());
}

Result<SubShapeDecodeReport> core_decode_shape_sub_shape(
	const WorldCore &core, ShapeHandle shape, uint64_t sub_shape_id) noexcept {
	const geom::ShapeRecord *rec = core.shapes.find(shape);
	uint32_t depth = 0u;
	while (rec != nullptr && depth < 16u &&
	       (rec->kind == geom::ShapeKind::OffsetCom ||
	        rec->kind == geom::ShapeKind::Scaled ||
	        rec->kind == geom::ShapeKind::Transformed)) {
		rec = core.shapes.find(rec->decorator.child);
		++depth;
	}
	if (rec == nullptr) return ErrorCode::InvalidHandle;
	if (rec->kind != geom::ShapeKind::Compound) return ErrorCode::InvalidArgument;
	const geom::CompoundLayout *comp = core.shapes.compound(rec->payload_index);
	if (comp == nullptr) return ErrorCode::InvalidState;
	uint32_t child_idx = kInvalidIndex;
	if (!comp->decode_child_sub_shape(sub_shape_id, child_idx)) return ErrorCode::NotFound;
	const geom::CompoundChild &child = comp->child(child_idx);
	return SubShapeDecodeReport{child_idx, child.part_tag, child.material_id};
}

Result<ShapeHandle> core_create_triangle_mesh_shape_ex(
	WorldCore &core, std::span<const Vec3f> vertices, std::span<const uint32_t> indices,
	std::span<const MaterialId> triangle_materials) noexcept {
	if (vertices.size() < 3u || indices.size() < 3u || (indices.size() % 3u) != 0u) {
		return ErrorCode::InvalidArgument;
	}
	const std::size_t tri_count = indices.size() / 3u;
	if (!triangle_materials.empty()) {
		if (triangle_materials.size() != tri_count) return ErrorCode::InvalidArgument;
		for (const MaterialId mat : triangle_materials) {
			if (mat != kDefaultMaterialId && !core.materials.is_valid(mat)) {
				return ErrorCode::InvalidArgument;
			}
		}
	}
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> verts;
	if (const ErrorCode err = verts.try_reserve(vertices.size()); err != ErrorCode::Ok) return err;
	for (const Vec3f &v : vertices) {
		if (!is_finite3f_parity(v)) return ErrorCode::InvalidArgument;
		(void)verts.try_push_back(to_vec3(v));
	}
	for (const uint32_t idx : indices) {
		if (idx >= vertices.size()) return ErrorCode::InvalidArgument;
	}
	return core.shapes.add_triangle_mesh(verts.span(), indices, triangle_materials, kDefaultMaterialId);
}

Result<void> core_rebind_joint_ex(
	WorldCore &core, ConstraintHandle joint,
	BodyHandle new_a, Vec3f new_local_pos_a, Vec3f new_local_axis_a, Vec3f new_local_normal_a,
	BodyHandle new_b, Vec3f new_local_pos_b, Vec3f new_local_axis_b, Vec3f new_local_normal_b,
	Quatf new_ref_rel_rot, bool preserve_warm_start) noexcept {
	if (!new_a.is_valid() && !new_b.is_valid()) return ErrorCode::InvalidArgument;
	if (new_a.is_valid() && new_a == new_b) return ErrorCode::InvalidArgument;
	if (!is_finite3f_parity(new_local_pos_a) || !is_finite3f_parity(new_local_axis_a) ||
	    !is_finite3f_parity(new_local_normal_a) || !is_finite3f_parity(new_local_pos_b) ||
	    !is_finite3f_parity(new_local_axis_b) || !is_finite3f_parity(new_local_normal_b) ||
	    !is_finite_quatf_parity(new_ref_rel_rot)) {
		return ErrorCode::InvalidArgument;
	}
	const math::SimdVec3 axis_a = to_vec3(new_local_axis_a), axis_b = to_vec3(new_local_axis_b);
	const math::SimdQuat rel_rot = to_quat(new_ref_rel_rot);
	if (axis_a.length_sq() <= 1.0e-12f || axis_b.length_sq() <= 1.0e-12f || rel_rot.length_sq() <= 1.0e-12f) {
		return ErrorCode::InvalidArgument;
	}
	const uint32_t sa = new_a.is_valid() ? core.bodies.slot_of(new_a) : kInvalidIndex;
	const uint32_t sb = new_b.is_valid() ? core.bodies.slot_of(new_b) : kInvalidIndex;
	if ((new_a.is_valid() && sa == kInvalidIndex) || (new_b.is_valid() && sb == kInvalidIndex)) {
		return ErrorCode::InvalidHandle;
	}
	if (!core.constraints.rebind_ex(
		    joint, sa, to_vec3(new_local_pos_a), axis_a, to_vec3(new_local_normal_a),
		    sb, to_vec3(new_local_pos_b), axis_b, to_vec3(new_local_normal_b),
		    rel_rot, preserve_warm_start)) {
		return ErrorCode::InvalidHandle;
	}
	const rigid::ConstraintEntry *ce = core.constraints.find(joint);
	for (JointMeta &jm : core.joint_meta.span()) {
		if (jm.handle != joint) continue;
		if (jm.body_a.is_valid() && jm.body_a != new_a && jm.body_a != new_b) (void)core.bodies.activate(jm.body_a);
		if (jm.body_b.is_valid() && jm.body_b != new_a && jm.body_b != new_b) (void)core.bodies.activate(jm.body_b);
		const bool keep_world_anchor = jm.has_world_anchor &&
			((!jm.body_a.is_valid() && sa == kInvalidIndex && sb != kInvalidIndex) ||
			 (!jm.body_b.is_valid() && sb == kInvalidIndex && sa != kInvalidIndex));
		jm.body_a = new_a;
		jm.body_b = new_b;
		if (ce != nullptr && ce->desc.kind != rigid::ConstraintKind::Pulley) {
			if ((sa == kInvalidIndex) != (sb == kInvalidIndex)) {
				if (!keep_world_anchor) {
					const uint32_t vs = (sa != kInvalidIndex) ? sa : sb;
					const math::SimdDVec3 vlp = math::SimdDVec3::from_vec3f(
						to_vec3((sa != kInvalidIndex) ? new_local_pos_a : new_local_pos_b));
					jm.world_anchor = core.bodies.positions()[vs].translated(core.bodies.rotations()[vs].rotate(vlp));
				}
				jm.has_world_anchor = true;
			} else {
				jm.has_world_anchor = false;
			}
		}
		break;
	}
	if (ce != nullptr && !ce->desc.collide_connected) {
		if (sa != kInvalidIndex) core.manifold_cache.invalidate_slot(sa);
		if (sb != kInvalidIndex) core.manifold_cache.invalidate_slot(sb);
	}
	if (new_a.is_valid()) (void)core.bodies.activate(new_a);
	if (new_b.is_valid()) (void)core.bodies.activate(new_b);
	return Result<void>::success();
}

Result<SoftBodyHandle> core_create_soft_mesh(
	WorldCore &core, const WorldPos &origin,
	std::span<const Vec3f> vertices, std::span<const float> inv_masses,
	std::span<const uint32_t> edge_indices, std::span<const float> edge_compliances,
	std::span<const uint32_t> tri_indices) noexcept {
	const matter::SpacePos orig = to_space_pos(origin);
	if (!orig.is_finite() || vertices.size() < 2u || inv_masses.size() != vertices.size() ||
	    (edge_indices.size() % 2u) != 0u || (tri_indices.size() % 3u) != 0u ||
	    (!edge_compliances.empty() && edge_compliances.size() != edge_indices.size() / 2u)) {
		return ErrorCode::InvalidArgument;
	}
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> verts;
	if (const ErrorCode err = verts.try_reserve(vertices.size()); err != ErrorCode::Ok) return err;
	for (const Vec3f &v : vertices) {
		if (!is_finite3f_parity(v)) return ErrorCode::InvalidArgument;
		(void)verts.try_push_back(to_vec3(v));
	}
	soft::SoftBodySim sim;
	soft::SoftBodyConfig cfg{};
	cfg.substeps = 2u;
	cfg.iterations = 4u;
	if (const Result<void> r = sim.build_custom_mesh(
		    orig, verts.span(), inv_masses, edge_indices, edge_compliances, tri_indices, cfg); !r.ok()) {
		return r.error();
	}
	return core.soft_bodies.insert(std::move(sim));
}

Result<void> core_clear_soft_body_ignored_bodies(WorldCore &core, SoftBodyHandle sb) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	sim->clear_ignored_bodies();
	return Result<void>::success();
}

Result<void> core_set_soft_body_vertex_inv_mass(
	WorldCore &core, SoftBodyHandle sb, uint32_t vertex, float inv_mass) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	return sim->set_vertex_inv_mass_checked(vertex, inv_mass);
}

Result<uint32_t> core_get_soft_body_velocities(
	const WorldCore &core, SoftBodyHandle sb, std::span<Vec3f> out_vel) noexcept {
	wait_if_pending_async_only(core);
	const soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	const uint32_t vc = sim->vertex_count();
	if (out_vel.empty()) return vc;
	const auto vx = sim->vel_x(), vy = sim->vel_y(), vz = sim->vel_z();
	const uint32_t n = std::min(vc, static_cast<uint32_t>(out_vel.size()));
	for (uint32_t i = 0u; i < n; ++i) out_vel[i] = Vec3f{vx[i], vy[i], vz[i]};
	return n;
}

Result<void> core_set_soft_body_velocities(
	WorldCore &core, SoftBodyHandle sb, std::span<const Vec3f> in_vel) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (in_vel.size() != static_cast<std::size_t>(sim->vertex_count())) return ErrorCode::InvalidArgument;
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> verts;
	if (const ErrorCode err = verts.try_reserve(in_vel.size()); err != ErrorCode::Ok) return err;
	for (const Vec3f &v : in_vel) {
		if (!is_finite3f_parity(v)) return ErrorCode::InvalidArgument;
		(void)verts.try_push_back(to_vec3(v));
	}
	return sim->set_velocities(verts.span());
}

Result<SoftBodyHandle> core_create_soft_mesh_ex(
	WorldCore &core, const WorldPos &origin,
	std::span<const Vec3f> vertices, std::span<const float> inv_masses,
	std::span<const uint32_t> edge_indices, std::span<const float> edge_compliances,
	std::span<const uint8_t> edge_tension_only, std::span<const uint32_t> tri_indices,
	const SoftMeshDesc &desc) noexcept {
	const matter::SpacePos orig = to_space_pos(origin);
	if (!orig.is_finite() || vertices.size() < 2u || inv_masses.size() != vertices.size() ||
	    (edge_indices.size() % 2u) != 0u || (tri_indices.size() % 3u) != 0u ||
	    (!edge_compliances.empty() && edge_compliances.size() != edge_indices.size() / 2u) ||
	    (!edge_tension_only.empty() && edge_tension_only.size() != edge_indices.size() / 2u) ||
	    !std::isfinite(desc.bend_compliance) ||
	    !std::isfinite(desc.drag_coeff) || desc.drag_coeff < 0.0f ||
	    !std::isfinite(desc.linear_damping) || desc.linear_damping < 0.0f ||
	    desc.substeps > 16u || desc.iterations > 32u) {
		return ErrorCode::InvalidArgument;
	}
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> verts;
	if (const ErrorCode err = verts.try_reserve(vertices.size()); err != ErrorCode::Ok) return err;
	for (const Vec3f &v : vertices) {
		if (!is_finite3f_parity(v)) return ErrorCode::InvalidArgument;
		(void)verts.try_push_back(to_vec3(v));
	}
	soft::SoftBodySim sim;
	soft::SoftBodyConfig cfg{};
	cfg.drag_coeff = desc.drag_coeff;
	cfg.linear_damping = desc.linear_damping;
	cfg.substeps = (desc.substeps == 0u) ? 2u : desc.substeps;
	cfg.iterations = (desc.iterations == 0u) ? 4u : desc.iterations;
	if (const Result<void> r = sim.build_custom_mesh_ex(
		    orig, verts.span(), inv_masses, edge_indices, edge_compliances, edge_tension_only,
		    tri_indices, desc.bend_compliance, desc.default_tension_only, cfg); !r.ok()) {
		return r.error();
	}
	return core.soft_bodies.insert(std::move(sim));
}

Result<void> core_set_soft_body_edge_rest_lengths(
	WorldCore &core, SoftBodyHandle sb,
	std::span<const uint32_t> edge_indices, std::span<const float> rest_lengths) noexcept {
	wait_if_pending_async_only(core);
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	return sim->set_edge_rest_lengths(edge_indices, rest_lengths);
}

Result<SoftPinReaction> core_get_soft_body_pin_reaction(
	const WorldCore &core, SoftBodyHandle sb, BodyHandle body_filter) noexcept {
	wait_if_pending_async_only(core);
	const soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (body_filter.is_valid() && !core.bodies.is_alive(body_filter)) return ErrorCode::InvalidHandle;
	const soft::SoftPinReaction r = sim->pin_reaction(body_filter);
	return SoftPinReaction{
		to_vec3d(r.force_n), to_vec3d(r.torque_nm),
		to_vec3d(r.impulse_ns), to_vec3d(r.angular_impulse_nms),
		r.max_pin_force_n, r.active_pin_count, r.taut_pin_count};
}

} // namespace boil::world

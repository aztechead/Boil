// Boil Physics Engine — Layer 6 Generational Primitive World Operations
// SPDX-License-Identifier: MIT

#include "L6_world/world_impl.hpp"
#include "L3_matter/relativity.hpp"
#include "L6_world/contact_event_lazy.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace boil::world {

namespace {

inline constexpr double kMaxExtPhysicalMag = 1.0e100;

[[nodiscard]] inline bool is_finite3f(Vec3f v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline bool is_safe_ext_vec3d(Vec3d v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) &&
	       std::abs(v.x) <= kMaxExtPhysicalMag && std::abs(v.y) <= kMaxExtPhysicalMag && std::abs(v.z) <= kMaxExtPhysicalMag;
}

[[nodiscard]] inline bool is_terrain_owned_body(const WorldCore &core, BodyHandle h) noexcept {
	for (const TerrainEntry &te : core.terrains.dense_span()) {
		if (te.body == h || te.sdf_body == h) return true;
	}
	for (const SphericalTerrainEntry &se : core.spherical_terrains.dense_span()) {
		if (se.body == h) return true;
	}
	for (const actors::VehicleController &vc : core.vehicles.dense_span()) {
		if (vc.chassis() == h) return true;
	}
	for (const RagdollEntry &re : core.ragdolls.dense_span()) {
		for (const BodyHandle bh : re.rig.bone_bodies()) {
			if (bh == h) return true;
		}
	}
	return false;
}

template <typename Vec, typename Pred>
void swap_remove_if(Vec &vec, Pred &&pred) noexcept {
	for (std::size_t i = vec.size(); i > 0u; ) {
		--i;
		if (pred(vec[i])) {
			const std::size_t last = vec.size() - 1u;
			if (i != last) vec[i] = vec[last];
			vec.pop_back();
		}
	}
}

void cleanup_body_attachments(WorldCore &core, BodyHandle handle, bool wake_partners) noexcept {
	swap_remove_if(core.joint_meta, [&](const JointMeta &jm) noexcept {
		if (jm.body_a != handle && jm.body_b != handle) return false;
		if (wake_partners) {
			const BodyHandle partner = (jm.body_a == handle) ? jm.body_b : jm.body_a;
			if (partner.is_valid()) (void)core.bodies.activate(partner);
		}
		(void)core.constraints.destroy(jm.handle);
		return true;
	});
	swap_remove_if(core.aero_meta, [&](const AeroSurfaceMeta &am) noexcept {
		if (am.body != handle) return false;
		core.air.deactivate_aero_surface(am.index);
		return true;
	});
	swap_remove_if(core.frame_attachments, [&](const FrameBodyAttach &fa) noexcept { return fa.body == handle; });
}

void remap_constraint_slots(WorldCore &core, uint32_t old_slot, uint32_t new_slot) noexcept {
	for (const JointMeta &jm : core.joint_meta.span()) {
		if (rigid::ConstraintEntry *ce = core.constraints.find(jm.handle)) {
			if (ce->desc.body_a == old_slot) ce->desc.body_a = new_slot;
			if (ce->desc.body_b == old_slot) ce->desc.body_b = new_slot;
		}
	}
}

[[nodiscard]] bool shape_contains_handle(
	const geom::ShapeStore &shapes, ShapeHandle root, ShapeHandle target, uint32_t depth = 0u) noexcept {
	if (!root.is_valid() || depth >= 16u) return false;
	if (root == target) return true;
	const geom::ShapeRecord *rec = shapes.find(root);
	if (rec == nullptr) return false;
	switch (rec->kind) {
	case geom::ShapeKind::Scaled:
	case geom::ShapeKind::Transformed:
	case geom::ShapeKind::OffsetCom:
		return shape_contains_handle(shapes, rec->decorator.child, target, depth + 1u);
	case geom::ShapeKind::Compound: {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr) return false;
		for (uint32_t i = 0u; i < comp->child_count(); ++i) {
			if (shape_contains_handle(shapes, comp->child(i).shape, target, depth + 1u)) return true;
		}
		return false;
	}
	default:
		return false;
	}
}

} // namespace

Result<void> core_set_compound_child_enabled(
	WorldCore &core, ShapeHandle compound, uint32_t child_index, bool enabled) noexcept {
	geom::ShapeRecord *rec = core.shapes.find_mut(compound);
	if (rec == nullptr) return ErrorCode::InvalidHandle;
	if (rec->kind != geom::ShapeKind::Compound) return ErrorCode::InvalidArgument;
	// ShapeStore owns non-const m_compounds inside non-const WorldCore, but only exposes compound() const.
	auto *comp = const_cast<geom::CompoundLayout *>(core.shapes.compound(rec->payload_index));
	if (comp == nullptr) return ErrorCode::InvalidState;

	const Result<void> res = comp->set_child_enabled(child_index, enabled);
	if (!res.ok()) return res;

	rec->local_bounds = comp->bounds();

	bool any_updated = false;
	const auto body_shapes = core.bodies.shapes();
	for (uint32_t slot = 0u, n = static_cast<uint32_t>(core.bodies.size()); slot < n; ++slot) {
		if (!shape_contains_handle(core.shapes, body_shapes[slot], compound)) continue;
		const spatial::SpaceBounds old_bounds = compute_body_space_bounds(core, slot);
		core.shapes.refresh_bounds(body_shapes[slot]);
		core.manifold_cache.invalidate_slot(slot);
		sync_single_body_bounds(core, slot);
		const spatial::SpaceBounds new_bounds = compute_body_space_bounds(core, slot);
		wake_dynamic_in_bounds(core, old_bounds, 0.15);
		wake_dynamic_in_bounds(core, new_bounds, 0.15);
		any_updated = true;
	}
	if (any_updated) core.broadphase.optimize();
	return Result<void>::success();
}

Result<void> core_set_body_solver_overrides(
	WorldCore &core, BodyHandle body, uint8_t min_vel_iters, uint8_t min_pos_iters, uint8_t min_substeps) noexcept {
	if (!core.bodies.set_solver_overrides(body, min_vel_iters, min_pos_iters, min_substeps)) {
		return ErrorCode::InvalidHandle;
	}
	return Result<void>::success();
}

Result<void> core_set_body_internal_angular_momentum(
	WorldCore &core, BodyHandle body, Vec3d local_L) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (!is_safe_ext_vec3d(local_L)) return ErrorCode::InvalidArgument;
	if (core.bodies.motion_types()[slot] == static_cast<uint8_t>(matter::MotionType::Static)) {
		return ErrorCode::InvalidState;
	}
	if (!core.bodies.set_internal_angular_momentum(body, to_dvec3(local_L))) {
		return ErrorCode::InvalidArgument;
	}
	return Result<void>::success();
}

Result<void> core_set_body_mass_properties_conserving_momentum(
	WorldCore &core, BodyHandle body, float new_mass, Vec3f new_inertia_diag, Vec3d com_shift_local) noexcept {
	const Result<matter::MassTransferResult> res = core.bodies.set_mass_properties_conserving_momentum(
		body, new_mass, to_vec3(new_inertia_diag), to_dvec3(com_shift_local));
	if (!res.ok()) return res.error();

	const bool shifted = (com_shift_local.x != 0.0 || com_shift_local.y != 0.0 || com_shift_local.z != 0.0);
	if (shifted) {
		const uint32_t slot = core.bodies.slot_of(body);
		if (slot != kInvalidIndex) {
			sync_single_body_bounds(core, slot);
			core.broadphase.optimize();
		}
	}
	return Result<void>::success();
}

Result<double> core_get_body_proper_time(const WorldCore &core, BodyHandle body) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	return core.bodies.proper_times()[slot];
}

Result<float> core_get_body_surface_temp_k(const WorldCore &core, BodyHandle body) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	return core.bodies.surface_temps_k()[slot];
}

Result<void> core_set_aero_surface_deflection(
	WorldCore &core, uint32_t surface_index, float deflection_rad) noexcept {
	if (!core.has_atmosphere) return ErrorCode::InvalidState;
	if (!std::isfinite(deflection_rad)) return ErrorCode::InvalidArgument;
	if (!core.air.set_aero_surface_deflection(surface_index, deflection_rad)) {
		return ErrorCode::InvalidArgument;
	}
	return Result<void>::success();
}

Result<uint32_t> core_add_hydro_surface(
	WorldCore &core, FluidHandle water, const AeroSurfaceDesc &surface) noexcept {
	fluid::WaterSolver *ws = core.waters.find(water);
	if (ws == nullptr) return ErrorCode::InvalidHandle;
	if (!core.bodies.is_alive(surface.body)) return ErrorCode::InvalidHandle;
	if (!is_finite3f(surface.local_cp) || !is_finite3f(surface.local_normal) || !is_finite3f(surface.local_chord)) {
		return ErrorCode::InvalidArgument;
	}
	const float vals[] = {
		surface.area, surface.cl_slope, surface.stall_angle_rad, surface.cd0, surface.aspect_ratio,
		surface.oswald_efficiency, surface.control_deflection_rad, surface.control_effectiveness,
		surface.cm0, surface.chord_len, surface.cd_flat_plate, surface.alpha0_rad, surface.cmq, surface.downwash_factor};
	for (const float v : vals) {
		if (!std::isfinite(v)) return ErrorCode::InvalidArgument;
	}
	if (surface.area < 0.0f || surface.cd0 < 0.0f || surface.cd_flat_plate < 0.0f) return ErrorCode::InvalidArgument;
	fluid::HydroSurface hs{};
	hs.body = surface.body;
	hs.spec.local_cp = to_vec3(surface.local_cp);
	hs.spec.local_normal = to_vec3(surface.local_normal);
	hs.spec.local_chord = to_vec3(surface.local_chord);
	hs.spec.area = surface.area;
	hs.spec.cl_slope = surface.cl_slope;
	hs.spec.stall_angle_rad = surface.stall_angle_rad;
	hs.spec.cd0 = surface.cd0;
	hs.spec.aspect_ratio = surface.aspect_ratio;
	hs.spec.oswald_efficiency = surface.oswald_efficiency;
	hs.spec.control_deflection_rad = surface.control_deflection_rad;
	hs.spec.control_effectiveness = surface.control_effectiveness;
	hs.spec.cm0 = surface.cm0;
	hs.spec.chord_len = surface.chord_len;
	hs.spec.cd_flat_plate = surface.cd_flat_plate;
	hs.spec.alpha0_rad = surface.alpha0_rad;
	hs.spec.cmq = surface.cmq;
	hs.spec.cl_slope_is_section_2d = surface.cl_slope_is_section_2d;
	return ws->add_hydro_surface(hs);
}

Result<void> core_set_hydro_surface_deflection(
	WorldCore &core, FluidHandle water, uint32_t surface_index, float deflection_rad) noexcept {
	fluid::WaterSolver *ws = core.waters.find(water);
	if (ws == nullptr) return ErrorCode::InvalidHandle;
	if (!std::isfinite(deflection_rad)) return ErrorCode::InvalidArgument;
	if (!ws->set_hydro_surface_deflection(surface_index, deflection_rad)) {
		return ErrorCode::InvalidArgument;
	}
	return Result<void>::success();
}

Result<void> core_set_body_buoyancy_params(
	WorldCore &core, FluidHandle water, BodyHandle body, float displaced_volume_m3, float ballast_mass_kg,
	Vec3f cob_offset_local, Vec3f added_mass_diag) noexcept {
	fluid::WaterSolver *ws = core.waters.find(water);
	if (ws == nullptr) return ErrorCode::InvalidHandle;
	if (!core.bodies.is_alive(body)) return ErrorCode::InvalidHandle;
	fluid::BuoyancyBodyParams p{};
	if (const fluid::BuoyancyBodyParams *prev = ws->body_buoyancy_params(body)) {
		p = *prev;
	}
	p.displaced_volume_m3 = displaced_volume_m3;
	p.ballast_mass_kg = ballast_mass_kg;
	p.cob_offset_local = to_vec3(cob_offset_local);
	p.added_mass_diag = to_vec3(added_mass_diag);
	return ws->set_body_buoyancy_params(body, p);
}

uint64_t core_world_state_hash(const WorldCore &core) noexcept {
	return core.bodies.compute_deterministic_state_hash();
}

// ---- Wave 2 Extended Body Ops ----

Result<BodyThermalStateReport> core_get_body_thermal_state(const WorldCore &core, BodyHandle body) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	return BodyThermalStateReport{
		core.bodies.surface_temps_k()[slot],
		core.bodies.dynamic_pressures_pa()[slot],
		core.bodies.heat_doses_j_m2()[slot],
		core.bodies.total_ablated_kg()[slot]};
}

Result<Vec3d> core_get_body_internal_angular_momentum(const WorldCore &core, BodyHandle body) noexcept {
	if (!core.bodies.is_alive(body)) return ErrorCode::InvalidHandle;
	return to_vec3d(core.bodies.get_internal_angular_momentum(body));
}

Result<void> core_set_body_motion_type(
	WorldCore &core, BodyHandle body, MotionType mt, float mass_if_dyn, Vec3f inertia_if_dyn) noexcept {
	if (static_cast<uint8_t>(mt) > static_cast<uint8_t>(MotionType::Dynamic)) return ErrorCode::InvalidArgument;
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	const spatial::SpaceBounds old_bounds = compute_body_space_bounds(core, slot);
	const Result<void> res = core.bodies.set_motion_type(
		body, static_cast<matter::MotionType>(static_cast<uint8_t>(mt)), mass_if_dyn, to_vec3(inertia_if_dyn));
	if (!res.ok()) return res;
	sync_single_body_bounds(core, slot);
	core.broadphase.optimize();
	wake_dynamic_in_bounds(core, old_bounds, 0.15);
	wake_dynamic_in_bounds(core, compute_body_space_bounds(core, slot), 0.15);
	return Result<void>::success();
}

Result<void> core_set_body_shape(WorldCore &core, BodyHandle body, ShapeHandle shape) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	for (const TerrainEntry &te : core.terrains.dense_span()) {
		if (te.body == body || te.sdf_body == body) return ErrorCode::InvalidState;
	}
	for (const SphericalTerrainEntry &se : core.spherical_terrains.dense_span()) {
		if (se.body == body) return ErrorCode::InvalidState;
	}
	if (shape.is_valid() && !core.shapes.is_alive(shape)) return ErrorCode::InvalidHandle;
	const spatial::SpaceBounds old_bounds = compute_body_space_bounds(core, slot);
	if (!core.bodies.set_shape(body, shape)) return ErrorCode::InvalidHandle;
	core.manifold_cache.invalidate_slot(slot);
	sync_single_body_bounds(core, slot);
	core.broadphase.optimize();
	wake_dynamic_in_bounds(core, old_bounds, 0.15);
	wake_dynamic_in_bounds(core, compute_body_space_bounds(core, slot), 0.15);
	return Result<void>::success();
}

Result<void> core_set_body_active(WorldCore &core, BodyHandle body, bool active) noexcept {
	if (!core.bodies.is_alive(body)) return ErrorCode::InvalidHandle;
	if (active) (void)core.bodies.activate(body);
	else (void)core.bodies.deactivate(body);
	return Result<void>::success();
}

bool core_is_body_active(const WorldCore &core, BodyHandle body) noexcept {
	return core.bodies.is_active(body);
}

Result<void> core_set_body_can_sleep(WorldCore &core, BodyHandle body, bool can_sleep) noexcept {
	return core.bodies.set_can_sleep(body, can_sleep) ? Result<void>::success() : Result<void>(ErrorCode::InvalidHandle);
}

Result<void> core_set_body_dof_mask(WorldCore &core, BodyHandle body, uint8_t dof_mask) noexcept {
	return core.bodies.set_dof_mask(body, dof_mask) ? Result<void>::success() : Result<void>(ErrorCode::InvalidHandle);
}

Result<void> core_set_body_inertia_tensor_3x3(
	WorldCore &core, BodyHandle body, float ixx, float iyy, float izz, float ixy, float ixz, float iyz) noexcept {
	return core.bodies.set_inertia_tensor_3x3(body, ixx, iyy, izz, ixy, ixz, iyz);
}

Result<void> core_set_body_thermal_ablation(
	WorldCore &core, BodyHandle body, bool enabled, float nose_radius_m, float area_m2, float ablation_temp_k,
	float heat_of_ablation, float specific_heat, float emissivity, float min_dry_mass_kg) noexcept {
	if (!core.bodies.is_alive(body)) return ErrorCode::InvalidHandle;
	if (!core.bodies.set_thermal_ablation_params(
		    body, enabled, nose_radius_m, area_m2, ablation_temp_k,
		    heat_of_ablation, specific_heat, emissivity, min_dry_mass_kg)) {
		return ErrorCode::InvalidArgument;
	}
	return Result<void>::success();
}

Result<void> core_eject_body_mass(
	WorldCore &core, BodyHandle body, double mass_kg, Vec3d local_offset, Vec3d exhaust_vel_world) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (!std::isfinite(mass_kg) || !is_safe_ext_vec3d(local_offset) || !is_safe_ext_vec3d(exhaust_vel_world)) {
		return ErrorCode::InvalidArgument;
	}
	const math::SimdDVec3 world_off = core.bodies.rotations()[slot].rotate(to_dvec3(local_offset));
	const Result<matter::MassTransferResult> res = core.bodies.eject_mass_packet(
		body, mass_kg, to_dvec3(exhaust_vel_world), world_off);
	if (!res.ok()) return res.error();
	if (local_offset.x != 0.0 || local_offset.y != 0.0 || local_offset.z != 0.0) {
		sync_single_body_bounds(core, slot); core.broadphase.optimize();
	}
	return Result<void>::success();
}

Result<void> core_capture_body_mass(
	WorldCore &core, BodyHandle body, double mass_kg, Vec3d local_offset, Vec3d packet_vel_world) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (!std::isfinite(mass_kg) || !is_safe_ext_vec3d(local_offset) || !is_safe_ext_vec3d(packet_vel_world)) {
		return ErrorCode::InvalidArgument;
	}
	const math::SimdDVec3 world_off = core.bodies.rotations()[slot].rotate(to_dvec3(local_offset));
	const Result<matter::MassTransferResult> res = core.bodies.capture_mass_packet(
		body, mass_kg, to_dvec3(packet_vel_world), world_off);
	if (!res.ok()) return res.error();
	if (local_offset.x != 0.0 || local_offset.y != 0.0 || local_offset.z != 0.0) {
		sync_single_body_bounds(core, slot); core.broadphase.optimize();
	}
	return Result<void>::success();
}

Result<SplitBodyReport> core_split_body_conserving(
	WorldCore &core, BodyHandle parent, double mass_fraction_a, Vec3d local_offset_a,
	Vec3d separation_impulse_world, ShapeHandle shape_a, ShapeHandle shape_b) noexcept {
	const uint32_t parent_slot = core.bodies.slot_of(parent);
	if (parent_slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (is_terrain_owned_body(core, parent)) return ErrorCode::InvalidState;
	if ((shape_a.is_valid() && !core.shapes.is_alive(shape_a)) ||
	    (shape_b.is_valid() && !core.shapes.is_alive(shape_b))) {
		return ErrorCode::InvalidHandle;
	}
	const spatial::SpaceBounds old_bounds = compute_body_space_bounds(core, parent_slot);
	flush_deferred_contact_events(core);
	const Result<matter::SplitBodyResult> res = core.bodies.split_body_conserving_momentum(
		parent, mass_fraction_a, to_dvec3(local_offset_a), to_dvec3(separation_impulse_world), shape_a, shape_b);
	if (!res.ok()) return res.error();

	cleanup_body_attachments(core, parent, true);
	cleanup_body_universal_domains(core, parent);
	core.manifold_cache.invalidate_slot(parent_slot);
	core.broadphase.remove_body(parent_slot);
	core.broadphase.remove_body(static_cast<uint32_t>(core.bodies.size()));
	sync_single_body_bounds(core, core.bodies.slot_of(res.value().body_a));
	sync_single_body_bounds(core, core.bodies.slot_of(res.value().body_b));
	core.broadphase.optimize();
	wake_dynamic_in_bounds(core, old_bounds, 0.15);
	return SplitBodyReport{res.value().body_a, res.value().body_b};
}

Result<void> core_weld_bodies_conserving(
	WorldCore &core, BodyHandle body_a, BodyHandle body_b, ShapeHandle welded_shape) noexcept {
	if (body_a == body_b) return ErrorCode::InvalidArgument;
	const uint32_t old_sa = core.bodies.slot_of(body_a);
	const uint32_t old_sb = core.bodies.slot_of(body_b);
	if (old_sa == kInvalidIndex || old_sb == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (is_terrain_owned_body(core, body_a) || is_terrain_owned_body(core, body_b)) return ErrorCode::InvalidState;
	if (welded_shape.is_valid() && !core.shapes.is_alive(welded_shape)) return ErrorCode::InvalidHandle;

	const uint32_t old_last = static_cast<uint32_t>(core.bodies.size() - 1u);
	const spatial::SpaceBounds old_bounds_a = compute_body_space_bounds(core, old_sa);
	const spatial::SpaceBounds old_bounds_b = compute_body_space_bounds(core, old_sb);
	flush_deferred_contact_events(core);
	const Result<matter::WeldBodyResult> res = core.bodies.weld_bodies_conserving_momentum(body_a, body_b, welded_shape);
	if (!res.ok()) return res.error();

	cleanup_body_attachments(core, body_b, true);
	cleanup_body_universal_domains(core, body_b);
	core.manifold_cache.invalidate_slot(old_sa);
	core.manifold_cache.invalidate_slot(old_sb);
	if (old_sb != old_last) {
		remap_constraint_slots(core, old_last, old_sb);
		(void)core.manifold_cache.remap_slot(old_last, old_sb);
		sync_single_body_bounds(core, old_sb);
	}
	core.broadphase.remove_body(old_last);
	sync_single_body_bounds(core, core.bodies.slot_of(body_a));
	core.broadphase.optimize();
	wake_dynamic_in_bounds(core, old_bounds_a, 0.15);
	wake_dynamic_in_bounds(core, old_bounds_b, 0.15);
	return Result<void>::success();
}

uint32_t core_destroy_bodies_batch(
	WorldCore &core, std::span<const BodyHandle> bodies, bool quiet_no_wake) noexcept {
	if (!bodies.empty()) flush_deferred_contact_events(core);
	uint32_t removed = 0u;
	core::AlignedBuffer<spatial::SpaceBounds> wake_boxes;
	for (const BodyHandle handle : bodies) {
		const uint32_t dead_slot = core.bodies.slot_of(handle);
		if (dead_slot == kInvalidIndex || is_terrain_owned_body(core, handle)) continue;
		if (!quiet_no_wake) (void)wake_boxes.try_push_back(compute_body_space_bounds(core, dead_slot));
		cleanup_body_attachments(core, handle, !quiet_no_wake);
		const uint32_t last_slot = static_cast<uint32_t>(core.bodies.size() - 1u);
		if (!core.bodies.destroy(handle)) continue;
		cleanup_body_universal_domains(core, handle);
		core.manifold_cache.invalidate_slot(dead_slot);
		if (dead_slot != last_slot) {
			remap_constraint_slots(core, last_slot, dead_slot);
			(void)core.manifold_cache.remap_slot(last_slot, dead_slot);
			sync_single_body_bounds(core, dead_slot);
		}
		core.broadphase.remove_body(last_slot);
		++removed;
	}
	if (removed > 0u) {
		core.broadphase.optimize();
		if (!quiet_no_wake) {
			for (const spatial::SpaceBounds &b : wake_boxes.span()) wake_dynamic_in_bounds(core, b, 0.15);
		}
	}
	return removed;
}

uint32_t core_drain_contact_events(WorldCore &core, std::span<ContactEventReport> out_events) noexcept {
	flush_deferred_contact_events(core);
	const std::size_t total = core.contact_events.size();
	if (out_events.empty()) return static_cast<uint32_t>(total);
	if (total == 0u) return 0u;
	const std::size_t count = std::min(total, out_events.size());
	for (std::size_t i = 0u; i < count; ++i) {
		const matter::ContactEvent &ev = core.contact_events[i];
		out_events[i] = ContactEventReport{
			ev.body_a, ev.body_b, ev.sub_shape_a, ev.sub_shape_b,
			ev.material_a, ev.material_b, to_world_pos(ev.world_point), to_vec3f(ev.world_normal),
			ev.normal_impulse, ev.tangent_impulse, ev.dissipated_energy_j,
			ev.penetration_depth, ev.closing_speed, ev.is_sensor, ev.is_new};
	}
	const std::size_t rem = total - count;
	if (rem == 0u) {
		core.contact_events.clear();
	} else {
		std::memmove(core.contact_events.data(), core.contact_events.data() + count, rem * sizeof(matter::ContactEvent));
		(void)core.contact_events.try_resize(rem);
	}
	return static_cast<uint32_t>(count);
}

// ---- Wave 2 Extended Joint Ops ----

Result<void> core_set_joint_enabled(WorldCore &core, ConstraintHandle joint, bool enabled) noexcept {
	if (!core.constraints.set_enabled(joint, enabled)) return ErrorCode::InvalidHandle;
	if (enabled) {
		for (const JointMeta &jm : core.joint_meta.span()) {
			if (jm.handle != joint) continue;
			if (jm.body_a.is_valid()) (void)core.bodies.activate(jm.body_a);
			if (jm.body_b.is_valid()) (void)core.bodies.activate(jm.body_b);
			break;
		}
	}
	return Result<void>::success();
}

bool core_is_joint_enabled(const WorldCore &core, ConstraintHandle joint) noexcept {
	return core.constraints.is_enabled(joint);
}

Result<void> core_set_joint_motor(
	WorldCore &core, ConstraintHandle joint, JointMotorMode mode, float target, float max_effort) noexcept {
	if (static_cast<uint8_t>(mode) > static_cast<uint8_t>(JointMotorMode::Position) ||
	    !std::isfinite(target) || !std::isfinite(max_effort) || max_effort < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	if (!core.constraints.set_motor(
		    joint, static_cast<rigid::MotorMode>(static_cast<uint8_t>(mode)), target, max_effort)) {
		return ErrorCode::InvalidHandle;
	}
	if (mode != JointMotorMode::Off) {
		for (const JointMeta &jm : core.joint_meta.span()) {
			if (jm.handle != joint) continue;
			if (jm.body_a.is_valid()) (void)core.bodies.activate(jm.body_a);
			if (jm.body_b.is_valid()) (void)core.bodies.activate(jm.body_b);
			break;
		}
	}
	return Result<void>::success();
}

Result<void> core_set_joint_dof_motor(
	WorldCore &core, ConstraintHandle joint, uint32_t dof_index, JointMotorMode mode,
	float target, float max_effort, float kp, float kd) noexcept {
	if (dof_index >= 6u || static_cast<uint8_t>(mode) > static_cast<uint8_t>(JointMotorMode::Position) ||
	    !std::isfinite(target) || !std::isfinite(max_effort) || !std::isfinite(kp) || !std::isfinite(kd) ||
	    max_effort < 0.0f || kp < 0.0f || kd < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	if (!core.constraints.set_dof_motor(
		    joint, dof_index, static_cast<rigid::MotorMode>(static_cast<uint8_t>(mode)), target, max_effort, kp, kd)) {
		return ErrorCode::InvalidHandle;
	}
	if (mode != JointMotorMode::Off) {
		for (const JointMeta &jm : core.joint_meta.span()) {
			if (jm.handle != joint) continue;
			if (jm.body_a.is_valid()) (void)core.bodies.activate(jm.body_a);
			if (jm.body_b.is_valid()) (void)core.bodies.activate(jm.body_b);
			break;
		}
	}
	return Result<void>::success();
}

Result<void> core_set_joint_limits(
	WorldCore &core, ConstraintHandle joint, bool has_limits, float min_limit, float max_limit) noexcept {
	if (!std::isfinite(min_limit) || !std::isfinite(max_limit)) return ErrorCode::InvalidArgument;
	if (!core.constraints.set_limits(joint, has_limits, min_limit, max_limit)) return ErrorCode::InvalidHandle;
	return Result<void>::success();
}

Result<void> core_rebind_joint(
	WorldCore &core, ConstraintHandle joint, BodyHandle new_a, Vec3f new_local_pos_a,
	BodyHandle new_b, Vec3f new_local_pos_b, bool preserve_warm_start) noexcept {
	if (!new_a.is_valid() && !new_b.is_valid()) return ErrorCode::InvalidArgument;
	if (new_a.is_valid() && new_a == new_b) return ErrorCode::InvalidArgument;
	if (!is_finite3f(new_local_pos_a) || !is_finite3f(new_local_pos_b)) return ErrorCode::InvalidArgument;
	const uint32_t sa = new_a.is_valid() ? core.bodies.slot_of(new_a) : kInvalidIndex;
	const uint32_t sb = new_b.is_valid() ? core.bodies.slot_of(new_b) : kInvalidIndex;
	if ((new_a.is_valid() && sa == kInvalidIndex) || (new_b.is_valid() && sb == kInvalidIndex)) {
		return ErrorCode::InvalidHandle;
	}
	if (!core.constraints.rebind(joint, sa, to_vec3(new_local_pos_a), sb, to_vec3(new_local_pos_b), preserve_warm_start)) {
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
	if (new_a.is_valid()) (void)core.bodies.activate(new_a);
	if (new_b.is_valid()) (void)core.bodies.activate(new_b);
	return Result<void>::success();
}

// ---- Wave 2 Extended Soft Body Ops ----

Result<SoftBodyHandle> core_create_cable_soft_body(
	WorldCore &core, const WorldPos &origin, uint32_t num_verts, Vec3f start_local, Vec3f end_local,
	float total_mass, float stretch_compliance, float bend_compliance, bool tension_only) noexcept {
	const matter::SpacePos orig = to_space_pos(origin);
	if (!orig.is_finite() || num_verts < 2u || !is_finite3f(start_local) || !is_finite3f(end_local) ||
	    !std::isfinite(total_mass) || total_mass <= 0.0f ||
	    !std::isfinite(stretch_compliance) || stretch_compliance < 0.0f ||
	    !std::isfinite(bend_compliance) || bend_compliance < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	soft::SoftBodySim sb;
	sb.set_origin(orig);
	soft::SoftBodyConfig cfg{};
	cfg.substeps = 2u;
	cfg.iterations = 4u;
	sb.set_config(cfg);
	if (const Result<void> r = sb.build_cable_1d(
		    num_verts, to_vec3(start_local), to_vec3(end_local),
		    total_mass, stretch_compliance, bend_compliance, tension_only); !r.ok()) {
		return r.error();
	}
	return core.soft_bodies.insert(std::move(sb));
}

Result<void> core_set_soft_body_sleeping(WorldCore &core, SoftBodyHandle sb, bool sleeping) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	sim->set_sleeping(sleeping);
	return Result<void>::success();
}

bool core_is_soft_body_sleeping(const WorldCore &core, SoftBodyHandle sb) noexcept {
	const soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	return sim != nullptr && sim->is_sleeping();
}

Result<void> core_add_soft_body_ignored_body(WorldCore &core, SoftBodyHandle sb, BodyHandle body) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (!core.bodies.is_alive(body)) return ErrorCode::InvalidHandle;
	return sim->add_ignored_body(body);
}

Result<uint32_t> core_detach_soft_body_pins(WorldCore &core, SoftBodyHandle sb, BodyHandle body) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	return sim->detach_pins_for_body(body);
}

Result<void> core_set_soft_tether_rest_length(
	WorldCore &core, SoftBodyHandle sb, uint32_t pin_index, float new_rest_len) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	return sim->set_tether_rest_length(pin_index, new_rest_len);
}

// ---- Wave 2 Extended Character Ops ----

Result<void> core_apply_character_impulse(WorldCore &core, CharacterHandle ch, Vec3d impulse) noexcept {
	if (!is_safe_ext_vec3d(impulse)) return ErrorCode::InvalidArgument;
	return core.characters.apply_impulse(ch, to_dvec3(impulse));
}

Result<void> core_apply_character_force(WorldCore &core, CharacterHandle ch, Vec3d force) noexcept {
	if (!is_safe_ext_vec3d(force)) return ErrorCode::InvalidArgument;
	return core.characters.apply_force(ch, to_dvec3(force));
}

Result<void> core_set_character_mass(WorldCore &core, CharacterHandle ch, float mass_kg) noexcept {
	return core.characters.set_mass(ch, mass_kg);
}

Result<void> core_set_character_up(WorldCore &core, CharacterHandle ch, Vec3f up_unit, bool use_override) noexcept {
	if (!is_finite3f(up_unit)) return ErrorCode::InvalidArgument;
	return core.characters.set_up(ch, to_vec3(up_unit), use_override);
}

Result<void> core_set_character_zero_g(WorldCore &core, CharacterHandle ch, bool zero_g) noexcept {
	return core.characters.set_zero_g(ch, zero_g);
}

Result<void> core_set_character_frame(
	WorldCore &core, CharacterHandle ch, BodyHandle ref_body, bool seated, bool preserve_world_pose) noexcept {
	return core.characters.set_frame_attachment(ch, ref_body, seated, preserve_world_pose, core.bodies);
}

Result<void> core_detach_character_frame(WorldCore &core, CharacterHandle ch) noexcept {
	return core.characters.detach_frame(ch, core.bodies);
}

Result<bool> core_set_character_shape(
	WorldCore &core, CharacterHandle ch, float half_height, float radius) noexcept {
	if (!core.characters.is_alive(ch)) return ErrorCode::InvalidHandle;
	if (!std::isfinite(half_height) || half_height < 0.0f || !std::isfinite(radius) || radius <= 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	return core.characters.set_shape(ch, half_height, radius, core.bodies, core.shapes, core.broadphase);
}

Result<void> core_set_character_ignored_bodies(
	WorldCore &core, CharacterHandle ch, std::span<const BodyHandle> bodies) noexcept {
	return core.characters.set_ignored_bodies(ch, bodies);
}

Result<void> core_apply_impulse(WorldCore &core, BodyHandle body, Vec3d impulse) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	const math::SimdDVec3 j = to_dvec3(impulse);
	if (!j.is_finite() || std::abs(j.x()) > kMaxExtPhysicalMag || std::abs(j.y()) > kMaxExtPhysicalMag || std::abs(j.z()) > kMaxExtPhysicalMag) {
		return ErrorCode::InvalidArgument;
	}
	if (!core.enable_relativity) {
		return core.bodies.apply_impulse(body, j, true) ? Result<void>::success() : ErrorCode::InvalidArgument;
	}
	if (core.bodies.motion_types()[slot] != static_cast<uint8_t>(matter::MotionType::Dynamic)) return ErrorCode::InvalidArgument;
	const double inv_m = core.bodies.inv_masses()[slot];
	if (inv_m <= 0.0) return Result<void>::success();
	const uint8_t dof = core.bodies.dof_masks()[slot];
	const math::SimdDVec3 j_m((dof & matter::kDofTx) ? j.x() : 0.0, (dof & matter::kDofTy) ? j.y() : 0.0, (dof & matter::kDofTz) ? j.z() : 0.0);
	if (j_m.length_sq() == 0.0) return Result<void>::success();
	const double m_kg = 1.0 / inv_m;
	const math::SimdDVec3 next = matter::relativity::apply_relativistic_impulse(core.bodies.linear_velocities()[slot], j_m, m_kg, core.speed_of_light);
	if (!next.is_finite()) return ErrorCode::InvalidArgument;
	core.bodies.linear_velocities()[slot] = math::SimdDVec3((dof & matter::kDofTx) ? next.x() : 0.0, (dof & matter::kDofTy) ? next.y() : 0.0, (dof & matter::kDofTz) ? next.z() : 0.0);
	(void)core.bodies.activate(body);
	return Result<void>::success();
}

Result<void> core_apply_impulse_at_offset(WorldCore &core, BodyHandle body, Vec3d impulse, Vec3d local_offset) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	const math::SimdDVec3 j = to_dvec3(impulse);
	const math::SimdDVec3 lo = to_dvec3(local_offset);
	if (!j.is_finite() || !lo.is_finite() || std::abs(j.x()) > kMaxExtPhysicalMag || std::abs(j.y()) > kMaxExtPhysicalMag || std::abs(j.z()) > kMaxExtPhysicalMag) {
		return ErrorCode::InvalidArgument;
	}
	const math::SimdDVec3 world_off = core.bodies.rotations()[slot].rotate(lo);
	if (!core.enable_relativity) {
		return core.bodies.apply_impulse_at_offset(body, j, world_off, true) ? Result<void>::success() : ErrorCode::InvalidArgument;
	}
	if (const Result<void> lr = core_apply_impulse(core, body, impulse); !lr.ok()) return lr;
	const uint8_t dof = core.bodies.dof_masks()[slot];
	const math::SimdDVec3 tau_imp = math::SimdDVec3::cross(world_off, j);
	const math::SimdDVec3 tm((dof & matter::kDofRx) ? tau_imp.x() : 0.0, (dof & matter::kDofRy) ? tau_imp.y() : 0.0, (dof & matter::kDofRz) ? tau_imp.z() : 0.0);
	if (tm.length_sq() > 0.0) {
		const math::DQuat q_eff = (core.bodies.rotations()[slot] * math::DQuat::from_quat_f32(core.bodies.inertia_rots()[slot])).normalized();
		const math::SimdDVec3 loc = q_eff.inv_rotate(tm);
		const math::SimdVec3 ii = core.bodies.inv_inertia_diags()[slot];
		const math::SimdDVec3 dw = q_eff.rotate(math::SimdDVec3(loc.x() * ii.x(), loc.y() * ii.y(), loc.z() * ii.z()));
		if (dw.is_finite()) {
			core.bodies.angular_velocities()[slot] += math::SimdDVec3((dof & matter::kDofRx) ? dw.x() : 0.0, (dof & matter::kDofRy) ? dw.y() : 0.0, (dof & matter::kDofRz) ? dw.z() : 0.0);
		}
	}
	return Result<void>::success();
}

Result<void> core_solve_character_tether(
	WorldCore &core, CharacterHandle ch, BodyHandle anchor_body, Vec3f local_anchor,
	float max_length, float compliance, double dt) noexcept {
	if (!is_finite3f(local_anchor) || !std::isfinite(max_length) || !std::isfinite(compliance) || !std::isfinite(dt)) {
		return ErrorCode::InvalidArgument;
	}
	return core.characters.solve_character_tether(ch, anchor_body, to_vec3(local_anchor), max_length, compliance, dt, core.bodies);
}

} // namespace boil::world

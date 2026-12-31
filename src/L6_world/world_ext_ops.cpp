// Boil Physics Engine — Layer 6 Generational Primitive World Operations
// SPDX-License-Identifier: MIT

#include "L6_world/world_impl.hpp"

#include <cmath>

namespace boil::world {

namespace {

inline constexpr double kMaxExtPhysicalMag = 1.0e100;

[[nodiscard]] inline bool is_safe_ext_vec3d(Vec3d v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) &&
	       std::abs(v.x) <= kMaxExtPhysicalMag && std::abs(v.y) <= kMaxExtPhysicalMag && std::abs(v.z) <= kMaxExtPhysicalMag;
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
	p.displaced_volume_m3 = displaced_volume_m3;
	p.ballast_mass_kg = ballast_mass_kg;
	p.cob_offset_local = to_vec3(cob_offset_local);
	p.added_mass_diag = to_vec3(added_mass_diag);
	return ws->set_body_buoyancy_params(body, p);
}

uint64_t core_world_state_hash(const WorldCore &core) noexcept {
	return core.bodies.compute_deterministic_state_hash();
}

} // namespace boil::world

// Boil Physics Engine — Layer 6 Frame Sync, Wrench Snapshot & Verlet Integration Stage
// SPDX-License-Identifier: MIT

#include "L6_world/frame_integration_stage.hpp"

#include "L4_spatial/swept_ccd.hpp"

#include <algorithm>
#include <cmath>
#include <span>

namespace boil::world {

namespace {

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_linear_dof(math::SimdDVec3 v, uint8_t dof) noexcept {
	return math::SimdDVec3((dof & matter::kDofTx) ? v.x() : 0.0, (dof & matter::kDofTy) ? v.y() : 0.0, (dof & matter::kDofTz) ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_angular_dof(math::SimdDVec3 v, uint8_t dof) noexcept {
	return math::SimdDVec3((dof & matter::kDofRx) ? v.x() : 0.0, (dof & matter::kDofRy) ? v.y() : 0.0, (dof & matter::kDofRz) ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 apply_world_inv_inertia_f64(
	const math::DQuat &rot, const math::SimdVec3 &inv_i, math::SimdDVec3 world_vec, uint8_t dof) noexcept {
	const math::SimdDVec3 masked = mask_angular_dof(world_vec, dof);
	if (masked.length_sq() == 0.0) return math::SimdDVec3::zero();
	const math::SimdDVec3 loc = rot.inv_rotate(masked);
	return mask_angular_dof(rot.rotate(math::SimdDVec3(
		loc.x() * static_cast<double>(inv_i.x()),
		loc.y() * static_cast<double>(inv_i.y()),
		loc.z() * static_cast<double>(inv_i.z()))), dof);
}

[[nodiscard]] bool is_body_frame_attached(const WorldCore &core, BodyHandle body) noexcept {
	if (core.frame_attachments.empty() || !body.is_valid()) return false;
	for (const FrameBodyAttach &att : core.frame_attachments.span()) {
		if (att.body == body && core.frames.is_alive(att.frame)) return true;
	}
	return false;
}

void apply_fluid_wrenches(matter::BodyStore &bodies, std::span<const matter::FluidWrench> wrenches) noexcept {
	const std::size_t n = bodies.size();
	auto forces = bodies.forces();
	auto torques = bodies.torques();
	const auto mtypes = bodies.motion_types();
	const auto dofs = bodies.dof_masks();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	for (const matter::FluidWrench &w : wrenches) {
		if (w.body_slot >= n || mtypes[w.body_slot] != kDynamic) continue;
		if (w.force.is_finite()) forces[w.body_slot] += mask_linear_dof(w.force, dofs[w.body_slot]);
		if (w.torque.is_finite()) torques[w.body_slot] += mask_angular_dof(w.torque, dofs[w.body_slot]);
	}
}

void restore_user_wrenches(WorldCore &core) noexcept {
	if (!core.user_wrenches_snapshotted || core.bodies.active_count() == 0u) return;
	auto forces = core.bodies.forces();
	auto torques = core.bodies.torques();
	const std::size_t n = forces.size();
	const std::size_t fc = std::min(n, core.scratch_user_forces.size());
	const std::size_t tc = std::min(n, core.scratch_user_torques.size());
	std::copy_n(core.scratch_user_forces.data(), fc, forces.data());
	std::fill(forces.begin() + static_cast<std::ptrdiff_t>(fc), forces.end(), math::SimdDVec3::zero());
	std::copy_n(core.scratch_user_torques.data(), tc, torques.data());
	std::fill(torques.begin() + static_cast<std::ptrdiff_t>(tc), torques.end(), math::SimdDVec3::zero());
}

} // namespace

void snapshot_user_wrenches(WorldCore &core) noexcept {
	if (core.bodies.active_count() == 0u) {
		core.user_wrenches_snapshotted = false;
		return;
	}
	const auto forces = core.bodies.forces();
	const auto torques = core.bodies.torques();
	const std::size_t n = forces.size();
	const bool f_ok = (core.scratch_user_forces.try_resize(n) == ErrorCode::Ok);
	const bool t_ok = (core.scratch_user_torques.try_resize(n) == ErrorCode::Ok);
	if (f_ok) std::copy_n(forces.data(), n, core.scratch_user_forces.data());
	if (t_ok) std::copy_n(torques.data(), n, core.scratch_user_torques.data());
	core.user_wrenches_snapshotted = (f_ok && t_ok);
}

void clear_user_wrenches(WorldCore &core) noexcept {
	auto forces = core.bodies.forces();
	auto torques = core.bodies.torques();
	if (core.user_wrenches_snapshotted) {
		std::fill(forces.begin(), forces.end(), math::SimdDVec3::zero());
		std::fill(torques.begin(), torques.end(), math::SimdDVec3::zero());
		core.user_wrenches_snapshotted = false;
		return;
	}
	const std::size_t n = forces.size();
	for (const uint32_t s : core.bodies.active_slots()) {
		if (s < n) {
			forces[s] = math::SimdDVec3::zero();
			torques[s] = math::SimdDVec3::zero();
		}
	}
}

void sync_frame_attached_bodies(WorldCore &core) noexcept {
	if (core.frame_attachments.empty()) return;
	auto positions = core.bodies.positions();
	auto rotations = core.bodies.rotations();
	auto lin_vels = core.bodies.linear_velocities();
	auto ang_vels = core.bodies.angular_velocities();
	const auto mtypes = core.bodies.motion_types();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	bool any_moved = false;
	for (const FrameBodyAttach &att : core.frame_attachments.span()) {
		const uint32_t slot = core.bodies.slot_of(att.body);
		if (slot == kInvalidIndex || mtypes[slot] == kDynamic) continue;
		const Result<matter::FrameWorldState> ws_res = core.frames.world_state(att.frame);
		if (!ws_res.ok()) continue;
		const matter::FrameWorldState &ws = ws_res.value();
		const math::SimdDVec3 r_local = att.local_pos.to_dvec3();
		const matter::SpacePos new_pos = ws.origin.translated(ws.orientation.rotate(r_local));
		const math::DQuat new_rot = (ws.orientation * att.local_rot).normalized();
		const math::DQuat old_rot = rotations[slot];
		const double rot_dot = old_rot.x() * new_rot.x() + old_rot.y() * new_rot.y() +
		                       old_rot.z() * new_rot.z() + old_rot.w() * new_rot.w();
		const bool moved = ((new_pos - positions[slot]).length_sq() > 0.0) || (1.0 - std::abs(rot_dot) > 1.0e-12);
		const spatial::SpaceBounds old_bounds = moved ? compute_body_space_bounds(core, slot) : spatial::SpaceBounds::empty();
		positions[slot] = new_pos;
		rotations[slot] = new_rot;
		lin_vels[slot] = ws.vel + ws.orientation.rotate(math::SimdDVec3::cross(ws.omega_local, r_local));
		ang_vels[slot] = ws.orientation.rotate(ws.omega_local);
		if (moved) {
			const spatial::SpaceBounds new_bounds = compute_body_space_bounds(core, slot);
			wake_dynamic_in_bounds(core, old_bounds, 0.15);
			wake_dynamic_in_bounds(core, new_bounds, 0.15);
			sync_single_body_bounds(core, slot);
			any_moved = true;
		}
	}
	if (any_moved) core.broadphase.optimize();
}

void integrate_rotation_conserving_angular_momentum(
	math::DQuat &io_rot, math::SimdDVec3 &io_omega, const math::SimdVec3 &inv_i, uint8_t dof, double dt_sub) noexcept {
	if (dt_sub <= 0.0) return;
	const uint8_t rot_dofs = static_cast<uint8_t>(dof & matter::kDofRotationMask);
	if (rot_dofs == 0u) { io_omega = math::SimdDVec3::zero(); return; }
	const math::SimdDVec3 w = mask_angular_dof(io_omega, dof);
	if (w.length_sq() == 0.0) { io_omega = math::SimdDVec3::zero(); return; }
	if (rot_dofs == matter::kDofRotationMask && inv_i.x() > 0.0f && inv_i.y() > 0.0f && inv_i.z() > 0.0f) {
		const math::SimdDVec3 lw = io_rot.inv_rotate(w);
		const math::SimdDVec3 ang_mom = io_rot.rotate(math::SimdDVec3(
			lw.x() / static_cast<double>(inv_i.x()),
			lw.y() / static_cast<double>(inv_i.y()),
			lw.z() / static_cast<double>(inv_i.z())));
		const math::DQuat q_mid = io_rot.integrate_angular_velocity(w, 0.5 * dt_sub);
		const math::SimdDVec3 w_mid = apply_world_inv_inertia_f64(q_mid, inv_i, ang_mom, dof);
		io_rot = io_rot.integrate_angular_velocity(w_mid, dt_sub);
		io_omega = apply_world_inv_inertia_f64(io_rot, inv_i, ang_mom, dof);
	} else {
		io_rot = io_rot.integrate_angular_velocity(w, dt_sub);
		io_omega = w;
	}
}

void pre_integrate_and_kick_verlet(WorldCore &core, double dt_sub) noexcept {
	const float dt_f = static_cast<float>(dt_sub);

	// 1. Restore user wrenches across substeps, then run vehicles on the same substep.
	restore_user_wrenches(core);
	for (actors::VehicleController &vc : core.vehicles.dense_span()) {
		vc.update(dt_sub, core.bodies, core.shapes, core.broadphase);
	}

	// 2. Gather exclusive fluid wrenches from WaterSolvers and AirSolver.
	for (fluid::WaterSolver &ws : core.waters.dense_span()) {
		ws.couple_bodies(core.bodies, core.shapes, dt_f, core.scratch_wrenches, &core.gravity);
		apply_fluid_wrenches(core.bodies, core.scratch_wrenches.span());
		(void)ws.wake_sleeping_in_waves(core.bodies, core.shapes, &core.gravity);
	}
	if (core.has_atmosphere) {
		const auto &surfaces = core.air.aero_surfaces();
		for (const AeroSurfaceMeta &meta : core.aero_meta.span()) {
			if (meta.index >= surfaces.size()) continue;
			const uint32_t slot = core.bodies.slot_of(meta.body);
			if (slot == kInvalidIndex) {
				core.air.deactivate_aero_surface(meta.index);
			} else if (surfaces[meta.index].body_slot != slot) {
				fluid::AeroSurface updated = surfaces[meta.index];
				updated.body_slot = slot;
				(void)core.air.set_aero_surface(meta.index, updated);
			}
		}
		if (core.air.compute_body_wrenches(core.bodies, core.shapes, core.scratch_wrenches, dt_f).ok()) {
			apply_fluid_wrenches(core.bodies, core.scratch_wrenches.span());
		}
		(void)core.air.wake_bodies_in_wind(core.bodies, core.shapes);
	}

	// 3. Prepare Verlet gravity and free-body flag buffers.
	const std::size_t body_count = core.bodies.size();
	if (core.scratch_verlet_grav.try_resize(body_count) == ErrorCode::Ok) {
		std::fill(core.scratch_verlet_grav.begin(), core.scratch_verlet_grav.end(), math::SimdDVec3::zero());
	}
	if (core.scratch_free_body_flags.try_resize(body_count) == ErrorCode::Ok) {
		std::fill(core.scratch_free_body_flags.begin(), core.scratch_free_body_flags.end(), uint8_t{0u});
	}

	// 4. Advance unattached kinematics and kick dynamic velocities.
	auto positions = core.bodies.positions();
	auto rotations = core.bodies.rotations();
	auto lin_vels = core.bodies.linear_velocities();
	auto ang_vels = core.bodies.angular_velocities();
	auto forces = core.bodies.forces();
	auto torques = core.bodies.torques();
	const auto inv_masses = core.bodies.inv_masses();
	const auto inv_inertias = core.bodies.inv_inertia_diags();
	const auto lin_damps = core.bodies.linear_dampings();
	const auto ang_damps = core.bodies.angular_dampings();
	const auto mtypes = core.bodies.motion_types();
	const auto dofs = core.bodies.dof_masks();
	const auto body_frames = core.bodies.frames();
	auto verlet_grav = core.scratch_verlet_grav.span();

	const bool has_grav_sources = (core.gravity.source_count() > 0u);
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static);
	const uint8_t kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);

	bool any_kinematic_moved = false;
	for (const uint32_t s : core.bodies.active_slots()) {
		const uint8_t mt = mtypes[s];
		if (mt == kStatic) continue;
		const uint8_t dof = dofs[s];
		if (mt == kKinematic) {
			if (is_body_frame_attached(core, core.bodies.handle_at_slot(s))) continue;
			const math::SimdDVec3 v = mask_linear_dof(lin_vels[s], dof);
			const math::SimdDVec3 w = mask_angular_dof(ang_vels[s], dof);
			lin_vels[s] = v;
			ang_vels[s] = w;
			const bool ccd_owns_pos = spatial::SweptCcd::needs_ccd(core.bodies, core.shapes, s, dt_sub);
			if (!ccd_owns_pos) positions[s].advance(v * dt_sub);
			if (w.length_sq() > 0.0) rotations[s] = rotations[s].integrate_angular_velocity(w, dt_sub);
			if (!ccd_owns_pos || w.length_sq() > 0.0) {
				sync_single_body_bounds(core, s);
				any_kinematic_moved = true;
			}
			continue;
		}

		const math::SimdDVec3 g_acc = core.gravity.acceleration_at(positions[s]);
		if (s < verlet_grav.size()) verlet_grav[s] = g_acc;

		math::SimdDVec3 ext_torque = torques[s];
		if (has_grav_sources) {
			const math::SimdVec3 ii = inv_inertias[s];
			const math::SimdDVec3 inertia_diag(
				ii.x() > 0.0f ? (1.0 / static_cast<double>(ii.x())) : 0.0,
				ii.y() > 0.0f ? (1.0 / static_cast<double>(ii.y())) : 0.0,
				ii.z() > 0.0f ? (1.0 / static_cast<double>(ii.z())) : 0.0);
			ext_torque += mask_angular_dof(core.gravity.gravity_gradient_torque(positions[s], rotations[s], inertia_diag), dof);
		}

		math::SimdDVec3 fict_acc = math::SimdDVec3::zero();
		if (const FrameHandle fh = body_frames[s]; fh.is_valid()) {
			if (const Result<matter::FrameWorldState> ws_res = core.frames.world_state(fh); ws_res.ok()) {
				const matter::FrameWorldState &ws = ws_res.value();
				const math::SimdDVec3 r_local = ws.orientation.inv_rotate(positions[s] - ws.origin);
				const math::SimdDVec3 u_local = ws.orientation.inv_rotate(lin_vels[s]);
				fict_acc = ws.orientation.rotate(core.frames.fictitious_acceleration(fh, r_local, u_local));
			}
		}

		const double inv_m = static_cast<double>(inv_masses[s]);
		const math::SimdDVec3 f_acc = (inv_m > 0.0) ? (forces[s] * inv_m) : math::SimdDVec3::zero();
		const double ld = static_cast<double>(lin_damps[s]);
		const double lin_damp = (ld > 0.0) ? std::exp(-ld * dt_sub) : 1.0;
		lin_vels[s] = mask_linear_dof(lin_vels[s] * lin_damp + (g_acc + f_acc + fict_acc) * dt_sub, dof);

		const math::SimdDVec3 ang_acc = apply_world_inv_inertia_f64(rotations[s], inv_inertias[s], ext_torque, dof);
		const double ad = static_cast<double>(ang_damps[s]);
		const double ang_damp = (ad > 0.0) ? std::exp(-ad * dt_sub) : 1.0;
		ang_vels[s] = mask_angular_dof(ang_vels[s] * ang_damp + ang_acc * dt_sub, dof);
		forces[s] = math::SimdDVec3::zero();
		torques[s] = math::SimdDVec3::zero();
	}
	if (any_kinematic_moved) core.broadphase.optimize();
}

void integrate_free_island_f64(WorldCore &core, uint32_t island_idx, double dt_sub) noexcept {
	if (dt_sub <= 0.0) return;
	const matter::IslandSlice &island = core.islands.islands()[island_idx];
	const uint32_t dyn_count = core.islands.dynamic_body_count(island_idx);
	const auto all_slots = core.islands.body_slots();
	auto rotations = core.bodies.rotations();
	auto lin_vels = core.bodies.linear_velocities();
	auto ang_vels = core.bodies.angular_velocities();
	const auto inv_inertias = core.bodies.inv_inertia_diags();
	const auto dofs = core.bodies.dof_masks();
	const auto mtypes = core.bodies.motion_types();
	const auto verlet_grav = core.scratch_verlet_grav.span();
	auto free_flags = core.scratch_free_body_flags.span();
	auto staged_deltas = core.scratch_pos_deltas.span();
	auto staged_flags = core.scratch_has_pos_delta.span();

	const bool use_verlet = (core.gravity.source_count() > 0u);
	const double half_dt = 0.5 * dt_sub;
	const std::size_t body_count = core.bodies.size();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	for (uint32_t k = 0u; k < dyn_count; ++k) {
		const uint32_t slot = all_slots[island.body_offset + k];
		if (slot >= body_count || mtypes[slot] != kDynamic) continue;
		const uint8_t dof = dofs[slot];
		math::SimdDVec3 v = lin_vels[slot];
		if (use_verlet && slot < verlet_grav.size() && slot < free_flags.size()) {
			v = mask_linear_dof(v - verlet_grav[slot] * half_dt, dof);
			lin_vels[slot] = v;
			free_flags[slot] = 1u;
		}
		if (slot < staged_deltas.size() && slot < staged_flags.size()) {
			staged_deltas[slot] = mask_linear_dof(v * dt_sub, dof);
			staged_flags[slot] = 1u;
		}
		integrate_rotation_conserving_angular_momentum(rotations[slot], ang_vels[slot], inv_inertias[slot], dof, dt_sub);
	}
}

void finish_free_body_verlet_kicks(WorldCore &core, double dt_sub) noexcept {
	if (core.gravity.source_count() == 0u || dt_sub <= 0.0) return;
	const auto free_flags = core.scratch_free_body_flags.span();
	const auto positions = core.bodies.positions();
	auto lin_vels = core.bodies.linear_velocities();
	const auto mtypes = core.bodies.motion_types();
	const auto dofs = core.bodies.dof_masks();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const double half_dt = 0.5 * dt_sub;

	for (const uint32_t s : core.bodies.active_slots()) {
		if (s >= free_flags.size() || free_flags[s] == 0u || mtypes[s] != kDynamic) continue;
		lin_vels[s] = mask_linear_dof(lin_vels[s] + core.gravity.acceleration_at(positions[s]) * half_dt, dofs[s]);
	}
}

} // namespace boil::world

// Boil Physics Engine — Layer 6 Frame Sync, Wrench Snapshot & Verlet Integration Stage
// SPDX-License-Identifier: MIT

#include "L6_world/frame_integration_stage.hpp"

#include "L3_matter/relativity.hpp"
#include "L4_spatial/swept_ccd.hpp"
#include "L5_domains/fluid/thermal_heating.hpp"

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

[[nodiscard]] BOIL_FORCE_INLINE math::DQuat compose_eff_rot_f64(
	const math::DQuat &rot, const math::SimdQuat &inertia_rot) noexcept {
	if (inertia_rot.x() == 0.0f && inertia_rot.y() == 0.0f && inertia_rot.z() == 0.0f) return rot;
	return (rot * math::DQuat::from_quat_f32(inertia_rot).normalized()).normalized();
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

void integrate_rotation_with_rotor(
	math::DQuat &io_rot, math::SimdDVec3 &io_omega, const math::SimdVec3 &inv_i,
	uint8_t dof, double dt_sub, const math::SimdDVec3 &internal_ang_mom_local,
	const math::SimdQuat &inertia_rot) noexcept {
	if (dt_sub <= 0.0) return;
	const uint8_t rot_dofs = static_cast<uint8_t>(dof & matter::kDofRotationMask);
	if (rot_dofs == 0u) { io_omega = math::SimdDVec3::zero(); return; }
	const math::SimdDVec3 w = mask_angular_dof(io_omega, dof);
	if (w.length_sq() == 0.0) { io_omega = math::SimdDVec3::zero(); return; }
	if (rot_dofs == matter::kDofRotationMask && inv_i.x() > 0.0f && inv_i.y() > 0.0f && inv_i.z() > 0.0f) {
		const double ix = 1.0 / static_cast<double>(inv_i.x());
		const double iy = 1.0 / static_cast<double>(inv_i.y());
		const double iz = 1.0 / static_cast<double>(inv_i.z());
		const double min_i = std::min({ix, iy, iz});
		const double max_i = std::max({ix, iy, iz});
		const bool has_rotor = (internal_ang_mom_local.length_sq() > 0.0);
		if (!has_rotor && inv_i.x() == inv_i.y() && inv_i.y() == inv_i.z()) {
			io_rot = io_rot.integrate_angular_velocity(w, dt_sub);
			io_omega = w;
			return;
		}
		const double aspect = (min_i > 0.0) ? (max_i / min_i) : 1.0;
		const bool has_irot = (inertia_rot.x() != 0.0f || inertia_rot.y() != 0.0f || inertia_rot.z() != 0.0f);
		const math::DQuat q_i = has_irot ? math::DQuat::from_quat_f32(inertia_rot).normalized() : math::DQuat::identity();
		const math::DQuat q_eff0 = has_irot ? (io_rot * q_i).normalized() : io_rot;
		const math::SimdDVec3 lw = q_eff0.inv_rotate(w);
		const math::SimdDVec3 l_spin_world0 = q_eff0.rotate(math::SimdDVec3(lw.x() * ix, lw.y() * iy, lw.z() * iz));
		const math::SimdDVec3 ang_mom = has_rotor ? (l_spin_world0 + io_rot.rotate(internal_ang_mom_local)) : l_spin_world0;

		// Closed-form Poinsot solution for torque-free axisymmetric bodies without internal rotors.
		if (!has_rotor) {
			const double sym_eps = 1.0e-5 * max_i;
			int sym_axis = -1;
			double ia = 0.0, it = 0.0, lw_a = 0.0;
			if (std::abs(iy - iz) <= sym_eps) { sym_axis = 0; ia = ix; it = 0.5 * (iy + iz); lw_a = lw.x(); }
			else if (std::abs(ix - iz) <= sym_eps) { sym_axis = 1; ia = iy; it = 0.5 * (ix + iz); lw_a = lw.y(); }
			else if (std::abs(ix - iy) <= sym_eps) { sym_axis = 2; ia = iz; it = 0.5 * (ix + iy); lw_a = lw.z(); }
			if (sym_axis >= 0 && it > 0.0) {
				const math::SimdDVec3 w_space = ang_mom / it;
				const double wb_mag = (1.0 - ia / it) * lw_a;
				const math::SimdDVec3 e_a = (sym_axis == 0) ? math::SimdDVec3::unit_x()
					: ((sym_axis == 1) ? math::SimdDVec3::unit_y() : math::SimdDVec3::unit_z());
				const math::DQuat q_space = math::DQuat::from_rotation_vector(w_space * dt_sub);
				const math::DQuat q_body = math::DQuat::from_rotation_vector(e_a * (wb_mag * dt_sub));
				const math::DQuat q_eff_next = (q_space * q_eff0 * q_body).normalized();
				io_rot = has_irot ? (q_eff_next * q_i.conjugate()).normalized() : q_eff_next;
				io_omega = apply_world_inv_inertia_f64(q_eff_next, inv_i, ang_mom, dof);
				return;
			}
		}

		const double inv_ix = static_cast<double>(inv_i.x()), inv_iy = static_cast<double>(inv_i.y()), inv_iz = static_cast<double>(inv_i.z());
		// When there is no internal rotor, integrate q_eff = io_rot * q_i directly in the principal frame:
		// left-multiplying q_eff by exp(w_world * h) is algebraically identical to stepping io_rot and right-multiplying by q_i,
		// eliminating per-substep (q * q_i).normalized() and mask_angular_dof overhead on triaxial compound bodies.
		math::DQuat q_step = has_rotor ? io_rot : q_eff0;
		auto solve_omega = [&](const math::DQuat &q) noexcept -> math::SimdDVec3 {
			if (!has_rotor) {
				const math::SimdDVec3 loc = q.inv_rotate(ang_mom);
				return q.rotate(math::SimdDVec3(loc.x() * inv_ix, loc.y() * inv_iy, loc.z() * inv_iz));
			}
			const math::DQuat q_eff = has_irot ? (q * q_i).normalized() : q;
			const math::SimdDVec3 l_spin = ang_mom - q.rotate(internal_ang_mom_local);
			return apply_world_inv_inertia_f64(q_eff, inv_i, l_spin, dof);
		};
		auto body_ke = [&](const math::DQuat &q, const math::SimdDVec3 &omega) noexcept -> double {
			const math::SimdDVec3 l_spin = has_rotor ? (ang_mom - q.rotate(internal_ang_mom_local)) : ang_mom;
			return 0.5 * math::SimdDVec3::dot(omega, l_spin);
		};

		// Substepped torque-free midpoint Euler conserving L_world = q * (I * w_local + L_int) and KE_rot.
		const double w_mag = w.length();
		const double rotor_rate = (has_rotor && min_i > 0.0) ? (internal_ang_mom_local.length() / min_i) : 0.0;
		const double angle = std::max(w_mag, rotor_rate) * dt_sub;
		uint32_t n_sub = 1u;
		if (has_rotor) {
			n_sub = static_cast<uint32_t>(std::clamp(std::ceil(angle / 0.05), 2.0, 64.0));
		} else if (angle > 0.25 || (aspect > 10.0 && angle > 0.05)) {
			n_sub = static_cast<uint32_t>(std::clamp(std::ceil(angle / 0.08), 2.0, 32.0));
		}
		const double ke0 = (aspect > 10.0) ? body_ke(q_step, w) : 0.0;
		const double h = dt_sub / static_cast<double>(n_sub);
		math::SimdDVec3 w_cur = w;
		for (uint32_t s = 0u; s < n_sub; ++s) {
			const math::DQuat q_prev = q_step;
			const math::DQuat q_mid = math::DQuat::from_rotation_vector(w_cur * (0.5 * h)) * q_step;
			const math::SimdDVec3 w_mid = solve_omega(q_mid);
			math::DQuat q_next = math::DQuat::from_rotation_vector(w_mid * h) * q_step;
			math::SimdDVec3 w_next = solve_omega(q_next);
			if (aspect > 10.0 && ke0 > 0.0 && body_ke(q_next, w_next) > ke0 * 1.02) {
				// Refine this substep further so slender triaxial rods stay on their energy ellipsoid.
				const uint32_t fine = 8u;
				const double hf = h / static_cast<double>(fine);
				q_next = q_prev;
				w_next = w_cur;
				for (uint32_t f = 0u; f < fine; ++f) {
					const math::DQuat qm = q_next.integrate_angular_velocity(w_next, 0.5 * hf);
					const math::SimdDVec3 wm = solve_omega(qm);
					const math::DQuat qcand = q_next.integrate_angular_velocity(wm, hf);
					const math::SimdDVec3 wcand = solve_omega(qcand);
					const double ke_cand = body_ke(qcand, wcand);
					if (ke_cand <= ke0 * 1.05) {
						q_next = qcand;
						w_next = wcand;
					} else {
						// Subdivide this fine step further rather than truncating dt_sub.
						constexpr uint32_t kMicro = 8u;
						const double hm = hf / static_cast<double>(kMicro);
						for (uint32_t m = 0u; m < kMicro; ++m) {
							const math::DQuat qmm = q_next.integrate_angular_velocity(w_next, 0.5 * hm);
							math::SimdDVec3 wmm = solve_omega(qmm);
							const double ke_mm = body_ke(qmm, wmm);
							if (ke_mm > ke0 * 1.05) {
								wmm = std::isfinite(ke_mm) ? (wmm * std::sqrt(ke0 / ke_mm)) : math::SimdDVec3::zero();
							}
							q_next = q_next.integrate_angular_velocity(wmm, hm);
							w_next = solve_omega(q_next);
							const double ke_end = body_ke(q_next, w_next);
							if (ke_end > ke0 * 1.05) {
								w_next = std::isfinite(ke_end) ? (w_next * std::sqrt(ke0 / ke_end)) : math::SimdDVec3::zero();
							}
						}
					}
				}
			}
			q_step = q_next;
			w_cur = w_next;
		}
		io_rot = (!has_rotor && has_irot) ? (q_step * q_i.conjugate()).normalized() : q_step.normalized();
		io_omega = w_cur;
	} else {
		io_rot = io_rot.integrate_angular_velocity(w, dt_sub);
		io_omega = w;
	}
}

void integrate_rotation_conserving_angular_momentum(
	math::DQuat &io_rot, math::SimdDVec3 &io_omega, const math::SimdVec3 &inv_i, uint8_t dof, double dt_sub) noexcept {
	integrate_rotation_with_rotor(io_rot, io_omega, inv_i, dof, dt_sub, math::SimdDVec3::zero());
}

void pre_integrate_and_kick_verlet(WorldCore &core, double dt_sub) noexcept {
	const float dt_f = static_cast<float>(dt_sub);
	const std::size_t body_count = core.bodies.size();
	if (core.gravity.has_owned_sources()) core.gravity.sync_owned_sources(core.bodies);

	// 1. Restore user wrenches across substeps, then run vehicles on the same substep.
	restore_user_wrenches(core);
	for (actors::VehicleController &vc : core.vehicles.dense_span()) {
		vc.update(dt_sub, core.bodies, core.shapes, core.broadphase);
	}

	// 2. Gather exclusive fluid wrenches from WaterSolvers and AirSolver (masking submerged bodies).
	const bool have_submerged = (core.scratch_submerged.try_resize(body_count, 0.0f) == ErrorCode::Ok);
	if (have_submerged) {
		std::fill(core.scratch_submerged.begin(), core.scratch_submerged.end(), 0.0f);
	}
	auto submerged = core.scratch_submerged.span();

	for (fluid::WaterSolver &ws : core.waters.dense_span()) {
		ws.couple_bodies(core.bodies, core.shapes, dt_f, core.scratch_wrenches, &core.gravity);
		if (have_submerged) {
			for (const matter::FluidWrench &w : core.scratch_wrenches.span()) {
				if (w.body_slot < submerged.size()) {
					const float sf = std::clamp(w.submerged_fraction, 0.0f, 1.0f);
					submerged[w.body_slot] = std::max(submerged[w.body_slot], sf);
				}
			}
		}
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
		bool any_active_aero = false;
		for (const fluid::AeroSurface &sf : surfaces) {
			if (sf.body_slot < body_count && sf.area > 0.0f) { any_active_aero = true; break; }
		}
		std::span<const float> exp_span{};
		std::span<const float> clr_span{};
		if (any_active_aero) {
			const std::size_t s_count = surfaces.size();
			const bool have_exp = (core.scratch_surf_exposures.try_resize(s_count, 1.0f) == ErrorCode::Ok);
			const bool have_clr = (core.scratch_surf_clearances.try_resize(s_count, -1.0f) == ErrorCode::Ok);
			if (have_exp) std::fill(core.scratch_surf_exposures.begin(), core.scratch_surf_exposures.end(), 1.0f);
			if (have_clr) std::fill(core.scratch_surf_clearances.begin(), core.scratch_surf_clearances.end(), -1.0f);
			const auto bp = core.bodies.positions();
			const auto br = core.bodies.rotations();
			const auto bmt = core.bodies.motion_types();
			const auto bsh = core.bodies.shapes();
			const uint8_t kSt = static_cast<uint8_t>(matter::MotionType::Static);
			uint32_t plane_slots[16]{};
			uint32_t plane_count = 0u;
			if (have_clr) {
				for (uint32_t ps = 0u; ps < static_cast<uint32_t>(body_count) && plane_count < 16u; ++ps) {
					if (bmt[ps] != kSt) continue;
					const geom::ShapeRecord *rec = core.shapes.find(bsh[ps]);
					if (rec != nullptr && rec->kind == geom::ShapeKind::Plane) plane_slots[plane_count++] = ps;
				}
			}
			for (std::size_t si = 0u; si < s_count; ++si) {
				const fluid::AeroSurface &sf = surfaces[si];
				if (sf.body_slot >= body_count || sf.area <= 0.0f) continue;
				const matter::SpacePos cp_w = bp[sf.body_slot].translated(br[sf.body_slot].rotate(math::SimdDVec3(sf.local_cp)));
				float exp_i = 1.0f;
				if (!core.waters.empty()) {
					for (const fluid::WaterSolver &ws : core.waters.dense_span()) {
						if (ws.sample_water(cp_w, &core.gravity).submerged) { exp_i = 0.0f; break; }
					}
				}
				if (have_exp) core.scratch_surf_exposures[si] = exp_i;
				if (have_clr && exp_i > 0.0f) {
					double best_clr = 1.0e30;
					bool has_clr = false;
					for (const TerrainEntry &te : core.terrains.dense_span()) {
						const geom::HeightFieldGrid *hf = core.shapes.heightfield(te.hf_payload);
						if (hf == nullptr || !hf->is_initialized()) continue;
						const math::SimdDVec3 rel = cp_w - te.origin;
						const geom::HeightSample hs = hf->sample_height(static_cast<float>(rel.x()), static_cast<float>(rel.z()));
						if (!hs.valid) continue;
						const double clr = rel.y() - static_cast<double>(hs.height);
						if (clr >= 0.0 && clr < best_clr) { best_clr = clr; has_clr = true; }
					}
					for (const SphericalTerrainEntry &se : core.spherical_terrains.dense_span()) {
						const geom::SphericalHeightField *shf = core.shapes.spherical_terrain(se.payload_index);
						if (shf == nullptr || !shf->is_initialized()) continue;
						const math::SimdDVec3 rel = cp_w - se.center;
						const double dist = rel.length();
						if (dist <= 1.0e-6) continue;
						const double clr = dist - shf->sample_radius(rel / dist);
						if (clr >= 0.0 && clr < best_clr) { best_clr = clr; has_clr = true; }
					}
					if (plane_count > 0u) {
						const math::SimdDVec3 g_here = core.gravity.acceleration_at(cp_w);
						const double g_len = g_here.length();
						for (uint32_t pi = 0u; pi < plane_count; ++pi) {
							const uint32_t ps = plane_slots[pi];
							const geom::PlaneDesc &pl = core.shapes.find(bsh[ps])->primitive.data.plane;
							const math::SimdDVec3 n_raw = br[ps].rotate(math::SimdDVec3::from_vec3f(pl.normal));
							const double n_len = n_raw.length();
							if (n_len <= 1.0e-6) continue;
							const math::SimdDVec3 n_w = n_raw / n_len;
							if (g_len > 1.0e-6 && math::SimdDVec3::dot(n_w, g_here) >= -0.5 * g_len) continue;
							const double clr = math::SimdDVec3::dot(cp_w - bp[ps], n_w) + static_cast<double>(pl.constant) / n_len;
							if (clr >= 0.0 && clr < best_clr) { best_clr = clr; has_clr = true; }
						}
					}
					core.scratch_surf_clearances[si] = has_clr ? static_cast<float>(best_clr) : -1.0f;
				}
			}
			if (have_exp) exp_span = core.scratch_surf_exposures.span();
			if (have_clr) clr_span = core.scratch_surf_clearances.span();
		}
		auto body_has_aero = [&](uint32_t slot) noexcept -> bool {
			if (!any_active_aero) return false;
			for (const fluid::AeroSurface &sf : surfaces) {
				if (sf.body_slot == slot && sf.area > 0.0f) return true;
			}
			return false;
		};
		core::AlignedBuffer<fluid::WakeReactionImpulse, 16> *rx_ptr =
			core.air.atmosphere().enable_two_way_wake_reaction ? &core.scratch_wake_reactions : nullptr;
		if (core.air.compute_body_wrenches(core.bodies, core.shapes, core.scratch_wrenches, dt_f, &core.gravity, exp_span, clr_span, rx_ptr).ok()) {
			if (have_submerged) {
				for (matter::FluidWrench &w : core.scratch_wrenches.span()) {
					if (w.body_slot < submerged.size() && !body_has_aero(w.body_slot)) {
						const float air_frac = 1.0f - submerged[w.body_slot];
						w.force *= air_frac;
						w.torque *= air_frac;
					}
				}
			}
			apply_fluid_wrenches(core.bodies, core.scratch_wrenches.span());
			if (rx_ptr != nullptr && !core.scratch_wake_reactions.empty()) {
				core.air.inject_wake_reactions(core.scratch_wake_reactions.span());
			}
		}
		if (core.waters.empty()) {
			(void)core.air.wake_bodies_in_wind(core.bodies, core.shapes, 0.25f, 0.05f, &core.gravity);
		} else {
			// Snapshot sleeping bodies so wind never wakes bodies that are fully submerged underwater.
			const bool track_sleep = (core.scratch_free_body_flags.try_resize(body_count, 0u) == ErrorCode::Ok);
			if (track_sleep) {
				const auto act_before = core.bodies.active_flags();
				const auto mt_before = core.bodies.motion_types();
				const uint8_t kDyn = static_cast<uint8_t>(matter::MotionType::Dynamic);
				for (std::size_t s = 0u; s < body_count; ++s) {
					core.scratch_free_body_flags[s] = (act_before[s] == 0u && mt_before[s] == kDyn) ? 1u : 0u;
				}
			}
			(void)core.air.wake_bodies_in_wind(core.bodies, core.shapes, 0.25f, 0.05f, &core.gravity);
			if (track_sleep) {
				const auto act_after = core.bodies.active_flags();
				const auto pos_col = core.bodies.positions();
				for (std::size_t s = 0u; s < body_count; ++s) {
					if (core.scratch_free_body_flags[s] == 0u || act_after[s] == 0u) continue;
					bool skip_wake = (have_submerged && submerged[s] >= 0.99f);
					if (!skip_wake) {
						const spatial::SpaceBounds b = compute_body_space_bounds(core, static_cast<uint32_t>(s));
						const double half_y = b.is_valid() ? b.half_extents.y() : 0.0;
						for (const fluid::WaterSolver &ws : core.waters.dense_span()) {
							const fluid::WaterSample smp = ws.sample_water(pos_col[s], &core.gravity);
							if (smp.submerged && static_cast<double>(smp.depth) >= half_y) {
								skip_wake = true;
								break;
							}
						}
					}
					if (skip_wake) {
						(void)core.bodies.deactivate(core.bodies.handle_at_slot(static_cast<uint32_t>(s)));
					}
				}
			}
		}
	}

	// 2b. Per-body atmospheric stagnation/radiative heating & conservative thermal ablation.
	if (core.has_atmosphere && dt_sub > 0.0) {
		const auto pos_col = core.bodies.positions();
		const auto vel_col = core.bodies.linear_velocities();
		const auto mt_col = core.bodies.motion_types();
		const auto inv_m_col = core.bodies.inv_masses();
		const auto inv_i_col = core.bodies.inv_inertia_diags();
		const auto thermal_enabled = core.bodies.thermal_enabled_flags();
		const auto nose_radii = core.bodies.nose_radii_m();
		const auto thermal_areas = core.bodies.thermal_areas_m2();
		const auto ablation_temps = core.bodies.ablation_temps_k();
		const auto heats_of_ablation = core.bodies.heats_of_ablation();
		const auto specific_heats = core.bodies.specific_heats_j_kg_k();
		const auto emissivities = core.bodies.emissivities();
		const auto min_dry_masses = core.bodies.min_dry_masses_kg();
		auto surface_temps = core.bodies.surface_temps_k();
		auto dyn_pressures = core.bodies.dynamic_pressures_pa();
		auto heat_doses = core.bodies.heat_doses_j_m2();
		auto total_ablated = core.bodies.total_ablated_kg();
		const auto &atmo = core.air.atmosphere();
		const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

		for (const uint32_t slot : core.bodies.active_slots()) {
			if (slot >= body_count || mt_col[slot] != kDynamic || thermal_enabled[slot] == 0u) continue;
			const fluid::AirSample air = core.air.sample_air(pos_col[slot]);
			const double v_rel = (vel_col[slot] - math::SimdDVec3::from_vec3f(air.wind_velocity)).length();
			const double q_dyn = 0.5 * static_cast<double>(air.density) * v_rel * v_rel;
			dyn_pressures[slot] = static_cast<float>(std::isfinite(q_dyn) ? q_dyn : 0.0);

			fluid::ThermalHeatingDesc th_desc{};
			th_desc.nose_radius_m = nose_radii[slot];
			th_desc.exposed_area_m2 = thermal_areas[slot];
			th_desc.ablation_temp_k = ablation_temps[slot];
			th_desc.heat_of_ablation_j_kg = heats_of_ablation[slot];
			th_desc.specific_heat_j_kg_k = specific_heats[slot];
			th_desc.emissivity = emissivities[slot];
			th_desc.ambient_temp_k = static_cast<double>(air.temperature_k);
			th_desc.gamma = atmo.adiabatic_index;
			th_desc.gas_constant_r = atmo.gas_constant_r;
			th_desc.radiative_coeff = fluid::kTauberSuttonEarthRadiativeCoeff;
			th_desc.enable_ablation = (heats_of_ablation[slot] > 0.0f);

			const matter::ThermalLoad load = fluid::evaluate_atmospheric_heating(
				th_desc, static_cast<double>(air.density), v_rel,
				static_cast<double>(air.speed_of_sound), surface_temps[slot], dt_sub, slot);
			surface_temps[slot] = load.surface_temp_k;
			heat_doses[slot] += static_cast<float>(static_cast<double>(load.heat_flux_w_m2) * dt_sub);

			if (load.ablated_mass_kg > 0.0f && inv_m_col[slot] > 0.0f) {
				const double old_m = 1.0 / static_cast<double>(inv_m_col[slot]);
				const double min_m = std::max(1.0e-5, static_cast<double>(min_dry_masses[slot]));
				if (old_m > min_m) {
					const double dm = std::min(static_cast<double>(load.ablated_mass_kg), old_m - min_m);
					const double new_m = old_m - dm;
					if (dm > 0.0 && new_m >= min_m && new_m < old_m) {
						const float ratio = static_cast<float>(new_m / old_m);
						const math::SimdVec3 ii = inv_i_col[slot];
						const math::SimdVec3 new_i(
							(ii.x() > 0.0f) ? ((1.0f / ii.x()) * ratio) : 1.0f,
							(ii.y() > 0.0f) ? ((1.0f / ii.y()) * ratio) : 1.0f,
							(ii.z() > 0.0f) ? ((1.0f / ii.z()) * ratio) : 1.0f);
						const BodyHandle bh = core.bodies.handle_at_slot(slot);
						if (core.bodies.set_mass_properties_conserving_momentum(bh, static_cast<float>(new_m), new_i).ok()) {
							total_ablated[slot] += static_cast<float>(dm);
						}
					}
				}
			}
		}
	}

	// 3. Prepare Verlet gravity and free-body flag buffers.
	if (core.scratch_verlet_grav.try_resize(body_count) == ErrorCode::Ok) {
		std::fill(core.scratch_verlet_grav.begin(), core.scratch_verlet_grav.end(), math::SimdDVec3::zero());
	}
	if (core.scratch_free_body_flags.try_resize(body_count) == ErrorCode::Ok) {
		std::fill(core.scratch_free_body_flags.begin(), core.scratch_free_body_flags.end(), uint8_t{0u});
	}

	// 4. Apply optional sparse EM/thermal fields, wake sleeping dynamics near moving kinematics/frames, and kick Verlet.
	if (!core.em.is_empty()) core.em.step_and_apply(core.bodies, dt_sub);
	if (!core.thermal_rad.is_empty()) {
		core.thermal_rad.sync_owned_occluders(core.bodies);
		core.thermal_rad.step_and_apply(core.bodies, dt_sub);
	}
	auto positions = core.bodies.positions();
	auto rotations = core.bodies.rotations();
	auto lin_vels = core.bodies.linear_velocities();
	auto ang_vels = core.bodies.angular_velocities();
	auto forces = core.bodies.forces();
	auto torques = core.bodies.torques();
	const auto inv_masses = core.bodies.inv_masses();
	const auto inv_inertias = core.bodies.inv_inertia_diags();
	const auto inertia_rots = core.bodies.inertia_rots();
	const auto lin_damps = core.bodies.linear_dampings();
	const auto ang_damps = core.bodies.angular_dampings();
	const auto mtypes = core.bodies.motion_types();
	const auto dofs = core.bodies.dof_masks();
	const auto shapes = core.bodies.shapes();
	auto verlet_grav = core.scratch_verlet_grav.span();

	const bool has_grav_sources = (core.gravity.source_count() > 0u);
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static);
	const uint8_t kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);

	// Wake sleeping dynamics overlapping moving frame-attached Static/Kinematic bodies (current + predicted bounds).
	for (const FrameBodyAttach &att : core.frame_attachments.span()) {
		const uint32_t s = core.bodies.slot_of(att.body);
		if (s == kInvalidIndex || mtypes[s] == static_cast<uint8_t>(matter::MotionType::Dynamic)) continue;
		const math::SimdDVec3 v = lin_vels[s];
		const math::SimdDVec3 w = ang_vels[s];
		if (v.length_sq() <= 0.0 && w.length_sq() <= 0.0) continue;
		const spatial::SpaceBounds cur_b = compute_body_space_bounds(core, s);
		wake_dynamic_in_bounds(core, cur_b, 0.15);
		if (const geom::ShapeRecord *rec = core.shapes.find(shapes[s]); rec != nullptr && rec->local_bounds.is_valid()) {
			const spatial::SpaceBounds pred_b = spatial::SweptCcd::compute_swept_bounds(
				positions[s], rotations[s], v, w, dt_sub, rec->local_bounds);
			wake_dynamic_in_bounds(core, pred_b, 0.15);
		}
	}

	core.scratch_wake_queue.clear();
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
			// Keep kinematic pose at t through narrowphase/solve/CCD; defer waking so active_slots is not mutated during iteration.
			if (v.length_sq() > 0.0 || w.length_sq() > 0.0) {
				(void)core.scratch_wake_queue.try_push_back(s);
			}
			continue;
		}

		const math::SimdDVec3 g_acc = core.gravity.acceleration_at_for_body(positions[s], core.bodies.handle_at_slot(s));
		if (s < verlet_grav.size()) verlet_grav[s] = g_acc;

		math::SimdDVec3 ext_torque = torques[s];
		const math::DQuat q_eff = compose_eff_rot_f64(rotations[s], inertia_rots[s]);
		if (has_grav_sources) {
			const math::SimdVec3 ii = inv_inertias[s];
			const math::SimdDVec3 inertia_diag(
				ii.x() > 0.0f ? (1.0 / static_cast<double>(ii.x())) : 0.0,
				ii.y() > 0.0f ? (1.0 / static_cast<double>(ii.y())) : 0.0,
				ii.z() > 0.0f ? (1.0 / static_cast<double>(ii.z())) : 0.0);
			ext_torque += mask_angular_dof(core.gravity.gravity_gradient_torque(positions[s], q_eff, inertia_diag), dof);
		}

		const double inv_m = static_cast<double>(inv_masses[s]);
		const math::SimdDVec3 f_acc = (inv_m > 0.0) ? (forces[s] * inv_m) : math::SimdDVec3::zero();
		const double ld = static_cast<double>(lin_damps[s]);
		const double lin_damp = (ld > 0.0) ? std::exp(-ld * dt_sub) : 1.0;
		if (core.enable_relativity) {
			const double c = core.speed_of_light;
			math::SimdDVec3 v_new = math::SimdDVec3::zero();
			if (inv_m > 0.0) {
				const double m = 1.0 / inv_m;
				const math::SimdDVec3 v_damp = mask_linear_dof(lin_vels[s] * lin_damp, dof);
				const math::SimdDVec3 p0 = matter::relativity::velocity_to_proper_momentum(v_damp, m, c);
				const math::SimdDVec3 dp = mask_linear_dof(forces[s] + g_acc * m, dof) * dt_sub;
				v_new = mask_linear_dof(matter::relativity::proper_momentum_to_velocity(p0 + dp, m, c), dof);
			}
			lin_vels[s] = v_new;
			auto ptimes = core.bodies.proper_times();
			if (s < ptimes.size()) {
				ptimes[s] += dt_sub / matter::relativity::lorentz_gamma(v_new, c);
			}
		} else {
			lin_vels[s] = mask_linear_dof(lin_vels[s] * lin_damp + (g_acc + f_acc) * dt_sub, dof);
		}

		const math::SimdDVec3 ang_acc = apply_world_inv_inertia_f64(q_eff, inv_inertias[s], ext_torque, dof);
		const double ad = static_cast<double>(ang_damps[s]);
		const double ang_damp = (ad > 0.0) ? std::exp(-ad * dt_sub) : 1.0;
		ang_vels[s] = mask_angular_dof(ang_vels[s] * ang_damp + ang_acc * dt_sub, dof);
		forces[s] = math::SimdDVec3::zero();
		torques[s] = math::SimdDVec3::zero();
	}

	// Wake sleeping dynamics overlapping moving unattached kinematics (current + predicted bounds).
	for (const uint32_t s : core.scratch_wake_queue.span()) {
		const math::SimdDVec3 v = lin_vels[s];
		const math::SimdDVec3 w = ang_vels[s];
		const spatial::SpaceBounds cur_b = compute_body_space_bounds(core, s);
		wake_dynamic_in_bounds(core, cur_b, 0.15);
		if (const geom::ShapeRecord *rec = core.shapes.find(shapes[s]); rec != nullptr && rec->local_bounds.is_valid()) {
			const spatial::SpaceBounds pred_b = spatial::SweptCcd::compute_swept_bounds(
				positions[s], rotations[s], v, w, dt_sub, rec->local_bounds);
			wake_dynamic_in_bounds(core, pred_b, 0.15);
		}
	}
}

void advance_unattached_kinematics_post_ccd(
	WorldCore &core,
	double dt_sub,
	std::span<const uint8_t> ccd_handled) noexcept {
	if (dt_sub <= 0.0) return;
	auto positions = core.bodies.positions();
	auto rotations = core.bodies.rotations();
	const auto lin_vels = core.bodies.linear_velocities();
	const auto ang_vels = core.bodies.angular_velocities();
	const auto mtypes = core.bodies.motion_types();
	const auto dofs = core.bodies.dof_masks();
	const uint8_t kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);

	bool any_moved = false;
	for (const uint32_t s : core.bodies.active_slots()) {
		if (mtypes[s] != kKinematic) continue;
		if (is_body_frame_attached(core, core.bodies.handle_at_slot(s))) continue;
		const uint8_t dof = dofs[s];
		const bool ccd_advanced_pos = (s < ccd_handled.size() && ccd_handled[s] != 0u);
		const math::SimdDVec3 v = mask_linear_dof(lin_vels[s], dof);
		const math::SimdDVec3 w = mask_angular_dof(ang_vels[s], dof);
		bool moved = false;
		if (!ccd_advanced_pos && v.length_sq() > 0.0) {
			positions[s].advance(v * dt_sub);
			moved = true;
		}
		if (w.length_sq() > 0.0) {
			rotations[s] = rotations[s].integrate_angular_velocity(w, dt_sub);
			moved = true;
		}
		if (moved) {
			sync_single_body_bounds(core, s);
			any_moved = true;
		}
	}
	if (any_moved) core.broadphase.optimize();
}

void integrate_free_island_f64(WorldCore &core, uint32_t island_idx, double dt_sub) noexcept {
	if (dt_sub <= 0.0) return;
	const matter::IslandSlice &island = core.islands.islands()[island_idx];
	const uint32_t dyn_count = core.islands.dynamic_body_count(island_idx);
	const auto all_slots = core.islands.body_slots();
	auto rotations = core.bodies.rotations();
	auto lin_vels = core.bodies.linear_velocities();
	auto ang_vels = core.bodies.angular_velocities();
	const auto inv_masses = core.bodies.inv_masses();
	const auto inv_inertias = core.bodies.inv_inertia_diags();
	const auto inertia_rots = core.bodies.inertia_rots();
	const auto internal_ang_moms = core.bodies.internal_ang_moms();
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
			if (core.enable_relativity && inv_masses[slot] > 0.0f) {
				const double m = 1.0 / static_cast<double>(inv_masses[slot]);
				v = mask_linear_dof(matter::relativity::apply_relativistic_impulse(
					v, verlet_grav[slot] * (-m * half_dt), m, core.speed_of_light), dof);
			} else {
				v = mask_linear_dof(v - verlet_grav[slot] * half_dt, dof);
			}
			lin_vels[slot] = v;
			free_flags[slot] = 1u;
		}
		if (slot < staged_deltas.size() && slot < staged_flags.size()) {
			staged_deltas[slot] = mask_linear_dof(v * dt_sub, dof);
			staged_flags[slot] = 1u;
		}
		const math::SimdDVec3 l_int = (slot < internal_ang_moms.size()) ? internal_ang_moms[slot] : math::SimdDVec3::zero();
		integrate_rotation_with_rotor(rotations[slot], ang_vels[slot], inv_inertias[slot], dof, dt_sub, l_int, inertia_rots[slot]);
	}
}

void finish_free_body_verlet_kicks(WorldCore &core, double dt_sub) noexcept {
	if (core.gravity.source_count() == 0u || dt_sub <= 0.0) return;
	if (core.gravity.has_owned_sources()) core.gravity.sync_owned_sources(core.bodies);
	const auto free_flags = core.scratch_free_body_flags.span();
	const auto positions = core.bodies.positions();
	auto lin_vels = core.bodies.linear_velocities();
	const auto inv_masses = core.bodies.inv_masses();
	const auto mtypes = core.bodies.motion_types();
	const auto dofs = core.bodies.dof_masks();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const double half_dt = 0.5 * dt_sub;

	for (const uint32_t s : core.bodies.active_slots()) {
		if (s >= free_flags.size() || free_flags[s] == 0u || mtypes[s] != kDynamic) continue;
		const BodyHandle bh = core.bodies.handle_at_slot(s);
		const math::SimdDVec3 g_acc = core.gravity.acceleration_at_for_body(positions[s], bh);
		if (core.enable_relativity && inv_masses[s] > 0.0f) {
			const double m = 1.0 / static_cast<double>(inv_masses[s]);
			lin_vels[s] = mask_linear_dof(matter::relativity::apply_relativistic_impulse(
				lin_vels[s], g_acc * (m * half_dt), m, core.speed_of_light), dofs[s]);
		} else {
			lin_vels[s] = mask_linear_dof(lin_vels[s] + g_acc * half_dt, dofs[s]);
		}
	}
}

} // namespace boil::world

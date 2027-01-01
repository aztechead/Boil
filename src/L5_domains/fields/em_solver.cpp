// Boil Physics Engine — Layer 5 Electromagnetism Field & Particle/Dipole Solver Implementation
// SPDX-License-Identifier: MIT

#include "L5_domains/fields/em_solver.hpp"
#include "L3_matter/relativity.hpp"

#include "L1_substrate/math_mat_quat.hpp"

#include <cmath>

namespace boil::fields {

namespace {

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_linear_dof(
	math::SimdDVec3 v, uint8_t dof_mask) noexcept {
	return math::SimdDVec3(
		(dof_mask & matter::kDofTx) != 0u ? v.x() : 0.0,
		(dof_mask & matter::kDofTy) != 0u ? v.y() : 0.0,
		(dof_mask & matter::kDofTz) != 0u ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_angular_dof(
	math::SimdDVec3 v, uint8_t dof_mask) noexcept {
	return math::SimdDVec3(
		(dof_mask & matter::kDofRx) != 0u ? v.x() : 0.0,
		(dof_mask & matter::kDofRy) != 0u ? v.y() : 0.0,
		(dof_mask & matter::kDofRz) != 0u ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 world_dipole(
	const math::DQuat &rot, const math::SimdVec3 &local_dipole) noexcept {
	return rot.rotate(math::SimdDVec3::from_vec3f(local_dipole));
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 compute_dipole_b_softened(
	const math::SimdDVec3 &m_world,
	const math::SimdDVec3 &r,
	double inv_s3,
	double inv_s5) noexcept {
	const double m_dot_r = math::SimdDVec3::dot(m_world, r);
	const math::SimdDVec3 term_proj = r * (3.0 * m_dot_r * inv_s5);
	const math::SimdDVec3 term_self = m_world * inv_s3;
	return (term_proj - term_self) * EmSolver::kMu0Over4Pi;
}

/// Exact analytic gradient F_a = grad_r(m_a . B_b(r)) with Plummer softening s = sqrt(|r|^2 + eps^2).
/// Guarantees exact antisymmetry F_b = -F_a (Newton's 3rd law) when applied to pair (a, b).
[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 compute_dipole_pair_force(
	const math::SimdDVec3 &m_a,
	const math::SimdDVec3 &m_b,
	const math::SimdDVec3 &r_a_minus_b,
	double eps_sq) noexcept {
	const double s2 = r_a_minus_b.length_sq() + eps_sq;
	const double inv_s = 1.0 / std::sqrt(s2);
	const double inv_s2 = 1.0 / s2;
	const double inv_s5 = (inv_s * inv_s2) * inv_s2;
	const double inv_s7 = inv_s5 * inv_s2;

	const double p_a = math::SimdDVec3::dot(m_a, r_a_minus_b);
	const double p_b = math::SimdDVec3::dot(m_b, r_a_minus_b);
	const double p_ab = math::SimdDVec3::dot(m_a, m_b);

	const math::SimdDVec3 t1 = (m_a * p_b + m_b * p_a + r_a_minus_b * p_ab) * inv_s5;
	const math::SimdDVec3 t2 = r_a_minus_b * (5.0 * p_a * p_b * inv_s7);
	return (t1 - t2) * (3.0 * EmSolver::kMu0Over4Pi);
}

} // namespace

std::size_t EmSolver::find_body_index(BodyHandle body) const noexcept {
	for (std::size_t i = 0u; i < m_bodies.size(); ++i) {
		if (m_bodies[i].body == body) {
			return i;
		}
	}
	return m_bodies.size();
}

bool EmSolver::set_body(const EmBodyDesc &desc) noexcept {
	if (!desc.body.is_valid()) {
		return false;
	}
	if (!std::isfinite(desc.charge_c) ||
	    !desc.magnetic_dipole_local.is_finite() ||
	    !std::isfinite(desc.eddy_conductivity) ||
	    desc.eddy_conductivity < 0.0) {
		return false;
	}
	const std::size_t existing = find_body_index(desc.body);
	if (existing < m_bodies.size()) {
		m_bodies[existing] = desc;
		return true;
	}
	return m_bodies.push_back(desc);
}

bool EmSolver::remove_body(BodyHandle body) noexcept {
	const std::size_t idx = find_body_index(body);
	if (idx >= m_bodies.size()) {
		return false;
	}
	const std::size_t last = m_bodies.size() - 1u;
	if (idx != last) {
		m_bodies[idx] = m_bodies[last];
	}
	m_bodies.pop_back();
	return true;
}

bool EmSolver::add_field_region(const EmFieldRegion &region) noexcept {
	if (!region.center.is_finite() ||
	    !std::isfinite(region.radius_m) ||
	    !region.electric_e.is_finite() ||
	    !region.magnetic_b.is_finite()) {
		return false;
	}
	EmFieldRegion canonical = region;
	canonical.center.canonicalize();
	return m_regions.push_back(canonical);
}

void EmSolver::set_softening(double eps_m) noexcept {
	if (std::isfinite(eps_m) && eps_m > 0.0) {
		m_softening_m = eps_m;
	} else {
		m_softening_m = kDefaultSofteningM;
	}
}

void EmSolver::clear() noexcept {
	m_bodies.clear();
	m_regions.clear();
}

void EmSolver::sample_field(
	const matter::SpacePos &pos,
	BodyHandle ignore_body,
	math::SimdDVec3 &out_e,
	math::SimdDVec3 &out_b,
	const matter::BodyStore *bodies) const noexcept {
	out_e = math::SimdDVec3::zero();
	out_b = math::SimdDVec3::zero();
	if (!pos.is_finite()) {
		return;
	}

	for (std::size_t i = 0u; i < m_regions.size(); ++i) {
		const EmFieldRegion &region = m_regions[i];
		if (!region.active) {
			continue;
		}
		if (region.radius_m > 0.0) {
			const math::SimdDVec3 delta = pos - region.center;
			if (delta.length_sq() > region.radius_m * region.radius_m) {
				continue;
			}
		}
		out_e += region.electric_e;
		out_b += region.magnetic_b;
	}

	if (bodies == nullptr || m_bodies.empty()) {
		return;
	}

	const double eps_sq = m_softening_m * m_softening_m;
	const auto positions = bodies->positions();
	const auto rotations = bodies->rotations();

	for (std::size_t i = 0u; i < m_bodies.size(); ++i) {
		const EmBodyDesc &src = m_bodies[i];
		if (src.body == ignore_body) {
			continue;
		}
		const bool has_charge = (src.charge_c != 0.0);
		const bool has_dipole = (src.magnetic_dipole_local.length_sq() > 0.0f);
		if (!has_charge && !has_dipole) {
			continue;
		}
		const uint32_t slot = bodies->slot_of(src.body);
		if (slot == kInvalidIndex) {
			continue;
		}

		const math::SimdDVec3 r = pos - positions[slot];
		const double s2 = r.length_sq() + eps_sq;
		const double inv_s = 1.0 / std::sqrt(s2);
		const double inv_s2 = 1.0 / s2;
		const double inv_s3 = inv_s * inv_s2;

		if (has_charge) {
			out_e += r * (kCoulombConstant * src.charge_c * inv_s3);
		}
		if (has_dipole) {
			const double inv_s5 = inv_s3 * inv_s2;
			const math::SimdDVec3 m_world = world_dipole(rotations[slot], src.magnetic_dipole_local);
			out_b += compute_dipole_b_softened(m_world, r, inv_s3, inv_s5);
		}
	}
}

void EmSolver::step_and_apply(
	matter::BodyStore &bodies, double dt, bool enable_relativity, double speed_of_light) noexcept {
	if (m_bodies.empty() || dt <= 0.0 || !std::isfinite(dt)) {
		return;
	}
	const bool rel_on = enable_relativity && std::isfinite(speed_of_light) && speed_of_light > 0.0;

	const auto positions = bodies.positions();
	const auto rotations = bodies.rotations();
	auto lin_vels = bodies.linear_velocities();
	auto forces = bodies.forces();
	auto torques = bodies.torques();
	const auto inv_masses = bodies.inv_masses();
	const auto motion_types = bodies.motion_types();
	const auto dof_masks = bodies.dof_masks();

	const uint8_t dynamic_tag = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const double eps_sq = m_softening_m * m_softening_m;

	// Project B onto the axis orthogonal to the free linear DOF plane so v x B stays strictly inside free DOFs.
	auto project_b_for_dof = [](const math::SimdDVec3 &b, uint8_t dof) noexcept -> math::SimdDVec3 {
		const uint8_t lin = dof & matter::kDofTranslationMask;
		if (lin == matter::kDofTranslationMask) return b;
		if (lin == (matter::kDofTx | matter::kDofTy)) return math::SimdDVec3(0.0, 0.0, b.z());
		if (lin == (matter::kDofTy | matter::kDofTz)) return math::SimdDVec3(b.x(), 0.0, 0.0);
		if (lin == (matter::kDofTx | matter::kDofTz)) return math::SimdDVec3(0.0, b.y(), 0.0);
		return math::SimdDVec3::zero();
	};

	// Pass 1: Boris pusher (Newtonian or relativistic, exact |v| preservation in pure B), dipole torque, and eddy braking.
	for (std::size_t i = 0u; i < m_bodies.size(); ++i) {
		const EmBodyDesc &desc = m_bodies[i];
		const uint32_t slot = bodies.slot_of(desc.body);
		if (slot == kInvalidIndex || motion_types[slot] != dynamic_tag) {
			continue;
		}

		const bool has_charge = (desc.charge_c != 0.0);
		const bool has_dipole = (desc.magnetic_dipole_local.length_sq() > 0.0f);
		const bool has_eddy = (desc.eddy_conductivity > 0.0);
		if (!has_charge && !has_dipole && !has_eddy) {
			continue;
		}

		math::SimdDVec3 e_field = math::SimdDVec3::zero();
		math::SimdDVec3 b_field = math::SimdDVec3::zero();
		sample_field(positions[slot], desc.body, e_field, b_field, &bodies);

		const uint8_t dof = dof_masks[slot];
		const double inv_m = static_cast<double>(inv_masses[slot]);
		bool changed = false;

		if (inv_m > 0.0 && (has_charge || has_eddy)) {
			const math::SimdDVec3 v0 = mask_linear_dof(lin_vels[slot], dof);
			math::SimdDVec3 v = v0;

			// 1. Exact energy-conserving Boris pusher for Lorentz q(E + v x B) (relativistic when enabled).
			if (has_charge) {
				const double q_half_dt_inv_m = 0.5 * desc.charge_c * dt * inv_m;
				const math::SimdDVec3 e_half = mask_linear_dof(e_field * q_half_dt_inv_m, dof);
				const math::SimdDVec3 b_eff = project_b_for_dof(b_field, dof);
				if (rel_on) {
					const math::SimdDVec3 u0 = matter::relativity::velocity_to_proper_momentum(v, 1.0, speed_of_light);
					const math::SimdDVec3 u_minus = u0 + e_half;
					const double gamma_m = std::sqrt(1.0 + u_minus.length_sq() / (speed_of_light * speed_of_light));
					const math::SimdDVec3 t = b_eff * (q_half_dt_inv_m / gamma_m);
					const math::SimdDVec3 s = t * (2.0 / (1.0 + t.length_sq()));
					const math::SimdDVec3 u_prime = u_minus + math::SimdDVec3::cross(u_minus, t);
					const math::SimdDVec3 u_plus = u_minus + math::SimdDVec3::cross(u_prime, s);
					v = mask_linear_dof(matter::relativity::proper_momentum_to_velocity(u_plus + e_half, 1.0, speed_of_light), dof);
				} else {
					const math::SimdDVec3 t = b_eff * q_half_dt_inv_m;
					const math::SimdDVec3 s = t * (2.0 / (1.0 + t.length_sq()));
					const math::SimdDVec3 v_minus = v + e_half;
					const math::SimdDVec3 v_prime = v_minus + math::SimdDVec3::cross(v_minus, t);
					const math::SimdDVec3 v_plus = v_minus + math::SimdDVec3::cross(v_prime, s);
					v = mask_linear_dof(v_plus + e_half, dof);
				}
			}

			// 2. Strictly dissipative passive eddy-current braking perpendicular to B.
			if (has_eddy && v.length_sq() > 0.0) {
				const double b_sq = b_field.length_sq();
				if (b_sq > 0.0) {
					const math::SimdDVec3 b_hat = b_field / std::sqrt(b_sq);
					const math::SimdDVec3 v_par = b_hat * math::SimdDVec3::dot(v, b_hat);
					const math::SimdDVec3 v_perp = v - v_par;
					const double decay = std::exp(-desc.eddy_conductivity * b_sq * inv_m * dt);
					v = mask_linear_dof(v_par + v_perp * decay, dof);
				}
			}

			if (v.is_finite() && (v - v0).length_sq() > 1.0e-24) {
				lin_vels[slot] = v;
				changed = true;
			}
		}

		// 3. Magnetic dipole torque tau = m_world x B.
		if (has_dipole && (dof & matter::kDofRotationMask) != 0u) {
			const math::SimdDVec3 m_world = world_dipole(rotations[slot], desc.magnetic_dipole_local);
			const math::SimdDVec3 tau = mask_angular_dof(math::SimdDVec3::cross(m_world, b_field), dof);
			if (tau.is_finite() && tau.length_sq() > 1.0e-24) {
				torques[slot] += tau;
				changed = true;
			}
		}
		if (changed) {
			(void)bodies.activate(desc.body);
		}
	}

	// Pass 2: Equal-and-opposite dipole-dipole pair forces (exact Newton's 3rd Law, wakes sleeping recipients).
	for (std::size_t i = 0u; i < m_bodies.size(); ++i) {
		const EmBodyDesc &a = m_bodies[i];
		if (a.magnetic_dipole_local.length_sq() <= 0.0f) {
			continue;
		}
		const uint32_t slot_a = bodies.slot_of(a.body);
		if (slot_a == kInvalidIndex) {
			continue;
		}
		const bool dyn_a = (motion_types[slot_a] == dynamic_tag) && (inv_masses[slot_a] > 0.0f);
		const math::SimdDVec3 m_a = world_dipole(rotations[slot_a], a.magnetic_dipole_local);
		const matter::SpacePos pos_a = positions[slot_a];

		for (std::size_t j = i + 1u; j < m_bodies.size(); ++j) {
			const EmBodyDesc &b = m_bodies[j];
			if (b.magnetic_dipole_local.length_sq() <= 0.0f) {
				continue;
			}
			const uint32_t slot_b = bodies.slot_of(b.body);
			if (slot_b == kInvalidIndex) {
				continue;
			}
			const bool dyn_b = (motion_types[slot_b] == dynamic_tag) && (inv_masses[slot_b] > 0.0f);
			if (!dyn_a && !dyn_b) {
				continue;
			}

			const math::SimdDVec3 m_b = world_dipole(rotations[slot_b], b.magnetic_dipole_local);
			const math::SimdDVec3 r_ab = pos_a - positions[slot_b];
			const math::SimdDVec3 f_on_a = compute_dipole_pair_force(m_a, m_b, r_ab, eps_sq);
			if (!f_on_a.is_finite() || f_on_a.length_sq() <= 1.0e-24) {
				continue;
			}

			if (dyn_a) {
				forces[slot_a] += mask_linear_dof(f_on_a, dof_masks[slot_a]);
				(void)bodies.activate(a.body);
			}
			if (dyn_b) {
				forces[slot_b] -= mask_linear_dof(f_on_a, dof_masks[slot_b]);
				(void)bodies.activate(b.body);
			}
		}
	}
}

} // namespace boil::fields

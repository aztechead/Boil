// Boil Physics Engine — Layer 5A Special-Relativistic 4-Momentum Collision Solver
// SPDX-License-Identifier: MIT

#include "L5_domains/rigid/relativistic_contact.hpp"

#include <algorithm>
#include <cmath>

namespace boil::rigid {

namespace {

struct BoostFrame {
	math::SimdDVec3 beta = math::SimdDVec3::zero();
	double gamma = 1.0;
	double alpha = 0.5; ///< Smooth (gamma - 1) / beta^2 = gamma^2 / (gamma + 1), finite as beta -> 0.
};

[[nodiscard]] BoostFrame make_boost_frame(const math::SimdDVec3 &vel, double c) noexcept {
	BoostFrame frame{};
	math::SimdDVec3 beta = vel / c;
	double beta_sq = beta.length_sq();
	if (!beta.is_finite()) {
		return frame;
	}
	if (beta_sq > matter::relativity::kMaxBetaSq) {
		if (!std::isfinite(beta_sq)) {
			const math::SimdDVec3 ab = beta.abs();
			beta = beta / std::max(ab.x(), std::max(ab.y(), ab.z()));
			beta_sq = beta.length_sq();
		}
		beta = beta * std::sqrt(matter::relativity::kMaxBetaSq / beta_sq);
		beta_sq = matter::relativity::kMaxBetaSq;
	}
	frame.beta = beta;
	if (beta_sq > 0.0) {
		frame.gamma = 1.0 / std::sqrt(1.0 - beta_sq);
		frame.alpha = (frame.gamma * frame.gamma) / (frame.gamma + 1.0);
	}
	return frame;
}

/// Lorentz-boosts 3-momentum p of (mass, ke) into frame `beta_dir * c` (pass `-beta` for inverse).
/// Decomposes E/c = m*c + K/c so m*c multiplies u = beta*c directly, avoiding low-speed cancellation.
[[nodiscard]] math::SimdDVec3 boost_momentum(
	double mass, double ke, const math::SimdDVec3 &p,
	const BoostFrame &frame, const math::SimdDVec3 &beta_dir, double c) noexcept
{
	const double beta_dot_p = math::SimdDVec3::dot(beta_dir, p);
	const math::SimdDVec3 u = beta_dir * c;
	return p + beta_dir * (frame.alpha * beta_dot_p - frame.gamma * (ke / c)) - u * (frame.gamma * mass);
}

[[nodiscard]] double total_energy(double mass, double ke, double c) noexcept {
	return (mass * c) * c + ke;
}

[[nodiscard]] RelativisticCollisionResult resolve_dynamic_pair(
	const math::SimdDVec3 &vel_a, double mass_a,
	const math::SimdDVec3 &vel_b, double mass_b,
	const math::SimdDVec3 &n, double e, double c) noexcept
{
	RelativisticCollisionResult result{};
	result.new_vel_a = vel_a;
	result.new_vel_b = vel_b;

	const math::SimdDVec3 p_a = matter::relativity::velocity_to_proper_momentum(vel_a, mass_a, c);
	const math::SimdDVec3 p_b = matter::relativity::velocity_to_proper_momentum(vel_b, mass_b, c);
	const double ke_a = matter::relativity::relativistic_kinetic_energy(p_a, mass_a, c);
	const double ke_b = matter::relativity::relativistic_kinetic_energy(p_b, mass_b, c);
	const double eff_mass = (mass_a + mass_b) + ((ke_a + ke_b) / c) / c;
	if (!std::isfinite(eff_mass) || eff_mass <= 0.0) {
		return result;
	}

	const BoostFrame com = make_boost_frame((p_a + p_b) / eff_mass, c);
	const math::SimdDVec3 p_a_star = boost_momentum(mass_a, ke_a, p_a, com, com.beta, c);
	const math::SimdDVec3 p_b_star = boost_momentum(mass_b, ke_b, p_b, com, com.beta, c);
	const math::SimdDVec3 p_cm = (p_a_star - p_b_star) * 0.5;
	const double p_n_star = math::SimdDVec3::dot(p_cm, n);
	if (!std::isfinite(p_n_star) || p_n_star <= 0.0) {
		return result;
	}

	// Reflect normal component in COM frame (p_b*' = -p_a*'); recompute exact on-shell energies.
	const math::SimdDVec3 p_a_star_post = p_cm + n * (-(1.0 + e) * p_n_star);
	const math::SimdDVec3 p_b_star_post = -p_a_star_post;
	const double ke_a_star_post = matter::relativity::relativistic_kinetic_energy(p_a_star_post, mass_a, c);
	const double ke_b_star_post = matter::relativity::relativistic_kinetic_energy(p_b_star_post, mass_b, c);

	// Choose exact lab-frame momentum-conserving inverse boost (-beta_out):
	// p_a' + p_b' = gamma_out * beta_out * (E_out* / c) == P_tot for ALL e in [0, 1]
	// (reduces identically to -com.beta when e == 1, strictly satisfies E_after <= E_before and |v| < c).
	const math::SimdDVec3 p_tot = p_a + p_b;
	const double e_out_star = total_energy(mass_a, ke_a_star_post, c) + total_energy(mass_b, ke_b_star_post, c);
	const double p_tot_len = p_tot.length();
	BoostFrame out_frame = com;
	if (e_out_star > 0.0 && p_tot_len > 1.0e-15) {
		const double u = (p_tot_len * c) / e_out_star;
		const double inv_gamma = 1.0 / std::sqrt(1.0 + u * u);
		const double beta_mag = std::min(u * inv_gamma, std::sqrt(matter::relativity::kMaxBetaSq));
		out_frame = make_boost_frame((p_tot / p_tot_len) * (beta_mag * c), c);
	}
	const math::SimdDVec3 neg_beta = -out_frame.beta;
	const math::SimdDVec3 p_a_post = boost_momentum(mass_a, ke_a_star_post, p_a_star_post, out_frame, neg_beta, c);
	const math::SimdDVec3 p_b_post = boost_momentum(mass_b, ke_b_star_post, p_b_star_post, out_frame, neg_beta, c);
	if (!p_a_post.is_finite() || !p_b_post.is_finite()) {
		return result;
	}

	result.resolved = true;
	result.new_vel_a = matter::relativity::proper_momentum_to_velocity(p_a_post, mass_a, c);
	result.new_vel_b = matter::relativity::proper_momentum_to_velocity(p_b_post, mass_b, c);
	result.impulse_on_b = p_b_post - p_b;
	result.energy_before_j = total_energy(mass_a, ke_a, c) + total_energy(mass_b, ke_b, c);
	result.energy_after_j =
		total_energy(mass_a, matter::relativity::relativistic_kinetic_energy(p_a_post, mass_a, c), c) +
		total_energy(mass_b, matter::relativity::relativistic_kinetic_energy(p_b_post, mass_b, c), c);
	return result;
}

[[nodiscard]] RelativisticCollisionResult resolve_dynamic_vs_kinematic(
	const math::SimdDVec3 &vel_dyn, double mass_dyn, const math::SimdDVec3 &vel_kin,
	const math::SimdDVec3 &n_dyn_to_kin, double e, double c) noexcept
{
	RelativisticCollisionResult result{};
	result.new_vel_a = vel_dyn;
	result.new_vel_b = vel_kin;

	const math::SimdDVec3 p_d = matter::relativity::velocity_to_proper_momentum(vel_dyn, mass_dyn, c);
	const double ke_d = matter::relativity::relativistic_kinetic_energy(p_d, mass_dyn, c);
	const BoostFrame kin_frame = make_boost_frame(vel_kin, c);
	const math::SimdDVec3 p_d_star = boost_momentum(mass_dyn, ke_d, p_d, kin_frame, kin_frame.beta, c);
	const double p_n_star = math::SimdDVec3::dot(p_d_star, n_dyn_to_kin);
	if (!std::isfinite(p_n_star) || p_n_star <= 0.0) {
		return result;
	}

	const math::SimdDVec3 p_d_star_post = p_d_star + n_dyn_to_kin * (-(1.0 + e) * p_n_star);
	const double ke_d_star_post = matter::relativity::relativistic_kinetic_energy(p_d_star_post, mass_dyn, c);
	const math::SimdDVec3 p_d_post = boost_momentum(mass_dyn, ke_d_star_post, p_d_star_post, kin_frame, -kin_frame.beta, c);
	if (!p_d_post.is_finite()) {
		return result;
	}

	result.resolved = true;
	result.new_vel_a = matter::relativity::proper_momentum_to_velocity(p_d_post, mass_dyn, c);
	result.new_vel_b = vel_kin;
	result.impulse_on_b = -(p_d_post - p_d);
	result.energy_before_j = total_energy(mass_dyn, ke_d, c);
	result.energy_after_j = total_energy(mass_dyn, matter::relativity::relativistic_kinetic_energy(p_d_post, mass_dyn, c), c);
	return result;
}

} // namespace

RelativisticCollisionResult resolve_relativistic_pair_collision(
	const math::SimdDVec3 &vel_a, double mass_a, bool dynamic_a,
	const math::SimdDVec3 &vel_b, double mass_b, bool dynamic_b,
	const math::SimdDVec3 &normal_ab, double restitution, double speed_of_light) noexcept
{
	RelativisticCollisionResult result{};
	result.new_vel_a = vel_a;
	result.new_vel_b = vel_b;

	if ((!dynamic_a && !dynamic_b) || !std::isfinite(speed_of_light) || speed_of_light <= 0.0 ||
		!vel_a.is_finite() || !vel_b.is_finite() || !normal_ab.is_finite() ||
		(dynamic_a && (!std::isfinite(mass_a) || mass_a <= 0.0)) ||
		(dynamic_b && (!std::isfinite(mass_b) || mass_b <= 0.0))) {
		return result;
	}

	const double n_len_sq = normal_ab.length_sq();
	if (!std::isfinite(n_len_sq) || n_len_sq <= 1.0e-24) {
		return result;
	}
	const math::SimdDVec3 n = normal_ab / std::sqrt(n_len_sq);
	// Boil convention: normal_ab points A -> B, so approaching means dot(vel_b - vel_a, n) < 0.
	if (math::SimdDVec3::dot(vel_b - vel_a, n) >= 0.0) {
		return result;
	}

	const double e = std::isfinite(restitution) ? std::clamp(restitution, 0.0, 1.0) : 0.0;
	if (dynamic_a && dynamic_b) {
		return resolve_dynamic_pair(vel_a, mass_a, vel_b, mass_b, n, e, speed_of_light);
	}
	if (dynamic_a) {
		return resolve_dynamic_vs_kinematic(vel_a, mass_a, vel_b, n, e, speed_of_light);
	}
	RelativisticCollisionResult swapped = resolve_dynamic_vs_kinematic(vel_b, mass_b, vel_a, -n, e, speed_of_light);
	if (!swapped.resolved) {
		return result;
	}
	return RelativisticCollisionResult{
		true, swapped.new_vel_b, swapped.new_vel_a, -swapped.impulse_on_b,
		swapped.energy_before_j, swapped.energy_after_j};
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_lin_dof_f64(const math::SimdDVec3 &v, uint8_t dof) noexcept {
	return math::SimdDVec3(
		(dof & matter::kDofTx) ? v.x() : 0.0,
		(dof & matter::kDofTy) ? v.y() : 0.0,
		(dof & matter::kDofTz) ? v.z() : 0.0);
}

[[nodiscard]] bool can_rel_dyn(uint8_t dof, const math::SimdDVec3 &n) noexcept {
	const uint8_t lin = dof & matter::kDofTranslationMask;
	if (lin == matter::kDofTranslationMask) {
		return true;
	}
	if (lin == 0u) {
		return false;
	}
	const double free_sq = mask_lin_dof_f64(n, lin).length_sq();
	const double locked_sq = std::max(0.0, n.length_sq() - free_sq);
	return free_sq > 1.0e-12 && locked_sq <= 1.0e-10;
}

uint32_t solve_relativistic_manifolds(
	std::span<const spatial::ContactManifold> manifolds,
	matter::BodyStore &bodies, double speed_of_light) noexcept
{
	if (!std::isfinite(speed_of_light) || speed_of_light <= 0.0 || manifolds.empty()) {
		return 0u;
	}

	const uint32_t body_count = static_cast<uint32_t>(bodies.size());
	const std::span<const uint8_t> motion_types = bodies.motion_types();
	const std::span<const float> inv_masses = bodies.inv_masses();
	const std::span<const uint8_t> dof_masks = bodies.dof_masks();
	const std::span<const uint8_t> sensors = bodies.is_sensor_flags();
	const std::span<math::SimdDVec3> lin_vels = bodies.linear_velocities();
	const uint8_t dynamic_type = static_cast<uint8_t>(matter::MotionType::Dynamic);

	uint32_t resolved_count = 0u;
	for (const spatial::ContactManifold &m : manifolds) {
		if (m.point_count == 0u || m.slot_a >= body_count || m.slot_b >= body_count || m.slot_a == m.slot_b) {
			continue;
		}
		if (sensors[m.slot_a] != 0u || sensors[m.slot_b] != 0u) {
			continue;
		}

		const math::SimdDVec3 n = math::SimdDVec3::from_vec3f(m.normal).normalized_or(math::SimdDVec3::unit_y());
		const float inv_ma = inv_masses[m.slot_a], inv_mb = inv_masses[m.slot_b];
		const bool dyn_a = (motion_types[m.slot_a] == dynamic_type) && (inv_ma > 0.0f) &&
			can_rel_dyn(dof_masks[m.slot_a], n);
		const bool dyn_b = (motion_types[m.slot_b] == dynamic_type) && (inv_mb > 0.0f) &&
			can_rel_dyn(dof_masks[m.slot_b], n);
		if (!dyn_a && !dyn_b) {
			continue;
		}
		const RelativisticCollisionResult res = resolve_relativistic_pair_collision(
			lin_vels[m.slot_a], dyn_a ? (1.0 / static_cast<double>(inv_ma)) : 0.0, dyn_a,
			lin_vels[m.slot_b], dyn_b ? (1.0 / static_cast<double>(inv_mb)) : 0.0, dyn_b,
			n, static_cast<double>(m.restitution), speed_of_light);
		if (!res.resolved) {
			continue;
		}
		if (dyn_a) { lin_vels[m.slot_a] = mask_lin_dof_f64(res.new_vel_a, dof_masks[m.slot_a]); }
		if (dyn_b) { lin_vels[m.slot_b] = mask_lin_dof_f64(res.new_vel_b, dof_masks[m.slot_b]); }
		++resolved_count;
	}
	return resolved_count;
}

} // namespace boil::rigid

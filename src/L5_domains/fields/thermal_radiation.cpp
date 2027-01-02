// Boil Physics Engine — Layer 5 Multi-Body Thermal Conduction, Skid Heating & Solar Radiation Implementation
// SPDX-License-Identifier: MIT

#include "L5_domains/fields/thermal_radiation.hpp"

#include "L1_substrate/math_mat_quat.hpp"

#include <boil/units.hpp>

#include <algorithm>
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

[[nodiscard]] BOIL_FORCE_INLINE double clamp01(double v) noexcept {
	return std::clamp(v, 0.0, 1.0);
}

template <typename Vec, typename Pred>
void swap_remove_if(Vec &vec, Pred &&pred) noexcept {
	for (std::size_t i = vec.size(); i > 0u; ) {
		--i;
		if (pred(vec[i])) {
			const std::size_t last = vec.size() - 1u;
			if (i != last) {
				vec[i] = vec[last];
			}
			vec.pop_back();
		}
	}
}

void sync_entry_from_ablation(
	ThermalBodyDesc &entry,
	const matter::BodyStore &bodies,
	uint32_t slot) noexcept {
	if (slot == kInvalidIndex) {
		return;
	}
	const auto enabled = bodies.thermal_enabled_flags();
	const auto temps = bodies.surface_temps_k();
	if (slot < enabled.size() && enabled[slot] != 0u &&
	    slot < temps.size() && std::isfinite(temps[slot])) {
		entry.temperature_k = std::max(
			ThermalRadiationSolver::kCmbTempK,
			static_cast<double>(temps[slot]));
	}
}

void conduct_two_nodes(
	ThermalBodyDesc &a,
	ThermalBodyDesc &b,
	double conductance_w_k,
	double dt) noexcept {
	if (conductance_w_k <= 0.0 || !std::isfinite(conductance_w_k)) {
		return;
	}
	const double c_a = a.heat_capacity_j_k;
	const double c_b = b.heat_capacity_j_k;
	const double c_red = 1.0 / (1.0 / c_a + 1.0 / c_b);
	const double decay_frac = -std::expm1(-(conductance_w_k / c_red) * dt);
	const double q_transfer = c_red * decay_frac * (a.temperature_k - b.temperature_k);
	if (!std::isfinite(q_transfer)) {
		return;
	}
	a.temperature_k = std::max(ThermalRadiationSolver::kCmbTempK, a.temperature_k - q_transfer / c_a);
	b.temperature_k = std::max(ThermalRadiationSolver::kCmbTempK, b.temperature_k + q_transfer / c_b);
}

void apply_skid_heat(
	ThermalBodyDesc &entry,
	double frac,
	double dissipated_energy_j,
	matter::BodyStore *bodies) noexcept {
	if (frac <= 0.0 || !std::isfinite(frac)) {
		return;
	}
	const uint32_t slot = (bodies != nullptr) ? bodies->slot_of(entry.body) : kInvalidIndex;
	if (bodies != nullptr) {
		sync_entry_from_ablation(entry, *bodies, slot);
	}
	const double delta_t = (frac * dissipated_energy_j) / entry.heat_capacity_j_k;
	if (!std::isfinite(delta_t)) {
		return;
	}
	entry.temperature_k = std::max(ThermalRadiationSolver::kCmbTempK, entry.temperature_k + delta_t);
	if (bodies != nullptr && slot != kInvalidIndex) {
		bodies->surface_temps_k()[slot] = static_cast<float>(entry.temperature_k);
	}
}

/// Solves backward-Euler Stefan-Boltzmann step:
///   T_next - T0 - (dt / C) * (Q_abs - k_rad * (T_next^4 - T_cmb^4)) = 0
/// using bracketed Newton iteration guaranteed to stay >= T_cmb for any positive dt, Q_abs, k_rad.
[[nodiscard]] double solve_radiative_step(
	double t0,
	double dt_over_c,
	double q_abs,
	double k_rad) noexcept {
	constexpr double kTcmb = ThermalRadiationSolver::kCmbTempK;
	const double t_start = std::max(t0, kTcmb);
	if (k_rad <= 0.0) {
		return std::max(kTcmb, t_start + dt_over_c * q_abs);
	}

	const double t_cmb4 = kTcmb * kTcmb * kTcmb * kTcmb;
	const double t_eq = std::pow(t_cmb4 + std::max(0.0, q_abs) / k_rad, 0.25);
	double lo = std::min(t_start, t_eq);
	double hi = std::max(t_start, t_eq);
	if (hi - lo <= 1.0e-15 * std::max(1.0, hi)) {
		return std::max(kTcmb, t_eq);
	}

	const double c_const = t_start + dt_over_c * (q_abs + k_rad * t_cmb4);
	const double alpha = dt_over_c * k_rad;
	double t = std::clamp(t_start, lo, hi);

	for (int iter = 0; iter < 32; ++iter) {
		const double t2 = t * t;
		const double t3 = t2 * t;
		const double f = t + alpha * t3 * t - c_const;
		if (f < 0.0) {
			lo = t;
		} else if (f > 0.0) {
			hi = t;
		} else {
			return std::max(kTcmb, t);
		}
		if (hi - lo <= 1.0e-13 * std::max(1.0, t)) {
			break;
		}

		const double df = 1.0 + 4.0 * alpha * t3;
		double t_next = t - f / df;
		if (!std::isfinite(t_next) || t_next <= lo || t_next >= hi) {
			t_next = 0.5 * (lo + hi);
		}
		if (std::abs(t_next - t) <= 1.0e-13 * std::max(1.0, t_next)) {
			t = t_next;
			break;
		}
		t = t_next;
	}
	return std::max(kTcmb, t);
}

} // namespace

std::size_t ThermalRadiationSolver::find_body_index(BodyHandle body) const noexcept {
	for (std::size_t i = 0u; i < m_bodies.size(); ++i) {
		if (m_bodies[i].body == body) {
			return i;
		}
	}
	return m_bodies.size();
}

bool ThermalRadiationSolver::has_body(BodyHandle body) const noexcept {
	return find_body_index(body) < m_bodies.size();
}

bool ThermalRadiationSolver::set_body(const ThermalBodyDesc &desc) noexcept {
	if (!desc.body.is_valid()) {
		return false;
	}
	if (!std::isfinite(desc.heat_capacity_j_k) || desc.heat_capacity_j_k <= 0.0 ||
	    !std::isfinite(desc.emissivity) ||
	    !std::isfinite(desc.absorptivity) ||
	    !std::isfinite(desc.reflectivity) ||
	    !std::isfinite(desc.radiative_area_m2) || desc.radiative_area_m2 < 0.0 ||
	    !std::isfinite(desc.sail_area_m2) || desc.sail_area_m2 < 0.0 ||
	    !desc.sail_normal_local.is_finite() ||
	    !std::isfinite(desc.conductivity_w_k) || desc.conductivity_w_k < 0.0 ||
	    !std::isfinite(desc.temperature_k) ||
	    !std::isfinite(desc.skid_heating_fraction)) {
		return false;
	}

	ThermalBodyDesc clean = desc;
	clean.emissivity = clamp01(clean.emissivity);
	clean.absorptivity = clamp01(clean.absorptivity);
	clean.reflectivity = clamp01(clean.reflectivity);
	if (clean.absorptivity + clean.reflectivity > 1.0) {
		clean.absorptivity = std::max(0.0, 1.0 - clean.reflectivity);
	}
	clean.skid_heating_fraction = clamp01(clean.skid_heating_fraction);
	clean.temperature_k = std::max(clean.temperature_k, kCmbTempK);
	clean.sail_normal_local = clean.sail_normal_local.normalized_or(math::SimdVec3::unit_y());

	const std::size_t existing = find_body_index(clean.body);
	if (existing < m_bodies.size()) {
		m_bodies[existing] = clean;
		return true;
	}
	return m_bodies.push_back(clean);
}

bool ThermalRadiationSolver::remove_body(BodyHandle body) noexcept {
	if (!body.is_valid()) {
		return false;
	}
	swap_remove_if(m_links, [&](const ThermalLinkDesc &link) noexcept {
		return link.body_a == body || link.body_b == body;
	});
	swap_remove_if(m_occluders, [&](const EclipseOccluderDesc &occ) noexcept {
		return occ.owner_body == body;
	});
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

double ThermalRadiationSolver::get_temperature(BodyHandle body) const noexcept {
	const std::size_t idx = find_body_index(body);
	if (idx >= m_bodies.size()) {
		return 0.0;
	}
	return m_bodies[idx].temperature_k;
}

bool ThermalRadiationSolver::add_star(const RadiationStarDesc &star) noexcept {
	if (!star.position.is_finite() ||
	    !std::isfinite(star.luminosity_w) || star.luminosity_w < 0.0 ||
	    !star.direction_unit.is_finite() ||
	    !std::isfinite(star.directional_irradiance_w_m2) || star.directional_irradiance_w_m2 < 0.0) {
		return false;
	}
	RadiationStarDesc clean = star;
	clean.position.canonicalize();
	clean.direction_unit = clean.direction_unit.normalized_or(math::SimdDVec3::unit_x());
	return m_stars.push_back(clean);
}

bool ThermalRadiationSolver::add_occluder(const EclipseOccluderDesc &occluder) noexcept {
	if (!occluder.center.is_finite() ||
	    !std::isfinite(occluder.radius_m) || occluder.radius_m < 0.0) {
		return false;
	}
	EclipseOccluderDesc clean = occluder;
	clean.center.canonicalize();
	return m_occluders.push_back(clean);
}

bool ThermalRadiationSolver::add_thermal_link(const ThermalLinkDesc &link) noexcept {
	if (!link.body_a.is_valid() || !link.body_b.is_valid() || link.body_a == link.body_b ||
	    !std::isfinite(link.conductance_w_k) || link.conductance_w_k < 0.0) {
		return false;
	}
	return m_links.push_back(link);
}

void ThermalRadiationSolver::clear() noexcept {
	m_bodies.clear();
	m_stars.clear();
	m_occluders.clear();
	m_links.clear();
}

void ThermalRadiationSolver::record_frictional_heat(
	BodyHandle body,
	double dissipated_energy_j,
	matter::BodyStore *bodies) noexcept {
	if (!body.is_valid() || !std::isfinite(dissipated_energy_j) || dissipated_energy_j <= 0.0) {
		return;
	}
	const std::size_t idx = find_body_index(body);
	if (idx >= m_bodies.size()) {
		return;
	}
	apply_skid_heat(m_bodies[idx], m_bodies[idx].skid_heating_fraction, dissipated_energy_j, bodies);
}

void ThermalRadiationSolver::record_frictional_heat_pair(
	BodyHandle a,
	BodyHandle b,
	double dissipated_energy_j,
	matter::BodyStore *bodies) noexcept {
	if (!std::isfinite(dissipated_energy_j) || dissipated_energy_j <= 0.0) {
		return;
	}
	const std::size_t idx_a = a.is_valid() ? find_body_index(a) : m_bodies.size();
	const std::size_t idx_b = (b.is_valid() && b != a) ? find_body_index(b) : m_bodies.size();
	const bool has_a = (idx_a < m_bodies.size());
	const bool has_b = (idx_b < m_bodies.size());
	if (!has_a && !has_b) {
		return;
	}
	double frac_a = has_a ? m_bodies[idx_a].skid_heating_fraction : 0.0;
	double frac_b = has_b ? m_bodies[idx_b].skid_heating_fraction : 0.0;
	if (has_a && has_b) {
		const double sum = frac_a + frac_b;
		if (sum > 1.0) {
			const double inv_sum = 1.0 / sum;
			frac_a *= inv_sum;
			frac_b *= inv_sum;
		}
	}
	if (has_a) {
		apply_skid_heat(m_bodies[idx_a], frac_a, dissipated_energy_j, bodies);
	}
	if (has_b) {
		apply_skid_heat(m_bodies[idx_b], frac_b, dissipated_energy_j, bodies);
	}
}

void ThermalRadiationSolver::conduct_contact_pair(
	BodyHandle a,
	BodyHandle b,
	double dt,
	matter::BodyStore *bodies) noexcept {
	if (!a.is_valid() || !b.is_valid() || a == b || dt <= 0.0 || !std::isfinite(dt)) {
		return;
	}
	const std::size_t idx_a = find_body_index(a);
	const std::size_t idx_b = find_body_index(b);
	if (idx_a >= m_bodies.size() || idx_b >= m_bodies.size() || idx_a == idx_b) {
		return;
	}
	ThermalBodyDesc &ba = m_bodies[idx_a];
	ThermalBodyDesc &bb = m_bodies[idx_b];
	if (ba.conductivity_w_k <= 0.0 || bb.conductivity_w_k <= 0.0) {
		return;
	}
	const double g = 2.0 / (1.0 / ba.conductivity_w_k + 1.0 / bb.conductivity_w_k);
	uint32_t slot_a = kInvalidIndex;
	uint32_t slot_b = kInvalidIndex;
	if (bodies != nullptr) {
		slot_a = bodies->slot_of(a);
		slot_b = bodies->slot_of(b);
		sync_entry_from_ablation(ba, *bodies, slot_a);
		sync_entry_from_ablation(bb, *bodies, slot_b);
	}
	conduct_two_nodes(ba, bb, g, dt);
	if (bodies != nullptr) {
		auto temps = bodies->surface_temps_k();
		if (slot_a != kInvalidIndex && slot_a < temps.size()) {
			temps[slot_a] = static_cast<float>(ba.temperature_k);
		}
		if (slot_b != kInvalidIndex && slot_b < temps.size()) {
			temps[slot_b] = static_cast<float>(bb.temperature_k);
		}
	}
}

void ThermalRadiationSolver::sync_owned_occluders(const matter::BodyStore &bodies) noexcept {
	if (m_occluders.empty()) {
		return;
	}
	const auto positions = bodies.positions();
	for (std::size_t i = m_occluders.size(); i > 0u; ) {
		--i;
		EclipseOccluderDesc &occ = m_occluders[i];
		if (!occ.owner_body.is_valid()) {
			continue;
		}
		const uint32_t slot = bodies.is_alive(occ.owner_body) ? bodies.slot_of(occ.owner_body) : kInvalidIndex;
		if (slot == kInvalidIndex || slot >= positions.size()) {
			const std::size_t last = m_occluders.size() - 1u;
			if (i != last) {
				m_occluders[i] = m_occluders[last];
			}
			m_occluders.pop_back();
			continue;
		}
		occ.center = positions[slot];
		occ.center.canonicalize();
	}
}

bool ThermalRadiationSolver::is_in_eclipse_impl(
	const matter::SpacePos &pos,
	const RadiationStarDesc &star,
	BodyHandle ignore_owner,
	const matter::BodyStore *bodies) const noexcept {
	if (m_occluders.empty() || !pos.is_finite()) {
		return false;
	}

	math::SimdDVec3 dir_to_star = math::SimdDVec3::zero();
	double star_dist = 0.0;
	if (star.is_directional) {
		dir_to_star = -star.direction_unit.normalized_or(math::SimdDVec3::unit_x());
	} else {
		const math::SimdDVec3 to_star = star.position - pos;
		const double dist_sq = to_star.length_sq();
		if (dist_sq <= 1.0e-18) {
			return false;
		}
		star_dist = std::sqrt(dist_sq);
		dir_to_star = to_star / star_dist;
	}

	const auto positions = (bodies != nullptr) ? bodies->positions() : std::span<const matter::SpacePos>{};
	for (std::size_t i = 0u; i < m_occluders.size(); ++i) {
		const EclipseOccluderDesc &occ = m_occluders[i];
		if (occ.radius_m <= 0.0 || (ignore_owner.is_valid() && occ.owner_body == ignore_owner)) {
			continue;
		}
		matter::SpacePos occ_center = occ.center;
		if (bodies != nullptr && occ.owner_body.is_valid()) {
			const uint32_t slot = bodies->is_alive(occ.owner_body) ? bodies->slot_of(occ.owner_body) : kInvalidIndex;
			if (slot == kInvalidIndex || slot >= positions.size()) {
				continue;
			}
			occ_center = positions[slot];
		}
		const math::SimdDVec3 oc = occ_center - pos;
		const double t_ca = math::SimdDVec3::dot(oc, dir_to_star);
		if (t_ca <= 0.0) {
			continue;
		}
		const math::SimdDVec3 d_perp = oc - dir_to_star * t_ca;
		const double d_perp_sq = d_perp.length_sq();
		const double r_sq = occ.radius_m * occ.radius_m;
		if (d_perp_sq > r_sq) {
			continue;
		}
		if (star.is_directional) {
			return true;
		}
		const double thc = std::sqrt(r_sq - d_perp_sq);
		if (t_ca - thc < star_dist) {
			return true;
		}
	}
	return false;
}

bool ThermalRadiationSolver::is_in_eclipse(
	const matter::SpacePos &pos,
	const RadiationStarDesc &star,
	const matter::BodyStore *bodies) const noexcept {
	return is_in_eclipse_impl(pos, star, BodyHandle::invalid(), bodies);
}

void ThermalRadiationSolver::step_and_apply(matter::BodyStore &bodies, double dt) noexcept {
	if (m_bodies.empty() || dt <= 0.0 || !std::isfinite(dt)) {
		return;
	}

	sync_owned_occluders(bodies);

	// Sync ablation-enabled surface temperatures first so stagnation heating composes with conduction & radiation.
	for (std::size_t i = 0u; i < m_bodies.size(); ++i) {
		ThermalBodyDesc &entry = m_bodies[i];
		sync_entry_from_ablation(entry, bodies, bodies.slot_of(entry.body));
	}

	// 1. Exact analytical two-node exponential thermal conduction across explicit links.
	for (std::size_t i = 0u; i < m_links.size(); ++i) {
		const ThermalLinkDesc &link = m_links[i];
		if (link.conductance_w_k <= 0.0) {
			continue;
		}
		const std::size_t idx_a = find_body_index(link.body_a);
		const std::size_t idx_b = find_body_index(link.body_b);
		if (idx_a >= m_bodies.size() || idx_b >= m_bodies.size() || idx_a == idx_b) {
			continue;
		}
		conduct_two_nodes(m_bodies[idx_a], m_bodies[idx_b], link.conductance_w_k, dt);
	}

	const auto positions = bodies.positions();
	const auto rotations = bodies.rotations();
	auto forces = bodies.forces();
	const auto inv_masses = bodies.inv_masses();
	const auto motion_types = bodies.motion_types();
	const auto active_flags = bodies.active_flags();
	const auto dof_masks = bodies.dof_masks();
	auto surface_temps = bodies.surface_temps_k();

	const uint8_t dynamic_tag = static_cast<uint8_t>(matter::MotionType::Dynamic);
	const double inv_c = 1.0 / units::kSpeedOfLight;
	const double inv_four_pi = 1.0 / (4.0 * units::kPi);

	// 2. Solar irradiance heating, blackbody cooling, radiation pressure thrust, and surface temp sync.
	for (std::size_t i = 0u; i < m_bodies.size(); ++i) {
		ThermalBodyDesc &entry = m_bodies[i];
		const uint32_t slot = bodies.slot_of(entry.body);
		if (slot == kInvalidIndex) {
			continue;
		}

		const matter::SpacePos pos = positions[slot];
		const bool apply_sail = (entry.sail_area_m2 > 0.0) &&
		                        (motion_types[slot] == dynamic_tag) &&
		                        (active_flags[slot] != 0u) &&
		                        (inv_masses[slot] > 0.0f);
		const math::SimdDVec3 sail_n_world = apply_sail
			? rotations[slot].rotate(math::SimdDVec3::from_vec3f(entry.sail_normal_local))
				.normalized_or(math::SimdDVec3::unit_y())
			: math::SimdDVec3::zero();

		double q_abs = 0.0;
		const double abs_proj_area = 0.25 * entry.radiative_area_m2;
		math::SimdDVec3 f_rad_total = math::SimdDVec3::zero();

		for (std::size_t s = 0u; s < m_stars.size(); ++s) {
			const RadiationStarDesc &star = m_stars[s];
			if (is_in_eclipse_impl(pos, star, entry.body)) {
				continue;
			}

			double irradiance = 0.0;
			math::SimdDVec3 d_hat = math::SimdDVec3::unit_x();
			if (star.is_directional) {
				irradiance = star.directional_irradiance_w_m2;
				d_hat = star.direction_unit.normalized_or(math::SimdDVec3::unit_x());
			} else {
				const math::SimdDVec3 from_star = pos - star.position;
				const double dist_sq = from_star.length_sq();
				if (dist_sq <= 1.0e-18) {
					continue;
				}
				irradiance = star.luminosity_w * inv_four_pi / dist_sq;
				d_hat = from_star / std::sqrt(dist_sq);
			}
			if (irradiance <= 0.0 || !std::isfinite(irradiance)) {
				continue;
			}

			q_abs += entry.absorptivity * irradiance * abs_proj_area;

			if (apply_sail) {
				const double n_dot_d = math::SimdDVec3::dot(sail_n_world, d_hat);
				const math::SimdDVec3 n_away = (n_dot_d >= 0.0) ? sail_n_world : -sail_n_world;
				const double cos_theta = std::abs(n_dot_d);
				const double pressure_area = irradiance * inv_c * entry.sail_area_m2 * cos_theta;
				const double r = entry.reflectivity;
				f_rad_total += (d_hat * (1.0 - r) + n_away * (2.0 * r * cos_theta)) * pressure_area;
			}
		}

		if (apply_sail && f_rad_total.is_finite()) {
			forces[slot] += mask_linear_dof(f_rad_total, dof_masks[slot]);
		}

		const double k_rad = entry.emissivity * kStefanBoltzmann * entry.radiative_area_m2;
		const double dt_over_c = dt / entry.heat_capacity_j_k;
		entry.temperature_k = solve_radiative_step(entry.temperature_k, dt_over_c, q_abs, k_rad);
		surface_temps[slot] = static_cast<float>(entry.temperature_k);
	}
}

} // namespace boil::fields

// Boil Physics Engine — Layer 3 Cosmic & Planetary Gravity Field
// SPDX-License-Identifier: MIT

#include "L3_matter/gravity_field.hpp"

#include <cmath>
#include <limits>

namespace boil::matter {

bool GravityField::validate_source(const GravitySource &source) noexcept {
	if (!source.center.is_finite()) {
		return false;
	}
	if (!std::isfinite(source.mu_gm) || !std::isfinite(source.surface_radius) || !std::isfinite(source.softening)) {
		return false;
	}
	return source.surface_radius >= 0.0 && source.softening >= 0.0;
}

ErrorCode GravityField::try_reserve_sources(std::size_t capacity) noexcept {
	return m_sources.try_reserve(capacity);
}

Result<uint32_t> GravityField::add_source(const GravitySource &source) noexcept {
	if (!validate_source(source)) {
		return ErrorCode::InvalidArgument;
	}
	if (m_sources.size() >= std::numeric_limits<uint32_t>::max()) {
		return ErrorCode::OutOfCapacity;
	}
	GravitySource copy = source;
	copy.center.canonicalize();
	const uint32_t index = static_cast<uint32_t>(m_sources.size());
	if (const ErrorCode err = m_sources.try_push_back(copy); err != ErrorCode::Ok) {
		return err;
	}
	return index;
}

Result<void> GravityField::set_source(uint32_t index, const GravitySource &source) noexcept {
	if (index >= m_sources.size()) {
		return ErrorCode::InvalidHandle;
	}
	if (!validate_source(source)) {
		return ErrorCode::InvalidArgument;
	}
	GravitySource copy = source;
	copy.center.canonicalize();
	m_sources[index] = copy;
	return Result<void>::success();
}

Result<void> GravityField::set_source_center(uint32_t id, const SpacePos &center) noexcept {
	if (id >= m_sources.size()) {
		return ErrorCode::InvalidHandle;
	}
	if (!center.is_finite()) {
		return ErrorCode::InvalidArgument;
	}
	GravitySource &src = m_sources[id];
	src.center = center;
	src.center.canonicalize();
	return Result<void>::success();
}

Result<void> GravityField::set_source_active(uint32_t index, bool active) noexcept {
	if (index >= m_sources.size()) {
		return ErrorCode::InvalidHandle;
	}
	m_sources[index].active = active;
	return Result<void>::success();
}

Result<GravitySource> GravityField::source(uint32_t index) const noexcept {
	if (index >= m_sources.size()) {
		return ErrorCode::InvalidHandle;
	}
	return m_sources[index];
}

math::SimdDVec3 GravityField::source_acceleration(const GravitySource &src, const SpacePos &pos) noexcept {
	if (!src.active || src.mu_gm == 0.0) {
		return math::SimdDVec3::zero();
	}

	const math::SimdDVec3 r_vec = pos - src.center;
	const double r2 = r_vec.length_sq();
	if (r2 == 0.0) {
		return math::SimdDVec3::zero();
	}

	const double radius = src.surface_radius;
	if (radius > 0.0 && r2 < radius * radius) {
		const double r3 = radius * radius * radius;
		const double factor = -src.mu_gm / r3;
		return std::isfinite(factor) ? (r_vec * factor) : math::SimdDVec3::zero();
	}

	const double eps2 = (src.softening > 0.0) ? (src.softening * src.softening) : 0.0;
	const double denom2 = r2 + eps2;
	if (denom2 <= 0.0) {
		return math::SimdDVec3::zero();
	}
	const double denom = std::sqrt(denom2);
	const double inv_denom = 1.0 / denom;
	const double inv_denom3 = inv_denom * inv_denom * inv_denom;
	const double factor = -src.mu_gm * inv_denom3;
	return std::isfinite(factor) ? (r_vec * factor) : math::SimdDVec3::zero();
}

double GravityField::source_potential(const GravitySource &src, const SpacePos &pos) noexcept {
	if (!src.active || src.mu_gm == 0.0) {
		return 0.0;
	}

	const math::SimdDVec3 r_vec = pos - src.center;
	const double r2 = r_vec.length_sq();
	const double radius = src.surface_radius;
	if (radius > 0.0 && r2 < radius * radius) {
		const double ratio_sq = r2 / (radius * radius);
		const double phi = -(src.mu_gm / radius) * (1.5 - 0.5 * ratio_sq);
		return std::isfinite(phi) ? phi : 0.0;
	}

	const double eps2 = (src.softening > 0.0) ? (src.softening * src.softening) : 0.0;
	const double denom2 = r2 + eps2;
	if (denom2 <= 0.0) {
		return 0.0;
	}
	const double phi = -src.mu_gm / std::sqrt(denom2);
	return std::isfinite(phi) ? phi : 0.0;
}

math::SimdDVec3 GravityField::source_tidal_diff(
	const GravitySource &src, const SpacePos &pos_a, const SpacePos &pos_b) noexcept {
	if (!src.active || src.mu_gm == 0.0) {
		return math::SimdDVec3::zero();
	}

	const math::SimdDVec3 d = pos_b - pos_a;
	const double radius = src.surface_radius;
	const math::SimdDVec3 r_a = pos_a - src.center;
	const math::SimdDVec3 r_b = pos_b - src.center;
	const double r_a_sq = r_a.length_sq();
	const double r_b_sq = r_b.length_sq();

	const bool a_inside = (radius > 0.0 && r_a_sq < radius * radius);
	const bool b_inside = (radius > 0.0 && r_b_sq < radius * radius);

	if (a_inside && b_inside) {
		const double r3 = radius * radius * radius;
		const double factor = -src.mu_gm / r3;
		return std::isfinite(factor) ? (d * factor) : math::SimdDVec3::zero();
	}

	if (a_inside != b_inside) {
		return source_acceleration(src, pos_b) - source_acceleration(src, pos_a);
	}

	// Both points exterior: exact cancellation-free algebraic difference.
	// r2^2 - r1^2 = d . (2 * r_a + d) avoids losing digits when |d| << |r_a|.
	const double eps2 = (src.softening > 0.0) ? (src.softening * src.softening) : 0.0;
	const double r1_sq = r_a_sq + eps2;
	const double r2_sq = r_b_sq + eps2;
	if (r1_sq <= 0.0 || r2_sq <= 0.0) {
		return source_acceleration(src, pos_b) - source_acceleration(src, pos_a);
	}

	const double r1 = std::sqrt(r1_sq);
	const double r2 = std::sqrt(r2_sq);
	const double inv_r1 = 1.0 / r1;
	const double inv_r2 = 1.0 / r2;
	const double inv_r1_sq = inv_r1 * inv_r1;
	const double inv_r2_sq = inv_r2 * inv_r2;

	// delta_r2 = r2^2 - r1^2 = d . (2 r_a + d)
	const double delta_r_sq = math::SimdDVec3::dot(d, r_a * 2.0 + d);
	const double delta_r = delta_r_sq / (r1 + r2);
	const double inv_r1_r2 = inv_r1 * inv_r2;
	const double inv_r3_diff = -delta_r * inv_r1_r2 * (inv_r2_sq + inv_r1_r2 + inv_r1_sq);

	const math::SimdDVec3 term_d = d * (inv_r2_sq * inv_r2);
	const math::SimdDVec3 term_r = r_a * inv_r3_diff;
	const math::SimdDVec3 out = (term_d + term_r) * (-src.mu_gm);
	return out.is_finite() ? out : (source_acceleration(src, pos_b) - source_acceleration(src, pos_a));
}

math::SimdDVec3 GravityField::acceleration_at(const SpacePos &pos) const noexcept {
	math::SimdDVec3 acc = m_uniform_gravity;
	for (const GravitySource &src : m_sources.span()) {
		acc += source_acceleration(src, pos);
	}
	return acc;
}

double GravityField::potential_at(const SpacePos &pos) const noexcept {
	double phi = 0.0;
	if (m_uniform_gravity.x() != 0.0 || m_uniform_gravity.y() != 0.0 || m_uniform_gravity.z() != 0.0) {
		const double uni = -math::SimdDVec3::dot(m_uniform_gravity, pos.to_dvec3());
		if (std::isfinite(uni)) {
			phi = uni;
		}
	}
	for (const GravitySource &src : m_sources.span()) {
		phi += source_potential(src, pos);
	}
	return phi;
}

math::SimdDVec3 GravityField::tidal_acceleration_diff(
	const SpacePos &pos_a, const SpacePos &pos_b) const noexcept {
	math::SimdDVec3 diff = math::SimdDVec3::zero();
	for (const GravitySource &src : m_sources.span()) {
		diff += source_tidal_diff(src, pos_a, pos_b);
	}
	return diff;
}

math::SimdDVec3 GravityField::compute_gravity_gradient_torque(
	math::SimdDVec3 r_vec,
	double mu_gm,
	const math::DQuat &body_orientation,
	math::SimdDVec3 inertia_diag_local) noexcept {
	if (mu_gm == 0.0) {
		return math::SimdDVec3::zero();
	}
	const double r2 = r_vec.length_sq();
	if (r2 <= 0.0) {
		return math::SimdDVec3::zero();
	}
	const double r = std::sqrt(r2);
	const double inv_r = 1.0 / r;
	const math::SimdDVec3 r_hat = r_vec * inv_r;
	const math::SimdDVec3 r_hat_local = body_orientation.inv_rotate(r_hat);
	const math::SimdDVec3 i_r_local = inertia_diag_local * r_hat_local;
	const double scale = 3.0 * mu_gm * inv_r * inv_r * inv_r;
	if (!std::isfinite(scale)) {
		return math::SimdDVec3::zero();
	}
	const math::SimdDVec3 tau_local = math::SimdDVec3::cross(r_hat_local, i_r_local) * scale;
	return body_orientation.rotate(tau_local);
}

math::SimdDVec3 GravityField::gravity_gradient_torque(
	const SpacePos &body_pos,
	const math::DQuat &body_orientation,
	math::SimdDVec3 inertia_diag_local) const noexcept {
	math::SimdDVec3 total = math::SimdDVec3::zero();
	for (const GravitySource &src : m_sources.span()) {
		if (!src.active || src.mu_gm == 0.0) {
			continue;
		}
		const math::SimdDVec3 r_vec = body_pos - src.center;
		const double r2 = r_vec.length_sq();
		// Uniform spherical interior has isotropic tidal tensor -> zero gravity-gradient torque.
		if (r2 <= 0.0 || (src.surface_radius > 0.0 && r2 < src.surface_radius * src.surface_radius)) {
			continue;
		}
		const double eps2 = (src.softening > 0.0) ? (src.softening * src.softening) : 0.0;
		const double r_eff_sq = r2 + eps2;
		const double r_eff = std::sqrt(r_eff_sq);
		const double r_raw = std::sqrt(r2);
		if (r_eff <= 0.0 || r_raw <= 0.0) {
			continue;
		}
		const math::SimdDVec3 r_hat = r_vec / r_raw;
		const math::SimdDVec3 r_hat_local = body_orientation.inv_rotate(r_hat);
		const math::SimdDVec3 i_r_local = inertia_diag_local * r_hat_local;
		const double inv_r_eff = 1.0 / r_eff;
		const double inv_r_eff3 = inv_r_eff * inv_r_eff * inv_r_eff;
		// Exact Plummer-softened Hessian factor: 3 * mu * r^2 / (r^2 + eps^2)^(5/2) so torque vanishes smoothly as r -> 0.
		const double scale = 3.0 * src.mu_gm * inv_r_eff3 * (r2 / r_eff_sq);
		if (!std::isfinite(scale)) {
			continue;
		}
		total += body_orientation.rotate(math::SimdDVec3::cross(r_hat_local, i_r_local) * scale);
	}
	return total;
}

double GravityField::specific_orbital_energy(double r, double v, double mu_gm) noexcept {
	if (r <= 0.0) {
		return std::numeric_limits<double>::quiet_NaN();
	}
	return 0.5 * v * v - mu_gm / r;
}

double GravityField::circular_orbital_speed(double r, double mu_gm) noexcept {
	if (r <= 0.0 || mu_gm < 0.0) {
		return 0.0;
	}
	return std::sqrt(mu_gm / r);
}

double GravityField::escape_speed(double r, double mu_gm) noexcept {
	if (r <= 0.0 || mu_gm < 0.0) {
		return 0.0;
	}
	return std::sqrt(2.0 * mu_gm / r);
}

void GravityField::step_orbital_verlet(OrbitalState &io_state, double dt, uint32_t substeps) const noexcept {
	if (substeps == 0u || dt == 0.0 || !std::isfinite(dt)) {
		return;
	}
	const double h = dt / static_cast<double>(substeps);
	const double half_h = 0.5 * h;
	math::SimdDVec3 acc = acceleration_at(io_state.position);
	for (uint32_t i = 0u; i < substeps; ++i) {
		const math::SimdDVec3 v_half = io_state.velocity + acc * half_h;
		io_state.position.advance(v_half * h);
		acc = acceleration_at(io_state.position);
		io_state.velocity = v_half + acc * half_h;
	}
}

} // namespace boil::matter

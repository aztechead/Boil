// Boil Physics Engine — Layer 3 BodyStore Extended Properties, 3x3 Inertia, Split/Weld & Hashing
// SPDX-License-Identifier: MIT

#include "L3_matter/body_store.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace boil::matter {

namespace {

inline constexpr float kMinPhysVal = 1.0e-6f;
inline constexpr double kMaxPhysMag = 1.0e100;

struct SymMat3 {
	double xx = 0.0, yy = 0.0, zz = 0.0, xy = 0.0, xz = 0.0, yz = 0.0;
	[[nodiscard]] bool is_finite() const noexcept {
		return std::isfinite(xx) && std::isfinite(yy) && std::isfinite(zz) &&
		       std::isfinite(xy) && std::isfinite(xz) && std::isfinite(yz);
	}
};

[[nodiscard]] BOIL_FORCE_INLINE bool is_safe_vec3d_ext(math::SimdDVec3 v) noexcept {
	return v.is_finite() && std::abs(v.x()) <= kMaxPhysMag && std::abs(v.y()) <= kMaxPhysMag && std::abs(v.z()) <= kMaxPhysMag;
}
[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_lin(math::SimdDVec3 v, uint8_t d) noexcept {
	return math::SimdDVec3((d & kDofTx) ? v.x() : 0.0, (d & kDofTy) ? v.y() : 0.0, (d & kDofTz) ? v.z() : 0.0);
}
[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_ang(math::SimdDVec3 v, uint8_t d) noexcept {
	return math::SimdDVec3((d & kDofRx) ? v.x() : 0.0, (d & kDofRy) ? v.y() : 0.0, (d & kDofRz) ? v.z() : 0.0);
}
[[nodiscard]] BOIL_FORCE_INLINE math::DQuat eff_rot(const math::DQuat &q, const math::SimdQuat &iq) noexcept {
	return (iq.x() == 0.0f && iq.y() == 0.0f && iq.z() == 0.0f) ? q : (q * math::DQuat::from_quat_f32(iq).normalized()).normalized();
}
[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 apply_inv_i(
	const math::DQuat &qe, const math::SimdVec3 &ii, math::SimdDVec3 wv, uint8_t dof) noexcept {
	const math::SimdDVec3 mw = mask_ang(wv, dof);
	if (mw.length_sq() == 0.0) return math::SimdDVec3::zero();
	const math::SimdDVec3 l = qe.inv_rotate(mw);
	return mask_ang(qe.rotate(math::SimdDVec3(l.x() * ii.x(), l.y() * ii.y(), l.z() * ii.z())), dof);
}
[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 world_ang_mom(
	const math::DQuat &qe, const math::SimdVec3 &ii, math::SimdDVec3 w) noexcept {
	const math::SimdDVec3 wb = qe.inv_rotate(w);
	return qe.rotate(math::SimdDVec3(
		ii.x() > 0.0f ? wb.x() / ii.x() : 0.0,
		ii.y() > 0.0f ? wb.y() / ii.y() : 0.0,
		ii.z() > 0.0f ? wb.z() / ii.z() : 0.0));
}
[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 invert_diag_masked(const math::SimdVec3 &d, uint8_t dof) noexcept {
	return math::SimdVec3((dof & kDofRx) ? 1.0f / d.x() : 0.0f, (dof & kDofRy) ? 1.0f / d.y() : 0.0f, (dof & kDofRz) ? 1.0f / d.z() : 0.0f);
}

void rot_mat_from_dquat(const math::DQuat &q, double m[3][3]) noexcept {
	const double x = q.x(), y = q.y(), z = q.z(), w = q.w();
	const double x2 = x + x, y2 = y + y, z2 = z + z;
	const double xx = x * x2, xy = x * y2, xz = x * z2, yy = y * y2, yz = y * z2, zz = z * z2;
	const double wx = w * x2, wy = w * y2, wz = w * z2;
	m[0][0] = 1.0 - yy - zz; m[0][1] = xy - wz;       m[0][2] = xz + wy;
	m[1][0] = xy + wz;       m[1][1] = 1.0 - xx - zz; m[1][2] = yz - wx;
	m[2][0] = xz - wy;       m[2][1] = yz + wx;       m[2][2] = 1.0 - xx - yy;
}

[[nodiscard]] math::DQuat dquat_from_rot_mat(const double m[3][3]) noexcept {
	const double tr = m[0][0] + m[1][1] + m[2][2];
	double x = 0.0, y = 0.0, z = 0.0, w = 1.0;
	if (tr > 0.0) {
		const double s = std::sqrt(tr + 1.0) * 2.0;
		w = 0.25 * s; x = (m[2][1] - m[1][2]) / s; y = (m[0][2] - m[2][0]) / s; z = (m[1][0] - m[0][1]) / s;
	} else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
		const double s = std::sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0;
		w = (m[2][1] - m[1][2]) / s; x = 0.25 * s; y = (m[0][1] + m[1][0]) / s; z = (m[0][2] + m[2][0]) / s;
	} else if (m[1][1] > m[2][2]) {
		const double s = std::sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0;
		w = (m[0][2] - m[2][0]) / s; x = (m[0][1] + m[1][0]) / s; y = 0.25 * s; z = (m[1][2] + m[2][1]) / s;
	} else {
		const double s = std::sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0;
		w = (m[1][0] - m[0][1]) / s; x = (m[0][2] + m[2][0]) / s; y = (m[1][2] + m[2][1]) / s; z = 0.25 * s;
	}
	return math::DQuat(x, y, z, w).normalized_or_identity();
}

[[nodiscard]] SymMat3 build_sym_inertia(const math::DQuat &ql, const math::SimdVec3 &ii) noexcept {
	const double ix = ii.x() > 0.0f ? 1.0 / ii.x() : 0.0;
	const double iy = ii.y() > 0.0f ? 1.0 / ii.y() : 0.0;
	const double iz = ii.z() > 0.0f ? 1.0 / ii.z() : 0.0;
	double r[3][3];
	rot_mat_from_dquat(ql, r);
	return SymMat3{
		r[0][0] * r[0][0] * ix + r[0][1] * r[0][1] * iy + r[0][2] * r[0][2] * iz,
		r[1][0] * r[1][0] * ix + r[1][1] * r[1][1] * iy + r[1][2] * r[1][2] * iz,
		r[2][0] * r[2][0] * ix + r[2][1] * r[2][1] * iy + r[2][2] * r[2][2] * iz,
		r[0][0] * r[1][0] * ix + r[0][1] * r[1][1] * iy + r[0][2] * r[1][2] * iz,
		r[0][0] * r[2][0] * ix + r[0][1] * r[2][1] * iy + r[0][2] * r[2][2] * iz,
		r[1][0] * r[2][0] * ix + r[1][1] * r[2][1] * iy + r[1][2] * r[2][2] * iz,
	};
}

BOIL_FORCE_INLINE void add_steiner(SymMat3 &io, double m, const math::SimdDVec3 &r, double sign = 1.0) noexcept {
	const double s = sign * m, x = r.x(), y = r.y(), z = r.z();
	io.xx += s * (y * y + z * z); io.yy += s * (x * x + z * z); io.zz += s * (x * x + y * y);
	io.xy -= s * (x * y); io.xz -= s * (x * z); io.yz -= s * (y * z);
}

[[nodiscard]] bool jacobi_eigen_3x3(const SymMat3 &in, math::SimdDVec3 &out_ev, math::DQuat &out_q) noexcept {
	if (!in.is_finite()) return false;
	double a[3][3] = {{in.xx, in.xy, in.xz}, {in.xy, in.yy, in.yz}, {in.xz, in.yz, in.zz}};
	double v[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
	static constexpr int kP[3][2] = {{0, 1}, {0, 2}, {1, 2}};
	for (int sweep = 0; sweep < 50; ++sweep) {
		double max_off = 0.0;
		for (int k = 0; k < 3; ++k) {
			const int p = kP[k][0], q = kP[k][1], r = 3 - p - q;
			const double apq = a[p][q], abs_apq = std::abs(apq);
			max_off = std::max(max_off, abs_apq);
			if (abs_apq <= 1.0e-15 * std::max(1.0, std::abs(a[p][p]) + std::abs(a[q][q]))) continue;
			const double tau = (a[q][q] - a[p][p]) / (2.0 * apq), at = std::abs(tau);
			const double t = (at > 1.0e15) ? (0.5 / tau) : ((tau >= 0.0 ? 1.0 : -1.0) / (at + std::hypot(1.0, tau)));
			const double c = 1.0 / std::hypot(1.0, t), s = t * c;
			a[p][p] -= t * apq; a[q][q] += t * apq; a[p][q] = a[q][p] = 0.0;
			const double arp = a[r][p], arq = a[r][q];
			a[r][p] = a[p][r] = c * arp - s * arq;
			a[r][q] = a[q][r] = s * arp + c * arq;
			for (int i = 0; i < 3; ++i) {
				const double vip = v[i][p], viq = v[i][q];
				v[i][p] = c * vip - s * viq;
				v[i][q] = s * vip + c * viq;
			}
		}
		if (max_off <= 1.0e-14 * std::max(1.0, std::abs(a[0][0]) + std::abs(a[1][1]) + std::abs(a[2][2]))) break;
	}
	const double det = v[0][0] * (v[1][1] * v[2][2] - v[2][1] * v[1][2]) -
	                   v[0][1] * (v[1][0] * v[2][2] - v[2][0] * v[1][2]) +
	                   v[0][2] * (v[1][0] * v[2][1] - v[2][0] * v[1][1]);
	if (det < 0.0) { v[0][2] = -v[0][2]; v[1][2] = -v[1][2]; v[2][2] = -v[2][2]; }
	out_ev = math::SimdDVec3(a[0][0], a[1][1], a[2][2]);
	out_q = dquat_from_rot_mat(v);
	return out_ev.is_finite() && out_q.is_finite();
}

[[nodiscard]] bool try_ev_to_inv_i(const math::SimdDVec3 &ev, uint8_t rot_dofs, math::SimdVec3 &out) noexcept {
	const math::SimdVec3 df(static_cast<float>(ev.x()), static_cast<float>(ev.y()), static_cast<float>(ev.z()));
	if (!validate_mass_properties(MotionType::Dynamic, rot_dofs, 1.0f, df).ok()) return false;
	out = invert_diag_masked(df, rot_dofs);
	return true;
}

[[nodiscard]] bool try_sym_to_inertia(
	const SymMat3 &sym, uint8_t rot_dofs, math::SimdVec3 &out_ii, math::SimdQuat &out_iq) noexcept {
	if (rot_dofs == kDofRotationMask) {
		math::SimdDVec3 ev; math::DQuat rq;
		if (!jacobi_eigen_3x3(sym, ev, rq) || !try_ev_to_inv_i(ev, rot_dofs, out_ii)) return false;
		out_iq = rq.to_quat_f32().normalized_or_identity();
		return true;
	}
	return try_ev_to_inv_i(math::SimdDVec3(sym.xx, sym.yy, sym.zz), rot_dofs, out_ii);
}

[[nodiscard]] BOIL_FORCE_INLINE uint64_t splitmix64(uint64_t x) noexcept {
	x += 0x9E37'79B9'7F4A'7C15ull;
	x = (x ^ (x >> 30u)) * 0xBF58'476D'1CE4'E5B9ull;
	x = (x ^ (x >> 27u)) * 0x94D0'49BB'1331'11EBull;
	return x ^ (x >> 31u);
}
BOIL_FORCE_INLINE void hash_u64(uint64_t &h, uint64_t v) noexcept { h ^= splitmix64(v); h *= 0x0000'0100'0000'01B3ull; }
BOIL_FORCE_INLINE void hash_f64(uint64_t &h, double v) noexcept {
	const double n = (v == 0.0) ? 0.0 : v;
	hash_u64(h, std::isnan(n) ? 0x7FF8'0000'0000'0000ull : std::bit_cast<uint64_t>(n));
}

} // namespace

bool BodyStore::can_slot_sleep(uint32_t slot) const noexcept {
	return slot < m_can_sleep.size() && m_can_sleep[slot] != 0u && m_motion_type[slot] != static_cast<uint8_t>(MotionType::Static);
}
bool BodyStore::can_sleep(BodyHandle h) const noexcept { const uint32_t s = slot_of(h); return s != kInvalidIndex && can_slot_sleep(s); }
bool BodyStore::try_sleep(BodyHandle h) noexcept {
	const uint32_t s = slot_of(h);
	if (s == kInvalidIndex || !can_slot_sleep(s)) return false;
	m_sleep_timer[s] = 0.0f;
	deactivate_slot(s);
	return true;
}

math::DQuat BodyStore::effective_inertia_rotation(uint32_t slot) const noexcept {
	return (slot < m_rot.size()) ? eff_rot(m_rot[slot], m_inertia_rot[slot]) : math::DQuat::identity();
}

math::SimdMat44 BodyStore::world_inv_inertia_tensor(uint32_t slot) const noexcept {
	if (slot >= m_rot.size() || m_motion_type[slot] != static_cast<uint8_t>(MotionType::Dynamic)) return math::SimdMat44::zero();
	const math::SimdVec3 ii = m_inv_inertia_diag[slot];
	const math::SimdMat44 r = math::SimdMat44::from_quat(eff_rot(m_rot[slot], m_inertia_rot[slot]).to_quat_f32());
	return math::SimdMat44(r.c[0] * ii.x(), r.c[1] * ii.y(), r.c[2] * ii.z(), math::SimdVec4::zero()) * r.transposed_3x3();
}

bool BodyStore::set_internal_angular_momentum(BodyHandle h, math::SimdDVec3 L_local) noexcept {
	const uint32_t s = slot_of(h);
	if (s == kInvalidIndex || m_motion_type[s] == static_cast<uint8_t>(MotionType::Static) || !is_safe_vec3d_ext(L_local)) return false;
	m_internal_ang_mom[s] = L_local;
	return true;
}
math::SimdDVec3 BodyStore::get_internal_angular_momentum(BodyHandle h) const noexcept {
	const uint32_t s = slot_of(h);
	return s != kInvalidIndex ? m_internal_ang_mom[s] : math::SimdDVec3::zero();
}
bool BodyStore::set_solver_overrides(BodyHandle h, uint8_t min_v, uint8_t min_p, uint8_t min_s) noexcept {
	const uint32_t s = slot_of(h);
	if (s == kInvalidIndex) return false;
	m_solver_overrides[s] = pack_solver_overrides(min_v, min_p, min_s);
	return true;
}
bool BodyStore::set_surface_temp_k(BodyHandle h, float temp_k) noexcept {
	const uint32_t s = slot_of(h);
	if (s == kInvalidIndex || !std::isfinite(temp_k) || temp_k < 0.0f) return false;
	m_surface_temp_k[s] = temp_k;
	return true;
}
bool BodyStore::set_shape(BodyHandle h, ShapeHandle shape) noexcept {
	const uint32_t s = slot_of(h);
	if (s == kInvalidIndex) return false;
	m_shape[s] = shape;
	return true;
}
bool BodyStore::set_can_sleep(BodyHandle h, bool flag) noexcept {
	const uint32_t s = slot_of(h);
	if (s == kInvalidIndex) return false;
	m_can_sleep[s] = flag ? 1u : 0u;
	if (!flag) m_sleep_timer[s] = 0.0f;
	return true;
}
bool BodyStore::set_is_sensor(BodyHandle h, bool flag) noexcept {
	const uint32_t s = slot_of(h);
	if (s == kInvalidIndex) return false;
	m_is_sensor[s] = flag ? 1u : 0u;
	return true;
}
bool BodyStore::set_dof_mask(BodyHandle h, uint8_t dof_mask) noexcept {
	const uint32_t s = slot_of(h);
	if (s == kInvalidIndex) return false;
	const uint8_t d = static_cast<uint8_t>(dof_mask & kDofAll);
	m_dof_mask[s] = d;
	m_lin_vel[s] = mask_lin(m_lin_vel[s], d); m_ang_vel[s] = mask_ang(m_ang_vel[s], d);
	m_force[s] = mask_lin(m_force[s], d);     m_torque[s] = mask_ang(m_torque[s], d);
	return true;
}
bool BodyStore::set_collision_group_subgroup(BodyHandle h, uint32_t group, uint32_t subgroup) noexcept {
	const uint32_t s = slot_of(h);
	if (s == kInvalidIndex) return false;
	m_collision_group[s] = group; m_collision_subgroup[s] = subgroup;
	return true;
}

bool BodyStore::apply_force_at_offset(
	BodyHandle handle,
	math::SimdDVec3 force,
	math::SimdDVec3 world_offset_from_com,
	bool wake) noexcept {
	const uint32_t slot = slot_of(handle);
	if (slot == kInvalidIndex || m_motion_type[slot] != static_cast<uint8_t>(MotionType::Dynamic) ||
	    !is_safe_vec3d_ext(force) || !is_safe_vec3d_ext(world_offset_from_com)) {
		return false;
	}
	const uint8_t dof = m_dof_mask[slot];
	const math::SimdDVec3 f_masked = mask_lin(force, dof);
	const math::SimdDVec3 t_masked = mask_ang(math::SimdDVec3::cross(world_offset_from_com, force), dof);
	if (!f_masked.is_finite() || !t_masked.is_finite()) {
		return false;
	}
	const math::SimdDVec3 next_f = m_force[slot] + f_masked;
	const math::SimdDVec3 next_t = m_torque[slot] + t_masked;
	if (!next_f.is_finite() || !next_t.is_finite()) {
		return false;
	}
	m_force[slot] = next_f;
	m_torque[slot] = next_t;
	if (wake && (f_masked.length_sq() > 0.0 || t_masked.length_sq() > 0.0)) {
		(void)activate_slot(slot);
	}
	return true;
}

bool BodyStore::set_thermal_ablation_params(
	BodyHandle h, bool enabled, float nose_radius, float area_m2, float ablation_temp_k,
	float heat_of_ablation, float specific_heat, float emissivity, float min_dry_mass_kg) noexcept {
	const uint32_t s = slot_of(h);
	if (s == kInvalidIndex || !std::isfinite(nose_radius) || nose_radius < 0.0f ||
	    !std::isfinite(area_m2) || area_m2 < 0.0f || !std::isfinite(ablation_temp_k) || ablation_temp_k < 0.0f ||
	    !std::isfinite(heat_of_ablation) || heat_of_ablation < 0.0f || !std::isfinite(specific_heat) || specific_heat < 0.0f ||
	    !std::isfinite(emissivity) || emissivity < 0.0f || emissivity > 1.0f ||
	    !std::isfinite(min_dry_mass_kg) || min_dry_mass_kg < 0.0f) return false;
	m_thermal_enabled[s] = enabled ? 1u : 0u; m_nose_radius_m[s] = nose_radius; m_thermal_area_m2[s] = area_m2;
	m_ablation_temp_k[s] = ablation_temp_k; m_heat_of_ablation[s] = heat_of_ablation;
	m_specific_heat_j_kg_k[s] = specific_heat; m_emissivity[s] = emissivity; m_min_dry_mass_kg[s] = min_dry_mass_kg;
	return true;
}

Result<void> BodyStore::set_inertia_tensor_3x3(
	BodyHandle h, float ixx, float iyy, float izz, float ixy, float ixz, float iyz) noexcept {
	const uint32_t s = slot_of(h);
	if (s == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (m_motion_type[s] != static_cast<uint8_t>(MotionType::Dynamic)) return ErrorCode::InvalidState;
	math::SimdDVec3 ev; math::DQuat rq;
	if (!jacobi_eigen_3x3(SymMat3{ixx, iyy, izz, ixy, ixz, iyz}, ev, rq)) return ErrorCode::InvalidArgument;
	math::SimdVec3 new_ii;
	if (!try_ev_to_inv_i(ev, static_cast<uint8_t>(m_dof_mask[s] & kDofRotationMask), new_ii)) return ErrorCode::InvalidArgument;
	m_inv_inertia_diag[s] = new_ii;
	m_inertia_rot[s] = rq.to_quat_f32().normalized_or_identity();
	return Result<void>::success();
}

Result<void> BodyStore::set_motion_type(
	BodyHandle h, MotionType type, float mass_if_dynamic, math::SimdVec3 inertia_if_dynamic) noexcept {
	const uint32_t s = slot_of(h);
	if (s == kInvalidIndex) return ErrorCode::InvalidHandle;
	const uint8_t old_mt = m_motion_type[s];
	const uint8_t kStatic = static_cast<uint8_t>(MotionType::Static);
	const uint8_t dof = m_dof_mask[s];
	if (type == MotionType::Dynamic) {
		if (const auto v = validate_mass_properties(type, dof, mass_if_dynamic, inertia_if_dynamic); !v.ok()) return v.error();
		if (old_mt == kStatic) ++m_nonstatic_count;
		m_motion_type[s] = static_cast<uint8_t>(type);
		m_inv_mass[s] = (dof & kDofTranslationMask) ? (1.0 / static_cast<double>(mass_if_dynamic)) : 0.0;
		m_inv_inertia_diag[s] = invert_diag_masked(inertia_if_dynamic, dof);
		m_inertia_rot[s] = math::SimdQuat::identity();
		(void)activate_slot(s);
		return Result<void>::success();
	}
	if (old_mt != kStatic && type == MotionType::Static && m_nonstatic_count > 0u) --m_nonstatic_count;
	else if (old_mt == kStatic && type != MotionType::Static) ++m_nonstatic_count;
	m_motion_type[s] = static_cast<uint8_t>(type);
	m_inv_mass[s] = 0.0; m_inv_inertia_diag[s] = math::SimdVec3::zero(); m_inertia_rot[s] = math::SimdQuat::identity();
	m_force[s] = math::SimdDVec3::zero(); m_torque[s] = math::SimdDVec3::zero();
	if (type == MotionType::Static) {
		deactivate_slot(s);
		m_lin_vel[s] = math::SimdDVec3::zero(); m_ang_vel[s] = math::SimdDVec3::zero(); m_internal_ang_mom[s] = math::SimdDVec3::zero();
	} else {
		m_lin_vel[s] = mask_lin(m_lin_vel[s], dof); m_ang_vel[s] = mask_ang(m_ang_vel[s], dof);
	}
	return Result<void>::success();
}

Result<MassTransferResult> BodyStore::capture_mass_packet(
	BodyHandle handle, double packet_mass, math::SimdDVec3 packet_velocity, math::SimdDVec3 world_offset_from_com) noexcept {
	const uint32_t s = slot_of(handle);
	if (s == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (m_motion_type[s] != static_cast<uint8_t>(MotionType::Dynamic) || m_inv_mass[s] <= 0.0) return ErrorCode::InvalidState;
	if (!std::isfinite(packet_mass) || packet_mass <= 0.0 || !packet_velocity.is_finite() || !world_offset_from_com.is_finite()) return ErrorCode::InvalidArgument;
	const uint8_t dof = m_dof_mask[s], rd = static_cast<uint8_t>(dof & kDofRotationMask);
	const double m0 = 1.0 / m_inv_mass[s], m1 = m0 + packet_mass;
	if (!std::isfinite(m1) || m1 <= 0.0) return ErrorCode::InvalidArgument;

	const math::DQuat q = m_rot[s];
	const math::SimdQuat iq0 = m_inertia_rot[s];
	const math::SimdVec3 ii0 = m_inv_inertia_diag[s];
	const math::SimdDVec3 v0 = m_lin_vel[s], w0 = m_ang_vel[s];
	const math::SimdDVec3 l0 = world_ang_mom(eff_rot(q, iq0), ii0, w0);
	const double ke0 = 0.5 * m0 * v0.length_sq() + 0.5 * math::SimdDVec3::dot(w0, l0) + 0.5 * packet_mass * packet_velocity.length_sq();
	const math::SimdDVec3 dv = mask_lin((packet_velocity - v0) * (packet_mass / m1), dof), v1 = v0 + dv;
	math::SimdVec3 ii1 = ii0; math::SimdQuat iq1 = iq0; math::SimdDVec3 w1 = w0;

	if (world_offset_from_com.length_sq() > 0.0) {
		const double ratio = packet_mass / m1;
		const math::SimdDVec3 dc_w = mask_lin(world_offset_from_com * ratio, dof);
		const math::SimdDVec3 rl = q.inv_rotate(world_offset_from_com), dl = q.inv_rotate(dc_w);
		if (rd != 0u) {
			SymMat3 il = build_sym_inertia(math::DQuat::from_quat_f32(iq0).normalized(), ii0);
			add_steiner(il, m0, -dl, 1.0);
			add_steiner(il, packet_mass, rl - dl, 1.0);
			(void)try_sym_to_inertia(il, rd, ii1, iq1);
		}
		const bool all_lin = (dof & kDofTranslationMask) == kDofTranslationMask;
		const math::SimdDVec3 dl_raw = all_lin
			? math::SimdDVec3::cross(world_offset_from_com, (packet_velocity - v1) * packet_mass)
			: (math::SimdDVec3::cross(world_offset_from_com, packet_velocity * packet_mass) - math::SimdDVec3::cross(dc_w, v0 * m0 + packet_velocity * packet_mass));
		const math::SimdDVec3 l1 = l0 + mask_ang(dl_raw, dof);
		w1 = apply_inv_i(eff_rot(q, iq1), ii1, l1, dof);
		m_pos[s].advance(dc_w);
	}
	const double ke1 = 0.5 * m1 * v1.length_sq() + 0.5 * math::SimdDVec3::dot(w1, world_ang_mom(eff_rot(q, iq1), ii1, w1));
	m_inv_mass[s] = 1.0 / m1; m_inv_inertia_diag[s] = ii1; m_inertia_rot[s] = iq1; m_lin_vel[s] = v1; m_ang_vel[s] = w1;
	(void)activate_slot(s);
	return MassTransferResult{m1, dv, w1 - w0, ke1 - ke0};
}

Result<MassTransferResult> BodyStore::eject_mass_packet(
	BodyHandle handle, double packet_mass, math::SimdDVec3 packet_velocity, math::SimdDVec3 world_offset_from_com) noexcept {
	const uint32_t s = slot_of(handle);
	if (s == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (m_motion_type[s] != static_cast<uint8_t>(MotionType::Dynamic) || m_inv_mass[s] <= 0.0) return ErrorCode::InvalidState;
	if (!std::isfinite(packet_mass) || packet_mass <= 0.0 || !packet_velocity.is_finite() || !world_offset_from_com.is_finite()) return ErrorCode::InvalidArgument;
	const double m0 = 1.0 / m_inv_mass[s], m1 = m0 - packet_mass;
	if (!std::isfinite(m1) || m1 <= 0.0) return ErrorCode::InvalidArgument;

	const uint8_t dof = m_dof_mask[s], rd = static_cast<uint8_t>(dof & kDofRotationMask);
	const math::DQuat q = m_rot[s];
	const math::SimdQuat iq0 = m_inertia_rot[s];
	const math::SimdVec3 ii0 = m_inv_inertia_diag[s];
	const math::DQuat qe0 = eff_rot(q, iq0);
	const math::SimdDVec3 v0 = m_lin_vel[s], w0 = m_ang_vel[s];
	const math::SimdDVec3 l0 = world_ang_mom(qe0, ii0, w0);
	const double ke0 = 0.5 * m0 * v0.length_sq() + 0.5 * math::SimdDVec3::dot(w0, l0);
	const math::SimdDVec3 dv = mask_lin((v0 - packet_velocity) * (packet_mass / m1), dof), v1 = v0 + dv;
	math::SimdVec3 ii1 = ii0; math::SimdQuat iq1 = iq0; math::SimdDVec3 w1 = w0;
	bool shifted = false;

	if (world_offset_from_com.length_sq() > 0.0 && rd != 0u) {
		const math::SimdDVec3 dc_w = mask_lin(world_offset_from_com * (-packet_mass / m1), dof);
		const math::SimdDVec3 rl = q.inv_rotate(world_offset_from_com), dl = q.inv_rotate(dc_w);
		SymMat3 il = build_sym_inertia(math::DQuat::from_quat_f32(iq0).normalized(), ii0);
		add_steiner(il, m1, dl, -1.0);
		add_steiner(il, packet_mass, rl, -1.0);
		math::SimdVec3 cand_ii = ii0; math::SimdQuat cand_iq = iq0;
		if (try_sym_to_inertia(il, rd, cand_ii, cand_iq)) {
			// Physically admissible ejection: shift COM, update 3x3 inertia, conserve exact P and L_C0 (Galilean cancellation-free).
			ii1 = cand_ii; iq1 = cand_iq;
			const bool all_lin = (dof & kDofTranslationMask) == kDofTranslationMask;
			const math::SimdDVec3 dl_raw = all_lin
				? math::SimdDVec3::cross(world_offset_from_com, (packet_velocity - v1) * packet_mass)
				: (math::SimdDVec3::cross(world_offset_from_com, (packet_velocity - v1) * packet_mass) + math::SimdDVec3::cross(world_offset_from_com * packet_mass + dc_w * m1, v1));
			const math::SimdDVec3 l1 = l0 - mask_ang(dl_raw, dof);
			w1 = apply_inv_i(eff_rot(q, iq1), ii1, l1, dof);
			m_pos[s].advance(dc_w);
			shifted = true;
		}
	}
	if (!shifted) {
		// Fallback when chunk exceeds body inertia envelope (m_p*r^2 > I): Galilean recoil only, preserve positive inertia.
		w1 = w0 + apply_inv_i(qe0, ii0, -math::SimdDVec3::cross(world_offset_from_com, (packet_velocity - v0) * packet_mass), dof);
	}
	const double ke1 = 0.5 * m1 * v1.length_sq() + 0.5 * math::SimdDVec3::dot(w1, world_ang_mom(eff_rot(q, iq1), ii1, w1)) + 0.5 * packet_mass * packet_velocity.length_sq();
	m_inv_mass[s] = 1.0 / m1; m_inv_inertia_diag[s] = ii1; m_inertia_rot[s] = iq1; m_lin_vel[s] = v1; m_ang_vel[s] = w1;
	(void)activate_slot(s);
	return MassTransferResult{m1, dv, w1 - w0, ke1 - ke0};
}

Result<MassTransferResult> BodyStore::set_mass_properties_conserving_momentum(
	BodyHandle h, float new_mass, math::SimdVec3 new_inertia_diag, math::SimdDVec3 com_shift_local) noexcept {
	const uint32_t s = slot_of(h);
	if (s == kInvalidIndex) return ErrorCode::InvalidHandle;
	const MotionType mt = static_cast<MotionType>(m_motion_type[s]);
	if (mt != MotionType::Dynamic) return ErrorCode::InvalidState;
	if (!com_shift_local.is_finite()) return ErrorCode::InvalidArgument;
	const uint8_t dof = m_dof_mask[s];
	if (const auto v = validate_mass_properties(mt, dof, new_mass, new_inertia_diag); !v.ok()) return v.error();

	const math::DQuat q = m_rot[s];
	const math::SimdDVec3 v0 = m_lin_vel[s], w0 = m_ang_vel[s];
	const double m0 = (m_inv_mass[s] > 0.0) ? (1.0 / m_inv_mass[s]) : 0.0;
	const bool has_lin = (dof & kDofTranslationMask) != 0u;
	const double m1 = has_lin ? static_cast<double>(new_mass) : 0.0;
	const math::SimdVec3 ii1 = invert_diag_masked(new_inertia_diag, dof);
	const bool has_shift = com_shift_local.length_sq() > 0.0;
	const math::SimdDVec3 r_shift = has_shift ? q.rotate(com_shift_local) : math::SimdDVec3::zero();
	const math::SimdDVec3 v1 = has_shift ? mask_lin(v0 + math::SimdDVec3::cross(w0, r_shift), dof)
		: ((has_lin && m0 > 0.0) ? mask_lin(v0 * (m0 / new_mass), dof) : v0);
	const math::SimdDVec3 l0 = world_ang_mom(eff_rot(q, m_inertia_rot[s]), m_inv_inertia_diag[s], w0);
	const math::SimdDVec3 w1 = apply_inv_i(q, ii1, l0, dof);
	if (!r_shift.is_finite() || !v1.is_finite() || !w1.is_finite()) return ErrorCode::InvalidArgument;
	const double ke0 = 0.5 * m0 * v0.length_sq() + 0.5 * math::SimdDVec3::dot(w0, l0);
	const double ke1 = 0.5 * m1 * v1.length_sq() + 0.5 * math::SimdDVec3::dot(w1, world_ang_mom(q, ii1, w1));
	if (has_shift) m_pos[s].advance(r_shift);
	m_inv_mass[s] = has_lin ? (1.0 / static_cast<double>(new_mass)) : 0.0; m_inv_inertia_diag[s] = ii1; m_inertia_rot[s] = math::SimdQuat::identity();
	m_lin_vel[s] = v1; m_ang_vel[s] = w1;
	(void)activate_slot(s);
	return MassTransferResult{static_cast<double>(new_mass), v1 - v0, w1 - w0, ke1 - ke0};
}

Result<MassTransferResult> BodyStore::set_mass_properties_ex(
	BodyHandle h, float new_mass, math::SimdDVec3 com_shift_local,
	float ixx, float iyy, float izz, float ixy, float ixz, float iyz,
	MassUpdateMode mode) noexcept {
	const uint32_t s = slot_of(h);
	if (s == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (static_cast<MotionType>(m_motion_type[s]) != MotionType::Dynamic) return ErrorCode::InvalidState;
	if (!com_shift_local.is_finite() || !std::isfinite(new_mass) ||
	    static_cast<uint8_t>(mode) > static_cast<uint8_t>(MassUpdateMode::ConserveLinearAndAngular)) {
		return ErrorCode::InvalidArgument;
	}
	const uint8_t dof = m_dof_mask[s], rd = static_cast<uint8_t>(dof & kDofRotationMask);
	const bool has_lin = (dof & kDofTranslationMask) != 0u;
	if (has_lin) {
		if (new_mass < kMinPhysVal || !std::isfinite(1.0f / new_mass)) return ErrorCode::InvalidArgument;
	} else if (new_mass < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	const SymMat3 sym{ixx, iyy, izz, ixy, ixz, iyz};
	if (!sym.is_finite()) return ErrorCode::InvalidArgument;
	math::SimdVec3 ii1 = math::SimdVec3::zero();
	math::SimdQuat iq1 = math::SimdQuat::identity();
	if (rd != 0u) {
		math::SimdDVec3 ev; math::DQuat rq;
		if (!jacobi_eigen_3x3(sym, ev, rq) || !try_ev_to_inv_i(ev, rd, ii1)) return ErrorCode::InvalidArgument;
		iq1 = rq.to_quat_f32().normalized_or_identity();
	}
	const math::DQuat q = m_rot[s];
	const math::SimdDVec3 v0 = m_lin_vel[s], w0 = m_ang_vel[s];
	const double m0 = (m_inv_mass[s] > 0.0) ? (1.0 / m_inv_mass[s]) : 0.0;
	const double m1 = has_lin ? static_cast<double>(new_mass) : 0.0;
	const bool has_shift = com_shift_local.length_sq() > 0.0;
	const math::SimdDVec3 r_shift = has_shift ? q.rotate(com_shift_local) : math::SimdDVec3::zero();
	const math::DQuat qe1 = eff_rot(q, iq1);
	const math::SimdDVec3 l0_spin = world_ang_mom(eff_rot(q, m_inertia_rot[s]), m_inv_inertia_diag[s], w0);
	math::SimdDVec3 v1 = v0, w1 = w0;
	switch (mode) {
	case MassUpdateMode::GalileanFuelBurn:
		v1 = has_shift ? mask_lin(v0 + math::SimdDVec3::cross(w0, r_shift), dof) : v0;
		w1 = w0;
		break;
	case MassUpdateMode::GalileanConserveAngular:
		v1 = has_shift ? mask_lin(v0 + math::SimdDVec3::cross(w0, r_shift), dof) : v0;
		w1 = apply_inv_i(qe1, ii1, l0_spin, dof);
		break;
	case MassUpdateMode::ConserveLinearAndAngular:
		v1 = has_shift ? mask_lin(v0 + math::SimdDVec3::cross(w0, r_shift), dof)
			: ((has_lin && m0 > 0.0) ? mask_lin(v0 * (m0 / m1), dof) : v0);
		w1 = apply_inv_i(qe1, ii1, l0_spin, dof);
		break;
	}
	if (!r_shift.is_finite() || !v1.is_finite() || !w1.is_finite()) return ErrorCode::InvalidArgument;
	const double ke0 = 0.5 * m0 * v0.length_sq() + 0.5 * math::SimdDVec3::dot(w0, l0_spin);
	const double ke1 = 0.5 * m1 * v1.length_sq() + 0.5 * math::SimdDVec3::dot(w1, world_ang_mom(qe1, ii1, w1));
	if (has_shift) m_pos[s].advance(r_shift);
	m_inv_mass[s] = has_lin ? (1.0 / static_cast<double>(new_mass)) : 0.0;
	m_inv_inertia_diag[s] = ii1;
	m_inertia_rot[s] = iq1;
	m_lin_vel[s] = v1;
	m_ang_vel[s] = w1;
	(void)activate_slot(s);
	return MassTransferResult{static_cast<double>(new_mass), v1 - v0, w1 - w0, ke1 - ke0};
}

Result<SplitBodyResult> BodyStore::split_body_conserving_momentum(
	BodyHandle parent, double frac_a, math::SimdDVec3 off_a_local, math::SimdDVec3 sep_j_world,
	ShapeHandle shape_a, ShapeHandle shape_b) noexcept {
	const uint32_t ps = slot_of(parent);
	if (ps == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (m_motion_type[ps] != static_cast<uint8_t>(MotionType::Dynamic) || m_inv_mass[ps] <= 0.0) return ErrorCode::InvalidState;
	if (!std::isfinite(frac_a) || frac_a <= 0.0 || frac_a >= 1.0 || !off_a_local.is_finite() || !is_safe_vec3d_ext(sep_j_world)) return ErrorCode::InvalidArgument;
	const double m_tot = 1.0 / m_inv_mass[ps], frac_b = 1.0 - frac_a, m_a = m_tot * frac_a, m_b = m_tot * frac_b;
	if (m_a < kMinPhysVal || m_b < kMinPhysVal) return ErrorCode::InvalidArgument;
	const uint8_t dof = m_dof_mask[ps], rd = static_cast<uint8_t>(dof & kDofRotationMask);
	const math::SimdDVec3 off_b_local = off_a_local * (-m_a / m_b);
	const math::DQuat q = m_rot[ps];
	const math::SimdVec3 ii_p = m_inv_inertia_diag[ps];
	const math::SimdQuat iq_p = m_inertia_rot[ps];

	math::SimdVec3 diag_a(1.0f, 1.0f, 1.0f), diag_b(1.0f, 1.0f, 1.0f);
	math::SimdQuat iq_ab = iq_p;
	if (rd != 0u) {
		SymMat3 i_res = build_sym_inertia(math::DQuat::from_quat_f32(iq_p).normalized(), ii_p);
		add_steiner(i_res, m_a, off_a_local, -1.0);
		add_steiner(i_res, m_b, off_b_local, -1.0);
		math::SimdDVec3 ev; math::DQuat rq;
		if (!jacobi_eigen_3x3(i_res, ev, rq)) return ErrorCode::InvalidArgument;
		diag_a = math::SimdVec3(static_cast<float>(ev.x() * frac_a), static_cast<float>(ev.y() * frac_a), static_cast<float>(ev.z() * frac_a));
		diag_b = math::SimdVec3(static_cast<float>(ev.x() * frac_b), static_cast<float>(ev.y() * frac_b), static_cast<float>(ev.z() * frac_b));
		if (!validate_mass_properties(MotionType::Dynamic, dof, static_cast<float>(m_a), diag_a).ok() ||
		    !validate_mass_properties(MotionType::Dynamic, dof, static_cast<float>(m_b), diag_b).ok()) return ErrorCode::InvalidArgument;
		iq_ab = rq.to_quat_f32().normalized_or_identity();
	}
	const math::SimdDVec3 vp = m_lin_vel[ps], wp = m_ang_vel[ps];
	const double ke0 = 0.5 * m_tot * vp.length_sq() + 0.5 * math::SimdDVec3::dot(wp, world_ang_mom(eff_rot(q, iq_p), ii_p, wp));
	const math::SimdDVec3 ra = q.rotate(off_a_local), rb = q.rotate(off_b_local);
	const math::SimdVec3 iia = invert_diag_masked(diag_a, rd), iib = invert_diag_masked(diag_b, rd);
	const math::DQuat qe_ab = eff_rot(q, iq_ab);
	const uint32_t ov = m_solver_overrides[ps];
	BodyCreateDesc da{};
	da.position = m_pos[ps].translated(ra); da.rotation = q;
	da.linear_velocity = mask_lin(vp + math::SimdDVec3::cross(wp, ra), dof) + mask_lin(sep_j_world / m_a, dof);
	da.angular_velocity = mask_ang(wp, dof) + apply_inv_i(qe_ab, iia, math::SimdDVec3::cross(-ra, sep_j_world), dof);
	da.shape = shape_a.is_valid() ? shape_a : m_shape[ps]; da.frame = m_frame[ps]; da.material = m_material[ps];
	da.layer = m_layer[ps]; da.mask = m_mask[ps]; da.collision_group = m_collision_group[ps]; da.collision_subgroup = m_collision_subgroup[ps];
	da.solid_id = m_solid_id[ps]; da.part_tag = m_part_tag[ps]; da.motion_type = MotionType::Dynamic;
	da.quality = static_cast<MotionQuality>(m_motion_quality[ps]); da.dof_mask = dof; da.mass = static_cast<float>(m_a);
	da.inertia_diag = diag_a; da.inertia_rot = iq_ab; da.linear_damping = m_linear_damping[ps]; da.angular_damping = m_angular_damping[ps];
	da.start_active = (m_active[ps] != 0u) || (sep_j_world.length_sq() > 0.0); da.user_data = m_user_data[ps];
	da.min_velocity_iters = static_cast<uint8_t>(ov & 0xFFu); da.min_position_iters = static_cast<uint8_t>((ov >> 8u) & 0xFFu);
	da.min_substeps = static_cast<uint8_t>((ov >> 16u) & 0xFFu); da.internal_angular_momentum = m_internal_ang_mom[ps] * frac_a;
	da.initial_surface_temp_k = m_surface_temp_k[ps]; da.can_sleep = m_can_sleep[ps] != 0u; da.is_sensor = m_is_sensor[ps] != 0u;

	BodyCreateDesc db = da;
	db.position = m_pos[ps].translated(rb);
	db.linear_velocity = mask_lin(vp + math::SimdDVec3::cross(wp, rb), dof) + mask_lin(-sep_j_world / m_b, dof);
	db.angular_velocity = mask_ang(wp, dof) + apply_inv_i(qe_ab, iib, math::SimdDVec3::cross(-rb, -sep_j_world), dof);
	db.shape = shape_b.is_valid() ? shape_b : m_shape[ps]; db.mass = static_cast<float>(m_b);
	db.inertia_diag = diag_b; db.internal_angular_momentum = m_internal_ang_mom[ps] * frac_b;

	if (const ErrorCode err = ensure_capacity(m_pos.size() + 2u); err != ErrorCode::Ok) return err;
	const auto res_a = create(da); if (!res_a.ok()) return res_a.error();
	const auto res_b = create(db); if (!res_b.ok()) { (void)destroy(res_a.value()); return res_b.error(); }
	auto copy_thermal = [&](uint32_t dst, double frac) noexcept {
		m_proper_time[dst] = m_proper_time[ps]; m_dynamic_pressure_pa[dst] = m_dynamic_pressure_pa[ps]; m_heat_dose_j_m2[dst] = m_heat_dose_j_m2[ps];
		m_thermal_enabled[dst] = m_thermal_enabled[ps]; m_nose_radius_m[dst] = m_nose_radius_m[ps]; m_ablation_temp_k[dst] = m_ablation_temp_k[ps];
		m_heat_of_ablation[dst] = m_heat_of_ablation[ps]; m_thermal_area_m2[dst] = m_thermal_area_m2[ps]; m_specific_heat_j_kg_k[dst] = m_specific_heat_j_kg_k[ps];
		m_emissivity[dst] = m_emissivity[ps]; m_min_dry_mass_kg[dst] = static_cast<float>(m_min_dry_mass_kg[ps] * frac);
		m_total_ablated_kg[dst] = static_cast<float>(m_total_ablated_kg[ps] * frac);
	};
	copy_thermal(slot_of(res_a.value()), frac_a);
	copy_thermal(slot_of(res_b.value()), frac_b);
	const double ke1 =
		0.5 * m_a * da.linear_velocity.length_sq() + 0.5 * math::SimdDVec3::dot(da.angular_velocity, world_ang_mom(qe_ab, iia, da.angular_velocity)) +
		0.5 * m_b * db.linear_velocity.length_sq() + 0.5 * math::SimdDVec3::dot(db.angular_velocity, world_ang_mom(qe_ab, iib, db.angular_velocity));
	(void)destroy(parent);
	return SplitBodyResult{res_a.value(), res_b.value(), m_tot, ke1 - ke0};
}

Result<WeldBodyResult> BodyStore::weld_bodies_conserving_momentum(
	BodyHandle body_a, BodyHandle body_b, ShapeHandle welded_shape) noexcept {
	if (body_a == body_b) return ErrorCode::InvalidArgument;
	const uint32_t sa = slot_of(body_a), sb = slot_of(body_b);
	if (sa == kInvalidIndex || sb == kInvalidIndex) return ErrorCode::InvalidHandle;
	if (m_motion_type[sa] != static_cast<uint8_t>(MotionType::Dynamic) || m_motion_type[sb] != static_cast<uint8_t>(MotionType::Dynamic) ||
	    m_inv_mass[sa] <= 0.0 || m_inv_mass[sb] <= 0.0) return ErrorCode::InvalidState;
	const double m_a = 1.0 / m_inv_mass[sa], m_b = 1.0 / m_inv_mass[sb], m_tot = m_a + m_b;
	if (!std::isfinite(m_tot) || m_tot <= 0.0 || !std::isfinite(1.0f / static_cast<float>(m_tot))) return ErrorCode::InvalidArgument;

	const uint8_t dof_new = static_cast<uint8_t>(m_dof_mask[sa] & m_dof_mask[sb] & kDofAll), rd = static_cast<uint8_t>(dof_new & kDofRotationMask);
	const SpacePos com = m_pos[sa].translated(mask_lin((m_pos[sb] - m_pos[sa]) * (m_b / m_tot), dof_new));
	const math::SimdDVec3 r_a = m_pos[sa] - com, r_b = m_pos[sb] - com;
	const math::SimdDVec3 v_a = m_lin_vel[sa], v_b = m_lin_vel[sb], w_a = m_ang_vel[sa], w_b = m_ang_vel[sb];
	const math::DQuat q_a = m_rot[sa], q_b = m_rot[sb], qe_b = eff_rot(q_b, m_inertia_rot[sb]);
	const math::SimdDVec3 l_a = world_ang_mom(eff_rot(q_a, m_inertia_rot[sa]), m_inv_inertia_diag[sa], w_a);
	const math::SimdDVec3 l_b = world_ang_mom(qe_b, m_inv_inertia_diag[sb], w_b);
	const double ke0 = 0.5 * m_a * v_a.length_sq() + 0.5 * math::SimdDVec3::dot(w_a, l_a) +
	                   0.5 * m_b * v_b.length_sq() + 0.5 * math::SimdDVec3::dot(w_b, l_b);
	const math::SimdDVec3 v_new = mask_lin((v_a * m_a + v_b * m_b) / m_tot, dof_new);
	const math::SimdDVec3 l_c = l_a + math::SimdDVec3::cross(r_a, v_a * m_a) + l_b + math::SimdDVec3::cross(r_b, v_b * m_b);

	math::SimdVec3 new_ii = math::SimdVec3::zero();
	math::SimdQuat new_iq = math::SimdQuat::identity();
	if (rd != 0u) {
		SymMat3 ia = build_sym_inertia(math::DQuat::from_quat_f32(m_inertia_rot[sa]).normalized(), m_inv_inertia_diag[sa]);
		SymMat3 ib = build_sym_inertia((q_a.conjugate() * qe_b).normalized(), m_inv_inertia_diag[sb]);
		add_steiner(ia, m_a, q_a.inv_rotate(r_a), 1.0);
		add_steiner(ib, m_b, q_a.inv_rotate(r_b), 1.0);
		const SymMat3 it{ia.xx + ib.xx, ia.yy + ib.yy, ia.zz + ib.zz, ia.xy + ib.xy, ia.xz + ib.xz, ia.yz + ib.yz};
		if (!try_sym_to_inertia(it, rd, new_ii, new_iq)) return ErrorCode::InvalidArgument;
	}
	const math::DQuat qe_new = eff_rot(q_a, new_iq);
	const math::SimdDVec3 w_new = apply_inv_i(qe_new, new_ii, l_c, dof_new);
	const double ke1 = 0.5 * m_tot * v_new.length_sq() + 0.5 * math::SimdDVec3::dot(w_new, world_ang_mom(qe_new, new_ii, w_new));

	m_pos[sa] = com; m_lin_vel[sa] = v_new; m_ang_vel[sa] = w_new;
	m_force[sa] = math::SimdDVec3::zero(); m_torque[sa] = math::SimdDVec3::zero();
	m_inv_mass[sa] = 1.0 / m_tot; m_inv_inertia_diag[sa] = new_ii; m_inertia_rot[sa] = new_iq;
	m_dof_mask[sa] = dof_new; m_internal_ang_mom[sa] = m_internal_ang_mom[sa] + q_a.inv_rotate(q_b.rotate(m_internal_ang_mom[sb]));
	if (welded_shape.is_valid()) m_shape[sa] = welded_shape;
	(void)activate_slot(sa);
	(void)destroy(body_b);
	return WeldBodyResult{body_a, m_tot, ke1 - ke0};
}

uint64_t BodyStore::compute_deterministic_state_hash() const noexcept {
	uint64_t h = 0xCBF2'9CE4'8422'2325ull, n = 0u;
	const std::size_t dsz = m_pos.size();
	for (std::size_t i = 0u; i < m_sparse_slots.size(); ++i) {
		const SparseSlot &sp = m_sparse_slots[i];
		if (sp.dense >= dsz || m_dense_to_sparse[sp.dense] != static_cast<uint32_t>(i)) continue;
		const uint32_t s = sp.dense;
		const SpacePos &p = m_pos[s]; const math::DQuat &q = m_rot[s];
		const math::SimdDVec3 &v = m_lin_vel[s], &w = m_ang_vel[s];
		hash_u64(h, i); hash_u64(h, sp.generation);
		hash_u64(h, static_cast<uint64_t>(p.cx)); hash_u64(h, static_cast<uint64_t>(p.cy)); hash_u64(h, static_cast<uint64_t>(p.cz));
		hash_f64(h, p.lx); hash_f64(h, p.ly); hash_f64(h, p.lz);
		hash_f64(h, q.x()); hash_f64(h, q.y()); hash_f64(h, q.z()); hash_f64(h, q.w());
		hash_f64(h, v.x()); hash_f64(h, v.y()); hash_f64(h, v.z());
		hash_f64(h, w.x()); hash_f64(h, w.y()); hash_f64(h, w.z());
		hash_u64(h, m_active[s]);
		++n;
	}
	hash_u64(h, n);
	return h;
}

} // namespace boil::matter

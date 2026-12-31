// Boil Physics Engine — Layer 3 BodyStore Extended Properties, Momentum-Conserving Mutation & Deterministic Hashing
// SPDX-License-Identifier: MIT

#include "L3_matter/body_store.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

namespace boil::matter {

namespace {

inline constexpr double kMaxPhysicalMagnitudeExt = 1.0e100;

[[nodiscard]] BOIL_FORCE_INLINE bool is_safe_vec3d_ext(math::SimdDVec3 v) noexcept {
	return v.is_finite() &&
		std::abs(v.x()) <= kMaxPhysicalMagnitudeExt &&
		std::abs(v.y()) <= kMaxPhysicalMagnitudeExt &&
		std::abs(v.z()) <= kMaxPhysicalMagnitudeExt;
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_linear_dof_ext(
	math::SimdDVec3 v, uint8_t dof_mask) noexcept {
	return math::SimdDVec3(
		(dof_mask & kDofTx) != 0u ? v.x() : 0.0,
		(dof_mask & kDofTy) != 0u ? v.y() : 0.0,
		(dof_mask & kDofTz) != 0u ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_angular_dof_ext(
	math::SimdDVec3 v, uint8_t dof_mask) noexcept {
	return math::SimdDVec3(
		(dof_mask & kDofRx) != 0u ? v.x() : 0.0,
		(dof_mask & kDofRy) != 0u ? v.y() : 0.0,
		(dof_mask & kDofRz) != 0u ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE uint64_t splitmix64(uint64_t x) noexcept {
	x += 0x9E37'79B9'7F4A'7C15ull;
	x = (x ^ (x >> 30u)) * 0xBF58'476D'1CE4'E5B9ull;
	x = (x ^ (x >> 27u)) * 0x94D0'49BB'1331'11EBull;
	return x ^ (x >> 31u);
}

BOIL_FORCE_INLINE void hash_u64(uint64_t &hash, uint64_t value) noexcept {
	hash ^= splitmix64(value);
	hash *= 0x0000'0100'0000'01B3ull;
}

BOIL_FORCE_INLINE void hash_f64(uint64_t &hash, double value) noexcept {
	const double norm = (value == 0.0) ? 0.0 : value;
	const uint64_t bits = std::isnan(norm) ? 0x7FF8'0000'0000'0000ull : std::bit_cast<uint64_t>(norm);
	hash_u64(hash, bits);
}

} // namespace

bool BodyStore::set_internal_angular_momentum(BodyHandle h, math::SimdDVec3 L_local) noexcept {
	const uint32_t slot = slot_of(h);
	if (slot == kInvalidIndex ||
	    m_motion_type[slot] == static_cast<uint8_t>(MotionType::Static) ||
	    !is_safe_vec3d_ext(L_local)) {
		return false;
	}
	m_internal_ang_mom[slot] = L_local;
	return true;
}

bool BodyStore::set_solver_overrides(
	BodyHandle h,
	uint8_t min_vel_iters,
	uint8_t min_pos_iters,
	uint8_t min_substeps) noexcept {
	const uint32_t slot = slot_of(h);
	if (slot == kInvalidIndex) {
		return false;
	}
	m_solver_overrides[slot] = pack_solver_overrides(min_vel_iters, min_pos_iters, min_substeps);
	return true;
}

bool BodyStore::set_surface_temp_k(BodyHandle h, float temp_k) noexcept {
	const uint32_t slot = slot_of(h);
	if (slot == kInvalidIndex || !std::isfinite(temp_k) || temp_k < 0.0f) {
		return false;
	}
	m_surface_temp_k[slot] = temp_k;
	return true;
}

Result<MassTransferResult> BodyStore::set_mass_properties_conserving_momentum(
	BodyHandle h,
	float new_mass,
	math::SimdVec3 new_inertia_diag,
	math::SimdDVec3 com_shift_local) noexcept {
	const uint32_t slot = slot_of(h);
	if (slot == kInvalidIndex) {
		return ErrorCode::InvalidHandle;
	}
	const MotionType mtype = static_cast<MotionType>(m_motion_type[slot]);
	if (mtype != MotionType::Dynamic) {
		return ErrorCode::InvalidState;
	}
	if (!com_shift_local.is_finite()) {
		return ErrorCode::InvalidArgument;
	}
	const uint8_t dof = m_dof_mask[slot];
	if (const Result<void> valid = validate_mass_properties(mtype, dof, new_mass, new_inertia_diag); !valid.ok()) {
		return valid.error();
	}

	const math::DQuat q = m_rot[slot];
	const math::SimdDVec3 old_v = m_lin_vel[slot];
	const math::SimdDVec3 old_w = m_ang_vel[slot];
	const math::SimdVec3 old_inv_i = m_inv_inertia_diag[slot];
	const double old_inv_m = static_cast<double>(m_inv_mass[slot]);
	const double old_mass = (old_inv_m > 0.0) ? (1.0 / old_inv_m) : 0.0;
	const double new_mass_d = static_cast<double>(new_mass);

	const bool has_lin_dof = (dof & kDofTranslationMask) != 0u;
	const float new_inv_m_f = has_lin_dof ? (1.0f / new_mass) : 0.0f;
	const double new_mass_eff = has_lin_dof ? new_mass_d : 0.0;

	const math::SimdVec3 new_inv_i(
		(dof & kDofRx) != 0u ? (1.0f / new_inertia_diag.x()) : 0.0f,
		(dof & kDofRy) != 0u ? (1.0f / new_inertia_diag.y()) : 0.0f,
		(dof & kDofRz) != 0u ? (1.0f / new_inertia_diag.z()) : 0.0f);

	const bool has_com_shift = com_shift_local.length_sq() > 0.0;
	math::SimdDVec3 r_shift = math::SimdDVec3::zero();
	math::SimdDVec3 new_v = old_v;
	if (has_com_shift) {
		r_shift = q.rotate(com_shift_local);
		new_v = mask_linear_dof_ext(old_v + math::SimdDVec3::cross(old_w, r_shift), dof);
	} else if (has_lin_dof && old_mass > 0.0) {
		new_v = mask_linear_dof_ext(old_v * (old_mass / new_mass_d), dof);
	}

	// Preserve total angular momentum L_world = R * (I_old * omega_local + L_int) = R * (I_new * omega_local_new + L_int)
	// while keeping body-local internal rotor angular momentum L_int strictly invariant.
	const math::SimdDVec3 old_w_local = q.inv_rotate(old_w);
	const math::SimdDVec3 old_l_spin_local(
		(old_inv_i.x() > 0.0f) ? (old_w_local.x() / static_cast<double>(old_inv_i.x())) : 0.0,
		(old_inv_i.y() > 0.0f) ? (old_w_local.y() / static_cast<double>(old_inv_i.y())) : 0.0,
		(old_inv_i.z() > 0.0f) ? (old_w_local.z() / static_cast<double>(old_inv_i.z())) : 0.0);

	const math::SimdDVec3 new_w_local(
		(dof & kDofRx) != 0u ? (old_l_spin_local.x() / static_cast<double>(new_inertia_diag.x())) : 0.0,
		(dof & kDofRy) != 0u ? (old_l_spin_local.y() / static_cast<double>(new_inertia_diag.y())) : 0.0,
		(dof & kDofRz) != 0u ? (old_l_spin_local.z() / static_cast<double>(new_inertia_diag.z())) : 0.0);
	const math::SimdDVec3 new_w = mask_angular_dof_ext(q.rotate(new_w_local), dof);

	if (!r_shift.is_finite() || !new_v.is_finite() || !new_w.is_finite()) {
		return ErrorCode::InvalidArgument;
	}

	const double ke_before =
		0.5 * old_mass * old_v.length_sq() +
		0.5 * math::SimdDVec3::dot(old_w_local, old_l_spin_local);
	const math::SimdDVec3 final_w_local = q.inv_rotate(new_w);
	const math::SimdDVec3 new_l_spin_local(
		(dof & kDofRx) != 0u ? (final_w_local.x() * static_cast<double>(new_inertia_diag.x())) : 0.0,
		(dof & kDofRy) != 0u ? (final_w_local.y() * static_cast<double>(new_inertia_diag.y())) : 0.0,
		(dof & kDofRz) != 0u ? (final_w_local.z() * static_cast<double>(new_inertia_diag.z())) : 0.0);
	const double ke_after =
		0.5 * new_mass_eff * new_v.length_sq() +
		0.5 * math::SimdDVec3::dot(final_w_local, new_l_spin_local);

	if (has_com_shift) {
		m_pos[slot].advance(r_shift);
	}
	m_inv_mass[slot] = new_inv_m_f;
	m_inv_inertia_diag[slot] = new_inv_i;
	m_lin_vel[slot] = new_v;
	m_ang_vel[slot] = new_w;
	(void)activate_slot(slot);

	return MassTransferResult{new_mass_d, new_v - old_v, new_w - old_w, ke_after - ke_before};
}

uint64_t BodyStore::compute_deterministic_state_hash() const noexcept {
	uint64_t hash = 0xCBF2'9CE4'8422'2325ull;
	uint64_t live_count = 0u;
	const std::size_t dense_size = m_pos.size();

	// Iterating sparse slots in ascending index order visits all live bodies strictly sorted by
	// (handle.index, handle.generation) with zero heap allocation.
	for (std::size_t i = 0u; i < m_sparse_slots.size(); ++i) {
		const SparseSlot &sparse = m_sparse_slots[i];
		if (sparse.dense >= dense_size || m_dense_to_sparse[sparse.dense] != static_cast<uint32_t>(i)) {
			continue;
		}
		const uint32_t s = sparse.dense;
		const SpacePos &p = m_pos[s];
		const math::DQuat &q = m_rot[s];
		const math::SimdDVec3 &v = m_lin_vel[s];
		const math::SimdDVec3 &w = m_ang_vel[s];

		hash_u64(hash, static_cast<uint64_t>(i));
		hash_u64(hash, static_cast<uint64_t>(sparse.generation));
		hash_u64(hash, static_cast<uint64_t>(p.cx));
		hash_u64(hash, static_cast<uint64_t>(p.cy));
		hash_u64(hash, static_cast<uint64_t>(p.cz));
		hash_f64(hash, p.lx);
		hash_f64(hash, p.ly);
		hash_f64(hash, p.lz);
		hash_f64(hash, q.x());
		hash_f64(hash, q.y());
		hash_f64(hash, q.z());
		hash_f64(hash, q.w());
		hash_f64(hash, v.x());
		hash_f64(hash, v.y());
		hash_f64(hash, v.z());
		hash_f64(hash, w.x());
		hash_f64(hash, w.y());
		hash_f64(hash, w.z());
		hash_u64(hash, static_cast<uint64_t>(m_active[s]));
		++live_count;
	}

	hash_u64(hash, live_count);
	return hash;
}

} // namespace boil::matter

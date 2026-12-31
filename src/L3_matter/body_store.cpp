// Boil Physics Engine — Layer 3 Data-Oriented SoA Body Store Implementation
// SPDX-License-Identifier: MIT

#include "L3_matter/body_store.hpp"

#include <algorithm>
#include <cmath>

namespace boil::matter {

namespace {

inline constexpr float kMinPhysicalMassOrInertia = 1.0e-6f;
inline constexpr double kMaxPhysicalMagnitude = 1.0e100;

[[nodiscard]] BOIL_FORCE_INLINE bool is_safe_vec3d(math::SimdDVec3 v) noexcept {
	return v.is_finite() &&
		std::abs(v.x()) <= kMaxPhysicalMagnitude &&
		std::abs(v.y()) <= kMaxPhysicalMagnitude &&
		std::abs(v.z()) <= kMaxPhysicalMagnitude;
}

[[nodiscard]] bool try_normalize_dquat(const math::DQuat &q, math::DQuat &out) noexcept {
	if (!q.is_finite()) {
		return false;
	}
	const double max_abs = std::max(
		std::max(std::abs(q.x()), std::abs(q.y())),
		std::max(std::abs(q.z()), std::abs(q.w())));
	if (!std::isfinite(max_abs) || max_abs <= 1.0e-12) {
		return false;
	}
	const math::DQuat scaled(q.x() / max_abs, q.y() / max_abs, q.z() / max_abs, q.w() / max_abs);
	const double len_sq = scaled.length_sq();
	if (!std::isfinite(len_sq) || len_sq <= 0.0) {
		return false;
	}
	const double len = std::sqrt(len_sq);
	out = math::DQuat(scaled.x() / len, scaled.y() / len, scaled.z() / len, scaled.w() / len);
	return out.is_finite();
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_linear_dof(
	math::SimdDVec3 v, uint8_t dof_mask) noexcept {
	return math::SimdDVec3(
		(dof_mask & kDofTx) != 0u ? v.x() : 0.0,
		(dof_mask & kDofTy) != 0u ? v.y() : 0.0,
		(dof_mask & kDofTz) != 0u ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 mask_angular_dof(
	math::SimdDVec3 v, uint8_t dof_mask) noexcept {
	return math::SimdDVec3(
		(dof_mask & kDofRx) != 0u ? v.x() : 0.0,
		(dof_mask & kDofRy) != 0u ? v.y() : 0.0,
		(dof_mask & kDofRz) != 0u ? v.z() : 0.0);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 apply_world_inv_inertia(
	const math::DQuat &rot,
	const math::SimdVec3 &inv_inertia_diag,
	math::SimdDVec3 world_vec,
	uint8_t dof_mask) noexcept {
	const math::SimdDVec3 masked_world = mask_angular_dof(world_vec, dof_mask);
	if (masked_world.length_sq() == 0.0) {
		return math::SimdDVec3::zero();
	}
	const math::SimdDVec3 local = rot.inv_rotate(masked_world);
	const math::SimdDVec3 scaled(
		local.x() * static_cast<double>(inv_inertia_diag.x()),
		local.y() * static_cast<double>(inv_inertia_diag.y()),
		local.z() * static_cast<double>(inv_inertia_diag.z()));
	return mask_angular_dof(rot.rotate(scaled), dof_mask);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdDVec3 compute_world_angular_momentum(
	const math::DQuat &rot,
	const math::SimdVec3 &inv_inertia_diag,
	math::SimdDVec3 world_omega) noexcept {
	const math::SimdDVec3 omega_b = rot.inv_rotate(world_omega);
	const double ix = (inv_inertia_diag.x() > 0.0f) ? (1.0 / static_cast<double>(inv_inertia_diag.x())) : 0.0;
	const double iy = (inv_inertia_diag.y() > 0.0f) ? (1.0 / static_cast<double>(inv_inertia_diag.y())) : 0.0;
	const double iz = (inv_inertia_diag.z() > 0.0f) ? (1.0 / static_cast<double>(inv_inertia_diag.z())) : 0.0;
	return rot.rotate(math::SimdDVec3(ix * omega_b.x(), iy * omega_b.y(), iz * omega_b.z()));
}

[[nodiscard]] Result<void> validate_body_desc(const BodyCreateDesc &desc) noexcept {
	if (!desc.position.is_finite() ||
	    !is_safe_vec3d(math::SimdDVec3(desc.position.lx, desc.position.ly, desc.position.lz))) {
		return ErrorCode::InvalidArgument;
	}
	math::DQuat norm_rot = math::DQuat::identity();
	if (!try_normalize_dquat(desc.rotation, norm_rot)) {
		return ErrorCode::InvalidArgument;
	}
	if (!is_safe_vec3d(desc.linear_velocity) || !is_safe_vec3d(desc.angular_velocity)) {
		return ErrorCode::InvalidArgument;
	}
	if (!std::isfinite(desc.linear_damping) || desc.linear_damping < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	if (!std::isfinite(desc.angular_damping) || desc.angular_damping < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	if (!is_safe_vec3d(desc.internal_angular_momentum)) {
		return ErrorCode::InvalidArgument;
	}
	if (!std::isfinite(desc.initial_surface_temp_k) || desc.initial_surface_temp_k < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	return validate_mass_properties(desc.motion_type, desc.dof_mask, desc.mass, desc.inertia_diag);
}

} // namespace

Result<void> validate_mass_properties(
	MotionType motion_type,
	uint8_t dof_mask,
	float mass,
	math::SimdVec3 inertia_diag) noexcept {
	if (motion_type != MotionType::Dynamic) {
		return Result<void>::success();
	}

	const uint8_t masked_dof = static_cast<uint8_t>(dof_mask & kDofAll);
	if (!std::isfinite(mass)) {
		return ErrorCode::InvalidArgument;
	}
	if ((masked_dof & kDofTranslationMask) != 0u) {
		if (mass < kMinPhysicalMassOrInertia || !std::isfinite(1.0f / mass)) {
			return ErrorCode::InvalidArgument;
		}
	} else if (mass < 0.0f) {
		return ErrorCode::InvalidArgument;
	}

	const uint8_t rot_dofs = static_cast<uint8_t>(masked_dof & kDofRotationMask);
	if (rot_dofs == 0u) {
		return Result<void>::success();
	}

	const float ix = inertia_diag.x();
	const float iy = inertia_diag.y();
	const float iz = inertia_diag.z();

	if ((rot_dofs & kDofRx) != 0u && (!std::isfinite(ix) || ix < kMinPhysicalMassOrInertia || !std::isfinite(1.0f / ix))) {
		return ErrorCode::InvalidArgument;
	}
	if ((rot_dofs & kDofRy) != 0u && (!std::isfinite(iy) || iy < kMinPhysicalMassOrInertia || !std::isfinite(1.0f / iy))) {
		return ErrorCode::InvalidArgument;
	}
	if ((rot_dofs & kDofRz) != 0u && (!std::isfinite(iz) || iz < kMinPhysicalMassOrInertia || !std::isfinite(1.0f / iz))) {
		return ErrorCode::InvalidArgument;
	}

	// Enforce principal-moment triangle inequality when all three rotational axes are unlocked (MSP-10).
	if (rot_dofs == kDofRotationMask) {
		const double dix = static_cast<double>(ix);
		const double diy = static_cast<double>(iy);
		const double diz = static_cast<double>(iz);
		const double max_i = std::max(dix, std::max(diy, diz));
		const double eps = 1.0e-5 * max_i;
		if ((dix + diy + eps) < diz || (diy + diz + eps) < dix || (diz + dix + eps) < diy) {
			return ErrorCode::InvalidArgument;
		}
	}

	return Result<void>::success();
}

ErrorCode BodyStore::reserve(std::size_t new_capacity) noexcept {
	if (new_capacity > kInvalidIndex) {
		return ErrorCode::OutOfCapacity;
	}
	ErrorCode err = ErrorCode::Ok;
	for_each_dense_column([&](auto &buf) noexcept {
		if (err == ErrorCode::Ok) {
			err = buf.try_reserve(new_capacity);
		}
	});
	if (err != ErrorCode::Ok) return err;
	if ((err = m_active_slots.try_reserve(new_capacity)) != ErrorCode::Ok) return err;
	return m_sparse_slots.try_reserve(new_capacity);
}

ErrorCode BodyStore::ensure_capacity(std::size_t needed) noexcept {
	if (needed > kInvalidIndex) {
		return ErrorCode::OutOfCapacity;
	}
	if (needed <= m_pos.capacity() && needed <= m_active_slots.capacity() && needed <= m_sparse_slots.capacity()) {
		return ErrorCode::Ok;
	}
	std::size_t next_cap = (m_pos.capacity() == 0u) ? 16u : m_pos.capacity();
	while (next_cap < needed) {
		if (next_cap > static_cast<std::size_t>(kInvalidIndex) / 2u) {
			next_cap = kInvalidIndex;
			break;
		}
		next_cap *= 2u;
	}
	return reserve(next_cap);
}

BodyHandle BodyStore::create_unchecked_reserved(const BodyCreateDesc &desc) noexcept {
	const uint32_t slot = static_cast<uint32_t>(m_pos.size());
	uint32_t sparse_idx = kInvalidIndex;
	if (m_free_head != kInvalidIndex) {
		sparse_idx = m_free_head;
		m_free_head = m_sparse_slots[sparse_idx].dense;
	} else {
		sparse_idx = static_cast<uint32_t>(m_sparse_slots.size());
		(void)m_sparse_slots.try_push_back(SparseSlot{});
	}

	const uint8_t dof = static_cast<uint8_t>(desc.dof_mask & kDofAll);
	const bool is_dynamic = desc.motion_type == MotionType::Dynamic;
	const bool is_static = desc.motion_type == MotionType::Static;

	SpacePos canonical_pos = desc.position;
	canonical_pos.canonicalize();
	math::DQuat norm_rot = math::DQuat::identity();
	(void)try_normalize_dquat(desc.rotation, norm_rot);

	const math::SimdDVec3 init_lin = is_static ? math::SimdDVec3::zero() : mask_linear_dof(desc.linear_velocity, dof);
	const math::SimdDVec3 init_ang = is_static ? math::SimdDVec3::zero() : mask_angular_dof(desc.angular_velocity, dof);

	const float inv_mass = (is_dynamic && (dof & kDofTranslationMask) != 0u) ? (1.0f / desc.mass) : 0.0f;
	const math::SimdVec3 inv_inertia = is_dynamic
		? math::SimdVec3(
			(dof & kDofRx) != 0u ? (1.0f / desc.inertia_diag.x()) : 0.0f,
			(dof & kDofRy) != 0u ? (1.0f / desc.inertia_diag.y()) : 0.0f,
			(dof & kDofRz) != 0u ? (1.0f / desc.inertia_diag.z()) : 0.0f)
		: math::SimdVec3::zero();

	(void)m_pos.try_push_back(canonical_pos);
	(void)m_rot.try_push_back(norm_rot);
	(void)m_lin_vel.try_push_back(init_lin);
	(void)m_ang_vel.try_push_back(init_ang);
	(void)m_force.try_push_back(math::SimdDVec3::zero());
	(void)m_torque.try_push_back(math::SimdDVec3::zero());
	(void)m_inv_mass.try_push_back(inv_mass);
	(void)m_inv_inertia_diag.try_push_back(inv_inertia);
	(void)m_linear_damping.try_push_back(is_dynamic ? desc.linear_damping : 0.0f);
	(void)m_angular_damping.try_push_back(is_dynamic ? desc.angular_damping : 0.0f);
	(void)m_motion_type.try_push_back(static_cast<uint8_t>(desc.motion_type));
	(void)m_motion_quality.try_push_back(static_cast<uint8_t>(desc.quality));
	(void)m_dof_mask.try_push_back(dof);
	(void)m_active.try_push_back(0u);
	(void)m_world_bounds.try_push_back(AABB64::empty());
	(void)m_shape.try_push_back(desc.shape);
	(void)m_frame.try_push_back(desc.frame);
	(void)m_material.try_push_back(desc.material);
	(void)m_layer.try_push_back(desc.layer);
	(void)m_mask.try_push_back(desc.mask);
	(void)m_collision_group.try_push_back(desc.collision_group);
	(void)m_internal_ang_mom.try_push_back(is_static ? math::SimdDVec3::zero() : desc.internal_angular_momentum);
	(void)m_proper_time.try_push_back(0.0);
	(void)m_surface_temp_k.try_push_back(desc.initial_surface_temp_k);
	(void)m_solver_overrides.try_push_back(
		pack_solver_overrides(desc.min_velocity_iters, desc.min_position_iters, desc.min_substeps));
	(void)m_user_data.try_push_back(desc.user_data);
	(void)m_sleep_timer.try_push_back(0.0f);
	(void)m_island_id.try_push_back(kInvalidIndex);
	(void)m_dense_to_sparse.try_push_back(sparse_idx);
	(void)m_active_index_in_list.try_push_back(kInvalidIndex);

	SparseSlot &sparse = m_sparse_slots[sparse_idx];
	sparse.dense = slot;

	if (desc.start_active && !is_static) {
		(void)activate_slot(slot);
	}

	return BodyHandle::make(sparse_idx, sparse.generation);
}

Result<BodyHandle> BodyStore::create(const BodyCreateDesc &desc) noexcept {
	if (const Result<void> valid = validate_body_desc(desc); !valid.ok()) {
		return valid.error();
	}
	if (const ErrorCode err = ensure_capacity(m_pos.size() + 1u); err != ErrorCode::Ok) {
		return err;
	}
	return create_unchecked_reserved(desc);
}

Result<void> BodyStore::create_batch(
	std::span<const BodyCreateDesc> descs,
	std::span<BodyHandle> out_handles) noexcept {
	if (out_handles.size() < descs.size()) {
		return ErrorCode::InvalidArgument;
	}
	if (descs.empty()) {
		return Result<void>::success();
	}
	for (const BodyCreateDesc &desc : descs) {
		if (const Result<void> valid = validate_body_desc(desc); !valid.ok()) {
			return valid.error();
		}
	}
	if (descs.size() > static_cast<std::size_t>(kInvalidIndex) - m_pos.size()) {
		return ErrorCode::OutOfCapacity;
	}
	if (const ErrorCode err = ensure_capacity(m_pos.size() + descs.size()); err != ErrorCode::Ok) {
		return err;
	}
	for (std::size_t i = 0u; i < descs.size(); ++i) {
		out_handles[i] = create_unchecked_reserved(descs[i]);
	}
	return Result<void>::success();
}

bool BodyStore::destroy(BodyHandle handle) noexcept {
	if (!is_alive(handle)) {
		return false;
	}
	const uint32_t sparse_idx = handle.index;
	SparseSlot &dead_sparse = m_sparse_slots[sparse_idx];
	const uint32_t dead_slot = dead_sparse.dense;
	const uint32_t last_slot = static_cast<uint32_t>(m_pos.size() - 1u);

	deactivate_slot(dead_slot);

	if (dead_slot != last_slot) {
		for_each_dense_column([dead_slot, last_slot](auto &buf) noexcept {
			buf[dead_slot] = buf[last_slot];
		});
		const uint32_t moved_sparse = m_dense_to_sparse[dead_slot];
		m_sparse_slots[moved_sparse].dense = dead_slot;
		if (m_active[dead_slot] != 0u) {
			const uint32_t active_idx = m_active_index_in_list[dead_slot];
			m_active_slots[active_idx] = dead_slot;
		}
	}

	for_each_dense_column([](auto &buf) noexcept { buf.pop_back(); });

	dead_sparse.generation = next_generation(dead_sparse.generation);
	dead_sparse.dense = m_free_head;
	m_free_head = sparse_idx;
	return true;
}

void BodyStore::clear() noexcept {
	for_each_dense_column([](auto &buf) noexcept { buf.clear(); });
	m_active_slots.clear();

	m_free_head = kInvalidIndex;
	for (std::size_t i = m_sparse_slots.size(); i > 0u; --i) {
		const uint32_t idx = static_cast<uint32_t>(i - 1u);
		m_sparse_slots[idx].generation = next_generation(m_sparse_slots[idx].generation);
		m_sparse_slots[idx].dense = m_free_head;
		m_free_head = idx;
	}
}

bool BodyStore::is_alive(BodyHandle handle) const noexcept {
	if (!handle.is_valid() || handle.index >= m_sparse_slots.size()) {
		return false;
	}
	const SparseSlot &sparse = m_sparse_slots[handle.index];
	if (sparse.generation != handle.generation) {
		return false;
	}
	return sparse.dense < m_pos.size() && m_dense_to_sparse[sparse.dense] == handle.index;
}

uint32_t BodyStore::slot_of(BodyHandle handle) const noexcept {
	if (!is_alive(handle)) {
		return kInvalidIndex;
	}
	return m_sparse_slots[handle.index].dense;
}

BodyHandle BodyStore::handle_at_slot(uint32_t slot) const noexcept {
	if (slot >= m_dense_to_sparse.size()) {
		return BodyHandle::invalid();
	}
	const uint32_t sparse_idx = m_dense_to_sparse[slot];
	return BodyHandle::make(sparse_idx, m_sparse_slots[sparse_idx].generation);
}

bool BodyStore::activate_slot(uint32_t slot) noexcept {
	if (m_motion_type[slot] == static_cast<uint8_t>(MotionType::Static)) {
		return false;
	}
	if (m_active[slot] != 0u) {
		return true;
	}
	const uint32_t active_idx = static_cast<uint32_t>(m_active_slots.size());
	if (m_active_slots.try_push_back(slot) != ErrorCode::Ok) {
		return false;
	}
	m_active[slot] = 1u;
	m_active_index_in_list[slot] = active_idx;
	m_sleep_timer[slot] = 0.0f;
	return true;
}

void BodyStore::deactivate_slot(uint32_t slot) noexcept {
	if (m_active[slot] == 0u) {
		return;
	}
	const uint32_t active_idx = m_active_index_in_list[slot];
	const uint32_t last_idx = static_cast<uint32_t>(m_active_slots.size() - 1u);
	if (active_idx != last_idx) {
		const uint32_t moved_slot = m_active_slots[last_idx];
		m_active_slots[active_idx] = moved_slot;
		m_active_index_in_list[moved_slot] = active_idx;
	}
	m_active_slots.pop_back();
	m_active[slot] = 0u;
	m_active_index_in_list[slot] = kInvalidIndex;
}

bool BodyStore::activate(BodyHandle handle) noexcept {
	const uint32_t slot = slot_of(handle);
	if (slot == kInvalidIndex) {
		return false;
	}
	return activate_slot(slot);
}

bool BodyStore::deactivate(BodyHandle handle) noexcept {
	const uint32_t slot = slot_of(handle);
	if (slot == kInvalidIndex) {
		return false;
	}
	deactivate_slot(slot);
	return true;
}

bool BodyStore::is_active(BodyHandle handle) const noexcept {
	const uint32_t slot = slot_of(handle);
	return slot != kInvalidIndex && m_active[slot] != 0u;
}

bool BodyStore::set_collision_group(BodyHandle handle, uint32_t group) noexcept {
	const uint32_t slot = slot_of(handle);
	if (slot == kInvalidIndex) {
		return false;
	}
	m_collision_group[slot] = group;
	return true;
}

bool BodyStore::apply_force(BodyHandle handle, math::SimdDVec3 force, bool wake) noexcept {
	const uint32_t slot = slot_of(handle);
	if (slot == kInvalidIndex || m_motion_type[slot] != static_cast<uint8_t>(MotionType::Dynamic) || !is_safe_vec3d(force)) {
		return false;
	}
	const math::SimdDVec3 masked = mask_linear_dof(force, m_dof_mask[slot]);
	if (masked.length_sq() == 0.0) {
		return true;
	}
	const math::SimdDVec3 next = m_force[slot] + masked;
	if (!next.is_finite()) {
		return false;
	}
	m_force[slot] = next;
	if (wake) {
		(void)activate_slot(slot);
	}
	return true;
}

bool BodyStore::apply_torque(BodyHandle handle, math::SimdDVec3 torque, bool wake) noexcept {
	const uint32_t slot = slot_of(handle);
	if (slot == kInvalidIndex || m_motion_type[slot] != static_cast<uint8_t>(MotionType::Dynamic) || !is_safe_vec3d(torque)) {
		return false;
	}
	const math::SimdDVec3 masked = mask_angular_dof(torque, m_dof_mask[slot]);
	if (masked.length_sq() == 0.0) {
		return true;
	}
	const math::SimdDVec3 next = m_torque[slot] + masked;
	if (!next.is_finite()) {
		return false;
	}
	m_torque[slot] = next;
	if (wake) {
		(void)activate_slot(slot);
	}
	return true;
}

bool BodyStore::apply_impulse(BodyHandle handle, math::SimdDVec3 impulse, bool wake) noexcept {
	const uint32_t slot = slot_of(handle);
	if (slot == kInvalidIndex || m_motion_type[slot] != static_cast<uint8_t>(MotionType::Dynamic) || !is_safe_vec3d(impulse)) {
		return false;
	}
	const double inv_m = static_cast<double>(m_inv_mass[slot]);
	const math::SimdDVec3 dv = mask_linear_dof(impulse * inv_m, m_dof_mask[slot]);
	if (!dv.is_finite()) {
		return false;
	}
	if (dv.length_sq() == 0.0) {
		return true;
	}
	const math::SimdDVec3 next = m_lin_vel[slot] + dv;
	if (!next.is_finite()) {
		return false;
	}
	m_lin_vel[slot] = next;
	if (wake) {
		(void)activate_slot(slot);
	}
	return true;
}

bool BodyStore::apply_impulse_at_offset(
	BodyHandle handle,
	math::SimdDVec3 impulse,
	math::SimdDVec3 world_offset_from_com,
	bool wake) noexcept {
	const uint32_t slot = slot_of(handle);
	if (slot == kInvalidIndex || m_motion_type[slot] != static_cast<uint8_t>(MotionType::Dynamic) ||
	    !is_safe_vec3d(impulse) || !is_safe_vec3d(world_offset_from_com)) {
		return false;
	}
	const uint8_t dof = m_dof_mask[slot];
	const double inv_m = static_cast<double>(m_inv_mass[slot]);
	const math::SimdDVec3 dv = mask_linear_dof(impulse * inv_m, dof);
	const math::SimdDVec3 ang_impulse = math::SimdDVec3::cross(world_offset_from_com, impulse);
	if (!dv.is_finite() || !ang_impulse.is_finite()) {
		return false;
	}
	const math::SimdDVec3 domega = apply_world_inv_inertia(m_rot[slot], m_inv_inertia_diag[slot], ang_impulse, dof);
	if (!domega.is_finite()) {
		return false;
	}

	if (dv.length_sq() == 0.0 && domega.length_sq() == 0.0) {
		return true;
	}
	const math::SimdDVec3 next_v = m_lin_vel[slot] + dv;
	const math::SimdDVec3 next_w = m_ang_vel[slot] + domega;
	if (!next_v.is_finite() || !next_w.is_finite()) {
		return false;
	}
	m_lin_vel[slot] = next_v;
	m_ang_vel[slot] = next_w;
	if (wake) {
		(void)activate_slot(slot);
	}
	return true;
}

void BodyStore::integrate_active_free_motion(double dt, math::SimdDVec3 uniform_gravity) noexcept {
	if (!std::isfinite(dt) || dt <= 0.0 || !uniform_gravity.is_finite()) {
		return;
	}

	const uint32_t *BOIL_RESTRICT active = m_active_slots.data();
	const std::size_t count = m_active_slots.size();

	SpacePos *BOIL_RESTRICT pos = m_pos.data();
	math::DQuat *BOIL_RESTRICT rot = m_rot.data();
	math::SimdDVec3 *BOIL_RESTRICT lin_vel = m_lin_vel.data();
	math::SimdDVec3 *BOIL_RESTRICT ang_vel = m_ang_vel.data();
	math::SimdDVec3 *BOIL_RESTRICT force = m_force.data();
	math::SimdDVec3 *BOIL_RESTRICT torque = m_torque.data();
	const float *BOIL_RESTRICT inv_mass = m_inv_mass.data();
	const math::SimdVec3 *BOIL_RESTRICT inv_inertia = m_inv_inertia_diag.data();
	const float *BOIL_RESTRICT lin_damp = m_linear_damping.data();
	const float *BOIL_RESTRICT ang_damp = m_angular_damping.data();
	const math::SimdDVec3 *BOIL_RESTRICT internal_ang_mom = m_internal_ang_mom.data();
	const uint8_t *BOIL_RESTRICT motion_type = m_motion_type.data();
	const uint8_t *BOIL_RESTRICT dof_mask = m_dof_mask.data();

	const double half_dt = 0.5 * dt;

	for (std::size_t i = 0u; i < count; ++i) {
		const uint32_t s = active[i];
		const uint8_t mtype = motion_type[s];
		if (mtype == static_cast<uint8_t>(MotionType::Static)) {
			continue;
		}

		const uint8_t dof = dof_mask[s];
		if (mtype == static_cast<uint8_t>(MotionType::Kinematic)) {
			const math::SimdDVec3 v = mask_linear_dof(lin_vel[s], dof);
			const math::SimdDVec3 w = mask_angular_dof(ang_vel[s], dof);
			pos[s].advance(v * dt);
			rot[s] = rot[s].integrate_angular_velocity(w, dt);
			lin_vel[s] = v;
			ang_vel[s] = w;
			continue;
		}

		// Dynamic body: Strang-split exponential damping + symplectic kick-drift-kick.
		const double inv_m = static_cast<double>(inv_mass[s]);
		const math::SimdDVec3 lin_accel = (inv_m > 0.0)
			? mask_linear_dof(uniform_gravity + force[s] * inv_m, dof)
			: math::SimdDVec3::zero();
		const double ld_rate = static_cast<double>(lin_damp[s]);
		const double lin_half_damp = (ld_rate > 0.0) ? std::exp(-ld_rate * half_dt) : 1.0;

		math::SimdDVec3 v = mask_linear_dof(lin_vel[s], dof) * lin_half_damp;
		v += lin_accel * half_dt;
		pos[s].advance(v * dt);
		v += lin_accel * half_dt;
		v *= lin_half_damp;
		lin_vel[s] = mask_linear_dof(v, dof);

		// Rotational kick-drift-kick using conserved world-space angular momentum when all 3 axes are unlocked.
		const math::SimdVec3 inv_i = inv_inertia[s];
		const math::SimdDVec3 tau = mask_angular_dof(torque[s], dof);
		const double ad_rate = static_cast<double>(ang_damp[s]);
		const double ang_half_damp = (ad_rate > 0.0) ? std::exp(-ad_rate * half_dt) : 1.0;
		const uint8_t rot_dofs = static_cast<uint8_t>(dof & kDofRotationMask);

		math::DQuat q = rot[s];
		math::SimdDVec3 w = mask_angular_dof(ang_vel[s], dof);
		if (rot_dofs == kDofRotationMask) {
			const math::SimdDVec3 l_int = internal_ang_mom[s];
			const bool has_rotor = l_int.length_sq() > 0.0;
			w *= ang_half_damp;
			math::SimdDVec3 ang_mom = compute_world_angular_momentum(q, inv_i, w) + tau * half_dt;
			if (has_rotor) {
				ang_mom += q.rotate(l_int);
			}
			w = apply_world_inv_inertia(q, inv_i, has_rotor ? (ang_mom - q.rotate(l_int)) : ang_mom, dof);
			const math::DQuat q_mid = q.integrate_angular_velocity(w, half_dt);
			const math::SimdDVec3 w_mid = apply_world_inv_inertia(
				q_mid, inv_i, has_rotor ? (ang_mom - q_mid.rotate(l_int)) : ang_mom, dof);
			q = q.integrate_angular_velocity(w_mid, dt);
			ang_mom += tau * half_dt;
			w = apply_world_inv_inertia(
				q, inv_i, has_rotor ? (ang_mom - q.rotate(l_int)) : ang_mom, dof) * ang_half_damp;
			ang_vel[s] = mask_angular_dof(w, dof);
			rot[s] = q;
		} else if (rot_dofs != 0u) {
			const math::SimdDVec3 ang_accel = apply_world_inv_inertia(q, inv_i, tau, dof);
			w *= ang_half_damp;
			w += ang_accel * half_dt;
			q = q.integrate_angular_velocity(w, dt);
			w += ang_accel * half_dt;
			w *= ang_half_damp;
			ang_vel[s] = mask_angular_dof(w, dof);
			rot[s] = q;
		} else {
			ang_vel[s] = math::SimdDVec3::zero();
		}

		force[s] = math::SimdDVec3::zero();
		torque[s] = math::SimdDVec3::zero();
	}
}

Result<MassTransferResult> BodyStore::capture_mass_packet(
	BodyHandle handle,
	double packet_mass,
	math::SimdDVec3 packet_velocity,
	math::SimdDVec3 world_offset_from_com) noexcept {
	const uint32_t slot = slot_of(handle);
	if (slot == kInvalidIndex) {
		return ErrorCode::InvalidHandle;
	}
	if (m_motion_type[slot] != static_cast<uint8_t>(MotionType::Dynamic) || m_inv_mass[slot] <= 0.0f) {
		return ErrorCode::InvalidState;
	}
	if (!std::isfinite(packet_mass) || packet_mass <= 0.0 ||
	    !packet_velocity.is_finite() || !world_offset_from_com.is_finite()) {
		return ErrorCode::InvalidArgument;
	}

	const uint8_t dof = m_dof_mask[slot];
	const double old_mass = 1.0 / static_cast<double>(m_inv_mass[slot]);
	const double new_mass = old_mass + packet_mass;
	if (!std::isfinite(new_mass) || new_mass <= 0.0) {
		return ErrorCode::InvalidArgument;
	}

	const math::DQuat q = m_rot[slot];
	const math::SimdDVec3 old_v = m_lin_vel[slot];
	const math::SimdDVec3 old_w = m_ang_vel[slot];
	const math::SimdVec3 old_inv_i = m_inv_inertia_diag[slot];
	const math::SimdDVec3 old_l = compute_world_angular_momentum(q, old_inv_i, old_w);

	const double ke_before =
		0.5 * old_mass * old_v.length_sq() +
		0.5 * math::SimdDVec3::dot(old_w, old_l) +
		0.5 * packet_mass * packet_velocity.length_sq();

	const math::SimdDVec3 delta_v = mask_linear_dof((packet_velocity - old_v) * (packet_mass / new_mass), dof);
	const math::SimdDVec3 new_v = old_v + delta_v;

	// Add the packet's diagonal parallel-axis inertia contribution in body frame (always preserves triangle inequality).
	math::SimdVec3 new_inv_i = old_inv_i;
	if (world_offset_from_com.length_sq() > 0.0) {
		const math::SimdDVec3 r_local = q.inv_rotate(world_offset_from_com);
		const double rx2 = r_local.x() * r_local.x();
		const double ry2 = r_local.y() * r_local.y();
		const double rz2 = r_local.z() * r_local.z();
		const double new_ix = (old_inv_i.x() > 0.0f) ? (1.0 / static_cast<double>(old_inv_i.x()) + packet_mass * (ry2 + rz2)) : 0.0;
		const double new_iy = (old_inv_i.y() > 0.0f) ? (1.0 / static_cast<double>(old_inv_i.y()) + packet_mass * (rx2 + rz2)) : 0.0;
		const double new_iz = (old_inv_i.z() > 0.0f) ? (1.0 / static_cast<double>(old_inv_i.z()) + packet_mass * (rx2 + ry2)) : 0.0;
		new_inv_i = math::SimdVec3(
			(new_ix > 0.0) ? static_cast<float>(1.0 / new_ix) : 0.0f,
			(new_iy > 0.0) ? static_cast<float>(1.0 / new_iy) : 0.0f,
			(new_iz > 0.0) ? static_cast<float>(1.0 / new_iz) : 0.0f);
	}

	const math::SimdDVec3 rel_ang_impulse = math::SimdDVec3::cross(world_offset_from_com, (packet_velocity - new_v) * packet_mass);
	const math::SimdDVec3 new_l = old_l + mask_angular_dof(rel_ang_impulse, dof);
	const math::SimdDVec3 new_w = (world_offset_from_com.length_sq() > 0.0)
		? apply_world_inv_inertia(q, new_inv_i, new_l, dof)
		: old_w;
	const math::SimdDVec3 delta_w = new_w - old_w;

	const math::SimdDVec3 check_l = compute_world_angular_momentum(q, new_inv_i, new_w);
	const double ke_after =
		0.5 * new_mass * new_v.length_sq() +
		0.5 * math::SimdDVec3::dot(new_w, check_l);

	m_inv_mass[slot] = static_cast<float>(1.0 / new_mass);
	m_inv_inertia_diag[slot] = new_inv_i;
	m_lin_vel[slot] = new_v;
	m_ang_vel[slot] = new_w;
	(void)activate_slot(slot);

	return MassTransferResult{new_mass, delta_v, delta_w, ke_after - ke_before};
}

Result<MassTransferResult> BodyStore::eject_mass_packet(
	BodyHandle handle,
	double packet_mass,
	math::SimdDVec3 packet_velocity,
	math::SimdDVec3 world_offset_from_com) noexcept {
	const uint32_t slot = slot_of(handle);
	if (slot == kInvalidIndex) {
		return ErrorCode::InvalidHandle;
	}
	if (m_motion_type[slot] != static_cast<uint8_t>(MotionType::Dynamic) || m_inv_mass[slot] <= 0.0f) {
		return ErrorCode::InvalidState;
	}
	if (!std::isfinite(packet_mass) || packet_mass <= 0.0 ||
	    !packet_velocity.is_finite() || !world_offset_from_com.is_finite()) {
		return ErrorCode::InvalidArgument;
	}

	const double old_mass = 1.0 / static_cast<double>(m_inv_mass[slot]);
	const double new_mass = old_mass - packet_mass;
	if (!std::isfinite(new_mass) || new_mass <= 0.0) {
		return ErrorCode::InvalidArgument;
	}

	const uint8_t dof = m_dof_mask[slot];
	const math::DQuat q = m_rot[slot];
	const math::SimdDVec3 old_v = m_lin_vel[slot];
	const math::SimdDVec3 old_w = m_ang_vel[slot];
	const math::SimdVec3 inv_i = m_inv_inertia_diag[slot];
	const math::SimdDVec3 old_l = compute_world_angular_momentum(q, inv_i, old_w);

	const double ke_before =
		0.5 * old_mass * old_v.length_sq() +
		0.5 * math::SimdDVec3::dot(old_w, old_l);

	const math::SimdDVec3 new_v_raw = (old_v * old_mass - packet_velocity * packet_mass) / new_mass;
	const math::SimdDVec3 delta_v = mask_linear_dof(new_v_raw - old_v, dof);
	const math::SimdDVec3 new_v = old_v + delta_v;

	const math::SimdDVec3 recoil_ang_impulse = -math::SimdDVec3::cross(world_offset_from_com, packet_velocity * packet_mass);
	const math::SimdDVec3 delta_w = apply_world_inv_inertia(q, inv_i, recoil_ang_impulse, dof);
	const math::SimdDVec3 new_w = old_w + delta_w;

	const math::SimdDVec3 new_l = compute_world_angular_momentum(q, inv_i, new_w);
	const double ke_after =
		0.5 * new_mass * new_v.length_sq() +
		0.5 * math::SimdDVec3::dot(new_w, new_l) +
		0.5 * packet_mass * packet_velocity.length_sq();

	m_inv_mass[slot] = static_cast<float>(1.0 / new_mass);
	m_lin_vel[slot] = new_v;
	m_ang_vel[slot] = new_w;
	(void)activate_slot(slot);

	return MassTransferResult{new_mass, delta_v, delta_w, ke_after - ke_before};
}

} // namespace boil::matter

// Boil Physics Engine — Layer 3 Physics Material Table & Symmetric Pair Combiner
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace boil::matter {

struct PhysicsMaterial {
	float friction_static = 0.5f;
	float friction_kinetic = 0.45f;
	float restitution = 0.0f;
	float density = 1000.0f;
	float hardness = 1.0e5f;
	float compaction = 0.2f;
	float angle_of_repose_rad = 0.55f;
	float drag_coeff = 0.47f;
	float friction_rolling = 0.0f; ///< Length-scaled rolling resistance coefficient (m): tau_roll_max = friction_rolling * lambda_n_total
	float friction_spin = 0.0f;    ///< Torsional/drilling friction lever arm (m): tau_spin_max = friction_spin * lambda_n_total

	[[nodiscard]] constexpr bool operator==(const PhysicsMaterial &) const noexcept = default;
};

struct CombinedMaterial {
	float friction_static = 0.5f;
	float friction_kinetic = 0.45f;
	float restitution = 0.0f;
	float friction_rolling = 0.0f;
	float friction_spin = 0.0f;

	[[nodiscard]] constexpr bool operator==(const CombinedMaterial &) const noexcept = default;
};

[[nodiscard]] inline bool validate_material(const PhysicsMaterial &desc) noexcept {
	const bool all_finite =
		std::isfinite(desc.friction_static) &&
		std::isfinite(desc.friction_kinetic) &&
		std::isfinite(desc.restitution) &&
		std::isfinite(desc.density) &&
		std::isfinite(desc.hardness) &&
		std::isfinite(desc.compaction) &&
		std::isfinite(desc.angle_of_repose_rad) &&
		std::isfinite(desc.drag_coeff) &&
		std::isfinite(desc.friction_rolling) &&
		std::isfinite(desc.friction_spin);
	if (!all_finite) {
		return false;
	}
	if (desc.friction_static < 0.0f || desc.friction_kinetic < 0.0f ||
	    desc.friction_rolling < 0.0f || desc.friction_spin < 0.0f) {
		return false;
	}
	if (desc.restitution < 0.0f || desc.restitution > 1.0f) {
		return false;
	}
	if (desc.density <= 0.0f) {
		return false;
	}
	if (desc.hardness < 0.0f || desc.compaction < 0.0f ||
	    desc.angle_of_repose_rad < 0.0f || desc.drag_coeff < 0.0f) {
		return false;
	}
	return true;
}

/// Contiguous physics material registry with a default material at ID 0 and
/// strictly order-invariant pair combination (CNT-20: combine(a, b) == combine(b, a)).
class MaterialTable {
public:
	MaterialTable() noexcept {
		(void)m_materials.try_push_back(m_default_material);
	}

	[[nodiscard]] ErrorCode reserve(std::size_t capacity) noexcept {
		if (capacity > kInvalidIndex) {
			return ErrorCode::OutOfCapacity;
		}
		return m_materials.try_reserve(capacity);
	}

	[[nodiscard]] Result<MaterialId> register_material(const PhysicsMaterial &desc) noexcept {
		if (!validate_material(desc)) {
			return ErrorCode::InvalidArgument;
		}
		if (m_materials.empty()) {
			if (const ErrorCode err = m_materials.try_push_back(m_default_material); err != ErrorCode::Ok) {
				return err;
			}
		}
		if (m_materials.size() >= kInvalidIndex) {
			return ErrorCode::OutOfCapacity;
		}
		const MaterialId id = static_cast<MaterialId>(m_materials.size());
		if (const ErrorCode err = m_materials.try_push_back(desc); err != ErrorCode::Ok) {
			return err;
		}
		return id;
	}

	[[nodiscard]] Result<void> update_material(MaterialId id, const PhysicsMaterial &desc) noexcept {
		if (!validate_material(desc)) {
			return ErrorCode::InvalidArgument;
		}
		if (id >= m_materials.size()) {
			return ErrorCode::NotFound;
		}
		m_materials[id] = desc;
		if (id == kDefaultMaterialId) {
			m_default_material = desc;
		}
		return Result<void>::success();
	}

	[[nodiscard]] bool is_valid(MaterialId id) const noexcept {
		return id < m_materials.size();
	}

	[[nodiscard]] const PhysicsMaterial &get(MaterialId id) const noexcept {
		return (id < m_materials.size()) ? m_materials[id] : m_default_material;
	}

	[[nodiscard]] const PhysicsMaterial *find(MaterialId id) const noexcept {
		return (id < m_materials.size()) ? &m_materials[id] : nullptr;
	}

	[[nodiscard]] const PhysicsMaterial &default_material() const noexcept {
		return get(kDefaultMaterialId);
	}

	/// Strictly symmetric pair combination: geometric mean for friction, max for restitution (CNT-20).
	/// Canonicalizes index order before reading so combine(a, b) and combine(b, a) are bit-identical.
	[[nodiscard]] CombinedMaterial combine(MaterialId a, MaterialId b) const noexcept {
		if (b < a) {
			const MaterialId tmp = a;
			a = b;
			b = tmp;
		}
		const PhysicsMaterial &ma = get(a);
		const PhysicsMaterial &mb = get(b);
		const float mu_s = std::sqrt(ma.friction_static * mb.friction_static);
		const float mu_k = std::min(std::sqrt(ma.friction_kinetic * mb.friction_kinetic), mu_s);
		return CombinedMaterial{
			mu_s,
			mu_k,
			(ma.restitution >= mb.restitution) ? ma.restitution : mb.restitution,
			std::max(ma.friction_rolling, mb.friction_rolling),
			std::max(ma.friction_spin, mb.friction_spin),
		};
	}

	void clear() noexcept {
		m_materials.clear();
		(void)m_materials.try_push_back(m_default_material);
	}

	[[nodiscard]] std::span<const PhysicsMaterial> span() const noexcept {
		return m_materials.span();
	}

	[[nodiscard]] std::size_t size() const noexcept {
		return m_materials.size();
	}

	[[nodiscard]] bool empty() const noexcept {
		return m_materials.empty();
	}

private:
	PhysicsMaterial m_default_material{};
	core::AlignedBuffer<PhysicsMaterial, BOIL_SIMD_ALIGN> m_materials;
};

} // namespace boil::matter

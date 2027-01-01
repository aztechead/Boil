// Boil Physics Engine — Layer 5A BFS Level-Parallel Shock Propagation
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>

#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L3_matter/exchange_buffers.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace boil::rigid {

struct CompiledContactConstraint;

/// BFS level-stratified, cache-local shock propagation solver.
/// Fuses geometric support discovery (m_supported[]) with bottom-up level-parallel
/// relaxation, precomputing inv_k_up once per contact point and skipping Pass 1 for
/// single-support bodies whose sole lower-level manifold is already converged.
class ContactShockProp {
public:
	ContactShockProp() noexcept = default;

	void reset() noexcept {
		m_active = false;
		m_supported_valid = false;
	}

	void invalidate_active() noexcept {
		m_active = false;
	}

	[[nodiscard]] bool has_valid_supported(
		std::span<const matter::LocalSolverBody> bodies,
		std::span<const CompiledContactConstraint> compiled,
		std::size_t supported_size) const noexcept;

	void compute_supported(
		std::span<const matter::LocalSolverBody> bodies,
		std::span<const CompiledContactConstraint> compiled,
		const math::SimdVec3 &up,
		std::vector<uint8_t> &out_supported) const noexcept;

	void undo(std::span<matter::LocalSolverBody> bodies) const noexcept;

	void apply(
		std::span<matter::LocalSolverBody> bodies,
		std::span<const CompiledContactConstraint> compiled,
		const math::SimdVec3 &up,
		std::vector<uint8_t> &out_supported,
		substrate::JobScheduler *scheduler) const noexcept;

private:
	struct SupportEdge {
		uint32_t compiled_idx = 0u;
		uint32_t lower = 0u;
		uint32_t upper_flags = 0u; // bit 31 = flip, bit 30 = lower_dyn, bits 0..29 = upper

		[[nodiscard]] uint32_t upper() const noexcept { return upper_flags & 0x3FFF'FFFFu; }
		[[nodiscard]] bool flip() const noexcept { return (upper_flags & 0x8000'0000u) != 0u; }
		[[nodiscard]] bool lower_dyn() const noexcept { return (upper_flags & 0x4000'0000u) != 0u; }
	};

	[[nodiscard]] uint32_t build_bfs_levels(
		std::span<const matter::LocalSolverBody> bodies,
		std::span<const CompiledContactConstraint> compiled,
		const math::SimdVec3 &up,
		std::vector<uint8_t> &out_supported,
		bool build_relax_csr) const noexcept;

	mutable std::vector<SupportEdge> m_edges;
	mutable std::vector<uint32_t> m_lower_offsets;
	mutable std::vector<uint32_t> m_lower_edges;
	mutable std::vector<uint32_t> m_upper_offsets;
	mutable std::vector<uint32_t> m_upper_edges;
	mutable std::vector<uint32_t> m_same_offsets;
	mutable std::vector<uint32_t> m_same_edges;
	mutable std::vector<uint32_t> m_level;
	mutable std::vector<uint32_t> m_level_offsets;
	mutable std::vector<uint32_t> m_level_bodies;
	mutable std::vector<uint32_t> m_bfs_queue;
	mutable std::vector<uint32_t> m_scratch_cursor;
	mutable std::vector<uint32_t> m_same_cursor;
	mutable std::vector<uint8_t> m_sp_supported;
	mutable std::vector<math::SimdVec3> m_sp_dv;
	mutable std::vector<math::SimdVec3> m_sp_dw;

	mutable bool m_active = false;
	mutable const matter::LocalSolverBody *m_bodies_ptr = nullptr;
	mutable std::size_t m_body_count = 0u;

	mutable bool m_supported_valid = false;
	mutable const matter::LocalSolverBody *m_sup_bodies_ptr = nullptr;
	mutable std::size_t m_sup_body_count = 0u;
	mutable const CompiledContactConstraint *m_sup_compiled_ptr = nullptr;
	mutable std::size_t m_sup_compiled_count = 0u;
};

} // namespace boil::rigid

// Boil Physics Engine — Layer 5A Contact Solver Team Barrier, Position & Writeback
// SPDX-License-Identifier: MIT

#include "L5_domains/rigid/contact_solver.hpp"

#include "L1_substrate/math_mat_quat.hpp"
#include "L3_matter/body_store.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

namespace boil::rigid {

namespace {

inline constexpr float kMinEffectiveMass = 1e-8f;
inline constexpr uint32_t kMinParallelBatch = 32u;
inline constexpr float kInvCountLut[5] = {0.0f, 1.0f, 0.5f, 1.0f / 3.0f, 0.25f};

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 mask_lin_dof(
	const math::SimdVec3 &v, uint8_t dof) noexcept
{
	if ((dof & matter::kDofTranslationMask) == matter::kDofTranslationMask) {
		return v;
	}
	return math::SimdVec3(
		(dof & matter::kDofTx) != 0u ? v.x() : 0.0f,
		(dof & matter::kDofTy) != 0u ? v.y() : 0.0f,
		(dof & matter::kDofTz) != 0u ? v.z() : 0.0f);
}

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 apply_inv_inertia(
	const matter::LocalSolverBody &b, const math::SimdVec3 &v) noexcept
{
	return b.world_inv_inertia.transform_dir(v);
}

inline constexpr float kSupportNormalDot = 0.7f;
inline constexpr float kHeavyMassRatio = 8.0f;

[[nodiscard]] BOIL_FORCE_INLINE math::SimdQuat integrate_small_angle_quat(
	const math::SimdQuat &q, const math::SimdVec3 &dtheta) noexcept
{
	const math::SimdQuat dq = math::SimdQuat(dtheta.x(), dtheta.y(), dtheta.z(), 0.0f) * q;
	return math::SimdQuat(vfmaq_n_f32(q.v, dq.v, 0.5f)).normalized_or_identity();
}

} // namespace

void ContactSolver::dispatch_color_phases(
	substrate::JobScheduler *scheduler,
	uint32_t iterations,
	PhaseBatchFn batch_fn,
	PhaseSerialFn serial_fn,
	void *ctx,
	substrate::JobTier tier) const noexcept
{
	if (iterations == 0u) {
		return;
	}
	const uint32_t active_count = m_cached_active_count;
	if (active_count == 0u) {
		for (uint32_t iter = 0u; iter < iterations; ++iter) {
			serial_fn(ctx);
		}
		return;
	}

	const substrate::JobTier effective_tier =
		(tier == substrate::JobTier::All &&
		 scheduler != nullptr &&
		 scheduler->should_use_all_cores(m_cached_max_batch, kMinParallelBatch))
			? substrate::JobTier::All
			: substrate::JobTier::Performance;
	const uint32_t worker_count = (scheduler != nullptr) ? scheduler->active_worker_count(effective_tier) : 0u;
	const uint32_t team_size = (worker_count > 0u && m_cached_max_batch >= kMinParallelBatch)
		? std::min(1u + worker_count, std::max(1u, m_cached_max_batch / kMinParallelBatch))
		: 1u;
	if (worker_count == 0u || team_size <= 1u || m_cached_max_batch < kMinParallelBatch) {
		for (uint32_t iter = 0u; iter < iterations; ++iter) {
			for (uint32_t bi = 0u; bi < active_count; ++bi) {
				batch_fn(ctx, m_cached_batches[bi], 0u, m_cached_batches[bi].count);
			}
			serial_fn(ctx);
		}
		return;
	}

	const uint32_t total_phases = iterations * active_count;
	auto advance_inline = [&](uint32_t &io_phase) noexcept {
		while (io_phase < total_phases) {
			const uint32_t bi = io_phase % active_count;
			const LargeIslandSplitter::BatchRange &b = m_cached_batches[bi];
			if (b.count >= kMinParallelBatch) {
				break;
			}
			batch_fn(ctx, b, 0u, b.count);
			if (bi + 1u == active_count) {
				serial_fn(ctx);
			}
			++io_phase;
		}
	};

	uint32_t start_phase = 0u;
	advance_inline(start_phase);
	if (start_phase >= total_phases) {
		return;
	}

	struct alignas(BOIL_CACHE_LINE_SIZE) AlignedCursor {
		std::atomic<uint32_t> value{0u};
	};
	struct alignas(BOIL_CACHE_LINE_SIZE) PhaseSlotState {
		std::atomic<uint64_t> value{0u}; // bit 63: closed (LDSETAL/LDCLRAL), bits 0..31: active (LDADDAL)
	};
	constexpr uint64_t kSlotClosedBit = uint64_t{1} << 63u;
	constexpr uint64_t kSlotActiveMask = uint64_t{0xFFFF'FFFFu};

	const bool is_all = (effective_tier == substrate::JobTier::All);
	const uint32_t p_cores = is_all ? std::min(team_size, 1u + scheduler->perf_worker_count()) : team_size;
	const uint32_t e_cores = is_all ? (team_size - p_cores) : 0u;
	const float rho = is_all ? scheduler->hetero_ratio() : 1.0f;

	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint32_t> phase_word{start_phase << 1u};
	PhaseSlotState slots[2]{};
	AlignedCursor cursors[2]{};

	auto run_batch_tapered = [&](std::atomic<uint32_t> &cursor,
								 const LargeIslandSplitter::BatchRange &batch,
								 bool is_eff) noexcept {
		const uint32_t bcount = batch.count;
		const uint32_t tail_cutoff = (is_all && is_eff)
			? substrate::compute_e_core_tail_cutoff(p_cores, rho, 16u, 1.0f)
			: 0u;
		while (true) {
			uint32_t cur = cursor.load(std::memory_order_relaxed);
			while (true) {
				if (cur >= bcount) {
					return;
				}
				const uint32_t rem = bcount - cur;
				if (is_all && is_eff && rem <= tail_cutoff) {
					return;
				}
				const uint32_t chunk = is_all
					? substrate::compute_hetero_chunk(rem, p_cores, e_cores, rho, is_eff, 2.0f, 16u, 16u)
					: std::min<uint32_t>(rem, std::max<uint32_t>(16u, (rem + team_size * 2u - 1u) / (team_size * 2u)));
				if (cursor.compare_exchange_weak(
						cur, cur + chunk, std::memory_order_relaxed, std::memory_order_relaxed))
				{
					batch_fn(ctx, batch, cur, cur + chunk);
					break;
				}
			}
		}
	};

	scheduler->parallel_for_team(
		team_size,
		[&](uint32_t slot_begin, uint32_t slot_end) noexcept {
			if (slot_end - slot_begin > 1u) {
				for (uint32_t p = start_phase; p < total_phases; ++p) {
					const uint32_t bi = p % active_count;
					batch_fn(ctx, m_cached_batches[bi], 0u, m_cached_batches[bi].count);
					if (bi + 1u == active_count) {
						serial_fn(ctx);
					}
				}
				return;
			}
			if (slot_begin == 0u) {
				const bool master_is_eff = is_all && substrate::JobScheduler::is_current_thread_eff();
				uint32_t cur_phase = start_phase;
				while (cur_phase < total_phases) {
					const uint32_t s_idx = cur_phase & 1u;
					run_batch_tapered(cursors[s_idx].value, m_cached_batches[cur_phase % active_count], master_is_eff);
					// Close slot with wait-free LDSETAL, flag transitioning LSB, then drain LDADDAL departures.
					slots[s_idx].value.fetch_or(kSlotClosedBit, std::memory_order_seq_cst);
					phase_word.store((cur_phase << 1u) | 1u, std::memory_order_seq_cst);
					uint64_t st = slots[s_idx].value.load(std::memory_order_acquire);
					for (uint32_t spins = 0u; (st & kSlotActiveMask) != 0u; st = slots[s_idx].value.load(std::memory_order_acquire)) {
						if (spins < 16u) {
							substrate::cpu_yield();
							++spins;
						} else {
							substrate::wait_u64_if_equal(slots[s_idx].value, st, 1u);
						}
					}
					uint32_t next_phase = cur_phase;
					if ((next_phase % active_count) + 1u == active_count) {
						serial_fn(ctx);
					}
					++next_phase;
					advance_inline(next_phase);
					if (next_phase >= total_phases) {
						phase_word.store(total_phases << 1u, std::memory_order_release);
						return;
					}
					const uint32_t next_slot = next_phase & 1u;
					cursors[next_slot].value.store(0u, std::memory_order_relaxed);
					slots[next_slot].value.fetch_and(~kSlotClosedBit, std::memory_order_release);
					phase_word.store(next_phase << 1u, std::memory_order_release);
					cur_phase = next_phase;
				}
				return;
			}
			const bool is_eff_worker = is_all && substrate::JobScheduler::is_current_thread_eff();
			while (true) {
				const uint32_t pw = phase_word.load(std::memory_order_acquire);
				const uint32_t p = pw >> 1u;
				if (p >= total_phases) {
					return;
				}
				if ((pw & 1u) != 0u) {
					substrate::backoff_wait_u32_equal(phase_word, pw, 16u, 1u);
					continue;
				}
				const uint32_t s_idx = p & 1u;
				const uint64_t prev = slots[s_idx].value.fetch_add(1u, std::memory_order_seq_cst);
				if ((prev & kSlotClosedBit) != 0u || phase_word.load(std::memory_order_seq_cst) != pw) {
					slots[s_idx].value.fetch_sub(1u, std::memory_order_release);
					substrate::backoff_wait_u32_equal(phase_word, pw, 16u, 1u);
					continue;
				}
				run_batch_tapered(cursors[s_idx].value, m_cached_batches[p % active_count], is_eff_worker);
				slots[s_idx].value.fetch_sub(1u, std::memory_order_acq_rel);
				substrate::backoff_wait_u32_equal(phase_word, pw, 16u, 1u);
			}
		},
		effective_tier);
}

void ContactSolver::compute_supported(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const CompiledContactConstraint> compiled) const noexcept
{
	if (m_shock_prop.has_valid_supported(bodies, compiled, m_supported.size())) {
		return;
	}
	m_shock_prop.compute_supported(bodies, compiled, m_up, m_supported);
}

void ContactSolver::undo_shock_propagation(std::span<matter::LocalSolverBody> bodies) const noexcept {
	m_shock_prop.undo(bodies);
}

void ContactSolver::apply_shock_propagation(
	std::span<matter::LocalSolverBody> bodies,
	std::span<const CompiledContactConstraint> compiled,
	substrate::JobScheduler *scheduler) const noexcept
{
	if (!m_has_gravity) {
		return;
	}
	m_shock_prop.apply(bodies, compiled, m_up, m_supported, scheduler);
}

void ContactSolver::solve_constraint_position(
	std::span<matter::LocalSolverBody> bodies,
	const CompiledContactCold &cold,
	float slop,
	float gain,
	float max_corr,
	std::span<const uint8_t> supported,
	bool has_gravity,
	const math::SimdVec3 &up) noexcept
{
	matter::LocalSolverBody &ba = bodies[cold.local_a];
	matter::LocalSolverBody &bb = bodies[cold.local_b];
	const bool raw_a_dyn = cold.a_dynamic != 0u;
	const bool raw_b_dyn = cold.b_dynamic != 0u;
	const math::SimdVec3 normal = math::SimdVec3::load3(cold.normal);
	bool a_dyn = raw_a_dyn;
	bool b_dyn = raw_b_dyn;
	if (has_gravity && raw_a_dyn && raw_b_dyn) {
		const float n_dot_up = math::SimdVec3::dot(normal, up);
		if (n_dot_up > kSupportNormalDot && ba.inv_mass > kHeavyMassRatio * bb.inv_mass
			&& cold.local_a < supported.size() && supported[cold.local_a] != 0u) {
			a_dyn = false;
		} else if (n_dot_up < -kSupportNormalDot && bb.inv_mass > kHeavyMassRatio * ba.inv_mass
			&& cold.local_b < supported.size() && supported[cold.local_b] != 0u) {
			b_dyn = false;
		}
	}
	const math::SimdVec3 n_a = a_dyn ? mask_lin_dof(normal, ba.dof_mask) : math::SimdVec3::zero();
	const math::SimdVec3 n_b = b_dyn ? mask_lin_dof(normal, bb.dof_mask) : math::SimdVec3::zero();
	const bool a_all_lin = a_dyn && ((ba.dof_mask & matter::kDofTranslationMask) == matter::kDofTranslationMask);
	const bool b_all_lin = b_dyn && ((bb.dof_mask & matter::kDofTranslationMask) == matter::kDofTranslationMask);
	const float inv_mass_sum =
		(a_dyn ? (a_all_lin ? ba.inv_mass : (ba.inv_mass * n_a.length_sq())) : 0.0f) +
		(b_dyn ? (b_all_lin ? bb.inv_mass : (bb.inv_mass * n_b.length_sq())) : 0.0f);

	for (uint32_t i = 0u; i < cold.point_count; ++i) {
		const math::SimdVec3 ra = ba.rot.rotate(math::SimdVec3::load3(cold.r_a_local[i]));
		const math::SimdVec3 rb = bb.rot.rotate(math::SimdVec3::load3(cold.r_b_local[i]));
		const math::SimdVec3 pa = ba.pos + ra;
		const math::SimdVec3 pb = bb.pos + rb;

		const float penetration = math::SimdVec3::dot(pa - pb, normal) + cold.pen_offset[i];
		const float excess = penetration - slop;
		if (excess <= 0.0f) {
			continue;
		}

		const math::SimdVec3 ra_n = math::SimdVec3::cross(ra, normal);
		const math::SimdVec3 rb_n = math::SimdVec3::cross(rb, normal);
		const math::SimdVec3 inv_a_rn = a_dyn ? apply_inv_inertia(ba, ra_n) : math::SimdVec3::zero();
		const math::SimdVec3 inv_b_rn = b_dyn ? apply_inv_inertia(bb, rb_n) : math::SimdVec3::zero();

		const float k_n = inv_mass_sum
			+ (a_dyn ? math::SimdVec3::dot(inv_a_rn, ra_n) : 0.0f)
			+ (b_dyn ? math::SimdVec3::dot(inv_b_rn, rb_n) : 0.0f);
		if (k_n <= kMinEffectiveMass) {
			continue;
		}

		const float lambda_p = std::min(excess * gain, max_corr) / k_n;
		if (a_dyn) {
			ba.pos -= n_a * (ba.inv_mass * lambda_p);
			const math::SimdVec3 dtheta_a = -inv_a_rn * lambda_p;
			if (dtheta_a.length_sq() > 1e-12f) {
				ba.rot = integrate_small_angle_quat(ba.rot, dtheta_a);
			}
		}
		if (b_dyn) {
			bb.pos += n_b * (bb.inv_mass * lambda_p);
			const math::SimdVec3 dtheta_b = inv_b_rn * lambda_p;
			if (dtheta_b.length_sq() > 1e-12f) {
				bb.rot = integrate_small_angle_quat(bb.rot, dtheta_b);
			}
		}
	}
}

void ContactSolver::solve_position(
	std::span<matter::LocalSolverBody> bodies,
	std::span<const CompiledContactConstraint> compiled,
	uint32_t iterations,
	float penetration_slop,
	float baumgarte,
	float max_corr) const noexcept
{
	if (compiled.empty() || iterations == 0u || max_corr <= 0.0f || baumgarte <= 0.0f) {
		return;
	}
	const float slop = std::max(0.0f, penetration_slop);
	const float gain = std::clamp(baumgarte, 0.0f, 1.0f);
	const uint32_t cold_count = static_cast<uint32_t>(m_cold_contacts.size());
	const uint32_t count = static_cast<uint32_t>(compiled.size());
	if (m_has_gravity) {
		compute_supported(bodies, compiled);
	}
	const std::span<const uint8_t> sup_span = m_has_gravity
		? std::span<const uint8_t>(m_supported) : std::span<const uint8_t>{};

	for (uint32_t iter = 0u; iter < iterations; ++iter) {
		for (uint32_t i = 0u; i < count; ++i) {
			const uint32_t ci = compiled[i].cold_index;
			if (ci >= cold_count) {
				continue;
			}
			if (i + 2u < count) {
				const uint32_t pfi = compiled[i + 2u].cold_index;
				if (pfi < cold_count) {
					__builtin_prefetch(&m_cold_contacts[pfi], 0, 1);
				}
			}
			solve_constraint_position(bodies, m_cold_contacts[ci], slop, gain, max_corr, sup_span, m_has_gravity, m_up);
		}
	}
}

void ContactSolver::solve_position(
	std::span<matter::LocalSolverBody> bodies,
	std::span<const CompiledContactConstraint> compiled,
	uint32_t iterations,
	float penetration_slop,
	float baumgarte,
	float max_corr,
	LargeIslandSplitter *splitter,
	substrate::JobScheduler *scheduler,
	uint32_t parallel_threshold,
	substrate::JobTier tier) noexcept
{
	const uint32_t count = static_cast<uint32_t>(compiled.size());
	if (count == 0u || iterations == 0u || max_corr <= 0.0f || baumgarte <= 0.0f) {
		return;
	}
	if (scheduler == nullptr || count < parallel_threshold) {
		solve_position(bodies, compiled, iterations, penetration_slop, baumgarte, max_corr);
		return;
	}

	const uint32_t cold_count = static_cast<uint32_t>(m_cold_contacts.size());
	if (cold_count == 0u) {
		return;
	}
	const float slop = std::max(0.0f, penetration_slop);
	const float gain = std::clamp(baumgarte, 0.0f, 1.0f);

	if (m_has_gravity) {
		compute_supported(bodies, compiled);
	}
	ensure_color_split(bodies, compiled, splitter);

	const bool in_place = m_cached_in_color_order && m_cached_compiled_ptr == compiled.data() &&
		m_cached_count == count;
	const CompiledContactCold *cold_ptr = nullptr;
	if (in_place) {
		cold_ptr = m_cold_contacts.data();
	} else {
		// Fallback for callers that did not use color-first compile(): permute cold contacts once.
		m_ordered_cold.resize(count);
		const uint32_t *const order = m_cached_order.data();
		for (uint32_t k = 0u; k < count; ++k) {
			const uint32_t ci = compiled[order[k]].cold_index;
			m_ordered_cold[k] = (ci < cold_count) ? m_cold_contacts[ci] : CompiledContactCold{};
		}
		cold_ptr = m_ordered_cold.data();
	}

	struct PosCtx {
		std::span<matter::LocalSolverBody> bodies;
		const CompiledContactCold *cold;
		LargeIslandSplitter::BatchRange serial;
		std::span<const uint8_t> supported;
		math::SimdVec3 up;
		float slop;
		float gain;
		float max_corr;
		bool has_gravity;
	} ctx{
		bodies, cold_ptr, m_cached_serial,
		m_has_gravity ? std::span<const uint8_t>(m_supported) : std::span<const uint8_t>{},
		m_up, slop, gain, max_corr, m_has_gravity,
	};

	auto batch_fn = [](void *raw, const LargeIslandSplitter::BatchRange &batch, uint32_t begin, uint32_t end) noexcept {
		auto *const p = static_cast<PosCtx *>(raw);
		const CompiledContactCold *const base = p->cold + batch.start;
		for (uint32_t k = begin; k < end; ++k) {
			if (k + 2u < end) {
				__builtin_prefetch(&base[k + 2u], 0, 1);
			}
			if (base[k].point_count > 0u) {
				solve_constraint_position(p->bodies, base[k], p->slop, p->gain, p->max_corr, p->supported, p->has_gravity, p->up);
			}
		}
	};

	auto serial_fn = [](void *raw) noexcept {
		auto *const p = static_cast<PosCtx *>(raw);
		const CompiledContactCold *const base = p->cold + p->serial.start;
		for (uint32_t k = 0u; k < p->serial.count; ++k) {
			if (k + 2u < p->serial.count) {
				__builtin_prefetch(&base[k + 2u], 0, 1);
			}
			if (base[k].point_count > 0u) {
				solve_constraint_position(p->bodies, base[k], p->slop, p->gain, p->max_corr, p->supported, p->has_gravity, p->up);
			}
		}
	};

	dispatch_color_phases(scheduler, iterations, batch_fn, serial_fn, &ctx, tier);
}

void ContactSolver::write_back_impulses_only(
	std::span<spatial::ContactManifold> manifolds,
	std::span<const CompiledContactConstraint> compiled,
	substrate::JobScheduler *scheduler,
	uint32_t parallel_threshold,
	substrate::JobTier tier) const noexcept
{
	const uint32_t manifold_count = static_cast<uint32_t>(manifolds.size());
	const uint32_t cold_count = static_cast<uint32_t>(m_cold_contacts.size());
	const uint32_t compiled_count = static_cast<uint32_t>(compiled.size());
	auto write_range = [&](uint32_t begin, uint32_t end) noexcept {
		for (uint32_t k = begin; k < end; ++k) {
			const CompiledContactConstraint &c = compiled[k];
			if (c.cold_index >= cold_count) continue;
			const uint32_t mi = m_cold_contacts[c.cold_index].manifold_index;
			if (mi >= manifold_count) continue;
			spatial::ContactManifold &m = manifolds[mi];
			const uint32_t count = std::min(c.point_count, m.point_count);
			if (count == 0u) continue;
			const float inv_count = kInvCountLut[count];
			const float t1_share = c.tangent1_impulse * inv_count;
			const float t2_share = c.tangent2_impulse * inv_count;
			for (uint32_t i = 0u; i < count; ++i) {
				m.points[i].normal_impulse = c.normal_impulse[i];
				m.points[i].tangent1_impulse = t1_share;
				m.points[i].tangent2_impulse = t2_share;
			}
		}
	};
	if (scheduler != nullptr && compiled_count >= parallel_threshold) {
		const substrate::JobTier eff_tier =
			(tier == substrate::JobTier::All && scheduler->should_use_all_cores(compiled_count, 64u))
				? substrate::JobTier::All
				: substrate::JobTier::Performance;
		scheduler->parallel_for(compiled_count, 64u, write_range, eff_tier);
	} else {
		write_range(0u, compiled_count);
	}
}

void ContactSolver::write_back_impulses_and_impacts(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<spatial::ContactManifold> manifolds,
	std::span<const CompiledContactConstraint> compiled,
	float impact_energy_threshold,
	std::vector<matter::ImpactEvent> &out_impacts,
	const matter::SpacePos &island_origin,
	core::AlignedBuffer<SolvedContactRecord> *out_contacts,
	std::span<const MaterialId> body_materials,
	bool merge_substep) const noexcept
{
	const uint32_t manifold_count = static_cast<uint32_t>(manifolds.size());
	const uint32_t body_count = static_cast<uint32_t>(bodies.size());
	const uint32_t cold_count = static_cast<uint32_t>(m_cold_contacts.size());
	if (!merge_substep) {
		if (out_contacts != nullptr) m_substep_contact_idx.assign(static_cast<std::size_t>(manifold_count) * 4u, kInvalidIndex);
		m_substep_impact_idx.assign(manifold_count, kInvalidIndex);
	} else {
		if (out_contacts != nullptr && m_substep_contact_idx.size() != static_cast<std::size_t>(manifold_count) * 4u) {
			m_substep_contact_idx.assign(static_cast<std::size_t>(manifold_count) * 4u, kInvalidIndex);
		}
		if (m_substep_impact_idx.size() != manifold_count) {
			m_substep_impact_idx.assign(manifold_count, kInvalidIndex);
		}
	}

	for (const CompiledContactConstraint &c : compiled) {
		if (c.cold_index >= cold_count) {
			continue;
		}
		const CompiledContactCold &cold = m_cold_contacts[c.cold_index];
		if (cold.manifold_index >= manifold_count) {
			continue;
		}
		spatial::ContactManifold &m = manifolds[cold.manifold_index];
		const uint32_t count = std::min(c.point_count, m.point_count);
		if (count == 0u) {
			continue;
		}

		const float inv_count = kInvCountLut[count];
		const float t1_share = c.tangent1_impulse * inv_count;
		const float t2_share = c.tangent2_impulse * inv_count;
		const float t_share_mag = std::hypot(t1_share, t2_share);
		const uint32_t slot_a = (c.local_a < body_count && bodies[c.local_a].body_slot != kInvalidIndex)
			? bodies[c.local_a].body_slot : c.local_a;
		const uint32_t slot_b = (c.local_b < body_count && bodies[c.local_b].body_slot != kInvalidIndex)
			? bodies[c.local_b].body_slot : c.local_b;
		const math::SimdVec3 normal = math::SimdVec3::load3(c.normal);
		const math::SimdVec3 base_offset = (m.base_origin - island_origin).to_vec3f();

		float total_normal_impulse = 0.0f;
		float max_approach_vn = 0.0f;
		for (uint32_t i = 0u; i < count; ++i) {
			m.points[i].normal_impulse = c.normal_impulse[i];
			m.points[i].tangent1_impulse = t1_share;
			m.points[i].tangent2_impulse = t2_share;
			total_normal_impulse += c.normal_impulse[i];
			max_approach_vn = std::max(max_approach_vn, -cold.initial_vn[i]);
			if (out_contacts != nullptr && c.normal_impulse[i] > 0.0f && c.local_a < body_count && c.local_b < body_count) {
				const matter::LocalSolverBody &ba = bodies[c.local_a];
				const matter::LocalSolverBody &bb = bodies[c.local_b];
				const math::SimdVec3 ra = ba.rot.rotate(math::SimdVec3::load3(cold.r_a_local[i]));
				const math::SimdVec3 rb = bb.rot.rotate(math::SimdVec3::load3(cold.r_b_local[i]));
				const math::SimdVec3 va_after = ba.vel + math::SimdVec3::cross(ba.omega, ra);
				const math::SimdVec3 vb_after = bb.vel + math::SimdVec3::cross(bb.omega, rb);
				const math::SimdVec3 dv_after = vb_after - va_after;
				const float vn_after = math::SimdVec3::dot(dv_after, normal);
				const float vt1_after = math::SimdVec3::dot(dv_after, math::SimdVec3::load3(c.tangent1));
				const float vt2_after = math::SimdVec3::dot(dv_after, math::SimdVec3::load3(c.tangent2));
				const float vt_pre_mag = std::hypot(cold.initial_vt1, cold.initial_vt2);
				const float vt_post_mag = std::hypot(vt1_after, vt2_after);
				const float u_before = -cold.initial_vn[i];
				const math::SimdVec3 grav_a = (c.a_dynamic != 0u) ? ba.grav_delta_v : math::SimdVec3::zero();
				const math::SimdVec3 grav_b = (c.b_dynamic != 0u) ? bb.grav_delta_v : math::SimdVec3::zero();
				const float vn_grav = math::SimdVec3::dot(grav_b - grav_a, normal);
				const float u_impact = -(cold.initial_vn[i] - vn_grav);
				const float normal_thr = std::max(cold.restitution_threshold, 0.35f);
				const float e_normal = (u_before > normal_thr && u_impact > normal_thr)
					? (0.5f * c.normal_impulse[i] * std::max(0.0f, u_before - vn_after)) : 0.0f;
				const float e_skid = (vt_pre_mag > 0.05f || vt_post_mag > 0.05f)
					? std::max(0.0f, -(t1_share * 0.5f * (cold.initial_vt1 + vt1_after) + t2_share * 0.5f * (cold.initial_vt2 + vt2_after)))
					: 0.0f;
				const math::SimdVec3 pt_rel = (m.points[i].local_a + m.points[i].local_b) * 0.5f + base_offset;
				SolvedContactRecord rec{};
				rec.slot_a = slot_a;
				rec.slot_b = slot_b;
				rec.sub_shape_a = m.sub_a;
				rec.sub_shape_b = m.sub_b;
				rec.material_a = (m.mat_a != kInvalidIndex) ? m.mat_a : ((slot_a < body_materials.size()) ? body_materials[slot_a] : kDefaultMaterialId);
				rec.material_b = (m.mat_b != kInvalidIndex) ? m.mat_b : ((slot_b < body_materials.size()) ? body_materials[slot_b] : kDefaultMaterialId);
				rec.world_point = island_origin.translated(math::SimdDVec3::from_vec3f(pt_rel));
				rec.world_normal = normal;
				rec.impulse_vec = normal * c.normal_impulse[i]
					+ math::SimdVec3::load3(c.tangent1) * t1_share
					+ math::SimdVec3::load3(c.tangent2) * t2_share;
				rec.normal_impulse = c.normal_impulse[i];
				rec.tangent_impulse = t_share_mag;
				rec.dissipated_energy_j = e_normal + e_skid;
				rec.penetration_depth = m.points[i].penetration;
				rec.closing_speed = std::max(0.0f, u_before);
				rec.post_closing_speed = vn_after;
				rec.is_new = (cold.is_new_mask & static_cast<uint8_t>(1u << i)) != 0u;
				rec.point_idx = static_cast<uint8_t>(i);
				const std::size_t key = static_cast<std::size_t>(cold.manifold_index) * 4u + i;
				bool merged = false;
				if (merge_substep && key < m_substep_contact_idx.size()) {
					const uint32_t prev = m_substep_contact_idx[key];
					if (prev != kInvalidIndex && prev < out_contacts->size()) {
						SolvedContactRecord &dst = (*out_contacts)[prev];
						if (dst.slot_a == slot_a && dst.slot_b == slot_b &&
						    dst.sub_shape_a == m.sub_a && dst.sub_shape_b == m.sub_b &&
						    dst.point_idx == rec.point_idx) {
							dst.impulse_vec += rec.impulse_vec;
							dst.normal_impulse += rec.normal_impulse;
							dst.tangent_impulse += rec.tangent_impulse;
							dst.dissipated_energy_j += rec.dissipated_energy_j;
							dst.penetration_depth = std::max(dst.penetration_depth, rec.penetration_depth);
							dst.closing_speed = std::max(dst.closing_speed, rec.closing_speed);
							dst.post_closing_speed = rec.post_closing_speed;
							dst.is_new = dst.is_new || rec.is_new;
							merged = true;
						}
					}
				}
				if (!merged) {
					const uint32_t out_idx = static_cast<uint32_t>(out_contacts->size());
					if (out_contacts->try_push_back(rec) == ErrorCode::Ok && key < m_substep_contact_idx.size()) {
						m_substep_contact_idx[key] = out_idx;
					}
				}
			}
		}

		if (total_normal_impulse <= 0.0f || max_approach_vn <= 0.0f) {
			continue;
		}
		const float eff_e = (max_approach_vn > cold.restitution_threshold) ? cold.restitution : 0.0f;
		const float impact_ke = 0.5f * (total_normal_impulse / (1.0f + eff_e)) * max_approach_vn;
		const bool b_is_impactor = (c.a_dynamic == 0u && c.b_dynamic != 0u);
		const uint32_t impactor_slot = b_is_impactor ? slot_b : slot_a;
		const uint32_t terrain_slot = b_is_impactor ? slot_a : slot_b;
		if (merge_substep && cold.manifold_index < m_substep_impact_idx.size()) {
			const uint32_t prev_imp = m_substep_impact_idx[cold.manifold_index];
			if (prev_imp != kInvalidIndex && prev_imp < out_impacts.size()) {
				matter::ImpactEvent &ev = out_impacts[prev_imp];
				if (ev.impactor_slot == impactor_slot && ev.terrain_slot == terrain_slot) {
					ev.normal_impulse += total_normal_impulse;
					ev.kinetic_energy += impact_ke;
					ev.footprint_radius = std::max(ev.footprint_radius, cold.footprint_radius);
					continue;
				}
			}
		}
		if (impact_ke <= impact_energy_threshold) {
			continue;
		}

		const math::SimdVec3 friction_pt = math::SimdVec3::load3(cold.friction_point);

		matter::ImpactEvent ev{};
		ev.world_point = island_origin.translated(math::SimdDVec3::from_vec3f(friction_pt));
		ev.normal = b_is_impactor ? normal : -normal;
		ev.normal_impulse = total_normal_impulse;
		ev.kinetic_energy = impact_ke;
		ev.footprint_radius = cold.footprint_radius;
		ev.impactor_slot = impactor_slot;
		ev.terrain_slot = terrain_slot;
		if (cold.manifold_index < m_substep_impact_idx.size()) {
			m_substep_impact_idx[cold.manifold_index] = static_cast<uint32_t>(out_impacts.size());
		}
		out_impacts.push_back(ev);
	}
}

} // namespace boil::rigid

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

// Packed 64-bit dynamic phase barrier word for single-launch persistent worker team:
//   bits 32..63 : monotonically increasing phase index [0, total_phases]
//   bit  31     : transitioning flag (1 while sole winner advances phase / runs serial tail)
//   bits  0..30 : remaining workers currently executing this phase
inline constexpr uint64_t kTeamTransitionBit = uint64_t{1} << 31u;
inline constexpr uint64_t kTeamRemainingMask = uint64_t{0x7FFF'FFFFu};

[[nodiscard]] constexpr uint64_t pack_team_state(uint32_t phase, bool transitioning, uint32_t remaining) noexcept {
	return (static_cast<uint64_t>(phase) << 32u) |
		(transitioning ? kTeamTransitionBit : 0u) |
		(static_cast<uint64_t>(remaining) & kTeamRemainingMask);
}

[[nodiscard]] constexpr uint32_t team_phase(uint64_t word) noexcept {
	return static_cast<uint32_t>(word >> 32u);
}

[[nodiscard]] constexpr bool team_transitioning(uint64_t word) noexcept {
	return (word & kTeamTransitionBit) != 0u;
}

[[nodiscard]] constexpr uint32_t team_remaining(uint64_t word) noexcept {
	return static_cast<uint32_t>(word & kTeamRemainingMask);
}

BOIL_FORCE_INLINE void cpu_yield() noexcept {
	asm volatile("yield" ::: "memory");
}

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
	void *ctx) const noexcept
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

	const uint32_t worker_count = (scheduler != nullptr) ? scheduler->perf_worker_count() : 0u;
	if (worker_count == 0u || m_cached_max_batch < kMinParallelBatch) {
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

	const uint32_t team_size = worker_count + 1u;
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint64_t> state{pack_team_state(start_phase, false, 0u)};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint32_t> cursors[2]{{0u}, {0u}};

	scheduler->parallel_for(
		team_size,
		1u,
		[&](uint32_t, uint32_t) noexcept {
			uint32_t my_phase = 0u;
			bool have_phase = false;
			while (true) {
				if (!have_phase) {
					uint64_t s = state.load(std::memory_order_acquire);
					const uint32_t p = team_phase(s);
					if (p >= total_phases) {
						return;
					}
					if (team_transitioning(s)) {
						cpu_yield();
						continue;
					}
					const uint64_t joined = pack_team_state(p, false, team_remaining(s) + 1u);
					if (!state.compare_exchange_weak(
							s, joined, std::memory_order_acq_rel, std::memory_order_acquire))
					{
						continue;
					}
					my_phase = p;
					have_phase = true;
				}

				const LargeIslandSplitter::BatchRange &batch = m_cached_batches[my_phase % active_count];
				const uint32_t grain = std::max<uint32_t>(
					16u, (batch.count + team_size * 4u - 1u) / (team_size * 4u));
				std::atomic<uint32_t> &cursor = cursors[my_phase & 1u];

				while (true) {
					const uint32_t start = cursor.fetch_add(grain, std::memory_order_relaxed);
					if (start >= batch.count) {
						break;
					}
					const uint32_t end = (batch.count - start < grain) ? batch.count : (start + grain);
					batch_fn(ctx, batch, start, end);
				}

				bool won_transition = false;
				uint64_t s = state.load(std::memory_order_acquire);
				while (true) {
					const uint32_t rem = team_remaining(s);
					if (rem == 1u) {
						const uint64_t closed = pack_team_state(my_phase, true, 0u);
						if (state.compare_exchange_weak(
								s, closed, std::memory_order_acq_rel, std::memory_order_acquire))
						{
							won_transition = true;
							break;
						}
					} else {
						const uint64_t dec = pack_team_state(my_phase, false, rem - 1u);
						if (state.compare_exchange_weak(
								s, dec, std::memory_order_acq_rel, std::memory_order_acquire))
						{
							break;
						}
					}
				}

				if (won_transition) {
					uint32_t next_phase = my_phase;
					if ((next_phase % active_count) + 1u == active_count) {
						serial_fn(ctx);
					}
					++next_phase;
					advance_inline(next_phase);
					if (next_phase >= total_phases) {
						state.store(pack_team_state(total_phases, true, 0u), std::memory_order_release);
						return;
					}
					cursors[next_phase & 1u].store(0u, std::memory_order_relaxed);
					state.store(pack_team_state(next_phase, false, 1u), std::memory_order_release);
					my_phase = next_phase;
					have_phase = true;
					continue;
				}

				have_phase = false;
				while (team_phase(state.load(std::memory_order_relaxed)) == my_phase) {
					cpu_yield();
				}
			}
		},
		substrate::JobTier::Performance);
}

void ContactSolver::solve_constraint_position(
	std::span<matter::LocalSolverBody> bodies,
	const CompiledContactCold &cold,
	float slop,
	float gain,
	float max_corr) noexcept
{
	matter::LocalSolverBody &ba = bodies[cold.local_a];
	matter::LocalSolverBody &bb = bodies[cold.local_b];
	const bool a_dyn = cold.a_dynamic != 0u;
	const bool b_dyn = cold.b_dynamic != 0u;
	const math::SimdVec3 normal = math::SimdVec3::load3(cold.normal);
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
			solve_constraint_position(bodies, m_cold_contacts[ci], slop, gain, max_corr);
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
	uint32_t parallel_threshold) noexcept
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

	ensure_color_split(bodies, compiled, splitter);

	// Permute cold contacts into contiguous color order so position iterations stream linearly.
	m_ordered_cold.resize(count);
	const uint32_t *const order = m_cached_order.data();
	for (uint32_t k = 0u; k < count; ++k) {
		const uint32_t ci = compiled[order[k]].cold_index;
		m_ordered_cold[k] = (ci < cold_count) ? m_cold_contacts[ci] : CompiledContactCold{};
	}

	struct PosCtx {
		std::span<matter::LocalSolverBody> bodies;
		const CompiledContactCold *cold;
		LargeIslandSplitter::BatchRange serial;
		float slop;
		float gain;
		float max_corr;
	} ctx{bodies, m_ordered_cold.data(), m_cached_serial, slop, gain, max_corr};

	auto batch_fn = [](void *raw, const LargeIslandSplitter::BatchRange &batch, uint32_t begin, uint32_t end) noexcept {
		auto *const p = static_cast<PosCtx *>(raw);
		const CompiledContactCold *const base = p->cold + batch.start;
		for (uint32_t k = begin; k < end; ++k) {
			if (k + 2u < end) {
				__builtin_prefetch(&base[k + 2u], 0, 1);
			}
			if (base[k].point_count > 0u) {
				solve_constraint_position(p->bodies, base[k], p->slop, p->gain, p->max_corr);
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
				solve_constraint_position(p->bodies, base[k], p->slop, p->gain, p->max_corr);
			}
		}
	};

	dispatch_color_phases(scheduler, iterations, batch_fn, serial_fn, &ctx);
}

void ContactSolver::write_back_impulses_and_impacts(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<spatial::ContactManifold> manifolds,
	std::span<const CompiledContactConstraint> compiled,
	float impact_energy_threshold,
	std::vector<matter::ImpactEvent> &out_impacts,
	const matter::SpacePos &island_origin) const noexcept
{
	const uint32_t manifold_count = static_cast<uint32_t>(manifolds.size());
	const uint32_t body_count = static_cast<uint32_t>(bodies.size());
	const uint32_t cold_count = static_cast<uint32_t>(m_cold_contacts.size());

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

		float total_normal_impulse = 0.0f;
		float max_approach_vn = 0.0f;
		for (uint32_t i = 0u; i < count; ++i) {
			m.points[i].normal_impulse = c.normal_impulse[i];
			m.points[i].tangent1_impulse = t1_share;
			m.points[i].tangent2_impulse = t2_share;
			total_normal_impulse += c.normal_impulse[i];
			max_approach_vn = std::max(max_approach_vn, -cold.initial_vn[i]);
		}

		if (total_normal_impulse <= 0.0f || max_approach_vn <= 0.0f) {
			continue;
		}
		const float eff_e = (max_approach_vn > cold.restitution_threshold) ? cold.restitution : 0.0f;
		const float impact_ke = 0.5f * (total_normal_impulse / (1.0f + eff_e)) * max_approach_vn;
		if (impact_ke <= impact_energy_threshold) {
			continue;
		}

		const uint32_t slot_a = (c.local_a < body_count && bodies[c.local_a].body_slot != kInvalidIndex)
			? bodies[c.local_a].body_slot : c.local_a;
		const uint32_t slot_b = (c.local_b < body_count && bodies[c.local_b].body_slot != kInvalidIndex)
			? bodies[c.local_b].body_slot : c.local_b;
		const bool b_is_impactor = (c.a_dynamic == 0u && c.b_dynamic != 0u);
		const math::SimdVec3 normal = math::SimdVec3::load3(c.normal);
		const math::SimdVec3 friction_pt = math::SimdVec3::load3(cold.friction_point);

		matter::ImpactEvent ev{};
		ev.world_point = island_origin.translated(math::SimdDVec3::from_vec3f(friction_pt));
		ev.normal = b_is_impactor ? normal : -normal;
		ev.normal_impulse = total_normal_impulse;
		ev.kinetic_energy = impact_ke;
		ev.footprint_radius = cold.footprint_radius;
		ev.impactor_slot = b_is_impactor ? slot_b : slot_a;
		ev.terrain_slot = b_is_impactor ? slot_a : slot_b;
		out_impacts.push_back(ev);
	}
}

} // namespace boil::rigid

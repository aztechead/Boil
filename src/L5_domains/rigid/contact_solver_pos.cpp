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

[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 load_vec3_packed(const float src[3]) noexcept {
	return math::SimdVec3(vld1q_f32(src));
}

inline constexpr float kSupportNormalDot = 0.7f;
inline constexpr float kRestingVnThreshold = 0.5f;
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

void ContactSolver::sort_contacts_bottom_up(
	std::vector<CompiledContactConstraint> &hot) const noexcept
{
	const uint32_t count = static_cast<uint32_t>(hot.size());
	const uint32_t cold_count = static_cast<uint32_t>(m_cold_contacts.size());
	if (count <= 1u || cold_count == 0u) {
		return;
	}
	m_sort_order.resize(count);
	m_sort_heights.resize(count);
	for (uint32_t i = 0u; i < count; ++i) {
		m_sort_order[i] = i;
		const uint32_t ci = hot[i].cold_index;
		m_sort_heights[i] = (ci < cold_count)
			? math::SimdVec3::dot(math::SimdVec3::load3(m_cold_contacts[ci].friction_point), m_up)
			: 0.0f;
	}
	std::sort(m_sort_order.begin(), m_sort_order.end(), [&](uint32_t lhs, uint32_t rhs) noexcept {
		const float hl = m_sort_heights[lhs];
		const float hr = m_sort_heights[rhs];
		if (hl != hr) { return hl < hr; }
		const CompiledContactConstraint &al = hot[lhs];
		const CompiledContactConstraint &ar = hot[rhs];
		if (al.local_a != ar.local_a) { return al.local_a < ar.local_a; }
		if (al.local_b != ar.local_b) { return al.local_b < ar.local_b; }
		const uint32_t ml = (al.cold_index < cold_count) ? m_cold_contacts[al.cold_index].manifold_index : 0u;
		const uint32_t mr = (ar.cold_index < cold_count) ? m_cold_contacts[ar.cold_index].manifold_index : 0u;
		return ml < mr;
	});
	m_sort_hot.resize(count);
	m_sort_cold.resize(count);
	for (uint32_t k = 0u; k < count; ++k) {
		const uint32_t src = m_sort_order[k];
		m_sort_hot[k] = hot[src];
		const uint32_t ci = hot[src].cold_index;
		m_sort_cold[k] = (ci < cold_count) ? m_cold_contacts[ci] : CompiledContactCold{};
		m_sort_hot[k].cold_index = k;
	}
	hot.swap(m_sort_hot);
	m_cold_contacts.swap(m_sort_cold);
}

void ContactSolver::compute_supported(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const CompiledContactConstraint> compiled) const noexcept
{
	const uint32_t body_count = static_cast<uint32_t>(bodies.size());
	m_supported.assign(body_count, 0u);
	for (uint32_t b = 0u; b < body_count; ++b) {
		if (!bodies[b].is_dynamic()) { m_supported[b] = 1u; }
	}
	for (const CompiledContactConstraint &c : compiled) {
		if (c.local_a >= body_count || c.local_b >= body_count) { continue; }
		const float n_dot_up = math::SimdVec3::dot(load_vec3_packed(c.normal), m_up);
		if (std::fabs(n_dot_up) <= kSupportNormalDot) { continue; }
		const bool flip = (n_dot_up < 0.0f);
		const uint32_t lower = flip ? c.local_b : c.local_a;
		const uint32_t upper = flip ? c.local_a : c.local_b;
		if (m_supported[lower] != 0u) { m_supported[upper] = 1u; }
	}
}

void ContactSolver::undo_shock_propagation(std::span<matter::LocalSolverBody> bodies) const noexcept {
	if (!m_sp_active || m_sp_bodies_ptr != bodies.data() || m_sp_body_count != bodies.size()) {
		m_sp_active = false;
		return;
	}
	const std::size_t n = bodies.size();
	for (std::size_t b = 0u; b < n; ++b) {
		if (bodies[b].is_dynamic()) {
			bodies[b].vel -= m_sp_dv[b];
			bodies[b].omega -= m_sp_dw[b];
		}
	}
	m_sp_active = false;
}

void ContactSolver::apply_shock_propagation(
	std::span<matter::LocalSolverBody> bodies,
	std::span<const CompiledContactConstraint> compiled) const noexcept
{
	const uint32_t body_count = static_cast<uint32_t>(bodies.size());
	const uint32_t count = static_cast<uint32_t>(compiled.size());
	if (!m_has_gravity || body_count == 0u || count == 0u) { return; }

	m_supported.assign(body_count, 0u);
	m_sp_dv.assign(body_count, math::SimdVec3::zero());
	m_sp_dw.assign(body_count, math::SimdVec3::zero());
	m_sp_eligible.assign(count, 0u);
	m_sp_impulses.assign(static_cast<std::size_t>(count) * 4u, 0.0f);
	for (uint32_t b = 0u; b < body_count; ++b) {
		if (!bodies[b].is_dynamic()) { m_supported[b] = 1u; }
	}

	bool any_delta = false;
	for (uint32_t pass = 0u; pass < 2u; ++pass) {
		for (uint32_t idx = 0u; idx < count; ++idx) {
			const CompiledContactConstraint &c = compiled[idx];
			if (c.point_count == 0u || c.local_a >= body_count || c.local_b >= body_count) { continue; }
			const math::SimdVec3 n = load_vec3_packed(c.normal);
			const float n_dot_up = math::SimdVec3::dot(n, m_up);
			if (std::fabs(n_dot_up) <= kSupportNormalDot) { continue; }
			const bool flip = (n_dot_up < 0.0f);
			const uint32_t lower = flip ? c.local_b : c.local_a;
			const uint32_t upper = flip ? c.local_a : c.local_b;
			const bool lower_dyn = flip ? (c.b_dynamic != 0u) : (c.a_dynamic != 0u);
			const bool upper_dyn = flip ? (c.a_dynamic != 0u) : (c.b_dynamic != 0u);
			if (!upper_dyn || m_supported[lower] == 0u) { continue; }
			if (pass > 0u && m_sp_eligible[idx] == 0u) { continue; }

			matter::LocalSolverBody &bu = bodies[upper];
			const matter::LocalSolverBody &bl = bodies[lower];
			const math::SimdVec3 n_up = flip ? -n : n;
			const math::SimdVec3 t1 = load_vec3_packed(c.tangent1);
			const math::SimdVec3 t2 = load_vec3_packed(c.tangent2);
			const math::SimdVec3 u_up1 = load_vec3_packed(flip ? c.u_a1 : c.u_b1);
			const math::SimdVec3 u_up2 = load_vec3_packed(flip ? c.u_a2 : c.u_b2);
			const float *const s1_arr = flip ? c.alpha1 : c.beta1;
			const float *const s2_arr = flip ? c.alpha2 : c.beta2;
			const float *const l1_arr = flip ? c.beta1 : c.alpha1;
			const float *const l2_arr = flip ? c.beta2 : c.alpha2;
			const float s_sign = flip ? -1.0f : 1.0f;

			float vn_lin = math::SimdVec3::dot(bu.vel - bl.vel, n_up);
			float w_up_t1 = math::SimdVec3::dot(bu.omega, t1);
			float w_up_t2 = math::SimdVec3::dot(bu.omega, t2);
			const float w_lo_t1 = math::SimdVec3::dot(bl.omega, t1);
			const float w_lo_t2 = math::SimdVec3::dot(bl.omega, t2);

			if (pass == 0u) {
				const bool heavy_on_light = lower_dyn && (bl.inv_mass > kHeavyMassRatio * bu.inv_mass);
				float min_vn = 1.0e30f;
				float max_abs_vn = 0.0f;
				for (uint32_t i = 0u; i < c.point_count; ++i) {
					const float vn = vn_lin
						+ s_sign * ((w_up_t1 * s1_arr[i] + w_up_t2 * s2_arr[i]) - (w_lo_t1 * l1_arr[i] + w_lo_t2 * l2_arr[i]));
					min_vn = std::min(min_vn, vn);
					max_abs_vn = std::max(max_abs_vn, std::fabs(vn));
				}
				const bool eligible = (!lower_dyn || heavy_on_light)
					? (min_vn < kRestingVnThreshold) : (max_abs_vn < kRestingVnThreshold);
				if (!eligible) { continue; }
				m_sp_eligible[idx] = 1u;
				m_supported[upper] = 1u;
				float *const init_sp = m_sp_impulses.data() + static_cast<std::size_t>(idx) * 4u;
				for (uint32_t i = 0u; i < c.point_count; ++i) { init_sp[i] = c.normal_impulse[i]; }
			}

			const math::SimdVec3 n_up_m = mask_lin_dof(n_up, bu.dof_mask);
			const bool u_all_lin = (bu.dof_mask & matter::kDofTranslationMask) == matter::kDofTranslationMask;
			const float inv_m_up = bu.inv_mass;
			const float inv_m_up_n = u_all_lin ? inv_m_up : (inv_m_up * n_up_m.length_sq());
			const float m_u11 = math::SimdVec3::dot(u_up1, t1);
			const float m_u12 = math::SimdVec3::dot(u_up1, t2);
			const float m_u22 = math::SimdVec3::dot(u_up2, t2);
			float *const sp_imp = m_sp_impulses.data() + static_cast<std::size_t>(idx) * 4u;
			math::SimdVec3 dv_u = math::SimdVec3::zero();
			math::SimdVec3 dw_u = math::SimdVec3::zero();
			bool changed = false;

			for (uint32_t sweep = 0u; sweep < 2u; ++sweep) {
				for (uint32_t i = 0u; i < c.point_count; ++i) {
					const float s1 = s_sign * s1_arr[i];
					const float s2 = s_sign * s2_arr[i];
					const float l1 = s_sign * l1_arr[i];
					const float l2 = s_sign * l2_arr[i];
					const float vn = vn_lin + (w_up_t1 * s1 + w_up_t2 * s2) - (w_lo_t1 * l1 + w_lo_t2 * l2);
					const float k_up = inv_m_up_n + s1 * s1 * m_u11 + 2.0f * s1 * s2 * m_u12 + s2 * s2 * m_u22;
					const float inv_k_up = (k_up > kMinEffectiveMass) ? (1.0f / k_up) : 0.0f;
					const float old_sp = sp_imp[i];
					const float new_sp = std::max(0.0f, old_sp - vn * inv_k_up);
					const float d_sp = new_sp - old_sp;
					sp_imp[i] = new_sp;
					if (d_sp != 0.0f) {
						changed = true;
						vn_lin += inv_m_up_n * d_sp;
						const float sn1 = s1 * d_sp, sn2 = s2 * d_sp;
						w_up_t1 += m_u11 * sn1 + m_u12 * sn2;
						w_up_t2 += m_u12 * sn1 + m_u22 * sn2;
						dv_u += n_up_m * (inv_m_up * d_sp);
						dw_u += u_up1 * sn1 + u_up2 * sn2;
					}
				}
			}
			if (changed) {
				bu.vel += dv_u;
				bu.omega += dw_u;
				m_sp_dv[upper] += dv_u;
				m_sp_dw[upper] += dw_u;
				any_delta = true;
			}
		}
	}
	if (any_delta) {
		m_sp_active = true;
		m_sp_bodies_ptr = bodies.data();
		m_sp_body_count = bodies.size();
	}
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

	if (m_has_gravity) {
		compute_supported(bodies, compiled);
	}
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
		std::span<const uint8_t> supported;
		math::SimdVec3 up;
		float slop;
		float gain;
		float max_corr;
		bool has_gravity;
	} ctx{
		bodies, m_ordered_cold.data(), m_cached_serial,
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

	dispatch_color_phases(scheduler, iterations, batch_fn, serial_fn, &ctx);
}

void ContactSolver::write_back_impulses_and_impacts(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<spatial::ContactManifold> manifolds,
	std::span<const CompiledContactConstraint> compiled,
	float impact_energy_threshold,
	std::vector<matter::ImpactEvent> &out_impacts,
	const matter::SpacePos &island_origin,
	core::AlignedBuffer<SolvedContactRecord> *out_contacts) const noexcept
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
				const float vt_slip = std::hypot(
					math::SimdVec3::dot(dv_after, math::SimdVec3::load3(c.tangent1)),
					math::SimdVec3::dot(dv_after, math::SimdVec3::load3(c.tangent2)));
				const float u_before = -cold.initial_vn[i];
				const math::SimdVec3 grav_a = (c.a_dynamic != 0u) ? ba.grav_delta_v : math::SimdVec3::zero();
				const math::SimdVec3 grav_b = (c.b_dynamic != 0u) ? bb.grav_delta_v : math::SimdVec3::zero();
				const float vn_grav = math::SimdVec3::dot(grav_b - grav_a, normal);
				const float u_impact = -(cold.initial_vn[i] - vn_grav);
				const float normal_thr = std::max(cold.restitution_threshold, 0.35f);
				const float e_normal = (u_before > normal_thr && u_impact > normal_thr)
					? (0.5f * c.normal_impulse[i] * std::max(0.0f, u_before - vn_after)) : 0.0f;
				const float e_skid = (vt_slip > 0.05f) ? (t_share_mag * vt_slip) : 0.0f;
				const math::SimdVec3 pt_rel = (m.points[i].local_a + m.points[i].local_b) * 0.5f + base_offset;
				SolvedContactRecord rec{};
				rec.slot_a = slot_a;
				rec.slot_b = slot_b;
				rec.sub_shape_a = m.sub_a;
				rec.sub_shape_b = m.sub_b;
				rec.material_a = kDefaultMaterialId;
				rec.material_b = kDefaultMaterialId;
				rec.world_point = island_origin.translated(math::SimdDVec3::from_vec3f(pt_rel));
				rec.world_normal = normal;
				rec.normal_impulse = c.normal_impulse[i];
				rec.tangent_impulse = t_share_mag;
				rec.dissipated_energy_j = e_normal + e_skid;
				rec.penetration_depth = m.points[i].penetration;
				rec.closing_speed = std::max(0.0f, u_before);
				rec.is_new = (cold.is_new_mask & static_cast<uint8_t>(1u << i)) != 0u;
				(void)out_contacts->try_push_back(rec);
			}
		}

		if (total_normal_impulse <= 0.0f || max_approach_vn <= 0.0f) {
			continue;
		}
		const float eff_e = (max_approach_vn > cold.restitution_threshold) ? cold.restitution : 0.0f;
		const float impact_ke = 0.5f * (total_normal_impulse / (1.0f + eff_e)) * max_approach_vn;
		if (impact_ke <= impact_energy_threshold) {
			continue;
		}

		const bool b_is_impactor = (c.a_dynamic == 0u && c.b_dynamic != 0u);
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

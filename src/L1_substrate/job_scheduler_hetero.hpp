// Boil Physics Engine — Layer 1 Heterogeneous Scheduling, Hetero-FAC2 & ARM64 Wait Primitives
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>

#include <sys/sysctl.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace boil::substrate {

/// Apple Silicon cluster names probed from `hw.perflevel*.name` (distinguishes M5 Super+Performance vs P+E).
struct PerfTierNames {
	char level0[32]{};
	char level1[32]{};
	bool is_super_plus_perf = false;
};

[[nodiscard]] inline const PerfTierNames &probe_perf_tier_names() noexcept {
	static const PerfTierNames info = []() noexcept {
		PerfTierNames out{};
		size_t s0 = sizeof(out.level0) - 1u;
		if (sysctlbyname("hw.perflevel0.name", out.level0, &s0, nullptr, 0) != 0) {
			out.level0[0] = '\0';
		} else {
			out.level0[std::min(s0, sizeof(out.level0) - 1u)] = '\0';
		}
		size_t s1 = sizeof(out.level1) - 1u;
		if (sysctlbyname("hw.perflevel1.name", out.level1, &s1, nullptr, 0) != 0) {
			out.level1[0] = '\0';
		} else {
			out.level1[std::min(s1, sizeof(out.level1) - 1u)] = '\0';
		}
		out.is_super_plus_perf =
			(std::strcmp(out.level0, "Super") == 0) &&
			(std::strcmp(out.level1, "Performance") == 0);
		return out;
	}();
	return info;
}

/// Refcounted NSActivityUserInitiated | NSActivityLatencyCritical process activity token.
void acquire_latency_activity() noexcept;
void release_latency_activity() noexcept;
/// Posts live thermal + power-state notifications and waits with a bounded timeout (deadlock regression test).
[[nodiscard]] bool test_thermal_observer_notification_roundtrip() noexcept;

// --- Runtime-gated ARM64 wait/event primitives (SEVL / WFE / FEAT_WFxT) ---

[[nodiscard]] inline bool cpu_has_wfxt() noexcept {
	static const bool supported = []() noexcept {
		uint32_t value = 0u;
		size_t size = sizeof(value);
		return (sysctlbyname("hw.optional.arm.FEAT_WFxT", &value, &size, nullptr, 0) == 0) && (value != 0u);
	}();
	return supported;
}

[[nodiscard]] inline uint64_t cpu_cntfrq_hz() noexcept {
	static const uint64_t freq = []() noexcept {
		uint64_t value = 0u;
		asm volatile("mrs %0, cntfrq_el0" : "=r"(value));
		return (value > 0u) ? value : 24'000'000ull;
	}();
	return freq;
}

[[nodiscard]] BOIL_FORCE_INLINE uint64_t cpu_read_cntvct() noexcept {
	uint64_t value = 0u;
	asm volatile("mrs %0, cntvct_el0" : "=r"(value));
	return value;
}

[[nodiscard]] inline uint64_t us_to_cntvct_ticks(uint32_t us) noexcept {
	if (us == 0u) {
		return 0u;
	}
	const uint64_t hz = cpu_cntfrq_hz();
	const uint64_t ticks = (hz * static_cast<uint64_t>(us)) / 1'000'000ull;
	return (ticks > 0u) ? ticks : 1ull;
}

BOIL_FORCE_INLINE void cpu_yield() noexcept {
	asm volatile("yield" ::: "memory");
}

BOIL_FORCE_INLINE void cpu_sevl() noexcept {
	asm volatile("sevl" ::: "memory");
}

BOIL_FORCE_INLINE void cpu_sev() noexcept {
	asm volatile("dsb ishst\n\tsev" ::: "memory");
}

BOIL_FORCE_INLINE void cpu_wfe() noexcept {
	asm volatile("wfe" ::: "memory");
}

BOIL_FORCE_INLINE void cpu_wfet_until(uint64_t deadline) noexcept {
	// Raw ARMv8.7-A WFET x0 encoding (0xD5031000) so builds targeting apple-m1 still compile cleanly;
	// callers MUST gate execution behind cpu_has_wfxt().
	asm volatile(
		"mov x0, %0\n\t"
		".inst 0xd5031000\n\t"
		:
		: "r"(deadline)
		: "x0", "memory");
}

inline void cpu_wait_event_us(uint32_t timeout_us) noexcept {
	if (cpu_has_wfxt() && timeout_us > 0u) {
		cpu_wfet_until(cpu_read_cntvct() + us_to_cntvct_ticks(timeout_us));
	} else {
		cpu_yield();
	}
}

/// Arms the exclusive monitor on `atom` and waits in WFE/WFET while its value equals `expected`.
/// Any store to `atom`'s cache line clears the monitor and sets the event register (no lost wakeups).
inline void wait_u32_if_equal(
	const std::atomic<uint32_t> &atom,
	uint32_t expected,
	uint32_t wfe_timeout_us = 1u) noexcept
{
	static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t));
	static_assert(std::atomic<uint32_t>::is_always_lock_free);
	const uint32_t *const ptr = reinterpret_cast<const uint32_t *>(&atom);
	uint32_t observed = 0u;
	if (cpu_has_wfxt() && wfe_timeout_us > 0u) {
		const uint64_t deadline = cpu_read_cntvct() + us_to_cntvct_ticks(wfe_timeout_us);
		asm volatile(
			"ldxr %w0, [%1]\n\t"
			"cmp %w0, %w2\n\t"
			"b.ne 1f\n\t"
			"mov x0, %3\n\t"
			".inst 0xd5031000\n\t"
			"1:\n\t"
			"clrex\n\t"
			: "=&r"(observed)
			: "r"(ptr), "r"(expected), "r"(deadline)
			: "x0", "cc", "memory");
	} else {
		asm volatile(
			"ldxr %w0, [%1]\n\t"
			"cmp %w0, %w2\n\t"
			"b.ne 1f\n\t"
			"wfe\n\t"
			"1:\n\t"
			"clrex\n\t"
			: "=&r"(observed)
			: "r"(ptr), "r"(expected)
			: "cc", "memory");
	}
}

/// Arms the exclusive monitor on `atom` and waits in WFE/WFET while its value equals `expected`.
inline void wait_u64_if_equal(
	const std::atomic<uint64_t> &atom,
	uint64_t expected,
	uint32_t wfe_timeout_us = 1u) noexcept
{
	static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t));
	static_assert(std::atomic<uint64_t>::is_always_lock_free);
	const uint64_t *const ptr = reinterpret_cast<const uint64_t *>(&atom);
	uint64_t observed = 0u;
	if (cpu_has_wfxt() && wfe_timeout_us > 0u) {
		const uint64_t deadline = cpu_read_cntvct() + us_to_cntvct_ticks(wfe_timeout_us);
		asm volatile(
			"ldxr %0, [%1]\n\t"
			"cmp %0, %2\n\t"
			"b.ne 1f\n\t"
			"mov x0, %3\n\t"
			".inst 0xd5031000\n\t"
			"1:\n\t"
			"clrex\n\t"
			: "=&r"(observed)
			: "r"(ptr), "r"(expected), "r"(deadline)
			: "x0", "cc", "memory");
	} else {
		asm volatile(
			"ldxr %0, [%1]\n\t"
			"cmp %0, %2\n\t"
			"b.ne 1f\n\t"
			"wfe\n\t"
			"1:\n\t"
			"clrex\n\t"
			: "=&r"(observed)
			: "r"(ptr), "r"(expected)
			: "cc", "memory");
	}
}

/// Short yield backoff transitioning to monitor-armed WFE/WFET while `atom == expected`.
inline void backoff_wait_u32_equal(
	const std::atomic<uint32_t> &atom,
	uint32_t expected,
	uint32_t yield_spins = 16u,
	uint32_t wfe_timeout_us = 1u) noexcept
{
	for (uint32_t i = 0u; i < yield_spins; ++i) {
		cpu_yield();
		if (atom.load(std::memory_order_relaxed) != expected) {
			return;
		}
	}
	wait_u32_if_equal(atom, expected, wfe_timeout_us);
}

// --- Dynamic Hetero-FAC2, E-core tail cutoff & all-core break-even math ---

inline constexpr float kDefaultHeteroRho = 1.5f;
inline constexpr float kMinHeteroRho = 1.0f;
inline constexpr float kMaxHeteroRho = 4.0f;
inline constexpr float kHeteroEmaAlpha = 0.2f;
inline constexpr double kMinSampleNsForRhoUpdate = 5'000.0;

[[nodiscard]] constexpr uint32_t ceil_to_u32(double value) noexcept {
	if (!(value > 0.0)) {
		return 0u;
	}
	constexpr double kMaxU32 = static_cast<double>(std::numeric_limits<uint32_t>::max());
	if (value >= kMaxU32) {
		return std::numeric_limits<uint32_t>::max();
	}
	const uint32_t trunc = static_cast<uint32_t>(value);
	return (static_cast<double>(trunc) < value) ? (trunc + 1u) : trunc;
}

[[nodiscard]] constexpr float clamp_hetero_rho(float rho) noexcept {
	if (!(rho >= kMinHeteroRho)) {
		return (rho != rho) ? kDefaultHeteroRho : kMinHeteroRho;
	}
	return (rho > kMaxHeteroRho) ? kMaxHeteroRho : rho;
}

/// Effective P-core equivalents: P_eff = P_P + P_E / rho.
[[nodiscard]] constexpr double compute_effective_p_cores(
	uint32_t p_cores,
	uint32_t e_cores,
	float rho) noexcept
{
	const double r = static_cast<double>(clamp_hetero_rho(rho));
	return static_cast<double>(p_cores) + (static_cast<double>(e_cores) / r);
}

/// Hetero-FAC2 / Weighted Factoring chunk sizing:
///   C_P(R) = max(C_min_P, ceil(R / (alpha * P_eff)))
///   C_E(R) = max(C_min_E, ceil(R / (alpha * rho * P_eff)))
/// Use alpha = 2 for high-variance loops, alpha = 1 for uniform loops.
[[nodiscard]] constexpr uint32_t compute_hetero_chunk(
	uint64_t remaining,
	uint32_t p_cores,
	uint32_t e_cores,
	float rho,
	bool is_eff,
	float alpha = 2.0f,
	uint32_t min_chunk_p = 16u,
	uint32_t min_chunk_e = 16u) noexcept
{
	if (remaining == 0u) {
		return 0u;
	}
	const double r = static_cast<double>(clamp_hetero_rho(rho));
	const double a = (alpha > 0.0f) ? static_cast<double>(alpha) : 2.0;
	const uint32_t min_chunk = std::max(1u, is_eff ? min_chunk_e : min_chunk_p);
	double p_eff = compute_effective_p_cores(p_cores, e_cores, static_cast<float>(r));
	if (p_eff < 1.0) {
		p_eff = 1.0;
	}
	const double denom = a * p_eff * (is_eff ? r : 1.0);
	const uint32_t fac = ceil_to_u32(static_cast<double>(remaining) / denom);
	const uint32_t bounded = std::max(min_chunk, fac);
	return (static_cast<uint64_t>(bounded) > remaining)
		? static_cast<uint32_t>(remaining)
		: bounded;
}

/// Dynamic E-core tail cutoff: R <= ceil(P_P * (rho * C_min_E + wake_items)).
/// Returns 0 if p_cores == 0 so E-only configurations always drain remaining work.
[[nodiscard]] constexpr uint32_t compute_e_core_tail_cutoff(
	uint32_t p_cores,
	float rho,
	uint32_t min_chunk_e = 16u,
	float wake_items = 2.0f) noexcept
{
	if (p_cores == 0u) {
		return 0u;
	}
	const double r = static_cast<double>(clamp_hetero_rho(rho));
	const double wake = (wake_items > 0.0f) ? static_cast<double>(wake_items) : 0.0;
	return ceil_to_u32(static_cast<double>(p_cores) * (r * static_cast<double>(min_chunk_e) + wake));
}

/// Break-even multiplier P_eff / (P_eff - P_P) for fanning out onto E-cores.
/// Returns 0 if e_cores == 0 (all-core fanout provides zero extra throughput).
[[nodiscard]] constexpr double compute_all_core_breakeven_multiplier(
	uint32_t p_cores,
	uint32_t e_cores,
	float rho) noexcept
{
	if (e_cores == 0u) {
		return 0.0;
	}
	const double p_eff = compute_effective_p_cores(p_cores, e_cores, rho);
	const double gain = p_eff - static_cast<double>(p_cores);
	if (!(gain > 0.0)) {
		return 0.0;
	}
	return p_eff / gain;
}

/// Item-count break-even gate scaled dynamically by core counts and observed E/P ratio rho:
///   N >= ceil(P_P * min_work_per_p_core * (P_eff / (P_eff - P_P)))
[[nodiscard]] constexpr uint32_t compute_all_core_min_items(
	uint32_t p_cores,
	uint32_t e_cores,
	float rho,
	uint32_t min_work_per_p_core = 32u) noexcept
{
	const double mult = compute_all_core_breakeven_multiplier(p_cores, e_cores, rho);
	if (!(mult > 0.0)) {
		return std::numeric_limits<uint32_t>::max();
	}
	if (p_cores == 0u || min_work_per_p_core == 0u) {
		return 0u;
	}
	return ceil_to_u32(static_cast<double>(p_cores) * static_cast<double>(min_work_per_p_core) * mult);
}

/// Time-domain break-even gate: T_{P_P} > wake_oh_us * (P_eff / (P_eff - P_P)).
[[nodiscard]] constexpr bool should_use_all_cores_time(
	double est_p_core_us,
	double wake_overhead_us,
	uint32_t p_cores,
	uint32_t e_cores,
	float rho) noexcept
{
	const double mult = compute_all_core_breakeven_multiplier(p_cores, e_cores, rho);
	if (!(mult > 0.0) || !(wake_overhead_us >= 0.0)) {
		return false;
	}
	return est_p_core_us > (wake_overhead_us * mult);
}

[[nodiscard]] constexpr bool should_use_all_cores_items(
	uint32_t item_count,
	uint32_t min_work_per_p_core,
	uint32_t p_cores,
	uint32_t e_cores,
	float rho,
	bool allow_all_core_fanout,
	bool has_discrete_perf_tiers) noexcept
{
	if (!allow_all_core_fanout || !has_discrete_perf_tiers || e_cores == 0u || p_cores == 0u) {
		return false;
	}
	return item_count >= compute_all_core_min_items(p_cores, e_cores, rho, min_work_per_p_core);
}

/// Lightweight lock-free EMA tracker for observed E-to-P per-item execution ratio rho = t_E / t_P.
struct HeteroSchedulingModel {
	std::atomic<float> rho{kDefaultHeteroRho};
	std::atomic<float> p_ns_per_item{0.0f};

	[[nodiscard]] float current_rho() const noexcept {
		return clamp_hetero_rho(rho.load(std::memory_order_relaxed));
	}

	void record_paired_samples(
		double p_total_ns,
		uint64_t p_items,
		double e_total_ns,
		uint64_t e_items) noexcept
	{
		if (p_items == 0u || e_items == 0u ||
			!std::isfinite(p_total_ns) || !std::isfinite(e_total_ns) ||
			!(p_total_ns >= kMinSampleNsForRhoUpdate) ||
			!(e_total_ns >= kMinSampleNsForRhoUpdate))
		{
			return;
		}
		const double obs_p = p_total_ns / static_cast<double>(p_items);
		const double obs_e = e_total_ns / static_cast<double>(e_items);
		if (!(obs_p > 0.0) || !(obs_e > 0.0)) {
			return;
		}
		const float obs_rho = clamp_hetero_rho(static_cast<float>(obs_e / obs_p));
		const float prev_rho = current_rho();
		const float next_rho = clamp_hetero_rho(
			prev_rho * (1.0f - kHeteroEmaAlpha) + obs_rho * kHeteroEmaAlpha);
		rho.store(next_rho, std::memory_order_relaxed);

		const float prev_p = p_ns_per_item.load(std::memory_order_relaxed);
		const float obs_p_f = static_cast<float>(obs_p);
		const float next_p = (prev_p > 0.0f)
			? (prev_p * (1.0f - kHeteroEmaAlpha) + obs_p_f * kHeteroEmaAlpha)
			: obs_p_f;
		p_ns_per_item.store(next_p, std::memory_order_relaxed);
	}
};

struct HeteroJobStats {
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint64_t> p_ticks{0u};
	std::atomic<uint32_t> p_items{0u};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint64_t> e_ticks{0u};
	std::atomic<uint32_t> e_items{0u};
};

struct HeteroJobParams {
	uint32_t p_cores = 0u;
	uint32_t e_cores = 0u;
	float rho = kDefaultHeteroRho;
	uint32_t min_chunk = 16u;
	HeteroJobStats *stats = nullptr;
};

/// Dynamic work-stealing loop using Hetero-FAC2 chunk tapering and E-core tail cutoff.
/// Returns the total number of items executed by the calling thread.
template <typename Fn>
[[nodiscard]] inline uint32_t run_chunks_hetero(
	std::atomic<uint64_t> &cursor,
	uint32_t count,
	uint32_t p_cores,
	uint32_t e_cores,
	float rho,
	bool is_eff,
	float alpha,
	uint32_t min_chunk_p,
	uint32_t min_chunk_e,
	float wake_items,
	Fn &&fn) noexcept
{
	const uint32_t tail_cutoff = is_eff
		? compute_e_core_tail_cutoff(p_cores, rho, min_chunk_e, wake_items)
		: 0u;
	uint32_t items_done = 0u;

	while (true) {
		uint64_t cur = cursor.load(std::memory_order_relaxed);
		while (true) {
			if (cur >= count) {
				return items_done;
			}
			const uint64_t rem = static_cast<uint64_t>(count) - cur;
			if (is_eff && rem <= tail_cutoff) {
				return items_done;
			}
			const uint32_t chunk = compute_hetero_chunk(
				rem, p_cores, e_cores, rho, is_eff, alpha, min_chunk_p, min_chunk_e);
			if (cursor.compare_exchange_weak(
					cur, cur + chunk, std::memory_order_relaxed, std::memory_order_relaxed))
			{
				const uint32_t begin = static_cast<uint32_t>(cur);
				fn(begin, begin + chunk);
				items_done += chunk;
				break;
			}
		}
	}
}

} // namespace boil::substrate

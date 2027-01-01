// Boil Physics Engine — Layer 1 Apple Silicon Thermal Governor & Adaptive Budget
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>

#include <cstdint>
#include <limits>

namespace boil::substrate {

enum class ThermalLevel : uint8_t {
	Nominal = 0,
	Fair = 1,
	Serious = 2,
	Critical = 3,
};

enum class PowerMode : uint8_t {
	Performance = 0,
	Balanced = 1,
	BatterySaver = 2,
	CpuOnly = 3,
};

/// Apple Silicon heterogeneous hardware topology discovered via sysctlbyname.
struct HardwareTopology {
	uint32_t perf_cores = 0;         ///< hw.perflevel0.physicalcpu (Super / P cores)
	uint32_t eff_cores = 0;          ///< hw.perflevel1.physicalcpu (Performance / E cores)
	uint32_t total_cores = 0;        ///< Total physical CPU cores across clusters
	uint64_t ram_bytes = 0;          ///< hw.memsize (unified memory size)
	uint64_t l2_cache_bytes = 0;     ///< hw.l2cachesize (or perf cluster fallback)
	uint64_t perf_l2_cache_bytes = 0;///< hw.perflevel0.l2cachesize
	uint64_t eff_l2_cache_bytes = 0; ///< hw.perflevel1.l2cachesize
	uint32_t cache_line_bytes = BOIL_CACHE_LINE_SIZE;

	[[nodiscard]] constexpr bool has_discrete_perf_tiers() const noexcept {
		return perf_cores > 0u && eff_cores > 0u;
	}

	/// Probes the running Apple Silicon host via sysctlbyname.
	[[nodiscard]] static HardwareTopology probe() noexcept;
};

/// Per-step execution policy implementing Option C Power-Aware Adaptive Hybrid.
struct AdaptiveBudget {
	static constexpr uint32_t kDisableOffloadThreshold = std::numeric_limits<uint32_t>::max();

	uint32_t rigid_gpu_threshold = 10'000u;
	uint32_t soft_gpu_threshold = 5'000u;
	uint32_t fluid_grid_max_dim = 64u; ///< 0 selects 2.5D shallow-water fallback.
	uint32_t velocity_solver_iters = 12u;
	uint32_t position_solver_iters = 3u;
	bool allow_gpu_offload = true;
	bool allow_sme2 = true;
	bool prefer_ecores_for_light_work = true;
	bool allow_all_core_fanout = false;
	ThermalLevel thermal_level = ThermalLevel::Nominal;
	PowerMode power_mode = PowerMode::Balanced;
	bool low_power_mode = false;
	bool gpu_render_active = true;

	[[nodiscard]] constexpr bool should_offload_rigid(uint32_t body_count) const noexcept {
		return allow_gpu_offload && body_count >= rigid_gpu_threshold;
	}

	[[nodiscard]] constexpr bool should_offload_soft(uint32_t node_count) const noexcept {
		return allow_gpu_offload && node_count >= soft_gpu_threshold;
	}
};

/// Pure helper computing AdaptiveBudget from explicit inputs (usable without Obj-C queries).
[[nodiscard]] constexpr AdaptiveBudget compute_adaptive_budget(
	ThermalLevel thermal,
	bool low_power_mode,
	PowerMode mode,
	bool gpu_render_active = true,
	bool scale_solver_iters_thermally = false) noexcept
{
	AdaptiveBudget budget{};
	budget.thermal_level = thermal;
	budget.power_mode = mode;
	budget.low_power_mode = low_power_mode;
	budget.gpu_render_active = gpu_render_active;

	// SME2 stays active in Nominal/Fair (and Serious) for high perf/watt; disabled in Critical.
	budget.allow_sme2 = (thermal != ThermalLevel::Critical);

	// Prefer E-cores for light work in Balanced/BatterySaver or under thermal/LPM pressure.
	budget.prefer_ecores_for_light_work =
		(mode == PowerMode::Balanced) ||
		(mode == PowerMode::BatterySaver) ||
		low_power_mode ||
		(thermal == ThermalLevel::Serious) ||
		(thermal == ThermalLevel::Critical);

	// Dual-pool fanout across Performance + Efficiency cores is allowed only in Performance mode
	// when thermals are Nominal/Fair and Low Power Mode is disabled.
	budget.allow_all_core_fanout =
		(mode == PowerMode::Performance) &&
		!low_power_mode &&
		(thermal == ThermalLevel::Nominal || thermal == ThermalLevel::Fair);

	// Velocity & position solver iteration budgets.
	// Keep rigid-body solver iterations deterministic across live thermal states in
	// CpuOnly/Balanced/Performance unless thermal scaling is explicitly opted into.
	if (scale_solver_iters_thermally) {
		if (thermal == ThermalLevel::Critical) {
			budget.velocity_solver_iters = 4u;
			budget.position_solver_iters = 1u;
		} else if (thermal == ThermalLevel::Serious || low_power_mode || mode == PowerMode::BatterySaver) {
			budget.velocity_solver_iters = 6u;
			budget.position_solver_iters = 1u;
		} else if (thermal == ThermalLevel::Fair) {
			budget.velocity_solver_iters = 8u;
			budget.position_solver_iters = 2u;
		} else {
			budget.velocity_solver_iters = 12u;
			budget.position_solver_iters = 3u;
		}
	} else if (mode == PowerMode::BatterySaver) {
		if (thermal == ThermalLevel::Critical) {
			budget.velocity_solver_iters = 6u;
			budget.position_solver_iters = 1u;
		} else if (thermal == ThermalLevel::Serious || thermal == ThermalLevel::Fair) {
			budget.velocity_solver_iters = 8u;
			budget.position_solver_iters = 2u;
		} else {
			budget.velocity_solver_iters = 10u;
			budget.position_solver_iters = 2u;
		}
	} else {
		budget.velocity_solver_iters = 12u;
		budget.position_solver_iters = 3u;
	}

	// Fluid volumetric grid dimension cap (0 = 2.5D shallow-water fallback).
	if (mode == PowerMode::CpuOnly || thermal == ThermalLevel::Critical) {
		budget.fluid_grid_max_dim = 0u;
	} else if (thermal == ThermalLevel::Serious || low_power_mode || mode == PowerMode::BatterySaver) {
		budget.fluid_grid_max_dim = 32u;
	} else if (mode == PowerMode::Performance && thermal == ThermalLevel::Nominal) {
		budget.fluid_grid_max_dim = 128u;
	} else {
		budget.fluid_grid_max_dim = 64u;
	}

	// GPU offload eligibility and wake-break-even thresholds.
	if (mode == PowerMode::CpuOnly || thermal == ThermalLevel::Critical) {
		budget.allow_gpu_offload = false;
		budget.rigid_gpu_threshold = AdaptiveBudget::kDisableOffloadThreshold;
		budget.soft_gpu_threshold = AdaptiveBudget::kDisableOffloadThreshold;
		return budget;
	}

	budget.allow_gpu_offload = true;

	switch (mode) {
	case PowerMode::Performance:
		if (thermal == ThermalLevel::Serious) {
			budget.rigid_gpu_threshold = 20'000u;
			budget.soft_gpu_threshold = 12'000u;
		} else if (thermal == ThermalLevel::Fair) {
			budget.rigid_gpu_threshold = 10'000u;
			budget.soft_gpu_threshold = 5'000u;
		} else {
			budget.rigid_gpu_threshold = 6'000u;
			budget.soft_gpu_threshold = 3'000u;
		}
		break;
	case PowerMode::Balanced:
		if (thermal == ThermalLevel::Serious) {
			budget.rigid_gpu_threshold = 20'000u;
			budget.soft_gpu_threshold = 12'000u;
		} else {
			budget.rigid_gpu_threshold = 10'000u;
			budget.soft_gpu_threshold = 5'000u;
		}
		break;
	case PowerMode::BatterySaver:
		budget.rigid_gpu_threshold = 20'000u;
		budget.soft_gpu_threshold = 12'000u;
		break;
	case PowerMode::CpuOnly:
		budget.allow_gpu_offload = false;
		budget.rigid_gpu_threshold = AdaptiveBudget::kDisableOffloadThreshold;
		budget.soft_gpu_threshold = AdaptiveBudget::kDisableOffloadThreshold;
		return budget;
	}

	if (low_power_mode) {
		if (budget.rigid_gpu_threshold < 20'000u) {
			budget.rigid_gpu_threshold = 20'000u;
		}
		if (budget.soft_gpu_threshold < 12'000u) {
			budget.soft_gpu_threshold = 12'000u;
		}
	}

	// If headless / GPU asleep, double break-even thresholds (or disable offload under LPM BatterySaver)
	// to avoid cold GPU wake power burn.
	if (!gpu_render_active) {
		if (mode == PowerMode::BatterySaver && (low_power_mode || thermal == ThermalLevel::Serious)) {
			budget.allow_gpu_offload = false;
			budget.rigid_gpu_threshold = AdaptiveBudget::kDisableOffloadThreshold;
			budget.soft_gpu_threshold = AdaptiveBudget::kDisableOffloadThreshold;
		} else {
			constexpr uint32_t kMaxBeforeDouble = AdaptiveBudget::kDisableOffloadThreshold / 2u;
			budget.rigid_gpu_threshold =
				(budget.rigid_gpu_threshold > kMaxBeforeDouble)
					? AdaptiveBudget::kDisableOffloadThreshold
					: (budget.rigid_gpu_threshold * 2u);
			budget.soft_gpu_threshold =
				(budget.soft_gpu_threshold > kMaxBeforeDouble)
					? AdaptiveBudget::kDisableOffloadThreshold
					: (budget.soft_gpu_threshold * 2u);
		}
	}

	return budget;
}

/// Queries live macOS/iOS NSProcessInfo thermal state & Low Power Mode (pure C++ interface).
class BOIL_EXPORT ThermalGovernor {
public:
	ThermalGovernor() noexcept = default;

	[[nodiscard]] ThermalLevel query_thermal_level() const noexcept;
	[[nodiscard]] bool is_low_power_mode() const noexcept;

	[[nodiscard]] AdaptiveBudget evaluate_budget(
		PowerMode mode = PowerMode::Balanced,
		bool gpu_render_active = true) const noexcept;

	/// Deterministic override for unit tests and profiling sweeps (lock-free).
	void set_override_for_testing(ThermalLevel level, bool low_power_mode) noexcept;
	void clear_override_for_testing() noexcept;
	[[nodiscard]] bool has_override_for_testing() const noexcept;

	/// Explicit opt-in to reduce rigid solver iterations under live thermal pressure.
	bool scale_solver_iters_thermally = false;

private:
	// Packed: bit 0 = override active, bits 1..2 = ThermalLevel, bit 3 = low_power_mode.
	// Stored via plain byte with atomic intrinsics in .mm to avoid <atomic> bloat if unneeded.
	alignas(4) mutable uint32_t m_override_state = 0u;
};

} // namespace boil::substrate

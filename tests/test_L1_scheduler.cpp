// Boil Physics Engine — Layer 1 Thermal Governor & Job Scheduler Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L1_substrate/job_scheduler.hpp"
#include "L1_substrate/thermal_governor.hpp"

#include <mach/mach_time.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using boil::substrate::AdaptiveBudget;
using boil::substrate::HardwareTopology;
using boil::substrate::JobScheduler;
using boil::substrate::JobSchedulerConfig;
using boil::substrate::JobTier;
using boil::substrate::PowerMode;
using boil::substrate::ThermalGovernor;
using boil::substrate::ThermalLevel;

struct OverrideGuard {
	ThermalGovernor &gov;
	explicit OverrideGuard(ThermalGovernor &g) noexcept : gov(g) {}
	~OverrideGuard() noexcept { gov.clear_override_for_testing(); }
};

[[nodiscard]] uint64_t ticks_to_ns(uint64_t ticks) noexcept {
	mach_timebase_info_data_t info{};
	mach_timebase_info(&info);
	return (ticks * info.numer) / info.denom;
}

[[nodiscard]] uint64_t median_ns(std::vector<uint64_t> &samples) noexcept {
	std::sort(samples.begin(), samples.end());
	return samples[samples.size() / 2u];
}

void verify_parallel_sum(JobScheduler &sched, uint32_t count, uint32_t grain, JobTier tier) {
	std::vector<uint32_t> visited(count, 0u);
	std::atomic<uint64_t> total{0u};

	sched.parallel_for(
		count,
		grain,
		[&](uint32_t begin, uint32_t end) {
			uint64_t local_sum = 0u;
			for (uint32_t i = begin; i < end; ++i) {
				visited[i] += 1u;
				local_sum += static_cast<uint64_t>(i + 1u);
			}
			total.fetch_add(local_sum, std::memory_order_relaxed);
		},
		tier);

	const uint64_t expected = (static_cast<uint64_t>(count) * (static_cast<uint64_t>(count) + 1u)) / 2u;
	CHECK(total.load(std::memory_order_relaxed) == expected);
	uint32_t mismatches = 0u;
	for (uint32_t i = 0u; i < count; ++i) {
		if (visited[i] != 1u) {
			++mismatches;
		}
	}
	CHECK(mismatches == 0u);
}

} // namespace

TEST_SUITE("L1_Scheduler") {
	TEST_CASE("HardwareTopologyProbe") {
		const HardwareTopology topo = HardwareTopology::probe();
		std::printf(
			"[L1_Scheduler] HardwareTopology: perf=%u eff=%u total=%u ram=%.1f GiB l2=%llu KiB perf_l2=%llu KiB eff_l2=%llu KiB line=%u B\n",
			topo.perf_cores,
			topo.eff_cores,
			topo.total_cores,
			static_cast<double>(topo.ram_bytes) / (1024.0 * 1024.0 * 1024.0),
			static_cast<unsigned long long>(topo.l2_cache_bytes / 1024u),
			static_cast<unsigned long long>(topo.perf_l2_cache_bytes / 1024u),
			static_cast<unsigned long long>(topo.eff_l2_cache_bytes / 1024u),
			topo.cache_line_bytes);

		CHECK(topo.total_cores >= 1u);
		CHECK(topo.perf_cores >= 1u);
		CHECK(topo.total_cores >= topo.perf_cores + topo.eff_cores);
		CHECK(topo.ram_bytes > 0u);
		CHECK(topo.l2_cache_bytes > 0u);
		CHECK(topo.cache_line_bytes == BOIL_CACHE_LINE_SIZE);
	}

	TEST_CASE("ThermalGovernorLiveQuery") {
		ThermalGovernor gov{};
		CHECK_FALSE(gov.has_override_for_testing());

		const ThermalLevel live_level = gov.query_thermal_level();
		const bool live_lpm = gov.is_low_power_mode();
		const AdaptiveBudget live_budget = gov.evaluate_budget(PowerMode::Balanced, true);

		std::printf(
			"[L1_Scheduler] Live ThermalGovernor: level=%u lpm=%d rigid_thr=%u soft_thr=%u fluid_dim=%u vel_iters=%u pos_iters=%u\n",
			static_cast<unsigned>(live_level),
			live_lpm ? 1 : 0,
			live_budget.rigid_gpu_threshold,
			live_budget.soft_gpu_threshold,
			live_budget.fluid_grid_max_dim,
			live_budget.velocity_solver_iters,
			live_budget.position_solver_iters);

		CHECK(static_cast<uint8_t>(live_level) <= static_cast<uint8_t>(ThermalLevel::Critical));
		// Default Balanced mode keeps rigid solver iterations fixed across live thermal states.
		CHECK(live_budget.velocity_solver_iters == 12u);
		CHECK(live_budget.position_solver_iters == 3u);
	}

	TEST_CASE("ThermalGovernorStateMatrix") {
		ThermalGovernor gov{};
		OverrideGuard guard(gov);
		CHECK_FALSE(gov.scale_solver_iters_thermally);

		// Verify key Option C policy points directly with default deterministic solver iterations.
		gov.set_override_for_testing(ThermalLevel::Nominal, false);
		CHECK(gov.has_override_for_testing());
		{
			const AdaptiveBudget b = gov.evaluate_budget(PowerMode::Balanced, true);
			CHECK(b.rigid_gpu_threshold == 10'000u);
			CHECK(b.soft_gpu_threshold == 5'000u);
			CHECK(b.fluid_grid_max_dim == 64u);
			CHECK(b.velocity_solver_iters == 12u);
			CHECK(b.position_solver_iters == 3u);
			CHECK(b.allow_gpu_offload);
			CHECK(b.allow_sme2);
			CHECK(b.prefer_ecores_for_light_work);
			CHECK_FALSE(b.allow_all_core_fanout);
			CHECK_FALSE(b.should_offload_rigid(9'999u));
			CHECK(b.should_offload_rigid(10'000u));
			CHECK_FALSE(b.should_offload_soft(4'999u));
			CHECK(b.should_offload_soft(5'000u));

			const AdaptiveBudget p = gov.evaluate_budget(PowerMode::Performance, true);
			CHECK(p.rigid_gpu_threshold == 6'000u);
			CHECK(p.soft_gpu_threshold == 3'000u);
			CHECK(p.fluid_grid_max_dim == 128u);
			CHECK(p.velocity_solver_iters == 12u);
			CHECK(p.position_solver_iters == 3u);
			CHECK(p.allow_gpu_offload);
			CHECK(p.allow_sme2);
			CHECK_FALSE(p.prefer_ecores_for_light_work);
			CHECK(p.allow_all_core_fanout);

			const AdaptiveBudget s = gov.evaluate_budget(PowerMode::BatterySaver, true);
			CHECK(s.rigid_gpu_threshold == 20'000u);
			CHECK(s.soft_gpu_threshold == 12'000u);
			CHECK(s.fluid_grid_max_dim == 32u);
			CHECK(s.velocity_solver_iters == 10u);
			CHECK(s.position_solver_iters == 2u);
			CHECK(s.prefer_ecores_for_light_work);
			CHECK_FALSE(s.allow_all_core_fanout);

			const AdaptiveBudget c = gov.evaluate_budget(PowerMode::CpuOnly, true);
			CHECK_FALSE(c.allow_gpu_offload);
			CHECK(c.rigid_gpu_threshold == AdaptiveBudget::kDisableOffloadThreshold);
			CHECK(c.soft_gpu_threshold == AdaptiveBudget::kDisableOffloadThreshold);
			CHECK(c.fluid_grid_max_dim == 0u);
			CHECK(c.velocity_solver_iters == 12u);
			CHECK(c.position_solver_iters == 3u);
			CHECK_FALSE(c.allow_all_core_fanout);
			CHECK_FALSE(c.should_offload_rigid(1'000'000u));
		}

		// Full 4 x 4 x 2 x 2 matrix checks for monotonicity, invariants, and cold-GPU wake guard.
		const std::array<ThermalLevel, 4> levels = {
			ThermalLevel::Nominal,
			ThermalLevel::Fair,
			ThermalLevel::Serious,
			ThermalLevel::Critical,
		};
		const std::array<PowerMode, 4> modes = {
			PowerMode::Performance,
			PowerMode::Balanced,
			PowerMode::BatterySaver,
			PowerMode::CpuOnly,
		};

		for (PowerMode mode : modes) {
			for (bool lpm : {false, true}) {
				uint32_t prev_vel = 100u;
				uint32_t prev_pos = 100u;
				uint32_t prev_fluid = 1000u;

				for (ThermalLevel level : levels) {
					gov.set_override_for_testing(level, lpm);
					CHECK(gov.query_thermal_level() == level);
					CHECK(gov.is_low_power_mode() == lpm);

					const AdaptiveBudget active = gov.evaluate_budget(mode, true);
					const AdaptiveBudget asleep = gov.evaluate_budget(mode, false);

					// Monotonic degradation across thermal states.
					CHECK(active.velocity_solver_iters <= prev_vel);
					CHECK(active.position_solver_iters <= prev_pos);
					CHECK(active.fluid_grid_max_dim <= prev_fluid);
					prev_vel = active.velocity_solver_iters;
					prev_pos = active.position_solver_iters;
					prev_fluid = active.fluid_grid_max_dim;

					// Default deterministic solver iterations in Balanced/Performance/CpuOnly;
					// BatterySaver scales down with thermal level.
					if (mode == PowerMode::BatterySaver) {
						if (level == ThermalLevel::Critical) {
							CHECK(active.velocity_solver_iters == 6u);
							CHECK(active.position_solver_iters == 1u);
						} else if (level == ThermalLevel::Serious || level == ThermalLevel::Fair) {
							CHECK(active.velocity_solver_iters == 8u);
							CHECK(active.position_solver_iters == 2u);
						} else {
							CHECK(active.velocity_solver_iters == 10u);
							CHECK(active.position_solver_iters == 2u);
						}
					} else {
						CHECK(active.velocity_solver_iters == 12u);
						CHECK(active.position_solver_iters == 3u);
					}

					// Cold GPU wake guard must raise thresholds (or disable offload).
					CHECK(asleep.rigid_gpu_threshold >= active.rigid_gpu_threshold);
					CHECK(asleep.soft_gpu_threshold >= active.soft_gpu_threshold);
					if (active.allow_gpu_offload && mode != PowerMode::CpuOnly && level != ThermalLevel::Critical) {
						CHECK(asleep.rigid_gpu_threshold > active.rigid_gpu_threshold);
						CHECK(asleep.soft_gpu_threshold > active.soft_gpu_threshold);
					}

					if (level == ThermalLevel::Critical) {
						CHECK_FALSE(active.allow_gpu_offload);
						CHECK_FALSE(active.allow_sme2);
						CHECK(active.fluid_grid_max_dim == 0u);
					} else if (level == ThermalLevel::Nominal || level == ThermalLevel::Fair) {
						CHECK(active.allow_sme2);
					}

					if (mode == PowerMode::Balanced || mode == PowerMode::BatterySaver) {
						CHECK(active.prefer_ecores_for_light_work);
					}
					if (mode == PowerMode::CpuOnly) {
						CHECK_FALSE(active.allow_gpu_offload);
						CHECK(active.fluid_grid_max_dim == 0u);
					}

					const bool expected_all_core =
						(mode == PowerMode::Performance) &&
						!lpm &&
						(level == ThermalLevel::Nominal || level == ThermalLevel::Fair);
					CHECK(active.allow_all_core_fanout == expected_all_core);
					CHECK(asleep.allow_all_core_fanout == expected_all_core);
				}
			}
		}

		// Opt-in thermal solver iteration scaling via ThermalGovernor::scale_solver_iters_thermally.
		ThermalGovernor scaled_gov{};
		OverrideGuard scaled_guard(scaled_gov);
		scaled_gov.scale_solver_iters_thermally = true;
		for (PowerMode mode : modes) {
			for (bool lpm : {false, true}) {
				for (ThermalLevel level : levels) {
					scaled_gov.set_override_for_testing(level, lpm);
					const AdaptiveBudget b = scaled_gov.evaluate_budget(mode, true);
					if (level == ThermalLevel::Critical) {
						CHECK(b.velocity_solver_iters == 4u);
						CHECK(b.position_solver_iters == 1u);
					} else if (level == ThermalLevel::Serious || lpm || mode == PowerMode::BatterySaver) {
						CHECK(b.velocity_solver_iters == 6u);
						CHECK(b.position_solver_iters == 1u);
					} else if (level == ThermalLevel::Fair) {
						CHECK(b.velocity_solver_iters == 8u);
						CHECK(b.position_solver_iters == 2u);
					} else {
						CHECK(b.velocity_solver_iters == 12u);
						CHECK(b.position_solver_iters == 3u);
					}
				}
			}
		}

		gov.clear_override_for_testing();
		CHECK_FALSE(gov.has_override_for_testing());
	}

	TEST_CASE("JobSchedulerParallelForReductions") {
		JobScheduler sched{};
		std::printf(
			"[L1_Scheduler] JobScheduler workers: perf=%u (+caller) eff=%u (+caller)\n",
			sched.perf_worker_count(),
			sched.eff_worker_count());

		// Empty count check.
		std::atomic<uint32_t> empty_calls{0u};
		sched.parallel_for(0u, 1u, [&](uint32_t, uint32_t) { empty_calls.fetch_add(1u); });
		CHECK(empty_calls.load() == 0u);

		const std::array<uint32_t, 4> sizes = {1u, 17u, 10'000u, 500'000u};
		for (JobTier tier : {JobTier::Performance, JobTier::Efficiency}) {
			for (uint32_t n : sizes) {
				const uint32_t grain = (n <= 17u) ? 1u : (n <= 10'000u ? 64u : 1024u);
				verify_parallel_sum(sched, n, grain, tier);
			}
		}
	}

	TEST_CASE("JobSchedulerDynamicLoadBalance") {
		JobScheduler sched{};
		constexpr uint32_t kItems = 256u;

		for (JobTier tier : {JobTier::Performance, JobTier::Efficiency}) {
			std::vector<uint64_t> out(kItems, 0u);
			std::atomic<uint32_t> chunks_run{0u};

			sched.parallel_for(
				kItems,
				4u,
				[&](uint32_t begin, uint32_t end) {
					chunks_run.fetch_add(1u, std::memory_order_relaxed);
					for (uint32_t i = begin; i < end; ++i) {
						// Skew cost heavily toward early indices so static splits would stall.
						const uint32_t spin_iters = (i < 16u) ? 4'000u : 8u;
						uint64_t acc = i + 1u;
						for (uint32_t s = 0u; s < spin_iters; ++s) {
							acc = acc * 6364136223846793005ull + 1442695040888963407ull;
						}
						out[i] = acc;
					}
				},
				tier);

			CHECK(chunks_run.load(std::memory_order_relaxed) == (kItems / 4u));
			uint32_t mismatches = 0u;
			for (uint32_t i = 0u; i < kItems; ++i) {
				const uint32_t spin_iters = (i < 16u) ? 4'000u : 8u;
				uint64_t expected = i + 1u;
				for (uint32_t s = 0u; s < spin_iters; ++s) {
					expected = expected * 6364136223846793005ull + 1442695040888963407ull;
				}
				if (out[i] != expected) {
					++mismatches;
				}
			}
			CHECK(mismatches == 0u);
		}
	}

	TEST_CASE("JobSchedulerAsyncSubmitAndWaitAll") {
		JobScheduler sched{};
		constexpr uint32_t kTasksPerTier = 256u;

		for (uint32_t round = 0u; round < 3u; ++round) {
			std::vector<uint32_t> perf_done(kTasksPerTier, 0u);
			std::vector<uint32_t> eff_done(kTasksPerTier, 0u);

			for (uint32_t i = 0u; i < kTasksPerTier; ++i) {
				CHECK(sched.submit_async([&, i]() { perf_done[i] += 1u; }, JobTier::Performance));
				CHECK(sched.submit_async([&, i]() { eff_done[i] += 1u; }, JobTier::Efficiency));
			}

			sched.wait_all();

			uint32_t perf_mismatches = 0u;
			uint32_t eff_mismatches = 0u;
			for (uint32_t i = 0u; i < kTasksPerTier; ++i) {
				if (perf_done[i] != 1u) {
					++perf_mismatches;
				}
				if (eff_done[i] != 1u) {
					++eff_mismatches;
				}
			}
			CHECK(perf_mismatches == 0u);
			CHECK(eff_mismatches == 0u);
		}
	}

	TEST_CASE("JobSchedulerReentrancyAndZeroWorkerConfig") {
		JobScheduler sched{};
		std::atomic<uint64_t> nested_sum{0u};
		sched.parallel_for(32u, 4u, [&](uint32_t b, uint32_t e) {
			for (uint32_t i = b; i < e; ++i) {
				sched.parallel_for(10u, 2u, [&](uint32_t ib, uint32_t ie) {
					uint64_t local = 0u;
					for (uint32_t j = ib; j < ie; ++j) {
						local += (i + 1u) * (j + 1u);
					}
					nested_sum.fetch_add(local, std::memory_order_relaxed);
				});
			}
		});
		// sum(1..32) * sum(1..10) = 528 * 55 = 29040
		CHECK(nested_sum.load() == 29'040u);

		// Auto grain size (grain_size == 0).
		verify_parallel_sum(sched, 4'096u, 0u, JobTier::Performance);

		// Zero-worker inline fallback config.
		JobSchedulerConfig single_cfg{};
		single_cfg.perf_workers = 0u;
		single_cfg.eff_workers = 0u;
		JobScheduler inline_sched(single_cfg);
		CHECK(inline_sched.perf_worker_count() == 0u);
		CHECK(inline_sched.eff_worker_count() == 0u);
		verify_parallel_sum(inline_sched, 1'024u, 32u, JobTier::Performance);

		uint32_t inline_async = 0u;
		CHECK(inline_sched.submit_async([&]() { inline_async = 42u; }, JobTier::Efficiency));
		inline_sched.wait_all();
		CHECK(inline_async == 42u);
	}

	TEST_CASE("JobSchedulerBarrierLatencyBenchmark") {
		JobScheduler sched{};
		constexpr uint32_t kWarmup = 64u;
		constexpr uint32_t kIters = 500u;

		std::atomic<uint64_t> sink{0u};

		// 1. Inline fast-path (count <= grain_size).
		for (uint32_t i = 0u; i < kWarmup; ++i) {
			sched.parallel_for(16u, 64u, [&](uint32_t b, uint32_t e) {
				sink.fetch_add(e - b, std::memory_order_relaxed);
			});
		}
		std::vector<uint64_t> inline_samples(kIters);
		for (uint32_t i = 0u; i < kIters; ++i) {
			const uint64_t t0 = mach_absolute_time();
			sched.parallel_for(16u, 64u, [&](uint32_t b, uint32_t e) {
				sink.fetch_add(e - b, std::memory_order_relaxed);
			});
			const uint64_t t1 = mach_absolute_time();
			inline_samples[i] = ticks_to_ns(t1 - t0);
		}

		// 2. Multi-worker empty/light barrier (forces fan-out across P-tier workers).
		for (uint32_t i = 0u; i < kWarmup; ++i) {
			sched.parallel_for(64u, 1u, [&](uint32_t b, uint32_t e) {
				sink.fetch_add(e - b, std::memory_order_relaxed);
			});
		}
		std::vector<uint64_t> barrier_samples(kIters);
		for (uint32_t i = 0u; i < kIters; ++i) {
			const uint64_t t0 = mach_absolute_time();
			sched.parallel_for(64u, 1u, [&](uint32_t b, uint32_t e) {
				sink.fetch_add(e - b, std::memory_order_relaxed);
			});
			const uint64_t t1 = mach_absolute_time();
			barrier_samples[i] = ticks_to_ns(t1 - t0);
		}

		// 3. Multi-worker Efficiency-tier barrier.
		for (uint32_t i = 0u; i < kWarmup; ++i) {
			sched.parallel_for(
				64u,
				1u,
				[&](uint32_t b, uint32_t e) { sink.fetch_add(e - b, std::memory_order_relaxed); },
				JobTier::Efficiency);
		}
		std::vector<uint64_t> eff_barrier_samples(kIters);
		for (uint32_t i = 0u; i < kIters; ++i) {
			const uint64_t t0 = mach_absolute_time();
			sched.parallel_for(
				64u,
				1u,
				[&](uint32_t b, uint32_t e) { sink.fetch_add(e - b, std::memory_order_relaxed); },
				JobTier::Efficiency);
			const uint64_t t1 = mach_absolute_time();
			eff_barrier_samples[i] = ticks_to_ns(t1 - t0);
		}

		const uint64_t med_inline = median_ns(inline_samples);
		const uint64_t med_perf_barrier = median_ns(barrier_samples);
		const uint64_t med_eff_barrier = median_ns(eff_barrier_samples);

		std::printf(
			"[L1_Scheduler] Median latency (n=%u): inline=%llu ns | perf_barrier=%llu ns (%.2f us) | eff_barrier=%llu ns (%.2f us)\n",
			kIters,
			static_cast<unsigned long long>(med_inline),
			static_cast<unsigned long long>(med_perf_barrier),
			static_cast<double>(med_perf_barrier) / 1000.0,
			static_cast<unsigned long long>(med_eff_barrier),
			static_cast<double>(med_eff_barrier) / 1000.0);

		CHECK(sink.load() > 0u);
		CHECK(med_inline < 100'000u);
	}

	TEST_CASE("JobSchedulerAllCoreFanout") {
		JobScheduler sched{};
		CHECK(sched.active_worker_count(JobTier::Performance) == sched.perf_worker_count());
		CHECK(sched.active_worker_count(JobTier::All) ==
			(sched.perf_worker_count() + sched.eff_worker_count()));
		if (sched.eff_worker_count() > 0u) {
			CHECK(sched.active_worker_count(JobTier::Efficiency) == sched.eff_worker_count());
		} else {
			CHECK(sched.active_worker_count(JobTier::Efficiency) == sched.perf_worker_count());
		}

		// Empty count check.
		std::atomic<uint32_t> empty_calls{0u};
		sched.parallel_for(0u, 1u, [&](uint32_t, uint32_t) { empty_calls.fetch_add(1u); }, JobTier::All);
		CHECK(empty_calls.load() == 0u);

		// Reductions with explicit and auto grain sizes.
		const std::array<uint32_t, 4> sizes = {1u, 17u, 10'000u, 500'000u};
		for (uint32_t n : sizes) {
			const uint32_t grain = (n <= 17u) ? 1u : (n <= 10'000u ? 64u : 1024u);
			verify_parallel_sum(sched, n, grain, JobTier::All);
		}
		verify_parallel_sum(sched, 4'096u, 0u, JobTier::All);

		// Dynamic load-balance with heavily skewed work cost.
		constexpr uint32_t kItems = 256u;
		std::vector<uint64_t> out(kItems, 0u);
		std::atomic<uint32_t> chunks_run{0u};
		sched.parallel_for(
			kItems,
			4u,
			[&](uint32_t begin, uint32_t end) {
				chunks_run.fetch_add(1u, std::memory_order_relaxed);
				for (uint32_t i = begin; i < end; ++i) {
					const uint32_t spin_iters = (i < 16u) ? 4'000u : 8u;
					uint64_t acc = i + 1u;
					for (uint32_t s = 0u; s < spin_iters; ++s) {
						acc = acc * 6364136223846793005ull + 1442695040888963407ull;
					}
					out[i] = acc;
				}
			},
			JobTier::All);

		CHECK(chunks_run.load(std::memory_order_relaxed) == (kItems / 4u));
		uint32_t mismatches = 0u;
		for (uint32_t i = 0u; i < kItems; ++i) {
			const uint32_t spin_iters = (i < 16u) ? 4'000u : 8u;
			uint64_t expected = i + 1u;
			for (uint32_t s = 0u; s < spin_iters; ++s) {
				expected = expected * 6364136223846793005ull + 1442695040888963407ull;
			}
			if (out[i] != expected) {
				++mismatches;
			}
		}
		CHECK(mismatches == 0u);

		// Nested re-entrancy on JobTier::All.
		std::atomic<uint64_t> nested_sum{0u};
		sched.parallel_for(
			32u,
			4u,
			[&](uint32_t b, uint32_t e) {
				for (uint32_t i = b; i < e; ++i) {
					sched.parallel_for(
						10u,
						2u,
						[&](uint32_t ib, uint32_t ie) {
							uint64_t local = 0u;
							for (uint32_t j = ib; j < ie; ++j) {
								local += (i + 1u) * (j + 1u);
							}
							nested_sum.fetch_add(local, std::memory_order_relaxed);
						},
						JobTier::All);
				}
			},
			JobTier::All);
		CHECK(nested_sum.load() == 29'040u);

		// Async submit / wait_tier routing for JobTier::All.
		constexpr uint32_t kAsyncTasks = 64u;
		std::vector<uint32_t> async_done(kAsyncTasks, 0u);
		for (uint32_t i = 0u; i < kAsyncTasks; ++i) {
			CHECK(sched.submit_async([&, i]() { async_done[i] += 1u; }, JobTier::All));
		}
		sched.wait_tier(JobTier::All);
		uint32_t async_mismatches = 0u;
		for (uint32_t i = 0u; i < kAsyncTasks; ++i) {
			if (async_done[i] != 1u) {
				++async_mismatches;
			}
		}
		CHECK(async_mismatches == 0u);

		// Single-tier fallback (eff_workers = 0) and zero-worker inline fallback.
		JobSchedulerConfig perf_only_cfg{};
		perf_only_cfg.perf_workers = 2u;
		perf_only_cfg.eff_workers = 0u;
		JobScheduler perf_only(perf_only_cfg);
		CHECK(perf_only.active_worker_count(JobTier::All) == perf_only.perf_worker_count());
		CHECK(perf_only.active_worker_count(JobTier::Efficiency) == perf_only.perf_worker_count());
		verify_parallel_sum(perf_only, 2'048u, 32u, JobTier::All);

		JobSchedulerConfig inline_cfg{};
		inline_cfg.perf_workers = 0u;
		inline_cfg.eff_workers = 0u;
		JobScheduler inline_sched(inline_cfg);
		CHECK(inline_sched.active_worker_count(JobTier::All) == 0u);
		verify_parallel_sum(inline_sched, 1'024u, 32u, JobTier::All);
	}

	TEST_CASE("JobSchedulerBurstAndHugeGrainOverflowSafety") {
		JobScheduler sched{};

		// Toggle dynamic all-core burst mode across tiers (including repeated toggles).
		sched.set_all_core_burst(true);
		verify_parallel_sum(sched, 4'096u, 64u, JobTier::All);
		verify_parallel_sum(sched, 4'096u, 64u, JobTier::Efficiency);
		verify_parallel_sum(sched, 4'096u, 64u, JobTier::Performance);
		sched.set_all_core_burst(false);
		verify_parallel_sum(sched, 4'096u, 64u, JobTier::All);
		verify_parallel_sum(sched, 4'096u, 64u, JobTier::Efficiency);

		// Huge grain_size on small/moderate counts (inline fast path).
		for (JobTier tier : {JobTier::Performance, JobTier::Efficiency, JobTier::All}) {
			verify_parallel_sum(sched, 1u, 0x8000'0000u, tier);
			verify_parallel_sum(sched, 17u, 0x8000'0000u, tier);
			verify_parallel_sum(sched, 1'024u, 0x8000'0000u, tier);
			verify_parallel_sum(sched, 17u, 0xFFFF'FFFFu, tier);
		}

		// Huge grain_size with count > grain_size (forces multi-worker barrier & 64-bit cursor).
		// With a 32-bit cursor, fetch_add(0x80000000) wraps to 0 on the 3rd worker and loops forever.
		for (JobTier tier : {JobTier::Performance, JobTier::Efficiency, JobTier::All}) {
			for (uint32_t count : {0x8000'0001u, 0xFFFF'FFFFu}) {
				std::atomic<uint32_t> chunks{0u};
				std::atomic<uint64_t> covered{0u};
				std::atomic<bool> valid_ranges{true};
				sched.parallel_for(
					count,
					0x8000'0000u,
					[&](uint32_t begin, uint32_t end) {
						if (end <= begin) {
							valid_ranges.store(false, std::memory_order_relaxed);
						}
						chunks.fetch_add(1u, std::memory_order_relaxed);
						covered.fetch_add(static_cast<uint64_t>(end - begin), std::memory_order_relaxed);
					},
					tier);
				CHECK(valid_ranges.load(std::memory_order_relaxed));
				CHECK(chunks.load(std::memory_order_relaxed) == 2u);
				CHECK(covered.load(std::memory_order_relaxed) == static_cast<uint64_t>(count));
			}
		}

		// set_all_core_burst on zero-worker config is a safe no-op.
		JobSchedulerConfig inline_cfg{};
		inline_cfg.perf_workers = 0u;
		inline_cfg.eff_workers = 0u;
		JobScheduler inline_sched(inline_cfg);
		inline_sched.set_all_core_burst(true);
		inline_sched.set_all_core_burst(false);
		verify_parallel_sum(inline_sched, 256u, 0x8000'0000u, JobTier::All);
	}
}

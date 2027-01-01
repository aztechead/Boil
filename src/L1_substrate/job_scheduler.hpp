// Boil Physics Engine — Layer 1 Heterogeneous Apple Silicon Job Scheduler
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>

#include "L1_substrate/job_scheduler_hetero.hpp"
#include "L1_substrate/thermal_governor.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace boil::substrate {

enum class JobTier : uint8_t {
	Performance = 0, ///< P/Super cores (QOS_CLASS_USER_INTERACTIVE)
	Efficiency = 1,  ///< E/Perf cores (QOS_CLASS_UTILITY)
	All = 2,         ///< Fan out across Performance + Efficiency pools (caller joins as worker 0)
};

/// Configuration for JobScheduler worker pools.
/// Note: perf_workers counts *background* threads; calling thread participates as worker 0.
struct JobSchedulerConfig {
	uint32_t perf_workers = UINT32_MAX;      ///< UINT32_MAX = auto from HardwareTopology (perf_cores - 1)
	uint32_t eff_workers = UINT32_MAX;       ///< UINT32_MAX = auto from HardwareTopology (eff_cores)
	uint32_t perf_idle_spin_us = 150u;       ///< Adaptive spin window before P-tier workers sleep
	uint32_t eff_idle_spin_us = 25u;         ///< Shorter spin window to keep E-tier power low
};

/// Low-latency, zero-exception, zero-RTTI task moving cleanly into the async ring queue.
class AsyncTask {
public:
	static constexpr size_t kInlineBytes = 96u;

	AsyncTask() noexcept = default;
	AsyncTask(const AsyncTask &) = delete;
	AsyncTask &operator=(const AsyncTask &) = delete;

	AsyncTask(AsyncTask &&other) noexcept { move_from(std::move(other)); }

	AsyncTask &operator=(AsyncTask &&other) noexcept {
		if (this != &other) {
			reset();
			move_from(std::move(other));
		}
		return *this;
	}

	~AsyncTask() noexcept { reset(); }

	template <typename Fn>
	[[nodiscard]] static AsyncTask make(Fn &&fn) noexcept {
		using Decayed = std::decay_t<Fn>;
		AsyncTask task{};

		if constexpr (sizeof(Decayed) <= kInlineBytes && alignof(Decayed) <= alignof(std::max_align_t)) {
			::new (static_cast<void *>(task.m_inline)) Decayed(std::forward<Fn>(fn));
			task.m_heap = nullptr;
			task.m_invoke = [](void *ptr) {
				(*std::launder(static_cast<Decayed *>(ptr)))();
			};
			task.m_move = [](void *dst, void *src) noexcept {
				Decayed *src_obj = std::launder(static_cast<Decayed *>(src));
				::new (dst) Decayed(std::move(*src_obj));
				src_obj->~Decayed();
			};
			task.m_destroy = [](void *ptr) noexcept {
				std::launder(static_cast<Decayed *>(ptr))->~Decayed();
			};
		} else {
			void *mem = ::operator new(sizeof(Decayed), std::nothrow);
			if (mem == nullptr) {
				return task;
			}
			::new (mem) Decayed(std::forward<Fn>(fn));
			task.m_heap = mem;
			task.m_invoke = [](void *ptr) {
				(*static_cast<Decayed *>(ptr))();
			};
			task.m_move = nullptr;
			task.m_destroy = [](void *ptr) noexcept {
				static_cast<Decayed *>(ptr)->~Decayed();
				::operator delete(ptr);
			};
		}

		return task;
	}

	[[nodiscard]] explicit operator bool() const noexcept { return m_invoke != nullptr; }

	void execute_and_reset() noexcept {
		if (m_invoke == nullptr) {
			return;
		}
		void *const target = (m_heap != nullptr) ? m_heap : static_cast<void *>(m_inline);
		auto invoke_fn = m_invoke;
		auto destroy_fn = m_destroy;
		m_invoke = nullptr;
		m_move = nullptr;
		m_destroy = nullptr;
		m_heap = nullptr;
		invoke_fn(target);
		if (destroy_fn != nullptr) {
			destroy_fn(target);
		}
	}

	void reset() noexcept {
		if (m_destroy != nullptr) {
			void *const target = (m_heap != nullptr) ? m_heap : static_cast<void *>(m_inline);
			m_destroy(target);
		}
		m_invoke = nullptr;
		m_move = nullptr;
		m_destroy = nullptr;
		m_heap = nullptr;
	}

private:
	void move_from(AsyncTask &&other) noexcept {
		if (other.m_invoke == nullptr) {
			return;
		}
		m_invoke = other.m_invoke;
		m_move = other.m_move;
		m_destroy = other.m_destroy;
		if (other.m_heap != nullptr) {
			m_heap = other.m_heap;
		} else {
			m_heap = nullptr;
			other.m_move(static_cast<void *>(m_inline), static_cast<void *>(other.m_inline));
		}
		other.m_invoke = nullptr;
		other.m_move = nullptr;
		other.m_destroy = nullptr;
		other.m_heap = nullptr;
	}

	using InvokeFn = void (*)(void *);
	using MoveFn = void (*)(void *, void *) noexcept;
	using DestroyFn = void (*)(void *) noexcept;

	alignas(std::max_align_t) std::byte m_inline[kInlineBytes]{};
	void *m_heap = nullptr;
	InvokeFn m_invoke = nullptr;
	MoveFn m_move = nullptr;
	DestroyFn m_destroy = nullptr;
};

/// Heterogeneous Apple Silicon thread pool with dynamic work-stealing parallel_for
/// and QoS-separated Performance (P/Super) + Efficiency (E/Perf) worker tiers.
class BOIL_EXPORT JobScheduler {
public:
	explicit JobScheduler(const JobSchedulerConfig &config = JobSchedulerConfig{}) noexcept;
	~JobScheduler() noexcept;

	JobScheduler(const JobScheduler &) = delete;
	JobScheduler &operator=(const JobScheduler &) = delete;
	JobScheduler(JobScheduler &&) = delete;
	JobScheduler &operator=(JobScheduler &&) = delete;

	/// Dynamically distributes [0, count) in chunks of grain_size across tier workers
	/// and the calling thread (worker 0). Pass grain_size == 0 to auto-select chunk size.
	/// Re-entrant or concurrent calls safely execute inline without deadlocking.
	template <typename Fn>
	void parallel_for(
		uint32_t count,
		uint32_t grain_size,
		Fn &&fn,
		JobTier tier = JobTier::Performance) noexcept
	{
		if (count == 0u) {
			return;
		}

		using FnRef = std::remove_reference_t<Fn>;
		auto thunk = [](void *ctx, uint32_t begin, uint32_t end) {
			(*static_cast<FnRef *>(ctx))(begin, end);
		};
		dispatch_parallel_for(count, grain_size, thunk, static_cast<void *>(std::addressof(fn)), tier, false);
	}

	/// Invokes `fn(0u, 1u)` directly on the calling thread (guaranteed P-core barrier master)
	/// while workers from `tier` claim unique slots in `[1u, team_size)`.
	/// Falls back to `fn(0u, team_size)` inline when single-threaded, busy, or nested.
	template <typename Fn>
	void parallel_for_team(
		uint32_t team_size,
		Fn &&fn,
		JobTier tier = JobTier::Performance) noexcept
	{
		if (team_size <= 1u) {
			if (team_size == 1u) {
				fn(0u, 1u);
			}
			return;
		}
		using FnRef = std::remove_reference_t<Fn>;
		auto thunk = [](void *ctx, uint32_t begin, uint32_t end) {
			(*static_cast<FnRef *>(ctx))(begin, end);
		};
		dispatch_parallel_for(team_size, 1u, thunk, static_cast<void *>(std::addressof(fn)), tier, true);
	}

	/// Enqueues an independent task onto the requested QoS tier.
	/// Returns false only if heap fallback allocation fails for oversized callables.
	template <typename Fn>
	bool submit_async(Fn &&fn, JobTier tier = JobTier::Performance) noexcept {
		AsyncTask task = AsyncTask::make(std::forward<Fn>(fn));
		if (!task) {
			return false;
		}
		return enqueue_async(std::move(task), tier);
	}

	/// Dynamically enables or disables all-core burst mode (150 us spin window and,
	/// on discrete P+E Apple Silicon, QOS_CLASS_USER_INITIATED promotion for E/Perf-tier workers).
	void set_all_core_burst(bool enabled) noexcept;

	/// Scopes the intra-step frame-active spin window around a simulation step.
	/// Workers hold monitor-armed wait_u32_if_equal across intra-step phases and park
	/// cleanly with zero spin between frames. Safe to nest.
	void begin_frame_active_window() noexcept;
	void end_frame_active_window() noexcept;

	/// Returns true when all-core burst mode is currently active.
	[[nodiscard]] bool all_core_burst_enabled() const noexcept;

	/// Observed E-to-P per-item execution-time ratio rho = t_E / t_P (EMA, clamped [1.0, 4.0]).
	[[nodiscard]] float hetero_ratio() const noexcept { return m_hetero.current_rho(); }

	/// Dynamic break-even gate: returns true only when allow_all_core_fanout is active,
	/// hardware has discrete perf tiers, and item_count clears the topology-scaled threshold.
	[[nodiscard]] bool should_use_all_cores(
		uint32_t item_count,
		uint32_t min_work_per_p_core = 32u) const noexcept;

	/// Time-domain break-even gate using topology-aware wake overhead (120 us on M5 Super+Perf).
	[[nodiscard]] bool should_use_all_cores_for_time(
		double est_p_core_us,
		double wake_overhead_us = 0.0) const noexcept;

	/// Returns true when executing on an Efficiency/Perf-tier worker thread.
	[[nodiscard]] static bool is_current_thread_eff() noexcept;

	/// Waits until all async tasks submitted to the specified tier complete (caller helps drain).
	void wait_tier(JobTier tier) noexcept;

	/// Waits until all async tasks submitted to both tiers complete (caller helps drain).
	void wait_all() noexcept;

	[[nodiscard]] uint32_t perf_worker_count() const noexcept;
	[[nodiscard]] uint32_t eff_worker_count() const noexcept;
	[[nodiscard]] uint32_t active_worker_count(JobTier tier) const noexcept;
	[[nodiscard]] const HardwareTopology &topology() const noexcept { return m_topology; }

private:
	using RangeFn = void (*)(void *ctx, uint32_t begin, uint32_t end);

	struct TierPool;

	void dispatch_parallel_for(
		uint32_t count,
		uint32_t grain_size,
		RangeFn fn,
		void *ctx,
		JobTier tier,
		bool reserve_slot_zero) noexcept;

	bool enqueue_async(AsyncTask &&task, JobTier tier) noexcept;

	HardwareTopology m_topology{};
	HeteroSchedulingModel m_hetero{};
	TierPool *m_perf_pool = nullptr;
	TierPool *m_eff_pool = nullptr;
	double m_eff_wake_overhead_us = 35.0;
	uint32_t m_frame_window_depth = 0u;
	bool m_is_super_plus_perf = false;
};

struct FrameActiveWindowGuard {
	JobScheduler &scheduler;
	explicit FrameActiveWindowGuard(JobScheduler &s) noexcept : scheduler(s) {
		scheduler.begin_frame_active_window();
	}
	~FrameActiveWindowGuard() noexcept { scheduler.end_frame_active_window(); }
	FrameActiveWindowGuard(const FrameActiveWindowGuard &) = delete;
	FrameActiveWindowGuard &operator=(const FrameActiveWindowGuard &) = delete;
};

} // namespace boil::substrate

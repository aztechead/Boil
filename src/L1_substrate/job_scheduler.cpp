// Boil Physics Engine — Layer 1 Heterogeneous Apple Silicon Job Scheduler Implementation
// SPDX-License-Identifier: MIT

#include "job_scheduler.hpp"

#include <mach/mach_time.h>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>
#include <pthread/qos.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace boil::substrate {

namespace {

// Packed 64-bit barrier word:
//   bit  63     : open flag (1 while workers may join current parallel_for job)
//   bits 32..62 : 31-bit monotonically increasing job epoch
//   bits  0..31 : active worker count currently executing the job
constexpr uint64_t kOpenBit = uint64_t{1} << 63u;
constexpr uint64_t kEpochShift = 32u;
constexpr uint64_t kEpochMask = uint64_t{0x7FFF'FFFFu};
constexpr uint64_t kInFlightMask = uint64_t{0xFFFF'FFFFu};

[[nodiscard]] constexpr uint64_t pack_barrier(uint32_t epoch, bool open, uint32_t in_flight) noexcept {
	return (open ? kOpenBit : 0u) |
		((static_cast<uint64_t>(epoch) & kEpochMask) << kEpochShift) |
		static_cast<uint64_t>(in_flight);
}

[[nodiscard]] constexpr uint32_t barrier_epoch(uint64_t word) noexcept {
	return static_cast<uint32_t>((word >> kEpochShift) & kEpochMask);
}

[[nodiscard]] constexpr bool barrier_open(uint64_t word) noexcept {
	return (word & kOpenBit) != 0u;
}

[[nodiscard]] constexpr uint32_t barrier_in_flight(uint64_t word) noexcept {
	return static_cast<uint32_t>(word & kInFlightMask);
}

[[nodiscard]] double mach_ticks_to_ns_scale() noexcept {
	static const double scale = []() noexcept {
		mach_timebase_info_data_t info{};
		mach_timebase_info(&info);
		return (info.denom > 0u) ? (static_cast<double>(info.numer) / static_cast<double>(info.denom)) : 1.0;
	}();
	return scale;
}

[[nodiscard]] uint64_t us_to_mach_ticks(uint32_t us) noexcept {
	return (us == 0u) ? 0u : static_cast<uint64_t>(static_cast<double>(us) * 1'000.0 / mach_ticks_to_ns_scale());
}

struct ParallelJob {
	void (*fn)(void *, uint32_t, uint32_t) = nullptr;
	void *ctx = nullptr;
	uint32_t count = 0u;
	uint32_t grain = 1u;
	std::atomic<uint64_t> *cursor = nullptr;
	const HeteroJobParams *hetero = nullptr;
};

[[nodiscard]] constexpr uint32_t compute_auto_grain(uint32_t count, uint32_t participants) noexcept {
	const uint64_t target_chunks = static_cast<uint64_t>(participants) * 8ull;
	const uint64_t grain = (static_cast<uint64_t>(count) + target_chunks - 1ull) / target_chunks;
	return static_cast<uint32_t>(std::max<uint64_t>(1ull, grain));
}

struct WorkerArg {
	void *pool = nullptr;
	uint32_t worker_index = 0u;
};

// Track worker nesting depth (avoids recursive deadlocks) and E-tier membership.
thread_local uint32_t t_worker_depth = 0u;
thread_local bool t_is_eff_worker = false;

class TaskRingQueue {
public:
	TaskRingQueue() noexcept = default;
	~TaskRingQueue() noexcept { destroy(); }

	TaskRingQueue(const TaskRingQueue &) = delete;
	TaskRingQueue &operator=(const TaskRingQueue &) = delete;

	[[nodiscard]] bool init(size_t initial_capacity) noexcept {
		m_capacity = initial_capacity;
		m_buffer = static_cast<AsyncTask *>(::operator new(sizeof(AsyncTask) * m_capacity, std::nothrow));
		if (m_buffer == nullptr) { m_capacity = 0u; return false; }
		for (size_t i = 0u; i < m_capacity; ++i) { ::new (static_cast<void *>(&m_buffer[i])) AsyncTask(); }
		return true;
	}

	void destroy() noexcept {
		if (m_buffer == nullptr) { return; }
		for (size_t i = 0u; i < m_capacity; ++i) { m_buffer[i].~AsyncTask(); }
		::operator delete(m_buffer);
		m_buffer = nullptr;
		m_capacity = m_head = m_size = 0u;
	}

	[[nodiscard]] bool push(AsyncTask &&task) noexcept {
		if (m_size == m_capacity && !grow()) { return false; }
		m_buffer[(m_head + m_size) % m_capacity] = std::move(task);
		++m_size;
		return true;
	}

	[[nodiscard]] bool pop(AsyncTask &out_task) noexcept {
		if (m_size == 0u) { return false; }
		out_task = std::move(m_buffer[m_head]);
		m_head = (m_head + 1u) % m_capacity;
		--m_size;
		return true;
	}

private:
	[[nodiscard]] bool grow() noexcept {
		const size_t new_cap = (m_capacity == 0u) ? 64u : (m_capacity * 2u);
		AsyncTask *new_buf = static_cast<AsyncTask *>(::operator new(sizeof(AsyncTask) * new_cap, std::nothrow));
		if (new_buf == nullptr) { return false; }
		for (size_t i = 0u; i < new_cap; ++i) { ::new (static_cast<void *>(&new_buf[i])) AsyncTask(); }
		for (size_t i = 0u; i < m_size; ++i) { new_buf[i] = std::move(m_buffer[(m_head + i) % m_capacity]); }
		for (size_t i = 0u; i < m_capacity; ++i) { m_buffer[i].~AsyncTask(); }
		::operator delete(m_buffer);
		m_buffer = new_buf;
		m_capacity = new_cap;
		m_head = 0u;
		return true;
	}

	AsyncTask *m_buffer = nullptr;
	size_t m_capacity = 0u;
	size_t m_head = 0u;
	size_t m_size = 0u;
};

} // namespace

struct JobScheduler::TierPool {
	static constexpr uint32_t kDrainSpinUs = 100u;
	static constexpr uint32_t kFrameSpinCapUs = 2000u;

	// Cache-line isolated hot atomics to prevent false sharing across Apple Silicon 128 B lines.
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint64_t> m_barrier{0u};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint64_t> m_cursor{0u};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint32_t> m_wake_seq{0u};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint32_t> m_sleepers{0u};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint32_t> m_done_seq{0u};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint32_t> m_master_waiting{0u};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint32_t> m_async_queued{0u};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint64_t> m_async_pending{0u};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<bool> m_producer_busy{false};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<bool> m_frame_window_mode{false};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<bool> m_frame_active{false};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<bool> m_shutdown{false};
	alignas(BOIL_CACHE_LINE_SIZE) ParallelJob m_job{};

	alignas(BOIL_CACHE_LINE_SIZE) uint32_t m_next_epoch = 1u;
	uint32_t m_worker_count = 0u;
	uint64_t m_base_spin_ticks = 0u;
	uint64_t m_burst_spin_ticks = 0u;
	uint64_t m_frame_cap_ticks = 0u;
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<bool> m_burst_active{false};
	bool m_allow_qos_boost = false;
	qos_class_t m_qos = QOS_CLASS_USER_INTERACTIVE;
	const char *m_name_prefix = "boil.w";

	pthread_t *m_threads = nullptr;
	WorkerArg *m_worker_args = nullptr;
	uint32_t m_spawned_count = 0u;

	pthread_mutex_t m_async_mutex = PTHREAD_MUTEX_INITIALIZER;
	TaskRingQueue m_async_queue{};

	static TierPool *create(
		uint32_t worker_count, qos_class_t qos, uint32_t idle_spin_us,
		const char *name_prefix, bool allow_qos_boost = false, uint32_t burst_spin_us = 0u) noexcept {
		void *raw = nullptr;
		if (posix_memalign(&raw, BOIL_CACHE_LINE_SIZE, sizeof(TierPool)) != 0 || raw == nullptr) return nullptr;
		TierPool *pool = ::new (raw) TierPool();
		pool->m_worker_count = worker_count;
		pool->m_qos = qos;
		pool->m_allow_qos_boost = allow_qos_boost;
		pool->m_base_spin_ticks = us_to_mach_ticks(idle_spin_us);
		pool->m_burst_spin_ticks = us_to_mach_ticks(burst_spin_us > 0u ? burst_spin_us : idle_spin_us);
		pool->m_frame_cap_ticks = us_to_mach_ticks(kFrameSpinCapUs);
		pool->m_name_prefix = name_prefix;

		pthread_mutex_init(&pool->m_async_mutex, nullptr);
		(void)pool->m_async_queue.init(128u);

		if (worker_count > 0u) {
			pool->m_threads = static_cast<pthread_t *>(::operator new(sizeof(pthread_t) * worker_count, std::nothrow));
			pool->m_worker_args = static_cast<WorkerArg *>(::operator new(sizeof(WorkerArg) * worker_count, std::nothrow));
			if (pool->m_threads != nullptr && pool->m_worker_args != nullptr) {
				pthread_attr_t attr{};
				pthread_attr_init(&attr);
				pthread_attr_set_qos_class_np(&attr, qos, 0);
				pthread_attr_setstacksize(&attr, 512u * 1024u);
				for (uint32_t i = 0u; i < worker_count; ++i) {
					pool->m_worker_args[i] = WorkerArg{pool, i + 1u};
					if (pthread_create(&pool->m_threads[i], &attr, &TierPool::worker_entry, &pool->m_worker_args[i]) == 0) {
						++pool->m_spawned_count;
					} else {
						break;
					}
				}
				pthread_attr_destroy(&attr);
			}
			pool->m_worker_count = pool->m_spawned_count;
		}
		return pool;
	}

	static void destroy(TierPool *pool) noexcept {
		if (pool == nullptr) return;
		pool->wait_async();
		pool->m_frame_active.store(false, std::memory_order_release);
		pool->m_shutdown.store(true, std::memory_order_seq_cst);
		pool->m_wake_seq.fetch_add(1u, std::memory_order_seq_cst);
		cpu_sev();
		(void)os_sync_wake_by_address_all(&pool->m_wake_seq, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_NONE);
		for (uint32_t i = 0u; i < pool->m_spawned_count; ++i) pthread_join(pool->m_threads[i], nullptr);
		::operator delete(pool->m_threads);
		::operator delete(pool->m_worker_args);
		pool->m_threads = nullptr;
		pool->m_worker_args = nullptr;
		pool->m_spawned_count = 0u;
		pool->m_async_queue.destroy();
		pthread_mutex_destroy(&pool->m_async_mutex);
		pool->~TierPool();
		std::free(pool);
	}

	void wake_selective(uint32_t max_wake) noexcept {
		if (max_wake == 0u) return;
		m_wake_seq.fetch_add(1u, std::memory_order_seq_cst);
		const uint32_t slp = m_sleepers.load(std::memory_order_seq_cst);
		const uint32_t to_wake = std::min(slp, max_wake);
		if (to_wake == 0u) return;
		if (to_wake >= m_worker_count && to_wake == slp) {
			(void)os_sync_wake_by_address_all(&m_wake_seq, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_NONE);
		} else {
			for (uint32_t i = 0u; i < to_wake; ++i) {
				(void)os_sync_wake_by_address_any(&m_wake_seq, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_NONE);
			}
		}
	}

	void run_chunks(const ParallelJob &job) noexcept {
		const uint32_t count = job.count;
		const uint64_t grain = job.grain;
		auto fn = job.fn;
		void *const ctx = job.ctx;
		std::atomic<uint64_t> &cursor = (job.cursor != nullptr) ? *job.cursor : m_cursor;
		if (job.hetero != nullptr) {
			const HeteroJobParams &h = *job.hetero;
			const bool is_eff = (m_qos == QOS_CLASS_UTILITY) && t_is_eff_worker;
			const uint64_t t0 = (h.stats != nullptr) ? mach_absolute_time() : 0u;
			const uint32_t done = run_chunks_hetero(
				cursor, count, h.p_cores, h.e_cores, h.rho, is_eff, 2.0f, h.min_chunk, h.min_chunk, 2.0f,
				[&](uint32_t b, uint32_t e) noexcept { fn(ctx, b, e); });
			if (h.stats != nullptr && done > 0u) {
				const uint64_t dt = mach_absolute_time() - t0;
				auto &ticks = is_eff ? h.stats->e_ticks : h.stats->p_ticks;
				auto &items = is_eff ? h.stats->e_items : h.stats->p_items;
				ticks.fetch_add(dt, std::memory_order_relaxed);
				items.fetch_add(done, std::memory_order_relaxed);
			}
			return;
		}
		while (true) {
			const uint64_t start = cursor.fetch_add(grain, std::memory_order_relaxed);
			if (start >= count) {
				break;
			}
			const uint32_t end = static_cast<uint32_t>(std::min<uint64_t>(start + grain, count));
			fn(ctx, static_cast<uint32_t>(start), end);
		}
	}

	bool pop_and_run_one_async() noexcept {
		if (m_async_queued.load(std::memory_order_acquire) == 0u) {
			return false;
		}
		AsyncTask task{};
		pthread_mutex_lock(&m_async_mutex);
		const bool popped = m_async_queue.pop(task);
		if (popped) {
			m_async_queued.fetch_sub(1u, std::memory_order_release);
		}
		pthread_mutex_unlock(&m_async_mutex);
		if (!popped) {
			return false;
		}
		task.execute_and_reset();
		m_async_pending.fetch_sub(1u, std::memory_order_acq_rel);
		return true;
	}

	bool enqueue_async(AsyncTask &&task) noexcept {
		m_async_pending.fetch_add(1u, std::memory_order_relaxed);
		pthread_mutex_lock(&m_async_mutex);
		const bool ok = m_async_queue.push(std::move(task));
		if (ok) {
			m_async_queued.fetch_add(1u, std::memory_order_seq_cst);
		}
		pthread_mutex_unlock(&m_async_mutex);

		if (!ok) {
			m_async_pending.fetch_sub(1u, std::memory_order_relaxed);
			return false;
		}

		// Dekker pair with worker sleep check (m_async_queued seq_cst vs m_sleepers seq_cst).
		cpu_sev();
		if (m_worker_count > 0u) wake_selective(1u);
		return true;
	}

	void wait_async() noexcept {
		while (true) {
			if (pop_and_run_one_async()) {
				continue;
			}
			if (m_async_pending.load(std::memory_order_acquire) == 0u) {
				break;
			}
			cpu_yield();
		}
	}

	[[nodiscard]] uint32_t open_barrier(const ParallelJob &job, uint32_t max_wake) noexcept {
		const uint32_t epoch = m_next_epoch;
		m_next_epoch = (m_next_epoch + 1u) & kEpochMask;
		if (m_next_epoch == 0u) m_next_epoch = 1u;
		m_job = job;
		m_barrier.store(pack_barrier(epoch, true, 0u), std::memory_order_seq_cst);
		cpu_sev();
		wake_selective(max_wake);
		return epoch;
	}

	[[nodiscard]] uint64_t close_barrier(uint32_t epoch) noexcept {
		uint64_t cur = m_barrier.load(std::memory_order_acquire);
		while (barrier_open(cur) && barrier_epoch(cur) == epoch) {
			const uint64_t closed = cur & ~kOpenBit;
			if (m_barrier.compare_exchange_weak(cur, closed, std::memory_order_acq_rel, std::memory_order_acquire)) {
				return closed;
			}
		}
		return cur;
	}

	void drain_barrier(uint64_t cur) noexcept {
		if (barrier_in_flight(cur) == 0u) return;
		uint32_t yield_spins = 0u;
		const uint64_t deadline = cpu_read_cntvct() + us_to_cntvct_ticks(kDrainSpinUs);
		while (barrier_in_flight(cur) != 0u) {
			if (yield_spins < 16u) {
				cpu_yield();
				++yield_spins;
			} else if (cpu_read_cntvct() >= deadline) {
				m_master_waiting.store(1u, std::memory_order_seq_cst);
				const uint32_t done_seq = m_done_seq.load(std::memory_order_seq_cst);
				cur = m_barrier.load(std::memory_order_seq_cst);
				if (barrier_in_flight(cur) != 0u) {
					(void)os_sync_wait_on_address_with_timeout(
						&m_done_seq, done_seq, sizeof(uint32_t),
						OS_SYNC_WAIT_ON_ADDRESS_NONE, OS_CLOCK_MACH_ABSOLUTE_TIME, 500'000ull);
				}
				m_master_waiting.store(0u, std::memory_order_relaxed);
			} else {
				wait_u64_if_equal(m_barrier, cur, 1u);
			}
			cur = m_barrier.load(std::memory_order_acquire);
		}
	}

	void dispatch_parallel_for_locked(uint32_t count, uint32_t grain_size, RangeFn fn, void *ctx, bool reserve_slot_zero = false) noexcept {
		const uint32_t participants = m_worker_count + 1u;
		const uint32_t effective_grain = (grain_size == 0u) ? compute_auto_grain(count, participants) : grain_size;
		if (count <= effective_grain || m_worker_count == 0u || t_worker_depth > 0u) { fn(ctx, 0u, count); return; }
		const uint64_t chunks = (static_cast<uint64_t>(count) + effective_grain - 1ull) / effective_grain;
		const uint32_t max_wake = (chunks > 1ull) ? static_cast<uint32_t>(std::min<uint64_t>(m_worker_count, chunks - 1ull)) : 0u;
		m_cursor.store(reserve_slot_zero ? 1u : 0u, std::memory_order_relaxed);
		const ParallelJob job{fn, ctx, count, effective_grain, &m_cursor};
		const uint32_t epoch = open_barrier(job, max_wake);
		if (reserve_slot_zero) fn(ctx, 0u, 1u); else run_chunks(job);
		drain_barrier(close_barrier(epoch));
	}

	void dispatch_parallel_for(uint32_t count, uint32_t grain_size, RangeFn fn, void *ctx, bool reserve_slot_zero = false) noexcept {
		const uint32_t participants = m_worker_count + 1u;
		uint32_t effective_grain = (grain_size == 0u) ? compute_auto_grain(count, participants) : grain_size;
		if (count <= effective_grain || m_worker_count == 0u || t_worker_depth > 0u) { fn(ctx, 0u, count); return; }
		bool expected = false;
		if (!m_producer_busy.compare_exchange_strong(expected, true, std::memory_order_acquire, std::memory_order_relaxed)) {
			fn(ctx, 0u, count); return;
		}
		dispatch_parallel_for_locked(count, effective_grain, fn, ctx, reserve_slot_zero);
		m_producer_busy.store(false, std::memory_order_release);
	}

	bool try_join_and_run_barrier(uint32_t &last_epoch) noexcept {
		uint64_t word = m_barrier.load(std::memory_order_acquire);
		while (true) {
			const uint32_t epoch = barrier_epoch(word);
			if (!barrier_open(word) || epoch == last_epoch) {
				if (epoch != 0u && !barrier_open(word)) {
					last_epoch = epoch;
				}
				return false;
			}

			// Attempt to join this open epoch while incrementing in_flight atomically.
			const uint64_t joined = word + 1u;
			if (m_barrier.compare_exchange_weak(
					word, joined, std::memory_order_acq_rel, std::memory_order_acquire))
			{
				last_epoch = epoch;
				const ParallelJob local_job = m_job;
				run_chunks(local_job);
				const uint64_t prev = m_barrier.fetch_sub(1u, std::memory_order_seq_cst);
				if ((prev & kOpenBit) == 0u && barrier_in_flight(prev) == 1u) {
					m_done_seq.fetch_add(1u, std::memory_order_seq_cst);
					if (m_master_waiting.load(std::memory_order_seq_cst) != 0u) {
						(void)os_sync_wake_by_address_all(&m_done_seq, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_NONE);
					}
				}
				return true;
			}
		}
	}

	static void *worker_entry(void *raw_arg) noexcept {
		auto *const arg = static_cast<WorkerArg *>(raw_arg);
		auto *const pool = static_cast<TierPool *>(arg->pool);

		char thread_name[32]{};
		std::snprintf(thread_name, sizeof(thread_name), "%s.%u", pool->m_name_prefix, arg->worker_index);
		pthread_setname_np(thread_name);

		++t_worker_depth;
		t_is_eff_worker = (pool->m_qos == QOS_CLASS_UTILITY);
		uint32_t last_epoch = 0u;
		uint64_t idle_start = 0u;
		bool spinning_timed = false;
		bool cur_burst = false;
		const bool dynamic_qos = pool->m_allow_qos_boost && (pool->m_qos == QOS_CLASS_UTILITY);
		auto sync_qos = [&]() noexcept {
			if (dynamic_qos) {
				const bool want_burst = pool->m_burst_active.load(std::memory_order_relaxed);
				if (want_burst != cur_burst) {
					cur_burst = want_burst;
					(void)pthread_set_qos_class_self_np(
						cur_burst ? QOS_CLASS_USER_INITIATED : QOS_CLASS_UTILITY, 0);
				}
			}
		};
		constexpr uint32_t kYieldSpins = 16u;
		cpu_sevl();

		while (!pool->m_shutdown.load(std::memory_order_acquire)) {
			sync_qos();
			if (pool->try_join_and_run_barrier(last_epoch)) { spinning_timed = false; continue; }
			if (pool->pop_and_run_one_async()) { spinning_timed = false; continue; }

			const bool window_mode = pool->m_frame_window_mode.load(std::memory_order_acquire);
			const bool allow_spin = window_mode
				? pool->m_frame_active.load(std::memory_order_acquire)
				: (pool->m_burst_active.load(std::memory_order_relaxed)
					? (pool->m_burst_spin_ticks > 0u) : (pool->m_base_spin_ticks > 0u));
			if (allow_spin) {
				bool got_work = false;
				for (uint32_t spin = 0u; spin < kYieldSpins; ++spin) {
					cpu_yield();
					const uint64_t word = pool->m_barrier.load(std::memory_order_relaxed);
					if (barrier_open(word) && barrier_epoch(word) != last_epoch && pool->try_join_and_run_barrier(last_epoch)) {
						got_work = true;
						break;
					}
					if (pool->m_async_queued.load(std::memory_order_relaxed) != 0u && pool->pop_and_run_one_async()) {
						got_work = true;
						break;
					}
					if (pool->m_shutdown.load(std::memory_order_relaxed)) { got_work = true; break; }
					if (window_mode && !pool->m_frame_active.load(std::memory_order_relaxed)) break;
				}
				if (got_work) { spinning_timed = false; continue; }

				const uint64_t now = mach_absolute_time();
				if (!spinning_timed) { idle_start = now; spinning_timed = true; }
				const uint64_t cap = window_mode
					? pool->m_frame_cap_ticks
					: (pool->m_burst_active.load(std::memory_order_relaxed) ? pool->m_burst_spin_ticks : pool->m_base_spin_ticks);
				if ((!window_mode || pool->m_frame_active.load(std::memory_order_relaxed)) && (now - idle_start) < cap) {
					const uint32_t seq_wait = pool->m_wake_seq.load(std::memory_order_relaxed);
					wait_u32_if_equal(pool->m_wake_seq, seq_wait, 1u);
					continue;
				}
			}

			// Dekker park on m_wake_seq (zero pthread mutex, selective os_sync_wake_by_address_any).
			sync_qos();
			pool->m_sleepers.fetch_add(1u, std::memory_order_seq_cst);
			const uint32_t seq = pool->m_wake_seq.load(std::memory_order_seq_cst);
			const uint64_t word = pool->m_barrier.load(std::memory_order_seq_cst);
			const bool has_barrier = barrier_open(word) && (barrier_epoch(word) != last_epoch);
			const bool has_async = pool->m_async_queued.load(std::memory_order_seq_cst) != 0u;
			const bool stopping = pool->m_shutdown.load(std::memory_order_seq_cst);
			if (!has_barrier && !has_async && !stopping) {
				(void)os_sync_wait_on_address(&pool->m_wake_seq, seq, sizeof(uint32_t), OS_SYNC_WAIT_ON_ADDRESS_NONE);
			}
			pool->m_sleepers.fetch_sub(1u, std::memory_order_relaxed);
			spinning_timed = false;
		}

		t_is_eff_worker = false;
		--t_worker_depth;
		return nullptr;
	}
};

JobScheduler::JobScheduler(const JobSchedulerConfig &config) noexcept
	: m_topology(HardwareTopology::probe())
{
	acquire_latency_activity();
	m_is_super_plus_perf = probe_perf_tier_names().is_super_plus_perf;
	m_eff_wake_overhead_us = m_is_super_plus_perf ? 120.0 : 35.0;

	uint32_t perf_workers = config.perf_workers;
	if (perf_workers == UINT32_MAX) {
		perf_workers = (m_topology.perf_cores > 1u) ? (m_topology.perf_cores - 1u) : 0u;
	}

	uint32_t eff_workers = config.eff_workers;
	if (eff_workers == UINT32_MAX) {
		eff_workers = m_topology.eff_cores;
	}

	m_perf_pool = TierPool::create(
		perf_workers,
		QOS_CLASS_USER_INTERACTIVE,
		config.perf_idle_spin_us,
		"boil.perf");

	if (eff_workers > 0u) {
		const bool allow_qos_boost = m_topology.has_discrete_perf_tiers();
		m_eff_pool = TierPool::create(
			eff_workers,
			QOS_CLASS_UTILITY,
			config.eff_idle_spin_us,
			"boil.eff",
			allow_qos_boost,
			config.perf_idle_spin_us);
	}
}

JobScheduler::~JobScheduler() noexcept {
	wait_all();
	TierPool::destroy(m_eff_pool);
	m_eff_pool = nullptr;
	TierPool::destroy(m_perf_pool);
	m_perf_pool = nullptr;
	release_latency_activity();
}

void JobScheduler::dispatch_parallel_for(
	uint32_t count,
	uint32_t grain_size,
	RangeFn fn,
	void *ctx,
	JobTier tier,
	bool reserve_slot_zero) noexcept
{
	if (tier == JobTier::All) {
		if (m_eff_pool == nullptr || m_eff_pool->m_worker_count == 0u ||
			m_perf_pool == nullptr || m_perf_pool->m_worker_count == 0u)
		{
			TierPool *fallback = (m_perf_pool != nullptr && m_perf_pool->m_worker_count > 0u)
				? m_perf_pool : m_eff_pool;
			if (fallback == nullptr || fallback->m_worker_count == 0u) { fn(ctx, 0u, count); return; }
			fallback->dispatch_parallel_for(count, grain_size, fn, ctx, reserve_slot_zero);
			return;
		}
		const uint32_t participants = 1u + m_perf_pool->m_worker_count + m_eff_pool->m_worker_count;
		uint32_t effective_grain = (grain_size == 0u) ? compute_auto_grain(count, participants) : grain_size;
		if (count <= effective_grain || t_worker_depth > 0u) { fn(ctx, 0u, count); return; }
		bool expected_perf = false;
		if (!m_perf_pool->m_producer_busy.compare_exchange_strong(
				expected_perf, true, std::memory_order_acquire, std::memory_order_relaxed)) {
			fn(ctx, 0u, count); return;
		}
		bool expected_eff = false;
		if (!m_eff_pool->m_producer_busy.compare_exchange_strong(
				expected_eff, true, std::memory_order_acquire, std::memory_order_relaxed)) {
			m_perf_pool->dispatch_parallel_for_locked(count, grain_size, fn, ctx, reserve_slot_zero);
			m_perf_pool->m_producer_busy.store(false, std::memory_order_release);
			return;
		}
		alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint64_t> shared_cursor{reserve_slot_zero ? 1u : 0u};
		const bool use_hetero = (grain_size == 0u) && !reserve_slot_zero;
		const uint32_t p_cnt = 1u + m_perf_pool->m_worker_count;
		const uint32_t e_cnt = m_eff_pool->m_worker_count;
		const float rho = m_hetero.current_rho();
		const uint32_t min_chunk = std::min<uint32_t>(16u, std::max<uint32_t>(1u, effective_grain));
		const uint32_t wake_grain = use_hetero ? min_chunk : effective_grain;
		const uint64_t max_chunks = (static_cast<uint64_t>(count) + wake_grain - 1ull) / wake_grain;
		const uint32_t max_wake = (max_chunks > 1ull) ? static_cast<uint32_t>(std::min<uint64_t>(p_cnt - 1u + e_cnt, max_chunks - 1ull)) : 0u;
		const uint32_t wake_p = std::min(m_perf_pool->m_worker_count, max_wake);
		const uint32_t tail_cutoff = use_hetero ? compute_e_core_tail_cutoff(p_cnt, rho, min_chunk, 2.0f) : 0u;
		const uint32_t wake_e = (!use_hetero || count > tail_cutoff)
			? ((max_wake > wake_p) ? std::min(e_cnt, max_wake - wake_p) : 0u) : 0u;
		HeteroJobStats hetero_stats{};
		const HeteroJobParams hetero_params{p_cnt, e_cnt, rho, min_chunk, use_hetero ? &hetero_stats : nullptr};
		const ParallelJob shared_job{
			fn, ctx, count, effective_grain, &shared_cursor, use_hetero ? &hetero_params : nullptr};
		const uint32_t perf_epoch = m_perf_pool->open_barrier(shared_job, wake_p);
		const uint32_t eff_epoch = (wake_e > 0u) ? m_eff_pool->open_barrier(shared_job, wake_e) : 0u;
		if (reserve_slot_zero) fn(ctx, 0u, 1u); else m_perf_pool->run_chunks(shared_job);
		const uint64_t perf_cur = m_perf_pool->close_barrier(perf_epoch);
		const uint64_t eff_cur = (wake_e > 0u) ? m_eff_pool->close_barrier(eff_epoch) : 0u;
		m_perf_pool->drain_barrier(perf_cur);
		if (wake_e > 0u) m_eff_pool->drain_barrier(eff_cur);
		if (use_hetero && wake_e > 0u) {
			const double ns_scale = mach_ticks_to_ns_scale();
			m_hetero.record_paired_samples(
				static_cast<double>(hetero_stats.p_ticks.load(std::memory_order_relaxed)) * ns_scale,
				hetero_stats.p_items.load(std::memory_order_relaxed),
				static_cast<double>(hetero_stats.e_ticks.load(std::memory_order_relaxed)) * ns_scale,
				hetero_stats.e_items.load(std::memory_order_relaxed));
		}
		m_eff_pool->m_producer_busy.store(false, std::memory_order_release);
		m_perf_pool->m_producer_busy.store(false, std::memory_order_release);
		return;
	}
	TierPool *pool = (tier == JobTier::Efficiency && m_eff_pool != nullptr) ? m_eff_pool : m_perf_pool;
	if (pool == nullptr) { fn(ctx, 0u, count); return; }
	pool->dispatch_parallel_for(count, grain_size, fn, ctx, reserve_slot_zero);
}

void JobScheduler::set_all_core_burst(bool enabled) noexcept {
	if (m_eff_pool != nullptr && m_perf_pool != nullptr) {
		m_eff_pool->m_burst_active.store(enabled, std::memory_order_relaxed);
	}
}

void JobScheduler::begin_frame_active_window() noexcept {
	if (++m_frame_window_depth == 1u && m_perf_pool != nullptr) {
		m_perf_pool->m_frame_window_mode.store(true, std::memory_order_release);
		m_perf_pool->m_frame_active.store(true, std::memory_order_release);
	}
}

void JobScheduler::end_frame_active_window() noexcept {
	if (m_frame_window_depth == 0u) return;
	if (--m_frame_window_depth == 0u && m_perf_pool != nullptr) {
		m_perf_pool->m_frame_active.store(false, std::memory_order_release);
		cpu_sev();
	}
}

bool JobScheduler::all_core_burst_enabled() const noexcept {
	return (m_eff_pool != nullptr) && m_eff_pool->m_burst_active.load(std::memory_order_relaxed);
}

bool JobScheduler::should_use_all_cores(uint32_t item_count, uint32_t min_work_per_p_core) const noexcept {
	const uint32_t p_workers = perf_worker_count();
	const uint32_t e_workers = eff_worker_count();
	if (p_workers == 0u || e_workers == 0u) {
		return false;
	}
	return should_use_all_cores_items(
		item_count, min_work_per_p_core, 1u + p_workers, e_workers,
		m_hetero.current_rho(), all_core_burst_enabled(), m_topology.has_discrete_perf_tiers());
}

bool JobScheduler::should_use_all_cores_for_time(double est_p_core_us, double wake_overhead_us) const noexcept {
	const uint32_t p_workers = perf_worker_count();
	const uint32_t e_workers = eff_worker_count();
	if (p_workers == 0u || e_workers == 0u || !all_core_burst_enabled() || !m_topology.has_discrete_perf_tiers()) {
		return false;
	}
	const double oh = (wake_overhead_us > 0.0) ? wake_overhead_us : m_eff_wake_overhead_us;
	return should_use_all_cores_time(est_p_core_us, oh, 1u + p_workers, e_workers, m_hetero.current_rho());
}

bool JobScheduler::is_current_thread_eff() noexcept {
	return t_is_eff_worker;
}

bool JobScheduler::enqueue_async(AsyncTask &&task, JobTier tier) noexcept {
	TierPool *pool = (tier == JobTier::Efficiency && m_eff_pool != nullptr) ? m_eff_pool : m_perf_pool;
	if (pool == nullptr) {
		task.execute_and_reset();
		return true;
	}
	return pool->enqueue_async(std::move(task));
}

void JobScheduler::wait_tier(JobTier tier) noexcept {
	if (tier == JobTier::All) {
		wait_all();
		return;
	}
	TierPool *pool = (tier == JobTier::Efficiency && m_eff_pool != nullptr) ? m_eff_pool : m_perf_pool;
	if (pool != nullptr) {
		pool->wait_async();
	}
}

void JobScheduler::wait_all() noexcept {
	if (m_eff_pool != nullptr) {
		m_eff_pool->wait_async();
	}
	if (m_perf_pool != nullptr) {
		m_perf_pool->wait_async();
	}
}

uint32_t JobScheduler::perf_worker_count() const noexcept {
	return (m_perf_pool != nullptr) ? m_perf_pool->m_worker_count : 0u;
}

uint32_t JobScheduler::eff_worker_count() const noexcept {
	return (m_eff_pool != nullptr) ? m_eff_pool->m_worker_count : 0u;
}

uint32_t JobScheduler::active_worker_count(JobTier tier) const noexcept {
	const uint32_t perf = perf_worker_count();
	const uint32_t eff = eff_worker_count();
	if (tier == JobTier::All) {
		return perf + eff;
	}
	if (tier == JobTier::Efficiency && m_eff_pool != nullptr) {
		return eff;
	}
	return perf;
}

} // namespace boil::substrate

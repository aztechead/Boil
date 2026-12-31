// Boil Physics Engine — Layer 1 Heterogeneous Apple Silicon Job Scheduler Implementation
// SPDX-License-Identifier: MIT

#include "job_scheduler.hpp"

#include <mach/mach_time.h>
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

BOIL_FORCE_INLINE void cpu_yield() noexcept {
	asm volatile("yield" ::: "memory");
}

[[nodiscard]] uint64_t us_to_mach_ticks(uint32_t us) noexcept {
	if (us == 0u) {
		return 0u;
	}
	mach_timebase_info_data_t info{};
	mach_timebase_info(&info);
	if (info.numer == 0u) {
		return 0u;
	}
	const uint64_t ns = static_cast<uint64_t>(us) * 1'000ull;
	return (ns * info.denom) / info.numer;
}

struct ParallelJob {
	void (*fn)(void *, uint32_t, uint32_t) = nullptr;
	void *ctx = nullptr;
	uint32_t count = 0u;
	uint32_t grain = 1u;
};

struct WorkerArg {
	void *pool = nullptr;
	uint32_t worker_index = 0u;
};

// Track whether the current thread belongs to a Boil worker pool to avoid recursive deadlocks.
thread_local uint32_t t_worker_depth = 0u;

class TaskRingQueue {
public:
	TaskRingQueue() noexcept = default;
	~TaskRingQueue() noexcept { destroy(); }

	TaskRingQueue(const TaskRingQueue &) = delete;
	TaskRingQueue &operator=(const TaskRingQueue &) = delete;

	[[nodiscard]] bool init(size_t initial_capacity) noexcept {
		m_capacity = initial_capacity;
		m_buffer = static_cast<AsyncTask *>(::operator new(sizeof(AsyncTask) * m_capacity, std::nothrow));
		if (m_buffer == nullptr) {
			m_capacity = 0u;
			return false;
		}
		for (size_t i = 0u; i < m_capacity; ++i) {
			::new (static_cast<void *>(&m_buffer[i])) AsyncTask();
		}
		return true;
	}

	void destroy() noexcept {
		if (m_buffer == nullptr) {
			return;
		}
		for (size_t i = 0u; i < m_capacity; ++i) {
			m_buffer[i].~AsyncTask();
		}
		::operator delete(m_buffer);
		m_buffer = nullptr;
		m_capacity = 0u;
		m_head = 0u;
		m_size = 0u;
	}

	[[nodiscard]] bool push(AsyncTask &&task) noexcept {
		if (m_size == m_capacity) {
			if (!grow()) {
				return false;
			}
		}
		const size_t idx = (m_head + m_size) % m_capacity;
		m_buffer[idx] = std::move(task);
		++m_size;
		return true;
	}

	[[nodiscard]] bool pop(AsyncTask &out_task) noexcept {
		if (m_size == 0u) {
			return false;
		}
		out_task = std::move(m_buffer[m_head]);
		m_head = (m_head + 1u) % m_capacity;
		--m_size;
		return true;
	}

private:
	[[nodiscard]] bool grow() noexcept {
		const size_t new_cap = (m_capacity == 0u) ? 64u : (m_capacity * 2u);
		AsyncTask *new_buf = static_cast<AsyncTask *>(::operator new(sizeof(AsyncTask) * new_cap, std::nothrow));
		if (new_buf == nullptr) {
			return false;
		}
		for (size_t i = 0u; i < new_cap; ++i) {
			::new (static_cast<void *>(&new_buf[i])) AsyncTask();
		}
		for (size_t i = 0u; i < m_size; ++i) {
			new_buf[i] = std::move(m_buffer[(m_head + i) % m_capacity]);
		}
		for (size_t i = 0u; i < m_capacity; ++i) {
			m_buffer[i].~AsyncTask();
		}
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
	// Cache-line isolated hot atomics to prevent false sharing across Apple Silicon 128 B lines.
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint64_t> m_barrier{0u};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint32_t> m_cursor{0u};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint32_t> m_sleepers{0u};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint32_t> m_async_queued{0u};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<uint64_t> m_async_pending{0u};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<bool> m_producer_busy{false};
	alignas(BOIL_CACHE_LINE_SIZE) std::atomic<bool> m_shutdown{false};
	alignas(BOIL_CACHE_LINE_SIZE) ParallelJob m_job{};

	uint32_t m_next_epoch = 1u;
	uint32_t m_worker_count = 0u;
	uint64_t m_spin_ticks = 0u;
	qos_class_t m_qos = QOS_CLASS_USER_INTERACTIVE;
	const char *m_name_prefix = "boil.w";

	pthread_t *m_threads = nullptr;
	WorkerArg *m_worker_args = nullptr;
	uint32_t m_spawned_count = 0u;

	pthread_mutex_t m_wait_mutex = PTHREAD_MUTEX_INITIALIZER;
	pthread_cond_t m_cv = PTHREAD_COND_INITIALIZER;
	pthread_mutex_t m_async_mutex = PTHREAD_MUTEX_INITIALIZER;
	TaskRingQueue m_async_queue{};

	static TierPool *create(
		uint32_t worker_count,
		qos_class_t qos,
		uint32_t idle_spin_us,
		const char *name_prefix) noexcept
	{
		void *raw = nullptr;
		if (posix_memalign(&raw, BOIL_CACHE_LINE_SIZE, sizeof(TierPool)) != 0 || raw == nullptr) {
			return nullptr;
		}
		TierPool *pool = ::new (raw) TierPool();
		pool->m_worker_count = worker_count;
		pool->m_qos = qos;
		pool->m_spin_ticks = us_to_mach_ticks(idle_spin_us);
		pool->m_name_prefix = name_prefix;

		pthread_mutex_init(&pool->m_wait_mutex, nullptr);
		pthread_cond_init(&pool->m_cv, nullptr);
		pthread_mutex_init(&pool->m_async_mutex, nullptr);
		(void)pool->m_async_queue.init(128u);

		if (worker_count > 0u) {
			pool->m_threads = static_cast<pthread_t *>(
				::operator new(sizeof(pthread_t) * worker_count, std::nothrow));
			pool->m_worker_args = static_cast<WorkerArg *>(
				::operator new(sizeof(WorkerArg) * worker_count, std::nothrow));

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
		if (pool == nullptr) {
			return;
		}
		pool->wait_async();

		pool->m_shutdown.store(true, std::memory_order_seq_cst);
		pthread_mutex_lock(&pool->m_wait_mutex);
		pthread_cond_broadcast(&pool->m_cv);
		pthread_mutex_unlock(&pool->m_wait_mutex);

		for (uint32_t i = 0u; i < pool->m_spawned_count; ++i) {
			pthread_join(pool->m_threads[i], nullptr);
		}

		::operator delete(pool->m_threads);
		::operator delete(pool->m_worker_args);
		pool->m_threads = nullptr;
		pool->m_worker_args = nullptr;
		pool->m_spawned_count = 0u;

		pool->m_async_queue.destroy();
		pthread_cond_destroy(&pool->m_cv);
		pthread_mutex_destroy(&pool->m_wait_mutex);
		pthread_mutex_destroy(&pool->m_async_mutex);

		pool->~TierPool();
		std::free(pool);
	}

	void wake_all_if_sleeping() noexcept {
		if (m_sleepers.load(std::memory_order_seq_cst) != 0u) {
			pthread_mutex_lock(&m_wait_mutex);
			if (m_sleepers.load(std::memory_order_relaxed) != 0u) {
				pthread_cond_broadcast(&m_cv);
			}
			pthread_mutex_unlock(&m_wait_mutex);
		}
	}

	void run_chunks(const ParallelJob &job) noexcept {
		const uint32_t count = job.count;
		const uint32_t grain = job.grain;
		auto fn = job.fn;
		void *const ctx = job.ctx;

		while (true) {
			const uint32_t start = m_cursor.fetch_add(grain, std::memory_order_relaxed);
			if (start >= count) {
				break;
			}
			const uint32_t end = (count - start < grain) ? count : (start + grain);
			fn(ctx, start, end);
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
		if (m_worker_count > 0u) {
			wake_all_if_sleeping();
		}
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

	void dispatch_parallel_for(uint32_t count, uint32_t grain_size, RangeFn fn, void *ctx) noexcept {
		const uint32_t participants = m_worker_count + 1u;
		uint32_t effective_grain = grain_size;
		if (effective_grain == 0u) {
			const uint32_t target_chunks = participants * 8u;
			effective_grain = std::max<uint32_t>(1u, (count + target_chunks - 1u) / target_chunks);
		}

		// Fast path: inline execution when single chunk, no workers, or nested/concurrent call.
		if (count <= effective_grain || m_worker_count == 0u || t_worker_depth > 0u) {
			fn(ctx, 0u, count);
			return;
		}

		bool expected = false;
		if (!m_producer_busy.compare_exchange_strong(
				expected, true, std::memory_order_acquire, std::memory_order_relaxed))
		{
			fn(ctx, 0u, count);
			return;
		}

		const uint32_t epoch = m_next_epoch;
		m_next_epoch = (m_next_epoch + 1u) & kEpochMask;
		if (m_next_epoch == 0u) {
			m_next_epoch = 1u;
		}

		m_job.fn = fn;
		m_job.ctx = ctx;
		m_job.count = count;
		m_job.grain = effective_grain;
		m_cursor.store(0u, std::memory_order_relaxed);

		// Publish barrier open with seq_cst so Dekker check against m_sleepers cannot lose wakeups.
		m_barrier.store(pack_barrier(epoch, true, 0u), std::memory_order_seq_cst);
		wake_all_if_sleeping();

		// Calling thread participates as worker 0 immediately.
		run_chunks(m_job);

		// Close the barrier so no late-waking worker can enter this job after we return.
		uint64_t cur = m_barrier.load(std::memory_order_acquire);
		while (barrier_open(cur) && barrier_epoch(cur) == epoch) {
			const uint64_t closed = cur & ~kOpenBit;
			if (m_barrier.compare_exchange_weak(
					cur, closed, std::memory_order_acq_rel, std::memory_order_acquire))
			{
				cur = closed;
				break;
			}
		}

		// Wait until every worker that joined this job has exited.
		while (barrier_in_flight(cur) != 0u) {
			cpu_yield();
			cur = m_barrier.load(std::memory_order_acquire);
		}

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
				m_barrier.fetch_sub(1u, std::memory_order_acq_rel);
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
		uint32_t last_epoch = 0u;
		uint64_t idle_start = 0u;
		bool spinning_timed = false;
		constexpr uint32_t kSpinPollsPerTimeCheck = 64u;

		while (!pool->m_shutdown.load(std::memory_order_acquire)) {
			if (pool->try_join_and_run_barrier(last_epoch)) {
				spinning_timed = false;
				continue;
			}

			if (pool->pop_and_run_one_async()) {
				spinning_timed = false;
				continue;
			}

			// Adaptive spin using lightweight yield + relaxed polls between timestamp queries.
			bool got_work = false;
			for (uint32_t spin = 0u; spin < kSpinPollsPerTimeCheck; ++spin) {
				cpu_yield();
				const uint64_t word = pool->m_barrier.load(std::memory_order_relaxed);
				if (barrier_open(word) && barrier_epoch(word) != last_epoch) {
					if (pool->try_join_and_run_barrier(last_epoch)) {
						got_work = true;
						break;
					}
				}
				if (pool->m_async_queued.load(std::memory_order_relaxed) != 0u) {
					if (pool->pop_and_run_one_async()) {
						got_work = true;
						break;
					}
				}
				if (pool->m_shutdown.load(std::memory_order_relaxed)) {
					got_work = true;
					break;
				}
			}
			if (got_work) {
				spinning_timed = false;
				continue;
			}

			if (pool->m_spin_ticks > 0u) {
				const uint64_t now = mach_absolute_time();
				if (!spinning_timed) {
					idle_start = now;
					spinning_timed = true;
					continue;
				}
				if ((now - idle_start) < pool->m_spin_ticks) {
					continue;
				}
			}

			// Dekker sleep protocol: increment sleepers before re-checking both work channels.
			pthread_mutex_lock(&pool->m_wait_mutex);
			pool->m_sleepers.fetch_add(1u, std::memory_order_seq_cst);

			const uint64_t word = pool->m_barrier.load(std::memory_order_seq_cst);
			const bool has_barrier = barrier_open(word) && (barrier_epoch(word) != last_epoch);
			const bool has_async = pool->m_async_queued.load(std::memory_order_seq_cst) != 0u;
			const bool stopping = pool->m_shutdown.load(std::memory_order_seq_cst);

			if (!has_barrier && !has_async && !stopping) {
				pthread_cond_wait(&pool->m_cv, &pool->m_wait_mutex);
			}

			pool->m_sleepers.fetch_sub(1u, std::memory_order_relaxed);
			pthread_mutex_unlock(&pool->m_wait_mutex);
			spinning_timed = false;
		}

		--t_worker_depth;
		return nullptr;
	}
};

JobScheduler::JobScheduler(const JobSchedulerConfig &config) noexcept
	: m_topology(HardwareTopology::probe())
{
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
		m_eff_pool = TierPool::create(
			eff_workers,
			QOS_CLASS_UTILITY,
			config.eff_idle_spin_us,
			"boil.eff");
	}
}

JobScheduler::~JobScheduler() noexcept {
	// Drain Efficiency first, then Performance, in case tasks cross-submit during teardown.
	wait_all();
	TierPool::destroy(m_eff_pool);
	m_eff_pool = nullptr;
	TierPool::destroy(m_perf_pool);
	m_perf_pool = nullptr;
}

void JobScheduler::dispatch_parallel_for(
	uint32_t count,
	uint32_t grain_size,
	RangeFn fn,
	void *ctx,
	JobTier tier) noexcept
{
	TierPool *pool = (tier == JobTier::Efficiency && m_eff_pool != nullptr) ? m_eff_pool : m_perf_pool;
	if (pool == nullptr) {
		fn(ctx, 0u, count);
		return;
	}
	pool->dispatch_parallel_for(count, grain_size, fn, ctx);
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

} // namespace boil::substrate

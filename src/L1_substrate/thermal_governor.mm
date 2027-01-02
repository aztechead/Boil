// Boil Physics Engine — Layer 1 Apple Silicon Thermal Governor (Obj-C++ Implementation)
// SPDX-License-Identifier: MIT

#include "thermal_governor.hpp"
#include "L1_substrate/job_scheduler_hetero.hpp"

#import <Foundation/Foundation.h>
#include <os/lock.h>
#include <sys/sysctl.h>

#include <atomic>

namespace boil::substrate {

namespace {

constexpr uint32_t kOverrideActiveBit = 1u << 0u;
constexpr uint32_t kOverrideThermalShift = 1u;
constexpr uint32_t kOverrideThermalMask = 0x3u;
constexpr uint32_t kOverrideLowPowerBit = 1u << 3u;

[[nodiscard]] uint64_t read_sysctl_u64(const char *name) noexcept {
	uint64_t value64 = 0u;
	size_t size = sizeof(value64);
	if (sysctlbyname(name, &value64, &size, nullptr, 0) == 0) {
		if (size == sizeof(uint64_t)) {
			return value64;
		}
		if (size == sizeof(uint32_t)) {
			uint32_t value32 = 0u;
			size = sizeof(value32);
			if (sysctlbyname(name, &value32, &size, nullptr, 0) == 0) {
				return static_cast<uint64_t>(value32);
			}
		}
		return 0u;
	}

	uint32_t value32 = 0u;
	size = sizeof(value32);
	if (sysctlbyname(name, &value32, &size, nullptr, 0) == 0 && size == sizeof(uint32_t)) {
		return static_cast<uint64_t>(value32);
	}
	return 0u;
}

constexpr uint8_t kCachedThermalMask = 0x3u;
constexpr uint8_t kCachedLowPowerBit = 1u << 2u;

// Event-driven process-wide thermal/LPM cache (zero Obj-C / autoreleasepool on query path).
std::atomic<uint8_t> g_cached_system_state{0u};
NSOperationQueue *g_observer_queue = nil;
id<NSObject> g_thermal_observer = nil;
id<NSObject> g_power_observer = nil;
os_unfair_lock g_activity_lock = OS_UNFAIR_LOCK_INIT;
id<NSObject> g_latency_activity = nil;
uint32_t g_latency_activity_refs = 0u;

[[nodiscard]] inline ThermalLevel map_thermal_state(NSProcessInfoThermalState state) noexcept {
	switch (state) {
	case NSProcessInfoThermalStateNominal:
		return ThermalLevel::Nominal;
	case NSProcessInfoThermalStateFair:
		return ThermalLevel::Fair;
	case NSProcessInfoThermalStateSerious:
		return ThermalLevel::Serious;
	case NSProcessInfoThermalStateCritical:
		return ThermalLevel::Critical;
	default:
		return ThermalLevel::Nominal;
	}
}

[[nodiscard]] inline uint8_t pack_system_state(ThermalLevel level, bool low_power) noexcept {
	return static_cast<uint8_t>(
		(static_cast<uint8_t>(level) & kCachedThermalMask) |
		(low_power ? kCachedLowPowerBit : 0u));
}

void publish_system_state() noexcept {
	@autoreleasepool {
		NSProcessInfo *const info = [NSProcessInfo processInfo];
		const ThermalLevel level = map_thermal_state(info.thermalState);
		const bool low_power = info.lowPowerModeEnabled ? true : false;
		g_cached_system_state.store(pack_system_state(level, low_power), std::memory_order_release);
	}
}

void ensure_system_thermal_observer() noexcept {
	static dispatch_once_t once_token = 0;
	dispatch_once(&once_token, ^{
		@autoreleasepool {
			// Register public notifications on a dedicated serial NSOperationQueue (works in
			// headless CLI processes without a main RunLoop), then capture the initial snapshot
			// so zero state transitions can be lost between registration and query.
			NSOperationQueue *const queue = [[NSOperationQueue alloc] init];
			queue.name = @"boil.thermal.governor";
			queue.maxConcurrentOperationCount = 1;
			queue.qualityOfService = NSQualityOfServiceUtility;
			g_observer_queue = queue;

			NSNotificationCenter *const center = [NSNotificationCenter defaultCenter];
			g_thermal_observer = [center
				addObserverForName:NSProcessInfoThermalStateDidChangeNotification
							object:nil
							 queue:queue
						usingBlock:^(__unused NSNotification *note) {
							publish_system_state();
						}];
			g_power_observer = [center
				addObserverForName:NSProcessInfoPowerStateDidChangeNotification
							object:nil
							 queue:queue
						usingBlock:^(__unused NSNotification *note) {
							publish_system_state();
						}];

			// Capture the initial snapshot directly on the initializing thread after registering
			// observers. Never block on another NSOperationQueue inside dispatch_once, which can
			// deadlock when Swift Concurrency cooperative threads initialize BoilWorld concurrently.
			publish_system_state();
		}
	});
}

[[nodiscard]] inline uint8_t load_cached_system_state() noexcept {
	ensure_system_thermal_observer();
	return g_cached_system_state.load(std::memory_order_acquire);
}

[[nodiscard]] inline uint32_t load_override_acquire(uint32_t &slot) noexcept {
	return std::atomic_ref<uint32_t>(slot).load(std::memory_order_acquire);
}

inline void store_override_release(uint32_t &slot, uint32_t value) noexcept {
	std::atomic_ref<uint32_t>(slot).store(value, std::memory_order_release);
}

} // namespace

HardwareTopology HardwareTopology::probe() noexcept {
	HardwareTopology topo{};
	(void)probe_perf_tier_names();

	const uint64_t p_cores = read_sysctl_u64("hw.perflevel0.physicalcpu");
	const uint64_t e_cores = read_sysctl_u64("hw.perflevel1.physicalcpu");
	const uint64_t nperflevels = read_sysctl_u64("hw.nperflevels");
	const uint64_t e2_cores = (nperflevels >= 3u) ? read_sysctl_u64("hw.perflevel2.physicalcpu") : 0u;
	const uint64_t total_e_cores = e_cores + e2_cores;
	const uint64_t phys_cores = read_sysctl_u64("hw.physicalcpu");
	const uint64_t ncpu = read_sysctl_u64("hw.ncpu");

	if (p_cores > 0u) {
		topo.perf_cores = static_cast<uint32_t>(p_cores);
		topo.eff_cores = static_cast<uint32_t>(total_e_cores);
		const uint64_t sum = p_cores + total_e_cores;
		topo.total_cores = static_cast<uint32_t>(phys_cores > sum ? phys_cores : sum);
	} else {
		const uint64_t fallback = phys_cores > 0u ? phys_cores : (ncpu > 0u ? ncpu : 1u);
		topo.perf_cores = static_cast<uint32_t>(fallback);
		topo.eff_cores = 0u;
		topo.total_cores = static_cast<uint32_t>(fallback);
	}

	topo.ram_bytes = read_sysctl_u64("hw.memsize");
	topo.perf_l2_cache_bytes = read_sysctl_u64("hw.perflevel0.l2cachesize");
	topo.eff_l2_cache_bytes = read_sysctl_u64("hw.perflevel1.l2cachesize");
	topo.l2_cache_bytes = read_sysctl_u64("hw.l2cachesize");
	if (topo.l2_cache_bytes == 0u) {
		topo.l2_cache_bytes = topo.perf_l2_cache_bytes > 0u
			? topo.perf_l2_cache_bytes
			: topo.eff_l2_cache_bytes;
	}

	const uint64_t line = read_sysctl_u64("hw.cachelinesize");
	topo.cache_line_bytes = line > 0u ? static_cast<uint32_t>(line) : BOIL_CACHE_LINE_SIZE;
	return topo;
}

ThermalGovernor::ThermalGovernor() noexcept {
	ensure_system_thermal_observer();
}

ThermalLevel ThermalGovernor::query_thermal_level() const noexcept {
	const uint32_t packed = load_override_acquire(m_override_state);
	if ((packed & kOverrideActiveBit) != 0u) {
		return static_cast<ThermalLevel>((packed >> kOverrideThermalShift) & kOverrideThermalMask);
	}
	return static_cast<ThermalLevel>(load_cached_system_state() & kCachedThermalMask);
}

bool ThermalGovernor::is_low_power_mode() const noexcept {
	const uint32_t packed = load_override_acquire(m_override_state);
	if ((packed & kOverrideActiveBit) != 0u) {
		return (packed & kOverrideLowPowerBit) != 0u;
	}
	return (load_cached_system_state() & kCachedLowPowerBit) != 0u;
}

AdaptiveBudget ThermalGovernor::evaluate_budget(
	PowerMode mode,
	bool gpu_render_active) const noexcept
{
	const uint32_t packed = load_override_acquire(m_override_state);
	ThermalLevel level = ThermalLevel::Nominal;
	bool low_power = false;

	if ((packed & kOverrideActiveBit) != 0u) {
		level = static_cast<ThermalLevel>((packed >> kOverrideThermalShift) & kOverrideThermalMask);
		low_power = (packed & kOverrideLowPowerBit) != 0u;
	} else {
		const uint8_t cached = load_cached_system_state();
		level = static_cast<ThermalLevel>(cached & kCachedThermalMask);
		low_power = (cached & kCachedLowPowerBit) != 0u;
	}

	return compute_adaptive_budget(level, low_power, mode, gpu_render_active, scale_solver_iters_thermally);
}

void ThermalGovernor::set_override_for_testing(ThermalLevel level, bool low_power_mode) noexcept {
	uint32_t packed = kOverrideActiveBit;
	packed |= (static_cast<uint32_t>(level) & kOverrideThermalMask) << kOverrideThermalShift;
	if (low_power_mode) {
		packed |= kOverrideLowPowerBit;
	}
	store_override_release(m_override_state, packed);
}

void ThermalGovernor::clear_override_for_testing() noexcept {
	store_override_release(m_override_state, 0u);
}

bool ThermalGovernor::has_override_for_testing() const noexcept {
	return (load_override_acquire(m_override_state) & kOverrideActiveBit) != 0u;
}

void acquire_latency_activity() noexcept {
	os_unfair_lock_lock(&g_activity_lock);
	if (g_latency_activity_refs == 0u) {
		@autoreleasepool {
			g_latency_activity = [[NSProcessInfo processInfo]
				beginActivityWithOptions:(NSActivityUserInitiated | NSActivityLatencyCritical)
								  reason:@"Boil real-time physics simulation"];
		}
	}
	++g_latency_activity_refs;
	os_unfair_lock_unlock(&g_activity_lock);
}

void release_latency_activity() noexcept {
	os_unfair_lock_lock(&g_activity_lock);
	if (g_latency_activity_refs > 0u) {
		--g_latency_activity_refs;
		if (g_latency_activity_refs == 0u && g_latency_activity != nil) {
			id<NSObject> token = g_latency_activity;
			g_latency_activity = nil;
			os_unfair_lock_unlock(&g_activity_lock);
			@autoreleasepool {
				[[NSProcessInfo processInfo] endActivity:token];
			}
			return;
		}
	}
	os_unfair_lock_unlock(&g_activity_lock);
}

bool test_thermal_observer_notification_roundtrip() noexcept {
	ensure_system_thermal_observer();
	NSOperationQueue *const queue = g_observer_queue;
	if (queue == nil) {
		return false;
	}
	@autoreleasepool {
		NSNotificationCenter *const center = [NSNotificationCenter defaultCenter];
		[center postNotificationName:NSProcessInfoThermalStateDidChangeNotification object:nil];
		[center postNotificationName:NSProcessInfoPowerStateDidChangeNotification object:nil];
		dispatch_semaphore_t done = dispatch_semaphore_create(0);
		[queue addOperationWithBlock:^{
			dispatch_semaphore_signal(done);
		}];
		const dispatch_time_t deadline = dispatch_time(DISPATCH_TIME_NOW, 2ll * NSEC_PER_SEC);
		return dispatch_semaphore_wait(done, deadline) == 0;
	}
}

} // namespace boil::substrate

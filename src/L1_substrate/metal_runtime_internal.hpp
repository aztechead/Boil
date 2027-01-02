// Boil Physics Engine — Layer 1 Private Metal 4 / Metal 3.2 Runtime Internals
// SPDX-License-Identifier: MIT

#pragma once

#include "metal_runtime.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <TargetConditionals.h>

#if !TARGET_OS_SIMULATOR
	#define BOIL_HAS_METAL4_SDK 1
#else
	#define BOIL_HAS_METAL4_SDK 0
#endif

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace boil::gpu {

inline constexpr uint32_t kSlotBits = 20u;
inline constexpr uint32_t kSlotMask = (1u << kSlotBits) - 1u;
inline constexpr uint32_t kGenMask = (1u << (32u - kSlotBits)) - 1u;
inline constexpr uint64_t kPushAlign = 256u;
inline constexpr uint64_t kInitialPushBytes = 1024u * 1024u;
inline constexpr uint32_t kInFlightSlots = 3u;
inline constexpr uint64_t kEventWaitTimeoutMS = 5000u;
[[maybe_unused]] inline constexpr NSUInteger kResidencyInitCap = 128u;

[[nodiscard]] constexpr uint32_t pack_handle(uint32_t slot, uint32_t gen) noexcept {
	return (gen << kSlotBits) | (slot & kSlotMask);
}
[[nodiscard]] constexpr uint32_t handle_slot(uint32_t id) noexcept { return id & kSlotMask; }
[[nodiscard]] constexpr uint32_t handle_gen(uint32_t id) noexcept { return id >> kSlotBits; }
[[nodiscard]] constexpr uint32_t next_gen(uint32_t cur) noexcept {
	const uint32_t nxt = (cur + 1u) & kGenMask;
	return (nxt == 0u) ? 1u : nxt;
}
[[nodiscard]] constexpr uint64_t align_up(uint64_t v, uint64_t a) noexcept {
	return (v + (a - 1u)) & ~(a - 1u);
}

struct BufferSlot {
	id<MTLBuffer> _Nullable buffer = nil;
	void * _Nullable contents = nullptr;
	uint64_t size = 0u;
	uint64_t allocation_id = 0u;
	uint64_t last_gpu_sync_value = 0u;
	uint32_t generation = 1u;
	bool alive = false;
	mutable bool externally_exported = false;
};

struct PipelineSlot {
	id<MTLComputePipelineState> _Nullable state = nil;
	uint32_t max_threads_per_threadgroup = 0u;
	uint32_t generation = 1u;
	bool alive = false;
};

template <typename Vec, typename Handle>
[[nodiscard]] auto * _Nullable lookup_slot(Vec &slots, Handle h) noexcept {
	using SlotPtr = decltype(&slots[0]);
	if (!h.is_valid()) {
		return static_cast<SlotPtr>(nullptr);
	}
	const uint32_t idx = handle_slot(h.id);
	if (idx >= slots.size()) {
		return static_cast<SlotPtr>(nullptr);
	}
	auto &s = slots[idx];
	return (s.alive && s.generation == handle_gen(h.id)) ? &s : static_cast<SlotPtr>(nullptr);
}

struct FeedbackCore {
	std::mutex mutex;
	std::condition_variable cv;
	uint64_t slot_done_sig[kInFlightSlots] = {};
	double slot_gpu_ms[kInFlightSlots] = {};
	bool async_failed = false;
	char async_error[256] = {};
};

} // namespace boil::gpu

/// Objective-C ref-counted feedback container retained by Metal 4 commit feedback blocks
/// so teardown races can never dereference a freed MetalRuntime::Impl pointer.
@interface BoilFeedbackState : NSObject
- (nullable instancetype)init;
- (void)recordCompletionForSlot:(uint32_t)slot
					  syncValue:(uint64_t)sig
						  gpuMs:(double)ms
						  error:(nullable NSError *)err;
- (BOOL)waitForSlot:(uint32_t)slot
		  syncValue:(uint64_t)sig
		  timeoutMS:(uint64_t)timeout_ms
		   outGpuMs:(nullable double *)out_gpu_ms
	   outHadError:(nonnull bool *)out_had_error
		outErrorBuf:(nonnull char *)out_err_buf
	outErrorBufSize:(size_t)out_err_size;
- (BOOL)consumePendingErrorInto:(nonnull char *)out_err_buf
						bufSize:(size_t)out_err_size;
- (double)lastGpuMsForSlot:(uint32_t)slot;
@end

namespace boil::gpu {

struct MetalRuntime::Impl {
	id<MTLDevice> _Nullable device = nil;
	id<MTLCommandQueue> _Nullable mtl3_queue = nil;
	id<MTLLibrary> _Nullable library = nil;

#if BOIL_HAS_METAL4_SDK
	id<MTL4CommandQueue> _Nullable mtl4_queue API_AVAILABLE(macos(26.0), ios(26.0)) = nil;
	id<MTL4CommandAllocator> _Nullable mtl4_allocators[kInFlightSlots] API_AVAILABLE(macos(26.0), ios(26.0)) = {nil, nil, nil};
	id<MTL4CommandBuffer> _Nullable mtl4_cmd_buffer API_AVAILABLE(macos(26.0), ios(26.0)) = nil;
	id<MTL4ArgumentTable> _Nullable mtl4_arg_table API_AVAILABLE(macos(26.0), ios(26.0)) = nil;
	id<MTL4Compiler> _Nullable mtl4_compiler API_AVAILABLE(macos(26.0), ios(26.0)) = nil;
	id<MTLResidencySet> _Nullable residency_set API_AVAILABLE(macos(15.0), ios(18.0)) = nil;
#endif
	id<MTLSharedEvent> _Nullable sync_event = nil;
	BoilFeedbackState * _Nullable feedback_state = nil;

	mutable std::mutex fence_mutex;
	mutable id<MTLSharedEvent> _Nullable external_read_event = nil;
	mutable uint64_t external_read_value = 0u;
	mutable uint64_t external_read_gpu_waited_value = 0u;
	mutable std::atomic<uint64_t> external_read_gpu_wait_count{0u};
	mutable std::atomic<bool> has_external_read_fence{false};

	std::atomic<uint64_t> sync_value{0u};
	mutable std::atomic<uint64_t> pending_async_value{0u};
	uint64_t slot_signal_values[kInFlightSlots] = {};
	uint32_t next_slot = 0u;
	uint64_t next_allocation_id = 0u;

	bool residency_dirty = false;
	bool use_metal4 = false;

	id<MTLBuffer> _Nullable push_buffers[kInFlightSlots] = {nil, nil, nil};
	uint64_t push_capacities[kInFlightSlots] = {};
	DeviceInfo info{};
	mutable char error_buf[512] = {};
	std::vector<BufferSlot> buffers;
	std::vector<uint32_t> free_buffers;
	std::vector<PipelineSlot> pipelines;
	bool deferred_active = false;
	std::vector<DispatchDesc> deferred_descs;
	std::vector<BufferBinding> deferred_bindings;
	std::vector<uint8_t> deferred_push_bytes;
	std::vector<uint32_t> deferred_bind_offsets;
	std::vector<uint32_t> deferred_push_offsets;
	std::vector<uint32_t> deferred_seen_buffers;

	void clear_deferred() noexcept {
		deferred_descs.clear();
		deferred_bindings.clear();
		deferred_push_bytes.clear();
		deferred_bind_offsets.clear();
		deferred_push_offsets.clear();
		deferred_seen_buffers.clear();
	}

	[[nodiscard]] bool deferred_uses_buffer(uint32_t buf_id) const noexcept {
		for (uint32_t seen : deferred_seen_buffers) {
			if (seen == buf_id) { return true; }
		}
		return false;
	}

	void deferred_record_buffer(uint32_t buf_id) noexcept {
		if (!deferred_uses_buffer(buf_id)) { deferred_seen_buffers.push_back(buf_id); }
	}

	void clear_error() const noexcept { error_buf[0] = '\0'; }

	void set_error(const char * _Nullable msg) const noexcept {
		if (msg == nullptr) {
			error_buf[0] = '\0';
			return;
		}
		std::strncpy(error_buf, msg, sizeof(error_buf) - 1u);
		error_buf[sizeof(error_buf) - 1u] = '\0';
	}

	void set_nserror(const char * _Nonnull prefix, NSError * _Nullable err) const noexcept {
		const char *desc = (err != nil) ? [[err localizedDescription] UTF8String] : nullptr;
		if (desc == nullptr) {
			set_error(prefix);
			return;
		}
		std::snprintf(error_buf, sizeof(error_buf), "%s: %s", prefix, desc);
	}

	void clear_pending_up_to(uint64_t target) const noexcept {
		uint64_t cur = pending_async_value.load(std::memory_order_acquire);
		while (cur != 0u && cur <= target) {
			if (pending_async_value.compare_exchange_weak(cur, 0u, std::memory_order_acq_rel)) {
				break;
			}
		}
	}

	void set_residency(id<MTLAllocation> _Nullable alloc, bool add) noexcept;
	void commit_residency_if_dirty() noexcept;
	[[nodiscard]] bool ensure_push_buffer(uint32_t slot, uint64_t required) noexcept;
	void init_metal4() noexcept;
	[[nodiscard]] Result<void> wait_event_checked(id<MTLSharedEvent> _Nullable event, uint64_t value, const char * _Nonnull label) const noexcept;
	[[nodiscard]] Result<void> wait_external_read_fence() const noexcept;
	[[nodiscard]] Result<void> wait_pending_async_impl(bool wait_external) const noexcept;
	[[nodiscard]] Result<void> wait_all_slots_and_external() const noexcept;
	[[nodiscard]] Result<void> acquire_ring_slot(uint32_t &out_slot) noexcept;
	[[nodiscard]] Result<void> validate_batch(const DispatchDesc * _Nullable descs, uint32_t count, uint64_t &out_push_bytes) noexcept;
	[[nodiscard]] Result<uint64_t> dispatch_metal4(const DispatchDesc * _Nullable descs, uint32_t count, bool is_async, double * _Nullable out_gpu_ms) noexcept;
	[[nodiscard]] Result<void> dispatch_metal3(const DispatchDesc * _Nullable descs, uint32_t count, double * _Nullable out_gpu_ms) noexcept;

	~Impl() noexcept;
};

} // namespace boil::gpu

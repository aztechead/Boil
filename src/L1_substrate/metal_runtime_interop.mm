// Boil Physics Engine — Layer 1 Metal 4 Native Interop & Async Sync Helpers
// SPDX-License-Identifier: MIT

#include "metal_runtime_internal.hpp"

#include <chrono>
#include <new>

@implementation BoilFeedbackState {
	boil::gpu::FeedbackCore *_core;
}

- (instancetype)init {
	self = [super init];
	if (self != nil) {
		_core = new (std::nothrow) boil::gpu::FeedbackCore();
		if (_core == nullptr) { return nil; }
	}
	return self;
}

- (void)dealloc {
	delete _core;
	_core = nullptr;
}

- (void)recordCompletionForSlot:(uint32_t)slot
					  syncValue:(uint64_t)sig
						  gpuMs:(double)ms
						  error:(nullable NSError *)err {
	if (_core == nullptr || slot >= boil::gpu::kInFlightSlots) { return; }
	const char *err_utf8 = (err != nil) ? [[err localizedDescription] UTF8String] : nullptr;
	{
		std::lock_guard<std::mutex> lock(_core->mutex);
		if (sig >= _core->slot_done_sig[slot]) {
			_core->slot_done_sig[slot] = sig;
			_core->slot_gpu_ms[slot] = ms;
		}
		if (err != nil && !_core->async_failed) {
			_core->async_failed = true;
			const char *msg = (err_utf8 != nullptr) ? err_utf8 : "Unknown Metal 4 GPU error";
			std::strncpy(_core->async_error, msg, sizeof(_core->async_error) - 1u);
			_core->async_error[sizeof(_core->async_error) - 1u] = '\0';
		}
	}
	_core->cv.notify_all();
}

- (BOOL)waitForSlot:(uint32_t)slot
		  syncValue:(uint64_t)sig
		  timeoutMS:(uint64_t)timeout_ms
		   outGpuMs:(nullable double *)out_gpu_ms
	   outHadError:(nonnull bool *)out_had_error
		outErrorBuf:(nonnull char *)out_err_buf
	outErrorBufSize:(size_t)out_err_size {
	*out_had_error = false;
	if (out_err_size > 0u) { out_err_buf[0] = '\0'; }
	if (_core == nullptr || slot >= boil::gpu::kInFlightSlots) { return NO; }
	std::unique_lock<std::mutex> lock(_core->mutex);
	const bool done = _core->cv.wait_for(
		lock,
		std::chrono::milliseconds(timeout_ms),
		[&]() noexcept { return _core->slot_done_sig[slot] >= sig; });
	if (!done) { return NO; }
	if (out_gpu_ms != nullptr) { *out_gpu_ms = _core->slot_gpu_ms[slot]; }
	if (_core->async_failed) {
		*out_had_error = true;
		if (out_err_size > 0u) {
			std::strncpy(out_err_buf, _core->async_error, out_err_size - 1u);
			out_err_buf[out_err_size - 1u] = '\0';
		}
		_core->async_failed = false;
		_core->async_error[0] = '\0';
	}
	return YES;
}

- (BOOL)consumePendingErrorInto:(nonnull char *)out_err_buf bufSize:(size_t)out_err_size {
	if (out_err_size > 0u) { out_err_buf[0] = '\0'; }
	if (_core == nullptr) { return NO; }
	std::lock_guard<std::mutex> lock(_core->mutex);
	if (!_core->async_failed) { return NO; }
	if (out_err_size > 0u) {
		std::strncpy(out_err_buf, _core->async_error, out_err_size - 1u);
		out_err_buf[out_err_size - 1u] = '\0';
	}
	_core->async_failed = false;
	_core->async_error[0] = '\0';
	return YES;
}

- (double)lastGpuMsForSlot:(uint32_t)slot {
	if (_core == nullptr || slot >= boil::gpu::kInFlightSlots) { return 0.0; }
	std::lock_guard<std::mutex> lock(_core->mutex);
	return _core->slot_gpu_ms[slot];
}

@end

namespace boil::gpu {

Result<void> MetalRuntime::Impl::wait_event_checked(
	id<MTLSharedEvent> event, uint64_t value, const char *label) const noexcept {
	if (event == nil || value == 0u || [event signaledValue] >= value) {
		return Result<void>::success();
	}
	if (![event waitUntilSignaledValue:value timeoutMS:kEventWaitTimeoutMS]) {
		std::snprintf(error_buf, sizeof(error_buf), "Timed out waiting for %s value %llu", label,
			static_cast<unsigned long long>(value));
		return ErrorCode::InvalidState;
	}
	return Result<void>::success();
}

Result<void> MetalRuntime::Impl::wait_external_read_fence() const noexcept {
	if (!has_external_read_fence.load(std::memory_order_acquire)) {
		return Result<void>::success();
	}
	id<MTLSharedEvent> ev = nil;
	uint64_t val = 0u;
	{
		std::lock_guard<std::mutex> lock(fence_mutex);
		ev = external_read_event;
		val = external_read_value;
	}
	if (ev == nil || val == 0u) {
		has_external_read_fence.store(false, std::memory_order_release);
		return Result<void>::success();
	}
	if (const Result<void> wr = wait_event_checked(ev, val, "external_read_event"); !wr.ok()) {
		return wr;
	}
	std::lock_guard<std::mutex> lock(fence_mutex);
	if (external_read_event == ev && external_read_value == val) {
		external_read_event = nil;
		external_read_value = 0u;
		external_read_gpu_waited_value = 0u;
		has_external_read_fence.store(false, std::memory_order_release);
	}
	return Result<void>::success();
}

Result<void> MetalRuntime::Impl::wait_pending_async_impl(bool wait_external) const noexcept {
	const uint64_t target = pending_async_value.load(std::memory_order_acquire);
	Result<void> first_err = Result<void>::success();
	if (target > 0u && sync_event != nil) {
		if (const Result<void> wr = wait_event_checked(sync_event, target, "sync_event"); !wr.ok()) {
			return wr;
		}
		if (feedback_state != nil) {
			char fb_err[256] = {};
			bool had_err = false;
			for (uint32_t s = 0u; s < kInFlightSlots; ++s) {
				const uint64_t sig = slot_signal_values[s];
				if (sig == 0u || sig > target) { continue; }
				bool slot_err = false;
				char slot_msg[256] = {};
				if (![feedback_state waitForSlot:s syncValue:sig timeoutMS:kEventWaitTimeoutMS
										outGpuMs:nullptr outHadError:&slot_err
									 outErrorBuf:slot_msg outErrorBufSize:sizeof(slot_msg)]) {
					set_error("Timed out waiting for Metal 4 commit feedback");
					return ErrorCode::InvalidState;
				}
				if (slot_err && !had_err) {
					had_err = true;
					std::strncpy(fb_err, slot_msg, sizeof(fb_err) - 1u);
					fb_err[sizeof(fb_err) - 1u] = '\0';
				}
			}
			if ([feedback_state consumePendingErrorInto:fb_err bufSize:sizeof(fb_err)] && !had_err) {
				had_err = true;
			}
			if (had_err) {
				std::snprintf(error_buf, sizeof(error_buf), "Metal 4 async GPU execution failed: %s", fb_err);
				first_err = ErrorCode::InvalidState;
			}
		}
		clear_pending_up_to(target);
	} else if (feedback_state != nil) {
		char fb_err[256] = {};
		if ([feedback_state consumePendingErrorInto:fb_err bufSize:sizeof(fb_err)]) {
			std::snprintf(error_buf, sizeof(error_buf), "Metal 4 async GPU execution failed: %s", fb_err);
			first_err = ErrorCode::InvalidState;
		}
	}
	if (wait_external) {
		if (const Result<void> ext_res = wait_external_read_fence(); !ext_res.ok() && first_err.ok()) {
			first_err = ext_res;
		}
	}
	if (first_err.ok()) { clear_error(); }
	return first_err;
}

Result<void> MetalRuntime::Impl::wait_all_slots_and_external() const noexcept {
	Result<void> first_err = Result<void>::success();
	uint64_t max_sig = pending_async_value.load(std::memory_order_acquire);
	for (uint32_t s = 0u; s < kInFlightSlots; ++s) {
		if (slot_signal_values[s] > max_sig) { max_sig = slot_signal_values[s]; }
	}
	if (max_sig > 0u && sync_event != nil) {
		if (const Result<void> wr = wait_event_checked(sync_event, max_sig, "sync_event"); !wr.ok()) {
			return wr;
		}
		if (feedback_state != nil) {
			for (uint32_t s = 0u; s < kInFlightSlots; ++s) {
				if (slot_signal_values[s] == 0u) { continue; }
				bool slot_err = false;
				char slot_msg[256] = {};
				if (![feedback_state waitForSlot:s syncValue:slot_signal_values[s] timeoutMS:kEventWaitTimeoutMS
										outGpuMs:nullptr outHadError:&slot_err
									 outErrorBuf:slot_msg outErrorBufSize:sizeof(slot_msg)]) {
					first_err = ErrorCode::InvalidState;
				}
			}
		}
		clear_pending_up_to(max_sig);
	}
	if (const Result<void> ext_res = wait_external_read_fence(); !ext_res.ok() && first_err.ok()) {
		first_err = ext_res;
	}
	return first_err;
}

Result<void> MetalRuntime::Impl::acquire_ring_slot(uint32_t &out_slot) noexcept {
	const uint32_t slot = next_slot;
	if (slot_signal_values[slot] > 0u && sync_event != nil) {
		if (const Result<void> wr = wait_event_checked(sync_event, slot_signal_values[slot], "ring_slot_sync_event"); !wr.ok()) {
			return wr;
		}
	}
	out_slot = slot;
	return Result<void>::success();
}

Result<uint64_t> MetalRuntime::flush_deferred_batch_async() noexcept {
	@autoreleasepool {
		m_impl->deferred_active = false;
		const uint32_t count = static_cast<uint32_t>(m_impl->deferred_descs.size());
		if (count == 0u) {
			m_impl->clear_deferred();
			m_impl->clear_error();
			return m_impl->sync_value.load(std::memory_order_acquire);
		}
		for (uint32_t i = 0u; i < count; ++i) {
			DispatchDesc &d = m_impl->deferred_descs[i];
			d.buffers = (d.buffer_count > 0u)
				? (m_impl->deferred_bindings.data() + m_impl->deferred_bind_offsets[i]) : nullptr;
			d.push_bytes = (d.push_size > 0u)
				? (m_impl->deferred_push_bytes.data() + m_impl->deferred_push_offsets[i]) : nullptr;
		}
		uint64_t push_bytes = 0u;
		Result<void> valid = m_impl->validate_batch(m_impl->deferred_descs.data(), count, push_bytes);
		Result<uint64_t> out = ErrorCode::InvalidState;
		if (!valid) {
			out = valid.error();
		} else if (m_impl->use_metal4) {
			out = m_impl->dispatch_metal4(m_impl->deferred_descs.data(), count, true, nullptr);
		} else {
			const Result<void> sr = m_impl->dispatch_metal3(m_impl->deferred_descs.data(), count, nullptr);
			out = sr.ok() ? Result<uint64_t>(m_impl->sync_value.load(std::memory_order_acquire)) : Result<uint64_t>(sr.error());
		}
		m_impl->clear_deferred();
		return out;
	}
}

Result<void> MetalRuntime::wait_pending_async() noexcept {
	@autoreleasepool {
		return (m_impl != nullptr) ? m_impl->wait_pending_async_impl(true) : Result<void>::success();
	}
}

Result<void> MetalRuntime::wait_pending_async_only() noexcept {
	@autoreleasepool {
		return (m_impl != nullptr) ? m_impl->wait_pending_async_impl(false) : Result<void>::success();
	}
}

void MetalRuntime::wait_if_buffer_externally_read(BufferHandle handle) noexcept {
	if (m_impl == nullptr) { return; }
	BufferSlot *slot = lookup_slot(m_impl->buffers, handle);
	if (slot == nullptr) { return; }
	bool exported = false;
	{
		std::lock_guard<std::mutex> lock(m_impl->fence_mutex);
		exported = slot->externally_exported;
	}
	if (!exported) { return; }
	@autoreleasepool {
		const Result<void> res = m_impl->wait_external_read_fence();
		if (res.ok()) {
			std::lock_guard<std::mutex> lock(m_impl->fence_mutex);
			slot->externally_exported = false;
		}
	}
}

uint64_t MetalRuntime::external_read_gpu_wait_count() const noexcept {
	return (m_impl != nullptr) ? m_impl->external_read_gpu_wait_count.load(std::memory_order_relaxed) : 0u;
}

uint64_t MetalRuntime::external_read_gpu_waited_value() const noexcept {
	if (m_impl == nullptr) { return 0u; }
	std::lock_guard<std::mutex> lock(m_impl->fence_mutex);
	return m_impl->external_read_gpu_waited_value;
}

void *MetalRuntime::native_device_unretained() const noexcept {
	return (m_impl != nullptr && m_impl->device != nil) ? (__bridge void *)m_impl->device : nullptr;
}

void *MetalRuntime::native_sync_event_unretained() const noexcept {
	return (m_impl != nullptr && m_impl->sync_event != nil) ? (__bridge void *)m_impl->sync_event : nullptr;
}

uint64_t MetalRuntime::last_signaled_sync_value() const noexcept {
	return (m_impl != nullptr) ? m_impl->sync_value.load(std::memory_order_acquire) : 0u;
}

bool MetalRuntime::has_pending_async() const noexcept {
	return (m_impl != nullptr) && (m_impl->pending_async_value.load(std::memory_order_acquire) != 0u);
}

void *MetalRuntime::retain_native_buffer(
	BufferHandle h, uint64_t *out_gpu_address, uint64_t *out_byte_length, uint64_t *out_allocation_id) const noexcept {
	if (out_gpu_address != nullptr) { *out_gpu_address = 0u; }
	if (out_byte_length != nullptr) { *out_byte_length = 0u; }
	if (out_allocation_id != nullptr) { *out_allocation_id = 0u; }
	if (m_impl == nullptr) { return nullptr; }
	const BufferSlot *slot = lookup_slot(m_impl->buffers, h);
	if (slot == nullptr || slot->buffer == nil) { return nullptr; }
	if (out_gpu_address != nullptr) { *out_gpu_address = static_cast<uint64_t>([slot->buffer gpuAddress]); }
	if (out_byte_length != nullptr) { *out_byte_length = static_cast<uint64_t>([slot->buffer length]); }
	if (out_allocation_id != nullptr) { *out_allocation_id = slot->allocation_id; }
	{
		std::lock_guard<std::mutex> lock(m_impl->fence_mutex);
		slot->externally_exported = true;
	}
	return const_cast<void *>(CFBridgingRetain(slot->buffer));
}

void MetalRuntime::release_native_object(void *cf_obj) noexcept {
	if (cf_obj != nullptr) { CFRelease(cf_obj); }
}

void MetalRuntime::set_external_read_fence(void *mtl_shared_event_unretained, uint64_t value) noexcept {
	if (m_impl == nullptr) { return; }
	std::lock_guard<std::mutex> lock(m_impl->fence_mutex);
	if (mtl_shared_event_unretained == nullptr || value == 0u) {
		m_impl->external_read_event = nil;
		m_impl->external_read_value = 0u;
		m_impl->external_read_gpu_waited_value = 0u;
		m_impl->has_external_read_fence.store(false, std::memory_order_release);
		return;
	}
	id<MTLSharedEvent> ev = (__bridge id<MTLSharedEvent>)mtl_shared_event_unretained;
	if (m_impl->external_read_event == ev) {
		if (value > m_impl->external_read_value) { m_impl->external_read_value = value; }
	} else {
		m_impl->external_read_event = ev;
		m_impl->external_read_value = value;
		m_impl->external_read_gpu_waited_value = 0u;
	}
	m_impl->has_external_read_fence.store(true, std::memory_order_release);
}

} // namespace boil::gpu

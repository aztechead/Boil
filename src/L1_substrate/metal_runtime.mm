// Boil Physics Engine — Layer 1 Native Metal 4 / Metal 3.2 Compute Runtime
// SPDX-License-Identifier: MIT

#include "metal_runtime_internal.hpp"

#include <limits>
#include <new>
#include <unistd.h>

namespace boil::gpu {
namespace {

std::mutex g_destroy_hook_mutex;
MetalRuntime::DestroyHook g_destroy_hooks[4] = {};
uint32_t g_destroy_hook_count = 0u;

} // namespace

MetalRuntime::Impl::~Impl() noexcept {
	@autoreleasepool {
		(void)wait_all_slots_and_external();
		{
			std::lock_guard<std::mutex> lock(fence_mutex);
			external_read_event = nil;
			external_read_value = 0u;
			external_read_gpu_waited_value = 0u;
			has_external_read_fence.store(false, std::memory_order_release);
		}
#if BOIL_HAS_METAL4_SDK
		if (@available(macOS 26.0, iOS 26.0, *)) {
			if (mtl4_queue != nil && residency_set != nil) {
				[mtl4_queue removeResidencySet:residency_set];
			}
		}
		if (@available(macOS 15.0, iOS 18.0, *)) {
			if (residency_set != nil) {
				[residency_set removeAllAllocations];
				[residency_set commit];
				residency_set = nil;
			}
		}
#endif
		for (uint32_t s = 0u; s < kInFlightSlots; ++s) {
			push_buffers[s] = nil;
			push_capacities[s] = 0u;
			slot_signal_values[s] = 0u;
		}
		pipelines.clear();
		buffers.clear();
		library = nil;
		feedback_state = nil;
		sync_event = nil;
#if BOIL_HAS_METAL4_SDK
		if (@available(macOS 26.0, iOS 26.0, *)) {
			mtl4_compiler = nil;
			mtl4_arg_table = nil;
			mtl4_cmd_buffer = nil;
			for (uint32_t s = 0u; s < kInFlightSlots; ++s) {
				mtl4_allocators[s] = nil;
			}
			mtl4_queue = nil;
		}
#endif
		mtl3_queue = nil;
		device = nil;
	}
}

void MetalRuntime::Impl::set_residency(id<MTLAllocation> alloc, bool add) noexcept {
#if BOIL_HAS_METAL4_SDK
	if (!use_metal4 || alloc == nil) { return; }
	if (@available(macOS 15.0, iOS 18.0, *)) {
		if (residency_set == nil) { return; }
		if (add) { [residency_set addAllocation:alloc]; } else { [residency_set removeAllocation:alloc]; }
		residency_dirty = true;
	}
#else
	(void)alloc;
	(void)add;
#endif
}

void MetalRuntime::Impl::commit_residency_if_dirty() noexcept {
#if BOIL_HAS_METAL4_SDK
	if (!use_metal4 || !residency_dirty) { return; }
	if (@available(macOS 15.0, iOS 18.0, *)) {
		if (residency_set != nil) {
			[residency_set commit];
			residency_dirty = false;
		}
	}
#endif
}

bool MetalRuntime::Impl::ensure_push_buffer(uint32_t slot, uint64_t required) noexcept {
	if (required == 0u || (push_buffers[slot] != nil && push_capacities[slot] >= required)) {
		return true;
	}
	uint64_t cap = (push_capacities[slot] > 0u) ? push_capacities[slot] : kInitialPushBytes;
	while (cap < required) {
		cap = (cap > std::numeric_limits<uint64_t>::max() / 2u) ? required : cap * 2u;
	}
	if (cap > [device maxBufferLength]) {
		set_error("Push constant buffer exceeds device maxBufferLength");
		return false;
	}
	id<MTLBuffer> next = [device newBufferWithLength:static_cast<NSUInteger>(cap)
											 options:MTLResourceStorageModeShared];
	if (next == nil) {
		set_error("Failed to allocate shared push constant buffer");
		return false;
	}
	next.label = [NSString stringWithFormat:@"BoilPushConstants_%u", slot];
	if (push_buffers[slot] != nil) {
		set_residency(push_buffers[slot], false);
	}
	push_buffers[slot] = next;
	push_capacities[slot] = cap;
	set_residency(push_buffers[slot], true);
	return true;
}

void MetalRuntime::Impl::init_metal4() noexcept {
#if BOIL_HAS_METAL4_SDK
	if (!info.supports_metal4) { return; }
	if (@available(macOS 26.0, iOS 26.0, *)) {
		NSError *err = nil;
		id<MTLSharedEvent> evt = [device newSharedEvent];
		if (evt == nil) { return; }
		evt.label = @"BoilSyncEvent";
		BoilFeedbackState *fb = [[BoilFeedbackState alloc] init];
		if (fb == nil) { return; }
		MTLResidencySetDescriptor *rdesc = [[MTLResidencySetDescriptor alloc] init];
		rdesc.label = @"BoilResidencySet";
		rdesc.initialCapacity = kResidencyInitCap;
		id<MTLResidencySet> rset = [device newResidencySetWithDescriptor:rdesc error:&err];
		MTL4CommandQueueDescriptor *qdesc = [[MTL4CommandQueueDescriptor alloc] init];
		qdesc.label = @"BoilMTL4Queue";
		id<MTL4CommandQueue> q = (rset != nil) ? [device newMTL4CommandQueueWithDescriptor:qdesc error:&err] : nil;
		id<MTL4CommandAllocator> allocs[kInFlightSlots] = {nil, nil, nil};
		bool allocs_ok = (q != nil);
		for (uint32_t s = 0u; allocs_ok && s < kInFlightSlots; ++s) {
			MTL4CommandAllocatorDescriptor *adesc = [[MTL4CommandAllocatorDescriptor alloc] init];
			adesc.label = [NSString stringWithFormat:@"BoilMTL4Allocator_%u", s];
			allocs[s] = [device newCommandAllocatorWithDescriptor:adesc error:&err];
			allocs_ok = (allocs[s] != nil);
		}
		id<MTL4CommandBuffer> cb = allocs_ok ? [device newCommandBuffer] : nil;
		MTL4ArgumentTableDescriptor *tdesc = [[MTL4ArgumentTableDescriptor alloc] init];
		tdesc.maxBufferBindCount = kMaxBufferBindings;
		tdesc.initializeBindings = YES;
		tdesc.label = @"BoilMTL4ArgumentTable";
		id<MTL4ArgumentTable> tbl = (cb != nil) ? [device newArgumentTableWithDescriptor:tdesc error:&err] : nil;
		MTL4CompilerDescriptor *cdesc = [[MTL4CompilerDescriptor alloc] init];
		cdesc.label = @"BoilMTL4Compiler";
		id<MTL4Compiler> comp = (tbl != nil) ? [device newCompilerWithDescriptor:cdesc error:&err] : nil;
		if (comp == nil) { return; }
		cb.label = @"BoilMTL4CommandBuffer";
		sync_event = evt;
		feedback_state = fb;
		residency_set = rset;
		mtl4_queue = q;
		for (uint32_t s = 0u; s < kInFlightSlots; ++s) {
			mtl4_allocators[s] = allocs[s];
		}
		mtl4_cmd_buffer = cb;
		mtl4_arg_table = tbl;
		mtl4_compiler = comp;
		[mtl4_queue addResidencySet:residency_set];
		use_metal4 = true;
		clear_error();
	}
#endif
}

Result<void> MetalRuntime::Impl::validate_batch(
	const DispatchDesc *descs, uint32_t count, uint64_t &out_push_bytes) noexcept {
	out_push_bytes = 0u;
	if (count == 0u) { return Result<void>::success(); }
	if (descs == nullptr) {
		set_error("dispatch_batch_sync called with null descriptor array");
		return ErrorCode::InvalidArgument;
	}
	for (uint32_t i = 0u; i < count; ++i) {
		const DispatchDesc &d = descs[i];
		const PipelineSlot *pso = lookup_slot(pipelines, d.pipeline);
		if (pso == nullptr) {
			set_error("Invalid pipeline handle in dispatch batch");
			return ErrorCode::InvalidHandle;
		}
		if (!d.grid_x || !d.grid_y || !d.grid_z || !d.group_x || !d.group_y || !d.group_z) {
			set_error("Zero grid or threadgroup dimension in dispatch batch");
			return ErrorCode::InvalidArgument;
		}
		const uint64_t tg = uint64_t(d.group_x) * uint64_t(d.group_y) * uint64_t(d.group_z);
		if (tg > pso->max_threads_per_threadgroup) {
			set_error("Threadgroup size exceeds pipeline maxTotalThreadsPerThreadgroup");
			return ErrorCode::InvalidArgument;
		}
		if (d.buffer_count > kMaxBufferBindings || (d.buffer_count > 0u && d.buffers == nullptr)) {
			set_error("Invalid buffer binding array in dispatch batch");
			return ErrorCode::InvalidArgument;
		}
		uint32_t used_mask = 0u;
		for (uint32_t b = 0u; b < d.buffer_count; ++b) {
			const BufferBinding &bind = d.buffers[b];
			if (bind.index >= kMaxBufferBindings) {
				set_error("Buffer binding index exceeds kMaxBufferBindings");
				return ErrorCode::InvalidArgument;
			}
			const BufferSlot *buf = lookup_slot(buffers, bind.buffer);
			if (buf == nullptr) {
				set_error("Invalid buffer handle in dispatch batch");
				return ErrorCode::InvalidHandle;
			}
			if (bind.offset >= buf->size) {
				set_error("Buffer binding offset out of bounds");
				return ErrorCode::InvalidArgument;
			}
			used_mask |= (1u << bind.index);
		}
		if (d.push_size > 0u) {
			if (d.push_bytes == nullptr || d.push_index >= kMaxBufferBindings) {
				set_error("Invalid push constant payload or slot index");
				return ErrorCode::InvalidArgument;
			}
			if ((used_mask & (1u << d.push_index)) != 0u) {
				set_error("Push constant slot collides with a bound buffer slot");
				return ErrorCode::InvalidArgument;
			}
			const uint64_t aligned = align_up(d.push_size, kPushAlign);
			if (out_push_bytes > std::numeric_limits<uint64_t>::max() - aligned) {
				set_error("Push constant byte total overflow");
				return ErrorCode::OutOfCapacity;
			}
			out_push_bytes += aligned;
		}
	}
	return Result<void>::success();
}

Result<uint64_t> MetalRuntime::Impl::dispatch_metal4(
	const DispatchDesc *descs, uint32_t count, bool is_async, double *out_gpu_ms) noexcept {
#if BOIL_HAS_METAL4_SDK
	if (@available(macOS 26.0, iOS 26.0, *)) {
		uint32_t slot = 0u;
		if (const Result<void> sr = acquire_ring_slot(slot); !sr.ok()) {
			return sr.error();
		}
		uint64_t push_bytes = 0u;
		for (uint32_t i = 0u; i < count; ++i) {
			if (descs[i].push_size > 0u) { push_bytes += align_up(descs[i].push_size, kPushAlign); }
		}
		if (!ensure_push_buffer(slot, push_bytes)) {
			return ErrorCode::OutOfMemory;
		}
		commit_residency_if_dirty();
		id<MTL4CommandAllocator> allocator = mtl4_allocators[slot];
		id<MTLBuffer> push_buf = push_buffers[slot];
		[allocator reset];
		[mtl4_cmd_buffer beginCommandBufferWithAllocator:allocator];
		[mtl4_cmd_buffer useResidencySet:residency_set];
		id<MTL4ComputeCommandEncoder> enc = [mtl4_cmd_buffer computeCommandEncoder];
		if (enc == nil) {
			[mtl4_cmd_buffer endCommandBuffer];
			set_error("Failed to create MTL4ComputeCommandEncoder");
			return ErrorCode::InvalidState;
		}
		enc.label = @"BoilBatchCompute";

		uint8_t *push_dst = (push_buf != nil) ? static_cast<uint8_t *>([push_buf contents]) : nullptr;
		const MTLGPUAddress push_gpu = (push_buf != nil) ? [push_buf gpuAddress] : 0u;
		uint64_t cursor = 0u;
		const uint64_t sig = sync_value.load(std::memory_order_relaxed) + 1u;

		for (uint32_t i = 0u; i < count; ++i) {
			const DispatchDesc &d = descs[i];
			if (i > 0u && d.barrier_before) {
				[enc barrierAfterEncoderStages:MTLStageDispatch
						   beforeEncoderStages:MTLStageDispatch
							 visibilityOptions:MTL4VisibilityOptionDevice];
			}
			[enc setComputePipelineState:lookup_slot(pipelines, d.pipeline)->state];
			for (uint32_t b = 0u; b < d.buffer_count; ++b) {
				const BufferBinding &bind = d.buffers[b];
				BufferSlot *buf = lookup_slot(buffers, bind.buffer);
				buf->last_gpu_sync_value = sig;
				[mtl4_arg_table setAddress:([buf->buffer gpuAddress] + bind.offset) atIndex:bind.index];
			}
			if (d.push_size > 0u) {
				std::memcpy(push_dst + cursor, d.push_bytes, d.push_size);
				[mtl4_arg_table setAddress:(push_gpu + cursor) atIndex:d.push_index];
				cursor += align_up(d.push_size, kPushAlign);
			}
			[enc setArgumentTable:mtl4_arg_table];
			[enc dispatchThreads:MTLSizeMake(d.grid_x, d.grid_y, d.grid_z)
		   threadsPerThreadgroup:MTLSizeMake(d.group_x, d.group_y, d.group_z)];
		}
		[enc endEncoding];
		[mtl4_cmd_buffer endCommandBuffer];

		id<MTLSharedEvent> ext_ev = nil;
		uint64_t ext_val = 0u;
		bool need_ext_wait = false;
		if (has_external_read_fence.load(std::memory_order_acquire)) {
			std::lock_guard<std::mutex> lock(fence_mutex);
			if (external_read_event != nil && external_read_value > external_read_gpu_waited_value) {
				ext_ev = external_read_event;
				ext_val = external_read_value;
				external_read_gpu_waited_value = ext_val;
				external_read_gpu_wait_count.fetch_add(1u, std::memory_order_relaxed);
				need_ext_wait = true;
			}
		}
		if (need_ext_wait) {
			[mtl4_queue waitForEvent:ext_ev value:ext_val];
		}

		BoilFeedbackState *fb_state = feedback_state;
		MTL4CommitOptions *opts = [[MTL4CommitOptions alloc] init];
		[opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
			const double dt = fb.GPUEndTime - fb.GPUStartTime;
			const double ms = (dt > 0.0) ? (dt * 1000.0) : 0.0;
			[fb_state recordCompletionForSlot:slot syncValue:sig gpuMs:ms error:fb.error];
		}];

		sync_value.store(sig, std::memory_order_release);
		slot_signal_values[slot] = sig;
		next_slot = (slot + 1u) % kInFlightSlots;
		id<MTL4CommandBuffer> batch[1] = { mtl4_cmd_buffer };
		[mtl4_queue commit:batch count:1 options:opts];
		[mtl4_queue signalEvent:sync_event value:sig];

		if (is_async) {
			pending_async_value.store(sig, std::memory_order_release);
			clear_error();
			return sig;
		}

		if (const Result<void> wr = wait_event_checked(sync_event, sig, "sync_event"); !wr.ok()) {
			pending_async_value.store(sig, std::memory_order_release);
			return wr.error();
		}
		bool had_err = false;
		char fb_err[256] = {};
		double gpu_ms = 0.0;
		if (![fb_state waitForSlot:slot
						 syncValue:sig
						 timeoutMS:kEventWaitTimeoutMS
						  outGpuMs:&gpu_ms
					   outHadError:&had_err
					   outErrorBuf:fb_err
				   outErrorBufSize:sizeof(fb_err)]) {
			pending_async_value.store(sig, std::memory_order_release);
			set_error("Timed out waiting for Metal 4 commit feedback");
			return ErrorCode::InvalidState;
		}
		clear_pending_up_to(sig);
		if (had_err) {
			std::snprintf(error_buf, sizeof(error_buf), "Metal 4 GPU execution failed: %s", fb_err);
			return ErrorCode::InvalidState;
		}
		if (const Result<void> ext_res = wait_external_read_fence(); !ext_res.ok()) {
			return ext_res.error();
		}
		if (out_gpu_ms != nullptr) { *out_gpu_ms = gpu_ms; }
		clear_error();
		return sig;
	}
#else
	(void)descs;
	(void)count;
	(void)is_async;
	(void)out_gpu_ms;
#endif
	set_error("Metal 4 unavailable on this target");
	return ErrorCode::MetalUnavailable;
}

Result<void> MetalRuntime::Impl::dispatch_metal3(
	const DispatchDesc *descs, uint32_t count, double *out_gpu_ms) noexcept {
	if (const Result<void> ext_res = wait_external_read_fence(); !ext_res.ok()) {
		return ext_res;
	}
	uint64_t push_bytes = 0u;
	for (uint32_t i = 0u; i < count; ++i) {
		if (descs[i].push_size > 0u) { push_bytes += align_up(descs[i].push_size, kPushAlign); }
	}
	if (!ensure_push_buffer(0u, push_bytes)) { return ErrorCode::OutOfMemory; }
	id<MTLBuffer> push_buf = push_buffers[0u];
	id<MTLCommandBuffer> cmd = [mtl3_queue commandBuffer];
	id<MTLComputeCommandEncoder> enc = (cmd != nil) ? [cmd computeCommandEncoder] : nil;
	if (enc == nil) {
		set_error("Failed to create Metal 3.2 command buffer or encoder");
		return ErrorCode::InvalidState;
	}
	cmd.label = @"BoilBatchCompute";
	enc.label = @"BoilBatchCompute";

	uint8_t *push_dst = (push_buf != nil) ? static_cast<uint8_t *>([push_buf contents]) : nullptr;
	uint64_t cursor = 0u;

	for (uint32_t i = 0u; i < count; ++i) {
		const DispatchDesc &d = descs[i];
		if (i > 0u && d.barrier_before) { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
		[enc setComputePipelineState:lookup_slot(pipelines, d.pipeline)->state];
		for (uint32_t b = 0u; b < d.buffer_count; ++b) {
			const BufferBinding &bind = d.buffers[b];
			const BufferSlot *buf = lookup_slot(buffers, bind.buffer);
			[enc setBuffer:buf->buffer offset:static_cast<NSUInteger>(bind.offset) atIndex:bind.index];
		}
		if (d.push_size > 0u) {
			std::memcpy(push_dst + cursor, d.push_bytes, d.push_size);
			[enc setBuffer:push_buf offset:static_cast<NSUInteger>(cursor) atIndex:d.push_index];
			cursor += align_up(d.push_size, kPushAlign);
		}
		[enc dispatchThreads:MTLSizeMake(d.grid_x, d.grid_y, d.grid_z)
	   threadsPerThreadgroup:MTLSizeMake(d.group_x, d.group_y, d.group_z)];
	}
	[enc endEncoding];
	[cmd commit];
	[cmd waitUntilCompleted];

	if (cmd.status != MTLCommandBufferStatusCompleted || cmd.error != nil) {
		set_nserror("Metal 3.2 GPU execution failed", cmd.error);
		return ErrorCode::InvalidState;
	}
	if (out_gpu_ms != nullptr) {
		const double dt = cmd.GPUEndTime - cmd.GPUStartTime;
		*out_gpu_ms = (dt > 0.0) ? (dt * 1000.0) : 0.0;
	}
	clear_error();
	return Result<void>::success();
}

void MetalRuntime::register_destroy_hook(DestroyHook hook) noexcept {
	if (hook == nullptr) { return; }
	std::lock_guard<std::mutex> lock(g_destroy_hook_mutex);
	for (uint32_t i = 0u; i < g_destroy_hook_count; ++i) { if (g_destroy_hooks[i] == hook) return; }
	if (g_destroy_hook_count < 4u) { g_destroy_hooks[g_destroy_hook_count++] = hook; }
}

MetalRuntime::~MetalRuntime() noexcept {
	DestroyHook hooks[4] = {}; uint32_t n = 0u;
	{
		std::lock_guard<std::mutex> lock(g_destroy_hook_mutex);
		n = g_destroy_hook_count;
		for (uint32_t i = 0u; i < n; ++i) hooks[i] = g_destroy_hooks[i];
	}
	for (uint32_t i = 0u; i < n; ++i) { hooks[i](this); }
	delete m_impl;
	m_impl = nullptr;
}

Result<MetalRuntime *> MetalRuntime::create() noexcept {
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> q3 = (dev != nil) ? [dev newCommandQueue] : nil;
		if (q3 == nil) { return ErrorCode::MetalUnavailable; }
		q3.label = @"BoilMTL3Queue";

		Impl *impl = new (std::nothrow) Impl();
		if (impl == nullptr) { return ErrorCode::OutOfMemory; }
		impl->device = dev;
		impl->mtl3_queue = q3;

		if (const char *name = [[dev name] UTF8String]) {
			std::strncpy(impl->info.name, name, sizeof(impl->info.name) - 1u);
			impl->info.name[sizeof(impl->info.name) - 1u] = '\0';
		}
		impl->info.recommended_max_working_set_bytes = static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]);
		impl->info.max_threads_per_threadgroup = static_cast<uint32_t>([dev maxThreadsPerThreadgroup].width);
		impl->info.unified_memory = ([dev hasUnifiedMemory] == YES);
		impl->info.supports_apple9 = ([dev supportsFamily:MTLGPUFamilyApple9] == YES);
#if BOIL_HAS_METAL4_SDK
		if (@available(macOS 26.0, iOS 26.0, *)) {
			impl->info.supports_metal4 = ([dev supportsFamily:MTLGPUFamilyMetal4] == YES);
		}
#endif
		impl->init_metal4();

		MetalRuntime *runtime = new (std::nothrow) MetalRuntime(impl);
		if (runtime == nullptr) {
			delete impl;
			return ErrorCode::OutOfMemory;
		}
		return runtime;
	}
}

void MetalRuntime::destroy(MetalRuntime *runtime) noexcept { delete runtime; }
DeviceInfo MetalRuntime::device_info() const noexcept { return m_impl->info; }
bool MetalRuntime::using_metal4_path() const noexcept { return m_impl->use_metal4; }
bool MetalRuntime::has_library() const noexcept { return m_impl != nullptr && m_impl->library != nil; }
const char *MetalRuntime::last_error() const noexcept { return m_impl->error_buf; }

Result<void> MetalRuntime::load_library_from_file(const char *metallib_path) noexcept {
	@autoreleasepool {
		if (metallib_path == nullptr || metallib_path[0] == '\0') {
			m_impl->set_error("load_library_from_file called with empty path");
			return ErrorCode::InvalidArgument;
		}
		if (::access(metallib_path, R_OK) != 0) {
			m_impl->set_error("Metallib file does not exist or is unreadable");
			return ErrorCode::NotFound;
		}
		NSString *ns_path = [NSString stringWithUTF8String:metallib_path];
		if (ns_path == nil) { return ErrorCode::InvalidArgument; }
		NSError *err = nil;
		id<MTLLibrary> lib = [m_impl->device newLibraryWithURL:[NSURL fileURLWithPath:ns_path] error:&err];
		if (lib == nil) {
			m_impl->set_nserror("Failed to load metallib", err);
			return ErrorCode::ShaderCompileFailed;
		}
		m_impl->library = lib;
		m_impl->clear_error();
		return Result<void>::success();
	}
}

Result<void> MetalRuntime::load_library_from_source(const char *msl_source) noexcept {
	@autoreleasepool {
		if (msl_source == nullptr || msl_source[0] == '\0') {
			m_impl->set_error("load_library_from_source called with empty source");
			return ErrorCode::InvalidArgument;
		}
		NSString *ns_src = [NSString stringWithUTF8String:msl_source];
		if (ns_src == nil) { return ErrorCode::InvalidArgument; }
		MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
		opts.languageVersion = MTLLanguageVersion3_2;

		NSError *err = nil;
		id<MTLLibrary> lib = nil;
		if (m_impl->use_metal4) {
#if BOIL_HAS_METAL4_SDK
			if (@available(macOS 26.0, iOS 26.0, *)) {
				MTL4LibraryDescriptor *desc = [[MTL4LibraryDescriptor alloc] init];
				desc.name = @"BoilSourceLibrary";
				desc.source = ns_src;
				desc.options = opts;
				lib = [m_impl->mtl4_compiler newLibraryWithDescriptor:desc error:&err];
			}
#endif
		} else {
			lib = [m_impl->device newLibraryWithSource:ns_src options:opts error:&err];
		}
		if (lib == nil) {
			m_impl->set_nserror("Failed to compile MSL source", err);
			return ErrorCode::ShaderCompileFailed;
		}
		m_impl->library = lib;
		m_impl->clear_error();
		return Result<void>::success();
	}
}

Result<PipelineHandle> MetalRuntime::create_pipeline(const char *function_name) noexcept {
	@autoreleasepool {
		if (function_name == nullptr || function_name[0] == '\0') { return ErrorCode::InvalidArgument; }
		if (m_impl->library == nil) {
			m_impl->set_error("create_pipeline called before loading a Metal library");
			return ErrorCode::InvalidState;
		}
		if (m_impl->pipelines.size() > kSlotMask) { return ErrorCode::OutOfCapacity; }
		NSString *ns_name = [NSString stringWithUTF8String:function_name];
		id<MTLFunction> fn = (ns_name != nil) ? [m_impl->library newFunctionWithName:ns_name] : nil;
		if (fn == nil) {
			m_impl->set_error("Metal kernel function not found in active library");
			return ErrorCode::NotFound;
		}
		NSError *err = nil;
		id<MTLComputePipelineState> pso = nil;
		if (m_impl->use_metal4) {
#if BOIL_HAS_METAL4_SDK
			if (@available(macOS 26.0, iOS 26.0, *)) {
				MTL4LibraryFunctionDescriptor *fdesc = [[MTL4LibraryFunctionDescriptor alloc] init];
				fdesc.library = m_impl->library;
				fdesc.name = ns_name;
				MTL4ComputePipelineDescriptor *pdesc = [[MTL4ComputePipelineDescriptor alloc] init];
				pdesc.computeFunctionDescriptor = fdesc;
				pso = [m_impl->mtl4_compiler newComputePipelineStateWithDescriptor:pdesc
															   compilerTaskOptions:nil
																			 error:&err];
			}
#endif
		} else {
			pso = [m_impl->device newComputePipelineStateWithFunction:fn error:&err];
		}
		if (pso == nil) {
			m_impl->set_nserror("Failed to create compute pipeline state", err);
			return ErrorCode::ShaderCompileFailed;
		}
		const uint32_t idx = static_cast<uint32_t>(m_impl->pipelines.size());
		m_impl->pipelines.push_back(PipelineSlot{pso, static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]), 1u, true});
		m_impl->clear_error();
		return PipelineHandle{pack_handle(idx, 1u)};
	}
}

Result<BufferHandle> MetalRuntime::create_shared_buffer(uint64_t bytes) noexcept {
	@autoreleasepool {
		if (bytes == 0u) { return ErrorCode::InvalidArgument; }
		if (bytes > [m_impl->device maxBufferLength]) { return ErrorCode::OutOfCapacity; }
		id<MTLBuffer> buf = [m_impl->device newBufferWithLength:static_cast<NSUInteger>(bytes)
														options:MTLResourceStorageModeShared];
		if (buf == nil) { return ErrorCode::OutOfMemory; }

		uint32_t idx = 0u;
		if (!m_impl->free_buffers.empty()) {
			idx = m_impl->free_buffers.back();
			m_impl->free_buffers.pop_back();
		} else {
			if (m_impl->buffers.size() > kSlotMask) { return ErrorCode::OutOfCapacity; }
			idx = static_cast<uint32_t>(m_impl->buffers.size());
			m_impl->buffers.emplace_back();
		}
		BufferSlot &slot = m_impl->buffers[idx];
		slot.buffer = buf;
		slot.contents = [buf contents];
		slot.size = bytes;
		slot.allocation_id = ++m_impl->next_allocation_id;
		slot.last_gpu_sync_value = 0u;
		slot.externally_exported = false;
		slot.alive = true;
		m_impl->set_residency(buf, true);
		m_impl->clear_error();
		return BufferHandle{pack_handle(idx, slot.generation)};
	}
}

void MetalRuntime::destroy_buffer(BufferHandle handle) noexcept {
	@autoreleasepool {
		BufferSlot *slot = lookup_slot(m_impl->buffers, handle);
		if (slot == nullptr) { return; }
		(void)m_impl->wait_pending_async_impl(false);
		wait_if_buffer_externally_read(handle);
		m_impl->set_residency(slot->buffer, false);
		slot->buffer = nil;
		slot->contents = nullptr;
		slot->size = 0u;
		slot->allocation_id = 0u;
		slot->last_gpu_sync_value = 0u;
		slot->externally_exported = false;
		slot->alive = false;
		slot->generation = next_gen(slot->generation);
		m_impl->free_buffers.push_back(handle_slot(handle.id));
	}
}

void *MetalRuntime::buffer_contents(BufferHandle handle) noexcept {
	BufferSlot *slot = lookup_slot(m_impl->buffers, handle);
	if (slot == nullptr) { return nullptr; }
	if (slot->last_gpu_sync_value != 0u && m_impl->pending_async_value.load(std::memory_order_acquire) != 0u) {
		@autoreleasepool { (void)m_impl->wait_pending_async_impl(false); }
	}
	wait_if_buffer_externally_read(handle);
	return slot->contents;
}

const void *MetalRuntime::buffer_contents(BufferHandle handle) const noexcept {
	const BufferSlot *slot = lookup_slot(m_impl->buffers, handle);
	if (slot == nullptr) { return nullptr; }
	if (slot->last_gpu_sync_value != 0u && m_impl->pending_async_value.load(std::memory_order_acquire) != 0u) {
		@autoreleasepool { (void)m_impl->wait_pending_async_impl(false); }
	}
	return slot->contents;
}

uint64_t MetalRuntime::buffer_size(BufferHandle handle) const noexcept {
	const BufferSlot *slot = lookup_slot(m_impl->buffers, handle);
	return (slot != nullptr) ? slot->size : 0u;
}

void MetalRuntime::begin_deferred_batch() noexcept {
	if (!m_impl->deferred_active) { m_impl->clear_deferred(); }
	m_impl->deferred_active = true;
}

bool MetalRuntime::is_deferred_batch_active() const noexcept {
	return m_impl->deferred_active;
}

Result<void> MetalRuntime::flush_deferred_batch(double *out_gpu_ms) noexcept {
	@autoreleasepool {
		m_impl->deferred_active = false;
		if (out_gpu_ms != nullptr) { *out_gpu_ms = 0.0; }
		const uint32_t count = static_cast<uint32_t>(m_impl->deferred_descs.size());
		if (count == 0u) {
			m_impl->clear_deferred();
			m_impl->clear_error();
			return Result<void>::success();
		}
		for (uint32_t i = 0u; i < count; ++i) {
			DispatchDesc &d = m_impl->deferred_descs[i];
			d.buffers = (d.buffer_count > 0u) ? (m_impl->deferred_bindings.data() + m_impl->deferred_bind_offsets[i]) : nullptr;
			d.push_bytes = (d.push_size > 0u) ? (m_impl->deferred_push_bytes.data() + m_impl->deferred_push_offsets[i]) : nullptr;
		}
		uint64_t push_bytes = 0u;
		Result<void> res = m_impl->validate_batch(m_impl->deferred_descs.data(), count, push_bytes);
		if (res) {
			if (m_impl->use_metal4) {
				const Result<uint64_t> dr = m_impl->dispatch_metal4(m_impl->deferred_descs.data(), count, false, out_gpu_ms);
				res = dr.ok() ? Result<void>::success() : Result<void>(dr.error());
			} else {
				res = m_impl->dispatch_metal3(m_impl->deferred_descs.data(), count, out_gpu_ms);
			}
		}
		m_impl->clear_deferred();
		return res;
	}
}

Result<void> MetalRuntime::dispatch_batch_sync(
	const DispatchDesc *descs, uint32_t count, double *out_gpu_ms) noexcept {
	@autoreleasepool {
		if (out_gpu_ms != nullptr) { *out_gpu_ms = 0.0; }
		uint64_t push_bytes = 0u;
		const Result<void> valid = m_impl->validate_batch(descs, count, push_bytes);
		if (!valid) { return valid; }
		if (count == 0u) {
			m_impl->clear_error();
			return Result<void>::success();
		}
		if (m_impl->deferred_active) {
			const size_t base_desc = m_impl->deferred_descs.size();
			bool overlaps_prior = false;
			if (base_desc > 0u) {
				// Any pass from pass 0 up to the first intra-batch barrier can race prior queued passes.
				for (uint32_t k = 0u; k < count && !overlaps_prior; ++k) {
					if (k > 0u && descs[k].barrier_before) { break; }
					for (uint32_t b = 0u; b < descs[k].buffer_count; ++b) {
						if (m_impl->deferred_uses_buffer(descs[k].buffers[b].buffer.id)) {
							overlaps_prior = true;
							break;
						}
					}
				}
			}
			for (uint32_t i = 0u; i < count; ++i) {
				DispatchDesc copy = descs[i];
				if (i == 0u && base_desc > 0u) { copy.barrier_before = overlaps_prior; }
				const uint32_t b_off = static_cast<uint32_t>(m_impl->deferred_bindings.size());
				if (copy.buffer_count > 0u) {
					m_impl->deferred_bindings.insert(m_impl->deferred_bindings.end(), copy.buffers, copy.buffers + copy.buffer_count);
					for (uint32_t b = 0u; b < copy.buffer_count; ++b) {
						m_impl->deferred_record_buffer(copy.buffers[b].buffer.id);
					}
				}
				const uint32_t p_off = static_cast<uint32_t>(m_impl->deferred_push_bytes.size());
				if (copy.push_size > 0u) {
					const auto *src = static_cast<const uint8_t *>(copy.push_bytes);
					m_impl->deferred_push_bytes.insert(m_impl->deferred_push_bytes.end(), src, src + copy.push_size);
				}
				copy.buffers = nullptr;
				copy.push_bytes = nullptr;
				m_impl->deferred_bind_offsets.push_back(b_off);
				m_impl->deferred_push_offsets.push_back(p_off);
				m_impl->deferred_descs.push_back(copy);
			}
			m_impl->clear_error();
			return Result<void>::success();
		}
		if (m_impl->use_metal4) {
			const Result<uint64_t> dr = m_impl->dispatch_metal4(descs, count, false, out_gpu_ms);
			return dr.ok() ? Result<void>::success() : Result<void>(dr.error());
		}
		return m_impl->dispatch_metal3(descs, count, out_gpu_ms);
	}
}

} // namespace boil::gpu

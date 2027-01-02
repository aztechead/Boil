// Boil Physics Engine — Layer 1 Hermetic Metal Compute Runtime Interface
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <cstdint>

namespace boil::gpu {

/// Maximum buffer binding slot index supported per compute dispatch (slots 0..30).
inline constexpr uint32_t kMaxBufferBindings = 31u;

/// Immutable capability snapshot for the selected Apple Silicon GPU device.
struct DeviceInfo {
	char name[128] = {};
	uint64_t recommended_max_working_set_bytes = 0u;
	uint32_t max_threads_per_threadgroup = 0u;
	bool unified_memory = false;
	bool supports_metal4 = false;
	bool supports_apple9 = false;
};

/// Opaque handle to a zero-copy unified-memory shared GPU buffer.
struct BufferHandle {
	uint32_t id = 0u;

	[[nodiscard]] constexpr bool is_valid() const noexcept { return id != 0u; }
	[[nodiscard]] explicit constexpr operator bool() const noexcept { return is_valid(); }
	[[nodiscard]] constexpr bool operator==(const BufferHandle &) const noexcept = default;
};

/// Opaque handle to a compiled Metal compute pipeline state.
struct PipelineHandle {
	uint32_t id = 0u;

	[[nodiscard]] constexpr bool is_valid() const noexcept { return id != 0u; }
	[[nodiscard]] explicit constexpr operator bool() const noexcept { return is_valid(); }
	[[nodiscard]] constexpr bool operator==(const PipelineHandle &) const noexcept = default;
};

/// Buffer slot binding for a compute dispatch.
struct BufferBinding {
	uint32_t index = 0u;
	BufferHandle buffer{};
	uint64_t offset = 0u;
};

/// Description of one compute dispatch within a batched command submission.
/// grid_x/y/z specify total thread counts (non-uniform grids supported on Apple Silicon).
struct DispatchDesc {
	PipelineHandle pipeline{};
	uint32_t grid_x = 1u;
	uint32_t grid_y = 1u;
	uint32_t grid_z = 1u;
	uint32_t group_x = 1u;
	uint32_t group_y = 1u;
	uint32_t group_z = 1u;
	const BufferBinding *buffers = nullptr;
	uint32_t buffer_count = 0u;
	const void *push_bytes = nullptr;
	uint32_t push_size = 0u;
	uint32_t push_index = 0u;
	bool barrier_before = true;
};

/// Hermetic C++20 facade over native Apple Silicon Metal 4 / Metal 3.2 compute.
/// Zero Objective-C or Metal framework types leak through this header.
class BOIL_EXPORT MetalRuntime {
public:
	MetalRuntime(const MetalRuntime &) = delete;
	MetalRuntime &operator=(const MetalRuntime &) = delete;
	MetalRuntime(MetalRuntime &&) = delete;
	MetalRuntime &operator=(MetalRuntime &&) = delete;

	/// Creates and initializes a MetalRuntime targeting the system default Apple Silicon GPU.
	[[nodiscard]] static Result<MetalRuntime *> create() noexcept;

	/// Releases all GPU resources and destroys the runtime instance.
	static void destroy(MetalRuntime *runtime) noexcept;

	/// Registers a process-wide callback invoked immediately before any MetalRuntime is destroyed.
	using DestroyHook = void (*)(MetalRuntime *) noexcept;
	static void register_destroy_hook(DestroyHook hook) noexcept;

	/// Returns cached device capabilities for the active GPU.
	[[nodiscard]] DeviceInfo device_info() const noexcept;

	/// Returns true when command submission executes via the native Metal 4 encoder path.
	[[nodiscard]] bool using_metal4_path() const noexcept;

	/// Returns true when a compiled Metal shader library is currently loaded.
	[[nodiscard]] bool has_library() const noexcept;

	/// Returns the most recent runtime diagnostic message (empty string if none).
	[[nodiscard]] const char *last_error() const noexcept;

	/// Loads a precompiled .metallib archive from disk as the active shader library.
	[[nodiscard]] Result<void> load_library_from_file(const char *metallib_path) noexcept;

	/// Compiles Metal Shading Language source at runtime into the active shader library.
	[[nodiscard]] Result<void> load_library_from_source(const char *msl_source) noexcept;

	/// Creates a compute pipeline state from a kernel function in the active shader library.
	[[nodiscard]] Result<PipelineHandle> create_pipeline(const char *function_name) noexcept;

	/// Allocates a zero-copy unified-memory (MTLStorageModeShared) buffer.
	[[nodiscard]] Result<BufferHandle> create_shared_buffer(uint64_t bytes) noexcept;

	/// Destroys a previously allocated shared buffer and invalidates its handle.
	void destroy_buffer(BufferHandle handle) noexcept;

	/// Returns the CPU-mapped zero-copy pointer for a shared buffer, or nullptr if invalid.
	[[nodiscard]] void *buffer_contents(BufferHandle handle) noexcept;

	/// Returns the const CPU-mapped zero-copy pointer for a shared buffer, or nullptr if invalid.
	[[nodiscard]] const void *buffer_contents(BufferHandle handle) const noexcept;

	/// Returns the allocated byte length of a shared buffer, or 0 if invalid.
	[[nodiscard]] uint64_t buffer_size(BufferHandle handle) const noexcept;

	/// Begins a deferred GPU batch scope so multiple disjoint L5 domains encode into a single
	/// Metal 4 command buffer / encoder (concurrent execution across independent domains, 1 wait).
	void begin_deferred_batch() noexcept;

	/// Submits and waits for all dispatches accumulated since begin_deferred_batch().
	/// Returns total GPU execution time in milliseconds (via out_gpu_ms if non-null).
	[[nodiscard]] Result<void> flush_deferred_batch(double *out_gpu_ms = nullptr) noexcept;

	/// Submits all dispatches accumulated since begin_deferred_batch() asynchronously on the
	/// native Metal 4 queue without blocking the CPU. Signals the internal MTLSharedEvent with
	/// the returned monotonic sync value. Falls back synchronously on Metal 3 or empty batches.
	[[nodiscard]] Result<uint64_t> flush_deferred_batch_async() noexcept;

	/// Waits for both Boil's own pending asynchronous GPU commit (propagating recorded async GPU
	/// errors) and any newer registered external consumer read fence before returning control to the
	/// CPU. Buffer `externally_exported` flags stay set for persistent renderer buffer caches until
	/// buffer destruction/recreation.
	[[nodiscard]] Result<void> wait_pending_async() noexcept;

	/// Waits ONLY for Boil's own pending asynchronous GPU commit, never CPU-blocking on
	/// an external consumer read fence (used at step start so GPU waitForEvent overlaps CPU).
	[[nodiscard]] Result<void> wait_pending_async_only() noexcept;

	/// If `handle` was exported to an external GPU consumer via retain_native_buffer(),
	/// CPU-waits on any registered external read fence. Its exported flag remains set for
	/// persistent renderer buffer caches until buffer destruction/recreation.
	void wait_if_buffer_externally_read(BufferHandle handle) noexcept;

	/// Diagnostic counters for GPU-side [MTL4CommandQueue waitForEvent:] submissions.
	[[nodiscard]] uint64_t external_read_gpu_wait_count() const noexcept;
	[[nodiscard]] uint64_t external_read_gpu_waited_value() const noexcept;

	[[nodiscard]] bool is_deferred_batch_active() const noexcept;

	/// Returns the unretained native MTLDevice pointer (void * for header hermeticity), or nullptr.
	[[nodiscard]] void *native_device_unretained() const noexcept;

	/// Returns the unretained native MTLSharedEvent signaled on every GPU commit, or nullptr.
	[[nodiscard]] void *native_sync_event_unretained() const noexcept;

	/// Returns the highest monotonic MTLSharedEvent value submitted on this runtime's queue.
	[[nodiscard]] uint64_t last_signaled_sync_value() const noexcept;

	/// Returns true when an asynchronous GPU submission has not yet been waited on by the CPU.
	[[nodiscard]] bool has_pending_async() const noexcept;

	/// Retains (+1 CF ownership) the native MTLBuffer backing handle and reports its GPU metadata.
	/// Caller owns the returned object and must release it via takeRetainedValue() or release_native_object().
	[[nodiscard]] void *retain_native_buffer(
		BufferHandle h,
		uint64_t *out_gpu_address,
		uint64_t *out_byte_length,
		uint64_t *out_allocation_id) const noexcept;

	/// Releases a CF-retained native object returned by retain_native_buffer().
	static void release_native_object(void *cf_obj) noexcept;

	/// Registers a reverse consumer->producer MTLSharedEvent fence (unretained) that this runtime
	/// waits on before mutating or destroying shared buffers on the GPU or CPU.
	void set_external_read_fence(void *mtl_shared_event_unretained, uint64_t value) noexcept;

	/// Encodes all dispatches into a single command buffer / compute encoder with explicit
	/// memory barriers between consecutive dispatches, commits, and waits for completion.
	/// If out_gpu_ms is non-null, writes measured GPU execution duration in milliseconds.
	[[nodiscard]] Result<void> dispatch_batch_sync(
		const DispatchDesc *descs,
		uint32_t count,
		double *out_gpu_ms = nullptr) noexcept;

private:
	struct Impl;

	explicit MetalRuntime(Impl *impl) noexcept : m_impl(impl) {}
	~MetalRuntime() noexcept;

	Impl *m_impl = nullptr;
};

} // namespace boil::gpu

// Boil Physics Engine — Layer 0 Aligned Allocation & Frame Bump Arena
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/platform.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>

namespace boil::core {

/// Rounds `value` up to a multiple of `align` (which must be a power of two).
[[nodiscard]] constexpr std::size_t align_up(std::size_t value, std::size_t align) noexcept {
	return (value + (align - 1u)) & ~(align - 1u);
}

/// Allocates `bytes` aligned to `align` (power of two; supports 16B SIMD and 128B cache lines).
/// Returns nullptr on invalid alignment, zero size, or allocation failure.
[[nodiscard]] void *aligned_alloc_bytes(std::size_t bytes, std::size_t align = BOIL_SIMD_ALIGN) noexcept;

/// Frees memory returned by `aligned_alloc_bytes`. Safe to call with nullptr.
void aligned_free_bytes(void *ptr) noexcept;

/// Linear bump allocator backed by a single aligned block with linked overflow fallback.
/// Non-copyable, move-only, zero exceptions.
class FrameArena {
public:
	struct Mark {
		std::size_t offset = 0u;
		std::size_t overflow_count = 0u;
	};

	explicit FrameArena(std::size_t capacity_bytes, std::size_t base_align = BOIL_CACHE_LINE_SIZE) noexcept;
	~FrameArena() noexcept;

	FrameArena(const FrameArena &) = delete;
	FrameArena &operator=(const FrameArena &) = delete;
	FrameArena(FrameArena &&other) noexcept;
	FrameArena &operator=(FrameArena &&other) noexcept;

	/// Allocates `bytes` aligned to `align` (power of two). Spills to overflow if primary is full.
	/// Returns nullptr on invalid alignment, zero bytes, or out-of-memory.
	[[nodiscard]] void *allocate(std::size_t bytes, std::size_t align = BOIL_SIMD_ALIGN) noexcept;

	/// Allocates a contiguous array of `count` elements of trivially destructible type `T`.
	/// Non-trivially default-constructible types are default-constructed in place.
	template <typename T>
	[[nodiscard]] std::span<T> allocate_array(
		std::size_t count,
		std::size_t align = (alignof(T) > BOIL_SIMD_ALIGN ? alignof(T) : BOIL_SIMD_ALIGN)) noexcept {
		static_assert(std::is_trivially_destructible_v<T>, "FrameArena::allocate_array requires trivially destructible T");
		if (count == 0u) return {};
		if (count > (std::numeric_limits<std::size_t>::max() / sizeof(T))) return {};

		void *raw = allocate(count * sizeof(T), align);
		if (raw == nullptr) return {};

		T *typed = static_cast<T *>(raw);
		if constexpr (!std::is_trivially_default_constructible_v<T>) {
			for (std::size_t i = 0u; i < count; ++i) {
				std::construct_at(typed + i);
			}
		}
		return std::span<T>{typed, count};
	}

	[[nodiscard]] Mark save_mark() const noexcept;
	void restore_mark(Mark mark) noexcept;
	void reset() noexcept;
	void reset_peak() noexcept { m_peak_bytes = bytes_used(); }

	[[nodiscard]] std::size_t bytes_used() const noexcept { return m_offset + m_overflow_bytes; }
	[[nodiscard]] std::size_t primary_bytes_used() const noexcept { return m_offset; }
	[[nodiscard]] std::size_t capacity() const noexcept { return m_capacity; }
	[[nodiscard]] std::size_t peak_bytes() const noexcept { return m_peak_bytes; }
	[[nodiscard]] std::size_t overflow_count() const noexcept { return m_overflow_count; }
	[[nodiscard]] std::size_t overflow_bytes() const noexcept { return m_overflow_bytes; }
	[[nodiscard]] std::size_t base_alignment() const noexcept { return m_base_align; }
	[[nodiscard]] bool valid() const noexcept { return m_buffer != nullptr || m_capacity == 0u; }

private:
	struct OverflowBlock {
		OverflowBlock *prev = nullptr;
		void *data = nullptr;
		std::size_t bytes = 0u;
	};

	void free_overflow_down_to(std::size_t target_count) noexcept;
	void destroy() noexcept;
	void update_peak() noexcept;

	std::byte *m_buffer = nullptr;
	std::size_t m_capacity = 0u;
	std::size_t m_base_align = BOIL_CACHE_LINE_SIZE;
	std::size_t m_offset = 0u;
	OverflowBlock *m_overflow_head = nullptr;
	std::size_t m_overflow_count = 0u;
	std::size_t m_overflow_bytes = 0u;
	std::size_t m_peak_bytes = 0u;
};

} // namespace boil::core

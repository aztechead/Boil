// Boil Physics Engine — Layer 0 Aligned Allocation & Frame Bump Arena Implementation
// SPDX-License-Identifier: MIT

#include "L0_core/arena.hpp"

#include <cstdlib>
#include <utility>

namespace boil::core {

void *aligned_alloc_bytes(std::size_t bytes, std::size_t align) noexcept {
	if (bytes == 0u || align == 0u || !std::has_single_bit(align)) {
		return nullptr;
	}

	const std::size_t effective_align = align < sizeof(void *) ? sizeof(void *) : align;
	void *ptr = nullptr;
	if (posix_memalign(&ptr, effective_align, bytes) != 0) {
		return nullptr;
	}
	return ptr;
}

void aligned_free_bytes(void *ptr) noexcept {
	std::free(ptr);
}

FrameArena::FrameArena(std::size_t capacity_bytes, std::size_t base_align) noexcept
	: m_base_align((base_align > 0u && std::has_single_bit(base_align)) ? base_align : BOIL_CACHE_LINE_SIZE) {
	if (capacity_bytes == 0u) {
		return;
	}
	void *mem = aligned_alloc_bytes(capacity_bytes, m_base_align);
	if (mem != nullptr) {
		m_buffer = static_cast<std::byte *>(mem);
		m_capacity = capacity_bytes;
	}
}

FrameArena::~FrameArena() noexcept {
	destroy();
}

FrameArena::FrameArena(FrameArena &&other) noexcept
	: m_buffer(std::exchange(other.m_buffer, nullptr)),
	  m_capacity(std::exchange(other.m_capacity, 0u)),
	  m_base_align(other.m_base_align),
	  m_offset(std::exchange(other.m_offset, 0u)),
	  m_overflow_head(std::exchange(other.m_overflow_head, nullptr)),
	  m_overflow_count(std::exchange(other.m_overflow_count, 0u)),
	  m_overflow_bytes(std::exchange(other.m_overflow_bytes, 0u)),
	  m_peak_bytes(std::exchange(other.m_peak_bytes, 0u)) {}

FrameArena &FrameArena::operator=(FrameArena &&other) noexcept {
	if (this != &other) {
		destroy();
		m_buffer = std::exchange(other.m_buffer, nullptr);
		m_capacity = std::exchange(other.m_capacity, 0u);
		m_base_align = other.m_base_align;
		m_offset = std::exchange(other.m_offset, 0u);
		m_overflow_head = std::exchange(other.m_overflow_head, nullptr);
		m_overflow_count = std::exchange(other.m_overflow_count, 0u);
		m_overflow_bytes = std::exchange(other.m_overflow_bytes, 0u);
		m_peak_bytes = std::exchange(other.m_peak_bytes, 0u);
	}
	return *this;
}

void *FrameArena::allocate(std::size_t bytes, std::size_t align) noexcept {
	if (bytes == 0u || align == 0u || !std::has_single_bit(align)) {
		return nullptr;
	}

	if (m_buffer != nullptr) {
		const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(m_buffer);
		const std::uintptr_t curr_addr = base_addr + m_offset;
		const std::uintptr_t mask = static_cast<std::uintptr_t>(align - 1u);
		const std::uintptr_t aligned_addr = (curr_addr + mask) & ~mask;

		if (aligned_addr >= curr_addr) {
			const std::size_t aligned_offset = static_cast<std::size_t>(aligned_addr - base_addr);
			if (aligned_offset <= m_capacity && bytes <= m_capacity - aligned_offset) {
				m_offset = aligned_offset + bytes;
				update_peak();
				return m_buffer + aligned_offset;
			}
		}
	}

	void *data = aligned_alloc_bytes(bytes, align);
	if (data == nullptr) {
		return nullptr;
	}

	auto *node = static_cast<OverflowBlock *>(std::malloc(sizeof(OverflowBlock)));
	if (node == nullptr) {
		aligned_free_bytes(data);
		return nullptr;
	}

	node->prev = m_overflow_head;
	node->data = data;
	node->bytes = bytes;
	m_overflow_head = node;
	++m_overflow_count;
	m_overflow_bytes += bytes;
	update_peak();
	return data;
}

FrameArena::Mark FrameArena::save_mark() const noexcept {
	return Mark{m_offset, m_overflow_count};
}

void FrameArena::restore_mark(Mark mark) noexcept {
	if (mark.offset > m_offset || mark.overflow_count > m_overflow_count) {
		return;
	}
	free_overflow_down_to(mark.overflow_count);
	m_offset = mark.offset;
}

void FrameArena::reset() noexcept {
	free_overflow_down_to(0u);
	m_offset = 0u;
}

void FrameArena::free_overflow_down_to(std::size_t target_count) noexcept {
	while (m_overflow_count > target_count && m_overflow_head != nullptr) {
		OverflowBlock *node = m_overflow_head;
		m_overflow_head = node->prev;
		m_overflow_bytes -= node->bytes;
		--m_overflow_count;
		aligned_free_bytes(node->data);
		std::free(node);
	}
}

void FrameArena::destroy() noexcept {
	free_overflow_down_to(0u);
	aligned_free_bytes(m_buffer);
	m_buffer = nullptr;
	m_capacity = 0u;
	m_offset = 0u;
}

void FrameArena::update_peak() noexcept {
	const std::size_t used = bytes_used();
	if (used > m_peak_bytes) {
		m_peak_bytes = used;
	}
}

} // namespace boil::core

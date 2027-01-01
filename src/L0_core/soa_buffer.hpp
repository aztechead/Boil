// Boil Physics Engine — Layer 0 Aligned Dynamic Buffer (SoA-Ready)
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/arena.hpp"

#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <bit>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

namespace boil::core {

/// Cache-line or SIMD-aligned dynamic contiguous array with zero-exception growth.
template <typename T, std::size_t Align = BOIL_SIMD_ALIGN>
class AlignedBuffer {
	static_assert(Align > 0u && std::has_single_bit(Align), "Align must be a positive power of two");

public:
	static constexpr std::size_t kAlignment = Align >= alignof(T) ? Align : alignof(T);

	constexpr AlignedBuffer() noexcept = default;
	~AlignedBuffer() noexcept { release(); }

	AlignedBuffer(const AlignedBuffer &) = delete;
	AlignedBuffer &operator=(const AlignedBuffer &) = delete;

	AlignedBuffer(AlignedBuffer &&other) noexcept
		: m_data(std::exchange(other.m_data, nullptr)),
		  m_size(std::exchange(other.m_size, 0u)),
		  m_capacity(std::exchange(other.m_capacity, 0u)) {}

	AlignedBuffer &operator=(AlignedBuffer &&other) noexcept {
		if (this != &other) {
			release();
			m_data = std::exchange(other.m_data, nullptr);
			m_size = std::exchange(other.m_size, 0u);
			m_capacity = std::exchange(other.m_capacity, 0u);
		}
		return *this;
	}

	[[nodiscard]] static constexpr std::size_t max_size() noexcept {
		return std::numeric_limits<std::size_t>::max() / sizeof(T);
	}

	[[nodiscard]] ErrorCode try_reserve(std::size_t new_capacity) noexcept {
		if (new_capacity <= m_capacity) {
			return ErrorCode::Ok;
		}
		if (new_capacity > max_size()) {
			return ErrorCode::OutOfCapacity;
		}

		T *new_data = allocate_storage(new_capacity);
		if (new_data == nullptr) {
			return ErrorCode::OutOfMemory;
		}

		relocate_into(new_data);
		aligned_free_bytes(m_data);
		m_data = new_data;
		m_capacity = new_capacity;
		return ErrorCode::Ok;
	}

	[[nodiscard]] bool reserve(std::size_t new_capacity) noexcept {
		return try_reserve(new_capacity) == ErrorCode::Ok;
	}

	[[nodiscard]] ErrorCode try_resize(std::size_t new_size) noexcept {
		if (new_size < m_size) {
			destroy_range(new_size, m_size);
			m_size = new_size;
			return ErrorCode::Ok;
		}
		if (new_size == m_size) {
			return ErrorCode::Ok;
		}
		if (const ErrorCode err = try_reserve(new_size); err != ErrorCode::Ok) {
			return err;
		}
		for (std::size_t i = m_size; i < new_size; ++i) {
			std::construct_at(m_data + i);
		}
		m_size = new_size;
		return ErrorCode::Ok;
	}

	[[nodiscard]] ErrorCode try_resize(std::size_t new_size, const T &value) noexcept {
		if (new_size < m_size) {
			destroy_range(new_size, m_size);
			m_size = new_size;
			return ErrorCode::Ok;
		}
		if (new_size == m_size) {
			return ErrorCode::Ok;
		}
		if (new_size > m_capacity) {
			if (new_size > max_size()) {
				return ErrorCode::OutOfCapacity;
			}
			T *new_data = allocate_storage(new_size);
			if (new_data == nullptr) {
				return ErrorCode::OutOfMemory;
			}
			for (std::size_t i = m_size; i < new_size; ++i) {
				std::construct_at(new_data + i, value);
			}
			relocate_into(new_data);
			aligned_free_bytes(m_data);
			m_data = new_data;
			m_capacity = new_size;
			m_size = new_size;
			return ErrorCode::Ok;
		}
		for (std::size_t i = m_size; i < new_size; ++i) {
			std::construct_at(m_data + i, value);
		}
		m_size = new_size;
		return ErrorCode::Ok;
	}

	[[nodiscard]] bool resize(std::size_t new_size) noexcept {
		return try_resize(new_size) == ErrorCode::Ok;
	}

	[[nodiscard]] bool resize(std::size_t new_size, const T &value) noexcept {
		return try_resize(new_size, value) == ErrorCode::Ok;
	}

	/// Resizes storage for trivially copyable types without default-constructing new elements.
	/// Callers MUST overwrite all elements in [old_size, new_size) before reading them.
	[[nodiscard]] ErrorCode try_resize_uninitialized(std::size_t new_size) noexcept {
		static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
		if (new_size > m_capacity) {
			if (const ErrorCode err = try_reserve(new_size); err != ErrorCode::Ok) {
				return err;
			}
		}
		m_size = new_size;
		return ErrorCode::Ok;
	}

	[[nodiscard]] ErrorCode try_push_back(const T &value) noexcept {
		return try_emplace_back(value);
	}

	[[nodiscard]] ErrorCode try_push_back(T &&value) noexcept {
		return try_emplace_back(std::move(value));
	}

	template <typename... Args>
	[[nodiscard]] ErrorCode try_emplace_back(Args &&...args) noexcept {
		if (m_size == m_capacity) {
			const std::size_t next_cap = next_growth_capacity();
			if (next_cap == m_capacity) {
				return ErrorCode::OutOfCapacity;
			}
			T *new_data = allocate_storage(next_cap);
			if (new_data == nullptr) {
				return ErrorCode::OutOfMemory;
			}
			// Construct the new element before relocating/freeing old storage to remain safe if args alias elements.
			std::construct_at(new_data + m_size, std::forward<Args>(args)...);
			relocate_into(new_data);
			aligned_free_bytes(m_data);
			m_data = new_data;
			m_capacity = next_cap;
			++m_size;
			return ErrorCode::Ok;
		}
		std::construct_at(m_data + m_size, std::forward<Args>(args)...);
		++m_size;
		return ErrorCode::Ok;
	}

	[[nodiscard]] bool push_back(const T &value) noexcept {
		return try_push_back(value) == ErrorCode::Ok;
	}

	[[nodiscard]] bool push_back(T &&value) noexcept {
		return try_push_back(std::move(value)) == ErrorCode::Ok;
	}

	template <typename... Args>
	[[nodiscard]] bool emplace_back(Args &&...args) noexcept {
		return try_emplace_back(std::forward<Args>(args)...) == ErrorCode::Ok;
	}

	void pop_back() noexcept {
		if (m_size == 0u) return;
		--m_size;
		if constexpr (!std::is_trivially_destructible_v<T>) {
			std::destroy_at(m_data + m_size);
		}
	}

	void clear() noexcept {
		destroy_range(0u, m_size);
		m_size = 0u;
	}

	void release() noexcept {
		destroy_range(0u, m_size);
		aligned_free_bytes(m_data);
		m_data = nullptr;
		m_size = 0u;
		m_capacity = 0u;
	}

	[[nodiscard]] std::span<T> span() noexcept { return std::span<T>{m_data, m_size}; }
	[[nodiscard]] std::span<const T> span() const noexcept { return std::span<const T>{m_data, m_size}; }

	[[nodiscard]] T *data() noexcept { return m_data; }
	[[nodiscard]] const T *data() const noexcept { return m_data; }
	[[nodiscard]] std::size_t size() const noexcept { return m_size; }
	[[nodiscard]] std::size_t capacity() const noexcept { return m_capacity; }
	[[nodiscard]] bool empty() const noexcept { return m_size == 0u; }

	[[nodiscard]] T *begin() noexcept { return m_data; }
	[[nodiscard]] const T *begin() const noexcept { return m_data; }
	[[nodiscard]] T *end() noexcept { return m_data + m_size; }
	[[nodiscard]] const T *end() const noexcept { return m_data + m_size; }

	[[nodiscard]] T &operator[](std::size_t index) noexcept { return m_data[index]; }
	[[nodiscard]] const T &operator[](std::size_t index) const noexcept { return m_data[index]; }

	[[nodiscard]] T &front() noexcept { return m_data[0u]; }
	[[nodiscard]] const T &front() const noexcept { return m_data[0u]; }
	[[nodiscard]] T &back() noexcept { return m_data[m_size - 1u]; }
	[[nodiscard]] const T &back() const noexcept { return m_data[m_size - 1u]; }

private:
	[[nodiscard]] std::size_t next_growth_capacity() const noexcept {
		if (m_capacity == 0u) {
			return max_size() >= 8u ? 8u : max_size();
		}
		if (m_capacity <= max_size() / 2u) {
			return m_capacity * 2u;
		}
		return max_size();
	}

	[[nodiscard]] static T *allocate_storage(std::size_t count) noexcept {
		return static_cast<T *>(aligned_alloc_bytes(count * sizeof(T), kAlignment));
	}

	void relocate_into(T *dst) noexcept {
		if (m_size == 0u) return;
		if constexpr (std::is_trivially_copyable_v<T>) {
			std::memcpy(dst, m_data, m_size * sizeof(T));
		} else {
			for (std::size_t i = 0u; i < m_size; ++i) {
				std::construct_at(dst + i, std::move(m_data[i]));
				if constexpr (!std::is_trivially_destructible_v<T>) {
					std::destroy_at(m_data + i);
				}
			}
		}
	}

	void destroy_range(std::size_t from, std::size_t to) noexcept {
		if constexpr (!std::is_trivially_destructible_v<T>) {
			for (std::size_t i = from; i < to; ++i) {
				std::destroy_at(m_data + i);
			}
		} else {
			(void)from;
			(void)to;
		}
	}

	T *m_data = nullptr;
	std::size_t m_size = 0u;
	std::size_t m_capacity = 0u;
};

} // namespace boil::core

// Boil Physics Engine — Layer 0 Generational Sparse-Dense SlotMap
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

namespace boil::core {

template <typename H>
concept SlotHandleConcept = requires(H h, uint32_t idx, uint32_t gen) {
	{ h.index } -> std::convertible_to<uint32_t>;
	{ h.generation } -> std::convertible_to<uint32_t>;
	{ h.is_valid() } -> std::convertible_to<bool>;
	{ H::make(idx, gen) } -> std::same_as<H>;
};

/// O(1) generational SlotMap storing values densely in contiguous memory with swap-remove erase.
/// Generation 0 is reserved for null/default handles so zero-initialized handles never alias live slots.
template <SlotHandleConcept HandleT, typename T>
class SlotMap {
public:
	constexpr SlotMap() noexcept = default;

	[[nodiscard]] ErrorCode try_reserve(std::size_t capacity) noexcept {
		if (capacity > kInvalidIndex) {
			return ErrorCode::OutOfCapacity;
		}
		if (const ErrorCode err = m_slots.try_reserve(capacity); err != ErrorCode::Ok) {
			return err;
		}
		if (const ErrorCode err = m_dense_values.try_reserve(capacity); err != ErrorCode::Ok) {
			return err;
		}
		return m_dense_to_slot.try_reserve(capacity);
	}

	[[nodiscard]] Result<HandleT> insert(const T &value) noexcept {
		return emplace(value);
	}

	[[nodiscard]] Result<HandleT> insert(T &&value) noexcept {
		return emplace(std::move(value));
	}

	template <typename... Args>
	[[nodiscard]] Result<HandleT> emplace(Args &&...args) noexcept {
		const uint32_t dense_index = static_cast<uint32_t>(m_dense_values.size());
		const bool reuse_free = m_free_head != kInvalidIndex;
		uint32_t slot_index = kInvalidIndex;

		if (reuse_free) {
			slot_index = m_free_head;
		} else {
			if (m_slots.size() >= kInvalidIndex) {
				return ErrorCode::OutOfCapacity;
			}
			slot_index = static_cast<uint32_t>(m_slots.size());
			if (const ErrorCode err = m_slots.try_push_back(Slot{}); err != ErrorCode::Ok) {
				return err;
			}
		}

		if (const ErrorCode err = m_dense_to_slot.try_push_back(slot_index); err != ErrorCode::Ok) {
			if (!reuse_free) m_slots.pop_back();
			return err;
		}

		if (const ErrorCode err = m_dense_values.try_emplace_back(std::forward<Args>(args)...); err != ErrorCode::Ok) {
			m_dense_to_slot.pop_back();
			if (!reuse_free) m_slots.pop_back();
			return err;
		}

		Slot &slot = m_slots[slot_index];
		if (reuse_free) {
			m_free_head = slot.dense_or_next;
		}
		slot.dense_or_next = dense_index;
		return HandleT::make(slot_index, slot.generation);
	}

	[[nodiscard]] bool is_alive(HandleT handle) const noexcept {
		if (!handle.is_valid() || handle.index >= m_slots.size()) {
			return false;
		}
		const Slot &slot = m_slots[handle.index];
		if (slot.generation != handle.generation) {
			return false;
		}
		return slot.dense_or_next < m_dense_values.size() &&
			m_dense_to_slot[slot.dense_or_next] == handle.index;
	}

	[[nodiscard]] T *find(HandleT handle) noexcept {
		if (!is_alive(handle)) {
			return nullptr;
		}
		return &m_dense_values[m_slots[handle.index].dense_or_next];
	}

	[[nodiscard]] const T *find(HandleT handle) const noexcept {
		if (!is_alive(handle)) {
			return nullptr;
		}
		return &m_dense_values[m_slots[handle.index].dense_or_next];
	}

	/// Swap-removes the element referenced by `handle` and advances the slot generation.
	bool erase(HandleT handle) noexcept {
		if (!is_alive(handle)) {
			return false;
		}

		const uint32_t slot_index = handle.index;
		Slot &slot = m_slots[slot_index];
		const uint32_t dense_index = slot.dense_or_next;
		const uint32_t last_dense = static_cast<uint32_t>(m_dense_values.size() - 1u);

		if (dense_index != last_dense) {
			const uint32_t moved_slot = m_dense_to_slot[last_dense];
			m_dense_values[dense_index] = std::move(m_dense_values[last_dense]);
			m_dense_to_slot[dense_index] = moved_slot;
			m_slots[moved_slot].dense_or_next = dense_index;
		}

		m_dense_values.pop_back();
		m_dense_to_slot.pop_back();

		slot.generation = next_generation(slot.generation);
		slot.dense_or_next = m_free_head;
		m_free_head = slot_index;
		return true;
	}

	/// Removes all elements and bumps every slot generation so all prior handles expire.
	void clear() noexcept {
		m_dense_values.clear();
		m_dense_to_slot.clear();
		m_free_head = kInvalidIndex;
		for (std::size_t i = m_slots.size(); i > 0u; --i) {
			const uint32_t idx = static_cast<uint32_t>(i - 1u);
			m_slots[idx].generation = next_generation(m_slots[idx].generation);
			m_slots[idx].dense_or_next = m_free_head;
			m_free_head = idx;
		}
	}

	[[nodiscard]] std::span<T> dense_span() noexcept { return m_dense_values.span(); }
	[[nodiscard]] std::span<const T> dense_span() const noexcept { return m_dense_values.span(); }

	[[nodiscard]] HandleT handle_at(std::size_t dense_idx) const noexcept {
		if (dense_idx >= m_dense_to_slot.size()) {
			return HandleT::make(kInvalidIndex, 0u);
		}
		const uint32_t slot_index = m_dense_to_slot[dense_idx];
		return HandleT::make(slot_index, m_slots[slot_index].generation);
	}

	[[nodiscard]] std::size_t size() const noexcept { return m_dense_values.size(); }
	[[nodiscard]] std::size_t capacity() const noexcept { return m_dense_values.capacity(); }
	[[nodiscard]] std::size_t slot_count() const noexcept { return m_slots.size(); }
	[[nodiscard]] bool empty() const noexcept { return m_dense_values.empty(); }

private:
	struct Slot {
		uint32_t dense_or_next = kInvalidIndex;
		uint32_t generation = 1u;
	};

	[[nodiscard]] static constexpr uint32_t next_generation(uint32_t gen) noexcept {
		const uint32_t next = gen + 1u;
		return next == 0u ? 1u : next;
	}

	AlignedBuffer<Slot, BOIL_CACHE_LINE_SIZE> m_slots;
	AlignedBuffer<T, BOIL_SIMD_ALIGN> m_dense_values;
	AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> m_dense_to_slot;
	uint32_t m_free_head = kInvalidIndex;
};

} // namespace boil::core

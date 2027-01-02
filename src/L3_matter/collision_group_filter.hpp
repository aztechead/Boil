// Boil Physics Engine — Layer 3 Sparse Per-Group Subgroup Collision Filter
// SPDX-License-Identifier: MIT

#pragma once

#include "L0_core/soa_buffer.hpp"

#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

namespace boil::matter {

/// Sparse deterministic per-group subgroup collision filter with O(1) fast path
/// when no non-zero groups have been configured for subgroup filtering.
class CollisionGroupFilter {
public:
	struct GroupEntry {
		uint32_t group_id = 0u;
		uint64_t ignored_mask_lo = 0ull;
		core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> ignored_hi;
		core::AlignedBuffer<uint64_t, BOIL_SIMD_ALIGN> disabled_pairs;
	};

	CollisionGroupFilter() noexcept = default;
	~CollisionGroupFilter() noexcept = default;

	CollisionGroupFilter(const CollisionGroupFilter &) = delete;
	CollisionGroupFilter &operator=(const CollisionGroupFilter &) = delete;
	CollisionGroupFilter(CollisionGroupFilter &&) noexcept = default;
	CollisionGroupFilter &operator=(CollisionGroupFilter &&) noexcept = default;

	[[nodiscard]] bool empty() const noexcept { return m_groups.empty(); }
	void clear() noexcept { m_groups.clear(); }
	[[nodiscard]] std::span<const GroupEntry> groups() const noexcept { return m_groups.span(); }

	[[nodiscard]] Result<void> configure_group(uint32_t group, bool enable_subgroups) noexcept {
		if (group == 0u) return ErrorCode::InvalidArgument;
		if (!enable_subgroups) {
			release_group(group);
			return Result<void>::success();
		}
		const auto res = find_or_insert_group(group);
		if (!res.ok()) return res.error();
		return Result<void>::success();
	}

	[[nodiscard]] Result<void> set_pair(uint32_t group, uint32_t sub_a, uint32_t sub_b, bool collide) noexcept {
		if (group == 0u) return ErrorCode::InvalidArgument;
		if (sub_a == sub_b) return Result<void>::success();
		const auto res = find_or_insert_group(group);
		if (!res.ok()) return res.error();
		GroupEntry &entry = m_groups[res.value()];
		const uint64_t key = pair_key(sub_a, sub_b);
		if (!collide) {
			if (const ErrorCode err = insert_sorted_unique(entry.disabled_pairs, key); err != ErrorCode::Ok) return err;
		} else {
			erase_sorted(entry.disabled_pairs, key);
		}
		return Result<void>::success();
	}

	[[nodiscard]] Result<void> set_ignore_subgroup(uint32_t group, uint32_t subgroup, bool ignored) noexcept {
		if (group == 0u) return ErrorCode::InvalidArgument;
		const auto res = find_or_insert_group(group);
		if (!res.ok()) return res.error();
		GroupEntry &entry = m_groups[res.value()];
		if (subgroup < 64u) {
			if (ignored) entry.ignored_mask_lo |= (1ull << subgroup);
			else entry.ignored_mask_lo &= ~(1ull << subgroup);
		} else if (ignored) {
			const ErrorCode err = insert_sorted_unique(entry.ignored_hi, subgroup);
			if (err != ErrorCode::Ok) return err;
		} else {
			erase_sorted(entry.ignored_hi, subgroup);
		}
		return Result<void>::success();
	}

	void release_group(uint32_t group) noexcept {
		if (group == 0u || m_groups.empty()) return;
		const std::size_t idx = lower_bound_group(group);
		if (idx >= m_groups.size() || m_groups[idx].group_id != group) return;
		for (std::size_t i = idx; i + 1u < m_groups.size(); ++i) {
			m_groups[i] = std::move(m_groups[i + 1u]);
		}
		m_groups.pop_back();
	}

	[[nodiscard]] bool can_collide_same_group(uint32_t group, uint32_t sub_a, uint32_t sub_b) const noexcept {
		if (group == 0u) return true;
		if (m_groups.empty()) return false;
		const std::size_t idx = lower_bound_group(group);
		if (idx >= m_groups.size() || m_groups[idx].group_id != group) return false;
		if (sub_a == sub_b) return false;
		const GroupEntry &entry = m_groups[idx];
		if (is_ignored(entry, sub_a) || is_ignored(entry, sub_b)) return false;
		if (entry.disabled_pairs.empty()) return true;
		const uint64_t key = pair_key(sub_a, sub_b);
		const auto span = entry.disabled_pairs.span();
		const std::size_t p = lower_bound_val(span, key);
		return p >= span.size() || span[p] != key;
	}

private:
	[[nodiscard]] static constexpr uint64_t pair_key(uint32_t a, uint32_t b) noexcept {
		return (a < b)
			? ((static_cast<uint64_t>(a) << 32u) | static_cast<uint64_t>(b))
			: ((static_cast<uint64_t>(b) << 32u) | static_cast<uint64_t>(a));
	}

	template <typename T>
	[[nodiscard]] static std::size_t lower_bound_val(std::span<const T> s, T val) noexcept {
		std::size_t lo = 0u, hi = s.size();
		while (lo < hi) {
			const std::size_t mid = lo + (hi - lo) / 2u;
			if (s[mid] < val) lo = mid + 1u;
			else hi = mid;
		}
		return lo;
	}

	template <typename T>
	[[nodiscard]] static ErrorCode insert_sorted_unique(core::AlignedBuffer<T, BOIL_SIMD_ALIGN> &buf, T val) noexcept {
		const std::size_t idx = lower_bound_val<T>(buf.span(), val);
		if (idx < buf.size() && buf[idx] == val) return ErrorCode::Ok;
		if (const ErrorCode err = buf.try_push_back(val); err != ErrorCode::Ok) return err;
		for (std::size_t i = buf.size() - 1u; i > idx; --i) buf[i] = buf[i - 1u];
		buf[idx] = val;
		return ErrorCode::Ok;
	}

	template <typename T>
	static void erase_sorted(core::AlignedBuffer<T, BOIL_SIMD_ALIGN> &buf, T val) noexcept {
		const std::size_t idx = lower_bound_val<T>(buf.span(), val);
		if (idx >= buf.size() || buf[idx] != val) return;
		for (std::size_t i = idx; i + 1u < buf.size(); ++i) buf[i] = buf[i + 1u];
		buf.pop_back();
	}

	[[nodiscard]] static bool is_ignored(const GroupEntry &entry, uint32_t subgroup) noexcept {
		if (subgroup < 64u) return (entry.ignored_mask_lo & (1ull << subgroup)) != 0ull;
		const auto span = entry.ignored_hi.span();
		const std::size_t idx = lower_bound_val(span, subgroup);
		return idx < span.size() && span[idx] == subgroup;
	}

	[[nodiscard]] std::size_t lower_bound_group(uint32_t group) const noexcept {
		std::size_t lo = 0u, hi = m_groups.size();
		while (lo < hi) {
			const std::size_t mid = lo + (hi - lo) / 2u;
			if (m_groups[mid].group_id < group) lo = mid + 1u;
			else hi = mid;
		}
		return lo;
	}

	[[nodiscard]] Result<std::size_t> find_or_insert_group(uint32_t group) noexcept {
		const std::size_t idx = lower_bound_group(group);
		if (idx < m_groups.size() && m_groups[idx].group_id == group) return idx;
		if (const ErrorCode err = m_groups.try_emplace_back(); err != ErrorCode::Ok) return err;
		for (std::size_t i = m_groups.size() - 1u; i > idx; --i) {
			m_groups[i] = std::move(m_groups[i - 1u]);
		}
		m_groups[idx] = GroupEntry{};
		m_groups[idx].group_id = group;
		return idx;
	}

	core::AlignedBuffer<GroupEntry, BOIL_SIMD_ALIGN> m_groups;
};

} // namespace boil::matter

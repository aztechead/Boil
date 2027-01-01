// Boil Physics Engine — Layer 5A Rigid Graph-Coloring Mega-Island Splitter
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>

#include "L3_matter/exchange_buffers.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace boil::rigid {

/// Partitions contact or constraint edges sharing dynamic bodies into conflict-free
/// parallel color batches so JobScheduler::parallel_for executes every batch race-free.
/// Static/kinematic bodies are excluded from conflict checking (read-only during solve).
class LargeIslandSplitter {
public:
	static constexpr uint32_t kMaxColorBatches = 31u;
	static constexpr uint8_t kSerialBatchColor = static_cast<uint8_t>(kMaxColorBatches);

	struct EdgeRef {
		uint32_t local_body_a = kInvalidIndex;
		uint32_t local_body_b = kInvalidIndex;
	};

	struct BatchRange {
		uint32_t start = 0u;
		uint32_t count = 0u;
	};

	LargeIslandSplitter() noexcept = default;

	/// Preallocates internal scratch storage to avoid per-step heap churn.
	void reserve(uint32_t max_bodies, uint32_t max_edges) noexcept;

	/// Splits edges referencing bodies in `bodies` into up to kMaxColorBatches conflict-free
	/// parallel batches plus an optional serial fallback tail batch.
	void split(
		std::span<const matter::LocalSolverBody> bodies,
		std::span<const EdgeRef> edges) noexcept;

	/// Splits edges where every index < body_count is treated as dynamic and kInvalidIndex
	/// (or >= body_count) is treated as static.
	void split(uint32_t body_count, std::span<const EdgeRef> edges) noexcept;

	/// Splits edges using an explicit per-body dynamic flag array (non-zero = dynamic).
	void split(
		uint32_t body_count,
		std::span<const uint8_t> body_is_dynamic,
		std::span<const EdgeRef> edges) noexcept;

	void clear() noexcept;

	/// Contiguous prefix of non-empty parallel color batches in [0, color_batch_count()).
	[[nodiscard]] std::span<const BatchRange> parallel_batches() const noexcept {
		return std::span<const BatchRange>(m_batches.data(), m_active_color_count);
	}

	/// Serial fallback tail batch containing edges whose endpoints exhausted all 31 colors.
	[[nodiscard]] BatchRange serial_batch() const noexcept { return m_serial_batch; }

	/// Reordered indices into the original `edges` span, grouped contiguously by batch.
	[[nodiscard]] std::span<const uint32_t> reordered_indices() const noexcept {
		return m_reordered_indices;
	}

	[[nodiscard]] uint32_t color_batch_count() const noexcept { return m_active_color_count; }
	[[nodiscard]] uint32_t serial_count() const noexcept { return m_serial_batch.count; }
	[[nodiscard]] uint32_t edge_count() const noexcept {
		return static_cast<uint32_t>(m_reordered_indices.size());
	}

	/// Verifies that no two edges inside any parallel color batch share a dynamic body.
	[[nodiscard]] bool verify_no_conflicts(
		std::span<const matter::LocalSolverBody> bodies,
		std::span<const EdgeRef> edges) const noexcept;

	/// Verifies conflict-freedom treating all indices < body_count as dynamic.
	[[nodiscard]] bool verify_no_conflicts(
		uint32_t body_count,
		std::span<const EdgeRef> edges) const noexcept;

private:
	template <typename IsDynamicFn>
	void split_impl(
		uint32_t body_count,
		std::span<const EdgeRef> edges,
		IsDynamicFn &&is_dynamic) noexcept;

	template <typename IsDynamicFn>
	[[nodiscard]] bool verify_impl(
		uint32_t body_count,
		std::span<const EdgeRef> edges,
		IsDynamicFn &&is_dynamic) const noexcept;

	std::array<BatchRange, kMaxColorBatches> m_batches{};
	std::array<uint32_t, kMaxColorBatches> m_color_counts{};
	std::array<uint32_t, kMaxColorBatches + 1u> m_write_cursors{};
	BatchRange m_serial_batch{};
	uint32_t m_active_color_count = 0u;

	std::vector<uint32_t> m_body_color_mask;
	std::vector<uint8_t> m_edge_colors;
	std::vector<uint32_t> m_reordered_indices;
	std::vector<uint32_t> m_static_dyn_edges;
	std::vector<uint32_t> m_adj_counts;
	std::vector<uint32_t> m_adj_offsets;
	std::vector<uint32_t> m_adj_cursor;
	std::vector<uint32_t> m_adj_edges;
	std::vector<uint32_t> m_tail_edges;
	mutable std::vector<uint32_t> m_verify_stamp;
};

} // namespace boil::rigid

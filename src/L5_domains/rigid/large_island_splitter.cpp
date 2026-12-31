// Boil Physics Engine — Layer 5A Rigid Graph-Coloring Mega-Island Splitter
// SPDX-License-Identifier: MIT

#include "L5_domains/rigid/large_island_splitter.hpp"

#include <algorithm>
#include <bit>

namespace boil::rigid {

namespace {

inline constexpr uint32_t kAllColorsMask = (1u << LargeIslandSplitter::kMaxColorBatches) - 1u;

} // namespace

void LargeIslandSplitter::reserve(uint32_t max_bodies, uint32_t max_edges) noexcept {
	m_body_color_mask.reserve(max_bodies);
	m_edge_colors.reserve(max_edges);
	m_reordered_indices.reserve(max_edges);
	m_verify_stamp.reserve(max_bodies);
}

void LargeIslandSplitter::clear() noexcept {
	m_batches.fill(BatchRange{});
	m_color_counts.fill(0u);
	m_write_cursors.fill(0u);
	m_serial_batch = BatchRange{};
	m_active_color_count = 0u;
	m_edge_colors.clear();
	m_reordered_indices.clear();
}

template <typename IsDynamicFn>
void LargeIslandSplitter::split_impl(
	uint32_t body_count,
	std::span<const EdgeRef> edges,
	IsDynamicFn &&is_dynamic) noexcept
{
	clear();
	const uint32_t num_edges = static_cast<uint32_t>(edges.size());
	if (num_edges == 0u) {
		return;
	}

	m_body_color_mask.assign(body_count, 0u);
	m_edge_colors.resize(num_edges);
	m_reordered_indices.resize(num_edges);

	uint32_t serial_count = 0u;

	for (uint32_t i = 0u; i < num_edges; ++i) {
		const EdgeRef &e = edges[i];
		const bool dyn_a = (e.local_body_a < body_count) && is_dynamic(e.local_body_a);
		const bool dyn_b = (e.local_body_b < body_count) && is_dynamic(e.local_body_b);

		if (!dyn_a && !dyn_b) {
			// Pure static/kinematic edge mutates no dynamic body state; safe in batch 0.
			m_edge_colors[i] = 0u;
			++m_color_counts[0u];
			if (m_active_color_count < 1u) {
				m_active_color_count = 1u;
			}
			continue;
		}

		uint32_t used = 0u;
		if (dyn_a) {
			used |= m_body_color_mask[e.local_body_a];
		}
		if (dyn_b && e.local_body_b != e.local_body_a) {
			used |= m_body_color_mask[e.local_body_b];
		}

		const uint32_t free_bits = (~used) & kAllColorsMask;
		if (free_bits != 0u) {
			const uint32_t color = static_cast<uint32_t>(std::countr_zero(free_bits));
			const uint16_t bit = static_cast<uint16_t>(1u << color);
			if (dyn_a) {
				m_body_color_mask[e.local_body_a] = static_cast<uint16_t>(m_body_color_mask[e.local_body_a] | bit);
			}
			if (dyn_b && e.local_body_b != e.local_body_a) {
				m_body_color_mask[e.local_body_b] = static_cast<uint16_t>(m_body_color_mask[e.local_body_b] | bit);
			}
			m_edge_colors[i] = static_cast<uint8_t>(color);
			++m_color_counts[color];
			if (color + 1u > m_active_color_count) {
				m_active_color_count = color + 1u;
			}
		} else {
			m_edge_colors[i] = kSerialBatchColor;
			++serial_count;
		}
	}

	uint32_t offset = 0u;
	for (uint32_t c = 0u; c < kMaxColorBatches; ++c) {
		m_batches[c] = BatchRange{offset, m_color_counts[c]};
		m_write_cursors[c] = offset;
		offset += m_color_counts[c];
	}
	m_serial_batch = BatchRange{offset, serial_count};
	m_write_cursors[kMaxColorBatches] = offset;

	for (uint32_t i = 0u; i < num_edges; ++i) {
		const uint32_t c = m_edge_colors[i];
		m_reordered_indices[m_write_cursors[c]++] = i;
	}
}

void LargeIslandSplitter::split(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const EdgeRef> edges) noexcept
{
	split_impl(
		static_cast<uint32_t>(bodies.size()),
		edges,
		[&](uint32_t idx) noexcept { return bodies[idx].is_dynamic(); });
}

void LargeIslandSplitter::split(uint32_t body_count, std::span<const EdgeRef> edges) noexcept {
	split_impl(
		body_count,
		edges,
		[](uint32_t) noexcept { return true; });
}

void LargeIslandSplitter::split(
	uint32_t body_count,
	std::span<const uint8_t> body_is_dynamic,
	std::span<const EdgeRef> edges) noexcept
{
	const uint32_t clamped_count = std::min(body_count, static_cast<uint32_t>(body_is_dynamic.size()));
	split_impl(
		clamped_count,
		edges,
		[&](uint32_t idx) noexcept { return body_is_dynamic[idx] != 0u; });
}

template <typename IsDynamicFn>
bool LargeIslandSplitter::verify_impl(
	uint32_t body_count,
	std::span<const EdgeRef> edges,
	IsDynamicFn &&is_dynamic) const noexcept
{
	const uint32_t num_edges = static_cast<uint32_t>(edges.size());
	if (m_reordered_indices.size() != num_edges) {
		return false;
	}

	m_verify_stamp.assign(body_count, 0u);
	uint32_t total_seen = 0u;

	for (uint32_t c = 0u; c < m_active_color_count; ++c) {
		const BatchRange range = m_batches[c];
		const uint32_t stamp = c + 1u;
		if (range.start + range.count > num_edges) {
			return false;
		}
		for (uint32_t k = 0u; k < range.count; ++k) {
			const uint32_t edge_idx = m_reordered_indices[range.start + k];
			if (edge_idx >= num_edges) {
				return false;
			}
			const EdgeRef &e = edges[edge_idx];
			const bool dyn_a = (e.local_body_a < body_count) && is_dynamic(e.local_body_a);
			const bool dyn_b = (e.local_body_b < body_count) && is_dynamic(e.local_body_b);
			if (dyn_a) {
				if (m_verify_stamp[e.local_body_a] == stamp) {
					return false;
				}
				m_verify_stamp[e.local_body_a] = stamp;
			}
			if (dyn_b && e.local_body_b != e.local_body_a) {
				if (m_verify_stamp[e.local_body_b] == stamp) {
					return false;
				}
				m_verify_stamp[e.local_body_b] = stamp;
			}
			++total_seen;
		}
	}

	if (m_serial_batch.start + m_serial_batch.count > num_edges) {
		return false;
	}
	total_seen += m_serial_batch.count;
	return total_seen == num_edges;
}

bool LargeIslandSplitter::verify_no_conflicts(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const EdgeRef> edges) const noexcept
{
	return verify_impl(
		static_cast<uint32_t>(bodies.size()),
		edges,
		[&](uint32_t idx) noexcept { return bodies[idx].is_dynamic(); });
}

bool LargeIslandSplitter::verify_no_conflicts(
	uint32_t body_count,
	std::span<const EdgeRef> edges) const noexcept
{
	return verify_impl(
		body_count,
		edges,
		[](uint32_t) noexcept { return true; });
}

} // namespace boil::rigid

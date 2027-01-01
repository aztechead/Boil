// Boil Physics Engine — Layer 5A Rigid Graph-Coloring Mega-Island Splitter
// SPDX-License-Identifier: MIT

#include "L5_domains/rigid/large_island_splitter.hpp"

#include <algorithm>
#include <bit>

namespace boil::rigid {

namespace {

inline constexpr uint32_t kTailDrainMaxEdges = 64u;
inline constexpr uint32_t kStaticBodyBit = 1u << 31u; // bit 31 unused by colors 0..30

} // namespace

void LargeIslandSplitter::reserve(uint32_t max_bodies, uint32_t max_edges) noexcept {
	m_body_color_mask.reserve(max_bodies);
	m_edge_colors.reserve(max_edges);
	m_reordered_indices.reserve(max_edges);
	m_static_dyn_edges.reserve(max_edges);
	m_adj_counts.reserve(max_bodies);
	m_adj_offsets.reserve(static_cast<std::size_t>(max_bodies) + 1u);
	m_adj_cursor.reserve(max_bodies);
	m_adj_edges.reserve(static_cast<std::size_t>(max_edges) * 2u);
	m_tail_edges.reserve(kTailDrainMaxEdges);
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
	m_static_dyn_edges.clear();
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

	m_body_color_mask.resize(body_count);
	for (uint32_t b = 0u; b < body_count; ++b) {
		m_body_color_mask[b] = is_dynamic(b) ? 0u : kStaticBodyBit;
	}
	m_edge_colors.resize(num_edges);
	m_reordered_indices.resize(num_edges);

	uint32_t serial_count = 0u;
	uint32_t open_mask = 0u;
	bool has_pure_static = false;

	auto is_dyn_cached = [&](uint32_t b) noexcept -> bool {
		return (b < body_count) && ((m_body_color_mask[b] & kStaticBodyBit) == 0u);
	};

	auto pick_min_count_color = [&](uint32_t free_bits) noexcept -> uint32_t {
		uint32_t best_c = static_cast<uint32_t>(std::countr_zero(free_bits));
		uint32_t best_cnt = m_color_counts[best_c];
		uint32_t rem = free_bits & (free_bits - 1u);
		while (rem != 0u) {
			const uint32_t c = static_cast<uint32_t>(std::countr_zero(rem));
			const uint32_t cnt = m_color_counts[c];
			const bool better = (cnt < best_cnt);
			best_cnt = better ? cnt : best_cnt;
			best_c = better ? c : best_c;
			rem &= (rem - 1u);
		}
		return best_c;
	};

	auto assign_edge_balanced = [&](uint32_t i, uint32_t a, uint32_t b, bool dyn_a, bool dyn_b) noexcept {
		const bool distinct_b = dyn_b && (b != a);
		uint32_t used = 0u;
		if (dyn_a) {
			used |= m_body_color_mask[a];
		}
		if (distinct_b) {
			used |= m_body_color_mask[b];
		}

		// Balanced-within-open-colors greedy: pick least-loaded free color in [0, active_colors),
		// opening a new color only when every currently open color conflicts.
		const uint32_t free_open = (~used) & open_mask;
		uint32_t color = kMaxColorBatches;
		if (free_open != 0u) {
			color = pick_min_count_color(free_open);
		} else if (m_active_color_count < kMaxColorBatches) {
			color = m_active_color_count++;
			open_mask |= (1u << color);
		}

		if (color < kMaxColorBatches) {
			const uint32_t bit = (1u << color);
			if (dyn_a) {
				m_body_color_mask[a] |= bit;
			}
			if (distinct_b) {
				m_body_color_mask[b] |= bit;
			}
			m_edge_colors[i] = static_cast<uint8_t>(color);
			++m_color_counts[color];
		} else {
			m_edge_colors[i] = kSerialBatchColor;
			++serial_count;
		}
	};

	// Pass 1: Color dynamic-dynamic edges first so high-degree interior clusters stay compact.
	for (uint32_t i = 0u; i < num_edges; ++i) {
		const EdgeRef &e = edges[i];
		const bool dyn_a = is_dyn_cached(e.local_body_a);
		const bool dyn_b = is_dyn_cached(e.local_body_b);
		if (!dyn_a && !dyn_b) {
			// Pure static/kinematic edge mutates no dynamic body state; safe in batch 0.
			m_edge_colors[i] = 0u;
			++m_color_counts[0u];
			has_pure_static = true;
			continue;
		}
		if (dyn_a && dyn_b && e.local_body_a != e.local_body_b) {
			assign_edge_balanced(i, e.local_body_a, e.local_body_b, true, true);
		} else {
			m_static_dyn_edges.push_back(i);
		}
	}

	// Pass 2: Tuck static/ground-dynamic edges (and self-loops) into existing free color holes.
	for (const uint32_t i : m_static_dyn_edges) {
		const EdgeRef &e = edges[i];
		assign_edge_balanced(i, e.local_body_a, e.local_body_b,
			is_dyn_cached(e.local_body_a), is_dyn_cached(e.local_body_b));
	}
	if (has_pure_static && m_active_color_count < 1u) {
		m_active_color_count = 1u;
	}

	// Pass 3: Serial rescue + 1-hop tail-color drain for sparse trailing color batches.
	const bool want_serial_rescue = (serial_count > 0u);
	const bool want_tail_drain = (serial_count == 0u && m_active_color_count > 1u &&
		m_color_counts[m_active_color_count - 1u] <= kTailDrainMaxEdges);
	if (want_serial_rescue || want_tail_drain) {
		m_adj_counts.assign(body_count, 0u);
		for (uint32_t i = 0u; i < num_edges; ++i) {
			const EdgeRef &e = edges[i];
			const bool dyn_a = is_dyn_cached(e.local_body_a);
			const bool dyn_b = is_dyn_cached(e.local_body_b) && (e.local_body_b != e.local_body_a);
			if (dyn_a) { ++m_adj_counts[e.local_body_a]; }
			if (dyn_b) { ++m_adj_counts[e.local_body_b]; }
		}
		m_adj_offsets.resize(static_cast<std::size_t>(body_count) + 1u);
		m_adj_cursor.resize(body_count);
		uint32_t adj_total = 0u;
		for (uint32_t b = 0u; b < body_count; ++b) {
			m_adj_offsets[b] = adj_total;
			m_adj_cursor[b] = adj_total;
			adj_total += m_adj_counts[b];
		}
		m_adj_offsets[body_count] = adj_total;
		m_adj_edges.resize(adj_total);
		for (uint32_t i = 0u; i < num_edges; ++i) {
			const EdgeRef &e = edges[i];
			const bool dyn_a = is_dyn_cached(e.local_body_a);
			const bool dyn_b = is_dyn_cached(e.local_body_b) && (e.local_body_b != e.local_body_a);
			if (dyn_a) { m_adj_edges[m_adj_cursor[e.local_body_a]++] = i; }
			if (dyn_b) { m_adj_edges[m_adj_cursor[e.local_body_b]++] = i; }
		}

		auto edge_used_mask = [&](uint32_t idx) noexcept -> uint32_t {
			const EdgeRef &e = edges[idx];
			uint32_t m = 0u;
			if (is_dyn_cached(e.local_body_a)) { m |= m_body_color_mask[e.local_body_a]; }
			if (is_dyn_cached(e.local_body_b) && e.local_body_b != e.local_body_a) {
				m |= m_body_color_mask[e.local_body_b];
			}
			return m;
		};

		auto find_edge_with_color = [&](uint32_t body, uint32_t color) noexcept -> uint32_t {
			const uint32_t begin = m_adj_offsets[body];
			const uint32_t end = m_adj_offsets[body + 1u];
			for (uint32_t p = begin; p < end; ++p) {
				const uint32_t ei = m_adj_edges[p];
				if (m_edge_colors[ei] == color) { return ei; }
			}
			return kInvalidIndex;
		};

		auto move_edge_color = [&](uint32_t idx, uint32_t old_c, uint32_t new_c) noexcept {
			const EdgeRef &e = edges[idx];
			const bool dyn_a = is_dyn_cached(e.local_body_a);
			const bool dyn_b = is_dyn_cached(e.local_body_b) && (e.local_body_b != e.local_body_a);
			if (old_c < kMaxColorBatches) {
				const uint32_t old_bit = ~(1u << old_c);
				if (dyn_a) { m_body_color_mask[e.local_body_a] &= old_bit; }
				if (dyn_b) { m_body_color_mask[e.local_body_b] &= old_bit; }
				--m_color_counts[old_c];
			}
			const uint32_t new_bit = (1u << new_c);
			if (dyn_a) { m_body_color_mask[e.local_body_a] |= new_bit; }
			if (dyn_b) { m_body_color_mask[e.local_body_b] |= new_bit; }
			++m_color_counts[new_c];
			m_edge_colors[idx] = static_cast<uint8_t>(new_c);
		};

		auto try_relocate_edge = [&](uint32_t idx, uint32_t max_color_excl) noexcept -> bool {
			const uint32_t old_c = m_edge_colors[idx];
			const EdgeRef &e = edges[idx];
			const bool dyn_a = is_dyn_cached(e.local_body_a);
			const bool dyn_b = is_dyn_cached(e.local_body_b) && (e.local_body_b != e.local_body_a);
			const uint32_t used_a = dyn_a ? m_body_color_mask[e.local_body_a] : 0u;
			const uint32_t used_b = dyn_b ? m_body_color_mask[e.local_body_b] : 0u;
			const uint32_t lower_mask = (1u << max_color_excl) - 1u;

			// 0-hop: direct free hole in [0, max_color_excl).
			const uint32_t free_direct = (~(used_a | used_b)) & lower_mask;
			if (free_direct != 0u) {
				move_edge_color(idx, old_c, pick_min_count_color(free_direct));
				return true;
			}

			// 1-hop: evict the single matching blocker(s) in some color c to a free color d != c in [0, max_color_excl).
			uint32_t best_c = kInvalidIndex;
			uint32_t best_cnt = UINT32_MAX;
			uint32_t best_ea = kInvalidIndex, best_da = 0u;
			uint32_t best_eb = kInvalidIndex, best_db = 0u;
			for (uint32_t c = 0u; c < max_color_excl; ++c) {
				if (m_color_counts[c] >= best_cnt) { continue; }
				const uint32_t c_bit = (1u << c);
				const uint32_t allowed = lower_mask & ~c_bit;
				const bool conf_a = dyn_a && ((used_a & c_bit) != 0u);
				const bool conf_b = dyn_b && ((used_b & c_bit) != 0u);
				const uint32_t ea = conf_a ? find_edge_with_color(e.local_body_a, c) : kInvalidIndex;
				uint32_t eb = conf_b ? find_edge_with_color(e.local_body_b, c) : kInvalidIndex;
				if ((conf_a && ea == kInvalidIndex) || (conf_b && eb == kInvalidIndex)) { continue; }
				if (ea != kInvalidIndex && eb == ea) { eb = kInvalidIndex; }

				uint32_t da = 0u, db = 0u;
				if (ea != kInvalidIndex) {
					const uint32_t free_ea = (~edge_used_mask(ea)) & allowed;
					if (free_ea == 0u) { continue; }
					da = pick_min_count_color(free_ea);
				}
				if (eb != kInvalidIndex) {
					const uint32_t free_eb = (~edge_used_mask(eb)) & allowed;
					if (free_eb == 0u) { continue; }
					db = pick_min_count_color(free_eb);
				}
				best_c = c;
				best_cnt = m_color_counts[c];
				best_ea = ea;
				best_da = da;
				best_eb = eb;
				best_db = db;
			}
			if (best_c == kInvalidIndex) {
				return false;
			}
			// Dynamic endpoint sets of distinct edges in color best_c are strictly disjoint.
			if (best_ea != kInvalidIndex) { move_edge_color(best_ea, best_c, best_da); }
			if (best_eb != kInvalidIndex) { move_edge_color(best_eb, best_c, best_db); }
			move_edge_color(idx, old_c, best_c);
			return true;
		};

		if (want_serial_rescue) {
			for (uint32_t i = 0u; i < num_edges && serial_count > 0u; ++i) {
				if (m_edge_colors[i] == kSerialBatchColor && try_relocate_edge(i, kMaxColorBatches)) {
					--serial_count;
				}
			}
		}

		while (serial_count == 0u && m_active_color_count > 1u) {
			const uint32_t t = m_active_color_count - 1u;
			if (m_color_counts[t] == 0u) {
				--m_active_color_count;
				continue;
			}
			if (m_color_counts[t] > kTailDrainMaxEdges) {
				break;
			}
			m_tail_edges.clear();
			for (uint32_t i = 0u; i < num_edges; ++i) {
				if (m_edge_colors[i] == t) {
					m_tail_edges.push_back(i);
				}
			}
			bool drained = true;
			for (const uint32_t ei : m_tail_edges) {
				if (m_edge_colors[ei] == t && !try_relocate_edge(ei, t)) {
					drained = false;
					break;
				}
			}
			if (!drained) {
				break;
			}
			--m_active_color_count;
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

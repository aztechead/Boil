// Boil Physics Engine — Layer 6 Active-Only Persistent Island Builder Implementation
// SPDX-License-Identifier: MIT

#include "L6_world/persistent_islands.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace boil::world {

namespace {

[[nodiscard]] BOIL_FORCE_INLINE bool is_moving_kinematic(
	uint32_t slot,
	std::span<const uint8_t> motion_types,
	std::span<const uint8_t> active_flags,
	std::span<const math::SimdDVec3> lin_vels,
	std::span<const math::SimdDVec3> ang_vels) noexcept {
	if (motion_types[slot] != static_cast<uint8_t>(matter::MotionType::Kinematic)) {
		return false;
	}
	if (active_flags[slot] == 0u) {
		return false;
	}
	return lin_vels[slot].length_sq() > 0.0 || ang_vels[slot].length_sq() > 0.0;
}

[[nodiscard]] BOIL_FORCE_INLINE bool within_sleep_threshold(
	const math::SimdDVec3 &lin_vel,
	const math::SimdDVec3 &ang_vel,
	const math::SimdDVec3 &ref_lin_vel,
	const math::SimdDVec3 &ref_ang_vel,
	double lin_thresh_sq,
	double ang_thresh_sq) noexcept {
	const math::SimdDVec3 dv = lin_vel - ref_lin_vel;
	const math::SimdDVec3 dw = ang_vel - ref_ang_vel;
	return dv.length_sq() <= lin_thresh_sq && dw.length_sq() <= ang_thresh_sq;
}

} // namespace

void IslandBuilder::clear() noexcept {
	m_dsu_parent.clear();
	m_dsu_rank.clear();
	m_dsu_slot.clear();
	m_dsu_awake.clear();
	m_root_to_raw.clear();

	m_pending_contacts.clear();
	m_pending_constraints.clear();
	m_pending_contact_raw.clear();
	m_pending_constraint_raw.clear();
	m_raw_islands.clear();
	m_raw_dyn_slots.clear();
	m_raw_contact_edges.clear();
	m_raw_constraint_edges.clear();
	m_raw_cursors.clear();
	m_island_order.clear();
	m_island_non_dyn_scratch.clear();

	m_islands.clear();
	m_island_meta.clear();
	m_body_slots.clear();
	m_contact_indices.clear();
	m_constraint_indices.clear();
	m_woken_slots.clear();
}

ErrorCode IslandBuilder::ensure_body_lookup(std::size_t body_count) noexcept {
	if (body_count > m_slot_stamp.size()) {
		if (const ErrorCode err = m_slot_stamp.try_resize(body_count, 0u); err != ErrorCode::Ok) {
			return err;
		}
		if (const ErrorCode err = m_slot_node.try_resize(body_count, kInvalidIndex); err != ErrorCode::Ok) {
			return err;
		}
	}
	return ErrorCode::Ok;
}

ErrorCode IslandBuilder::ensure_non_dyn_stamp(std::size_t body_count) noexcept {
	if (body_count > m_non_dyn_stamp.size()) {
		return m_non_dyn_stamp.try_resize(body_count, 0u);
	}
	return ErrorCode::Ok;
}

void IslandBuilder::advance_build_stamp() noexcept {
	++m_stamp;
	if (m_stamp == 0u) {
		std::fill(m_slot_stamp.begin(), m_slot_stamp.end(), 0u);
		m_stamp = 1u;
	}
}

void IslandBuilder::advance_non_dyn_stamp() noexcept {
	++m_non_dyn_cur_stamp;
	if (m_non_dyn_cur_stamp == 0u) {
		std::fill(m_non_dyn_stamp.begin(), m_non_dyn_stamp.end(), 0u);
		m_non_dyn_cur_stamp = 1u;
	}
}

uint32_t IslandBuilder::find_root(uint32_t node) const noexcept {
	uint32_t root = node;
	while (m_dsu_parent[root] != root) {
		root = m_dsu_parent[root];
	}
	while (m_dsu_parent[node] != root) {
		const uint32_t next = m_dsu_parent[node];
		m_dsu_parent[node] = root;
		node = next;
	}
	return root;
}

uint32_t IslandBuilder::unite_nodes(uint32_t a, uint32_t b) noexcept {
	uint32_t ra = find_root(a);
	uint32_t rb = find_root(b);
	if (ra == rb) {
		return ra;
	}
	if (m_dsu_rank[ra] < m_dsu_rank[rb]) {
		std::swap(ra, rb);
	}
	m_dsu_parent[rb] = ra;
	if (m_dsu_rank[ra] == m_dsu_rank[rb]) {
		++m_dsu_rank[ra];
	}
	m_dsu_awake[ra] = static_cast<uint8_t>(m_dsu_awake[ra] | m_dsu_awake[rb]);
	return ra;
}

Result<uint32_t> IslandBuilder::get_or_create_node(uint32_t slot, bool awake) noexcept {
	if (m_slot_stamp[slot] == m_stamp) {
		const uint32_t existing = m_slot_node[slot];
		if (awake) {
			m_dsu_awake[find_root(existing)] = 1u;
		}
		return existing;
	}
	if (m_dsu_parent.size() >= kInvalidIndex) {
		return ErrorCode::OutOfCapacity;
	}
	const uint32_t node = static_cast<uint32_t>(m_dsu_parent.size());
	if (const ErrorCode err = m_dsu_parent.try_push_back(node); err != ErrorCode::Ok) {
		return err;
	}
	if (const ErrorCode err = m_dsu_rank.try_push_back(0u); err != ErrorCode::Ok) {
		return err;
	}
	if (const ErrorCode err = m_dsu_slot.try_push_back(slot); err != ErrorCode::Ok) {
		return err;
	}
	if (const ErrorCode err = m_dsu_awake.try_push_back(awake ? 1u : 0u); err != ErrorCode::Ok) {
		return err;
	}
	m_slot_stamp[slot] = m_stamp;
	m_slot_node[slot] = node;
	return node;
}

ErrorCode IslandBuilder::build(
	matter::BodyStore &bodies,
	std::span<const spatial::ContactManifold> contacts,
	std::span<const matter::ConstraintEdge> constraints,
	const IslandBuildConfig &config) noexcept {
	clear();

	const std::size_t body_count = bodies.size();
	if (body_count == 0u) {
		return ErrorCode::Ok;
	}

	if (const ErrorCode err = ensure_body_lookup(body_count); err != ErrorCode::Ok) {
		return err;
	}
	if (const ErrorCode err = ensure_non_dyn_stamp(body_count); err != ErrorCode::Ok) {
		return err;
	}
	advance_build_stamp();

	auto fail = [&](ErrorCode err) noexcept {
		clear();
		return err;
	};
	auto check_err = [&](ErrorCode err) noexcept -> bool {
		return err == ErrorCode::Ok;
	};
	auto find_root_fast = [&](uint32_t node) noexcept -> uint32_t {
		return (m_dsu_parent[node] == node) ? node : find_root(node);
	};

	const auto motion_types = bodies.motion_types();
	const auto active_flags = bodies.active_flags();
	const auto active_slots = bodies.active_slots();
	const auto lin_vels = bodies.linear_velocities();
	const auto ang_vels = bodies.angular_velocities();
	const auto positions = bodies.positions();
	const auto inv_masses = bodies.inv_masses();
	auto island_ids = bodies.island_ids();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	// 1. Seed DSU nodes strictly for active dynamic bodies (pre-reserved to avoid per-body checks/reallocs).
	const std::size_t seed_cap = active_slots.size();
	if (const ErrorCode err = m_dsu_parent.try_reserve(seed_cap); err != ErrorCode::Ok) return fail(err);
	if (const ErrorCode err = m_dsu_rank.try_reserve(seed_cap); err != ErrorCode::Ok) return fail(err);
	if (const ErrorCode err = m_dsu_slot.try_reserve(seed_cap); err != ErrorCode::Ok) return fail(err);
	if (const ErrorCode err = m_dsu_awake.try_reserve(seed_cap); err != ErrorCode::Ok) return fail(err);
	for (const uint32_t slot : active_slots) {
		if (slot < body_count && motion_types[slot] == kDynamic && m_slot_stamp[slot] != m_stamp) {
			const uint32_t node = static_cast<uint32_t>(m_dsu_parent.size());
			if (node >= kInvalidIndex) return fail(ErrorCode::OutOfCapacity);
			(void)m_dsu_parent.try_push_back(node);
			(void)m_dsu_rank.try_push_back(0u);
			(void)m_dsu_slot.try_push_back(slot);
			(void)m_dsu_awake.try_push_back(1u);
			m_slot_stamp[slot] = m_stamp;
			m_slot_node[slot] = node;
		}
	}

	auto process_edge = [&](uint32_t slot_a, uint32_t slot_b, uint32_t edge_index,
	                        core::AlignedBuffer<PendingEdge, 16u> &out_edges,
	                        bool allow_ground) noexcept -> ErrorCode {
		const bool a_ground = allow_ground && (slot_a == kInvalidIndex);
		const bool b_ground = allow_ground && (slot_b == kInvalidIndex);
		if (a_ground && b_ground) return ErrorCode::Ok;
		if (a_ground != b_ground) {
			const uint32_t dyn_slot = a_ground ? slot_b : slot_a;
			if (dyn_slot >= body_count || motion_types[dyn_slot] != kDynamic) return ErrorCode::Ok;
			const bool aw = active_flags[dyn_slot] != 0u;
			if (!aw && !config.wake_sleeping_neighbors) return ErrorCode::Ok;
			const Result<uint32_t> nd = get_or_create_node(dyn_slot, aw);
			if (!nd.ok()) return nd.error();
			return out_edges.try_push_back(PendingEdge{nd.value(), edge_index, kInvalidIndex});
		}
		if (slot_a >= body_count || slot_b >= body_count || slot_a == slot_b) return ErrorCode::Ok;
		const bool dyn_a = motion_types[slot_a] == kDynamic;
		const bool dyn_b = motion_types[slot_b] == kDynamic;
		if (!dyn_a && !dyn_b) return ErrorCode::Ok;

		// Both endpoints dynamic: union directly and propagate wakefulness transitively.
		if (dyn_a && dyn_b) {
			const bool aw_a = active_flags[slot_a] != 0u;
			const bool aw_b = active_flags[slot_b] != 0u;
			if (!config.wake_sleeping_neighbors) {
				if (!aw_a && !aw_b) return ErrorCode::Ok;
				if (aw_a != aw_b) {
					const Result<uint32_t> n = get_or_create_node(aw_a ? slot_a : slot_b, true);
					if (!n.ok()) return n.error();
					return out_edges.try_push_back(PendingEdge{n.value(), edge_index, aw_a ? slot_b : slot_a});
				}
			}
			const Result<uint32_t> na = get_or_create_node(slot_a, aw_a);
			if (!na.ok()) return na.error();
			const Result<uint32_t> nb = get_or_create_node(slot_b, aw_b);
			if (!nb.ok()) return nb.error();
			return out_edges.try_push_back(PendingEdge{unite_nodes(na.value(), nb.value()), edge_index, kInvalidIndex});
		}

		// Exactly one dynamic endpoint: static/kinematic partner NEVER joins DSU (no bridging).
		const uint32_t dyn_slot = dyn_a ? slot_a : slot_b;
		const uint32_t other_slot = dyn_a ? slot_b : slot_a;
		const bool kin_wake = config.wake_sleeping_neighbors &&
		                      is_moving_kinematic(other_slot, motion_types, active_flags, lin_vels, ang_vels);
		if (active_flags[dyn_slot] == 0u && !kin_wake) return ErrorCode::Ok;
		const Result<uint32_t> nd = get_or_create_node(dyn_slot, true);
		if (!nd.ok()) return nd.error();
		return out_edges.try_push_back(PendingEdge{nd.value(), edge_index, other_slot});
	};

	// 2. Scan active contact manifolds and generic constraint connectivity edges (including ground-anchored joints).
	for (std::size_t i = 0u; i < contacts.size(); ++i) {
		if (contacts[i].point_count == 0u) continue;
		if (const ErrorCode err = process_edge(contacts[i].slot_a, contacts[i].slot_b, static_cast<uint32_t>(i), m_pending_contacts, false);
		    err != ErrorCode::Ok) return fail(err);
	}
	for (std::size_t i = 0u; i < constraints.size(); ++i) {
		if (const ErrorCode err = process_edge(constraints[i].slot_a, constraints[i].slot_b, static_cast<uint32_t>(i), m_pending_constraints, true);
		    err != ErrorCode::Ok) return fail(err);
	}

	const std::size_t node_count = m_dsu_parent.size();
	if (node_count == 0u) return ErrorCode::Ok;
	if (!check_err(m_root_to_raw.try_resize(node_count, kInvalidIndex))) return fail(ErrorCode::OutOfMemory);

	// 3. Wake sleeping dynamic bodies attached to awake roots and count dynamic bodies per raw island.
	std::size_t total_awake_dyn = 0u;
	auto active_flags_mut = bodies.active_flags();
	for (uint32_t node = 0u; node < static_cast<uint32_t>(node_count); ++node) {
		const uint32_t root = find_root_fast(node);
		if (m_dsu_awake[root] == 0u) continue;
		const uint32_t slot = m_dsu_slot[node];
		if (active_flags_mut[slot] == 0u) {
			(void)bodies.activate(bodies.handle_at_slot(slot));
			active_flags_mut = bodies.active_flags();
			if (const ErrorCode err = m_woken_slots.try_push_back(slot); err != ErrorCode::Ok) return fail(err);
		}
		uint32_t raw_idx = m_root_to_raw[root];
		if (raw_idx == kInvalidIndex) {
			raw_idx = static_cast<uint32_t>(m_raw_islands.size());
			RawIsland raw{};
			raw.min_dynamic_slot = slot;
			if (const ErrorCode err = m_raw_islands.try_push_back(raw); err != ErrorCode::Ok) return fail(err);
			m_root_to_raw[root] = raw_idx;
		}
		RawIsland &raw = m_raw_islands[raw_idx];
		++raw.dynamic_count;
		raw.min_dynamic_slot = std::min(raw.min_dynamic_slot, slot);
		++total_awake_dyn;
	}

	const std::size_t raw_count = m_raw_islands.size();
	if (raw_count == 0u) return ErrorCode::Ok;

	// 4. Assign pending contacts and constraints to raw islands via counting-sort CSR.
	auto count_edges = [&](const auto &pending, auto &raw_out, bool is_contact, std::size_t &total_out) noexcept -> ErrorCode {
		if (pending.empty()) {
			raw_out.clear();
			return ErrorCode::Ok;
		}
		if (const ErrorCode err = raw_out.try_resize(pending.size(), kInvalidIndex); err != ErrorCode::Ok) return err;
		for (std::size_t i = 0u; i < pending.size(); ++i) {
			const uint32_t raw_idx = m_root_to_raw[find_root_fast(pending[i].node)];
			raw_out[i] = raw_idx;
			if (raw_idx != kInvalidIndex) {
				if (is_contact) ++m_raw_islands[raw_idx].contact_count;
				else ++m_raw_islands[raw_idx].constraint_count;
				++total_out;
			}
		}
		return ErrorCode::Ok;
	};
	std::size_t total_contacts = 0u;
	std::size_t total_constraints = 0u;
	if (const ErrorCode err = count_edges(m_pending_contacts, m_pending_contact_raw, true, total_contacts); err != ErrorCode::Ok) return fail(err);
	if (const ErrorCode err = count_edges(m_pending_constraints, m_pending_constraint_raw, false, total_constraints); err != ErrorCode::Ok) return fail(err);

	uint32_t dyn_cursor = 0u, contact_cursor = 0u, constraint_cursor = 0u;
	for (std::size_t i = 0u; i < raw_count; ++i) {
		RawIsland &raw = m_raw_islands[i];
		raw.dyn_offset = dyn_cursor;
		raw.contact_offset = contact_cursor;
		raw.constraint_offset = constraint_cursor;
		dyn_cursor += raw.dynamic_count;
		contact_cursor += raw.contact_count;
		constraint_cursor += raw.constraint_count;
	}

	if (const ErrorCode err = m_raw_dyn_slots.try_resize(total_awake_dyn); err != ErrorCode::Ok) return fail(err);
	if (const ErrorCode err = m_raw_contact_edges.try_resize(total_contacts); err != ErrorCode::Ok) return fail(err);
	if (const ErrorCode err = m_raw_constraint_edges.try_resize(total_constraints); err != ErrorCode::Ok) return fail(err);
	if (const ErrorCode err = m_raw_cursors.try_resize(raw_count); err != ErrorCode::Ok) return fail(err);

	for (std::size_t i = 0u; i < raw_count; ++i) m_raw_cursors[i] = m_raw_islands[i].dyn_offset;
	for (uint32_t node = 0u; node < static_cast<uint32_t>(node_count); ++node) {
		const uint32_t raw_idx = m_root_to_raw[m_dsu_parent[node]];
		if (raw_idx != kInvalidIndex) m_raw_dyn_slots[m_raw_cursors[raw_idx]++] = m_dsu_slot[node];
	}
	auto scatter_edges = [&](const auto &raw_ids, auto &out_edges, auto get_offset) noexcept {
		if (out_edges.empty()) return;
		for (std::size_t i = 0u; i < raw_count; ++i) m_raw_cursors[i] = get_offset(m_raw_islands[i]);
		for (std::size_t i = 0u; i < raw_ids.size(); ++i) {
			const uint32_t raw_idx = raw_ids[i];
			if (raw_idx != kInvalidIndex) out_edges[m_raw_cursors[raw_idx]++] = static_cast<uint32_t>(i);
		}
	};
	scatter_edges(m_pending_contact_raw, m_raw_contact_edges, [](const RawIsland &r) noexcept { return r.contact_offset; });
	scatter_edges(m_pending_constraint_raw, m_raw_constraint_edges, [](const RawIsland &r) noexcept { return r.constraint_offset; });

	// 5. Partition connected/constrained islands ahead of free singletons, then sort deterministically.
	//    Avoids O(N log N) random-access sort across thousands of single-body free islands.
	if (const ErrorCode err = m_island_order.try_resize(raw_count); err != ErrorCode::Ok) return fail(err);
	std::size_t head = 0u;
	std::size_t tail = raw_count;
	bool free_sorted = true;
	uint32_t prev_free_slot = 0u;
	bool have_free = false;
	for (std::size_t i = 0u; i < raw_count; ++i) {
		const RawIsland &r = m_raw_islands[i];
		if (r.dynamic_count == 1u && r.contact_count == 0u && r.constraint_count == 0u) {
			if (have_free && r.min_dynamic_slot < prev_free_slot) free_sorted = false;
			prev_free_slot = r.min_dynamic_slot;
			have_free = true;
			m_island_order[--tail] = static_cast<uint32_t>(i);
		} else {
			m_island_order[head++] = static_cast<uint32_t>(i);
		}
	}
	if (head > 1u) {
		std::sort(m_island_order.begin(), m_island_order.begin() + static_cast<std::ptrdiff_t>(head), [&](uint32_t a, uint32_t b) noexcept {
			const RawIsland &ia = m_raw_islands[a];
			const RawIsland &ib = m_raw_islands[b];
			if (ia.dynamic_count != ib.dynamic_count) return ia.dynamic_count > ib.dynamic_count;
			const uint64_t wa = static_cast<uint64_t>(ia.contact_count) + static_cast<uint64_t>(ia.constraint_count);
			const uint64_t wb = static_cast<uint64_t>(ib.contact_count) + static_cast<uint64_t>(ib.constraint_count);
			if (wa != wb) return wa > wb;
			return ia.min_dynamic_slot < ib.min_dynamic_slot;
		});
	}
	const std::size_t free_count = raw_count - head;
	if (free_count > 1u) {
		auto free_begin = m_island_order.begin() + static_cast<std::ptrdiff_t>(head);
		if (free_sorted) {
			std::reverse(free_begin, m_island_order.end());
		} else {
			std::sort(free_begin, m_island_order.end(), [&](uint32_t a, uint32_t b) noexcept {
				return m_raw_islands[a].min_dynamic_slot < m_raw_islands[b].min_dynamic_slot;
			});
		}
	}

	// 6. Emit contiguous IslandSlices with deterministic internal order and exact FP64 local frames.
	if (const ErrorCode err = m_islands.try_resize(raw_count); err != ErrorCode::Ok) return fail(err);
	if (const ErrorCode err = m_island_meta.try_resize(raw_count); err != ErrorCode::Ok) return fail(err);
	if (const ErrorCode err = m_body_slots.try_reserve(total_awake_dyn); err != ErrorCode::Ok) return fail(err);
	if (const ErrorCode err = m_contact_indices.try_reserve(total_contacts); err != ErrorCode::Ok) return fail(err);
	if (const ErrorCode err = m_constraint_indices.try_reserve(total_constraints); err != ErrorCode::Ok) return fail(err);

	auto track_non_dyn = [&](uint32_t nd_slot) noexcept -> ErrorCode {
		if (nd_slot != kInvalidIndex && m_non_dyn_stamp[nd_slot] != m_non_dyn_cur_stamp) {
			m_non_dyn_stamp[nd_slot] = m_non_dyn_cur_stamp;
			return m_island_non_dyn_scratch.try_push_back(nd_slot);
		}
		return ErrorCode::Ok;
	};

	for (uint32_t out_id = 0u; out_id < static_cast<uint32_t>(raw_count); ++out_id) {
		const RawIsland &raw = m_raw_islands[m_island_order[out_id]];
		const uint32_t body_offset = static_cast<uint32_t>(m_body_slots.size());
		const uint32_t contact_offset = static_cast<uint32_t>(m_contact_indices.size());
		const uint32_t constraint_offset = static_cast<uint32_t>(m_constraint_indices.size());

		if (raw.dynamic_count == 1u && raw.contact_count == 0u && raw.constraint_count == 0u) {
			const uint32_t slot = m_raw_dyn_slots[raw.dyn_offset];
			if (const ErrorCode err = m_body_slots.try_push_back(slot); err != ErrorCode::Ok) return fail(err);
			island_ids[slot] = out_id;
			matter::IslandSlice &slice = m_islands[out_id];
			slice.island_id = out_id;
			slice.body_offset = body_offset;
			slice.body_count = 1u;
			slice.contact_offset = contact_offset;
			slice.contact_count = 0u;
			slice.constraint_offset = constraint_offset;
			slice.constraint_count = 0u;
			slice.origin_pos = positions[slot];
			slice.origin_vel = lin_vels[slot];
			m_island_meta[out_id] = IslandMeta{1u};
			continue;
		}

		for (uint32_t k = 0u; k < raw.dynamic_count; ++k) {
			if (const ErrorCode err = m_body_slots.try_push_back(m_raw_dyn_slots[raw.dyn_offset + k]); err != ErrorCode::Ok) return fail(err);
		}
		if (raw.dynamic_count > 1u) {
			std::sort(m_body_slots.begin() + body_offset, m_body_slots.begin() + body_offset + raw.dynamic_count);
		}

		uint32_t non_dyn_count = 0u;
		if (raw.contact_count > 0u || raw.constraint_count > 0u) {
			advance_non_dyn_stamp();
			m_island_non_dyn_scratch.clear();
			for (uint32_t k = 0u; k < raw.contact_count; ++k) {
				const PendingEdge &pe = m_pending_contacts[m_raw_contact_edges[raw.contact_offset + k]];
				if (const ErrorCode err = track_non_dyn(pe.non_dyn_slot); err != ErrorCode::Ok) return fail(err);
				if (const ErrorCode err = m_contact_indices.try_push_back(pe.edge_index); err != ErrorCode::Ok) return fail(err);
			}
			for (uint32_t k = 0u; k < raw.constraint_count; ++k) {
				const PendingEdge &pe = m_pending_constraints[m_raw_constraint_edges[raw.constraint_offset + k]];
				if (const ErrorCode err = track_non_dyn(pe.non_dyn_slot); err != ErrorCode::Ok) return fail(err);
				if (const ErrorCode err = m_constraint_indices.try_push_back(constraints[pe.edge_index].constraint_index); err != ErrorCode::Ok) return fail(err);
			}
			if (m_island_non_dyn_scratch.size() > 1u) {
				std::sort(m_island_non_dyn_scratch.begin(), m_island_non_dyn_scratch.end());
			}
			non_dyn_count = static_cast<uint32_t>(m_island_non_dyn_scratch.size());
			for (const uint32_t nd_slot : m_island_non_dyn_scratch) {
				if (const ErrorCode err = m_body_slots.try_push_back(nd_slot); err != ErrorCode::Ok) return fail(err);
			}
		}

		// Exact FP64 island frame: anchor SpacePos + mean relative offset, mass-weighted origin_vel.
		const matter::SpacePos anchor_pos = positions[m_body_slots[body_offset]];
		math::SimdDVec3 sum_rel_pos = math::SimdDVec3::zero();
		math::SimdDVec3 sum_momentum = math::SimdDVec3::zero();
		math::SimdDVec3 sum_vel = math::SimdDVec3::zero();
		double sum_mass = 0.0;
		for (uint32_t k = 0u; k < raw.dynamic_count; ++k) {
			const uint32_t slot = m_body_slots[body_offset + k];
			island_ids[slot] = out_id;
			if (k > 0u) sum_rel_pos += positions[slot] - anchor_pos;
			const math::SimdDVec3 v = lin_vels[slot];
			sum_vel += v;
			const double inv_m = static_cast<double>(inv_masses[slot]);
			if (inv_m > 0.0) {
				const double m = 1.0 / inv_m;
				sum_momentum += v * m;
				sum_mass += m;
			}
		}

		const double inv_dyn_count = 1.0 / static_cast<double>(raw.dynamic_count);
		matter::IslandSlice &slice = m_islands[out_id];
		slice.island_id = out_id;
		slice.body_offset = body_offset;
		slice.body_count = raw.dynamic_count + non_dyn_count;
		slice.contact_offset = contact_offset;
		slice.contact_count = raw.contact_count;
		slice.constraint_offset = constraint_offset;
		slice.constraint_count = raw.constraint_count;
		slice.origin_pos = (raw.dynamic_count > 1u) ? anchor_pos.translated(sum_rel_pos * inv_dyn_count) : anchor_pos;
		slice.origin_vel = (sum_mass > 0.0) ? (sum_momentum / sum_mass) : (sum_vel * inv_dyn_count);
		m_island_meta[out_id] = IslandMeta{raw.dynamic_count};
	}

	return ErrorCode::Ok;
}

uint32_t IslandBuilder::update_island_sleep(
	matter::BodyStore &bodies,
	float dt,
	const IslandBuildConfig &config,
	const matter::ReferenceFrameTree *frames) noexcept {
	if (!config.allow_sleep || !std::isfinite(dt) || dt <= 0.0f) {
		return 0u;
	}

	const double lin_thresh = static_cast<double>(std::max(0.0f, config.sleep_linear_threshold));
	const double ang_thresh = static_cast<double>(std::max(0.0f, config.sleep_angular_threshold));
	const double lin_thresh_sq = lin_thresh * lin_thresh;
	const double ang_thresh_sq = ang_thresh * ang_thresh;
	const float time_before_sleep = std::max(0.0f, config.time_before_sleep);

	const auto positions = bodies.positions();
	const auto lin_vels = bodies.linear_velocities();
	const auto ang_vels = bodies.angular_velocities();
	const auto motion_types = bodies.motion_types();
	const auto can_sleep_flags = bodies.can_sleep_flags();
	const auto body_frames = bodies.frames();
	auto sleep_timers = bodies.sleep_timers();
	auto island_ids = bodies.island_ids();

	const uint8_t kKinematic = static_cast<uint8_t>(matter::MotionType::Kinematic);
	const uint8_t kStatic = static_cast<uint8_t>(matter::MotionType::Static);

	uint32_t slept_islands = 0u;
	for (std::size_t i = 0u; i < m_islands.size(); ++i) {
		matter::IslandSlice &island = m_islands[i];
		if (island.sleeping) {
			continue;
		}
		const uint32_t dyn_count = m_island_meta[i].dynamic_count;
		if (dyn_count == 0u) {
			continue;
		}
		bool any_no_sleep = false;
		for (uint32_t k = 0u; k < dyn_count; ++k) {
			const uint32_t slot = m_body_slots[island.body_offset + k];
			if (slot < can_sleep_flags.size() && can_sleep_flags[slot] == 0u) {
				any_no_sleep = true;
				break;
			}
		}
		if (any_no_sleep) {
			for (uint32_t k = 0u; k < dyn_count; ++k) {
				sleep_timers[m_body_slots[island.body_offset + k]] = 0.0f;
			}
			continue;
		}

		// Free-coasting dynamic bodies without contacts/constraints must not falsely freeze.
		if (!config.allow_free_body_sleep && island.contact_count == 0u && island.constraint_count == 0u) {
			for (uint32_t k = 0u; k < dyn_count; ++k) {
				sleep_timers[m_body_slots[island.body_offset + k]] = 0.0f;
			}
			continue;
		}

		const uint32_t non_dyn_count = island.body_count - dyn_count;
		const uint32_t non_dyn_begin = island.body_offset + dyn_count;

		bool all_quiet = true;
		for (uint32_t k = 0u; k < dyn_count && all_quiet; ++k) {
			const uint32_t slot = m_body_slots[island.body_offset + k];
			const math::SimdDVec3 v = lin_vels[slot];
			const math::SimdDVec3 w = ang_vels[slot];

			// Compare against attached frame velocity when present, else island co-moving frame.
			bool rel_quiet = within_sleep_threshold(v, w, island.origin_vel, math::SimdDVec3::zero(), lin_thresh_sq, ang_thresh_sq);
			if (!rel_quiet && frames != nullptr) {
				if (const FrameHandle fh = body_frames[slot]; fh.is_valid()) {
					if (const Result<matter::FrameWorldState> ws_res = frames->world_state(fh); ws_res.ok()) {
						const matter::FrameWorldState &ws = ws_res.value();
						const math::SimdDVec3 omega_w = ws.orientation.rotate(ws.omega_local);
						const math::SimdDVec3 v_frame = ws.vel + math::SimdDVec3::cross(omega_w, positions[slot] - ws.origin);
						rel_quiet = within_sleep_threshold(v - v_frame, w - omega_w, math::SimdDVec3::zero(), math::SimdDVec3::zero(), lin_thresh_sq, ang_thresh_sq);
					}
				}
			}
			if (!rel_quiet) {
				// Allow co-rotating stacks on a moving static/kinematic frame if every support matches below.
				if (non_dyn_count == 0u) {
					all_quiet = false;
					break;
				}
				bool matched_moving_support = false;
				for (uint32_t j = 0u; j < non_dyn_count; ++j) {
					const uint32_t nd = m_body_slots[non_dyn_begin + j];
					if ((motion_types[nd] == kKinematic || motion_types[nd] == kStatic) &&
					    (ang_vels[nd].length_sq() > 0.0 || lin_vels[nd].length_sq() > 0.0)) {
						const math::SimdDVec3 r = positions[slot] - positions[nd];
						const math::SimdDVec3 ref_v = lin_vels[nd] + math::SimdDVec3::cross(ang_vels[nd], r);
						if (within_sleep_threshold(v, w, ref_v, ang_vels[nd], lin_thresh_sq, ang_thresh_sq)) {
							matched_moving_support = true;
						}
					}
				}
				if (!matched_moving_support) {
					all_quiet = false;
					break;
				}
			}

			// Also ensure dynamic bodies are not sliding/spinning relative to static (incl. frame-attached) or kinematic supports.
			for (uint32_t j = 0u; j < non_dyn_count; ++j) {
				const uint32_t nd = m_body_slots[non_dyn_begin + j];
				if (motion_types[nd] == kStatic || motion_types[nd] == kKinematic) {
					const math::SimdDVec3 r = positions[slot] - positions[nd];
					const math::SimdDVec3 ref_v = lin_vels[nd] + math::SimdDVec3::cross(ang_vels[nd], r);
					if (!within_sleep_threshold(v, w, ref_v, ang_vels[nd], lin_thresh_sq, ang_thresh_sq)) {
						all_quiet = false;
						break;
					}
				}
			}
		}

		if (!all_quiet) {
			for (uint32_t k = 0u; k < dyn_count; ++k) {
				sleep_timers[m_body_slots[island.body_offset + k]] = 0.0f;
			}
			continue;
		}

		float min_timer = std::numeric_limits<float>::infinity();
		for (uint32_t k = 0u; k < dyn_count; ++k) {
			const uint32_t slot = m_body_slots[island.body_offset + k];
			const float next_timer = sleep_timers[slot] + dt;
			sleep_timers[slot] = next_timer;
			min_timer = std::min(min_timer, next_timer);
		}

		if (min_timer >= time_before_sleep) {
			island.sleeping = true;
			for (uint32_t k = 0u; k < dyn_count; ++k) {
				const uint32_t slot = m_body_slots[island.body_offset + k];
				sleep_timers[slot] = 0.0f;
				island_ids[slot] = kInvalidIndex;
				(void)bodies.deactivate(bodies.handle_at_slot(slot));
			}
			++slept_islands;
		}
	}

	return slept_islands;
}

uint32_t IslandBuilder::active_island_count() const noexcept {
	uint32_t count = 0u;
	for (const matter::IslandSlice &island : m_islands) {
		if (!island.sleeping) {
			++count;
		}
	}
	return count;
}

uint32_t IslandBuilder::dynamic_body_count(uint32_t island_index) const noexcept {
	if (island_index >= m_island_meta.size()) {
		return 0u;
	}
	return m_island_meta[island_index].dynamic_count;
}

uint32_t propagate_wake_flood_fill(
	matter::BodyStore &bodies,
	const geom::ShapeStore &shapes,
	const spatial::SpaceBroadphase &broadphase,
	core::AlignedBuffer<uint32_t> &wake_queue,
	std::span<const uint32_t> seed_slots,
	double pad) noexcept {
	const std::size_t body_count = bodies.size();
	if (body_count == 0u || seed_slots.empty()) {
		return 0u;
	}
	const auto motion_types = bodies.motion_types();
	const auto active_flags = bodies.active_flags();
	const auto inv_masses = bodies.inv_masses();
	const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);

	bool any_sleeping_dynamic = false;
	for (std::size_t s = 0u; s < body_count; ++s) {
		if (active_flags[s] == 0u && motion_types[s] == kDynamic && inv_masses[s] > 0.0f) {
			any_sleeping_dynamic = true;
			break;
		}
	}
	if (!any_sleeping_dynamic) {
		return 0u;
	}

	const auto positions = bodies.positions();
	const auto rotations = bodies.rotations();
	const auto body_shapes = bodies.shapes();
	const auto layers = bodies.layers();
	const auto masks = bodies.masks();
	const double safe_pad = (std::isfinite(pad) && pad > 0.0) ? pad : 0.0;

	wake_queue.clear();
	for (const uint32_t s : seed_slots) {
		if (s < body_count && motion_types[s] == kDynamic && active_flags[s] != 0u) {
			(void)wake_queue.try_push_back(s);
		}
	}

	uint32_t woken = 0u;
	std::size_t head = 0u;
	while (head < wake_queue.size()) {
		const uint32_t cur = wake_queue[head++];
		const geom::ShapeRecord *rec = shapes.find(body_shapes[cur]);
		if (rec == nullptr || rec->kind == geom::ShapeKind::Empty || rec->kind == geom::ShapeKind::Plane) {
			continue;
		}
		spatial::SpaceBounds qb = spatial::SpaceBounds::from_local_bounds(
			positions[cur], rotations[cur], rec->local_bounds);
		if (!qb.is_valid()) {
			continue;
		}
		qb.half_extents += math::SimdDVec3::splat(safe_pad);
		const CollisionMask bit_cur = (layers[cur] < 64u) ? (1ull << layers[cur]) : 0ull;
		const spatial::QueryFilter filter{masks[cur], BodyHandle::invalid(), false, true, false};
		broadphase.query_aabb(qb, filter, [&](uint32_t nb) noexcept {
			if (nb >= body_count || nb == cur || active_flags[nb] != 0u ||
			    motion_types[nb] != kDynamic || inv_masses[nb] <= 0.0f) {
				return;
			}
			const CollisionMask bit_nb = (layers[nb] < 64u) ? (1ull << layers[nb]) : 0ull;
			if ((masks[cur] & bit_nb) == 0ull || (masks[nb] & bit_cur) == 0ull) {
				return;
			}
			if (bodies.activate(bodies.handle_at_slot(nb))) {
				++woken;
				(void)wake_queue.try_push_back(nb);
			}
		});
	}
	return woken;
}

} // namespace boil::world

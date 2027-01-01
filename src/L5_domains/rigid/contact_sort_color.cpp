// Boil Physics Engine — Layer 5A Contact Bottom-Up Radix Sort & Color-First Planner
// SPDX-License-Identifier: MIT

#include "L5_domains/rigid/contact_sort_color.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace boil::rigid {

namespace {

inline constexpr uint32_t kRadixBuckets = 2048u; // 11-bit radix (8 KB histogram fits L1D)
inline constexpr uint32_t kSmallSortThreshold = 64u;

struct RadixPassDesc {
	uint8_t field = 0u; // 0=local_b, 1=local_a, 2=h_key
	uint8_t shift = 0u;
	uint16_t buckets = 0u;
	uint32_t mask = 0u;
};

inline constexpr uint32_t kMaxPasses = 9u; // 3 x (11, 11, 10) bits across (local_b, local_a, h_key)
inline constexpr RadixPassDesc kAllPasses[kMaxPasses] = {
	{0u, 0u,  2048u, 0x7FFu}, {0u, 11u, 2048u, 0x7FFu}, {0u, 22u, 1024u, 0x3FFu},
	{1u, 0u,  2048u, 0x7FFu}, {1u, 11u, 2048u, 0x7FFu}, {1u, 22u, 1024u, 0x3FFu},
	{2u, 0u,  2048u, 0x7FFu}, {2u, 11u, 2048u, 0x7FFu}, {2u, 22u, 1024u, 0x3FFu},
};

} // namespace

void radix_sort_height_keys(
	std::vector<HeightOrderKey> &keys,
	std::vector<HeightOrderKey> &scratch,
	uint32_t diff_b,
	uint32_t diff_a,
	uint32_t diff_h) noexcept
{
	const uint32_t n = static_cast<uint32_t>(keys.size());
	if (n <= 1u) {
		return;
	}
	if (n <= kSmallSortThreshold) {
		std::sort(keys.begin(), keys.end(), [](const HeightOrderKey &l, const HeightOrderKey &r) noexcept {
			if (l.h_key != r.h_key) { return l.h_key < r.h_key; }
			if (l.local_a != r.local_a) { return l.local_a < r.local_a; }
			if (l.local_b != r.local_b) { return l.local_b < r.local_b; }
			return l.manifold_idx < r.manifold_idx;
		});
		return;
	}

	const uint32_t diffs[3] = {diff_b, diff_a, diff_h};
	RadixPassDesc active[kMaxPasses];
	uint32_t active_count = 0u;
	for (uint32_t p = 0u; p < kMaxPasses; ++p) {
		const RadixPassDesc &pd = kAllPasses[p];
		if (((diffs[pd.field] >> pd.shift) & pd.mask) != 0u) {
			active[active_count++] = pd;
		}
	}
	if (active_count == 0u) {
		return;
	}

	// Build histograms for ONLY the active 11/10-bit lanes in a single linear pass.
	// Note: up to 5 active passes for typical scenes = 40 KB (fits inside 64 KB L1D).
	uint32_t hist_storage[kMaxPasses][kRadixBuckets];
	for (uint32_t a = 0u; a < active_count; ++a) {
		std::memset(hist_storage[a], 0, static_cast<std::size_t>(active[a].buckets) * sizeof(uint32_t));
	}

	const HeightOrderKey *const init_data = keys.data();
	if (active_count == 5u &&
	    active[0].field == 0u && active[0].shift == 0u &&
	    active[1].field == 1u && active[1].shift == 0u &&
	    active[2].field == 2u && active[2].shift == 0u &&
	    active[3].field == 2u && active[3].shift == 11u &&
	    active[4].field == 2u && active[4].shift == 22u)
	{
		// Fast unrolled histogram path for scenes with body_count <= 2048.
		uint32_t *const h0 = hist_storage[0];
		uint32_t *const h1 = hist_storage[1];
		uint32_t *const h2 = hist_storage[2];
		uint32_t *const h3 = hist_storage[3];
		uint32_t *const h4 = hist_storage[4];
		for (uint32_t i = 0u; i < n; ++i) {
			const HeightOrderKey &k = init_data[i];
			const uint32_t hk = k.h_key;
			++h0[k.local_b & 0x7FFu];
			++h1[k.local_a & 0x7FFu];
			++h2[hk & 0x7FFu];
			++h3[(hk >> 11u) & 0x7FFu];
			++h4[(hk >> 22u) & 0x3FFu];
		}
	} else {
		for (uint32_t i = 0u; i < n; ++i) {
			const HeightOrderKey &k = init_data[i];
			const uint32_t vals[3] = {k.local_b, k.local_a, k.h_key};
			for (uint32_t a = 0u; a < active_count; ++a) {
				const RadixPassDesc &pd = active[a];
				++hist_storage[a][(vals[pd.field] >> pd.shift) & pd.mask];
			}
		}
	}

	scratch.resize(n);
	std::vector<HeightOrderKey> *src = &keys;
	std::vector<HeightOrderKey> *dst = &scratch;

	for (uint32_t a = 0u; a < active_count; ++a) {
		const RadixPassDesc &pd = active[a];
		uint32_t *const h = hist_storage[a];
		uint32_t offset = 0u;
		for (uint32_t b = 0u; b < pd.buckets; ++b) {
			const uint32_t c = h[b];
			h[b] = offset;
			offset += c;
		}

		const HeightOrderKey *const s_ptr = src->data();
		HeightOrderKey *const d_ptr = dst->data();
		const uint32_t shift = pd.shift;
		const uint32_t mask = pd.mask;
		if (pd.field == 0u) {
			for (uint32_t i = 0u; i < n; ++i) { d_ptr[h[(s_ptr[i].local_b >> shift) & mask]++] = s_ptr[i]; }
		} else if (pd.field == 1u) {
			for (uint32_t i = 0u; i < n; ++i) { d_ptr[h[(s_ptr[i].local_a >> shift) & mask]++] = s_ptr[i]; }
		} else {
			for (uint32_t i = 0u; i < n; ++i) { d_ptr[h[(s_ptr[i].h_key >> shift) & mask]++] = s_ptr[i]; }
		}
		std::swap(src, dst);
	}

	if (src != &keys) {
		keys.swap(scratch);
	}
}

void build_bottom_up_keys(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const spatial::ContactManifold> manifolds,
	bool has_gravity,
	const math::SimdVec3 &up,
	std::vector<HeightOrderKey> &out_keys,
	uint32_t *out_diff_b,
	uint32_t *out_diff_a,
	uint32_t *out_diff_h) noexcept
{
	const uint32_t body_count = static_cast<uint32_t>(bodies.size());
	const uint32_t manifold_count = static_cast<uint32_t>(manifolds.size());
	out_keys.clear();
	if (manifold_count == 0u || body_count == 0u) {
		if (out_diff_b != nullptr) { *out_diff_b = 0u; }
		if (out_diff_a != nullptr) { *out_diff_a = 0u; }
		if (out_diff_h != nullptr) { *out_diff_h = 0u; }
		return;
	}
	out_keys.reserve(manifold_count);

	uint32_t or_b = 0u, and_b = 0xFFFF'FFFFu;
	uint32_t or_a = 0u, and_a = 0xFFFF'FFFFu;
	uint32_t or_h = 0u, and_h = 0xFFFF'FFFFu;

	const matter::LocalSolverBody *const b_ptr = bodies.data();
	const spatial::ContactManifold *const m_ptr = manifolds.data();
	for (uint32_t mi = 0u; mi < manifold_count; ++mi) {
		if (mi + 4u < manifold_count) {
			__builtin_prefetch(&m_ptr[mi + 4u], 0, 1);
		}
		const spatial::ContactManifold &m = m_ptr[mi];
		if (m.point_count == 0u || m.slot_a >= body_count || m.slot_b >= body_count || m.slot_a == m.slot_b) {
			continue;
		}
		const matter::LocalSolverBody &ba = b_ptr[m.slot_a];
		const matter::LocalSolverBody &bb = b_ptr[m.slot_b];
		const bool a_dyn = ba.is_dynamic();
		const bool b_dyn = bb.is_dynamic();
		if (!a_dyn && !b_dyn) {
			continue;
		}

		uint32_t h_key = 0u;
		if (has_gravity) {
			const float ha = math::SimdVec3::dot(ba.pos, up);
			const float hb = math::SimdVec3::dot(bb.pos, up);
			// Use pair midpoint height for dynamic-dynamic edges and the dynamic body's height
			// for static/kinematic edges so giant walls/floors never skew bottom-up layer order.
			const float h = (a_dyn && b_dyn) ? (0.5f * (ha + hb)) : (a_dyn ? ha : hb);
			h_key = float_to_sortable_u32(h);
			or_h |= h_key; and_h &= h_key;
		}
		or_a |= m.slot_a; and_a &= m.slot_a;
		or_b |= m.slot_b; and_b &= m.slot_b;
		out_keys.push_back(HeightOrderKey{h_key, m.slot_a, m.slot_b, mi});
	}

	if (out_keys.empty()) {
		if (out_diff_b != nullptr) { *out_diff_b = 0u; }
		if (out_diff_a != nullptr) { *out_diff_a = 0u; }
		if (out_diff_h != nullptr) { *out_diff_h = 0u; }
		return;
	}
	if (out_diff_b != nullptr) { *out_diff_b = or_b ^ and_b; }
	if (out_diff_a != nullptr) { *out_diff_a = or_a ^ and_a; }
	if (out_diff_h != nullptr) { *out_diff_h = has_gravity ? (or_h ^ and_h) : 0u; }
}

ColorFirstPlan build_color_first_plan(
	std::span<const matter::LocalSolverBody> bodies,
	std::span<const spatial::ContactManifold> manifolds,
	bool has_gravity,
	const math::SimdVec3 &up,
	bool color_split,
	LargeIslandSplitter &splitter,
	ContactSortColorScratch &scratch) noexcept
{
	ColorFirstPlan plan{};
	build_bottom_up_keys(
		bodies, manifolds, has_gravity, up, scratch.keys,
		&scratch.diff_b, &scratch.diff_a, &scratch.diff_h);
	const uint32_t valid_count = static_cast<uint32_t>(scratch.keys.size());
	plan.valid_count = valid_count;
	if (valid_count == 0u) {
		scratch.color_to_manifold.clear();
		scratch.bu_to_color.clear();
		return plan;
	}

	if (has_gravity && valid_count > 1u) {
		radix_sort_height_keys(
			scratch.keys, scratch.keys_scratch, scratch.diff_b, scratch.diff_a, scratch.diff_h);
	}

	scratch.color_to_manifold.resize(valid_count);
	if (!color_split) {
		scratch.bu_to_color.clear();
		for (uint32_t i = 0u; i < valid_count; ++i) {
			scratch.color_to_manifold[i] = scratch.keys[i].manifold_idx;
		}
		return plan;
	}

	scratch.edges.resize(valid_count);
	const HeightOrderKey *const k_ptr = scratch.keys.data();
	LargeIslandSplitter::EdgeRef *const e_ptr = scratch.edges.data();
	for (uint32_t i = 0u; i < valid_count; ++i) {
		e_ptr[i] = LargeIslandSplitter::EdgeRef{k_ptr[i].local_a, k_ptr[i].local_b};
	}

	splitter.split(bodies, scratch.edges);

	plan.active_batch_count = 0u;
	plan.max_batch_count = 0u;
	for (const LargeIslandSplitter::BatchRange &b : splitter.parallel_batches()) {
		if (b.count == 0u) {
			continue;
		}
		plan.batches[plan.active_batch_count++] = b;
		plan.max_batch_count = std::max(plan.max_batch_count, b.count);
	}
	plan.serial_batch = splitter.serial_batch();

	const std::span<const uint32_t> order = splitter.reordered_indices();
	uint32_t *const c2m = scratch.color_to_manifold.data();
	if (has_gravity) {
		scratch.bu_to_color.resize(valid_count);
		uint32_t *const bu2c = scratch.bu_to_color.data();
		for (uint32_t k = 0u; k < valid_count; ++k) {
			const uint32_t bu_idx = order[k];
			c2m[k] = k_ptr[bu_idx].manifold_idx;
			bu2c[bu_idx] = k;
		}
	} else {
		scratch.bu_to_color.clear();
		for (uint32_t k = 0u; k < valid_count; ++k) {
			c2m[k] = k_ptr[order[k]].manifold_idx;
		}
	}

	plan.colored = true;
	return plan;
}

} // namespace boil::rigid

// Boil Physics Engine — Layer 2 Parallel BVH4 Packed Morton Build & Subtree Refit
// SPDX-License-Identifier: MIT

#include "L2_geometry/bvh4_parallel.hpp"

#include "L1_substrate/job_scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <utility>

namespace boil::geom::bvh4_detail {

namespace {

inline constexpr uint32_t kMinParallelBuildItems = 512u;
inline constexpr uint32_t kMinParallelRefitItems = 512u;
inline constexpr uint32_t kMinParallelRefitNodes = 32u;
inline constexpr uint32_t kTargetRefitMinSubtrees = 16u;
inline constexpr uint32_t kTargetRefitMaxSubtrees = 64u;

struct Range {
	uint32_t begin;
	uint32_t end;
};

struct TopEntry {
	uint32_t code;
	uint32_t begin;
	uint32_t end;
	uint32_t bucket;
	bool is_internal;
};

[[nodiscard]] inline uint32_t split_top_entries(
	const TopEntry *entries,
	uint32_t begin,
	uint32_t end) noexcept {
	const uint32_t first = entries[begin].code;
	const uint32_t last = entries[end - 1u].code;
	if (first == last) {
		return begin + ((end - begin) >> 1u);
	}
	const uint32_t split_bit = static_cast<uint32_t>(std::bit_width(first ^ last)) - 1u;
	const uint32_t split_mask = 1u << split_bit;
	uint32_t lo = begin;
	uint32_t hi = end - 1u;
	while (lo + 1u < hi) {
		const uint32_t mid = lo + ((hi - lo) >> 1u);
		if ((entries[mid].code & split_mask) == 0u) {
			lo = mid;
		} else {
			hi = mid;
		}
	}
	return hi;
}

/// Captures a depth-2/3 frontier of disjoint internal subtrees for zero-atomic parallel refit.
void capture_refit_frontier(
	std::span<const Bvh4Node> nodes,
	core::AlignedBuffer<Bvh4Tree::RefitSubtree, 16> &out_subtrees,
	core::AlignedBuffer<uint32_t, 16> &out_top_nodes) noexcept {
	out_subtrees.clear();
	out_top_nodes.clear();
	if (nodes.size() < kMinParallelRefitNodes) {
		return;
	}

	uint32_t frontier[kTargetRefitMaxSubtrees * 2u] = {};
	uint32_t f_count = 0u;
	frontier[f_count++] = 0u;
	uint32_t top_buf[kTargetRefitMaxSubtrees * 2u] = {};
	uint32_t t_count = 0u;

	// Expand BFS level-by-level up to depth 3 (at most 64 subtree roots).
	for (uint32_t depth = 0u; depth < 3u; ++depth) {
		if (depth >= 2u && f_count >= kTargetRefitMinSubtrees) {
			break;
		}
		uint32_t next_frontier[kTargetRefitMaxSubtrees * 2u] = {};
		uint32_t n_count = 0u;
		bool can_expand = false;

		for (uint32_t i = 0u; i < f_count; ++i) {
			const uint32_t ni = frontier[i];
			const Bvh4Node &node = nodes[ni];
			for (uint32_t l = 0u; l < 4u; ++l) {
				if (node.counts[l] == 0u && node.children[l] != kInvalidIndex) {
					can_expand = true;
					break;
				}
			}
			if (can_expand) {
				break;
			}
		}
		if (!can_expand) {
			break;
		}

		// Record every node at the current level into top_buf before expanding its internal children.
		for (uint32_t i = 0u; i < f_count; ++i) {
			const uint32_t ni = frontier[i];
			const Bvh4Node &node = nodes[ni];
			bool has_internal = false;
			for (uint32_t l = 0u; l < 4u; ++l) {
				if (node.counts[l] == 0u && node.children[l] != kInvalidIndex) {
					has_internal = true;
					if (n_count < kTargetRefitMaxSubtrees) {
						next_frontier[n_count++] = node.children[l];
					} else {
						// Too many children for our bounded frontier: abort deeper expansion.
						out_subtrees.clear();
						out_top_nodes.clear();
						return;
					}
				}
			}
			if (has_internal) {
				top_buf[t_count++] = ni;
			} else {
				// Leaf-only internal node stays in next_frontier as a single-node subtree.
				if (n_count < kTargetRefitMaxSubtrees) {
					next_frontier[n_count++] = ni;
				} else {
					out_subtrees.clear();
					out_top_nodes.clear();
					return;
				}
			}
		}

		if (n_count == 0u) {
			break;
		}
		std::copy_n(next_frontier, n_count, frontier);
		f_count = n_count;
	}

	if (f_count < 2u) {
		return;
	}
	if (out_subtrees.try_resize(f_count) != ErrorCode::Ok ||
	    out_top_nodes.try_resize(t_count) != ErrorCode::Ok) {
		out_subtrees.clear();
		out_top_nodes.clear();
		return;
	}
	for (uint32_t i = 0u; i < f_count; ++i) {
		out_subtrees[i] = Bvh4Tree::RefitSubtree{frontier[i], 0u, 0u};
	}
	// Store top nodes in reverse BFS order so children are always refitted before parents.
	for (uint32_t i = 0u; i < t_count; ++i) {
		out_top_nodes[i] = top_buf[t_count - 1u - i];
	}
}

} // namespace

Result<void> build_fast_dynamic_impl(
	std::span<const LocalBounds> item_bounds,
	Bvh4BuildScratch &scratch,
	uint32_t max_leaf_items,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier,
	core::AlignedBuffer<Bvh4Node, BOIL_CACHE_LINE_SIZE> &out_nodes,
	core::AlignedBuffer<uint32_t, BOIL_SIMD_ALIGN> &out_item_indices,
	core::AlignedBuffer<Bvh4Tree::RefitSubtree, 16> &out_refit_subtrees,
	core::AlignedBuffer<uint32_t, 16> &out_refit_top_nodes,
	LocalBounds &out_root_bounds,
	float &out_build_sah,
	uint32_t &out_max_depth) noexcept {
	const uint32_t item_count = static_cast<uint32_t>(item_bounds.size());
	if (out_item_indices.try_resize(item_count) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}

	if (item_count <= max_leaf_items) {
		LocalBounds root_bounds = LocalBounds::empty();
		for (uint32_t i = 0u; i < item_count; ++i) {
			const LocalBounds &b = item_bounds[i];
			if (b.is_valid()) {
				if (!is_finite_bounds(b)) {
					return ErrorCode::InvalidArgument;
				}
				root_bounds.expand(b);
			}
			out_item_indices[i] = i;
		}
		if (out_nodes.try_resize(1u) != ErrorCode::Ok) {
			return ErrorCode::OutOfMemory;
		}
		reset_node_empty(out_nodes[0u]);
		set_node_lane(out_nodes[0u], 0u, root_bounds, 0u, item_count);
		out_root_bounds = root_bounds;
		out_build_sah = safe_surface_area(root_bounds);
		out_max_depth = 1u;
		return Result<void>::success();
	}

	if (scratch.packed_morton.try_resize(item_count) != ErrorCode::Ok ||
	    scratch.packed_morton_tmp.try_resize(item_count) != ErrorCode::Ok ||
	    scratch.build_stack.try_reserve(128u) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}

	const uint32_t workers = (scheduler != nullptr) ? (1u + scheduler->active_worker_count(tier)) : 1u;
	const uint32_t par_threshold = std::max(kMinParallelBuildItems, workers * 32u);
	const bool use_parallel = (scheduler != nullptr) && (workers > 1u) && (item_count >= par_threshold);

	if (!use_parallel) {
		LocalBounds root_bounds = LocalBounds::empty();
		LocalBounds c2_bounds = LocalBounds::empty();
		for (uint32_t i = 0u; i < item_count; ++i) {
			const LocalBounds &b = item_bounds[i];
			if (b.is_valid()) {
				if (!is_finite_bounds(b)) {
					return ErrorCode::InvalidArgument;
				}
				root_bounds.expand(b);
				c2_bounds.expand(b.min + b.max);
			}
		}

		float c_min_x = 0.0f, c_min_y = 0.0f, c_min_z = 0.0f;
		float scale_x = 0.0f, scale_y = 0.0f, scale_z = 0.0f;
		if (c2_bounds.is_valid()) {
			c_min_x = c2_bounds.min.x();
			c_min_y = c2_bounds.min.y();
			c_min_z = c2_bounds.min.z();
			const math::SimdVec3 ext = c2_bounds.max - c2_bounds.min;
			scale_x = (ext.x() > 1.0e-7f) ? (1023.0f / ext.x()) : 0.0f;
			scale_y = (ext.y() > 1.0e-7f) ? (1023.0f / ext.y()) : 0.0f;
			scale_z = (ext.z() > 1.0e-7f) ? (1023.0f / ext.z()) : 0.0f;
		}

		uint64_t *packed = scratch.packed_morton.data();
		uint64_t *packed_tmp = scratch.packed_morton_tmp.data();
		for (uint32_t i = 0u; i < item_count; ++i) {
			const LocalBounds &b = item_bounds[i];
			const uint32_t code = b.is_valid()
				? compute_morton_30(b, c_min_x, c_min_y, c_min_z, scale_x, scale_y, scale_z)
				: 0u;
			packed[i] = pack_morton_item(code, i);
		}
		sort_packed_morton_u64(packed, packed_tmp, item_count);

		uint32_t *idx_out = out_item_indices.data();
		for (uint32_t i = 0u; i < item_count; ++i) {
			idx_out[i] = unpack_item_index(packed[i]);
		}

		uint32_t max_depth = 0u;
		if (!build_morton_subtree(packed, 0u, item_count, max_leaf_items, out_nodes, scratch.build_stack, max_depth)) {
			return ErrorCode::OutOfMemory;
		}
		out_build_sah = refit_nodes_and_sah(out_nodes.span(), out_item_indices.span(), item_bounds);
		out_root_bounds = compute_node_bounds(out_nodes[0u]);
		out_max_depth = max_depth;
		capture_refit_frontier(out_nodes.span(), out_refit_subtrees, out_refit_top_nodes);
		return Result<void>::success();
	}

	// Parallel top-6-bit MSD Morton build: <= 64 disjoint L1-resident subtrees, zero atomics.
	const uint32_t target_chunks = std::min(item_count, std::max(1u, workers * 2u));
	const uint32_t grain = (item_count + target_chunks - 1u) / target_chunks;
	const uint32_t num_chunks = (item_count + grain - 1u) / grain;

	if (scratch.chunk_c2_bounds.try_resize(num_chunks) != ErrorCode::Ok ||
	    scratch.chunk_hist.try_resize(static_cast<std::size_t>(num_chunks) * kMsdBuckets) != ErrorCode::Ok ||
	    scratch.bucket_nodes.try_resize(kMsdBuckets) != ErrorCode::Ok ||
	    scratch.bucket_stacks.try_resize(kMsdBuckets) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}

	std::atomic<bool> invalid_input{false};
	scheduler->parallel_for(num_chunks, 1u, [&](uint32_t cb, uint32_t ce) noexcept {
		for (uint32_t c = cb; c < ce; ++c) {
			const uint32_t lo = c * grain;
			const uint32_t hi = std::min(lo + grain, item_count);
			LocalBounds c2 = LocalBounds::empty();
			for (uint32_t i = lo; i < hi; ++i) {
				const LocalBounds &b = item_bounds[i];
				if (b.is_valid()) {
					if (!is_finite_bounds(b)) {
						invalid_input.store(true, std::memory_order_relaxed);
						return;
					}
					c2.expand(b.min + b.max);
				}
			}
			scratch.chunk_c2_bounds[c] = c2;
		}
	}, tier);

	if (invalid_input.load(std::memory_order_relaxed)) {
		return ErrorCode::InvalidArgument;
	}

	LocalBounds c2_bounds = LocalBounds::empty();
	for (uint32_t c = 0u; c < num_chunks; ++c) {
		c2_bounds.expand(scratch.chunk_c2_bounds[c]);
	}

	float c_min_x = 0.0f, c_min_y = 0.0f, c_min_z = 0.0f;
	float scale_x = 0.0f, scale_y = 0.0f, scale_z = 0.0f;
	if (c2_bounds.is_valid()) {
		c_min_x = c2_bounds.min.x();
		c_min_y = c2_bounds.min.y();
		c_min_z = c2_bounds.min.z();
		const math::SimdVec3 ext = c2_bounds.max - c2_bounds.min;
		scale_x = (ext.x() > 1.0e-7f) ? (1023.0f / ext.x()) : 0.0f;
		scale_y = (ext.y() > 1.0e-7f) ? (1023.0f / ext.y()) : 0.0f;
		scale_z = (ext.z() > 1.0e-7f) ? (1023.0f / ext.z()) : 0.0f;
	}

	uint64_t *packed_tmp = scratch.packed_morton_tmp.data();
	uint64_t *packed = scratch.packed_morton.data();
	uint32_t *chunk_hist = scratch.chunk_hist.data();

	scheduler->parallel_for(num_chunks, 1u, [&](uint32_t cb, uint32_t ce) noexcept {
		for (uint32_t c = cb; c < ce; ++c) {
			uint32_t *h = chunk_hist + static_cast<std::size_t>(c) * kMsdBuckets;
			std::fill_n(h, kMsdBuckets, 0u);
			const uint32_t lo = c * grain;
			const uint32_t hi = std::min(lo + grain, item_count);
			for (uint32_t i = lo; i < hi; ++i) {
				const LocalBounds &b = item_bounds[i];
				const uint32_t code = b.is_valid()
					? compute_morton_30(b, c_min_x, c_min_y, c_min_z, scale_x, scale_y, scale_z)
					: 0u;
				packed_tmp[i] = pack_morton_item(code, i);
				++h[(code >> kMsdShift) & (kMsdBuckets - 1u)];
			}
		}
	}, tier);

	// Serial prefix sum in fixed chunk order guarantees deterministic bucket ordering.
	uint32_t bucket_begin[kMsdBuckets] = {};
	uint32_t bucket_end[kMsdBuckets] = {};
	uint32_t running = 0u;
	for (uint32_t b = 0u; b < kMsdBuckets; ++b) {
		bucket_begin[b] = running;
		for (uint32_t c = 0u; c < num_chunks; ++c) {
			uint32_t &entry = chunk_hist[static_cast<std::size_t>(c) * kMsdBuckets + b];
			const uint32_t cnt = entry;
			entry = running;
			running += cnt;
		}
		bucket_end[b] = running;
	}

	scheduler->parallel_for(num_chunks, 1u, [&](uint32_t cb, uint32_t ce) noexcept {
		for (uint32_t c = cb; c < ce; ++c) {
			uint32_t *h = chunk_hist + static_cast<std::size_t>(c) * kMsdBuckets;
			const uint32_t lo = c * grain;
			const uint32_t hi = std::min(lo + grain, item_count);
			for (uint32_t i = lo; i < hi; ++i) {
				const uint64_t key = packed_tmp[i];
				const uint32_t b = (unpack_morton_code(key) >> kMsdShift) & (kMsdBuckets - 1u);
				packed[h[b]++] = key;
			}
		}
	}, tier);

	// Collect non-empty buckets.
	uint32_t active_buckets[kMsdBuckets] = {};
	uint32_t active_count = 0u;
	for (uint32_t b = 0u; b < kMsdBuckets; ++b) {
		if (bucket_end[b] > bucket_begin[b]) {
			active_buckets[active_count++] = b;
		}
	}

	// Build each non-empty bucket's sorted range and local Bvh4 subtree in parallel.
	LocalBounds bucket_bounds[kMsdBuckets] = {};
	float bucket_sah[kMsdBuckets] = {};
	uint32_t bucket_depth[kMsdBuckets] = {};
	std::atomic<bool> oom{false};
	uint32_t *idx_out = out_item_indices.data();

	scheduler->parallel_for(active_count, 1u, [&](uint32_t ab, uint32_t ae) noexcept {
		for (uint32_t k = ab; k < ae; ++k) {
			const uint32_t b = active_buckets[k];
			const uint32_t begin = bucket_begin[b];
			const uint32_t end = bucket_end[b];
			const uint32_t cnt = end - begin;

			sort_packed_morton_u64(packed + begin, packed_tmp + begin, cnt);
			for (uint32_t i = begin; i < end; ++i) {
				idx_out[i] = unpack_item_index(packed[i]);
			}

			if (cnt <= max_leaf_items) {
				LocalBounds lb = LocalBounds::empty();
				for (uint32_t i = begin; i < end; ++i) {
					const LocalBounds &ib = item_bounds[idx_out[i]];
					if (ib.is_valid()) {
						lb.expand(ib);
					}
				}
				scratch.bucket_nodes[b].clear();
				bucket_bounds[b] = lb;
				bucket_sah[b] = 0.0f;
				bucket_depth[b] = 0u;
			} else {
				uint32_t d = 0u;
				if (!build_morton_subtree(
				        packed, begin, end, max_leaf_items,
				        scratch.bucket_nodes[b], scratch.bucket_stacks[b], d)) {
					oom.store(true, std::memory_order_relaxed);
					return;
				}
				bucket_sah[b] = refit_nodes_and_sah(scratch.bucket_nodes[b].span(), out_item_indices.span(), item_bounds);
				bucket_bounds[b] = compute_node_bounds(scratch.bucket_nodes[b][0u]);
				bucket_depth[b] = d;
			}
		}
	}, tier);

	if (oom.load(std::memory_order_relaxed)) {
		return ErrorCode::OutOfMemory;
	}

	// Single-bucket degenerate case: avoid a redundant wrapper node and promote directly.
	if (active_count == 1u) {
		const uint32_t b = active_buckets[0u];
		auto &bnodes = scratch.bucket_nodes[b];
		const uint32_t total = static_cast<uint32_t>(bnodes.size());
		if (out_nodes.try_resize(total) != ErrorCode::Ok) {
			return ErrorCode::OutOfMemory;
		}
		std::memcpy(out_nodes.data(), bnodes.data(), static_cast<std::size_t>(total) * sizeof(Bvh4Node));
		out_build_sah = bucket_sah[b];
		out_root_bounds = bucket_bounds[b];
		out_max_depth = bucket_depth[b];
		capture_refit_frontier(out_nodes.span(), out_refit_subtrees, out_refit_top_nodes);
		return Result<void>::success();
	}

	// Build tiny top tree over the <= 64 non-empty buckets serially.
	TopEntry top_entries[kMsdBuckets] = {};
	for (uint32_t k = 0u; k < active_count; ++k) {
		const uint32_t b = active_buckets[k];
		const uint32_t begin = bucket_begin[b];
		const uint32_t end = bucket_end[b];
		top_entries[k] = TopEntry{
			unpack_morton_code(packed[begin]),
			begin,
			end,
			b,
			(end - begin) > max_leaf_items,
		};
	}

	Bvh4Node top_nodes[kMsdBuckets];
	uint32_t top_count = 1u;
	reset_node_empty(top_nodes[0u]);

	struct TopWork {
		uint32_t node_idx;
		uint32_t begin;
		uint32_t end;
		uint32_t depth;
	};
	TopWork top_stack[kMsdBuckets];
	uint32_t top_sp = 0u;
	top_stack[top_sp++] = TopWork{0u, 0u, active_count, 1u};

	uint32_t max_depth = 1u;
	constexpr uint32_t kBucketTag = 0x8000'0000u;

	while (top_sp > 0u) {
		const TopWork work = top_stack[--top_sp];
		if (work.depth > max_depth) {
			max_depth = work.depth;
		}
		Range ranges[4] = {};
		uint32_t range_count = 0u;
		const uint32_t m0 = split_top_entries(top_entries, work.begin, work.end);
		if (m0 - work.begin > 1u) {
			const uint32_t ml = split_top_entries(top_entries, work.begin, m0);
			ranges[range_count++] = Range{work.begin, ml};
			ranges[range_count++] = Range{ml, m0};
		} else {
			ranges[range_count++] = Range{work.begin, m0};
		}
		if (work.end - m0 > 1u) {
			const uint32_t mr = split_top_entries(top_entries, m0, work.end);
			ranges[range_count++] = Range{m0, mr};
			ranges[range_count++] = Range{mr, work.end};
		} else {
			ranges[range_count++] = Range{m0, work.end};
		}

		reset_node_empty(top_nodes[work.node_idx]);
		for (uint32_t s = 0u; s < range_count; ++s) {
			const uint32_t rcnt = ranges[s].end - ranges[s].begin;
			if (rcnt == 1u) {
				const TopEntry &te = top_entries[ranges[s].begin];
				if (te.is_internal) {
					top_nodes[work.node_idx].children[s] = kBucketTag | te.bucket;
					top_nodes[work.node_idx].counts[s] = 0u;
					const uint32_t cand_depth = work.depth + bucket_depth[te.bucket];
					if (cand_depth > max_depth) {
						max_depth = cand_depth;
					}
				} else {
					set_node_lane(top_nodes[work.node_idx], s, bucket_bounds[te.bucket], te.begin, te.end - te.begin);
				}
			} else {
				const uint32_t child_idx = top_count++;
				reset_node_empty(top_nodes[child_idx]);
				top_nodes[work.node_idx].children[s] = child_idx;
				top_nodes[work.node_idx].counts[s] = 0u;
				top_stack[top_sp++] = TopWork{child_idx, ranges[s].begin, ranges[s].end, work.depth + 1u};
			}
		}
	}

	// Assign contiguous node slices for every internal bucket directly after top_nodes.
	uint32_t bucket_node_base[kMsdBuckets] = {};
	uint32_t total_nodes = top_count;
	uint32_t internal_bucket_count = 0u;
	uint32_t internal_buckets[kMsdBuckets] = {};
	for (uint32_t k = 0u; k < active_count; ++k) {
		const uint32_t b = active_buckets[k];
		const uint32_t b_nodes = static_cast<uint32_t>(scratch.bucket_nodes[b].size());
		if (b_nodes > 0u) {
			bucket_node_base[b] = total_nodes;
			total_nodes += b_nodes;
			internal_buckets[internal_bucket_count++] = b;
		}
	}

	if (out_nodes.try_resize(total_nodes) != ErrorCode::Ok) {
		return ErrorCode::OutOfMemory;
	}

	// Copy and relocate internal bucket nodes into contiguous slices in out_nodes.
	Bvh4Node *dst_nodes = out_nodes.data();
	auto copy_bucket = [&](uint32_t b) noexcept {
		const auto &src_buf = scratch.bucket_nodes[b];
		const uint32_t b_cnt = static_cast<uint32_t>(src_buf.size());
		const uint32_t base = bucket_node_base[b];
		Bvh4Node *dst = dst_nodes + base;
		std::memcpy(dst, src_buf.data(), static_cast<std::size_t>(b_cnt) * sizeof(Bvh4Node));
		for (uint32_t n = 0u; n < b_cnt; ++n) {
			for (uint32_t l = 0u; l < 4u; ++l) {
				if (dst[n].counts[l] == 0u && dst[n].children[l] != kInvalidIndex) {
					dst[n].children[l] += base;
				}
			}
		}
	};

	if (internal_bucket_count >= 4u && total_nodes >= 128u) {
		scheduler->parallel_for(internal_bucket_count, 1u, [&](uint32_t kb, uint32_t ke) noexcept {
			for (uint32_t k = kb; k < ke; ++k) {
				copy_bucket(internal_buckets[k]);
			}
		}, tier);
	} else {
		for (uint32_t k = 0u; k < internal_bucket_count; ++k) {
			copy_bucket(internal_buckets[k]);
		}
	}

	// Patch bucket tags in top_nodes and refit top_nodes bottom-up.
	for (uint32_t n = 0u; n < top_count; ++n) {
		for (uint32_t l = 0u; l < 4u; ++l) {
			const uint32_t ch = top_nodes[n].children[l];
			if (top_nodes[n].counts[l] == 0u && ch != kInvalidIndex && (ch & kBucketTag) != 0u) {
				const uint32_t b = ch & ~kBucketTag;
				top_nodes[n].children[l] = bucket_node_base[b];
			}
		}
	}
	std::memcpy(dst_nodes, top_nodes, static_cast<std::size_t>(top_count) * sizeof(Bvh4Node));

	float top_sah = 0.0f;
	for (uint32_t n = top_count; n > 0u; --n) {
		top_sah += refit_node_and_sah(dst_nodes, n - 1u, idx_out, item_bounds.data());
	}

	// Deterministic double-accumulated total SAH invariant across 1T / 6T / 18T.
	double total_sah = static_cast<double>(top_sah);
	for (uint32_t k = 0u; k < internal_bucket_count; ++k) {
		total_sah += static_cast<double>(bucket_sah[internal_buckets[k]]);
	}

	// Cache contiguous zero-stack subtree ranges for parallel refit!
	if (internal_bucket_count >= 2u &&
	    out_refit_subtrees.try_resize(internal_bucket_count) == ErrorCode::Ok &&
	    out_refit_top_nodes.try_resize(top_count) == ErrorCode::Ok) {
		for (uint32_t k = 0u; k < internal_bucket_count; ++k) {
			const uint32_t b = internal_buckets[k];
			const uint32_t base = bucket_node_base[b];
			const uint32_t b_cnt = static_cast<uint32_t>(scratch.bucket_nodes[b].size());
			out_refit_subtrees[k] = Bvh4Tree::RefitSubtree{base, base, base + b_cnt};
		}
		for (uint32_t i = 0u; i < top_count; ++i) {
			out_refit_top_nodes[i] = top_count - 1u - i;
		}
	} else {
		out_refit_subtrees.clear();
		out_refit_top_nodes.clear();
	}

	out_root_bounds = compute_node_bounds(dst_nodes[0u]);
	out_build_sah = static_cast<float>(total_sah);
	out_max_depth = max_depth;
	return Result<void>::success();
}

Result<void> refit_impl(
	std::span<Bvh4Node> nodes,
	std::span<const uint32_t> item_indices,
	std::span<const LocalBounds> item_bounds,
	core::AlignedBuffer<Bvh4Tree::RefitSubtree, 16> &io_refit_subtrees,
	core::AlignedBuffer<uint32_t, 16> &io_refit_top_nodes,
	core::AlignedBuffer<float, 16> &io_refit_sah_scratch,
	substrate::JobScheduler *scheduler,
	substrate::JobTier tier,
	float &out_sah_cost,
	LocalBounds &out_root_bounds) noexcept {
	if (nodes.empty()) {
		out_sah_cost = 0.0f;
		out_root_bounds = LocalBounds::empty();
		return Result<void>::success();
	}

	// Rotated topology sentinel: BFS post-order refit preserves exact bounds after arbitrary lane swaps.
	if (io_refit_top_nodes.size() == 1u && io_refit_top_nodes[0u] == kInvalidIndex) {
		core::AlignedBuffer<uint32_t, 16> fallback_order;
		out_sah_cost = refit_general_subtree(nodes.data(), 0u, item_indices.data(), item_bounds.data(), fallback_order);
		out_root_bounds = compute_node_bounds(nodes[0u]);
		return Result<void>::success();
	}

	const uint32_t workers = (scheduler != nullptr) ? (1u + scheduler->active_worker_count(tier)) : 1u;
	const bool use_parallel =
		(scheduler != nullptr) &&
		(workers > 1u) &&
		(item_bounds.size() >= kMinParallelRefitItems) &&
		(nodes.size() >= kMinParallelRefitNodes);

	if (use_parallel && (io_refit_subtrees.empty() || io_refit_top_nodes.empty())) {
		capture_refit_frontier(nodes, io_refit_subtrees, io_refit_top_nodes);
	}

	if (!use_parallel || io_refit_subtrees.size() < 2u || io_refit_top_nodes.empty() ||
	    io_refit_sah_scratch.try_resize(io_refit_subtrees.size()) != ErrorCode::Ok) {
		out_sah_cost = refit_nodes_and_sah(nodes, item_indices, item_bounds);
		out_root_bounds = compute_node_bounds(nodes[0u]);
		return Result<void>::success();
	}

	Bvh4Node *node_ptr = nodes.data();
	const uint32_t *idx_ptr = item_indices.data();
	const LocalBounds *bnd_ptr = item_bounds.data();
	const Bvh4Tree::RefitSubtree *subtrees = io_refit_subtrees.data();
	const uint32_t subtree_count = static_cast<uint32_t>(io_refit_subtrees.size());
	float *sah_out = io_refit_sah_scratch.data();

	scheduler->parallel_for(subtree_count, 1u, [&](uint32_t sb, uint32_t se) noexcept {
		core::AlignedBuffer<uint32_t, 16> fallback_order;
		for (uint32_t s = sb; s < se; ++s) {
			const Bvh4Tree::RefitSubtree &st = subtrees[s];
			if (st.node_end > st.node_begin) {
				// Contiguous slice emitted by parallel MSD build: pure zero-stack linear reverse scan.
				float local_sah = 0.0f;
				for (uint32_t n = st.node_end; n > st.node_begin; --n) {
					local_sah += refit_node_and_sah(node_ptr, n - 1u, idx_ptr, bnd_ptr);
				}
				sah_out[s] = local_sah;
			} else {
				sah_out[s] = refit_general_subtree(node_ptr, st.root, idx_ptr, bnd_ptr, fallback_order);
			}
		}
	}, tier);

	double top_sah = 0.0;
	for (uint32_t ni : io_refit_top_nodes.span()) {
		top_sah += static_cast<double>(refit_node_and_sah(node_ptr, ni, idx_ptr, bnd_ptr));
	}

	double total_sah = top_sah;
	for (uint32_t s = 0u; s < subtree_count; ++s) {
		total_sah += static_cast<double>(sah_out[s]);
	}
	out_sah_cost = static_cast<float>(total_sah);
	out_root_bounds = compute_node_bounds(node_ptr[0u]);
	return Result<void>::success();
}

} // namespace boil::geom::bvh4_detail

// Boil Physics Engine — Layer 2 Chunked Mutable HeightField Terrain Grid
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>
#include <boil/types.hpp>

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/shape_types.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>

namespace boil::substrate {
class JobScheduler;
} // namespace boil::substrate

namespace boil::geom {

struct TileCoord {
	uint32_t tx = 0u;
	uint32_t ty = 0u;

	[[nodiscard]] constexpr bool operator==(const TileCoord &) const noexcept = default;
};

struct HeightSample {
	float height = 0.0f;
	math::SimdVec3 normal = math::SimdVec3::unit_y();
	MaterialId material_id = kDefaultMaterialId;
	bool valid = false;
};

/// Chunked mutable heightfield terrain divided into 64x64 sample tiles.
///
/// Coordinates:
/// - Sample `(gx, gy)` maps to world `(origin.x + gx * cell_scale.x, origin.y + h * cell_scale.y,
///   origin.z + gy * cell_scale.z)`.
/// - A `NaN` (or non-finite) sample marks incident cells as holes (no collision, `valid == false`).
/// - Cell `(gx, gy)` uses corners `(gx, gy), (gx+1, gy), (gx, gy+1), (gx+1, gy+1)` and splits into
///   triangle 0 `(p00, p01, p11)` and triangle 1 `(p00, p11, p10)` with upward `+Y` winding.
/// - `set_height`/`add_height_delta` mark owning tile (and boundary seam neighbors) dirty;
///   `commit_dirty_tiles` refits only dirty tile min/max quadtrees in O(dirty tiles) and bumps
///   `revision()` atomically (One Spatial Truth).
class HeightFieldGrid {
public:
	static constexpr uint32_t kTileSize = 64u;
	static constexpr uint32_t kTileShift = 6u;
	static constexpr uint32_t kTileMask = kTileSize - 1u;
	static constexpr uint32_t kQuadLevels = 7u; // 1, 2, 4, 8, 16, 32, 64
	static constexpr uint32_t kQuadNodeCount = 5464u; // 4-child aligned: 4+4+16+64+256+1024+4096

	// 16-byte-aligned level start offsets in the Morton-ordered 4-child quadtree arrays.
	static constexpr uint32_t kLevelOffset[kQuadLevels] = {0u, 4u, 8u, 24u, 88u, 344u, 1368u};

	HeightFieldGrid() noexcept = default;
	~HeightFieldGrid() noexcept = default;

	HeightFieldGrid(const HeightFieldGrid &) = delete;
	HeightFieldGrid &operator=(const HeightFieldGrid &) = delete;

	HeightFieldGrid(HeightFieldGrid &&other) noexcept;
	HeightFieldGrid &operator=(HeightFieldGrid &&other) noexcept;

	/// Initializes a `(width x height)` sample heightfield (requires `width >= 2`, `height >= 2`,
	/// and strictly positive `cell_scale` components).
	[[nodiscard]] Result<void> init(
		uint32_t width,
		uint32_t height,
		math::SimdVec3 origin,
		math::SimdVec3 cell_scale,
		float initial_height = 0.0f,
		MaterialId initial_material = kDefaultMaterialId) noexcept;

	[[nodiscard]] static Result<HeightFieldGrid> create(
		uint32_t width,
		uint32_t height,
		math::SimdVec3 origin,
		math::SimdVec3 cell_scale,
		float initial_height = 0.0f,
		MaterialId initial_material = kDefaultMaterialId) noexcept;

	void release() noexcept;

	/// Encodes/decodes `(gx, gy, tri_half)` into a 64-bit `SubShapeId`.
	[[nodiscard]] static SubShapeId encode_sub_shape_id(uint32_t gx, uint32_t gy, uint32_t tri_half) noexcept;
	[[nodiscard]] static bool decode_sub_shape_id(
		SubShapeId id, uint32_t &out_gx, uint32_t &out_gy, uint32_t &out_tri_half) noexcept;

	// ---- Mutation API (marks dirty tiles; call commit_dirty_tiles to publish atomically) ----

	void set_height(uint32_t gx, uint32_t gy, float h) noexcept;
	void add_height_delta(uint32_t gx, uint32_t gy, float dh) noexcept;
	void set_hole(uint32_t gx, uint32_t gy) noexcept;
	void set_material(uint32_t gx, uint32_t gy, MaterialId mat) noexcept;
	void set_has_sdf_layer(bool v) noexcept { m_has_sdf_layer = v; }

	/// Refits ONLY dirty tile min/max quadtrees in O(dirty tiles), updates global bounds, and
	/// bumps `revision()` atomically if any tile was dirty. Returns count of refitted tiles.
	size_t commit_dirty_tiles() noexcept;
	size_t commit_dirty_tiles(core::AlignedBuffer<TileCoord> &out_dirty_tiles) noexcept;

	/// Deterministically drains up to `max_tiles_budget` (0 = all) dirty tiles from the intrusive
	/// dirty list, sorted canonically by `(ty, tx)`, refits them in parallel on `JobTier::Performance`,
	/// updates cached global extreme bounds in O(dirty tiles), and bumps `revision()` atomically.
	size_t commit_dirty_tiles_parallel(
		substrate::JobScheduler *scheduler,
		uint32_t max_tiles_budget,
		core::AlignedBuffer<TileCoord> &out_dirty_tiles) noexcept;

	/// Reads tile `(tx, ty)` root `[min_y, max_y]` directly from the quadtree root (O(1), zero rescan).
	[[nodiscard]] std::pair<float, float> tile_root_bounds(uint32_t tx, uint32_t ty) const noexcept;

	/// Diagnostic counter: number of full-tile scans performed to recompute global `[min_y, max_y]`.
	[[nodiscard]] uint32_t global_bounds_rescan_count() const noexcept { return m_global_rescan_count; }

	/// Refits tile `(tx, ty)` min/max quadtree unconditionally (thread-safe across distinct tiles
	/// when heights are immutable during refit). Call `finish_dirty_commit` once all tiles finish.
	void refit_tile_unchecked(uint32_t tx, uint32_t ty) noexcept;

	/// Recomputes global bounds and bumps `revision()` atomically after external/parallel tile refits.
	size_t finish_dirty_commit(std::span<const TileCoord> dirty_tiles) noexcept;

	/// Refits all dirty tiles, recomputes global bounds, and restores exact checkpoint `revision`.
	void finish_height_restore(uint64_t restored_revision) noexcept;

	// ---- Queries ----

	/// Bilinear world-Y height, exact bilinear unit surface normal, and validity (false on holes or OOB).
	[[nodiscard]] HeightSample sample_height(float world_x, float world_z) const noexcept;

	/// Hierarchical tile-DDA + quadtree-pruned exact triangle raycast.
	[[nodiscard]] RayHit ray_cast(const Ray3f &ray) const noexcept;

	/// Emits triangles `(v0, v1, v2, sub_shape, mat_id)` overlapping `box`, skipping holes and
	/// pruned quadtree blocks.
	template <typename Visitor>
	void query_aabb_triangles(const LocalBounds &box, Visitor &&on_tri) const {
		if (!is_initialized() || !box.is_valid() || !m_bounds.overlaps(box)) {
			return;
		}

		const double inv_sx = 1.0 / static_cast<double>(m_cell_scale.x());
		const double inv_sz = 1.0 / static_cast<double>(m_cell_scale.z());
		const int32_t cells_x = static_cast<int32_t>(m_width - 1u);
		const int32_t cells_z = static_cast<int32_t>(m_height - 1u);

		const double fx_min = (static_cast<double>(box.min.x()) - static_cast<double>(m_origin.x())) * inv_sx;
		const double fx_max = (static_cast<double>(box.max.x()) - static_cast<double>(m_origin.x())) * inv_sx;
		const double fz_min = (static_cast<double>(box.min.z()) - static_cast<double>(m_origin.z())) * inv_sz;
		const double fz_max = (static_cast<double>(box.max.z()) - static_cast<double>(m_origin.z())) * inv_sz;
		if (std::isnan(fx_min) || std::isnan(fx_max) || std::isnan(fz_min) || std::isnan(fz_max) ||
		    fx_max < 0.0 || fx_min >= static_cast<double>(cells_x) || fz_max < 0.0 || fz_min >= static_cast<double>(cells_z)) {
			return;
		}
		auto clamp_cell = [](double v, int32_t max_cell) noexcept -> int32_t {
			return static_cast<int32_t>(std::max(0.0, std::min(std::floor(v), static_cast<double>(max_cell))));
		};
		const int32_t gx_min = clamp_cell(fx_min, cells_x - 1);
		const int32_t gx_max = clamp_cell(fx_max, cells_x - 1);
		const int32_t gy_min = clamp_cell(fz_min, cells_z - 1);
		const int32_t gy_max = clamp_cell(fz_max, cells_z - 1);
		if (gx_min > gx_max || gy_min > gy_max) {
			return;
		}

		const uint32_t tx_min = static_cast<uint32_t>(gx_min) >> kTileShift;
		const uint32_t tx_max = static_cast<uint32_t>(gx_max) >> kTileShift;
		const uint32_t ty_min = static_cast<uint32_t>(gy_min) >> kTileShift;
		const uint32_t ty_max = static_cast<uint32_t>(gy_max) >> kTileShift;

		const float box_min_y = box.min.y();
		const float box_max_y = box.max.y();

		for (uint32_t ty = ty_min; ty <= ty_max; ++ty) {
			for (uint32_t tx = tx_min; tx <= tx_max; ++tx) {
				const TileData &tile = m_tiles[tile_index(tx, ty)];
				if (tile.min_y[0] > tile.max_y[0] || tile.max_y[0] < box_min_y || tile.min_y[0] > box_max_y) {
					continue;
				}
				query_tile_aabb(
					tx, ty, tile,
					static_cast<uint32_t>(gx_min), static_cast<uint32_t>(gx_max),
					static_cast<uint32_t>(gy_min), static_cast<uint32_t>(gy_max),
					box, std::forward<Visitor>(on_tri));
			}
		}
	}

	/// Exact integrated terrain volume above world elevation `base_y` (skips hole cells).
	[[nodiscard]] double total_volume_above(float base_y) const noexcept;

	// ---- Inspection ----

	[[nodiscard]] bool is_initialized() const noexcept { return m_width >= 2u && m_height >= 2u; }
	[[nodiscard]] uint64_t revision() const noexcept { return m_revision.load(std::memory_order_acquire); }
	[[nodiscard]] uint32_t width() const noexcept { return m_width; }
	[[nodiscard]] uint32_t height() const noexcept { return m_height; }
	[[nodiscard]] uint32_t tiles_x() const noexcept { return m_tiles_x; }
	[[nodiscard]] uint32_t tiles_y() const noexcept { return m_tiles_y; }
	[[nodiscard]] uint32_t tile_count() const noexcept { return m_tiles_x * m_tiles_y; }
	[[nodiscard]] math::SimdVec3 origin() const noexcept { return m_origin; }
	[[nodiscard]] math::SimdVec3 cell_scale() const noexcept { return m_cell_scale; }
	[[nodiscard]] LocalBounds bounds() const noexcept { return m_bounds; }

	[[nodiscard]] bool is_tile_dirty(uint32_t tx, uint32_t ty) const noexcept;
	[[nodiscard]] size_t dirty_tile_count() const noexcept;
	[[nodiscard]] const float *heights_data() const noexcept { return m_heights.data(); }
	[[nodiscard]] float *heights_mut() noexcept { return m_heights.data(); }
	[[nodiscard]] size_t sample_count() const noexcept { return static_cast<size_t>(m_width) * static_cast<size_t>(m_height); }
	[[nodiscard]] float height_at(uint32_t gx, uint32_t gy) const noexcept;
	[[nodiscard]] MaterialId material_at(uint32_t gx, uint32_t gy) const noexcept;
	[[nodiscard]] bool is_hole_sample(uint32_t gx, uint32_t gy) const noexcept;
	[[nodiscard]] bool is_hole_cell(uint32_t gx, uint32_t gy) const noexcept;
	[[nodiscard]] bool has_sdf_layer() const noexcept { return m_has_sdf_layer; }

private:
	struct alignas(BOIL_SIMD_ALIGN) TileData {
		alignas(BOIL_SIMD_ALIGN) float min_y[kQuadNodeCount];
		alignas(BOIL_SIMD_ALIGN) float max_y[kQuadNodeCount];
		uint32_t next_dirty = kInvalidIndex;
		bool dirty = false;
	};

	[[nodiscard]] BOIL_FORCE_INLINE uint32_t tile_index(uint32_t tx, uint32_t ty) const noexcept {
		return ty * m_tiles_x + tx;
	}
	[[nodiscard]] BOIL_FORCE_INLINE static uint32_t morton6(uint32_t x, uint32_t y) noexcept {
		x = (x | (x << 4u)) & 0x0F0Fu;
		x = (x | (x << 2u)) & 0x3333u;
		x = (x | (x << 1u)) & 0x5555u;
		y = (y | (y << 4u)) & 0x0F0Fu;
		y = (y | (y << 2u)) & 0x3333u;
		y = (y | (y << 1u)) & 0x5555u;
		return x | (y << 1u);
	}
	[[nodiscard]] BOIL_FORCE_INLINE math::SimdVec3 sample_world_pos(uint32_t gx, uint32_t gy, float h) const noexcept {
		return math::SimdVec3(
			m_origin.x() + static_cast<float>(gx) * m_cell_scale.x(),
			m_origin.y() + h * m_cell_scale.y(),
			m_origin.z() + static_cast<float>(gy) * m_cell_scale.z());
	}

	void mark_tile_dirty(uint32_t tx, uint32_t ty) noexcept;
	void mark_sample_dirty(uint32_t gx, uint32_t gy) noexcept;
	void refit_tile(uint32_t tx, uint32_t ty) noexcept;
	void recompute_global_bounds() noexcept;
	void apply_cached_global_bounds() noexcept;

	bool ray_cast_tile(
		uint32_t tx,
		uint32_t ty,
		const Ray3f &ray,
		math::SimdVec3 inv_dir,
		float t_tile_min,
		float t_tile_max,
		RayHit &io_best) const noexcept;

	template <typename Visitor>
	void query_tile_aabb(
		uint32_t tx,
		uint32_t ty,
		const TileData &tile,
		uint32_t gx_min,
		uint32_t gx_max,
		uint32_t gy_min,
		uint32_t gy_max,
		const LocalBounds &box,
		Visitor &&on_tri) const {
		struct Node {
			uint32_t level;
			uint32_t lx;
			uint32_t ly;
			uint32_t morton;
		};
		Node stack[32];
		uint32_t sp = 0u;
		stack[sp++] = Node{0u, 0u, 0u, 0u};

		const uint32_t base_gx = tx << kTileShift;
		const uint32_t base_gy = ty << kTileShift;
		const float box_min_y = box.min.y();
		const float box_max_y = box.max.y();
		const uint32_t cells_x = m_width - 1u;
		const uint32_t cells_z = m_height - 1u;

		while (sp > 0u) {
			const Node n = stack[--sp];
			const uint32_t idx = kLevelOffset[n.level] + n.morton;
			const float n_min_y = tile.min_y[idx];
			const float n_max_y = tile.max_y[idx];
			if (n_min_y > n_max_y || n_max_y < box_min_y || n_min_y > box_max_y) {
				continue;
			}

			const uint32_t span = kTileSize >> n.level;
			const uint32_t n_gx0 = base_gx + n.lx;
			const uint32_t n_gy0 = base_gy + n.ly;
			const uint32_t n_gx1 = n_gx0 + span - 1u;
			const uint32_t n_gy1 = n_gy0 + span - 1u;
			if (n_gx1 < gx_min || n_gx0 > gx_max || n_gy1 < gy_min || n_gy0 > gy_max) {
				continue;
			}

			if (n.level == kQuadLevels - 1u) {
				if (n_gx0 >= cells_x || n_gy0 >= cells_z) {
					continue;
				}
				const uint32_t row0 = n_gy0 * m_width + n_gx0;
				const uint32_t row1 = row0 + m_width;
				const float h00 = m_heights[row0];
				const float h10 = m_heights[row0 + 1u];
				const float h01 = m_heights[row1];
				const float h11 = m_heights[row1 + 1u];
				if (!std::isfinite(h00) || !std::isfinite(h10) || !std::isfinite(h01) || !std::isfinite(h11)) {
					continue;
				}
				const math::SimdVec3 p00 = sample_world_pos(n_gx0, n_gy0, h00);
				const math::SimdVec3 p10 = sample_world_pos(n_gx0 + 1u, n_gy0, h10);
				const math::SimdVec3 p01 = sample_world_pos(n_gx0, n_gy0 + 1u, h01);
				const math::SimdVec3 p11 = sample_world_pos(n_gx0 + 1u, n_gy0 + 1u, h11);
				const MaterialId mat = m_materials[n_gy0 * cells_x + n_gx0];

				LocalBounds tri0{math::SimdVec3::min(p00, math::SimdVec3::min(p01, p11)),
				                 math::SimdVec3::max(p00, math::SimdVec3::max(p01, p11))};
				if (tri0.overlaps(box)) {
					on_tri(p00, p01, p11, encode_sub_shape_id(n_gx0, n_gy0, 0u), mat);
				}

				LocalBounds tri1{math::SimdVec3::min(p00, math::SimdVec3::min(p11, p10)),
				                 math::SimdVec3::max(p00, math::SimdVec3::max(p11, p10))};
				if (tri1.overlaps(box)) {
					on_tri(p00, p11, p10, encode_sub_shape_id(n_gx0, n_gy0, 1u), mat);
				}
				continue;
			}

			const uint32_t next_lvl = n.level + 1u;
			const uint32_t half = span >> 1u;
			const uint32_t child_base = n.morton << 2u;
			const uint32_t next_off = kLevelOffset[next_lvl] + child_base;

			const math::SimdVec4 cmin = math::SimdVec4::load4(tile.min_y + next_off);
			const math::SimdVec4 cmax = math::SimdVec4::load4(tile.max_y + next_off);
			const math::SimdUVec4 valid = cmin.cmp_le(cmax);
			const math::SimdUVec4 y_hit = valid & cmax.cmp_ge(math::SimdVec4::splat(box_min_y)) &
			                              cmin.cmp_le(math::SimdVec4::splat(box_max_y));
			const uint32_t mask = y_hit.movemask_nz();

			for (uint32_t c = 0u; c < 4u; ++c) {
				if ((mask & (1u << c)) == 0u) {
					continue;
				}
				const uint32_t clx = n.lx + ((c & 1u) ? half : 0u);
				const uint32_t cly = n.ly + ((c & 2u) ? half : 0u);
				stack[sp++] = Node{next_lvl, clx, cly, child_base | c};
			}
		}
	}

	uint32_t m_width = 0u;
	uint32_t m_height = 0u;
	uint32_t m_tiles_x = 0u;
	uint32_t m_tiles_y = 0u;
	math::SimdVec3 m_origin = math::SimdVec3::zero();
	math::SimdVec3 m_cell_scale = math::SimdVec3(1.0f, 1.0f, 1.0f);
	LocalBounds m_bounds = LocalBounds::empty();
	core::AlignedBuffer<float> m_heights;
	core::AlignedBuffer<MaterialId> m_materials;
	core::AlignedBuffer<TileData> m_tiles;
	uint32_t m_dirty_head = kInvalidIndex;
	uint32_t m_dirty_count = 0u;
	uint32_t m_min_owner_tile = kInvalidIndex;
	uint32_t m_max_owner_tile = kInvalidIndex;
	float m_global_min_y = std::numeric_limits<float>::infinity();
	float m_global_max_y = -std::numeric_limits<float>::infinity();
	uint32_t m_global_rescan_count = 0u;
	std::atomic<uint64_t> m_revision{0u};
	bool m_has_sdf_layer = false;
};

} // namespace boil::geom

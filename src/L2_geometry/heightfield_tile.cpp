// Boil Physics Engine — Layer 2 Chunked Mutable HeightField Terrain Grid
// SPDX-License-Identifier: MIT

#include "L2_geometry/heightfield_tile.hpp"
#include "L1_substrate/job_scheduler.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>

namespace boil::geom {

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kDirEps = 1.0e-30f;
constexpr float kBoxPad = 1.0e-5f;
constexpr float kTriEdgeEps = 1.0e-6f;

constexpr auto make_morton6_lut() noexcept {
	std::array<uint16_t, 4096u> lut{};
	for (uint32_t y = 0u; y < 64u; ++y) {
		uint32_t my = y;
		my = (my | (my << 4u)) & 0x0F0Fu;
		my = (my | (my << 2u)) & 0x3333u;
		my = (my | (my << 1u)) & 0x5555u;
		const uint32_t my_shifted = my << 1u;
		for (uint32_t x = 0u; x < 64u; ++x) {
			uint32_t mx = x;
			mx = (mx | (mx << 4u)) & 0x0F0Fu;
			mx = (mx | (mx << 2u)) & 0x3333u;
			mx = (mx | (mx << 1u)) & 0x5555u;
			lut[(y << 6u) | x] = static_cast<uint16_t>(mx | my_shifted);
		}
	}
	return lut;
}

inline constexpr std::array<uint16_t, 4096u> kMortonLut = make_morton6_lut();

[[nodiscard]] bool intersect_ray_aabb_slab(
	const Ray3f &ray, math::SimdVec3 inv_dir,
	float min_x, float min_y, float min_z, float max_x, float max_y, float max_z,
	float t_limit_min, float t_limit_max, float &out_t0, float &out_t1) noexcept {
	float t0 = t_limit_min;
	float t1 = t_limit_max;
	const float ox[3] = {ray.origin.x(), ray.origin.y(), ray.origin.z()};
	const float d[3] = {ray.direction.x(), ray.direction.y(), ray.direction.z()};
	const float id[3] = {inv_dir.x(), inv_dir.y(), inv_dir.z()};
	const float bmin[3] = {min_x - kBoxPad, min_y - kBoxPad, min_z - kBoxPad};
	const float bmax[3] = {max_x + kBoxPad, max_y + kBoxPad, max_z + kBoxPad};
	for (uint32_t a = 0u; a < 3u; ++a) {
		if (std::abs(d[a]) <= kDirEps) {
			if (ox[a] < bmin[a] || ox[a] > bmax[a]) return false;
			continue;
		}
		float ta = (bmin[a] - ox[a]) * id[a];
		float tb = (bmax[a] - ox[a]) * id[a];
		if (ta > tb) std::swap(ta, tb);
		t0 = std::max(t0, ta);
		t1 = std::min(t1, tb);
		if (t0 > t1) return false;
	}
	out_t0 = t0;
	out_t1 = t1;
	return true;
}

[[nodiscard]] bool intersect_ray_triangle(
	const Ray3f &ray, math::SimdVec3 v0, math::SimdVec3 v1, math::SimdVec3 v2,
	float max_t, float &out_t, math::SimdVec3 &out_normal) noexcept {
	const math::SimdVec3 e1 = v1 - v0;
	const math::SimdVec3 e2 = v2 - v0;
	const math::SimdVec3 pvec = math::SimdVec3::cross(ray.direction, e2);
	const float det = math::SimdVec3::dot(e1, pvec);
	if (std::abs(det) <= 1.0e-12f) return false;
	const float inv_det = 1.0f / det;
	const math::SimdVec3 tvec = ray.origin - v0;
	const float u = math::SimdVec3::dot(tvec, pvec) * inv_det;
	if (u < -kTriEdgeEps || u > 1.0f + kTriEdgeEps) return false;
	const math::SimdVec3 qvec = math::SimdVec3::cross(tvec, e1);
	const float v = math::SimdVec3::dot(ray.direction, qvec) * inv_det;
	if (v < -kTriEdgeEps || (u + v) > 1.0f + kTriEdgeEps) return false;
	const float t = math::SimdVec3::dot(e2, qvec) * inv_det;
	if (t < 0.0f || t > max_t) return false;
	out_t = t;
	out_normal = math::SimdVec3::cross(e1, e2).normalized_or(math::SimdVec3::unit_y());
	return true;
}

// Clips a triangle shifted so clipping plane is y = 0 against y >= 0 (Sutherland-Hodgman).
[[nodiscard]] double clip_tri_vol_above_zero(
	double ax, double ay, double az, double bx, double by, double bz, double cx, double cy, double cz) noexcept {
	struct Vtx { double x, y, z; };
	const Vtx in[3] = {{ax, ay, az}, {bx, by, bz}, {cx, cy, cz}};
	Vtx out[4];
	uint32_t n = 0u;
	for (uint32_t i = 0u; i < 3u; ++i) {
		const Vtx &c = in[i];
		const Vtx &nx = in[(i + 1u) % 3u];
		const bool c_in = c.y >= 0.0;
		const bool nx_in = nx.y >= 0.0;
		if (c_in) out[n++] = c;
		if (c_in != nx_in) {
			const double denom = nx.y - c.y;
			const double t = (std::abs(denom) > 1.0e-30) ? (-c.y / denom) : 0.0;
			out[n++] = Vtx{c.x + t * (nx.x - c.x), 0.0, c.z + t * (nx.z - c.z)};
		}
	}
	double vol = 0.0;
	for (uint32_t i = 1u; i + 1u < n; ++i) {
		const Vtx &p0 = out[0], &p1 = out[i], &p2 = out[i + 1u];
		const double area = 0.5 * std::abs((p1.x - p0.x) * (p2.z - p0.z) - (p2.x - p0.x) * (p1.z - p0.z));
		vol += area * ((p0.y + p1.y + p2.y) / 3.0);
	}
	return vol;
}

} // namespace

HeightFieldGrid::HeightFieldGrid(HeightFieldGrid &&other) noexcept { *this = std::move(other); }

HeightFieldGrid &HeightFieldGrid::operator=(HeightFieldGrid &&other) noexcept {
	if (this != &other) {
		m_width = std::exchange(other.m_width, 0u);
		m_height = std::exchange(other.m_height, 0u);
		m_tiles_x = std::exchange(other.m_tiles_x, 0u);
		m_tiles_y = std::exchange(other.m_tiles_y, 0u);
		m_origin = other.m_origin;
		m_cell_scale = other.m_cell_scale;
		m_bounds = std::exchange(other.m_bounds, LocalBounds::empty());
		m_heights = std::move(other.m_heights);
		m_materials = std::move(other.m_materials);
		m_tiles = std::move(other.m_tiles);
		m_dirty_head = std::exchange(other.m_dirty_head, kInvalidIndex);
		m_dirty_count = std::exchange(other.m_dirty_count, 0u);
		m_min_owner_tile = std::exchange(other.m_min_owner_tile, kInvalidIndex);
		m_max_owner_tile = std::exchange(other.m_max_owner_tile, kInvalidIndex);
		m_global_min_y = std::exchange(other.m_global_min_y, kInf);
		m_global_max_y = std::exchange(other.m_global_max_y, -kInf);
		m_global_rescan_count = std::exchange(other.m_global_rescan_count, 0u);
		m_has_sdf_layer = std::exchange(other.m_has_sdf_layer, false);
		m_revision.store(other.m_revision.exchange(0u, std::memory_order_relaxed), std::memory_order_relaxed);
	}
	return *this;
}

Result<void> HeightFieldGrid::init(
	uint32_t width, uint32_t height, math::SimdVec3 origin, math::SimdVec3 cell_scale,
	float initial_height, MaterialId initial_material) noexcept {
	if (width < 2u || height < 2u || !origin.is_finite() || !cell_scale.is_finite() ||
	    cell_scale.x() <= 0.0f || cell_scale.y() <= 0.0f || cell_scale.z() <= 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	const uint64_t sample_count = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
	const uint64_t cell_count = static_cast<uint64_t>(width - 1u) * static_cast<uint64_t>(height - 1u);
	const uint32_t tx_count = (width + kTileMask) >> kTileShift;
	const uint32_t ty_count = (height + kTileMask) >> kTileShift;

	core::AlignedBuffer<float> heights;
	core::AlignedBuffer<MaterialId> materials;
	core::AlignedBuffer<TileData> tiles;
	if (const ErrorCode err = heights.try_resize(static_cast<size_t>(sample_count), initial_height); err != ErrorCode::Ok) return err;
	if (const ErrorCode err = materials.try_resize(static_cast<size_t>(cell_count), initial_material); err != ErrorCode::Ok) return err;
	if (const ErrorCode err = tiles.try_resize(static_cast<size_t>(tx_count) * ty_count); err != ErrorCode::Ok) return err;

	m_width = width;
	m_height = height;
	m_tiles_x = tx_count;
	m_tiles_y = ty_count;
	m_origin = origin;
	m_cell_scale = cell_scale;
	m_heights = std::move(heights);
	m_materials = std::move(materials);
	m_tiles = std::move(tiles);
	m_dirty_head = kInvalidIndex;
	m_dirty_count = 0u;
	m_min_owner_tile = m_max_owner_tile = kInvalidIndex;
	m_global_min_y = kInf;
	m_global_max_y = -kInf;
	m_global_rescan_count = 0u;

	for (uint32_t ty = 0u; ty < m_tiles_y; ++ty) {
		for (uint32_t tx = 0u; tx < m_tiles_x; ++tx) refit_tile(tx, ty);
	}
	recompute_global_bounds();
	m_revision.store(1u, std::memory_order_release);
	return Result<void>::success();
}

Result<HeightFieldGrid> HeightFieldGrid::create(
	uint32_t width, uint32_t height, math::SimdVec3 origin, math::SimdVec3 cell_scale,
	float initial_height, MaterialId initial_material) noexcept {
	HeightFieldGrid grid;
	if (const Result<void> res = grid.init(width, height, origin, cell_scale, initial_height, initial_material); !res) return res.error();
	return grid;
}

void HeightFieldGrid::release() noexcept {
	m_width = m_height = m_tiles_x = m_tiles_y = 0u;
	m_bounds = LocalBounds::empty();
	m_heights.release();
	m_materials.release();
	m_tiles.release();
	m_dirty_head = kInvalidIndex;
	m_dirty_count = 0u;
	m_min_owner_tile = m_max_owner_tile = kInvalidIndex;
	m_global_min_y = kInf;
	m_global_max_y = -kInf;
	m_global_rescan_count = 0u;
	m_has_sdf_layer = false;
	m_revision.store(0u, std::memory_order_release);
}

SubShapeId HeightFieldGrid::encode_sub_shape_id(uint32_t gx, uint32_t gy, uint32_t tri_half) noexcept {
	SubShapeIdBuilder b;
	(void)b.push(gx, 30u);
	(void)b.push(gy, 30u);
	(void)b.push(tri_half & 1u, 1u);
	return b.finish();
}

bool HeightFieldGrid::decode_sub_shape_id(SubShapeId id, uint32_t &out_gx, uint32_t &out_gy, uint32_t &out_tri_half) noexcept {
	if (id.is_empty()) return false;
	SubShapeIdReader r{id.bits};
	out_gx = r.pop(30u);
	out_gy = r.pop(30u);
	out_tri_half = r.pop(1u);
	return true;
}

void HeightFieldGrid::mark_tile_dirty(uint32_t tx, uint32_t ty) noexcept {
	if (tx >= m_tiles_x || ty >= m_tiles_y) return;
	const uint32_t idx = tile_index(tx, ty);
	TileData &tile = m_tiles[idx];
	if (tile.dirty) return;
	tile.dirty = true;
	tile.next_dirty = m_dirty_head;
	m_dirty_head = idx;
	++m_dirty_count;
}

void HeightFieldGrid::mark_sample_dirty(uint32_t gx, uint32_t gy) noexcept {
	const uint32_t tx = gx >> kTileShift;
	const uint32_t ty = gy >> kTileShift;
	mark_tile_dirty(tx, ty);
	const bool x_seam = ((gx & kTileMask) == 0u) && (tx > 0u);
	const bool y_seam = ((gy & kTileMask) == 0u) && (ty > 0u);
	if (x_seam) mark_tile_dirty(tx - 1u, ty);
	if (y_seam) mark_tile_dirty(tx, ty - 1u);
	if (x_seam && y_seam) mark_tile_dirty(tx - 1u, ty - 1u);
}

void HeightFieldGrid::set_height(uint32_t gx, uint32_t gy, float h) noexcept {
	if (gx >= m_width || gy >= m_height) return;
	const size_t idx = static_cast<size_t>(gy) * m_width + gx;
	if (std::bit_cast<uint32_t>(m_heights[idx]) == std::bit_cast<uint32_t>(h)) return;
	m_heights[idx] = h;
	mark_sample_dirty(gx, gy);
}

void HeightFieldGrid::add_height_delta(uint32_t gx, uint32_t gy, float dh) noexcept {
	if (gx >= m_width || gy >= m_height) return;
	const size_t idx = static_cast<size_t>(gy) * m_width + gx;
	const float cur = m_heights[idx];
	if (!std::isfinite(cur)) return; // Holes stay holes.
	const float next = cur + dh;
	if (std::bit_cast<uint32_t>(cur) == std::bit_cast<uint32_t>(next)) return;
	m_heights[idx] = next;
	mark_sample_dirty(gx, gy);
}

void HeightFieldGrid::set_hole(uint32_t gx, uint32_t gy) noexcept {
	set_height(gx, gy, std::numeric_limits<float>::quiet_NaN());
}

void HeightFieldGrid::set_material(uint32_t gx, uint32_t gy, MaterialId mat) noexcept {
	if (!is_initialized() || gx >= (m_width - 1u) || gy >= (m_height - 1u)) return;
	m_materials[static_cast<size_t>(gy) * (m_width - 1u) + gx] = mat;
}

void HeightFieldGrid::refit_tile(uint32_t tx, uint32_t ty) noexcept {
	TileData &tile = m_tiles[tile_index(tx, ty)];
	const uint32_t base_gx = tx << kTileShift;
	const uint32_t base_gy = ty << kTileShift;
	const uint32_t cells_x = m_width - 1u;
	const uint32_t cells_z = m_height - 1u;
	const float oy = m_origin.y();
	const float sy = m_cell_scale.y();
	float *leaf_min = tile.min_y + kLevelOffset[kQuadLevels - 1u];
	float *leaf_max = tile.max_y + kLevelOffset[kQuadLevels - 1u];

	if ((base_gx + kTileSize <= cells_x) && (base_gy + kTileSize <= cells_z)) {
		const math::SimdVec4 oy_v = math::SimdVec4::splat(oy);
		const math::SimdVec4 sy_v = math::SimdVec4::splat(sy);
		const math::SimdVec4 pos_inf = math::SimdVec4::splat(kInf);
		const math::SimdVec4 neg_inf = math::SimdVec4::splat(-kInf);
		const math::SimdUVec4 exp_mask = math::SimdUVec4::splat(0x7F80'0000u);

		for (uint32_t ly = 0u; ly < kTileSize; ++ly) {
			const uint32_t row0 = (base_gy + ly) * m_width + base_gx;
			const uint32_t row1 = row0 + m_width;
			for (uint32_t lx = 0u; lx < kTileSize; lx += 4u) {
				const math::SimdVec4 h00 = math::SimdVec4::load4(m_heights.data() + row0 + lx);
				const math::SimdVec4 h10 = math::SimdVec4::load4(m_heights.data() + row0 + lx + 1u);
				const math::SimdVec4 h01 = math::SimdVec4::load4(m_heights.data() + row1 + lx);
				const math::SimdVec4 h11 = math::SimdVec4::load4(m_heights.data() + row1 + lx + 1u);
				const math::SimdUVec4 fin =
					(h00.as_u32() & exp_mask).cmp_lt(exp_mask) & (h10.as_u32() & exp_mask).cmp_lt(exp_mask) &
					(h01.as_u32() & exp_mask).cmp_lt(exp_mask) & (h11.as_u32() & exp_mask).cmp_lt(exp_mask);
				const math::SimdVec4 mn = math::SimdVec4::fma(
					math::SimdVec4::min(math::SimdVec4::min(h00, h10), math::SimdVec4::min(h01, h11)), sy_v, oy_v);
				const math::SimdVec4 mx = math::SimdVec4::fma(
					math::SimdVec4::max(math::SimdVec4::max(h00, h10), math::SimdVec4::max(h01, h11)), sy_v, oy_v);
				alignas(16) float mn4[4], mx4[4];
				math::SimdVec4::select(fin, mn, pos_inf).store4(mn4);
				math::SimdVec4::select(fin, mx, neg_inf).store4(mx4);
				const uint32_t lut_row = ly << kTileShift;
				for (uint32_t i = 0u; i < 4u; ++i) {
					const uint32_t m = kMortonLut[lut_row | (lx + i)];
					leaf_min[m] = mn4[i];
					leaf_max[m] = mx4[i];
				}
			}
		}
	} else {
		for (uint32_t ly = 0u; ly < kTileSize; ++ly) {
			const uint32_t gy = base_gy + ly;
			const uint32_t lut_row = ly << kTileShift;
			for (uint32_t lx = 0u; lx < kTileSize; ++lx) {
				const uint32_t gx = base_gx + lx;
				const uint32_t m = kMortonLut[lut_row | lx];
				if (gx >= cells_x || gy >= cells_z) { leaf_min[m] = kInf; leaf_max[m] = -kInf; continue; }
				const uint32_t row0 = gy * m_width + gx;
				const uint32_t row1 = row0 + m_width;
				const float h00 = m_heights[row0], h10 = m_heights[row0 + 1u];
				const float h01 = m_heights[row1], h11 = m_heights[row1 + 1u];
				if (!std::isfinite(h00) || !std::isfinite(h10) || !std::isfinite(h01) || !std::isfinite(h11)) {
					leaf_min[m] = kInf; leaf_max[m] = -kInf; continue;
				}
				leaf_min[m] = oy + std::min(std::min(h00, h10), std::min(h01, h11)) * sy;
				leaf_max[m] = oy + std::max(std::max(h00, h10), std::max(h01, h11)) * sy;
			}
		}
	}

	// Bottom-up 4-wide NEON reduction (levels 5 -> 0; leaves contain no NaNs).
	for (int32_t lvl = static_cast<int32_t>(kQuadLevels) - 2; lvl >= 0; --lvl) {
		const uint32_t u = static_cast<uint32_t>(lvl);
		const uint32_t count = 1u << (2u * u);
		const uint32_t p_off = kLevelOffset[u];
		const uint32_t c_off = kLevelOffset[u + 1u];
		for (uint32_t i = 0u; i < count; ++i) {
			tile.min_y[p_off + i] = math::SimdVec4::load4(tile.min_y + c_off + (i << 2u)).reduce_min();
			tile.max_y[p_off + i] = math::SimdVec4::load4(tile.max_y + c_off + (i << 2u)).reduce_max();
		}
	}
	tile.dirty = false;
}

std::pair<float, float> HeightFieldGrid::tile_root_bounds(uint32_t tx, uint32_t ty) const noexcept {
	if (!is_initialized() || tx >= m_tiles_x || ty >= m_tiles_y) return {kInf, -kInf};
	const TileData &tile = m_tiles[tile_index(tx, ty)];
	return {tile.min_y[0], tile.max_y[0]};
}

void HeightFieldGrid::apply_cached_global_bounds() noexcept {
	if (!is_initialized() || m_global_min_y > m_global_max_y) {
		m_bounds = LocalBounds::empty();
		return;
	}
	m_bounds.min = math::SimdVec3(m_origin.x(), m_global_min_y, m_origin.z());
	m_bounds.max = math::SimdVec3(
		m_origin.x() + static_cast<float>(m_width - 1u) * m_cell_scale.x(),
		m_global_max_y,
		m_origin.z() + static_cast<float>(m_height - 1u) * m_cell_scale.z());
}

void HeightFieldGrid::recompute_global_bounds() noexcept {
	if (!is_initialized()) {
		m_global_min_y = kInf; m_global_max_y = -kInf;
		m_min_owner_tile = m_max_owner_tile = kInvalidIndex;
		m_bounds = LocalBounds::empty();
		return;
	}
	++m_global_rescan_count;
	float min_y = kInf, max_y = -kInf;
	uint32_t min_owner = kInvalidIndex, max_owner = kInvalidIndex;
	for (uint32_t i = 0u; i < static_cast<uint32_t>(m_tiles.size()); ++i) {
		const float tmin = m_tiles[i].min_y[0];
		const float tmax = m_tiles[i].max_y[0];
		if (tmin <= tmax) {
			if (tmin < min_y) { min_y = tmin; min_owner = i; }
			if (tmax > max_y) { max_y = tmax; max_owner = i; }
		}
	}
	m_global_min_y = min_y;
	m_global_max_y = max_y;
	m_min_owner_tile = min_owner;
	m_max_owner_tile = max_owner;
	apply_cached_global_bounds();
}

size_t HeightFieldGrid::commit_dirty_tiles() noexcept {
	core::AlignedBuffer<TileCoord> dummy;
	return commit_dirty_tiles_parallel(nullptr, 0u, dummy);
}

size_t HeightFieldGrid::commit_dirty_tiles(core::AlignedBuffer<TileCoord> &out_dirty_tiles) noexcept {
	return commit_dirty_tiles_parallel(nullptr, 0u, out_dirty_tiles);
}

size_t HeightFieldGrid::commit_dirty_tiles_parallel(
	substrate::JobScheduler *scheduler,
	uint32_t max_tiles_budget,
	core::AlignedBuffer<TileCoord> &out_dirty_tiles) noexcept {
	out_dirty_tiles.clear();
	if (!is_initialized() || m_dirty_count == 0u) return 0u;

	core::AlignedBuffer<TileCoord> pending;
	(void)pending.try_reserve(m_dirty_count);
	uint32_t cur = m_dirty_head;
	while (cur != kInvalidIndex && cur < static_cast<uint32_t>(m_tiles.size())) {
		const uint32_t next = m_tiles[cur].next_dirty;
		m_tiles[cur].next_dirty = kInvalidIndex;
		if (m_tiles[cur].dirty) {
			(void)pending.try_push_back(TileCoord{cur % m_tiles_x, cur / m_tiles_x});
		}
		cur = next;
	}
	m_dirty_head = kInvalidIndex;
	m_dirty_count = 0u;
	if (pending.empty()) return 0u;

	// Canonical (ty, tx) order guarantees bit-exact determinism regardless of mutation history or worker count.
	if (pending.size() > 1u) {
		std::sort(pending.begin(), pending.end(), [](const TileCoord &a, const TileCoord &b) noexcept {
			return (a.ty != b.ty) ? (a.ty < b.ty) : (a.tx < b.tx);
		});
	}

	const uint32_t total = static_cast<uint32_t>(pending.size());
	const uint32_t take = (max_tiles_budget == 0u) ? total : std::min(total, max_tiles_budget);
	for (uint32_t i = total; i > take; --i) {
		const TileCoord tc = pending[i - 1u];
		const uint32_t idx = tile_index(tc.tx, tc.ty);
		m_tiles[idx].dirty = true;
		m_tiles[idx].next_dirty = m_dirty_head;
		m_dirty_head = idx;
		++m_dirty_count;
	}

	core::AlignedBuffer<float> old_min, old_max;
	(void)old_min.try_resize(take, kInf);
	(void)old_max.try_resize(take, -kInf);
	const TileCoord *batch = pending.data();
	for (uint32_t i = 0u; i < take; ++i) {
		const uint32_t idx = tile_index(batch[i].tx, batch[i].ty);
		old_min[i] = m_tiles[idx].min_y[0];
		old_max[i] = m_tiles[idx].max_y[0];
	}

	// Proto A lock: ALWAYS run dirty-tile refits on JobTier::Performance (never JobTier::All for <=50 tiles).
	if (scheduler != nullptr && take >= 2u) {
		scheduler->parallel_for(take, 1u, [&](uint32_t b, uint32_t e) noexcept {
			for (uint32_t i = b; i < e; ++i) {
				refit_tile(batch[i].tx, batch[i].ty);
			}
		}, substrate::JobTier::Performance);
	} else {
		for (uint32_t i = 0u; i < take; ++i) {
			refit_tile(batch[i].tx, batch[i].ty);
		}
	}

	bool need_rescan = (m_min_owner_tile == kInvalidIndex || m_max_owner_tile == kInvalidIndex);
	(void)out_dirty_tiles.try_reserve(take);
	for (uint32_t i = 0u; i < take; ++i) {
		const TileCoord tc = batch[i];
		const uint32_t idx = tile_index(tc.tx, tc.ty);
		const float new_mn = m_tiles[idx].min_y[0];
		const float new_mx = m_tiles[idx].max_y[0];
		const bool valid = (new_mn <= new_mx);
		if (valid && new_mn <= m_global_min_y) {
			m_global_min_y = new_mn;
			m_min_owner_tile = idx;
		} else if (idx == m_min_owner_tile && (!valid || new_mn > old_min[i])) {
			need_rescan = true;
		}
		if (valid && new_mx >= m_global_max_y) {
			m_global_max_y = new_mx;
			m_max_owner_tile = idx;
		} else if (idx == m_max_owner_tile && (!valid || new_mx < old_max[i])) {
			need_rescan = true;
		}
		(void)out_dirty_tiles.try_push_back(tc);
	}

	if (need_rescan) {
		recompute_global_bounds();
	} else {
		apply_cached_global_bounds();
	}
	(void)m_revision.fetch_add(1u, std::memory_order_release);
	return static_cast<size_t>(take);
}

void HeightFieldGrid::refit_tile_unchecked(uint32_t tx, uint32_t ty) noexcept {
	refit_tile(tx, ty);
}

size_t HeightFieldGrid::finish_dirty_commit(std::span<const TileCoord> dirty_tiles) noexcept {
	if (!is_initialized() || dirty_tiles.empty()) return 0u;
	// Clear any matching entries from the intrusive dirty list so dirty_tile_count stays exact.
	if (m_dirty_count > 0u) {
		uint32_t cur = m_dirty_head;
		uint32_t prev = kInvalidIndex;
		while (cur != kInvalidIndex && cur < static_cast<uint32_t>(m_tiles.size())) {
			const uint32_t next = m_tiles[cur].next_dirty;
			if (!m_tiles[cur].dirty) {
				m_tiles[cur].next_dirty = kInvalidIndex;
				if (prev == kInvalidIndex) m_dirty_head = next;
				else m_tiles[prev].next_dirty = next;
				if (m_dirty_count > 0u) --m_dirty_count;
			} else {
				prev = cur;
			}
			cur = next;
		}
	}
	recompute_global_bounds();
	(void)m_revision.fetch_add(1u, std::memory_order_release);
	return dirty_tiles.size();
}

void HeightFieldGrid::finish_height_restore(uint64_t restored_revision) noexcept {
	if (!is_initialized()) return;
	uint32_t cur = m_dirty_head;
	while (cur != kInvalidIndex && cur < static_cast<uint32_t>(m_tiles.size())) {
		const uint32_t next = m_tiles[cur].next_dirty;
		m_tiles[cur].next_dirty = kInvalidIndex;
		if (m_tiles[cur].dirty) refit_tile(cur % m_tiles_x, cur / m_tiles_x);
		cur = next;
	}
	m_dirty_head = kInvalidIndex;
	m_dirty_count = 0u;
	recompute_global_bounds();
	m_revision.store(restored_revision, std::memory_order_release);
}

HeightSample HeightFieldGrid::sample_height(float world_x, float world_z) const noexcept {
	HeightSample result{};
	if (!is_initialized() || !std::isfinite(world_x) || !std::isfinite(world_z)) return result;
	const float fx = (world_x - m_origin.x()) / m_cell_scale.x();
	const float fz = (world_z - m_origin.z()) / m_cell_scale.z();
	if (fx < 0.0f || fz < 0.0f || fx > static_cast<float>(m_width - 1u) || fz > static_cast<float>(m_height - 1u)) {
		return result;
	}
	const uint32_t gx = std::min<uint32_t>(static_cast<uint32_t>(std::floor(fx)), m_width - 2u);
	const uint32_t gy = std::min<uint32_t>(static_cast<uint32_t>(std::floor(fz)), m_height - 2u);
	const uint32_t row0 = gy * m_width + gx;
	const uint32_t row1 = row0 + m_width;
	const float h00 = m_heights[row0], h10 = m_heights[row0 + 1u];
	const float h01 = m_heights[row1], h11 = m_heights[row1 + 1u];
	if (!std::isfinite(h00) || !std::isfinite(h10) || !std::isfinite(h01) || !std::isfinite(h11)) return result;

	const float u = std::clamp(fx - static_cast<float>(gx), 0.0f, 1.0f);
	const float v = std::clamp(fz - static_cast<float>(gy), 0.0f, 1.0f);
	const float h0 = h00 + (h10 - h00) * u;
	const float h1 = h01 + (h11 - h01) * u;
	const float dh_dx = (((1.0f - v) * (h10 - h00)) + (v * (h11 - h01))) * (m_cell_scale.y() / m_cell_scale.x());
	const float dh_dz = (((1.0f - u) * (h01 - h00)) + (u * (h11 - h10))) * (m_cell_scale.y() / m_cell_scale.z());

	result.height = m_origin.y() + (h0 + (h1 - h0) * v) * m_cell_scale.y();
	result.normal = math::SimdVec3(-dh_dx, 1.0f, -dh_dz).normalized_or(math::SimdVec3::unit_y());
	result.material_id = m_materials[gy * (m_width - 1u) + gx];
	result.valid = true;
	return result;
}

bool HeightFieldGrid::ray_cast_tile(
	uint32_t tx, uint32_t ty, const Ray3f &ray, math::SimdVec3 inv_dir,
	float t_tile_min, float t_tile_max, RayHit &io_best) const noexcept {
	const TileData &tile = m_tiles[tile_index(tx, ty)];
	if (tile.min_y[0] > tile.max_y[0]) return false;

	const uint32_t base_gx = tx << kTileShift, base_gy = ty << kTileShift;
	const uint32_t cells_x = m_width - 1u, cells_z = m_height - 1u;
	const float ox = m_origin.x(), oz = m_origin.z();
	const float sx = m_cell_scale.x(), sz = m_cell_scale.z();

	float root_t0 = 0.0f, root_t1 = 0.0f;
	if (!intersect_ray_aabb_slab(
		    ray, inv_dir,
		    ox + static_cast<float>(base_gx) * sx, tile.min_y[0], oz + static_cast<float>(base_gy) * sz,
		    ox + static_cast<float>(base_gx + kTileSize) * sx, tile.max_y[0],
		    oz + static_cast<float>(base_gy + kTileSize) * sz,
		    t_tile_min, std::min(t_tile_max, io_best.t), root_t0, root_t1)) {
		return false;
	}

	struct StackEntry { uint32_t level, lx, ly, morton; float t_enter, t_exit; };
	StackEntry stack[32];
	uint32_t sp = 0u;
	stack[sp++] = StackEntry{0u, 0u, 0u, 0u, root_t0, root_t1};
	bool any_hit = false;

	while (sp > 0u) {
		const StackEntry node = stack[--sp];
		if (node.t_enter > io_best.t) continue;

		if (node.level == kQuadLevels - 1u) {
			const uint32_t gx = base_gx + node.lx, gy = base_gy + node.ly;
			if (gx >= cells_x || gy >= cells_z) continue;
			const uint32_t row0 = gy * m_width + gx, row1 = row0 + m_width;
			const float h00 = m_heights[row0], h10 = m_heights[row0 + 1u];
			const float h01 = m_heights[row1], h11 = m_heights[row1 + 1u];
			if (!std::isfinite(h00) || !std::isfinite(h10) || !std::isfinite(h01) || !std::isfinite(h11)) continue;

			const math::SimdVec3 p00 = sample_world_pos(gx, gy, h00);
			const math::SimdVec3 p10 = sample_world_pos(gx + 1u, gy, h10);
			const math::SimdVec3 p01 = sample_world_pos(gx, gy + 1u, h01);
			const math::SimdVec3 p11 = sample_world_pos(gx + 1u, gy + 1u, h11);
			const MaterialId mat = m_materials[gy * cells_x + gx];

			auto test_tri = [&](math::SimdVec3 a, math::SimdVec3 b, math::SimdVec3 c, uint32_t half) noexcept {
				float ht = 0.0f;
				math::SimdVec3 hn;
				if (intersect_ray_triangle(ray, a, b, c, io_best.t, ht, hn) && (!io_best.hit || ht < io_best.t)) {
					io_best.hit = true;
					io_best.t = ht;
					io_best.normal = hn;
					io_best.sub_shape = encode_sub_shape_id(gx, gy, half);
					io_best.material_id = mat;
					any_hit = true;
				}
			};
			test_tri(p00, p01, p11, 0u);
			test_tri(p00, p11, p10, 1u);
			continue;
		}

		const uint32_t next_lvl = node.level + 1u;
		const uint32_t half = kTileSize >> next_lvl;
		const uint32_t child_base = node.morton << 2u;
		const uint32_t next_off = kLevelOffset[next_lvl] + child_base;

		// 4-wide NEON height-range pre-filter.
		const math::SimdVec4 cmin = math::SimdVec4::load4(tile.min_y + next_off);
		const math::SimdVec4 cmax = math::SimdVec4::load4(tile.max_y + next_off);
		const float ya = ray.origin.y() + ray.direction.y() * node.t_enter;
		const float yb = ray.origin.y() + ray.direction.y() * node.t_exit;
		const uint32_t mask = (cmin.cmp_le(cmax) & cmax.cmp_ge(math::SimdVec4::splat(std::min(ya, yb) - kBoxPad)) &
		                       cmin.cmp_le(math::SimdVec4::splat(std::max(ya, yb) + kBoxPad))).movemask_nz();
		if (mask == 0u) continue;

		alignas(16) float min_y4[4], max_y4[4];
		cmin.store4(min_y4);
		cmax.store4(max_y4);

		alignas(16) float hit_t0[4] = {kInf, kInf, kInf, kInf};
		alignas(16) float hit_t1[4] = {kInf, kInf, kInf, kInf};
		alignas(16) uint32_t hit_bits[4] = {0u, 0u, 0u, 0u};
		const float limit_t = std::min(node.t_exit, io_best.t);

		for (uint32_t c = 0u; c < 4u; ++c) {
			if ((mask & (1u << c)) == 0u) continue;
			const float min_x = ox + static_cast<float>(base_gx + node.lx + ((c & 1u) ? half : 0u)) * sx;
			const float min_z = oz + static_cast<float>(base_gy + node.ly + ((c & 2u) ? half : 0u)) * sz;
			float ct0 = 0.0f, ct1 = 0.0f;
			if (intersect_ray_aabb_slab(
				    ray, inv_dir, min_x, min_y4[c], min_z,
				    min_x + static_cast<float>(half) * sx, max_y4[c], min_z + static_cast<float>(half) * sz,
				    node.t_enter, limit_t, ct0, ct1)) {
				hit_t0[c] = ct0; hit_t1[c] = ct1; hit_bits[c] = 0xFFFF'FFFFu;
			}
		}

		math::SimdVec4 t0_v = math::SimdVec4::load4(hit_t0);
		math::SimdUVec4 idx_v(0u, 1u, 2u, 3u);
		const uint32_t hit_count = math::sort4_true_ascending(math::SimdUVec4::load4(hit_bits), t0_v, idx_v);
		for (int32_t i = static_cast<int32_t>(hit_count) - 1; i >= 0; --i) {
			const uint32_t c = idx_v[static_cast<uint32_t>(i)];
			stack[sp++] = StackEntry{
				next_lvl, node.lx + ((c & 1u) ? half : 0u), node.ly + ((c & 2u) ? half : 0u),
				child_base | c, hit_t0[c], hit_t1[c]};
		}
	}
	return any_hit;
}

RayHit HeightFieldGrid::ray_cast(const Ray3f &ray) const noexcept {
	RayHit best{};
	if (!is_initialized() || !m_bounds.is_valid() || ray.max_t < 0.0f ||
	    !ray.origin.is_finite() || !ray.direction.is_finite()) {
		return best;
	}
	const math::SimdVec3 inv_dir(
		(std::abs(ray.direction.x()) > kDirEps) ? (1.0f / ray.direction.x()) : 0.0f,
		(std::abs(ray.direction.y()) > kDirEps) ? (1.0f / ray.direction.y()) : 0.0f,
		(std::abs(ray.direction.z()) > kDirEps) ? (1.0f / ray.direction.z()) : 0.0f);

	float t_enter = 0.0f, t_exit = 0.0f;
	if (!intersect_ray_aabb_slab(
		    ray, inv_dir, m_bounds.min.x(), m_bounds.min.y(), m_bounds.min.z(),
		    m_bounds.max.x(), m_bounds.max.y(), m_bounds.max.z(), 0.0f, ray.max_t, t_enter, t_exit)) {
		return best;
	}
	best.t = ray.max_t;

	// 2D Amanatides & Woo DDA across 64x64 tiles.
	const float tile_w = static_cast<float>(kTileSize) * m_cell_scale.x();
	const float tile_d = static_cast<float>(kTileSize) * m_cell_scale.z();
	const math::SimdVec3 p_start = math::SimdVec3::fma(ray.direction, math::SimdVec3::splat(t_enter), ray.origin);
	int32_t tx = std::clamp<int32_t>(static_cast<int32_t>(std::floor((p_start.x() - m_origin.x()) / tile_w)), 0, static_cast<int32_t>(m_tiles_x) - 1);
	int32_t ty = std::clamp<int32_t>(static_cast<int32_t>(std::floor((p_start.z() - m_origin.z()) / tile_d)), 0, static_cast<int32_t>(m_tiles_y) - 1);
	const int32_t step_x = (std::abs(ray.direction.x()) <= kDirEps) ? 0 : (ray.direction.x() > 0.0f ? 1 : -1);
	const int32_t step_y = (std::abs(ray.direction.z()) <= kDirEps) ? 0 : (ray.direction.z() > 0.0f ? 1 : -1);

	float t_max_x = (step_x != 0) ? ((m_origin.x() + static_cast<float>(tx + (step_x > 0 ? 1 : 0)) * tile_w - ray.origin.x()) * inv_dir.x()) : kInf;
	float t_max_y = (step_y != 0) ? ((m_origin.z() + static_cast<float>(ty + (step_y > 0 ? 1 : 0)) * tile_d - ray.origin.z()) * inv_dir.z()) : kInf;
	const float t_delta_x = (step_x != 0) ? (static_cast<float>(step_x) * tile_w * inv_dir.x()) : kInf;
	const float t_delta_y = (step_y != 0) ? (static_cast<float>(step_y) * tile_d * inv_dir.z()) : kInf;

	float t_curr = t_enter;
	const uint32_t max_steps = m_tiles_x + m_tiles_y + 2u;
	for (uint32_t step = 0u; step < max_steps; ++step) {
		const float t_next = std::min(std::min(t_max_x, t_max_y), t_exit);
		(void)ray_cast_tile(static_cast<uint32_t>(tx), static_cast<uint32_t>(ty), ray, inv_dir,
			std::max(t_curr - kBoxPad, t_enter), std::min(t_next + kBoxPad, t_exit), best);
		if ((best.hit && best.t <= t_next) || t_next >= t_exit) break;
		if (t_max_x < t_max_y) { t_curr = t_max_x; t_max_x += t_delta_x; tx += step_x; }
		else { t_curr = t_max_y; t_max_y += t_delta_y; ty += step_y; }
		if (tx < 0 || ty < 0 || tx >= static_cast<int32_t>(m_tiles_x) || ty >= static_cast<int32_t>(m_tiles_y)) break;
	}
	return best;
}

double HeightFieldGrid::total_volume_above(float base_y) const noexcept {
	if (!is_initialized()) return 0.0;
	const double sx = static_cast<double>(m_cell_scale.x());
	const double sy = static_cast<double>(m_cell_scale.y());
	const double sz = static_cast<double>(m_cell_scale.z());
	const double oy = static_cast<double>(m_origin.y()) - static_cast<double>(base_y);
	const double half_area = 0.5 * sx * sz;
	double total = 0.0;
	for (uint32_t gy = 0u; gy + 1u < m_height; ++gy) {
		const uint32_t row0 = gy * m_width, row1 = row0 + m_width;
		for (uint32_t gx = 0u; gx + 1u < m_width; ++gx) {
			const float h00 = m_heights[row0 + gx], h10 = m_heights[row0 + gx + 1u];
			const float h01 = m_heights[row1 + gx], h11 = m_heights[row1 + gx + 1u];
			if (!std::isfinite(h00) || !std::isfinite(h10) || !std::isfinite(h01) || !std::isfinite(h11)) continue;
			const double y00 = oy + static_cast<double>(h00) * sy, y10 = oy + static_cast<double>(h10) * sy;
			const double y01 = oy + static_cast<double>(h01) * sy, y11 = oy + static_cast<double>(h11) * sy;
			if (y00 >= 0.0 && y10 >= 0.0 && y01 >= 0.0 && y11 >= 0.0) {
				total += half_area * ((y00 + y01 + y11) + (y00 + y11 + y10)) / 3.0;
			} else if (y00 > 0.0 || y10 > 0.0 || y01 > 0.0 || y11 > 0.0) {
				total += clip_tri_vol_above_zero(0.0, y00, 0.0, 0.0, y01, sz, sx, y11, sz);
				total += clip_tri_vol_above_zero(0.0, y00, 0.0, sx, y11, sz, sx, y10, 0.0);
			}
		}
	}
	return total;
}

bool HeightFieldGrid::is_tile_dirty(uint32_t tx, uint32_t ty) const noexcept {
	return (tx < m_tiles_x && ty < m_tiles_y) ? m_tiles[tile_index(tx, ty)].dirty : false;
}

size_t HeightFieldGrid::dirty_tile_count() const noexcept {
	return static_cast<size_t>(m_dirty_count);
}

float HeightFieldGrid::height_at(uint32_t gx, uint32_t gy) const noexcept {
	if (gx >= m_width || gy >= m_height) return std::numeric_limits<float>::quiet_NaN();
	return m_heights[static_cast<size_t>(gy) * m_width + gx];
}

MaterialId HeightFieldGrid::material_at(uint32_t gx, uint32_t gy) const noexcept {
	if (!is_initialized() || gx >= (m_width - 1u) || gy >= (m_height - 1u)) return kDefaultMaterialId;
	return m_materials[static_cast<size_t>(gy) * (m_width - 1u) + gx];
}

bool HeightFieldGrid::is_hole_sample(uint32_t gx, uint32_t gy) const noexcept {
	return !std::isfinite(height_at(gx, gy));
}

bool HeightFieldGrid::is_hole_cell(uint32_t gx, uint32_t gy) const noexcept {
	if (!is_initialized() || gx >= (m_width - 1u) || gy >= (m_height - 1u)) return true;
	const uint32_t row0 = gy * m_width + gx, row1 = row0 + m_width;
	return !std::isfinite(m_heights[row0]) || !std::isfinite(m_heights[row0 + 1u]) ||
	       !std::isfinite(m_heights[row1]) || !std::isfinite(m_heights[row1 + 1u]);
}

} // namespace boil::geom

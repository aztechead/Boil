// Boil Physics Engine — Layer 5 Deterministic Sort-and-Coalesce Crater Batching
// SPDX-License-Identifier: MIT

#include "L5_domains/terrain/crater_batch.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>

namespace boil::terrain {

namespace {

constexpr float kMaxReposeRad = 1.48f;
constexpr float kMinYieldPa = 1.0f;
constexpr float kMinImpactSpeedMs = 0.75f;
constexpr double kWeightEps = 1.0e-18;

constexpr uint8_t kFlagValid = 1u << 0u;
constexpr uint8_t kFlagBowl = 1u << 1u;
constexpr uint8_t kFlagRim = 1u << 2u;

struct NeighborOffset {
	int32_t dx;
	int32_t dy;
	bool is_diag;
};

constexpr NeighborOffset kNeighbors[8] = {
	{-1, 0, false}, {1, 0, false}, {0, -1, false}, {0, 1, false},
	{-1, -1, true}, {1, -1, true}, {-1, 1, true}, {1, 1, true},
};

[[nodiscard]] bool is_valid_cell(const geom::HeightFieldGrid &hf, int32_t cx, int32_t cy) noexcept {
	if (cx < 0 || cy < 0 ||
	    cx >= static_cast<int32_t>(hf.width() - 1u) ||
	    cy >= static_cast<int32_t>(hf.height() - 1u)) {
		return false;
	}
	return !hf.is_hole_cell(static_cast<uint32_t>(cx), static_cast<uint32_t>(cy));
}

[[nodiscard]] double vertex_volume_weight(
	const geom::HeightFieldGrid &hf, int32_t gx, int32_t gy, double cell_area_over_6) noexcept {
	if (hf.is_hole_sample(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy))) return 0.0;
	uint32_t hits = 0u;
	if (is_valid_cell(hf, gx, gy)) hits += 2u;
	if (is_valid_cell(hf, gx - 1, gy)) hits += 1u;
	if (is_valid_cell(hf, gx, gy - 1)) hits += 1u;
	if (is_valid_cell(hf, gx - 1, gy - 1)) hits += 2u;
	return static_cast<double>(hits) * cell_area_over_6;
}

[[nodiscard]] BOIL_FORCE_INLINE double rim_bump_c1(double u) noexcept {
	const double s = u * (1.0 - u);
	return 16.0 * s * s;
}

[[nodiscard]] BOIL_FORCE_INLINE double quantize_f32(double v) noexcept {
	return static_cast<double>(static_cast<float>(v));
}

[[nodiscard]] bool is_finite_params(const CraterParams &p) noexcept {
	return std::isfinite(p.energy_threshold_j) && std::isfinite(p.radius_scale) &&
	       std::isfinite(p.depth_ratio) && std::isfinite(p.rim_outer_factor) &&
	       std::isfinite(p.max_crater_radius) && std::isfinite(p.max_crater_depth) &&
	       p.max_crater_radius > 0.0f && p.max_crater_depth > 0.0f &&
	       p.radius_scale >= 0.0f && p.depth_ratio > 0.0f;
}

[[nodiscard]] uint32_t uf_find(uint32_t *parent, uint32_t x) noexcept {
	while (parent[x] != x) {
		parent[x] = parent[parent[x]];
		x = parent[x];
	}
	return x;
}

void uf_union(uint32_t *parent, uint32_t a, uint32_t b) noexcept {
	const uint32_t ra = uf_find(parent, a);
	const uint32_t rb = uf_find(parent, b);
	if (ra == rb) return;
	if (ra < rb) parent[rb] = ra;
	else parent[ra] = rb;
}

[[nodiscard]] uint32_t estimate_touched_tiles(int32_t gx0, int32_t gx1, int32_t gy0, int32_t gy1) noexcept {
	const uint32_t tx0 = static_cast<uint32_t>(std::max(0, gx0)) >> geom::HeightFieldGrid::kTileShift;
	const uint32_t tx1 = static_cast<uint32_t>(std::max(0, gx1)) >> geom::HeightFieldGrid::kTileShift;
	const uint32_t ty0 = static_cast<uint32_t>(std::max(0, gy0)) >> geom::HeightFieldGrid::kTileShift;
	const uint32_t ty1 = static_cast<uint32_t>(std::max(0, gy1)) >> geom::HeightFieldGrid::kTileShift;
	return (tx1 - tx0 + 1u) * (ty1 - ty0 + 1u);
}

void relax_cluster_fct(
	double *heights, const double *weights, const uint8_t *flags,
	double *flux, double *cap_scale,
	uint32_t pw, uint32_t ph, double sx, double sy, double sz, double max_slope, uint32_t iters) noexcept {
	if (iters == 0u || pw < 2u || ph < 2u || sy <= 0.0 || max_slope < 0.0) return;
	const size_t cnt = static_cast<size_t>(pw) * ph;
	const double max_dx = max_slope * sx, max_dz = max_slope * sz, max_dd = max_slope * std::hypot(sx, sz);
	const double inv_sy = 1.0 / sy;
	constexpr double kRelax = 0.5;
	for (uint32_t it = 0u; it < iters; ++it) {
		std::fill_n(flux, cnt, 0.0);
		std::fill_n(cap_scale, cnt, 0.0);
		bool any_flow = false;
		auto emit = [&](size_t idx, uint32_t px, uint32_t py, bool measure) noexcept {
			const double hu = heights[idx], wu = weights[idx];
			double ex[8]{};
			size_t ni[8]{};
			uint32_t nc = 0u;
			double mx_ex = 0.0, sum_ex = 0.0;
			for (uint32_t k = 0u; k < 8u; ++k) {
				const int32_t nx = static_cast<int32_t>(px) + kNeighbors[k].dx;
				const int32_t ny = static_cast<int32_t>(py) + kNeighbors[k].dy;
				if (nx < 0 || ny < 0 || nx >= static_cast<int32_t>(pw) || ny >= static_cast<int32_t>(ph)) continue;
				const size_t j = static_cast<size_t>(ny) * pw + static_cast<size_t>(nx);
				if ((flags[j] & kFlagValid) == 0u) continue;
				const double md = kNeighbors[k].is_diag ? max_dd : ((kNeighbors[k].dx != 0) ? max_dx : max_dz);
				const double e = (hu - heights[j]) * sy - md;
				if (e > 0.0) { ex[nc] = e; ni[nc] = j; mx_ex = std::max(mx_ex, e); sum_ex += e; ++nc; }
			}
			if (nc == 0u || sum_ex <= 0.0) return;
			const double tdv = kRelax * mx_ex * wu;
			const double inv_s = 1.0 / sum_ex;
			if (measure) {
				for (uint32_t i = 0u; i < nc; ++i) {
					flux[ni[i]] += tdv * (ex[i] * inv_s);
					cap_scale[ni[i]] = std::max(cap_scale[ni[i]], kRelax * ex[i] * weights[ni[i]]);
				}
			} else {
				double em = 0.0;
				for (uint32_t i = 0u; i < nc; ++i) {
					const double dv = tdv * (ex[i] * inv_s) * cap_scale[ni[i]];
					flux[ni[i]] += dv;
					em += dv;
				}
				flux[idx] -= em;
			}
			any_flow = true;
		};
		for (uint32_t py = 0u; py < ph; ++py) {
			const size_t row = static_cast<size_t>(py) * pw;
			for (uint32_t px = 0u; px < pw; ++px) {
				if ((flags[row + px] & kFlagValid) != 0u) emit(row + px, px, py, true);
			}
		}
		if (!any_flow) break;
		for (size_t i = 0u; i < cnt; ++i) {
			cap_scale[i] = (flux[i] > cap_scale[i] && flux[i] > 0.0) ? (cap_scale[i] / flux[i]) : 1.0;
			flux[i] = 0.0;
		}
		for (uint32_t py = 0u; py < ph; ++py) {
			const size_t row = static_cast<size_t>(py) * pw;
			for (uint32_t px = 0u; px < pw; ++px) {
				if ((flags[row + px] & kFlagValid) != 0u) emit(row + px, px, py, false);
			}
		}
		for (size_t i = 0u; i < cnt; ++i) {
			if ((flags[i] & kFlagValid) != 0u) {
				heights[i] += (flux[i] / weights[i]) * inv_sy;
			}
		}
	}
}

} // namespace

bool prepare_crater_op(
	const geom::HeightFieldGrid &hf,
	const matter::MaterialTable &materials,
	const matter::SpacePos &terrain_origin,
	const CraterParams &params,
	const matter::ImpactEvent &event,
	bool bypass_threshold,
	PreparedCraterOp &out_op) noexcept {
	if (!hf.is_initialized() || !is_finite_params(params) ||
	    !event.world_point.is_finite() || !std::isfinite(event.kinetic_energy) ||
	    !std::isfinite(event.normal_impulse) || !std::isfinite(event.footprint_radius) ||
	    (!bypass_threshold && event.kinetic_energy < params.energy_threshold_j) ||
	    event.kinetic_energy <= 0.0f) {
		return false;
	}
	if (!bypass_threshold && event.normal_impulse > 0.0f &&
	    (2.0f * event.kinetic_energy) < (kMinImpactSpeedMs * event.normal_impulse)) {
		return false;
	}

	const math::SimdDVec3 rel = event.world_point - terrain_origin;
	const math::SimdVec3 hf_origin = hf.origin();
	const math::SimdVec3 scale = hf.cell_scale();
	const double scale_x = static_cast<double>(scale.x());
	const double scale_z = static_cast<double>(scale.z());
	const double local_x = rel.x() - static_cast<double>(hf_origin.x());
	const double local_z = rel.z() - static_cast<double>(hf_origin.z());
	const int32_t max_gx = static_cast<int32_t>(hf.width() - 1u);
	const int32_t max_gy = static_cast<int32_t>(hf.height() - 1u);
	const double cfx = local_x / scale_x;
	const double cfz = local_z / scale_z;
	if (!std::isfinite(cfx) || !std::isfinite(cfz)) return false;

	MaterialId mat_id = event.terrain_material;
	if (mat_id == kDefaultMaterialId && max_gx >= 1 && max_gy >= 1) {
		const int32_t cgx = static_cast<int32_t>(std::clamp(std::floor(cfx), 0.0, static_cast<double>(max_gx - 1)));
		const int32_t cgy = static_cast<int32_t>(std::clamp(std::floor(cfz), 0.0, static_cast<double>(max_gy - 1)));
		const MaterialId cell_mat = hf.material_at(static_cast<uint32_t>(cgx), static_cast<uint32_t>(cgy));
		if (materials.is_valid(cell_mat)) mat_id = cell_mat;
	}
	const matter::PhysicsMaterial &mat = materials.get(mat_id);
	const float yield_pa = std::max(mat.hardness, kMinYieldPa);
	const float compaction = std::clamp(mat.compaction, 0.0f, 1.0f);
	const float repose_rad = std::clamp(mat.angle_of_repose_rad, 0.0f, kMaxReposeRad);

	const float rf = std::clamp(std::max(event.footprint_radius, 0.0f), 0.0f, params.max_crater_radius);
	const float energy_r = params.radius_scale * std::cbrt(event.kinetic_energy / yield_pa);
	const float radius = std::clamp(std::max(rf, energy_r), rf, params.max_crater_radius);
	const float depth = std::clamp(0.5f * params.depth_ratio * (radius + energy_r), 0.0f, params.max_crater_depth);
	if (radius <= 0.0f || depth <= 0.0f) return false;

	const bool has_rim = (params.rim_outer_factor > 1.0f) && (compaction < 1.0f);
	const float rim_outer = has_rim ? (radius * params.rim_outer_factor) : radius;
	const float cell_diag = std::hypot(scale.x(), scale.z());
	const float reach = rim_outer + (has_rim ? cell_diag : 0.0f);
	const int32_t talus_pad = (params.talus_relax_iters > 0u)
		? static_cast<int32_t>(std::min<uint32_t>(params.talus_relax_iters + 1u, 16u))
		: 0;

	const double fx0 = std::floor((local_x - reach) / scale_x) - static_cast<double>(talus_pad);
	const double fx1 = std::ceil((local_x + reach) / scale_x) + static_cast<double>(talus_pad);
	const double fz0 = std::floor((local_z - reach) / scale_z) - static_cast<double>(talus_pad);
	const double fz1 = std::ceil((local_z + reach) / scale_z) + static_cast<double>(talus_pad);
	if (!std::isfinite(fx0) || !std::isfinite(fx1) || !std::isfinite(fz0) || !std::isfinite(fz1) ||
	    fx1 < 0.0 || fx0 > static_cast<double>(max_gx) || fz1 < 0.0 || fz0 > static_cast<double>(max_gy)) {
		return false;
	}
	const int32_t gx0 = static_cast<int32_t>(std::max(0.0, fx0));
	const int32_t gx1 = static_cast<int32_t>(std::min(static_cast<double>(max_gx), fx1));
	const int32_t gy0 = static_cast<int32_t>(std::max(0.0, fz0));
	const int32_t gy1 = static_cast<int32_t>(std::min(static_cast<double>(max_gy), fz1));
	if (gx0 > gx1 || gy0 > gy1) return false;

	out_op = PreparedCraterOp{
		event, radius, depth, rim_outer, compaction,
		static_cast<double>(std::tan(repose_rad)), local_x, local_z,
		gx0, gx1, gy0, gy1, has_rim, bypass_threshold};
	return true;
}

void build_crater_clusters(
	core::AlignedBuffer<PreparedCraterOp> &io_ops,
	CraterBatchScratch &scratch) noexcept {
	scratch.clusters.clear();
	const uint32_t n = static_cast<uint32_t>(io_ops.size());
	if (n == 0u) return;

	// Canonical sort guarantees bit-exact clustering across input orders and thread counts.
	std::sort(io_ops.begin(), io_ops.end(), [](const PreparedCraterOp &a, const PreparedCraterOp &b) noexcept {
		if (a.gy0 != b.gy0) return a.gy0 < b.gy0;
		if (a.gx0 != b.gx0) return a.gx0 < b.gx0;
		if (a.event.terrain_slot != b.event.terrain_slot) return a.event.terrain_slot < b.event.terrain_slot;
		if (a.event.impactor_slot != b.event.impactor_slot) return a.event.impactor_slot < b.event.impactor_slot;
		return a.event.kinetic_energy > b.event.kinetic_energy;
	});

	if (scratch.parent.try_resize(n) != ErrorCode::Ok ||
	    scratch.comp_to_cluster.try_resize(n, kInvalidIndex) != ErrorCode::Ok ||
	    scratch.sorted_ops.try_resize(n) != ErrorCode::Ok) {
		return;
	}
	uint32_t *parent = scratch.parent.data();
	for (uint32_t i = 0u; i < n; ++i) parent[i] = i;

	// Sweep overlapping padded AABBs (sorted by gy0 -> early break on gy0 > a.gy1).
	for (uint32_t i = 0u; i < n; ++i) {
		const PreparedCraterOp &a = io_ops[i];
		for (uint32_t j = i + 1u; j < n; ++j) {
			const PreparedCraterOp &b = io_ops[j];
			if (b.gy0 > a.gy1) break;
			if (b.event.terrain_slot == a.event.terrain_slot &&
			    b.gx0 <= a.gx1 && b.gx1 >= a.gx0 && b.gy0 <= a.gy1 && b.gy1 >= a.gy0) {
				uf_union(parent, i, j);
			}
		}
	}

	std::fill_n(scratch.comp_to_cluster.data(), n, kInvalidIndex);
	for (uint32_t i = 0u; i < n; ++i) {
		const uint32_t r = uf_find(parent, i);
		uint32_t cid = scratch.comp_to_cluster[r];
		const PreparedCraterOp &op = io_ops[i];
		if (cid == kInvalidIndex) {
			cid = static_cast<uint32_t>(scratch.clusters.size());
			scratch.comp_to_cluster[r] = cid;
			(void)scratch.clusters.try_push_back(CraterCluster{0u, 1u, op.gx0, op.gx1, op.gy0, op.gy1, 0u});
		} else {
			CraterCluster &cl = scratch.clusters[cid];
			cl.gx0 = std::min(cl.gx0, op.gx0);
			cl.gx1 = std::max(cl.gx1, op.gx1);
			cl.gy0 = std::min(cl.gy0, op.gy0);
			cl.gy1 = std::max(cl.gy1, op.gy1);
			++cl.op_count;
		}
	}

	uint32_t cursor = 0u;
	for (CraterCluster &cl : scratch.clusters.span()) {
		cl.op_begin = cursor;
		cl.estimated_tiles = estimate_touched_tiles(cl.gx0, cl.gx1, cl.gy0, cl.gy1);
		cursor += cl.op_count;
		cl.op_count = 0u;
	}
	for (uint32_t i = 0u; i < n; ++i) {
		const uint32_t cid = scratch.comp_to_cluster[uf_find(parent, i)];
		CraterCluster &cl = scratch.clusters[cid];
		scratch.sorted_ops[cl.op_begin + cl.op_count++] = io_ops[i];
	}
	std::copy_n(scratch.sorted_ops.data(), n, io_ops.data());
}

CraterClusterResult apply_crater_cluster_deferred(
	geom::HeightFieldGrid &hf,
	const CraterParams &params,
	std::span<const PreparedCraterOp> cluster_ops,
	const CraterCluster &cluster,
	CraterBatchScratch &scratch) noexcept {
	CraterClusterResult res{};
	if (cluster_ops.empty() || cluster.gx0 > cluster.gx1 || cluster.gy0 > cluster.gy1) return res;

	const uint32_t pw = static_cast<uint32_t>(cluster.gx1 - cluster.gx0 + 1);
	const uint32_t ph = static_cast<uint32_t>(cluster.gy1 - cluster.gy0 + 1);
	const size_t cnt = static_cast<size_t>(pw) * ph;
	if (scratch.patch_cur.try_resize(cnt) != ErrorCode::Ok ||
	    scratch.patch_orig.try_resize(cnt) != ErrorCode::Ok ||
	    scratch.patch_weights.try_resize(cnt) != ErrorCode::Ok ||
	    scratch.patch_rim.try_resize(cnt) != ErrorCode::Ok ||
	    scratch.patch_flux.try_resize(cnt) != ErrorCode::Ok ||
	    scratch.patch_cap.try_resize(cnt) != ErrorCode::Ok ||
	    scratch.patch_flags.try_resize(cnt) != ErrorCode::Ok) {
		return res;
	}

	const math::SimdVec3 sc = hf.cell_scale();
	const double sx = static_cast<double>(sc.x());
	const double sy = static_cast<double>(sc.y());
	const double sz = static_cast<double>(sc.z());
	const double area_over_6 = (sx * sz) / 6.0;
	const int32_t max_gx = static_cast<int32_t>(hf.width() - 1u);
	const int32_t max_gy = static_cast<int32_t>(hf.height() - 1u);
	const float cell_diag = std::hypot(sc.x(), sc.z());

	for (uint32_t py = 0u; py < ph; ++py) {
		const int32_t gy = cluster.gy0 + static_cast<int32_t>(py);
		const size_t row = static_cast<size_t>(py) * pw;
		for (uint32_t px = 0u; px < pw; ++px) {
			const int32_t gx = cluster.gx0 + static_cast<int32_t>(px);
			const size_t idx = row + px;
			const float hf_val = hf.height_at(static_cast<uint32_t>(gx), static_cast<uint32_t>(gy));
			const double w = std::isfinite(hf_val) ? vertex_volume_weight(hf, gx, gy, area_over_6) : 0.0;
			scratch.patch_cur[idx] = static_cast<double>(hf_val);
			scratch.patch_orig[idx] = static_cast<double>(hf_val);
			scratch.patch_weights[idx] = w;
			scratch.patch_rim[idx] = 0.0;
			scratch.patch_flags[idx] = (std::isfinite(hf_val) && w > kWeightEps) ? kFlagValid : 0u;
		}
	}

	double cl_exc = 0.0;
	double cl_rim_w = 0.0;
	float max_r = 0.0f, max_d = 0.0f;
	float compaction = cluster_ops[0].compaction;
	double max_slope = cluster_ops[0].max_slope;
	bool any_rim = false;

	// Pass 1: Excavate all bowls in cluster and accumulate rim shapes (bowl always wins over rim!).
	for (const PreparedCraterOp &op : cluster_ops) {
		compaction = op.compaction;
		max_slope = std::min(max_slope, op.max_slope);
		max_r = std::max(max_r, op.radius);
		max_d = std::max(max_d, op.depth);
		any_rim = any_rim || op.has_rim;

		const float cx = static_cast<float>(op.local_x);
		const float cz = static_cast<float>(op.local_z);
		const float r_sq = op.radius * op.radius;
		const float inv_r_sq = 1.0f / r_sq;
		const float rim_sq = op.rim_outer * op.rim_outer;
		const float rim_span = std::max(op.rim_outer - op.radius, 1.0e-6f);
		const double depth_in_h = static_cast<double>(op.depth) / sy;

		uint32_t op_bowl_verts = 0u;
		for (int32_t gy = op.gy0; gy <= op.gy1; ++gy) {
			const uint32_t py = static_cast<uint32_t>(gy - cluster.gy0);
			const float dz = static_cast<float>(gy) * sc.z() - cz;
			const float dz2 = dz * dz;
			const size_t row = static_cast<size_t>(py) * pw;
			for (int32_t gx = op.gx0; gx <= op.gx1; ++gx) {
				const size_t idx = row + static_cast<uint32_t>(gx - cluster.gx0);
				if ((scratch.patch_flags[idx] & kFlagValid) == 0u) continue;
				const float dx = static_cast<float>(gx) * sc.x() - cx;
				const float dsq = dx * dx + dz2;
				if (dsq < r_sq) {
					const double dh = depth_in_h * (1.0 - static_cast<double>(dsq * inv_r_sq));
					const double h_prev = scratch.patch_cur[idx];
					const double h_next = quantize_f32(h_prev - dh);
					if (h_next < h_prev) {
						if ((scratch.patch_flags[idx] & kFlagRim) != 0u) {
							scratch.patch_flags[idx] &= static_cast<uint8_t>(~kFlagRim);
							cl_rim_w = std::max(0.0, cl_rim_w - scratch.patch_rim[idx] * sy * scratch.patch_weights[idx]);
							scratch.patch_rim[idx] = 0.0;
						}
						scratch.patch_cur[idx] = h_next;
						scratch.patch_flags[idx] |= kFlagBowl;
						cl_exc += (h_prev - h_next) * sy * scratch.patch_weights[idx];
						++op_bowl_verts;
					}
				} else if (op.has_rim && dsq <= rim_sq && (scratch.patch_flags[idx] & kFlagBowl) == 0u) {
					const double r = std::sqrt(static_cast<double>(dsq));
					const double u = std::clamp((r - static_cast<double>(op.radius)) / static_cast<double>(rim_span), 0.0, 1.0);
					const double sh = rim_bump_c1(u);
					if (sh > 0.0) {
						scratch.patch_rim[idx] += sh;
						scratch.patch_flags[idx] |= kFlagRim;
						cl_rim_w += sh * sy * scratch.patch_weights[idx];
					}
				}
			}
		}

		// Sub-cell bowl fallback: promote corners cleanly to kFlagBowl and subtract any prior rim weight.
		if (op_bowl_verts == 0u && max_gx >= 1 && max_gy >= 1) {
			const double cfx = op.local_x / sx, cfz = op.local_z / sz;
			if (cfx >= 0.0 && cfz >= 0.0 && cfx <= static_cast<double>(max_gx) && cfz <= static_cast<double>(max_gy)) {
				const int32_t cgx = static_cast<int32_t>(std::clamp(std::floor(cfx), 0.0, static_cast<double>(max_gx - 1)));
				const int32_t cgy = static_cast<int32_t>(std::clamp(std::floor(cfz), 0.0, static_cast<double>(max_gy - 1)));
				const double u = std::clamp(cfx - static_cast<double>(cgx), 0.0, 1.0);
				const double v = std::clamp(cfz - static_cast<double>(cgy), 0.0, 1.0);
				const int32_t ox[4] = {cgx, cgx + 1, cgx, cgx + 1};
				const int32_t oy[4] = {cgy, cgy, cgy + 1, cgy + 1};
				const double bw[4] = {(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v};
				for (uint32_t k = 0u; k < 4u; ++k) {
					if (ox[k] < cluster.gx0 || ox[k] > cluster.gx1 || oy[k] < cluster.gy0 || oy[k] > cluster.gy1 || bw[k] <= 0.0) continue;
					const size_t idx = static_cast<size_t>(oy[k] - cluster.gy0) * pw + static_cast<size_t>(ox[k] - cluster.gx0);
					if ((scratch.patch_flags[idx] & kFlagValid) == 0u) continue;
					const double h_prev = scratch.patch_cur[idx];
					const double h_next = quantize_f32(h_prev - depth_in_h * bw[k]);
					if (h_next < h_prev) {
						if ((scratch.patch_flags[idx] & kFlagRim) != 0u) {
							scratch.patch_flags[idx] &= static_cast<uint8_t>(~kFlagRim);
							cl_rim_w = std::max(0.0, cl_rim_w - scratch.patch_rim[idx] * sy * scratch.patch_weights[idx]);
							scratch.patch_rim[idx] = 0.0;
						}
						scratch.patch_cur[idx] = h_next;
						scratch.patch_flags[idx] |= kFlagBowl;
						cl_exc += (h_prev - h_next) * sy * scratch.patch_weights[idx];
					}
				}
			}
		}
	}

	if (cl_exc <= 0.0) return res;

	// Fallback rim ring when rim annulus fell strictly between samples.
	const double target_rim = (1.0 - static_cast<double>(compaction)) * cl_exc;
	if (any_rim && target_rim > 0.0 && cl_rim_w <= kWeightEps) {
		const PreparedCraterOp &op = cluster_ops[0];
		const float cx = static_cast<float>(op.local_x);
		const float cz = static_cast<float>(op.local_z);
		const float fb_outer = op.rim_outer + cell_diag;
		const float fb_span = std::max(fb_outer - op.radius, 1.0e-6f);
		for (uint32_t py = 0u; py < ph; ++py) {
			const float dz = static_cast<float>(cluster.gy0 + static_cast<int32_t>(py)) * sc.z() - cz;
			const size_t row = static_cast<size_t>(py) * pw;
			for (uint32_t px = 0u; px < pw; ++px) {
				const size_t idx = row + px;
				if ((scratch.patch_flags[idx] & kFlagValid) == 0u || (scratch.patch_flags[idx] & kFlagBowl) != 0u) continue;
				const float dx = static_cast<float>(cluster.gx0 + static_cast<int32_t>(px)) * sc.x() - cx;
				const float r = std::hypot(dx, dz);
				if (r >= op.radius && r <= fb_outer) {
					const double sh = std::clamp(1.0 - static_cast<double>((r - op.radius) / fb_span), 0.0, 1.0);
					if (sh > 0.0) {
						scratch.patch_rim[idx] += sh;
						scratch.patch_flags[idx] |= kFlagRim;
						cl_rim_w += sh * sy * scratch.patch_weights[idx];
					}
				}
			}
		}
	}

	// Pass 2: Normalized rim deposition strictly excluding bowl vertices.
	double cl_rim_dep = 0.0;
	if (any_rim && target_rim > 0.0 && cl_rim_w > kWeightEps) {
		const double rim_scale = target_rim / cl_rim_w;
		for (size_t i = 0u; i < cnt; ++i) {
			if ((scratch.patch_flags[i] & kFlagRim) == 0u || (scratch.patch_flags[i] & kFlagBowl) != 0u) continue;
			const double h_prev = scratch.patch_cur[i];
			const double h_next = quantize_f32(h_prev + rim_scale * scratch.patch_rim[i]);
			scratch.patch_cur[i] = h_next;
			cl_rim_dep += (h_next - h_prev) * sy * scratch.patch_weights[i];
		}
	}

	// Pass 3: Single FCT talus relaxation pass for the entire coalesced cluster.
	if (params.talus_relax_iters > 0u) {
		relax_cluster_fct(
			scratch.patch_cur.data(), scratch.patch_weights.data(), scratch.patch_flags.data(),
			scratch.patch_flux.data(), scratch.patch_cap.data(),
			pw, ph, sx, sy, sz, max_slope, params.talus_relax_iters);
	}

	bool any_mod = false;
	for (uint32_t py = 0u; py < ph; ++py) {
		const uint32_t gy = static_cast<uint32_t>(cluster.gy0 + static_cast<int32_t>(py));
		const size_t row = static_cast<size_t>(py) * pw;
		for (uint32_t px = 0u; px < pw; ++px) {
			const uint32_t gx = static_cast<uint32_t>(cluster.gx0 + static_cast<int32_t>(px));
			const size_t idx = row + px;
			if ((scratch.patch_flags[idx] & kFlagValid) == 0u) continue;
			const float h_old = static_cast<float>(scratch.patch_orig[idx]);
			const float h_new = static_cast<float>(scratch.patch_cur[idx]);
			if (std::isfinite(h_new) && std::bit_cast<uint32_t>(h_old) != std::bit_cast<uint32_t>(h_new)) {
				hf.set_height(gx, gy, h_new);
				any_mod = true;
			}
		}
	}

	res.deformed = any_mod;
	res.crater_count = static_cast<uint32_t>(cluster_ops.size());
	res.gx0 = cluster.gx0;
	res.gx1 = cluster.gx1;
	res.gy0 = cluster.gy0;
	res.gy1 = cluster.gy1;
	res.excavated_volume = cl_exc;
	res.rim_deposited_volume = cl_rim_dep;
	res.max_radius = max_r;
	res.max_depth = max_d;
	return res;
}

size_t commit_crater_batch_tiles(
	geom::HeightFieldGrid &hf,
	substrate::JobScheduler *scheduler,
	uint32_t max_dirty_tiles_per_tick,
	core::AlignedBuffer<geom::TileCoord> &out_dirty_tiles) noexcept {
	return hf.commit_dirty_tiles_parallel(scheduler, max_dirty_tiles_per_tick, out_dirty_tiles);
}

} // namespace boil::terrain

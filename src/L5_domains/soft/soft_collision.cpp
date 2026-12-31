// Boil Physics Engine — Layer 5 Soft-Body-vs-Soft-Body Spatial-Hash Collision
// SPDX-License-Identifier: MIT

#include "L5_domains/soft/soft_collision.hpp"

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace boil::soft {
namespace {

inline constexpr float kMinCellSize = 0.05f;
inline constexpr float kMinNormalLen = 1e-6f;
inline constexpr float kMaxCellCoordF = 2147483520.0f; // largest float strictly below 2^31

[[nodiscard]] inline uint32_t cell_coord(float v, float inv_cell) noexcept {
	const float floored = std::floor(v * inv_cell);
	const int32_t clamped = static_cast<int32_t>(std::clamp(floored, -kMaxCellCoordF, kMaxCellCoordF));
	return static_cast<uint32_t>(clamped);
}

[[nodiscard]] inline uint32_t hash_cell(uint32_t cx, uint32_t cy, uint32_t cz) noexcept {
	return (cx * 73856093u) ^ (cy * 19349663u) ^ (cz * 83492791u);
}

[[nodiscard]] inline float estimate_mesh_spacing(const SoftBodySim &s) noexcept {
	const uint32_t n = s.vertex_count();
	if (n < 2u) return 0.0f;
	const auto px = s.pos_x(), py = s.pos_y(), pz = s.pos_z();
	float min_d = 1.0e30f;
	const uint32_t stride = std::max(1u, (n - 1u) / 16u);
	for (uint32_t i = 0u; i + 1u < n; i += stride) {
		const float dx = px[i + 1u] - px[i], dy = py[i + 1u] - py[i], dz = pz[i + 1u] - pz[i];
		const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
		if (d > 1.0e-3f && d < min_d) min_d = d;
	}
	return (min_d < 1.0e20f) ? min_d : 0.0f;
}

} // namespace

SoftCollisionStats resolve_soft_body_pair_collisions(
	SoftBodySim &a,
	SoftBodySim &b,
	const SoftCollisionConfig &cfg,
	float dt) noexcept {
	(void)dt;
	SoftCollisionStats stats{};
	if (&a == &b) {
		return stats;
	}

	const uint32_t na = a.vertex_count();
	const uint32_t nb = b.vertex_count();
	if (na == 0u || nb == 0u) {
		return stats;
	}
	if (!std::isfinite(cfg.contact_thickness) || cfg.contact_thickness <= 0.0f || cfg.max_iterations == 0u) {
		return stats;
	}

	const float stiffness = std::isfinite(cfg.stiffness) ? std::clamp(cfg.stiffness, 0.0f, 1.0f) : 0.0f;
	if (stiffness <= 0.0f) {
		return stats;
	}
	const float friction = std::isfinite(cfg.friction) ? std::clamp(cfg.friction, 0.0f, 1.0f) : 0.0f;
	const float mesh_dx = std::max(estimate_mesh_spacing(a), estimate_mesh_spacing(b));
	const float thickness = std::clamp(std::max(cfg.contact_thickness, 0.72f * mesh_dx), kMinCellSize, 1.5f);
	const float h_sq = thickness * thickness;

	spatial::SpaceBounds bounds_a = a.aggregate_bounds();
	const spatial::SpaceBounds bounds_b = b.aggregate_bounds();
	bounds_a.pad(static_cast<double>(thickness));
	if (!bounds_a.overlaps(bounds_b)) {
		return stats;
	}

	const math::SimdVec3 origin_b_rel_a = (b.origin() - a.origin()).to_vec3f();
	if (!origin_b_rel_a.is_finite()) {
		return stats;
	}
	const math::SimdVec3 fallback_n =
		(a.origin() - b.origin()).to_vec3f().normalized_or(math::SimdVec3::unit_x());

	const float cell_size = std::max(thickness, kMinCellSize);
	const float inv_cell = 1.0f / cell_size;

	const std::size_t min_buckets = std::max<std::size_t>(16u, static_cast<std::size_t>(nb) * 2u);
	const std::size_t table_size = std::bit_ceil(min_buckets);
	const uint32_t table_mask = static_cast<uint32_t>(table_size - 1u);

	core::AlignedBuffer<uint32_t, 64> cell_head;
	core::AlignedBuffer<uint32_t, 64> cell_next;
	if (cell_head.try_resize(table_size, kInvalidIndex) != ErrorCode::Ok ||
	    cell_next.try_resize(nb, kInvalidIndex) != ErrorCode::Ok) {
		return stats;
	}

	auto ax = a.pos_x_mut();
	auto ay = a.pos_y_mut();
	auto az = a.pos_z_mut();
	auto avx = a.vel_x_mut();
	auto avy = a.vel_y_mut();
	auto avz = a.vel_z_mut();
	const auto aw = a.inv_masses();

	auto bx = b.pos_x_mut();
	auto by = b.pos_y_mut();
	auto bz = b.pos_z_mut();
	auto bvx = b.vel_x_mut();
	auto bvy = b.vel_y_mut();
	auto bvz = b.vel_z_mut();
	const auto bw = b.inv_masses();

	bool modified_a = false;
	bool modified_b = false;

	for (uint32_t iter = 0u; iter < cfg.max_iterations; ++iter) {
		if (iter > 0u) {
			std::fill_n(cell_head.data(), table_size, kInvalidIndex);
		}

		// Insert in reverse index order so bucket chains traverse ascending vertex index deterministically.
		for (uint32_t r = nb; r > 0u; --r) {
			const uint32_t j = r - 1u;
			const math::SimdVec3 pb_rel(
				bx[j] + origin_b_rel_a.x(),
				by[j] + origin_b_rel_a.y(),
				bz[j] + origin_b_rel_a.z());
			if (!pb_rel.is_finite()) {
				cell_next[j] = kInvalidIndex;
				continue;
			}
			const uint32_t cx = cell_coord(pb_rel.x(), inv_cell);
			const uint32_t cy = cell_coord(pb_rel.y(), inv_cell);
			const uint32_t cz = cell_coord(pb_rel.z(), inv_cell);
			const uint32_t bucket = hash_cell(cx, cy, cz) & table_mask;
			cell_next[j] = cell_head[bucket];
			cell_head[bucket] = j;
		}

		uint32_t iter_contacts = 0u;
		for (uint32_t i = 0u; i < na; ++i) {
			math::SimdVec3 pa(ax[i], ay[i], az[i]);
			if (!pa.is_finite()) {
				continue;
			}
			math::SimdVec3 va(avx[i], avy[i], avz[i]);
			const float wa = aw[i];
			const uint32_t base_cx = cell_coord(pa.x(), inv_cell);
			const uint32_t base_cy = cell_coord(pa.y(), inv_cell);
			const uint32_t base_cz = cell_coord(pa.z(), inv_cell);
			bool hit_i = false;

			for (int32_t dz = -1; dz <= 1; ++dz) {
				const uint32_t ncz = base_cz + static_cast<uint32_t>(dz);
				for (int32_t dy = -1; dy <= 1; ++dy) {
					const uint32_t ncy = base_cy + static_cast<uint32_t>(dy);
					for (int32_t dx = -1; dx <= 1; ++dx) {
						const uint32_t ncx = base_cx + static_cast<uint32_t>(dx);
						const uint32_t bucket = hash_cell(ncx, ncy, ncz) & table_mask;
						for (uint32_t j = cell_head[bucket]; j != kInvalidIndex; j = cell_next[j]) {
							const float wb = bw[j];
							const float w_sum = wa + wb;
							if (w_sum <= 0.0f) {
								continue;
							}
							const math::SimdVec3 pb_local(bx[j], by[j], bz[j]);
							if (!pb_local.is_finite()) {
								continue;
							}
							const math::SimdVec3 d_vec = pa - (pb_local + origin_b_rel_a);
							const float d_sq = d_vec.length_sq();
							if (d_sq >= h_sq) {
								continue;
							}

							const float d = std::sqrt(d_sq);
							const float pen = thickness - d;
							const math::SimdVec3 n = (d > kMinNormalLen) ? (d_vec / d) : fallback_n;
							const float inv_w_sum = 1.0f / w_sum;
							const float corr = stiffness * pen;

							math::SimdVec3 pb_new = pb_local;
							if (wa > 0.0f) {
								pa += n * (corr * (wa * inv_w_sum));
								hit_i = true;
								modified_a = true;
							}
							if (wb > 0.0f) {
								pb_new -= n * (corr * (wb * inv_w_sum));
								modified_b = true;
							}

							const math::SimdVec3 vb(bvx[j], bvy[j], bvz[j]);
							const math::SimdVec3 v_rel = va - vb;
							const float vn = math::SimdVec3::dot(v_rel, n);
							if (vn < 0.0f) {
								const math::SimdVec3 v_t = v_rel - n * vn;
								const math::SimdVec3 impulse = n * (-vn * inv_w_sum) - v_t * (friction * inv_w_sum);
								if (wa > 0.0f) {
									va += impulse * wa;
									hit_i = true;
									modified_a = true;
								}
								if (wb > 0.0f) {
									const math::SimdVec3 vb_new = vb - impulse * wb;
									bvx[j] = vb_new.x();
									bvy[j] = vb_new.y();
									bvz[j] = vb_new.z();
									modified_b = true;
								}
							}

							if (wb > 0.0f) {
								bx[j] = pb_new.x();
								by[j] = pb_new.y();
								bz[j] = pb_new.z();
							}

							++stats.contact_pairs;
							++iter_contacts;
							stats.max_penetration = std::max(stats.max_penetration, pen);
						}
					}
				}
			}

			if (hit_i) {
				ax[i] = pa.x();
				ay[i] = pa.y();
				az[i] = pa.z();
				avx[i] = va.x();
				avy[i] = va.y();
				avz[i] = va.z();
			}
		}

		if (iter_contacts == 0u) {
			break;
		}
	}

	if (modified_a) {
		a.mark_dirty_for_gpu();
	}
	if (modified_b) {
		b.mark_dirty_for_gpu();
	}
	return stats;
}

} // namespace boil::soft

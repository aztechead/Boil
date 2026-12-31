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

namespace {

[[nodiscard]] bool eval_shape_sdf(
	const geom::ShapeStore &shapes, ShapeHandle h, math::SimdVec3 p, math::SimdVec3 scale,
	uint32_t depth, float &out_sd, math::SimdVec3 &out_n) noexcept
{
	if (depth >= 4u) return false;
	const geom::ShapeRecord *rec = shapes.find(h);
	if (rec == nullptr) return false;
	const float sx = std::abs(scale.x()), sy = std::abs(scale.y()), sz = std::abs(scale.z()), sr = std::max(sx, sz);
	switch (rec->kind) {
	case geom::ShapeKind::Sphere: {
		const float r = rec->primitive.data.sphere.radius * std::max(sr, sy);
		const float len = p.length();
		out_sd = len - r;
		out_n = (len > kMinNormalLen) ? (p / len) : math::SimdVec3::unit_y();
		return true;
	}
	case geom::ShapeKind::Box: {
		const auto &b = rec->primitive.data.box;
		const math::SimdVec3 he = (b.half_extents + math::SimdVec3::splat(b.convex_radius)) * math::SimdVec3(sx, sy, sz);
		const math::SimdVec3 q = p.abs() - he;
		if (q.x() <= 0.0f && q.y() <= 0.0f && q.z() <= 0.0f) {
			if (q.x() >= q.y() && q.x() >= q.z()) { out_sd = q.x(); out_n = math::SimdVec3(p.x() >= 0.0f ? 1.0f : -1.0f, 0.0f, 0.0f); }
			else if (q.y() >= q.z()) { out_sd = q.y(); out_n = math::SimdVec3(0.0f, p.y() >= 0.0f ? 1.0f : -1.0f, 0.0f); }
			else { out_sd = q.z(); out_n = math::SimdVec3(0.0f, 0.0f, p.z() >= 0.0f ? 1.0f : -1.0f); }
		} else {
			const math::SimdVec3 o(std::max(q.x(), 0.0f), std::max(q.y(), 0.0f), std::max(q.z(), 0.0f));
			const float len = o.length();
			out_sd = len;
			const math::SimdVec3 sg(p.x() >= 0.0f ? o.x() : -o.x(), p.y() >= 0.0f ? o.y() : -o.y(), p.z() >= 0.0f ? o.z() : -o.z());
			out_n = (len > kMinNormalLen) ? (sg / len) : math::SimdVec3::unit_y();
		}
		return true;
	}
	case geom::ShapeKind::Capsule:
	case geom::ShapeKind::TaperedCapsule: {
		const float hh = (rec->kind == geom::ShapeKind::Capsule ? rec->primitive.data.capsule.half_height : rec->primitive.data.tapered_capsule.half_height) * sy;
		const float rt = (rec->kind == geom::ShapeKind::Capsule ? rec->primitive.data.capsule.radius : rec->primitive.data.tapered_capsule.top_radius) * sr;
		const float rb = (rec->kind == geom::ShapeKind::Capsule ? rec->primitive.data.capsule.radius : rec->primitive.data.tapered_capsule.bottom_radius) * sr;
		const float yc = std::clamp(p.y(), -hh, hh);
		const float t = (hh > 1e-6f) ? std::clamp((p.y() + hh) / (2.0f * hh), 0.0f, 1.0f) : 0.5f;
		const math::SimdVec3 d = p - math::SimdVec3(0.0f, yc, 0.0f);
		const float len = d.length();
		out_sd = len - (rb + (rt - rb) * t);
		out_n = (len > kMinNormalLen) ? (d / len) : math::SimdVec3::unit_y();
		return true;
	}
	case geom::ShapeKind::Cylinder:
	case geom::ShapeKind::TaperedCylinder: {
		const float cr = (rec->kind == geom::ShapeKind::Cylinder ? rec->primitive.data.cylinder.convex_radius : rec->primitive.data.tapered_cylinder.convex_radius) * std::max(sr, sy);
		const float hh = (rec->kind == geom::ShapeKind::Cylinder ? rec->primitive.data.cylinder.half_height : rec->primitive.data.tapered_cylinder.half_height) * sy + cr;
		const float rt = (rec->kind == geom::ShapeKind::Cylinder ? rec->primitive.data.cylinder.radius : rec->primitive.data.tapered_cylinder.top_radius) * sr + cr;
		const float rb = (rec->kind == geom::ShapeKind::Cylinder ? rec->primitive.data.cylinder.radius : rec->primitive.data.tapered_cylinder.bottom_radius) * sr + cr;
		const float rr = std::hypot(p.x(), p.z());
		const math::SimdVec3 ur = (rr > kMinNormalLen) ? math::SimdVec3(p.x() / rr, 0.0f, p.z() / rr) : math::SimdVec3::unit_x();
		const float t = (hh > 1e-6f) ? std::clamp((p.y() + hh) / (2.0f * hh), 0.0f, 1.0f) : 0.5f;
		const float r_at_y = rb + (rt - rb) * t, dy = std::max(2.0f * hh, 1e-5f), dr = rt - rb, inv_sl = 1.0f / std::hypot(dy, dr);
		const math::SimdVec3 n_side = math::SimdVec3(ur.x() * dy * inv_sl, -dr * inv_sl, ur.z() * dy * inv_sl);
		const float d_side = (rr - r_at_y) * (dy * inv_sl), d_cap = std::abs(p.y()) - hh;
		const math::SimdVec3 n_cap(0.0f, p.y() >= 0.0f ? 1.0f : -1.0f, 0.0f);
		if (d_side <= 0.0f && d_cap <= 0.0f) {
			if (d_cap > d_side) { out_sd = d_cap; out_n = n_cap; } else { out_sd = d_side; out_n = n_side; }
		} else if (d_side > 0.0f && d_cap > 0.0f) {
			out_sd = std::hypot(d_side, d_cap);
			out_n = (n_side * d_side + n_cap * d_cap).normalized_or(n_cap);
		} else if (d_side > 0.0f) { out_sd = d_side; out_n = n_side; }
		else { out_sd = d_cap; out_n = n_cap; }
		return true;
	}
	case geom::ShapeKind::ConvexHull: {
		const geom::ConvexHull *hull = shapes.hull(rec->payload_index);
		if (hull == nullptr || !hull->valid()) return false;
		const math::SimdVec3 ps(p.x() / std::max(sx, 1e-5f), p.y() / std::max(sy, 1e-5f), p.z() / std::max(sz, 1e-5f));
		float max_d = -1.0e30f;
		math::SimdVec3 best_n = math::SimdVec3::unit_y();
		for (const auto &f : hull->faces()) {
			const float d = math::SimdVec3::dot(f.normal, ps) + f.d - hull->convex_radius();
			if (d > max_d) { max_d = d; best_n = f.normal; }
		}
		out_sd = max_d * std::min({sx, sy, sz});
		out_n = best_n;
		return true;
	}
	case geom::ShapeKind::Compound: {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr) return false;
		bool any = false;
		float best_sd = 1.0e30f;
		math::SimdVec3 best_n = math::SimdVec3::unit_y();
		for (const auto &ch : comp->children()) {
			const math::SimdVec3 cp = ch.rot.inv_rotate(p - ch.pos * scale);
			float sd = 0.0f; math::SimdVec3 cn = math::SimdVec3::unit_y();
			if (eval_shape_sdf(shapes, ch.shape, cp, scale * ch.scale, depth + 1u, sd, cn) && sd < best_sd) {
				best_sd = sd; best_n = ch.rot.rotate(cn); any = true;
			}
		}
		if (any) { out_sd = best_sd; out_n = best_n; }
		return any;
	}
	case geom::ShapeKind::Scaled:
		return eval_shape_sdf(shapes, rec->decorator.child, p, scale * rec->decorator.scale, depth + 1u, out_sd, out_n);
	case geom::ShapeKind::Transformed: {
		const math::SimdVec3 tp = rec->decorator.rotation.inv_rotate(p - rec->decorator.translation * scale);
		if (!eval_shape_sdf(shapes, rec->decorator.child, tp, scale, depth + 1u, out_sd, out_n)) return false;
		out_n = rec->decorator.rotation.rotate(out_n);
		return true;
	}
	case geom::ShapeKind::OffsetCom:
		return eval_shape_sdf(shapes, rec->decorator.child, p + rec->decorator.com_offset * scale, scale, depth + 1u, out_sd, out_n);
	default:
		return false;
	}
}

[[nodiscard]] bool is_welded_to_body(std::span<const PinConstraint> pins, uint32_t v, uint32_t slot) noexcept {
	for (const PinConstraint &pin : pins)
		if (pin.vertex == v && pin.body_slot == slot && pin.rest_length <= 0.0f && !pin.tension_only) return true;
	return false;
}

} // namespace

SoftCollisionStats resolve_soft_body_rigid_collisions(
	SoftBodySim &soft,
	matter::BodyStore &bodies,
	const geom::ShapeStore &shapes,
	const spatial::SpaceBroadphase &broadphase,
	const SoftRigidCollisionConfig &cfg,
	float dt) noexcept
{
	(void)dt;
	SoftCollisionStats stats{};
	const uint32_t nv = soft.vertex_count();
	if (nv == 0u || bodies.size() == 0u) return stats;
	const float thickness = std::isfinite(cfg.contact_thickness) ? std::max(cfg.contact_thickness, 0.0f) : 0.05f;
	const float stiffness = std::isfinite(cfg.stiffness) ? std::clamp(cfg.stiffness, 0.0f, 1.0f) : 0.90f;
	const float friction = std::isfinite(cfg.friction) ? std::clamp(cfg.friction, 0.0f, 1.0f) : 0.45f;
	if (stiffness <= 0.0f) return stats;

	spatial::SpaceBounds sb_bounds = soft.aggregate_bounds();
	if (!sb_bounds.is_valid()) return stats;
	sb_bounds.pad(static_cast<double>(thickness) + 0.15);

	core::AlignedBuffer<uint32_t, 64> candidates;
	spatial::QueryFilter filter{};
	broadphase.query_aabb(sb_bounds, filter, [&](uint32_t slot) noexcept { (void)candidates.try_push_back(slot); });
	if (candidates.empty()) return stats;
	std::sort(candidates.begin(), candidates.end());

	auto px = soft.pos_x_mut(), py = soft.pos_y_mut(), pz = soft.pos_z_mut();
	auto vx = soft.vel_x_mut(), vy = soft.vel_y_mut(), vz = soft.vel_z_mut();
	const auto inv_m_v = soft.inv_masses();
	const auto pins = soft.pins();
	const auto pos_col = bodies.positions();
	const auto rot_col = bodies.rotations();
	const auto vel_col = bodies.linear_velocities();
	const auto ang_col = bodies.angular_velocities();
	const auto invm_col = bodies.inv_masses();
	const auto mt_col = bodies.motion_types();
	const auto sh_col = bodies.shapes();
	const uint8_t kDyn = static_cast<uint8_t>(matter::MotionType::Dynamic);
	bool modified_soft = false;

	for (const uint32_t slot : candidates.span()) {
		if (slot >= bodies.size()) continue;
		const geom::ShapeRecord *rec = shapes.find(sh_col[slot]);
		if (rec == nullptr || rec->kind == geom::ShapeKind::Empty || rec->kind == geom::ShapeKind::Plane ||
		    rec->kind == geom::ShapeKind::HeightField || rec->kind == geom::ShapeKind::TriangleMesh ||
		    rec->kind == geom::ShapeKind::SdfVolume || !rec->local_bounds.is_valid()) continue;

		const math::SimdDVec3 rel_d = pos_col[slot] - soft.origin();
		if (!rel_d.is_finite()) continue;
		const math::SimdVec3 rel_b = rel_d.to_vec3f();
		const math::SimdQuat q_b = rot_col[slot].to_quat_f32();
		const math::SimdVec3 vb = vel_col[slot].to_vec3f();
		const math::SimdVec3 wb_ang = ang_col[slot].to_vec3f();
		const bool is_dyn = (mt_col[slot] == kDyn) && (invm_col[slot] > 0.0f);
		const float wb_lin = is_dyn ? invm_col[slot] : 0.0f;

		const float bound_r = rec->local_bounds.half_extents().length() + rec->local_bounds.center().length() + thickness + 0.05f;
		const float r_sq_max = bound_r * bound_r;
		math::SimdDVec3 total_imp = math::SimdDVec3::zero();
		bool body_hit = false;

		for (uint32_t i = 0u; i < nv; ++i) {
			const float wv = inv_m_v[i];
			if (wv <= 0.0f || is_welded_to_body(pins, i, slot)) continue;
			math::SimdVec3 p_v(px[i], py[i], pz[i]);
			const math::SimdVec3 d_rel = p_v - rel_b;
			if (d_rel.length_sq() > r_sq_max) continue;

			const math::SimdVec3 p_loc = q_b.inv_rotate(d_rel);
			float sd = 0.0f;
			math::SimdVec3 n_loc = math::SimdVec3::unit_y();
			if (!eval_shape_sdf(shapes, sh_col[slot], p_loc, math::SimdVec3::splat(1.0f), 0u, sd, n_loc) || sd >= thickness) continue;

			const float pen = thickness - sd;
			const math::SimdVec3 n_w = q_b.rotate(n_loc).normalized_or(math::SimdVec3::unit_y());
			const float w_sum = wv + wb_lin;
			if (w_sum <= 0.0f) continue;
			const float inv_ws = 1.0f / w_sum;

			p_v += n_w * (stiffness * pen * (wv * inv_ws));
			px[i] = p_v.x(); py[i] = p_v.y(); pz[i] = p_v.z();
			modified_soft = true;

			const math::SimdVec3 r_arm = p_v - rel_b;
			const math::SimdVec3 v_pt = vb + math::SimdVec3::cross(wb_ang, r_arm);
			math::SimdVec3 vv(vx[i], vy[i], vz[i]);
			const math::SimdVec3 v_rel = vv - v_pt;
			const float vn = math::SimdVec3::dot(v_rel, n_w);
			if (vn < 0.0f) {
				const math::SimdVec3 v_t = v_rel - n_w * vn;
				const math::SimdVec3 imp = n_w * (-vn * inv_ws) - v_t * (friction * inv_ws);
				vv += imp * wv;
				vx[i] = vv.x(); vy[i] = vv.y(); vz[i] = vv.z();
				if (is_dyn) { total_imp -= math::SimdDVec3::from_vec3f(imp); body_hit = true; }
			} else if (friction > 0.0f) {
				const math::SimdVec3 v_t = v_rel - n_w * vn;
				const math::SimdVec3 imp_f = -v_t * (friction * 0.5f * inv_ws);
				vv += imp_f * wv;
				vx[i] = vv.x(); vy[i] = vv.y(); vz[i] = vv.z();
			}

			++stats.contact_pairs;
			stats.max_penetration = std::max(stats.max_penetration, pen);
		}
		if (body_hit && total_imp.length_sq() > 1e-18) {
			(void)bodies.apply_impulse(bodies.handle_at_slot(slot), total_imp, false);
		}
	}

	if (modified_soft) soft.mark_dirty_for_gpu();
	return stats;
}

} // namespace boil::soft

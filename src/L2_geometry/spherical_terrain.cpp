// Boil Physics Engine — Layer 2 Curved/Spherical Cube-Mapped Planetary Terrain
// SPDX-License-Identifier: MIT

#include "L2_geometry/spherical_terrain.hpp"

#include <boil/units.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <utility>

namespace boil::geom {

namespace {

constexpr double kQuarterPi = 0.25 * units::kPi;
constexpr double kHalfPi = 0.5 * units::kPi;
constexpr double kTwoOverPi = 2.0 / units::kPi;
constexpr double kFaceConeHalfAngle = 0.9553166181245093; // acos(1 / sqrt(3))
constexpr double kDirEpsSq = 1.0e-24;
constexpr double kHitSurfaceEps = 1.0e-5;
constexpr uint32_t kMaxMarchSteps = 1024u;
constexpr uint32_t kBisectionIters = 48u;

inline constexpr double kFaceCenters[SphericalHeightField::kFaceCount][3] = {
	{1.0, 0.0, 0.0},
	{-1.0, 0.0, 0.0},
	{0.0, 1.0, 0.0},
	{0.0, -1.0, 0.0},
	{0.0, 0.0, 1.0},
	{0.0, 0.0, -1.0},
};

/// Chord-based angular distance between two unit directions (stays full FP64 accuracy near 0 rad).
[[nodiscard]] BOIL_FORCE_INLINE double angular_distance(math::SimdDVec3 a, math::SimdDVec3 b) noexcept {
	const double chord = (a - b).length();
	return 2.0 * std::asin(std::clamp(0.5 * chord, 0.0, 1.0));
}

/// Exact equiangular cube-sphere solid-angle weight for vertex `(ix, iy)` on a face of resolution `res`.
[[nodiscard]] double vertex_solid_angle(uint32_t ix, uint32_t iy, uint32_t res) noexcept {
	const double inv_n = 1.0 / static_cast<double>(res - 1u);
	const double u = static_cast<double>(ix) * inv_n;
	const double v = static_cast<double>(iy) * inv_n;
	const double sx = std::tan((2.0 * u - 1.0) * kQuarterPi);
	const double ty = std::tan((2.0 * v - 1.0) * kQuarterPi);
	const double sx2 = sx * sx;
	const double ty2 = ty * ty;
	const double denom_base = 1.0 + sx2 + ty2;
	const double jacobian = (kHalfPi * kHalfPi) * (1.0 + sx2) * (1.0 + ty2) / (denom_base * std::sqrt(denom_base));
	const double wu = (ix == 0u || ix + 1u == res) ? 0.5 : 1.0;
	const double wv = (iy == 0u || iy + 1u == res) ? 0.5 : 1.0;
	return jacobian * inv_n * inv_n * wu * wv;
}

/// Smooth C1 compact bump on `u in [0, 1]`, peaking at 1.0 when `u = 0.5`.
[[nodiscard]] BOIL_FORCE_INLINE double rim_bump_c1(double u) noexcept {
	const double s = u * (1.0 - u);
	return 16.0 * s * s;
}

/// Cancellation-free spherical shell volume change `dOmega * ((r0 + dr)^3 - r0^3) / 3`.
[[nodiscard]] BOIL_FORCE_INLINE double shell_volume_delta(double d_omega, double r0, double dr) noexcept {
	return d_omega * dr * (r0 * r0 + r0 * dr + (dr * dr) / 3.0);
}

[[nodiscard]] math::SimdDVec3 orthonormal_tangent(math::SimdDVec3 n) noexcept {
	const math::SimdDVec3 ref = (std::abs(n.y()) < 0.9) ? math::SimdDVec3::unit_y() : math::SimdDVec3::unit_x();
	return math::SimdDVec3::cross(ref, n).normalized_or(math::SimdDVec3::unit_z());
}

/// Canonicalizes all 8 cube corners (3 faces each) and 12 cube edges (2 faces each) to bit-identical
/// elevations (deterministic min) so craters straddling cube-face seams never tear cracks.
void sync_cube_face_seams(float *elevations, uint32_t res, uint32_t &io_modified) noexcept {
	const uint32_t r = res - 1u;
	const size_t stride = static_cast<size_t>(res) * static_cast<size_t>(res);
	auto at = [&](uint32_t f, uint32_t ix, uint32_t iy) noexcept -> float & {
		return elevations[static_cast<size_t>(f) * stride + static_cast<size_t>(iy) * res + ix];
	};
	auto sync_pair = [&](float &a, float &b) noexcept {
		const float m = std::min(a, b);
		const uint32_t mb = std::bit_cast<uint32_t>(m);
		if (std::bit_cast<uint32_t>(a) != mb) { a = m; ++io_modified; }
		if (std::bit_cast<uint32_t>(b) != mb) { b = m; ++io_modified; }
	};
	struct CornerRef { uint32_t f, x, y; };
	const CornerRef corners[8][3] = {
		{{0u, 0u, r}, {2u, r, 0u}, {4u, r, r}},   // (+X, +Y, +Z)
		{{0u, r, r}, {2u, r, r}, {5u, 0u, r}},   // (+X, +Y, -Z)
		{{0u, 0u, 0u}, {3u, r, r}, {4u, r, 0u}}, // (+X, -Y, +Z)
		{{0u, r, 0u}, {3u, r, 0u}, {5u, 0u, 0u}},// (+X, -Y, -Z)
		{{1u, r, r}, {2u, 0u, 0u}, {4u, 0u, r}}, // (-X, +Y, +Z)
		{{1u, 0u, r}, {2u, 0u, r}, {5u, r, r}},  // (-X, +Y, -Z)
		{{1u, r, 0u}, {3u, 0u, r}, {4u, 0u, 0u}},// (-X, -Y, +Z)
		{{1u, 0u, 0u}, {3u, 0u, 0u}, {5u, r, 0u}},// (-X, -Y, -Z)
	};
	for (const auto &c : corners) {
		float &a = at(c[0].f, c[0].x, c[0].y);
		float &b = at(c[1].f, c[1].x, c[1].y);
		float &d = at(c[2].f, c[2].x, c[2].y);
		const float m = std::min({a, b, d});
		const uint32_t mb = std::bit_cast<uint32_t>(m);
		if (std::bit_cast<uint32_t>(a) != mb) { a = m; ++io_modified; }
		if (std::bit_cast<uint32_t>(b) != mb) { b = m; ++io_modified; }
		if (std::bit_cast<uint32_t>(d) != mb) { d = m; ++io_modified; }
	}
	for (uint32_t i = 1u; i < r; ++i) {
		const uint32_t ri = r - i;
		sync_pair(at(0u, i, r), at(2u, r, i));   // (+X, +Y)
		sync_pair(at(0u, i, 0u), at(3u, r, ri)); // (+X, -Y)
		sync_pair(at(0u, 0u, i), at(4u, r, i));  // (+X, +Z)
		sync_pair(at(0u, r, i), at(5u, 0u, i));  // (+X, -Z)
		sync_pair(at(1u, i, r), at(2u, 0u, ri)); // (-X, +Y)
		sync_pair(at(1u, i, 0u), at(3u, 0u, i)); // (-X, -Y)
		sync_pair(at(1u, r, i), at(4u, 0u, i));  // (-X, +Z)
		sync_pair(at(1u, 0u, i), at(5u, r, i));  // (-X, -Z)
		sync_pair(at(2u, i, 0u), at(4u, i, r));  // (+Y, +Z)
		sync_pair(at(2u, i, r), at(5u, ri, r));  // (+Y, -Z)
		sync_pair(at(3u, i, r), at(4u, i, 0u));  // (-Y, +Z)
		sync_pair(at(3u, i, 0u), at(5u, ri, 0u));// (-Y, -Z)
	}
}

} // namespace

SphericalHeightField::SphericalHeightField(SphericalHeightField &&other) noexcept {
	*this = std::move(other);
}

SphericalHeightField &SphericalHeightField::operator=(SphericalHeightField &&other) noexcept {
	if (this != &other) {
		m_config = std::exchange(other.m_config, SphericalTerrainConfig{});
		m_elevations = std::move(other.m_elevations);
		m_min_radius_m = std::exchange(other.m_min_radius_m, 0.0);
		m_max_radius_m = std::exchange(other.m_max_radius_m, 0.0);
		m_revision.store(other.m_revision.exchange(0u, std::memory_order_relaxed), std::memory_order_relaxed);
	}
	return *this;
}

Result<void> SphericalHeightField::init(const SphericalTerrainConfig &cfg) noexcept {
	if (!std::isfinite(cfg.base_radius_m) || cfg.base_radius_m <= 0.0 ||
	    !std::isfinite(cfg.max_relief_m) || cfg.max_relief_m < 0.0f ||
	    cfg.face_resolution < kMinFaceResolution || cfg.face_resolution > kMaxFaceResolution) {
		return ErrorCode::InvalidArgument;
	}

	const size_t total = static_cast<size_t>(kFaceCount) *
		static_cast<size_t>(cfg.face_resolution) * static_cast<size_t>(cfg.face_resolution);
	core::AlignedBuffer<float> elevations;
	if (const ErrorCode err = elevations.try_resize(total, 0.0f); err != ErrorCode::Ok) {
		return err;
	}

	m_config = cfg;
	m_elevations = std::move(elevations);
	m_min_radius_m = cfg.base_radius_m;
	m_max_radius_m = cfg.base_radius_m;
	m_revision.store(1u, std::memory_order_release);
	return Result<void>::success();
}

void SphericalHeightField::release() noexcept {
	m_config = SphericalTerrainConfig{};
	m_elevations.release();
	m_min_radius_m = 0.0;
	m_max_radius_m = 0.0;
	m_revision.store(0u, std::memory_order_release);
}

void SphericalHeightField::dir_to_face_uv(
	math::SimdDVec3 unit_dir, uint32_t &out_face, double &out_u, double &out_v) noexcept {
	if (!unit_dir.is_finite() || unit_dir.length_sq() <= kDirEpsSq) {
		out_face = 2u; // +Y fallback
		out_u = 0.5;
		out_v = 0.5;
		return;
	}

	const double x = unit_dir.x();
	const double y = unit_dir.y();
	const double z = unit_dir.z();
	const double ax = std::abs(x);
	const double ay = std::abs(y);
	const double az = std::abs(z);

	double sx = 0.0;
	double ty = 0.0;
	if (ax >= ay && ax >= az) {
		if (x >= 0.0) {
			out_face = 0u; // +X
			sx = -z / ax;
			ty = y / ax;
		} else {
			out_face = 1u; // -X
			sx = z / ax;
			ty = y / ax;
		}
	} else if (ay >= ax && ay >= az) {
		if (y >= 0.0) {
			out_face = 2u; // +Y
			sx = x / ay;
			ty = -z / ay;
		} else {
			out_face = 3u; // -Y
			sx = x / ay;
			ty = z / ay;
		}
	} else {
		if (z >= 0.0) {
			out_face = 4u; // +Z
			sx = x / az;
			ty = y / az;
		} else {
			out_face = 5u; // -Z
			sx = -x / az;
			ty = y / az;
		}
	}

	sx = std::clamp(sx, -1.0, 1.0);
	ty = std::clamp(ty, -1.0, 1.0);
	out_u = std::clamp(0.5 + kTwoOverPi * std::atan(sx), 0.0, 1.0);
	out_v = std::clamp(0.5 + kTwoOverPi * std::atan(ty), 0.0, 1.0);
}

math::SimdDVec3 SphericalHeightField::face_uv_to_dir(uint32_t face, double u, double v) noexcept {
	const double sx = std::tan((2.0 * std::clamp(u, 0.0, 1.0) - 1.0) * kQuarterPi);
	const double ty = std::tan((2.0 * std::clamp(v, 0.0, 1.0) - 1.0) * kQuarterPi);

	math::SimdDVec3 p = math::SimdDVec3::unit_y();
	switch (face) {
	case 0u: p = math::SimdDVec3(1.0, ty, -sx); break;   // +X
	case 1u: p = math::SimdDVec3(-1.0, ty, sx); break;   // -X
	case 2u: p = math::SimdDVec3(sx, 1.0, -ty); break;   // +Y
	case 3u: p = math::SimdDVec3(sx, -1.0, ty); break;   // -Y
	case 4u: p = math::SimdDVec3(sx, ty, 1.0); break;    // +Z
	case 5u: p = math::SimdDVec3(-sx, ty, -1.0); break;  // -Z
	default: p = math::SimdDVec3::unit_y(); break;
	}
	return p.normalized_or(math::SimdDVec3::unit_y());
}

void SphericalHeightField::set_elevation_fn(
	float (*fn)(math::SimdDVec3 unit_dir, void *user), void *user) noexcept {
	if (!is_initialized() || fn == nullptr) {
		return;
	}

	const uint32_t res = m_config.face_resolution;
	const double inv_n = 1.0 / static_cast<double>(res - 1u);
	double min_elev = std::numeric_limits<double>::infinity();
	double max_elev = -std::numeric_limits<double>::infinity();

	for (uint32_t face = 0u; face < kFaceCount; ++face) {
		for (uint32_t iy = 0u; iy < res; ++iy) {
			const double v = static_cast<double>(iy) * inv_n;
			for (uint32_t ix = 0u; ix < res; ++ix) {
				const double u = static_cast<double>(ix) * inv_n;
				const math::SimdDVec3 dir = face_uv_to_dir(face, u, v);
				float h = fn(dir, user);
				if (!std::isfinite(h)) {
					h = 0.0f;
				}
				m_elevations[vertex_index(face, ix, iy)] = h;
				const double hd = static_cast<double>(h);
				min_elev = std::min(min_elev, hd);
				max_elev = std::max(max_elev, hd);
			}
		}
	}

	if (min_elev <= max_elev) {
		m_min_radius_m = std::max(0.0, m_config.base_radius_m + min_elev);
		m_max_radius_m = std::max(m_min_radius_m, m_config.base_radius_m + max_elev);
	}
	(void)m_revision.fetch_add(1u, std::memory_order_release);
}

void SphericalHeightField::recompute_radius_bounds() noexcept {
	if (!is_initialized()) {
		m_min_radius_m = 0.0;
		m_max_radius_m = 0.0;
		return;
	}
	double min_elev = std::numeric_limits<double>::infinity();
	double max_elev = -std::numeric_limits<double>::infinity();
	for (size_t i = 0u; i < m_elevations.size(); ++i) {
		const double hd = static_cast<double>(m_elevations[i]);
		if (std::isfinite(hd)) {
			min_elev = std::min(min_elev, hd);
			max_elev = std::max(max_elev, hd);
		}
	}
	if (min_elev > max_elev) {
		m_min_radius_m = m_config.base_radius_m;
		m_max_radius_m = m_config.base_radius_m;
		return;
	}
	m_min_radius_m = std::max(0.0, m_config.base_radius_m + min_elev);
	m_max_radius_m = std::max(m_min_radius_m, m_config.base_radius_m + max_elev);
}

double SphericalHeightField::sample_elevation(math::SimdDVec3 unit_dir) const noexcept {
	if (!is_initialized() || !unit_dir.is_finite()) {
		return 0.0;
	}

	uint32_t face = 0u;
	double u = 0.5;
	double v = 0.5;
	dir_to_face_uv(unit_dir, face, u, v);

	const uint32_t res = m_config.face_resolution;
	const double max_idx = static_cast<double>(res - 1u);
	const double fx = u * max_idx;
	const double fy = v * max_idx;
	const uint32_t ix = std::min<uint32_t>(static_cast<uint32_t>(std::floor(fx)), res - 2u);
	const uint32_t iy = std::min<uint32_t>(static_cast<uint32_t>(std::floor(fy)), res - 2u);
	const double tx = std::clamp(fx - static_cast<double>(ix), 0.0, 1.0);
	const double ty = std::clamp(fy - static_cast<double>(iy), 0.0, 1.0);

	const size_t base = static_cast<size_t>(face) * face_stride() + static_cast<size_t>(iy) * res + ix;
	const double h00 = static_cast<double>(m_elevations[base]);
	const double h10 = static_cast<double>(m_elevations[base + 1u]);
	const double h01 = static_cast<double>(m_elevations[base + res]);
	const double h11 = static_cast<double>(m_elevations[base + res + 1u]);

	const double h0 = h00 + (h10 - h00) * tx;
	const double h1 = h01 + (h11 - h01) * tx;
	return h0 + (h1 - h0) * ty;
}

math::SimdDVec3 SphericalHeightField::sample_normal(math::SimdDVec3 unit_dir) const noexcept {
	const math::SimdDVec3 n0 = unit_dir.normalized_or(math::SimdDVec3::unit_y());
	if (!is_initialized()) {
		return n0;
	}

	const math::SimdDVec3 t1 = orthonormal_tangent(n0);
	const math::SimdDVec3 t2 = math::SimdDVec3::cross(n0, t1).normalized_or(math::SimdDVec3::unit_x());

	const double cell_angle = kHalfPi / static_cast<double>(m_config.face_resolution - 1u);
	const double eps = std::min(0.25 * cell_angle, 0.25);

	const math::SimdDVec3 d_p1 = (n0 + t1 * eps).normalized_or(n0);
	const math::SimdDVec3 d_m1 = (n0 - t1 * eps).normalized_or(n0);
	const math::SimdDVec3 d_p2 = (n0 + t2 * eps).normalized_or(n0);
	const math::SimdDVec3 d_m2 = (n0 - t2 * eps).normalized_or(n0);

	const double e_p1 = sample_elevation(d_p1);
	const double e_m1 = sample_elevation(d_m1);
	const double e_p2 = sample_elevation(d_p2);
	const double e_m2 = sample_elevation(d_m2);

	const double base_r = m_config.base_radius_m;
	const math::SimdDVec3 dp1 = (d_p1 - d_m1) * base_r + (d_p1 * e_p1 - d_m1 * e_m1);
	const math::SimdDVec3 dp2 = (d_p2 - d_m2) * base_r + (d_p2 * e_p2 - d_m2 * e_m2);

	math::SimdDVec3 out_n = math::SimdDVec3::cross(dp1, dp2).normalized_or(n0);
	if (math::SimdDVec3::dot(out_n, n0) < 0.0) {
		out_n = -out_n;
	}
	return out_n;
}

double SphericalHeightField::sample_radial_sdf(math::SimdDVec3 pos_rel_center) const noexcept {
	const double r = pos_rel_center.length();
	if (r <= 1.0e-12) {
		return -m_min_radius_m;
	}
	return r - sample_radius(pos_rel_center / r);
}

SphericalRayHit SphericalHeightField::ray_cast(
	math::SimdDVec3 origin_rel_center,
	math::SimdDVec3 unit_dir,
	double max_dist) const noexcept {
	SphericalRayHit hit{};
	if (!is_initialized() || !origin_rel_center.is_finite() || !unit_dir.is_finite() ||
	    !std::isfinite(max_dist) || max_dist < 0.0) {
		return hit;
	}

	const math::SimdDVec3 dir = unit_dir.normalized_or(math::SimdDVec3::zero());
	if (dir.length_sq() <= 0.5) {
		return hit;
	}

	// Cancellation-safe analytic ray-sphere intersection against the outer bounding sphere.
	const double pad = std::max(1.0e-3, m_max_radius_m * 1.0e-9);
	const double r_outer = m_max_radius_m + pad;
	const double b = math::SimdDVec3::dot(origin_rel_center, dir);
	const math::SimdDVec3 closest = origin_rel_center - dir * b;
	const double d_min_sq = closest.length_sq();
	if (d_min_sq > r_outer * r_outer) {
		return hit;
	}

	const double half_chord = std::sqrt(std::max(0.0, r_outer * r_outer - d_min_sq));
	const double t_enter = -b - half_chord;
	const double t_exit = -b + half_chord;
	if (t_exit < 0.0 || t_enter > max_dist) {
		return hit;
	}

	const double t_start = std::max(0.0, t_enter);
	const double t_end = std::min(max_dist, t_exit);

	auto make_hit = [&](double t) noexcept -> SphericalRayHit {
		const math::SimdDVec3 p = origin_rel_center + dir * t;
		SphericalRayHit out{};
		out.hit = true;
		out.distance = t;
		out.point = p;
		out.normal = sample_normal(p.normalized_or(math::SimdDVec3::unit_y()));
		return out;
	};

	double t_prev = t_start;
	double f_prev = sample_radial_sdf(origin_rel_center + dir * t_prev);
	if (f_prev <= 0.0) {
		return make_hit(t_prev);
	}

	const double cell_arc_m = (kHalfPi / static_cast<double>(m_config.face_resolution - 1u)) * m_config.base_radius_m;
	const double step_cap = std::max(1.0e-3, 0.25 * cell_arc_m);
	const double min_step = std::max(1.0e-4, m_config.base_radius_m * 1.0e-7);

	double t_curr = t_prev;
	double f_curr = f_prev;
	for (uint32_t step = 0u; step < kMaxMarchSteps && t_curr < t_end; ++step) {
		const double dt = std::clamp(0.45 * f_curr, min_step, step_cap);
		const double t_next = std::min(t_curr + dt, t_end);
		const double f_next = sample_radial_sdf(origin_rel_center + dir * t_next);

		if (f_next <= kHitSurfaceEps) {
			double lo = t_curr;
			double hi = t_next;
			for (uint32_t it = 0u; it < kBisectionIters; ++it) {
				const double mid = 0.5 * (lo + hi);
				const double f_mid = sample_radial_sdf(origin_rel_center + dir * mid);
				if (f_mid > 0.0) {
					lo = mid;
				} else {
					hi = mid;
				}
			}
			return make_hit(0.5 * (lo + hi));
		}

		t_curr = t_next;
		f_curr = f_next;
	}
	return hit;
}

SphericalContact SphericalHeightField::collide_sphere(
	math::SimdDVec3 center_rel_planet, double sphere_radius) const noexcept {
	SphericalContact contact{};
	if (!is_initialized() || !center_rel_planet.is_finite() ||
	    !std::isfinite(sphere_radius) || sphere_radius < 0.0) {
		return contact;
	}

	const double dist = center_rel_planet.length();
	if (dist <= 1.0e-12) {
		const math::SimdDVec3 n = math::SimdDVec3::unit_y();
		const double terrain_r = sample_radius(n);
		contact.hit = true;
		contact.penetration = terrain_r + sphere_radius;
		contact.point = n * terrain_r;
		contact.normal = n;
		return contact;
	}

	const math::SimdDVec3 unit_dir = center_rel_planet / dist;
	const double terrain_r = sample_radius(unit_dir);
	const double penetration = (terrain_r + sphere_radius) - dist;
	if (penetration <= 0.0) {
		return contact;
	}

	contact.hit = true;
	contact.penetration = penetration;
	contact.point = unit_dir * terrain_r;
	contact.normal = sample_normal(unit_dir);
	return contact;
}

SphericalCraterResult SphericalHeightField::carve_crater(
	math::SimdDVec3 impact_unit_dir,
	double radius_m,
	double depth_m,
	double rim_ratio,
	double ablated_fraction) noexcept {
	SphericalCraterResult result{};
	if (!is_initialized() || !impact_unit_dir.is_finite() ||
	    !std::isfinite(radius_m) || !std::isfinite(depth_m) ||
	    !std::isfinite(rim_ratio) || !std::isfinite(ablated_fraction) ||
	    radius_m <= 0.0 || depth_m <= 0.0) {
		result.revision = revision();
		return result;
	}

	const math::SimdDVec3 impact_dir = impact_unit_dir.normalized_or(math::SimdDVec3::zero());
	if (impact_dir.length_sq() <= 0.5) {
		result.revision = revision();
		return result;
	}

	const double base_r = m_config.base_radius_m;
	const double clamped_ablated = std::clamp(ablated_fraction, 0.0, 1.0);
	const bool has_rim = (rim_ratio > 0.0) && (clamped_ablated < 1.0);
	const double rim_outer_m = has_rim ? (radius_m * (1.10 + std::clamp(rim_ratio, 0.0, 2.0))) : radius_m;
	const double outer_angle = std::min(units::kPi, rim_outer_m / base_r);
	const double cone_limit = std::min(units::kPi, outer_angle + kFaceConeHalfAngle + 1.0e-6);

	const uint32_t res = m_config.face_resolution;
	const double inv_n = 1.0 / static_cast<double>(res - 1u);
	const double cell_arc_m = (kHalfPi * inv_n) * base_r;
	const double rim_span_m = std::max(rim_outer_m - radius_m, 1.0e-9);
	const double inv_r_sq = 1.0 / (radius_m * radius_m);

	core::AlignedBuffer<PendingVertex> rim_vertices;
	double excavated_vol = 0.0;
	double rim_linear_sum = 0.0;
	uint32_t modified = 0u;

	// Pass 1: Excavate parabolic bowl on all cube faces whose bounding cone intersects the crater,
	// and gather candidate rim vertices with exact solid-angle weights.
	double best_dist = std::numeric_limits<double>::infinity();
	uint32_t best_idx = 0u, best_ix = 0u, best_iy = 0u;
	double best_omega = 0.0;
	math::SimdDVec3 best_dir = math::SimdDVec3::zero();
	for (uint32_t face = 0u; face < kFaceCount; ++face) {
		const math::SimdDVec3 face_center(kFaceCenters[face][0], kFaceCenters[face][1], kFaceCenters[face][2]);
		if (angular_distance(face_center, impact_dir) > cone_limit) {
			continue;
		}
		for (uint32_t iy = 0u; iy < res; ++iy) {
			const double v = static_cast<double>(iy) * inv_n;
			for (uint32_t ix = 0u; ix < res; ++ix) {
				const double u = static_cast<double>(ix) * inv_n;
				const math::SimdDVec3 dir = face_uv_to_dir(face, u, v);
				const double surf_dist = angular_distance(dir, impact_dir) * base_r;
				const uint32_t idx = static_cast<uint32_t>(vertex_index(face, ix, iy));
				const double d_omega = vertex_solid_angle(ix, iy, res);
				if (surf_dist < best_dist) {
					best_dist = surf_dist;
					best_idx = idx;
					best_ix = ix;
					best_iy = iy;
					best_omega = d_omega;
					best_dir = dir;
				}
				if (surf_dist > rim_outer_m) {
					continue;
				}
				const double h_orig = static_cast<double>(m_elevations[idx]);

				if (surf_dist < radius_m) {
					const double dh_raw = depth_m * (1.0 - (surf_dist * surf_dist) * inv_r_sq);
					const float h_new_f = static_cast<float>(h_orig - dh_raw);
					const double dh = h_orig - static_cast<double>(h_new_f);
					if (dh > 0.0 && std::isfinite(h_new_f)) {
						m_elevations[idx] = h_new_f;
						const double r0 = base_r + h_orig;
						excavated_vol += -shell_volume_delta(d_omega, r0, -dh);
						++modified;
					}
				} else if (has_rim) {
					const double t = std::clamp((surf_dist - radius_m) / rim_span_m, 0.0, 1.0);
					const double shape = rim_bump_c1(t);
					if (shape > 0.0) {
						const double r0 = base_r + h_orig;
						rim_linear_sum += d_omega * r0 * r0 * shape;
						(void)rim_vertices.try_push_back(PendingVertex{idx, shape, h_orig, d_omega});
					}
				}
			}
		}
	}

	// Sub-cell bowl fallback when a crater falls strictly between vertices of a coarse/even grid.
	// Lower ALL coincident cube-face seam copies so face borders stay watertight (P2-5).
	if (modified == 0u && std::isfinite(best_dist) && best_dist <= cell_arc_m) {
		const bool on_seam = (best_ix == 0u || best_ix + 1u == res || best_iy == 0u || best_iy + 1u == res);
		if (!on_seam) {
			const double h_orig = static_cast<double>(m_elevations[best_idx]);
			const float h_new_f = static_cast<float>(h_orig - depth_m);
			const double dh = h_orig - static_cast<double>(h_new_f);
			if (dh > 0.0 && std::isfinite(h_new_f)) {
				m_elevations[best_idx] = h_new_f;
				excavated_vol += -shell_volume_delta(best_omega, base_r + h_orig, -dh);
				++modified;
			}
		} else {
			for (uint32_t face = 0u; face < kFaceCount; ++face) {
				for (uint32_t iy = 0u; iy < res; ++iy) {
					const bool y_edge = (iy == 0u || iy + 1u == res);
					const double v = static_cast<double>(iy) * inv_n;
					for (uint32_t ix = 0u; ix < res; ++ix) {
						if (!y_edge && ix != 0u && ix + 1u != res) continue;
						const double u = static_cast<double>(ix) * inv_n;
						if (angular_distance(face_uv_to_dir(face, u, v), best_dir) > 1.0e-9) continue;
						const uint32_t idx = static_cast<uint32_t>(vertex_index(face, ix, iy));
						const double h_orig = static_cast<double>(m_elevations[idx]);
						const float h_new_f = static_cast<float>(h_orig - depth_m);
						const double dh = h_orig - static_cast<double>(h_new_f);
						if (dh > 0.0 && std::isfinite(h_new_f)) {
							m_elevations[idx] = h_new_f;
							excavated_vol += -shell_volume_delta(vertex_solid_angle(ix, iy, res), base_r + h_orig, -dh);
							++modified;
						}
					}
				}
			}
		}
	}

	// Fallback when the rim annulus falls entirely between vertices on a coarse grid.
	const double target_rim_vol = excavated_vol * (1.0 - clamped_ablated);
	if (has_rim && target_rim_vol > 0.0 && rim_vertices.empty()) {
		const double fb_outer_m = rim_outer_m + 1.5 * cell_arc_m;
		const double fb_span_m = std::max(fb_outer_m - radius_m, 1.0e-9);
		const double fb_cone = std::min(units::kPi, std::min(units::kPi, fb_outer_m / base_r) + kFaceConeHalfAngle + 1.0e-6);
		for (uint32_t face = 0u; face < kFaceCount; ++face) {
			const math::SimdDVec3 face_center(kFaceCenters[face][0], kFaceCenters[face][1], kFaceCenters[face][2]);
			if (angular_distance(face_center, impact_dir) > fb_cone) {
				continue;
			}
			for (uint32_t iy = 0u; iy < res; ++iy) {
				const double v = static_cast<double>(iy) * inv_n;
				for (uint32_t ix = 0u; ix < res; ++ix) {
					const double u = static_cast<double>(ix) * inv_n;
					const double surf_dist = angular_distance(face_uv_to_dir(face, u, v), impact_dir) * base_r;
					if (surf_dist < radius_m || surf_dist > fb_outer_m) {
						continue;
					}
					const uint32_t idx = static_cast<uint32_t>(vertex_index(face, ix, iy));
					const double h_orig = static_cast<double>(m_elevations[idx]);
					const double shape = std::clamp(1.0 - (surf_dist - radius_m) / fb_span_m, 0.0, 1.0);
					if (shape > 0.0) {
						const double d_omega = vertex_solid_angle(ix, iy, res);
						const double r0 = base_r + h_orig;
						rim_linear_sum += d_omega * r0 * r0 * shape;
						(void)rim_vertices.try_push_back(PendingVertex{idx, shape, h_orig, d_omega});
					}
				}
			}
		}
	}

	// Pass 2: Normalize rim uplift with 2 Newton iterations against exact spherical shell volume.
	if (has_rim && target_rim_vol > 0.0 && rim_linear_sum > 1.0e-18) {
		double rim_scale = target_rim_vol / rim_linear_sum;
		for (uint32_t iter = 0u; iter < 2u; ++iter) {
			double vol = 0.0;
			double dvol_ds = 0.0;
			for (size_t i = 0u; i < rim_vertices.size(); ++i) {
				const PendingVertex &pv = rim_vertices[i];
				const double r0 = base_r + pv.h_orig;
				const double dr = rim_scale * pv.shape;
				vol += shell_volume_delta(pv.d_omega, r0, dr);
				const double r1 = r0 + dr;
				dvol_ds += pv.d_omega * r1 * r1 * pv.shape;
			}
			if (dvol_ds <= 1.0e-18) {
				break;
			}
			const double next_scale = rim_scale - (vol - target_rim_vol) / dvol_ds;
			if (!std::isfinite(next_scale) || next_scale <= 0.0) {
				break;
			}
			rim_scale = next_scale;
		}
		for (size_t i = 0u; i < rim_vertices.size(); ++i) {
			const PendingVertex &pv = rim_vertices[i];
			const float h_old_f = m_elevations[pv.index];
			const float h_new_f = static_cast<float>(pv.h_orig + rim_scale * pv.shape);
			if (std::isfinite(h_new_f) && std::bit_cast<uint32_t>(h_old_f) != std::bit_cast<uint32_t>(h_new_f)) {
				m_elevations[pv.index] = h_new_f;
				++modified;
			}
		}
	}

	if (modified > 0u) {
		sync_cube_face_seams(m_elevations.data(), res, modified);
		recompute_radius_bounds();
		result.revision = m_revision.fetch_add(1u, std::memory_order_release) + 1u;
	} else {
		result.revision = revision();
	}

	result.crater_radius_m = radius_m;
	result.crater_depth_m = depth_m;
	result.excavated_volume_m3 = excavated_vol;
	result.modified_vertices = modified;
	return result;
}

float SphericalHeightField::face_vertex_elevation(uint32_t face, uint32_t ix, uint32_t iy) const noexcept {
	if (!is_initialized() || face >= kFaceCount ||
	    ix >= m_config.face_resolution || iy >= m_config.face_resolution) {
		return 0.0f;
	}
	return m_elevations[vertex_index(face, ix, iy)];
}

} // namespace boil::geom

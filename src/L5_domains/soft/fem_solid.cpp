// Boil Physics Engine — Layer 5 Continuum Neo-Hookean / Von Mises Elastoplastic FEM Solid Solver
// SPDX-License-Identifier: MIT

#include "L5_domains/soft/fem_solid.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace boil::soft {
namespace {

using Vec3 = math::SimdVec3;

/// Column-major 3x3 matrix built from Boil's NEON SimdVec3 columns.
struct Mat3 {
	Vec3 c0 = Vec3::unit_x(), c1 = Vec3::unit_y(), c2 = Vec3::unit_z();

	[[nodiscard]] static Mat3 identity() noexcept { return Mat3{Vec3::unit_x(), Vec3::unit_y(), Vec3::unit_z()}; }
	[[nodiscard]] static Mat3 from_cols(Vec3 a, Vec3 b, Vec3 c) noexcept { return Mat3{a, b, c}; }
	[[nodiscard]] static Mat3 from_array(const float m[9]) noexcept {
		return Mat3{Vec3(m[0], m[1], m[2]), Vec3(m[3], m[4], m[5]), Vec3(m[6], m[7], m[8])};
	}
	void to_array(float out[9]) const noexcept {
		out[0] = c0.x(); out[1] = c0.y(); out[2] = c0.z();
		out[3] = c1.x(); out[4] = c1.y(); out[5] = c1.z();
		out[6] = c2.x(); out[7] = c2.y(); out[8] = c2.z();
	}
	[[nodiscard]] Vec3 mul_vec(Vec3 v) const noexcept { return c0 * v.x() + c1 * v.y() + c2 * v.z(); }
	[[nodiscard]] Mat3 operator+(const Mat3 &r) const noexcept { return Mat3{c0 + r.c0, c1 + r.c1, c2 + r.c2}; }
	[[nodiscard]] Mat3 operator-(const Mat3 &r) const noexcept { return Mat3{c0 - r.c0, c1 - r.c1, c2 - r.c2}; }
	[[nodiscard]] Mat3 operator*(float s) const noexcept { return Mat3{c0 * s, c1 * s, c2 * s}; }
	[[nodiscard]] Mat3 operator*(const Mat3 &r) const noexcept { return Mat3{mul_vec(r.c0), mul_vec(r.c1), mul_vec(r.c2)}; }
	[[nodiscard]] Mat3 transpose() const noexcept {
		return Mat3{Vec3(c0.x(), c1.x(), c2.x()), Vec3(c0.y(), c1.y(), c2.y()), Vec3(c0.z(), c1.z(), c2.z())};
	}
	[[nodiscard]] Mat3 mul_transpose(const Mat3 &r) const noexcept {
		return Mat3{
			mul_vec(Vec3(r.c0.x(), r.c1.x(), r.c2.x())),
			mul_vec(Vec3(r.c0.y(), r.c1.y(), r.c2.y())),
			mul_vec(Vec3(r.c0.z(), r.c1.z(), r.c2.z()))
		};
	}
	[[nodiscard]] Mat3 transpose_mul(const Mat3 &r) const noexcept { return transpose() * r; }
	[[nodiscard]] Mat3 symmetric_part() const noexcept {
		const float s01 = 0.5f * (c1.x() + c0.y());
		const float s02 = 0.5f * (c2.x() + c0.z());
		const float s12 = 0.5f * (c2.y() + c1.z());
		return Mat3{Vec3(c0.x(), s01, s02), Vec3(s01, c1.y(), s12), Vec3(s02, s12, c2.z())};
	}
	[[nodiscard]] float trace() const noexcept { return c0.x() + c1.y() + c2.z(); }
	[[nodiscard]] float frobenius_sq() const noexcept {
		return Vec3::dot(c0, c0) + Vec3::dot(c1, c1) + Vec3::dot(c2, c2);
	}
	[[nodiscard]] Mat3 cofactor() const noexcept {
		return Mat3{Vec3::cross(c1, c2), Vec3::cross(c2, c0), Vec3::cross(c0, c1)};
	}
	[[nodiscard]] float determinant() const noexcept { return Vec3::dot(c0, Vec3::cross(c1, c2)); }
	[[nodiscard]] bool try_inverse(Mat3 &out_inv, float min_abs_det = 1.0e-12f) const noexcept {
		const Mat3 cof = cofactor();
		const float det = Vec3::dot(c0, cof.c0);
		if (!std::isfinite(det) || std::abs(det) <= min_abs_det) return false;
		out_inv = cof.transpose() * (1.0f / det);
		return true;
	}
	[[nodiscard]] bool is_finite() const noexcept { return c0.is_finite() && c1.is_finite() && c2.is_finite(); }
};

struct Quat4 { float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f; };

[[nodiscard]] Quat4 quat_normalize(const Quat4 &q) noexcept {
	const float lsq = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
	if (!std::isfinite(lsq) || lsq <= 1.0e-12f) return Quat4{};
	const float inv_len = 1.0f / std::sqrt(lsq);
	return Quat4{q.x * inv_len, q.y * inv_len, q.z * inv_len, q.w * inv_len};
}

[[nodiscard]] Quat4 quat_mul(const Quat4 &a, const Quat4 &b) noexcept {
	return Quat4{
		a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
		a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
		a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
		a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
	};
}

[[nodiscard]] Mat3 mat3_from_quat(const Quat4 &q) noexcept {
	const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
	const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
	const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
	return Mat3{
		Vec3(1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz), 2.0f * (xz - wy)),
		Vec3(2.0f * (xy - wz), 1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx)),
		Vec3(2.0f * (xz + wy), 2.0f * (yz - wx), 1.0f - 2.0f * (xx + yy))
	};
}

/// Robust quaternion polar decomposition (Muller et al. 2016): extracts R in F = R * S.
[[nodiscard]] Mat3 extract_rotation_3x3(const Mat3 &F, float io_q[4]) noexcept {
	Quat4 q = quat_normalize(Quat4{io_q[0], io_q[1], io_q[2], io_q[3]});
	Mat3 R = mat3_from_quat(q);
	for (uint32_t iter = 0u; iter < 8u; ++iter) {
		const Vec3 num = Vec3::cross(R.c0, F.c0) + Vec3::cross(R.c1, F.c1) + Vec3::cross(R.c2, F.c2);
		const float den = std::abs(Vec3::dot(R.c0, F.c0) + Vec3::dot(R.c1, F.c1) + Vec3::dot(R.c2, F.c2)) + 1.0e-9f;
		const Vec3 omega = num * (1.0f / den);
		const float w = omega.length();
		if (!std::isfinite(w) || w < 1.0e-6f) break;
		const float s = std::sin(0.5f * w) / w;
		q = quat_normalize(quat_mul(Quat4{omega.x() * s, omega.y() * s, omega.z() * s, std::cos(0.5f * w)}, q));
		R = mat3_from_quat(q);
	}
	io_q[0] = q.x; io_q[1] = q.y; io_q[2] = q.z; io_q[3] = q.w;
	return R;
}

[[nodiscard]] float compute_tet_min_altitude(Vec3 x0, Vec3 x1, Vec3 x2, Vec3 x3, float vol6) noexcept {
	const float a0 = Vec3::cross(x2 - x1, x3 - x1).length();
	const float a1 = Vec3::cross(x2 - x0, x3 - x0).length();
	const float a2 = Vec3::cross(x1 - x0, x3 - x0).length();
	const float a3 = Vec3::cross(x1 - x0, x2 - x0).length();
	const float max_area2 = std::max(std::max(a0, a1), std::max(a2, a3));
	return (max_area2 > 1.0e-12f) ? (vol6 / max_area2) : 0.0f;
}

[[nodiscard]] float sanitize_val(float v, float fallback) noexcept { return std::isfinite(v) ? v : fallback; }

[[nodiscard]] FemMaterialDesc sanitize_material(const FemMaterialDesc &raw) noexcept {
	FemMaterialDesc m = raw;
	m.youngs_modulus_pa = std::max(0.0f, sanitize_val(m.youngs_modulus_pa, 2.0e6f));
	m.poissons_ratio = std::clamp(sanitize_val(m.poissons_ratio, 0.30f), 0.0f, 0.48f);
	m.density_kg_m3 = std::max(1.0e-3f, sanitize_val(m.density_kg_m3, 2700.0f));
	m.yield_stress_pa = std::max(0.0f, sanitize_val(m.yield_stress_pa, 0.0f));
	m.hardening_modulus = std::clamp(sanitize_val(m.hardening_modulus, 0.1f), 0.0f, 1.0f);
	m.damping = std::max(0.0f, sanitize_val(m.damping, 0.04f));
	m.max_plastic_strain = std::max(0.0f, sanitize_val(m.max_plastic_strain, 0.45f));
	return m;
}

/// Stable Neo-Hookean (Smith et al. 2018) energy density matching physical (mu, lambda_phys).
[[nodiscard]] float stable_neo_hookean_energy(const Mat3 &F, float mu, float lambda_snh) noexcept {
	const float J = F.determinant();
	const float jm1 = J - 1.0f;
	const float psi = 0.5f * mu * (F.frobenius_sq() - 3.0f) - mu * jm1 + 0.5f * lambda_snh * jm1 * jm1;
	return std::isfinite(psi) ? std::max(0.0f, psi) : 0.0f;
}

/// Exact Voronoi-region closest point on triangle (a, b, c) with barycentric weights (u, v, w).
[[nodiscard]] Vec3 closest_point_on_triangle(
	Vec3 p, Vec3 a, Vec3 b, Vec3 c, float &out_u, float &out_v, float &out_w) noexcept {
	const Vec3 ab = b - a, ac = c - a, ap = p - a;
	const float d1 = Vec3::dot(ab, ap), d2 = Vec3::dot(ac, ap);
	if (d1 <= 0.0f && d2 <= 0.0f) { out_u = 1.0f; out_v = 0.0f; out_w = 0.0f; return a; }

	const Vec3 bp = p - b;
	const float d3 = Vec3::dot(ab, bp), d4 = Vec3::dot(ac, bp);
	if (d3 >= 0.0f && d4 <= d3) { out_u = 0.0f; out_v = 1.0f; out_w = 0.0f; return b; }

	const float vc = d1 * d4 - d3 * d2;
	if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
		const float denom = d1 - d3;
		const float v = (denom > 1.0e-20f) ? (d1 / denom) : 0.0f;
		out_u = 1.0f - v; out_v = v; out_w = 0.0f;
		return a + ab * v;
	}

	const Vec3 cp = p - c;
	const float d5 = Vec3::dot(ab, cp), d6 = Vec3::dot(ac, cp);
	if (d6 >= 0.0f && d5 <= d6) { out_u = 0.0f; out_v = 0.0f; out_w = 1.0f; return c; }

	const float vb = d5 * d2 - d1 * d6;
	if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
		const float denom = d2 - d6;
		const float w = (denom > 1.0e-20f) ? (d2 / denom) : 0.0f;
		out_u = 1.0f - w; out_v = 0.0f; out_w = w;
		return a + ac * w;
	}

	const float va = d3 * d6 - d5 * d4;
	if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
		const float num = d4 - d3;
		const float denom = num + (d5 - d6);
		const float t = (denom > 1.0e-20f) ? (num / denom) : 0.0f;
		out_u = 0.0f; out_v = 1.0f - t; out_w = t;
		return b + (c - b) * t;
	}

	const float sum = va + vb + vc;
	if (sum <= 1.0e-20f) { out_u = 1.0f; out_v = 0.0f; out_w = 0.0f; return a; }
	const float inv_sum = 1.0f / sum;
	const float v = vb * inv_sum, w = vc * inv_sum;
	out_u = 1.0f - v - w; out_v = v; out_w = w;
	return a + ab * v + ac * w;
}

} // namespace

void FemSolidSim::clear() noexcept {
	m_pos_x.clear(); m_pos_y.clear(); m_pos_z.clear();
	m_vel_x.clear(); m_vel_y.clear(); m_vel_z.clear();
	m_inv_mass.clear();
	m_force_x.clear(); m_force_y.clear(); m_force_z.clear();
	m_tets.clear();
	m_surface_tris.clear();
	m_surface_dirty = false; ++m_topology_rev;
}

void FemSolidSim::set_material(const FemMaterialDesc &mat) noexcept { m_material = sanitize_material(mat); }

void FemSolidSim::compute_lame_params(float &out_mu, float &out_lambda_phys, float &out_lambda_snh) const noexcept {
	const float E = std::max(0.0f, m_material.youngs_modulus_pa);
	const float nu = std::clamp(m_material.poissons_ratio, 0.0f, 0.48f);
	out_mu = E / (2.0f * (1.0f + nu));
	out_lambda_phys = (E * nu) / ((1.0f + nu) * (1.0f - 2.0f * nu));
	out_lambda_snh = out_lambda_phys + out_mu;
}

Result<uint32_t> FemSolidSim::add_vertex(Vec3 local_pos, float mass, Vec3 initial_vel) noexcept {
	if (!local_pos.is_finite() || !initial_vel.is_finite() || !std::isfinite(mass) || mass < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	const uint32_t idx = static_cast<uint32_t>(m_pos_x.size());
	const float inv_m = (mass > 0.0f) ? (1.0f / mass) : 0.0f;
	if (m_pos_x.try_push_back(local_pos.x()) != ErrorCode::Ok || m_pos_y.try_push_back(local_pos.y()) != ErrorCode::Ok ||
	    m_pos_z.try_push_back(local_pos.z()) != ErrorCode::Ok || m_vel_x.try_push_back(initial_vel.x()) != ErrorCode::Ok ||
	    m_vel_y.try_push_back(initial_vel.y()) != ErrorCode::Ok || m_vel_z.try_push_back(initial_vel.z()) != ErrorCode::Ok ||
	    m_inv_mass.try_push_back(inv_m) != ErrorCode::Ok || m_force_x.try_push_back(0.0f) != ErrorCode::Ok ||
	    m_force_y.try_push_back(0.0f) != ErrorCode::Ok || m_force_z.try_push_back(0.0f) != ErrorCode::Ok) {
		const std::size_t n = idx;
		(void)m_pos_x.try_resize(n); (void)m_pos_y.try_resize(n); (void)m_pos_z.try_resize(n);
		(void)m_vel_x.try_resize(n); (void)m_vel_y.try_resize(n); (void)m_vel_z.try_resize(n);
		(void)m_inv_mass.try_resize(n);
		(void)m_force_x.try_resize(n); (void)m_force_y.try_resize(n); (void)m_force_z.try_resize(n);
		return ErrorCode::OutOfMemory;
	}
	return idx;
}

Result<uint32_t> FemSolidSim::add_tet(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) noexcept {
	const uint32_t n = vertex_count();
	if (v0 >= n || v1 >= n || v2 >= n || v3 >= n ||
	    v0 == v1 || v0 == v2 || v0 == v3 || v1 == v2 || v1 == v3 || v2 == v3) {
		return ErrorCode::InvalidArgument;
	}
	const Vec3 x0 = vertex_pos_fast(v0), x1 = vertex_pos_fast(v1);
	Vec3 x2 = vertex_pos_fast(v2), x3 = vertex_pos_fast(v3);
	Mat3 dm = Mat3::from_cols(x1 - x0, x2 - x0, x3 - x0);
	float vol6 = dm.determinant();
	if (!std::isfinite(vol6) || std::abs(vol6) <= 1.0e-12f) return ErrorCode::DegenerateGeometry;
	if (vol6 < 0.0f) {
		std::swap(v2, v3);
		std::swap(x2, x3);
		dm = Mat3::from_cols(x1 - x0, x2 - x0, x3 - x0);
		vol6 = -vol6;
	}
	Mat3 dm_inv{};
	if (!dm.try_inverse(dm_inv)) return ErrorCode::DegenerateGeometry;
	FemTet tet{};
	tet.v0 = v0; tet.v1 = v1; tet.v2 = v2; tet.v3 = v3;
	tet.rest_volume = vol6 * (1.0f / 6.0f);
	tet.h_min = compute_tet_min_altitude(x0, x1, x2, x3, vol6);
	dm_inv.to_array(tet.dm_inv);
	const uint32_t idx = static_cast<uint32_t>(m_tets.size());
	if (m_tets.try_push_back(tet) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	m_surface_dirty = true; ++m_topology_rev;
	return idx;
}

void FemSolidSim::rebuild_surface_tris() noexcept {
	m_surface_tris.clear();
	const uint32_t nt = tet_count();
	if (nt == 0u) { m_surface_dirty = false; return; }

	struct FaceEntry {
		uint32_t k0, k1, k2;
		uint32_t v0, v1, v2;
	};
	core::AlignedBuffer<FaceEntry, 16> faces;
	if (faces.try_reserve(static_cast<std::size_t>(nt) * 4u) != ErrorCode::Ok) return;

	bool alloc_ok = true;
	auto push_face = [&faces, &alloc_ok](uint32_t a, uint32_t b, uint32_t c) noexcept {
		uint32_t s0 = a, s1 = b, s2 = c;
		if (s0 > s1) std::swap(s0, s1);
		if (s1 > s2) std::swap(s1, s2);
		if (s0 > s1) std::swap(s0, s1);
		if (faces.try_push_back(FaceEntry{s0, s1, s2, a, b, c}) != ErrorCode::Ok) alloc_ok = false;
	};
	for (const FemTet &t : m_tets.span()) {
		// Outward-oriented faces for positive-volume tet det(x1-x0, x2-x0, x3-x0) > 0.
		push_face(t.v1, t.v2, t.v3);
		push_face(t.v0, t.v3, t.v2);
		push_face(t.v0, t.v1, t.v3);
		push_face(t.v0, t.v2, t.v1);
	}
	if (!alloc_ok) return;
	std::sort(faces.begin(), faces.end(), [](const FaceEntry &l, const FaceEntry &r) noexcept {
		if (l.k0 != r.k0) return l.k0 < r.k0;
		if (l.k1 != r.k1) return l.k1 < r.k1;
		return l.k2 < r.k2;
	});
	const std::size_t nf = faces.size();
	for (std::size_t i = 0u; i < nf; ) {
		std::size_t j = i + 1u;
		while (j < nf && faces[j].k0 == faces[i].k0 && faces[j].k1 == faces[i].k1 && faces[j].k2 == faces[i].k2) {
			++j;
		}
		if (j - i == 1u) {
			if (m_surface_tris.try_push_back(FemSurfaceTri{faces[i].v0, faces[i].v1, faces[i].v2}) != ErrorCode::Ok) {
				m_surface_tris.clear();
				return;
			}
		}
		i = j;
	}
	m_surface_dirty = false;
}

bool FemSolidSim::pin_vertex(uint32_t vertex) noexcept {
	if (vertex >= vertex_count()) return false;
	m_inv_mass[vertex] = 0.0f;
	m_vel_x[vertex] = 0.0f; m_vel_y[vertex] = 0.0f; m_vel_z[vertex] = 0.0f;
	return true;
}

Result<void> FemSolidSim::build_box_grid(
	const matter::SpacePos &origin, uint32_t nx, uint32_t ny, uint32_t nz,
	Vec3 half_extents, const FemMaterialDesc &mat, bool pin_min_x) noexcept {
	if (nx == 0u || ny == 0u || nz == 0u || nx > 64u || ny > 64u || nz > 64u ||
	    !half_extents.is_finite() || !origin.is_finite() ||
	    half_extents.x() <= 0.0f || half_extents.y() <= 0.0f || half_extents.z() <= 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	const uint64_t sx64 = static_cast<uint64_t>(nx) + 1ull;
	const uint64_t sy64 = static_cast<uint64_t>(ny) + 1ull;
	const uint64_t sz64 = static_cast<uint64_t>(nz) + 1ull;
	const uint64_t num_verts = sx64 * sy64 * sz64;
	const uint64_t num_tets = 5ull * static_cast<uint64_t>(nx) * static_cast<uint64_t>(ny) * static_cast<uint64_t>(nz);
	if (num_verts > 65536ull || num_tets > 327680ull) {
		return ErrorCode::OutOfCapacity;
	}
	clear();
	m_origin = origin;
	m_material = sanitize_material(mat);

	const uint32_t sx = static_cast<uint32_t>(sx64), sy = static_cast<uint32_t>(sy64), sz = static_cast<uint32_t>(sz64);
	const std::size_t vert_cap = static_cast<std::size_t>(num_verts);
	const std::size_t tet_cap = static_cast<std::size_t>(num_tets);
	if (m_pos_x.try_reserve(vert_cap) != ErrorCode::Ok || m_pos_y.try_reserve(vert_cap) != ErrorCode::Ok ||
	    m_pos_z.try_reserve(vert_cap) != ErrorCode::Ok || m_vel_x.try_reserve(vert_cap) != ErrorCode::Ok ||
	    m_vel_y.try_reserve(vert_cap) != ErrorCode::Ok || m_vel_z.try_reserve(vert_cap) != ErrorCode::Ok ||
	    m_inv_mass.try_reserve(vert_cap) != ErrorCode::Ok || m_force_x.try_reserve(vert_cap) != ErrorCode::Ok ||
	    m_force_y.try_reserve(vert_cap) != ErrorCode::Ok || m_force_z.try_reserve(vert_cap) != ErrorCode::Ok ||
	    m_tets.try_reserve(tet_cap) != ErrorCode::Ok) {
		clear();
		return ErrorCode::OutOfMemory;
	}
	core::AlignedBuffer<float, 64> lump_mass;
	if (lump_mass.try_resize(vert_cap, 0.0f) != ErrorCode::Ok) { clear(); return ErrorCode::OutOfMemory; }

	const float dx = (2.0f * half_extents.x()) / static_cast<float>(nx);
	const float dy = (2.0f * half_extents.y()) / static_cast<float>(ny);
	const float dz = (2.0f * half_extents.z()) / static_cast<float>(nz);
	for (uint32_t k = 0u; k < sz; ++k) {
		const float z = -half_extents.z() + dz * static_cast<float>(k);
		for (uint32_t j = 0u; j < sy; ++j) {
			const float y = -half_extents.y() + dy * static_cast<float>(j);
			for (uint32_t i = 0u; i < sx; ++i) {
				const auto vr = add_vertex(Vec3(-half_extents.x() + dx * static_cast<float>(i), y, z), 0.0f);
				if (!vr.ok()) { clear(); return vr.error(); }
			}
		}
	}

	auto vid = [sx, sy](uint32_t i, uint32_t j, uint32_t k) noexcept { return i + sx * (j + sy * k); };
	auto push_tet = [this, &lump_mass](uint32_t a, uint32_t b, uint32_t c, uint32_t d) noexcept -> ErrorCode {
		const auto tr = add_tet(a, b, c, d);
		if (!tr.ok()) return tr.error();
		const FemTet &t = m_tets[tr.value()];
		const float qm = 0.25f * m_material.density_kg_m3 * t.rest_volume;
		lump_mass[t.v0] += qm; lump_mass[t.v1] += qm; lump_mass[t.v2] += qm; lump_mass[t.v3] += qm;
		return ErrorCode::Ok;
	};

	// Alternating-parity Kuhn 5-tet decomposition ensures identical diagonals across every shared face.
	for (uint32_t k = 0u; k < nz; ++k) {
		for (uint32_t j = 0u; j < ny; ++j) {
			for (uint32_t i = 0u; i < nx; ++i) {
				const uint32_t v000 = vid(i, j, k), v100 = vid(i + 1u, j, k);
				const uint32_t v010 = vid(i, j + 1u, k), v110 = vid(i + 1u, j + 1u, k);
				const uint32_t v001 = vid(i, j, k + 1u), v101 = vid(i + 1u, j, k + 1u);
				const uint32_t v011 = vid(i, j + 1u, k + 1u), v111 = vid(i + 1u, j + 1u, k + 1u);
				const uint32_t even[5][4] = {
					{v100, v000, v101, v110}, {v010, v000, v110, v011},
					{v001, v000, v011, v101}, {v111, v110, v101, v011}, {v000, v110, v011, v101}
				};
				const uint32_t odd[5][4] = {
					{v000, v100, v010, v001}, {v110, v100, v111, v010},
					{v101, v100, v001, v111}, {v011, v010, v111, v001}, {v100, v010, v001, v111}
				};
				const auto &tets = (((i + j + k) & 1u) == 0u) ? even : odd;
				for (const auto &q : tets) {
					if (const ErrorCode err = push_tet(q[0], q[1], q[2], q[3]); err != ErrorCode::Ok) {
						clear();
						return err;
					}
				}
			}
		}
	}

	for (uint32_t k = 0u; k < sz; ++k) {
		for (uint32_t j = 0u; j < sy; ++j) {
			for (uint32_t i = 0u; i < sx; ++i) {
				const uint32_t v = vid(i, j, k);
				const bool pinned = pin_min_x && (i == 0u);
				m_inv_mass[v] = (!pinned && lump_mass[v] > 0.0f) ? (1.0f / lump_mass[v]) : 0.0f;
			}
		}
	}
	rebuild_surface_tris();
	return Result<void>::success();
}

uint32_t FemSolidSim::apply_impulse_sphere(Vec3 local_center, float radius, Vec3 impulse) noexcept {
	if (!local_center.is_finite() || !impulse.is_finite() || !std::isfinite(radius) || radius <= 0.0f) return 0u;
	const uint32_t nv = vertex_count();
	const float r_sq = radius * radius, inv_r = 1.0f / radius;
	float sum_w = 0.0f;
	uint32_t hit = 0u;
	for (uint32_t v = 0u; v < nv; ++v) {
		if (m_inv_mass[v] <= 0.0f) continue;
		const float d_sq = (vertex_pos_fast(v) - local_center).length_sq();
		if (d_sq <= r_sq) { sum_w += 1.0f - 0.5f * (std::sqrt(d_sq) * inv_r); ++hit; }
	}
	if (hit == 0u || sum_w <= 0.0f) return 0u;
	const float inv_sum_w = 1.0f / sum_w;
	for (uint32_t v = 0u; v < nv; ++v) {
		if (m_inv_mass[v] <= 0.0f) continue;
		const float d_sq = (vertex_pos_fast(v) - local_center).length_sq();
		if (d_sq <= r_sq) {
			const float w = (1.0f - 0.5f * (std::sqrt(d_sq) * inv_r)) * inv_sum_w;
			const Vec3 dv = impulse * (w * m_inv_mass[v]);
			m_vel_x[v] += dv.x(); m_vel_y[v] += dv.y(); m_vel_z[v] += dv.z();
		}
	}
	return hit;
}

uint32_t FemSolidSim::collide_sphere(
	Vec3 local_center, float radius, Vec3 sphere_vel, float restitution,
	Vec3 &out_impulse_on_sphere, float sphere_inv_mass, Vec3 *out_pos_corr_on_sphere) noexcept {
	out_impulse_on_sphere = Vec3::zero();
	if (out_pos_corr_on_sphere != nullptr) *out_pos_corr_on_sphere = Vec3::zero();
	if (!local_center.is_finite() || !sphere_vel.is_finite() || !std::isfinite(radius) || radius <= 0.0f) return 0u;
	const float e = std::clamp(sanitize_val(restitution, 0.0f), 0.0f, 1.0f);
	const float inv_m_s = std::isfinite(sphere_inv_mass) ? std::max(0.0f, sphere_inv_mass) : 0.0f;
	const float r_sq = radius * radius;
	Vec3 cur_center = local_center;
	Vec3 cur_sv = sphere_vel;
	uint32_t contacts = 0u;

	if (m_tets.empty()) {
		// Bare-vertex fallback when no tetrahedra are present.
		const uint32_t nv = vertex_count();
		for (uint32_t v = 0u; v < nv; ++v) {
			const Vec3 p = vertex_pos_fast(v), d = p - cur_center;
			const float d_sq = d.length_sq();
			if (d_sq >= r_sq) continue;
			++contacts;
			const float inv_m_v = m_inv_mass[v];
			const float w_sum = inv_m_v + inv_m_s;
			if (w_sum <= 0.0f) continue;
			float dist = 0.0f;
			Vec3 n = Vec3::unit_y();
			if (d_sq > 1.0e-12f) { dist = std::sqrt(d_sq); n = d * (1.0f / dist); }
			const float pen = radius - dist;
			const float fem_pen = (out_pos_corr_on_sphere != nullptr) ? (pen * (inv_m_v / w_sum)) : ((inv_m_v > 0.0f) ? pen : 0.0f);
			const float sph_pen = (out_pos_corr_on_sphere != nullptr) ? (pen * (inv_m_s / w_sum)) : 0.0f;
			if (fem_pen > 0.0f) {
				const Vec3 p_out = p + n * fem_pen;
				m_pos_x[v] = p_out.x(); m_pos_y[v] = p_out.y(); m_pos_z[v] = p_out.z();
			}
			if (sph_pen > 0.0f) {
				const Vec3 ds = n * (-sph_pen);
				cur_center += ds;
				*out_pos_corr_on_sphere += ds;
			}
			const Vec3 vv = vertex_vel_fast(v);
			const float vn = Vec3::dot(vv - cur_sv, n);
			if (vn < 0.0f) {
				const float j_n = -(1.0f + e) * vn / w_sum;
				const Vec3 j_vec = n * j_n;
				if (inv_m_v > 0.0f) {
					const Vec3 dv = j_vec * inv_m_v;
					m_vel_x[v] = vv.x() + dv.x(); m_vel_y[v] = vv.y() + dv.y(); m_vel_z[v] = vv.z() + dv.z();
				}
				cur_sv -= j_vec * inv_m_s;
				out_impulse_on_sphere -= j_vec;
			}
		}
		return contacts;
	}

	if (m_surface_dirty) rebuild_surface_tris();

	// Exterior surface-triangle collision with Galilean-invariant sidedness & mass-weighted projection/impulse.
	for (const FemSurfaceTri &tri : m_surface_tris.span()) {
		const Vec3 s_min = cur_center - Vec3::splat(radius);
		const Vec3 s_max = cur_center + Vec3::splat(radius);
		const uint32_t i0 = tri.v0, i1 = tri.v1, i2 = tri.v2;
		const Vec3 p0 = vertex_pos_fast(i0), p1 = vertex_pos_fast(i1), p2 = vertex_pos_fast(i2);
		const Vec3 t_min = Vec3::min(p0, Vec3::min(p1, p2));
		const Vec3 t_max = Vec3::max(p0, Vec3::max(p1, p2));
		if (t_max.x() < s_min.x() || t_min.x() > s_max.x() ||
		    t_max.y() < s_min.y() || t_min.y() > s_max.y() ||
		    t_max.z() < s_min.z() || t_min.z() > s_max.z()) {
			continue;
		}
		float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
		const Vec3 q = closest_point_on_triangle(cur_center, p0, p1, p2, b0, b1, b2);
		const Vec3 d = q - cur_center;
		const float d_sq = d.length_sq();
		if (d_sq >= r_sq) continue;

		const Vec3 v_q = vertex_vel_fast(i0) * b0 + vertex_vel_fast(i1) * b1 + vertex_vel_fast(i2) * b2;
		const Vec3 tri_n_raw = Vec3::cross(p1 - p0, p2 - p0);
		const float tri_n_sq = tri_n_raw.length_sq();
		Vec3 n = Vec3::unit_y();
		float pen = radius;
		if (d_sq > 1.0e-12f) {
			const float dist = std::sqrt(d_sq);
			if (tri_n_sq > 1.0e-12f) {
				const float tri_n_len = std::sqrt(tri_n_sq);
				const float signed_side = Vec3::dot(cur_center - q, tri_n_raw) / tri_n_len;
				if (signed_side < -1.0e-5f) {
					const bool interior_q = (b0 > 1.0e-4f && b1 > 1.0e-4f && b2 > 1.0e-4f);
					const bool entering = Vec3::dot(cur_sv - v_q, tri_n_raw) < 0.0f;
					if (!interior_q || !entering || dist >= 0.5f * radius) continue;
					n = tri_n_raw * (-1.0f / tri_n_len);
					pen = std::min(radius + dist, 2.0f * radius);
				} else {
					n = d * (1.0f / dist);
					pen = radius - dist;
				}
			} else {
				n = d * (1.0f / dist);
				pen = radius - dist;
			}
		} else if (tri_n_sq > 1.0e-12f) {
			n = tri_n_raw * (-1.0f / std::sqrt(tri_n_sq));
		}

		++contacts;
		const float w0 = m_inv_mass[i0], w1 = m_inv_mass[i1], w2 = m_inv_mass[i2];
		const float bw0 = b0 * w0, bw1 = b1 * w1, bw2 = b2 * w2;
		const float max_bw = std::max(bw0, std::max(bw1, bw2));
		const float w_tri = b0 * bw0 + b1 * bw1 + b2 * bw2;
		const float w_sum = w_tri + inv_m_s;
		if (w_sum <= 1.0e-20f) continue;

		const float fem_pen = (out_pos_corr_on_sphere != nullptr) ? (pen * (w_tri / w_sum)) : pen;
		const float sph_pen = (out_pos_corr_on_sphere != nullptr) ? (pen * (inv_m_s / w_sum)) : 0.0f;
		if (w_tri > 1.0e-20f && max_bw > 1.0e-20f && fem_pen > 0.0f) {
			const float pos_scale = std::min(fem_pen / w_tri, (1.5f * fem_pen) / max_bw);
			if (w0 > 0.0f) {
				const Vec3 dp = n * (bw0 * pos_scale);
				m_pos_x[i0] += dp.x(); m_pos_y[i0] += dp.y(); m_pos_z[i0] += dp.z();
			}
			if (w1 > 0.0f) {
				const Vec3 dp = n * (bw1 * pos_scale);
				m_pos_x[i1] += dp.x(); m_pos_y[i1] += dp.y(); m_pos_z[i1] += dp.z();
			}
			if (w2 > 0.0f) {
				const Vec3 dp = n * (bw2 * pos_scale);
				m_pos_x[i2] += dp.x(); m_pos_y[i2] += dp.y(); m_pos_z[i2] += dp.z();
			}
		}
		if (sph_pen > 0.0f) {
			const Vec3 ds = n * (-sph_pen);
			cur_center += ds;
			*out_pos_corr_on_sphere += ds;
		}

		const float vn = Vec3::dot(v_q - cur_sv, n);
		if (vn < 0.0f) {
			const float w_sum_eff = std::max(w_sum, 0.5f * max_bw);
			const float j_n = -(1.0f + e) * vn / w_sum_eff;
			const Vec3 j_vec = n * j_n;
			if (w0 > 0.0f) {
				const Vec3 dv = j_vec * bw0;
				m_vel_x[i0] += dv.x(); m_vel_y[i0] += dv.y(); m_vel_z[i0] += dv.z();
			}
			if (w1 > 0.0f) {
				const Vec3 dv = j_vec * bw1;
				m_vel_x[i1] += dv.x(); m_vel_y[i1] += dv.y(); m_vel_z[i1] += dv.z();
			}
			if (w2 > 0.0f) {
				const Vec3 dv = j_vec * bw2;
				m_vel_x[i2] += dv.x(); m_vel_y[i2] += dv.y(); m_vel_z[i2] += dv.z();
			}
			cur_sv -= j_vec * inv_m_s;
			out_impulse_on_sphere -= j_vec;
		}
	}
	return contacts;
}

Result<void> FemSolidSim::step(float dt) noexcept {
	if (!std::isfinite(dt) || dt < 0.0f) return ErrorCode::InvalidArgument;
	if (dt == 0.0f || m_pos_x.empty()) return Result<void>::success();
	const uint32_t substeps = std::max(1u, m_config.substeps);
	const float dt_sub = dt / static_cast<float>(substeps);
	for (uint32_t s = 0u; s < substeps; ++s) step_substep(dt_sub);
	return Result<void>::success();
}

void FemSolidSim::step_substep(float dt_sub) noexcept {
	const uint32_t nv = vertex_count(), nt = tet_count();
	for (uint32_t v = 0u; v < nv; ++v) { m_force_x[v] = 0.0f; m_force_y[v] = 0.0f; m_force_z[v] = 0.0f; }

	float mu = 0.0f, lambda_phys = 0.0f, lambda_snh = 0.0f;
	compute_lame_params(mu, lambda_phys, lambda_snh);
	const float rho = std::max(1.0e-3f, m_material.density_kg_m3);
	const float p_wave_speed = std::sqrt((lambda_phys + 2.0f * mu) / rho);
	const float impedance = std::sqrt(rho * (lambda_phys + 2.0f * mu));
	const float yield_s = m_material.yield_stress_pa, H = m_material.hardening_modulus;
	const float max_ps = m_material.max_plastic_strain, damp = m_material.damping;
	constexpr float kSqrt6 = 2.449489742783178f;

	// Uniform mesh-wide CFL stiffness scaling avoids intra-cell Kuhn 5-tet skew while preserving momentum.
	float min_h = 0.0f;
	for (const FemTet &t : m_tets.span()) {
		if (t.h_min > 1.0e-6f && (min_h == 0.0f || t.h_min < min_h)) min_h = t.h_min;
	}
	float global_cfl = 1.0f;
	const float wave_dist = p_wave_speed * dt_sub, cfl_limit = 0.45f * min_h;
	if (min_h > 0.0f && wave_dist > cfl_limit && wave_dist > 1.0e-9f) {
		const float r = cfl_limit / wave_dist;
		global_cfl = r * r;
	}

	for (uint32_t e = 0u; e < nt; ++e) {
		FemTet &tet = m_tets[e];
		const uint32_t i0 = tet.v0, i1 = tet.v1, i2 = tet.v2, i3 = tet.v3;
		const Vec3 x0 = vertex_pos_fast(i0);
		const Mat3 Ds = Mat3::from_cols(vertex_pos_fast(i1) - x0, vertex_pos_fast(i2) - x0, vertex_pos_fast(i3) - x0);
		Mat3 Dm_inv = Mat3::from_array(tet.dm_inv);
		Mat3 F = Ds * Dm_inv;
		if (!F.is_finite()) continue;
		Mat3 cof = F.cofactor();
		float J = Vec3::dot(F.c0, cof.c0);

		// Von Mises J2 plasticity return mapping in the corotational frame (isochoric det(Fp) = 1).
		if (yield_s > 0.0f && mu > 0.0f && J > 0.05f && tet.plastic_strain < max_ps) {
			const Mat3 R = extract_rotation_3x3(F, tet.rot_q);
			const Mat3 S = R.transpose_mul(F).symmetric_part();
			const Mat3 eps = S - Mat3::identity();
			const Mat3 eps_dev = eps - (Mat3::identity() * (eps.trace() * (1.0f / 3.0f)));
			const float eps_dev_norm = std::sqrt(std::max(0.0f, eps_dev.frobenius_sq()));
			const float sigma_vm = kSqrt6 * mu * eps_dev_norm;
			const float sigma_y_eff = yield_s * (1.0f + H * tet.plastic_strain);
			if (sigma_vm > sigma_y_eff && eps_dev_norm > 1.0e-8f) {
				float gamma_p = std::min((sigma_vm - sigma_y_eff) / (sigma_vm * (1.0f + H)), 0.5f / std::max(1.0f, eps_dev_norm));
				const float d_eps_p = gamma_p * eps_dev_norm;
				const float room = max_ps - tet.plastic_strain;
				if (d_eps_p > room) gamma_p *= room / d_eps_p;
				if (gamma_p > 0.0f) {
					Mat3 M = Mat3::identity() + (eps_dev * gamma_p);
					const float det_m = M.determinant();
					if (std::isfinite(det_m) && det_m > 1.0e-4f) {
						M = M * (1.0f / std::cbrt(det_m));
						Mat3 M_inv{};
						if (M.try_inverse(M_inv, 1.0e-6f)) {
							Dm_inv = Dm_inv * M_inv;
							Dm_inv.to_array(tet.dm_inv);
							tet.plastic_strain = std::min(max_ps, tet.plastic_strain + gamma_p * eps_dev_norm);
							F = Ds * Dm_inv;
							cof = F.cofactor();
							J = Vec3::dot(F.c0, cof.c0);
						}
					}
				}
			}
		}

		// Singularity-free Stable Neo-Hookean (Smith et al. 2018): P = mu*(F - cof(F)) + lambda_snh*(J - 1)*cof(F).
		Mat3 P = (F - cof) * mu + cof * (lambda_snh * (J - 1.0f));

		// Frame-indifferent viscous damping: S_v = c_v * E_dot, P_v = F * S_v (zero torque & rigid-spin damping).
		if (damp > 0.0f && tet.h_min > 1.0e-6f) {
			const Vec3 v0 = vertex_vel_fast(i0);
			const Mat3 Dv = Mat3::from_cols(vertex_vel_fast(i1) - v0, vertex_vel_fast(i2) - v0, vertex_vel_fast(i3) - v0);
			const Mat3 E_dot = F.transpose_mul(Dv * Dm_inv).symmetric_part();
			const float c_v = std::min(2.0f * damp * impedance * tet.h_min, (0.20f * rho * tet.h_min * tet.h_min) / dt_sub);
			P = P + (F * E_dot) * c_v;
		}

		const float cfl_scale = (tet.h_min > 1.0e-6f) ? global_cfl : 0.0f;
		const Mat3 H_mat = P.mul_transpose(Dm_inv) * (-tet.rest_volume * cfl_scale);
		if (!H_mat.is_finite()) continue;
		Vec3 f1 = H_mat.c0, f2 = H_mat.c1, f3 = H_mat.c2, f0 = -(f1 + f2 + f3);

		const float max_dv = (tet.h_min > 1.0e-6f) ? ((0.5f * tet.h_min) / dt_sub) : 50.0f;
		const float dv_max = std::max(
			std::max(f0.length() * m_inv_mass[i0], f1.length() * m_inv_mass[i1]),
			std::max(f2.length() * m_inv_mass[i2], f3.length() * m_inv_mass[i3])) * dt_sub;
		if (dv_max > max_dv && dv_max > 1.0e-9f) {
			const float s = max_dv / dv_max;
			f0 *= s; f1 *= s; f2 *= s; f3 *= s;
		}
		m_force_x[i0] += f0.x(); m_force_y[i0] += f0.y(); m_force_z[i0] += f0.z();
		m_force_x[i1] += f1.x(); m_force_y[i1] += f1.y(); m_force_z[i1] += f1.z();
		m_force_x[i2] += f2.x(); m_force_y[i2] += f2.y(); m_force_z[i2] += f2.z();
		m_force_x[i3] += f3.x(); m_force_y[i3] += f3.y(); m_force_z[i3] += f3.z();
	}

	const float gx = m_config.gravity.x(), gy = m_config.gravity.y(), gz = m_config.gravity.z();
	const bool has_floor = m_config.has_floor;
	const float floor_y = m_config.floor_y, floor_e = std::clamp(m_config.floor_restitution, 0.0f, 1.0f);
	const float floor_mu = std::max(0.0f, m_config.floor_friction);
	for (uint32_t v = 0u; v < nv; ++v) {
		const float inv_m = m_inv_mass[v];
		if (inv_m <= 0.0f) continue;
		float vx = m_vel_x[v] + (gx + m_force_x[v] * inv_m) * dt_sub;
		float vy = m_vel_y[v] + (gy + m_force_y[v] * inv_m) * dt_sub;
		float vz = m_vel_z[v] + (gz + m_force_z[v] * inv_m) * dt_sub;
		float px = m_pos_x[v] + vx * dt_sub, py = m_pos_y[v] + vy * dt_sub, pz = m_pos_z[v] + vz * dt_sub;
		if (has_floor && py < floor_y) {
			py = floor_y;
			if (vy < 0.0f) {
				const float vn = -vy;
				vy = vn * floor_e;
				const float vt_sq = vx * vx + vz * vz;
				if (vt_sq > 1.0e-12f) {
					const float vt = std::sqrt(vt_sq);
					const float scale = (vt - std::min(vt, floor_mu * (1.0f + floor_e) * vn)) / vt;
					vx *= scale; vz *= scale;
				}
			}
		}
		m_vel_x[v] = vx; m_vel_y[v] = vy; m_vel_z[v] = vz;
		m_pos_x[v] = px; m_pos_y[v] = py; m_pos_z[v] = pz;
	}
}

float FemSolidSim::max_plastic_strain() const noexcept {
	float best = 0.0f;
	for (const FemTet &tet : m_tets.span()) best = std::max(best, tet.plastic_strain);
	return best;
}

float FemSolidSim::mean_plastic_strain() const noexcept {
	if (m_tets.empty()) return 0.0f;
	double sum = 0.0;
	for (const FemTet &tet : m_tets.span()) sum += static_cast<double>(tet.plastic_strain);
	return static_cast<float>(sum / static_cast<double>(m_tets.size()));
}

float FemSolidSim::elastic_energy_j() const noexcept {
	float mu = 0.0f, lambda_phys = 0.0f, lambda_snh = 0.0f;
	compute_lame_params(mu, lambda_phys, lambda_snh);
	double total = 0.0;
	for (const FemTet &tet : m_tets.span()) {
		const Vec3 x0 = vertex_pos_fast(tet.v0);
		const Mat3 Ds = Mat3::from_cols(vertex_pos_fast(tet.v1) - x0, vertex_pos_fast(tet.v2) - x0, vertex_pos_fast(tet.v3) - x0);
		total += static_cast<double>(tet.rest_volume * stable_neo_hookean_energy(Ds * Mat3::from_array(tet.dm_inv), mu, lambda_snh));
	}
	return static_cast<float>(total);
}

FemBounds FemSolidSim::bounds() const noexcept {
	FemBounds b{};
	const uint32_t nv = vertex_count();
	if (nv == 0u) return b;
	Vec3 lo = vertex_pos_fast(0u), hi = lo;
	for (uint32_t v = 1u; v < nv; ++v) {
		const Vec3 p = vertex_pos_fast(v);
		lo = Vec3::min(lo, p); hi = Vec3::max(hi, p);
	}
	b.min_pt = lo; b.max_pt = hi; b.valid = true;
	return b;
}

bool FemSolidSim::all_finite() const noexcept {
	const uint32_t nv = vertex_count();
	for (uint32_t v = 0u; v < nv; ++v) {
		if (!vertex_pos_fast(v).is_finite() || !vertex_vel_fast(v).is_finite() || !std::isfinite(m_inv_mass[v])) return false;
	}
	return true;
}

} // namespace boil::soft

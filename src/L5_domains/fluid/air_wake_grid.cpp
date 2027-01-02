// Boil Physics Engine — Layer 5D Standalone 3D Air Wake Grid (CPU & Metal 4 FP16)
// SPDX-License-Identifier: MIT

#include "L5_domains/fluid/air_wake_grid.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace boil::fluid {
namespace {

// Must stay bit-for-bit identical to BoilAirParams in shaders/boil_air_metal4.metal.
struct alignas(16) BoilAirParams {
	uint32_t nx, ny, nz, jacobi_iter;
	float dt, inv_dx, vorticity_eps, damping;
	float viscosity, max_speed, time_sec, gust_strength;
	float ambient_vx, ambient_vy, ambient_vz, gust_freq;
};
static_assert(sizeof(BoilAirParams) == 64u && alignof(BoilAirParams) == 16u, "BoilAirParams ABI mismatch");

constexpr uint64_t kMaxWakeCells = 256ull * 256ull * 256ull;
constexpr float kMaxDiffusionScale = 0.16f;
constexpr float kSpongeRatePerSec = 3.0f;
constexpr uint32_t kMaxJacobiIters = 128u;
constexpr uint32_t kMaxDispatchBatch = 32u;
constexpr uint64_t kWakeCheckpointHeaderBytes = 3u * sizeof(int64_t) + 3u * sizeof(double) + 4u * sizeof(uint32_t);

[[nodiscard]] inline bool read_wake_header(
	std::span<const uint8_t> in_bytes, matter::SpacePos &out_origin,
	uint32_t &out_nx, uint32_t &out_ny, uint32_t &out_nz, uint32_t &out_buf_flag) noexcept {
	if (in_bytes.size() < kWakeCheckpointHeaderBytes) return false;
	const uint8_t *p = in_bytes.data();
	auto rd = [&p](auto &v) noexcept { std::memcpy(&v, p, sizeof(v)); p += sizeof(v); };
	rd(out_origin.cx); rd(out_origin.cy); rd(out_origin.cz);
	rd(out_origin.lx); rd(out_origin.ly); rd(out_origin.lz);
	rd(out_nx); rd(out_ny); rd(out_nz); rd(out_buf_flag);
	return true;
}

[[nodiscard]] inline uint64_t cell_idx(uint32_t x, uint32_t y, uint32_t z, uint32_t nx, uint32_t ny) noexcept { return (static_cast<uint64_t>(z) * ny + y) * nx + x; }
[[nodiscard]] inline bool is_border(uint32_t x, uint32_t y, uint32_t z, uint32_t nx, uint32_t ny, uint32_t nz) noexcept { return x == 0u || x + 1u == nx || y == 0u || y + 1u == ny || z == 0u || z + 1u == nz; }
[[nodiscard]] inline bool is_border_i(int32_t x, int32_t y, int32_t z, uint32_t nx, uint32_t ny, uint32_t nz) noexcept {
	return x <= 0 || x >= static_cast<int32_t>(nx) - 1 || y <= 0 || y >= static_cast<int32_t>(ny) - 1 || z <= 0 || z >= static_cast<int32_t>(nz) - 1;
}
template <typename Fn>
inline void for_each_cell(uint32_t nx, uint32_t ny, uint32_t nz, Fn &&fn) noexcept {
	for (uint32_t z = 0u; z < nz; ++z)
		for (uint32_t y = 0u; y < ny; ++y)
			for (uint32_t x = 0u; x < nx; ++x) fn(x, y, z, cell_idx(x, y, z, nx, ny));
}
template <typename Fn>
inline void for_each_interior(uint32_t nx, uint32_t ny, uint32_t nz, Fn &&fn) noexcept {
	for (uint32_t z = 1u; z + 1u < nz; ++z)
		for (uint32_t y = 1u; y + 1u < ny; ++y)
			for (uint32_t x = 1u; x + 1u < nx; ++x) fn(x, y, z, cell_idx(x, y, z, nx, ny));
}
[[nodiscard]] inline math::SimdVec3 cell_to_vec3(const AirWakeCell &c) noexcept {
	const float x = static_cast<float>(c.x), y = static_cast<float>(c.y), z = static_cast<float>(c.z);
	return (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) ? math::SimdVec3(x, y, z) : math::SimdVec3::zero();
}
[[nodiscard]] inline AirWakeCell vec3_to_cell(math::SimdVec3 v, float omega_mag) noexcept {
	if (!v.is_finite()) return AirWakeCell{};
	const float w = std::isfinite(omega_mag) ? std::clamp(omega_mag, 0.0f, 60'000.0f) : 0.0f;
	return AirWakeCell{static_cast<_Float16>(v.x()), static_cast<_Float16>(v.y()), static_cast<_Float16>(v.z()), static_cast<_Float16>(w)};
}
[[nodiscard]] inline math::SimdVec3 load_open(const AirWakeCell *f, int32_t x, int32_t y, int32_t z, uint32_t nx, uint32_t ny, uint32_t nz) noexcept {
	return is_border_i(x, y, z, nx, ny, nz) ? math::SimdVec3::zero() : cell_to_vec3(f[cell_idx(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z), nx, ny)]);
}
[[nodiscard]] inline float load_p_open(const float *p, int32_t x, int32_t y, int32_t z, uint32_t nx, uint32_t ny, uint32_t nz) noexcept {
	return is_border_i(x, y, z, nx, ny, nz) ? 0.0f : p[cell_idx(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z), nx, ny)];
}
[[nodiscard]] inline float div_at(const AirWakeCell *f, int32_t x, int32_t y, int32_t z, uint32_t nx, uint32_t ny, uint32_t nz) noexcept {
	return 0.5f * ((load_open(f, x + 1, y, z, nx, ny, nz).x() - load_open(f, x - 1, y, z, nx, ny, nz).x()) +
	               (load_open(f, x, y + 1, z, nx, ny, nz).y() - load_open(f, x, y - 1, z, nx, ny, nz).y()) +
	               (load_open(f, x, y, z + 1, nx, ny, nz).z() - load_open(f, x, y, z - 1, nx, ny, nz).z()));
}
[[nodiscard]] inline math::SimdVec3 sample_trilinear_open(const AirWakeCell *f, float fx, float fy, float fz, uint32_t nx, uint32_t ny, uint32_t nz) noexcept {
	if (fx < -1.0f || fy < -1.0f || fz < -1.0f || fx > static_cast<float>(nx) || fy > static_cast<float>(ny) || fz > static_cast<float>(nz)) return math::SimdVec3::zero();
	const int32_t x0 = static_cast<int32_t>(std::floor(fx)), y0 = static_cast<int32_t>(std::floor(fy)), z0 = static_cast<int32_t>(std::floor(fz));
	const float tx = fx - static_cast<float>(x0), ty = fy - static_cast<float>(y0), tz = fz - static_cast<float>(z0);
	auto lerp = [](math::SimdVec3 a, math::SimdVec3 b, float t) noexcept { return a + (b - a) * t; };
	const math::SimdVec3 y0v = lerp(lerp(load_open(f, x0, y0, z0, nx, ny, nz), load_open(f, x0 + 1, y0, z0, nx, ny, nz), tx),
	                                lerp(load_open(f, x0, y0 + 1, z0, nx, ny, nz), load_open(f, x0 + 1, y0 + 1, z0, nx, ny, nz), tx), ty);
	const math::SimdVec3 y1v = lerp(lerp(load_open(f, x0, y0, z0 + 1, nx, ny, nz), load_open(f, x0 + 1, y0, z0 + 1, nx, ny, nz), tx),
	                                lerp(load_open(f, x0, y0 + 1, z0 + 1, nx, ny, nz), load_open(f, x0 + 1, y0 + 1, z0 + 1, nx, ny, nz), tx), ty);
	return lerp(y0v, y1v, tz);
}
[[nodiscard]] inline math::SimdVec3 compute_curl_open(const AirWakeCell *f, int32_t x, int32_t y, int32_t z, uint32_t nx, uint32_t ny, uint32_t nz, float half_inv_dx) noexcept {
	const math::SimdVec3 xp = load_open(f, x + 1, y, z, nx, ny, nz), xm = load_open(f, x - 1, y, z, nx, ny, nz);
	const math::SimdVec3 yp = load_open(f, x, y + 1, z, nx, ny, nz), ym = load_open(f, x, y - 1, z, nx, ny, nz);
	const math::SimdVec3 zp = load_open(f, x, y, z + 1, nx, ny, nz), zm = load_open(f, x, y, z - 1, nx, ny, nz);
	return math::SimdVec3((yp.z() - ym.z()) - (zp.y() - zm.y()), (zp.x() - zm.x()) - (xp.z() - xm.z()), (xp.y() - xm.y()) - (yp.x() - ym.x())) * half_inv_dx;
}
[[nodiscard]] inline float sponge_damp_factor(uint32_t x, uint32_t y, uint32_t z, uint32_t nx, uint32_t ny, uint32_t nz, float base_damp, float dt) noexcept {
	const uint32_t dist = std::min(std::min(x, (nx - 1u) - x), std::min(std::min(y, (ny - 1u) - y), std::min(z, (nz - 1u) - z)));
	if (dist == 0u) return 0.0f;
	const uint32_t min_dim = std::min(nx, std::min(ny, nz));
	const uint32_t sw = (min_dim > 4u) ? std::min(3u, (min_dim - 2u) / 4u) : 0u;
	if (sw == 0u || dist > sw) return base_damp;
	const float sigma = static_cast<float>(sw + 1u - dist) / static_cast<float>(sw + 1u);
	return base_damp * std::exp(-kSpongeRatePerSec * sigma * sigma * std::max(dt, 0.0f));
}
[[nodiscard]] inline math::SimdVec3 clamp_vel(math::SimdVec3 v, float max_s, float max_s_sq) noexcept {
	const float sq = v.length_sq();
	return !std::isfinite(sq) ? math::SimdVec3::zero() : (sq > max_s_sq ? v * (max_s / std::sqrt(sq)) : v);
}
[[nodiscard]] inline bool validate_desc(const AirWakeGridDesc &d) noexcept {
	if (!d.origin.is_finite() || !std::isfinite(d.cell_size) || d.cell_size <= 0.0f || !std::isfinite(d.vorticity_confinement) ||
	    !std::isfinite(d.wake_damping) || !std::isfinite(d.wake_viscosity) || !std::isfinite(d.wake_max_speed)) return false;
	if (!d.enabled || (d.nx == 0u && d.ny == 0u && d.nz == 0u)) return true;
	return d.nx >= 3u && d.ny >= 3u && d.nz >= 3u && d.nz <= kMaxWakeCells / (static_cast<uint64_t>(d.nx) * d.ny);
}
template <typename Fn>
inline bool for_each_impulse_cell(const matter::SpacePos &pos, const matter::SpacePos &origin, double cell_sz, double radius_m,
                                  uint32_t nx, uint32_t ny, uint32_t nz, Fn &&fn) noexcept {
	const math::SimdDVec3 rel = pos - origin;
	if (!rel.is_finite() || !std::isfinite(cell_sz) || cell_sz <= 0.0 || !std::isfinite(radius_m)) return false;
	const double r_eff = std::max(radius_m, cell_sz * 1.05);
	const double sx = static_cast<double>(nx) * cell_sz, sy = static_cast<double>(ny) * cell_sz, sz = static_cast<double>(nz) * cell_sz;
	if (!std::isfinite(r_eff) || rel.x() + r_eff < 0.0 || rel.x() - r_eff > sx ||
	    rel.y() + r_eff < 0.0 || rel.y() - r_eff > sy ||
	    rel.z() + r_eff < 0.0 || rel.z() - r_eff > sz) return false;
	const double inv_dx = 1.0 / cell_sz, gx = rel.x() * inv_dx, gy = rel.y() * inv_dx, gz = rel.z() * inv_dx;
	const double r = r_eff * inv_dx, r_sq = r * r;
	if (!std::isfinite(gx) || !std::isfinite(gy) || !std::isfinite(gz) || !std::isfinite(r) || !std::isfinite(r_sq)) return false;
	auto axis_bounds = [](double gc, double rad, uint32_t dim, int32_t &out_lo, int32_t &out_hi) noexcept -> bool {
		if (dim < 3u) return false;
		const double max_i = static_cast<double>(dim - 2u);
		const double lo_d = std::floor(gc - rad), hi_d = std::ceil(gc + rad);
		if (!std::isfinite(lo_d) || !std::isfinite(hi_d) || hi_d < 1.0 || lo_d > max_i) return false;
		out_lo = static_cast<int32_t>(std::clamp(lo_d, 1.0, max_i));
		out_hi = static_cast<int32_t>(std::clamp(hi_d, 1.0, max_i));
		return out_lo <= out_hi;
	};
	int32_t x0 = 0, x1 = 0, y0 = 0, y1 = 0, z0 = 0, z1 = 0;
	if (!axis_bounds(gx, r, nx, x0, x1) || !axis_bounds(gy, r, ny, y0, y1) || !axis_bounds(gz, r, nz, z0, z1)) return false;
	bool hit = false;
	for (int32_t z = z0; z <= z1; ++z)
		for (int32_t y = y0; y <= y1; ++y)
			for (int32_t x = x0; x <= x1; ++x) {
				const double dx = x - gx, dy = y - gy, dz = z - gz, d2 = dx * dx + dy * dy + dz * dz;
				if (d2 >= r_sq) continue;
				const double q = 1.0 - d2 / r_sq;
				fn(cell_idx(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(z), nx, ny), q * q);
				hit = true;
			}
	return hit;
}

} // namespace

AirWakeGrid::~AirWakeGrid() noexcept { shutdown(); }

bool AirWakeGrid::init_gpu(uint64_t count, gpu::MetalRuntime *rt, const char *metallib_path) noexcept {
	if (!rt) return false;
	bool lib_tried = false;
	auto try_pso = [&](const char *name) noexcept -> gpu::PipelineHandle {
		auto p = rt->create_pipeline(name);
		if (!p.ok() && !lib_tried && metallib_path) {
			lib_tried = true;
			if (rt->load_library_from_file(metallib_path).ok()) p = rt->create_pipeline(name);
		}
		return p.ok() ? p.value() : gpu::PipelineHandle{};
	};
	const gpu::PipelineHandle p_adv = try_pso("boil_air3d_vorticity_advect_fp16");
	const gpu::PipelineHandle p_dif = try_pso("boil_air3d_diffuse_fp16");
	const gpu::PipelineHandle p_crl = try_pso("boil_air3d_curl_fp16");
	if (!p_adv.is_valid() || !p_dif.is_valid() || !p_crl.is_valid()) return false;
	const bool proj = m_desc.enable_pressure_projection;
	const gpu::PipelineHandle p_div = proj ? try_pso("boil_air3d_divergence_fp16") : gpu::PipelineHandle{};
	const gpu::PipelineHandle p_jac = proj ? try_pso("boil_air3d_jacobi_pressure_fp16") : gpu::PipelineHandle{};
	const gpu::PipelineHandle p_prj = proj ? try_pso("boil_air3d_project_fp16") : gpu::PipelineHandle{};
	if (proj && (!p_div.is_valid() || !p_jac.is_valid() || !p_prj.is_valid())) return false;

	const uint64_t vb = count * sizeof(AirWakeCell), sb = count * sizeof(_Float16);
	gpu::BufferHandle bufs[5]{};
	void *ptrs[5]{};
	const uint64_t sizes[5] = {vb, vb, sb, sb, sb};
	const uint32_t need = proj ? 5u : 2u;
	for (uint32_t i = 0u; i < need; ++i) {
		auto r = rt->create_shared_buffer(sizes[i]);
		if (r.ok()) { bufs[i] = r.value(); ptrs[i] = rt->buffer_contents(bufs[i]); }
		if (!bufs[i].is_valid() || !ptrs[i]) {
			for (uint32_t j = 0u; j <= i; ++j) if (bufs[j].is_valid()) rt->destroy_buffer(bufs[j]);
			return false;
		}
	}
	m_metal = rt;
	m_pso_advect = p_adv; m_pso_diffuse = p_dif; m_pso_curl = p_crl;
	m_pso_divergence = p_div; m_pso_jacobi = p_jac; m_pso_project = p_prj;
	m_gpu_vel[0] = bufs[0]; m_gpu_vel[1] = bufs[1];
	m_gpu_vel_ptr[0] = static_cast<AirWakeCell *>(ptrs[0]);
	m_gpu_vel_ptr[1] = static_cast<AirWakeCell *>(ptrs[1]);
	m_gpu_div = bufs[2]; m_gpu_p[0] = bufs[3]; m_gpu_p[1] = bufs[4];
	m_gpu_div_ptr = static_cast<_Float16 *>(ptrs[2]);
	m_gpu_p_ptr[0] = static_cast<_Float16 *>(ptrs[3]);
	m_gpu_p_ptr[1] = static_cast<_Float16 *>(ptrs[4]);
	m_gpu_ready = true;
	clear_storage();
	return true;
}

Result<void> AirWakeGrid::init(const AirWakeGridDesc &desc, gpu::MetalRuntime *metal_runtime, const char *metallib_path) noexcept {
	if (!validate_desc(desc)) return ErrorCode::InvalidArgument;
	shutdown();
	m_desc = desc;
	m_desc.jacobi_iterations = std::clamp(m_desc.jacobi_iterations, 1u, kMaxJacobiIters);
	if (!desc.enabled || desc.nx == 0u || desc.ny == 0u || desc.nz == 0u) {
		m_desc.nx = m_desc.ny = m_desc.nz = 0u;
		return Result<void>::success();
	}
	const uint64_t count = static_cast<uint64_t>(desc.nx) * desc.ny * desc.nz;
	if (!init_gpu(count, metal_runtime, metallib_path)) {
		const std::size_t n = static_cast<std::size_t>(count);
		const ErrorCode errs[4] = {
			m_cpu_vel[0].try_resize(n, AirWakeCell{}), m_cpu_vel[1].try_resize(n, AirWakeCell{}),
			desc.enable_pressure_projection ? m_cpu_div.try_resize(n, 0.0f) : ErrorCode::Ok,
			desc.enable_pressure_projection ? m_cpu_p.try_resize(n, 0.0f) : ErrorCode::Ok};
		for (ErrorCode e : errs) if (e != ErrorCode::Ok) { shutdown(); return e; }
	}
	m_active_nx = desc.nx; m_active_ny = desc.ny; m_active_nz = desc.nz;
	m_has_storage = m_active = true;
	return Result<void>::success();
}

void AirWakeGrid::shutdown() noexcept {
	if (m_metal) {
		for (uint32_t i = 0u; i < 2u; ++i) {
			if (m_gpu_vel[i].is_valid()) { m_metal->destroy_buffer(m_gpu_vel[i]); m_gpu_vel[i] = {}; }
			if (m_gpu_p[i].is_valid()) { m_metal->destroy_buffer(m_gpu_p[i]); m_gpu_p[i] = {}; }
			m_gpu_vel_ptr[i] = nullptr; m_gpu_p_ptr[i] = nullptr;
		}
		if (m_gpu_div.is_valid()) { m_metal->destroy_buffer(m_gpu_div); m_gpu_div = {}; }
		m_gpu_div_ptr = nullptr; m_metal = nullptr;
	}
	m_pso_diffuse = m_pso_advect = m_pso_divergence = m_pso_jacobi = m_pso_project = m_pso_curl = {};
	m_cpu_vel[0].release(); m_cpu_vel[1].release(); m_cpu_div.release(); m_cpu_p.release();
	m_active = m_has_storage = m_gpu_ready = m_last_step_used_gpu = m_has_projection_div = false;
	m_active_buf = m_active_nx = m_active_ny = m_active_nz = 0u;
	m_desc.nx = m_desc.ny = m_desc.nz = 0u;
}

void AirWakeGrid::set_tuning(float vorticity_confinement, float wake_damping, float wake_viscosity, float wake_max_speed) noexcept {
	if (std::isfinite(vorticity_confinement)) m_desc.vorticity_confinement = vorticity_confinement;
	if (std::isfinite(wake_damping)) m_desc.wake_damping = wake_damping;
	if (std::isfinite(wake_viscosity)) m_desc.wake_viscosity = wake_viscosity;
	if (std::isfinite(wake_max_speed)) m_desc.wake_max_speed = wake_max_speed;
}

const AirWakeCell *AirWakeGrid::active_cells() const noexcept { return m_gpu_ready ? m_gpu_vel_ptr[m_active_buf] : (m_cpu_vel[m_active_buf].empty() ? nullptr : m_cpu_vel[m_active_buf].data()); }
AirWakeCell *AirWakeGrid::active_cells_mut() noexcept { return m_gpu_ready ? m_gpu_vel_ptr[m_active_buf] : (m_cpu_vel[m_active_buf].empty() ? nullptr : m_cpu_vel[m_active_buf].data()); }
AirWakeCell *AirWakeGrid::scratch_cells_mut() noexcept { const uint32_t i = m_active_buf ^ 1u; return m_gpu_ready ? m_gpu_vel_ptr[i] : (m_cpu_vel[i].empty() ? nullptr : m_cpu_vel[i].data()); }
float AirWakeGrid::active_cell_size() const noexcept { return (m_active_nx > 0u) ? (m_desc.cell_size * (static_cast<float>(m_desc.nx) / static_cast<float>(m_active_nx))) : m_desc.cell_size; }

void AirWakeGrid::clear_storage() noexcept {
	const uint64_t count = static_cast<uint64_t>(m_desc.nx) * m_desc.ny * m_desc.nz;
	if (count == 0u) return;
	const std::size_t vb = static_cast<std::size_t>(count * sizeof(AirWakeCell));
	auto zero = [](void *p, std::size_t b) noexcept { if (p) std::memset(p, 0, b); };
	if (m_gpu_ready) {
		const std::size_t sb = static_cast<std::size_t>(count * sizeof(_Float16));
		zero(m_gpu_vel_ptr[0], vb); zero(m_gpu_vel_ptr[1], vb); zero(m_gpu_div_ptr, sb); zero(m_gpu_p_ptr[0], sb); zero(m_gpu_p_ptr[1], sb);
		if (!m_cpu_div.empty()) zero(m_cpu_div.data(), m_cpu_div.size() * sizeof(float));
		if (!m_cpu_p.empty()) zero(m_cpu_p.data(), m_cpu_p.size() * sizeof(float));
	} else {
		const std::size_t sb = static_cast<std::size_t>(count * sizeof(float));
		zero(m_cpu_vel[0].data(), vb); zero(m_cpu_vel[1].data(), vb); zero(m_cpu_div.data(), sb); zero(m_cpu_p.data(), sb);
	}
	m_has_projection_div = false;
}

void AirWakeGrid::wait_gpu_before_write() noexcept {
	if (!m_metal) return;
	(void)m_metal->wait_pending_async_only();
	if (m_gpu_vel[0].is_valid()) m_metal->wait_if_buffer_externally_read(m_gpu_vel[0]);
	if (m_gpu_vel[1].is_valid()) m_metal->wait_if_buffer_externally_read(m_gpu_vel[1]);
	if (m_gpu_div.is_valid()) m_metal->wait_if_buffer_externally_read(m_gpu_div);
	if (m_gpu_p[0].is_valid()) m_metal->wait_if_buffer_externally_read(m_gpu_p[0]);
	if (m_gpu_p[1].is_valid()) m_metal->wait_if_buffer_externally_read(m_gpu_p[1]);
}

void AirWakeGrid::clear() noexcept {
	if (!m_has_storage) return;
	if (m_metal && m_metal->is_deferred_batch_active()) (void)m_metal->flush_deferred_batch();
	wait_gpu_before_write();
	clear_storage();
}

Result<void> AirWakeGrid::reconfigure_projection_preserving_cells(
	bool enable_pressure_projection, uint32_t jacobi_iterations) noexcept {
	const uint32_t clamped = std::clamp(jacobi_iterations, 1u, kMaxJacobiIters);
	m_desc.jacobi_iterations = clamped;
	if (!m_has_storage || !enable_pressure_projection) {
		m_desc.enable_pressure_projection = enable_pressure_projection;
		if (!enable_pressure_projection) m_has_projection_div = false;
		return Result<void>::success();
	}
	const uint64_t count = static_cast<uint64_t>(m_desc.nx) * m_desc.ny * m_desc.nz;
	if (m_gpu_ready && m_metal != nullptr) {
		if (m_metal->is_deferred_batch_active()) (void)m_metal->flush_deferred_batch();
		wait_gpu_before_write();
		auto ensure_pso = [&](gpu::PipelineHandle &h, const char *name) noexcept -> bool {
			if (h.is_valid()) return true;
			auto p = m_metal->create_pipeline(name);
			if (!p.ok()) return false;
			h = p.value();
			return true;
		};
		if (!ensure_pso(m_pso_divergence, "boil_air3d_divergence_fp16") ||
		    !ensure_pso(m_pso_jacobi, "boil_air3d_jacobi_pressure_fp16") ||
		    !ensure_pso(m_pso_project, "boil_air3d_project_fp16")) {
			return ErrorCode::ShaderCompileFailed;
		}
		const uint64_t sb = count * sizeof(_Float16);
		auto ensure_buf = [&](gpu::BufferHandle &bh, _Float16 *&ptr) noexcept -> bool {
			if (bh.is_valid() && ptr != nullptr) return true;
			auto r = m_metal->create_shared_buffer(sb);
			if (!r.ok()) return false;
			void *p = m_metal->buffer_contents(r.value());
			if (!p) { m_metal->destroy_buffer(r.value()); return false; }
			std::memset(p, 0, static_cast<std::size_t>(sb));
			bh = r.value(); ptr = static_cast<_Float16 *>(p);
			return true;
		};
		if (!ensure_buf(m_gpu_div, m_gpu_div_ptr) ||
		    !ensure_buf(m_gpu_p[0], m_gpu_p_ptr[0]) ||
		    !ensure_buf(m_gpu_p[1], m_gpu_p_ptr[1])) {
			return ErrorCode::OutOfMemory;
		}
	} else {
		const std::size_t n = static_cast<std::size_t>(count);
		if (m_cpu_div.size() != n && m_cpu_div.try_resize(n, 0.0f) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
		if (m_cpu_p.size() != n && m_cpu_p.try_resize(n, 0.0f) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	}
	m_desc.enable_pressure_projection = true;
	m_has_projection_div = false;
	return Result<void>::success();
}

void AirWakeGrid::set_origin(const matter::SpacePos &new_origin) noexcept {
	if (!new_origin.is_finite()) return;
	if (!m_active) { m_desc.origin = new_origin; return; }
	const float h = active_cell_size();
	if (h <= 0.0f) return;
	const math::SimdDVec3 d = new_origin - m_desc.origin;
	const double inv_h = 1.0 / static_cast<double>(h), sx = d.x() * inv_h, sy = d.y() * inv_h, sz = d.z() * inv_h;
	if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(sz)) return;
	const uint32_t nx = m_active_nx, ny = m_active_ny, nz = m_active_nz;
	const int64_t sdx = (std::abs(sx) >= nx) ? static_cast<int64_t>(nx) : static_cast<int64_t>(std::llround(sx));
	const int64_t sdy = (std::abs(sy) >= ny) ? static_cast<int64_t>(ny) : static_cast<int64_t>(std::llround(sy));
	const int64_t sdz = (std::abs(sz) >= nz) ? static_cast<int64_t>(nz) : static_cast<int64_t>(std::llround(sz));
	if (sdx == 0 && sdy == 0 && sdz == 0) return;
	if (std::abs(sdx) >= static_cast<int64_t>(nx) || std::abs(sdy) >= static_cast<int64_t>(ny) || std::abs(sdz) >= static_cast<int64_t>(nz)) {
		clear(); m_desc.origin = new_origin; return;
	}
	if (m_metal && m_metal->is_deferred_batch_active()) (void)m_metal->flush_deferred_batch();
	wait_gpu_before_write();
	const AirWakeCell *src = active_cells(); AirWakeCell *dst = scratch_cells_mut();
	if (!src || !dst) return;
	for_each_cell(nx, ny, nz, [&](uint32_t x, uint32_t y, uint32_t z, uint64_t idx) noexcept {
		if (is_border(x, y, z, nx, ny, nz)) { dst[idx] = AirWakeCell{}; return; }
		const int64_t ox = static_cast<int64_t>(x) + sdx, oy = static_cast<int64_t>(y) + sdy, oz = static_cast<int64_t>(z) + sdz;
		dst[idx] = (ox > 0 && ox + 1 < nx && oy > 0 && oy + 1 < ny && oz > 0 && oz + 1 < nz)
			? src[cell_idx(static_cast<uint32_t>(ox), static_cast<uint32_t>(oy), static_cast<uint32_t>(oz), nx, ny)]
			: AirWakeCell{};
	});
	m_active_buf ^= 1u; m_has_projection_div = false;
	m_desc.origin.advance(math::SimdDVec3(static_cast<double>(sdx) * h, static_cast<double>(sdy) * h, static_cast<double>(sdz) * h));
}

math::SimdVec3 AirWakeGrid::sample_active_trilinear(const matter::SpacePos &world_pos) const noexcept {
	if (m_metal != nullptr && m_metal->has_pending_async()) (void)m_metal->wait_pending_async_only();
	const AirWakeCell *field = active_cells();
	const float dx = active_cell_size();
	if (!field || dx <= 0.0f || m_active_nx == 0u || !world_pos.is_finite()) return math::SimdVec3::zero();
	const math::SimdDVec3 rel = world_pos - m_desc.origin;
	const double inv_dx = 1.0 / static_cast<double>(dx), gx = rel.x() * inv_dx, gy = rel.y() * inv_dx, gz = rel.z() * inv_dx;
	if (gx < 0.0 || gy < 0.0 || gz < 0.0 || gx > m_active_nx - 1u || gy > m_active_ny - 1u || gz > m_active_nz - 1u) return math::SimdVec3::zero();
	return sample_trilinear_open(field, static_cast<float>(gx), static_cast<float>(gy), static_cast<float>(gz), m_active_nx, m_active_ny, m_active_nz);
}

void AirWakeGrid::inject_velocity_impulse(const matter::SpacePos &world_pos, math::SimdVec3 delta_velocity, float radius_m) noexcept {
	if (!m_active || !world_pos.is_finite() || !delta_velocity.is_finite() || !std::isfinite(radius_m)) return;
	wait_gpu_before_write();
	AirWakeCell *field = active_cells_mut();
	const double cell_sz = active_cell_size();
	if (!field || cell_sz <= 0.0) return;
	const float max_s = std::max(m_desc.wake_max_speed, 1.0f), max_s_sq = max_s * max_s;
	if (for_each_impulse_cell(world_pos, m_desc.origin, cell_sz, radius_m, m_active_nx, m_active_ny, m_active_nz,
		[&](uint64_t idx, double w) noexcept {
			field[idx] = vec3_to_cell(clamp_vel(cell_to_vec3(field[idx]) + delta_velocity * static_cast<float>(w), max_s, max_s_sq), static_cast<float>(field[idx].w));
		})) m_has_projection_div = false;
}

void AirWakeGrid::inject_momentum_impulse(const matter::SpacePos &world_pos, math::SimdVec3 impulse_newton_s, float rho_kg_m3, float radius_m) noexcept {
	if (!m_active || !world_pos.is_finite() || !impulse_newton_s.is_finite() || !std::isfinite(rho_kg_m3) || rho_kg_m3 <= 0.0f || !std::isfinite(radius_m)) return;
	wait_gpu_before_write();
	AirWakeCell *field = active_cells_mut();
	const double cell_sz = active_cell_size();
	if (!field || cell_sz <= 0.0) return;
	double w_sum = 0.0;
	if (!for_each_impulse_cell(world_pos, m_desc.origin, cell_sz, radius_m, m_active_nx, m_active_ny, m_active_nz, [&](uint64_t, double w) noexcept { w_sum += w; })) return;
	const double denom = static_cast<double>(rho_kg_m3) * (cell_sz * cell_sz * cell_sz) * w_sum;
	if (!std::isfinite(denom) || denom <= 0.0) return;
	const double inv_w = 1.0 / denom, jx = impulse_newton_s.x(), jy = impulse_newton_s.y(), jz = impulse_newton_s.z();
	const float max_s = std::max(m_desc.wake_max_speed, 1.0f), max_s_sq = max_s * max_s;
	for_each_impulse_cell(world_pos, m_desc.origin, cell_sz, radius_m, m_active_nx, m_active_ny, m_active_nz,
		[&](uint64_t idx, double w) noexcept {
			const double s = w * inv_w;
			const math::SimdVec3 dv(static_cast<float>(jx * s), static_cast<float>(jy * s), static_cast<float>(jz * s));
			field[idx] = vec3_to_cell(clamp_vel(cell_to_vec3(field[idx]) + dv, max_s, max_s_sq), static_cast<float>(field[idx].w));
		});
	m_has_projection_div = false;
}

void AirWakeGrid::resample_grid(uint32_t nx, uint32_t ny, uint32_t nz) noexcept {
	if (m_metal && m_metal->is_deferred_batch_active()) (void)m_metal->flush_deferred_batch();
	wait_gpu_before_write();
	const AirWakeCell *src = active_cells(); AirWakeCell *dst = scratch_cells_mut();
	if (!src || !dst || !m_active || m_active_nx == 0u) {
		clear_storage(); m_active_nx = nx; m_active_ny = ny; m_active_nz = nz; m_active = true; return;
	}
	const float sx = static_cast<float>(m_active_nx - 1u) / static_cast<float>(nx - 1u);
	const float sy = static_cast<float>(m_active_ny - 1u) / static_cast<float>(ny - 1u);
	const float sz = static_cast<float>(m_active_nz - 1u) / static_cast<float>(nz - 1u);
	for_each_cell(nx, ny, nz, [&](uint32_t x, uint32_t y, uint32_t z, uint64_t idx) noexcept {
		dst[idx] = is_border(x, y, z, nx, ny, nz) ? AirWakeCell{} : vec3_to_cell(sample_trilinear_open(src, x * sx, y * sy, z * sz, m_active_nx, m_active_ny, m_active_nz), 0.0f);
	});
	m_active_buf ^= 1u; m_active_nx = nx; m_active_ny = ny; m_active_nz = nz; m_active = true; m_has_projection_div = false;
}

void AirWakeGrid::diffuse_cpu(float dt) noexcept {
	const AirWakeCell *src = active_cells(); AirWakeCell *dst = scratch_cells_mut();
	if (!src || !dst) return;
	const uint32_t nx = m_active_nx, ny = m_active_ny, nz = m_active_nz;
	const float inv_dx = 1.0f / std::max(active_cell_size(), 1.0e-5f);
	const float lap_scale = std::clamp(m_desc.wake_viscosity * dt * inv_dx * inv_dx, 0.0f, kMaxDiffusionScale);
	const float max_s = std::max(m_desc.wake_max_speed, 1.0f), max_s_sq = max_s * max_s;
	for_each_cell(nx, ny, nz, [&](uint32_t x, uint32_t y, uint32_t z, uint64_t idx) noexcept {
		if (is_border(x, y, z, nx, ny, nz)) { dst[idx] = AirWakeCell{}; return; }
		const int32_t xi = static_cast<int32_t>(x), yi = static_cast<int32_t>(y), zi = static_cast<int32_t>(z);
		const math::SimdVec3 vc = cell_to_vec3(src[idx]);
		const math::SimdVec3 sum = load_open(src, xi + 1, yi, zi, nx, ny, nz) + load_open(src, xi - 1, yi, zi, nx, ny, nz) +
			load_open(src, xi, yi + 1, zi, nx, ny, nz) + load_open(src, xi, yi - 1, zi, nx, ny, nz) +
			load_open(src, xi, yi, zi + 1, nx, ny, nz) + load_open(src, xi, yi, zi - 1, nx, ny, nz);
		dst[idx] = vec3_to_cell(clamp_vel(vc + (sum - vc * 6.0f) * lap_scale, max_s, max_s_sq), 0.0f);
	});
	m_active_buf ^= 1u;
}

void AirWakeGrid::advect_vorticity_cpu(float dt, math::SimdVec3 ambient_wind) noexcept {
	const AirWakeCell *src = active_cells(); AirWakeCell *dst = scratch_cells_mut();
	if (!src || !dst) return;
	const uint32_t nx = m_active_nx, ny = m_active_ny, nz = m_active_nz;
	const float dx = std::max(active_cell_size(), 1.0e-5f), inv_dx = 1.0f / dx, hinv = 0.5f * inv_dx;
	const float base_damp = std::exp(-std::max(m_desc.wake_damping, 0.0f) * dt), eps = std::max(m_desc.vorticity_confinement, 0.0f);
	const float max_s = std::max(m_desc.wake_max_speed, 1.0f), max_s_sq = max_s * max_s;
	for_each_cell(nx, ny, nz, [&](uint32_t x, uint32_t y, uint32_t z, uint64_t idx) noexcept {
		if (is_border(x, y, z, nx, ny, nz)) { dst[idx] = AirWakeCell{}; return; }
		const int32_t xi = static_cast<int32_t>(x), yi = static_cast<int32_t>(y), zi = static_cast<int32_t>(z);
		const math::SimdVec3 tr = ambient_wind + cell_to_vec3(src[idx]);
		math::SimdVec3 v = sample_trilinear_open(src, x - tr.x() * dt * inv_dx, y - tr.y() * dt * inv_dx, z - tr.z() * dt * inv_dx, nx, ny, nz);
		const math::SimdVec3 omega = compute_curl_open(src, xi, yi, zi, nx, ny, nz, hinv);
		const float om = omega.length();
		if (eps > 0.0f && om > 1.0e-4f) {
			const math::SimdVec3 g(
				compute_curl_open(src, xi + 1, yi, zi, nx, ny, nz, hinv).length() - compute_curl_open(src, xi - 1, yi, zi, nx, ny, nz, hinv).length(),
				compute_curl_open(src, xi, yi + 1, zi, nx, ny, nz, hinv).length() - compute_curl_open(src, xi, yi - 1, zi, nx, ny, nz, hinv).length(),
				compute_curl_open(src, xi, yi, zi + 1, nx, ny, nz, hinv).length() - compute_curl_open(src, xi, yi, zi - 1, nx, ny, nz, hinv).length());
			if (const float gl = g.length(); gl > 1.0e-5f) v += math::SimdVec3::cross(g / gl, omega) * (eps * dx * dt);
		}
		dst[idx] = vec3_to_cell(clamp_vel(v * sponge_damp_factor(x, y, z, nx, ny, nz, base_damp, dt), max_s, max_s_sq), om);
	});
	m_active_buf ^= 1u;
}

void AirWakeGrid::project_cpu() noexcept {
	const AirWakeCell *src = active_cells(); AirWakeCell *dst = scratch_cells_mut();
	if (!src || !dst) return;
	const uint32_t nx = m_active_nx, ny = m_active_ny, nz = m_active_nz;
	const std::size_t n = static_cast<std::size_t>(static_cast<uint64_t>(nx) * ny * nz);
	if ((m_cpu_div.size() < n && m_cpu_div.try_resize(n, 0.0f) != ErrorCode::Ok) ||
	    (m_cpu_p.size() < n && m_cpu_p.try_resize(n, 0.0f) != ErrorCode::Ok)) {
		m_has_projection_div = false;
		return;
	}
	float *div = m_cpu_div.data(), *p = m_cpu_p.data();
	std::memset(p, 0, n * sizeof(float));
	for_each_cell(nx, ny, nz, [&](uint32_t x, uint32_t y, uint32_t z, uint64_t idx) noexcept {
		div[idx] = is_border(x, y, z, nx, ny, nz) ? 0.0f : div_at(src, static_cast<int32_t>(x), static_cast<int32_t>(y), static_cast<int32_t>(z), nx, ny, nz);
	});
	// 2h-consistent Poisson solve matching central-difference div/grad; RBGS color ((x>>1)+(y>>1)+(z>>1))&1 is race-free.
	const uint32_t iters = std::clamp(m_desc.jacobi_iterations, 1u, kMaxJacobiIters);
	for (uint32_t it = 0u; it < iters; ++it)
		for (uint32_t col = 0u; col < 2u; ++col)
			for_each_interior(nx, ny, nz, [&](uint32_t x, uint32_t y, uint32_t z, uint64_t idx) noexcept {
				if ((((x >> 1u) + (y >> 1u) + (z >> 1u)) & 1u) != col) return;
				const int32_t xi = static_cast<int32_t>(x), yi = static_cast<int32_t>(y), zi = static_cast<int32_t>(z);
				const float ps = load_p_open(p, xi + 2, yi, zi, nx, ny, nz) + load_p_open(p, xi - 2, yi, zi, nx, ny, nz) +
					load_p_open(p, xi, yi + 2, zi, nx, ny, nz) + load_p_open(p, xi, yi - 2, zi, nx, ny, nz) +
					load_p_open(p, xi, yi, zi + 2, nx, ny, nz) + load_p_open(p, xi, yi, zi - 2, nx, ny, nz);
				p[idx] = (ps - 4.0f * div[idx]) * (1.0f / 6.0f);
			});
	const float max_s = std::max(m_desc.wake_max_speed, 1.0f), max_s_sq = max_s * max_s;
	for_each_cell(nx, ny, nz, [&](uint32_t x, uint32_t y, uint32_t z, uint64_t idx) noexcept {
		if (is_border(x, y, z, nx, ny, nz)) { dst[idx] = AirWakeCell{}; return; }
		const int32_t xi = static_cast<int32_t>(x), yi = static_cast<int32_t>(y), zi = static_cast<int32_t>(z);
		const math::SimdVec3 gp(load_p_open(p, xi + 1, yi, zi, nx, ny, nz) - load_p_open(p, xi - 1, yi, zi, nx, ny, nz),
			load_p_open(p, xi, yi + 1, zi, nx, ny, nz) - load_p_open(p, xi, yi - 1, zi, nx, ny, nz),
			load_p_open(p, xi, yi, zi + 1, nx, ny, nz) - load_p_open(p, xi, yi, zi - 1, nx, ny, nz));
		dst[idx] = vec3_to_cell(clamp_vel(cell_to_vec3(src[idx]) - gp * 0.5f, max_s, max_s_sq), 0.0f);
	});
	m_active_buf ^= 1u; m_has_projection_div = true;
}

void AirWakeGrid::refresh_curl_cpu() noexcept {
	const AirWakeCell *src = active_cells(); AirWakeCell *dst = scratch_cells_mut();
	if (!src || !dst) return;
	const uint32_t nx = m_active_nx, ny = m_active_ny, nz = m_active_nz;
	const float hinv = 0.5f / std::max(active_cell_size(), 1.0e-5f);
	for_each_cell(nx, ny, nz, [&](uint32_t x, uint32_t y, uint32_t z, uint64_t idx) noexcept {
		dst[idx] = is_border(x, y, z, nx, ny, nz) ? AirWakeCell{}
			: vec3_to_cell(cell_to_vec3(src[idx]), compute_curl_open(src, static_cast<int32_t>(x), static_cast<int32_t>(y), static_cast<int32_t>(z), nx, ny, nz, hinv).length());
	});
	m_active_buf ^= 1u;
}

Result<void> AirWakeGrid::step_gpu(float dt, math::SimdVec3 ambient_wind, double *out_gpu_ms) noexcept {
	const BoilAirParams params{m_active_nx, m_active_ny, m_active_nz, 1u, dt, 1.0f / std::max(active_cell_size(), 1.0e-5f),
		std::max(m_desc.vorticity_confinement, 0.0f), std::max(m_desc.wake_damping, 0.0f), std::max(m_desc.wake_viscosity, 0.0f),
		std::max(m_desc.wake_max_speed, 1.0f), 0.0f, 0.0f, ambient_wind.x(), ambient_wind.y(), ambient_wind.z(), 0.0f};
	BoilAirParams p0 = params; p0.jacobi_iter = 0u;
	gpu::BufferBinding bs[kMaxDispatchBatch][3]{}; gpu::DispatchDesc batch[kMaxDispatchBatch]{};
	uint32_t n = 0u, vc = m_active_buf; double total_ms = 0.0;
	auto flush = [&]() noexcept -> Result<void> {
		if (n == 0u) return Result<void>::success();
		double cm = 0.0; const Result<void> r = m_metal->dispatch_batch_sync(batch, n, out_gpu_ms ? &cm : nullptr);
		total_ms += cm; n = 0u; return r;
	};
	auto push = [&](gpu::PipelineHandle pso, uint32_t nb, const gpu::BufferBinding *b, const BoilAirParams *p, uint32_t pi) noexcept -> Result<void> {
		if (n == kMaxDispatchBatch) { if (auto r = flush(); !r.ok()) return r; }
		for (uint32_t i = 0u; i < nb; ++i) bs[n][i] = b[i];
		batch[n] = gpu::DispatchDesc{pso, m_active_nx, m_active_ny, m_active_nz, 8u, 8u, 4u, bs[n], nb, p, sizeof(BoilAirParams), pi, true};
		++n; return Result<void>::success();
	};
	auto push_vel = [&](gpu::PipelineHandle pso) noexcept -> Result<void> {
		const gpu::BufferBinding b[2] = {{0u, m_gpu_vel[vc], 0u}, {1u, m_gpu_vel[vc ^ 1u], 0u}};
		const Result<void> r = push(pso, 2u, b, &params, 2u);
		if (r.ok()) vc ^= 1u;
		return r;
	};
	if (m_desc.wake_viscosity > 0.0f) { if (auto r = push_vel(m_pso_diffuse); !r.ok()) return r; }
	if (auto r = push_vel(m_pso_advect); !r.ok()) return r;
	if (m_desc.enable_pressure_projection) {
		const gpu::BufferBinding bd[2] = {{0u, m_gpu_vel[vc], 0u}, {1u, m_gpu_div, 0u}};
		if (auto r = push(m_pso_divergence, 2u, bd, &params, 2u); !r.ok()) return r;
		uint32_t pc = 0u;
		const uint32_t iters = std::clamp(m_desc.jacobi_iterations, 1u, kMaxJacobiIters);
		for (uint32_t it = 0u; it < iters; ++it) {
			const gpu::BufferBinding bj[3] = {{0u, m_gpu_p[pc], 0u}, {1u, m_gpu_div, 0u}, {2u, m_gpu_p[pc ^ 1u], 0u}};
			if (auto r = push(m_pso_jacobi, 3u, bj, (it == 0u) ? &p0 : &params, 3u); !r.ok()) return r;
			pc ^= 1u;
		}
		const gpu::BufferBinding bp[3] = {{0u, m_gpu_vel[vc], 0u}, {1u, m_gpu_p[pc], 0u}, {2u, m_gpu_vel[vc ^ 1u], 0u}};
		if (auto r = push(m_pso_project, 3u, bp, &params, 3u); !r.ok()) return r;
		vc ^= 1u;
	}
	if (auto r = push_vel(m_pso_curl); !r.ok()) return r;
	const Result<void> res = flush();
	if (res.ok()) { m_active_buf = vc; m_has_projection_div = m_desc.enable_pressure_projection; if (out_gpu_ms) *out_gpu_ms = total_ms; }
	return res;
}

Result<void> AirWakeGrid::step(double dt, math::SimdVec3 ambient_wind, const substrate::AdaptiveBudget &budget, double *out_gpu_ms) noexcept {
	if (!std::isfinite(dt) || dt < 0.0 || !ambient_wind.is_finite()) return ErrorCode::InvalidArgument;
	if (out_gpu_ms) *out_gpu_ms = 0.0;
	m_last_step_used_gpu = false;
	if (!m_has_storage) return Result<void>::success();
	if (budget.fluid_grid_max_dim < 3u) { m_active = m_has_projection_div = false; m_active_nx = m_active_ny = m_active_nz = 0u; return Result<void>::success(); }
	if (dt == 0.0) return Result<void>::success();
	const uint32_t max_dim = std::max(m_desc.nx, std::max(m_desc.ny, m_desc.nz));
	uint32_t ex = m_desc.nx, ey = m_desc.ny, ez = m_desc.nz;
	if (budget.fluid_grid_max_dim < max_dim) {
		const double sc = static_cast<double>(budget.fluid_grid_max_dim) / static_cast<double>(max_dim);
		ex = std::max(3u, std::min(m_desc.nx, static_cast<uint32_t>(std::round(m_desc.nx * sc))));
		ey = std::max(3u, std::min(m_desc.ny, static_cast<uint32_t>(std::round(m_desc.ny * sc))));
		ez = std::max(3u, std::min(m_desc.nz, static_cast<uint32_t>(std::round(m_desc.nz * sc))));
	}
	if (!m_active || ex != m_active_nx || ey != m_active_ny || ez != m_active_nz) resample_grid(ex, ey, ez);
	const float dt_f = static_cast<float>(dt);
	if (m_gpu_ready && budget.allow_gpu_offload) {
		if (const Result<void> res = step_gpu(dt_f, ambient_wind, out_gpu_ms); res.ok()) { m_last_step_used_gpu = true; return res; }
	}
	if (m_gpu_ready || m_metal != nullptr) {
		if (m_metal != nullptr && m_metal->is_deferred_batch_active()) (void)m_metal->flush_deferred_batch();
		wait_gpu_before_write();
	}
	if (m_desc.wake_viscosity > 0.0f) diffuse_cpu(dt_f);
	advect_vorticity_cpu(dt_f, ambient_wind);
	if (m_desc.enable_pressure_projection) project_cpu();
	refresh_curl_cpu();
	return Result<void>::success();
}

float AirWakeGrid::compute_live_divergence_rms() const noexcept {
	if (m_metal != nullptr && m_metal->has_pending_async()) (void)m_metal->wait_pending_async_only();
	const AirWakeCell *field = active_cells();
	if (!m_active || !field) return 0.0f;
	double sum_sq = 0.0; uint64_t count = 0u;
	for_each_interior(m_active_nx, m_active_ny, m_active_nz, [&](uint32_t x, uint32_t y, uint32_t z, uint64_t) noexcept {
		const double d = static_cast<double>(div_at(field, static_cast<int32_t>(x), static_cast<int32_t>(y), static_cast<int32_t>(z), m_active_nx, m_active_ny, m_active_nz));
		sum_sq += d * d; ++count;
	});
	return (count > 0u) ? static_cast<float>(std::sqrt(sum_sq / static_cast<double>(count))) : 0.0f;
}

float AirWakeGrid::compute_cached_pre_div_rms() const noexcept {
	const bool use_gpu_div = m_gpu_ready && m_last_step_used_gpu && m_gpu_div_ptr != nullptr;
	double sum_sq = 0.0; uint64_t count = 0u;
	for_each_interior(m_active_nx, m_active_ny, m_active_nz, [&](uint32_t, uint32_t, uint32_t, uint64_t idx) noexcept {
		const double d = use_gpu_div ? static_cast<double>(m_gpu_div_ptr[idx]) : static_cast<double>(m_cpu_div[static_cast<std::size_t>(idx)]);
		sum_sq += d * d; ++count;
	});
	return (count > 0u) ? static_cast<float>(std::sqrt(sum_sq / static_cast<double>(count))) : 0.0f;
}

void AirWakeGrid::measure_divergence(float &out_pre_rms, float &out_post_rms) const noexcept {
	if (m_metal != nullptr && m_metal->has_pending_async()) (void)m_metal->wait_pending_async_only();
	const float post_rms = compute_live_divergence_rms();
	out_post_rms = post_rms;
	const uint64_t need = static_cast<uint64_t>(m_active_nx) * m_active_ny * m_active_nz;
	const bool has_gpu_div = m_gpu_ready && m_last_step_used_gpu && m_gpu_div_ptr != nullptr;
	const bool has_cpu_div = !has_gpu_div && m_cpu_div.size() >= need && need > 0u;
	out_pre_rms = (m_active && m_has_projection_div && (has_gpu_div || has_cpu_div))
		? compute_cached_pre_div_rms() : post_rms;
}

WakeGridStats AirWakeGrid::stats() const noexcept {
	if (m_metal != nullptr && m_metal->has_pending_async()) (void)m_metal->wait_pending_async_only();
	WakeGridStats s{};
	const AirWakeCell *field = m_active ? active_cells() : nullptr;
	s.cell_count = field ? (static_cast<uint64_t>(m_active_nx) * m_active_ny * m_active_nz) : 0u;
	float max_sq = 0.0f;
	for (uint64_t i = 0u; i < s.cell_count; ++i) {
		const float vx = static_cast<float>(field[i].x), vy = static_cast<float>(field[i].y), vz = static_cast<float>(field[i].z), wm = static_cast<float>(field[i].w);
		if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz) || !std::isfinite(wm)) { ++s.nonfinite_count; continue; }
		max_sq = std::max(max_sq, vx * vx + vy * vy + vz * vz);
		s.max_vorticity = std::max(s.max_vorticity, wm);
	}
	s.max_speed = std::sqrt(max_sq);
	return s;
}

uint64_t AirWakeGrid::checkpoint_byte_size() const noexcept {
	if (!m_has_storage || !m_active || m_active_nx == 0u || m_active_ny == 0u || m_active_nz == 0u) return 0u;
	const uint64_t cells = static_cast<uint64_t>(m_active_nx) * m_active_ny * m_active_nz;
	return kWakeCheckpointHeaderBytes + cells * sizeof(AirWakeCell);
}

bool AirWakeGrid::export_checkpoint(std::span<uint8_t> out_bytes) const noexcept {
	const uint64_t need = checkpoint_byte_size();
	if (need == 0u) return true;
	if (out_bytes.size() < need) return false;
	if (m_metal != nullptr && m_metal->has_pending_async()) (void)m_metal->wait_pending_async_only();
	const AirWakeCell *src = active_cells();
	if (src == nullptr) return false;
	uint8_t *p = out_bytes.data();
	auto wr = [&p](const auto &v) noexcept { std::memcpy(p, &v, sizeof(v)); p += sizeof(v); };
	wr(m_desc.origin.cx); wr(m_desc.origin.cy); wr(m_desc.origin.cz);
	wr(m_desc.origin.lx); wr(m_desc.origin.ly); wr(m_desc.origin.lz);
	const uint32_t buf_flag = 0u;
	wr(m_active_nx); wr(m_active_ny); wr(m_active_nz); wr(buf_flag);
	const std::size_t cell_bytes = static_cast<std::size_t>(need - kWakeCheckpointHeaderBytes);
	std::memcpy(p, src, cell_bytes);
	return true;
}

ErrorCode AirWakeGrid::validate_checkpoint(std::span<const uint8_t> in_bytes) const noexcept {
	if (!m_has_storage) return ErrorCode::InvalidState;
	matter::SpacePos origin{};
	uint32_t nx = 0u, ny = 0u, nz = 0u, buf_flag = 0u;
	if (!read_wake_header(in_bytes, origin, nx, ny, nz, buf_flag)) return ErrorCode::InvalidArgument;
	if (!origin.is_finite() || buf_flag > 1u || nx < 3u || ny < 3u || nz < 3u) return ErrorCode::InvalidArgument;
	if (nx > m_desc.nx || ny > m_desc.ny || nz > m_desc.nz) return ErrorCode::InvalidState;
	const uint64_t cells = static_cast<uint64_t>(nx) * ny * nz;
	const uint64_t expected = kWakeCheckpointHeaderBytes + cells * sizeof(AirWakeCell);
	if (in_bytes.size() != expected) return ErrorCode::InvalidArgument;
	const std::size_t half_count = static_cast<std::size_t>(cells) * 4u;
	const uint8_t *p = in_bytes.data() + kWakeCheckpointHeaderBytes;
	for (std::size_t i = 0u; i < half_count; ++i) {
		uint16_t bits = 0u;
		std::memcpy(&bits, p + i * sizeof(uint16_t), sizeof(bits));
		if ((bits & 0x7C00u) == 0x7C00u) return ErrorCode::InvalidArgument;
	}
	return ErrorCode::Ok;
}

ErrorCode AirWakeGrid::import_checkpoint(std::span<const uint8_t> in_bytes) noexcept {
	if (const ErrorCode err = validate_checkpoint(in_bytes); err != ErrorCode::Ok) return err;
	if (active_cells_mut() == nullptr) return ErrorCode::InvalidState;
	matter::SpacePos origin{};
	uint32_t nx = 0u, ny = 0u, nz = 0u, buf_flag = 0u;
	(void)read_wake_header(in_bytes, origin, nx, ny, nz, buf_flag);
	if (m_metal != nullptr && m_metal->is_deferred_batch_active()) (void)m_metal->flush_deferred_batch();
	wait_gpu_before_write();
	clear_storage();
	const std::size_t cell_bytes = static_cast<std::size_t>(static_cast<uint64_t>(nx) * ny * nz * sizeof(AirWakeCell));
	std::memcpy(active_cells_mut(), in_bytes.data() + kWakeCheckpointHeaderBytes, cell_bytes);
	m_desc.origin = origin;
	m_active_nx = nx; m_active_ny = ny; m_active_nz = nz;
	m_active = true;
	m_last_step_used_gpu = false;
	m_has_projection_div = false;
	return ErrorCode::Ok;
}

} // namespace boil::fluid

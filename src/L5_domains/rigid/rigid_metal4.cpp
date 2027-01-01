// Boil Physics Engine — Layer 5A Native Metal 4 GPU Massive Rigid-Body Batch Solver
// SPDX-License-Identifier: MIT

#include "L5_domains/rigid/rigid_metal4.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <new>
#include <sstream>
#include <string>

namespace boil::rigid {

namespace {

inline constexpr uint32_t kEmptyCell = 0xFFFFFFFFu;
inline constexpr uint32_t kMinAutoHashTableSize = 4096u;

struct alignas(16) BoilRigidBatchParams {
	uint32_t body_count = 0u, table_size = 0u, block_count = 0u, mode = 0u;
	float dt = 0.0f, gravity = -9.80665f, floor_y = 0.0f, cell_size = 0.75f;
	float bound_xz = 24.0f, restitution = 0.15f, friction = 0.4f, max_corr = 0.25f;
	float relax = 0.85f, damping = 0.05f, inv_cell_size = 1.0f / 0.75f, _pad2 = 0.0f;
};
static_assert(sizeof(BoilRigidBatchParams) == 64u && alignof(BoilRigidBatchParams) == 16u);

[[nodiscard]] bool is_valid_table_size(uint32_t n) noexcept {
	return n >= MetalRigidBatchSolver::kGroupSize && n <= MetalRigidBatchSolver::kMaxHashTableSize && std::has_single_bit(n);
}

[[nodiscard]] uint32_t resolve_table_size(uint32_t requested, uint32_t max_bodies) noexcept {
	if (requested != 0u) { return requested; }
	const uint64_t doubled = std::max<uint64_t>(1u, max_bodies) * 2ull;
	const uint64_t clamped = std::min<uint64_t>(doubled, MetalRigidBatchSolver::kMaxHashTableSize);
	return static_cast<uint32_t>(std::clamp<uint64_t>(std::bit_ceil(clamped), kMinAutoHashTableSize, MetalRigidBatchSolver::kMaxHashTableSize));
}

[[nodiscard]] uint32_t round_up_group(uint32_t n) noexcept {
	constexpr uint32_t g = MetalRigidBatchSolver::kGroupSize;
	return ((n + g - 1u) / g) * g;
}

[[nodiscard]] bool read_file_text(const char *path, std::string &out_text) noexcept {
	if (path == nullptr || path[0] == '\0') { return false; }
	std::ifstream file(path);
	if (!file.is_open()) { return false; }
	std::ostringstream ss;
	ss << file.rdbuf();
	out_text = ss.str();
	return !out_text.empty();
}

[[nodiscard]] uint32_t hash_cell_cpu(int32_t cx, int32_t cy, int32_t cz, uint32_t mask) noexcept {
	return ((static_cast<uint32_t>(cx) * 73856093u)
		^ (static_cast<uint32_t>(cy) * 19349663u)
		^ (static_cast<uint32_t>(cz) * 83492791u)) & mask;
}

void apply_bounds_cpu(BoilVec4f &p, BoilVec4f &v, const BoilRigidBatchParams &params) noexcept {
	const float r = std::max(p.w, 1e-4f);
	const float min_y = params.floor_y + r;
	if (p.y < min_y) {
		p.y = min_y;
		if (v.y < 0.0f) { v.y = (std::fabs(v.y) > 0.5f) ? (-v.y * params.restitution) : 0.0f; }
		const float damp_xz = std::clamp(1.0f - params.friction * 0.25f, 0.0f, 1.0f);
		v.x *= damp_xz;
		v.z *= damp_xz;
	}
	const float lim = std::max(r, params.bound_xz - r);
	if (p.x < -lim) { p.x = -lim; if (v.x < 0.0f) { v.x = -v.x * params.restitution; } }
	else if (p.x > lim) { p.x = lim; if (v.x > 0.0f) { v.x = -v.x * params.restitution; } }
	if (p.z < -lim) { p.z = -lim; if (v.z < 0.0f) { v.z = -v.z * params.restitution; } }
	else if (p.z > lim) { p.z = lim; if (v.z > 0.0f) { v.z = -v.z * params.restitution; } }
}

void sanitize_cpu(BoilVec4f &p, BoilVec4f &v, float floor_y) noexcept {
	const float r = std::max(p.w, 1e-4f);
	if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)
		|| !std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
		p = BoilVec4f{0.0f, floor_y + r, 0.0f, r};
		v = BoilVec4f{0.0f, 0.0f, 0.0f, v.w};
		return;
	}
	p.w = r;
}

[[nodiscard]] BoilRigidBatchParams make_params(
	uint32_t count, uint32_t block_count, float dt, float gravity, float floor_y,
	uint32_t substeps, const RigidBatchConfig &cfg) noexcept
{
	return BoilRigidBatchParams{
		count, cfg.hash_table_size, block_count, 0u,
		dt / static_cast<float>(substeps), gravity, floor_y, cfg.cell_size,
		cfg.bound_xz, cfg.restitution, cfg.friction, cfg.max_corr,
		cfg.relax, cfg.damping, 1.0f / std::max(cfg.cell_size, 1e-4f), 0.0f,
	};
}

} // namespace

MetalRigidBatchSolver::~MetalRigidBatchSolver() noexcept { release(); }

MetalRigidBatchSolver::MetalRigidBatchSolver(MetalRigidBatchSolver &&other) noexcept
	: m_runtime(other.m_runtime), m_config(other.m_config), m_initialized(other.m_initialized),
	  m_using_gpu(other.m_using_gpu), m_front_index(other.m_front_index), m_block_count(other.m_block_count),
	  m_pos_radius(other.m_pos_radius), m_vel_invmass(other.m_vel_invmass),
	  m_pos_sorted{other.m_pos_sorted[0], other.m_pos_sorted[1]},
	  m_vel_sorted{other.m_vel_sorted[0], other.m_vel_sorted[1]},
	  m_grid_cell(other.m_grid_cell), m_cell_slot(other.m_cell_slot), m_cell_key(other.m_cell_key),
	  m_cell_count(other.m_cell_count), m_cell_range(other.m_cell_range), m_block_sums(other.m_block_sums),
	  m_sorted_bodies(other.m_sorted_bodies), m_max_radius_bits(other.m_max_radius_bits),
	  m_contact_counts(other.m_contact_counts),
	  m_pso_clear(other.m_pso_clear), m_pso_integrate_hash(other.m_pso_integrate_hash),
	  m_pso_scan_local(other.m_pso_scan_local), m_pso_scan_blocks(other.m_pso_scan_blocks),
	  m_pso_scan_add(other.m_pso_scan_add), m_pso_scatter(other.m_pso_scatter),
	  m_pso_sort_buckets(other.m_pso_sort_buckets),
	  m_pso_count_contacts(other.m_pso_count_contacts), m_pso_jacobi(other.m_pso_jacobi),
	  m_pso_unsort(other.m_pso_unsort),
	  m_dispatch_scratch(std::move(other.m_dispatch_scratch)),
	  m_binding_scratch(std::move(other.m_binding_scratch)),
	  m_cpu_pos{std::move(other.m_cpu_pos[0]), std::move(other.m_cpu_pos[1])},
	  m_cpu_vel{std::move(other.m_cpu_vel[0]), std::move(other.m_cpu_vel[1])},
	  m_cpu_cell(std::move(other.m_cpu_cell)), m_cpu_cell_coord(std::move(other.m_cpu_cell_coord)),
	  m_cpu_slot(std::move(other.m_cpu_slot)),
	  m_cpu_count(std::move(other.m_cpu_count)), m_cpu_start(std::move(other.m_cpu_start)),
	  m_cpu_end(std::move(other.m_cpu_end)), m_cpu_sorted(std::move(other.m_cpu_sorted)),
	  m_cpu_contact_count(std::move(other.m_cpu_contact_count))
{
	other.m_runtime = nullptr;
	other.m_initialized = false;
	other.m_using_gpu = false;
	other.m_pos_radius = other.m_vel_invmass = {};
	other.m_pos_sorted[0] = other.m_pos_sorted[1] = {};
	other.m_vel_sorted[0] = other.m_vel_sorted[1] = {};
	other.m_grid_cell = other.m_cell_slot = other.m_cell_key = other.m_cell_count = {};
	other.m_cell_range = other.m_block_sums = other.m_sorted_bodies = other.m_max_radius_bits = other.m_contact_counts = {};
}

MetalRigidBatchSolver &MetalRigidBatchSolver::operator=(MetalRigidBatchSolver &&other) noexcept {
	if (this != &other) {
		release();
		::new (static_cast<void *>(this)) MetalRigidBatchSolver(std::move(other));
	}
	return *this;
}

void MetalRigidBatchSolver::release() noexcept {
	if (m_runtime != nullptr) {
		gpu::BufferHandle *handles[] = {
			&m_pos_radius, &m_vel_invmass,
			&m_pos_sorted[0], &m_pos_sorted[1], &m_vel_sorted[0], &m_vel_sorted[1],
			&m_grid_cell, &m_cell_slot, &m_cell_key, &m_cell_count, &m_cell_range,
			&m_block_sums, &m_sorted_bodies, &m_max_radius_bits, &m_contact_counts,
		};
		for (gpu::BufferHandle *h : handles) {
			if (h->is_valid()) { m_runtime->destroy_buffer(*h); *h = {}; }
		}
	}
	m_runtime = nullptr;
	m_initialized = false;
	m_using_gpu = false;
	m_front_index = 0u;
	m_block_count = 0u;
	m_pso_clear = m_pso_integrate_hash = m_pso_scan_local = m_pso_scan_blocks = {};
	m_pso_scan_add = m_pso_scatter = m_pso_sort_buckets = m_pso_count_contacts = m_pso_jacobi = m_pso_unsort = {};
	m_dispatch_scratch.clear();
	m_binding_scratch.clear();
	m_cpu_pos[0].clear(); m_cpu_pos[1].clear();
	m_cpu_vel[0].clear(); m_cpu_vel[1].clear();
	m_cpu_cell.clear(); m_cpu_cell_coord.clear(); m_cpu_slot.clear(); m_cpu_count.clear();
	m_cpu_start.clear(); m_cpu_end.clear(); m_cpu_sorted.clear(); m_cpu_contact_count.clear();
}

Result<void> MetalRigidBatchSolver::init_gpu_pipelines() noexcept {
	if (m_config.metallib_path != nullptr && m_config.metallib_path[0] != '\0') {
		if (const auto r = m_runtime->load_library_from_file(m_config.metallib_path); !r) { return r; }
	} else {
		std::string src;
		const char *path = (m_config.msl_source_path != nullptr && m_config.msl_source_path[0] != '\0')
			? m_config.msl_source_path : "shaders/boil_rigid_batch.metal";
		if (!read_file_text(path, src)) { return ErrorCode::NotFound; }
		if (const auto r = m_runtime->load_library_from_source(src.c_str()); !r) { return r; }
	}

	struct Entry { const char *name; gpu::PipelineHandle *dst; };
	const Entry entries[] = {
		{"boil_rigid_clear_grid", &m_pso_clear},
		{"boil_rigid_integrate_and_hash", &m_pso_integrate_hash},
		{"boil_rigid_scan_local", &m_pso_scan_local},
		{"boil_rigid_scan_blocks", &m_pso_scan_blocks},
		{"boil_rigid_scan_add", &m_pso_scan_add},
		{"boil_rigid_scatter", &m_pso_scatter},
		{"boil_rigid_sort_buckets", &m_pso_sort_buckets},
		{"boil_rigid_count_contacts", &m_pso_count_contacts},
		{"boil_rigid_jacobi_collide", &m_pso_jacobi},
		{"boil_rigid_unsort", &m_pso_unsort},
	};
	for (const Entry &e : entries) {
		const auto res = m_runtime->create_pipeline(e.name);
		if (!res) { return res.error(); }
		*e.dst = res.value();
	}
	return Result<void>::success();
}

Result<void> MetalRigidBatchSolver::init(gpu::MetalRuntime *runtime, const RigidBatchConfig &config) noexcept {
	release();
	const uint32_t table_size = resolve_table_size(config.hash_table_size, config.max_bodies);
	if (config.max_bodies == 0u || !is_valid_table_size(table_size) || config.cell_size <= 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	m_config = config;
	m_config.hash_table_size = table_size;
	m_block_count = (table_size + kScanBlockSize - 1u) / kScanBlockSize;
	m_runtime = runtime;

	if (m_runtime == nullptr) {
		m_cpu_pos[0].assign(m_config.max_bodies, BoilVec4f{0.0f, 0.0f, 0.0f, 0.25f});
		m_cpu_pos[1].assign(m_config.max_bodies, BoilVec4f{0.0f, 0.0f, 0.0f, 0.25f});
		m_cpu_vel[0].assign(m_config.max_bodies, BoilVec4f{0.0f, 0.0f, 0.0f, 1.0f});
		m_cpu_vel[1].assign(m_config.max_bodies, BoilVec4f{0.0f, 0.0f, 0.0f, 1.0f});
		m_cpu_cell.assign(m_config.max_bodies, 0u);
		m_cpu_cell_coord.assign(m_config.max_bodies, CpuCellCoord{});
		m_cpu_slot.assign(m_config.max_bodies, 0u);
		m_cpu_sorted.assign(m_config.max_bodies, 0u);
		m_cpu_contact_count.assign(m_config.max_bodies, 0u);
		m_cpu_count.assign(m_config.hash_table_size, 0u);
		m_cpu_start.assign(m_config.hash_table_size, kEmptyCell);
		m_cpu_end.assign(m_config.hash_table_size, 0u);
		m_initialized = true;
		return Result<void>::success();
	}

	if (m_runtime->device_info().max_threads_per_threadgroup < kGroupSize) { return ErrorCode::UnsupportedOperation; }
	if (const auto r = init_gpu_pipelines(); !r) { release(); return r; }

	const uint64_t bv = static_cast<uint64_t>(m_config.max_bodies) * sizeof(BoilVec4f);
	const uint64_t bu = static_cast<uint64_t>(m_config.max_bodies) * sizeof(uint32_t);
	const uint64_t bc = static_cast<uint64_t>(m_config.max_bodies) * sizeof(int32_t) * 4ull;
	const uint64_t tu = static_cast<uint64_t>(m_config.hash_table_size) * sizeof(uint32_t);
	const uint64_t tr = static_cast<uint64_t>(m_config.hash_table_size) * sizeof(uint32_t) * 2ull;
	const uint64_t ku = std::max<uint64_t>(16u, static_cast<uint64_t>(m_block_count) * sizeof(uint32_t));

	struct BufSpec { uint64_t bytes; gpu::BufferHandle *dst; };
	const BufSpec specs[] = {
		{bv, &m_pos_radius}, {bv, &m_vel_invmass},
		{bv, &m_pos_sorted[0]}, {bv, &m_pos_sorted[1]},
		{bv, &m_vel_sorted[0]}, {bv, &m_vel_sorted[1]},
		{bu, &m_grid_cell}, {bu, &m_cell_slot}, {bc, &m_cell_key}, {bu, &m_sorted_bodies}, {bu, &m_contact_counts},
		{tu, &m_cell_count}, {tr, &m_cell_range},
		{ku, &m_block_sums}, {16u, &m_max_radius_bits},
	};
	for (const BufSpec &s : specs) {
		const auto res = m_runtime->create_shared_buffer(s.bytes);
		if (!res) { release(); return res.error(); }
		*s.dst = res.value();
	}
	m_initialized = true;
	m_using_gpu = true;
	return Result<void>::success();
}

Result<void> MetalRigidBatchSolver::upload_bodies(
	std::span<const BoilVec4f> pos_radius, std::span<const BoilVec4f> vel_invmass) noexcept
{
	if (!m_initialized) { return ErrorCode::InvalidState; }
	if (pos_radius.size() != vel_invmass.size() || pos_radius.size() > m_config.max_bodies) {
		return ErrorCode::InvalidArgument;
	}
	if (!pos_radius.empty()) {
		std::memcpy(positions().data(), pos_radius.data(), pos_radius.size() * sizeof(BoilVec4f));
		std::memcpy(velocities().data(), vel_invmass.data(), vel_invmass.size() * sizeof(BoilVec4f));
	}
	return Result<void>::success();
}

Result<void> MetalRigidBatchSolver::step_gpu(
	uint32_t count, float dt, float gravity, float floor_y, uint32_t substeps, double *out_gpu_ms) noexcept
{
	if (!m_initialized) { return ErrorCode::InvalidState; }
	if (out_gpu_ms != nullptr) { *out_gpu_ms = 0.0; }
	if (count == 0u || substeps == 0u) { return Result<void>::success(); }
	if (count > m_config.max_bodies || dt <= 0.0f) { return ErrorCode::InvalidArgument; }
	if (!m_using_gpu) { return step_cpu_fallback(count, dt, gravity, floor_y, substeps, out_gpu_ms); }

	const uint32_t jacobi_iters = m_config.jacobi_iters;
	const uint32_t pos_passes = (jacobi_iters >= 2u) ? 2u : (jacobi_iters > 0u ? 1u : 0u);
	BoilRigidBatchParams params_vel = make_params(count, m_block_count, dt, gravity, floor_y, substeps, m_config);
	params_vel.mode = 0u;
	BoilRigidBatchParams params_pos = params_vel;
	params_pos.mode = 1u;
	BoilRigidBatchParams params_rehash = params_vel;
	params_rehash.dt = 0.0f; params_rehash.gravity = 0.0f; params_rehash.damping = 0.0f;

	const size_t max_dispatches = static_cast<size_t>(substeps) * (jacobi_iters == 0u ? 2u : (20u + jacobi_iters));
	const size_t max_bindings = static_cast<size_t>(substeps) * (jacobi_iters == 0u ? 8u : (104u + jacobi_iters * 9u));
	m_dispatch_scratch.clear();
	m_binding_scratch.clear();
	m_dispatch_scratch.reserve(max_dispatches);
	m_binding_scratch.reserve(max_bindings);
	std::vector<size_t> binding_offsets;
	binding_offsets.reserve(max_dispatches);

	const uint32_t table_vec_grid = round_up_group(m_config.hash_table_size / kScanElemsPerThread);
	const uint32_t table_grid = round_up_group(m_config.hash_table_size);
	const uint32_t body_grid = round_up_group(count);

	auto add_pass = [&](gpu::PipelineHandle pso, uint32_t grid, const BoilRigidBatchParams *p, std::initializer_list<gpu::BufferBinding> list) {
		binding_offsets.push_back(m_binding_scratch.size());
		for (const auto &b : list) { m_binding_scratch.push_back(b); }
		const uint32_t nb = static_cast<uint32_t>(list.size());
		m_dispatch_scratch.push_back({
			pso, grid, 1u, 1u, kGroupSize, 1u, 1u,
			nullptr, nb, p, sizeof(*p), nb,
		});
	};

	auto emit_hash_and_count = [&](const BoilRigidBatchParams *hash_params) {
		add_pass(m_pso_clear, table_vec_grid, hash_params, {{0u, m_cell_count, 0u}, {1u, m_max_radius_bits, 0u}});
		add_pass(m_pso_integrate_hash, body_grid, hash_params, {
			{0u, m_pos_radius, 0u}, {1u, m_vel_invmass, 0u},
			{2u, m_grid_cell, 0u}, {3u, m_cell_slot, 0u},
			{4u, m_cell_count, 0u}, {5u, m_max_radius_bits, 0u},
		});
		add_pass(m_pso_scan_local, table_vec_grid, hash_params, {
			{0u, m_cell_count, 0u}, {1u, m_cell_range, 0u}, {2u, m_block_sums, 0u},
		});
		add_pass(m_pso_scan_blocks, kGroupSize, hash_params, {{0u, m_block_sums, 0u}});
		add_pass(m_pso_scan_add, table_vec_grid, hash_params, {{0u, m_cell_range, 0u}, {1u, m_block_sums, 0u}});
		add_pass(m_pso_scatter, body_grid, hash_params, {
			{0u, m_pos_radius, 0u}, {1u, m_vel_invmass, 0u},
			{2u, m_grid_cell, 0u}, {3u, m_cell_slot, 0u}, {4u, m_cell_range, 0u},
			{5u, m_pos_sorted[0], 0u}, {6u, m_vel_sorted[0], 0u},
			{7u, m_cell_key, 0u}, {8u, m_sorted_bodies, 0u},
		});
		add_pass(m_pso_sort_buckets, table_grid, hash_params, {
			{0u, m_cell_range, 0u}, {1u, m_pos_sorted[0], 0u}, {2u, m_vel_sorted[0], 0u},
			{3u, m_cell_key, 0u}, {4u, m_sorted_bodies, 0u},
		});
		add_pass(m_pso_count_contacts, body_grid, hash_params, {
			{0u, m_pos_sorted[0], 0u}, {1u, m_vel_sorted[0], 0u},
			{2u, m_cell_range, 0u}, {3u, m_cell_key, 0u},
			{4u, m_max_radius_bits, 0u}, {5u, m_contact_counts, 0u},
		});
	};

	for (uint32_t s = 0u; s < substeps; ++s) {
		if (jacobi_iters == 0u) {
			add_pass(m_pso_clear, table_vec_grid, &params_vel, {{0u, m_cell_count, 0u}, {1u, m_max_radius_bits, 0u}});
			add_pass(m_pso_integrate_hash, body_grid, &params_vel, {
				{0u, m_pos_radius, 0u}, {1u, m_vel_invmass, 0u},
				{2u, m_grid_cell, 0u}, {3u, m_cell_slot, 0u},
				{4u, m_cell_count, 0u}, {5u, m_max_radius_bits, 0u},
			});
			continue;
		}
		emit_hash_and_count(&params_vel);
		// Run all velocity Jacobi iterations against immutable hashed pos_sorted[0] so pair sets and
		// contact counts remain 100% symmetric (ΔP == 0, KE_after <= KE_before).
		uint32_t vfront = 0u;
		for (uint32_t it = 0u; it < jacobi_iters; ++it) {
			const uint32_t vback = vfront ^ 1u;
			add_pass(m_pso_jacobi, body_grid, &params_vel, {
				{0u, m_pos_sorted[0], 0u}, {1u, m_vel_sorted[vfront], 0u},
				{2u, m_pos_sorted[1], 0u}, {3u, m_vel_sorted[vback], 0u},
				{4u, m_cell_range, 0u}, {5u, m_cell_key, 0u},
				{6u, m_max_radius_bits, 0u}, {7u, m_contact_counts, 0u}, {8u, m_sorted_bodies, 0u},
			});
			vfront = vback;
		}
		const uint32_t vpos_out = vfront ^ 1u;
		add_pass(m_pso_jacobi, body_grid, &params_pos, {
			{0u, m_pos_sorted[0], 0u}, {1u, m_vel_sorted[vfront], 0u},
			{2u, m_pos_sorted[1], 0u}, {3u, m_vel_sorted[vpos_out], 0u},
			{4u, m_cell_range, 0u}, {5u, m_cell_key, 0u},
			{6u, m_max_radius_bits, 0u}, {7u, m_contact_counts, 0u}, {8u, m_sorted_bodies, 0u},
		});
		add_pass(m_pso_unsort, body_grid, &params_pos, {
			{0u, m_pos_sorted[1], 0u}, {1u, m_vel_sorted[vpos_out], 0u},
			{2u, m_sorted_bodies, 0u}, {3u, m_pos_radius, 0u}, {4u, m_vel_invmass, 0u},
		});
		for (uint32_t pp = 1u; pp < pos_passes; ++pp) {
			emit_hash_and_count(&params_rehash);
			add_pass(m_pso_jacobi, body_grid, &params_pos, {
				{0u, m_pos_sorted[0], 0u}, {1u, m_vel_sorted[0], 0u},
				{2u, m_pos_sorted[1], 0u}, {3u, m_vel_sorted[1], 0u},
				{4u, m_cell_range, 0u}, {5u, m_cell_key, 0u},
				{6u, m_max_radius_bits, 0u}, {7u, m_contact_counts, 0u}, {8u, m_sorted_bodies, 0u},
			});
			add_pass(m_pso_unsort, body_grid, &params_pos, {
				{0u, m_pos_sorted[1], 0u}, {1u, m_vel_sorted[1], 0u},
				{2u, m_sorted_bodies, 0u}, {3u, m_pos_radius, 0u}, {4u, m_vel_invmass, 0u},
			});
		}
	}

	// Resolve binding pointers after building all passes so reallocation can never dangle buffers.
	for (size_t i = 0u; i < m_dispatch_scratch.size(); ++i) {
		m_dispatch_scratch[i].buffers = m_binding_scratch.data() + binding_offsets[i];
	}

	return m_runtime->dispatch_batch_sync(
		m_dispatch_scratch.data(), static_cast<uint32_t>(m_dispatch_scratch.size()), out_gpu_ms);
}

Result<void> MetalRigidBatchSolver::step_cpu_fallback(
	uint32_t count, float dt, float gravity, float floor_y, uint32_t substeps, double *out_ms) noexcept
{
	const auto t0 = std::chrono::steady_clock::now();
	const uint32_t mask = m_config.hash_table_size - 1u;
	const BoilRigidBatchParams params = make_params(count, m_block_count, dt, gravity, floor_y, substeps, m_config);
	const float inv_cell = params.inv_cell_size;

	const uint32_t pos_passes = (m_config.jacobi_iters >= 2u) ? 2u : (m_config.jacobi_iters > 0u ? 1u : 0u);

	auto build_cpu_grid = [&](const std::vector<BoilVec4f> &pos, const std::vector<BoilVec4f> &vel) -> float {
		std::fill(m_cpu_count.begin(), m_cpu_count.end(), 0u);
		std::fill(m_cpu_start.begin(), m_cpu_start.end(), kEmptyCell);
		std::fill(m_cpu_end.begin(), m_cpu_end.end(), 0u);
		float max_r = 0.0f;
		for (uint32_t i = 0u; i < count; ++i) {
			max_r = std::max(max_r, pos[i].w);
			const int32_t cx = static_cast<int32_t>(std::floor(pos[i].x * inv_cell));
			const int32_t cy = static_cast<int32_t>(std::floor(pos[i].y * inv_cell));
			const int32_t cz = static_cast<int32_t>(std::floor(pos[i].z * inv_cell));
			const uint32_t h = hash_cell_cpu(cx, cy, cz, mask);
			m_cpu_cell[i] = h;
			m_cpu_cell_coord[i] = CpuCellCoord{cx, cy, cz};
			m_cpu_slot[i] = m_cpu_count[h]++;
		}
		uint32_t prefix = 0u;
		for (uint32_t h = 0u; h < m_config.hash_table_size; ++h) {
			if (m_cpu_count[h] > 0u) { m_cpu_start[h] = prefix; m_cpu_end[h] = prefix + m_cpu_count[h]; prefix += m_cpu_count[h]; }
		}
		for (uint32_t i = 0u; i < count; ++i) { m_cpu_sorted[m_cpu_start[m_cpu_cell[i]] + m_cpu_slot[i]] = i; }
		for (uint32_t i = 0u; i < count; ++i) {
			const BoilVec4f &pi = pos[i], &vi = vel[i];
			if (vi.w <= 0.0f) { m_cpu_contact_count[i] = 0u; continue; }
			const float reach = std::max(pi.w, 1e-4f) + max_r + 1e-4f;
			const int32_t x0 = static_cast<int32_t>(std::floor((pi.x - reach) * inv_cell));
			const int32_t y0 = static_cast<int32_t>(std::floor((pi.y - reach) * inv_cell));
			const int32_t z0 = static_cast<int32_t>(std::floor((pi.z - reach) * inv_cell));
			const int32_t x1 = static_cast<int32_t>(std::floor((pi.x + reach) * inv_cell));
			const int32_t y1 = static_cast<int32_t>(std::floor((pi.y + reach) * inv_cell));
			const int32_t z1 = static_cast<int32_t>(std::floor((pi.z + reach) * inv_cell));
			uint32_t hits = 0u;
			for (int32_t cz_i = z0; cz_i <= z1; ++cz_i) {
				for (int32_t cy_i = y0; cy_i <= y1; ++cy_i) {
					for (int32_t cx_i = x0; cx_i <= x1; ++cx_i) {
						const uint32_t h = hash_cell_cpu(cx_i, cy_i, cz_i, mask);
						if (m_cpu_start[h] == kEmptyCell) { continue; }
						for (uint32_t k = m_cpu_start[h]; k < m_cpu_end[h]; ++k) {
							const uint32_t j = m_cpu_sorted[k];
							const CpuCellCoord cc = m_cpu_cell_coord[j];
							if (j == i || cc.x != cx_i || cc.y != cy_i || cc.z != cz_i || vi.w + vel[j].w <= 0.0f) { continue; }
							const BoilVec4f &pj = pos[j];
							const float rx = pi.x - pj.x, ry = pi.y - pj.y, rz = pi.z - pj.z;
							const float min_d = std::max(pi.w, 1e-4f) + std::max(pj.w, 1e-4f);
							if (rx * rx + ry * ry + rz * rz < min_d * min_d) { ++hits; }
						}
					}
				}
			}
			m_cpu_contact_count[i] = hits;
		}
		return max_r;
	};

	for (uint32_t s = 0u; s < substeps; ++s) {
		auto &pos = m_cpu_pos[m_front_index];
		auto &vel = m_cpu_vel[m_front_index];
		for (uint32_t i = 0u; i < count; ++i) {
			if (vel[i].w > 0.0f) {
				vel[i].y += params.gravity * params.dt;
				const float d = std::max(0.0f, 1.0f - params.damping * params.dt);
				vel[i].x *= d; vel[i].y *= d; vel[i].z *= d;
				pos[i].x += vel[i].x * params.dt; pos[i].y += vel[i].y * params.dt; pos[i].z += vel[i].z * params.dt;
				apply_bounds_cpu(pos[i], vel[i], params);
			}
			sanitize_cpu(pos[i], vel[i], floor_y);
		}
		if (m_config.jacobi_iters == 0u) { continue; }

		const uint32_t pfront0 = m_front_index;
		float max_r = build_cpu_grid(m_cpu_pos[pfront0], m_cpu_vel[pfront0]);
		uint32_t vfront = m_front_index;
		for (uint32_t it = 0u; it < m_config.jacobi_iters; ++it) {
			const uint32_t vback = vfront ^ 1u;
			const auto &pin = m_cpu_pos[pfront0];
			const auto &vin = m_cpu_vel[vfront];
			auto &vout = m_cpu_vel[vback];
			for (uint32_t i = 0u; i < count; ++i) {
				const BoilVec4f &pi = pin[i];
				BoilVec4f vi = vin[i];
				const uint32_t my_count = m_cpu_contact_count[i];
				if (vi.w > 0.0f && my_count > 0u) {
					const float reach = std::max(pi.w, 1e-4f) + max_r + 1e-4f;
					const int32_t x0 = static_cast<int32_t>(std::floor((pi.x - reach) * inv_cell));
					const int32_t y0 = static_cast<int32_t>(std::floor((pi.y - reach) * inv_cell));
					const int32_t z0 = static_cast<int32_t>(std::floor((pi.z - reach) * inv_cell));
					const int32_t x1 = static_cast<int32_t>(std::floor((pi.x + reach) * inv_cell));
					const int32_t y1 = static_cast<int32_t>(std::floor((pi.y + reach) * inv_cell));
					const int32_t z1 = static_cast<int32_t>(std::floor((pi.z + reach) * inv_cell));
					float dvx = 0.0f, dvy = 0.0f, dvz = 0.0f;
					for (int32_t cz_i = z0; cz_i <= z1; ++cz_i) {
						for (int32_t cy_i = y0; cy_i <= y1; ++cy_i) {
							for (int32_t cx_i = x0; cx_i <= x1; ++cx_i) {
								const uint32_t h = hash_cell_cpu(cx_i, cy_i, cz_i, mask);
								if (m_cpu_start[h] == kEmptyCell) { continue; }
								for (uint32_t k = m_cpu_start[h]; k < m_cpu_end[h]; ++k) {
									const uint32_t j = m_cpu_sorted[k];
									const CpuCellCoord cc = m_cpu_cell_coord[j];
									if (j == i || cc.x != cx_i || cc.y != cy_i || cc.z != cz_i) { continue; }
									const BoilVec4f &pj = pin[j], &vj = vin[j];
									const float inv_sum = vi.w + vj.w;
									if (inv_sum <= 0.0f) { continue; }
									const float rx = pi.x - pj.x, ry = pi.y - pj.y, rz = pi.z - pj.z;
									const float min_d = std::max(pi.w, 1e-4f) + std::max(pj.w, 1e-4f);
									const float d2 = rx * rx + ry * ry + rz * rz;
									if (d2 >= min_d * min_d) { continue; }
									const uint32_t pair_deg = std::max(my_count, m_cpu_contact_count[j]);
									const float pair_scale = 1.0f / static_cast<float>(std::max(pair_deg, 1u));
									const float dist = (d2 > 1e-10f) ? std::sqrt(d2) : 0.0f;
									const float nx = (d2 > 1e-10f) ? (rx / dist) : 0.0f;
									const float ny = (d2 > 1e-10f) ? (ry / dist) : ((i < j) ? 1.0f : -1.0f);
									const float nz = (d2 > 1e-10f) ? (rz / dist) : 0.0f;
									const float w = vi.w / inv_sum;
									const float rvx = vi.x - vj.x, rvy = vi.y - vj.y, rvz = vi.z - vj.z;
									const float vn = rvx * nx + rvy * ny + rvz * nz;
									if (vn < 0.0f) {
										const float jn = -(1.0f + ((vn < -0.75f) ? params.restitution : 0.0f)) * vn * w * pair_scale;
										dvx += nx * jn; dvy += ny * jn; dvz += nz * jn;
										const float tx = rvx - nx * vn, ty = rvy - ny * vn, tz = rvz - nz * vn;
										const float tl = std::sqrt(tx * tx + ty * ty + tz * tz);
										if (tl > 1e-6f && params.friction > 0.0f) {
											const float jt = std::min(tl * w * pair_scale, params.friction * jn) / tl;
											dvx -= tx * jt; dvy -= ty * jt; dvz -= tz * jt;
										}
									}
								}
							}
						}
					}
					vi.x += dvx; vi.y += dvy; vi.z += dvz;
				}
				vout[i] = vi;
			}
			vfront = vback;
		}
		uint32_t pfront = pfront0;
		for (uint32_t pp = 0u; pp < pos_passes; ++pp) {
			if (pp > 0u) { max_r = build_cpu_grid(m_cpu_pos[pfront], m_cpu_vel[vfront]); }
			const uint32_t pback = pfront ^ 1u;
			const uint32_t vback = vfront ^ 1u;
			const auto &pin = m_cpu_pos[pfront];
			const auto &vin = m_cpu_vel[vfront];
			auto &pout = m_cpu_pos[pback];
			auto &vout = m_cpu_vel[vback];
			for (uint32_t i = 0u; i < count; ++i) {
				BoilVec4f pi = pin[i], vi = vin[i];
				const uint32_t my_count = m_cpu_contact_count[i];
				if (vi.w > 0.0f && my_count > 0u) {
					const float reach = std::max(pi.w, 1e-4f) + max_r + 1e-4f;
					const int32_t x0 = static_cast<int32_t>(std::floor((pi.x - reach) * inv_cell));
					const int32_t y0 = static_cast<int32_t>(std::floor((pi.y - reach) * inv_cell));
					const int32_t z0 = static_cast<int32_t>(std::floor((pi.z - reach) * inv_cell));
					const int32_t x1 = static_cast<int32_t>(std::floor((pi.x + reach) * inv_cell));
					const int32_t y1 = static_cast<int32_t>(std::floor((pi.y + reach) * inv_cell));
					const int32_t z1 = static_cast<int32_t>(std::floor((pi.z + reach) * inv_cell));
					float cx = 0.0f, cy = 0.0f, cz = 0.0f;
					for (int32_t cz_i = z0; cz_i <= z1; ++cz_i) {
						for (int32_t cy_i = y0; cy_i <= y1; ++cy_i) {
							for (int32_t cx_i = x0; cx_i <= x1; ++cx_i) {
								const uint32_t h = hash_cell_cpu(cx_i, cy_i, cz_i, mask);
								if (m_cpu_start[h] == kEmptyCell) { continue; }
								for (uint32_t k = m_cpu_start[h]; k < m_cpu_end[h]; ++k) {
									const uint32_t j = m_cpu_sorted[k];
									const CpuCellCoord cc = m_cpu_cell_coord[j];
									if (j == i || cc.x != cx_i || cc.y != cy_i || cc.z != cz_i) { continue; }
									const BoilVec4f &pj = pin[j], &vj = vin[j];
									const float inv_sum = vi.w + vj.w;
									if (inv_sum <= 0.0f) { continue; }
									const float rx = pi.x - pj.x, ry = pi.y - pj.y, rz = pi.z - pj.z;
									const float min_d = std::max(pi.w, 1e-4f) + std::max(pj.w, 1e-4f);
									const float d2 = rx * rx + ry * ry + rz * rz;
									if (d2 >= min_d * min_d) { continue; }
									const uint32_t pair_deg = std::max(my_count, m_cpu_contact_count[j]);
									const float pair_scale = 1.0f / static_cast<float>(std::max(pair_deg, 1u));
									const float dist = (d2 > 1e-10f) ? std::sqrt(d2) : 0.0f;
									const float nx = (d2 > 1e-10f) ? (rx / dist) : 0.0f;
									const float ny = (d2 > 1e-10f) ? (ry / dist) : ((i < j) ? 1.0f : -1.0f);
									const float nz = (d2 > 1e-10f) ? (rz / dist) : 0.0f;
									const float pen = (min_d - dist) * (vi.w / inv_sum) * params.relax * pair_scale;
									cx += nx * pen; cy += ny * pen; cz += nz * pen;
								}
							}
						}
					}
					const float cl = std::sqrt(cx * cx + cy * cy + cz * cz);
					if (cl > params.max_corr) { const float sc = params.max_corr / cl; cx *= sc; cy *= sc; cz *= sc; }
					pi.x += cx; pi.y += cy; pi.z += cz;
				}
				apply_bounds_cpu(pi, vi, params);
				sanitize_cpu(pi, vi, floor_y);
				pout[i] = pi; vout[i] = vi;
			}
			pfront = pback; vfront = vback;
		}
		if (vfront != pfront) {
			std::copy_n(m_cpu_vel[vfront].data(), count, m_cpu_vel[pfront].data());
		}
		m_front_index = pfront;
	}
	if (out_ms != nullptr) {
		*out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
	}
	return Result<void>::success();
}

std::span<BoilVec4f> MetalRigidBatchSolver::positions() noexcept {
	if (!m_initialized) { return {}; }
	if (!m_using_gpu) { return m_cpu_pos[m_front_index]; }
	return {static_cast<BoilVec4f *>(m_runtime->buffer_contents(m_pos_radius)), m_config.max_bodies};
}

std::span<const BoilVec4f> MetalRigidBatchSolver::positions() const noexcept {
	if (!m_initialized) { return {}; }
	if (!m_using_gpu) { return m_cpu_pos[m_front_index]; }
	return {static_cast<const BoilVec4f *>(m_runtime->buffer_contents(m_pos_radius)), m_config.max_bodies};
}

std::span<BoilVec4f> MetalRigidBatchSolver::velocities() noexcept {
	if (!m_initialized) { return {}; }
	if (!m_using_gpu) { return m_cpu_vel[m_front_index]; }
	return {static_cast<BoilVec4f *>(m_runtime->buffer_contents(m_vel_invmass)), m_config.max_bodies};
}

std::span<const BoilVec4f> MetalRigidBatchSolver::velocities() const noexcept {
	if (!m_initialized) { return {}; }
	if (!m_using_gpu) { return m_cpu_vel[m_front_index]; }
	return {static_cast<const BoilVec4f *>(m_runtime->buffer_contents(m_vel_invmass)), m_config.max_bodies};
}

const char *MetalRigidBatchSolver::last_error() const noexcept {
	return (m_runtime != nullptr) ? m_runtime->last_error() : "";
}

} // namespace boil::rigid

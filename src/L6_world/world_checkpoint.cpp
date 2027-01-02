// Boil Physics Engine — Layer 6 Deterministic Binary Checkpoint Serializer
// SPDX-License-Identifier: MIT

#include "L6_world/world_impl.hpp"
#include "L6_world/world_checkpoint_ext.hpp"
#include "L6_world/contact_event_lazy.hpp"
#include "L0_core/xxh3.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

namespace boil::world {

namespace {

static_assert(sizeof(float) == 4u && sizeof(double) == 8u);

inline constexpr uint8_t kMagic[4] = {'B', 'C', 'K', '1'};
inline constexpr uint32_t kCheckpointVersionV4 = 4u;
inline constexpr uint32_t kCheckpointVersion = 5u;
inline constexpr uint32_t kHeaderBytes = 64u;
inline constexpr std::size_t kChecksumOffset = 12u;
inline constexpr uint64_t kFnvOffsetBasis = 0xCBF2'9CE4'8422'2325ull;
inline constexpr uint64_t kFnvPrime = 0x0000'0100'0000'01B3ull;

inline constexpr uint64_t kGravityBytes = 3u * sizeof(double) + sizeof(uint8_t) + 2u * sizeof(double);
inline constexpr uint64_t kHandleBytes = 2u * sizeof(uint32_t);
inline constexpr uint64_t kSpacePosBytes = 3u * sizeof(int64_t) + 3u * sizeof(double);
inline constexpr uint64_t kMotorBytes = sizeof(uint8_t) + 5u * sizeof(float);
inline constexpr uint64_t kBodyRecordBytes =
	kHandleBytes + kSpacePosBytes + 4u * sizeof(double) + 6u * sizeof(double) +
	sizeof(uint8_t) + sizeof(float) + sizeof(double) + 7u * sizeof(float) + 3u * sizeof(uint8_t) +
	4u * sizeof(double) + 4u * sizeof(float) + 6u * sizeof(double);
inline constexpr uint64_t kConstraintRecordBytes =
	kHandleBytes + 7u * sizeof(uint8_t) + 13u * sizeof(float) + 17u * sizeof(float) +
	7u * sizeof(float) + 2u * kMotorBytes + 2u * sizeof(uint8_t) + 16u * sizeof(float);
inline constexpr uint64_t kSoftHeaderBytes =
	kHandleBytes + kSpacePosBytes + 3u * sizeof(double) + sizeof(uint8_t) + sizeof(uint32_t);
inline constexpr uint64_t kSoftVertexBytes = 7u * sizeof(float);
inline constexpr uint64_t kTerrainHeaderBytes = kHandleBytes + sizeof(uint64_t) + sizeof(uint32_t);
inline constexpr uint64_t kFrameRecordBytes =
	2u * kHandleBytes + kSpacePosBytes + 4u * (3u * sizeof(double)) + 4u * sizeof(double);
inline constexpr uint64_t kWaterHeaderBytes = kHandleBytes + 2u * sizeof(uint32_t);
inline constexpr uint64_t kManifoldHeaderBytes =
	2u * sizeof(uint32_t) + 2u * sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint8_t) + 6u * sizeof(float);
inline constexpr uint64_t kManifoldPointBytes = 9u * sizeof(float) + sizeof(uint32_t);
inline constexpr double kMinFrameQuatLengthSq = 1.0e-24;

struct CheckpointHeader {
	uint8_t magic[4] = {};
	uint32_t version = 0u, payload_bytes = 0u;
	uint64_t fnv1a_checksum = 0u, step_count = 0u;
	uint32_t body_count = 0u, constraint_count = 0u, soft_count = 0u, terrain_count = 0u, spherical_terrain_count = 0u;
	uint32_t frame_count = 0u, water_count = 0u, manifold_count = 0u, reserved = 0u;
};

[[nodiscard]] bool checked_add_u64(uint64_t a, uint64_t b, uint64_t &out) noexcept {
	if (b > std::numeric_limits<uint64_t>::max() - a) return false;
	out = a + b;
	return true;
}

[[nodiscard]] bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out) noexcept {
	if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
	out = a * b;
	return true;
}

[[nodiscard]] bool water_expected_sizes(
	uint32_t nx, uint32_t nz, uint64_t &out_eta, uint64_t &out_vx, uint64_t &out_vz) noexcept {
	if (nx == 0u || nz == 0u) { out_eta = 0u; out_vx = 0u; out_vz = 0u; return true; }
	return checked_mul_u64(nx, nz, out_eta) &&
	       checked_mul_u64(static_cast<uint64_t>(nx) + 1u, nz, out_vx) &&
	       checked_mul_u64(nx, static_cast<uint64_t>(nz) + 1u, out_vz);
}

[[nodiscard]] uint64_t fnv1a_64(std::span<const uint8_t> data) noexcept {
	uint64_t h = kFnvOffsetBasis;
	for (const uint8_t b : data) { h ^= static_cast<uint64_t>(b); h *= kFnvPrime; }
	return h;
}

[[nodiscard]] bool fin_f(float v) noexcept { return std::isfinite(v); }
[[nodiscard]] bool fin_d(double v) noexcept { return std::isfinite(v); }
[[nodiscard]] bool fin_v3(const math::SimdVec3 &v) noexcept { return fin_f(v.x()) && fin_f(v.y()) && fin_f(v.z()); }
[[nodiscard]] bool fin_qf(const math::SimdQuat &q) noexcept { return fin_f(q.x()) && fin_f(q.y()) && fin_f(q.z()) && fin_f(q.w()); }
[[nodiscard]] bool fin_d3(const math::SimdDVec3 &v) noexcept { return fin_d(v.x()) && fin_d(v.y()) && fin_d(v.z()); }
[[nodiscard]] bool valid_dq(const math::DQuat &q) noexcept {
	return fin_d(q.x()) && fin_d(q.y()) && fin_d(q.z()) && fin_d(q.w()) && q.length_sq() > 0.0;
}
[[nodiscard]] bool fin_pos(const matter::SpacePos &p) noexcept { return fin_d(p.lx) && fin_d(p.ly) && fin_d(p.lz); }
[[nodiscard]] bool valid_motor(const rigid::MotorSettings &m) noexcept {
	return static_cast<uint8_t>(m.mode) <= static_cast<uint8_t>(rigid::MotorMode::Position) &&
	       fin_f(m.target_velocity) && fin_f(m.target_position) &&
	       fin_f(m.kp) && fin_f(m.kd) && fin_f(m.max_force_torque) &&
	       m.kp >= 0.0f && m.kd >= 0.0f && m.max_force_torque >= 0.0f;
}

struct ByteWriter {
	uint8_t *dst = nullptr;
	std::size_t cap = 0u, pos = 0u;
	bool ok = true;

	void put_raw(const void *src, std::size_t n) noexcept {
		if (!ok || n > cap - pos) { ok = false; return; }
		if (n > 0u) std::memcpy(dst + pos, src, n);
		pos += n;
	}
	void put_u8(uint8_t v) noexcept { put_raw(&v, sizeof(v)); }
	void put_u32(uint32_t v) noexcept { put_raw(&v, sizeof(v)); }
	void put_u64(uint64_t v) noexcept { put_raw(&v, sizeof(v)); }
	void put_i64(int64_t v) noexcept { put_raw(&v, sizeof(v)); }
	void put_f32(float v) noexcept { put_raw(&v, sizeof(v)); }
	void put_f64(double v) noexcept { put_raw(&v, sizeof(v)); }
	void put_v3(const math::SimdVec3 &v) noexcept { put_f32(v.x()); put_f32(v.y()); put_f32(v.z()); }
	void put_qf(const math::SimdQuat &q) noexcept { put_f32(q.x()); put_f32(q.y()); put_f32(q.z()); put_f32(q.w()); }
	void put_d3(const math::SimdDVec3 &v) noexcept { put_f64(v.x()); put_f64(v.y()); put_f64(v.z()); }
	void put_dq(const math::DQuat &q) noexcept { put_f64(q.x()); put_f64(q.y()); put_f64(q.z()); put_f64(q.w()); }
	void put_pos(const matter::SpacePos &p) noexcept {
		put_i64(p.cx); put_i64(p.cy); put_i64(p.cz); put_f64(p.lx); put_f64(p.ly); put_f64(p.lz);
	}
	template <typename H> void put_h(H h) noexcept { put_u32(h.index); put_u32(h.generation); }
	void put_motor(const rigid::MotorSettings &m) noexcept {
		put_u8(static_cast<uint8_t>(m.mode)); put_f32(m.target_velocity); put_f32(m.target_position);
		put_f32(m.kp); put_f32(m.kd); put_f32(m.max_force_torque);
	}
};

struct ByteReader {
	const uint8_t *src = nullptr;
	std::size_t size = 0u, pos = 0u;

	[[nodiscard]] bool get_raw(void *dst, std::size_t n) noexcept {
		if (n > size - pos) return false;
		if (n > 0u) std::memcpy(dst, src + pos, n);
		pos += n;
		return true;
	}
	[[nodiscard]] bool get_u8(uint8_t &v) noexcept { return get_raw(&v, sizeof(v)); }
	[[nodiscard]] bool get_u32(uint32_t &v) noexcept { return get_raw(&v, sizeof(v)); }
	[[nodiscard]] bool get_u64(uint64_t &v) noexcept { return get_raw(&v, sizeof(v)); }
	[[nodiscard]] bool get_i64(int64_t &v) noexcept { return get_raw(&v, sizeof(v)); }
	[[nodiscard]] bool get_f32(float &v) noexcept { return get_raw(&v, sizeof(v)); }
	[[nodiscard]] bool get_f64(double &v) noexcept { return get_raw(&v, sizeof(v)); }
	[[nodiscard]] bool get_v3(math::SimdVec3 &v) noexcept {
		float x = 0.0f, y = 0.0f, z = 0.0f;
		if (!get_f32(x) || !get_f32(y) || !get_f32(z)) return false;
		v = math::SimdVec3(x, y, z); return true;
	}
	[[nodiscard]] bool get_qf(math::SimdQuat &q) noexcept {
		float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;
		if (!get_f32(x) || !get_f32(y) || !get_f32(z) || !get_f32(w)) return false;
		q = math::SimdQuat(x, y, z, w); return true;
	}
	[[nodiscard]] bool get_d3(math::SimdDVec3 &v) noexcept {
		double x = 0.0, y = 0.0, z = 0.0;
		if (!get_f64(x) || !get_f64(y) || !get_f64(z)) return false;
		v = math::SimdDVec3(x, y, z); return true;
	}
	[[nodiscard]] bool get_dq(math::DQuat &q) noexcept {
		double x = 0.0, y = 0.0, z = 0.0, w = 1.0;
		if (!get_f64(x) || !get_f64(y) || !get_f64(z) || !get_f64(w)) return false;
		q = math::DQuat(x, y, z, w); return true;
	}
	[[nodiscard]] bool get_pos(matter::SpacePos &p) noexcept {
		return get_i64(p.cx) && get_i64(p.cy) && get_i64(p.cz) && get_f64(p.lx) && get_f64(p.ly) && get_f64(p.lz);
	}
	template <typename H> [[nodiscard]] bool get_h(H &h) noexcept {
		uint32_t idx = 0u, gen = 0u;
		if (!get_u32(idx) || !get_u32(gen)) return false;
		h = H::make(idx, gen); return true;
	}
	[[nodiscard]] bool get_motor(rigid::MotorSettings &m) noexcept {
		uint8_t mode = 0u;
		if (!get_u8(mode) || !get_f32(m.target_velocity) || !get_f32(m.target_position) ||
		    !get_f32(m.kp) || !get_f32(m.kd) || !get_f32(m.max_force_torque)) return false;
		m.mode = static_cast<rigid::MotorMode>(mode); return true;
	}
};

[[nodiscard]] Result<uint64_t> compute_payload_bytes(
	const WorldCore &core, std::span<const spatial::SerializedManifoldEntry> manifolds) noexcept {
	constexpr uint64_t kMaxU32 = std::numeric_limits<uint32_t>::max();
	const auto soft_span = core.soft_bodies.dense_span();
	const auto terrain_span = core.terrains.dense_span();
	const auto sph_span = core.spherical_terrains.dense_span();
	const auto water_span = core.waters.dense_span();
	if (core.bodies.size() > kMaxU32 || core.constraints.size() > kMaxU32 ||
	    soft_span.size() > kMaxU32 || terrain_span.size() > kMaxU32 || sph_span.size() > kMaxU32 ||
	    core.frames.frame_count() > kMaxU32 || water_span.size() > kMaxU32 || manifolds.size() > kMaxU32) {
		return ErrorCode::OutOfCapacity;
	}

	uint64_t total = kGravityBytes, prod = 0u;
	if (!checked_mul_u64(core.bodies.size(), kBodyRecordBytes, prod) || !checked_add_u64(total, prod, total) ||
	    !checked_mul_u64(core.constraints.size(), kConstraintRecordBytes, prod) || !checked_add_u64(total, prod, total) ||
	    !checked_mul_u64(core.frames.frame_count(), kFrameRecordBytes, prod) || !checked_add_u64(total, prod, total)) {
		return ErrorCode::OutOfCapacity;
	}
	for (const soft::SoftBodySim &sb : soft_span) {
		if (!checked_add_u64(total, kSoftHeaderBytes, total) ||
		    !checked_mul_u64(sb.vertex_count(), kSoftVertexBytes, prod) ||
		    !checked_add_u64(total, prod, total)) return ErrorCode::OutOfCapacity;
	}
	for (const TerrainEntry &te : terrain_span) {
		const geom::HeightFieldGrid *hf = core.shapes.heightfield(te.hf_payload);
		if (hf == nullptr || !hf->is_initialized() || hf->heights_data() == nullptr) return ErrorCode::InvalidState;
		if (hf->sample_count() > kMaxU32) return ErrorCode::OutOfCapacity;
		const uint64_t cell_count = static_cast<uint64_t>(hf->width() - 1u) * static_cast<uint64_t>(hf->height() - 1u);
		if (!checked_add_u64(total, kTerrainHeaderBytes, total) ||
		    !checked_mul_u64(hf->sample_count(), sizeof(float), prod) ||
		    !checked_add_u64(total, prod, total) ||
		    !checked_mul_u64(cell_count, sizeof(uint32_t), prod) ||
		    !checked_add_u64(total, prod, total)) return ErrorCode::OutOfCapacity;
	}
	for (const SphericalTerrainEntry &se : sph_span) {
		const geom::SphericalHeightField *st = core.shapes.spherical_terrain(se.payload_index);
		if (st == nullptr || !st->is_initialized() || st->elevations_data() == nullptr) return ErrorCode::InvalidState;
		if (st->sample_count() > kMaxU32) return ErrorCode::OutOfCapacity;
		if (!checked_add_u64(total, kTerrainHeaderBytes, total) ||
		    !checked_mul_u64(st->sample_count(), sizeof(float), prod) ||
		    !checked_add_u64(total, prod, total)) return ErrorCode::OutOfCapacity;
	}
	for (const fluid::WaterSolver &ws : water_span) {
		uint64_t exp_eta = 0u, exp_vx = 0u, exp_vz = 0u;
		if (!water_expected_sizes(ws.shallow_dim_x(), ws.shallow_dim_z(), exp_eta, exp_vx, exp_vz)) {
			return ErrorCode::OutOfCapacity;
		}
		if (ws.shallow_eta().size() != exp_eta || ws.shallow_vx().size() != exp_vx ||
		    ws.shallow_vz().size() != exp_vz) return ErrorCode::InvalidState;
		if (!checked_add_u64(total, kWaterHeaderBytes, total) ||
		    !checked_mul_u64(exp_eta, sizeof(float), prod) || !checked_add_u64(total, prod, total) ||
		    !checked_mul_u64(exp_vx, sizeof(float), prod) || !checked_add_u64(total, prod, total) ||
		    !checked_mul_u64(exp_vz, sizeof(float), prod) || !checked_add_u64(total, prod, total)) {
			return ErrorCode::OutOfCapacity;
		}
	}
	for (const spatial::SerializedManifoldEntry &me : manifolds) {
		if (me.value.point_count > spatial::ContactManifold::kMaxPoints || me.value.persisted > 1u) {
			return ErrorCode::InvalidState;
		}
		if (!checked_add_u64(total, kManifoldHeaderBytes, total) ||
		    !checked_mul_u64(me.value.point_count, kManifoldPointBytes, prod) ||
		    !checked_add_u64(total, prod, total)) return ErrorCode::OutOfCapacity;
	}
	const Result<uint64_t> ext_res = compute_checkpoint_ext_bytes(core);
	if (!ext_res.ok()) return ext_res.error();
	if (!checked_add_u64(total, ext_res.value(), total)) return ErrorCode::OutOfCapacity;
	if (total > kMaxU32 - kHeaderBytes) return ErrorCode::OutOfCapacity;
	return total;
}

void write_header(ByteWriter &w, const CheckpointHeader &h) noexcept {
	w.put_raw(h.magic, sizeof(h.magic));
	w.put_u32(h.version); w.put_u32(h.payload_bytes);
	w.put_u64(h.fnv1a_checksum); w.put_u64(h.step_count);
	w.put_u32(h.body_count); w.put_u32(h.constraint_count); w.put_u32(h.soft_count);
	w.put_u32(h.terrain_count); w.put_u32(h.spherical_terrain_count);
	w.put_u32(h.frame_count); w.put_u32(h.water_count); w.put_u32(h.manifold_count); w.put_u32(h.reserved);
}

[[nodiscard]] bool read_header(ByteReader &r, CheckpointHeader &h) noexcept {
	return r.get_raw(h.magic, sizeof(h.magic)) && r.get_u32(h.version) && r.get_u32(h.payload_bytes) &&
	       r.get_u64(h.fnv1a_checksum) && r.get_u64(h.step_count) && r.get_u32(h.body_count) &&
	       r.get_u32(h.constraint_count) && r.get_u32(h.soft_count) && r.get_u32(h.terrain_count) &&
	       r.get_u32(h.spherical_terrain_count) && r.get_u32(h.frame_count) && r.get_u32(h.water_count) &&
	       r.get_u32(h.manifold_count) && r.get_u32(h.reserved);
}

void write_payload(
	const WorldCore &core, std::span<const spatial::SerializedManifoldEntry> manifolds, ByteWriter &w) noexcept {
	w.put_d3(core.gravity.uniform_gravity());
	w.put_u8(core.enable_relativity ? 1u : 0u);
	w.put_f64(core.speed_of_light);
	w.put_f64(core.air.simulation_time());
	const auto &b = core.bodies;
	for (std::size_t s = 0u, n = b.size(); s < n; ++s) {
		w.put_h(b.handle_at_slot(static_cast<uint32_t>(s)));
		w.put_pos(b.positions()[s]); w.put_dq(b.rotations()[s]);
		w.put_d3(b.linear_velocities()[s]); w.put_d3(b.angular_velocities()[s]);
		w.put_u8(b.active_flags()[s] != 0u ? 1u : 0u);
		w.put_f32(b.sleep_timers()[s]); w.put_f64(b.inv_masses()[s]);
		w.put_v3(b.inv_inertia_diags()[s]); w.put_qf(b.inertia_rots()[s]);
		w.put_u8(b.dof_masks()[s]); w.put_u8(b.can_sleep_flags()[s] != 0u ? 1u : 0u);
		w.put_u8(b.is_sensor_flags()[s] != 0u ? 1u : 0u);
		w.put_d3(b.internal_ang_moms()[s]); w.put_f64(b.proper_times()[s]);
		w.put_f32(b.surface_temps_k()[s]); w.put_f32(b.dynamic_pressures_pa()[s]);
		w.put_f32(b.heat_doses_j_m2()[s]); w.put_f32(b.total_ablated_kg()[s]);
		w.put_d3(b.forces()[s]); w.put_d3(b.torques()[s]);
	}
	for (const rigid::ConstraintEntry &e : core.constraints.dense_span()) {
		w.put_h(e.handle);
		w.put_u8(e.desc.enabled ? 1u : 0u); w.put_u8(e.reaction.broken ? 1u : 0u);
		w.put_u8(e.initialized ? 1u : 0u); w.put_u8(e.has_unwrapped_angle ? 1u : 0u);
		w.put_u8(e.reaction_accumulating ? 1u : 0u); w.put_u8(e.yielded ? 1u : 0u);
		w.put_u8(e.reaction.solved ? 1u : 0u);
		w.put_v3(e.reaction.linear_impulse_vec); w.put_v3(e.reaction.angular_impulse_vec);
		w.put_f32(e.reaction.linear_impulse); w.put_f32(e.reaction.angular_impulse);
		w.put_f32(e.reaction.motor_work_joules); w.put_f32(e.reaction.positive_motor_work_joules);
		w.put_f32(e.reaction.peak_substep_impulse); w.put_f32(e.reaction.overload_fraction);
		w.put_f32(e.reaction.yield_work_joules);
		w.put_v3(e.point.total_lambda); w.put_v3(e.rotation.total_lambda);
		for (uint32_t i = 0u; i < 3u; ++i) w.put_f32(e.linear[i].total_lambda);
		for (uint32_t i = 0u; i < 3u; ++i) w.put_f32(e.angular[i].total_lambda);
		w.put_f32(e.motor_linear.total_lambda); w.put_f32(e.motor_angular.total_lambda);
		w.put_f32(e.secondary_motor_angular.total_lambda); w.put_f32(e.secondary_motor_angular_z.total_lambda);
		w.put_f32(e.dual.total_lambda);
		w.put_f32(e.cached_length); w.put_f32(e.unwrapped_angle); w.put_f32(e.last_dt);
		w.put_f32(e.motor_work_base); w.put_f32(e.pos_motor_work_base);
		w.put_f32(e.substep_motor_work); w.put_f32(e.yield_work_base);
		w.put_motor(e.desc.motor); w.put_motor(e.desc.secondary_motor);
		w.put_u8(e.desc.enable_limits ? 1u : 0u); w.put_u8(e.desc.dof_limited_mask);
		w.put_f32(e.desc.min_limit); w.put_f32(e.desc.max_limit);
		w.put_f32(e.desc.twist_min); w.put_f32(e.desc.twist_max);
		for (uint32_t i = 0u; i < 6u; ++i) w.put_f32(e.desc.dof_min[i]);
		for (uint32_t i = 0u; i < 6u; ++i) w.put_f32(e.desc.dof_max[i]);
	}
	const auto soft_span = core.soft_bodies.dense_span();
	for (std::size_t i = 0u; i < soft_span.size(); ++i) {
		const soft::SoftBodySim &sb = soft_span[i];
		const uint32_t vc = sb.vertex_count();
		w.put_h(core.soft_bodies.handle_at(i));
		w.put_pos(sb.origin()); w.put_d3(sb.origin_velocity());
		w.put_u8(sb.is_sleeping() ? 1u : 0u); w.put_u32(vc);
		const auto px = sb.pos_x(), py = sb.pos_y(), pz = sb.pos_z();
		const auto vx = sb.vel_x(), vy = sb.vel_y(), vz = sb.vel_z(), im = sb.inv_masses();
		for (uint32_t v = 0u; v < vc; ++v) {
			w.put_f32(px[v]); w.put_f32(py[v]); w.put_f32(pz[v]);
			w.put_f32(vx[v]); w.put_f32(vy[v]); w.put_f32(vz[v]); w.put_f32(im[v]);
		}
	}
	const auto terrain_span = core.terrains.dense_span();
	for (std::size_t i = 0u; i < terrain_span.size(); ++i) {
		const geom::HeightFieldGrid *hf = core.shapes.heightfield(terrain_span[i].hf_payload);
		const uint32_t sc = static_cast<uint32_t>(hf->sample_count());
		w.put_h(core.terrains.handle_at(i)); w.put_u64(hf->revision()); w.put_u32(sc);
		w.put_raw(hf->heights_data(), static_cast<std::size_t>(sc) * sizeof(float));
		const uint32_t cw = hf->width() - 1u, ch = hf->height() - 1u;
		for (uint32_t gy = 0u; gy < ch; ++gy) {
			for (uint32_t gx = 0u; gx < cw; ++gx) w.put_u32(hf->material_at(gx, gy));
		}
	}
	const auto sph_span = core.spherical_terrains.dense_span();
	for (std::size_t i = 0u; i < sph_span.size(); ++i) {
		const geom::SphericalHeightField *st = core.shapes.spherical_terrain(sph_span[i].payload_index);
		const uint32_t sc = static_cast<uint32_t>(st->sample_count());
		w.put_h(core.spherical_terrains.handle_at(i)); w.put_u64(st->revision()); w.put_u32(sc);
		w.put_raw(st->elevations_data(), static_cast<std::size_t>(sc) * sizeof(float));
	}
	for (std::size_t i = 0u, n = core.frames.frame_count(); i < n; ++i) {
		const FrameHandle fh = core.frames.handle_at(i);
		const Result<matter::FrameDesc> fd_res = core.frames.get_desc(fh);
		if (!fd_res.ok()) { w.ok = false; return; }
		const matter::FrameDesc &fd = fd_res.value();
		w.put_h(fh); w.put_h(fd.parent);
		w.put_pos(fd.local_origin); w.put_d3(fd.local_velocity); w.put_d3(fd.local_accel);
		w.put_dq(fd.local_orientation); w.put_d3(fd.local_angular_vel); w.put_d3(fd.local_angular_accel);
	}
	const auto water_span = core.waters.dense_span();
	for (std::size_t i = 0u; i < water_span.size(); ++i) {
		const fluid::WaterSolver &ws = water_span[i];
		const auto eta = ws.shallow_eta(), vx = ws.shallow_vx(), vz = ws.shallow_vz();
		w.put_h(core.waters.handle_at(i));
		w.put_u32(ws.shallow_dim_x()); w.put_u32(ws.shallow_dim_z());
		w.put_raw(eta.data(), eta.size() * sizeof(float));
		w.put_raw(vx.data(), vx.size() * sizeof(float));
		w.put_raw(vz.data(), vz.size() * sizeof(float));
	}
	for (const spatial::SerializedManifoldEntry &me : manifolds) {
		const uint32_t pc = me.value.point_count;
		if (pc > spatial::ContactManifold::kMaxPoints) { w.ok = false; return; }
		w.put_u32(me.key.slot_a); w.put_u32(me.key.slot_b);
		w.put_u64(me.key.sub_a.bits); w.put_u64(me.key.sub_b.bits);
		w.put_u32(pc); w.put_u8(me.value.persisted);
		w.put_v3(me.value.normal); w.put_v3(me.value.total_tangent_impulse);
		for (uint32_t p = 0u; p < pc; ++p) {
			w.put_v3(me.value.local_a[p]); w.put_v3(me.value.local_b[p]);
			w.put_f32(me.value.normal_impulse[p]);
			w.put_f32(me.value.tangent1_impulse[p]); w.put_f32(me.value.tangent2_impulse[p]);
			w.put_u32(me.value.feature_ids[p]);
		}
	}
	if (w.ok && !write_checkpoint_ext(core, w.dst, w.cap, w.pos)) w.ok = false;
}

template <bool Apply>
[[nodiscard]] ErrorCode process_payload(
	WorldCore &core, ByteReader &r, uint32_t manifold_count, uint32_t version,
	core::AlignedBuffer<spatial::SerializedManifoldEntry> *out_manifolds,
	CheckpointExtPlans *ext_plans) noexcept {
	math::SimdDVec3 gravity{}; uint8_t rel_en = 0u; double rel_c = 0.0, air_t = 0.0;
	if (!r.get_d3(gravity) || !fin_d3(gravity) || !r.get_u8(rel_en) || !r.get_f64(rel_c) || !r.get_f64(air_t) ||
	    rel_en > 1u || !fin_d(rel_c) || (rel_en != 0u && rel_c <= 0.0) || !fin_d(air_t) || air_t < 0.0) {
		return ErrorCode::InvalidArgument;
	}
	if constexpr (Apply) {
		(void)out_manifolds;
		core.gravity.set_uniform_gravity(gravity);
		core.enable_relativity = (rel_en != 0u);
		core.speed_of_light = rel_c;
		core.air.set_simulation_time(air_t);
	}

	auto &b = core.bodies;
	const std::size_t body_count = b.size();
	if constexpr (Apply) {
		for (std::size_t s = 0u; s < body_count; ++s) (void)b.deactivate(b.handle_at_slot(static_cast<uint32_t>(s)));
	}
	const auto mtypes = b.motion_types();
	for (std::size_t s = 0u; s < body_count; ++s) {
		BodyHandle h{}; matter::SpacePos pos{}; math::DQuat rot{};
		math::SimdDVec3 lv{}, av{}, il{}, f{}, t{}; math::SimdVec3 ii{}; math::SimdQuat iq{};
		uint8_t act = 0u, dof = 0u, cs = 0u, sens = 0u;
		float slp = 0.0f, temp = 0.0f, dp = 0.0f, hd = 0.0f, abl = 0.0f; double pt = 0.0, im = 0.0;
		if (!r.get_h(h) || !r.get_pos(pos) || !r.get_dq(rot) || !r.get_d3(lv) || !r.get_d3(av) ||
		    !r.get_u8(act) || !r.get_f32(slp) || !r.get_f64(im) || !r.get_v3(ii) || !r.get_qf(iq) ||
		    !r.get_u8(dof) || !r.get_u8(cs) || !r.get_u8(sens) || !r.get_d3(il) || !r.get_f64(pt) ||
		    !r.get_f32(temp) || !r.get_f32(dp) || !r.get_f32(hd) || !r.get_f32(abl) ||
		    !r.get_d3(f) || !r.get_d3(t)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (h != b.handle_at_slot(static_cast<uint32_t>(s))) return ErrorCode::InvalidState;
			if (act > 1u || cs > 1u || sens > 1u || (dof & ~matter::kDofAll) != 0u) return ErrorCode::InvalidArgument;
			if (version < kCheckpointVersion && mtypes[s] == static_cast<uint8_t>(matter::MotionType::Static) && act != 0u) return ErrorCode::InvalidState;
			if (!fin_pos(pos) || !valid_dq(rot) || !fin_d3(lv) || !fin_d3(av) || !fin_f(slp) ||
			    !fin_d(im) || im < 0.0 || !fin_v3(ii) || ii.x() < 0.0f || ii.y() < 0.0f || ii.z() < 0.0f ||
			    !fin_qf(iq) || !fin_d3(il) || !fin_d(pt) || !fin_f(temp) || temp < 0.0f ||
			    !fin_f(dp) || !fin_f(hd) || !fin_f(abl) || !fin_d3(f) || !fin_d3(t)) return ErrorCode::InvalidArgument;
		} else {
			b.positions()[s] = pos; b.rotations()[s] = rot; b.linear_velocities()[s] = lv; b.angular_velocities()[s] = av;
			b.inv_masses()[s] = im; b.inv_inertia_diags()[s] = ii; b.inertia_rots()[s] = iq;
			b.dof_masks()[s] = dof; b.can_sleep_flags()[s] = cs; b.is_sensor_flags()[s] = sens;
			b.internal_ang_moms()[s] = il; b.proper_times()[s] = pt; b.surface_temps_k()[s] = temp;
			b.dynamic_pressures_pa()[s] = dp; b.heat_doses_j_m2()[s] = hd; b.total_ablated_kg()[s] = abl;
			b.forces()[s] = f; b.torques()[s] = t;
			if (act != 0u) (void)b.activate(h);
			b.sleep_timers()[s] = slp; b.island_ids()[s] = kInvalidIndex;
		}
	}

	for (rigid::ConstraintEntry &e : core.constraints.dense_span()) {
		ConstraintHandle h{};
		uint8_t en = 0u, brk = 0u, ini = 0u, hu = 0u, ra = 0u, yld = 0u, slv = 0u, elim = 0u, dmask = 0u;
		rigid::ConstraintReaction rx{}; math::SimdVec3 pl{}, rl{};
		float ll[3]{}, al[3]{}, mll = 0.0f, mal = 0.0f, smal = 0.0f, smazl = 0.0f, dl = 0.0f;
		float cl = 0.0f, ua = 0.0f, ldt = 0.0f, mwb = 0.0f, pmwb = 0.0f, smw = 0.0f, ywb = 0.0f;
		rigid::MotorSettings m{}, sm{};
		float minl = 0.0f, maxl = 0.0f, tmin = 0.0f, tmax = 0.0f, dmin[6]{}, dmax[6]{};
		if (!r.get_h(h) || !r.get_u8(en) || !r.get_u8(brk) || !r.get_u8(ini) || !r.get_u8(hu) ||
		    !r.get_u8(ra) || !r.get_u8(yld) || !r.get_u8(slv) || !r.get_v3(rx.linear_impulse_vec) ||
		    !r.get_v3(rx.angular_impulse_vec) || !r.get_f32(rx.linear_impulse) || !r.get_f32(rx.angular_impulse) ||
		    !r.get_f32(rx.motor_work_joules) || !r.get_f32(rx.positive_motor_work_joules) ||
		    !r.get_f32(rx.peak_substep_impulse) || !r.get_f32(rx.overload_fraction) ||
		    !r.get_f32(rx.yield_work_joules) || !r.get_v3(pl) || !r.get_v3(rl)) return ErrorCode::InvalidArgument;
		for (uint32_t i = 0u; i < 3u; ++i) if (!r.get_f32(ll[i])) return ErrorCode::InvalidArgument;
		for (uint32_t i = 0u; i < 3u; ++i) if (!r.get_f32(al[i])) return ErrorCode::InvalidArgument;
		if (!r.get_f32(mll) || !r.get_f32(mal) || !r.get_f32(smal) || !r.get_f32(smazl) || !r.get_f32(dl) ||
		    !r.get_f32(cl) || !r.get_f32(ua) || !r.get_f32(ldt) || !r.get_f32(mwb) || !r.get_f32(pmwb) ||
		    !r.get_f32(smw) || !r.get_f32(ywb) || !r.get_motor(m) || !r.get_motor(sm) || !r.get_u8(elim) ||
		    !r.get_u8(dmask) || !r.get_f32(minl) || !r.get_f32(maxl) || !r.get_f32(tmin) || !r.get_f32(tmax)) {
			return ErrorCode::InvalidArgument;
		}
		for (uint32_t i = 0u; i < 6u; ++i) if (!r.get_f32(dmin[i])) return ErrorCode::InvalidArgument;
		for (uint32_t i = 0u; i < 6u; ++i) if (!r.get_f32(dmax[i])) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (h != e.handle) return ErrorCode::InvalidState;
			if (en > 1u || brk > 1u || ini > 1u || hu > 1u || ra > 1u || yld > 1u || slv > 1u ||
			    elim > 1u || (dmask & ~0x3Fu) != 0u) return ErrorCode::InvalidArgument;
			if (!valid_motor(m) || !valid_motor(sm) || !fin_v3(rx.linear_impulse_vec) ||
			    !fin_v3(rx.angular_impulse_vec) || !fin_f(rx.linear_impulse) || !fin_f(rx.angular_impulse) ||
			    !fin_f(rx.motor_work_joules) || !fin_f(rx.positive_motor_work_joules) ||
			    !fin_f(rx.peak_substep_impulse) || !fin_f(rx.overload_fraction) || !fin_f(rx.yield_work_joules) ||
			    !fin_v3(pl) || !fin_v3(rl) || !fin_f(mll) || !fin_f(mal) || !fin_f(smal) || !fin_f(smazl) ||
			    !fin_f(dl) || !fin_f(cl) || !fin_f(ua) || !fin_f(ldt) || ldt < 0.0f || !fin_f(mwb) ||
			    !fin_f(pmwb) || !fin_f(smw) || !fin_f(ywb) || !fin_f(minl) || !fin_f(maxl) || !fin_f(tmin) ||
			    !fin_f(tmax)) return ErrorCode::InvalidArgument;
			for (uint32_t i = 0u; i < 3u; ++i) if (!fin_f(ll[i]) || !fin_f(al[i])) return ErrorCode::InvalidArgument;
			for (uint32_t i = 0u; i < 6u; ++i) if (!fin_f(dmin[i]) || !fin_f(dmax[i])) return ErrorCode::InvalidArgument;
		} else {
			rx.solved = (slv != 0u); rx.broken = (brk != 0u); e.reaction = rx;
			e.desc.enabled = (en != 0u); e.desc.motor = m; e.desc.secondary_motor = sm;
			e.desc.enable_limits = (elim != 0u); e.desc.dof_limited_mask = dmask;
			e.desc.min_limit = minl; e.desc.max_limit = maxl; e.desc.twist_min = tmin; e.desc.twist_max = tmax;
			for (uint32_t i = 0u; i < 6u; ++i) { e.desc.dof_min[i] = dmin[i]; e.desc.dof_max[i] = dmax[i]; }
			e.point.total_lambda = pl; e.rotation.total_lambda = rl;
			for (uint32_t i = 0u; i < 3u; ++i) { e.linear[i].total_lambda = ll[i]; e.angular[i].total_lambda = al[i]; }
			e.motor_linear.total_lambda = mll; e.motor_angular.total_lambda = mal;
			e.secondary_motor_angular.total_lambda = smal; e.secondary_motor_angular_z.total_lambda = smazl;
			e.dual.total_lambda = dl;
			e.cached_length = cl; e.unwrapped_angle = ua; e.last_dt = ldt;
			e.motor_work_base = mwb; e.pos_motor_work_base = pmwb; e.substep_motor_work = smw; e.yield_work_base = ywb;
			e.lin_imp_base = e.ang_imp_base = math::SimdVec3::zero();
			e.lin_mag_base = e.ang_mag_base = e.peak_force_n = e.peak_torque_nm = 0.0f;
			rigid::detail::reset_dof_motor_telemetry(e);
			e.initialized = (ini != 0u); e.has_unwrapped_angle = (hu != 0u);
			e.reaction_accumulating = (ra != 0u); e.yielded = (yld != 0u);
		}
	}

	auto soft_span = core.soft_bodies.dense_span();
	for (std::size_t i = 0u; i < soft_span.size(); ++i) {
		soft::SoftBodySim &sb = soft_span[i];
		SoftBodyHandle h{}; matter::SpacePos origin{}; math::SimdDVec3 ovel{};
		uint8_t slp = 0u; uint32_t vc = 0u;
		if (!r.get_h(h) || !r.get_pos(origin) || !r.get_d3(ovel) || !r.get_u8(slp) || !r.get_u32(vc)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if (h != core.soft_bodies.handle_at(i) || vc != sb.vertex_count()) return ErrorCode::InvalidState;
			if (slp > 1u || !fin_pos(origin) || !fin_d3(ovel)) return ErrorCode::InvalidArgument;
			for (uint32_t v = 0u; v < vc; ++v) {
				float vals[7]{};
				for (float &f : vals) if (!r.get_f32(f) || !fin_f(f)) return ErrorCode::InvalidArgument;
				if (vals[6] < 0.0f) return ErrorCode::InvalidArgument;
			}
		} else {
			sb.sync_from_gpu(); sb.mark_dirty_for_gpu();
			sb.restore_origin_compensating_local_colliders(origin); sb.set_origin_velocity(ovel); sb.set_sleeping(slp != 0u);
			auto px = sb.pos_x_mut(), py = sb.pos_y_mut(), pz = sb.pos_z_mut();
			auto vx = sb.vel_x_mut(), vy = sb.vel_y_mut(), vz = sb.vel_z_mut();
			for (uint32_t v = 0u; v < vc; ++v) {
				float im = 0.0f;
				if (!r.get_f32(px[v]) || !r.get_f32(py[v]) || !r.get_f32(pz[v]) ||
				    !r.get_f32(vx[v]) || !r.get_f32(vy[v]) || !r.get_f32(vz[v]) || !r.get_f32(im)) {
					return ErrorCode::InvalidArgument;
				}
				sb.set_vertex_inv_mass(v, im);
			}
			sb.mark_dirty_for_gpu();
		}
	}

	auto terrain_span = core.terrains.dense_span();
	for (std::size_t i = 0u; i < terrain_span.size(); ++i) {
		TerrainEntry &te = terrain_span[i];
		geom::HeightFieldGrid *hf = core.shapes.heightfield_mut(te.hf_payload);
		TerrainHandle h{}; uint64_t rev = 0u; uint32_t sc = 0u;
		if (!r.get_h(h) || !r.get_u64(rev) || !r.get_u32(sc)) return ErrorCode::InvalidArgument;
		if (hf == nullptr || !hf->is_initialized() || hf->heights_data() == nullptr) return ErrorCode::InvalidState;
		const uint32_t cw = hf->width() - 1u, ch = hf->height() - 1u;
		const uint64_t cell_count = static_cast<uint64_t>(cw) * static_cast<uint64_t>(ch);
		if constexpr (!Apply) {
			if (h != core.terrains.handle_at(i) || static_cast<std::size_t>(sc) != hf->sample_count()) {
				return ErrorCode::InvalidState;
			}
			for (uint32_t s_idx = 0u; s_idx < sc; ++s_idx) {
				float val = 0.0f;
				if (!r.get_f32(val)) return ErrorCode::InvalidArgument;
				if (!std::isnan(val) && (!std::isfinite(val) || std::abs(val) > 1.0e7f)) {
					return ErrorCode::InvalidArgument;
				}
			}
			uint64_t mat_bytes = 0u;
			if (!checked_mul_u64(cell_count, sizeof(uint32_t), mat_bytes) || mat_bytes > r.size - r.pos) {
				return ErrorCode::InvalidArgument;
			}
			r.pos += static_cast<std::size_t>(mat_bytes);
		} else {
			for (uint32_t gy = 0u, ht = hf->height(); gy < ht; ++gy) {
				for (uint32_t gx = 0u, w = hf->width(); gx < w; ++gx) {
					float val = 0.0f;
					if (!r.get_f32(val)) return ErrorCode::InvalidArgument;
					hf->set_height(gx, gy, val);
				}
			}
			for (uint32_t gy = 0u; gy < ch; ++gy) {
				for (uint32_t gx = 0u; gx < cw; ++gx) {
					MaterialId mat = kDefaultMaterialId;
					if (!r.get_u32(mat)) return ErrorCode::InvalidArgument;
					hf->set_material(gx, gy, mat);
				}
			}
			hf->finish_height_restore(rev);
			rebind_terrain_entry(core, core.terrains.handle_at(i), te);
			core.shapes.refresh_bounds(te.shape);
		}
	}
	auto sph_span = core.spherical_terrains.dense_span();
	for (std::size_t i = 0u; i < sph_span.size(); ++i) {
		SphericalTerrainEntry &se = sph_span[i];
		geom::SphericalHeightField *st = core.shapes.spherical_terrain_mut(se.payload_index);
		TerrainHandle h{}; uint64_t rev = 0u; uint32_t sc = 0u;
		if (!r.get_h(h) || !r.get_u64(rev) || !r.get_u32(sc)) return ErrorCode::InvalidArgument;
		if (st == nullptr || !st->is_initialized() || st->elevations_data() == nullptr) return ErrorCode::InvalidState;
		const std::size_t byte_len = static_cast<std::size_t>(sc) * sizeof(float);
		if constexpr (!Apply) {
			if (h != core.spherical_terrains.handle_at(i) || static_cast<std::size_t>(sc) != st->sample_count()) return ErrorCode::InvalidState;
			for (uint32_t si = 0u; si < sc; ++si) {
				float val = 0.0f;
				if (!r.get_f32(val) || !fin_f(val) || std::abs(val) > 1.0e8f) return ErrorCode::InvalidArgument;
			}
		} else {
			if (byte_len > r.size - r.pos) return ErrorCode::InvalidArgument;
			std::memcpy(st->elevations_data_mut(), r.src + r.pos, byte_len);
			r.pos += byte_len;
			st->finish_elevation_restore(rev);
			core.shapes.refresh_bounds(se.shape);
		}
	}
	for (std::size_t i = 0u, n = core.frames.frame_count(); i < n; ++i) {
		FrameHandle h{}, parent{}; matter::SpacePos orig{}; math::DQuat ori{};
		math::SimdDVec3 vel{}, acc{}, om{}, al{};
		if (!r.get_h(h) || !r.get_h(parent) || !r.get_pos(orig) || !r.get_d3(vel) ||
		    !r.get_d3(acc) || !r.get_dq(ori) || !r.get_d3(om) || !r.get_d3(al)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			const FrameHandle live_h = core.frames.handle_at(i);
			const Result<FrameHandle> live_parent = core.frames.parent_of(live_h);
			if (h != live_h || !live_parent.ok() || parent != live_parent.value()) return ErrorCode::InvalidState;
			if (!fin_pos(orig) || !fin_d3(vel) || !fin_d3(acc) || !valid_dq(ori) ||
			    ori.length_sq() <= kMinFrameQuatLengthSq || !fin_d3(om) || !fin_d3(al)) {
				return ErrorCode::InvalidArgument;
			}
		} else {
			(void)core.frames.restore_local_kinematics_exact(h, orig, vel, acc, ori, om, al);
		}
	}
	auto water_span = core.waters.dense_span();
	for (std::size_t i = 0u; i < water_span.size(); ++i) {
		fluid::WaterSolver &ws = water_span[i];
		FluidHandle h{}; uint32_t nx = 0u, nz = 0u;
		if (!r.get_h(h) || !r.get_u32(nx) || !r.get_u32(nz)) return ErrorCode::InvalidArgument;
		uint64_t exp_eta = 0u, exp_vx = 0u, exp_vz = 0u;
		if (!water_expected_sizes(nx, nz, exp_eta, exp_vx, exp_vz)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (h != core.waters.handle_at(i) || nx != ws.shallow_dim_x() || nz != ws.shallow_dim_z() ||
			    ws.shallow_eta().size() != exp_eta || ws.shallow_vx().size() != exp_vx ||
			    ws.shallow_vz().size() != exp_vz) return ErrorCode::InvalidState;
			const uint64_t total_floats = exp_eta + exp_vx + exp_vz;
			for (uint64_t fi = 0u; fi < total_floats; ++fi) {
				float val = 0.0f;
				if (!r.get_f32(val) || !fin_f(val)) return ErrorCode::InvalidArgument;
			}
		} else {
			auto copy_span = [&](std::span<float> dst) noexcept -> bool {
				const std::size_t bytes = dst.size() * sizeof(float);
				if (bytes > r.size - r.pos) return false;
				if (bytes > 0u) std::memcpy(dst.data(), r.src + r.pos, bytes);
				r.pos += bytes;
				return true;
			};
			if (!copy_span(ws.shallow_eta_mut()) || !copy_span(ws.shallow_vx_mut()) || !copy_span(ws.shallow_vz_mut())) {
				return ErrorCode::InvalidArgument;
			}
		}
	}
	if constexpr (!Apply) {
		uint64_t min_bytes = 0u;
		if (!checked_mul_u64(manifold_count, kManifoldHeaderBytes, min_bytes) || min_bytes > r.size - r.pos) {
			return ErrorCode::InvalidArgument;
		}
		if (out_manifolds != nullptr) {
			out_manifolds->clear();
			if (const ErrorCode err = out_manifolds->try_reserve(manifold_count); err != ErrorCode::Ok) return err;
		}
	}
	for (uint32_t mi = 0u; mi < manifold_count; ++mi) {
		spatial::SerializedManifoldEntry me{};
		if (!r.get_u32(me.key.slot_a) || !r.get_u32(me.key.slot_b) ||
		    !r.get_u64(me.key.sub_a.bits) || !r.get_u64(me.key.sub_b.bits) ||
		    !r.get_u32(me.value.point_count) || !r.get_u8(me.value.persisted) ||
		    !r.get_v3(me.value.normal) || !r.get_v3(me.value.total_tangent_impulse)) {
			return ErrorCode::InvalidArgument;
		}
		const uint32_t pc = me.value.point_count;
		if (pc > spatial::ContactManifold::kMaxPoints) return ErrorCode::InvalidArgument;
		for (uint32_t p = 0u; p < pc; ++p) {
			if (!r.get_v3(me.value.local_a[p]) || !r.get_v3(me.value.local_b[p]) ||
			    !r.get_f32(me.value.normal_impulse[p]) || !r.get_f32(me.value.tangent1_impulse[p]) ||
			    !r.get_f32(me.value.tangent2_impulse[p]) || !r.get_u32(me.value.feature_ids[p])) {
				return ErrorCode::InvalidArgument;
			}
		}
		if constexpr (!Apply) {
			if (me.key.slot_a >= body_count || me.key.slot_b >= body_count ||
			    me.key.slot_a == kInvalidIndex || me.key.slot_b == kInvalidIndex ||
			    (me.key.slot_a == me.key.slot_b && me.key.sub_a.bits == me.key.sub_b.bits) ||
			    spatial::ManifoldKey::needs_swap(me.key.slot_a, me.key.slot_b, me.key.sub_a, me.key.sub_b) ||
			    me.value.persisted > 1u || !fin_v3(me.value.normal) || !fin_v3(me.value.total_tangent_impulse)) {
				return ErrorCode::InvalidArgument;
			}
			for (uint32_t p = 0u; p < pc; ++p) {
				if (!fin_v3(me.value.local_a[p]) || !fin_v3(me.value.local_b[p]) || !fin_f(me.value.normal_impulse[p]) ||
				    !fin_f(me.value.tangent1_impulse[p]) || !fin_f(me.value.tangent2_impulse[p])) {
					return ErrorCode::InvalidArgument;
				}
			}
			if (out_manifolds != nullptr) {
				if (!out_manifolds->empty()) {
					const spatial::ManifoldKey &pk = (*out_manifolds)[out_manifolds->size() - 1u].key;
					const bool strictly_less = (pk.slot_a != me.key.slot_a) ? (pk.slot_a < me.key.slot_a)
						: (pk.slot_b != me.key.slot_b) ? (pk.slot_b < me.key.slot_b)
						: (pk.sub_a.bits != me.key.sub_a.bits) ? (pk.sub_a.bits < me.key.sub_a.bits)
						: (pk.sub_b.bits < me.key.sub_b.bits);
					if (!strictly_less) return ErrorCode::InvalidArgument;
				}
				if (const ErrorCode err = out_manifolds->try_push_back(me); err != ErrorCode::Ok) return err;
			}
		}
	}
	const ErrorCode ext_err = Apply
		? apply_checkpoint_ext(core, r.src, r.size, r.pos, version, ext_plans)
		: validate_checkpoint_ext(core, r.src, r.size, r.pos, version, ext_plans);
	if (ext_err != ErrorCode::Ok) return ext_err;
	return (r.pos == r.size) ? ErrorCode::Ok : ErrorCode::InvalidArgument;
}

} // namespace

Result<uint32_t> core_export_checkpoint(const WorldCore &core, std::span<uint8_t> out_bytes) noexcept {
	if (core.metal != nullptr) (void)core.metal->wait_pending_async();
	core::AlignedBuffer<spatial::SerializedManifoldEntry> manifolds;
	core.manifold_cache.export_read_entries(manifolds);
	if (manifolds.size() != core.manifold_cache.read_count()) return ErrorCode::OutOfMemory;

	const Result<uint64_t> payload_res = compute_payload_bytes(core, manifolds.span());
	if (!payload_res.ok()) return payload_res.error();
	const uint64_t payload_bytes = payload_res.value();
	const uint64_t total_bytes = static_cast<uint64_t>(kHeaderBytes) + payload_bytes;
	if (out_bytes.empty()) return static_cast<uint32_t>(total_bytes);
	if (out_bytes.size() < total_bytes) return ErrorCode::OutOfCapacity;

	CheckpointHeader h{};
	std::memcpy(h.magic, kMagic, sizeof(kMagic));
	h.version = kCheckpointVersion;
	h.payload_bytes = static_cast<uint32_t>(payload_bytes & 0xFFFFFFFFull);
	h.step_count = core.step_count;
	h.body_count = static_cast<uint32_t>(core.bodies.size());
	h.constraint_count = static_cast<uint32_t>(core.constraints.size());
	h.soft_count = static_cast<uint32_t>(core.soft_bodies.size());
	h.terrain_count = static_cast<uint32_t>(core.terrains.size());
	h.spherical_terrain_count = static_cast<uint32_t>(core.spherical_terrains.size());
	h.frame_count = static_cast<uint32_t>(core.frames.frame_count());
	h.water_count = static_cast<uint32_t>(core.waters.size());
	h.manifold_count = static_cast<uint32_t>(manifolds.size());
	h.reserved = static_cast<uint32_t>((payload_bytes >> 32u) & 0xFFFFu);

	ByteWriter w{out_bytes.data(), static_cast<std::size_t>(total_bytes), 0u, true};
	write_header(w, h);
	write_payload(core, manifolds.span(), w);
	if (!w.ok || w.pos != static_cast<std::size_t>(total_bytes)) return ErrorCode::InvalidState;

	const uint64_t checksum = core::xxh3_64(out_bytes.subspan(kHeaderBytes, static_cast<std::size_t>(payload_bytes)));
	std::memcpy(out_bytes.data() + kChecksumOffset, &checksum, sizeof(checksum));
	return static_cast<uint32_t>(total_bytes);
}

Result<void> core_import_checkpoint(WorldCore &core, std::span<const uint8_t> in_bytes) noexcept {
	if (core.metal != nullptr) (void)core.metal->wait_pending_async();
	if (in_bytes.size() < kHeaderBytes) return ErrorCode::InvalidArgument;
	ByteReader hr{in_bytes.data(), in_bytes.size(), 0u};
	CheckpointHeader h{};
	if (!read_header(hr, h)) return ErrorCode::InvalidArgument;
	const bool is_v4 = (h.version == kCheckpointVersionV4 && h.reserved == 0u);
	const bool is_v5 = (h.version == kCheckpointVersion && (h.reserved >> 16u) == 0u);
	if (std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0 || (!is_v4 && !is_v5)) return ErrorCode::InvalidArgument;
	const uint64_t payload_bytes = is_v5 ? (uint64_t{h.payload_bytes} | (uint64_t{h.reserved & 0xFFFFu} << 32u)) : uint64_t{h.payload_bytes};
	if (payload_bytes > std::numeric_limits<uint64_t>::max() - kHeaderBytes || kHeaderBytes + payload_bytes != in_bytes.size()) {
		return ErrorCode::InvalidArgument;
	}
	const std::span<const uint8_t> payload = in_bytes.subspan(kHeaderBytes, static_cast<std::size_t>(payload_bytes));
	const uint64_t calc_csum = is_v5 ? core::xxh3_64(payload) : fnv1a_64(payload);
	if (calc_csum != h.fnv1a_checksum) return ErrorCode::InvalidArgument;
	if (h.body_count != core.bodies.size() || h.constraint_count != core.constraints.size() ||
	    h.soft_count != core.soft_bodies.size() || h.terrain_count != core.terrains.size() ||
	    h.spherical_terrain_count != core.spherical_terrains.size() || h.frame_count != core.frames.frame_count() ||
	    h.water_count != core.waters.size()) return ErrorCode::InvalidState;

	// Pass 1: full structural & numerical validation before mutating any live state.
	core::AlignedBuffer<spatial::SerializedManifoldEntry> manifolds;
	CheckpointExtPlans ext_plans{};
	ByteReader vr{payload.data(), payload.size(), 0u};
	if (const ErrorCode err = process_payload<false>(core, vr, h.manifold_count, h.version, &manifolds, &ext_plans); err != ErrorCode::Ok) return err;
	if (!manifolds.empty()) {
		if (const ErrorCode err = core.manifold_cache.reserve_for_entries(manifolds.span()); err != ErrorCode::Ok) return err;
	}
	if (const ErrorCode err = reserve_checkpoint_ext(core, ext_plans); err != ErrorCode::Ok) return err;

	// Pass 2: atomic commit of validated checkpoint state.
	ByteReader ar{payload.data(), payload.size(), 0u};
	(void)process_payload<true>(core, ar, h.manifold_count, h.version, nullptr, &ext_plans);
	core.step_count = h.step_count;
	core.user_wrenches_snapshotted = false;
	(void)core.manifold_cache.import_read_entries(manifolds.span());
	core.contact_events.clear();
	clear_deferred_contact_events(core);
	for (std::size_t s = 0u, n = core.bodies.size(); s < n; ++s) {
		sync_single_body_bounds(core, static_cast<uint32_t>(s));
	}
	core.broadphase.optimize();
	core.islands.clear();
	return Result<void>::success();
}

} // namespace boil::world

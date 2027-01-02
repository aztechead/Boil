// Boil Physics Engine — Layer 6 Checkpoint v4 Extended Domain Serializer
// SPDX-License-Identifier: MIT

#include "L6_world/world_checkpoint_ext.hpp"
#include "L2_geometry/sdf_checkpoint.hpp"
#include "L5_domains/fluid/water_checkpoint.hpp"
#include "L6_world/world_checkpoint_trailers.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <span>

namespace boil::world {
namespace {

inline constexpr uint64_t kHandleBytes = 2u * sizeof(uint32_t);
inline constexpr uint64_t kSpacePosBytes = 3u * sizeof(int64_t) + 3u * sizeof(double);
inline constexpr uint64_t kExtHeaderBytes = 6u * sizeof(uint32_t);
inline constexpr uint32_t kExtMetaMagic = 0x4D455431u; // "MET1" optional v5 metadata trailer
inline constexpr uint32_t kExtAeroMagic = 0x41455232u; // "AER2" optional full AeroSurface + aero_meta trailer
inline constexpr uint32_t kExtWakeMagic = 0x57414B31u; // "WAK1" optional lossless AirWakeGrid trailer
inline constexpr uint32_t kExtFilterMagic = 0x464C5431u; // "FLT1" optional CollisionGroupFilter trailer
inline constexpr uint64_t kAeroSurfaceBytes = kHandleBytes + 2u * sizeof(uint32_t) + 23u * sizeof(float) + sizeof(uint8_t);
inline constexpr uint64_t kV5TrailerHeaderBytes = 2u * sizeof(uint32_t);
inline constexpr uint64_t kV5SectionEntryHeaderBytes = kHandleBytes + sizeof(uint64_t);
inline constexpr uint64_t kMetaGravitySourceBytes = kSpacePosBytes + sizeof(uint8_t);
inline constexpr uint64_t kMetaBodyOverrideBytes = 2u * sizeof(uint8_t) + kHandleBytes + 3u * sizeof(uint32_t);
inline constexpr uint64_t kFemHeaderBytes = kHandleBytes + kSpacePosBytes + 2u * sizeof(uint32_t);
inline constexpr uint64_t kFemVertexBytes = 7u * sizeof(float);
inline constexpr uint64_t kFemTetBytes = 14u * sizeof(float);
inline constexpr uint64_t kHairHeaderBytes = kHandleBytes + kSpacePosBytes + sizeof(uint32_t);
inline constexpr uint64_t kHairVertexBytes = 6u * sizeof(float);
inline constexpr uint64_t kThermalBodyBytes = kHandleBytes + sizeof(double);
inline constexpr uint64_t kVehicleHeaderBytes = kHandleBytes + sizeof(float) + sizeof(uint32_t);
inline constexpr uint64_t kWheelStateBytes =
	sizeof(uint8_t) + kHandleBytes + sizeof(uint32_t) + kSpacePosBytes + 3u * sizeof(float) + 11u * sizeof(float);
inline constexpr uint64_t kCharacterStateBytes =
	kHandleBytes + kSpacePosBytes + 3u * sizeof(double) + sizeof(uint8_t) + kHandleBytes + sizeof(uint32_t) +
	kSpacePosBytes + 3u * sizeof(float) + 3u * sizeof(double) + sizeof(uint32_t) + sizeof(float) +
	3u * sizeof(float) + sizeof(uint8_t) + 4u * (3u * sizeof(double)) + 4u * sizeof(double);
inline constexpr uint64_t kConstraintExtBytes = sizeof(uint8_t) + 6u * (sizeof(uint8_t) + 5u * sizeof(float)) + 2u * sizeof(float);

[[nodiscard]] bool checked_add(uint64_t a, uint64_t b, uint64_t &out) noexcept { if (b > std::numeric_limits<uint64_t>::max() - a) return false; out = a + b; return true; }
[[nodiscard]] bool checked_mul(uint64_t a, uint64_t b, uint64_t &out) noexcept { if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false; out = a * b; return true; }
[[nodiscard]] bool fin_f(float v) noexcept { return std::isfinite(v); }
[[nodiscard]] bool fin_d(double v) noexcept { return std::isfinite(v); }
[[nodiscard]] bool fin_v3(const math::SimdVec3 &v) noexcept { return fin_f(v.x()) && fin_f(v.y()) && fin_f(v.z()); }
[[nodiscard]] bool fin_d3(const math::SimdDVec3 &v) noexcept { return fin_d(v.x()) && fin_d(v.y()) && fin_d(v.z()); }
[[nodiscard]] bool fin_pos(const matter::SpacePos &p) noexcept { return fin_d(p.lx) && fin_d(p.ly) && fin_d(p.lz); }
[[nodiscard]] bool valid_dq(const math::DQuat &q) noexcept {
	return fin_d(q.x()) && fin_d(q.y()) && fin_d(q.z()) && fin_d(q.w()) && q.length_sq() > 0.0;
}

struct ExtWriter {
	uint8_t *dst = nullptr; std::size_t cap = 0u, pos = 0u; bool ok = true;
	void put(const void *s, std::size_t n) noexcept {
		if (!ok || n > cap - pos) { ok = false; return; }
		if (n > 0u) std::memcpy(dst + pos, s, n);
		pos += n;
	}
	void u8(uint8_t v) noexcept { put(&v, 1u); }
	void u32(uint32_t v) noexcept { put(&v, 4u); }
	void u64(uint64_t v) noexcept { put(&v, 8u); }
	void i64(int64_t v) noexcept { put(&v, 8u); }
	void f32(float v) noexcept { put(&v, 4u); }
	void f64(double v) noexcept { put(&v, 8u); }
	void v3(const math::SimdVec3 &v) noexcept { f32(v.x()); f32(v.y()); f32(v.z()); }
	void d3(const math::SimdDVec3 &v) noexcept { f64(v.x()); f64(v.y()); f64(v.z()); }
	void dq(const math::DQuat &q) noexcept { f64(q.x()); f64(q.y()); f64(q.z()); f64(q.w()); }
	void pos_w(const matter::SpacePos &p) noexcept { i64(p.cx); i64(p.cy); i64(p.cz); f64(p.lx); f64(p.ly); f64(p.lz); }
	template <typename H> void h(H v) noexcept { u32(v.index); u32(v.generation); }
};

struct ExtReader {
	const uint8_t *src = nullptr; std::size_t size = 0u, pos = 0u;
	[[nodiscard]] bool get(void *d, std::size_t n) noexcept {
		if (n > size - pos) return false;
		if (n > 0u) std::memcpy(d, src + pos, n);
		pos += n; return true;
	}
	[[nodiscard]] bool u8(uint8_t &v) noexcept { return get(&v, 1u); }
	[[nodiscard]] bool u32(uint32_t &v) noexcept { return get(&v, 4u); }
	[[nodiscard]] bool u64(uint64_t &v) noexcept { return get(&v, 8u); }
	[[nodiscard]] bool i64(int64_t &v) noexcept { return get(&v, 8u); }
	[[nodiscard]] bool f32(float &v) noexcept { return get(&v, 4u); }
	[[nodiscard]] bool f64(double &v) noexcept { return get(&v, 8u); }
	[[nodiscard]] bool v3(math::SimdVec3 &v) noexcept { float x, y, z; if (!f32(x) || !f32(y) || !f32(z)) return false; v = math::SimdVec3(x, y, z); return true; }
	[[nodiscard]] bool d3(math::SimdDVec3 &v) noexcept { double x, y, z; if (!f64(x) || !f64(y) || !f64(z)) return false; v = math::SimdDVec3(x, y, z); return true; }
	[[nodiscard]] bool dq(math::DQuat &q) noexcept { double x, y, z, w; if (!f64(x) || !f64(y) || !f64(z) || !f64(w)) return false; q = math::DQuat(x, y, z, w); return true; }
	[[nodiscard]] bool pos_r(matter::SpacePos &p) noexcept { return i64(p.cx) && i64(p.cy) && i64(p.cz) && f64(p.lx) && f64(p.ly) && f64(p.lz); }
	template <typename H> [[nodiscard]] bool h(H &out) noexcept { uint32_t i = 0u, g = 0u; if (!u32(i) || !u32(g)) return false; out = H::make(i, g); return true; }
};

[[nodiscard]] bool has_unsupported_gpu_voxel_state(const WorldCore &core) noexcept {
	for (const TerrainEntry &te : core.terrains.dense_span()) {
		if (te.sdf_payload == kInvalidIndex) continue;
		const geom::SdfVolume *sdf = core.shapes.sdf(te.sdf_payload);
		if (sdf != nullptr && (sdf->mixed_brick_count() > 0u || sdf->uniform_brick_count() > 0u ||
		                       sdf->unloaded_brick_count() > 0u)) return true;
	}
	for (const fluid::WaterSolver &ws : core.waters.dense_span()) {
		if (ws.has_3d_checkpoint_state() || ws.last_stats().used_3d_gpu) return true;
	}
	return false;
}

template <bool Apply>
[[nodiscard]] ErrorCode process_ext(WorldCore &core, ExtReader &r) noexcept {
	uint32_t ejecta = 0u, fem_n = 0u, hair_n = 0u, therm_n = 0u, veh_n = 0u, char_n = 0u;
	if (!r.u32(ejecta) || !r.u32(fem_n) || !r.u32(hair_n) || !r.u32(therm_n) || !r.u32(veh_n) || !r.u32(char_n)) {
		return ErrorCode::InvalidArgument;
	}
	if constexpr (!Apply) {
		if (fem_n != core.fem_solids.size() || hair_n != core.hairs.size() ||
		    therm_n != core.thermal_rad.body_count() || veh_n != core.vehicles.size() ||
		    char_n != core.characters.count()) {
			return ErrorCode::InvalidState;
		}
	} else {
		core.auto_ejecta_count = ejecta;
	}

	auto fem_span = core.fem_solids.dense_span();
	for (std::size_t i = 0u; i < fem_span.size(); ++i) {
		soft::FemSolidSim &fem = fem_span[i];
		FemSolidHandle fh{}; matter::SpacePos orig{}; uint32_t vc = 0u, tc = 0u;
		if (!r.h(fh) || !r.pos_r(orig) || !r.u32(vc) || !r.u32(tc)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (fh != core.fem_solids.handle_at(i) || vc != fem.vertex_count() || tc != fem.tet_count()) return ErrorCode::InvalidState;
			if (!fin_pos(orig)) return ErrorCode::InvalidArgument;
			for (uint32_t v = 0u; v < vc; ++v) {
				float f[7]{}; for (float &x : f) if (!r.f32(x) || !fin_f(x)) return ErrorCode::InvalidArgument;
				if (f[6] < 0.0f) return ErrorCode::InvalidArgument;
			}
			for (uint32_t t = 0u; t < tc; ++t) {
				float f[14]{}; for (float &x : f) if (!r.f32(x) || !fin_f(x)) return ErrorCode::InvalidArgument;
				if (f[0] < 0.0f) return ErrorCode::InvalidArgument;
			}
		} else {
			fem.set_origin(orig);
			auto px = fem.pos_x_mut(), py = fem.pos_y_mut(), pz = fem.pos_z_mut();
			auto vx = fem.vel_x_mut(), vy = fem.vel_y_mut(), vz = fem.vel_z_mut(), im = fem.inv_masses_mut();
			for (uint32_t v = 0u; v < vc; ++v) {
				if (!r.f32(px[v]) || !r.f32(py[v]) || !r.f32(pz[v]) ||
				    !r.f32(vx[v]) || !r.f32(vy[v]) || !r.f32(vz[v]) || !r.f32(im[v])) return ErrorCode::InvalidArgument;
			}
			auto tets = fem.tets_mut();
			for (uint32_t t = 0u; t < tc; ++t) {
				if (!r.f32(tets[t].plastic_strain)) return ErrorCode::InvalidArgument;
				for (float &m : tets[t].dm_inv) if (!r.f32(m)) return ErrorCode::InvalidArgument;
				for (float &q : tets[t].rot_q) if (!r.f32(q)) return ErrorCode::InvalidArgument;
			}
			fem.mark_surface_dirty();
		}
	}

	auto hair_span = core.hairs.dense_span();
	for (std::size_t i = 0u; i < hair_span.size(); ++i) {
		soft::HairSim &hs = hair_span[i];
		HairHandle hh{}; matter::SpacePos orig{}; uint32_t vc = 0u;
		if (!r.h(hh) || !r.pos_r(orig) || !r.u32(vc)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (hh != core.hairs.handle_at(i) || vc != hs.vertex_count()) return ErrorCode::InvalidState;
			if (!fin_pos(orig)) return ErrorCode::InvalidArgument;
			for (uint32_t v = 0u; v < vc; ++v) {
				float f[6]{}; for (float &x : f) if (!r.f32(x) || !fin_f(x)) return ErrorCode::InvalidArgument;
			}
		} else {
			hs.set_origin(orig);
			for (uint32_t v = 0u; v < vc; ++v) {
				float px = 0.0f, py = 0.0f, pz = 0.0f, vx = 0.0f, vy = 0.0f, vz = 0.0f;
				if (!r.f32(px) || !r.f32(py) || !r.f32(pz) || !r.f32(vx) || !r.f32(vy) || !r.f32(vz)) return ErrorCode::InvalidArgument;
				hs.restore_vertex_state(v, math::SimdVec3(px, py, pz), math::SimdVec3(vx, vy, vz));
			}
		}
	}

	auto therm_span = core.thermal_rad.bodies_mut();
	for (std::size_t i = 0u; i < therm_span.size(); ++i) {
		BodyHandle bh{}; double temp_k = 0.0;
		if (!r.h(bh) || !r.f64(temp_k)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (bh != therm_span[i].body) return ErrorCode::InvalidState;
			if (!fin_d(temp_k) || temp_k < 0.0) return ErrorCode::InvalidArgument;
		} else {
			therm_span[i].temperature_k = temp_k;
		}
	}

	auto veh_span = core.vehicles.dense_span();
	for (std::size_t i = 0u; i < veh_span.size(); ++i) {
		actors::VehicleController &vc = veh_span[i];
		VehicleHandle vh{}; float lean = 0.0f; uint32_t wn = 0u;
		if (!r.h(vh) || !r.f32(lean) || !r.u32(wn)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (vh != core.vehicles.handle_at(i) || wn != vc.wheel_count()) return ErrorCode::InvalidState;
			if (!fin_f(lean)) return ErrorCode::InvalidArgument;
		} else {
			vc.set_lean_angle_rad(lean);
		}
		auto ws = vc.wheel_states_mut();
		for (uint32_t wi = 0u; wi < wn; ++wi) {
			uint8_t gr = 0u; BodyHandle gb{}; uint32_t gs = 0u; matter::SpacePos cp{}; math::SimdVec3 cn{};
			float vals[11]{};
			if (!r.u8(gr) || !r.h(gb) || !r.u32(gs) || !r.pos_r(cp) || !r.v3(cn)) return ErrorCode::InvalidArgument;
			for (float &x : vals) if (!r.f32(x)) return ErrorCode::InvalidArgument;
			if constexpr (!Apply) {
				if (gr > 1u || !fin_pos(cp) || !fin_v3(cn)) return ErrorCode::InvalidArgument;
				for (float x : vals) if (!fin_f(x)) return ErrorCode::InvalidArgument;
			} else {
				actors::WheelState &w = ws[wi];
				w.grounded = (gr != 0u); w.ground_body = gb; w.ground_slot = gs;
				w.contact_point = cp; w.contact_normal = cn;
				w.suspension_len = vals[0]; w.prev_suspension_len = vals[1]; w.suspension_force = vals[2];
				w.steer_angle_rad = vals[3]; w.omega = vals[4]; w.spin_angle_rad = vals[5];
				w.long_slip = vals[6]; w.lat_slip_rad = vals[7]; w.force_long = vals[8];
				w.force_lat = vals[9]; w.aligning_torque = vals[10];
			}
		}
	}

	auto char_span = core.characters.characters();
	for (std::size_t i = 0u; i < char_span.size(); ++i) {
		actors::CharacterVirtual &ch = char_span[i];
		CharacterHandle ch_h{}; matter::SpacePos pos{}, gp{}; math::SimdDVec3 vel{}, gv{}, pf{}, pi{}, prl{}, pra{};
		math::DQuat lrr{}; math::SimdVec3 gn{}, ri{}; BodyHandle sb{};
		uint8_t gs = 0u, flags = 0u; uint32_t ss = 0u, gm = 0u; float his = 0.0f;
		if (!r.h(ch_h) || !r.pos_r(pos) || !r.d3(vel) || !r.u8(gs) || !r.h(sb) || !r.u32(ss) ||
		    !r.pos_r(gp) || !r.v3(gn) || !r.d3(gv) || !r.u32(gm) || !r.f32(his) || !r.v3(ri) ||
		    !r.u8(flags) || !r.d3(pf) || !r.d3(pi) || !r.d3(prl) || !r.d3(pra) || !r.dq(lrr)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if (ch_h != core.characters.handle_at(i)) return ErrorCode::InvalidState;
			if (gs > static_cast<uint8_t>(actors::GroundState::InAir) || (flags & ~0x0Fu) != 0u ||
			    !fin_pos(pos) || !fin_d3(vel) || !fin_pos(gp) || !fin_v3(gn) || !fin_d3(gv) ||
			    !fin_f(his) || !fin_v3(ri) || !fin_d3(pf) || !fin_d3(pi) || !fin_d3(prl) || !fin_d3(pra) || !valid_dq(lrr)) {
				return ErrorCode::InvalidArgument;
			}
		} else {
			ch.position = pos; ch.velocity = vel; ch.ground_state = static_cast<actors::GroundState>(gs);
			ch.support_body = sb; ch.support_slot = ss; ch.ground_point = gp; ch.ground_normal = gn;
			ch.ground_velocity = gv; ch.ground_material = gm; ch.hardest_impact_speed = his; ch.reaction_impulse = ri;
			ch.walked_stairs_last_step = (flags & 1u) != 0u; ch.up_override = (flags & 2u) != 0u;
			ch.zero_g = (flags & 4u) != 0u; ch.has_prev_ref_vel = (flags & 8u) != 0u;
			ch.pending_force = pf; ch.pending_impulse = pi; ch.prev_ref_lin_vel = prl; ch.prev_ref_ang_vel = pra;
			ch.last_ref_rot = lrr;
		}
	}
	for (rigid::ConstraintEntry &e : core.constraints.dense_span()) {
		uint8_t dmm = 0u;
		rigid::MotorSettings dm[6]{};
		float ml1 = 0.0f, ml2 = 0.0f;
		if (!r.u8(dmm)) return ErrorCode::InvalidArgument;
		for (uint32_t di = 0u; di < 6u; ++di) {
			uint8_t m = 0u;
			if (!r.u8(m) || !r.f32(dm[di].target_velocity) || !r.f32(dm[di].target_position) ||
			    !r.f32(dm[di].kp) || !r.f32(dm[di].kd) || !r.f32(dm[di].max_force_torque)) return ErrorCode::InvalidArgument;
			dm[di].mode = static_cast<rigid::MotorMode>(m);
		}
		if (!r.f32(ml1) || !r.f32(ml2)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if ((dmm & ~0x3Fu) != 0u || !fin_f(ml1) || !fin_f(ml2)) return ErrorCode::InvalidArgument;
			for (const rigid::MotorSettings &ms : dm) {
				if (static_cast<uint8_t>(ms.mode) > static_cast<uint8_t>(rigid::MotorMode::Position) ||
				    !fin_f(ms.target_velocity) || !fin_f(ms.target_position) || !fin_f(ms.kp) || !fin_f(ms.kd) ||
				    !fin_f(ms.max_force_torque) || ms.kp < 0.0f || ms.kd < 0.0f || ms.max_force_torque < 0.0f) {
					return ErrorCode::InvalidArgument;
				}
			}
		} else {
			e.desc.dof_motor_mask = dmm;
			for (uint32_t di = 0u; di < 6u; ++di) e.desc.dof_motors[di] = dm[di];
			e.motor_linear_extra[0].total_lambda = ml1;
			e.motor_linear_extra[1].total_lambda = ml2;
		}
	}
	return ErrorCode::Ok;
}

[[nodiscard]] bool write_ext_meta(const WorldCore &core, ExtWriter &w) noexcept {
	w.u32(kExtMetaMagic);
	for (const soft::SoftBodySim &sb : core.soft_bodies.dense_span()) {
		const uint32_t ec = sb.edge_count();
		const uint32_t mb = static_cast<uint32_t>((static_cast<uint64_t>(ec) + 7u) >> 3u);
		w.u32(ec);
		if (!w.ok || mb > w.cap - w.pos) { w.ok = false; return false; }
		if (mb > 0u) { (void)sb.export_torn_mask(std::span<uint8_t>(w.dst + w.pos, mb)); w.pos += mb; }
	}
	const uint32_t gn = core.gravity.source_count();
	w.u32(gn);
	for (uint32_t i = 0u; i < gn; ++i) {
		const auto sr = core.gravity.source(i);
		if (!sr.ok()) { w.ok = false; return false; }
		w.pos_w(sr.value().center);
		w.u8(sr.value().active ? 1u : 0u);
	}
	w.v3(core.air.atmosphere().ambient_wind);
	const auto &aeros = core.air.aero_surfaces();
	w.u32(static_cast<uint32_t>(aeros.size()));
	for (const fluid::AeroSurface &sf : aeros) w.f32(sf.control_deflection_rad);
	for (const fluid::WaterSolver &ws : core.waters.dense_span()) {
		const uint32_t hn = ws.hydro_surface_count();
		w.u32(hn);
		for (uint32_t hi = 0u; hi < hn; ++hi) w.f32(ws.hydro_surface_deflection(hi));
	}
	const auto &b = core.bodies;
	const uint32_t bn = static_cast<uint32_t>(b.size());
	w.u32(bn);
	for (uint32_t s = 0u; s < bn; ++s) {
		const uint8_t flags = (b.is_sensor_flags()[s] != 0u ? 1u : 0u) | (b.active_flags()[s] != 0u ? 2u : 0u);
		w.u8(b.motion_types()[s]); w.u8(flags); w.h(b.shapes()[s]);
		w.u32(b.collision_groups()[s]); w.u32(b.collision_subgroups()[s]); w.u32(b.solver_overrides()[s]);
	}
	if (const auto &aeros = core.air.aero_surfaces(); !aeros.empty()) {
		w.u32(kExtAeroMagic); w.u32(static_cast<uint32_t>(aeros.size()));
		for (uint32_t i = 0u; i < aeros.size(); ++i) {
			const fluid::AeroSurface &s = aeros[i];
			BodyHandle mb = BodyHandle::invalid();
			for (const AeroSurfaceMeta &m : core.aero_meta.span()) if (m.index == i) { mb = m.body; break; }
			w.h(mb); w.u32(s.body_slot); w.v3(s.local_cp); w.v3(s.local_normal); w.v3(s.local_chord_axis);
			for (float x : {s.area, s.cl_slope, s.stall_angle_rad, s.cd0, s.aspect_ratio, s.oswald_efficiency, s.cd_flat_plate,
			                s.control_deflection_rad, s.control_effectiveness, s.cm0, s.chord_len, s.alpha0_rad, s.cmq, s.downwash_factor}) w.f32(x);
			w.u8(s.cl_slope_is_section_2d ? 1u : 0u); w.u32(s.downwash_source_surface);
		}
	}
	if (const uint64_t wb = (core.has_atmosphere && core.air.has_wake_grid()) ? core.air.wake_grid().checkpoint_byte_size() : 0u; wb > 0u) {
		w.u32(kExtWakeMagic); w.u32(static_cast<uint32_t>(wb));
		if (!w.ok || wb > w.cap - w.pos || !core.air.wake_grid().export_checkpoint(std::span<uint8_t>(w.dst + w.pos, static_cast<std::size_t>(wb)))) { w.ok = false; return false; }
		w.pos += static_cast<std::size_t>(wb);
	}
	if (const auto gs = core.collision_group_filter.groups(); !gs.empty()) {
		w.u32(kExtFilterMagic); w.u32(static_cast<uint32_t>(gs.size()));
		for (const auto &g : gs) {
			w.u32(g.group_id); w.u64(g.ignored_mask_lo); w.u32(static_cast<uint32_t>(g.ignored_hi.size()));
			for (uint32_t sg : g.ignored_hi.span()) w.u32(sg);
			w.u32(static_cast<uint32_t>(g.disabled_pairs.size()));
			for (uint64_t pk : g.disabled_pairs.span()) w.u64(pk);
		}
	}
	return w.ok && write_checkpoint_trailers(core, w.dst, w.cap, w.pos);
}

template <bool Apply>
[[nodiscard]] ErrorCode process_ext_meta(WorldCore &core, ExtReader &r) noexcept {
	for (soft::SoftBodySim &sb : core.soft_bodies.dense_span()) {
		uint32_t ec = 0u;
		if (!r.u32(ec)) return ErrorCode::InvalidArgument;
		const uint64_t mb64 = (static_cast<uint64_t>(ec) + 7u) >> 3u;
		if (mb64 > r.size - r.pos) return ErrorCode::InvalidArgument;
		const std::size_t mb = static_cast<std::size_t>(mb64);
		if constexpr (!Apply) {
			if (ec != sb.edge_count()) return ErrorCode::InvalidState;
			if ((ec & 7u) != 0u && mb > 0u && (r.src[r.pos + mb - 1u] >> (ec & 7u)) != 0u) return ErrorCode::InvalidArgument;
			r.pos += mb;
		} else {
			if (!sb.import_torn_mask(std::span<const uint8_t>(r.src + r.pos, mb), ec)) return ErrorCode::InvalidState;
			r.pos += mb;
		}
	}
	uint32_t gn = 0u;
	if (!r.u32(gn)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) { if (gn != core.gravity.source_count()) return ErrorCode::InvalidState; }
	for (uint32_t i = 0u; i < gn; ++i) {
		matter::SpacePos ctr{}; uint8_t act = 0u;
		if (!r.pos_r(ctr) || !r.u8(act)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (act > 1u || !fin_pos(ctr)) return ErrorCode::InvalidArgument;
		} else {
			(void)core.gravity.set_source_center(i, ctr);
			(void)core.gravity.set_source_active(i, act != 0u);
		}
	}
	math::SimdVec3 wind{}; uint32_t an = 0u;
	if (!r.v3(wind) || !r.u32(an)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (!fin_v3(wind)) return ErrorCode::InvalidArgument;
		if (an != static_cast<uint32_t>(core.air.aero_surfaces().size())) return ErrorCode::InvalidState;
	} else {
		core.air.set_ambient_wind(wind);
	}
	for (uint32_t i = 0u; i < an; ++i) {
		float d = 0.0f;
		if (!r.f32(d)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) { if (!fin_f(d)) return ErrorCode::InvalidArgument; }
		else { (void)core.air.set_aero_surface_deflection(i, d); }
	}
	for (fluid::WaterSolver &ws : core.waters.dense_span()) {
		uint32_t hn = 0u;
		if (!r.u32(hn)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) { if (hn != ws.hydro_surface_count()) return ErrorCode::InvalidState; }
		for (uint32_t hi = 0u; hi < hn; ++hi) {
			float d = 0.0f;
			if (!r.f32(d)) return ErrorCode::InvalidArgument;
			if constexpr (!Apply) { if (!fin_f(d)) return ErrorCode::InvalidArgument; }
			else { (void)ws.set_hydro_surface_deflection(hi, d); }
		}
	}
	uint32_t bn = 0u;
	if (!r.u32(bn)) return ErrorCode::InvalidArgument;
	auto &b = core.bodies;
	if constexpr (!Apply) { if (bn != static_cast<uint32_t>(b.size())) return ErrorCode::InvalidState; }
	for (uint32_t s = 0u; s < bn; ++s) {
		uint8_t mt = 0u, flags = 0u; ShapeHandle sh{}; uint32_t grp = 0u, subgrp = 0u, ov = 0u;
		if (!r.u8(mt) || !r.u8(flags) || !r.h(sh) || !r.u32(grp) || !r.u32(subgrp) || !r.u32(ov)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (mt > static_cast<uint8_t>(matter::MotionType::Dynamic) || (flags & ~0x03u) != 0u || (ov >> 24u) != 0u) return ErrorCode::InvalidArgument;
			if (mt == static_cast<uint8_t>(matter::MotionType::Static) && (flags & 2u) != 0u) return ErrorCode::InvalidState;
			if (sh.is_valid() && core.shapes.find(sh) == nullptr) return ErrorCode::InvalidState;
		} else {
			const BodyHandle bh = b.handle_at_slot(s);
			const float saved_slp = b.sleep_timers()[s];
			b.restore_motion_type_raw(s, static_cast<matter::MotionType>(mt));
			if (mt != static_cast<uint8_t>(matter::MotionType::Static) && (flags & 2u) != 0u) {
				(void)b.activate(bh);
				b.sleep_timers()[s] = saved_slp;
			}
			(void)b.set_shape(bh, sh);
			(void)b.set_collision_group_subgroup(bh, grp, subgrp);
			(void)b.set_is_sensor(bh, (flags & 1u) != 0u);
			(void)b.set_solver_overrides(bh, static_cast<uint8_t>(ov & 0xFFu),
				static_cast<uint8_t>((ov >> 8u) & 0xFFu), static_cast<uint8_t>((ov >> 16u) & 0xFFu));
		}
	}
	return ErrorCode::Ok;
}

template <bool Apply>
[[nodiscard]] ErrorCode process_trailing_tags(WorldCore &core, ExtReader &r) noexcept {
	uint32_t seen = 0u;
	while (r.pos < r.size) {
		uint32_t tag = 0u;
		if (!r.u32(tag)) return ErrorCode::InvalidArgument;
		if (tag == kExtAeroMagic) {
			if (seen & 1u) return ErrorCode::InvalidArgument;
			seen |= 1u;
			uint32_t n = 0u;
			if (!r.u32(n)) return ErrorCode::InvalidArgument;
			if constexpr (!Apply) { if (n != static_cast<uint32_t>(core.air.aero_surfaces().size())) return ErrorCode::InvalidState; }
			for (uint32_t i = 0u; i < n; ++i) {
				BodyHandle mb{}; fluid::AeroSurface s{}; float fv[14]{}; uint8_t sec2d = 0u;
				if (!r.h(mb) || !r.u32(s.body_slot) || !r.v3(s.local_cp) || !r.v3(s.local_normal) || !r.v3(s.local_chord_axis)) return ErrorCode::InvalidArgument;
				for (float &x : fv) if (!r.f32(x)) return ErrorCode::InvalidArgument;
				if (!r.u8(sec2d) || !r.u32(s.downwash_source_surface)) return ErrorCode::InvalidArgument;
				if constexpr (!Apply) {
					if (sec2d > 1u || !fin_v3(s.local_cp) || !fin_v3(s.local_normal) || !fin_v3(s.local_chord_axis) || fv[0] < 0.0f || fv[3] < 0.0f || fv[6] < 0.0f) return ErrorCode::InvalidArgument;
					for (float x : fv) if (!fin_f(x)) return ErrorCode::InvalidArgument;
					if (mb.is_valid() && !core.bodies.is_alive(mb)) return ErrorCode::InvalidState;
				} else {
					s.area = fv[0]; s.cl_slope = fv[1]; s.stall_angle_rad = fv[2]; s.cd0 = fv[3]; s.aspect_ratio = fv[4]; s.oswald_efficiency = fv[5]; s.cd_flat_plate = fv[6];
					s.control_deflection_rad = fv[7]; s.control_effectiveness = fv[8]; s.cm0 = fv[9]; s.chord_len = fv[10]; s.alpha0_rad = fv[11]; s.cmq = fv[12]; s.downwash_factor = fv[13];
					s.cl_slope_is_section_2d = (sec2d != 0u);
					s.body_slot = mb.is_valid() ? core.bodies.slot_of(mb) : kInvalidIndex;
					(void)core.air.set_aero_surface(i, s);
					AeroSurfaceMeta *fm = nullptr;
					for (AeroSurfaceMeta &m : core.aero_meta.span()) if (m.index == i) { fm = &m; break; }
					if (fm != nullptr) fm->body = mb; else if (mb.is_valid()) (void)core.aero_meta.try_push_back(AeroSurfaceMeta{i, mb});
				}
			}
		} else if (tag == kExtWakeMagic) {
			if (seen & 2u) return ErrorCode::InvalidArgument;
			seen |= 2u; uint32_t wb = 0u;
			if (!r.u32(wb) || wb > r.size - r.pos) return ErrorCode::InvalidArgument;
			const std::span<const uint8_t> payload(r.src + r.pos, wb);
			if constexpr (!Apply) {
				if (!core.has_atmosphere || !core.air.has_wake_grid()) return ErrorCode::InvalidState;
				if (const ErrorCode err = core.air.wake_grid().validate_checkpoint(payload); err != ErrorCode::Ok) return err;
			} else {
				if (const ErrorCode err = core.air.wake_grid_mut().import_checkpoint(payload); err != ErrorCode::Ok) return err;
				core.air.set_wake_grid_origin(core.air.wake_grid().origin());
			}
			r.pos += wb;
		} else if (tag == kExtFilterMagic) {
			if (seen & 4u) return ErrorCode::InvalidArgument;
			seen |= 4u; uint32_t gn = 0u;
			if (!r.u32(gn)) return ErrorCode::InvalidArgument;
			for (uint32_t i = 0u; i < gn; ++i) {
				uint32_t gid = 0u, hn = 0u, pn = 0u; uint64_t lo = 0ull;
			if (!r.u32(gid) || !r.u64(lo) || !r.u32(hn) || hn > (r.size - r.pos) / 4u) return ErrorCode::InvalidArgument;
			if constexpr (!Apply) { if (gid == 0u) return ErrorCode::InvalidArgument; r.pos += std::size_t{hn} * 4u; }
			else {
				if (!core.collision_group_filter.configure_group(gid, true).ok()) return ErrorCode::OutOfMemory;
				for (uint32_t b = 0u; b < 64u; ++b) if ((lo >> b) & 1ull) (void)core.collision_group_filter.set_ignore_subgroup(gid, b, true);
				for (uint32_t h = 0u; h < hn; ++h) { uint32_t sg = 0u; (void)r.u32(sg); if (!core.collision_group_filter.set_ignore_subgroup(gid, sg, true).ok()) return ErrorCode::OutOfMemory; }
			}
			if (!r.u32(pn) || pn > (r.size - r.pos) / 8u) return ErrorCode::InvalidArgument;
			if constexpr (!Apply) { r.pos += std::size_t{pn} * 8u; }
			else for (uint32_t p = 0u; p < pn; ++p) { uint64_t pk = 0ull; (void)r.u64(pk); if (!core.collision_group_filter.set_pair(gid, uint32_t(pk >> 32u), uint32_t(pk), false).ok()) return ErrorCode::OutOfMemory; }
			}
		} else if (const ErrorCode err = process_checkpoint_trailer_tag(core, tag, r.src, r.size, r.pos, seen, Apply); err != ErrorCode::Ok) { return err; }
	}
	return ErrorCode::Ok;
}

} // namespace

Result<uint64_t> compute_checkpoint_ext_bytes(const WorldCore &core) noexcept {
	uint64_t total = kExtHeaderBytes, prod = 0u;
	for (const soft::FemSolidSim &fem : core.fem_solids.dense_span()) {
		if (!checked_add(total, kFemHeaderBytes, total) ||
		    !checked_mul(fem.vertex_count(), kFemVertexBytes, prod) || !checked_add(total, prod, total) ||
		    !checked_mul(fem.tet_count(), kFemTetBytes, prod) || !checked_add(total, prod, total)) return ErrorCode::OutOfCapacity;
	}
	for (const soft::HairSim &hs : core.hairs.dense_span()) { if (!checked_add(total, kHairHeaderBytes, total) || !checked_mul(hs.vertex_count(), kHairVertexBytes, prod) || !checked_add(total, prod, total)) return ErrorCode::OutOfCapacity; }
	if (!checked_mul(core.thermal_rad.body_count(), kThermalBodyBytes, prod) || !checked_add(total, prod, total)) return ErrorCode::OutOfCapacity;
	for (const actors::VehicleController &vc : core.vehicles.dense_span()) { if (!checked_add(total, kVehicleHeaderBytes, total) || !checked_mul(vc.wheel_count(), kWheelStateBytes, prod) || !checked_add(total, prod, total)) return ErrorCode::OutOfCapacity; }
	if (!checked_mul(core.characters.count(), kCharacterStateBytes, prod) || !checked_add(total, prod, total)) return ErrorCode::OutOfCapacity;
	if (!checked_mul(core.constraints.size(), kConstraintExtBytes, prod) || !checked_add(total, prod, total)) return ErrorCode::OutOfCapacity;
	// BCK1 v5 trailer: sparse SdfVolume S2 sections + Metal 4 FP16 3D WaterSolver W2 sections.
	if (!checked_add(total, kV5TrailerHeaderBytes, total)) return ErrorCode::OutOfCapacity;
	for (const TerrainEntry &te : core.terrains.dense_span()) {
		if (te.sdf_payload == kInvalidIndex) continue;
		const geom::SdfVolume *sdf = core.shapes.sdf(te.sdf_payload);
		if (sdf == nullptr || !sdf->is_initialized()) return ErrorCode::InvalidState;
		const Result<uint64_t> sb = geom::compute_sdf_checkpoint_bytes(*sdf);
		if (!sb.ok()) return sb.error();
		if (!checked_add(total, kV5SectionEntryHeaderBytes, total) || !checked_add(total, sb.value(), total)) {
			return ErrorCode::OutOfCapacity;
		}
	}
	for (const fluid::WaterSolver &ws : core.waters.dense_span()) {
		if (!ws.has_3d_checkpoint_state()) continue;
		const Result<uint64_t> wb = fluid::compute_water_3d_checkpoint_bytes(ws);
		if (!wb.ok()) return wb.error();
		if (!checked_add(total, kV5SectionEntryHeaderBytes, total) || !checked_add(total, wb.value(), total)) {
			return ErrorCode::OutOfCapacity;
		}
	}
	// Optional v5 MET1 metadata trailer (soft torn edges, gravity sources, wind/deflections, body overrides).
	if (!checked_add(total, sizeof(uint32_t), total)) return ErrorCode::OutOfCapacity;
	for (const soft::SoftBodySim &sb : core.soft_bodies.dense_span()) {
		const uint64_t mb = (static_cast<uint64_t>(sb.edge_count()) + 7u) >> 3u;
		if (!checked_add(total, sizeof(uint32_t), total) || !checked_add(total, mb, total)) return ErrorCode::OutOfCapacity;
	}
	if (!checked_add(total, sizeof(uint32_t), total) ||
	    !checked_mul(core.gravity.source_count(), kMetaGravitySourceBytes, prod) || !checked_add(total, prod, total) ||
	    !checked_add(total, 3u * sizeof(float) + sizeof(uint32_t), total) ||
	    !checked_mul(core.air.aero_surface_count(), sizeof(float), prod) || !checked_add(total, prod, total)) {
		return ErrorCode::OutOfCapacity;
	}
	for (const fluid::WaterSolver &ws : core.waters.dense_span()) {
		if (!checked_add(total, sizeof(uint32_t), total) ||
		    !checked_mul(ws.hydro_surface_count(), sizeof(float), prod) || !checked_add(total, prod, total)) {
			return ErrorCode::OutOfCapacity;
		}
	}
	if (!checked_add(total, sizeof(uint32_t), total) ||
	    !checked_mul(core.bodies.size(), kMetaBodyOverrideBytes, prod) || !checked_add(total, prod, total)) {
		return ErrorCode::OutOfCapacity;
	}
	if (!core.air.aero_surfaces().empty() &&
	    (!checked_add(total, 2u * sizeof(uint32_t), total) || !checked_mul(core.air.aero_surfaces().size(), kAeroSurfaceBytes, prod) || !checked_add(total, prod, total))) return ErrorCode::OutOfCapacity;
	if (const uint64_t wb = (core.has_atmosphere && core.air.has_wake_grid()) ? core.air.wake_grid().checkpoint_byte_size() : 0u;
	    wb > 0u && (wb > std::numeric_limits<uint32_t>::max() || !checked_add(total, 2u * sizeof(uint32_t), total) || !checked_add(total, wb, total))) return ErrorCode::OutOfCapacity;
	if (const auto gs = core.collision_group_filter.groups(); !gs.empty()) {
		if (!checked_add(total, 2u * sizeof(uint32_t), total)) return ErrorCode::OutOfCapacity;
		for (const auto &g : gs) if (!checked_add(total, 20u, total) || !checked_mul(g.ignored_hi.size(), 4u, prod) || !checked_add(total, prod, total) || !checked_mul(g.disabled_pairs.size(), 8u, prod) || !checked_add(total, prod, total)) return ErrorCode::OutOfCapacity;
	}
	if (const ErrorCode err = add_checkpoint_trailer_bytes(core, total); err != ErrorCode::Ok) return err;
	return total;
}

bool write_checkpoint_ext(const WorldCore &core, uint8_t *dst, std::size_t cap, std::size_t &io_pos) noexcept {
	ExtWriter w{dst, cap, io_pos, true};
	w.u32(core.auto_ejecta_count);
	w.u32(static_cast<uint32_t>(core.fem_solids.size()));
	w.u32(static_cast<uint32_t>(core.hairs.size()));
	w.u32(static_cast<uint32_t>(core.thermal_rad.body_count()));
	w.u32(static_cast<uint32_t>(core.vehicles.size()));
	w.u32(core.characters.count());

	const auto fem_span = core.fem_solids.dense_span();
	for (std::size_t i = 0u; i < fem_span.size(); ++i) {
		const soft::FemSolidSim &fem = fem_span[i];
		const uint32_t vc = fem.vertex_count(), tc = fem.tet_count();
		w.h(core.fem_solids.handle_at(i)); w.pos_w(fem.origin()); w.u32(vc); w.u32(tc);
		const auto px = fem.pos_x(), py = fem.pos_y(), pz = fem.pos_z();
		const auto vx = fem.vel_x(), vy = fem.vel_y(), vz = fem.vel_z(), im = fem.inv_masses();
		for (uint32_t v = 0u; v < vc; ++v) { w.f32(px[v]); w.f32(py[v]); w.f32(pz[v]); w.f32(vx[v]); w.f32(vy[v]); w.f32(vz[v]); w.f32(im[v]); }
		for (const soft::FemTet &t : fem.tets()) {
			w.f32(t.plastic_strain);
			for (float m : t.dm_inv) w.f32(m);
			for (float q : t.rot_q) w.f32(q);
		}
	}
	const auto hair_span = core.hairs.dense_span();
	for (std::size_t i = 0u; i < hair_span.size(); ++i) {
		const soft::HairSim &hs = hair_span[i];
		const uint32_t vc = hs.vertex_count();
		w.h(core.hairs.handle_at(i)); w.pos_w(hs.origin()); w.u32(vc);
		for (uint32_t v = 0u; v < vc; ++v) { w.v3(hs.vertex_pos(v)); w.v3(hs.vertex_vel(v)); }
	}
	for (const fields::ThermalBodyDesc &tb : core.thermal_rad.bodies()) {
		w.h(tb.body); w.f64(tb.temperature_k);
	}
	const auto veh_span = core.vehicles.dense_span();
	for (std::size_t i = 0u; i < veh_span.size(); ++i) {
		const actors::VehicleController &vc = veh_span[i];
		w.h(core.vehicles.handle_at(i)); w.f32(vc.current_lean_angle_rad()); w.u32(vc.wheel_count());
		for (const actors::WheelState &ws : vc.wheel_states()) {
			w.u8(ws.grounded ? 1u : 0u); w.h(ws.ground_body); w.u32(ws.ground_slot);
			w.pos_w(ws.contact_point); w.v3(ws.contact_normal);
			w.f32(ws.suspension_len); w.f32(ws.prev_suspension_len); w.f32(ws.suspension_force);
			w.f32(ws.steer_angle_rad); w.f32(ws.omega); w.f32(ws.spin_angle_rad);
			w.f32(ws.long_slip); w.f32(ws.lat_slip_rad); w.f32(ws.force_long);
			w.f32(ws.force_lat); w.f32(ws.aligning_torque);
		}
	}
	const auto char_span = core.characters.characters();
	for (std::size_t i = 0u; i < char_span.size(); ++i) {
		const actors::CharacterVirtual &ch = char_span[i];
		const uint8_t flags = (ch.walked_stairs_last_step ? 1u : 0u) | (ch.up_override ? 2u : 0u) |
			(ch.zero_g ? 4u : 0u) | (ch.has_prev_ref_vel ? 8u : 0u);
		w.h(core.characters.handle_at(i)); w.pos_w(ch.position); w.d3(ch.velocity);
		w.u8(static_cast<uint8_t>(ch.ground_state)); w.h(ch.support_body); w.u32(ch.support_slot);
		w.pos_w(ch.ground_point); w.v3(ch.ground_normal); w.d3(ch.ground_velocity);
		w.u32(ch.ground_material); w.f32(ch.hardest_impact_speed); w.v3(ch.reaction_impulse);
		w.u8(flags); w.d3(ch.pending_force); w.d3(ch.pending_impulse);
		w.d3(ch.prev_ref_lin_vel); w.d3(ch.prev_ref_ang_vel); w.dq(ch.last_ref_rot);
	}
	for (const rigid::ConstraintEntry &e : core.constraints.dense_span()) {
		w.u8(e.desc.dof_motor_mask);
		for (uint32_t di = 0u; di < 6u; ++di) {
			const rigid::MotorSettings &ms = e.desc.dof_motors[di];
			w.u8(static_cast<uint8_t>(ms.mode)); w.f32(ms.target_velocity); w.f32(ms.target_position);
			w.f32(ms.kp); w.f32(ms.kd); w.f32(ms.max_force_torque);
		}
		w.f32(e.motor_linear_extra[0].total_lambda); w.f32(e.motor_linear_extra[1].total_lambda);
	}
	// BCK1 v5 trailer: sparse SdfVolume S2 sections + Metal 4 FP16 3D WaterSolver W2 sections.
	uint32_t sdf_n = 0u, w3d_n = 0u;
	const auto terrain_span = core.terrains.dense_span();
	for (const TerrainEntry &te : terrain_span) if (te.sdf_payload != kInvalidIndex) ++sdf_n;
	const auto water_span = core.waters.dense_span();
	for (const fluid::WaterSolver &ws : water_span) if (ws.has_3d_checkpoint_state()) ++w3d_n;
	w.u32(sdf_n); w.u32(w3d_n);
	for (std::size_t i = 0u; i < terrain_span.size() && w.ok; ++i) {
		const TerrainEntry &te = terrain_span[i];
		if (te.sdf_payload == kInvalidIndex) continue;
		const geom::SdfVolume *sdf = core.shapes.sdf(te.sdf_payload);
		if (sdf == nullptr || !sdf->is_initialized()) { w.ok = false; break; }
		w.h(core.terrains.handle_at(i));
		const std::size_t len_off = w.pos; w.u64(0u);
		if (!w.ok) break;
		const Result<uint64_t> written = geom::write_sdf_checkpoint(*sdf, std::span<uint8_t>(w.dst + w.pos, w.cap - w.pos));
		if (!written.ok() || written.value() > w.cap - w.pos) { w.ok = false; break; }
		const uint64_t n = written.value();
		std::memcpy(w.dst + len_off, &n, sizeof(n));
		w.pos += static_cast<std::size_t>(n);
	}
	for (std::size_t i = 0u; i < water_span.size() && w.ok; ++i) {
		const fluid::WaterSolver &ws = water_span[i];
		if (!ws.has_3d_checkpoint_state()) continue;
		w.h(core.waters.handle_at(i));
		const std::size_t len_off = w.pos; w.u64(0u);
		if (!w.ok) break;
		const Result<uint64_t> written = fluid::write_water_3d_checkpoint(ws, std::span<uint8_t>(w.dst + w.pos, w.cap - w.pos));
		if (!written.ok() || written.value() > w.cap - w.pos) { w.ok = false; break; }
		const uint64_t n = written.value();
		std::memcpy(w.dst + len_off, &n, sizeof(n));
		w.pos += static_cast<std::size_t>(n);
	}
	if (w.ok) (void)write_ext_meta(core, w);
	io_pos = w.pos;
	return w.ok;
}

ErrorCode validate_checkpoint_ext(
	const WorldCore &core, const uint8_t *src, std::size_t size, std::size_t &io_pos,
	uint32_t version, CheckpointExtPlans *out_plans) noexcept {
	if (version == 4u && has_unsupported_gpu_voxel_state(core)) return ErrorCode::UnsupportedOperation;
	ExtReader r{src, size, io_pos};
	if (const ErrorCode err = process_ext<false>(const_cast<WorldCore &>(core), r); err != ErrorCode::Ok) {
		io_pos = r.pos; return err;
	}
	if (out_plans != nullptr) { out_plans->sdf_plans.clear(); out_plans->water_plans.clear(); out_plans->meta_offset = 0u; out_plans->has_meta = false; out_plans->end_pos = r.pos; }
	if (version == 5u) {
		uint32_t sdf_n = 0u, w3d_n = 0u;
		if (!r.u32(sdf_n) || !r.u32(w3d_n)) { io_pos = r.pos; return ErrorCode::InvalidArgument; }
		const auto terrain_span = core.terrains.dense_span();
		uint32_t live_sdf_n = 0u;
		for (const TerrainEntry &te : terrain_span) if (te.sdf_payload != kInvalidIndex) ++live_sdf_n;
		if (sdf_n != live_sdf_n || w3d_n > core.waters.size()) { io_pos = r.pos; return ErrorCode::InvalidState; }
		for (std::size_t i = 0u; i < terrain_span.size(); ++i) {
			const TerrainEntry &te = terrain_span[i];
			if (te.sdf_payload == kInvalidIndex) continue;
			TerrainHandle th{}; uint64_t sec_len = 0u;
			if (!r.h(th) || !r.u64(sec_len) || sec_len > r.size - r.pos) { io_pos = r.pos; return ErrorCode::InvalidArgument; }
			if (th != core.terrains.handle_at(i)) { io_pos = r.pos; return ErrorCode::InvalidState; }
			const geom::SdfVolume *sdf = core.shapes.sdf(te.sdf_payload);
			if (sdf == nullptr || !sdf->is_initialized()) { io_pos = r.pos; return ErrorCode::InvalidState; }
			geom::SdfCheckpointPlan plan{};
			if (const ErrorCode err = geom::validate_sdf_checkpoint(std::span<const uint8_t>(r.src + r.pos, static_cast<std::size_t>(sec_len)), plan);
			    err != ErrorCode::Ok) { io_pos = r.pos; return err; }
			if (out_plans != nullptr) {
				if (const ErrorCode err = out_plans->sdf_plans.try_push_back(SdfCheckpointExtEntry{i, r.pos, static_cast<std::size_t>(sec_len), plan});
				    err != ErrorCode::Ok) { io_pos = r.pos; return err; }
			}
			r.pos += static_cast<std::size_t>(sec_len);
		}
		const auto water_span = core.waters.dense_span();
		std::size_t next_wi = 0u;
		for (uint32_t j = 0u; j < w3d_n; ++j) {
			FluidHandle fh{}; uint64_t sec_len = 0u;
			if (!r.h(fh) || !r.u64(sec_len) || sec_len > r.size - r.pos) { io_pos = r.pos; return ErrorCode::InvalidArgument; }
			std::size_t match_wi = water_span.size();
			for (std::size_t wi = next_wi; wi < water_span.size(); ++wi) {
				if (core.waters.handle_at(wi) == fh) { match_wi = wi; break; }
			}
			if (match_wi >= water_span.size()) { io_pos = r.pos; return ErrorCode::InvalidState; }
			if (const ErrorCode err = fluid::validate_water_3d_checkpoint(
			        water_span[match_wi], std::span<const uint8_t>(r.src + r.pos, static_cast<std::size_t>(sec_len)));
			    err != ErrorCode::Ok) { io_pos = r.pos; return err; }
			if (out_plans != nullptr) {
				if (const ErrorCode err = out_plans->water_plans.try_push_back(Water3dCheckpointExtEntry{match_wi, r.pos, static_cast<std::size_t>(sec_len)});
				    err != ErrorCode::Ok) { io_pos = r.pos; return err; }
			}
			next_wi = match_wi + 1u;
			r.pos += static_cast<std::size_t>(sec_len);
		}
		if (r.pos < r.size) {
			const std::size_t meta_off = r.pos;
			uint32_t magic = 0u;
			if (!r.u32(magic) || magic != kExtMetaMagic) { io_pos = r.pos; return ErrorCode::InvalidArgument; }
			if (const ErrorCode err = process_ext_meta<false>(const_cast<WorldCore &>(core), r); err != ErrorCode::Ok) { io_pos = r.pos; return err; }
			if (const ErrorCode err = process_trailing_tags<false>(const_cast<WorldCore &>(core), r); err != ErrorCode::Ok) { io_pos = r.pos; return err; }
			if (out_plans != nullptr) { out_plans->has_meta = true; out_plans->meta_offset = meta_off; }
		}
	}
	if (out_plans != nullptr) out_plans->end_pos = r.pos;
	io_pos = r.pos;
	return ErrorCode::Ok;
}

ErrorCode reserve_checkpoint_ext(WorldCore &core, const CheckpointExtPlans &plans) noexcept {
	const auto terrain_span = core.terrains.dense_span();
	for (const SdfCheckpointExtEntry &e : plans.sdf_plans.span()) {
		if (e.terrain_index >= terrain_span.size()) return ErrorCode::InvalidState;
		geom::SdfVolume *sdf = core.shapes.sdf_mut(terrain_span[e.terrain_index].sdf_payload);
		if (sdf == nullptr) return ErrorCode::InvalidState;
		if (const ErrorCode err = geom::reserve_sdf_checkpoint(*sdf, e.plan); err != ErrorCode::Ok) return err;
	}
	return core.aero_meta.try_reserve(core.air.aero_surface_count());
}

ErrorCode apply_checkpoint_ext(
	WorldCore &core, const uint8_t *src, std::size_t size, std::size_t &io_pos,
	uint32_t version, const CheckpointExtPlans *plans) noexcept {
	ExtReader r{src, size, io_pos};
	const ErrorCode err = process_ext<true>(core, r);
	if (err != ErrorCode::Ok) { io_pos = r.pos; return err; }
	if (version == 5u && plans != nullptr) {
		auto terrain_span = core.terrains.dense_span();
		for (const SdfCheckpointExtEntry &e : plans->sdf_plans.span()) {
			TerrainEntry &te = terrain_span[e.terrain_index];
			geom::SdfVolume *sdf = core.shapes.sdf_mut(te.sdf_payload);
			geom::apply_sdf_checkpoint(*sdf, std::span<const uint8_t>(src + e.blob_offset, e.blob_bytes), e.plan);
			core.shapes.refresh_bounds(te.sdf_shape);
		}
		auto water_span = core.waters.dense_span();
		std::size_t wp_idx = 0u;
		const auto wp_span = plans->water_plans.span();
		for (std::size_t wi = 0u; wi < water_span.size(); ++wi) {
			if (wp_idx < wp_span.size() && wp_span[wp_idx].water_index == wi) {
				const Water3dCheckpointExtEntry &we = wp_span[wp_idx++];
				fluid::apply_water_3d_checkpoint(water_span[wi], std::span<const uint8_t>(src + we.blob_offset, we.blob_bytes));
			} else if (water_span[wi].gpu_ready()) {
				fluid::clear_water_3d_state(water_span[wi]);
			}
		}
		if (plans->has_meta) {
			ExtReader mr{src, size, plans->meta_offset};
			uint32_t magic = 0u;
			if (!mr.u32(magic) || magic != kExtMetaMagic) { io_pos = mr.pos; return ErrorCode::InvalidArgument; }
			if (const ErrorCode merr = process_ext_meta<true>(core, mr); merr != ErrorCode::Ok) { io_pos = mr.pos; return merr; }
			core.collision_group_filter.clear();
			if (const ErrorCode terr = process_trailing_tags<true>(core, mr); terr != ErrorCode::Ok) { io_pos = mr.pos; return terr; }
		}
		io_pos = plans->end_pos;
		return ErrorCode::Ok;
	}
	io_pos = r.pos;
	return ErrorCode::Ok;
}

} // namespace boil::world

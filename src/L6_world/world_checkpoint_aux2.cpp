// Boil Physics Engine — Layer 6 Checkpoint v5 Extended State Trailer (AUX2)
// SPDX-License-Identifier: MIT

#include "L6_world/world_checkpoint_trailers.hpp"

#include <cmath>
#include <cstring>
#include <limits>

namespace boil::world {
namespace {

inline constexpr uint32_t kAux2Magic = 0x41555832u; // "AUX2"
inline constexpr uint64_t kHandleBytes = 2u * sizeof(uint32_t);
inline constexpr uint64_t kSpacePosBytes = 3u * sizeof(int64_t) + 3u * sizeof(double);
inline constexpr uint64_t kVehicleInputBytes = 6u * sizeof(float) + sizeof(uint8_t);
inline constexpr uint64_t kConstraintTelemetryBytes =
	sizeof(uint8_t) + (9u * 6u + 2u * 3u + 4u) * sizeof(float);
inline constexpr uint64_t kBodyThermalConfigBytes = sizeof(uint8_t) + 7u * sizeof(float);
inline constexpr uint64_t kSoftBreakHeaderBytes = sizeof(uint8_t) + sizeof(uint32_t);
inline constexpr uint64_t kAtmoDescBytes =
	6u * sizeof(uint8_t) + sizeof(uint32_t) + kHandleBytes + kSpacePosBytes +
	12u * sizeof(double) + 2u * (3u * sizeof(double)) + 3u * sizeof(float) + 3u * sizeof(float);
inline constexpr uint64_t kMatRollingSpinBytes = 2u * sizeof(float);

[[nodiscard]] bool checked_add(uint64_t a, uint64_t b, uint64_t &out) noexcept {
	if (b > std::numeric_limits<uint64_t>::max() - a) return false;
	out = a + b;
	return true;
}

[[nodiscard]] bool checked_mul(uint64_t a, uint64_t b, uint64_t &out) noexcept {
	if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
	out = a * b;
	return true;
}

[[nodiscard]] bool fin_f(float v) noexcept { return std::isfinite(v); }
[[nodiscard]] bool fin_d(double v) noexcept { return std::isfinite(v); }
[[nodiscard]] bool fin_v3(const math::SimdVec3 &v) noexcept {
	return fin_f(v.x()) && fin_f(v.y()) && fin_f(v.z());
}
[[nodiscard]] bool fin_d3(const math::SimdDVec3 &v) noexcept {
	return fin_d(v.x()) && fin_d(v.y()) && fin_d(v.z());
}

struct Aux2Writer {
	uint8_t *dst = nullptr;
	std::size_t cap = 0u;
	std::size_t pos = 0u;
	bool ok = true;

	void put(const void *s, std::size_t n) noexcept {
		if (!ok || n > cap - pos) { ok = false; return; }
		if (n > 0u) std::memcpy(dst + pos, s, n);
		pos += n;
	}
	void u8(uint8_t v) noexcept { put(&v, 1u); }
	void u32(uint32_t v) noexcept { put(&v, 4u); }
	void i64(int64_t v) noexcept { put(&v, 8u); }
	void f32(float v) noexcept { put(&v, 4u); }
	void f64(double v) noexcept { put(&v, 8u); }
	void f32_6(const float (&a)[6]) noexcept { for (uint32_t k = 0u; k < 6u; ++k) f32(a[k]); }
	void v3(const math::SimdVec3 &v) noexcept { f32(v.x()); f32(v.y()); f32(v.z()); }
	void d3(const math::SimdDVec3 &v) noexcept { f64(v.x()); f64(v.y()); f64(v.z()); }
	void spos(const matter::SpacePos &p) noexcept {
		i64(p.cx); i64(p.cy); i64(p.cz); f64(p.lx); f64(p.ly); f64(p.lz);
	}
	template <typename H> void handle(H h) noexcept { u32(h.index); u32(h.generation); }
};

struct Aux2Reader {
	const uint8_t *src = nullptr;
	std::size_t size = 0u;
	std::size_t pos = 0u;

	[[nodiscard]] bool get(void *d, std::size_t n) noexcept {
		if (n > size - pos) return false;
		if (n > 0u) std::memcpy(d, src + pos, n);
		pos += n;
		return true;
	}
	[[nodiscard]] bool u8(uint8_t &v) noexcept { return get(&v, 1u); }
	[[nodiscard]] bool u32(uint32_t &v) noexcept { return get(&v, 4u); }
	[[nodiscard]] bool i64(int64_t &v) noexcept { return get(&v, 8u); }
	[[nodiscard]] bool f32(float &v) noexcept { return get(&v, 4u); }
	[[nodiscard]] bool f64(double &v) noexcept { return get(&v, 8u); }
	[[nodiscard]] bool f32_6(float (&a)[6]) noexcept {
		for (uint32_t k = 0u; k < 6u; ++k) {
			if (!f32(a[k])) return false;
		}
		return true;
	}
	[[nodiscard]] bool v3(math::SimdVec3 &v) noexcept {
		float x = 0.0f, y = 0.0f, z = 0.0f;
		if (!f32(x) || !f32(y) || !f32(z)) return false;
		v = math::SimdVec3(x, y, z);
		return true;
	}
	[[nodiscard]] bool d3(math::SimdDVec3 &v) noexcept {
		double x = 0.0, y = 0.0, z = 0.0;
		if (!f64(x) || !f64(y) || !f64(z)) return false;
		v = math::SimdDVec3(x, y, z);
		return true;
	}
	[[nodiscard]] bool spos(matter::SpacePos &p) noexcept {
		int64_t cx = 0, cy = 0, cz = 0;
		double lx = 0.0, ly = 0.0, lz = 0.0;
		if (!i64(cx) || !i64(cy) || !i64(cz) || !f64(lx) || !f64(ly) || !f64(lz)) return false;
		p = matter::SpacePos{cx, cy, cz, lx, ly, lz};
		return true;
	}
	template <typename H> [[nodiscard]] bool handle(H &out) noexcept {
		uint32_t idx = 0u, gen = 0u;
		if (!u32(idx) || !u32(gen)) return false;
		out = H::make(idx, gen);
		return true;
	}
};

template <bool Apply>
[[nodiscard]] ErrorCode process_aux2(WorldCore &core, Aux2Reader &r) noexcept {
	// Section 1: Vehicle inputs.
	uint32_t veh_count = 0u;
	if (!r.u32(veh_count)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (veh_count != static_cast<uint32_t>(core.vehicles.size())) return ErrorCode::InvalidState;
	}
	if (veh_count > (r.size - r.pos) / kVehicleInputBytes) return ErrorCode::InvalidArgument;
	auto vehicles = core.vehicles.dense_span();
	for (uint32_t i = 0u; i < veh_count; ++i) {
		actors::VehicleInput inp{};
		uint8_t indep = 0u;
		if (!r.f32(inp.throttle) || !r.f32(inp.brake) || !r.f32(inp.steer) || !r.f32(inp.handbrake) ||
		    !r.f32(inp.left_track_throttle) || !r.f32(inp.right_track_throttle) || !r.u8(indep)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if (indep > 1u || !fin_f(inp.throttle) || !fin_f(inp.brake) || !fin_f(inp.steer) ||
			    !fin_f(inp.handbrake) || !fin_f(inp.left_track_throttle) || !fin_f(inp.right_track_throttle)) {
				return ErrorCode::InvalidArgument;
			}
		} else {
			inp.use_independent_tracks = (indep != 0u);
			vehicles[i].set_input(inp);
		}
	}

	// Section 2: Constraint per-DOF motor telemetry and peak/base accumulators.
	uint32_t con_count = 0u;
	if (!r.u32(con_count)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (con_count != static_cast<uint32_t>(core.constraints.size())) return ErrorCode::InvalidState;
	}
	if (con_count > (r.size - r.pos) / kConstraintTelemetryBytes) return ErrorCode::InvalidArgument;
	auto constraints = core.constraints.dense_span();
	for (uint32_t i = 0u; i < con_count; ++i) {
		uint8_t dof_solved = 0u;
		rigid::DofMotorTelemetry dt{};
		float work_sub[6]{}, work_base[6]{}, pos_work_base[6]{}, imp_base[6]{}, imp_sq_dt_base[6]{};
		math::SimdVec3 lin_imp_base{}, ang_imp_base{};
		float lin_mag_base = 0.0f, ang_mag_base = 0.0f, peak_force_n = 0.0f, peak_torque_nm = 0.0f;
		if (!r.u8(dof_solved) || !r.f32_6(dt.impulse) || !r.f32_6(dt.work_joules) ||
		    !r.f32_6(dt.positive_work_joules) || !r.f32_6(dt.impulse_sq_over_dt) ||
		    !r.f32_6(work_sub) || !r.f32_6(work_base) || !r.f32_6(pos_work_base) ||
		    !r.f32_6(imp_base) || !r.f32_6(imp_sq_dt_base) ||
		    !r.v3(lin_imp_base) || !r.v3(ang_imp_base) ||
		    !r.f32(lin_mag_base) || !r.f32(ang_mag_base) || !r.f32(peak_force_n) || !r.f32(peak_torque_nm)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if (dof_solved > 1u || !fin_v3(lin_imp_base) || !fin_v3(ang_imp_base) ||
			    !fin_f(lin_mag_base) || lin_mag_base < 0.0f || !fin_f(ang_mag_base) || ang_mag_base < 0.0f ||
			    !fin_f(peak_force_n) || peak_force_n < 0.0f || !fin_f(peak_torque_nm) || peak_torque_nm < 0.0f) {
				return ErrorCode::InvalidArgument;
			}
			for (uint32_t k = 0u; k < 6u; ++k) {
				if (!fin_f(dt.impulse[k]) || !fin_f(dt.work_joules[k]) ||
				    !fin_f(dt.positive_work_joules[k]) || dt.positive_work_joules[k] < 0.0f ||
				    !fin_f(dt.impulse_sq_over_dt[k]) || dt.impulse_sq_over_dt[k] < 0.0f ||
				    !fin_f(work_sub[k]) || !fin_f(work_base[k]) ||
				    !fin_f(pos_work_base[k]) || pos_work_base[k] < 0.0f ||
				    !fin_f(imp_base[k]) || !fin_f(imp_sq_dt_base[k]) || imp_sq_dt_base[k] < 0.0f) {
					return ErrorCode::InvalidArgument;
				}
			}
		} else {
			rigid::ConstraintEntry &e = constraints[i];
			dt.solved = (dof_solved != 0u);
			e.dof_telemetry = dt;
			for (uint32_t k = 0u; k < 6u; ++k) {
				e.dof_motor_work_substep[k] = work_sub[k];
				e.dof_motor_work_base[k] = work_base[k];
				e.dof_pos_motor_work_base[k] = pos_work_base[k];
				e.dof_imp_base[k] = imp_base[k];
				e.dof_imp_sq_dt_base[k] = imp_sq_dt_base[k];
			}
			e.lin_imp_base = lin_imp_base;
			e.ang_imp_base = ang_imp_base;
			e.lin_mag_base = lin_mag_base;
			e.ang_mag_base = ang_mag_base;
			e.peak_force_n = peak_force_n;
			e.peak_torque_nm = peak_torque_nm;
		}
	}

	// Section 3: Body thermal-ablation config.
	uint32_t body_count = 0u;
	if (!r.u32(body_count)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (body_count != static_cast<uint32_t>(core.bodies.size())) return ErrorCode::InvalidState;
	}
	if (body_count > (r.size - r.pos) / kBodyThermalConfigBytes) return ErrorCode::InvalidArgument;
	for (uint32_t i = 0u; i < body_count; ++i) {
		uint8_t enabled = 0u;
		float nose_r = 0.0f, area = 0.0f, abl_temp = 0.0f, heat_abl = 0.0f;
		float spec_heat = 0.0f, emis = 0.0f, min_dry = 0.0f;
		if (!r.u8(enabled) || !r.f32(nose_r) || !r.f32(area) || !r.f32(abl_temp) ||
		    !r.f32(heat_abl) || !r.f32(spec_heat) || !r.f32(emis) || !r.f32(min_dry)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if (enabled > 1u || !fin_f(nose_r) || nose_r < 0.0f || !fin_f(area) || area < 0.0f ||
			    !fin_f(abl_temp) || abl_temp < 0.0f || !fin_f(heat_abl) || heat_abl < 0.0f ||
			    !fin_f(spec_heat) || spec_heat < 0.0f || !fin_f(emis) || emis < 0.0f || emis > 1.0f ||
			    !fin_f(min_dry) || min_dry < 0.0f) {
				return ErrorCode::InvalidArgument;
			}
		} else {
			if (!core.bodies.set_thermal_ablation_params(
			        core.bodies.handle_at_slot(i), enabled != 0u, nose_r, area,
			        abl_temp, heat_abl, spec_heat, emis, min_dry)) {
				return ErrorCode::InvalidState;
			}
		}
	}

	// Section 4: Soft-body edge break_strain & has_breakable_edges.
	uint32_t soft_count = 0u;
	if (!r.u32(soft_count)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (soft_count != static_cast<uint32_t>(core.soft_bodies.size())) return ErrorCode::InvalidState;
	}
	auto sbs = core.soft_bodies.dense_span();
	core::AlignedBuffer<float, 16> strains;
	for (uint32_t i = 0u; i < soft_count; ++i) {
		soft::SoftBodySim &sb = sbs[i];
		uint8_t has_breakable = 0u;
		uint32_t edge_count = 0u;
		if (!r.u8(has_breakable) || !r.u32(edge_count)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (has_breakable > 1u) return ErrorCode::InvalidArgument;
			if (edge_count != sb.edge_count()) return ErrorCode::InvalidState;
		}
		if (edge_count > (r.size - r.pos) / sizeof(float)) return ErrorCode::InvalidArgument;
		if constexpr (Apply) {
			strains.clear();
			if (edge_count > 0u && strains.try_reserve(edge_count) != ErrorCode::Ok) {
				return ErrorCode::OutOfMemory;
			}
		}
		for (uint32_t e = 0u; e < edge_count; ++e) {
			float bs = 0.0f;
			if (!r.f32(bs)) return ErrorCode::InvalidArgument;
			if constexpr (!Apply) {
				if (!fin_f(bs) || bs < 0.0f) return ErrorCode::InvalidArgument;
			} else {
				(void)strains.try_push_back(bs);
			}
		}
		if constexpr (Apply) {
			const Result<void> res = sb.restore_edge_break_strains(strains.span(), has_breakable != 0u);
			if (!res.ok()) return res.error();
		}
	}

	// Section 5: Runtime Atmosphere desc, Water auto_added_mass, and MaterialTable rolling/spin friction.
	uint8_t has_atmo = 0u;
	if (!r.u8(has_atmo)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (has_atmo > 1u) return ErrorCode::InvalidArgument;
		if (has_atmo != (core.has_atmosphere ? 1u : 0u)) return ErrorCode::InvalidState;
	}
	if (has_atmo == 1u) {
		if (r.size - r.pos < kAtmoDescBytes) return ErrorCode::InvalidArgument;
		fluid::AtmosphereDesc d = core.air.desc();
		uint8_t sph = 0u, model = 0u, wake_proj = 0u, comp_drag = 0u, two_way = 0u, air_buoy = 0u;
		if (!r.u8(sph) || !r.u8(model) || !r.u8(wake_proj) || !r.u8(comp_drag) ||
		    !r.u8(two_way) || !r.u8(air_buoy) || !r.u32(d.wake_jacobi_iterations) ||
		    !r.handle(d.planet_frame) || !r.spos(d.planet_center) ||
		    !r.f64(d.sea_level_y) || !r.f64(d.planet_radius) || !r.f64(d.sea_level_density) ||
		    !r.f64(d.scale_height) || !r.f64(d.vacuum_cutoff_altitude) || !r.f64(d.sea_level_pressure) ||
		    !r.f64(d.gas_constant_r) || !r.f64(d.temperature_k) || !r.f64(d.adiabatic_index) ||
		    !r.f64(d.lapse_rate_k_per_m) || !r.f64(d.tropopause_altitude_m) || !r.f64(d.surface_gravity_m_s2) ||
		    !r.d3(d.planet_velocity) || !r.d3(d.planet_angular_velocity) ||
		    !r.v3(d.ambient_wind) || !r.f32(d.gust_strength) || !r.f32(d.gust_frequency) ||
		    !r.f32(d.default_magnus_coeff)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if (sph > 1u || model > static_cast<uint8_t>(fluid::AtmosphereModel::HydrostaticLapse) ||
			    wake_proj > 1u || comp_drag > 1u || two_way > 1u || air_buoy > 1u ||
			    !d.planet_center.is_finite() || !fin_d(d.sea_level_y) || std::abs(d.sea_level_y) > 1.0e15 ||
			    !fin_d(d.planet_radius) || (sph != 0u && d.planet_radius <= 0.0) ||
			    !fin_d(d.sea_level_density) || d.sea_level_density < 0.0 ||
			    !fin_d(d.scale_height) || d.scale_height <= 0.0 ||
			    !fin_d(d.vacuum_cutoff_altitude) || d.vacuum_cutoff_altitude <= 0.0 ||
			    !fin_d(d.sea_level_pressure) || d.sea_level_pressure < 0.0 ||
			    !fin_d(d.gas_constant_r) || d.gas_constant_r <= 0.0 ||
			    !fin_d(d.temperature_k) || d.temperature_k < 0.0 ||
			    !fin_d(d.adiabatic_index) || d.adiabatic_index <= 0.0 ||
			    !fin_d(d.lapse_rate_k_per_m) || d.lapse_rate_k_per_m < 0.0 ||
			    !fin_d(d.tropopause_altitude_m) || d.tropopause_altitude_m < 0.0 ||
			    !fin_d(d.surface_gravity_m_s2) || d.surface_gravity_m_s2 < 0.0 ||
			    !fin_d3(d.planet_velocity) || !fin_d3(d.planet_angular_velocity) ||
			    !fin_v3(d.ambient_wind) || !fin_f(d.gust_strength) || !fin_f(d.gust_frequency) ||
			    !fin_f(d.default_magnus_coeff) || d.default_magnus_coeff < 0.0f) {
				return ErrorCode::InvalidArgument;
			}
			if (d.planet_frame.is_valid() && !core.frames.is_alive(d.planet_frame)) {
				return ErrorCode::InvalidState;
			}
		} else {
			d.spherical = (sph != 0u);
			d.model = static_cast<fluid::AtmosphereModel>(model);
			d.enable_wake_pressure_projection = (wake_proj != 0u);
			d.enable_compressible_bluff_drag = (comp_drag != 0u);
			d.enable_two_way_wake_reaction = (two_way != 0u);
			d.enable_air_buoyancy = (air_buoy != 0u);
			core.air.restore_desc_in_place(d);
		}
	}

	uint32_t water_count = 0u;
	if (!r.u32(water_count)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (water_count != static_cast<uint32_t>(core.waters.size())) return ErrorCode::InvalidState;
	}
	if (water_count > r.size - r.pos) return ErrorCode::InvalidArgument;
	auto waters = core.waters.dense_span();
	for (uint32_t i = 0u; i < water_count; ++i) {
		uint8_t auto_am = 0u;
		if (!r.u8(auto_am)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (auto_am > 1u) return ErrorCode::InvalidArgument;
		} else {
			waters[i].set_auto_added_mass(auto_am != 0u);
		}
	}

	uint32_t mat_count = 0u;
	if (!r.u32(mat_count)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (mat_count != static_cast<uint32_t>(core.materials.size())) return ErrorCode::InvalidState;
	}
	if (mat_count > (r.size - r.pos) / kMatRollingSpinBytes) return ErrorCode::InvalidArgument;
	for (uint32_t id = 0u; id < mat_count; ++id) {
		float rolling = 0.0f, spin = 0.0f;
		if (!r.f32(rolling) || !r.f32(spin)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (!fin_f(rolling) || rolling < 0.0f || !fin_f(spin) || spin < 0.0f) {
				return ErrorCode::InvalidArgument;
			}
		} else {
			matter::PhysicsMaterial pm = core.materials.get(id);
			pm.friction_rolling = rolling;
			pm.friction_spin = spin;
			(void)core.materials.update_material(id, pm);
		}
	}
	return ErrorCode::Ok;
}

} // namespace

ErrorCode add_aux2_trailer_bytes(const WorldCore &core, uint64_t &io_total) noexcept {
	uint64_t prod = 0u;
	if (!checked_add(io_total, sizeof(uint32_t), io_total) ||
	    !checked_add(io_total, sizeof(uint32_t), io_total) ||
	    !checked_mul(core.vehicles.size(), kVehicleInputBytes, prod) ||
	    !checked_add(io_total, prod, io_total) ||
	    !checked_add(io_total, sizeof(uint32_t), io_total) ||
	    !checked_mul(core.constraints.size(), kConstraintTelemetryBytes, prod) ||
	    !checked_add(io_total, prod, io_total) ||
	    !checked_add(io_total, sizeof(uint32_t), io_total) ||
	    !checked_mul(core.bodies.size(), kBodyThermalConfigBytes, prod) ||
	    !checked_add(io_total, prod, io_total) ||
	    !checked_add(io_total, sizeof(uint32_t), io_total)) {
		return ErrorCode::OutOfCapacity;
	}
	for (const soft::SoftBodySim &sb : core.soft_bodies.dense_span()) {
		if (!checked_add(io_total, kSoftBreakHeaderBytes, io_total) ||
		    !checked_mul(sb.edge_count(), sizeof(float), prod) ||
		    !checked_add(io_total, prod, io_total)) {
			return ErrorCode::OutOfCapacity;
		}
	}
	if (!checked_add(io_total, sizeof(uint8_t), io_total)) return ErrorCode::OutOfCapacity;
	if (core.has_atmosphere && !checked_add(io_total, kAtmoDescBytes, io_total)) {
		return ErrorCode::OutOfCapacity;
	}
	if (!checked_add(io_total, sizeof(uint32_t), io_total) ||
	    !checked_mul(core.waters.size(), sizeof(uint8_t), prod) ||
	    !checked_add(io_total, prod, io_total) ||
	    !checked_add(io_total, sizeof(uint32_t), io_total) ||
	    !checked_mul(core.materials.size(), kMatRollingSpinBytes, prod) ||
	    !checked_add(io_total, prod, io_total)) {
		return ErrorCode::OutOfCapacity;
	}
	return ErrorCode::Ok;
}

bool write_aux2_trailer(
	const WorldCore &core, uint8_t *dst, std::size_t cap, std::size_t &io_pos) noexcept {
	Aux2Writer w{dst, cap, io_pos, true};
	w.u32(kAux2Magic);

	// Section 1: Vehicle inputs.
	w.u32(static_cast<uint32_t>(core.vehicles.size()));
	for (const actors::VehicleController &vc : core.vehicles.dense_span()) {
		const actors::VehicleInput &inp = vc.input();
		w.f32(inp.throttle);
		w.f32(inp.brake);
		w.f32(inp.steer);
		w.f32(inp.handbrake);
		w.f32(inp.left_track_throttle);
		w.f32(inp.right_track_throttle);
		w.u8(inp.use_independent_tracks ? 1u : 0u);
	}

	// Section 2: Constraint per-DOF motor telemetry and peak/base accumulators.
	w.u32(static_cast<uint32_t>(core.constraints.size()));
	for (const rigid::ConstraintEntry &e : core.constraints.dense_span()) {
		w.u8(e.dof_telemetry.solved ? 1u : 0u);
		w.f32_6(e.dof_telemetry.impulse);
		w.f32_6(e.dof_telemetry.work_joules);
		w.f32_6(e.dof_telemetry.positive_work_joules);
		w.f32_6(e.dof_telemetry.impulse_sq_over_dt);
		w.f32_6(e.dof_motor_work_substep);
		w.f32_6(e.dof_motor_work_base);
		w.f32_6(e.dof_pos_motor_work_base);
		w.f32_6(e.dof_imp_base);
		w.f32_6(e.dof_imp_sq_dt_base);
		w.v3(e.lin_imp_base);
		w.v3(e.ang_imp_base);
		w.f32(e.lin_mag_base);
		w.f32(e.ang_mag_base);
		w.f32(e.peak_force_n);
		w.f32(e.peak_torque_nm);
	}

	// Section 3: Body thermal-ablation config.
	const auto &b = core.bodies;
	const uint32_t body_count = static_cast<uint32_t>(b.size());
	const auto th_en = b.thermal_enabled_flags();
	const auto th_nr = b.nose_radii_m();
	const auto th_area = b.thermal_areas_m2();
	const auto th_temp = b.ablation_temps_k();
	const auto th_heat = b.heats_of_ablation();
	const auto th_cp = b.specific_heats_j_kg_k();
	const auto th_emis = b.emissivities();
	const auto th_dry = b.min_dry_masses_kg();
	w.u32(body_count);
	for (uint32_t i = 0u; i < body_count; ++i) {
		w.u8(th_en[i] != 0u ? 1u : 0u);
		w.f32(th_nr[i]);
		w.f32(th_area[i]);
		w.f32(th_temp[i]);
		w.f32(th_heat[i]);
		w.f32(th_cp[i]);
		w.f32(th_emis[i]);
		w.f32(th_dry[i]);
	}

	// Section 4: Soft-body edge break_strain & has_breakable_edges.
	w.u32(static_cast<uint32_t>(core.soft_bodies.size()));
	for (const soft::SoftBodySim &sb : core.soft_bodies.dense_span()) {
		w.u8(sb.has_breakable_edges() ? 1u : 0u);
		const auto edges = sb.edges_raw();
		w.u32(static_cast<uint32_t>(edges.size()));
		for (const soft::EdgeConstraint &ed : edges) {
			w.f32(ed.break_strain);
		}
	}

	// Section 5: Runtime Atmosphere desc, Water auto_added_mass, and MaterialTable rolling/spin friction.
	w.u8(core.has_atmosphere ? 1u : 0u);
	if (core.has_atmosphere) {
		const fluid::AtmosphereDesc &d = core.air.desc();
		w.u8(d.spherical ? 1u : 0u);
		w.u8(static_cast<uint8_t>(d.model));
		w.u8(d.enable_wake_pressure_projection ? 1u : 0u);
		w.u8(d.enable_compressible_bluff_drag ? 1u : 0u);
		w.u8(d.enable_two_way_wake_reaction ? 1u : 0u);
		w.u8(d.enable_air_buoyancy ? 1u : 0u);
		w.u32(d.wake_jacobi_iterations);
		w.handle(d.planet_frame);
		w.spos(d.planet_center);
		w.f64(d.sea_level_y);
		w.f64(d.planet_radius);
		w.f64(d.sea_level_density);
		w.f64(d.scale_height);
		w.f64(d.vacuum_cutoff_altitude);
		w.f64(d.sea_level_pressure);
		w.f64(d.gas_constant_r);
		w.f64(d.temperature_k);
		w.f64(d.adiabatic_index);
		w.f64(d.lapse_rate_k_per_m);
		w.f64(d.tropopause_altitude_m);
		w.f64(d.surface_gravity_m_s2);
		w.d3(d.planet_velocity);
		w.d3(d.planet_angular_velocity);
		w.v3(d.ambient_wind);
		w.f32(d.gust_strength);
		w.f32(d.gust_frequency);
		w.f32(d.default_magnus_coeff);
	}
	w.u32(static_cast<uint32_t>(core.waters.size()));
	for (const fluid::WaterSolver &ws : core.waters.dense_span()) {
		w.u8(ws.desc().auto_added_mass ? 1u : 0u);
	}
	const uint32_t mat_count = static_cast<uint32_t>(core.materials.size());
	w.u32(mat_count);
	for (uint32_t id = 0u; id < mat_count; ++id) {
		const matter::PhysicsMaterial &pm = core.materials.get(id);
		w.f32(pm.friction_rolling);
		w.f32(pm.friction_spin);
	}

	io_pos = w.pos;
	return w.ok;
}

ErrorCode process_aux2_trailer(
	WorldCore &core, const uint8_t *src, std::size_t size, std::size_t &io_pos, bool apply) noexcept {
	Aux2Reader r{src, size, io_pos};
	const ErrorCode err = apply ? process_aux2<true>(core, r) : process_aux2<false>(core, r);
	io_pos = r.pos;
	return err;
}

} // namespace boil::world

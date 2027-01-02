// Boil Physics Engine — Layer 6 Checkpoint v5 Extended State Trailer (AUX3)
// SPDX-License-Identifier: MIT

#include "L6_world/world_checkpoint_trailers.hpp"

#include <cmath>
#include <cstring>
#include <limits>

namespace boil::world {
namespace {

inline constexpr uint32_t kAux3Magic = 0x41555833u; // "AUX3"
inline constexpr uint64_t kHandleBytes = 2u * sizeof(uint32_t);
inline constexpr uint64_t kSpacePosBytes = 3u * sizeof(int64_t) + 3u * sizeof(double);
inline constexpr uint64_t kEmBodyBytes = kHandleBytes + 2u * sizeof(double) + 3u * sizeof(float);
inline constexpr uint64_t kEmRegionBytes = kSpacePosBytes + sizeof(double) + 2u * (3u * sizeof(double)) + sizeof(uint8_t);
inline constexpr uint64_t kHairHeaderBytes = 4u * sizeof(float) + sizeof(uint32_t);
inline constexpr uint64_t kHairSphereBytes = 4u * sizeof(float);
inline constexpr uint64_t kTerrainConfigBytes =
	(6u * sizeof(float) + sizeof(uint32_t)) + sizeof(uint8_t) +
	(6u * sizeof(double) + sizeof(uint32_t) + 2u * sizeof(float));
inline constexpr uint64_t kThermalBodyBytes = kHandleBytes + 9u * sizeof(double) + 3u * sizeof(float);
inline constexpr uint64_t kStarBytes = kSpacePosBytes + 2u * sizeof(double) + sizeof(uint8_t) + 3u * sizeof(double);
inline constexpr uint64_t kOccBytes = kSpacePosBytes + sizeof(double) + kHandleBytes;
inline constexpr uint64_t kLinkBytes = 2u * kHandleBytes + sizeof(double);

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

struct Aux3Writer {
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
	void v3(const math::SimdVec3 &v) noexcept { f32(v.x()); f32(v.y()); f32(v.z()); }
	void d3(const math::SimdDVec3 &v) noexcept { f64(v.x()); f64(v.y()); f64(v.z()); }
	void spos(const matter::SpacePos &p) noexcept {
		i64(p.cx); i64(p.cy); i64(p.cz); f64(p.lx); f64(p.ly); f64(p.lz);
	}
	template <typename H> void handle(H h) noexcept { u32(h.index); u32(h.generation); }
	void star(const fields::RadiationStarDesc &s) noexcept {
		spos(s.position); f64(s.luminosity_w); u8(s.is_directional ? 1u : 0u);
		d3(s.direction_unit); f64(s.directional_irradiance_w_m2);
	}
};

struct Aux3Reader {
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
	[[nodiscard]] bool star(fields::RadiationStarDesc &s, uint8_t &dir_flag) noexcept {
		if (!spos(s.position) || !f64(s.luminosity_w) || !u8(dir_flag) ||
		    !d3(s.direction_unit) || !f64(s.directional_irradiance_w_m2)) {
			return false;
		}
		s.is_directional = (dir_flag != 0u);
		return true;
	}
};

[[nodiscard]] bool valid_star(const fields::RadiationStarDesc &s, uint8_t dir_flag) noexcept {
	return dir_flag <= 1u && s.position.is_finite() &&
	       fin_d(s.luminosity_w) && s.luminosity_w >= 0.0 &&
	       fin_d3(s.direction_unit) &&
	       fin_d(s.directional_irradiance_w_m2) && s.directional_irradiance_w_m2 >= 0.0;
}

template <bool Apply>
[[nodiscard]] ErrorCode process_aux3(WorldCore &core, Aux3Reader &r) noexcept {
	// Section 1: Per-world ragdoll collision-group allocator.
	uint32_t next_rg = 0u;
	if (!r.u32(next_rg)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (next_rg < actors::RagdollRig::kReservedRagdollGroupBase) return ErrorCode::InvalidArgument;
	} else {
		core.next_ragdoll_collision_group = next_rg;
	}

	// Section 2: EmSolver (softening, bodies, field regions).
	double em_soft = 0.0;
	uint32_t em_body_count = 0u;
	if (!r.f64(em_soft) || !r.u32(em_body_count)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (!fin_d(em_soft) || em_soft <= 0.0) return ErrorCode::InvalidArgument;
	} else {
		core.em.clear();
		core.em.set_softening(em_soft);
	}
	if (em_body_count > (r.size - r.pos) / kEmBodyBytes) return ErrorCode::InvalidArgument;
	for (uint32_t i = 0u; i < em_body_count; ++i) {
		fields::EmBodyDesc eb{};
		if (!r.handle(eb.body) || !r.f64(eb.charge_c) || !r.v3(eb.magnetic_dipole_local) ||
		    !r.f64(eb.eddy_conductivity)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if (!eb.body.is_valid() || !fin_d(eb.charge_c) || !fin_v3(eb.magnetic_dipole_local) ||
			    !fin_d(eb.eddy_conductivity) || eb.eddy_conductivity < 0.0) {
				return ErrorCode::InvalidArgument;
			}
		} else {
			if (!core.em.set_body(eb)) return ErrorCode::OutOfMemory;
		}
	}
	uint32_t em_reg_count = 0u;
	if (!r.u32(em_reg_count)) return ErrorCode::InvalidArgument;
	if (em_reg_count > (r.size - r.pos) / kEmRegionBytes) return ErrorCode::InvalidArgument;
	for (uint32_t i = 0u; i < em_reg_count; ++i) {
		fields::EmFieldRegion reg{};
		uint8_t act = 0u;
		if (!r.spos(reg.center) || !r.f64(reg.radius_m) || !r.d3(reg.electric_e) ||
		    !r.d3(reg.magnetic_b) || !r.u8(act)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if (act > 1u || !reg.center.is_finite() || !fin_d(reg.radius_m) ||
			    !fin_d3(reg.electric_e) || !fin_d3(reg.magnetic_b)) {
				return ErrorCode::InvalidArgument;
			}
		} else {
			reg.active = (act != 0u);
			if (!core.em.add_field_region(reg)) return ErrorCode::OutOfMemory;
		}
	}

	// Section 3: HairSim wind & head/sphere colliders.
	uint32_t hair_count = 0u;
	if (!r.u32(hair_count)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (hair_count != static_cast<uint32_t>(core.hairs.size())) return ErrorCode::InvalidState;
	}
	auto hairs = core.hairs.dense_span();
	for (uint32_t i = 0u; i < hair_count; ++i) {
		math::SimdVec3 wind{};
		float air_rho = 0.0f;
		uint32_t sphere_count = 0u;
		if (!r.v3(wind) || !r.f32(air_rho) || !r.u32(sphere_count)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (!fin_v3(wind) || !fin_f(air_rho) || air_rho < 0.0f) return ErrorCode::InvalidArgument;
		} else {
			hairs[i].set_wind(wind, air_rho);
			hairs[i].clear_sphere_colliders();
		}
		if (sphere_count > (r.size - r.pos) / kHairSphereBytes) return ErrorCode::InvalidArgument;
		for (uint32_t s = 0u; s < sphere_count; ++s) {
			math::SimdVec3 c{};
			float rad = 0.0f;
			if (!r.v3(c) || !r.f32(rad)) return ErrorCode::InvalidArgument;
			if constexpr (!Apply) {
				if (!fin_v3(c) || !fin_f(rad) || rad < 0.0f) return ErrorCode::InvalidArgument;
			} else {
				const Result<void> sr = hairs[i].add_sphere_collider(c, rad);
				if (!sr.ok()) return sr.error();
			}
		}
	}

	// Section 4: TerrainEntry crater params & auto-ablation config.
	uint32_t terr_count = 0u;
	if (!r.u32(terr_count)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (terr_count != static_cast<uint32_t>(core.terrains.size())) return ErrorCode::InvalidState;
	}
	if (terr_count > (r.size - r.pos) / kTerrainConfigBytes) return ErrorCode::InvalidArgument;
	auto terrains = core.terrains.dense_span();
	for (uint32_t i = 0u; i < terr_count; ++i) {
		terrain::CraterParams cp{};
		uint8_t auto_abl = 0u;
		terrain::AblationConfig ac{};
		if (!r.f32(cp.energy_threshold_j) || !r.f32(cp.radius_scale) || !r.f32(cp.depth_ratio) ||
		    !r.f32(cp.rim_outer_factor) || !r.f32(cp.max_crater_radius) || !r.f32(cp.max_crater_depth) ||
		    !r.u32(cp.talus_relax_iters) || !r.u8(auto_abl) ||
		    !r.f64(ac.target_density_kg_m3) || !r.f64(ac.target_strength_pa) ||
		    !r.f64(ac.surface_gravity_m_s2) || !r.f64(ac.escape_velocity_m_s) ||
		    !r.f64(ac.kinetic_coupling_efficiency) || !r.f64(ac.peel_energy_threshold_j) ||
		    !r.u32(ac.max_ejecta_per_impact) || !r.f32(ac.min_chunk_radius_m) || !r.f32(ac.max_chunk_radius_m)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if (auto_abl > 1u || !fin_f(cp.energy_threshold_j) || cp.energy_threshold_j < 0.0f ||
			    !fin_f(cp.radius_scale) || cp.radius_scale < 0.0f ||
			    !fin_f(cp.depth_ratio) || cp.depth_ratio < 0.0f ||
			    !fin_f(cp.rim_outer_factor) || cp.rim_outer_factor < 0.0f ||
			    !fin_f(cp.max_crater_radius) || cp.max_crater_radius < 0.0f ||
			    !fin_f(cp.max_crater_depth) || cp.max_crater_depth < 0.0f ||
			    !fin_d(ac.target_density_kg_m3) || ac.target_density_kg_m3 <= 0.0 ||
			    !fin_d(ac.target_strength_pa) || ac.target_strength_pa < 0.0 ||
			    !fin_d(ac.surface_gravity_m_s2) || ac.surface_gravity_m_s2 < 0.0 ||
			    !fin_d(ac.escape_velocity_m_s) || ac.escape_velocity_m_s < 0.0 ||
			    !fin_d(ac.kinetic_coupling_efficiency) || ac.kinetic_coupling_efficiency < 0.0 ||
			    ac.kinetic_coupling_efficiency > 0.5 ||
			    !fin_d(ac.peel_energy_threshold_j) || ac.peel_energy_threshold_j < 0.0 ||
			    !fin_f(ac.min_chunk_radius_m) || ac.min_chunk_radius_m < 0.0f ||
			    !fin_f(ac.max_chunk_radius_m) || ac.max_chunk_radius_m < 0.0f) {
				return ErrorCode::InvalidArgument;
			}
		} else {
			terrains[i].params = cp;
			terrains[i].terrain.set_params(cp);
			terrains[i].terrain.set_auto_ablation(auto_abl != 0u, ac);
		}
	}

	// Section 5: ThermalRadiationSolver full mutable state & core.thermal_stars.
	uint32_t tb_count = 0u;
	if (!r.u32(tb_count)) return ErrorCode::InvalidArgument;
	if (tb_count > (r.size - r.pos) / kThermalBodyBytes) return ErrorCode::InvalidArgument;
	if constexpr (Apply) {
		core.thermal_rad.clear();
		core.thermal_stars.clear();
	}
	for (uint32_t i = 0u; i < tb_count; ++i) {
		fields::ThermalBodyDesc tb{};
		if (!r.handle(tb.body) || !r.f64(tb.heat_capacity_j_k) || !r.f64(tb.emissivity) ||
		    !r.f64(tb.absorptivity) || !r.f64(tb.reflectivity) || !r.f64(tb.radiative_area_m2) ||
		    !r.f64(tb.sail_area_m2) || !r.v3(tb.sail_normal_local) || !r.f64(tb.conductivity_w_k) ||
		    !r.f64(tb.temperature_k) || !r.f64(tb.skid_heating_fraction)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if (!tb.body.is_valid() || !fin_d(tb.heat_capacity_j_k) || tb.heat_capacity_j_k <= 0.0 ||
			    !fin_d(tb.emissivity) || !fin_d(tb.absorptivity) || !fin_d(tb.reflectivity) ||
			    !fin_d(tb.radiative_area_m2) || tb.radiative_area_m2 < 0.0 ||
			    !fin_d(tb.sail_area_m2) || tb.sail_area_m2 < 0.0 || !fin_v3(tb.sail_normal_local) ||
			    !fin_d(tb.conductivity_w_k) || tb.conductivity_w_k < 0.0 ||
			    !fin_d(tb.temperature_k) || !fin_d(tb.skid_heating_fraction)) {
				return ErrorCode::InvalidArgument;
			}
		} else {
			if (!core.thermal_rad.set_body(tb)) return ErrorCode::OutOfMemory;
		}
	}
	uint32_t star_count = 0u;
	if (!r.u32(star_count)) return ErrorCode::InvalidArgument;
	if (star_count > (r.size - r.pos) / kStarBytes) return ErrorCode::InvalidArgument;
	for (uint32_t i = 0u; i < star_count; ++i) {
		fields::RadiationStarDesc s{};
		uint8_t dir_flag = 0u;
		if (!r.star(s, dir_flag)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (!valid_star(s, dir_flag)) return ErrorCode::InvalidArgument;
		} else {
			if (!core.thermal_rad.add_star(s)) return ErrorCode::OutOfMemory;
		}
	}
	uint32_t occ_count = 0u;
	if (!r.u32(occ_count)) return ErrorCode::InvalidArgument;
	if (occ_count > (r.size - r.pos) / kOccBytes) return ErrorCode::InvalidArgument;
	for (uint32_t i = 0u; i < occ_count; ++i) {
		fields::EclipseOccluderDesc o{};
		if (!r.spos(o.center) || !r.f64(o.radius_m) || !r.handle(o.owner_body)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (!o.center.is_finite() || !fin_d(o.radius_m) || o.radius_m < 0.0) return ErrorCode::InvalidArgument;
		} else {
			if (!core.thermal_rad.add_occluder(o)) return ErrorCode::OutOfMemory;
		}
	}
	uint32_t link_count = 0u;
	if (!r.u32(link_count)) return ErrorCode::InvalidArgument;
	if (link_count > (r.size - r.pos) / kLinkBytes) return ErrorCode::InvalidArgument;
	for (uint32_t i = 0u; i < link_count; ++i) {
		fields::ThermalLinkDesc l{};
		if (!r.handle(l.body_a) || !r.handle(l.body_b) || !r.f64(l.conductance_w_k)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (!l.body_a.is_valid() || !l.body_b.is_valid() || l.body_a == l.body_b ||
			    !fin_d(l.conductance_w_k) || l.conductance_w_k < 0.0) {
				return ErrorCode::InvalidArgument;
			}
		} else {
			if (!core.thermal_rad.add_thermal_link(l)) return ErrorCode::OutOfMemory;
		}
	}
	uint32_t wstar_count = 0u;
	if (!r.u32(wstar_count)) return ErrorCode::InvalidArgument;
	if (wstar_count > (r.size - r.pos) / kStarBytes) return ErrorCode::InvalidArgument;
	for (uint32_t i = 0u; i < wstar_count; ++i) {
		fields::RadiationStarDesc s{};
		uint8_t dir_flag = 0u;
		if (!r.star(s, dir_flag)) return ErrorCode::InvalidArgument;
		if constexpr (!Apply) {
			if (!valid_star(s, dir_flag)) return ErrorCode::InvalidArgument;
		} else {
			if (core.thermal_stars.try_push_back(s) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
		}
	}
	return ErrorCode::Ok;
}

} // namespace

ErrorCode add_aux3_trailer_bytes(const WorldCore &core, uint64_t &io_total) noexcept {
	uint64_t prod = 0u;
	// Magic + next_ragdoll_collision_group + em_soft + em_body_count + em_reg_count +
	// hair_count + terr_count + tb_count + star_count + occ_count + link_count + wstar_count.
	const uint64_t fixed = 11u * sizeof(uint32_t) + sizeof(double);
	if (!checked_add(io_total, fixed, io_total) ||
	    !checked_mul(core.em.bodies().size(), kEmBodyBytes, prod) || !checked_add(io_total, prod, io_total) ||
	    !checked_mul(core.em.regions().size(), kEmRegionBytes, prod) || !checked_add(io_total, prod, io_total) ||
	    !checked_mul(core.terrains.size(), kTerrainConfigBytes, prod) || !checked_add(io_total, prod, io_total) ||
	    !checked_mul(core.thermal_rad.bodies().size(), kThermalBodyBytes, prod) || !checked_add(io_total, prod, io_total) ||
	    !checked_mul(core.thermal_rad.stars().size(), kStarBytes, prod) || !checked_add(io_total, prod, io_total) ||
	    !checked_mul(core.thermal_rad.occluders().size(), kOccBytes, prod) || !checked_add(io_total, prod, io_total) ||
	    !checked_mul(core.thermal_rad.links().size(), kLinkBytes, prod) || !checked_add(io_total, prod, io_total) ||
	    !checked_mul(core.thermal_stars.size(), kStarBytes, prod) || !checked_add(io_total, prod, io_total)) {
		return ErrorCode::OutOfCapacity;
	}
	for (const soft::HairSim &hs : core.hairs.dense_span()) {
		if (!checked_add(io_total, kHairHeaderBytes, io_total) ||
		    !checked_mul(hs.sphere_colliders().size(), kHairSphereBytes, prod) ||
		    !checked_add(io_total, prod, io_total)) {
			return ErrorCode::OutOfCapacity;
		}
	}
	return ErrorCode::Ok;
}

bool write_aux3_trailer(
	const WorldCore &core, uint8_t *dst, std::size_t cap, std::size_t &io_pos) noexcept {
	Aux3Writer w{dst, cap, io_pos, true};
	w.u32(kAux3Magic);
	w.u32(core.next_ragdoll_collision_group);

	w.f64(core.em.softening());
	const auto em_b = core.em.bodies();
	w.u32(static_cast<uint32_t>(em_b.size()));
	for (const fields::EmBodyDesc &eb : em_b) {
		w.handle(eb.body); w.f64(eb.charge_c); w.v3(eb.magnetic_dipole_local); w.f64(eb.eddy_conductivity);
	}
	const auto em_r = core.em.regions();
	w.u32(static_cast<uint32_t>(em_r.size()));
	for (const fields::EmFieldRegion &reg : em_r) {
		w.spos(reg.center); w.f64(reg.radius_m); w.d3(reg.electric_e); w.d3(reg.magnetic_b);
		w.u8(reg.active ? 1u : 0u);
	}

	w.u32(static_cast<uint32_t>(core.hairs.size()));
	for (const soft::HairSim &hs : core.hairs.dense_span()) {
		w.v3(hs.config().wind_vel);
		w.f32(hs.config().air_density);
		const auto sph = hs.sphere_colliders();
		w.u32(static_cast<uint32_t>(sph.size()));
		for (const soft::HairSphereCollider &sc : sph) {
			w.v3(sc.center); w.f32(sc.radius);
		}
	}

	w.u32(static_cast<uint32_t>(core.terrains.size()));
	for (const TerrainEntry &te : core.terrains.dense_span()) {
		const terrain::CraterParams &cp = te.params;
		w.f32(cp.energy_threshold_j); w.f32(cp.radius_scale); w.f32(cp.depth_ratio);
		w.f32(cp.rim_outer_factor); w.f32(cp.max_crater_radius); w.f32(cp.max_crater_depth);
		w.u32(cp.talus_relax_iters);
		w.u8(te.terrain.auto_ablation_enabled() ? 1u : 0u);
		const terrain::AblationConfig &ac = te.terrain.ablation_config();
		w.f64(ac.target_density_kg_m3); w.f64(ac.target_strength_pa);
		w.f64(ac.surface_gravity_m_s2); w.f64(ac.escape_velocity_m_s);
		w.f64(ac.kinetic_coupling_efficiency); w.f64(ac.peel_energy_threshold_j);
		w.u32(ac.max_ejecta_per_impact); w.f32(ac.min_chunk_radius_m); w.f32(ac.max_chunk_radius_m);
	}

	const auto tb_s = core.thermal_rad.bodies();
	w.u32(static_cast<uint32_t>(tb_s.size()));
	for (const fields::ThermalBodyDesc &tb : tb_s) {
		w.handle(tb.body); w.f64(tb.heat_capacity_j_k); w.f64(tb.emissivity); w.f64(tb.absorptivity);
		w.f64(tb.reflectivity); w.f64(tb.radiative_area_m2); w.f64(tb.sail_area_m2);
		w.v3(tb.sail_normal_local); w.f64(tb.conductivity_w_k); w.f64(tb.temperature_k);
		w.f64(tb.skid_heating_fraction);
	}
	const auto st_s = core.thermal_rad.stars();
	w.u32(static_cast<uint32_t>(st_s.size()));
	for (const fields::RadiationStarDesc &s : st_s) w.star(s);
	const auto oc_s = core.thermal_rad.occluders();
	w.u32(static_cast<uint32_t>(oc_s.size()));
	for (const fields::EclipseOccluderDesc &o : oc_s) { w.spos(o.center); w.f64(o.radius_m); w.handle(o.owner_body); }
	const auto lk_s = core.thermal_rad.links();
	w.u32(static_cast<uint32_t>(lk_s.size()));
	for (const fields::ThermalLinkDesc &l : lk_s) { w.handle(l.body_a); w.handle(l.body_b); w.f64(l.conductance_w_k); }
	w.u32(static_cast<uint32_t>(core.thermal_stars.size()));
	for (const fields::RadiationStarDesc &s : core.thermal_stars) w.star(s);

	io_pos = w.pos;
	return w.ok;
}

ErrorCode process_aux3_trailer(
	WorldCore &core, const uint8_t *src, std::size_t size, std::size_t &io_pos, bool apply) noexcept {
	Aux3Reader r{src, size, io_pos};
	const ErrorCode err = apply ? process_aux3<true>(core, r) : process_aux3<false>(core, r);
	io_pos = r.pos;
	return err;
}

} // namespace boil::world

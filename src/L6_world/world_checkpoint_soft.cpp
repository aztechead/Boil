// Boil Physics Engine — Layer 6 Checkpoint v5 Soft-Body Config/Collider/Bend Trailer (SFC1)
// SPDX-License-Identifier: MIT

#include "L6_world/world_checkpoint_trailers.hpp"

#include <cmath>
#include <cstring>
#include <limits>

namespace boil::world {
namespace {

inline constexpr uint32_t kSfc1Magic = 0x53464331u; // "SFC1"
inline constexpr uint64_t kSfc1HeaderBytes = 2u * sizeof(uint32_t);
// 2 u32 (substeps, iterations) + 15 scalar f32 + 1 SimdVec3 (3 f32) + 3 u8 flags.
inline constexpr uint64_t kSfc1FixedBytes =
	2u * sizeof(uint32_t) + 18u * sizeof(float) + 3u * sizeof(uint8_t);
inline constexpr uint64_t kSfc1RecordBaseBytes = kSfc1FixedBytes + 2u * sizeof(uint32_t);
inline constexpr uint64_t kSfc1SphereBytes = 3u * sizeof(float) + sizeof(float);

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
[[nodiscard]] bool fin_v3(const math::SimdVec3 &v) noexcept {
	return fin_f(v.x()) && fin_f(v.y()) && fin_f(v.z());
}

struct SoftTrailerWriter {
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
	void f32(float v) noexcept { put(&v, 4u); }
	void v3(const math::SimdVec3 &v) noexcept { f32(v.x()); f32(v.y()); f32(v.z()); }
};

struct SoftTrailerReader {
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
	[[nodiscard]] bool f32(float &v) noexcept { return get(&v, 4u); }
	[[nodiscard]] bool v3(math::SimdVec3 &v) noexcept {
		float x = 0.0f, y = 0.0f, z = 0.0f;
		if (!f32(x) || !f32(y) || !f32(z)) return false;
		v = math::SimdVec3(x, y, z);
		return true;
	}
};

template <bool Apply>
[[nodiscard]] ErrorCode process_sfc1(WorldCore &core, SoftTrailerReader &r) noexcept {
	uint32_t soft_count = 0u;
	if (!r.u32(soft_count)) return ErrorCode::InvalidArgument;
	if constexpr (!Apply) {
		if (soft_count != static_cast<uint32_t>(core.soft_bodies.size())) return ErrorCode::InvalidState;
	}
	auto sbs = core.soft_bodies.dense_span();
	core::AlignedBuffer<soft::SphereCollider, 16> spheres;
	core::AlignedBuffer<float, 16> bend_compliances;
	for (uint32_t i = 0u; i < soft_count; ++i) {
		soft::SoftBodySim &sb = sbs[i];
		soft::SoftBodyConfig cfg{};
		uint8_t has_floor = 0u, adiabatic_gas = 0u, has_water_surface = 0u;
		float gas_rest_vol_captured = 0.0f;
		if (!r.u32(cfg.substeps) || !r.u32(cfg.iterations) ||
		    !r.f32(cfg.linear_damping) || !r.f32(cfg.floor_y) || !r.u8(has_floor) ||
		    !r.f32(cfg.floor_restitution) || !r.f32(cfg.floor_friction) ||
		    !r.f32(cfg.pressure_pa) || !r.u8(adiabatic_gas) ||
		    !r.f32(cfg.gas_gamma) || !r.f32(cfg.gas_rest_volume) || !r.f32(cfg.gas_ambient_pressure_pa) ||
		    !r.v3(cfg.wind_vel) || !r.f32(cfg.air_density) || !r.f32(cfg.drag_coeff) ||
		    !r.u8(has_water_surface) || !r.f32(cfg.water_surface_y_local) ||
		    !r.f32(cfg.water_density) || !r.f32(cfg.water_drag) || !r.f32(cfg.buoyancy_volume_per_kg) ||
		    !r.f32(gas_rest_vol_captured)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if (cfg.substeps < 1u || cfg.substeps > 16u ||
			    cfg.iterations < 1u || cfg.iterations > 32u ||
			    has_floor > 1u || adiabatic_gas > 1u || has_water_surface > 1u ||
			    !fin_f(cfg.linear_damping) || cfg.linear_damping < 0.0f ||
			    !fin_f(cfg.floor_y) ||
			    !fin_f(cfg.floor_restitution) || cfg.floor_restitution < 0.0f ||
			    !fin_f(cfg.floor_friction) || cfg.floor_friction < 0.0f ||
			    !fin_f(cfg.pressure_pa) ||
			    !fin_f(cfg.gas_gamma) || cfg.gas_gamma <= 0.0f ||
			    !fin_f(cfg.gas_rest_volume) ||
			    !fin_f(cfg.gas_ambient_pressure_pa) || cfg.gas_ambient_pressure_pa < 0.0f ||
			    !fin_v3(cfg.wind_vel) ||
			    !fin_f(cfg.air_density) || cfg.air_density < 0.0f ||
			    !fin_f(cfg.drag_coeff) || cfg.drag_coeff < 0.0f ||
			    !fin_f(cfg.water_surface_y_local) ||
			    !fin_f(cfg.water_density) || cfg.water_density < 0.0f ||
			    !fin_f(cfg.water_drag) || cfg.water_drag < 0.0f ||
			    !fin_f(cfg.buoyancy_volume_per_kg) || cfg.buoyancy_volume_per_kg < 0.0f ||
			    !fin_f(gas_rest_vol_captured) || gas_rest_vol_captured < 0.0f) {
				return ErrorCode::InvalidArgument;
			}
		} else {
			cfg.gpu_vertex_threshold = sb.config().gpu_vertex_threshold;
			cfg.has_floor = (has_floor != 0u);
			cfg.adiabatic_gas = (adiabatic_gas != 0u);
			cfg.has_water_surface = (has_water_surface != 0u);
		}

		uint32_t sphere_count = 0u;
		if (!r.u32(sphere_count) || sphere_count > (r.size - r.pos) / kSfc1SphereBytes) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (Apply) {
			spheres.clear();
			if (sphere_count > 0u && spheres.try_reserve(sphere_count) != ErrorCode::Ok) {
				return ErrorCode::OutOfMemory;
			}
		}
		for (uint32_t s = 0u; s < sphere_count; ++s) {
			soft::SphereCollider sc{};
			if (!r.v3(sc.center) || !r.f32(sc.radius)) return ErrorCode::InvalidArgument;
			if constexpr (!Apply) {
				if (!fin_v3(sc.center) || !fin_f(sc.radius) || sc.radius < 0.0f) {
					return ErrorCode::InvalidArgument;
				}
			} else {
				(void)spheres.try_push_back(sc);
			}
		}

		uint32_t bend_count = 0u;
		if (!r.u32(bend_count) || bend_count > (r.size - r.pos) / sizeof(float)) {
			return ErrorCode::InvalidArgument;
		}
		if constexpr (!Apply) {
			if (bend_count != sb.bend_count()) return ErrorCode::InvalidState;
		} else {
			bend_compliances.clear();
			if (bend_count > 0u && bend_compliances.try_reserve(bend_count) != ErrorCode::Ok) {
				return ErrorCode::OutOfMemory;
			}
		}
		for (uint32_t b = 0u; b < bend_count; ++b) {
			float comp = 0.0f;
			if (!r.f32(comp)) return ErrorCode::InvalidArgument;
			if constexpr (!Apply) {
				if (!fin_f(comp) || comp < 0.0f) return ErrorCode::InvalidArgument;
			} else {
				(void)bend_compliances.try_push_back(comp);
			}
		}

		if constexpr (Apply) {
			const Result<void> sres = sb.restore_sphere_colliders(spheres.span());
			if (!sres.ok()) return sres.error();
			const Result<void> bres = sb.restore_bend_compliances(bend_compliances.span());
			if (!bres.ok()) return bres.error();
			sb.set_config(cfg);
			sb.set_gas_rest_volume_captured(gas_rest_vol_captured);
		}
	}
	return ErrorCode::Ok;
}

} // namespace

ErrorCode add_soft_config_trailer_bytes(const WorldCore &core, uint64_t &io_total) noexcept {
	if (core.soft_bodies.empty()) return ErrorCode::Ok;
	if (!checked_add(io_total, kSfc1HeaderBytes, io_total)) return ErrorCode::OutOfCapacity;
	uint64_t prod = 0u;
	for (const soft::SoftBodySim &sb : core.soft_bodies.dense_span()) {
		if (!checked_add(io_total, kSfc1RecordBaseBytes, io_total) ||
		    !checked_mul(sb.sphere_colliders().size(), kSfc1SphereBytes, prod) ||
		    !checked_add(io_total, prod, io_total) ||
		    !checked_mul(sb.bend_count(), sizeof(float), prod) ||
		    !checked_add(io_total, prod, io_total)) {
			return ErrorCode::OutOfCapacity;
		}
	}
	return ErrorCode::Ok;
}

bool write_soft_config_trailer(
	const WorldCore &core, uint8_t *dst, std::size_t cap, std::size_t &io_pos) noexcept {
	if (core.soft_bodies.empty()) return true;
	SoftTrailerWriter w{dst, cap, io_pos, true};
	w.u32(kSfc1Magic);
	w.u32(static_cast<uint32_t>(core.soft_bodies.size()));
	for (const soft::SoftBodySim &sb : core.soft_bodies.dense_span()) {
		const soft::SoftBodyConfig &cfg = sb.config();
		w.u32(cfg.substeps);
		w.u32(cfg.iterations);
		w.f32(cfg.linear_damping);
		w.f32(cfg.floor_y);
		w.u8(cfg.has_floor ? 1u : 0u);
		w.f32(cfg.floor_restitution);
		w.f32(cfg.floor_friction);
		w.f32(cfg.pressure_pa);
		w.u8(cfg.adiabatic_gas ? 1u : 0u);
		w.f32(cfg.gas_gamma);
		w.f32(cfg.gas_rest_volume);
		w.f32(cfg.gas_ambient_pressure_pa);
		w.v3(cfg.wind_vel);
		w.f32(cfg.air_density);
		w.f32(cfg.drag_coeff);
		w.u8(cfg.has_water_surface ? 1u : 0u);
		w.f32(cfg.water_surface_y_local);
		w.f32(cfg.water_density);
		w.f32(cfg.water_drag);
		w.f32(cfg.buoyancy_volume_per_kg);
		w.f32(sb.gas_rest_volume_captured());
		const auto spheres = sb.sphere_colliders();
		w.u32(static_cast<uint32_t>(spheres.size()));
		for (const soft::SphereCollider &sc : spheres) {
			w.v3(sc.center);
			w.f32(sc.radius);
		}
		const auto bends = sb.bends_raw();
		w.u32(static_cast<uint32_t>(bends.size()));
		for (const soft::BendConstraint &bc : bends) {
			w.f32(bc.compliance);
		}
	}
	io_pos = w.pos;
	return w.ok;
}

ErrorCode process_soft_config_trailer(
	WorldCore &core, const uint8_t *src, std::size_t size, std::size_t &io_pos, bool apply) noexcept {
	SoftTrailerReader r{src, size, io_pos};
	const ErrorCode err = apply ? process_sfc1<true>(core, r) : process_sfc1<false>(core, r);
	io_pos = r.pos;
	return err;
}

} // namespace boil::world

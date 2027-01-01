// Boil Physics Engine — Track 2 BCK1 v5 Lossless SDF (S2) & Metal 4 3D Water (W2) Proofs
// SPDX-License-Identifier: MIT

#include "third_party/doctest.h"

#include <boil/boil.hpp>

#include "L0_core/xxh3.hpp"
#include "L1_substrate/thermal_governor.hpp"
#include "L2_geometry/sdf_checkpoint.hpp"
#include "L2_geometry/sdf_volume.hpp"
#include "L5_domains/fluid/water_checkpoint.hpp"
#include "L5_domains/fluid/water_solver.hpp"
#include "L6_world/world_impl.hpp"

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <span>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

[[nodiscard]] double elapsed_us(Clock::time_point t0, Clock::time_point t1) noexcept {
	return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

[[nodiscard]] uint64_t fnv1a_64(std::span<const uint8_t> data) noexcept {
	uint64_t h = 0xCBF2'9CE4'8422'2325ull;
	for (const uint8_t b : data) {
		h ^= static_cast<uint64_t>(b);
		h *= 0x0000'0100'0000'01B3ull;
	}
	return h;
}

struct SplitMix64 {
	uint64_t s;
	explicit SplitMix64(uint64_t seed) noexcept : s(seed) {}
	uint64_t next() noexcept {
		uint64_t z = (s += 0x9E3779B97F4A7C15ull);
		z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
		z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
		return z ^ (z >> 31u);
	}
	float range(float lo, float hi) noexcept {
		return lo + (hi - lo) * (static_cast<float>(next() >> 40u) * (1.0f / 16777216.0f));
	}
};

struct ScopedWorld {
	boil::World *w = nullptr;
	explicit ScopedWorld(boil::Vec3d g = {0.0, -9.80665, 0.0}, bool gpu = false) {
		boil::WorldDesc wd{};
		wd.uniform_gravity = g;
		wd.enable_metal_gpu = gpu;
		wd.power_profile = gpu ? boil::PowerProfile::Performance : boil::PowerProfile::CpuOnly;
		wd.max_bodies = 256u;
		wd.max_contacts = 2048u;
		wd.metallib_path = gpu ? BOIL_TEST_METALLIB_PATH : nullptr;
		auto res = boil::World::create(wd);
		REQUIRE(res.ok());
		w = res.value();
	}
	~ScopedWorld() { boil::World::destroy(w); }
	boil::World *operator->() noexcept { return w; }
};

void patch_sdf_checksum(std::vector<uint8_t> &buf) noexcept {
	const uint64_t cs = boil::core::xxh3_64(
		std::span<const uint8_t>(buf.data() + boil::geom::kSdfCheckpointHeaderBytes,
		                         buf.size() - boil::geom::kSdfCheckpointHeaderBytes));
	std::memcpy(buf.data() + 8u, &cs, 8u);
}

void patch_water_checksum(std::vector<uint8_t> &buf) noexcept {
	const uint64_t cs = boil::core::xxh3_64(
		std::span<const uint8_t>(buf.data() + boil::fluid::kWaterCheckpointHeaderBytes,
		                         buf.size() - boil::fluid::kWaterCheckpointHeaderBytes));
	std::memcpy(buf.data() + 8u, &cs, 8u);
}

void patch_bck_checksum_v5(std::vector<uint8_t> &buf) noexcept {
	const uint64_t cs = boil::core::xxh3_64(std::span<const uint8_t>(buf.data() + 64u, buf.size() - 64u));
	std::memcpy(buf.data() + 12u, &cs, 8u);
}

[[nodiscard]] std::size_t uleb_len(const uint8_t *p, std::size_t max_n) noexcept {
	std::size_t n = 0u;
	while (n < max_n && (p[n] & 0x80u) != 0u) ++n;
	return (n < max_n) ? (n + 1u) : max_n;
}

[[nodiscard]] bool find_first_water3d_blob(const std::vector<uint8_t> &ck, std::size_t &out_off, std::size_t &out_len) noexcept {
	const uint32_t magic = boil::fluid::kWaterCheckpointMagic;
	for (std::size_t i = 64u; i + boil::fluid::kWaterCheckpointHeaderBytes <= ck.size(); ++i) {
		if (std::memcmp(ck.data() + i, &magic, 4u) == 0 && ck[i + 4u] == boil::fluid::kWaterCheckpointCodecW2) {
			uint64_t body_len = 0u;
			std::memcpy(&body_len, ck.data() + i + 24u, 8u);
			if (i + boil::fluid::kWaterCheckpointHeaderBytes + body_len <= ck.size()) {
				out_off = i;
				out_len = boil::fluid::kWaterCheckpointHeaderBytes + static_cast<std::size_t>(body_len);
				return true;
			}
		}
	}
	return false;
}

[[nodiscard]] bool find_first_sdf_blob(const std::vector<uint8_t> &ck, std::size_t &out_off, std::size_t &out_len) noexcept {
	const uint32_t magic = boil::geom::kSdfCheckpointMagic;
	for (std::size_t i = 64u; i + boil::geom::kSdfCheckpointHeaderBytes <= ck.size(); ++i) {
		if (std::memcmp(ck.data() + i, &magic, 4u) == 0 && ck[i + 4u] == boil::geom::kSdfCheckpointCodecS2) {
			uint64_t body_len = 0u;
			std::memcpy(&body_len, ck.data() + i + 24u, 8u);
			if (i + boil::geom::kSdfCheckpointHeaderBytes + body_len <= ck.size()) {
				out_off = i;
				out_len = boil::geom::kSdfCheckpointHeaderBytes + static_cast<std::size_t>(body_len);
				return true;
			}
		}
	}
	return false;
}

void build_cave_sdf(boil::geom::SdfVolume &sdf) {
	REQUIRE(sdf.init(0.25f, -1.0f, boil::math::SimdVec3::zero(), 7u).ok());
	auto pt = [](int i) noexcept -> boil::math::SimdVec3 {
		const float x = static_cast<float>(i) * 2.0f;
		return boil::math::SimdVec3(x, 2.5f * std::sin(0.11f * x), 4.0f * std::sin(0.07f * x + 0.5f));
	};
	for (int i = 0; i < 30; ++i) {
		const float r = 1.6f + 0.4f * std::sin(0.4f * static_cast<float>(i));
		(void)sdf.csg_subtract_capsule(pt(i), pt(i + 1), r);
	}
	// Branching shafts + spherical caverns + non-commutative unions
	(void)sdf.csg_subtract_capsule({10.0f, -4.0f, -10.0f}, {10.0f, 4.0f, 10.0f}, 1.8f);
	(void)sdf.csg_subtract_sphere({24.0f, 0.5f, 1.0f}, 4.5f);
	(void)sdf.csg_subtract_sphere({40.0f, -0.5f, -1.0f}, 4.0f);
	(void)sdf.csg_union_box({24.0f, -1.5f, 1.0f}, {1.2f, 1.8f, 1.2f});
	(void)sdf.csg_union_sphere({40.0f, 0.8f, -1.0f}, 1.1f);
	// 16 explicit Unloaded bricks
	for (int i = 0; i < 16; ++i) {
		const boil::geom::BrickCoord uc{6 + (i & 3), -1 + ((i >> 2) & 1), 4 + (i >> 3)};
		REQUIRE(sdf.set_brick_state(uc, boil::geom::OccupancyState::Unloaded).ok());
	}
	sdf.set_domain_bounds(boil::geom::LocalBounds{
		boil::math::SimdVec3(-4.0f, -8.0f, -12.0f),
		boil::math::SimdVec3(62.0f, 8.0f, 12.0f)});
}

} // namespace

TEST_SUITE("CheckpointSdfWater") {

TEST_CASE("Xxh3_64_CanonicalVectorsAndScalarNeonParity") {
	using boil::core::xxh3_64_neon;
	using boil::core::xxh3_64_scalar;

	auto hash_str = [](std::string_view sv, bool neon) noexcept {
		const std::span<const uint8_t> sp(reinterpret_cast<const uint8_t *>(sv.data()), sv.size());
		return neon ? xxh3_64_neon(sp) : xxh3_64_scalar(sp);
	};

	// Canonical XXH3-64 test vectors (seed = 0, default XXH3_kSecret)
	CHECK(hash_str("", false) == 0x2D06800538D394C2ull);
	CHECK(hash_str("", true) == 0x2D06800538D394C2ull);
	CHECK(hash_str("abc", false) == 0x78AF5F94892F3950ull);
	CHECK(hash_str("abc", true) == 0x78AF5F94892F3950ull);
	CHECK(hash_str("hello world", false) == 0xD447B1EA40E6988Bull);
	CHECK(hash_str("hello world", true) == 0xD447B1EA40E6988Bull);
	CHECK(hash_str("The quick brown fox jumps over the lazy dog", false) == 0xCE7D19A5418FB365ull);
	CHECK(hash_str("The quick brown fox jumps over the lazy dog", true) == 0xCE7D19A5418FB365ull);

	std::vector<uint8_t> data(1024u * 1024u);
	SplitMix64 rng(0xC0DE'5EEDull);
	for (std::size_t i = 0u; i < data.size(); i += 8u) {
		const uint64_t v = rng.next();
		std::memcpy(data.data() + i, &v, 8u);
	}
	static constexpr std::size_t kSizes[] = {
		0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 96, 97,
		128, 129, 239, 240, 241, 512, 1023, 1024, 1025, 2048, 4096, 65536, 262144, 1048576
	};
	for (const std::size_t n : kSizes) {
		const std::span<const uint8_t> sp(data.data(), n);
		CHECK(xxh3_64_scalar(sp, 0u) == xxh3_64_neon(sp, 0u));
		CHECK(xxh3_64_scalar(sp, 0x123456789ABCDEFull) == xxh3_64_neon(sp, 0x123456789ABCDEFull));
	}

	volatile uint64_t sink = 0u;
	const std::span<const uint8_t> mib(data.data(), data.size());
	const auto t0 = Clock::now();
	for (int i = 0; i < 8; ++i) sink ^= fnv1a_64(mib);
	const auto t1 = Clock::now();
	for (int i = 0; i < 64; ++i) sink ^= xxh3_64_neon(mib);
	const auto t2 = Clock::now();
	(void)sink;
	const double fnv_us = elapsed_us(t0, t1) / 8.0;
	const double xxh_us = elapsed_us(t1, t2) / 64.0;
	std::printf("[Track2 XXH3] 1 MiB: FNV-1a=%.1f us (%.2f GB/s) vs XXH3-64 NEON=%.1f us (%.2f GB/s, %.1fx)\n",
		fnv_us, (1048576.0 / 1.0e9) / (fnv_us * 1.0e-6),
		xxh_us, (1048576.0 / 1.0e9) / (xxh_us * 1.0e-6), fnv_us / xxh_us);
}

TEST_CASE("SdfS2_CaveRoundTrip_SpecialBits_And_WorldTunnelReplay") {
	using namespace boil::geom;
	SdfVolume src;
	build_cave_sdf(src);

	// Inject -0.0f, +0.0f, and smallest positive subnormal into a real Mixed brick.
	const BrickCoord probe_bc = src.world_to_brick({24.0f, 0.5f, 5.5f});
	REQUIRE(src.brick_state(probe_bc) == OccupancyState::Mixed);
	REQUIRE(SdfCheckpointAccess::set_voxel_bits(src, probe_bc, 10u, 0x80000000u)); // -0.0f
	REQUIRE(SdfCheckpointAccess::set_voxel_bits(src, probe_bc, 11u, 0x00000000u)); // +0.0f
	REQUIRE(SdfCheckpointAccess::set_voxel_bits(src, probe_bc, 12u, 0x00000001u)); // subnormal

	const uint64_t expected_sz = compute_sdf_checkpoint_bytes(src).value();
	std::vector<uint8_t> blob(static_cast<std::size_t>(expected_sz));
	const auto te0 = Clock::now();
	const uint64_t written = write_sdf_checkpoint(src, blob).value();
	const auto te1 = Clock::now();
	REQUIRE(written == expected_sz);

	const std::size_t raw_est = src.mixed_brick_count() * 2048u +
		(src.mixed_brick_count() + src.uniform_brick_count() + src.unloaded_brick_count()) * 13u + 72u;
	const double ratio = static_cast<double>(raw_est) / static_cast<double>(written);

	SdfVolume dst;
	SdfCheckpointPlan plan{};
	const auto ti0 = Clock::now();
	REQUIRE(validate_sdf_checkpoint(blob, plan) == boil::ErrorCode::Ok);
	REQUIRE(reserve_sdf_checkpoint(dst, plan) == boil::ErrorCode::Ok);
	apply_sdf_checkpoint(dst, blob, plan);
	const auto ti1 = Clock::now();

	std::printf("[Track2 SDF S2] mixed=%zu unif=%zu unld=%zu | %.2f KiB (%.2fx vs raw) | exp=%.1f us imp=%.1f us\n",
		src.mixed_brick_count(), src.uniform_brick_count(), src.unloaded_brick_count(),
		static_cast<double>(written) / 1024.0, ratio, elapsed_us(te0, te1), elapsed_us(ti0, ti1));

	CHECK(ratio >= 1.7);
	CHECK(SdfCheckpointAccess::canonical_hash(dst) == SdfCheckpointAccess::canonical_hash(src));
	CHECK(dst.has_domain_bounds() == src.has_domain_bounds());
	const LocalBounds dst_dom = dst.domain_bounds();
	const LocalBounds src_dom = src.domain_bounds();
	CHECK(std::memcmp(&dst_dom.min, &src_dom.min, sizeof(boil::math::SimdVec3)) == 0);
	CHECK(std::memcmp(&dst_dom.max, &src_dom.max, sizeof(boil::math::SimdVec3)) == 0);
	CHECK(dst.unloaded_brick_count() == 16u);
	CHECK(dst.revision() == src.revision());
	CHECK(SdfCheckpointAccess::voxel_bits(dst, probe_bc, 10u) == 0x80000000u);
	CHECK(SdfCheckpointAccess::voxel_bits(dst, probe_bc, 11u) == 0x00000000u);
	CHECK(SdfCheckpointAccess::voxel_bits(dst, probe_bc, 12u) == 0x00000001u);

	// Full-dirty resync flag consumed cleanly once.
	CHECK(dst.needs_full_dirty_resync());
	CHECK(dst.dirty_brick_count() == SdfCheckpointAccess::occupied_slots(dst));
	boil::core::AlignedBuffer<BrickCoord> dirty;
	const std::size_t drained = dst.consume_dirty_bricks(dirty);
	CHECK(drained == SdfCheckpointAccess::occupied_slots(dst));
	CHECK_FALSE(dst.needs_full_dirty_resync());
	CHECK(dst.dirty_brick_count() == 0u);

	// Bit-exact solid volume & 2,000 ray_cast hits.
	const LocalBounds qreg{boil::math::SimdVec3(-6.0f, -10.0f, -14.0f), boil::math::SimdVec3(64.0f, 10.0f, 14.0f)};
	CHECK(std::bit_cast<uint64_t>(dst.compute_solid_volume(qreg)) ==
	      std::bit_cast<uint64_t>(src.compute_solid_volume(qreg)));
	SplitMix64 rng(0x5DF2'7777ull);
	const LocalBounds ab = src.active_bounds();
	for (int i = 0; i < 2000; ++i) {
		const boil::math::SimdVec3 o(
			rng.range(ab.min.x() - 2.0f, ab.max.x() + 2.0f),
			rng.range(ab.min.y() - 2.0f, ab.max.y() + 2.0f),
			rng.range(ab.min.z() - 2.0f, ab.max.z() + 2.0f));
		boil::math::SimdVec3 d(rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f), rng.range(-1.0f, 1.0f));
		if (d.length_sq() < 1.0e-4f) d = boil::math::SimdVec3::unit_x();
		const Ray3f ray{o, d.normalized(), 60.0f};
		const RayHit a = src.ray_cast(ray), b = dst.ray_cast(ray);
		REQUIRE(a.hit == b.hit);
		REQUIRE(std::bit_cast<uint32_t>(a.t) == std::bit_cast<uint32_t>(b.t));
		REQUIRE(std::bit_cast<uint32_t>(a.normal.x()) == std::bit_cast<uint32_t>(b.normal.x()));
		REQUIRE(std::bit_cast<uint32_t>(a.normal.y()) == std::bit_cast<uint32_t>(b.normal.y()));
		REQUIRE(std::bit_cast<uint32_t>(a.normal.z()) == std::bit_cast<uint32_t>(b.normal.z()));
		REQUIRE(a.sub_shape.bits == b.sub_shape.bits);
		REQUIRE(a.material_id == b.material_id);
	}

	// Empty initialized SDF with custom domain bounds round-trip.
	SdfVolume empty_src, empty_dst;
	REQUIRE(empty_src.init(0.5f, 2.0f, {1.0f, 2.0f, 3.0f}, 9u).ok());
	empty_src.set_domain_bounds(LocalBounds{{-5.0f, -5.0f, -5.0f}, {5.0f, 5.0f, 5.0f}});
	const uint64_t esz = compute_sdf_checkpoint_bytes(empty_src).value();
	std::vector<uint8_t> eblob(static_cast<std::size_t>(esz));
	REQUIRE(write_sdf_checkpoint(empty_src, eblob).value() == esz);
	SdfCheckpointPlan eplan{};
	REQUIRE(validate_sdf_checkpoint(eblob, eplan) == boil::ErrorCode::Ok);
	REQUIRE(reserve_sdf_checkpoint(empty_dst, eplan) == boil::ErrorCode::Ok);
	apply_sdf_checkpoint(empty_dst, eblob, eplan);
	CHECK(SdfCheckpointAccess::canonical_hash(empty_dst) == SdfCheckpointAccess::canonical_hash(empty_src));

	// Bit-exact 60-step World physics replay with 8 spheres rolling inside a carved terrain tunnel.
	{
		ScopedWorld w;
		boil::TerrainDesc td{};
		td.origin = boil::WorldPos::from_meters(-16.0, 0.0, -16.0);
		td.width = 32u; td.height = 32u; td.cell_scale = {1.0f, 1.0f, 1.0f};
		td.attach_sdf_layer = true; td.sdf_voxel_size = 0.5f;
		const auto th = w->create_terrain(td).value();
		REQUIRE(w->carve_terrain_tunnel(
			th, boil::WorldPos::from_meters(-10.0, -3.0, 0.0),
			boil::WorldPos::from_meters(10.0, -5.0, 0.0), 2.2f).ok());

		const auto sph = w->create_sphere_shape(0.4f).value();
		std::vector<boil::BodyHandle> balls;
		for (int i = 0; i < 8; ++i) {
			boil::BodyDesc bd{};
			bd.shape = sph; bd.mass = 2.0f; bd.motion_type = boil::MotionType::Dynamic;
			bd.position = boil::WorldPos::from_meters(-8.0 + 0.9 * i, -3.2 - 0.08 * i, (i & 1 ? 0.35 : -0.35));
			bd.linear_velocity = {2.5, 0.0, (i & 1 ? -0.4 : 0.4)};
			balls.push_back(w->create_body(bd).value());
		}
		for (int i = 0; i < 10; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const uint32_t ck_sz = w->export_checkpoint({}).value();
		std::vector<uint8_t> ck(ck_sz);
		REQUIRE(w->export_checkpoint(ck).value() == ck_sz);
		uint32_t ver = 0u, rsv = 0u;
		std::memcpy(&ver, ck.data() + 4u, 4u);
		std::memcpy(&rsv, ck.data() + 60u, 4u);
		CHECK(ver == 5u);
		CHECK(rsv == 0u);

		for (int i = 0; i < 60; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const uint64_t ref_hash = w->state_hash();
		std::vector<boil::WorldPos> ref_pos;
		for (auto b : balls) ref_pos.push_back(w->get_body_pose(b).value().position);

		// Mutate further, rewind, replay 60 steps.
		for (int i = 0; i < 20; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		REQUIRE(w->import_checkpoint(ck).ok());
		for (int i = 0; i < 60; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		CHECK(w->state_hash() == ref_hash);
		for (std::size_t i = 0u; i < balls.size(); ++i) {
			const auto p = w->get_body_pose(balls[i]).value().position;
			CHECK(p.cell_x == ref_pos[i].cell_x);
			CHECK(p.cell_y == ref_pos[i].cell_y);
			CHECK(p.cell_z == ref_pos[i].cell_z);
			CHECK(p.local_x == ref_pos[i].local_x);
			CHECK(p.local_y == ref_pos[i].local_y);
			CHECK(p.local_z == ref_pos[i].local_z);
		}
	}
}

TEST_CASE("SdfVolume_Bug10_OomNoPhantomVolumeOrRevisionBump") {
	using namespace boil::geom;
	// 1. Slot insertion OOM (partial-brick mixed & full-brick uniform collapse)
	{
		SdfVolume vol;
		REQUIRE(vol.init(0.25f, -1.0f, boil::math::SimdVec3::zero()).ok());
		const uint64_t rev0 = vol.revision();
		SdfCheckpointAccess::set_oom_inject(vol, 1u);
		const double dv_partial = vol.csg_subtract_sphere({1.0f, 1.0f, 1.0f}, 0.8f);
		const double dv_full = vol.csg_subtract_sphere({10.0f, 10.0f, 10.0f}, 5.0f);
		SdfCheckpointAccess::set_oom_inject(vol, 0u);
		CHECK(dv_partial == 0.0);
		CHECK(dv_full == 0.0);
		CHECK(vol.revision() == rev0);
		CHECK(vol.dirty_brick_count() == 0u);
		CHECK(vol.mixed_brick_count() == 0u);
		CHECK(vol.uniform_brick_count() == 0u);
	}
	// 2. Brick pool allocation OOM (also verifies zero m_uniform_brick_count underflow!)
	{
		SdfVolume vol;
		REQUIRE(vol.init(0.25f, -1.0f, boil::math::SimdVec3::zero()).ok());
		const uint64_t rev0 = vol.revision();
		SdfCheckpointAccess::set_oom_inject(vol, 2u);
		const double dv = vol.csg_subtract_sphere({1.0f, 1.0f, 1.0f}, 0.8f);
		SdfCheckpointAccess::set_oom_inject(vol, 0u);
		CHECK(dv == 0.0);
		CHECK(vol.revision() == rev0);
		CHECK(vol.dirty_brick_count() == 0u);
		CHECK(vol.mixed_brick_count() == 0u);
		CHECK(vol.uniform_brick_count() == 0u);
	}
}

TEST_CASE("WaterW2_LiveMetal4_EvenAndOddJacobi_And_WorldRoundTrip") {
	using namespace boil::fluid;
	const auto perf = boil::substrate::compute_adaptive_budget(
		boil::substrate::ThermalLevel::Nominal, false, boil::substrate::PowerMode::Performance, true);

	auto run_direct = [&](uint32_t dx, uint32_t dy, uint32_t dz, uint32_t jacobi, int ckpt_step, const char *tag) {
		WaterVolumeDesc desc{};
		desc.cell_size = 0.25f;
		desc.dim_x = dx; desc.dim_y = dy; desc.dim_z = dz;
		desc.viscosity = 0.02f; desc.jacobi_iterations = jacobi; desc.enable_3d_gpu = true;

		WaterSolver ref;
		REQUIRE(ref.init(desc, nullptr, BOIL_TEST_METALLIB_PATH).ok());
		REQUIRE(ref.gpu_ready());
		REQUIRE(ref.inject_3d_velocity_impulse(dx / 2u, dy / 2u, dz / 2u, 4.0f, {5.0f, 2.5f, -2.0f}, 1.0f).ok());
		for (int s = 0; s < ckpt_step; ++s) REQUIRE(ref.step_3d_gpu(1.0f / 60.0f, perf).ok());

		const uint64_t expected_sz = compute_water_3d_checkpoint_bytes(ref).value();
		std::vector<uint8_t> blob(static_cast<std::size_t>(expected_sz));
		const auto te0 = Clock::now();
		const uint64_t written = write_water_3d_checkpoint(ref, blob).value();
		const auto te1 = Clock::now();
		REQUIRE(written == expected_sz);
		const bool expect_p_in_b = ((static_cast<uint64_t>(ckpt_step) * jacobi) & 1u) != 0u;
		CHECK(ref.last_p_in_b() == expect_p_in_b);

		WaterSolver rep;
		REQUIRE(rep.init(desc, nullptr, BOIL_TEST_METALLIB_PATH).ok());
		const auto ti0 = Clock::now();
		REQUIRE(validate_water_3d_checkpoint(rep, blob) == boil::ErrorCode::Ok);
		apply_water_3d_checkpoint(rep, blob);
		const auto ti1 = Clock::now();
		CHECK(rep.last_p_in_b() == expect_p_in_b);
		CHECK(WaterCheckpointAccess::state_hash_3d(rep) == WaterCheckpointAccess::state_hash_3d(ref));

		for (int s = 0; s < 8; ++s) {
			REQUIRE(ref.step_3d_gpu(1.0f / 60.0f, perf).ok());
			REQUIRE(rep.step_3d_gpu(1.0f / 60.0f, perf).ok());
		}

		const std::size_t vox = static_cast<std::size_t>(dx) * dy * dz;
		CHECK(std::memcmp(WaterCheckpointAccess::vel_a(ref), WaterCheckpointAccess::vel_a(rep), vox * 8u) == 0);
		CHECK(std::memcmp(WaterCheckpointAccess::active_p(ref), WaterCheckpointAccess::active_p(rep), vox * 2u) == 0);
		CHECK(std::memcmp(WaterCheckpointAccess::div(ref), WaterCheckpointAccess::div(rep), vox * 2u) == 0);

		float r_pre = 0.0f, r_post = 0.0f, r_max = 0.0f, p_pre = 0.0f, p_post = 0.0f, p_max = 0.0f;
		uint32_t r_bad = 0u, p_bad = 0u;
		REQUIRE(ref.measure_3d_divergence(r_pre, r_post, r_max, r_bad).ok());
		REQUIRE(rep.measure_3d_divergence(p_pre, p_post, p_max, p_bad).ok());
		CHECK(r_bad == 0u); CHECK(p_bad == 0u);
		CHECK(std::bit_cast<uint32_t>(p_pre) == std::bit_cast<uint32_t>(r_pre));
		CHECK(std::bit_cast<uint32_t>(p_post) == std::bit_cast<uint32_t>(r_post));
		CHECK(std::bit_cast<uint32_t>(p_max) == std::bit_cast<uint32_t>(r_max));

		const double raw_mib = static_cast<double>(vox * 10u) / (1024.0 * 1024.0);
		const double enc_mib = static_cast<double>(written) / (1024.0 * 1024.0);
		std::printf("[Track2 Water W2] %s j=%u t=%d p_in_b=%d | %.3f MiB (%.2fx vs raw) | exp=%.1f us imp=%.1f us | 0-bit-diff\n",
			tag, jacobi, ckpt_step, expect_p_in_b ? 1 : 0, enc_mib, raw_mib / enc_mib,
			elapsed_us(te0, te1), elapsed_us(ti0, ti1));
	};

	run_direct(64u, 64u, 64u, 8u, 2, "64^3");
	run_direct(64u, 64u, 64u, 8u, 8, "64^3");
	run_direct(64u, 64u, 64u, 7u, 7, "64^3"); // odd jacobi, p_in_b == true!
	run_direct(64u, 64u, 64u, 7u, 8, "64^3");
	run_direct(128u, 64u, 128u, 8u, 2, "128x64x128");
	run_direct(128u, 64u, 128u, 7u, 7, "128x64x128");
	run_direct(13u, 11u, 7u, 5u, 3, "13x11x7_partial"); // non-multiple of 8x8x4

	// Special FP16 bit-pattern preservation: -0.0h (0x8000), +0.0h (0x0000), subnormals (0x0001, 0x8001).
	{
		WaterVolumeDesc desc{}; desc.dim_x = 16u; desc.dim_y = 16u; desc.dim_z = 8u; desc.enable_3d_gpu = true;
		WaterSolver src, dst;
		REQUIRE(src.init(desc, nullptr, BOIL_TEST_METALLIB_PATH).ok());
		REQUIRE(dst.init(desc, nullptr, BOIL_TEST_METALLIB_PATH).ok());
		REQUIRE(src.inject_3d_velocity_impulse(8u, 8u, 4u, 2.0f, {0.0f, 0.0f, 0.0f}, 0.0f).ok());
		uint16_t *va = WaterCheckpointAccess::vel_a_mut(src);
		uint16_t *pa = WaterCheckpointAccess::active_p_mut(src);
		va[0] = 0x8000u; va[1] = 0x0000u; va[2] = 0x0001u; va[3] = 0x8001u;
		pa[0] = 0x8000u; pa[1] = 0x0001u; pa[2] = 0x8001u; pa[3] = 0x0000u;
		const uint64_t sz = compute_water_3d_checkpoint_bytes(src).value();
		std::vector<uint8_t> blob(static_cast<std::size_t>(sz));
		REQUIRE(write_water_3d_checkpoint(src, blob).value() == sz);
		REQUIRE(validate_water_3d_checkpoint(dst, blob) == boil::ErrorCode::Ok);
		apply_water_3d_checkpoint(dst, blob);
		const uint16_t *rva = WaterCheckpointAccess::vel_a(dst);
		const uint16_t *rpa = WaterCheckpointAccess::active_p(dst);
		CHECK(rva[0] == 0x8000u); CHECK(rva[1] == 0x0000u); CHECK(rva[2] == 0x0001u); CHECK(rva[3] == 0x8001u);
		CHECK(rpa[0] == 0x8000u); CHECK(rpa[1] == 0x0001u); CHECK(rpa[2] == 0x8001u); CHECK(rpa[3] == 0x0000u);
	}

	// Full World::export_checkpoint / import_checkpoint round-trip with live 3D Metal 4 Water (even jacobi=8).
	{
		ScopedWorld w({0.0, -9.80665, 0.0}, true);
		boil::WaterDesc wd{};
		wd.origin = boil::WorldPos::from_meters(0.0, 0.0, 0.0);
		wd.cell_size = 0.25f; wd.dim_x = 64u; wd.dim_y = 64u; wd.dim_z = 64u;
		wd.rest_depth = 4.0f; wd.density = 1000.0f; wd.enable_3d_gpu = true;
		const auto wh = w->create_water_volume(wd).value();

		const auto box_sh = w->create_box_shape({0.5f, 0.5f, 0.5f}).value();
		boil::BodyDesc bd{}; bd.shape = box_sh; bd.mass = 200.0f;
		bd.position = boil::WorldPos::from_meters(0.0, 0.5, 0.0);
		bd.linear_velocity = {3.0, -4.0, 1.5};
		REQUIRE(w->create_body(bd).ok());

		// Export at t = 0 (after body creation, before 3D GPU runs: water3d_section_count = 0).
		const uint32_t ck0_sz = w->export_checkpoint({}).value();
		std::vector<uint8_t> ck0(ck0_sz);
		REQUIRE(w->export_checkpoint(ck0).value() == ck0_sz);

		for (int i = 0; i < 8; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const uint32_t ck_sz = w->export_checkpoint({}).value();
		std::vector<uint8_t> ck(ck_sz);
		REQUIRE(w->export_checkpoint(ck).value() == ck_sz);

		// Verify a real WAT2 blob was embedded in the BCK1 v5 checkpoint.
		std::size_t woff = 0u, wlen = 0u;
		REQUIRE(find_first_water3d_blob(ck, woff, wlen));
		CHECK(ck[woff + 5u] == 0u); // jacobi=8 -> p_in_b == 0

		// Step +8 reference ticks.
		for (int i = 0; i < 8; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		const uint64_t ref_hash = w->state_hash();
		const auto ref_sample = w->sample_water(wh, boil::WorldPos::from_meters(0.25, -0.5, 0.25)).value();

		// Mutate further, import ck, replay +8 ticks -> bit-exact!
		for (int i = 0; i < 5; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		REQUIRE(w->import_checkpoint(ck).ok());
		for (int i = 0; i < 8; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
		CHECK(w->state_hash() == ref_hash);
		const auto rep_sample = w->sample_water(wh, boil::WorldPos::from_meters(0.25, -0.5, 0.25)).value();
		CHECK(std::bit_cast<uint32_t>(rep_sample.velocity.x) == std::bit_cast<uint32_t>(ref_sample.velocity.x));
		CHECK(std::bit_cast<uint32_t>(rep_sample.velocity.y) == std::bit_cast<uint32_t>(ref_sample.velocity.y));
		CHECK(std::bit_cast<uint32_t>(rep_sample.velocity.z) == std::bit_cast<uint32_t>(ref_sample.velocity.z));
		CHECK(std::bit_cast<uint32_t>(rep_sample.pressure) == std::bit_cast<uint32_t>(ref_sample.pressure));

		// Importing ck0 (active -> 0) clears 3D state cleanly.
		REQUIRE(w->import_checkpoint(ck0).ok());
		(void)wh;
	}

	// Full WorldCore BCK1 v5 round-trip with odd jacobi_iterations=7 (p_in_b == 1 at step 7!).
	{
		boil::WorldDesc wd{};
		wd.enable_metal_gpu = true; wd.power_profile = boil::PowerProfile::Performance;
		wd.metallib_path = BOIL_TEST_METALLIB_PATH;
		boil::world::WorldCore *core = boil::world::create_world_core(wd).value();
		WaterVolumeDesc desc{};
		desc.cell_size = 0.25f; desc.dim_x = 64u; desc.dim_y = 64u; desc.dim_z = 64u;
		desc.viscosity = 0.02f; desc.jacobi_iterations = 7u; desc.enable_3d_gpu = true;
		WaterSolver ws;
		REQUIRE(ws.init(desc, core->metal, BOIL_TEST_METALLIB_PATH).ok());
		REQUIRE(ws.inject_3d_velocity_impulse(32u, 32u, 32u, 4.0f, {5.0f, 2.5f, -2.0f}, 1.0f).ok());
		const auto wh = core->waters.insert(std::move(ws)).value();
		WaterSolver *live = core->waters.find(wh);
		REQUIRE(live != nullptr);
		for (int s = 0; s < 7; ++s) REQUIRE(live->step_3d_gpu(1.0f / 60.0f, perf).ok());
		REQUIRE(live->last_p_in_b());
		const uint32_t ck_sz = boil::world::core_export_checkpoint(*core, {}).value();
		std::vector<uint8_t> ck(ck_sz);
		REQUIRE(boil::world::core_export_checkpoint(*core, ck).value() == ck_sz);
		std::size_t woff = 0u, wlen = 0u;
		REQUIRE(find_first_water3d_blob(ck, woff, wlen));
		CHECK(ck[woff + 5u] == 1u); // p_in_b == 1
		for (int s = 0; s < 8; ++s) REQUIRE(live->step_3d_gpu(1.0f / 60.0f, perf).ok());
		const uint64_t ref_w = WaterCheckpointAccess::state_hash_3d(*live);
		for (int s = 0; s < 4; ++s) REQUIRE(live->step_3d_gpu(1.0f / 60.0f, perf).ok());
		REQUIRE(boil::world::core_import_checkpoint(*core, ck).ok());
		CHECK(live->last_p_in_b());
		for (int s = 0; s < 8; ++s) REQUIRE(live->step_3d_gpu(1.0f / 60.0f, perf).ok());
		CHECK(WaterCheckpointAccess::state_hash_3d(*live) == ref_w);
		boil::world::destroy_world_core(core);
	}
}

TEST_CASE("FaultInjectionAtomicity_Sdf_Water_And_WorldV5") {
	using namespace boil::geom;
	using namespace boil::fluid;

	// --- SDF S2 fault injection ---
	{
		SdfVolume tiny;
		REQUIRE(tiny.init(0.25f, -1.0f, boil::math::SimdVec3::zero()).ok());
		REQUIRE(tiny.set_brick_state({0, 0, 0}, OccupancyState::Mixed).ok());
		REQUIRE(tiny.set_brick_state({1, 0, 0}, OccupancyState::Mixed).ok());
		for (uint32_t i = 0u; i < 512u; ++i) {
			const uint32_t bits = (i < 200u) ? std::bit_cast<uint32_t>(-1.0f)
				: ((i > 350u) ? std::bit_cast<uint32_t>(1.0f) : 0u);
			REQUIRE(SdfCheckpointAccess::set_voxel_bits(tiny, {0, 0, 0}, i, bits));
			REQUIRE(SdfCheckpointAccess::set_voxel_bits(tiny, {1, 0, 0}, i, bits));
		}
		const uint64_t sz = compute_sdf_checkpoint_bytes(tiny).value();
		std::vector<uint8_t> valid(static_cast<std::size_t>(sz));
		REQUIRE(write_sdf_checkpoint(tiny, valid).value() == sz);
		const uint64_t hash0 = SdfCheckpointAccess::canonical_hash(tiny);
		SdfCheckpointPlan plan{};

		auto expect_reject = [&](std::span<const uint8_t> bad) {
			CHECK(validate_sdf_checkpoint(bad, plan) != boil::ErrorCode::Ok);
			CHECK(SdfCheckpointAccess::canonical_hash(tiny) == hash0);
		};
		expect_reject(std::span<const uint8_t>(valid.data(), 40u));
		expect_reject(std::span<const uint8_t>(valid.data(), valid.size() - 1u));
		{ auto bad = valid; bad[kSdfCheckpointHeaderBytes + 5u] ^= 0x01u; expect_reject(bad); }
		{ auto bad = valid; bad.push_back(0x00u); patch_sdf_checksum(bad); expect_reject(bad); }

		const std::size_t d1_len = uleb_len(valid.data() + kSdfCheckpointHeaderBytes + 1u, valid.size());
		const std::size_t mask1 = kSdfCheckpointHeaderBytes + 1u + d1_len;
		const std::size_t data1 = mask1 + 128u;
		const std::size_t rec2 = data1 + 151u * 4u;
		REQUIRE(valid[rec2] == 0x11u);
		{ auto bad = valid; bad[mask1 + 64u] |= 0x01u; patch_sdf_checksum(bad); expect_reject(bad); } // overlap
		{ auto bad = valid; bad[rec2 + 1u] = 0x00u; patch_sdf_checksum(bad); expect_reject(bad); } // dup Morton
		{ auto bad = valid; const uint32_t qnan = 0x7FC00000u; std::memcpy(bad.data() + data1, &qnan, 4u); patch_sdf_checksum(bad); expect_reject(bad); }
		{ auto bad = valid; const uint32_t pinf = 0x7F800000u; std::memcpy(bad.data() + data1, &pinf, 4u); patch_sdf_checksum(bad); expect_reject(bad); }
		{ auto bad = valid; const float oob = 1.25f; std::memcpy(bad.data() + data1, &oob, 4u); patch_sdf_checksum(bad); expect_reject(bad); }

		// Simulated OOM at pre-reserve barrier
		REQUIRE(validate_sdf_checkpoint(valid, plan) == boil::ErrorCode::Ok);
		SdfCheckpointAccess::set_oom_inject(tiny, 1u);
		CHECK(reserve_sdf_checkpoint(tiny, plan) == boil::ErrorCode::OutOfMemory);
		SdfCheckpointAccess::set_oom_inject(tiny, 0u);
		CHECK(SdfCheckpointAccess::canonical_hash(tiny) == hash0);
	}

	// --- Water W2 fault injection ---
	{
		WaterVolumeDesc desc{}; desc.dim_x = 16u; desc.dim_y = 16u; desc.dim_z = 8u; desc.enable_3d_gpu = true;
		WaterSolver ws;
		REQUIRE(ws.init(desc, nullptr, BOIL_TEST_METALLIB_PATH).ok());
		REQUIRE(ws.inject_3d_velocity_impulse(8u, 8u, 4u, 2.0f, {2.0f, -1.0f, 0.5f}, 1.0f).ok());
		const uint64_t sz = compute_water_3d_checkpoint_bytes(ws).value();
		std::vector<uint8_t> valid(static_cast<std::size_t>(sz));
		REQUIRE(write_water_3d_checkpoint(ws, valid).value() == sz);
		const uint64_t hash0 = WaterCheckpointAccess::state_hash_3d(ws);

		auto expect_reject = [&](std::span<const uint8_t> bad) {
			CHECK(validate_water_3d_checkpoint(ws, bad) != boil::ErrorCode::Ok);
			CHECK(WaterCheckpointAccess::state_hash_3d(ws) == hash0);
		};
		expect_reject(std::span<const uint8_t>(valid.data(), 32u));
		expect_reject(std::span<const uint8_t>(valid.data(), valid.size() - 1u));
		{ auto bad = valid; bad[kWaterCheckpointHeaderBytes + 2u] ^= 0x01u; expect_reject(bad); }
		{ auto bad = valid; bad[5u] = 2u; expect_reject(bad); } // invalid p_in_b
		{ auto bad = valid; bad[16u] ^= 0xFFu; expect_reject(bad); } // desc hash mismatch

		// Inject FP16 NaN (0x7E00), +Inf (0x7C00), -Inf (0xFC00) into live copy, encode, then verify validate rejects!
		for (const uint16_t bad_h : {uint16_t{0x7E00u}, uint16_t{0x7C00u}, uint16_t{0xFC00u}}) {
			WaterSolver poison;
			REQUIRE(poison.init(desc, nullptr, BOIL_TEST_METALLIB_PATH).ok());
			REQUIRE(poison.inject_3d_velocity_impulse(8u, 8u, 4u, 2.0f, {1.0f, 0.0f, 0.0f}, 0.0f).ok());
			WaterCheckpointAccess::vel_a_mut(poison)[0] = bad_h;
			const uint64_t psz = compute_water_3d_checkpoint_bytes(poison).value();
			std::vector<uint8_t> pblob(static_cast<std::size_t>(psz));
			REQUIRE(write_water_3d_checkpoint(poison, pblob).value() == psz);
			expect_reject(pblob);
		}
		{
			WaterSolver poison;
			REQUIRE(poison.init(desc, nullptr, BOIL_TEST_METALLIB_PATH).ok());
			REQUIRE(poison.inject_3d_velocity_impulse(8u, 8u, 4u, 2.0f, {1.0f, 0.0f, 0.0f}, 0.0f).ok());
			WaterCheckpointAccess::active_p_mut(poison)[0] = 0x7C00u;
			const uint64_t psz = compute_water_3d_checkpoint_bytes(poison).value();
			std::vector<uint8_t> pblob(static_cast<std::size_t>(psz));
			REQUIRE(write_water_3d_checkpoint(poison, pblob).value() == psz);
			expect_reject(pblob);
		}
		// Zero element inside a kTagMaskPacked tile (with recomputed valid XXH3-64) must be rejected.
		{
			WaterSolver one;
			REQUIRE(one.init(desc, nullptr, BOIL_TEST_METALLIB_PATH).ok());
			REQUIRE(one.inject_3d_velocity_impulse(8u, 8u, 4u, 2.0f, {0.0f, 0.0f, 0.0f}, 0.0f).ok());
			WaterCheckpointAccess::vel_a_mut(one)[0] = 0x3C00u; // single non-zero voxel -> kTagMaskPacked
			const uint64_t osz = compute_water_3d_checkpoint_bytes(one).value();
			std::vector<uint8_t> oblob(static_cast<std::size_t>(osz));
			REQUIRE(write_water_3d_checkpoint(one, oblob).value() == osz);
			// 16x16x8 = 8 tiles -> 2 tag bytes; tile 0 is kTagMaskPacked -> 32 B mask -> 8 B elem
			const std::size_t elem0_off = kWaterCheckpointHeaderBytes + 2u + 32u;
			std::memset(oblob.data() + elem0_off, 0, 8u);
			patch_water_checksum(oblob);
			expect_reject(oblob);
		}
	}

	// --- Full World BCK1 v5 fault injection ---
	{
		ScopedWorld w({0.0, -9.80665, 0.0}, true);
		boil::TerrainDesc td{}; td.origin = boil::WorldPos::from_meters(-8.0, 0.0, -8.0);
		td.width = 16u; td.height = 16u; td.attach_sdf_layer = true; td.sdf_voxel_size = 0.5f;
		const auto th = w->create_terrain(td).value();
		REQUIRE(w->carve_terrain_tunnel(th, boil::WorldPos::from_meters(-2.0, -2.0, 0.0), boil::WorldPos::from_meters(2.0, -2.0, 0.0), 1.0f).ok());
		boil::WaterDesc wd{}; wd.dim_x = 16u; wd.dim_y = 16u; wd.dim_z = 8u; wd.enable_3d_gpu = true;
		REQUIRE(w->create_water_volume(wd).ok());
		const auto sph = w->create_sphere_shape(0.5f).value();
		boil::BodyDesc bd{}; bd.shape = sph; bd.mass = 50.0f; bd.position = boil::WorldPos::from_meters(0.0, 0.5, 0.0);
		REQUIRE(w->create_body(bd).ok());
		for (int i = 0; i < 4; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());

		const uint32_t ck_sz = w->export_checkpoint({}).value();
		std::vector<uint8_t> ck(ck_sz);
		REQUIRE(w->export_checkpoint(ck).value() == ck_sz);
		const uint64_t h0 = w->state_hash();

		// 1-byte truncation & 1-bit flip
		CHECK_FALSE(w->import_checkpoint(std::span<const uint8_t>(ck.data(), ck.size() - 1u)).ok());
		CHECK(w->state_hash() == h0);
		{ auto bad = ck; bad[ck.size() / 2u] ^= 0x01u; CHECK_FALSE(w->import_checkpoint(bad).ok()); CHECK(w->state_hash() == h0); }

		// Corrupt embedded SDF2 header & recompute outer BCK1 XXH3-64
		std::size_t soff = 0u, slen = 0u, woff = 0u, wlen = 0u;
		REQUIRE(find_first_sdf_blob(ck, soff, slen));
		REQUIRE(find_first_water3d_blob(ck, woff, wlen));
		{ auto bad = ck; bad[soff + 4u] = 0x7Fu; patch_bck_checksum_v5(bad); CHECK_FALSE(w->import_checkpoint(bad).ok()); CHECK(w->state_hash() == h0); }
		{ auto bad = ck; bad[woff + 5u] = 2u; patch_bck_checksum_v5(bad); CHECK_FALSE(w->import_checkpoint(bad).ok()); CHECK(w->state_hash() == h0); }
	}
}

TEST_CASE("Bck1V4_BackwardsReadCompatibility_And_Bug9UnloadedGuard") {
	ScopedWorld w({0.0, -9.80665, 0.0}, false);
	boil::TerrainDesc td{};
	td.origin = boil::WorldPos::from_meters(-8.0, 0.0, -8.0);
	td.width = 16u; td.height = 16u; td.attach_sdf_layer = true; td.sdf_voxel_size = 0.5f;
	const auto th = w->create_terrain(td).value();
	const auto sph = w->create_sphere_shape(0.5f).value();
	boil::BodyDesc bd{}; bd.shape = sph; bd.mass = 2.0f; bd.position = boil::WorldPos::from_meters(0.0, 3.0, 0.0);
	const auto bh = w->create_body(bd).value();

	for (int i = 0; i < 10; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
	const uint32_t ck5_sz = w->export_checkpoint({}).value();
	std::vector<uint8_t> ck5(ck5_sz);
	REQUIRE(w->export_checkpoint(ck5).value() == ck5_sz);

	// Locate the v5 trailer (8-byte {sdf_n, w3d_n} right before the SDF2 entry header {handle, len}).
	std::size_t soff = 0u, slen = 0u;
	REQUIRE(find_first_sdf_blob(ck5, soff, slen));
	REQUIRE(soff >= 64u + 24u);
	const std::size_t v4_end = soff - 24u; // 8 (sdf_n,w3d_n) + 8 (TerrainHandle) + 8 (section_len)
	std::vector<uint8_t> ck4(ck5.begin(), ck5.begin() + static_cast<std::ptrdiff_t>(v4_end));
	const uint32_t v4 = 4u;
	const uint32_t v4_payload = static_cast<uint32_t>(ck4.size() - 64u);
	const uint32_t rsv = 0u;
	const uint64_t fnv = fnv1a_64(std::span<const uint8_t>(ck4.data() + 64u, v4_payload));
	std::memcpy(ck4.data() + 4u, &v4, 4u);
	std::memcpy(ck4.data() + 8u, &v4_payload, 4u);
	std::memcpy(ck4.data() + 12u, &fnv, 8u);
	std::memcpy(ck4.data() + 60u, &rsv, 4u);

	// 1. Valid BCK1 v4 imports cleanly when live SDF has 0 bricks (mixed/uniform/unloaded == 0).
	for (int i = 0; i < 15; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
	const uint64_t ref_hash = w->state_hash();
	for (int i = 0; i < 10; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
	REQUIRE(w->import_checkpoint(ck4).ok());
	for (int i = 0; i < 15; ++i) REQUIRE(w->step(1.0 / 60.0, 1u).ok());
	CHECK(w->state_hash() == ref_hash);

	// 2. Corrupt 1 bit in BCK1 v4 -> rejected with 0 mutation.
	{
		auto bad = ck4;
		bad[bad.size() / 2u] ^= 0x01u;
		CHECK_FALSE(w->import_checkpoint(bad).ok());
		CHECK(w->state_hash() == ref_hash);
	}

	// 3. Bonus Bug #9: live SDF containing ONLY an Unloaded brick rejects BCK1 v4 with UnsupportedOperation!
	{
		boil::WorldDesc wd{};
		wd.enable_metal_gpu = false;
		wd.power_profile = boil::PowerProfile::CpuOnly;
		boil::world::WorldCore *core = boil::world::create_world_core(wd).value();
		const auto cth = boil::world::core_create_terrain(*core, td).value();
		const uint32_t c5_sz = boil::world::core_export_checkpoint(*core, {}).value();
		std::vector<uint8_t> c5(c5_sz);
		REQUIRE(boil::world::core_export_checkpoint(*core, c5).value() == c5_sz);
		std::size_t csoff = 0u, cslen = 0u;
		REQUIRE(find_first_sdf_blob(c5, csoff, cslen));
		std::vector<uint8_t> c4(c5.begin(), c5.begin() + static_cast<std::ptrdiff_t>(csoff - 24u));
		const uint32_t c4_pay = static_cast<uint32_t>(c4.size() - 64u);
		const uint64_t c4_fnv = fnv1a_64(std::span<const uint8_t>(c4.data() + 64u, c4_pay));
		std::memcpy(c4.data() + 4u, &v4, 4u);
		std::memcpy(c4.data() + 8u, &c4_pay, 4u);
		std::memcpy(c4.data() + 12u, &c4_fnv, 8u);
		std::memcpy(c4.data() + 60u, &rsv, 4u);

		// Empty SDF accepts v4.
		REQUIRE(boil::world::core_import_checkpoint(*core, c4).ok());

		// Set ONLY an Unloaded brick (mixed==0, uniform==0, unloaded==1).
		auto *te = core->terrains.find(cth);
		REQUIRE(te != nullptr);
		auto *sdf = core->shapes.sdf_mut(te->sdf_payload);
		REQUIRE(sdf != nullptr);
		REQUIRE(sdf->set_brick_state({0, 0, 0}, boil::geom::OccupancyState::Unloaded).ok());
		CHECK(sdf->mixed_brick_count() == 0u);
		CHECK(sdf->uniform_brick_count() == 0u);
		CHECK(sdf->unloaded_brick_count() == 1u);
		const uint64_t sh_before = boil::geom::SdfCheckpointAccess::canonical_hash(*sdf);
		CHECK(boil::world::core_import_checkpoint(*core, c4).error() == boil::ErrorCode::UnsupportedOperation);
		CHECK(boil::geom::SdfCheckpointAccess::canonical_hash(*sdf) == sh_before);

		boil::world::destroy_world_core(core);
	}
	(void)th; (void)bh;
}

} // TEST_SUITE("CheckpointSdfWater")

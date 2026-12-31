// Boil Physics Engine — Layer 0 Core Unit Tests
// SPDX-License-Identifier: MIT

#include "doctest.h"

#include "L0_core/arena.hpp"
#include "L0_core/slot_map.hpp"
#include "L0_core/soa_buffer.hpp"
#include "L0_core/telemetry.hpp"

#include <boil/handles.hpp>
#include <boil/types.hpp>
#include <boil/units.hpp>

#include <atomic>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace {

struct LifetimeProbe {
	int value = 0;
	static inline int live_count = 0;

	LifetimeProbe() noexcept { ++live_count; }
	explicit LifetimeProbe(int v) noexcept : value(v) { ++live_count; }
	LifetimeProbe(const LifetimeProbe &other) noexcept : value(other.value) { ++live_count; }
	LifetimeProbe(LifetimeProbe &&other) noexcept : value(other.value) {
		other.value = -1;
		++live_count;
	}
	LifetimeProbe &operator=(const LifetimeProbe &other) noexcept {
		value = other.value;
		return *this;
	}
	LifetimeProbe &operator=(LifetimeProbe &&other) noexcept {
		value = other.value;
		other.value = -1;
		return *this;
	}
	~LifetimeProbe() noexcept { --live_count; }
};

} // namespace

TEST_SUITE("L0_Core") {
	TEST_CASE("PublicTypesAndDefaults") {
		static_assert(std::is_standard_layout_v<boil::Vec3f>);
		static_assert(std::is_trivially_copyable_v<boil::Vec3f>);
		static_assert(std::is_standard_layout_v<boil::Vec4f>);
		static_assert(std::is_trivially_copyable_v<boil::Vec4f>);
		static_assert(std::is_standard_layout_v<boil::Vec3d>);
		static_assert(std::is_trivially_copyable_v<boil::Vec3d>);
		static_assert(std::is_standard_layout_v<boil::Quatf>);
		static_assert(std::is_trivially_copyable_v<boil::Quatf>);
		static_assert(std::is_standard_layout_v<boil::Quatd>);
		static_assert(std::is_trivially_copyable_v<boil::Quatd>);
		static_assert(std::is_standard_layout_v<boil::AABBf>);
		static_assert(std::is_trivially_copyable_v<boil::AABBf>);
		static_assert(std::is_standard_layout_v<boil::AABB64>);
		static_assert(std::is_trivially_copyable_v<boil::AABB64>);
		static_assert(std::is_standard_layout_v<boil::Transform64>);
		static_assert(std::is_trivially_copyable_v<boil::Transform64>);

		constexpr auto qf = boil::Quatf::identity();
		CHECK(qf == boil::Quatf{0.0f, 0.0f, 0.0f, 1.0f});
		constexpr auto qd = boil::Quatd::identity();
		CHECK(qd == boil::Quatd{0.0, 0.0, 0.0, 1.0});
		constexpr auto xf = boil::Transform64::identity();
		CHECK(xf.position == boil::Vec3d{0.0, 0.0, 0.0});
		CHECK(xf.rotation == boil::Quatd::identity());

		CHECK(static_cast<uint8_t>(boil::PowerProfile::Performance) == 0u);
		CHECK(static_cast<uint8_t>(boil::PowerProfile::Balanced) == 1u);
		CHECK(static_cast<uint8_t>(boil::PowerProfile::BatterySaver) == 2u);
		CHECK(static_cast<uint8_t>(boil::PowerProfile::CpuOnly) == 3u);

		CHECK(static_cast<uint8_t>(boil::ThermalState::Nominal) == 0u);
		CHECK(static_cast<uint8_t>(boil::ThermalState::Fair) == 1u);
		CHECK(static_cast<uint8_t>(boil::ThermalState::Serious) == 2u);
		CHECK(static_cast<uint8_t>(boil::ThermalState::Critical) == 3u);

		boil::TelemetrySnapshot snap{};
		CHECK(snap.step_time_us == 0.0);
		CHECK(snap.thermal_state == boil::ThermalState::Nominal);
		CHECK_FALSE(snap.low_power_mode);
		CHECK(snap.heap_allocs_in_step == 0u);
	}

	TEST_CASE("AABBfOperations") {
		boil::AABBf a = boil::AABBf::empty();
		CHECK_FALSE(a.is_valid());

		a.expand(boil::Vec3f{1.0f, -2.0f, 3.0f});
		CHECK(a.is_valid());
		a.expand(boil::Vec3f{5.0f, 4.0f, 7.0f});

		CHECK(a.center() == boil::Vec3f{3.0f, 1.0f, 5.0f});
		CHECK(a.extents() == boil::Vec3f{4.0f, 6.0f, 4.0f});

		boil::AABBf b{{4.0f, 0.0f, 6.0f}, {8.0f, 2.0f, 9.0f}};
		CHECK(a.overlaps(b));
		CHECK(b.overlaps(a));

		boil::AABBf c{{5.5f, 0.0f, 6.0f}, {8.0f, 2.0f, 9.0f}};
		CHECK_FALSE(a.overlaps(c));

		boil::AABBf invalid = boil::AABBf::empty();
		CHECK_FALSE(a.overlaps(invalid));
		a.expand(invalid);
		CHECK(a.min == boil::Vec3f{1.0f, -2.0f, 3.0f});
		CHECK(a.max == boil::Vec3f{5.0f, 4.0f, 7.0f});

		a.expand(c);
		CHECK(a.max == boil::Vec3f{8.0f, 4.0f, 9.0f});
	}

	TEST_CASE("AABB64AtOneAUPrecision") {
		const double au = boil::units::kAstronomicalUnitMeters;
		boil::AABB64 ship_a{};
		ship_a.expand(boil::Vec3d{au, au * 0.5, -au * 0.25});
		ship_a.expand(boil::Vec3d{au + 10.0, au * 0.5 + 4.0, -au * 0.25 + 6.0});

		CHECK(ship_a.is_valid());
		CHECK(ship_a.extents().x == doctest::Approx(10.0));
		CHECK(ship_a.extents().y == doctest::Approx(4.0));
		CHECK(ship_a.extents().z == doctest::Approx(6.0));
		CHECK(ship_a.center().x == doctest::Approx(au + 5.0));

		// Separated by 1 meter at 1 AU distance must remain distinguishable in double precision.
		boil::AABB64 ship_b{
			{au + 11.0, au * 0.5, -au * 0.25},
			{au + 21.0, au * 0.5 + 4.0, -au * 0.25 + 6.0},
		};
		CHECK_FALSE(ship_a.overlaps(ship_b));

		boil::AABB64 ship_c{
			{au + 9.5, au * 0.5, -au * 0.25},
			{au + 15.0, au * 0.5 + 4.0, -au * 0.25 + 6.0},
		};
		CHECK(ship_a.overlaps(ship_c));
	}

	TEST_CASE("AlignedAllocBytes") {
		CHECK(boil::core::aligned_alloc_bytes(0u, 16u) == nullptr);
		CHECK(boil::core::aligned_alloc_bytes(64u, 0u) == nullptr);
		CHECK(boil::core::aligned_alloc_bytes(64u, 3u) == nullptr);
		CHECK(boil::core::aligned_alloc_bytes(64u, 24u) == nullptr);
		boil::core::aligned_free_bytes(nullptr);

		void *p16 = boil::core::aligned_alloc_bytes(128u, BOIL_SIMD_ALIGN);
		REQUIRE(p16 != nullptr);
		CHECK((reinterpret_cast<std::uintptr_t>(p16) % BOIL_SIMD_ALIGN) == 0u);
		boil::core::aligned_free_bytes(p16);

		void *p128 = boil::core::aligned_alloc_bytes(512u, BOIL_CACHE_LINE_SIZE);
		REQUIRE(p128 != nullptr);
		CHECK((reinterpret_cast<std::uintptr_t>(p128) % BOIL_CACHE_LINE_SIZE) == 0u);
		boil::core::aligned_free_bytes(p128);
	}

	TEST_CASE("FrameArenaAlignmentMarksAndOverflow") {
		boil::core::FrameArena arena(256u, BOIL_SIMD_ALIGN);
		REQUIRE(arena.valid());
		CHECK(arena.capacity() == 256u);
		CHECK(arena.bytes_used() == 0u);
		CHECK(arena.peak_bytes() == 0u);

		CHECK(arena.allocate(0u, 16u) == nullptr);
		CHECK(arena.allocate(16u, 3u) == nullptr);

		void *a = arena.allocate(1u, 1u);
		REQUIRE(a != nullptr);
		void *b = arena.allocate(17u, BOIL_SIMD_ALIGN);
		REQUIRE(b != nullptr);
		CHECK((reinterpret_cast<std::uintptr_t>(b) % BOIL_SIMD_ALIGN) == 0u);

		// Request 128B alignment even though base alignment was 16B.
		void *c = arena.allocate(32u, BOIL_CACHE_LINE_SIZE);
		REQUIRE(c != nullptr);
		CHECK((reinterpret_cast<std::uintptr_t>(c) % BOIL_CACHE_LINE_SIZE) == 0u);
		CHECK(arena.overflow_count() == 0u);

		const auto mark = arena.save_mark();
		const std::size_t used_at_mark = arena.bytes_used();

		// Force overflow beyond the 256B primary buffer.
		auto arr = arena.allocate_array<float>(128u, BOIL_CACHE_LINE_SIZE);
		REQUIRE(arr.size() == 128u);
		CHECK((reinterpret_cast<std::uintptr_t>(arr.data()) % BOIL_CACHE_LINE_SIZE) == 0u);
		CHECK(arena.overflow_count() == 1u);
		CHECK(arena.overflow_bytes() == 128u * sizeof(float));

		const std::size_t peak = arena.peak_bytes();
		CHECK(peak >= used_at_mark + 128u * sizeof(float));

		arena.restore_mark(mark);
		CHECK(arena.overflow_count() == 0u);
		CHECK(arena.overflow_bytes() == 0u);
		CHECK(arena.bytes_used() == used_at_mark);
		CHECK(arena.peak_bytes() == peak);

		// Zero-count array allocation returns empty span without altering offset.
		auto empty_arr = arena.allocate_array<int>(0u);
		CHECK(empty_arr.empty());
		CHECK(arena.bytes_used() == used_at_mark);

		// Move transfers ownership and state cleanly.
		boil::core::FrameArena moved(std::move(arena));
		CHECK(moved.bytes_used() == used_at_mark);
		CHECK(moved.peak_bytes() == peak);
		CHECK(arena.bytes_used() == 0u);
		CHECK(arena.capacity() == 0u);

		moved.reset();
		CHECK(moved.bytes_used() == 0u);
		CHECK(moved.peak_bytes() == peak);
	}

	TEST_CASE("AlignedBufferGrowthAlignmentAndLifetimes") {
		boil::core::AlignedBuffer<float, BOIL_CACHE_LINE_SIZE> buf;
		CHECK(buf.empty());
		CHECK(buf.try_reserve(std::numeric_limits<std::size_t>::max()) == boil::ErrorCode::OutOfCapacity);

		REQUIRE(buf.push_back(42.0f));
		CHECK((reinterpret_cast<std::uintptr_t>(buf.data()) % BOIL_CACHE_LINE_SIZE) == 0u);
		// Fill to trigger reallocation while aliasing buf[0].
		for (int i = 1; i < 32; ++i) {
			REQUIRE(buf.push_back(buf[0]));
		}
		CHECK(buf.size() == 32u);
		CHECK((reinterpret_cast<std::uintptr_t>(buf.data()) % BOIL_CACHE_LINE_SIZE) == 0u);
		for (const float v : buf.span()) {
			CHECK(v == 42.0f);
		}

		REQUIRE(buf.resize(10u));
		CHECK(buf.size() == 10u);
		REQUIRE(buf.resize(16u, 7.0f));
		CHECK(buf[15u] == 7.0f);
		buf.pop_back();
		CHECK(buf.size() == 15u);
		buf.clear();
		CHECK(buf.empty());
		CHECK(buf.capacity() >= 32u);
		buf.release();
		CHECK(buf.capacity() == 0u);

		LifetimeProbe::live_count = 0;
		{
			boil::core::AlignedBuffer<LifetimeProbe, BOIL_SIMD_ALIGN> probes;
			for (int i = 0; i < 20; ++i) {
				REQUIRE(probes.emplace_back(i));
			}
			CHECK(LifetimeProbe::live_count == 20);
			probes.pop_back();
			CHECK(LifetimeProbe::live_count == 19);
			probes.clear();
			CHECK(LifetimeProbe::live_count == 0);
			REQUIRE(probes.emplace_back(99));
			CHECK(LifetimeProbe::live_count == 1);
			auto moved = std::move(probes);
			CHECK(LifetimeProbe::live_count == 1);
			CHECK(moved[0u].value == 99);
		}
		CHECK(LifetimeProbe::live_count == 0);
	}

	TEST_CASE("SlotMapGenerationalABAPreventionAndSwapRemove") {
		boil::core::SlotMap<boil::BodyHandle, int> map;
		CHECK(map.empty());
		CHECK(map.try_reserve(16u) == boil::ErrorCode::Ok);

		CHECK_FALSE(map.is_alive(boil::BodyHandle::invalid()));
		CHECK_FALSE(map.is_alive(boil::BodyHandle::make(0u, 0u)));
		CHECK(map.find(boil::BodyHandle::make(99u, 1u)) == nullptr);

		auto r0 = map.insert(10);
		auto r1 = map.insert(20);
		auto r2 = map.insert(30);
		REQUIRE(r0.ok());
		REQUIRE(r1.ok());
		REQUIRE(r2.ok());
		const auto h0 = r0.value();
		const auto h1 = r1.value();
		const auto h2 = r2.value();

		CHECK(map.size() == 3u);
		REQUIRE(map.find(h0) != nullptr);
		CHECK(*map.find(h0) == 10);
		CHECK(*map.find(h1) == 20);
		CHECK(*map.find(h2) == 30);

		// Erase middle element -> tail swaps into middle slot.
		CHECK(map.erase(h1));
		CHECK_FALSE(map.erase(h1));
		CHECK_FALSE(map.is_alive(h1));
		CHECK(map.find(h1) == nullptr);
		CHECK(map.size() == 2u);
		CHECK(*map.find(h0) == 10);
		CHECK(*map.find(h2) == 30);

		// Verify dense_span and handle_at stay strictly synchronized.
		const auto dense = map.dense_span();
		REQUIRE(dense.size() == 2u);
		for (std::size_t i = 0u; i < dense.size(); ++i) {
			const auto h = map.handle_at(i);
			REQUIRE(map.is_alive(h));
			CHECK(*map.find(h) == dense[i]);
		}

		// Reinsert reuses h1's slot index with an incremented generation (no ABA collision).
		auto r3 = map.insert(40);
		REQUIRE(r3.ok());
		const auto h3 = r3.value();
		CHECK(h3.index == h1.index);
		CHECK(h3.generation != h1.generation);
		CHECK_FALSE(map.is_alive(h1));
		CHECK(map.is_alive(h3));
		CHECK(*map.find(h3) == 40);

		// Erase head and tail.
		CHECK(map.erase(h0));
		CHECK(map.erase(h2));
		CHECK(map.size() == 1u);
		CHECK(*map.find(h3) == 40);

		// Clear expires all prior handles.
		map.clear();
		CHECK(map.empty());
		CHECK_FALSE(map.is_alive(h3));
		CHECK(map.find(h3) == nullptr);

		auto r4 = map.insert(50);
		REQUIRE(r4.ok());
		CHECK(r4.value() != h3);
		CHECK(*map.find(r4.value()) == 50);

		LifetimeProbe::live_count = 0;
		{
			boil::core::SlotMap<boil::ShapeHandle, LifetimeProbe> probes;
			auto p0 = probes.emplace(1);
			auto p1 = probes.emplace(2);
			REQUIRE(p0.ok());
			REQUIRE(p1.ok());
			CHECK(LifetimeProbe::live_count == 2);
			CHECK(probes.erase(p0.value()));
			CHECK(LifetimeProbe::live_count == 1);
			probes.clear();
			CHECK(LifetimeProbe::live_count == 0);
		}
		CHECK(LifetimeProbe::live_count == 0);
	}

	TEST_CASE("TelemetryClockAndRecorder") {
		const uint64_t t0 = boil::core::now_ns();
		const uint64_t t1 = boil::core::now_ns();
		CHECK(t1 >= t0);

		uint64_t raw_accum_ns = 0u;
		boil::core::StepTelemetryRecorder recorder;
		recorder.begin_step();
		{
			boil::core::ScopedTimer raw_timer(raw_accum_ns);
			boil::core::ScopedTimer phase_timer(recorder, boil::core::StepPhase::Solver);
			const uint64_t spin_start = boil::core::now_ns();
			while (boil::core::now_ns() - spin_start < 1000u) {
			}
		}
		recorder.add_phase_ns(boil::core::StepPhase::Broadphase, 1250u);
		recorder.add_phase_ns(boil::core::StepPhase::Narrowphase, 2500u);
		recorder.add_phase_ns(boil::core::StepPhase::Soft, 500u);
		recorder.add_phase_ns(boil::core::StepPhase::Fluid, 750u);
		recorder.add_phase_ns(boil::core::StepPhase::Terrain, 1000u);
		recorder.set_active_bodies(128u);
		recorder.set_active_islands(7u);
		recorder.set_contacts(342u);
		recorder.add_gpu_dispatch(2u);
		recorder.set_thermal_state(boil::ThermalState::Fair);
		recorder.set_low_power_mode(true);
		recorder.add_heap_alloc(0u);
		recorder.end_step();

		const boil::TelemetrySnapshot snap = recorder.snapshot();
		CHECK(raw_accum_ns > 0u);
		CHECK(snap.step_time_us > 0.0);
		CHECK(snap.solver_us > 0.0);
		CHECK(snap.broadphase_us == doctest::Approx(1.25));
		CHECK(snap.narrowphase_us == doctest::Approx(2.5));
		CHECK(snap.soft_us == doctest::Approx(0.5));
		CHECK(snap.fluid_us == doctest::Approx(0.75));
		CHECK(snap.terrain_us == doctest::Approx(1.0));
		CHECK(snap.active_bodies == 128u);
		CHECK(snap.active_islands == 7u);
		CHECK(snap.contacts == 342u);
		CHECK(snap.gpu_dispatches == 2u);
		CHECK(snap.thermal_state == boil::ThermalState::Fair);
		CHECK(snap.low_power_mode);
		CHECK(snap.heap_allocs_in_step == 0u);
	}
}

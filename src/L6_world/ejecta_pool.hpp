// Boil Physics Engine — Layer 6 Pooled Log-Quantized Ejecta Ring Buffer
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/types.hpp>

#include "L1_substrate/math_simd.hpp"
#include "L3_matter/exchange_buffers.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace boil::world {

struct WorldCore;

/// Fixed-capacity deterministic crater ejecta pool with:
///   - K = 17 log-quantized shared sphere ShapeHandles (6.71% max radius error on [0.25, 2.0] m)
///   - Exact unquantized body mass, inertia, and recoil momentum
///   - O(1) free-list, O(1) sleeping-queue, and O(1) oldest-live FIFO eviction
///   - Debris-vs-Debris collision-layer suppression (layer 7, mask excludes bit 7)
///   - Zero steady-state ShapeStore allocations/leaks
class EjectaRingPool {
public:
	static constexpr uint32_t kPaletteCount = 17u;
	static constexpr uint32_t kMaxLive = 192u;
	static constexpr uint32_t kMaxSpawnPerTick = 24u;
	static constexpr float kMinRadius = 0.25f;
	static constexpr float kMaxRadius = 2.00f;
	static constexpr CollisionLayer kDebrisLayer = 7u;
	static constexpr CollisionMask kDebrisMask = ~(CollisionMask{1} << kDebrisLayer);
	static constexpr uint32_t kInvalidSlot = 0xFFFF'FFFFu;

	EjectaRingPool() noexcept;

	/// Resets per-substep spawn budget counter (call once per substep in `run_step`).
	void begin_step() noexcept { m_spawned_this_tick = 0u; }

	/// Lazily allocates the 17 shared sphere ShapeHandles in `core.shapes`.
	[[nodiscard]] bool ensure_palette(WorldCore &core) noexcept;

	/// Quantizes a radius in meters onto `[0, kPaletteCount - 1]` using logarithmic bins.
	[[nodiscard]] static uint32_t quantize_radius(float radius_m) noexcept;

	/// Spawns up to remaining per-tick budget from `spawns`, recycling evicted bodies in-place.
	/// Returns number of chunks actually spawned and accumulates exact unquantized `mass * velocity`.
	uint32_t spawn_batch(
		WorldCore &core,
		std::span<const matter::EjectaSpawn> spawns,
		MaterialId fallback_material,
		bool enforce_tick_cap,
		math::SimdDVec3 &out_total_ejecta_momentum) noexcept;

	/// Marks pool slot as sleeping in O(1) (for tests / explicit sleep notification).
	void mark_sleeping(uint32_t pool_slot) noexcept;

	/// Releases palette shapes when explicitly tearing down (WorldCore destructor drops ShapeStore wholesale).
	void reset() noexcept;

	[[nodiscard]] bool palette_ready() const noexcept { return m_palette_initialized; }
	[[nodiscard]] uint32_t live_count() const noexcept { return m_live_count; }
	[[nodiscard]] uint32_t spawned_this_tick() const noexcept { return m_spawned_this_tick; }
	[[nodiscard]] uint32_t evicted_count() const noexcept { return m_evicted_count; }
	[[nodiscard]] uint32_t deferred_count() const noexcept { return m_deferred_count; }
	[[nodiscard]] float palette_radius(uint32_t idx) const noexcept {
		return (idx < kPaletteCount) ? m_palette_radii[idx] : kMinRadius;
	}
	[[nodiscard]] ShapeHandle palette_shape(uint32_t idx) const noexcept {
		return (idx < kPaletteCount) ? m_palette[idx] : ShapeHandle::invalid();
	}
	[[nodiscard]] BodyHandle live_body(uint32_t pool_slot) const noexcept {
		return (pool_slot < kMaxLive && m_slots[pool_slot].active) ? m_slots[pool_slot].body : BodyHandle::invalid();
	}

private:
	struct PoolSlot {
		BodyHandle body = BodyHandle::invalid();
		uint32_t live_prev = kInvalidSlot;
		uint32_t live_next = kInvalidSlot;
		uint32_t sleep_prev = kInvalidSlot;
		uint32_t sleep_next = kInvalidSlot;
		bool active = false;
		bool in_sleep = false;
	};

	void unlink_live(uint32_t idx) noexcept;
	void push_live_back(uint32_t idx) noexcept;
	void unlink_sleep(uint32_t idx) noexcept;
	void push_sleep_back(uint32_t idx) noexcept;
	void refresh_sleeping_queue(const WorldCore &core) noexcept;
	[[nodiscard]] uint32_t acquire_slot(const WorldCore &core) noexcept;

	std::array<ShapeHandle, kPaletteCount> m_palette{};
	std::array<float, kPaletteCount> m_palette_radii{};
	std::array<PoolSlot, kMaxLive> m_slots{};
	std::array<uint32_t, kMaxLive> m_free_stack{};
	uint32_t m_free_top = 0u;
	uint32_t m_live_head = kInvalidSlot;
	uint32_t m_live_tail = kInvalidSlot;
	uint32_t m_sleep_head = kInvalidSlot;
	uint32_t m_sleep_tail = kInvalidSlot;
	uint32_t m_live_count = 0u;
	uint32_t m_spawned_this_tick = 0u;
	uint32_t m_evicted_count = 0u;
	uint32_t m_deferred_count = 0u;
	bool m_palette_initialized = false;
};

} // namespace boil::world

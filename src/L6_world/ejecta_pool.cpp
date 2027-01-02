// Boil Physics Engine — Layer 6 Pooled Log-Quantized Ejecta Ring Buffer
// SPDX-License-Identifier: MIT

#include "L6_world/ejecta_pool.hpp"

#include "L3_matter/relativity.hpp"
#include "L6_world/world_impl.hpp"

#include <algorithm>
#include <cmath>

namespace boil::world {

EjectaRingPool::EjectaRingPool() noexcept {
	reset();
}

void EjectaRingPool::reset() noexcept {
	const float log_min = std::log(kMinRadius);
	const float log_max = std::log(kMaxRadius);
	for (uint32_t k = 0u; k < kPaletteCount; ++k) {
		const float t = static_cast<float>(k) / static_cast<float>(kPaletteCount - 1u);
		m_palette_radii[k] = std::exp(log_min + t * (log_max - log_min));
		m_palette[k] = ShapeHandle::invalid();
	}
	for (uint32_t i = 0u; i < kMaxLive; ++i) {
		m_slots[i] = PoolSlot{};
		// Push in reverse so index 0 is popped first (deterministic).
		m_free_stack[i] = (kMaxLive - 1u) - i;
	}
	m_free_top = kMaxLive;
	m_live_head = m_live_tail = kInvalidSlot;
	m_sleep_head = m_sleep_tail = kInvalidSlot;
	m_live_count = m_spawned_this_tick = m_evicted_count = m_deferred_count = 0u;
	m_palette_initialized = false;
}

bool EjectaRingPool::ensure_palette(WorldCore &core) noexcept {
	if (m_palette_initialized) {
		return true;
	}
	for (uint32_t k = 0u; k < kPaletteCount; ++k) {
		const auto sr = core.shapes.add_primitive(geom::ConvexPrimitive::make_sphere(m_palette_radii[k]));
		if (!sr.ok()) {
			return false;
		}
		m_palette[k] = sr.value();
	}
	m_palette_initialized = true;
	return true;
}

uint32_t EjectaRingPool::quantize_radius(float radius_m) noexcept {
	const float rc = std::clamp(radius_m, kMinRadius, kMaxRadius);
	const float log_min = std::log(kMinRadius);
	const float log_span = std::log(kMaxRadius) - log_min;
	const float t = (std::log(rc) - log_min) / log_span;
	const long bin = std::lround(t * static_cast<float>(kPaletteCount - 1u));
	return static_cast<uint32_t>(std::clamp<long>(bin, 0l, static_cast<long>(kPaletteCount - 1u)));
}

void EjectaRingPool::unlink_live(uint32_t idx) noexcept {
	PoolSlot &s = m_slots[idx];
	if (s.live_prev != kInvalidSlot) m_slots[s.live_prev].live_next = s.live_next;
	else m_live_head = s.live_next;
	if (s.live_next != kInvalidSlot) m_slots[s.live_next].live_prev = s.live_prev;
	else m_live_tail = s.live_prev;
	s.live_prev = s.live_next = kInvalidSlot;
}

void EjectaRingPool::push_live_back(uint32_t idx) noexcept {
	PoolSlot &s = m_slots[idx];
	s.live_prev = m_live_tail;
	s.live_next = kInvalidSlot;
	if (m_live_tail != kInvalidSlot) m_slots[m_live_tail].live_next = idx;
	else m_live_head = idx;
	m_live_tail = idx;
}

void EjectaRingPool::unlink_sleep(uint32_t idx) noexcept {
	PoolSlot &s = m_slots[idx];
	if (!s.in_sleep) return;
	if (s.sleep_prev != kInvalidSlot) m_slots[s.sleep_prev].sleep_next = s.sleep_next;
	else m_sleep_head = s.sleep_next;
	if (s.sleep_next != kInvalidSlot) m_slots[s.sleep_next].sleep_prev = s.sleep_prev;
	else m_sleep_tail = s.sleep_prev;
	s.sleep_prev = s.sleep_next = kInvalidSlot;
	s.in_sleep = false;
}

void EjectaRingPool::push_sleep_back(uint32_t idx) noexcept {
	PoolSlot &s = m_slots[idx];
	if (s.in_sleep) return;
	s.sleep_prev = m_sleep_tail;
	s.sleep_next = kInvalidSlot;
	if (m_sleep_tail != kInvalidSlot) m_slots[m_sleep_tail].sleep_next = idx;
	else m_sleep_head = idx;
	m_sleep_tail = idx;
	s.in_sleep = true;
}

void EjectaRingPool::mark_sleeping(uint32_t pool_slot) noexcept {
	if (pool_slot < kMaxLive && m_slots[pool_slot].active) {
		push_sleep_back(pool_slot);
	}
}

void EjectaRingPool::refresh_sleeping_queue(const WorldCore &core) noexcept {
	const auto active_flags = core.bodies.active_flags();
	uint32_t cur = m_live_head;
	while (cur != kInvalidSlot) {
		const uint32_t next = m_slots[cur].live_next;
		const PoolSlot &ps = m_slots[cur];
		const uint32_t bs = core.bodies.slot_of(ps.body);
		if (bs == kInvalidIndex || (bs < active_flags.size() && active_flags[bs] == 0u)) {
			push_sleep_back(cur);
		}
		cur = next;
	}
}

uint32_t EjectaRingPool::acquire_slot(const WorldCore &core) noexcept {
	(void)core;
	if (m_free_top > 0u) {
		return m_free_stack[--m_free_top];
	}
	if (m_sleep_head != kInvalidSlot) {
		const uint32_t idx = m_sleep_head;
		unlink_sleep(idx);
		unlink_live(idx);
		++m_evicted_count;
		return idx;
	}
	const uint32_t idx = m_live_head;
	unlink_live(idx);
	++m_evicted_count;
	return idx;
}

uint32_t EjectaRingPool::spawn_batch(
	WorldCore &core,
	std::span<const matter::EjectaSpawn> spawns,
	MaterialId fallback_material,
	bool enforce_tick_cap,
	math::SimdDVec3 &out_total_ejecta_momentum) noexcept {
	out_total_ejecta_momentum = math::SimdDVec3::zero();
	if (spawns.empty() || !ensure_palette(core)) {
		return 0u;
	}

	if (m_free_top == 0u && m_sleep_head == kInvalidSlot) {
		refresh_sleeping_queue(core);
	}

	const double max_v_rel = core.enable_relativity
		? (core.speed_of_light * std::sqrt(matter::relativity::kMaxBetaSq))
		: 0.0;

	uint32_t spawned = 0u;
	for (const matter::EjectaSpawn &sp : spawns) {
		if (enforce_tick_cap && m_spawned_this_tick >= kMaxSpawnPerTick) {
			++m_deferred_count;
			continue;
		}
		if (!std::isfinite(sp.mass) || sp.mass <= 0.0f || !std::isfinite(sp.radius) || sp.radius <= 0.0f) {
			continue;
		}

		const uint32_t pk = quantize_radius(sp.radius);
		const ShapeHandle sh = m_palette[pk];
		const MaterialId mat = core.materials.is_valid(sp.material) ? sp.material : fallback_material;
		math::SimdDVec3 ej_v = sp.velocity;
		if (core.enable_relativity && ej_v.length_sq() >= max_v_rel * max_v_rel) {
			ej_v = ej_v * (max_v_rel / ej_v.length());
		}
		const double inv_mass = 1.0 / static_cast<double>(sp.mass);
		const float inertia_val = std::max(0.4f * sp.mass * sp.radius * sp.radius, 1.0e-5f);
		const math::SimdVec3 inv_inertia = math::SimdVec3::splat(1.0f / inertia_val);

		const uint32_t pool_idx = acquire_slot(core);
		PoolSlot &ps = m_slots[pool_idx];

		if (ps.active && core.bodies.is_alive(ps.body)) {
			// In-place BodyHandle reuse: zero ShapeStore churn, zero BodyStore swap-remove churn.
			const uint32_t bs = core.bodies.slot_of(ps.body);
			if (bs != kInvalidIndex) {
				core.bodies.positions()[bs] = sp.world_pos;
				core.bodies.rotations()[bs] = math::DQuat::identity();
				core.bodies.linear_velocities()[bs] = ej_v;
				core.bodies.angular_velocities()[bs] = sp.angular_velocity;
				core.bodies.forces()[bs] = math::SimdDVec3::zero();
				core.bodies.torques()[bs] = math::SimdDVec3::zero();
				core.bodies.inv_masses()[bs] = inv_mass;
				core.bodies.inv_inertia_diags()[bs] = inv_inertia;
				core.bodies.shapes()[bs] = sh;
				core.bodies.materials()[bs] = mat;
				core.bodies.layers()[bs] = kDebrisLayer;
				core.bodies.masks()[bs] = kDebrisMask;
				core.bodies.sleep_timers()[bs] = 0.0f;
				(void)core.bodies.activate(ps.body);
				sync_single_body_bounds(core, bs);
				push_live_back(pool_idx);
				out_total_ejecta_momentum += ej_v * static_cast<double>(sp.mass);
				++spawned;
				++m_spawned_this_tick;
				++core.auto_ejecta_count;
				continue;
			}
		}

		if (core.bodies.size() >= core.bodies.capacity()) {
			// Return slot to free stack if BodyStore is at capacity.
			ps = PoolSlot{};
			m_free_stack[m_free_top++] = pool_idx;
			break;
		}

		matter::BodyCreateDesc bcd{};
		bcd.position = sp.world_pos;
		bcd.linear_velocity = ej_v;
		bcd.angular_velocity = sp.angular_velocity;
		bcd.shape = sh;
		bcd.material = mat;
		bcd.layer = kDebrisLayer;
		bcd.mask = kDebrisMask;
		bcd.motion_type = matter::MotionType::Dynamic;
		bcd.mass = sp.mass;
		bcd.inertia_diag = math::SimdVec3::splat(inertia_val);
		const auto br = core.bodies.create(bcd);
		if (!br.ok()) {
			if (ps.active && m_live_count > 0u) --m_live_count;
			ps = PoolSlot{};
			m_free_stack[m_free_top++] = pool_idx;
			break;
		}
		const bool was_active = ps.active;
		ps.body = br.value();
		ps.active = true;
		ps.in_sleep = false;
		if (!was_active) {
			++m_live_count;
		}
		push_live_back(pool_idx);
		sync_single_body_bounds(core, core.bodies.slot_of(ps.body));
		out_total_ejecta_momentum += ej_v * static_cast<double>(sp.mass);
		++spawned;
		++m_spawned_this_tick;
		++core.auto_ejecta_count;
	}
	return spawned;
}

} // namespace boil::world

// Boil Physics Engine — Layer 6 Lazy Contact Event Materialization Implementation
// SPDX-License-Identifier: MIT

#include "L6_world/contact_event_lazy.hpp"

#include <algorithm>
#include <cmath>
#include <span>

namespace boil::world {

namespace {

inline constexpr float kInvCountLut[5] = {0.0f, 1.0f, 0.5f, 1.0f / 3.0f, 0.25f};
inline constexpr uint32_t kParallelMaterializeThreshold = 128u;
inline constexpr uint32_t kParallelMaterializeGrain = 64u;

[[nodiscard]] matter::ContactEvent build_contact_event(
	const rigid::CompiledContactConstraint &c,
	const rigid::CompiledContactCold &cold,
	const spatial::ContactManifold &m,
	uint32_t pt_idx,
	const matter::LocalSolverBody &ba,
	const matter::LocalSolverBody &bb,
	const matter::SpacePos &island_origin,
	const math::SimdVec3 &normal,
	const math::SimdVec3 &base_offset,
	float t1_share,
	float t2_share,
	float t_share_mag,
	uint32_t slot_a,
	uint32_t slot_b,
	const matter::BodyStore &bodies,
	std::span<const MaterialId> mats,
	std::size_t world_body_count) noexcept
{
	const math::SimdVec3 ra = ba.rot.rotate(math::SimdVec3::load3(cold.r_a_local[pt_idx]));
	const math::SimdVec3 rb = bb.rot.rotate(math::SimdVec3::load3(cold.r_b_local[pt_idx]));
	const math::SimdVec3 va_after = ba.vel + math::SimdVec3::cross(ba.omega, ra);
	const math::SimdVec3 vb_after = bb.vel + math::SimdVec3::cross(bb.omega, rb);
	const math::SimdVec3 dv_after = vb_after - va_after;
	const float vn_after = math::SimdVec3::dot(dv_after, normal);
	const float vt1_after = math::SimdVec3::dot(dv_after, math::SimdVec3::load3(c.tangent1));
	const float vt2_after = math::SimdVec3::dot(dv_after, math::SimdVec3::load3(c.tangent2));
	const float vt_pre_mag = std::hypot(cold.initial_vt1, cold.initial_vt2);
	const float vt_post_mag = std::hypot(vt1_after, vt2_after);
	const float u_before = -cold.initial_vn[pt_idx];
	const math::SimdVec3 grav_a = (c.a_dynamic != 0u) ? ba.grav_delta_v : math::SimdVec3::zero();
	const math::SimdVec3 grav_b = (c.b_dynamic != 0u) ? bb.grav_delta_v : math::SimdVec3::zero();
	const float vn_grav = math::SimdVec3::dot(grav_b - grav_a, normal);
	const float u_impact = -(cold.initial_vn[pt_idx] - vn_grav);
	const float normal_thr = std::max(cold.restitution_threshold, 0.35f);
	const float e_normal = (u_before > normal_thr && u_impact > normal_thr)
		? (0.5f * c.normal_impulse[pt_idx] * std::max(0.0f, u_before - vn_after)) : 0.0f;
	const float e_skid = (vt_pre_mag > 0.05f || vt_post_mag > 0.05f)
		? std::max(0.0f, -(t1_share * 0.5f * (cold.initial_vt1 + vt1_after) + t2_share * 0.5f * (cold.initial_vt2 + vt2_after)))
		: 0.0f;
	const math::SimdVec3 pt_rel = (m.points[pt_idx].local_a + m.points[pt_idx].local_b) * 0.5f + base_offset;

	matter::ContactEvent ev{};
	ev.world_point = island_origin.translated(math::SimdDVec3::from_vec3f(pt_rel));
	ev.world_normal = normal;
	ev.impulse_vec = normal * c.normal_impulse[pt_idx]
		+ math::SimdVec3::load3(c.tangent1) * t1_share
		+ math::SimdVec3::load3(c.tangent2) * t2_share;
	ev.body_a = (slot_a < world_body_count) ? bodies.handle_at_slot(slot_a) : BodyHandle::invalid();
	ev.body_b = (slot_b < world_body_count) ? bodies.handle_at_slot(slot_b) : BodyHandle::invalid();
	ev.sub_shape_a = m.sub_a;
	ev.sub_shape_b = m.sub_b;
	ev.material_a = (m.mat_a != kInvalidIndex) ? m.mat_a : ((slot_a < world_body_count) ? mats[slot_a] : kDefaultMaterialId);
	ev.material_b = (m.mat_b != kInvalidIndex) ? m.mat_b : ((slot_b < world_body_count) ? mats[slot_b] : kDefaultMaterialId);
	ev.normal_impulse = c.normal_impulse[pt_idx];
	ev.tangent_impulse = t_share_mag;
	ev.dissipated_energy_j = e_normal + e_skid;
	ev.penetration_depth = m.points[pt_idx].penetration;
	ev.closing_speed = std::max(0.0f, u_before);
	ev.post_closing_speed = vn_after;
	ev.is_sensor = false;
	ev.is_new = (cold.is_new_mask & static_cast<uint8_t>(1u << pt_idx)) != 0u;
	return ev;
}

void append_solved_records(
	WorldCore &core,
	std::span<const rigid::SolvedContactRecord> records,
	bool do_thermal,
	bool do_ablation,
	double dt_sub) noexcept
{
	if (records.empty() || (!do_thermal && !do_ablation && core.contact_events.size() >= kMaxContactEventsPerStep)) {
		return;
	}
	const std::size_t body_count = core.bodies.size();
	for (const rigid::SolvedContactRecord &r : records) {
		const BodyHandle body_a = (r.slot_a < body_count) ? core.bodies.handle_at_slot(r.slot_a) : BodyHandle::invalid();
		const BodyHandle body_b = (r.slot_b < body_count) ? core.bodies.handle_at_slot(r.slot_b) : BodyHandle::invalid();
		if (do_thermal) {
			record_thermal_contact_pair(
				core, r.slot_a, r.slot_b, body_a, body_b, static_cast<double>(r.dissipated_energy_j), dt_sub);
		}
		const bool want_ev = (core.contact_events.size() < kMaxContactEventsPerStep);
		const bool want_abl = do_ablation && (r.closing_speed > 5.0f);
		if (!want_ev && !want_abl) {
			if (!do_thermal && !do_ablation) break;
			continue;
		}
		matter::ContactEvent ev{};
		ev.world_point = r.world_point;
		ev.world_normal = r.world_normal;
		ev.impulse_vec = r.impulse_vec;
		ev.body_a = body_a;
		ev.body_b = body_b;
		ev.sub_shape_a = r.sub_shape_a;
		ev.sub_shape_b = r.sub_shape_b;
		ev.material_a = r.material_a;
		ev.material_b = r.material_b;
		ev.normal_impulse = r.normal_impulse;
		ev.tangent_impulse = r.tangent_impulse;
		ev.dissipated_energy_j = r.dissipated_energy_j;
		ev.penetration_depth = r.penetration_depth;
		ev.closing_speed = r.closing_speed;
		ev.post_closing_speed = r.post_closing_speed;
		ev.is_sensor = false;
		ev.is_new = r.is_new;
		if (want_ev) (void)core.contact_events.try_push_back(ev);
		if (want_abl) (void)core.scratch_ablation_events.try_push_back(ev);
	}
}

void materialize_island_serial(
	WorldCore &core,
	const IslandScratch &work,
	bool do_thermal,
	bool do_ablation,
	double dt_sub) noexcept
{
	const auto compiled = std::span<const rigid::CompiledContactConstraint>(work.compiled_contacts);
	const auto cold_contacts = work.solver.cold_contacts();
	const auto manifolds = std::span<const spatial::ContactManifold>(work.local_manifolds);
	const auto bodies = std::span<const matter::LocalSolverBody>(work.local_bodies);
	const uint32_t cold_count = static_cast<uint32_t>(cold_contacts.size());
	const uint32_t manifold_count = static_cast<uint32_t>(manifolds.size());
	const uint32_t body_count = static_cast<uint32_t>(bodies.size());
	const auto mats = core.bodies.materials();
	const std::size_t world_body_count = core.bodies.size();

	if (!do_thermal && !do_ablation && core.contact_events.size() >= kMaxContactEventsPerStep) {
		return;
	}

	for (const rigid::CompiledContactConstraint &c : compiled) {
		if (c.cold_index >= cold_count) continue;
		const rigid::CompiledContactCold &cold = cold_contacts[c.cold_index];
		if (cold.manifold_index >= manifold_count) continue;
		const spatial::ContactManifold &m = manifolds[cold.manifold_index];
		const uint32_t count = std::min(c.point_count, m.point_count);
		if (count == 0u || c.local_a >= body_count || c.local_b >= body_count) continue;

		const float inv_count = kInvCountLut[count];
		const float t1_share = c.tangent1_impulse * inv_count;
		const float t2_share = c.tangent2_impulse * inv_count;
		const float t_share_mag = std::hypot(t1_share, t2_share);
		const uint32_t slot_a = (bodies[c.local_a].body_slot != kInvalidIndex) ? bodies[c.local_a].body_slot : c.local_a;
		const uint32_t slot_b = (bodies[c.local_b].body_slot != kInvalidIndex) ? bodies[c.local_b].body_slot : c.local_b;
		const math::SimdVec3 normal = math::SimdVec3::load3(c.normal);
		const math::SimdVec3 base_offset = (m.base_origin - work.island_origin).to_vec3f();
		const matter::LocalSolverBody &ba = bodies[c.local_a];
		const matter::LocalSolverBody &bb = bodies[c.local_b];

		for (uint32_t i = 0u; i < count; ++i) {
			if (!(c.normal_impulse[i] > 0.0f)) continue;
			const bool want_ev = (core.contact_events.size() < kMaxContactEventsPerStep);
			const bool want_abl = do_ablation && (std::max(0.0f, -cold.initial_vn[i]) > 5.0f);
			if (!do_thermal && !want_ev && !want_abl) {
				if (!do_ablation) return;
				continue;
			}
			const matter::ContactEvent ev = build_contact_event(
				c, cold, m, i, ba, bb, work.island_origin, normal, base_offset,
				t1_share, t2_share, t_share_mag, slot_a, slot_b, core.bodies, mats, world_body_count);
			if (do_thermal) {
				record_thermal_contact_pair(
					core, slot_a, slot_b, ev.body_a, ev.body_b, static_cast<double>(ev.dissipated_energy_j), dt_sub);
			}
			if (want_ev) (void)core.contact_events.try_push_back(ev);
			if (want_abl) (void)core.scratch_ablation_events.try_push_back(ev);
		}
	}
}

void materialize_island_parallel(WorldCore &core, const IslandScratch &work) noexcept {
	const std::size_t base = core.contact_events.size();
	if (base >= kMaxContactEventsPerStep) return;
	const std::size_t rem_cap = kMaxContactEventsPerStep - base;

	const auto compiled = std::span<const rigid::CompiledContactConstraint>(work.compiled_contacts);
	const auto cold_contacts = work.solver.cold_contacts();
	const auto manifolds = std::span<const spatial::ContactManifold>(work.local_manifolds);
	const auto bodies = std::span<const matter::LocalSolverBody>(work.local_bodies);
	const uint32_t compiled_count = static_cast<uint32_t>(compiled.size());
	const uint32_t cold_count = static_cast<uint32_t>(cold_contacts.size());
	const uint32_t manifold_count = static_cast<uint32_t>(manifolds.size());
	const uint32_t body_count = static_cast<uint32_t>(bodies.size());

	if (core.scratch_contact_prefix.try_resize(compiled_count) != ErrorCode::Ok) {
		materialize_island_serial(core, work, false, false, 0.0);
		return;
	}

	uint32_t *const prefix = core.scratch_contact_prefix.data();
	std::size_t total_active = 0u;
	uint32_t limit = 0u;
	for (; limit < compiled_count && total_active < rem_cap; ++limit) {
		prefix[limit] = static_cast<uint32_t>(total_active);
		const rigid::CompiledContactConstraint &c = compiled[limit];
		if (c.cold_index >= cold_count || c.local_a >= body_count || c.local_b >= body_count) continue;
		const rigid::CompiledContactCold &cold = cold_contacts[c.cold_index];
		if (cold.manifold_index >= manifold_count) continue;
		const uint32_t count = std::min(c.point_count, manifolds[cold.manifold_index].point_count);
		for (uint32_t i = 0u; i < count; ++i) {
			if (c.normal_impulse[i] > 0.0f) ++total_active;
		}
	}

	const std::size_t add_count = std::min(total_active, rem_cap);
	if (add_count == 0u) return;
	if (core.contact_events.try_resize(base + add_count) != ErrorCode::Ok) {
		materialize_island_serial(core, work, false, false, 0.0);
		return;
	}

	matter::ContactEvent *const out_ptr = core.contact_events.data() + base;
	const auto mats = core.bodies.materials();
	const std::size_t world_body_count = core.bodies.size();
	core.scheduler.parallel_for(limit, kParallelMaterializeGrain, [&](uint32_t begin, uint32_t end) noexcept {
		for (uint32_t k = begin; k < end; ++k) {
			const rigid::CompiledContactConstraint &c = compiled[k];
			if (c.cold_index >= cold_count || c.local_a >= body_count || c.local_b >= body_count) continue;
			const rigid::CompiledContactCold &cold = cold_contacts[c.cold_index];
			if (cold.manifold_index >= manifold_count) continue;
			const spatial::ContactManifold &m = manifolds[cold.manifold_index];
			const uint32_t count = std::min(c.point_count, m.point_count);
			if (count == 0u) continue;

			const uint32_t start_off = prefix[k];
			if (start_off >= add_count) continue;
			const float inv_count = kInvCountLut[count];
			const float t1_share = c.tangent1_impulse * inv_count;
			const float t2_share = c.tangent2_impulse * inv_count;
			const float t_share_mag = std::hypot(t1_share, t2_share);
			const uint32_t slot_a = (bodies[c.local_a].body_slot != kInvalidIndex) ? bodies[c.local_a].body_slot : c.local_a;
			const uint32_t slot_b = (bodies[c.local_b].body_slot != kInvalidIndex) ? bodies[c.local_b].body_slot : c.local_b;
			const math::SimdVec3 normal = math::SimdVec3::load3(c.normal);
			const math::SimdVec3 base_offset = (m.base_origin - work.island_origin).to_vec3f();
			const matter::LocalSolverBody &ba = bodies[c.local_a];
			const matter::LocalSolverBody &bb = bodies[c.local_b];

			uint32_t out_off = start_off;
			for (uint32_t i = 0u; i < count && out_off < add_count; ++i) {
				if (!(c.normal_impulse[i] > 0.0f)) continue;
				out_ptr[out_off++] = build_contact_event(
					c, cold, m, i, ba, bb, work.island_origin, normal, base_offset,
					t1_share, t2_share, t_share_mag, slot_a, slot_b, core.bodies, mats, world_body_count);
			}
		}
	}, substrate::JobTier::Performance);
}

} // namespace

void record_thermal_contact_pair(
	WorldCore &core,
	uint32_t slot_a,
	uint32_t slot_b,
	BodyHandle body_a,
	BodyHandle body_b,
	double dissipated_j,
	double dt_sub) noexcept
{
	if (dissipated_j > 0.0) core.thermal_rad.record_frictional_heat_pair(body_a, body_b, dissipated_j, &core.bodies);
	if (!body_a.is_valid() || !body_b.is_valid() || body_a == body_b) return;
	if (core.thermal_rad.get_temperature(body_a) <= 0.0 || core.thermal_rad.get_temperature(body_b) <= 0.0) return;
	const uint64_t key = (static_cast<uint64_t>(std::min(slot_a, slot_b)) << 32u) | static_cast<uint64_t>(std::max(slot_a, slot_b));
	for (const uint64_t prev : core.scratch_thermal_pairs.span()) if (prev == key) return;
	(void)core.scratch_thermal_pairs.try_push_back(key);
	core.thermal_rad.conduct_contact_pair(body_a, body_b, dt_sub, &core.bodies);
}

void clear_deferred_contact_events(WorldCore &core) noexcept {
	core.deferred_contact_events_pending = false;
	core.deferred_island_count = 0u;
}

void materialize_islands_contact_events(
	WorldCore &core,
	uint32_t island_count,
	bool do_thermal,
	bool do_ablation,
	double dt_sub) noexcept
{
	const uint32_t count = std::min(island_count, static_cast<uint32_t>(core.scratch_island_work.size()));
	for (uint32_t idx = 0u; idx < count; ++idx) {
		const IslandScratch &work = core.scratch_island_work[idx];
		if (!work.contacts_from_solver_scratch) {
			append_solved_records(core, work.solved_contacts.span(), do_thermal, do_ablation, dt_sub);
		} else if (!do_thermal && !do_ablation && work.compiled_contacts.size() >= kParallelMaterializeThreshold) {
			materialize_island_parallel(core, work);
		} else {
			materialize_island_serial(core, work, do_thermal, do_ablation, dt_sub);
		}
	}
}

void flush_deferred_contact_events(WorldCore &core) noexcept {
	if (!core.deferred_contact_events_pending) return;
	const uint32_t island_count = core.deferred_island_count;
	core.deferred_contact_events_pending = false;
	core.deferred_island_count = 0u;
	materialize_islands_contact_events(core, island_count, false, false, 0.0);
}

} // namespace boil::world

// Boil Physics Engine — Layer 6 Terrain Impact Routing & Multi-Domain Step Stage
// SPDX-License-Identifier: MIT

#include "L6_world/domain_stage.hpp"
#include "L5_domains/soft/soft_collision.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace boil::world {

namespace {

struct PendingTerrainImpact {
	std::size_t terrain_index = 0u;
	uint32_t terrain_slot = kInvalidIndex;
	matter::ImpactEvent event{};
};

// Mirrors CharacterSystem::apply_water_submersion() since CharacterSystem does not expose handle_at().
void apply_character_water_submersion(
	actors::CharacterVirtual &ch,
	float submerged_fraction,
	float water_density,
	math::SimdVec3 water_vel,
	math::SimdVec3 gravity,
	double dt) noexcept {
	if (!std::isfinite(submerged_fraction) || !std::isfinite(water_density) || water_density <= 0.0f ||
	    !water_vel.is_finite() || !gravity.is_finite() || !std::isfinite(dt) || dt <= 0.0) {
		return;
	}
	const double f = std::clamp(static_cast<double>(submerged_fraction), 0.0, 1.0);
	if (f <= 0.0 || ch.config.mass <= 0.0f || (ch.frame.attached && ch.frame.seated)) return;
	const double r = static_cast<double>(std::max(0.01f, ch.config.radius));
	const double cyl_h = 2.0 * static_cast<double>(std::max(0.0f, ch.config.half_height));
	const double cap_vol = units::kPi * r * r * cyl_h + (4.0 / 3.0) * units::kPi * r * r * r;
	const double sub_vol = cap_vol * f;
	const double rho = static_cast<double>(water_density);
	const double mass = static_cast<double>(ch.config.mass);
	const math::SimdDVec3 g = math::SimdDVec3::from_vec3f(gravity);

	const math::SimdDVec3 v_before = ch.velocity;
	const math::SimdDVec3 v_buoy = v_before - g * ((rho * sub_vol / mass) * dt);
	const math::SimdDVec3 wv = math::SimdDVec3::from_vec3f(water_vel);
	const math::SimdDVec3 v_rel = v_buoy - wv;
	const double area = (2.0 * r * cyl_h + units::kPi * r * r) * f;
	constexpr double kCd = 0.85;
	const double drag_rate = (0.5 * rho * kCd * area * v_rel.length() + rho * sub_vol * (g.length() > 0.0 ? 0.5 : 0.25)) / mass;
	const math::SimdDVec3 v_after = wv + v_rel * std::exp(-std::clamp(drag_rate * dt, 0.0, 50.0));
	const math::SimdDVec3 dv = v_after - v_before;
	ch.velocity += dv;
	if (ch.frame.attached && !ch.frame.seated) {
		const math::SimdDVec3 loc = math::SimdDVec3::from_vec3f(ch.frame.local_vel) + ch.last_ref_rot.inv_rotate(dv);
		ch.frame.local_vel = loc.to_vec3f();
	}
}

} // namespace

void route_terrain_impacts(
	WorldCore &core,
	std::span<const matter::ImpactEvent> impacts) noexcept {
	if (impacts.empty() || core.terrains.empty()) {
		return;
	}

	const std::size_t terrain_count = core.terrains.size();
	auto terrains = core.terrains.dense_span();

	// Deduplicate per (impactor_slot, terrain_slot), keeping the highest kinetic_energy event
	// so curved crater seams do not double-carve in the same substep.
	core::AlignedBuffer<PendingTerrainImpact> deduped;
	for (const matter::ImpactEvent &ev : impacts) {
		std::size_t matched_ti = terrain_count;
		uint32_t matched_slot = kInvalidIndex;
		for (std::size_t ti = 0u; ti < terrain_count; ++ti) {
			const TerrainEntry &entry = terrains[ti];
			if (!entry.deformable) {
				continue;
			}
			const uint32_t t_slot = core.bodies.slot_of(entry.body);
			if (t_slot != kInvalidIndex && ev.terrain_slot == t_slot) {
				matched_ti = ti;
				matched_slot = t_slot;
				break;
			}
		}
		if (matched_ti == terrain_count) {
			continue;
		}
		bool merged = false;
		if (ev.impactor_slot != kInvalidIndex) {
			for (PendingTerrainImpact &p : deduped.span()) {
				if (p.terrain_slot == matched_slot && p.event.impactor_slot == ev.impactor_slot) {
					if (ev.kinetic_energy > p.event.kinetic_energy) {
						p.event = ev;
					}
					merged = true;
					break;
				}
			}
		}
		if (!merged) {
			(void)deduped.try_push_back(PendingTerrainImpact{matched_ti, matched_slot, ev});
		}
	}

	if (deduped.empty()) {
		return;
	}

	bool any_deformed = false;
	for (const PendingTerrainImpact &pending : deduped.span()) {
		TerrainEntry &entry = terrains[pending.terrain_index];
		const TerrainHandle th = core.terrains.handle_at(pending.terrain_index);
		rebind_terrain_entry(core, th, entry);

		matter::ImpactEvent routed = pending.event;
		if (routed.terrain_material == kInvalidIndex || !core.materials.is_valid(routed.terrain_material)) {
			routed.terrain_material = entry.material;
		}
		const terrain::CraterResult res = entry.terrain.apply_impact(routed, &core.scratch_dirty_terrain);
		if (res.deformed) {
			(void)entry.edit_log.record_crater(routed);
			core.shapes.refresh_bounds(entry.shape);
			sync_single_body_bounds(core, pending.terrain_slot);
			core.manifold_cache.invalidate_slot(pending.terrain_slot);
			if (entry.sdf_shape.is_valid() && entry.sdf_payload != kInvalidIndex) {
				const float sdf_r = std::max(res.radius, routed.footprint_radius);
				const terrain::SdfCarveResult sdf_res = entry.terrain.carve_crater_sdf_world(routed.world_point, sdf_r);
				if (sdf_res.carved) {
					core.shapes.refresh_bounds(entry.sdf_shape);
					if (entry.sdf_body.is_valid()) {
						const uint32_t sdf_slot = core.bodies.slot_of(entry.sdf_body);
						core.manifold_cache.invalidate_slot(sdf_slot);
						sync_single_body_bounds(core, sdf_slot);
					}
				}
			}

			const double rx = static_cast<double>(std::max(res.radius, routed.footprint_radius)) * 1.55 + 4.0;
			const double ry = static_cast<double>(std::max(res.depth, 2.0f)) + 3.0;
			const spatial::SpaceBounds crater_bounds{
				routed.world_point,
				math::SimdDVec3(rx, ry, rx)};
			wake_dynamic_in_bounds(core, crater_bounds, 0.25);
			any_deformed = true;
		}
	}
	if (any_deformed) {
		core.broadphase.optimize();
	}
}

void step_domains_and_actors(
	WorldCore &core,
	double dt_sub,
	const substrate::AdaptiveBudget &budget) noexcept {
	const float dt_sub_f = static_cast<float>(dt_sub);

	if (core.characters.count() > 0u) {
		core.characters.sync_framed_characters(dt_sub, core.bodies);
		if (!core.waters.empty()) {
			for (actors::CharacterVirtual &ch : core.characters.characters()) {
				const float full_h = 2.0f * (std::max(0.0f, ch.config.half_height) + std::max(0.01f, ch.config.radius));
				float best_frac = 0.0f;
				float best_density = 0.0f;
				math::SimdVec3 best_vel = math::SimdVec3::zero();
				for (const fluid::WaterSolver &ws : core.waters.dense_span()) {
					const fluid::WaterSample smp = ws.sample_water(ch.position, &core.gravity);
					if (!smp.submerged) continue;
					const float frac = std::clamp((smp.depth + 0.5f * full_h) / full_h, 0.0f, 1.0f);
					if (frac > best_frac) {
						best_frac = frac;
						best_density = ws.desc().density_kg_m3;
						best_vel = smp.velocity;
					}
				}
				if (best_frac > 0.0f) {
					const math::SimdVec3 g_f32 = core.gravity.acceleration_at(ch.position).to_vec3f();
					apply_character_water_submersion(ch, best_frac, best_density, best_vel, g_f32, dt_sub);
				}
			}
		}
		core.characters.update_batch(
			dt_sub, core.bodies, core.shapes, core.broadphase,
			&core.scheduler, &core.gravity, &core.frames);
	}

	const bool defer_gpu = (core.metal != nullptr && budget.allow_gpu_offload);
	substrate::AdaptiveBudget fluid_budget = budget;
	fluid_budget.allow_gpu_offload = defer_gpu;
	if (defer_gpu) {
		core.metal->begin_deferred_batch();
	}

	{
		core::ScopedTimer timer(core.telemetry, core::StepPhase::Soft);
		for (soft::SoftBodySim &sb : core.soft_bodies.dense_span()) {
			if (!sb.is_sleeping()) {
				if (core.has_atmosphere) {
					const fluid::AirSample air = core.air.sample_air(sb.origin());
					sb.set_wind(air.wind_velocity, air.density);
				}
				(void)sb.prune_dead_pins(core.bodies);
				sb.refresh_pin_slots(core.bodies);
				sb.recenter_origin_if_far();
				if (!core.waters.empty()) {
					soft::SoftBodyConfig cfg = sb.config();
					bool in_water = false;
					bool have_min_y = false;
					float min_local_y = 0.0f;
					for (const fluid::WaterSolver &ws : core.waters.dense_span()) {
						if (!ws.is_initialized()) continue;
						const fluid::WaterVolumeDesc &wd = ws.desc();
						const double hx = 0.5 * static_cast<double>(ws.shallow_dim_x()) * static_cast<double>(ws.shallow_cell_size());
						const double hz = 0.5 * static_cast<double>(ws.shallow_dim_z()) * static_cast<double>(ws.shallow_cell_size());
						const math::SimdDVec3 lp = sb.origin() - wd.origin;
						if (!lp.is_finite() || std::abs(lp.x()) > hx || std::abs(lp.z()) > hz) continue;
						const fluid::WaterSample smp = ws.sample_water(sb.origin(), &core.gravity);
						const double wy_local = (wd.origin.translated(math::SimdDVec3(0.0, static_cast<double>(smp.surface_y), 0.0)) - sb.origin()).y();
						if (!have_min_y) {
							const auto py = sb.pos_y();
							if (py.empty()) break;
							min_local_y = py[0];
							for (std::size_t vi = 1u; vi < py.size(); ++vi) min_local_y = std::min(min_local_y, py[vi]);
							have_min_y = true;
						}
						if (!std::isfinite(wy_local) || !std::isfinite(min_local_y) ||
						    static_cast<double>(min_local_y) > wy_local + 2.0) continue;
						cfg.has_water_surface = true;
						cfg.water_surface_y_local = static_cast<float>(wy_local);
						cfg.water_density = wd.density_kg_m3;
						in_water = true;
						break;
					}
					if (!in_water) cfg.has_water_surface = false;
					sb.set_config(cfg);
				}
			}
			const math::SimdVec3 g_f32 = core.gravity.acceleration_at(sb.origin()).to_vec3f();
			soft::SoftStepParams sp{dt_sub_f, g_f32};
			const uint32_t sb_thr = std::max(sb.config().gpu_vertex_threshold, budget.soft_gpu_threshold);
			gpu::MetalRuntime *sb_gpu =
				(!sb.is_sleeping() && defer_gpu && budget.should_offload_soft(sb.vertex_count()) && sb.vertex_count() >= sb_thr)
					? core.metal
					: nullptr;
			(void)sb.step_if_awake(sp, &core.scheduler, sb_gpu, &core.bodies);
			if (sb.last_used_gpu()) {
				core.telemetry.add_gpu_dispatch();
			}
		}
		bool any_pinned_synced = false;
		const auto motion_types = core.bodies.motion_types();
		for (const soft::SoftBodySim &sb : core.soft_bodies.dense_span()) {
			if (sb.pins().empty()) continue;
			for (const soft::PinConstraint &pin : sb.pins()) {
				const uint32_t pin_slot = pin.body_handle.is_valid()
					? core.bodies.slot_of(pin.body_handle)
					: pin.body_slot;
				if (pin_slot < core.bodies.size() &&
				    motion_types[pin_slot] == static_cast<uint8_t>(matter::MotionType::Dynamic)) {
					sync_single_body_bounds(core, pin_slot);
					any_pinned_synced = true;
				}
			}
		}
		if (any_pinned_synced) {
			core.broadphase.optimize();
		}
		const std::size_t soft_count = core.soft_bodies.size();
		if (soft_count > 0u) {
			auto softs = core.soft_bodies.dense_span();
			const soft::SoftCollisionConfig sc_cfg{};
			struct SoftOrderEntry {
				uint32_t slot = kInvalidIndex;
				uint32_t dense = 0u;
				spatial::SpaceBounds padded_bounds{};
			};
			core::AlignedBuffer<SoftOrderEntry> entries;
			if (entries.try_reserve(soft_count) == ErrorCode::Ok) {
				for (std::size_t i = 0u; i < soft_count; ++i) {
					if (softs[i].is_sleeping() || softs[i].vertex_count() == 0u) continue;
					spatial::SpaceBounds b = softs[i].aggregate_bounds();
					if (!b.is_valid()) continue;
					b.pad(std::max(static_cast<double>(sc_cfg.contact_thickness), 1.5));
					(void)entries.try_push_back(SoftOrderEntry{
						core.soft_bodies.handle_at(i).index,
						static_cast<uint32_t>(i),
						b});
				}
				std::sort(entries.begin(), entries.end(), [](const SoftOrderEntry &lhs, const SoftOrderEntry &rhs) noexcept {
					return lhs.slot < rhs.slot;
				});
				const std::size_t n = entries.size();
				for (std::size_t i = 0u; i < n; ++i) {
					for (std::size_t j = i + 1u; j < n; ++j) {
						if (!entries[i].padded_bounds.overlaps(entries[j].padded_bounds)) continue;
						(void)soft::resolve_soft_body_pair_collisions(
							softs[entries[i].dense], softs[entries[j].dense], sc_cfg, dt_sub_f);
					}
				}
				for (const SoftOrderEntry &e : entries.span()) {
					soft::SoftBodySim &sb = softs[e.dense];
					(void)soft::resolve_soft_body_rigid_collisions(
						sb, core.bodies, core.shapes, core.broadphase, {}, dt_sub_f);
					sb.enforce_floor_cpu();
				}
			}
		}
		for (soft::HairSim &hair : core.hairs.dense_span()) {
			if (core.has_atmosphere) {
				const fluid::AirSample air = core.air.sample_air(hair.origin());
				hair.set_wind(air.wind_velocity, air.density);
			}
			const math::SimdVec3 g_f32 = core.gravity.acceleration_at(hair.origin()).to_vec3f();
			soft::HairStepParams hp{dt_sub_f, g_f32};
			const uint32_t hair_thr = std::max(hair.config().gpu_vertex_threshold, budget.soft_gpu_threshold);
			gpu::MetalRuntime *hair_gpu =
				(defer_gpu && budget.should_offload_soft(hair.vertex_count()) && hair.vertex_count() >= hair_thr)
					? core.metal
					: nullptr;
			(void)hair.step(hp, &core.scheduler, hair_gpu);
			if (hair.last_used_gpu()) {
				core.telemetry.add_gpu_dispatch();
			}
		}
		if (!core.fem_solids.empty()) {
			const auto positions = core.bodies.positions();
			auto lin_vels = core.bodies.linear_velocities();
			const auto inv_masses = core.bodies.inv_masses();
			const auto mtypes = core.bodies.motion_types();
			const auto active_flags = core.bodies.active_flags();
			const auto dofs = core.bodies.dof_masks();
			const auto shapes = core.bodies.shapes();
			const auto materials = core.bodies.materials();
			const std::size_t body_count = core.bodies.size();
			const uint8_t kDynamic = static_cast<uint8_t>(matter::MotionType::Dynamic);
			const spatial::QueryFilter dyn_filter{kAllLayersMask, BodyHandle::invalid(), false, true, false};
			for (soft::FemSolidSim &fem : core.fem_solids.dense_span()) {
				soft::FemSolidConfig fcfg = fem.config();
				fcfg.gravity = core.gravity.acceleration_at(fem.origin()).to_vec3f();
				fem.set_config(fcfg);
				(void)fem.step(dt_sub_f);
				const soft::FemBounds fb = fem.bounds();
				if (!fb.valid) continue;
				const math::SimdVec3 he_local = (fb.max_pt - fb.min_pt) * 0.5f;
				const math::SimdVec3 c_local = (fb.min_pt + fb.max_pt) * 0.5f;
				const spatial::SpaceBounds fem_world_b{
					fem.origin().translated(math::SimdDVec3::from_vec3f(c_local)),
					math::SimdDVec3::from_vec3f(he_local) + math::SimdDVec3::splat(0.5)};
				core.broadphase.query_aabb(fem_world_b, dyn_filter, [&](uint32_t slot) noexcept {
					if (slot >= body_count || mtypes[slot] != kDynamic || active_flags[slot] == 0u || inv_masses[slot] <= 0.0f) return;
					const geom::ShapeRecord *rec = core.shapes.find(shapes[slot]);
					if (rec == nullptr || rec->kind != geom::ShapeKind::Sphere) return;
					const float radius = rec->primitive.data.sphere.radius;
					if (!(radius > 0.0f)) return;
					const math::SimdVec3 center_local = (positions[slot] - fem.origin()).to_vec3f();
					if (center_local.x() + radius < fb.min_pt.x() || center_local.x() - radius > fb.max_pt.x() ||
					    center_local.y() + radius < fb.min_pt.y() || center_local.y() - radius > fb.max_pt.y() ||
					    center_local.z() + radius < fb.min_pt.z() || center_local.z() - radius > fb.max_pt.z()) return;
					const float raw_e = core.materials.get(materials[slot]).restitution;
					const float restitution = std::isfinite(raw_e) ? std::clamp(raw_e, 0.0f, 1.0f) : 0.0f;
					math::SimdVec3 imp_on_sphere = math::SimdVec3::zero();
					const uint32_t hits = fem.collide_sphere(
						center_local, radius, lin_vels[slot].to_vec3f(), restitution, imp_on_sphere, inv_masses[slot]);
					if (hits > 0u && imp_on_sphere.length_sq() > 0.0f && imp_on_sphere.is_finite()) {
						const math::SimdDVec3 dv = math::SimdDVec3::from_vec3f(imp_on_sphere) * static_cast<double>(inv_masses[slot]);
						const uint8_t dof = dofs[slot];
						lin_vels[slot] += math::SimdDVec3(
							(dof & matter::kDofTx) ? dv.x() : 0.0,
							(dof & matter::kDofTy) ? dv.y() : 0.0,
							(dof & matter::kDofTz) ? dv.z() : 0.0);
					}
				});
			}
		}
	}

	{
		core::ScopedTimer timer(core.telemetry, core::StepPhase::Fluid);
		for (fluid::WaterSolver &ws : core.waters.dense_span()) {
			(void)ws.step(dt_sub_f, fluid_budget);
			core.telemetry.add_gpu_dispatch(ws.last_stats().gpu_dispatches);
		}
		if (core.has_atmosphere) {
			(void)core.air.step(dt_sub, fluid_budget);
			if (core.air.using_gpu_path()) {
				core.telemetry.add_gpu_dispatch();
			}
		}
		if (defer_gpu) {
			(void)core.metal->flush_deferred_batch();
		}
	}
}

} // namespace boil::world

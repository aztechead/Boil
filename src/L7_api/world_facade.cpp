// Boil Physics Engine — Layer 7 Hermetic Public World Facade Implementation
// SPDX-License-Identifier: MIT

#include <boil/world.hpp>

#include "L6_world/step_pipeline.hpp"
#include "L6_world/world_impl.hpp"

#include <algorithm>
#include <cmath>
#include <new>

namespace boil {

struct World::Impl {
	world::WorldCore *core = nullptr;
};

World::World(Impl *impl) noexcept : m_impl(impl) {}

World::~World() noexcept {
	if (m_impl != nullptr) {
		world::destroy_world_core(m_impl->core);
		m_impl->core = nullptr;
		delete m_impl;
		m_impl = nullptr;
	}
}

Result<World *> World::create(const WorldDesc &desc) noexcept {
	auto core_res = world::create_world_core(desc);
	if (!core_res.ok()) {
		return core_res.error();
	}
	Impl *impl = new (std::nothrow) Impl{core_res.value()};
	if (impl == nullptr) {
		world::destroy_world_core(core_res.value());
		return ErrorCode::OutOfMemory;
	}
	World *w = new (std::nothrow) World(impl);
	if (w == nullptr) {
		world::destroy_world_core(impl->core);
		delete impl;
		return ErrorCode::OutOfMemory;
	}
	return w;
}

void World::destroy(World *world) noexcept {
	delete world;
}

// ---- Simulation & Power Governance ----

Result<void> World::step(double dt, uint32_t substeps) noexcept {
	return world::run_step(*m_impl->core, dt, substeps);
}

void World::set_power_profile(PowerProfile profile) noexcept {
	m_impl->core->power_profile = profile;
}

void World::set_gpu_render_active(bool active) noexcept {
	m_impl->core->gpu_render_active = active;
}

void World::set_uniform_gravity(Vec3d gravity) noexcept {
	constexpr double kMaxMag = 1.0e100;
	if (std::isfinite(gravity.x) && std::isfinite(gravity.y) && std::isfinite(gravity.z) &&
	    std::abs(gravity.x) <= kMaxMag && std::abs(gravity.y) <= kMaxMag && std::abs(gravity.z) <= kMaxMag) {
		m_impl->core->gravity.set_uniform_gravity(world::to_dvec3(gravity));
	}
}

TelemetrySnapshot World::telemetry() const noexcept {
	return m_impl->core->telemetry.snapshot();
}

uint64_t World::step_count() const noexcept {
	return m_impl->core->step_count;
}

// ---- Cosmic Reference Frames & Gravity Fields ----

Result<FrameHandle> World::create_frame(const FrameDesc &desc) noexcept {
	return world::core_create_frame(*m_impl->core, desc);
}

Result<void> World::reparent_frame(FrameHandle child, FrameHandle new_parent) noexcept {
	return m_impl->core->frames.reparent_frame(child, new_parent);
}

Result<void> World::destroy_frame(FrameHandle frame) noexcept {
	return world::core_destroy_frame(*m_impl->core, frame);
}

Result<FrameWorldStateReport> World::get_frame_world_state(FrameHandle frame) const noexcept {
	return world::core_get_frame_world_state(*m_impl->core, frame);
}

Result<void> World::set_frame_kinematics(
	FrameHandle frame, Vec3d velocity, Vec3d acceleration, Vec3d angular_velocity, Vec3d angular_acceleration) noexcept {
	return world::core_set_frame_kinematics(*m_impl->core, frame, velocity, acceleration, angular_velocity, angular_acceleration);
}

Result<uint32_t> World::add_gravity_source(const GravitySourceDesc &src) noexcept {
	return world::core_add_gravity_source(*m_impl->core, src);
}

Result<void> World::set_gravity_source_active(uint32_t id, bool active) noexcept {
	return m_impl->core->gravity.set_source_active(id, active);
}

Result<void> World::set_gravity_source_center(uint32_t id, const WorldPos &center) noexcept {
	return m_impl->core->gravity.set_source_center(id, world::to_space_pos(center));
}

void World::clear_gravity_sources() noexcept {
	m_impl->core->gravity.clear_sources();
}

Vec3d World::sample_gravity(const WorldPos &pos) const noexcept {
	return world::to_vec3d(m_impl->core->gravity.acceleration_at(world::to_space_pos(pos)));
}

// ---- Materials & Immutable Geometry Shapes ----

Result<MaterialId> World::register_material(const MaterialDesc &desc) noexcept {
	return world::core_register_material(*m_impl->core, desc);
}

Result<ShapeHandle> World::create_sphere_shape(float radius) noexcept {
	if (!std::isfinite(radius) || radius <= 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	return m_impl->core->shapes.add_primitive(geom::ConvexPrimitive::make_sphere(radius));
}

Result<ShapeHandle> World::create_box_shape(Vec3f half_extents, float convex_radius) noexcept {
	if (!std::isfinite(half_extents.x) || !std::isfinite(half_extents.y) || !std::isfinite(half_extents.z) ||
	    half_extents.x <= 0.0f || half_extents.y <= 0.0f || half_extents.z <= 0.0f ||
	    !std::isfinite(convex_radius) || convex_radius < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	return m_impl->core->shapes.add_primitive(
		geom::ConvexPrimitive::make_box(world::to_vec3(half_extents), convex_radius));
}

Result<ShapeHandle> World::create_capsule_shape(float half_height, float radius) noexcept {
	if (!std::isfinite(half_height) || !std::isfinite(radius) || half_height < 0.0f || radius <= 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	return m_impl->core->shapes.add_primitive(geom::ConvexPrimitive::make_capsule(half_height, radius));
}

Result<ShapeHandle> World::create_tapered_capsule_shape(
	float half_height, float top_radius, float bottom_radius) noexcept {
	return world::core_create_tapered_capsule(*m_impl->core, half_height, top_radius, bottom_radius);
}

Result<ShapeHandle> World::create_cylinder_shape(float half_height, float radius, float convex_radius) noexcept {
	if (!std::isfinite(half_height) || !std::isfinite(radius) || !std::isfinite(convex_radius) ||
	    half_height <= 0.0f || radius <= 0.0f || convex_radius < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	return m_impl->core->shapes.add_primitive(
		geom::ConvexPrimitive::make_cylinder(half_height, radius, convex_radius));
}

Result<ShapeHandle> World::create_tapered_cylinder_shape(
	float half_height, float top_radius, float bottom_radius, float convex_radius) noexcept {
	return world::core_create_tapered_cylinder(*m_impl->core, half_height, top_radius, bottom_radius, convex_radius);
}

Result<ShapeHandle> World::create_plane_shape(Vec3f normal, float constant) noexcept {
	if (!std::isfinite(normal.x) || !std::isfinite(normal.y) || !std::isfinite(normal.z) ||
	    !std::isfinite(constant)) {
		return ErrorCode::InvalidArgument;
	}
	const math::SimdVec3 n = world::to_vec3(normal);
	if (n.length_sq() <= 1.0e-12f) {
		return ErrorCode::DegenerateGeometry;
	}
	return m_impl->core->shapes.add_primitive(geom::ConvexPrimitive::make_plane(n.normalized(), constant));
}

Result<ShapeHandle> World::create_convex_hull_shape(std::span<const Vec3f> points, float convex_radius) noexcept {
	return world::core_create_convex_hull(*m_impl->core, points, convex_radius);
}

Result<ShapeHandle> World::create_triangle_mesh_shape(
	std::span<const Vec3f> vertices, std::span<const uint32_t> indices, MaterialId material) noexcept {
	return world::core_create_triangle_mesh(*m_impl->core, vertices, indices, material);
}

Result<ShapeHandle> World::create_compound_shape(std::span<const CompoundChildDesc> children) noexcept {
	return world::core_create_compound(*m_impl->core, children);
}

Result<ShapeHandle> World::create_scaled_shape(ShapeHandle child, Vec3f scale) noexcept {
	return world::core_create_scaled_shape(*m_impl->core, child, scale);
}

Result<ShapeHandle> World::create_transformed_shape(ShapeHandle child, Vec3f local_pos, Quatf local_rot) noexcept {
	return world::core_create_transformed_shape(*m_impl->core, child, local_pos, local_rot);
}

Result<ShapeHandle> World::create_offset_com_shape(ShapeHandle child, Vec3f com_offset) noexcept {
	return world::core_create_offset_com_shape(*m_impl->core, child, com_offset);
}

Result<void> World::set_compound_child_enabled(ShapeHandle compound, uint32_t child_index, bool enabled) noexcept {
	return world::core_set_compound_child_enabled(*m_impl->core, compound, child_index, enabled);
}

bool World::destroy_shape(ShapeHandle shape) noexcept {
	return world::core_destroy_shape(*m_impl->core, shape);
}

// ---- Rigid Bodies (Single & SoA Batch) ----

Result<BodyHandle> World::create_body(const BodyDesc &desc) noexcept {
	return world::core_create_body(*m_impl->core, desc);
}

Result<void> World::create_bodies_batch(std::span<const BodyDesc> descs, std::span<BodyHandle> out_handles) noexcept {
	return world::core_create_bodies_batch(*m_impl->core, descs, out_handles);
}

bool World::destroy_body(BodyHandle body) noexcept {
	return world::core_destroy_body(*m_impl->core, body);
}

bool World::is_body_alive(BodyHandle body) const noexcept {
	return m_impl->core->bodies.is_alive(body);
}

uint32_t World::body_count() const noexcept {
	return static_cast<uint32_t>(m_impl->core->bodies.size());
}

uint32_t World::active_body_count() const noexcept {
	return static_cast<uint32_t>(m_impl->core->bodies.active_count());
}

Result<WorldPose> World::get_body_pose(BodyHandle body) const noexcept {
	const uint32_t slot = m_impl->core->bodies.slot_of(body);
	if (slot == kInvalidIndex) {
		return ErrorCode::InvalidHandle;
	}
	return WorldPose{
		world::to_world_pos(m_impl->core->bodies.positions()[slot]),
		world::to_quatd(m_impl->core->bodies.rotations()[slot]),
	};
}

Result<Vec3d> World::get_body_linear_velocity(BodyHandle body) const noexcept {
	const uint32_t slot = m_impl->core->bodies.slot_of(body);
	if (slot == kInvalidIndex) {
		return ErrorCode::InvalidHandle;
	}
	return world::to_vec3d(m_impl->core->bodies.linear_velocities()[slot]);
}

Result<Vec3d> World::get_body_angular_velocity(BodyHandle body) const noexcept {
	const uint32_t slot = m_impl->core->bodies.slot_of(body);
	if (slot == kInvalidIndex) {
		return ErrorCode::InvalidHandle;
	}
	return world::to_vec3d(m_impl->core->bodies.angular_velocities()[slot]);
}

Result<void> World::set_body_pose(BodyHandle body, const WorldPose &pose, bool activate) noexcept {
	return world::core_set_body_pose(*m_impl->core, body, pose, activate);
}

Result<void> World::set_body_velocity(BodyHandle body, Vec3d linear, Vec3d angular, bool activate) noexcept {
	return world::core_set_body_velocity(*m_impl->core, body, linear, angular, activate);
}

Result<void> World::apply_force(BodyHandle body, Vec3d force) noexcept {
	if (!m_impl->core->bodies.is_alive(body)) {
		return ErrorCode::InvalidHandle;
	}
	return m_impl->core->bodies.apply_force(body, world::to_dvec3(force), true)
		? Result<void>::success()
		: ErrorCode::InvalidArgument;
}

Result<void> World::apply_torque(BodyHandle body, Vec3d torque) noexcept {
	if (!m_impl->core->bodies.is_alive(body)) {
		return ErrorCode::InvalidHandle;
	}
	return m_impl->core->bodies.apply_torque(body, world::to_dvec3(torque), true)
		? Result<void>::success()
		: ErrorCode::InvalidArgument;
}

Result<void> World::apply_impulse(BodyHandle body, Vec3d impulse) noexcept {
	if (!m_impl->core->bodies.is_alive(body)) {
		return ErrorCode::InvalidHandle;
	}
	return m_impl->core->bodies.apply_impulse(body, world::to_dvec3(impulse), true)
		? Result<void>::success()
		: ErrorCode::InvalidArgument;
}

Result<void> World::apply_impulse_at_offset(BodyHandle body, Vec3d impulse, Vec3d local_offset) noexcept {
	const uint32_t slot = m_impl->core->bodies.slot_of(body);
	if (slot == kInvalidIndex) {
		return ErrorCode::InvalidHandle;
	}
	const math::SimdDVec3 world_off = m_impl->core->bodies.rotations()[slot].rotate(world::to_dvec3(local_offset));
	return m_impl->core->bodies.apply_impulse_at_offset(body, world::to_dvec3(impulse), world_off, true)
		? Result<void>::success()
		: ErrorCode::InvalidArgument;
}

Result<void> World::set_body_solver_overrides(
	BodyHandle body, uint8_t min_vel_iters, uint8_t min_pos_iters, uint8_t min_substeps) noexcept {
	return world::core_set_body_solver_overrides(*m_impl->core, body, min_vel_iters, min_pos_iters, min_substeps);
}

Result<void> World::set_body_internal_angular_momentum(BodyHandle body, Vec3d local_L) noexcept {
	return world::core_set_body_internal_angular_momentum(*m_impl->core, body, local_L);
}

Result<void> World::set_body_mass_properties_conserving_momentum(
	BodyHandle body, float new_mass, Vec3f new_inertia_diag, Vec3d com_shift_local) noexcept {
	return world::core_set_body_mass_properties_conserving_momentum(
		*m_impl->core, body, new_mass, new_inertia_diag, com_shift_local);
}

Result<double> World::get_body_proper_time(BodyHandle body) const noexcept {
	return world::core_get_body_proper_time(*m_impl->core, body);
}

Result<float> World::get_body_surface_temp_k(BodyHandle body) const noexcept {
	return world::core_get_body_surface_temp_k(*m_impl->core, body);
}

uint64_t World::state_hash() const noexcept {
	return world::core_world_state_hash(*m_impl->core);
}

// ---- Constraints (All 12 Joint Types) ----

Result<ConstraintHandle> World::create_joint(const JointDesc &desc) noexcept {
	return world::core_create_joint(*m_impl->core, desc);
}

bool World::destroy_joint(ConstraintHandle joint) noexcept {
	return world::core_destroy_joint(*m_impl->core, joint);
}

uint32_t World::joint_count() const noexcept {
	return static_cast<uint32_t>(m_impl->core->constraints.size());
}

bool World::is_joint_broken(ConstraintHandle joint) const noexcept {
	return world::core_is_joint_broken(*m_impl->core, joint);
}

Result<JointReactionReport> World::get_joint_reaction(ConstraintHandle joint) const noexcept {
	return world::core_get_joint_reaction(*m_impl->core, joint);
}

// ---- Deformable Terrain (HeightField + Optional Volumetric SDF) ----

Result<TerrainHandle> World::create_terrain(const TerrainDesc &desc) noexcept {
	return world::core_create_terrain(*m_impl->core, desc);
}

Result<CraterReport> World::apply_terrain_crater(
	TerrainHandle terrain, const WorldPos &world_point, float kinetic_energy_j, float footprint_radius) noexcept {
	return world::core_apply_terrain_crater(*m_impl->core, terrain, world_point, kinetic_energy_j, footprint_radius);
}

Result<double> World::carve_terrain_tunnel(
	TerrainHandle terrain, const WorldPos &start, const WorldPos &end, float radius) noexcept {
	return world::core_carve_terrain_tunnel(*m_impl->core, terrain, start, end, radius);
}

Result<float> World::sample_terrain_height(TerrainHandle terrain, double world_x, double world_z) const noexcept {
	return world::core_sample_terrain_height(*m_impl->core, terrain, world_x, world_z);
}

Result<double> World::sample_terrain_height(TerrainHandle terrain, const WorldPos &world_pos) const noexcept {
	return world::core_sample_terrain_height_pos(*m_impl->core, terrain, world_pos);
}

uint64_t World::terrain_revision(TerrainHandle terrain) const noexcept {
	const world::TerrainEntry *entry = m_impl->core->terrains.find(terrain);
	if (entry == nullptr) {
		return 0u;
	}
	const geom::HeightFieldGrid *hf = m_impl->core->shapes.heightfield(entry->hf_payload);
	return (hf != nullptr) ? hf->revision() : 0u;
}

// ---- 2-Way Air & Water Fluid Media ----

Result<FluidHandle> World::create_water_volume(const WaterDesc &desc) noexcept {
	return world::core_create_water_volume(*m_impl->core, desc);
}

Result<WaterSampleReport> World::sample_water(FluidHandle water, const WorldPos &pos) const noexcept {
	const fluid::WaterSolver *ws = m_impl->core->waters.find(water);
	if (ws == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	const fluid::WaterSample s = ws->sample_water(world::to_space_pos(pos), &m_impl->core->gravity);
	const float depth = s.submerged ? std::max(0.0f, s.depth) : 0.0f;
	return WaterSampleReport{s.surface_y, depth, world::to_vec3f(s.velocity), s.pressure, s.submerged, s.pressure_pa};
}

Result<void> World::set_atmosphere(const AtmosphereDesc &desc) noexcept {
	return world::core_set_atmosphere(*m_impl->core, desc);
}

Result<void> World::set_ambient_wind(Vec3f ambient_wind) noexcept {
	return world::core_set_ambient_wind(*m_impl->core, ambient_wind);
}

Result<void> World::add_aero_surface(const AeroSurfaceDesc &surface) noexcept {
	return world::core_add_aero_surface(*m_impl->core, surface);
}

Result<void> World::set_aero_surface_deflection(uint32_t surface_index, float deflection_rad) noexcept {
	return world::core_set_aero_surface_deflection(*m_impl->core, surface_index, deflection_rad);
}

Result<uint32_t> World::add_hydro_surface(FluidHandle water, const AeroSurfaceDesc &surface) noexcept {
	return world::core_add_hydro_surface(*m_impl->core, water, surface);
}

Result<void> World::set_hydro_surface_deflection(
	FluidHandle water, uint32_t surface_index, float deflection_rad) noexcept {
	return world::core_set_hydro_surface_deflection(*m_impl->core, water, surface_index, deflection_rad);
}

Result<void> World::set_body_buoyancy_params(
	FluidHandle water, BodyHandle body, float displaced_volume_m3, float ballast_mass_kg,
	Vec3f cob_offset_local, Vec3f added_mass_diag) noexcept {
	return world::core_set_body_buoyancy_params(
		*m_impl->core, water, body, displaced_volume_m3, ballast_mass_kg, cob_offset_local, added_mass_diag);
}

AirSampleReport World::sample_air(const WorldPos &pos) const noexcept {
	if (!m_impl->core->has_atmosphere) {
		return AirSampleReport{};
	}
	const fluid::AirSample s = m_impl->core->air.sample_air(world::to_space_pos(pos));
	return AirSampleReport{s.altitude, s.density, s.pressure, s.speed_of_sound, world::to_vec3f(s.wind_velocity), s.temperature_k};
}

// ---- Soft Matter, Strand Hair & Actors (Characters, Vehicles, Ragdolls) ----

Result<SoftBodyHandle> World::create_cloth_grid(
	const WorldPos &origin, uint32_t nx, uint32_t nz, float spacing, float total_mass,
	bool pin_top_corners, bool horizontal_xz) noexcept {
	return world::core_create_cloth_grid(
		*m_impl->core, origin, nx, nz, spacing, total_mass, pin_top_corners, horizontal_xz);
}

Result<uint32_t> World::soft_body_vertex_count(SoftBodyHandle sb) const noexcept {
	const soft::SoftBodySim *sim = m_impl->core->soft_bodies.find(sb);
	if (sim == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	return sim->vertex_count();
}

Result<void> World::set_soft_body_floor(SoftBodyHandle sb, bool enabled, float floor_y) noexcept {
	return world::core_set_soft_body_floor(*m_impl->core, sb, enabled, floor_y);
}

Result<void> World::pin_soft_body_vertex(
	SoftBodyHandle sb, uint32_t vertex, BodyHandle body, Vec3f local_anchor, float compliance) noexcept {
	return world::core_pin_soft_body_vertex(*m_impl->core, sb, vertex, body, local_anchor, compliance);
}

Result<void> World::tether_soft_body_vertex(
	SoftBodyHandle sb, uint32_t vertex, BodyHandle body, Vec3f local_anchor,
	float rest_length, float compliance, bool tension_only) noexcept {
	return world::core_tether_soft_body_vertex(
		*m_impl->core, sb, vertex, body, local_anchor, rest_length, compliance, tension_only);
}

Result<void> World::set_soft_body_params(
	SoftBodyHandle sb, float bend_compliance, float stretch_compliance,
	float drag_coeff, float linear_damping, uint32_t substeps, uint32_t iterations) noexcept {
	return world::core_set_soft_body_params(
		*m_impl->core, sb, bend_compliance, stretch_compliance, drag_coeff, linear_damping, substeps, iterations);
}

Result<void> World::set_soft_body_velocity(SoftBodyHandle sb, Vec3f velocity) noexcept {
	return world::core_set_soft_body_velocity(*m_impl->core, sb, velocity);
}

Result<WorldPos> World::get_soft_body_origin(SoftBodyHandle sb) const noexcept {
	return world::core_get_soft_body_origin(*m_impl->core, sb);
}

Result<uint32_t> World::get_soft_body_vertices(SoftBodyHandle sb, std::span<Vec3f> out_local_pos) const noexcept {
	return world::core_get_soft_body_vertices(*m_impl->core, sb, out_local_pos);
}

Result<void> World::apply_soft_body_impulse(SoftBodyHandle sb, uint32_t vertex, Vec3f impulse) noexcept {
	return world::core_apply_soft_body_impulse(*m_impl->core, sb, vertex, impulse);
}

bool World::destroy_soft_body(SoftBodyHandle sb) noexcept {
	return world::core_destroy_soft_body(*m_impl->core, sb);
}

Result<HairHandle> World::create_hair(const HairDesc &desc) noexcept {
	return world::core_create_hair(*m_impl->core, desc);
}

Result<void> World::set_hair_head_collider(HairHandle hair, Vec3f local_center, float radius) noexcept {
	return world::core_set_hair_head_collider(*m_impl->core, hair, local_center, radius);
}

Result<uint32_t> World::get_hair_vertices(HairHandle hair, std::span<Vec3f> out_local_pos) const noexcept {
	return world::core_get_hair_vertices(*m_impl->core, hair, out_local_pos);
}

bool World::destroy_hair(HairHandle hair) noexcept {
	return world::core_destroy_hair(*m_impl->core, hair);
}

Result<CharacterHandle> World::create_character(const CharacterDesc &desc) noexcept {
	return world::core_create_character(*m_impl->core, desc);
}

Result<void> World::set_character_desired_velocity(CharacterHandle ch, Vec3d velocity) noexcept {
	actors::CharacterVirtual *cv = m_impl->core->characters.get(ch);
	if (cv == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	const math::SimdDVec3 v = world::to_dvec3(velocity);
	constexpr double kMaxMag = 1.0e100;
	if (!v.is_finite() || std::abs(v.x()) > kMaxMag || std::abs(v.y()) > kMaxMag || std::abs(v.z()) > kMaxMag) {
		return ErrorCode::InvalidArgument;
	}
	cv->velocity = v;
	return Result<void>::success();
}

Result<void> World::set_character_horizontal_velocity(CharacterHandle ch, Vec3d velocity) noexcept {
	return world::core_set_character_horizontal_velocity(*m_impl->core, ch, velocity);
}

Result<void> World::jump_character(CharacterHandle ch, double jump_speed) noexcept {
	return world::core_jump_character(*m_impl->core, ch, jump_speed);
}

Result<WorldPos> World::get_character_position(CharacterHandle ch) const noexcept {
	const actors::CharacterVirtual *cv = m_impl->core->characters.get(ch);
	if (cv == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	return world::to_world_pos(cv->position);
}

Result<CharacterStateReport> World::get_character_state(CharacterHandle ch) const noexcept {
	return world::core_get_character_state(*m_impl->core, ch);
}

bool World::destroy_character(CharacterHandle ch) noexcept {
	return world::core_destroy_character(*m_impl->core, ch);
}

Result<VehicleHandle> World::create_vehicle(const VehicleDesc &desc, std::span<const WheelDesc> wheels) noexcept {
	return world::core_create_vehicle(*m_impl->core, desc, wheels);
}

Result<void> World::set_vehicle_input(VehicleHandle vehicle, const VehicleInputDesc &input) noexcept {
	return world::core_set_vehicle_input(*m_impl->core, vehicle, input);
}

Result<uint32_t> World::get_vehicle_wheels(VehicleHandle vehicle, std::span<WheelStateReport> out_states) const noexcept {
	return world::core_get_vehicle_wheels(*m_impl->core, vehicle, out_states);
}

bool World::destroy_vehicle(VehicleHandle vehicle) noexcept {
	return world::core_destroy_vehicle(*m_impl->core, vehicle);
}

Result<RagdollHandle> World::create_ragdoll_humanoid_16(const RagdollDesc &desc) noexcept {
	return world::core_create_ragdoll_humanoid_16(*m_impl->core, desc);
}

Result<uint32_t> World::get_ragdoll_bones(RagdollHandle ragdoll, std::span<BodyHandle> out_bodies) const noexcept {
	return world::core_get_ragdoll_bones(*m_impl->core, ragdoll, out_bodies);
}

bool World::destroy_ragdoll(RagdollHandle ragdoll) noexcept {
	return world::core_destroy_ragdoll(*m_impl->core, ragdoll);
}

// ---- Lock-Free Interstellar Spatial Queries ----

RayHitReport World::ray_cast(
	const WorldPos &origin, Vec3d direction, double max_distance, const QueryFilterDesc &filter) const noexcept {
	return world::core_ray_cast(*m_impl->core, origin, direction, max_distance, filter);
}

uint32_t World::overlap_sphere(
	const WorldPos &center, double radius, const QueryFilterDesc &filter, std::span<BodyHandle> out_bodies) const noexcept {
	return world::core_overlap_sphere(*m_impl->core, center, radius, filter, out_bodies);
}

} // namespace boil

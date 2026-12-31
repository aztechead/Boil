// Boil Physics Engine — Layer 7 Hermetic Public World Facade Implementation
// SPDX-License-Identifier: MIT

#include <boil/world.hpp>

#include "L6_world/step_pipeline.hpp"
#include "L6_world/world_impl.hpp"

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
	if (std::isfinite(gravity.x) && std::isfinite(gravity.y) && std::isfinite(gravity.z)) {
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
	return m_impl->core->frames.destroy_frame(frame, false);
}

Result<uint32_t> World::add_gravity_source(const GravitySourceDesc &src) noexcept {
	return world::core_add_gravity_source(*m_impl->core, src);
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

Result<ShapeHandle> World::create_cylinder_shape(float half_height, float radius, float convex_radius) noexcept {
	if (!std::isfinite(half_height) || !std::isfinite(radius) || !std::isfinite(convex_radius) ||
	    half_height <= 0.0f || radius <= 0.0f || convex_radius < 0.0f) {
		return ErrorCode::InvalidArgument;
	}
	return m_impl->core->shapes.add_primitive(
		geom::ConvexPrimitive::make_cylinder(half_height, radius, convex_radius));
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

bool World::destroy_shape(ShapeHandle shape) noexcept {
	return m_impl->core->shapes.remove(shape);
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
	const uint32_t slot = m_impl->core->bodies.slot_of(body);
	if (slot == kInvalidIndex) {
		return ErrorCode::InvalidHandle;
	}
	const math::SimdDVec3 v = world::to_dvec3(linear);
	const math::SimdDVec3 w = world::to_dvec3(angular);
	if (!v.is_finite() || !w.is_finite()) {
		return ErrorCode::InvalidArgument;
	}
	m_impl->core->bodies.linear_velocities()[slot] = v;
	m_impl->core->bodies.angular_velocities()[slot] = w;
	if (activate) {
		(void)m_impl->core->bodies.activate(body);
	}
	return Result<void>::success();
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
	const fluid::WaterSample s = ws->sample_water(world::to_space_pos(pos));
	const float depth = s.submerged ? std::max(0.0f, s.depth) : 0.0f;
	return WaterSampleReport{s.surface_y, depth, world::to_vec3f(s.velocity), s.pressure, s.submerged};
}

Result<void> World::set_atmosphere(const AtmosphereDesc &desc) noexcept {
	return world::core_set_atmosphere(*m_impl->core, desc);
}

Result<void> World::add_aero_surface(const AeroSurfaceDesc &surface) noexcept {
	return world::core_add_aero_surface(*m_impl->core, surface);
}

AirSampleReport World::sample_air(const WorldPos &pos) const noexcept {
	if (!m_impl->core->has_atmosphere) {
		return AirSampleReport{};
	}
	const fluid::AirSample s = m_impl->core->air.sample_air(world::to_space_pos(pos));
	return AirSampleReport{s.altitude, s.density, s.pressure, s.speed_of_sound, world::to_vec3f(s.wind_velocity)};
}

// ---- Soft Matter & Parallel Characters ----

Result<SoftBodyHandle> World::create_cloth_grid(
	const WorldPos &origin, uint32_t nx, uint32_t nz, float spacing, float total_mass, bool pin_top_corners) noexcept {
	return world::core_create_cloth_grid(*m_impl->core, origin, nx, nz, spacing, total_mass, pin_top_corners);
}

Result<uint32_t> World::soft_body_vertex_count(SoftBodyHandle sb) const noexcept {
	const soft::SoftBodySim *sim = m_impl->core->soft_bodies.find(sb);
	if (sim == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	return sim->vertex_count();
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
	if (!v.is_finite()) {
		return ErrorCode::InvalidArgument;
	}
	cv->velocity = v;
	return Result<void>::success();
}

Result<WorldPos> World::get_character_position(CharacterHandle ch) const noexcept {
	const actors::CharacterVirtual *cv = m_impl->core->characters.get(ch);
	if (cv == nullptr) {
		return ErrorCode::InvalidHandle;
	}
	return world::to_world_pos(cv->position);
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

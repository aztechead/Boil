// Boil Physics Engine — Layer 6 Internal World Core Implementation
// SPDX-License-Identifier: MIT

#include "L6_world/world_impl.hpp"

#include "L4_spatial/query_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <new>

namespace boil::world {

namespace {

[[nodiscard]] substrate::JobSchedulerConfig make_scheduler_config(uint32_t worker_threads) noexcept {
	substrate::JobSchedulerConfig cfg{};
	if (worker_threads > 0u) {
		cfg.perf_workers = (worker_threads > 1u) ? (worker_threads - 1u) : 0u;
		cfg.eff_workers = 0u;
	}
	return cfg;
}

[[nodiscard]] bool file_exists(const char *path) noexcept {
	if (path == nullptr || path[0] == '\0') return false;
	std::FILE *fp = std::fopen(path, "rb");
	if (fp == nullptr) return false;
	std::fclose(fp);
	return true;
}

[[nodiscard]] inline bool is_finite3f(Vec3f v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] inline bool is_finite3d(Vec3d v) noexcept {
	return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] geom::MassProperties derive_shape_mass_props(
	const geom::ShapeStore &shapes, ShapeHandle h, float density, uint32_t depth = 0u) noexcept {
	geom::MassProperties out{};
	if (depth >= 12u || !h.is_valid() || density <= 0.0f) return out;
	const geom::ShapeRecord *rec = shapes.find(h);
	if (rec == nullptr) return out;
	switch (rec->kind) {
	case geom::ShapeKind::Sphere:
	case geom::ShapeKind::Box:
	case geom::ShapeKind::Capsule:
	case geom::ShapeKind::TaperedCapsule:
	case geom::ShapeKind::Cylinder:
	case geom::ShapeKind::TaperedCylinder:
	case geom::ShapeKind::Triangle:
		return geom::mass_properties(rec->primitive, density);
	case geom::ShapeKind::ConvexHull: {
		const geom::ConvexHull *hull = shapes.hull(rec->payload_index);
		return (hull != nullptr && hull->valid()) ? hull->mass_properties(density) : out;
	}
	case geom::ShapeKind::Compound: {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr || comp->empty()) return out;
		double tm = 0.0, tv = 0.0, ix = 0.0, iy = 0.0, iz = 0.0;
		math::SimdDVec3 com = math::SimdDVec3::zero();
		for (uint32_t i = 0u; i < comp->child_count(); ++i) {
			const geom::CompoundChild &ch = comp->child(i);
			const geom::MassProperties cp = derive_shape_mass_props(shapes, ch.shape, density, depth + 1u);
			if (cp.mass <= 0.0f) continue;
			const double m = static_cast<double>(cp.mass);
			const math::SimdDVec3 p = math::SimdDVec3::from_vec3f(ch.pos);
			tm += m; tv += static_cast<double>(cp.volume); com += p * m;
			ix += static_cast<double>(cp.inertia.c[0].x()) + m * (p.y() * p.y() + p.z() * p.z());
			iy += static_cast<double>(cp.inertia.c[1].y()) + m * (p.x() * p.x() + p.z() * p.z());
			iz += static_cast<double>(cp.inertia.c[2].z()) + m * (p.x() * p.x() + p.y() * p.y());
		}
		if (tm > 0.0) {
			out.mass = static_cast<float>(tm);
			out.volume = static_cast<float>(tv);
			out.center_of_mass = (com / tm).to_vec3f();
			out.inertia = math::SimdMat44::scale(math::SimdVec3(
				static_cast<float>(std::max(ix, 1.0e-5)),
				static_cast<float>(std::max(iy, 1.0e-5)),
				static_cast<float>(std::max(iz, 1.0e-5))));
		}
		return out;
	}
	case geom::ShapeKind::Scaled: {
		geom::MassProperties cp = derive_shape_mass_props(shapes, rec->decorator.child, density, depth + 1u);
		const math::SimdVec3 s = rec->decorator.scale.abs();
		const float vs = s.x() * s.y() * s.z();
		cp.mass *= vs; cp.volume *= vs;
		cp.inertia = math::SimdMat44::scale(math::SimdVec3(
			cp.inertia.c[0].x() * vs * 0.5f * (s.y() * s.y() + s.z() * s.z()),
			cp.inertia.c[1].y() * vs * 0.5f * (s.x() * s.x() + s.z() * s.z()),
			cp.inertia.c[2].z() * vs * 0.5f * (s.x() * s.x() + s.y() * s.y())));
		return cp;
	}
	case geom::ShapeKind::Transformed:
	case geom::ShapeKind::OffsetCom:
		return derive_shape_mass_props(shapes, rec->decorator.child, density, depth + 1u);
	default: return out;
	}
}

[[nodiscard]] matter::BodyCreateDesc make_body_create_desc(
	const WorldCore &core, const BodyDesc &desc) noexcept {
	matter::BodyCreateDesc out{};
	out.position = to_space_pos(desc.position);
	out.rotation = to_dquat(desc.rotation);
	out.linear_velocity = to_dvec3(desc.linear_velocity);
	out.angular_velocity = to_dvec3(desc.angular_velocity);
	out.shape = desc.shape; out.frame = desc.frame; out.material = desc.material;
	out.layer = desc.layer; out.mask = desc.collision_mask;
	out.motion_type = static_cast<matter::MotionType>(static_cast<uint8_t>(desc.motion_type));
	out.quality = static_cast<matter::MotionQuality>(static_cast<uint8_t>(desc.motion_quality));
	out.dof_mask = desc.dof_mask;
	out.linear_damping = desc.linear_damping; out.angular_damping = desc.angular_damping;
	out.start_active = desc.start_active; out.user_data = desc.user_data;

	const bool dyn = (desc.motion_type == MotionType::Dynamic);
	const bool auto_m = dyn && (desc.mass == 0.0f);
	const bool auto_i = dyn && (desc.inertia_diag.x == 0.0f && desc.inertia_diag.y == 0.0f && desc.inertia_diag.z == 0.0f);
	if (auto_m || auto_i) {
		const geom::MassProperties mp = derive_shape_mass_props(core.shapes, desc.shape, core.materials.get(desc.material).density);
		const float dm = (mp.mass > 1.0e-5f) ? mp.mass : 1.0f;
		const float fm = auto_m ? dm : desc.mass;
		out.mass = fm;
		if (auto_i) {
			const float sc = (mp.mass > 1.0e-5f) ? (fm / mp.mass) : (fm * (1.0f / 6.0f));
			const float ix = (mp.mass > 1.0e-5f) ? std::max(mp.inertia.c[0].x() * sc, 1.0e-5f) : std::max(sc, 1.0e-5f);
			const float iy = (mp.mass > 1.0e-5f) ? std::max(mp.inertia.c[1].y() * sc, 1.0e-5f) : std::max(sc, 1.0e-5f);
			const float iz = (mp.mass > 1.0e-5f) ? std::max(mp.inertia.c[2].z() * sc, 1.0e-5f) : std::max(sc, 1.0e-5f);
			out.inertia_diag = math::SimdVec3(ix, iy, iz);
		} else {
			out.inertia_diag = to_vec3(desc.inertia_diag);
		}
	} else {
		out.mass = desc.mass;
		out.inertia_diag = to_vec3(desc.inertia_diag);
	}
	return out;
}

[[nodiscard]] rigid::ConstraintDesc make_constraint_desc(
	const JointDesc &d, uint32_t slot_a, uint32_t slot_b) noexcept {
	rigid::ConstraintDesc out{};
	out.kind = static_cast<rigid::ConstraintKind>(static_cast<uint8_t>(d.kind));
	out.body_a = slot_a; out.body_b = slot_b;
	out.dof_locked_mask = d.dof_locked_mask; out.enable_limits = d.has_limits;
	out.local_pos_a = to_vec3(d.local_pos_a); out.local_pos_b = to_vec3(d.local_pos_b);
	out.local_axis_a = to_vec3(d.local_axis_a); out.local_axis_b = to_vec3(d.local_axis_b);
	out.local_normal_a = to_vec3(d.local_normal_a); out.local_normal_b = to_vec3(d.local_normal_b);
	out.ref_rel_rot = to_quat(d.ref_rel_rot);
	out.fixed_point_a = out.path_p0 = to_vec3(d.local_pos_a);
	out.fixed_point_b = out.path_p1 = to_vec3(d.local_pos_b);
	out.min_limit = d.min_limit; out.max_limit = d.max_limit;
	out.twist_min = d.twist_min; out.twist_max = d.twist_max; out.ratio = d.ratio;
	out.spring = rigid::SpringSettings{d.frequency_hz, d.damping_ratio};
	out.motor.mode = static_cast<rigid::MotorMode>(static_cast<uint8_t>(d.motor_mode));
	out.motor.target_velocity = (d.motor_mode == JointMotorMode::Velocity) ? d.motor_target : 0.0f;
	out.motor.target_position = (d.motor_mode == JointMotorMode::Position) ? d.motor_target : 0.0f;
	out.motor.kp = d.motor_kp; out.motor.kd = d.motor_kd; out.motor.max_force_torque = d.motor_max_effort;
	out.break_force = d.break_force; out.break_torque = d.break_torque;
	if (d.kind == JointKind::SixDof && d.has_limits) {
		out.dof_limited_mask = static_cast<uint8_t>((~d.dof_locked_mask) & 0x3Fu);
		for (int i = 0; i < 6; ++i) { out.dof_min[i] = d.min_limit; out.dof_max[i] = d.max_limit; }
	}
	return out;
}

} // namespace

Result<WorldCore *> create_world_core(const WorldDesc &desc) noexcept {
	if (!is_finite3d(desc.uniform_gravity)) return ErrorCode::InvalidArgument;
	WorldCore *core = new (std::nothrow) WorldCore(make_scheduler_config(desc.worker_threads));
	if (core == nullptr) return ErrorCode::OutOfMemory;
	core->power_profile = desc.power_profile;
	core->enable_metal_gpu = desc.enable_metal_gpu;
	core->gpu_render_active = desc.gpu_render_active;
	core->gravity.set_uniform_gravity(to_dvec3(desc.uniform_gravity));

	const std::size_t body_cap = std::min<std::size_t>(std::max<uint32_t>(desc.max_bodies, 64u), 65536u);
	const uint32_t contact_cap = std::min<uint32_t>(std::max<uint32_t>(desc.max_contacts, 128u), 131072u);
	if (core->bodies.reserve(body_cap) != ErrorCode::Ok || core->manifold_cache.reserve(contact_cap) != ErrorCode::Ok) {
		destroy_world_core(core);
		return ErrorCode::OutOfMemory;
	}
	core->broadphase.reserve(body_cap);
	(void)core->scratch_bounds.try_reserve(body_cap);
	if (desc.metallib_path != nullptr && desc.metallib_path[0] != '\0') {
		std::snprintf(core->metallib_path, sizeof(core->metallib_path), "%s", desc.metallib_path);
		core->has_metallib_path = true;
	}
	if (desc.enable_metal_gpu) {
		auto rt = gpu::MetalRuntime::create();
		if (rt.ok()) {
			core->metal = rt.value();
			if (core->has_metallib_path && file_exists(core->metallib_path)) (void)core->metal->load_library_from_file(core->metallib_path);
			else if (file_exists("boil.metallib")) (void)core->metal->load_library_from_file("boil.metallib");
		}
	}
	return core;
}

void destroy_world_core(WorldCore *core) noexcept {
	if (core == nullptr) return;
	for (soft::SoftBodySim &sb : core->soft_bodies.dense_span()) sb.detach_metal();
	for (fluid::WaterSolver &ws : core->waters.dense_span()) ws.shutdown();
	core->air.shutdown();
	if (core->metal != nullptr) { gpu::MetalRuntime::destroy(core->metal); core->metal = nullptr; }
	delete core;
}

void rebind_terrain_entry(WorldCore &core, TerrainHandle handle, TerrainEntry &entry) noexcept {
	geom::HeightFieldGrid *hf = core.shapes.heightfield_mut(entry.hf_payload);
	if (hf == nullptr) return;
	geom::SdfVolume *sdf = (entry.sdf_payload != kInvalidIndex) ? core.shapes.sdf_mut(entry.sdf_payload) : nullptr;
	entry.terrain.bind(*hf, core.materials, entry.origin, sdf, entry.params, handle, entry.shape);
	entry.terrain.set_telemetry(&core.telemetry);
}

spatial::SpaceBounds compute_body_space_bounds(const WorldCore &core, uint32_t slot) noexcept {
	if (slot >= core.bodies.size()) return spatial::SpaceBounds::empty();
	const geom::ShapeRecord *rec = core.shapes.find(core.bodies.shapes()[slot]);
	if (rec == nullptr || rec->kind == geom::ShapeKind::Empty) return spatial::SpaceBounds::empty();
	return spatial::SpaceBounds::from_local_bounds(core.bodies.positions()[slot], core.bodies.rotations()[slot], rec->local_bounds);
}

void sync_single_body_bounds(WorldCore &core, uint32_t slot) noexcept {
	if (slot >= core.bodies.size()) return;
	const uint8_t mt = core.bodies.motion_types()[slot];
	core.broadphase.update_body(
		slot, compute_body_space_bounds(core, slot),
		mt == static_cast<uint8_t>(matter::MotionType::Static),
		core.bodies.layers()[slot], core.bodies.masks()[slot],
		mt == static_cast<uint8_t>(matter::MotionType::Kinematic));
}

void sync_all_body_bounds(WorldCore &core) noexcept {
	const std::size_t n = core.bodies.size();
	if (core.scratch_bounds.try_resize(n) != ErrorCode::Ok) return;
	for (std::size_t i = 0u; i < n; ++i) core.scratch_bounds[i] = compute_body_space_bounds(core, static_cast<uint32_t>(i));
	core.broadphase.sync_from_body_store(core.bodies, core.scratch_bounds.span());
	core.broadphase.optimize();
}

Result<FrameHandle> core_create_frame(WorldCore &core, const FrameDesc &desc) noexcept {
	return core.frames.create_frame(matter::FrameDesc{
		desc.parent, to_space_pos(desc.local_origin), to_dvec3(desc.local_velocity),
		to_dvec3(desc.local_acceleration), to_dquat(desc.local_orientation),
		to_dvec3(desc.local_angular_velocity), to_dvec3(desc.local_angular_acceleration)});
}

Result<uint32_t> core_add_gravity_source(WorldCore &core, const GravitySourceDesc &src) noexcept {
	return core.gravity.add_source(matter::GravitySource{
		to_space_pos(src.center), src.mu_gm, src.surface_radius, src.softening, src.active});
}

Result<MaterialId> core_register_material(WorldCore &core, const MaterialDesc &desc) noexcept {
	return core.materials.register_material(matter::PhysicsMaterial{
		desc.friction_static, desc.friction_kinetic, desc.restitution, desc.density,
		desc.hardness, desc.compaction, desc.angle_of_repose_rad, desc.drag_coeff});
}

Result<ShapeHandle> core_create_convex_hull(
	WorldCore &core, std::span<const Vec3f> points, float convex_radius) noexcept {
	if (points.size() < 4u || !std::isfinite(convex_radius) || convex_radius < 0.0f) return ErrorCode::InvalidArgument;
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> pts;
	if (const ErrorCode err = pts.try_reserve(points.size()); err != ErrorCode::Ok) return err;
	for (const Vec3f &p : points) {
		if (!is_finite3f(p)) return ErrorCode::InvalidArgument;
		(void)pts.try_push_back(to_vec3(p));
	}
	auto hull = geom::ConvexHull::build(pts.span(), convex_radius);
	return hull.ok() ? core.shapes.add_convex_hull(std::move(hull.value())) : Result<ShapeHandle>(hull.error());
}

Result<ShapeHandle> core_create_triangle_mesh(
	WorldCore &core, std::span<const Vec3f> vertices, std::span<const uint32_t> indices, MaterialId material) noexcept {
	if (vertices.size() < 3u || indices.size() < 3u || (indices.size() % 3u) != 0u) return ErrorCode::InvalidArgument;
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> verts;
	core::AlignedBuffer<geom::IndexedTriangle, BOIL_SIMD_ALIGN> tris;
	if (verts.try_reserve(vertices.size()) != ErrorCode::Ok || tris.try_reserve(indices.size() / 3u) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	for (const Vec3f &v : vertices) {
		if (!is_finite3f(v)) return ErrorCode::InvalidArgument;
		(void)verts.try_push_back(to_vec3(v));
	}
	for (std::size_t i = 0u; i < indices.size(); i += 3u) {
		if (indices[i] >= vertices.size() || indices[i + 1u] >= vertices.size() || indices[i + 2u] >= vertices.size()) return ErrorCode::InvalidArgument;
		(void)tris.try_push_back(geom::IndexedTriangle{indices[i], indices[i + 1u], indices[i + 2u], material, 0x07u});
	}
	auto mesh = geom::TriangleMesh::build(verts.span(), tris.span());
	return mesh.ok() ? core.shapes.add_triangle_mesh(std::move(mesh.value())) : Result<ShapeHandle>(mesh.error());
}

Result<ShapeHandle> core_create_compound(
	WorldCore &core, std::span<const CompoundChildDesc> children) noexcept {
	if (children.empty()) return ErrorCode::InvalidArgument;
	core::AlignedBuffer<geom::CompoundChild, BOIL_SIMD_ALIGN> items;
	if (const ErrorCode err = items.try_reserve(children.size()); err != ErrorCode::Ok) return err;
	for (const CompoundChildDesc &cd : children) {
		const geom::ShapeRecord *rec = core.shapes.find(cd.shape);
		if (rec == nullptr) return ErrorCode::InvalidHandle;
		if (!is_finite3f(cd.local_pos) || !is_finite3f(cd.local_scale)) return ErrorCode::InvalidArgument;
		const math::SimdVec3 p = to_vec3(cd.local_pos), s = to_vec3(cd.local_scale);
		const math::SimdQuat q = to_quat(cd.local_rot).normalized_or_identity();
		(void)items.try_push_back(geom::CompoundChild{cd.shape, p, q, s, geom::transform_bounds(rec->local_bounds, p, q, s)});
	}
	auto comp = geom::CompoundLayout::build(items.span());
	return comp.ok() ? core.shapes.add_compound(std::move(comp.value())) : Result<ShapeHandle>(comp.error());
}

Result<BodyHandle> core_create_body(WorldCore &core, const BodyDesc &desc) noexcept {
	if (desc.shape.is_valid() && !core.shapes.is_alive(desc.shape)) return ErrorCode::InvalidHandle;
	if (desc.frame.is_valid() && !core.frames.is_alive(desc.frame)) return ErrorCode::InvalidHandle;
	if (!core.materials.is_valid(desc.material)) return ErrorCode::InvalidArgument;
	auto res = core.bodies.create(make_body_create_desc(core, desc));
	if (!res.ok()) return res.error();
	sync_single_body_bounds(core, core.bodies.slot_of(res.value()));
	core.broadphase.optimize();
	return res.value();
}

Result<void> core_create_bodies_batch(
	WorldCore &core, std::span<const BodyDesc> descs, std::span<BodyHandle> out_handles) noexcept {
	if (out_handles.size() < descs.size()) return ErrorCode::InvalidArgument;
	if (descs.empty()) return Result<void>::success();
	core::AlignedBuffer<matter::BodyCreateDesc> batch;
	if (const ErrorCode err = batch.try_reserve(descs.size()); err != ErrorCode::Ok) return err;
	for (const BodyDesc &d : descs) {
		if ((d.shape.is_valid() && !core.shapes.is_alive(d.shape)) ||
		    (d.frame.is_valid() && !core.frames.is_alive(d.frame))) return ErrorCode::InvalidHandle;
		if (!core.materials.is_valid(d.material)) return ErrorCode::InvalidArgument;
		(void)batch.try_push_back(make_body_create_desc(core, d));
	}
	const Result<void> res = core.bodies.create_batch(batch.span(), out_handles);
	if (!res.ok()) return res.error();
	sync_all_body_bounds(core);
	return Result<void>::success();
}

bool core_destroy_body(WorldCore &core, BodyHandle handle) noexcept {
	const uint32_t dead_slot = core.bodies.slot_of(handle);
	if (dead_slot == kInvalidIndex) return false;
	const uint32_t last_slot = static_cast<uint32_t>(core.bodies.size() - 1u);
	if (!core.bodies.destroy(handle)) return false;
	core.manifold_cache.invalidate_slot(dead_slot);
	if (dead_slot != last_slot) {
		(void)core.manifold_cache.remap_slot(last_slot, dead_slot);
		sync_single_body_bounds(core, dead_slot);
	}
	core.broadphase.remove_body(last_slot);
	core.broadphase.optimize();
	return true;
}

Result<void> core_set_body_pose(
	WorldCore &core, BodyHandle body, const WorldPose &pose, bool activate) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	const matter::SpacePos pos = to_space_pos(pose.position);
	const math::DQuat rot = to_dquat(pose.rotation);
	if (!pos.is_finite() || !rot.is_finite() || rot.length_sq() <= 1.0e-24) return ErrorCode::InvalidArgument;
	core.bodies.positions()[slot] = pos;
	core.bodies.rotations()[slot] = rot.normalized();
	if (activate) (void)core.bodies.activate(body);
	sync_single_body_bounds(core, slot);
	core.broadphase.optimize();
	return Result<void>::success();
}

Result<ConstraintHandle> core_create_joint(WorldCore &core, const JointDesc &desc) noexcept {
	if (!desc.body_a.is_valid() && !desc.body_b.is_valid()) return ErrorCode::InvalidArgument;
	const uint32_t sa = desc.body_a.is_valid() ? core.bodies.slot_of(desc.body_a) : kInvalidIndex;
	const uint32_t sb = desc.body_b.is_valid() ? core.bodies.slot_of(desc.body_b) : kInvalidIndex;
	if ((desc.body_a.is_valid() && sa == kInvalidIndex) || (desc.body_b.is_valid() && sb == kInvalidIndex)) return ErrorCode::InvalidHandle;
	if (desc.body_a.is_valid() && desc.body_a == desc.body_b) return ErrorCode::InvalidArgument;
	auto res = core.constraints.create(make_constraint_desc(desc, sa, sb));
	if (!res.ok()) return res.error();
	if (const ErrorCode err = core.joint_meta.try_push_back(JointMeta{res.value(), desc.body_a, desc.body_b}); err != ErrorCode::Ok) {
		(void)core.constraints.destroy(res.value());
		return err;
	}
	return res.value();
}

bool core_destroy_joint(WorldCore &core, ConstraintHandle joint) noexcept {
	if (!core.constraints.destroy(joint)) return false;
	for (std::size_t i = 0u; i < core.joint_meta.size(); ++i) {
		if (core.joint_meta[i].handle == joint) {
			if (i != core.joint_meta.size() - 1u) core.joint_meta[i] = core.joint_meta[core.joint_meta.size() - 1u];
			core.joint_meta.pop_back();
			break;
		}
	}
	return true;
}

Result<TerrainHandle> core_create_terrain(WorldCore &core, const TerrainDesc &desc) noexcept {
	if (desc.width < 2u || desc.height < 2u || !is_finite3f(desc.cell_scale) ||
	    desc.cell_scale.x <= 0.0f || desc.cell_scale.y <= 0.0f || desc.cell_scale.z <= 0.0f ||
	    !core.materials.is_valid(desc.material)) return ErrorCode::InvalidArgument;
	auto hf_res = geom::HeightFieldGrid::create(desc.width, desc.height, math::SimdVec3::zero(), to_vec3(desc.cell_scale), 0.0f, desc.material);
	if (!hf_res.ok()) return hf_res.error();
	geom::HeightFieldGrid &hf = hf_res.value();
	if (desc.initial_heights != nullptr) {
		for (uint32_t gy = 0u; gy < desc.height; ++gy)
			for (uint32_t gx = 0u; gx < desc.width; ++gx)
				hf.set_height(gx, gy, desc.initial_heights[static_cast<std::size_t>(gy) * desc.width + gx]);
		(void)hf.commit_dirty_tiles();
	}
	auto hf_shape_res = core.shapes.add_heightfield(std::move(hf));
	if (!hf_shape_res.ok()) return hf_shape_res.error();
	const ShapeHandle hf_shape = hf_shape_res.value();
	ShapeHandle sdf_shape = ShapeHandle::invalid();
	uint32_t sdf_payload = kInvalidIndex;
	if (desc.attach_sdf_layer) {
		if (!std::isfinite(desc.sdf_voxel_size) || desc.sdf_voxel_size <= 0.0f) { (void)core.shapes.remove(hf_shape); return ErrorCode::InvalidArgument; }
		auto sdf_res = geom::SdfVolume::create(desc.sdf_voxel_size, -desc.sdf_voxel_size * 4.0f, math::SimdVec3::zero(), desc.material);
		if (!sdf_res.ok()) { (void)core.shapes.remove(hf_shape); return sdf_res.error(); }
		auto sr = core.shapes.add_sdf_volume(std::move(sdf_res.value()));
		if (!sr.ok()) { (void)core.shapes.remove(hf_shape); return sr.error(); }
		sdf_shape = sr.value();
		sdf_payload = core.shapes.find(sdf_shape)->payload_index;
	}
	BodyDesc bd{}; bd.position = desc.origin; bd.shape = hf_shape; bd.material = desc.material;
	bd.motion_type = MotionType::Static; bd.start_active = false;
	auto body_res = core_create_body(core, bd);
	if (!body_res.ok()) return body_res.error();
	TerrainEntry entry{};
	entry.shape = hf_shape; entry.sdf_shape = sdf_shape; entry.body = body_res.value();
	entry.hf_payload = core.shapes.find(hf_shape)->payload_index; entry.sdf_payload = sdf_payload;
	entry.origin = to_space_pos(desc.origin); entry.material = desc.material;
	entry.deformable = desc.deformable; entry.params.energy_threshold_j = desc.crater_energy_threshold_j;
	auto th = core.terrains.insert(std::move(entry));
	if (!th.ok()) return th.error();
	if (TerrainEntry *stored = core.terrains.find(th.value())) rebind_terrain_entry(core, th.value(), *stored);
	return th.value();
}

Result<CraterReport> core_apply_terrain_crater(
	WorldCore &core, TerrainHandle terrain, const WorldPos &world_point, float kinetic_energy_j, float footprint_radius) noexcept {
	TerrainEntry *entry = core.terrains.find(terrain);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	if (!entry->deformable) return CraterReport{};
	rebind_terrain_entry(core, terrain, *entry);
	matter::ImpactEvent ev{to_space_pos(world_point), math::SimdVec3::unit_y(), 0.0f, kinetic_energy_j, footprint_radius, kInvalidIndex, core.bodies.slot_of(entry->body), entry->material};
	core.scratch_dirty_terrain.clear();
	const terrain::CraterResult res = entry->terrain.apply_impact(ev, &core.scratch_dirty_terrain);
	if (res.deformed) {
		core.shapes.refresh_bounds(entry->shape);
		sync_single_body_bounds(core, core.bodies.slot_of(entry->body));
		core.broadphase.optimize();
	}
	return CraterReport{res.deformed, res.radius, res.depth, res.excavated_volume, res.rim_deposited_volume, res.dirty_tiles, res.new_revision};
}

Result<double> core_carve_terrain_tunnel(
	WorldCore &core, TerrainHandle terrain, const WorldPos &start, const WorldPos &end, float radius) noexcept {
	TerrainEntry *entry = core.terrains.find(terrain);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	if (entry->sdf_payload == kInvalidIndex) return ErrorCode::UnsupportedOperation;
	rebind_terrain_entry(core, terrain, *entry);
	const terrain::SdfCarveResult res = entry->terrain.carve_tunnel_sdf_world(to_space_pos(start), to_space_pos(end), radius);
	if (res.carved) core.shapes.refresh_bounds(entry->sdf_shape);
	return res.excavated_volume;
}

Result<float> core_sample_terrain_height(
	const WorldCore &core, TerrainHandle terrain, double world_x, double world_z) noexcept {
	const TerrainEntry *entry = core.terrains.find(terrain);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	const geom::HeightFieldGrid *hf = core.shapes.heightfield(entry->hf_payload);
	if (hf == nullptr) return ErrorCode::InvalidState;
	const math::SimdDVec3 o = entry->origin.to_dvec3();
	const geom::HeightSample s = hf->sample_height(static_cast<float>(world_x - o.x()), static_cast<float>(world_z - o.z()));
	return s.valid ? Result<float>(static_cast<float>(o.y() + static_cast<double>(s.height))) : Result<float>(ErrorCode::InvalidArgument);
}

Result<FluidHandle> core_create_water_volume(WorldCore &core, const WaterDesc &desc) noexcept {
	fluid::WaterVolumeDesc wd{};
	wd.origin = to_space_pos(desc.origin); wd.cell_size = desc.cell_size;
	wd.dim_x = desc.dim_x; wd.dim_y = desc.dim_y; wd.dim_z = desc.dim_z;
	wd.surface_y = desc.surface_y; wd.rest_depth = desc.rest_depth;
	wd.density_kg_m3 = desc.density; wd.viscosity = desc.viscosity;
	wd.enable_3d_gpu = desc.enable_3d_gpu && (core.metal != nullptr);
	fluid::WaterSolver solver;
	Result<void> res = solver.init(wd, core.metal, core.has_metallib_path ? core.metallib_path : nullptr);
	if (!res.ok() && wd.enable_3d_gpu) {
		wd.enable_3d_gpu = false;
		res = solver.init(wd, nullptr, nullptr);
	}
	return res.ok() ? core.waters.insert(std::move(solver)) : Result<FluidHandle>(res.error());
}

Result<void> core_set_atmosphere(WorldCore &core, const AtmosphereDesc &desc) noexcept {
	fluid::AtmosphereDesc ad{};
	ad.spherical = desc.spherical; ad.planet_center = to_space_pos(desc.planet_center);
	ad.planet_radius = desc.planet_radius; ad.sea_level_y = desc.sea_level_y;
	ad.sea_level_density = desc.sea_level_density; ad.scale_height = desc.scale_height;
	ad.vacuum_cutoff_altitude = desc.vacuum_cutoff_altitude; ad.ambient_wind = to_vec3(desc.ambient_wind);
	if (desc.enable_3d_wake_grid && desc.wake_dim > 0u) {
		ad.grid_origin = to_space_pos(desc.wake_origin);
		ad.grid_nx = ad.grid_ny = ad.grid_nz = desc.wake_dim;
		ad.cell_size = desc.wake_cell_size;
	}
	const Result<void> res = core.air.init(ad, core.metal, core.has_metallib_path ? core.metallib_path : nullptr);
	if (!res.ok()) return res.error();
	core.has_atmosphere = true; core.aero_meta.clear();
	return Result<void>::success();
}

Result<void> core_add_aero_surface(WorldCore &core, const AeroSurfaceDesc &surface) noexcept {
	if (!core.has_atmosphere) return ErrorCode::InvalidState;
	const uint32_t slot = core.bodies.slot_of(surface.body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	fluid::AeroSurface as{};
	as.body_slot = slot; as.local_cp = to_vec3(surface.local_cp);
	as.local_normal = to_vec3(surface.local_normal); as.local_chord_axis = to_vec3(surface.local_chord);
	as.area = surface.area; as.cl_slope = surface.cl_slope;
	as.stall_angle_rad = surface.stall_angle_rad; as.cd0 = surface.cd0; as.aspect_ratio = surface.aspect_ratio;
	auto res = core.air.add_aero_surface(as);
	if (!res.ok()) return res.error();
	return core.aero_meta.try_push_back(AeroSurfaceMeta{res.value(), surface.body});
}

Result<SoftBodyHandle> core_create_cloth_grid(
	WorldCore &core, const WorldPos &origin, uint32_t nx, uint32_t nz, float spacing, float total_mass, bool pin_top_corners) noexcept {
	if (nx < 2u || nz < 2u || !std::isfinite(spacing) || spacing <= 0.0f || !std::isfinite(total_mass) || total_mass <= 0.0f) return ErrorCode::InvalidArgument;
	soft::SoftBodySim sb;
	sb.set_origin(to_space_pos(origin));
	soft::SoftBodyConfig cfg{};
	cfg.substeps = 2u;
	cfg.iterations = 3u;
	sb.set_config(cfg);
	soft::ClothGridDesc cd{nx, nz, spacing, math::SimdVec3::zero(), total_mass / static_cast<float>(nx * nz), 0.0f, 1.0e-4f, pin_top_corners, true, true};
	if (const Result<void> r = sb.build_cloth_grid(cd); !r.ok()) return r.error();
	if (const Result<void> r = sb.build_edge_colors(); !r.ok()) return r.error();
	if (const Result<void> r = sb.build_bend_colors(); !r.ok()) return r.error();
	return core.soft_bodies.insert(std::move(sb));
}

Result<CharacterHandle> core_create_character(WorldCore &core, const CharacterDesc &desc) noexcept {
	if (!std::isfinite(desc.half_height) || desc.half_height < 0.0f || !std::isfinite(desc.radius) || desc.radius <= 0.0f) return ErrorCode::InvalidArgument;
	actors::CharacterConfig cfg{};
	cfg.half_height = desc.half_height; cfg.radius = desc.radius;
	cfg.max_slope_angle_rad = desc.max_slope_rad; cfg.max_step_height = desc.max_step_height;
	cfg.push_strength = desc.push_strength; cfg.query_filter.layer_mask = desc.collision_mask;
	return core.characters.create(cfg, to_space_pos(desc.position));
}

RayHitReport core_ray_cast(
	const WorldCore &core, const WorldPos &origin, Vec3d direction, double max_distance, const QueryFilterDesc &filter) noexcept {
	RayHitReport out{};
	if (!is_finite3d(direction) || !std::isfinite(max_distance) || max_distance <= 0.0) return out;
	const math::SimdDVec3 dir = to_dvec3(direction);
	if (dir.length_sq() <= 1.0e-24) return out;
	const spatial::SpaceRay ray{to_space_pos(origin), dir.normalized(), max_distance};
	const spatial::QueryFilter qf = to_query_filter(filter);
	core::AlignedBuffer<uint32_t> cands;
	core.broadphase.query_ray(ray, qf, [&](uint32_t slot) noexcept { (void)cands.try_push_back(slot); });
	if (cands.empty()) return out;
	const spatial::SpaceRayHit hit = spatial::QueryEngine::ray_cast_closest(ray, qf, core.bodies, core.shapes, cands.span());
	if (!hit.hit) return out;
	return RayHitReport{true, hit.t, hit.body, hit.sub_shape, hit.material_id, to_world_pos(hit.point), to_vec3f(hit.normal)};
}

uint32_t core_overlap_sphere(
	const WorldCore &core, const WorldPos &center, double radius, const QueryFilterDesc &filter, std::span<BodyHandle> out_bodies) noexcept {
	if (!std::isfinite(radius) || radius < 0.0 || out_bodies.empty()) return 0u;
	const matter::SpacePos c = to_space_pos(center);
	const spatial::QueryFilter qf = to_query_filter(filter);
	core::AlignedBuffer<uint32_t> cands, hits;
	core.broadphase.query_sphere(c, radius, qf, [&](uint32_t slot) noexcept { (void)cands.try_push_back(slot); });
	if (cands.empty()) return 0u;
	spatial::QueryEngine::overlap_sphere(c, radius, qf, core.bodies, core.shapes, cands.span(), hits);
	const uint32_t n = static_cast<uint32_t>(std::min(hits.size(), out_bodies.size()));
	for (uint32_t i = 0u; i < n; ++i) out_bodies[i] = core.bodies.handle_at_slot(hits[i]);
	return n;
}

} // namespace boil::world

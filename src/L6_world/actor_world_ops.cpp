// Boil Physics Engine — Layer 6 Actor, Soft Body, Hair, Frame, Shape & Query World Ops
// SPDX-License-Identifier: MIT

#include "L6_world/world_impl.hpp"

#include "L4_spatial/query_engine.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace boil::world {

namespace {

[[nodiscard]] inline bool is_finite3f(Vec3f v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
[[nodiscard]] inline bool is_finite3d(Vec3d v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
[[nodiscard]] inline bool is_finite_quatf(Quatf q) noexcept { return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w); }
[[nodiscard]] bool segment_intersects_aabb(const math::SimdDVec3 &a, const math::SimdDVec3 &b, const math::SimdDVec3 &bmin, const math::SimdDVec3 &bmax) noexcept {
	const math::SimdDVec3 d = b - a;
	double t0 = 0.0, t1 = 1.0;
	const double av[3] = {a.x(), a.y(), a.z()}, dv[3] = {d.x(), d.y(), d.z()};
	const double lo[3] = {bmin.x(), bmin.y(), bmin.z()}, hi[3] = {bmax.x(), bmax.y(), bmax.z()};
	for (int i = 0; i < 3; ++i) {
		if (std::abs(dv[i]) <= 1.0e-12) {
			if (av[i] < lo[i] || av[i] > hi[i]) return false;
			continue;
		}
		double ta = (lo[i] - av[i]) / dv[i], tb = (hi[i] - av[i]) / dv[i];
		if (ta > tb) std::swap(ta, tb);
		t0 = std::max(t0, ta); t1 = std::min(t1, tb);
		if (t0 > t1) return false;
	}
	return true;
}

void cleanup_ragdoll_resources(WorldCore &core, std::span<const ConstraintHandle> joints, const actors::RagdollRig &rig) noexcept {
	for (const ConstraintHandle jh : joints) if (jh.is_valid()) (void)core_destroy_joint(core, jh);
	for (const BodyHandle bh : rig.bone_bodies()) if (bh.is_valid()) (void)core_destroy_body(core, bh);
	for (const ShapeHandle sh : rig.bone_shapes()) if (sh.is_valid()) (void)core.shapes.remove(sh);
}

} // namespace

// ---- Reference Frame Ops ----

Result<void> core_destroy_frame(WorldCore &core, FrameHandle frame) noexcept {
	if (!frame.is_valid() || !core.frames.is_alive(frame)) return ErrorCode::InvalidHandle;
	if (const Result<void> res = core.frames.destroy_frame(frame, false); !res.ok()) return res.error();
	if (core.has_atmosphere && core.air.desc().planet_frame == frame) core.air.bind_frame(FrameHandle::invalid());
	for (FrameHandle &bf : core.bodies.frames()) if (bf == frame) bf = FrameHandle::invalid();
	for (std::size_t i = core.frame_attachments.size(); i > 0u; ) {
		--i;
		if (core.frame_attachments[i].frame == frame) {
			const std::size_t last = core.frame_attachments.size() - 1u;
			if (i != last) core.frame_attachments[i] = core.frame_attachments[last];
			core.frame_attachments.pop_back();
		}
	}
	return Result<void>::success();
}

Result<FrameWorldStateReport> core_get_frame_world_state(const WorldCore &core, FrameHandle frame) noexcept {
	auto res = core.frames.world_state(frame);
	if (!res.ok()) return res.error();
	const matter::FrameWorldState &s = res.value();
	return FrameWorldStateReport{to_world_pos(s.origin), to_vec3d(s.vel), to_vec3d(s.accel),
		to_quatd(s.orientation), to_vec3d(s.omega_local), to_vec3d(s.alpha_local)};
}

Result<void> core_set_frame_kinematics(WorldCore &core, FrameHandle frame, Vec3d vel, Vec3d acc, Vec3d omega, Vec3d alpha) noexcept {
	if (!is_finite3d(vel) || !is_finite3d(acc) || !is_finite3d(omega) || !is_finite3d(alpha)) return ErrorCode::InvalidArgument;
	return core.frames.set_frame_kinematics(frame, to_dvec3(vel), to_dvec3(acc), to_dvec3(omega), to_dvec3(alpha));
}
// ---- Extra Shape & Decorator Ops ----
Result<ShapeHandle> core_create_tapered_capsule(WorldCore &core, float half_height, float top_radius, float bottom_radius) noexcept {
	if (!std::isfinite(half_height) || !std::isfinite(top_radius) || !std::isfinite(bottom_radius) ||
	    half_height < 0.0f || top_radius <= 0.0f || bottom_radius <= 0.0f) return ErrorCode::InvalidArgument;
	return core.shapes.add_primitive(geom::ConvexPrimitive::make_tapered_capsule(half_height, top_radius, bottom_radius));
}
Result<ShapeHandle> core_create_tapered_cylinder(WorldCore &core, float half_height, float top_radius, float bottom_radius, float convex_radius) noexcept {
	if (!std::isfinite(half_height) || !std::isfinite(top_radius) || !std::isfinite(bottom_radius) ||
	    !std::isfinite(convex_radius) || half_height < 0.0f || top_radius <= 0.0f || bottom_radius <= 0.0f || convex_radius < 0.0f)
		return ErrorCode::InvalidArgument;
	return core.shapes.add_primitive(geom::ConvexPrimitive::make_tapered_cylinder(half_height, top_radius, bottom_radius, convex_radius));
}

Result<ShapeHandle> core_create_scaled_shape(WorldCore &core, ShapeHandle child, Vec3f scale) noexcept {
	if (!child.is_valid() || !core.shapes.is_alive(child)) return ErrorCode::InvalidHandle;
	if (!is_finite3f(scale) || std::abs(scale.x) <= 1.0e-6f || std::abs(scale.y) <= 1.0e-6f || std::abs(scale.z) <= 1.0e-6f)
		return ErrorCode::InvalidArgument;
	geom::DecoratorDesc d{}; d.child = child; d.scale = to_vec3(scale);
	return core.shapes.add_decorator(geom::ShapeKind::Scaled, d);
}

Result<ShapeHandle> core_create_transformed_shape(WorldCore &core, ShapeHandle child, Vec3f local_pos, Quatf local_rot) noexcept {
	if (!child.is_valid() || !core.shapes.is_alive(child)) return ErrorCode::InvalidHandle;
	if (!is_finite3f(local_pos) || !is_finite_quatf(local_rot)) return ErrorCode::InvalidArgument;
	const math::SimdQuat q = to_quat(local_rot);
	if (q.length_sq() <= 1.0e-12f) return ErrorCode::InvalidArgument;
	geom::DecoratorDesc d{}; d.child = child; d.translation = to_vec3(local_pos); d.rotation = q.normalized();
	return core.shapes.add_decorator(geom::ShapeKind::Transformed, d);
}

Result<ShapeHandle> core_create_offset_com_shape(WorldCore &core, ShapeHandle child, Vec3f com_offset) noexcept {
	if (!child.is_valid() || !core.shapes.is_alive(child)) return ErrorCode::InvalidHandle;
	if (!is_finite3f(com_offset)) return ErrorCode::InvalidArgument;
	geom::DecoratorDesc d{}; d.child = child; d.com_offset = to_vec3(com_offset);
	return core.shapes.add_decorator(geom::ShapeKind::OffsetCom, d);
}

// ---- Joint Query Ops ----

bool core_is_joint_broken(const WorldCore &core, ConstraintHandle joint) noexcept {
	return core.constraints.is_broken(joint);
}

Result<JointReactionReport> core_get_joint_reaction(const WorldCore &core, ConstraintHandle joint) noexcept {
	const rigid::ConstraintReaction *r = core.constraints.reaction(joint);
	if (r == nullptr) return ErrorCode::InvalidHandle;
	return JointReactionReport{r->linear_impulse, r->angular_impulse, r->broken, r->motor_work_joules,
		r->positive_motor_work_joules, to_vec3f(r->linear_impulse_vec), to_vec3f(r->angular_impulse_vec),
		r->peak_substep_impulse, r->overload_fraction, r->yield_work_joules, r->solved};
}

// ---- Soft Body Ops ----

Result<SoftBodyHandle> core_create_cloth_grid(
	WorldCore &core, const WorldPos &origin, uint32_t nx, uint32_t nz, float spacing, float total_mass,
	bool pin_top_corners, bool horizontal_xz) noexcept {
	if (nx < 2u || nz < 2u || !std::isfinite(spacing) || spacing <= 0.0f || !std::isfinite(total_mass) || total_mass <= 0.0f)
		return ErrorCode::InvalidArgument;
	const matter::SpacePos orig = to_space_pos(origin);
	if (!orig.is_finite()) return ErrorCode::InvalidArgument;
	soft::SoftBodySim sb; sb.set_origin(orig);
	soft::SoftBodyConfig cfg{}; cfg.substeps = 2u; cfg.iterations = 3u; sb.set_config(cfg);
	soft::ClothGridDesc cd{nx, nz, spacing, math::SimdVec3::zero(), total_mass / static_cast<float>(nx * nz),
		0.0f, 1.0e-4f, pin_top_corners, true, true, horizontal_xz};
	if (const Result<void> r = sb.build_cloth_grid(cd); !r.ok()) return r.error();
	if (const Result<void> r = sb.build_edge_colors(); !r.ok()) return r.error();
	if (const Result<void> r = sb.build_bend_colors(); !r.ok()) return r.error();
	return core.soft_bodies.insert(std::move(sb));
}

Result<void> core_set_soft_body_floor(WorldCore &core, SoftBodyHandle sb, bool enabled, float floor_y) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (!std::isfinite(floor_y)) return ErrorCode::InvalidArgument;
	sim->set_floor(enabled, floor_y);
	return Result<void>::success();
}
Result<void> core_pin_soft_body_vertex(WorldCore &core, SoftBodyHandle sb, uint32_t vertex, BodyHandle body, Vec3f local_anchor, float compliance) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (vertex >= sim->vertex_count() || !is_finite3f(local_anchor) || !std::isfinite(compliance) || compliance < 0.0f) return ErrorCode::InvalidArgument;
	const uint32_t slot = body.is_valid() ? core.bodies.slot_of(body) : kInvalidIndex;
	if (body.is_valid() && slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	return sim->add_pin(soft::PinConstraint{vertex, slot, to_vec3(local_anchor), compliance, body, 0.0f, false});
}
Result<void> core_tether_soft_body_vertex(WorldCore &core, SoftBodyHandle sb, uint32_t vertex, BodyHandle body, Vec3f local_anchor, float rest_length, float compliance, bool tension_only) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (vertex >= sim->vertex_count() || !is_finite3f(local_anchor) || !std::isfinite(rest_length) || rest_length < 0.0f || !std::isfinite(compliance) || compliance < 0.0f) return ErrorCode::InvalidArgument;
	const uint32_t slot = body.is_valid() ? core.bodies.slot_of(body) : kInvalidIndex;
	if (body.is_valid() && slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	return sim->add_pin(soft::PinConstraint{vertex, slot, to_vec3(local_anchor), compliance, body, rest_length, tension_only});
}
Result<void> core_set_soft_body_params(WorldCore &core, SoftBodyHandle sb, float bend_compliance, float stretch_compliance, float drag_coeff, float linear_damping, uint32_t substeps, uint32_t iterations) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (!std::isfinite(bend_compliance) || !std::isfinite(stretch_compliance) ||
	    !std::isfinite(drag_coeff) || drag_coeff < 0.0f || !std::isfinite(linear_damping) || linear_damping < 0.0f ||
	    substeps > 16u || iterations > 32u) return ErrorCode::InvalidArgument;
	soft::SoftBodyConfig cfg = sim->config();
	cfg.drag_coeff = drag_coeff; cfg.linear_damping = linear_damping;
	if (substeps > 0u) cfg.substeps = substeps;
	if (iterations > 0u) cfg.iterations = iterations;
	sim->set_config(cfg);
	sim->set_material_compliances(stretch_compliance, bend_compliance);
	return Result<void>::success();
}

Result<void> core_set_soft_body_velocity(WorldCore &core, SoftBodyHandle sb, Vec3f velocity) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (!is_finite3f(velocity)) return ErrorCode::InvalidArgument;
	sim->set_all_dynamic_velocity(to_vec3(velocity));
	return Result<void>::success();
}

Result<WorldPos> core_get_soft_body_origin(const WorldCore &core, SoftBodyHandle sb) noexcept {
	const soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	return (sim != nullptr) ? Result<WorldPos>(to_world_pos(sim->origin())) : Result<WorldPos>(ErrorCode::InvalidHandle);
}

Result<uint32_t> core_get_soft_body_vertices(const WorldCore &core, SoftBodyHandle sb, std::span<Vec3f> out_local_pos) noexcept {
	const soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	const auto px = sim->pos_x(), py = sim->pos_y(), pz = sim->pos_z();
	if (out_local_pos.empty()) return static_cast<uint32_t>(px.size());
	const uint32_t n = static_cast<uint32_t>(std::min<std::size_t>(px.size(), out_local_pos.size()));
	for (uint32_t i = 0u; i < n; ++i) out_local_pos[i] = Vec3f{px[i], py[i], pz[i]};
	return n;
}

Result<void> core_apply_soft_body_impulse(WorldCore &core, SoftBodyHandle sb, uint32_t vertex, Vec3f impulse) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (!is_finite3f(impulse) || !sim->apply_impulse(vertex, to_vec3(impulse))) return ErrorCode::InvalidArgument;
	return Result<void>::success();
}

bool core_destroy_soft_body(WorldCore &core, SoftBodyHandle sb) noexcept {
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return false;
	sim->detach_metal();
	return core.soft_bodies.erase(sb);
}

// ---- Hair Ops ----

Result<HairHandle> core_create_hair(WorldCore &core, const HairDesc &desc) noexcept {
	if (desc.strand_count == 0u || desc.verts_per_strand < 2u ||
	    !std::isfinite(desc.segment_length) || desc.segment_length <= 0.0f ||
	    !std::isfinite(desc.mass_per_vertex) || desc.mass_per_vertex <= 0.0f ||
	    !std::isfinite(desc.bend_stiffness) || desc.bend_stiffness < 0.0f ||
	    !std::isfinite(desc.damping) || desc.damping < 0.0f ||
	    !std::isfinite(desc.spacing) || desc.spacing < 0.0f) return ErrorCode::InvalidArgument;
	const matter::SpacePos orig = to_space_pos(desc.origin);
	if (!orig.is_finite()) return ErrorCode::InvalidArgument;
	soft::HairSim hair; hair.set_origin(orig);
	soft::HairConfig cfg{}; cfg.linear_damping = desc.damping;
	cfg.bend_compliance = (desc.bend_stiffness > 0.0f) ? (1.0e-4f / desc.bend_stiffness) : 1.0f;
	hair.set_config(cfg);
	if (const Result<void> r = hair.reserve(desc.strand_count, std::size_t{desc.strand_count} * desc.verts_per_strand); !r.ok())
		return r.error();
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> pts;
	if (const ErrorCode err = pts.try_resize(desc.verts_per_strand); err != ErrorCode::Ok) return err;
	const uint32_t cols = std::max(1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(desc.strand_count)))));
	const uint32_t rows = (desc.strand_count + cols - 1u) / cols;
	const float hx = 0.5f * static_cast<float>(cols - 1u) * desc.spacing;
	const float hz = 0.5f * static_cast<float>(rows - 1u) * desc.spacing;
	for (uint32_t s = 0u; s < desc.strand_count; ++s) {
		const float rx = static_cast<float>(s % cols) * desc.spacing - hx;
		const float rz = static_cast<float>(s / cols) * desc.spacing - hz;
		for (uint32_t v = 0u; v < desc.verts_per_strand; ++v)
			pts[v] = math::SimdVec3(rx, -static_cast<float>(v) * desc.segment_length, rz);
		if (auto sr = hair.add_strand(pts.span(), desc.mass_per_vertex, true); !sr.ok()) return sr.error();
	}
	return core.hairs.insert(std::move(hair));
}

Result<void> core_set_hair_head_collider(WorldCore &core, HairHandle hair, Vec3f local_center, float radius) noexcept {
	soft::HairSim *sim = core.hairs.find(hair);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (!is_finite3f(local_center) || !std::isfinite(radius) || radius < 0.0f) return ErrorCode::InvalidArgument;
	return sim->set_single_head_collider(to_vec3(local_center), radius);
}

Result<uint32_t> core_get_hair_vertices(const WorldCore &core, HairHandle hair, std::span<Vec3f> out_local_pos) noexcept {
	const soft::HairSim *sim = core.hairs.find(hair);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (out_local_pos.empty()) return sim->vertex_count();
	const uint32_t n = std::min(sim->vertex_count(), static_cast<uint32_t>(out_local_pos.size()));
	for (uint32_t i = 0u; i < n; ++i) out_local_pos[i] = to_vec3f(sim->vertex_pos(i));
	return n;
}

bool core_destroy_hair(WorldCore &core, HairHandle hair) noexcept {
	soft::HairSim *sim = core.hairs.find(hair);
	if (sim == nullptr) return false;
	sim->detach_metal();
	return core.hairs.erase(hair);
}

// ---- Character Ops ----

Result<CharacterHandle> core_create_character(WorldCore &core, const CharacterDesc &desc) noexcept {
	if (!std::isfinite(desc.half_height) || desc.half_height < 0.0f || !std::isfinite(desc.radius) || desc.radius <= 0.0f ||
	    !std::isfinite(desc.mass) || desc.mass <= 0.0f || !std::isfinite(desc.max_slope_rad) || desc.max_slope_rad <= 0.0f ||
	    desc.max_slope_rad >= 1.5707964f || !std::isfinite(desc.max_step_height) || desc.max_step_height < 0.0f ||
	    !std::isfinite(desc.push_strength) || desc.push_strength < 0.0f || !is_finite3f(desc.up)) return ErrorCode::InvalidArgument;
	const math::SimdVec3 up_v = to_vec3(desc.up);
	const matter::SpacePos pos = to_space_pos(desc.position);
	if (up_v.length_sq() <= 1.0e-12f || !pos.is_finite()) return ErrorCode::InvalidArgument;
	actors::CharacterConfig cfg{};
	cfg.half_height = desc.half_height; cfg.radius = desc.radius; cfg.mass = desc.mass;
	cfg.max_slope_angle_rad = desc.max_slope_rad; cfg.max_step_height = desc.max_step_height;
	cfg.push_strength = desc.push_strength; cfg.up = up_v.normalized();
	cfg.apply_gravity = desc.apply_gravity; cfg.query_filter.layer_mask = desc.collision_mask; cfg.query_filter.include_sensors = false;
	return core.characters.create(cfg, pos);
}

Result<void> core_set_character_horizontal_velocity(WorldCore &core, CharacterHandle ch, Vec3d velocity) noexcept {
	return is_finite3d(velocity) ? core.characters.set_horizontal_velocity(ch, to_dvec3(velocity)) : Result<void>(ErrorCode::InvalidArgument);
}

Result<void> core_jump_character(WorldCore &core, CharacterHandle ch, double jump_speed) noexcept {
	return std::isfinite(jump_speed) ? core.characters.jump(ch, jump_speed) : Result<void>(ErrorCode::InvalidArgument);
}

Result<CharacterStateReport> core_get_character_state(const WorldCore &core, CharacterHandle ch) noexcept {
	const actors::CharacterVirtual *cv = core.characters.get(ch);
	if (cv == nullptr) return ErrorCode::InvalidHandle;
	CharacterGroundState gs = CharacterGroundState::InAir;
	if (cv->ground_state == actors::GroundState::OnGround) gs = CharacterGroundState::OnGround;
	else if (cv->ground_state == actors::GroundState::OnSteepGround) gs = CharacterGroundState::OnSteepGround;
	return CharacterStateReport{to_world_pos(cv->position), to_vec3d(cv->velocity), to_vec3f(cv->ground_normal),
		gs, cv->support_body, cv->walked_stairs_last_step, to_world_pos(cv->ground_point),
		to_vec3d(cv->ground_velocity), cv->ground_material, cv->hardest_impact_speed,
		to_vec3f(cv->reaction_impulse), cv->zero_g, cv->frame.seated};
}

bool core_destroy_character(WorldCore &core, CharacterHandle ch) noexcept { return core.characters.destroy(ch); }

// ---- Vehicle Ops ----

Result<VehicleHandle> core_create_vehicle(WorldCore &core, const VehicleDesc &desc, std::span<const WheelDesc> wheels) noexcept {
	if (!desc.chassis.is_valid() || !core.bodies.is_alive(desc.chassis)) return ErrorCode::InvalidHandle;
	if (wheels.empty() || !std::isfinite(desc.max_drive_torque)) return ErrorCode::InvalidArgument;
	actors::VehicleConfig vcfg{};
	vcfg.kind = static_cast<actors::VehicleKind>(static_cast<uint8_t>(desc.kind));
	vcfg.chassis = desc.chassis; vcfg.max_drive_torque = desc.max_drive_torque;
	vcfg.query_filter.layer_mask = desc.suspension_mask; vcfg.query_filter.ignore_body = desc.chassis; vcfg.query_filter.include_sensors = false;
	vcfg.enable_ackermann = desc.enable_ackermann; vcfg.fixed_axle_z_ref = desc.fixed_axle_z_ref;
	vcfg.auto_fixed_axle = desc.auto_fixed_axle; vcfg.enable_abs = desc.enable_abs;
	vcfg.abs_slip_threshold = desc.abs_slip_threshold; vcfg.bekker_compaction_resistance = desc.bekker_compaction_resistance;
	core::AlignedBuffer<actors::WheelConfig> wcfgs;
	if (const ErrorCode err = wcfgs.try_reserve(wheels.size()); err != ErrorCode::Ok) return err;
	for (const WheelDesc &wd : wheels) {
		actors::WheelConfig wc{};
		wc.local_attach = to_vec3(wd.local_attach); wc.suspension_dir = to_vec3(wd.suspension_dir);
		wc.min_len = wd.min_len; wc.max_len = wd.max_len; wc.spring_k = wd.spring_k; wc.damper_c = wd.damper_c; wc.bump_stop_k = wd.bump_stop_k;
		wc.wheel_radius = wd.wheel_radius; wc.contact_width = wd.contact_width; wc.wheel_inertia = wd.wheel_inertia;
		wc.max_steer_rad = wd.max_steer_rad; wc.max_brake_torque = wd.max_brake_torque; wc.grip_long = wd.grip_long; wc.grip_lat = wd.grip_lat;
		wc.is_driven = wd.is_driven; wc.is_steerable = wd.is_steerable; wc.is_handbraked = wd.is_handbraked; wc.steer_scale = wd.steer_scale;
		(void)wcfgs.try_push_back(wc);
	}
	actors::VehicleController vc;
	if (const ErrorCode err = vc.configure(vcfg, wcfgs.span()); err != ErrorCode::Ok) return err;
	return core.vehicles.insert(std::move(vc));
}

Result<void> core_set_vehicle_input(WorldCore &core, VehicleHandle vehicle, const VehicleInputDesc &input) noexcept {
	actors::VehicleController *vc = core.vehicles.find(vehicle);
	if (vc == nullptr) return ErrorCode::InvalidHandle;
	if (!std::isfinite(input.throttle) || !std::isfinite(input.brake) || !std::isfinite(input.steer) || !std::isfinite(input.handbrake))
		return ErrorCode::InvalidArgument;
	actors::VehicleInput vi{}; vi.throttle = input.throttle; vi.brake = input.brake; vi.steer = input.steer; vi.handbrake = input.handbrake;
	vc->set_input(vi);
	return Result<void>::success();
}

Result<uint32_t> core_get_vehicle_wheels(const WorldCore &core, VehicleHandle vehicle, std::span<WheelStateReport> out_states) noexcept {
	const actors::VehicleController *vc = core.vehicles.find(vehicle);
	if (vc == nullptr) return ErrorCode::InvalidHandle;
	const auto states = vc->wheel_states();
	if (out_states.empty()) return static_cast<uint32_t>(states.size());
	const uint32_t n = static_cast<uint32_t>(std::min(states.size(), out_states.size()));
	for (uint32_t i = 0u; i < n; ++i) {
		const actors::WheelState &w = states[i];
		out_states[i] = WheelStateReport{w.grounded, w.suspension_len, w.steer_angle_rad, w.spin_angle_rad,
			w.suspension_force, w.force_long, w.force_lat};
	}
	return n;
}

bool core_destroy_vehicle(WorldCore &core, VehicleHandle vehicle) noexcept { return core.vehicles.erase(vehicle); }

// ---- Ragdoll Ops ----
Result<RagdollHandle> core_create_ragdoll_humanoid_16(WorldCore &core, const RagdollDesc &desc) noexcept {
	const matter::SpacePos root_pos = to_space_pos(desc.root_pose.position);
	const math::DQuat root_rot = to_dquat(desc.root_pose.rotation);
	if (!root_pos.is_finite() || !root_rot.is_finite() || root_rot.length_sq() <= 1.0e-24) return ErrorCode::InvalidArgument;
	const uint32_t rg_base = actors::RagdollRig::kReservedRagdollGroupBase;
	const uint32_t rg = desc.self_collide ? 0u : std::max(core.next_ragdoll_collision_group, rg_base);
	auto rig_res = actors::RagdollRig::create_humanoid_16(root_pos, root_rot.normalized(), core.bodies, core.shapes, desc.layer, desc.collision_mask, desc.self_collide, rg);
	if (!rig_res.ok()) return rig_res.error();
	if (!desc.self_collide) core.next_ragdoll_collision_group = (rg == 0xFFFF'FFFFu) ? rg_base : (rg + 1u);
	RagdollEntry entry{}; entry.rig = std::move(rig_res.value());
	for (const BodyHandle bh : entry.rig.bone_bodies()) sync_single_body_bounds(core, core.bodies.slot_of(bh));
	core.broadphase.optimize();
	const auto jspecs = entry.rig.joint_specs();
	if (const ErrorCode err = entry.joints.try_reserve(jspecs.size()); err != ErrorCode::Ok) { cleanup_ragdoll_resources(core, entry.joints.span(), entry.rig); return err; }
	for (const actors::RagdollJointSpec &js : jspecs) {
		JointDesc jd{};
		jd.kind = JointKind::SwingTwist; jd.body_a = js.parent_body; jd.body_b = js.child_body;
		jd.local_pos_a = to_vec3f(js.parent_local_anchor); jd.local_pos_b = to_vec3f(js.child_local_anchor);
		jd.local_axis_a = to_vec3f(js.twist_axis_parent); jd.local_axis_b = to_vec3f(js.twist_axis_child);
		jd.local_normal_a = to_vec3f(js.twist_axis_parent.perpendicular()); jd.local_normal_b = to_vec3f(js.twist_axis_child.perpendicular());
		const uint32_t sa = core.bodies.slot_of(js.parent_body), sb = core.bodies.slot_of(js.child_body);
		if (sa != kInvalidIndex && sb != kInvalidIndex) {
			const math::SimdQuat rq = (core.bodies.rotations()[sa].conjugate() * core.bodies.rotations()[sb]).normalized().to_quat_f32();
			jd.ref_rel_rot = Quatf{rq.x(), rq.y(), rq.z(), rq.w()};
		}
		jd.has_limits = true; jd.min_limit = js.swing_limit_rad; jd.max_limit = js.swing_limit_rad;
		jd.twist_min = -js.twist_limit_rad; jd.twist_max = js.twist_limit_rad;
		// Passive joint friction (realistic tendon/muscle resistance so resting ragdolls settle cleanly).
		jd.motor_mode = JointMotorMode::Velocity; jd.motor_target = 0.0f; jd.motor_max_effort = 2.0f;
		jd.secondary_motor_mode = JointMotorMode::Velocity; jd.secondary_motor_target = 0.0f; jd.secondary_motor_max_effort = 2.0f;
		auto jr = core_create_joint(core, jd);
		if (!jr.ok()) { cleanup_ragdoll_resources(core, entry.joints.span(), entry.rig); return jr.error(); }
		(void)entry.joints.try_push_back(jr.value());
	}
	auto rh = core.ragdolls.insert(std::move(entry));
	if (!rh.ok()) { cleanup_ragdoll_resources(core, entry.joints.span(), entry.rig); return rh.error(); }
	return rh.value();
}

Result<uint32_t> core_get_ragdoll_bones(const WorldCore &core, RagdollHandle ragdoll, std::span<BodyHandle> out_bodies) noexcept {
	const RagdollEntry *entry = core.ragdolls.find(ragdoll);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	const auto bones = entry->rig.bone_bodies();
	if (out_bodies.empty()) return static_cast<uint32_t>(bones.size());
	const uint32_t n = static_cast<uint32_t>(std::min(bones.size(), out_bodies.size()));
	for (uint32_t i = 0u; i < n; ++i) out_bodies[i] = bones[i];
	return n;
}

bool core_destroy_ragdoll(WorldCore &core, RagdollHandle ragdoll) noexcept {
	RagdollEntry *entry = core.ragdolls.find(ragdoll);
	if (entry == nullptr) return false;
	RagdollEntry owned = std::move(*entry);
	if (!core.ragdolls.erase(ragdoll)) return false;
	cleanup_ragdoll_resources(core, owned.joints.span(), owned.rig);
	return true;
}

// ---- Spatial Query Ops ----
RayHitReport core_ray_cast(const WorldCore &core, const WorldPos &origin, Vec3d direction, double max_distance, const QueryFilterDesc &filter) noexcept {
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
uint32_t core_overlap_sphere(const WorldCore &core, const WorldPos &center, double radius, const QueryFilterDesc &filter, std::span<BodyHandle> out_bodies) noexcept {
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

// ---- Complex Shape Ops ----
Result<ShapeHandle> core_create_convex_hull(WorldCore &core, std::span<const Vec3f> points, float convex_radius) noexcept {
	if (points.size() < 4u || !std::isfinite(convex_radius) || convex_radius < 0.0f) return ErrorCode::InvalidArgument;
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> pts;
	if (const ErrorCode err = pts.try_reserve(points.size()); err != ErrorCode::Ok) return err;
	for (const Vec3f &p : points) { if (!is_finite3f(p)) return ErrorCode::InvalidArgument; (void)pts.try_push_back(to_vec3(p)); }
	auto hull = geom::ConvexHull::build(pts.span(), convex_radius);
	return hull.ok() ? core.shapes.add_convex_hull(std::move(hull.value())) : Result<ShapeHandle>(hull.error());
}
Result<ShapeHandle> core_create_triangle_mesh(WorldCore &core, std::span<const Vec3f> vertices, std::span<const uint32_t> indices, MaterialId material) noexcept {
	if (vertices.size() < 3u || indices.size() < 3u || (indices.size() % 3u) != 0u) return ErrorCode::InvalidArgument;
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> verts;
	core::AlignedBuffer<geom::IndexedTriangle, BOIL_SIMD_ALIGN> tris;
	if (verts.try_reserve(vertices.size()) != ErrorCode::Ok || tris.try_reserve(indices.size() / 3u) != ErrorCode::Ok) return ErrorCode::OutOfMemory;
	for (const Vec3f &v : vertices) { if (!is_finite3f(v)) return ErrorCode::InvalidArgument; (void)verts.try_push_back(to_vec3(v)); }
	for (std::size_t i = 0u; i < indices.size(); i += 3u) {
		if (indices[i] >= vertices.size() || indices[i + 1u] >= vertices.size() || indices[i + 2u] >= vertices.size()) return ErrorCode::InvalidArgument;
		(void)tris.try_push_back(geom::IndexedTriangle{indices[i], indices[i + 1u], indices[i + 2u], material, 0x07u});
	}
	auto mesh = geom::TriangleMesh::build(verts.span(), tris.span());
	return mesh.ok() ? core.shapes.add_triangle_mesh(std::move(mesh.value())) : Result<ShapeHandle>(mesh.error());
}

Result<ShapeHandle> core_create_compound(WorldCore &core, std::span<const CompoundChildDesc> children) noexcept {
	if (children.empty()) return ErrorCode::InvalidArgument;
	core::AlignedBuffer<geom::CompoundChild, BOIL_SIMD_ALIGN> items;
	if (const ErrorCode err = items.try_reserve(children.size()); err != ErrorCode::Ok) return err;
	for (const CompoundChildDesc &cd : children) {
		const geom::ShapeRecord *rec = core.shapes.find(cd.shape);
		if (rec == nullptr) return ErrorCode::InvalidHandle;
		if (!is_finite3f(cd.local_pos) || !is_finite3f(cd.local_scale) || !is_finite_quatf(cd.local_rot) ||
		    std::abs(cd.local_scale.x) <= 1.0e-6f || std::abs(cd.local_scale.y) <= 1.0e-6f || std::abs(cd.local_scale.z) <= 1.0e-6f) {
			return ErrorCode::InvalidArgument;
		}
		const math::SimdVec3 p = to_vec3(cd.local_pos), s = to_vec3(cd.local_scale);
		const math::SimdQuat q = to_quat(cd.local_rot).normalized_or_identity();
		(void)items.try_push_back(geom::CompoundChild{cd.shape, p, q, s, geom::transform_bounds(rec->local_bounds, p, q, s)});
	}
	auto comp = geom::CompoundLayout::build(items.span());
	return comp.ok() ? core.shapes.add_compound(std::move(comp.value())) : Result<ShapeHandle>(comp.error());
}

// ---- Terrain & Fluid Ops ----

Result<TerrainHandle> core_create_terrain(WorldCore &core, const TerrainDesc &desc) noexcept {
	if (desc.width < 2u || desc.height < 2u || !is_finite3f(desc.cell_scale) ||
	    desc.cell_scale.x <= 0.0f || desc.cell_scale.y <= 0.0f || desc.cell_scale.z <= 0.0f ||
	    !to_space_pos(desc.origin).is_finite() || !std::isfinite(desc.crater_energy_threshold_j) ||
	    desc.crater_energy_threshold_j < 0.0f || !core.materials.is_valid(desc.material)) return ErrorCode::InvalidArgument;
	auto hf_res = geom::HeightFieldGrid::create(desc.width, desc.height, math::SimdVec3::zero(), to_vec3(desc.cell_scale), 0.0f, desc.material);
	if (!hf_res.ok()) return hf_res.error();
	geom::HeightFieldGrid &hf = hf_res.value();
	float min_h = 0.0f, max_h = 0.0f;
	if (desc.initial_heights != nullptr) {
		min_h = 1.0e30f; max_h = -1.0e30f;
		for (uint32_t gy = 0u; gy < desc.height; ++gy) {
			for (uint32_t gx = 0u; gx < desc.width; ++gx) {
				const float h = desc.initial_heights[static_cast<std::size_t>(gy) * desc.width + gx];
				hf.set_height(gx, gy, h);
				if (std::isfinite(h)) {
					const float wy = h * desc.cell_scale.y;
					min_h = std::min(min_h, wy); max_h = std::max(max_h, wy);
				}
			}
		}
		if (min_h > max_h) { min_h = 0.0f; max_h = 0.0f; }
		(void)hf.commit_dirty_tiles();
	}
	auto hf_shape_res = core.shapes.add_heightfield(std::move(hf));
	if (!hf_shape_res.ok()) return hf_shape_res.error();
	const ShapeHandle hf_shape = hf_shape_res.value();
	ShapeHandle sdf_shape = ShapeHandle::invalid();
	uint32_t sdf_payload = kInvalidIndex;
	if (desc.attach_sdf_layer) {
		if (!std::isfinite(desc.sdf_voxel_size) || desc.sdf_voxel_size <= 0.0f) { (void)core.shapes.remove(hf_shape); return ErrorCode::InvalidArgument; }
		const float band = desc.sdf_voxel_size * 4.0f;
		auto sdf_res = geom::SdfVolume::create(desc.sdf_voxel_size, band, math::SimdVec3::zero(), desc.material);
		if (!sdf_res.ok()) { (void)core.shapes.remove(hf_shape); return sdf_res.error(); }
		const float ext_x = static_cast<float>(desc.width - 1u) * desc.cell_scale.x;
		const float ext_z = static_cast<float>(desc.height - 1u) * desc.cell_scale.z;
		sdf_res.value().set_domain_bounds(geom::LocalBounds{
			math::SimdVec3(0.0f, min_h - 64.0f, 0.0f),
			math::SimdVec3(ext_x, max_h, ext_z)});
		auto sr = core.shapes.add_sdf_volume(std::move(sdf_res.value()));
		if (!sr.ok()) { (void)core.shapes.remove(hf_shape); return sr.error(); }
		sdf_shape = sr.value(); sdf_payload = core.shapes.find(sdf_shape)->payload_index;
		if (geom::HeightFieldGrid *stored_hf = core.shapes.heightfield_mut(core.shapes.find(hf_shape)->payload_index)) {
			stored_hf->set_has_sdf_layer(true);
		}
	}
	auto cleanup = [&]() noexcept { if (sdf_shape.is_valid()) (void)core.shapes.remove(sdf_shape); (void)core.shapes.remove(hf_shape); };
	BodyDesc bd{}; bd.position = desc.origin; bd.shape = hf_shape; bd.material = desc.material;
	bd.motion_type = MotionType::Static; bd.start_active = false;
	auto body_res = core_create_body(core, bd);
	if (!body_res.ok()) { cleanup(); return body_res.error(); }
	BodyHandle sdf_body = BodyHandle::invalid();
	if (desc.attach_sdf_layer) {
		bd.shape = sdf_shape;
		auto sb_res = core_create_body(core, bd);
		if (!sb_res.ok()) { (void)core_destroy_body(core, body_res.value()); cleanup(); return sb_res.error(); }
		sdf_body = sb_res.value();
	}
	TerrainEntry entry{};
	entry.shape = hf_shape; entry.sdf_shape = sdf_shape; entry.body = body_res.value(); entry.sdf_body = sdf_body;
	entry.hf_payload = core.shapes.find(hf_shape)->payload_index; entry.sdf_payload = sdf_payload;
	entry.origin = to_space_pos(desc.origin); entry.material = desc.material;
	entry.deformable = desc.deformable; entry.params.energy_threshold_j = desc.crater_energy_threshold_j;
	auto th = core.terrains.insert(std::move(entry));
	if (!th.ok()) {
		if (sdf_body.is_valid()) (void)core_destroy_body(core, sdf_body);
		(void)core_destroy_body(core, body_res.value()); cleanup(); return th.error();
	}
	// Rebind all terrains because ShapeStore::add_heightfield/add_sdf may have relocated buffers.
	for (std::size_t ti = 0u; ti < core.terrains.size(); ++ti) {
		rebind_terrain_entry(core, core.terrains.handle_at(ti), core.terrains.dense_span()[ti]);
	}
	return th.value();
}

Result<CraterReport> core_apply_terrain_crater(
	WorldCore &core, TerrainHandle terrain, const WorldPos &world_point, float kinetic_energy_j, float footprint_radius) noexcept {
	TerrainEntry *entry = core.terrains.find(terrain);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	const matter::SpacePos wp = to_space_pos(world_point);
	if (!wp.is_finite() || !std::isfinite(kinetic_energy_j) || kinetic_energy_j < 0.0f ||
	    !std::isfinite(footprint_radius) || footprint_radius < 0.0f) return ErrorCode::InvalidArgument;
	if (!entry->deformable) return CraterReport{};
	rebind_terrain_entry(core, terrain, *entry);
	const uint32_t t_slot = core.bodies.slot_of(entry->body);
	matter::ImpactEvent ev{wp, math::SimdVec3::unit_y(), 0.0f, kinetic_energy_j, footprint_radius, kInvalidIndex, t_slot, entry->material};
	core.scratch_dirty_terrain.clear();
	const terrain::CraterResult res = entry->terrain.apply_impact(ev, &core.scratch_dirty_terrain);
	if (res.deformed) {
		(void)entry->edit_log.record_crater(ev);
		core.manifold_cache.invalidate_slot(t_slot);
		core.shapes.refresh_bounds(entry->shape); sync_single_body_bounds(core, t_slot);
		const double r = std::max(res.radius, footprint_radius);
		if (entry->sdf_shape.is_valid() && entry->sdf_payload != kInvalidIndex) {
			const terrain::SdfCarveResult sdf_res = entry->terrain.carve_crater_sdf_world(wp, static_cast<float>(r));
			if (sdf_res.carved) {
				core.shapes.refresh_bounds(entry->sdf_shape);
				if (entry->sdf_body.is_valid()) {
					const uint32_t sdf_slot = core.bodies.slot_of(entry->sdf_body);
					core.manifold_cache.invalidate_slot(sdf_slot); sync_single_body_bounds(core, sdf_slot);
				}
			}
		}
		core.broadphase.optimize();
		const double wake_rx = r * 1.55 + 4.0;
		const double wake_ry = static_cast<double>(std::max(res.depth, 2.0f)) + 3.0;
		wake_dynamic_in_bounds(core, spatial::SpaceBounds{wp, math::SimdDVec3(wake_rx, wake_ry, wake_rx)}, 0.25);
	}
	return CraterReport{res.deformed, res.radius, res.depth, res.excavated_volume, res.rim_deposited_volume, res.dirty_tiles, res.new_revision};
}

Result<double> core_carve_terrain_tunnel(
	WorldCore &core, TerrainHandle terrain, const WorldPos &start, const WorldPos &end, float radius) noexcept {
	TerrainEntry *entry = core.terrains.find(terrain);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	if (entry->sdf_payload == kInvalidIndex) return ErrorCode::UnsupportedOperation;
	const matter::SpacePos s_pos = to_space_pos(start), e_pos = to_space_pos(end);
	if (!s_pos.is_finite() || !e_pos.is_finite() || !std::isfinite(radius) || radius <= 0.0f) return ErrorCode::InvalidArgument;
	rebind_terrain_entry(core, terrain, *entry);
	geom::SdfVolume *sdf = core.shapes.sdf_mut(entry->sdf_payload);
	geom::HeightFieldGrid *hf = core.shapes.heightfield_mut(entry->hf_payload);
	if (sdf == nullptr || !sdf->is_initialized()) return ErrorCode::InvalidState;
	if (sdf->background_value() > 0.0f) {
		const math::SimdVec3 a = (s_pos - entry->origin).to_vec3f(), b = (e_pos - entry->origin).to_vec3f();
		const float bw = static_cast<float>(geom::SdfVolume::kBrickSize) * sdf->voxel_size(), pad = std::max(bw, 1.0f);
		const float ext_x = hf ? (static_cast<float>(hf->width() - 1u) * hf->cell_scale().x()) : 0.0f;
		const float ext_z = hf ? (static_cast<float>(hf->height() - 1u) * hf->cell_scale().z()) : 0.0f;
		const geom::LocalBounds hf_b = hf ? hf->bounds() : geom::LocalBounds::empty();
		const float hf_max_y = hf_b.is_valid() ? hf_b.max.y() : 0.0f;
		const bool above = std::max(a.y(), b.y()) > hf_max_y;
		math::SimdVec3 rmin = math::SimdVec3::min(a, b) - math::SimdVec3::splat(radius + pad);
		math::SimdVec3 rmax = math::SimdVec3::max(a, b) + math::SimdVec3::splat(radius + pad);
		if (hf != nullptr) {
			rmin = math::SimdVec3(std::max(rmin.x(), 0.0f), rmin.y(), std::max(rmin.z(), 0.0f));
			rmax = math::SimdVec3(std::min(rmax.x(), ext_x), above ? rmax.y() : std::min(rmax.y(), hf_max_y), std::min(rmax.z(), ext_z));
		}
		if (rmin.x() < rmax.x() && rmin.y() < rmax.y() && rmin.z() < rmax.z()) {
			const geom::BrickCoord bmin = sdf->world_to_brick(rmin + math::SimdVec3::splat(1.0e-4f));
			const geom::BrickCoord bmax = sdf->world_to_brick(rmax - math::SimdVec3::splat(1.0e-4f));
			const int64_t nx = int64_t{bmax.x} - bmin.x + 1, ny = int64_t{bmax.y} - bmin.y + 1, nz = int64_t{bmax.z} - bmin.z + 1;
			if (nx > 0 && ny > 0 && nz > 0 && nx * ny * nz <= 65536) {
				const geom::LocalBounds pa = sdf->active_bounds();
				const bool hp = pa.is_valid();
				const geom::BrickCoord pmin = hp ? sdf->world_to_brick(pa.min + math::SimdVec3::splat(1.0e-4f)) : geom::BrickCoord{};
				const geom::BrickCoord pmax = hp ? sdf->world_to_brick(pa.max - math::SimdVec3::splat(1.0e-4f)) : geom::BrickCoord{};
				if (sdf->has_domain_bounds()) {
					geom::LocalBounds nd = sdf->domain_bounds();
					const float by0 = static_cast<float>(bmin.y) * bw;
					const float ty1 = above ? std::max(nd.max.y(), static_cast<float>(bmax.y + 1) * bw) : nd.max.y();
					nd.min = math::SimdVec3(nd.min.x(), std::min(nd.min.y(), by0), nd.min.z());
					nd.max = math::SimdVec3(nd.max.x(), ty1, nd.max.z());
					sdf->set_domain_bounds(nd);
				}
				for (int32_t bz = bmin.z; bz <= bmax.z; ++bz)
					for (int32_t by = bmin.y; by <= bmax.y; ++by)
						for (int32_t bx = bmin.x; bx <= bmax.x; ++bx)
							if (!(hp && bx >= pmin.x && bx <= pmax.x && by >= pmin.y && by <= pmax.y && bz >= pmin.z && bz <= pmax.z))
								(void)sdf->set_brick_state(geom::BrickCoord{bx, by, bz}, geom::OccupancyState::Solid);
			}
		}
	}
	const terrain::SdfCarveResult res = entry->terrain.carve_tunnel_sdf_world(s_pos, e_pos, radius);
	if (res.carved) {
		core.shapes.refresh_bounds(entry->sdf_shape);
		const uint32_t t_slot = core.bodies.slot_of(entry->body);
		if (entry->sdf_body.is_valid()) {
			const uint32_t sdf_slot = core.bodies.slot_of(entry->sdf_body);
			core.manifold_cache.invalidate_slot(sdf_slot); sync_single_body_bounds(core, sdf_slot);
		}
		if (hf != nullptr) {
			const math::SimdDVec3 ra = s_pos - entry->origin, rb = e_pos - entry->origin, seg = rb - ra;
			const math::SimdVec3 cs = hf->cell_scale();
			const double sx = cs.x(), sy = cs.y(), sz = cs.z(), rd = radius, seg_l2 = seg.length_sq();
			auto clamp_cell = [](double v, int32_t hi) noexcept -> int32_t {
				return static_cast<int32_t>(std::clamp(std::floor(v), 0.0, static_cast<double>(hi)));
			};
			const int32_t cx_max = static_cast<int32_t>(hf->width() - 2u), cy_max = static_cast<int32_t>(hf->height() - 2u);
			const int32_t gx0 = clamp_cell((std::min(ra.x(), rb.x()) - rd) / sx, cx_max);
			const int32_t gx1 = clamp_cell((std::max(ra.x(), rb.x()) + rd) / sx, cx_max);
			const int32_t gy0 = clamp_cell((std::min(ra.z(), rb.z()) - rd) / sz, cy_max);
			const int32_t gy1 = clamp_cell((std::max(ra.z(), rb.z()) + rd) / sz, cy_max);
			bool punched = false;
			for (int32_t gy = gy0; gy <= gy1; ++gy) {
				for (int32_t gx = gx0; gx <= gx1; ++gx) {
					const uint32_t ux = static_cast<uint32_t>(gx), uy = static_cast<uint32_t>(gy);
					const float h00 = hf->height_at(ux, uy), h10 = hf->height_at(ux + 1u, uy);
					const float h01 = hf->height_at(ux, uy + 1u), h11 = hf->height_at(ux + 1u, uy + 1u);
					if (!std::isfinite(h00) || !std::isfinite(h10) || !std::isfinite(h01) || !std::isfinite(h11)) continue;
					const double h_lo = static_cast<double>(std::min(std::min(h00, h10), std::min(h01, h11))) * sy;
					const double h_hi = static_cast<double>(std::max(std::max(h00, h10), std::max(h01, h11))) * sy;
					const math::SimdDVec3 bmin(gx * sx - rd, h_lo - rd, gy * sz - rd);
					const math::SimdDVec3 bmax((gx + 1) * sx + rd, h_hi + rd, (gy + 1) * sz + rd);
					if (!segment_intersects_aabb(ra, rb, bmin, bmax)) continue;
					const math::SimdDVec3 cc((gx + 0.5) * sx, 0.5 * (h_lo + h_hi), (gy + 0.5) * sz);
					const double t = (seg_l2 > 1.0e-12) ? std::clamp(math::SimdDVec3::dot(cc - ra, seg) / seg_l2, 0.0, 1.0) : 0.0;
					const math::SimdDVec3 q = ra + seg * t;
					const uint32_t bx = (std::abs(q.x() - (gx + 1) * sx) < std::abs(q.x() - gx * sx)) ? (ux + 1u) : ux;
					const uint32_t by = (std::abs(q.z() - (gy + 1) * sz) < std::abs(q.z() - gy * sz)) ? (uy + 1u) : uy;
					hf->set_hole(bx, by);
					punched = true;
				}
			}
			if (punched) { (void)hf->commit_dirty_tiles(); core.shapes.refresh_bounds(entry->shape); }
		}
		core.manifold_cache.invalidate_slot(t_slot); sync_single_body_bounds(core, t_slot);
		const math::SimdDVec3 d = e_pos - s_pos;
		core.broadphase.optimize();
		wake_dynamic_in_bounds(core, spatial::SpaceBounds{s_pos.translated(d * 0.5), d.abs() * 0.5 + math::SimdDVec3::splat(radius)}, 0.25);
	}
	return res.excavated_volume;
}

Result<double> core_sample_terrain_height_pos(const WorldCore &core, TerrainHandle terrain, const WorldPos &world_pos) noexcept {
	const TerrainEntry *entry = core.terrains.find(terrain);
	if (entry == nullptr) return ErrorCode::InvalidHandle;
	const geom::HeightFieldGrid *hf = core.shapes.heightfield(entry->hf_payload);
	if (hf == nullptr) return ErrorCode::InvalidState;
	const matter::SpacePos wp = to_space_pos(world_pos);
	if (!wp.is_finite()) return ErrorCode::InvalidArgument;
	const math::SimdDVec3 rel = wp - entry->origin;
	const geom::HeightSample s = hf->sample_height(static_cast<float>(rel.x()), static_cast<float>(rel.z()));
	if (!s.valid) return ErrorCode::InvalidArgument;
	return static_cast<double>(entry->origin.cy) * matter::kSpaceCellSize + entry->origin.ly + static_cast<double>(s.height);
}

Result<float> core_sample_terrain_height(const WorldCore &core, TerrainHandle terrain, double world_x, double world_z) noexcept {
	auto res = core_sample_terrain_height_pos(core, terrain, WorldPos::from_meters(world_x, 0.0, world_z));
	return res.ok() ? Result<float>(static_cast<float>(res.value())) : Result<float>(res.error());
}

Result<FluidHandle> core_create_water_volume(WorldCore &core, const WaterDesc &desc) noexcept {
	fluid::WaterVolumeDesc wd{};
	wd.origin = to_space_pos(desc.origin); wd.cell_size = desc.cell_size;
	wd.dim_x = desc.dim_x; wd.dim_y = desc.dim_y; wd.dim_z = desc.dim_z;
	wd.surface_y = desc.surface_y; wd.rest_depth = desc.rest_depth;
	wd.density_kg_m3 = desc.density; wd.viscosity = desc.viscosity;
	wd.enable_3d_gpu = desc.enable_3d_gpu && (core.metal != nullptr); wd.auto_added_mass = desc.auto_added_mass;
	fluid::WaterSolver solver;
	Result<void> res = solver.init(wd, core.metal, core.has_metallib_path ? core.metallib_path : nullptr);
	if (!res.ok() && wd.enable_3d_gpu) { wd.enable_3d_gpu = false; res = solver.init(wd, nullptr, nullptr); }
	return res.ok() ? core.waters.insert(std::move(solver)) : Result<FluidHandle>(res.error());
}

Result<void> core_set_atmosphere(WorldCore &core, const AtmosphereDesc &desc) noexcept {
	fluid::AtmosphereDesc ad{};
	ad.spherical = desc.spherical; ad.planet_center = to_space_pos(desc.planet_center);
	ad.planet_radius = desc.planet_radius; ad.sea_level_y = desc.sea_level_y;
	ad.sea_level_density = desc.sea_level_density; ad.scale_height = desc.scale_height;
	ad.vacuum_cutoff_altitude = desc.vacuum_cutoff_altitude; ad.ambient_wind = to_vec3(desc.ambient_wind);
	ad.gust_strength = desc.gust_strength; ad.gust_frequency = desc.gust_frequency_hz;
	ad.gas_constant_r = desc.gas_constant_r; ad.temperature_k = desc.temperature_k;
	ad.adiabatic_index = desc.adiabatic_index; ad.sea_level_pressure = desc.sea_level_pressure;
	ad.model = static_cast<fluid::AtmosphereModel>(desc.model); ad.lapse_rate_k_per_m = desc.lapse_rate_k_per_m;
	ad.tropopause_altitude_m = desc.tropopause_altitude_m; ad.surface_gravity_m_s2 = desc.surface_gravity_m_s2;
	ad.enable_wake_pressure_projection = desc.enable_wake_pressure_projection; ad.wake_jacobi_iterations = desc.wake_jacobi_iterations;
	ad.enable_compressible_bluff_drag = desc.enable_compressible_bluff_drag; ad.enable_two_way_wake_reaction = desc.enable_two_way_wake_reaction;
	ad.enable_air_buoyancy = desc.enable_air_buoyancy; ad.default_magnus_coeff = desc.default_magnus_coeff;
	if (desc.enable_3d_wake_grid && desc.wake_dim > 0u) {
		ad.grid_origin = to_space_pos(desc.wake_origin); ad.grid_nx = ad.grid_ny = ad.grid_nz = desc.wake_dim;
		ad.cell_size = desc.wake_cell_size;
	}
	if (const Result<void> res = core.air.init(ad, core.metal, core.has_metallib_path ? core.metallib_path : nullptr); !res.ok())
		return res.error();
	core.air.clear_aero_surfaces(); core.aero_meta.clear(); core.has_atmosphere = true;
	return Result<void>::success();
}

Result<void> core_set_ambient_wind(WorldCore &core, Vec3f ambient_wind) noexcept {
	if (!core.has_atmosphere) return ErrorCode::InvalidState;
	if (!is_finite3f(ambient_wind)) return ErrorCode::InvalidArgument;
	core.air.set_ambient_wind(to_vec3(ambient_wind));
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
	as.oswald_efficiency = surface.oswald_efficiency;
	as.control_deflection_rad = surface.control_deflection_rad;
	as.control_effectiveness = surface.control_effectiveness;
	as.cm0 = surface.cm0; as.chord_len = surface.chord_len;
	as.cd_flat_plate = surface.cd_flat_plate; as.alpha0_rad = surface.alpha0_rad; as.cmq = surface.cmq;
	as.cl_slope_is_section_2d = surface.cl_slope_is_section_2d;
	as.downwash_source_surface = surface.downwash_source_surface; as.downwash_factor = surface.downwash_factor;
	auto res = core.air.add_aero_surface(as);
	if (!res.ok()) return res.error();
	const Result<void> meta_res = core.aero_meta.try_push_back(AeroSurfaceMeta{res.value(), surface.body});
	if (!meta_res.ok()) core.air.deactivate_aero_surface(res.value());
	return meta_res;
}

} // namespace boil::world

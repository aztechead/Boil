// Boil Physics Engine — Layer 6 Internal World Core Implementation
// SPDX-License-Identifier: MIT

#include "L6_world/world_impl.hpp"
#include "L3_matter/relativity.hpp"
#include "L6_world/contact_event_lazy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <new>

namespace boil::world {

namespace {

[[nodiscard]] substrate::JobSchedulerConfig make_scheduler_config(uint32_t worker_threads) noexcept {
	substrate::JobSchedulerConfig cfg{};
	if (worker_threads > 0u) { cfg.perf_workers = (worker_threads > 1u) ? (worker_threads - 1u) : 0u; cfg.eff_workers = 0u; }
	return cfg;
}

[[nodiscard]] bool file_exists(const char *path) noexcept {
	if (path == nullptr || path[0] == '\0') return false;
	std::FILE *fp = std::fopen(path, "rb");
	if (fp == nullptr) return false;
	std::fclose(fp); return true;
}

inline constexpr double kMaxPhysicalMag = 1.0e100;

[[nodiscard]] inline bool is_finite3f(Vec3f v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
[[nodiscard]] inline bool is_finite3d(Vec3d v) noexcept { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
[[nodiscard]] inline bool is_safe_vec3d(math::SimdDVec3 v) noexcept {
	return v.is_finite() && std::abs(v.x()) <= kMaxPhysicalMag && std::abs(v.y()) <= kMaxPhysicalMag && std::abs(v.z()) <= kMaxPhysicalMag;
}
[[nodiscard]] inline bool is_safe_space_pos(const matter::SpacePos &p) noexcept {
	return p.is_finite() && std::abs(p.lx) <= kMaxPhysicalMag && std::abs(p.ly) <= kMaxPhysicalMag && std::abs(p.lz) <= kMaxPhysicalMag;
}
[[nodiscard]] bool try_normalize_dquat(const math::DQuat &q, math::DQuat &out) noexcept {
	if (!q.is_finite()) return false;
	const double m = std::max(std::max(std::abs(q.x()), std::abs(q.y())), std::max(std::abs(q.z()), std::abs(q.w())));
	if (!std::isfinite(m) || m <= 1.0e-12) return false;
	const math::DQuat s(q.x() / m, q.y() / m, q.z() / m, q.w() / m);
	const double l2 = s.length_sq();
	if (!std::isfinite(l2) || l2 <= 0.0) return false;
	const double inv = 1.0 / std::sqrt(l2);
	out = math::DQuat(s.x() * inv, s.y() * inv, s.z() * inv, s.w() * inv);
	return out.is_finite();
}
[[nodiscard]] bool is_valid_quatf(Quatf q) noexcept {
	if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w)) return false;
	const float m = std::max(std::max(std::abs(q.x), std::abs(q.y)), std::max(std::abs(q.z), std::abs(q.w)));
	return std::isfinite(m) && m > 1.0e-12f;
}
[[nodiscard]] bool validate_joint_desc(const JointDesc &d) noexcept {
	if (static_cast<uint8_t>(d.kind) > static_cast<uint8_t>(JointKind::Path) ||
	    static_cast<uint8_t>(d.motor_mode) > static_cast<uint8_t>(JointMotorMode::Position) ||
	    static_cast<uint8_t>(d.secondary_motor_mode) > static_cast<uint8_t>(JointMotorMode::Position)) return false;
	if (!is_finite3f(d.local_pos_a) || !is_finite3f(d.local_pos_b) || !is_finite3f(d.local_axis_a) ||
	    !is_finite3f(d.local_axis_b) || !is_finite3f(d.local_normal_a) || !is_finite3f(d.local_normal_b) ||
	    !is_finite3f(d.path_p0) || !is_finite3f(d.path_p1) || !is_valid_quatf(d.ref_rel_rot)) return false;
	const float vals[] = {d.min_limit, d.max_limit, d.twist_min, d.twist_max, d.ratio, d.frequency_hz, d.damping_ratio,
		d.motor_target, d.motor_kp, d.motor_kd, d.motor_max_effort, d.secondary_motor_target,
		d.secondary_motor_kp, d.secondary_motor_kd, d.secondary_motor_max_effort, d.break_force, d.break_torque,
		d.fatigue_threshold_n, d.fatigue_decay_rate, d.yield_force_n};
	for (const float v : vals) if (!std::isfinite(v)) return false;
	for (int i = 0; i < 6; ++i) if (!std::isfinite(d.dof_min[i]) || !std::isfinite(d.dof_max[i])) return false;
	if (d.frequency_hz < 0.0f || d.damping_ratio < 0.0f || d.motor_kp < 0.0f || d.motor_kd < 0.0f ||
	    d.motor_max_effort < 0.0f || d.secondary_motor_kp < 0.0f || d.secondary_motor_kd < 0.0f ||
	    d.secondary_motor_max_effort < 0.0f || d.break_force < 0.0f || d.break_torque < 0.0f ||
	    d.fatigue_threshold_n < 0.0f || d.fatigue_decay_rate < 0.0f || d.yield_force_n < 0.0f) return false;
	if (d.has_world_anchor && !is_safe_space_pos(to_space_pos(d.world_anchor))) return false;
	if (d.has_fixed_points && (!is_safe_space_pos(to_space_pos(d.fixed_point_a)) || !is_safe_space_pos(to_space_pos(d.fixed_point_b))))
		return false;
	return true;
}

struct SymMat3d { double xx = 0.0, yy = 0.0, zz = 0.0, xy = 0.0, xz = 0.0, yz = 0.0; };

[[nodiscard]] SymMat3d mat44_to_sym3d(const math::SimdMat44 &m) noexcept {
	return SymMat3d{
		m.c[0].x(), m.c[1].y(), m.c[2].z(),
		0.5 * (static_cast<double>(m.c[1].x()) + m.c[0].y()),
		0.5 * (static_cast<double>(m.c[2].x()) + m.c[0].z()),
		0.5 * (static_cast<double>(m.c[2].y()) + m.c[1].z())};
}

[[nodiscard]] math::SimdMat44 sym3d_to_mat44(const SymMat3d &t) noexcept {
	return math::SimdMat44(
		math::SimdVec4(static_cast<float>(t.xx), static_cast<float>(t.xy), static_cast<float>(t.xz), 0.0f),
		math::SimdVec4(static_cast<float>(t.xy), static_cast<float>(t.yy), static_cast<float>(t.yz), 0.0f),
		math::SimdVec4(static_cast<float>(t.xz), static_cast<float>(t.yz), static_cast<float>(t.zz), 0.0f),
		math::SimdVec4(0.0f, 0.0f, 0.0f, 1.0f));
}

[[nodiscard]] SymMat3d scale_sym3d(const SymMat3d &in, math::SimdVec3 scale) noexcept {
	const double sx_s = scale.x(), sy_s = scale.y(), sz_s = scale.z();
	const double sx = std::abs(sx_s), sy = std::abs(sy_s), sz = std::abs(sz_s), vs = sx * sy * sz;
	const double cov_x = std::max(0.0, 0.5 * (in.yy + in.zz - in.xx)) * sx * sx * vs;
	const double cov_y = std::max(0.0, 0.5 * (in.xx + in.zz - in.yy)) * sy * sy * vs;
	const double cov_z = std::max(0.0, 0.5 * (in.xx + in.yy - in.zz)) * sz * sz * vs;
	return SymMat3d{cov_y + cov_z, cov_x + cov_z, cov_x + cov_y,
		in.xy * sx_s * sy_s * vs, in.xz * sx_s * sz_s * vs, in.yz * sy_s * sz_s * vs};
}

[[nodiscard]] SymMat3d rotate_sym3d(const math::SimdQuat &q, const SymMat3d &in) noexcept {
	const math::SimdMat44 rm = math::SimdMat44::from_quat(q.normalized_or_identity());
	const double r[3][3] = {
		{rm.c[0].x(), rm.c[1].x(), rm.c[2].x()},
		{rm.c[0].y(), rm.c[1].y(), rm.c[2].y()},
		{rm.c[0].z(), rm.c[1].z(), rm.c[2].z()}};
	const double a[3][3] = {{in.xx, in.xy, in.xz}, {in.xy, in.yy, in.yz}, {in.xz, in.yz, in.zz}};
	double tmp[3][3]{};
	for (int i = 0; i < 3; ++i)
		for (int k = 0; k < 3; ++k)
			tmp[i][k] = r[i][0] * a[0][k] + r[i][1] * a[1][k] + r[i][2] * a[2][k];
	auto e = [&](int i, int j) noexcept { return tmp[i][0] * r[j][0] + tmp[i][1] * r[j][1] + tmp[i][2] * r[j][2]; };
	return SymMat3d{e(0, 0), e(1, 1), e(2, 2), e(0, 1), e(0, 2), e(1, 2)};
}

void clamp_inertia_diag(SymMat3d &t) noexcept {
	double ix = std::max(t.xx, 1.0e-5), iy = std::max(t.yy, 1.0e-5), iz = std::max(t.zz, 1.0e-5);
	if (ix > iy + iz) ix = iy + iz;
	else if (iy > ix + iz) iy = ix + iz;
	else if (iz > ix + iy) iz = ix + iy;
	t.xx = ix; t.yy = iy; t.zz = iz;
}

[[nodiscard]] bool is_shape_unbounded_impl(const geom::ShapeStore &shapes, ShapeHandle h, uint32_t depth) noexcept {
	if (depth >= 12u || !h.is_valid()) return false;
	const geom::ShapeRecord *rec = shapes.find(h);
	if (rec == nullptr) return false;
	switch (rec->kind) {
	case geom::ShapeKind::Plane: return true;
	case geom::ShapeKind::SphericalTerrain: return false;
	case geom::ShapeKind::SdfVolume: { const geom::SdfVolume *sdf = shapes.sdf(rec->payload_index); return sdf != nullptr && sdf->background_value() < 0.0f; }
	case geom::ShapeKind::Scaled: case geom::ShapeKind::Transformed: case geom::ShapeKind::OffsetCom:
		return is_shape_unbounded_impl(shapes, rec->decorator.child, depth + 1u);
	case geom::ShapeKind::Compound: {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr) return false;
		for (uint32_t i = 0u; i < comp->child_count(); ++i) if (is_shape_unbounded_impl(shapes, comp->child(i).shape, depth + 1u)) return true;
		return false;
	}
	default: return false;
	}
}

[[nodiscard]] bool shape_references_target(
	const geom::ShapeStore &shapes, ShapeHandle root, ShapeHandle target, uint32_t depth = 0u) noexcept {
	if (!root.is_valid() || depth >= 16u) return false;
	if (root == target) return true;
	const geom::ShapeRecord *rec = shapes.find(root);
	if (rec == nullptr) return false;
	switch (rec->kind) {
	case geom::ShapeKind::Scaled: case geom::ShapeKind::Transformed: case geom::ShapeKind::OffsetCom:
		return shape_references_target(shapes, rec->decorator.child, target, depth + 1u);
	case geom::ShapeKind::Compound: {
		const geom::CompoundLayout *comp = shapes.compound(rec->payload_index);
		if (comp == nullptr) return false;
		for (uint32_t i = 0u; i < comp->child_count(); ++i) if (shape_references_target(shapes, comp->child(i).shape, target, depth + 1u)) return true;
		return false;
	}
	default: return false;
	}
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
		double tm = 0.0, tv = 0.0;
		math::SimdDVec3 com_sum = math::SimdDVec3::zero();
		SymMat3d i_orig{};
		for (uint32_t i = 0u; i < comp->child_count(); ++i) {
			const geom::CompoundChild &ch = comp->child(i);
			const geom::MassProperties cp = derive_shape_mass_props(shapes, ch.shape, density, depth + 1u);
			const double vs = static_cast<double>(std::abs(ch.scale.x() * ch.scale.y() * ch.scale.z()));
			if (cp.mass <= 0.0f || vs <= 0.0) continue;
			const double m_c = static_cast<double>(cp.mass) * vs;
			const SymMat3d i_rot = rotate_sym3d(ch.rot, scale_sym3d(mat44_to_sym3d(cp.inertia), ch.scale));
			const math::SimdDVec3 p = math::SimdDVec3::from_vec3f(ch.pos + ch.rot.rotate(ch.scale * cp.center_of_mass));
			const double p2 = p.x() * p.x() + p.y() * p.y() + p.z() * p.z();
			tm += m_c; tv += static_cast<double>(cp.volume) * vs; com_sum += p * m_c;
			i_orig.xx += i_rot.xx + m_c * (p2 - p.x() * p.x());
			i_orig.yy += i_rot.yy + m_c * (p2 - p.y() * p.y());
			i_orig.zz += i_rot.zz + m_c * (p2 - p.z() * p.z());
			i_orig.xy += i_rot.xy - m_c * (p.x() * p.y());
			i_orig.xz += i_rot.xz - m_c * (p.x() * p.z());
			i_orig.yz += i_rot.yz - m_c * (p.y() * p.z());
		}
		if (tm > 0.0) {
			const math::SimdDVec3 c = com_sum / tm;
			const double c2 = c.x() * c.x() + c.y() * c.y() + c.z() * c.z();
			SymMat3d i_com{i_orig.xx - tm * (c2 - c.x() * c.x()), i_orig.yy - tm * (c2 - c.y() * c.y()),
				i_orig.zz - tm * (c2 - c.z() * c.z()), i_orig.xy + tm * (c.x() * c.y()),
				i_orig.xz + tm * (c.x() * c.z()), i_orig.yz + tm * (c.y() * c.z())};
			clamp_inertia_diag(i_com);
			out.mass = static_cast<float>(tm); out.volume = static_cast<float>(tv);
			out.center_of_mass = c.to_vec3f(); out.inertia = sym3d_to_mat44(i_com);
		}
		return out;
	}
	case geom::ShapeKind::Scaled: {
		geom::MassProperties cp = derive_shape_mass_props(shapes, rec->decorator.child, density, depth + 1u);
		const math::SimdVec3 s = rec->decorator.scale.abs();
		const float vs = s.x() * s.y() * s.z();
		if (cp.mass <= 0.0f || vs <= 0.0f) return out;
		cp.mass *= vs; cp.volume *= vs;
		cp.center_of_mass = rec->decorator.scale * cp.center_of_mass;
		SymMat3d si = scale_sym3d(mat44_to_sym3d(cp.inertia), rec->decorator.scale);
		clamp_inertia_diag(si); cp.inertia = sym3d_to_mat44(si);
		return cp;
	}
	case geom::ShapeKind::Transformed: {
		geom::MassProperties cp = derive_shape_mass_props(shapes, rec->decorator.child, density, depth + 1u);
		if (cp.mass <= 0.0f) return out;
		const math::SimdQuat q = rec->decorator.rotation.normalized_or_identity();
		SymMat3d ri = rotate_sym3d(q, mat44_to_sym3d(cp.inertia));
		clamp_inertia_diag(ri); cp.inertia = sym3d_to_mat44(ri);
		cp.center_of_mass = q.rotate(cp.center_of_mass) + rec->decorator.translation;
		return cp;
	}
	case geom::ShapeKind::OffsetCom: {
		geom::MassProperties cp = derive_shape_mass_props(shapes, rec->decorator.child, density, depth + 1u);
		const math::SimdDVec3 d = math::SimdDVec3::from_vec3f(cp.center_of_mass - rec->decorator.com_offset);
		cp.center_of_mass = d.to_vec3f();
		if (cp.mass > 0.0f) {
			const double m = static_cast<double>(cp.mass);
			const double d2 = d.x() * d.x() + d.y() * d.y() + d.z() * d.z();
			SymMat3d i_new = mat44_to_sym3d(cp.inertia);
			i_new.xx += m * (d2 - d.x() * d.x());
			i_new.yy += m * (d2 - d.y() * d.y());
			i_new.zz += m * (d2 - d.z() * d.z());
			i_new.xy -= m * (d.x() * d.y());
			i_new.xz -= m * (d.x() * d.z());
			i_new.yz -= m * (d.y() * d.z());
			clamp_inertia_diag(i_new);
			cp.inertia = sym3d_to_mat44(i_new);
		}
		return cp;
	}
	case geom::ShapeKind::SphericalTerrain:
	default: return out;
	}
}

[[nodiscard]] matter::BodyCreateDesc make_body_create_desc(const WorldCore &core, const BodyDesc &desc, float *out_i3x3 = nullptr) noexcept {
	matter::BodyCreateDesc out{};
	out.position = to_space_pos(desc.position); out.rotation = to_dquat(desc.rotation);
	out.linear_velocity = to_dvec3(desc.linear_velocity); out.angular_velocity = to_dvec3(desc.angular_velocity);
	if (core.enable_relativity && out.linear_velocity.is_finite()) {
		const double lim = core.speed_of_light * std::sqrt(matter::relativity::kMaxBetaSq);
		if (const double v2 = out.linear_velocity.length_sq(); v2 >= lim * lim) out.linear_velocity *= (lim / std::sqrt(v2));
	}
	out.shape = desc.shape; out.frame = desc.frame; out.material = desc.material;
	out.layer = desc.layer; out.mask = desc.collision_mask;
	out.motion_type = static_cast<matter::MotionType>(static_cast<uint8_t>(desc.motion_type));
	out.quality = static_cast<matter::MotionQuality>(static_cast<uint8_t>(desc.motion_quality));
	out.dof_mask = desc.dof_mask; out.linear_damping = desc.linear_damping; out.angular_damping = desc.angular_damping;
	out.start_active = desc.start_active; out.user_data = desc.user_data;
	out.min_velocity_iters = desc.min_velocity_iters; out.min_position_iters = desc.min_position_iters;
	out.min_substeps = desc.min_substeps;
	out.internal_angular_momentum = to_dvec3(desc.internal_angular_momentum);
	out.initial_surface_temp_k = desc.initial_surface_temp_k;
	out.can_sleep = desc.can_sleep; out.is_sensor = desc.is_sensor;
	out.collision_group = desc.collision_group; out.collision_subgroup = desc.collision_subgroup;
	out.solid_id = desc.solid_id; out.part_tag = desc.part_tag;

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
			float ix = (mp.mass > 1.0e-5f) ? std::max(mp.inertia.c[0].x() * sc, 1.0e-5f) : std::max(sc, 1.0e-5f);
			float iy = (mp.mass > 1.0e-5f) ? std::max(mp.inertia.c[1].y() * sc, 1.0e-5f) : std::max(sc, 1.0e-5f);
			float iz = (mp.mass > 1.0e-5f) ? std::max(mp.inertia.c[2].z() * sc, 1.0e-5f) : std::max(sc, 1.0e-5f);
			if (out_i3x3 != nullptr && mp.mass > 1.0e-5f) {
				const float ixy = 0.5f * (mp.inertia.c[0].y() + mp.inertia.c[1].x()) * sc;
				const float ixz = 0.5f * (mp.inertia.c[0].z() + mp.inertia.c[2].x()) * sc;
				const float iyz = 0.5f * (mp.inertia.c[1].z() + mp.inertia.c[2].y()) * sc;
				if (std::abs(ixy) > 1.0e-6f || std::abs(ixz) > 1.0e-6f || std::abs(iyz) > 1.0e-6f) {
					out_i3x3[0] = ix; out_i3x3[1] = iy; out_i3x3[2] = iz;
					out_i3x3[3] = ixy; out_i3x3[4] = ixz; out_i3x3[5] = iyz;
				}
			}
			if (ix > iy + iz) ix = iy + iz;
			else if (iy > ix + iz) iy = ix + iz;
			else if (iz > ix + iy) iz = ix + iy;
			out.inertia_diag = math::SimdVec3(ix, iy, iz);
		} else {
			out.inertia_diag = to_vec3(desc.inertia_diag);
		}
	} else {
		out.mass = desc.mass; out.inertia_diag = to_vec3(desc.inertia_diag);
	}
	return out;
}

[[nodiscard]] Result<matter::BodyCreateDesc> prepare_body_create_desc(const WorldCore &core, const BodyDesc &desc, float *out_i3x3 = nullptr) noexcept {
	if (static_cast<uint8_t>(desc.motion_type) > static_cast<uint8_t>(MotionType::Dynamic) ||
	    static_cast<uint8_t>(desc.motion_quality) > static_cast<uint8_t>(MotionQuality::LinearCast)) {
		return ErrorCode::InvalidArgument;
	}
	matter::BodyCreateDesc bcd = make_body_create_desc(core, desc, out_i3x3);
	if (desc.frame.is_valid()) {
		auto ws_res = core.frames.world_state(desc.frame);
		if (!ws_res.ok()) return ws_res.error();
		const matter::FrameWorldState &ws = ws_res.value();
		const matter::SpacePos lp = to_space_pos(desc.position);
		const math::SimdDVec3 lv = to_dvec3(desc.linear_velocity);
		const math::SimdDVec3 lw = to_dvec3(desc.angular_velocity);
		math::DQuat lq = math::DQuat::identity();
		if (!is_safe_space_pos(lp) || !is_safe_vec3d(lv) || !is_safe_vec3d(lw) || !try_normalize_dquat(to_dquat(desc.rotation), lq)) {
			return ErrorCode::InvalidArgument;
		}
		const math::SimdDVec3 r_world = ws.orientation.rotate(lp.to_dvec3());
		const math::SimdDVec3 omega_world = ws.orientation.rotate(ws.omega_local);
		bcd.position = ws.origin.translated(r_world);
		bcd.rotation = (ws.orientation * lq).normalized();
		bcd.linear_velocity = ws.vel + math::SimdDVec3::cross(omega_world, r_world) + ws.orientation.rotate(lv);
		bcd.angular_velocity = omega_world + ws.orientation.rotate(lw);
		if (!is_safe_space_pos(bcd.position) || !is_safe_vec3d(bcd.linear_velocity) || !is_safe_vec3d(bcd.angular_velocity)) {
			return ErrorCode::InvalidArgument;
		}
	}
	return bcd;
}

[[nodiscard]] rigid::ConstraintDesc make_constraint_desc(const JointDesc &d, uint32_t slot_a, uint32_t slot_b) noexcept {
	rigid::ConstraintDesc out{};
	out.kind = static_cast<rigid::ConstraintKind>(static_cast<uint8_t>(d.kind));
	out.body_a = slot_a; out.body_b = slot_b;
	out.dof_locked_mask = d.dof_locked_mask; out.enable_limits = d.has_limits;
	out.local_pos_a = to_vec3(d.local_pos_a); out.local_pos_b = to_vec3(d.local_pos_b);
	out.local_axis_a = to_vec3(d.local_axis_a); out.local_axis_b = to_vec3(d.local_axis_b);
	out.local_normal_a = to_vec3(d.local_normal_a); out.local_normal_b = to_vec3(d.local_normal_b);
	out.ref_rel_rot = to_quat(d.ref_rel_rot);
	out.path_p0 = to_vec3(d.path_p0); out.path_p1 = to_vec3(d.path_p1); out.path_is_arc = d.path_is_arc;
	if (d.kind == JointKind::Pulley) {
		if (d.has_fixed_points) {
			out.fixed_point_a = to_space_pos(d.fixed_point_a).to_dvec3().to_vec3f();
			out.fixed_point_b = to_space_pos(d.fixed_point_b).to_dvec3().to_vec3f();
		} else {
			out.fixed_point_a = to_vec3(d.local_pos_a); out.fixed_point_b = to_vec3(d.local_pos_b);
			out.local_pos_a = out.local_pos_b = math::SimdVec3::zero();
		}
	} else {
		out.fixed_point_a = to_vec3(d.local_pos_a); out.fixed_point_b = to_vec3(d.local_pos_b);
	}
	out.min_limit = d.min_limit; out.max_limit = d.max_limit;
	out.twist_min = d.twist_min; out.twist_max = d.twist_max; out.ratio = d.ratio;
	out.spring = rigid::SpringSettings{d.frequency_hz, d.damping_ratio};
	out.motor.mode = static_cast<rigid::MotorMode>(static_cast<uint8_t>(d.motor_mode));
	out.motor.target_velocity = (d.motor_mode == JointMotorMode::Velocity) ? d.motor_target : 0.0f;
	out.motor.target_position = (d.motor_mode == JointMotorMode::Position) ? d.motor_target : 0.0f;
	out.motor.kp = d.motor_kp; out.motor.kd = d.motor_kd; out.motor.max_force_torque = d.motor_max_effort;
	out.secondary_motor.mode = static_cast<rigid::MotorMode>(static_cast<uint8_t>(d.secondary_motor_mode));
	out.secondary_motor.target_velocity = (d.secondary_motor_mode == JointMotorMode::Velocity) ? d.secondary_motor_target : 0.0f;
	out.secondary_motor.target_position = (d.secondary_motor_mode == JointMotorMode::Position) ? d.secondary_motor_target : 0.0f;
	out.secondary_motor.kp = d.secondary_motor_kp; out.secondary_motor.kd = d.secondary_motor_kd;
	out.secondary_motor.max_force_torque = d.secondary_motor_max_effort;
	out.break_force = d.break_force; out.break_torque = d.break_torque;
	out.fatigue_threshold_n = d.fatigue_threshold_n; out.fatigue_decay_rate = d.fatigue_decay_rate;
	out.yield_force_n = d.yield_force_n; out.collide_connected = d.collide_connected;
	if (d.dof_limited_mask != 0u) {
		out.dof_limited_mask = static_cast<uint8_t>(d.dof_limited_mask & 0x3Fu);
		if (out.dof_limited_mask != 0u) out.enable_limits = true;
		for (int i = 0; i < 6; ++i) { out.dof_min[i] = d.dof_min[i]; out.dof_max[i] = d.dof_max[i]; }
	} else if (d.kind == JointKind::SixDof && d.has_limits) {
		out.dof_limited_mask = static_cast<uint8_t>((~d.dof_locked_mask) & 0x3Fu);
		for (int i = 0; i < 6; ++i) { out.dof_min[i] = d.min_limit; out.dof_max[i] = d.max_limit; }
	}
	return out;
}

template <typename Vec, typename Pred>
void swap_remove_if(Vec &vec, Pred &&pred) noexcept {
	for (std::size_t i = vec.size(); i > 0u; ) {
		--i;
		if (pred(vec[i])) {
			const std::size_t last = vec.size() - 1u;
			if (i != last) vec[i] = vec[last];
			vec.pop_back();
		}
	}
}

} // namespace

Result<WorldCore *> create_world_core(const WorldDesc &desc) noexcept {
	if (!is_finite3d(desc.uniform_gravity) || !std::isfinite(desc.speed_of_light) || desc.speed_of_light <= 0.0) {
		return ErrorCode::InvalidArgument;
	}
	WorldCore *core = new (std::nothrow) WorldCore(make_scheduler_config(desc.worker_threads));
	if (core == nullptr) return ErrorCode::OutOfMemory;
	core->power_profile = desc.power_profile; core->enable_metal_gpu = desc.enable_metal_gpu;
	core->gpu_render_active = desc.gpu_render_active;
	core->enable_relativity = desc.enable_relativity; core->speed_of_light = desc.speed_of_light;
	core->gravity.set_uniform_gravity(to_dvec3(desc.uniform_gravity));
	const std::size_t body_cap = std::min<std::size_t>(std::max<uint32_t>(desc.max_bodies, 64u), 65536u);
	const uint32_t contact_cap = std::min<uint32_t>(std::max<uint32_t>(desc.max_contacts, 128u), 131072u);
	if (core->bodies.reserve(body_cap) != ErrorCode::Ok || core->manifold_cache.reserve(contact_cap) != ErrorCode::Ok) {
		destroy_world_core(core);
		return ErrorCode::OutOfMemory;
	}
	core->broadphase.reserve(body_cap); (void)core->scratch_bounds.try_reserve(body_cap);
	if (desc.metallib_path != nullptr && desc.metallib_path[0] != '\0') {
		std::snprintf(core->metallib_path, sizeof(core->metallib_path), "%s", desc.metallib_path);
		core->has_metallib_path = true;
	}
	if (desc.enable_metal_gpu) {
		if (auto rt = gpu::MetalRuntime::create(); rt.ok()) {
			core->metal = rt.value();
			if (core->has_metallib_path) {
				if (file_exists(core->metallib_path)) (void)core->metal->load_library_from_file(core->metallib_path);
			} else if (file_exists("boil.metallib")) {
				(void)core->metal->load_library_from_file("boil.metallib");
			}
		}
	}
	return core;
}

void destroy_world_core(WorldCore *core) noexcept {
	if (core == nullptr) return;
	if (core->metal != nullptr) (void)core->metal->wait_pending_async();
	for (soft::SoftBodySim &sb : core->soft_bodies.dense_span()) sb.detach_metal();
	for (soft::HairSim &hair : core->hairs.dense_span()) hair.detach_metal();
	core->hairs.clear(); core->vehicles.clear(); core->ragdolls.clear();
	core->fem_solids.clear(); core->em.clear(); core->thermal_rad.clear(); core->thermal_stars.clear();
	for (fluid::WaterSolver &ws : core->waters.dense_span()) ws.shutdown();
	core->air.shutdown();
	if (core->metal != nullptr) { gpu::MetalRuntime::destroy(core->metal); core->metal = nullptr; }
	delete core;
}

bool is_body_shape_unbounded(const WorldCore &core, uint32_t slot) noexcept {
	return slot < core.bodies.size() && is_shape_unbounded_impl(core.shapes, core.bodies.shapes()[slot], 0u);
}

void wake_dynamic_in_bounds(WorldCore &core, const spatial::SpaceBounds &bounds, double pad) noexcept {
	if (!bounds.is_valid()) return;
	spatial::SpaceBounds qb = bounds;
	qb.half_extents += math::SimdDVec3::splat((std::isfinite(pad) && pad > 0.0) ? pad : 0.0);
	const spatial::QueryFilter filter{kAllLayersMask, BodyHandle::invalid(), false, true, false};
	core.broadphase.query_aabb(qb, filter, [&](uint32_t slot) noexcept {
		if (slot < core.bodies.size()) (void)core.bodies.activate(core.bodies.handle_at_slot(slot));
	});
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
	const BodyHandle h = core.bodies.handle_at_slot(slot);
	const auto groups = core.bodies.collision_groups();
	const uint32_t grp = (slot < groups.size()) ? groups[slot] : 0u;
	core.broadphase.update_body(slot, compute_body_space_bounds(core, slot),
		mt == static_cast<uint8_t>(matter::MotionType::Static), core.bodies.layers()[slot],
		core.bodies.masks()[slot], mt == static_cast<uint8_t>(matter::MotionType::Kinematic),
		is_body_shape_unbounded(core, slot), h.index, grp, h.generation);
}

void sync_active_body_bounds(WorldCore &core) noexcept {
	const auto active_slots = core.bodies.active_slots();
	if (active_slots.empty()) return;
	const std::size_t n = core.bodies.size(); const uint32_t ac = static_cast<uint32_t>(active_slots.size());
	if (ac >= 512u) {
		const auto pos = core.bodies.positions(); const auto rots = core.bodies.rotations(); const auto shs = core.bodies.shapes();
		struct BoundsCtx { const WorldCore *core; decltype(pos) p; decltype(rots) r; decltype(shs) s; std::size_t n; };
		BoundsCtx bctx{&core, pos, rots, shs, n};
		const auto tier = (core.step_allow_all_cores && core.scheduler.should_use_all_cores(ac, 128u))
			? substrate::JobTier::All : substrate::JobTier::Performance;
		core.broadphase.sync_active_bounds_fused(core.bodies, active_slots,
			[](void *raw, uint32_t s, uint8_t &out_unb) noexcept -> spatial::SpaceBounds {
				const auto *c = static_cast<const BoundsCtx *>(raw);
				const geom::ShapeRecord *r = (s < c->n) ? c->core->shapes.find(c->s[s]) : nullptr;
				out_unb = static_cast<uint8_t>(r && (r->kind == geom::ShapeKind::Plane ||
					((r->kind == geom::ShapeKind::SdfVolume || r->kind == geom::ShapeKind::Compound ||
					  r->kind == geom::ShapeKind::Scaled || r->kind == geom::ShapeKind::Transformed ||
					  r->kind == geom::ShapeKind::OffsetCom) && is_shape_unbounded_impl(c->core->shapes, c->s[s], 0u))));
				return (r && r->kind != geom::ShapeKind::Empty)
					? spatial::SpaceBounds::from_local_bounds(c->p[s], c->r[s], r->local_bounds) : spatial::SpaceBounds::empty();
			}, &bctx, &core.scheduler, tier);
		core.broadphase.optimize(&core.scheduler, tier); return;
	}
	for (const uint32_t s : active_slots) if (s < n) sync_single_body_bounds(core, s);
	core.broadphase.optimize();
}

void sync_all_body_bounds(WorldCore &core) noexcept {
	const std::size_t n = core.bodies.size();
	if (core.scratch_bounds.try_resize(n) != ErrorCode::Ok) return;
	for (std::size_t i = 0u; i < n; ++i) core.scratch_bounds[i] = compute_body_space_bounds(core, static_cast<uint32_t>(i));
	core.broadphase.sync_from_body_store(core.bodies, core.scratch_bounds.span());
	const auto groups = core.bodies.collision_groups();
	for (std::size_t i = 0u; i < n; ++i) {
		const uint32_t s = static_cast<uint32_t>(i); if (!is_body_shape_unbounded(core, s)) continue;
		const uint8_t mt = core.bodies.motion_types()[s]; const BodyHandle h = core.bodies.handle_at_slot(s);
		core.broadphase.update_body(s, core.scratch_bounds[i], mt == static_cast<uint8_t>(matter::MotionType::Static), core.bodies.layers()[s], core.bodies.masks()[s], mt == static_cast<uint8_t>(matter::MotionType::Kinematic), true, h.index, (s < groups.size()) ? groups[s] : 0u, h.generation);
	}
	core.broadphase.optimize();
}

Result<FrameHandle> core_create_frame(WorldCore &core, const FrameDesc &desc) noexcept {
	return core.frames.create_frame(matter::FrameDesc{desc.parent, to_space_pos(desc.local_origin), to_dvec3(desc.local_velocity),
		to_dvec3(desc.local_acceleration), to_dquat(desc.local_orientation), to_dvec3(desc.local_angular_velocity), to_dvec3(desc.local_angular_acceleration)});
}

Result<uint32_t> core_add_gravity_source(WorldCore &core, const GravitySourceDesc &src) noexcept {
	if (src.owner_body.is_valid() && !core.bodies.is_alive(src.owner_body)) return ErrorCode::InvalidHandle;
	return core.gravity.add_source(matter::GravitySource{
		to_space_pos(src.center), src.mu_gm, src.surface_radius, src.softening, src.active,
		src.j2, src.equatorial_radius, to_dvec3(src.spin_axis), src.owner_body});
}

Result<MaterialId> core_register_material(WorldCore &core, const MaterialDesc &desc) noexcept {
	return core.materials.register_material(matter::PhysicsMaterial{
		desc.friction_static, desc.friction_kinetic, desc.restitution, desc.density,
		desc.hardness, desc.compaction, desc.angle_of_repose_rad, desc.drag_coeff,
		desc.friction_rolling, desc.friction_spin});
}

bool core_destroy_shape(WorldCore &core, ShapeHandle shape) noexcept {
	if (!shape.is_valid() || !core.shapes.is_alive(shape) || core.shapes.is_referenced_by_shape(shape)) return false;
	for (const ShapeHandle bs : core.bodies.shapes()) if (shape_references_target(core.shapes, bs, shape)) return false;
	for (const TerrainEntry &te : core.terrains.dense_span())
		if (shape_references_target(core.shapes, te.shape, shape) || shape_references_target(core.shapes, te.sdf_shape, shape)) return false;
	for (const SphericalTerrainEntry &se : core.spherical_terrains.dense_span()) if (shape_references_target(core.shapes, se.shape, shape)) return false;
	return core.shapes.remove(shape);
}

Result<BodyHandle> core_create_body(WorldCore &core, const BodyDesc &desc) noexcept {
	if (desc.shape.is_valid() && !core.shapes.is_alive(desc.shape)) return ErrorCode::InvalidHandle;
	if (desc.frame.is_valid() && !core.frames.is_alive(desc.frame)) return ErrorCode::InvalidHandle;
	if (!core.materials.is_valid(desc.material)) return ErrorCode::InvalidArgument;
	float i3x3[6]{};
	auto bcd_res = prepare_body_create_desc(core, desc, i3x3);
	if (!bcd_res.ok()) return bcd_res.error();
	auto res = core.bodies.create(bcd_res.value());
	if (!res.ok()) return res.error();
	if (i3x3[0] > 0.0f) (void)core.bodies.set_inertia_tensor_3x3(res.value(), i3x3[0], i3x3[1], i3x3[2], i3x3[3], i3x3[4], i3x3[5]);
	if (desc.frame.is_valid() && desc.motion_type != MotionType::Dynamic) {
		math::DQuat lq = math::DQuat::identity();
		(void)try_normalize_dquat(to_dquat(desc.rotation), lq);
		const FrameBodyAttach att{res.value(), desc.frame, to_space_pos(desc.position), lq};
		if (const ErrorCode err = core.frame_attachments.try_push_back(att); err != ErrorCode::Ok) {
			(void)core.bodies.destroy(res.value());
			return err;
		}
	}
	sync_single_body_bounds(core, core.bodies.slot_of(res.value()));
	core.broadphase.optimize();
	return res.value();
}

Result<void> core_create_bodies_batch(WorldCore &core, std::span<const BodyDesc> descs, std::span<BodyHandle> out_handles) noexcept {
	if (out_handles.size() < descs.size()) return ErrorCode::InvalidArgument;
	if (descs.empty()) return Result<void>::success();
	struct I3x3 { float v[6]{}; };
	core::AlignedBuffer<matter::BodyCreateDesc> batch;
	core::AlignedBuffer<I3x3> batch_i3x3;
	if (const ErrorCode err = batch.try_reserve(descs.size()); err != ErrorCode::Ok) return err;
	if (const ErrorCode err = batch_i3x3.try_reserve(descs.size()); err != ErrorCode::Ok) return err;
	for (const BodyDesc &d : descs) {
		if ((d.shape.is_valid() && !core.shapes.is_alive(d.shape)) || (d.frame.is_valid() && !core.frames.is_alive(d.frame))) return ErrorCode::InvalidHandle;
		if (!core.materials.is_valid(d.material)) return ErrorCode::InvalidArgument;
		I3x3 i3{}; auto bcd_res = prepare_body_create_desc(core, d, i3.v);
		if (!bcd_res.ok()) return bcd_res.error();
		(void)batch.try_push_back(bcd_res.value()); (void)batch_i3x3.try_push_back(i3);
	}
	const Result<void> res = core.bodies.create_batch(batch.span(), out_handles);
	if (!res.ok()) return res.error();
	for (std::size_t i = 0u; i < descs.size(); ++i) if (batch_i3x3[i].v[0] > 0.0f) { const auto &t = batch_i3x3[i].v; (void)core.bodies.set_inertia_tensor_3x3(out_handles[i], t[0], t[1], t[2], t[3], t[4], t[5]); }
	const std::size_t orig_attach = core.frame_attachments.size();
	auto rollback = [&]() noexcept {
		while (core.frame_attachments.size() > orig_attach) core.frame_attachments.pop_back();
		for (std::size_t k = descs.size(); k > 0u; --k) {
			(void)core.bodies.destroy(out_handles[k - 1u]);
			out_handles[k - 1u] = BodyHandle::invalid();
		}
		sync_all_body_bounds(core);
	};
	for (std::size_t i = 0u; i < descs.size(); ++i) {
		const BodyDesc &d = descs[i];
		if (!d.frame.is_valid() || d.motion_type == MotionType::Dynamic) continue;
		math::DQuat lq = math::DQuat::identity();
		(void)try_normalize_dquat(to_dquat(d.rotation), lq);
		const FrameBodyAttach att{out_handles[i], d.frame, to_space_pos(d.position), lq};
		if (const ErrorCode err = core.frame_attachments.try_push_back(att); err != ErrorCode::Ok) {
			rollback();
			return err;
		}
	}
	const std::size_t n = core.bodies.size();
	if (core.scratch_bounds.try_resize(n) != ErrorCode::Ok) {
		rollback();
		return ErrorCode::OutOfMemory;
	}
	std::size_t expected_bp = 0u;
	for (std::size_t i = 0u; i < n; ++i) {
		const uint32_t s = static_cast<uint32_t>(i);
		const spatial::SpaceBounds b = compute_body_space_bounds(core, s);
		core.scratch_bounds[i] = b;
		if ((b.is_valid() && b.center.is_finite() && b.half_extents.is_finite()) || is_body_shape_unbounded(core, s)) ++expected_bp;
	}
	core.broadphase.sync_from_body_store(core.bodies, core.scratch_bounds.span());
	const auto groups = core.bodies.collision_groups();
	for (std::size_t i = 0u; i < n; ++i) {
		const uint32_t s = static_cast<uint32_t>(i); if (!is_body_shape_unbounded(core, s)) continue;
		const uint8_t mt = core.bodies.motion_types()[s]; const BodyHandle h = core.bodies.handle_at_slot(s);
		core.broadphase.update_body(s, core.scratch_bounds[i], mt == static_cast<uint8_t>(matter::MotionType::Static), core.bodies.layers()[s], core.bodies.masks()[s], mt == static_cast<uint8_t>(matter::MotionType::Kinematic), true, h.index, (s < groups.size()) ? groups[s] : 0u, h.generation);
	}
	core.broadphase.optimize();
	if (core.broadphase.body_count() < expected_bp) {
		rollback();
		return ErrorCode::OutOfMemory;
	}
	return Result<void>::success();
}

void cleanup_body_universal_domains(WorldCore &core, BodyHandle body) noexcept {
	if (!body.is_valid()) return;
	core.em.remove_body(body); core.thermal_rad.remove_body(body); core.air.remove_body_air_params(body);
	for (fluid::WaterSolver &ws : core.waters.dense_span()) ws.remove_body(body);
	if (!core.gravity.has_owned_sources()) return;
	for (uint32_t i = 0u, sc = core.gravity.source_count(); i < sc; ++i) {
		const Result<matter::GravitySource> sr = core.gravity.source(i);
		if (!sr.ok() || sr.value().owner_body != body) continue;
		matter::GravitySource dead = sr.value(); dead.active = false; dead.owner_body = BodyHandle::invalid();
		(void)core.gravity.set_source(i, dead);
	}
}

bool core_destroy_body(WorldCore &core, BodyHandle handle) noexcept {
	const uint32_t dead_slot = core.bodies.slot_of(handle);
	if (dead_slot == kInvalidIndex) return false;
	for (const TerrainEntry &te : core.terrains.dense_span()) { if (te.body == handle || te.sdf_body == handle) return false; }
	for (const SphericalTerrainEntry &se : core.spherical_terrains.dense_span()) { if (se.body == handle) return false; }
	for (const actors::VehicleController &vc : core.vehicles.dense_span()) { if (vc.chassis() == handle) return false; }
	for (const RagdollEntry &re : core.ragdolls.dense_span()) {
		for (const BodyHandle bh : re.rig.bone_bodies()) { if (bh == handle) return false; }
	}
	flush_deferred_contact_events(core);
	const spatial::SpaceBounds old_bounds = compute_body_space_bounds(core, dead_slot);
	swap_remove_if(core.joint_meta, [&](const JointMeta &jm) noexcept {
		if (jm.body_a != handle && jm.body_b != handle) return false;
		const BodyHandle partner = (jm.body_a == handle) ? jm.body_b : jm.body_a;
		if (partner.is_valid()) (void)core.bodies.activate(partner);
		(void)core.constraints.destroy(jm.handle);
		return true;
	});
	swap_remove_if(core.aero_meta, [&](const AeroSurfaceMeta &am) noexcept {
		if (am.body != handle) return false;
		core.air.deactivate_aero_surface(am.index);
		return true;
	});
	swap_remove_if(core.frame_attachments, [&](const FrameBodyAttach &fa) noexcept { return fa.body == handle; });
	const uint32_t last_slot = static_cast<uint32_t>(core.bodies.size() - 1u);
	if (!core.bodies.destroy(handle)) return false;
	cleanup_body_universal_domains(core, handle);
	core.manifold_cache.invalidate_slot(dead_slot);
	if (dead_slot != last_slot) {
		for (const JointMeta &jm : core.joint_meta.span()) {
			if (rigid::ConstraintEntry *ce = core.constraints.find(jm.handle)) {
				if (ce->desc.body_a == last_slot) ce->desc.body_a = dead_slot;
				if (ce->desc.body_b == last_slot) ce->desc.body_b = dead_slot;
			}
		}
		(void)core.manifold_cache.remap_slot(last_slot, dead_slot);
		core.broadphase.remove_body(dead_slot);
		sync_single_body_bounds(core, dead_slot);
	}
	core.broadphase.remove_body(last_slot);
	core.broadphase.optimize();
	wake_dynamic_in_bounds(core, old_bounds, 0.15);
	return true;
}

Result<void> core_set_body_pose(WorldCore &core, BodyHandle body, const WorldPose &pose, bool activate) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	const matter::SpacePos pos = to_space_pos(pose.position);
	math::DQuat rot = math::DQuat::identity();
	if (!is_safe_space_pos(pos) || !try_normalize_dquat(to_dquat(pose.rotation), rot)) return ErrorCode::InvalidArgument;
	const spatial::SpaceBounds old_bounds = compute_body_space_bounds(core, slot);
	core.bodies.positions()[slot] = pos; core.bodies.rotations()[slot] = rot;
	if (activate) (void)core.bodies.activate(body);
	sync_single_body_bounds(core, slot); core.broadphase.optimize();
	wake_dynamic_in_bounds(core, old_bounds, 0.15);
	wake_dynamic_in_bounds(core, compute_body_space_bounds(core, slot), 0.15);
	return Result<void>::success();
}

Result<void> core_set_body_velocity(WorldCore &core, BodyHandle body, Vec3d linear, Vec3d angular, bool activate) noexcept {
	const math::SimdDVec3 lin_in = to_dvec3(linear), ang_in = to_dvec3(angular);
	if (!is_safe_vec3d(lin_in) || !is_safe_vec3d(ang_in)) return ErrorCode::InvalidArgument;
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	const uint8_t mt = core.bodies.motion_types()[slot];
	if (mt == static_cast<uint8_t>(matter::MotionType::Static)) return ErrorCode::InvalidState;
	const uint8_t dof = core.bodies.dof_masks()[slot];
	math::SimdDVec3 lv((dof & matter::kDofTx) ? linear.x : 0.0, (dof & matter::kDofTy) ? linear.y : 0.0, (dof & matter::kDofTz) ? linear.z : 0.0);
	if (core.enable_relativity) {
		const double lim = core.speed_of_light * std::sqrt(matter::relativity::kMaxBetaSq);
		if (const double v2 = lv.length_sq(); v2 >= lim * lim) lv *= (lim / std::sqrt(v2));
	}
	const math::SimdDVec3 av((dof & matter::kDofRx) ? angular.x : 0.0, (dof & matter::kDofRy) ? angular.y : 0.0, (dof & matter::kDofRz) ? angular.z : 0.0);
	core.bodies.linear_velocities()[slot] = lv;
	core.bodies.angular_velocities()[slot] = av;
	if (activate) (void)core.bodies.activate(body);
	if (mt == static_cast<uint8_t>(matter::MotionType::Kinematic) && (lv.length_sq() > 0.0 || av.length_sq() > 0.0)) {
		wake_dynamic_in_bounds(core, compute_body_space_bounds(core, slot), 0.15);
	}
	return Result<void>::success();
}

Result<ConstraintHandle> core_create_joint(WorldCore &core, const JointDesc &desc) noexcept {
	if (!desc.body_a.is_valid() && !desc.body_b.is_valid()) return ErrorCode::InvalidArgument;
	if (!validate_joint_desc(desc)) return ErrorCode::InvalidArgument;
	const uint32_t sa = desc.body_a.is_valid() ? core.bodies.slot_of(desc.body_a) : kInvalidIndex;
	const uint32_t sb = desc.body_b.is_valid() ? core.bodies.slot_of(desc.body_b) : kInvalidIndex;
	if ((desc.body_a.is_valid() && sa == kInvalidIndex) || (desc.body_b.is_valid() && sb == kInvalidIndex)) return ErrorCode::InvalidHandle;
	if (desc.body_a.is_valid() && desc.body_a == desc.body_b) return ErrorCode::InvalidArgument;
	auto res = core.constraints.create(make_constraint_desc(desc, sa, sb));
	if (!res.ok()) return res.error();
	JointMeta meta{res.value(), desc.body_a, desc.body_b, {}, desc.has_world_anchor, {}, {}, false};
	if (desc.has_world_anchor) {
		meta.world_anchor = to_space_pos(desc.world_anchor);
	} else if ((sa == kInvalidIndex) != (sb == kInvalidIndex) && desc.kind != JointKind::Pulley) {
		const uint32_t vs = (sa != kInvalidIndex) ? sa : sb;
		const math::SimdDVec3 vlp = math::SimdDVec3::from_vec3f(to_vec3((sa != kInvalidIndex) ? desc.local_pos_a : desc.local_pos_b));
		meta.world_anchor = core.bodies.positions()[vs].translated(core.bodies.rotations()[vs].rotate(vlp));
		meta.has_world_anchor = true;
	}
	if (desc.kind == JointKind::Pulley) {
		meta.has_fixed_points = true;
		meta.fixed_point_a = desc.has_fixed_points
			? to_space_pos(desc.fixed_point_a) : matter::SpacePos::from_dvec3(math::SimdDVec3::from_vec3f(to_vec3(desc.local_pos_a)));
		meta.fixed_point_b = desc.has_fixed_points
			? to_space_pos(desc.fixed_point_b) : matter::SpacePos::from_dvec3(math::SimdDVec3::from_vec3f(to_vec3(desc.local_pos_b)));
	}
	if (const ErrorCode err = core.joint_meta.try_push_back(meta); err != ErrorCode::Ok) {
		(void)core.constraints.destroy(res.value());
		return err;
	}
	return res.value();
}

bool core_destroy_joint(WorldCore &core, ConstraintHandle joint) noexcept {
	if (!core.constraints.destroy(joint)) return false;
	swap_remove_if(core.joint_meta, [&](const JointMeta &jm) noexcept {
		if (jm.handle != joint) return false;
		if (jm.body_a.is_valid()) (void)core.bodies.activate(jm.body_a);
		if (jm.body_b.is_valid()) (void)core.bodies.activate(jm.body_b);
		return true;
	});
	return true;
}

} // namespace boil::world

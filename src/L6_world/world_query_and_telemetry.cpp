// Boil Physics Engine — Layer 6 Pairwise Queries, Mass/Bounds & Telemetry Ops
// SPDX-License-Identifier: MIT

#include "L6_world/world_impl.hpp"

#include "L4_spatial/query_engine.hpp"
#include "L6_world/contact_event_lazy.hpp"
#include "L6_world/world_parity_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace boil::world {

namespace {

inline constexpr double kMaxPhysicalMag = 1.0e100;

struct SymMat3d {
	double xx = 0.0, yy = 0.0, zz = 0.0, xy = 0.0, xz = 0.0, yz = 0.0;
};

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
	return SymMat3d{
		cov_y + cov_z, cov_x + cov_z, cov_x + cov_y,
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
	for (int i = 0; i < 3; ++i) {
		for (int k = 0; k < 3; ++k) {
			tmp[i][k] = r[i][0] * a[0][k] + r[i][1] * a[1][k] + r[i][2] * a[2][k];
		}
	}
	auto e = [&](int i, int j) noexcept {
		return tmp[i][0] * r[j][0] + tmp[i][1] * r[j][1] + tmp[i][2] * r[j][2];
	};
	return SymMat3d{e(0, 0), e(1, 1), e(2, 2), e(0, 1), e(0, 2), e(1, 2)};
}

void clamp_inertia_diag(SymMat3d &t) noexcept {
	double ix = std::max(t.xx, 1.0e-5), iy = std::max(t.yy, 1.0e-5), iz = std::max(t.zz, 1.0e-5);
	if (ix > iy + iz) ix = iy + iz;
	else if (iy > ix + iz) iy = ix + iz;
	else if (iz > ix + iy) iz = ix + iy;
	t.xx = ix;
	t.yy = iy;
	t.zz = iz;
}

[[nodiscard]] inline bool is_safe_vec3d(math::SimdDVec3 v) noexcept {
	return v.is_finite() &&
	       std::abs(v.x()) <= kMaxPhysicalMag &&
	       std::abs(v.y()) <= kMaxPhysicalMag &&
	       std::abs(v.z()) <= kMaxPhysicalMag;
}

[[nodiscard]] inline bool is_safe_space_pos(const matter::SpacePos &p) noexcept {
	return p.is_finite() &&
	       std::abs(p.lx) <= kMaxPhysicalMag &&
	       std::abs(p.ly) <= kMaxPhysicalMag &&
	       std::abs(p.lz) <= kMaxPhysicalMag;
}

[[nodiscard]] bool try_normalize_dquat(const math::DQuat &q, math::DQuat &out) noexcept {
	if (!q.is_finite()) return false;
	const double m = std::max(
		std::max(std::abs(q.x()), std::abs(q.y())),
		std::max(std::abs(q.z()), std::abs(q.w())));
	if (!std::isfinite(m) || m <= 1.0e-12) return false;
	const math::DQuat s(q.x() / m, q.y() / m, q.z() / m, q.w() / m);
	const double l2 = s.length_sq();
	if (!std::isfinite(l2) || l2 <= 0.0) return false;
	const double inv = 1.0 / std::sqrt(l2);
	out = math::DQuat(s.x() * inv, s.y() * inv, s.z() * inv, s.w() * inv);
	return out.is_finite();
}

[[nodiscard]] CoreShapeDistanceHit to_distance_report(
	const spatial::ShapeDistanceHit &h, MaterialId fallback_a, MaterialId fallback_b) noexcept {
	CoreShapeDistanceHit out{};
	if (!h.valid) return out;
	out.valid = true;
	out.overlapping = h.overlapping;
	out.signed_distance = h.signed_distance;
	out.point_a = to_world_pos(h.point_a);
	out.point_b = to_world_pos(h.point_b);
	out.normal = to_vec3f(h.normal);
	out.sub_shape_a = h.sub_shape_a;
	out.sub_shape_b = h.sub_shape_b;
	out.material_a = (h.material_a != kInvalidIndex) ? h.material_a : fallback_a;
	out.material_b = (h.material_b != kInvalidIndex) ? h.material_b : fallback_b;
	return out;
}

} // namespace

geom::MassProperties core_derive_shape_mass_props(
	const geom::ShapeStore &shapes, ShapeHandle h, float density, uint32_t depth) noexcept {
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
			const geom::MassProperties cp = core_derive_shape_mass_props(shapes, ch.shape, density, depth + 1u);
			const double vs = static_cast<double>(std::abs(ch.scale.x() * ch.scale.y() * ch.scale.z()));
			if (cp.mass <= 0.0f || vs <= 0.0) continue;
			const double m_c = static_cast<double>(cp.mass) * vs;
			const SymMat3d i_rot = rotate_sym3d(ch.rot, scale_sym3d(mat44_to_sym3d(cp.inertia), ch.scale));
			const math::SimdDVec3 p = math::SimdDVec3::from_vec3f(ch.pos + ch.rot.rotate(ch.scale * cp.center_of_mass));
			const double p2 = p.x() * p.x() + p.y() * p.y() + p.z() * p.z();
			tm += m_c;
			tv += static_cast<double>(cp.volume) * vs;
			com_sum += p * m_c;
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
			SymMat3d i_com{
				i_orig.xx - tm * (c2 - c.x() * c.x()),
				i_orig.yy - tm * (c2 - c.y() * c.y()),
				i_orig.zz - tm * (c2 - c.z() * c.z()),
				i_orig.xy + tm * (c.x() * c.y()),
				i_orig.xz + tm * (c.x() * c.z()),
				i_orig.yz + tm * (c.y() * c.z())};
			clamp_inertia_diag(i_com);
			out.mass = static_cast<float>(tm);
			out.volume = static_cast<float>(tv);
			out.center_of_mass = c.to_vec3f();
			out.inertia = sym3d_to_mat44(i_com);
		}
		return out;
	}
	case geom::ShapeKind::Scaled: {
		geom::MassProperties cp = core_derive_shape_mass_props(shapes, rec->decorator.child, density, depth + 1u);
		const math::SimdVec3 s = rec->decorator.scale.abs();
		const float vs = s.x() * s.y() * s.z();
		if (cp.mass <= 0.0f || vs <= 0.0f) return out;
		cp.mass *= vs;
		cp.volume *= vs;
		cp.center_of_mass = rec->decorator.scale * cp.center_of_mass;
		SymMat3d si = scale_sym3d(mat44_to_sym3d(cp.inertia), rec->decorator.scale);
		clamp_inertia_diag(si);
		cp.inertia = sym3d_to_mat44(si);
		return cp;
	}
	case geom::ShapeKind::Transformed: {
		geom::MassProperties cp = core_derive_shape_mass_props(shapes, rec->decorator.child, density, depth + 1u);
		if (cp.mass <= 0.0f) return out;
		const math::SimdQuat q = rec->decorator.rotation.normalized_or_identity();
		SymMat3d ri = rotate_sym3d(q, mat44_to_sym3d(cp.inertia));
		clamp_inertia_diag(ri);
		cp.inertia = sym3d_to_mat44(ri);
		cp.center_of_mass = q.rotate(cp.center_of_mass) + rec->decorator.translation;
		return cp;
	}
	case geom::ShapeKind::OffsetCom: {
		geom::MassProperties cp = core_derive_shape_mass_props(shapes, rec->decorator.child, density, depth + 1u);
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
	default:
		return out;
	}
}

Result<CoreShapeDistanceHit> core_query_shapes_distance(
	const WorldCore &core, ShapeHandle shape_a, const WorldPose &pose_a,
	ShapeHandle shape_b, const WorldPose &pose_b, double max_distance) noexcept {
	if (!core.shapes.is_alive(shape_a) || !core.shapes.is_alive(shape_b)) {
		return ErrorCode::InvalidHandle;
	}
	const matter::SpacePos pos_a = to_space_pos(pose_a.position);
	const matter::SpacePos pos_b = to_space_pos(pose_b.position);
	math::DQuat rot_a = math::DQuat::identity();
	math::DQuat rot_b = math::DQuat::identity();
	if (!is_safe_space_pos(pos_a) || !is_safe_space_pos(pos_b) ||
	    !try_normalize_dquat(to_dquat(pose_a.rotation), rot_a) ||
	    !try_normalize_dquat(to_dquat(pose_b.rotation), rot_b) ||
	    !std::isfinite(max_distance) || max_distance < 0.0) {
		return ErrorCode::InvalidArgument;
	}
	const spatial::ShapeDistanceHit hit = spatial::QueryEngine::shapes_distance(
		shape_a, pos_a, rot_a, shape_b, pos_b, rot_b, max_distance, core.shapes);
	return to_distance_report(hit, kDefaultMaterialId, kDefaultMaterialId);
}

Result<CoreShapeDistanceHit> core_query_bodies_distance(
	const WorldCore &core, BodyHandle body_a, BodyHandle body_b, double max_distance) noexcept {
	const uint32_t slot_a = core.bodies.slot_of(body_a);
	const uint32_t slot_b = core.bodies.slot_of(body_b);
	if (slot_a == kInvalidIndex || slot_b == kInvalidIndex) {
		return ErrorCode::InvalidHandle;
	}
	if (!std::isfinite(max_distance) || max_distance < 0.0) {
		return ErrorCode::InvalidArgument;
	}
	const auto shapes = core.bodies.shapes();
	const auto positions = core.bodies.positions();
	const auto rotations = core.bodies.rotations();
	const auto materials = core.bodies.materials();
	const spatial::ShapeDistanceHit hit = spatial::QueryEngine::shapes_distance(
		shapes[slot_a], positions[slot_a], rotations[slot_a],
		shapes[slot_b], positions[slot_b], rotations[slot_b],
		max_distance, core.shapes);
	return to_distance_report(hit, materials[slot_a], materials[slot_b]);
}

Result<RayHitReport> core_query_shape_ray(
	const WorldCore &core, ShapeHandle shape, const WorldPose &pose, const WorldPos &origin,
	Vec3d direction, double max_distance, bool cull_backfaces) noexcept {
	if (!core.shapes.is_alive(shape)) {
		return ErrorCode::InvalidHandle;
	}
	const matter::SpacePos pos = to_space_pos(pose.position);
	const matter::SpacePos orig = to_space_pos(origin);
	const math::SimdDVec3 dir = to_dvec3(direction);
	math::DQuat rot = math::DQuat::identity();
	if (!is_safe_space_pos(pos) || !is_safe_space_pos(orig) ||
	    !try_normalize_dquat(to_dquat(pose.rotation), rot) ||
	    !is_safe_vec3d(dir) || dir.length_sq() <= 1.0e-24 ||
	    !std::isfinite(max_distance) || max_distance < 0.0) {
		return ErrorCode::InvalidArgument;
	}
	const spatial::SpaceRay ray{orig, dir.normalized(), max_distance};
	const spatial::SpaceRayHit hit = spatial::QueryEngine::shape_ray_cast(
		shape, pos, rot, ray, cull_backfaces, core.shapes);
	if (!hit.hit) return RayHitReport{};
	return RayHitReport{
		true, hit.t, BodyHandle::invalid(), hit.sub_shape,
		(hit.material_id != kInvalidIndex) ? hit.material_id : kDefaultMaterialId,
		to_world_pos(hit.point), to_vec3f(hit.normal)};
}

RayHitReport core_ray_cast_ex(
	const WorldCore &core, const WorldPos &origin, Vec3d direction, double max_distance,
	const QueryFilterDesc &filter, bool cull_backfaces) noexcept {
	RayHitReport out{};
	const matter::SpacePos orig = to_space_pos(origin);
	const math::SimdDVec3 dir = to_dvec3(direction);
	if (!is_safe_space_pos(orig) || !is_safe_vec3d(dir) ||
	    !std::isfinite(max_distance) || max_distance < 0.0 || dir.length_sq() <= 1.0e-24) {
		return out;
	}
	const spatial::SpaceRay ray{orig, dir.normalized(), max_distance};
	spatial::QueryFilter qf = to_query_filter(filter);
	qf.cull_backfaces = cull_backfaces;
	const auto sensors = core.bodies.is_sensor_flags();
	core::AlignedBuffer<uint32_t> cands;
	core.broadphase.query_ray(ray, qf, [&](uint32_t slot) noexcept {
		if (!filter.include_sensors && slot < sensors.size() && sensors[slot] != 0u) return;
		(void)cands.try_push_back(slot);
	});
	if (cands.empty()) return out;
	const spatial::SpaceRayHit hit = spatial::QueryEngine::ray_cast_closest(
		ray, qf, core.bodies, core.shapes, cands.span());
	if (!hit.hit) return out;
	return RayHitReport{
		true, hit.t, hit.body, hit.sub_shape, hit.material_id,
		to_world_pos(hit.point), to_vec3f(hit.normal)};
}

uint32_t core_ray_cast_all_ex(
	const WorldCore &core, const WorldPos &origin, Vec3d direction, double max_distance,
	const QueryFilterDesc &filter, bool cull_backfaces, std::span<RayHitReport> out_hits) noexcept {
	const matter::SpacePos orig = to_space_pos(origin);
	const math::SimdDVec3 dir = to_dvec3(direction);
	if (!is_safe_space_pos(orig) || !is_safe_vec3d(dir) ||
	    !std::isfinite(max_distance) || max_distance < 0.0 || dir.length_sq() <= 1.0e-24) {
		return 0u;
	}
	const spatial::SpaceRay ray{orig, dir.normalized(), max_distance};
	spatial::QueryFilter qf = to_query_filter(filter);
	qf.cull_backfaces = cull_backfaces;
	const auto sensors = core.bodies.is_sensor_flags();
	core::AlignedBuffer<uint32_t> cands;
	core.broadphase.query_ray(ray, qf, [&](uint32_t slot) noexcept {
		if (!filter.include_sensors && slot < sensors.size() && sensors[slot] != 0u) return;
		(void)cands.try_push_back(slot);
	});
	if (cands.empty()) return 0u;
	core::AlignedBuffer<spatial::SpaceRayHit> hits;
	spatial::QueryEngine::ray_cast_all(ray, qf, core.bodies, core.shapes, cands.span(), hits);
	if (out_hits.empty()) return static_cast<uint32_t>(hits.size());
	const uint32_t n = static_cast<uint32_t>(std::min(hits.size(), out_hits.size()));
	for (uint32_t i = 0u; i < n; ++i) {
		const spatial::SpaceRayHit &h = hits[i];
		out_hits[i] = RayHitReport{
			true, h.t, h.body, h.sub_shape, h.material_id,
			to_world_pos(h.point), to_vec3f(h.normal)};
	}
	return n;
}

Result<CoreBodyMassProps> core_get_body_mass_props(const WorldCore &core, BodyHandle body) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	CoreBodyMassProps out{};
	const double inv_m = core.bodies.inv_masses()[slot];
	if (inv_m <= 0.0) {
		return out;
	}
	out.inv_mass = inv_m;
	out.mass = 1.0 / inv_m;
	const math::SimdVec3 inv_i = core.bodies.inv_inertia_diags()[slot];
	const double ix = (inv_i.x() > 0.0f) ? (1.0 / static_cast<double>(inv_i.x())) : 0.0;
	const double iy = (inv_i.y() > 0.0f) ? (1.0 / static_cast<double>(inv_i.y())) : 0.0;
	const double iz = (inv_i.z() > 0.0f) ? (1.0 / static_cast<double>(inv_i.z())) : 0.0;
	out.inertia_diag = Vec3f{static_cast<float>(ix), static_cast<float>(iy), static_cast<float>(iz)};
	const math::SimdQuat i_rot = core.bodies.inertia_rots()[slot];
	out.inertia_rot = Quatf{i_rot.x(), i_rot.y(), i_rot.z(), i_rot.w()};
	const math::DQuat r_eff = (core.bodies.rotations()[slot] * math::DQuat::from_quat_f32(i_rot)).normalized();
	const math::SimdDVec3 rx = r_eff.rotate(math::SimdDVec3::unit_x());
	const math::SimdDVec3 ry = r_eff.rotate(math::SimdDVec3::unit_y());
	const math::SimdDVec3 rz = r_eff.rotate(math::SimdDVec3::unit_z());
	out.world_inertia_sym6[0] = static_cast<float>(ix * rx.x() * rx.x() + iy * ry.x() * ry.x() + iz * rz.x() * rz.x());
	out.world_inertia_sym6[1] = static_cast<float>(ix * rx.y() * rx.y() + iy * ry.y() * ry.y() + iz * rz.y() * rz.y());
	out.world_inertia_sym6[2] = static_cast<float>(ix * rx.z() * rx.z() + iy * ry.z() * ry.z() + iz * rz.z() * rz.z());
	out.world_inertia_sym6[3] = static_cast<float>(ix * rx.x() * rx.y() + iy * ry.x() * ry.y() + iz * rz.x() * rz.y());
	out.world_inertia_sym6[4] = static_cast<float>(ix * rx.x() * rx.z() + iy * ry.x() * ry.z() + iz * rz.x() * rz.z());
	out.world_inertia_sym6[5] = static_cast<float>(ix * rx.y() * rx.z() + iy * ry.y() * ry.z() + iz * rz.y() * rz.z());
	return out;
}

Result<CoreWorldBounds> core_get_body_bounds(const WorldCore &core, BodyHandle body) noexcept {
	const uint32_t slot = core.bodies.slot_of(body);
	if (slot == kInvalidIndex) return ErrorCode::InvalidHandle;
	const spatial::SpaceBounds sb = compute_body_space_bounds(core, slot);
	if (!sb.is_valid()) return CoreWorldBounds{};
	return CoreWorldBounds{
		to_world_pos(sb.center.translated(-sb.half_extents)),
		to_world_pos(sb.center.translated(sb.half_extents)),
		true};
}

Result<CoreShapeMassProps> core_compute_shape_mass_props(
	const WorldCore &core, ShapeHandle shape, float density_kg_m3) noexcept {
	if (!core.shapes.is_alive(shape)) return ErrorCode::InvalidHandle;
	if (!std::isfinite(density_kg_m3) || density_kg_m3 <= 0.0f) return ErrorCode::InvalidArgument;
	const geom::MassProperties mp = core_derive_shape_mass_props(core.shapes, shape, density_kg_m3, 0u);
	CoreShapeMassProps out{};
	out.mass = mp.mass;
	out.center_of_mass = to_vec3f(mp.center_of_mass);
	const SymMat3d s = mat44_to_sym3d(mp.inertia);
	out.inertia_sym6[0] = static_cast<float>(s.xx);
	out.inertia_sym6[1] = static_cast<float>(s.yy);
	out.inertia_sym6[2] = static_cast<float>(s.zz);
	out.inertia_sym6[3] = static_cast<float>(s.xy);
	out.inertia_sym6[4] = static_cast<float>(s.xz);
	out.inertia_sym6[5] = static_cast<float>(s.yz);
	return out;
}

uint32_t core_drain_contact_events_ex(WorldCore &core, std::span<CoreContactEventEx> out_events) noexcept {
	flush_deferred_contact_events(core);
	const std::size_t total = core.contact_events.size();
	if (out_events.empty()) return static_cast<uint32_t>(total);
	if (total == 0u) return 0u;
	const std::size_t count = std::min(total, out_events.size());
	for (std::size_t i = 0u; i < count; ++i) {
		const matter::ContactEvent &ev = core.contact_events[i];
		out_events[i] = CoreContactEventEx{
			ContactEventReport{
				ev.body_a, ev.body_b, ev.sub_shape_a, ev.sub_shape_b,
				ev.material_a, ev.material_b, to_world_pos(ev.world_point), to_vec3f(ev.world_normal),
				ev.normal_impulse, ev.tangent_impulse, ev.dissipated_energy_j,
				ev.penetration_depth, ev.closing_speed, ev.is_sensor, ev.is_new},
			to_vec3f(ev.impulse_vec),
			ev.post_closing_speed};
	}
	const std::size_t rem = total - count;
	if (rem == 0u) {
		core.contact_events.clear();
	} else {
		std::memmove(
			core.contact_events.data(),
			core.contact_events.data() + count,
			rem * sizeof(matter::ContactEvent));
		(void)core.contact_events.try_resize(rem);
	}
	return static_cast<uint32_t>(count);
}

Result<CoreJointDofMotorTelemetry> core_get_joint_dof_motor_telemetry(
	const WorldCore &core, ConstraintHandle joint) noexcept {
	const rigid::DofMotorTelemetry *t = core.constraints.dof_motor_telemetry(joint);
	if (t == nullptr) return ErrorCode::InvalidHandle;
	CoreJointDofMotorTelemetry out{};
	for (uint32_t k = 0u; k < 6u; ++k) {
		out.impulse[k] = t->impulse[k];
		out.work_joules[k] = t->work_joules[k];
		out.positive_work_joules[k] = t->positive_work_joules[k];
		out.impulse_sq_over_dt[k] = t->impulse_sq_over_dt[k];
	}
	out.solved = t->solved;
	return out;
}

Result<void> core_update_planetary_atmosphere(
	WorldCore &core, const WorldPos &planet_center, double planet_radius, double sea_level_density,
	double scale_height, double vacuum_cutoff_m, Vec3d planet_velocity, Vec3d planet_angular_velocity) noexcept {
	if (!core.has_atmosphere) return ErrorCode::InvalidState;
	return core.air.update_planetary(
		to_space_pos(planet_center), planet_radius, sea_level_density,
		scale_height, vacuum_cutoff_m, to_dvec3(planet_velocity), to_dvec3(planet_angular_velocity));
}

Result<void> core_bind_atmosphere_frame(WorldCore &core, FrameHandle frame) noexcept {
	if (!core.has_atmosphere) return ErrorCode::InvalidState;
	if (!frame.is_valid()) {
		core.air.bind_frame(FrameHandle::invalid());
		return Result<void>::success();
	}
	if (!core.frames.is_alive(frame)) return ErrorCode::InvalidHandle;
	if (const auto ws = core.frames.world_state(frame); ws.ok()) {
		core.air.update_planet_kinematics(
			ws.value().origin, ws.value().vel, ws.value().orientation.rotate(ws.value().omega_local));
	}
	core.air.bind_frame(frame);
	return Result<void>::success();
}

Result<void> core_transform_soft_body(
	WorldCore &core, SoftBodyHandle sb, const WorldPos &old_pivot, const WorldPos &new_pivot,
	Quatd turn_quat, Vec3d old_vel, Vec3d new_vel, Vec3d spin_delta) noexcept {
	wait_if_pending_async_only(core);
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	return sim->transform_rigid(
		to_space_pos(old_pivot), to_space_pos(new_pivot), to_dquat(turn_quat),
		to_dvec3(old_vel), to_dvec3(new_vel), to_dvec3(spin_delta));
}

Result<void> core_set_soft_body_vertices(
	WorldCore &core, SoftBodyHandle sb, const WorldPos &new_origin,
	std::span<const Vec3f> local_pos) noexcept {
	wait_if_pending_async_only(core);
	soft::SoftBodySim *sim = core.soft_bodies.find(sb);
	if (sim == nullptr) return ErrorCode::InvalidHandle;
	if (local_pos.size() != static_cast<std::size_t>(sim->vertex_count())) return ErrorCode::InvalidArgument;
	const matter::SpacePos origin = to_space_pos(new_origin);
	if (!origin.is_finite()) return ErrorCode::InvalidArgument;
	core::AlignedBuffer<math::SimdVec3, BOIL_SIMD_ALIGN> verts;
	if (const ErrorCode err = verts.try_reserve(local_pos.size()); err != ErrorCode::Ok) return err;
	for (const Vec3f &v : local_pos) {
		if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) return ErrorCode::InvalidArgument;
		(void)verts.try_push_back(to_vec3(v));
	}
	return sim->set_vertices_state(origin, verts.span());
}

} // namespace boil::world

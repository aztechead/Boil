// Boil Physics Engine — Layer 7 Stable C11 ABI v2 PR11 Extensions
// SPDX-License-Identifier: MIT

#include "boil_c_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

using namespace boil::c_api;

namespace {

constexpr uint32_t kMaxCompoundChildren = 1u << 16u;
constexpr size_t kMaxMeshVerts = 1u << 24u;
constexpr size_t kMaxMeshIndices = 1u << 25u;
constexpr uint32_t kMaxSoftVerts = 1u << 22u;
constexpr uint32_t kMaxSoftEdges = 1u << 23u;
constexpr uint32_t kMaxSoftTris = 1u << 23u;

constexpr bool valid_world(const BoilWorld *world) noexcept {
	return world && world->world;
}

} // namespace

extern "C" {

BOIL_C_API BoilStatus boil_character_set_pose(
	BoilWorld *world, BoilHandle ch, BoilWorldPos position, BoilVec3d velocity) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_character_pose(
		from_c_handle<boil::CharacterTag>(ch), from_c_pos(position), from_c_vec3d(velocity)));
}

BOIL_C_API BoilStatus boil_character_set_frame_ex(
	BoilWorld *world, BoilHandle ch, const BoilCharacterFrameDesc *frame, bool preserve_world_pose) {
	if (!valid_world(world) || !frame) return BOIL_ERR_INVALID_ARGUMENT;
	const boil::CharacterFrameDesc desc{
		from_c_handle<boil::BodyTag>(frame->ref_body),
		from_c_vec3f(frame->local_pos),
		from_c_quatf(frame->local_rot),
		from_c_vec3f(frame->local_vel),
		frame->attached,
		frame->seated,
		frame->zero_g,
	};
	return to_status(world->world->set_character_frame_ex(
		from_c_handle<boil::CharacterTag>(ch), desc, preserve_world_pose));
}

BOIL_C_API BoilStatus boil_character_get_frame(
	const BoilWorld *world, BoilHandle ch, BoilCharacterFrameDesc *out_frame) {
	if (out_frame) {
		*out_frame = BoilCharacterFrameDesc{};
		out_frame->ref_body = invalid_c_handle();
		out_frame->local_rot = BoilQuatf{0.0f, 0.0f, 0.0f, 1.0f};
	}
	if (!valid_world(world) || !out_frame) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_character_frame(from_c_handle<boil::CharacterTag>(ch));
	if (!res.ok()) return to_status(res.error());
	const boil::CharacterFrameDesc &f = res.value();
	*out_frame = BoilCharacterFrameDesc{
		to_c_handle(f.ref_body),
		to_c_vec3f(f.local_pos),
		to_c_quatf(f.local_rot),
		to_c_vec3f(f.local_vel),
		f.attached,
		f.seated,
		f.zero_g,
	};
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_shape_create_compound_ex(
	BoilWorld *world, const BoilCompoundChildExDesc *children, uint32_t child_count, BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!valid_world(world) || !children || child_count == 0u ||
	    child_count > kMaxCompoundChildren || !out_shape) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	TempBuffer<boil::CompoundChildExDesc, 32u> buf;
	if (!buf.init(child_count)) return BOIL_ERR_OUT_OF_MEMORY;
	for (uint32_t i = 0u; i < child_count; ++i) {
		const BoilCompoundChildExDesc &src = children[i];
		buf.data()[i] = boil::CompoundChildExDesc{
			from_c_handle<boil::ShapeTag>(src.shape),
			from_c_vec3f(src.local_pos),
			from_c_quatf(src.local_rot),
			from_c_vec3f(src.local_scale),
			src.material_id,
			src.part_tag,
		};
	}
	return finish_handle(world->world->create_compound_shape_ex(buf.span()), out_shape);
}

BOIL_C_API BoilStatus boil_shape_decode_sub_shape(
	const BoilWorld *world, BoilHandle shape, uint64_t sub_shape_id,
	uint32_t *out_child_index, uint32_t *out_part_tag, uint32_t *out_material_id) {
	if (out_child_index) *out_child_index = boil::kInvalidIndex;
	if (out_part_tag) *out_part_tag = 0u;
	if (out_material_id) *out_material_id = boil::kInvalidIndex;
	if (!valid_world(world) || !out_child_index || !out_part_tag || !out_material_id) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const auto res = world->world->decode_shape_sub_shape(
		from_c_handle<boil::ShapeTag>(shape), sub_shape_id);
	if (!res.ok()) return to_status(res.error());
	const boil::SubShapeDecodeReport &r = res.value();
	*out_child_index = r.child_index;
	*out_part_tag = r.part_tag;
	*out_material_id = r.material_id;
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_shape_create_mesh_ex(
	BoilWorld *world, const BoilVec3f *vertices, size_t vertex_count,
	const uint32_t *indices, size_t index_count, const uint32_t *triangle_materials,
	BoilHandle *out_shape) {
	if (out_shape) *out_shape = invalid_c_handle();
	if (!valid_world(world) || !vertices || !indices || !out_shape ||
	    vertex_count == 0u || index_count < 3u ||
	    vertex_count > kMaxMeshVerts || index_count > kMaxMeshIndices || (index_count % 3u) != 0u) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const auto *cpp_verts = reinterpret_cast<const boil::Vec3f *>(vertices);
	const std::span<const boil::MaterialId> tri_mats = (triangle_materials != nullptr)
		? std::span<const boil::MaterialId>(triangle_materials, index_count / 3u)
		: std::span<const boil::MaterialId>{};
	return finish_handle(
		world->world->create_triangle_mesh_shape_ex(
			std::span<const boil::Vec3f>(cpp_verts, vertex_count),
			std::span<const uint32_t>(indices, index_count),
			tri_mats),
		out_shape);
}

BOIL_C_API BoilStatus boil_joint_rebind_ex(
	BoilWorld *world, BoilHandle joint,
	BoilHandle new_a, BoilVec3f new_local_pos_a, BoilVec3f new_local_axis_a, BoilVec3f new_local_normal_a,
	BoilHandle new_b, BoilVec3f new_local_pos_b, BoilVec3f new_local_axis_b, BoilVec3f new_local_normal_b,
	BoilQuatf new_ref_rel_rot, bool preserve_warm_start) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->rebind_joint_ex(
		from_c_handle<boil::ConstraintTag>(joint),
		from_c_handle<boil::BodyTag>(new_a), from_c_vec3f(new_local_pos_a),
		from_c_vec3f(new_local_axis_a), from_c_vec3f(new_local_normal_a),
		from_c_handle<boil::BodyTag>(new_b), from_c_vec3f(new_local_pos_b),
		from_c_vec3f(new_local_axis_b), from_c_vec3f(new_local_normal_b),
		from_c_quatf(new_ref_rel_rot), preserve_warm_start));
}

BOIL_C_API BoilStatus boil_soft_create_mesh(
	BoilWorld *world, BoilWorldPos origin, const BoilVec3f *vertices, const float *inv_masses,
	uint32_t vertex_count, const uint32_t *edge_indices, const float *edge_compliances, uint32_t edge_count,
	const uint32_t *tri_indices, uint32_t tri_count, BoilHandle *out_sb) {
	if (out_sb) *out_sb = invalid_c_handle();
	if (!valid_world(world) || !out_sb || !vertices || !inv_masses ||
	    vertex_count < 2u || vertex_count > kMaxSoftVerts ||
	    edge_count > kMaxSoftEdges || tri_count > kMaxSoftTris ||
	    (edge_count > 0u && !edge_indices) || (tri_count > 0u && !tri_indices)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const auto *cpp_verts = reinterpret_cast<const boil::Vec3f *>(vertices);
	const std::span<const uint32_t> edges = (edge_count > 0u)
		? std::span<const uint32_t>(edge_indices, static_cast<size_t>(edge_count) * 2u)
		: std::span<const uint32_t>{};
	const std::span<const float> compliances = (edge_count > 0u && edge_compliances != nullptr)
		? std::span<const float>(edge_compliances, edge_count)
		: std::span<const float>{};
	const std::span<const uint32_t> tris = (tri_count > 0u)
		? std::span<const uint32_t>(tri_indices, static_cast<size_t>(tri_count) * 3u)
		: std::span<const uint32_t>{};
	return finish_handle(
		world->world->create_soft_mesh(
			from_c_pos(origin),
			std::span<const boil::Vec3f>(cpp_verts, vertex_count),
			std::span<const float>(inv_masses, vertex_count),
			edges, compliances, tris),
		out_sb);
}

BOIL_C_API BoilStatus boil_soft_clear_ignored_bodies(BoilWorld *world, BoilHandle sb) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->clear_soft_body_ignored_bodies(from_c_handle<boil::SoftBodyTag>(sb)));
}

BOIL_C_API BoilStatus boil_soft_set_vertex_inv_mass(
	BoilWorld *world, BoilHandle sb, uint32_t vertex, float inv_mass) {
	if (!valid_world(world)) return BOIL_ERR_INVALID_ARGUMENT;
	return to_status(world->world->set_soft_body_vertex_inv_mass(
		from_c_handle<boil::SoftBodyTag>(sb), vertex, inv_mass));
}

BOIL_C_API BoilStatus boil_soft_get_velocities(
	const BoilWorld *world, BoilHandle sb, BoilVec3f *out_vel, uint32_t max_verts, uint32_t *out_count) {
	if (out_count) *out_count = 0u;
	if (!valid_world(world) || !out_count || (!out_vel && max_verts > 0u)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const std::span<boil::Vec3f> dst = (out_vel && max_verts > 0u)
		? std::span<boil::Vec3f>(reinterpret_cast<boil::Vec3f *>(out_vel), max_verts)
		: std::span<boil::Vec3f>{};
	const auto res = world->world->get_soft_body_velocities(from_c_handle<boil::SoftBodyTag>(sb), dst);
	if (!res.ok()) return to_status(res.error());
	*out_count = res.value();
	return BOIL_OK;
}

BOIL_C_API BoilStatus boil_soft_set_velocities(
	BoilWorld *world, BoilHandle sb, const BoilVec3f *in_vel, uint32_t count) {
	if (!valid_world(world) || !in_vel || count == 0u || count > kMaxSoftVerts) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const auto *cpp_vels = reinterpret_cast<const boil::Vec3f *>(in_vel);
	return to_status(world->world->set_soft_body_velocities(
		from_c_handle<boil::SoftBodyTag>(sb),
		std::span<const boil::Vec3f>(cpp_vels, count)));
}

BOIL_C_API BoilStatus boil_soft_create_mesh_ex(
	BoilWorld *world, BoilWorldPos origin, const BoilVec3f *vertices, const float *inv_masses,
	uint32_t vertex_count, const uint32_t *edge_indices, const float *edge_compliances,
	const uint8_t *edge_tension_only, uint32_t edge_count, const uint32_t *tri_indices,
	uint32_t tri_count, const BoilSoftMeshDesc *desc, BoilHandle *out_sb) {
	if (out_sb) *out_sb = invalid_c_handle();
	if (!valid_world(world) || !out_sb || !vertices || !inv_masses ||
	    vertex_count < 2u || vertex_count > kMaxSoftVerts ||
	    edge_count > kMaxSoftEdges || tri_count > kMaxSoftTris ||
	    (edge_count > 0u && !edge_indices) || (tri_count > 0u && !tri_indices)) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	boil::SoftMeshDesc cpp_desc{};
	if (desc != nullptr) {
		cpp_desc.bend_compliance = desc->bend_compliance;
		cpp_desc.drag_coeff = desc->drag_coeff;
		cpp_desc.linear_damping = desc->linear_damping;
		cpp_desc.substeps = desc->substeps;
		cpp_desc.iterations = desc->iterations;
		cpp_desc.default_tension_only = desc->default_tension_only;
	}
	const auto *cpp_verts = reinterpret_cast<const boil::Vec3f *>(vertices);
	const std::span<const uint32_t> edges = (edge_count > 0u)
		? std::span<const uint32_t>(edge_indices, static_cast<size_t>(edge_count) * 2u)
		: std::span<const uint32_t>{};
	const std::span<const float> compliances = (edge_count > 0u && edge_compliances != nullptr)
		? std::span<const float>(edge_compliances, edge_count)
		: std::span<const float>{};
	const std::span<const uint8_t> tension_flags = (edge_count > 0u && edge_tension_only != nullptr)
		? std::span<const uint8_t>(edge_tension_only, edge_count)
		: std::span<const uint8_t>{};
	const std::span<const uint32_t> tris = (tri_count > 0u)
		? std::span<const uint32_t>(tri_indices, static_cast<size_t>(tri_count) * 3u)
		: std::span<const uint32_t>{};
	return finish_handle(
		world->world->create_soft_mesh_ex(
			from_c_pos(origin),
			std::span<const boil::Vec3f>(cpp_verts, vertex_count),
			std::span<const float>(inv_masses, vertex_count),
			edges, compliances, tension_flags, tris, cpp_desc),
		out_sb);
}

BOIL_C_API BoilStatus boil_soft_set_edge_rest_lengths(
	BoilWorld *world, BoilHandle sb, const uint32_t *edge_indices, const float *rest_lengths, uint32_t count) {
	if (!valid_world(world) || !rest_lengths || count == 0u || count > kMaxSoftEdges) {
		return BOIL_ERR_INVALID_ARGUMENT;
	}
	const std::span<const uint32_t> indices = (edge_indices != nullptr)
		? std::span<const uint32_t>(edge_indices, count)
		: std::span<const uint32_t>{};
	return to_status(world->world->set_soft_body_edge_rest_lengths(
		from_c_handle<boil::SoftBodyTag>(sb),
		indices,
		std::span<const float>(rest_lengths, count)));
}

BOIL_C_API BoilStatus boil_soft_get_pin_reaction(
	const BoilWorld *world, BoilHandle sb, BoilHandle body_filter, BoilSoftPinReaction *out_reaction) {
	if (out_reaction) *out_reaction = BoilSoftPinReaction{};
	if (!valid_world(world) || !out_reaction) return BOIL_ERR_INVALID_ARGUMENT;
	const auto res = world->world->get_soft_body_pin_reaction(
		from_c_handle<boil::SoftBodyTag>(sb),
		from_c_handle<boil::BodyTag>(body_filter));
	if (!res.ok()) return to_status(res.error());
	const boil::SoftPinReaction &r = res.value();
	*out_reaction = BoilSoftPinReaction{
		to_c_vec3d(r.force_n),
		to_c_vec3d(r.torque_nm),
		to_c_vec3d(r.impulse_ns),
		to_c_vec3d(r.angular_impulse_nms),
		r.max_pin_force_n,
		r.active_pin_count,
		r.taut_pin_count,
	};
	return BOIL_OK;
}

} // extern "C"

// Boil Physics Engine — Layer 2 Non-Virtual Tagged Shape Registry
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>
#include <boil/result.hpp>

#include "L0_core/slot_map.hpp"
#include "L2_geometry/convex_hull.hpp"
#include "L2_geometry/heightfield_tile.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/sdf_volume.hpp"
#include "L2_geometry/shape_types.hpp"
#include "L2_geometry/spherical_terrain.hpp"
#include "L2_geometry/triangle_mesh.hpp"

#include <cstdint>
#include <span>
#include <utility>

namespace boil::geom {

struct DecoratorDesc {
	ShapeHandle child = ShapeHandle::invalid();
	math::SimdVec3 translation = math::SimdVec3::zero();
	math::SimdQuat rotation = math::SimdQuat::identity();
	math::SimdVec3 scale = math::SimdVec3::splat(1.0f);
	math::SimdVec3 com_offset = math::SimdVec3::zero();
};

/// Tagged non-virtual shape entry owned by ShapeStore (zero vtable / zero ref-count atomics).
struct ShapeRecord {
	ShapeKind kind = ShapeKind::Empty;
	uint32_t payload_index = kInvalidIndex;
	LocalBounds local_bounds = LocalBounds::empty();
	float inner_radius = 0.0f;
	ConvexPrimitive primitive{};
	DecoratorDesc decorator{};
};

class ShapeStore {
public:
	ShapeStore() noexcept = default;

	[[nodiscard]] Result<ShapeHandle> add_primitive(const ConvexPrimitive &prim) noexcept {
		ShapeRecord rec{};
		rec.kind = prim.kind;
		rec.primitive = prim;
		rec.local_bounds = local_bounds(prim);
		const math::SimdVec3 he = rec.local_bounds.half_extents();
		rec.inner_radius = std::min(he.x(), std::min(he.y(), he.z()));
		return m_records.insert(rec);
	}

	[[nodiscard]] Result<ShapeHandle> add_convex_hull(ConvexHull &&hull) noexcept {
		ShapeRecord rec{};
		rec.kind = ShapeKind::ConvexHull;
		rec.local_bounds = hull.bounds();
		const math::SimdVec3 he = rec.local_bounds.half_extents();
		rec.inner_radius = std::min(he.x(), std::min(he.y(), he.z())) * 0.5f;
		return insert_payload_shape(m_hulls, m_free_hulls, rec, std::move(hull));
	}

	[[nodiscard]] Result<ShapeHandle> add_triangle_mesh(TriangleMesh &&mesh) noexcept {
		ShapeRecord rec{};
		rec.kind = ShapeKind::TriangleMesh;
		rec.local_bounds = mesh.bounds();
		rec.inner_radius = 0.0f;
		return insert_payload_shape(m_meshes, m_free_meshes, rec, std::move(mesh));
	}

	[[nodiscard]] Result<ShapeHandle> add_triangle_mesh(
		std::span<const math::SimdVec3> vertices,
		std::span<const uint32_t> indices,
		std::span<const MaterialId> triangle_materials,
		MaterialId default_material = kDefaultMaterialId) noexcept {
		if ((indices.size() % 3u) != 0u) {
			return ErrorCode::InvalidArgument;
		}
		const std::size_t tri_count = indices.size() / 3u;
		core::AlignedBuffer<IndexedTriangle, BOIL_SIMD_ALIGN> tris;
		if (tris.try_resize(tri_count) != ErrorCode::Ok) {
			return ErrorCode::OutOfMemory;
		}
		for (std::size_t t = 0u; t < tri_count; ++t) {
			const MaterialId mat = (t < triangle_materials.size()) ? triangle_materials[t] : default_material;
			tris[t] = IndexedTriangle{indices[t * 3u], indices[t * 3u + 1u], indices[t * 3u + 2u], mat, 0x07u};
		}
		Result<TriangleMesh> mesh = TriangleMesh::build(vertices, tris.span());
		return mesh.ok() ? add_triangle_mesh(std::move(mesh.value())) : Result<ShapeHandle>(mesh.error());
	}

	[[nodiscard]] Result<ShapeHandle> add_compound(CompoundLayout &&compound) noexcept {
		ShapeRecord rec{};
		rec.kind = ShapeKind::Compound;
		rec.local_bounds = compound.bounds();
		const math::SimdVec3 he = rec.local_bounds.half_extents();
		rec.inner_radius = std::min(he.x(), std::min(he.y(), he.z())) * 0.25f;
		return insert_payload_shape(m_compounds, m_free_compounds, rec, std::move(compound));
	}

	[[nodiscard]] Result<ShapeHandle> add_heightfield(HeightFieldGrid &&hf) noexcept {
		ShapeRecord rec{};
		rec.kind = ShapeKind::HeightField;
		rec.local_bounds = hf.bounds();
		rec.inner_radius = 0.0f;
		return insert_payload_shape(m_heightfields, m_free_heightfields, rec, std::move(hf));
	}

	[[nodiscard]] Result<ShapeHandle> add_sdf_volume(SdfVolume &&sdf) noexcept {
		ShapeRecord rec{};
		rec.kind = ShapeKind::SdfVolume;
		rec.local_bounds = sdf.active_bounds();
		rec.inner_radius = 0.0f;
		return insert_payload_shape(m_sdfs, m_free_sdfs, rec, std::move(sdf));
	}

	[[nodiscard]] Result<ShapeHandle> add_spherical_terrain(SphericalHeightField &&field) noexcept {
		const float rmax = std::nextafter(static_cast<float>(std::min(field.max_radius_m(), 1.0e28)), std::numeric_limits<float>::infinity());
		ShapeRecord rec{};
		rec.kind = ShapeKind::SphericalTerrain;
		rec.local_bounds = LocalBounds{math::SimdVec3::splat(-rmax), math::SimdVec3::splat(rmax)};
		rec.inner_radius = 0.0f;
		return insert_payload_shape(m_spherical_terrains, m_free_spherical_terrains, rec, std::move(field));
	}

	[[nodiscard]] Result<ShapeHandle> add_decorator(ShapeKind kind, const DecoratorDesc &desc) noexcept {
		const ShapeRecord *child = m_records.find(desc.child);
		if (child == nullptr) {
			return ErrorCode::InvalidHandle;
		}
		ShapeRecord rec{};
		rec.kind = kind;
		rec.decorator = desc;
		rec.local_bounds = compute_decorator_bounds(kind, desc, child->local_bounds);
		rec.inner_radius = child->inner_radius;
		if (kind == ShapeKind::Scaled) {
			const math::SimdVec3 abs_s = desc.scale.abs();
			rec.inner_radius *= std::min(abs_s.x(), std::min(abs_s.y(), abs_s.z()));
		}
		return m_records.insert(rec);
	}

	[[nodiscard]] bool is_alive(ShapeHandle h) const noexcept { return m_records.is_alive(h); }
	[[nodiscard]] const ShapeRecord *find(ShapeHandle h) const noexcept { return m_records.find(h); }
	[[nodiscard]] ShapeRecord *find_mut(ShapeHandle h) noexcept { return m_records.find(h); }

	[[nodiscard]] const ConvexHull *hull(uint32_t idx) const noexcept {
		return idx < m_hulls.size() ? &m_hulls[idx] : nullptr;
	}
	[[nodiscard]] const TriangleMesh *mesh(uint32_t idx) const noexcept {
		return idx < m_meshes.size() ? &m_meshes[idx] : nullptr;
	}
	[[nodiscard]] const CompoundLayout *compound(uint32_t idx) const noexcept {
		return idx < m_compounds.size() ? &m_compounds[idx] : nullptr;
	}
	[[nodiscard]] CompoundLayout *compound_mut(uint32_t idx) noexcept {
		return idx < m_compounds.size() ? &m_compounds[idx] : nullptr;
	}
	[[nodiscard]] const HeightFieldGrid *heightfield(uint32_t idx) const noexcept {
		return idx < m_heightfields.size() ? &m_heightfields[idx] : nullptr;
	}
	[[nodiscard]] HeightFieldGrid *heightfield_mut(uint32_t idx) noexcept {
		return idx < m_heightfields.size() ? &m_heightfields[idx] : nullptr;
	}
	[[nodiscard]] const SdfVolume *sdf(uint32_t idx) const noexcept {
		return idx < m_sdfs.size() ? &m_sdfs[idx] : nullptr;
	}
	[[nodiscard]] SdfVolume *sdf_mut(uint32_t idx) noexcept {
		return idx < m_sdfs.size() ? &m_sdfs[idx] : nullptr;
	}
	[[nodiscard]] const SphericalHeightField *spherical_terrain(uint32_t idx) const noexcept {
		return idx < m_spherical_terrains.size() ? &m_spherical_terrains[idx] : nullptr;
	}
	[[nodiscard]] SphericalHeightField *spherical_terrain_mut(uint32_t idx) noexcept {
		return idx < m_spherical_terrains.size() ? &m_spherical_terrains[idx] : nullptr;
	}

	void refresh_bounds(ShapeHandle h) noexcept {
		refresh_bounds_impl(h, 0u);
	}

	[[nodiscard]] bool is_referenced_by_shape(ShapeHandle h) const noexcept {
		if (!h.is_valid()) {
			return false;
		}
		for (const ShapeRecord &rec : m_records.dense_span()) {
			if (rec.kind == ShapeKind::Scaled ||
				rec.kind == ShapeKind::Transformed ||
				rec.kind == ShapeKind::OffsetCom) {
				if (rec.decorator.child == h) {
					return true;
				}
			} else if (rec.kind == ShapeKind::Compound && rec.payload_index < m_compounds.size()) {
				for (const CompoundChild &child : m_compounds[rec.payload_index].children()) {
					if (child.shape == h) {
						return true;
					}
				}
			}
		}
		return false;
	}

	bool remove(ShapeHandle h) noexcept {
		const ShapeRecord *rec = m_records.find(h);
		if (rec == nullptr || is_referenced_by_shape(h)) {
			return false;
		}
		const ShapeKind kind = rec->kind;
		const uint32_t payload_idx = rec->payload_index;
		if (!m_records.erase(h)) {
			return false;
		}
		release_payload(kind, payload_idx);
		return true;
	}
	[[nodiscard]] uint32_t count() const noexcept { return m_records.size(); }
	[[nodiscard]] std::span<const ShapeRecord> records() const noexcept { return m_records.dense_span(); }
	[[nodiscard]] ShapeHandle handle_at(std::size_t dense_index) const noexcept { return m_records.handle_at(dense_index); }

private:
	template <typename T>
	[[nodiscard]] Result<ShapeHandle> insert_payload_shape(
		core::AlignedBuffer<T, 16> &pool,
		core::AlignedBuffer<uint32_t, 16> &free_list,
		ShapeRecord rec,
		T &&payload) noexcept {
		uint32_t idx = kInvalidIndex;
		const bool reused = !free_list.empty();
		if (reused) {
			idx = free_list.back();
			free_list.pop_back();
			pool[idx] = std::move(payload);
		} else {
			idx = static_cast<uint32_t>(pool.size());
			if (const ErrorCode err = pool.try_push_back(std::move(payload)); err != ErrorCode::Ok) {
				return err;
			}
		}
		rec.payload_index = idx;
		Result<ShapeHandle> res = m_records.insert(rec);
		if (!res.ok()) {
			if (reused) {
				pool[idx] = T{};
				(void)free_list.try_push_back(idx);
			} else {
				pool.pop_back();
			}
			return res.error();
		}
		return res;
	}

	void release_payload(ShapeKind kind, uint32_t payload_idx) noexcept {
		switch (kind) {
		case ShapeKind::ConvexHull:
			if (payload_idx < m_hulls.size()) { m_hulls[payload_idx] = ConvexHull{}; (void)m_free_hulls.try_push_back(payload_idx); }
			break;
		case ShapeKind::TriangleMesh:
			if (payload_idx < m_meshes.size()) { m_meshes[payload_idx] = TriangleMesh{}; (void)m_free_meshes.try_push_back(payload_idx); }
			break;
		case ShapeKind::Compound:
			if (payload_idx < m_compounds.size()) { m_compounds[payload_idx] = CompoundLayout{}; (void)m_free_compounds.try_push_back(payload_idx); }
			break;
		case ShapeKind::HeightField:
			if (payload_idx < m_heightfields.size()) { m_heightfields[payload_idx].release(); (void)m_free_heightfields.try_push_back(payload_idx); }
			break;
		case ShapeKind::SdfVolume:
			if (payload_idx < m_sdfs.size()) { m_sdfs[payload_idx].release(); (void)m_free_sdfs.try_push_back(payload_idx); }
			break;
		case ShapeKind::SphericalTerrain:
			if (payload_idx < m_spherical_terrains.size()) { m_spherical_terrains[payload_idx].release(); (void)m_free_spherical_terrains.try_push_back(payload_idx); }
			break;
		default:
			break;
		}
	}
	[[nodiscard]] static LocalBounds compute_decorator_bounds(
		ShapeKind kind, const DecoratorDesc &desc, const LocalBounds &child_bounds) noexcept {
		if (!child_bounds.is_valid()) {
			return LocalBounds::empty();
		}
		if (kind == ShapeKind::Scaled) {
			const math::SimdVec3 a = child_bounds.min * desc.scale;
			const math::SimdVec3 b = child_bounds.max * desc.scale;
			return LocalBounds{math::SimdVec3::min(a, b), math::SimdVec3::max(a, b)};
		}
		if (kind == ShapeKind::Transformed) {
			return transform_bounds(child_bounds, desc.translation, desc.rotation);
		}
		if (kind == ShapeKind::OffsetCom) {
			return LocalBounds{child_bounds.min - desc.com_offset, child_bounds.max - desc.com_offset};
		}
		return child_bounds;
	}

	void refresh_bounds_impl(ShapeHandle h, uint32_t depth) noexcept {
		if (depth > 16u) {
			return;
		}
		ShapeRecord *rec = m_records.find(h);
		if (rec == nullptr) {
			return;
		}
		if (rec->kind == ShapeKind::HeightField && rec->payload_index < m_heightfields.size()) {
			rec->local_bounds = m_heightfields[rec->payload_index].bounds();
		} else if (rec->kind == ShapeKind::SdfVolume && rec->payload_index < m_sdfs.size()) {
			rec->local_bounds = m_sdfs[rec->payload_index].active_bounds();
		} else if (rec->kind == ShapeKind::SphericalTerrain && rec->payload_index < m_spherical_terrains.size()) {
			const float rmax = std::nextafter(static_cast<float>(std::min(m_spherical_terrains[rec->payload_index].max_radius_m(), 1.0e28)), std::numeric_limits<float>::infinity());
			rec->local_bounds = LocalBounds{math::SimdVec3::splat(-rmax), math::SimdVec3::splat(rmax)};
		} else if (rec->kind == ShapeKind::Compound && rec->payload_index < m_compounds.size()) {
			CompoundLayout &comp = m_compounds[rec->payload_index];
			const uint32_t n = comp.child_count();
			for (uint32_t i = 0u; i < n; ++i) {
				const CompoundChild ch = comp.children()[i];
				refresh_bounds_impl(ch.shape, depth + 1u);
				if (const ShapeRecord *crec = m_records.find(ch.shape); crec != nullptr) {
					(void)comp.update_child_transform(i, ch.pos, ch.rot, ch.scale, crec->local_bounds);
				}
			}
			(void)comp.refit();
			rec->local_bounds = comp.bounds();
			const math::SimdVec3 he = rec->local_bounds.half_extents();
			rec->inner_radius = std::min(he.x(), std::min(he.y(), he.z())) * 0.25f;
		} else if (rec->kind == ShapeKind::Scaled || rec->kind == ShapeKind::Transformed || rec->kind == ShapeKind::OffsetCom) {
			refresh_bounds_impl(rec->decorator.child, depth + 1u);
			const ShapeRecord *child = m_records.find(rec->decorator.child);
			if (child == nullptr) {
				return;
			}
			rec->local_bounds = compute_decorator_bounds(rec->kind, rec->decorator, child->local_bounds);
			rec->inner_radius = child->inner_radius;
			if (rec->kind == ShapeKind::Scaled) {
				const math::SimdVec3 abs_s = rec->decorator.scale.abs();
				rec->inner_radius *= std::min(abs_s.x(), std::min(abs_s.y(), abs_s.z()));
			}
		}
	}

	core::SlotMap<ShapeHandle, ShapeRecord> m_records;
	core::AlignedBuffer<ConvexHull, 16> m_hulls;
	core::AlignedBuffer<TriangleMesh, 16> m_meshes;
	core::AlignedBuffer<CompoundLayout, 16> m_compounds;
	core::AlignedBuffer<HeightFieldGrid, 16> m_heightfields;
	core::AlignedBuffer<SdfVolume, 16> m_sdfs;
	core::AlignedBuffer<SphericalHeightField, 16> m_spherical_terrains;
	core::AlignedBuffer<uint32_t, 16> m_free_hulls;
	core::AlignedBuffer<uint32_t, 16> m_free_meshes;
	core::AlignedBuffer<uint32_t, 16> m_free_compounds;
	core::AlignedBuffer<uint32_t, 16> m_free_heightfields;
	core::AlignedBuffer<uint32_t, 16> m_free_sdfs;
	core::AlignedBuffer<uint32_t, 16> m_free_spherical_terrains;
};

} // namespace boil::geom

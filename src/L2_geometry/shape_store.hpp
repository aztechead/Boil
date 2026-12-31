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
		const uint32_t idx = static_cast<uint32_t>(m_hulls.size());
		ShapeRecord rec{};
		rec.kind = ShapeKind::ConvexHull;
		rec.payload_index = idx;
		rec.local_bounds = hull.bounds();
		const math::SimdVec3 he = rec.local_bounds.half_extents();
		rec.inner_radius = std::min(he.x(), std::min(he.y(), he.z())) * 0.5f;
		const ErrorCode err = m_hulls.try_push_back(std::move(hull));
		if (err != ErrorCode::Ok) {
			return err;
		}
		return m_records.insert(rec);
	}

	[[nodiscard]] Result<ShapeHandle> add_triangle_mesh(TriangleMesh &&mesh) noexcept {
		const uint32_t idx = static_cast<uint32_t>(m_meshes.size());
		ShapeRecord rec{};
		rec.kind = ShapeKind::TriangleMesh;
		rec.payload_index = idx;
		rec.local_bounds = mesh.bounds();
		rec.inner_radius = 0.0f;
		const ErrorCode err = m_meshes.try_push_back(std::move(mesh));
		if (err != ErrorCode::Ok) {
			return err;
		}
		return m_records.insert(rec);
	}

	[[nodiscard]] Result<ShapeHandle> add_compound(CompoundLayout &&compound) noexcept {
		const uint32_t idx = static_cast<uint32_t>(m_compounds.size());
		ShapeRecord rec{};
		rec.kind = ShapeKind::Compound;
		rec.payload_index = idx;
		rec.local_bounds = compound.bounds();
		const math::SimdVec3 he = rec.local_bounds.half_extents();
		rec.inner_radius = std::min(he.x(), std::min(he.y(), he.z())) * 0.25f;
		const ErrorCode err = m_compounds.try_push_back(std::move(compound));
		if (err != ErrorCode::Ok) {
			return err;
		}
		return m_records.insert(rec);
	}

	[[nodiscard]] Result<ShapeHandle> add_heightfield(HeightFieldGrid &&hf) noexcept {
		const uint32_t idx = static_cast<uint32_t>(m_heightfields.size());
		ShapeRecord rec{};
		rec.kind = ShapeKind::HeightField;
		rec.payload_index = idx;
		rec.local_bounds = hf.bounds();
		rec.inner_radius = 0.0f;
		const ErrorCode err = m_heightfields.try_push_back(std::move(hf));
		if (err != ErrorCode::Ok) {
			return err;
		}
		return m_records.insert(rec);
	}

	[[nodiscard]] Result<ShapeHandle> add_sdf_volume(SdfVolume &&sdf) noexcept {
		const uint32_t idx = static_cast<uint32_t>(m_sdfs.size());
		ShapeRecord rec{};
		rec.kind = ShapeKind::SdfVolume;
		rec.payload_index = idx;
		rec.local_bounds = sdf.active_bounds();
		rec.inner_radius = 0.0f;
		const ErrorCode err = m_sdfs.try_push_back(std::move(sdf));
		if (err != ErrorCode::Ok) {
			return err;
		}
		return m_records.insert(rec);
	}

	[[nodiscard]] Result<ShapeHandle> add_spherical_terrain(SphericalHeightField &&field) noexcept {
		const uint32_t idx = static_cast<uint32_t>(m_spherical_terrains.size());
		const float rmax = std::nextafter(static_cast<float>(std::min(field.max_radius_m(), 1.0e28)), std::numeric_limits<float>::infinity());
		ShapeRecord rec{};
		rec.kind = ShapeKind::SphericalTerrain;
		rec.payload_index = idx;
		rec.local_bounds = LocalBounds{math::SimdVec3::splat(-rmax), math::SimdVec3::splat(rmax)};
		rec.inner_radius = 0.0f;
		const ErrorCode err = m_spherical_terrains.try_push_back(std::move(field));
		if (err != ErrorCode::Ok) {
			return err;
		}
		return m_records.insert(rec);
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

private:
	void release_payload(ShapeKind kind, uint32_t payload_idx) noexcept {
		switch (kind) {
		case ShapeKind::ConvexHull:
			if (payload_idx < m_hulls.size()) {
				m_hulls[payload_idx] = ConvexHull{};
			}
			break;
		case ShapeKind::TriangleMesh:
			if (payload_idx < m_meshes.size()) {
				m_meshes[payload_idx] = TriangleMesh{};
			}
			break;
		case ShapeKind::Compound:
			if (payload_idx < m_compounds.size()) {
				m_compounds[payload_idx] = CompoundLayout{};
			}
			break;
		case ShapeKind::HeightField:
			if (payload_idx < m_heightfields.size()) {
				m_heightfields[payload_idx].release();
			}
			break;
		case ShapeKind::SdfVolume:
			if (payload_idx < m_sdfs.size()) {
				m_sdfs[payload_idx].release();
			}
			break;
		case ShapeKind::SphericalTerrain:
			if (payload_idx < m_spherical_terrains.size()) {
				m_spherical_terrains[payload_idx].release();
			}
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
};

} // namespace boil::geom

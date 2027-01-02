// Boil Physics Engine — Layer 4 Lock-Free f64 Interstellar Space Query Engine
// SPDX-License-Identifier: MIT

#pragma once

#include <boil/handles.hpp>
#include <boil/platform.hpp>

#include "L0_core/soa_buffer.hpp"
#include "L1_substrate/math_mat_quat.hpp"
#include "L1_substrate/math_simd.hpp"
#include "L2_geometry/primitives.hpp"
#include "L2_geometry/shape_store.hpp"
#include "L3_matter/body_store.hpp"
#include "L3_matter/space_coord.hpp"
#include "L4_spatial/spatial_types.hpp"

#include <cstdint>
#include <span>

namespace boil::spatial {

/// Decoupled candidate-slot callback allowing ANY broadphase backend to feed QueryEngine
/// without coupling to `space_broadphase.hpp`.
using CandidateVisitorFn = void (*)(void *user_ctx, uint32_t slot) noexcept;

/// Optional broadphase candidate enumerator for lock-free spatial queries.
struct CandidateSource {
	using BoundsEnumFn = void (*)(
		const void *ctx,
		const SpaceBounds &query_bounds,
		CandidateVisitorFn visitor,
		void *visitor_ctx) noexcept;

	const void *ctx = nullptr;
	BoundsEnumFn for_each_in_bounds = nullptr;

	explicit constexpr CandidateSource() noexcept = default;
	constexpr CandidateSource(const void *c, BoundsEnumFn fn) noexcept
		: ctx(c), for_each_in_bounds(fn) {}
};

/// Detailed overlap contact returned by `overlap_sphere_detailed` and `overlap_capsule`.
struct DetailedOverlapHit {
	BodyHandle body{};
	SubShapeId sub_shape{};
	MaterialId material_id = kDefaultMaterialId;
	matter::SpacePos point{};
	math::SimdVec3 normal = math::SimdVec3::unit_y();
	float penetration = 0.0f;
};

/// Closest surface point result returned by `closest_point_closest`.
struct ClosestPointHit {
	bool hit = false;
	BodyHandle body{};
	SubShapeId sub_shape{};
	MaterialId material_id = kDefaultMaterialId;
	matter::SpacePos point{};
	math::SimdVec3 normal = math::SimdVec3::unit_y();
	double distance = 0.0;
};

/// Signed separation / overlap result returned by `shapes_distance`.
struct ShapeDistanceHit {
	bool valid = false;
	bool overlapping = false;
	double signed_distance = 0.0;
	matter::SpacePos point_a = matter::SpacePos::origin();
	matter::SpacePos point_b = matter::SpacePos::origin();
	math::SimdVec3 normal = math::SimdVec3::unit_y(); // unit vector from A toward B
	SubShapeId sub_shape_a = SubShapeId::empty();
	SubShapeId sub_shape_b = SubShapeId::empty();
	MaterialId material_a = kInvalidIndex;
	MaterialId material_b = kInvalidIndex;
};

/// Lock-free interstellar-precision query engine.
/// Automatically transforms every query into each body's local frame using exact SpacePos
/// cell-minus-cell subtraction so hits at 1 AU or 10^15 m retain sub-millimeter precision.
/// Passing a null-data `candidates` span falls back cleanly to scanning all BodyStore slots.
class QueryEngine {
public:
	[[nodiscard]] static bool passes_filter(
		uint32_t slot,
		const QueryFilter &filter,
		const matter::BodyStore &bodies) noexcept;

	[[nodiscard]] static SpaceRayHit ray_cast_closest(
		const SpaceRay &ray,
		const QueryFilter &filter,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		std::span<const uint32_t> candidates = {}) noexcept;

	static void ray_cast_all(
		const SpaceRay &ray,
		const QueryFilter &filter,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		std::span<const uint32_t> candidates,
		core::AlignedBuffer<SpaceRayHit> &out_hits) noexcept;

	[[nodiscard]] static CcdHit shape_cast_closest(
		const geom::ConvexPrimitive &shape,
		const matter::SpacePos &start,
		const math::DQuat &rot,
		math::SimdDVec3 disp,
		const QueryFilter &filter,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		std::span<const uint32_t> candidates = {}) noexcept;

	static void overlap_sphere(
		const matter::SpacePos &center,
		double radius,
		const QueryFilter &filter,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		std::span<const uint32_t> candidates,
		core::AlignedBuffer<uint32_t> &out_slots) noexcept;

	static void overlap_sphere(
		const matter::SpacePos &center,
		double radius,
		const QueryFilter &filter,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		const CandidateSource &broadphase,
		core::AlignedBuffer<uint32_t> &out_slots) noexcept;

	static void overlap_sphere_detailed(
		const matter::SpacePos &center,
		double radius,
		const QueryFilter &filter,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		std::span<const uint32_t> candidates,
		core::AlignedBuffer<DetailedOverlapHit> &out_hits) noexcept;

	static void overlap_sphere_detailed(
		const matter::SpacePos &center,
		double radius,
		const QueryFilter &filter,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		const CandidateSource &broadphase,
		core::AlignedBuffer<DetailedOverlapHit> &out_hits) noexcept;

	static void overlap_capsule(
		const matter::SpacePos &a,
		const matter::SpacePos &b,
		double radius,
		const QueryFilter &filter,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		std::span<const uint32_t> candidates,
		core::AlignedBuffer<DetailedOverlapHit> &out_hits) noexcept;

	static void overlap_capsule(
		const matter::SpacePos &a,
		const matter::SpacePos &b,
		double radius,
		const QueryFilter &filter,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		const CandidateSource &broadphase,
		core::AlignedBuffer<DetailedOverlapHit> &out_hits) noexcept;

	[[nodiscard]] static SpaceRayHit closest_point(
		const matter::SpacePos &point,
		double max_dist,
		const QueryFilter &filter,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		std::span<const uint32_t> candidates = {}) noexcept;

	[[nodiscard]] static SpaceRayHit closest_point(
		const matter::SpacePos &point,
		double max_dist,
		const QueryFilter &filter,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		const CandidateSource &broadphase) noexcept;

	[[nodiscard]] static ClosestPointHit closest_point_closest(
		const matter::SpacePos &probe,
		double max_radius,
		const QueryFilter &filter,
		const matter::BodyStore &bodies,
		const geom::ShapeStore &shapes,
		std::span<const uint32_t> candidates = {}) noexcept;

	[[nodiscard]] static ShapeDistanceHit shapes_distance(
		ShapeHandle shape_a, const matter::SpacePos &pos_a, const math::DQuat &rot_a,
		ShapeHandle shape_b, const matter::SpacePos &pos_b, const math::DQuat &rot_b,
		double max_distance, const geom::ShapeStore &shapes) noexcept;

	[[nodiscard]] static SpaceRayHit shape_ray_cast(
		ShapeHandle shape, const matter::SpacePos &pos, const math::DQuat &rot,
		const SpaceRay &ray, bool cull_backfaces, const geom::ShapeStore &shapes) noexcept;
};

} // namespace boil::spatial

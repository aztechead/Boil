// Boil Physics Engine — Swift 6 Spatial Queries & Zero-Copy Metal 4 Bulk Snapshot Interop
// SPDX-License-Identifier: MIT

import BoilC

/// Result of a ray cast or swept capsule cast mirroring `BoilRayHit`.
public struct RayHit: Sendable {
	public let hit: Bool
	public let distance: Double
	public let body: Handle
	public let subShapeId: UInt64
	public let materialId: UInt32
	public let point: WorldPos
	public let normal: Vec3f

	init(_ c: BoilRayHit) {
		self.hit = c.hit
		self.distance = c.distance
		self.body = Handle(c.body)
		self.subShapeId = c.sub_shape_id
		self.materialId = c.material_id
		self.point = WorldPos(c.point)
		self.normal = Vec3f(c.normal)
	}
}

/// Closest-point or overlap contact hit mirroring `BoilOverlapHit`.
public struct OverlapHit: Sendable {
	public let body: Handle
	public let subShape: UInt64
	public let materialId: UInt32
	public let point: WorldPos
	public let normal: Vec3f
	public let penetration: Float

	init(_ c: BoilOverlapHit) {
		self.body = Handle(c.body)
		self.subShape = c.sub_shape
		self.materialId = c.material_id
		self.point = WorldPos(c.point)
		self.normal = Vec3f(c.normal)
		self.penetration = c.penetration
	}
}

/// Pairwise signed-distance and closest-point query hit mirroring `BoilShapeDistanceHit`.
public struct ShapeDistanceHit: Sendable, Equatable {
	public let valid: Bool
	public let overlapping: Bool
	public let signedDistance: Double
	public let pointA: WorldPos
	public let pointB: WorldPos
	public let normal: Vec3f
	public let subShapeA: UInt64
	public let subShapeB: UInt64
	public let materialA: UInt32
	public let materialB: UInt32

	init(_ c: BoilShapeDistanceHit) {
		self.valid = c.valid
		self.overlapping = c.overlapping
		self.signedDistance = c.signed_distance
		self.pointA = WorldPos(c.point_a)
		self.pointB = WorldPos(c.point_b)
		self.normal = Vec3f(c.normal)
		self.subShapeA = c.sub_shape_a
		self.subShapeB = c.sub_shape_b
		self.materialA = c.material_a
		self.materialB = c.material_b
	}
}

/// Extended drained contact event with 3D impulse vector and post-solve closing speed mirroring `BoilContactEventEx`.
public struct ContactEventEx: Sendable, Equatable {
	public let base: ContactEvent
	public let impulseVec: Vec3f
	public let postClosingSpeed: Float

	init(_ c: BoilContactEventEx) {
		self.base = ContactEvent(c.base)
		self.impulseVec = Vec3f(c.impulse_vec)
		self.postClosingSpeed = c.post_closing_speed
	}
}

/// Spatial query filter mirroring `BoilQueryFilter`.
public struct QueryFilter: Sendable, Equatable {
	public var layerMask: UInt64
	public var ignoreBody: Handle
	public var includeStatic: Bool
	public var includeKinematic: Bool
	public var includeDynamic: Bool
	public var includeSensors: Bool

	public init(
		layerMask: UInt64 = .max,
		ignoreBody: Handle = .invalid,
		includeStatic: Bool = true,
		includeKinematic: Bool = true,
		includeDynamic: Bool = true,
		includeSensors: Bool = true
	) {
		self.layerMask = layerMask
		self.ignoreBody = ignoreBody
		self.includeStatic = includeStatic
		self.includeKinematic = includeKinematic
		self.includeDynamic = includeDynamic
		self.includeSensors = includeSensors
	}

	func toRaw() -> BoilQueryFilter {
		var c = boil_query_filter_default()
		c.layer_mask = layerMask
		c.ignore_body = ignoreBody.raw
		c.include_static = includeStatic
		c.include_kinematic = includeKinematic
		c.include_dynamic = includeDynamic
		c.include_sensors = includeSensors
		return c
	}
}

/// Zero-copy GPU domain buffer identifier mirroring `BoilGpuDomainKind`.
public enum GpuDomainKind: UInt32, Sendable {
	case water3DVelocity = 0
	case water3DPressure = 1
	case air3DWakeVelocity = 2
	case hairPositionSoA = 3
}

/// Element layout for zero-copy GPU domain buffers mirroring `BoilGpuElementFormat`.
public enum GpuElementFormat: UInt32, Sendable {
	case float32 = 0
	case float16x4 = 1
	case float16 = 2
}

/// Unretained `MTLSharedEvent` snapshot and last signaled timeline value.
public struct GpuSyncEventSnapshot: @unchecked Sendable {
	public let sharedEventRaw: UnsafeMutableRawPointer?
	public let signaledValue: UInt64

	public init(sharedEventRaw: UnsafeMutableRawPointer?, signaledValue: UInt64) {
		self.sharedEventRaw = sharedEventRaw
		self.signaledValue = signaledValue
	}
}

/// RAII lease over a `+1` retained native `MTLBuffer` exported from Boil's unified-memory runtime.
///
/// If ownership is not transferred via `takeRetainedBufferRaw()`, `deinit` releases the native
/// object through `boil_gpu_release_native_object`.
public final class RawDomainGpuBufferLease {
	private var retainedBufferRaw: UnsafeMutableRawPointer?
	public let gpuAddress: UInt64
	public let byteLength: UInt64
	public let allocationID: UInt64
	public let activeDimX: UInt32
	public let activeDimY: UInt32
	public let activeDimZ: UInt32
	public let allocDimX: UInt32
	public let allocDimY: UInt32
	public let allocDimZ: UInt32
	public let elementFormat: GpuElementFormat
	public let channel: UInt32
	public let gpuReady: Bool

	/// Unretained pointer valid only while this lease still retains the underlying native buffer.
	public var borrowedBufferRaw: UnsafeMutableRawPointer? { retainedBufferRaw }

	init(_ c: BoilDomainGpuBufferInfo) {
		self.retainedBufferRaw = c.mtl_buffer_retained
		self.gpuAddress = c.gpu_address
		self.byteLength = c.byte_length
		self.allocationID = c.allocation_id
		self.activeDimX = c.active_dim_x
		self.activeDimY = c.active_dim_y
		self.activeDimZ = c.active_dim_z
		self.allocDimX = c.alloc_dim_x
		self.allocDimY = c.alloc_dim_y
		self.allocDimZ = c.alloc_dim_z
		self.elementFormat = GpuElementFormat(rawValue: c.element_format) ?? .float32
		self.channel = c.channel
		self.gpuReady = c.gpu_ready
	}

	/// Transfer ownership of the `+1` retained native `MTLBuffer` pointer to the caller.
	/// Subsequent calls return `nil` and `deinit` becomes a no-op.
	public func takeRetainedBufferRaw() -> UnsafeMutableRawPointer? {
		defer { retainedBufferRaw = nil }
		return retainedBufferRaw
	}

	deinit {
		if let retainedBufferRaw {
			boil_gpu_release_native_object(retainedBufferRaw)
		}
	}
}

public extension BoilWorld {
	// MARK: - Interstellar Spatial Queries

	func rayCast(origin: WorldPos, direction: Vec3d, maxDistance: Double) throws(BoilError) -> RayHit {
		var r = BoilRayHit()
		try BoilError.check(boil_query_ray(ptr, origin.raw, direction.raw, maxDistance, &r))
		return RayHit(r)
	}

	func rayCast(
		origin: WorldPos,
		direction: Vec3d,
		maxDistance: Double,
		filter: QueryFilter
	) throws(BoilError) -> RayHit {
		var rawFilter = filter.toRaw()
		var r = BoilRayHit()
		try BoilError.check(boil_query_ray_filtered(ptr, origin.raw, direction.raw, maxDistance, &rawFilter, &r))
		return RayHit(r)
	}

	func rayCastAll(
		origin: WorldPos,
		direction: Vec3d,
		maxDistance: Double,
		filter: QueryFilter = QueryFilter(),
		maxHits: UInt32? = nil
	) throws(BoilError) -> [RayHit] {
		var rawFilter = filter.toRaw()
		let capacity: UInt32
		if let maxHits {
			capacity = maxHits
		} else {
			var needed: UInt32 = 0
			try BoilError.check(boil_query_ray_all(ptr, origin.raw, direction.raw, maxDistance, &rawFilter, nil, 0, &needed))
			capacity = needed
		}
		if capacity == 0 { return [] }
		var raw = [BoilRayHit](repeating: BoilRayHit(), count: Int(capacity))
		var count: UInt32 = 0
		let st = raw.withUnsafeMutableBufferPointer { buf in
			boil_query_ray_all(ptr, origin.raw, direction.raw, maxDistance, &rawFilter, buf.baseAddress, capacity, &count)
		}
		try BoilError.check(st)
		let n = min(Int(count), raw.count)
		return raw.prefix(n).map(RayHit.init)
	}

	func overlapSphere(center: WorldPos, radius: Double, maxBodies: UInt32 = 256) -> [Handle] {
		if maxBodies == 0 { return [] }
		var raw = [BoilHandle](repeating: Handle.invalid.raw, count: Int(maxBodies))
		let count = raw.withUnsafeMutableBufferPointer { buf in
			boil_query_overlap_sphere(ptr, center.raw, radius, buf.baseAddress, maxBodies)
		}
		let n = min(Int(count), raw.count)
		return raw.prefix(n).map(Handle.init)
	}

	func overlapSphereDetailed(
		center: WorldPos,
		radius: Double,
		filter: QueryFilter = QueryFilter(),
		maxHits: UInt32? = nil
	) throws(BoilError) -> [OverlapHit] {
		var rawFilter = filter.toRaw()
		let capacity: UInt32
		if let maxHits {
			capacity = maxHits
		} else {
			var needed: UInt32 = 0
			try BoilError.check(boil_query_overlap_sphere_detailed(ptr, center.raw, radius, &rawFilter, nil, 0, &needed))
			capacity = needed
		}
		if capacity == 0 { return [] }
		var raw = [BoilOverlapHit](repeating: BoilOverlapHit(), count: Int(capacity))
		var count: UInt32 = 0
		let st = raw.withUnsafeMutableBufferPointer { buf in
			boil_query_overlap_sphere_detailed(ptr, center.raw, radius, &rawFilter, buf.baseAddress, capacity, &count)
		}
		try BoilError.check(st)
		let n = min(Int(count), raw.count)
		return raw.prefix(n).map(OverlapHit.init)
	}

	func overlapCapsule(
		pointA: WorldPos,
		pointB: WorldPos,
		radius: Double,
		filter: QueryFilter = QueryFilter(),
		maxHits: UInt32? = nil
	) throws(BoilError) -> [OverlapHit] {
		var rawFilter = filter.toRaw()
		let capacity: UInt32
		if let maxHits {
			capacity = maxHits
		} else {
			var needed: UInt32 = 0
			try BoilError.check(boil_query_overlap_capsule(ptr, pointA.raw, pointB.raw, radius, &rawFilter, nil, 0, &needed))
			capacity = needed
		}
		if capacity == 0 { return [] }
		var raw = [BoilOverlapHit](repeating: BoilOverlapHit(), count: Int(capacity))
		var count: UInt32 = 0
		let st = raw.withUnsafeMutableBufferPointer { buf in
			boil_query_overlap_capsule(ptr, pointA.raw, pointB.raw, radius, &rawFilter, buf.baseAddress, capacity, &count)
		}
		try BoilError.check(st)
		let n = min(Int(count), raw.count)
		return raw.prefix(n).map(OverlapHit.init)
	}

	func shapeCastCapsule(
		origin: WorldPos,
		rotation: Quatd = .identity,
		halfHeight: Float,
		radius: Float,
		displacement: Vec3d,
		ignoreBody: Handle = .invalid
	) throws(BoilError) -> RayHit {
		var r = BoilRayHit()
		try BoilError.check(boil_query_shape_cast_capsule(
			ptr, origin.raw, rotation.raw, halfHeight, radius, displacement.raw, ignoreBody.raw, &r
		))
		return RayHit(r)
	}

	func shapeCastCapsule(
		origin: WorldPos,
		rotation: Quatd = .identity,
		halfHeight: Float,
		radius: Float,
		displacement: Vec3d,
		filter: QueryFilter
	) throws(BoilError) -> RayHit {
		var rawFilter = filter.toRaw()
		var r = BoilRayHit()
		try BoilError.check(boil_query_shape_cast_capsule_filtered(
			ptr, origin.raw, rotation.raw, halfHeight, radius, displacement.raw, &rawFilter, &r
		))
		return RayHit(r)
	}

	func closestPoint(
		probe: WorldPos, maxRadius: Double, ignoreBody: Handle = .invalid
	) throws(BoilError) -> OverlapHit? {
		var hit = BoilOverlapHit()
		var found = false
		try BoilError.check(boil_query_closest_point(ptr, probe.raw, maxRadius, ignoreBody.raw, &hit, &found))
		return found ? OverlapHit(hit) : nil
	}

	func closestPoint(
		probe: WorldPos, maxRadius: Double, filter: QueryFilter
	) throws(BoilError) -> OverlapHit? {
		var rawFilter = filter.toRaw()
		var hit = BoilOverlapHit()
		var found = false
		try BoilError.check(boil_query_closest_point_filtered(ptr, probe.raw, maxRadius, &rawFilter, &hit, &found))
		return found ? OverlapHit(hit) : nil
	}

	func queryShapesDistance(
		shapeA: Handle,
		poseA: WorldPose,
		shapeB: Handle,
		poseB: WorldPose,
		maxDistance: Double
	) throws(BoilError) -> ShapeDistanceHit {
		var hit = BoilShapeDistanceHit()
		try BoilError.check(boil_query_shapes_distance(
			ptr, shapeA.raw, poseA.raw, shapeB.raw, poseB.raw, maxDistance, &hit
		))
		return ShapeDistanceHit(hit)
	}

	func queryBodiesDistance(
		bodyA: Handle,
		bodyB: Handle,
		maxDistance: Double
	) throws(BoilError) -> ShapeDistanceHit {
		var hit = BoilShapeDistanceHit()
		try BoilError.check(boil_query_bodies_distance(ptr, bodyA.raw, bodyB.raw, maxDistance, &hit))
		return ShapeDistanceHit(hit)
	}

	func queryShapeRay(
		shape: Handle,
		pose: WorldPose,
		origin: WorldPos,
		direction: Vec3d,
		maxDistance: Double,
		cullBackfaces: Bool = false
	) throws(BoilError) -> RayHit {
		var r = BoilRayHit()
		try BoilError.check(boil_query_shape_ray(
			ptr, shape.raw, pose.raw, origin.raw, direction.raw, maxDistance, cullBackfaces, &r
		))
		return RayHit(r)
	}

	func rayCastEx(
		origin: WorldPos,
		direction: Vec3d,
		maxDistance: Double,
		filter: QueryFilter = QueryFilter(),
		cullBackfaces: Bool = false
	) throws(BoilError) -> RayHit {
		var rawFilter = filter.toRaw()
		var r = BoilRayHit()
		try BoilError.check(boil_query_ray_ex(
			ptr, origin.raw, direction.raw, maxDistance, &rawFilter, cullBackfaces, &r
		))
		return RayHit(r)
	}

	func rayCastAllEx(
		origin: WorldPos,
		direction: Vec3d,
		maxDistance: Double,
		filter: QueryFilter = QueryFilter(),
		cullBackfaces: Bool = false,
		maxHits: UInt32? = nil
	) throws(BoilError) -> [RayHit] {
		var rawFilter = filter.toRaw()
		let capacity: UInt32
		if let maxHits {
			capacity = maxHits
		} else {
			var needed: UInt32 = 0
			try BoilError.check(boil_query_ray_all_ex(
				ptr, origin.raw, direction.raw, maxDistance, &rawFilter, cullBackfaces, nil, 0, &needed
			))
			capacity = needed
		}
		if capacity == 0 { return [] }
		var raw = [BoilRayHit](repeating: BoilRayHit(), count: Int(capacity))
		var count: UInt32 = 0
		let st = raw.withUnsafeMutableBufferPointer { buf in
			boil_query_ray_all_ex(
				ptr, origin.raw, direction.raw, maxDistance, &rawFilter, cullBackfaces, buf.baseAddress, capacity, &count
			)
		}
		try BoilError.check(st)
		let n = min(Int(count), raw.count)
		return raw.prefix(n).map(RayHit.init)
	}

	/// Drain extended contact events including 3D impulse vector and post-solve closing speed.
	/// Pass `maxEvents` to bound allocation, or `nil` to drain all pending events via a two-pass probe.
	func drainContactsEx(maxEvents: UInt32? = nil) throws(BoilError) -> [ContactEventEx] {
		let capacity: UInt32
		if let maxEvents {
			capacity = maxEvents
		} else {
			var pending: UInt32 = 0
			try BoilError.check(boil_world_drain_contacts_ex(ptr, nil, 0, &pending))
			capacity = pending
		}
		if capacity == 0 { return [] }
		var raw = [BoilContactEventEx](repeating: BoilContactEventEx(), count: Int(capacity))
		var count: UInt32 = 0
		let st = raw.withUnsafeMutableBufferPointer { buf in
			boil_world_drain_contacts_ex(ptr, buf.baseAddress, capacity, &count)
		}
		try BoilError.check(st)
		let n = min(Int(count), raw.count)
		return raw.prefix(n).map(ContactEventEx.init)
	}

	// MARK: - Zero-Copy Metal 4 Render Instance Snapshots

	/// Query the number of rigid body render instances matching `activeOnly`.
	func snapshotRenderInstanceCount(activeOnly: Bool = false) throws(BoilError) -> UInt32 {
		var count: UInt32 = 0
		try BoilError.check(boil_world_snapshot_render_instances(ptr, WorldPos.origin.raw, activeOnly, nil, 0, &count))
		return count
	}

	/// Write camera-relative 80-byte `BoilBodyRenderInstance` records directly into unified memory
	/// (e.g. a buffer bound from `MTLBuffer.contents()`), returning the number of instances written.
	@discardableResult
	func snapshotRenderInstances(
		cameraOrigin: WorldPos = .origin,
		activeOnly: Bool = false,
		into buffer: UnsafeMutableBufferPointer<BoilBodyRenderInstance>
	) throws(BoilError) -> Int {
		guard let base = buffer.baseAddress, buffer.count > 0 else { return 0 }
		let cap = UInt32(clamping: buffer.count)
		var count: UInt32 = 0
		try BoilError.check(boil_world_snapshot_render_instances(ptr, cameraOrigin.raw, activeOnly, base, cap, &count))
		return min(Int(count), buffer.count)
	}

	/// Convenience array snapshot of camera-relative `BoilBodyRenderInstance` records.
	func snapshotRenderInstances(
		cameraOrigin: WorldPos = .origin,
		activeOnly: Bool = false
	) throws(BoilError) -> [BoilBodyRenderInstance] {
		let total = try snapshotRenderInstanceCount(activeOnly: activeOnly)
		if total == 0 { return [] }
		var out = [BoilBodyRenderInstance](repeating: BoilBodyRenderInstance(), count: Int(total))
		let written = try out.withUnsafeMutableBufferPointer { buf throws(BoilError) in
			try snapshotRenderInstances(cameraOrigin: cameraOrigin, activeOnly: activeOnly, into: buf)
		}
		if written != out.count { out.removeSubrange(written..<out.count) }
		return out
	}

	// MARK: - Zero-Copy Metal 4 Terrain & Water Grid Interop

	func terrainGridInfo(_ terrain: Handle) throws(BoilError) -> TerrainGridInfo {
		var info = BoilTerrainGridInfo()
		try BoilError.check(boil_terrain_get_grid_info(ptr, terrain.raw, &info))
		return TerrainGridInfo(info)
	}

	/// Copy planar heightfield samples directly into `buffer` (e.g. `MTLBuffer.contents()`).
	@discardableResult
	func copyTerrainHeights(
		_ terrain: Handle,
		into buffer: UnsafeMutableBufferPointer<Float>
	) throws(BoilError) -> Int {
		guard let base = buffer.baseAddress, buffer.count > 0 else { return 0 }
		let cap = UInt32(clamping: buffer.count)
		var count: UInt32 = 0
		try BoilError.check(boil_terrain_copy_heights(ptr, terrain.raw, base, cap, &count))
		return min(Int(count), buffer.count)
	}

	func terrainHeights(_ terrain: Handle) throws(BoilError) -> [Float] {
		var total: UInt32 = 0
		try BoilError.check(boil_terrain_copy_heights(ptr, terrain.raw, nil, 0, &total))
		if total == 0 { return [] }
		var out = [Float](repeating: 0, count: Int(total))
		let written = try out.withUnsafeMutableBufferPointer { buf throws(BoilError) in
			try copyTerrainHeights(terrain, into: buf)
		}
		if written != out.count { out.removeSubrange(written..<out.count) }
		return out
	}

	func waterGridInfo(_ water: Handle) throws(BoilError) -> WaterGridInfo {
		var info = BoilWaterGridInfo()
		try BoilError.check(boil_water_get_grid_info(ptr, water.raw, &info))
		return WaterGridInfo(info)
	}

	/// Copy shallow-water surface heightfield offsets directly into `buffer` (e.g. `MTLBuffer.contents()`).
	@discardableResult
	func copyWaterSurface(
		_ water: Handle,
		into buffer: UnsafeMutableBufferPointer<Float>
	) throws(BoilError) -> Int {
		guard let base = buffer.baseAddress, buffer.count > 0 else { return 0 }
		let cap = UInt32(clamping: buffer.count)
		var count: UInt32 = 0
		try BoilError.check(boil_water_copy_surface(ptr, water.raw, base, cap, &count))
		return min(Int(count), buffer.count)
	}

	func waterSurface(_ water: Handle) throws(BoilError) -> [Float] {
		var total: UInt32 = 0
		try BoilError.check(boil_water_copy_surface(ptr, water.raw, nil, 0, &total))
		if total == 0 { return [] }
		var out = [Float](repeating: 0, count: Int(total))
		let written = try out.withUnsafeMutableBufferPointer { buf throws(BoilError) in
			try copyWaterSurface(water, into: buf)
		}
		if written != out.count { out.removeSubrange(written..<out.count) }
		return out
	}

	// MARK: - Zero-Copy Metal 4 Soft Body, FEM & Hair Buffers

	/// Copy soft-body local vertex positions directly into `buffer` (e.g. `MTLBuffer.contents()`).
	@discardableResult
	func copySoftVertices(
		_ softBody: Handle,
		into buffer: UnsafeMutableBufferPointer<BoilVec3f>
	) throws(BoilError) -> Int {
		guard let base = buffer.baseAddress, buffer.count > 0 else { return 0 }
		let cap = UInt32(clamping: buffer.count)
		var count: UInt32 = 0
		try BoilError.check(boil_soft_get_vertices(ptr, softBody.raw, base, cap, &count))
		return min(Int(count), buffer.count)
	}

	/// Copy soft-body vertex velocities directly into `buffer` (e.g. `MTLBuffer.contents()`).
	@discardableResult
	func copySoftVelocities(
		_ softBody: Handle,
		into buffer: UnsafeMutableBufferPointer<BoilVec3f>
	) throws(BoilError) -> Int {
		guard let base = buffer.baseAddress, buffer.count > 0 else { return 0 }
		let cap = UInt32(clamping: buffer.count)
		var count: UInt32 = 0
		try BoilError.check(boil_soft_get_velocities(ptr, softBody.raw, base, cap, &count))
		return min(Int(count), buffer.count)
	}

	/// Copy soft-body triangle index triplets directly into `buffer`.
	@discardableResult
	func copySoftTriangles(
		_ softBody: Handle,
		into buffer: UnsafeMutableBufferPointer<UInt32>
	) throws(BoilError) -> Int {
		guard let base = buffer.baseAddress, buffer.count > 0 else { return 0 }
		let cap = UInt32(clamping: buffer.count)
		var count: UInt32 = 0
		try BoilError.check(boil_soft_get_triangles(ptr, softBody.raw, base, cap, &count))
		return min(Int(count), buffer.count)
	}

	func softTriangleIndices(_ softBody: Handle) throws(BoilError) -> [UInt32] {
		var total: UInt32 = 0
		try BoilError.check(boil_soft_get_triangles(ptr, softBody.raw, nil, 0, &total))
		if total == 0 { return [] }
		var out = [UInt32](repeating: 0, count: Int(total))
		let written = try out.withUnsafeMutableBufferPointer { buf throws(BoilError) in
			try copySoftTriangles(softBody, into: buf)
		}
		if written != out.count { out.removeSubrange(written..<out.count) }
		return out
	}

	/// Copy live (non-torn) soft-body edge index pairs directly into `buffer`.
	@discardableResult
	func copySoftEdges(
		_ softBody: Handle,
		into buffer: UnsafeMutableBufferPointer<UInt32>
	) throws(BoilError) -> Int {
		guard let base = buffer.baseAddress, buffer.count > 0 else { return 0 }
		let cap = UInt32(clamping: buffer.count)
		var count: UInt32 = 0
		try BoilError.check(boil_soft_get_edges(ptr, softBody.raw, base, cap, &count))
		return min(Int(count), buffer.count)
	}

	func softEdgeIndices(_ softBody: Handle) throws(BoilError) -> [UInt32] {
		var total: UInt32 = 0
		try BoilError.check(boil_soft_get_edges(ptr, softBody.raw, nil, 0, &total))
		if total == 0 { return [] }
		var out = [UInt32](repeating: 0, count: Int(total))
		let written = try out.withUnsafeMutableBufferPointer { buf throws(BoilError) in
			try copySoftEdges(softBody, into: buf)
		}
		if written != out.count { out.removeSubrange(written..<out.count) }
		return out
	}

	/// Copy FEM solid local vertex positions directly into `buffer` (e.g. `MTLBuffer.contents()`).
	@discardableResult
	func copyFemVertices(
		_ fem: Handle,
		into buffer: UnsafeMutableBufferPointer<BoilVec3f>
	) throws(BoilError) -> Int {
		guard let base = buffer.baseAddress, buffer.count > 0 else { return 0 }
		let cap = UInt32(clamping: buffer.count)
		var count: UInt32 = 0
		try BoilError.check(boil_fem_get_vertices(ptr, fem.raw, base, cap, &count))
		return min(Int(count), buffer.count)
	}

	/// Copy FEM solid boundary surface triangle indices directly into `buffer`.
	@discardableResult
	func copyFemSurfaceTriangles(
		_ fem: Handle,
		into buffer: UnsafeMutableBufferPointer<UInt32>
	) throws(BoilError) -> Int {
		guard let base = buffer.baseAddress, buffer.count > 0 else { return 0 }
		let cap = UInt32(clamping: buffer.count)
		var count: UInt32 = 0
		try BoilError.check(boil_fem_get_surface_triangles(ptr, fem.raw, base, cap, &count))
		return min(Int(count), buffer.count)
	}

	func femSurfaceTriangleIndices(_ fem: Handle) throws(BoilError) -> [UInt32] {
		var total: UInt32 = 0
		try BoilError.check(boil_fem_get_surface_triangles(ptr, fem.raw, nil, 0, &total))
		if total == 0 { return [] }
		var out = [UInt32](repeating: 0, count: Int(total))
		let written = try out.withUnsafeMutableBufferPointer { buf throws(BoilError) in
			try copyFemSurfaceTriangles(fem, into: buf)
		}
		if written != out.count { out.removeSubrange(written..<out.count) }
		return out
	}

	/// Copy hair strand local vertex positions directly into `buffer` (e.g. `MTLBuffer.contents()`).
	@discardableResult
	func copyHairVertices(
		_ hair: Handle,
		into buffer: UnsafeMutableBufferPointer<BoilVec3f>
	) throws(BoilError) -> Int {
		guard let base = buffer.baseAddress, buffer.count > 0 else { return 0 }
		let cap = UInt32(clamping: buffer.count)
		var count: UInt32 = 0
		try BoilError.check(boil_hair_get_vertices(ptr, hair.raw, base, cap, &count))
		return min(Int(count), buffer.count)
	}

	/// Copy hair strand vertex offset markers directly into `buffer`.
	@discardableResult
	func copyHairStrandOffsets(
		_ hair: Handle,
		into buffer: UnsafeMutableBufferPointer<UInt32>
	) throws(BoilError) -> Int {
		guard let base = buffer.baseAddress, buffer.count > 0 else { return 0 }
		let cap = UInt32(clamping: buffer.count)
		var count: UInt32 = 0
		try BoilError.check(boil_hair_get_strand_offsets(ptr, hair.raw, base, cap, &count))
		return min(Int(count), buffer.count)
	}

	func hairStrandOffsets(_ hair: Handle) throws(BoilError) -> [UInt32] {
		var total: UInt32 = 0
		try BoilError.check(boil_hair_get_strand_offsets(ptr, hair.raw, nil, 0, &total))
		if total == 0 { return [] }
		var out = [UInt32](repeating: 0, count: Int(total))
		let written = try out.withUnsafeMutableBufferPointer { buf throws(BoilError) in
			try copyHairStrandOffsets(hair, into: buf)
		}
		if written != out.count { out.removeSubrange(written..<out.count) }
		return out
	}

	// MARK: - Hermetic Native Metal 4 GPU-to-GPU Interop

	/// Unretained `id<MTLDevice>` pointer owned by this world, or `nil` when Metal is unavailable.
	func metalDeviceRawPointer() -> UnsafeMutableRawPointer? {
		boil_world_get_metal_device(ptr)
	}

	/// Enable or disable asynchronous GPU simulation stepping overlapped with rendering.
	func setAsyncGpuStep(_ enabled: Bool) throws(BoilError) {
		try BoilError.check(boil_world_set_async_gpu_step(ptr, enabled))
	}

	/// Whether asynchronous GPU simulation stepping is enabled.
	var isAsyncGpuStepEnabled: Bool {
		boil_world_get_async_gpu_step(ptr)
	}

	/// Block until all in-flight asynchronous GPU physics work has completed.
	func waitGpuIdle() throws(BoilError) {
		try BoilError.check(boil_world_wait_gpu_idle(ptr))
	}

	/// Snapshot Boil's unretained `MTLSharedEvent` pointer and last signaled timeline value.
	func gpuSyncEvent() throws(BoilError) -> GpuSyncEventSnapshot {
		var rawEvent: UnsafeMutableRawPointer?
		var lastValue: UInt64 = 0
		try BoilError.check(boil_world_get_gpu_sync_event(ptr, &rawEvent, &lastValue))
		return GpuSyncEventSnapshot(sharedEventRaw: rawEvent, signaledValue: lastValue)
	}

	/// Register an external unretained `MTLSharedEvent` read fence that Boil waits on before overwriting GPU buffers.
	func setGpuReadFence(sharedEventRaw: UnsafeMutableRawPointer, value: UInt64) throws(BoilError) {
		try BoilError.check(boil_world_set_gpu_read_fence(ptr, sharedEventRaw, value))
	}

	/// Acquire an RAII lease over a domain's zero-copy native `MTLBuffer`.
	func acquireDomainGpuBuffer(
		kind: GpuDomainKind,
		handle: Handle = .invalid,
		channel: UInt32 = 0
	) throws(BoilError) -> RawDomainGpuBufferLease {
		var info = BoilDomainGpuBufferInfo()
		try BoilError.check(boil_world_get_domain_gpu_buffer(ptr, kind.rawValue, handle.raw, channel, &info))
		return RawDomainGpuBufferLease(info)
	}

	/// Release a `+1` retained CoreFoundation / Metal object returned by the C11 GPU interop surface.
	static func releaseNativeGpuObject(_ raw: UnsafeMutableRawPointer?) {
		boil_gpu_release_native_object(raw)
	}
}

// Boil Physics Engine — Idiomatic Swift 6 Client Wrapper
// SPDX-License-Identifier: MIT

import BoilC
import Foundation

public enum BoilError: Error, Sendable, Equatable {
	case invalidArgument, invalidHandle, outOfCapacity, outOfMemory, degenerateGeometry
	case unsupported, metalUnavailable, shaderCompile, invalidState, notFound, unknown(UInt32)

	static func check(_ status: BoilStatus) throws(BoilError) {
		switch status {
		case BOIL_OK: return
		case BOIL_ERR_INVALID_ARGUMENT: throw .invalidArgument
		case BOIL_ERR_INVALID_HANDLE: throw .invalidHandle
		case BOIL_ERR_OUT_OF_CAPACITY: throw .outOfCapacity
		case BOIL_ERR_OUT_OF_MEMORY: throw .outOfMemory
		case BOIL_ERR_DEGENERATE_GEOMETRY: throw .degenerateGeometry
		case BOIL_ERR_UNSUPPORTED: throw .unsupported
		case BOIL_ERR_METAL_UNAVAILABLE: throw .metalUnavailable
		case BOIL_ERR_SHADER_COMPILE: throw .shaderCompile
		case BOIL_ERR_INVALID_STATE: throw .invalidState
		case BOIL_ERR_NOT_FOUND: throw .notFound
		default: throw .unknown(status.rawValue)
		}
	}
}

public struct Handle: Sendable, Equatable {
	public var index: UInt32, generation: UInt32
	public static let invalid = Handle(index: .max, generation: 0)
	public var isValid: Bool { index != .max }
	init(_ c: BoilHandle) { self.init(index: c.index, generation: c.generation) }
	public init(index: UInt32, generation: UInt32) { self.index = index; self.generation = generation }
	var raw: BoilHandle { BoilHandle(index: index, generation: generation) }
}
public struct Vec3f: Sendable, Equatable {
	public var x, y, z: Float
	public init(x: Float = 0, y: Float = 0, z: Float = 0) { self.x = x; self.y = y; self.z = z }
	init(_ c: BoilVec3f) { self.init(x: c.x, y: c.y, z: c.z) }
	var raw: BoilVec3f { BoilVec3f(x: x, y: y, z: z) }
}
public struct Vec3d: Sendable, Equatable {
	public var x, y, z: Double
	public init(x: Double = 0, y: Double = 0, z: Double = 0) { self.x = x; self.y = y; self.z = z }
	init(_ c: BoilVec3d) { self.init(x: c.x, y: c.y, z: c.z) }
	var raw: BoilVec3d { BoilVec3d(x: x, y: y, z: z) }
}
public struct Quatd: Sendable, Equatable {
	public var x, y, z, w: Double
	public static let identity = Quatd()
	public init(x: Double = 0, y: Double = 0, z: Double = 0, w: Double = 1) { self.x = x; self.y = y; self.z = z; self.w = w }
	init(_ c: BoilQuatd) { self.init(x: c.x, y: c.y, z: c.z, w: c.w) }
	var raw: BoilQuatd { BoilQuatd(x: x, y: y, z: z, w: w) }
}
public struct WorldPos: Sendable, Equatable {
	public var cellX, cellY, cellZ: Int64
	public var localX, localY, localZ: Double
	public init(cellX: Int64 = 0, cellY: Int64 = 0, cellZ: Int64 = 0, localX: Double = 0, localY: Double = 0, localZ: Double = 0) {
		self.cellX = cellX; self.cellY = cellY; self.cellZ = cellZ; self.localX = localX; self.localY = localY; self.localZ = localZ
	}
	public static func meters(_ x: Double, _ y: Double, _ z: Double) -> WorldPos { WorldPos(localX: x, localY: y, localZ: z) }
	init(_ c: BoilWorldPos) { self.init(cellX: c.cell_x, cellY: c.cell_y, cellZ: c.cell_z, localX: c.local_x, localY: c.local_y, localZ: c.local_z) }
	var raw: BoilWorldPos { BoilWorldPos(cell_x: cellX, cell_y: cellY, cell_z: cellZ, local_x: localX, local_y: localY, local_z: localZ) }
}
public struct WorldPose: Sendable, Equatable {
	public var position: WorldPos
	public var rotation: Quatd
	public init(position: WorldPos = WorldPos(), rotation: Quatd = .identity) { self.position = position; self.rotation = rotation }
	init(_ c: BoilWorldPose) { self.init(position: WorldPos(c.position), rotation: Quatd(c.rotation)) }
}
public enum PowerProfile: UInt32, Sendable {
	case performance = 0, balanced = 1, batterySaver = 2, cpuOnly = 3
	var raw: BoilPowerProfile { BoilPowerProfile(rawValue: rawValue) }
}
public enum MotionType: UInt32, Sendable {
	case `static` = 0, kinematic = 1, dynamic = 2
	var raw: BoilMotionType { BoilMotionType(rawValue: rawValue) }
}
public struct WorldDesc: Sendable {
	public var maxBodies: UInt32 = 65_536, maxContacts: UInt32 = 131_072, workerThreads: UInt32 = 0
	public var powerProfile: PowerProfile = .balanced
	public var enableMetalGPU = true, gpuRenderActive = false
	public var metallibPath: String? = nil
	public var uniformGravity = Vec3d(x: 0, y: -9.80665, z: 0)
	public init() {}
}
public struct BodyDesc: Sendable {
	public var position = WorldPos(), rotation = Quatd.identity, shape = Handle.invalid
	public var motionType = MotionType.dynamic
	public var mass: Float = 0, startActive = true
	public init(shape: Handle, position: WorldPos = WorldPos(), motionType: MotionType = .dynamic, mass: Float = 0) {
		self.shape = shape; self.position = position; self.motionType = motionType; self.mass = mass
	}
}
public struct Telemetry: Sendable {
	public let stepTimeUs, broadphaseUs, narrowphaseUs, solverUs, softUs, fluidUs, terrainUs: Double
	public let activeBodies, activeIslands, contacts, gpuDispatches: UInt32
	public let thermalState: UInt8; public let lowPowerMode: Bool
}
public struct AirSample: Sendable {
	public let altitude: Double; public let density, pressure, speedOfSound: Float; public let windVelocity: Vec3f
}
public struct RayHit: Sendable {
	public let hit: Bool; public let distance: Double; public let body: Handle; public let subShapeId: UInt64
	public let materialId: UInt32; public let point: WorldPos; public let normal: Vec3f
}

public final class BoilWorld {
	private var ptr: OpaquePointer?
	public static var abiVersion: UInt32 { boil_c_abi_version() }

	public init(desc: WorldDesc = WorldDesc()) throws(BoilError) {
		var c = boil_world_desc_default()
		c.max_bodies = desc.maxBodies; c.max_contacts = desc.maxContacts; c.worker_threads = desc.workerThreads
		c.power_profile = desc.powerProfile.raw; c.enable_metal_gpu = desc.enableMetalGPU
		c.gpu_render_active = desc.gpuRenderActive; c.uniform_gravity = desc.uniformGravity.raw
		var created: OpaquePointer?
		let st: BoilStatus
		if let path = desc.metallibPath {
			st = path.withCString { cPath in c.metallib_path = cPath; return boil_world_create(&c, &created) }
		} else {
			st = boil_world_create(&c, &created)
		}
		try BoilError.check(st)
		self.ptr = created
	}

	deinit { boil_world_destroy(ptr) }
	public func step(dt: Double, substeps: UInt32 = 1) throws(BoilError) { try BoilError.check(boil_world_step(ptr, dt, substeps)) }
	public func setPowerProfile(_ profile: PowerProfile) { boil_world_set_power_profile(ptr, profile.raw) }
	public func setGpuRenderActive(_ active: Bool) { boil_world_set_gpu_render_active(ptr, active) }
	public var bodyCount: UInt32 { boil_world_body_count(ptr) }
	public var activeBodyCount: UInt32 { boil_world_active_body_count(ptr) }

	public func telemetry() throws(BoilError) -> Telemetry {
		var t = BoilTelemetry(); try BoilError.check(boil_world_telemetry(ptr, &t))
		return Telemetry(stepTimeUs: t.step_time_us, broadphaseUs: t.broadphase_us, narrowphaseUs: t.narrowphase_us,
			solverUs: t.solver_us, softUs: t.soft_us, fluidUs: t.fluid_us, terrainUs: t.terrain_us, activeBodies: t.active_bodies,
			activeIslands: t.active_islands, contacts: t.contacts, gpuDispatches: t.gpu_dispatches, thermalState: t.thermal_state, lowPowerMode: t.low_power_mode)
	}
	public func createSphereShape(radius: Float) throws(BoilError) -> Handle { var h = BoilHandle(); try BoilError.check(boil_shape_create_sphere(ptr, radius, &h)); return Handle(h) }
	public func createBoxShape(halfExtents: Vec3f, convexRadius: Float = 0.02) throws(BoilError) -> Handle { var h = BoilHandle(); try BoilError.check(boil_shape_create_box(ptr, halfExtents.raw, convexRadius, &h)); return Handle(h) }
	public func createPlaneShape(normal: Vec3f, constant: Float) throws(BoilError) -> Handle { var h = BoilHandle(); try BoilError.check(boil_shape_create_plane(ptr, normal.raw, constant, &h)); return Handle(h) }
	@discardableResult public func destroyShape(_ shape: Handle) -> Bool { boil_shape_destroy(ptr, shape.raw) }
	@discardableResult public func destroyBody(_ body: Handle) -> Bool { boil_body_destroy(ptr, body.raw) }
	public func createBody(_ desc: BodyDesc) throws(BoilError) -> Handle {
		var c = boil_body_desc_default()
		c.position = desc.position.raw; c.rotation = desc.rotation.raw; c.shape = desc.shape.raw
		c.motion_type = desc.motionType.raw; c.mass = desc.mass; c.start_active = desc.startActive
		var h = BoilHandle(); try BoilError.check(boil_body_create(ptr, &c, &h)); return Handle(h)
	}
	public func bodyPose(_ body: Handle) throws(BoilError) -> WorldPose { var p = BoilWorldPose(); try BoilError.check(boil_body_get_pose(ptr, body.raw, &p)); return WorldPose(p) }
	public func applyImpulse(_ body: Handle, impulse: Vec3d) throws(BoilError) { try BoilError.check(boil_body_apply_impulse(ptr, body.raw, impulse.raw)) }
	public func setPlanetaryAtmosphere(center: WorldPos, radius: Double, seaLevelDensity: Double = 1.225, scaleHeight: Double = 8_500, vacuumCutoffMeters: Double = 120_000) throws(BoilError) {
		try BoilError.check(boil_atmosphere_set_planetary(ptr, center.raw, radius, seaLevelDensity, scaleHeight, vacuumCutoffMeters))
	}
	public func sampleAir(at position: WorldPos) throws(BoilError) -> AirSample {
		var s = BoilAirSample(); try BoilError.check(boil_air_sample(ptr, position.raw, &s))
		return AirSample(altitude: s.altitude, density: s.density, pressure: s.pressure, speedOfSound: s.speed_of_sound, windVelocity: Vec3f(s.wind_velocity))
	}
	public func rayCast(origin: WorldPos, direction: Vec3d, maxDistance: Double) throws(BoilError) -> RayHit {
		var r = BoilRayHit(); try BoilError.check(boil_query_ray(ptr, origin.raw, direction.raw, maxDistance, &r))
		return RayHit(hit: r.hit, distance: r.distance, body: Handle(r.body), subShapeId: r.sub_shape_id, materialId: r.material_id, point: WorldPos(r.point), normal: Vec3f(r.normal))
	}
}

// Boil Physics Engine — Idiomatic Swift 6 Client Wrapper (Core Types & World Lifecycle)
// SPDX-License-Identifier: MIT

import BoilC
import Foundation
import simd

/// Errors reported by the Boil C11 ABI.
public enum BoilError: Error, Sendable, Equatable {
	case invalidArgument
	case invalidHandle
	case outOfCapacity
	case outOfMemory
	case degenerateGeometry
	case unsupported
	case metalUnavailable
	case shaderCompile
	case invalidState
	case notFound
	case unknown(UInt32)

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

/// Generational opaque handle identifying a Boil engine object.
public struct Handle: Sendable, Equatable, Hashable {
	public var index: UInt32
	public var generation: UInt32

	public static let invalid = Handle(index: .max, generation: 0)
	public var isValid: Bool { index != .max }

	public init(index: UInt32, generation: UInt32) {
		self.index = index
		self.generation = generation
	}

	init(_ c: BoilHandle) {
		self.init(index: c.index, generation: c.generation)
	}

	var raw: BoilHandle { BoilHandle(index: index, generation: generation) }
}

/// Single-precision 3D vector bridged directly to `BoilVec3f`.
public struct Vec3f: Sendable, Equatable {
	public var x: Float
	public var y: Float
	public var z: Float

	public static let zero = Vec3f()

	public init(x: Float = 0, y: Float = 0, z: Float = 0) {
		self.x = x
		self.y = y
		self.z = z
	}

	public init(_ v: SIMD3<Float>) {
		self.init(x: v.x, y: v.y, z: v.z)
	}

	public var simd: SIMD3<Float> { SIMD3<Float>(x, y, z) }

	init(_ c: BoilVec3f) { self.init(x: c.x, y: c.y, z: c.z) }
	var raw: BoilVec3f { BoilVec3f(x: x, y: y, z: z) }
}

/// Double-precision 3D vector bridged directly to `BoilVec3d`.
public struct Vec3d: Sendable, Equatable {
	public var x: Double
	public var y: Double
	public var z: Double

	public static let zero = Vec3d()

	public init(x: Double = 0, y: Double = 0, z: Double = 0) {
		self.x = x
		self.y = y
		self.z = z
	}

	public init(_ v: SIMD3<Double>) {
		self.init(x: v.x, y: v.y, z: v.z)
	}

	public var simd: SIMD3<Double> { SIMD3<Double>(x, y, z) }

	init(_ c: BoilVec3d) { self.init(x: c.x, y: c.y, z: c.z) }
	var raw: BoilVec3d { BoilVec3d(x: x, y: y, z: z) }
}

/// Single-precision quaternion (`x, y, z, w`) bridged directly to `BoilQuatf`.
public struct Quatf: Sendable, Equatable {
	public var x: Float
	public var y: Float
	public var z: Float
	public var w: Float

	public static let identity = Quatf()

	public init(x: Float = 0, y: Float = 0, z: Float = 0, w: Float = 1) {
		self.x = x
		self.y = y
		self.z = z
		self.w = w
	}

	public init(_ q: simd_quatf) {
		self.init(x: q.imag.x, y: q.imag.y, z: q.imag.z, w: q.real)
	}

	public var simd: simd_quatf { simd_quatf(ix: x, iy: y, iz: z, r: w) }

	init(_ c: BoilQuatf) { self.init(x: c.x, y: c.y, z: c.z, w: c.w) }
	var raw: BoilQuatf { BoilQuatf(x: x, y: y, z: z, w: w) }
}

/// Double-precision quaternion (`x, y, z, w`) bridged directly to `BoilQuatd`.
public struct Quatd: Sendable, Equatable {
	public var x: Double
	public var y: Double
	public var z: Double
	public var w: Double

	public static let identity = Quatd()

	public init(x: Double = 0, y: Double = 0, z: Double = 0, w: Double = 1) {
		self.x = x
		self.y = y
		self.z = z
		self.w = w
	}

	public init(_ q: simd_quatd) {
		self.init(x: q.imag.x, y: q.imag.y, z: q.imag.z, w: q.real)
	}

	public var simd: simd_quatd { simd_quatd(ix: x, iy: y, iz: z, r: w) }

	init(_ c: BoilQuatd) { self.init(x: c.x, y: c.y, z: c.z, w: c.w) }
	var raw: BoilQuatd { BoilQuatd(x: x, y: y, z: z, w: w) }
}

public extension SIMD3 where Scalar == Float {
	/// Convert a `Boil.Vec3f` into `SIMD3<Float>`.
	init(_ v: Vec3f) { self.init(v.x, v.y, v.z) }
	/// Convert a C `BoilVec3f` into `SIMD3<Float>`.
	init(_ c: BoilVec3f) { self.init(c.x, c.y, c.z) }
	/// Convert to `Boil.Vec3f`.
	var boil: Vec3f { Vec3f(x: x, y: y, z: z) }
}

public extension SIMD3 where Scalar == Double {
	/// Convert a `Boil.Vec3d` into `SIMD3<Double>`.
	init(_ v: Vec3d) { self.init(v.x, v.y, v.z) }
	/// Convert a C `BoilVec3d` into `SIMD3<Double>`.
	init(_ c: BoilVec3d) { self.init(c.x, c.y, c.z) }
	/// Convert to `Boil.Vec3d`.
	var boil: Vec3d { Vec3d(x: x, y: y, z: z) }
}

public extension simd_quatf {
	/// Convert a `Boil.Quatf` into `simd_quatf`.
	init(_ q: Quatf) { self.init(ix: q.x, iy: q.y, iz: q.z, r: q.w) }
	/// Convert a C `BoilQuatf` into `simd_quatf`.
	init(_ c: BoilQuatf) { self.init(ix: c.x, iy: c.y, iz: c.z, r: c.w) }
	/// Convert to `Boil.Quatf`.
	var boil: Quatf { Quatf(x: imag.x, y: imag.y, z: imag.z, w: real) }
}

public extension simd_quatd {
	/// Convert a `Boil.Quatd` into `simd_quatd`.
	init(_ q: Quatd) { self.init(ix: q.x, iy: q.y, iz: q.z, r: q.w) }
	/// Convert a C `BoilQuatd` into `simd_quatd`.
	init(_ c: BoilQuatd) { self.init(ix: c.x, iy: c.y, iz: c.z, r: c.w) }
	/// Convert to `Boil.Quatd`.
	var boil: Quatd { Quatd(x: imag.x, y: imag.y, z: imag.z, w: real) }
}

/// Exact interstellar coordinate: 4096 m integer coarse cell + local residual in `[-2048, 2048)` m.
public struct WorldPos: Sendable, Equatable {
	public static let cellSize: Double = 4096.0
	public static let halfCell: Double = 2048.0
	public static let invCellSize: Double = 1.0 / 4096.0
	public static let origin = WorldPos()

	public var cellX: Int64
	public var cellY: Int64
	public var cellZ: Int64
	public var localX: Double
	public var localY: Double
	public var localZ: Double

	public init(
		cellX: Int64 = 0, cellY: Int64 = 0, cellZ: Int64 = 0,
		localX: Double = 0, localY: Double = 0, localZ: Double = 0
	) {
		self.cellX = cellX
		self.cellY = cellY
		self.cellZ = cellZ
		self.localX = localX
		self.localY = localY
		self.localZ = localZ
		normalize()
	}

	/// Create a canonicalized `WorldPos` from meter coordinates.
	public static func meters(_ x: Double, _ y: Double, _ z: Double) -> WorldPos {
		WorldPos(localX: x, localY: y, localZ: z)
	}

	/// Create a canonicalized `WorldPos` from a `SIMD3<Double>` meter coordinate.
	public static func meters(_ v: SIMD3<Double>) -> WorldPos {
		WorldPos(localX: v.x, localY: v.y, localZ: v.z)
	}

	/// Canonicalize local residuals into `[-2048, 2048)` m matching Boil's C++ `SpacePos`.
	public mutating func normalize() {
		Self.normalizeAxis(&cellX, &localX)
		Self.normalizeAxis(&cellY, &localY)
		Self.normalizeAxis(&cellZ, &localZ)
	}

	/// Return a canonicalized copy of this coordinate.
	public func normalized() -> WorldPos {
		var copy = self
		copy.normalize()
		return copy
	}

	/// Return this position translated by a meter-space offset.
	public func translated(by delta: SIMD3<Double>) -> WorldPos {
		var copy = self
		copy.localX += delta.x
		copy.localY += delta.y
		copy.localZ += delta.z
		copy.normalize()
		return copy
	}

	/// Exact relative vector `self - origin` in meters (`SIMD3<Double>`).
	/// Subtracts integer coarse cells before scaling by 4096 m to preserve sub-millimeter precision.
	public func relativeOffset(from origin: WorldPos) -> SIMD3<Double> {
		let dx = Self.diffCellsToDouble(cellX, origin.cellX) * Self.cellSize + (localX - origin.localX)
		let dy = Self.diffCellsToDouble(cellY, origin.cellY) * Self.cellSize + (localY - origin.localY)
		let dz = Self.diffCellsToDouble(cellZ, origin.cellZ) * Self.cellSize + (localZ - origin.localZ)
		return SIMD3<Double>(dx, dy, dz)
	}

	/// Exact camera-relative offset `self - origin` cast to `SIMD3<Float>` for Metal rendering.
	/// Specify the return type (e.g. `let rel: SIMD3<Float> = pos.relativeOffset(from: cam)`).
	public func relativeOffset(from origin: WorldPos) -> SIMD3<Float> {
		let delta: SIMD3<Double> = relativeOffset(from: origin)
		return SIMD3<Float>(Float(delta.x), Float(delta.y), Float(delta.z))
	}

	/// Convert to an absolute `SIMD3<Double>` position in meters (may lose precision at interstellar scales).
	public func toSIMD3Double() -> SIMD3<Double> {
		SIMD3<Double>(
			Double(cellX) * Self.cellSize + localX,
			Double(cellY) * Self.cellSize + localY,
			Double(cellZ) * Self.cellSize + localZ
		)
	}

	private static func normalizeAxis(_ cell: inout Int64, _ local: inout Double) {
		guard local.isFinite else { return }
		if local >= halfCell || local < -halfCell {
			let shift = floor((local + halfCell) * invCellSize)
			guard shift.isFinite, abs(shift) < 9.0e18 else { return }
			let dc = Int64(shift)
			let (nextCell, overflow) = cell.addingReportingOverflow(dc)
			guard !overflow else { return }
			cell = nextCell
			local -= Double(dc) * cellSize
		}
	}

	private static func diffCellsToDouble(_ a: Int64, _ b: Int64) -> Double {
		let (diff, overflow) = a.subtractingReportingOverflow(b)
		if overflow {
			return Double(a) - Double(b)
		}
		return Double(diff)
	}

	init(_ c: BoilWorldPos) {
		self.cellX = c.cell_x
		self.cellY = c.cell_y
		self.cellZ = c.cell_z
		self.localX = c.local_x
		self.localY = c.local_y
		self.localZ = c.local_z
	}

	var raw: BoilWorldPos {
		BoilWorldPos(
			cell_x: cellX, cell_y: cellY, cell_z: cellZ,
			local_x: localX, local_y: localY, local_z: localZ
		)
	}
}

/// Rigid pose with interstellar-scale position and double-precision orientation.
public struct WorldPose: Sendable, Equatable {
	public var position: WorldPos
	public var rotation: Quatd

	public static let identity = WorldPose()

	public init(position: WorldPos = .origin, rotation: Quatd = .identity) {
		self.position = position
		self.rotation = rotation
	}

	init(_ c: BoilWorldPose) {
		self.init(position: WorldPos(c.position), rotation: Quatd(c.rotation))
	}

	var raw: BoilWorldPose {
		BoilWorldPose(position: position.raw, rotation: rotation.raw)
	}
}

/// Runtime power/scheduling profile mirroring `BoilPowerProfile`.
public enum PowerProfile: UInt32, Sendable {
	case performance = 0
	case balanced = 1
	case batterySaver = 2
	case cpuOnly = 3

	var raw: BoilPowerProfile { BoilPowerProfile(rawValue: rawValue) }
}

/// Device thermal pressure level mirroring `boil::ThermalState`.
public enum ThermalState: UInt8, Sendable {
	case nominal = 0
	case fair = 1
	case serious = 2
	case critical = 3
}

/// Rigid body motion integration class mirroring `BoilMotionType`.
public enum MotionType: UInt32, Sendable {
	case `static` = 0
	case kinematic = 1
	case dynamic = 2

	var raw: BoilMotionType { BoilMotionType(rawValue: rawValue) }
}

/// Continuous collision detection quality mirroring `BoilMotionQuality`.
public enum MotionQuality: UInt32, Sendable {
	case discrete = 0
	case linearCast = 1

	var raw: BoilMotionQuality { BoilMotionQuality(rawValue: rawValue) }
}

/// Runtime shape discriminant reported in `BoilBodyRenderInstance.shape_kind`.
public enum ShapeKind: UInt32, Sendable {
	case empty = 0
	case sphere = 1
	case box = 2
	case capsule = 3
	case taperedCapsule = 4
	case cylinder = 5
	case taperedCylinder = 6
	case triangle = 7
	case plane = 8
	case convexHull = 9
	case triangleMesh = 10
	case compound = 11
	case heightField = 12
	case sdfVolume = 13
	case scaled = 14
	case transformed = 15
	case offsetCom = 16
	case sphericalTerrain = 17
}

/// Rigid body degree-of-freedom mask (bit = 1 means FREE; distinct from `JointDofLockMask` where bit = 1 means LOCKED).
public struct DofMask: OptionSet, Sendable {
	public let rawValue: UInt8

	public init(rawValue: UInt8) { self.rawValue = rawValue }

	public static let tx = DofMask(rawValue: 1 << 0)
	public static let ty = DofMask(rawValue: 1 << 1)
	public static let tz = DofMask(rawValue: 1 << 2)
	public static let rx = DofMask(rawValue: 1 << 3)
	public static let ry = DofMask(rawValue: 1 << 4)
	public static let rz = DofMask(rawValue: 1 << 5)
	public static let all = DofMask(rawValue: 0x3F)
	public static let plane2D: DofMask = [.tx, .ty, .rz]
}

/// World creation descriptor mirroring `BoilWorldDesc`.
public struct WorldDesc: Sendable {
	public var maxBodies: UInt32
	public var maxContacts: UInt32
	public var workerThreads: UInt32
	public var powerProfile: PowerProfile
	public var enableMetalGPU: Bool
	public var gpuRenderActive: Bool
	public var metallibPath: String?
	public var uniformGravity: Vec3d

	public init(
		maxBodies: UInt32 = 65_536,
		maxContacts: UInt32 = 131_072,
		workerThreads: UInt32 = 0,
		powerProfile: PowerProfile = .balanced,
		enableMetalGPU: Bool = true,
		gpuRenderActive: Bool = false,
		metallibPath: String? = nil,
		uniformGravity: Vec3d = Vec3d(x: 0, y: -9.80665, z: 0)
	) {
		self.maxBodies = maxBodies
		self.maxContacts = maxContacts
		self.workerThreads = workerThreads
		self.powerProfile = powerProfile
		self.enableMetalGPU = enableMetalGPU
		self.gpuRenderActive = gpuRenderActive
		self.metallibPath = metallibPath
		self.uniformGravity = uniformGravity
	}
}

/// Per-step timing and utilization snapshot returned by `BoilWorld.telemetry()`.
public struct Telemetry: Sendable {
	public let stepTimeUs: Double
	public let broadphaseUs: Double
	public let narrowphaseUs: Double
	public let solverUs: Double
	public let softUs: Double
	public let fluidUs: Double
	public let terrainUs: Double
	public let activeBodies: UInt32
	public let activeIslands: UInt32
	public let contacts: UInt32
	public let gpuDispatches: UInt32
	public let thermalState: ThermalState
	public let lowPowerMode: Bool
}

/// Apple Silicon Metal 4 device capability report returned by `BoilWorld.gpuDeviceInfo()`.
public struct GpuDeviceInfo: Sendable {
	public let deviceName: String
	public let recommendedMaxWorkingSetBytes: UInt64
	public let maxThreadsPerThreadgroup: UInt32
	public let unifiedMemory: Bool
	public let supportsMetal4: Bool
	public let usingMetal4Path: Bool
	public let supportsApple9: Bool
	public let libraryLoaded: Bool
}

/// Single-writer physics universe wrapping the Boil C11 ABI v2 runtime.
///
/// `BoilWorld` is intentionally **not** `Sendable`: confine all mutations and simulation steps
/// to a single owning actor or thread, and export compact snapshots for Metal 4 rendering.
public final class BoilWorld {
	internal var ptr: OpaquePointer?

	/// Compiled C11 ABI version reported by `libboil`.
	public static var abiVersion: UInt32 { boil_c_abi_version() }

	/// Create a new physics world using C descriptor defaults overridden by `desc`.
	public init(desc: WorldDesc = WorldDesc()) throws(BoilError) {
		var c = boil_world_desc_default()
		c.max_bodies = desc.maxBodies
		c.max_contacts = desc.maxContacts
		c.worker_threads = desc.workerThreads
		c.power_profile = desc.powerProfile.raw
		c.enable_metal_gpu = desc.enableMetalGPU
		c.gpu_render_active = desc.gpuRenderActive
		c.uniform_gravity = desc.uniformGravity.raw
		var created: OpaquePointer?
		let st: BoilStatus
		if let path = desc.metallibPath {
			st = path.withCString { cPath in
				c.metallib_path = cPath
				return boil_world_create(&c, &created)
			}
		} else {
			st = boil_world_create(&c, &created)
		}
		try BoilError.check(st)
		self.ptr = created
	}

	deinit {
		boil_world_destroy(ptr)
	}

	/// Advance simulation state by `dt` seconds split across `substeps` deterministic substeps.
	public func step(dt: Double, substeps: UInt32 = 1) throws(BoilError) {
		try BoilError.check(boil_world_step(ptr, dt, substeps))
	}

	/// Update the power/thermal scheduling profile.
	public func setPowerProfile(_ profile: PowerProfile) {
		boil_world_set_power_profile(ptr, profile.raw)
	}

	/// Inform the Metal scheduler whether active GPU rendering is competing for GPU time.
	public func setGpuRenderActive(_ active: Bool) {
		boil_world_set_gpu_render_active(ptr, active)
	}

	/// Total live rigid bodies in the world.
	public var bodyCount: UInt32 { boil_world_body_count(ptr) }

	/// Currently awake/active rigid bodies in the world.
	public var activeBodyCount: UInt32 { boil_world_active_body_count(ptr) }

	/// Total completed simulation steps executed by this world.
	public var stepCount: UInt64 { boil_world_step_count(ptr) }

	/// Deterministic hash of the current simulation state.
	public var stateHash: UInt64 { boil_world_state_hash(ptr) }

	/// Fetch per-step timing, contact, island, GPU, and thermal telemetry.
	public func telemetry() throws(BoilError) -> Telemetry {
		var t = BoilTelemetry()
		try BoilError.check(boil_world_telemetry(ptr, &t))
		return Telemetry(
			stepTimeUs: t.step_time_us,
			broadphaseUs: t.broadphase_us,
			narrowphaseUs: t.narrowphase_us,
			solverUs: t.solver_us,
			softUs: t.soft_us,
			fluidUs: t.fluid_us,
			terrainUs: t.terrain_us,
			activeBodies: t.active_bodies,
			activeIslands: t.active_islands,
			contacts: t.contacts,
			gpuDispatches: t.gpu_dispatches,
			thermalState: ThermalState(rawValue: t.thermal_state) ?? .nominal,
			lowPowerMode: t.low_power_mode
		)
	}

	/// Query whether the Metal GPU backend is initialized and `boil.metallib` is loaded.
	public func gpuStatus() throws(BoilError) -> (metalReady: Bool, libraryLoaded: Bool) {
		var ready = false
		var loaded = false
		try BoilError.check(boil_world_get_gpu_status(ptr, &ready, &loaded))
		return (metalReady: ready, libraryLoaded: loaded)
	}

	/// Query Apple Silicon Metal 4 device properties and active backend flags.
	public func gpuDeviceInfo() throws(BoilError) -> GpuDeviceInfo {
		var info = BoilGpuDeviceInfo()
		try BoilError.check(boil_world_get_gpu_info(ptr, &info))
		let name = withUnsafeBytes(of: info.device_name) { raw in
			let prefix = raw.prefix(while: { $0 != 0 })
			return String(decoding: prefix, as: UTF8.self)
		}
		return GpuDeviceInfo(
			deviceName: name,
			recommendedMaxWorkingSetBytes: info.recommended_max_working_set_bytes,
			maxThreadsPerThreadgroup: info.max_threads_per_threadgroup,
			unifiedMemory: info.unified_memory,
			supportsMetal4: info.supports_metal4,
			usingMetal4Path: info.using_metal4_path,
			supportsApple9: info.supports_apple9,
			libraryLoaded: info.library_loaded
		)
	}

	/// Rebuild/tighten broadphase acceleration structures after bulk insertions.
	public func optimizeBroadphase() {
		boil_world_optimize_broadphase(ptr)
	}

	/// Serialize a deterministic binary world checkpoint.
	public func exportCheckpoint() throws(BoilError) -> Data {
		var needed: UInt32 = 0
		try BoilError.check(boil_world_export_checkpoint(ptr, nil, 0, &needed))
		if needed == 0 { return Data() }
		var data = Data(count: Int(needed))
		var written: UInt32 = 0
		let st = data.withUnsafeMutableBytes { raw in
			let bytes = raw.bindMemory(to: UInt8.self)
			return boil_world_export_checkpoint(ptr, bytes.baseAddress, needed, &written)
		}
		try BoilError.check(st)
		let count = min(Int(written), data.count)
		if count != data.count {
			data.removeSubrange(count..<data.count)
		}
		return data
	}

	/// Restore world state from a binary checkpoint created by `exportCheckpoint()`.
	public func importCheckpoint(_ data: Data) throws(BoilError) {
		guard !data.isEmpty, data.count <= Int(UInt32.max) else {
			throw .invalidArgument
		}
		let st = data.withUnsafeBytes { raw in
			let bytes = raw.bindMemory(to: UInt8.self)
			return boil_world_import_checkpoint(ptr, bytes.baseAddress, UInt32(bytes.count))
		}
		try BoilError.check(st)
	}

	/// Drain pending contact events from the world. Pass `maxEvents` to bound allocation,
	/// or `nil` to drain all currently buffered contact events.
	public func drainContacts(maxEvents: UInt32? = nil) throws(BoilError) -> [ContactEvent] {
		let capacity: UInt32
		if let maxEvents {
			capacity = maxEvents
		} else {
			var pending: UInt32 = 0
			try BoilError.check(boil_world_drain_contacts(ptr, nil, 0, &pending))
			capacity = pending
		}
		if capacity == 0 { return [] }
		var raw = [BoilContactEvent](repeating: BoilContactEvent(), count: Int(capacity))
		var count: UInt32 = 0
		let st = raw.withUnsafeMutableBufferPointer { buf in
			boil_world_drain_contacts(ptr, buf.baseAddress, capacity, &count)
		}
		try BoilError.check(st)
		let n = min(Int(count), raw.count)
		return raw.prefix(n).map(ContactEvent.init)
	}
}

/// Locates Boil's precompiled `boil.metallib` across bundle, environment, XCFramework, and build paths.
public enum BoilMetallibLocator {
	private static let relativeCandidates: [String] = {
		#if os(iOS)
		#if targetEnvironment(simulator)
		return [
			"dist/Boil.xcframework/ios-arm64-simulator/boil.metallib",
			"dist/Boil.xcframework/ios-arm64/boil.metallib",
			"dist/boil.metallib",
			".build/cmake-release/boil.metallib",
			".build/release/boil.metallib",
		]
		#else
		return [
			"dist/Boil.xcframework/ios-arm64/boil.metallib",
			"dist/boil.metallib",
			".build/cmake-release/boil.metallib",
			".build/release/boil.metallib",
		]
		#endif
		#else
		return [
			"dist/Boil.xcframework/macos-arm64/boil.metallib",
			"dist/boil.metallib",
			".build/cmake-release/boil.metallib",
			".build/release/boil.metallib",
		]
		#endif
	}()

	public static func locate(explicitPath: String? = nil) -> String? {
		let fm = FileManager.default
		if let explicitPath, !explicitPath.isEmpty, fm.isReadableFile(atPath: explicitPath) {
			return explicitPath
		}
		if let envPath = ProcessInfo.processInfo.environment["BOIL_METALLIB_PATH"],
			!envPath.isEmpty, fm.isReadableFile(atPath: envPath)
		{
			return envPath
		}
		if let bundled = Bundle.main.url(forResource: "boil", withExtension: "metallib")?.path,
			fm.isReadableFile(atPath: bundled)
		{
			return bundled
		}

		var roots: [URL] = [URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)]
		roots.append(Bundle.main.bundleURL)
		if let arg0 = ProcessInfo.processInfo.arguments.first, !arg0.isEmpty {
			let execURL = URL(fileURLWithPath: arg0).standardizedFileURL
			roots.append(execURL.deletingLastPathComponent())
		}

		for root in roots {
			var cursor = root.standardizedFileURL
			for _ in 0..<7 {
				for rel in relativeCandidates {
					let candidate = cursor.appendingPathComponent(rel).path
					if fm.isReadableFile(atPath: candidate) {
						return candidate
					}
				}
				let parent = cursor.deletingLastPathComponent()
				if parent.path == cursor.path { break }
				cursor = parent
			}
		}
		return nil
	}
}

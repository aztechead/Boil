// Boil Physics Engine — Pure Metal 4+ Scene Renderer & Compute Interop Harness
// SPDX-License-Identifier: MIT

import Boil
import BoilC
import Foundation
import Metal
import QuartzCore
import simd

/// Colored 3D line segment rendered by the Metal 4 line pipeline.
public struct Metal4DebugLine: Sendable {
	public var start: SIMD3<Float>
	public var end: SIMD3<Float>
	public var color: SIMD4<Float>

	public init(start: SIMD3<Float>, end: SIMD3<Float>, color: SIMD4<Float>) {
		self.start = start
		self.end = end
		self.color = color
	}
}

/// Deformable indexed triangle mesh (e.g. soft cloth or FEM boundary surface).
public struct Metal4DynamicMeshSubmission: Sendable {
	public var origin: WorldPos
	public var vertices: [SIMD3<Float>]
	public var indices: [UInt32]
	public var baseColor: SIMD4<Float>
	public var vertexColors: [SIMD4<Float>]?

	public init(
		origin: WorldPos = .origin,
		vertices: [SIMD3<Float>],
		indices: [UInt32],
		baseColor: SIMD4<Float> = SIMD4<Float>(0.78, 0.48, 0.34, 1.0),
		vertexColors: [SIMD4<Float>]? = nil
	) {
		self.origin = origin
		self.vertices = vertices
		self.indices = indices
		self.baseColor = baseColor
		self.vertexColors = vertexColors
	}
}

/// Line-list or strand-strip geometry (e.g. Cosserat hair strands, tearing cloth edges, cables).
public struct Metal4PolylineSubmission: Sendable {
	public var origin: WorldPos
	public var vertices: [SIMD3<Float>]
	public var edgeIndices: [UInt32]?
	public var strandOffsets: [UInt32]?
	public var color: SIMD4<Float>

	public init(
		origin: WorldPos = .origin,
		vertices: [SIMD3<Float>],
		edgeIndices: [UInt32]? = nil,
		strandOffsets: [UInt32]? = nil,
		color: SIMD4<Float> = SIMD4<Float>(0.92, 0.84, 0.56, 1.0)
	) {
		self.origin = origin
		self.vertices = vertices
		self.edgeIndices = edgeIndices
		self.strandOffsets = strandOffsets
		self.color = color
	}
}

/// Planar heightfield overlay synced via `BoilWorld.copyTerrainHeights` only when revision changes.
public struct Metal4TerrainOverlay: Sendable {
	public var terrainHandle: Handle
	public var tintColor: SIMD4<Float>

	public init(
		terrainHandle: Handle,
		tintColor: SIMD4<Float> = SIMD4<Float>(0.50, 0.46, 0.38, 1.0)
	) {
		self.terrainHandle = terrainHandle
		self.tintColor = tintColor
	}
}

/// Shallow-water heightfield overlay synced via `BoilWorld.copyWaterSurface` every frame.
public struct Metal4WaterOverlay: Sendable {
	public var waterHandle: Handle
	public var tintColor: SIMD4<Float>
	public var useDirect3DGpuVelocity: Bool

	public init(
		waterHandle: Handle,
		tintColor: SIMD4<Float> = SIMD4<Float>(0.10, 0.44, 0.68, 0.78),
		useDirect3DGpuVelocity: Bool = true
	) {
		self.waterHandle = waterHandle
		self.tintColor = tintColor
		self.useDirect3DGpuVelocity = useDirect3DGpuVelocity
	}
}

/// Complete per-frame render input consumed by `Metal4SceneRenderer`.
public struct Metal4FrameDescriptor: Sendable {
	public var camera: FloatingOriginCamera
	public var clearColor: SIMD4<Double>
	public var terrains: [Metal4TerrainOverlay]
	public var waters: [Metal4WaterOverlay]
	public var dynamicMeshes: [Metal4DynamicMeshSubmission]
	public var polylines: [Metal4PolylineSubmission]
	public var debugLines: [Metal4DebugLine]
	public var activeBodiesOnly: Bool
	public var timeSeconds: Float
	public var lightDir: SIMD3<Float>
	public var planeGridScale: Float
	public var interpolationAlpha: Float

	public init(
		camera: FloatingOriginCamera = FloatingOriginCamera(),
		clearColor: SIMD4<Double> = SIMD4<Double>(0.06, 0.08, 0.12, 1.0),
		terrains: [Metal4TerrainOverlay] = [],
		waters: [Metal4WaterOverlay] = [],
		dynamicMeshes: [Metal4DynamicMeshSubmission] = [],
		polylines: [Metal4PolylineSubmission] = [],
		debugLines: [Metal4DebugLine] = [],
		activeBodiesOnly: Bool = false,
		timeSeconds: Float = 0,
		lightDir: SIMD3<Float> = simd_normalize(SIMD3<Float>(0.55, 0.82, 0.38)),
		planeGridScale: Float = 2.0,
		interpolationAlpha: Float = 1.0
	) {
		self.camera = camera
		self.clearColor = clearColor
		self.terrains = terrains
		self.waters = waters
		self.dynamicMeshes = dynamicMeshes
		self.polylines = polylines
		self.debugLines = debugLines
		self.activeBodiesOnly = activeBodiesOnly
		self.timeSeconds = timeSeconds
		self.lightDir = lightDir
		self.planeGridScale = planeGridScale
		self.interpolationAlpha = interpolationAlpha
	}
}

/// Per-frame GPU execution and geometry submission statistics.
public struct Metal4RenderStats: Sendable {
	public var gpuTimeMs: Double
	public var instanceCount: Int
	public var terrainVertexCount: Int
	public var waterVertexCount: Int
	public var dynamicTriangleCount: Int
	public var lineCount: Int
	public var computeDispatched: Bool
	public var usedDirectGpuBuffer: Bool
	public var waitedOnBoilSyncEvent: Bool
	public var lastGpuError: String?

	public init(
		gpuTimeMs: Double = 0,
		instanceCount: Int = 0,
		terrainVertexCount: Int = 0,
		waterVertexCount: Int = 0,
		dynamicTriangleCount: Int = 0,
		lineCount: Int = 0,
		computeDispatched: Bool = false,
		usedDirectGpuBuffer: Bool = false,
		waitedOnBoilSyncEvent: Bool = false,
		lastGpuError: String? = nil
	) {
		self.gpuTimeMs = gpuTimeMs
		self.instanceCount = instanceCount
		self.terrainVertexCount = terrainVertexCount
		self.waterVertexCount = waterVertexCount
		self.dynamicTriangleCount = dynamicTriangleCount
		self.lineCount = lineCount
		self.computeDispatched = computeDispatched
		self.usedDirectGpuBuffer = usedDirectGpuBuffer
		self.waitedOnBoilSyncEvent = waitedOnBoilSyncEvent
		self.lastGpuError = lastGpuError
	}
}

/// Offscreen Metal 4 render readback report with pixel diversity diagnostics.
public struct Metal4OffscreenCapture: Sendable {
	public let width: Int
	public let height: Int
	public let stats: Metal4RenderStats
	public let nonBackgroundPixelCount: Int
	public let distinctColorBuckets: Int
	public let meanLuminance: Float
	public let samplePixelRGBA: SIMD4<UInt8>
	/// Optional tightly packed `width * height * 4` RGBA8 pixel buffer when `includePixels: true` is passed.
	public let rgbaPixels: [UInt8]?
}

private enum ShapeBucket: Int, CaseIterable {
	case sphere = 0
	case box = 1
	case capsule = 2
	case cylinder = 3
	case plane = 4
	case fallbackBox = 5

	static func classify(shapeKind: UInt32) -> ShapeBucket {
		switch shapeKind {
		case ShapeKind.sphere.rawValue, ShapeKind.sphericalTerrain.rawValue:
			return .sphere
		case ShapeKind.box.rawValue:
			return .box
		case ShapeKind.capsule.rawValue, ShapeKind.taperedCapsule.rawValue:
			return .capsule
		case ShapeKind.cylinder.rawValue, ShapeKind.taperedCylinder.rawValue:
			return .cylinder
		case ShapeKind.plane.rawValue:
			return .plane
		default:
			return .fallbackBox
		}
	}
}

private struct BucketDrawRange {
	let bucket: ShapeBucket
	let baseInstance: Int
	let count: Int
}

@available(macOS 26.0, iOS 26.0, *)
private final class GridMeshCacheEntry {
	var dimX: UInt32 = 0
	var dimZ: UInt32 = 0
	var lastRevisions: [UInt64] = Array(repeating: .max, count: Metal4DeviceContext.maxFramesInFlight)
	var lastOriginRels: [SIMD3<Float>] = Array(
		repeating: SIMD3<Float>(repeating: .greatestFiniteMagnitude),
		count: Metal4DeviceContext.maxFramesInFlight
	)
	var lastTints: [SIMD4<Float>] = Array(repeating: SIMD4<Float>(repeating: -1), count: Metal4DeviceContext.maxFramesInFlight)
	var scalarBuffers: [(any MTLBuffer)?] = Array(repeating: nil, count: Metal4DeviceContext.maxFramesInFlight)
	var vertexBuffers: [(any MTLBuffer)?] = Array(repeating: nil, count: Metal4DeviceContext.maxFramesInFlight)
	var paramsBuffers: [(any MTLBuffer)?] = Array(repeating: nil, count: Metal4DeviceContext.maxFramesInFlight)
	var externalVelBuffers: [(any MTLBuffer)?] = Array(repeating: nil, count: Metal4DeviceContext.maxFramesInFlight)
	var indexBuffer: (any MTLBuffer)?
	var indexCount: Int = 0
	var vertexCount: Int = 0
	var needsDispatch: [Bool] = Array(repeating: true, count: Metal4DeviceContext.maxFramesInFlight)
}

/// Pure Metal 4+ scene renderer consuming `BoilWorld` via zero-copy unified-memory buffers.
///
/// Uses `MTL4Compiler`, `MTL4ArgumentTable`, `MTL4ComputeCommandEncoder` (compute + readback blit),
/// `MTL4RenderCommandEncoder`, explicit `MTL4` queue barriers, and triple-buffered allocators.
@available(macOS 26.0, iOS 26.0, *)
public final class Metal4SceneRenderer {
	private static let initialInstanceCapacity = 4_096
	private static let initialDynamicVertexCapacity = 16_384
	private static let initialLineVertexCapacity = 16_384
	private static let uniformStride = 256
	private static let uniformSlotCount = 2 // 0 = opaque/rigid/lines, 1 = water

	public let context: Metal4DeviceContext
	public let colorPixelFormat: MTLPixelFormat
	public let depthPixelFormat: MTLPixelFormat

	private let heightfieldComputePSO: any MTLComputePipelineState
	private let rigidPSO: any MTLRenderPipelineState
	private let meshOpaquePSO: any MTLRenderPipelineState
	private let meshWaterPSO: any MTLRenderPipelineState
	private let linePSO: any MTLRenderPipelineState
	private let opaqueDepthState: any MTLDepthStencilState
	private let translucentDepthState: any MTLDepthStencilState

	private let sphereMesh: MeshBufferSet
	private let boxMesh: MeshBufferSet
	private let capsuleMesh: MeshBufferSet
	private let cylinderMesh: MeshBufferSet
	private let planeMesh: MeshBufferSet

	private let computeArgTables: [any MTL4ArgumentTable]
	private let renderArgTables: [any MTL4ArgumentTable]

	private var instanceCapacity: Int
	private var rawInstanceBuffers: [any MTLBuffer]
	private var sortedInstanceBuffers: [any MTLBuffer]
	private var uniformBuffers: [any MTLBuffer]

	private var dynamicVertexCapacity: Int
	private var dynamicVertexBuffers: [any MTLBuffer]
	private var lineVertexCapacity: Int
	private var lineVertexBuffers: [any MTLBuffer]

	private var terrainCache: [Handle: GridMeshCacheEntry] = [:]
	private var waterCache: [Handle: GridMeshCacheEntry] = [:]
	private let externalBufferCache = Metal4ExternalBufferCache()
	private let dummyZeroBuffer: any MTLBuffer
	private var layerDepthTexture: (any MTLTexture)?
	private var offscreenColorTexture: (any MTLTexture)?
	private var offscreenDepthTexture: (any MTLTexture)?
	private var readbackBuffer: (any MTLBuffer)?
	private var readbackCapacity: Int = 0
	private let lastFeedbackBox = Metal4CommitFeedbackBox()
	private var pendingDynamicVertices: [Metal4ColoredVertex] = []
	private var pendingLineVertices: [Metal4LineVertex] = []
	private let bucketScratch = UnsafeMutablePointer<UInt8>.allocate(capacity: 4_096)

	public init(
		context: Metal4DeviceContext,
		colorPixelFormat: MTLPixelFormat = .bgra8Unorm,
		depthPixelFormat: MTLPixelFormat = .depth32Float
	) throws(Metal4Error) {
		precondition(MemoryLayout<BoilBodyRenderInstance>.stride == 80, "BoilBodyRenderInstance must be 80 bytes")
		precondition(MemoryLayout<Metal4ColoredVertex>.stride == 48, "Metal4ColoredVertex must be 48 bytes")
		precondition(MemoryLayout<Metal4LineVertex>.stride == 32, "Metal4LineVertex must be 32 bytes")
		precondition(MemoryLayout<Metal4HeightfieldParams>.stride == 80, "Metal4HeightfieldParams must be 80 bytes")

		self.context = context
		self.colorPixelFormat = colorPixelFormat
		self.depthPixelFormat = depthPixelFormat

		let lib = try Self.compileShaderLibrary(context: context)
		self.heightfieldComputePSO = try Self.makeComputePSO(context: context, library: lib, name: "boil_m4_build_heightfield_mesh")
		self.rigidPSO = try Self.makeRenderPSO(
			context: context, library: lib,
			vertexName: "rigid_vertex", fragmentName: "rigid_fragment",
			colorFormat: colorPixelFormat, blending: false
		)
		self.meshOpaquePSO = try Self.makeRenderPSO(
			context: context, library: lib,
			vertexName: "mesh_vertex", fragmentName: "mesh_fragment",
			colorFormat: colorPixelFormat, blending: false
		)
		self.meshWaterPSO = try Self.makeRenderPSO(
			context: context, library: lib,
			vertexName: "mesh_vertex", fragmentName: "mesh_fragment",
			colorFormat: colorPixelFormat, blending: true
		)
		self.linePSO = try Self.makeRenderPSO(
			context: context, library: lib,
			vertexName: "line_vertex", fragmentName: "line_fragment",
			colorFormat: colorPixelFormat, blending: true
		)

		let opaqueDS = MTLDepthStencilDescriptor()
		opaqueDS.depthCompareFunction = .lessEqual
		opaqueDS.isDepthWriteEnabled = true
		guard let oState = context.device.makeDepthStencilState(descriptor: opaqueDS) else {
			throw .pipelineCreationFailed("Failed to create opaque depth-stencil state")
		}
		self.opaqueDepthState = oState

		let transDS = MTLDepthStencilDescriptor()
		transDS.depthCompareFunction = .lessEqual
		transDS.isDepthWriteEnabled = false
		guard let tState = context.device.makeDepthStencilState(descriptor: transDS) else {
			throw .pipelineCreationFailed("Failed to create translucent depth-stencil state")
		}
		self.translucentDepthState = tState

		self.sphereMesh = try ProceduralMeshes.makeUnitSphere(context: context)
		self.boxMesh = try ProceduralMeshes.makeUnitBox(context: context)
		self.capsuleMesh = try ProceduralMeshes.makeUnitCapsule(context: context)
		self.cylinderMesh = try ProceduralMeshes.makeUnitCylinder(context: context)
		self.planeMesh = try ProceduralMeshes.makeGroundPlane(context: context)

		var cTables: [any MTL4ArgumentTable] = []
		var rTables: [any MTL4ArgumentTable] = []
		var rawInst: [any MTLBuffer] = []
		var sortedInst: [any MTLBuffer] = []
		var uniforms: [any MTLBuffer] = []
		var dynVerts: [any MTLBuffer] = []
		var lineVerts: [any MTLBuffer] = []

		self.instanceCapacity = Self.initialInstanceCapacity
		self.dynamicVertexCapacity = Self.initialDynamicVertexCapacity
		self.lineVertexCapacity = Self.initialLineVertexCapacity

		for slot in 0..<Metal4DeviceContext.maxFramesInFlight {
			cTables.append(try context.makeArgumentTable(maxBuffers: 5, maxTextures: 0, maxSamplers: 0, label: "BoilM4.ComputeArgs.\(slot)"))
			rTables.append(try context.makeArgumentTable(maxBuffers: 4, maxTextures: 0, maxSamplers: 0, label: "BoilM4.RenderArgs.\(slot)"))
			rawInst.append(try context.makeSharedBuffer(
				length: Self.initialInstanceCapacity * MemoryLayout<BoilBodyRenderInstance>.stride,
				label: "BoilM4.RawInstances.\(slot)"
			))
			sortedInst.append(try context.makeSharedBuffer(
				length: Self.initialInstanceCapacity * MemoryLayout<BoilBodyRenderInstance>.stride,
				label: "BoilM4.SortedInstances.\(slot)"
			))
			uniforms.append(try context.makeSharedBuffer(
				length: Self.uniformStride * Self.uniformSlotCount,
				label: "BoilM4.Uniforms.\(slot)"
			))
			dynVerts.append(try context.makeSharedBuffer(
				length: Self.initialDynamicVertexCapacity * MemoryLayout<Metal4ColoredVertex>.stride,
				label: "BoilM4.DynamicVerts.\(slot)"
			))
			lineVerts.append(try context.makeSharedBuffer(
				length: Self.initialLineVertexCapacity * MemoryLayout<Metal4LineVertex>.stride,
				label: "BoilM4.LineVerts.\(slot)"
			))
		}
		let dummy = try context.makeSharedBuffer(length: 64, label: "BoilM4.DummyZero")
		memset(dummy.contents(), 0, dummy.length)
		self.dummyZeroBuffer = dummy
		self.computeArgTables = cTables
		self.renderArgTables = rTables
		self.rawInstanceBuffers = rawInst
		self.sortedInstanceBuffers = sortedInst
		self.uniformBuffers = uniforms
		self.dynamicVertexBuffers = dynVerts
		self.lineVertexBuffers = lineVerts
	}

	deinit {
		try? context.waitIdle()
		externalBufferCache.clear(context: context)
		externalBufferCache.reclaim(context: context)
		context.commitResidencyIfNeeded()
		bucketScratch.deallocate()
	}

	/// Releases cached terrain and water GPU mesh resources cleanly via deferred retirement.
	public func clearCaches() {
		for entry in terrainCache.values { retireGridEntry(entry) }
		for entry in waterCache.values { retireGridEntry(entry) }
		terrainCache.removeAll()
		waterCache.removeAll()
		externalBufferCache.clear(context: context)
		context.reclaimRetiredResources()
	}

	/// Synchronizes `BoilWorld` state into unified-memory buffers and encodes compute + barrier + render passes.
	@discardableResult
	public func syncAndEncode(
		world: BoilWorld,
		frame: Metal4FrameDescriptor,
		colorTexture: any MTLTexture,
		depthTexture: any MTLTexture,
		viewportSize: SIMD2<Int>,
		commandBuffer: any MTL4CommandBuffer,
		slot slotIndex: Int,
		poseInterpolator: PoseInterpolator? = nil
	) throws(Metal4Error) -> Metal4RenderStats {
		context.reclaimRetiredResources()
		let slot = slotIndex % Metal4DeviceContext.maxFramesInFlight
		let width = max(viewportSize.x, 1)
		let height = max(viewportSize.y, 1)
		let aspect = Float(width) / Float(height)

		let viewProj = frame.camera.viewProjectionMatrix(aspect: aspect)
		let eyePos = frame.camera.eyePositionRelativeToOrigin()
		let lightDir = simd_length(frame.lightDir) > 1.0e-5 ? simd_normalize(frame.lightDir) : SIMD3<Float>(0.55, 0.82, 0.38)
		writeUniforms(slot: slot, index: 0, Metal4FrameUniforms(
			viewProj: viewProj, eyePos: eyePos, lightDir: lightDir,
			params: SIMD4<Float>(frame.timeSeconds, 0.0, frame.planeGridScale, 0.0)
		))
		writeUniforms(slot: slot, index: 1, Metal4FrameUniforms(
			viewProj: viewProj, eyePos: eyePos, lightDir: lightDir,
			params: SIMD4<Float>(frame.timeSeconds, 1.0, frame.planeGridScale, 0.0)
		))

		let (instanceCount, drawRanges) = try snapshotAndBucketInstances(
			world: world, frame: frame, slot: slot, poseInterpolator: poseInterpolator
		)
		let (terrainEntries, terrainVerts) = try syncTerrains(world: world, frame: frame, slot: slot)
		let (waterEntries, waterVerts, usedDirectGpuBuffer) = try syncWaters(world: world, frame: frame, slot: slot)
		let dynamicVertCount = try uploadDynamicMeshes(frame: frame, slot: slot)
		let lineVertCount = try uploadLines(frame: frame, slot: slot)

		var computeDispatched = false
		let computeJobs = terrainEntries.filter { $0.needsDispatch[slot] } + waterEntries.filter { $0.needsDispatch[slot] }
		if !computeJobs.isEmpty {
			guard let computeEnc = commandBuffer.makeComputeCommandEncoder() else {
				throw .encoderCreationFailed
			}
			computeEnc.label = "BoilM4.HeightfieldCompute"
			computeEnc.setComputePipelineState(heightfieldComputePSO)
			let cTable = computeArgTables[slot]
			for entry in computeJobs {
				guard let sBuf = entry.scalarBuffers[slot],
					let vBuf = entry.vertexBuffers[slot],
					let pBuf = entry.paramsBuffers[slot] else { continue }
				let velBuf = entry.externalVelBuffers[slot] ?? dummyZeroBuffer
				cTable.setAddress(sBuf.gpuAddress, index: 0)
				cTable.setAddress(vBuf.gpuAddress, index: 1)
				cTable.setAddress(pBuf.gpuAddress, index: 2)
				cTable.setAddress(velBuf.gpuAddress, index: 3)
				computeEnc.setArgumentTable(cTable)
				let tg = MTLSize(width: 8, height: 8, depth: 1)
				let grid = MTLSize(width: Int(entry.dimX), height: Int(entry.dimZ), depth: 1)
				computeEnc.dispatchThreads(threadsPerGrid: grid, threadsPerThreadgroup: tg)
				entry.needsDispatch[slot] = false
			}
			computeEnc.barrier(afterStages: .dispatch, beforeQueueStages: .vertex)
			computeEnc.endEncoding()
			computeDispatched = true
		}

		let rpd = MTL4RenderPassDescriptor()
		rpd.colorAttachments[0].texture = colorTexture
		rpd.colorAttachments[0].loadAction = .clear
		rpd.colorAttachments[0].storeAction = .store
		rpd.colorAttachments[0].clearColor = MTLClearColor(
			red: frame.clearColor.x, green: frame.clearColor.y, blue: frame.clearColor.z, alpha: frame.clearColor.w
		)
		rpd.depthAttachment.texture = depthTexture
		rpd.depthAttachment.loadAction = .clear
		rpd.depthAttachment.storeAction = .dontCare
		rpd.depthAttachment.clearDepth = 1.0

		guard let renderEnc = commandBuffer.makeRenderCommandEncoder(descriptor: rpd, options: []) else {
			throw .encoderCreationFailed
		}
		renderEnc.label = "BoilM4.ScenePass"
		if computeDispatched {
			renderEnc.barrier(afterQueueStages: .dispatch, beforeStages: .vertex)
		}
		renderEnc.setViewport(MTLViewport(originX: 0, originY: 0, width: Double(width), height: Double(height), znear: 0.0, zfar: 1.0))
		renderEnc.setScissorRect(MTLScissorRect(x: 0, y: 0, width: width, height: height))

		let rTable = renderArgTables[slot]
		let opaqueUniformAddr = uniformBuffers[slot].gpuAddress
		let waterUniformAddr = opaqueUniformAddr + UInt64(Self.uniformStride)

		// 1. Opaque terrain heightfields.
		if !terrainEntries.isEmpty {
			renderEnc.setRenderPipelineState(meshOpaquePSO)
			renderEnc.setDepthStencilState(opaqueDepthState)
			renderEnc.setCullMode(.none)
			rTable.setAddress(opaqueUniformAddr, index: 1)
			for entry in terrainEntries {
				guard let vBuf = entry.vertexBuffers[slot], let iBuf = entry.indexBuffer, entry.indexCount > 0 else { continue }
				rTable.setAddress(vBuf.gpuAddress, index: 0)
				renderEnc.setArgumentTable(rTable, stages: [.vertex, .fragment])
				renderEnc.drawIndexedPrimitives(
					primitiveType: .triangle, indexCount: entry.indexCount, indexType: .uint32,
					indexBuffer: iBuf.gpuAddress, indexBufferLength: iBuf.length
				)
			}
		}

		// 2. Instanced rigid bodies grouped by shape bucket.
		if instanceCount > 0 {
			renderEnc.setRenderPipelineState(rigidPSO)
			renderEnc.setDepthStencilState(opaqueDepthState)
			rTable.setAddress(sortedInstanceBuffers[slot].gpuAddress, index: 1)
			rTable.setAddress(opaqueUniformAddr, index: 2)
			for range in drawRanges {
				let mesh = meshForBucket(range.bucket)
				renderEnc.setCullMode(range.bucket == .plane ? .none : .back)
				renderEnc.setFrontFacing(.counterClockwise)
				rTable.setAddress(mesh.vertexBuffer.gpuAddress, index: 0)
				renderEnc.setArgumentTable(rTable, stages: [.vertex, .fragment])
				renderEnc.drawIndexedPrimitives(
					primitiveType: .triangle, indexCount: mesh.indexCount, indexType: .uint32,
					indexBuffer: mesh.indexBuffer.gpuAddress, indexBufferLength: mesh.indexBuffer.length,
					instanceCount: range.count, baseVertex: 0, baseInstance: range.baseInstance
				)
			}
		}

		// 3. Dynamic deformable cloth / FEM surface meshes.
		if dynamicVertCount > 0 {
			renderEnc.setRenderPipelineState(meshOpaquePSO)
			renderEnc.setDepthStencilState(opaqueDepthState)
			renderEnc.setCullMode(.none)
			rTable.setAddress(dynamicVertexBuffers[slot].gpuAddress, index: 0)
			rTable.setAddress(opaqueUniformAddr, index: 1)
			renderEnc.setArgumentTable(rTable, stages: [.vertex, .fragment])
			renderEnc.drawPrimitives(primitiveType: .triangle, vertexStart: 0, vertexCount: dynamicVertCount)
		}

		// 4. Translucent shallow-water grids.
		if !waterEntries.isEmpty {
			renderEnc.setRenderPipelineState(meshWaterPSO)
			renderEnc.setDepthStencilState(translucentDepthState)
			renderEnc.setCullMode(.none)
			rTable.setAddress(waterUniformAddr, index: 1)
			for entry in waterEntries {
				guard let vBuf = entry.vertexBuffers[slot], let iBuf = entry.indexBuffer, entry.indexCount > 0 else { continue }
				rTable.setAddress(vBuf.gpuAddress, index: 0)
				renderEnc.setArgumentTable(rTable, stages: [.vertex, .fragment])
				renderEnc.drawIndexedPrimitives(
					primitiveType: .triangle, indexCount: entry.indexCount, indexType: .uint32,
					indexBuffer: iBuf.gpuAddress, indexBufferLength: iBuf.length
				)
			}
		}

		// 5. Hair strands, tearing edges, raycasts, and vector lines.
		if lineVertCount > 0 {
			renderEnc.setRenderPipelineState(linePSO)
			renderEnc.setDepthStencilState(translucentDepthState)
			rTable.setAddress(lineVertexBuffers[slot].gpuAddress, index: 0)
			rTable.setAddress(opaqueUniformAddr, index: 1)
			renderEnc.setArgumentTable(rTable, stages: [.vertex, .fragment])
			renderEnc.drawPrimitives(primitiveType: .line, vertexStart: 0, vertexCount: lineVertCount)
		}

		renderEnc.endEncoding()

		let feedback = lastFeedbackBox.snapshot()
		return Metal4RenderStats(
			gpuTimeMs: feedback.gpuDurationMs,
			instanceCount: instanceCount,
			terrainVertexCount: terrainVerts,
			waterVertexCount: waterVerts,
			dynamicTriangleCount: dynamicVertCount / 3,
			lineCount: lineVertCount / 2,
			computeDispatched: computeDispatched,
			usedDirectGpuBuffer: usedDirectGpuBuffer,
			waitedOnBoilSyncEvent: false,
			lastGpuError: feedback.errorMessage
		)
	}

	/// Renders an interactive frame straight to a `CAMetalLayer` using pure Metal 4 presentation order.
	@discardableResult
	public func renderToLayer(
		_ layer: CAMetalLayer,
		world: BoilWorld,
		frame: Metal4FrameDescriptor,
		poseInterpolator: PoseInterpolator? = nil
	) throws(Metal4Error) -> Metal4RenderStats {
		if let err = lastFeedbackBox.takeError() {
			throw .gpuExecutionFailed(err)
		}
		try context.attachLayerResidencySet(layer)
		let slot = Int(context.frameIndex % UInt64(Metal4DeviceContext.maxFramesInFlight))
		try context.waitForSlot(slot)
		context.reclaimRetiredResources()

		guard let drawable = layer.nextDrawable() else {
			return Metal4RenderStats(gpuTimeMs: lastFeedbackBox.snapshot().gpuDurationMs)
		}
		let w = drawable.texture.width
		let h = drawable.texture.height
		let depthTex = try ensureDepthTexture(existing: &layerDepthTexture, width: w, height: h, label: "BoilM4.LayerDepth")

		let allocator = context.allocators[slot]
		allocator.reset()
		let cb = context.commandBuffer
		cb.beginCommandBuffer(allocator: allocator)
		cb.useResidencySet(context.residencySet)

		var stats = try syncAndEncode(
			world: world, frame: frame,
			colorTexture: drawable.texture, depthTexture: depthTex,
			viewportSize: SIMD2<Int>(w, h), commandBuffer: cb, slot: slot,
			poseInterpolator: poseInterpolator
		)
		cb.endCommandBuffer()
		context.commitResidencyIfNeeded()

		let feedbackBox = lastFeedbackBox
		let commitOptions = MTL4CommitOptions()
		commitOptions.addFeedbackHandler { feedback in
			feedbackBox.record(error: feedback.error, start: feedback.gpuStartTime, end: feedback.gpuEndTime)
		}

		let shouldSyncBoil = (stats.usedDirectGpuBuffer || world.isAsyncGpuStepEnabled) && context.matchesWorldDevice(world)
		if shouldSyncBoil, let sync = Metal4GpuSyncBridge.boilSyncEvent(for: world) {
			context.queue.waitForEvent(sync.event, value: sync.value)
			stats.waitedOnBoilSyncEvent = true
		}

		context.queue.waitForDrawable(drawable)
		context.queue.commit([cb], options: commitOptions)
		context.queue.signalDrawable(drawable)
		context.recordSlotSignal(slot: slot)
		if shouldSyncBoil {
			Metal4GpuSyncBridge.recordRenderReadFence(on: world, event: context.frameEvent, value: context.frameIndex)
		}
		drawable.present()
		return stats
	}

	/// Renders offscreen, reads back RGBA pixels via `MTL4ComputeCommandEncoder`, and returns metrics.
	public func renderOffscreen(
		world: BoilWorld,
		frame: Metal4FrameDescriptor,
		width: Int,
		height: Int,
		includePixels: Bool = false,
		poseInterpolator: PoseInterpolator? = nil
	) throws(Metal4Error) -> Metal4OffscreenCapture {
		let w = max(width, 1)
		let h = max(height, 1)
		let slot = Int(context.frameIndex % UInt64(Metal4DeviceContext.maxFramesInFlight))
		try context.waitForSlot(slot)
		context.reclaimRetiredResources()

		let colorTex = try ensureColorTexture(width: w, height: h)
		let depthTex = try ensureDepthTexture(existing: &offscreenDepthTexture, width: w, height: h, label: "BoilM4.OffscreenDepth")
		let bytesPerRow = ((w * 4) + 255) & ~255
		let totalBytes = bytesPerRow * h
		let readback = try ensureReadbackBuffer(byteCount: totalBytes)

		let allocator = context.allocators[slot]
		allocator.reset()
		let cb = context.commandBuffer
		cb.beginCommandBuffer(allocator: allocator)
		cb.useResidencySet(context.residencySet)

		var stats = try syncAndEncode(
			world: world, frame: frame,
			colorTexture: colorTex, depthTexture: depthTex,
			viewportSize: SIMD2<Int>(w, h), commandBuffer: cb, slot: slot,
			poseInterpolator: poseInterpolator
		)

		guard let blitEnc = cb.makeComputeCommandEncoder() else {
			throw .encoderCreationFailed
		}
		blitEnc.label = "BoilM4.OffscreenReadback"
		blitEnc.barrier(afterQueueStages: .fragment, beforeStages: .blit)
		blitEnc.copy(
			sourceTexture: colorTex, sourceSlice: 0, sourceLevel: 0,
			sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0), sourceSize: MTLSize(width: w, height: h, depth: 1),
			destinationBuffer: readback, destinationOffset: 0,
			destinationBytesPerRow: bytesPerRow, destinationBytesPerImage: totalBytes
		)
		blitEnc.endEncoding()
		cb.endCommandBuffer()
		context.commitResidencyIfNeeded()

		let feedbackBox = Metal4CommitFeedbackBox()
		let semaphore = DispatchSemaphore(value: 0)
		let commitOptions = MTL4CommitOptions()
		commitOptions.addFeedbackHandler { feedback in
			feedbackBox.record(error: feedback.error, start: feedback.gpuStartTime, end: feedback.gpuEndTime)
			semaphore.signal()
		}

		let shouldSyncBoil = (stats.usedDirectGpuBuffer || world.isAsyncGpuStepEnabled) && context.matchesWorldDevice(world)
		if shouldSyncBoil, let sync = Metal4GpuSyncBridge.boilSyncEvent(for: world) {
			context.queue.waitForEvent(sync.event, value: sync.value)
			stats.waitedOnBoilSyncEvent = true
		}

		context.queue.commit([cb], options: commitOptions)
		context.recordSlotSignal(slot: slot)
		if shouldSyncBoil {
			Metal4GpuSyncBridge.recordRenderReadFence(on: world, event: context.frameEvent, value: context.frameIndex)
		}
		if semaphore.wait(timeout: .now() + .seconds(10)) == .timedOut {
			throw .gpuExecutionFailed("Timed out waiting for offscreen Metal 4 render commit")
		}

		let result = feedbackBox.snapshot()
		if let err = result.errorMessage {
			throw .gpuExecutionFailed(err)
		}
		stats.gpuTimeMs = result.gpuDurationMs
		stats.lastGpuError = nil

		return analyzeCapture(
			buffer: readback, width: w, height: h, bytesPerRow: bytesPerRow,
			clearColor: frame.clearColor, stats: stats, includePixels: includePixels
		)
	}

	// MARK: - Private Sync & Pipeline Builders

	private func snapshotAndBucketInstances(
		world: BoilWorld,
		frame: Metal4FrameDescriptor,
		slot: Int,
		poseInterpolator: PoseInterpolator?
	) throws(Metal4Error) -> (count: Int, ranges: [BucketDrawRange]) {
		let useInterpolator = (poseInterpolator?.hasValidSnapshot == true)
		let needed: Int
		if useInterpolator, let poseInterpolator {
			needed = poseInterpolator.instanceCount
		} else {
			needed = Int((try? world.snapshotRenderInstanceCount(activeOnly: frame.activeBodiesOnly)) ?? 0)
		}
		if needed == 0 { return (0, []) }
		if needed > instanceCapacity {
			var nextCap = instanceCapacity
			while nextCap < needed { nextCap *= 2 }
			let bytes = nextCap * MemoryLayout<BoilBodyRenderInstance>.stride
			let newRaw = try allocateBufferRing(length: bytes, labelPrefix: "BoilM4.RawInstances")
			let newSorted: [any MTLBuffer]
			do {
				newSorted = try allocateBufferRing(length: bytes, labelPrefix: "BoilM4.SortedInstances")
			} catch {
				for b in newRaw { context.releaseBuffer(b) }
				context.commitResidencyIfNeeded()
				throw error
			}
			let retireAfter = context.frameIndex
			for i in 0..<Metal4DeviceContext.maxFramesInFlight {
				context.retireBuffer(rawInstanceBuffers[i], afterEventValue: retireAfter)
				context.retireBuffer(sortedInstanceBuffers[i], afterEventValue: retireAfter)
			}
			rawInstanceBuffers = newRaw
			sortedInstanceBuffers = newSorted
			instanceCapacity = nextCap
		}

		let rawPtr = rawInstanceBuffers[slot].contents().bindMemory(to: BoilBodyRenderInstance.self, capacity: instanceCapacity)
		let rawBuf = UnsafeMutableBufferPointer(start: rawPtr, count: instanceCapacity)
		let count: Int
		if useInterpolator, let poseInterpolator {
			count = poseInterpolator.writeInterpolated(
				into: rawBuf,
				cameraOrigin: frame.camera.origin,
				alpha: frame.interpolationAlpha
			)
		} else {
			do {
				count = try world.snapshotRenderInstances(cameraOrigin: frame.camera.origin, activeOnly: frame.activeBodiesOnly, into: rawBuf)
			} catch {
				return (0, [])
			}
		}
		if count == 0 { return (0, []) }

		let skipTerrainBodies = !frame.terrains.isEmpty
		var counts = [Int](repeating: 0, count: ShapeBucket.allCases.count)
		var drawnCount = 0
		for i in 0..<count {
			let kind = rawPtr[i].shape_kind
			if kind == ShapeKind.empty.rawValue
				|| (skipTerrainBodies && (kind == ShapeKind.heightField.rawValue || kind == ShapeKind.sdfVolume.rawValue)) {
				continue
			}
			counts[ShapeBucket.classify(shapeKind: kind).rawValue] += 1
			drawnCount += 1
		}
		if drawnCount == 0 { return (0, []) }
		var offsets = [Int](repeating: 0, count: ShapeBucket.allCases.count)
		var running = 0
		var ranges: [BucketDrawRange] = []
		ranges.reserveCapacity(ShapeBucket.allCases.count)
		for bucket in ShapeBucket.allCases {
			let c = counts[bucket.rawValue]
			offsets[bucket.rawValue] = running
			if c > 0 { ranges.append(BucketDrawRange(bucket: bucket, baseInstance: running, count: c)) }
			running += c
		}

		let sortedPtr = sortedInstanceBuffers[slot].contents().bindMemory(to: BoilBodyRenderInstance.self, capacity: instanceCapacity)
		var cursors = offsets
		for i in 0..<count {
			let kind = rawPtr[i].shape_kind
			if kind == ShapeKind.empty.rawValue
				|| (skipTerrainBodies && (kind == ShapeKind.heightField.rawValue || kind == ShapeKind.sdfVolume.rawValue)) {
				continue
			}
			let b = ShapeBucket.classify(shapeKind: kind).rawValue
			sortedPtr[cursors[b]] = rawPtr[i]
			cursors[b] += 1
		}
		return (drawnCount, ranges)
	}

	private func syncTerrains(world: BoilWorld, frame: Metal4FrameDescriptor, slot: Int) throws(Metal4Error) -> ([GridMeshCacheEntry], Int) {
		var entries: [GridMeshCacheEntry] = []
		var totalVerts = 0
		for overlay in frame.terrains {
			guard let info = try? world.terrainGridInfo(overlay.terrainHandle), info.width >= 2, info.height >= 2 else { continue }
			let entry = terrainCache[overlay.terrainHandle] ?? {
				let e = GridMeshCacheEntry()
				terrainCache[overlay.terrainHandle] = e
				return e
			}()
			let sizeChanged = (entry.dimX != info.width || entry.dimZ != info.height)
			if sizeChanged {
				try allocateGridEntry(entry, dimX: info.width, dimZ: info.height, label: "Terrain.\(overlay.terrainHandle.index)")
			}
			let originRel: SIMD3<Float> = info.origin.relativeOffset(from: frame.camera.origin)
			let revChanged = (entry.lastRevisions[slot] != info.revision)
			if revChanged, let sBuf = entry.scalarBuffers[slot] {
				let sampleCount = Int(info.width) * Int(info.height)
				let ptr = sBuf.contents().bindMemory(to: Float.self, capacity: sampleCount)
				_ = try? world.copyTerrainHeights(overlay.terrainHandle, into: UnsafeMutableBufferPointer(start: ptr, count: sampleCount))
				entry.lastRevisions[slot] = info.revision
			}
			let moved = simd_length_squared(originRel - entry.lastOriginRels[slot]) > 1.0e-10
			let tinted = simd_length_squared(overlay.tintColor - entry.lastTints[slot]) > 1.0e-8
			if sizeChanged || revChanged || moved || tinted {
				writeHeightfieldParams(
					entry, slot: slot, dimX: info.width, dimZ: info.height,
					cellScale: info.cellScale.simd, originRel: originRel,
					tintColor: overlay.tintColor, isWater: false
				)
				entry.lastOriginRels[slot] = originRel
				entry.lastTints[slot] = overlay.tintColor
				entry.needsDispatch[slot] = true
			}
			entries.append(entry)
			totalVerts += entry.vertexCount
		}
		return (entries, totalVerts)
	}

	private func syncWaters(
		world: BoilWorld,
		frame: Metal4FrameDescriptor,
		slot: Int
	) throws(Metal4Error) -> ([GridMeshCacheEntry], Int, Bool) {
		var entries: [GridMeshCacheEntry] = []
		var totalVerts = 0
		var usedDirectGpuBuffer = false
		let sameDevice = context.matchesWorldDevice(world)
		externalBufferCache.reclaim(context: context)
		for overlay in frame.waters {
			guard let info = try? world.waterGridInfo(overlay.waterHandle), info.dimX >= 2, info.dimZ >= 2 else { continue }
			let entry = waterCache[overlay.waterHandle] ?? {
				let e = GridMeshCacheEntry()
				waterCache[overlay.waterHandle] = e
				return e
			}()
			if entry.dimX != info.dimX || entry.dimZ != info.dimZ {
				try allocateGridEntry(entry, dimX: info.dimX, dimZ: info.dimZ, label: "Water.\(overlay.waterHandle.index)")
			}
			let sampleCount = Int(info.dimX) * Int(info.dimZ)
			if let sBuf = entry.scalarBuffers[slot] {
				let ptr = sBuf.contents().bindMemory(to: Float.self, capacity: sampleCount)
				_ = try? world.copyWaterSurface(overlay.waterHandle, into: UnsafeMutableBufferPointer(start: ptr, count: sampleCount))
			}

			var water3DDims = SIMD4<UInt32>.zero
			var boundVelBuffer: (any MTLBuffer)?
			if overlay.useDirect3DGpuVelocity && sameDevice,
				let gpuBuf = try? Metal4DomainGpuBuffer.acquire(
					from: world,
					kind: .water3DVelocity,
					handle: overlay.waterHandle
				),
				gpuBuf.gpuReady,
				gpuBuf.elementFormat == .float16x4,
				gpuBuf.activeDimX > 0,
				gpuBuf.activeDimY > 0,
				gpuBuf.activeDimZ > 0
			{
				let requiredBytes = UInt64(gpuBuf.activeDimX) * UInt64(gpuBuf.activeDimY) * UInt64(gpuBuf.activeDimZ) * 8
				if gpuBuf.byteLength >= requiredBytes {
					let key = Metal4ExternalBufferCache.CacheKey(
						domainKind: GpuDomainKind.water3DVelocity.rawValue,
						handleIndex: overlay.waterHandle.index,
						handleGeneration: overlay.waterHandle.generation,
						channel: 0
					)
					boundVelBuffer = externalBufferCache.register(gpuBuf, forKey: key, context: context)
					water3DDims = SIMD4<UInt32>(gpuBuf.activeDimX, gpuBuf.activeDimY, gpuBuf.activeDimZ, 1)
					usedDirectGpuBuffer = true
				}
			}
			entry.externalVelBuffers[slot] = boundVelBuffer

			let baseRel: SIMD3<Float> = info.origin.relativeOffset(from: frame.camera.origin)
			let originRel = baseRel + SIMD3<Float>(
				info.shallowOriginX + 0.5 * info.cellSize,
				info.surfaceY,
				info.shallowOriginZ + 0.5 * info.cellSize
			)
			writeHeightfieldParams(
				entry, slot: slot, dimX: info.dimX, dimZ: info.dimZ,
				cellScale: SIMD3<Float>(info.cellSize, 1.0, info.cellSize), originRel: originRel,
				tintColor: overlay.tintColor, isWater: true, water3DDims: water3DDims
			)
			entry.needsDispatch[slot] = true
			entries.append(entry)
			totalVerts += entry.vertexCount
		}
		return (entries, totalVerts, usedDirectGpuBuffer)
	}

	private func uploadDynamicMeshes(frame: Metal4FrameDescriptor, slot: Int) throws(Metal4Error) -> Int {
		pendingDynamicVertices.removeAll(keepingCapacity: true)
		for mesh in frame.dynamicMeshes {
			let originRel: SIMD3<Float> = mesh.origin.relativeOffset(from: frame.camera.origin)
			let vCount = mesh.vertices.count
			guard vCount >= 3, mesh.indices.count >= 3 else { continue }
			let triCount = mesh.indices.count / 3
			let hasVertexColors = (mesh.vertexColors?.count == vCount)
			for t in 0..<triCount {
				let i0 = Int(mesh.indices[t * 3 + 0])
				let i1 = Int(mesh.indices[t * 3 + 1])
				let i2 = Int(mesh.indices[t * 3 + 2])
				guard i0 < vCount, i1 < vCount, i2 < vCount else { continue }
				let p0 = originRel + mesh.vertices[i0]
				let p1 = originRel + mesh.vertices[i1]
				let p2 = originRel + mesh.vertices[i2]
				let crossN = simd_cross(p1 - p0, p2 - p0)
				let len = simd_length(crossN)
				let n = len > 1.0e-7 ? (crossN / len) : SIMD3<Float>(0, 1, 0)
				let c0 = hasVertexColors ? mesh.vertexColors![i0] : mesh.baseColor
				let c1 = hasVertexColors ? mesh.vertexColors![i1] : mesh.baseColor
				let c2 = hasVertexColors ? mesh.vertexColors![i2] : mesh.baseColor
				pendingDynamicVertices.append(Metal4ColoredVertex(position: p0, normal: n, color: c0))
				pendingDynamicVertices.append(Metal4ColoredVertex(position: p1, normal: n, color: c1))
				pendingDynamicVertices.append(Metal4ColoredVertex(position: p2, normal: n, color: c2))
			}
		}
		let count = pendingDynamicVertices.count
		if count == 0 { return 0 }
		if count > dynamicVertexCapacity {
			var nextCap = dynamicVertexCapacity
			while nextCap < count { nextCap *= 2 }
			let bytes = nextCap * MemoryLayout<Metal4ColoredVertex>.stride
			let newBufs = try allocateBufferRing(length: bytes, labelPrefix: "BoilM4.DynamicVerts")
			let retireAfter = context.frameIndex
			for i in 0..<Metal4DeviceContext.maxFramesInFlight {
				context.retireBuffer(dynamicVertexBuffers[i], afterEventValue: retireAfter)
			}
			dynamicVertexBuffers = newBufs
			dynamicVertexCapacity = nextCap
		}
		pendingDynamicVertices.withUnsafeBytes { src in
			if let base = src.baseAddress {
				memcpy(dynamicVertexBuffers[slot].contents(), base, count * MemoryLayout<Metal4ColoredVertex>.stride)
			}
		}
		return count
	}

	private func uploadLines(frame: Metal4FrameDescriptor, slot: Int) throws(Metal4Error) -> Int {
		pendingLineVertices.removeAll(keepingCapacity: true)
		for poly in frame.polylines {
			let originRel: SIMD3<Float> = poly.origin.relativeOffset(from: frame.camera.origin)
			let vCount = poly.vertices.count
			if let edges = poly.edgeIndices {
				for e in 0..<(edges.count / 2) {
					let a = Int(edges[e * 2 + 0])
					let b = Int(edges[e * 2 + 1])
					guard a < vCount, b < vCount else { continue }
					pendingLineVertices.append(Metal4LineVertex(position: originRel + poly.vertices[a], color: poly.color))
					pendingLineVertices.append(Metal4LineVertex(position: originRel + poly.vertices[b], color: poly.color))
				}
			} else if let offsets = poly.strandOffsets, offsets.count >= 2 {
				for s in 0..<(offsets.count - 1) {
					let start = Int(offsets[s])
					let end = min(Int(offsets[s + 1]), vCount)
					if end - start < 2 { continue }
					for k in start..<(end - 1) {
						pendingLineVertices.append(Metal4LineVertex(position: originRel + poly.vertices[k], color: poly.color))
						pendingLineVertices.append(Metal4LineVertex(position: originRel + poly.vertices[k + 1], color: poly.color))
					}
				}
			} else if vCount >= 2 {
				for k in 0..<(vCount - 1) {
					pendingLineVertices.append(Metal4LineVertex(position: originRel + poly.vertices[k], color: poly.color))
					pendingLineVertices.append(Metal4LineVertex(position: originRel + poly.vertices[k + 1], color: poly.color))
				}
			}
		}
		for line in frame.debugLines {
			pendingLineVertices.append(Metal4LineVertex(position: line.start, color: line.color))
			pendingLineVertices.append(Metal4LineVertex(position: line.end, color: line.color))
		}
		let count = pendingLineVertices.count
		if count == 0 { return 0 }
		if count > lineVertexCapacity {
			var nextCap = lineVertexCapacity
			while nextCap < count { nextCap *= 2 }
			let bytes = nextCap * MemoryLayout<Metal4LineVertex>.stride
			let newBufs = try allocateBufferRing(length: bytes, labelPrefix: "BoilM4.LineVerts")
			let retireAfter = context.frameIndex
			for i in 0..<Metal4DeviceContext.maxFramesInFlight {
				context.retireBuffer(lineVertexBuffers[i], afterEventValue: retireAfter)
			}
			lineVertexBuffers = newBufs
			lineVertexCapacity = nextCap
		}
		pendingLineVertices.withUnsafeBytes { src in
			if let base = src.baseAddress {
				memcpy(lineVertexBuffers[slot].contents(), base, count * MemoryLayout<Metal4LineVertex>.stride)
			}
		}
		return count
	}

	private func allocateBufferRing(length: Int, labelPrefix: String) throws(Metal4Error) -> [any MTLBuffer] {
		var buffers: [any MTLBuffer] = []
		buffers.reserveCapacity(Metal4DeviceContext.maxFramesInFlight)
		var succeeded = false
		defer {
			if !succeeded {
				for b in buffers { context.releaseBuffer(b) }
				context.commitResidencyIfNeeded()
			}
		}
		for slot in 0..<Metal4DeviceContext.maxFramesInFlight {
			buffers.append(try context.makeSharedBuffer(length: length, label: "\(labelPrefix).\(slot)"))
		}
		succeeded = true
		return buffers
	}

	private func allocateGridEntry(_ entry: GridMeshCacheEntry, dimX: UInt32, dimZ: UInt32, label: String) throws(Metal4Error) {
		let vCount = Int(dimX) * Int(dimZ)
		let qCount = Int(dimX - 1) * Int(dimZ - 1)
		let iCount = qCount * 6

		var newScalars: [any MTLBuffer] = []
		var newVerts: [any MTLBuffer] = []
		var newParams: [any MTLBuffer] = []
		var committed = false
		defer {
			if !committed {
				for b in newScalars { context.releaseBuffer(b) }
				for b in newVerts { context.releaseBuffer(b) }
				for b in newParams { context.releaseBuffer(b) }
				context.commitResidencyIfNeeded()
			}
		}

		newScalars = try allocateBufferRing(length: vCount * MemoryLayout<Float>.stride, labelPrefix: "\(label).Heights")
		newVerts = try allocateBufferRing(length: vCount * MemoryLayout<Metal4ColoredVertex>.stride, labelPrefix: "\(label).Vertices")
		newParams = try allocateBufferRing(length: 256, labelPrefix: "\(label).Params")
		let iBuf = try context.makeSharedBuffer(length: iCount * MemoryLayout<UInt32>.stride, label: "\(label).Indices")

		let iPtr = iBuf.contents().bindMemory(to: UInt32.self, capacity: iCount)
		var out = 0
		for z in 0..<(dimZ - 1) {
			for x in 0..<(dimX - 1) {
				let a = z * dimX + x
				let b = a + dimX
				let c = b + 1
				let d = a + 1
				iPtr[out + 0] = a; iPtr[out + 1] = b; iPtr[out + 2] = d
				iPtr[out + 3] = d; iPtr[out + 4] = b; iPtr[out + 5] = c
				out += 6
			}
		}

		retireGridEntry(entry)
		committed = true
		for slot in 0..<Metal4DeviceContext.maxFramesInFlight {
			entry.scalarBuffers[slot] = newScalars[slot]
			entry.vertexBuffers[slot] = newVerts[slot]
			entry.paramsBuffers[slot] = newParams[slot]
			entry.lastRevisions[slot] = .max
			entry.lastOriginRels[slot] = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
			entry.lastTints[slot] = SIMD4<Float>(repeating: -1)
			entry.needsDispatch[slot] = true
		}
		entry.indexBuffer = iBuf
		entry.dimX = dimX
		entry.dimZ = dimZ
		entry.vertexCount = vCount
		entry.indexCount = iCount
	}

	private func retireGridEntry(_ entry: GridMeshCacheEntry) {
		let retireAfter = context.frameIndex
		for slot in 0..<Metal4DeviceContext.maxFramesInFlight {
			if let b = entry.scalarBuffers[slot] { context.retireBuffer(b, afterEventValue: retireAfter) }
			if let b = entry.vertexBuffers[slot] { context.retireBuffer(b, afterEventValue: retireAfter) }
			if let b = entry.paramsBuffers[slot] { context.retireBuffer(b, afterEventValue: retireAfter) }
			entry.scalarBuffers[slot] = nil
			entry.vertexBuffers[slot] = nil
			entry.paramsBuffers[slot] = nil
			entry.externalVelBuffers[slot] = nil
			entry.lastRevisions[slot] = .max
			entry.lastOriginRels[slot] = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
			entry.lastTints[slot] = SIMD4<Float>(repeating: -1)
			entry.needsDispatch[slot] = true
		}
		if let b = entry.indexBuffer { context.retireBuffer(b, afterEventValue: retireAfter) }
		entry.indexBuffer = nil
		entry.dimX = 0
		entry.dimZ = 0
		entry.indexCount = 0
		entry.vertexCount = 0
	}

	private func writeHeightfieldParams(
		_ entry: GridMeshCacheEntry, slot: Int, dimX: UInt32, dimZ: UInt32,
		cellScale: SIMD3<Float>, originRel: SIMD3<Float>, tintColor: SIMD4<Float>,
		isWater: Bool, water3DDims: SIMD4<UInt32> = .zero
	) {
		guard let pBuf = entry.paramsBuffers[slot] else { return }
		var params = Metal4HeightfieldParams(
			dimX: dimX, dimZ: dimZ, cellScale: cellScale,
			originRel: originRel, tintColor: tintColor, isWater: isWater,
			water3DDims: water3DDims
		)
		memcpy(pBuf.contents(), &params, MemoryLayout<Metal4HeightfieldParams>.stride)
	}

	private func writeUniforms(slot: Int, index: Int, _ uniforms: Metal4FrameUniforms) {
		var u = uniforms
		let offset = index * Self.uniformStride
		memcpy(uniformBuffers[slot].contents().advanced(by: offset), &u, MemoryLayout<Metal4FrameUniforms>.stride)
	}

	private func meshForBucket(_ bucket: ShapeBucket) -> MeshBufferSet {
		switch bucket {
		case .sphere: return sphereMesh
		case .box, .fallbackBox: return boxMesh
		case .capsule: return capsuleMesh
		case .cylinder: return cylinderMesh
		case .plane: return planeMesh
		}
	}

	private func ensureColorTexture(width: Int, height: Int) throws(Metal4Error) -> any MTLTexture {
		if let tex = offscreenColorTexture, tex.width == width, tex.height == height { return tex }
		let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: colorPixelFormat, width: width, height: height, mipmapped: false)
		desc.usage = [.renderTarget, .shaderRead]
		desc.storageMode = .private
		let tex = try context.makeTexture(descriptor: desc, label: "BoilM4.OffscreenColor")
		if let old = offscreenColorTexture { context.retireTexture(old, afterEventValue: context.frameIndex) }
		offscreenColorTexture = tex
		return tex
	}

	private func ensureDepthTexture(
		existing: inout (any MTLTexture)?, width: Int, height: Int, label: String
	) throws(Metal4Error) -> any MTLTexture {
		if let tex = existing, tex.width == width, tex.height == height { return tex }
		let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: depthPixelFormat, width: width, height: height, mipmapped: false)
		desc.usage = .renderTarget
		desc.storageMode = .private
		let tex = try context.makeTexture(descriptor: desc, label: label)
		if let old = existing { context.retireTexture(old, afterEventValue: context.frameIndex) }
		existing = tex
		return tex
	}

	private func ensureReadbackBuffer(byteCount: Int) throws(Metal4Error) -> any MTLBuffer {
		if let buf = readbackBuffer, readbackCapacity >= byteCount { return buf }
		let buf = try context.makeSharedBuffer(length: byteCount, label: "BoilM4.Readback")
		if let old = readbackBuffer { context.retireBuffer(old, afterEventValue: context.frameIndex) }
		readbackBuffer = buf
		readbackCapacity = buf.length
		return buf
	}

	private func analyzeCapture(
		buffer: any MTLBuffer, width: Int, height: Int, bytesPerRow: Int,
		clearColor: SIMD4<Double>, stats: Metal4RenderStats, includePixels: Bool
	) -> Metal4OffscreenCapture {
		let bgR = Int(round(min(max(clearColor.x, 0.0), 1.0) * 255.0))
		let bgG = Int(round(min(max(clearColor.y, 0.0), 1.0) * 255.0))
		let bgB = Int(round(min(max(clearColor.z, 0.0), 1.0) * 255.0))

		let base = buffer.contents().assumingMemoryBound(to: UInt8.self)
		memset(bucketScratch, 0, 4_096)
		let buckets = bucketScratch
		var bucketCount = 0
		var nonBgCount = 0
		var lumWeightedSum: UInt64 = 0
		var rgba: [UInt8]? = includePixels ? [UInt8](repeating: 0, count: width * height * 4) : nil

		if includePixels {
			rgba!.withUnsafeMutableBufferPointer { dstBuf in
				let dstBase = dstBuf.baseAddress!
				for y in 0..<height {
					var px = base.advanced(by: y * bytesPerRow)
					var dst = dstBase.advanced(by: y * width * 4)
					for _ in 0..<width {
						let b8 = px[0]
						let g8 = px[1]
						let r8 = px[2]
						dst[0] = r8
						dst[1] = g8
						dst[2] = b8
						dst[3] = px[3]
						let b = Int(b8), g = Int(g8), r = Int(r8)
						let dr = r &- bgR, dg = g &- bgG, db = b &- bgB
						if dr > 3 || dr < -3 || dg > 3 || dg < -3 || db > 3 || db < -3 {
							nonBgCount &+= 1
						}
						let bucketIdx = ((r &>> 4) &<< 8) | ((g &>> 4) &<< 4) | (b &>> 4)
						if buckets[bucketIdx] == 0 {
							buckets[bucketIdx] = 1
							bucketCount &+= 1
						}
						lumWeightedSum &+= UInt64(54 &* r &+ 183 &* g &+ 18 &* b)
						px = px.advanced(by: 4)
						dst = dst.advanced(by: 4)
					}
				}
			}
		} else {
			for y in 0..<height {
				var px = base.advanced(by: y * bytesPerRow)
				for _ in 0..<width {
					let b = Int(px[0])
					let g = Int(px[1])
					let r = Int(px[2])
					let dr = r &- bgR, dg = g &- bgG, db = b &- bgB
					if dr > 3 || dr < -3 || dg > 3 || dg < -3 || db > 3 || db < -3 {
						nonBgCount &+= 1
					}
					let bucketIdx = ((r &>> 4) &<< 8) | ((g &>> 4) &<< 4) | (b &>> 4)
					if buckets[bucketIdx] == 0 {
						buckets[bucketIdx] = 1
						bucketCount &+= 1
					}
					lumWeightedSum &+= UInt64(54 &* r &+ 183 &* g &+ 18 &* b)
					px = px.advanced(by: 4)
				}
			}
		}

		let cx = width / 2
		let cy = height / 2
		let samplePtr = base.advanced(by: cy * bytesPerRow + cx * 4)
		let sampleRGBA = SIMD4<UInt8>(samplePtr[2], samplePtr[1], samplePtr[0], samplePtr[3])
		let meanLum = Float(Double(lumWeightedSum) / (255.0 * 255.0 * Double(max(width * height, 1))))

		return Metal4OffscreenCapture(
			width: width, height: height, stats: stats,
			nonBackgroundPixelCount: nonBgCount, distinctColorBuckets: bucketCount,
			meanLuminance: meanLum, samplePixelRGBA: sampleRGBA, rgbaPixels: rgba
		)
	}

	private static func compileShaderLibrary(context: Metal4DeviceContext) throws(Metal4Error) -> any MTLLibrary {
		let options = MTLCompileOptions()
		options.languageVersion = .version4_0
		let desc = MTL4LibraryDescriptor()
		desc.name = "BoilMetal4Shaders"
		desc.source = Metal4ShaderSource.source
		desc.options = options
		do {
			return try context.compiler.makeLibrary(descriptor: desc)
		} catch {
			throw .shaderCompilationFailed(error.localizedDescription)
		}
	}

	private static func makeComputePSO(
		context: Metal4DeviceContext, library: any MTLLibrary, name: String
	) throws(Metal4Error) -> any MTLComputePipelineState {
		let fnDesc = MTL4LibraryFunctionDescriptor()
		fnDesc.library = library
		fnDesc.name = name
		let pipeDesc = MTL4ComputePipelineDescriptor()
		pipeDesc.label = "BoilM4.\(name)"
		pipeDesc.computeFunctionDescriptor = fnDesc
		do {
			return try context.compiler.makeComputePipelineState(descriptor: pipeDesc)
		} catch {
			throw .pipelineCreationFailed("\(name): \(error.localizedDescription)")
		}
	}

	private static func makeRenderPSO(
		context: Metal4DeviceContext, library: any MTLLibrary,
		vertexName: String, fragmentName: String,
		colorFormat: MTLPixelFormat, blending: Bool
	) throws(Metal4Error) -> any MTLRenderPipelineState {
		let vsDesc = MTL4LibraryFunctionDescriptor()
		vsDesc.library = library
		vsDesc.name = vertexName
		let fsDesc = MTL4LibraryFunctionDescriptor()
		fsDesc.library = library
		fsDesc.name = fragmentName

		let pipeDesc = MTL4RenderPipelineDescriptor()
		pipeDesc.label = "BoilM4.\(vertexName).\(fragmentName)"
		pipeDesc.vertexFunctionDescriptor = vsDesc
		pipeDesc.fragmentFunctionDescriptor = fsDesc
		pipeDesc.colorAttachments[0].pixelFormat = colorFormat
		if blending {
			pipeDesc.colorAttachments[0].blendingState = .enabled
			pipeDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
			pipeDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
			pipeDesc.colorAttachments[0].rgbBlendOperation = .add
			pipeDesc.colorAttachments[0].sourceAlphaBlendFactor = .one
			pipeDesc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
			pipeDesc.colorAttachments[0].alphaBlendOperation = .add
		} else {
			pipeDesc.colorAttachments[0].blendingState = .disabled
		}
		do {
			return try context.compiler.makeRenderPipelineState(descriptor: pipeDesc)
		} catch {
			throw .pipelineCreationFailed("\(vertexName)/\(fragmentName): \(error.localizedDescription)")
		}
	}
}

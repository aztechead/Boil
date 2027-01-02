// Boil Physics Engine — Skill Example: Minimal Metal 4+ Loop & Zero-Copy Snapshot
// SPDX-License-Identifier: MIT

import Boil
import BoilC
import BoilMetal4
import Metal
import simd

public struct MinimalMetal4Result: Sendable {
	public let capture: Metal4OffscreenCapture
	public let copiedInstanceCount: Int
	public let stateHash: UInt64
}

/// Spawns a ground slab and falling boxes, steps 60 frames, demonstrates zero-copy
/// `BoilBodyRenderInstance` snapshotting straight into an `MTLBuffer`, and renders offscreen.
@available(macOS 26.0, iOS 26.0, *)
public func runMinimalMetal4Loop(width: Int = 320, height: Int = 180) throws -> MinimalMetal4Result {
	let metallibPath = BoilMetallibLocator.locate()
	let world = try BoilWorld(desc: WorldDesc(
		maxBodies: 1_024,
		maxContacts: 4_096,
		powerProfile: .balanced,
		enableMetalGPU: metallibPath != nil,
		gpuRenderActive: true,
		metallibPath: metallibPath
	))

	let groundShape = try world.createBoxShape(halfExtents: Vec3f(x: 12.0, y: 0.5, z: 12.0))
	_ = try world.createBody(BodyDesc(
		shape: groundShape,
		position: WorldPos.meters(0.0, -0.5, 0.0),
		motionType: .static
	))

	let boxShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.5, y: 0.5, z: 0.5))
	for i in 0..<8 {
		_ = try world.createBody(BodyDesc(
			shape: boxShape,
			position: WorldPos.meters(Double(i - 4) * 1.15, 2.0 + Double(i) * 1.1, 0.0),
			motionType: .dynamic,
			userData: 0x00E0_8844
		))
	}
	world.optimizeBroadphase()

	for _ in 0..<60 {
		try world.step(dt: 1.0 / 60.0, substeps: 2)
	}

	let context = try Metal4DeviceContext(world: world, label: "BoilMinimalExample")
	let renderer = try Metal4SceneRenderer(context: context)
	let camera = FloatingOriginCamera(
		origin: WorldPos.meters(0.0, 1.5, 0.0),
		yaw: 0.55,
		pitch: 0.35,
		distance: 14.0
	)

	// Zero-copy snapshot straight into unified-memory MTLBuffer (80 bytes per instance).
	let capacity = max(Int(try world.snapshotRenderInstanceCount()), 1)
	let instanceBuffer = try context.makeSharedBuffer(
		length: capacity * MemoryLayout<BoilBodyRenderInstance>.stride,
		label: "Example.ZeroCopyInstances"
	)
	defer { context.releaseBuffer(instanceBuffer) }
	// `makeSharedBuffer` marks `residencyDirty = true`; custom encoders must flush before `queue.commit(...)`.
	// (`renderer.renderOffscreen(...)` calls `commitResidencyIfNeeded()` automatically as well.)
	context.commitResidencyIfNeeded()

	let rawPtr = instanceBuffer.contents().bindMemory(to: BoilBodyRenderInstance.self, capacity: capacity)
	let copiedCount = try world.snapshotRenderInstances(
		cameraOrigin: camera.origin,
		activeOnly: false,
		into: UnsafeMutableBufferPointer(start: rawPtr, count: capacity)
	)

	let frame = Metal4FrameDescriptor(camera: camera, timeSeconds: 1.0)
	let capture = try renderer.renderOffscreen(world: world, frame: frame, width: width, height: height)
	return MinimalMetal4Result(capture: capture, copiedInstanceCount: copiedCount, stateHash: world.stateHash)
}

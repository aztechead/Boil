// Boil Physics Engine — Exemplar Invariants & Pure Metal 4+ GPU Render Tests
// SPDX-License-Identifier: MIT

import Boil
import BoilC
import BoilExemplars
import BoilMetal4
import Foundation
import Metal
import simd
import Testing

@Suite("Boil Exemplars & Metal 4 GPU Tests", .serialized)
struct BoilExemplarsAndMetal4Tests {
	@Test("Metal 4 device context, metallib locator, and power coordinator")
	func metal4DeviceAndPowerCoordinator() throws {
		guard #available(macOS 26.0, iOS 26.0, *) else { return }
		let context = try Metal4DeviceContext()
		#expect(context.device.supportsFamily(.metal4))
		#expect(BoilMetallibLocator.locate() != nil)

		#expect(!Metal4PowerCoordinator.allows3DGpuWater(for: .batterySaver, lowPowerMode: false))
		#expect(!Metal4PowerCoordinator.allows3DGpuWater(for: .cpuOnly, lowPowerMode: false))
		#expect(Metal4PowerCoordinator.allows3DGpuWater(for: .balanced, lowPowerMode: false))
		#expect(Metal4PowerCoordinator.allows3DGpuWater(for: .performance, lowPowerMode: false))
		#expect(!Metal4PowerCoordinator.allows3DGpuWater(for: .balanced, lowPowerMode: true))
		#expect(!Metal4PowerCoordinator.allows3DGpuWater(for: .performance, lowPowerMode: true))
		if !ProcessInfo.processInfo.isLowPowerModeEnabled {
			#expect(Metal4PowerCoordinator.allows3DGpuWater(for: .balanced))
			#expect(Metal4PowerCoordinator.allows3DGpuWater(for: .performance))
		}
	}

	@Test("Floating-origin Metal 4 offscreen render at 10^15 m")
	func floatingOriginInterstellarMetal4Render() throws {
		guard #available(macOS 26.0, iOS 26.0, *) else { return }
		let anchor = WorldPos(cellX: 244_140_625_000, cellY: 0, cellZ: 0, localX: 0, localY: 0, localZ: 0)
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 64,
			maxContacts: 256,
			powerProfile: .balanced,
			enableMetalGPU: true,
			gpuRenderActive: true,
			metallibPath: BoilMetallibLocator.locate(),
			uniformGravity: .zero
		))
		let sphereShape = try world.createSphereShape(radius: 2.0)
		_ = try world.createBody(BodyDesc(
			shape: sphereShape,
			position: anchor,
			motionType: .static,
			userData: boilUserColor(240, 146, 62)
		))
		world.optimizeBroadphase()

		let camera = FloatingOriginCamera(
			origin: anchor,
			yaw: 0.42,
			pitch: 0.28,
			distance: 6.0,
			fovYRadians: Float.pi / 3.0
		)
		let context = try Metal4DeviceContext()
		let renderer = try Metal4SceneRenderer(context: context)
		let capture = try renderer.renderOffscreen(
			world: world,
			frame: Metal4FrameDescriptor(
				camera: camera,
				clearColor: SIMD4<Double>(0.02, 0.03, 0.07, 1.0)
			),
			width: 160,
			height: 120
		)
		#expect(capture.nonBackgroundPixelCount > 400)
		#expect(capture.distinctColorBuckets >= 8)
		#expect(capture.stats.instanceCount == 1)
	}

	@Test("FixedTimestepClock ProMotion pacing and floating-origin PoseInterpolator")
	func fixedTimestepClockAndFloatingOriginPoseInterpolation() throws {
		// 1. FixedTimestepClock across 60 Hz, 90 Hz, 120 Hz ProMotion, 0.5 s stall, and reset().
		let fixedDt = 1.0 / 60.0
		let clock = FixedTimestepClock(fixedDt: fixedDt, maxFrameDelta: 0.1, maxSubstepsPerFrame: 4)
		var now = 100.0
		let initial = clock.advance(nowSeconds: now)
		#expect(initial.stepsToRun == 0)
		#expect(initial.interpolationAlpha == 1.0)
		#expect(initial.droppedSeconds == 0.0)

		for _ in 0..<6 {
			now += 1.0 / 60.0
			let tick = clock.advance(nowSeconds: now)
			#expect(tick.stepsToRun == 1)
			#expect(tick.droppedSeconds == 0.0)
		}

		var steps90 = 0
		for _ in 0..<9 {
			now += 1.0 / 90.0
			let tick = clock.advance(nowSeconds: now)
			#expect(tick.stepsToRun >= 0 && tick.stepsToRun <= 1)
			#expect(tick.interpolationAlpha >= 0.0 && tick.interpolationAlpha <= 1.0)
			steps90 += tick.stepsToRun
		}
		#expect(steps90 == 6)

		var steps120 = 0
		var sawHalfAlpha = false
		for _ in 0..<12 {
			now += 1.0 / 120.0
			let tick = clock.advance(nowSeconds: now)
			#expect(tick.stepsToRun >= 0 && tick.stepsToRun <= 1)
			if tick.stepsToRun == 0 && abs(tick.interpolationAlpha - 0.5) < 0.05 {
				sawHalfAlpha = true
			}
			steps120 += tick.stepsToRun
		}
		#expect(steps120 == 6)
		#expect(sawHalfAlpha)

		now += 0.5
		let stall = clock.advance(nowSeconds: now)
		#expect(stall.droppedSeconds > 0.35)
		#expect(stall.stepsToRun <= 4)
		#expect(clock.totalDroppedSeconds > 0.35)
		#expect(stall.accumulatorSeconds < fixedDt)

		clock.reset()
		#expect(clock.accumulator == 0.0)
		let afterReset = clock.advance(nowSeconds: 200.0)
		#expect(afterReset.stepsToRun == 0)
		#expect(afterReset.interpolationAlpha == 1.0)

		// 2. PoseInterpolator at 10^15 m with panning cameraOrigin, swap-remove, slerp, and teleport snap.
		let cellAt1e15: Int64 = 244_140_625_000
		let originPrev = WorldPos(cellX: cellAt1e15, cellY: 0, cellZ: 0, localX: 0.0, localY: 0.0, localZ: 0.0)
		let originCurr = WorldPos(cellX: cellAt1e15, cellY: 0, cellZ: 0, localX: 2.0, localY: 0.0, localZ: 0.0)
		let originMid = WorldPos(cellX: cellAt1e15, cellY: 0, cellZ: 0, localX: 1.0, localY: 0.0, localZ: 0.0)

		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 64,
			maxContacts: 256,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		let sphere = try world.createSphereShape(radius: 0.5)
		let qNeg170 = simd_quatd(angle: -170.0 * Double.pi / 180.0, axis: SIMD3<Double>(0.0, 1.0, 0.0))
		let qPos170 = simd_quatd(angle: 170.0 * Double.pi / 180.0, axis: SIMD3<Double>(0.0, 1.0, 0.0))

		let doomed = try world.createBody(BodyDesc(
			shape: sphere,
			position: originPrev.translated(by: SIMD3<Double>(0.0, 3.0, 0.0)),
			motionType: .kinematic
		))
		let mover = try world.createBody(BodyDesc(
			shape: sphere,
			position: originPrev,
			rotation: Quatd(qNeg170),
			motionType: .kinematic
		))
		let teleporter = try world.createBody(BodyDesc(
			shape: sphere,
			position: originPrev.translated(by: SIMD3<Double>(0.0, -3.0, 0.0)),
			motionType: .kinematic
		))

		let interpolator = PoseInterpolator(initialCapacity: 8, teleportSnapDistance: 8.0)
		try interpolator.captureInitial(world: world, cameraOrigin: originPrev)
		#expect(interpolator.hasValidSnapshot)
		#expect(interpolator.instanceCount == 3)

		// Destroy `doomed` to trigger BodyStore swap-remove before capturing the next snapshot.
		#expect(world.destroyBody(doomed))
		try world.setBodyPose(
			mover,
			pose: WorldPose(
				position: originPrev.translated(by: SIMD3<Double>(4.0, 0.0, 0.0)),
				rotation: Quatd(qPos170)
			)
		)
		try world.setBodyPose(
			teleporter,
			pose: WorldPose(position: originPrev.translated(by: SIMD3<Double>(20.0, -3.0, 0.0)))
		)
		try interpolator.captureAfterStep(world: world, cameraOrigin: originCurr)
		#expect(interpolator.instanceCount == 2)

		var output = [BoilBodyRenderInstance](repeating: BoilBodyRenderInstance(), count: 4)
		let written = output.withUnsafeMutableBufferPointer { buf in
			interpolator.writeInterpolated(into: buf, cameraOrigin: originMid, alpha: 0.5)
		}
		#expect(written == 2)

		let moverInst = try #require(output.prefix(written).first {
			$0.body.index == mover.index && $0.body.generation == mover.generation
		})
		// Midpoint of [0, 4] relative to originMid (1.0) is x = 1.0 m.
		#expect(abs(moverInst.position_rel.x - 1.0) < 1.0e-4)
		#expect(abs(moverInst.position_rel.y) < 1.0e-4)
		#expect(abs(moverInst.position_rel.z) < 1.0e-4)
		// Shortest-arc slerp between -170 deg and +170 deg passes through +/-180 deg, not 0 deg.
		let midQ = simd_quatf(moverInst.rotation)
		#expect(abs(midQ.imag.y) > 0.99)
		#expect(abs(midQ.real) < 0.05)

		let teleportInst = try #require(output.prefix(written).first {
			$0.body.index == teleporter.index && $0.body.generation == teleporter.generation
		})
		// Jump of 20 m > teleportSnapDistance (8 m) snaps to curr x = 20.0 - 1.0 = 19.0 m.
		#expect(abs(teleportInst.position_rel.x - 19.0) < 1.0e-4)
		#expect(abs(teleportInst.position_rel.y - (-3.0)) < 1.0e-4)

		interpolator.snap()
		let snappedWritten = output.withUnsafeMutableBufferPointer { buf in
			interpolator.writeInterpolated(into: buf, cameraOrigin: originMid, alpha: 0.0)
		}
		#expect(snappedWritten == 2)
		let moverSnapped = try #require(output.prefix(snappedWritten).first {
			$0.body.index == mover.index && $0.body.generation == mover.generation
		})
		#expect(abs(moverSnapped.position_rel.x - 3.0) < 1.0e-4)

		interpolator.invalidate()
		#expect(!interpolator.hasValidSnapshot)
		#expect(interpolator.instanceCount == 0)

		// 3. Default PoseInterpolator() smoothly interpolates a 7,500 m/s hypersonic craft (62.5 m/tick @ 120 Hz).
		let hypersonicWorld = try BoilWorld(desc: WorldDesc(
			maxBodies: 8,
			maxContacts: 16,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		let craftShape = try hypersonicWorld.createSphereShape(radius: 1.0)
		let craft = try hypersonicWorld.createBody(BodyDesc(
			shape: craftShape,
			position: originPrev,
			motionType: .kinematic
		))
		let defaultInterpolator = PoseInterpolator()
		try defaultInterpolator.captureInitial(world: hypersonicWorld, cameraOrigin: originPrev)
		let tickDisplacement = 7_500.0 / 120.0 // 62.5 m/tick
		try hypersonicWorld.setBodyPose(
			craft,
			pose: WorldPose(position: originPrev.translated(by: SIMD3<Double>(tickDisplacement, 0.0, 0.0)))
		)
		try defaultInterpolator.captureAfterStep(world: hypersonicWorld, cameraOrigin: originPrev)
		let hypersonicWritten = output.withUnsafeMutableBufferPointer { buf in
			defaultInterpolator.writeInterpolated(into: buf, cameraOrigin: originPrev, alpha: 0.5)
		}
		#expect(hypersonicWritten == 1)
		let craftInst = try #require(output.prefix(hypersonicWritten).first {
			$0.body.index == craft.index && $0.body.generation == craft.generation
		})
		#expect(abs(craftInst.position_rel.x - Float(tickDisplacement * 0.5)) < 1.0e-3)
		#expect(abs(craftInst.position_rel.x - Float(tickDisplacement)) > 20.0)
	}

	@Test("Non-uniform scaled ellipsoid renders with true 3D aspect ratio on Metal 4")
	func ellipsoidNonUniformScalingMetal4Render() throws {
		guard #available(macOS 26.0, iOS 26.0, *) else { return }
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 16,
			maxContacts: 64,
			powerProfile: .balanced,
			enableMetalGPU: true,
			gpuRenderActive: true,
			metallibPath: BoilMetallibLocator.locate(),
			uniformGravity: .zero
		))
		let unitSphere = try world.createSphereShape(radius: 1.0)
		let ellipsoid = try world.createScaledShape(child: unitSphere, scale: Vec3f(x: 2.4, y: 0.7, z: 0.7))
		_ = try world.createBody(BodyDesc(
			shape: ellipsoid,
			position: .origin,
			motionType: .static,
			userData: boilUserColor(255, 196, 64)
		))
		world.optimizeBroadphase()

		let camera = FloatingOriginCamera(
			origin: .origin,
			yaw: 0.0,
			pitch: 0.0,
			distance: 6.0,
			fovYRadians: Float.pi / 3.0
		)
		let context = try Metal4DeviceContext(world: world)
		let renderer = try Metal4SceneRenderer(context: context)
		let width = 320
		let height = 180
		let capture = try renderer.renderOffscreen(
			world: world,
			frame: Metal4FrameDescriptor(
				camera: camera,
				clearColor: SIMD4<Double>(0.02, 0.03, 0.07, 1.0)
			),
			width: width,
			height: height,
			includePixels: true
		)
		let pixels = try #require(capture.rgbaPixels)
		#expect(pixels.count == width * height * 4)

		let bgR = Int(pixels[0])
		let bgG = Int(pixels[1])
		let bgB = Int(pixels[2])
		var minX = width
		var maxX = -1
		var minY = height
		var maxY = -1
		for y in 0..<height {
			let rowOffset = y * width * 4
			for x in 0..<width {
				let i = rowOffset + x * 4
				let diff = abs(Int(pixels[i]) - bgR) + abs(Int(pixels[i + 1]) - bgG) + abs(Int(pixels[i + 2]) - bgB)
				if diff > 24 {
					minX = min(minX, x)
					maxX = max(maxX, x)
					minY = min(minY, y)
					maxY = max(maxY, y)
				}
			}
		}
		#expect(maxX >= minX && maxY >= minY)
		let pixelWidth = maxX - minX + 1
		let pixelHeight = maxY - minY + 1
		#expect(pixelWidth > 40 && pixelHeight > 10)
		#expect(Double(pixelWidth) > Double(pixelHeight) * 2.0)
	}

	@Test("Sustained 60-frame bidirectional GPU interop, buffer growth, checkpoint, and sync-vs-async determinism")
	func sustainedBidirectionalGpuInteropAndDynamicGrowthStress() throws {
		guard #available(macOS 26.0, iOS 26.0, *) else { return }
		let metallibPath = try #require(BoilMetallibLocator.locate())
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 8_192,
			maxContacts: 32_768,
			powerProfile: .performance,
			enableMetalGPU: true,
			gpuRenderActive: true,
			metallibPath: metallibPath
		))
		#expect(world.metalDeviceRawPointer() != nil)

		let context = try Metal4DeviceContext(world: world, label: "BoilStressTest")
		#expect(context.matchesWorldDevice(world))
		let renderer = try Metal4SceneRenderer(context: context)

		let floorShape = try world.createPlaneShape(normal: Vec3f(x: 0.0, y: 1.0, z: 0.0), constant: 0.0)
		_ = try world.createBody(BodyDesc(
			shape: floorShape,
			motionType: .static,
			userData: boilUserColor(60, 74, 96)
		))
		let cubeShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.45, y: 0.45, z: 0.45))
		let sphereShape = try world.createSphereShape(radius: 0.35)
		var initialDescs: [BodyDesc] = []
		initialDescs.reserveCapacity(32)
		for i in 0..<32 {
			let gx = Double((i % 8) - 4) * 1.4
			let gz = Double((i / 8) - 2) * 1.4
			initialDescs.append(BodyDesc(
				shape: i % 2 == 0 ? cubeShape : sphereShape,
				position: WorldPos.meters(gx, 3.0 + Double(i % 3) * 0.8, gz),
				mass: 4.0,
				userData: boilUserColor(UInt8(120 + (i * 4) % 130), 170, 235)
			))
		}
		_ = try world.createBodiesBatch(initialDescs)

		let water = try world.createWater(
			origin: WorldPos.meters(-16.0, 0.0, -16.0),
			cellSize: 1.0,
			dimX: 32,
			dimY: 16,
			dimZ: 32,
			surfaceY: 1.5,
			density: 1_000.0,
			enable3DGPU: true
		)
		try world.setAsyncGpuStep(true)
		#expect(world.isAsyncGpuStepEnabled)

		world.optimizeBroadphase()
		try world.step(dt: 1.0 / 60.0, substeps: 1)

		// Verify zero-copy domain buffer acquisition via Metal4DomainGpuBuffer and raw lease release.
		let velGpuBuf = try Metal4DomainGpuBuffer.acquire(
			from: world,
			kind: .water3DVelocity,
			handle: water,
			channel: 0
		)
		#expect(velGpuBuf.gpuReady)
		#expect(velGpuBuf.allocationID > 0)
		#expect(velGpuBuf.byteLength > 0)
		#expect(velGpuBuf.activeDimX == 32 && velGpuBuf.activeDimY == 16 && velGpuBuf.activeDimZ == 32)

		let rawLease = try world.acquireDomainGpuBuffer(kind: .water3DVelocity, handle: water, channel: 0)
		#expect(rawLease.gpuReady)
		#expect(rawLease.allocationID == velGpuBuf.allocationID)
		let taken = rawLease.takeRetainedBufferRaw()
		#expect(taken != nil)
		BoilWorld.releaseNativeGpuObject(taken)
		#expect(rawLease.takeRetainedBufferRaw() == nil)

		let syncSnap = try world.gpuSyncEvent()
		let rawSyncEvent = try #require(syncSnap.sharedEventRaw)
		try world.setGpuReadFence(sharedEventRaw: rawSyncEvent, value: syncSnap.signaledValue)

		let camera = FloatingOriginCamera(
			origin: WorldPos.meters(0.0, 2.0, 0.0),
			yaw: 0.55,
			pitch: 0.36,
			distance: 22.0,
			fovYRadians: Float.pi / 3.0
		)
		let waterOverlay = Metal4WaterOverlay(waterHandle: water, useDirect3DGpuVelocity: true)
		let poseInterpolator = PoseInterpolator(initialCapacity: 128)
		try poseInterpolator.captureInitial(world: world, cameraOrigin: camera.origin)

		let dt = 1.0 / 60.0
		for frameIndex in 0..<60 {
			if frameIndex == 15 {
				// Batch-spawn 4,500 dynamic bodies to force Metal4SceneRenderer instance buffer growth past 4,096.
				var burst: [BodyDesc] = []
				burst.reserveCapacity(4_500)
				for i in 0..<4_500 {
					let ix = i % 25
					let iz = (i / 25) % 18
					let iy = i / (25 * 18)
					burst.append(BodyDesc(
						shape: sphereShape,
						position: WorldPos.meters(
							(Double(ix) - 12.0) * 0.9,
							4.0 + Double(iy) * 0.9,
							(Double(iz) - 9.0) * 0.9
						),
						mass: 1.5,
						userData: boilUserColor(UInt8(90 + (ix * 6)), UInt8(110 + (iz * 7)), UInt8(160 + (iy * 9)))
					))
				}
				_ = try world.createBodiesBatch(burst)
				world.optimizeBroadphase()
			}

			try world.step(dt: dt, substeps: 1)

			if frameIndex == 35 {
				let hashBeforeCheckpoint = world.stateHash
				let checkpoint = try world.exportCheckpoint()
				#expect(!checkpoint.isEmpty)
				try world.importCheckpoint(checkpoint)
				#expect(world.stateHash == hashBeforeCheckpoint)
				try poseInterpolator.captureAfterStep(world: world, cameraOrigin: camera.origin)
				poseInterpolator.snap()
			} else {
				try poseInterpolator.captureAfterStep(world: world, cameraOrigin: camera.origin)
			}

			let alpha: Float = (frameIndex % 2 == 0) ? 0.5 : 1.0
			let capture = try renderer.renderOffscreen(
				world: world,
				frame: Metal4FrameDescriptor(
					camera: camera,
					clearColor: SIMD4<Double>(0.03, 0.05, 0.09, 1.0),
					waters: [waterOverlay],
					timeSeconds: Float(frameIndex) * Float(dt),
					interpolationAlpha: alpha
				),
				width: 240,
				height: 135,
				poseInterpolator: poseInterpolator
			)
			#expect(capture.stats.lastGpuError == nil, "GPU error on frame \(frameIndex): \(capture.stats.lastGpuError ?? "")")
			#expect(capture.stats.usedDirectGpuBuffer, "Expected direct GPU buffer on frame \(frameIndex)")
			#expect(capture.stats.waitedOnBoilSyncEvent, "Expected Boil sync event wait on frame \(frameIndex)")
			#expect(capture.nonBackgroundPixelCount > 500, "Too few rendered pixels on frame \(frameIndex)")
		}

		try world.waitGpuIdle()
		#expect(world.bodyCount >= 4_500)

		// 20-step sync vs. async GPU determinism proof on two identical 3D-water worlds.
		func makeDeterminismPair(asyncGpu: Bool) throws -> (world: BoilWorld, water: Handle) {
			let w = try BoilWorld(desc: WorldDesc(
				maxBodies: 128,
				maxContacts: 1_024,
				workerThreads: 2,
				powerProfile: .performance,
				enableMetalGPU: true,
				gpuRenderActive: false,
				metallibPath: metallibPath
			))
			let ws = try w.createWater(
				origin: WorldPos.meters(0.0, 0.0, 0.0),
				cellSize: 1.0,
				dimX: 32,
				dimY: 16,
				dimZ: 32,
				surfaceY: 1.5,
				density: 1_000.0,
				enable3DGPU: true
			)
			let s = try w.createSphereShape(radius: 0.75)
			_ = try w.createBody(BodyDesc(
				shape: s,
				position: WorldPos.meters(0.0, 2.2, 0.0),
				linearVelocity: Vec3d(x: 0.4, y: -2.0, z: 0.2),
				motionType: .dynamic,
				mass: 120.0
			))
			try w.setAsyncGpuStep(asyncGpu)
			w.optimizeBroadphase()
			return (w, ws)
		}

		let syncPair = try makeDeterminismPair(asyncGpu: false)
		let asyncPair = try makeDeterminismPair(asyncGpu: true)
		for _ in 0..<20 {
			try syncPair.world.step(dt: dt, substeps: 1)
			try asyncPair.world.step(dt: dt, substeps: 1)
		}
		try syncPair.world.waitGpuIdle()
		try asyncPair.world.waitGpuIdle()

		#expect(syncPair.world.stateHash == asyncPair.world.stateHash)
		let samplePoint = WorldPos.meters(0.0, 1.0, 0.0)
		let syncSample = try syncPair.world.sampleWater(syncPair.water, at: samplePoint)
		let asyncSample = try asyncPair.world.sampleWater(asyncPair.water, at: samplePoint)
		#expect(abs(syncSample.surfaceY - asyncSample.surfaceY) < 1.0e-5)
		#expect(abs(syncSample.depth - asyncSample.depth) < 1.0e-5)

		let syncVelBuf = try Metal4DomainGpuBuffer.acquire(
			from: syncPair.world,
			kind: .water3DVelocity,
			handle: syncPair.water,
			channel: 0
		)
		let asyncVelBuf = try Metal4DomainGpuBuffer.acquire(
			from: asyncPair.world,
			kind: .water3DVelocity,
			handle: asyncPair.water,
			channel: 0
		)
		#expect(syncVelBuf.gpuReady && asyncVelBuf.gpuReady)
		#expect(syncVelBuf.byteLength > 0)
		#expect(syncVelBuf.byteLength == asyncVelBuf.byteLength)
		#expect(syncVelBuf.activeDimX == asyncVelBuf.activeDimX)
		#expect(syncVelBuf.activeDimY == asyncVelBuf.activeDimY)
		#expect(syncVelBuf.activeDimZ == asyncVelBuf.activeDimZ)
		#expect(syncVelBuf.buffer.storageMode == .shared && asyncVelBuf.buffer.storageMode == .shared)
		let velByteCount = Int(syncVelBuf.byteLength)
		#expect(syncVelBuf.buffer.length >= velByteCount && asyncVelBuf.buffer.length >= velByteCount)
		let syncHasNonZero = UnsafeRawBufferPointer(start: syncVelBuf.buffer.contents(), count: velByteCount).contains { $0 != 0 }
		#expect(syncHasNonZero, "Expected non-trivial 3D FP16 water velocity field after 20 steps")
		#expect(memcmp(syncVelBuf.buffer.contents(), asyncVelBuf.buffer.contents(), velByteCount) == 0)
	}

	@Test("Metal4ExternalBufferCache ping-pong retains 2 resident buffers with zero eviction churn")
	func externalBufferCachePingPongHasZeroChurn() throws {
		guard #available(macOS 26.0, iOS 26.0, *) else { return }
		let context = try Metal4DeviceContext(label: "BoilExternalCachePingPongTest")
		let cache = Metal4ExternalBufferCache()
		let bufA = try #require(context.device.makeBuffer(length: 1024, options: [.storageModeShared]))
		let bufB = try #require(context.device.makeBuffer(length: 1024, options: [.storageModeShared]))
		let bufC = try #require(context.device.makeBuffer(length: 1024, options: [.storageModeShared]))

		func makeDomainBuffer(_ buffer: any MTLBuffer, allocationID: UInt64) -> Metal4DomainGpuBuffer {
			Metal4DomainGpuBuffer(
				buffer: buffer,
				gpuAddress: buffer.gpuAddress,
				byteLength: UInt64(buffer.length),
				allocationID: allocationID,
				activeDimX: 8,
				activeDimY: 4,
				activeDimZ: 4,
				allocDimX: 8,
				allocDimY: 4,
				allocDimZ: 4,
				elementFormat: .float16x4,
				channel: 0,
				gpuReady: true
			)
		}

		let domA = makeDomainBuffer(bufA, allocationID: 1)
		let domB = makeDomainBuffer(bufB, allocationID: 2)
		let domC = makeDomainBuffer(bufC, allocationID: 3)
		let key = Metal4ExternalBufferCache.CacheKey(
			domainKind: GpuDomainKind.water3DVelocity.rawValue,
			handleIndex: 42,
			handleGeneration: 1,
			channel: 0
		)

		let firstA = cache.register(domA, forKey: key, context: context)
		let firstB = cache.register(domB, forKey: key, context: context)
		#expect(ObjectIdentifier(firstA) == ObjectIdentifier(bufA))
		#expect(ObjectIdentifier(firstB) == ObjectIdentifier(bufB))
		#expect(context.isResidencyDirty)
		context.commitResidencyIfNeeded()
		#expect(!context.isResidencyDirty)
		#expect(cache.count == 1)
		#expect(cache.residentEntryCount == 2)
		#expect(cache.retiredCount == 0)
		#expect(context.residencySet.allocationCount == 2)
		#expect(context.residencySet.containsAllocation(bufA))
		#expect(context.residencySet.containsAllocation(bufB))

		// Alternating between the 2 resident buffers must hit with zero residency mutations or retirements.
		for i in 0..<20 {
			let expected = (i % 2 == 0) ? bufA : bufB
			let dom = (i % 2 == 0) ? domA : domB
			let resolved = cache.register(dom, forKey: key, context: context)
			#expect(ObjectIdentifier(resolved) == ObjectIdentifier(expected))
			#expect(!context.isResidencyDirty)
			#expect(cache.retiredCount == 0)
			#expect(cache.residentEntryCount == 2)
			#expect(context.residencySet.allocationCount == 2)
		}

		// A 3rd distinct allocation evicts the LRU buffer (bufA; bufB was most recently used).
		let firstC = cache.register(domC, forKey: key, context: context)
		#expect(ObjectIdentifier(firstC) == ObjectIdentifier(bufC))
		#expect(cache.count == 1)
		#expect(cache.residentEntryCount == 2)
		#expect(cache.retiredCount == 1)
		#expect(context.isResidencyDirty)

		cache.reclaim(context: context)
		context.commitResidencyIfNeeded()
		#expect(cache.retiredCount == 0)
		#expect(context.residencySet.allocationCount == 2)
		#expect(!context.residencySet.containsAllocation(bufA))
		#expect(context.residencySet.containsAllocation(bufB))
		#expect(context.residencySet.containsAllocation(bufC))

		// bufB remains resident and hits with zero residency churn.
		let hitB = cache.register(domB, forKey: key, context: context)
		#expect(ObjectIdentifier(hitB) == ObjectIdentifier(bufB))
		#expect(!context.isResidencyDirty)
		#expect(cache.retiredCount == 0)

		// High-generation handles that differ only in the top 8 bits (which collided under the old 24-bit truncation) remain distinct.
		let highGenKeyA = Metal4ExternalBufferCache.CacheKey(
			domainKind: GpuDomainKind.water3DVelocity.rawValue,
			handleIndex: 42,
			handleGeneration: 0x0100_0001,
			channel: 0
		)
		let highGenKeyB = Metal4ExternalBufferCache.CacheKey(
			domainKind: GpuDomainKind.water3DVelocity.rawValue,
			handleIndex: 42,
			handleGeneration: 0x0200_0001,
			channel: 0
		)
		let highGenChannelKey = Metal4ExternalBufferCache.CacheKey(
			domainKind: GpuDomainKind.water3DVelocity.rawValue,
			handleIndex: 42,
			handleGeneration: 0x0100_0001,
			channel: 1
		)
		#expect(highGenKeyA != highGenKeyB)
		#expect(highGenKeyA != highGenChannelKey)
		let resolvedHighA = cache.register(domA, forKey: highGenKeyA, context: context)
		let resolvedHighB = cache.register(domB, forKey: highGenKeyB, context: context)
		let resolvedHighCh1 = cache.register(domC, forKey: highGenChannelKey, context: context)
		#expect(ObjectIdentifier(resolvedHighA) == ObjectIdentifier(bufA))
		#expect(ObjectIdentifier(resolvedHighB) == ObjectIdentifier(bufB))
		#expect(ObjectIdentifier(resolvedHighCh1) == ObjectIdentifier(bufC))
		#expect(cache.count == 4)

		cache.clear(context: context)
		context.commitResidencyIfNeeded()
		#expect(cache.count == 0)
		#expect(cache.residentEntryCount == 0)
		#expect(cache.retiredCount == 0)
		#expect(context.residencySet.allocationCount == 0)
	}

	@Test("Exemplar 1: Rigid bodies, CCD & all 12 joints")
	func rigidCcdJointsExemplar() throws {
		try runExemplarTest(id: .rigidCcdJoints, initialSteps: 150) { _, _ in }
	}

	@Test("Exemplar 2: Planetary rover, deformable soil & plume scour")
	func planetaryRoverSoilExemplar() throws {
		try runExemplarTest(id: .planetaryRoverSoil, initialSteps: 150) { _, capture in
			#expect(capture.stats.terrainVertexCount >= 1024)
			#expect(capture.stats.computeDispatched)
		}
	}

	@Test("Exemplar 3: Ocean hydrodynamics, Archimedes & floating cloth")
	func oceanHydrodynamicsExemplar() throws {
		try runExemplarTest(id: .oceanHydrodynamics, initialSteps: 150) { _, capture in
			#expect(capture.stats.waterVertexCount >= 256)
			#expect(capture.stats.dynamicTriangleCount > 0)
			#expect(capture.stats.computeDispatched)
		}
	}

	@Test("Exemplar 4: Stratospheric aero, rocket staging & thermal ablation")
	func aeroRocketThermalExemplar() throws {
		try runExemplarTest(id: .aeroRocketThermal, initialSteps: 150) { _, _ in }
	}

	@Test("Exemplar 5: Continuum FEM, tearing cloth, gas membrane, parachute, hair & mini-Moon")
	func continuumSoftFemHairExemplar() throws {
		try runExemplarTest(id: .continuumSoftFemHair, initialSteps: 120) { _, capture in
			#expect(capture.stats.dynamicTriangleCount > 0)
			#expect(capture.stats.lineCount > 0)
		}
	}

	@Test("Exemplar 6: Space 10^15 m, EVA, relativity & universal fields")
	func spaceEvaFieldsExemplar() throws {
		try runExemplarTest(id: .spaceEvaFields, initialSteps: 120) { exemplar, capture in
			#expect(capture.stats.lineCount > 0)
			#expect(exemplar.camera.origin.cellX == 244_140_625_000)
		}
	}

	@Test("Exemplar 7: Parallel characters, 16-bone ragdolls & spatial queries")
	func actorsRagdollQueriesExemplar() throws {
		try runExemplarTest(id: .actorsRagdollQueries, initialSteps: 120) { _, capture in
			#expect(capture.stats.lineCount > 0)
			#expect(capture.stats.instanceCount >= 32)
		}
	}

	@Test("Exemplar 8: Unified Apple Silicon 120 Hz multi-domain budget")
	func unifiedAppleSiliconExemplar() throws {
		try runExemplarTest(id: .unifiedAppleSilicon, initialSteps: 120) { _, capture in
			#expect(capture.stats.terrainVertexCount > 0)
			#expect(capture.stats.waterVertexCount > 0)
			#expect(capture.stats.dynamicTriangleCount > 0)
			#expect(capture.stats.instanceCount >= 120)
		}
	}

	private func runExemplarTest(
		id: BoilExemplarID,
		initialSteps: Int,
		domainChecks: (any BoilExemplar, Metal4OffscreenCapture) -> Void
	) throws {
		let exemplar = try BoilExemplarRegistry.make(id: id)
		try exemplar.advance(steps: initialSteps)

		let initialVerification = exemplar.verifyInvariants()
		#expect(
			initialVerification.passed,
			"[\(id.rawValue)] pre-action invariants failed: \(formatVerification(initialVerification))"
		)

		try exemplar.triggerPrimaryAction()
		try exemplar.advance(steps: 20)

		let postActionVerification = exemplar.verifyInvariants()
		#expect(
			postActionVerification.passed,
			"[\(id.rawValue)] post-action invariants failed: \(formatVerification(postActionVerification))"
		)

		guard #available(macOS 26.0, iOS 26.0, *) else { return }
		let context = try Metal4DeviceContext()
		let renderer = try Metal4SceneRenderer(context: context)
		let capture = try renderer.renderOffscreen(
			world: exemplar.world,
			frame: exemplar.makeFrameDescriptor(),
			width: 320,
			height: 180
		)
		#expect(capture.nonBackgroundPixelCount > 200)
		#expect(capture.distinctColorBuckets >= 6)
		#expect(capture.stats.instanceCount > 0)

		domainChecks(exemplar, capture)
	}

	private func formatVerification(_ result: ExemplarVerificationResult) -> String {
		if result.metrics.isEmpty { return result.summary }
		let formatted = result.metrics.map { "\($0.name)=\($0.value)" }.joined(separator: ", ")
		return "\(result.summary) | metrics: [\(formatted)]"
	}
}

// Boil Physics Engine — Comprehensive Swift 6 Wrapper & C11 ABI v2 Unit Tests
// SPDX-License-Identifier: MIT

import Boil
import BoilC
import BoilMetal4
import Foundation
import simd
import Testing

@Suite("Boil Swift 6 Wrapper Tests")
struct BoilWrapperTests {
	@Test("ABI version, CPU-only world, and Metal 4 device capability report")
	func abiVersionAndGpuDeviceInfo() throws {
		#expect(BoilWorld.abiVersion >= 2)
		#expect(MemoryLayout<BoilBodyRenderInstance>.stride == 80)

		let cpuWorld = try BoilWorld(desc: WorldDesc(
			maxBodies: 256,
			maxContacts: 1_024,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			gpuRenderActive: false,
			metallibPath: nil
		))
		let cpuStatus = try cpuWorld.gpuStatus()
		#expect(!cpuStatus.metalReady)
		#expect(!cpuStatus.libraryLoaded)
		let cpuInfo = try cpuWorld.gpuDeviceInfo()
		#expect(!cpuInfo.libraryLoaded)

		let metallibPath = try #require(BoilMetallibLocator.locate())
		let gpuWorld = try BoilWorld(desc: WorldDesc(
			maxBodies: 256,
			maxContacts: 1_024,
			powerProfile: .balanced,
			enableMetalGPU: true,
			gpuRenderActive: false,
			metallibPath: metallibPath
		))
		let gpuStatus = try gpuWorld.gpuStatus()
		#expect(gpuStatus.metalReady)
		#expect(gpuStatus.libraryLoaded)

		let info = try gpuWorld.gpuDeviceInfo()
		#expect(!info.deviceName.isEmpty)
		#expect(info.recommendedMaxWorkingSetBytes > 0)
		#expect(info.maxThreadsPerThreadgroup > 0)
		#expect(info.unifiedMemory)
		#expect(info.supportsMetal4)
		#expect(info.libraryLoaded)
	}

	@Test("WorldPos 4096 m normalization and sub-millimeter precision at 10^15 m")
	func worldPosInterstellarPrecision() throws {
		let cellAt1e15: Int64 = 244_140_625_000
		#expect(Double(cellAt1e15) * WorldPos.cellSize == 1.0e15)

		// Canonical 4096 m normalization into [-2048, 2048) on all axes.
		let fromMeters = WorldPos.meters(4096.0 * 3.0 + 2048.0, -2049.0, 2047.5)
		#expect(fromMeters.cellX == 4)
		#expect(fromMeters.localX == -2048.0)
		#expect(fromMeters.cellY == -1)
		#expect(fromMeters.localY == 2047.0)
		#expect(fromMeters.cellZ == 0)
		#expect(fromMeters.localZ == 2047.5)

		// Normalization starting at 10^15 m preserves exact integer cell transitions.
		let normalized = WorldPos(
			cellX: cellAt1e15, cellY: 0, cellZ: 0,
			localX: 2048.25, localY: -2048.5, localZ: 4096.0
		)
		#expect(normalized.cellX == cellAt1e15 + 1)
		#expect(normalized.localX == -2047.75)
		#expect(normalized.cellY == -1)
		#expect(normalized.localY == 2047.5)
		#expect(normalized.cellZ == 1)
		#expect(normalized.localZ == 0.0)

		// Sub-millimeter relativeOffset(from:) in both SIMD3<Double> and SIMD3<Float> at 10^15 m.
		let base = WorldPos(
			cellX: cellAt1e15, cellY: -12, cellZ: 34,
			localX: 0.0, localY: -1.25, localZ: 10.0
		)
		let target = WorldPos(
			cellX: cellAt1e15, cellY: -12, cellZ: 34,
			localX: 0.0005, localY: -1.25025, localZ: 10.00075
		)
		let deltaD: SIMD3<Double> = target.relativeOffset(from: base)
		#expect(abs(deltaD.x - 0.0005) < 1.0e-12)
		#expect(abs(deltaD.y - (-0.00025)) < 1.0e-12)
		#expect(abs(deltaD.z - 0.00075) < 1.0e-12)

		let deltaF: SIMD3<Float> = target.relativeOffset(from: base)
		#expect(abs(deltaF.x - 0.0005) < 1.0e-6)
		#expect(abs(deltaF.y - (-0.00025)) < 1.0e-6)
		#expect(abs(deltaF.z - 0.00075) < 1.0e-6)

		// Cross-cell boundary residual at 10^15 m.
		let left = WorldPos(cellX: cellAt1e15, localX: 2047.999)
		let right = WorldPos(cellX: cellAt1e15 + 1, localX: -2047.999)
		let crossD: SIMD3<Double> = right.relativeOffset(from: left)
		let crossF: SIMD3<Float> = right.relativeOffset(from: left)
		#expect(abs(crossD.x - 0.002) < 1.0e-12)
		#expect(abs(crossF.x - 0.002) < 1.0e-5)
	}

	@Test("Handle generation invalidation, invalid arguments, and unsupported operations")
	func handleGenerationInvalidationAndErrors() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 128,
			maxContacts: 512,
			powerProfile: .cpuOnly,
			enableMetalGPU: false
		))

		let shape = try world.createSphereShape(radius: 0.5)
		let bodyA = try world.createBody(BodyDesc(shape: shape, position: WorldPos.meters(0, 2, 0), mass: 2.0))
		let bodyB = try world.createBody(BodyDesc(shape: shape, position: WorldPos.meters(2, 2, 0), mass: 2.0))
		let joint = try world.createJoint(JointDesc(kind: .fixed, bodyA: bodyA, bodyB: bodyB))

		// Destroyed joint handle is rejected.
		#expect(world.destroyJoint(joint))
		#expect(!world.destroyJoint(joint))
		#expect(throws: BoilError.invalidHandle) {
			_ = try world.jointReaction(joint)
		}
		#expect(throws: BoilError.invalidHandle) {
			_ = try world.jointReactionEx(joint)
		}
		#expect(throws: BoilError.invalidHandle) {
			try world.setJointEnabled(joint, enabled: true)
		}

		// Destroyed body handle is rejected, including after slot reuse with incremented generation.
		#expect(world.destroyBody(bodyA))
		#expect(!world.destroyBody(bodyA))
		#expect(throws: BoilError.invalidHandle) {
			_ = try world.bodyPose(bodyA)
		}
		#expect(throws: BoilError.invalidHandle) {
			_ = try world.bodyVelocity(bodyA)
		}
		#expect(throws: BoilError.invalidHandle) {
			try world.setBodyPose(bodyA, pose: .identity)
		}
		let bodyAReused = try world.createBody(BodyDesc(shape: shape, position: WorldPos.meters(0, 4, 0), mass: 2.0))
		#expect(bodyAReused != bodyA)
		#expect(bodyAReused.generation != bodyA.generation || bodyAReused.index != bodyA.index)
		#expect(throws: BoilError.invalidHandle) {
			_ = try world.bodyPose(bodyA)
		}
		_ = try world.bodyPose(bodyAReused)

		// Destroyed shape handle is rejected.
		let ephemeralShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.5, y: 0.5, z: 0.5))
		#expect(world.destroyShape(ephemeralShape))
		#expect(!world.destroyShape(ephemeralShape))
		#expect(throws: BoilError.invalidHandle) {
			_ = try world.createBody(BodyDesc(shape: ephemeralShape))
		}

		// Invalid arguments throw BoilError.invalidArgument.
		#expect(throws: BoilError.invalidArgument) {
			_ = try world.createSphereShape(radius: -1.0)
		}
		#expect(throws: BoilError.invalidArgument) {
			try world.importCheckpoint(Data())
		}
		let wheel = WheelDesc()
		#expect(throws: BoilError.invalidArgument) {
			_ = try world.createVehicleEx(
				kind: .wheeled,
				chassis: bodyB,
				wheels: [wheel],
				contactWidths: [0.3, 0.3]
			)
		}

		// Planar grid info query on a spherical terrain throws BoilError.unsupported.
		let spherical = try world.createSphericalTerrain(
			center: .origin,
			radiusMeters: 100.0,
			faceResolution: 8
		)
		#expect(throws: BoilError.unsupported) {
			_ = try world.terrainGridInfo(spherical)
		}
	}

	@Test("Enum raw-value parity and DofMask vs JointDofLockMask bit polarity")
	func enumParityAndDofPolarity() {
		// DofMask: bit = 1 means FREE.
		#expect(DofMask.tx.rawValue == (1 << 0))
		#expect(DofMask.ty.rawValue == (1 << 1))
		#expect(DofMask.tz.rawValue == (1 << 2))
		#expect(DofMask.rx.rawValue == (1 << 3))
		#expect(DofMask.ry.rawValue == (1 << 4))
		#expect(DofMask.rz.rawValue == (1 << 5))
		#expect(DofMask.all.rawValue == 0x3F)
		#expect(DofMask.plane2D.rawValue == 0x23)

		// JointDofLockMask: bit = 1 means LOCKED (exposed as `.all` in Swift wrapper).
		#expect(JointDofLockMask.none.rawValue == 0x00)
		#expect(JointDofLockMask.tx.rawValue == (1 << 0))
		#expect(JointDofLockMask.ty.rawValue == (1 << 1))
		#expect(JointDofLockMask.tz.rawValue == (1 << 2))
		#expect(JointDofLockMask.rx.rawValue == (1 << 3))
		#expect(JointDofLockMask.ry.rawValue == (1 << 4))
		#expect(JointDofLockMask.rz.rawValue == (1 << 5))
		#expect(JointDofLockMask.all.rawValue == 0x3F)

		// CharacterGroundState
		#expect(CharacterGroundState.onGround.rawValue == 0)
		#expect(CharacterGroundState.onSteepGround.rawValue == 1)
		#expect(CharacterGroundState.notSupported.rawValue == 2)
		#expect(CharacterGroundState.inAir.rawValue == 3)

		// All 12 JointKind values (0...11)
		let expectedJointKinds: [(JointKind, UInt8)] = [
			(.fixed, 0),
			(.point, 1),
			(.distance, 2),
			(.hinge, 3),
			(.slider, 4),
			(.cone, 5),
			(.swingTwist, 6),
			(.sixDof, 7),
			(.gear, 8),
			(.rackAndPinion, 9),
			(.pulley, 10),
			(.path, 11),
		]
		#expect(expectedJointKinds.count == 12)
		for (kind, raw) in expectedJointKinds {
			#expect(kind.rawValue == raw)
			#expect(JointKind(rawValue: raw) == kind)
		}

		// VehicleKind (0...2)
		#expect(VehicleKind.wheeled.rawValue == 0)
		#expect(VehicleKind.tracked.rawValue == 1)
		#expect(VehicleKind.motorcycle.rawValue == 2)

		// AtmosphereModel (0...2)
		#expect(AtmosphereModel.legacyExponential.rawValue == 0)
		#expect(AtmosphereModel.exponentialIdealGas.rawValue == 1)
		#expect(AtmosphereModel.hydrostaticLapse.rawValue == 2)

		// ThermalState (0...3)
		#expect(ThermalState.nominal.rawValue == 0)
		#expect(ThermalState.fair.rawValue == 1)
		#expect(ThermalState.serious.rawValue == 2)
		#expect(ThermalState.critical.rawValue == 3)
	}

	@Test("Two-pass count queries and zero-copy UnsafeMutableBufferPointer snapshots")
	func twoPassCountQueriesAndZeroCopyBuffers() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 512,
			maxContacts: 4_096,
			powerProfile: .cpuOnly,
			enableMetalGPU: false
		))

		// Static plane + dynamic sphere to produce drained ContactEvents.
		let plane = try world.createPlaneShape(normal: Vec3f(x: 0, y: 1, z: 0), constant: 0.0)
		_ = try world.createBody(BodyDesc(shape: plane, motionType: .static))
		let sphere = try world.createSphereShape(radius: 0.5)
		let dropPos = WorldPos.meters(0.0, 0.55, 0.0)
		_ = try world.createBody(BodyDesc(
			shape: sphere,
			position: dropPos,
			linearVelocity: Vec3d(x: 0, y: -3.0, z: 0),
			motionType: .dynamic,
			mass: 5.0
		))

		// Soft cloth (6x5 = 30 vertices)
		let cloth = try world.createCloth(
			origin: WorldPos.meters(-4.0, 3.0, 0.0),
			nx: 6,
			nz: 5,
			spacing: 0.35,
			totalMass: 2.0,
			pinTopCorners: true,
			horizontalXZ: false
		)
		let softVerts = try world.softVertices(cloth)
		#expect(softVerts.count == 30)
		let softTris = try world.softTriangleIndices(cloth)
		#expect(!softTris.isEmpty)
		#expect(softTris.count % 3 == 0)
		#expect(softTris.allSatisfy { $0 < UInt32(softVerts.count) })
		let softEdges = try world.softEdgeIndices(cloth)
		#expect(!softEdges.isEmpty)
		#expect(softEdges.count % 2 == 0)
		#expect(softEdges.allSatisfy { $0 < UInt32(softVerts.count) })

		// FEM box (4x3x2)
		let fem = try world.createFemBox(
			origin: WorldPos.meters(4.0, 2.0, 0.0),
			nx: 4,
			ny: 3,
			nz: 2,
			halfExtents: Vec3f(x: 0.8, y: 0.5, z: 0.4),
			desc: FemSolidDesc(hasFloor: true, floorY: -2.0)
		)
		let femStats = try world.femStats(fem)
		let femVerts = try world.femVertices(fem)
		#expect(femVerts.count > 0)
		#expect(femVerts.count == Int(femStats.vertexCount))
		let femTris = try world.femSurfaceTriangleIndices(fem)
		#expect(!femTris.isEmpty)
		#expect(femTris.count % 3 == 0)
		#expect(femTris.allSatisfy { $0 < UInt32(femVerts.count) })

		// Hair grid (4 strands x 6 vertices = 24 vertices)
		let hair = try world.createHairGrid(
			origin: WorldPos.meters(8.0, 3.0, 0.0),
			strandCount: 4,
			vertsPerStrand: 6,
			segmentLength: 0.15,
			massPerVertex: 0.02
		)
		let hairVerts = try world.hairVertices(hair)
		#expect(hairVerts.count == 24)
		let strandOffsets = try world.hairStrandOffsets(hair)
		#expect(strandOffsets.count >= 4)
		#expect(strandOffsets.first == 0)
		#expect(strandOffsets.last == UInt32(hairVerts.count))
		for i in 1..<strandOffsets.count {
			#expect(strandOffsets[i] >= strandOffsets[i - 1])
		}

		// 16-bone humanoid ragdoll
		let ragdoll = try world.createHumanoidRagdoll16(
			rootPose: WorldPose(position: WorldPos.meters(-8.0, 3.0, 0.0), rotation: .identity)
		)
		let bones = try world.ragdollBones(ragdoll)
		#expect(bones.count == 16)

		// 4-wheel vehicle
		let chassisShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.8, y: 0.3, z: 1.5))
		let chassis = try world.createBody(BodyDesc(
			shape: chassisShape,
			position: WorldPos.meters(0.0, 1.0, -5.0),
			motionType: .dynamic,
			mass: 900.0
		))
		let wheels = [
			WheelDesc(localAttach: Vec3f(x: -0.8, y: -0.1, z: 1.1), isSteerable: true),
			WheelDesc(localAttach: Vec3f(x: 0.8, y: -0.1, z: 1.1), isSteerable: true),
			WheelDesc(localAttach: Vec3f(x: -0.8, y: -0.1, z: -1.1), isSteerable: false),
			WheelDesc(localAttach: Vec3f(x: 0.8, y: -0.1, z: -1.1), isSteerable: false),
		]
		let vehicle = try world.createVehicle(kind: .wheeled, chassis: chassis, wheels: wheels)
		let wheelStates = try world.vehicleWheels(vehicle)
		#expect(wheelStates.count == 4)

		// Planar terrain & shallow water for direct zero-copy buffer copies.
		let tW: UInt32 = 8
		let tH: UInt32 = 8
		let initialHeights = (0..<Int(tW * tH)).map { Float($0) * 0.05 }
		let terrain = try world.createTerrain(
			origin: WorldPos.meters(-20.0, 0.0, -20.0),
			width: tW,
			height: tH,
			initialHeights: initialHeights,
			deformable: true
		)
		let tInfo = try world.terrainGridInfo(terrain)
		#expect(tInfo.sampleCount == Int(tW * tH))
		var terrainBuf = [Float](repeating: -999.0, count: tInfo.sampleCount)
		let terrainCopied = try terrainBuf.withUnsafeMutableBufferPointer { buf throws(BoilError) in
			try world.copyTerrainHeights(terrain, into: buf)
		}
		#expect(terrainCopied == tInfo.sampleCount)
		for i in 0..<tInfo.sampleCount {
			#expect(abs(terrainBuf[i] - initialHeights[i]) < 1.0e-5)
		}

		let water = try world.createWater(
			origin: WorldPos.meters(16.0, 0.0, 0.0),
			cellSize: 1.0,
			dimX: 8,
			dimY: 4,
			dimZ: 8,
			surfaceY: 0.0,
			density: 1_000.0,
			enable3DGPU: false
		)
		let wInfo = try world.waterGridInfo(water)
		#expect(wInfo.shallowSampleCount == 64)
		var waterBuf = [Float](repeating: -999.0, count: wInfo.shallowSampleCount)
		let waterCopied = try waterBuf.withUnsafeMutableBufferPointer { buf throws(BoilError) in
			try world.copyWaterSurface(water, into: buf)
		}
		#expect(waterCopied == wInfo.shallowSampleCount)
		#expect(waterBuf.allSatisfy { $0.isFinite })

		world.optimizeBroadphase()
		for _ in 0..<10 {
			try world.step(dt: 1.0 / 60.0, substeps: 2)
		}

		// Two-pass drainContacts() returns non-empty contacts, then drains empty.
		let contacts = try world.drainContacts()
		#expect(!contacts.isEmpty)
		let drainedAgain = try world.drainContacts()
		#expect(drainedAgain.isEmpty)

		// Zero-copy snapshotRenderInstances(into:) matches snapshotRenderInstanceCount().
		let expectedCount = Int(try world.snapshotRenderInstanceCount(activeOnly: false))
		#expect(expectedCount >= 19) // plane + drop sphere + 16 ragdoll bones + chassis + terrain
		var instBuf = [BoilBodyRenderInstance](repeating: BoilBodyRenderInstance(), count: expectedCount)
		let instWritten = try instBuf.withUnsafeMutableBufferPointer { buf throws(BoilError) in
			try world.snapshotRenderInstances(cameraOrigin: .origin, activeOnly: false, into: buf)
		}
		#expect(instWritten == expectedCount)
		#expect(instBuf.allSatisfy { $0.position_rel.x.isFinite && $0.position_rel.y.isFinite && $0.position_rel.z.isFinite })
	}

	@Test("BCK1 v5 checkpoint determinism round-trip with terrain, SDF layer, water, and bodies")
	func checkpointDeterminismRoundTrip() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 512,
			maxContacts: 4_096,
			powerProfile: .cpuOnly,
			enableMetalGPU: false
		))

		let terrain = try world.createTerrainEx(TerrainDesc(
			origin: WorldPos.meters(-16.0, 0.0, -16.0),
			width: 32,
			height: 32,
			cellScale: Vec3f(x: 1, y: 1, z: 1),
			initialHeights: [Float](repeating: 1.0, count: 32 * 32),
			deformable: true,
			attachSdfLayer: true,
			sdfVoxelSize: 0.5,
			craterEnergyThresholdJ: 100.0
		))
		let crater = try world.applyTerrainCrater(
			terrain,
			worldPoint: WorldPos.meters(0.0, 1.0, 0.0),
			kineticEnergyJ: 5.0e5,
			footprintRadius: 2.5
		)
		#expect(crater.deformed)
		let tunnelVol = try world.carveTerrainTunnel(
			terrain,
			start: WorldPos.meters(-6.0, -2.0, -6.0),
			end: WorldPos.meters(6.0, -2.0, -6.0),
			radius: 1.2
		)
		#expect(tunnelVol > 0.0)

		_ = try world.createWater(
			origin: WorldPos.meters(6.0, 0.0, 4.0),
			cellSize: 1.0,
			dimX: 16,
			dimY: 8,
			dimZ: 16,
			surfaceY: 1.5,
			density: 1_000.0,
			enable3DGPU: false
		)

		let boxShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.5, y: 0.5, z: 0.5))
		let sphereShape = try world.createSphereShape(radius: 0.45)
		let capsuleShape = try world.createCapsuleShape(halfHeight: 0.4, radius: 0.25)
		let bodyA = try world.createBody(BodyDesc(
			shape: boxShape,
			position: WorldPos.meters(-1.5, 4.2, 0.0),
			linearVelocity: Vec3d(x: 0.8, y: 0.0, z: 0.3),
			mass: 6.0
		))
		let bodyB = try world.createBody(BodyDesc(
			shape: sphereShape,
			position: WorldPos.meters(0.5, 5.0, 0.2),
			linearVelocity: Vec3d(x: -0.6, y: 0.0, z: 0.2),
			mass: 4.0
		))
		_ = try world.createBody(BodyDesc(
			shape: capsuleShape,
			position: WorldPos.meters(6.0, 2.2, 4.0),
			mass: 3.5
		))
		_ = try world.createJoint(JointDesc(
			kind: .distance,
			bodyA: bodyA,
			bodyB: bodyB,
			minLimit: 1.8,
			maxLimit: 2.6
		))

		world.optimizeBroadphase()

		let dt = 1.0 / 60.0
		for _ in 0..<30 {
			try world.step(dt: dt, substeps: 2)
		}

		let checkpoint = try world.exportCheckpoint()
		#expect(!checkpoint.isEmpty)
		let hashAtCheckpoint = world.stateHash

		for _ in 0..<30 {
			try world.step(dt: dt, substeps: 2)
		}
		let hashA = world.stateHash
		#expect(hashA != hashAtCheckpoint)

		try world.importCheckpoint(checkpoint)
		#expect(world.stateHash == hashAtCheckpoint)

		for _ in 0..<30 {
			try world.step(dt: dt, substeps: 2)
		}
		let hashB = world.stateHash
		#expect(hashA == hashB)
	}

	@Test("Momentum-conserving mass change, ejection, split, and weld")
	func bodyMassConservationSplitAndWeld() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 128,
			maxContacts: 512,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		let sphereShape = try world.createSphereShape(radius: 0.5)
		let weldedShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.8, y: 0.5, z: 0.5))

		// 1a. setBodyMassPropsConserving with zero COM shift conserves linear momentum p = m * v and angular momentum L = I * w.
		let m0: Double = 10.0
		let v0 = SIMD3<Double>(6.0, -2.0, 1.0)
		let w0 = SIMD3<Double>(0.0, 2.0, 0.0)
		let body = try world.createBody(BodyDesc(
			shape: sphereShape,
			position: WorldPos.meters(0, 0, 0),
			linearVelocity: Vec3d(v0),
			angularVelocity: Vec3d(w0),
			motionType: .dynamic,
			mass: Float(m0),
			inertiaDiag: Vec3f(x: 2.0, y: 2.0, z: 2.0),
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		let m1: Double = 20.0
		try world.setBodyMassPropsConserving(
			body,
			newMass: Float(m1),
			newInertiaDiag: Vec3f(x: 4.0, y: 4.0, z: 4.0),
			comShiftLocal: .zero
		)
		let vel1 = try world.bodyVelocity(body)
		let v1 = vel1.linear.simd
		#expect(simd_length(v1 * m1 - v0 * m0) < 1.0e-4)
		#expect(simd_length(vel1.angular.simd * 4.0 - w0 * 2.0) < 1.0e-4)

		// 1b. Non-zero COM shift transfers velocity kinematically: v_new = v_old + omega x r_shift.
		let shift = SIMD3<Double>(0.25, 0.0, 0.0)
		try world.setBodyMassPropsConserving(
			body,
			newMass: Float(m1),
			newInertiaDiag: Vec3f(x: 4.0, y: 4.0, z: 4.0),
			comShiftLocal: Vec3d(shift)
		)
		let v1Shifted = try world.bodyVelocity(body).linear.simd
		let expectedShifted = v1 + simd_cross(vel1.angular.simd, shift)
		#expect(simd_length(v1Shifted - expectedShifted) < 1.0e-4)
		let v1ForEject = v1Shifted

		// 2. ejectBodyMass conserves total momentum: (m1 - dm) * v2 + dm * vExhaust == m1 * v1.
		let dm: Double = 4.0
		let vExhaust = SIMD3<Double>(-50.0, 0.0, 0.0)
		try world.ejectBodyMass(
			body,
			massKg: dm,
			localOffset: .zero,
			exhaustVelocityWorld: Vec3d(vExhaust)
		)
		let v2 = try world.bodyVelocity(body).linear.simd
		let m2 = m1 - dm
		#expect(v2.x > v1ForEject.x)
		#expect(simd_length(v2 * m2 + vExhaust * dm - v1ForEject * m1) < 1.0e-3)

		// 3. splitBodyConserving invalidates parent and conserves total linear momentum across children.
		let fracA: Double = 0.25
		let (childA, childB) = try world.splitBodyConserving(
			body,
			massFractionA: fracA,
			localOffsetA: Vec3d(x: -0.4, y: 0.0, z: 0.0),
			separationImpulseWorld: Vec3d(x: 12.0, y: -3.0, z: 0.0),
			shapeA: sphereShape,
			shapeB: sphereShape
		)
		#expect(childA.isValid)
		#expect(childB.isValid)
		#expect(throws: BoilError.invalidHandle) {
			_ = try world.bodyPose(body)
		}
		let vChildA = try world.bodyVelocity(childA).linear.simd
		let vChildB = try world.bodyVelocity(childB).linear.simd
		let pChildren = vChildA * (m2 * fracA) + vChildB * (m2 * (1.0 - fracA))
		#expect(simd_length(pChildren - v2 * m2) < 1.0e-3)

		// 4. weldBodiesConserving invalidates bodyB and conserves total linear momentum in bodyA.
		let wMassA: Double = 3.0
		let wMassB: Double = 7.0
		let wVelA = SIMD3<Double>(4.0, 1.0, -2.0)
		let wVelB = SIMD3<Double>(-2.0, 3.0, 5.0)
		let weldA = try world.createBody(BodyDesc(
			shape: sphereShape,
			position: WorldPos.meters(10.0, 0.0, 0.0),
			linearVelocity: Vec3d(wVelA),
			motionType: .dynamic,
			mass: Float(wMassA),
			inertiaDiag: Vec3f(x: 1.0, y: 1.0, z: 1.0),
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		let weldB = try world.createBody(BodyDesc(
			shape: sphereShape,
			position: WorldPos.meters(11.0, 0.0, 0.0),
			linearVelocity: Vec3d(wVelB),
			motionType: .dynamic,
			mass: Float(wMassB),
			inertiaDiag: Vec3f(x: 2.0, y: 2.0, z: 2.0),
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		try world.weldBodiesConserving(bodyA: weldA, bodyB: weldB, weldedShape: weldedShape)
		#expect(throws: BoilError.invalidHandle) {
			_ = try world.bodyPose(weldB)
		}
		let vWelded = try world.bodyVelocity(weldA).linear.simd
		let expectedVel = (wVelA * wMassA + wVelB * wMassB) / (wMassA + wMassB)
		#expect(simd_length(vWelded - expectedVel) < 1.0e-4)
	}

	@Test("Driftfall shapes, sensors, collision groups, capture mass, and batch destroy")
	func driftfallShapesSensorsCollisionGroupsAndBatchDestroy() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 256,
			maxContacts: 2_048,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: .zero
		))

		// 1. createScaledShape: unit sphere scaled (2.0, 1.0, 0.5) emits ellipsoid half_extents (2.0, 1.0, 0.5).
		let unitSphere = try world.createSphereShape(radius: 1.0)
		let ellipsoidShape = try world.createScaledShape(child: unitSphere, scale: Vec3f(x: 2.0, y: 1.0, z: 0.5))
		let ellipsoidBody = try world.createBody(BodyDesc(
			shape: ellipsoidShape,
			position: WorldPos.meters(0.0, 0.0, 0.0),
			motionType: .static
		))

		// 2. createTransformedShape: local translation + rotation reflected in render instance snapshot.
		let smallBox = try world.createBoxShape(halfExtents: Vec3f(x: 0.5, y: 0.5, z: 0.5))
		let localRotQ = simd_quatf(angle: Float.pi * 0.5, axis: SIMD3<Float>(0.0, 1.0, 0.0))
		let transformedShape = try world.createTransformedShape(
			child: smallBox,
			localPos: Vec3f(x: 1.5, y: -0.5, z: 0.25),
			localRot: Quatf(localRotQ)
		)
		let transformedBody = try world.createBody(BodyDesc(
			shape: transformedShape,
			position: WorldPos.meters(10.0, 0.0, 0.0),
			motionType: .static
		))

		let initialInstances = try world.snapshotRenderInstances(cameraOrigin: .origin, activeOnly: false)
		let ellipsoidInst = try #require(initialInstances.first {
			$0.body.index == ellipsoidBody.index && $0.body.generation == ellipsoidBody.generation
		})
		#expect(ellipsoidInst.shape_kind == ShapeKind.sphere.rawValue)
		#expect(abs(ellipsoidInst.half_extents.x - 2.0) < 1.0e-5)
		#expect(abs(ellipsoidInst.half_extents.y - 1.0) < 1.0e-5)
		#expect(abs(ellipsoidInst.half_extents.z - 0.5) < 1.0e-5)

		let transformedInst = try #require(initialInstances.first {
			$0.body.index == transformedBody.index && $0.body.generation == transformedBody.generation
		})
		#expect(transformedInst.shape_kind == ShapeKind.box.rawValue)
		#expect(abs(transformedInst.position_rel.x - 11.5) < 1.0e-4)
		#expect(abs(transformedInst.position_rel.y - (-0.5)) < 1.0e-4)
		#expect(abs(transformedInst.position_rel.z - 0.25) < 1.0e-4)
		let emittedRot = simd_quatf(transformedInst.rotation)
		#expect(abs(simd_dot(emittedRot.vector, localRotQ.vector)) > 0.999)

		// 3. setBodyIsSensor: dynamic sphere passes straight through a static sensor wall without bouncing.
		let wallShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.5, y: 2.0, z: 2.0))
		let sensorWall = try world.createBody(BodyDesc(
			shape: wallShape,
			position: WorldPos.meters(20.0, 0.0, 0.0),
			motionType: .static
		))
		try world.setBodyIsSensor(sensorWall, isSensor: true)
		let sensorInstances = try world.snapshotRenderInstances(cameraOrigin: .origin, activeOnly: false)
		let sensorInst = try #require(sensorInstances.first {
			$0.body.index == sensorWall.index && $0.body.generation == sensorWall.generation
		})
		#expect((sensorInst.flags & 1) == 1)

		let probeSphere = try world.createSphereShape(radius: 0.5)
		let sensorRunner = try world.createBody(BodyDesc(
			shape: probeSphere,
			position: WorldPos.meters(17.5, 0.0, 0.0),
			linearVelocity: Vec3d(x: 10.0, y: 0.0, z: 0.0),
			motionType: .dynamic,
			mass: 2.0,
			linearDamping: 0.0,
			angularDamping: 0.0
		))

		// 4. setBodyCollisionGroup: two dynamic spheres sharing non-zero group pass straight through each other.
		let groupA = try world.createBody(BodyDesc(
			shape: probeSphere,
			position: WorldPos.meters(0.0, 12.0, 0.0),
			linearVelocity: Vec3d(x: 5.0, y: 0.0, z: 0.0),
			motionType: .dynamic,
			mass: 2.0,
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		let groupB = try world.createBody(BodyDesc(
			shape: probeSphere,
			position: WorldPos.meters(3.0, 12.0, 0.0),
			linearVelocity: Vec3d(x: -5.0, y: 0.0, z: 0.0),
			motionType: .dynamic,
			mass: 2.0,
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		try world.setBodyCollisionGroup(groupA, group: 7, subgroup: 1)
		try world.setBodyCollisionGroup(groupB, group: 7, subgroup: 1)

		world.optimizeBroadphase()
		for _ in 0..<40 {
			try world.step(dt: 1.0 / 60.0, substeps: 1)
		}

		let runnerPose = try world.bodyPose(sensorRunner)
		let runnerVel = try world.bodyVelocity(sensorRunner)
		#expect(runnerPose.position.localX > 21.0)
		#expect(runnerVel.linear.x > 5.0)

		let poseGA = try world.bodyPose(groupA)
		let poseGB = try world.bodyPose(groupB)
		let velGA = try world.bodyVelocity(groupA)
		let velGB = try world.bodyVelocity(groupB)
		#expect(poseGA.position.localX > 2.0)
		#expect(poseGB.position.localX < 1.0)
		#expect(velGA.linear.x > 4.0)
		#expect(velGB.linear.x < -4.0)

		// 5. isBodyAlive & captureBodyMass momentum conservation.
		let m0: Double = 10.0
		let v0 = SIMD3<Double>(4.0, -1.0, 2.0)
		let catcher = try world.createBody(BodyDesc(
			shape: probeSphere,
			position: WorldPos.meters(0.0, 24.0, 0.0),
			linearVelocity: Vec3d(v0),
			motionType: .dynamic,
			mass: Float(m0),
			inertiaDiag: Vec3f(x: 2.0, y: 2.0, z: 2.0),
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		#expect(world.isBodyAlive(catcher))
		#expect(!world.isBodyAlive(.invalid))

		let dm: Double = 5.0
		let vPacket = SIMD3<Double>(-8.0, 5.0, 1.0)
		try world.captureBodyMass(
			catcher,
			massKg: dm,
			localOffset: .zero,
			packetVelocityWorld: Vec3d(vPacket)
		)
		let vAfter = try world.bodyVelocity(catcher).linear.simd
		let pExpected = v0 * m0 + vPacket * dm
		let pActual = vAfter * (m0 + dm)
		#expect(simd_length(pActual - pExpected) < 1.0e-3)

		// 6. destroyBodiesBatch(quietNoWake:) keeps sleeping neighbor asleep and invalidates destroyed handles.
		let sleeper = try world.createBody(BodyDesc(
			shape: probeSphere,
			position: WorldPos.meters(0.0, 40.0, 0.0),
			motionType: .dynamic,
			mass: 3.0,
			startActive: false
		))
		let batch = [
			try world.createBody(BodyDesc(shape: probeSphere, position: WorldPos.meters(0.9, 40.0, 0.0), mass: 1.0)),
			try world.createBody(BodyDesc(shape: probeSphere, position: WorldPos.meters(-0.9, 40.0, 0.0), mass: 1.0)),
			try world.createBody(BodyDesc(shape: probeSphere, position: WorldPos.meters(0.0, 40.9, 0.0), mass: 1.0)),
		]
		#expect(world.destroyBodiesBatch([], quietNoWake: true) == 0)
		#expect(world.destroyBodiesBatch(batch, quietNoWake: true) == 3)
		for handle in batch {
			#expect(!world.isBodyAlive(handle))
			#expect(throws: BoilError.invalidHandle) {
				_ = try world.bodyPose(handle)
			}
		}
		#expect(world.isBodyAlive(sleeper))
		#expect(!world.isBodyActive(sleeper))
	}

	@Test("Frames, gravity sources, joints, terrain edit log, hydrodynamics, soft bodies, and characters")
	func framesGravityJointsTerrainLogHydroSoftAndCharacters() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 256,
			maxContacts: 2_048,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		#expect(world.stepCount == 0)

		// 1. Reference frames: setFrameKinematics, reparentFrame, frameWorldState.
		let parentFrame = try world.createFrame(localOrigin: WorldPos.meters(10.0, 0.0, 0.0))
		let childFrame = try world.createFrame(localOrigin: WorldPos.meters(2.0, 0.0, 0.0))
		try world.setFrameKinematics(
			parentFrame,
			velocity: Vec3d(x: 3.0, y: 0.0, z: 0.0),
			acceleration: Vec3d(x: 0.5, y: 0.0, z: 0.0),
			angularVelocity: Vec3d(x: 0.0, y: 1.0, z: 0.0),
			angularAcceleration: Vec3d(x: 0.0, y: 0.25, z: 0.0)
		)
		let parentState = try world.frameWorldState(parentFrame)
		#expect(abs(parentState.origin.localX - 10.0) < 1.0e-6)
		#expect(abs(parentState.linearVelocity.x - 3.0) < 1.0e-6)
		#expect(abs(parentState.linearAcceleration.x - 0.5) < 1.0e-6)
		#expect(abs(parentState.angularVelocity.y - 1.0) < 1.0e-6)
		#expect(abs(parentState.angularAcceleration.y - 0.25) < 1.0e-6)

		try world.reparentFrame(childFrame, newParent: parentFrame)
		let childState = try world.frameWorldState(childFrame)
		#expect(abs(childState.origin.localX - 12.0) < 1.0e-6)
		#expect(abs(childState.linearVelocity.x - 3.0) < 1.0e-6)
		#expect(throws: BoilError.invalidArgument) {
			try world.reparentFrame(parentFrame, newParent: childFrame)
		}

		// 2. Gravity sources: setGravitySourceActive & setGravitySourceCenter.
		let gravId = try world.addGravitySource(
			center: WorldPos.meters(100.0, 0.0, 0.0),
			muGM: 1.0e5,
			surfaceRadius: 1.0
		)
		let probe = WorldPos.meters(90.0, 0.0, 0.0)
		#expect(world.sampleGravity(at: probe).x > 500.0)
		try world.setGravitySourceActive(id: gravId, active: false)
		#expect(simd_length(world.sampleGravity(at: probe).simd) < 1.0e-6)
		try world.setGravitySourceActive(id: gravId, active: true)
		try world.setGravitySourceCenter(id: gravId, center: WorldPos.meters(80.0, 0.0, 0.0))
		#expect(world.sampleGravity(at: probe).x < -500.0)
		world.clearGravitySources()

		// 3. Joints: setJointFatigueYield, setJointCollideConnected, setJointSixDofLimits.
		let boxShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.5, y: 0.5, z: 0.5))
		let jA = try world.createBody(BodyDesc(shape: boxShape, position: WorldPos.meters(-2.0, 6.0, 0.0), mass: 5.0))
		let jB = try world.createBody(BodyDesc(shape: boxShape, position: WorldPos.meters(-1.2, 6.0, 0.0), mass: 5.0))
		let joint = try world.createJoint(JointDesc(kind: .sixDof, bodyA: jA, bodyB: jB))
		try world.setJointFatigueYield(joint, fatigueThresholdN: 100.0, fatigueDecayRate: 0.2, yieldForceN: 250.0)
		try world.setJointCollideConnected(joint, collideConnected: false)
		try world.setJointSixDofLimits(
			joint,
			dofLimitedMask: [.tx, .ty, .rz],
			dofMin: (-0.5, -0.25, 0.0, 0.0, 0.0, -0.4),
			dofMax: (0.5, 0.25, 0.0, 0.0, 0.0, 0.4)
		)
		#expect(throws: BoilError.invalidArgument) {
			try world.setJointSixDofLimits(joint, dofLimitedMask: [.tx], dofMin: [0.0], dofMax: [1.0])
		}

		// 4. Terrain edit log export & replay onto a fresh terrain verifying matching heights.
		let flatHeights = [Float](repeating: 1.0, count: 32 * 32)
		let terrainOrigin = WorldPos.meters(-16.0, 0.0, -16.0)
		let terrainA = try world.createTerrain(
			origin: terrainOrigin,
			width: 32,
			height: 32,
			initialHeights: flatHeights,
			deformable: true
		)
		let crater = try world.applyTerrainCrater(
			terrainA,
			worldPoint: WorldPos.meters(0.0, 1.0, 0.0),
			kineticEnergyJ: 5.0e5,
			footprintRadius: 3.0
		)
		#expect(crater.deformed)
		let centerHeightA = try world.sampleTerrainHeight(terrainA, at: WorldPos.meters(0.0, 0.0, 0.0))
		let cornerHeightA = try world.sampleTerrainHeight(terrainA, at: WorldPos.meters(-15.0, 0.0, -15.0))
		#expect(centerHeightA < 1.0)
		let editLog = try world.exportTerrainEditLog(terrainA)
		#expect(!editLog.isEmpty)

		let replayWorld = try BoilWorld(desc: WorldDesc(
			maxBodies: 64,
			maxContacts: 256,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		let terrainB = try replayWorld.createTerrain(
			origin: terrainOrigin,
			width: 32,
			height: 32,
			initialHeights: flatHeights,
			deformable: true
		)
		try replayWorld.replayTerrainEditLog(terrainB, data: editLog)
		let centerHeightB = try replayWorld.sampleTerrainHeight(terrainB, at: WorldPos.meters(0.0, 0.0, 0.0))
		let cornerHeightB = try replayWorld.sampleTerrainHeight(terrainB, at: WorldPos.meters(-15.0, 0.0, -15.0))
		#expect(abs(centerHeightB - centerHeightA) < 1.0e-5)
		#expect(abs(cornerHeightB - cornerHeightA) < 1.0e-5)

		// 5. Hydrodynamic surfaces & per-body buoyancy params.
		let water = try world.createWater(
			origin: WorldPos.meters(0.0, 0.0, 0.0),
			cellSize: 1.0,
			dimX: 16,
			dimY: 4,
			dimZ: 16,
			surfaceY: 2.0,
			density: 1_000.0,
			enable3DGPU: false
		)
		let boat = try world.createBody(BodyDesc(
			shape: boxShape,
			position: WorldPos.meters(8.0, 1.0, 8.0),
			linearVelocity: Vec3d(x: 4.0, y: 0.0, z: 0.0),
			motionType: .dynamic,
			mass: 500.0
		))
		let hydroIdx = try world.addHydroSurface(
			water: water,
			surface: AeroSurfaceExDesc(
				body: boat,
				localCp: Vec3f(x: 0.0, y: 0.0, z: -0.5),
				localNormal: Vec3f(x: 0.0, y: 0.0, z: 1.0),
				localChord: Vec3f(x: 1.0, y: 0.0, z: 0.0),
				area: 0.4
			)
		)
		try world.setHydroSurfaceDeflection(water: water, surfaceIndex: hydroIdx, deflectionRad: 0.25)
		try world.setBodyBuoyancyParams(
			water: water,
			body: boat,
			displacedVolumeM3: 1.5,
			ballastMassKg: 200.0,
			cobOffsetLocal: Vec3f(x: 0.0, y: -0.2, z: 0.0),
			addedMassDiag: Vec3f(x: 50.0, y: 120.0, z: 30.0)
		)

		// 6. Soft body vertex count, sleeping toggle, and ignored body list.
		let cloth = try world.createCloth(
			origin: WorldPos.meters(24.0, 3.0, 0.0),
			nx: 5,
			nz: 4,
			spacing: 0.3,
			totalMass: 1.5,
			pinTopCorners: true,
			horizontalXZ: false
		)
		#expect(try world.softVertexCount(cloth) == 20)
		try world.setSoftSleeping(cloth, sleeping: true)
		#expect(world.isSoftSleeping(cloth))
		try world.setSoftSleeping(cloth, sleeping: false)
		#expect(!world.isSoftSleeping(cloth))
		try world.addSoftIgnoredBody(cloth, body: boat)

		// 7. Character mass, ignored bodies, and force integration.
		let character = try world.createCharacter(CharacterDesc(
			position: WorldPos.meters(40.0, 2.0, 0.0),
			mass: 80.0,
			applyGravity: false
		))
		try world.setCharacterMass(character, massKg: 100.0)
		try world.setCharacterIgnoredBodies(character, bodies: [boat, jA])
		world.optimizeBroadphase()
		for _ in 0..<10 {
			try world.applyCharacterForce(character, force: Vec3d(x: 500.0, y: 0.0, z: 0.0))
			try world.step(dt: 1.0 / 60.0, substeps: 1)
		}
		#expect(world.stepCount == 10)
		let charState = try world.characterState(character)
		#expect(charState.velocity.x > 0.5)
		#expect(charState.position.localX > 40.0)
		let boatPose = try world.bodyPose(boat)
		#expect(boatPose.position.localX.isFinite && boatPose.position.localY.isFinite && boatPose.position.localZ.isFinite)

		try world.setCharacterIgnoredBodies(character, bodies: [])
		try world.step(dt: 1.0 / 60.0, substeps: 1)
		#expect(world.stepCount == 11)
	}

	@Test("Filtered ray casts, multi-hit rayCastAll, overlapSphereDetailed, and overlapCapsule")
	func filteredAndMultiHitSpatialQueries() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 64,
			maxContacts: 256,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		let sphere = try world.createSphereShape(radius: 0.5)
		let sSensor = try world.createBody(BodyDesc(
			shape: sphere,
			position: WorldPos.meters(4.0, 0.0, 0.0),
			layer: 1,
			motionType: .static
		))
		try world.setBodyIsSensor(sSensor, isSensor: true)
		let sLayer2 = try world.createBody(BodyDesc(
			shape: sphere,
			position: WorldPos.meters(8.0, 0.0, 0.0),
			layer: 2,
			motionType: .static
		))
		let sLayer1 = try world.createBody(BodyDesc(
			shape: sphere,
			position: WorldPos.meters(12.0, 0.0, 0.0),
			layer: 1,
			motionType: .static
		))
		world.optimizeBroadphase()

		let origin = WorldPos.meters(0.0, 0.0, 0.0)
		let dir = Vec3d(x: 1.0, y: 0.0, z: 0.0)

		// Default filter hits the sensor sphere first.
		let hitSensor = try world.rayCast(origin: origin, direction: dir, maxDistance: 20.0, filter: QueryFilter())
		#expect(hitSensor.hit)
		#expect(hitSensor.body == sSensor)
		#expect(abs(hitSensor.distance - 3.5) < 1.0e-3)

		// includeSensors: false skips sSensor and hits sLayer2.
		let hitNoSensor = try world.rayCast(
			origin: origin,
			direction: dir,
			maxDistance: 20.0,
			filter: QueryFilter(includeSensors: false)
		)
		#expect(hitNoSensor.hit)
		#expect(hitNoSensor.body == sLayer2)
		#expect(abs(hitNoSensor.distance - 7.5) < 1.0e-3)

		// layerMask filters to layer 1 only (with includeSensors: false -> hits sLayer1).
		let hitLayer1 = try world.rayCast(
			origin: origin,
			direction: dir,
			maxDistance: 20.0,
			filter: QueryFilter(layerMask: UInt64(1) << 1, includeSensors: false)
		)
		#expect(hitLayer1.hit)
		#expect(hitLayer1.body == sLayer1)
		#expect(abs(hitLayer1.distance - 11.5) < 1.0e-3)

		// ignoreBody skips sLayer2 and hits sLayer1.
		let hitIgnored = try world.rayCast(
			origin: origin,
			direction: dir,
			maxDistance: 20.0,
			filter: QueryFilter(ignoreBody: sLayer2, includeSensors: false)
		)
		#expect(hitIgnored.hit)
		#expect(hitIgnored.body == sLayer1)

		// rayCastAll returns aligned spheres sorted in ascending distance order.
		let allNoSensors = try world.rayCastAll(
			origin: origin,
			direction: dir,
			maxDistance: 20.0,
			filter: QueryFilter(includeSensors: false)
		)
		#expect(allNoSensors.count == 2)
		#expect(allNoSensors[0].body == sLayer2)
		#expect(allNoSensors[1].body == sLayer1)
		#expect(allNoSensors[0].distance < allNoSensors[1].distance)

		let allWithSensors = try world.rayCastAll(origin: origin, direction: dir, maxDistance: 20.0)
		#expect(allWithSensors.count == 3)
		#expect(allWithSensors.map(\.body) == [sSensor, sLayer2, sLayer1])
		#expect(allWithSensors[0].distance < allWithSensors[1].distance)
		#expect(allWithSensors[1].distance < allWithSensors[2].distance)

		// overlapSphereDetailed respects includeSensors and layerMask.
		let sphereHitsNoSensor = try world.overlapSphereDetailed(
			center: WorldPos.meters(8.0, 0.0, 0.0),
			radius: 4.5,
			filter: QueryFilter(includeSensors: false)
		)
		let sphereBodiesNoSensor = Set(sphereHitsNoSensor.map(\.body))
		#expect(!sphereBodiesNoSensor.contains(sSensor))
		#expect(sphereBodiesNoSensor.contains(sLayer2))
		#expect(sphereBodiesNoSensor.contains(sLayer1))
		#expect(sphereHitsNoSensor.allSatisfy { $0.penetration >= 0.0 && $0.normal.x.isFinite })

		let sphereHitsLayer2 = try world.overlapSphereDetailed(
			center: WorldPos.meters(8.0, 0.0, 0.0),
			radius: 4.5,
			filter: QueryFilter(layerMask: UInt64(1) << 2)
		)
		#expect(sphereHitsLayer2.count == 1)
		#expect(sphereHitsLayer2[0].body == sLayer2)

		// overlapCapsule spans all 3 spheres and obeys includeSensors & ignoreBody filters.
		let capStart = WorldPos.meters(3.5, 0.0, 0.0)
		let capEnd = WorldPos.meters(12.5, 0.0, 0.0)
		let capAll = try world.overlapCapsule(pointA: capStart, pointB: capEnd, radius: 0.6)
		#expect(Set(capAll.map(\.body)) == Set([sSensor, sLayer2, sLayer1]))

		let capNoSensor = try world.overlapCapsule(
			pointA: capStart,
			pointB: capEnd,
			radius: 0.6,
			filter: QueryFilter(includeSensors: false)
		)
		#expect(Set(capNoSensor.map(\.body)) == Set([sLayer2, sLayer1]))

		let capIgnored = try world.overlapCapsule(
			pointA: capStart,
			pointB: capEnd,
			radius: 0.6,
			filter: QueryFilter(ignoreBody: sLayer2, includeSensors: false)
		)
		#expect(capIgnored.count == 1)
		#expect(capIgnored[0].body == sLayer1)
	}

	@Test("Mars CO2 atmosphere, extended water, Kepler orbital elements, and filtered capsule/closest queries")
	func marsAtmosphereWaterExKeplerAndFilteredSweeps() throws {
		#expect(Boil.BoilMetallibLocator.locate() != nil)

		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 64,
			maxContacts: 256,
			powerProfile: .cpuOnly,
			enableMetalGPU: false
		))

		let sphere = try world.createSphereShape(radius: 0.5)
		let craft = try world.createBody(BodyDesc(
			shape: sphere,
			position: WorldPos.meters(0.0, 2.0, 0.0),
			motionType: .dynamic,
			mass: 50.0
		))

		// 1. Mars CO2 atmosphere gas constants, gusts, and extended air sampling.
		try world.setAtmosphereEx(AtmosphereDesc(
			seaLevelDensity: 0.020,
			scaleHeight: 11_100.0,
			vacuumCutoffAltitude: 120_000.0,
			ambientWind: .zero
		))
		_ = try world.addAeroSurfaceEx(AeroSurfaceExDesc(body: craft, area: 2.0))

		#expect(throws: BoilError.invalidArgument) {
			try world.setAtmosphereGasAndGusts(
				seaLevelPressurePa: 610.0,
				gasConstantR: -10.0,
				temperatureK: 210.0,
				adiabaticIndex: 1.29,
				gustStrength: 3.5,
				gustFrequencyHz: 0.25,
				wakeJacobiIterations: 8,
				defaultMagnusCoeff: 0.25
			)
		}
		try world.setAtmosphereGasAndGusts(
			seaLevelPressurePa: 610.0,
			gasConstantR: 188.9,
			temperatureK: 210.0,
			adiabaticIndex: 1.29,
			gustStrength: 3.5,
			gustFrequencyHz: 0.25,
			wakeJacobiIterations: 8,
			defaultMagnusCoeff: 0.25
		)
		try world.step(dt: 1.0 / 60.0, substeps: 1)

		let air = try world.sampleAirEx(at: .origin)
		#expect(abs(air.temperatureK - 210.0) < 0.25)
		#expect(abs(air.pressure - 610.0) < 1.0)
		let expectedSpeedOfSound = Float((1.29 * 188.9 * 210.0).squareRoot())
		#expect(abs(air.speedOfSound - expectedSpeedOfSound) < 0.25)
		#expect(abs(air.speedOfSound - 226.2) < 0.25)
		#expect(simd_length(air.windVelocity.simd) > 0.0)

		// 2. Extended water volume creation and absolute pressure sampling.
		let waterDesc = WaterDescEx(
			cellSize: 1.0,
			dimX: 16,
			dimY: 8,
			dimZ: 16,
			surfaceY: 2.0,
			restDepth: 5.0,
			viscosity: 0.1,
			enable3DGPU: false,
			autoAddedMass: true
		)
		#expect(waterDesc.restDepth == 5.0)
		#expect(waterDesc.viscosity == 0.1)
		#expect(waterDesc.autoAddedMass)
		let water = try world.createWaterEx(waterDesc)
		let waterSample = try world.sampleWaterEx(water, at: .origin)
		#expect(waterSample.submerged)
		#expect(abs(waterSample.depth - 2.0) < 1.0e-3)
		#expect(waterSample.pressurePa > 101_325.0)
		let expectedPressurePa = 101_325.0 + waterDesc.density * 9.80665 * 2.0
		#expect(abs(waterSample.pressurePa - expectedPressurePa) < 50.0)

		// 3. Keplerian orbital elements on a circular orbit.
		let muGM = 3.986004418e14
		let radius = 7.0e6
		let vCirc = (muGM / radius).squareRoot()
		let sat = try world.createBody(BodyDesc(
			shape: sphere,
			position: WorldPos.meters(radius, 0.0, 0.0),
			linearVelocity: Vec3d(x: 0.0, y: vCirc, z: 0.0),
			motionType: .dynamic,
			mass: 100.0
		))
		let elements = try world.computeOrbitalElements(
			sat,
			primaryPosition: .origin,
			primaryVelocity: .zero,
			muGM: muGM
		)
		#expect(abs(elements.semiMajorAxis - radius) / radius < 1.0e-6)
		#expect(elements.eccentricity < 1.0e-6)
		#expect(abs(elements.periapsisR - radius) / radius < 1.0e-6)
		#expect(abs(elements.apoapsisR - radius) / radius < 1.0e-6)
		let expectedPeriod = 2.0 * Double.pi * ((radius * radius * radius) / muGM).squareRoot()
		#expect(abs(elements.periodS - expectedPeriod) / expectedPeriod < 1.0e-6)
		#expect(abs(elements.specificEnergy - (-muGM / (2.0 * radius))) < 1.0)

		// 4. Filtered capsule shape cast and closest point skipping sensor bodies.
		let sensor = try world.createBody(BodyDesc(
			shape: sphere,
			position: WorldPos.meters(103.0, 0.0, 0.0),
			motionType: .static
		))
		try world.setBodyIsSensor(sensor, isSensor: true)
		let solid = try world.createBody(BodyDesc(
			shape: sphere,
			position: WorldPos.meters(107.0, 0.0, 0.0),
			motionType: .static
		))
		world.optimizeBroadphase()

		let sweepWithSensors = try world.shapeCastCapsule(
			origin: WorldPos.meters(100.0, 0.0, 0.0),
			halfHeight: 0.25,
			radius: 0.25,
			displacement: Vec3d(x: 12.0, y: 0.0, z: 0.0),
			filter: QueryFilter(includeSensors: true)
		)
		#expect(sweepWithSensors.hit)
		#expect(sweepWithSensors.body == sensor)

		let sweepNoSensors = try world.shapeCastCapsule(
			origin: WorldPos.meters(100.0, 0.0, 0.0),
			halfHeight: 0.25,
			radius: 0.25,
			displacement: Vec3d(x: 12.0, y: 0.0, z: 0.0),
			filter: QueryFilter(includeSensors: false)
		)
		#expect(sweepNoSensors.hit)
		#expect(sweepNoSensors.body == solid)

		let closestWithSensors = try #require(try world.closestPoint(
			probe: WorldPos.meters(103.2, 0.0, 0.0),
			maxRadius: 10.0,
			filter: QueryFilter(includeSensors: true)
		))
		#expect(closestWithSensors.body == sensor)

		let closestNoSensors = try #require(try world.closestPoint(
			probe: WorldPos.meters(103.2, 0.0, 0.0),
			maxRadius: 10.0,
			filter: QueryFilter(includeSensors: false)
		))
		#expect(closestNoSensors.body == solid)
	}

	@Test("setBodyMotionType defaults succeed when transitioning to dynamic")
	func setBodyMotionTypeDefaultsToDynamic() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 16,
			maxContacts: 64,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: Vec3d(x: 0.0, y: -9.81, z: 0.0)
		))
		let box = try world.createBoxShape(halfExtents: Vec3f(x: 0.5, y: 0.5, z: 0.5))
		let body = try world.createBody(BodyDesc(
			shape: box,
			position: WorldPos.meters(0.0, 5.0, 0.0),
			motionType: .static
		))
		try world.setBodyMotionType(body, motionType: .dynamic)
		try world.step(dt: 1.0 / 60.0, substeps: 1)
		let pose = try world.bodyPose(body)
		#expect(pose.position.localY < 5.0)
	}

	@Test("createCloth default arguments produce a pinned vertical cloth matching C++ defaults")
	func createClothDefaultArgumentsMatchCpp() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 16,
			maxContacts: 64,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: Vec3d(x: 0.0, y: -9.81, z: 0.0)
		))
		let origin = WorldPos.meters(0.0, 5.0, 0.0)
		let nx: UInt32 = 4
		let nz: UInt32 = 3
		let spacing: Float = 0.5
		let cloth = try world.createCloth(
			origin: origin,
			nx: nx,
			nz: nz,
			spacing: spacing,
			totalMass: 2.0
		)

		let initial = try world.softVertices(cloth)
		#expect(initial.count == Int(nx * nz))
		// softVertices returns origin-relative local coordinates; horizontalXZ == false places rows along -Y with constant Z.
		#expect(abs(initial[Int(nx)].y - (-spacing)) < 1.0e-4)
		#expect(abs(initial[Int(nx)].z) < 1.0e-4)

		for _ in 0..<30 {
			try world.step(dt: 1.0 / 60.0, substeps: 1)
		}

		let stepped = try world.softVertices(cloth)
		// pinTopCorners == true keeps indices 0 and nx - 1 pinned at local y == 0 while interior top vertices sag.
		#expect(abs(stepped[0].y) < 1.0e-4)
		#expect(abs(stepped[Int(nx - 1)].y) < 1.0e-4)
		#expect(stepped[1].y < -1.0e-4)
	}

	@Test("Off-center compound snapshotRenderInstances shifts position_rel toward local bounds center")
	func offCenterCompoundRenderInstancePositionShift() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 16,
			maxContacts: 64,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		let box = try world.createBoxShape(halfExtents: Vec3f(x: 0.5, y: 0.5, z: 0.5))
		let compound = try world.createCompoundShape(children: [
			CompoundChildDesc(shape: box, localPos: Vec3f(x: 2.0, y: 0.0, z: 0.0)),
			CompoundChildDesc(shape: box, localPos: Vec3f(x: 4.0, y: 0.0, z: 0.0)),
		])
		_ = try world.createBody(BodyDesc(
			shape: compound,
			position: WorldPos.meters(10.0, 0.0, 0.0),
			motionType: .static
		))

		let instances = try world.snapshotRenderInstances(cameraOrigin: .origin, activeOnly: false)
		#expect(instances.count == 1)
		let inst = instances[0]
		#expect(abs(inst.position_rel.x - 13.0) < 1.0e-3)
		#expect(abs(inst.position_rel.y) < 1.0e-3)
		#expect(abs(inst.position_rel.z) < 1.0e-3)
		#expect(abs(inst.half_extents.x - 1.5) < 1.0e-2)
	}

	@Test("Open-duct force at offset, wake momentum/impulse injection, and origin recentering")
	func openDuctAirBreathingForceAtOffsetAndWakeMomentum() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 64,
			maxContacts: 256,
			powerProfile: .balanced,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		try world.setAtmosphereEx(AtmosphereDesc(
			spherical: false,
			seaLevelY: 0.0,
			seaLevelDensity: 1.225,
			scaleHeight: 8_500.0,
			vacuumCutoffAltitude: 120_000.0,
			ambientWind: .zero,
			enable3DWakeGrid: true,
			wakeOrigin: WorldPos.meters(-16.0, 0.0, -16.0),
			wakeCellSize: 2.0,
			wakeDim: 16
		))

		let airframeShape = try world.createBoxShape(halfExtents: Vec3f(x: 2.0, y: 0.5, z: 0.5))
		let airframe = try world.createBody(BodyDesc(
			shape: airframeShape,
			position: WorldPos.meters(0.0, 16.0, 0.0),
			rotation: .identity,
			motionType: .dynamic,
			mass: 100.0,
			inertiaDiag: Vec3f(x: 40.0, y: 120.0, z: 120.0),
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		try world.setBodyCanSleep(airframe, canSleep: false)

		// Underwing thrust (+X) at offset (0, -1, 0) produces +X linear acceleration and +Z pitch torque (r x F).
		try world.applyForceAtOffset(
			airframe,
			forceWorld: Vec3d(x: 600.0, y: 0.0, z: 0.0),
			localOffset: Vec3d(x: 0.0, y: -1.0, z: 0.0)
		)
		try world.step(dt: 1.0 / 60.0, substeps: 1)

		let vel = try world.bodyVelocity(airframe)
		#expect(vel.linear.x > 0.09)
		#expect(vel.angular.z > 0.08)

		let exhaustPos = WorldPos.meters(0.0, 16.0, 0.0)
		try world.injectAirWakeMomentum(
			at: exhaustPos,
			impulseNs: Vec3f(x: -500.0, y: 0.0, z: 0.0),
			rhoKgM3: 1.225,
			radiusMeters: 3.0
		)
		try world.injectAirWakeImpulse(
			at: exhaustPos,
			deltaVelocity: Vec3f(x: -2.0, y: 0.0, z: 0.0),
			radiusMeters: 3.0
		)

		let beforeShift = try world.sampleAirEx(at: exhaustPos)
		#expect(beforeShift.windVelocity.x < -1.0)

		// Shift wake origin by exact +2 cells (+4.0 m on X); world-space wake velocity is preserved.
		try world.setAirWakeOrigin(WorldPos.meters(-12.0, 0.0, -16.0))
		let afterShift = try world.sampleAirEx(at: exhaustPos)
		#expect(afterShift.windVelocity.x < -1.0)
		#expect(abs(afterShift.windVelocity.x - beforeShift.windVelocity.x) < 1.0e-2)
	}

	@Test("Aero surface live mutation and deactivation update lift diagnostics")
	func aeroSurfaceMutationAndDeactivation() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 64,
			maxContacts: 256,
			powerProfile: .balanced,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		try world.setAtmosphereEx(AtmosphereDesc(
			spherical: false,
			seaLevelY: 0.0,
			seaLevelDensity: 1.225,
			scaleHeight: 8_500.0,
			vacuumCutoffAltitude: 120_000.0,
			ambientWind: .zero
		))

		let wingShape = try world.createBoxShape(halfExtents: Vec3f(x: 1.0, y: 0.1, z: 2.0))
		let craft = try world.createBody(BodyDesc(
			shape: wingShape,
			position: WorldPos.meters(0.0, 100.0, 0.0),
			rotation: .identity,
			linearVelocity: Vec3d(x: 50.0, y: -5.0, z: 0.0),
			motionType: .dynamic,
			mass: 500.0,
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		try world.setBodyCanSleep(craft, canSleep: false)

		let baseSurface = AeroSurfaceExDesc(
			body: craft,
			localCp: .zero,
			localNormal: Vec3f(x: 0.0, y: 1.0, z: 0.0),
			localChord: Vec3f(x: 1.0, y: 0.0, z: 0.0),
			area: 2.0,
			clSlope: 5.5,
			stallAngleRad: 0.26,
			cd0: 0.02,
			aspectRatio: 8.0,
			oswaldEfficiency: 0.85,
			chordLen: 0.5
		)
		let surfIdx = try world.addAeroSurfaceEx(baseSurface)
		try world.step(dt: 1.0 / 60.0, substeps: 1)

		let baseDiag = try world.aeroSurfaceDiag(surfaceIndex: surfIdx)
		#expect(baseDiag.valid)
		#expect(baseDiag.aoaRad > 0.0)
		#expect(baseDiag.liftWorld.y > 0.0)

		var expandedSurface = baseSurface
		expandedSurface.area = 6.0
		try world.setAeroSurface(surfaceIndex: surfIdx, surface: expandedSurface)
		try world.step(dt: 1.0 / 60.0, substeps: 1)

		let expandedDiag = try world.aeroSurfaceDiag(surfaceIndex: surfIdx)
		#expect(expandedDiag.valid)
		#expect(expandedDiag.liftWorld.y > baseDiag.liftWorld.y * 2.0)

		try world.deactivateAeroSurface(surfaceIndex: surfIdx)
		try world.step(dt: 1.0 / 60.0, substeps: 1)

		let deactivatedDiag = try world.aeroSurfaceDiag(surfaceIndex: surfIdx)
		#expect(!deactivatedDiag.valid)
	}

	@Test("Galilean fuel burn preserves velocity with zero phantom thrust and full 3x3 inertia")
	func galileanFuelBurnAndFull3x3Inertia() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 32,
			maxContacts: 128,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		let shape = try world.createBoxShape(halfExtents: Vec3f(x: 1.0, y: 0.5, z: 2.0))
		let body = try world.createBody(BodyDesc(
			shape: shape,
			position: WorldPos.meters(0.0, 100.0, 0.0),
			linearVelocity: Vec3d(x: 300.0, y: 0.0, z: 0.0),
			angularVelocity: Vec3d(x: 0.0, y: 1.5, z: 0.0),
			motionType: .dynamic,
			mass: 1_000.0,
			inertiaDiag: Vec3f(x: 500.0, y: 500.0, z: 500.0),
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		try world.setBodyCanSleep(body, canSleep: false)

		try world.setBodyMassPropsEx(
			body,
			newMass: 900.0,
			comShiftLocal: .zero,
			ixx: 450.0, iyy: 450.0, izz: 450.0,
			mode: .galileanFuelBurn
		)
		let afterBurn = try world.bodyVelocity(body)
		#expect(afterBurn.linear.x == 300.0)
		#expect(afterBurn.linear.y == 0.0)
		#expect(afterBurn.linear.z == 0.0)
		#expect(afterBurn.angular.x.isFinite && afterBurn.angular.y.isFinite && afterBurn.angular.z.isFinite)

		try world.setBodyMassPropsEx(
			body,
			newMass: 900.0,
			comShiftLocal: .zero,
			ixx: 500.0, iyy: 400.0, izz: 350.0,
			ixy: 25.0, ixz: -10.0, iyz: 15.0,
			mode: .galileanConserveAngular
		)
		let afterAsym = try world.bodyVelocity(body)
		#expect(afterAsym.linear.x == 300.0)
		#expect(afterAsym.linear.y == 0.0)
		#expect(afterAsym.linear.z == 0.0)
		#expect(afterAsym.angular.x.isFinite && afterAsym.angular.y.isFinite && afterAsym.angular.z.isFinite)

		try world.step(dt: 1.0 / 60.0, substeps: 1)
		let steppedPose = try world.bodyPose(body)
		#expect(steppedPose.position.localX > 3.0)
	}

	@Test("Collision group subgroup pair matrix and ignored subgroup filtering")
	func collisionGroupSubgroupPairAndIgnoreFiltering() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 32,
			maxContacts: 256,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		let bouncyMat = try world.registerMaterial(MaterialDesc(
			frictionStatic: 0.0,
			frictionKinetic: 0.0,
			restitution: 0.9
		))
		let sphere = try world.createSphereShape(radius: 0.5)
		try world.configureCollisionGroup(42, enableSubgroups: true)

		let bodyA = try world.createBody(BodyDesc(
			shape: sphere,
			position: WorldPos.meters(-1.5, 0.0, 0.0),
			linearVelocity: Vec3d(x: 5.0, y: 0.0, z: 0.0),
			materialId: bouncyMat,
			motionType: .dynamic,
			mass: 2.0,
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		let bodyB = try world.createBody(BodyDesc(
			shape: sphere,
			position: WorldPos.meters(1.5, 0.0, 0.0),
			linearVelocity: Vec3d(x: -5.0, y: 0.0, z: 0.0),
			materialId: bouncyMat,
			motionType: .dynamic,
			mass: 2.0,
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		try world.setBodyCanSleep(bodyA, canSleep: false)
		try world.setBodyCanSleep(bodyB, canSleep: false)
		try world.setBodyCollisionGroup(bodyA, group: 42, subgroup: 1)
		try world.setBodyCollisionGroup(bodyB, group: 42, subgroup: 2)
		world.optimizeBroadphase()

		// 1. Default enabled pair (1, 2) collides and bounces.
		var sawContact = false
		for _ in 0..<40 {
			try world.step(dt: 1.0 / 60.0, substeps: 1)
			if !(try world.drainContacts()).isEmpty {
				sawContact = true
			}
		}
		#expect(sawContact)
		let bounceVelA = try world.bodyVelocity(bodyA)
		let bounceVelB = try world.bodyVelocity(bodyB)
		#expect(bounceVelA.linear.x < -1.0)
		#expect(bounceVelB.linear.x > 1.0)

		// 2. Disabling pair (1, 2) causes clean pass-through.
		try world.setBodyPose(bodyA, pose: WorldPose(position: WorldPos.meters(-1.5, 0.0, 0.0)))
		try world.setBodyPose(bodyB, pose: WorldPose(position: WorldPos.meters(1.5, 0.0, 0.0)))
		try world.setBodyVelocity(bodyA, linear: Vec3d(x: 5.0, y: 0.0, z: 0.0), angular: .zero)
		try world.setBodyVelocity(bodyB, linear: Vec3d(x: -5.0, y: 0.0, z: 0.0), angular: .zero)
		try world.setCollisionGroupPair(42, subgroupA: 1, subgroupB: 2, collide: false)
		var pairDisabledContact = false
		for _ in 0..<40 {
			try world.step(dt: 1.0 / 60.0, substeps: 1)
			if !(try world.drainContacts()).isEmpty {
				pairDisabledContact = true
			}
		}
		#expect(!pairDisabledContact)
		#expect(try world.bodyPose(bodyA).position.localX > 1.0)
		#expect(try world.bodyPose(bodyB).position.localX < -1.0)
		#expect(try world.bodyVelocity(bodyA).linear.x > 4.0)
		#expect(try world.bodyVelocity(bodyB).linear.x < -4.0)

		// 3. Re-enabling pair (1, 2) while ignoring subgroup 2 still passes through.
		try world.setBodyPose(bodyA, pose: WorldPose(position: WorldPos.meters(-1.5, 0.0, 0.0)))
		try world.setBodyPose(bodyB, pose: WorldPose(position: WorldPos.meters(1.5, 0.0, 0.0)))
		try world.setBodyVelocity(bodyA, linear: Vec3d(x: 5.0, y: 0.0, z: 0.0), angular: .zero)
		try world.setBodyVelocity(bodyB, linear: Vec3d(x: -5.0, y: 0.0, z: 0.0), angular: .zero)
		try world.setCollisionGroupPair(42, subgroupA: 1, subgroupB: 2, collide: true)
		try world.setCollisionGroupIgnoreSubgroup(42, subgroup: 2, ignored: true)
		var ignoredContact = false
		for _ in 0..<40 {
			try world.step(dt: 1.0 / 60.0, substeps: 1)
			if !(try world.drainContacts()).isEmpty {
				ignoredContact = true
			}
		}
		#expect(!ignoredContact)
		#expect(try world.bodyPose(bodyA).position.localX > 1.0)
		#expect(try world.bodyPose(bodyB).position.localX < -1.0)
		#expect(try world.bodyVelocity(bodyA).linear.x > 4.0)
		#expect(try world.bodyVelocity(bodyB).linear.x < -4.0)

		try world.releaseCollisionGroup(42)
	}

	@Test("BCK1 checkpoint rewinds aero surface, 3D air wake, and collision group filter")
	func checkpointRewindsAeroSurfaceWakeAndCollisionGroupFilter() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 64,
			maxContacts: 256,
			powerProfile: .balanced,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		try world.setAtmosphereEx(AtmosphereDesc(
			spherical: false,
			seaLevelY: 0.0,
			seaLevelDensity: 1.225,
			scaleHeight: 8_500.0,
			vacuumCutoffAltitude: 120_000.0,
			ambientWind: .zero,
			enable3DWakeGrid: true,
			wakeOrigin: WorldPos.meters(-16.0, 0.0, -16.0),
			wakeCellSize: 2.0,
			wakeDim: 16
		))

		let wingShape = try world.createBoxShape(halfExtents: Vec3f(x: 1.0, y: 0.1, z: 2.0))
		let craft = try world.createBody(BodyDesc(
			shape: wingShape,
			position: WorldPos.meters(0.0, 16.0, 0.0),
			linearVelocity: Vec3d(x: 50.0, y: -5.0, z: 0.0),
			motionType: .dynamic,
			mass: 500.0,
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		try world.setBodyCanSleep(craft, canSleep: false)
		let surfIdx = try world.addAeroSurfaceEx(AeroSurfaceExDesc(
			body: craft,
			localCp: .zero,
			localNormal: Vec3f(x: 0.0, y: 1.0, z: 0.0),
			localChord: Vec3f(x: 1.0, y: 0.0, z: 0.0),
			area: 2.0,
			clSlope: 5.5,
			stallAngleRad: 0.26,
			cd0: 0.02,
			aspectRatio: 8.0,
			oswaldEfficiency: 0.85,
			chordLen: 0.5
		))

		let bouncyMat = try world.registerMaterial(MaterialDesc(
			frictionStatic: 0.0,
			frictionKinetic: 0.0,
			restitution: 0.9
		))
		let sphere = try world.createSphereShape(radius: 0.5)
		try world.configureCollisionGroup(42, enableSubgroups: true)
		try world.setCollisionGroupPair(42, subgroupA: 1, subgroupB: 2, collide: false)
		let pairA = try world.createBody(BodyDesc(
			shape: sphere,
			position: WorldPos.meters(-1.5, 40.0, 0.0),
			linearVelocity: Vec3d(x: 5.0, y: 0.0, z: 0.0),
			materialId: bouncyMat,
			motionType: .dynamic,
			mass: 2.0,
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		let pairB = try world.createBody(BodyDesc(
			shape: sphere,
			position: WorldPos.meters(1.5, 40.0, 0.0),
			linearVelocity: Vec3d(x: -5.0, y: 0.0, z: 0.0),
			materialId: bouncyMat,
			motionType: .dynamic,
			mass: 2.0,
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		try world.setBodyCanSleep(pairA, canSleep: false)
		try world.setBodyCanSleep(pairB, canSleep: false)
		try world.setBodyCollisionGroup(pairA, group: 42, subgroup: 1)
		try world.setBodyCollisionGroup(pairB, group: 42, subgroup: 2)
		world.optimizeBroadphase()

		let wakeProbe = WorldPos.meters(0.0, 16.0, 0.0)
		try world.injectAirWakeImpulse(
			at: wakeProbe,
			deltaVelocity: Vec3f(x: -4.0, y: 0.0, z: 0.0),
			radiusMeters: 4.0
		)
		try world.step(dt: 1.0 / 60.0, substeps: 1)
		let wakeBefore = try world.sampleAirEx(at: wakeProbe)
		#expect(wakeBefore.windVelocity.x < -0.5)
		let diagBefore = try world.aeroSurfaceDiag(surfaceIndex: surfIdx)
		#expect(diagBefore.valid)
		#expect(diagBefore.liftWorld.y > 0.0)

		let checkpoint = try world.exportCheckpoint()
		let hashAtCheckpoint = world.stateHash

		// Mutate aero surface, wake grid, and collision group pair filter.
		try world.deactivateAeroSurface(surfaceIndex: surfIdx)
		try world.injectAirWakeImpulse(
			at: wakeProbe,
			deltaVelocity: Vec3f(x: 20.0, y: 0.0, z: 0.0),
			radiusMeters: 6.0
		)
		let wakeMutated = try world.sampleAirEx(at: wakeProbe)
		#expect(wakeMutated.windVelocity.x > 0.0)
		try world.setCollisionGroupPair(42, subgroupA: 1, subgroupB: 2, collide: true)
		try world.step(dt: 1.0 / 60.0, substeps: 1)
		#expect(!(try world.aeroSurfaceDiag(surfaceIndex: surfIdx)).valid)

		// Restore checkpoint and verify AER2, WAK1, and FLT1 all rewind cleanly.
		try world.importCheckpoint(checkpoint)
		#expect(world.stateHash == hashAtCheckpoint)

		let wakeRestored = try world.sampleAirEx(at: wakeProbe)
		#expect(abs(wakeRestored.windVelocity.x - wakeBefore.windVelocity.x) < 1.0e-2)
		#expect(wakeRestored.windVelocity.x < -0.5)

		try world.step(dt: 1.0 / 60.0, substeps: 1)
		let diagRestored = try world.aeroSurfaceDiag(surfaceIndex: surfIdx)
		#expect(diagRestored.valid)
		#expect(diagRestored.liftWorld.y > 0.0)

		for _ in 0..<39 {
			try world.step(dt: 1.0 / 60.0, substeps: 1)
		}
		// Spheres pass through each other (FLT1 disabled pair restored); sea-level bluff air drag
		// slows a 2 kg, r=0.5 m sphere from 5 m/s to ~3.4 m/s without reversing direction.
		#expect(try world.bodyPose(pairA).position.localX > 1.0)
		#expect(try world.bodyPose(pairB).position.localX < -1.0)
		#expect(try world.bodyVelocity(pairA).linear.x > 2.0)
		#expect(try world.bodyVelocity(pairB).linear.x < -2.0)
	}

	@Test("Character authored seat frame, pose setter, and CHR1 checkpoint round-trip")
	func characterAuthoredSeatFramePoseAndCheckpoint() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 32,
			maxContacts: 128,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		let box = try world.createBoxShape(halfExtents: Vec3f(x: 0.5, y: 0.25, z: 0.5))
		let platform = try world.createBody(BodyDesc(
			shape: box,
			position: WorldPos.meters(10.0, 2.0, -4.0),
			motionType: .kinematic
		))
		try world.setBodyCanSleep(platform, canSleep: false)

		let ch = try world.createCharacter(CharacterDesc(
			position: WorldPos.meters(0.0, 0.0, 0.0),
			applyGravity: false
		))
		try world.setCharacterIgnoredBodies(ch, bodies: [platform])

		let seatOffset = Vec3f(x: 1.2, y: 0.5, z: -0.8)
		try world.setCharacterFrameEx(
			ch,
			frame: CharacterFrameDesc(
				refBody: platform,
				localPos: seatOffset,
				localRot: .identity,
				localVel: .zero,
				attached: true,
				seated: true,
				zeroG: false
			),
			preserveWorldPose: false
		)

		let frame = try world.characterFrame(ch)
		#expect(frame.refBody == platform)
		#expect(frame.attached)
		#expect(frame.seated)
		#expect(!frame.zeroG)
		#expect(abs(frame.localPos.x - seatOffset.x) < 1.0e-4)
		#expect(abs(frame.localPos.y - seatOffset.y) < 1.0e-4)
		#expect(abs(frame.localPos.z - seatOffset.z) < 1.0e-4)

		let stateEx = try world.characterStateEx(ch)
		#expect(stateEx.seated)
		#expect(abs(stateEx.position.localX - 11.2) < 1.0e-3)
		#expect(abs(stateEx.position.localY - 2.5) < 1.0e-3)
		#expect(abs(stateEx.position.localZ - (-4.8)) < 1.0e-3)

		// Export CHR1 checkpoint, mutate frame & pose, then restore verbatim.
		let checkpoint = try world.exportCheckpoint()
		let hashAtCheckpoint = world.stateHash
		try world.setCharacterFrameEx(
			ch,
			frame: CharacterFrameDesc(
				refBody: platform,
				localPos: Vec3f(x: 4.0, y: 2.0, z: 1.0),
				attached: true,
				seated: false,
				zeroG: true
			),
			preserveWorldPose: false
		)
		let mutatedFrame = try world.characterFrame(ch)
		#expect(!mutatedFrame.seated)
		#expect(mutatedFrame.zeroG)
		#expect(abs(mutatedFrame.localPos.x - 4.0) < 1.0e-4)

		try world.importCheckpoint(checkpoint)
		#expect(world.stateHash == hashAtCheckpoint)
		let restoredFrame = try world.characterFrame(ch)
		#expect(restoredFrame.refBody == platform)
		#expect(restoredFrame.attached)
		#expect(restoredFrame.seated)
		#expect(!restoredFrame.zeroG)
		#expect(abs(restoredFrame.localPos.x - seatOffset.x) < 1.0e-4)
		#expect(abs(restoredFrame.localPos.y - seatOffset.y) < 1.0e-4)
		#expect(abs(restoredFrame.localPos.z - seatOffset.z) < 1.0e-4)

		// Detach and directly place character pose and velocity.
		try world.detachCharacterFrame(ch)
		try world.setCharacterPose(
			ch,
			position: WorldPos.meters(25.0, 3.0, -7.0),
			velocity: Vec3d(x: 1.5, y: -0.25, z: 2.0)
		)
		let placed = try world.characterState(ch)
		#expect(abs(placed.position.localX - 25.0) < 1.0e-4)
		#expect(abs(placed.position.localY - 3.0) < 1.0e-4)
		#expect(abs(placed.position.localZ - (-7.0)) < 1.0e-4)
		#expect(abs(placed.velocity.x - 1.5) < 1.0e-4)
		#expect(abs(placed.velocity.y - (-0.25)) < 1.0e-4)
		#expect(abs(placed.velocity.z - 2.0) < 1.0e-4)

		try world.step(dt: 1.0 / 60.0, substeps: 1)
		let afterStep = try world.characterState(ch)
		#expect(afterStep.position.localX > 25.0)
		#expect(afterStep.position.localY < 3.0)
		#expect(afterStep.position.localZ > -7.0)
	}

	@Test("Compound per-child materials, sub-shape decode, mesh per-triangle materials, and leaf contact reporting")
	func compoundPerChildMaterialsDecodeAndMeshEx() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 32,
			maxContacts: 256,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		let matA = try world.registerMaterial(MaterialDesc(
			frictionStatic: 0.3, frictionKinetic: 0.25, restitution: 0.1
		))
		let matB = try world.registerMaterial(MaterialDesc(
			frictionStatic: 0.8, frictionKinetic: 0.7, restitution: 0.6
		))

		let box = try world.createBoxShape(halfExtents: Vec3f(x: 0.5, y: 0.5, z: 0.5))
		let compound = try world.createCompoundShapeEx([
			CompoundChildExDesc(
				shape: box,
				localPos: Vec3f(x: -1.0, y: 0.0, z: 0.0),
				materialId: matA,
				partTag: 101
			),
			CompoundChildExDesc(
				shape: box,
				localPos: Vec3f(x: 1.0, y: 0.0, z: 0.0),
				materialId: matB,
				partTag: 202
			),
		])
		let cmpBody = try world.createBody(BodyDesc(
			shape: compound,
			position: .origin,
			materialId: matA,
			motionType: .static
		))

		// Two-triangle quad lying in XZ with +Y normals; tri 0 uses matA, tri 1 uses matB.
		let quadVerts: [Vec3f] = [
			Vec3f(x: -2.0, y: 0.0, z: -2.0),
			Vec3f(x: 2.0, y: 0.0, z: -2.0),
			Vec3f(x: 2.0, y: 0.0, z: 2.0),
			Vec3f(x: -2.0, y: 0.0, z: 2.0),
		]
		let quadIndices: [UInt32] = [0, 2, 1, 0, 3, 2]
		#expect(throws: BoilError.invalidArgument) {
			_ = try world.createMeshShapeEx(vertices: quadVerts, indices: quadIndices, triangleMaterials: [matA])
		}
		let meshShape = try world.createMeshShapeEx(
			vertices: quadVerts,
			indices: quadIndices,
			triangleMaterials: [matA, matB]
		)
		let meshBody = try world.createBody(BodyDesc(
			shape: meshShape,
			position: WorldPos.meters(0.0, -4.0, 0.0),
			materialId: 0,
			motionType: .static
		))
		world.optimizeBroadphase()

		// Ray casts verify per-child and per-triangle materials plus sub-shape decoding.
		let down = Vec3d(x: 0.0, y: -1.0, z: 0.0)
		let hitCmp0 = try world.rayCast(origin: WorldPos.meters(-1.0, 5.0, 0.0), direction: down, maxDistance: 10.0)
		#expect(hitCmp0.hit)
		#expect(hitCmp0.body == cmpBody)
		#expect(hitCmp0.materialId == matA)
		let decoded0 = try world.decodeSubShape(compound, subShapeId: hitCmp0.subShapeId)
		#expect(decoded0 == SubShapeDecodeReport(childIndex: 0, partTag: 101, materialId: matA))

		let hitCmp1 = try world.rayCast(origin: WorldPos.meters(1.0, 5.0, 0.0), direction: down, maxDistance: 10.0)
		#expect(hitCmp1.hit)
		#expect(hitCmp1.body == cmpBody)
		#expect(hitCmp1.materialId == matB)
		let decoded1 = try world.decodeSubShape(compound, subShapeId: hitCmp1.subShapeId)
		#expect(decoded1 == SubShapeDecodeReport(childIndex: 1, partTag: 202, materialId: matB))

		let hitMesh0 = try world.rayCast(origin: WorldPos.meters(1.0, -2.0, -1.0), direction: down, maxDistance: 5.0)
		#expect(hitMesh0.hit)
		#expect(hitMesh0.body == meshBody)
		#expect(hitMesh0.materialId == matA)

		let hitMesh1 = try world.rayCast(origin: WorldPos.meters(-1.0, -2.0, 1.0), direction: down, maxDistance: 5.0)
		#expect(hitMesh1.hit)
		#expect(hitMesh1.body == meshBody)
		#expect(hitMesh1.materialId == matB)

		// Dynamic spheres hitting compound child 1 and mesh tri 1 report leaf material matB in ContactEvent.
		let probeSphere = try world.createSphereShape(radius: 0.3)
		let cmpProbe = try world.createBody(BodyDesc(
			shape: probeSphere,
			position: WorldPos.meters(1.0, 1.0, 0.0),
			linearVelocity: Vec3d(x: 0.0, y: -3.0, z: 0.0),
			materialId: 0,
			motionType: .dynamic,
			mass: 1.0
		))
		let meshProbe = try world.createBody(BodyDesc(
			shape: probeSphere,
			position: WorldPos.meters(-1.0, -3.2, 1.0),
			linearVelocity: Vec3d(x: 0.0, y: -3.0, z: 0.0),
			materialId: 0,
			motionType: .dynamic,
			mass: 1.0
		))
		try world.setBodyCanSleep(cmpProbe, canSleep: false)
		try world.setBodyCanSleep(meshProbe, canSleep: false)
		world.optimizeBroadphase()

		var sawCmpMatB = false
		var sawMeshMatB = false
		for _ in 0..<15 {
			try world.step(dt: 1.0 / 60.0, substeps: 2)
			for ev in try world.drainContacts() {
				if ev.bodyA == cmpBody || ev.bodyB == cmpBody {
					let leafMat = (ev.bodyA == cmpBody) ? ev.materialA : ev.materialB
					if leafMat == matB { sawCmpMatB = true }
				}
				if ev.bodyA == meshBody || ev.bodyB == meshBody {
					let leafMat = (ev.bodyA == meshBody) ? ev.materialA : ev.materialB
					if leafMat == matB { sawMeshMatB = true }
				}
			}
		}
		#expect(sawCmpMatB)
		#expect(sawMeshMatB)
	}

	@Test("rebindJointEx with JNT1 checkpoint and custom soft mesh with SFT1 checkpoint")
	func jointRebindExAndCustomSoftMesh() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 64,
			maxContacts: 256,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: .zero
		))
		let box = try world.createBoxShape(halfExtents: Vec3f(x: 0.4, y: 0.4, z: 0.4))
		let anchorA = try world.createBody(BodyDesc(shape: box, position: WorldPos.meters(0.0, 0.0, 0.0), motionType: .static))
		let anchorB = try world.createBody(BodyDesc(shape: box, position: WorldPos.meters(6.0, 0.0, 0.0), motionType: .static))
		let bodyC = try world.createBody(BodyDesc(shape: box, position: WorldPos.meters(1.0, 0.0, 0.0), motionType: .dynamic, mass: 2.0))
		let bodyD = try world.createBody(BodyDesc(shape: box, position: WorldPos.meters(7.0, 0.0, 0.0), motionType: .dynamic, mass: 2.0))
		try world.setBodyCanSleep(bodyC, canSleep: false)
		try world.setBodyCanSleep(bodyD, canSleep: false)

		let joint = try world.createJoint(JointDesc(
			kind: .hinge,
			bodyA: anchorA,
			bodyB: bodyC,
			localPosA: Vec3f(x: 0.5, y: 0.0, z: 0.0),
			localPosB: Vec3f(x: -0.5, y: 0.0, z: 0.0),
			localAxisA: Vec3f(x: 0.0, y: 1.0, z: 0.0),
			localAxisB: Vec3f(x: 0.0, y: 1.0, z: 0.0),
			localNormalA: Vec3f(x: 1.0, y: 0.0, z: 0.0),
			localNormalB: Vec3f(x: 1.0, y: 0.0, z: 0.0),
			minLimit: -0.5,
			maxLimit: 0.5,
			hasLimits: true
		))
		try world.setJointFatigueYield(joint, fatigueThresholdN: 500.0, fatigueDecayRate: 0.1, yieldForceN: 1_000.0)
		try world.setJointCollideConnected(joint, collideConnected: false)

		try world.rebindJointEx(
			joint,
			newA: anchorB,
			newLocalPosA: Vec3f(x: 0.5, y: 0.0, z: 0.0),
			newLocalAxisA: Vec3f(x: 0.0, y: 0.0, z: 1.0),
			newLocalNormalA: Vec3f(x: 1.0, y: 0.0, z: 0.0),
			newB: bodyD,
			newLocalPosB: Vec3f(x: -0.5, y: 0.0, z: 0.0),
			newLocalAxisB: Vec3f(x: 0.0, y: 0.0, z: 1.0),
			newLocalNormalB: Vec3f(x: 1.0, y: 0.0, z: 0.0),
			newRefRelRot: .identity,
			preserveWarmStart: false
		)

		// JNT1 checkpoint preserves rebound joint topology, fatigue/yield, and collide-connected flags.
		let jointCp = try world.exportCheckpoint()
		let hashAtJointCp = world.stateHash
		try world.applyImpulse(bodyD, impulse: Vec3d(x: 4.0, y: 2.0, z: 0.0))
		for _ in 0..<20 {
			try world.step(dt: 1.0 / 60.0, substeps: 2)
		}
		let hashAfterJointRunA = world.stateHash

		try world.rebindJointEx(
			joint,
			newA: anchorA,
			newLocalPosA: .zero,
			newLocalAxisA: Vec3f(x: 0.0, y: 1.0, z: 0.0),
			newLocalNormalA: Vec3f(x: 1.0, y: 0.0, z: 0.0),
			newB: bodyC,
			newLocalPosB: .zero,
			newLocalAxisB: Vec3f(x: 0.0, y: 1.0, z: 0.0),
			newLocalNormalB: Vec3f(x: 1.0, y: 0.0, z: 0.0),
			newRefRelRot: .identity,
			preserveWarmStart: false
		)
		try world.setJointCollideConnected(joint, collideConnected: true)
		try world.setJointEnabled(joint, enabled: false)

		try world.importCheckpoint(jointCp)
		#expect(world.stateHash == hashAtJointCp)
		#expect(world.isJointEnabled(joint))
		try world.applyImpulse(bodyD, impulse: Vec3d(x: 4.0, y: 2.0, z: 0.0))
		for _ in 0..<20 {
			try world.step(dt: 1.0 / 60.0, substeps: 2)
		}
		#expect(world.stateHash == hashAfterJointRunA)

		// 5-vertex radial canopy soft mesh with per-vertex inverse masses & velocities + SFT1 checkpoint.
		let canopyOrigin = WorldPos.meters(0.0, 10.0, 0.0)
		let canopyVerts: [Vec3f] = [
			Vec3f(x: 0.0, y: 0.5, z: 0.0),
			Vec3f(x: 1.0, y: 0.0, z: 0.0),
			Vec3f(x: 0.0, y: 0.0, z: 1.0),
			Vec3f(x: -1.0, y: 0.0, z: 0.0),
			Vec3f(x: 0.0, y: 0.0, z: -1.0),
		]
		let canopyInvMasses: [Float] = [0.0, 1.0, 1.0, 1.0, 1.0]
		let canopyEdges: [UInt32] = [0, 1, 0, 2, 0, 3, 0, 4, 1, 2, 2, 3, 3, 4, 4, 1]
		let canopyCompliances = [Float](repeating: 1.0e-5, count: 8)
		let canopyTris: [UInt32] = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1]

		let canopy = try world.createSoftMesh(
			origin: canopyOrigin,
			vertices: canopyVerts,
			invMasses: canopyInvMasses,
			edgeIndices: canopyEdges,
			edgeCompliances: canopyCompliances,
			triangleIndices: canopyTris
		)
		#expect(try world.softVertexCount(canopy) == 5)
		#expect(try world.softVertices(canopy).count == 5)
		#expect(try world.softTriangleIndices(canopy).count == 12)
		#expect(try world.softEdgeIndices(canopy).count == 16)

		try world.addSoftIgnoredBody(canopy, body: anchorA)
		try world.clearSoftIgnoredBodies(canopy)
		try world.setSoftVertexInvMass(canopy, vertex: 0, invMass: 0.5)

		let targetVels: [Vec3f] = [
			Vec3f(x: 3.0, y: 0.0, z: 0.0),
			Vec3f(x: 1.5, y: 0.5, z: 0.0),
			Vec3f(x: 1.5, y: 0.0, z: 3.0),
			Vec3f(x: 1.5, y: 0.0, z: 0.0),
			Vec3f(x: 1.5, y: -0.5, z: 0.0),
		]
		try world.setSoftVelocities(canopy, velocities: targetVels)
		let gotVels = try world.softVelocities(canopy)
		#expect(gotVels.count == 5)
		for i in 0..<5 {
			#expect(abs(gotVels[i].x - targetVels[i].x) < 1.0e-5)
			#expect(abs(gotVels[i].y - targetVels[i].y) < 1.0e-5)
			#expect(abs(gotVels[i].z - targetVels[i].z) < 1.0e-5)
		}

		var velBuf = [Vec3f](repeating: .zero, count: 5)
		let copied = try velBuf.withUnsafeMutableBufferPointer { buf throws(BoilError) in
			try world.copySoftVelocities(canopy, into: buf)
		}
		#expect(copied == 5)
		#expect(abs(velBuf[2].z - 3.0) < 1.0e-5)

		try world.addSoftIgnoredBody(canopy, body: anchorA)
		let softCp = try world.exportCheckpoint()

		try world.clearSoftIgnoredBodies(canopy)
		try world.setSoftVertexInvMass(canopy, vertex: 0, invMass: 0.0)
		try world.setSoftVelocities(canopy, velocities: [Vec3f](repeating: .zero, count: 5))
		#expect((try world.softVelocities(canopy)).allSatisfy { $0 == .zero })

		try world.importCheckpoint(softCp)
		let restoredVels = try world.softVelocities(canopy)
		#expect(restoredVels.count == 5)
		for i in 0..<5 {
			#expect(abs(restoredVels[i].x - targetVels[i].x) < 1.0e-5)
			#expect(abs(restoredVels[i].y - targetVels[i].y) < 1.0e-5)
			#expect(abs(restoredVels[i].z - targetVels[i].z) < 1.0e-5)
		}

		// Restored apex invMass = 0.5 allows vertex 0 to drift along +X when stepped.
		for _ in 0..<10 {
			try world.step(dt: 1.0 / 60.0, substeps: 1)
		}
		let originShift: SIMD3<Float> = (try world.softOrigin(canopy)).relativeOffset(from: canopyOrigin)
		let apexWorldX = originShift.x + (try world.softVertices(canopy))[0].x
		#expect(apexWorldX > 0.01)
	}

	@Test("SoftMeshEx tension-only, rest lengths, pin reactions, and zero-alloc velocity copy")
	func softMeshExRestLengthsPinReactionAndZeroAllocVelocities() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 32,
			maxContacts: 128,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: Vec3d(x: 0.0, y: -9.80665, z: 0.0)
		))
		let box = try world.createBoxShape(halfExtents: Vec3f(x: 0.25, y: 0.25, z: 0.25))
		let anchor = try world.createBody(BodyDesc(
			shape: box,
			position: WorldPos.meters(0.0, 10.0, 0.0),
			motionType: .static
		))
		let otherBody = try world.createBody(BodyDesc(
			shape: box,
			position: WorldPos.meters(8.0, 10.0, 0.0),
			motionType: .static
		))

		let origin = WorldPos.meters(0.0, 10.0, 0.0)
		let verts: [Vec3f] = [
			Vec3f(x: -0.5, y: 0.0, z: 0.0),
			Vec3f(x: 0.5, y: 0.0, z: 0.0),
			Vec3f(x: 0.5, y: -1.0, z: 0.0),
			Vec3f(x: -0.5, y: -1.0, z: 0.0),
		]
		let invMasses: [Float] = [1.0, 1.0, 1.0, 1.0]
		let edges: [UInt32] = [0, 1, 1, 2, 2, 3, 3, 0, 0, 2]
		let edgeCompliances: [Float] = [1.0e-5, 2.0e-5, 1.0e-5, 2.0e-5, 3.0e-5]
		let tris: [UInt32] = [0, 3, 2, 0, 2, 1]

		let mesh = try world.createSoftMeshEx(
			origin: origin,
			vertices: verts,
			invMasses: invMasses,
			edgeIndices: edges,
			edgeCompliances: edgeCompliances,
			edgeTensionOnly: nil,
			triangleIndices: tris,
			desc: SoftMeshDesc(
				bendCompliance: 1.0e-4,
				dragCoeff: 0.5,
				linearDamping: 0.05,
				substeps: 4,
				iterations: 6,
				defaultTensionOnly: true
			)
		)
		try world.addSoftIgnoredBody(mesh, body: anchor)
		try world.pinSoftVertex(mesh, vertex: 0, body: anchor, localAnchor: Vec3f(x: -0.5, y: 0.0, z: 0.0), compliance: 0.0)
		try world.pinSoftVertex(mesh, vertex: 1, body: anchor, localAnchor: Vec3f(x: 0.5, y: 0.0, z: 0.0), compliance: 0.0)

		// Negative bend/stretch compliances preserve heterogeneous per-edge/per-bend compliances.
		try world.setSoftParams(
			mesh,
			bendCompliance: -1.0,
			stretchCompliance: -1.0,
			dragCoeff: 0.4,
			linearDamping: 0.03,
			substeps: 4,
			iterations: 6
		)

		for _ in 0..<20 {
			try world.step(dt: 1.0 / 60.0, substeps: 1)
		}

		let agg = try world.softPinReaction(mesh)
		let filtered = try world.softPinReaction(mesh, bodyFilter: anchor)
		let emptyFilter = try world.softPinReaction(mesh, bodyFilter: otherBody)
		#expect(agg.activePinCount == 2)
		#expect(agg.tautPinCount > 0)
		#expect(agg.forceN.y < 0.0)
		#expect(agg.maxPinForceN > 0.0)
		#expect(filtered == agg)
		#expect(emptyFilter.activePinCount == 0)
		#expect(emptyFilter.tautPinCount == 0)
		#expect(emptyFilter.maxPinForceN == 0.0)

		// Full and indexed rest-length updates, plus mismatch validation.
		#expect(throws: BoilError.invalidArgument) {
			try world.setSoftEdgeRestLengths(mesh, edgeIndices: [1], restLengths: [1.5, 1.5])
		}
		let diagLen = Float((2.0 * 2.0 + 1.0).squareRoot())
		try world.setSoftEdgeRestLengths(mesh, restLengths: [1.0, 1.6, 1.0, 1.6, diagLen])
		try world.setSoftEdgeRestLengths(mesh, edgeIndices: [1, 3], restLengths: [2.0, 2.0])
		for _ in 0..<30 {
			try world.step(dt: 1.0 / 60.0, substeps: 1)
		}
		let originShift: SIMD3<Float> = (try world.softOrigin(mesh)).relativeOffset(from: origin)
		let vertsAfter = try world.softVertices(mesh)
		#expect(originShift.y + vertsAfter[2].y < -1.5)
		#expect(originShift.y + vertsAfter[3].y < -1.5)

		// Zero-alloc copySoftVelocities for both Vec3f and BoilVec3f buffers.
		let expectedVels: [Vec3f] = [
			Vec3f(x: 1.25, y: -0.5, z: 0.25),
			Vec3f(x: -0.75, y: 0.5, z: -0.25),
			Vec3f(x: 2.0, y: -1.5, z: 3.0),
			Vec3f(x: -2.0, y: 1.0, z: -3.0),
		]
		try world.setSoftVelocities(mesh, velocities: expectedVels)

		var vecBuf = [Vec3f](repeating: .zero, count: 4)
		let vecCopied = try vecBuf.withUnsafeMutableBufferPointer { buf throws(BoilError) in
			try world.copySoftVelocities(mesh, into: buf)
		}
		#expect(vecCopied == 4)
		for i in 0..<4 {
			#expect(abs(vecBuf[i].x - expectedVels[i].x) < 1.0e-5)
			#expect(abs(vecBuf[i].y - expectedVels[i].y) < 1.0e-5)
			#expect(abs(vecBuf[i].z - expectedVels[i].z) < 1.0e-5)
		}

		var rawBuf = [BoilVec3f](repeating: BoilVec3f(), count: 4)
		let rawCopied = try rawBuf.withUnsafeMutableBufferPointer { buf throws(BoilError) in
			try world.copySoftVelocities(mesh, into: buf)
		}
		#expect(rawCopied == 4)
		for i in 0..<4 {
			#expect(abs(rawBuf[i].x - expectedVels[i].x) < 1.0e-5)
			#expect(abs(rawBuf[i].y - expectedVels[i].y) < 1.0e-5)
			#expect(abs(rawBuf[i].z - expectedVels[i].z) < 1.0e-5)
		}
	}

	@Test("PR #17 queries, mass props, bounds, extended contacts, per-DOF motor telemetry & FP64 micro-flow")
	func pr17QueriesMassPropsBoundsContactsAndDofMotorTelemetry() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 128,
			maxContacts: 1_024,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: Vec3d(x: 0.0, y: -9.80665, z: 0.0)
		))

		// 1. FP64 micro-flow ejectBodyMass (4.45e-8 kg x 100 steps on 1000 kg body) verified via bodyMassProps.
		let sphere1m = try world.createSphereShape(radius: 1.0)
		let tank = try world.createBody(BodyDesc(
			shape: sphere1m,
			position: WorldPos.meters(-12.0, 2.0, 0.0),
			motionType: .dynamic,
			mass: 1_000.0,
			inertiaDiag: Vec3f(x: 400.0, y: 400.0, z: 400.0),
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		let dm = 4.45e-8
		for _ in 0..<100 {
			try world.ejectBodyMass(tank, massKg: dm, localOffset: .zero, exhaustVelocityWorld: Vec3d(x: -10.0, y: 0.0, z: 0.0))
		}
		let tankProps = try world.bodyMassProps(tank)
		let expectedMass = 1_000.0 - 100.0 * dm
		#expect(abs(tankProps.mass - expectedMass) < 1.0e-9)
		#expect(abs(tankProps.invMass - (1.0 / expectedMass)) < 1.0e-15)
		#expect(abs(tankProps.inertiaDiag.x - 400.0) < 1.0e-2)
		#expect(tankProps.worldInertiaSym6.xx > 0.0)
		#expect(tankProps.worldInertiaSym6.yy > 0.0)
		#expect(tankProps.worldInertiaSym6.zz > 0.0)
		#expect(tankProps.inertiaRot.w.isFinite)

		// 2. computeShapeMassProps on a 2 x 1 x 0.5 m box (volume = 1 m^3) at 1000 kg/m^3.
		let boxShape = try world.createBoxShape(halfExtents: Vec3f(x: 1.0, y: 0.5, z: 0.25))
		let shapeProps = try world.computeShapeMassProps(boxShape, densityKgM3: 1_000.0)
		#expect(abs(shapeProps.mass - 1_000.0) < 1.0e-2)
		#expect(simd_length(shapeProps.centerOfMass.simd) < 1.0e-4)
		#expect(abs(shapeProps.inertia.xx - Float(1_000.0 * (1.0 + 0.25) / 12.0)) < 1.0e-1)
		#expect(abs(shapeProps.inertia.yy - Float(1_000.0 * (4.0 + 0.25) / 12.0)) < 1.0e-1)
		#expect(abs(shapeProps.inertia.zz - Float(1_000.0 * (4.0 + 1.0) / 12.0)) < 1.0e-1)
		#expect(abs(shapeProps.inertia.xy) < 1.0e-3)
		#expect(abs(shapeProps.inertia.xz) < 1.0e-3)
		#expect(abs(shapeProps.inertia.yz) < 1.0e-3)

		// 3. bodyBounds on a unit sphere at (10, 2, -3).
		let probeA = try world.createBody(BodyDesc(
			shape: sphere1m,
			position: WorldPos.meters(10.0, 2.0, -3.0),
			motionType: .static
		))
		let probeB = try world.createBody(BodyDesc(
			shape: sphere1m,
			position: WorldPos.meters(13.0, 2.0, -3.0),
			motionType: .static
		))
		let boundsA = try world.bodyBounds(probeA)
		#expect(boundsA.valid)
		#expect(abs(boundsA.min.localX - 9.0) < 1.0e-4)
		#expect(abs(boundsA.min.localY - 1.0) < 1.0e-4)
		#expect(abs(boundsA.min.localZ - (-4.0)) < 1.0e-4)
		#expect(abs(boundsA.max.localX - 11.0) < 1.0e-4)
		#expect(abs(boundsA.max.localY - 3.0) < 1.0e-4)
		#expect(abs(boundsA.max.localZ - (-2.0)) < 1.0e-4)

		// 4. queryShapesDistance (separated & overlapping) and queryBodiesDistance.
		let sepHit = try world.queryShapesDistance(
			shapeA: sphere1m,
			poseA: WorldPose(position: WorldPos.meters(0.0, 0.0, 0.0)),
			shapeB: sphere1m,
			poseB: WorldPose(position: WorldPos.meters(3.0, 0.0, 0.0)),
			maxDistance: 5.0
		)
		#expect(sepHit.valid)
		#expect(!sepHit.overlapping)
		#expect(abs(sepHit.signedDistance - 1.0) < 1.0e-4)
		#expect(simd_length(sepHit.normal.simd) > 0.99)

		let ovlHit = try world.queryShapesDistance(
			shapeA: sphere1m,
			poseA: WorldPose(position: WorldPos.meters(0.0, 0.0, 0.0)),
			shapeB: sphere1m,
			poseB: WorldPose(position: WorldPos.meters(1.5, 0.0, 0.0)),
			maxDistance: 5.0
		)
		#expect(ovlHit.valid)
		#expect(ovlHit.overlapping)
		#expect(ovlHit.signedDistance < 0.0)

		let bodyDist = try world.queryBodiesDistance(bodyA: probeA, bodyB: probeB, maxDistance: 5.0)
		#expect(bodyDist.valid)
		#expect(!bodyDist.overlapping)
		#expect(abs(bodyDist.signedDistance - 1.0) < 1.0e-4)

		// 5. queryShapeRay, rayCastEx & rayCastAllEx with cullBackfaces true vs false.
		let triVerts: [Vec3f] = [
			Vec3f(x: -2.0, y: 0.0, z: -2.0),
			Vec3f(x: -2.0, y: 0.0, z: 4.0),
			Vec3f(x: 4.0, y: 0.0, z: -2.0),
		]
		let triMesh = try world.createMeshShape(vertices: triVerts, indices: [0, 1, 2])
		let triPose = WorldPose(position: WorldPos.meters(0.0, 20.0, 0.0))
		_ = try world.createBody(BodyDesc(shape: triMesh, position: triPose.position, motionType: .static))
		world.optimizeBroadphase()

		// Front face normal is +Y: ray from y=22 going -Y hits with both settings.
		let shapeFrontCull = try world.queryShapeRay(
			shape: triMesh,
			pose: triPose,
			origin: WorldPos.meters(0.0, 22.0, 0.0),
			direction: Vec3d(x: 0.0, y: -1.0, z: 0.0),
			maxDistance: 5.0,
			cullBackfaces: true
		)
		#expect(shapeFrontCull.hit)
		#expect(abs(shapeFrontCull.distance - 2.0) < 1.0e-3)

		// Back face ray from y=18 going +Y misses when cullBackfaces is true and hits when false.
		let shapeBackCulled = try world.queryShapeRay(
			shape: triMesh,
			pose: triPose,
			origin: WorldPos.meters(0.0, 18.0, 0.0),
			direction: Vec3d(x: 0.0, y: 1.0, z: 0.0),
			maxDistance: 5.0,
			cullBackfaces: true
		)
		let shapeBackTwoSided = try world.queryShapeRay(
			shape: triMesh,
			pose: triPose,
			origin: WorldPos.meters(0.0, 18.0, 0.0),
			direction: Vec3d(x: 0.0, y: 1.0, z: 0.0),
			maxDistance: 5.0,
			cullBackfaces: false
		)
		#expect(!shapeBackCulled.hit)
		#expect(shapeBackTwoSided.hit)
		#expect(abs(shapeBackTwoSided.distance - 2.0) < 1.0e-3)

		let worldBackCulled = try world.rayCastEx(
			origin: WorldPos.meters(0.0, 18.0, 0.0),
			direction: Vec3d(x: 0.0, y: 1.0, z: 0.0),
			maxDistance: 5.0,
			filter: QueryFilter(),
			cullBackfaces: true
		)
		let worldBackTwoSided = try world.rayCastEx(
			origin: WorldPos.meters(0.0, 18.0, 0.0),
			direction: Vec3d(x: 0.0, y: 1.0, z: 0.0),
			maxDistance: 5.0,
			filter: QueryFilter(),
			cullBackfaces: false
		)
		#expect(!worldBackCulled.hit)
		#expect(worldBackTwoSided.hit)

		let allBackCulled = try world.rayCastAllEx(
			origin: WorldPos.meters(0.0, 18.0, 0.0),
			direction: Vec3d(x: 0.0, y: 1.0, z: 0.0),
			maxDistance: 5.0,
			filter: QueryFilter(),
			cullBackfaces: true
		)
		let allBackTwoSided = try world.rayCastAllEx(
			origin: WorldPos.meters(0.0, 18.0, 0.0),
			direction: Vec3d(x: 0.0, y: 1.0, z: 0.0),
			maxDistance: 5.0,
			filter: QueryFilter(),
			cullBackfaces: false
		)
		#expect(allBackCulled.isEmpty)
		#expect(allBackTwoSided.count == 1)

		// 6. drainContactsEx (impulseVec & postClosingSpeed) and jointDofMotorTelemetry.
		let floor = try world.createPlaneShape(normal: Vec3f(x: 0.0, y: 1.0, z: 0.0), constant: 0.0)
		_ = try world.createBody(BodyDesc(shape: floor, motionType: .static))
		let dropSphere = try world.createSphereShape(radius: 0.5)
		_ = try world.createBody(BodyDesc(
			shape: dropSphere,
			position: WorldPos.meters(0.0, 0.55, 0.0),
			linearVelocity: Vec3d(x: 0.0, y: -4.0, z: 0.0),
			motionType: .dynamic,
			mass: 5.0
		))

		let anchor = try world.createBody(BodyDesc(
			shape: dropSphere,
			position: WorldPos.meters(0.0, 6.0, 6.0),
			motionType: .static
		))
		let slider = try world.createBody(BodyDesc(
			shape: dropSphere,
			position: WorldPos.meters(0.0, 6.0, 6.0),
			motionType: .dynamic,
			mass: 4.0
		))
		try world.setBodyCanSleep(slider, canSleep: false)
		let sixDof = try world.createJoint(JointDesc(
			kind: .sixDof,
			bodyA: anchor,
			bodyB: slider,
			dofLockedMask: [.ty, .tz, .rx, .ry, .rz]
		))
		try world.setJointDofMotor(
			sixDof,
			dofIndex: 0,
			mode: .velocity,
			target: 4.0,
			maxEffort: 200.0,
			kp: 0.0,
			kd: 0.0
		)

		world.optimizeBroadphase()
		for _ in 0..<10 {
			try world.step(dt: 1.0 / 60.0, substeps: 1)
		}

		let contactsEx = try world.drainContactsEx()
		#expect(!contactsEx.isEmpty)
		#expect(contactsEx.contains { ev in
			ev.base.normalImpulse > 0.0 &&
			ev.postClosingSpeed.isFinite &&
			simd_length(ev.impulseVec.simd) > 0.0
		})
		#expect(try world.drainContactsEx().isEmpty)

		let dofTel = try world.jointDofMotorTelemetry(sixDof)
		#expect(dofTel.solved)
		#expect(dofTel.impulse.count == 6)
		#expect(dofTel.workJoules.count == 6)
		#expect(dofTel.positiveWorkJoules.count == 6)
		#expect(dofTel.impulseSqOverDt.count == 6)
		#expect(abs(dofTel.impulse[0]) > 0.0)
		#expect(dofTel.positiveWorkJoules[0] > 0.0)
		#expect(dofTel.impulseSqOverDt[0] > 0.0)
	}

	@Test("PR #18 co-rotating atmosphere, soft transform/setVertices, and AUX2 checkpoint rewind")
	func pr18CoRotatingAtmosphereSoftTransformAndAux2Checkpoint() throws {
		let world = try BoilWorld(desc: WorldDesc(
			maxBodies: 64,
			maxContacts: 256,
			powerProfile: .cpuOnly,
			enableMetalGPU: false,
			uniformGravity: .zero
		))

		// 1. updatePlanetaryAtmosphere: co-rotating wind at equator + non-destructive AeroSurface preservation.
		let planetR = 6_371_000.0
		let eqPos = WorldPos.meters(planetR, 0.0, 0.0)
		try world.setAtmosphereEx(AtmosphereDesc(
			spherical: true,
			planetCenter: .origin,
			planetRadius: planetR,
			seaLevelY: 0.0,
			seaLevelDensity: 1.225,
			scaleHeight: 8_500.0,
			vacuumCutoffAltitude: 120_000.0,
			ambientWind: .zero,
			enable3DWakeGrid: false
		))

		let sphere = try world.createSphereShape(radius: 0.5)
		let wingBody = try world.createBody(BodyDesc(
			shape: sphere,
			position: WorldPos.meters(planetR + 1_000.0, 0.0, 0.0),
			motionType: .dynamic,
			mass: 1_000.0,
			linearDamping: 0.0,
			angularDamping: 0.0
		))
		try world.setBodyCanSleep(wingBody, canSleep: false)
		let aeroIdx = try world.addAeroSurfaceEx(AeroSurfaceExDesc(
			body: wingBody,
			localCp: .zero,
			localNormal: Vec3f(x: 0.0, y: 1.0, z: 0.0),
			localChord: Vec3f(x: 1.0, y: 0.0, z: 0.0),
			area: 1.0,
			clSlope: 5.0,
			stallAngleRad: 0.26,
			cd0: 0.02,
			aspectRatio: 6.0
		))

		let planetVel = Vec3d(x: 10.0, y: -5.0, z: 2.0)
		let planetOmega = Vec3d(x: 0.0, y: 7.2921159e-5, z: 0.0)
		try world.updatePlanetaryAtmosphere(
			planetCenter: .origin,
			planetRadius: planetR,
			seaLevelDensity: 1.225,
			scaleHeight: 8_500.0,
			vacuumCutoffMeters: 120_000.0,
			planetVelocity: planetVel,
			planetAngularVelocity: planetOmega
		)
		let airAtEq = try world.sampleAir(at: eqPos)
		let expectedEqWind = planetVel.simd + simd_cross(planetOmega.simd, SIMD3<Double>(planetR, 0.0, 0.0))
		#expect(abs(Double(airAtEq.windVelocity.x) - expectedEqWind.x) < 1.0e-2)
		#expect(abs(Double(airAtEq.windVelocity.y) - expectedEqWind.y) < 1.0e-2)
		#expect(abs(Double(airAtEq.windVelocity.z) - expectedEqWind.z) < 1.0e-2)

		try world.step(dt: 1.0 / 60.0, substeps: 1)
		let aeroDiag = try world.aeroSurfaceDiag(surfaceIndex: aeroIdx)
		#expect(aeroDiag.valid)
		#expect(aeroDiag.qDyn > 0.0)

		// 2. bindAtmosphereFrame tracking a rotating ReferenceFrame, then unbinding with .invalid.
		let frameVel = Vec3d(x: 3.0, y: 4.0, z: -2.0)
		let frameOmega = Vec3d(x: 0.0, y: 2.0e-4, z: 0.0)
		let planetFrame = try world.createFrame(
			localOrigin: WorldPos.meters(1_000.0, 0.0, 0.0),
			localVelocity: frameVel,
			localAcceleration: .zero,
			localRotation: .identity,
			localOmega: frameOmega,
			localAlpha: .zero
		)
		try world.bindAtmosphereFrame(planetFrame)
		try world.step(dt: 1.0 / 60.0, substeps: 1)
		let frameState = try world.frameWorldState(planetFrame)
		let probeOffset = SIMD3<Double>(planetR, 0.0, 0.0)
		let frameAir = try world.sampleAir(at: frameState.origin.translated(by: probeOffset))
		let expectedFrameWind = frameVel.simd + simd_cross(frameOmega.simd, probeOffset)
		#expect(frameAir.density > 0.0)
		#expect(abs(Double(frameAir.windVelocity.x) - expectedFrameWind.x) < 1.0e-2)
		#expect(abs(Double(frameAir.windVelocity.y) - expectedFrameWind.y) < 1.0e-2)
		#expect(abs(Double(frameAir.windVelocity.z) - expectedFrameWind.z) < 1.0e-2)
		try world.bindAtmosphereFrame(.invalid)

		// 3. transformSoftBody and setSoftVertices preserving handle, pins, and exact world positions.
		let box = try world.createBoxShape(halfExtents: Vec3f(x: 0.25, y: 0.25, z: 0.25))
		let oldOrigin = WorldPos.meters(0.0, 4.0, 0.0)
		let clothAnchor = try world.createBody(BodyDesc(
			shape: box,
			position: oldOrigin,
			motionType: .static
		))
		let cloth = try world.createCloth(
			origin: oldOrigin,
			nx: 3,
			nz: 3,
			spacing: 0.5,
			totalMass: 1.0,
			pinTopCorners: false,
			horizontalXZ: false
		)
		try world.pinSoftVertex(cloth, vertex: 0, body: clothAnchor, localAnchor: .zero, compliance: 0.0)

		let originBefore = try world.softOrigin(cloth)
		let originBeforeRel: SIMD3<Double> = originBefore.relativeOffset(from: .origin)
		let vertsBefore = try world.softVertices(cloth)
		let worldBefore = vertsBefore.map { originBeforeRel + SIMD3<Double>($0.simd) }

		let newPivot = WorldPos.meters(12.0, 7.0, -3.0)
		let turnQ = Quatd(simd_quatd(angle: Double.pi * 0.5, axis: SIMD3<Double>(0.0, 1.0, 0.0)))
		try world.transformSoftBody(
			cloth,
			oldPivot: oldOrigin,
			newPivot: newPivot,
			turnRotation: turnQ,
			oldVelocity: .zero,
			newVelocity: Vec3d(x: 1.0, y: 0.0, z: 0.0),
			spinDelta: .zero
		)
		#expect(try world.softVertexCount(cloth) == 9)
		#expect(try world.softPinReaction(cloth, bodyFilter: clothAnchor).activePinCount == 1)

		let originAfter = try world.softOrigin(cloth)
		let originAfterRel: SIMD3<Double> = originAfter.relativeOffset(from: .origin)
		let oldPivotRel: SIMD3<Double> = oldOrigin.relativeOffset(from: .origin)
		let newPivotRel: SIMD3<Double> = newPivot.relativeOffset(from: .origin)
		let vertsAfter = try world.softVertices(cloth)
		#expect(vertsAfter.count == vertsBefore.count)
		for i in 0..<vertsAfter.count {
			let expectedWorld = newPivotRel + simd_act(turnQ.simd, worldBefore[i] - oldPivotRel)
			let actualWorld = originAfterRel + SIMD3<Double>(vertsAfter[i].simd)
			#expect(simd_length(actualWorld - expectedWorld) < 1.0e-4)
		}

		let customOrigin = WorldPos.meters(-5.0, 2.0, 8.0)
		let customLocal = (0..<vertsAfter.count).map { i in
			Vec3f(x: Float(i) * 0.1, y: -Float(i) * 0.05, z: 0.25)
		}
		try world.setSoftVertices(cloth, origin: customOrigin, localPositions: customLocal)
		#expect(try world.softPinReaction(cloth, bodyFilter: clothAnchor).activePinCount == 1)
		let gotOrigin = try world.softOrigin(cloth)
		let gotOriginRel: SIMD3<Double> = gotOrigin.relativeOffset(from: customOrigin)
		let gotVerts = try world.softVertices(cloth)
		#expect(gotVerts.count == customLocal.count)
		for i in 0..<gotVerts.count {
			let actualLocal = gotOriginRel + SIMD3<Double>(gotVerts[i].simd)
			#expect(simd_length(actualLocal - SIMD3<Double>(customLocal[i].simd)) < 1.0e-4)
		}
		#expect(throws: BoilError.invalidArgument) {
			try world.setSoftVertices(cloth, origin: customOrigin, localPositions: [])
		}

		// 4. AUX2 checkpoint rewind preserving jointDofMotorTelemetry and runtime atmosphere state.
		try world.updatePlanetaryAtmosphere(
			planetCenter: .origin,
			planetRadius: planetR,
			seaLevelDensity: 1.225,
			scaleHeight: 8_500.0,
			vacuumCutoffMeters: 120_000.0,
			planetVelocity: planetVel,
			planetAngularVelocity: planetOmega
		)
		let jointAnchor = try world.createBody(BodyDesc(
			shape: sphere,
			position: WorldPos.meters(0.0, 6.0, 6.0),
			motionType: .static
		))
		let jointSlider = try world.createBody(BodyDesc(
			shape: sphere,
			position: WorldPos.meters(0.0, 6.0, 6.0),
			motionType: .dynamic,
			mass: 4.0
		))
		try world.setBodyCanSleep(jointSlider, canSleep: false)
		let sixDof = try world.createJoint(JointDesc(
			kind: .sixDof,
			bodyA: jointAnchor,
			bodyB: jointSlider,
			dofLockedMask: [.ty, .tz, .rx, .ry, .rz]
		))
		try world.setJointDofMotor(
			sixDof,
			dofIndex: 0,
			mode: .velocity,
			target: -3.0,
			maxEffort: 200.0,
			kp: 0.0,
			kd: 0.0
		)
		world.optimizeBroadphase()
		for _ in 0..<5 {
			try world.step(dt: 1.0 / 60.0, substeps: 1)
		}

		let savedTel = try world.jointDofMotorTelemetry(sixDof)
		let savedAir = try world.sampleAir(at: eqPos)
		let checkpoint = try world.exportCheckpoint()
		#expect(savedTel.solved)
		#expect(abs(savedTel.impulse[0]) > 0.0)
		#expect(savedTel.positiveWorkJoules[0] > 0.0)
		#expect(savedTel.impulseSqOverDt[0] > 0.0)

		try world.updatePlanetaryAtmosphere(
			planetCenter: .origin,
			planetRadius: planetR,
			seaLevelDensity: 0.1,
			scaleHeight: 4_000.0,
			vacuumCutoffMeters: 50_000.0,
			planetVelocity: Vec3d(x: -99.0, y: 50.0, z: 25.0),
			planetAngularVelocity: .zero
		)
		try world.setJointDofMotor(
			sixDof,
			dofIndex: 0,
			mode: .velocity,
			target: 8.0,
			maxEffort: 500.0,
			kp: 0.0,
			kd: 0.0
		)
		for _ in 0..<5 {
			try world.step(dt: 1.0 / 60.0, substeps: 1)
		}
		let mutatedTel = try world.jointDofMotorTelemetry(sixDof)
		let mutatedAir = try world.sampleAir(at: eqPos)
		#expect(mutatedTel != savedTel)
		#expect(mutatedAir.density != savedAir.density)

		try world.importCheckpoint(checkpoint)
		let restoredTel = try world.jointDofMotorTelemetry(sixDof)
		let restoredAir = try world.sampleAir(at: eqPos)
		#expect(restoredTel == savedTel)
		#expect(abs(restoredAir.density - savedAir.density) < 1.0e-5)
		#expect(abs(restoredAir.pressure - savedAir.pressure) < 1.0e-3)
		#expect(abs(restoredAir.speedOfSound - savedAir.speedOfSound) < 1.0e-4)
		#expect(simd_length(restoredAir.windVelocity.simd - savedAir.windVelocity.simd) < 1.0e-3)
	}
}

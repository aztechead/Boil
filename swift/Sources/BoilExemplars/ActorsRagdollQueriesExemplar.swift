// Boil Physics Engine — Exemplar 7: Parallel Characters, 16-Bone Ragdolls & Spatial Queries
// SPDX-License-Identifier: MIT

import Boil
import BoilMetal4
import Foundation
import simd

/// Showcases three parallel `CharacterVirtual` controllers (stair climber, steep-ramp tester,
/// dynamic crate pusher + jumper with crouch & moving-platform frame checks), two 16-bone
/// humanoid ragdolls tumbling down a staircase, and all four lock-free spatial queries
/// (`rayCast`, `shapeCastCapsule`, `overlapSphere`, `closestPoint`) rendered live.
public final class ActorsRagdollQueriesExemplar: BoilExemplar {
	public let exemplarID: BoilExemplarID = .actorsRagdollQueries
	public let title: String = "Actors, Ragdolls & Queries"
	public let subtitle: String = "Parallel Characters • 16-Bone Ragdolls • Ray / Capsule Cast • Overlap • Closest Point"
	public let actionLabel: String = "Jump & Bowl Ragdolls"
	public let preferredDt: Double = 1.0 / 60.0
	public let preferredSubsteps: UInt32 = 2

	public let world: BoilWorld
	public var camera: FloatingOriginCamera
	public private(set) var simTime: Double = 0.0
	public private(set) var stepCount: UInt64 = 0

	// Handles
	public let groundBody: Handle
	public let stairCharacter: Handle
	public let rampCharacter: Handle
	public let pusherCharacter: Handle
	public let pushedCrateBody: Handle
	public let movingPlatformBody: Handle
	public let ragdollA: Handle
	public let ragdollB: Handle
	public let ragdollBonesA: [Handle]
	public let ragdollBonesB: [Handle]
	private var spawnedBowlingBalls: [Handle] = []

	// Tracking state
	private let stairStartY: Double
	private let crateStartPos: WorldPos
	private var sawWalkedStairs: Bool = false
	private var sawSteepGround: Bool = false
	private var maxStairDeltaY: Double = 0.0
	private var frameAttachmentVerified: Bool = false
	private var crouchResizeVerified: Bool = false
	private var lastPusherStateEx: CharacterStateEx?

	// Live query diagnostics
	private let rayScannerOrigin = WorldPos.meters(2.0, 0.72, -2.6)
	private let closestProbePos = WorldPos.meters(-0.4, 2.2, 1.5)
	private var lastRayHit: RayHit?
	private var lastCapsuleCastHit: RayHit?
	private var lastOverlapBodies: [Handle] = []
	private var lastClosestHit: OverlapHit?
	private var lastCapsuleOrigin: WorldPos = .origin
	private var lastCapsuleDir: SIMD3<Double> = SIMD3<Double>(0, 0, 5.0)
	private var lastCratePos: WorldPos = .origin

	public init(config: ExemplarConfig = ExemplarConfig()) throws {
		let worldDesc = config.makeWorldDesc(maxBodies: 1_024, maxContacts: 8_192)
		self.world = try BoilWorld(desc: worldDesc)

		let floorShape = try world.createPlaneShape(normal: Vec3f(x: 0, y: 1, z: 0), constant: 0.0)
		self.groundBody = try world.createBody(BodyDesc(
			shape: floorShape,
			motionType: .static,
			userData: boilUserColor(58, 66, 78)
		))

		// Station 1: 6-step staircase for stair-climbing CharacterVirtual (x = -8.0).
		let stepRise: Double = 0.18
		let stepDepth: Double = 0.75
		for i in 0..<6 {
			let topY = Double(i + 1) * stepRise
			let halfY = Float(topY * 0.5)
			let shape = try world.createBoxShape(halfExtents: Vec3f(x: 1.35, y: halfY, z: Float(stepDepth * 0.5)))
			let centerZ = 1.0 + Double(i) * stepDepth + stepDepth * 0.5
			_ = try world.createBody(BodyDesc(
				shape: shape,
				position: WorldPos.meters(-8.0, topY * 0.5, centerZ),
				motionType: .static,
				userData: boilUserColor(92, 152, 206)
			))
		}
		let landingTopY = 6.0 * stepRise
		let landingShape = try world.createBoxShape(halfExtents: Vec3f(x: 1.35, y: Float(landingTopY * 0.5), z: 1.1))
		_ = try world.createBody(BodyDesc(
			shape: landingShape,
			position: WorldPos.meters(-8.0, landingTopY * 0.5, 1.0 + 6.0 * stepDepth + 1.1),
			motionType: .static,
			userData: boilUserColor(68, 178, 142)
		))

		let stairStartPos = WorldPos.meters(-8.0, 0.90, 0.62)
		self.stairStartY = stairStartPos.toSIMD3Double().y
		self.stairCharacter = try world.createCharacter(CharacterDesc(
			position: stairStartPos,
			halfHeight: 0.55,
			radius: 0.32,
			mass: 75.0,
			maxSlopeRad: 0.8726646,
			maxStepHeight: 0.35,
			pushStrength: 120.0
		))

		// Station 2: Steep 65° ramp exceeding maxSlopeRad (50°) at x = -3.0.
		let rampAngleRad = 65.0 * Double.pi / 180.0
		let rampRot = Quatd(simd_quatd(angle: -rampAngleRad, axis: SIMD3<Double>(1, 0, 0)))
		let rampShape = try world.createBoxShape(halfExtents: Vec3f(x: 1.35, y: 0.22, z: 2.35))
		_ = try world.createBody(BodyDesc(
			shape: rampShape,
			position: WorldPos.meters(-3.0, 1.85, 2.55),
			rotation: rampRot,
			motionType: .static,
			userData: boilUserColor(214, 96, 86)
		))
		self.rampCharacter = try world.createCharacter(CharacterDesc(
			position: WorldPos.meters(-3.0, 0.90, -0.2),
			halfHeight: 0.55,
			radius: 0.32,
			mass: 75.0,
			maxSlopeRad: 0.8726646,
			maxStepHeight: 0.28,
			pushStrength: 100.0
		))

		// Station 3: Dynamic crate pusher + jumper + moving platform + crouch resize at x = 2.0.
		let crateMat = try world.registerMaterial(MaterialDesc(
			frictionStatic: 0.45,
			frictionKinetic: 0.40,
			restitution: 0.05,
			density: 400.0
		))
		self.crateStartPos = WorldPos.meters(2.0, 0.48, 1.15)
		let crateShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.48, y: 0.48, z: 0.48))
		let crate = try world.createBody(BodyDesc(
			shape: crateShape,
			position: crateStartPos,
			materialId: crateMat,
			motionType: .dynamic,
			mass: 22.0,
			linearDamping: 0.08,
			userData: boilUserColor(228, 168, 72)
		))
		try world.setBodyCanSleep(crate, canSleep: false)
		self.pushedCrateBody = crate
		self.lastCratePos = crateStartPos

		// Backstop wall at the end of the crate lane to frame displacement and clearance sweeps.
		let backstopShape = try world.createBoxShape(halfExtents: Vec3f(x: 1.8, y: 1.4, z: 0.35))
		_ = try world.createBody(BodyDesc(
			shape: backstopShape,
			position: WorldPos.meters(2.0, 1.4, 7.6),
			motionType: .static,
			userData: boilUserColor(88, 98, 118)
		))

		let platShape = try world.createBoxShape(halfExtents: Vec3f(x: 1.25, y: 0.14, z: 1.25))
		self.movingPlatformBody = try world.createBody(BodyDesc(
			shape: platShape,
			position: WorldPos.meters(2.0, 0.20, -4.4),
			motionType: .kinematic,
			userData: boilUserColor(112, 198, 224)
		))

		self.pusherCharacter = try world.createCharacter(CharacterDesc(
			position: WorldPos.meters(2.0, 0.90, -0.75),
			halfHeight: 0.55,
			radius: 0.32,
			mass: 80.0,
			maxSlopeRad: 0.8726646,
			maxStepHeight: 0.35,
			pushStrength: 320.0
		))
		// Verify character frame attach/detach and crouch shape resize cleanly.
		try world.setCharacterFrame(pusherCharacter, refBody: movingPlatformBody, seated: false, preserveWorldPose: true)
		try world.detachCharacterFrame(pusherCharacter)
		self.frameAttachmentVerified = true
		let shrunk = try world.setCharacterShape(pusherCharacter, halfHeight: 0.38, radius: 0.30)
		let restored = try world.setCharacterShape(pusherCharacter, halfHeight: 0.55, radius: 0.32)
		self.crouchResizeVerified = shrunk && restored

		// Station 4: Two 16-bone humanoid ragdolls tumbling down a 6-step staircase at x = 8.0.
		let rStepRise: Double = 0.22
		let rStepDepth: Double = 0.68
		for i in 0..<6 {
			let topY = Double(i + 1) * rStepRise
			let shape = try world.createBoxShape(halfExtents: Vec3f(x: 2.35, y: Float(topY * 0.5), z: Float(rStepDepth * 0.5)))
			let centerZ = 0.2 + Double(i) * rStepDepth + rStepDepth * 0.5
			_ = try world.createBody(BodyDesc(
				shape: shape,
				position: WorldPos.meters(8.0, topY * 0.5, centerZ),
				motionType: .static,
				userData: boilUserColor(122, 128, 152)
			))
		}
		let rTopY = 6.0 * rStepRise
		let rLandShape = try world.createBoxShape(halfExtents: Vec3f(x: 2.35, y: Float(rTopY * 0.5), z: 0.95))
		_ = try world.createBody(BodyDesc(
			shape: rLandShape,
			position: WorldPos.meters(8.0, rTopY * 0.5, 0.2 + 6.0 * rStepDepth + 0.95),
			motionType: .static,
			userData: boilUserColor(102, 114, 146)
		))

		let tilt = Quatd(simd_quatd(angle: -0.28, axis: SIMD3<Double>(1, 0, 0)))
		self.ragdollA = try world.createHumanoidRagdoll16(
			rootPose: WorldPose(position: WorldPos.meters(7.15, rTopY + 1.05, 4.15), rotation: tilt)
		)
		self.ragdollB = try world.createHumanoidRagdoll16(
			rootPose: WorldPose(position: WorldPos.meters(8.85, rTopY + 1.15, 3.85), rotation: tilt)
		)
		self.ragdollBonesA = try world.ragdollBones(ragdollA)
		self.ragdollBonesB = try world.ragdollBones(ragdollB)
		for bone in ragdollBonesA {
			try world.setBodyVelocity(bone, linear: Vec3d(x: 0.0, y: -0.4, z: -2.4), angular: Vec3d(x: -1.8, y: 0.0, z: 0.4))
		}
		for bone in ragdollBonesB {
			try world.setBodyVelocity(bone, linear: Vec3d(x: 0.0, y: -0.3, z: -2.6), angular: Vec3d(x: -2.0, y: 0.3, z: -0.4))
		}

		world.optimizeBroadphase()

		self.camera = FloatingOriginCamera(
			origin: WorldPos.meters(0.2, 1.8, 1.6),
			yaw: Float.pi - 0.26,
			pitch: 0.32,
			distance: 22.0,
			nearZ: 0.1,
			farZ: 400.0
		)
		updateSpatialQueries()
	}

	public func step() throws {
		// Animate kinematic moving platform gently along X.
		let platX = 2.0 + 1.6 * sin(simTime * 0.9)
		try world.setBodyPose(
			movingPlatformBody,
			pose: WorldPose(position: WorldPos.meters(platX, 0.20, -4.4), rotation: .identity),
			activate: true
		)

		// Drive stair climber up the 6-step staircase until it reaches the top landing.
		if let st = try? world.characterState(stairCharacter) {
			let z = st.position.toSIMD3Double().z
			let speedZ = z < 6.2 ? 2.4 : 0.0
			try world.setCharacterVelocity(stairCharacter, velocity: Vec3d(x: 0.0, y: 0.0, z: speedZ), preserveVertical: true)
		}

		// Drive steep-ramp tester into the 65° slope.
		try world.setCharacterVelocity(rampCharacter, velocity: Vec3d(x: 0.0, y: 0.0, z: 2.0), preserveVertical: true)

		// Drive crate pusher steadily into the dynamic crate.
		if let st = try? world.characterState(pusherCharacter) {
			let z = st.position.toSIMD3Double().z
			let speedZ = z < 4.5 ? 2.6 : 0.0
			try world.setCharacterVelocity(pusherCharacter, velocity: Vec3d(x: 0.0, y: 0.0, z: speedZ), preserveVertical: true)
		}

		try world.step(dt: preferredDt, substeps: preferredSubsteps)
		simTime += preferredDt
		stepCount += 1

		// Record live actor states.
		if let stairState = try? world.characterState(stairCharacter) {
			if stairState.walkedStairs { sawWalkedStairs = true }
			let dy = stairState.position.toSIMD3Double().y - stairStartY
			if dy > maxStairDeltaY { maxStairDeltaY = dy }
		}
		if let rampState = try? world.characterState(rampCharacter), rampState.groundState == .onSteepGround {
			sawSteepGround = true
		}
		lastPusherStateEx = try? world.characterStateEx(pusherCharacter)

		updateSpatialQueries()
	}

	private func updateSpatialQueries() {
		// 1. Ray cast aimed squarely at the crate or sweeping past it once displaced.
		if let cratePose = try? world.bodyPose(pushedCrateBody) {
			lastCratePos = cratePose.position
		}
		let crateVec = lastCratePos.relativeOffset(from: rayScannerOrigin) as SIMD3<Double>
		let crateDir = simd_length(crateVec) > 1.0e-5 ? simd_normalize(crateVec) : SIMD3<Double>(0, 0, 1)
		lastRayHit = try? world.rayCast(
			origin: rayScannerOrigin,
			direction: Vec3d(crateDir),
			maxDistance: 18.0
		)

		// 2. Capsule clearance cast ahead of the crate pusher character.
		if let pusher = try? world.characterState(pusherCharacter) {
			let pPos = pusher.position.toSIMD3Double()
			lastCapsuleOrigin = WorldPos.meters(pPos.x, 1.0, pPos.z + 0.55)
		} else {
			lastCapsuleOrigin = WorldPos.meters(2.0, 1.0, 0.0)
		}
		lastCapsuleDir = SIMD3<Double>(0.0, 0.0, 8.0)
		lastCapsuleCastHit = try? world.shapeCastCapsule(
			origin: lastCapsuleOrigin,
			rotation: .identity,
			halfHeight: 0.42,
			radius: 0.28,
			displacement: Vec3d(lastCapsuleDir)
		)

		// 3. Overlap sphere proximity sensor around the pushed crate.
		lastOverlapBodies = world.overlapSphere(center: lastCratePos, radius: 2.0, maxBodies: 64)

		// 4. Closest point query from floating probe.
		lastClosestHit = try? world.closestPoint(probe: closestProbePos, maxRadius: 10.0)
	}

	public func triggerPrimaryAction() throws {
		// Jump all three parallel characters.
		try world.jumpCharacter(stairCharacter, jumpSpeed: 5.5)
		try world.jumpCharacter(rampCharacter, jumpSpeed: 5.5)
		try world.jumpCharacter(pusherCharacter, jumpSpeed: 5.5)

		// Launch a heavy bowling sphere toward the tumbling ragdolls.
		let ballShape = try world.createSphereShape(radius: 0.55)
		let ball = try world.createBody(BodyDesc(
			shape: ballShape,
			position: WorldPos.meters(8.0, 1.15, -3.6),
			linearVelocity: Vec3d(x: 0.0, y: 1.5, z: 14.5),
			motionType: .dynamic,
			motionQuality: .linearCast,
			mass: 45.0,
			linearDamping: 0.0,
			userData: boilUserColor(255, 128, 48)
		))
		try world.setBodyCanSleep(ball, canSleep: false)
		spawnedBowlingBalls.append(ball)
	}

	public func makeFrameDescriptor() -> Metal4FrameDescriptor {
		var lines: [Metal4DebugLine] = []

		// Draw live character capsule indicators so CharacterVirtual controllers pop clearly in Metal 4.
		let charInfos: [(Handle, SIMD4<Float>)] = [
			(stairCharacter, SIMD4<Float>(0.24, 0.92, 0.54, 1.0)),
			(rampCharacter, SIMD4<Float>(0.98, 0.40, 0.36, 1.0)),
			(pusherCharacter, SIMD4<Float>(0.98, 0.82, 0.24, 1.0)),
		]
		for (ch, color) in charInfos {
			guard let st = try? world.characterState(ch) else { continue }
			let c: SIMD3<Float> = st.position.relativeOffset(from: camera.origin)
			let halfH: Float = 0.55
			let r: Float = 0.32
			lines.append(Metal4DebugLine(start: c + SIMD3<Float>(0, -halfH - r, 0), end: c + SIMD3<Float>(0, halfH + r, 0), color: color))
			drawRing(into: &lines, center: c + SIMD3<Float>(0, halfH, 0), radius: r, axis: .y, color: color)
			drawRing(into: &lines, center: c + SIMD3<Float>(0, -halfH, 0), radius: r, axis: .y, color: color)
			drawRing(into: &lines, center: c, radius: r, axis: .y, color: color)
		}

		// Query 1: Laser raycast line (cyan).
		let rStart: SIMD3<Float> = rayScannerOrigin.relativeOffset(from: camera.origin)
		if let hit = lastRayHit, hit.hit {
			let rEnd: SIMD3<Float> = hit.point.relativeOffset(from: camera.origin)
			lines.append(Metal4DebugLine(start: rStart, end: rEnd, color: SIMD4<Float>(0.20, 0.96, 1.0, 1.0)))
			let nEnd = rEnd + hit.normal.simd * 0.65
			lines.append(Metal4DebugLine(start: rEnd, end: nEnd, color: SIMD4<Float>(1.0, 1.0, 1.0, 1.0)))
		}

		// Query 2: Capsule sweep clearance probe (lime).
		let cStart: SIMD3<Float> = lastCapsuleOrigin.relativeOffset(from: camera.origin)
		let cEnd: SIMD3<Float>
		if let cHit = lastCapsuleCastHit, cHit.hit {
			cEnd = cHit.point.relativeOffset(from: camera.origin)
		} else {
			cEnd = cStart + SIMD3<Float>(Float(lastCapsuleDir.x), Float(lastCapsuleDir.y), Float(lastCapsuleDir.z))
		}
		lines.append(Metal4DebugLine(start: cStart, end: cEnd, color: SIMD4<Float>(0.42, 1.0, 0.36, 0.95)))
		drawRing(into: &lines, center: cEnd, radius: 0.28, axis: .y, color: SIMD4<Float>(0.42, 1.0, 0.36, 0.95))

		// Query 3: Overlap sphere wireframe rings around the pushed crate (amber).
		let oCenter: SIMD3<Float> = lastCratePos.relativeOffset(from: camera.origin)
		let overlapColor = lastOverlapBodies.isEmpty ? SIMD4<Float>(0.6, 0.6, 0.6, 0.4) : SIMD4<Float>(1.0, 0.68, 0.16, 0.85)
		drawRing(into: &lines, center: oCenter, radius: 2.0, axis: .x, color: overlapColor)
		drawRing(into: &lines, center: oCenter, radius: 2.0, axis: .y, color: overlapColor)
		drawRing(into: &lines, center: oCenter, radius: 2.0, axis: .z, color: overlapColor)

		// Query 4: Closest-point vector from floating probe to nearest surface (magenta).
		if let cpHit = lastClosestHit {
			let pStart: SIMD3<Float> = closestProbePos.relativeOffset(from: camera.origin)
			let pEnd: SIMD3<Float> = cpHit.point.relativeOffset(from: camera.origin)
			lines.append(Metal4DebugLine(start: pStart, end: pEnd, color: SIMD4<Float>(1.0, 0.30, 0.88, 1.0)))
			lines.append(Metal4DebugLine(start: pEnd, end: pEnd + cpHit.normal.simd * 0.55, color: SIMD4<Float>(1.0, 0.72, 0.95, 1.0)))
		}

		return Metal4FrameDescriptor(
			camera: camera,
			clearColor: SIMD4<Double>(0.05, 0.06, 0.10, 1.0),
			debugLines: lines,
			timeSeconds: Float(simTime)
		)
	}

	private enum RingAxis { case x, y, z }

	private func drawRing(
		into lines: inout [Metal4DebugLine],
		center: SIMD3<Float>,
		radius: Float,
		axis: RingAxis,
		color: SIMD4<Float>,
		segments: Int = 20
	) {
		for i in 0..<segments {
			let a0 = (Float(i) / Float(segments)) * 2.0 * Float.pi
			let a1 = (Float(i + 1) / Float(segments)) * 2.0 * Float.pi
			let p0: SIMD3<Float>
			let p1: SIMD3<Float>
			switch axis {
			case .x:
				p0 = center + SIMD3<Float>(0, cos(a0) * radius, sin(a0) * radius)
				p1 = center + SIMD3<Float>(0, cos(a1) * radius, sin(a1) * radius)
			case .y:
				p0 = center + SIMD3<Float>(cos(a0) * radius, 0, sin(a0) * radius)
				p1 = center + SIMD3<Float>(cos(a1) * radius, 0, sin(a1) * radius)
			case .z:
				p0 = center + SIMD3<Float>(cos(a0) * radius, sin(a0) * radius, 0)
				p1 = center + SIMD3<Float>(cos(a1) * radius, sin(a1) * radius, 0)
			}
			lines.append(Metal4DebugLine(start: p0, end: p1, color: color))
		}
	}

	public func liveMetrics() -> [ExemplarMetric] {
		let crateDisp = simd_length(lastCratePos.relativeOffset(from: crateStartPos) as SIMD3<Double>)
		let exMat = lastPusherStateEx?.groundMaterial ?? 0
		let exReact = lastPusherStateEx.map { simd_length($0.reactionImpulse.simd) } ?? 0.0
		let rampState = try? world.characterState(rampCharacter)
		let rampZ = rampState?.position.toSIMD3Double().z ?? 0.0
		let rampStatus = sawSteepGround ? "STEEP" : (rampZ < 1.8 ? "BLOCKED" : "CLIMB")
		return [
			ExemplarMetric("Stair ΔY", "\(boilFormat(maxStairDeltaY)) m"),
			ExemplarMetric("65° Ramp", rampStatus),
			ExemplarMetric("Crate Displacement", "\(boilFormat(crateDisp)) m"),
			ExemplarMetric("Pusher Mat / Impulse", "\(exMat) / \(boilFormat(Double(exReact), decimals: 1)) N·s"),
			ExemplarMetric("Ragdoll Bones", "\(ragdollBonesA.count) + \(ragdollBonesB.count)"),
			ExemplarMetric("Overlap Hits", "\(lastOverlapBodies.count)"),
		]
	}

	public func verifyInvariants() -> ExemplarVerificationResult {
		let minStairDy = stepCount < 90 ? 0.25 : 0.45
		let stairOk = maxStairDeltaY > minStairDy
		let crateDisp = simd_length(lastCratePos.relativeOffset(from: crateStartPos) as SIMD3<Double>)
		let pusherOk = crateDisp > 0.30

		var minBoneY = Double.greatestFiniteMagnitude
		for bone in ragdollBonesA + ragdollBonesB {
			if let p = try? world.bodyPose(bone) {
				minBoneY = min(minBoneY, p.position.toSIMD3Double().y)
			}
		}
		let ragdollOk = ragdollBonesA.count == 16 && ragdollBonesB.count == 16 && minBoneY >= -0.2

		let rayOk = (lastRayHit?.hit == true) && (lastRayHit?.distance ?? -1.0).isFinite
		let capOk = (lastCapsuleCastHit?.hit == true) && (lastCapsuleCastHit?.distance ?? -1.0).isFinite
		let overlapOk = !lastOverlapBodies.isEmpty
		let closestOk = lastClosestHit != nil && (lastClosestHit?.penetration ?? .nan).isFinite
		let queriesOk = rayOk && capOk && overlapOk && closestOk

		let passed = stairOk && pusherOk && ragdollOk && queriesOk
		var failures: [String] = []
		if !stairOk { failures.append("stairDy=\(maxStairDeltaY)") }
		if !pusherOk { failures.append("crateDisp=\(crateDisp)") }
		if !ragdollOk { failures.append("ragdoll(A=\(ragdollBonesA.count),B=\(ragdollBonesB.count),minY=\(minBoneY))") }
		if !rayOk { failures.append("rayMiss") }
		if !capOk { failures.append("capsuleCastMiss") }
		if !overlapOk { failures.append("overlapEmpty") }
		if !closestOk { failures.append("closestMissing") }

		let summary = passed
			? "Actors, 2x16 ragdolls & 4 spatial queries verified (stairs +\(boilFormat(maxStairDeltaY)) m, crate +\(boilFormat(crateDisp)) m)"
			: "Actors/queries check failed: \(failures.joined(separator: ", "))"

		return ExemplarVerificationResult(passed: passed, summary: summary, metrics: liveMetrics())
	}
}

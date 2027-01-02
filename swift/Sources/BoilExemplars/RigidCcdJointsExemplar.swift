// Boil Physics Engine — Exemplar 1: Rigid Bodies, CCD & All 12 Joint Archetypes
// SPDX-License-Identifier: MIT

import Boil
import BoilMetal4
import Foundation
import simd

/// Showcases rigid body shapes, rolling/spin friction materials, a 5-row box pyramid struck
/// by a high-speed `LinearCast` CCD cannonball, all 12 joint archetypes, live `JointReactionEx`
/// telemetry, `rebindJoint` / `setJointLimits`, and drained `ContactEvent` normal rendering.
public final class RigidCcdJointsExemplar: BoilExemplar {
	public let exemplarID: BoilExemplarID = .rigidCcdJoints
	public let title = "Rigid Bodies, CCD & 12 Joints"
	public let subtitle = "Pyramid vs 120 m/s LinearCast cannonball, full shape gallery & 12 constraint kinds"
	public let actionLabel = "Fire CCD Cannonball"
	public let preferredDt: Double = 1.0 / 60.0
	public let preferredSubsteps: UInt32 = 2

	public let world: BoilWorld
	public var camera: FloatingOriginCamera
	public private(set) var simTime: Double = 0.0
	public private(set) var stepCount: UInt64 = 0

	private let cannonballShape: Handle
	private let stoneMaterialId: UInt32
	private let pyramidBoxes: [Handle]
	private let initialPyramidPositions: [WorldPos]
	private var cannonballs: [Handle] = []
	private var launchCounter: Int = 0

	// Shape showcase handles
	private let compoundShape: Handle
	private let compoundBody: Handle
	private var compoundExtraEnabled: Bool = false
	private let offsetComBody: Handle
	private let rampMeshBody: Handle

	// All 12 joint handles + tracked bodies for debug lines & invariants
	private let pointJoint: Handle
	private let pointBob: Handle
	private let pointAnchor: WorldPos

	private let hingeJoint: Handle
	private let hingeBlade: Handle
	private let hingeAnchor: WorldPos

	private let sliderJoint: Handle
	private let sliderCarriage: Handle
	private let sliderAnchor: WorldPos

	private let distanceJoint: Handle
	private let distanceA: Handle
	private let distanceB: Handle

	private let coneJoint: Handle
	private let conePendulum: Handle
	private let coneAnchor: WorldPos

	private let swingTwistJoint: Handle
	private let swingTwistBody: Handle
	private let swingTwistAnchor: WorldPos

	private let sixDofJoint: Handle
	private let sixDofBody: Handle
	private let sixDofAnchor: WorldPos

	private let gearJoint: Handle
	private let gearDriver: Handle
	private let gearDriven: Handle

	private let rackPinionJoint: Handle
	private let pinionBody: Handle
	private let rackBody: Handle

	private let pulleyJoint: Handle
	private let pulleyMassA: Handle
	private let pulleyMassB: Handle
	private let pulleyFixedA: WorldPos
	private let pulleyFixedB: WorldPos

	private let pathJoint: Handle
	private let pathBead: Handle
	private let pathCenter: WorldPos

	private let bridgeJoint: Handle
	private let bridgePillar: Handle
	private let bridgeSpan: Handle
	private let bridgeAnvil: Handle
	private let spareAnchorA: Handle
	private let spareAnchorB: Handle
	private var spareRebound = false

	private var totalContactEvents: UInt64 = 0
	private var recentContacts: [ContactEvent] = []
	private var latestHingeReaction: JointReactionEx?
	private var latestBridgeReaction: JointReactionEx?
	private var allTwelveJoints: [Handle] = []

	public init(config: ExemplarConfig = ExemplarConfig()) throws {
		self.world = try BoilWorld(desc: config.makeWorldDesc(maxBodies: 4_096, maxContacts: 16_384))
		self.camera = FloatingOriginCamera(
			origin: WorldPos.meters(0.0, 2.8, 0.5),
			yaw: 0.42,
			pitch: 0.36,
			distance: 27.0,
			fovYRadians: Float.pi / 3.2
		)

		// Custom materials with rolling & spin friction
		let groundMatId = try world.registerMaterial(MaterialDesc(
			frictionStatic: 0.72, frictionKinetic: 0.62, restitution: 0.12, density: 2400.0
		))
		try world.setMaterialRollingSpin(materialId: groundMatId, frictionRolling: 0.08, frictionSpin: 0.12)

		self.stoneMaterialId = try world.registerMaterial(MaterialDesc(
			frictionStatic: 0.55, frictionKinetic: 0.45, restitution: 0.25, density: 3200.0
		))
		try world.setMaterialRollingSpin(materialId: stoneMaterialId, frictionRolling: 0.04, frictionSpin: 0.06)

		// Static ground plane
		let planeShape = try world.createPlaneShape(normal: Vec3f(x: 0, y: 1, z: 0), constant: 0.0)
		_ = try world.createBody(BodyDesc(
			shape: planeShape,
			position: .origin,
			materialId: groundMatId,
			motionType: .static,
			userData: boilUserColor(56, 64, 78)
		))

		// 5-row Box Pyramid (15 dynamic boxes, colored by row)
		let boxHalf = Vec3f(x: 0.46, y: 0.46, z: 0.46)
		let boxShape = try world.createBoxShape(halfExtents: boxHalf, convexRadius: 0.02)
		let rowColors: [UInt64] = [
			boilUserColor(224, 92, 72),
			boilUserColor(235, 148, 66),
			boilUserColor(232, 204, 82),
			boilUserColor(96, 198, 126),
			boilUserColor(88, 168, 232),
		]
		var boxes: [Handle] = []
		var initPositions: [WorldPos] = []
		let pyramidBaseZ = -1.5
		for row in 0..<5 {
			let cols = 5 - row
			let y = 0.48 + Double(row) * 0.94
			for col in 0..<cols {
				let x = (Double(col) - Double(cols - 1) * 0.5) * 1.04
				let pos = WorldPos.meters(x, y, pyramidBaseZ)
				let h = try world.createBody(BodyDesc(
					shape: boxShape,
					position: pos,
					materialId: groundMatId,
					motionType: .dynamic,
					mass: 8.0,
					linearDamping: 0.02,
					angularDamping: 0.04,
					userData: rowColors[row]
				))
				try world.setBodyCanSleep(h, canSleep: false)
				boxes.append(h)
				initPositions.append(pos)
			}
		}
		self.pyramidBoxes = boxes
		self.initialPyramidPositions = initPositions

		// High-speed LinearCast CCD cannonball targeting the pyramid
		self.cannonballShape = try world.createSphereShape(radius: 0.46)
		let firstBall = try world.createBody(BodyDesc(
			shape: cannonballShape,
			position: WorldPos.meters(-0.15, 1.85, 12.0),
			linearVelocity: Vec3d(x: 0.0, y: 0.85, z: -120.0),
			materialId: stoneMaterialId,
			motionType: .dynamic,
			motionQuality: .linearCast,
			mass: 16.0,
			linearDamping: 0.008,
			angularDamping: 0.02,
			userData: boilUserColor(246, 210, 88)
		))
		try world.setBodyCanSleep(firstBall, canSleep: false)
		self.cannonballs.append(firstBall)

		// Shape Showcase Gallery (compound, offset-COM, tapered capsule/cylinder, cylinder, convex hull, mesh ramp)
		let subBox = try world.createBoxShape(halfExtents: Vec3f(x: 0.45, y: 0.35, z: 0.45))
		let subSphere = try world.createSphereShape(radius: 0.36)
		let subCyl = try world.createCylinderShape(halfHeight: 0.42, radius: 0.24)
		self.compoundShape = try world.createCompoundShape(children: [
			CompoundChildDesc(shape: subBox, localPos: Vec3f(x: 0, y: 0, z: 0)),
			CompoundChildDesc(shape: subSphere, localPos: Vec3f(x: 0.72, y: 0.15, z: 0)),
			CompoundChildDesc(shape: subCyl, localPos: Vec3f(x: -0.72, y: 0.18, z: 0)),
		])
		try world.setCompoundChildEnabled(compoundShape, childIndex: 2, enabled: false)
		self.compoundBody = try world.createBody(BodyDesc(
			shape: compoundShape,
			position: WorldPos.meters(-4.5, 2.2, -7.2),
			rotation: Quatd(simd_quatd(angle: 0.28, axis: SIMD3<Double>(0, 0, 1))),
			materialId: stoneMaterialId,
			motionType: .dynamic,
			mass: 18.0,
			userData: boilUserColor(178, 122, 232)
		))
		try world.setBodyCanSleep(compoundBody, canSleep: false)

		let tumblerBox = try world.createBoxShape(halfExtents: Vec3f(x: 0.55, y: 0.55, z: 0.55))
		let offsetComShape = try world.createOffsetComShape(child: tumblerBox, comOffset: Vec3f(x: 0.42, y: -0.32, z: 0.0))
		self.offsetComBody = try world.createBody(BodyDesc(
			shape: offsetComShape,
			position: WorldPos.meters(-2.0, 2.0, -7.2),
			rotation: Quatd(simd_quatd(angle: 0.65, axis: SIMD3<Double>(0, 0, 1))),
			materialId: stoneMaterialId,
			motionType: .dynamic,
			mass: 14.0,
			userData: boilUserColor(232, 112, 168)
		))
		try world.setBodyCanSleep(offsetComBody, canSleep: false)

		let tapCapShape = try world.createTaperedCapsuleShape(halfHeight: 0.65, topRadius: 0.22, bottomRadius: 0.45)
		let tapCapBody = try world.createBody(BodyDesc(
			shape: tapCapShape,
			position: WorldPos.meters(0.2, 2.2, -7.2),
			rotation: Quatd(simd_quatd(angle: 0.35, axis: SIMD3<Double>(1, 0, 0))),
			materialId: stoneMaterialId,
			motionType: .dynamic,
			mass: 10.0,
			userData: boilUserColor(88, 214, 198)
		))
		try world.setBodyCanSleep(tapCapBody, canSleep: false)

		let tapCylShape = try world.createTaperedCylinderShape(halfHeight: 0.6, topRadius: 0.28, bottomRadius: 0.52)
		_ = try world.createBody(BodyDesc(
			shape: tapCylShape,
			position: WorldPos.meters(2.1, 1.8, -7.2),
			materialId: stoneMaterialId,
			motionType: .dynamic,
			mass: 12.0,
			userData: boilUserColor(112, 188, 238)
		))

		let cylShape = try world.createCylinderShape(halfHeight: 0.55, radius: 0.42)
		_ = try world.createBody(BodyDesc(
			shape: cylShape,
			position: WorldPos.meters(3.8, 1.8, -7.2),
			materialId: stoneMaterialId,
			motionType: .dynamic,
			mass: 11.0,
			userData: boilUserColor(146, 224, 108)
		))

		let hullPoints: [Vec3f] = [
			Vec3f(x: 0.0, y: 0.72, z: 0.0),
			Vec3f(x: 0.55, y: 0.15, z: 0.0),
			Vec3f(x: -0.55, y: 0.15, z: 0.0),
			Vec3f(x: 0.0, y: 0.15, z: 0.55),
			Vec3f(x: 0.0, y: 0.15, z: -0.55),
			Vec3f(x: 0.42, y: -0.55, z: 0.42),
			Vec3f(x: -0.42, y: -0.55, z: 0.42),
			Vec3f(x: 0.42, y: -0.55, z: -0.42),
			Vec3f(x: -0.42, y: -0.55, z: -0.42),
		]
		let hullShape = try world.createConvexHullShape(points: hullPoints)
		_ = try world.createBody(BodyDesc(
			shape: hullShape,
			position: WorldPos.meters(5.5, 2.0, -7.2),
			materialId: stoneMaterialId,
			motionType: .dynamic,
			mass: 9.0,
			userData: boilUserColor(242, 168, 86)
		))

		// TriangleMesh wedge ramp + rolling sphere
		let rampVerts: [Vec3f] = [
			Vec3f(x: -1.8, y: 0.0, z: -1.1),
			Vec3f(x: 1.8, y: 0.0, z: -1.1),
			Vec3f(x: 1.8, y: 0.0, z: 1.1),
			Vec3f(x: -1.8, y: 0.0, z: 1.1),
			Vec3f(x: -1.8, y: 1.6, z: -1.1),
			Vec3f(x: -1.8, y: 1.6, z: 1.1),
		]
		let rampIndices: [UInt32] = [
			0, 1, 2, 0, 2, 3, // bottom
			0, 4, 5, 0, 5, 3, // back
			4, 1, 2, 4, 2, 5, // sloped ramp surface
			0, 1, 4,          // side -Z
			3, 5, 2,          // side +Z
		]
		let rampShape = try world.createMeshShape(vertices: rampVerts, indices: rampIndices, materialId: groundMatId)
		self.rampMeshBody = try world.createBody(BodyDesc(
			shape: rampShape,
			position: WorldPos.meters(-8.5, 0.02, -7.2),
			materialId: groundMatId,
			motionType: .static,
			userData: boilUserColor(122, 134, 152)
		))
		let rollerShape = try world.createSphereShape(radius: 0.42)
		let roller = try world.createBody(BodyDesc(
			shape: rollerShape,
			position: WorldPos.meters(-9.5, 2.25, -7.2),
			materialId: stoneMaterialId,
			motionType: .dynamic,
			mass: 7.0,
			userData: boilUserColor(246, 108, 92)
		))
		try world.setBodyCanSleep(roller, canSleep: false)

		// Shared anchor marker shapes for visual clarity
		let hubShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.25, y: 0.25, z: 0.25))
		let bobShape = try world.createSphereShape(radius: 0.40)

		// 1. Point pendulum
		self.pointAnchor = WorldPos.meters(-10.0, 5.6, -1.8)
		let pointHub = try world.createBody(BodyDesc(shape: hubShape, position: pointAnchor, motionType: .static, userData: boilUserColor(150, 158, 172)))
		self.pointBob = try world.createBody(BodyDesc(
			shape: bobShape,
			position: WorldPos.meters(-8.6, 4.4, -1.8),
			linearVelocity: Vec3d(x: 0.0, y: 0.0, z: 2.2),
			motionType: .dynamic,
			mass: 6.0,
			linearDamping: 0.01,
			userData: boilUserColor(242, 108, 96)
		))
		try world.setBodyCanSleep(pointBob, canSleep: false)
		self.pointJoint = try world.createJoint(JointDesc(
			kind: .point,
			bodyA: pointHub,
			bodyB: pointBob,
			localPosA: .zero,
			localPosB: Vec3f(x: -1.4, y: 1.2, z: 0.0)
		))

		// 2. Motorized Hinge windmill (velocity mode)
		self.hingeAnchor = WorldPos.meters(-9.5, 4.5, 3.0)
		let hingeHub = try world.createBody(BodyDesc(shape: hubShape, position: hingeAnchor, motionType: .static, userData: boilUserColor(150, 158, 172)))
		let bladeShape = try world.createBoxShape(halfExtents: Vec3f(x: 1.8, y: 0.22, z: 0.14))
		self.hingeBlade = try world.createBody(BodyDesc(
			shape: bladeShape,
			position: hingeAnchor,
			motionType: .dynamic,
			mass: 2.5,
			linearDamping: 0.0,
			angularDamping: 0.01,
			userData: boilUserColor(92, 212, 240)
		))
		try world.setBodyCanSleep(hingeBlade, canSleep: false)
		self.hingeJoint = try world.createJoint(JointDesc(
			kind: .hinge,
			bodyA: hingeHub,
			bodyB: hingeBlade,
			localPosA: .zero,
			localPosB: .zero,
			localAxisA: Vec3f(x: 0, y: 0, z: 1),
			localAxisB: Vec3f(x: 0, y: 0, z: 1),
			localNormalA: Vec3f(x: 1, y: 0, z: 0),
			localNormalB: Vec3f(x: 1, y: 0, z: 0),
			motorMode: .velocity,
			motorTarget: 6.0,
			motorMaxEffort: 240.0
		))

		// 3. Slider spring-damper + setJointLimits
		self.sliderAnchor = WorldPos.meters(-6.2, 3.6, -4.6)
		let sliderHub = try world.createBody(BodyDesc(shape: hubShape, position: sliderAnchor, motionType: .static, userData: boilUserColor(150, 158, 172)))
		let carriageShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.42, y: 0.34, z: 0.34))
		self.sliderCarriage = try world.createBody(BodyDesc(
			shape: carriageShape,
			position: WorldPos.meters(-4.9, 3.6, -4.6),
			linearVelocity: Vec3d(x: -1.8, y: 0.0, z: 0.0),
			motionType: .dynamic,
			mass: 4.0,
			linearDamping: 0.01,
			userData: boilUserColor(112, 224, 146)
		))
		try world.setBodyCanSleep(sliderCarriage, canSleep: false)
		self.sliderJoint = try world.createJoint(JointDesc(
			kind: .slider,
			bodyA: sliderHub,
			bodyB: sliderCarriage,
			localAxisA: Vec3f(x: 1, y: 0, z: 0),
			localAxisB: Vec3f(x: 1, y: 0, z: 0),
			localNormalA: Vec3f(x: 0, y: 1, z: 0),
			localNormalB: Vec3f(x: 0, y: 1, z: 0),
			minLimit: -1.2,
			maxLimit: 1.2,
			frequencyHz: 1.8,
			dampingRatio: 0.22,
			hasLimits: true
		))
		try world.setJointLimits(sliderJoint, hasLimits: true, minLimit: -1.8, maxLimit: 1.8)

		// 4. Distance bilateral rod
		self.distanceA = try world.createBody(BodyDesc(
			shape: bobShape,
			position: WorldPos.meters(-6.2, 4.4, 5.8),
			motionType: .static,
			userData: boilUserColor(160, 170, 184)
		))
		self.distanceB = try world.createBody(BodyDesc(
			shape: bobShape,
			position: WorldPos.meters(-4.2, 4.4, 5.8),
			linearVelocity: Vec3d(x: 2.0, y: 0.0, z: 1.6),
			motionType: .dynamic,
			mass: 5.0,
			linearDamping: 0.01,
			userData: boilUserColor(238, 178, 76)
		))
		try world.setBodyCanSleep(distanceB, canSleep: false)
		self.distanceJoint = try world.createJoint(JointDesc(
			kind: .distance,
			bodyA: distanceA,
			bodyB: distanceB,
			minLimit: 2.0,
			maxLimit: 2.0
		))

		// 5. Cone limit joint
		self.coneAnchor = WorldPos.meters(-2.2, 5.6, 5.8)
		let coneHub = try world.createBody(BodyDesc(shape: hubShape, position: coneAnchor, motionType: .static, userData: boilUserColor(150, 158, 172)))
		let coneShape = try world.createCapsuleShape(halfHeight: 0.55, radius: 0.26)
		self.conePendulum = try world.createBody(BodyDesc(
			shape: coneShape,
			position: WorldPos.meters(-2.2, 4.5, 5.8),
			angularVelocity: Vec3d(x: 3.2, y: 0.0, z: 4.5),
			motionType: .dynamic,
			mass: 4.0,
			userData: boilUserColor(218, 128, 240)
		))
		try world.setBodyCanSleep(conePendulum, canSleep: false)
		self.coneJoint = try world.createJoint(JointDesc(
			kind: .cone,
			bodyA: coneHub,
			bodyB: conePendulum,
			localPosA: .zero,
			localPosB: Vec3f(x: 0, y: 1.1, z: 0),
			localAxisA: Vec3f(x: 0, y: -1, z: 0),
			localAxisB: Vec3f(x: 0, y: -1, z: 0),
			maxLimit: 0.45,
			hasLimits: true
		))

		// 6. SwingTwist gimbal
		self.swingTwistAnchor = WorldPos.meters(0.8, 5.6, 5.8)
		let stHub = try world.createBody(BodyDesc(shape: hubShape, position: swingTwistAnchor, motionType: .static, userData: boilUserColor(150, 158, 172)))
		self.swingTwistBody = try world.createBody(BodyDesc(
			shape: coneShape,
			position: WorldPos.meters(0.8, 4.6, 5.8),
			angularVelocity: Vec3d(x: 4.0, y: 3.0, z: 1.5),
			motionType: .dynamic,
			mass: 4.0,
			userData: boilUserColor(118, 198, 246)
		))
		try world.setBodyCanSleep(swingTwistBody, canSleep: false)
		self.swingTwistJoint = try world.createJoint(JointDesc(
			kind: .swingTwist,
			bodyA: stHub,
			bodyB: swingTwistBody,
			localPosA: .zero,
			localPosB: Vec3f(x: 0, y: 1.0, z: 0),
			localAxisA: Vec3f(x: 1, y: 0, z: 0),
			localAxisB: Vec3f(x: 1, y: 0, z: 0),
			localNormalA: Vec3f(x: 0, y: 1, z: 0),
			localNormalB: Vec3f(x: 0, y: 1, z: 0),
			minLimit: 0.55,
			maxLimit: 0.55,
			twistMin: -0.4,
			twistMax: 0.4,
			hasLimits: true
		))

		// 7. SixDof with selective lock mask + setJointDofMotor (spin around Y = dofIndex 4)
		self.sixDofAnchor = WorldPos.meters(3.8, 4.2, 5.8)
		let sixHub = try world.createBody(BodyDesc(shape: hubShape, position: sixDofAnchor, motionType: .static, userData: boilUserColor(150, 158, 172)))
		self.sixDofBody = try world.createBody(BodyDesc(
			shape: try world.createBoxShape(halfExtents: Vec3f(x: 0.58, y: 0.24, z: 0.32)),
			position: WorldPos.meters(3.8, 4.2, 5.8),
			linearVelocity: Vec3d(x: 0.8, y: 0.0, z: 0.0),
			motionType: .dynamic,
			mass: 3.5,
			userData: boilUserColor(246, 134, 186)
		))
		try world.setBodyCanSleep(sixDofBody, canSleep: false)
		self.sixDofJoint = try world.createJoint(JointDesc(
			kind: .sixDof,
			bodyA: sixHub,
			bodyB: sixDofBody,
			dofLockedMask: [.ty, .tz, .rx, .rz]
		))
		try world.setJointDofMotor(sixDofJoint, dofIndex: 4, mode: .velocity, target: 3.5, maxEffort: 120.0, kp: 0.0, kd: 0.0)

		// 8. Gear (1:3) pair driven by a motorized hinge on the driver shaft (world Z axis)
		let smallGearShape = try world.createCylinderShape(halfHeight: 0.22, radius: 0.65)
		let largeGearShape = try world.createCylinderShape(halfHeight: 0.22, radius: 1.30)
		let gearRot = Quatd(simd_quatd(angle: .pi * 0.5, axis: SIMD3<Double>(1, 0, 0)))
		let gearHubA = try world.createBody(BodyDesc(shape: hubShape, position: WorldPos.meters(7.5, 4.0, -2.5), motionType: .static, userData: boilUserColor(150, 158, 172)))
		self.gearDriver = try world.createBody(BodyDesc(
			shape: smallGearShape,
			position: WorldPos.meters(7.5, 4.0, -2.5),
			rotation: gearRot,
			motionType: .dynamic,
			mass: 3.0,
			angularDamping: 0.0,
			userData: boilUserColor(242, 198, 72)
		))
		try world.setBodyCanSleep(gearDriver, canSleep: false)
		_ = try world.createJoint(JointDesc(
			kind: .hinge,
			bodyA: gearHubA,
			bodyB: gearDriver,
			localAxisA: Vec3f(x: 0, y: 0, z: 1),
			localAxisB: Vec3f(x: 0, y: 1, z: 0),
			localNormalA: Vec3f(x: 1, y: 0, z: 0),
			localNormalB: Vec3f(x: 1, y: 0, z: 0),
			motorMode: .velocity,
			motorTarget: 4.5,
			motorMaxEffort: 180.0
		))
		let gearHubB = try world.createBody(BodyDesc(shape: hubShape, position: WorldPos.meters(9.5, 4.0, -2.5), motionType: .static, userData: boilUserColor(150, 158, 172)))
		self.gearDriven = try world.createBody(BodyDesc(
			shape: largeGearShape,
			position: WorldPos.meters(9.5, 4.0, -2.5),
			rotation: gearRot,
			motionType: .dynamic,
			mass: 6.0,
			angularDamping: 0.0,
			userData: boilUserColor(218, 132, 68)
		))
		try world.setBodyCanSleep(gearDriven, canSleep: false)
		_ = try world.createJoint(JointDesc(
			kind: .hinge,
			bodyA: gearHubB,
			bodyB: gearDriven,
			localAxisA: Vec3f(x: 0, y: 0, z: 1),
			localAxisB: Vec3f(x: 0, y: 1, z: 0),
			localNormalA: Vec3f(x: 1, y: 0, z: 0),
			localNormalB: Vec3f(x: 1, y: 0, z: 0)
		))
		self.gearJoint = try world.createJoint(JointDesc(
			kind: .gear,
			bodyA: gearDriver,
			bodyB: gearDriven,
			localAxisA: Vec3f(x: 0, y: 1, z: 0), // cylinder local Y aligns with world Z after X-rot 90°
			localAxisB: Vec3f(x: 0, y: 1, z: 0),
			ratio: 1.0 / 3.0
		))

		// 9. RackAndPinion
		self.pinionBody = try world.createBody(BodyDesc(
			shape: try world.createCylinderShape(halfHeight: 0.22, radius: 0.50),
			position: WorldPos.meters(8.2, 2.3, 0.8),
			rotation: gearRot,
			angularVelocity: Vec3d(x: 0.0, y: 0.0, z: 2.4),
			motionType: .kinematic,
			userData: boilUserColor(110, 224, 212)
		))
		self.rackBody = try world.createBody(BodyDesc(
			shape: try world.createBoxShape(halfExtents: Vec3f(x: 1.6, y: 0.22, z: 0.28)),
			position: WorldPos.meters(8.2, 1.55, 0.8),
			motionType: .dynamic,
			dofMask: [.tx],
			mass: 4.0,
			linearDamping: 0.0,
			userData: boilUserColor(148, 188, 240)
		))
		try world.setBodyCanSleep(rackBody, canSleep: false)
		self.rackPinionJoint = try world.createJoint(JointDesc(
			kind: .rackAndPinion,
			bodyA: rackBody,
			bodyB: pinionBody,
			localAxisA: Vec3f(x: 1, y: 0, z: 0),
			localAxisB: Vec3f(x: 0, y: 1, z: 0),
			ratio: 0.5
		))

		// 10. Pulley with fixedPointA / fixedPointB
		self.pulleyFixedA = WorldPos.meters(9.0, 6.2, -5.6)
		self.pulleyFixedB = WorldPos.meters(11.0, 6.2, -5.6)
		_ = try world.createBody(BodyDesc(shape: hubShape, position: pulleyFixedA, motionType: .static, userData: boilUserColor(168, 176, 190)))
		_ = try world.createBody(BodyDesc(shape: hubShape, position: pulleyFixedB, motionType: .static, userData: boilUserColor(168, 176, 190)))
		self.pulleyMassA = try world.createBody(BodyDesc(
			shape: try world.createBoxShape(halfExtents: Vec3f(x: 0.36, y: 0.36, z: 0.36)),
			position: WorldPos.meters(9.0, 3.6, -5.6),
			motionType: .dynamic,
			mass: 2.0,
			userData: boilUserColor(124, 212, 128)
		))
		self.pulleyMassB = try world.createBody(BodyDesc(
			shape: try world.createBoxShape(halfExtents: Vec3f(x: 0.44, y: 0.44, z: 0.44)),
			position: WorldPos.meters(11.0, 3.6, -5.6),
			motionType: .dynamic,
			mass: 5.0,
			userData: boilUserColor(232, 118, 86)
		))
		try world.setBodyCanSleep(pulleyMassA, canSleep: false)
		try world.setBodyCanSleep(pulleyMassB, canSleep: false)
		self.pulleyJoint = try world.createJoint(JointDesc(
			kind: .pulley,
			bodyA: pulleyMassA,
			bodyB: pulleyMassB,
			maxLimit: 5.2,
			ratio: 1.0,
			fixedPointA: pulleyFixedA,
			fixedPointB: pulleyFixedB,
			hasFixedPoints: true
		))

		// 11. Path circular arc guide
		self.pathCenter = WorldPos.meters(6.5, 5.2, -5.6)
		let pathHub = try world.createBody(BodyDesc(shape: hubShape, position: pathCenter, motionType: .static, userData: boilUserColor(150, 158, 172)))
		self.pathBead = try world.createBody(BodyDesc(
			shape: try world.createSphereShape(radius: 0.32),
			position: WorldPos.meters(8.2, 5.2, -5.6),
			linearVelocity: Vec3d(x: 0.0, y: 0.0, z: -4.2),
			motionType: .dynamic,
			mass: 2.0,
			linearDamping: 0.0,
			userData: boilUserColor(250, 224, 96)
		))
		try world.setBodyCanSleep(pathBead, canSleep: false)
		self.pathJoint = try world.createJoint(JointDesc(
			kind: .path,
			bodyA: pathHub,
			bodyB: pathBead,
			localAxisA: Vec3f(x: 0, y: 1, z: 0),
			pathP0: .zero,
			pathP1: Vec3f(x: 1.7, y: 0.0, z: 0.0),
			pathIsArc: true
		))

		// 12. Breakable Fixed bridge with heavy anvil drop
		self.bridgePillar = try world.createBody(BodyDesc(
			shape: try world.createBoxShape(halfExtents: Vec3f(x: 0.45, y: 1.25, z: 0.65)),
			position: WorldPos.meters(4.2, 1.25, 2.8),
			motionType: .static,
			userData: boilUserColor(126, 134, 146)
		))
		self.bridgeSpan = try world.createBody(BodyDesc(
			shape: try world.createBoxShape(halfExtents: Vec3f(x: 1.35, y: 0.18, z: 0.55)),
			position: WorldPos.meters(6.0, 2.32, 2.8),
			motionType: .dynamic,
			mass: 10.0,
			userData: boilUserColor(186, 142, 92)
		))
		try world.setBodyCanSleep(bridgeSpan, canSleep: false)
		self.bridgeJoint = try world.createJoint(JointDesc(
			kind: .fixed,
			bodyA: bridgePillar,
			bodyB: bridgeSpan,
			localPosA: Vec3f(x: 0.45, y: 1.07, z: 0.0),
			localPosB: Vec3f(x: -1.35, y: 0.0, z: 0.0),
			breakForce: 160.0,
			breakTorque: 320.0
		))
		self.bridgeAnvil = try world.createBody(BodyDesc(
			shape: try world.createBoxShape(halfExtents: Vec3f(x: 0.45, y: 0.45, z: 0.45)),
			position: WorldPos.meters(6.4, 5.4, 2.8),
			materialId: stoneMaterialId,
			motionType: .dynamic,
			mass: 80.0,
			userData: boilUserColor(72, 76, 86)
		))
		try world.setBodyCanSleep(bridgeAnvil, canSleep: false)

		// Live rebind demonstration anchors
		self.spareAnchorA = try world.createBody(BodyDesc(shape: hubShape, position: WorldPos.meters(-3.2, 3.6, -4.6), motionType: .static, userData: boilUserColor(140, 150, 165)))
		self.spareAnchorB = try world.createBody(BodyDesc(shape: hubShape, position: WorldPos.meters(-3.2, 4.4, -3.2), motionType: .static, userData: boilUserColor(140, 150, 165)))

		self.allTwelveJoints = [
			pointJoint, hingeJoint, sliderJoint, distanceJoint,
			coneJoint, swingTwistJoint, sixDofJoint, gearJoint,
			rackPinionJoint, pulleyJoint, pathJoint, bridgeJoint,
		]

		world.optimizeBroadphase()
	}

	public func step() throws {
		try world.step(dt: preferredDt, substeps: preferredSubsteps)
		simTime += preferredDt
		stepCount += 1

		// Drain ContactEvents every step with explicit capacity to bound per-step allocation
		let drained = try world.drainContacts(maxEvents: 512)
		totalContactEvents += UInt64(drained.count)
		if !drained.isEmpty {
			recentContacts = Array(drained.prefix(64))
		} else {
			recentContacts.removeAll(keepingCapacity: true)
		}

		latestHingeReaction = try? world.jointReactionEx(hingeJoint)
		latestBridgeReaction = try? world.jointReactionEx(bridgeJoint)

		// Oscillate rack pinion cleanly so it stays visually centered in view
		if stepCount % 90 == 0 {
			let dir: Double = ((stepCount / 90) % 2 == 0) ? 2.4 : -2.4
			try? world.setBodyVelocity(pinionBody, linear: .zero, angular: Vec3d(x: 0, y: 0, z: dir))
		}
	}

	public func triggerPrimaryAction() throws {
		launchCounter += 1
		let xOffset = Double((launchCounter % 3) - 1) * 0.65
		let yOffset = 1.45 + Double(launchCounter % 2) * 0.6
		let ball = try world.createBody(BodyDesc(
			shape: cannonballShape,
			position: WorldPos.meters(xOffset, yOffset, 12.5),
			linearVelocity: Vec3d(x: -xOffset * 3.0, y: 0.75, z: -120.0),
			materialId: stoneMaterialId,
			motionType: .dynamic,
			motionQuality: .linearCast,
			mass: 16.0,
			linearDamping: 0.008,
			angularDamping: 0.02,
			userData: boilUserColor(255, 166, 62)
		))
		try world.setBodyCanSleep(ball, canSleep: false)
		cannonballs.append(ball)

		// Toggle compound child visibility and demonstrate live rebindJoint + preserveWarmStart
		compoundExtraEnabled.toggle()
		try world.setCompoundChildEnabled(compoundShape, childIndex: 2, enabled: compoundExtraEnabled)
		spareRebound.toggle()
		let nextAnchor = spareRebound ? spareAnchorB : spareAnchorA
		try? world.rebindJoint(
			sliderJoint,
			newA: nextAnchor,
			newLocalPosA: .zero,
			newB: sliderCarriage,
			newLocalPosB: .zero,
			preserveWarmStart: true
		)
	}

	public func makeFrameDescriptor() -> Metal4FrameDescriptor {
		var lines: [Metal4DebugLine] = []
		lines.reserveCapacity(128)

		func rel(_ p: WorldPos) -> SIMD3<Float> { p.relativeOffset(from: camera.origin) }
		func bodyRel(_ h: Handle) -> SIMD3<Float>? {
			guard let pose = try? world.bodyPose(h) else { return nil }
			return rel(pose.position)
		}

		let jointColor = SIMD4<Float>(0.38, 0.88, 1.0, 0.92)
		let pulleyColor = SIMD4<Float>(0.98, 0.82, 0.34, 0.95)
		let contactColor = SIMD4<Float>(1.0, 0.35, 0.25, 0.95)

		if let p = bodyRel(pointBob) { lines.append(Metal4DebugLine(start: rel(pointAnchor), end: p, color: jointColor)) }
		if let p = bodyRel(hingeBlade) { lines.append(Metal4DebugLine(start: rel(hingeAnchor), end: p, color: jointColor)) }
		if let p = bodyRel(sliderCarriage) { lines.append(Metal4DebugLine(start: rel(sliderAnchor), end: p, color: jointColor)) }
		if let a = bodyRel(distanceA), let b = bodyRel(distanceB) { lines.append(Metal4DebugLine(start: a, end: b, color: jointColor)) }
		if let p = bodyRel(conePendulum) { lines.append(Metal4DebugLine(start: rel(coneAnchor), end: p, color: jointColor)) }
		if let p = bodyRel(swingTwistBody) { lines.append(Metal4DebugLine(start: rel(swingTwistAnchor), end: p, color: jointColor)) }
		if let p = bodyRel(sixDofBody) { lines.append(Metal4DebugLine(start: rel(sixDofAnchor), end: p, color: jointColor)) }
		if let a = bodyRel(gearDriver), let b = bodyRel(gearDriven) { lines.append(Metal4DebugLine(start: a, end: b, color: jointColor)) }
		if let a = bodyRel(pinionBody), let b = bodyRel(rackBody) { lines.append(Metal4DebugLine(start: a, end: b, color: jointColor)) }
		if let a = bodyRel(pulleyMassA), let b = bodyRel(pulleyMassB) {
			lines.append(Metal4DebugLine(start: rel(pulleyFixedA), end: a, color: pulleyColor))
			lines.append(Metal4DebugLine(start: rel(pulleyFixedA), end: rel(pulleyFixedB), color: pulleyColor))
			lines.append(Metal4DebugLine(start: rel(pulleyFixedB), end: b, color: pulleyColor))
		}
		if let p = bodyRel(pathBead) {
			lines.append(Metal4DebugLine(start: rel(pathCenter), end: p, color: pulleyColor))
			let segs = 24
			for i in 0..<segs {
				let t0 = Float(i) / Float(segs) * 2.0 * Float.pi
				let t1 = Float(i + 1) / Float(segs) * 2.0 * Float.pi
				let c = rel(pathCenter)
				lines.append(Metal4DebugLine(
					start: c + SIMD3<Float>(cos(t0) * 1.7, 0, sin(t0) * 1.7),
					end: c + SIMD3<Float>(cos(t1) * 1.7, 0, sin(t1) * 1.7),
					color: SIMD4<Float>(0.98, 0.85, 0.35, 0.55)
				))
			}
		}
		if !world.isJointBroken(bridgeJoint), let a = bodyRel(bridgePillar), let b = bodyRel(bridgeSpan) {
			lines.append(Metal4DebugLine(start: a, end: b, color: SIMD4<Float>(0.95, 0.58, 0.25, 0.95)))
		}

		// Contact event normals from last step
		for c in recentContacts {
			let start = rel(c.worldPoint)
			let normal = c.worldNormal.simd
			let mag = min(max(c.normalImpulse * 0.04, 0.25), 1.4)
			lines.append(Metal4DebugLine(start: start, end: start + normal * mag, color: contactColor))
		}

		return Metal4FrameDescriptor(
			camera: camera,
			clearColor: SIMD4<Double>(0.05, 0.07, 0.11, 1.0),
			debugLines: lines,
			timeSeconds: Float(simTime)
		)
	}

	public func liveMetrics() -> [ExemplarMetric] {
		let windmillWz = (try? world.bodyVelocity(hingeBlade).angular.z) ?? 0.0
		let gearWz = (try? world.bodyVelocity(gearDriven).angular.z) ?? 0.0
		let bridgeBroken = world.isJointBroken(bridgeJoint)
		let hingeWork = latestHingeReaction?.positiveMotorWorkJoules ?? 0.0
		let bridgePeak = latestBridgeReaction?.peakSubstepImpulse ?? 0.0
		return [
			ExemplarMetric("Joints Live", "\(world.jointCount) / 12 kinds"),
			ExemplarMetric("Windmill ωz", "\(boilFormat(windmillWz)) rad/s"),
			ExemplarMetric("Gear 1:3 ωz", "\(boilFormat(gearWz)) rad/s"),
			ExemplarMetric("Bridge State", bridgeBroken ? "SNAPPED" : "INTACT (pk \(boilFormat(Double(bridgePeak), decimals: 1)))"),
			ExemplarMetric("Motor Work+", "\(boilFormat(Double(hingeWork), decimals: 1)) J"),
			ExemplarMetric("Contacts Drained", "\(totalContactEvents)"),
			ExemplarMetric("Cannonballs", "\(cannonballs.count)"),
		]
	}

	public func verifyInvariants() -> ExemplarVerificationResult {
		var maxPyramidDisp = 0.0
		var minPyramidY = Double.greatestFiniteMagnitude
		var anyNaN = false

		for (idx, h) in pyramidBoxes.enumerated() {
			guard let pose = try? world.bodyPose(h) else {
				anyNaN = true
				continue
			}
			let p = pose.position.toSIMD3Double()
			if !p.x.isFinite || !p.y.isFinite || !p.z.isFinite {
				anyNaN = true
				continue
			}
			minPyramidY = min(minPyramidY, p.y)
			let disp = simd_length(p - initialPyramidPositions[idx].toSIMD3Double())
			maxPyramidDisp = max(maxPyramidDisp, disp)
		}

		let windmillWz = (try? world.bodyVelocity(hingeBlade).angular.z) ?? 0.0
		if !windmillWz.isFinite { anyNaN = true }
		let bridgeBroken = world.isJointBroken(bridgeJoint)
		let bridgeReacted = bridgeBroken || ((latestBridgeReaction?.peakSubstepImpulse ?? 0.0) > 1.0)
		let jointsValid = allTwelveJoints.count == 12 && world.jointCount >= 12

		let passed =
			jointsValid &&
			abs(windmillWz - 6.0) < 1.2 &&
			maxPyramidDisp > 0.35 &&
			minPyramidY >= -0.25 &&
			bridgeReacted &&
			totalContactEvents > 0 &&
			!anyNaN

		let metrics = [
			ExemplarMetric("All 12 Joints", jointsValid ? "PASS (\(world.jointCount))" : "FAIL (\(world.jointCount))"),
			ExemplarMetric("Windmill ωz", boilFormat(windmillWz)),
			ExemplarMetric("Pyramid Max Δ", "\(boilFormat(maxPyramidDisp)) m"),
			ExemplarMetric("Pyramid Min Y", "\(boilFormat(minPyramidY)) m"),
			ExemplarMetric("Bridge Reacted", bridgeBroken ? "BROKEN" : (bridgeReacted ? "LOADED" : "IDLE")),
			ExemplarMetric("Contacts", "\(totalContactEvents)"),
			ExemplarMetric("Finite Check", anyNaN ? "NAN!" : "OK"),
		]
		let summary = passed
			? "All 12 joints live, windmill locked near 6 rad/s, LinearCast scattered pyramid cleanly, contacts drained."
			: "Invariant mismatch: joints=\(jointsValid), wz=\(boilFormat(windmillWz)), maxDisp=\(boilFormat(maxPyramidDisp)), minY=\(boilFormat(minPyramidY)), bridge=\(bridgeReacted), contacts=\(totalContactEvents), nan=\(anyNaN)."
		return ExemplarVerificationResult(passed: passed, summary: summary, metrics: metrics)
	}
}

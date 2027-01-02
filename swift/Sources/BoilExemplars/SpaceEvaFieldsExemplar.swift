// Boil Physics Engine — Exemplar 6: Interstellar Coordinates, Gravity, Relativity, EM, Thermal & Zero-G EVA
// SPDX-License-Identifier: MIT

import Boil
import BoilMetal4
import Foundation
import simd

/// Zero-gravity deep-space lab anchored at `x = 10^15 m` demonstrating floating-origin precision,
/// hierarchical rotating reference frames, J2 oblate orbital gravity with analytic Kepler rail warp,
/// special-relativistic time dilation, Lorentz cyclotron/dipole/eddy EM physics, stellar radiation
/// with eclipse occlusion & solar sails, thermal conduction links, and a tethered zero-G EVA actor.
public final class SpaceEvaFieldsExemplar: BoilExemplar {
	/// Exact `10^15 m` coordinate represented losslessly on Boil's 4096 m integer cell lattice.
	public static let interstellarAnchor = WorldPos(cellX: 244_140_625_000, cellY: 0, cellZ: 0, localX: 0, localY: 0, localZ: 0)

	public let exemplarID: BoilExemplarID = .spaceEvaFields
	public let title: String = "Space, EVA & Universal Fields"
	public let subtitle: String = "10^15 m Origin • J2 Orbits & Rails • Relativity • EM • Solar Sail & Eclipse • Zero-G EVA"
	public let actionLabel: String = "Kepler Warp & EVA Pulse"
	public let preferredDt: Double = 1.0 / 60.0
	public let preferredSubsteps: UInt32 = 4

	public let world: BoilWorld
	public var camera: FloatingOriginCamera
	public private(set) var simTime: Double = 0.0
	public private(set) var stepCount: UInt64 = 0

	// Scene handles
	public let starshipHullBody: Handle
	public let targetProbeBody: Handle
	public let habitatFrame: Handle
	public let habitatHubBody: Handle
	public let habitatRimBodies: [Handle]
	public let coriolisProbeBody: Handle
	public let planetBody: Handle
	public let satelliteBody: Handle
	public let relativisticCruiserBody: Handle
	public let cyclotronBody: Handle
	public let dipoleABody: Handle
	public let dipoleBBody: Handle
	public let eddyPlateBody: Handle
	public let eclipseOccluderBody: Handle
	public let solarSailBody: Handle
	public let thermalHotBody: Handle
	public let thermalColdBody: Handle
	public let evaAnchorBody: Handle
	public let evaCharacter: Handle
	public let evaCable: Handle

	// Domain anchors & constants (all expressed relative to `interstellarAnchor`)
	private let speedOfLight: Double = 100.0
	private let rayOrigin: WorldPos
	private let expectedRayDistance: Double = 10.0
	private let planetCenter: WorldPos
	private let planetMuGM: Double = 72.0
	private let planetRadius: Double = 2.6
	private let satelliteInitialRadius: Double = 5.5
	private let emCenter: WorldPos
	private let cyclotronInitialSpeed: Double = 10.0
	private let occluderBasePos: WorldPos
	private let eclipseTestPoint: WorldPos
	private let evaCenter: WorldPos
	private let evaTetherMaxLength: Float = 5.5
	private let initialThermalEnergyJ: Double
	private let initialThermalColdTemp: Double = 300.0
	private let initialThermalHotTemp: Double = 600.0
	private let cruiserStartPos: WorldPos
	private let cruiserSpeed: Double = 85.0 // 0.85c => gamma ~= 1.898, tau/t ~= 0.5268
	private var cruiserDirSign: Double = 1.0

	// Rolling verification state
	private var minSatRadius: Double = .greatestFiniteMagnitude
	private var maxSatRadius: Double = 0.0
	private var lastRailWarpRadiusDelta: Double = 0.0
	private var lastRayHit: RayHit?
	private var maxEvaDistance: Double = 0.0
	private var evaShapeResizedOk: Bool = false
	private var cyclotronTrail: [SIMD3<Float>] = []
	private var satelliteTrail: [SIMD3<Float>] = []
	private var cruiserTrail: [SIMD3<Float>] = []

	public init(config: ExemplarConfig = ExemplarConfig()) throws {
		let worldDesc = config.makeWorldDesc(
			maxBodies: 1_024,
			maxContacts: 4_096,
			gravity: Vec3d(x: 0.0, y: 0.0, z: 0.0)
		)
		self.world = try BoilWorld(desc: worldDesc)

		let anchor = Self.interstellarAnchor
		self.planetCenter = anchor.translated(by: SIMD3<Double>(-20.0, 0.0, 0.0))
		self.emCenter = anchor.translated(by: SIMD3<Double>(20.0, 0.0, 4.0))
		self.occluderBasePos = anchor.translated(by: SIMD3<Double>(-10.0, -4.5, 16.0))
		self.eclipseTestPoint = anchor.translated(by: SIMD3<Double>(-4.0, -4.5, 16.0))
		self.evaCenter = anchor.translated(by: SIMD3<Double>(4.0, 2.0, 10.0))
		self.cruiserStartPos = anchor.translated(by: SIMD3<Double>(-10.0, 7.5, -6.0))
		self.rayOrigin = anchor.translated(by: SIMD3<Double>(-4.8, 0.0, -14.0))
		self.initialThermalEnergyJ = 1_000.0 * initialThermalHotTemp + 2_000.0 * initialThermalColdTemp

		// 1. Interstellar starship hull & target probe for lock-free raycasting at 10^15 m.
		let hullShape = try world.createBoxShape(halfExtents: Vec3f(x: 1.6, y: 0.65, z: 0.75))
		self.starshipHullBody = try world.createBody(BodyDesc(
			shape: hullShape,
			position: anchor.translated(by: SIMD3<Double>(-6.5, 0.0, -14.0)),
			motionType: .static,
			userData: boilUserColor(186, 198, 214)
		))
		let probeShape = try world.createSphereShape(radius: 1.0)
		self.targetProbeBody = try world.createBody(BodyDesc(
			shape: probeShape,
			position: anchor.translated(by: SIMD3<Double>(6.2, 0.0, -14.0)),
			motionType: .static,
			userData: boilUserColor(80, 224, 240)
		))

		// 2. Hierarchical rotating ReferenceFrame habitat ring with Coriolis tracer probe.
		let habitatCenter = anchor.translated(by: SIMD3<Double>(-1.5, 0.0, 10.0))
		self.habitatFrame = try world.createFrame(
			parent: .invalid,
			localOrigin: habitatCenter,
			localOmega: Vec3d(x: 0.0, y: 0.45, z: 0.0)
		)
		let hubShape = try world.createCylinderShape(halfHeight: 0.4, radius: 0.7)
		self.habitatHubBody = try world.createBody(BodyDesc(
			shape: hubShape,
			position: habitatCenter,
			frame: habitatFrame,
			motionType: .kinematic,
			userData: boilUserColor(124, 148, 178)
		))
		let rimShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.55, y: 0.35, z: 0.95))
		var rims: [Handle] = []
		let ringR = 3.0
		for i in 0..<4 {
			let ang = Double(i) * (Double.pi * 0.5)
			let rimPos = habitatCenter.translated(by: SIMD3<Double>(cos(ang) * ringR, 0.0, sin(ang) * ringR))
			let rimRot = Quatd(simd_quatd(angle: -ang, axis: SIMD3<Double>(0, 1, 0)))
			let rim = try world.createBody(BodyDesc(
				shape: rimShape,
				position: rimPos,
				rotation: rimRot,
				frame: habitatFrame,
				motionType: .kinematic,
				userData: boilUserColor(96, 176, 222)
			))
			rims.append(rim)
		}
		self.habitatRimBodies = rims

		let coriolisShape = try world.createSphereShape(radius: 0.22)
		let coriolis = try world.createBody(BodyDesc(
			shape: coriolisShape,
			position: habitatCenter.translated(by: SIMD3<Double>(1.1, 0.45, 0.0)),
			linearVelocity: Vec3d(x: 0.55, y: 0.0, z: 0.0),
			frame: habitatFrame,
			motionType: .dynamic,
			mass: 1.0,
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(255, 198, 72)
		))
		try world.setBodyCanSleep(coriolis, canSleep: false)
		self.coriolisProbeBody = coriolis

		// 3. Central J2 oblate planet + orbiting satellite + Kepler rail warp check.
		let planetShape = try world.createSphereShape(radius: Float(planetRadius))
		self.planetBody = try world.createBody(BodyDesc(
			shape: planetShape,
			position: planetCenter,
			motionType: .static,
			userData: boilUserColor(58, 122, 224)
		))
		_ = try world.addGravitySourceEx(
			center: planetCenter,
			muGM: planetMuGM,
			surfaceRadius: planetRadius,
			softening: 0.0,
			j2: 0.02,
			equatorialRadius: planetRadius,
			spinAxis: Vec3d(x: 0.0, y: 1.0, z: 0.0),
			ownerBody: planetBody
		)

		let satSpeed = sqrt(planetMuGM / satelliteInitialRadius) * (1.0 + 0.75 * 0.02 * pow(planetRadius / satelliteInitialRadius, 2.0))
		let satShape = try world.createSphereShape(radius: 0.42)
		let sat = try world.createBody(BodyDesc(
			shape: satShape,
			position: planetCenter.translated(by: SIMD3<Double>(satelliteInitialRadius, 0.0, 0.0)),
			linearVelocity: Vec3d(x: 0.0, y: 0.0, z: satSpeed),
			motionType: .dynamic,
			mass: 1.0,
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(246, 224, 112)
		))
		try world.setBodyCanSleep(sat, canSleep: false)
		self.satelliteBody = sat

		// 4. Special relativity (c = 100 m/s) with a cruiser at 0.85c.
		try world.setRelativity(enabled: true, speedOfLightMps: speedOfLight)
		let cruiserShape = try world.createCapsuleShape(halfHeight: 0.85, radius: 0.36)
		let cruiserRot = Quatd(simd_quatd(angle: Double.pi * 0.5, axis: SIMD3<Double>(0, 0, 1)))
		let cruiser = try world.createBody(BodyDesc(
			shape: cruiserShape,
			position: cruiserStartPos,
			rotation: cruiserRot,
			linearVelocity: Vec3d(x: cruiserSpeed, y: 0.0, z: 0.0),
			motionType: .dynamic,
			motionQuality: .linearCast,
			mass: 5.0,
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(255, 116, 212)
		))
		try world.setBodyCanSleep(cruiser, canSleep: false)
		self.relativisticCruiserBody = cruiser

		// 5. Electromagnetism: regional B-field + Boris cyclotron + magnetic dipole pair + eddy-braked plate.
		_ = try world.addEmFieldRegion(
			center: emCenter,
			radiusMeters: 16.0,
			electricE: .zero,
			magneticB: Vec3d(x: 0.0, y: 2.0, z: 0.0),
			active: true
		)
		let cycShape = try world.createSphereShape(radius: 0.32)
		let cyc = try world.createBody(BodyDesc(
			shape: cycShape,
			position: emCenter.translated(by: SIMD3<Double>(0.0, 0.0, 5.0)),
			linearVelocity: Vec3d(x: cyclotronInitialSpeed, y: 0.0, z: 0.0),
			motionType: .dynamic,
			mass: 1.0,
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(72, 240, 168)
		))
		try world.setBodyCanSleep(cyc, canSleep: false)
		try world.setEmBody(EmBodyDesc(body: cyc, chargeC: 1.0, magneticDipoleLocal: .zero, eddyConductivity: 0.0))
		self.cyclotronBody = cyc

		let dipoleShape = try world.createSphereShape(radius: 0.34)
		let dipA = try world.createBody(BodyDesc(
			shape: dipoleShape,
			position: emCenter.translated(by: SIMD3<Double>(-2.4, 3.2, 0.0)),
			motionType: .dynamic,
			mass: 1.0,
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(255, 92, 92)
		))
		let dipB = try world.createBody(BodyDesc(
			shape: dipoleShape,
			position: emCenter.translated(by: SIMD3<Double>(2.4, 3.2, 0.0)),
			rotation: Quatd(simd_quatd(angle: 0.45, axis: SIMD3<Double>(0, 0, 1))),
			motionType: .dynamic,
			mass: 1.0,
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(92, 168, 255)
		))
		try world.setBodyCanSleep(dipA, canSleep: false)
		try world.setBodyCanSleep(dipB, canSleep: false)
		try world.setEmBody(EmBodyDesc(body: dipA, chargeC: 0.0, magneticDipoleLocal: Vec3f(x: 0.0, y: 24.0, z: 0.0)))
		try world.setEmBody(EmBodyDesc(body: dipB, chargeC: 0.0, magneticDipoleLocal: Vec3f(x: 0.0, y: 24.0, z: 0.0)))
		self.dipoleABody = dipA
		self.dipoleBBody = dipB

		let plateShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.72, y: 0.72, z: 0.08))
		let eddyPlate = try world.createBody(BodyDesc(
			shape: plateShape,
			position: emCenter.translated(by: SIMD3<Double>(-3.0, -3.5, 0.0)),
			linearVelocity: Vec3d(x: 8.5, y: 0.0, z: 0.0),
			motionType: .dynamic,
			mass: 1.0,
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(220, 168, 72)
		))
		try world.setBodyCanSleep(eddyPlate, canSleep: false)
		try world.setEmBody(EmBodyDesc(body: eddyPlate, chargeC: 0.0, magneticDipoleLocal: .zero, eddyConductivity: 0.35))
		self.eddyPlateBody = eddyPlate

		// 6. Thermal radiation star, moving eclipse occluder, solar sail, and conduction link pair.
		_ = try world.addThermalStar(
			position: anchor.translated(by: SIMD3<Double>(-1_000.0, -4.5, 16.0)),
			luminosityW: 3.828e26,
			isDirectional: true,
			directionUnit: Vec3d(x: 1.0, y: 0.0, z: 0.0),
			directionalIrradianceWM2: 1.0e6
		)
		let occShape = try world.createSphereShape(radius: 2.3)
		let occluder = try world.createBody(BodyDesc(
			shape: occShape,
			position: occluderBasePos,
			motionType: .kinematic,
			userData: boilUserColor(88, 72, 98)
		))
		_ = try world.addThermalOccluder(center: occluderBasePos, radiusMeters: 2.3, owner: occluder)
		self.eclipseOccluderBody = occluder

		let sailShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.08, y: 1.4, z: 1.4))
		let sail = try world.createBody(BodyDesc(
			shape: sailShape,
			position: anchor.translated(by: SIMD3<Double>(-4.0, 0.2, 16.0)),
			motionType: .dynamic,
			mass: 10.0,
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(250, 232, 148)
		))
		try world.setBodyCanSleep(sail, canSleep: false)
		try world.setThermalBody(ThermalBodyDesc(
			body: sail,
			heatCapacityJK: 5_000.0,
			emissivity: 0.5,
			absorptivity: 0.0,
			reflectivity: 1.0,
			radiativeAreaM2: 2.0,
			sailAreaM2: 1_200.0,
			sailNormalLocal: Vec3f(x: 1.0, y: 0.0, z: 0.0),
			conductivityWK: 0.0,
			temperatureK: 293.15,
			skidHeatingFraction: 0.0
		))
		self.solarSailBody = sail

		let thermShape = try world.createSphereShape(radius: 0.55)
		let hot = try world.createBody(BodyDesc(
			shape: thermShape,
			position: anchor.translated(by: SIMD3<Double>(3.2, -4.5, 16.0)),
			motionType: .dynamic,
			mass: 2.0,
			linearDamping: 0.0,
			userData: boilUserColor(255, 96, 48)
		))
		let cold = try world.createBody(BodyDesc(
			shape: thermShape,
			position: anchor.translated(by: SIMD3<Double>(5.4, -4.5, 16.0)),
			motionType: .dynamic,
			mass: 2.0,
			linearDamping: 0.0,
			userData: boilUserColor(72, 164, 255)
		))
		try world.setBodyCanSleep(hot, canSleep: false)
		try world.setBodyCanSleep(cold, canSleep: false)
		try world.setThermalBody(ThermalBodyDesc(
			body: hot, heatCapacityJK: 1_000.0, emissivity: 0.0, absorptivity: 0.0,
			reflectivity: 0.0, radiativeAreaM2: 0.0, temperatureK: initialThermalHotTemp, skidHeatingFraction: 0.0
		))
		try world.setThermalBody(ThermalBodyDesc(
			body: cold, heatCapacityJK: 2_000.0, emissivity: 0.0, absorptivity: 0.0,
			reflectivity: 0.0, radiativeAreaM2: 0.0, temperatureK: initialThermalColdTemp, skidHeatingFraction: 0.0
		))
		try world.addThermalLink(bodyA: hot, bodyB: cold, conductanceWK: 500.0)
		self.thermalHotBody = hot
		self.thermalColdBody = cold

		// 7. Zero-G EVA character + 1D cable + unilateral tether.
		let anchorShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.45, y: 0.45, z: 0.45))
		self.evaAnchorBody = try world.createBody(BodyDesc(
			shape: anchorShape,
			position: evaCenter,
			motionType: .static,
			userData: boilUserColor(210, 218, 232)
		))
		self.evaCharacter = try world.createCharacter(CharacterDesc(
			position: evaCenter.translated(by: SIMD3<Double>(2.0, 0.4, 0.0)),
			halfHeight: 0.55,
			radius: 0.30,
			mass: 75.0,
			applyGravity: false
		))
		try world.setCharacterZeroG(evaCharacter, zeroG: true)
		try world.applyCharacterImpulse(evaCharacter, impulse: Vec3d(x: 135.0, y: 38.0, z: 22.0))
		self.evaShapeResizedOk = try world.setCharacterShape(evaCharacter, halfHeight: 0.42, radius: 0.28)
		_ = try world.setCharacterShape(evaCharacter, halfHeight: 0.55, radius: 0.30)

		self.evaCable = try world.createCable(
			origin: evaCenter,
			vertexCount: 12,
			startLocal: .zero,
			endLocal: Vec3f(x: 2.0, y: 0.4, z: 0.0),
			totalMass: 1.5,
			stretchCompliance: 1.0e-5,
			bendCompliance: 1.0e-3,
			tensionOnly: true
		)
		try world.pinSoftVertex(evaCable, vertex: 0, body: evaAnchorBody, localAnchor: .zero, compliance: 0.0)

		world.optimizeBroadphase()

		self.camera = FloatingOriginCamera(
			origin: anchor.translated(by: SIMD3<Double>(0.0, 0.0, 4.0)),
			yaw: 0.36,
			pitch: 0.32,
			distance: 34.0,
			nearZ: 0.2,
			farZ: 2_500.0
		)
		// Verify analytic Kepler rail freeze/thaw round-trip at setup (dt = 0.5 s).
		try performKeplerWarp(dt: 0.5)
		self.lastRayHit = try world.rayCast(
			origin: rayOrigin,
			direction: Vec3d(x: 1.0, y: 0.0, z: 0.0),
			maxDistance: 25.0
		)
	}

	public func step() throws {
		// Slowly drift eclipse occluder perpendicularly while keeping centerline shadowed.
		let occOffsetY = 0.85 * sin(simTime * 0.6)
		let nextOccPos = occluderBasePos.translated(by: SIMD3<Double>(0.0, occOffsetY, 0.0))
		try world.setBodyPose(eclipseOccluderBody, pose: WorldPose(position: nextOccPos, rotation: .identity), activate: true)

		// Constrain the zero-G EVA astronaut to the habitat anchor.
		try world.solveCharacterTether(
			evaCharacter,
			anchorBody: evaAnchorBody,
			localAnchor: .zero,
			maxLength: evaTetherMaxLength,
			compliance: 0.0,
			dt: preferredDt
		)

		// Keep the 0.85c cruiser inside the visible sector by reflecting velocity sign cleanly.
		if let cruiserPose = try? world.bodyPose(relativisticCruiserBody) {
			let relDelta: SIMD3<Double> = cruiserPose.position.relativeOffset(from: Self.interstellarAnchor)
			let relX = relDelta.x
			if relX > 36.0 && cruiserDirSign > 0.0 {
				cruiserDirSign = -1.0
				try world.setBodyVelocity(relativisticCruiserBody, linear: Vec3d(x: -cruiserSpeed, y: 0.0, z: 0.0), angular: .zero)
			} else if relX < -36.0 && cruiserDirSign < 0.0 {
				cruiserDirSign = 1.0
				try world.setBodyVelocity(relativisticCruiserBody, linear: Vec3d(x: cruiserSpeed, y: 0.0, z: 0.0), angular: .zero)
			}
		}

		try world.step(dt: preferredDt, substeps: preferredSubsteps)
		simTime += preferredDt
		stepCount += 1

		// Sample live orbital radius & trails.
		if let satPose = try? world.bodyPose(satelliteBody) {
			let r = simd_length(satPose.position.relativeOffset(from: planetCenter) as SIMD3<Double>)
			minSatRadius = min(minSatRadius, r)
			maxSatRadius = max(maxSatRadius, r)
			appendTrail(&satelliteTrail, point: satPose.position.relativeOffset(from: Self.interstellarAnchor))
		}
		if let cycPose = try? world.bodyPose(cyclotronBody) {
			appendTrail(&cyclotronTrail, point: cycPose.position.relativeOffset(from: Self.interstellarAnchor))
		}
		if let cruPose = try? world.bodyPose(relativisticCruiserBody) {
			appendTrail(&cruiserTrail, point: cruPose.position.relativeOffset(from: Self.interstellarAnchor))
		}
		if let evaState = try? world.characterState(evaCharacter) {
			let dist = simd_length(evaState.position.relativeOffset(from: evaCenter) as SIMD3<Double>)
			maxEvaDistance = max(maxEvaDistance, dist)
		}

		self.lastRayHit = try? world.rayCast(
			origin: rayOrigin,
			direction: Vec3d(x: 1.0, y: 0.0, z: 0.0),
			maxDistance: 25.0
		)
	}

	public func triggerPrimaryAction() throws {
		try performKeplerWarp(dt: 2.0)
		try world.applyCharacterImpulse(evaCharacter, impulse: Vec3d(x: 110.0, y: 65.0, z: -70.0))
	}

	private func performKeplerWarp(dt: Double) throws {
		let beforePose = try world.bodyPose(satelliteBody)
		let rBefore = simd_length(beforePose.position.relativeOffset(from: planetCenter) as SIMD3<Double>)
		let frozen = try world.freezeToOrbitalRails(satelliteBody, primaryPos: planetCenter, primaryVel: .zero)
		try world.thawFromOrbitalRails(
			satelliteBody,
			state: frozen,
			dt: dt,
			muGM: planetMuGM,
			primaryPosEnd: planetCenter,
			primaryVelEnd: .zero
		)
		let afterPose = try world.bodyPose(satelliteBody)
		let rAfter = simd_length(afterPose.position.relativeOffset(from: planetCenter) as SIMD3<Double>)
		lastRailWarpRadiusDelta = abs(rAfter - rBefore)
	}

	private func appendTrail(_ trail: inout [SIMD3<Float>], point: SIMD3<Float>, maxPoints: Int = 96) {
		trail.append(point)
		if trail.count > maxPoints {
			trail.removeFirst(trail.count - maxPoints)
		}
	}

	public func makeFrameDescriptor() -> Metal4FrameDescriptor {
		var polylines: [Metal4PolylineSubmission] = []
		var debugLines: [Metal4DebugLine] = []

		// 1D EVA cable rendered as polyline.
		if let cOrig = try? world.softOrigin(evaCable),
		   let cVerts = try? world.softVertices(evaCable),
		   cVerts.count >= 2 {
			polylines.append(Metal4PolylineSubmission(
				origin: cOrig,
				vertices: cVerts.map(\.simd),
				color: SIMD4<Float>(0.92, 0.96, 0.56, 1.0)
			))
		}

		// Orbit / cyclotron / cruiser motion trails anchored relative to interstellar origin.
		if satelliteTrail.count >= 2 {
			polylines.append(Metal4PolylineSubmission(
				origin: Self.interstellarAnchor,
				vertices: satelliteTrail,
				color: SIMD4<Float>(0.98, 0.86, 0.34, 0.92)
			))
		}
		if cyclotronTrail.count >= 2 {
			polylines.append(Metal4PolylineSubmission(
				origin: Self.interstellarAnchor,
				vertices: cyclotronTrail,
				color: SIMD4<Float>(0.28, 0.96, 0.68, 0.95)
			))
		}
		if cruiserTrail.count >= 2 {
			polylines.append(Metal4PolylineSubmission(
				origin: Self.interstellarAnchor,
				vertices: cruiserTrail,
				color: SIMD4<Float>(1.0, 0.42, 0.86, 0.92)
			))
		}

		// Interstellar laser raycast visualization.
		let rayStartRel: SIMD3<Float> = rayOrigin.relativeOffset(from: camera.origin)
		let rayEndRel: SIMD3<Float>
		if let hit = lastRayHit, hit.hit {
			rayEndRel = hit.point.relativeOffset(from: camera.origin)
		} else {
			rayEndRel = rayStartRel + SIMD3<Float>(12.0, 0.0, 0.0)
		}
		debugLines.append(Metal4DebugLine(start: rayStartRel, end: rayEndRel, color: SIMD4<Float>(0.25, 0.95, 1.0, 1.0)))

		// EVA character tether line.
		if let evaState = try? world.characterState(evaCharacter) {
			let aRel: SIMD3<Float> = evaCenter.relativeOffset(from: camera.origin)
			let eRel: SIMD3<Float> = evaState.position.relativeOffset(from: camera.origin)
			debugLines.append(Metal4DebugLine(start: aRel, end: eRel, color: SIMD4<Float>(1.0, 0.88, 0.32, 0.95)))
		}

		// Eclipse shadow ray visualization & thermal conduction bridge line.
		if let occPose = try? world.bodyPose(eclipseOccluderBody) {
			let oRel: SIMD3<Float> = occPose.position.relativeOffset(from: camera.origin)
			let tRel: SIMD3<Float> = eclipseTestPoint.relativeOffset(from: camera.origin)
			let eclipsed = world.isInEclipse(at: eclipseTestPoint)
			let shadeColor = eclipsed ? SIMD4<Float>(0.55, 0.35, 0.95, 0.9) : SIMD4<Float>(1.0, 0.92, 0.35, 0.9)
			debugLines.append(Metal4DebugLine(start: oRel, end: tRel, color: shadeColor))
		}
		if let hPose = try? world.bodyPose(thermalHotBody), let cPose = try? world.bodyPose(thermalColdBody) {
			debugLines.append(Metal4DebugLine(
				start: hPose.position.relativeOffset(from: camera.origin),
				end: cPose.position.relativeOffset(from: camera.origin),
				color: SIMD4<Float>(1.0, 0.45, 0.25, 0.95)
			))
		}

		// Magnetic B-field guide vectors at EM station.
		let emRel: SIMD3<Float> = emCenter.relativeOffset(from: camera.origin)
		for ox in [-3.5, 0.0, 3.5] as [Float] {
			for oz in [-3.5, 3.5] as [Float] {
				let base = emRel + SIMD3<Float>(ox, -4.5, oz)
				debugLines.append(Metal4DebugLine(start: base, end: base + SIMD3<Float>(0, 8.5, 0), color: SIMD4<Float>(0.24, 0.56, 0.96, 0.35)))
			}
		}

		return Metal4FrameDescriptor(
			camera: camera,
			clearColor: SIMD4<Double>(0.02, 0.03, 0.07, 1.0),
			polylines: polylines,
			debugLines: debugLines,
			timeSeconds: Float(simTime)
		)
	}

	public func liveMetrics() -> [ExemplarMetric] {
		let rayDist = lastRayHit?.distance ?? 0.0
		let tau = (try? world.bodyProperTime(relativisticCruiserBody)) ?? 0.0
		let ratio = simTime > 1.0e-5 ? (tau / simTime) : 1.0
		let cycSpeed = (try? simd_length(world.bodyVelocity(cyclotronBody).linear.simd)) ?? 0.0
		let sailVx = (try? world.bodyVelocity(solarSailBody).linear.x) ?? 0.0
		let hotT = world.thermalTemperature(thermalHotBody)
		let coldT = world.thermalTemperature(thermalColdBody)
		return [
			ExemplarMetric("Origin Cell X", "\(Self.interstellarAnchor.cellX)"),
			ExemplarMetric("Raycast @ 10^15 m", "\(boilFormat(rayDist, decimals: 3)) m"),
			ExemplarMetric("Kepler Warp |dr|", "\(boilFormat(lastRailWarpRadiusDelta, decimals: 4)) m"),
			ExemplarMetric("Proper Time τ/t", boilFormat(ratio, decimals: 3)),
			ExemplarMetric("Cyclotron |v|", "\(boilFormat(cycSpeed, decimals: 3)) m/s"),
			ExemplarMetric("Solar Sail Vx", "\(boilFormat(sailVx, decimals: 3)) m/s"),
			ExemplarMetric("Thermal H / C", "\(boilFormat(hotT, decimals: 1)) / \(boilFormat(coldT, decimals: 1)) K"),
			ExemplarMetric("Eclipse Test", world.isInEclipse(at: eclipseTestPoint) ? "IN SHADOW" : "SUNLIT"),
		]
	}

	public func verifyInvariants() -> ExemplarVerificationResult {
		let rayHit = (try? world.rayCast(origin: rayOrigin, direction: Vec3d(x: 1, y: 0, z: 0), maxDistance: 25.0)) ?? lastRayHit
		let rayOk = (rayHit?.hit == true) && (rayHit?.body == targetProbeBody) && abs((rayHit?.distance ?? 999.0) - expectedRayDistance) < 0.05

		let orbitOk = minSatRadius > 3.0 && maxSatRadius < 10.0
		let warpOk = lastRailWarpRadiusDelta < 0.05

		let tau = (try? world.bodyProperTime(relativisticCruiserBody)) ?? simTime
		let relOk = simTime > 0.0 && tau > 0.35 * simTime && tau < 0.80 * simTime

		let cycSpeed = (try? simd_length(world.bodyVelocity(cyclotronBody).linear.simd)) ?? 0.0
		let cycErr = abs(cycSpeed - cyclotronInitialSpeed) / cyclotronInitialSpeed
		let cycOk = cycErr < 0.02

		let eclipseOk = world.isInEclipse(at: eclipseTestPoint)
		let sailVx = (try? world.bodyVelocity(solarSailBody).linear.x) ?? 0.0
		let sailOk = sailVx > 0.02

		let hotT = world.thermalTemperature(thermalHotBody)
		let coldT = world.thermalTemperature(thermalColdBody)
		let energyNow = 1_000.0 * hotT + 2_000.0 * coldT
		let thermalOk = coldT > initialThermalColdTemp + 0.5 && hotT < initialThermalHotTemp - 0.5 &&
			abs(energyNow - initialThermalEnergyJ) / initialThermalEnergyJ < 1.0e-3

		let evaState = try? world.characterState(evaCharacter)
		let evaDist = evaState.map { simd_length($0.position.relativeOffset(from: evaCenter) as SIMD3<Double>) } ?? 999.0
		let evaOk = evaDist <= Double(evaTetherMaxLength) + 0.5 && maxEvaDistance <= Double(evaTetherMaxLength) + 0.5 && evaShapeResizedOk

		let passed = rayOk && orbitOk && warpOk && relOk && cycOk && eclipseOk && sailOk && thermalOk && evaOk
		var failures: [String] = []
		if !rayOk { failures.append("rayDist=\(rayHit?.distance ?? -1)") }
		if !orbitOk { failures.append("orbitRange=[\(minSatRadius),\(maxSatRadius)]") }
		if !warpOk { failures.append("warpDr=\(lastRailWarpRadiusDelta)") }
		if !relOk { failures.append("tau=\(tau)/t=\(simTime)") }
		if !cycOk { failures.append("cycErr=\(cycErr)") }
		if !eclipseOk { failures.append("notEclipsed") }
		if !sailOk { failures.append("sailVx=\(sailVx)") }
		if !thermalOk { failures.append("thermal(hot=\(hotT),cold=\(coldT))") }
		if !evaOk { failures.append("evaDist=\(evaDist),resize=\(evaShapeResizedOk)") }

		let summary = passed
			? "All space/field invariants verified at 10^15 m (ray \(boilFormat(rayHit?.distance ?? 0, decimals: 3)) m, τ/t \(boilFormat(tau / max(simTime, 1e-6), decimals: 3)))"
			: "Space/fields check failed: \(failures.joined(separator: ", "))"

		return ExemplarVerificationResult(passed: passed, summary: summary, metrics: liveMetrics())
	}
}

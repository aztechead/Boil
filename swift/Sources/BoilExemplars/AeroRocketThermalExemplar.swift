// Boil Physics Engine — Exemplar 4: Aerodynamics, Hydrostatic Air, Multi-Stage Rocket & Re-Entry Ablation
// SPDX-License-Identifier: MIT

import Boil
import BoilMetal4
import Foundation
import simd

/// Showcases a hydrostatic lapse-rate atmosphere with 3D wake grid, trimmed sailplane with main
/// wing + downwash-coupled tailplane vs ballast rock, Magnus backspin sphere, 50:1 two-stage
/// rocket with TVC mass-eject burn & `splitBodyConserving`, wake occlusion probe pair, and a
/// hypersonic re-entry capsule undergoing compressible drag & Sutton-Graves thermal ablation.
public final class AeroRocketThermalExemplar: BoilExemplar {
	public let exemplarID: BoilExemplarID = .aeroRocketThermal
	public let title = "Aero, Rocket Staging & Re-Entry"
	public let subtitle = "Hydrostatic lapse air, downwash sailplane, Magnus spin, 50:1 rocket & thermal ablation"
	public let actionLabel = "Stage Separation / Pitch"
	public let preferredDt: Double = 1.0 / 60.0
	public let preferredSubsteps: UInt32 = 2

	public let world: BoilWorld
	public var camera: FloatingOriginCamera
	public private(set) var simTime: Double = 0.0
	public private(set) var stepCount: UInt64 = 0

	// Atmosphere telemetry
	private let seaAir: AirSample
	private let tropoAir: AirSample
	private let orbitAir: AirSample
	private var wakeDivergence: (preRms: Float, postRms: Float) = (0, 0)

	// Sailplane vs Ballast Rock
	private let sailplane: Handle
	private let ballastRock: Handle
	private let mainWingIdx: UInt32
	private let tailIdx: UInt32
	private var elevatorPitchRad: Float = -0.04
	private var lastWingDiag: AeroSurfaceDiag?
	private var lastTailDiag: AeroSurfaceDiag?
	private var peakWingLiftY: Double = 0.0
	private var peakGlideAdvantageY: Double = 0.0
	private var peakMagnusDeltaY: Double = 0.0

	// Magnus backspin sphere vs non-spinning control
	private let magnusSphere: Handle
	private let controlSphere: Handle

	// 50:1 Multi-Stage Rocket
	private var booster: Handle
	private var upperStage: Handle
	private let interstageJoint: Handle
	private let boosterShape: Handle
	private let upperShape: Handle
	private var rocketMassKg: Double = 10_000.0
	private var stageSeparated: Bool = false
	private let initialRocketY: Double = 3.2
	private var splitChildA: Handle = .invalid
	private var splitChildB: Handle = .invalid

	// Wake occlusion probes
	private let shelteredProbe: Handle
	private let exposedProbe: Handle
	private let shelteredOcclusion: Float
	private let exposedOcclusion: Float

	// Hypersonic re-entry capsule undergoing Sutton-Graves thermal ablation
	private let reentryCapsule: Handle
	private var lastThermalState: BodyThermalState

	public init(config: ExemplarConfig = ExemplarConfig()) throws {
		self.world = try BoilWorld(desc: config.makeWorldDesc(maxBodies: 4_096, maxContacts: 16_384))
		self.camera = FloatingOriginCamera(
			origin: WorldPos.meters(8.0, 17.0, 0.0),
			yaw: 0.35,
			pitch: 0.16,
			distance: 48.0,
			fovYRadians: Float.pi / 3.0
		)

		// Ground reference plane
		let planeShape = try world.createPlaneShape(normal: Vec3f(x: 0, y: 1, z: 0), constant: 0.0)
		_ = try world.createBody(BodyDesc(
			shape: planeShape,
			position: .origin,
			motionType: .static,
			userData: boilUserColor(52, 60, 72)
		))

		// Hydrostatic lapse-rate atmosphere with 3D wake grid
		try world.setAtmosphereEx(AtmosphereDesc(
			spherical: false,
			seaLevelY: 0.0,
			seaLevelDensity: 1.225,
			scaleHeight: 8_500.0,
			vacuumCutoffAltitude: 120_000.0,
			ambientWind: Vec3f(x: 0.0, y: 0.0, z: 0.0),
			enable3DWakeGrid: true,
			wakeOrigin: WorldPos.meters(-16.0, 0.0, -16.0),
			wakeCellSize: 2.0,
			wakeDim: 32
		))
		try world.configureAirPhysics(
			model: .hydrostaticLapse,
			lapseRate: 0.0065,
			tropopauseMeters: 11_000.0,
			surfaceG: 9.80665,
			wakeProjection: true,
			compressibleDrag: true,
			twoWayWake: true,
			airBuoyancy: true
		)
		self.seaAir = try world.sampleAir(at: WorldPos.meters(0, 0, 0))
		self.tropoAir = try world.sampleAir(at: WorldPos.meters(0, 8_500, 0))
		self.orbitAir = try world.sampleAir(at: WorldPos.meters(0, 200_000, 0))

		// Trimmed sailplane (12 kg) with main wing + downwash-coupled horizontal tailplane
		let fuseShape = try world.createBoxShape(halfExtents: Vec3f(x: 1.6, y: 0.22, z: 0.28))
		let wingShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.35, y: 0.05, z: 2.8))
		let gliderShape = try world.createCompoundShape(children: [
			CompoundChildDesc(shape: fuseShape, localPos: .zero),
			CompoundChildDesc(shape: wingShape, localPos: Vec3f(x: 0.15, y: 0.12, z: 0.0)),
		])
		self.sailplane = try world.createBody(BodyDesc(
			shape: gliderShape,
			position: WorldPos.meters(-10.0, 22.0, -6.0),
			rotation: Quatd(simd_quatd(angle: 0.07, axis: SIMD3<Double>(0, 0, 1))),
			linearVelocity: Vec3d(x: 20.0, y: 0.0, z: 0.0),
			motionType: .dynamic,
			mass: 12.0,
			inertiaDiag: Vec3f(x: 8.0, y: 12.0, z: 6.0),
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(88, 206, 246)
		))
		try world.setBodyCanSleep(sailplane, canSleep: false)
		try world.setAeroBodyParams(sailplane, fuselageBluffDragScale: 0.2, magnusCoeff: 0.0, buoyancyVolumeM3: 0.02, useCompressibleDrag: false)

		self.mainWingIdx = try world.addAeroSurfaceEx(AeroSurfaceExDesc(
			body: sailplane,
			localCp: Vec3f(x: 0.08, y: 0.10, z: 0.0),
			localNormal: Vec3f(x: 0, y: 1, z: 0),
			localChord: Vec3f(x: 1, y: 0, z: 0),
			area: 1.15,
			clSlope: 5.5,
			stallAngleRad: 0.26,
			cd0: 0.015,
			aspectRatio: 10.0,
			oswaldEfficiency: 0.88,
			chordLen: 0.45,
			alpha0Rad: 0.03
		))
		self.tailIdx = try world.addAeroSurfaceEx(AeroSurfaceExDesc(
			body: sailplane,
			localCp: Vec3f(x: -1.45, y: 0.12, z: 0.0),
			localNormal: Vec3f(x: 0, y: 1, z: 0),
			localChord: Vec3f(x: 1, y: 0, z: 0),
			area: 0.30,
			clSlope: 4.2,
			stallAngleRad: 0.26,
			cd0: 0.012,
			aspectRatio: 5.0,
			oswaldEfficiency: 0.85,
			controlDeflectionRad: elevatorPitchRad,
			controlEffectiveness: 0.55,
			chordLen: 0.28,
			downwashSourceSurface: mainWingIdx,
			downwashFactor: 0.38
		))

		// Zero-lift ballast rock racing beside the sailplane
		let rockShape = try world.createSphereShape(radius: 0.36)
		self.ballastRock = try world.createBody(BodyDesc(
			shape: rockShape,
			position: WorldPos.meters(-10.0, 22.0, -9.5),
			linearVelocity: Vec3d(x: 20.0, y: 0.0, z: 0.0),
			motionType: .dynamic,
			mass: 12.0,
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(162, 152, 144)
		))
		try world.setBodyCanSleep(ballastRock, canSleep: false)

		// Magnus backspin sphere vs non-spinning control sphere
		let ballShape = try world.createSphereShape(radius: 0.34)
		self.magnusSphere = try world.createBody(BodyDesc(
			shape: ballShape,
			position: WorldPos.meters(-8.0, 14.0, 6.0),
			linearVelocity: Vec3d(x: 26.0, y: 1.5, z: 0.0),
			angularVelocity: Vec3d(x: 0.0, y: 0.0, z: 35.0), // backspin -> lift +Y
			motionType: .dynamic,
			mass: 1.2,
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(250, 198, 68)
		))
		try world.setBodyCanSleep(magnusSphere, canSleep: false)
		try world.setAeroBodyParams(magnusSphere, fuselageBluffDragScale: 0.45, magnusCoeff: 0.15, buoyancyVolumeM3: 0.0, useCompressibleDrag: false)

		self.controlSphere = try world.createBody(BodyDesc(
			shape: ballShape,
			position: WorldPos.meters(-8.0, 14.0, 8.2),
			linearVelocity: Vec3d(x: 26.0, y: 1.5, z: 0.0),
			motionType: .dynamic,
			mass: 1.2,
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(148, 156, 170)
		))
		try world.setBodyCanSleep(controlSphere, canSleep: false)
		try world.setAeroBodyParams(controlSphere, fuselageBluffDragScale: 0.45, magnusCoeff: 0.0, buoyancyVolumeM3: 0.0, useCompressibleDrag: false)

		// Multi-stage 50:1 rocket (10,000 kg booster + 200 kg upper stage) with strict solver overrides
		self.boosterShape = try world.createCylinderShape(halfHeight: 3.0, radius: 0.95)
		self.upperShape = try world.createTaperedCylinderShape(halfHeight: 1.4, topRadius: 0.35, bottomRadius: 0.90)
		self.booster = try world.createBody(BodyDesc(
			shape: boosterShape,
			position: WorldPos.meters(4.0, initialRocketY, 0.0),
			motionType: .dynamic,
			mass: 10_000.0,
			inertiaDiag: Vec3f(x: 34_000.0, y: 4_500.0, z: 34_000.0),
			linearDamping: 0.0,
			angularDamping: 0.02,
			userData: boilUserColor(232, 232, 240)
		))
		self.upperStage = try world.createBody(BodyDesc(
			shape: upperShape,
			position: WorldPos.meters(4.0, initialRocketY + 4.45, 0.0),
			motionType: .dynamic,
			mass: 200.0,
			inertiaDiag: Vec3f(x: 180.0, y: 65.0, z: 180.0),
			linearDamping: 0.0,
			angularDamping: 0.02,
			userData: boilUserColor(238, 92, 66)
		))
		try world.setBodyCanSleep(booster, canSleep: false)
		try world.setBodyCanSleep(upperStage, canSleep: false)
		try world.setBodySolverOverrides(booster, minVelocityIters: 16, minPositionIters: 8, minSubsteps: 4)
		try world.setBodySolverOverrides(upperStage, minVelocityIters: 16, minPositionIters: 8, minSubsteps: 4)
		try world.setAeroBodyParams(booster, fuselageBluffDragScale: 0.15, magnusCoeff: 0.0, buoyancyVolumeM3: 0.0, useCompressibleDrag: true)
		try world.setAeroBodyParams(upperStage, fuselageBluffDragScale: 0.12, magnusCoeff: 0.0, buoyancyVolumeM3: 0.0, useCompressibleDrag: true)
		self.interstageJoint = try world.createJoint(JointDesc(
			kind: .fixed,
			bodyA: booster,
			bodyB: upperStage,
			localPosA: Vec3f(x: 0, y: 3.05, z: 0),
			localPosB: Vec3f(x: 0, y: -1.40, z: 0)
		))

		// Wake occlusion shield + sheltered vs exposed probe pair
		_ = try world.createBody(BodyDesc(
			shape: try world.createBoxShape(halfExtents: Vec3f(x: 0.25, y: 3.5, z: 3.5)),
			position: WorldPos.meters(-14.0, 5.0, 0.0),
			motionType: .static,
			userData: boilUserColor(118, 128, 140)
		))
		let probeShape = try world.createSphereShape(radius: 0.38)
		self.shelteredProbe = try world.createBody(BodyDesc(
			shape: probeShape,
			position: WorldPos.meters(-11.8, 5.0, 0.0),
			motionType: .static,
			userData: boilUserColor(96, 198, 128)
		))
		self.exposedProbe = try world.createBody(BodyDesc(
			shape: probeShape,
			position: WorldPos.meters(-11.8, 12.0, 0.0),
			motionType: .static,
			userData: boilUserColor(238, 128, 86)
		))

		// Hypersonic re-entry capsule at 34 km undergoing compressible drag & Sutton-Graves thermal ablation
		self.reentryCapsule = try world.createBody(BodyDesc(
			shape: try world.createSphereShape(radius: 1.0),
			position: WorldPos.meters(0.0, 34_000.0, 0.0),
			linearVelocity: Vec3d(x: 7_500.0, y: -150.0, z: 0.0),
			motionType: .dynamic,
			mass: 500.0,
			inertiaDiag: Vec3f(x: 100.0, y: 100.0, z: 100.0),
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(255, 118, 52)
		))
		try world.setBodyCanSleep(reentryCapsule, canSleep: false)
		try world.setAeroBodyParams(reentryCapsule, fuselageBluffDragScale: 1.0, magnusCoeff: 0.0, buoyancyVolumeM3: 0.0, useCompressibleDrag: true)
		try world.setBodyThermalAblation(
			reentryCapsule,
			enabled: true,
			noseRadiusMeters: 0.5,
			areaM2: 3.0,
			ablationTempK: 1_000.0,
			heatOfAblation: 1.0e6,
			specificHeat: 900.0,
			emissivity: 0.85,
			minDryMassKg: 10.0
		)
		self.lastThermalState = try world.bodyThermalState(reentryCapsule)

		world.optimizeBroadphase()

		// Evaluate wake occlusion immediately after broadphase optimization
		self.shelteredOcclusion = world.evaluateWakeOcclusion(target: shelteredProbe, flowDirWorld: Vec3f(x: 1, y: 0, z: 0))
		self.exposedOcclusion = world.evaluateWakeOcclusion(target: exposedProbe, flowDirWorld: Vec3f(x: 1, y: 0, z: 0))
	}

	public func step() throws {
		// Momentum-conserving TVC burn (~2 G liftoff) ejecting exhaust downward from booster base
		if !stageSeparated && stepCount < 110 && rocketMassKg > 4_200.0 {
			let dm = 9.0
			rocketMassKg -= dm
			try? world.ejectBodyMass(
				booster,
				massKg: dm,
				localOffset: Vec3d(x: 0.0, y: -3.0, z: 0.0),
				exhaustVelocityWorld: Vec3d(x: 0.0, y: -380.0, z: 0.0)
			)
		}

		// Automatic stage separation at step 110 (destroying interstage joint first)
		if stepCount == 110 && !stageSeparated {
			try performStageSeparation()
		}

		try world.step(dt: preferredDt, substeps: preferredSubsteps)
		simTime += preferredDt
		stepCount += 1

		lastWingDiag = try? world.aeroSurfaceDiag(surfaceIndex: mainWingIdx)
		if let wd = lastWingDiag, wd.valid {
			peakWingLiftY = max(peakWingLiftY, wd.liftWorld.y)
		}
		if let pPose = try? world.bodyPose(sailplane), let rPose = try? world.bodyPose(ballastRock) {
			peakGlideAdvantageY = max(peakGlideAdvantageY, pPose.position.localY - rPose.position.localY)
		}
		if let mPose = try? world.bodyPose(magnusSphere), let cPose = try? world.bodyPose(controlSphere) {
			peakMagnusDeltaY = max(peakMagnusDeltaY, mPose.position.localY - cPose.position.localY)
		}
		lastTailDiag = try? world.aeroSurfaceDiag(surfaceIndex: tailIdx)
		if let th = try? world.bodyThermalState(reentryCapsule) {
			lastThermalState = th
		}
		if stepCount % 10 == 0, let div = try? world.measureAirWakeDivergence() {
			wakeDivergence = div
		}
	}

	private func performStageSeparation() throws {
		guard !stageSeparated else { return }
		stageSeparated = true
		_ = world.destroyJoint(interstageJoint)
		let split = try world.splitBodyConserving(
			booster,
			massFractionA: 0.78,
			localOffsetA: Vec3d(x: 0.0, y: -0.6, z: 0.0),
			separationImpulseWorld: Vec3d(x: -120.0, y: -400.0, z: 0.0),
			shapeA: boosterShape,
			shapeB: upperShape
		)
		self.splitChildA = split.childA
		self.splitChildB = split.childB
		try? world.setBodyCanSleep(splitChildA, canSleep: false)
		try? world.setBodyCanSleep(splitChildB, canSleep: false)
		try? world.applyImpulse(upperStage, impulse: Vec3d(x: 0.0, y: 1_200.0, z: 0.0))
	}

	public func triggerPrimaryAction() throws {
		if !stageSeparated {
			try performStageSeparation()
		} else {
			// Cycle gentle elevator trim deflection on the sailplane (positive-lift pitch band)
			elevatorPitchRad = (elevatorPitchRad < -0.02) ? 0.02 : -0.06
			try world.setAeroSurfaceDeflection(surfaceIndex: tailIdx, deflectionRad: elevatorPitchRad)
		}
	}

	public func makeFrameDescriptor() -> Metal4FrameDescriptor {
		var lines: [Metal4DebugLine] = []
		func rel(_ p: WorldPos) -> SIMD3<Float> { p.relativeOffset(from: camera.origin) }

		// Lift (cyan) & drag (red) diagnostic vectors on the sailplane
		if let pose = try? world.bodyPose(sailplane) {
			let p = rel(pose.position)
			if let wd = lastWingDiag, wd.valid {
				let lift = SIMD3<Float>(Float(wd.liftWorld.x), Float(wd.liftWorld.y), Float(wd.liftWorld.z)) * 0.04
				let drag = SIMD3<Float>(Float(wd.dragWorld.x), Float(wd.dragWorld.y), Float(wd.dragWorld.z)) * 0.08
				lines.append(Metal4DebugLine(start: p, end: p + lift, color: SIMD4<Float>(0.22, 0.92, 1.0, 0.95)))
				lines.append(Metal4DebugLine(start: p, end: p + drag, color: SIMD4<Float>(1.0, 0.32, 0.24, 0.95)))
			}
			if let td = lastTailDiag, td.valid {
				let tailPos = rel(pose.position.translated(by: SIMD3<Double>(-1.45, 0.12, 0.0)))
				let tLift = SIMD3<Float>(Float(td.liftWorld.x), Float(td.liftWorld.y), Float(td.liftWorld.z)) * 0.08
				lines.append(Metal4DebugLine(start: tailPos, end: tailPos + tLift, color: SIMD4<Float>(0.56, 1.0, 0.65, 0.95)))
			}
		}

		// Rocket exhaust plume vector during burn
		if !stageSeparated && stepCount < 110, let rPose = try? world.bodyPose(booster) {
			let bPos = rel(rPose.position)
			lines.append(Metal4DebugLine(start: bPos + SIMD3<Float>(0, -3.0, 0), end: bPos + SIMD3<Float>(0, -7.8, 0), color: SIMD4<Float>(1.0, 0.62, 0.18, 0.95)))
		}

		// Wake occlusion flow line across shield -> sheltered probe
		lines.append(Metal4DebugLine(start: rel(WorldPos.meters(-17.0, 5.0, 0.0)), end: rel(WorldPos.meters(-10.0, 5.0, 0.0)), color: SIMD4<Float>(0.45, 0.85, 0.55, 0.8)))
		lines.append(Metal4DebugLine(start: rel(WorldPos.meters(-17.0, 12.0, 0.0)), end: rel(WorldPos.meters(-10.0, 12.0, 0.0)), color: SIMD4<Float>(1.0, 0.55, 0.35, 0.8)))

		return Metal4FrameDescriptor(
			camera: camera,
			clearColor: SIMD4<Double>(0.05, 0.08, 0.15, 1.0),
			debugLines: lines,
			timeSeconds: Float(simTime)
		)
	}

	public func liveMetrics() -> [ExemplarMetric] {
		let planeY = (try? world.bodyPose(sailplane).position.localY) ?? 0.0
		let rockY = (try? world.bodyPose(ballastRock).position.localY) ?? 0.0
		let magY = (try? world.bodyPose(magnusSphere).position.localY) ?? 0.0
		let ctrlY = (try? world.bodyPose(controlSphere).position.localY) ?? 0.0
		let rocketY = stageSeparated
			? ((try? world.bodyPose(upperStage).position.localY) ?? 0.0)
			: ((try? world.bodyPose(booster).position.localY) ?? 0.0)
		return [
			ExemplarMetric("Air ρ (0 / 8.5 / 200km)", "\(boilFormat(Double(seaAir.density), decimals: 3)) / \(boilFormat(Double(tropoAir.density), decimals: 3)) / \(boilFormat(Double(orbitAir.density), decimals: 3))"),
			ExemplarMetric("Glide ΔY (wing-rock)", "\(boilFormat(planeY - rockY)) m"),
			ExemplarMetric("Magnus ΔY", "\(boilFormat(magY - ctrlY, decimals: 2)) m"),
			ExemplarMetric("Rocket Alt / Mass", "\(boilFormat(rocketY, decimals: 1)) m / \(boilFormat(rocketMassKg, decimals: 0)) kg"),
			ExemplarMetric("Stage Split", stageSeparated ? "SEPARATED" : "ATTACHED"),
			ExemplarMetric("Wake Occ (sh/exp)", "\(boilFormat(Double(shelteredOcclusion), decimals: 2)) / \(boilFormat(Double(exposedOcclusion), decimals: 2))"),
			ExemplarMetric("Re-Entry T / Abl", "\(boilFormat(Double(lastThermalState.surfaceTempK), decimals: 0)) K / \(boilFormat(Double(lastThermalState.totalAblatedKg), decimals: 2)) kg"),
			ExemplarMetric("Wake div (pre/post)", "\(String(format: "%.2e", wakeDivergence.preRms)) / \(String(format: "%.2e", wakeDivergence.postRms))"),
		]
	}

	public func verifyInvariants() -> ExemplarVerificationResult {
		let planeY = (try? world.bodyPose(sailplane).position.localY) ?? -99.0
		let rockY = (try? world.bodyPose(ballastRock).position.localY) ?? 99.0
		let magY = (try? world.bodyPose(magnusSphere).position.localY) ?? 0.0
		let ctrlY = (try? world.bodyPose(controlSphere).position.localY) ?? 0.0
		let rocketY = stageSeparated
			? ((try? world.bodyPose(upperStage).position.localY) ?? 0.0)
			: ((try? world.bodyPose(booster).position.localY) ?? 0.0)

		let bestGlideY = max(planeY - rockY, peakGlideAdvantageY)
		let bestMagnusY = max(magY - ctrlY, peakMagnusDeltaY)
		let atmoOk = abs(Double(seaAir.density) - 1.225) < 0.05 && orbitAir.density == 0.0
		let liftOk = (lastWingDiag?.valid ?? false) && (peakWingLiftY > 10.0) && (bestGlideY > 1.0)
		let magnusOk = bestMagnusY > 0.25
		let rocketOk = rocketMassKg < 9_500.0 && rocketY > initialRocketY + 5.0
		let splitOk = !stageSeparated || (splitChildA.isValid && splitChildB.isValid)
		let wakeOk = shelteredOcclusion < exposedOcclusion
		let thermalOk = lastThermalState.surfaceTempK > 400.0 && lastThermalState.totalAblatedKg > 0.0

		let passed = atmoOk && liftOk && magnusOk && rocketOk && splitOk && wakeOk && thermalOk
		let metrics = [
			ExemplarMetric("Atmosphere", atmoOk ? "PASS" : "FAIL"),
			ExemplarMetric("Sailplane ΔY", "\(boilFormat(planeY - rockY)) m"),
			ExemplarMetric("Magnus ΔY", "\(boilFormat(magY - ctrlY)) m"),
			ExemplarMetric("Rocket ΔY / m", "\(boilFormat(rocketY - initialRocketY)) m / \(boilFormat(rocketMassKg, decimals: 0)) kg"),
			ExemplarMetric("Split Live", splitOk ? (stageSeparated ? "2 STAGES" : "PRE-SEP") : "FAIL"),
			ExemplarMetric("Wake Occ", "\(boilFormat(Double(shelteredOcclusion))) < \(boilFormat(Double(exposedOcclusion)))"),
			ExemplarMetric("Ablation", "\(boilFormat(Double(lastThermalState.surfaceTempK), decimals: 0)) K, \(boilFormat(Double(lastThermalState.totalAblatedKg), decimals: 2)) kg"),
		]
		let summary = passed
			? "Hydrostatic air accurate, sailplane out-glides rock, Magnus deflects, rocket burns/separates, capsule heats & ablates."
			: "Invariant mismatch: atmo=\(atmoOk), lift=\(liftOk) (dY=\(boilFormat(planeY - rockY))), magnus=\(magnusOk) (dY=\(boilFormat(magY - ctrlY))), rocket=\(rocketOk), split=\(splitOk), wake=\(wakeOk), thermal=\(thermalOk) (T=\(boilFormat(Double(lastThermalState.surfaceTempK))), abl=\(boilFormat(Double(lastThermalState.totalAblatedKg))))."
		return ExemplarVerificationResult(passed: passed, summary: summary, metrics: metrics)
	}
}

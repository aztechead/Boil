// Boil Physics Engine — Exemplar 3: Ocean Hydrodynamics, Archimedes, Added Mass & Floating Cloth
// SPDX-License-Identifier: MIT

import Boil
import BoilC
import BoilMetal4
import Foundation
import simd

/// Showcases a Metal 4 3D/shallow water basin, exact polyhedral Archimedes submerged-volume
/// verification, buoyant wooden hull vs propelled motorboat vs sinking steel sphere, the
/// Lamb-Kirchhoff added-mass submerged drop race, and a buoyant horizontal XPBD cloth sheet.
public final class OceanHydrodynamicsExemplar: BoilExemplar {
	public let exemplarID: BoilExemplarID = .oceanHydrodynamics
	public let title = "Ocean Hydrodynamics & Buoyancy"
	public let subtitle = "Archimedes volume, Lamb-Kirchhoff added-mass race, motorboat wake & floating cloth"
	public let actionLabel = "Drop Splash Boulder"
	public let preferredDt: Double = 1.0 / 60.0
	public let preferredSubsteps: UInt32 = 1

	public let world: BoilWorld
	public var camera: FloatingOriginCamera
	public private(set) var simTime: Double = 0.0
	public private(set) var stepCount: UInt64 = 0

	private let water: Handle
	private let woodHull: Handle
	private let motorboat: Handle
	private let steelSphere: Handle
	private let addedMassSphere: Handle
	private let plainSphere: Handle
	private let floatingCloth: Handle
	private let clothVertexCount: Int = 12 * 12
	private let clothIndices: [UInt32]
	private var clothScratch: [BoilVec3f] = Array(repeating: BoilVec3f(), count: 12 * 12)
	private let boulderShape: Handle
	private var boulderCount: Int = 0

	private let initSubmergedReport: SubmergedVolumeReport
	private let analyticHalfBoxVol: Double = 4.0 // 2m x 2m x 2m cube half-submerged
	private let initRaceY: Double = -1.35
	private let seabedTopY: Double = -6.0
	private let using3DGpuWater: Bool

	private var latestCobReport: SubmergedVolumeReport?
	private var maxWaveAmplitude: Float = 0.0
	private var peakAddedMassTrail: Double = 0.0

	public init(config: ExemplarConfig = ExemplarConfig()) throws {
		self.world = try BoilWorld(desc: config.makeWorldDesc(maxBodies: 4_096, maxContacts: 16_384))
		self.camera = FloatingOriginCamera(
			origin: WorldPos.meters(0.0, 0.2, 0.0),
			yaw: 0.56,
			pitch: 0.38,
			distance: 28.0,
			fovYRadians: Float.pi / 3.1
		)

		// Solid seabed floor below the basin
		let seabedShape = try world.createBoxShape(halfExtents: Vec3f(x: 18.0, y: 0.25, z: 18.0))
		_ = try world.createBody(BodyDesc(
			shape: seabedShape,
			position: WorldPos.meters(0.0, -6.25, 0.0),
			motionType: .static,
			userData: boilUserColor(62, 68, 76)
		))

		// Water basin centered at (0, 0, 0) spanning X/Z in [-16, +16], surface at Y = 0, rest_depth = 8 m
		let allow3D = Metal4PowerCoordinator.allows3DGpuWater(for: config.powerProfile) && (config.metallibPath != nil)
		self.using3DGpuWater = allow3D
		self.water = try world.createWater(
			origin: .origin,
			cellSize: 0.5,
			dimX: 64,
			dimY: 32,
			dimZ: 64,
			surfaceY: 0.0,
			density: 1000.0,
			enable3DGPU: allow3D
		)
		try world.setWaterAutoAddedMass(water, enabled: true)

		// Exact Archimedes half-submerged 2m x 2m x 2m box query
		let cubeShape = try world.createBoxShape(halfExtents: Vec3f(x: 1.0, y: 1.0, z: 1.0), convexRadius: 0.0)
		self.initSubmergedReport = try world.shapeSubmergedVolume(
			cubeShape,
			pose: WorldPose(position: WorldPos.meters(0.0, 0.0, 0.0), rotation: .identity),
			surfacePoint: .origin,
			surfaceNormal: Vec3d(x: 0, y: 1, z: 0)
		)

		// Buoyant wooden hull box (density ~450 kg/m^3 -> volume 8 m^3, mass 3600 kg)
		self.woodHull = try world.createBody(BodyDesc(
			shape: cubeShape,
			position: WorldPos.meters(-4.5, 0.45, -1.5),
			rotation: Quatd(simd_quatd(angle: 0.14, axis: SIMD3<Double>(0, 0, 1))),
			motionType: .dynamic,
			mass: 3600.0,
			linearDamping: 0.05,
			angularDamping: 0.10,
			userData: boilUserColor(186, 128, 72)
		))
		try world.setBodyCanSleep(woodHull, canSleep: false)

		// Propelled motorboat hull carving bow waves across the basin
		let boatShape = try world.createBoxShape(halfExtents: Vec3f(x: 1.6, y: 0.52, z: 0.85))
		self.motorboat = try world.createBody(BodyDesc(
			shape: boatShape,
			position: WorldPos.meters(-9.5, 0.15, 3.8),
			linearVelocity: Vec3d(x: 3.0, y: 0.0, z: 0.0),
			motionType: .dynamic,
			mass: 950.0,
			linearDamping: 0.04,
			angularDamping: 0.12,
			userData: boilUserColor(238, 92, 68)
		))
		try world.setBodyCanSleep(motorboat, canSleep: false)

		// Sinking dense steel sphere (density ~7850 kg/m^3)
		let steelRadius: Float = 0.60
		let steelVol = (4.0 / 3.0) * Double.pi * pow(Double(steelRadius), 3.0)
		let steelShape = try world.createSphereShape(radius: steelRadius)
		self.steelSphere = try world.createBody(BodyDesc(
			shape: steelShape,
			position: WorldPos.meters(4.8, 1.4, -2.0),
			motionType: .dynamic,
			mass: Float(7850.0 * steelVol),
			linearDamping: 0.02,
			angularDamping: 0.05,
			userData: boilUserColor(102, 114, 130)
		))
		try world.setBodyCanSleep(steelSphere, canSleep: false)

		// Lamb-Kirchhoff added-mass drop race: identical dense submerged spheres (density 2000 kg/m^3, r = 0.5 m)
		let raceR: Float = 0.50
		let raceVol = (4.0 / 3.0) * Double.pi * pow(Double(raceR), 3.0)
		let raceMass = Float(2000.0 * raceVol)
		let raceShape = try world.createSphereShape(radius: raceR)

		self.addedMassSphere = try world.createBody(BodyDesc(
			shape: raceShape,
			position: WorldPos.meters(-2.2, initRaceY, -6.2),
			motionType: .dynamic,
			mass: raceMass,
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(64, 212, 232)
		))
		try world.setBodyCanSleep(addedMassSphere, canSleep: false)
		try world.setBodyAddedInertia(water, body: addedMassSphere, addedInertiaDiag: .zero, useAuto: true)

		self.plainSphere = try world.createBody(BodyDesc(
			shape: raceShape,
			position: WorldPos.meters(2.2, initRaceY, -6.2),
			motionType: .dynamic,
			mass: raceMass,
			linearDamping: 0.0,
			angularDamping: 0.0,
			userData: boilUserColor(246, 174, 72)
		))
		try world.setBodyCanSleep(plainSphere, canSleep: false)
		try world.setBodyAddedInertia(
			water,
			body: plainSphere,
			addedInertiaDiag: Vec3f(x: 1.0e-4, y: 1.0e-4, z: 1.0e-4),
			useAuto: false
		)

		// Floating buoyant horizontal XPBD cloth sheet
		self.floatingCloth = try world.createCloth(
			origin: WorldPos.meters(3.2, 0.35, 3.8),
			nx: 12,
			nz: 12,
			spacing: 0.42,
			totalMass: 8.0,
			pinTopCorners: false,
			horizontalXZ: true
		)
		try world.setSoftWaterBuoyancy(floatingCloth, volumePerKg: 0.0028, waterDrag: 1.2)
		try world.setSoftFloor(floatingCloth, enabled: true, floorY: -5.9)
		self.clothIndices = try world.softTriangleIndices(floatingCloth)

		self.boulderShape = try world.createSphereShape(radius: 0.82)
		world.optimizeBroadphase()
	}

	public func step() throws {
		// Gentle propulsion on the motorboat turning inside the basin so it carves continuous waves
		if let pose = try? world.bodyPose(motorboat) {
			let p = pose.position
			let thrustX: Double = p.localX > 7.5 ? -3600.0 : (p.localX < -7.5 ? 3600.0 : (cos(simTime * 0.45) >= 0 ? 2800.0 : -2800.0))
			let thrustZ: Double = p.localZ > 8.5 ? -2400.0 : (p.localZ < -2.0 ? 2400.0 : 400.0 * sin(simTime * 0.8))
			try? world.applyForce(motorboat, force: Vec3d(x: thrustX, y: 0.0, z: thrustZ))
		}

		try world.step(dt: preferredDt, substeps: preferredSubsteps)
		simTime += preferredDt
		stepCount += 1

		latestCobReport = try? world.bodySubmergedVolume(woodHull, surfacePoint: .origin, surfaceNormal: Vec3d(x: 0, y: 1, z: 0))

		// Track Lamb-Kirchhoff added-mass lag while both spheres are freely falling above the seabed
		if let amY = try? world.bodyPose(addedMassSphere).position.localY,
			let plainY = try? world.bodyPose(plainSphere).position.localY,
			plainY > seabedTopY + 0.75
		{
			peakAddedMassTrail = max(peakAddedMassTrail, amY - plainY)
		}

		if stepCount % 4 == 0, let surface = try? world.waterSurface(water) {
			var peak: Float = 0.0
			for eta in surface {
				if eta.isFinite { peak = max(peak, abs(eta)) }
			}
			maxWaveAmplitude = max(maxWaveAmplitude, peak)
		}
	}

	public func triggerPrimaryAction() throws {
		boulderCount += 1
		let x = -5.0 + Double((boulderCount * 3) % 11)
		let z = -3.0 + Double((boulderCount * 5) % 9)
		let boulder = try world.createBody(BodyDesc(
			shape: boulderShape,
			position: WorldPos.meters(x, 6.8, z),
			linearVelocity: Vec3d(x: 0, y: -4.0, z: 0),
			motionType: .dynamic,
			mass: 2600.0,
			userData: boilUserColor(156, 134, 118)
		))
		try world.setBodyCanSleep(boulder, canSleep: false)
	}

	public func makeFrameDescriptor() -> Metal4FrameDescriptor {
		var dynMeshes: [Metal4DynamicMeshSubmission] = []
		let cVerts = readClothVertices()
		if let cOrigin = try? world.softOrigin(floatingCloth), !cVerts.isEmpty, !clothIndices.isEmpty {
			dynMeshes.append(Metal4DynamicMeshSubmission(
				origin: cOrigin,
				vertices: cVerts,
				indices: clothIndices,
				baseColor: SIMD4<Float>(0.92, 0.42, 0.34, 1.0)
			))
		}

		var lines: [Metal4DebugLine] = []
		func rel(_ p: WorldPos) -> SIMD3<Float> { p.relativeOffset(from: camera.origin) }

		// Center-of-buoyancy & buoyant lift vectors on the wooden hull
		if let pose = try? world.bodyPose(woodHull), let cob = latestCobReport {
			let cobWorld = pose.position.translated(by: cob.centerOfBuoyancyRel.simd)
			let start = rel(cobWorld)
			let liftLen = Float(min(max(cob.submergedVolumeM3 * 0.45, 0.35), 2.5))
			lines.append(Metal4DebugLine(start: start, end: start + SIMD3<Float>(0, liftLen, 0), color: SIMD4<Float>(0.25, 0.98, 0.72, 0.95)))
		}

		// Velocity arrows on the added-mass race spheres
		for (h, col) in [
			(addedMassSphere, SIMD4<Float>(0.25, 0.85, 1.0, 0.95)),
			(plainSphere, SIMD4<Float>(1.0, 0.68, 0.25, 0.95)),
		] {
			if let pose = try? world.bodyPose(h), let vel = try? world.bodyVelocity(h) {
				let p = rel(pose.position)
				lines.append(Metal4DebugLine(start: p, end: p + SIMD3<Float>(Float(vel.linear.x), Float(vel.linear.y), Float(vel.linear.z)) * 0.45, color: col))
			}
		}

		return Metal4FrameDescriptor(
			camera: camera,
			clearColor: SIMD4<Double>(0.04, 0.08, 0.14, 1.0),
			waters: [Metal4WaterOverlay(waterHandle: water, tintColor: SIMD4<Float>(0.08, 0.44, 0.68, 0.74))],
			dynamicMeshes: dynMeshes,
			debugLines: lines,
			timeSeconds: Float(simTime)
		)
	}

	public func liveMetrics() -> [ExemplarMetric] {
		let woodY = (try? world.bodyPose(woodHull).position.localY) ?? 0.0
		let steelY = (try? world.bodyPose(steelSphere).position.localY) ?? 0.0
		let amY = (try? world.bodyPose(addedMassSphere).position.localY) ?? 0.0
		let plainY = (try? world.bodyPose(plainSphere).position.localY) ?? 0.0
		let subVol = latestCobReport?.submergedVolumeM3 ?? 0.0
		let wInfo = try? world.waterGridInfo(water)
		return [
			ExemplarMetric("3D GPU Water", (wInfo?.gpu3DReady ?? false) ? "ACTIVE" : (using3DGpuWater ? "REQUESTED" : "SHALLOW")),
			ExemplarMetric("Archimedes Vsub", "\(boilFormat(subVol, decimals: 2)) m³"),
			ExemplarMetric("Wood / Steel Y", "\(boilFormat(woodY)) / \(boilFormat(steelY)) m"),
			ExemplarMetric("Added-Mass ΔY", "\(boilFormat(amY - plainY, decimals: 3)) m (pk \(boilFormat(peakAddedMassTrail, decimals: 2)))"),
			ExemplarMetric("Peak Wave η", "\(boilFormat(Double(maxWaveAmplitude), decimals: 3)) m"),
			ExemplarMetric("Boulders Dropped", "\(boulderCount)"),
		]
	}

	/// Reads soft cloth vertex positions using a pre-sized buffer (avoids an extra FFI count-probe call and allocation).
	private func readClothVertices() -> [SIMD3<Float>] {
		var buf = clothScratch
		let written = (try? buf.withUnsafeMutableBufferPointer { ptr throws(BoilError) in
			try world.copySoftVertices(floatingCloth, into: ptr)
		}) ?? 0
		if written <= 0 { return [] }
		return buf.prefix(written).map { SIMD3<Float>($0.x, $0.y, $0.z) }
	}

	public func verifyInvariants() -> ExemplarVerificationResult {
		let volErr = abs(initSubmergedReport.submergedVolumeM3 - analyticHalfBoxVol) / analyticHalfBoxVol
		let woodY = (try? world.bodyPose(woodHull).position.localY) ?? -99.0
		let steelY = (try? world.bodyPose(steelSphere).position.localY) ?? 99.0
		let amY = (try? world.bodyPose(addedMassSphere).position.localY) ?? 0.0
		let plainY = (try? world.bodyPose(plainSphere).position.localY) ?? 0.0
		let amTrail = max(peakAddedMassTrail, amY - plainY)

		let gridInfo = try? world.waterGridInfo(water)
		let surface = (try? world.waterSurface(water)) ?? []
		let gridOk = (gridInfo != nil) && !surface.isEmpty && surface.allSatisfy(\.isFinite)

		let clothOriginY = (try? world.softOrigin(floatingCloth).localY) ?? -99.0
		let clothVerts = readClothVertices()
		var clothMeanY = -99.0
		var clothFinite = !clothVerts.isEmpty
		if !clothVerts.isEmpty {
			var sumY = 0.0
			for v in clothVerts {
				if !v.x.isFinite || !v.y.isFinite || !v.z.isFinite {
					clothFinite = false
					break
				}
				sumY += clothOriginY + Double(v.y)
			}
			clothMeanY = sumY / Double(clothVerts.count)
		}

		let archimedesOk = volErr < 0.02
		let floatSinkOk = woodY > -0.6 && woodY < 1.2 && steelY < -1.5 && steelY >= seabedTopY - 0.1
		let addedMassOk = amTrail > 0.05
		let clothOk = clothFinite && clothMeanY > -1.0 && clothMeanY < 1.5

		let passed = archimedesOk && floatSinkOk && addedMassOk && gridOk && clothOk
		let metrics = [
			ExemplarMetric("Archimedes Err", "\(boilFormat(volErr * 100.0, decimals: 2))%"),
			ExemplarMetric("Wood Y / Steel Y", "\(boilFormat(woodY)) / \(boilFormat(steelY)) m"),
			ExemplarMetric("AM Trail (am-plain)", "\(boilFormat(amTrail, decimals: 3)) m"),
			ExemplarMetric("Water Readback", gridOk ? "OK (\(surface.count))" : "FAIL"),
			ExemplarMetric("Cloth Mean Y", clothFinite ? "\(boilFormat(clothMeanY)) m" : "NAN"),
		]
		let summary = passed
			? "Archimedes volume exact, wood floats while steel sinks, added-mass sphere trails plain sphere, water & cloth healthy."
			: "Invariant mismatch: arch=\(archimedesOk) (err=\(boilFormat(volErr))), floatSink=\(floatSinkOk) (wood=\(boilFormat(woodY)), steel=\(boilFormat(steelY))), amTrail=\(boilFormat(amTrail)), grid=\(gridOk), cloth=\(clothOk) (y=\(boilFormat(clothMeanY)))."
		return ExemplarVerificationResult(passed: passed, summary: summary, metrics: metrics)
	}
}

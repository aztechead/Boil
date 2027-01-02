// Boil Physics Engine — Exemplar 8: Unified Apple Silicon 120 Hz Multi-Domain Showcase
// SPDX-License-Identifier: MIT

import Boil
import BoilMetal4
import Foundation
import simd

/// Compact 120 Hz multi-domain showcase uniting deformable coastal terrain (`32x32`),
/// shallow-water basin, 120 batch-spawned dynamic rigids, a 4WD headland vehicle, a patrolling
/// `CharacterVirtual`, a flying aerodynamic glider, and a pinned XPBD banner cloth within
/// Apple Silicon's `< 4.0 ms` unified-memory step budget.
public final class UnifiedAppleSiliconExemplar: BoilExemplar {
	public let exemplarID: BoilExemplarID = .unifiedAppleSilicon
	public let title: String = "Unified Apple Silicon (120 Hz)"
	public let subtitle: String = "32x32 Terrain • Water • 120 Rigids • 4WD • Character • Glider • Cloth • Power Profiles"
	public let actionLabel: String = "Orbital Impactor Burst"
	public let preferredDt: Double = 1.0 / 120.0
	public let preferredSubsteps: UInt32 = 1

	public let world: BoilWorld
	public var camera: FloatingOriginCamera
	public private(set) var simTime: Double = 0.0
	public private(set) var stepCount: UInt64 = 0

	// Handles
	public let coastalTerrain: Handle
	public let waterPool: Handle
	public let swarmBodies: [Handle]
	public let vehicleChassis: Handle
	public let vehicle: Handle
	public let patrolCharacter: Handle
	public let gliderBody: Handle
	public let bannerCloth: Handle
	private let bannerTriIndices: [UInt32]

	// Rolling step timing & Apple Silicon telemetry
	private var stepSamplesMs: [Double] = []
	private let maxStepSamples: Int = 120
	public private(set) var lastStepMs: Double = 0.0
	public private(set) var lastTelemetry: Telemetry?
	public private(set) var gpuInfo: GpuDeviceInfo?
	public private(set) var currentPowerProfile: PowerProfile
	public private(set) var currentGpuRenderActive: Bool
	private var gliderWrapCount: Int = 0
	private var impactCount: Int = 0

	private let terrainOrigin = WorldPos.meters(-16.0, 0.0, -16.0)
	private let bannerOrigin = WorldPos.meters(-11.2, 6.2, -3.5)

	public var avgMs: Double {
		guard !stepSamplesMs.isEmpty else { return 0.0 }
		return stepSamplesMs.reduce(0.0, +) / Double(stepSamplesMs.count)
	}

	public var p95Ms: Double {
		guard !stepSamplesMs.isEmpty else { return 0.0 }
		let sorted = stepSamplesMs.sorted()
		let idx = min(sorted.count - 1, Int(Double(sorted.count - 1) * 0.95))
		return sorted[idx]
	}

	public init(config: ExemplarConfig = ExemplarConfig()) throws {
		self.currentPowerProfile = config.powerProfile
		self.currentGpuRenderActive = config.gpuRenderActive

		let worldDesc = config.makeWorldDesc(maxBodies: 2_048, maxContacts: 16_384)
		self.world = try BoilWorld(desc: worldDesc)

		// Configure atmosphere for aerodynamic glider & banner wind flutter.
		try world.setAtmosphereEx(AtmosphereDesc(
			spherical: false,
			seaLevelY: 0.0,
			seaLevelDensity: 1.225,
			scaleHeight: 8_500.0,
			ambientWind: Vec3f(x: 1.4, y: 0.15, z: 0.35)
		))

		// 1. Deformable 32x32 coastal terrain (headland at -X, shallow basin at +X).
		let w: UInt32 = 32
		let h: UInt32 = 32
		var heights = [Float](repeating: 0.0, count: Int(w * h))
		for z in 0..<Int(h) {
			for x in 0..<Int(w) {
				let wx = Float(x) - 16.0
				let wz = Float(z) - 16.0
				let coast = -tanh(wx * 0.24) * 1.9
				let ridge = 0.35 * sin(wz * 0.28) * max(0.0, min(1.0, (-wx + 2.0) * 0.12))
				// Flat lane near x = -8.5 so the 4WD vehicle and character patrol cleanly.
				let laneFlatten = exp(-pow((wx + 8.5) * 0.35, 2.0))
				heights[z * Int(w) + x] = coast * (1.0 - 0.12 * laneFlatten) + ridge * (1.0 - laneFlatten)
			}
		}
		self.coastalTerrain = try world.createTerrain(
			origin: terrainOrigin,
			width: w, height: h,
			cellScale: Vec3f(x: 1.0, y: 1.0, z: 1.0),
			initialHeights: heights,
			deformable: true
		)

		// 2. Adjacent shallow-water pool filling the +X basin.
		self.waterPool = try world.createWater(
			origin: WorldPos.meters(7.5, 0.0, 0.0),
			cellSize: 1.0,
			dimX: 16, dimY: 6, dimZ: 28,
			surfaceY: -0.10,
			density: 1_000.0,
			enable3DGPU: config.enableMetalGPU
		)

		// 3. Batch-spawned 120 dynamic rigid bodies (40 spheres, 40 boxes, 40 capsules).
		let sphereShape = try world.createSphereShape(radius: 0.24)
		let boxShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.22, y: 0.22, z: 0.22))
		let capsuleShape = try world.createCapsuleShape(halfHeight: 0.20, radius: 0.16)
		let palette: [UInt64] = [
			boilUserColor(238, 108, 78),
			boilUserColor(64, 178, 224),
			boilUserColor(246, 198, 68),
			boilUserColor(96, 208, 134),
			boilUserColor(186, 118, 236),
		]
		var batchDescs: [BodyDesc] = []
		batchDescs.reserveCapacity(120)
		for i in 0..<120 {
			let layer = i / 20
			let col = (i % 20) % 5
			let row = (i % 20) / 5
			let px = -3.8 + Double(col) * 1.45 + Double(layer % 2) * 0.35
			let pz = -4.2 + Double(row) * 1.75 + Double((layer + col) % 2) * 0.25
			let py = 3.2 + Double(layer) * 0.95
			let shape: Handle
			switch i % 3 {
			case 0: shape = sphereShape
			case 1: shape = boxShape
			default: shape = capsuleShape
			}
			batchDescs.append(BodyDesc(
				shape: shape,
				position: WorldPos.meters(px, py, pz),
				motionType: .dynamic,
				mass: 4.0 + Float(i % 4),
				linearDamping: 0.04,
				angularDamping: 0.05,
				userData: palette[i % palette.count]
			))
		}
		self.swarmBodies = try world.createBodiesBatch(batchDescs)

		// 4. 4WD vehicle cruising along the headland.
		let chassisShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.85, y: 0.28, z: 1.55))
		let chassisY = (try? world.sampleTerrainHeight(coastalTerrain, at: WorldPos.meters(-8.5, 0.0, -5.0))) ?? 1.8
		let chassis = try world.createBody(BodyDesc(
			shape: chassisShape,
			position: WorldPos.meters(-8.5, chassisY + 1.05, -5.0),
			motionType: .dynamic,
			mass: 950.0,
			linearDamping: 0.04,
			angularDamping: 0.08,
			userData: boilUserColor(238, 134, 42)
		))
		try world.setBodyCanSleep(chassis, canSleep: false)
		self.vehicleChassis = chassis

		let wheelOffsets: [(Float, Float, Bool)] = [
			(-0.85,  1.05, true),
			( 0.85,  1.05, true),
			(-0.85, -1.05, false),
			( 0.85, -1.05, false),
		]
		let wheels = wheelOffsets.map { (wx, wz, steerable) in
			WheelDesc(
				localAttach: Vec3f(x: wx, y: -0.10, z: wz),
				minLen: 0.16,
				maxLen: 0.56,
				springK: 28_000.0,
				damperC: 3_600.0,
				wheelRadius: 0.36,
				isDriven: true,
				isSteerable: steerable
			)
		}
		self.vehicle = try world.createVehicle(kind: .wheeled, chassis: chassis, wheels: wheels, maxDriveTorque: 1_900.0)
		try world.setVehicleInput(vehicle, input: VehicleInput(throttle: 0.42, brake: 0.0, steer: 0.0))

		// 5. CharacterVirtual patrolling the headland ridge.
		let patrolY = (try? world.sampleTerrainHeight(coastalTerrain, at: WorldPos.meters(-5.6, 0.0, 2.0))) ?? 1.6
		self.patrolCharacter = try world.createCharacter(CharacterDesc(
			position: WorldPos.meters(-5.6, patrolY + 0.95, 2.0),
			halfHeight: 0.55,
			radius: 0.32,
			mass: 75.0,
			maxStepHeight: 0.38
		))

		// 6. Flying aero glider with lifting wing & horizontal stabilizer.
		let gliderShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.95, y: 0.09, z: 2.15))
		let glider = try world.createBody(BodyDesc(
			shape: gliderShape,
			position: WorldPos.meters(-2.0, 8.8, -8.5),
			linearVelocity: Vec3d(x: 11.5, y: 0.25, z: 0.0),
			motionType: .dynamic,
			mass: 18.0,
			linearDamping: 0.01,
			angularDamping: 0.06,
			userData: boilUserColor(224, 240, 255)
		))
		try world.setBodyCanSleep(glider, canSleep: false)
		let mainWingIdx = try world.addAeroSurfaceEx(AeroSurfaceExDesc(
			body: glider,
			localCp: Vec3f(x: 0.0, y: 0.0, z: 0.0),
			localNormal: Vec3f(x: 0.0, y: 1.0, z: 0.0),
			localChord: Vec3f(x: 1.0, y: 0.0, z: 0.0),
			area: 4.8,
			clSlope: 5.2,
			stallAngleRad: 0.28,
			cd0: 0.025,
			aspectRatio: 8.0,
			alpha0Rad: 0.055,
			cmq: -1.8
		))
		_ = try world.addAeroSurfaceEx(AeroSurfaceExDesc(
			body: glider,
			localCp: Vec3f(x: -1.05, y: 0.06, z: 0.0),
			localNormal: Vec3f(x: 0.0, y: 1.0, z: 0.0),
			localChord: Vec3f(x: 1.0, y: 0.0, z: 0.0),
			area: 1.2,
			clSlope: 4.5,
			stallAngleRad: 0.28,
			cd0: 0.03,
			aspectRatio: 4.5,
			downwashSourceSurface: mainWingIdx,
			downwashFactor: 0.45
		))
		self.gliderBody = glider

		// 7. Pinned XPBD banner cloth fluttering in the coastal breeze.
		self.bannerCloth = try world.createCloth(
			origin: bannerOrigin,
			nx: 6, nz: 5,
			spacing: 0.34,
			totalMass: 1.0,
			pinTopCorners: true,
			horizontalXZ: false
		)
		try world.setSoftFloor(bannerCloth, enabled: true, floorY: -Float(bannerOrigin.localY))
		try world.setSoftParams(
			bannerCloth,
			bendCompliance: 3.5e-4,
			stretchCompliance: 1.0e-5,
			dragCoeff: 1.6,
			linearDamping: 0.05,
			substeps: 2,
			iterations: 3
		)
		self.bannerTriIndices = try world.softTriangleIndices(bannerCloth)

		world.optimizeBroadphase()

		self.gpuInfo = try? world.gpuDeviceInfo()
		self.lastTelemetry = try? world.telemetry()

		self.camera = FloatingOriginCamera(
			origin: WorldPos.meters(-1.5, 1.8, -0.5),
			yaw: 0.62,
			pitch: 0.40,
			distance: 32.0,
			nearZ: 0.15,
			farZ: 500.0
		)
	}

	public func setPowerProfile(_ profile: PowerProfile) {
		currentPowerProfile = profile
		world.setPowerProfile(profile)
	}

	public func setGpuRenderActive(_ active: Bool) {
		currentGpuRenderActive = active
		world.setGpuRenderActive(active)
	}

	public func step() throws {
		// Gentle patrolling motion for the headland character.
		let patrolDir = sin(simTime * 0.75) >= 0.0 ? 2.2 : -2.2
		try world.setCharacterVelocity(patrolCharacter, velocity: Vec3d(x: 0.0, y: 0.0, z: patrolDir), preserveVertical: true)

		// Gentle figure-loop steering for the 4WD vehicle so it cruises around the headland.
		let steer = Float(0.28 * sin(simTime * 0.55))
		let throttle: Float = (sin(simTime * 0.35) > -0.6) ? 0.38 : 0.0
		try world.setVehicleInput(vehicle, input: VehicleInput(throttle: throttle, brake: 0.0, steer: steer))

		// Keep the glider circling smoothly inside the showcase viewport.
		if let gPose = try? world.bodyPose(gliderBody) {
			let gx = gPose.position.toSIMD3Double().x
			let gy = gPose.position.toSIMD3Double().y
			if gx > 16.0 || gx < -18.0 || gy < 3.5 {
				try world.setBodyPose(gliderBody, pose: WorldPose(position: WorldPos.meters(-12.0, 9.2, -7.5), rotation: .identity), activate: true)
				try world.setBodyVelocity(gliderBody, linear: Vec3d(x: 11.5, y: 0.4, z: 0.0), angular: .zero)
				gliderWrapCount += 1
			}
		}

		let t0 = CFAbsoluteTimeGetCurrent()
		try world.step(dt: preferredDt, substeps: preferredSubsteps)
		let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

		lastStepMs = elapsedMs
		stepSamplesMs.append(elapsedMs)
		if stepSamplesMs.count > maxStepSamples {
			stepSamplesMs.removeFirst(stepSamplesMs.count - maxStepSamples)
		}

		lastTelemetry = try? world.telemetry()
		simTime += preferredDt
		stepCount += 1
	}

	public func triggerPrimaryAction() throws {
		let impactPos = WorldPos.meters(-3.0, 1.0, -1.5)
		_ = try world.applyTerrainCrater(
			coastalTerrain,
			worldPoint: impactPos,
			kineticEnergyJ: 2.2e5,
			footprintRadius: 3.2
		)
		let nearby = world.overlapSphere(center: impactPos, radius: 8.5, maxBodies: 128)
		for body in nearby {
			guard let pose = try? world.bodyPose(body), body != vehicleChassis else { continue }
			let delta = pose.position.relativeOffset(from: impactPos) as SIMD3<Double>
			let dist = max(simd_length(delta), 0.25)
			let radial = delta / dist
			let mag = 55.0 * max(0.25, 1.0 - dist / 8.5)
			try? world.applyImpulse(body, impulse: Vec3d(x: radial.x * mag, y: mag * 1.45, z: radial.z * mag))
		}
		impactCount += 1
	}

	public func makeFrameDescriptor() -> Metal4FrameDescriptor {
		var dynamicMeshes: [Metal4DynamicMeshSubmission] = []
		if let bOrig = try? world.softOrigin(bannerCloth),
		   let bVerts = try? world.softVertices(bannerCloth),
		   !bVerts.isEmpty {
			dynamicMeshes.append(Metal4DynamicMeshSubmission(
				origin: bOrig,
				vertices: bVerts.map(\.simd),
				indices: bannerTriIndices,
				baseColor: SIMD4<Float>(0.96, 0.34, 0.26, 1.0)
			))
		}

		var lines: [Metal4DebugLine] = []
		if let pState = try? world.characterState(patrolCharacter) {
			let c: SIMD3<Float> = pState.position.relativeOffset(from: camera.origin)
			lines.append(Metal4DebugLine(
				start: c + SIMD3<Float>(0, -0.87, 0),
				end: c + SIMD3<Float>(0, 0.87, 0),
				color: SIMD4<Float>(0.26, 0.96, 0.62, 1.0)
			))
		}
		if let gPose = try? world.bodyPose(gliderBody) {
			let gPos: SIMD3<Float> = gPose.position.relativeOffset(from: camera.origin)
			let gVel = (try? world.bodyVelocity(gliderBody).linear.simd) ?? .zero
			let vEnd = gPos + SIMD3<Float>(Float(gVel.x), Float(gVel.y), Float(gVel.z)) * 0.28
			lines.append(Metal4DebugLine(start: gPos, end: vEnd, color: SIMD4<Float>(0.42, 0.92, 1.0, 0.95)))
		}

		return Metal4FrameDescriptor(
			camera: camera,
			clearColor: SIMD4<Double>(0.05, 0.08, 0.13, 1.0),
			terrains: [Metal4TerrainOverlay(terrainHandle: coastalTerrain, tintColor: SIMD4<Float>(0.48, 0.44, 0.34, 1.0))],
			waters: [Metal4WaterOverlay(waterHandle: waterPool, tintColor: SIMD4<Float>(0.10, 0.50, 0.78, 0.80))],
			dynamicMeshes: dynamicMeshes,
			debugLines: lines,
			timeSeconds: Float(simTime)
		)
	}

	public func liveMetrics() -> [ExemplarMetric] {
		let t = lastTelemetry
		let devName = gpuInfo?.deviceName ?? "CPU fallback"
		let thermal = t.map { "\($0.thermalState)" } ?? "unknown"
		return [
			ExemplarMetric("Bodies", "\(world.bodyCount) (\(t?.activeBodies ?? 0) active)"),
			ExemplarMetric("Step Avg / P95", "\(boilFormat(avgMs, decimals: 2)) / \(boilFormat(p95Ms, decimals: 2)) ms"),
			ExemplarMetric("BP/NP/Solve", "\(boilFormat((t?.broadphaseUs ?? 0) / 1000, decimals: 2))/\(boilFormat((t?.narrowphaseUs ?? 0) / 1000, decimals: 2))/\(boilFormat((t?.solverUs ?? 0) / 1000, decimals: 2)) ms"),
			ExemplarMetric("Soft/Fluid/Terr", "\(boilFormat((t?.softUs ?? 0) / 1000, decimals: 2))/\(boilFormat((t?.fluidUs ?? 0) / 1000, decimals: 2))/\(boilFormat((t?.terrainUs ?? 0) / 1000, decimals: 2)) ms"),
			ExemplarMetric("Islands / Contacts", "\(t?.activeIslands ?? 0) / \(t?.contacts ?? 0)"),
			ExemplarMetric("GPU Dispatches", "\(t?.gpuDispatches ?? 0)"),
			ExemplarMetric("Thermal / LPM", "\(thermal) / \((t?.lowPowerMode ?? false) ? "ON" : "OFF")"),
			ExemplarMetric("Device / Profile", "\(devName) • \(currentPowerProfile)"),
		]
	}

	public func verifyInvariants() -> ExemplarVerificationResult {
		var allFinite = true
		for body in swarmBodies {
			if let pose = try? world.bodyPose(body), let vel = try? world.bodyVelocity(body) {
				let p = pose.position.toSIMD3Double()
				let lv = vel.linear.simd
				let av = vel.angular.simd
				if !(p.x.isFinite && p.y.isFinite && p.z.isFinite &&
					lv.x.isFinite && lv.y.isFinite && lv.z.isFinite &&
					av.x.isFinite && av.y.isFinite && av.z.isFinite) {
					allFinite = false
					break
				}
			}
		}

		let bodyCountOk = world.bodyCount >= 120
		let budgetOk = avgMs < 4.0
		let t = lastTelemetry
		let telemetryOk = t != nil &&
			(t!.stepTimeUs.isFinite && t!.broadphaseUs.isFinite && t!.narrowphaseUs.isFinite &&
			t!.solverUs.isFinite && t!.softUs.isFinite && t!.fluidUs.isFinite && t!.terrainUs.isFinite)
		let gpuOk = (try? world.gpuDeviceInfo()) != nil

		// Verify live power-profile switching keeps simulation stable.
		let savedProfile = currentPowerProfile
		setPowerProfile(.batterySaver)
		let switchStepOk = (try? world.step(dt: preferredDt, substeps: preferredSubsteps)) != nil
		setPowerProfile(savedProfile)

		let passed = allFinite && bodyCountOk && budgetOk && telemetryOk && gpuOk && switchStepOk
		var failures: [String] = []
		if !allFinite { failures.append("nonFiniteBody") }
		if !bodyCountOk { failures.append("bodyCount=\(world.bodyCount)") }
		if !budgetOk { failures.append("avgMs=\(avgMs)>=4.0") }
		if !telemetryOk { failures.append("invalidTelemetry") }
		if !gpuOk { failures.append("gpuInfoFailed") }
		if !switchStepOk { failures.append("powerProfileSwitchFailed") }

		let summary = passed
			? "120 Hz unified showcase verified (\(world.bodyCount) bodies, avg \(boilFormat(avgMs, decimals: 2)) ms, p95 \(boilFormat(p95Ms, decimals: 2)) ms)"
			: "Unified showcase check failed: \(failures.joined(separator: ", "))"

		return ExemplarVerificationResult(passed: passed, summary: summary, metrics: liveMetrics())
	}
}

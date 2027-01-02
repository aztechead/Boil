// Boil Physics Engine — Exemplar 2: Planetary Rover, Deformable Soil, SDF Tunnel & BCK1 v5
// SPDX-License-Identifier: MIT

import Boil
import BoilMetal4
import Foundation
import simd

/// Showcases a 64×64 deformable terrain with attached SDF layer, hardened landing pad, crater +
/// talus relaxation, carved underground SDF tunnel, 6WD Ackermann + ABS + Bekker rover carving
/// live wheel ruts, rocket plume scour vs hardened pad & water pond, and BCK1 v5 determinism.
public final class PlanetaryRoverSoilExemplar: BoilExemplar {
	public let exemplarID: BoilExemplarID = .planetaryRoverSoil
	public let title = "Planetary Rover & Deformable Soil"
	public let subtitle = "6WD Ackermann/ABS/Bekker rover, ruts, SDF tunnel, plume scour & BCK1 v5 checkpoint"
	public let actionLabel = "Drop Meteor Crater"
	public let preferredDt: Double = 1.0 / 60.0
	public let preferredSubsteps: UInt32 = 2

	public let world: BoilWorld
	public var camera: FloatingOriginCamera
	public private(set) var simTime: Double = 0.0
	public private(set) var stepCount: UInt64 = 0

	private let terrain: Handle
	private let waterPool: Handle
	private let chassis: Handle
	private let vehicle: Handle
	private let landerBody: Handle

	private let initialRevision: UInt64
	private let craterReport: CraterReport
	private let talusCellsRelaxed: UInt32
	private let tunnelExcavatedVol: Double
	private let tunnelStart = WorldPos.meters(-12.0, -2.5, -14.0)
	private let tunnelEnd = WorldPos.meters(12.0, -2.5, -14.0)
	private let padCenter = WorldPos.meters(12.0, 2.5, 10.0)
	private let soilPlumeNozzle = WorldPos.meters(-16.0, 7.2, 8.0)
	private let waterPlumeNozzle = WorldPos.meters(18.0, 7.5, -16.0)
	private let padPlumeNozzle = WorldPos.meters(12.0, 7.2, 10.0)

	private let initialRoverZ: Double
	private var maxRoverDeltaZ: Double = 0.0
	private var roverTravelDistance: Double = 0.0
	private var lastRoverPos: WorldPos = .origin
	private var roverWheels: [WheelDesc] = []
	private var groundedWheelCount: Int = 0
	private var rutCarveEvents: UInt64 = 0
	private var craterDrops: Int = 0
	private var lastSoilScour: PlumeScourReport
	private var lastPadScour: PlumeScourReport
	private var lastWaterScour: PlumeScourReport
	private var soilScouredTotal: Float = 0.0
	private var padScouredTotal: Float = 0.0
	private var checkpointVerified: Bool = false
	private var checkpointByteSize: Int = 0

	public init(config: ExemplarConfig = ExemplarConfig()) throws {
		// Lunar/Martian feel: Mars gravity 3.721 m/s^2? Use 9.81 m/s^2 or 3.72 m/s^2 (Mars 3.72 m/s^2 fits planetary rover nicely)
		self.world = try BoilWorld(desc: config.makeWorldDesc(
			maxBodies: 4_096,
			maxContacts: 16_384,
			gravity: Vec3d(x: 0, y: -9.80665, z: 0)
		))
		self.camera = FloatingOriginCamera(
			origin: WorldPos.meters(-2.0, 3.0, 0.0),
			yaw: 0.72,
			pitch: 0.48,
			distance: 36.0,
			fovYRadians: Float.pi / 3.1
		)

		let soilMatId = try world.registerMaterial(MaterialDesc(
			frictionStatic: 0.85,
			frictionKinetic: 0.72,
			restitution: 0.05,
			density: 1650.0,
			hardness: 2.2e4,
			compaction: 0.25,
			angleOfReposeRad: 0.58
		))
		try world.setMaterialRollingSpin(materialId: soilMatId, frictionRolling: 0.06, frictionSpin: 0.08)

		// 64x64 planetary terrain with gentle relief and depressed basin for the water pool
		let w = 64
		let h = 64
		var heights = [Float](repeating: 2.0, count: w * h)
		for z in 0..<h {
			for x in 0..<w {
				let wx = Double(x) - 32.0
				let wz = Double(z) - 32.0
				var elev = 2.0 + 0.18 * sin(wx * 0.12) * cos(wz * 0.12)
				// Smoothly depress pond basin centered at (18, -16)
				let dx = wx - 18.0
				let dz = wz + 16.0
				let r = sqrt(dx * dx + dz * dz)
				if r < 9.5 {
					let t = max(0.0, min(1.0, (r - 4.0) / 5.5))
					let smooth = t * t * (3.0 - 2.0 * t)
					elev = 0.65 * (1.0 - smooth) + elev * smooth
				}
				heights[z * w + x] = Float(elev)
			}
		}

		self.terrain = try world.createTerrainEx(TerrainDesc(
			origin: WorldPos.meters(-32.0, 0.0, -32.0),
			width: UInt32(w),
			height: UInt32(h),
			cellScale: Vec3f(x: 1, y: 1, z: 1),
			initialHeights: heights,
			materialId: soilMatId,
			deformable: true,
			attachSdfLayer: true,
			sdfVoxelSize: 0.5,
			craterEnergyThresholdJ: 500.0
		))
		try world.setTerrainCraterThreshold(terrain, energyThresholdJ: 500.0)
		try world.setTerrainAutoAblation(terrain, enabled: true, thresholdJ: 5_000.0, efficiency: 0.18)
		self.initialRevision = world.terrainRevision(terrain)

		// Hardened landing pad at (12, 2.5, 10)
		_ = try world.applyTerrainLevelPad(
			terrain,
			center: padCenter,
			radiusMeters: 4.5,
			blendWidthMeters: 2.2,
			targetHeightMeters: 2.5,
			hardenPad: true
		)

		// Impact crater + talus relaxation on open regolith
		let craterPos = WorldPos.meters(-14.0, 2.0, -6.0)
		self.craterReport = try world.applyTerrainCrater(
			terrain,
			worldPoint: craterPos,
			kineticEnergyJ: 2.5e6,
			footprintRadius: 3.6
		)
		self.talusCellsRelaxed = try world.relaxTerrainTalus(
			terrain,
			center: craterPos,
			radiusMeters: 8.0,
			iterations: 6
		)

		// Underground SDF tunnel strictly below min terrain height
		self.tunnelExcavatedVol = try world.carveTerrainTunnel(
			terrain,
			start: tunnelStart,
			end: tunnelEnd,
			radius: 1.85
		)

		// Shallow water pool centered inside the depressed pond basin at (18, -16)
		let allow3D = Metal4PowerCoordinator.allows3DGpuWater(for: config.powerProfile) && (config.metallibPath != nil)
		self.waterPool = try world.createWater(
			origin: WorldPos.meters(18.0, 0.0, -16.0),
			cellSize: 1.0,
			dimX: 16,
			dimY: 8,
			dimZ: 16,
			surfaceY: 2.55,
			density: 1000.0,
			enable3DGPU: allow3D
		)

		// Hovering lander body over the hardened pad
		let landerShape = try world.createTaperedCylinderShape(halfHeight: 1.1, topRadius: 0.85, bottomRadius: 1.55)
		self.landerBody = try world.createBody(BodyDesc(
			shape: landerShape,
			position: WorldPos.meters(12.0, 8.6, 10.0),
			motionType: .kinematic,
			userData: boilUserColor(228, 224, 212)
		))

		// Plume scour checks: hardened pad (erodes == 0), soft soil (erodes > 0), and water pond (hitWater == true)
		self.lastPadScour = try world.evaluatePlumeScour(
			terrain,
			nozzleWorld: padPlumeNozzle,
			plumeDirUnit: Vec3f(x: 0, y: -1, z: 0),
			thrustN: 60_000.0,
			nozzleExitRadius: 0.45,
			dt: 0.1,
			carveTerrain: true
		)
		self.lastSoilScour = try world.evaluatePlumeScour(
			terrain,
			nozzleWorld: soilPlumeNozzle,
			plumeDirUnit: Vec3f(x: 0, y: -1, z: 0),
			thrustN: 60_000.0,
			nozzleExitRadius: 0.45,
			dt: 0.1,
			carveTerrain: true
		)
		self.lastWaterScour = try world.evaluatePlumeScour(
			terrain,
			nozzleWorld: waterPlumeNozzle,
			plumeDirUnit: Vec3f(x: 0, y: -1, z: 0),
			thrustN: 60_000.0,
			nozzleExitRadius: 0.45,
			dt: 0.1,
			carveTerrain: false
		)
		self.padScouredTotal += lastPadScour.erodedVolumeM3
		self.soilScouredTotal += lastSoilScour.erodedVolumeM3

		// 6WD Ackermann + ABS + Bekker rover driving forward along chassis local +Z
		let startZ = -10.0
		let groundY = (try? world.sampleTerrainHeight(terrain, at: WorldPos.meters(-4.0, 0.0, startZ))) ?? 2.0
		let chassisShape = try world.createBoxShape(halfExtents: Vec3f(x: 1.05, y: 0.42, z: 2.15))
		self.chassis = try world.createBody(BodyDesc(
			shape: chassisShape,
			position: WorldPos.meters(-4.0, groundY + 1.15, startZ),
			materialId: soilMatId,
			motionType: .dynamic,
			mass: 1200.0,
			inertiaDiag: Vec3f(x: 1400.0, y: 1800.0, z: 900.0),
			linearDamping: 0.02,
			angularDamping: 0.08,
			userData: boilUserColor(235, 138, 56)
		))
		try world.setBodyCanSleep(chassis, canSleep: false)
		self.initialRoverZ = startZ
		self.lastRoverPos = WorldPos.meters(-4.0, groundY + 1.15, startZ)

		let axlesZ: [Float] = [1.55, 0.0, -1.55]
		let sidesX: [Float] = [-1.12, 1.12]
		var wheels: [WheelDesc] = []
		var widths: [Float] = []
		var handbrakes: [Bool] = []
		var steerScales: [Float] = []
		for (axleIdx, az) in axlesZ.enumerated() {
			for sx in sidesX {
				wheels.append(WheelDesc(
					localAttach: Vec3f(x: sx, y: -0.25, z: az),
					suspensionDir: Vec3f(x: 0, y: -1, z: 0),
					minLen: 0.14,
					maxLen: 0.56,
					springK: 15_000.0,
					damperC: 2_800.0,
					bumpStopK: 80_000.0,
					wheelRadius: 0.42,
					wheelInertia: 2.4,
					maxSteerRad: 0.52,
					maxBrakeTorque: 2_800.0,
					gripLong: 1.35,
					gripLat: 1.30,
					isDriven: true,
					isSteerable: (axleIdx != 1)
				))
				widths.append(0.42)
				handbrakes.append(axleIdx == 2)
				steerScales.append(axleIdx == 0 ? 1.0 : (axleIdx == 2 ? -0.35 : 0.0))
			}
		}
		self.roverWheels = wheels
		self.vehicle = try world.createVehicleEx(
			kind: .wheeled,
			chassis: chassis,
			wheels: wheels,
			contactWidths: widths,
			isHandbraked: handbrakes,
			steerScales: steerScales,
			maxDriveTorque: 3_400.0,
			enableAckermann: true,
			enableAbs: true,
			bekkerCompactionResistance: 0.08
		)
		try world.setVehicleInput(vehicle, input: VehicleInput(throttle: 0.72, brake: 0.0, steer: 0.05, handbrake: 0.0))

		world.optimizeBroadphase()
	}

	public func step() throws {
		// Perimeter-aware cruise control: drive forward across open regolith and smoothly turn
		// around a continuous oval inside the 64x64 m terrain so long interactive sessions never fall off the map.
		var throttle: Float = 0.62
		var brake: Float = 0.0
		var steer = Float(0.08 * sin(simTime * 0.55))
		if let pose = try? world.bodyPose(chassis), let vel = try? world.bodyVelocity(chassis) {
			let p = pose.position.toSIMD3Double()
			let speed = simd_length(vel.linear.simd)
			let forward = pose.rotation.simd.act(SIMD3<Double>(0, 0, 1))
			let right = pose.rotation.simd.act(SIMD3<Double>(1, 0, 0))
			let toCenter = SIMD3<Double>(-4.0 - p.x, 0.0, 2.0 - p.z)
			let radialDist = simd_length(toCenter)
			if radialDist > 12.0 {
				let dir = toCenter / radialDist
				let crossTurn = simd_dot(dir, right)
				let headingDot = simd_dot(dir, forward)
				let rawSteer = Float(max(-0.85, min(0.85, crossTurn * 1.45)))
				steer = headingDot < 0.0 ? (rawSteer >= 0.0 ? 0.85 : -0.85) : rawSteer
				throttle = speed > 6.0 ? 0.18 : 0.58
			} else if speed > 7.0 {
				throttle = 0.12
				brake = 0.18
			}
		}
		try world.setVehicleInput(vehicle, input: VehicleInput(throttle: throttle, brake: brake, steer: steer, handbrake: 0.0))

		try world.step(dt: preferredDt, substeps: preferredSubsteps)
		simTime += preferredDt
		stepCount += 1

		// Carve subtle wheel ruts on every grounded wheel.
		// Uses live `vehicleWheels` telemetry with a defensive terrain-clearance fallback.
		if let pose = try? world.bodyPose(chassis) {
			let stepDist = simd_length(pose.position.relativeOffset(from: lastRoverPos) as SIMD3<Double>)
			if stepDist.isFinite && stepDist < 5.0 {
				roverTravelDistance += stepDist
			}
			lastRoverPos = pose.position
			maxRoverDeltaZ = max(maxRoverDeltaZ, pose.position.localZ - initialRoverZ)
			let rot = pose.rotation.simd
			let states = (try? world.vehicleWheels(vehicle)) ?? []
			var grounded = 0
			for i in 0..<roverWheels.count {
				let wd = roverWheels[i]
				let isGrounded: Bool
				let suspLen: Float
				if i < states.count {
					isGrounded = states[i].grounded
					suspLen = states[i].suspensionLen
				} else {
					let attOff = rot.act(SIMD3<Double>(Double(wd.localAttach.x), Double(wd.localAttach.y), Double(wd.localAttach.z)))
					let attWorld = pose.position.translated(by: attOff)
					let groundY = (try? world.sampleTerrainHeight(terrain, at: attWorld)) ?? 2.0
					let maxReach = Double(wd.maxLen + wd.wheelRadius)
					let distToGround = attWorld.localY - groundY
					isGrounded = distToGround <= maxReach + 0.08
					suspLen = Float(max(Double(wd.minLen), min(Double(wd.maxLen), distToGround - Double(wd.wheelRadius))))
				}
				if isGrounded {
					grounded += 1
					let localContact = wd.localAttach.simd + wd.suspensionDir.simd * (suspLen + wd.wheelRadius)
					let worldOffset = rot.act(SIMD3<Double>(Double(localContact.x), Double(localContact.y), Double(localContact.z)))
					let contactPos = pose.position.translated(by: worldOffset)
					if stepCount % 3 == 0 {
						try? world.carveTerrainRut(terrain, contactWorld: contactPos, wheelWidthMeters: 0.42, sinkageMeters: 0.018)
						rutCarveEvents += 1
					}
				}
			}
			groundedWheelCount = grounded

			// Gently hover-track the rover with the floating-origin camera
			let targetOrigin = pose.position.translated(by: SIMD3<Double>(1.5, 1.2, 2.0))
			let delta = targetOrigin.relativeOffset(from: camera.origin) as SIMD3<Double>
			camera.panOrigin(deltaLocal: SIMD3<Float>(Float(delta.x * 0.08), Float(delta.y * 0.08), Float(delta.z * 0.08)))
		}

		// Perform a live BCK1 v5 checkpoint round-trip determinism check at step 20
		if stepCount == 20 && !checkpointVerified {
			if let ckpt = try? world.exportCheckpoint() {
				checkpointByteSize = ckpt.count
				let h20 = world.stateHash
				try world.step(dt: preferredDt, substeps: preferredSubsteps)
				let h21 = world.stateHash
				try world.importCheckpoint(ckpt)
				let hRestored = world.stateHash
				try world.step(dt: preferredDt, substeps: preferredSubsteps)
				let h21Replay = world.stateHash
				checkpointVerified = (hRestored == h20) && (h21Replay == h21)
				simTime += preferredDt
				stepCount += 1
			}
		}
	}

	public func triggerPrimaryAction() throws {
		craterDrops += 1
		// Drop fresh craters across the surrounding regolith field clear of the rover driving lane
		let x = -22.0 + Double((craterDrops * 5) % 12)
		let z = -12.0 + Double((craterDrops * 7) % 28)
		let impact = WorldPos.meters(x, 2.0, z)
		_ = try world.applyTerrainCrater(terrain, worldPoint: impact, kineticEnergyJ: 2.0e6, footprintRadius: 3.0)
		_ = try world.relaxTerrainTalus(terrain, center: impact, radiusMeters: 6.5, iterations: 4)
		let scour = try world.evaluatePlumeScour(
			terrain,
			nozzleWorld: soilPlumeNozzle,
			plumeDirUnit: Vec3f(x: 0, y: -1, z: 0),
			thrustN: 65_000.0,
			nozzleExitRadius: 0.45,
			dt: 0.1,
			carveTerrain: true
		)
		lastSoilScour = scour
		soilScouredTotal += scour.erodedVolumeM3
	}

	public func makeFrameDescriptor() -> Metal4FrameDescriptor {
		var lines: [Metal4DebugLine] = []
		func rel(_ p: WorldPos) -> SIMD3<Float> { p.relativeOffset(from: camera.origin) }

		// Plume vectors over pad (gold/cyan), soil (orange), and water (blue)
		lines.append(Metal4DebugLine(start: rel(padPlumeNozzle), end: rel(lastPadScour.impactPoint), color: SIMD4<Float>(0.95, 0.85, 0.42, 0.95)))
		lines.append(Metal4DebugLine(start: rel(soilPlumeNozzle), end: rel(lastSoilScour.impactPoint), color: SIMD4<Float>(1.0, 0.48, 0.18, 0.95)))
		lines.append(Metal4DebugLine(start: rel(waterPlumeNozzle), end: rel(lastWaterScour.impactPoint), color: SIMD4<Float>(0.28, 0.82, 1.0, 0.95)))

		// Underground SDF tunnel centerline & entry markers projected to surface
		let tStart = rel(tunnelStart)
		let tEnd = rel(tunnelEnd)
		let surfA = rel(WorldPos.meters(tunnelStart.localX, 2.5, tunnelStart.localZ))
		let surfB = rel(WorldPos.meters(tunnelEnd.localX, 2.5, tunnelEnd.localZ))
		let tunnelColor = SIMD4<Float>(0.65, 0.95, 0.45, 0.9)
		lines.append(Metal4DebugLine(start: tStart, end: tEnd, color: tunnelColor))
		lines.append(Metal4DebugLine(start: tStart, end: surfA, color: SIMD4<Float>(0.65, 0.95, 0.45, 0.55)))
		lines.append(Metal4DebugLine(start: tEnd, end: surfB, color: SIMD4<Float>(0.65, 0.95, 0.45, 0.55)))

		// Hardened pad ring marker
		let pc = rel(padCenter)
		let segs = 24
		for i in 0..<segs {
			let a0 = Float(i) / Float(segs) * 2.0 * Float.pi
			let a1 = Float(i + 1) / Float(segs) * 2.0 * Float.pi
			lines.append(Metal4DebugLine(
				start: pc + SIMD3<Float>(cos(a0) * 4.5, 0.12, sin(a0) * 4.5),
				end: pc + SIMD3<Float>(cos(a1) * 4.5, 0.12, sin(a1) * 4.5),
				color: SIMD4<Float>(0.35, 0.95, 0.85, 0.85)
			))
		}

		// Wheel suspension rays on the rover
		if let pose = try? world.bodyPose(chassis) {
			let rot = pose.rotation.simd
			let states = (try? world.vehicleWheels(vehicle)) ?? []
			for i in 0..<roverWheels.count {
				let wd = roverWheels[i]
				let attOff = rot.act(SIMD3<Double>(Double(wd.localAttach.x), Double(wd.localAttach.y), Double(wd.localAttach.z)))
				let attWorld = pose.position.translated(by: attOff)
				let isGrounded: Bool
				let suspLen: Float
				if i < states.count {
					isGrounded = states[i].grounded
					suspLen = states[i].suspensionLen
				} else {
					let groundY = (try? world.sampleTerrainHeight(terrain, at: attWorld)) ?? 2.0
					let distToGround = attWorld.localY - groundY
					isGrounded = distToGround <= Double(wd.maxLen + wd.wheelRadius) + 0.08
					suspLen = Float(max(Double(wd.minLen), min(Double(wd.maxLen), distToGround - Double(wd.wheelRadius))))
				}
				let endLocal = wd.localAttach.simd + wd.suspensionDir.simd * (suspLen + wd.wheelRadius)
				let endOff = rot.act(SIMD3<Double>(Double(endLocal.x), Double(endLocal.y), Double(endLocal.z)))
				let wColor = isGrounded ? SIMD4<Float>(0.3, 1.0, 0.45, 0.95) : SIMD4<Float>(1.0, 0.35, 0.35, 0.95)
				lines.append(Metal4DebugLine(
					start: rel(attWorld),
					end: rel(pose.position.translated(by: endOff)),
					color: wColor
				))
			}
		}

		return Metal4FrameDescriptor(
			camera: camera,
			clearColor: SIMD4<Double>(0.08, 0.06, 0.09, 1.0),
			terrains: [Metal4TerrainOverlay(terrainHandle: terrain, tintColor: SIMD4<Float>(0.64, 0.48, 0.36, 1.0))],
			waters: [Metal4WaterOverlay(waterHandle: waterPool, tintColor: SIMD4<Float>(0.10, 0.48, 0.72, 0.78))],
			debugLines: lines,
			timeSeconds: Float(simTime)
		)
	}

	public func liveMetrics() -> [ExemplarMetric] {
		let curZ = (try? world.bodyPose(chassis).position.localZ) ?? initialRoverZ
		let dz = curZ - initialRoverZ
		let rev = world.terrainRevision(terrain)
		return [
			ExemplarMetric("Rover ΔZ", "\(boilFormat(dz)) m"),
			ExemplarMetric("Wheels Grounded", "\(groundedWheelCount) / 6"),
			ExemplarMetric("Terrain Rev", "\(rev) (ruts: \(rutCarveEvents))"),
			ExemplarMetric("SDF Tunnel Vol", "\(boilFormat(tunnelExcavatedVol, decimals: 1)) m³"),
			ExemplarMetric("Soil / Pad Scour", "\(boilFormat(Double(soilScouredTotal), decimals: 3)) / \(boilFormat(Double(padScouredTotal), decimals: 3)) m³"),
			ExemplarMetric("BCK1 v5", checkpointVerified ? "EXACT (\(checkpointByteSize / 1024) KB)" : "PENDING"),
			ExemplarMetric("Auto Ejecta", "\(world.autoEjectaCount)"),
		]
	}

	public func verifyInvariants() -> ExemplarVerificationResult {
		let rev = world.terrainRevision(terrain)
		let roverPos = (try? world.bodyPose(chassis).position) ?? .origin
		let roverDeltaZ = roverPos.localZ - initialRoverZ

		// Also verify live export -> import round-trip preserves exact stateHash()
		var liveRoundTripOk = false
		if let ckpt = try? world.exportCheckpoint() {
			checkpointByteSize = ckpt.count
			let before = world.stateHash
			if (try? world.importCheckpoint(ckpt)) != nil {
				liveRoundTripOk = (world.stateHash == before)
			}
		}

		let revIncreased = rev > initialRevision
		let craterOk = craterReport.deformed && craterReport.excavatedVolume > 0.0
		let tunnelOk = tunnelExcavatedVol > 0.0
		let roverOk = max(roverDeltaZ, maxRoverDeltaZ, roverTravelDistance) > 0.5 && groundedWheelCount >= 4
		let plumeOk = lastSoilScour.hit && soilScouredTotal > 0.0 && lastPadScour.hit && padScouredTotal == 0.0 && lastWaterScour.hitWater
		let ckptOk = liveRoundTripOk && (stepCount < 22 || checkpointVerified)

		let passed = revIncreased && craterOk && tunnelOk && roverOk && plumeOk && ckptOk
		let metrics = [
			ExemplarMetric("Terrain Rev", "\(initialRevision) -> \(rev)"),
			ExemplarMetric("Crater Vol", "\(boilFormat(craterReport.excavatedVolume, decimals: 1)) m³"),
			ExemplarMetric("Talus Relaxed", "\(talusCellsRelaxed) cells"),
			ExemplarMetric("SDF Tunnel", "\(boilFormat(tunnelExcavatedVol, decimals: 1)) m³"),
			ExemplarMetric("Rover ΔZ", "\(boilFormat(roverDeltaZ)) m (g=\(groundedWheelCount))"),
			ExemplarMetric("Plume Soil/Pad/H2O", "\(boilFormat(Double(soilScouredTotal), decimals: 3))/\(boilFormat(Double(padScouredTotal), decimals: 3))/\(lastWaterScour.hitWater)"),
			ExemplarMetric("BCK1 v5 Hash", ckptOk ? "EXACT" : "FAIL"),
		]
		let summary = passed
			? "Terrain deformed, SDF tunnel carved, 6WD rover drove forward carving ruts, plume scoured soil/spared pad/hit water, BCK1 v5 exact."
			: "Invariant mismatch: rev=\(revIncreased), crater=\(craterOk), tunnel=\(tunnelOk), rover=\(roverOk) (dZ=\(boilFormat(roverDeltaZ)), g=\(groundedWheelCount)), plume=\(plumeOk), ckpt=\(ckptOk)."
		return ExemplarVerificationResult(passed: passed, summary: summary, metrics: metrics)
	}
}

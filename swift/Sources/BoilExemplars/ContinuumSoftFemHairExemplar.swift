// Boil Physics Engine — Exemplar 5: Continuum FEM, Tearing Cloth, Gas Membrane, Parachute, Hair & Spherical Moon
// SPDX-License-Identifier: MIT

import Boil
import BoilMetal4
import Foundation
import simd

/// Showcases Boil's deformable continuum solvers across six side-by-side stations:
/// ductile Von Mises tetrahedral FEM bar struck by a convex hammer, tearing XPBD sailcloth,
/// adiabatic-gas inflated membrane, unilateral-shroud parachute canopy, Cosserat strand hair
/// in ambient wind, and a cratered spherical mini-Moon terrain.
public final class ContinuumSoftFemHairExemplar: BoilExemplar {
	public let exemplarID: BoilExemplarID = .continuumSoftFemHair
	public let title: String = "Continuum FEM, Cloth & Hair"
	public let subtitle: String = "Von Mises Plasticity • Tearing XPBD • Adiabatic Gas • Parachute • Cosserat Hair • Mini-Moon"
	public let actionLabel: String = "Shock Bar & Gust Wind"
	public let preferredDt: Double = 1.0 / 60.0
	public let preferredSubsteps: UInt32 = 2

	public let world: BoilWorld
	public var camera: FloatingOriginCamera
	public private(set) var simTime: Double = 0.0
	public private(set) var stepCount: UInt64 = 0

	// Handles exposed for inspection & interactive tests
	public let groundBody: Handle
	public let femBar: Handle
	public let femHammerBody: Handle
	public let tearCloth: Handle
	public let tearBarBody: Handle
	public let tearSphereBody: Handle
	public let gasMembrane: Handle
	public let parachuteCanopy: Handle
	public let parachutePayloadBody: Handle
	public let hairHeadBody: Handle
	public let hairBundle: Handle
	public let miniMoonTerrain: Handle

	// Cached topology & reference geometry
	private let femRestVertices: [Vec3f]
	private let femSurfaceIndices: [UInt32]
	private let tearTriIndices: [UInt32]
	private let gasTriIndices: [UInt32]
	private let parachuteTriIndices: [UInt32]
	private let hairStrandOffsets: [UInt32]

	// Shroud attachment metadata for debug visualization & reel/detach actions
	private let shroudVertices: [UInt32]
	private let shroudLocalAnchors: [Vec3f]
	private let payloadStartY: Double
	private var maxParachuteLagMeters: Double = 0.0
	private var shroudsReleased: Bool = false
	private var currentShroudLength: Float = 2.95
	private var windGustTimer: Double = 0.0

	private let baseWind = Vec3f(x: 3.6, y: 0.45, z: 1.15)
	private let moonCenter = WorldPos.meters(16.0, 6.2, 0.0)
	private let moonRadius: Double = 6.0
	private let moonCraterPole = WorldPos.meters(16.0, 12.2, 0.0)
	private let moonCraterAltBefore: Double
	private let femOriginPos = WorldPos.meters(-10.5, 0.5, 0.0)
	private let tearOriginPos = WorldPos.meters(-5.4, 4.5, 0.0)
	private let gasOriginPos = WorldPos.meters(-0.8, 3.0, 0.0)
	private let canopyOriginPos = WorldPos.meters(3.6, 7.2, -1.02)

	public init(config: ExemplarConfig = ExemplarConfig()) throws {
		let worldDesc = config.makeWorldDesc(maxBodies: 1_024, maxContacts: 8_192)
		self.world = try BoilWorld(desc: worldDesc)

		// Enable planar atmosphere so ambient wind drives hair, cloth, and canopy drag.
		try world.setAtmosphereEx(AtmosphereDesc(
			spherical: false,
			seaLevelY: 0.0,
			seaLevelDensity: 1.225,
			scaleHeight: 8_500.0,
			ambientWind: baseWind
		))
		try world.setAmbientWind(baseWind)

		// Shared static lab floor at y = 0.
		let floorShape = try world.createPlaneShape(normal: Vec3f(x: 0, y: 1, z: 0), constant: 0.0)
		self.groundBody = try world.createBody(BodyDesc(
			shape: floorShape,
			motionType: .static,
			userData: boilUserColor(56, 62, 74)
		))

		// 1. Ductile Von Mises FEM tetrahedral bar (floorY is LOCAL to origin.y = 0.5 => world y = 0.0).
		let femDesc = FemSolidDesc(
			youngsModulusPa: 2.0e6,
			poissonsRatio: 0.30,
			densityKgM3: 2_700.0,
			yieldStressPa: 5.5e4,
			hardeningModulus: 0.08,
			damping: 0.04,
			maxPlasticStrain: 0.45,
			substeps: 8,
			hasFloor: true,
			floorY: -0.5,
			pinMinX: false
		)
		self.femBar = try world.createFemBox(
			origin: femOriginPos,
			nx: 6, ny: 3, nz: 2,
			halfExtents: Vec3f(x: 1.5, y: 0.5, z: 0.5),
			desc: femDesc
		)
		self.femRestVertices = try world.femVertices(femBar)
		self.femSurfaceIndices = try world.femSurfaceTriangleIndices(femBar)

		// Faceted convex hull hammer striking the FEM bar from above.
		let hammerHullPoints: [Vec3f] = [
			Vec3f(x: -0.45, y: -0.35, z: -0.35), Vec3f(x: 0.45, y: -0.35, z: -0.35),
			Vec3f(x: -0.45, y: -0.35, z: 0.35),  Vec3f(x: 0.45, y: -0.35, z: 0.35),
			Vec3f(x: -0.36, y: 0.38, z: -0.28),  Vec3f(x: 0.36, y: 0.38, z: -0.28),
			Vec3f(x: -0.36, y: 0.38, z: 0.28),   Vec3f(x: 0.36, y: 0.38, z: 0.28),
			Vec3f(x: 0.0, y: -0.52, z: 0.0),     Vec3f(x: 0.0, y: 0.50, z: 0.0),
		]
		let hammerShape = try world.createConvexHullShape(points: hammerHullPoints, convexRadius: 0.02)
		let hammer = try world.createBody(BodyDesc(
			shape: hammerShape,
			position: WorldPos.meters(-10.5, 2.7, 0.0),
			linearVelocity: Vec3d(x: 0.0, y: -11.5, z: 0.0),
			motionType: .dynamic,
			motionQuality: .linearCast,
			mass: 180.0,
			linearDamping: 0.0,
			angularDamping: 0.05,
			userData: boilUserColor(235, 130, 52)
		))
		try world.setBodyCanSleep(hammer, canSleep: false)
		self.femHammerBody = hammer

		// 2. Tearing XPBD sailcloth hung from a static crossbar (interior top vertices pinned).
		let tearNx: UInt32 = 9
		let tearNz: UInt32 = 9
		let tearSpacing: Float = 0.30
		self.tearCloth = try world.createCloth(
			origin: tearOriginPos,
			nx: tearNx, nz: tearNz,
			spacing: tearSpacing,
			totalMass: 2.5,
			pinTopCorners: false,
			horizontalXZ: false
		)
		let barShape = try world.createBoxShape(halfExtents: Vec3f(x: 1.45, y: 0.12, z: 0.12))
		self.tearBarBody = try world.createBody(BodyDesc(
			shape: barShape,
			position: WorldPos.meters(-4.2, 4.65, 0.0),
			motionType: .static,
			userData: boilUserColor(150, 162, 178)
		))
		for ix in 0..<tearNx {
			let localX = Float(ix) * tearSpacing - 1.2
			try world.pinSoftVertex(
				tearCloth,
				vertex: ix,
				body: tearBarBody,
				localAnchor: Vec3f(x: localX, y: -0.15, z: 0.0),
				compliance: 0.0
			)
		}
		try world.setSoftTearStrain(tearCloth, breakStrain: 0.18)
		try world.setSoftFloor(tearCloth, enabled: true, floorY: -Float(tearOriginPos.localY))
		try world.setSoftParams(
			tearCloth,
			bendCompliance: 2.0e-4,
			stretchCompliance: 1.0e-5,
			dragCoeff: 0.45,
			linearDamping: 0.04,
			substeps: 4,
			iterations: 4
		)
		self.tearTriIndices = try world.softTriangleIndices(tearCloth)

		let tearSphereShape = try world.createSphereShape(radius: 0.42)
		self.tearSphereBody = try world.createBody(BodyDesc(
			shape: tearSphereShape,
			position: WorldPos.meters(-4.2, 3.25, 1.35),
			linearVelocity: Vec3d(x: 0.0, y: -2.4, z: -7.5),
			motionType: .dynamic,
			motionQuality: .linearCast,
			mass: 38.0,
			linearDamping: 0.0,
			userData: boilUserColor(220, 68, 72)
		))
		try world.setBodyCanSleep(tearSphereBody, canSleep: false)

		// Apply strong initial downward rupture load along the lower sailcloth hem.
		let tearBottomStart = (tearNz - 1) * tearNx
		for v in tearBottomStart..<(tearBottomStart + tearNx) {
			try world.applySoftImpulse(tearCloth, vertex: v, impulse: Vec3f(x: 0.0, y: -55.0, z: -12.0))
		}

		// 3. Adiabatic gas inflated membrane.
		self.gasMembrane = try world.createCloth(
			origin: gasOriginPos,
			nx: 8, nz: 8,
			spacing: 0.28,
			totalMass: 1.8,
			pinTopCorners: true,
			horizontalXZ: false
		)
		try world.setSoftAdiabaticGas(gasMembrane, enabled: true, gamma: 1.4, basePressurePa: 0.0, ambientPa: 101_325.0)
		try world.setSoftFloor(gasMembrane, enabled: true, floorY: -Float(gasOriginPos.localY))
		try world.setSoftParams(
			gasMembrane,
			bendCompliance: 4.5e-4,
			stretchCompliance: 2.0e-5,
			dragCoeff: 0.75,
			linearDamping: 0.06,
			substeps: 4,
			iterations: 4
		)
		self.gasTriIndices = try world.softTriangleIndices(gasMembrane)

		// 4. Parachute canopy cluster tethered to descending payload via unilateral shrouds.
		let pNx: UInt32 = 7
		let pNz: UInt32 = 7
		let pSpacing: Float = 0.34
		self.parachuteCanopy = try world.createCloth(
			origin: canopyOriginPos,
			nx: pNx, nz: pNz,
			spacing: pSpacing,
			totalMass: 1.4,
			pinTopCorners: false,
			horizontalXZ: true
		)
		try world.setSoftFloor(parachuteCanopy, enabled: true, floorY: -Float(canopyOriginPos.localY))
		try world.setSoftParams(
			parachuteCanopy,
			bendCompliance: 2.0e-4,
			stretchCompliance: 1.0e-5,
			dragCoeff: 3.2,
			linearDamping: 0.08,
			substeps: 4,
			iterations: 4
		)
		self.parachuteTriIndices = try world.softTriangleIndices(parachuteCanopy)

		self.payloadStartY = 4.25
		let payloadShape = try world.createBoxShape(halfExtents: Vec3f(x: 0.28, y: 0.28, z: 0.28))
		let payload = try world.createBody(BodyDesc(
			shape: payloadShape,
			position: WorldPos.meters(4.62, payloadStartY, 0.0),
			motionType: .dynamic,
			mass: 2.2,
			linearDamping: 0.05,
			userData: boilUserColor(242, 198, 72)
		))
		try world.setBodyCanSleep(payload, canSleep: false)
		self.parachutePayloadBody = payload

		let midX = pNx / 2
		let midZ = pNz / 2
		self.shroudVertices = [
			0,
			midX,
			pNx - 1,
			midZ * pNx,
			midZ * pNx + (pNx - 1),
			(pNz - 1) * pNx,
			(pNz - 1) * pNx + midX,
			(pNz - 1) * pNx + (pNx - 1),
		]
		self.shroudLocalAnchors = [
			Vec3f(x: -0.24, y: 0.28, z: -0.24),
			Vec3f(x: 0.0,   y: 0.28, z: -0.24),
			Vec3f(x: 0.24,  y: 0.28, z: -0.24),
			Vec3f(x: -0.24, y: 0.28, z: 0.0),
			Vec3f(x: 0.24,  y: 0.28, z: 0.0),
			Vec3f(x: -0.24, y: 0.28, z: 0.24),
			Vec3f(x: 0.0,   y: 0.28, z: 0.24),
			Vec3f(x: 0.24,  y: 0.28, z: 0.24),
		]
		for i in 0..<shroudVertices.count {
			try world.tetherSoftVertex(
				parachuteCanopy,
				vertex: shroudVertices[i],
				body: parachutePayloadBody,
				localAnchor: shroudLocalAnchors[i],
				restLength: currentShroudLength,
				compliance: 0.0,
				tensionOnly: true
			)
		}

		// 5. Cosserat strand hair draped over a mannequin head collider swaying in ambient wind.
		let headShape = try world.createSphereShape(radius: 0.38)
		self.hairHeadBody = try world.createBody(BodyDesc(
			shape: headShape,
			position: WorldPos.meters(8.4, 2.25, 0.0),
			motionType: .static,
			userData: boilUserColor(218, 196, 174)
		))
		self.hairBundle = try world.createHairGrid(
			origin: WorldPos.meters(8.4, 2.66, 0.0),
			strandCount: 25,
			vertsPerStrand: 10,
			segmentLength: 0.14,
			massPerVertex: 0.015
		)
		try world.setHairHeadCollider(hairBundle, localCenter: Vec3f(x: 0.0, y: -0.41, z: 0.0), radius: 0.40)
		self.hairStrandOffsets = try world.hairStrandOffsets(hairBundle)

		// 6. Spherical mini-Moon terrain (radius 6 m) with an excavated north-pole impact crater.
		// Keep footprintRadius <= 0.25 * radiusMeters (1.5 m) to avoid clamping inversion in C++.
		self.miniMoonTerrain = try world.createSphericalTerrain(
			center: moonCenter,
			radiusMeters: moonRadius,
			faceResolution: 16
		)
		self.moonCraterAltBefore = try world.sampleSphericalTerrainAltitude(miniMoonTerrain, at: moonCraterPole)
		_ = try world.applySphericalTerrainCrater(
			miniMoonTerrain,
			worldPoint: moonCraterPole,
			kineticEnergyJ: 2.5e5,
			footprintRadius: 1.2
		)

		world.optimizeBroadphase()

		self.camera = FloatingOriginCamera(
			origin: WorldPos.meters(2.2, 3.2, 0.0),
			yaw: 0.20,
			pitch: 0.22,
			distance: 27.5,
			nearZ: 0.1,
			farZ: 500.0
		)
	}

	public func step() throws {
		if windGustTimer > 0.0 {
			windGustTimer = max(0.0, windGustTimer - preferredDt)
			let gustFactor = Float(1.0 + 2.2 * sin(windGustTimer * Double.pi / 1.2))
			try world.setAmbientWind(Vec3f(x: baseWind.x * gustFactor, y: baseWind.y + 1.2, z: baseWind.z))
			if windGustTimer == 0.0 {
				try world.setAmbientWind(baseWind)
			}
		} else {
			let wave = Float(0.65 * sin(simTime * 1.4))
			try world.setAmbientWind(Vec3f(x: baseWind.x + wave, y: baseWind.y, z: baseWind.z + 0.35 * Float(cos(simTime * 0.9))))
		}

		try world.step(dt: preferredDt, substeps: preferredSubsteps)
		simTime += preferredDt
		stepCount += 1

		// Continuously sample parachute slowdown relative to vacuum freefall so later reads stay meaningful.
		let freefallY = max(0.28, payloadStartY - 0.5 * 9.80665 * simTime * simTime)
		if let pose = try? world.bodyPose(parachutePayloadBody) {
			let actualY = pose.position.toSIMD3Double().y
			let lag = actualY - freefallY
			if lag > maxParachuteLagMeters {
				maxParachuteLagMeters = lag
			}
		}
	}

	public func triggerPrimaryAction() throws {
		// Strike the ductile FEM bar with an impulse sphere and trigger a strong wind gust.
		try world.applyFemImpulseSphere(
			femBar,
			localCenter: Vec3f(x: 0.0, y: 0.35, z: 0.0),
			radius: 0.85,
			impulse: Vec3f(x: 180.0, y: -420.0, z: 60.0)
		)
		try world.applyImpulse(femHammerBody, impulse: Vec3d(x: 0.0, y: -900.0, z: 0.0))
		windGustTimer = 1.2
		try world.setAmbientWind(Vec3f(x: 11.5, y: 1.8, z: 2.5))
		// Add a gentle downward pulse on the bottom hem of the tearing sailcloth.
		let tearBottomStart: UInt32 = 8 * 9
		for v in tearBottomStart..<(tearBottomStart + 9) {
			try? world.applySoftImpulse(tearCloth, vertex: v, impulse: Vec3f(x: 0.0, y: -18.0, z: 0.0))
		}
	}

	/// Adjusts the rest length of every unilateral parachute shroud tether.
	public func reelParachuteShrouds(to newLength: Float) throws {
		guard !shroudsReleased else { return }
		let clamped = max(1.0, min(newLength, 5.0))
		for i in 0..<shroudVertices.count {
			try world.setSoftTetherLength(parachuteCanopy, pinIndex: UInt32(i), newRestLength: clamped)
		}
		currentShroudLength = clamped
	}

	/// Detaches all parachute shroud tethers from the descending payload.
	@discardableResult
	public func releaseParachuteShrouds() throws -> UInt32 {
		let removed = try world.detachSoftPins(parachuteCanopy, from: parachutePayloadBody)
		shroudsReleased = true
		return removed
	}

	public func makeFrameDescriptor() -> Metal4FrameDescriptor {
		var dynamicMeshes: [Metal4DynamicMeshSubmission] = []
		var polylines: [Metal4PolylineSubmission] = []
		var debugLines: [Metal4DebugLine] = []

		// 1. Ductile FEM bar shaded smoothly from steel-blue to amber/crimson by local displacement & strain.
		if let femOrig = try? world.femOrigin(femBar),
		   let femVerts = try? world.femVertices(femBar),
		   !femVerts.isEmpty {
			let stats = try? world.femStats(femBar)
			let strainBoost = min(max((stats?.maxPlasticStrain ?? 0.0) * 2.5, 0.0), 1.0)
			var colors = [SIMD4<Float>]()
			colors.reserveCapacity(femVerts.count)
			for i in 0..<femVerts.count {
				let v = femVerts[i].simd
				let disp = i < femRestVertices.count ? simd_length(v - femRestVertices[i].simd) : 0.0
				let heat = min(max(disp * 2.4 + strainBoost * 0.35, 0.0), 1.0)
				let cool = SIMD4<Float>(0.22, 0.56, 0.86, 1.0)
				let warm = SIMD4<Float>(0.96, 0.34, 0.14, 1.0)
				colors.append(cool * (1.0 - heat) + warm * heat)
			}
			dynamicMeshes.append(Metal4DynamicMeshSubmission(
				origin: femOrig,
				vertices: femVerts.map(\.simd),
				indices: femSurfaceIndices,
				baseColor: SIMD4<Float>(0.45, 0.65, 0.88, 1.0),
				vertexColors: colors
			))
		}

		// 2. Tearing XPBD sailcloth: filter surface triangles against live non-torn edges so rips open cleanly.
		if let tOrig = try? world.softOrigin(tearCloth),
		   let tVerts = try? world.softVertices(tearCloth),
		   !tVerts.isEmpty {
			let tSimd = tVerts.map(\.simd)
			let liveEdges = (try? world.softEdgeIndices(tearCloth)) ?? []
			let intactTris = Self.filterIntactTriangles(
				triangles: tearTriIndices,
				liveEdgePairs: liveEdges,
				vertices: tSimd,
				maxEdgeLength: 1.05
			)
			if !intactTris.isEmpty {
				dynamicMeshes.append(Metal4DynamicMeshSubmission(
					origin: tOrig,
					vertices: tSimd,
					indices: intactTris,
					baseColor: SIMD4<Float>(0.68, 0.22, 0.28, 1.0)
				))
			}
			if !liveEdges.isEmpty {
				polylines.append(Metal4PolylineSubmission(
					origin: tOrig,
					vertices: tSimd,
					edgeIndices: liveEdges,
					color: SIMD4<Float>(1.0, 0.82, 0.32, 1.0)
				))
			}
		}

		// 3. Adiabatic gas membrane.
		if let gOrig = try? world.softOrigin(gasMembrane),
		   let gVerts = try? world.softVertices(gasMembrane),
		   !gVerts.isEmpty {
			dynamicMeshes.append(Metal4DynamicMeshSubmission(
				origin: gOrig,
				vertices: gVerts.map(\.simd),
				indices: gasTriIndices,
				baseColor: SIMD4<Float>(0.24, 0.78, 0.76, 1.0)
			))
		}

		// 4. Parachute canopy + shroud debug lines to payload.
		if let pOrig = try? world.softOrigin(parachuteCanopy),
		   let pVerts = try? world.softVertices(parachuteCanopy),
		   !pVerts.isEmpty {
			let pSimd = pVerts.map(\.simd)
			dynamicMeshes.append(Metal4DynamicMeshSubmission(
				origin: pOrig,
				vertices: pSimd,
				indices: parachuteTriIndices,
				baseColor: SIMD4<Float>(0.94, 0.56, 0.22, 1.0)
			))
			if !shroudsReleased, let payloadPose = try? world.bodyPose(parachutePayloadBody) {
				let pRel: SIMD3<Float> = pOrig.relativeOffset(from: camera.origin)
				let bodyRel: SIMD3<Float> = payloadPose.position.relativeOffset(from: camera.origin)
				let q = simd_quatf(
					ix: Float(payloadPose.rotation.x), iy: Float(payloadPose.rotation.y),
					iz: Float(payloadPose.rotation.z), r: Float(payloadPose.rotation.w)
				)
				for i in 0..<shroudVertices.count {
					let vi = Int(shroudVertices[i])
					guard vi < pSimd.count else { continue }
					let start = pRel + pSimd[vi]
					let end = bodyRel + q.act(shroudLocalAnchors[i].simd)
					debugLines.append(Metal4DebugLine(start: start, end: end, color: SIMD4<Float>(0.95, 0.96, 0.80, 0.92)))
				}
			}
		}

		// 5. Cosserat strand hair polylines.
		if let hOrig = try? world.hairOrigin(hairBundle),
		   let hVerts = try? world.hairVertices(hairBundle),
		   !hVerts.isEmpty {
			polylines.append(Metal4PolylineSubmission(
				origin: hOrig,
				vertices: hVerts.map(\.simd),
				strandOffsets: hairStrandOffsets,
				color: SIMD4<Float>(0.96, 0.78, 0.36, 1.0)
			))
		}

		// 6. Crater rim indicator ring on the mini-Moon north pole.
		let poleRel: SIMD3<Float> = moonCraterPole.relativeOffset(from: camera.origin)
		let ringSegments = 24
		let ringR: Float = 2.1
		let ringColor = SIMD4<Float>(0.32, 0.92, 1.0, 0.95)
		for i in 0..<ringSegments {
			let a0 = (Float(i) / Float(ringSegments)) * 2.0 * Float.pi
			let a1 = (Float(i + 1) / Float(ringSegments)) * 2.0 * Float.pi
			let p0 = poleRel + SIMD3<Float>(cos(a0) * ringR, 0.15, sin(a0) * ringR)
			let p1 = poleRel + SIMD3<Float>(cos(a1) * ringR, 0.15, sin(a1) * ringR)
			debugLines.append(Metal4DebugLine(start: p0, end: p1, color: ringColor))
		}

		return Metal4FrameDescriptor(
			camera: camera,
			clearColor: SIMD4<Double>(0.05, 0.07, 0.11, 1.0),
			dynamicMeshes: dynamicMeshes,
			polylines: polylines,
			debugLines: debugLines,
			timeSeconds: Float(simTime)
		)
	}

	public func liveMetrics() -> [ExemplarMetric] {
		let stats = try? world.femStats(femBar)
		let torn = world.softTornEdgeCount(tearCloth)
		let craterAlt = (try? world.sampleSphericalTerrainAltitude(miniMoonTerrain, at: moonCraterPole)) ?? 0.0
		let payloadY = (try? world.bodyPose(parachutePayloadBody).position.toSIMD3Double().y) ?? 0.0
		return [
			ExemplarMetric("FEM Tets", "\(stats?.tetCount ?? 0)"),
			ExemplarMetric("Max Plastic Strain", boilFormat(Double(stats?.maxPlasticStrain ?? 0.0), decimals: 3)),
			ExemplarMetric("Torn Cloth Edges", "\(torn)"),
			ExemplarMetric("Payload Y / Lag", "\(boilFormat(payloadY)) / +\(boilFormat(maxParachuteLagMeters)) m"),
			ExemplarMetric("Moon Crater Alt", "\(boilFormat(craterAlt, decimals: 3)) m"),
			ExemplarMetric("Shroud Length", shroudsReleased ? "released" : "\(boilFormat(Double(currentShroudLength))) m"),
		]
	}

	public func verifyInvariants() -> ExemplarVerificationResult {
		let stats = try? world.femStats(femBar)
		let tetCount = stats?.tetCount ?? 0
		let maxPlastic = stats?.maxPlasticStrain ?? 0.0
		let tornEdges = world.softTornEdgeCount(tearCloth)
		let hairVerts = (try? world.hairVertices(hairBundle)) ?? []
		let hairFinite = !hairVerts.isEmpty && hairVerts.allSatisfy { v in
			let s = v.simd
			return s.x.isFinite && s.y.isFinite && s.z.isFinite && simd_length(s) < 25.0
		}
		let craterAlt = (try? world.sampleSphericalTerrainAltitude(miniMoonTerrain, at: moonCraterPole)) ?? 0.0

		let femOk = tetCount > 0 && maxPlastic > 0.02
		let tearOk = tornEdges > 0
		let chuteOk = maxParachuteLagMeters > 0.15
		// sampleSphericalTerrainAltitude returns (r - surfaceRadius), so a carved crater pole has positive altitude > 0.
		let craterDepression = craterAlt - moonCraterAltBefore
		let moonOk = craterDepression > 0.05
		let passed = femOk && tearOk && chuteOk && hairFinite && moonOk

		var failures: [String] = []
		if !femOk { failures.append("fem(tets=\(tetCount), strain=\(maxPlastic))") }
		if !tearOk { failures.append("tornEdges=\(tornEdges)") }
		if !chuteOk { failures.append("chuteLag=\(maxParachuteLagMeters)") }
		if !hairFinite { failures.append("hairVertsInvalid") }
		if !moonOk { failures.append("craterDepression=\(craterDepression)") }

		let summary = passed
			? "All continuum invariants verified (FEM strain \(boilFormat(Double(maxPlastic), decimals: 3)), \(tornEdges) torn edges, crater -\(boilFormat(craterDepression, decimals: 3)) m)"
			: "Continuum check failed: \(failures.joined(separator: ", "))"

		return ExemplarVerificationResult(passed: passed, summary: summary, metrics: liveMetrics())
	}

	private static func filterIntactTriangles(
		triangles: [UInt32],
		liveEdgePairs: [UInt32],
		vertices: [SIMD3<Float>],
		maxEdgeLength: Float
	) -> [UInt32] {
		var liveEdgeSet = Set<UInt64>()
		liveEdgeSet.reserveCapacity(liveEdgePairs.count / 2)
		var e = 0
		while e + 1 < liveEdgePairs.count {
			let a = liveEdgePairs[e]
			let b = liveEdgePairs[e + 1]
			let key = (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
			liveEdgeSet.insert(key)
			e += 2
		}
		let maxLenSq = maxEdgeLength * maxEdgeLength
		var out: [UInt32] = []
		out.reserveCapacity(triangles.count)
		var i = 0
		while i + 2 < triangles.count {
			let i0 = triangles[i]
			let i1 = triangles[i + 1]
			let i2 = triangles[i + 2]
			let k01 = (UInt64(min(i0, i1)) << 32) | UInt64(max(i0, i1))
			let k12 = (UInt64(min(i1, i2)) << 32) | UInt64(max(i1, i2))
			let k20 = (UInt64(min(i2, i0)) << 32) | UInt64(max(i2, i0))
			if liveEdgeSet.contains(k01) && liveEdgeSet.contains(k12) && liveEdgeSet.contains(k20) {
				let a = Int(i0), b = Int(i1), c = Int(i2)
				if a < vertices.count && b < vertices.count && c < vertices.count {
					if simd_length_squared(vertices[a] - vertices[b]) <= maxLenSq
						&& simd_length_squared(vertices[b] - vertices[c]) <= maxLenSq
						&& simd_length_squared(vertices[c] - vertices[a]) <= maxLenSq {
						out.append(i0)
						out.append(i1)
						out.append(i2)
					}
				}
			}
			i += 3
		}
		return out
	}
}

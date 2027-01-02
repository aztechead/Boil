// Boil Physics Engine — Skill Example: Ductile FEM, Tearing Cloth & Cosserat Hair Rendering
// SPDX-License-Identifier: MIT

import Boil
import BoilMetal4
import simd

/// Creates a ductile FEM bar, tearing cloth, and strand hair with head collider, steps them,
/// and extracts live origin-relative geometry into Metal 4 dynamic mesh & polyline submissions.
public func buildSoftFemHairFrame() throws -> Metal4FrameDescriptor {
	let world = try BoilWorld(desc: WorldDesc(
		maxBodies: 256,
		maxContacts: 1_024,
		powerProfile: .balanced,
		enableMetalGPU: false
	))

	// Ductile FEM box: `floorY` is LOCAL to `femOrigin.y` (world floor at 2.0 - 2.0 = 0.0).
	let fem = try world.createFemBox(
		origin: WorldPos.meters(-2.5, 2.0, 0.0),
		nx: 6, ny: 3, nz: 3,
		halfExtents: Vec3f(x: 1.2, y: 0.35, z: 0.35),
		desc: FemSolidDesc(
			youngsModulusPa: 1.5e6,
			yieldStressPa: 4.5e4,
			substeps: 6,
			hasFloor: true,
			floorY: -2.0,
			pinMinX: true
		)
	)
	let femIndices = try world.femSurfaceTriangleIndices(fem)

	// Tearing cloth: `setSoftFloor` is also LOCAL to `clothOrigin.y` (world floor at 4.0 - 4.0 = 0.0).
	let cloth = try world.createCloth(
		origin: WorldPos.meters(1.2, 4.0, 0.0),
		nx: 9, nz: 9,
		spacing: 0.25,
		totalMass: 1.2,
		pinTopCorners: true,
		horizontalXZ: false
	)
	try world.setSoftFloor(cloth, enabled: true, floorY: -4.0)
	try world.setSoftTearStrain(cloth, breakStrain: 0.35)

	// Hair strands draped over a local spherical head collider.
	let hair = try world.createHairGrid(
		origin: WorldPos.meters(4.2, 2.6, 0.0),
		strandCount: 16,
		vertsPerStrand: 10,
		segmentLength: 0.14,
		massPerVertex: 0.015
	)
	try world.setHairHeadCollider(hair, localCenter: Vec3f(x: 0.0, y: -0.42, z: 0.0), radius: 0.40)
	let hairOffsets = try world.hairStrandOffsets(hair)

	try world.applyFemImpulseSphere(
		fem,
		localCenter: Vec3f(x: 0.6, y: 0.1, z: 0.0),
		radius: 0.7,
		impulse: Vec3f(x: 0.0, y: -220.0, z: 0.0)
	)
	try world.applySoftImpulse(cloth, vertex: 8 * 9 + 4, impulse: Vec3f(x: 0.0, y: -32.0, z: 10.0))

	for _ in 0..<30 {
		try world.step(dt: 1.0 / 60.0, substeps: 2)
	}

	// Re-query recentered origins every frame before building Metal 4 submissions.
	let femMesh = Metal4DynamicMeshSubmission(
		origin: try world.femOrigin(fem),
		vertices: try world.femVertices(fem).map(\.simd),
		indices: femIndices,
		baseColor: SIMD4<Float>(0.88, 0.46, 0.24, 1.0)
	)
	let clothEdges = Metal4PolylineSubmission(
		origin: try world.softOrigin(cloth),
		vertices: try world.softVertices(cloth).map(\.simd),
		edgeIndices: try world.softEdgeIndices(cloth),
		color: SIMD4<Float>(0.42, 0.80, 0.96, 1.0)
	)
	let hairStrands = Metal4PolylineSubmission(
		origin: try world.hairOrigin(hair),
		vertices: try world.hairVertices(hair).map(\.simd),
		strandOffsets: hairOffsets,
		color: SIMD4<Float>(0.94, 0.82, 0.46, 1.0)
	)

	let camera = FloatingOriginCamera(origin: WorldPos.meters(0.8, 2.2, 0.0), yaw: 0.25, pitch: 0.22, distance: 12.5)
	return Metal4FrameDescriptor(
		camera: camera,
		dynamicMeshes: [femMesh],
		polylines: [clothEdges, hairStrands],
		timeSeconds: 0.5
	)
}

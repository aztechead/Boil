// Boil Physics Engine — Skill Example: Interstellar Floating-Origin, J2 Orbit & Relativity
// SPDX-License-Identifier: MIT

import Boil
import BoilMetal4
import Foundation
import simd

public struct FloatingOriginSpaceResult: Sendable {
	public let frame: Metal4FrameDescriptor
	public let rayHit: RayHit
	public let probeProperTime: Double
	public let satOffsetAfterThaw: SIMD3<Double>
}

/// Runs a J2 orbit, analytic Kepler rail warp, special relativity clock, and lock-free ray cast
/// anchored at `10^15 m` (`cellX = 244_140_625_000`) with a jitter-free floating-origin camera.
public func runFloatingOriginSpaceExample() throws -> FloatingOriginSpaceResult {
	let sectorOrigin = WorldPos(cellX: 244_140_625_000, cellY: 0, cellZ: 0) // 1.0e15 m
	let world = try BoilWorld(desc: WorldDesc(
		maxBodies: 256,
		maxContacts: 512,
		powerProfile: .balanced,
		enableMetalGPU: false,
		uniformGravity: .zero
	))

	// Enable special relativity (scaled c = 100 m/s for visible time dilation).
	try world.setRelativity(enabled: true, speedOfLightMps: 100.0)

	let planetRadius = 8.0
	let muGM = 3_200.0
	let j2 = 0.02
	let planetShape = try world.createSphereShape(radius: Float(planetRadius))
	let planet = try world.createBody(BodyDesc(
		shape: planetShape,
		position: sectorOrigin,
		motionType: .static
	))
	_ = try world.addGravitySourceEx(
		center: sectorOrigin,
		muGM: muGM,
		surfaceRadius: planetRadius,
		j2: j2,
		equatorialRadius: planetRadius,
		spinAxis: Vec3d(x: 0.0, y: 1.0, z: 0.0),
		ownerBody: planet
	)

	let orbitR = 16.0
	let satSpeed = sqrt(muGM / orbitR) * (1.0 + 0.75 * j2 * pow(planetRadius / orbitR, 2.0))
	let satShape = try world.createSphereShape(radius: 0.5)
	let sat = try world.createBody(BodyDesc(
		shape: satShape,
		position: sectorOrigin.translated(by: SIMD3<Double>(orbitR, 0.0, 0.0)),
		linearVelocity: Vec3d(x: 0.0, y: 0.0, z: satSpeed),
		motionType: .dynamic,
		mass: 1.0,
		linearDamping: 0.0,
		angularDamping: 0.0
	))
	try world.setBodyCanSleep(sat, canSleep: false)

	let probeShape = try world.createCapsuleShape(halfHeight: 0.8, radius: 0.35)
	let probe = try world.createBody(BodyDesc(
		shape: probeShape,
		position: sectorOrigin.translated(by: SIMD3<Double>(-20.0, 6.0, 0.0)),
		linearVelocity: Vec3d(x: 80.0, y: 0.0, z: 0.0), // 0.80 c
		motionType: .dynamic,
		motionQuality: .linearCast,
		mass: 5.0,
		linearDamping: 0.0,
		angularDamping: 0.0
	))
	try world.setBodyCanSleep(probe, canSleep: false)
	world.optimizeBroadphase()

	let rayOrigin = sectorOrigin.translated(by: SIMD3<Double>(0.0, 0.0, 30.0))
	let rayHit = try world.rayCast(origin: rayOrigin, direction: Vec3d(x: 0.0, y: 0.0, z: -1.0), maxDistance: 60.0)

	for _ in 0..<60 {
		try world.step(dt: 1.0 / 60.0, substeps: 1)
	}

	// Freeze satellite onto analytic Kepler rails, fast-forward 10 s, then thaw back into physics.
	let frozen = try world.freezeToOrbitalRails(sat, primaryPos: sectorOrigin, primaryVel: .zero)
	try world.thawFromOrbitalRails(sat, state: frozen, dt: 10.0, muGM: muGM, primaryPosEnd: sectorOrigin, primaryVelEnd: .zero)

	let satPose = try world.bodyPose(sat)
	let satRel: SIMD3<Double> = satPose.position.relativeOffset(from: sectorOrigin)
	let properTime = try world.bodyProperTime(probe)

	let camera = FloatingOriginCamera(origin: sectorOrigin, yaw: 0.45, pitch: 0.32, distance: 42.0)
	let frame = Metal4FrameDescriptor(camera: camera, timeSeconds: 1.0)
	return FloatingOriginSpaceResult(frame: frame, rayHit: rayHit, probeProperTime: properTime, satOffsetAfterThaw: satRel)
}

// Boil Physics Engine — Skill Example: Terrain Edit Log, Direct 3D GPU Water & BCK1 v5 Checkpoint
// SPDX-License-Identifier: MIT

import Boil
import BoilMetal4
import Foundation
import simd

public struct TerrainWaterSyncResult: Sendable {
	public let capture: Metal4OffscreenCapture
	public let crater: CraterReport
	public let excavatedTunnelM3: Double
	public let editLogBytes: Int
	public let editLogReplayMatched: Bool
	public let checkpointBytes: Int
	public let hashMatched: Bool
	public let using3DGpuWater: Bool
	public let directVelocityByteLength: UInt64
}

/// Builds deformable terrain with an attached SDF layer and power-gated 3D Metal 4 water,
/// opts into same-device bidirectional `MTLSharedEvent` GPU handoff for direct 3D FP16 water
/// velocity shading, verifies `exportTerrainEditLog`/`replayTerrainEditLog`, and round-trips BCK1 v5.
@available(macOS 26.0, iOS 26.0, *)
public func runTerrainWaterGpuSyncExample(
	preferredProfile: PowerProfile = .balanced,
	width: Int = 320,
	height: Int = 180
) throws -> TerrainWaterSyncResult {
	let metallibPath = BoilMetallibLocator.locate()
	let effectiveProfile = Metal4PowerCoordinator.recommendedProfile(preferred: preferredProfile)
	let allow3D = Metal4PowerCoordinator.allows3DGpuWater(for: effectiveProfile) && (metallibPath != nil)

	let world = try BoilWorld(desc: WorldDesc(
		maxBodies: 1_024,
		maxContacts: 4_096,
		powerProfile: effectiveProfile,
		enableMetalGPU: metallibPath != nil,
		gpuRenderActive: true,
		metallibPath: metallibPath
	))
	_ = Metal4PowerCoordinator.apply(to: world, gpuRenderActive: true, preferredProfile: preferredProfile)

	// Opt into same-device async GPU stepping only because we shade directly from 3D FP16 water velocity.
	let context = try Metal4DeviceContext(world: world, label: "TerrainWaterGpuSync")
	let renderer = try Metal4SceneRenderer(context: context)
	if allow3D && context.matchesWorldDevice(world) {
		try world.setAsyncGpuStep(true)
	}

	let terrainOrigin = WorldPos.meters(-16.0, 0.0, -16.0)
	let terrainDesc = TerrainDesc(
		origin: terrainOrigin,
		width: 65,
		height: 65,
		cellScale: Vec3f(x: 0.5, y: 1.0, z: 0.5),
		deformable: true,
		attachSdfLayer: true,
		sdfVoxelSize: 0.25,
		craterEnergyThresholdJ: 50.0
	)
	let terrain = try world.createTerrainEx(terrainDesc)
	let craterPoint = WorldPos.meters(-2.0, 0.0, 0.0)
	let crater = try world.applyTerrainCrater(
		terrain,
		worldPoint: craterPoint,
		kineticEnergyJ: 5.0e4,
		footprintRadius: 2.0
	)
	let tunnelVol = try world.carveTerrainTunnel(
		terrain,
		start: WorldPos.meters(2.0, -0.8, -3.0),
		end: WorldPos.meters(2.0, -0.8, 3.0),
		radius: 0.9
	)

	// Export & replay deterministic terrain edits onto a fresh twin terrain.
	let editLog: Data = try world.exportTerrainEditLog(terrain)
	let replayTerrain = try world.createTerrainEx(terrainDesc)
	if !editLog.isEmpty {
		try world.replayTerrainEditLog(replayTerrain, data: editLog)
	}
	let originalDepth = try world.sampleTerrainHeight(terrain, at: craterPoint)
	let replayedDepth = try world.sampleTerrainHeight(replayTerrain, at: craterPoint)
	let editLogReplayMatched = abs(originalDepth - replayedDepth) < 1.0e-5

	// Shallow water grid is centered around `origin` in XZ.
	let water = try world.createWater(
		origin: WorldPos.meters(0.0, -1.2, 0.0),
		cellSize: 0.5,
		dimX: 64,
		dimY: 32,
		dimZ: 64,
		surfaceY: 0.0,
		density: 1000.0,
		enable3DGPU: allow3D
	)
	try world.setWaterAutoAddedMass(water, enabled: true)
	world.optimizeBroadphase()

	for _ in 0..<20 {
		try world.step(dt: 1.0 / 60.0, substeps: 2)
	}

	// Acquire the native zero-copy 3D FP16 water velocity buffer (Swift ARC takes ownership via takeRetainedValue).
	var directVelocityByteLength: UInt64 = 0
	if allow3D && context.matchesWorldDevice(world),
		let gpuVel = try? Metal4DomainGpuBuffer.acquire(from: world, kind: .water3DVelocity, handle: water),
		gpuVel.gpuReady
	{
		directVelocityByteLength = gpuVel.byteLength
	}

	// Render offscreen: renderer waits on Boil's MTLSharedEvent and records the reverse read fence automatically.
	let camera = FloatingOriginCamera(origin: .origin, yaw: 0.72, pitch: 0.45, distance: 26.0)
	let frame = Metal4FrameDescriptor(
		camera: camera,
		terrains: [Metal4TerrainOverlay(terrainHandle: terrain)],
		waters: [Metal4WaterOverlay(waterHandle: water, useDirect3DGpuVelocity: allow3D)],
		timeSeconds: Float(20.0 / 60.0)
	)
	let capture = try renderer.renderOffscreen(world: world, frame: frame, width: width, height: height)

	// BCK1 v5 checkpoint round-trip (auto-waits for pending async GPU work & external read fence).
	let checkpoint = try world.exportCheckpoint()
	let savedHash = world.stateHash
	for _ in 0..<10 {
		try world.step(dt: 1.0 / 60.0, substeps: 2)
	}
	try world.importCheckpoint(checkpoint)
	let hashMatched = (world.stateHash == savedHash)

	return TerrainWaterSyncResult(
		capture: capture,
		crater: crater,
		excavatedTunnelM3: tunnelVol,
		editLogBytes: editLog.count,
		editLogReplayMatched: editLogReplayMatched,
		checkpointBytes: checkpoint.count,
		hashMatched: hashMatched,
		using3DGpuWater: allow3D,
		directVelocityByteLength: directVelocityByteLength
	)
}

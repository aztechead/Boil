// Boil Physics Engine — Swift 6 Terrain, Spherical Planets, Water/Buoyancy & Atmosphere/Aerodynamics
// SPDX-License-Identifier: MIT

import BoilC
import Foundation

/// Result of applying a crater impact mirroring `BoilCraterReport`.
public struct CraterReport: Sendable {
	public let deformed: Bool
	public let radius: Float
	public let depth: Float
	public let excavatedVolume: Double
	public let rimVolume: Double
	public let dirtyTiles: UInt32
	public let newRevision: UInt64

	init(_ c: BoilCraterReport) {
		self.deformed = c.deformed
		self.radius = c.radius
		self.depth = c.depth
		self.excavatedVolume = c.excavated_volume
		self.rimVolume = c.rim_volume
		self.dirtyTiles = c.dirty_tiles
		self.newRevision = c.new_revision
	}
}

/// Extended terrain creation descriptor mirroring `BoilTerrainDesc`.
public struct TerrainDesc: Sendable {
	public var origin: WorldPos
	public var width: UInt32
	public var height: UInt32
	public var cellScale: Vec3f
	public var initialHeights: [Float]?
	public var materialId: UInt32
	public var deformable: Bool
	public var attachSdfLayer: Bool
	public var sdfVoxelSize: Float
	public var craterEnergyThresholdJ: Float

	public init(
		origin: WorldPos = .origin,
		width: UInt32,
		height: UInt32,
		cellScale: Vec3f = Vec3f(x: 1, y: 1, z: 1),
		initialHeights: [Float]? = nil,
		materialId: UInt32 = 0,
		deformable: Bool = true,
		attachSdfLayer: Bool = false,
		sdfVoxelSize: Float = 0.25,
		craterEnergyThresholdJ: Float = 50.0
	) {
		self.origin = origin
		self.width = width
		self.height = height
		self.cellScale = cellScale
		self.initialHeights = initialHeights
		self.materialId = materialId
		self.deformable = deformable
		self.attachSdfLayer = attachSdfLayer
		self.sdfVoxelSize = sdfVoxelSize
		self.craterEnergyThresholdJ = craterEnergyThresholdJ
	}
}

/// Rocket plume soil/water impingement report mirroring `BoilPlumeScourReport`.
public struct PlumeScourReport: Sendable {
	public let hit: Bool
	public let hitWater: Bool
	public let impactPoint: WorldPos
	public let impactDistanceMeters: Float
	public let impingementPressurePa: Float
	public let submergedDepthMeters: Float
	public let sprayFluxKgS: Float
	public let erodedVolumeM3: Float

	init(_ c: BoilPlumeScourReport) {
		self.hit = c.hit
		self.hitWater = c.hit_water
		self.impactPoint = WorldPos(c.impact_point)
		self.impactDistanceMeters = c.impact_distance_m
		self.impingementPressurePa = c.impingement_pressure_pa
		self.submergedDepthMeters = c.submerged_depth_m
		self.sprayFluxKgS = c.spray_flux_kg_s
		self.erodedVolumeM3 = c.eroded_volume_m3
	}
}

/// Water query sample mirroring `BoilWaterSample`.
public struct WaterSample: Sendable {
	public let surfaceY: Float
	public let depth: Float
	public let velocity: Vec3f
	public let pressure: Float
	public let submerged: Bool

	init(_ c: BoilWaterSample) {
		self.surfaceY = c.surface_y
		self.depth = c.depth
		self.velocity = Vec3f(c.velocity)
		self.pressure = c.pressure
		self.submerged = c.submerged
	}
}

/// Extended water volume descriptor mirroring `BoilWaterDescEx`.
public struct WaterDescEx: Sendable, Equatable {
	public var origin: WorldPos
	public var cellSize: Float
	public var dimX: UInt32
	public var dimY: UInt32
	public var dimZ: UInt32
	public var surfaceY: Float
	public var restDepth: Float
	public var density: Float
	public var viscosity: Float
	public var enable3DGPU: Bool
	public var autoAddedMass: Bool

	public init(
		origin: WorldPos? = nil,
		cellSize: Float? = nil,
		dimX: UInt32? = nil,
		dimY: UInt32? = nil,
		dimZ: UInt32? = nil,
		surfaceY: Float? = nil,
		restDepth: Float? = nil,
		density: Float? = nil,
		viscosity: Float? = nil,
		enable3DGPU: Bool? = nil,
		autoAddedMass: Bool? = nil
	) {
		let d = boil_water_desc_ex_default()
		self.origin = origin ?? WorldPos(d.origin)
		self.cellSize = cellSize ?? d.cell_size
		self.dimX = dimX ?? d.dim_x
		self.dimY = dimY ?? d.dim_y
		self.dimZ = dimZ ?? d.dim_z
		self.surfaceY = surfaceY ?? d.surface_y
		self.restDepth = restDepth ?? d.rest_depth
		self.density = density ?? d.density
		self.viscosity = viscosity ?? d.viscosity
		self.enable3DGPU = enable3DGPU ?? d.enable_3d_gpu
		self.autoAddedMass = autoAddedMass ?? d.auto_added_mass
	}

	var raw: BoilWaterDescEx {
		var c = boil_water_desc_ex_default()
		c.origin = origin.raw
		c.cell_size = cellSize
		c.dim_x = dimX
		c.dim_y = dimY
		c.dim_z = dimZ
		c.surface_y = surfaceY
		c.rest_depth = restDepth
		c.density = density
		c.viscosity = viscosity
		c.enable_3d_gpu = enable3DGPU
		c.auto_added_mass = autoAddedMass
		return c
	}
}

/// Extended water query sample including absolute pressure mirroring `BoilWaterSampleEx`.
public struct WaterSampleEx: Sendable, Equatable {
	public let surfaceY: Float
	public let depth: Float
	public let velocity: Vec3f
	public let pressure: Float
	public let pressurePa: Float
	public let submerged: Bool

	public init(
		surfaceY: Float,
		depth: Float,
		velocity: Vec3f,
		pressure: Float,
		pressurePa: Float,
		submerged: Bool
	) {
		self.surfaceY = surfaceY
		self.depth = depth
		self.velocity = velocity
		self.pressure = pressure
		self.pressurePa = pressurePa
		self.submerged = submerged
	}

	init(_ c: BoilWaterSampleEx) {
		self.init(
			surfaceY: c.surface_y,
			depth: c.depth,
			velocity: Vec3f(c.velocity),
			pressure: c.pressure,
			pressurePa: c.pressure_pa,
			submerged: c.submerged
		)
	}
}

/// Atmospheric sample mirroring `BoilAirSample`.
public struct AirSample: Sendable {
	public let altitude: Double
	public let density: Float
	public let pressure: Float
	public let speedOfSound: Float
	public let windVelocity: Vec3f

	init(_ c: BoilAirSample) {
		self.altitude = c.altitude
		self.density = c.density
		self.pressure = c.pressure
		self.speedOfSound = c.speed_of_sound
		self.windVelocity = Vec3f(c.wind_velocity)
	}
}

/// Extended atmospheric sample including temperature mirroring `BoilAirSampleEx`.
public struct AirSampleEx: Sendable, Equatable {
	public let altitude: Double
	public let density: Float
	public let pressure: Float
	public let speedOfSound: Float
	public let temperatureK: Float
	public let windVelocity: Vec3f

	public init(
		altitude: Double,
		density: Float,
		pressure: Float,
		speedOfSound: Float,
		temperatureK: Float,
		windVelocity: Vec3f
	) {
		self.altitude = altitude
		self.density = density
		self.pressure = pressure
		self.speedOfSound = speedOfSound
		self.temperatureK = temperatureK
		self.windVelocity = windVelocity
	}

	init(_ c: BoilAirSampleEx) {
		self.init(
			altitude: c.altitude,
			density: c.density,
			pressure: c.pressure,
			speedOfSound: c.speed_of_sound,
			temperatureK: c.temperature_k,
			windVelocity: Vec3f(c.wind_velocity)
		)
	}
}

/// Atmospheric stratification profile mirroring `boil::fluid::AtmosphereModel`.
public enum AtmosphereModel: UInt8, Sendable {
	case legacyExponential = 0
	case exponentialIdealGas = 1
	case hydrostaticLapse = 2
}

/// Extended atmosphere descriptor mirroring `BoilAtmosphereDesc`.
public struct AtmosphereDesc: Sendable {
	public var spherical: Bool
	public var planetCenter: WorldPos
	public var planetRadius: Double
	public var seaLevelY: Double
	public var seaLevelDensity: Double
	public var scaleHeight: Double
	public var vacuumCutoffAltitude: Double
	public var ambientWind: Vec3f
	public var enable3DWakeGrid: Bool
	public var wakeOrigin: WorldPos
	public var wakeCellSize: Float
	public var wakeDim: UInt32

	public init(
		spherical: Bool = false,
		planetCenter: WorldPos = .origin,
		planetRadius: Double = 6_371_000.0,
		seaLevelY: Double = 0.0,
		seaLevelDensity: Double = 1.225,
		scaleHeight: Double = 8_500.0,
		vacuumCutoffAltitude: Double = 120_000.0,
		ambientWind: Vec3f = .zero,
		enable3DWakeGrid: Bool = false,
		wakeOrigin: WorldPos = .origin,
		wakeCellSize: Float = 2.0,
		wakeDim: UInt32 = 64
	) {
		self.spherical = spherical
		self.planetCenter = planetCenter
		self.planetRadius = planetRadius
		self.seaLevelY = seaLevelY
		self.seaLevelDensity = seaLevelDensity
		self.scaleHeight = scaleHeight
		self.vacuumCutoffAltitude = vacuumCutoffAltitude
		self.ambientWind = ambientWind
		self.enable3DWakeGrid = enable3DWakeGrid
		self.wakeOrigin = wakeOrigin
		self.wakeCellSize = wakeCellSize
		self.wakeDim = wakeDim
	}

	var raw: BoilAtmosphereDesc {
		BoilAtmosphereDesc(
			spherical: spherical,
			planet_center: planetCenter.raw,
			planet_radius: planetRadius,
			sea_level_y: seaLevelY,
			sea_level_density: seaLevelDensity,
			scale_height: scaleHeight,
			vacuum_cutoff_altitude: vacuumCutoffAltitude,
			ambient_wind: ambientWind.raw,
			enable_3d_wake_grid: enable3DWakeGrid,
			wake_origin: wakeOrigin.raw,
			wake_cell_size: wakeCellSize,
			wake_dim: wakeDim
		)
	}
}

/// Extended lifting-surface descriptor mirroring `BoilAeroSurfaceExDesc`.
public struct AeroSurfaceExDesc: Sendable {
	public var body: Handle
	public var localCp: Vec3f
	public var localNormal: Vec3f
	public var localChord: Vec3f
	public var area: Float
	public var clSlope: Float
	public var stallAngleRad: Float
	public var cd0: Float
	public var aspectRatio: Float
	public var oswaldEfficiency: Float
	public var controlDeflectionRad: Float
	public var controlEffectiveness: Float
	public var cm0: Float
	public var chordLen: Float
	public var cdFlatPlate: Float
	public var alpha0Rad: Float
	public var cmq: Float
	public var clSlopeIsSection2D: Bool
	public var downwashSourceSurface: UInt32
	public var downwashFactor: Float

	public init(
		body: Handle,
		localCp: Vec3f = .zero,
		localNormal: Vec3f = Vec3f(x: 0, y: 1, z: 0),
		localChord: Vec3f = Vec3f(x: 1, y: 0, z: 0),
		area: Float = 1.0,
		clSlope: Float = 6.2831853,
		stallAngleRad: Float = 0.2617994,
		cd0: Float = 0.02,
		aspectRatio: Float = 6.0,
		oswaldEfficiency: Float = 0.85,
		controlDeflectionRad: Float = 0.0,
		controlEffectiveness: Float = 0.6,
		cm0: Float = 0.0,
		chordLen: Float = 1.0,
		cdFlatPlate: Float = 1.28,
		alpha0Rad: Float = 0.0,
		cmq: Float = 0.0,
		clSlopeIsSection2D: Bool = false,
		downwashSourceSurface: UInt32 = .max,
		downwashFactor: Float = 0.5
	) {
		self.body = body
		self.localCp = localCp
		self.localNormal = localNormal
		self.localChord = localChord
		self.area = area
		self.clSlope = clSlope
		self.stallAngleRad = stallAngleRad
		self.cd0 = cd0
		self.aspectRatio = aspectRatio
		self.oswaldEfficiency = oswaldEfficiency
		self.controlDeflectionRad = controlDeflectionRad
		self.controlEffectiveness = controlEffectiveness
		self.cm0 = cm0
		self.chordLen = chordLen
		self.cdFlatPlate = cdFlatPlate
		self.alpha0Rad = alpha0Rad
		self.cmq = cmq
		self.clSlopeIsSection2D = clSlopeIsSection2D
		self.downwashSourceSurface = downwashSourceSurface
		self.downwashFactor = downwashFactor
	}

	func toRaw() -> BoilAeroSurfaceExDesc {
		var c = boil_aero_surface_ex_desc_default()
		c.body = body.raw
		c.local_cp = localCp.raw
		c.local_normal = localNormal.raw
		c.local_chord = localChord.raw
		c.area = area
		c.cl_slope = clSlope
		c.stall_angle_rad = stallAngleRad
		c.cd0 = cd0
		c.aspect_ratio = aspectRatio
		c.oswald_efficiency = oswaldEfficiency
		c.control_deflection_rad = controlDeflectionRad
		c.control_effectiveness = controlEffectiveness
		c.cm0 = cm0
		c.chord_len = chordLen
		c.cd_flat_plate = cdFlatPlate
		c.alpha0_rad = alpha0Rad
		c.cmq = cmq
		c.cl_slope_is_section_2d = clSlopeIsSection2D
		c.downwash_source_surface = downwashSourceSurface
		c.downwash_factor = downwashFactor
		return c
	}
}

/// Per-surface aerodynamic force/coefficient diagnostics mirroring `BoilAeroSurfaceDiag`.
public struct AeroSurfaceDiag: Sendable {
	public let forceWorld: Vec3d
	public let liftWorld: Vec3d
	public let dragWorld: Vec3d
	public let cl: Float
	public let cd: Float
	public let aoaRad: Float
	public let qDyn: Float
	public let valid: Bool

	init(_ c: BoilAeroSurfaceDiag) {
		self.forceWorld = Vec3d(c.force_world)
		self.liftWorld = Vec3d(c.lift_world)
		self.dragWorld = Vec3d(c.drag_world)
		self.cl = c.cl
		self.cd = c.cd
		self.aoaRad = c.aoa_rad
		self.qDyn = c.q_dyn
		self.valid = c.valid
	}
}

/// Exact polyhedral submerged volume and center of buoyancy mirroring `BoilSubmergedVolumeReport`.
public struct SubmergedVolumeReport: Sendable {
	public let totalVolumeM3: Double
	public let submergedVolumeM3: Double
	public let centerOfBuoyancyRel: Vec3d

	init(_ c: BoilSubmergedVolumeReport) {
		self.totalVolumeM3 = c.total_volume_m3
		self.submergedVolumeM3 = c.submerged_volume_m3
		self.centerOfBuoyancyRel = Vec3d(c.center_of_buoyancy_rel)
	}
}

/// Planar terrain heightfield grid metadata mirroring `BoilTerrainGridInfo`.
public struct TerrainGridInfo: Sendable {
	public let origin: WorldPos
	public let cellScale: Vec3f
	public let width: UInt32
	public let height: UInt32
	public let revision: UInt64
	public let hasSdfLayer: Bool

	public var sampleCount: Int { Int(width) * Int(height) }

	init(_ c: BoilTerrainGridInfo) {
		self.origin = WorldPos(c.origin)
		self.cellScale = Vec3f(c.cell_scale)
		self.width = c.width
		self.height = c.height
		self.revision = c.revision
		self.hasSdfLayer = c.has_sdf_layer
	}
}

/// Water shallow-wave and 3D GPU grid metadata mirroring `BoilWaterGridInfo`.
public struct WaterGridInfo: Sendable {
	public let origin: WorldPos
	public let surfaceY: Float
	public let shallowOriginX: Float
	public let shallowOriginZ: Float
	public let cellSize: Float
	public let dimX: UInt32
	public let dimZ: UInt32
	public let active3DDimX: UInt32
	public let active3DDimY: UInt32
	public let active3DDimZ: UInt32
	public let gpu3DReady: Bool

	public var shallowSampleCount: Int { Int(dimX) * Int(dimZ) }

	init(_ c: BoilWaterGridInfo) {
		self.origin = WorldPos(c.origin)
		self.surfaceY = c.surface_y
		self.shallowOriginX = c.shallow_origin_x
		self.shallowOriginZ = c.shallow_origin_z
		self.cellSize = c.cell_size
		self.dimX = c.dim_x
		self.dimZ = c.dim_z
		self.active3DDimX = c.active_3d_dim_x
		self.active3DDimY = c.active_3d_dim_y
		self.active3DDimZ = c.active_3d_dim_z
		self.gpu3DReady = c.gpu_3d_ready
	}
}

public extension BoilWorld {
	// MARK: - Planar & Spherical Terrain

	func createTerrain(
		origin: WorldPos = .origin,
		width: UInt32,
		height: UInt32,
		cellScale: Vec3f = Vec3f(x: 1, y: 1, z: 1),
		initialHeights: [Float]? = nil,
		deformable: Bool = true
	) throws(BoilError) -> Handle {
		var h = BoilHandle()
		let st: BoilStatus
		if let heights = initialHeights {
			st = heights.withUnsafeBufferPointer { buf in
				boil_terrain_create(ptr, origin.raw, width, height, cellScale.raw, buf.baseAddress, deformable, &h)
			}
		} else {
			st = boil_terrain_create(ptr, origin.raw, width, height, cellScale.raw, nil, deformable, &h)
		}
		try BoilError.check(st)
		return Handle(h)
	}

	func createTerrainEx(_ desc: TerrainDesc) throws(BoilError) -> Handle {
		var h = BoilHandle()
		let st: BoilStatus
		if let heights = desc.initialHeights {
			st = heights.withUnsafeBufferPointer { buf in
				var c = BoilTerrainDesc(
					origin: desc.origin.raw,
					width: desc.width,
					height: desc.height,
					cell_scale: desc.cellScale.raw,
					initial_heights: buf.baseAddress,
					material_id: desc.materialId,
					deformable: desc.deformable,
					attach_sdf_layer: desc.attachSdfLayer,
					sdf_voxel_size: desc.sdfVoxelSize,
					crater_energy_threshold_j: desc.craterEnergyThresholdJ
				)
				return boil_terrain_create_ex(ptr, &c, &h)
			}
		} else {
			var c = BoilTerrainDesc(
				origin: desc.origin.raw,
				width: desc.width,
				height: desc.height,
				cell_scale: desc.cellScale.raw,
				initial_heights: nil,
				material_id: desc.materialId,
				deformable: desc.deformable,
				attach_sdf_layer: desc.attachSdfLayer,
				sdf_voxel_size: desc.sdfVoxelSize,
				crater_energy_threshold_j: desc.craterEnergyThresholdJ
			)
			st = boil_terrain_create_ex(ptr, &c, &h)
		}
		try BoilError.check(st)
		return Handle(h)
	}

	func applyTerrainCrater(
		_ terrain: Handle,
		worldPoint: WorldPos,
		kineticEnergyJ: Float,
		footprintRadius: Float
	) throws(BoilError) -> CraterReport {
		var report = BoilCraterReport()
		try BoilError.check(boil_terrain_apply_crater(ptr, terrain.raw, worldPoint.raw, kineticEnergyJ, footprintRadius, &report))
		return CraterReport(report)
	}

	func carveTerrainTunnel(
		_ terrain: Handle, start: WorldPos, end: WorldPos, radius: Float
	) throws(BoilError) -> Double {
		var vol: Double = 0
		try BoilError.check(boil_terrain_carve_tunnel(ptr, terrain.raw, start.raw, end.raw, radius, &vol))
		return vol
	}

	func sampleTerrainHeight(_ terrain: Handle, at worldPos: WorldPos) throws(BoilError) -> Double {
		var height: Double = 0
		try BoilError.check(boil_terrain_sample_height(ptr, terrain.raw, worldPos.raw, &height))
		return height
	}

	func terrainRevision(_ terrain: Handle) -> UInt64 {
		boil_terrain_revision(ptr, terrain.raw)
	}

	func relaxTerrainTalus(
		_ terrain: Handle, center: WorldPos, radiusMeters: Float, iterations: UInt32
	) throws(BoilError) -> UInt32 {
		var cells: UInt32 = 0
		try BoilError.check(boil_terrain_relax_talus(ptr, terrain.raw, center.raw, radiusMeters, iterations, &cells))
		return cells
	}

	func applyTerrainLevelPad(
		_ terrain: Handle,
		center: WorldPos,
		radiusMeters: Float,
		blendWidthMeters: Float,
		targetHeightMeters: Float,
		hardenPad: Bool
	) throws(BoilError) -> UInt32 {
		var cells: UInt32 = 0
		try BoilError.check(boil_terrain_apply_level_pad(
			ptr, terrain.raw, center.raw, radiusMeters, blendWidthMeters, targetHeightMeters, hardenPad, &cells
		))
		return cells
	}

	func carveTerrainRut(
		_ terrain: Handle, contactWorld: WorldPos, wheelWidthMeters: Float, sinkageMeters: Float
	) throws(BoilError) {
		try BoilError.check(boil_terrain_carve_rut(ptr, terrain.raw, contactWorld.raw, wheelWidthMeters, sinkageMeters))
	}

	func evaluatePlumeScour(
		_ terrain: Handle,
		nozzleWorld: WorldPos,
		plumeDirUnit: Vec3f,
		thrustN: Float,
		nozzleExitRadius: Float,
		dt: Float,
		carveTerrain: Bool
	) throws(BoilError) -> PlumeScourReport {
		var report = BoilPlumeScourReport()
		try BoilError.check(boil_terrain_evaluate_plume_scour(
			ptr, terrain.raw, nozzleWorld.raw, plumeDirUnit.raw, thrustN, nozzleExitRadius, dt, carveTerrain, &report
		))
		return PlumeScourReport(report)
	}

	func setTerrainCraterThreshold(_ terrain: Handle, energyThresholdJ: Float) throws(BoilError) {
		try BoilError.check(boil_terrain_set_crater_threshold(ptr, terrain.raw, energyThresholdJ))
	}

	func setTerrainAutoAblation(
		_ terrain: Handle, enabled: Bool, thresholdJ: Float, efficiency: Float
	) throws(BoilError) {
		try BoilError.check(boil_terrain_set_auto_ablation(ptr, terrain.raw, enabled, thresholdJ, efficiency))
	}

	func exportTerrainEditLog(_ terrain: Handle) throws(BoilError) -> Data {
		var needed: UInt32 = 0
		try BoilError.check(boil_terrain_export_edit_log(ptr, terrain.raw, nil, 0, &needed))
		if needed == 0 { return Data() }
		var data = Data(count: Int(needed))
		var written: UInt32 = 0
		let st = data.withUnsafeMutableBytes { raw in
			let bytes = raw.bindMemory(to: UInt8.self)
			return boil_terrain_export_edit_log(ptr, terrain.raw, bytes.baseAddress, needed, &written)
		}
		try BoilError.check(st)
		let count = min(Int(written), data.count)
		if count != data.count {
			data.removeSubrange(count..<data.count)
		}
		return data
	}

	func replayTerrainEditLog(_ terrain: Handle, data: Data) throws(BoilError) {
		guard !data.isEmpty, data.count <= Int(UInt32.max) else {
			throw .invalidArgument
		}
		let st = data.withUnsafeBytes { raw in
			let bytes = raw.bindMemory(to: UInt8.self)
			return boil_terrain_replay_edit_log(ptr, terrain.raw, bytes.baseAddress, UInt32(bytes.count))
		}
		try BoilError.check(st)
	}

	/// Number of auto-spawned ejecta bodies recorded by terrain ablation.
	var autoEjectaCount: UInt32 { boil_world_get_auto_ejecta_count(ptr) }

	func createSphericalTerrain(
		center: WorldPos,
		radiusMeters: Double,
		faceResolution: UInt32,
		materialId: UInt32 = 0
	) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_spherical_terrain_create(ptr, center.raw, radiusMeters, faceResolution, materialId, &h))
		return Handle(h)
	}

	func sampleSphericalTerrainAltitude(_ terrain: Handle, at worldPos: WorldPos) throws(BoilError) -> Double {
		var altitude: Double = 0
		try BoilError.check(boil_spherical_terrain_sample_altitude(ptr, terrain.raw, worldPos.raw, &altitude))
		return altitude
	}

	func applySphericalTerrainCrater(
		_ terrain: Handle,
		worldPoint: WorldPos,
		kineticEnergyJ: Float,
		footprintRadius: Float
	) throws(BoilError) -> CraterReport {
		var report = BoilCraterReport()
		try BoilError.check(boil_spherical_terrain_apply_crater(ptr, terrain.raw, worldPoint.raw, kineticEnergyJ, footprintRadius, &report))
		return CraterReport(report)
	}

	// MARK: - Water & Buoyancy

	func createWater(
		origin: WorldPos = .origin,
		cellSize: Float = 0.5,
		dimX: UInt32 = 64,
		dimY: UInt32 = 64,
		dimZ: UInt32 = 64,
		surfaceY: Float = 0,
		density: Float = 1000.0,
		enable3DGPU: Bool = true
	) throws(BoilError) -> Handle {
		var h = BoilHandle()
		try BoilError.check(boil_water_create(ptr, origin.raw, cellSize, dimX, dimY, dimZ, surfaceY, density, enable3DGPU, &h))
		return Handle(h)
	}

	func createWaterEx(_ desc: WaterDescEx) throws(BoilError) -> Handle {
		var raw = desc.raw
		var h = BoilHandle()
		try BoilError.check(boil_water_create_ex(ptr, &raw, &h))
		return Handle(h)
	}

	func sampleWater(_ water: Handle, at position: WorldPos) throws(BoilError) -> WaterSample {
		var sample = BoilWaterSample()
		try BoilError.check(boil_water_sample(ptr, water.raw, position.raw, &sample))
		return WaterSample(sample)
	}

	func sampleWaterEx(_ water: Handle, at position: WorldPos) throws(BoilError) -> WaterSampleEx {
		var sample = BoilWaterSampleEx()
		try BoilError.check(boil_water_sample_ex(ptr, water.raw, position.raw, &sample))
		return WaterSampleEx(sample)
	}

	func setWaterAutoAddedMass(_ water: Handle, enabled: Bool) throws(BoilError) {
		try BoilError.check(boil_water_set_auto_added_mass(ptr, water.raw, enabled))
	}

	func setBodyAddedInertia(
		_ water: Handle, body: Handle, addedInertiaDiag: Vec3f, useAuto: Bool
	) throws(BoilError) {
		try BoilError.check(boil_water_set_body_added_inertia(ptr, water.raw, body.raw, addedInertiaDiag.raw, useAuto))
	}

	func addHydroSurface(water: Handle, surface: AeroSurfaceExDesc) throws(BoilError) -> UInt32 {
		var raw = surface.toRaw()
		var index: UInt32 = 0
		try BoilError.check(boil_water_add_hydro_surface(ptr, water.raw, &raw, &index))
		return index
	}

	func setHydroSurfaceDeflection(
		water: Handle, surfaceIndex: UInt32, deflectionRad: Float
	) throws(BoilError) {
		try BoilError.check(boil_water_set_hydro_surface_deflection(ptr, water.raw, surfaceIndex, deflectionRad))
	}

	func setBodyBuoyancyParams(
		water: Handle,
		body: Handle,
		displacedVolumeM3: Float,
		ballastMassKg: Float,
		cobOffsetLocal: Vec3f = .zero,
		addedMassDiag: Vec3f = .zero
	) throws(BoilError) {
		try BoilError.check(boil_water_set_body_buoyancy_params(
			ptr, water.raw, body.raw, displacedVolumeM3, ballastMassKg,
			cobOffsetLocal.raw, addedMassDiag.raw
		))
	}

	func shapeSubmergedVolume(
		_ shape: Handle,
		pose: WorldPose,
		surfacePoint: WorldPos,
		surfaceNormal: Vec3d
	) throws(BoilError) -> SubmergedVolumeReport {
		var report = BoilSubmergedVolumeReport()
		try BoilError.check(boil_shape_submerged_volume(ptr, shape.raw, pose.raw, surfacePoint.raw, surfaceNormal.raw, &report))
		return SubmergedVolumeReport(report)
	}

	func bodySubmergedVolume(
		_ body: Handle,
		surfacePoint: WorldPos,
		surfaceNormal: Vec3d
	) throws(BoilError) -> SubmergedVolumeReport {
		var report = BoilSubmergedVolumeReport()
		try BoilError.check(boil_body_submerged_volume(ptr, body.raw, surfacePoint.raw, surfaceNormal.raw, &report))
		return SubmergedVolumeReport(report)
	}

	// MARK: - Atmosphere & Aerodynamics

	func setPlanetaryAtmosphere(
		center: WorldPos,
		radius: Double,
		seaLevelDensity: Double = 1.225,
		scaleHeight: Double = 8_500,
		vacuumCutoffMeters: Double = 120_000
	) throws(BoilError) {
		try BoilError.check(boil_atmosphere_set_planetary(ptr, center.raw, radius, seaLevelDensity, scaleHeight, vacuumCutoffMeters))
	}

	func updatePlanetaryAtmosphere(
		planetCenter: WorldPos,
		planetRadius: Double,
		seaLevelDensity: Double,
		scaleHeight: Double,
		vacuumCutoffMeters: Double,
		planetVelocity: Vec3d = .zero,
		planetAngularVelocity: Vec3d = .zero
	) throws(BoilError) {
		try BoilError.check(boil_atmosphere_update_planetary(
			ptr, planetCenter.raw, planetRadius, seaLevelDensity, scaleHeight,
			vacuumCutoffMeters, planetVelocity.raw, planetAngularVelocity.raw
		))
	}

	func bindAtmosphereFrame(_ frame: Handle) throws(BoilError) {
		try BoilError.check(boil_atmosphere_bind_frame(ptr, frame.raw))
	}

	func setAtmosphereEx(_ desc: AtmosphereDesc) throws(BoilError) {
		var raw = desc.raw
		try BoilError.check(boil_atmosphere_set_ex(ptr, &raw))
	}

	func setAmbientWind(_ ambientWind: Vec3f) throws(BoilError) {
		try BoilError.check(boil_atmosphere_set_wind(ptr, ambientWind.raw))
	}

	func setAtmosphereGasAndGusts(
		seaLevelPressurePa: Double,
		gasConstantR: Double,
		temperatureK: Double,
		adiabaticIndex: Double,
		gustStrength: Float,
		gustFrequencyHz: Float,
		wakeJacobiIterations: UInt32,
		defaultMagnusCoeff: Float
	) throws(BoilError) {
		try BoilError.check(boil_atmosphere_set_gas_and_gusts(
			ptr, seaLevelPressurePa, gasConstantR, temperatureK, adiabaticIndex,
			gustStrength, gustFrequencyHz, wakeJacobiIterations, defaultMagnusCoeff
		))
	}

	func setAirWakeOrigin(_ origin: WorldPos) throws(BoilError) {
		try BoilError.check(boil_air_set_wake_origin(ptr, origin.raw))
	}

	func injectAirWakeImpulse(at worldPos: WorldPos, deltaVelocity: Vec3f, radiusMeters: Float) throws(BoilError) {
		try BoilError.check(boil_air_inject_wake_impulse(ptr, worldPos.raw, deltaVelocity.raw, radiusMeters))
	}

	func injectAirWakeMomentum(at worldPos: WorldPos, impulseNs: Vec3f, rhoKgM3: Float, radiusMeters: Float) throws(BoilError) {
		try BoilError.check(boil_air_inject_wake_momentum(ptr, worldPos.raw, impulseNs.raw, rhoKgM3, radiusMeters))
	}

	func sampleAir(at position: WorldPos) throws(BoilError) -> AirSample {
		var sample = BoilAirSample()
		try BoilError.check(boil_air_sample(ptr, position.raw, &sample))
		return AirSample(sample)
	}

	func sampleAirEx(at position: WorldPos) throws(BoilError) -> AirSampleEx {
		var sample = BoilAirSampleEx()
		try BoilError.check(boil_air_sample_ex(ptr, position.raw, &sample))
		return AirSampleEx(sample)
	}

	func addAeroSurface(
		body: Handle,
		localCp: Vec3f,
		localNormal: Vec3f,
		localChord: Vec3f,
		area: Float,
		clSlope: Float,
		stallAngleRad: Float,
		cd0: Float,
		aspectRatio: Float
	) throws(BoilError) {
		try BoilError.check(boil_aero_add_surface(
			ptr, body.raw, localCp.raw, localNormal.raw, localChord.raw,
			area, clSlope, stallAngleRad, cd0, aspectRatio
		))
	}

	func addAeroSurfaceEx(_ surface: AeroSurfaceExDesc) throws(BoilError) -> UInt32 {
		var raw = surface.toRaw()
		var index: UInt32 = 0
		try BoilError.check(boil_aero_add_surface_ex(ptr, &raw, &index))
		return index
	}

	func setAeroSurface(surfaceIndex: UInt32, surface: AeroSurfaceExDesc) throws(BoilError) {
		var rawSurface = surface.toRaw()
		try BoilError.check(boil_aero_set_surface(ptr, surfaceIndex, &rawSurface))
	}

	func deactivateAeroSurface(surfaceIndex: UInt32) throws(BoilError) {
		try BoilError.check(boil_aero_deactivate_surface(ptr, surfaceIndex))
	}

	func setAeroSurfaceDeflection(surfaceIndex: UInt32, deflectionRad: Float) throws(BoilError) {
		try BoilError.check(boil_aero_set_surface_deflection(ptr, surfaceIndex, deflectionRad))
	}

	func aeroSurfaceDiag(surfaceIndex: UInt32) throws(BoilError) -> AeroSurfaceDiag {
		var diag = BoilAeroSurfaceDiag()
		try BoilError.check(boil_aero_get_surface_diag(ptr, surfaceIndex, &diag))
		return AeroSurfaceDiag(diag)
	}

	func setAeroBodyParams(
		_ body: Handle,
		fuselageBluffDragScale: Float,
		magnusCoeff: Float,
		buoyancyVolumeM3: Float,
		useCompressibleDrag: Bool
	) throws(BoilError) {
		try BoilError.check(boil_aero_set_body_params(
			ptr, body.raw, fuselageBluffDragScale, magnusCoeff, buoyancyVolumeM3, useCompressibleDrag
		))
	}

	func configureAirPhysics(
		model: AtmosphereModel,
		lapseRate: Double,
		tropopauseMeters: Double,
		surfaceG: Double,
		wakeProjection: Bool,
		compressibleDrag: Bool,
		twoWayWake: Bool,
		airBuoyancy: Bool
	) throws(BoilError) {
		try BoilError.check(boil_air_configure_physics(
			ptr, model.rawValue, lapseRate, tropopauseMeters, surfaceG,
			wakeProjection, compressibleDrag, twoWayWake, airBuoyancy
		))
	}

	func measureAirWakeDivergence() throws(BoilError) -> (preRms: Float, postRms: Float) {
		var pre: Float = 0
		var post: Float = 0
		try BoilError.check(boil_air_measure_wake_divergence(ptr, &pre, &post))
		return (preRms: pre, postRms: post)
	}

	func evaluateWakeOcclusion(target: Handle, flowDirWorld: Vec3f) -> Float {
		boil_aero_evaluate_wake_occlusion(ptr, target.raw, flowDirWorld.raw)
	}
}

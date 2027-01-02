# Terrain, Spherical Planets, Water & Aerodynamics

> Verbatim Swift 6 API reference for deformable heightfields, sparse SDF tunnels, cube-sphere planets, dual-tier water/buoyancy, and stratified atmospheres.
> Sources: [BoilTerrainAndFluids.swift](../../../swift/Sources/Boil/BoilTerrainAndFluids.swift), [BoilQueriesAndMetalInterop.swift](../../../swift/Sources/Boil/BoilQueriesAndMetalInterop.swift), [Metal4DeviceContext.swift](../../../swift/Sources/BoilMetal4/Metal4DeviceContext.swift)
> Exemplars: [PlanetaryRoverSoilExemplar.swift](../../../swift/Sources/BoilExemplars/PlanetaryRoverSoilExemplar.swift), [OceanHydrodynamicsExemplar.swift](../../../swift/Sources/BoilExemplars/OceanHydrodynamicsExemplar.swift), [AeroRocketThermalExemplar.swift](../../../swift/Sources/BoilExemplars/AeroRocketThermalExemplar.swift)

---

## Deformable HeightField Terrain & SDF Tunnels

```swift
let terrain = try world.createTerrainEx(TerrainDesc(
	origin: WorldPos.meters(-32, 0, -32),
	width: 64,
	height: 64,
	cellScale: Vec3f(x: 1, y: 1, z: 1),
	initialHeights: heights,         // optional [Float], count == width * height
	materialId: soilMatId,
	deformable: true,
	attachSdfLayer: true,            // enables carveTerrainTunnel
	sdfVoxelSize: 0.5,               // default 0.25 m
	craterEnergyThresholdJ: 500.0    // default 50.0 J
))
// Simpler wrapper: createTerrain(origin:width:height:cellScale:initialHeights:deformable:)
```

### Deformation, Excavation, Talus & Rocket Plume Scour

```swift
// Impact cratering + auto-ejecta ablation
try world.setTerrainCraterThreshold(terrain, energyThresholdJ: 500.0)
try world.setTerrainAutoAblation(terrain, enabled: true, thresholdJ: 5_000.0, efficiency: 0.18)
let crater: CraterReport = try world.applyTerrainCrater(
	terrain, worldPoint: impactPos, kineticEnergyJ: 2.5e6, footprintRadius: 3.6
)
// crater: deformed, radius, depth, excavatedVolume, rimVolume, dirtyTiles, newRevision
let ejectaCount: UInt32 = world.autoEjectaCount

// Soil mechanics: talus angle-of-repose relaxation, hardened landing pads, wheel ruts
let relaxedCells: UInt32 = try world.relaxTerrainTalus(terrain, center: impactPos, radiusMeters: 8.0, iterations: 6)
let padCells: UInt32 = try world.applyTerrainLevelPad(
	terrain, center: padCenter, radiusMeters: 4.5, blendWidthMeters: 2.2,
	targetHeightMeters: 2.5, hardenPad: true
)
try world.carveTerrainRut(terrain, contactWorld: wheelContactPos, wheelWidthMeters: 0.42, sinkageMeters: 0.018)

// Plume scour: soil erodes (> 0), hardened pad resists (0), water sets hitWater == true
let scour: PlumeScourReport = try world.evaluatePlumeScour(
	terrain, nozzleWorld: nozzlePos, plumeDirUnit: Vec3f(x: 0, y: -1, z: 0),
	thrustN: 60_000.0, nozzleExitRadius: 0.45, dt: 0.1, carveTerrain: true
)
// scour: hit, hitWater, impactPoint, impactDistanceMeters, impingementPressurePa,
//        submergedDepthMeters, sprayFluxKgS, erodedVolumeM3

// Sparse volumetric SDF tunnel (requires attachSdfLayer: true)
let excavatedM3: Double = try world.carveTerrainTunnel(
	terrain, start: WorldPos.meters(-12, -2.5, -14), end: WorldPos.meters(12, -2.5, -14), radius: 1.85
)

// Queries & bulk GPU heightfield sync (gate uploads with terrainRevision)
let h: Double = try world.sampleTerrainHeight(terrain, at: probePos)
let rev: UInt64 = world.terrainRevision(terrain)
let info: TerrainGridInfo = try world.terrainGridInfo(terrain)
// info: origin, cellScale, width, height, revision, hasSdfLayer, sampleCount
let written: Int = try world.copyTerrainHeights(terrain, into: mtlHeightBufferPtr) // or try world.terrainHeights(terrain)

// Deterministic edit log export/replay (e.g., network sync or fresh twin terrain)
let editLog: Data = try world.exportTerrainEditLog(terrain)
if !editLog.isEmpty {
	try world.replayTerrainEditLog(twinTerrain, data: editLog)
}
```

---

## Spherical Cube-Sphere Planets

```swift
let moon = try world.createSphericalTerrain(
	center: WorldPos.meters(16, 6.2, 0),
	radiusMeters: 6.0,
	faceResolution: 16,
	materialId: 0
)
let altBefore: Double = try world.sampleSphericalTerrainAltitude(moon, at: polePos)
let rep: CraterReport = try world.applySphericalTerrainCrater(
	moon, worldPoint: polePos, kineticEnergyJ: 2.5e5, footprintRadius: 1.2
)
let altAfter: Double = try world.sampleSphericalTerrainAltitude(moon, at: polePos)
let depression = altAfter - altBefore // POSITIVE when crater is carved!
```

> **Gotcha — Altitude Sign:** `sampleSphericalTerrainAltitude` returns `r - sample_radius(dir)` (altitude **above** the deformed surface). Excavating a crater lowers `sample_radius`, so altitude at the same fixed probe radius **increases** (`altAfter > altBefore`).
> **Gotcha — Crater Radius Clamp:** C++ clamps `radius <= max(1.0, radiusMeters * 0.25)` and `depth <= max(0.5, radiusMeters * 0.1)`. Keep `footprintRadius <= 0.25 * radiusMeters`.

---

## Dual-Tier Water, Added Mass & Exact Archimedes

```swift
// Gate 3D GPU water tier on power profile, Low Power Mode, and loaded metallib
let allow3D = Metal4PowerCoordinator.allows3DGpuWater(for: powerProfile) && (metallibPath != nil)
let water = try world.createWater(
	origin: .origin,    // CENTERED in XZ: spans [-dimX*cellSize/2, +dimX*cellSize/2]
	cellSize: 0.5,
	dimX: 64, dimY: 32, dimZ: 64,
	surfaceY: 0.0,
	density: 1000.0,
	enable3DGPU: allow3D
)

// Extended descriptor exposing restDepth, viscosity & autoAddedMass (`boil_water_create_ex`)
let waterEx = try world.createWaterEx(WaterDescEx(
	origin: .origin,
	cellSize: 0.5,
	dimX: 64, dimY: 32, dimZ: 64,
	surfaceY: 0.0,
	restDepth: 8.0,        // default 8.0 m
	density: 1025.0,       // seawater
	viscosity: 0.01,       // default 0.01
	enable3DGPU: allow3D,
	autoAddedMass: true    // default false
))

// Lamb-Kirchhoff added mass (virtual inertia resisting submerged acceleration)
try world.setWaterAutoAddedMass(water, enabled: true)
try world.setBodyAddedInertia(water, body: sphere, addedInertiaDiag: .zero, useAuto: true)
try world.setBodyAddedInertia(water, body: control, addedInertiaDiag: Vec3f(x: 1e-4, y: 1e-4, z: 1e-4), useAuto: false)

// Hydrodynamic lifting surfaces (fins, rudders, keels) & per-body buoyancy/ballast overrides
let rudderIdx: UInt32 = try world.addHydroSurface(water: water, surface: AeroSurfaceExDesc(
	body: hull, localCp: Vec3f(x: 0, y: -0.4, z: -2.0),
	localNormal: Vec3f(x: 1, y: 0, z: 0), localChord: Vec3f(x: 0, y: 0, z: 1),
	area: 0.35, aspectRatio: 4.0
))
try world.setHydroSurfaceDeflection(water: water, surfaceIndex: rudderIdx, deflectionRad: 0.12)
try world.setBodyBuoyancyParams(
	water: water, body: hull,
	displacedVolumeM3: 1.8, ballastMassKg: 450.0,
	cobOffsetLocal: Vec3f(x: 0, y: 0.25, z: 0), addedMassDiag: Vec3f(x: 200, y: 600, z: 150)
)

// Direct 3D GPU water velocity shader consumption (opt-in same-device MTLSharedEvent handoff)
// Metal4WaterOverlay defaults to `useDirect3DGpuVelocity: true`; Metal4SceneRenderer acquires
// `GpuDomainKind.water3DVelocity` (`half4`, layout `(z * activeY + y) * activeX + x`) and binds
// it at `buffer(3)` inside `boil_m4_build_heightfield_mesh` without a CPU readback stall.
let waterOverlay = Metal4WaterOverlay(waterHandle: water, useDirect3DGpuVelocity: allow3D)

// Queries & bulk Metal 4 surface readback
let ws: WaterSample = try world.sampleWater(water, at: pos)
// ws: surfaceY, depth, velocity, pressure, submerged
let wsEx: WaterSampleEx = try world.sampleWaterEx(waterEx, at: pos)
// wsEx: surfaceY, depth, velocity, pressure, pressurePa, submerged
let wi: WaterGridInfo = try world.waterGridInfo(water)
// wi: origin, surfaceY, shallowOriginX, shallowOriginZ, cellSize, dimX, dimZ,
//     active3DDimX/Y/Z, gpu3DReady, shallowSampleCount
let n: Int = try world.copyWaterSurface(water, into: mtlEtaBufferPtr) // or try world.waterSurface(water)

// Exact polyhedral Archimedes submerged volume & center of buoyancy
let sVol: SubmergedVolumeReport = try world.shapeSubmergedVolume(
	cubeShape, pose: pose, surfacePoint: .origin, surfaceNormal: Vec3d(x: 0, y: 1, z: 0)
)
let bVol: SubmergedVolumeReport = try world.bodySubmergedVolume(
	woodHull, surfacePoint: .origin, surfaceNormal: Vec3d(x: 0, y: 1, z: 0)
)
// report: totalVolumeM3, submergedVolumeM3, centerOfBuoyancyRel (Vec3d)
```

> **Gotcha — XZ Centering:** `createWater` places the shallow grid at `shallowOriginX = -0.5 * dimX * cellSize`, `shallowOriginZ = -0.5 * dimZ * cellSize` relative to `origin`. A basin at `origin: (18, 0, -16)` with `dimX: 16, dimZ: 16, cellSize: 1.0` spans `X ∈ [10, 26]`, `Z ∈ [-24, -8]`.
> **Gotcha — 3D GPU Water Gating:** Always gate `enable3DGPU` with `Metal4PowerCoordinator.allows3DGpuWater(for:)` (returns `false` under Low Power Mode, `.batterySaver`, `.cpuOnly`) **and** `metallibPath != nil`.

---

## Stratified Atmosphere & Aerodynamics

> **Gotcha — Mandatory Initialization Order:** Call `setPlanetaryAtmosphere` or `setAtmosphereEx` **first**! Calling `setAmbientWind`, `configureAirPhysics`, `sampleAir`, `addAeroSurface`, `addAeroSurfaceEx`, or `measureAirWakeDivergence` before initializing the atmosphere throws `BoilError.invalidState`. Calling `setAtmosphereEx` again **clears** previously registered aero surfaces.

`AtmosphereModel`: `.legacyExponential = 0`, `.exponentialIdealGas = 1`, `.hydrostaticLapse = 2`.

```swift
try world.setAtmosphereEx(AtmosphereDesc(
	spherical: false,
	planetCenter: .origin,
	planetRadius: 6_371_000.0,
	seaLevelY: 0.0,
	seaLevelDensity: 1.225,
	scaleHeight: 8_500.0,
	vacuumCutoffAltitude: 120_000.0, // returns exact density == 0.0 above cutoff
	ambientWind: .zero,
	enable3DWakeGrid: true,
	wakeOrigin: WorldPos.meters(-16, 0, -16),
	wakeCellSize: 2.0,
	wakeDim: 32                      // default 64
))
// Simpler orbital preset:
// try world.setPlanetaryAtmosphere(center: planetCenter, radius: 6_371_000, seaLevelDensity: 1.225, scaleHeight: 8_500, vacuumCutoffMeters: 120_000)

// Co-rotating / moving-frame planetary update (preserves aero surfaces & 3D wake grid):
try world.updatePlanetaryAtmosphere(
	planetCenter: planetCenter,
	planetRadius: 6_371_000.0,
	seaLevelDensity: 1.225,
	scaleHeight: 8_500.0,
	vacuumCutoffMeters: 120_000.0,
	planetVelocity: planetVel,
	planetAngularVelocity: planetOmega
)
// Auto-sync center, velocity & angular velocity from a ReferenceFrame (pass .invalid to unbind):
try world.bindAtmosphereFrame(planetFrame)

try world.configureAirPhysics(
	model: .hydrostaticLapse,
	lapseRate: 0.0065,               // K/m
	tropopauseMeters: 11_000.0,
	surfaceG: 9.80665,
	wakeProjection: true,
	compressibleDrag: true,
	twoWayWake: true,
	airBuoyancy: true
)
try world.setAmbientWind(Vec3f(x: 3.6, y: 0.45, z: 1.15))

// Planetary gas constants (Mars CO₂, Titan N₂/CH₄, Venus CO₂) + gust turbulence (`boil_atmosphere_set_gas_and_gusts`)
// Requires setAtmosphereEx / setPlanetaryAtmosphere to have been called first!
// Example: Mars CO₂ (P₀ ≈ 610 Pa, R ≈ 188.92 J/(kg·K), T₀ ≈ 210 K, γ ≈ 1.29)
try world.setAtmosphereGasAndGusts(
	seaLevelPressurePa: 610.0,
	gasConstantR: 188.92,
	temperatureK: 210.0,
	adiabaticIndex: 1.29,
	gustStrength: 6.0,
	gustFrequencyHz: 0.35,
	wakeJacobiIterations: 8,
	defaultMagnusCoeff: 0.25
)

let air: AirSample = try world.sampleAir(at: WorldPos.meters(0, 200_000, 0))
// air: altitude, density (exact 0.0 in orbit!), pressure, speedOfSound, windVelocity
let airEx: AirSampleEx = try world.sampleAirEx(at: WorldPos.meters(0, 1_000, 0))
// airEx: altitude, density, pressure, speedOfSound, temperatureK, windVelocity

// Scrolling 3D wake grid: recenter by integer cell shift (preserving world-space wake cells)
// and inject velocity perturbations or exact volume-normalized momentum impulses (N·s).
try world.setAirWakeOrigin(WorldPos.meters(-12, 0, -16))
try world.injectAirWakeImpulse(
	at: WorldPos.meters(0, 16, 0),
	deltaVelocity: Vec3f(x: -2.0, y: 0.0, z: 0.0),
	radiusMeters: 3.0
)
try world.injectAirWakeMomentum(
	at: WorldPos.meters(0, 16, 0),
	impulseNs: Vec3f(x: -500.0, y: 0.0, z: 0.0),
	rhoKgM3: airEx.density,
	radiusMeters: 3.0
)
```

> **Gotcha — Wake Grid Under `.cpuOnly`:** `ThermalGovernor` sets `fluid_grid_max_dim = 0` under `.cpuOnly` (and `.critical` thermal), which suspends the 3D wake grid so `injectAirWake*` and wake sampling become no-ops. Keep `powerProfile: .balanced` (or `.performance`) when using `AirWakeGrid`.

### Lifting Surfaces, Downwash, Magnus & Wake Occlusion

```swift
let mainWingIdx: UInt32 = try world.addAeroSurfaceEx(AeroSurfaceExDesc(
	body: sailplane,
	localCp: Vec3f(x: 0.08, y: 0.10, z: 0),
	localNormal: Vec3f(x: 0, y: 1, z: 0),
	localChord: Vec3f(x: 1, y: 0, z: 0),
	area: 1.15, clSlope: 5.5, stallAngleRad: 0.26, cd0: 0.015,
	aspectRatio: 10.0, oswaldEfficiency: 0.88, chordLen: 0.45, alpha0Rad: 0.03
))
let tailIdx: UInt32 = try world.addAeroSurfaceEx(AeroSurfaceExDesc(
	body: sailplane,
	localCp: Vec3f(x: -1.45, y: 0.12, z: 0),
	localNormal: Vec3f(x: 0, y: 1, z: 0),
	localChord: Vec3f(x: 1, y: 0, z: 0),
	area: 0.30, clSlope: 4.2, stallAngleRad: 0.26, cd0: 0.012,
	aspectRatio: 5.0, oswaldEfficiency: 0.85,
	controlDeflectionRad: -0.04, controlEffectiveness: 0.55,
	chordLen: 0.28,
	downwashSourceSurface: mainWingIdx, // .max disables coupling
	downwashFactor: 0.38
))
try world.setAeroSurfaceDeflection(surfaceIndex: tailIdx, deflectionRad: 0.02)
// Live reconfiguration (variable sweep, flap/slat area change) and separation/folding
try world.setAeroSurface(surfaceIndex: mainWingIdx, surface: updatedMainWingDesc)
try world.deactivateAeroSurface(surfaceIndex: tailIdx) // subsequent step reports diag.valid == false
let diag: AeroSurfaceDiag = try world.aeroSurfaceDiag(surfaceIndex: mainWingIdx)
// diag: forceWorld, liftWorld, dragWorld, cl, cd, aoaRad, qDyn, valid

// Per-body bluff drag, Magnus spin lift, air buoyancy & compressible drag
try world.setAeroBodyParams(
	body, fuselageBluffDragScale: 0.45, magnusCoeff: 0.15,
	buoyancyVolumeM3: 0.02, useCompressibleDrag: false
)
// Wake diagnostics (call evaluateWakeOcclusion after optimizeBroadphase())
let (preRms, postRms) = try world.measureAirWakeDivergence()
let occlusion: Float = world.evaluateWakeOcclusion(target: probe, flowDirWorld: Vec3f(x: 1, y: 0, z: 0))
```

Basic surface shorthand: `addAeroSurface(body:localCp:localNormal:localChord:area:clSlope:stallAngleRad:cd0:aspectRatio:)`.

---

## First-Principles Atmospheric Flight, Air-Breathing Engines & Powered Rotors

1. **Air-breathing engines (turbofan / turbojet / ramjet — Reynolds Transport Theorem open control volume):**
   - Sample local `AirSampleEx` (`density`, `pressure`, `temperatureK`, `speedOfSound`, `windVelocity`) at the inlet capture plane `inletWorldPos`.
   - Check masked or occluded inlets with `rayCast(origin:direction:maxDistance:filter:)` upstream along `-vRel` or via `evaluateWakeOcclusion(target:flowDirWorld:)`.
   - Apply **inlet ram force** `F_ram = mdot_air * (v_air - v_inlet)` at local offset `r_inlet` via `applyForceAtOffset(_:forceWorld:localOffset:)` to capture both axial ram drag and off-axis crossflow pitch/yaw moments.
   - Apply **exit gross + pressure thrust** `F_exit = (mdot_exit * V_exit_rel + (P_exit - P_0) * A_exit) * (-exitDir)` at each exit plane (`r_bypass`, `r_core`) via `applyForceAtOffset`.
   - **Critical first-principles gotcha:** NEVER pair `captureBodyMass(dm_air, r_inlet)` + `ejectBodyMass(dm_air + dm_fuel, r_exit)` for continuous air-breathing duct flow — `capture_mass_packet` / `eject_mass_packet` shift the rigid-body CoM by `(r_inlet - r_exit) * dm_air / m` each step (modeling stuck/detached solid mass and causing phantom drift). Instead, subtract **only consumed onboard fuel** (`dm_fuel`) from the tank CoM via **`setBodyMassPropsEx(..., mode: .galileanFuelBurn)`** (atomic full 3×3 inertia tensor + Galilean `v1 = v0 + ω × r_shift` continuous at `r_shift == 0`, zero phantom thrust!). Use `mode: .galileanConserveAngular` for internal geometry/inertia redistributions such as folding wings, retracting landing gear, or shifting internal ballast, while applying open-duct momentum and pressure wrenches via `applyForceAtOffset`.
   - Drive fan and turbine shaft gyroscopic coupling with `setBodyInternalAngularMomentum(_:localL:)` (`L_shaft = I_fan * omega_fan + I_turb * omega_turb`) plus spool reaction torque `-dL_shaft/dt` via `applyTorque`.
   - Inject Newton 3rd-law exhaust momentum into the 3D `AirWakeGrid` via `injectAirWakeMomentum(at:impulseNs:rhoKgM3:radiusMeters:)` and scroll the grid with the aircraft via `setAirWakeOrigin(_:)`.
2. **Electric propulsion (ion / Hall thruster):**
   - Onboard propellant exits at high exhaust speed `V_e` (e.g., 30 km/s), with `P_jet = eta * P_elec = 0.5 * mdot * V_e^2` giving `F = 2 * eta * P_elec / V_e`.
   - Apply off-center recoil via `ejectBodyMass` (or `applyForceAtOffset` + fuel-only `setBodyMassPropsEx(..., mode: .galileanFuelBurn)`) and reject residual waste heat `(1 - eta) * P_elec` via `setThermalBody`.
3. **Powered helicopter rotors (BEMT + wake coupling):**
   - Evaluate blade-element inflow against `sampleAirEx(at:)`, apply cyclic/collective thrust and hub moments via `applyForceAtOffset`, balance main-rotor shaft torque with the tail rotor, couple spinning-rotor precession via `setBodyInternalAngularMomentum`, and inject rotor downwash via `injectAirWakeMomentum` (feeding real 3D wake and ground-effect recirculation).
4. **Swept & modular lifting surfaces (`AeroSurfaceExDesc`):**
   - Boil's `fluid_surface.cpp` automatically decomposes relative airspeed into chord-normal (`V cos Λ`, governing Prandtl-Glauert/Ackeret `M cos Λ` compressibility and transonic wave drag) and spanwise (`V sin Λ`) components when `localChord` is oriented perpendicular to the quarter-chord sweep line.
   - For multi-panel modular wings, pass the **connected wing's effective `aspectRatio = b_total^2 / S_total`** on each panel so splitting a wing into `N` panels preserves invariant total lift and induced drag; use `setAeroSurface(surfaceIndex:surface:)` and `deactivateAeroSurface(surfaceIndex:)` for variable sweep, flap/slat area changes, folding, or panel separation.
